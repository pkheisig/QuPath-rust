// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Tissue Microarray (TMA) grid persistence, QuPath `.qptma` import/export, and accurate
//! per-core object containment measurements for `qupath-desktop`.
//!
//! Non-destructive design:
//! - TMA grids are stored in dedicated per-slide sidecar files (`tma-grid.json` inside a
//!   QuPath project entry's `data/<entry-id>/` directory, or `<data_dir>/tma/tma_<hash>.json`
//!   for standalone slides).
//! - Existing `.qpdata` files and ordinary `KIND_ANNOTATION` objects are never modified or
//!   overwritten, avoiding data loss while `qupath-rust-core` `.qpdata` transcoding/writing
//!   does not yet support serialized Java `TMAGrid` hierarchies.

use parking_lot::Mutex;
use qupath_rust_core::qpdata::{CompactObject, KIND_CELL, KIND_DETECTION, KIND_TILE};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use crate::sidecar::replace as write_file_atomic;

use crate::api::{query_param, ApiResponse};
use crate::project::{LoadedProject, ProjectEntry};
use crate::slides::{generate_uuid, OpenedSlide};
use crate::AppState;

pub const TMA_SCHEMA_VERSION: u32 = 1;
pub const KEY_CASE_ID: &str = "Case ID";
pub const LEGACY_KEY_UNIQUE_ID: &str = "Unique ID";
pub const KEY_NOTE: &str = "Note";

const MAX_GRID_DIM: usize = 500;
const MAX_CORES: usize = 25_000;

fn default_schema_version() -> u32 {
    TMA_SCHEMA_VERSION
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TmaLabelConfig {
    pub h_labels: String,
    pub v_labels: String,
    pub row_first: bool,
    #[serde(default)]
    pub diameter_px: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TmaCore {
    #[serde(default)]
    pub id: String,
    #[serde(default)]
    pub name: String,
    /// Center X in full-resolution image pixels.
    pub x: f64,
    /// Center Y in full-resolution image pixels.
    pub y: f64,
    /// Horizontal core diameter (ROI bounds width) in full-resolution image pixels.
    pub diameter_x: f64,
    /// Vertical core diameter (ROI bounds height) in full-resolution image pixels.
    pub diameter_y: f64,
    #[serde(default)]
    pub z: i32,
    #[serde(default)]
    pub t: i32,
    #[serde(default)]
    pub missing: bool,
    #[serde(default)]
    pub case_id: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct TmaGrid {
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    pub grid_width: usize,
    pub grid_height: usize,
    pub cores: Vec<TmaCore>,
    #[serde(default)]
    pub label_config: Option<TmaLabelConfig>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum TmaError {
    BadRequest(String),
    Conflict(String),
    Internal(String),
}

impl TmaError {
    fn into_response(self) -> ApiResponse {
        match self {
            Self::BadRequest(msg) => ApiResponse::err_json("400 Bad Request", msg),
            Self::Conflict(msg) => ApiResponse::err_json("409 Conflict", msg),
            Self::Internal(msg) => ApiResponse::err_json("500 Internal Server Error", msg),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct TmaTargetBinding {
    project_path: Option<String>,
    entry_id: Option<String>,
}

impl TmaTargetBinding {
    fn from_query(query: &str) -> Result<Self, TmaError> {
        Self::from_options(
            query_param(query, "project_path"),
            query_param(query, "entry_id"),
        )
    }

    fn from_options(
        project_path: Option<String>,
        entry_id: Option<String>,
    ) -> Result<Self, TmaError> {
        if let Some(ref p) = project_path {
            if p.trim().is_empty() {
                return Err(TmaError::BadRequest(
                    "'project_path' must be a non-empty string".into(),
                ));
            }
        }
        if let Some(ref id) = entry_id {
            if id.trim().is_empty() {
                return Err(TmaError::BadRequest(
                    "'entry_id' must be a non-empty string".into(),
                ));
            }
        }
        Ok(Self {
            project_path,
            entry_id,
        })
    }

    fn with_fallback(self, fallback: Self) -> Self {
        Self {
            project_path: self.project_path.or(fallback.project_path),
            entry_id: self.entry_id.or(fallback.entry_id),
        }
    }
}

#[derive(Debug, PartialEq)]
struct SaveTmaRequest {
    grid: Option<TmaGrid>,
    binding: TmaTargetBinding,
}

#[derive(Debug)]
struct ImportQptmaRequest {
    content: String,
    z: i32,
    t: i32,
    binding: TmaTargetBinding,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TmaMeasurementRow {
    pub id: String,
    pub name: String,
    pub row: usize,
    pub column: usize,
    pub missing: bool,
    pub centroid_x_px: f64,
    pub centroid_y_px: f64,
    pub values: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TmaMeasurements {
    pub total: usize,
    pub present_count: usize,
    pub missing_count: usize,
    pub calibrated: bool,
    pub columns: Vec<String>,
    pub rows: Vec<TmaMeasurementRow>,
}

/// Dispatch all `/api/slide/:idx/tma` and `/api/slide/:idx/tma/...` endpoints.
pub fn handle_tma_route(
    state: &AppState,
    slide: &OpenedSlide,
    method: &str,
    endpoint: &str,
    query: &str,
    body: &[u8],
) -> ApiResponse {
    match (method, endpoint) {
        ("GET", "tma") => handle_tma_get(state, slide, query),
        ("POST", "tma") | ("PUT", "tma") => handle_tma_save(state, slide, query, body),
        ("DELETE", "tma") => handle_tma_delete(state, slide, query, body),
        ("GET", "tma/measurements") => handle_tma_measurements(state, slide, query),
        ("GET", "tma/export-csv") => handle_tma_export_csv(state, slide, query),
        ("GET", "tma/export-qptma") => handle_tma_export_qptma(state, slide, query),
        ("POST", "tma/import-qptma") => handle_tma_import_qptma(state, slide, query, body),
        _ => ApiResponse::err_json(
            "404 Not Found",
            format!("Unknown TMA route: {method} /api/slide/{}/{endpoint}", slide.index),
        ),
    }
}

// ============================================================================
// Validation & Normalization
// ============================================================================

fn validate_grid_dimensions(grid_width: usize, grid_height: usize) -> Result<usize, String> {
    if grid_width == 0 || grid_height == 0 {
        return Err("TMA grid width and height must be >= 1".into());
    }
    if grid_width > MAX_GRID_DIM || grid_height > MAX_GRID_DIM {
        return Err(format!(
            "TMA grid dimensions exceed maximum ({MAX_GRID_DIM}×{MAX_GRID_DIM})"
        ));
    }
    let expected = grid_width
        .checked_mul(grid_height)
        .ok_or_else(|| "TMA grid dimensions overflow".to_string())?;
    if expected > MAX_CORES {
        return Err(format!("TMA grid exceeds maximum core count ({MAX_CORES})"));
    }
    Ok(expected)
}

pub fn normalize_and_validate_grid(grid: &mut TmaGrid) -> Result<(), String> {
    let expected = validate_grid_dimensions(grid.grid_width, grid.grid_height)?;
    if grid.cores.len() != expected {
        return Err(format!(
            "TMA core count ({}) does not match grid dimensions ({}×{} = {expected})",
            grid.cores.len(),
            grid.grid_width,
            grid.grid_height
        ));
    }
    if grid.schema_version != TMA_SCHEMA_VERSION {
        return Err("Unsupported TMA grid version".into());
    }
    let mut ids = BTreeSet::new();

    for (idx, core) in grid.cores.iter_mut().enumerate() {
        if core.id.trim().is_empty() {
            core.id = generate_uuid().2;
        }
        if !ids.insert(core.id.clone()) {
            return Err(format!("Duplicate TMA core ID at core #{idx}"));
        }
        if !core.x.is_finite() || !core.y.is_finite() {
            return Err(format!("Core #{idx} has non-finite center coordinates"));
        }
        if !core.diameter_x.is_finite()
            || core.diameter_x <= 0.0
            || !core.diameter_y.is_finite()
            || core.diameter_y <= 0.0
        {
            return Err(format!("Core #{idx} must have positive finite diameters"));
        }

        // Canonicalize Case ID (also migrates QuPath pre-v0.4 legacy "Unique ID").
        let meta_case = core
            .metadata
            .remove(KEY_CASE_ID)
            .or_else(|| core.metadata.remove(LEGACY_KEY_UNIQUE_ID));
        let normalized_case = core
            .case_id
            .take()
            .or(meta_case)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        core.case_id = normalized_case;

        // Drop empty metadata values cleanly.
        core.metadata
            .retain(|k, v| !k.trim().is_empty() && !v.is_empty());
    }
    Ok(())
}

// ============================================================================
// Non-Destructive Sidecar Persistence
// ============================================================================

static TMA_WRITE_LOCK: Mutex<()> = Mutex::new(());

fn slide_matches_entry(slide: &OpenedSlide, entry: &ProjectEntry) -> bool {
    entry.id == slide.entry.id
        && entry.image_path == slide.entry.image_path
        && entry.series == slide.entry.series
        && entry.qpdata_path == slide.entry.qpdata_path
}

// A grid belongs to one project entry (or one standalone image). Always validate
// the slide and optional client binding against a single project snapshot and
// derive the sidecar path from that same snapshot.
fn resolve_grid_path_in_project(
    data_dir: &Path,
    slide: &OpenedSlide,
    project: &LoadedProject,
    binding: &TmaTargetBinding,
) -> Result<PathBuf, TmaError> {
    if let Some(expected_project) = binding.project_path.as_deref() {
        if expected_project != project.path {
            return Err(TmaError::Conflict(
                "Stale TMA request: active project changed".into(),
            ));
        }
    }
    let active_entry = project.entries.get(slide.index).ok_or_else(|| {
        TmaError::Conflict("Stale TMA request: slide is not in the active project".into())
    })?;
    if !slide_matches_entry(slide, active_entry) {
        return Err(TmaError::Conflict(
            "Stale TMA request: active project slide changed".into(),
        ));
    }
    if let Some(expected_entry) = binding.entry_id.as_deref() {
        if expected_entry != active_entry.id {
            return Err(TmaError::Conflict(
                "Stale TMA request: active slide entry changed".into(),
            ));
        }
    }

    if project.is_standalone {
        if project.entries.len() != 1 || slide.index != 0 {
            return Err(TmaError::Conflict(
                "Stale TMA request: standalone slide mismatch".into(),
            ));
        }
        if !active_entry.image_path.is_empty() && active_entry.image_path != project.path {
            return Err(TmaError::Conflict(
                "Stale TMA request: standalone image mismatch".into(),
            ));
        }
        return Ok(data_dir
            .join("tma")
            .join(format!("tma_{}.json", slide.file_identity_hash())));
    }

    active_entry
        .qpdata_path
        .as_deref()
        .and_then(|path| Path::new(path).parent())
        .map(|dir| dir.join("tma-grid.json"))
        .ok_or_else(|| TmaError::Internal("Missing project entry directory".into()))
}

fn resolve_grid_path(
    state: &AppState,
    slide: &OpenedSlide,
    binding: &TmaTargetBinding,
) -> Result<PathBuf, TmaError> {
    let project = state
        .slides
        .current_project()
        .ok_or_else(|| TmaError::Conflict("Project closed".into()))?;
    resolve_grid_path_in_project(&state.data_dir, slide, &project, binding)
}

fn load_grid_from_path(path: &Path) -> Result<Option<TmaGrid>, String> {
    if !path.try_exists().map_err(|e| e.to_string())? {
        return Ok(None);
    }
    let bytes =
        fs::read(path).map_err(|e| format!("Failed to read TMA grid {}: {e}", path.display()))?;
    let mut grid: TmaGrid = serde_json::from_slice(&bytes)
        .map_err(|e| format!("Failed to parse TMA grid {}: {e}", path.display()))?;
    normalize_and_validate_grid(&mut grid)?;
    Ok(Some(grid))
}

fn load_tma_grid(
    state: &AppState,
    slide: &OpenedSlide,
    binding: &TmaTargetBinding,
) -> Result<(Option<TmaGrid>, Option<PathBuf>), TmaError> {
    let path = resolve_grid_path(state, slide, binding)?;
    let grid = load_grid_from_path(&path).map_err(TmaError::Internal)?;
    let source = grid.as_ref().map(|_| path);
    Ok((grid, source))
}

fn save_tma_grid(
    state: &AppState,
    slide: &OpenedSlide,
    grid_opt: Option<&mut TmaGrid>,
    binding: &TmaTargetBinding,
) -> Result<Option<PathBuf>, TmaError> {
    if binding.project_path.is_none() || binding.entry_id.is_none() {
        return Err(TmaError::BadRequest("A TMA write requires project_path and entry_id".into()));
    }
    let serialized = if let Some(grid) = grid_opt {
        normalize_and_validate_grid(grid).map_err(TmaError::BadRequest)?;
        let bytes = serde_json::to_vec_pretty(grid)
            .map_err(|e| TmaError::Internal(format!("Failed to serialize TMA grid: {e}")))?;
        Some(bytes)
    } else {
        None
    };

    let _guard = TMA_WRITE_LOCK.lock();
    let path = resolve_grid_path(state, slide, binding)?;
    let Some(bytes) = serialized else {
        return match fs::remove_file(&path) {
            Ok(()) => Ok(None),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(TmaError::Internal(format!("Failed to delete TMA grid: {e}"))),
        };
    };
    write_file_atomic(&path, &bytes)
        .map_err(|e| TmaError::Internal(format!("Failed to save TMA grid: {e}")))?;
    Ok(Some(path))
}

// HTTP Handlers
// ============================================================================

fn parse_optional_binding_field(
    obj: &Map<String, Value>,
    key: &str,
) -> Result<Option<String>, TmaError> {
    match obj.get(key) {
        None => Ok(None),
        Some(Value::String(s)) if !s.trim().is_empty() => Ok(Some(s.clone())),
        Some(_) => Err(TmaError::BadRequest(format!(
            "'{key}' must be a non-empty string"
        ))),
    }
}

fn parse_binding_from_obj(obj: &Map<String, Value>) -> Result<TmaTargetBinding, TmaError> {
    TmaTargetBinding::from_options(
        parse_optional_binding_field(obj, "project_path")?,
        parse_optional_binding_field(obj, "entry_id")?,
    )
}

fn handle_tma_get(state: &AppState, slide: &OpenedSlide, query: &str) -> ApiResponse {
    let binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    match load_tma_grid(state, slide, &binding) {
        Ok((grid, path)) => ApiResponse::ok_json(&json!({
            "grid": grid,
            "storage_path": path.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "source": if path.is_some() { "sidecar" } else { "none" },
        })),
        Err(e) => e.into_response(),
    }
}

fn parse_save_tma_request(body: &[u8]) -> Result<SaveTmaRequest, TmaError> {
    let val: Value = serde_json::from_slice(body)
        .map_err(|_| TmaError::BadRequest("Invalid TMA grid JSON payload".into()))?;
    let Some(obj) = val.as_object() else {
        return Err(TmaError::BadRequest(
            "TMA grid payload must be a JSON object".into(),
        ));
    };
    let binding = parse_binding_from_obj(obj)?;
    let grid = if let Some(grid_val) = obj.get("grid") {
        if grid_val.is_null() {
            None
        } else {
            let g: TmaGrid = serde_json::from_value(grid_val.clone())
                .map_err(|e| TmaError::BadRequest(format!("Invalid TMA grid object: {e}")))?;
            Some(g)
        }
    } else {
        let g: TmaGrid = serde_json::from_value(val)
            .map_err(|e| TmaError::BadRequest(format!("Invalid TMA grid object: {e}")))?;
        Some(g)
    };
    Ok(SaveTmaRequest { grid, binding })
}

#[cfg(test)]
fn parse_save_tma_payload(body: &[u8]) -> Result<Option<TmaGrid>, String> {
    parse_save_tma_request(body)
        .map(|req| req.grid)
        .map_err(|e| match e {
            TmaError::BadRequest(m) | TmaError::Conflict(m) | TmaError::Internal(m) => m,
        })
}

fn parse_import_qptma_request(body: &[u8]) -> Result<ImportQptmaRequest, TmaError> {
    let val: Value = serde_json::from_slice(body)
        .map_err(|_| TmaError::BadRequest("Invalid .qptma import request".into()))?;
    let Some(obj) = val.as_object() else {
        return Err(TmaError::BadRequest("Invalid .qptma import request".into()));
    };
    let content = obj
        .get("content")
        .and_then(Value::as_str)
        .ok_or_else(|| TmaError::BadRequest("Invalid .qptma import request".into()))?
        .to_string();
    let z = match obj.get("z") {
        None | Some(Value::Null) => 0,
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| TmaError::BadRequest("Invalid 'z' plane index".into()))?,
    };
    let t = match obj.get("t") {
        None | Some(Value::Null) => 0,
        Some(v) => v
            .as_i64()
            .and_then(|n| i32::try_from(n).ok())
            .ok_or_else(|| TmaError::BadRequest("Invalid 't' timepoint index".into()))?,
    };
    let binding = parse_binding_from_obj(obj)?;
    Ok(ImportQptmaRequest {
        content,
        z,
        t,
        binding,
    })
}

fn handle_tma_save(state: &AppState, slide: &OpenedSlide, query: &str, body: &[u8]) -> ApiResponse {
    let query_binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let mut req = match parse_save_tma_request(body) {
        Ok(r) => r,
        Err(e) => return e.into_response(),
    };
    let binding = req.binding.with_fallback(query_binding);
    if let Err(e) = resolve_grid_path(state, slide, &binding) {
        return e.into_response();
    }

    match save_tma_grid(state, slide, req.grid.as_mut(), &binding) {
        Ok(path) => ApiResponse::ok_json(&json!({
            "ok": true,
            "grid": req.grid,
            "storage_path": path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        })),
        Err(e) => e.into_response(),
    }
}

fn handle_tma_delete(
    state: &AppState,
    slide: &OpenedSlide,
    query: &str,
    body: &[u8],
) -> ApiResponse {
    let query_binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let body_binding = if body.iter().all(|b| b.is_ascii_whitespace()) {
        TmaTargetBinding::default()
    } else {
        match serde_json::from_slice::<Value>(body) {
            Ok(Value::Object(obj)) => match parse_binding_from_obj(&obj) {
                Ok(b) => b,
                Err(e) => return e.into_response(),
            },
            _ => return ApiResponse::err_json("400 Bad Request", "Invalid TMA delete payload"),
        }
    };
    let binding = body_binding.with_fallback(query_binding);

    match save_tma_grid(state, slide, None, &binding) {
        Ok(_) => ApiResponse::ok_json(&json!({ "ok": true, "grid": null })),
        Err(e) => e.into_response(),
    }
}

fn handle_tma_measurements(state: &AppState, slide: &OpenedSlide, query: &str) -> ApiResponse {
    let binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let include_missing = query_param(query, "include_missing")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let search = query_param(query, "search")
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());

    let grid = match load_tma_grid(state, slide, &binding) {
        Ok((Some(g), _)) => g,
        Ok((None, _)) => {
            return ApiResponse::ok_json(&json!({
                "total": 0,
                "present_count": 0,
                "missing_count": 0,
                "calibrated": slide.fast_meta.pixel_width_microns.is_some()
                    && slide.fast_meta.pixel_height_microns.is_some(),
                "columns": ["Core", "Row", "Column", "Case ID", "Missing"],
                "rows": [],
            }));
        }
        Err(e) => return e.into_response(),
    };

    let meas = compute_slide_tma_measurements(slide, &grid);
    let filtered_rows: Vec<Value> = meas
        .rows
        .iter()
        .filter(|r| include_missing || !r.missing)
        .filter(|r| {
            let Some(ref q) = search else { return true };
            if r.name.to_lowercase().contains(q) {
                return true;
            }
            if r.values
                .get(KEY_CASE_ID)
                .and_then(Value::as_str)
                .is_some_and(|s| s.to_lowercase().contains(q))
            {
                return true;
            }
            if r.values
                .get(KEY_NOTE)
                .and_then(Value::as_str)
                .is_some_and(|s| s.to_lowercase().contains(q))
            {
                return true;
            }
            false
        })
        .map(|r| {
            json!({
                "id": r.id,
                "name": r.name,
                "row": r.row,
                "column": r.column,
                "missing": r.missing,
                "centroid_x_px": r.centroid_x_px,
                "centroid_y_px": r.centroid_y_px,
                "values": r.values,
            })
        })
        .collect();

    ApiResponse::ok_json(&json!({
        "total": filtered_rows.len(),
        "present_count": meas.present_count,
        "missing_count": meas.missing_count,
        "calibrated": meas.calibrated,
        "columns": meas.columns,
        "rows": filtered_rows,
    }))
}

fn handle_tma_export_csv(state: &AppState, slide: &OpenedSlide, query: &str) -> ApiResponse {
    let binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let include_missing = query_param(query, "include_missing")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);

    let grid = match load_tma_grid(state, slide, &binding) {
        Ok((Some(g), _)) => g,
        Ok((None, _)) => {
            return ApiResponse::err_json("404 Not Found", "Slide has no TMA grid to export");
        }
        Err(e) => return e.into_response(),
    };

    let meas = compute_slide_tma_measurements(slide, &grid);
    let csv = format_measurements_csv(&meas, include_missing);
    let filename = format!("{}_tma_measurements.csv", safe_filename(&slide.entry.name));

    ApiResponse {
        status: "200 OK",
        content_type: "text/csv; charset=utf-8",
        headers: vec![(
            "Content-Disposition".into(),
            format!("attachment; filename=\"{filename}\""),
        )],
        body: csv.into_bytes(),
        shutdown_after_reply: false,
    }
}

fn handle_tma_export_qptma(state: &AppState, slide: &OpenedSlide, query: &str) -> ApiResponse {
    let binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let grid = match load_tma_grid(state, slide, &binding) {
        Ok((Some(g), _)) => g,
        Ok((None, _)) => {
            return ApiResponse::err_json("404 Not Found", "Slide has no TMA grid to export");
        }
        Err(e) => return e.into_response(),
    };

    let text = format_qptma(&grid, &slide.entry.image_path, &slide.entry.name);
    let filename = format!("{}.qptma", safe_filename(&slide.entry.name));

    ApiResponse {
        status: "200 OK",
        content_type: "text/tab-separated-values; charset=utf-8",
        headers: vec![(
            "Content-Disposition".into(),
            format!("attachment; filename=\"{filename}\""),
        )],
        body: text.into_bytes(),
        shutdown_after_reply: false,
    }
}

fn handle_tma_import_qptma(
    state: &AppState,
    slide: &OpenedSlide,
    query: &str,
    body: &[u8],
) -> ApiResponse {
    let query_binding = match TmaTargetBinding::from_query(query) {
        Ok(b) => b,
        Err(e) => return e.into_response(),
    };
    let req = match parse_import_qptma_request(body) {
        Ok(p) => p,
        Err(e) => return e.into_response(),
    };
    let binding = req.binding.with_fallback(query_binding);
    if let Err(e) = resolve_grid_path(state, slide, &binding) {
        return e.into_response();
    }
    let mut grid = match parse_qptma(&req.content, req.z, req.t) {
        Ok(g) => g,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    match save_tma_grid(state, slide, Some(&mut grid), &binding) {
        Ok(path) => ApiResponse::ok_json(&json!({
            "ok": true,
            "grid": grid,
            "storage_path": path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        })),
        Err(e) => e.into_response(),
    }
}

// ============================================================================
// Measurements Computation (Real Object Containment Only)
// ============================================================================

#[derive(Clone, Copy)]
struct CoreGeom {
    cx: f64,
    cy: f64,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    inv_rx: f64,
    inv_ry: f64,
    z: i32,
    t: i32,
}

impl CoreGeom {
    fn from_core(c: &TmaCore) -> Self {
        let rx = (c.diameter_x * 0.5).max(1e-6);
        let ry = (c.diameter_y * 0.5).max(1e-6);
        Self {
            cx: c.x,
            cy: c.y,
            min_x: c.x - rx,
            min_y: c.y - ry,
            max_x: c.x + rx,
            max_y: c.y + ry,
            inv_rx: 1.0 / rx,
            inv_ry: 1.0 / ry,
            z: c.z,
            t: c.t,
        }
    }

    #[inline]
    fn contains(&self, x: f64, y: f64, z: i32, t: i32) -> bool {
        if self.z != z || self.t != t {
            return false;
        }
        if x < self.min_x || x > self.max_x || y < self.min_y || y > self.max_y {
            return false;
        }
        let dx = (x - self.cx) * self.inv_rx;
        let dy = (y - self.cy) * self.inv_ry;
        dx * dx + dy * dy <= 1.0
    }
}

struct CoreCounts {
    det_total: usize,
    unclassified: usize,
    ann_total: usize,
    class_counts: Vec<usize>,
}

impl CoreCounts {
    fn new(n_classes: usize) -> Self {
        Self {
            det_total: 0,
            unclassified: 0,
            ann_total: 0,
            class_counts: vec![0; n_classes],
        }
    }

    fn merge(&mut self, other: &CoreCounts) {
        self.det_total += other.det_total;
        self.unclassified += other.unclassified;
        self.ann_total += other.ann_total;
        for (dst, &src) in self.class_counts.iter_mut().zip(other.class_counts.iter()) {
            *dst += src;
        }
    }
}

fn compute_slide_tma_measurements(slide: &OpenedSlide, grid: &TmaGrid) -> TmaMeasurements {
    let _pin = slide.pin_store();
    // Canonical lock order: store -> live (never invert).
    let store_opt = slide.store.read().clone();
    let live = slide.live.read();

    let pw = slide
        .fast_meta
        .pixel_width_microns
        .filter(|v| v.is_finite() && *v > 0.0);
    let ph = slide
        .fast_meta
        .pixel_height_microns
        .filter(|v| v.is_finite() && *v > 0.0);

    let class_names: Vec<String> = live.classes.iter().map(|c| c.name.clone()).collect();
    let ann_points: Vec<(f64, f64, i32, i32)> = live
        .annotations
        .iter()
        .map(|a| (a.centroid[0] as f64, a.centroid[1] as f64, a.z, a.t))
        .collect();
    let objs: &[CompactObject] = store_opt.as_ref().map(|s| s.objects()).unwrap_or(&[]);
    let overrides: &[i32] = if live.object_class_overrides.len() == objs.len() {
        live.object_class_overrides.as_slice()
    } else {
        &[]
    };

    compute_tma_measurements_from_slice(grid, objs, overrides, &class_names, &ann_points, pw, ph)
}

pub fn compute_tma_measurements_from_slice(
    grid: &TmaGrid,
    objs: &[CompactObject],
    class_overrides: &[i32],
    class_names: &[String],
    annotation_centroids: &[(f64, f64, i32, i32)],
    pixel_width_um: Option<f64>,
    pixel_height_um: Option<f64>,
) -> TmaMeasurements {
    let n_cores = grid.cores.len();
    let n_classes = class_names.len();
    let geoms: Vec<CoreGeom> = grid.cores.iter().map(CoreGeom::from_core).collect();

    let mut union_min_x = f64::INFINITY;
    let mut union_min_y = f64::INFINITY;
    let mut union_max_x = f64::NEG_INFINITY;
    let mut union_max_y = f64::NEG_INFINITY;
    for g in &geoms {
        union_min_x = union_min_x.min(g.min_x);
        union_min_y = union_min_y.min(g.min_y);
        union_max_x = union_max_x.max(g.max_x);
        union_max_y = union_max_y.max(g.max_y);
    }

    let has_overrides = class_overrides.len() == objs.len() && !objs.is_empty();

    let mut counts: Vec<CoreCounts> = if n_cores == 0 || objs.is_empty() {
        (0..n_cores).map(|_| CoreCounts::new(n_classes)).collect()
    } else if objs.len() >= 32_768 {
        qupath_rust_core::init_rayon_once();
        const CHUNK: usize = 16_384;
        objs.par_chunks(CHUNK)
            .enumerate()
            .fold(
                || (0..n_cores).map(|_| CoreCounts::new(n_classes)).collect::<Vec<_>>(),
                |mut acc, (chunk_idx, chunk)| {
                    let base = chunk_idx * CHUNK;
                    accumulate_objects_chunk(
                        chunk,
                        base,
                        has_overrides,
                        class_overrides,
                        n_classes,
                        &geoms,
                        union_min_x,
                        union_min_y,
                        union_max_x,
                        union_max_y,
                        &mut acc,
                    );
                    acc
                },
            )
            .reduce(
                || (0..n_cores).map(|_| CoreCounts::new(n_classes)).collect::<Vec<_>>(),
                |mut a, b| {
                    for (dst, src) in a.iter_mut().zip(b.iter()) {
                        dst.merge(src);
                    }
                    a
                },
            )
    } else {
        let mut acc: Vec<CoreCounts> = (0..n_cores).map(|_| CoreCounts::new(n_classes)).collect();
        accumulate_objects_chunk(
            objs,
            0,
            has_overrides,
            class_overrides,
            n_classes,
            &geoms,
            union_min_x,
            union_min_y,
            union_max_x,
            union_max_y,
            &mut acc,
        );
        acc
    };

    for &(ax, ay, az, at) in annotation_centroids {
        if ax < union_min_x || ax > union_max_x || ay < union_min_y || ay > union_max_y {
            continue;
        }
        for (ci, g) in geoms.iter().enumerate() {
            if g.contains(ax, ay, az, at) {
                counts[ci].ann_total += 1;
            }
        }
    }

    // Only emit per-class columns for classes actually present in at least one core.
    let active_classes: Vec<usize> = (0..n_classes)
        .filter(|&cls_i| counts.iter().any(|c| c.class_counts[cls_i] > 0))
        .collect();
    let has_unclassified = counts.iter().any(|c| c.unclassified > 0);

    // Collect metadata keys across all cores (Note first, then alphabetical).
    let mut has_note = false;
    let mut extra_meta_keys: BTreeSet<String> = BTreeSet::new();
    for core in &grid.cores {
        for key in core.metadata.keys() {
            if key == KEY_NOTE {
                has_note = true;
            } else if key != KEY_CASE_ID && key != LEGACY_KEY_UNIQUE_ID {
                extra_meta_keys.insert(key.clone());
            }
        }
    }

    let calibrated = pixel_width_um.is_some() && pixel_height_um.is_some();
    let mut columns = vec![
        "Core".to_string(),
        "Row".to_string(),
        "Column".to_string(),
        KEY_CASE_ID.to_string(),
        "Missing".to_string(),
    ];
    if calibrated {
        columns.push("Centroid X µm".to_string());
        columns.push("Centroid Y µm".to_string());
        columns.push("Diameter µm".to_string());
        columns.push("Area µm²".to_string());
    } else {
        columns.push("Centroid X px".to_string());
        columns.push("Centroid Y px".to_string());
        columns.push("Diameter px".to_string());
        columns.push("Area px²".to_string());
    }
    columns.push("Num Detections".to_string());
    if calibrated {
        columns.push("Detections / mm²".to_string());
    }
    for &cls_i in &active_classes {
        let cname = &class_names[cls_i];
        columns.push(format!("Num {cname}"));
        columns.push(format!("{cname} %"));
    }
    if has_unclassified && !active_classes.is_empty() {
        columns.push("Num Unclassified".to_string());
    }
    columns.push("Num Annotations".to_string());
    if has_note {
        columns.push(KEY_NOTE.to_string());
    }
    for key in &extra_meta_keys {
        columns.push(key.clone());
    }

    let mut present_count = 0usize;
    let mut missing_count = 0usize;
    let mut rows = Vec::with_capacity(n_cores);

    for (ci, core) in grid.cores.iter().enumerate() {
        let row_num = ci / grid.grid_width + 1;
        let col_num = ci % grid.grid_width + 1;
        if core.missing {
            missing_count += 1;
        } else {
            present_count += 1;
        }

        let rx_px = core.diameter_x * 0.5;
        let ry_px = core.diameter_y * 0.5;
        let area_px2 = std::f64::consts::PI * rx_px * ry_px;
        let mean_diam_px = (core.diameter_x + core.diameter_y) * 0.5;
        let c = &counts[ci];

        let mut vals = Map::new();
        vals.insert("Core".into(), json!(core.name));
        vals.insert("Row".into(), json!(row_num));
        vals.insert("Column".into(), json!(col_num));
        vals.insert(
            KEY_CASE_ID.into(),
            json!(core.case_id.as_deref().unwrap_or("")),
        );
        vals.insert(
            "Missing".into(),
            json!(if core.missing { "true" } else { "false" }),
        );

        if let (Some(pw), Some(ph)) = (pixel_width_um, pixel_height_um) {
            let cx_um = core.x * pw;
            let cy_um = core.y * ph;
            let diam_um = ((core.diameter_x * pw) + (core.diameter_y * ph)) * 0.5;
            let area_um2 = area_px2 * pw * ph;
            let area_mm2 = area_um2 / 1_000_000.0;
            vals.insert("Centroid X µm".into(), json!(round2(cx_um)));
            vals.insert("Centroid Y µm".into(), json!(round2(cy_um)));
            vals.insert("Diameter µm".into(), json!(round2(diam_um)));
            vals.insert("Area µm²".into(), json!(round2(area_um2)));
            vals.insert("Num Detections".into(), json!(c.det_total));
            let density = if area_mm2 > 0.0 {
                json!(round2(c.det_total as f64 / area_mm2))
            } else {
                Value::Null
            };
            vals.insert("Detections / mm²".into(), density);
        } else {
            vals.insert("Centroid X px".into(), json!(round2(core.x)));
            vals.insert("Centroid Y px".into(), json!(round2(core.y)));
            vals.insert("Diameter px".into(), json!(round2(mean_diam_px)));
            vals.insert("Area px²".into(), json!(round2(area_px2)));
            vals.insert("Num Detections".into(), json!(c.det_total));
        }

        for &cls_i in &active_classes {
            let cname = &class_names[cls_i];
            let n = c.class_counts[cls_i];
            vals.insert(format!("Num {cname}"), json!(n));
            if c.det_total > 0 {
                let pct = (n as f64 / c.det_total as f64) * 100.0;
                vals.insert(format!("{cname} %"), json!(round2(pct)));
            } else {
                // Never fabricate 0% or NaN when a core contains zero detections.
                vals.insert(format!("{cname} %"), Value::Null);
            }
        }
        if has_unclassified && !active_classes.is_empty() {
            vals.insert("Num Unclassified".into(), json!(c.unclassified));
        }
        vals.insert("Num Annotations".into(), json!(c.ann_total));

        if has_note {
            vals.insert(
                KEY_NOTE.into(),
                json!(core.metadata.get(KEY_NOTE).map(String::as_str).unwrap_or("")),
            );
        }
        for key in &extra_meta_keys {
            vals.insert(
                key.clone(),
                json!(core.metadata.get(key).map(String::as_str).unwrap_or("")),
            );
        }

        rows.push(TmaMeasurementRow {
            id: core.id.clone(),
            name: core.name.clone(),
            row: row_num,
            column: col_num,
            missing: core.missing,
            centroid_x_px: core.x,
            centroid_y_px: core.y,
            values: vals,
        });
    }

    TmaMeasurements {
        total: rows.len(),
        present_count,
        missing_count,
        calibrated,
        columns,
        rows,
    }
}

#[allow(clippy::too_many_arguments)]
fn accumulate_objects_chunk(
    chunk: &[CompactObject],
    base_idx: usize,
    has_overrides: bool,
    class_overrides: &[i32],
    n_classes: usize,
    geoms: &[CoreGeom],
    union_min_x: f64,
    union_min_y: f64,
    union_max_x: f64,
    union_max_y: f64,
    acc: &mut [CoreCounts],
) {
    for (j, o) in chunk.iter().enumerate() {
        if !matches!(o.kind, KIND_CELL | KIND_DETECTION | KIND_TILE) {
            continue;
        }
        let ox = o.centroid_x as f64;
        let oy = o.centroid_y as f64;
        if ox < union_min_x || ox > union_max_x || oy < union_min_y || oy > union_max_y {
            continue;
        }
        let cidx = if has_overrides {
            class_overrides[base_idx + j]
        } else {
            o.class_idx
        };
        for (ci, g) in geoms.iter().enumerate() {
            if g.contains(ox, oy, o.z, o.t) {
                acc[ci].det_total += 1;
                if cidx >= 0 && (cidx as usize) < n_classes {
                    acc[ci].class_counts[cidx as usize] += 1;
                } else {
                    acc[ci].unclassified += 1;
                }
            }
        }
    }
}

#[inline]
fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

// ============================================================================
// CSV & QuPath `.qptma` Import / Export
// ============================================================================

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

pub fn format_measurements_csv(meas: &TmaMeasurements, include_missing: bool) -> String {
    let mut out = String::new();
    for (i, col) in meas.columns.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&csv_escape(col));
    }
    out.push('\n');

    for row in &meas.rows {
        if !include_missing && row.missing {
            continue;
        }
        for (i, col) in meas.columns.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            match row.values.get(col) {
                None | Some(Value::Null) => {}
                Some(Value::String(s)) => out.push_str(&csv_escape(s)),
                Some(Value::Bool(b)) => out.push_str(if *b { "true" } else { "false" }),
                Some(Value::Number(n)) => out.push_str(&n.to_string()),
                Some(other) => out.push_str(&csv_escape(&other.to_string())),
            }
        }
        out.push('\n');
    }
    out
}

fn tsv_sanitize(s: &str) -> String {
    s.replace(['\t', '\r', '\n'], " ")
}

/// Export TMA grid in QuPath's `.qptma` tab-delimited format (compatible with
/// `qupath.lib.gui.tma.TMADataIO.importDearrayedTMAData`).
pub fn format_qptma(grid: &TmaGrid, image_path: &str, image_name: &str) -> String {
    let mut extra_keys: BTreeSet<String> = BTreeSet::new();
    for core in &grid.cores {
        for k in core.metadata.keys() {
            if k != KEY_CASE_ID && k != LEGACY_KEY_UNIQUE_ID {
                extra_keys.insert(k.clone());
            }
        }
    }
    let extra_vec: Vec<String> = extra_keys.into_iter().collect();

    let mut out = String::new();
    out.push_str(&tsv_sanitize(image_path));
    out.push('\n');
    out.push_str(&tsv_sanitize(image_name));
    out.push_str("\n\n");
    out.push_str(&format!("TMA grid width: {}\n", grid.grid_width));
    out.push_str(&format!("TMA grid height: {}\n", grid.grid_height));

    out.push_str("Core name\tX\tY\tWidth\tHeight\tPresent\tCase ID");
    for k in &extra_vec {
        out.push('\t');
        out.push_str(&tsv_sanitize(k));
    }
    out.push('\n');

    for core in &grid.cores {
        let bx = core.x - core.diameter_x * 0.5;
        let by = core.y - core.diameter_y * 0.5;
        let case_id = core.case_id.as_deref().unwrap_or("");
        let present = if core.missing { "false" } else { "true" };
        out.push_str(&format!(
            "{}\t{:.2}\t{:.2}\t{:.2}\t{:.2}\t{}\t{}",
            tsv_sanitize(&core.name),
            bx,
            by,
            core.diameter_x,
            core.diameter_y,
            present,
            tsv_sanitize(case_id)
        ));
        for k in &extra_vec {
            out.push('\t');
            if let Some(v) = core.metadata.get(k) {
                out.push_str(&tsv_sanitize(v));
            }
        }
        out.push('\n');
    }
    out
}

/// Import a QuPath `.qptma` file exported by Classic QuPath (`TMADataIO`) or QuPath-Rust.
pub fn parse_qptma(content: &str, default_z: i32, default_t: i32) -> Result<TmaGrid, String> {
    let mut grid_width: Option<usize> = None;
    let mut grid_height: Option<usize> = None;
    let lines: Vec<&str> = content.lines().collect();
    let mut header_idx: Option<usize> = None;

    for (i, raw) in lines.iter().enumerate() {
        let trimmed = raw.trim();
        if let Some(rest) = trimmed.strip_prefix("TMA grid width:") {
            let parsed = rest
                .trim()
                .parse::<usize>()
                .map_err(|_| "Invalid 'TMA grid width:' header in .qptma".to_string())?;
            grid_width = Some(parsed);
        } else if let Some(rest) = trimmed.strip_prefix("TMA grid height:") {
            let parsed = rest
                .trim()
                .parse::<usize>()
                .map_err(|_| "Invalid 'TMA grid height:' header in .qptma".to_string())?;
            grid_height = Some(parsed);
        } else if grid_width.is_some()
            && grid_height.is_some()
            && (trimmed.contains('\t') || trimmed.contains(','))
            && trimmed.to_lowercase().contains("core name")
        {
            header_idx = Some(i);
            break;
        }
    }

    let gw = grid_width.ok_or_else(|| "Missing 'TMA grid width:' header in .qptma".to_string())?;
    let gh =
        grid_height.ok_or_else(|| "Missing 'TMA grid height:' header in .qptma".to_string())?;
    // Validate dimensions against MAX_GRID_DIM, MAX_CORES, and overflow BEFORE any allocation.
    let expected = validate_grid_dimensions(gw, gh)?;
    let h_idx = header_idx
        .ok_or_else(|| "Missing core table header ('Core name...') in .qptma".to_string())?;

    let header_line = lines[h_idx];
    let delim = if header_line.contains('\t') { '\t' } else { ',' };
    let headers: Vec<String> = header_line
        .split(delim)
        .map(|s| s.trim().trim_matches('"').to_string())
        .collect();

    let col_idx = |targets: &[&str]| -> Option<usize> {
        headers
            .iter()
            .position(|h| targets.iter().any(|t| h.eq_ignore_ascii_case(t)))
    };

    let idx_name = col_idx(&["Core name", "Name"])
        .ok_or_else(|| "Missing 'Core name' column in .qptma".to_string())?;
    let idx_x = col_idx(&["X"]).ok_or_else(|| "Missing 'X' column in .qptma".to_string())?;
    let idx_y = col_idx(&["Y"]).ok_or_else(|| "Missing 'Y' column in .qptma".to_string())?;
    let idx_w = col_idx(&["Width"]).ok_or_else(|| "Missing 'Width' column in .qptma".to_string())?;
    let idx_h =
        col_idx(&["Height"]).ok_or_else(|| "Missing 'Height' column in .qptma".to_string())?;
    let idx_present = col_idx(&["Present"]);
    let idx_missing = col_idx(&["Missing"]);
    let idx_case = col_idx(&[KEY_CASE_ID, LEGACY_KEY_UNIQUE_ID]);

    let standard_cols: BTreeSet<usize> = [
        Some(idx_name),
        Some(idx_x),
        Some(idx_y),
        Some(idx_w),
        Some(idx_h),
        idx_present,
        idx_missing,
        idx_case,
    ]
    .into_iter()
    .flatten()
    .collect();

    let remaining_lines = lines.len().saturating_sub(h_idx + 1);
    let mut cores = Vec::with_capacity(expected.min(remaining_lines));
    for line in &lines[(h_idx + 1)..] {
        if line.trim().is_empty() {
            continue;
        }
        if cores.len() >= expected {
            return Err(format!(
                "TMA core count exceeds grid dimensions ({gw}×{gh} = {expected})"
            ));
        }
        let fields: Vec<&str> = line.split(delim).collect();
        let get = |idx: usize| -> &str {
            fields
                .get(idx)
                .map(|s| s.trim().trim_matches('"'))
                .unwrap_or("")
        };
        let name = get(idx_name).to_string();
        let x: f64 = get(idx_x)
            .parse()
            .map_err(|_| format!("Invalid X coordinate for core '{name}'"))?;
        let y: f64 = get(idx_y)
            .parse()
            .map_err(|_| format!("Invalid Y coordinate for core '{name}'"))?;
        let w: f64 = get(idx_w)
            .parse()
            .map_err(|_| format!("Invalid Width for core '{name}'"))?;
        let h: f64 = get(idx_h)
            .parse()
            .map_err(|_| format!("Invalid Height for core '{name}'"))?;

        let missing = if let Some(pi) = idx_present {
            let v = get(pi);
            v.eq_ignore_ascii_case("false") || v == "0"
        } else if let Some(mi) = idx_missing {
            let v = get(mi);
            v.eq_ignore_ascii_case("true") || v == "1"
        } else {
            false
        };

        let case_id = idx_case
            .map(|ci| get(ci).trim().to_string())
            .filter(|s| !s.is_empty());

        let mut metadata = BTreeMap::new();
        for (ci, header_name) in headers.iter().enumerate() {
            if standard_cols.contains(&ci) || header_name.is_empty() {
                continue;
            }
            let val = get(ci);
            if !val.is_empty() {
                metadata.insert(header_name.clone(), val.to_string());
            }
        }

        cores.push(TmaCore {
            id: generate_uuid().2,
            name,
            x: x + w * 0.5,
            y: y + h * 0.5,
            diameter_x: w,
            diameter_y: h,
            z: default_z,
            t: default_t,
            missing,
            case_id,
            metadata,
        });
    }

    let mut grid = TmaGrid {
        schema_version: TMA_SCHEMA_VERSION,
        grid_width: gw,
        grid_height: gh,
        cores,
        label_config: None,
    };
    normalize_and_validate_grid(&mut grid)?;
    Ok(grid)
}

fn safe_filename(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if s.is_empty() {
        "slide".to_string()
    } else {
        s
    }
}

// ============================================================================
// Focused Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;

    fn sample_grid() -> TmaGrid {
        let mut meta_a1 = BTreeMap::new();
        meta_a1.insert(KEY_NOTE.into(), "Tumor margin".into());
        meta_a1.insert("Tissue".into(), "Breast".into());
        TmaGrid {
            schema_version: TMA_SCHEMA_VERSION,
            grid_width: 2,
            grid_height: 1,
            cores: vec![
                TmaCore {
                    id: "core-a1".into(),
                    name: "A-1".into(),
                    x: 100.0,
                    y: 100.0,
                    diameter_x: 100.0,
                    diameter_y: 100.0,
                    z: 0,
                    t: 0,
                    missing: false,
                    case_id: Some("P-001".into()),
                    metadata: meta_a1,
                },
                TmaCore {
                    id: "core-a2".into(),
                    name: "A-2".into(),
                    x: 300.0,
                    y: 100.0,
                    diameter_x: 100.0,
                    diameter_y: 100.0,
                    z: 0,
                    t: 0,
                    missing: true,
                    case_id: None,
                    metadata: BTreeMap::new(),
                },
            ],
            label_config: Some(TmaLabelConfig {
                h_labels: "1-2".into(),
                v_labels: "A-A".into(),
                row_first: true,
                diameter_px: Some(100.0),
            }),
        }
    }

    fn make_cell(x: f32, y: f32, class_idx: i32, z: i32, t: i32) -> CompactObject {
        CompactObject {
            kind: KIND_CELL,
            class_idx,
            centroid_x: x,
            centroid_y: y,
            z,
            t,
            ..Zeroable::zeroed()
        }
    }

    #[test]
    fn validate_rejects_mismatched_dimensions_and_bad_diameter() {
        let mut g = sample_grid();
        g.grid_width = 3;
        assert!(normalize_and_validate_grid(&mut g).is_err());

        let mut g2 = sample_grid();
        g2.cores[0].diameter_x = 0.0;
        assert!(normalize_and_validate_grid(&mut g2).is_err());

        let mut g3 = sample_grid();
        g3.cores[0].x = f64::NAN;
        assert!(normalize_and_validate_grid(&mut g3).is_err());
    }

    #[test]
    fn qptma_round_trip_preserves_geometry_missing_case_id_and_metadata() {
        let original = sample_grid();
        let exported = format_qptma(&original, "/slides/tma.ome.tif", "tma.ome.tif");
        assert!(exported.contains("TMA grid width: 2"));
        assert!(exported.contains("TMA grid height: 1"));
        assert!(exported.contains("A-1\t50.00\t50.00\t100.00\t100.00\ttrue\tP-001"));
        assert!(exported.contains("A-2\t250.00\t50.00\t100.00\t100.00\tfalse\t"));

        let imported = parse_qptma(&exported, 0, 0).expect("parse_qptma should succeed");
        assert_eq!(imported.grid_width, 2);
        assert_eq!(imported.grid_height, 1);
        assert_eq!(imported.cores.len(), 2);
        assert_eq!(imported.cores[0].name, "A-1");
        assert!((imported.cores[0].x - 100.0).abs() < 1e-6);
        assert!((imported.cores[0].y - 100.0).abs() < 1e-6);
        assert_eq!(imported.cores[0].case_id.as_deref(), Some("P-001"));
        assert_eq!(
            imported.cores[0].metadata.get(KEY_NOTE).map(String::as_str),
            Some("Tumor margin")
        );
        assert_eq!(
            imported.cores[0].metadata.get("Tissue").map(String::as_str),
            Some("Breast")
        );
        assert!(!imported.cores[0].missing);
        assert!(imported.cores[1].missing);
    }

    #[test]
    fn measurements_respect_ellipse_bounds_overrides_planes_and_null_percentages() {
        let grid = sample_grid();
        let objs = vec![
            make_cell(100.0, 100.0, 0, 0, 0), // inside A-1, Tumor
            make_cell(120.0, 100.0, 1, 0, 0), // inside A-1, Stroma (overridden -> Tumor)
            make_cell(145.0, 145.0, 0, 0, 0), // inside A-1 bbox, outside circle!
            make_cell(100.0, 100.0, 0, 1, 0), // different Z plane -> excluded
            make_cell(100.0, 110.0, -1, 0, 0), // inside A-1, unclassified
        ];
        let overrides = vec![0, 0, 0, 0, -1];
        let classes = vec!["Tumor".into(), "Stroma".into()];
        let anns = vec![(105.0, 95.0, 0, 0)];

        let meas = compute_tma_measurements_from_slice(
            &grid,
            &objs,
            &overrides,
            &classes,
            &anns,
            Some(0.5),
            Some(0.5),
        );

        assert!(meas.calibrated);
        assert_eq!(meas.present_count, 1);
        assert_eq!(meas.missing_count, 1);
        assert!(meas.columns.contains(&"Num Tumor".to_string()));
        assert!(meas.columns.contains(&"Tumor %".to_string()));
        assert!(!meas.columns.contains(&"Num Stroma".to_string()));
        assert!(meas.columns.contains(&"Num Unclassified".to_string()));

        let row0 = &meas.rows[0];
        assert_eq!(row0.values.get("Num Detections"), Some(&json!(3)));
        assert_eq!(row0.values.get("Num Tumor"), Some(&json!(2)));
        assert_eq!(row0.values.get("Num Unclassified"), Some(&json!(1)));
        assert_eq!(row0.values.get("Num Annotations"), Some(&json!(1)));
        // 2 / 3 * 100 = 66.67
        assert_eq!(row0.values.get("Tumor %"), Some(&json!(66.67)));

        // Core A-2 has 0 detections -> Tumor % must be Null (never misleading 0% or NaN)
        let row1 = &meas.rows[1];
        assert_eq!(row1.values.get("Num Detections"), Some(&json!(0)));
        assert_eq!(row1.values.get("Tumor %"), Some(&Value::Null));

        let csv_all = format_measurements_csv(&meas, true);
        assert_eq!(csv_all.lines().count(), 3);
        let csv_present = format_measurements_csv(&meas, false);
        assert_eq!(csv_present.lines().count(), 2);
    }

    #[test]
    fn atomic_sidecar_write_and_reload() {
        let dir = std::env::temp_dir().join(format!(
            "qupath_tma_test_{}_{}",
            std::process::id(),
            generate_uuid().0
        ));
        let path = dir.join("tma-grid.json");
        let mut g = sample_grid();
        normalize_and_validate_grid(&mut g).unwrap();
        let bytes = serde_json::to_vec_pretty(&g).unwrap();
        write_file_atomic(&path, &bytes).unwrap();
        let loaded = load_grid_from_path(&path).unwrap().expect("grid should load");
        assert_eq!(loaded, g);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn parse_save_payload_accepts_wrapped_null_and_raw_grid() {
        let g = sample_grid();
        let wrapped = serde_json::to_vec(&json!({ "grid": &g })).unwrap();
        assert_eq!(parse_save_tma_payload(&wrapped).unwrap(), Some(g.clone()));

        let null_wrapped = br#"{"grid":null}"#;
        assert_eq!(parse_save_tma_payload(null_wrapped).unwrap(), None);

        let raw = serde_json::to_vec(&g).unwrap();
        assert_eq!(parse_save_tma_payload(&raw).unwrap(), Some(g));

        assert!(parse_save_tma_payload(br#"{"foo":1}"#).is_err());
    }

    #[test]
    fn parse_qptma_rejects_excessive_and_overflowing_headers_before_allocation() {
        let cases = [
            "TMA grid width: 0\nTMA grid height: 2\nCore name\tX\tY\tWidth\tHeight\n",
            "TMA grid width: 501\nTMA grid height: 1\nCore name\tX\tY\tWidth\tHeight\n",
            "TMA grid width: 1\nTMA grid height: 501\nCore name\tX\tY\tWidth\tHeight\n",
            "TMA grid width: 500\nTMA grid height: 500\nCore name\tX\tY\tWidth\tHeight\n",
            "TMA grid width: 18446744073709551615\nTMA grid height: 2\nCore name\tX\tY\tWidth\tHeight\n",
            "TMA grid width: 999999999999999999999999999999\nTMA grid height: 2\nCore name\tX\tY\tWidth\tHeight\n",
        ];
        for raw in cases {
            assert!(
                parse_qptma(raw, 0, 0).is_err(),
                "expected parse_qptma to reject header: {raw}"
            );
        }

        // Extra body rows beyond declared gw*gh must also be rejected early.
        let extra = "TMA grid width: 1\nTMA grid height: 1\nCore name\tX\tY\tWidth\tHeight\nA-1\t0\t0\t50\t50\nA-2\t60\t0\t50\t50\n";
        assert!(parse_qptma(extra, 0, 0).is_err());
    }

    fn make_test_state(data_dir: PathBuf) -> AppState {
        AppState {
            bundle: crate::bundle::Bundle::from_directory(PathBuf::new()),
            slides: std::sync::Arc::new(crate::slides::SlideManager::new(data_dir.clone())),
            data_dir,
            token: "test-token".into(),
            port: 0,
            headless: true,
            shutdown: std::sync::atomic::AtomicBool::new(false),
            window: crate::webview::WindowHandle::new(),
        }
    }

    fn make_loaded_project(
        path: &Path,
        dir: &Path,
        is_standalone: bool,
        entries: Vec<ProjectEntry>,
    ) -> LoadedProject {
        LoadedProject {
            name: "TestProject".into(),
            path: path.to_string_lossy().into_owned(),
            dir: dir.to_string_lossy().into_owned(),
            is_standalone,
            legacy_tiff_hash: None,
            entries,
            classifiers: Vec::new(),
            classes: Vec::new(),
        }
    }

    #[test]
    fn save_import_and_delete_bind_project_and_entry_and_reject_stale_requests() {
        let root = std::env::temp_dir().join(format!(
            "qupath_tma_bind_{}_{}",
            std::process::id(),
            generate_uuid().0
        ));
        let data_dir = root.join("app_data");
        let proj_a_dir = root.join("proj_a");
        let proj_b_dir = root.join("proj_b");
        let proj_a_path = proj_a_dir.join("project.qpproj");
        let proj_b_path = proj_b_dir.join("project.qpproj");
        let qp_a = proj_a_dir.join("data").join("1").join("data.qpdata");
        let qp_b = proj_b_dir.join("data").join("1").join("data.qpdata");

        let state = make_test_state(data_dir.clone());
        let slide_a = OpenedSlide::new_for_test(qp_a);
        let slide_b = OpenedSlide::new_for_test(qp_b);

        state.slides.set_project(make_loaded_project(
            &proj_a_path,
            &proj_a_dir,
            false,
            vec![slide_a.entry.clone()],
        ));

        let g_a = sample_grid();
        let save_ok_body = serde_json::to_vec(&json!({
            "grid": &g_a,
            "project_path": proj_a_path.to_string_lossy(),
            "entry_id": &slide_a.entry.id,
        }))
        .unwrap();
        let unbound = handle_tma_route(&state, &slide_a, "POST", "tma", "", br#"{"grid":null}"#);
        assert_eq!(unbound.status, "400 Bad Request");
        let resp_ok = handle_tma_route(&state, &slide_a, "POST", "tma", "", &save_ok_body);
        assert_eq!(resp_ok.status, "200 OK");
        let tma_a = proj_a_dir.join("data").join("1").join("tma-grid.json");
        assert!(tma_a.is_file());

        // Mismatched project_path or entry_id is rejected BEFORE writing.
        let mut g_other = sample_grid();
        g_other.cores[0].name = "WRONG".into();
        let bad_proj_body = serde_json::to_vec(&json!({
            "grid": &g_other,
            "project_path": proj_b_path.to_string_lossy(),
            "entry_id": &slide_a.entry.id,
        }))
        .unwrap();
        let resp_bad_proj = handle_tma_route(&state, &slide_a, "POST", "tma", "", &bad_proj_body);
        assert_eq!(resp_bad_proj.status, "409 Conflict");

        let bad_entry_body = serde_json::to_vec(&json!({
            "grid": &g_other,
            "project_path": proj_a_path.to_string_lossy(),
            "entry_id": "other-entry",
        }))
        .unwrap();
        let resp_bad_entry = handle_tma_route(&state, &slide_a, "POST", "tma", "", &bad_entry_body);
        assert_eq!(resp_bad_entry.status, "409 Conflict");

        // Stale import is also rejected with 409 before writing.
        let qptma_other = format_qptma(&g_other, "/slides/other.tif", "other.tif");
        let stale_import = serde_json::to_vec(&json!({
            "content": qptma_other,
            "z": 0,
            "t": 0,
            "project_path": proj_b_path.to_string_lossy(),
            "entry_id": &slide_a.entry.id,
        }))
        .unwrap();
        let resp_stale_imp =
            handle_tma_route(&state, &slide_a, "POST", "tma/import-qptma", "", &stale_import);
        assert_eq!(resp_stale_imp.status, "409 Conflict");

        // Stale delete is rejected before removing the file.
        let stale_del_body = serde_json::to_vec(&json!({
            "project_path": proj_b_path.to_string_lossy(),
            "entry_id": &slide_a.entry.id,
        }))
        .unwrap();
        let resp_stale_del = handle_tma_route(&state, &slide_a, "DELETE", "tma", "", &stale_del_body);
        assert_eq!(resp_stale_del.status, "409 Conflict");
        assert_eq!(load_grid_from_path(&tma_a).unwrap().unwrap().cores[0].name, "A-1");

        // Switching to Project B rejects a delayed save from Project A (even against slide_b OR stale slide_a).
        state.slides.set_project(make_loaded_project(
            &proj_b_path,
            &proj_b_dir,
            false,
            vec![slide_b.entry.clone()],
        ));
        let tma_b = proj_b_dir.join("data").join("1").join("tma-grid.json");
        let resp_cross = handle_tma_route(&state, &slide_b, "POST", "tma", "", &save_ok_body);
        assert_eq!(resp_cross.status, "409 Conflict");
        assert!(!tma_b.exists());

        // Stale OpenedSlide handle from Project A cannot write while Project B is active (even without explicit binding).
        let raw_body = serde_json::to_vec(&json!({ "grid": &g_other })).unwrap();
        let resp_stale_slide = handle_tma_route(&state, &slide_a, "POST", "tma", "", &raw_body);
        assert_eq!(resp_stale_slide.status, "409 Conflict");
        assert!(!tma_b.exists());
        assert_eq!(load_grid_from_path(&tma_a).unwrap().unwrap().cores[0].name, "A-1");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn standalone_save_and_import_bind_and_reject_cross_slide_writes() {
        let root = std::env::temp_dir().join(format!(
            "qupath_tma_standalone_{}_{}",
            std::process::id(),
            generate_uuid().0
        ));
        let data_dir = root.join("app_data");
        let img_a = root.join("slide_a.ome.tif");
        let img_b = root.join("slide_b.ome.tif");
        let qp_a = root.join("slide_a.qpdata");
        let qp_b = root.join("slide_b.qpdata");

        let state = make_test_state(data_dir.clone());
        let slide_a = OpenedSlide::new_for_test(qp_a);
        let slide_b = OpenedSlide::new_for_test(qp_b);

        state.slides.set_project(make_loaded_project(
            &img_a,
            &root,
            true,
            vec![slide_a.entry.clone()],
        ));

        let g_a = sample_grid();
        let body_a = serde_json::to_vec(&json!({
            "grid": &g_a,
            "project_path": img_a.to_string_lossy(),
            "entry_id": &slide_a.entry.id,
        }))
        .unwrap();
        let resp_ok = handle_tma_route(&state, &slide_a, "POST", "tma", "", &body_a);
        assert_eq!(resp_ok.status, "200 OK");
        let standalone_path = data_dir
            .join("tma")
            .join(format!("tma_{}.json", slide_a.file_identity_hash()));
        assert!(standalone_path.is_file());

        // Standalone import with matching binding succeeds; cross-slide import is rejected before writing.
        let qptma_a = format_qptma(&g_a, &img_a.to_string_lossy(), "slide_a.ome.tif");
        let import_a = serde_json::to_vec(&json!({
            "content": qptma_a,
            "z": 0,
            "t": 0,
            "project_path": img_a.to_string_lossy(),
            "entry_id": &slide_a.entry.id,
        }))
        .unwrap();
        let resp_imp_ok =
            handle_tma_route(&state, &slide_a, "POST", "tma/import-qptma", "", &import_a);
        assert_eq!(resp_imp_ok.status, "200 OK");

        // Switching to standalone slide B rejects delayed save/import from slide A before writing.
        state.slides.set_project(make_loaded_project(
            &img_b,
            &root,
            true,
            vec![slide_b.entry.clone()],
        ));
        let resp_cross = handle_tma_route(&state, &slide_b, "POST", "tma", "", &body_a);
        assert_eq!(resp_cross.status, "409 Conflict");
        let resp_imp_cross =
            handle_tma_route(&state, &slide_b, "POST", "tma/import-qptma", "", &import_a);
        assert_eq!(resp_imp_cross.status, "409 Conflict");

        // Stale slide_a handle also rejected when standalone B is active.
        let raw_body = serde_json::to_vec(&json!({ "grid": &g_a })).unwrap();
        let resp_stale_handle = handle_tma_route(&state, &slide_a, "POST", "tma", "", &raw_body);
        assert_eq!(resp_stale_handle.status, "409 Conflict");

        let _ = fs::remove_dir_all(&root);
    }
}
