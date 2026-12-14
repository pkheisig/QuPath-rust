// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Portable QuPath project creation (`project.qpproj`) and image import (`Add images`)
//! with macOS/Windows native file & folder pickers, multi-series OME-TIFF discovery,
//! duplicate handling, unsaved-change guards, and atomic validated writes.

use parking_lot::Mutex;
use qupath_rust_core::tiff::{TiffHandle, TiffMetaJson};
use serde::Deserialize;
use serde_json::{json, Map, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::api::{project_to_json, slide_info_json, ApiResponse};
use crate::project::{
    extract_uri_and_series, find_qpproj_in_dir, open_qpproj, record_recent_project,
    resolve_qupath_uri, UriRebase,
};
use crate::slides::{generate_uuid, ProjectAppendError, ProjectCommitError};
use crate::AppState;

const QUPATH_PROJECT_VERSION: &str = "0.7.0";
const BIOFORMATS_PROVIDER: &str = "qupath.lib.images.servers.bioformats.BioFormatsServerBuilder";
const MAX_IFD0_ENTRIES: usize = 4096;
const MAX_IMAGE_DESCRIPTION_BYTES: usize = 32 * 1024 * 1024;
#[cfg(any(target_os = "macos", target_os = "windows"))]
const IMAGE_FILTER_EXTS: &[&str] = &["tif", "tiff", "btf", "qptiff", "svs"];

/// Serializes read-modify-write operations on `.qpproj` files within this process.
static PROJECT_WRITE_LOCK: Mutex<()> = Mutex::new(());

/// Dispatch `/api/project/*` edit endpoints.
///
/// Supported routes (with or without leading `/api/`):
/// - `POST /api/project/pick-folder`
/// - `POST /api/project/create`
/// - `POST /api/project/pick-images`
/// - `POST /api/project/inspect-images`
/// - `POST /api/project/add-images`
pub fn handle(state: &AppState, path: &str, body: &[u8]) -> ApiResponse {
    let route = path.strip_prefix("/api/").unwrap_or(path);
    match route {
        "project/pick-folder" => handle_pick_folder(state, body),
        "project/create" => handle_create_project(state, body),
        "project/pick-images" => handle_pick_images(state, body),
        "project/inspect-images" => handle_inspect_images(state, body),
        "project/add-images" => handle_add_images(state, body),
        _ => ApiResponse::err_json("404 Not Found", format!("Unknown project route: {path}")),
    }
}

fn err_code(status: &'static str, code: &str, msg: impl Into<String>) -> ApiResponse {
    ApiResponse::json(status, &json!({ "error": msg.into(), "code": code }))
}

fn now_epoch_millis() -> i64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as i64)
        .unwrap_or(0)
}

// ============================================================================
// Native OS Pickers (macOS / Windows)
// ============================================================================

#[derive(Default, Deserialize)]
struct PickStartReq {
    #[serde(default)]
    start_dir: Option<String>,
}

fn resolve_start_dir(state: &AppState, explicit: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = explicit.map(str::trim).filter(|s| !s.is_empty()) {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return Some(p);
        }
        if let Some(parent) = p.parent() {
            if parent.is_dir() {
                return Some(parent.to_path_buf());
            }
        }
    }
    state
        .slides
        .current_project()
        .map(|p| PathBuf::from(p.dir))
        .filter(|d| d.is_dir())
}

fn handle_pick_folder(state: &AppState, body: &[u8]) -> ApiResponse {
    if !state.window.is_running() {
        return ApiResponse::ok_json(&json!({ "cancelled": false, "unavailable": true }));
    }
    let req = serde_json::from_slice::<PickStartReq>(body).unwrap_or_default();
    let start = resolve_start_dir(state, req.start_dir.as_deref());
    let picked = std::panic::catch_unwind(move || pick_folder_dialog(start)).ok();
    match picked {
        Some(Some(dir)) => ApiResponse::ok_json(&json!({
            "cancelled": false,
            "path": strip_verbatim_prefix(&dir).to_string_lossy(),
        })),
        Some(None) => ApiResponse::ok_json(&json!({ "cancelled": true })),
        None => ApiResponse::ok_json(&json!({ "cancelled": false, "unavailable": true })),
    }
}

fn handle_pick_images(state: &AppState, body: &[u8]) -> ApiResponse {
    if !state.window.is_running() {
        return ApiResponse::ok_json(&json!({ "cancelled": false, "unavailable": true }));
    }
    let req = serde_json::from_slice::<PickStartReq>(body).unwrap_or_default();
    let start = resolve_start_dir(state, req.start_dir.as_deref());
    let picked = std::panic::catch_unwind(move || pick_images_dialog(start)).ok();
    match picked {
        Some(Some(paths)) if !paths.is_empty() => {
            let list: Vec<String> = paths
                .into_iter()
                .map(|p| strip_verbatim_prefix(&p).to_string_lossy().into_owned())
                .collect();
            ApiResponse::ok_json(&json!({
                "cancelled": false,
                "paths": list,
            }))
        }
        Some(_) => ApiResponse::ok_json(&json!({ "cancelled": true })),
        None => ApiResponse::ok_json(&json!({ "cancelled": false, "unavailable": true })),
    }
}

#[cfg(target_os = "macos")]
use crate::webview::block_on;

#[cfg(target_os = "macos")]
fn pick_folder_dialog(start: Option<PathBuf>) -> Option<PathBuf> {
    let mut dialog = rfd::AsyncFileDialog::new()
        .set_title("Create QuPath Project")
        .set_can_create_directories(true);
    if let Some(dir) = start {
        if dir.is_dir() {
            dialog = dialog.set_directory(dir);
        }
    }
    block_on(dialog.pick_folder()).map(|h| h.path().to_path_buf())
}

#[cfg(target_os = "windows")]
fn pick_folder_dialog(start: Option<PathBuf>) -> Option<PathBuf> {
    let mut dialog = rfd::FileDialog::new()
        .set_title("Create QuPath Project")
        .set_can_create_directories(true);
    if let Some(dir) = start {
        if dir.is_dir() {
            dialog = dialog.set_directory(dir);
        }
    }
    dialog.pick_folder()
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn pick_folder_dialog(_start: Option<PathBuf>) -> Option<PathBuf> {
    None
}

#[cfg(target_os = "macos")]
fn pick_images_dialog(start: Option<PathBuf>) -> Option<Vec<PathBuf>> {
    let mut dialog = rfd::AsyncFileDialog::new()
        .set_title("Add Images to Project")
        .add_filter("TIFF & OME-TIFF Slides", IMAGE_FILTER_EXTS);
    if let Some(dir) = start {
        if dir.is_dir() {
            dialog = dialog.set_directory(dir);
        }
    }
    block_on(dialog.pick_files()).map(|handles| {
        handles
            .into_iter()
            .map(|h| h.path().to_path_buf())
            .collect()
    })
}

#[cfg(target_os = "windows")]
fn pick_images_dialog(start: Option<PathBuf>) -> Option<Vec<PathBuf>> {
    let mut dialog = rfd::FileDialog::new()
        .set_title("Add Images to Project")
        .add_filter("TIFF & OME-TIFF Slides", IMAGE_FILTER_EXTS)
        .add_filter("All files", &["*"]);
    if let Some(dir) = start {
        if dir.is_dir() {
            dialog = dialog.set_directory(dir);
        }
    }
    dialog.pick_files()
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn pick_images_dialog(_start: Option<PathBuf>) -> Option<Vec<PathBuf>> {
    None
}

// ============================================================================
// Create Project (`POST /api/project/create`)
// ============================================================================

#[derive(Deserialize)]
struct CreateProjectReq {
    dir: String,
    #[serde(default)]
    client_id: Option<String>,
    #[serde(default)]
    seq: Option<u64>,
}

fn is_ignorable_os_clutter(name: &str) -> bool {
    name.eq_ignore_ascii_case(".DS_Store")
        || name.eq_ignore_ascii_case("Thumbs.db")
        || name.eq_ignore_ascii_case("desktop.ini")
}

fn validate_and_prepare_project_dir(raw_dir: &str) -> Result<(PathBuf, bool), (&'static str, &'static str, String)> {
    let trimmed = raw_dir.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(("400 Bad Request", "invalid_path", "Choose a valid folder path.".into()));
    }
    let input = PathBuf::from(trimmed);
    let abs_input = if input.is_absolute() {
        input
    } else {
        std::env::current_dir()
            .map_err(|e| ("500 Internal Server Error", "io_error", format!("Cannot resolve current directory: {e}")))?
            .join(input)
    };

    if abs_input.exists() {
        let meta = fs::metadata(&abs_input).map_err(|e| {
            ("400 Bad Request", "io_error", format!("Cannot access folder {}: {e}", abs_input.display()))
        })?;
        if !meta.is_dir() {
            return Err(("400 Bad Request", "not_a_directory", "Selected path is a file, not a folder.".into()));
        }
        if find_qpproj_in_dir(&abs_input).is_some() {
            return Err(("409 Conflict", "project_exists", "Folder already contains a QuPath project.".into()));
        }
        let rd = fs::read_dir(&abs_input).map_err(|e| {
            ("400 Bad Request", "io_error", format!("Cannot read folder {}: {e}", abs_input.display()))
        })?;
        for entry in rd {
            let entry = entry.map_err(|e| {
                ("400 Bad Request", "io_error", format!("Cannot inspect folder contents: {e}"))
            })?;
            let fname = entry.file_name().to_string_lossy().into_owned();
            if !is_ignorable_os_clutter(&fname) {
                return Err((
                    "400 Bad Request",
                    "dir_not_empty",
                    "Selected folder must be empty.".into(),
                ));
            }
        }
        let canonical = fs::canonicalize(&abs_input).unwrap_or(abs_input);
        Ok((strip_verbatim_prefix(&canonical), false))
    } else {
        let Some(parent) = abs_input.parent() else {
            return Err(("400 Bad Request", "invalid_path", "Folder path has no parent directory.".into()));
        };
        if !parent.is_dir() {
            return Err((
                "400 Bad Request",
                "parent_missing",
                format!("Parent folder does not exist: {}", parent.display()),
            ));
        }
        let leaf = abs_input.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if leaf.is_empty() || leaf == "." || leaf == ".." {
            return Err(("400 Bad Request", "invalid_path", "Choose a valid folder name.".into()));
        }
        fs::create_dir(&abs_input).map_err(|e| {
            ("400 Bad Request", "io_error", format!("Failed to create folder {}: {e}", abs_input.display()))
        })?;
        let canonical = fs::canonicalize(&abs_input).unwrap_or(abs_input);
        Ok((strip_verbatim_prefix(&canonical), true))
    }
}

fn handle_create_project(state: &AppState, body: &[u8]) -> ApiResponse {
    handle_create_project_inner(state, body, || {})
}

fn handle_create_project_inner(
    state: &AppState,
    body: &[u8],
    before_commit: impl FnOnce(),
) -> ApiResponse {
    let Ok(req) = serde_json::from_slice::<CreateProjectReq>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };

    if state.slides.has_dirty_slides() {
        return err_code(
            "409 Conflict",
            "unsaved_changes",
            "Save all unsaved slide changes before creating a new project.",
        );
    }

    let _guard = PROJECT_WRITE_LOCK.lock();

    if state.slides.has_dirty_slides() {
        return err_code(
            "409 Conflict",
            "unsaved_changes",
            "Save all unsaved slide changes before creating a new project.",
        );
    }

    let (project_dir, created_dir) = match validate_and_prepare_project_dir(&req.dir) {
        Ok(res) => res,
        Err((status, code, msg)) => return err_code(status, code, msg),
    };

    let qpproj_path = project_dir.join("project.qpproj");
    let data_dir = project_dir.join("data");
    let cleanup_new_dir = |created_dir: bool, dir: &Path| {
        if created_dir {
            let _ = fs::remove_dir(dir);
        }
    };
    let cleanup_created_project = |created_dir: bool,
                                   dir: &Path,
                                   data_dir: &Path,
                                   metadata_path: &Path,
                                   qpproj_path: &Path| {
        let _ = fs::remove_file(qpproj_path);
        let _ = fs::remove_file(metadata_path);
        let _ = fs::remove_dir(data_dir);
        if created_dir {
            let _ = fs::remove_dir(dir);
        }
    };

    let project_uri = match path_to_file_uri(&qpproj_path) {
        Ok(u) => u,
        Err(e) => {
            cleanup_new_dir(created_dir, &project_dir);
            return ApiResponse::err_json("400 Bad Request", e);
        }
    };

    let now = now_epoch_millis();
    let doc = json!({
        "version": QUPATH_PROJECT_VERSION,
        "createTimestamp": now,
        "modifyTimestamp": now,
        "uri": project_uri,
        "lastID": 0,
        "images": []
    });

    if let Err(e) = fs::create_dir(&data_dir) {
        cleanup_new_dir(created_dir, &project_dir);
        return ApiResponse::err_json("400 Bad Request", format!("Failed to create project data folder: {e}"));
    }
    let metadata_path = data_dir.join("metadata.json");
    if let Err(e) = write_new_file(&metadata_path, b"{}\n", None) {
        let _ = fs::remove_dir(&data_dir);
        cleanup_new_dir(created_dir, &project_dir);
        return ApiResponse::err_json("400 Bad Request", format!("Failed to initialize project metadata: {e}"));
    }

    if let Err(e) = write_qpproj_atomic_validated(&qpproj_path, &doc, 0, false, None) {
        let _ = fs::remove_file(&metadata_path);
        let _ = fs::remove_dir(&data_dir);
        cleanup_new_dir(created_dir, &project_dir);
        return ApiResponse::err_json("400 Bad Request", e);
    }

    let proj = match open_qpproj(&qpproj_path, true) {
        Ok(p) => p,
        Err(e) => {
            cleanup_created_project(created_dir, &project_dir, &data_dir, &metadata_path, &qpproj_path);
            return ApiResponse::err_json("500 Internal Server Error", format!("Created project failed validation: {e}"));
        }
    };

    before_commit();

    let Some(open_gen) = state
        .slides
        .begin_project_open(req.client_id.as_deref(), req.seq)
    else {
        cleanup_created_project(created_dir, &project_dir, &data_dir, &metadata_path, &qpproj_path);
        return ApiResponse::err_json("409 Conflict", "Project open request superseded");
    };
    let path_for_recent = proj.path.clone();
    let payload = project_to_json(&proj, None);
    match state.slides.commit_project_if_latest_clean(open_gen, proj) {
        Ok(()) => {}
        Err(ProjectCommitError::DirtySlides) => {
            cleanup_created_project(created_dir, &project_dir, &data_dir, &metadata_path, &qpproj_path);
            return err_code(
                "409 Conflict",
                "unsaved_changes",
                "Save all unsaved slide changes before creating a new project.",
            );
        }
        Err(ProjectCommitError::Superseded) => {
            cleanup_created_project(created_dir, &project_dir, &data_dir, &metadata_path, &qpproj_path);
            return ApiResponse::err_json("409 Conflict", "Project open request superseded");
        }
    }
    let _ = record_recent_project(&state.data_dir, &path_for_recent);
    ApiResponse::ok_json(&payload)
}

// ============================================================================
// Inspect Images (`POST /api/project/inspect-images`)
// ============================================================================

#[derive(Deserialize)]
struct InspectImagesReq {
    paths: Vec<String>,
}

fn handle_inspect_images(state: &AppState, body: &[u8]) -> ApiResponse {
    let Ok(req) = serde_json::from_slice::<InspectImagesReq>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };

    let existing_map = state
        .slides
        .current_project()
        .filter(|p| !p.is_standalone)
        .and_then(|p| read_existing_entry_keys(Path::new(&p.path)).ok())
        .unwrap_or_default();

    let mut items = Vec::new();
    let mut errors = Vec::new();
    let mut seen_paths = HashSet::new();

    for raw in req.paths {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let norm_input = normalize_image_path_for_open(Path::new(trimmed));
        let dedupe_file_key = path_dedupe_key(&norm_input);
        if !seen_paths.insert(dedupe_file_key) {
            continue;
        }
        match inspect_single_file(&norm_input, &existing_map) {
            Ok((mut file_items, mut file_errs)) => {
                items.append(&mut file_items);
                errors.append(&mut file_errs);
            }
            Err(e) => {
                errors.push(json!({
                    "path": norm_input.to_string_lossy(),
                    "error": e,
                }));
            }
        }
    }

    ApiResponse::ok_json(&json!({
        "items": items,
        "errors": errors,
    }))
}

fn inspect_single_file(
    path: &Path,
    existing_map: &HashMap<(String, usize), String>,
) -> Result<(Vec<Value>, Vec<Value>), String> {
    validate_image_file_exists(path)?;
    let path_str = path.to_string_lossy().into_owned();
    let series_list = discover_tiff_series(path)?;
    let mut items = Vec::new();
    let mut errors = Vec::new();
    let pkey = path_dedupe_key(path);

    for desc in &series_list {
        match TiffHandle::open(&path_str, desc.series) {
            Ok(handle) => {
                let meta = handle.meta();
                let name = default_entry_name(path, desc);
                let existing_id = existing_map.get(&(pkey.clone(), desc.series)).cloned();
                items.push(json!({
                    "path": path_str,
                    "series": desc.series,
                    "series_count": desc.total_series,
                    "name": name,
                    "width": meta.width,
                    "height": meta.height,
                    "n_channels": meta.size_c,
                    "pixel_type": meta.pixel_type,
                    "is_rgb": meta.is_rgb,
                    "duplicate": existing_id.is_some(),
                    "existing_entry_id": existing_id,
                }));
            }
            Err(e) => {
                errors.push(json!({
                    "path": path_str,
                    "series": desc.series,
                    "error": e,
                }));
            }
        }
    }
    Ok((items, errors))
}

// ============================================================================
// Add Images (`POST /api/project/add-images`)
// ============================================================================

#[derive(Deserialize)]
struct ImageSpecReq {
    path: String,
    #[serde(default)]
    series: Option<usize>,
    #[serde(default)]
    name: Option<String>,
}

#[derive(Deserialize)]
struct AddImagesReq {
    #[serde(default)]
    images: Vec<ImageSpecReq>,
    #[serde(default)]
    paths: Vec<String>,
    #[serde(default)]
    duplicate_policy: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum DuplicatePolicy {
    Skip,
    Allow,
}

struct ProbedCandidate {
    path_str: String,
    file_uri: String,
    pkey: String,
    series: usize,
    display_name: String,
    default_name: String,
    meta: TiffMetaJson,
}

fn handle_add_images(state: &AppState, body: &[u8]) -> ApiResponse {
    handle_add_images_inner(state, body, || {})
}

fn handle_add_images_inner(
    state: &AppState,
    body: &[u8],
    after_probe: impl FnOnce(),
) -> ApiResponse {
    let Ok(req) = serde_json::from_slice::<AddImagesReq>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };

    let policy = match req
        .duplicate_policy
        .as_deref()
        .map(str::trim)
        .unwrap_or("skip")
    {
        "" | "skip" => DuplicatePolicy::Skip,
        "allow" => DuplicatePolicy::Allow,
        other => {
            return ApiResponse::err_json(
                "400 Bad Request",
                format!("Invalid duplicate_policy '{other}' (expected 'skip' or 'allow')"),
            );
        }
    };

    let Some((initial_proj_gen, cur_proj)) = state.slides.current_project_with_gen() else {
        return err_code(
            "400 Bad Request",
            "no_project",
            "Open or create a project before adding images.",
        );
    };
    if cur_proj.is_standalone {
        return err_code(
            "400 Bad Request",
            "standalone_slide",
            "Create or open a QuPath project before adding images.",
        );
    }

    // Build normalized request list from `images` and/or `paths`.
    let mut specs: Vec<ImageSpecReq> = req.images;
    for p in req.paths {
        specs.push(ImageSpecReq {
            path: p,
            series: None,
            name: None,
        });
    }
    specs.retain(|s| !s.path.trim().is_empty());
    if specs.is_empty() {
        return ApiResponse::err_json("400 Bad Request", "Select at least one image to add.");
    }

    let qpproj_path = PathBuf::from(&cur_proj.path);
    let project_dir = qpproj_path
        .parent()
        .unwrap_or_else(|| Path::new(&cur_proj.dir))
        .to_path_buf();

    // Phase 1: Probe source TIFFs before mutating any project files or acquiring the write lock.
    let initial_existing_keys = if policy == DuplicatePolicy::Skip {
        read_existing_entry_keys(&qpproj_path).unwrap_or_default()
    } else {
        HashMap::new()
    };

    let mut seen_in_batch: HashSet<(String, usize)> = HashSet::new();
    let mut probed: Vec<ProbedCandidate> = Vec::new();
    let mut skipped_duplicates: Vec<Value> = Vec::new();
    let mut errors: Vec<Value> = Vec::new();

    for spec in specs {
        let norm_path = normalize_image_path_for_open(Path::new(spec.path.trim()));
        let path_str = norm_path.to_string_lossy().into_owned();
        if let Err(e) = validate_image_file_exists(&norm_path) {
            errors.push(json!({ "path": path_str, "series": spec.series.unwrap_or(0), "error": e }));
            continue;
        }
        let discovered = match discover_tiff_series(&norm_path) {
            Ok(d) => d,
            Err(e) => {
                errors.push(json!({ "path": path_str, "series": spec.series.unwrap_or(0), "error": e }));
                continue;
            }
        };

        let targets: Vec<SeriesDescriptor> = match spec.series {
            Some(wanted) => {
                if let Some(found) = discovered.iter().find(|d| d.series == wanted).cloned() {
                    vec![found]
                } else {
                    let fname = norm_path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or(&path_str);
                    errors.push(json!({
                        "path": path_str,
                        "series": wanted,
                        "error": format!("Series {wanted} does not exist in {fname}"),
                    }));
                    continue;
                }
            }
            None => discovered,
        };

        let file_uri = match path_to_file_uri(&norm_path) {
            Ok(u) => u,
            Err(e) => {
                errors.push(json!({ "path": path_str, "series": spec.series.unwrap_or(0), "error": e }));
                continue;
            }
        };
        let pkey = path_dedupe_key(&norm_path);

        let single_series = targets.len() == 1;
        for desc in targets {
            let key = (pkey.clone(), desc.series);
            let default_name = default_entry_name(&norm_path, &desc);
            if !seen_in_batch.insert(key.clone()) {
                skipped_duplicates.push(json!({
                    "path": path_str,
                    "series": desc.series,
                    "name": default_name,
                    "reason": "duplicate_in_selection",
                }));
                continue;
            }

            if policy == DuplicatePolicy::Skip {
                if let Some(existing_id) = initial_existing_keys.get(&key) {
                    skipped_duplicates.push(json!({
                        "path": path_str,
                        "series": desc.series,
                        "name": default_name,
                        "existing_entry_id": existing_id,
                        "reason": "already_in_project",
                    }));
                    continue;
                }
            }

            let handle = match TiffHandle::open(&path_str, desc.series) {
                Ok(h) => h,
                Err(e) => {
                    errors.push(json!({
                        "path": path_str,
                        "series": desc.series,
                        "error": e,
                    }));
                    continue;
                }
            };
            let meta = handle.meta().clone();
            let display_name = if single_series {
                spec.name
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| default_name.clone())
            } else {
                default_name.clone()
            };

            probed.push(ProbedCandidate {
                path_str: path_str.clone(),
                file_uri: file_uri.clone(),
                pkey: pkey.clone(),
                series: desc.series,
                display_name,
                default_name,
                meta,
            });
        }
    }

    after_probe();

    // Phase 2: Re-verify project identity under the write lock before touching disk, then
    // atomically update `.qpproj` and append entries in-place without resetting live slides.
    let guard = PROJECT_WRITE_LOCK.lock();

    let Some((now_gen, now_proj)) = state.slides.current_project_with_gen() else {
        return err_code(
            "409 Conflict",
            "project_changed",
            "Active project changed before images could be added.",
        );
    };
    if now_gen != initial_proj_gen || now_proj.is_standalone || now_proj.path != cur_proj.path {
        return err_code(
            "409 Conflict",
            "project_changed",
            "Active project changed before images could be added.",
        );
    }

    let raw_bytes = match fs::read(&qpproj_path) {
        Ok(b) => b,
        Err(e) => {
            return ApiResponse::err_json(
                "400 Bad Request",
                format!("Failed to read {}: {e}", qpproj_path.display()),
            );
        }
    };
    let original_hash = crate::updater::sha256_bytes(&raw_bytes);
    let mut doc: Value = match serde_json::from_slice(&raw_bytes) {
        Ok(v) => v,
        Err(e) => {
            return ApiResponse::err_json(
                "400 Bad Request",
                format!("Invalid .qpproj JSON in {}: {e}", qpproj_path.display()),
            );
        }
    };
    let Some(doc_obj) = doc.as_object_mut() else {
        return ApiResponse::err_json("400 Bad Request", "Project file root must be a JSON object.");
    };
    if !doc_obj.get("images").is_some_and(Value::is_array) {
        return ApiResponse::err_json("400 Bad Request", "Project file is missing `images` array.");
    }

    let prev_entry_count = doc_obj["images"].as_array().map_or(0, Vec::len);
    if now_proj.entries.len() != prev_entry_count {
        return err_code(
            "409 Conflict",
            "stale_project",
            "Project file changed on disk. Reopen the project and try again.",
        );
    }
    let existing_keys = collect_existing_keys_from_doc(doc_obj, &project_dir);
    let mut next_entry_id = compute_next_entry_id(doc_obj, &project_dir);

    let mut added_entries_json: Vec<Value> = Vec::new();
    let mut added_summary: Vec<Value> = Vec::new();
    let mut created_entry_dirs: Vec<PathBuf> = Vec::new();

    for cand in probed {
        if policy == DuplicatePolicy::Skip {
            let key = (cand.pkey.clone(), cand.series);
            if let Some(existing_id) = existing_keys.get(&key) {
                skipped_duplicates.push(json!({
                    "path": cand.path_str,
                    "series": cand.series,
                    "name": cand.default_name,
                    "existing_entry_id": existing_id,
                    "reason": "already_in_project",
                }));
                continue;
            }
        }

        let entry_id = next_entry_id;
        if entry_id > i64::MAX as u64 {
            errors.push(json!({"path": cand.path_str, "error": "Project entry ID limit reached"}));
            continue;
        }
        next_entry_id += 1;

        let server_builder = build_server_builder_json(
            &cand.file_uri,
            cand.series,
            &cand.display_name,
            &cand.meta,
        );
        let (_, _, randomized_name) = generate_uuid();

        let entry_dir = project_dir.join("data").join(entry_id.to_string());
        if let Err(e) = fs::create_dir_all(project_dir.join("data")).and_then(|_| fs::create_dir(&entry_dir)) {
            errors.push(json!({
                "path": cand.path_str,
                "series": cand.series,
                "error": format!("Failed to create entry data folder: {e}"),
            }));
            continue;
        }

        let server_json_path = entry_dir.join("server.json");
        let server_json_str = serde_json::to_string_pretty(&server_builder)
            .unwrap_or_else(|_| server_builder.to_string());
        if let Err(e) = write_new_file(&server_json_path, server_json_str.as_bytes(), None) {
            let _ = fs::remove_dir(&entry_dir);
            errors.push(json!({
                "path": cand.path_str,
                "series": cand.series,
                "error": format!("Failed to write server.json: {e}"),
            }));
            continue;
        }
        created_entry_dirs.push(entry_dir);

        let entry_json = json!({
            "serverBuilder": server_builder,
            "entryID": entry_id,
            "randomizedName": randomized_name,
            "imageName": cand.display_name,
            "metadata": {}
        });

        let new_index = prev_entry_count + added_entries_json.len();
        added_entries_json.push(entry_json);
        added_summary.push(json!({
            "entry_id": entry_id.to_string(),
            "index": new_index,
            "name": cand.display_name,
            "path": cand.path_str,
            "series": cand.series,
        }));
    }

    if added_entries_json.is_empty() {
        for d in created_entry_dirs {
            let _ = fs::remove_file(d.join("server.json"));
            let _ = fs::remove_dir(d);
        }
        drop(guard);
        return ApiResponse::ok_json(&json!({
            "added": [],
            "skipped_duplicates": skipped_duplicates,
            "errors": errors,
            "project": null,
        }));
    }

    // Mutate only the fields needed while preserving all existing entries and top-level metadata.
    let now = now_epoch_millis();
    if !doc_obj.contains_key("version") {
        doc_obj.insert("version".into(), json!(QUPATH_PROJECT_VERSION));
    }
    if !doc_obj.contains_key("createTimestamp") {
        doc_obj.insert("createTimestamp".into(), json!(now));
    }
    doc_obj.insert("modifyTimestamp".into(), json!(now));
    if !doc_obj.contains_key("uri") {
        if let Ok(u) = path_to_file_uri(&qpproj_path) {
            doc_obj.insert("uri".into(), json!(u));
        }
    }
    doc_obj.insert("lastID".into(), json!(next_entry_id - 1));

    let expected_total = prev_entry_count + added_entries_json.len();
    if let Some(arr) = doc_obj.get_mut("images").and_then(Value::as_array_mut) {
        arr.extend(added_entries_json);
    }

    if let Err(e) = write_qpproj_atomic_validated(
        &qpproj_path,
        &doc,
        expected_total,
        true,
        Some(&original_hash),
    ) {
        for d in created_entry_dirs {
            let _ = fs::remove_file(d.join("server.json"));
            let _ = fs::remove_dir(d);
        }
        let status = if e.contains("changed on disk") {
            "409 Conflict"
        } else {
            "400 Bad Request"
        };
        let code = if e.contains("changed on disk") {
            "stale_project"
        } else {
            "write_failed"
        };
        return err_code(status, code, e);
    }

    let reloaded = match open_qpproj(&qpproj_path, true) {
        Ok(p) => p,
        Err(e) => {
            return ApiResponse::err_json(
                "500 Internal Server Error",
                format!("Updated project failed to reload: {e}"),
            );
        }
    };

    let (warm_gen, updated_proj) = match state.slides.append_project_entries(
        initial_proj_gen,
        &cur_proj.path,
        prev_entry_count,
        reloaded,
    ) {
        Ok(res) => res,
        Err(ProjectAppendError::ProjectChanged) => {
            return err_code(
                "409 Conflict",
                "project_changed",
                "Active project changed before images could be added.",
            );
        }
        Err(ProjectAppendError::EntryCountMismatch) => {
            return err_code(
                "409 Conflict",
                "stale_project",
                "Project state changed before images could be added. Reopen the project and try again.",
            );
        }
    };
    drop(guard);

    let mut project_payload = project_to_json(&updated_proj, None);

    if prev_entry_count == 0
        && state
            .slides
            .current_project_with_gen()
            .is_some_and(|(g, _)| g == initial_proj_gen)
    {
        if let Ok(slide0) = state.slides.get_or_open_slide(0) {
            if updated_proj
                .entries
                .first()
                .is_some_and(|e| e.image_path == slide0.entry.image_path)
            {
                if let Some(map) = project_payload.as_object_mut() {
                    map.insert("initial_slide_info".into(), slide_info_json(&slide0));
                }
            }
        }
    }
    state.slides.spawn_project_warmer(warm_gen, true);

    ApiResponse::ok_json(&json!({
        "added": added_summary,
        "skipped_duplicates": skipped_duplicates,
        "errors": errors,
        "project": project_payload,
    }))
}

// ============================================================================
// Portable `.qpproj` Helpers, URI Encoding & Validation
// ============================================================================

fn strip_verbatim_prefix(path: &Path) -> PathBuf {
    let s = path.to_string_lossy();
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        return PathBuf::from(rest);
    }
    path.to_path_buf()
}

fn normalize_image_path_for_open(path: &Path) -> PathBuf {
    let abs = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    let canon = fs::canonicalize(&abs).unwrap_or(abs);
    strip_verbatim_prefix(&canon)
}

fn path_dedupe_key(path: &Path) -> String {
    let clean = strip_verbatim_prefix(path);
    let s = clean.to_string_lossy().into_owned();
    if cfg!(windows) {
        s.replace('/', "\\").to_ascii_lowercase()
    } else {
        s
    }
}

fn validate_image_file_exists(path: &Path) -> Result<(), String> {
    let meta = fs::metadata(path)
        .map_err(|e| format!("Cannot open {}: {e}", path.display()))?;
    if !meta.is_file() {
        return Err(format!("Path is not a regular file: {}", path.display()));
    }
    Ok(())
}

/// Percent-encode a single URI path segment using RFC 3986 / Java `URI` compatible rules.
fn percent_encode_segment(seg: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(seg.len());
    for &b in seg.as_bytes() {
        let safe = b.is_ascii_alphanumeric()
            || matches!(
                b,
                b'-' | b'.' | b'_' | b'~' | b'!' | b'$' | b'&' | b'\'' | b'(' | b')' | b'*'
                    | b'+' | b',' | b';' | b'=' | b'@'
            );
        if safe {
            out.push(b as char);
        } else {
            out.push('%');
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0F) as usize] as char);
        }
    }
    out
}

/// Convert an absolute macOS/Unix, Windows drive (`C:\...`), or Windows UNC (`\\server\share\...`)
/// path into a portable RFC 8089 `file:` URI compatible with both Classic QuPath (Java `URI`)
/// and `qupath-desktop::project::resolve_qupath_uri`.
pub(crate) fn path_to_file_uri(path: &Path) -> Result<String, String> {
    let clean = strip_verbatim_prefix(path);
    let raw = clean.to_string_lossy();
    let s = raw.trim();
    if s.is_empty() || s.contains('\0') {
        return Err("Empty or invalid path for file URI".into());
    }

    // Windows UNC: `\\server\share\...` or `//server/share/...`
    if let Some(rest) = s.strip_prefix(r"\\").or_else(|| s.strip_prefix("//")) {
        let mut parts = rest.split(['\\', '/']).filter(|p| !p.is_empty());
        let Some(host) = parts.next() else {
            return Err(format!("Invalid UNC path: {s}"));
        };
        let encoded_rest: Vec<String> = parts.map(percent_encode_segment).collect();
        if encoded_rest.is_empty() {
            return Err(format!("UNC path missing share name: {s}"));
        }
        return Ok(format!("file://{}/{}", host, encoded_rest.join("/")));
    }

    // Windows drive letter: `C:\...` or `C:/...`
    let bytes = s.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        let drive = (bytes[0] as char).to_ascii_uppercase();
        let rest = &s[2..];
        let segs: Vec<String> = rest
            .split(['\\', '/'])
            .filter(|p| !p.is_empty())
            .map(percent_encode_segment)
            .collect();
        return if segs.is_empty() {
            Ok(format!("file:///{drive}:/"))
        } else {
            Ok(format!("file:///{drive}:/{}", segs.join("/")))
        };
    }

    // Unix / macOS absolute path: `/...`
    if let Some(rest) = s.strip_prefix('/') {
        let segs: Vec<String> = rest
            .split('/')
            .filter(|p| !p.is_empty())
            .map(percent_encode_segment)
            .collect();
        return if segs.is_empty() {
            Ok("file:///".into())
        } else {
            Ok(format!("file:///{}", segs.join("/")))
        };
    }

    Err(format!("Path must be absolute: {s}"))
}

fn read_existing_entry_keys(qpproj_path: &Path) -> Result<HashMap<(String, usize), String>, String> {
    let raw = fs::read(qpproj_path).map_err(|e| e.to_string())?;
    let val: Value = serde_json::from_slice(&raw).map_err(|e| e.to_string())?;
    let obj = val.as_object().ok_or("Invalid project root")?;
    let project_dir = qpproj_path.parent().unwrap_or_else(|| Path::new("."));
    Ok(collect_existing_keys_from_doc(obj, project_dir))
}

fn collect_existing_keys_from_doc(
    doc_obj: &Map<String, Value>,
    project_dir: &Path,
) -> HashMap<(String, usize), String> {
    let mut map = HashMap::new();
    let rebase = doc_obj
        .get("uri")
        .and_then(Value::as_str)
        .and_then(|raw_uri| {
            let resolved = resolve_qupath_uri(raw_uri, project_dir);
            let recorded_dir = resolved.parent()?;
            UriRebase::derive(
                &recorded_dir.to_string_lossy(),
                &project_dir.to_string_lossy(),
            )
        });

    let Some(images) = doc_obj.get("images").and_then(Value::as_array) else {
        return map;
    };
    for (idx, item) in images.iter().enumerate() {
        let entry_id = if let Some(n) = item.get("entryID").and_then(Value::as_i64) {
            n.to_string()
        } else if let Some(s) = item.get("entryID").and_then(Value::as_str) {
            s.to_string()
        } else {
            (idx + 1).to_string()
        };
        let sb = item.get("serverBuilder").unwrap_or(&Value::Null);
        let (uri_opt, series) = extract_uri_and_series(sb);
        let Some(uri) = uri_opt else {
            continue;
        };
        let resolved = resolve_qupath_uri(&uri, project_dir);
        let mut candidates = vec![resolved.clone()];
        if let Some(ref rb) = rebase {
            if let Some(rebased) = rb.apply(&resolved.to_string_lossy()) {
                candidates.push(PathBuf::from(rebased));
            }
        }
        for cand in candidates {
            let norm = fs::canonicalize(&cand).unwrap_or(cand);
            map.entry((path_dedupe_key(&norm), series))
                .or_insert_with(|| entry_id.clone());
        }
    }
    map
}

fn compute_next_entry_id(doc_obj: &Map<String, Value>, project_dir: &Path) -> u64 {
    let mut max_id = doc_obj
        .get("lastID")
        .and_then(Value::as_u64)
        .unwrap_or(0);

    if let Some(images) = doc_obj.get("images").and_then(Value::as_array) {
        for item in images {
            if let Some(n) = item.get("entryID").and_then(Value::as_u64) {
                max_id = max_id.max(n);
            } else if let Some(s) = item.get("entryID").and_then(Value::as_str) {
                if let Ok(n) = s.trim().parse::<u64>() {
                    max_id = max_id.max(n);
                }
            }
        }
    }

    // Never collide with an existing numeric subdirectory inside `data/` (e.g. from removed entries).
    if let Ok(rd) = fs::read_dir(project_dir.join("data")) {
        for ent in rd.flatten() {
            if let Some(name) = ent.file_name().to_str() {
                if let Ok(n) = name.parse::<u64>() {
                    max_id = max_id.max(n);
                }
            }
        }
    }

    max_id.saturating_add(1)
}

fn default_channel_color_argb(c: usize) -> i32 {
    const PALETTE: [u32; 8] = [
        0xFF0000FF, // Blue (DAPI)
        0xFFFF0000, // Red
        0xFF00FF00, // Green
        0xFFFFFF00, // Yellow
        0xFF00FFFF, // Cyan
        0xFFFF00FF, // Magenta
        0xFFFF8000, // Orange
        0xFFFFFFFF, // White
    ];
    PALETTE[c % PALETTE.len()] as i32
}

fn build_server_builder_json(
    file_uri: &str,
    series: usize,
    display_name: &str,
    meta: &TiffMetaJson,
) -> Value {
    let levels: Vec<Value> = if meta.levels.is_empty() {
        vec![json!({
            "downsample": 1.0,
            "width": meta.width,
            "height": meta.height,
        })]
    } else {
        meta.levels
            .iter()
            .map(|l| {
                json!({
                    "downsample": l.downsample,
                    "width": l.width,
                    "height": l.height,
                })
            })
            .collect()
    };

    let channels: Vec<Value> = if !meta.channels.is_empty() {
        meta.channels
            .iter()
            .map(|ch| {
                json!({
                    "name": ch.name,
                    "color": ch.color,
                })
            })
            .collect()
    } else if meta.is_rgb && meta.size_c == 3 {
        vec![
            json!({ "name": "Red", "color": 0xFFFF0000u32 as i32 }),
            json!({ "name": "Green", "color": 0xFF00FF00u32 as i32 }),
            json!({ "name": "Blue", "color": 0xFF0000FFu32 as i32 }),
        ]
    } else {
        (0..meta.size_c.max(1) as usize)
            .map(|i| {
                json!({
                    "name": format!("Channel {}", i + 1),
                    "color": default_channel_color_argb(i),
                })
            })
            .collect()
    };

    let px_w = match meta.pixel_width_microns {
        Some(v) if v.is_finite() && v > 0.0 => json!({ "value": v, "unit": "µm" }),
        _ => json!({ "value": 1.0, "unit": "px" }),
    };
    let px_h = match meta.pixel_height_microns {
        Some(v) if v.is_finite() && v > 0.0 => json!({ "value": v, "unit": "µm" }),
        _ => json!({ "value": 1.0, "unit": "px" }),
    };
    let z_sp = match meta.z_spacing_microns {
        Some(v) if v.is_finite() && v > 0.0 => json!({ "value": v, "unit": "µm" }),
        _ => json!({ "value": 1.0, "unit": "z-slice" }),
    };

    let tile_w = if meta.tile_width > 0 { meta.tile_width } else { 256 };
    let tile_h = if meta.tile_height > 0 { meta.tile_height } else { 256 };

    json!({
        "builderType": "uri",
        "providerClassName": BIOFORMATS_PROVIDER,
        "uri": file_uri,
        "args": ["--series", series.to_string()],
        "metadata": {
            "name": display_name,
            "width": meta.width,
            "height": meta.height,
            "sizeZ": meta.size_z.max(1),
            "sizeT": meta.size_t.max(1),
            "channelType": "DEFAULT",
            "isRGB": meta.is_rgb,
            "pixelType": meta.pixel_type,
            "levels": levels,
            "channels": channels,
            "pixelCalibration": {
                "pixelWidth": px_w,
                "pixelHeight": px_h,
                "zSpacing": z_sp,
                "timeUnit": "SECONDS",
                "timepoints": []
            },
            "preferredTileWidth": tile_w,
            "preferredTileHeight": tile_h
        }
    })
}

fn validate_qpproj_json(raw: &str, expected_entries: usize) -> Result<(), String> {
    let val: Value =
        serde_json::from_str(raw).map_err(|e| format!("Generated .qpproj is invalid JSON: {e}"))?;
    let obj = val
        .as_object()
        .ok_or_else(|| "Generated .qpproj root is not an object".to_string())?;
    if !obj
        .get("version")
        .and_then(Value::as_str)
        .is_some_and(|s| !s.is_empty())
    {
        return Err("Generated .qpproj missing version".into());
    }
    if obj.get("createTimestamp").and_then(Value::as_i64).is_none()
        || obj.get("modifyTimestamp").and_then(Value::as_i64).is_none()
    {
        return Err("Generated .qpproj missing timestamps".into());
    }
    let last_id = obj
        .get("lastID")
        .and_then(Value::as_u64)
        .ok_or_else(|| "Generated .qpproj missing lastID".to_string())?;
    let images = obj
        .get("images")
        .and_then(Value::as_array)
        .ok_or_else(|| "Generated .qpproj missing images array".to_string())?;
    if images.len() != expected_entries {
        return Err(format!(
            "Generated .qpproj entry count mismatch: expected {expected_entries}, got {}",
            images.len()
        ));
    }

    let mut seen_ids = HashSet::with_capacity(images.len());
    for (i, item) in images.iter().enumerate() {
        let id_str = if let Some(n) = item.get("entryID").and_then(Value::as_u64) {
            if n > last_id {
                return Err(format!("Entry {i} entryID {n} exceeds lastID {last_id}"));
            }
            n.to_string()
        } else if let Some(s) = item.get("entryID").and_then(Value::as_str) {
            s.to_string()
        } else {
            return Err(format!("Entry {i} missing entryID"));
        };
        if !seen_ids.insert(id_str.clone()) {
            return Err(format!("Duplicate entryID {id_str} in generated .qpproj"));
        }
        if !item.get("serverBuilder").is_some_and(Value::is_object) {
            return Err(format!("Entry {id_str} missing serverBuilder"));
        }
    }
    Ok(())
}

fn write_new_file(
    path: &Path,
    bytes: &[u8],
    perms: Option<&fs::Permissions>,
) -> Result<(), String> {
    let mut options = OpenOptions::new();
    options.write(true).create_new(true);
    #[cfg(unix)]
    if let Some(p) = perms {
        use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};
        options.mode(p.mode() & 0o777);
    }
    let mut f = options
        .open(path)
        .map_err(|e| format!("Failed to create {}: {e}", path.display()))?;
    if let Some(p) = perms {
        let _ = f.set_permissions(p.clone());
    }
    let res = (|| -> std::io::Result<()> {
        f.write_all(bytes)?;
        f.sync_all()
    })();
    if let Err(e) = res {
        drop(f);
        let _ = fs::remove_file(path);
        return Err(format!("Failed to write {}: {e}", path.display()));
    }
    Ok(())
}

fn write_qpproj_atomic_validated(
    qpproj_path: &Path,
    doc: &Value,
    expected_entries: usize,
    create_backup: bool,
    expected_original_hash: Option<&str>,
) -> Result<(), String> {
    let existing_perms = if qpproj_path.exists() {
        let meta = fs::symlink_metadata(qpproj_path)
            .map_err(|e| format!("Cannot stat {}: {e}", qpproj_path.display()))?;
        if !meta.is_file() || meta.permissions().readonly() {
            return Err("Project file is not a writable regular file.".into());
        }
        Some(meta.permissions())
    } else {
        None
    };

    let serialized = serde_json::to_string_pretty(doc)
        .map_err(|e| format!("Failed to serialize .qpproj: {e}"))?;
    validate_qpproj_json(&serialized, expected_entries)?;

    let parent = qpproj_path.parent().unwrap_or_else(|| Path::new("."));
    let fname = qpproj_path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("project.qpproj");
    let tmp = parent.join(format!(".{fname}.{}.tmp", crate::random_token_hex()));
    write_new_file(&tmp, serialized.as_bytes(), existing_perms.as_ref())?;

    // Validate the written temp file round-trips through the real project loader.
    match open_qpproj(&tmp, false) {
        Ok(loaded) if loaded.entries.len() == expected_entries => {}
        Ok(loaded) => {
            let _ = fs::remove_file(&tmp);
            return Err(format!(
                "Validated .qpproj entry count mismatch: expected {expected_entries}, loaded {}",
                loaded.entries.len()
            ));
        }
        Err(e) => {
            let _ = fs::remove_file(&tmp);
            return Err(format!("Validated .qpproj failed to load: {e}"));
        }
    }

    // Re-check disk hash right before replacing so external edits are never clobbered.
    if let Some(expected_hash) = expected_original_hash {
        let cur_bytes = fs::read(qpproj_path).map_err(|e| {
            let _ = fs::remove_file(&tmp);
            format!("Failed to re-read {}: {e}", qpproj_path.display())
        })?;
        if crate::updater::sha256_bytes(&cur_bytes) != expected_hash {
            let _ = fs::remove_file(&tmp);
            return Err("Project file changed on disk. Reopen the project and try again.".into());
        }
        if create_backup {
            let backup_path = qpproj_path.with_file_name(format!("{fname}.backup"));
            if let Err(e) = crate::sidecar::replace(&backup_path, &cur_bytes) {
                let _ = fs::remove_file(&tmp);
                return Err(format!("Failed to back up {}: {e}", qpproj_path.display()));
            }
        }
    } else {
        // A second client could have created the project since directory validation.
        // Never replace a project that we did not open and verify.
        let result = write_new_file(qpproj_path, serialized.as_bytes(), None);
        let _ = fs::remove_file(&tmp);
        return result;
    }

    if let Err(e) = fs::rename(&tmp, qpproj_path) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("Failed to commit {}: {e}", qpproj_path.display()));
    }

    #[cfg(unix)]
    {
        if let Ok(dir_file) = File::open(parent) {
            let _ = dir_file.sync_all();
        }
    }

    Ok(())
}

// ============================================================================
// Multi-Series OME-TIFF Discovery (IFD 0 ImageDescription + OME-XML)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct SeriesDescriptor {
    series: usize,
    ome_name: Option<String>,
    total_series: usize,
}

fn default_entry_name(path: &Path, desc: &SeriesDescriptor) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Image")
        .to_string();
    if desc.total_series <= 1 {
        return fname;
    }
    match desc.ome_name.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(sn) if sn != fname => format!("{fname} - {sn}"),
        _ => format!("{fname} - Series {}", desc.series + 1),
    }
}

fn discover_tiff_series(path: &Path) -> Result<Vec<SeriesDescriptor>, String> {
    if let Some(desc) = read_tiff_ifd0_image_description(path)? {
        let ome_series = parse_ome_series_xml(&desc);
        if !ome_series.is_empty() {
            let total = ome_series.len();
            return Ok(ome_series
                .into_iter()
                .map(|(series, ome_name)| SeriesDescriptor {
                    series,
                    ome_name,
                    total_series: total,
                })
                .collect());
        }
    }
    Ok(vec![SeriesDescriptor {
        series: 0,
        ome_name: None,
        total_series: 1,
    }])
}

fn read_tiff_ifd0_image_description(path: &Path) -> Result<Option<String>, String> {
    let mut f = File::open(path).map_err(|e| format!("open failed ({}): {e}", path.display()))?;
    let file_len = f
        .metadata()
        .map_err(|e| format!("stat failed ({}): {e}", path.display()))?
        .len();
    if file_len < 16 {
        return Ok(None);
    }
    let mut hdr = [0u8; 16];
    f.read_exact(&mut hdr).map_err(|e| e.to_string())?;
    let le = match &hdr[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return Ok(None),
    };
    let r_u16 = |b: &[u8]| -> u16 {
        if le {
            u16::from_le_bytes([b[0], b[1]])
        } else {
            u16::from_be_bytes([b[0], b[1]])
        }
    };
    let r_u32 = |b: &[u8]| -> u32 {
        if le {
            u32::from_le_bytes([b[0], b[1], b[2], b[3]])
        } else {
            u32::from_be_bytes([b[0], b[1], b[2], b[3]])
        }
    };
    let r_u64 = |b: &[u8]| -> u64 {
        if le {
            u64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        } else {
            u64::from_be_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]])
        }
    };

    let magic = r_u16(&hdr[2..4]);
    let (bigtiff, first_ifd) = match magic {
        42 => (false, r_u32(&hdr[4..8]) as u64),
        43 => {
            if r_u16(&hdr[4..6]) != 8 {
                return Ok(None);
            }
            (true, r_u64(&hdr[8..16]))
        }
        _ => return Ok(None),
    };

    if first_ifd == 0 || first_ifd >= file_len {
        return Ok(None);
    }
    f.seek(SeekFrom::Start(first_ifd)).map_err(|e| e.to_string())?;

    if !bigtiff {
        let mut cnt_b = [0u8; 2];
        if f.read_exact(&mut cnt_b).is_err() {
            return Ok(None);
        }
        let n = (r_u16(&cnt_b) as usize).min(MAX_IFD0_ENTRIES);
        let mut entries = vec![0u8; n * 12];
        if f.read_exact(&mut entries).is_err() {
            return Ok(None);
        }
        for chunk in entries.chunks_exact(12) {
            let tag = r_u16(&chunk[0..2]);
            if tag != 270 {
                continue;
            }
            let ty = r_u16(&chunk[2..4]);
            if !matches!(ty, 1 | 2 | 7) {
                return Ok(None);
            }
            let count = r_u32(&chunk[4..8]) as usize;
            if count == 0 || count > MAX_IMAGE_DESCRIPTION_BYTES {
                return Ok(None);
            }
            let raw = if count <= 4 {
                chunk[8..8 + count].to_vec()
            } else {
                let off = r_u32(&chunk[8..12]) as u64;
                if off.saturating_add(count as u64) > file_len {
                    return Ok(None);
                }
                f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                let mut buf = vec![0u8; count];
                f.read_exact(&mut buf).map_err(|e| e.to_string())?;
                buf
            };
            let trimmed = match raw.iter().position(|&b| b == 0) {
                Some(z) => &raw[..z],
                None => &raw[..],
            };
            return Ok(Some(String::from_utf8_lossy(trimmed).into_owned()));
        }
    } else {
        let mut cnt_b = [0u8; 8];
        if f.read_exact(&mut cnt_b).is_err() {
            return Ok(None);
        }
        let n = (r_u64(&cnt_b) as usize).min(MAX_IFD0_ENTRIES);
        let mut entries = vec![0u8; n * 20];
        if f.read_exact(&mut entries).is_err() {
            return Ok(None);
        }
        for chunk in entries.chunks_exact(20) {
            let tag = r_u16(&chunk[0..2]);
            if tag != 270 {
                continue;
            }
            let ty = r_u16(&chunk[2..4]);
            if !matches!(ty, 1 | 2 | 7) {
                return Ok(None);
            }
            let count = r_u64(&chunk[4..12]) as usize;
            if count == 0 || count > MAX_IMAGE_DESCRIPTION_BYTES {
                return Ok(None);
            }
            let raw = if count <= 8 {
                chunk[12..12 + count].to_vec()
            } else {
                let off = r_u64(&chunk[12..20]);
                if off.saturating_add(count as u64) > file_len {
                    return Ok(None);
                }
                f.seek(SeekFrom::Start(off)).map_err(|e| e.to_string())?;
                let mut buf = vec![0u8; count];
                f.read_exact(&mut buf).map_err(|e| e.to_string())?;
                buf
            };
            let trimmed = match raw.iter().position(|&b| b == 0) {
                Some(z) => &raw[..z],
                None => &raw[..],
            };
            return Ok(Some(String::from_utf8_lossy(trimmed).into_owned()));
        }
    }

    Ok(None)
}

/// Extract valid `(series_index, optional_name)` pairs from OME-XML, matching
/// `qupath_rust_core::tiff::parse_ome_xml`'s exact series indexing semantics.
fn parse_ome_series_xml(xml: &str) -> Vec<(usize, Option<String>)> {
    if !xml.contains("<OME") && !xml.contains(":OME") {
        return Vec::new();
    }
    let bytes = xml.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut out = Vec::new();
    let mut current_series: isize = -1;
    let mut current_name: Option<String> = None;
    let mut current_valid = false;
    let mut in_image = false;

    while i < len {
        let Some(rel_lt) = xml[i..].find('<') else {
            break;
        };
        i += rel_lt;
        if xml[i..].starts_with("<!--") {
            if let Some(end) = xml[i + 4..].find("-->") {
                i += 4 + end + 3;
                continue;
            }
            break;
        }
        if xml[i..].starts_with("<![CDATA[") {
            if let Some(end) = xml[i + 9..].find("]]>") {
                i += 9 + end + 3;
                continue;
            }
            break;
        }
        if xml[i..].starts_with("<?") {
            if let Some(end) = xml[i + 2..].find("?>") {
                i += 2 + end + 2;
                continue;
            }
            break;
        }

        // Find tag end `>` outside quoted attribute strings.
        let tag_start = i + 1;
        let mut j = tag_start;
        let mut quote: Option<u8> = None;
        while j < len {
            let b = bytes[j];
            if let Some(q) = quote {
                if b == q {
                    quote = None;
                }
            } else if b == b'"' || b == b'\'' {
                quote = Some(b);
            } else if b == b'>' {
                break;
            }
            j += 1;
        }
        if j >= len {
            break;
        }
        let raw_tag = xml[tag_start..j].trim();
        i = j + 1;

        if raw_tag.is_empty() || raw_tag.starts_with('!') {
            continue;
        }
        let is_end = raw_tag.starts_with('/');
        let inner = raw_tag
            .trim_start_matches('/')
            .trim_end_matches('/')
            .trim();
        let name_end = inner
            .find(|c: char| c.is_ascii_whitespace())
            .unwrap_or(inner.len());
        let full_name = &inner[..name_end];
        let local_name = full_name.rsplit(':').next().unwrap_or(full_name);
        let attrs_str = inner[name_end..].trim();

        if is_end {
            if local_name == "Image" && in_image {
                if current_valid && current_series >= 0 {
                    out.push((current_series as usize, current_name.take()));
                }
                in_image = false;
                current_valid = false;
                current_name = None;
            }
            continue;
        }

        if local_name == "Image" {
            if in_image && current_valid && current_series >= 0 {
                out.push((current_series as usize, current_name.take()));
            }
            current_series += 1;
            in_image = !raw_tag.ends_with('/');
            current_valid = false;
            current_name = xml_attr(attrs_str, "Name").filter(|s| !s.trim().is_empty());
        } else if in_image && local_name == "Pixels" {
            let sx = xml_attr(attrs_str, "SizeX")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);
            let sy = xml_attr(attrs_str, "SizeY")
                .and_then(|v| v.parse::<u32>().ok())
                .unwrap_or(0);
            if sx > 0 && sy > 0 {
                current_valid = true;
            }
        }
    }

    if in_image && current_valid && current_series >= 0 {
        out.push((current_series as usize, current_name));
    }
    out
}

fn xml_attr(attrs: &str, wanted_local: &str) -> Option<String> {
    let bytes = attrs.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    while i < len {
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len {
            break;
        }
        let k_start = i;
        while i < len && !bytes[i].is_ascii_whitespace() && bytes[i] != b'=' {
            i += 1;
        }
        let key_full = &attrs[k_start..i];
        let key_local = key_full.rsplit(':').next().unwrap_or(key_full);
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || bytes[i] != b'=' {
            continue;
        }
        i += 1;
        while i < len && bytes[i].is_ascii_whitespace() {
            i += 1;
        }
        if i >= len || (bytes[i] != b'"' && bytes[i] != b'\'') {
            continue;
        }
        let q = bytes[i];
        i += 1;
        let v_start = i;
        while i < len && bytes[i] != q {
            i += 1;
        }
        if i >= len {
            break;
        }
        let val = &attrs[v_start..i];
        i += 1;
        if key_local == wanted_local {
            return Some(xml_unescape(val));
        }
    }
    None
}

fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let mut rest = s;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after = &rest[amp + 1..];
        if let Some(semi) = after.find(';') {
            let ent = &after[..semi];
            match ent {
                "amp" => out.push('&'),
                "lt" => out.push('<'),
                "gt" => out.push('>'),
                "quot" => out.push('"'),
                "apos" => out.push('\''),
                _ if ent.starts_with('#') => {
                    let num = if let Some(hex) = ent.strip_prefix("#x").or_else(|| ent.strip_prefix("#X")) {
                        u32::from_str_radix(hex, 16).ok()
                    } else {
                        ent[1..].parse::<u32>().ok()
                    };
                    if let Some(ch) = num.and_then(char::from_u32) {
                        out.push(ch);
                    } else {
                        out.push('&');
                        out.push_str(ent);
                        out.push(';');
                    }
                }
                _ => {
                    out.push('&');
                    out.push_str(ent);
                    out.push(';');
                }
            }
            rest = &after[semi + 1..];
        } else {
            out.push_str(&rest[amp..]);
            return out;
        }
    }
    out.push_str(rest);
    out
}

// ============================================================================
// Focused Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn make_test_state(data_dir: PathBuf) -> AppState {
        AppState {
            bundle: crate::bundle::Bundle::load(),
            slides: Arc::new(crate::slides::SlideManager::new(data_dir.clone())),
            data_dir,
            token: "test-token".into(),
            port: 0,
            headless: true,
            shutdown: AtomicBool::new(false),
            window: crate::webview::WindowHandle::new(),
        }
    }

    fn temp_test_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir().join(format!(
            "qupath_proj_edit_{tag}_{}_{}",
            std::process::id(),
            &crate::random_token_hex()[..10]
        ));
        let _ = fs::remove_dir_all(&p);
        fs::create_dir_all(&p).unwrap();
        p
    }

    /// Write a valid uncompressed classic TIFF (optionally multi-series OME-TIFF) for tests.
    fn write_synthetic_ome_tiff(path: &Path, series_specs: &[(&str, u32, u32, u32)]) {
        assert!(!series_specs.is_empty());
        let mut ome_images = String::new();
        let mut ifd_cursor = 0usize;
        for (si, (name, w, h, ch)) in series_specs.iter().enumerate() {
            let mut ch_xml = String::new();
            for c in 0..*ch {
                ch_xml.push_str(&format!(
                    r#"<Channel ID="Channel:{si}:{c}" Name="Ch{c}" SamplesPerPixel="1"/>"#
                ));
            }
            ome_images.push_str(&format!(
                r#"<Image ID="Image:{si}" Name="{name}"><Pixels ID="Pixels:{si}" DimensionOrder="XYCZT" Type="uint8" SizeX="{w}" SizeY="{h}" SizeC="{ch}" SizeZ="1" SizeT="1" PhysicalSizeX="0.5" PhysicalSizeXUnit="µm" PhysicalSizeY="0.5" PhysicalSizeYUnit="µm">{ch_xml}<TiffData IFD="{ifd_cursor}" PlaneCount="{ch}"/></Pixels></Image>"#
            ));
            ifd_cursor += *ch as usize;
        }
        let ome_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06">{ome_images}</OME>"#
        );

        let mut buf: Vec<u8> = Vec::new();
        // Classic Little-Endian TIFF header (8 bytes)
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        let first_ifd_patch = buf.len();
        buf.extend_from_slice(&0u32.to_le_bytes());

        let desc_off = buf.len() as u32;
        let mut desc_bytes = ome_xml.into_bytes();
        desc_bytes.push(0);
        let desc_len = desc_bytes.len() as u32;
        buf.extend_from_slice(&desc_bytes);

        let mut plane_specs: Vec<(u32, u32)> = Vec::new();
        for &(_, w, h, ch) in series_specs {
            for _ in 0..ch {
                plane_specs.push((w, h));
            }
        }

        let mut ifd_offsets = Vec::with_capacity(plane_specs.len());
        let mut next_patches = Vec::with_capacity(plane_specs.len());

        for (pi, &(w, h)) in plane_specs.iter().enumerate() {
            let pixel_off = buf.len() as u32;
            let pixel_len = w * h;
            buf.resize(buf.len() + pixel_len as usize, ((pi + 1) * 17) as u8);
            while buf.len() % 4 != 0 {
                buf.push(0);
            }

            let ifd_off = buf.len() as u32;
            ifd_offsets.push(ifd_off);

            let mut entries: Vec<(u16, u16, u32, u32)> = vec![
                (256, 4, 1, w),         // ImageWidth
                (257, 4, 1, h),         // ImageLength
                (258, 3, 1, 8),         // BitsPerSample = 8
                (259, 3, 1, 1),         // Compression = None
                (262, 3, 1, 1),         // Photometric = MinIsBlack
                (273, 4, 1, pixel_off), // StripOffsets
                (277, 3, 1, 1),         // SamplesPerPixel = 1
                (278, 4, 1, h),         // RowsPerStrip
                (279, 4, 1, pixel_len), // StripByteCounts
                (284, 3, 1, 1),         // PlanarConfig = 1
                (339, 3, 1, 1),         // SampleFormat = UnsignedInt
            ];
            if pi == 0 {
                entries.push((270, 2, desc_len, desc_off)); // ImageDescription
            }
            entries.sort_by_key(|e| e.0);

            buf.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, ty, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            next_patches.push(buf.len());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }

        buf[first_ifd_patch..first_ifd_patch + 4].copy_from_slice(&ifd_offsets[0].to_le_bytes());
        for i in 0..next_patches.len().saturating_sub(1) {
            let p = next_patches[i];
            buf[p..p + 4].copy_from_slice(&ifd_offsets[i + 1].to_le_bytes());
        }
        fs::write(path, buf).unwrap();
    }

    fn resp_json(resp: &ApiResponse) -> Value {
        serde_json::from_slice(&resp.body).expect("valid JSON response")
    }

    #[test]
    fn path_to_file_uri_handles_macos_windows_unc_and_special_chars() {
        let unix_p = Path::new("/Users/alice/My Project/slide #1?.ome.tif");
        let unix_u = path_to_file_uri(unix_p).unwrap();
        assert_eq!(
            unix_u,
            "file:///Users/alice/My%20Project/slide%20%231%3F.ome.tif"
        );
        assert_eq!(resolve_qupath_uri(&unix_u, Path::new("/tmp")), unix_p);

        let uni_p = Path::new("/Users/alice/café/50%µm.ome.tif");
        let uni_u = path_to_file_uri(uni_p).unwrap();
        assert_eq!(resolve_qupath_uri(&uni_u, Path::new("/tmp")), uni_p);

        let win_u = path_to_file_uri(Path::new(r"\\?\c:\Studies\My Project\slide 1.ome.tif")).unwrap();
        assert_eq!(win_u, "file:///C:/Studies/My%20Project/slide%201.ome.tif");

        let unc_u = path_to_file_uri(Path::new(r"\\?\UNC\vumc.nl\afd$\Studies\a b.ome.tif")).unwrap();
        assert_eq!(unc_u, "file://vumc.nl/afd$/Studies/a%20b.ome.tif");

        assert!(path_to_file_uri(Path::new("relative/slide.tif")).is_err());
    }

    #[test]
    fn parse_ome_series_xml_handles_multiseries_namespaces_and_comments() {
        let xml = r#"<?xml version="1.0"?>
        <OME:OME xmlns:OME="http://www.openmicroscopy.org/Schemas/OME/2016-06">
          <!-- <Image ID="Fake"><Pixels SizeX="1" SizeY="1"/></Image> -->
          <OME:Image ID="Image:0" Name="Core &amp; A">
            <OME:Pixels SizeX="64" SizeY="64" SizeC="2" SizeZ="1" SizeT="1"/>
          </OME:Image>
          <OME:Image ID="Image:1" Name="Empty">
            <OME:Pixels SizeX="0" SizeY="64"/>
          </OME:Image>
          <OME:Image ID="Image:2" Name="Core B">
            <ImageRef ID="Image:0"/>
            <OME:Pixels SizeX="128" SizeY="96" SizeC="1" SizeZ="1" SizeT="1"/>
          </OME:Image>
        </OME:OME>"#;
        let series = parse_ome_series_xml(xml);
        assert_eq!(
            series,
            vec![
                (0, Some("Core & A".to_string())),
                (2, Some("Core B".to_string())),
            ]
        );
    }

    #[test]
    fn create_project_guards_empty_dir_existing_project_and_unsaved() {
        let root = temp_test_dir("create");
        let state = make_test_state(root.join("appdata"));

        // 1. Non-empty folder rejected
        let non_empty = root.join("non_empty");
        fs::create_dir_all(&non_empty).unwrap();
        fs::write(non_empty.join("notes.txt"), b"hi").unwrap();
        let r = handle(
            &state,
            "project/create",
            json!({ "dir": non_empty }).to_string().as_bytes(),
        );
        assert_eq!(r.status, "400 Bad Request");
        assert_eq!(resp_json(&r)["code"], "dir_not_empty");

        // 2. Folder containing only .DS_Store is treated as empty and succeeds
        let proj_dir = root.join("clean_proj");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::write(proj_dir.join(".DS_Store"), b"junk").unwrap();
        let r = handle(
            &state,
            "/api/project/create",
            json!({ "dir": proj_dir }).to_string().as_bytes(),
        );
        assert_eq!(r.status, "200 OK");
        let body = resp_json(&r);
        assert_eq!(body["name"], "clean_proj");
        assert_eq!(body["entries"].as_array().unwrap().len(), 0);
        assert!(proj_dir.join("project.qpproj").is_file());
        assert!(proj_dir.join("data").join("metadata.json").is_file());

        // Verify Classic QuPath required fields exist
        let disk_doc: Value =
            serde_json::from_slice(&fs::read(proj_dir.join("project.qpproj")).unwrap()).unwrap();
        assert_eq!(disk_doc["version"], "0.7.0");
        assert!(disk_doc["createTimestamp"].as_i64().is_some());
        assert!(disk_doc["modifyTimestamp"].as_i64().is_some());
        assert_eq!(disk_doc["lastID"], 0);
        assert!(disk_doc["uri"].as_str().unwrap().starts_with("file:///"));

        // 3. Creating again in the same folder returns 409 project_exists
        let r_dup = handle(
            &state,
            "project/create",
            json!({ "dir": proj_dir }).to_string().as_bytes(),
        );
        assert_eq!(r_dup.status, "409 Conflict");
        assert_eq!(resp_json(&r_dup)["code"], "project_exists");

        // 4. Creating in a brand-new leaf folder whose parent exists succeeds
        let leaf_dir = root.join("brand_new_proj");
        let r_leaf = handle(
            &state,
            "project/create",
            json!({ "dir": leaf_dir }).to_string().as_bytes(),
        );
        assert_eq!(r_leaf.status, "200 OK");
        assert!(leaf_dir.join("project.qpproj").is_file());

        // 5. Native picker in headless test mode returns unavailable cleanly
        let r_pick = handle(&state, "project/pick-folder", b"{}");
        assert_eq!(r_pick.status, "200 OK");
        assert_eq!(resp_json(&r_pick)["unavailable"], true);

        // 6. Unsaved guard on create project: blocks even if force_discard_unsaved is passed;
        //    also guards concurrent edits arriving right before commit, and succeeds once clean.
        let dummy_slide = root.join("dirty_guard.ome.tif");
        write_synthetic_ome_tiff(&dummy_slide, &[("Main", 32, 32, 1)]);
        let standalone = crate::project::open_project_or_slide(&dummy_slide).unwrap();
        state.slides.set_project(standalone);
        let s0 = state.slides.get_or_open_slide(0).unwrap();
        s0.live.write().dirty = true;

        let guarded_dir = root.join("guarded_proj");
        let r_guard = handle(
            &state,
            "project/create",
            json!({ "dir": guarded_dir }).to_string().as_bytes(),
        );
        assert_eq!(r_guard.status, "409 Conflict");
        assert_eq!(resp_json(&r_guard)["code"], "unsaved_changes");
        assert!(!guarded_dir.exists());

        // Passing legacy `force_discard_unsaved: true` must NEVER discard dirty edits.
        let r_force = handle(
            &state,
            "project/create",
            json!({ "dir": guarded_dir, "force_discard_unsaved": true })
                .to_string()
                .as_bytes(),
        );
        assert_eq!(r_force.status, "409 Conflict");
        assert_eq!(resp_json(&r_force)["code"], "unsaved_changes");
        assert!(!guarded_dir.exists());
        assert!(state.slides.has_dirty_slides());
        assert!(Arc::ptr_eq(&s0, &state.slides.get_or_open_slide(0).unwrap()));

        // Concurrent edit dirtying slide right before commit must abort and clean up the new folder.
        s0.live.write().dirty = false;
        let r_race = handle_create_project_inner(
            &state,
            json!({ "dir": guarded_dir }).to_string().as_bytes(),
            || {
                s0.live.write().dirty = true;
            },
        );
        assert_eq!(r_race.status, "409 Conflict");
        assert_eq!(resp_json(&r_race)["code"], "unsaved_changes");
        assert!(!guarded_dir.exists());
        assert!(state.slides.has_dirty_slides());
        assert!(Arc::ptr_eq(&s0, &state.slides.get_or_open_slide(0).unwrap()));

        // Once dirty edits are resolved (e.g. via Save all), create succeeds cleanly.
        s0.live.write().dirty = false;
        let r_clean = handle(
            &state,
            "project/create",
            json!({ "dir": guarded_dir }).to_string().as_bytes(),
        );
        assert_eq!(r_clean.status, "200 OK");
        assert!(guarded_dir.join("project.qpproj").is_file());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn add_images_multiseries_preserves_existing_data_handles_duplicates_and_unsaved() {
        let root = temp_test_dir("add_images");
        let state = make_test_state(root.join("appdata"));

        // No project open -> 400 no_project
        let r_none = handle(
            &state,
            "project/add-images",
            json!({ "paths": ["/tmp/x.tif"] }).to_string().as_bytes(),
        );
        assert_eq!(r_none.status, "400 Bad Request");
        assert_eq!(resp_json(&r_none)["code"], "no_project");

        // Create synthetic slides: single-series + 2-series OME-TIFF + invalid file
        let slides_dir = root.join("slides");
        fs::create_dir_all(&slides_dir).unwrap();
        let slide1 = slides_dir.join("slide 1.ome.tif");
        write_synthetic_ome_tiff(&slide1, &[("Main", 64, 64, 2)]);
        let multi = slides_dir.join("tma.ome.tif");
        write_synthetic_ome_tiff(&multi, &[("Core A", 64, 48, 2), ("Core B", 48, 32, 1)]);
        let bad = slides_dir.join("not_a_tiff.png");
        fs::write(&bad, b"PNG_NOT_VALID").unwrap();

        // Standalone slide open -> 400 standalone_slide
        let standalone = crate::project::open_project_or_slide(&slide1).unwrap();
        state.slides.set_project(standalone);
        let r_sa = handle(
            &state,
            "project/add-images",
            json!({ "paths": [multi] }).to_string().as_bytes(),
        );
        assert_eq!(r_sa.status, "400 Bad Request");
        assert_eq!(resp_json(&r_sa)["code"], "standalone_slide");

        // Build an existing Classic QuPath project with entryID 1, custom fields, orphan data/4/,
        // custom classes.json, and an object classifier.
        let proj_dir = root.join("existing_proj");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(proj_dir.join("data").join("4")).unwrap();
        fs::create_dir_all(proj_dir.join("classifiers").join("object_classifiers")).unwrap();
        let existing_qpdata = proj_dir.join("data").join("1").join("data.qpdata");
        fs::write(&existing_qpdata, b"PRESERVE_ME_EXACTLY").unwrap();
        fs::write(
            proj_dir.join("classifiers").join("classes.json"),
            serde_json::to_string_pretty(&json!({
                "pathClasses": [
                    { "name": "CustomTumor", "color": [220, 40, 40] },
                    { "name": "CustomStroma", "color": [40, 180, 90] }
                ]
            }))
            .unwrap(),
        )
        .unwrap();
        fs::write(
            proj_dir
                .join("classifiers")
                .join("object_classifiers")
                .join("CD3.json"),
            serde_json::to_string_pretty(&json!({
                "object_classifier_type": "SimpleThresholdObjectClassifier",
                "function": { "threshold": 1.5 }
            }))
            .unwrap(),
        )
        .unwrap();

        let existing_uri = path_to_file_uri(&slide1).unwrap();
        let qpproj = proj_dir.join("project.qpproj");
        let initial_doc = json!({
            "version": "0.6.0",
            "createTimestamp": 1700000000000i64,
            "modifyTimestamp": 1700000000000i64,
            "uri": path_to_file_uri(&qpproj).unwrap(),
            "lastID": 2,
            "customTopLevel": "keep-me",
            "images": [
                {
                    "serverBuilder": {
                        "builderType": "uri",
                        "providerClassName": BIOFORMATS_PROVIDER,
                        "uri": existing_uri,
                        "args": ["--series", "0"]
                    },
                    "entryID": 1,
                    "randomizedName": "11111111-1111-1111-1111-111111111111",
                    "imageName": "slide 1.ome.tif",
                    "description": "Original note",
                    "metadata": { "patient": "P42" },
                    "tags": ["reviewed"]
                }
            ]
        });
        fs::write(&qpproj, serde_json::to_string_pretty(&initial_doc).unwrap()).unwrap();

        let loaded = open_qpproj(&qpproj, true).unwrap();
        state.slides.set_project(loaded);

        // Inspect both existing slide1, multi-series tma, and invalid png
        let r_insp = handle(
            &state,
            "project/inspect-images",
            json!({ "paths": [slide1, multi, bad] })
                .to_string()
                .as_bytes(),
        );
        assert_eq!(r_insp.status, "200 OK");
        let insp = resp_json(&r_insp);
        let items = insp["items"].as_array().unwrap();
        assert_eq!(items.len(), 3);
        assert_eq!(items[0]["duplicate"], true);
        assert_eq!(items[0]["existing_entry_id"], "1");
        assert_eq!(items[1]["series"], 0);
        assert_eq!(items[1]["name"], "tma.ome.tif - Core A");
        assert_eq!(items[1]["duplicate"], false);
        assert_eq!(items[2]["series"], 1);
        assert_eq!(items[2]["name"], "tma.ome.tif - Core B");
        assert_eq!(items[2]["width"], 48);
        assert_eq!(insp["errors"].as_array().unwrap().len(), 1);

        // Open slide 0 and add an unsaved edit: add-images must safely append in-place while
        // retaining the live handle, dirty edits, classes, classifiers, and has_qpdata!
        let s0 = state.slides.get_or_open_slide(0).unwrap();
        {
            let mut live = s0.live.write();
            live.dirty = true;
            live.annotations.push(crate::slides::LiveAnnotation {
                id: "unsaved-ann-1".into(),
                name: Some("Keep me".into()),
                ..crate::slides::LiveAnnotation::default()
            });
        }

        // Add slide1 (duplicate -> skipped), multi (2 series -> added), bad (error), plus bad series=9 (error)
        let r_add = handle(
            &state,
            "project/add-images",
            json!({
                "images": [
                    { "path": slide1, "series": 0 },
                    { "path": multi },
                    { "path": multi, "series": 9 },
                    { "path": bad }
                ],
                "duplicate_policy": "skip"
            })
            .to_string()
            .as_bytes(),
        );
        assert_eq!(r_add.status, "200 OK");
        let add = resp_json(&r_add);
        let added = add["added"].as_array().unwrap();
        assert_eq!(added.len(), 2);
        // Must skip orphan `data/4/`, so newly assigned entryIDs are 5 and 6!
        assert_eq!(added[0]["entry_id"], "5");
        assert_eq!(added[0]["series"], 0);
        assert_eq!(added[1]["entry_id"], "6");
        assert_eq!(added[1]["series"], 1);
        assert_eq!(add["skipped_duplicates"].as_array().unwrap().len(), 1);
        assert_eq!(add["errors"].as_array().unwrap().len(), 2);

        // Verify live handle, dirty state, and live annotation were retained without reset!
        let s0_after = state.slides.get_or_open_slide(0).unwrap();
        assert!(Arc::ptr_eq(&s0, &s0_after));
        assert!(s0_after.live.read().dirty);
        assert_eq!(s0_after.live.read().annotations.len(), 1);
        assert_eq!(s0_after.live.read().annotations[0].id, "unsaved-ann-1");

        // Verify returned & active project metadata (classes, classifiers, has_qpdata) are accurate!
        let resp_proj = &add["project"];
        assert_eq!(resp_proj["entries"][0]["has_qpdata"], true);
        assert_eq!(resp_proj["entries"][1]["has_qpdata"], false);
        assert_eq!(resp_proj["entries"][2]["has_qpdata"], false);
        let resp_classes: Vec<&str> = resp_proj["classes"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert_eq!(resp_classes, vec!["CustomTumor", "CustomStroma"]);
        let resp_classifiers: Vec<&str> = resp_proj["classifiers"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|c| c["name"].as_str())
            .collect();
        assert_eq!(resp_classifiers, vec!["CD3"]);

        let cur_after = state.slides.current_project().unwrap();
        assert!(cur_after.entries[0].has_qpdata);
        assert!(!cur_after.entries[1].has_qpdata);
        assert_eq!(
            cur_after.classes.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(),
            vec!["CustomTumor", "CustomStroma"]
        );
        assert_eq!(
            cur_after
                .classifiers
                .iter()
                .map(|c| c.name.as_str())
                .collect::<Vec<_>>(),
            vec!["CD3"]
        );

        // Verify existing project fields, entry 1, and data/1/data.qpdata are untouched!
        assert_eq!(fs::read(&existing_qpdata).unwrap(), b"PRESERVE_ME_EXACTLY");
        assert!(proj_dir.join("project.qpproj.backup").is_file());
        assert!(proj_dir.join("data").join("5").join("server.json").is_file());
        assert!(proj_dir.join("data").join("6").join("server.json").is_file());

        let saved_doc: Value = serde_json::from_slice(&fs::read(&qpproj).unwrap()).unwrap();
        assert_eq!(saved_doc["version"], "0.6.0");
        assert_eq!(saved_doc["createTimestamp"], 1700000000000i64);
        assert_eq!(saved_doc["customTopLevel"], "keep-me");
        assert_eq!(saved_doc["lastID"], 6);
        let imgs = saved_doc["images"].as_array().unwrap();
        assert_eq!(imgs.len(), 3);
        assert_eq!(imgs[0]["description"], "Original note");
        assert_eq!(imgs[0]["metadata"]["patient"], "P42");
        assert_eq!(imgs[0]["tags"][0], "reviewed");
        assert_eq!(imgs[1]["entryID"], 5);
        assert_eq!(imgs[1]["serverBuilder"]["providerClassName"], BIOFORMATS_PROVIDER);
        assert_eq!(imgs[1]["serverBuilder"]["args"], json!(["--series", "0"]));
        assert_eq!(imgs[2]["entryID"], 6);
        assert_eq!(imgs[2]["serverBuilder"]["args"], json!(["--series", "1"]));

        // Explicit duplicate_policy: "allow" adds duplicate with fresh entryID 7 while still
        // preserving slide 0's live dirty handle
        let r_allow = handle(
            &state,
            "project/add-images",
            json!({
                "images": [{ "path": slide1, "series": 0 }],
                "duplicate_policy": "allow"
            })
            .to_string()
            .as_bytes(),
        );
        assert_eq!(r_allow.status, "200 OK");
        let allow_body = resp_json(&r_allow);
        assert_eq!(allow_body["added"].as_array().unwrap().len(), 1);
        assert_eq!(allow_body["added"][0]["entry_id"], "7");
        assert_eq!(
            state.slides.current_project().unwrap().entries.len(),
            4
        );
        assert!(Arc::ptr_eq(&s0, &state.slides.get_or_open_slide(0).unwrap()));
        assert!(s0.live.read().dirty);

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn add_images_cross_project_race_and_concurrent_open_dirty_guard() {
        let root = temp_test_dir("race_guard");
        let state = make_test_state(root.join("appdata"));

        let slides_dir = root.join("slides");
        fs::create_dir_all(&slides_dir).unwrap();
        let slide_a = slides_dir.join("a.ome.tif");
        let slide_b = slides_dir.join("b.ome.tif");
        let slide_extra = slides_dir.join("extra.ome.tif");
        write_synthetic_ome_tiff(&slide_a, &[("A", 32, 32, 1)]);
        write_synthetic_ome_tiff(&slide_b, &[("B", 32, 32, 1)]);
        write_synthetic_ome_tiff(&slide_extra, &[("Extra", 32, 32, 1)]);

        let write_min_proj = |dir: &Path, slide: &Path| -> PathBuf {
            fs::create_dir_all(dir.join("data").join("1")).unwrap();
            let qp = dir.join("project.qpproj");
            let doc = json!({
                "version": "0.7.0",
                "createTimestamp": 1700000000000i64,
                "modifyTimestamp": 1700000000000i64,
                "uri": path_to_file_uri(&qp).unwrap(),
                "lastID": 1,
                "images": [{
                    "serverBuilder": {
                        "builderType": "uri",
                        "providerClassName": BIOFORMATS_PROVIDER,
                        "uri": path_to_file_uri(slide).unwrap(),
                        "args": ["--series", "0"]
                    },
                    "entryID": 1,
                    "randomizedName": "22222222-2222-2222-2222-222222222222",
                    "imageName": slide.file_name().unwrap().to_str().unwrap(),
                    "metadata": {}
                }]
            });
            fs::write(&qp, serde_json::to_string_pretty(&doc).unwrap()).unwrap();
            qp
        };

        let qp_a = write_min_proj(&root.join("proj_a"), &slide_a);
        let qp_b = write_min_proj(&root.join("proj_b"), &slide_b);

        let loaded_a = open_qpproj(&qp_a, true).unwrap();
        let loaded_b = open_qpproj(&qp_b, true).unwrap();
        state.slides.set_project(loaded_a.clone());

        // 1. Cross-project race: active project switches from A to B (with dirty slide B0)
        //    after TIFF probing finishes and before add-images mutates disk or commits.
        let mut dirty_b0: Option<Arc<crate::slides::OpenedSlide>> = None;
        let r_race = handle_add_images_inner(
            &state,
            json!({ "paths": [slide_extra] }).to_string().as_bytes(),
            || {
                state.slides.set_project(loaded_b.clone());
                let sb0 = state.slides.get_or_open_slide(0).unwrap();
                sb0.live.write().dirty = true;
                dirty_b0 = Some(sb0);
            },
        );
        assert_eq!(r_race.status, "409 Conflict");
        assert_eq!(resp_json(&r_race)["code"], "project_changed");

        // Project A on disk must NOT have been mutated, and Project B + dirty slide B0 stay intact!
        let doc_a: Value = serde_json::from_slice(&fs::read(&qp_a).unwrap()).unwrap();
        assert_eq!(doc_a["images"].as_array().unwrap().len(), 1);
        assert_eq!(
            PathBuf::from(state.slides.current_project().unwrap().path),
            qp_b
        );
        let sb0 = dirty_b0.expect("slide B0 opened during switch");
        assert!(Arc::ptr_eq(&sb0, &state.slides.get_or_open_slide(0).unwrap()));
        assert!(sb0.live.read().dirty);

        // 2. Late cross-project race in SlideManager::append_project_entries:
        //    even if the same project path is closed and reopened, stale project gen is rejected.
        let (stale_gen_b, proj_b_snap) = state.slides.current_project_with_gen().unwrap();
        state.slides.set_project(loaded_a.clone());
        state.slides.set_project(loaded_b.clone());
        let sb0_reopened = state.slides.get_or_open_slide(0).unwrap();
        sb0_reopened.live.write().dirty = true;
        assert_eq!(
            state
                .slides
                .append_project_entries(stale_gen_b, &proj_b_snap.path, 1, loaded_b.clone())
                .unwrap_err(),
            ProjectAppendError::ProjectChanged
        );
        assert!(Arc::ptr_eq(
            &sb0_reopened,
            &state.slides.get_or_open_slide(0).unwrap()
        ));
        assert!(sb0_reopened.live.read().dirty);

        // 3. Normal project open commit guard inside SlideManager:
        //    if a slide becomes dirty concurrently after begin_project_open, commit_project_if_latest
        //    must refuse without discarding the dirty slide or replacing the active project.
        sb0_reopened.live.write().dirty = false;
        let open_gen = state
            .slides
            .begin_project_open(Some("tab-race"), Some(1))
            .unwrap();
        sb0_reopened.live.write().dirty = true;
        assert_eq!(
            state
                .slides
                .commit_project_if_latest_clean(open_gen, loaded_a.clone()),
            Err(ProjectCommitError::DirtySlides)
        );
        assert!(!state.slides.commit_project_if_latest(open_gen, loaded_a.clone()));
        assert_eq!(
            PathBuf::from(state.slides.current_project().unwrap().path),
            qp_b
        );
        assert!(Arc::ptr_eq(
            &sb0_reopened,
            &state.slides.get_or_open_slide(0).unwrap()
        ));
        assert!(sb0_reopened.live.read().dirty);

        // Once the slide is clean again, commit succeeds.
        sb0_reopened.live.write().dirty = false;
        assert!(state.slides.commit_project_if_latest(open_gen, loaded_a));
        assert_eq!(
            PathBuf::from(state.slides.current_project().unwrap().path),
            qp_a
        );

        let _ = fs::remove_dir_all(&root);
    }
}
