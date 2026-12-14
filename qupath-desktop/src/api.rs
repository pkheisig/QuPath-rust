// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Complete REST + Binary HTTP API handlers for `qupath-desktop`.

use qupath_rust_core::qpdata::{
    KIND_ANNOTATION, KIND_CELL, KIND_DETECTION, KIND_TILE, ROI_ELLIPSE, ROI_LINE, ROI_POINTS,
    ROI_POLYGON, ROI_POLYLINE, ROI_RECTANGLE, ROI_WKB_GEOMETRY,
};
use qupath_rust_core::tiff::{
    f16_bits_to_f32, f32_to_f16_bits, pack_f32_to_f16_slice, PIXEL_FLOAT16, PIXEL_FLOAT32,
    PIXEL_FLOAT64, PIXEL_INT16, PIXEL_INT32, PIXEL_INT8, PIXEL_UINT16, PIXEL_UINT32, PIXEL_UINT8,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeSet, HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::classifier::{deterministic_class_color, load_classifier_file_cached};
use crate::geometry::{
    compute_roi_derived_measurements, ellipse_ring_from_bounds, hit_test_roi, infer_hole_flags,
    is_area_roi_kind, parse_roi_type_str, rect_ring_from_bounds, simplify_open_polyline_rdp,
    simplify_ring_rdp, Ring, ELLIPSE_RING_SEGMENTS,
};
use crate::project::{
    load_project_classes_public,
    load_project_classifiers, load_recent_projects, open_project_or_slide_fast, percent_decode,
    record_recent_project,
};
use crate::slides::{
    extract_nucleus_ring, extract_object_measurements, extract_object_rings, format_uuid,
    generate_uuid, subtract_artefact_from_annotations, ChannelDisplay, LiveAnnotation, OpenedSlide,
};
use crate::AppState;
use crate::history::Edit;

pub const WIRE_UINT8: u32 = 0;
pub const WIRE_UINT16: u32 = 1;
pub const WIRE_FLOAT32: u32 = 2;
pub const WIRE_RGB8_INTERLEAVED: u32 = 3;
pub const WIRE_FLOAT16: u32 = 4;

pub struct ApiResponse {
    pub status: &'static str,
    pub content_type: &'static str,
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
    pub shutdown_after_reply: bool,
}

impl ApiResponse {
    pub fn json(status: &'static str, val: &Value) -> Self {
        Self {
            status,
            content_type: "application/json; charset=utf-8",
            headers: Vec::new(),
            body: val.to_string().into_bytes(),
            shutdown_after_reply: false,
        }
    }

    pub fn ok_json(val: &Value) -> Self {
        Self::json("200 OK", val)
    }

    pub fn err_json(status: &'static str, msg: impl Into<String>) -> Self {
        Self::json(status, &json!({ "error": msg.into() }))
    }

    pub fn binary(body: Vec<u8>) -> Self {
        Self {
            status: "200 OK",
            content_type: "application/octet-stream",
            headers: Vec::new(),
            body,
            shutdown_after_reply: false,
        }
    }

    pub fn with_header(mut self, k: impl Into<String>, v: impl Into<String>) -> Self {
        self.headers.push((k.into(), v.into()));
        self
    }

    pub fn with_shutdown_after_reply(mut self) -> Self {
        self.shutdown_after_reply = true;
        self
    }
}

pub fn query_param<'a>(query: &'a str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if pair.is_empty() {
            continue;
        }
        let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
        if k == key {
            return Some(percent_decode(&v.replace('+', " ")));
        }
    }
    None
}

pub(crate) fn query_u32(query: &str, key: &str, default: u32) -> u32 {
    query_param(query, key)
        .and_then(|s| s.parse::<u32>().ok())
        .unwrap_or(default)
}

pub(crate) fn query_i32(query: &str, key: &str, default: i32) -> i32 {
    query_param(query, key)
        .and_then(|s| s.parse::<i32>().ok())
        .unwrap_or(default)
}

pub(crate) fn query_usize(query: &str, key: &str, default: usize) -> usize {
    query_param(query, key)
        .and_then(|s| s.parse::<usize>().ok())
        .unwrap_or(default)
}

pub(crate) fn query_f32(query: &str, key: &str, default: f32) -> f32 {
    query_param(query, key)
        .and_then(|s| s.parse::<f32>().ok())
        .filter(|v| v.is_finite())
        .unwrap_or(default)
}

pub(crate) fn parse_channels_param(query: &str, size_c: u32) -> Result<Vec<u32>, String> {
    match query_param(query, "channels") {
        Some(s) if !s.trim().is_empty() => {
            let mut out = Vec::new();
            for part in s.split(',') {
                let p = part.trim();
                if p.is_empty() {
                    continue;
                }
                let idx = p
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid channel index '{p}'"))?;
                if idx >= size_c {
                    return Err(format!("Channel {idx} out of bounds (size_c={size_c})"));
                }
                out.push(idx);
            }
            if out.is_empty() {
                Ok((0..size_c).collect())
            } else {
                Ok(out)
            }
        }
        _ => Ok((0..size_c).collect()),
    }
}

/// Dispatch any `/api/...` route.
pub fn handle_api(
    state: &AppState,
    method: &str,
    path: &str,
    query: &str,
    body: &[u8],
) -> ApiResponse {
    let rest = path.strip_prefix("/api/").unwrap_or("");
    match (method, rest) {
        ("GET", "status") => handle_status(state),
        _ if crate::extensions::ROUTE_NAMES.contains(&(method, path)) =>
            crate::extensions::handle(state, path, body),
        ("GET", "preferences") => crate::preferences::handle(&state.data_dir, None),
        ("POST", "documents/save") => crate::documents::save(state, body),
        ("POST", "preferences") => crate::preferences::handle(&state.data_dir, Some(body)),
        ("GET", "update/check") => handle_update_check(),
        ("POST", "update/apply") => handle_update_apply(state),
        ("GET", "project/classifiers") => handle_project_classifiers(state),
        ("GET", "project/current") => {
            // Reload the view without replacing unsaved in-memory slides, annotations or undo history.
            let Some(proj) = state.slides.current_project() else {
                return ApiResponse::ok_json(&Value::Null);
            };
            let mut payload = project_to_json(&proj, None);
            if !proj.entries.is_empty() {
                let idx = state.slides.foreground_index().filter(|&i| i < proj.entries.len()).unwrap_or(0);
                if let Ok(slide) = state.slides.get_or_open_slide(idx) {
                    payload["initial_slide_info"] = slide_info_json(&slide);
                }
            }
            ApiResponse::ok_json(&payload)
        }
        ("POST", "project/pick" | "project/open") if state.slides.has_dirty_slides() =>
            ApiResponse::err_json("412 Precondition Failed", "Save all changes before switching projects."),
        ("POST", "project/pick") => handle_project_pick(state, body),
        ("POST", "project/open") => handle_project_open(state, body),
        ("POST", "project/pick-folder" | "project/create" | "project/pick-images" | "project/inspect-images" | "project/add-images") =>
            crate::project_edit::handle(state, path, body),
        ("POST", "project/save-all") => {
            let mut saved = 0;
            for slide in state.slides.dirty_slides() {
                if let Err(e) = state.slides.save_slide(&slide) {
                    return ApiResponse::err_json("500 Internal Server Error", format!("{}: {e}", slide.entry.name));
                }
                saved += 1;
            }
            ApiResponse::ok_json(&json!({ "saved": saved, "dirty": state.slides.has_dirty_slides() }))
        }
        ("POST", "project/open-classic") => handle_project_open_classic(state, body),
        _ => {
            if let Some(slide_rest) = rest.strip_prefix("slide/") {
                if let Some((idx_str, endpoint)) = slide_rest.split_once('/') {
                    let Ok(idx) = idx_str.parse::<usize>() else {
                        return ApiResponse::err_json("400 Bad Request", "Invalid slide index");
                    };
                    return handle_slide_route(state, method, idx, endpoint, query, body);
                }
            }
            ApiResponse::err_json("404 Not Found", format!("Unknown API route: {method} {path}"))
        }
    }
}

// ============================================================================
// Project & Status Endpoints
// ============================================================================

fn handle_status(state: &AppState) -> ApiResponse {
    let current_project_path = state
        .slides
        .current_project()
        .map(|p| p.path);
    let recent_projects = load_recent_projects(&state.data_dir);
    ApiResponse::ok_json(&json!({
        "version": env!("CARGO_PKG_VERSION"),
        "commit": env!("QUPATH_DESKTOP_COMMIT"),
        "classic_qupath_available": crate::extensions::classic_available(state),
        "current_project_path": current_project_path,
        "recent_projects": recent_projects,
    }))
}

fn handle_update_check() -> ApiResponse {
    let res = crate::updater::check_for_update();
    ApiResponse::ok_json(&json!(res))
}

fn handle_update_apply(state: &AppState) -> ApiResponse {
    let open_project = state.slides.current_project().map(|p| p.path);
    match crate::updater::apply_update_with_dirty_check(open_project.as_deref(), || {
        state.slides.has_dirty_slides()
    }) {
        Ok(res) => ApiResponse::ok_json(&json!({
            "ok": true,
            "restarting": true,
            "remote_commit": res.remote_commit,
            "remote_version": res.remote_version,
        }))
        .with_shutdown_after_reply(),
        Err(crate::updater::UpdateApplyError::Dirty) => ApiResponse::err_json(
            "409 Conflict",
            "Save unsaved slide changes before updating.",
        ),
        Err(crate::updater::UpdateApplyError::Failed(e)) => ApiResponse::err_json("400 Bad Request", e),
    }
}

fn handle_project_classifiers(state: &AppState) -> ApiResponse {
    use parking_lot::Mutex;
    use std::sync::OnceLock;
    use std::time::UNIX_EPOCH;

    let Some(proj) = state.slides.current_project() else {
        return ApiResponse::ok_json(&json!({ "classifiers": [], "classes": [] }));
    };
    if proj.is_standalone {
        return ApiResponse::ok_json(&json!({ "classifiers": [], "classes": proj.classes }));
    }
    let dir = Path::new(&proj.dir);
    let mtime_of = |p: &Path| -> u128 {
        std::fs::metadata(p)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    };
    let cls_dir = dir.join("classifiers").join("object_classifiers");
    let cls_dir_mt = mtime_of(&cls_dir);
    let classes_mt = mtime_of(&dir.join("classifiers").join("classes.json"));
    let proj_mt = mtime_of(Path::new(&proj.path));

    static CACHE: OnceLock<Mutex<HashMap<String, (u128, u128, u128, Vec<u8>)>>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Some((m1, m2, m3, bytes)) = cache.lock().get(&proj.dir) {
        if *m1 == cls_dir_mt && *m2 == classes_mt && *m3 == proj_mt {
            return ApiResponse {
                status: "200 OK",
                content_type: "application/json; charset=utf-8",
                headers: Vec::new(),
                body: bytes.clone(),
                shutdown_after_reply: false,
            };
        }
    }

    let loaded = load_project_classifiers(dir);
    let classes = load_project_classes_public(dir);
    let body = serde_json::to_vec(&json!({ "classifiers": loaded, "classes": classes }))
        .unwrap_or_else(|_| b"{}".to_vec());
    {
        let mut g = cache.lock();
        if g.len() >= 16 {
            g.clear();
        }
        g.insert(proj.dir.clone(), (cls_dir_mt, classes_mt, proj_mt, body.clone()));
    }
    ApiResponse {
        status: "200 OK",
        content_type: "application/json; charset=utf-8",
        headers: Vec::new(),
        body,
        shutdown_after_reply: false,
    }
}

fn handle_project_pick(state: &AppState, body: &[u8]) -> ApiResponse {
    let parsed = serde_json::from_slice::<Value>(body).ok();
    let client_id = parsed
        .as_ref()
        .and_then(|v| v.get("client_id").and_then(|s| s.as_str()));
    let client_seq = parsed
        .as_ref()
        .and_then(|v| v.get("seq").and_then(|s| s.as_u64()));
    let Some(open_gen) = state.slides.begin_project_open(client_id, client_seq) else {
        return ApiResponse::err_json("409 Conflict", "Project open request superseded");
    };
    let start_dir = state
        .slides
        .current_project()
        .map(|p| PathBuf::from(p.dir));
    let picked = state.window.pick_project_or_slide(start_dir);
    let Some(Some(chosen_path)) = picked else {
        return ApiResponse::ok_json(&json!({ "cancelled": true }));
    };
    match open_project_or_slide_fast(&chosen_path, &state.data_dir, true) {
        Ok((proj, enrich_needed)) => {
            let path_for_recent = proj.path.clone();
            let has_entries = !proj.entries.is_empty();
            let mut payload = project_to_json(&proj, Some(false));
            if let Err(reason) = state.slides.commit_project_if_latest_clean(open_gen, proj) {
                return match reason {
                    crate::slides::ProjectCommitError::DirtySlides =>
                        ApiResponse::err_json("412 Precondition Failed", "Save all changes before switching projects."),
                    crate::slides::ProjectCommitError::Superseded =>
                        ApiResponse::err_json("409 Conflict", "Project open request superseded"),
                };
            }
            if has_entries {
                if let Ok(slide0) = state.slides.get_or_open_slide(0) {
                    if let Some(map) = payload.as_object_mut() {
                        map.insert("initial_slide_info".into(), slide_info_json(&slide0));
                    }
                }
            }
            state.slides.spawn_project_warmer(open_gen, enrich_needed);
            let _ = record_recent_project(&state.data_dir, &path_for_recent);
            ApiResponse::ok_json(&payload)
        }
        Err(e) => ApiResponse::err_json("400 Bad Request", e),
    }
}

fn handle_project_open(state: &AppState, body: &[u8]) -> ApiResponse {
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };
    let Some(path_str) = val.get("path").and_then(|v| v.as_str()).map(str::trim) else {
        return ApiResponse::err_json("400 Bad Request", "Missing `path` field");
    };
    if path_str.is_empty() {
        return ApiResponse::err_json("400 Bad Request", "Empty `path` field");
    }
    let client_id = val.get("client_id").and_then(|s| s.as_str());
    let client_seq = val.get("seq").and_then(|s| s.as_u64());
    let Some(open_gen) = state.slides.begin_project_open(client_id, client_seq) else {
        return ApiResponse::err_json("409 Conflict", "Project open request superseded");
    };
    let defer_meta = val.get("fast").and_then(|v| v.as_bool()).unwrap_or(false);
    match open_project_or_slide_fast(Path::new(path_str), &state.data_dir, defer_meta) {
        Ok((proj, enrich_needed)) => {
            let path_for_recent = proj.path.clone();
            let has_entries = !proj.entries.is_empty();
            let mut payload = project_to_json(&proj, None);
            if let Err(reason) = state.slides.commit_project_if_latest_clean(open_gen, proj) {
                return match reason {
                    crate::slides::ProjectCommitError::DirtySlides =>
                        ApiResponse::err_json("412 Precondition Failed", "Save all changes before switching projects."),
                    crate::slides::ProjectCommitError::Superseded =>
                        ApiResponse::err_json("409 Conflict", "Project open request superseded"),
                };
            }
            if has_entries {
                if let Ok(slide0) = state.slides.get_or_open_slide(0) {
                    if let Some(map) = payload.as_object_mut() {
                        map.insert("initial_slide_info".into(), slide_info_json(&slide0));
                    }
                }
            }
            state.slides.spawn_project_warmer(open_gen, enrich_needed);
            let _ = record_recent_project(&state.data_dir, &path_for_recent);
            ApiResponse::ok_json(&payload)
        }
        Err(e) => ApiResponse::err_json("400 Bad Request", e),
    }
}

pub(crate) fn project_to_json(proj: &crate::project::LoadedProject, cancelled: Option<bool>) -> Value {
    let mut obj = json!({
        "name": proj.name,
        "path": proj.path,
        "dir": proj.dir,
        "entries": proj.entries,
        "classifiers": proj.classifiers,
        "classes": proj.classes,
    });
    if let Some(c) = cancelled {
        if let Some(map) = obj.as_object_mut() {
            map.insert("cancelled".into(), json!(c));
        }
    }
    obj
}

fn handle_project_open_classic(state: &AppState, _body: &[u8]) -> ApiResponse {
    // Older clients also use the validated launcher. Only the active project can be handed off.
    let mode = if state.slides.current_project().is_some() { "project" } else { "launch" };
    crate::extensions::handle(state, "/api/extensions/open-classic", json!({ "mode": mode }).to_string().as_bytes())
}

// ============================================================================
// Slide Endpoints (`/api/slide/:idx/...`)
// ============================================================================

fn handle_slide_route(
    state: &AppState,
    method: &str,
    idx: usize,
    endpoint: &str,
    query: &str,
    body: &[u8],
) -> ApiResponse {
    // Thumbnails are served on a lightweight path that NEVER opens `.qpdata`, evicts LRU slides,
    // or spawns neighbor preloads (preventing sidebar thumbnail loads from starving file stepping).
    if method == "GET" && endpoint == "thumbnail.png" {
        let z = query_u32(query, "z", 0);
        let t = query_u32(query, "t", 0);
        let live = query_u32(query, "live", 0) != 0;
        return match state.slides.get_slide_thumbnail(idx, z, t, live) {
            Ok((content_type, body)) => ApiResponse {
                status: "200 OK",
                content_type,
                headers: Vec::new(),
                body,
                shutdown_after_reply: false,
            },
            Err(e) => ApiResponse::err_json("404 Not Found", e),
        };
    }

    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("404 Not Found", e),
    };

    match (method, endpoint) {
        _ if endpoint.starts_with("layers/") =>
            crate::layers::handle_layers_route(state, &slide, method, endpoint, query, body),
        _ if endpoint == "tma" || endpoint.starts_with("tma/") =>
            crate::tma::handle_tma_route(state, &slide, method, endpoint, query, body),
        ("GET", "info") => handle_slide_info(&slide, query),
        ("GET", "histograms") => handle_slide_histograms(state, &slide, query),
        ("GET", "overview-raw") => handle_slide_overview_raw(state, &slide, query),
        ("GET", "tile-raw") => handle_slide_tile_raw(state, &slide, query),
        ("GET", "overlay-tile") => handle_slide_overlay_tile(&slide, query),
        ("GET", "cells-vector") => handle_slide_cells_vector(&slide, query),
        ("GET", "annotations") => {
            let resp = handle_slide_annotations_get(&slide, query);
            state.slides.trim_loaded_stores(slide.index);
            resp
        }
        ("POST", "annotations") => handle_slide_annotations_post(&slide, body),
        ("GET", "annotation-history") => {
            let (undo, redo) = slide.live.read().history.available();
            ApiResponse::ok_json(&json!({ "undo": undo, "redo": redo }))
        }
        ("POST", "undo" | "redo") => {
            let _pin = slide.pin_store();
            if !slide.live.write().restore_annotation_edit(endpoint == "redo") {
                return ApiResponse::err_json("409 Conflict", format!("No annotation edit to {endpoint}"));
            }
            ApiResponse::ok_json(&json!({"ok": true}))
        }
        ("GET", "hit-test") => handle_slide_hit_test(&slide, query),
        ("GET", "measurements") => handle_slide_measurements(&slide, query),
        ("POST", "save-csv") => {
            if state.headless || !state.window.is_running() {
                return ApiResponse::err_json("409 Conflict", "No desktop window available");
            }
            let csv = handle_slide_export_csv(&slide, query);
            if csv.status != "200 OK" { return csv; }
            let name = match query_param(query, "kind").as_deref() {
                Some("annotations") => "annotations.csv",
                _ => "detections.csv",
            };
            crate::documents::save_bytes(name, &csv.body)
        }
        ("GET", "export-csv") => handle_slide_export_csv(&slide, query),
        ("POST", "classify") => handle_slide_classify(state, &slide, body),
        ("POST", "threshold-tissue") => handle_slide_threshold_tissue(state, &slide, body),
        ("POST", "detect-cells") => handle_slide_detect_cells(state, &slide, body),
        ("POST", "save") => handle_slide_save(state, &slide),
        ("POST", "display") => handle_slide_display(state, &slide, body),
        _ => ApiResponse::err_json(
            "404 Not Found",
            format!("Unknown slide route: {method} /api/slide/{idx}/{endpoint}"),
        ),
    }
}

pub(crate) fn slide_info_json(slide: &OpenedSlide) -> Value {
    let meta = slide.meta();
    let levels: Vec<Value> = meta
        .levels
        .iter()
        .map(|l| {
            json!({
                "level": l.level,
                "downsample": l.downsample,
                "width": l.width,
                "height": l.height,
                "tiles_x": l.tiles_x,
                "tiles_y": l.tiles_y,
            })
        })
        .collect();

    let store_opt = slide.store.read().clone();
    let rtree_ready = store_opt
        .as_ref()
        .map(|s| s.is_rtree_ready())
        .unwrap_or(true);
    let live = slide.live.read();
    let (object_counts, class_counts) = slide.cached_counts(store_opt.as_ref(), &live);

    let metadata_warning = match (slide.entry.expected_width, slide.entry.expected_height) {
        (Some(ew), Some(eh)) if ew != meta.width || eh != meta.height => {
            let fname = std::path::Path::new(&slide.entry.image_path)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&slide.entry.image_path);
            Some(format!(
                "Image size mismatch: project expects {ew}×{eh}, but {fname} is {}×{} (using file size)",
                meta.width, meta.height
            ))
        }
        _ => None,
    };

    json!({
        "index": slide.index,
        "id": slide.entry.id,
        "name": slide.entry.name,
        "width": meta.width,
        "height": meta.height,
        "tile_width": meta.tile_width,
        "tile_height": meta.tile_height,
        "pixel_width_um": meta.pixel_width_microns,
        "pixel_height_um": meta.pixel_height_microns,
        "n_channels": meta.size_c,
        "n_z": meta.size_z,
        "n_t": meta.size_t,
        "pixel_type": meta.pixel_type,
        "is_rgb": meta.is_rgb,
        "levels": levels,
        "overview_level": meta.overview_level,
        "channels": live.channels,
        "object_counts": object_counts,
        "class_counts": class_counts,
        "rtree_ready": rtree_ready,
        "dirty": live.dirty,
        "metadata_warning": metadata_warning,
    })
}

fn handle_slide_info(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let fast = query_u32(query, "fast", 0) != 0;
    let _pin = if !fast {
        Some(slide.pin_store())
    } else {
        None
    };
    ApiResponse::ok_json(&slide_info_json(slide))
}

fn handle_slide_histograms(state: &AppState, slide: &OpenedSlide, query: &str) -> ApiResponse {
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);
    let ov = match state.slides.load_preview(slide, z, t) {
        Ok(o) => o,
        Err(e) => return ApiResponse::err_json("500 Internal Server Error", e),
    };

    let ch_names: Vec<String> = slide
        .live
        .read()
        .channels
        .iter()
        .map(|c| c.name.clone())
        .collect();

    let nc = ov.size_c as usize;
    let bps = ov.bytes_per_sample as usize;
    let plane_bytes = (ov.width as usize) * (ov.height as usize) * bps;
    let ptype = ov.pixel_type_code;

    // Fast path (~0.05 ms instead of 50-258 ms): derive 256-bin histograms and quantiles directly
    // from precomputed 1024-bin `ov.stats` whenever a channel has valid non-empty bins and
    // `min < max`. Constant or empty channels fall back to the exact pixel scan so `min = max = mean = v`.
    let channels: Vec<Value> = (0..nc)
        .into_par_iter()
        .map(|c| {
            let fast_stats = ov.stats.get(c).filter(|st| {
                st.min.is_finite()
                    && st.max.is_finite()
                    && st.min < st.max
                    && st.counts.iter().copied().sum::<u64>() > 0
            });
            let (min, max, p01, p99, p999, mean, bins) = if let Some(st) = fast_stats {
                rebin_stats_to_256(st.min, st.max, &st.counts)
            } else {
                let slice = &ov.planes[c * plane_bytes..(c + 1) * plane_bytes];
                compute_256_hist_and_percentiles(slice, ptype)
            };
            let name = ch_names
                .get(c)
                .cloned()
                .unwrap_or_else(|| format!("Channel {}", c + 1));
            json!({
                "index": c,
                "name": name,
                "min": min,
                "max": max,
                "p01": p01,
                "p99": p99,
                "p999": p999,
                "mean": mean,
                "bins": bins,
            })
        })
        .collect();

    ApiResponse::ok_json(&json!({ "channels": channels }))
}

fn rebin_stats_to_256(
    vmin: f64,
    vmax: f64,
    counts: &[u64],
) -> (f64, f64, f64, f64, f64, f64, Vec<u64>) {
    let n = counts.len();
    let total: u64 = counts.iter().copied().sum();
    if total == 0 || !vmin.is_finite() || !vmax.is_finite() || n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, vec![0u64; 256]);
    }
    if vmax <= vmin {
        let mut bins = vec![0u64; 256];
        bins[0] = total;
        return (vmin, vmax, vmin, vmax, vmax, vmin, bins);
    }
    let bin_w = (vmax - vmin) / (n as f64);
    let mut weighted_sum = 0.0f64;
    for (i, &c) in counts.iter().enumerate() {
        weighted_sum += (c as f64) * (vmin + (i as f64 + 0.5) * bin_w);
    }
    let mean = weighted_sum / (total as f64);
    let quantile = |q: f64| -> f64 {
        let target = (total as f64) * q;
        let mut acc = 0.0f64;
        for (i, &c) in counts.iter().enumerate() {
            let cf = c as f64;
            if acc + cf >= target && cf > 0.0 {
                let frac = ((target - acc) / cf).clamp(0.0, 1.0);
                return vmin + (i as f64 + frac) * bin_w;
            }
            acc += cf;
        }
        vmax
    };
    let p01 = quantile(0.01);
    let p99 = quantile(0.99);
    let p999 = quantile(0.999);
    let mut bins = vec![0u64; 256];
    for (i, &c) in counts.iter().enumerate() {
        let dst = (i * 256) / n;
        bins[dst.min(255)] += c;
    }
    (vmin, vmax, p01, p99, p999, mean, bins)
}

fn compute_256_hist_and_percentiles(
    slice: &[u8],
    pixel_type: u32,
) -> (f64, f64, f64, f64, f64, f64, Vec<u64>) {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;
    let mut sum = 0.0f64;
    let mut count = 0u64;

    let visit = |f: &mut dyn FnMut(f64)| match pixel_type {
        PIXEL_FLOAT32 => {
            for ch in slice.chunks_exact(4) {
                let v = f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64;
                if v.is_finite() {
                    f(v);
                }
            }
        }
        PIXEL_FLOAT16 => {
            for ch in slice.chunks_exact(2) {
                let v = f16_bits_to_f32(u16::from_ne_bytes([ch[0], ch[1]])) as f64;
                if v.is_finite() {
                    f(v);
                }
            }
        }
        PIXEL_UINT16 => {
            for ch in slice.chunks_exact(2) {
                f(u16::from_ne_bytes([ch[0], ch[1]]) as f64);
            }
        }
        PIXEL_UINT8 => {
            for &b in slice {
                f(b as f64);
            }
        }
        PIXEL_INT16 => {
            for ch in slice.chunks_exact(2) {
                f(i16::from_ne_bytes([ch[0], ch[1]]) as f64);
            }
        }
        PIXEL_INT8 => {
            for &b in slice {
                f((b as i8) as f64);
            }
        }
        PIXEL_UINT32 => {
            for ch in slice.chunks_exact(4) {
                f(u32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64);
            }
        }
        PIXEL_INT32 => {
            for ch in slice.chunks_exact(4) {
                f(i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64);
            }
        }
        PIXEL_FLOAT64 => {
            for ch in slice.chunks_exact(8) {
                let v = f64::from_ne_bytes([
                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                ]);
                if v.is_finite() {
                    f(v);
                }
            }
        }
        _ => {}
    };

    visit(&mut |v| {
        if v < vmin { vmin = v; }
        if v > vmax { vmax = v; }
        sum += v;
        count += 1;
    });

    if count == 0 || !vmin.is_finite() || !vmax.is_finite() {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, vec![0u64; 256]);
    }
    let mean = sum / (count as f64);
    if vmax <= vmin {
        let mut bins = vec![0u64; 256];
        bins[0] = count;
        return (vmin, vmax, vmin, vmax, vmax, mean, bins);
    }

    // 1024-bin internal histogram for precise p01 / p99 / p999, rebinned 4:1 into 256 bins
    let mut hi_bins = [0u64; 1024];
    let inv_range = 1024.0 / (vmax - vmin);
    visit(&mut |v| {
        let idx = (((v - vmin) * inv_range) as isize).clamp(0, 1023) as usize;
        hi_bins[idx] += 1;
    });

    let quantile = |q: f64| -> f64 {
        let target = (count as f64) * q;
        let mut acc = 0.0f64;
        let bin_w = (vmax - vmin) / 1024.0;
        for (i, &c) in hi_bins.iter().enumerate() {
            let cf = c as f64;
            if acc + cf >= target && cf > 0.0 {
                let frac = ((target - acc) / cf).clamp(0.0, 1.0);
                return vmin + (i as f64 + frac) * bin_w;
            }
            acc += cf;
        }
        vmax
    };

    let p01 = quantile(0.01);
    let p99 = quantile(0.99);
    let p999 = quantile(0.999);
    let mut bins = vec![0u64; 256];
    for i in 0..256 {
        bins[i] = hi_bins[i * 4] + hi_bins[i * 4 + 1] + hi_bins[i * 4 + 2] + hi_bins[i * 4 + 3];
    }

    (vmin, vmax, p01, p99, p999, mean, bins)
}

/// Pack planar native slices into our 16-byte LE wire header + payload for WebGL2 `texImage2D`.
/// Header: `[u32 width, u32 height, u32 n_channels, u32 pixel_type_code]`
/// where wire pixel_type_code is `0=UINT8, 1=UINT16, 2=FLOAT32, 3=RGB8_INTERLEAVED`.
pub(crate) fn pack_raw_planes_wire(
    width: u32,
    height: u32,
    pixel_type_code: u32,
    is_rgb: bool,
    channels: &[u32],
    planes: &[&[u8]],
) -> Vec<u8> {
    let n_pix = (width as usize) * (height as usize);
    let n_ch = planes.len() as u32;

    // Interleaved RGB8 fast path when image is RGB8 and caller requests standard [0, 1, 2]
    if is_rgb
        && pixel_type_code == PIXEL_UINT8
        && channels.len() == 3
        && channels == [0, 1, 2]
        && planes.len() == 3
        && planes[0].len() >= n_pix
        && planes[1].len() >= n_pix
        && planes[2].len() >= n_pix
    {
        let mut out = Vec::with_capacity(16 + n_pix * 3);
        out.extend_from_slice(&width.to_le_bytes());
        out.extend_from_slice(&height.to_le_bytes());
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&WIRE_RGB8_INTERLEAVED.to_le_bytes());
        let (r, g, b) = (planes[0], planes[1], planes[2]);
        for i in 0..n_pix {
            out.push(r[i]);
            out.push(g[i]);
            out.push(b[i]);
        }
        return out;
    }

    match pixel_type_code {
        PIXEL_UINT8 => {
            let mut out = Vec::with_capacity(16 + n_pix * planes.len());
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&n_ch.to_le_bytes());
            out.extend_from_slice(&WIRE_UINT8.to_le_bytes());
            for p in planes {
                out.extend_from_slice(&p[..n_pix]);
            }
            out
        }
        PIXEL_UINT16 => {
            let plane_bytes = n_pix * 2;
            let mut out = Vec::with_capacity(16 + plane_bytes * planes.len());
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&n_ch.to_le_bytes());
            out.extend_from_slice(&WIRE_UINT16.to_le_bytes());
            #[cfg(target_endian = "little")]
            for p in planes {
                out.extend_from_slice(&p[..plane_bytes]);
            }
            #[cfg(target_endian = "big")]
            for p in planes {
                for ch in p[..plane_bytes].chunks_exact(2) {
                    let v = u16::from_ne_bytes([ch[0], ch[1]]);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        }
        PIXEL_FLOAT32 => {
            let plane_bytes = n_pix * 4;
            let mut out = Vec::with_capacity(16 + plane_bytes * planes.len());
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&n_ch.to_le_bytes());
            out.extend_from_slice(&WIRE_FLOAT32.to_le_bytes());
            #[cfg(target_endian = "little")]
            for p in planes {
                out.extend_from_slice(&p[..plane_bytes]);
            }
            #[cfg(target_endian = "big")]
            for p in planes {
                for ch in p[..plane_bytes].chunks_exact(4) {
                    let v = f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        }
        PIXEL_FLOAT16 => {
            let plane_bytes = n_pix * 2;
            let mut out = Vec::with_capacity(16 + plane_bytes * planes.len());
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&n_ch.to_le_bytes());
            out.extend_from_slice(&WIRE_FLOAT16.to_le_bytes());
            #[cfg(target_endian = "little")]
            for p in planes {
                out.extend_from_slice(&p[..plane_bytes]);
            }
            #[cfg(target_endian = "big")]
            for p in planes {
                for ch in p[..plane_bytes].chunks_exact(2) {
                    let v = u16::from_ne_bytes([ch[0], ch[1]]);
                    out.extend_from_slice(&v.to_le_bytes());
                }
            }
            out
        }
        // Convert other integer/float64 TIFF formats to LE FLOAT32 for clean WebGL2 consumption
        other => {
            let plane_bytes = n_pix * 4;
            let mut out = Vec::with_capacity(16 + plane_bytes * planes.len());
            out.extend_from_slice(&width.to_le_bytes());
            out.extend_from_slice(&height.to_le_bytes());
            out.extend_from_slice(&n_ch.to_le_bytes());
            out.extend_from_slice(&WIRE_FLOAT32.to_le_bytes());
            for p in planes {
                match other {
                    PIXEL_INT8 => {
                        for &b in &p[..n_pix] {
                            out.extend_from_slice(&((b as i8) as f32).to_le_bytes());
                        }
                    }
                    PIXEL_INT16 => {
                        for ch in p[..n_pix * 2].chunks_exact(2) {
                            let v = i16::from_ne_bytes([ch[0], ch[1]]) as f32;
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_UINT32 => {
                        for ch in p[..n_pix * 4].chunks_exact(4) {
                            let v = u32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32;
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_INT32 => {
                        for ch in p[..n_pix * 4].chunks_exact(4) {
                            let v = i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32;
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_FLOAT64 => {
                        for ch in p[..n_pix * 8].chunks_exact(8) {
                            let v = f64::from_ne_bytes([
                                ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                            ]) as f32;
                            out.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => {
                        out.resize(out.len() + plane_bytes, 0);
                    }
                }
            }
            out
        }
    }
}

/// Area-averaging (box filter) downsampler for overview planes so small bright biological
/// features (nuclei, puncta) never drop out or alias when resizing large overviews.
fn downsample_plane_box(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    pixel_type_code: u32,
    bps: usize,
) -> Vec<u8> {
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut out = vec![0u8; dw * dh * bps];
    let x_spans: Vec<(usize, usize)> = (0..dw)
        .map(|dx| {
            let x0 = (dx * sw) / dw;
            let x1 = (((dx + 1) * sw) / dw).max(x0 + 1).min(sw);
            (x0, x1)
        })
        .collect();

    match pixel_type_code {
        PIXEL_FLOAT32 => {
            for dy in 0..dh {
                let y0 = (dy * sh) / dh;
                let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
                let dst_row = &mut out[dy * dw * 4..(dy + 1) * dw * 4];
                for (dx, &(x0, x1)) in x_spans.iter().enumerate() {
                    let mut sum = 0.0f64;
                    let mut cnt = 0u32;
                    for sy in y0..y1 {
                        let row_off = sy * sw * 4;
                        for sx in x0..x1 {
                            let o = row_off + sx * 4;
                            let v = f32::from_ne_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
                            if v.is_finite() {
                                sum += v as f64;
                                cnt += 1;
                            }
                        }
                    }
                    let avg = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
                    dst_row[dx * 4..dx * 4 + 4].copy_from_slice(&avg.to_ne_bytes());
                }
            }
        }
        PIXEL_FLOAT16 => {
            for dy in 0..dh {
                let y0 = (dy * sh) / dh;
                let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
                let dst_row = &mut out[dy * dw * 2..(dy + 1) * dw * 2];
                for (dx, &(x0, x1)) in x_spans.iter().enumerate() {
                    let mut sum = 0.0f64;
                    let mut cnt = 0u32;
                    for sy in y0..y1 {
                        let row_off = sy * sw * 2;
                        for sx in x0..x1 {
                            let o = row_off + sx * 2;
                            let v = f16_bits_to_f32(u16::from_ne_bytes([src[o], src[o + 1]]));
                            if v.is_finite() {
                                sum += v as f64;
                                cnt += 1;
                            }
                        }
                    }
                    let avg = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.0 };
                    dst_row[dx * 2..dx * 2 + 2].copy_from_slice(&f32_to_f16_bits(avg).to_ne_bytes());
                }
            }
        }
        PIXEL_UINT16 => {
            for dy in 0..dh {
                let y0 = (dy * sh) / dh;
                let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
                let dst_row = &mut out[dy * dw * 2..(dy + 1) * dw * 2];
                for (dx, &(x0, x1)) in x_spans.iter().enumerate() {
                    let mut sum = 0u64;
                    let mut cnt = 0u64;
                    for sy in y0..y1 {
                        let row_off = sy * sw * 2;
                        for sx in x0..x1 {
                            let o = row_off + sx * 2;
                            sum += u16::from_ne_bytes([src[o], src[o + 1]]) as u64;
                            cnt += 1;
                        }
                    }
                    let avg = ((sum + cnt / 2) / cnt.max(1)).min(u16::MAX as u64) as u16;
                    dst_row[dx * 2..dx * 2 + 2].copy_from_slice(&avg.to_ne_bytes());
                }
            }
        }
        PIXEL_UINT8 => {
            for dy in 0..dh {
                let y0 = (dy * sh) / dh;
                let y1 = (((dy + 1) * sh) / dh).max(y0 + 1).min(sh);
                let dst_row = &mut out[dy * dw..(dy + 1) * dw];
                for (dx, &(x0, x1)) in x_spans.iter().enumerate() {
                    let mut sum = 0u32;
                    let mut cnt = 0u32;
                    for sy in y0..y1 {
                        let row_off = sy * sw;
                        for sx in x0..x1 {
                            sum += src[row_off + sx] as u32;
                            cnt += 1;
                        }
                    }
                    dst_row[dx] = ((sum + cnt / 2) / cnt.max(1)).min(255) as u8;
                }
            }
        }
        _ => {
            for dy in 0..dh {
                let sy = (((dy as f64 + 0.5) * (sh as f64) / (dh as f64)) as usize)
                    .min(sh.saturating_sub(1));
                let src_row = &src[sy * sw * bps..(sy + 1) * sw * bps];
                let dst_row = &mut out[dy * dw * bps..(dy + 1) * dw * bps];
                for (dx, &(x0, x1)) in x_spans.iter().enumerate() {
                    let sx = ((x0 + x1) / 2).min(sw.saturating_sub(1));
                    let s = sx * bps;
                    let d = dx * bps;
                    dst_row[d..d + bps].copy_from_slice(&src_row[s..s + bps]);
                }
            }
        }
    }
    out
}

fn pack_f32_planes_to_f16_wire(width: u32, height: u32, planes: &[&[u8]]) -> Vec<u8> {
    let n_pix = (width as usize) * (height as usize);
    let n_ch = planes.len() as u32;
    let plane_bytes_f16 = n_pix * 2;
    let mut out = vec![0u8; 16 + plane_bytes_f16 * planes.len()];
    out[0..4].copy_from_slice(&width.to_le_bytes());
    out[4..8].copy_from_slice(&height.to_le_bytes());
    out[8..12].copy_from_slice(&n_ch.to_le_bytes());
    out[12..16].copy_from_slice(&WIRE_FLOAT16.to_le_bytes());
    let body = &mut out[16..];
    body.par_chunks_exact_mut(plane_bytes_f16)
        .zip(planes.par_iter())
        .for_each(|(dst_plane, &src_plane)| {
            #[cfg(target_endian = "little")]
            {
                if let (Ok(src_f32), Ok(dst_u16)) = (
                    bytemuck::try_cast_slice::<u8, f32>(&src_plane[..n_pix * 4]),
                    bytemuck::try_cast_slice_mut::<u8, u16>(dst_plane),
                ) {
                    pack_f32_to_f16_slice(src_f32, dst_u16);
                    return;
                }
            }
            for (dst_chunk, src_chunk) in dst_plane
                .chunks_exact_mut(2)
                .zip(src_plane[..n_pix * 4].chunks_exact(4))
            {
                let v = f32::from_ne_bytes([src_chunk[0], src_chunk[1], src_chunk[2], src_chunk[3]]);
                dst_chunk.copy_from_slice(&f32_to_f16_bits(v).to_le_bytes());
            }
        });
    out
}

fn handle_slide_overview_raw(state: &AppState, slide: &Arc<OpenedSlide>, query: &str) -> ApiResponse {
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);
    let max_dim = query_u32(query, "max_dim", 0);
    let want_f16 = query_u32(query, "f16", 0) != 0;
    let channels = match parse_channels_param(query, slide.meta().size_c) {
        Ok(c) => c,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    let use_preview = max_dim > 0 && max_dim <= 1600 && want_f16;
    let ov = match if use_preview {
        state.slides.load_preview(slide, z, t)
    } else {
        state.slides.load_overview(slide, z, t)
    } {
        Ok(o) => o,
        Err(e) => return ApiResponse::err_json("500 Internal Server Error", e),
    };
    let bps = ov.bytes_per_sample as usize;
    let plane_bytes = (ov.width as usize) * (ov.height as usize) * bps;
    let raw_slices: Vec<&[u8]> = channels
        .iter()
        .map(|&c| &ov.planes[(c as usize) * plane_bytes..(c as usize + 1) * plane_bytes])
        .collect();

    let need_resize = max_dim > 0 && (ov.width > max_dim || ov.height > max_dim);
    let (out_w, out_h, resized_planes): (u32, u32, Vec<Vec<u8>>) = if need_resize {
        let (dw, dh) = if ov.width >= ov.height {
            let w = max_dim.max(1);
            let h = ((ov.height as f64) * (w as f64) / (ov.width.max(1) as f64))
                .round()
                .max(1.0) as u32;
            (w, h)
        } else {
            let h = max_dim.max(1);
            let w = ((ov.width as f64) * (h as f64) / (ov.height.max(1) as f64))
                .round()
                .max(1.0) as u32;
            (w, h)
        };
        let planes = raw_slices
            .par_iter()
            .map(|&p| downsample_plane_box(p, ov.width, ov.height, dw, dh, ov.pixel_type_code, bps))
            .collect();
        (dw, dh, planes)
    } else {
        (ov.width, ov.height, Vec::new())
    };

    let plane_slices: Vec<&[u8]> = if need_resize {
        resized_planes.iter().map(|v| v.as_slice()).collect()
    } else {
        raw_slices
    };

    // Match qupath-rust-core's F16 range guard: stay in full F32 if values exceed 60_000 or
    // fall into F16's subnormal precision region (0 < max_abs < 2e-4).
    let can_pack_f16 = want_f16
        && ov.pixel_type_code == PIXEL_FLOAT32
        && channels.iter().all(|&c| {
            ov.stats.get(c as usize).is_some_and(|st| {
                let max_abs = st.min.abs().max(st.max.abs());
                st.min.is_finite()
                    && st.max.is_finite()
                    && max_abs <= 60_000.0
                    && (max_abs == 0.0 || max_abs >= 2e-4)
            })
        });

    let payload = if can_pack_f16 {
        pack_f32_planes_to_f16_wire(out_w, out_h, &plane_slices)
    } else {
        pack_raw_planes_wire(
            out_w,
            out_h,
            ov.pixel_type_code,
            ov.is_rgb,
            &channels,
            &plane_slices,
        )
    };
    // Once a slide settles long enough for overview-raw to run (~200 ms), quietly pre-open its
    // TiffHandle on the background prefetch worker so the first zoom tick pays 0 ms SMB open cost.
    if slide.tiff_if_open().is_none() {
        state.slides.enqueue_tiff_warmup(Arc::clone(slide));
    }
    ApiResponse::binary(payload)
}

fn handle_slide_tile_raw(state: &AppState, slide: &OpenedSlide, query: &str) -> ApiResponse {
    let level = query_usize(query, "level", 0);
    let tx = query_u32(query, "tx", 0);
    let ty = query_u32(query, "ty", 0);
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);
    let channels = match parse_channels_param(query, slide.meta().size_c) {
        Ok(c) => c,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };

    let tile = match state
        .slides
        .read_tile_foreground(slide, level, tx, ty, z, t, &channels)
    {
        Ok(r) => r,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };

    let plane_slices: Vec<&[u8]> = tile.planes.iter().map(|v| v.as_slice()).collect();
    let payload = pack_raw_planes_wire(
        tile.width,
        tile.height,
        tile.pixel_type_code,
        tile.is_rgb,
        &channels,
        &plane_slices,
    );
    ApiResponse::binary(payload).with_header("X-Tile-Cache", tile.cache_source.as_header_str())
}

fn handle_slide_overlay_tile(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let origin_x = query_f32(query, "x", 0.0);
    let origin_y = query_f32(query, "y", 0.0);
    let w = query_u32(query, "w", 512).clamp(1, 4096);
    let h = query_u32(query, "h", 512).clamp(1, 4096);
    let ds = query_f32(query, "ds", 1.0).max(1e-4);
    let z = query_i32(query, "z", 0);
    let t = query_i32(query, "t", 0);
    let mut flags = query_u32(query, "flags", 7);
    let fill_alpha = query_u32(query, "fill_alpha", 96).min(255) as u8;
    let hidden_raw = query_param(query, "hidden_classes").unwrap_or_default();

    let _pin = slide.pin_store();
    let n_pix = (w as usize) * (h as usize);
    let store_opt = slide.store.read().clone();
    let Some(store) = store_opt else {
        return ApiResponse::binary(Vec::new())
            .with_header("X-Width", w.to_string())
            .with_header("X-Height", h.to_string())
            .with_header("X-Drawn", "0");
    };

    let live = slide.live.read();
    let hidden_set: HashSet<String> = hidden_raw
        .split(',')
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if hidden_set.contains("Unclassified") || hidden_set.contains("__unclassified__") {
        flags |= 16; // bit 4 = hide_unclassified
    }

    let class_colors: Vec<u32> = live.classes.iter().map(|c| c.color as u32).collect();
    let class_hidden: Vec<u8> = live
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| {
            if hidden_set.contains(&c.name) || hidden_set.contains(&i.to_string()) {
                1u8
            } else {
                0u8
            }
        })
        .collect();

    let overrides = if live.object_class_overrides.len() == store.objects().len() {
        Some(live.object_class_overrides.as_slice())
    } else {
        None
    };

    let mut argb = vec![0u32; n_pix];
    let drawn = store.rasterize_tile_into(
        w,
        h,
        origin_x,
        origin_y,
        ds,
        z,
        t,
        flags,
        fill_alpha,
        0x00FF_3333, // default detection red
        0x0044_CC44, // tile color
        &class_colors,
        &class_hidden,
        overrides,
        &mut argb,
    );

    if drawn <= 0 {
        return ApiResponse::binary(Vec::new())
            .with_header("X-Width", w.to_string())
            .with_header("X-Height", h.to_string())
            .with_header("X-Drawn", "0");
    }

    // Convert ARGB `u32` (0xAARRGGBB) -> raw RGBA `[R, G, B, A]` bytes in-place.
    qupath_rust_core::tiff::argb_to_rgba_in_place(&mut argb);
    let rgba = bytemuck::cast_slice::<u32, u8>(&argb).to_vec();

    ApiResponse::binary(rgba)
        .with_header("X-Width", w.to_string())
        .with_header("X-Height", h.to_string())
        .with_header("X-Drawn", drawn.to_string())
}

fn kind_to_str(kind: u8) -> &'static str {
    match kind {
        KIND_ANNOTATION => "annotation",
        KIND_CELL => "cell",
        KIND_DETECTION => "detection",
        KIND_TILE => "tile",
        _ => "object",
    }
}

fn handle_slide_cells_vector(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let _pin = slide.pin_store();
    let min_x = query_f32(query, "min_x", 0.0);
    let min_y = query_f32(query, "min_y", 0.0);
    let max_x = query_f32(query, "max_x", slide.meta().width as f32);
    let max_y = query_f32(query, "max_y", slide.meta().height as f32);
    let z = query_i32(query, "z", 0);
    let t = query_i32(query, "t", 0);
    let max_hits = query_usize(query, "max", 8000).clamp(1, 50_000);

    let store_opt = slide.store.read().clone();
    let Some(store) = store_opt else {
        return ApiResponse::ok_json(&json!({
            "truncated": false,
            "count": 0,
            "cells": [],
        }));
    };

    let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);
    let (indices, truncated) = store.query_rect(min_x, min_y, max_x, max_y, z, t, det_mask, max_hits);
    let objs = store.objects();
    let live = slide.live.read();

    let mut cells = Vec::with_capacity(indices.len());
    for idx in indices {
        let i = idx as usize;
        let o = &objs[i];
        let cidx = live
            .object_class_overrides
            .get(i)
            .copied()
            .unwrap_or(o.class_idx);
        let (class_name, color) = if cidx >= 0 {
            match live.classes.get(cidx as usize) {
                Some(c) => (Some(c.name.clone()), c.color),
                None => (None, if (o.obj_flags & 2) != 0 { o.color } else { 0xFFFF_3333u32 as i32 }),
            }
        } else {
            (None, if (o.obj_flags & 2) != 0 { o.color } else { 0xFFFF_3333u32 as i32 })
        };

        let (rings, _) = extract_object_rings(&store, o);
        let roi = rings.into_iter().next().unwrap_or_default();
        let nucleus = if o.kind == KIND_CELL {
            extract_nucleus_ring(&store, o)
        } else {
            None
        };

        let mut cell_obj = json!({
            "idx": idx,
            "kind": kind_to_str(o.kind),
            "class_name": class_name,
            "color": color,
            "roi": roi,
        });
        if let Some(nuc) = nucleus {
            cell_obj["nucleus"] = json!(nuc);
        }
        cells.push(cell_obj);
    }

    ApiResponse::ok_json(&json!({
        "truncated": truncated,
        "count": cells.len(),
        "cells": cells,
    }))
}

#[derive(serde::Serialize)]
struct AnnotationWire<'a> {
    id: &'a str,
    name: &'a Option<String>,
    class_name: &'a Option<String>,
    color: i32,
    locked: bool,
    roi_type: &'static str,
    z: i32,
    t: i32,
    area_px: f64,
    rings: std::borrow::Cow<'a, [Ring]>,
    bbox: [f32; 4],
}

fn decimate_ring_for_display(ring: &[[f32; 2]], ds: f32) -> Ring {
    let eps = 0.75 * ds;
    if ring.len() <= 64 {
        return simplify_ring_rdp(ring, eps);
    }
    // O(N) radial pre-filter (0.35 * ds) collapses dense sub-pixel vertices before RDP,
    // cutting display decimation of 200k+ vertex contours by 10-20x while keeping < 0.35 px accuracy.
    let min_d_sq = (0.35 * ds) * (0.35 * ds);
    let mut pre: Ring = Vec::with_capacity(ring.len() / 4);
    let mut last = ring[0];
    pre.push(last);
    for &p in &ring[1..ring.len() - 1] {
        let dx = p[0] - last[0];
        let dy = p[1] - last[1];
        if dx * dx + dy * dy >= min_d_sq {
            pre.push(p);
            last = p;
        }
    }
    pre.push(ring[ring.len() - 1]);
    simplify_ring_rdp(&pre, eps)
}

fn decimate_polyline_for_display(pts: &[[f32; 2]], ds: f32) -> Ring {
    let eps = 0.75 * ds;
    if pts.len() <= 64 {
        return simplify_open_polyline_rdp(pts, eps);
    }
    let min_d_sq = (0.35 * ds) * (0.35 * ds);
    let mut pre: Ring = Vec::with_capacity(pts.len() / 4);
    let mut last = pts[0];
    pre.push(last);
    for &p in &pts[1..pts.len() - 1] {
        let dx = p[0] - last[0];
        let dy = p[1] - last[1];
        if dx * dx + dy * dy >= min_d_sq {
            pre.push(p);
            last = p;
        }
    }
    pre.push(pts[pts.len() - 1]);
    simplify_open_polyline_rdp(&pre, eps)
}

fn annotation_wire(ann: &LiveAnnotation, ds: f32) -> AnnotationWire<'_> {
    let rings = if ds >= 2.0 {
        match ann.roi_kind {
            ROI_POLYGON | ROI_WKB_GEOMETRY => {
                let total_pts: usize = ann.rings.iter().map(|r| r.len()).sum();
                if ann.rings.len() >= 4 && total_pts >= 4096 {
                    use rayon::prelude::*;
                    qupath_rust_core::init_rayon_once();
                    std::borrow::Cow::Owned(
                        ann.rings
                            .par_iter()
                            .map(|r| decimate_ring_for_display(r, ds))
                            .collect(),
                    )
                } else {
                    std::borrow::Cow::Owned(
                        ann.rings
                            .iter()
                            .map(|r| decimate_ring_for_display(r, ds))
                            .collect(),
                    )
                }
            }
            ROI_POLYLINE => {
                if ann.rings.iter().any(|r| r.len() > 4) {
                    std::borrow::Cow::Owned(
                        ann.rings
                            .iter()
                            .map(|r| decimate_polyline_for_display(r, ds))
                            .collect(),
                    )
                } else {
                    std::borrow::Cow::Borrowed(ann.rings.as_slice())
                }
            }
            // Never distort discrete points, 2-point lines, 4-corner rectangles, or ellipses
            _ => std::borrow::Cow::Borrowed(ann.rings.as_slice()),
        }
    } else {
        std::borrow::Cow::Borrowed(ann.rings.as_slice())
    };
    AnnotationWire {
        id: &ann.id,
        name: &ann.name,
        class_name: &ann.class_name,
        color: ann.color,
        locked: ann.locked,
        roi_type: ann.roi_type_str(),
        z: ann.z,
        t: ann.t,
        area_px: ann.area_px,
        rings,
        bbox: ann.bbox,
    }
}

fn handle_slide_annotations_get(slide: &OpenedSlide, query: &str) -> ApiResponse {
    #[derive(serde::Serialize)]
    struct AnnotationsResp<'a> {
        annotations: Vec<AnnotationWire<'a>>,
        object_counts: Value,
        class_counts: Vec<Value>,
        rtree_ready: bool,
        dirty: bool,
    }

    let _pin = slide.pin_store();
    let z = query_i32(query, "z", 0);
    let t = query_i32(query, "t", 0);
    let ds = query_f32(query, "ds", 1.0).max(1.0);
    let store_opt = slide.store.read().clone();
    let rtree_ready = store_opt
        .as_ref()
        .map(|s| s.is_rtree_ready())
        .unwrap_or(true);
    let live = slide.live.read();
    let annotations: Vec<AnnotationWire<'_>> = live
        .annotations
        .iter()
        .filter(|a| (z < 0 || a.z == z) && (t < 0 || a.t == t))
        .map(|a| annotation_wire(a, ds))
        .collect();
    let (object_counts, class_counts) = slide.cached_counts(store_opt.as_ref(), &live);
    let body = serde_json::to_vec(&AnnotationsResp {
        annotations,
        object_counts,
        class_counts,
        rtree_ready,
        dirty: live.dirty,
    })
    .unwrap_or_else(|_| b"{}".to_vec());
    ApiResponse {
        status: "200 OK",
        content_type: "application/json; charset=utf-8",
        headers: Vec::new(),
        body,
        shutdown_after_reply: false,
    }
}

fn parse_point_array(pts: &[Value]) -> Result<Ring, String> {
    let mut ring = Vec::with_capacity(pts.len());
    for pt in pts {
        let Some(pair) = pt.as_array() else {
            return Err("Each vertex must be a `[x, y]` array".to_string());
        };
        if pair.len() < 2 {
            return Err("Each vertex must have at least 2 numeric coordinates".to_string());
        }
        let (Some(x), Some(y)) = (pair[0].as_f64(), pair[1].as_f64()) else {
            return Err("Vertex coordinates must be finite numbers".to_string());
        };
        if !x.is_finite() || !y.is_finite() {
            return Err("Vertex coordinates must be finite numbers".to_string());
        }
        ring.push([x as f32, y as f32]);
    }
    Ok(ring)
}

/// Parse raw vertex rings from JSON (`rings`, `polygon`, or `points`), keeping rings of length `>= 1`.
/// Returns `Ok(None)` when none of those geometry fields are present in `val`.
fn parse_raw_rings_from_json(val: &Value) -> Result<Option<Vec<Ring>>, String> {
    if let Some(rings_v) = val.get("rings") {
        if !rings_v.is_null() {
            let Some(rings_arr) = rings_v.as_array() else {
                return Err("`rings` must be an array of vertex arrays".to_string());
            };
            let mut rings = Vec::with_capacity(rings_arr.len());
            for ring_v in rings_arr {
                let Some(pts) = ring_v.as_array() else {
                    return Err("Each entry in `rings` must be an array of `[x, y]` points".to_string());
                };
                let ring = parse_point_array(pts)?;
                if !ring.is_empty() {
                    rings.push(ring);
                }
            }
            return Ok(Some(rings));
        }
    }
    for key in ["polygon", "points"] {
        if let Some(arr_v) = val.get(key) {
            if !arr_v.is_null() {
                let Some(pts) = arr_v.as_array() else {
                    return Err(format!("`{key}` must be an array of `[x, y]` points"));
                };
                let ring = parse_point_array(pts)?;
                return Ok(Some(if ring.is_empty() { Vec::new() } else { vec![ring] }));
            }
        }
    }
    Ok(None)
}

fn parse_hole_flags_from_json(val: &Value) -> Option<Vec<bool>> {
    val.get("hole_flags")
        .and_then(|v| v.as_array())
        .and_then(|arr| arr.iter().map(|b| b.as_bool()).collect())
}

fn parse_polygon_rings_from_json(val: &Value) -> Vec<Ring> {
    parse_raw_rings_from_json(val)
        .ok()
        .flatten()
        .unwrap_or_default()
        .into_iter()
        .filter(|r| r.len() >= 3)
        .collect()
}

/// Validate and normalize raw vertices into exact native `(roi_kind, rings, hole_flags, roi_bounds)`.
fn build_roi_geometry(
    requested_kind: u8,
    raw_rings: Vec<Ring>,
    explicit_holes: Option<Vec<bool>>,
) -> Result<(u8, Vec<Ring>, Vec<bool>, Option<[f32; 4]>), String> {
    match requested_kind {
        ROI_POINTS => {
            let pts: Ring = raw_rings.into_iter().flatten().collect();
            if pts.is_empty() {
                return Err("Points annotation requires at least 1 point".to_string());
            }
            Ok((ROI_POINTS, vec![pts], vec![false], None))
        }
        ROI_LINE => {
            let pts: Ring = raw_rings.into_iter().flatten().collect();
            if pts.len() != 2 {
                return Err(
                    "Line annotation requires exactly 2 points (use roi_type 'polyline' for multi-segment paths)"
                        .to_string(),
                );
            }
            Ok((ROI_LINE, vec![pts], vec![false], None))
        }
        ROI_POLYLINE => {
            let pts: Ring = if raw_rings.len() > 1 && raw_rings.iter().all(|r| r.len() == 1) {
                raw_rings.into_iter().flatten().collect()
            } else {
                raw_rings.into_iter().next().unwrap_or_default()
            };
            if pts.len() < 2 {
                return Err("Polyline annotation requires at least 2 points".to_string());
            }
            Ok((ROI_POLYLINE, vec![pts], vec![false], None))
        }
        ROI_RECTANGLE | ROI_ELLIPSE => {
            let mut min_x = f32::INFINITY;
            let mut min_y = f32::INFINITY;
            let mut max_x = f32::NEG_INFINITY;
            let mut max_y = f32::NEG_INFINITY;
            let mut count = 0usize;
            for ring in &raw_rings {
                for &[x, y] in ring {
                    if x < min_x { min_x = x; }
                    if y < min_y { min_y = y; }
                    if x > max_x { max_x = x; }
                    if y > max_y { max_y = y; }
                    count += 1;
                }
            }
            if count < 2 || !min_x.is_finite() {
                return Err(format!(
                    "{} annotation requires at least 2 vertices defining its bounds",
                    if requested_kind == ROI_RECTANGLE { "Rectangle" } else { "Ellipse" }
                ));
            }
            let w = (max_x - min_x).max(0.0);
            let h = (max_y - min_y).max(0.0);
            let ring = if requested_kind == ROI_RECTANGLE {
                rect_ring_from_bounds(min_x, min_y, max_x, max_y)
            } else {
                ellipse_ring_from_bounds(min_x, min_y, max_x, max_y, ELLIPSE_RING_SEGMENTS)
            };
            Ok((requested_kind, vec![ring], vec![false], Some([min_x, min_y, w, h])))
        }
        _ => {
            let mut rings = Vec::new();
            let mut kept_holes = Vec::new();
            let has_explicit = explicit_holes
                .as_ref()
                .is_some_and(|h| h.len() == raw_rings.len());
            for (i, r) in raw_rings.into_iter().enumerate() {
                if r.len() >= 3 {
                    rings.push(r);
                    if has_explicit {
                        kept_holes.push(explicit_holes.as_ref().unwrap()[i]);
                    }
                }
            }
            if rings.is_empty() {
                return Err(
                    "Polygon annotation requires non-empty `rings` or `polygon` with >= 3 points"
                        .to_string(),
                );
            }
            let hole_flags = if has_explicit {
                kept_holes
            } else if rings.len() == 1 {
                vec![false]
            } else {
                infer_hole_flags(&rings)
            };
            let roi_kind = if rings.len() == 1 && !hole_flags[0] {
                ROI_POLYGON
            } else {
                ROI_WKB_GEOMETRY
            };
            Ok((roi_kind, rings, hole_flags, None))
        }
    }
}

fn handle_slide_annotations_post(slide: &OpenedSlide, body: &[u8]) -> ApiResponse {
    let _pin = slide.pin_store();
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };
    let Some(action) = val.get("action").and_then(|v| v.as_str()) else {
        return ApiResponse::err_json("400 Bad Request", "Missing `action` field");
    };

    // Canonical lock order (`store` -> `live` -> `counts_cache`) matches `save_slide`
    // so concurrent annotation edits during a save can never deadlock or observe a torn
    // `(store, object_class_overrides)` pair.
    let store_guard = slide.store.read();
    let mut live = slide.live.write();
    match action {
        "add" | "inverse" => {
            // Compute before appending so a failed inverse never leaves an
            // intermediate full-slide object or a spurious undo entry.
            let (hi, lo, id) = generate_uuid();
            let mut ann = if action == "inverse" {
                use i_overlay::{
                    core::{fill_rule::FillRule, overlay_rule::OverlayRule},
                    float::single::SingleFloatOverlay,
                };
                let Some(target_id) = val.get("id").and_then(Value::as_str) else {
                    return ApiResponse::err_json("400 Bad Request", "Missing inverse target");
                };
                let Some(target) = live.annotations.iter().find(|a| a.id == target_id) else {
                    return ApiResponse::err_json("404 Not Found", "Inverse target not found");
                };
                if !is_area_roi_kind(target.roi_kind) {
                    return ApiResponse::err_json("400 Bad Request", "Inverse requires an area");
                }
                let meta = slide.meta();
                let full = rect_ring_from_bounds(0., 0., meta.width as f32, meta.height as f32);
                let shapes = vec![full].overlay(&target.rings, OverlayRule::Difference, FillRule::EvenOdd);
                if shapes.is_empty() {
                    return ApiResponse::err_json("400 Bad Request", "Inverse is empty");
                }
                let mut rings = Vec::new();
                let mut holes = Vec::new();
                for shape in shapes {
                    for (i, ring) in shape.into_iter().enumerate() {
                        rings.push(ring);
                        holes.push(i != 0);
                    }
                }
                LiveAnnotation {
                    id, uuid_hi: hi, uuid_lo: lo,
                    name: Some(match &target.name {
                        Some(name) if !name.is_empty() => format!("{name} (inverse)"),
                        _ => "Inverse".to_owned(),
                    }),
                    class_name: target.class_name.clone(),
                    color: target.color,
                    has_custom_color: target.has_custom_color,
                    z: target.z, t: target.t,
                    roi_kind: ROI_WKB_GEOMETRY,
                    rings, hole_flags: holes,
                    ..LiveAnnotation::default()
                }
            } else {
                let requested_kind = match val.get("roi_type") {
                    None | Some(Value::Null) => ROI_POLYGON,
                    Some(Value::String(s)) => match parse_roi_type_str(s) {
                        Some(k) => k,
                        None => {
                            return ApiResponse::err_json(
                                "400 Bad Request",
                                format!("Unsupported `roi_type` '{s}'"),
                            );
                        }
                    },
                    Some(_) => {
                        return ApiResponse::err_json("400 Bad Request", "`roi_type` must be a string");
                    }
                };
                let raw_rings = match parse_raw_rings_from_json(&val) {
                    Ok(Some(r)) => r,
                    Ok(None) => {
                        return ApiResponse::err_json(
                            "400 Bad Request",
                            "Annotation `add` requires non-empty `rings`, `polygon`, or `points`",
                        );
                    }
                    Err(e) => return ApiResponse::err_json("400 Bad Request", e),
                };
                let (roi_kind, rings, hole_flags, roi_bounds) =
                    match build_roi_geometry(requested_kind, raw_rings, parse_hole_flags_from_json(&val)) {
                        Ok(g) => g,
                        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
                    };
                let name = val.get("name").and_then(|v| v.as_str()).map(ToString::to_string);
                let class_name = val
                    .get("class_name")
                    .and_then(|v| v.as_str())
                    .filter(|s| !s.is_empty())
                    .map(ToString::to_string);
                let color = val
                    .get("color")
                    .and_then(|v| v.as_i64())
                    .map(|c| c as i32)
                    .unwrap_or_else(|| {
                        class_name
                            .as_deref()
                            .map(deterministic_class_color)
                            .unwrap_or(0xFFFF_D700u32 as i32)
                    });
                let locked = val.get("locked").and_then(|v| v.as_bool()).unwrap_or(false);
                let z = val.get("z").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                let t = val.get("t").and_then(|v| v.as_i64()).unwrap_or(0) as i32;
                LiveAnnotation {
                    id, uuid_hi: hi, uuid_lo: lo,
                    name, class_name, color, locked, z, t,
                    roi_kind, rings, hole_flags, roi_bounds,
                    ..LiveAnnotation::default()
                }
            };
            ann.recompute_metrics();
            live.append_annotation(ann);
            let (object_counts, class_counts) = slide.cached_counts(store_guard.as_ref(), &live);
            #[derive(serde::Serialize)]
            struct AddResp<'a> {
                ok: bool,
                annotation: AnnotationWire<'a>,
                annotations_count: usize,
                object_counts: Value,
                class_counts: Vec<Value>,
                dirty: bool,
            }
            let body = serde_json::to_vec(&AddResp {
                ok: true,
                annotation: annotation_wire(live.annotations.last().unwrap(), 1.0),
                annotations_count: live.annotations.len(),
                object_counts,
                class_counts,
                dirty: live.dirty,
            })
            .unwrap_or_else(|_| b"{}".to_vec());
            ApiResponse {
                status: "200 OK",
                content_type: "application/json; charset=utf-8",
                headers: Vec::new(),
                body,
                shutdown_after_reply: false,
            }
        }
        "update" => {
            let Some(id) = val.get("id").and_then(|v| v.as_str()) else {
                return ApiResponse::err_json("400 Bad Request", "Missing `id` for update");
            };
            let Some(pos) = live.annotations.iter().position(|a| a.id == id) else {
                return ApiResponse::err_json("404 Not Found", format!("Annotation '{id}' not found"));
            };
            let new_roi_type = match val.get("roi_type") {
                None | Some(Value::Null) => None,
                Some(Value::String(s)) => match parse_roi_type_str(s) {
                    Some(k) => Some(k),
                    None => {
                        return ApiResponse::err_json(
                            "400 Bad Request",
                            format!("Unsupported `roi_type` '{s}'"),
                        );
                    }
                },
                Some(_) => {
                    return ApiResponse::err_json("400 Bad Request", "`roi_type` must be a string");
                }
            };
            let raw_rings_opt = match parse_raw_rings_from_json(&val) {
                Ok(r) => r,
                Err(e) => return ApiResponse::err_json("400 Bad Request", e),
            };
            let explicit_holes = parse_hole_flags_from_json(&val);
            let updated_geom = if let Some(raw_rings) = raw_rings_opt {
                let target_kind = new_roi_type.unwrap_or(live.annotations[pos].roi_kind);
                match build_roi_geometry(target_kind, raw_rings, explicit_holes) {
                    Ok(g) => Some(g),
                    Err(e) => return ApiResponse::err_json("400 Bad Request", e),
                }
            } else if let Some(target_kind) = new_roi_type.filter(|&kind| {
                // Older clients echo the display type with metadata-only edits.
                // WKB areas are exposed as polygons, often at lower precision.
                let current = live.annotations[pos].roi_kind;
                explicit_holes.is_some()
                    || (kind != current && !(kind == ROI_POLYGON && current == ROI_WKB_GEOMETRY))
            }) {
                let cur_rings = live.annotations[pos].rings.clone();
                let cur_holes = explicit_holes.or_else(|| Some(live.annotations[pos].hole_flags.clone()));
                match build_roi_geometry(target_kind, cur_rings, cur_holes) {
                    Ok(g) => Some(g),
                    Err(e) => return ApiResponse::err_json("400 Bad Request", e),
                }
            } else {
                None
            };
            let previous = live.annotations[pos].clone();
            {
                let ann = &mut live.annotations[pos];
                if let Some(v) = val.get("name") {
                    ann.name = v.as_str().map(ToString::to_string);
                }
                if let Some(v) = val.get("class_name") {
                    ann.class_name = v
                        .as_str()
                        .filter(|s| !s.is_empty())
                        .map(ToString::to_string);
                }
                if let Some(c) = val.get("color").and_then(|v| v.as_i64()) {
                    ann.color = c as i32;
                    ann.has_custom_color = true;
                }
                if let Some(l) = val.get("locked").and_then(|v| v.as_bool()) {
                    ann.locked = l;
                }
                if let Some(z) = val.get("z").and_then(|v| v.as_i64()) {
                    ann.z = z as i32;
                }
                if let Some(t) = val.get("t").and_then(|v| v.as_i64()) {
                    ann.t = t as i32;
                }
                if let Some((roi_kind, rings, hole_flags, roi_bounds)) = updated_geom {
                    ann.roi_kind = roi_kind;
                    ann.rings = rings;
                    ann.hole_flags = hole_flags;
                    ann.roi_bounds = roi_bounds;
                    ann.raw_wkb = None;
                    ann.recompute_metrics();
                }
            }
            live.history.record(Edit::Restore(vec![(pos, previous)]));
            live.changed_annotations();
            let (object_counts, class_counts) = slide.cached_counts(store_guard.as_ref(), &live);
            #[derive(serde::Serialize)]
            struct UpdResp<'a> {
                ok: bool,
                annotation: AnnotationWire<'a>,
                object_counts: Value,
                class_counts: Vec<Value>,
                dirty: bool,
            }
            let body = serde_json::to_vec(&UpdResp {
                ok: true,
                annotation: annotation_wire(&live.annotations[pos], 1.0),
                object_counts,
                class_counts,
                dirty: live.dirty,
            })
            .unwrap_or_else(|_| b"{}".to_vec());
            ApiResponse {
                status: "200 OK",
                content_type: "application/json; charset=utf-8",
                headers: Vec::new(),
                body,
                shutdown_after_reply: false,
            }
        }
        "delete" => {
            let Some(id) = val.get("id").and_then(|v| v.as_str()) else {
                return ApiResponse::err_json("400 Bad Request", "Missing `id` for delete");
            };
            let Some(pos) = live.annotations.iter().position(|a| a.id == id) else {
                return ApiResponse::err_json("404 Not Found", format!("Annotation '{id}' not found"));
            };
            let removed = live.annotations.remove(pos);
            live.history.record(Edit::Insert(pos, removed));
            live.changed_annotations();
            let (object_counts, class_counts) = slide.cached_counts(store_guard.as_ref(), &live);
            ApiResponse::ok_json(&json!({
                "ok": true,
                "deleted_id": id,
                "annotations_count": live.annotations.len(),
                "object_counts": object_counts,
                "class_counts": class_counts,
                "dirty": live.dirty,
            }))
        }
        "subtract_artefact" => {
            let target_id = val.get("target_id").and_then(|v| v.as_str());
            let mut art_rings = if let Some(ar) = val.get("artefact_rings") {
                parse_polygon_rings_from_json(&json!({ "rings": ar }))
            } else {
                parse_polygon_rings_from_json(&val)
            };
            if art_rings.is_empty() {
                if let Some(art_id) = val.get("artefact_id").and_then(|v| v.as_str()) {
                    if let Some(src) = live
                        .annotations
                        .iter()
                        .find(|a| a.id == art_id && is_area_roi_kind(a.roi_kind))
                    {
                        art_rings = src.rings.clone();
                    }
                }
            }
            if art_rings.is_empty() {
                return ApiResponse::err_json(
                    "400 Bad Request",
                    "subtract_artefact requires `artefact_rings`, `rings`, `polygon`, or `artefact_id`",
                );
            }
            let plane = (val["z"].as_i64().unwrap_or(0) as i32, val["t"].as_i64().unwrap_or(0) as i32);
            let mut previous = Vec::new();
            let updated_ids = subtract_artefact_from_annotations(
                &mut live.annotations, target_id, &art_rings, plane, &mut previous,
            );
            if !updated_ids.is_empty() {
                live.history.record(Edit::Restore(previous));
                live.changed_annotations();
            }
            let (object_counts, class_counts) = slide.cached_counts(store_guard.as_ref(), &live);
            #[derive(serde::Serialize)]
            struct SubResp<'a> {
                ok: bool,
                updated_ids: Vec<String>,
                annotations: Vec<AnnotationWire<'a>>,
                object_counts: Value,
                class_counts: Vec<Value>,
                dirty: bool,
            }
            let body = serde_json::to_vec(&SubResp {
                ok: true,
                updated_ids,
                annotations: live
                    .annotations
                    .iter()
                    .filter(|a| (a.z, a.t) == plane)
                    .map(|a| annotation_wire(a, 1.0))
                    .collect(),
                object_counts,
                class_counts,
                dirty: live.dirty,
            })
            .unwrap_or_else(|_| b"{}".to_vec());
            ApiResponse {
                status: "200 OK",
                content_type: "application/json; charset=utf-8",
                headers: Vec::new(),
                body,
                shutdown_after_reply: false,
            }
        }
        other => ApiResponse::err_json(
            "400 Bad Request",
            format!("Unsupported annotation action '{other}'"),
        ),
    }
}

fn handle_slide_hit_test(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let _pin = slide.pin_store();
    let x = query_f32(query, "x", f32::NAN);
    let y = query_f32(query, "y", f32::NAN);
    if !x.is_finite() || !y.is_finite() {
        return ApiResponse::err_json("400 Bad Request", "Valid `x` and `y` coordinates required");
    }
    let z = query_i32(query, "z", 0);
    let t = query_i32(query, "t", 0);
    let tol = query_param(query, "tol")
        .and_then(|s| s.parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .or_else(|| {
            query_param(query, "ds")
                .and_then(|s| s.parse::<f64>().ok())
                .filter(|v| v.is_finite() && *v > 0.0)
                .map(|ds| (6.0 * ds).max(1.0))
        })
        .unwrap_or(6.0);

    let store_opt = slide.store.read().clone();
    let meta = slide.store_meta.read();
    let live = slide.live.read();

    // 1. Check cells / detections via 16-shard R*-tree first (prefer smallest containing object)
    if let Some(ref store) = store_opt {
        let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);
        let (hits, _) = store.query_rect(x, y, x, y, z, t, det_mask, 64);
        let objs = store.objects();
        let mut best: Option<(u32, f32)> = None;
        for idx in hits {
            let o = &objs[idx as usize];
            if x < o.min_x || x > o.max_x || y < o.min_y || y > o.max_y {
                continue;
            }
            let (rings, _) = extract_object_rings(store, o);
            let inside = if rings.is_empty() && !matches!(o.roi_kind, ROI_RECTANGLE | ROI_ELLIPSE) {
                true
            } else {
                hit_test_roi(
                    o.roi_kind,
                    x,
                    y,
                    [o.min_x, o.min_y, o.max_x, o.max_y],
                    &rings,
                    0.0,
                )
                .is_some()
            };
            if inside {
                let area = o.area.max((o.max_x - o.min_x) * (o.max_y - o.min_y));
                if best.is_none_or(|(_, ba)| area < ba) {
                    best = Some((idx, area));
                }
            }
        }
        if let Some((idx, _)) = best {
            let i = idx as usize;
            let o = &objs[i];
            let cidx = live
                .object_class_overrides
                .get(i)
                .copied()
                .unwrap_or(o.class_idx);
            let (class_name, color) = if cidx >= 0 {
                match live.classes.get(cidx as usize) {
                    Some(c) => (Some(c.name.clone()), c.color),
                    None => (None, o.color),
                }
            } else {
                (None, if (o.obj_flags & 2) != 0 { o.color } else { 0xFFFF_3333u32 as i32 })
            };
            let name = if o.name_idx >= 0 {
                meta.names.get(o.name_idx as usize).cloned()
            } else {
                None
            };
            let measurements: Vec<Value> = extract_object_measurements(store, &meta, o)
                .into_iter()
                .map(|(m_name, m_val)| {
                    json!({
                        "name": m_name,
                        "value": if m_val.is_finite() { json!(m_val) } else { Value::Null },
                    })
                })
                .collect();
            return ApiResponse::ok_json(&json!({
                "hit": {
                    "idx": idx,
                    "kind": kind_to_str(o.kind),
                    "name": name,
                    "class_name": class_name,
                    "color": color,
                    "centroid": [o.centroid_x, o.centroid_y],
                    "bbox": [o.min_x, o.min_y, o.max_x, o.max_y],
                    "measurements": measurements,
                }
            }));
        }
    }

    // 2. Fallback: check live annotations (exact ROI-kind-aware hit test; closest point/line/polyline
    //    beats enclosing area ROIs, and smallest enclosing area ROI wins among area ROIs)
    let mut best_ann: Option<(usize, u8, f64, f64, &LiveAnnotation)> = None;
    for (ai, ann) in live.annotations.iter().enumerate() {
        if (z >= 0 && ann.z != z) || (t >= 0 && ann.t != t) {
            continue;
        }
        let Some(dist) = hit_test_roi(ann.roi_kind, x, y, ann.bbox, &ann.rings, tol) else {
            continue;
        };
        let tier = if !is_area_roi_kind(ann.roi_kind) || ann.area_px <= 0.0 {
            0u8
        } else {
            1u8
        };
        let primary = if tier == 0 { dist } else { ann.area_px };
        let secondary = if tier == 0 { ann.perimeter_px } else { dist };
        let better = match best_ann {
            None => true,
            Some((_, bt, bp, bs, _)) => {
                tier < bt
                    || (tier == bt && (primary < bp || (primary == bp && secondary < bs)))
            }
        };
        if better {
            best_ann = Some((ai, tier, primary, secondary, ann));
        }
    }
    if let Some((ai, _, _, _, ann)) = best_ann {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut measurements: Vec<Value> = Vec::with_capacity(ann.measurements.len() + 4);
        for (m_name, m_val) in &ann.measurements {
            seen.insert(m_name.as_str());
            measurements.push(json!({
                "name": m_name,
                "value": if m_val.is_finite() { json!(m_val) } else { Value::Null },
            }));
        }
        if is_area_roi_kind(ann.roi_kind) && !seen.contains("Area px") {
            measurements.push(json!({ "name": "Area px", "value": ann.area_px }));
        }
        let s_meta = slide.meta();
        for (m_name, m_val) in compute_roi_derived_measurements(
            ann.roi_kind,
            &ann.rings,
            ann.roi_bounds,
            ann.area_px,
            ann.perimeter_px,
            s_meta.pixel_width_microns,
            s_meta.pixel_height_microns,
        ) {
            if !seen.contains(m_name) {
                measurements.push(json!({
                    "name": m_name,
                    "value": if m_val.is_finite() { json!(m_val) } else { Value::Null },
                }));
            }
        }
        return ApiResponse::ok_json(&json!({
            "hit": {
                "idx": ai,
                "id": ann.id,
                "kind": "annotation",
                "roi_type": ann.roi_type_str(),
                "z": ann.z,
                "t": ann.t,
                "name": ann.name,
                "class_name": ann.class_name,
                "color": ann.color,
                "centroid": ann.centroid,
                "bbox": ann.bbox,
                "measurements": measurements,
            }
        }));
    }

    ApiResponse::ok_json(&json!({ "hit": null }))
}

fn handle_slide_measurements(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let _pin = slide.pin_store();
    let kind = query_param(query, "kind").unwrap_or_else(|| "cells".to_string());
    let offset = query_usize(query, "offset", 0);
    let limit = query_usize(query, "limit", 100).clamp(1, 10_000);
    let class_filter = query_param(query, "class_filter")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let store_opt = slide.store.read().clone();
    let meta = slide.store_meta.read();
    let live = slide.live.read();

    if kind == "annotations" {
        let s_meta = slide.meta();
        let mut meas_cols: BTreeSet<String> = BTreeSet::new();
        for ann in &live.annotations {
            for (k, _) in compute_roi_derived_measurements(
                ann.roi_kind,
                &ann.rings,
                ann.roi_bounds,
                ann.area_px,
                ann.perimeter_px,
                s_meta.pixel_width_microns,
                s_meta.pixel_height_microns,
            ) {
                meas_cols.insert(k.to_string());
            }
            for (k, _) in &ann.measurements {
                meas_cols.insert(k.clone());
            }
        }
        let mut columns = vec![
            "Object ID".to_string(),
            "Kind".to_string(),
            "ROI".to_string(),
            "Name".to_string(),
            "Class".to_string(),
            "Centroid X px".to_string(),
            "Centroid Y px".to_string(),
            "Area px".to_string(),
        ];
        columns.extend(meas_cols.iter().cloned());

        let filtered: Vec<&LiveAnnotation> = live
            .annotations
            .iter()
            .filter(|a| match class_filter.as_deref() {
                None => true,
                Some("Unclassified") => a.class_name.is_none(),
                Some(cf) => a.class_name.as_deref() == Some(cf),
            })
            .collect();
        let total = filtered.len();
        let rows: Vec<Value> = filtered
            .into_iter()
            .enumerate()
            .skip(offset)
            .take(limit)
            .map(|(i, a)| {
                let mut vals = serde_json::Map::new();
                vals.insert("ROI".to_string(), json!(a.roi_type_str()));
                for (k, v) in compute_roi_derived_measurements(
                    a.roi_kind,
                    &a.rings,
                    a.roi_bounds,
                    a.area_px,
                    a.perimeter_px,
                    s_meta.pixel_width_microns,
                    s_meta.pixel_height_microns,
                ) {
                    vals.insert(k.to_string(), if v.is_finite() { json!(v) } else { Value::Null });
                }
                for (k, v) in &a.measurements {
                    vals.insert(k.clone(), if v.is_finite() { json!(v) } else { Value::Null });
                }
                json!({
                    "idx": i,
                    "id": a.id,
                    "kind": "annotation",
                    "roi_type": a.roi_type_str(),
                    "z": a.z,
                    "t": a.t,
                    "name": a.name,
                    "class_name": a.class_name,
                    "centroid_x": a.centroid[0],
                    "centroid_y": a.centroid[1],
                    "area_px": a.area_px,
                    "perimeter_px": a.perimeter_px,
                    "values": vals,
                })
            })
            .collect();
        return ApiResponse::ok_json(&json!({
            "total": total,
            "columns": columns,
            "rows": rows,
        }));
    }

    // Cells / Detections table
    let Some(store) = store_opt else {
        return ApiResponse::ok_json(&json!({
            "total": 0,
            "columns": ["Object ID", "Kind", "Name", "Class", "Centroid X px", "Centroid Y px", "Area px"],
            "rows": [],
        }));
    };

    let mut meas_cols: Vec<String> = Vec::new();
    let mut seen_cols: HashSet<&str> = HashSet::new();
    for sc in &meta.measSchemas {
        for col in sc {
            if seen_cols.insert(col.as_str()) {
                meas_cols.push(col.clone());
            }
        }
    }
    let mut columns = vec![
        "Object ID".to_string(),
        "Kind".to_string(),
        "Name".to_string(),
        "Class".to_string(),
        "Centroid X px".to_string(),
        "Centroid Y px".to_string(),
        "Area px".to_string(),
    ];
    columns.extend(meas_cols);

    // Parallel count + page selection over up to 417k cells, plus zero-allocation direct JSON
    // serialization (eliminating 22,000 BTreeMap/String/Value allocations per page -> 10-15x faster!).
    #[derive(Clone, Copy)]
    enum ClassFilterKind {
        All,
        Unclassified,
        Index(i32),
        NoMatch,
    }
    let cf_kind = match class_filter.as_deref() {
        None => ClassFilterKind::All,
        Some("Unclassified") => ClassFilterKind::Unclassified,
        Some(cf) => match live.classes.iter().position(|c| c.name == cf) {
            Some(ci) => ClassFilterKind::Index(ci as i32),
            None => ClassFilterKind::NoMatch,
        },
    };

    let objs = store.objects();
    let overrides = live.object_class_overrides.as_slice();
    let has_ov = overrides.len() == objs.len();
    let n_classes = live.classes.len();
    let end_offset = offset.saturating_add(limit);
    let mut total = 0usize;
    let mut page_indices: Vec<usize> = Vec::with_capacity(limit);

    let matches_obj = |i: usize, o: &qupath_rust_core::qpdata::CompactObject| -> bool {
        if !matches!(o.kind, KIND_CELL | KIND_DETECTION | KIND_TILE) {
            return false;
        }
        match cf_kind {
            ClassFilterKind::All => true,
            ClassFilterKind::Unclassified => {
                let cidx = if has_ov { overrides[i] } else { o.class_idx };
                cidx < 0 || (cidx as usize) >= n_classes
            }
            ClassFilterKind::Index(target) => {
                let cidx = if has_ov { overrides[i] } else { o.class_idx };
                cidx == target
            }
            ClassFilterKind::NoMatch => false,
        }
    };

    if !matches!(cf_kind, ClassFilterKind::NoMatch) {
        if objs.len() >= 65_536 {
            use rayon::prelude::*;
            qupath_rust_core::init_rayon_once();
            const CHUNK: usize = 16_384;
            let chunk_counts: Vec<usize> = objs
                .par_chunks(CHUNK)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * CHUNK;
                    let mut cnt = 0usize;
                    for (j, o) in chunk.iter().enumerate() {
                        if matches_obj(base + j, o) {
                            cnt += 1;
                        }
                    }
                    cnt
                })
                .collect();
            let mut running = 0usize;
            for (ci, &cnt) in chunk_counts.iter().enumerate() {
                let chunk_end_cnt = running + cnt;
                if chunk_end_cnt > offset && running < end_offset && page_indices.len() < limit {
                    let base = ci * CHUNK;
                    let end = (base + CHUNK).min(objs.len());
                    let mut cur = running;
                    for i in base..end {
                        if matches_obj(i, &objs[i]) {
                            if cur >= offset && cur < end_offset {
                                page_indices.push(i);
                                if page_indices.len() >= limit {
                                    break;
                                }
                            }
                            cur += 1;
                        }
                    }
                }
                running = chunk_end_cnt;
            }
            total = running;
        } else {
            for (i, o) in objs.iter().enumerate() {
                if matches_obj(i, o) {
                    if total >= offset && total < end_offset {
                        page_indices.push(i);
                    }
                    total += 1;
                }
            }
        }
    }

    // Precompute deduplicated last-occurrence column indices per schema only if a schema contains
    // duplicate names (matches `BTreeMap::insert` semantics with zero overhead for unique schemas).
    let schema_dedup: Vec<Option<Vec<usize>>> = meta
        .measSchemas
        .iter()
        .map(|sc| {
            let mut last_idx: HashMap<&str, usize> = HashMap::with_capacity(sc.len());
            let mut has_dup = false;
            for (j, name) in sc.iter().enumerate() {
                if last_idx.insert(name.as_str(), j).is_some() {
                    has_dup = true;
                }
            }
            if !has_dup {
                None
            } else {
                let mut keep: Vec<usize> = last_idx.into_values().collect();
                keep.sort_unstable();
                Some(keep)
            }
        })
        .collect();

    struct MeasValuesWire<'a> {
        schema: &'a [String],
        slice: &'a [f32],
        dedup: Option<&'a [usize]>,
    }
    impl<'a> serde::Serialize for MeasValuesWire<'a> {
        fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
            use serde::ser::SerializeMap;
            let len = self.slice.len().min(self.schema.len());
            if let Some(keep) = self.dedup {
                let count = keep.iter().take_while(|&&j| j < len).count();
                let mut map = serializer.serialize_map(Some(count))?;
                for &j in &keep[..count] {
                    let v = self.slice[j];
                    if v.is_finite() {
                        map.serialize_entry(&self.schema[j], &(v as f64))?;
                    } else {
                        map.serialize_entry(&self.schema[j], &None::<f64>)?;
                    }
                }
                map.end()
            } else {
                let mut map = serializer.serialize_map(Some(len))?;
                for j in 0..len {
                    let v = self.slice[j];
                    if v.is_finite() {
                        map.serialize_entry(&self.schema[j], &(v as f64))?;
                    } else {
                        map.serialize_entry(&self.schema[j], &None::<f64>)?;
                    }
                }
                map.end()
            }
        }
    }

    #[derive(serde::Serialize)]
    struct MeasRowWire<'a> {
        idx: usize,
        id: String,
        kind: &'static str,
        name: Option<&'a str>,
        class_name: Option<&'a str>,
        centroid_x: f64,
        centroid_y: f64,
        area_px: f64,
        values: MeasValuesWire<'a>,
    }

    #[derive(serde::Serialize)]
    struct MeasRespWire<'a> {
        total: usize,
        columns: &'a [String],
        rows: Vec<MeasRowWire<'a>>,
    }

    let meas_buf = store.meas_seg();
    let empty_schema: &[String] = &[];
    let empty_slice: &[f32] = &[];
    let mut rows = Vec::with_capacity(page_indices.len());
    for i in page_indices {
        let o = &objs[i];
        let cidx = if has_ov { overrides[i] } else { o.class_idx };
        let class_name = if cidx >= 0 {
            live.classes.get(cidx as usize).map(|c| c.name.as_str())
        } else {
            None
        };
        let name = if o.name_idx >= 0 {
            meta.names.get(o.name_idx as usize).map(|s| s.as_str())
        } else {
            None
        };
        let (schema, slice, dedup) = if o.meas_schema_idx >= 0 {
            let sid = o.meas_schema_idx as usize;
            if let Some(sc) = meta.measSchemas.get(sid) {
                let off = o.meas_off as usize;
                let len = (o.meas_len as usize).min(sc.len());
                if let Some(sl) = meas_buf.get_range(off, len) {
                    (
                        sc.as_slice(),
                        sl,
                        schema_dedup.get(sid).and_then(|d| d.as_deref()),
                    )
                } else {
                    (empty_schema, empty_slice, None)
                }
            } else {
                (empty_schema, empty_slice, None)
            }
        } else {
            (empty_schema, empty_slice, None)
        };
        rows.push(MeasRowWire {
            idx: i,
            id: format_uuid(o.uuid_hi, o.uuid_lo),
            kind: kind_to_str(o.kind),
            name,
            class_name,
            centroid_x: o.centroid_x as f64,
            centroid_y: o.centroid_y as f64,
            area_px: o.area as f64,
            values: MeasValuesWire { schema, slice, dedup },
        });
    }

    let body = serde_json::to_vec(&MeasRespWire {
        total,
        columns: &columns,
        rows,
    })
    .unwrap_or_else(|_| b"{}".to_vec());
    ApiResponse {
        status: "200 OK",
        content_type: "application/json; charset=utf-8",
        headers: Vec::new(),
        body,
        shutdown_after_reply: false,
    }
}

fn csv_escape(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

fn handle_slide_export_csv(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let _pin = slide.pin_store();
    let kind = query_param(query, "kind").unwrap_or_else(|| "cells".to_string());
    let store_opt = slide.store.read().clone();
    let meta = slide.store_meta.read();
    let live = slide.live.read();

    let mut out = String::new();
    if kind == "annotations" {
        let s_meta = slide.meta();
        let mut meas_cols: BTreeSet<String> = BTreeSet::new();
        for ann in &live.annotations {
            for (k, _) in compute_roi_derived_measurements(
                ann.roi_kind,
                &ann.rings,
                ann.roi_bounds,
                ann.area_px,
                ann.perimeter_px,
                s_meta.pixel_width_microns,
                s_meta.pixel_height_microns,
            ) {
                meas_cols.insert(k.to_string());
            }
            for (k, _) in &ann.measurements {
                meas_cols.insert(k.clone());
            }
        }
        let meas_vec: Vec<String> = meas_cols.into_iter().collect();
        out.push_str("Object ID,Kind,ROI,Name,Class,Centroid X px,Centroid Y px,Area px");
        for col in &meas_vec {
            out.push(',');
            out.push_str(&csv_escape(col));
        }
        out.push('\n');
        for ann in &live.annotations {
            let mut map: HashMap<&str, f64> = compute_roi_derived_measurements(
                ann.roi_kind,
                &ann.rings,
                ann.roi_bounds,
                ann.area_px,
                ann.perimeter_px,
                s_meta.pixel_width_microns,
                s_meta.pixel_height_microns,
            )
            .into_iter()
            .collect();
            for (k, v) in &ann.measurements {
                map.insert(k.as_str(), *v as f64);
            }
            out.push_str(&csv_escape(&ann.id));
            out.push_str(",annotation,");
            out.push_str(ann.roi_type_str());
            out.push(',');
            out.push_str(&csv_escape(ann.name.as_deref().unwrap_or("")));
            out.push(',');
            out.push_str(&csv_escape(ann.class_name.as_deref().unwrap_or("")));
            out.push_str(&format!(
                ",{},{},{}",
                ann.centroid[0], ann.centroid[1], ann.area_px
            ));
            for col in &meas_vec {
                out.push(',');
                if let Some(&v) = map.get(col.as_str()) {
                    if v.is_finite() {
                        out.push_str(&format!("{v}"));
                    }
                }
            }
            out.push('\n');
        }
    } else {
        let mut meas_cols: Vec<String> = Vec::new();
        let mut seen: HashSet<String> = HashSet::new();
        for sc in &meta.measSchemas {
            for col in sc {
                if seen.insert(col.clone()) {
                    meas_cols.push(col.clone());
                }
            }
        }
        out.push_str("Object ID,Kind,Name,Class,Centroid X px,Centroid Y px,Area px");
        for col in &meas_cols {
            out.push(',');
            out.push_str(&csv_escape(col));
        }
        out.push('\n');

        if let Some(ref store) = store_opt {
            let objs = store.objects();
            let meas_buf = store.meas_seg();
            // Pre-build schema -> output-column index table for fast CSV generation
            let schema_col_maps: Vec<Vec<Option<usize>>> = meta
                .measSchemas
                .iter()
                .map(|sc| {
                    meas_cols
                        .iter()
                        .map(|col| sc.iter().position(|s| s == col))
                        .collect()
                })
                .collect();

            for (i, o) in objs.iter().enumerate() {
                if !matches!(o.kind, KIND_CELL | KIND_DETECTION | KIND_TILE) {
                    continue;
                }
                let cidx = live
                    .object_class_overrides
                    .get(i)
                    .copied()
                    .unwrap_or(o.class_idx);
                let cname = if cidx >= 0 {
                    live.classes
                        .get(cidx as usize)
                        .map(|c| c.name.as_str())
                        .unwrap_or("")
                } else {
                    ""
                };
                let name = if o.name_idx >= 0 {
                    meta.names
                        .get(o.name_idx as usize)
                        .map(|s| s.as_str())
                        .unwrap_or("")
                } else {
                    ""
                };
                out.push_str(&format_uuid(o.uuid_hi, o.uuid_lo));
                out.push(',');
                out.push_str(kind_to_str(o.kind));
                out.push(',');
                out.push_str(&csv_escape(name));
                out.push(',');
                out.push_str(&csv_escape(cname));
                out.push_str(&format!(
                    ",{},{},{}",
                    o.centroid_x, o.centroid_y, o.area
                ));

                if o.meas_schema_idx >= 0 && (o.meas_schema_idx as usize) < schema_col_maps.len() {
                    let cmap = &schema_col_maps[o.meas_schema_idx as usize];
                    let m_row = meas_buf
                        .get_range(o.meas_off as usize, o.meas_len as usize)
                        .unwrap_or(&[]);
                    for &src_col in cmap {
                        out.push(',');
                        if let Some(sc_idx) = src_col {
                            if let Some(&v) = m_row.get(sc_idx) {
                                if v.is_finite() {
                                    out.push_str(&format!("{v}"));
                                }
                            }
                        }
                    }
                } else {
                    for _ in 0..meas_cols.len() {
                        out.push(',');
                    }
                }
                out.push('\n');
            }
        }
    }

    let safe_name: String = slide
        .entry
        .name
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' })
        .collect();
    let filename = format!("{safe_name}_{kind}.csv");

    ApiResponse {
        status: "200 OK",
        content_type: "text/csv; charset=utf-8",
        headers: vec![(
            "Content-Disposition".into(),
            format!("attachment; filename=\"{filename}\""),
        )],
        body: out.into_bytes(),
        shutdown_after_reply: false,
    }
}

fn handle_slide_classify(state: &AppState, slide: &OpenedSlide, body: &[u8]) -> ApiResponse {
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };
    let Some(name) = val
        .get("classifier_name")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ApiResponse::err_json("400 Bad Request", "Missing `classifier_name`");
    };

    // Resolve classifier file from project's `classifiers/object_classifiers/` (or direct path)
    let classifier_path = {
        let direct = PathBuf::from(name);
        if direct.is_file() {
            direct
        } else if let Some(proj) = state.slides.current_project() {
            if let Some(found) = proj.classifiers.iter().find(|c| {
                c.name == name
                    || format!("{}.json", c.name) == name
                    || Path::new(&c.path)
                        .file_name()
                        .and_then(|f| f.to_str())
                        == Some(name)
            }) {
                PathBuf::from(&found.path)
            } else {
                let dir = Path::new(&proj.dir)
                    .join("classifiers")
                    .join("object_classifiers");
                let cand = if name.ends_with(".json") {
                    dir.join(name)
                } else {
                    dir.join(format!("{name}.json"))
                };
                cand
            }
        } else {
            direct
        }
    };

    if !classifier_path.is_file() {
        return ApiResponse::err_json(
            "404 Not Found",
            format!("Classifier '{}' not found at {}", name, classifier_path.display()),
        );
    }

    let parsed = match load_classifier_file_cached(&classifier_path) {
        Ok(p) => p,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };

    match state.slides.classify_slide(slide, &parsed) {
        Ok((classified_count, elapsed_ms, class_counts, missing_features)) => {
            ApiResponse::ok_json(&json!({
                "classified_count": classified_count,
                "elapsed_ms": elapsed_ms,
                "class_counts": class_counts,
                "missing_features": missing_features,
            }))
        }
        Err(e) => ApiResponse::err_json("400 Bad Request", e),
    }
}

fn analysis_plane(slide: &OpenedSlide, val: &Value) -> Result<(u32, u32), ApiResponse> {
    let coordinate = |name: &str, count: u32| match val.get(name) {
        None => Ok(0),
        Some(number) => number.as_u64().filter(|&v| v < count as u64).map(|v| v as u32)
            .ok_or_else(|| ApiResponse::err_json("400 Bad Request", format!("Invalid {name} plane"))),
    };
    let meta = slide.meta();
    Ok((coordinate("z", meta.size_z)?, coordinate("t", meta.size_t)?))
}

fn handle_slide_threshold_tissue(
    state: &AppState,
    slide: &OpenedSlide,
    body: &[u8],
) -> ApiResponse {
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };
    let channel = val.get("channel").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
    let Some(threshold) = val.get("threshold").and_then(|v| v.as_f64()) else {
        return ApiResponse::err_json("400 Bad Request", "Missing numeric `threshold`");
    };
    let min_area_px = val
        .get("min_area_px")
        .and_then(|v| v.as_f64())
        .unwrap_or(0.0);
    let class_name = val
        .get("class_name")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(ToString::to_string);
    // Optional display downsample (defaults to 1.0 = full precision); full-resolution polygon is
    // always stored in `live.annotations` while the HTTP response can return decimated rings for
    // instant overview display.
    let ds = val
        .get("ds")
        .and_then(|v| v.as_f64())
        .filter(|d| d.is_finite() && *d >= 1.0)
        .unwrap_or(1.0);

    let plane = match analysis_plane(slide, &val) {
        Ok(p) => p,
        Err(e) => return e,
    };
    match state
        .slides
        .threshold_tissue(slide, channel, threshold, min_area_px, class_name, plane)
    {
        Ok((pushed_id, empty_ann, polygons_count, total_area_px)) => {
            let store_opt = slide.store.read().clone();
            let live = slide.live.read();
            let (object_counts, class_counts) = slide.cached_counts(store_opt.as_ref(), &live);
            let ann_ref = pushed_id
                .as_deref()
                .and_then(|id| live.annotations.iter().rev().find(|a| a.id == id))
                .or(empty_ann.as_ref());
            #[derive(serde::Serialize)]
            struct TissueResp<'a> {
                ok: bool,
                annotation: Option<AnnotationWire<'a>>,
                polygons_count: usize,
                total_area_px: f64,
                object_counts: Value,
                class_counts: Vec<Value>,
                dirty: bool,
            }
            let body = serde_json::to_vec(&TissueResp {
                ok: true,
                annotation: ann_ref.map(|a| annotation_wire(a, ds as f32)),
                polygons_count,
                total_area_px,
                object_counts,
                class_counts,
                dirty: live.dirty,
            })
            .unwrap_or_else(|_| b"{}".to_vec());
            ApiResponse {
                status: "200 OK",
                content_type: "application/json; charset=utf-8",
                headers: Vec::new(),
                body,
                shutdown_after_reply: false,
            }
        }
        Err(e) => ApiResponse::err_json("400 Bad Request", e),
    }
}

fn handle_slide_detect_cells(state: &AppState, slide: &OpenedSlide, body: &[u8]) -> ApiResponse {
    use crate::cell_detect_runner::CellDetectRequest;
    use qupath_rust_core::cell_detect::MeasurementSchemaMode;

    let val: Value = if body.is_empty() {
        json!({})
    } else {
        match serde_json::from_slice(body) {
            Ok(v) => v,
            Err(_) => return ApiResponse::err_json("400 Bad Request", "Invalid JSON body"),
        }
    };
    let mut req = CellDetectRequest::default();
    (req.z, req.t) = match analysis_plane(slide, &val) {
        Ok(p) => p,
        Err(e) => return e,
    };
    if let Some(c) = val.get("channel").and_then(|v| v.as_u64()) {
        req.channel = c as usize;
    }
    if let Some(v) = val.get("requested_pixel_size_um").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.requested_pixel_size_um = v; }
    }
    if let Some(v) = val.get("background_radius_um").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.background_radius_um = v; }
    }
    if let Some(v) = val.get("background_by_reconstruction").and_then(|v| v.as_bool()) {
        req.background_by_reconstruction = v;
    }
    if let Some(v) = val.get("median_radius_um").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.median_radius_um = v; }
    }
    if let Some(v) = val.get("sigma_um").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.sigma_um = v; }
    }
    if let Some(v) = val.get("min_area_um2").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.min_area_um2 = v; }
    }
    if let Some(v) = val.get("max_area_um2").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.max_area_um2 = v; }
    }
    if let Some(v) = val.get("threshold").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.threshold = v; }
    }
    if let Some(v) = val.get("watershed_post_process").and_then(|v| v.as_bool()) {
        req.watershed_post_process = v;
    }
    if let Some(v) = val.get("cell_expansion_um").and_then(|v| v.as_f64()) {
        if v.is_finite() { req.cell_expansion_um = v; }
    }
    if let Some(v) = val.get("include_nuclei").and_then(|v| v.as_bool()) {
        req.include_nuclei = v;
    }
    if let Some(v) = val.get("smooth_boundaries").and_then(|v| v.as_bool()) {
        req.smooth_boundaries = v;
    }
    if let Some(v) = val.get("make_measurements").and_then(|v| v.as_bool()) {
        req.make_measurements = v;
    }
    if let Some(s) = val.get("measurement_schema").and_then(|v| v.as_str()) {
        req.schema_mode = if s.eq_ignore_ascii_case("extended") || s == "213" {
            MeasurementSchemaMode::Extended
        } else {
            MeasurementSchemaMode::Classic
        };
    }
    if let Some(arr) = val.get("annotation_ids").and_then(|v| v.as_array()) {
        let ids: Vec<String> = arr
            .iter()
            .filter_map(|v| v.as_str().map(ToString::to_string))
            .collect();
        if !ids.is_empty() {
            req.annotation_ids = Some(ids);
        }
    }
    if let Some(arr) = val.get("region").and_then(|v| v.as_array()) {
        if arr.len() == 4 {
            let nums: Vec<f64> = arr.iter().filter_map(|v| v.as_f64()).collect();
            if nums.len() == 4 && nums.iter().all(|n| n.is_finite()) {
                req.region = Some([nums[0], nums[1], nums[2], nums[3]]);
            }
        }
    }
    if let Some(v) = val.get("replace_existing").and_then(|v| v.as_bool()) {
        req.replace_existing = v;
    }

    match state.slides.detect_cells(slide, &req) {
        Ok(outcome) => {
            let store_opt = slide.store.read().clone();
            let live = slide.live.read();
            let (object_counts, class_counts) = slide.cached_counts(store_opt.as_ref(), &live);
            ApiResponse::ok_json(&json!({
                "ok": true,
                "detected_count": outcome.detected_count,
                "elapsed_ms": outcome.elapsed_ms,
                "t_fetch_ms": outcome.t_fetch_ms,
                "t_detect_ms": outcome.t_detect_ms,
                "t_store_ms": outcome.t_store_ms,
                "tiles_processed": outcome.tiles_processed,
                "downsample": outcome.downsample,
                "object_counts": object_counts,
                "class_counts": class_counts,
                "dirty": live.dirty,
            }))
        }
        Err(e) => ApiResponse::err_json("400 Bad Request", e),
    }
}

fn handle_slide_save(state: &AppState, slide: &OpenedSlide) -> ApiResponse {
    match state.slides.save_slide(slide) {
        Ok((qpdata_path, qprust_path, n_objects)) => ApiResponse::ok_json(&json!({
            "ok": true,
            "dirty": slide.live.read().dirty,
            "qpdata_path": qpdata_path,
            "qprust_path": qprust_path,
            "n_objects": n_objects,
        })),
        Err(e) => ApiResponse::err_json("500 Internal Server Error", e),
    }
}

fn handle_slide_display(state: &AppState, slide: &OpenedSlide, body: &[u8]) -> ApiResponse {
    let Ok(val) = serde_json::from_slice::<Value>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid JSON body");
    };
    let Some(arr) = val.get("channels").and_then(|v| v.as_array()) else {
        return ApiResponse::err_json("400 Bad Request", "Missing `channels` array");
    };

    let current = slide.live.read().channels.clone();
    let mut updated = current.clone();
    for item in arr {
        let Some(idx) = item.get("index").and_then(|v| v.as_u64()).map(|n| n as usize) else {
            continue;
        };
        if let Some(slot) = updated.get_mut(idx) {
            if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
                slot.name = name.to_string();
            }
            if let Some(color) = item.get("color").and_then(|v| v.as_i64()) {
                slot.color = color as i32;
            }
            if let Some(min) = item.get("min").and_then(|v| v.as_f64()) {
                if min.is_finite() {
                    slot.min = min;
                }
            }
            if let Some(max) = item.get("max").and_then(|v| v.as_f64()) {
                if max.is_finite() {
                    slot.max = max;
                }
            }
            if let Some(vis) = item.get("visible").and_then(|v| v.as_bool()) {
                slot.visible = vis;
            }
        } else {
            // Allow adding if caller sent full channel list
            if let Ok(ch) = serde_json::from_value::<ChannelDisplay>(item.clone()) {
                if ch.index == updated.len() {
                    updated.push(ch);
                }
            }
        }
    }

    match state.slides.save_display_settings(slide, updated) {
        Ok(channels) => ApiResponse::ok_json(&json!({
            "ok": true,
            "channels": channels,
        })),
        Err(e) => ApiResponse::err_json("500 Internal Server Error", e),
    }
}

#[cfg(test)]
mod roi_api_tests {
    use super::*;
    use crate::slides::SlideManager;

    fn parse_resp_json(resp: ApiResponse) -> (&'static str, Value) {
        let v: Value = serde_json::from_slice(&resp.body).unwrap();
        (resp.status, v)
    }

    #[test]
    fn inverse_keeps_islands_and_empty_result_does_not_mutate_history() {
        let slide = OpenedSlide::new_for_test("unused.qpdata".into());
        let post = |body: Value| parse_resp_json(handle_slide_annotations_post(&slide, &serde_json::to_vec(&body).unwrap()));
        let (_, donut) = post(json!({"action":"add", "rings":[
            [[100,100],[900,100],[900,900],[100,900]],
            [[400,400],[600,400],[600,600],[400,600]]
        ]}));
        let (status, inv) = post(json!({"action":"inverse","id":donut["annotation"]["id"]}));
        assert_eq!(status, "200 OK");
        assert_eq!(inv["annotation"]["area_px"], 400000.0);
        assert_eq!(inv["annotation"]["rings"].as_array().unwrap().len(), 3);
        assert!(slide.live.write().restore_annotation_edit(false));
        assert_eq!(slide.live.read().annotations.len(), 1);
        let (_, full) = post(json!({"action":"add","roi_type":"rectangle","rings":[[[0,0],[1000,1000]]]}));
        let (status, _) = post(json!({"action":"inverse","id":full["annotation"]["id"]}));
        assert_eq!(status, "400 Bad Request");
        assert_eq!(slide.live.read().annotations.len(), 2);
        assert!(slide.live.write().restore_annotation_edit(false));
        assert_eq!(slide.live.read().annotations.len(), 1);
    }

    #[test]
    fn echoed_display_types_preserve_native_geometry_on_metadata_edits() {
        let slide = OpenedSlide::new_for_test("unused.qpdata".into());
        let post = |body: Value| parse_resp_json(handle_slide_annotations_post(&slide, &serde_json::to_vec(&body).unwrap()));
        for (kind, display) in [(ROI_WKB_GEOMETRY, "polygon"), (ROI_ELLIPSE, "ellipse"), (ROI_RECTANGLE, "rectangle")] {
            let (_, result) = post(json!({"action":"add","roi_type":display,"rings":[[[10,10],[20,10],[20,20],[10,20]]]}));
            let original = {
                let mut live = slide.live.write();
                let ann = live.annotations.last_mut().unwrap();
                ann.roi_kind = kind;
                if kind == ROI_WKB_GEOMETRY {
                    ann.raw_wkb = Some(crate::geometry::encode_wkb_rings(&ann.rings, &ann.hole_flags));
                } else {
                    ann.roi_bounds = Some([10., 10., 10.000001, 10.]);
                }
                ann.clone()
            };
            let (status, _) = post(json!({"action":"update", "id":result["annotation"]["id"],
                "roi_type":display, "name":"New", "class_name":"Tumor", "locked":true}));
            assert_eq!(status, "200 OK");
            let live = slide.live.read();
            let ann = live.annotations.last().unwrap();
            assert!(ann.locked);
            assert_eq!(ann.roi_kind, kind);
            assert_eq!(ann.raw_wkb, original.raw_wkb);
            assert_eq!(ann.roi_bounds, original.roi_bounds);
            assert_eq!(ann.rings, original.rings);
        }
    }

    #[test]
    fn http_exact_roi_lifecycle_hit_test_measurements_save_and_reload() {
        let tmp = std::env::temp_dir().join(format!(
            "qupath_api_roi_e2e_{}_{}",
            std::process::id(),
            generate_uuid().2
        ));
        std::fs::create_dir_all(&tmp).unwrap();
        let qpdata = tmp.join("data.qpdata");
        let mgr = SlideManager::new(tmp.clone());
        let slide = OpenedSlide::new_for_test(qpdata.clone());

        assert_eq!(analysis_plane(&slide, &json!({"z":2,"t":3})).ok(), Some((2,3)));
        assert!(analysis_plane(&slide, &json!({"z":4})).is_err());
        assert!(analysis_plane(&slide, &json!({"t":-1})).is_err());

        // 1. Validation rejects bad payloads (line != 2 pts, polyline < 2 pts, empty points, unknown roi_type)
        let (st, _) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            br#"{"action":"add","roi_type":"line","rings":[[[1,2],[3,4],[5,6]]]}"#,
        ));
        assert_eq!(st, "400 Bad Request");
        let (st, _) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            br#"{"action":"add","roi_type":"polyline","rings":[[[1,2]]]}"#,
        ));
        assert_eq!(st, "400 Bad Request");
        let (st, _) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            br#"{"action":"add","roi_type":"points","rings":[[]]}"#,
        ));
        assert_eq!(st, "400 Bad Request");
        let (st, _) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            br#"{"action":"add","roi_type":"bogus","rings":[[[0,0],[10,0],[10,10]]]}"#,
        ));
        assert_eq!(st, "400 Bad Request");

        // 2. Add exact point (1 vertex!), line (2 vertices!), polyline, rectangle, ellipse, and polygon-with-hole
        let (st, pt_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "add",
                "roi_type": "points",
                "name": "Landmark",
                "rings": [[[50.0, 50.0]]],
                "z": 1,
                "t": 2
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(pt_v["annotation"]["roi_type"], "points");
        assert_eq!(pt_v["annotation"]["z"], 1);
        assert_eq!(pt_v["annotation"]["t"], 2);
        assert_eq!(pt_v["annotation"]["area_px"], 0.0);
        let pt_id = pt_v["annotation"]["id"].as_str().unwrap().to_string();

        let (st, ln_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "add",
                "roi_type": "line",
                "name": "Ruler",
                "rings": [[[200.0, 100.0], [230.0, 140.0]]],
                "z": 0,
                "t": 0
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(ln_v["annotation"]["roi_type"], "line");
        assert_eq!(ln_v["annotation"]["area_px"], 0.0);
        let ln_id = ln_v["annotation"]["id"].as_str().unwrap().to_string();

        let (st, pl_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "add",
                "roi_type": "polyline",
                "name": "Vessel",
                "rings": [[[300.0, 100.0], [300.0, 200.0], [400.0, 200.0], [400.0, 100.0]]],
                "z": 0,
                "t": 0
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(pl_v["annotation"]["roi_type"], "polyline");
        let pl_id = pl_v["annotation"]["id"].as_str().unwrap().to_string();

        let (st, rc_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "add",
                "roi_type": "rectangle",
                "name": "Box",
                "rings": [[[10.0, 20.0], [50.0, 20.0], [50.0, 80.0], [10.0, 80.0]]],
                "z": 0,
                "t": 0
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(rc_v["annotation"]["roi_type"], "rectangle");
        assert!((rc_v["annotation"]["area_px"].as_f64().unwrap() - 2400.0).abs() < 1e-6);
        let rc_id = rc_v["annotation"]["id"].as_str().unwrap().to_string();

        let (st, el_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "add",
                "roi_type": "ellipse",
                "name": "Oval",
                "rings": [[[500.0, 500.0], [600.0, 600.0]]],
                "z": 0,
                "t": 0
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(el_v["annotation"]["roi_type"], "ellipse");
        assert!((el_v["annotation"]["area_px"].as_f64().unwrap() - std::f64::consts::PI * 2500.0).abs() < 1e-3);
        let el_id = el_v["annotation"]["id"].as_str().unwrap().to_string();

        let (st, hole_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "add",
                "roi_type": "polygon",
                "name": "Donut",
                "rings": [
                    [[700.0, 700.0], [800.0, 700.0], [800.0, 800.0], [700.0, 800.0]],
                    [[730.0, 730.0], [770.0, 730.0], [770.0, 770.0], [730.0, 770.0]]
                ],
                "z": 0,
                "t": 0
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(hole_v["annotation"]["roi_type"], "polygon");
        assert!((hole_v["annotation"]["area_px"].as_f64().unwrap() - 8400.0).abs() < 1e-3);
        let hole_id = hole_v["annotation"]["id"].as_str().unwrap().to_string();

        // 3. Metadata-only update preserves hole & plane & roi_type
        let (st, upd_v) = parse_resp_json(handle_slide_annotations_post(
            &slide,
            &serde_json::to_vec(&json!({
                "action": "update",
                "id": hole_id,
                "class_name": "Tumor"
            }))
            .unwrap(),
        ));
        assert_eq!(st, "200 OK");
        assert_eq!(upd_v["annotation"]["class_name"], "Tumor");
        assert!((upd_v["annotation"]["area_px"].as_f64().unwrap() - 8400.0).abs() < 1e-3);

        // 4. GET /annotations includes roi_type, z, t and does NOT decimate points/line/ellipse/rect
        let (_, get_z1) = parse_resp_json(handle_slide_annotations_get(&slide, "z=1&t=2&ds=8.0"));
        assert_eq!(get_z1["annotations"].as_array().unwrap().len(), 1);
        assert_eq!(get_z1["annotations"][0]["roi_type"], "points");
        assert_eq!(get_z1["annotations"][0]["z"], 1);
        assert_eq!(get_z1["annotations"][0]["t"], 2);
        assert_eq!(get_z1["annotations"][0]["rings"][0].as_array().unwrap().len(), 1);

        // 5. Hit testing across all ROI types + planes
        let (_, h_pt) = parse_resp_json(handle_slide_hit_test(&slide, "x=52&y=51&z=1&t=2&tol=5"));
        assert_eq!(h_pt["hit"]["id"], pt_id);
        assert_eq!(h_pt["hit"]["roi_type"], "points");

        let (_, h_pt_wrong_plane) = parse_resp_json(handle_slide_hit_test(&slide, "x=50&y=50&z=0&t=0&tol=5"));
        // At (50, 50) on z=0,t=0 lies the right boundary of Rectangle "Box" ([10..50, 20..80])!
        assert_eq!(h_pt_wrong_plane["hit"]["id"], rc_id);
        assert_eq!(h_pt_wrong_plane["hit"]["roi_type"], "rectangle");

        let (_, h_ln) = parse_resp_json(handle_slide_hit_test(&slide, "x=215&y=120&z=0&t=0&tol=4"));
        assert_eq!(h_ln["hit"]["id"], ln_id);
        assert_eq!(h_ln["hit"]["roi_type"], "line");

        // Polyline open gap (350, 100) must MISS; bottom segment (350, 200) must HIT
        let (_, h_pl_gap) = parse_resp_json(handle_slide_hit_test(&slide, "x=350&y=100&z=0&t=0&tol=4"));
        assert!(h_pl_gap["hit"].is_null());
        let (_, h_pl_seg) = parse_resp_json(handle_slide_hit_test(&slide, "x=350&y=198&z=0&t=0&tol=4"));
        assert_eq!(h_pl_seg["hit"]["id"], pl_id);
        assert_eq!(h_pl_seg["hit"]["roi_type"], "polyline");

        // Ellipse center hits; ellipse bbox corner (505, 505) misses!
        let (_, h_el_in) = parse_resp_json(handle_slide_hit_test(&slide, "x=550&y=550&z=0&t=0"));
        assert_eq!(h_el_in["hit"]["id"], el_id);
        assert_eq!(h_el_in["hit"]["roi_type"], "ellipse");
        let (_, h_el_corner) = parse_resp_json(handle_slide_hit_test(&slide, "x=505&y=505&z=0&t=0"));
        assert!(h_el_corner["hit"].is_null());

        // Polygon-with-hole: interior hole misses, outer rim hits
        let (_, h_hole) = parse_resp_json(handle_slide_hit_test(&slide, "x=750&y=750&z=0&t=0"));
        assert!(h_hole["hit"].is_null());
        let (_, h_rim) = parse_resp_json(handle_slide_hit_test(&slide, "x=710&y=710&z=0&t=0"));
        assert_eq!(h_rim["hit"]["id"], hole_id);

        // 6. Measurements table & CSV export reflect exact per-ROI metrics (0.5 um/px calibration)
        let (_, meas_v) = parse_resp_json(handle_slide_measurements(&slide, "kind=annotations&offset=0&limit=50"));
        assert_eq!(meas_v["total"], 6);
        let rows = meas_v["rows"].as_array().unwrap();
        let row_of = |id: &str| rows.iter().find(|r| r["id"] == id).unwrap();
        assert_eq!(row_of(&pt_id)["values"]["ROI"], "points");
        assert_eq!(row_of(&pt_id)["values"]["Num points"], 1.0);
        assert_eq!(row_of(&ln_id)["values"]["ROI"], "line");
        assert!((row_of(&ln_id)["values"]["Length px"].as_f64().unwrap() - 50.0).abs() < 1e-4);
        assert!((row_of(&ln_id)["values"]["Length µm"].as_f64().unwrap() - 25.0).abs() < 1e-4);
        assert_eq!(row_of(&pl_id)["values"]["ROI"], "polyline");
        assert!((row_of(&pl_id)["values"]["Length px"].as_f64().unwrap() - 300.0).abs() < 1e-4);
        assert_eq!(row_of(&el_id)["values"]["ROI"], "ellipse");
        assert!((row_of(&el_id)["values"]["Area µm^2"].as_f64().unwrap() - std::f64::consts::PI * 625.0).abs() < 1e-2);

        let csv_resp = handle_slide_export_csv(&slide, "kind=annotations");
        let csv_text = String::from_utf8(csv_resp.body).unwrap();
        assert!(csv_text.lines().next().unwrap().contains(",ROI,"));
        assert!(csv_text.contains(",points,Landmark,"));
        assert!(csv_text.contains(",line,Ruler,"));
        assert!(csv_text.contains(",polyline,Vessel,"));
        assert!(csv_text.contains(",rectangle,Box,"));
        assert!(csv_text.contains(",ellipse,Oval,"));

        // 7. Save to .qpdata, remove cached .qprust sidecar, drop store, force full .qpdata
        //    transcode reload, and verify every ROI type + plane + hole + hit test!
        let (_, qprust_path, _) = mgr.save_slide(&slide).unwrap();
        assert!(slide.unload_store_if_clean());
        let _ = std::fs::remove_file(&qprust_path);
        let (_, reloaded_all) = parse_resp_json(handle_slide_annotations_get(&slide, "z=-1&t=-1&ds=1.0"));
        let r_anns = reloaded_all["annotations"].as_array().unwrap();
        assert_eq!(r_anns.len(), 6);
        let find_r = |id: &str| r_anns.iter().find(|a| a["id"] == id).unwrap();
        assert_eq!(find_r(&pt_id)["roi_type"], "points");
        assert_eq!(find_r(&pt_id)["z"], 1);
        assert_eq!(find_r(&pt_id)["t"], 2);
        assert_eq!(find_r(&ln_id)["roi_type"], "line");
        assert_eq!(find_r(&pl_id)["roi_type"], "polyline");
        assert_eq!(find_r(&rc_id)["roi_type"], "rectangle");
        assert_eq!(find_r(&el_id)["roi_type"], "ellipse");
        assert_eq!(find_r(&hole_id)["roi_type"], "polygon");
        assert!((find_r(&hole_id)["area_px"].as_f64().unwrap() - 8400.0).abs() < 1e-2);

        // Hit-test after full .qpdata reload
        let (_, rh_ln) = parse_resp_json(handle_slide_hit_test(&slide, "x=215&y=120&z=0&t=0&tol=4"));
        assert_eq!(rh_ln["hit"]["id"], ln_id);
        let (_, rh_hole) = parse_resp_json(handle_slide_hit_test(&slide, "x=750&y=750&z=0&t=0"));
        assert!(rh_hole["hit"].is_null());

        let _ = std::fs::remove_file(&qprust_path);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
