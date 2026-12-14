// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Extensions backend: Classic Java QuPath handoff (for full Groovy scripting and Java-only
//! extensions) and ImageJ/Fiji integration (launch, calibrated region export, composited snapshot
//! send, plugins directory configuration, and user-selected macro runner).
//!
//! Security & safety invariants:
//! - Never exposes a generic executable launch API: paths are discovered from trusted OS locations
//!   or chosen via user-approved OS-native file pickers, and EVERY candidate is validated against
//!   Classic Java QuPath (jpackage JVM + `qupath-*.jar`) or ImageJ/Fiji (`ij*.jar` / `imagej-*.jar`
//!   / `fiji-*.jar`) structure before saving and again right before launching.
//! - Explicitly blocks launching QuPath-Rust (including its Windows `QuPath-0.7.0.exe` alias) as
//!   Classic Java QuPath.
//! - Zero shell invocations (`sh`, `cmd`, `powershell`, `osascript` are never called).
//! - Prohibits arbitrary command arguments: every `Command` uses a fixed allowlisted argument shape
//!   and rejects control characters or flag-like leading `-` values.
//! - Respects unsaved work: refuses Classic QuPath project/Groovy handoff (`409 Conflict`) while
//!   any slide has unsaved edits in memory.
//! - Macro runner only executes `.ijm`/`.txt` files explicitly selected by the user via the native
//!   file picker.

use parking_lot::Mutex;
use qupath_rust_core::tiff::{
    f16_bits_to_f32, PIXEL_FLOAT16, PIXEL_FLOAT32, PIXEL_FLOAT64, PIXEL_INT16, PIXEL_INT32,
    PIXEL_INT8, PIXEL_UINT16, PIXEL_UINT32, PIXEL_UINT8,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use crate::api::ApiResponse;
use crate::png_enc::encode_argb_to_png_rgb8;
use crate::project::{find_classic_qupath, LoadedProject};
use crate::slides::OpenedSlide;
use crate::AppState;

/// Routes handled by [`handle`], listed as `(HTTP method, full API path)` for integration.
pub const ROUTE_NAMES: &[(&str, &str)] = &[
    ("GET", "/api/extensions/status"),
    ("POST", "/api/extensions/pick-app"),
    ("POST", "/api/extensions/clear-app"),
    ("POST", "/api/extensions/pick-plugins-dir"),
    ("POST", "/api/extensions/open-classic"),
    ("POST", "/api/extensions/imagej/launch"),
    ("POST", "/api/extensions/imagej/send-region"),
    ("POST", "/api/extensions/imagej/send-snapshot"),
    ("POST", "/api/extensions/imagej/pick-macro"),
    ("POST", "/api/extensions/imagej/macro-preview"),
    ("POST", "/api/extensions/imagej/run-macro"),
];

const MAX_SNAPSHOT_DIM: u32 = 2048;
const DEFAULT_SNAPSHOT_DIM: u32 = 1600;
const MAX_REGION_DIM: u32 = 4096;
const MAX_REGION_BYTES: usize = 128 * 1024 * 1024;
const MAX_EXPORTS_KEPT: usize = 20;
const MAX_APPROVED_MACROS: usize = 24;
const MAX_MACRO_PREVIEW_BYTES: usize = 16 * 1024;

// ============================================================================
// Persistent extension configuration (`<data_dir>/extensions.json`)
// ============================================================================

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct ExtensionsConfig {
    #[serde(default)]
    classic_qupath_path: Option<String>,
    #[serde(default)]
    imagej_path: Option<String>,
    #[serde(default)]
    imagej_plugins_dir: Option<String>,
    #[serde(default)]
    approved_macros: Vec<String>,
}

fn config_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

fn config_path(data_dir: &Path) -> PathBuf {
    data_dir.join("extensions.json")
}

fn export_dir_path(data_dir: &Path) -> PathBuf {
    data_dir.join("extensions").join("imagej-exports")
}

fn load_config(data_dir: &Path) -> ExtensionsConfig {
    let _g = config_lock().lock();
    load_config_unlocked(data_dir)
}

fn load_config_unlocked(data_dir: &Path) -> ExtensionsConfig {
    let Ok(bytes) = fs::read(config_path(data_dir)) else {
        return ExtensionsConfig::default();
    };
    serde_json::from_slice::<ExtensionsConfig>(&bytes).unwrap_or_default()
}

fn save_config_unlocked(data_dir: &Path, cfg: &ExtensionsConfig) -> Result<(), String> {
    let bytes = serde_json::to_vec_pretty(cfg)
        .map_err(|e| format!("Failed to serialize extensions config: {e}"))?;
    crate::sidecar::replace(&config_path(data_dir), &bytes)
        .map_err(|e| format!("Failed to save extensions config: {e}"))
}

fn update_config<F>(data_dir: &Path, f: F) -> Result<ExtensionsConfig, String>
where
    F: FnOnce(&mut ExtensionsConfig),
{
    let _g = config_lock().lock();
    let mut cfg = load_config_unlocked(data_dir);
    f(&mut cfg);
    save_config_unlocked(data_dir, &cfg)?;
    Ok(cfg)
}

// ============================================================================
// HTTP Route Dispatch
// ============================================================================

fn normalize_route(path: &str) -> &str {
    let no_query = path.split_once('?').map(|(p, _)| p).unwrap_or(path);
    let trimmed = no_query.trim_matches('/');
    let stripped = trimmed
        .strip_prefix("api/extensions/")
        .or_else(|| trimmed.strip_prefix("extensions/"))
        .unwrap_or(trimmed);
    stripped.trim_matches('/')
}

/// Dispatch any `/api/extensions/...` route.
pub fn handle(state: &AppState, path: &str, body: &[u8]) -> ApiResponse {
    match normalize_route(path) {
        "status" => handle_status(state),
        "pick-app" => handle_pick_app(state, body),
        "clear-app" => handle_clear_app(state, body),
        "pick-plugins-dir" => handle_pick_plugins_dir(state),
        "open-classic" => handle_open_classic(state, body),
        "imagej/launch" => handle_imagej_launch(state),
        "imagej/send-region" => handle_imagej_send_region(state, body),
        "imagej/send-snapshot" => handle_imagej_send_snapshot(state, body),
        "imagej/pick-macro" => handle_imagej_pick_macro(state),
        "imagej/macro-preview" => handle_imagej_macro_preview(state, body),
        "imagej/run-macro" => handle_imagej_run_macro(state, body),
        other => ApiResponse::err_json(
            "404 Not Found",
            format!("Unknown extensions route: {other}"),
        ),
    }
}

// ============================================================================
// App Validation & Discovery (Classic Java QuPath + ImageJ / Fiji)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct ValidatedClassicQuPath {
    path: PathBuf,
    version_hint: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct ValidatedImageJ {
    path: PathBuf,
    kind: &'static str, // "fiji" | "imagej"
    default_plugins_dir: Option<PathBuf>,
}

#[derive(Clone, Debug)]
struct ResolvedClassic {
    validated: ValidatedClassicQuPath,
    source: &'static str, // "configured" | "env" | "bundled" | "auto"
}

#[derive(Clone, Debug)]
struct ResolvedImageJ {
    validated: ValidatedImageJ,
    source: &'static str, // "configured" | "env" | "auto"
}

fn contains_unsafe_control_chars(s: &str) -> bool {
    s.bytes().any(|b| b == 0 || b == b'\r' || b == b'\n')
}

// Java launchers expect normal DOS or UNC paths, not Windows extended paths.
fn launcher_path(path: impl AsRef<Path>) -> std::io::Result<PathBuf> {
    let path = fs::canonicalize(path)?;
    #[cfg(windows)]
    {
        let s = path.to_string_lossy();
        if let Some(unc) = s.strip_prefix(r"\\?\UNC\") {
            return Ok(PathBuf::from(format!(r"\\{unc}")));
        }
        if let Some(local) = s.strip_prefix(r"\\?\") {
            return Ok(PathBuf::from(local));
        }
    }
    Ok(path)
}

fn validate_safe_path_str(p: &Path) -> Result<String, String> {
    let s = p.to_string_lossy().into_owned();
    if s.trim().is_empty() {
        return Err("Path is empty".into());
    }
    if contains_unsafe_control_chars(&s) {
        return Err("Path contains invalid control characters".into());
    }
    if s.starts_with('-') {
        return Err("Path must not start with '-'".into());
    }
    Ok(s)
}

fn validate_safe_arg_value(val: &str, label: &str) -> Result<String, String> {
    let trimmed = val.trim();
    if trimmed.is_empty() {
        return Err(format!("{label} is empty"));
    }
    if contains_unsafe_control_chars(trimmed) {
        return Err(format!("{label} contains invalid control characters"));
    }
    if trimmed.starts_with('-') {
        return Err(format!("{label} must not start with '-'"));
    }
    Ok(trimmed.to_string())
}

/// If a path points inside `<Name>.app/Contents/MacOS/<bin>`, lift it to `<Name>.app`.
fn normalize_macos_app_bundle(path: &Path) -> PathBuf {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("app"))
            && p.is_dir()
        {
            return p.to_path_buf();
        }
        cur = p.parent();
    }
    path.to_path_buf()
}

fn enclosing_app_bundle(path: &Path) -> Option<PathBuf> {
    let mut cur = Some(path);
    while let Some(p) = cur {
        if p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("app"))
        {
            return Some(p.to_path_buf());
        }
        cur = p.parent();
    }
    None
}

fn dir_has_file_matching<F>(dir: &Path, predicate: F) -> bool
where
    F: Fn(&str) -> bool,
{
    let Ok(entries) = fs::read_dir(dir) else {
        return false;
    };
    for ent in entries.flatten() {
        let path = ent.path();
        if path.is_file() {
            if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                if predicate(&name.to_ascii_lowercase()) {
                    return true;
                }
            }
        }
    }
    false
}

fn dir_has_qupath_jar(app_dir: &Path) -> bool {
    dir_has_file_matching(app_dir, |lower| {
        lower.starts_with("qupath-") && lower.ends_with(".jar")
    })
}

fn dir_has_java_runtime(runtime_dir: &Path) -> bool {
    if !runtime_dir.is_dir() {
        return false;
    }
    // Standard jpackage runtime layouts across macOS, Windows, and Linux:
    // - macOS: Contents/runtime/Contents/Home/bin/java or lib/server/libjvm.dylib
    // - Windows: runtime/bin/java.exe or runtime/bin/server/jvm.dll or runtime/bin/jvm.dll
    // - Linux: lib/runtime/bin/java or lib/runtime/lib/server/libjvm.so
    let markers = [
        runtime_dir.join("Contents/Home/bin/java"),
        runtime_dir.join("Contents/Home/lib/server/libjvm.dylib"),
        runtime_dir.join("Contents/Home/lib/libjli.dylib"),
        runtime_dir.join("Contents/MacOS/libjli.dylib"),
        runtime_dir.join("bin/java.exe"),
        runtime_dir.join("bin/javaw.exe"),
        runtime_dir.join("bin/server/jvm.dll"),
        runtime_dir.join("bin/jvm.dll"),
        runtime_dir.join("bin/java"),
        runtime_dir.join("lib/server/libjvm.so"),
        runtime_dir.join("lib/server/libjvm.dylib"),
        runtime_dir.join("release"),
        runtime_dir.join("Contents/Home/release"),
    ];
    markers.iter().any(|m| m.is_file())
}

fn dir_contains_rust_launcher(dir: &Path) -> bool {
    dir_has_file_matching(dir, |lower| {
        lower == "qupath-rust.exe"
            || lower == "qupath-rust-dev.exe"
            || lower == "qupath-desktop.exe"
            || lower == "qupath-desktop"
            || lower == "qupath-rust"
            || lower == "qupath-rust-dev"
    })
}

fn extract_version_hint(path: &Path, app_dir: Option<&Path>) -> Option<String> {
    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
        if let Some(v) = extract_semver_from_str(name) {
            return Some(v);
        }
    }
    if let Some(dir) = app_dir {
        if let Ok(entries) = fs::read_dir(dir) {
            for ent in entries.flatten() {
                if let Some(name) = ent.file_name().to_str() {
                    let lower = name.to_ascii_lowercase();
                    if lower.starts_with("qupath-app-") && lower.ends_with(".jar") {
                        if let Some(v) = extract_semver_from_str(name) {
                            return Some(v);
                        }
                    }
                }
            }
        }
    }
    None
}

fn extract_semver_from_str(s: &str) -> Option<String> {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_digit() {
            let start = i;
            let mut dots = 0;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                if bytes[i] == b'.' {
                    dots += 1;
                }
                i += 1;
            }
            let token = s[start..i].trim_end_matches('.');
            if dots >= 1 && token.split('.').all(|seg| !seg.is_empty()) {
                return Some(token.to_string());
            }
        } else {
            i += 1;
        }
    }
    None
}

fn is_rust_qupath_name(lower_name: &str) -> bool {
    lower_name.contains("qupath-rust")
        || lower_name.contains("qupath_rust")
        || lower_name.contains("qupath-desktop")
        || lower_name.contains("qupath_desktop")
}

/// Validate that `candidate` is a genuine Classic Java QuPath installation and NOT QuPath-Rust
/// (including the Windows `QuPath-0.7.0.exe` alias) or an arbitrary executable.
fn validate_classic_qupath_path_with_self(
    candidate: &Path,
    self_exe: Option<&Path>,
) -> Result<ValidatedClassicQuPath, String> {
    let _ = validate_safe_path_str(candidate)?;
    if !candidate.exists() {
        return Err(format!(
            "Classic QuPath path does not exist: {}",
            candidate.display()
        ));
    }

    let normalized = normalize_macos_app_bundle(candidate);
    let canon = launcher_path(&normalized).unwrap_or_else(|_| normalized.clone());

    if let Some(self_path) = self_exe {
        let self_canon = launcher_path(self_path).unwrap_or_else(|_| self_path.to_path_buf());
        if canon == self_canon {
            return Err(
                "Selected executable is QuPath-Rust itself, not Classic Java QuPath.".into(),
            );
        }
        if let (Some(cand_app), Some(self_app)) =
            (enclosing_app_bundle(&canon), enclosing_app_bundle(&self_canon))
        {
            let cand_app_c = launcher_path(&cand_app).unwrap_or(cand_app);
            let self_app_c = launcher_path(&self_app).unwrap_or(self_app);
            if cand_app_c == self_app_c {
                return Err(
                    "Selected bundle is QuPath-Rust itself, not Classic Java QuPath.".into(),
                );
            }
        }
    }

    let file_name = canon
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Selected path has no file name".to_string())?;
    let lower_name = file_name.to_ascii_lowercase();

    if is_rust_qupath_name(&lower_name) {
        return Err(
            "Selected application is QuPath-Rust, not Classic Java QuPath. Choose a Classic Java QuPath installation.".into(),
        );
    }

    // 1. macOS `.app` bundle
    if canon.is_dir() && lower_name.ends_with(".app") {
        let stem = lower_name.trim_end_matches(".app");
        if !stem.starts_with("qupath") {
            return Err(format!(
                "'{file_name}' is not a Classic QuPath application bundle."
            ));
        }
        let info_plist = canon.join("Contents").join("Info.plist");
        if let Ok(plist_text) = fs::read_to_string(&info_plist) {
            let plist_lower = plist_text.to_ascii_lowercase();
            if is_rust_qupath_name(&plist_lower) {
                return Err(
                    "Selected bundle is QuPath-Rust, not Classic Java QuPath.".into(),
                );
            }
        }
        let macos_dir = canon.join("Contents").join("MacOS");
        if !macos_dir.is_dir()
            || !dir_has_file_matching(&macos_dir, |_| true)
            || dir_contains_rust_launcher(&macos_dir)
        {
            return Err(
                "Selected bundle is not a valid Classic Java QuPath application.".into(),
            );
        }
        let app_dir = canon.join("Contents").join("app");
        let runtime_dir = canon.join("Contents").join("runtime");
        if !dir_has_qupath_jar(&app_dir) || !dir_has_java_runtime(&runtime_dir) {
            return Err(
                "Selected app bundle is missing the Classic Java QuPath runtime/JARs (it may be QuPath-Rust or another app).".into(),
            );
        }
        let version_hint = extract_version_hint(&canon, Some(&app_dir));
        return Ok(ValidatedClassicQuPath {
            path: canon,
            version_hint,
        });
    }

    // 2. Windows `.exe`
    if canon.is_file() && lower_name.ends_with(".exe") {
        let stem = lower_name.trim_end_matches(".exe");
        if !stem.starts_with("qupath") {
            return Err(format!(
                "'{file_name}' is not a Classic QuPath executable."
            ));
        }
        if stem.contains("console") {
            return Err(
                "Select the GUI QuPath executable rather than the console launcher.".into(),
            );
        }
        let parent = canon
            .parent()
            .ok_or_else(|| "Selected executable has no parent directory".to_string())?;
        // Reject QuPath-Rust Windows installs (where QuPath-0.7.0.exe is an alias for QuPath-Rust.exe).
        if dir_contains_rust_launcher(parent) {
            return Err(
                "Selected executable belongs to QuPath-Rust (QuPath-0.7.0.exe is a QuPath-Rust alias), not Classic Java QuPath.".into(),
            );
        }
        let app_dir = parent.join("app");
        let runtime_dir = parent.join("runtime");
        if !dir_has_qupath_jar(&app_dir) || !dir_has_java_runtime(&runtime_dir) {
            return Err(
                "Selected executable is missing Classic Java QuPath's `app/qupath-*.jar` and `runtime/` JVM folder.".into(),
            );
        }
        let version_hint = extract_version_hint(&canon, Some(&app_dir));
        return Ok(ValidatedClassicQuPath {
            path: canon,
            version_hint,
        });
    }

    // 3. Linux binary (`.../bin/QuPath` with `.../lib/app/qupath-*.jar` & `.../lib/runtime/`)
    if canon.is_file() && lower_name.starts_with("qupath") {
        let parent = canon
            .parent()
            .ok_or_else(|| "Selected executable has no parent directory".to_string())?;
        if dir_contains_rust_launcher(parent) {
            return Err(
                "Selected executable belongs to QuPath-Rust, not Classic Java QuPath.".into(),
            );
        }
        let candidates = [
            (parent.join("app"), parent.join("runtime")),
            (
                parent.parent().unwrap_or(parent).join("lib").join("app"),
                parent.parent().unwrap_or(parent).join("lib").join("runtime"),
            ),
        ];
        for (app_dir, runtime_dir) in candidates {
            if dir_has_qupath_jar(&app_dir) && dir_has_java_runtime(&runtime_dir) {
                let version_hint = extract_version_hint(&canon, Some(&app_dir));
                return Ok(ValidatedClassicQuPath {
                    path: canon,
                    version_hint,
                });
            }
        }
        return Err(
            "Selected file is missing Classic Java QuPath's Java runtime and JARs.".into(),
        );
    }

    Err(format!(
        "'{file_name}' is not a supported Classic Java QuPath application."
    ))
}

fn validate_classic_qupath_path(candidate: &Path) -> Result<ValidatedClassicQuPath, String> {
    let self_exe = std::env::current_exe().ok();
    validate_classic_qupath_path_with_self(candidate, self_exe.as_deref())
}

fn dir_has_imagej_jar(dir: &Path) -> bool {
    dir_has_file_matching(dir, |lower| {
        lower == "ij.jar"
            || (lower.ends_with(".jar")
                && (lower.starts_with("ij-")
                    || lower.starts_with("imagej-")
                    || lower.starts_with("fiji-")
                    || lower.starts_with("scijava-")))
    })
}

fn dir_has_fiji_jar(dir: &Path) -> bool {
    dir_has_file_matching(dir, |lower| lower.starts_with("fiji-") && lower.ends_with(".jar"))
}

fn is_imagej_stem(lower_stem: &str) -> bool {
    lower_stem == "fiji"
        || lower_stem == "imagej"
        || lower_stem == "imagej2"
        || lower_stem.starts_with("fiji-")
        || lower_stem.starts_with("fiji_")
        || lower_stem.starts_with("fiji ")
        || lower_stem.starts_with("imagej-")
        || lower_stem.starts_with("imagej_")
        || lower_stem.starts_with("imagej ")
        || lower_stem.starts_with("imagej2")
}

/// Validate that `candidate` is a genuine ImageJ or Fiji installation (never a generic executable).
fn validate_imagej_path(candidate: &Path) -> Result<ValidatedImageJ, String> {
    let _ = validate_safe_path_str(candidate)?;
    if !candidate.exists() {
        return Err(format!(
            "ImageJ/Fiji path does not exist: {}",
            candidate.display()
        ));
    }

    let normalized = normalize_macos_app_bundle(candidate);
    let canon = launcher_path(&normalized).unwrap_or_else(|_| normalized.clone());

    let file_name = canon
        .file_name()
        .and_then(|n| n.to_str())
        .ok_or_else(|| "Selected path has no file name".to_string())?;
    let lower_name = file_name.to_ascii_lowercase();

    // 1. macOS `.app` bundle (`Fiji.app`, `ImageJ.app`, `ImageJ2.app`)
    if canon.is_dir() && lower_name.ends_with(".app") {
        let stem = lower_name.trim_end_matches(".app");
        if !is_imagej_stem(stem) {
            return Err(format!(
                "'{file_name}' is not an ImageJ or Fiji application bundle."
            ));
        }
        let macos_dir = canon.join("Contents").join("MacOS");
        if !macos_dir.is_dir() || !dir_has_file_matching(&macos_dir, |_| true) {
            return Err(format!(
                "'{file_name}' is missing its macOS launcher binary."
            ));
        }
        let jar_dirs = [
            canon.join("jars"),
            canon.join("Contents").join("Java"),
            canon.join("Contents").join("Resources").join("Java"),
            canon.join("Contents").join("app"),
            canon.parent().unwrap_or(&canon).to_path_buf(),
        ];
        if !jar_dirs.iter().any(|d| dir_has_imagej_jar(d)) {
            return Err(format!(
                "'{file_name}' does not contain ImageJ/Fiji JARs (`ij.jar` or `jars/ij-*.jar`)."
            ));
        }
        let is_fiji = stem.starts_with("fiji") || dir_has_fiji_jar(&canon.join("jars"));
        let default_plugins_dir = [
            canon.join("plugins"),
            canon.parent().unwrap_or(&canon).join("plugins"),
        ]
        .into_iter()
        .find(|d| d.is_dir());

        return Ok(ValidatedImageJ {
            path: canon,
            kind: if is_fiji { "fiji" } else { "imagej" },
            default_plugins_dir,
        });
    }

    // 2. Windows `.exe` (`ImageJ-win64.exe`, `fiji-windows-x64.exe`, `ImageJ.exe`, `Fiji.exe`)
    if canon.is_file() && lower_name.ends_with(".exe") {
        let stem = lower_name.trim_end_matches(".exe");
        if !is_imagej_stem(stem) {
            return Err(format!(
                "'{file_name}' is not an ImageJ or Fiji executable."
            ));
        }
        let parent = canon
            .parent()
            .ok_or_else(|| "Selected executable has no parent directory".to_string())?;
        let grandparent = parent.parent().unwrap_or(parent);
        let jar_dirs = [
            parent.to_path_buf(),
            parent.join("jars"),
            grandparent.to_path_buf(),
            grandparent.join("jars"),
        ];
        if !jar_dirs.iter().any(|d| dir_has_imagej_jar(d)) {
            return Err(format!(
                "'{file_name}' is missing ImageJ/Fiji JARs (`ij.jar` or `jars/ij-*.jar`)."
            ));
        }
        let parent_lower = parent
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let is_fiji = stem.starts_with("fiji")
            || parent_lower.contains("fiji")
            || dir_has_fiji_jar(&parent.join("jars"))
            || dir_has_fiji_jar(&grandparent.join("jars"));
        let default_plugins_dir = [parent.join("plugins"), grandparent.join("plugins")]
            .into_iter()
            .find(|d| d.is_dir());

        return Ok(ValidatedImageJ {
            path: canon,
            kind: if is_fiji { "fiji" } else { "imagej" },
            default_plugins_dir,
        });
    }

    // 3. Linux binary (`ImageJ-linux64`, `fiji-linux-x64`, `ImageJ`, `fiji`)
    if canon.is_file() && is_imagej_stem(&lower_name) {
        let parent = canon
            .parent()
            .ok_or_else(|| "Selected executable has no parent directory".to_string())?;
        let jar_dirs = [parent.to_path_buf(), parent.join("jars")];
        if !jar_dirs.iter().any(|d| dir_has_imagej_jar(d)) {
            return Err(format!(
                "'{file_name}' is missing ImageJ/Fiji JARs (`ij.jar` or `jars/ij-*.jar`)."
            ));
        }
        let is_fiji = lower_name.starts_with("fiji") || dir_has_fiji_jar(&parent.join("jars"));
        let default_plugins_dir = [parent.join("plugins")].into_iter().find(|d| d.is_dir());
        return Ok(ValidatedImageJ {
            path: canon,
            kind: if is_fiji { "fiji" } else { "imagej" },
            default_plugins_dir,
        });
    }

    Err(format!(
        "'{file_name}' is not a supported ImageJ or Fiji application."
    ))
}

fn discover_classic_qupath(cfg: &ExtensionsConfig) -> Option<ResolvedClassic> {
    // 1. User-configured path from native picker
    if let Some(ref raw) = cfg.classic_qupath_path {
        if let Ok(validated) = validate_classic_qupath_path(Path::new(raw)) {
            return Some(ResolvedClassic {
                validated,
                source: "configured",
            });
        }
    }

    // 2. Maintain existing discovery via `project::find_classic_qupath()`, filtered through validator
    if let Some(found) = find_classic_qupath() {
        if let Ok(validated) = validate_classic_qupath_path(&found) {
            let source = if std::env::var("QUPATH_CLASSIC_PATH")
                .ok()
                .is_some_and(|v| !v.trim().is_empty())
            {
                "env"
            } else {
                "bundled"
            };
            return Some(ResolvedClassic { validated, source });
        }
    }

    // 3. Standard OS install locations
    let mut candidates: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        let mut scan_dirs = vec![PathBuf::from("/Applications")];
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                scan_dirs.push(PathBuf::from(home).join("Applications"));
            }
        }
        for dir in scan_dirs {
            if let Ok(entries) = fs::read_dir(&dir) {
                let mut apps: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.file_name()
                            .and_then(|n| n.to_str())
                            .map(|n| {
                                let l = n.to_ascii_lowercase();
                                l.starts_with("qupath")
                                    && l.ends_with(".app")
                                    && !is_rust_qupath_name(&l)
                            })
                            .unwrap_or(false)
                    })
                    .collect();
                // Sort descending so newer versions (e.g. QuPath-0.7.0.app) win over older ones.
                apps.sort_by(|a, b| b.cmp(a));
                candidates.extend(apps);
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        let mut roots: Vec<PathBuf> = Vec::new();
        for env_key in ["LOCALAPPDATA", "ProgramFiles", "ProgramFiles(x86)"] {
            if let Ok(v) = std::env::var(env_key) {
                if !v.is_empty() {
                    roots.push(PathBuf::from(v));
                }
            }
        }
        roots.push(PathBuf::from(r"C:\"));
        for root in roots {
            if let Ok(entries) = fs::read_dir(&root) {
                let mut dirs: Vec<PathBuf> = entries
                    .flatten()
                    .map(|e| e.path())
                    .filter(|p| {
                        p.is_dir()
                            && p.file_name()
                                .and_then(|n| n.to_str())
                                .map(|n| {
                                    let l = n.to_ascii_lowercase();
                                    l.starts_with("qupath") && !is_rust_qupath_name(&l)
                                })
                                .unwrap_or(false)
                    })
                    .collect();
                dirs.sort_by(|a, b| b.cmp(a));
                for d in dirs {
                    if let Ok(sub) = fs::read_dir(&d) {
                        let mut exes: Vec<PathBuf> = sub
                            .flatten()
                            .map(|e| e.path())
                            .filter(|p| {
                                p.is_file()
                                    && p.file_name()
                                        .and_then(|n| n.to_str())
                                        .map(|n| {
                                            let l = n.to_ascii_lowercase();
                                            l.starts_with("qupath")
                                                && l.ends_with(".exe")
                                                && !l.contains("console")
                                                && !is_rust_qupath_name(&l)
                                        })
                                        .unwrap_or(false)
                            })
                            .collect();
                        exes.sort_by(|a, b| b.cmp(a));
                        candidates.extend(exes);
                    }
                }
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        candidates.push(PathBuf::from("/opt/QuPath/bin/QuPath"));
        candidates.push(PathBuf::from("/usr/local/bin/QuPath"));
    }

    for cand in candidates {
        if let Ok(validated) = validate_classic_qupath_path(&cand) {
            return Some(ResolvedClassic {
                validated,
                source: "auto",
            });
        }
    }
    None
}

fn discover_imagej(cfg: &ExtensionsConfig) -> Option<ResolvedImageJ> {
    // 1. User-configured path
    if let Some(ref raw) = cfg.imagej_path {
        if let Ok(validated) = validate_imagej_path(Path::new(raw)) {
            return Some(ResolvedImageJ {
                validated,
                source: "configured",
            });
        }
    }

    // 2. Environment variables
    for key in ["QUPATH_IMAGEJ_PATH", "FIJI_PATH"] {
        if let Ok(raw) = std::env::var(key) {
            let trimmed = raw.trim();
            if !trimmed.is_empty() {
                if let Ok(validated) = validate_imagej_path(Path::new(trimmed)) {
                    return Some(ResolvedImageJ {
                        validated,
                        source: "env",
                    });
                }
            }
        }
    }

    // 3. Standard OS install locations
    let mut candidates: Vec<PathBuf> = Vec::new();
    #[cfg(target_os = "macos")]
    {
        candidates.push(PathBuf::from("/Applications/Fiji.app"));
        candidates.push(PathBuf::from("/Applications/Fiji/Fiji.app"));
        candidates.push(PathBuf::from("/Applications/ImageJ/ImageJ.app"));
        candidates.push(PathBuf::from("/Applications/ImageJ.app"));
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                let h = PathBuf::from(home);
                candidates.push(h.join("Applications/Fiji.app"));
                candidates.push(h.join("Applications/ImageJ/ImageJ.app"));
                candidates.push(h.join("Applications/ImageJ.app"));
                candidates.push(h.join("Desktop/Fiji.app"));
            }
        }
    }
    #[cfg(target_os = "windows")]
    {
        let mut bases: Vec<PathBuf> = Vec::new();
        for env_key in ["LOCALAPPDATA", "USERPROFILE", "ProgramFiles", "ProgramFiles(x86)"] {
            if let Ok(v) = std::env::var(env_key) {
                if !v.is_empty() {
                    let b = PathBuf::from(v);
                    if env_key == "USERPROFILE" {
                        bases.push(b.join("Desktop"));
                    }
                    bases.push(b);
                }
            }
        }
        bases.push(PathBuf::from(r"C:\"));
        for base in bases {
            for rel in [
                r"Fiji.app\fiji-windows-x64.exe",
                r"Fiji.app\ImageJ-win64.exe",
                r"Fiji\fiji-windows-x64.exe",
                r"Fiji\ImageJ-win64.exe",
                r"ImageJ\ImageJ.exe",
                r"ImageJ\ImageJ-win64.exe",
            ] {
                candidates.push(base.join(rel));
            }
        }
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                let h = PathBuf::from(home);
                candidates.push(h.join("Fiji.app/fiji-linux-x64"));
                candidates.push(h.join("Fiji.app/ImageJ-linux64"));
            }
        }
        candidates.push(PathBuf::from("/opt/Fiji.app/fiji-linux-x64"));
        candidates.push(PathBuf::from("/opt/Fiji.app/ImageJ-linux64"));
    }

    for cand in candidates {
        if let Ok(validated) = validate_imagej_path(&cand) {
            return Some(ResolvedImageJ {
                validated,
                source: "auto",
            });
        }
    }
    None
}

fn effective_plugins_dir(
    cfg: &ExtensionsConfig,
    imagej: Option<&ResolvedImageJ>,
) -> Option<PathBuf> {
    if let Some(ref raw) = cfg.imagej_plugins_dir {
        let p = PathBuf::from(raw);
        if p.is_dir() {
            return Some(p);
        }
    }
    imagej.and_then(|ij| ij.validated.default_plugins_dir.clone())
}

// ============================================================================
// Safe Process Launch Specification (Zero Shell, Fixed Allowlisted Argv)
// ============================================================================

#[derive(Clone, Debug, PartialEq, Eq)]
struct LaunchSpec {
    program: PathBuf,
    args: Vec<String>,
}

#[derive(Clone, Debug)]
struct ClassicProjectTarget {
    path: PathBuf,
    is_standalone: bool,
    slide_name: Option<String>,
}

fn build_classic_launch_spec(
    exe: &Path,
    project: Option<&ClassicProjectTarget>,
    is_macos: bool,
) -> Result<LaunchSpec, String> {
    let exe_str = validate_safe_path_str(exe)?;
    let mut app_args: Vec<String> = Vec::new();
    if let Some(target) = project {
        let proj_str = validate_safe_path_str(&target.path)?;
        if !target.is_standalone
            && target
                .path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("qpproj"))
        {
            app_args.push("-p".into());
            app_args.push(proj_str);
            if let Some(ref slide_name) = target.slide_name {
                if let Ok(safe_name) = validate_safe_arg_value(slide_name, "slide name") {
                    app_args.push("-i".into());
                    app_args.push(safe_name);
                }
            }
        } else {
            app_args.push("-i".into());
            app_args.push(proj_str);
        }
    }

    if is_macos
        && exe
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("app"))
    {
        let mut args = if app_args.is_empty() {
            vec!["-a".into(), exe_str]
        } else {
            // Use `-n` when passing `--args` so macOS delivers `-p`/`-i` even if Classic QuPath is already open.
            vec!["-n".into(), "-a".into(), exe_str, "--args".into()]
        };
        args.extend(app_args);
        return Ok(LaunchSpec {
            program: PathBuf::from("/usr/bin/open"),
            args,
        });
    }

    Ok(LaunchSpec {
        program: exe.to_path_buf(),
        args: app_args,
    })
}

fn build_imagej_launch_spec(
    exe: &Path,
    custom_plugins_dir: Option<&Path>,
    default_plugins_dir: Option<&Path>,
    image_path: Option<&Path>,
    macro_path: Option<&Path>,
    is_macos: bool,
) -> Result<LaunchSpec, String> {
    let exe_str = validate_safe_path_str(exe)?;

    let plugins_override: Option<String> = match custom_plugins_dir {
        Some(custom) if custom.is_dir() => {
            let custom_c = launcher_path(custom).unwrap_or_else(|_| custom.to_path_buf());
            let same_as_default = default_plugins_dir.is_some_and(|def| {
                let def_c = launcher_path(def).unwrap_or_else(|_| def.to_path_buf());
                def_c == custom_c
            });
            if same_as_default {
                None
            } else {
                let s = validate_safe_path_str(&custom_c)?;
                Some(format!("-Dplugins.dir={s}"))
            }
        }
        _ => None,
    };

    let safe_image = match image_path {
        Some(p) => Some(validate_safe_path_str(p)?),
        None => None,
    };
    let safe_macro = match macro_path {
        Some(p) => Some(validate_safe_path_str(p)?),
        None => None,
    };

    let is_macos_bundle = is_macos
        && exe
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("app"));

    if is_macos_bundle {
        // When only opening an image (no custom plugins override and no macro), `open -a App image`
        // uses LaunchServices so an already-running Fiji/ImageJ window opens the file directly.
        if plugins_override.is_none() && safe_macro.is_none() {
            let mut args = vec!["-a".into(), exe_str];
            if let Some(img) = safe_image {
                args.push(img);
            }
            return Ok(LaunchSpec {
                program: PathBuf::from("/usr/bin/open"),
                args,
            });
        }
        // When passing `-macro` or `-Dplugins.dir=...`, use `-n -a <app> --args ...` so macOS
        // reliably delivers arguments without silently dropping them on an existing instance.
        let mut args = vec!["-n".into(), "-a".into(), exe_str, "--args".into()];
        if let Some(pflag) = plugins_override {
            args.push(pflag);
        }
        if let Some(img) = safe_image {
            args.push(img);
        }
        if let Some(mac) = safe_macro {
            args.push("-macro".into());
            args.push(mac);
        }
        return Ok(LaunchSpec {
            program: PathBuf::from("/usr/bin/open"),
            args,
        });
    }

    let mut args = Vec::new();
    if let Some(pflag) = plugins_override {
        args.push(pflag);
    }
    if let Some(img) = safe_image {
        args.push(img);
    }
    if let Some(mac) = safe_macro {
        args.push("-macro".into());
        args.push(mac);
    }
    Ok(LaunchSpec {
        program: exe.to_path_buf(),
        args,
    })
}

fn spawn_launch_spec(spec: &LaunchSpec) -> Result<(), String> {
    Command::new(&spec.program)
        .args(&spec.args)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|e| format!("Failed to launch {}: {e}", spec.program.display()))
}

// ============================================================================
// OS-Native File / Folder Pickers (`rfd`, gated to desktop window)
// ============================================================================

#[derive(Clone, Copy)]
enum PickerKind {
    ClassicApp,
    ImageJApp,
    PluginsDir,
    MacroFile,
}

#[cfg(target_os = "macos")]
use crate::webview::block_on;

fn run_native_picker(
    state: &AppState,
    kind: PickerKind,
    start_dir: Option<PathBuf>,
) -> Result<Option<PathBuf>, String> {
    if state.headless || !state.window.is_running() {
        return Err("Native file picker is only available in the desktop window.".into());
    }

    #[cfg(target_os = "macos")]
    {
        let picked = std::panic::catch_unwind(move || {
            let mut dialog = rfd::AsyncFileDialog::new();
            match kind {
                PickerKind::ClassicApp => {
                    dialog = dialog
                        .set_title("Select Classic Java QuPath Application")
                        .add_filter("Applications", &["app"]);
                    let dir = start_dir
                        .filter(|d| d.is_dir())
                        .unwrap_or_else(|| PathBuf::from("/Applications"));
                    if dir.is_dir() {
                        dialog = dialog.set_directory(dir);
                    }
                    block_on(dialog.pick_file()).map(|h| h.path().to_path_buf())
                }
                PickerKind::ImageJApp => {
                    dialog = dialog
                        .set_title("Select ImageJ or Fiji Application")
                        .add_filter("Applications", &["app"]);
                    let dir = start_dir
                        .filter(|d| d.is_dir())
                        .unwrap_or_else(|| PathBuf::from("/Applications"));
                    if dir.is_dir() {
                        dialog = dialog.set_directory(dir);
                    }
                    block_on(dialog.pick_file()).map(|h| h.path().to_path_buf())
                }
                PickerKind::PluginsDir => {
                    dialog = dialog.set_title("Select ImageJ Plugins Directory");
                    if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
                        dialog = dialog.set_directory(dir);
                    }
                    block_on(dialog.pick_folder()).map(|h| h.path().to_path_buf())
                }
                PickerKind::MacroFile => {
                    dialog = dialog
                        .set_title("Select ImageJ Macro")
                        .add_filter("ImageJ Macro", &["ijm", "txt"]);
                    if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
                        dialog = dialog.set_directory(dir);
                    }
                    block_on(dialog.pick_file()).map(|h| h.path().to_path_buf())
                }
            }
        })
        .map_err(|_| "Native file dialog failed unexpectedly.".to_string())?;
        return Ok(picked);
    }

    #[cfg(target_os = "windows")]
    {
        let picked = std::panic::catch_unwind(move || {
            let mut dialog = rfd::FileDialog::new();
            match kind {
                PickerKind::ClassicApp => {
                    dialog = dialog
                        .set_title("Select Classic Java QuPath Executable")
                        .add_filter("QuPath Executable", &["exe"]);
                    if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
                        dialog = dialog.set_directory(dir);
                    }
                    dialog.pick_file()
                }
                PickerKind::ImageJApp => {
                    dialog = dialog
                        .set_title("Select ImageJ or Fiji Executable")
                        .add_filter("ImageJ / Fiji Executable", &["exe"]);
                    if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
                        dialog = dialog.set_directory(dir);
                    }
                    dialog.pick_file()
                }
                PickerKind::PluginsDir => {
                    dialog = dialog.set_title("Select ImageJ Plugins Directory");
                    if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
                        dialog = dialog.set_directory(dir);
                    }
                    dialog.pick_folder()
                }
                PickerKind::MacroFile => {
                    dialog = dialog
                        .set_title("Select ImageJ Macro")
                        .add_filter("ImageJ Macro", &["ijm", "txt"]);
                    if let Some(dir) = start_dir.filter(|d| d.is_dir()) {
                        dialog = dialog.set_directory(dir);
                    }
                    dialog.pick_file()
                }
            }
        })
        .map_err(|_| "Native file dialog failed unexpectedly.".to_string())?;
        return Ok(picked);
    }

    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = (kind, start_dir);
        Err("Native file picker is only supported on macOS and Windows.".into())
    }
}

// ============================================================================
// Macro File Validation
// ============================================================================

fn validate_macro_file_path(path: &Path) -> Result<PathBuf, String> {
    let _ = validate_safe_path_str(path)?;
    if !path.is_file() {
        return Err(format!("Macro file does not exist: {}", path.display()));
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "ijm" && ext != "txt" {
        return Err("ImageJ macro must be a `.ijm` or `.txt` file.".into());
    }
    let canon = launcher_path(path).unwrap_or_else(|_| path.to_path_buf());
    let _ = validate_safe_path_str(&canon)?;
    Ok(canon)
}

fn read_macro_preview(path: &Path) -> Result<(String, u64), String> {
    let meta = fs::metadata(path).map_err(|e| format!("Failed to inspect macro file: {e}"))?;
    let size_bytes = meta.len();
    let bytes = fs::read(path).map_err(|e| format!("Failed to read macro file: {e}"))?;
    let slice = &bytes[..bytes.len().min(MAX_MACRO_PREVIEW_BYTES)];
    let mut text = String::from_utf8_lossy(slice).into_owned();
    if bytes.len() > MAX_MACRO_PREVIEW_BYTES {
        text.push_str("\n… (truncated)");
    }
    Ok((text, size_bytes))
}

fn approved_macros_summary(cfg: &ExtensionsConfig) -> Vec<Value> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for raw in &cfg.approved_macros {
        let p = Path::new(raw);
        if let Ok(canon) = validate_macro_file_path(p) {
            let s = canon.to_string_lossy().into_owned();
            if seen.insert(s.clone()) {
                let name = canon
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or(&s)
                    .to_string();
                out.push(json!({ "path": s, "name": name }));
            }
        }
    }
    out
}

// ============================================================================
// Status Payload Builder
// ============================================================================

fn platform_name() -> &'static str {
    if cfg!(target_os = "macos") {
        "macos"
    } else if cfg!(target_os = "windows") {
        "windows"
    } else {
        "linux"
    }
}

fn build_status_json(state: &AppState) -> Value {
    let cfg = load_config(&state.data_dir);
    let classic = discover_classic_qupath(&cfg);
    let imagej = discover_imagej(&cfg);
    let plugins_dir = effective_plugins_dir(&cfg, imagej.as_ref());
    let proj: Option<LoadedProject> = state.slides.current_project();
    let has_dirty_slides = state.slides.has_dirty_slides();

    let classic_json = match classic {
        Some(ref c) => json!({
            "installed": true,
            "path": c.validated.path.to_string_lossy(),
            "source": c.source,
            "version_hint": c.validated.version_hint,
            "configured_path": cfg.classic_qupath_path,
        }),
        None => json!({
            "installed": false,
            "path": Value::Null,
            "source": "none",
            "version_hint": Value::Null,
            "configured_path": cfg.classic_qupath_path,
        }),
    };

    let imagej_json = match imagej {
        Some(ref ij) => json!({
            "installed": true,
            "path": ij.validated.path.to_string_lossy(),
            "kind": ij.validated.kind,
            "source": ij.source,
            "configured_path": cfg.imagej_path,
            "plugins_dir": plugins_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "plugins_dir_configured": cfg.imagej_plugins_dir,
            "plugins_dir_exists": plugins_dir.as_ref().is_some_and(|p| p.is_dir()),
        }),
        None => json!({
            "installed": false,
            "path": Value::Null,
            "kind": Value::Null,
            "source": "none",
            "configured_path": cfg.imagej_path,
            "plugins_dir": plugins_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "plugins_dir_configured": cfg.imagej_plugins_dir,
            "plugins_dir_exists": plugins_dir.as_ref().is_some_and(|p| p.is_dir()),
        }),
    };

    let project_json = match proj {
        Some(ref p) => json!({
            "open": true,
            "name": p.name,
            "path": p.path,
            "is_standalone": p.is_standalone,
            "has_dirty_slides": has_dirty_slides,
            "entry_count": p.entries.len(),
        }),
        None => json!({
            "open": false,
            "name": Value::Null,
            "path": Value::Null,
            "is_standalone": false,
            "has_dirty_slides": has_dirty_slides,
            "entry_count": 0,
        }),
    };

    let setup_hints = if cfg!(target_os = "macos") {
        json!({
            "classic_url": "https://qupath.github.io",
            "classic_hint": "Install Classic Java QuPath in /Applications (QuPath-0.x.app) or click Browse.",
            "imagej_url": "https://fiji.sc",
            "imagej_hint": "Install Fiji.app or ImageJ.app in /Applications or click Browse.",
        })
    } else if cfg!(target_os = "windows") {
        json!({
            "classic_url": "https://qupath.github.io",
            "classic_hint": "Install Classic Java QuPath (separate from QuPath-Rust) and select its QuPath-0.x.exe.",
            "imagej_url": "https://fiji.sc",
            "imagej_hint": "Unzip Fiji.app or ImageJ and select fiji-windows-x64.exe / ImageJ-win64.exe.",
        })
    } else {
        json!({
            "classic_url": "https://qupath.github.io",
            "classic_hint": "Install Classic Java QuPath or set QUPATH_CLASSIC_PATH.",
            "imagej_url": "https://fiji.sc",
            "imagej_hint": "Install Fiji/ImageJ or set QUPATH_IMAGEJ_PATH.",
        })
    };

    json!({
        "platform": platform_name(),
        "native_picker_available": !state.headless && state.window.is_running(),
        "classic_qupath": classic_json,
        "imagej": imagej_json,
        "project": project_json,
        "approved_macros": approved_macros_summary(&cfg),
        "export_dir": export_dir_path(&state.data_dir).to_string_lossy(),
        "setup_hints": setup_hints,
    })
}

// ============================================================================
// Route Handlers
// ============================================================================

pub(crate) fn classic_available(state: &AppState) -> bool {
    discover_classic_qupath(&load_config(&state.data_dir)).is_some()
}

fn handle_status(state: &AppState) -> ApiResponse {
    ApiResponse::ok_json(&build_status_json(state))
}

fn handle_pick_app(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let target = val
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    let (picker_kind, start_dir) = match target {
        "classic_qupath" => {
            let cfg = load_config(&state.data_dir);
            let start = cfg
                .classic_qupath_path
                .as_deref()
                .and_then(|p| Path::new(p).parent().map(Path::to_path_buf));
            (PickerKind::ClassicApp, start)
        }
        "imagej" => {
            let cfg = load_config(&state.data_dir);
            let start = cfg
                .imagej_path
                .as_deref()
                .and_then(|p| Path::new(p).parent().map(Path::to_path_buf));
            (PickerKind::ImageJApp, start)
        }
        _ => {
            return ApiResponse::err_json(
                "400 Bad Request",
                "Invalid target: expected 'classic_qupath' or 'imagej'",
            );
        }
    };

    let chosen = match run_native_picker(state, picker_kind, start_dir) {
        Ok(Some(p)) => p,
        Ok(None) => return ApiResponse::ok_json(&json!({ "ok": true, "cancelled": true })),
        Err(e) => return ApiResponse::err_json("409 Conflict", e),
    };

    match target {
        "classic_qupath" => {
            let validated = match validate_classic_qupath_path(&chosen) {
                Ok(v) => v,
                Err(e) => return ApiResponse::err_json("400 Bad Request", e),
            };
            let saved = validated.path.to_string_lossy().into_owned();
            if let Err(e) = update_config(&state.data_dir, |c| {
                c.classic_qupath_path = Some(saved);
            }) {
                return ApiResponse::err_json("500 Internal Server Error", e);
            }
        }
        "imagej" => {
            let validated = match validate_imagej_path(&chosen) {
                Ok(v) => v,
                Err(e) => return ApiResponse::err_json("400 Bad Request", e),
            };
            let saved = validated.path.to_string_lossy().into_owned();
            if let Err(e) = update_config(&state.data_dir, |c| {
                c.imagej_path = Some(saved);
            }) {
                return ApiResponse::err_json("500 Internal Server Error", e);
            }
        }
        _ => unreachable!(),
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "cancelled": false,
        "status": build_status_json(state),
    }))
}

fn handle_clear_app(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let target = val
        .get("target")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim();

    let res = match target {
        "classic_qupath" => update_config(&state.data_dir, |c| c.classic_qupath_path = None),
        "imagej" => update_config(&state.data_dir, |c| c.imagej_path = None),
        "plugins_dir" => update_config(&state.data_dir, |c| c.imagej_plugins_dir = None),
        _ => {
            return ApiResponse::err_json(
                "400 Bad Request",
                "Invalid target: expected 'classic_qupath', 'imagej', or 'plugins_dir'",
            );
        }
    };
    if let Err(e) = res {
        return ApiResponse::err_json("500 Internal Server Error", e);
    }
    ApiResponse::ok_json(&json!({
        "ok": true,
        "status": build_status_json(state),
    }))
}

fn handle_pick_plugins_dir(state: &AppState) -> ApiResponse {
    let cfg = load_config(&state.data_dir);
    let imagej = discover_imagej(&cfg);
    let start_dir = effective_plugins_dir(&cfg, imagej.as_ref());

    let chosen = match run_native_picker(state, PickerKind::PluginsDir, start_dir) {
        Ok(Some(p)) => p,
        Ok(None) => return ApiResponse::ok_json(&json!({ "ok": true, "cancelled": true })),
        Err(e) => return ApiResponse::err_json("409 Conflict", e),
    };

    if !chosen.is_dir() {
        return ApiResponse::err_json(
            "400 Bad Request",
            "Selected plugins path is not a directory.",
        );
    }
    let canon = launcher_path(&chosen).unwrap_or(chosen);
    let saved = match validate_safe_path_str(&canon) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    if let Err(e) = update_config(&state.data_dir, |c| {
        c.imagej_plugins_dir = Some(saved.clone());
    }) {
        return ApiResponse::err_json("500 Internal Server Error", e);
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "cancelled": false,
        "plugins_dir": saved,
        "status": build_status_json(state),
    }))
}

fn handle_open_classic(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let mode = val
        .get("mode")
        .and_then(|v| v.as_str())
        .unwrap_or("project")
        .trim();
    if !matches!(mode, "project" | "groovy" | "launch") {
        return ApiResponse::err_json(
            "400 Bad Request",
            "Invalid mode: expected 'project', 'groovy', or 'launch'",
        );
    }

    let cfg = load_config(&state.data_dir);
    let Some(classic) = discover_classic_qupath(&cfg) else {
        return ApiResponse::json(
            "404 Not Found",
            &json!({
                "error": "Classic Java QuPath is not installed or configured.",
                "code": "classic_not_found",
            }),
        );
    };

    let target = if mode == "launch" {
        None
    } else {
        if state.slides.has_dirty_slides() {
            return ApiResponse::json(
                "409 Conflict",
                &json!({
                    "error": "Save unsaved slide changes before opening in Classic QuPath.",
                    "code": "unsaved_changes",
                }),
            );
        }
        let Some(proj) = state.slides.current_project() else {
            return ApiResponse::err_json(
                "400 Bad Request",
                "Open a project or slide first before handing off to Classic QuPath.",
            );
        };
        let proj_path = PathBuf::from(&proj.path);
        if !proj_path.exists() {
            return ApiResponse::err_json(
                "400 Bad Request",
                format!("Current project path does not exist on disk: {}", proj.path),
            );
        }
        let slide_idx = val
            .get("slide_index")
            .and_then(|v| v.as_u64())
            .and_then(|n| usize::try_from(n).ok());
        let slide_name = slide_idx
            .and_then(|i| proj.entries.iter().find(|e| e.index == i))
            .map(|e| e.name.clone());
        Some(ClassicProjectTarget {
            path: proj_path,
            is_standalone: proj.is_standalone,
            slide_name,
        })
    };

    let spec = match build_classic_launch_spec(
        &classic.validated.path,
        target.as_ref(),
        cfg!(target_os = "macos"),
    ) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    if let Err(e) = spawn_launch_spec(&spec) {
        return ApiResponse::err_json("500 Internal Server Error", e);
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "mode": mode,
        "executable": classic.validated.path.to_string_lossy(),
        "project_path": target.as_ref().map(|t| t.path.to_string_lossy().into_owned()),
        "slide_name": target.as_ref().and_then(|t| t.slide_name.clone()),
    }))
}

fn handle_imagej_launch(state: &AppState) -> ApiResponse {
    let cfg = load_config(&state.data_dir);
    let Some(ij) = discover_imagej(&cfg) else {
        return ApiResponse::json(
            "404 Not Found",
            &json!({
                "error": "ImageJ / Fiji is not installed or configured.",
                "code": "imagej_not_found",
            }),
        );
    };
    let custom_plugins = cfg.imagej_plugins_dir.as_deref().map(PathBuf::from);
    let spec = match build_imagej_launch_spec(
        &ij.validated.path,
        custom_plugins.as_deref(),
        ij.validated.default_plugins_dir.as_deref(),
        None,
        None,
        cfg!(target_os = "macos"),
    ) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    if let Err(e) = spawn_launch_spec(&spec) {
        return ApiResponse::err_json("500 Internal Server Error", e);
    }
    let plugins_dir = effective_plugins_dir(&cfg, Some(&ij));
    ApiResponse::ok_json(&json!({
        "ok": true,
        "executable": ij.validated.path.to_string_lossy(),
        "kind": ij.validated.kind,
        "plugins_dir": plugins_dir.map(|p| p.to_string_lossy().into_owned()),
    }))
}

// ============================================================================
// ImageJ Export (Calibrated Region TIFF & Composited Snapshot PNG)
// ============================================================================

#[derive(Clone, Debug)]
struct DisplayOverride {
    ch_indices: Vec<u32>,
    mins: Vec<f32>,
    maxs: Vec<f32>,
    colors: Vec<u32>,
    invert: bool,
    gamma_op: f32,
}

#[derive(Clone, Debug)]
struct ExportOutcome {
    path: PathBuf,
    width: u32,
    height: u32,
    channels: u32,
    downsample: f64,
    format: &'static str,
}

fn sanitize_filename_stem(raw: &str) -> String {
    let mut out = String::with_capacity(48);
    for ch in raw.chars() {
        if out.len() >= 48 {
            break;
        }
        if ch.is_ascii_alphanumeric() || ch == '-' || ch == '_' {
            out.push(ch);
        } else if !out.ends_with('_') {
            out.push('_');
        }
    }
    let trimmed = out.trim_matches('_');
    if trimmed.is_empty() {
        "slide".into()
    } else {
        trimmed.to_string()
    }
}

fn unique_export_path(data_dir: &Path, prefix: &str, slide_name: &str, ext: &str) -> Result<PathBuf, String> {
    let dir = export_dir_path(data_dir);
    fs::create_dir_all(&dir).map_err(|e| format!("Failed to create export folder: {e}"))?;
    prune_old_exports(&dir, MAX_EXPORTS_KEPT.saturating_sub(1));
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let stem = sanitize_filename_stem(slide_name);
    let fname = format!("{prefix}_{stem}_{ts_ms}.{ext}");
    Ok(dir.join(fname))
}

fn prune_old_exports(dir: &Path, keep: usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    let mut files: Vec<(SystemTime, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let p = e.path();
            if !p.is_file() {
                return None;
            }
            let mt = e
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .unwrap_or(UNIX_EPOCH);
            Some((mt, p))
        })
        .collect();
    if files.len() <= keep {
        return;
    }
    files.sort_by(|a, b| b.0.cmp(&a.0));
    for (_, old) in files.into_iter().skip(keep) {
        let _ = fs::remove_file(old);
    }
}

fn parse_display_override(slide: &OpenedSlide, val: &Value) -> DisplayOverride {
    let size_c = slide.meta().size_c;
    let invert = val.get("invert").and_then(|v| v.as_bool()).unwrap_or(false);
    let grayscale = val
        .get("grayscale")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let gamma_in = val
        .get("gamma")
        .and_then(|v| v.as_f64())
        .filter(|g| g.is_finite() && *g > 0.0)
        .unwrap_or(1.0) as f32;
    let gamma_op = 1.0 / gamma_in;

    let mut ch_indices = Vec::new();
    let mut mins = Vec::new();
    let mut maxs = Vec::new();
    let mut colors = Vec::new();

    if let Some(arr) = val.get("channels").and_then(|v| v.as_array()) {
        for item in arr {
            let visible = item
                .get("visible")
                .and_then(|v| v.as_bool())
                .unwrap_or(true);
            if !visible {
                continue;
            }
            let Some(idx) = item
                .get("index")
                .and_then(|v| v.as_u64())
                .and_then(|n| u32::try_from(n).ok())
            else {
                continue;
            };
            if idx >= size_c {
                continue;
            }
            let lo = item
                .get("min")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .unwrap_or(0.0) as f32;
            let hi = item
                .get("max")
                .and_then(|v| v.as_f64())
                .filter(|v| v.is_finite())
                .unwrap_or(255.0) as f32;
            let rgb = parse_color_value(item.get("color"));
            ch_indices.push(idx);
            mins.push(lo);
            maxs.push(hi);
            colors.push(if grayscale { 0x00FF_FFFF } else { rgb });
        }
    } else {
        let live = slide.live.read();
        for ch in &live.channels {
            if ch.visible && (ch.index as u32) < size_c {
                ch_indices.push(ch.index as u32);
                mins.push(ch.min as f32);
                maxs.push(ch.max as f32);
                colors.push(if grayscale {
                    0x00FF_FFFF
                } else {
                    (ch.color as u32) & 0x00FF_FFFF
                });
            }
        }
    }

    if ch_indices.is_empty() && size_c > 0 {
        let live = slide.live.read();
        if let Some(c0) = live.channels.first() {
            ch_indices.push(c0.index as u32);
            mins.push(c0.min as f32);
            maxs.push(c0.max as f32);
            colors.push(if grayscale {
                0x00FF_FFFF
            } else {
                (c0.color as u32) & 0x00FF_FFFF
            });
        } else {
            ch_indices.push(0);
            mins.push(0.0);
            maxs.push(255.0);
            colors.push(0x00FF_FFFF);
        }
    }

    DisplayOverride {
        ch_indices,
        mins,
        maxs,
        colors,
        invert,
        gamma_op,
    }
}

fn parse_color_value(v: Option<&Value>) -> u32 {
    match v {
        Some(Value::String(s)) => u32::from_str_radix(s.trim().trim_start_matches('#'), 16)
            .unwrap_or(0x00FF_FFFF)
            & 0x00FF_FFFF,
        Some(Value::Number(n)) => n
            .as_i64()
            .map(|i| (i as u32) & 0x00FF_FFFF)
            .unwrap_or(0x00FF_FFFF),
        _ => 0x00FF_FFFF,
    }
}

fn parse_region_bounds(slide: &OpenedSlide, val: &Value) -> (u32, u32, u32, u32) {
    let meta = slide.meta();
    let full_w = meta.width.max(1);
    let full_h = meta.height.max(1);
    if let Some(arr) = val.get("region").and_then(|v| v.as_array()) {
        if arr.len() == 4 {
            let x = arr[0]
                .as_f64()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .floor()
                .clamp(0.0, (full_w - 1) as f64) as u32;
            let y = arr[1]
                .as_f64()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                .floor()
                .clamp(0.0, (full_h - 1) as f64) as u32;
            let w = arr[2]
                .as_f64()
                .filter(|v| v.is_finite())
                .unwrap_or(full_w as f64)
                .round()
                .clamp(1.0, (full_w - x).max(1) as f64) as u32;
            let h = arr[3]
                .as_f64()
                .filter(|v| v.is_finite())
                .unwrap_or(full_h as f64)
                .round()
                .clamp(1.0, (full_h - y).max(1) as f64) as u32;
            return (x, y, w, h);
        }
    }
    (0, 0, full_w, full_h)
}

fn pick_pyramid_level(slide: &OpenedSlide, target_ds: f64) -> usize {
    let levels = &slide.meta().levels;
    let mut best = 0usize;
    for (i, lvl) in levels.iter().enumerate() {
        if lvl.downsample <= target_ds * 1.05 {
            best = i;
        }
    }
    best
}

fn export_composited_snapshot_png(
    state: &AppState,
    slide: &OpenedSlide,
    val: &Value,
    prefix: &str,
    default_max_dim: u32,
) -> Result<ExportOutcome, String> {
    let meta = slide.meta();
    let (rx, ry, rw, rh) = parse_region_bounds(slide, val);
    let z = val
        .get("z")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0)
        .min(meta.size_z.saturating_sub(1));
    let t = val
        .get("t")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0)
        .min(meta.size_t.saturating_sub(1));

    let max_dim = val
        .get("max_dim")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(default_max_dim)
        .clamp(64, MAX_SNAPSHOT_DIM);

    let req_ds = val
        .get("downsample")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or_else(|| (rw.max(rh) as f64 / max_dim as f64).max(1.0));
    let min_ds = (rw.max(rh) as f64 / max_dim as f64).max(1.0);
    let eff_ds = req_ds.max(min_ds);

    let out_w = ((rw as f64) / eff_ds).round().clamp(1.0, max_dim as f64) as u32;
    let out_h = ((rh as f64) / eff_ds).round().clamp(1.0, max_dim as f64) as u32;
    let lvl_idx = pick_pyramid_level(slide, eff_ds);
    let lvl = meta
        .levels
        .get(lvl_idx)
        .ok_or_else(|| "Slide has no pyramid levels".to_string())?;

    let lx = ((rx as f64) / lvl.downsample)
        .floor()
        .clamp(0.0, lvl.width.saturating_sub(1) as f64) as u32;
    let ly = ((ry as f64) / lvl.downsample)
        .floor()
        .clamp(0.0, lvl.height.saturating_sub(1) as f64) as u32;
    let lw = ((rw as f64) / lvl.downsample)
        .round()
        .clamp(1.0, lvl.width.saturating_sub(lx).max(1) as f64) as u32;
    let lh = ((rh as f64) / lvl.downsample)
        .round()
        .clamp(1.0, lvl.height.saturating_sub(ly).max(1) as f64) as u32;

    let disp = parse_display_override(slide, val);
    let mut argb = vec![0xFF00_0000u32; (out_w as usize) * (out_h as usize)];
    state.slides.composite_region_foreground(
        slide,
        lvl_idx,
        lx,
        ly,
        lw,
        lh,
        z,
        t,
        &disp.ch_indices,
        &disp.mins,
        &disp.maxs,
        &disp.colors,
        disp.invert,
        disp.gamma_op,
        out_w,
        out_h,
        false,
        &mut argb,
    )?;

    let png = encode_argb_to_png_rgb8(out_w, out_h, &argb);
    let path = unique_export_path(&state.data_dir, prefix, &slide.entry.name, "png")?;
    fs::write(&path, &png).map_err(|e| format!("Failed to write snapshot PNG: {e}"))?;

    Ok(ExportOutcome {
        path,
        width: out_w,
        height: out_h,
        channels: 3,
        downsample: (rw as f64) / (out_w.max(1) as f64),
        format: "png",
    })
}

fn export_region_imagej_tiff(
    state: &AppState,
    slide: &OpenedSlide,
    val: &Value,
) -> Result<ExportOutcome, String> {
    let tiff = slide.tiff()?;
    let tmeta = tiff.meta();
    let meta = slide.meta();
    let (rx, ry, rw, rh) = parse_region_bounds(slide, val);
    let z = val
        .get("z")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0)
        .min(meta.size_z.saturating_sub(1));
    let t = val
        .get("t")
        .and_then(|v| v.as_u64())
        .and_then(|n| u32::try_from(n).ok())
        .unwrap_or(0)
        .min(meta.size_t.saturating_sub(1));

    let req_ds = val
        .get("downsample")
        .and_then(|v| v.as_f64())
        .filter(|v| v.is_finite() && *v >= 1.0)
        .unwrap_or(1.0);

    // Determine channels to include: explicit `raw_channels` array or all channels (or RGB [0,1,2]).
    let channels: Vec<u32> = if tmeta.is_rgb && tmeta.size_c >= 3 {
        vec![0, 1, 2]
    } else if let Some(arr) = val.get("raw_channels").and_then(|v| v.as_array()) {
        let mut chs: Vec<u32> = arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
            .filter(|&c| c < tmeta.size_c)
            .collect();
        if chs.is_empty() {
            (0..tmeta.size_c).collect()
        } else {
            chs.sort_unstable();
            chs.dedup();
            chs
        }
    } else {
        (0..tmeta.size_c).collect()
    };

    if channels.is_empty() {
        return Err("Slide has no image channels to export.".into());
    }

    let out_bps_bytes: usize = match tmeta.pixel_type_code {
        PIXEL_UINT8 => 1,
        PIXEL_UINT16 => 2,
        _ => 4,
    };

    // Choose the finest pyramid level that satisfies both `downsample >= req_ds` and the safe
    // output dimension / RAM caps.
    let mut chosen_level = pick_pyramid_level(slide, req_ds);
    let mut chosen_box = None;
    for lvl_idx in chosen_level..meta.levels.len() {
        let lvl = &meta.levels[lvl_idx];
        let lx = ((rx as f64) / lvl.downsample)
            .floor()
            .clamp(0.0, lvl.width.saturating_sub(1) as f64) as u32;
        let ly = ((ry as f64) / lvl.downsample)
            .floor()
            .clamp(0.0, lvl.height.saturating_sub(1) as f64) as u32;
        let lw = ((rw as f64) / lvl.downsample)
            .round()
            .clamp(1.0, lvl.width.saturating_sub(lx).max(1) as f64) as u32;
        let lh = ((rh as f64) / lvl.downsample)
            .round()
            .clamp(1.0, lvl.height.saturating_sub(ly).max(1) as f64) as u32;
        let total_bytes = (lw as usize)
            .saturating_mul(lh as usize)
            .saturating_mul(channels.len())
            .saturating_mul(out_bps_bytes);
        if lw <= MAX_REGION_DIM && lh <= MAX_REGION_DIM && total_bytes <= MAX_REGION_BYTES {
            chosen_level = lvl_idx;
            chosen_box = Some((lx, ly, lw, lh, lvl.downsample));
            break;
        }
    }

    let Some((lx, ly, lw, lh, lvl_ds)) = chosen_box else {
        // Region is still larger than the coarsest pyramid level cap -> fall back to composited PNG
        // scaled safely to MAX_SNAPSHOT_DIM.
        return export_composited_snapshot_png(state, slide, val, "region", MAX_SNAPSHOT_DIM);
    };

    let src_bps = tmeta.bytes_per_sample as usize;
    let src_plane_bytes = (lw as usize) * (lh as usize) * src_bps;
    let mut raw = vec![0u8; src_plane_bytes * channels.len()];
    tiff.read_level_region(chosen_level, lx, ly, lw, lh, z, t, &channels, &mut raw)?;

    let px_w_um = meta.pixel_width_microns.map(|u| u * lvl_ds);
    let px_h_um = meta.pixel_height_microns.map(|u| u * lvl_ds);

    let tiff_bytes = if tmeta.is_rgb
        && tmeta.pixel_type_code == PIXEL_UINT8
        && channels.as_slice() == [0, 1, 2]
    {
        let n_pix = (lw as usize) * (lh as usize);
        let mut rgb = Vec::with_capacity(n_pix * 3);
        let r_plane = &raw[0..n_pix];
        let g_plane = &raw[n_pix..n_pix * 2];
        let b_plane = &raw[n_pix * 2..n_pix * 3];
        for i in 0..n_pix {
            rgb.push(r_plane[i]);
            rgb.push(g_plane[i]);
            rgb.push(b_plane[i]);
        }
        encode_imagej_tiff_rgb8(lw, lh, &rgb, px_w_um, px_h_um)
    } else {
        let (bits_per_sample, sample_format, planes_le) =
            normalize_planes_to_tiff_le(&raw, src_plane_bytes, channels.len(), tmeta.pixel_type_code);
        let plane_refs: Vec<&[u8]> = planes_le.iter().map(Vec::as_slice).collect();
        encode_imagej_tiff_multichannel(
            lw,
            lh,
            bits_per_sample,
            sample_format,
            &plane_refs,
            px_w_um,
            px_h_um,
        )
    };

    let path = unique_export_path(&state.data_dir, "region", &slide.entry.name, "tif")?;
    fs::write(&path, &tiff_bytes).map_err(|e| format!("Failed to write ImageJ TIFF: {e}"))?;

    Ok(ExportOutcome {
        path,
        width: lw,
        height: lh,
        channels: channels.len() as u32,
        downsample: lvl_ds,
        format: "tiff",
    })
}

fn normalize_planes_to_tiff_le(
    raw: &[u8],
    src_plane_bytes: usize,
    n_channels: usize,
    pixel_type_code: u32,
) -> (u16, u16, Vec<Vec<u8>>) {
    let mut planes = Vec::with_capacity(n_channels);
    match pixel_type_code {
        PIXEL_UINT8 => {
            for c in 0..n_channels {
                planes.push(raw[c * src_plane_bytes..(c + 1) * src_plane_bytes].to_vec());
            }
            (8, 1, planes)
        }
        PIXEL_UINT16 => {
            for c in 0..n_channels {
                let src = &raw[c * src_plane_bytes..(c + 1) * src_plane_bytes];
                let mut dst = Vec::with_capacity(src.len());
                for ch in src.chunks_exact(2) {
                    let v = u16::from_ne_bytes([ch[0], ch[1]]);
                    dst.extend_from_slice(&v.to_le_bytes());
                }
                planes.push(dst);
            }
            (16, 1, planes)
        }
        PIXEL_FLOAT32 => {
            for c in 0..n_channels {
                let src = &raw[c * src_plane_bytes..(c + 1) * src_plane_bytes];
                let mut dst = Vec::with_capacity(src.len());
                for ch in src.chunks_exact(4) {
                    let v = f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]);
                    dst.extend_from_slice(&v.to_le_bytes());
                }
                planes.push(dst);
            }
            (32, 3, planes)
        }
        other => {
            for c in 0..n_channels {
                let src = &raw[c * src_plane_bytes..(c + 1) * src_plane_bytes];
                let mut dst = Vec::new();
                match other {
                    PIXEL_FLOAT16 => {
                        for ch in src.chunks_exact(2) {
                            let v = f16_bits_to_f32(u16::from_ne_bytes([ch[0], ch[1]]));
                            dst.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_INT8 => {
                        for &b in src {
                            dst.extend_from_slice(&((b as i8) as f32).to_le_bytes());
                        }
                    }
                    PIXEL_INT16 => {
                        for ch in src.chunks_exact(2) {
                            let v = i16::from_ne_bytes([ch[0], ch[1]]) as f32;
                            dst.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_UINT32 => {
                        for ch in src.chunks_exact(4) {
                            let v = u32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32;
                            dst.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_INT32 => {
                        for ch in src.chunks_exact(4) {
                            let v = i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32;
                            dst.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    PIXEL_FLOAT64 => {
                        for ch in src.chunks_exact(8) {
                            let v = f64::from_ne_bytes([
                                ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                            ]) as f32;
                            dst.extend_from_slice(&v.to_le_bytes());
                        }
                    }
                    _ => {
                        dst.extend_from_slice(src);
                    }
                }
                planes.push(dst);
            }
            (32, 3, planes)
        }
    }
}

// ============================================================================
// Pure-Rust Baseline ImageJ TIFF Writer (Little-Endian, Uncompressed)
// ============================================================================

struct TiffEntry {
    tag: u16,
    typ: u16,
    count: u32,
    val_or_off: u32,
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn um_per_px_to_rational(um_per_px: f64) -> (u32, u32) {
    let den = 1_000_000u32;
    let px_per_um = if um_per_px.is_finite() && um_per_px > 0.0 {
        1.0 / um_per_px
    } else {
        1.0
    };
    let num = (px_per_um * (den as f64))
        .round()
        .clamp(1.0, u32::MAX as f64) as u32;
    (num, den)
}

fn write_tiff_ifd(
    out: &mut Vec<u8>,
    entries: &[TiffEntry],
    next_ifd_offset: u32,
) {
    push_u16(out, entries.len() as u16);
    for e in entries {
        push_u16(out, e.tag);
        push_u16(out, e.typ);
        push_u32(out, e.count);
        push_u32(out, e.val_or_off);
    }
    push_u32(out, next_ifd_offset);
}

fn encode_imagej_tiff_rgb8(
    width: u32,
    height: u32,
    rgb: &[u8],
    px_w_um: Option<f64>,
    px_h_um: Option<f64>,
) -> Vec<u8> {
    let has_cal = px_w_um.is_some() && px_h_um.is_some();
    let desc = if has_cal {
        "ImageJ=1.54\nunit=um\n\0"
    } else {
        "ImageJ=1.54\n\0"
    };
    let desc_bytes = desc.as_bytes();

    // Layout: Header(8) | IFD | BPS[3](6) | XRes(8) | YRes(8) | Desc | Pixels
    let mut out = Vec::with_capacity(256 + rgb.len());
    out.extend_from_slice(b"II");
    push_u16(&mut out, 42);
    push_u32(&mut out, 8); // first IFD offset

    let entry_count = if has_cal { 13usize } else { 10usize };
    let ifd_size = 2 + entry_count * 12 + 4;
    let bps_off = (8 + ifd_size) as u32;
    let xres_off = bps_off + 6;
    let yres_off = xres_off + 8;
    let desc_off = if has_cal { yres_off + 8 } else { bps_off + 6 };
    let pixel_off = desc_off + desc_bytes.len() as u32;

    let mut entries = vec![
        TiffEntry { tag: 256, typ: 4, count: 1, val_or_off: width },
        TiffEntry { tag: 257, typ: 4, count: 1, val_or_off: height },
        TiffEntry { tag: 258, typ: 3, count: 3, val_or_off: bps_off },
        TiffEntry { tag: 259, typ: 3, count: 1, val_or_off: 1 },
        TiffEntry { tag: 262, typ: 3, count: 1, val_or_off: 2 },
        TiffEntry { tag: 270, typ: 2, count: desc_bytes.len() as u32, val_or_off: desc_off },
        TiffEntry { tag: 273, typ: 4, count: 1, val_or_off: pixel_off },
        TiffEntry { tag: 277, typ: 3, count: 1, val_or_off: 3 },
        TiffEntry { tag: 278, typ: 4, count: 1, val_or_off: height },
        TiffEntry { tag: 279, typ: 4, count: 1, val_or_off: rgb.len() as u32 },
    ];
    if has_cal {
        entries.push(TiffEntry { tag: 282, typ: 5, count: 1, val_or_off: xres_off });
        entries.push(TiffEntry { tag: 283, typ: 5, count: 1, val_or_off: yres_off });
        entries.push(TiffEntry { tag: 296, typ: 3, count: 1, val_or_off: 1 });
    }
    write_tiff_ifd(&mut out, &entries, 0);

    push_u16(&mut out, 8);
    push_u16(&mut out, 8);
    push_u16(&mut out, 8);
    if has_cal {
        let (xn, xd) = um_per_px_to_rational(px_w_um.unwrap_or(1.0));
        let (yn, yd) = um_per_px_to_rational(px_h_um.unwrap_or(1.0));
        push_u32(&mut out, xn);
        push_u32(&mut out, xd);
        push_u32(&mut out, yn);
        push_u32(&mut out, yd);
    }
    out.extend_from_slice(desc_bytes);
    out.extend_from_slice(rgb);
    out
}

fn encode_imagej_tiff_multichannel(
    width: u32,
    height: u32,
    bits_per_sample: u16,
    sample_format: u16,
    planes: &[&[u8]],
    px_w_um: Option<f64>,
    px_h_um: Option<f64>,
) -> Vec<u8> {
    let n = planes.len().max(1);
    let has_cal = px_w_um.is_some() && px_h_um.is_some();
    let desc = if has_cal {
        format!(
            "ImageJ=1.54\nimages={n}\nchannels={n}\nslices=1\nframes=1\nhyperstack=true\nmode=composite\nunit=um\n\0"
        )
    } else {
        format!(
            "ImageJ=1.54\nimages={n}\nchannels={n}\nslices=1\nframes=1\nhyperstack=true\nmode=composite\n\0"
        )
    };
    let desc_bytes = desc.as_bytes();

    // Layout: Header(8) | Shared extra (XRes + YRes + Desc) | For each plane: IFD + Pixel strip
    let mut out = Vec::with_capacity(
        512 + planes.iter().map(|p| p.len()).sum::<usize>(),
    );
    out.extend_from_slice(b"II");
    push_u16(&mut out, 42);

    let xres_off = 8u32;
    let yres_off = 16u32;
    let desc_off = if has_cal { 24u32 } else { 8u32 };
    let desc_pad = (desc_bytes.len() % 2) as u32;
    let first_ifd_off = desc_off + desc_bytes.len() as u32 + desc_pad;
    push_u32(&mut out, first_ifd_off);

    if has_cal {
        let (xn, xd) = um_per_px_to_rational(px_w_um.unwrap_or(1.0));
        let (yn, yd) = um_per_px_to_rational(px_h_um.unwrap_or(1.0));
        push_u32(&mut out, xn);
        push_u32(&mut out, xd);
        push_u32(&mut out, yn);
        push_u32(&mut out, yd);
    }
    out.extend_from_slice(desc_bytes);
    if desc_pad == 1 {
        out.push(0);
    }

    for (idx, plane) in planes.iter().enumerate() {
        let include_desc = idx == 0;
        let entry_count = 10 + usize::from(include_desc) + if has_cal { 3 } else { 0 };
        let ifd_size = (2 + entry_count * 12 + 4) as u32;
        let cur_ifd_off = out.len() as u32;
        let pixel_off = cur_ifd_off + ifd_size;
        let strip_pad = (plane.len() % 2) as u32;
        let next_ifd_off = if idx + 1 < planes.len() {
            pixel_off + plane.len() as u32 + strip_pad
        } else {
            0
        };

        let mut entries = Vec::with_capacity(entry_count);
        entries.push(TiffEntry { tag: 256, typ: 4, count: 1, val_or_off: width });
        entries.push(TiffEntry { tag: 257, typ: 4, count: 1, val_or_off: height });
        entries.push(TiffEntry { tag: 258, typ: 3, count: 1, val_or_off: bits_per_sample as u32 });
        entries.push(TiffEntry { tag: 259, typ: 3, count: 1, val_or_off: 1 });
        entries.push(TiffEntry { tag: 262, typ: 3, count: 1, val_or_off: 1 });
        if include_desc {
            entries.push(TiffEntry {
                tag: 270,
                typ: 2,
                count: desc_bytes.len() as u32,
                val_or_off: desc_off,
            });
        }
        entries.push(TiffEntry { tag: 273, typ: 4, count: 1, val_or_off: pixel_off });
        entries.push(TiffEntry { tag: 277, typ: 3, count: 1, val_or_off: 1 });
        entries.push(TiffEntry { tag: 278, typ: 4, count: 1, val_or_off: height });
        entries.push(TiffEntry { tag: 279, typ: 4, count: 1, val_or_off: plane.len() as u32 });
        if has_cal {
            entries.push(TiffEntry { tag: 282, typ: 5, count: 1, val_or_off: xres_off });
            entries.push(TiffEntry { tag: 283, typ: 5, count: 1, val_or_off: yres_off });
            entries.push(TiffEntry { tag: 296, typ: 3, count: 1, val_or_off: 1 });
        }
        entries.push(TiffEntry { tag: 339, typ: 3, count: 1, val_or_off: sample_format as u32 });

        write_tiff_ifd(&mut out, &entries, next_ifd_off);
        out.extend_from_slice(plane);
        if strip_pad == 1 && idx + 1 < planes.len() {
            out.push(0);
        }
    }

    out
}

fn resolve_slide_from_body(state: &AppState, val: &Value) -> Result<std::sync::Arc<OpenedSlide>, String> {
    let idx = val
        .get("slide_index")
        .and_then(|v| v.as_u64())
        .and_then(|n| usize::try_from(n).ok())
        .unwrap_or(0);
    state.slides.get_or_open_slide(idx)
}

fn handle_imagej_send_region(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let launch = val.get("launch").and_then(|v| v.as_bool()).unwrap_or(true);
    let format = val
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or("tiff")
        .trim();
    if !matches!(format, "tiff" | "png") {
        return ApiResponse::err_json("400 Bad Request", "Invalid format: expected 'tiff' or 'png'");
    }

    let cfg = load_config(&state.data_dir);
    let ij = if launch {
        match discover_imagej(&cfg) {
            Some(found) => Some(found),
            None => {
                return ApiResponse::json(
                    "404 Not Found",
                    &json!({
                        "error": "ImageJ / Fiji is not installed or configured.",
                        "code": "imagej_not_found",
                    }),
                );
            }
        }
    } else {
        discover_imagej(&cfg)
    };

    let slide = match resolve_slide_from_body(state, &val) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("404 Not Found", e),
    };

    let outcome = if format == "png" {
        export_composited_snapshot_png(state, &slide, &val, "region", MAX_SNAPSHOT_DIM)
    } else {
        export_region_imagej_tiff(state, &slide, &val)
    };
    let outcome = match outcome {
        Ok(o) => o,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };

    let mut launched_exe: Option<String> = None;
    if launch {
        if let Some(ref found) = ij {
            let custom_plugins = cfg.imagej_plugins_dir.as_deref().map(PathBuf::from);
            let spec = match build_imagej_launch_spec(
                &found.validated.path,
                custom_plugins.as_deref(),
                found.validated.default_plugins_dir.as_deref(),
                Some(&outcome.path),
                None,
                cfg!(target_os = "macos"),
            ) {
                Ok(s) => s,
                Err(e) => return ApiResponse::err_json("400 Bad Request", e),
            };
            if let Err(e) = spawn_launch_spec(&spec) {
                return ApiResponse::err_json("500 Internal Server Error", e);
            }
            launched_exe = Some(found.validated.path.to_string_lossy().into_owned());
        }
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "export_path": outcome.path.to_string_lossy(),
        "width": outcome.width,
        "height": outcome.height,
        "channels": outcome.channels,
        "downsample": outcome.downsample,
        "format": outcome.format,
        "launched": launched_exe.is_some(),
        "executable": launched_exe,
    }))
}

fn handle_imagej_send_snapshot(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let launch = val.get("launch").and_then(|v| v.as_bool()).unwrap_or(true);
    let cfg = load_config(&state.data_dir);

    let ij = if launch {
        match discover_imagej(&cfg) {
            Some(found) => Some(found),
            None => {
                return ApiResponse::json(
                    "404 Not Found",
                    &json!({
                        "error": "ImageJ / Fiji is not installed or configured.",
                        "code": "imagej_not_found",
                    }),
                );
            }
        }
    } else {
        discover_imagej(&cfg)
    };

    let slide = match resolve_slide_from_body(state, &val) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("404 Not Found", e),
    };

    let outcome = match export_composited_snapshot_png(
        state,
        &slide,
        &val,
        "snapshot",
        DEFAULT_SNAPSHOT_DIM,
    ) {
        Ok(o) => o,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };

    let mut launched_exe: Option<String> = None;
    if launch {
        if let Some(ref found) = ij {
            let custom_plugins = cfg.imagej_plugins_dir.as_deref().map(PathBuf::from);
            let spec = match build_imagej_launch_spec(
                &found.validated.path,
                custom_plugins.as_deref(),
                found.validated.default_plugins_dir.as_deref(),
                Some(&outcome.path),
                None,
                cfg!(target_os = "macos"),
            ) {
                Ok(s) => s,
                Err(e) => return ApiResponse::err_json("400 Bad Request", e),
            };
            if let Err(e) = spawn_launch_spec(&spec) {
                return ApiResponse::err_json("500 Internal Server Error", e);
            }
            launched_exe = Some(found.validated.path.to_string_lossy().into_owned());
        }
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "export_path": outcome.path.to_string_lossy(),
        "width": outcome.width,
        "height": outcome.height,
        "channels": outcome.channels,
        "downsample": outcome.downsample,
        "format": outcome.format,
        "launched": launched_exe.is_some(),
        "executable": launched_exe,
    }))
}

fn handle_imagej_pick_macro(state: &AppState) -> ApiResponse {
    let cfg = load_config(&state.data_dir);
    let start_dir = cfg
        .approved_macros
        .first()
        .and_then(|p| Path::new(p).parent().map(Path::to_path_buf))
        .or_else(|| {
            discover_imagej(&cfg).and_then(|ij| {
                let p = ij.validated.path.join("macros");
                if p.is_dir() {
                    Some(p)
                } else {
                    ij.validated
                        .path
                        .parent()
                        .map(|par| par.join("macros"))
                        .filter(|d| d.is_dir())
                }
            })
        });

    let chosen = match run_native_picker(state, PickerKind::MacroFile, start_dir) {
        Ok(Some(p)) => p,
        Ok(None) => return ApiResponse::ok_json(&json!({ "ok": true, "cancelled": true })),
        Err(e) => return ApiResponse::err_json("409 Conflict", e),
    };

    let canon = match validate_macro_file_path(&chosen) {
        Ok(c) => c,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    let (preview, size_bytes) = match read_macro_preview(&canon) {
        Ok(pair) => pair,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    let path_str = canon.to_string_lossy().into_owned();
    let name = canon
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&path_str)
        .to_string();

    if let Err(e) = update_config(&state.data_dir, |c| {
        c.approved_macros.retain(|p| p != &path_str);
        c.approved_macros.insert(0, path_str.clone());
        c.approved_macros.truncate(MAX_APPROVED_MACROS);
    }) {
        return ApiResponse::err_json("500 Internal Server Error", e);
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "cancelled": false,
        "macro": {
            "path": path_str,
            "name": name,
            "size_bytes": size_bytes,
            "preview": preview,
        },
        "status": build_status_json(state),
    }))
}

fn handle_imagej_macro_preview(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let Some(req_macro) = val
        .get("macro_path")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ApiResponse::err_json("400 Bad Request", "Missing `macro_path` field.");
    };
    let macro_canon = match validate_macro_file_path(Path::new(req_macro)) {
        Ok(c) => c,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    let macro_canon_str = macro_canon.to_string_lossy().into_owned();
    let cfg = load_config(&state.data_dir);
    let is_approved = cfg.approved_macros.iter().any(|saved| {
        launcher_path(saved)
            .map(|c| c == macro_canon)
            .unwrap_or(saved == &macro_canon_str)
    });
    if !is_approved {
        return ApiResponse::err_json(
            "403 Forbidden",
            "Macro must be selected via the native file picker before previewing.",
        );
    }
    let (preview, size_bytes) = match read_macro_preview(&macro_canon) {
        Ok(pair) => pair,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    let name = macro_canon
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(&macro_canon_str)
        .to_string();
    ApiResponse::ok_json(&json!({
        "ok": true,
        "macro": {
            "path": macro_canon_str,
            "name": name,
            "size_bytes": size_bytes,
            "preview": preview,
        },
    }))
}

fn handle_imagej_run_macro(state: &AppState, body: &[u8]) -> ApiResponse {
    let val = serde_json::from_slice::<Value>(body).unwrap_or(Value::Null);
    let Some(req_macro) = val
        .get("macro_path")
        .and_then(|v| v.as_str())
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return ApiResponse::err_json("400 Bad Request", "Select an ImageJ macro file first.");
    };

    let cfg = load_config(&state.data_dir);
    let Some(ij) = discover_imagej(&cfg) else {
        return ApiResponse::json(
            "404 Not Found",
            &json!({
                "error": "ImageJ / Fiji is not installed or configured.",
                "code": "imagej_not_found",
            }),
        );
    };

    let macro_canon = match validate_macro_file_path(Path::new(req_macro)) {
        Ok(c) => c,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    let macro_canon_str = macro_canon.to_string_lossy().into_owned();

    // Enforce user-selected approval: macro must have been picked via the native picker.
    let is_approved = cfg.approved_macros.iter().any(|saved| {
        launcher_path(saved)
            .map(|c| c == macro_canon)
            .unwrap_or(saved == &macro_canon_str)
    });
    if !is_approved {
        return ApiResponse::err_json(
            "403 Forbidden",
            "Macro must be selected via the native file picker before running.",
        );
    }

    let include_image = val
        .get("include_image")
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let export_format = val
        .get("format")
        .and_then(|v| v.as_str())
        .unwrap_or("tiff")
        .trim();

    let exported: Option<ExportOutcome> = if include_image {
        let slide = match resolve_slide_from_body(state, &val) {
            Ok(s) => s,
            Err(e) => return ApiResponse::err_json("404 Not Found", e),
        };
        let res = if export_format == "png" {
            export_composited_snapshot_png(state, &slide, &val, "macro", DEFAULT_SNAPSHOT_DIM)
        } else {
            export_region_imagej_tiff(state, &slide, &val)
        };
        match res {
            Ok(o) => Some(o),
            Err(e) => return ApiResponse::err_json("400 Bad Request", e),
        }
    } else {
        None
    };

    let custom_plugins = cfg.imagej_plugins_dir.as_deref().map(PathBuf::from);
    let spec = match build_imagej_launch_spec(
        &ij.validated.path,
        custom_plugins.as_deref(),
        ij.validated.default_plugins_dir.as_deref(),
        exported.as_ref().map(|e| e.path.as_path()),
        Some(&macro_canon),
        cfg!(target_os = "macos"),
    ) {
        Ok(s) => s,
        Err(e) => return ApiResponse::err_json("400 Bad Request", e),
    };
    if let Err(e) = spawn_launch_spec(&spec) {
        return ApiResponse::err_json("500 Internal Server Error", e);
    }

    ApiResponse::ok_json(&json!({
        "ok": true,
        "executable": ij.validated.path.to_string_lossy(),
        "macro_path": macro_canon_str,
        "export_path": exported.as_ref().map(|e| e.path.to_string_lossy().into_owned()),
    }))
}

// ============================================================================
// Focused Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bundle::Bundle;
    use crate::project::ProjectEntry;
    use crate::slides::SlideManager;
    use crate::webview::WindowHandle;
    use std::collections::BTreeMap;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn temp_test_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = std::env::temp_dir().join(format!(
            "qupath_ext_{tag}_{}_{}",
            std::process::id(),
            nanos
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn make_test_state(data_dir: PathBuf) -> AppState {
        AppState {
            bundle: Bundle::from_directory(PathBuf::new()),
            slides: Arc::new(SlideManager::new(data_dir.clone())),
            data_dir,
            token: "test-token".into(),
            port: 0,
            headless: true,
            shutdown: AtomicBool::new(false),
            window: WindowHandle::new(),
        }
    }

    fn create_fake_classic_windows(root: &Path) -> PathBuf {
        let dir = root.join("QuPath-0.7.0-classic");
        fs::create_dir_all(dir.join("app")).unwrap();
        fs::create_dir_all(dir.join("runtime/bin/server")).unwrap();
        let exe = dir.join("QuPath-0.7.0.exe");
        fs::write(&exe, b"MZ-fake-classic").unwrap();
        fs::write(dir.join("app/qupath-app-0.7.0.jar"), b"PK").unwrap();
        fs::write(dir.join("runtime/bin/server/jvm.dll"), b"MZ").unwrap();
        exe
    }

    fn create_fake_rust_windows_alias(root: &Path) -> (PathBuf, PathBuf) {
        let dir = root.join("QuPath-Rust");
        fs::create_dir_all(&dir).unwrap();
        let rust_exe = dir.join("QuPath-Rust.exe");
        let alias_exe = dir.join("QuPath-0.7.0.exe");
        fs::write(&rust_exe, b"MZ-rust").unwrap();
        fs::write(&alias_exe, b"MZ-rust-alias").unwrap();
        (rust_exe, alias_exe)
    }

    fn create_fake_classic_macos(root: &Path) -> PathBuf {
        let app = root.join("QuPath-0.6.0.app");
        fs::create_dir_all(app.join("Contents/MacOS")).unwrap();
        fs::create_dir_all(app.join("Contents/app")).unwrap();
        fs::create_dir_all(app.join("Contents/runtime/Contents/Home/bin")).unwrap();
        fs::write(app.join("Contents/MacOS/QuPath"), b"#!/bin/sh").unwrap();
        fs::write(app.join("Contents/app/qupath-app-0.6.0.jar"), b"PK").unwrap();
        fs::write(app.join("Contents/runtime/Contents/Home/bin/java"), b"bin").unwrap();
        app
    }

    fn create_fake_fiji_macos(root: &Path) -> PathBuf {
        let app = root.join("Fiji.app");
        fs::create_dir_all(app.join("Contents/MacOS")).unwrap();
        fs::create_dir_all(app.join("jars")).unwrap();
        fs::create_dir_all(app.join("plugins")).unwrap();
        fs::write(app.join("Contents/MacOS/fiji-macos-arm64"), b"bin").unwrap();
        fs::write(app.join("jars/ij-1.54p.jar"), b"PK").unwrap();
        fs::write(app.join("jars/fiji-lib-2.1.jar"), b"PK").unwrap();
        app
    }

    fn create_fake_imagej_windows(root: &Path) -> PathBuf {
        let dir = root.join("Fiji.app");
        fs::create_dir_all(dir.join("jars")).unwrap();
        fs::create_dir_all(dir.join("plugins")).unwrap();
        let exe = dir.join("fiji-windows-x64.exe");
        fs::write(&exe, b"MZ").unwrap();
        fs::write(dir.join("jars/ij-1.54p.jar"), b"PK").unwrap();
        exe
    }

    #[test]
    fn classic_validation_rejects_rust_alias_and_generic_executables() {
        let root = temp_test_dir("classic_val");
        let (rust_exe, alias_exe) = create_fake_rust_windows_alias(&root);

        // Must reject both QuPath-Rust.exe AND the QuPath-0.7.0.exe alias in QuPath-Rust's folder!
        assert!(validate_classic_qupath_path_with_self(&rust_exe, Some(&rust_exe)).is_err());
        assert!(validate_classic_qupath_path_with_self(&alias_exe, Some(&rust_exe)).is_err());

        // Must reject a generic Windows executable (never generic launcher)
        let cmd_exe = root.join("cmd.exe");
        fs::write(&cmd_exe, b"MZ").unwrap();
        assert!(validate_classic_qupath_path_with_self(&cmd_exe, None).is_err());

        // Must reject QuPath-Rust.app even if it pretends to be a .app bundle
        let rust_app = root.join("QuPath-Rust.app");
        fs::create_dir_all(rust_app.join("Contents/MacOS")).unwrap();
        fs::write(rust_app.join("Contents/MacOS/qupath-desktop"), b"bin").unwrap();
        assert!(validate_classic_qupath_path_with_self(&rust_app, None).is_err());

        // Must accept genuine Classic Java QuPath on Windows and macOS
        let classic_win = create_fake_classic_windows(&root);
        let v_win = validate_classic_qupath_path_with_self(&classic_win, Some(&rust_exe))
            .expect("classic windows accepted");
        assert_eq!(v_win.version_hint.as_deref(), Some("0.7.0"));

        let classic_mac = create_fake_classic_macos(&root);
        let v_mac = validate_classic_qupath_path_with_self(&classic_mac, None)
            .expect("classic macOS accepted");
        assert_eq!(v_mac.version_hint.as_deref(), Some("0.6.0"));

        // Selecting inner binary inside macOS bundle normalizes up to .app
        let inner_bin = classic_mac.join("Contents/MacOS/QuPath");
        let v_inner = validate_classic_qupath_path_with_self(&inner_bin, None)
            .expect("inner macOS binary normalized");
        assert_eq!(v_inner.path, launcher_path(&classic_mac).unwrap());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn imagej_validation_accepts_fiji_and_rejects_arbitrary_binaries() {
        let root = temp_test_dir("ij_val");
        let fiji_mac = create_fake_fiji_macos(&root);
        let v_mac = validate_imagej_path(&fiji_mac).expect("Fiji.app accepted");
        assert_eq!(v_mac.kind, "fiji");
        assert!(v_mac.default_plugins_dir.is_some());

        let fiji_win = create_fake_imagej_windows(&root);
        let v_win = validate_imagej_path(&fiji_win).expect("fiji-windows-x64.exe accepted");
        assert_eq!(v_win.kind, "fiji");

        // Arbitrary executable must be rejected
        let rogue = root.join("powershell.exe");
        fs::write(&rogue, b"MZ").unwrap();
        assert!(validate_imagej_path(&rogue).is_err());

        // Fake ImageJ.exe without ij.jar must be rejected
        let fake_ij = root.join("ImageJ.exe");
        fs::write(&fake_ij, b"MZ").unwrap();
        assert!(validate_imagej_path(&fake_ij).is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn launch_specs_never_use_shell_and_block_flag_injection() {
        let root = temp_test_dir("launch_spec");
        let classic_mac = create_fake_classic_macos(&root);
        let proj = root.join("study/project.qpproj");
        fs::create_dir_all(proj.parent().unwrap()).unwrap();
        fs::write(&proj, b"{}").unwrap();

        let target = ClassicProjectTarget {
            path: proj.clone(),
            is_standalone: false,
            slide_name: Some("Slide_01.ome.tif".into()),
        };
        let spec_mac = build_classic_launch_spec(&classic_mac, Some(&target), true).unwrap();
        assert_eq!(spec_mac.program, PathBuf::from("/usr/bin/open"));
        assert_eq!(
            spec_mac.args,
            vec![
                "-n",
                "-a",
                classic_mac.to_str().unwrap(),
                "--args",
                "-p",
                proj.to_str().unwrap(),
                "-i",
                "Slide_01.ome.tif",
            ]
        );

        // Slide name starting with '-' is safely ignored (cannot inject CLI flags!)
        let malicious_slide = ClassicProjectTarget {
            path: proj.clone(),
            is_standalone: false,
            slide_name: Some("--cmd=evil".into()),
        };
        let spec_safe = build_classic_launch_spec(&classic_mac, Some(&malicious_slide), true).unwrap();
        assert!(!spec_safe.args.iter().any(|a| a.contains("evil")));

        // Standalone slide uses `-i`, never `-p`
        let standalone = ClassicProjectTarget {
            path: root.join("slide.ome.tif"),
            is_standalone: true,
            slide_name: None,
        };
        let spec_win = build_classic_launch_spec(&root.join("QuPath.exe"), Some(&standalone), false).unwrap();
        assert_eq!(spec_win.args[0], "-i");

        // ImageJ macro launch on macOS uses `-n -a <app> --args <img?> -macro <macro>`
        let fiji_mac = create_fake_fiji_macos(&root);
        let img = root.join("export.tif");
        let mac_file = root.join("measure.ijm");
        let ij_spec = build_imagej_launch_spec(
            &fiji_mac,
            None,
            None,
            Some(&img),
            Some(&mac_file),
            true,
        )
        .unwrap();
        assert_eq!(ij_spec.program, PathBuf::from("/usr/bin/open"));
        assert_eq!(ij_spec.args[0], "-n");
        assert!(ij_spec.args.contains(&"-macro".to_string()));

        // Control chars rejected
        assert!(build_imagej_launch_spec(
            &fiji_mac,
            None,
            None,
            Some(Path::new("/tmp/bad\nname.tif")),
            None,
            true,
        )
        .is_err());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn route_handling_enforces_headless_picker_and_unapproved_macros() {
        let root = temp_test_dir("routes");
        let state = make_test_state(root.clone());

        // Route normalization handles full /api/extensions/... and short names
        assert_eq!(normalize_route("/api/extensions/status?x=1"), "status");
        assert_eq!(normalize_route("extensions/imagej/launch"), "imagej/launch");
        assert_eq!(normalize_route("open-classic"), "open-classic");

        // Status endpoint works cleanly
        let resp = handle(&state, "/api/extensions/status", b"");
        assert_eq!(resp.status, "200 OK");
        let v: Value = serde_json::from_slice(&resp.body).unwrap();
        assert_eq!(v["native_picker_available"], false);
        assert!(v["setup_hints"]["classic_url"].as_str().is_some());

        // Picker in headless mode returns 409 instead of blocking
        let pick = handle(&state, "pick-app", br#"{"target":"classic_qupath"}"#);
        assert_eq!(pick.status, "409 Conflict");

        // Unapproved macro is rejected with 403 Forbidden (even when ImageJ is configured)
        let fiji = create_fake_fiji_macos(&root);
        update_config(&root, |c| {
            c.imagej_path = Some(fiji.to_string_lossy().into_owned());
        })
        .unwrap();
        let unapproved = root.join("unpicked.ijm");
        fs::write(&unapproved, b"print('hi');").unwrap();
        let run_resp = handle(
            &state,
            "imagej/run-macro",
            serde_json::to_vec(&json!({ "macro_path": unapproved.to_string_lossy() }))
                .unwrap()
                .as_slice(),
        );
        assert_eq!(run_resp.status, "403 Forbidden");

        // Unapproved macro preview is also rejected with 403 Forbidden
        let prev_resp = handle(
            &state,
            "imagej/macro-preview",
            serde_json::to_vec(&json!({ "macro_path": unapproved.to_string_lossy() }))
                .unwrap()
                .as_slice(),
        );
        assert_eq!(prev_resp.status, "403 Forbidden");

        // Clearing configured imagej path succeeds and removes configured_path
        let clr = handle(&state, "clear-app", br#"{"target":"imagej"}"#);
        assert_eq!(clr.status, "200 OK");
        let clr_val: Value = serde_json::from_slice(&clr.body).unwrap();
        assert!(clr_val["status"]["imagej"]["configured_path"].is_null());

        // Unknown route returns 404
        let nf = handle(&state, "nonexistent", b"");
        assert_eq!(nf.status, "404 Not Found");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn open_classic_respects_missing_project_and_unsaved_state() {
        let root = temp_test_dir("classic_dirty");
        let state = make_test_state(root.clone());
        let classic = create_fake_classic_macos(&root);
        update_config(&root, |c| {
            c.classic_qupath_path = Some(classic.to_string_lossy().into_owned());
        })
        .unwrap();

        // No open project -> 400 Bad Request
        let no_proj = handle(&state, "open-classic", br#"{"mode":"groovy"}"#);
        assert_eq!(no_proj.status, "400 Bad Request");

        // Set a fake open project pointing to a nonexistent file -> 400
        let proj = LoadedProject {
            name: "Demo".into(),
            path: root.join("missing.qpproj").to_string_lossy().into_owned(),
            dir: root.to_string_lossy().into_owned(),
            is_standalone: false,
            legacy_tiff_hash: None,
            entries: vec![ProjectEntry {
                index: 0,
                id: "1".into(),
                name: "s1.tif".into(),
                image_path: root.join("s1.tif").to_string_lossy().into_owned(),
                series: 0,
                qpdata_path: None,
                has_qpdata: false,
                metadata: BTreeMap::new(),
                channel_names: vec![],
                expected_width: None,
                expected_height: None,
            }],
            classifiers: vec![],
            classes: vec![],
        };
        state.slides.set_project(proj);
        let missing_disk = handle(&state, "open-classic", br#"{"mode":"project"}"#);
        assert_eq!(missing_disk.status, "400 Bad Request");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn imagej_tiff_writer_produces_valid_calibrated_headers_and_ifd_chain() {
        // 1. RGB8 TIFF
        let rgb = vec![10u8, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120];
        let bytes = encode_imagej_tiff_rgb8(2, 2, &rgb, Some(0.5), Some(0.5));
        assert_eq!(&bytes[0..4], b"II\x2a\x00");
        let ifd0 = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let count = u16::from_le_bytes(bytes[ifd0..ifd0 + 2].try_into().unwrap()) as usize;
        assert_eq!(count, 13);
        let mut prev_tag = 0u16;
        for i in 0..count {
            let off = ifd0 + 2 + i * 12;
            let tag = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap());
            assert!(tag > prev_tag, "TIFF tags must be strictly ascending");
            prev_tag = tag;
        }
        assert!(bytes.ends_with(&rgb));

        // 2. 2-channel 16-bit ImageJ hyperstack TIFF
        let ch0: Vec<u8> = [100u16, 200, 300, 400]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let ch1: Vec<u8> = [500u16, 600, 700, 800]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        let stack = encode_imagej_tiff_multichannel(
            2,
            2,
            16,
            1,
            &[&ch0, &ch1],
            Some(0.25),
            Some(0.25),
        );
        assert_eq!(&stack[0..4], b"II\x2a\x00");
        let ifd0_off = u32::from_le_bytes(stack[4..8].try_into().unwrap()) as usize;
        assert_eq!(ifd0_off % 2, 0, "IFD 0 must be word-aligned");
        let n0 = u16::from_le_bytes(stack[ifd0_off..ifd0_off + 2].try_into().unwrap()) as usize;
        let next_ifd_pos = ifd0_off + 2 + n0 * 12;
        let ifd1_off =
            u32::from_le_bytes(stack[next_ifd_pos..next_ifd_pos + 4].try_into().unwrap()) as usize;
        assert!(ifd1_off > ifd0_off);
        assert_eq!(ifd1_off % 2, 0, "IFD 1 must be word-aligned");
        let n1 = u16::from_le_bytes(stack[ifd1_off..ifd1_off + 2].try_into().unwrap()) as usize;
        let end_next_pos = ifd1_off + 2 + n1 * 12;
        let ifd2_off =
            u32::from_le_bytes(stack[end_next_pos..end_next_pos + 4].try_into().unwrap());
        assert_eq!(ifd2_off, 0);
        assert!(String::from_utf8_lossy(&stack).contains("channels=2"));
    }
}
