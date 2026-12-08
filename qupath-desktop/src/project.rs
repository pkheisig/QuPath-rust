// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! QuPath project (`.qpproj` v0.5–v0.7) parser, cross-platform URI resolver (macOS/Windows/UNC),
//! standalone TIFF/OME-TIFF opener, classifier enumeration, recent project persistence, and
//! Classic JavaFX QuPath launcher.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectEntry {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub image_path: String,
    pub series: usize,
    pub qpdata_path: Option<String>,
    pub has_qpdata: bool,
    pub metadata: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClassifierEntry {
    pub name: String,
    pub path: String,
    pub kind: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ProjectClass {
    pub name: String,
    pub color: i32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LoadedProject {
    pub name: String,
    pub path: String,
    pub dir: String,
    pub is_standalone: bool,
    pub entries: Vec<ProjectEntry>,
    pub classifiers: Vec<ClassifierEntry>,
    pub classes: Vec<ProjectClass>,
}

/// Default application data directory for desktop state (recent projects, display prefs, webview profile).
pub fn default_app_data_dir() -> PathBuf {
    if let Ok(custom) = std::env::var("QUPATH_DESKTOP_DATA_DIR") {
        let trimmed = custom.trim();
        if !trimmed.is_empty() {
            return PathBuf::from(trimmed);
        }
    }
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.is_empty() {
                return PathBuf::from(local).join("QuPath-Rust").join("desktop");
            }
        }
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home)
                    .join("Library")
                    .join("Application Support")
                    .join("QuPath-Rust");
            }
        }
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_DATA_HOME") {
            if !xdg.is_empty() {
                return PathBuf::from(xdg).join("qupath-rust");
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return PathBuf::from(home).join(".local/share/qupath-rust");
            }
        }
    }
    std::env::temp_dir().join("qupath-rust-desktop")
}

/// Percent-decode a URI path string cleanly (handling UTF-8 sequences such as `%20` and accented characters).
pub fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

/// Resolve a QuPath `serverBuilder.uri` string (`file:///...`, `file://server/share/...` UNC,
/// `file:/C:/...`, or relative path) against the project directory across macOS and Windows.
pub fn resolve_qupath_uri(raw_uri: &str, project_dir: &Path) -> PathBuf {
    let trimmed = raw_uri.trim();
    // Strip optional query/fragment that Bio-Formats sometimes appends (e.g. `?series=0`)
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);

    if let Some(after_scheme) = strip_file_scheme(no_query) {
        let decoded = percent_decode(after_scheme);
        return resolve_file_uri_body(&decoded);
    }

    let decoded = percent_decode(no_query);
    let p = PathBuf::from(&decoded);
    if p.is_absolute() {
        p
    } else {
        project_dir.join(p)
    }
}

fn strip_file_scheme(s: &str) -> Option<&str> {
    if s.len() >= 5 && s[..5].eq_ignore_ascii_case("file:") {
        Some(&s[5..])
    } else {
        None
    }
}

fn resolve_file_uri_body(decoded: &str) -> PathBuf {
    // Patterns seen in QuPath v0.5-v0.7 across macOS, Linux, and Windows:
    // 1. file://///server/share/path or file:////server/share/path (Java URI UNC)
    // 2. file://server/share/path (standard RFC 8089 UNC)
    // 3. file:///C:/dir/slide.ome.tif or file:/C:/dir/slide.ome.tif (Windows drive)
    // 4. file:///Users/alice/slide.ome.tif or file:/Users/alice/slide.ome.tif (Unix)
    if let Some(rest) = decoded.strip_prefix("////") {
        let unc = rest.trim_start_matches('/');
        if cfg!(windows) {
            return PathBuf::from(format!(r"\\{}", unc.replace('/', "\\")));
        } else {
            return PathBuf::from(format!("//{unc}"));
        }
    }
    if let Some(rest) = decoded.strip_prefix("///") {
        // Either Windows drive `C:/...` or Unix root `/...`
        let b = rest.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return PathBuf::from(if cfg!(windows) {
                rest.replace('/', "\\")
            } else {
                rest.to_string()
            });
        }
        return PathBuf::from(format!("/{rest}"));
    }
    if let Some(rest) = decoded.strip_prefix("//") {
        // Host + path: either `localhost/path` or UNC `server/share/path`
        if let Some(after_local) = rest
            .strip_prefix("localhost/")
            .or_else(|| rest.strip_prefix("LOCALHOST/"))
        {
            let b = after_local.as_bytes();
            if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
                return PathBuf::from(if cfg!(windows) {
                    after_local.replace('/', "\\")
                } else {
                    after_local.to_string()
                });
            }
            return PathBuf::from(format!("/{after_local}"));
        }
        if cfg!(windows) {
            return PathBuf::from(format!(r"\\{}", rest.replace('/', "\\")));
        } else {
            return PathBuf::from(format!("//{rest}"));
        }
    }
    if let Some(rest) = decoded.strip_prefix('/') {
        let b = rest.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return PathBuf::from(if cfg!(windows) {
                rest.replace('/', "\\")
            } else {
                rest.to_string()
            });
        }
        return PathBuf::from(decoded);
    }
    PathBuf::from(decoded)
}

/// Extract the primary image URI and optional Bio-Formats series index from a QuPath `serverBuilder` JSON.
fn extract_uri_and_series(builder: &Value) -> (Option<String>, usize) {
    let mut series = 0usize;
    // Check Bio-Formats args array: `["--series", "2"]`
    if let Some(args) = builder.get("args").and_then(|v| v.as_array()) {
        for pair in args.windows(2) {
            if pair[0].as_str() == Some("--series") {
                if let Some(n) = pair[1].as_str().and_then(|s| s.parse::<usize>().ok()) {
                    series = n;
                }
            }
        }
    }
    if let Some(uri) = builder.get("uri").and_then(|v| v.as_str()) {
        return (Some(uri.to_string()), series);
    }
    // Wrapped server builders (RotatedImageServer, TransformImageServer, etc.) store inner `builder`
    if let Some(inner) = builder.get("builder") {
        let (u, s) = extract_uri_and_series(inner);
        if u.is_some() {
            return (u, if s != 0 { s } else { series });
        }
    }
    if let Some(builders) = builder.get("builders").and_then(|v| v.as_array()) {
        for b in builders {
            let (u, s) = extract_uri_and_series(b);
            if u.is_some() {
                return (u, if s != 0 { s } else { series });
            }
        }
    }
    (None, series)
}

fn detect_classifier_kind(path: &Path) -> String {
    let Ok(bytes) = fs::read(path) else {
        return "unknown".into();
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return "unknown".into();
    };
    let ty = val
        .get("object_classifier_type")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if ty.contains("Composite") || val.get("classifiers").is_some() {
        "composite".into()
    } else if ty.contains("Simple")
        || val
            .get("function")
            .and_then(|f| f.get("threshold"))
            .is_some()
    {
        "threshold".into()
    } else if ty.contains("OpenCV")
        || val
            .get("classifier")
            .and_then(|c| c.get("statmodel"))
            .is_some()
        || val.get("statmodel").is_some()
        || val.get("trees").is_some()
    {
        "rtrees".into()
    } else {
        "unknown".into()
    }
}

fn enumerate_classifiers(project_dir: &Path) -> Vec<ClassifierEntry> {
    let dir = project_dir.join("classifiers").join("object_classifiers");
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let is_json = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"));
        if !is_json {
            continue;
        }
        let name = p
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("classifier")
            .to_string();
        let kind = detect_classifier_kind(&p);
        out.push(ClassifierEntry {
            name,
            path: p.to_string_lossy().into_owned(),
            kind,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn load_project_classes(project_dir: &Path) -> Vec<ProjectClass> {
    let path = project_dir.join("classifiers").join("classes.json");
    let Ok(bytes) = fs::read(&path) else {
        return default_qupath_classes();
    };
    let Ok(val) = serde_json::from_slice::<Value>(&bytes) else {
        return default_qupath_classes();
    };
    let arr = val
        .get("pathClasses")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array());
    let Some(items) = arr else {
        return default_qupath_classes();
    };
    let mut out = Vec::new();
    for item in items {
        if let Some(name) = item.get("name").and_then(|v| v.as_str()) {
            let color = parse_qupath_color_json(item.get("color"));
            out.push(ProjectClass {
                name: name.to_string(),
                color,
            });
        }
    }
    if out.is_empty() {
        default_qupath_classes()
    } else {
        out
    }
}

pub fn parse_qupath_color_json(val: Option<&Value>) -> i32 {
    let Some(v) = val else {
        return -1;
    };
    if let Some(n) = v.as_i64() {
        return n as i32;
    }
    if let Some(arr) = v.as_array() {
        if arr.len() >= 3 {
            let r = arr[0].as_i64().unwrap_or(200).clamp(0, 255) as u32;
            let g = arr[1].as_i64().unwrap_or(200).clamp(0, 255) as u32;
            let b = arr[2].as_i64().unwrap_or(200).clamp(0, 255) as u32;
            return (0xFF00_0000u32 | (r << 16) | (g << 8) | b) as i32;
        }
    }
    -1
}

fn default_qupath_classes() -> Vec<ProjectClass> {
    vec![
        ProjectClass { name: "Tumor".into(), color: 0xFFC80000u32 as i32 },
        ProjectClass { name: "Stroma".into(), color: 0xFF96C896u32 as i32 },
        ProjectClass { name: "Immune cells".into(), color: 0xFFA05AA0u32 as i32 },
        ProjectClass { name: "Necrosis".into(), color: 0xFF323232u32 as i32 },
        ProjectClass { name: "Other".into(), color: 0xFFC8C800u32 as i32 },
        ProjectClass { name: "Region*".into(), color: 0xFF0000B4u32 as i32 },
        ProjectClass { name: "Ignore*".into(), color: 0xFFB4B4B4u32 as i32 },
        ProjectClass { name: "Positive".into(), color: 0xFFC83232u32 as i32 },
        ProjectClass { name: "Negative".into(), color: 0xFF5A5AF0u32 as i32 },
        ProjectClass { name: "Tissue".into(), color: 0xFF32B464u32 as i32 },
    ]
}

/// Locate a `.qpproj` file inside a project directory (preferring `project.qpproj`, otherwise
/// choosing the most recently modified `*.qpproj` file, tie-breaking lexicographically).
pub fn find_qpproj_in_dir(dir: &Path) -> Option<PathBuf> {
    if !dir.is_dir() {
        return None;
    }
    let default_proj = dir.join("project.qpproj");
    if default_proj.is_file() {
        return Some(default_proj);
    }
    let rd = fs::read_dir(dir).ok()?;
    let mut candidates: Vec<(std::time::SystemTime, String, PathBuf)> = Vec::new();
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let is_qpproj = p
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("qpproj"));
        if !is_qpproj {
            continue;
        }
        let mtime = ent
            .metadata()
            .and_then(|m| m.modified())
            .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
        let name = p
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        candidates.push((mtime, name, p));
    }
    candidates.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
    candidates.into_iter().next().map(|(_, _, p)| p)
}

/// Choose the most appropriate project or slide path from a list of OS-dropped file paths.
pub fn select_dropped_path(paths: &[PathBuf]) -> Option<PathBuf> {
    let is_ext = |p: &Path, exts: &[&str]| -> bool {
        p.extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| exts.iter().any(|want| e.eq_ignore_ascii_case(want)))
    };
    // 1. Direct .qpproj file
    if let Some(p) = paths.iter().find(|p| p.is_file() && is_ext(p, &["qpproj"])) {
        return Some(p.clone());
    }
    // 2. Folder containing any .qpproj file
    for p in paths {
        if let Some(proj) = find_qpproj_in_dir(p) {
            return Some(proj);
        }
    }
    // 3. Standalone TIFF / OME-TIFF slide
    if let Some(p) = paths
        .iter()
        .find(|p| p.is_file() && is_ext(p, &["tif", "tiff", "svs", "ndpi", "qptiff"]))
    {
        return Some(p.clone());
    }
    // 4. First existing path
    paths.iter().find(|p| p.exists()).cloned()
}

/// Open either a QuPath `.qpproj` project file (or folder containing any `*.qpproj`)
/// OR a standalone `.ome.tif` / `.tif` / `.tiff` slide image directly.
pub fn open_project_or_slide(input_path: &Path) -> Result<LoadedProject, String> {
    let resolved_input = if input_path.is_dir() {
        find_qpproj_in_dir(input_path).ok_or_else(|| {
            format!(
                "No .qpproj file found in folder: {}",
                input_path.display()
            )
        })?
    } else {
        input_path.to_path_buf()
    };

    if !resolved_input.exists() {
        return Err(format!("Path does not exist: {}", resolved_input.display()));
    }

    let ext = resolved_input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "qpproj" {
        open_qpproj(&resolved_input)
    } else {
        open_standalone_slide(&resolved_input)
    }
}

fn open_qpproj(qpproj_path: &Path) -> Result<LoadedProject, String> {
    let raw = fs::read(qpproj_path)
        .map_err(|e| format!("Failed to read {}: {e}", qpproj_path.display()))?;
    let val: Value = serde_json::from_slice(&raw)
        .map_err(|e| format!("Invalid .qpproj JSON in {}: {e}", qpproj_path.display()))?;

    let project_dir = qpproj_path
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let proj_name = project_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("QuPath Project")
        .to_string();

    let images = val
        .get("images")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "Missing `images` array in project.qpproj".to_string())?;

    let mut entries = Vec::with_capacity(images.len());
    for (idx, item) in images.iter().enumerate() {
        let entry_id = if let Some(n) = item.get("entryID").and_then(|v| v.as_i64()) {
            n.to_string()
        } else if let Some(s) = item.get("entryID").and_then(|v| v.as_str()) {
            s.to_string()
        } else {
            (idx + 1).to_string()
        };

        let server_builder = item.get("serverBuilder").unwrap_or(&Value::Null);
        let (uri_opt, series) = extract_uri_and_series(server_builder);
        let image_path = match uri_opt {
            Some(uri) => resolve_qupath_uri(&uri, &project_dir)
                .to_string_lossy()
                .into_owned(),
            None => String::new(),
        };

        let image_name = item
            .get("imageName")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(ToString::to_string)
            .unwrap_or_else(|| {
                Path::new(&image_path)
                    .file_name()
                    .and_then(|s| s.to_str())
                    .map(ToString::to_string)
                    .unwrap_or_else(|| format!("Image {entry_id}"))
            });

        let mut metadata = BTreeMap::new();
        if let Some(meta_obj) = item.get("metadata").and_then(|v| v.as_object()) {
            for (k, v) in meta_obj {
                let s = match v {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                metadata.insert(k.clone(), s);
            }
        }

        let qpdata_candidate = project_dir.join("data").join(&entry_id).join("data.qpdata");
        let has_qpdata = qpdata_candidate.is_file();

        entries.push(ProjectEntry {
            index: idx,
            id: entry_id,
            name: image_name,
            image_path,
            series,
            qpdata_path: Some(qpdata_candidate.to_string_lossy().into_owned()),
            has_qpdata,
            metadata,
        });
    }

    let classifiers = enumerate_classifiers(&project_dir);
    let classes = load_project_classes(&project_dir);

    Ok(LoadedProject {
        name: proj_name,
        path: qpproj_path.to_string_lossy().into_owned(),
        dir: project_dir.to_string_lossy().into_owned(),
        is_standalone: false,
        entries,
        classifiers,
        classes,
    })
}

fn open_standalone_slide(image_path: &Path) -> Result<LoadedProject, String> {
    let canonical = fs::canonicalize(image_path).unwrap_or_else(|_| image_path.to_path_buf());
    let dir = canonical
        .parent()
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();
    let name = canonical
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("Slide")
        .to_string();

    // Check if a sibling `<stem>.qpdata` exists
    let sibling_qpdata = canonical.with_extension("qpdata");
    let has_qpdata = sibling_qpdata.is_file();

    let entry = ProjectEntry {
        index: 0,
        id: "1".into(),
        name: name.clone(),
        image_path: canonical.to_string_lossy().into_owned(),
        series: 0,
        qpdata_path: Some(sibling_qpdata.to_string_lossy().into_owned()),
        has_qpdata,
        metadata: BTreeMap::new(),
    };

    Ok(LoadedProject {
        name,
        path: canonical.to_string_lossy().into_owned(),
        dir: dir.to_string_lossy().into_owned(),
        is_standalone: true,
        entries: vec![entry],
        classifiers: Vec::new(),
        classes: default_qupath_classes(),
    })
}

// ============================================================================
// Recent projects persistence
// ============================================================================

const MAX_RECENT_PROJECTS: usize = 12;

pub fn load_recent_projects(data_dir: &Path) -> Vec<String> {
    let path = data_dir.join("recent-projects.json");
    let Ok(bytes) = fs::read(&path) else {
        return Vec::new();
    };
    serde_json::from_slice::<Vec<String>>(&bytes).unwrap_or_default()
}

pub fn record_recent_project(data_dir: &Path, project_path: &str) -> Vec<String> {
    let mut list = load_recent_projects(data_dir);
    list.retain(|p| p != project_path);
    list.insert(0, project_path.to_string());
    list.truncate(MAX_RECENT_PROJECTS);
    let _ = fs::create_dir_all(data_dir);
    let path = data_dir.join("recent-projects.json");
    if let Ok(json) = serde_json::to_vec_pretty(&list) {
        let _ = fs::write(&path, json);
    }
    list
}

// ============================================================================
// Bundled Classic JavaFX QuPath discovery & launch
// ============================================================================

pub fn find_classic_qupath() -> Option<PathBuf> {
    if let Ok(env_path) = std::env::var("QUPATH_CLASSIC_PATH") {
        let p = PathBuf::from(env_path.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let candidates = [
                dir.join("QuPath.exe"),
                dir.join("QuPath-classic.exe"),
                dir.join("classic").join("QuPath.exe"),
                dir.join("QuPath.app"),
                dir.join("QuPath-Classic.app"),
                dir.join("QuPath"),
            ];
            for c in candidates {
                if c.exists() {
                    return Some(c);
                }
            }
        }
    }
    None
}

pub fn launch_classic_qupath(project_path: Option<&str>) -> Result<PathBuf, String> {
    let classic = find_classic_qupath()
        .ok_or_else(|| "Bundled Classic QuPath executable not found".to_string())?;
    #[cfg(target_os = "macos")]
    if classic.extension().and_then(|e| e.to_str()) == Some("app") {
        let mut cmd = std::process::Command::new("open");
        cmd.arg("-a").arg(&classic);
        if let Some(p) = project_path {
            cmd.arg("--args").arg("-p").arg(p);
        }
        cmd.spawn()
            .map_err(|e| format!("Failed to launch {}: {e}", classic.display()))?;
        return Ok(classic);
    }

    let mut cmd = std::process::Command::new(&classic);
    if let Some(p) = project_path {
        cmd.arg("-p").arg(p);
    }
    cmd.spawn()
        .map_err(|e| format!("Failed to launch {}: {e}", classic.display()))?;
    Ok(classic)
}
