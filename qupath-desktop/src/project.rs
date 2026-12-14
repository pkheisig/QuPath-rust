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
    #[serde(default)]
    pub channel_names: Vec<String>,
    #[serde(default)]
    pub expected_width: Option<u32>,
    #[serde(default)]
    pub expected_height: Option<u32>,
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
    pub(crate) legacy_tiff_hash: Option<String>,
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
/// `file:/C:/...`, `{$PROJECT_DIR}/...`, or relative path) against the project directory across
/// macOS and Windows.
pub fn resolve_qupath_uri(raw_uri: &str, project_dir: &Path) -> PathBuf {
    let trimmed = raw_uri.trim();
    // Strip optional query/fragment that Bio-Formats sometimes appends (e.g. `?series=0`)
    let no_frag = trimmed.split('#').next().unwrap_or(trimmed);
    let no_query = no_frag.split('?').next().unwrap_or(no_frag);

    // Handle QuPath portable `{$PROJECT_DIR}` placeholder (both raw and inside `file:` URI)
    let proj_dir_str = project_dir.to_string_lossy();
    let expanded_cow = if no_query.contains("{$PROJECT_DIR}") || no_query.contains("%7B$PROJECT_DIR%7D") {
        let decoded_all = percent_decode(no_query);
        let stripped = strip_file_scheme(&decoded_all).unwrap_or(&decoded_all);
        let stripped = stripped.trim_start_matches('/');
        if let Some(after) = stripped.strip_prefix("{$PROJECT_DIR}") {
            let rel = after.trim_start_matches(['/', '\\']);
            let joined = if rel.is_empty() {
                project_dir.to_path_buf()
            } else if cfg!(windows) {
                project_dir.join(rel.replace('/', "\\"))
            } else {
                project_dir.join(rel.replace('\\', "/"))
            };
            return joined;
        }
        std::borrow::Cow::Owned(decoded_all.replace("{$PROJECT_DIR}", &proj_dir_str))
    } else {
        std::borrow::Cow::Borrowed(no_query)
    };
    let effective = expanded_cow.as_ref();

    if let Some(after_scheme) = strip_file_scheme(effective) {
        let decoded = percent_decode(after_scheme);
        return resolve_file_uri_body(&decoded);
    }

    let decoded = percent_decode(effective);
    let p = PathBuf::from(&decoded);
    if p.is_absolute() {
        p
    } else {
        project_dir.join(p)
    }
}

/// Split a Windows (`Z:\a\b`), UNC (`\\server\share\a\b`), or Unix (`/a/b`) path into its
/// normalized root prefix and relative path segments so we can rebase moved or cross-drive
/// QuPath projects cleanly across Windows/macOS/UNC mounts.
#[derive(Clone, Debug, PartialEq, Eq)]
struct SplitPath {
    root: String,
    segments: Vec<String>,
    use_backslash: bool,
}

fn split_any_path(raw: &str) -> Option<SplitPath> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let use_backslash = s.contains('\\') || (s.len() >= 2 && s.as_bytes()[1] == b':');
    // UNC: `\\server\share\...` or `//server/share/...`
    if let Some(rest) = s.strip_prefix(r"\\").or_else(|| s.strip_prefix("//")) {
        let mut parts = rest
            .split(['\\', '/'])
            .filter(|p| !p.is_empty())
            .map(ToString::to_string);
        let server = parts.next()?;
        let share = parts.next()?;
        let root = if use_backslash || cfg!(windows) {
            format!(r"\\{server}\{share}")
        } else {
            format!("//{server}/{share}")
        };
        return Some(SplitPath {
            root,
            segments: parts.collect(),
            use_backslash: use_backslash || cfg!(windows),
        });
    }
    // Windows drive letter: `Z:\...` or `Z:/...`
    let b = s.as_bytes();
    if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
        let root = format!("{}:", (b[0] as char).to_ascii_uppercase());
        let rest = &s[2..];
        let segments = rest
            .split(['\\', '/'])
            .filter(|p| !p.is_empty())
            .map(ToString::to_string)
            .collect();
        return Some(SplitPath {
            root,
            segments,
            use_backslash: true,
        });
    }
    // Unix absolute: `/...`
    if s.starts_with('/') {
        let segments = s[1..]
            .split('/')
            .filter(|p| !p.is_empty())
            .map(ToString::to_string)
            .collect();
        return Some(SplitPath {
            root: "/".into(),
            segments,
            use_backslash: false,
        });
    }
    None
}

#[derive(Clone, Debug)]
pub(crate) struct UriRebase {
    old_root: String,
    old_prefix: Vec<String>,
    new_root: String,
    new_prefix: Vec<String>,
    new_use_backslash: bool,
}

impl UriRebase {
    /// Derive a prefix rebase rule by comparing the project directory recorded in the `.qpproj`
    /// top-level `uri` (e.g. `Z:\Studies\...`) against the actual opened directory (e.g.
    /// `\\vumc.nl\afd$\Oncologie\deGruijl\Studies\...`).
    pub(crate) fn derive(recorded_dir: &str, actual_dir: &str) -> Option<Self> {
        let rec = split_any_path(recorded_dir)?;
        let act = split_any_path(actual_dir)?;
        // Match trailing directory components from the right (case-insensitively).
        let mut common = 0usize;
        while common < rec.segments.len() && common < act.segments.len() {
            let r = &rec.segments[rec.segments.len() - 1 - common];
            let a = &act.segments[act.segments.len() - 1 - common];
            if r.eq_ignore_ascii_case(a) {
                common += 1;
            } else {
                break;
            }
        }
        if common == 0 {
            return None;
        }
        let old_prefix = rec.segments[..rec.segments.len() - common].to_vec();
        let new_prefix = act.segments[..act.segments.len() - common].to_vec();
        let same_root = rec.root.eq_ignore_ascii_case(&act.root);
        let same_prefix = old_prefix.len() == new_prefix.len()
            && old_prefix
                .iter()
                .zip(new_prefix.iter())
                .all(|(a, b)| a.eq_ignore_ascii_case(b));
        if same_root && same_prefix {
            return None;
        }
        Some(Self {
            old_root: rec.root,
            old_prefix,
            new_root: act.root,
            new_prefix,
            new_use_backslash: act.use_backslash,
        })
    }

    pub(crate) fn old_root_exists(&self) -> bool {
        let p = join_split_path(&self.old_root, &self.old_prefix, self.old_root.ends_with(':') || self.old_root.starts_with(r"\\"));
        Path::new(&p).exists()
    }

    pub(crate) fn apply(&self, path: &str) -> Option<String> {
        let sp = split_any_path(path)?;
        if !sp.root.eq_ignore_ascii_case(&self.old_root) {
            return None;
        }
        if sp.segments.len() < self.old_prefix.len() {
            return None;
        }
        for (a, b) in sp.segments.iter().zip(self.old_prefix.iter()) {
            if !a.eq_ignore_ascii_case(b) {
                return None;
            }
        }
        let mut out_segs = Vec::with_capacity(self.new_prefix.len() + (sp.segments.len() - self.old_prefix.len()));
        out_segs.extend(self.new_prefix.iter().cloned());
        out_segs.extend(sp.segments[self.old_prefix.len()..].iter().cloned());
        Some(join_split_path(&self.new_root, &out_segs, self.new_use_backslash))
    }
}

fn join_split_path(root: &str, segments: &[String], use_backslash: bool) -> String {
    let sep = if use_backslash { "\\" } else { "/" };
    if root == "/" {
        if segments.is_empty() {
            "/".into()
        } else {
            format!("/{}", segments.join("/"))
        }
    } else if segments.is_empty() {
        format!("{root}{sep}")
    } else {
        format!("{root}{sep}{}", segments.join(sep))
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
pub(crate) fn extract_uri_and_series(builder: &Value) -> (Option<String>, usize) {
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
    open_project_or_slide_inner(input_path, None, true)
}

/// Fast project opener for interactive UI: uses a local NVMe project metadata cache keyed by
/// `(qpproj_path, file_len, mtime_nanos)` and skips eager SMB scanning of 20+ `data.qpdata` files
/// and `classifiers/*.json` on the critical path (those are enriched asynchronously immediately after).
pub fn open_project_or_slide_fast(
    input_path: &Path,
    data_dir: &Path,
    defer_metadata_on_miss: bool,
) -> Result<(LoadedProject, bool), String> {
    let resolved_input = resolve_project_input(input_path)?;
    let ext = resolved_input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext != "qpproj" {
        return Ok((open_standalone_slide(&resolved_input)?, false));
    }
    let meta = fs::metadata(&resolved_input)
        .map_err(|e| format!("Failed to stat {}: {e}", resolved_input.display()))?;
    let file_len = meta.len();
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    if let Some(cached) = load_cached_project(data_dir, &resolved_input, file_len, mtime_nanos) {
        // Always schedule background re-enrichment on cache hit so newly added classifiers or
        // `classes.json` edits appear without adding any critical-path SMB latency.
        return Ok((cached, true));
    }
    let proj = open_qpproj(&resolved_input, !defer_metadata_on_miss)?;
    if !defer_metadata_on_miss {
        save_cached_project(data_dir, &resolved_input, file_len, mtime_nanos, &proj);
        return Ok((proj, false));
    }
    Ok((proj, true))
}

/// Enrich a freshly opened project with classifiers, classes, and `has_qpdata` flags in parallel,
/// then persist it to the local NVMe project cache so future opens complete in ~3 ms.
pub fn enrich_and_cache_project(proj: &LoadedProject, data_dir: &Path) -> Option<LoadedProject> {
    if proj.is_standalone {
        return None;
    }
    let qpproj_path = Path::new(&proj.path);
    let project_dir = Path::new(&proj.dir);
    let meta = fs::metadata(qpproj_path).ok()?;
    let file_len = meta.len();
    let mtime_nanos = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0);

    use rayon::prelude::*;
    let classifiers = enumerate_classifiers_parallel(project_dir);
    let classes = load_project_classes(project_dir);
    let mut entries = proj.entries.clone();
    entries.par_iter_mut().for_each(|e| {
        if let Some(ref qp) = e.qpdata_path {
            e.has_qpdata = Path::new(qp).is_file();
        }
    });
    let enriched = LoadedProject {
        name: proj.name.clone(),
        path: proj.path.clone(),
        dir: proj.dir.clone(),
        is_standalone: false,
        legacy_tiff_hash: proj.legacy_tiff_hash.clone(),
        entries,
        classifiers,
        classes,
    };
    // A concurrent first save can replace the project before enrichment starts.
    // Never cache a pending migration under the already-converted file's key.
    if proj.legacy_tiff_hash.is_none() {
        save_cached_project(data_dir, qpproj_path, file_len, mtime_nanos, &enriched);
    }
    Some(enriched)
}

pub fn load_project_classifiers(project_dir: &Path) -> Vec<ClassifierEntry> {
    enumerate_classifiers_parallel(project_dir)
}

pub fn load_project_classes_public(project_dir: &Path) -> Vec<ProjectClass> {
    load_project_classes(project_dir)
}

fn enumerate_classifiers_parallel(project_dir: &Path) -> Vec<ClassifierEntry> {
    use rayon::prelude::*;
    let dir = project_dir.join("classifiers").join("object_classifiers");
    let Ok(rd) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let json_paths: Vec<PathBuf> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("json"))
        })
        .collect();
    let mut out: Vec<ClassifierEntry> = json_paths
        .into_par_iter()
        .filter(|p| p.is_file())
        .map(|p| {
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("classifier")
                .to_string();
            let kind = detect_classifier_kind(&p);
            ClassifierEntry {
                name,
                path: p.to_string_lossy().into_owned(),
                kind,
            }
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

fn project_cache_file(data_dir: &Path, qpproj_path: &Path, file_len: u64, mtime_nanos: u128) -> (String, PathBuf) {
    let key = qupath_rust_core::cache::hash128_hex(&[
        b"proj-v4|",
        qpproj_path.to_string_lossy().as_bytes(),
        &file_len.to_le_bytes(),
        &mtime_nanos.to_le_bytes(),
    ]);
    let path = data_dir.join("project-cache").join(format!("proj_{key}.json"));
    (key, path)
}

fn load_cached_project(
    data_dir: &Path,
    qpproj_path: &Path,
    file_len: u64,
    mtime_nanos: u128,
) -> Option<LoadedProject> {
    let (_, p) = project_cache_file(data_dir, qpproj_path, file_len, mtime_nanos);
    let bytes = fs::read(&p).ok()?;
    let cached = serde_json::from_slice::<LoadedProject>(&bytes).ok()?;
    if cached.path != qpproj_path.to_string_lossy() {
        return None;
    }
    Some(cached)
}

fn save_cached_project(
    data_dir: &Path,
    qpproj_path: &Path,
    file_len: u64,
    mtime_nanos: u128,
    proj: &LoadedProject,
) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static PROJ_CACHE_WRITE_SEQ: AtomicU64 = AtomicU64::new(0);
    let dir = data_dir.join("project-cache");
    let _ = fs::create_dir_all(&dir);
    let (key, p) = project_cache_file(data_dir, qpproj_path, file_len, mtime_nanos);
    let seq = PROJ_CACHE_WRITE_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = dir.join(format!("proj_{key}.{}.{seq}.tmp", std::process::id()));
    if let Ok(bytes) = serde_json::to_vec(proj) {
        if fs::write(&tmp, bytes).is_ok() {
            if fs::rename(&tmp, &p).is_err() {
                let _ = fs::remove_file(&tmp);
            }
        }
    }
}

fn resolve_project_input(input_path: &Path) -> Result<PathBuf, String> {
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
    Ok(resolved_input)
}

fn open_project_or_slide_inner(
    input_path: &Path,
    _data_dir: Option<&Path>,
    eager_scan: bool,
) -> Result<LoadedProject, String> {
    let resolved_input = resolve_project_input(input_path)?;

    let ext = resolved_input
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();

    if ext == "qpproj" {
        open_qpproj(&resolved_input, eager_scan)
    } else {
        open_standalone_slide(&resolved_input)
    }
}

pub(crate) fn open_qpproj(qpproj_path: &Path, eager_scan: bool) -> Result<LoadedProject, String> {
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

    // Derive automatic URI prefix rebasing if the project's recorded top-level `uri` points to
    // a different drive letter or mount root (e.g. `file:/Z:/Studies/...` opened from UNC
    // `\\vumc.nl\afd$\Oncologie\deGruijl\Studies\...` or from macOS `/Volumes/...`).
    let rebase = val
        .get("uri")
        .and_then(|v| v.as_str())
        .and_then(|raw_proj_uri| {
            let resolved_proj_file = resolve_qupath_uri(raw_proj_uri, &project_dir);
            let recorded_dir = resolved_proj_file.parent()?;
            UriRebase::derive(
                &recorded_dir.to_string_lossy(),
                &project_dir.to_string_lossy(),
            )
        });
    // Decide once whether to apply the rebase rule without statting every slide over SMB:
    // - If the recorded root/prefix does not exist locally (e.g. unmapped `Z:\`), rebase immediately.
    // - Otherwise probe entries (up to 8) until we find one that exists in either original or
    //   rebased location (so a single deleted/renamed first slide does not disable rebasing!).
    let mut use_rebase_decided: Option<bool> = rebase.as_ref().and_then(|r| {
        if !r.old_root_exists() {
            Some(true)
        } else {
            None
        }
    });
    let mut rebase_probes = 0usize;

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
        let mut image_path = match uri_opt {
            Some(uri) => resolve_qupath_uri(&uri, &project_dir)
                .to_string_lossy()
                .into_owned(),
            None => String::new(),
        };

        if !image_path.is_empty() {
            if let Some(ref rb) = rebase {
                if let Some(rebased) = rb.apply(&image_path) {
                    let apply_it = match use_rebase_decided {
                        Some(v) => v,
                        None if rebase_probes < 8 => {
                            rebase_probes += 1;
                            let orig_exists = Path::new(&image_path).exists();
                            let rebased_exists = Path::new(&rebased).exists();
                            if !orig_exists && rebased_exists {
                                use_rebase_decided = Some(true);
                                true
                            } else if orig_exists && !rebased_exists {
                                use_rebase_decided = Some(false);
                                false
                            } else {
                                // Both missing (e.g. deleted slide 0) or both present -> keep probing
                                false
                            }
                        }
                        None => false,
                    };
                    if apply_it {
                        image_path = rebased;
                    }
                }
            }
        }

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
        let has_qpdata = if eager_scan {
            qpdata_candidate.is_file()
        } else {
            false
        };

        let sb_meta = server_builder.get("metadata");
        let channel_names: Vec<String> = sb_meta
            .and_then(|m| m.get("channels"))
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .filter_map(|ch| ch.get("name").and_then(|n| n.as_str()).map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();
        let expected_width = sb_meta
            .and_then(|m| m.get("width"))
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0);
        let expected_height = sb_meta
            .and_then(|m| m.get("height"))
            .and_then(|v| v.as_u64())
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0);

        entries.push(ProjectEntry {
            index: idx,
            id: entry_id,
            name: image_name,
            image_path,
            series,
            qpdata_path: Some(qpdata_candidate.to_string_lossy().into_owned()),
            has_qpdata,
            metadata,
            channel_names,
            expected_width,
            expected_height,
        });
    }

    let (classifiers, classes) = if eager_scan {
        (enumerate_classifiers_parallel(&project_dir), load_project_classes(&project_dir))
    } else {
        (Vec::new(), default_qupath_classes())
    };

    Ok(LoadedProject {
        name: proj_name,
        path: qpproj_path.to_string_lossy().into_owned(),
        dir: project_dir.to_string_lossy().into_owned(),
        is_standalone: false,
        legacy_tiff_hash: images.iter().any(|item| crate::portable_tiff::eligible(&item["serverBuilder"]))
            .then(|| crate::updater::sha256_bytes(&raw)),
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
        channel_names: Vec::new(),
        expected_width: None,
        expected_height: None,
    };

    Ok(LoadedProject {
        name,
        path: canonical.to_string_lossy().into_owned(),
        dir: dir.to_string_lossy().into_owned(),
        is_standalone: true,
        legacy_tiff_hash: None,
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn uri_rebase_maps_unmapped_drive_to_unc() {
        let recorded = r"Z:\Studies\studie_ITHACA\11. mIHC\9. FINAL_with cell phenotyping (SAN)\V1 Tumor\Tumor V1 QuPath TissueDetection";
        let actual = r"\\vumc.nl\afd$\Oncologie\deGruijl\Studies\studie_ITHACA\11. mIHC\9. FINAL_with cell phenotyping (SAN)\V1 Tumor\Tumor V1 QuPath TissueDetection";
        let rb = UriRebase::derive(recorded, actual).expect("rebase rule derived");
        let slide = r"Z:\Studies\studie_ITHACA\11. mIHC\5. LN & PT\Tumor V1\E24-000671-I1_Scan1_Stitched.ome.tif";
        let rebased = rb.apply(slide).expect("slide path rebased");
        assert_eq!(
            rebased,
            r"\\vumc.nl\afd$\Oncologie\deGruijl\Studies\studie_ITHACA\11. mIHC\5. LN & PT\Tumor V1\E24-000671-I1_Scan1_Stitched.ome.tif"
        );
    }

    #[test]
    fn uri_rebase_maps_windows_drive_to_macos_mount() {
        let recorded = r"Z:\Studies\studie_ITHACA\ProjectDir";
        let actual = "/Volumes/deGruijl/Studies/studie_ITHACA/ProjectDir";
        let rb = UriRebase::derive(recorded, actual).expect("cross-os rebase");
        let rebased = rb
            .apply(r"Z:\Studies\studie_ITHACA\Slides\slide1.ome.tif")
            .expect("rebased");
        assert_eq!(rebased, "/Volumes/deGruijl/Studies/studie_ITHACA/Slides/slide1.ome.tif");
    }

    #[test]
    fn resolve_qupath_uri_expands_project_dir_placeholder() {
        let proj_dir = Path::new("/tmp/my_project");
        let p = resolve_qupath_uri("file:/{$PROJECT_DIR}/slides/img%201.ome.tif", proj_dir);
        assert_eq!(p, proj_dir.join("slides/img 1.ome.tif"));
    }

    #[test]
    fn concurrent_project_cache_saves_never_cross_contaminate() {
        let base = std::env::temp_dir().join(format!("qupath_proj_cache_race_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let data_dir = base.join("data");
        let proj_a = base.join("a").join("project.qpproj");
        let proj_b = base.join("b").join("project.qpproj");
        fs::create_dir_all(proj_a.parent().unwrap()).unwrap();
        fs::create_dir_all(proj_b.parent().unwrap()).unwrap();
        fs::write(&proj_a, b"{\"version\":\"0.7.0\",\"images\":[]}").unwrap();
        fs::write(&proj_b, b"{\"version\":\"0.7.0\",\"images\":[]}").unwrap();

        let make_proj = |name: &str, p: &Path| LoadedProject {
            name: name.into(),
            path: p.to_string_lossy().into_owned(),
            dir: p.parent().unwrap().to_string_lossy().into_owned(),
            is_standalone: false,
            legacy_tiff_hash: None,
            entries: vec![],
            classifiers: vec![],
            classes: vec![],
        };
        let lp_a = make_proj("ProjectA", &proj_a);
        let lp_b = make_proj("ProjectB", &proj_b);

        let d1 = data_dir.clone();
        let pa1 = proj_a.clone();
        let la1 = lp_a.clone();
        let t1 = std::thread::spawn(move || {
            for _ in 0..40 {
                save_cached_project(&d1, &pa1, 100, 1, &la1);
            }
        });
        let d2 = data_dir.clone();
        let pb1 = proj_b.clone();
        let lb1 = lp_b.clone();
        let t2 = std::thread::spawn(move || {
            for _ in 0..40 {
                save_cached_project(&d2, &pb1, 100, 1, &lb1);
            }
        });
        t1.join().unwrap();
        t2.join().unwrap();

        let got_a = load_cached_project(&data_dir, &proj_a, 100, 1).expect("cached A");
        let got_b = load_cached_project(&data_dir, &proj_b, 100, 1).expect("cached B");
        assert_eq!(got_a.name, "ProjectA");
        assert_eq!(got_a.path, proj_a.to_string_lossy());
        assert_eq!(got_b.name, "ProjectB");
        assert_eq!(got_b.path, proj_b.to_string_lossy());

        // Mismatched path inside cache file must be rejected
        let (_, cache_a) = project_cache_file(&data_dir, &proj_a, 100, 1);
        fs::write(&cache_a, serde_json::to_vec(&lp_b).unwrap()).unwrap();
        assert!(load_cached_project(&data_dir, &proj_a, 100, 1).is_none());
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn uri_rebase_probes_past_missing_first_slide() {
        let base = std::env::temp_dir().join(format!("qupath_rebase_probe_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let old_root = base.join("old_mount");
        let new_root = base.join("new_mount");
        let new_proj_dir = new_root.join("Studies").join("ProjA");
        let new_slides_dir = new_root.join("Studies").join("Slides");
        // Ensure old_root EXISTS so `old_root_exists()` is true (triggering the probe path!)
        fs::create_dir_all(&old_root).unwrap();
        fs::create_dir_all(&new_proj_dir).unwrap();
        fs::create_dir_all(&new_slides_dir).unwrap();

        // Slide 0 is missing from BOTH old and new locations; Slide 1 exists ONLY at new_root!
        let slide1_new = new_slides_dir.join("slide1.ome.tif");
        fs::write(&slide1_new, b"fake").unwrap();

        let recorded_proj_uri = format!(
            "file://{}",
            old_root.join("Studies/ProjA/project.qpproj").to_string_lossy().replace('\\', "/")
        );
        let slide0_uri = format!(
            "file://{}",
            old_root.join("Studies/Slides/deleted0.ome.tif").to_string_lossy().replace('\\', "/")
        );
        let slide1_uri = format!(
            "file://{}",
            old_root.join("Studies/Slides/slide1.ome.tif").to_string_lossy().replace('\\', "/")
        );
        let qpproj = new_proj_dir.join("project.qpproj");
        fs::write(
            &qpproj,
            serde_json::json!({
                "version": "0.7.0",
                "uri": recorded_proj_uri,
                "images": [
                    { "entryID": 1, "imageName": "deleted0.ome.tif", "serverBuilder": { "uri": slide0_uri } },
                    { "entryID": 2, "imageName": "slide1.ome.tif", "serverBuilder": { "uri": slide1_uri } }
                ]
            })
            .to_string(),
        )
        .unwrap();

        let loaded = open_project_or_slide(&qpproj).expect("project opened");
        assert_eq!(PathBuf::from(&loaded.entries[1].image_path), slide1_new);
        let _ = fs::remove_dir_all(&base);
    }
}
