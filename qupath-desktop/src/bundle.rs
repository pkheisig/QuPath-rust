// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Static frontend asset bundle: embedded `../qupath-frontend/dist`, external `--frontend-dir`,
//! or a clean built-in fallback HTML page so `qupath-desktop` always boots standalone.

use std::borrow::Cow;
use std::collections::HashMap;
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

const MAGIC: &[u8; 8] = b"QPBUND01";
static EMBEDDED: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/frontend_bundle.bin"));

const PLACEHOLDER_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>QuPath-Rust Desktop</title>
<style>
  body { margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0f1115; color: #e6edf3; display: grid; place-items: center; min-height: 100vh; }
  main { max-width: 560px; padding: 32px; border: 1px solid #262c36; border-radius: 12px; background: #161a21; }
  h1 { margin: 0 0 12px; font-size: 20px; font-weight: 600; }
  p { margin: 0; color: #9aa4b2; line-height: 1.5; font-size: 14px; }
  code { background: #0f1115; padding: 2px 6px; border-radius: 4px; color: #7ee787; }
</style>
</head>
<body>
<main>
  <h1>QuPath-Rust Backend Ready</h1>
  <p>Frontend bundle not built yet. Build <code>qupath-frontend</code> or pass <code>--frontend-dir &lt;dir&gt;</code>. REST API is live at <code>/api/status</code>.</p>
</main>
</body>
</html>
"#;

struct BundleEntry {
    content_type: &'static str,
    compressed: bool,
    raw: &'static [u8],
    decoded: OnceLock<Vec<u8>>,
}

impl BundleEntry {
    fn bytes(&self) -> &[u8] {
        if !self.compressed {
            return self.raw;
        }
        self.decoded.get_or_init(|| {
            miniz_oxide::inflate::decompress_to_vec_zlib(self.raw)
                .expect("embedded frontend asset failed to inflate")
        })
    }
}

pub struct BundleAsset<'a> {
    pub content_type: &'static str,
    pub bytes: Cow<'a, [u8]>,
}

enum Source {
    Embedded(HashMap<String, BundleEntry>),
    Directory(PathBuf),
    Placeholder,
}

pub struct Bundle {
    source: Source,
}

fn has_entry(dir: &Path) -> bool {
    dir.join("index.html").is_file()
}

fn find_external_frontend_dir() -> Option<PathBuf> {
    if let Some(env_dir) = std::env::var_os("QUPATH_FRONTEND_DIST") {
        let dir = PathBuf::from(env_dir);
        if has_entry(&dir) {
            return Some(dir);
        }
    }
    let exe = std::env::current_exe().ok()?;
    let exe_dir = exe.parent()?;
    for name in ["frontend", "dist", "gui"] {
        let candidate = exe_dir.join(name);
        if has_entry(&candidate) {
            return Some(candidate.canonicalize().unwrap_or(candidate));
        }
    }
    None
}

fn sanitize_rel_path(path: &str) -> Option<PathBuf> {
    let trimmed = path.trim_start_matches('/');
    if trimmed.is_empty() || trimmed.contains('\0') || trimmed.contains('\\') {
        return None;
    }
    let mut clean = PathBuf::new();
    for comp in Path::new(trimmed).components() {
        match comp {
            Component::Normal(part) => clean.push(part),
            _ => return None,
        }
    }
    (!clean.as_os_str().is_empty()).then_some(clean)
}

fn read_u32(data: &[u8], at: &mut usize) -> usize {
    let v = u32::from_le_bytes(data[*at..*at + 4].try_into().unwrap()) as usize;
    *at += 4;
    v
}

fn read_u64(data: &[u8], at: &mut usize) -> usize {
    let v = u64::from_le_bytes(data[*at..*at + 8].try_into().unwrap()) as usize;
    *at += 8;
    v
}

impl Bundle {
    pub fn load() -> Self {
        let data = EMBEDDED;
        assert!(data.len() >= 12 && &data[..8] == MAGIC, "invalid embedded frontend bundle");
        let mut at = 8usize;
        let count = read_u32(data, &mut at);
        if count == 0 {
            return match find_external_frontend_dir() {
                Some(dir) => Self::from_directory(dir),
                None => Self {
                    source: Source::Placeholder,
                },
            };
        }
        let mut files = HashMap::with_capacity(count);
        for _ in 0..count {
            let path_len = read_u32(data, &mut at);
            let path = std::str::from_utf8(&data[at..at + path_len])
                .expect("utf8 bundle path")
                .to_string();
            at += path_len;
            let compressed = data[at] != 0;
            at += 1;
            let _uncompressed_len = read_u64(data, &mut at);
            let stored_len = read_u64(data, &mut at);
            let raw = &data[at..at + stored_len];
            at += stored_len;
            let content_type = mime_for_path(&path);
            files.insert(
                path,
                BundleEntry {
                    content_type,
                    compressed,
                    raw,
                    decoded: OnceLock::new(),
                },
            );
        }
        Self {
            source: Source::Embedded(files),
        }
    }

    pub fn from_directory(root: PathBuf) -> Self {
        if has_entry(&root) {
            Self {
                source: Source::Directory(root),
            }
        } else {
            Self {
                source: Source::Placeholder,
            }
        }
    }

    pub fn describe(&self) -> String {
        match &self.source {
            Source::Embedded(files) => format!("embedded frontend ({} files)", files.len()),
            Source::Directory(dir) => format!("frontend from {}", dir.display()),
            Source::Placeholder => "placeholder HTML (no dist yet)".to_string(),
        }
    }

    pub fn get(&self, path: &str) -> Option<BundleAsset<'_>> {
        let trimmed = path.trim_start_matches('/');
        let rel = if trimmed.is_empty() { "index.html" } else { trimmed };
        match &self.source {
            Source::Embedded(files) => {
                let entry = files.get(rel)?;
                Some(BundleAsset {
                    content_type: entry.content_type,
                    bytes: Cow::Borrowed(entry.bytes()),
                })
            }
            Source::Directory(root) => {
                let rel = sanitize_rel_path(rel)?;
                let full = root.join(&rel);
                if !full.is_file() {
                    return None;
                }
                let bytes = fs::read(&full).ok()?;
                Some(BundleAsset {
                    content_type: mime_for_path(&rel.to_string_lossy()),
                    bytes: Cow::Owned(bytes),
                })
            }
            Source::Placeholder => {
                if rel == "index.html" {
                    Some(BundleAsset {
                        content_type: "text/html; charset=utf-8",
                        bytes: Cow::Borrowed(PLACEHOLDER_HTML.as_bytes()),
                    })
                } else {
                    None
                }
            }
        }
    }
}

pub fn mime_for_path(path: &str) -> &'static str {
    let lower = path.to_ascii_lowercase();
    let ext = lower.rsplit('.').next().unwrap_or("");
    match ext {
        "html" | "htm" => "text/html; charset=utf-8",
        "js" | "mjs" => "text/javascript; charset=utf-8",
        "css" => "text/css; charset=utf-8",
        "wasm" => "application/wasm",
        "json" | "map" => "application/json; charset=utf-8",
        "webmanifest" => "application/manifest+json; charset=utf-8",
        "svg" => "image/svg+xml",
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "ico" => "image/x-icon",
        "woff2" => "font/woff2",
        "woff" => "font/woff",
        "ttf" => "font/ttf",
        "otf" => "font/otf",
        "txt" | "csv" | "md" => "text/plain; charset=utf-8",
        "xml" => "application/xml; charset=utf-8",
        _ => "application/octet-stream",
    }
}
