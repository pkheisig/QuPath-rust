// SPDX-License-Identifier: GPL-3.0-or-later
//! Native document saves. Browser-only download links don't reliably trigger a
//! save panel in WKWebView. Only a native picker may choose the destination.
use crate::{AppState, api::ApiResponse};
use serde::Deserialize;
use serde_json::json;
use std::path::PathBuf;

#[derive(Deserialize)]
struct Document {
    name: String,
    text: String,
}

fn allowed(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 255
        && !name.starts_with('.')
        && !name.contains(['/', '\\', ':'])
        && !name.chars().any(char::is_control)
        && name.rsplit_once('.').is_some_and(|(_, ext)| {
            matches!(
                ext.to_ascii_lowercase().as_str(),
                "groovy" | "qp" | "txt" | "json" | "geojson" | "csv" | "qptma"
            )
        })
}

fn choose(name: &str) -> Option<PathBuf> {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        let extension = name.rsplit('.').next()?;
        #[cfg(target_os = "macos")]
        let dialog = rfd::AsyncFileDialog::new();
        #[cfg(target_os = "windows")]
        let dialog = rfd::FileDialog::new();
        let dialog = dialog
            .set_file_name(name)
            .add_filter(extension, &[extension]);
        #[cfg(target_os = "macos")]
        return crate::webview::block_on(dialog.save_file()).map(|file| file.path().to_path_buf());
        #[cfg(target_os = "windows")]
        return dialog.save_file();
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        let _ = name;
        None
    }
}

pub fn save(state: &AppState, body: &[u8]) -> ApiResponse {
    if state.headless || !state.window.is_running() {
        return ApiResponse::err_json("409 Conflict", "No desktop window available");
    }
    let Ok(doc) = serde_json::from_slice::<Document>(body) else {
        return ApiResponse::err_json("400 Bad Request", "Invalid document");
    };
    if !allowed(&doc.name) {
        return ApiResponse::err_json("400 Bad Request", "Invalid document name");
    }
    save_bytes(&doc.name, doc.text.as_bytes())
}

pub(crate) fn save_bytes(suggested: &str, data: &[u8]) -> ApiResponse {
    let Some(path) = choose(suggested) else {
        return ApiResponse::ok_json(&json!({"cancelled":true}));
    };
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    if !allowed(&name) {
        return ApiResponse::err_json("400 Bad Request", "Unsupported file extension");
    }
    match crate::sidecar::replace(&path, data) {
        Ok(()) => ApiResponse::ok_json(&json!({"name": name})),
        Err(e) => ApiResponse::err_json("500 Internal Server Error", e.to_string()),
    }
}

#[test]
fn accepts_document_names_only() {
    for name in ["script.groovy", "TMA 1.qptma", "sample.qpworkflow.json"] {
        assert!(allowed(name));
    }
    for name in [
        "../bad.txt",
        "a\\b.csv",
        ".env",
        "file.exe",
        "data.qpdata",
        "project.qpproj",
        "a.txt:bad.txt",
    ] {
        assert!(!allowed(name));
    }
}
