// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Pure Rust QuPath-Rust desktop shell and local HTTP/WebGL2 backend (zero JVM).

pub mod api;
pub mod bundle;
pub mod cell_detect_runner;
pub mod classifier;
mod documents;
mod extensions;
pub mod geometry;
mod history;
pub mod png_enc;
mod portable_tiff;
mod preferences;
pub mod project;
mod project_edit;
mod sidecar;
pub mod slides;
pub mod stream;
mod layers;
mod tma;
pub mod updater;
pub mod webview;

use bundle::Bundle;
use rand::TryRngCore;
use serde_json::json;
use slides::SlideManager;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

const MAX_BODY_BYTES: u64 = 64 * 1024 * 1024; // 64 MiB JSON/annotation payload cap

pub struct AppState {
    pub bundle: Bundle,
    pub slides: Arc<SlideManager>,
    pub data_dir: PathBuf,
    pub token: String,
    pub port: u16,
    pub headless: bool,
    pub shutdown: AtomicBool,
    pub window: webview::WindowHandle,
}

impl AppState {
    pub fn cookie_name(&self) -> String {
        format!("qupath_session_{}", self.port)
    }
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn random_token_hex() -> String {
    let mut bytes = [0u8; 32];
    rand::rngs::OsRng
        .try_fill_bytes(&mut bytes)
        .expect("OS cryptographic RNG unavailable");
    hex_lower(&bytes)
}

fn same_token(a: &str, b: &str) -> bool {
    a.len() == b.len()
        && a.bytes()
            .zip(b.bytes())
            .fold(0u8, |acc, (x, y)| acc | (x ^ y))
            == 0
}

fn host_allowed(host: &str, port: u16) -> bool {
    [
        format!("127.0.0.1:{port}"),
        format!("localhost:{port}"),
        format!("[::1]:{port}"),
    ]
    .iter()
    .any(|h| h == host)
}

fn origin_allowed(origin: &str, port: u16) -> bool {
    if origin.is_empty() {
        return true;
    }
    [
        format!("http://127.0.0.1:{port}"),
        format!("http://localhost:{port}"),
        format!("http://[::1]:{port}"),
    ]
    .iter()
    .any(|o| o == origin)
}

fn sec_fetch_site_allowed(sfs: &str) -> bool {
    matches!(sfs, "" | "none" | "same-origin")
}

struct HttpRequest {
    method: String,
    target: String,
    content_length: u64,
    chunked: bool,
    host: String,
    origin: String,
    sec_fetch_site: String,
    header_token: String,
    cookie_token: String,
    close: bool,
}

fn read_request_head<R: BufRead>(reader: &mut R, cookie_name: &str) -> Option<HttpRequest> {
    let mut line = String::new();
    loop {
        line.clear();
        if reader.read_line(&mut line).ok()? == 0 {
            return None;
        }
        if !line.trim().is_empty() {
            break;
        }
    }
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let version = parts.next().unwrap_or("HTTP/1.1");
    let mut req = HttpRequest {
        method,
        target,
        content_length: 0,
        chunked: false,
        host: String::new(),
        origin: String::new(),
        sec_fetch_site: String::new(),
        header_token: String::new(),
        cookie_token: String::new(),
        close: version.eq_ignore_ascii_case("HTTP/1.0"),
    };

    let mut header_bytes = 0usize;
    loop {
        let mut hline = String::new();
        let n = reader.read_line(&mut hline).ok()?;
        header_bytes += n;
        if n == 0 || header_bytes > 256 * 1024 {
            return None;
        }
        let h = hline.trim_end_matches(['\r', '\n']);
        if h.is_empty() {
            break;
        }
        let Some((k, v)) = h.split_once(':') else {
            continue;
        };
        let (k, v) = (k.trim(), v.trim());
        if k.eq_ignore_ascii_case("content-length") {
            req.content_length = v.parse().ok()?;
        } else if k.eq_ignore_ascii_case("transfer-encoding") {
            req.chunked = v.to_ascii_lowercase().contains("chunked");
        } else if k.eq_ignore_ascii_case("host") {
            req.host = v.to_ascii_lowercase();
        } else if k.eq_ignore_ascii_case("origin") {
            req.origin = v.to_ascii_lowercase();
        } else if k.eq_ignore_ascii_case("sec-fetch-site") {
            req.sec_fetch_site = v.to_ascii_lowercase();
        } else if k.eq_ignore_ascii_case("x-qupath-token") {
            req.header_token = v.to_string();
        } else if k.eq_ignore_ascii_case("connection") {
            req.close |= v.eq_ignore_ascii_case("close");
        } else if k.eq_ignore_ascii_case("cookie") {
            for pair in v.split(';') {
                if let Some((ck, cv)) = pair.trim().split_once('=') {
                    if ck == cookie_name {
                        req.cookie_token = cv.to_string();
                    }
                }
            }
        }
    }
    Some(req)
}

fn read_chunked_body<R: BufRead>(reader: &mut R, limit: u64) -> Result<Vec<u8>, ()> {
    let mut out = Vec::new();
    loop {
        let mut size_line = String::new();
        if reader.read_line(&mut size_line).map_err(|_| ())? == 0 {
            return Err(());
        }
        let hex = size_line.trim().split(';').next().unwrap_or("").trim();
        let sz = usize::from_str_radix(hex, 16).map_err(|_| ())?;
        if sz == 0 {
            // Drain trailer lines until blank line
            loop {
                let mut tr = String::new();
                if reader.read_line(&mut tr).map_err(|_| ())? == 0 {
                    break;
                }
                if tr.trim().is_empty() {
                    break;
                }
            }
            return Ok(out);
        }
        if (out.len() as u64).saturating_add(sz as u64) > limit {
            return Err(());
        }
        let start = out.len();
        out.resize(start + sz, 0);
        reader.read_exact(&mut out[start..]).map_err(|_| ())?;
        // Read trailing CRLF
        let mut crlf = [0u8; 2];
        reader.read_exact(&mut crlf).map_err(|_| ())?;
    }
}

struct HttpReply<'a> {
    status: &'a str,
    content_type: &'a str,
    cache: &'a str,
    headers: Vec<(String, String)>,
    body: &'a [u8],
    head_only: bool,
}

impl<'a> HttpReply<'a> {
    fn new(status: &'a str, content_type: &'a str, body: &'a [u8]) -> Self {
        Self {
            status,
            content_type,
            cache: "no-store",
            headers: Vec::new(),
            body,
            head_only: false,
        }
    }
}

fn write_reply(stream: &mut TcpStream, reply: &HttpReply, keep_alive: bool) -> std::io::Result<()> {
    let mut head = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: {}\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\n\
         X-Content-Type-Options: nosniff\r\nConnection: {}\r\n",
        reply.status,
        reply.content_type,
        reply.body.len(),
        reply.cache,
        if keep_alive { "keep-alive" } else { "close" }
    );
    for (k, v) in &reply.headers {
        head.push_str(&format!("{k}: {v}\r\n"));
    }
    head.push_str("\r\n");

    let mut head_bytes = head.into_bytes();
    if !reply.head_only && reply.body.len() <= 256 * 1024 {
        head_bytes.extend_from_slice(reply.body);
        stream.write_all(&head_bytes)?;
        stream.flush()?;
        return Ok(());
    }
    stream.write_all(&head_bytes)?;
    if !reply.head_only && !reply.body.is_empty() {
        stream.write_all(reply.body)?;
    }
    stream.flush()
}

fn inject_bootstrap_html(html: &[u8], state: &AppState) -> Vec<u8> {
    let config = json!({
        "app": "qupath-desktop",
        "version": env!("CARGO_PKG_VERSION"),
        "commit": env!("QUPATH_DESKTOP_COMMIT"),
        "port": state.port,
        "headless": state.headless,
    })
    .to_string()
    .replace('<', "\\u003c");
    let snippet = format!(
        "<script>window.__QUPATH_DESKTOP__=Object.freeze({config});</script>"
    );
    let text = String::from_utf8_lossy(html);
    match text.find("</head>") {
        Some(pos) => {
            let mut out = String::with_capacity(text.len() + snippet.len());
            out.push_str(&text[..pos]);
            out.push_str(&snippet);
            out.push_str(&text[pos..]);
            out.into_bytes()
        }
        None => [snippet.as_bytes(), html].concat(),
    }
}

fn api_request_authorized(state: &AppState, req: &HttpRequest, query: &str) -> bool {
    if !origin_allowed(&req.origin, state.port) || !sec_fetch_site_allowed(&req.sec_fetch_site) {
        return false;
    }
    let query_token = api::query_param(query, "token").unwrap_or_default();
    [&req.header_token, &req.cookie_token, &query_token]
        .iter()
        .any(|t| !t.is_empty() && same_token(t, &state.token))
}

fn handle_connection(stream: TcpStream, state: Arc<AppState>) {
    let _ = stream.set_nodelay(true);
    let Ok(mut out) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::with_capacity(64 * 1024, stream);
    let cookie_name = state.cookie_name();

    loop {
        let Some(req) = read_request_head(&mut reader, &cookie_name) else {
            return;
        };
        if state.shutdown.load(Ordering::SeqCst) {
            return;
        }
        let keep_alive = !req.close;

        // DNS rebinding guard: strictly allow only loopback names for our bound port
        if !host_allowed(&req.host, state.port) {
            let _ = write_reply(
                &mut out,
                &HttpReply::new("421 Misdirected Request", "text/plain", b"Misdirected Request"),
                false,
            );
            return;
        }

        let (path, query) = req
            .target
            .split_once('?')
            .unwrap_or((req.target.as_str(), ""));

        // Reject cross-origin / cross-site requests before reading body
        if !origin_allowed(&req.origin, state.port) || !sec_fetch_site_allowed(&req.sec_fetch_site)
        {
            let _ = write_reply(
                &mut out,
                &HttpReply::new("403 Forbidden", "text/plain; charset=utf-8", b"Forbidden"),
                false,
            );
            return;
        }

        if path.starts_with("/api/") && !api_request_authorized(&state, &req, query) {
            let _ = write_reply(
                &mut out,
                &HttpReply::new("403 Forbidden", "text/plain; charset=utf-8", b"Forbidden"),
                false,
            );
            return;
        }

        if req.content_length > MAX_BODY_BYTES {
            let _ = write_reply(
                &mut out,
                &HttpReply::new("413 Payload Too Large", "text/plain", b"Payload Too Large"),
                false,
            );
            return;
        }

        let body = if req.chunked {
            match read_chunked_body(&mut reader, MAX_BODY_BYTES) {
                Ok(b) => b,
                Err(()) => {
                    let _ = write_reply(
                        &mut out,
                        &HttpReply::new("400 Bad Request", "text/plain", b"Bad Chunked Body"),
                        false,
                    );
                    return;
                }
            }
        } else if req.content_length > 0 {
            let mut buf = vec![0u8; req.content_length as usize];
            if reader.read_exact(&mut buf).is_err() {
                return;
            }
            buf
        } else {
            Vec::new()
        };

        let ok = dispatch(&mut out, &state, &req, path, query, &body, keep_alive).is_ok();
        if !ok || !keep_alive {
            return;
        }
    }
}

fn dispatch(
    out: &mut TcpStream,
    state: &Arc<AppState>,
    req: &HttpRequest,
    path: &str,
    query: &str,
    body: &[u8],
    keep_alive: bool,
) -> std::io::Result<()> {
    let method = req.method.as_str();

    if path == "/health" && method == "GET" {
        let payload = br#"{"ok":true,"app":"qupath-desktop"}"#;
        return write_reply(
            out,
            &HttpReply::new("200 OK", "application/json; charset=utf-8", payload),
            keep_alive,
        );
    }

    if method == "GET" {
        if let Some((idx, endpoint)) = stream::match_route(path) {
            return stream::handle(out, state, idx, endpoint, query, keep_alive);
        }
    }

    if path.starts_with("/api/") {
        let resp = api::handle_api(state, method, path, query, body);
        let trigger_shutdown = resp.shutdown_after_reply;
        let mut reply = HttpReply::new(resp.status, resp.content_type, &resp.body);
        reply.headers = resp.headers;
        let res = write_reply(out, &reply, keep_alive && !trigger_shutdown);
        if trigger_shutdown {
            let win = state.window.clone();
            state.shutdown.store(true, Ordering::Release);
            let _ = std::thread::Builder::new()
                .name("qupath-update-exit".into())
                .spawn(move || {
                    std::thread::sleep(Duration::from_millis(120));
                    win.shutdown();
                });
        }
        return res;
    }

    if method != "GET" && method != "HEAD" {
        return write_reply(
            out,
            &HttpReply::new("405 Method Not Allowed", "text/plain", b"Method Not Allowed"),
            keep_alive,
        );
    }

    let is_entry = path == "/" || path == "/index.html";
    let Some(asset) = state.bundle.get(path).or_else(|| {
        let last = path.rsplit('/').next().unwrap_or("");
        (!last.contains('.'))
            .then(|| state.bundle.get("/"))
            .flatten()
    }) else {
        return write_reply(
            out,
            &HttpReply::new("404 Not Found", "text/plain", b"Not Found"),
            keep_alive,
        );
    };

    let is_html = asset.content_type.starts_with("text/html");
    let cache = if is_html {
        "no-store"
    } else if path.starts_with("/assets/") {
        "public, max-age=31536000, immutable"
    } else {
        "no-cache"
    };

    let injected;
    let payload: &[u8] = if is_html && (is_entry || !path.contains('.')) {
        injected = inject_bootstrap_html(&asset.bytes, state);
        &injected
    } else {
        &asset.bytes
    };

    let mut reply = HttpReply::new("200 OK", asset.content_type, payload);
    reply.cache = cache;
    reply.head_only = method == "HEAD";
    if is_html {
        reply.headers.push((
            "Set-Cookie".into(),
            format!(
                "{}={}; Path=/; HttpOnly; SameSite=Strict",
                state.cookie_name(),
                state.token
            ),
        ));
        reply
            .headers
            .push(("X-Frame-Options".into(), "SAMEORIGIN".into()));
    }
    write_reply(out, &reply, keep_alive)
}

fn serve_loop(listener: TcpListener, state: Arc<AppState>) {
    for stream in listener.incoming().flatten() {
        if state.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let st = Arc::clone(&state);
        let _ = std::thread::Builder::new()
            .name("qupath-http".into())
            .stack_size(2 * 1024 * 1024)
            .spawn(move || handle_connection(stream, st));
    }
}

pub fn request_shutdown(state: &AppState) {
    if !state.shutdown.swap(true, Ordering::SeqCst) {
        state.window.shutdown();
        let _ = TcpStream::connect_timeout(
            &([127, 0, 0, 1], state.port).into(),
            Duration::from_millis(500),
        );
    }
}

/// Start a headless loopback server in a background thread and return `(port, state, join_handle)`.
/// Useful for automated integration tests and embedded harnesses.
pub fn start_headless_server(
    port: u16,
    data_dir: PathBuf,
    frontend_dir: Option<PathBuf>,
    initial_project: Option<&Path>,
) -> Result<(u16, Arc<AppState>, std::thread::JoinHandle<()>), String> {
    let listener = TcpListener::bind(("127.0.0.1", port))
        .map_err(|e| format!("Failed to bind 127.0.0.1:{port}: {e}"))?;
    let bound_port = listener.local_addr().map_err(|e| e.to_string())?.port();
    let _ = std::fs::create_dir_all(&data_dir);

    let bundle = match frontend_dir {
        Some(dir) => Bundle::from_directory(dir),
        None => Bundle::load(),
    };
    let slides = Arc::new(SlideManager::new(data_dir.clone()));
    if let Some(proj_path) = initial_project {
        let proj = project::open_project_or_slide(proj_path)?;
        let _ = project::record_recent_project(&data_dir, &proj.path);
        slides.set_project(proj);
    }

    let state = Arc::new(AppState {
        bundle,
        slides,
        data_dir,
        token: random_token_hex(),
        port: bound_port,
        headless: true,
        shutdown: AtomicBool::new(false),
        window: webview::WindowHandle::new(),
    });

    let served = Arc::clone(&state);
    let handle = std::thread::Builder::new()
        .name("qupath-accept".into())
        .spawn(move || serve_loop(listener, served))
        .map_err(|e| format!("Failed to spawn server thread: {e}"))?;

    Ok((bound_port, state, handle))
}

const USAGE: &str = "QuPath-Rust Desktop (Pure Rust + Native WebView, zero JVM)

Usage: qupath-desktop [options]
  --headless              Run purely as a local loopback HTTP server (no native window)
  --port <n>              Bind to this loopback port (default: ephemeral 0)
  --project <path>        Open a .qpproj project or standalone TIFF/OME-TIFF on startup
  --frontend-dir <dir>    Serve frontend static assets from this directory
  --data-dir <dir>        Override app data directory (recent projects, display settings)
  --classic               Launch bundled Classic JavaFX QuPath (with --project if given)
  --version, -V           Print version and commit
  --help, -h              Show this help message
";

fn legacy_project_arg(args: &[String]) -> Option<PathBuf> {
    (args.get(1).is_some_and(|s| s == "-p") && args.len() > 2)
        .then(|| PathBuf::from(args[2..].join(" ")))
}

pub fn run_cli(args: &[String]) -> i32 {
    if args.iter().any(|a| a == "--version" || a == "-V") {
        println!(
            "qupath-desktop {} ({})",
            env!("CARGO_PKG_VERSION"),
            env!("QUPATH_DESKTOP_COMMIT")
        );
        return 0;
    }
    if args.iter().any(|a| a == "--help" || a == "-h") {
        print!("{USAGE}");
        return 0;
    }

    let opt = |flag: &str| {
        args.iter()
            .position(|a| a == flag)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };

    let headless = args.iter().any(|a| a == "--headless");
    let classic = args.iter().any(|a| a == "--classic");
    let port = opt("--port")
        .and_then(|s| s.parse::<u16>().ok())
        .unwrap_or(0);
    // The former Java updater relaunches with -p and PowerShell may split a spaced path.
    let project_arg = opt("--project").map(PathBuf::from).or_else(|| legacy_project_arg(args));
    let frontend_dir = opt("--frontend-dir").map(PathBuf::from);
    let data_dir = opt("--data-dir")
        .map(PathBuf::from)
        .unwrap_or_else(project::default_app_data_dir);

    if classic {
        match project::launch_classic_qupath(
            project_arg.as_deref().and_then(|p| p.to_str()),
        ) {
            Ok(exe) => {
                eprintln!("Launched Classic QuPath: {}", exe.display());
                return 0;
            }
            Err(e) => {
                eprintln!("{e}");
                return 1;
            }
        }
    }

    let listener = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Failed to bind 127.0.0.1:{port}: {e}");
            return 1;
        }
    };
    let bound_port = match listener.local_addr() {
        Ok(a) => a.port(),
        Err(e) => {
            eprintln!("Failed to read bound port: {e}");
            return 1;
        }
    };
    let _ = std::fs::create_dir_all(&data_dir);

    let bundle = match frontend_dir {
        Some(dir) => Bundle::from_directory(dir),
        None => Bundle::load(),
    };
    let slides = Arc::new(SlideManager::new(data_dir.clone()));
    if let Some(ref proj_path) = project_arg {
        match project::open_project_or_slide(proj_path) {
            Ok(proj) => {
                let _ = project::record_recent_project(&data_dir, &proj.path);
                slides.set_project(proj);
            }
            Err(e) => {
                eprintln!("Failed to open initial project {}: {e}", proj_path.display());
                return 1;
            }
        }
    }

    let use_window = !headless && cfg!(any(target_os = "macos", target_os = "windows"));
    let state = Arc::new(AppState {
        bundle,
        slides,
        data_dir: data_dir.clone(),
        token: random_token_hex(),
        port: bound_port,
        headless: !use_window,
        shutdown: AtomicBool::new(false),
        window: webview::WindowHandle::new(),
    });

    let url = format!("http://127.0.0.1:{bound_port}/");
    eprintln!(
        "QuPath-Rust desktop {} ({}) listening at {url} [{}]",
        env!("CARGO_PKG_VERSION"),
        env!("QUPATH_DESKTOP_COMMIT"),
        state.bundle.describe()
    );

    if !use_window {
        serve_loop(listener, state);
        return 0;
    }

    let served = Arc::clone(&state);
    let server_thread = std::thread::Builder::new()
        .name("qupath-accept".into())
        .spawn(move || serve_loop(listener, served));

    let closing = Arc::clone(&state);
    let res = webview::run_native_window(
        &url,
        &data_dir,
        state.window.clone(),
        Arc::new(AtomicBool::new(false)),
        state.slides.clone(),
        Box::new(move || request_shutdown(&closing)),
    );
    if let Err(e) = res {
        eprintln!("Native window unavailable ({e}); continuing in headless server mode at {url}");
        if let Ok(t) = server_thread {
            let _ = t.join();
        }
        return 0;
    }
    if let Ok(t) = server_thread {
        let _ = t.join();
    }
    0
}

// ============================================================================
// Comprehensive Unit & Loopback HTTP Integration Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use bytemuck::Zeroable;
    use qupath_rust_core::qpdata::{
        write_store_file_rust, CompactObject, KIND_ANNOTATION, KIND_CELL, KIND_ROOT, ROI_NONE,
        ROI_POLYGON,
    };
    use qupath_rust_core::tiff::evict_handle_tile_ram_only;
    use serde_json::Value;
    use std::collections::HashMap;
    use std::fs;
    use std::io::{Read, Write};
    use std::net::TcpStream;

    /// Build a valid 2-level Deflate-compressed tiled 10-channel F32 BigTIFF with OME-XML metadata:
    /// - Level 0: 1088 x 1024 (> 1M px so `preferred_overview_level() == 1`), tile 512 x 512 (3x2 tiles), 10 planar channels
    /// - Level 1 (SubIFD overview): 136 x 128 (8x downsampled), tile 136 x 128 (1x1 tile), 10 planar channels
    /// Pixel formula at level `lvl`, channel `c`, `(x, y)`: `(c as f32) * 100.0 + ((x & 63) as f32) + ((y & 63) as f32) * 0.25 + (lvl as f32) * 0.5`.
    fn write_synthetic_10ch_f32_bigtiff(path: &Path) {
        let n_ch = 10usize;
        let l0_w = 1088u32;
        let l0_h = 1024u32;
        let tw = 512u32;
        let th = 512u32;
        let l1_w = 136u32;
        let l1_h = 128u32;

        let mut ch_xml = String::new();
        let names = [
            "DAPI", "CD3", "CD8", "CD20", "FoxP3", "PD1", "PDL1", "PanCK", "CD68", "Ki67",
        ];
        for (i, nm) in names.iter().enumerate() {
            ch_xml.push_str(&format!(
                r#"<Channel ID="Channel:0:{i}" Name="{nm}" SamplesPerPixel="1"/>"#
            ));
        }
        let ome_xml = format!(
            r#"<?xml version="1.0" encoding="UTF-8"?><OME xmlns="http://www.openmicroscopy.org/Schemas/OME/2016-06"><Image ID="Image:0" Name="Synthetic10Ch"><Pixels ID="Pixels:0" DimensionOrder="XYCZT" Type="float" SizeX="{l0_w}" SizeY="{l0_h}" SizeC="{n_ch}" SizeZ="1" SizeT="1" PhysicalSizeX="0.5" PhysicalSizeXUnit="µm" PhysicalSizeY="0.5" PhysicalSizeYUnit="µm">{ch_xml}</Pixels></Image></OME>"#
        );

        let mut buf: Vec<u8> = Vec::new();
        // BigTIFF Little-Endian header (16 bytes)
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&43u16.to_le_bytes());
        buf.extend_from_slice(&8u16.to_le_bytes());
        buf.extend_from_slice(&0u16.to_le_bytes());
        let first_ifd_patch = buf.len();
        buf.extend_from_slice(&0u64.to_le_bytes());

        // Write OME-XML description string
        let desc_off = buf.len() as u64;
        let mut desc_bytes = ome_xml.into_bytes();
        desc_bytes.push(0);
        buf.extend_from_slice(&desc_bytes);

        let write_tile_f32_deflate =
            |buf: &mut Vec<u8>, tile_w: u32, tile_h: u32, x0: u32, y0: u32, c: usize, lvl: usize| -> (u64, u64) {
                let mut raw = Vec::with_capacity((tile_w as usize) * (tile_h as usize) * 4);
                for ry in 0..tile_h {
                    for rx in 0..tile_w {
                        let x = x0 + rx;
                        let y = y0 + ry;
                        let val = (c as f32) * 100.0
                            + ((x & 63) as f32)
                            + ((y & 63) as f32) * 0.25
                            + (lvl as f32) * 0.5;
                        raw.extend_from_slice(&val.to_le_bytes());
                    }
                }
                let comp = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 1);
                let off = buf.len() as u64;
                buf.extend_from_slice(&comp);
                (off, comp.len() as u64)
            };

        // Write all SubIFDs (Level 1 overview) first
        let mut sub_ifd_offsets = Vec::with_capacity(n_ch);
        for c in 0..n_ch {
            let (t_off, t_len) = write_tile_f32_deflate(&mut buf, l1_w, l1_h, 0, 0, c, 1);
            while buf.len() % 8 != 0 {
                buf.push(0);
            }
            let ifd_off = buf.len() as u64;
            sub_ifd_offsets.push(ifd_off);

            let entries: Vec<(u16, u16, u64, u64)> = vec![
                (254, 4, 1, 1),           // NewSubfileType = reduced resolution
                (256, 4, 1, l1_w as u64), // ImageWidth
                (257, 4, 1, l1_h as u64), // ImageLength
                (258, 3, 1, 32),          // BitsPerSample = 32
                (259, 3, 1, 8),           // Compression = Deflate (zlib)
                (262, 3, 1, 1),           // Photometric = MinIsBlack
                (277, 3, 1, 1),           // SamplesPerPixel = 1
                (284, 3, 1, 1),           // PlanarConfig = 1
                (322, 4, 1, l1_w as u64), // TileWidth
                (323, 4, 1, l1_h as u64), // TileLength
                (324, 16, 1, t_off),      // TileOffsets
                (325, 16, 1, t_len),      // TileByteCounts
                (339, 3, 1, 3),           // SampleFormat = IEEE float
            ];
            buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (tag, ty, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            buf.extend_from_slice(&0u64.to_le_bytes());
        }

        // Write Level 0 IFDs (10 channels, each 3x2 tiles of 512x512)
        let tiles_x = l0_w.div_ceil(tw);
        let tiles_y = l0_h.div_ceil(th);
        let n_tiles = (tiles_x * tiles_y) as usize;
        let mut l0_ifd_offsets = Vec::with_capacity(n_ch);
        let mut next_ifd_patch_positions = Vec::with_capacity(n_ch);

        for c in 0..n_ch {
            let mut tile_offs = Vec::with_capacity(n_tiles);
            let mut tile_lens = Vec::with_capacity(n_tiles);
            for ty in 0..tiles_y {
                for tx in 0..tiles_x {
                    let (off, len) =
                        write_tile_f32_deflate(&mut buf, tw, th, tx * tw, ty * th, c, 0);
                    tile_offs.push(off);
                    tile_lens.push(len);
                }
            }
            let offs_arr_off = buf.len() as u64;
            for o in &tile_offs {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            let lens_arr_off = buf.len() as u64;
            for l in &tile_lens {
                buf.extend_from_slice(&l.to_le_bytes());
            }
            while buf.len() % 8 != 0 {
                buf.push(0);
            }
            let ifd_off = buf.len() as u64;
            l0_ifd_offsets.push(ifd_off);

            let mut entries: Vec<(u16, u16, u64, u64)> = vec![
                (254, 4, 1, 0),
                (256, 4, 1, l0_w as u64),
                (257, 4, 1, l0_h as u64),
                (258, 3, 1, 32),
                (259, 3, 1, 8), // Deflate
                (262, 3, 1, 1),
            ];
            if c == 0 {
                entries.push((270, 2, desc_bytes.len() as u64, desc_off));
            }
            entries.extend_from_slice(&[
                (277, 3, 1, 1),
                (284, 3, 1, 1),
                (322, 4, 1, tw as u64),
                (323, 4, 1, th as u64),
                (324, 16, n_tiles as u64, offs_arr_off),
                (325, 16, n_tiles as u64, lens_arr_off),
                (330, 16, 1, sub_ifd_offsets[c]),
                (339, 3, 1, 3),
            ]);
            entries.sort_by_key(|e| e.0);

            buf.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (tag, ty, cnt, val) in entries {
                buf.extend_from_slice(&tag.to_le_bytes());
                buf.extend_from_slice(&ty.to_le_bytes());
                buf.extend_from_slice(&cnt.to_le_bytes());
                buf.extend_from_slice(&val.to_le_bytes());
            }
            next_ifd_patch_positions.push(buf.len());
            buf.extend_from_slice(&0u64.to_le_bytes());
        }

        buf[first_ifd_patch..first_ifd_patch + 8].copy_from_slice(&l0_ifd_offsets[0].to_le_bytes());
        for c in 0..n_ch - 1 {
            let p = next_ifd_patch_positions[c];
            buf[p..p + 8].copy_from_slice(&l0_ifd_offsets[c + 1].to_le_bytes());
        }

        fs::write(path, &buf).expect("write synthetic 10ch BigTIFF");
    }

    fn write_synthetic_qprust(path: &Path) {
        let mut objs = Vec::new();
        let mut verts = Vec::new();
        let mut meas = Vec::new();

        // Root (0)
        objs.push(CompactObject {
            uuid_hi: 0x1000,
            uuid_lo: 0x2000,
            parent_idx: -1,
            class_idx: -1,
            meas_schema_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });

        // Annotation (1): large tissue polygon (64-vertex circle) to test RDP decimation too
        let ann_off = verts.len() as u32;
        for k in 0..64 {
            let a = (k as f32) * (std::f32::consts::TAU / 64.0);
            verts.push(64.0 + 45.0 * a.cos());
            verts.push(64.0 + 45.0 * a.sin());
        }
        objs.push(CompactObject {
            uuid_hi: 0xaaaa_1111,
            uuid_lo: 0xbbbb_2222,
            parent_idx: 0,
            class_idx: 0, // Tumor
            color: 0xFFC8_0000u32 as i32,
            z: 0,
            t: 0,
            roi_off: ann_off,
            roi_len: 128,
            meas_schema_idx: -1,
            min_x: 19.0,
            min_y: 19.0,
            max_x: 109.0,
            max_y: 109.0,
            centroid_x: 64.0,
            centroid_y: 64.0,
            area: 6361.7,
            perimeter: 282.7,
            kind: KIND_ANNOTATION,
            roi_kind: ROI_POLYGON,
            obj_flags: 2,
            name_idx: 0,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });

        // 20 cells with polygon ROI + nucleus + 2 measurements ("CD3: Cell: Mean", "Nucleus: Area")
        // Cells 0..10 have low CD3 (10..50), cells 10..20 have high CD3 (110..200)
        for i in 0..20u32 {
            let cx = 25.0 + ((i % 5) as f32) * 18.0;
            let cy = 25.0 + ((i / 5) as f32) * 18.0;
            let r_off = verts.len() as u32;
            verts.extend_from_slice(&[
                cx - 4.0, cy - 4.0, cx + 4.0, cy - 4.0, cx + 4.0, cy + 4.0, cx - 4.0, cy + 4.0,
            ]);
            let n_off = verts.len() as u32;
            verts.extend_from_slice(&[
                cx - 2.0, cy - 2.0, cx + 2.0, cy - 2.0, cx + 2.0, cy + 2.0, cx - 2.0, cy + 2.0,
            ]);
            let m_off = meas.len() as u32;
            let cd3_val = if i < 10 { 20.0 + i as f32 } else { 150.0 + i as f32 };
            meas.extend_from_slice(&[cd3_val, 64.0]);

            objs.push(CompactObject {
                uuid_hi: 0x5555_0000 + i as u64,
                uuid_lo: 0x9999_0000 + i as u64,
                parent_idx: 1,
                class_idx: -1, // initially unclassified
                z: 0,
                t: 0,
                roi_off: r_off,
                roi_len: 8,
                nuc_off: n_off,
                nuc_len: 8,
                meas_schema_idx: 0,
                meas_off: m_off,
                meas_len: 2,
                min_x: cx - 4.0,
                min_y: cy - 4.0,
                max_x: cx + 4.0,
                max_y: cy + 4.0,
                centroid_x: cx,
                centroid_y: cy,
                area: 64.0,
                perimeter: 32.0,
                kind: KIND_CELL,
                roi_kind: ROI_POLYGON,
                nuc_kind: ROI_POLYGON,
                name_idx: -1,
                metadata_idx: -1,
                ..Zeroable::zeroed()
            });
        }

        let meta = json!({
            "imageType": "Fluorescence",
            "classes": [
                { "name": "Tumor", "color": -3670016 },
                { "name": "CD3+", "color": -16711936 }
            ],
            "measSchemas": [["CD3: Cell: Mean", "Nucleus: Area"]],
            "names": ["Primary Region"],
            "metadatas": []
        });
        let meta_bytes = serde_json::to_vec(&meta).unwrap();
        write_store_file_rust(path, 0, 0, &meta_bytes, &objs, &verts, &[], &meas)
            .expect("write synthetic .qprust");
    }

    struct RawHttpResp {
        status: u16,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    }

    fn http_call(
        port: u16,
        method: &str,
        target: &str,
        extra_headers: &[(&str, &str)],
        body: &[u8],
    ) -> RawHttpResp {
        let mut stream = TcpStream::connect(("127.0.0.1", port)).expect("connect loopback");
        stream.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        let has_host = extra_headers
            .iter()
            .any(|(k, _)| k.eq_ignore_ascii_case("host"));
        let mut req = format!("{method} {target} HTTP/1.1\r\n");
        if !has_host {
            req.push_str(&format!("Host: 127.0.0.1:{port}\r\n"));
        }
        for (k, v) in extra_headers {
            req.push_str(&format!("{k}: {v}\r\n"));
        }
        req.push_str(&format!(
            "Content-Length: {}\r\nConnection: close\r\n\r\n",
            body.len()
        ));
        stream.write_all(req.as_bytes()).unwrap();
        if !body.is_empty() {
            stream.write_all(body).unwrap();
        }
        stream.flush().unwrap();

        let mut raw = Vec::new();
        stream.read_to_end(&mut raw).unwrap();
        let split = raw
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("valid HTTP response headers");
        let head_str = std::str::from_utf8(&raw[..split]).unwrap();
        let mut lines = head_str.split("\r\n");
        let status_line = lines.next().unwrap();
        let status = status_line
            .split_whitespace()
            .nth(1)
            .unwrap()
            .parse::<u16>()
            .unwrap();
        let mut headers = HashMap::new();
        for l in lines {
            if let Some((k, v)) = l.split_once(':') {
                headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
            }
        }
        let raw_body = &raw[split + 4..];
        let body = if headers
            .get("transfer-encoding")
            .is_some_and(|v| v.to_ascii_lowercase().contains("chunked"))
        {
            let mut decoded = Vec::new();
            let mut pos = 0usize;
            while pos < raw_body.len() {
                let Some(rel_end) = raw_body[pos..].windows(2).position(|w| w == b"\r\n") else {
                    break;
                };
                let size_str = std::str::from_utf8(&raw_body[pos..pos + rel_end])
                    .unwrap_or("0")
                    .split(';')
                    .next()
                    .unwrap_or("0")
                    .trim();
                let chunk_len = usize::from_str_radix(size_str, 16).unwrap_or(0);
                pos += rel_end + 2;
                if chunk_len == 0 {
                    break;
                }
                let end = (pos + chunk_len).min(raw_body.len());
                decoded.extend_from_slice(&raw_body[pos..end]);
                pos = (end + 2).min(raw_body.len());
            }
            decoded
        } else {
            raw_body.to_vec()
        };
        RawHttpResp {
            status,
            headers,
            body,
        }
    }

    #[test]
    fn cross_platform_qpproj_uri_resolution() {
        let proj_dir = Path::new("/projects/demo");
        assert_eq!(
            project::resolve_qupath_uri("file:///Users/alice/My%20Slide.ome.tif", proj_dir),
            PathBuf::from("/Users/alice/My Slide.ome.tif")
        );
        assert_eq!(
            project::resolve_qupath_uri("slides/sample%201.ome.tif", proj_dir),
            PathBuf::from("/projects/demo/slides/sample 1.ome.tif")
        );
        // UNC path handling
        let unc = project::resolve_qupath_uri("file://hospital-nas/pathology/slide%20A.ome.tif", proj_dir);
        if cfg!(windows) {
            assert_eq!(unc, PathBuf::from(r"\\hospital-nas\pathology\slide A.ome.tif"));
        } else {
            assert_eq!(unc, PathBuf::from("//hospital-nas/pathology/slide A.ome.tif"));
        }
    }

    #[test]
    fn full_end_to_end_http_api_and_nvme_tile_cache_hit() {
        let base = std::env::temp_dir().join(format!(
            "qupath_desktop_e2e_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("TestProject");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(proj_dir.join("classifiers").join("object_classifiers")).unwrap();

        let tiff_path = proj_dir.join("slide_10ch.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);

        let qprust_path = proj_dir.join("data").join("1").join("data.qprust");
        write_synthetic_qprust(&qprust_path);

        // Write QuPath v0.6 project.qpproj with relative URI
        let qpproj_path = proj_dir.join("project.qpproj");
        let qpproj = json!({
            "version": "0.6.0",
            "images": [
                {
                    "serverBuilder": {
                        "builderType": "uri",
                        "providerClassName": "qupath.lib.images.servers.bioformats.BioFormatsServerBuilder",
                        "uri": "slide_10ch.ome.tif",
                        "args": ["--series", "0"]
                    },
                    "entryID": 1,
                    "imageName": "Synthetic 10ch F32",
                    "metadata": { "patient": "P001" }
                }
            ]
        });
        fs::write(&qpproj_path, serde_json::to_vec_pretty(&qpproj).unwrap()).unwrap();

        // Write an OpenCV RTrees classifier JSON (using v0.6 swapped intensity name "Cell: CD3: Mean"
        // to also exercise v0.5 <-> v0.6 measurement name compatibility!)
        let rtrees_json = json!({
            "object_classifier_type": "OpenCVMLClassifier",
            "filter": "CELLS",
            "featureExtractor": {
                "measurements": ["Cell: CD3: Mean", "Nucleus: Area"]
            },
            "pathClasses": [
                { "name": "CD3-", "color": [100, 100, 220] },
                { "name": "CD3+", "color": [0, 220, 80] }
            ],
            "classifier": {
                "class": "RTrees",
                "statmodel": {
                    "opencv_ml_rtrees": {
                        "is_classifier": 1,
                        "class_labels": [0, 1],
                        "trees": [
                            {
                                "nodes": [
                                    { "depth": 0, "splits": [{ "var": 0, "le": 100.0 }] },
                                    { "depth": 1, "norm_class_idx": 0 },
                                    { "depth": 1, "norm_class_idx": 1 }
                                ]
                            }
                        ]
                    }
                }
            }
        });
        fs::write(
            proj_dir
                .join("classifiers")
                .join("object_classifiers")
                .join("CD3_RTrees.json"),
            serde_json::to_vec_pretty(&rtrees_json).unwrap(),
        )
        .unwrap();

        // Start headless loopback server
        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, None).expect("start server");

        // 1. Security checks: bad Host -> 421, cross-site Origin -> 403, missing session cookie -> 403
        let r_host = http_call(port, "GET", "/health", &[("Host", "evil.example:9999")], &[]);
        assert_eq!(r_host.status, 421);

        let r_origin = http_call(
            port,
            "GET",
            "/api/status",
            &[("Origin", "https://evil.example")],
            &[],
        );
        assert_eq!(r_origin.status, 403);

        let r_unauth = http_call(port, "GET", "/api/status", &[], &[]);
        assert_eq!(r_unauth.status, 403);

        // 2. Same-origin session cookie bootstrap on GET /
        let r_root = http_call(port, "GET", "/", &[], &[]);
        assert_eq!(r_root.status, 200);
        let set_cookie = r_root
            .headers
            .get("set-cookie")
            .expect("Set-Cookie header on /");
        assert!(set_cookie.contains("HttpOnly") && set_cookie.contains("SameSite=Strict"));
        let cookie_pair = set_cookie.split(';').next().unwrap().to_string();
        let auth_hdr = [("Cookie", cookie_pair.as_str())];

        // 3. GET /api/status
        let r_status = http_call(port, "GET", "/api/status", &auth_hdr, &[]);
        assert_eq!(r_status.status, 200);
        let status_v: Value = serde_json::from_slice(&r_status.body).unwrap();
        assert_eq!(status_v["version"], env!("CARGO_PKG_VERSION"));
        assert!(status_v["current_project_path"].is_null());

        // 4. POST /api/project/open
        let open_body = json!({ "path": qpproj_path.to_string_lossy() }).to_string();
        let r_open = http_call(port, "POST", "/api/project/open", &auth_hdr, open_body.as_bytes());
        assert_eq!(r_open.status, 200, "open failed: {}", String::from_utf8_lossy(&r_open.body));
        let open_v: Value = serde_json::from_slice(&r_open.body).unwrap();
        assert_eq!(open_v["entries"].as_array().unwrap().len(), 1);
        assert_eq!(open_v["classifiers"][0]["name"], "CD3_RTrees");
        assert_eq!(open_v["classifiers"][0]["kind"], "rtrees");

        // 5. GET /api/slide/0/info
        let r_info = http_call(port, "GET", "/api/slide/0/info", &auth_hdr, &[]);
        assert_eq!(r_info.status, 200);
        let info_v: Value = serde_json::from_slice(&r_info.body).unwrap();
        assert_eq!(info_v["width"], 1088);
        assert_eq!(info_v["height"], 1024);
        assert_eq!(info_v["n_channels"], 10);
        assert_eq!(info_v["pixel_type"], "FLOAT32");
        assert_eq!(info_v["overview_level"], 1);
        assert_eq!(info_v["object_counts"]["annotations"], 1);
        assert_eq!(info_v["object_counts"]["cells"], 20);

        // 6. GET /api/slide/0/overview-raw (16-byte LE header + exact float32 values)
        let r_ov = http_call(
            port,
            "GET",
            "/api/slide/0/overview-raw?z=0&t=0&channels=0,5,9",
            &auth_hdr,
            &[],
        );
        assert_eq!(r_ov.status, 200);
        assert_eq!(r_ov.body.len(), 16 + 136 * 128 * 3 * 4);
        let ov_w = u32::from_le_bytes(r_ov.body[0..4].try_into().unwrap());
        let ov_h = u32::from_le_bytes(r_ov.body[4..8].try_into().unwrap());
        let ov_c = u32::from_le_bytes(r_ov.body[8..12].try_into().unwrap());
        let ov_pt = u32::from_le_bytes(r_ov.body[12..16].try_into().unwrap());
        assert_eq!((ov_w, ov_h, ov_c, ov_pt), (136, 128, 3, api::WIRE_FLOAT32));
        // Verify exact float at (x=7, y=4) in requested channel 1 (slide channel 5) at level 1:
        let plane_f32_off = 16 + (136 * 128 * 4) + ((4 * 136 + 7) * 4);
        let got_f32 = f32::from_le_bytes(r_ov.body[plane_f32_off..plane_f32_off + 4].try_into().unwrap());
        let expected_f32 = 5.0 * 100.0 + 7.0 + 4.0 * 0.25 + 0.5;
        assert!((got_f32 - expected_f32).abs() < 1e-5, "got {got_f32}, expected {expected_f32}");

        // 7. GET /api/slide/0/tile-raw (Level 0 edge tile tx=2, ty=1: actual dims 64 x 512 -> SMB -> TILE_RAM -> evict -> NVMe cache/tiles/ hit!)
        let tile_url = "/api/slide/0/tile-raw?level=0&tx=2&ty=1&z=0&t=0&channels=0,2,9";
        let r_t1 = http_call(port, "GET", tile_url, &auth_hdr, &[]);
        assert_eq!(r_t1.status, 200);
        assert_eq!(r_t1.body.len(), 16 + 64 * 512 * 3 * 4);
        let t_w = u32::from_le_bytes(r_t1.body[0..4].try_into().unwrap());
        let t_h = u32::from_le_bytes(r_t1.body[4..8].try_into().unwrap());
        let t_c = u32::from_le_bytes(r_t1.body[8..12].try_into().unwrap());
        let t_pt = u32::from_le_bytes(r_t1.body[12..16].try_into().unwrap());
        assert_eq!((t_w, t_h, t_c, t_pt), (64, 512, 3, api::WIRE_FLOAT32));
        assert_eq!(r_t1.headers.get("x-tile-cache").map(String::as_str), Some("smb"));
        // Verify pixel (rx=3, ry=2) -> global (1027, 514) -> (x&63=3, y&63=2) in requested channel 2 (slide channel 9), level 0:
        let tp_off = 16 + (2 * 64 * 512 * 4) + ((2 * 64 + 3) * 4);
        let tile_f32 = f32::from_le_bytes(r_t1.body[tp_off..tp_off + 4].try_into().unwrap());
        let exp_tile_f32 = 9.0 * 100.0 + 3.0 + 2.0 * 0.25;
        assert!((tile_f32 - exp_tile_f32).abs() < 1e-5);

        // Second fetch immediately hits TILE_RAM
        let r_t2 = http_call(port, "GET", tile_url, &auth_hdr, &[]);
        assert_eq!(r_t2.status, 200);
        assert_eq!(r_t2.headers.get("x-tile-cache").map(String::as_str), Some("tile-ram"));

        // Wait briefly for async zstd tile writer to finish, evict TILE_RAM, verify NVMe disk cache hit!
        let slide_arc = state.slides.get_or_open_slide(0).unwrap();
        let disk_tile_path = qupath_rust_core::cache::tile_cache_path(
            slide_arc.file_identity_hash(),
            0,
            2,
            1,
            0,
            0,
        )
        .expect("cache root active");
        for _ in 0..50 {
            if disk_tile_path.is_file() {
                break;
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(disk_tile_path.is_file(), "NVMe tile cache file should be written asynchronously");
        evict_handle_tile_ram_only(slide_arc.handle_id);

        let r_t3 = http_call(port, "GET", tile_url, &auth_hdr, &[]);
        assert_eq!(r_t3.status, 200);
        assert_eq!(
            r_t3.headers.get("x-tile-cache").map(String::as_str),
            Some("disk-nvme"),
            "after TILE_RAM eviction, tile must be served from NVMe cache/tiles/"
        );
        assert_eq!(r_t3.body, r_t1.body, "NVMe cached tile bytes must match SMB read bit-for-bit");

        // 8. GET /api/slide/0/histograms
        let r_hist = http_call(port, "GET", "/api/slide/0/histograms?z=0&t=0", &auth_hdr, &[]);
        assert_eq!(r_hist.status, 200);
        let hist_v: Value = serde_json::from_slice(&r_hist.body).unwrap();
        assert_eq!(hist_v["channels"].as_array().unwrap().len(), 10);
        assert_eq!(hist_v["channels"][0]["bins"].as_array().unwrap().len(), 256);

        // 9. GET /api/slide/0/thumbnail.png
        let r_thumb = http_call(port, "GET", "/api/slide/0/thumbnail.png?z=0&t=0", &auth_hdr, &[]);
        assert_eq!(r_thumb.status, 200);
        assert_eq!(&r_thumb.body[0..8], &[137, 80, 78, 71, 13, 10, 26, 10]);

        // 10. GET /api/slide/0/overlay-tile
        let r_ov_tile = http_call(
            port,
            "GET",
            "/api/slide/0/overlay-tile?x=0&y=0&w=128&h=128&ds=1&z=0&t=0&flags=7&fill_alpha=96",
            &auth_hdr,
            &[],
        );
        assert_eq!(r_ov_tile.status, 200);
        assert_eq!(r_ov_tile.body.len(), 128 * 128 * 4);
        assert_eq!(r_ov_tile.headers.get("x-width").map(String::as_str), Some("128"));
        assert_eq!(r_ov_tile.headers.get("x-drawn").map(String::as_str), Some("20"));
        assert!(r_ov_tile.body.iter().any(|&b| b != 0), "overlay tile must have rendered pixels");

        // 11. GET /api/slide/0/cells-vector & GET /api/slide/0/hit-test
        let r_vec = http_call(
            port,
            "GET",
            "/api/slide/0/cells-vector?min_x=0&min_y=0&max_x=128&max_y=128&z=0&t=0&max=100",
            &auth_hdr,
            &[],
        );
        assert_eq!(r_vec.status, 200);
        let vec_v: Value = serde_json::from_slice(&r_vec.body).unwrap();
        assert_eq!(vec_v["count"], 20);
        assert!(vec_v["cells"][0]["nucleus"].is_array());

        let r_hit = http_call(port, "GET", "/api/slide/0/hit-test?x=25&y=25&z=0&t=0", &auth_hdr, &[]);
        assert_eq!(r_hit.status, 200);
        let hit_v: Value = serde_json::from_slice(&r_hit.body).unwrap();
        assert_eq!(hit_v["hit"]["kind"], "cell");
        assert_eq!(hit_v["hit"]["measurements"].as_array().unwrap().len(), 2);

        // 12. GET /api/slide/0/annotations (ds=1 vs ds=4 RDP decimation) + POST add & delete
        let r_anns_1 = http_call(port, "GET", "/api/slide/0/annotations?z=0&t=0&ds=1.0", &auth_hdr, &[]);
        let anns_1_v: Value = serde_json::from_slice(&r_anns_1.body).unwrap();
        let full_pts = anns_1_v["annotations"][0]["rings"][0].as_array().unwrap().len();
        assert_eq!(full_pts, 64);

        let r_anns_4 = http_call(port, "GET", "/api/slide/0/annotations?z=0&t=0&ds=4.0", &auth_hdr, &[]);
        let anns_4_v: Value = serde_json::from_slice(&r_anns_4.body).unwrap();
        let dec_pts = anns_4_v["annotations"][0]["rings"][0].as_array().unwrap().len();
        assert!(dec_pts < full_pts, "RDP decimation should reduce vertex count ({dec_pts} < {full_pts})");

        let add_body = json!({
            "action": "add",
            "name": "ROI 2",
            "class_name": "Stroma",
            "rings": [[[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]]]
        })
        .to_string();
        let r_add = http_call(port, "POST", "/api/slide/0/annotations", &auth_hdr, add_body.as_bytes());
        assert_eq!(r_add.status, 200);
        let add_v: Value = serde_json::from_slice(&r_add.body).unwrap();
        let new_id = add_v["annotation"]["id"].as_str().unwrap().to_string();
        assert_eq!(add_v["annotations_count"], 2);

        let del_body = json!({ "action": "delete", "id": new_id }).to_string();
        let r_del = http_call(port, "POST", "/api/slide/0/annotations", &auth_hdr, del_body.as_bytes());
        assert_eq!(r_del.status, 200);
        let del_v: Value = serde_json::from_slice(&r_del.body).unwrap();
        assert_eq!(del_v["annotations_count"], 1);

        // Restore the original IDs and exact (undecimated) paths, even after a delete.
        let history = |action: &str| http_call(port, "POST", &format!("/api/slide/0/{action}"), &auth_hdr, &[]);
        let annotations = || -> Value {
            let r = http_call(port, "GET", "/api/slide/0/annotations", &auth_hdr, &[]);
            serde_json::from_slice(&r.body).unwrap()
        };
        assert_eq!(history("undo").status, 200);
        assert_eq!(annotations()["annotations"][1], add_v["annotation"]);
        assert_eq!(history("undo").status, 200);
        assert_eq!(annotations()["annotations"], anns_1_v["annotations"]);
        assert_eq!(history("undo").status, 409);
        assert_eq!(history("redo").status, 200);
        assert_eq!(annotations()["annotations"][1]["id"], new_id);
        assert_eq!(history("redo").status, 200);
        assert_eq!(annotations()["annotations"], anns_1_v["annotations"]);
        assert_eq!(history("redo").status, 409);

        // 13. POST /api/slide/0/classify (RTrees classifier on 20 cells: 10 CD3-, 10 CD3+)
        let cls_body = json!({ "classifier_name": "CD3_RTrees" }).to_string();
        let r_cls = http_call(port, "POST", "/api/slide/0/classify", &auth_hdr, cls_body.as_bytes());
        assert_eq!(r_cls.status, 200, "classify failed: {}", String::from_utf8_lossy(&r_cls.body));
        let cls_v: Value = serde_json::from_slice(&r_cls.body).unwrap();
        assert_eq!(cls_v["classified_count"], 20);
        assert!(cls_v["missing_features"].as_array().unwrap().is_empty());
        let cc = cls_v["class_counts"].as_array().unwrap();
        let cd3_pos = cc.iter().find(|e| e["name"] == "CD3+").unwrap()["count"].as_u64().unwrap();
        let cd3_neg = cc.iter().find(|e| e["name"] == "CD3-").unwrap()["count"].as_u64().unwrap();
        assert_eq!((cd3_pos, cd3_neg), (10, 10));

        // 14. POST /api/slide/0/threshold-tissue
        let thr_body = json!({
            "channel": 0,
            "threshold": 30.0,
            "min_area_px": 100.0,
            "class_name": "Tissue"
        })
        .to_string();
        let r_thr = http_call(port, "POST", "/api/slide/0/threshold-tissue", &auth_hdr, thr_body.as_bytes());
        assert_eq!(r_thr.status, 200);
        let thr_v: Value = serde_json::from_slice(&r_thr.body).unwrap();
        assert!(thr_v["polygons_count"].as_u64().unwrap() >= 1);

        // 15. GET /api/slide/0/measurements & GET /api/slide/0/export-csv
        let r_meas = http_call(
            port,
            "GET",
            "/api/slide/0/measurements?kind=cells&offset=0&limit=5&class_filter=CD3%2B",
            &auth_hdr,
            &[],
        );
        assert_eq!(r_meas.status, 200);
        let meas_v: Value = serde_json::from_slice(&r_meas.body).unwrap();
        assert_eq!(meas_v["total"], 10);
        assert_eq!(meas_v["rows"].as_array().unwrap().len(), 5);

        let r_csv = http_call(port, "GET", "/api/slide/0/export-csv?kind=cells", &auth_hdr, &[]);
        assert_eq!(r_csv.status, 200);
        let csv_str = String::from_utf8(r_csv.body).unwrap();
        let csv_lines: Vec<&str> = csv_str.lines().collect();
        assert_eq!(csv_lines.len(), 21); // header + 20 cells
        assert!(csv_lines[0].contains("CD3: Cell: Mean"));
        assert!(csv_str.contains("CD3+"));

        // 16. POST /api/slide/0/display & POST /api/slide/0/save (roundtrips to data/1/data.qpdata!)
        let disp_body = json!({
            "channels": [{ "index": 0, "min": 5.0, "max": 95.0, "visible": true }]
        })
        .to_string();
        let r_disp = http_call(port, "POST", "/api/slide/0/display", &auth_hdr, disp_body.as_bytes());
        assert_eq!(r_disp.status, 200);

        let r_save = http_call(port, "POST", "/api/slide/0/save", &auth_hdr, b"{}");
        assert_eq!(r_save.status, 200, "save failed: {}", String::from_utf8_lossy(&r_save.body));
        let save_v: Value = serde_json::from_slice(&r_save.body).unwrap();
        assert!(Path::new(save_v["qpdata_path"].as_str().unwrap()).is_file());

        // Verify dirty is cleared after save
        let r_info_after = http_call(port, "GET", "/api/slide/0/info", &auth_hdr, &[]);
        let info_after: Value = serde_json::from_slice(&r_info_after.body).unwrap();
        assert_eq!(info_after["dirty"], false);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
        let _ = fs::remove_file(&disk_tile_path);
    }

    #[test]
    fn composite_threshold_classifier_and_wkb_subtract_artefact() {
        // Verify WKB encode/decode roundtrip with interior hole
        let ext = vec![[0.0f32, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]];
        let hole = vec![[25.0f32, 25.0], [75.0, 25.0], [75.0, 75.0], [25.0, 75.0]];
        let wkb = geometry::encode_wkb_rings(&[ext.clone(), hole.clone()], &[false, true]);
        let (rings, holes) = geometry::parse_wkb_all_rings(&wkb);
        assert_eq!(rings.len(), 2);
        assert_eq!(holes, vec![false, true]);
        assert!(geometry::point_in_rings(10.0, 10.0, &rings));
        assert!(!geometry::point_in_rings(50.0, 50.0, &rings), "point inside hole must be excluded");

        // Verify CompositeClassifier merging ("CD3+: Large")
        let comp_json = json!({
            "object_classifier_type": "CompositeClassifier",
            "classifiers": [
                {
                    "object_classifier_type": "SimpleClassifier",
                    "filter": "CELLS",
                    "function": {
                        "measurement": "CD3: Cell: Mean",
                        "threshold": 100.0,
                        "pathClassAbove": { "name": "CD3+", "color": [0, 255, 0] }
                    }
                },
                {
                    "object_classifier_type": "SimpleClassifier",
                    "filter": "CELLS",
                    "function": {
                        "measurement": "Nucleus: Area",
                        "threshold": 50.0,
                        "pathClassAbove": { "name": "Large", "color": [255, 200, 0] }
                    }
                }
            ]
        });
        let parsed = classifier::parse_classifier_json(&comp_json).unwrap();
        let tmp = std::env::temp_dir().join(format!("qupath_comp_test_{}.qprust", std::process::id()));
        write_synthetic_qprust(&tmp);
        let store = qupath_rust_core::qpdata::QpRustStore::open(&tmp, 0, 0).unwrap();
        let meta: slides::StoreMetaParsed = serde_json::from_slice(store.meta_json()).unwrap();
        let outcome = classifier::run_classifier_on_store(&store, &meta.measSchemas, &[], &[], &parsed).unwrap();
        assert!(outcome.missing_features.is_empty());
        let merged_id = outcome
            .updated_classes
            .iter()
            .position(|c| c.name == "CD3+: Large")
            .expect("CompositeClassifier must merge classes as 'CD3+: Large'") as i32;
        let merged_count = outcome
            .new_class_indices
            .iter()
            .filter(|&&c| c == merged_id)
            .count();
        assert_eq!(merged_count, 10);
        let _ = fs::remove_file(&tmp);
    }

    #[test]
    fn dropped_folder_and_custom_qpproj_selection() {
        let base = std::env::temp_dir().join(format!("qupath_drop_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let custom_dir = base.join("custom_proj");
        let default_dir = base.join("default_proj");
        fs::create_dir_all(&custom_dir).unwrap();
        fs::create_dir_all(&default_dir).unwrap();

        let custom_qpproj = custom_dir.join("Project with artefact removal_second.qpproj");
        fs::write(&custom_qpproj, br#"{"version":"0.7.0","images":[]}"#).unwrap();

        let def_qpproj = default_dir.join("project.qpproj");
        let alt_qpproj = default_dir.join("other.qpproj");
        fs::write(&alt_qpproj, br#"{"version":"0.7.0","images":[]}"#).unwrap();
        fs::write(&def_qpproj, br#"{"version":"0.7.0","images":[]}"#).unwrap();

        let slide_file = base.join("sample.ome.tif");
        fs::write(&slide_file, b"fake").unwrap();

        // Dropping a folder with a custom-named .qpproj resolves to that .qpproj
        assert_eq!(project::find_qpproj_in_dir(&custom_dir), Some(custom_qpproj.clone()));
        assert_eq!(project::select_dropped_path(&[custom_dir.clone()]), Some(custom_qpproj.clone()));
        let loaded = project::open_project_or_slide(&custom_dir).unwrap();
        assert_eq!(PathBuf::from(&loaded.path), custom_qpproj);

        // project.qpproj takes precedence over other .qpproj files in the same folder
        assert_eq!(project::find_qpproj_in_dir(&default_dir), Some(def_qpproj.clone()));

        // Direct .qpproj takes precedence over a slide file when multiple items are dropped
        assert_eq!(
            project::select_dropped_path(&[slide_file.clone(), custom_qpproj.clone()]),
            Some(custom_qpproj.clone())
        );
        // Standalone slide selected when only slide dropped
        assert_eq!(project::select_dropped_path(&[slide_file.clone()]), Some(slide_file));

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn thumbnail_fast_path_and_f16_resized_overview() {
        let base = std::env::temp_dir().join(format!("qupath_step_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data/1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);

        // Place a QuPath-style pre-rendered thumbnail.jpg in data/1/
        let fake_jpg = b"\xff\xd8\xff\xe0FAKE_JPEG_THUMBNAIL\xff\xd9";
        fs::write(proj_dir.join("data/1/thumbnail.jpg"), fake_jpg).unwrap();

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": {
                    "builderType": "uri",
                    "uri": "slide.ome.tif"
                }
            }]
        });
        let qpproj_path = proj_dir.join("CustomName.qpproj");
        fs::write(&qpproj_path, serde_json::to_vec_pretty(&qpproj).unwrap()).unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let auth_hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // 1. Thumbnail endpoint serves data/1/thumbnail.jpg directly without opening the slide
        let r_thumb = http_call(port, "GET", "/api/slide/0/thumbnail.png", &auth_hdr, &[]);
        assert_eq!(r_thumb.status, 200);
        assert_eq!(r_thumb.body, fake_jpg);

        // 1b. Live thumbnail (`live=1`, used by minimap) skips thumbnail.jpg and renders a PNG
        let r_live_thumb = http_call(port, "GET", "/api/slide/0/thumbnail.png?live=1", &auth_hdr, &[]);
        assert_eq!(r_live_thumb.status, 200);
        assert!(r_live_thumb.body.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 2. Resized + F16 overview-raw returns WIRE_FLOAT16 (4) with capped max_dim and valid decoded pixels
        let r_ov = http_call(
            port,
            "GET",
            "/api/slide/0/overview-raw?z=0&t=0&channels=0,1,2,3&max_dim=64&f16=1",
            &auth_hdr,
            &[],
        );
        assert_eq!(r_ov.status, 200);
        assert!(r_ov.body.len() >= 16);
        let w = u32::from_le_bytes(r_ov.body[0..4].try_into().unwrap());
        let h = u32::from_le_bytes(r_ov.body[4..8].try_into().unwrap());
        let nc = u32::from_le_bytes(r_ov.body[8..12].try_into().unwrap());
        let ptype = u32::from_le_bytes(r_ov.body[12..16].try_into().unwrap());
        assert_eq!(w.max(h), 64);
        assert_eq!(nc, 4);
        assert_eq!(ptype, api::WIRE_FLOAT16);
        assert_eq!(r_ov.body.len(), 16 + (w as usize) * (h as usize) * 4 * 2);

        // Verify F16 pixels decode cleanly to finite non-zero values matching synthetic data (> 1.0)
        let mut max_decoded = 0.0f32;
        for chunk in r_ov.body[16..].chunks_exact(2) {
            let v = qupath_rust_core::tiff::f16_bits_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]));
            assert!(v.is_finite(), "decoded F16 value must be finite");
            if v > max_decoded {
                max_decoded = v;
            }
        }
        assert!(max_decoded > 1.0, "expected non-trivial synthetic pixel signal, got {max_decoded}");

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn background_preloaded_slide_gets_auto_ranged_display_stats() {
        let base = std::env::temp_dir().join(format!("qupath_preload_stats_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff0 = proj_dir.join("slide0.ome.tif");
        let tiff1 = proj_dir.join("slide1.ome.tif");
        let tiff2 = proj_dir.join("slide2.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff0);
        write_synthetic_10ch_f32_bigtiff(&tiff1);
        write_synthetic_10ch_f32_bigtiff(&tiff2);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [
                {
                    "entryID": 1,
                    "imageName": "slide0.ome.tif",
                    "serverBuilder": { "builderType": "uri", "uri": "slide0.ome.tif" }
                },
                {
                    "entryID": 2,
                    "imageName": "slide1.ome.tif",
                    "serverBuilder": { "builderType": "uri", "uri": "slide1.ome.tif" }
                },
                {
                    "entryID": 3,
                    "imageName": "slide2.ome.tif",
                    "serverBuilder": { "builderType": "uri", "uri": "slide2.ome.tif" }
                }
            ]
        });
        fs::write(proj_dir.join("project.qpproj"), serde_json::to_vec_pretty(&qpproj).unwrap()).unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let auth_hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // Open Slide 0 (which triggers background neighbor preload of Slide 1 after 500ms)
        let r_info0 = http_call(port, "GET", "/api/slide/0/info", &auth_hdr, &[]);
        assert_eq!(r_info0.status, 200);
        // Second call on Slide 0 (cache hit!) must never deadlock `self.slides`
        let r_ov0 = http_call(port, "GET", "/api/slide/0/overview-raw?z=0&t=0&channels=0&f16=1", &auth_hdr, &[]);
        assert_eq!(r_ov0.status, 200);
        // Wait for background neighbor preload to populate Slide 1
        std::thread::sleep(std::time::Duration::from_millis(800));

        // Fetch Slide 1 info (preloaded cache hit -> triggers preload of Slide 2!) and verify no deadlock + auto-ranged stats
        let r_info1 = http_call(port, "GET", "/api/slide/1/info", &auth_hdr, &[]);
        assert_eq!(r_info1.status, 200);
        let r_ov1 = http_call(port, "GET", "/api/slide/1/overview-raw?z=0&t=0&channels=0&f16=1", &auth_hdr, &[]);
        assert_eq!(r_ov1.status, 200);
        let info1: Value = serde_json::from_slice(&r_info1.body).unwrap();
        let ch0 = &info1["channels"][0];
        let max0 = ch0["max"].as_f64().unwrap();
        assert!(
            max0 > 5.0,
            "preloaded Slide 1 ch0 max should reflect overview stats (> 5.0), got {max0}"
        );

        // Step to Slide 2 as well
        let r_info2 = http_call(port, "GET", "/api/slide/2/info", &auth_hdr, &[]);
        assert_eq!(r_info2.status, 200);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn thumbnail_disk_cache_invalidates_after_display_change() {
        let base = std::env::temp_dir().join(format!("qupath_thumb_disp_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(&proj_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        let qpproj_path = proj_dir.join("project.qpproj");
        fs::write(&qpproj_path, serde_json::to_vec_pretty(&qpproj).unwrap()).unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let auth_hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // 1. Fetch thumbnail while slide is closed -> writes disk cache keyed with disp=none
        let r_before = http_call(port, "GET", "/api/slide/0/thumbnail.png", &auth_hdr, &[]);
        assert_eq!(r_before.status, 200);
        assert!(r_before.body.starts_with(b"\x89PNG\r\n\x1a\n"));

        // 2. Save drastically different B&C display settings (only channel 0 red, min=0, max=1)
        let disp_body = json!({
            "channels": [
                { "index": 0, "color": -65536, "min": 0.0, "max": 1.0, "visible": true },
                { "index": 1, "color": -16711936, "min": 0.0, "max": 1.0, "visible": false },
                { "index": 2, "color": -16776961, "min": 0.0, "max": 1.0, "visible": false },
                { "index": 3, "color": -1, "min": 0.0, "max": 1.0, "visible": false },
                { "index": 4, "color": -1, "min": 0.0, "max": 1.0, "visible": false },
                { "index": 5, "color": -1, "min": 0.0, "max": 1.0, "visible": false }
            ]
        })
        .to_string();
        let r_disp = http_call(port, "POST", "/api/slide/0/display", &auth_hdr, disp_body.as_bytes());
        assert_eq!(r_disp.status, 200);

        // 3. Re-open the project to evict all open slides from RAM (simulating restart/eviction)
        let open_body = json!({ "path": qpproj_path.to_string_lossy() }).to_string();
        let r_reopen = http_call(port, "POST", "/api/project/open", &auth_hdr, open_body.as_bytes());
        assert_eq!(r_reopen.status, 200);

        // 4. Fetch thumbnail while slide is closed again -> must NOT serve stale disp=none cache
        let r_after = http_call(port, "GET", "/api/slide/0/thumbnail.png", &auth_hdr, &[]);
        assert_eq!(r_after.status, 200);
        assert!(r_after.body.starts_with(b"\x89PNG\r\n\x1a\n"));
        assert_ne!(
            r_before.body, r_after.body,
            "thumbnail disk cache must invalidate after persisted B&C display settings change"
        );

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn overlapping_project_opens_keep_latest_project() {
        let base = std::env::temp_dir().join(format!("qupath_open_seq_{}", std::process::id()));
        let _ = fs::remove_dir_all(&base);
        let dir_a = base.join("proj_a");
        let dir_b = base.join("proj_b");
        let data_dir = base.join("appdata");
        fs::create_dir_all(&dir_a).unwrap();
        fs::create_dir_all(&dir_b).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let proj_a_path = dir_a.join("project.qpproj");
        let proj_b_path = dir_b.join("project.qpproj");
        fs::write(&proj_a_path, br#"{"version":"0.7.0","images":[]}"#).unwrap();
        fs::write(&proj_b_path, br#"{"version":"0.7.0","images":[]}"#).unwrap();

        // Start WITH initial_project (matching `--project <path>`) so project_open_gen starts at 1
        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_a_path)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let auth_hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // 1. Startup project open from fresh page session (`seq: 1`) must succeed with 200 (not 409!)
        let open_startup = json!({
            "path": proj_a_path.to_string_lossy(),
            "client_id": "tab-1",
            "seq": 1
        })
        .to_string();
        let r_startup = http_call(port, "POST", "/api/project/open", &auth_hdr, open_startup.as_bytes());
        assert_eq!(r_startup.status, 200, "startup seq=1 must not clash with server initial_project");

        // 2. Direct SlideManager out-of-order commit: gen 1 starts, gen 2 starts & commits, gen 1 finishes last
        let g1 = state.slides.begin_project_open(Some("tab-1"), Some(2)).unwrap();
        let g2 = state.slides.begin_project_open(Some("tab-1"), Some(3)).unwrap();
        let loaded_a = project::open_project_or_slide(&proj_a_path).unwrap();
        let loaded_b = project::open_project_or_slide(&proj_b_path).unwrap();
        assert!(state.slides.commit_project_if_latest(g2, loaded_b));
        assert!(!state.slides.commit_project_if_latest(g1, loaded_a));
        assert_eq!(
            PathBuf::from(state.slides.current_project().unwrap().path),
            proj_b_path
        );

        // 3. HTTP endpoint rejects stale seq from the same client session (`seq: 2` after `seq: 4`) with 409
        let open_b = json!({
            "path": proj_b_path.to_string_lossy(),
            "client_id": "tab-1",
            "seq": 4
        })
        .to_string();
        let r_b = http_call(port, "POST", "/api/project/open", &auth_hdr, open_b.as_bytes());
        assert_eq!(r_b.status, 200);

        let open_a_stale = json!({
            "path": proj_a_path.to_string_lossy(),
            "client_id": "tab-1",
            "seq": 2
        })
        .to_string();
        let r_a = http_call(port, "POST", "/api/project/open", &auth_hdr, open_a_stale.as_bytes());
        assert_eq!(r_a.status, 409);

        let r_status = http_call(port, "GET", "/api/status", &auth_hdr, &[]);
        let status_v: Value = serde_json::from_slice(&r_status.body).unwrap();
        assert_eq!(
            PathBuf::from(status_v["current_project_path"].as_str().unwrap()),
            proj_b_path
        );

        // 4. Page reload / new client session (`tab-2`) starting again at `seq: 1` must succeed with 200
        let open_reloaded = json!({
            "path": proj_a_path.to_string_lossy(),
            "client_id": "tab-2",
            "seq": 1
        })
        .to_string();
        let r_reloaded = http_call(port, "POST", "/api/project/open", &auth_hdr, open_reloaded.as_bytes());
        assert_eq!(r_reloaded.status, 200, "reloaded frontend starting at seq=1 must succeed");
        let r_status2 = http_call(port, "GET", "/api/status", &auth_hdr, &[]);
        let status_v2: Value = serde_json::from_slice(&r_status2.body).unwrap();
        assert_eq!(
            PathBuf::from(status_v2["current_project_path"].as_str().unwrap()),
            proj_a_path
        );

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn update_apply_refused_when_dirty_and_constant_histogram_and_fresh_classifiers() {
        let base = std::env::temp_dir().join(format!(
            "qupath_desktop_regress_review_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let proj_dir = base.join("proj");
        let cls_dir = proj_dir.join("classifiers").join("object_classifiers");
        let data_dir = base.join("data");
        fs::create_dir_all(&cls_dir).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        // Build a 1-channel constant FLOAT32 TIFF where every pixel == 100.0
        let tiff_path = base.join("const100.ome.tif");
        {
            let w: u32 = 16;
            let h: u32 = 16;
            let pixel_bytes: Vec<u8> = (0..(w * h))
                .flat_map(|_| 100.0f32.to_le_bytes())
                .collect();
            let data_off = 8u32;
            let ifd_off = data_off + pixel_bytes.len() as u32;
            let mut out = Vec::new();
            out.extend_from_slice(b"II");
            out.extend_from_slice(&42u16.to_le_bytes());
            out.extend_from_slice(&ifd_off.to_le_bytes());
            out.extend_from_slice(&pixel_bytes);
            let entries: [(u16, u16, u32, u32); 10] = [
                (256, 4, 1, w),
                (257, 4, 1, h),
                (258, 3, 1, 32),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, data_off),
                (277, 3, 1, 1),
                (278, 4, 1, h),
                (279, 4, 1, pixel_bytes.len() as u32),
                (339, 3, 1, 3), // IEEE float
            ];
            out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&typ.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
                out.extend_from_slice(&val.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            fs::write(&tiff_path, &out).unwrap();
        }

        let proj_path = proj_dir.join("project.qpproj");
        let uri = format!("file://{}", tiff_path.to_string_lossy().replace('\\', "/"));
        fs::write(
            &proj_path,
            json!({
                "version": "0.7.0",
                "images": [{
                    "entryID": 1,
                    "imageName": "const100.ome.tif",
                    "serverBuilder": { "uri": uri }
                }]
            })
            .to_string(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, None).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let auth_hdr = [
            ("Origin", origin.as_str()),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // 1. Open project (writes NVMe project cache)
        let open_body = json!({ "path": proj_path.to_string_lossy() }).to_string();
        let r_open = http_call(port, "POST", "/api/project/open", &auth_hdr, open_body.as_bytes());
        assert_eq!(r_open.status, 200);

        // 2. Constant channel histogram must preserve exact value 100.0 (not 0.0!)
        let r_hist = http_call(port, "GET", "/api/slide/0/histograms?z=0&t=0", &auth_hdr, &[]);
        assert_eq!(r_hist.status, 200);
        let hist_v: Value = serde_json::from_slice(&r_hist.body).unwrap();
        let ch0 = &hist_v["channels"][0];
        assert!((ch0["min"].as_f64().unwrap() - 100.0).abs() < 1e-3);
        assert!((ch0["max"].as_f64().unwrap() - 100.0).abs() < 1e-3);
        assert!((ch0["mean"].as_f64().unwrap() - 100.0).abs() < 1e-3);
        assert_eq!(ch0["bins"][0].as_u64().unwrap(), 256);

        // 3. Add a new classifier JSON AFTER the project cache was populated -> GET /api/project/classifiers must see it!
        fs::write(
            cls_dir.join("LateClassifier.json"),
            br#"{"object_classifier_type":"SimpleThreshold","function":{"threshold":1.0}}"#,
        )
        .unwrap();
        let r_open2 = http_call(port, "POST", "/api/project/open", &auth_hdr, open_body.as_bytes());
        assert_eq!(r_open2.status, 200);
        let r_cls = http_call(port, "GET", "/api/project/classifiers", &auth_hdr, &[]);
        assert_eq!(r_cls.status, 200);
        let cls_v: Value = serde_json::from_slice(&r_cls.body).unwrap();
        assert!(
            cls_v["classifiers"]
                .as_array()
                .unwrap()
                .iter()
                .any(|c| c["name"] == "LateClassifier"),
            "newly added classifier must appear even after a project-cache hit"
        );

        // 4. Dirty slide (unsaved annotation) must refuse POST /api/update/apply with HTTP 409
        let add_ann = json!({
            "action": "add",
            "roi_type": "rectangle",
            "rings": [[[1.0, 1.0], [10.0, 1.0], [10.0, 10.0], [1.0, 10.0]]],
            "class_name": "Tumor",
            "z": 0,
            "t": 0
        })
        .to_string();
        let r_add = http_call(port, "POST", "/api/slide/0/annotations", &auth_hdr, add_ann.as_bytes());
        assert_eq!(r_add.status, 200);

        let r_upd = http_call(port, "POST", "/api/update/apply", &auth_hdr, b"{}");
        assert_eq!(
            r_upd.status, 409,
            "POST /api/update/apply must refuse with 409 while any slide has unsaved edits"
        );

        // 5. Save the annotation to data.qpdata, then verify store pinning blocks unload during
        //    an active edit and that unloading before an edit reloads pre-existing annotations!
        let r_save = http_call(port, "POST", "/api/slide/0/save", &auth_hdr, b"{}");
        assert_eq!(r_save.status, 200);
        let slide0 = state.slides.get_or_open_slide(0).unwrap();
        {
            let _pin = slide0.pin_store();
            assert!(
                !slide0.unload_store_if_clean(),
                "pinned slide must not unload while an edit/classify/save holds StorePinGuard"
            );
            assert_eq!(slide0.live.read().annotations.len(), 1);
        }
        // Now unpinned and clean -> unload succeeds, and a subsequent edit reloads the saved annotation!
        assert!(slide0.unload_store_if_clean());
        assert!(!slide0.is_store_loaded());
        let add_ann2 = json!({
            "action": "add",
            "roi_type": "rectangle",
            "rings": [[[2.0, 2.0], [8.0, 2.0], [8.0, 8.0], [2.0, 8.0]]],
            "class_name": "Stroma",
            "z": 0,
            "t": 0
        })
        .to_string();
        let r_add2 = http_call(port, "POST", "/api/slide/0/annotations", &auth_hdr, add_ann2.as_bytes());
        assert_eq!(r_add2.status, 200);
        assert_eq!(
            slide0.live.read().annotations.len(),
            2,
            "pre-existing saved annotation must be reloaded and preserved alongside the new edit"
        );
        let r_save2 = http_call(port, "POST", "/api/slide/0/save", &auth_hdr, b"{}");
        assert_eq!(r_save2.status, 200);
        let r_info_after = http_call(port, "GET", "/api/slide/0/info", &auth_hdr, &[]);
        let info_after: Value = serde_json::from_slice(&r_info_after.body).unwrap();
        assert_eq!(info_after["object_counts"]["annotations"].as_u64().unwrap(), 2);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn viewport_cached_only_does_not_open_unopened_tiff() {
        let base = std::env::temp_dir().join(format!(
            "qp_cached_only_no_open_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let data_dir = base.join("data_dir");
        fs::create_dir_all(&data_dir).unwrap();
        let img = base.join("slide.tif");
        {
            // Wide image (>1600 px) so compact preview is downsampled and zooming to 1:1 on a 32x32
            // sub-region bypasses PREVIEW_RAM and exercises the TILE_RAM cached_only=1 miss path.
            let (w, h) = (2048u32, 32u32);
            let pixel_bytes = vec![42u8; (w * h) as usize];
            let mut out = Vec::new();
            out.extend_from_slice(b"II");
            out.extend_from_slice(&42u16.to_le_bytes());
            let ifd_off = 8u32 + pixel_bytes.len() as u32;
            out.extend_from_slice(&ifd_off.to_le_bytes());
            out.extend_from_slice(&pixel_bytes);
            let entries: &[(u16, u16, u32, u32)] = &[
                (256, 4, 1, w),
                (257, 4, 1, h),
                (258, 3, 1, 8),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (273, 4, 1, 8),
                (277, 3, 1, 1),
                (278, 4, 1, h),
                (279, 4, 1, pixel_bytes.len() as u32),
            ];
            out.extend_from_slice(&(entries.len() as u16).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                out.extend_from_slice(&tag.to_le_bytes());
                out.extend_from_slice(&typ.to_le_bytes());
                out.extend_from_slice(&cnt.to_le_bytes());
                out.extend_from_slice(&val.to_le_bytes());
            }
            out.extend_from_slice(&0u32.to_le_bytes());
            fs::write(&img, &out).unwrap();
        }

        // Prime fast_meta cache on disk via a first open, then reopen cleanly in a fresh AppState
        // so `slide.tiff_if_open()` starts as `None` (lazy TIFF handle).
        let open_body = json!({ "path": img.to_string_lossy(), "fast": true }).to_string();
        {
            let (p1, s1, t1) = start_headless_server(0, data_dir.clone(), None, None).unwrap();
            let o1 = format!("http://127.0.0.1:{p1}");
            let h1 = [("Origin", o1.as_str()), ("X-QuPath-Token", s1.token.as_str())];
            assert_eq!(http_call(p1, "POST", "/api/project/open", &h1, open_body.as_bytes()).status, 200);
            assert_eq!(http_call(p1, "GET", "/api/slide/0/info?fast=1", &h1, &[]).status, 200);
            request_shutdown(&s1);
            let _ = t1.join();
        }

        let (port, state, server_thread) =
            start_headless_server(0, data_dir, None, None).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let auth_hdr = [
            ("Origin", origin.as_str()),
            ("X-QuPath-Token", state.token.as_str()),
        ];
        assert_eq!(http_call(port, "POST", "/api/project/open", &auth_hdr, open_body.as_bytes()).status, 200);
        let slide0 = state.slides.get_or_open_slide(0).unwrap();
        assert!(slide0.tiff_if_open().is_none(), "fast-meta open must keep TiffHandle lazy");

        // Requesting viewport-rgba with cached_only=1 on an unopened slide must return 204
        // immediately without blocking on TiffHandle::open.
        let r = http_call(
            port,
            "GET",
            "/api/slide/0/viewport-rgba?level=0&x=0&y=0&w=32&h=32&out_w=32&out_h=32&z=0&t=0&cached_only=1",
            &auth_hdr,
            &[],
        );
        assert_eq!(r.status, 204, "cold cached_only=1 must return 204 No Content");
        assert!(
            slide0.tiff_if_open().is_none(),
            "cached_only=1 must never open an unopened TiffHandle"
        );

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn java_updater_reopens_project_with_spaces() {
        for tail in [vec![r"Z:\LN & PT\project.qpproj"], vec![r"Z:\LN", "&", r"PT\project.qpproj"]] {
            let mut args = vec!["QuPath-0.7.0.exe".to_string(), "-p".to_string()];
            args.extend(tail.into_iter().map(String::from));
            assert_eq!(legacy_project_arg(&args), Some(PathBuf::from(r"Z:\LN & PT\project.qpproj")));
        }
    }

    #[test]
    fn save_makes_legacy_tiff_project_and_slide_portable() {
        let root = std::env::temp_dir().join(format!("legacy-{}", random_token_hex()));
        fs::create_dir_all(root.join("data/1")).unwrap();
        write_synthetic_10ch_f32_bigtiff(&root.join("slide.ome.tif"));
        let path = root.join("Tumor.qpproj");
        let rust = "qupath.lib.rust.RustTiffServerBuilder";
        let bio = "qupath.lib.images.servers.bioformats.BioFormatsServerBuilder";
        let builder = json!({
            "builderType":"uri", "providerClassName":rust, "uri":"slide.ome.tif",
            "args":["--series","0"], "metadata":{"isRGB":false, "width":1088, "height":1024}
        });
        let mut other = builder.clone();
        other["uri"] = json!("file:///Z:/LN%20&%20PT/other.ome.tif");
        other["args"] = json!(["--series","2"]);
        let mut rgb = builder.clone();
        rgb["metadata"]["isRGB"] = json!(true);
        let mut expected = json!({"images":[
            {"entryID":1,"serverBuilder":builder,"imageName":rust},
            {"entryID":2,"serverBuilder":other},
            {"entryID":3,"serverBuilder":rgb}
        ]});
        let original = serde_json::to_string_pretty(&expected).unwrap();
        fs::write(&path, &original).unwrap();
        let data = root.join("local");
        let manager = Arc::new(SlideManager::new(data.clone()));
        let _ = project::open_project_or_slide_fast(&path, &data, false).unwrap();
        manager.set_project(project::open_project_or_slide_fast(&path, &data, false).unwrap().0);
        let slide = manager.get_or_open_slide(0).unwrap();
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
        let _pin = slide.pin_store();
        let qpdata = root.join("data/1/data.qpdata");
        fs::write(&qpdata, b"unreadable").unwrap();
        assert!(manager.save_slide(&slide).is_err());
        assert_eq!(fs::read(&qpdata).unwrap(), b"unreadable");
        assert_eq!(fs::read_to_string(&path).unwrap(), original);
        fs::remove_file(qpdata).unwrap();
        slide.store_meta.write().serverBuilderJson = Some(builder.to_string());
        manager.save_slide(&slide).unwrap();
        expected["images"][0]["serverBuilder"]["providerClassName"] = json!(bio);
        expected["images"][1]["serverBuilder"]["providerClassName"] = json!(bio);
        assert_eq!(fs::read_to_string(&path).unwrap(), serde_json::to_string_pretty(&expected).unwrap());
        assert_eq!(fs::read_to_string(root.join("Tumor.qpproj.pre-bioformats.bak")).unwrap(), original);
        let bytes = fs::read(root.join("data/1/data.qpdata")).unwrap();
        assert!(bytes.windows(bio.len()).any(|w| w == bio.as_bytes()));
        assert!(!bytes.windows(rust.len()).any(|w| w == rust.as_bytes()));
        manager.save_slide(&slide).unwrap();
        assert_eq!(fs::read_to_string(root.join("Tumor.qpproj.pre-bioformats.bak")).unwrap(), original);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn concurrent_classify_during_save_keeps_cell_classes_aligned() {
        let base = std::env::temp_dir().join(format!(
            "qp_save_classify_race_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);
        let qprust_path = proj_dir.join("data").join("1").join("data.qprust");
        write_synthetic_qprust(&qprust_path);
        let qpdata_path = proj_dir.join("data").join("1").join("data.qpdata");
        // Seed initial data.qpdata from synthetic .qprust
        {
            let st = qupath_rust_core::qpdata::QpRustStore::open(&qprust_path, 0, 0).unwrap();
            qupath_rust_core::qpdata_write::write_store_to_qpdata(&st, &qpdata_path, None, false)
                .unwrap();
        }
        let _ = fs::remove_file(&qprust_path);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let slide = state.slides.get_or_open_slide(0).unwrap();
        let _ = slide.pin_store();

        let cls_json = json!({
            "object_classifier_type": "SimpleThresholdClassifier",
            "function": {
                "measurement": "CD3: Cell: Mean",
                "threshold": 100.0,
                "pathClassAbove": { "name": "CD3+", "color": [0, 255, 0] },
                "pathClassBelow": { "name": "CD3-", "color": [128, 128, 128] }
            },
            "filter": "CELLS"
        });
        let cls_path = base.join("cd3.json");
        fs::write(&cls_path, serde_json::to_vec(&cls_json).unwrap()).unwrap();
        let parsed_cls = classifier::load_classifier_file(&cls_path).unwrap();

        // Run 4 rounds toggling annotation count (0 vs 2) so every save shifts cell indices in
        // `store.objects()`, while racing `save_slide` and `classify_slide` across two threads.
        for round in 0..4usize {
            {
                let mut live = slide.live.write();
                if round % 2 == 0 {
                    live.annotations.clear();
                } else {
                    live.annotations.push(slides::LiveAnnotation {
                        id: format!("ann-extra-{round}"),
                        uuid_hi: 0xdead_0000 + round as u64,
                        uuid_lo: 0xbeef_0000 + round as u64,
                        name: Some(format!("Extra {round}")),
                        class_name: Some("Tumor".to_string()),
                        color: 0xFFC8_0000u32 as i32,
                        locked: false,
                        z: 0,
                        t: 0,
                        rings: vec![vec![[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]],
                        hole_flags: vec![false],
                        area_px: 100.0,
                        bbox: [10.0, 10.0, 20.0, 20.0],
                        centroid: [15.0, 15.0],
                        measurements: Vec::new(),
                        ..Default::default()
                    });
                }
                live.dirty = true;
                live.edit_gen = live.edit_gen.wrapping_add(1);
            }

            let barrier = Arc::new(std::sync::Barrier::new(2));
            let b1 = Arc::clone(&barrier);
            let st1 = Arc::clone(&state);
            let sl1 = Arc::clone(&slide);
            let t_save = std::thread::spawn(move || {
                b1.wait();
                st1.slides.save_slide(&sl1).unwrap()
            });

            let b2 = Arc::clone(&barrier);
            let st2 = Arc::clone(&state);
            let sl2 = Arc::clone(&slide);
            let cls2 = parsed_cls.clone();
            let t_cls = std::thread::spawn(move || {
                b2.wait();
                st2.slides.classify_slide(&sl2, &cls2).unwrap()
            });

            t_save.join().unwrap();
            t_cls.join().unwrap();

            // Persist any post-save classification so disk reflects the latest live state.
            state.slides.save_slide(&slide).unwrap();

            // Verify every single cell in the persisted store has exact class alignment by UUID.
            let verify_qprust = base.join(format!("verify_{round}.qprust"));
            let _ = fs::remove_file(&verify_qprust);
            qupath_rust_core::qpdata_transcode::transcode_qpdata_to_qprust(
                &qpdata_path,
                &verify_qprust,
                0,
                0,
            )
            .unwrap();
            let disk_store =
                qupath_rust_core::qpdata::QpRustStore::open(&verify_qprust, 0, 0).unwrap();
            let disk_meta: slides::StoreMetaParsed =
                serde_json::from_slice(disk_store.meta_json()).unwrap();
            let mut seen = 0usize;
            for o in disk_store.objects() {
                if o.kind != KIND_CELL {
                    continue;
                }
                let cell_idx = (o.uuid_hi - 0x5555_0000) as u32;
                let cname = disk_meta
                    .classes
                    .get(o.class_idx as usize)
                    .map(|c| c.name.as_str())
                    .unwrap_or("<none>");
                let expected = if cell_idx < 10 { "CD3-" } else { "CD3+" };
                assert_eq!(
                    cname, expected,
                    "round {round}: cell {cell_idx} class misaligned (got {cname}, expected {expected})"
                );
                seen += 1;
            }
            assert_eq!(seen, 20, "all 20 cells must be preserved");
        }

        let _ = port;
        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn concurrent_annotations_post_during_save_never_deadlocks() {
        let base = std::env::temp_dir().join(format!(
            "qp_save_ann_lock_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);
        let qprust_path = proj_dir.join("data").join("1").join("data.qprust");
        write_synthetic_qprust(&qprust_path);
        let qpdata_path = proj_dir.join("data").join("1").join("data.qpdata");
        {
            let st = qupath_rust_core::qpdata::QpRustStore::open(&qprust_path, 0, 0).unwrap();
            qupath_rust_core::qpdata_write::write_store_to_qpdata(&st, &qpdata_path, None, false)
                .unwrap();
        }
        let _ = fs::remove_file(&qprust_path);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let token = state.token.clone();

        // Warm slide 0 so store is loaded
        let hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", token.as_str()),
        ];
        assert_eq!(http_call(port, "GET", "/api/slide/0/info", &hdr, &[]).status, 200);

        let (done_tx, done_rx) = std::sync::mpsc::channel::<Result<(), String>>();
        let barrier = Arc::new(std::sync::Barrier::new(2));

        let b_save = Arc::clone(&barrier);
        let o_save = origin.clone();
        let t_save_tok = token.clone();
        let tx_save = done_tx.clone();
        let save_thr = std::thread::spawn(move || {
            let h = [
                ("Origin", o_save.as_str()),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-QuPath-Token", t_save_tok.as_str()),
            ];
            b_save.wait();
            for i in 0..8 {
                let r = http_call(port, "POST", "/api/slide/0/save", &h, b"{}");
                if r.status != 200 {
                    let _ = tx_save.send(Err(format!("save {i} failed: {}", r.status)));
                    return;
                }
            }
            let _ = tx_save.send(Ok(()));
        });

        let b_ann = Arc::clone(&barrier);
        let o_ann = origin.clone();
        let t_ann_tok = token.clone();
        let tx_ann = done_tx;
        let ann_thr = std::thread::spawn(move || {
            let h = [
                ("Origin", o_ann.as_str()),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-QuPath-Token", t_ann_tok.as_str()),
            ];
            b_ann.wait();
            for i in 0..16 {
                let add_body = json!({
                    "action": "add",
                    "name": format!("Concurrent {i}"),
                    "class_name": "Tumor",
                    "rings": [[[10.0, 10.0], [20.0, 10.0], [20.0, 20.0], [10.0, 20.0]]]
                })
                .to_string();
                let r_add = http_call(port, "POST", "/api/slide/0/annotations", &h, add_body.as_bytes());
                if r_add.status != 200 {
                    let _ = tx_ann.send(Err(format!("add {i} failed: {}", r_add.status)));
                    return;
                }
                let v: Value = serde_json::from_slice(&r_add.body).unwrap();
                let id = v["annotation"]["id"].as_str().unwrap().to_string();
                let upd_body = json!({
                    "action": "update",
                    "id": id,
                    "name": format!("Concurrent {i} updated")
                })
                .to_string();
                let r_upd = http_call(port, "POST", "/api/slide/0/annotations", &h, upd_body.as_bytes());
                if r_upd.status != 200 {
                    let _ = tx_ann.send(Err(format!("update {i} failed: {}", r_upd.status)));
                    return;
                }
            }
            let _ = tx_ann.send(Ok(()));
        });

        // Strict timeout: an AB/BA lock-order deadlock would hang forever and fail here.
        for _ in 0..2 {
            let res = done_rx
                .recv_timeout(std::time::Duration::from_secs(15))
                .expect("deadlock detected: concurrent POST /annotations and POST /save timed out");
            res.unwrap();
        }
        save_thr.join().unwrap();
        ann_thr.join().unwrap();

        // Final save and verify all 1 original + 16 added annotations survived intact.
        assert_eq!(http_call(port, "POST", "/api/slide/0/save", &hdr, b"{}").status, 200);
        let r_info = http_call(port, "GET", "/api/slide/0/info", &hdr, &[]);
        let info: Value = serde_json::from_slice(&r_info.body).unwrap();
        assert_eq!(info["object_counts"]["annotations"].as_u64().unwrap(), 17);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn slow_csv_export_does_not_block_annotation_updates_or_saves() {
        let base = std::env::temp_dir().join(format!(
            "qp_csv_nolock_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);

        // Build a large synthetic .qprust (~40k cells, >4 MB CSV) so TCP send buffer fills when
        // the client pauses reading, reliably exercising in-flight server socket writes!
        let mut objs = Vec::with_capacity(40_002);
        let mut verts = Vec::new();
        let mut meas = Vec::with_capacity(40_000 * 4);
        objs.push(CompactObject {
            uuid_hi: 0x1000,
            uuid_lo: 0x2000,
            parent_idx: -1,
            class_idx: -1,
            meas_schema_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });
        let ann_off = verts.len() as u32;
        verts.extend_from_slice(&[10.0, 10.0, 50.0, 10.0, 50.0, 50.0, 10.0, 50.0]);
        objs.push(CompactObject {
            uuid_hi: 0xaaaa_1111,
            uuid_lo: 0xbbbb_2222,
            parent_idx: 0,
            class_idx: 0,
            color: 0xFFC8_0000u32 as i32,
            roi_off: ann_off,
            roi_len: 8,
            meas_schema_idx: -1,
            min_x: 10.0,
            min_y: 10.0,
            max_x: 50.0,
            max_y: 50.0,
            centroid_x: 30.0,
            centroid_y: 30.0,
            area: 1600.0,
            perimeter: 160.0,
            kind: KIND_ANNOTATION,
            roi_kind: ROI_POLYGON,
            obj_flags: 2,
            name_idx: 0,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });
        for i in 0..40_000u32 {
            let m_off = meas.len() as u32;
            meas.extend_from_slice(&[i as f32, 12.5, 34.25, 56.75]);
            objs.push(CompactObject {
                uuid_hi: 0x5555_0000 + i as u64,
                uuid_lo: 0x9999_0000 + i as u64,
                parent_idx: 1,
                class_idx: 0,
                meas_schema_idx: 0,
                meas_off: m_off,
                meas_len: 4,
                centroid_x: 20.0,
                centroid_y: 20.0,
                area: 25.0,
                kind: KIND_CELL,
                roi_kind: ROI_NONE,
                nuc_kind: ROI_NONE,
                name_idx: -1,
                metadata_idx: -1,
                ..Zeroable::zeroed()
            });
        }
        let meta = json!({
            "imageType": "Fluorescence",
            "classes": [{ "name": "Tumor", "color": -3670016 }],
            "measSchemas": [["M1", "M2", "M3", "M4"]],
            "names": ["Region A"],
            "metadatas": []
        });
        let qprust_path = proj_dir.join("data").join("1").join("data.qprust");
        write_store_file_rust(
            &qprust_path,
            0,
            0,
            &serde_json::to_vec(&meta).unwrap(),
            &objs,
            &verts,
            &[],
            &meas,
        )
        .unwrap();
        let qpdata_path = proj_dir.join("data").join("1").join("data.qpdata");
        {
            let st = qupath_rust_core::qpdata::QpRustStore::open(&qprust_path, 0, 0).unwrap();
            qupath_rust_core::qpdata_write::write_store_to_qpdata(&st, &qpdata_path, None, false)
                .unwrap();
        }
        let _ = fs::remove_file(&qprust_path);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // Fetch initial annotation ID
        let r_anns = http_call(port, "GET", "/api/slide/0/annotations", &hdr, &[]);
        assert_eq!(r_anns.status, 200);
        let anns_v: Value = serde_json::from_slice(&r_anns.body).unwrap();
        let ann_id = anns_v["annotations"][0]["id"].as_str().unwrap().to_string();

        // Start a streaming cells CSV export and pause after reading only the first 64 bytes so
        // the server blocks on TCP backpressure mid-export.
        let mut slow_sock = std::net::TcpStream::connect(("127.0.0.1", port)).unwrap();
        let req = format!(
            "GET /api/slide/0/export-csv?kind=cells HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nOrigin: {origin}\r\nSec-Fetch-Site: same-origin\r\nX-QuPath-Token: {}\r\nConnection: close\r\n\r\n",
            state.token
        );
        slow_sock.write_all(req.as_bytes()).unwrap();
        let mut head_buf = [0u8; 64];
        slow_sock.read_exact(&mut head_buf).unwrap();
        assert!(
            std::str::from_utf8(&head_buf).unwrap_or("").starts_with("HTTP/1.1 200 OK"),
            "export-csv must start streaming immediately"
        );

        // While the slow CSV client is paused mid-stream, an annotation update MUST NOT block!
        let (tx, rx) = std::sync::mpsc::channel();
        let o2 = origin.clone();
        let tok2 = state.token.clone();
        let id2 = ann_id.clone();
        let upd_thr = std::thread::spawn(move || {
            let h = [
                ("Origin", o2.as_str()),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-QuPath-Token", tok2.as_str()),
            ];
            let body = json!({
                "action": "update",
                "id": id2,
                "name": "Renamed while CSV paused"
            })
            .to_string();
            let r = http_call(port, "POST", "/api/slide/0/annotations", &h, body.as_bytes());
            let _ = tx.send(r.status);
        });

        let status = rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("annotation update stalled behind paused CSV export (locks held across I/O!)");
        assert_eq!(status, 200);
        upd_thr.join().unwrap();

        // Drain the rest of the CSV stream and confirm all 40,000 cells arrived.
        let mut rest = Vec::new();
        slow_sock.read_to_end(&mut rest).unwrap();
        let mut full = head_buf.to_vec();
        full.extend_from_slice(&rest);
        let full_str = String::from_utf8_lossy(&full);
        assert!(full_str.contains("Object ID,Kind,Name,Class"));
        let line_count = full_str.matches(",cell,").count();
        assert_eq!(line_count, 40_000);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn viewport_raw_returns_valid_f16_and_composite_classifier_merges_multi_marker() {
        let base = std::env::temp_dir().join(format!(
            "qp_vpraw_cls_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);
        let qprust_path = proj_dir.join("data").join("1").join("data.qprust");
        write_synthetic_qprust(&qprust_path);
        let qpdata_path = proj_dir.join("data").join("1").join("data.qpdata");
        {
            let st = qupath_rust_core::qpdata::QpRustStore::open(&qprust_path, 0, 0).unwrap();
            qupath_rust_core::qpdata_write::write_store_to_qpdata(&st, &qpdata_path, None, false)
                .unwrap();
        }
        let _ = fs::remove_file(&qprust_path);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // 1. Verify /viewport-raw returns valid F16 planar header + pixels
        let r_vp = http_call(
            port,
            "GET",
            "/api/slide/0/viewport-raw?level=0&x=0&y=0&w=64&h=64&out_w=32&out_h=32&z=0&t=0&channels=0,1,2,3",
            &hdr,
            &[],
        );
        assert_eq!(r_vp.status, 200);
        assert_eq!(r_vp.body.len(), 16 + 32 * 32 * 4 * 2);
        assert_eq!(u32::from_le_bytes(r_vp.body[0..4].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(r_vp.body[4..8].try_into().unwrap()), 32);
        assert_eq!(u32::from_le_bytes(r_vp.body[8..12].try_into().unwrap()), 4);
        assert_eq!(
            u32::from_le_bytes(r_vp.body[12..16].try_into().unwrap()),
            api::WIRE_FLOAT16
        );
        let mut max_v = 0.0f32;
        for ch in r_vp.body[16..].chunks_exact(2) {
            let v = qupath_rust_core::tiff::f16_bits_to_f32(u16::from_le_bytes([ch[0], ch[1]]));
            assert!(v.is_finite());
            if v > max_v {
                max_v = v;
            }
        }
        assert!(max_v > 1.0, "expected positive fluorescence signal in viewport-raw, got {max_v}");

        // 2. Verify fused parallel composite classifier merges multi-marker phenotypes identically
        //    Cells 0..5: CD3=20..24 (<25 -> Low), Area=64 (>=50 -> Large) => "Low: Large"
        //    Cells 5..10: CD3=25..29 (no CD3 class), Area=64 => "Large"
        //    Cells 10..20: CD3=150..159 (>100 -> CD3+), Area=64 => "CD3+: Large"
        let comp_json = json!({
            "object_classifier_type": "CompositeClassifier",
            "classifiers": [
                {
                    "object_classifier_type": "SimpleThresholdClassifier",
                    "function": {
                        "measurement": "CD3: Cell: Mean",
                        "threshold": 100.0,
                        "pathClassAbove": { "name": "CD3+", "color": [0, 255, 0] }
                    },
                    "filter": "CELLS"
                },
                {
                    "object_classifier_type": "SimpleThresholdClassifier",
                    "function": {
                        "measurement": "CD3: Cell: Mean",
                        "threshold": 25.0,
                        "pathClassBelow": { "name": "Low", "color": [0, 0, 255] }
                    },
                    "filter": "CELLS"
                },
                {
                    "object_classifier_type": "SimpleThresholdClassifier",
                    "function": {
                        "measurement": "Nucleus: Area",
                        "threshold": 50.0,
                        "pathClassAbove": { "name": "Large", "color": [255, 0, 0] }
                    },
                    "filter": "CELLS"
                }
            ]
        });
        let cls_path = base.join("comp.json");
        fs::write(&cls_path, serde_json::to_vec(&comp_json).unwrap()).unwrap();
        let parsed = classifier::load_classifier_file(&cls_path).unwrap();
        let slide = state.slides.get_or_open_slide(0).unwrap();
        let (cnt, _ms, class_counts, missing) = state.slides.classify_slide(&slide, &parsed).unwrap();
        assert_eq!(cnt, 20);
        assert!(missing.is_empty());
        let counts_map: HashMap<String, u64> = class_counts
            .iter()
            .map(|v| {
                (
                    v["name"].as_str().unwrap().to_string(),
                    v["count"].as_u64().unwrap(),
                )
            })
            .collect();
        assert_eq!(counts_map.get("CD3+: Large").copied(), Some(10));
        assert_eq!(counts_map.get("Low: Large").copied(), Some(5));
        assert_eq!(counts_map.get("Large").copied(), Some(5));

        // 3. Verify zero-alloc GET /measurements returns exact columns, total & finite values
        let r_meas = http_call(
            port,
            "GET",
            "/api/slide/0/measurements?kind=cells&offset=0&limit=5&class_filter=Low%3A%20Large",
            &hdr,
            &[],
        );
        assert_eq!(r_meas.status, 200);
        let mv: Value = serde_json::from_slice(&r_meas.body).unwrap();
        assert_eq!(mv["total"].as_u64().unwrap(), 5);
        assert_eq!(mv["rows"].as_array().unwrap().len(), 5);
        assert_eq!(mv["rows"][0]["class_name"].as_str(), Some("Low: Large"));
        assert!(mv["rows"][0]["values"]["CD3: Cell: Mean"].as_f64().unwrap() < 25.0);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn repeated_saves_preserve_base_objects_and_compact_dead_annotation_geometry() {
        let base = std::env::temp_dir().join(format!(
            "qp_save_compact_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        let tiff_path = proj_dir.join("slide.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tiff_path);

        // Seed a base .qprust with 30 cells (real polygon + nucleus geometry + measurements)
        let mut objs = Vec::with_capacity(32);
        let mut verts = Vec::new();
        let mut meas = Vec::new();
        objs.push(CompactObject {
            uuid_hi: 0x1010,
            uuid_lo: 0x2020,
            parent_idx: -1,
            class_idx: -1,
            meas_schema_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });
        for i in 0..30u32 {
            let x = 20.0 + (i % 6) as f32 * 30.0;
            let y = 20.0 + (i / 6) as f32 * 30.0;
            let roi_off = verts.len() as u32;
            verts.extend_from_slice(&[x, y, x + 10.0, y, x + 10.0, y + 10.0, x, y + 10.0]);
            let nuc_off = verts.len() as u32;
            verts.extend_from_slice(&[x + 2.0, y + 2.0, x + 8.0, y + 2.0, x + 8.0, y + 8.0, x + 2.0, y + 8.0]);
            let meas_off = meas.len() as u32;
            meas.extend_from_slice(&[100.0 + i as f32, 0.25 + i as f32]);
            objs.push(CompactObject {
                uuid_hi: 0x3333_0000 + i as u64,
                uuid_lo: 0x4444_0000 + i as u64,
                parent_idx: 0,
                class_idx: 0,
                roi_off,
                roi_len: 8,
                nuc_off,
                nuc_len: 8,
                meas_schema_idx: 0,
                meas_off,
                meas_len: 2,
                min_x: x,
                min_y: y,
                max_x: x + 10.0,
                max_y: y + 10.0,
                centroid_x: x + 5.0,
                centroid_y: y + 5.0,
                area: 100.0,
                kind: KIND_CELL,
                roi_kind: ROI_POLYGON,
                nuc_kind: ROI_POLYGON,
                name_idx: -1,
                metadata_idx: -1,
                ..Zeroable::zeroed()
            });
        }
        let meta = json!({
            "imageType": "Fluorescence",
            "classes": [{ "name": "Tumor", "color": -3670016 }],
            "measSchemas": [["Signal A", "Signal B"]],
            "names": [],
            "metadatas": []
        });
        let qprust_path = proj_dir.join("data").join("1").join("data.qprust");
        write_store_file_rust(
            &qprust_path,
            0,
            0,
            &serde_json::to_vec(&meta).unwrap(),
            &objs,
            &verts,
            &[],
            &meas,
        )
        .unwrap();

        let qpproj_path = proj_dir.join("project.qpproj");
        let qpproj = json!({
            "version": "0.5.1",
            "images": [{
                "serverBuilder": {
                    "uri": format!("file://{}", tiff_path.to_string_lossy().replace('\\', "/")),
                    "metadata": { "name": "slide.ome.tif" }
                },
                "entryID": 1,
                "imageName": "slide.ome.tif"
            }]
        });
        fs::write(&qpproj_path, serde_json::to_vec_pretty(&qpproj).unwrap()).unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // Add one large 300,000-vertex (~2.4 MiB) annotation ring and save 4 times in a row.
        // Saves 1-2 use zero-copy append; save 3 crosses the 4 MiB dead-byte threshold and
        // automatically compacts dead annotation geometry so file size stays strictly bounded!
        let n_ring = 300_000usize;
        let mut ring = Vec::with_capacity(n_ring);
        for k in 0..n_ring {
            let a = (k as f32) * (std::f32::consts::TAU / n_ring as f32);
            ring.push([128.0 + 40.0 * a.cos(), 128.0 + 40.0 * a.sin()]);
        }
        let add_body = serde_json::to_vec(&json!({
            "action": "add",
            "name": "BigTissue",
            "class_name": "Tissue",
            "rings": [ring]
        }))
        .unwrap();
        assert_eq!(http_call(port, "POST", "/api/slide/0/annotations", &hdr, &add_body).status, 200);

        let mut saved_qprust_sizes = Vec::new();
        for _ in 0..4 {
            let r_save = http_call(port, "POST", "/api/slide/0/save", &hdr, b"{}");
            assert_eq!(r_save.status, 200);
            let sv: Value = serde_json::from_slice(&r_save.body).unwrap();
            let qp_path = sv["qprust_path"].as_str().unwrap();
            saved_qprust_sizes.push(fs::metadata(qp_path).unwrap().len());
        }
        // Size after 4th save must NOT grow linearly (~4 × 2.4 MiB = ~9.6 MiB); compaction
        // bounds it under ~6.5 MiB!
        assert!(
            saved_qprust_sizes[3] < 7 * 1024 * 1024,
            "expected dead annotation geometry compaction, got sizes: {saved_qprust_sizes:?}"
        );

        // Verify all 30 cells + measurements + 1 big annotation survived compaction intact!
        let r_meas = http_call(port, "GET", "/api/slide/0/measurements?kind=cells&offset=0&limit=50", &hdr, &[]);
        assert_eq!(r_meas.status, 200);
        let mv: Value = serde_json::from_slice(&r_meas.body).unwrap();
        assert_eq!(mv["total"].as_u64().unwrap(), 30);
        assert_eq!(mv["rows"][29]["values"]["Signal A"].as_f64().unwrap(), 129.0);
        assert_eq!(mv["rows"][29]["values"]["Signal B"].as_f64().unwrap(), 29.25);

        let r_anns = http_call(port, "GET", "/api/slide/0/annotations?ds=1", &hdr, &[]);
        assert_eq!(r_anns.status, 200);
        let av: Value = serde_json::from_slice(&r_anns.body).unwrap();
        assert_eq!(av["annotations"].as_array().unwrap().len(), 1);
        assert_eq!(av["annotations"][0]["rings"][0].as_array().unwrap().len(), n_ring);

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_cells_end_to_end_measurements_classify_and_save() {
        let base = std::env::temp_dir().join(format!(
            "qp_cell_detect_e2e_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        // Build a synthetic 256×256 10-ch F32 BigTIFF with 4 distinct bright DAPI nuclei + CD8 cytoplasm rings!
        let tiff_path = proj_dir.join("slide.ome.tif");
        {
            let w = 256u32;
            let h = 256u32;
            let tw = 256u32;
            let th = 256u32;
            let n_ch = 10usize;
            let centers = [
                (64.0f32, 64.0f32, 6.0f32, 12.0f32, 8.0f32),
                (192.0, 64.0, 6.0, 11.0, 0.2),
                (64.0, 192.0, 6.0, 13.0, 9.0),
                (192.0, 192.0, 6.0, 10.0, 0.3),
            ];
            let mut raw_le = Vec::with_capacity((w * h) as usize * n_ch * 4);
            for y in 0..h {
                for x in 0..w {
                    let mut ch_vals = [0.1f32; 10];
                    ch_vals[0] = 0.2;
                    for &(cx, cy, r, peak, cd8_sig) in &centers {
                        let dx = x as f32 + 0.5 - cx;
                        let dy = y as f32 + 0.5 - cy;
                        let d2 = dx * dx + dy * dy;
                        let r2 = r * r;
                        if d2 <= r2 * 2.2 {
                            ch_vals[0] += peak * (-d2 / (0.65 * r2)).exp();
                        }
                        let d = d2.sqrt();
                        if d >= r * 0.7 && d <= r + 4.5 {
                            ch_vals[2] += cd8_sig;
                        }
                    }
                    for &v in &ch_vals {
                        raw_le.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let ome_xml = format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?><OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\"><Image ID=\"Image:0\" Name=\"slide\"><Pixels ID=\"Pixels:0\" DimensionOrder=\"XYCZT\" Type=\"float\" SizeX=\"{w}\" SizeY=\"{h}\" SizeZ=\"1\" SizeC=\"{n_ch}\" SizeT=\"1\" PhysicalSizeX=\"0.5\" PhysicalSizeY=\"0.5\"><Channel ID=\"Channel:0:0\" Name=\"DAPI\"/><Channel ID=\"Channel:0:1\" Name=\"CD3\"/><Channel ID=\"Channel:0:2\" Name=\"CD8\"/><Channel ID=\"Channel:0:3\" Name=\"Foxp3\"/><Channel ID=\"Channel:0:4\" Name=\"CD163\"/><Channel ID=\"Channel:0:5\" Name=\"PD1\"/><Channel ID=\"Channel:0:6\" Name=\"CD4\"/><Channel ID=\"Channel:0:7\" Name=\"TIM3\"/><Channel ID=\"Channel:0:8\" Name=\"CD39\"/><Channel ID=\"Channel:0:9\" Name=\"Autofluorescence\"/></Pixels></Image></OME>"
            );
            let mut f = Vec::new();
            // BigTIFF LE header
            f.extend_from_slice(b"II");
            f.extend_from_slice(&43u16.to_le_bytes());
            f.extend_from_slice(&8u16.to_le_bytes());
            f.extend_from_slice(&0u16.to_le_bytes());
            let ifd_off_pos = f.len();
            f.extend_from_slice(&0u64.to_le_bytes());

            let tile_off = f.len() as u64;
            let tile_bytes = raw_le.len() as u64;
            f.extend_from_slice(&raw_le);

            let xml_off = f.len() as u64;
            let mut xml_bytes = ome_xml.into_bytes();
            xml_bytes.push(0);
            let xml_len = xml_bytes.len() as u64;
            f.extend_from_slice(&xml_bytes);

            let bps_off = f.len() as u64;
            for _ in 0..n_ch { f.extend_from_slice(&32u16.to_le_bytes()); }
            let sf_off = f.len() as u64;
            for _ in 0..n_ch { f.extend_from_slice(&3u16.to_le_bytes()); }

            while f.len() % 8 != 0 { f.push(0); }
            let ifd_off = f.len() as u64;
            f[ifd_off_pos..ifd_off_pos + 8].copy_from_slice(&ifd_off.to_le_bytes());

            let mut entries: Vec<(u16, u16, u64, u64)> = vec![
                (256, 4, 1, w as u64),
                (257, 4, 1, h as u64),
                (258, 3, n_ch as u64, bps_off),
                (259, 3, 1, 1), // uncompressed
                (262, 3, 1, 1), // MinIsBlack
                (270, 2, xml_len, xml_off),
                (277, 3, 1, n_ch as u64),
                (284, 3, 1, 1), // chunky
                (322, 4, 1, tw as u64),
                (323, 4, 1, th as u64),
                (324, 16, 1, tile_off),
                (325, 16, 1, tile_bytes),
                (339, 3, n_ch as u64, sf_off),
            ];
            entries.sort_by_key(|e| e.0);
            f.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                f.extend_from_slice(&tag.to_le_bytes());
                f.extend_from_slice(&typ.to_le_bytes());
                f.extend_from_slice(&cnt.to_le_bytes());
                f.extend_from_slice(&val.to_le_bytes());
            }
            f.extend_from_slice(&0u64.to_le_bytes());
            fs::write(&tiff_path, f).unwrap();
        }

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        // 1. Run Classic 153-feature Watershed Cell Detection
        let detect_body = json!({
            "channel": 0,
            "requested_pixel_size_um": 0.5,
            "background_radius_um": 8.0,
            "background_by_reconstruction": true,
            "sigma_um": 1.25,
            "min_area_um2": 5.0,
            "max_area_um2": 400.0,
            "threshold": 1.0,
            "watershed_post_process": true,
            "cell_expansion_um": 2.0,
            "include_nuclei": true,
            "smooth_boundaries": true,
            "make_measurements": true,
            "measurement_schema": "classic"
        })
        .to_string();
        let r_det = http_call(port, "POST", "/api/slide/0/detect-cells", &hdr, detect_body.as_bytes());
        assert_eq!(r_det.status, 200, "detect-cells failed: {}", String::from_utf8_lossy(&r_det.body));
        let dv: Value = serde_json::from_slice(&r_det.body).unwrap();
        assert_eq!(dv["detected_count"].as_u64().unwrap(), 4);
        assert_eq!(dv["object_counts"]["cells"].as_u64().unwrap(), 4);
        assert_eq!(dv["dirty"].as_bool(), Some(true));

        // 2. Verify all 153 Classic measurements are immediately queryable
        let r_m = http_call(port, "GET", "/api/slide/0/measurements?kind=cells&offset=0&limit=10", &hdr, &[]);
        assert_eq!(r_m.status, 200);
        let mv: Value = serde_json::from_slice(&r_m.body).unwrap();
        assert_eq!(mv["total"].as_u64().unwrap(), 4);
        let cols = mv["columns"].as_array().unwrap();
        // 7 fixed columns + 153 Classic features = 160 columns
        assert_eq!(cols.len(), 160, "expected 7 fixed + 153 classic cols, got {}", cols.len());
        assert!(cols.iter().any(|c| c.as_str() == Some("Nucleus: DAPI mean")));
        assert!(cols.iter().any(|c| c.as_str() == Some("Cytoplasm: CD8 mean")));
        assert!(cols.iter().any(|c| c.as_str() == Some("Nucleus/Cell area ratio")));

        // 3. Re-run with Extended 213-feature schema & verify 213 features + Save round-trip
        let ext_body = json!({
            "channel": 0,
            "requested_pixel_size_um": 0.5,
            "background_radius_um": 8.0,
            "sigma_um": 1.25,
            "min_area_um2": 5.0,
            "max_area_um2": 400.0,
            "threshold": 1.0,
            "cell_expansion_um": 2.0,
            "measurement_schema": "extended"
        })
        .to_string();
        let r_ext = http_call(port, "POST", "/api/slide/0/detect-cells", &hdr, ext_body.as_bytes());
        assert_eq!(r_ext.status, 200);
        let ev: Value = serde_json::from_slice(&r_ext.body).unwrap();
        assert_eq!(ev["detected_count"].as_u64().unwrap(), 4);

        let r_me = http_call(port, "GET", "/api/slide/0/measurements?kind=cells&offset=0&limit=10", &hdr, &[]);
        let mev: Value = serde_json::from_slice(&r_me.body).unwrap();
        assert_eq!(mev["total"].as_u64().unwrap(), 4);
        assert!(mev["rows"][0]["values"]["DAPI: Nucleus: Mean"].as_f64().unwrap() > 2.0);
        assert!(mev["rows"][0]["values"]["CD8: Membrane: Median"].as_f64().is_some());

        // 4. Save to `.qpdata` and verify clean write
        let r_save = http_call(port, "POST", "/api/slide/0/save", &hdr, b"{}");
        assert_eq!(r_save.status, 200);
        assert!(proj_dir.join("data").join("1").join("data.qpdata").is_file());

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn detect_cells_overlay_repeated_partial_classify_save_reopen_and_full_cover() {
        let base = std::env::temp_dir().join(format!(
            "qp_cell_detect_overlay_{}_{}",
            std::process::id(),
            &random_token_hex()[..8]
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("appdata");
        fs::create_dir_all(proj_dir.join("data").join("1")).unwrap();
        fs::create_dir_all(proj_dir.join("classifiers").join("object_classifiers")).unwrap();
        fs::create_dir_all(&data_dir).unwrap();

        // Synthetic 256×256 10-ch F32 BigTIFF with 4 well-separated nuclei (one per quadrant):
        // TL (64,64) CD8+, TR (192,64) CD8-, BL (64,192) CD8+, BR (192,192) CD8-
        let tiff_path = proj_dir.join("slide.ome.tif");
        {
            let w = 256u32;
            let h = 256u32;
            let n_ch = 10usize;
            let centers = [
                (64.0f32, 64.0f32, 6.0f32, 12.0f32, 8.0f32),
                (192.0, 64.0, 6.0, 11.0, 0.2),
                (64.0, 192.0, 6.0, 13.0, 9.0),
                (192.0, 192.0, 6.0, 10.0, 0.3),
            ];
            let mut raw_le = Vec::with_capacity((w * h) as usize * n_ch * 4);
            for y in 0..h {
                for x in 0..w {
                    let mut ch_vals = [0.1f32; 10];
                    ch_vals[0] = 0.2;
                    for &(cx, cy, r, peak, cd8_sig) in &centers {
                        let dx = x as f32 + 0.5 - cx;
                        let dy = y as f32 + 0.5 - cy;
                        let d2 = dx * dx + dy * dy;
                        let r2 = r * r;
                        if d2 <= r2 * 2.2 {
                            ch_vals[0] += peak * (-d2 / (0.65 * r2)).exp();
                        }
                        let d = d2.sqrt();
                        if d >= r * 0.7 && d <= r + 4.5 {
                            ch_vals[2] += cd8_sig;
                        }
                    }
                    for &v in &ch_vals {
                        raw_le.extend_from_slice(&v.to_le_bytes());
                    }
                }
            }
            let ome_xml = format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?><OME xmlns=\"http://www.openmicroscopy.org/Schemas/OME/2016-06\"><Image ID=\"Image:0\" Name=\"slide\"><Pixels ID=\"Pixels:0\" DimensionOrder=\"XYCZT\" Type=\"float\" SizeX=\"{w}\" SizeY=\"{h}\" SizeZ=\"1\" SizeC=\"{n_ch}\" SizeT=\"1\" PhysicalSizeX=\"0.5\" PhysicalSizeY=\"0.5\"><Channel ID=\"Channel:0:0\" Name=\"DAPI\"/><Channel ID=\"Channel:0:1\" Name=\"CD3\"/><Channel ID=\"Channel:0:2\" Name=\"CD8\"/><Channel ID=\"Channel:0:3\" Name=\"Foxp3\"/><Channel ID=\"Channel:0:4\" Name=\"CD163\"/><Channel ID=\"Channel:0:5\" Name=\"PD1\"/><Channel ID=\"Channel:0:6\" Name=\"CD4\"/><Channel ID=\"Channel:0:7\" Name=\"TIM3\"/><Channel ID=\"Channel:0:8\" Name=\"CD39\"/><Channel ID=\"Channel:0:9\" Name=\"Autofluorescence\"/></Pixels></Image></OME>"
            );
            let mut f = Vec::new();
            f.extend_from_slice(b"II");
            f.extend_from_slice(&43u16.to_le_bytes());
            f.extend_from_slice(&8u16.to_le_bytes());
            f.extend_from_slice(&0u16.to_le_bytes());
            let ifd_off_pos = f.len();
            f.extend_from_slice(&0u64.to_le_bytes());
            let tile_off = f.len() as u64;
            let tile_bytes = raw_le.len() as u64;
            f.extend_from_slice(&raw_le);
            let xml_off = f.len() as u64;
            let mut xml_bytes = ome_xml.into_bytes();
            xml_bytes.push(0);
            let xml_len = xml_bytes.len() as u64;
            f.extend_from_slice(&xml_bytes);
            let bps_off = f.len() as u64;
            for _ in 0..n_ch { f.extend_from_slice(&32u16.to_le_bytes()); }
            let sf_off = f.len() as u64;
            for _ in 0..n_ch { f.extend_from_slice(&3u16.to_le_bytes()); }
            while f.len() % 8 != 0 { f.push(0); }
            let ifd_off = f.len() as u64;
            f[ifd_off_pos..ifd_off_pos + 8].copy_from_slice(&ifd_off.to_le_bytes());
            let mut entries: Vec<(u16, u16, u64, u64)> = vec![
                (256, 4, 1, w as u64),
                (257, 4, 1, h as u64),
                (258, 3, n_ch as u64, bps_off),
                (259, 3, 1, 1),
                (262, 3, 1, 1),
                (270, 2, xml_len, xml_off),
                (277, 3, 1, n_ch as u64),
                (284, 3, 1, 1),
                (322, 4, 1, w as u64),
                (323, 4, 1, h as u64),
                (324, 16, 1, tile_off),
                (325, 16, 1, tile_bytes),
                (339, 3, n_ch as u64, sf_off),
            ];
            entries.sort_by_key(|e| e.0);
            f.extend_from_slice(&(entries.len() as u64).to_le_bytes());
            for (tag, typ, cnt, val) in entries {
                f.extend_from_slice(&tag.to_le_bytes());
                f.extend_from_slice(&typ.to_le_bytes());
                f.extend_from_slice(&cnt.to_le_bytes());
                f.extend_from_slice(&val.to_le_bytes());
            }
            f.extend_from_slice(&0u64.to_le_bytes());
            fs::write(&tiff_path, f).unwrap();
        }

        // Classifier using `(Opal 520)` suffix to also exercise smart marker matching end-to-end
        let cls_json = json!({
            "object_classifier_type": "SimpleClassifier",
            "function": {
                "measurement": "Cytoplasm: CD8 (Opal 520) mean",
                "threshold": 3.0,
                "pathClassAbove": { "name": "CD8", "color": [0, 255, 0] }
            },
            "pathClasses": [{ "name": "CD8", "color": [0, 255, 0] }],
            "filter": "CELLS"
        });
        fs::write(
            proj_dir.join("classifiers").join("object_classifiers").join("CD8_Simple.json"),
            serde_json::to_vec_pretty(&cls_json).unwrap(),
        )
        .unwrap();

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 1,
                "imageName": "slide.ome.tif",
                "serverBuilder": { "builderType": "uri", "uri": "slide.ome.tif" }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let make_detect = |extra: Value| {
            let mut m = json!({
                "channel": 0,
                "requested_pixel_size_um": 0.5,
                "background_radius_um": 8.0,
                "background_by_reconstruction": true,
                "sigma_um": 1.25,
                "min_area_um2": 5.0,
                "max_area_um2": 400.0,
                "threshold": 1.0,
                "watershed_post_process": true,
                "cell_expansion_um": 2.0,
                "include_nuclei": true,
                "smooth_boundaries": true,
                "make_measurements": true,
                "measurement_schema": "classic"
            });
            if let (Some(dst), Some(src)) = (m.as_object_mut(), extra.as_object()) {
                for (k, v) in src {
                    dst.insert(k.clone(), v.clone());
                }
            }
            m.to_string()
        };

        // Session 1: Create initial saved flat `.qpdata`/`.qprust` store with 4 base cells
        {
            let (port, state, server_thread) =
                start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
            let origin = format!("http://127.0.0.1:{port}");
            let hdr = [
                ("Origin", origin.as_str()),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-QuPath-Token", state.token.as_str()),
            ];
            let r = http_call(port, "POST", "/api/slide/0/detect-cells", &hdr, make_detect(json!({})).as_bytes());
            assert_eq!(r.status, 200);
            let r_s = http_call(port, "POST", "/api/slide/0/save", &hdr, b"{}");
            assert_eq!(r_s.status, 200);
            request_shutdown(&state);
            let _ = server_thread.join();
        }

        // Session 2: Reopen saved Mmap store, exercise Overlay, Overlay->Overlay delta carry-forward,
        // `object_class_overrides` folding, `replace_existing=false`, and `save_slide` from Overlay!
        let saved_snapshot: Vec<(i64, i64, String, f64)>;
        {
            let (port, state, server_thread) =
                start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
            let origin = format!("http://127.0.0.1:{port}");
            let hdr = [
                ("Origin", origin.as_str()),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-QuPath-Token", state.token.as_str()),
            ];

            // 1. Partial rect detection over left half [0,0,128,256] -> creates StoreBacking::Overlay
            //    keeping 2 base cells (right half) + 2 new delta cells (left half)
            let r1 = http_call(
                port,
                "POST",
                "/api/slide/0/detect-cells",
                &hdr,
                make_detect(json!({ "region": [0.0, 0.0, 128.0, 256.0], "replace_existing": true })).as_bytes(),
            );
            assert_eq!(r1.status, 200, "partial 1 failed: {}", String::from_utf8_lossy(&r1.body));
            let v1: Value = serde_json::from_slice(&r1.body).unwrap();
            assert_eq!(v1["detected_count"].as_u64(), Some(2));
            assert_eq!(v1["object_counts"]["cells"].as_u64(), Some(4));

            // 2. Second partial rect detection over bottom-left [0,128,128,256] -> Overlay -> Overlay
            //    carrying forward TL delta cell + 2 base right cells + 1 new BL delta cell
            let r2 = http_call(
                port,
                "POST",
                "/api/slide/0/detect-cells",
                &hdr,
                make_detect(json!({ "region": [0.0, 128.0, 128.0, 256.0], "replace_existing": true })).as_bytes(),
            );
            assert_eq!(r2.status, 200);
            let v2: Value = serde_json::from_slice(&r2.body).unwrap();
            assert_eq!(v2["detected_count"].as_u64(), Some(1));
            assert_eq!(v2["object_counts"]["cells"].as_u64(), Some(4));

            // 3. Classify on Overlay store (populates `live.object_class_overrides`; TL & BL become CD8)
            let r_cls = http_call(
                port,
                "POST",
                "/api/slide/0/classify",
                &hdr,
                json!({ "classifier_name": "CD8_Simple" }).to_string().as_bytes(),
            );
            assert_eq!(r_cls.status, 200, "classify failed: {}", String::from_utf8_lossy(&r_cls.body));

            // 4. Third partial rect detection over top-right [128,0,256,128] -> folds `object_class_overrides`
            //    for preserved TL & BL (must stay "CD8"!) while replacing TR
            let r3 = http_call(
                port,
                "POST",
                "/api/slide/0/detect-cells",
                &hdr,
                make_detect(json!({ "region": [128.0, 0.0, 256.0, 128.0], "replace_existing": true })).as_bytes(),
            );
            assert_eq!(r3.status, 200);
            let v3: Value = serde_json::from_slice(&r3.body).unwrap();
            assert_eq!(v3["object_counts"]["cells"].as_u64(), Some(4));

            // 5. Partial rect detection with `replace_existing: false` over BR [128,128,256,256] -> adds 1 -> 5 cells
            let r4 = http_call(
                port,
                "POST",
                "/api/slide/0/detect-cells",
                &hdr,
                make_detect(json!({ "region": [128.0, 128.0, 256.0, 256.0], "replace_existing": false })).as_bytes(),
            );
            assert_eq!(r4.status, 200);
            let v4: Value = serde_json::from_slice(&r4.body).unwrap();
            assert_eq!(v4["detected_count"].as_u64(), Some(1));
            assert_eq!(v4["object_counts"]["cells"].as_u64(), Some(5));

            let r_m_before = http_call(port, "GET", "/api/slide/0/measurements?kind=cells&offset=0&limit=20", &hdr, &[]);
            assert_eq!(r_m_before.status, 200);
            let mv_before: Value = serde_json::from_slice(&r_m_before.body).unwrap();
            assert_eq!(mv_before["total"].as_u64(), Some(5));
            let mut snap: Vec<(i64, i64, String, f64)> = mv_before["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    (
                        row["centroid_x"].as_f64().unwrap().round() as i64,
                        row["centroid_y"].as_f64().unwrap().round() as i64,
                        row["class_name"].as_str().unwrap_or("").to_string(),
                        row["values"]["Nucleus: DAPI mean"].as_f64().unwrap(),
                    )
                })
                .collect();
            snap.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
            let cd8_count = snap.iter().filter(|r| r.2 == "CD8").count();
            assert_eq!(cd8_count, 2, "expected 2 preserved CD8 cells after folding overrides, got {:?}", snap);
            saved_snapshot = snap;

            // 6. Save Overlay store to `.qpdata` + `.qprust`
            let r_save = http_call(port, "POST", "/api/slide/0/save", &hdr, b"{}");
            assert_eq!(r_save.status, 200, "save from Overlay failed: {}", String::from_utf8_lossy(&r_save.body));

            request_shutdown(&state);
            let _ = server_thread.join();
        }

        // Session 3: Reopen from saved `.qpdata`/`.qprust`, verify exact parity, then test
        // full-cover annotation (`kept_preserved_count == 0` offset-shift fallback)!
        {
            let (port, state, server_thread) =
                start_headless_server(0, data_dir.clone(), None, Some(&proj_dir)).unwrap();
            let origin = format!("http://127.0.0.1:{port}");
            let hdr = [
                ("Origin", origin.as_str()),
                ("Sec-Fetch-Site", "same-origin"),
                ("X-QuPath-Token", state.token.as_str()),
            ];

            let r_m_after = http_call(port, "GET", "/api/slide/0/measurements?kind=cells&offset=0&limit=20", &hdr, &[]);
            assert_eq!(r_m_after.status, 200);
            let mv_after: Value = serde_json::from_slice(&r_m_after.body).unwrap();
            assert_eq!(mv_after["total"].as_u64(), Some(5));
            let mut reopened: Vec<(i64, i64, String, f64)> = mv_after["rows"]
                .as_array()
                .unwrap()
                .iter()
                .map(|row| {
                    (
                        row["centroid_x"].as_f64().unwrap().round() as i64,
                        row["centroid_y"].as_f64().unwrap().round() as i64,
                        row["class_name"].as_str().unwrap_or("").to_string(),
                        row["values"]["Nucleus: DAPI mean"].as_f64().unwrap(),
                    )
                })
                .collect();
            reopened.sort_by(|a, b| (a.0, a.1, &a.2).cmp(&(b.0, b.1, &b.2)));
            assert_eq!(reopened.len(), saved_snapshot.len());
            for (a, b) in reopened.iter().zip(saved_snapshot.iter()) {
                assert_eq!((a.0, a.1, &a.2), (b.0, b.1, &b.2), "centroid/class mismatch after Overlay save/reopen");
                assert!((a.3 - b.3).abs() < 1e-3, "DAPI mean mismatch after Overlay save/reopen: {} vs {}", a.3, b.3);
            }

            // Add a full-slide annotation covering ALL 5 existing cells (`kept_preserved_count == 0`)
            let ann_body = json!({
                "action": "add",
                "class_name": "Tissue",
                "rings": [[[0.0, 0.0], [256.0, 0.0], [256.0, 256.0], [0.0, 256.0]]]
            })
            .to_string();
            let r_ann = http_call(port, "POST", "/api/slide/0/annotations", &hdr, ann_body.as_bytes());
            assert_eq!(r_ann.status, 200, "add annotation failed: {}", String::from_utf8_lossy(&r_ann.body));
            let ann_v: Value = serde_json::from_slice(&r_ann.body).unwrap();
            let ann_id = ann_v["annotation"]["id"]
                .as_str()
                .or_else(|| ann_v["annotations"][0]["id"].as_str())
                .unwrap_or_else(|| panic!("unexpected add annotation response: {ann_v}"))
                .to_string();

            // Run annotation-scope detection replacing all existing cells -> exercises `kept_preserved_count == 0`
            let r_fc = http_call(
                port,
                "POST",
                "/api/slide/0/detect-cells",
                &hdr,
                make_detect(json!({ "annotation_ids": [ann_id], "replace_existing": true })).as_bytes(),
            );
            assert_eq!(r_fc.status, 200, "full-cover annotation detect failed: {}", String::from_utf8_lossy(&r_fc.body));
            let fcv: Value = serde_json::from_slice(&r_fc.body).unwrap();
            assert_eq!(fcv["detected_count"].as_u64(), Some(4));
            assert_eq!(fcv["object_counts"]["cells"].as_u64(), Some(4));
            assert_eq!(fcv["object_counts"]["annotations"].as_u64(), Some(1));

            // Save & verify annotation geometry and measurements survived offset-shift fallback
            let r_save2 = http_call(port, "POST", "/api/slide/0/save", &hdr, b"{}");
            assert_eq!(r_save2.status, 200);
            let r_anns = http_call(port, "GET", "/api/slide/0/annotations", &hdr, &[]);
            let anns_v: Value = serde_json::from_slice(&r_anns.body).unwrap();
            assert_eq!(anns_v["annotations"].as_array().unwrap().len(), 1);
            assert_eq!(anns_v["annotations"][0]["rings"][0].as_array().unwrap().len(), 4);

            request_shutdown(&state);
            let _ = server_thread.join();
        }

        let _ = fs::remove_dir_all(&base);
    }

    #[test]
    fn metadata_dimension_mismatch_warns_and_uses_file_size() {
        let base = std::env::temp_dir().join(format!(
            "qp_desktop_meta_mismatch_{}_{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let proj_dir = base.join("proj");
        let data_dir = base.join("data");
        fs::create_dir_all(&proj_dir).unwrap();
        let tif_path = proj_dir.join("I18_2.ome.tif");
        write_synthetic_10ch_f32_bigtiff(&tif_path);

        let qpproj = json!({
            "version": "0.7.0",
            "images": [{
                "entryID": 15,
                "imageName": "I18_1.ome.tif",
                "serverBuilder": {
                    "builderType": "uri",
                    "uri": "I18_2.ome.tif",
                    "metadata": {
                        "width": 960,
                        "height": 900,
                        "channels": [{ "name": "DAPI" }, { "name": "CD8" }]
                    }
                }
            }]
        });
        fs::write(
            proj_dir.join("project.qpproj"),
            serde_json::to_vec_pretty(&qpproj).unwrap(),
        )
        .unwrap();

        let (port, state, server_thread) =
            start_headless_server(0, data_dir, None, Some(&proj_dir)).unwrap();
        let origin = format!("http://127.0.0.1:{port}");
        let hdr = [
            ("Origin", origin.as_str()),
            ("Sec-Fetch-Site", "same-origin"),
            ("X-QuPath-Token", state.token.as_str()),
        ];

        let r_info = http_call(port, "GET", "/api/slide/0/info", &hdr, &[]);
        assert_eq!(r_info.status, 200);
        let v: Value = serde_json::from_slice(&r_info.body).unwrap();
        // Viewer always uses the actual TIFF file's dimensions, never stale .qpproj dimensions.
        assert_eq!(v["width"].as_u64(), Some(1088));
        assert_eq!(v["height"].as_u64(), Some(1024));
        let warn = v["metadata_warning"].as_str().expect("expected metadata_warning");
        assert!(warn.contains("960×900"), "warning missing expected dims: {warn}");
        assert!(warn.contains("1088×1024"), "warning missing actual dims: {warn}");
        assert!(warn.contains("I18_2.ome.tif"), "warning missing filename: {warn}");

        request_shutdown(&state);
        let _ = server_thread.join();
        let _ = fs::remove_dir_all(&base);
    }
}
