// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Self-updater backend for packaged pure-Rust `QuPath-Rust` (stable) and `QuPath-Rust-Dev` (dev)
//! desktop builds (macOS Apple Silicon `.app` bundle and Windows x64 folder).
//!
//! Automatically selects the release channel from the installed bundle/executable name (or
//! `QUPATH_RUST_UPDATE_CHANNEL`), fetches `version.json` from the matching Cloudflare R2 channel,
//! compares the remote commit SHA against the compiled-in `QUPATH_DESKTOP_COMMIT`, downloads and
//! SHA-256-verifies the platform archive into a sibling staging folder, pre-extracts it, and spawns
//! a detached OS swap-and-relaunch script that waits for the current process to exit, atomically
//! replaces the install, and relaunches with `--project <path>` if a project was open.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{SystemTime, UNIX_EPOCH};

pub const DEFAULT_STABLE_UPDATE_BASE: &str = "https://qupath-rust.pkheisig.workers.dev/downloads";
pub const DEFAULT_DEV_UPDATE_BASE: &str = "https://qupath-rust-dev.pkheisig.workers.dev/downloads";
pub const DEFAULT_UPDATE_BASE: &str = DEFAULT_STABLE_UPDATE_BASE;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReleaseChannel {
    Stable,
    Dev,
}

impl ReleaseChannel {
    pub const fn update_base(self) -> &'static str {
        match self {
            Self::Stable => DEFAULT_STABLE_UPDATE_BASE,
            Self::Dev => DEFAULT_DEV_UPDATE_BASE,
        }
    }

    pub const fn app_name(self) -> &'static str {
        match self {
            Self::Stable => "QuPath-Rust",
            Self::Dev => "QuPath-Rust-Dev",
        }
    }

    pub fn artifact_name_for_platform(self) -> Option<String> {
        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            return Some(format!("{}-darwin-arm64.tar.gz", self.app_name()));
        }
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        {
            return Some(format!("{}-windows-x64.zip", self.app_name()));
        }
        #[allow(unreachable_code)]
        None
    }
}

/// Detect whether an installed app or executable path belongs to the `Dev` or `Stable` channel.
/// Scans from the innermost segment outward (up to 4 segments, handling both `/` and `\`
/// separators) and returns on the first explicit channel match (`qupath-rust-dev` or
/// `qupath-rust`) so unrelated outer ancestor directories cannot override the actual install name.
pub fn detect_channel_from_path(path: &Path) -> ReleaseChannel {
    let raw = path.to_string_lossy();
    for seg in raw.rsplit(['/', '\\']).filter(|seg| !seg.is_empty()).take(4) {
        let lower = seg.to_ascii_lowercase();
        let stem = lower
            .strip_suffix(".app")
            .or_else(|| lower.strip_suffix(".exe"))
            .unwrap_or(&lower);
        if stem == "qupath-rust-dev" {
            return ReleaseChannel::Dev;
        }
        if stem == "qupath-rust" {
            return ReleaseChannel::Stable;
        }
    }
    ReleaseChannel::Stable
}

pub fn detect_release_channel() -> ReleaseChannel {
    if let Ok(ov) = std::env::var("QUPATH_RUST_UPDATE_CHANNEL") {
        match ov.trim().to_ascii_lowercase().as_str() {
            "dev" => return ReleaseChannel::Dev,
            "stable" | "main" => return ReleaseChannel::Stable,
            _ => {}
        }
    }
    if let Ok(test_root) = std::env::var("QUPATH_RUST_TEST_INSTALL_ROOT") {
        let t = test_root.trim();
        if !t.is_empty() {
            return detect_channel_from_path(Path::new(t));
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        return detect_channel_from_path(&exe);
    }
    ReleaseChannel::Stable
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct InstallTarget {
    pub install_root: PathBuf,
    pub relaunch_exe: PathBuf,
    pub is_mac_app: bool,
    pub writable: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct UpdateCheckResult {
    pub update_available: bool,
    pub installed_commit: String,
    pub remote_commit: String,
    pub remote_version: String,
    pub built_at: String,
    pub artifact_name: Option<String>,
    pub download_url: Option<String>,
    pub sha256: Option<String>,
    pub size_bytes: u64,
    pub can_self_update: bool,
    pub error: Option<String>,
}

pub fn get_update_base_url() -> String {
    let raw = std::env::var("QUPATH_RUST_UPDATE_BASE")
        .ok()
        .filter(|s| !s.trim().is_empty())
        .or_else(|| {
            std::env::var("QUPATH_RUST_DEV_INSTALL_BASE")
                .ok()
                .filter(|s| !s.trim().is_empty())
        })
        .unwrap_or_else(|| detect_release_channel().update_base().to_string());
    raw.trim().trim_end_matches('/').to_string()
}

pub fn installed_commit() -> String {
    if let Ok(override_c) = std::env::var("QUPATH_RUST_INSTALLED_COMMIT") {
        let t = override_c.trim();
        if !t.is_empty() {
            return t.to_string();
        }
    }
    env!("QUPATH_DESKTOP_COMMIT").trim().to_string()
}

pub fn detect_artifact_name() -> Option<String> {
    if let Ok(ov) = std::env::var("QUPATH_RUST_UPDATE_ARTIFACT") {
        let t = ov.trim();
        if !t.is_empty() {
            return Some(t.to_string());
        }
    }
    detect_release_channel().artifact_name_for_platform()
}

pub fn commits_match(a: &str, b: &str) -> bool {
    let a = a.trim().to_ascii_lowercase();
    let b = b.trim().to_ascii_lowercase();
    if a.is_empty() || b.is_empty() || a == "unknown" || b == "unknown" {
        return false;
    }
    if a == b {
        return true;
    }
    let min_len = a.len().min(b.len());
    min_len >= 7 && (a.starts_with(&b) || b.starts_with(&a))
}

fn dir_is_writable(dir: &Path) -> bool {
    if !dir.is_dir() {
        return false;
    }
    let probe = dir.join(format!(
        ".qupath-write-probe-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    match fs::File::create(&probe) {
        Ok(_) => {
            let _ = fs::remove_file(&probe);
            true
        }
        Err(_) => false,
    }
}

/// Detect whether we are running from an installed `QuPath-Rust.app` / `QuPath-Rust-Dev.app`
/// bundle (macOS) or `QuPath-Rust\` / `QuPath-Rust-Dev\` directory (Windows). Returns `None` for
/// `cargo run` / `target/` dev binaries.
pub fn detect_install_target() -> Option<InstallTarget> {
    if let Ok(test_root) = std::env::var("QUPATH_RUST_TEST_INSTALL_ROOT") {
        let t = test_root.trim();
        if !t.is_empty() {
            let root = PathBuf::from(t);
            let is_mac_app = cfg!(target_os = "macos")
                && root
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("app"));
            let relaunch_exe = if is_mac_app {
                root.clone()
            } else {
                let app_name = detect_channel_from_path(&root).app_name();
                root.join(format!("{app_name}.exe"))
            };
            let writable = root.parent().is_some_and(dir_is_writable);
            return Some(InstallTarget {
                install_root: root,
                relaunch_exe,
                is_mac_app,
                writable,
            });
        }
    }

    let exe = std::env::current_exe().ok()?;
    resolve_install_target_from_exe(&exe)
}

pub fn is_dedicated_windows_install_dir(dir: &Path) -> bool {
    let dir_str = dir.to_string_lossy().to_ascii_lowercase();
    if dir_str.ends_with("\\target\\release")
        || dir_str.ends_with("\\target\\debug")
        || dir_str.contains("\\target\\x86_64-")
        || dir_str.contains("\\deps")
    {
        return false;
    }
    // Extract basename cleanly even when testing Windows paths on macOS/Linux.
    let base = dir_str
        .trim_end_matches(['\\', '/'])
        .rsplit(['\\', '/'])
        .next()
        .unwrap_or("");
    base.starts_with("qupath-rust")
}

pub fn resolve_install_target_from_exe(exe: &Path) -> Option<InstallTarget> {
    #[cfg(target_os = "macos")]
    {
        // .../QuPath-Rust-Dev.app/Contents/MacOS/qupath-desktop
        let macos_dir = exe.parent()?;
        let contents_dir = macos_dir.parent()?;
        let bundle_dir = contents_dir.parent()?;
        let is_contents = contents_dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n == "Contents");
        let is_app = bundle_dir
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("app"));
        if is_contents && is_app {
            let writable = bundle_dir.parent().is_some_and(dir_is_writable);
            return Some(InstallTarget {
                install_root: bundle_dir.to_path_buf(),
                relaunch_exe: bundle_dir.to_path_buf(),
                is_mac_app: true,
                writable,
            });
        }
        return None;
    }

    #[cfg(target_os = "windows")]
    {
        let dir = exe.parent()?;
        // Require a dedicated install folder (basename starting with `QuPath-Rust`, never cargo
        // `target/` or shared folders like Downloads/Desktop) so updates can never delete unrelated files.
        if !is_dedicated_windows_install_dir(dir) {
            return None;
        }
        let exe_name = exe
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if exe_name == "qupath-rust.exe"
            || exe_name == "qupath-rust-dev.exe"
            || exe_name == "qupath-desktop.exe"
            // The Java updater validates and relaunches this filename in the stable ZIP.
            || (exe_name == "qupath-0.7.0.exe" && dir.join("QuPath-Rust.exe").is_file())
        {
            let writable = dir.parent().is_some_and(dir_is_writable);
            return Some(InstallTarget {
                install_root: dir.to_path_buf(),
                relaunch_exe: exe.to_path_buf(),
                is_mac_app: false,
                writable,
            });
        }
        return None;
    }

    #[allow(unreachable_code)]
    None
}

pub fn check_for_update() -> UpdateCheckResult {
    let local_commit = installed_commit();
    let artifact = detect_artifact_name();
    let target = detect_install_target();
    let can_self_update = artifact.is_some() && target.as_ref().is_some_and(|t| t.writable);

    let Some(artifact_name) = artifact else {
        return UpdateCheckResult {
            update_available: false,
            installed_commit: local_commit,
            remote_commit: String::new(),
            remote_version: String::new(),
            built_at: String::new(),
            artifact_name: None,
            download_url: None,
            sha256: None,
            size_bytes: 0,
            can_self_update: false,
            error: Some("Automatic updates are not supported on this platform.".into()),
        };
    };

    let base_url = get_update_base_url();
    let manifest_url = format!("{base_url}/version.json");
    let raw = match fetch_url_bytes(&manifest_url, 20) {
        Ok(b) => b,
        Err(e) => {
            return UpdateCheckResult {
                update_available: false,
                installed_commit: local_commit,
                remote_commit: String::new(),
                remote_version: String::new(),
                built_at: String::new(),
                artifact_name: Some(artifact_name),
                download_url: None,
                sha256: None,
                size_bytes: 0,
                can_self_update,
                error: Some(e),
            };
        }
    };

    parse_manifest(&raw, &base_url, &artifact_name, &local_commit, can_self_update)
}

pub fn parse_manifest(
    raw_json: &[u8],
    base_url: &str,
    artifact_name: &str,
    local_commit: &str,
    can_self_update: bool,
) -> UpdateCheckResult {
    let Ok(root) = serde_json::from_slice::<Value>(raw_json) else {
        return UpdateCheckResult {
            update_available: false,
            installed_commit: local_commit.to_string(),
            remote_commit: String::new(),
            remote_version: String::new(),
            built_at: String::new(),
            artifact_name: Some(artifact_name.to_string()),
            download_url: None,
            sha256: None,
            size_bytes: 0,
            can_self_update,
            error: Some("Invalid update manifest JSON.".into()),
        };
    };
    let remote_version = root
        .get("version")
        .and_then(|v| v.as_str())
        .unwrap_or("0.1.0")
        .to_string();
    let remote_commit = root
        .get("commit")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_string();
    let built_at = root
        .get("built_at")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();

    let art = root
        .get("artifacts")
        .and_then(|a| a.get(artifact_name))
        .and_then(|v| v.as_object());
    let Some(art_obj) = art else {
        return UpdateCheckResult {
            update_available: false,
            installed_commit: local_commit.to_string(),
            remote_commit,
            remote_version,
            built_at,
            artifact_name: Some(artifact_name.to_string()),
            download_url: None,
            sha256: None,
            size_bytes: 0,
            can_self_update,
            error: Some(format!("No update package found for {artifact_name}.")),
        };
    };

    let sha256 = art_obj
        .get("sha256")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let size_bytes = art_obj.get("size").and_then(|v| v.as_u64()).unwrap_or(0);
    if sha256.len() != 64 || !sha256.bytes().all(|b| b.is_ascii_hexdigit()) {
        return UpdateCheckResult {
            update_available: false,
            installed_commit: local_commit.to_string(),
            remote_commit,
            remote_version,
            built_at,
            artifact_name: Some(artifact_name.to_string()),
            download_url: None,
            sha256: None,
            size_bytes,
            can_self_update,
            error: Some("Update manifest is missing a valid SHA-256 checksum.".into()),
        };
    }

    let update_available = !remote_commit.is_empty() && !commits_match(local_commit, &remote_commit);
    let download_url = format!("{base_url}/{artifact_name}");

    UpdateCheckResult {
        update_available,
        installed_commit: local_commit.to_string(),
        remote_commit,
        remote_version,
        built_at,
        artifact_name: Some(artifact_name.to_string()),
        download_url: Some(download_url),
        sha256: Some(sha256),
        size_bytes,
        can_self_update,
        error: None,
    }
}

#[derive(Debug)]
pub struct StagedUpdate {
    pub check: UpdateCheckResult,
    pub target: InstallTarget,
    pub staging_dir: PathBuf,
    pub extracted_root: PathBuf,
}

#[derive(Debug)]
pub enum UpdateApplyError {
    Dirty,
    Failed(String),
}

/// Download, SHA-256-verify, and pre-extract the update archive into a sibling staging folder
/// without spawning the swap script yet (allowing the caller to re-check dirty state before commit).
pub fn stage_update() -> Result<StagedUpdate, String> {
    let check = check_for_update();
    if let Some(ref err) = check.error {
        return Err(err.clone());
    }
    let Some(download_url) = check.download_url.as_deref() else {
        return Err("No update download URL available.".into());
    };
    let Some(expected_sha) = check.sha256.as_deref() else {
        return Err("No update SHA-256 checksum available.".into());
    };
    let Some(artifact_name) = check.artifact_name.as_deref() else {
        return Err("Unsupported platform for automatic updates.".into());
    };
    let Some(target) = detect_install_target() else {
        return Err("Automatic updates are only available in the installed desktop app.".into());
    };
    if !target.writable {
        return Err(format!(
            "Install directory is not writable: {}",
            target.install_root.display()
        ));
    }
    let Some(parent) = target.install_root.parent() else {
        return Err("Could not determine install parent directory.".into());
    };

    let pid = std::process::id();
    let ts = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let staging_dir = parent.join(format!(".qupath-rust-update-{pid}-{ts}"));
    fs::create_dir_all(&staging_dir)
        .map_err(|e| format!("Failed creating staging directory: {e}"))?;

    let stage_result = (|| -> Result<PathBuf, String> {
        let archive_path = staging_dir.join(artifact_name);
        download_url_to_file(download_url, &archive_path, 600)?;

        let actual_sha = sha256_file(&archive_path)?;
        if !actual_sha.eq_ignore_ascii_case(expected_sha) {
            return Err(format!(
                "SHA-256 mismatch (expected {expected_sha}, got {actual_sha})"
            ));
        }

        let extract_dir = staging_dir.join("extracted");
        fs::create_dir_all(&extract_dir)
            .map_err(|e| format!("Failed creating extract directory: {e}"))?;

        let extracted_root = if target.is_mac_app {
            extract_mac_tar_gz(&archive_path, &extract_dir)?
        } else {
            extract_windows_zip(&archive_path, &extract_dir)?
        };
        let _ = fs::remove_file(&archive_path);
        Ok(extracted_root)
    })();

    match stage_result {
        Ok(extracted_root) => Ok(StagedUpdate {
            check,
            target,
            staging_dir,
            extracted_root,
        }),
        Err(e) => {
            let _ = fs::remove_dir_all(&staging_dir);
            Err(e)
        }
    }
}

pub fn cleanup_staged_update(staged: StagedUpdate) {
    let _ = fs::remove_dir_all(&staged.staging_dir);
}

pub fn commit_staged_update(
    staged: StagedUpdate,
    open_project_path: Option<&str>,
) -> Result<UpdateCheckResult, String> {
    if let Err(e) = spawn_swap_and_relaunch(
        &staged.target,
        &staged.extracted_root,
        &staged.staging_dir,
        open_project_path,
    ) {
        let _ = fs::remove_dir_all(&staged.staging_dir);
        return Err(e);
    }
    Ok(staged.check)
}

fn apply_update_with_stage_fn<S, C, F>(
    stage: S,
    commit: C,
    is_dirty: F,
) -> Result<UpdateCheckResult, UpdateApplyError>
where
    S: FnOnce() -> Result<StagedUpdate, String>,
    C: FnOnce(StagedUpdate) -> Result<UpdateCheckResult, String>,
    F: Fn() -> bool,
{
    if is_dirty() {
        return Err(UpdateApplyError::Dirty);
    }
    let staged = stage().map_err(UpdateApplyError::Failed)?;
    if is_dirty() {
        cleanup_staged_update(staged);
        return Err(UpdateApplyError::Dirty);
    }
    commit(staged).map_err(UpdateApplyError::Failed)
}

/// Two-phase update helper: checks `is_dirty()` BEFORE staging and AGAIN AFTER staging right
/// before committing the swap script, cleaning up the staging directory if edits occurred mid-download.
pub fn apply_update_with_dirty_check<F: Fn() -> bool>(
    open_project_path: Option<&str>,
    is_dirty: F,
) -> Result<UpdateCheckResult, UpdateApplyError> {
    apply_update_with_stage_fn(
        stage_update,
        |staged| commit_staged_update(staged, open_project_path),
        is_dirty,
    )
}

/// Download, SHA-256-verify, extract, and launch the detached swap-and-relaunch script.
/// Caller should trigger graceful app shutdown immediately after sending the HTTP reply.
pub fn apply_update(open_project_path: Option<&str>) -> Result<UpdateCheckResult, String> {
    let staged = stage_update()?;
    commit_staged_update(staged, open_project_path)
}

fn file_url_to_path(url: &str) -> Option<PathBuf> {
    let rest = url.strip_prefix("file://")?;
    let decoded = crate::project::percent_decode(rest);
    #[cfg(target_os = "windows")]
    {
        if let Some(stripped) = decoded.strip_prefix('/') {
            let b = stripped.as_bytes();
            if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
                return Some(PathBuf::from(stripped.replace('/', "\\")));
            }
        }
    }
    Some(PathBuf::from(decoded))
}

fn fetch_url_bytes(url: &str, timeout_secs: u32) -> Result<Vec<u8>, String> {
    if let Some(local) = file_url_to_path(url) {
        return fs::read(&local)
            .map_err(|e| format!("Could not read local update file {}: {e}", local.display()));
    }
    let curl = if cfg!(windows) { "curl.exe" } else { "/usr/bin/curl" };
    let mut cmd = Command::new(curl);
    cmd.args([
        "-fsSL",
        "--connect-timeout",
        "10",
        "--max-time",
        &timeout_secs.to_string(),
        "-H",
        "Cache-Control: no-cache",
        url,
    ]);
    configure_no_window(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("Could not run {curl}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            "Could not reach the update server.".into()
        } else {
            format!("Update check failed: {stderr}")
        });
    }
    Ok(out.stdout)
}

fn download_url_to_file(url: &str, dest: &Path, timeout_secs: u32) -> Result<(), String> {
    if let Some(local) = file_url_to_path(url) {
        fs::copy(&local, dest)
            .map_err(|e| format!("Failed copying local archive {}: {e}", local.display()))?;
        return Ok(());
    }
    let curl = if cfg!(windows) { "curl.exe" } else { "/usr/bin/curl" };
    let mut cmd = Command::new(curl);
    cmd.args([
        "-fsSL",
        "--retry",
        "2",
        "--retry-delay",
        "2",
        "--connect-timeout",
        "15",
        "--max-time",
        &timeout_secs.to_string(),
        "-H",
        "Cache-Control: no-cache",
        "-o",
    ])
    .arg(dest)
    .arg(url);
    configure_no_window(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("Could not run {curl}: {e}"))?;
    if !out.status.success() {
        let stderr = String::from_utf8_lossy(&out.stderr).trim().to_string();
        return Err(if stderr.is_empty() {
            "Failed downloading update package.".into()
        } else {
            format!("Download failed: {stderr}")
        });
    }
    let len = fs::metadata(dest).map(|m| m.len()).unwrap_or(0);
    if len == 0 {
        return Err("Downloaded update package is empty.".into());
    }
    Ok(())
}

fn extract_mac_tar_gz(archive: &Path, extract_dir: &Path) -> Result<PathBuf, String> {
    let out = Command::new("/usr/bin/tar")
        .arg("-xzf")
        .arg(archive)
        .arg("-C")
        .arg(extract_dir)
        .output()
        .map_err(|e| format!("Failed running tar: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Failed extracting macOS archive: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }
    let app = fs::read_dir(extract_dir)
        .ok()
        .and_then(|rd| {
            rd.flatten().map(|e| e.path()).find(|p| {
                p.is_dir()
                    && p.extension()
                        .and_then(|e| e.to_str())
                        .is_some_and(|e| e.eq_ignore_ascii_case("app"))
            })
        })
        .ok_or_else(|| "Extracted macOS archive contains no .app bundle.".to_string())?;
    if !app.join("Contents").join("MacOS").is_dir() {
        return Err("Extracted .app bundle is missing Contents/MacOS.".into());
    }
    let _ = Command::new("/usr/bin/xattr")
        .args(["-dr", "com.apple.quarantine"])
        .arg(&app)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
    Ok(app)
}

fn extract_windows_zip(archive: &Path, extract_dir: &Path) -> Result<PathBuf, String> {
    let ps = format!(
        "Expand-Archive -LiteralPath {} -DestinationPath {} -Force",
        ps_quote(&archive.to_string_lossy()),
        ps_quote(&extract_dir.to_string_lossy())
    );
    let mut cmd = Command::new("powershell.exe");
    cmd.args(["-NoProfile", "-NonInteractive", "-Command", &ps]);
    configure_no_window(&mut cmd);
    let out = cmd
        .output()
        .map_err(|e| format!("Failed running PowerShell Expand-Archive: {e}"))?;
    if !out.status.success() {
        return Err(format!(
            "Failed extracting Windows archive: {}",
            String::from_utf8_lossy(&out.stderr).trim()
        ));
    }

    // Locate extracted app root directory containing the `.exe`
    let mut exe_found: Option<PathBuf> = None;
    let mut stack = vec![extract_dir.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_dir() {
                stack.push(p);
            } else if p
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("exe"))
            {
                let name = p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if !name.contains("console") {
                    exe_found = Some(p);
                    break;
                }
            }
        }
        if exe_found.is_some() {
            break;
        }
    }
    let exe_path = exe_found.ok_or_else(|| "Extracted Windows archive contains no .exe.".to_string())?;
    let app_root = exe_path
        .parent()
        .ok_or_else(|| "Extracted Windows archive has invalid root.".to_string())?
        .to_path_buf();

    let unblock = format!(
        "Get-ChildItem -LiteralPath {} -Recurse -File | Unblock-File -ErrorAction SilentlyContinue",
        ps_quote(&app_root.to_string_lossy())
    );
    let mut ucmd = Command::new("powershell.exe");
    ucmd.args(["-NoProfile", "-NonInteractive", "-Command", &unblock]);
    configure_no_window(&mut ucmd);
    let _ = ucmd.output();

    Ok(app_root)
}

fn spawn_swap_and_relaunch(
    target: &InstallTarget,
    staged_root: &Path,
    staging_parent: &Path,
    open_project_path: Option<&str>,
) -> Result<(), String> {
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();

    if target.is_mac_app {
        let script_path = tmp_dir.join(format!("qupath-rust-swap-{pid}.sh"));
        let script = build_mac_swap_script(
            pid,
            &target.install_root,
            staged_root,
            staging_parent,
            open_project_path,
        );
        fs::write(&script_path, script)
            .map_err(|e| format!("Failed writing macOS swap script: {e}"))?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&script_path, fs::Permissions::from_mode(0o700));
        }
        Command::new("/bin/sh")
            .args([
                "-c",
                &format!(
                    "nohup /bin/sh {} >/dev/null 2>&1 </dev/null &",
                    sh_quote(&script_path.to_string_lossy())
                ),
            ])
            .current_dir(&tmp_dir)
            .spawn()
            .map_err(|e| format!("Failed launching macOS swap script: {e}"))?;
        Ok(())
    } else {
        let script_path = tmp_dir.join(format!("qupath-rust-swap-{pid}.ps1"));
        let script = build_windows_swap_script(
            pid,
            &target.install_root,
            staged_root,
            staging_parent,
            &target.relaunch_exe,
            open_project_path,
        );
        fs::write(&script_path, script)
            .map_err(|e| format!("Failed writing Windows swap script: {e}"))?;
        let mut cmd = Command::new("powershell.exe");
        cmd.args([
            "-NoProfile",
            "-WindowStyle",
            "Hidden",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
        ])
        .arg(&script_path)
        .current_dir(&tmp_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
        configure_detached(&mut cmd);
        cmd.spawn()
            .map_err(|e| format!("Failed launching Windows swap script: {e}"))?;
        Ok(())
    }
}

pub fn build_mac_swap_script(
    pid: u32,
    target: &Path,
    staged: &Path,
    staging_parent: &Path,
    open_project_path: Option<&str>,
) -> String {
    let proj = open_project_path.unwrap_or("");
    let backup = format!("{}.old.{pid}", target.to_string_lossy());
    format!(
        "#!/bin/sh\n\
         cd /tmp 2>/dev/null || cd /\n\
         PID={pid}\n\
         TARGET={target}\n\
         STAGED={staged}\n\
         BACKUP={backup}\n\
         STAGING_PARENT={staging_parent}\n\
         PROJECT={proj}\n\
         i=0\n\
         while kill -0 \"$PID\" 2>/dev/null && [ $i -lt 150 ]; do\n\
           sleep 0.2\n\
           i=$((i + 1))\n\
         done\n\
         rm -rf \"$BACKUP\"\n\
         if mv \"$TARGET\" \"$BACKUP\"; then\n\
           if mv \"$STAGED\" \"$TARGET\"; then\n\
             rm -rf \"$BACKUP\"\n\
             /usr/bin/xattr -dr com.apple.quarantine \"$TARGET\" 2>/dev/null || true\n\
             ICNS=\"$TARGET/Contents/Resources/QuPath.icns\"\n\
             if [ -f \"$ICNS\" ]; then\n\
               /usr/bin/osascript -l JavaScript -e 'ObjC.import(\"AppKit\"); function run(argv) {{ var img = $.NSImage.alloc.initWithContentsOfFile(argv[1]); if (img) $.NSWorkspace.sharedWorkspace.setIconForFileOptions(img, argv[0], 0); }}' \"$TARGET\" \"$ICNS\" >/dev/null 2>&1 || true\n\
             fi\n\
           else\n\
             mv \"$BACKUP\" \"$TARGET\" 2>/dev/null || true\n\
           fi\n\
         fi\n\
         rm -rf \"$STAGING_PARENT\"\n\
         if [ -n \"$PROJECT\" ] && [ -e \"$PROJECT\" ]; then\n\
           /usr/bin/open -n -a \"$TARGET\" --args --project \"$PROJECT\"\n\
         else\n\
           /usr/bin/open -n -a \"$TARGET\"\n\
         fi\n\
         rm -f \"$0\"\n",
        target = sh_quote(&target.to_string_lossy()),
        staged = sh_quote(&staged.to_string_lossy()),
        backup = sh_quote(&backup),
        staging_parent = sh_quote(&staging_parent.to_string_lossy()),
        proj = sh_quote(proj),
    )
}

pub fn build_windows_swap_script(
    pid: u32,
    target: &Path,
    staged: &Path,
    staging_parent: &Path,
    relaunch_exe: &Path,
    open_project_path: Option<&str>,
) -> String {
    let proj = open_project_path.unwrap_or("");
    let backup = format!("{}.old.{pid}", target.to_string_lossy());
    let installed_channel = if detect_channel_from_path(relaunch_exe) == ReleaseChannel::Dev
        || detect_channel_from_path(target) == ReleaseChannel::Dev
    {
        ReleaseChannel::Dev
    } else {
        ReleaseChannel::Stable
    };
    let staged_channel = detect_channel_from_path(staged);
    let installed_app_name = installed_channel.app_name();
    let staged_app_name = staged_channel.app_name();
    let staged_exe_name = format!("{staged_app_name}.exe");
    let installed_exe_name = format!("{installed_app_name}.exe");
    let staged_ico_name = format!("{staged_app_name}.ico");
    let installed_ico_name = format!("{installed_app_name}.ico");
    let lnk_names_ps = if installed_app_name == staged_app_name {
        format!(
            "@((Join-Path ([Environment]::GetFolderPath('Desktop')) {l}), (Join-Path ([Environment]::GetFolderPath('Programs')) {l}))",
            l = ps_quote(&format!("{installed_app_name}.lnk")),
        )
    } else {
        format!(
            "@((Join-Path ([Environment]::GetFolderPath('Desktop')) {l1}), (Join-Path ([Environment]::GetFolderPath('Programs')) {l1}), (Join-Path ([Environment]::GetFolderPath('Desktop')) {l2}), (Join-Path ([Environment]::GetFolderPath('Programs')) {l2}))",
            l1 = ps_quote(&format!("{installed_app_name}.lnk")),
            l2 = ps_quote(&format!("{staged_app_name}.lnk")),
        )
    };
    format!(
        "$ErrorActionPreference = 'Stop'\n\
         Set-Location -LiteralPath $env:TEMP\n\
         $pidToWait = {pid}\n\
         $target = {target}\n\
         $staged = {staged}\n\
         $backup = {backup}\n\
         $stagingParent = {staging_parent}\n\
         $exe = {exe}\n\
         $project = {proj}\n\
         for ($i = 0; $i -lt 150; $i++) {{\n\
           if (-not (Get-Process -Id $pidToWait -ErrorAction SilentlyContinue)) {{ break }}\n\
           Start-Sleep -Milliseconds 200\n\
         }}\n\
         Start-Sleep -Milliseconds 300\n\
         $swapped = $false\n\
         $restoreFailed = $false\n\
         for ($attempt = 0; $attempt -lt 15; $attempt++) {{\n\
           if ($restoreFailed) {{ break }}\n\
           try {{\n\
             if (-not (Test-Path -LiteralPath $target)) {{ break }}\n\
             if (Test-Path -LiteralPath $backup) {{ Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction SilentlyContinue }}\n\
             Move-Item -LiteralPath $target -Destination $backup\n\
             try {{\n\
               Move-Item -LiteralPath $staged -Destination $target\n\
               $swapped = $true\n\
               break\n\
             }} catch {{\n\
               if (Test-Path -LiteralPath $backup) {{\n\
                 try {{ Move-Item -LiteralPath $backup -Destination $target }} catch {{ $restoreFailed = $true }}\n\
               }}\n\
               throw\n\
             }}\n\
           }} catch {{\n\
             Start-Sleep -Milliseconds 400\n\
           }}\n\
         }}\n\
         if ($swapped -and (Test-Path -LiteralPath $backup)) {{\n\
           Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction SilentlyContinue\n\
         }}\n\
         if (-not (Test-Path -LiteralPath $exe)) {{\n\
           foreach ($cand in @((Join-Path $target {staged_exe_name}), (Join-Path $target {installed_exe_name}))) {{\n\
             if (Test-Path -LiteralPath $cand) {{ $exe = $cand; break }}\n\
           }}\n\
         }}\n\
         if (-not (Test-Path -LiteralPath $exe)) {{\n\
           $foundExe = Get-ChildItem -LiteralPath $target -Filter '*.exe' -File -ErrorAction SilentlyContinue | Where-Object {{ $_.Name -notlike '*console*' }} | Select-Object -First 1\n\
           if ($foundExe) {{ $exe = $foundExe.FullName }}\n\
         }}\n\
         if ($swapped) {{\n\
           try {{\n\
             $ico = $null\n\
             foreach ($candIco in @((Join-Path $target {staged_ico_name}), (Join-Path $target {installed_ico_name}))) {{\n\
               if (Test-Path -LiteralPath $candIco) {{ $ico = $candIco; break }}\n\
             }}\n\
             $iconLoc = if ($ico) {{ \"$ico,0\" }} else {{ \"$exe,0\" }}\n\
             $targetPrefix = $target.Replace('/', '\\').TrimEnd('\\') + '\\'\n\
             $ws = New-Object -ComObject WScript.Shell\n\
             foreach ($lnk in {lnk_names_ps}) {{\n\
               if (Test-Path -LiteralPath $lnk) {{\n\
                 $s = $ws.CreateShortcut($lnk)\n\
                 $curTarget = ([string]$s.TargetPath).Replace('/', '\\')\n\
                 if ($curTarget.StartsWith($targetPrefix, [System.StringComparison]::OrdinalIgnoreCase)) {{\n\
                   $s.TargetPath = $exe\n\
                   $s.WorkingDirectory = $target\n\
                   $s.IconLocation = $iconLoc\n\
                   $s.Save()\n\
                 }}\n\
               }}\n\
             }}\n\
             Start-Process -FilePath 'ie4uinit.exe' -ArgumentList '-show' -WindowStyle Hidden -ErrorAction SilentlyContinue\n\
           }} catch {{}}\n\
         }}\n\
         if (Test-Path -LiteralPath $stagingParent) {{\n\
           Remove-Item -LiteralPath $stagingParent -Recurse -Force -ErrorAction SilentlyContinue\n\
         }}\n\
         if ($project -and (Test-Path -LiteralPath $project)) {{\n\
           Start-Process -FilePath $exe -ArgumentList @('--project', $project)\n\
         }} else {{\n\
           Start-Process -FilePath $exe\n\
         }}\n\
         Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue\n",
        target = ps_quote(&target.to_string_lossy()),
        staged = ps_quote(&staged.to_string_lossy()),
        backup = ps_quote(&backup),
        staging_parent = ps_quote(&staging_parent.to_string_lossy()),
        exe = ps_quote(&relaunch_exe.to_string_lossy()),
        proj = ps_quote(proj),
        staged_exe_name = ps_quote(&staged_exe_name),
        installed_exe_name = ps_quote(&installed_exe_name),
        staged_ico_name = ps_quote(&staged_ico_name),
        installed_ico_name = ps_quote(&installed_ico_name),
        lnk_names_ps = lnk_names_ps,
    )
}

fn sh_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "'\"'\"'"))
}

fn ps_quote(s: &str) -> String {
    format!("'{}'", s.replace('\'', "''"))
}

#[cfg(target_os = "windows")]
fn configure_no_window(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    cmd.creation_flags(CREATE_NO_WINDOW);
}

#[cfg(not(target_os = "windows"))]
fn configure_no_window(_cmd: &mut Command) {}

#[cfg(target_os = "windows")]
fn configure_detached(cmd: &mut Command) {
    use std::os::windows::process::CommandExt;
    const CREATE_NO_WINDOW: u32 = 0x0800_0000;
    const DETACHED_PROCESS: u32 = 0x0000_0008;
    cmd.creation_flags(CREATE_NO_WINDOW | DETACHED_PROCESS);
}

#[cfg(not(target_os = "windows"))]
fn configure_detached(_cmd: &mut Command) {}

// ============================================================================
// Pure-Rust FIPS 180-4 SHA-256 (zero external crate dependencies)
// ============================================================================

struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bits: u64,
}

impl Sha256 {
    fn new() -> Self {
        Self {
            state: [
                0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
                0x1f83d9ab, 0x5be0cd19,
            ],
            buf: [0u8; 64],
            buf_len: 0,
            total_bits: 0,
        }
    }

    fn update(&mut self, mut data: &[u8]) {
        self.total_bits = self.total_bits.wrapping_add((data.len() as u64).wrapping_mul(8));
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if data.len() < need {
                self.buf[self.buf_len..self.buf_len + data.len()].copy_from_slice(data);
                self.buf_len += data.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&data[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            data = &data[need..];
        }
        while data.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&data[..64]);
            self.compress(&block);
            data = &data[64..];
        }
        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const K: [u32; 64] = [
            0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
            0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
            0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
            0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
            0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
            0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
            0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
            0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
            0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
            0xc67178f2,
        ];
        let mut w = [0u32; 64];
        for i in 0..16 {
            w[i] = u32::from_be_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let temp1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let temp2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(temp1);
            d = c;
            c = b;
            b = a;
            a = temp1.wrapping_add(temp2);
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }

    fn finalize_hex(mut self) -> String {
        let total_bits = self.total_bits;
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;
        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }
        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&total_bits.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = String::with_capacity(64);
        for word in self.state {
            use std::fmt::Write;
            let _ = write!(&mut out, "{word:08x}");
        }
        out
    }
}

pub fn sha256_bytes(data: &[u8]) -> String {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize_hex()
}

pub fn sha256_file(path: &Path) -> Result<String, String> {
    let mut f =
        fs::File::open(path).map_err(|e| format!("Failed opening {} for SHA-256: {e}", path.display()))?;
    let mut h = Sha256::new();
    let mut buf = [0u8; 65536];
    loop {
        let n = f
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {} for SHA-256: {e}", path.display()))?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize_hex())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sha256_nist_vectors() {
        assert_eq!(
            sha256_bytes(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_bytes(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_bytes(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn commits_match_short_and_full_sha() {
        assert!(commits_match("bf4fe7eba1", "bf4fe7eba123bddc6e91dfbd8fe7d85e06350075"));
        assert!(commits_match("BF4FE7EBA123", "bf4fe7eba1"));
        assert!(!commits_match("bf4fe7eba1", "deadbeef01"));
        assert!(!commits_match("unknown", "bf4fe7eba1"));
        assert!(!commits_match("", "bf4fe7eba1"));
    }

    #[test]
    fn parse_manifest_detects_update() {
        let json = br#"{
            "version": "0.1.0-dev",
            "commit": "deadbeef1234",
            "built_at": "2026-12-08T20:00:00Z",
            "artifacts": {
                "QuPath-Rust-Dev-windows-x64.zip": {
                    "sha256": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
                    "size": 2076383
                }
            }
        }"#;
        let res = parse_manifest(
            json,
            "https://qupath-rust-dev.pkheisig.workers.dev/downloads",
            "QuPath-Rust-Dev-windows-x64.zip",
            "bf4fe7eba1",
            true,
        );
        assert!(res.error.is_none());
        assert!(res.update_available);
        assert_eq!(
            res.download_url.as_deref(),
            Some("https://qupath-rust-dev.pkheisig.workers.dev/downloads/QuPath-Rust-Dev-windows-x64.zip")
        );

        let same = parse_manifest(
            json,
            "https://qupath-rust-dev.pkheisig.workers.dev/downloads",
            "QuPath-Rust-Dev-windows-x64.zip",
            "deadbeef12",
            true,
        );
        assert!(!same.update_available);
    }

    #[test]
    fn swap_scripts_quote_and_preserve_project() {
        let mac = build_mac_swap_script(
            42,
            Path::new("/Users/me/Applications/QuPath-Rust-Dev.app"),
            Path::new("/Users/me/Applications/.stage/QuPath-Rust-Dev.app"),
            Path::new("/Users/me/Applications/.stage"),
            Some("/tmp/it's a/project.qpproj"),
        );
        assert!(mac.contains("PID=42"));
        assert!(mac.contains("--args --project \"$PROJECT\""));
        assert!(mac.contains("it'\"'\"'s a/project.qpproj"));

        let win = build_windows_swap_script(
            99,
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev"),
            Path::new(r"C:\Users\me\AppData\Local\.stage\QuPath-Rust-Dev"),
            Path::new(r"C:\Users\me\AppData\Local\.stage"),
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev\QuPath-Rust-Dev.exe"),
            Some(r"\\vumc.nl\afd$\it's\Project.qpproj"),
        );
        assert!(win.contains("$pidToWait = 99"));
        assert!(win.contains("'--project', $project"));
        assert!(win.contains("it''s\\Project.qpproj"));
        assert!(win.contains("if (-not (Test-Path -LiteralPath $target)) { break }"));
        assert!(win.contains("$restoreFailed = $true"));
    }

    #[test]
    fn release_channel_detection_distinguishes_stable_and_dev() {
        assert_eq!(
            detect_channel_from_path(Path::new("/Applications/QuPath-Rust.app/Contents/MacOS/QuPath-Rust")),
            ReleaseChannel::Stable
        );
        assert_eq!(
            detect_channel_from_path(Path::new("/Users/dev/Applications/QuPath-Rust.app/Contents/MacOS/QuPath-Rust")),
            ReleaseChannel::Stable
        );
        assert_eq!(
            detect_channel_from_path(Path::new("/Applications/QuPath-Rust-Dev.app/Contents/MacOS/QuPath-Rust-Dev")),
            ReleaseChannel::Dev
        );
        assert_eq!(
            detect_channel_from_path(Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust\QuPath-Rust.exe")),
            ReleaseChannel::Stable
        );
        assert_eq!(
            detect_channel_from_path(Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev\QuPath-Rust-Dev.exe")),
            ReleaseChannel::Dev
        );
        assert_eq!(
            detect_channel_from_path(Path::new(r"C:\QuPath-Rust-Dev\dist\QuPath-Rust\QuPath-Rust.exe")),
            ReleaseChannel::Stable
        );
        assert_eq!(
            detect_channel_from_path(Path::new("/tmp/QuPath-Rust/nested/QuPath-Rust-Dev.app/Contents/MacOS/QuPath-Rust-Dev")),
            ReleaseChannel::Dev
        );
        assert_eq!(
            ReleaseChannel::Stable.update_base(),
            "https://qupath-rust.pkheisig.workers.dev/downloads"
        );
        assert_eq!(
            ReleaseChannel::Dev.update_base(),
            "https://qupath-rust-dev.pkheisig.workers.dev/downloads"
        );

        let win_stable = build_windows_swap_script(
            101,
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust"),
            Path::new(r"C:\Users\me\AppData\Local\.stage\QuPath-Rust"),
            Path::new(r"C:\Users\me\AppData\Local\.stage"),
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust\QuPath-Rust.exe"),
            None,
        );
        assert!(win_stable.contains("'QuPath-Rust.ico'"));
        assert!(win_stable.contains("'QuPath-Rust.lnk'"));
        assert!(!win_stable.contains("QuPath-Rust-Dev"));

        let win_dev = build_windows_swap_script(
            102,
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev"),
            Path::new(r"C:\Users\me\AppData\Local\.stage\QuPath-Rust-Dev"),
            Path::new(r"C:\Users\me\AppData\Local\.stage"),
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev\QuPath-Rust-Dev.exe"),
            None,
        );
        assert!(win_dev.contains("'QuPath-Rust-Dev.ico'"));
        assert!(win_dev.contains("'QuPath-Rust-Dev.lnk'"));

        // Cross-channel override (Dev install receiving Stable package): must fall back to staged
        // `QuPath-Rust.exe` / `QuPath-Rust.ico` while repointing existing `QuPath-Rust-Dev.lnk`.
        let win_dev_to_stable = build_windows_swap_script(
            103,
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev"),
            Path::new(r"C:\Users\me\AppData\Local\.stage\QuPath-Rust"),
            Path::new(r"C:\Users\me\AppData\Local\.stage"),
            Path::new(r"C:\Users\me\AppData\Local\QuPath-Rust-Dev\QuPath-Rust-Dev.exe"),
            None,
        );
        assert!(win_dev_to_stable.contains("(Join-Path $target 'QuPath-Rust.exe')"));
        assert!(win_dev_to_stable.contains("(Join-Path $target 'QuPath-Rust.ico')"));
        assert!(win_dev_to_stable.contains("'QuPath-Rust-Dev.lnk'"));
        assert!(win_dev_to_stable.contains("'QuPath-Rust.lnk'"));
        assert!(win_dev_to_stable.contains(r#"$targetPrefix = $target.Replace('/', '\').TrimEnd('\') + '\'"#));
        assert!(win_dev_to_stable.contains(r#"$curTarget = ([string]$s.TargetPath).Replace('/', '\')"#));
        assert!(win_dev_to_stable.contains("$curTarget.StartsWith($targetPrefix, [System.StringComparison]::OrdinalIgnoreCase)"));
    }

    #[test]
    fn windows_install_target_rejects_shared_folders() {
        assert!(is_dedicated_windows_install_dir(Path::new(
            r"C:\Users\me\AppData\Local\QuPath-Rust"
        )));
        assert!(is_dedicated_windows_install_dir(Path::new(
            r"C:\Users\me\AppData\Local\QuPath-Rust-Dev"
        )));
        assert!(!is_dedicated_windows_install_dir(Path::new(
            r"C:\Users\me\Downloads"
        )));
        assert!(!is_dedicated_windows_install_dir(Path::new(
            r"C:\Users\me\Desktop"
        )));
    }

    #[test]
    fn post_stage_dirty_recheck_aborts_and_cleans_staging() {
        let base = std::env::temp_dir().join(format!(
            "qupath_updater_dirty_recheck_{}",
            std::process::id()
        ));
        let _ = fs::remove_dir_all(&base);
        let staging_dir = base.join(".qupath-rust-dev-update-test");
        fs::create_dir_all(&staging_dir).unwrap();
        fs::write(staging_dir.join("marker.txt"), b"staged").unwrap();

        let staged = StagedUpdate {
            check: UpdateCheckResult {
                update_available: true,
                installed_commit: "0000000000".into(),
                remote_commit: "1111111111".into(),
                remote_version: "0.1.0-dev".into(),
                built_at: String::new(),
                artifact_name: Some("test.tar.gz".into()),
                download_url: Some("file:///tmp/test.tar.gz".into()),
                sha256: Some("a".repeat(64)),
                size_bytes: 10,
                can_self_update: true,
                error: None,
            },
            target: InstallTarget {
                install_root: base.join("QuPath-Rust-Dev.app"),
                relaunch_exe: base.join("QuPath-Rust-Dev.app"),
                is_mac_app: true,
                writable: true,
            },
            staging_dir: staging_dir.clone(),
            extracted_root: staging_dir.join("extracted"),
        };

        // Simulate slide becoming dirty AFTER pre-check (during staging): commit must NOT run,
        // Dirty must be returned, and staging_dir must be deleted cleanly!
        let dirty_flag = std::sync::atomic::AtomicBool::new(false);
        let committed = std::sync::atomic::AtomicBool::new(false);
        let staging_dir_clone = staging_dir.clone();
        let res = apply_update_with_stage_fn(
            || {
                // Slide gets edited while update is downloading/extracting
                dirty_flag.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(staged)
            },
            |s| {
                committed.store(true, std::sync::atomic::Ordering::SeqCst);
                Ok(s.check)
            },
            || dirty_flag.load(std::sync::atomic::Ordering::SeqCst),
        );
        assert!(matches!(res, Err(UpdateApplyError::Dirty)));
        assert!(!committed.load(std::sync::atomic::Ordering::SeqCst));
        assert!(!staging_dir_clone.exists(), "staging_dir must be deleted on post-stage dirty abort");
        let _ = fs::remove_dir_all(&base);
    }
}
