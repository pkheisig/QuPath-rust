//! Embeds `../qupath-frontend/dist` (when present) into a compressed binary bundle for `src/bundle.rs`,
//! and records the git commit hash. If `../qupath-frontend/dist/index.html` does not exist yet, writes an
//! empty bundle so `cargo build` and `cargo test` always succeed standalone.
use std::env;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

const MAGIC: &[u8; 8] = b"QPBUND01";

fn should_compress(rel: &str) -> bool {
    let lower = rel.to_ascii_lowercase();
    ![".wasm", ".png", ".jpg", ".jpeg", ".webp", ".woff2", ".gz", ".br", ".zip", ".ico"]
        .iter()
        .any(|ext| lower.ends_with(ext))
}

fn is_precompressed_copy(path: &Path) -> bool {
    let name = path.to_string_lossy();
    for ext in [".gz", ".br"] {
        if let Some(stem) = name.strip_suffix(ext) {
            if Path::new(stem).is_file() {
                return true;
            }
        }
    }
    false
}

fn collect_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) {
    let Ok(rd) = fs::read_dir(dir) else { return };
    let mut entries: Vec<_> = rd.flatten().collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with('.') {
            continue;
        }
        let path = entry.path();
        let Ok(ft) = entry.file_type() else { continue };
        if ft.is_dir() {
            collect_files(root, &path, out);
        } else if ft.is_file() && !is_precompressed_copy(&path) {
            if let Ok(rel) = path.strip_prefix(root) {
                out.push((rel.to_string_lossy().replace('\\', "/"), path));
            }
        }
    }
}

fn write_empty(path: &Path) {
    let mut f = BufWriter::new(File::create(path).expect("create empty bundle"));
    f.write_all(MAGIC).unwrap();
    f.write_all(&0u32.to_le_bytes()).unwrap();
    f.flush().unwrap();
}

fn git_output(manifest_dir: &Path, args: &[&str]) -> Option<String> {
    Command::new("git")
        .args(args)
        .current_dir(manifest_dir)
        .output()
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty())
}

fn emit_git_rerun_path(manifest_dir: &Path, git_rel: &str) {
    if let Some(p) = git_output(manifest_dir, &["rev-parse", "--git-path", git_rel]) {
        let path = PathBuf::from(&p);
        let resolved = if path.is_absolute() {
            path
        } else {
            manifest_dir.join(path)
        };
        if resolved.exists() {
            println!("cargo:rerun-if-changed={}", resolved.display());
        }
    }
}

fn record_git_commit(manifest_dir: &Path) {
    emit_git_rerun_path(manifest_dir, "HEAD");
    if let Some(symref) = git_output(manifest_dir, &["symbolic-ref", "-q", "HEAD"]) {
        emit_git_rerun_path(manifest_dir, &symref);
    }
    emit_git_rerun_path(manifest_dir, "packed-refs");
    let commit = git_output(manifest_dir, &["rev-parse", "--short=10", "HEAD"])
        .unwrap_or_else(|| "unknown".to_string());
    println!("cargo:rustc-env=QUPATH_DESKTOP_COMMIT={commit}");
}

fn main() {
    println!("cargo:rerun-if-env-changed=QUPATH_FRONTEND_DIST");
    println!("cargo:rerun-if-env-changed=QUPATH_DESKTOP_EMPTY_DIST");
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let bundle_path = out_dir.join("frontend_bundle.bin");
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));

    record_git_commit(&manifest_dir);

    if env::var("QUPATH_DESKTOP_EMPTY_DIST").as_deref() == Ok("1") {
        write_empty(&bundle_path);
        return;
    }

    let dist_dir = env::var_os("QUPATH_FRONTEND_DIST")
        .map(PathBuf::from)
        .unwrap_or_else(|| manifest_dir.join("../qupath-frontend/dist"));

    println!("cargo:rerun-if-changed={}", dist_dir.display());
    if !dist_dir.join("index.html").is_file() {
        write_empty(&bundle_path);
        return;
    }
    println!("cargo:rerun-if-changed={}", dist_dir.join("index.html").display());

    let mut files = Vec::new();
    collect_files(&dist_dir, &dist_dir, &mut files);
    let mut f = BufWriter::new(File::create(&bundle_path).expect("create frontend bundle"));
    f.write_all(MAGIC).unwrap();
    f.write_all(&(files.len() as u32).to_le_bytes()).unwrap();
    for (rel, path) in &files {
        let raw = fs::read(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let compressed = if should_compress(rel) && raw.len() >= 256 {
            let z = miniz_oxide::deflate::compress_to_vec_zlib(&raw, 6);
            (z.len() + 16 < raw.len()).then_some(z)
        } else {
            None
        };
        let (flag, stored): (u8, &[u8]) = match &compressed {
            Some(z) => (1, z),
            None => (0, &raw),
        };
        let path_bytes = rel.as_bytes();
        f.write_all(&(path_bytes.len() as u32).to_le_bytes()).unwrap();
        f.write_all(path_bytes).unwrap();
        f.write_all(&[flag]).unwrap();
        f.write_all(&(raw.len() as u64).to_le_bytes()).unwrap();
        f.write_all(&(stored.len() as u64).to_le_bytes()).unwrap();
        f.write_all(stored).unwrap();
    }
    f.flush().unwrap();
}
