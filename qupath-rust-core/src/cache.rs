// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Local NVMe disk cache + off-heap resident overview RAM cache.
//!
//! Never writes anything to the user's image/project directory (e.g. read-only network SMB shares).
//! All cache files live under:
//! - Windows: `%LOCALAPPDATA%\QuPath-Rust\cache`
//! - macOS:   `~/Library/Caches/QuPath-Rust`
//! - Linux:   `~/.cache/qupath-rust`
//!
//! Every cache entry is keyed by a 128-bit hash of `(path, file_size, mtime_sec, mtime_nanos, ...)`
//! so modified source files automatically invalidate cached entries.

use parking_lot::Mutex;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tiff::ChannelStatsJson;
use crate::{cstr_to_str, string_to_c};

const QPOV_MAGIC: &[u8; 8] = b"QPOV0001";
const DEFAULT_DISK_CAP_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB
const DEFAULT_RAM_CAP_FALLBACK_BYTES: usize = 1024 * 1024 * 1024; // 1 GiB fallback if RAM detection fails
const BG_DISK_QUEUE_CAP: usize = 16;

static CACHE_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);
static IO_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();

struct DiskWriterState {
    tx: mpsc::SyncSender<(PathBuf, Arc<OverviewData>)>,
    pending: Arc<Mutex<HashSet<PathBuf>>>,
}

static BG_DISK_WRITER: OnceLock<DiskWriterState> = OnceLock::new();

/// Dedicated bounded Rayon thread pool (6–8 threads) for SMB/TIFF I/O so slow network reads
/// never starve the global compute pool (`compositor`, `qpdata`, stats) or work-steal onto JavaFX.
pub(crate) fn io_pool() -> &'static rayon::ThreadPool {
    IO_POOL.get_or_init(|| {
        let threads = std::thread::available_parallelism()
            .map(|n| n.get().clamp(6, 8))
            .unwrap_or(6);
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .thread_name(|i| format!("qupath-io-{i}"))
            .build()
            .expect("failed to create QuPath IO thread pool")
    })
}

#[cfg(any(target_os = "windows", test))]
fn normalize_windows_path_str(s: &str) -> Option<String> {
    if s.len() < 240 || s.starts_with(r"\\?\") || s.starts_with(r"\\.\") {
        return None;
    }
    let normalized = if s.contains('/') {
        s.replace('/', "\\")
    } else {
        s.to_string()
    };
    if normalized.starts_with(r"\\?\") || normalized.starts_with(r"\\.\") {
        return Some(normalized);
    }
    if let Some(unc_rest) = normalized.strip_prefix(r"\\") {
        Some(format!(r"\\?\UNC\{unc_rest}"))
    } else {
        let b = normalized.as_bytes();
        if b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && b[2] == b'\\' {
            Some(format!(r"\\?\{normalized}"))
        } else {
            None
        }
    }
}

/// Normalize long paths on Windows (`>= 240` chars) to extended-length `\\?\` / `\\?\UNC\` syntax
/// to bypass legacy 260-char `MAX_PATH` limits on deep SMB shares and project trees.
#[cfg(target_os = "windows")]
pub(crate) fn normalize_os_path(p: &Path) -> PathBuf {
    if let Some(s) = p.to_str() {
        if let Some(ext) = normalize_windows_path_str(s) {
            return PathBuf::from(ext);
        }
    }
    p.to_path_buf()
}

#[cfg(not(target_os = "windows"))]
pub(crate) fn normalize_os_path(p: &Path) -> PathBuf {
    p.to_path_buf()
}

/// Decoded lowest-resolution overview planes + precomputed channel stats kept resident in Rust off-heap RAM.
pub struct OverviewData {
    pub level: usize,
    pub width: u32,
    pub height: u32,
    pub size_c: u32,
    pub pixel_type_code: u32,
    pub bytes_per_sample: u32,
    pub is_rgb: bool,
    /// Contiguous planar native-endian bytes: channel `c` is `[c * plane_bytes .. (c+1) * plane_bytes]`.
    pub planes: Vec<u8>,
    /// Precomputed 1024-bin channel histograms + min/max for default saturation (0.01).
    pub stats: Vec<ChannelStatsJson>,
    pub stats_json: String,
}

impl OverviewData {
    pub fn byte_size(&self) -> usize {
        self.planes.len() + self.stats_json.len() + 1024
    }
}

pub fn cache_root() -> Option<&'static Path> {
    CACHE_DIR
        .get_or_init(|| {
            if let Ok(flag) = std::env::var("QUPATH_RUST_LOCAL_CACHE") {
                let f = flag.trim().to_ascii_lowercase();
                if f == "0" || f == "false" || f == "off" {
                    return None;
                }
            }
            let dir = if let Ok(custom) = std::env::var("QUPATH_RUST_CACHE_DIR") {
                let c = custom.trim();
                if !c.is_empty() {
                    PathBuf::from(c)
                } else {
                    default_cache_dir()?
                }
            } else {
                default_cache_dir()?
            };
            let _ = fs::create_dir_all(normalize_os_path(&dir.join("overview")));
            let _ = fs::create_dir_all(normalize_os_path(&dir.join("qpdata")));
            Some(dir)
        })
        .as_deref()
}

fn default_cache_dir() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        if let Ok(local) = std::env::var("LOCALAPPDATA") {
            if !local.is_empty() {
                return Some(PathBuf::from(local).join("QuPath-Rust").join("cache"));
            }
        }
        return Some(std::env::temp_dir().join("QuPath-Rust-cache"));
    }
    #[cfg(target_os = "macos")]
    {
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return Some(PathBuf::from(home).join("Library").join("Caches").join("QuPath-Rust"));
            }
        }
        return Some(std::env::temp_dir().join("QuPath-Rust-cache"));
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Ok(xdg) = std::env::var("XDG_CACHE_HOME") {
            if !xdg.is_empty() {
                return Some(PathBuf::from(xdg).join("qupath-rust"));
            }
        }
        if let Ok(home) = std::env::var("HOME") {
            if !home.is_empty() {
                return Some(PathBuf::from(home).join(".cache").join("qupath-rust"));
            }
        }
        Some(std::env::temp_dir().join("qupath-rust-cache"))
    }
}

fn disk_cap_bytes() -> u64 {
    std::env::var("QUPATH_RUST_CACHE_MAX_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&gb| gb > 0)
        .map(|gb| gb * 1024 * 1024 * 1024)
        .unwrap_or(DEFAULT_DISK_CAP_BYTES)
}

#[cfg(target_os = "windows")]
fn detect_system_ram_bytes() -> Option<u64> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    unsafe extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }
    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    if ok != 0 && st.ull_total_phys > 0 {
        Some(st.ull_total_phys)
    } else {
        None
    }
}

#[cfg(target_os = "macos")]
fn detect_system_ram_bytes() -> Option<u64> {
    unsafe extern "C" {
        fn sysctlbyname(
            name: *const std::os::raw::c_char,
            oldp: *mut std::ffi::c_void,
            oldlenp: *mut usize,
            newp: *mut std::ffi::c_void,
            newlen: usize,
        ) -> i32;
    }
    let mut mem: u64 = 0;
    let mut len: usize = std::mem::size_of::<u64>();
    let rc = unsafe {
        sysctlbyname(
            b"hw.memsize\0".as_ptr() as *const std::os::raw::c_char,
            (&mut mem as *mut u64).cast(),
            &mut len,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc == 0 && mem > 0 {
        Some(mem)
    } else {
        None
    }
}

#[cfg(target_os = "linux")]
fn detect_system_ram_bytes() -> Option<u64> {
    let text = fs::read_to_string("/proc/meminfo").ok()?;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb.saturating_mul(1024));
        }
    }
    None
}

#[cfg(not(any(target_os = "windows", target_os = "macos", target_os = "linux")))]
fn detect_system_ram_bytes() -> Option<u64> {
    None
}

fn default_ram_cap_for_system() -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    match detect_system_ram_bytes() {
        Some(total) if total <= 10 * GIB => 384 * MIB,         // 8 GB PCs: stay lean, avoid paging
        Some(total) if total <= 18 * GIB => 1024 * MIB,        // 16 GB PCs: 1 GiB off-heap
        Some(total) if total <= 36 * GIB => 2048 * MIB,        // 32 GB PCs: 2 GiB off-heap
        Some(_) => 4096 * MIB,                                 // 48–64+ GB workstations: 4 GiB off-heap
        None => DEFAULT_RAM_CAP_FALLBACK_BYTES,
    }
}

pub(crate) fn ram_cap_bytes() -> usize {
    std::env::var("QUPATH_RUST_OVERVIEW_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&mb| mb >= 128)
        .map(|mb| mb * 1024 * 1024)
        .unwrap_or_else(default_ram_cap_for_system)
}

/// Deterministic 128-bit dual-seed FNV-1a hash formatted as 32 lowercase hex chars.
pub fn hash128_hex(parts: &[&[u8]]) -> String {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4 ^ 0x9e3779b97f4a7c15;
    for p in parts {
        for &b in *p {
            h1 ^= b as u64;
            h1 = h1.wrapping_mul(0x100000001b3);
            h2 ^= (b as u64).wrapping_add(0x55);
            h2 = h2.wrapping_mul(0x100000001b3).rotate_left(7);
        }
        h1 ^= 0xFF;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= 0xAA;
        h2 = h2.wrapping_mul(0x100000001b3);
    }
    format!("{h1:016x}{h2:016x}")
}

pub fn file_mtime_nanos(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos())
        .unwrap_or(0)
}

pub fn overview_cache_path(
    file_path: &str,
    file_len: u64,
    mtime_nanos: u128,
    series: usize,
    z: u32,
    t: u32,
) -> Option<PathBuf> {
    let root = cache_root()?;
    let key = hash128_hex(&[
        file_path.as_bytes(),
        &file_len.to_le_bytes(),
        &mtime_nanos.to_le_bytes(),
        &(series as u64).to_le_bytes(),
        &z.to_le_bytes(),
        &t.to_le_bytes(),
    ]);
    Some(root.join("overview").join(format!("ov_{key}.qpov")))
}

/// Read a cached overview + channel stats from local NVMe (`ov_<hash>.qpov`).
/// Decompresses all channels in parallel with Rayon.
pub fn load_overview_disk(path: &Path) -> Option<OverviewData> {
    let os_path = normalize_os_path(path);
    let data = fs::read(&os_path).ok()?;
    if data.len() < 40 || &data[0..8] != QPOV_MAGIC {
        return None;
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };
    let level = u32_at(8) as usize;
    let width = u32_at(12);
    let height = u32_at(16);
    let size_c = u32_at(20);
    let pixel_type_code = u32_at(24);
    let bytes_per_sample = u32_at(28);
    let flags = u32_at(32);
    let is_rgb = (flags & 1) != 0;
    let stats_len = u32_at(36) as usize;

    let mut pos = 40usize;
    if pos + stats_len > data.len() {
        return None;
    }
    let stats_json = std::str::from_utf8(&data[pos..pos + stats_len]).ok()?.to_string();
    pos += stats_len;
    let stats: Vec<ChannelStatsJson> = serde_json::from_str(&stats_json).ok()?;

    let nc = size_c as usize;
    let plane_bytes = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(bytes_per_sample as usize)?;

    // Locate compressed slices for each channel
    let mut comp_slices: Vec<&[u8]> = Vec::with_capacity(nc);
    for _ in 0..nc {
        if pos + 4 > data.len() {
            return None;
        }
        let clen = u32_at(pos) as usize;
        pos += 4;
        if pos + clen > data.len() {
            return None;
        }
        comp_slices.push(&data[pos..pos + clen]);
        pos += clen;
    }

    let mut planes = vec![0u8; plane_bytes * nc];
    let ok: Result<(), ()> = planes
        .par_chunks_exact_mut(plane_bytes)
        .enumerate()
        .try_for_each(|(c, dst)| {
            let dec = zstd::bulk::decompress(comp_slices[c], plane_bytes + 64).map_err(|_| ())?;
            if dec.len() != plane_bytes {
                return Err(());
            }
            dst.copy_from_slice(&dec);
            Ok(())
        });
    if ok.is_err() {
        return None;
    }

    Some(OverviewData {
        level,
        width,
        height,
        size_c,
        pixel_type_code,
        bytes_per_sample,
        is_rgb,
        planes,
        stats,
        stats_json,
    })
}

fn bg_disk_writer() -> &'static DiskWriterState {
    BG_DISK_WRITER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<(PathBuf, Arc<OverviewData>)>(BG_DISK_QUEUE_CAP);
        let pending = Arc::new(Mutex::new(HashSet::<PathBuf>::new()));
        let pending_worker = Arc::clone(&pending);
        let _ = std::thread::Builder::new()
            .name("qupath-cache-writer".into())
            .spawn(move || {
                while let Ok((path, ov)) = rx.recv() {
                    let os_path = normalize_os_path(&path);
                    if !os_path.exists() {
                        let _ = save_overview_disk_sync(&path, &ov);
                        let n = WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
                        if n % 16 == 15 {
                            maybe_prune_disk_cache();
                        }
                    }
                    pending_worker.lock().remove(&path);
                }
            });
        DiskWriterState { tx, pending }
    })
}

/// Asynchronously compress and atomically persist an `OverviewData` to local NVMe via a single
/// dedicated bounded background writer thread (coalescing duplicates and dropping if full).
pub fn save_overview_disk_async(path: PathBuf, ov: Arc<OverviewData>) {
    if normalize_os_path(&path).exists() {
        return;
    }
    let state = bg_disk_writer();
    {
        let mut pend = state.pending.lock();
        if !pend.insert(path.clone()) {
            return;
        }
    }
    if state.tx.try_send((path.clone(), ov)).is_err() {
        state.pending.lock().remove(&path);
    }
}

fn save_overview_disk_sync(path: &Path, ov: &OverviewData) -> std::io::Result<()> {
    let nc = ov.size_c as usize;
    let plane_bytes = (ov.width as usize) * (ov.height as usize) * (ov.bytes_per_sample as usize);
    if ov.planes.len() < plane_bytes * nc {
        return Ok(());
    }
    // Compress channels sequentially on the dedicated background writer thread (never contend on Rayon global pool!)
    let mut compressed: Vec<Vec<u8>> = Vec::with_capacity(nc);
    for c in 0..nc {
        let src = &ov.planes[c * plane_bytes..(c + 1) * plane_bytes];
        compressed.push(zstd::bulk::compress(src, 1).map_err(std::io::Error::other)?);
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(normalize_os_path(parent))?;
    }
    let pid = std::process::id();
    let uniq = WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("qpov.{pid}.{uniq}.tmp"));
    let tmp_os = normalize_os_path(&tmp);
    let dst_os = normalize_os_path(path);
    {
        let mut f = fs::File::create(&tmp_os)?;
        f.write_all(QPOV_MAGIC)?;
        f.write_all(&(ov.level as u32).to_le_bytes())?;
        f.write_all(&ov.width.to_le_bytes())?;
        f.write_all(&ov.height.to_le_bytes())?;
        f.write_all(&ov.size_c.to_le_bytes())?;
        f.write_all(&ov.pixel_type_code.to_le_bytes())?;
        f.write_all(&ov.bytes_per_sample.to_le_bytes())?;
        let flags: u32 = if ov.is_rgb { 1 } else { 0 };
        f.write_all(&flags.to_le_bytes())?;
        let sj = ov.stats_json.as_bytes();
        f.write_all(&(sj.len() as u32).to_le_bytes())?;
        f.write_all(sj)?;
        for chunk in &compressed {
            f.write_all(&(chunk.len() as u32).to_le_bytes())?;
            f.write_all(chunk)?;
        }
        f.flush()?;
    }
    let _ = fs::rename(&tmp_os, &dst_os).or_else(|_| {
        let _ = fs::remove_file(&tmp_os);
        Ok::<(), std::io::Error>(())
    });
    Ok(())
}

fn maybe_prune_disk_cache() {
    let Some(root) = cache_root() else { return };
    let cap = disk_cap_bytes();
    let target = (cap as f64 * 0.80) as u64;
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total: u64 = 0;

    for sub in ["overview", "qpdata"] {
        let dir = normalize_os_path(&root.join(sub));
        let Ok(rd) = fs::read_dir(&dir) else { continue };
        for ent in rd.flatten() {
            let p = ent.path();
            let Ok(m) = ent.metadata() else { continue };
            if !m.is_file() {
                continue;
            }
            let sz = m.len();
            let mt = m.modified().unwrap_or(UNIX_EPOCH);
            total = total.saturating_add(sz);
            entries.push((p, sz, mt));
        }
    }
    if total <= cap {
        return;
    }
    entries.sort_by_key(|e| e.2); // oldest first
    for (p, sz, _) in entries {
        if total <= target {
            break;
        }
        if fs::remove_file(normalize_os_path(&p)).is_ok() {
            total = total.saturating_sub(sz);
        }
    }
}

// ============================================================================
// Off-Heap Resident Overview RAM Cache (Zero Java Heap / Zero GC)
// ============================================================================

struct OverviewRamCache {
    map: HashMap<(u64, u32, u32), (u64, Arc<OverviewData>)>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

static OVERVIEW_RAM: OnceLock<Mutex<OverviewRamCache>> = OnceLock::new();

fn overview_ram() -> &'static Mutex<OverviewRamCache> {
    OVERVIEW_RAM.get_or_init(|| {
        Mutex::new(OverviewRamCache {
            map: HashMap::new(),
            total_bytes: 0,
            max_bytes: ram_cap_bytes(),
            tick: 0,
        })
    })
}

pub fn get_overview_ram(handle_id: u64, z: u32, t: u32) -> Option<Arc<OverviewData>> {
    let mut guard = overview_ram().lock();
    guard.tick += 1;
    let tk = guard.tick;
    if let Some((last_tick, arc)) = guard.map.get_mut(&(handle_id, z, t)) {
        *last_tick = tk;
        return Some(Arc::clone(arc));
    }
    None
}

pub fn put_overview_ram(handle_id: u64, z: u32, t: u32, ov: Arc<OverviewData>) {
    let mut evicted: Vec<Arc<OverviewData>> = Vec::new();
    {
        let mut guard = overview_ram().lock();
        let key = (handle_id, z, t);
        let new_sz = ov.byte_size();
        if let Some((_, old)) = guard.map.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(old.byte_size());
            evicted.push(old);
        }
        // Evict LRU entries while over budget
        while guard.total_bytes + new_sz > guard.max_bytes && !guard.map.is_empty() {
            let eldest = guard
                .map
                .iter()
                .min_by_key(|(_, (tk, _))| *tk)
                .map(|(k, _)| *k);
            if let Some(ek) = eldest {
                if let Some((_, old)) = guard.map.remove(&ek) {
                    guard.total_bytes = guard.total_bytes.saturating_sub(old.byte_size());
                    evicted.push(old);
                }
            } else {
                break;
            }
        }
        guard.tick += 1;
        let tk = guard.tick;
        guard.total_bytes += new_sz;
        guard.map.insert(key, (tk, ov));
    }
    // Drop evicted OverviewData outside the lock so freeing 40–500 MB buffers never blocks callers.
    drop(evicted);
}

pub fn evict_handle_ram(handle_id: u64) {
    let mut evicted: Vec<Arc<OverviewData>> = Vec::new();
    {
        let mut guard = overview_ram().lock();
        let keys: Vec<(u64, u32, u32)> = guard
            .map
            .keys()
            .copied()
            .filter(|(h, _, _)| *h == handle_id)
            .collect();
        for k in keys {
            if let Some((_, old)) = guard.map.remove(&k) {
                guard.total_bytes = guard.total_bytes.saturating_sub(old.byte_size());
                evicted.push(old);
            }
        }
    }
    drop(evicted);
}

/// Return the local NVMe cache path for a `.qpdata` file's `.qprust` sidecar (keyed by path + size + mtime).
/// Returns null if local cache is disabled. Caller frees string with `qupath_free_string`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_cache_qprust_path(
    qpdata_path: *const c_char,
    file_size: u64,
    mtime_ms: i64,
) -> *mut c_char {
    let Some(path_str) = (unsafe { cstr_to_str(qpdata_path) }) else {
        return std::ptr::null_mut();
    };
    let Some(root) = cache_root() else {
        return std::ptr::null_mut();
    };
    let key = hash128_hex(&[
        path_str.as_bytes(),
        &file_size.to_le_bytes(),
        &mtime_ms.to_le_bytes(),
    ]);
    let dest = root.join("qpdata").join(format!("qp_{key}.qprust"));
    string_to_c(dest.to_string_lossy().into_owned())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_max_path_normalization() {
        let short = r"C:\short\slide.ome.tif";
        assert_eq!(normalize_windows_path_str(short), None);

        let long_drive = format!(r"C:\{}\slide.ome.tif", "a".repeat(250));
        assert_eq!(
            normalize_windows_path_str(&long_drive),
            Some(format!(r"\\?\{long_drive}"))
        );

        let long_drive_fwd = format!("C:/{}/slide.ome.tif", "b".repeat(250));
        assert_eq!(
            normalize_windows_path_str(&long_drive_fwd),
            Some(format!(r"\\?\C:\{}\slide.ome.tif", "b".repeat(250)))
        );

        let long_unc = format!(r"\\server\share\{}\slide.ome.tif", "c".repeat(250));
        assert_eq!(
            normalize_windows_path_str(&long_unc),
            Some(format!(r"\\?\UNC\server\share\{}\slide.ome.tif", "c".repeat(250)))
        );

        let long_unc_fwd = format!("//server/share/{}/slide.ome.tif", "d".repeat(250));
        assert_eq!(
            normalize_windows_path_str(&long_unc_fwd),
            Some(format!(r"\\?\UNC\server\share\{}\slide.ome.tif", "d".repeat(250)))
        );

        let already_ext = format!(r"\\?\C:\{}\slide.ome.tif", "e".repeat(250));
        assert_eq!(normalize_windows_path_str(&already_ext), None);

        let device_ns = format!(r"\\.\pipe\{}", "f".repeat(250));
        assert_eq!(normalize_windows_path_str(&device_ns), None);
    }

    #[test]
    fn io_pool_is_bounded_and_isolated() {
        let n = io_pool().current_num_threads();
        assert!((6..=8).contains(&n), "expected 6..=8 IO threads, got {n}");
        let name = io_pool().install(|| std::thread::current().name().unwrap_or("").to_string());
        assert!(name.starts_with("qupath-io-"), "unexpected IO thread name: {name}");
        assert_eq!(DEFAULT_DISK_CAP_BYTES, 16 * 1024 * 1024 * 1024);
    }
}
