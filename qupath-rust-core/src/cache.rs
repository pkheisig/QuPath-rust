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
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tiff::ChannelStatsJson;
use crate::{cstr_to_str, string_to_c};

const QPOV_MAGIC: &[u8; 8] = b"QPOV0001";
const DEFAULT_DISK_CAP_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
const DEFAULT_RAM_CAP_FALLBACK_BYTES: usize = 1024 * 1024 * 1024; // 1 GiB fallback if RAM detection fails

static CACHE_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);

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
            let _ = fs::create_dir_all(dir.join("overview"));
            let _ = fs::create_dir_all(dir.join("qpdata"));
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

fn ram_cap_bytes() -> usize {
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
    let data = fs::read(path).ok()?;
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

/// Asynchronously compress and atomically persist an `OverviewData` to local NVMe.
pub fn save_overview_disk_async(path: PathBuf, ov: Arc<OverviewData>) {
    if path.exists() {
        return;
    }
    std::thread::spawn(move || {
        let _ = save_overview_disk_sync(&path, &ov);
        let n = WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
        if n % 16 == 15 {
            maybe_prune_disk_cache();
        }
    });
}

fn save_overview_disk_sync(path: &Path, ov: &OverviewData) -> std::io::Result<()> {
    let nc = ov.size_c as usize;
    let plane_bytes = (ov.width as usize) * (ov.height as usize) * (ov.bytes_per_sample as usize);
    if ov.planes.len() < plane_bytes * nc {
        return Ok(());
    }
    // Compress all channels in parallel with fast Zstd level 1
    let compressed: Result<Vec<Vec<u8>>, std::io::Error> = (0..nc)
        .into_par_iter()
        .map(|c| {
            let src = &ov.planes[c * plane_bytes..(c + 1) * plane_bytes];
            zstd::bulk::compress(src, 1).map_err(std::io::Error::other)
        })
        .collect();
    let compressed = compressed?;

    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    let pid = std::process::id();
    let uniq = WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("qpov.{pid}.{uniq}.tmp"));
    {
        let mut f = fs::File::create(&tmp)?;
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
    let _ = fs::rename(&tmp, path).or_else(|_| {
        let _ = fs::remove_file(&tmp);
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
        let dir = root.join(sub);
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
        if fs::remove_file(&p).is_ok() {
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
    let mut guard = overview_ram().lock();
    let key = (handle_id, z, t);
    let new_sz = ov.byte_size();
    if let Some((_, old)) = guard.map.remove(&key) {
        guard.total_bytes = guard.total_bytes.saturating_sub(old.byte_size());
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

pub fn evict_handle_ram(handle_id: u64) {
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
        }
    }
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
