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
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

use crate::tiff::ChannelStatsJson;
use crate::{cstr_to_str, string_to_c};

const QPOV_MAGIC: &[u8; 8] = b"QPOV0001";
const QPTL_MAGIC: &[u8; 8] = b"QPTL0001";
const DEFAULT_DISK_CAP_BYTES: u64 = 16 * 1024 * 1024 * 1024; // 16 GiB
const DEFAULT_TILE_DISK_CAP_BYTES: u64 = 8 * 1024 * 1024 * 1024; // 8 GiB
const BG_DISK_QUEUE_CAP: usize = 2;
const BG_TILE_DISK_QUEUE_CAP: usize = 128;

static CACHE_DIR: OnceLock<Option<PathBuf>> = OnceLock::new();
static WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);
static TILE_WRITE_COUNTER: AtomicU64 = AtomicU64::new(0);
static IO_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
static BG_IO_POOL: OnceLock<rayon::ThreadPool> = OnceLock::new();
static FG_BUSY: AtomicI32 = AtomicI32::new(0);

/// Returns `true` while Java indicates foreground pan/zoom/rendering is active.
#[inline]
pub fn is_foreground_busy() -> bool {
    FG_BUSY.load(Ordering::Relaxed) != 0
}

/// Rust helper to signal whether foreground interactive pan/zoom/tile fetches are active.
#[inline]
pub fn set_foreground_busy(busy: bool) {
    FG_BUSY.store(if busy { 1 } else { 0 }, Ordering::Relaxed);
}

/// Signal from Java whether foreground interactive pan/zoom/rendering is currently active.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_set_foreground_busy(busy: i32) {
    FG_BUSY.store(busy, Ordering::Relaxed);
}

struct DiskWriterState {
    tx: mpsc::SyncSender<(PathBuf, Arc<OverviewData>)>,
    pending: Arc<Mutex<HashSet<PathBuf>>>,
}

static BG_DISK_WRITER: OnceLock<DiskWriterState> = OnceLock::new();

/// Dedicated bounded Rayon thread pool (6–8 threads) for foreground SMB/TIFF I/O so slow network
/// reads never starve the global compute pool (`compositor`, `qpdata`, stats) or work-steal onto JavaFX.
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

/// Dedicated 2-thread background I/O pool for overview preloading so background SMB reads
/// never head-of-line block foreground pan/zoom tile reads on `io_pool()`.
pub(crate) fn bg_io_pool() -> &'static rayon::ThreadPool {
    BG_IO_POOL.get_or_init(|| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .thread_name(|i| format!("qupath-bg-io-{i}"))
            .build()
            .expect("failed to create QuPath background IO thread pool")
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
pub fn normalize_os_path(p: &Path) -> PathBuf {
    if let Some(s) = p.to_str() {
        if let Some(ext) = normalize_windows_path_str(s) {
            return PathBuf::from(ext);
        }
    }
    p.to_path_buf()
}

#[cfg(not(target_os = "windows"))]
pub fn normalize_os_path(p: &Path) -> PathBuf {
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
            let _ = fs::create_dir_all(normalize_os_path(&dir.join("preview")));
            let _ = fs::create_dir_all(normalize_os_path(&dir.join("meta")));
            let _ = fs::create_dir_all(normalize_os_path(&dir.join("qpdata")));
            let _ = fs::create_dir_all(normalize_os_path(&dir.join("tiles")));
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
pub fn detect_system_ram_bytes() -> Option<u64> {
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
pub fn detect_system_ram_bytes() -> Option<u64> {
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
pub fn detect_system_ram_bytes() -> Option<u64> {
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
pub fn detect_system_ram_bytes() -> Option<u64> {
    None
}

pub(crate) fn overview_ram_cap_for_total_bytes(total: Option<u64>) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    match total {
        Some(t) if t > 36 * GIB => 512 * MIB,
        Some(t) if t >= 16 * GIB => 256 * MIB,
        Some(t) if t >= 8 * GIB => 160 * MIB,
        Some(_) => 128 * MIB,
        None => 256 * MIB,
    }
}

fn default_ram_cap_for_system() -> usize {
    overview_ram_cap_for_total_bytes(detect_system_ram_bytes())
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

/// Compact F16/<=1600px fast-stepping preview cache path on local NVMe (`pv_<hash>.qpprev`).
pub fn preview_cache_path(
    file_path: &str,
    file_len: u64,
    mtime_nanos: u128,
    series: usize,
    z: u32,
    t: u32,
) -> Option<PathBuf> {
    let root = cache_root()?;
    let key = hash128_hex(&[
        b"prev1600-f16-v2|",
        file_path.as_bytes(),
        &file_len.to_le_bytes(),
        &mtime_nanos.to_le_bytes(),
        &(series as u64).to_le_bytes(),
        &z.to_le_bytes(),
        &t.to_le_bytes(),
    ]);
    Some(root.join("preview").join(format!("pv_{key}.qpprev")))
}

/// Compact slide metadata + default display stats cache path on local NVMe (`meta_<hash>.json`).
pub fn meta_cache_path(
    file_path: &str,
    file_len: u64,
    mtime_nanos: u128,
    series: usize,
) -> Option<PathBuf> {
    let root = cache_root()?;
    let key = hash128_hex(&[
        b"meta-v1|",
        file_path.as_bytes(),
        &file_len.to_le_bytes(),
        &mtime_nanos.to_le_bytes(),
        &(series as u64).to_le_bytes(),
    ]);
    Some(root.join("meta").join(format!("meta_{key}.json")))
}

/// Build a compact preview `OverviewData` (`max(w, h) <= max_dim` and `FLOAT32`/`FLOAT64` packed to
/// `FLOAT16`) while preserving exact channel stats/histograms from the full overview.
pub fn build_compact_preview(ov: &OverviewData, max_dim: u32) -> OverviewData {
    use crate::tiff::{
        f16_bits_to_f32, f32_to_f16_bits, PIXEL_FLOAT16, PIXEL_FLOAT32, PIXEL_FLOAT64,
        PIXEL_INT16, PIXEL_INT32, PIXEL_INT8, PIXEL_UINT16, PIXEL_UINT32, PIXEL_UINT8,
    };
    let sw = ov.width.max(1);
    let sh = ov.height.max(1);
    let nc = ov.size_c as usize;
    let max_d = max_dim.max(64);
    let need_scale = sw > max_d || sh > max_d;
    // Match `qupath-rust-core`'s F16 range guard: only pack FLOAT32/FLOAT64 -> FLOAT16 when every
    // channel stays cleanly inside IEEE-754 half-precision normal range (|v| <= 60_000 and either
    // 0 or >= 2e-4). Otherwise preserve the source float format to avoid Inf saturation / underflow.
    let safe_for_f16 = ov.stats.len() >= nc
        && ov.stats.iter().take(nc).all(|st| {
            let max_abs = st.min.abs().max(st.max.abs());
            st.min.is_finite()
                && st.max.is_finite()
                && max_abs <= 60_000.0
                && (max_abs == 0.0 || max_abs >= 2e-4)
        });
    let pack_f16 = matches!(ov.pixel_type_code, PIXEL_FLOAT32 | PIXEL_FLOAT64) && safe_for_f16;
    if !need_scale && !pack_f16 {
        return OverviewData {
            level: ov.level,
            width: ov.width,
            height: ov.height,
            size_c: ov.size_c,
            pixel_type_code: ov.pixel_type_code,
            bytes_per_sample: ov.bytes_per_sample,
            is_rgb: ov.is_rgb,
            planes: ov.planes.clone(),
            stats: ov.stats.clone(),
            stats_json: ov.stats_json.clone(),
        };
    }

    let (dw, dh) = if need_scale {
        let scale = (max_d as f64) / (sw.max(sh) as f64);
        (
            ((sw as f64) * scale).round().max(1.0) as u32,
            ((sh as f64) * scale).round().max(1.0) as u32,
        )
    } else {
        (sw, sh)
    };
    let (out_ptype, out_bps) = if pack_f16 {
        (PIXEL_FLOAT16, 2u32)
    } else {
        (ov.pixel_type_code, ov.bytes_per_sample)
    };
    let src_bps = ov.bytes_per_sample as usize;
    let src_plane_bytes = (sw as usize) * (sh as usize) * src_bps;
    let dst_plane_bytes = (dw as usize) * (dh as usize) * (out_bps as usize);
    let mut planes = vec![0u8; dst_plane_bytes * nc];
    let src_ptype = ov.pixel_type_code;

    planes
        .par_chunks_exact_mut(dst_plane_bytes)
        .enumerate()
        .for_each(|(c, dst)| {
            let src = &ov.planes[c * src_plane_bytes..(c + 1) * src_plane_bytes];
            if !need_scale && src_ptype == PIXEL_FLOAT32 && out_ptype == PIXEL_FLOAT16 {
                for (d2, s4) in dst.chunks_exact_mut(2).zip(src.chunks_exact(4)) {
                    let v = f32::from_ne_bytes([s4[0], s4[1], s4[2], s4[3]]);
                    d2.copy_from_slice(&f32_to_f16_bits(v).to_ne_bytes());
                }
                return;
            }
            let sw_u = sw as usize;
            let sh_u = sh as usize;
            let dw_u = dw as usize;
            let dh_u = dh as usize;
            let obps = out_bps as usize;
            for dy in 0..dh_u {
                let sy0 = (dy * sh_u) / dh_u;
                let sy1 = (((dy + 1) * sh_u) / dh_u).max(sy0 + 1).min(sh_u);
                for dx in 0..dw_u {
                    let sx0 = (dx * sw_u) / dw_u;
                    let sx1 = (((dx + 1) * sw_u) / dw_u).max(sx0 + 1).min(sw_u);
                    let mut sum = 0.0f64;
                    let mut cnt = 0u32;
                    for sy in sy0..sy1 {
                        let row = sy * sw_u;
                        for sx in sx0..sx1 {
                            let idx = row + sx;
                            let v = match src_ptype {
                                PIXEL_UINT8 => src[idx] as f64,
                                PIXEL_INT8 => (src[idx] as i8) as f64,
                                PIXEL_UINT16 => {
                                    let o = idx * 2;
                                    u16::from_ne_bytes([src[o], src[o + 1]]) as f64
                                }
                                PIXEL_INT16 => {
                                    let o = idx * 2;
                                    i16::from_ne_bytes([src[o], src[o + 1]]) as f64
                                }
                                PIXEL_FLOAT16 => {
                                    let o = idx * 2;
                                    f16_bits_to_f32(u16::from_ne_bytes([src[o], src[o + 1]])) as f64
                                }
                                PIXEL_FLOAT32 => {
                                    let o = idx * 4;
                                    f32::from_ne_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]) as f64
                                }
                                PIXEL_UINT32 => {
                                    let o = idx * 4;
                                    u32::from_ne_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]) as f64
                                }
                                PIXEL_INT32 => {
                                    let o = idx * 4;
                                    i32::from_ne_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]) as f64
                                }
                                PIXEL_FLOAT64 => {
                                    let o = idx * 8;
                                    f64::from_ne_bytes([
                                        src[o], src[o + 1], src[o + 2], src[o + 3],
                                        src[o + 4], src[o + 5], src[o + 6], src[o + 7],
                                    ])
                                }
                                _ => 0.0,
                            };
                            if v.is_finite() {
                                sum += v;
                                cnt += 1;
                            }
                        }
                    }
                    let avg = if cnt > 0 { sum / (cnt as f64) } else { 0.0 };
                    let out_off = (dy * dw_u + dx) * obps;
                    match out_ptype {
                        PIXEL_UINT8 => dst[out_off] = avg.round().clamp(0.0, 255.0) as u8,
                        PIXEL_INT8 => dst[out_off] = (avg.round().clamp(-128.0, 127.0) as i8) as u8,
                        PIXEL_UINT16 => {
                            let v = avg.round().clamp(0.0, 65535.0) as u16;
                            dst[out_off..out_off + 2].copy_from_slice(&v.to_ne_bytes());
                        }
                        PIXEL_INT16 => {
                            let v = avg.round().clamp(-32768.0, 32767.0) as i16;
                            dst[out_off..out_off + 2].copy_from_slice(&v.to_ne_bytes());
                        }
                        PIXEL_FLOAT16 => {
                            let bits = f32_to_f16_bits(avg as f32);
                            dst[out_off..out_off + 2].copy_from_slice(&bits.to_ne_bytes());
                        }
                        PIXEL_FLOAT32 => {
                            let v = avg as f32;
                            dst[out_off..out_off + 4].copy_from_slice(&v.to_ne_bytes());
                        }
                        PIXEL_FLOAT64 => {
                            dst[out_off..out_off + 8].copy_from_slice(&avg.to_ne_bytes());
                        }
                        PIXEL_UINT32 => {
                            let v = avg.round().clamp(0.0, u32::MAX as f64) as u32;
                            dst[out_off..out_off + 4].copy_from_slice(&v.to_ne_bytes());
                        }
                        PIXEL_INT32 => {
                            let v = avg.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32;
                            dst[out_off..out_off + 4].copy_from_slice(&v.to_ne_bytes());
                        }
                        _ => {}
                    }
                }
            }
        });

    OverviewData {
        level: ov.level,
        width: dw,
        height: dh,
        size_c: ov.size_c,
        pixel_type_code: out_ptype,
        bytes_per_sample: out_bps,
        is_rgb: ov.is_rgb,
        planes,
        stats: ov.stats.clone(),
        stats_json: ov.stats_json.clone(),
    }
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
    if nc == 0 || plane_bytes == 0 {
        return None;
    }
    let total_plane_bytes = plane_bytes.checked_mul(nc)?;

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

    let mut planes = vec![0u8; total_plane_bytes];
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
    let Some(plane_bytes) = (ov.width as usize)
        .checked_mul(ov.height as usize)
        .and_then(|v| v.checked_mul(ov.bytes_per_sample as usize))
    else {
        return Ok(());
    };
    if nc == 0 || plane_bytes == 0 || plane_bytes.checked_mul(nc).is_none_or(|t| ov.planes.len() < t) {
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
    prune_disk_cache_in_dir(root, disk_cap_bytes());
}

fn prune_disk_cache_in_dir(root: &Path, cap: u64) {
    let target = (cap as f64 * 0.80) as u64;
    let active_stores = crate::qpdata::open_store_paths();
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total: u64 = 0;

    for sub in ["overview", "preview", "qpdata"] {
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
        let norm_p = normalize_os_path(&p);
        if !active_stores.is_empty() {
            if active_stores.contains(&p) || active_stores.contains(&norm_p) {
                continue;
            }
            if let Ok(canon) = fs::canonicalize(&norm_p) {
                if active_stores.contains(&canon) {
                    continue;
                }
            }
        }
        if fs::remove_file(&norm_p).is_ok() {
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

pub fn is_overview_in_ram(handle_id: u64, z: u32, t: u32) -> bool {
    let Some(lock) = OVERVIEW_RAM.get() else {
        return false;
    };
    lock.lock().map.contains_key(&(handle_id, z, t))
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

// ============================================================================
// Compact F16 Preview RAM Cache (fits entire 20-30 slide projects in RAM!)
// ============================================================================

struct PreviewRamCache {
    map: HashMap<(String, u32, u32), (u64, Arc<OverviewData>)>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

static PREVIEW_RAM: OnceLock<Mutex<PreviewRamCache>> = OnceLock::new();

fn preview_ram_cap_bytes() -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    match detect_system_ram_bytes() {
        Some(t) if t >= 24 * GIB => 640 * MIB,
        Some(t) if t >= 16 * GIB => 384 * MIB,
        Some(t) if t >= 8 * GIB => 192 * MIB,
        Some(_) => 96 * MIB,
        None => 256 * MIB,
    }
}

fn preview_ram() -> &'static Mutex<PreviewRamCache> {
    PREVIEW_RAM.get_or_init(|| {
        Mutex::new(PreviewRamCache {
            map: HashMap::new(),
            total_bytes: 0,
            max_bytes: preview_ram_cap_bytes(),
            tick: 0,
        })
    })
}

pub fn get_preview_ram(identity_hash: &str, z: u32, t: u32) -> Option<Arc<OverviewData>> {
    let mut guard = preview_ram().lock();
    guard.tick += 1;
    let tk = guard.tick;
    if let Some((last_tick, arc)) = guard.map.get_mut(&(identity_hash.to_string(), z, t)) {
        *last_tick = tk;
        return Some(Arc::clone(arc));
    }
    None
}

pub fn put_preview_ram(identity_hash: &str, z: u32, t: u32, pv: Arc<OverviewData>) {
    let mut evicted: Vec<Arc<OverviewData>> = Vec::new();
    {
        let mut guard = preview_ram().lock();
        let key = (identity_hash.to_string(), z, t);
        let new_sz = pv.byte_size();
        if let Some((_, old)) = guard.map.remove(&key) {
            guard.total_bytes = guard.total_bytes.saturating_sub(old.byte_size());
            evicted.push(old);
        }
        while guard.total_bytes + new_sz > guard.max_bytes && !guard.map.is_empty() {
            let eldest = guard
                .map
                .iter()
                .min_by_key(|(_, (tk, _))| *tk)
                .map(|(k, _)| k.clone());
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
        guard.map.insert(key, (tk, pv));
    }
    drop(evicted);
}
pub fn qprust_cache_path(qpdata_path: &str, file_size: u64, mtime_ms: i64) -> Option<PathBuf> {
    let root = cache_root()?;
    let key = hash128_hex(&[
        qpdata_path.as_bytes(),
        &file_size.to_le_bytes(),
        &mtime_ms.to_le_bytes(),
    ]);
    Some(root.join("qpdata").join(format!("qp_{key}.qprust")))
}

// ============================================================================
// Local NVMe Compressed-Tile Cache (`cache/tiles/`, zstd level 1, 8 GiB LRU)
// ============================================================================

/// Decoded tile planes loaded from the local NVMe compressed tile cache (`tiles/*.qptl`).
pub struct DiskTileData {
    pub width: u32,
    pub height: u32,
    pub pixel_type_code: u32,
    pub bytes_per_sample: u32,
    pub size_c: u32,
    pub channels: HashMap<u32, Vec<u8>>,
}

struct TileWriteJob {
    path: PathBuf,
    width: u32,
    height: u32,
    pixel_type_code: u32,
    bytes_per_sample: u32,
    size_c: u32,
    channels: Vec<(u32, Arc<Vec<u8>>)>,
}

struct TileDiskWriterState {
    tx: mpsc::SyncSender<TileWriteJob>,
    pending: Arc<Mutex<HashSet<PathBuf>>>,
}

static BG_TILE_DISK_WRITER: OnceLock<TileDiskWriterState> = OnceLock::new();

fn tile_disk_cap_bytes() -> u64 {
    std::env::var("QUPATH_RUST_TILE_CACHE_MAX_GB")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&gb| gb > 0)
        .map(|gb| gb * 1024 * 1024 * 1024)
        .unwrap_or(DEFAULT_TILE_DISK_CAP_BYTES)
}

/// Deterministic local NVMe tile cache path inside `root/tiles/` keyed by
/// `(file_identity_hash, level, tx, ty, z, t)`.
pub fn tile_cache_path_in(
    root: &Path,
    file_identity_hash: &str,
    level: u32,
    tx: u32,
    ty: u32,
    z: u32,
    t: u32,
) -> PathBuf {
    let key = hash128_hex(&[
        file_identity_hash.as_bytes(),
        &level.to_le_bytes(),
        &tx.to_le_bytes(),
        &ty.to_le_bytes(),
        &z.to_le_bytes(),
        &t.to_le_bytes(),
    ]);
    root.join("tiles").join(format!("tl_{key}.qptl"))
}

/// Local NVMe tile cache path under `cache_root()/tiles/`.
pub fn tile_cache_path(
    file_identity_hash: &str,
    level: u32,
    tx: u32,
    ty: u32,
    z: u32,
    t: u32,
) -> Option<PathBuf> {
    let root = cache_root()?;
    Some(tile_cache_path_in(root, file_identity_hash, level, tx, ty, z, t))
}

/// Load a compressed tile from local NVMe (`tiles/tl_<hash>.qptl`).
/// If `requested_channels` is non-empty, only decompresses those channels that are present in the file.
/// If `requested_channels` is empty, decompresses all channels stored in the file.
pub fn load_tile_disk(path: &Path, requested_channels: &[u32]) -> Option<DiskTileData> {
    let os_path = normalize_os_path(path);
    let data = fs::read(&os_path).ok()?;
    if data.len() < 32 || &data[0..8] != QPTL_MAGIC {
        return None;
    }
    let u32_at = |off: usize| -> u32 {
        u32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
    };
    let width = u32_at(8);
    let height = u32_at(12);
    let pixel_type_code = u32_at(16);
    let bytes_per_sample = u32_at(20);
    let size_c = u32_at(24);
    let n_present = u32_at(28) as usize;

    let plane_bytes = (width as usize)
        .checked_mul(height as usize)?
        .checked_mul(bytes_per_sample as usize)?;
    if plane_bytes == 0 || size_c == 0 || n_present > size_c as usize {
        return None;
    }

    let mut pos = 32usize;
    let mut to_decode: Vec<(u32, &[u8])> = Vec::with_capacity(n_present);
    for _ in 0..n_present {
        if pos + 8 > data.len() {
            return None;
        }
        let ch = u32_at(pos);
        let clen = u32_at(pos + 4) as usize;
        pos += 8;
        if pos + clen > data.len() {
            return None;
        }
        if requested_channels.is_empty() || requested_channels.contains(&ch) {
            to_decode.push((ch, &data[pos..pos + clen]));
        }
        pos += clen;
    }

    let mut channels = HashMap::with_capacity(to_decode.len());
    if to_decode.len() >= 4 {
        let decoded: Result<Vec<(u32, Vec<u8>)>, ()> = to_decode
            .par_iter()
            .map(|&(ch, comp)| {
                let dec = zstd::bulk::decompress(comp, plane_bytes + 64).map_err(|_| ())?;
                if dec.len() != plane_bytes {
                    return Err(());
                }
                Ok((ch, dec))
            })
            .collect();
        for (ch, buf) in decoded.ok()? {
            channels.insert(ch, buf);
        }
    } else {
        for (ch, comp) in to_decode {
            let dec = zstd::bulk::decompress(comp, plane_bytes + 64).ok()?;
            if dec.len() != plane_bytes {
                return None;
            }
            channels.insert(ch, dec);
        }
    }

    Some(DiskTileData {
        width,
        height,
        pixel_type_code,
        bytes_per_sample,
        size_c,
        channels,
    })
}

/// Synchronously compress (zstd level 1) and atomically persist a tile to local NVMe.
/// If a file already exists with additional channels (same dims/type), merges existing compressed
/// channel blobs so incremental channel fetches never lose previously cached channels.
pub fn save_tile_disk_sync(
    path: &Path,
    width: u32,
    height: u32,
    pixel_type_code: u32,
    bytes_per_sample: u32,
    size_c: u32,
    channels: &[(u32, Arc<Vec<u8>>)],
) -> std::io::Result<()> {
    let Some(plane_bytes) = (width as usize)
        .checked_mul(height as usize)
        .and_then(|v| v.checked_mul(bytes_per_sample as usize))
    else {
        return Ok(());
    };
    if plane_bytes == 0 || size_c == 0 || channels.is_empty() {
        return Ok(());
    }

    // Preserve any previously cached channels in an existing tile file without re-compressing them
    let mut comp_map: HashMap<u32, Vec<u8>> = HashMap::new();
    let dst_os = normalize_os_path(path);
    if let Ok(existing) = fs::read(&dst_os) {
        if existing.len() >= 32 && &existing[0..8] == QPTL_MAGIC {
            let u32_at = |off: usize| -> u32 {
                u32::from_le_bytes([
                    existing[off],
                    existing[off + 1],
                    existing[off + 2],
                    existing[off + 3],
                ])
            };
            if u32_at(8) == width
                && u32_at(12) == height
                && u32_at(16) == pixel_type_code
                && u32_at(20) == bytes_per_sample
                && u32_at(24) == size_c
            {
                let n_present = u32_at(28) as usize;
                let mut pos = 32usize;
                for _ in 0..n_present {
                    if pos + 8 > existing.len() {
                        break;
                    }
                    let ch = u32_at(pos);
                    let clen = u32_at(pos + 4) as usize;
                    pos += 8;
                    if pos + clen > existing.len() {
                        break;
                    }
                    comp_map.insert(ch, existing[pos..pos + clen].to_vec());
                    pos += clen;
                }
            }
        }
    }

    let mut any_new = false;
    for (ch, plane) in channels {
        if *ch >= size_c || plane.len() != plane_bytes {
            continue;
        }
        if !comp_map.contains_key(ch) {
            let comp = zstd::bulk::compress(plane, 1).map_err(std::io::Error::other)?;
            comp_map.insert(*ch, comp);
            any_new = true;
        }
    }
    if !any_new && dst_os.exists() {
        return Ok(());
    }

    if let Some(parent) = path.parent() {
        fs::create_dir_all(normalize_os_path(parent))?;
    }

    let mut entries: Vec<(u32, Vec<u8>)> = comp_map.into_iter().collect();
    entries.sort_by_key(|(ch, _)| *ch);

    let pid = std::process::id();
    let uniq = TILE_WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("qptl.{pid}.{uniq}.tmp"));
    let tmp_os = normalize_os_path(&tmp);
    {
        let mut f = fs::File::create(&tmp_os)?;
        f.write_all(QPTL_MAGIC)?;
        f.write_all(&width.to_le_bytes())?;
        f.write_all(&height.to_le_bytes())?;
        f.write_all(&pixel_type_code.to_le_bytes())?;
        f.write_all(&bytes_per_sample.to_le_bytes())?;
        f.write_all(&size_c.to_le_bytes())?;
        f.write_all(&(entries.len() as u32).to_le_bytes())?;
        for (ch, blob) in &entries {
            f.write_all(&ch.to_le_bytes())?;
            f.write_all(&(blob.len() as u32).to_le_bytes())?;
            f.write_all(blob)?;
        }
        f.flush()?;
    }
    let _ = fs::rename(&tmp_os, &dst_os).or_else(|_| {
        let _ = fs::remove_file(&tmp_os);
        Ok::<(), std::io::Error>(())
    });
    Ok(())
}

fn bg_tile_disk_writer() -> &'static TileDiskWriterState {
    BG_TILE_DISK_WRITER.get_or_init(|| {
        let (tx, rx) = mpsc::sync_channel::<TileWriteJob>(BG_TILE_DISK_QUEUE_CAP);
        let pending = Arc::new(Mutex::new(HashSet::<PathBuf>::new()));
        let pending_worker = Arc::clone(&pending);
        let _ = std::thread::Builder::new()
            .name("qupath-tile-cache-writer".into())
            .spawn(move || {
                while let Ok(job) = rx.recv() {
                    let _ = save_tile_disk_sync(
                        &job.path,
                        job.width,
                        job.height,
                        job.pixel_type_code,
                        job.bytes_per_sample,
                        job.size_c,
                        &job.channels,
                    );
                    let n = TILE_WRITE_COUNTER.fetch_add(1, Ordering::Relaxed);
                    if n % 128 == 127 {
                        maybe_prune_tile_disk_cache();
                    }
                    pending_worker.lock().remove(&job.path);
                }
            });
        TileDiskWriterState { tx, pending }
    })
}

/// Asynchronously compress (zstd level 1) and persist decoded tile planes to local NVMe `cache/tiles/`.
#[allow(clippy::too_many_arguments)]
pub fn save_tile_disk_async(
    path: PathBuf,
    width: u32,
    height: u32,
    pixel_type_code: u32,
    bytes_per_sample: u32,
    size_c: u32,
    channels: Vec<(u32, Arc<Vec<u8>>)>,
) {
    if channels.is_empty() {
        return;
    }
    let state = bg_tile_disk_writer();
    {
        let mut pend = state.pending.lock();
        if !pend.insert(path.clone()) {
            return;
        }
    }
    let job = TileWriteJob {
        path: path.clone(),
        width,
        height,
        pixel_type_code,
        bytes_per_sample,
        size_c,
        channels,
    };
    if state.tx.try_send(job).is_err() {
        state.pending.lock().remove(&path);
    }
}

fn maybe_prune_tile_disk_cache() {
    let Some(root) = cache_root() else { return };
    prune_tile_disk_cache_in_dir(root, tile_disk_cap_bytes());
}

/// Prune `root/tiles/` LRU-first (by mtime) down to 80% of `cap` bytes.
pub fn prune_tile_disk_cache_in_dir(root: &Path, cap: u64) {
    let target = (cap as f64 * 0.80) as u64;
    let dir = normalize_os_path(&root.join("tiles"));
    let Ok(rd) = fs::read_dir(&dir) else { return };
    let mut entries: Vec<(PathBuf, u64, SystemTime)> = Vec::new();
    let mut total: u64 = 0;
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
    let Some(dest) = qprust_cache_path(path_str, file_size, mtime_ms) else {
        return std::ptr::null_mut();
    };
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
        assert_eq!(BG_DISK_QUEUE_CAP, 2);
    }

    #[test]
    fn bg_io_pool_fg_busy_and_overview_ram_caps() {
        let n = bg_io_pool().current_num_threads();
        assert_eq!(n, 2, "expected 2 bg IO threads, got {n}");
        let name = bg_io_pool().install(|| std::thread::current().name().unwrap_or("").to_string());
        assert!(name.starts_with("qupath-bg-io-"), "unexpected bg IO thread name: {name}");

        qupath_set_foreground_busy(0);
        assert!(!is_foreground_busy());
        qupath_set_foreground_busy(1);
        assert!(is_foreground_busy());
        qupath_set_foreground_busy(0);
        assert!(!is_foreground_busy());

        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: usize = 1024 * 1024;
        assert_eq!(overview_ram_cap_for_total_bytes(Some(4 * GIB)), 128 * MIB);
        assert_eq!(overview_ram_cap_for_total_bytes(Some(8 * GIB)), 160 * MIB);
        assert_eq!(overview_ram_cap_for_total_bytes(Some(12 * GIB)), 160 * MIB);
        assert_eq!(overview_ram_cap_for_total_bytes(Some(16 * GIB)), 256 * MIB);
        assert_eq!(overview_ram_cap_for_total_bytes(Some(36 * GIB)), 256 * MIB);
        assert_eq!(overview_ram_cap_for_total_bytes(Some(48 * GIB)), 512 * MIB);
    }

    #[test]
    fn load_overview_disk_rejects_zero_plane_bytes_without_panicking() {
        let path = std::env::temp_dir().join(format!("qupath_zero_plane_{}.qpov", std::process::id()));
        let mut buf = Vec::new();
        buf.extend_from_slice(QPOV_MAGIC);
        buf.extend_from_slice(&0u32.to_le_bytes()); // level
        buf.extend_from_slice(&0u32.to_le_bytes()); // width = 0 -> plane_bytes = 0
        buf.extend_from_slice(&16u32.to_le_bytes()); // height
        buf.extend_from_slice(&1u32.to_le_bytes()); // size_c
        buf.extend_from_slice(&0u32.to_le_bytes()); // pixel_type_code
        buf.extend_from_slice(&1u32.to_le_bytes()); // bytes_per_sample
        buf.extend_from_slice(&0u32.to_le_bytes()); // flags
        let stats_json = b"[]";
        buf.extend_from_slice(&(stats_json.len() as u32).to_le_bytes());
        buf.extend_from_slice(stats_json);
        buf.extend_from_slice(&0u32.to_le_bytes()); // clen = 0
        fs::write(&path, &buf).unwrap();

        assert!(load_overview_disk(&path).is_none(), "zero plane_bytes must return None cleanly");
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn disk_pruner_skips_open_qprust_stores() {
        let root = std::env::temp_dir().join(format!("qupath_prune_test_{}", std::process::id()));
        let qp_dir = root.join("qpdata");
        let _ = fs::remove_dir_all(&root);
        fs::create_dir_all(&qp_dir).unwrap();

        let live_path = qp_dir.join("live.qprust");
        let dead_path = qp_dir.join("dead.qprust");
        assert_eq!(
            crate::qpdata::write_store_file(live_path.to_str().unwrap(), 10, 20, b"{}", &[], &[], &[], &[]),
            0
        );
        assert_eq!(
            crate::qpdata::write_store_file(dead_path.to_str().unwrap(), 10, 20, b"{}", &[], &[], &[], &[]),
            0
        );

        let c_live = std::ffi::CString::new(live_path.to_string_lossy().as_bytes()).unwrap();
        let h = unsafe { crate::qpdata::qupath_store_open(c_live.as_ptr(), 10, 20) };
        assert!(h > 0);

        // Prune with tiny cap (1 byte) -> dead.qprust must be deleted, live.qprust MUST survive!
        prune_disk_cache_in_dir(&root, 1);
        assert!(live_path.exists(), "open mmap'd .qprust must never be pruned");
        assert!(!dead_path.exists(), "unopened .qprust should be pruned when over cap");

        crate::qpdata::qupath_store_close(h);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn tile_disk_cache_roundtrip_channel_merge_and_lru_prune() {
        let root = std::env::temp_dir().join(format!("qupath_tile_cache_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&root);
        let p = tile_cache_path_in(&root, "deadbeef1234", 1, 4, 3, 0, 0);

        let ch0 = Arc::new(vec![11u8; 64 * 64 * 4]);
        let ch2 = Arc::new(vec![22u8; 64 * 64 * 4]);
        save_tile_disk_sync(&p, 64, 64, 6, 4, 10, &[(0, Arc::clone(&ch0))]).unwrap();
        // Incremental merge of channel 2 must preserve channel 0
        save_tile_disk_sync(&p, 64, 64, 6, 4, 10, &[(2, Arc::clone(&ch2))]).unwrap();

        let loaded = load_tile_disk(&p, &[0, 2]).expect("disk tile loaded");
        assert_eq!(loaded.width, 64);
        assert_eq!(loaded.height, 64);
        assert_eq!(loaded.channels.get(&0).map(Vec::as_slice), Some(ch0.as_slice()));
        assert_eq!(loaded.channels.get(&2).map(Vec::as_slice), Some(ch2.as_slice()));

        // Tiny cap prunes tile cache cleanly
        prune_tile_disk_cache_in_dir(&root, 1);
        assert!(!p.exists(), "tile file should be pruned when over cap");
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn build_compact_preview_preserves_f32_outside_f16_range() {
        use crate::tiff::{PIXEL_FLOAT16, PIXEL_FLOAT32};

        let make_ov = |vals: &[f32], min: f64, max: f64| -> OverviewData {
            let mut planes = Vec::with_capacity(vals.len() * 4);
            for &v in vals {
                planes.extend_from_slice(&v.to_ne_bytes());
            }
            let st = ChannelStatsJson {
                min,
                max,
                display_min: min,
                display_max: max,
                n_bins: 4,
                counts: vec![1, 1, 1, 1],
            };
            OverviewData {
                level: 0,
                width: 4,
                height: 4,
                size_c: 1,
                pixel_type_code: PIXEL_FLOAT32,
                bytes_per_sample: 4,
                is_rgb: false,
                planes,
                stats: vec![st],
                stats_json: "[]".into(),
            }
        };

        // Normal range [0, 500] -> packs cleanly to FLOAT16
        let normal = make_ov(&[100.0f32; 16], 0.0, 500.0);
        let pv_norm = build_compact_preview(&normal, 1600);
        assert_eq!(pv_norm.pixel_type_code, PIXEL_FLOAT16);
        assert_eq!(pv_norm.bytes_per_sample, 2);

        // Values > 65_504 would overflow F16 to Inf -> must stay FLOAT32
        let high = make_ov(&[100_000.0f32; 16], 0.0, 100_000.0);
        let pv_high = build_compact_preview(&high, 1600);
        assert_eq!(pv_high.pixel_type_code, PIXEL_FLOAT32);
        assert_eq!(pv_high.bytes_per_sample, 4);
        let sample = f32::from_ne_bytes(pv_high.planes[0..4].try_into().unwrap());
        assert!((sample - 100_000.0).abs() < 1e-2);

        // Tiny subnormal values (1e-5) would lose precision in F16 -> must stay FLOAT32
        let tiny = make_ov(&[1e-5f32; 16], 0.0, 1e-5);
        let pv_tiny = build_compact_preview(&tiny, 1600);
        assert_eq!(pv_tiny.pixel_type_code, PIXEL_FLOAT32);
        assert_eq!(pv_tiny.bytes_per_sample, 4);
        let sample_t = f32::from_ne_bytes(pv_tiny.planes[0..4].try_into().unwrap());
        assert!((sample_t - 1e-5).abs() < 1e-7);
    }
}
