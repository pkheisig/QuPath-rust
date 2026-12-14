// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Lock-free, parallel BigTIFF / Classic TIFF / OME-TIFF / QPTIFF reader.
//!
//! Eliminates Bio-Formats' synchronized reader pool and Java byte-copying overhead
//! by using OS positional I/O (`pread` / `seek_read`) + Rayon parallel tile decoding.

use flate2::{Decompress, FlushDecompress, Status};
use parking_lot::{Mutex, RwLock};
use quick_xml::events::Event;
use quick_xml::Reader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::{cstr_to_str, string_to_c};

const HEADER_BUF_WINDOW: usize = 64 * 1024; // 64 KiB sliding read-ahead window for IFD/header parsing
const COALESCE_MAX_GAP: u64 = 64 * 1024; // Merge adjacent blocks with gap <= 64 KiB
const COALESCE_MAX_CHUNK: u64 = 4 * 1024 * 1024; // Max 4 MiB per coalesced read
const MAX_OVERVIEW_PIXELS: u64 = 16_000_000; // Guard against giant single-level TIFFs while allowing large WSI pyramids (e.g. 2225x2898)
const NEG_CACHE_TTL: Duration = Duration::from_secs(30);
const NEG_CACHE_MAX_ENTRIES: usize = 256;

// TIFF Tag IDs
const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_IMAGE_DESCRIPTION: u16 = 270;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_X_RESOLUTION: u16 = 282;
const TAG_Y_RESOLUTION: u16 = 283;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_RESOLUTION_UNIT: u16 = 296;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_SUB_IFDS: u16 = 330;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_JPEG_TABLES: u16 = 347;

// PixelType codes matching QuPath's PixelType enum
pub const PIXEL_UINT8: u32 = 0;
pub const PIXEL_INT8: u32 = 1;
pub const PIXEL_UINT16: u32 = 2;
pub const PIXEL_INT16: u32 = 3;
pub const PIXEL_UINT32: u32 = 4;
pub const PIXEL_INT32: u32 = 5;
pub const PIXEL_FLOAT32: u32 = 6;
pub const PIXEL_FLOAT64: u32 = 7;
/// Internal half-float (IEEE-754 binary16 `u16`) storage code used in `TILE_RAM` / `cache/tiles/`
/// to cut `FLOAT32` tile memory and memory bandwidth by 2.0× with zero visual loss.
pub const PIXEL_FLOAT16: u32 = 9;

/// Compute the canonical file identity hash from path, byte length, mtime, and series without
/// requiring an opened `TiffHandle`.
pub fn file_identity_hash_for(path: &str, file_len: u64, mtime_nanos: u128, series: usize) -> String {
    crate::cache::hash128_hex(&[
        path.as_bytes(),
        &file_len.to_le_bytes(),
        &mtime_nanos.to_le_bytes(),
        &(series as u64).to_le_bytes(),
    ])
}

#[inline(always)]
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 | ((mant >> 13) as u16) } else { 0 };
    }
    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00;
    }
    if unbiased < -14 {
        if unbiased < -25 {
            return sign;
        }
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13;
        let half_mant = full_mant >> shift;
        let rem = full_mant & ((1u32 << shift) - 1);
        let half_bit = 1u32 << (shift - 1);
        let rounded = if rem > half_bit || (rem == half_bit && (half_mant & 1) != 0) {
            half_mant + 1
        } else {
            half_mant
        };
        return sign | (rounded as u16);
    }
    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let rounded = if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
        (h_exp | h_mant) + 1
    } else {
        h_exp | h_mant
    };
    sign | (rounded as u16)
}

#[inline(always)]
pub fn f16_bits_to_f32(h: u16) -> f32 {
    let sign = ((h & 0x8000) as u32) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: u32 = 127 - 14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (e << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    let f_exp = (exp + (127 - 15)) << 23;
    f32::from_bits(sign | f_exp | (mant << 13))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_f16c() -> bool {
    static DETECTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let v = DETECTED.load(Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("f16c");
    DETECTED.store(if ok { 2 } else { 1 }, Ordering::Relaxed);
    ok
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn pack_f32_to_f16_avx2_f16c(src: &[f32], dst: &mut [u16]) {
    use std::arch::x86_64::{_mm256_cvtps_ph, _mm256_loadu_ps, _mm_storeu_si128, _MM_FROUND_TO_NEAREST_INT};
    let n = src.len().min(dst.len());
    let chunks = n / 8;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for i in 0..chunks {
        let v = unsafe { _mm256_loadu_ps(sp.add(i * 8)) };
        let h = _mm256_cvtps_ph::<_MM_FROUND_TO_NEAREST_INT>(v);
        unsafe { _mm_storeu_si128(dp.add(i * 8) as *mut _, h) };
    }
    for i in (chunks * 8)..n {
        dst[i] = f32_to_f16_bits(src[i]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,f16c")]
unsafe fn unpack_f16_to_f32_avx2_f16c(src: &[u16], dst: &mut [f32]) {
    use std::arch::x86_64::{_mm256_cvtph_ps, _mm256_storeu_ps, _mm_loadu_si128};
    let n = src.len().min(dst.len());
    let chunks = n / 8;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    for i in 0..chunks {
        let h = unsafe { _mm_loadu_si128(sp.add(i * 8) as *const _) };
        let v = _mm256_cvtph_ps(h);
        unsafe { _mm256_storeu_ps(dp.add(i * 8), v) };
    }
    for i in (chunks * 8)..n {
        dst[i] = f16_bits_to_f32(src[i]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn pack_f32_to_f16_neon(src: &[f32], dst: &mut [u16]) {
    let n = src.len().min(dst.len());
    let chunks = n / 8;
    let mut sp = src.as_ptr();
    let mut dp = dst.as_mut_ptr();
    for _ in 0..chunks {
        unsafe {
            std::arch::asm!(
                "ld1 {{v0.4s, v1.4s}}, [{sp}], #32",
                "fcvtn v2.4h, v0.4s",
                "fcvtn2 v2.8h, v1.4s",
                "st1 {{v2.8h}}, [{dp}], #16",
                sp = inout(reg) sp,
                dp = inout(reg) dp,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
    }
    for i in (chunks * 8)..n {
        dst[i] = f32_to_f16_bits(src[i]);
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn unpack_f16_to_f32_neon(src: &[u16], dst: &mut [f32]) {
    let n = src.len().min(dst.len());
    let chunks = n / 8;
    let mut sp = src.as_ptr();
    let mut dp = dst.as_mut_ptr();
    for _ in 0..chunks {
        unsafe {
            std::arch::asm!(
                "ld1 {{v0.8h}}, [{sp}], #16",
                "fcvtl v1.4s, v0.4h",
                "fcvtl2 v2.4s, v0.8h",
                "st1 {{v1.4s, v2.4s}}, [{dp}], #32",
                sp = inout(reg) sp,
                dp = inout(reg) dp,
                out("v0") _,
                out("v1") _,
                out("v2") _,
                options(nostack),
            );
        }
    }
    for i in (chunks * 8)..n {
        dst[i] = f16_bits_to_f32(src[i]);
    }
}

pub fn pack_f32_to_f16_slice(src: &[f32], dst: &mut [u16]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_f16c() {
        unsafe { pack_f32_to_f16_avx2_f16c(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { pack_f32_to_f16_neon(src, dst) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = src.len().min(dst.len());
        for i in 0..n {
            dst[i] = f32_to_f16_bits(src[i]);
        }
    }
}

pub(crate) fn unpack_f16_to_f32_slice(src: &[u16], dst: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_f16c() {
        unsafe { unpack_f16_to_f32_avx2_f16c(src, dst) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { unpack_f16_to_f32_neon(src, dst) };
        return;
    }
    #[allow(unreachable_code)]
    {
        let n = src.len().min(dst.len());
        for i in 0..n {
            dst[i] = f16_bits_to_f32(src[i]);
        }
    }
}

/// Pack a native-endian `FLOAT32` plane into IEEE-754 `FLOAT16` (`2 B/px`) when every sample is
/// finite and within `[-60000, +60000]` (and not all ultra-tiny `< 0.01`). Cuts tile RAM by 2.0×.
fn try_pack_f32_plane_to_f16(src_bytes: &[u8]) -> Option<Vec<u8>> {
    let fp = bytemuck::try_cast_slice::<u8, f32>(src_bytes).ok()?;
    let mut max_abs = 0.0f32;
    let mut non_finite = false;
    for &v in fp {
        let a = v.abs();
        if !a.is_finite() {
            non_finite = true;
            break;
        }
        if a > max_abs {
            max_abs = a;
        }
    }
    if non_finite || max_abs > 60_000.0 || (max_abs > 0.0 && max_abs < 2e-4) {
        return None;
    }
    let mut out = vec![0u8; fp.len() * 2];
    let dst_u16 = bytemuck::cast_slice_mut::<u8, u16>(&mut out);
    pack_f32_to_f16_slice(fp, dst_u16);
    Some(out)
}

fn unpack_f16_plane_to_f32(src_bytes: &[u8]) -> Vec<u8> {
    let n = src_bytes.len() / 2;
    let mut out = vec![0u8; n * 4];
    let dst_f32 = bytemuck::cast_slice_mut::<u8, f32>(&mut out);
    if let Ok(hp) = bytemuck::try_cast_slice::<u8, u16>(src_bytes) {
        unpack_f16_to_f32_slice(hp, dst_f32);
    } else {
        for i in 0..n {
            let h = u16::from_ne_bytes([src_bytes[i * 2], src_bytes[i * 2 + 1]]);
            dst_f32[i] = f16_bits_to_f32(h);
        }
    }
    out
}

/// If `ptype == PIXEL_FLOAT32` and every plane in `pairs` fits cleanly in IEEE-754 `FLOAT16`,
/// pack all planes to `PIXEL_FLOAT16` (2× RAM savings); otherwise return the original `pairs`.
fn pack_tile_channels_for_ram(
    ptype: u32,
    pairs: Vec<(u32, Arc<Vec<u8>>)>,
) -> (u32, Vec<(u32, Arc<Vec<u8>>)>) {
    if ptype != PIXEL_FLOAT32 || pairs.is_empty() {
        return (ptype, pairs);
    }
    let mut packed: Vec<(u32, Arc<Vec<u8>>)> = Vec::with_capacity(pairs.len());
    for (c, plane) in &pairs {
        if let Some(p16) = try_pack_f32_plane_to_f16(plane) {
            packed.push((*c, Arc::new(p16)));
        } else {
            return (PIXEL_FLOAT32, pairs);
        }
    }
    (PIXEL_FLOAT16, packed)
}

/// Reconcile per-channel `(ch, pt, plane)` entries produced in parallel into one uniform
/// `(pixel_type_code, Vec<(u32, Arc<Vec<u8>>)>)` ready for `merge_tile_ram`.
fn unify_decoded_tile_channels(
    default_pt: u32,
    items: Vec<(u32, u32, Arc<Vec<u8>>)>,
) -> (u32, Vec<(u32, Arc<Vec<u8>>)>) {
    if items.is_empty() {
        return (default_pt, Vec::new());
    }
    let all_f16 = items.iter().all(|(_, pt, _)| *pt == PIXEL_FLOAT16);
    if all_f16 {
        return (
            PIXEL_FLOAT16,
            items.into_iter().map(|(c, _, p)| (c, p)).collect(),
        );
    }
    let any_f16 = items.iter().any(|(_, pt, _)| *pt == PIXEL_FLOAT16);
    if any_f16 {
        return (
            PIXEL_FLOAT32,
            items
                .into_iter()
                .map(|(c, pt, p)| {
                    if pt == PIXEL_FLOAT16 {
                        (c, Arc::new(unpack_f16_plane_to_f32(&p)))
                    } else {
                        (c, p)
                    }
                })
                .collect(),
        );
    }
    let pt0 = items[0].1;
    (pt0, items.into_iter().map(|(c, _, p)| (c, p)).collect())
}

/// Decode a single direct-tiled plane via `DECODE_TLS` (zero `1 MiB` `F32` heap alloc!) and pack
/// `FLOAT32 -> FLOAT16` in parallel while hot in L2 cache.
fn crop_and_pack_direct_plane(
    raw_tile: &[u8],
    tw: u32,
    th: u32,
    target_w: u32,
    target_h: u32,
    bps: usize,
    ptype: u32,
) -> (u32, Arc<Vec<u8>>) {
    if target_w == tw && target_h == th {
        if ptype == PIXEL_FLOAT32 {
            if let Some(p16) = try_pack_f32_plane_to_f16(raw_tile) {
                return (PIXEL_FLOAT16, Arc::new(p16));
            }
        }
        return (ptype, Arc::new(raw_tile.to_vec()));
    }
    let src_stride = (tw as usize) * bps;
    let dst_stride = (target_w as usize) * bps;
    let mut cropped = vec![0u8; dst_stride * (target_h as usize)];
    for ry in 0..(target_h as usize) {
        let s0 = ry * src_stride;
        let d0 = ry * dst_stride;
        cropped[d0..d0 + dst_stride].copy_from_slice(&raw_tile[s0..s0 + dst_stride]);
    }
    if ptype == PIXEL_FLOAT32 {
        if let Some(p16) = try_pack_f32_plane_to_f16(&cropped) {
            return (PIXEL_FLOAT16, Arc::new(p16));
        }
    }
    (ptype, Arc::new(cropped))
}

#[inline(always)]
fn tile_plane_bps(pixel_type_code: u32, meta_bps: u32) -> u32 {
    if pixel_type_code == PIXEL_FLOAT16 {
        2
    } else {
        meta_bps
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

#[derive(Clone, Debug)]
struct Ifd {
    width: u32,
    height: u32,
    bits_per_sample: u16,
    samples_per_pixel: u16,
    sample_format: u16, // 1=uint, 2=int, 3=float
    compression: u16,
    photometric: u16,
    planar_config: u16, // 1=chunky, 2=planar
    predictor: u16,
    subfile_type: u32,
    is_tiled: bool,
    tile_width: u32,
    tile_height: u32,
    rows_per_strip: u32,
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
    sub_ifds: Vec<Ifd>,
    jpeg_tables: Option<Vec<u8>>,
    description: Option<String>,
    x_res: Option<f64>,
    y_res: Option<f64>,
    res_unit: u16,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelMeta {
    pub name: String,
    pub color: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct LevelMeta {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub downsample: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TiffMetaJson {
    pub multiple_series: bool,
    pub width: u32,
    pub height: u32,
    pub size_c: u32,
    pub size_z: u32,
    pub size_t: u32,
    pub pixel_type: String,
    pub pixel_type_code: u32,
    pub bytes_per_sample: u32,
    pub is_rgb: bool,
    pub tile_width: u32,
    pub tile_height: u32,
    pub pixel_width_microns: Option<f64>,
    pub pixel_height_microns: Option<f64>,
    pub z_spacing_microns: Option<f64>,
    pub channels: Vec<ChannelMeta>,
    pub levels: Vec<LevelMeta>,
    pub format: String,
}

/// Maps (level, z, t, c) -> Ifd
struct PyramidLevel {
    meta: LevelMeta,
    /// Indexed as plane_index(z, t, c) -> Ifd (for planar-per-IFD images) or plane_index(z, t, 0) for interleaved RGB
    planes: Vec<Ifd>,
    channels_per_ifd: u32,
}

pub struct TiffHandle {
    path: String,
    series: usize,
    mtime_nanos: u128,
    reader: TiffFileReader,
    file_len: u64,
    endian: Endian,
    meta: TiffMetaJson,
    levels: Vec<PyramidLevel>,
    dim_order: String,
}

// Cross-platform positional read on a single File handle
#[cfg(unix)]
fn read_at_exact_file(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in TIFF read_at",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn read_at_exact_file(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in TIFF seek_read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

/// Platform-optimal concurrent positional reader:
/// - Unix/macOS: `pread` (`FileExt::read_at`) is lock-free in the kernel, so one `File` handle suffices.
/// - Windows: `FileObject->Lock` serializes concurrent `seek_read`s on a single handle in the kernel;
///   we keep a small pool of up to 8 read-only `File` handles opened lazily on demand and leased via RAII!
#[cfg(unix)]
struct TiffFileReader {
    file: File,
}

#[cfg(unix)]
impl TiffFileReader {
    fn new(file: File, _os_path: PathBuf) -> Self {
        Self { file }
    }

    #[inline]
    fn read_at_exact(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        read_at_exact_file(&self.file, offset, buf)
    }
}

#[cfg(windows)]
const WIN_HANDLE_POOL_MAX: usize = 4;

#[cfg(windows)]
const WIN_ACTIVE_HANDLE_POOL_LIMIT: usize = 12;

#[cfg(windows)]
static WIN_HANDLE_USE_TICK: AtomicU64 = AtomicU64::new(1);

#[cfg(windows)]
struct TiffFileReader {
    file_path: PathBuf,
    pool: Mutex<Vec<File>>,
    last_used: AtomicU64,
}

#[cfg(windows)]
struct PooledFileGuard<'a> {
    pool: &'a Mutex<Vec<File>>,
    file: Option<File>,
}

#[cfg(windows)]
impl Drop for PooledFileGuard<'_> {
    fn drop(&mut self) {
        if let Some(f) = self.file.take() {
            let mut overflow = None;
            {
                let mut guard = self.pool.lock();
                if guard.len() < WIN_HANDLE_POOL_MAX {
                    guard.push(f);
                } else {
                    overflow = Some(f);
                }
            }
            // Close overflow SMB handle outside pool lock
            drop(overflow);
        }
    }
}

#[cfg(windows)]
impl TiffFileReader {
    fn new(initial_file: File, os_path: PathBuf) -> Self {
        let mut handles = Vec::with_capacity(WIN_HANDLE_POOL_MAX);
        handles.push(initial_file);
        let tick = WIN_HANDLE_USE_TICK.fetch_add(1, Ordering::Relaxed);
        Self {
            file_path: os_path,
            pool: Mutex::new(handles),
            last_used: AtomicU64::new(tick),
        }
    }

    fn touch(&self) {
        let tick = WIN_HANDLE_USE_TICK.fetch_add(1, Ordering::Relaxed);
        self.last_used.store(tick, Ordering::Relaxed);
    }

    fn last_used_tick(&self) -> u64 {
        self.last_used.load(Ordering::Relaxed)
    }

    fn drain_pool(&self) {
        let mut drained = Vec::new();
        {
            let mut guard = self.pool.lock();
            std::mem::swap(&mut *guard, &mut drained);
        }
        // Close SMB handles outside the lock
        drop(drained);
    }

    fn lease(&self) -> std::io::Result<PooledFileGuard<'_>> {
        self.touch();
        let existing = self.pool.lock().pop();
        let file = match existing {
            Some(f) => f,
            None => File::open(&self.file_path)?,
        };
        Ok(PooledFileGuard {
            pool: &self.pool,
            file: Some(file),
        })
    }

    fn read_at_exact(&self, offset: u64, buf: &mut [u8]) -> std::io::Result<()> {
        let lease = self.lease()?;
        let file = lease.file.as_ref().expect("leased file handle missing");
        read_at_exact_file(file, offset, buf)
    }
}

/// 64 KiB sliding read-ahead window for IFD header & tag parsing so opening a TIFF over SMB
/// issues ~10–30 reads instead of 1,500–2,500 tiny sequential syscalls.
struct BufferedRangeReader<'a> {
    file: &'a File,
    file_len: u64,
    win_start: u64,
    win_len: usize,
    buf: Vec<u8>,
}

impl<'a> BufferedRangeReader<'a> {
    fn new(file: &'a File, file_len: u64) -> Self {
        Self {
            file,
            file_len,
            win_start: 0,
            win_len: 0,
            buf: vec![0u8; HEADER_BUF_WINDOW],
        }
    }

    fn read_exact_at(&mut self, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = offset.checked_add(dst.len() as u64).ok_or_else(|| {
            std::io::Error::new(std::io::ErrorKind::InvalidInput, "offset overflow")
        })?;
        if end > self.file_len {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in buffered TIFF read",
            ));
        }

        let win_end = self.win_start + (self.win_len as u64);
        if self.win_len > 0 && offset >= self.win_start && end <= win_end {
            let s = (offset - self.win_start) as usize;
            dst.copy_from_slice(&self.buf[s..s + dst.len()]);
            return Ok(());
        }

        // Large single tag (e.g. OME-XML or big tile offset array): read directly without thrashing the IFD window
        if dst.len() > HEADER_BUF_WINDOW {
            return read_at_exact_file(self.file, offset, dst);
        }

        // On backward jump (e.g. libtiff writing tag arrays right before IFD), include 16 KiB look-behind
        let cand_start = if self.win_len > 0 && offset < self.win_start {
            offset.saturating_sub(16 * 1024)
        } else {
            offset
        };
        let cand_avail = (self.file_len - cand_start).min(HEADER_BUF_WINDOW as u64) as usize;
        let (win_start, win_len) = if cand_start + (cand_avail as u64) < end {
            let a = (self.file_len - offset).min(HEADER_BUF_WINDOW as u64) as usize;
            (offset, a)
        } else {
            (cand_start, cand_avail)
        };
        read_at_exact_file(self.file, win_start, &mut self.buf[..win_len])?;
        self.win_start = win_start;
        self.win_len = win_len;

        let s = (offset - self.win_start) as usize;
        dst.copy_from_slice(&self.buf[s..s + dst.len()]);
        Ok(())
    }
}

#[inline]
fn r_u16(b: &[u8], e: Endian) -> u16 {
    let a = [b[0], b[1]];
    match e {
        Endian::Little => u16::from_le_bytes(a),
        Endian::Big => u16::from_be_bytes(a),
    }
}

#[inline]
fn r_u32(b: &[u8], e: Endian) -> u32 {
    let a = [b[0], b[1], b[2], b[3]];
    match e {
        Endian::Little => u32::from_le_bytes(a),
        Endian::Big => u32::from_be_bytes(a),
    }
}

#[inline]
fn r_u64(b: &[u8], e: Endian) -> u64 {
    let a = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    match e {
        Endian::Little => u64::from_le_bytes(a),
        Endian::Big => u64::from_be_bytes(a),
    }
}

fn type_size(ty: u16) -> Option<u64> {
    match ty {
        1 | 2 | 6 | 7 => Some(1), // BYTE, ASCII, SBYTE, UNDEFINED
        3 | 8 => Some(2),         // SHORT, SSHORT
        4 | 9 | 11 | 13 => Some(4), // LONG, SLONG, FLOAT, IFD
        5 | 10 | 12 | 16 | 17 | 18 => Some(8), // RATIONAL, SRATIONAL, DOUBLE, LONG8, SLONG8, IFD8
        _ => None,
    }
}

fn read_tag_bytes(
    reader: &mut BufferedRangeReader<'_>,
    file_len: u64,
    endian: Endian,
    bigtiff: bool,
    ty: u16,
    count: u64,
    val_field: &[u8],
) -> Result<Vec<u8>, String> {
    let elem = type_size(ty).ok_or_else(|| format!("unknown TIFF type {ty}"))?;
    let total = elem.checked_mul(count).ok_or("tag size overflow")?;
    let inline_max = if bigtiff { 8 } else { 4 };
    if total <= inline_max {
        Ok(val_field[..total as usize].to_vec())
    } else {
        let off = if bigtiff {
            r_u64(val_field, endian)
        } else {
            r_u32(val_field, endian) as u64
        };
        if off.saturating_add(total) > file_len {
            return Err(format!("TIFF tag out of bounds: off={off} total={total} len={file_len}"));
        }
        let mut buf = vec![0u8; total as usize];
        reader.read_exact_at(off, &mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }
}

fn parse_u64_vec(bytes: &[u8], ty: u16, count: u64, endian: Endian) -> Vec<u64> {
    let n = count as usize;
    let mut out = Vec::with_capacity(n);
    match ty {
        1 => {
            for i in 0..n {
                out.push(bytes[i] as u64);
            }
        }
        3 => {
            for i in 0..n {
                out.push(r_u16(&bytes[i * 2..], endian) as u64);
            }
        }
        4 | 13 => {
            for i in 0..n {
                out.push(r_u32(&bytes[i * 4..], endian) as u64);
            }
        }
        16 | 18 => {
            for i in 0..n {
                out.push(r_u64(&bytes[i * 8..], endian));
            }
        }
        _ => {}
    }
    out
}

fn parse_rational(bytes: &[u8], endian: Endian) -> Option<f64> {
    if bytes.len() < 8 {
        return None;
    }
    let num = r_u32(&bytes[0..4], endian) as f64;
    let den = r_u32(&bytes[4..8], endian) as f64;
    if den != 0.0 { Some(num / den) } else { None }
}

fn parse_ifd(
    reader: &mut BufferedRangeReader<'_>,
    file_len: u64,
    endian: Endian,
    bigtiff: bool,
    offset: u64,
    parse_subifds: bool,
    parse_description: bool,
    fail_fast_codec: bool,
) -> Result<(Ifd, u64), String> {
    let (n_entries, entries_off, entry_size) = if bigtiff {
        let mut hdr = [0u8; 8];
        reader.read_exact_at(offset, &mut hdr).map_err(|e| e.to_string())?;
        (r_u64(&hdr, endian), offset + 8, 20u64)
    } else {
        let mut hdr = [0u8; 2];
        reader.read_exact_at(offset, &mut hdr).map_err(|e| e.to_string())?;
        (r_u16(&hdr, endian) as u64, offset + 2, 12u64)
    };

    if n_entries > 4096 {
        return Err(format!("Implausible IFD entry count: {n_entries}"));
    }
    let next_ptr_size = if bigtiff { 8u64 } else { 4u64 };
    let block_len = (n_entries * entry_size + next_ptr_size) as usize;
    let mut block = vec![0u8; block_len];
    reader.read_exact_at(entries_off, &mut block).map_err(|e| e.to_string())?;

    let mut ifd = Ifd {
        width: 0,
        height: 0,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        compression: 1,
        photometric: 1,
        planar_config: 1,
        predictor: 1,
        subfile_type: 0,
        is_tiled: false,
        tile_width: 0,
        tile_height: 0,
        rows_per_strip: 0,
        offsets: Vec::new(),
        byte_counts: Vec::new(),
        sub_ifds: Vec::new(),
        jpeg_tables: None,
        description: None,
        x_res: None,
        y_res: None,
        res_unit: 0,
    };

    let mut sub_ifd_offsets = Vec::new();
    let mut strip_offsets = Vec::new();
    let mut strip_counts = Vec::new();
    let mut tile_offsets = Vec::new();
    let mut tile_counts = Vec::new();

    for i in 0..(n_entries as usize) {
        let e = &block[i * (entry_size as usize)..(i + 1) * (entry_size as usize)];
        let tag = r_u16(&e[0..2], endian);
        let ty = r_u16(&e[2..4], endian);
        let (count, val_field) = if bigtiff {
            (r_u64(&e[4..12], endian), &e[12..20])
        } else {
            (r_u32(&e[4..8], endian) as u64, &e[8..12])
        };

        let need_tag = matches!(
            tag,
            TAG_NEW_SUBFILE_TYPE
                | TAG_IMAGE_WIDTH
                | TAG_IMAGE_LENGTH
                | TAG_BITS_PER_SAMPLE
                | TAG_COMPRESSION
                | TAG_PHOTOMETRIC
                | TAG_STRIP_OFFSETS
                | TAG_SAMPLES_PER_PIXEL
                | TAG_ROWS_PER_STRIP
                | TAG_STRIP_BYTE_COUNTS
                | TAG_X_RESOLUTION
                | TAG_Y_RESOLUTION
                | TAG_PLANAR_CONFIG
                | TAG_RESOLUTION_UNIT
                | TAG_PREDICTOR
                | TAG_TILE_WIDTH
                | TAG_TILE_LENGTH
                | TAG_TILE_OFFSETS
                | TAG_TILE_BYTE_COUNTS
                | TAG_SAMPLE_FORMAT
                | TAG_JPEG_TABLES
        ) || (tag == TAG_SUB_IFDS && parse_subifds)
            || (tag == TAG_IMAGE_DESCRIPTION && parse_description);

        if !need_tag {
            continue;
        }

        let raw = read_tag_bytes(reader, file_len, endian, bigtiff, ty, count, val_field)?;
        match tag {
            TAG_NEW_SUBFILE_TYPE => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.subfile_type = v as u32;
                }
            }
            TAG_IMAGE_WIDTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.width = v as u32;
                }
            }
            TAG_IMAGE_LENGTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.height = v as u32;
                }
            }
            TAG_BITS_PER_SAMPLE => {
                let vals = parse_u64_vec(&raw, ty, count, endian);
                if let Some(&v) = vals.first() {
                    ifd.bits_per_sample = v as u16;
                }
            }
            TAG_COMPRESSION => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.compression = v as u16;
                    // Fail fast before reading large OME-XML / offset arrays / SubIFDs on unsupported codecs
                    if fail_fast_codec && !is_supported_compression(ifd.compression) {
                        return Err(format!("Unsupported TIFF compression {}", ifd.compression));
                    }
                }
            }
            TAG_PHOTOMETRIC => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.photometric = v as u16;
                }
            }
            TAG_SAMPLES_PER_PIXEL => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.samples_per_pixel = v as u16;
                }
            }
            TAG_ROWS_PER_STRIP => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.rows_per_strip = v as u32;
                }
            }
            TAG_PLANAR_CONFIG => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.planar_config = v as u16;
                }
            }
            TAG_PREDICTOR => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.predictor = v as u16;
                }
            }
            TAG_SAMPLE_FORMAT => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.sample_format = v as u16;
                }
            }
            TAG_TILE_WIDTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.tile_width = v as u32;
                }
            }
            TAG_TILE_LENGTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.tile_height = v as u32;
                }
            }
            TAG_TILE_OFFSETS => tile_offsets = parse_u64_vec(&raw, ty, count, endian),
            TAG_TILE_BYTE_COUNTS => tile_counts = parse_u64_vec(&raw, ty, count, endian),
            TAG_STRIP_OFFSETS => strip_offsets = parse_u64_vec(&raw, ty, count, endian),
            TAG_STRIP_BYTE_COUNTS => strip_counts = parse_u64_vec(&raw, ty, count, endian),
            TAG_SUB_IFDS => sub_ifd_offsets = parse_u64_vec(&raw, ty, count, endian),
            TAG_JPEG_TABLES => ifd.jpeg_tables = Some(raw),
            TAG_X_RESOLUTION => ifd.x_res = parse_rational(&raw, endian),
            TAG_Y_RESOLUTION => ifd.y_res = parse_rational(&raw, endian),
            TAG_RESOLUTION_UNIT => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.res_unit = v as u16;
                }
            }
            TAG_IMAGE_DESCRIPTION => {
                let s = String::from_utf8_lossy(&raw)
                    .trim_end_matches('\0')
                    .to_string();
                ifd.description = Some(s);
            }
            _ => {}
        }
    }

    if !tile_offsets.is_empty() && ifd.tile_width > 0 && ifd.tile_height > 0 {
        ifd.is_tiled = true;
        ifd.offsets = tile_offsets;
        ifd.byte_counts = tile_counts;
    } else {
        ifd.is_tiled = false;
        ifd.offsets = strip_offsets;
        ifd.byte_counts = strip_counts;
        if ifd.rows_per_strip == 0 {
            ifd.rows_per_strip = ifd.height;
        }
        if ifd.tile_width == 0 {
            ifd.tile_width = ifd.width.min(512);
        }
        if ifd.tile_height == 0 {
            ifd.tile_height = ifd.height.min(512);
        }
    }

    if fail_fast_codec && !is_supported_compression(ifd.compression) {
        return Err(format!("Unsupported TIFF compression {}", ifd.compression));
    }

    if parse_subifds && !sub_ifd_offsets.is_empty() {
        let mut seen: Vec<u64> = Vec::with_capacity(sub_ifd_offsets.len() * 2);
        for sub_off in sub_ifd_offsets {
            // SubIFD pointer can be a chain or individual pointers; deduplicate if both are present
            let mut cur = sub_off;
            while cur != 0 && !seen.contains(&cur) {
                seen.push(cur);
                let (sub, next) = parse_ifd(reader, file_len, endian, bigtiff, cur, false, false, false)?;
                ifd.sub_ifds.push(sub);
                cur = next;
            }
        }
    }

    let next_slice = &block[(n_entries * entry_size) as usize..];
    let next_ifd = if bigtiff {
        r_u64(next_slice, endian)
    } else {
        r_u32(next_slice, endian) as u64
    };

    Ok((ifd, next_ifd))
}

#[derive(Default, Debug)]
struct OmeSeriesMeta {
    multiple_series: bool,
    size_x: u32,
    size_y: u32,
    size_z: u32,
    size_c: u32,
    size_t: u32,
    dim_order: String,
    pixel_type: String,
    phys_x: Option<f64>,
    phys_y: Option<f64>,
    phys_z: Option<f64>,
    channels: Vec<ChannelMeta>,
    tiff_data_first_ifd: Option<usize>,
    tiff_data_count: usize,
}

fn unit_to_microns(val: f64, unit: &str) -> f64 {
    match unit {
        "nm" => val * 1e-3,
        "mm" => val * 1e3,
        "cm" => val * 1e4,
        "m" => val * 1e6,
        _ => val, // µm / um default
    }
}

// ImageJ writes ResolutionUnit=None and stores the physical unit in its description.
// Without an explicit known unit, a TIFF resolution is not a physical calibration.
fn imagej_unit_microns(description: &str) -> Option<f64> {
    let mut lines = description.lines();
    if !lines.next()?.starts_with("ImageJ=") {
        return None;
    }
    let unit = lines.find_map(|line| line.strip_prefix("unit="))?.trim();
    match unit {
        "µm" | "μm" | "um" | "micron" | "microns" | r"\u00B5m" | r"\u00b5m" => Some(1.0),
        "nm" | "mm" | "cm" | "m" => Some(unit_to_microns(1.0, unit)),
        _ => None,
    }
}

fn ome_color_to_qupath_rgb(ome_color: i32) -> i32 {
    // OME-XML Color is packed RGBA signed int32: (R << 24) | (G << 16) | (B << 8) | A
    // QuPath ColorTools.packRGB is (0xFF << 24) | (R << 16) | (G << 8) | B
    let u = ome_color as u32;
    let r = (u >> 24) & 0xFF;
    let g = (u >> 16) & 0xFF;
    let b = (u >> 8) & 0xFF;
    ((0xFFu32 << 24) | (r << 16) | (g << 8) | b) as i32
}

fn default_channel_color(c: usize) -> i32 {
    const PALETTE: [u32; 8] = [
        0xFF0000FF, // Blue (DAPI)
        0xFFFF0000, // Red
        0xFF00FF00, // Green
        0xFFFFFF00, // Yellow
        0xFF00FFFF, // Cyan
        0xFFFF00FF, // Magenta
        0xFFFF8000, // Orange
        0xFFFFFFFF, // White
    ];
    PALETTE[c % PALETTE.len()] as i32
}

fn parse_ome_xml(xml: &str, target_series: usize) -> Option<OmeSeriesMeta> {
    if !xml.contains("<OME") && !xml.contains(":OME") {
        return None;
    }
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut current_series: isize = -1;
    let mut in_target = false;
    let mut meta = OmeSeriesMeta::default();
    let mut found = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                let local = e.local_name();
                let name = local.as_ref();
                if name == b"Image" {
                    current_series += 1;
                    if current_series > 0 {
                        meta.multiple_series = true;
                        if found {
                            break;
                        }
                    }
                    in_target = current_series as usize == target_series;
                    if in_target {
                        found = true;
                    }
                } else if in_target && name == b"Pixels" {
                    let mut px_unit = "µm".to_string();
                    let mut py_unit = "µm".to_string();
                    let mut pz_unit = "µm".to_string();
                    let mut px_raw = None;
                    let mut py_raw = None;
                    let mut pz_raw = None;
                    for attr in e.attributes().flatten() {
                        let k = attr.key.local_name();
                        let v = attr.unescape_value().unwrap_or_default();
                        match k.as_ref() {
                            b"SizeX" => meta.size_x = v.parse().unwrap_or(0),
                            b"SizeY" => meta.size_y = v.parse().unwrap_or(0),
                            b"SizeZ" => meta.size_z = v.parse().unwrap_or(1),
                            b"SizeC" => meta.size_c = v.parse().unwrap_or(1),
                            b"SizeT" => meta.size_t = v.parse().unwrap_or(1),
                            b"DimensionOrder" => meta.dim_order = v.to_string(),
                            b"Type" => meta.pixel_type = v.to_string(),
                            b"PhysicalSizeX" => px_raw = v.parse::<f64>().ok(),
                            b"PhysicalSizeY" => py_raw = v.parse::<f64>().ok(),
                            b"PhysicalSizeZ" => pz_raw = v.parse::<f64>().ok(),
                            b"PhysicalSizeXUnit" => px_unit = v.to_string(),
                            b"PhysicalSizeYUnit" => py_unit = v.to_string(),
                            b"PhysicalSizeZUnit" => pz_unit = v.to_string(),
                            _ => {}
                        }
                    }
                    meta.phys_x = px_raw.map(|x| unit_to_microns(x, &px_unit));
                    meta.phys_y = py_raw.map(|y| unit_to_microns(y, &py_unit));
                    meta.phys_z = pz_raw.map(|z| unit_to_microns(z, &pz_unit));
                } else if in_target && name == b"Channel" {
                    let idx = meta.channels.len();
                    let mut cname = format!("Channel {}", idx + 1);
                    let mut color = default_channel_color(idx);
                    for attr in e.attributes().flatten() {
                        let k = attr.key.local_name();
                        let v = attr.unescape_value().unwrap_or_default();
                        match k.as_ref() {
                            b"Name" if !v.is_empty() => cname = v.to_string(),
                            b"Color" => {
                                if let Ok(c) = v.parse::<i32>() {
                                    color = ome_color_to_qupath_rgb(c);
                                }
                            }
                            _ => {}
                        }
                    }
                    meta.channels.push(ChannelMeta { name: cname, color });
                } else if in_target && name == b"TiffData" {
                    let mut ifd_idx: Option<usize> = None;
                    let mut plane_count: usize = 1;
                    for attr in e.attributes().flatten() {
                        let k = attr.key.local_name();
                        let v = attr.unescape_value().unwrap_or_default();
                        match k.as_ref() {
                            b"IFD" => ifd_idx = v.parse().ok(),
                            b"PlaneCount" => plane_count = v.parse().unwrap_or(1),
                            _ => {}
                        }
                    }
                    if meta.tiff_data_first_ifd.is_none() {
                        meta.tiff_data_first_ifd = ifd_idx;
                    }
                    meta.tiff_data_count += plane_count;
                }
            }
            Ok(Event::End(ref e)) => {
                if e.local_name().as_ref() == b"Image" && in_target {
                    // For series zero, look ahead to detect a second image for the series chooser.
                    in_target = false;
                    if meta.multiple_series {
                        break;
                    }
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    if found && meta.size_x > 0 && meta.size_y > 0 {
        Some(meta)
    } else {
        None
    }
}

fn parse_qpi_channel(xml: &str, idx: usize) -> Option<ChannelMeta> {
    if !xml.contains("PerkinElmer-QPI-ImageDescription") {
        return None;
    }
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut depth = 0usize;
    let mut cur_tag: Option<&'static str> = None;
    let mut name: Option<String> = None;
    let mut color: Option<i32> = None;
    let mut image_type: Option<String> = None;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                depth += 1;
                if depth == 2 {
                    match e.local_name().as_ref() {
                        b"Name" => cur_tag = Some("Name"),
                        b"Color" => cur_tag = Some("Color"),
                        b"ImageType" => cur_tag = Some("ImageType"),
                        _ => cur_tag = None,
                    }
                } else {
                    cur_tag = None;
                }
            }
            Ok(Event::Text(ref t)) => {
                if let Some(tag) = cur_tag {
                    let s = t.unescape().unwrap_or_default().trim().to_string();
                    match tag {
                        "Name" if !s.is_empty() && name.is_none() => name = Some(s),
                        "ImageType" if !s.is_empty() => image_type = Some(s),
                        "Color" if color.is_none() => {
                            let parts: Vec<u32> = s
                                .split(',')
                                .filter_map(|p| p.trim().parse::<u32>().ok())
                                .collect();
                            if parts.len() == 3 {
                                let r = parts[0].min(255);
                                let g = parts[1].min(255);
                                let b = parts[2].min(255);
                                color = Some(((0xFFu32 << 24) | (r << 16) | (g << 8) | b) as i32);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(Event::End(_)) => {
                depth = depth.saturating_sub(1);
                cur_tag = None;
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    if let Some(ref it) = image_type {
        if it.eq_ignore_ascii_case("Thumbnail") || it.eq_ignore_ascii_case("Overview") || it.eq_ignore_ascii_case("Label") {
            return None;
        }
    }
    Some(ChannelMeta {
        name: name.unwrap_or_else(|| format!("Channel {}", idx + 1)),
        color: color.unwrap_or_else(|| default_channel_color(idx)),
    })
}

fn determine_pixel_type(ifd: &Ifd) -> Result<(String, u32, u32), String> {
    match (ifd.sample_format, ifd.bits_per_sample) {
        (1, 8) => Ok(("UINT8".into(), PIXEL_UINT8, 1)),
        (2, 8) => Ok(("INT8".into(), PIXEL_INT8, 1)),
        (1, 16) => Ok(("UINT16".into(), PIXEL_UINT16, 2)),
        (2, 16) => Ok(("INT16".into(), PIXEL_INT16, 2)),
        (1, 32) => Ok(("UINT32".into(), PIXEL_UINT32, 4)),
        (2, 32) => Ok(("INT32".into(), PIXEL_INT32, 4)),
        (3, 32) => Ok(("FLOAT32".into(), PIXEL_FLOAT32, 4)),
        (3, 64) => Ok(("FLOAT64".into(), PIXEL_FLOAT64, 8)),
        _ => Err(format!(
            "Unsupported TIFF sample format={} bits={}",
            ifd.sample_format, ifd.bits_per_sample
        )),
    }
}

fn is_supported_compression(comp: u16) -> bool {
    matches!(comp, 1 | 5 | 7 | 8 | 32946 | 32773 | 50000)
}

impl TiffHandle {
    pub fn open(path: &str, series: usize) -> Result<Self, String> {
        let os_path = crate::cache::normalize_os_path(Path::new(path));
        let file = File::open(&os_path)
            .map_err(|e| format!("open failed ({}): {e}", os_path.display()))?;
        let file_meta = file.metadata().map_err(|e| e.to_string())?;
        let file_len = file_meta.len();
        let mtime_nanos = crate::cache::file_mtime_nanos(&file_meta);
        if file_len < 16 {
            return Err("File too small to be TIFF".into());
        }

        let mut hdr_reader = BufferedRangeReader::new(&file, file_len);
        let mut hdr = [0u8; 16];
        hdr_reader.read_exact_at(0, &mut hdr).map_err(|e| e.to_string())?;
        let endian = match &hdr[0..2] {
            b"II" => Endian::Little,
            b"MM" => Endian::Big,
            _ => return Err("Not a TIFF file (bad byte order)".into()),
        };
        let magic = r_u16(&hdr[2..4], endian);
        let (bigtiff, first_ifd) = match magic {
            42 => (false, r_u32(&hdr[4..8], endian) as u64),
            43 => {
                let off_size = r_u16(&hdr[4..6], endian);
                if off_size != 8 {
                    return Err(format!("Unsupported BigTIFF offset size {off_size}"));
                }
                (true, r_u64(&hdr[8..16], endian))
            }
            _ => return Err(format!("Not a TIFF file (magic {magic})")),
        };

        // Walk all top-level IFDs through the 64 KiB sliding read-ahead buffer
        let mut ifds = Vec::new();
        let mut cur = first_ifd;
        let mut idx = 0usize;
        let mut is_qpi = false;
        while cur != 0 {
            if idx > 16384 {
                return Err("Too many IFDs".into());
            }
            // Parse ImageDescription on IFD 0, and on subsequent IFDs (up to 64) if PerkinElmer-QPI.
            // Fail fast on unsupported compression codecs on the very first IFD before reading OME-XML/SubIFDs.
            let parse_desc = idx == 0 || (is_qpi && idx < 64);
            let fail_fast_codec = idx == 0;
            let (ifd, next) = parse_ifd(
                &mut hdr_reader,
                file_len,
                endian,
                bigtiff,
                cur,
                true,
                parse_desc,
                fail_fast_codec,
            )?;
            if idx == 0 {
                if let Some(ref d) = ifd.description {
                    if d.contains("PerkinElmer-QPI-ImageDescription") {
                        is_qpi = true;
                    }
                }
            }
            ifds.push(ifd);
            cur = next;
            idx += 1;
        }
        drop(hdr_reader);
        if ifds.is_empty() {
            return Err("TIFF has no IFDs".into());
        }

        let ome = ifds[0]
            .description
            .as_deref()
            .and_then(|d| parse_ome_xml(d, series));

        // An absent or unmapped series must never silently open the first plane instead.
        if series > 0 && ome.as_ref().and_then(|o| o.tiff_data_first_ifd).is_none() {
            return Err("Missing TIFF series or explicit IFD mapping".into());
        }

        let (size_c, size_z, size_t, dim_order, phys_x, phys_y, phys_z, mut channels, format) =
            if let Some(ref o) = ome {
                (
                    o.size_c.max(1),
                    o.size_z.max(1),
                    o.size_t.max(1),
                    if o.dim_order.is_empty() {
                        "XYZCT".into()
                    } else {
                        o.dim_order.clone()
                    },
                    o.phys_x,
                    o.phys_y,
                    o.phys_z,
                    o.channels.clone(),
                    "OME-TIFF".to_string(),
                )
            } else {
                // Non-OME TIFF (e.g., plain pyramidal TIFF or PerkinElmer/Akoya QPI/QPTIFF)
                let base_w = ifds[0].width;
                let base_h = ifds[0].height;
                let base_bps = ifds[0].bits_per_sample;
                let base_sf = ifds[0].sample_format;
                let full_res_ifds: Vec<&Ifd> = ifds
                    .iter()
                    .filter(|i| {
                        i.width == base_w
                            && i.height == base_h
                            && i.bits_per_sample == base_bps
                            && i.sample_format == base_sf
                            && (i.subfile_type & 1) == 0
                    })
                    .collect();
                let sc = if ifds[0].samples_per_pixel > 1 {
                    ifds[0].samples_per_pixel as u32
                } else {
                    (full_res_ifds.len() as u32).max(1)
                };
                let mut qpi_channels = Vec::new();
                if is_qpi && ifds[0].samples_per_pixel == 1 {
                    for (ci, fi) in full_res_ifds.iter().enumerate() {
                        if let Some(ch) = fi.description.as_deref().and_then(|d| parse_qpi_channel(d, ci)) {
                            qpi_channels.push(ch);
                        }
                    }
                }
                let (px, py) = match (ifds[0].x_res, ifds[0].y_res, ifds[0].res_unit) {
                    (Some(xr), Some(yr), 3) if xr > 0.0 && yr > 0.0 => {
                        (Some(10000.0 / xr), Some(10000.0 / yr))
                    }
                    (Some(xr), Some(yr), 2) if xr > 0.0 && yr > 0.0 => {
                        (Some(25400.0 / xr), Some(25400.0 / yr))
                    }
                    (Some(xr), Some(yr), 1) if xr > 0.0 && yr > 0.0 => {
                        let scale = ifds[0].description.as_deref().and_then(imagej_unit_microns);
                        (scale.map(|s| s / xr), scale.map(|s| s / yr))
                    }
                    _ => (None, None),
                };
                (
                    sc,
                    1,
                    1,
                    "XYZCT".into(),
                    px,
                    py,
                    None,
                    qpi_channels,
                    if is_qpi { "QPI-TIFF".to_string() } else { "TIFF".to_string() },
                )
            };

        let first_plane_ifd = ome
            .as_ref()
            .and_then(|o| o.tiff_data_first_ifd)
            .unwrap_or(0);
        if first_plane_ifd >= ifds.len() {
            return Err("Series IFD out of bounds".into());
        }

        let base = &ifds[first_plane_ifd];
        let base_w = base.width;
        let base_h = base.height;
        let (pixel_type_name, pixel_type_code, bytes_per_sample) = determine_pixel_type(base)?;

        // Verify codecs are supported across base plane
        if !is_supported_compression(base.compression) {
            return Err(format!("Unsupported TIFF compression {}", base.compression));
        }

        let is_rgb = base.samples_per_pixel == 3
            && (base.photometric == 2 || base.photometric == 6)
            && pixel_type_code == PIXEL_UINT8
            && size_c == 3;

        let channels_per_ifd = if base.samples_per_pixel as u32 == size_c && size_c > 1 {
            size_c
        } else {
            1
        };
        let planes_per_level = if channels_per_ifd > 1 {
            (size_z * size_t) as usize
        } else {
            (size_c * size_z * size_t) as usize
        };

        if first_plane_ifd + planes_per_level > ifds.len() {
            return Err(format!(
                "TIFF IFD count ({}) smaller than expected planes ({})",
                ifds.len(),
                planes_per_level
            ));
        }

        // Build pyramid levels
        let mut levels: Vec<PyramidLevel> = Vec::new();
        let level0_planes: Vec<Ifd> = ifds[first_plane_ifd..first_plane_ifd + planes_per_level].to_vec();
        levels.push(PyramidLevel {
            meta: LevelMeta {
                width: base_w,
                height: base_h,
                tile_width: base.tile_width,
                tile_height: base.tile_height,
                downsample: 1.0,
            },
            planes: level0_planes.clone(),
            channels_per_ifd,
        });

        // Case A: SubIFDs attached to each level-0 plane (Bio-Formats 6+ / OME-TIFF standard)
        let n_sub = level0_planes[0].sub_ifds.len();
        if n_sub > 0 && level0_planes.iter().all(|p| p.sub_ifds.len() == n_sub) {
            for s in 0..n_sub {
                let mut sub_planes = Vec::with_capacity(planes_per_level);
                let mut ok = true;
                let sw = level0_planes[0].sub_ifds[s].width;
                let sh = level0_planes[0].sub_ifds[s].height;
                for p in &level0_planes {
                    let si = &p.sub_ifds[s];
                    if si.width != sw || si.height != sh || !is_supported_compression(si.compression) {
                        ok = false;
                        break;
                    }
                    sub_planes.push(si.clone());
                }
                if ok && sw < base_w && sw > 0 && sh > 0 {
                    let ds = compute_clean_downsample(base_w, base_h, sw, sh);
                    levels.push(PyramidLevel {
                        meta: LevelMeta {
                            width: sw,
                            height: sh,
                            tile_width: sub_planes[0].tile_width,
                            tile_height: sub_planes[0].tile_height,
                            downsample: ds,
                        },
                        planes: sub_planes,
                        channels_per_ifd,
                    });
                }
            }
        } else if ifds.len() > first_plane_ifd + planes_per_level {
            // Case B: Flattened pyramid IFDs following level 0 (legacy OME-TIFF / Bio-Formats / QPTIFF)
            let mut pos = first_plane_ifd + planes_per_level;
            while pos + planes_per_level <= ifds.len() {
                let cand = &ifds[pos];
                // Skip thumbnails/labels that don't match aspect ratio or sample format
                let aspect_base = base_w as f64 / base_h as f64;
                let aspect_cand = cand.width as f64 / cand.height.max(1) as f64;
                let same_group = (0..planes_per_level).all(|k| {
                    let p = &ifds[pos + k];
                    p.width == cand.width
                        && p.height == cand.height
                        && p.bits_per_sample == base.bits_per_sample
                        && p.sample_format == base.sample_format
                        && is_supported_compression(p.compression)
                });
                if same_group
                    && cand.width < base_w
                    && cand.height < base_h
                    && (aspect_base - aspect_cand).abs() / aspect_base < 0.05
                {
                    let ds = compute_clean_downsample(base_w, base_h, cand.width, cand.height);
                    levels.push(PyramidLevel {
                        meta: LevelMeta {
                            width: cand.width,
                            height: cand.height,
                            tile_width: cand.tile_width,
                            tile_height: cand.tile_height,
                            downsample: ds,
                        },
                        planes: ifds[pos..pos + planes_per_level].to_vec(),
                        channels_per_ifd,
                    });
                    pos += planes_per_level;
                } else {
                    pos += 1;
                }
            }
        }

        // Ensure channel metadata matches size_c
        while channels.len() < size_c as usize {
            let i = channels.len();
            channels.push(ChannelMeta {
                name: format!("Channel {}", i + 1),
                color: default_channel_color(i),
            });
        }
        channels.truncate(size_c as usize);

        let level_metas: Vec<LevelMeta> = levels.iter().map(|l| l.meta.clone()).collect();
        let meta = TiffMetaJson {
            multiple_series: ome.as_ref().is_some_and(|o| o.multiple_series),
            width: base_w,
            height: base_h,
            size_c,
            size_z,
            size_t,
            pixel_type: pixel_type_name,
            pixel_type_code,
            bytes_per_sample,
            is_rgb,
            tile_width: base.tile_width,
            tile_height: base.tile_height,
            pixel_width_microns: phys_x,
            pixel_height_microns: phys_y,
            z_spacing_microns: phys_z,
            channels,
            levels: level_metas,
            format,
        };

        Ok(Self {
            path: path.to_string(),
            series,
            mtime_nanos,
            reader: TiffFileReader::new(file, os_path),
            file_len,
            endian,
            meta,
            levels,
            dim_order,
        })
    }

    fn plane_index(&self, z: u32, c: u32, t: u32) -> usize {
        let sc = self.meta.size_c as usize;
        let sz = self.meta.size_z as usize;
        let st = self.meta.size_t as usize;
        let (z, c, t) = (z as usize, c as usize, t as usize);
        match self.dim_order.as_str() {
            "XYZCT" => z + sz * (c + sc * t),
            "XYZTC" => z + sz * (t + st * c),
            "XYCZT" => c + sc * (z + sz * t),
            "XYCTZ" => c + sc * (t + st * z),
            "XYTZC" => t + st * (z + sz * c),
            "XYTCZ" => t + st * (c + sc * z),
            _ => c + sc * (z + sz * t),
        }
    }

    fn needs_endian_swap(&self, bps: usize) -> bool {
        if bps <= 1 {
            return false;
        }
        match self.endian {
            Endian::Little => cfg!(target_endian = "big"),
            Endian::Big => cfg!(target_endian = "little"),
        }
    }

    fn decompress_block_into(
        &self,
        ifd: &Ifd,
        block_idx: usize,
        compressed: &[u8],
        block_w: usize,
        block_h: usize,
        samples: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let bps = (ifd.bits_per_sample / 8) as usize;
        let expected_len = block_w * block_h * samples * bps;
        if dst.len() < expected_len {
            return Err(format!(
                "decompress dst too small: {} < {}",
                dst.len(),
                expected_len
            ));
        }
        let out = &mut dst[..expected_len];

        DECODE_TLS.with(|cell| {
            let mut tls = cell.borrow_mut();
            if ifd.predictor == 3 {
                if tls.raw_buf.len() < expected_len {
                    tls.raw_buf.resize(expected_len, 0);
                }
                let DecodeTls {
                    ref mut deflate,
                    ref mut raw_buf,
                    ..
                } = *tls;
                let res = decompress_raw_into(
                    deflate,
                    ifd,
                    block_idx,
                    compressed,
                    &mut raw_buf[..expected_len],
                );
                if res.is_ok() {
                    reverse_predictor_3_into(
                        &mut raw_buf[..expected_len],
                        out,
                        block_w,
                        block_h,
                        samples,
                        bps,
                    );
                }
                trim_tls_buf(raw_buf);
                res
            } else {
                decompress_raw_into(&mut tls.deflate, ifd, block_idx, compressed, out)?;
                match ifd.predictor {
                    2 => reverse_predictor_2(out, block_w, block_h, samples, bps, self.endian),
                    _ => fix_endianness(out, bps, self.endian),
                }
                Ok(())
            }
        })
    }

    fn decompress_block_tls_with<F>(
        &self,
        ifd: &Ifd,
        block_idx: usize,
        compressed: &[u8],
        block_w: usize,
        block_h: usize,
        samples: usize,
        f: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&[u8]),
    {
        self.decompress_block_tls_maybe_swap_with(
            ifd,
            block_idx,
            compressed,
            block_w,
            block_h,
            samples,
            false,
            |buf, _| f(buf),
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn decompress_block_tls_maybe_swap_with<F>(
        &self,
        ifd: &Ifd,
        block_idx: usize,
        compressed: &[u8],
        block_w: usize,
        block_h: usize,
        samples: usize,
        defer_endian_swap: bool,
        f: F,
    ) -> Result<(), String>
    where
        F: FnOnce(&[u8], bool),
    {
        let bps = (ifd.bits_per_sample / 8) as usize;
        let expected_len = block_w * block_h * samples * bps;

        DECODE_TLS.with(|cell| {
            let mut tls = cell.borrow_mut();
            if tls.tile_buf.len() < expected_len {
                tls.tile_buf.resize(expected_len, 0);
            }
            let mut deferred_swap = false;
            let res = if ifd.predictor == 3 {
                if tls.raw_buf.len() < expected_len {
                    tls.raw_buf.resize(expected_len, 0);
                }
                let DecodeTls {
                    ref mut deflate,
                    ref mut raw_buf,
                    ref mut tile_buf,
                } = *tls;
                let r = decompress_raw_into(
                    deflate,
                    ifd,
                    block_idx,
                    compressed,
                    &mut raw_buf[..expected_len],
                );
                if r.is_ok() {
                    reverse_predictor_3_into(
                        &mut raw_buf[..expected_len],
                        &mut tile_buf[..expected_len],
                        block_w,
                        block_h,
                        samples,
                        bps,
                    );
                }
                trim_tls_buf(raw_buf);
                r
            } else {
                let DecodeTls {
                    ref mut deflate,
                    ref mut tile_buf,
                    ..
                } = *tls;
                let r = decompress_raw_into(
                    deflate,
                    ifd,
                    block_idx,
                    compressed,
                    &mut tile_buf[..expected_len],
                );
                if r.is_ok() {
                    match ifd.predictor {
                        2 => reverse_predictor_2(
                            &mut tile_buf[..expected_len],
                            block_w,
                            block_h,
                            samples,
                            bps,
                            self.endian,
                        ),
                        _ => {
                            if defer_endian_swap {
                                deferred_swap = self.needs_endian_swap(bps);
                            } else {
                                fix_endianness(&mut tile_buf[..expected_len], bps, self.endian);
                            }
                        }
                    }
                }
                r
            };
            if res.is_ok() {
                f(&tls.tile_buf[..expected_len], deferred_swap);
            }
            trim_tls_buf(&mut tls.tile_buf);
            res
        })
    }

    /// Read a tile region `(x, y, w, h)` at pyramid `level` (in level pixel coordinates!)
    /// for the requested `channels`.
    /// Output is planar native-endian bytes: channel `k` occupies `[k * w * h * bps .. (k+1) * w * h * bps]`.
    ///
    /// Decouples SMB/file I/O from CPU decompression:
    /// 1. Phase 1 issues coalesced `read_at_exact` reads inside `crate::cache::io_pool()` (6–8 threads).
    /// 2. Phase 2 hands raw compressed buffers to the global Rayon pool (`rayon::prelude::*`) for
    ///    parallel decompression + SIMD predictor reversal across all CPU cores, decoding exact full
    ///    tiles directly into `out` with zero intermediate allocation or memcpy.
    pub fn read_level_region(
        &self,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        channels: &[u32],
        out: &mut [u8],
    ) -> Result<(), String> {
        self.read_level_region_inner(level, x, y, w, h, z, t, channels, out, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn read_level_region_inner(
        &self,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        channels: &[u32],
        out: &mut [u8],
        background: bool,
    ) -> Result<(), String> {
        let lvl = self
            .levels
            .get(level)
            .ok_or_else(|| format!("Invalid pyramid level {level}"))?;
        let bps = self.meta.bytes_per_sample as usize;
        let plane_bytes = (w as usize) * (h as usize) * bps;
        if out.len() < plane_bytes * channels.len() {
            return Err(format!(
                "Output buffer too small: {} < {}",
                out.len(),
                plane_bytes * channels.len()
            ));
        }
        if channels.is_empty() || w == 0 || h == 0 {
            return Ok(());
        }

        if lvl.channels_per_ifd > 1 {
            // Interleaved multi-sample IFD (e.g., RGB or chunky multiplex BigTIFF)
            let p_idx = self.plane_index(z, 0, t);
            let ifd = &lvl.planes[p_idx];
            let spp = ifd.samples_per_pixel as usize;
            for &ch in channels {
                if (ch as usize) >= spp {
                    return Err(format!("Channel index {ch} out of bounds ({spp})"));
                }
            }
            let raw = self.read_single_ifd_region_decoupled_inner(ifd, x, y, w, h, spp, background)?;
            let npix = (w as usize) * (h as usize);
            if ifd.planar_config == 1 {
                deinterleave_chunky_region_into(&raw, npix, spp, bps, channels, out, plane_bytes);
            } else {
                // Planar within single IFD
                for (ci, &ch) in channels.iter().enumerate() {
                    let ch = ch as usize;
                    let dst = &mut out[ci * plane_bytes..(ci + 1) * plane_bytes];
                    let src = &raw[ch * plane_bytes..(ch + 1) * plane_bytes];
                    dst.copy_from_slice(src);
                }
            }
            return Ok(());
        }

        // Separate IFD per channel (standard OME-TIFF / multiplex IF):
        // Plan all block reads across ALL requested channels so SMB reads coalesce optimally,
        // execute I/O on `io_pool()`, then decompress on the global Rayon pool across all CPU cores!
        let dst_stride = (w as usize) * bps;
        let mut reqs: Vec<ChannelBlockReq> = Vec::with_capacity(channels.len() * 4);

        for (chan_slot, &c) in channels.iter().enumerate() {
            let p_idx = self.plane_index(z, c, t);
            let ifd = lvl
                .planes
                .get(p_idx)
                .ok_or_else(|| format!("Plane index {p_idx} out of range"))?;
            let dst_base = chan_slot * plane_bytes;
            let dst_plane = &mut out[dst_base..dst_base + plane_bytes];

            if ifd.is_tiled {
                let tw = ifd.tile_width;
                let th = ifd.tile_height;
                let tiles_x = ifd.width.div_ceil(tw);
                let tx0 = x / tw;
                let ty0 = y / th;
                let tx1 = (x + w - 1) / tw;
                let ty1 = (y + h - 1) / th;
                let exact_full_tile = tx0 == tx1
                    && ty0 == ty1
                    && x == tx0 * tw
                    && y == ty0 * th
                    && w == tw
                    && h == th;

                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        let tile_x0 = tx * tw;
                        let tile_y0 = ty * th;
                        let copy_x0 = x.max(tile_x0);
                        let copy_y0 = y.max(tile_y0);
                        let copy_x1 = (x + w).min(tile_x0 + tw).min(ifd.width);
                        let copy_y1 = (y + h).min(tile_y0 + th).min(ifd.height);
                        if !exact_full_tile && (copy_x1 <= copy_x0 || copy_y1 <= copy_y0) {
                            continue;
                        }
                        let idx = (ty * tiles_x + tx) as usize;
                        let (off, count) = if idx < ifd.offsets.len() && idx < ifd.byte_counts.len() {
                            (ifd.offsets[idx], ifd.byte_counts[idx])
                        } else {
                            (0, 0)
                        };
                        if off == 0 || count == 0 {
                            if exact_full_tile {
                                dst_plane.fill(0);
                            } else {
                                let cw_bytes = ((copy_x1 - copy_x0) as usize) * bps;
                                let dst_x = ((copy_x0 - x) as usize) * bps;
                                for ry in copy_y0..copy_y1 {
                                    let d_off = ((ry - y) as usize) * dst_stride + dst_x;
                                    dst_plane[d_off..d_off + cw_bytes].fill(0);
                                }
                            }
                            continue;
                        }
                        if off.saturating_add(count) > self.file_len {
                            return Err(format!("TIFF tile out of bounds: off={off} count={count}"));
                        }
                        reqs.push(ChannelBlockReq {
                            chan_slot,
                            plane_idx: p_idx,
                            block_idx: idx,
                            off,
                            count,
                            bx: tx,
                            by: ty,
                            block_w: tw as usize,
                            block_h: th as usize,
                            is_tiled: true,
                            exact_full_tile,
                        });
                    }
                }
            } else {
                let rps = ifd.rows_per_strip.max(1);
                let s0 = y / rps;
                let s1 = (y + h - 1) / rps;
                let copy_x0 = x;
                let copy_x1 = (x + w).min(ifd.width);
                if copy_x1 <= copy_x0 {
                    continue;
                }
                let cw_bytes = ((copy_x1 - copy_x0) as usize) * bps;
                for s in s0..=s1 {
                    let sy0 = s * rps;
                    let sh = rps.min(ifd.height.saturating_sub(sy0));
                    if sh == 0 {
                        continue;
                    }
                    let copy_y0 = y.max(sy0);
                    let copy_y1 = (y + h).min(sy0 + sh);
                    if copy_y1 <= copy_y0 {
                        continue;
                    }
                    let idx = s as usize;
                    let (off, count) = if idx < ifd.offsets.len() && idx < ifd.byte_counts.len() {
                        (ifd.offsets[idx], ifd.byte_counts[idx])
                    } else {
                        (0, 0)
                    };
                    if off == 0 || count == 0 {
                        for ry in copy_y0..copy_y1 {
                            let d_off = ((ry - y) as usize) * dst_stride;
                            dst_plane[d_off..d_off + cw_bytes].fill(0);
                        }
                        continue;
                    }
                    if off.saturating_add(count) > self.file_len {
                        return Err(format!("TIFF strip out of bounds: off={off} count={count}"));
                    }
                    reqs.push(ChannelBlockReq {
                        chan_slot,
                        plane_idx: p_idx,
                        block_idx: idx,
                        off,
                        count,
                        bx: 0,
                        by: s,
                        block_w: ifd.width as usize,
                        block_h: sh as usize,
                        is_tiled: false,
                        exact_full_tile: false,
                    });
                }
            }
        }

        if reqs.is_empty() {
            return Ok(());
        }

        // Phase 1: Coalesced SMB/file I/O on foreground `io_pool()` or background `bg_io_pool()`
        let chunks = coalesce_channel_blocks(&mut reqs);
        let chunk_bufs = self.read_coalesced_chunks(&chunks, background)?;

        // Build flat (chunk_idx, req_idx) task list for global Rayon decompression across all CPU cores
        let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(reqs.len());
        for (ci, chunk) in chunks.iter().enumerate() {
            for ri in chunk.block_range.clone() {
                tasks.push((ci, ri));
            }
        }

        // Phase 2: Parallel CPU decompression + SIMD predictor reversal on the GLOBAL Rayon pool
        let sync_out = SyncMutBytes::new(out);
        let needs_swap = self.needs_endian_swap(bps);
        let decode_task = |&(ci, ri): &(usize, usize)| -> Result<(), String> {
            let chunk = &chunks[ci];
            let req = &reqs[ri];
            let ifd = &lvl.planes[req.plane_idx];
            let rel = (req.off - chunk.start_off) as usize;
            let comp = &chunk_bufs[ci][rel..rel + req.count as usize];
            let dst_base = req.chan_slot * plane_bytes;
            let zero_copy_raw = ifd.compression == 1 && ifd.predictor <= 1 && !needs_swap;

            if req.exact_full_tile {
                // Zero-copy exact single-tile fast path: decompress directly into `out`!
                // Safety: each `(chan_slot)` with `exact_full_tile` owns a strictly disjoint
                // `[dst_base..dst_base + plane_bytes]` slice in `out`.
                let dst_slice = unsafe { sync_out.slice_disjoint_mut(dst_base, plane_bytes) };
                return self.decompress_block_into(
                    ifd,
                    req.block_idx,
                    comp,
                    req.block_w,
                    req.block_h,
                    1,
                    dst_slice,
                );
            }

            if req.is_tiled {
                let tw = ifd.tile_width;
                let th = ifd.tile_height;
                let tile_stride = (tw as usize) * bps;
                let tile_x0 = req.bx * tw;
                let tile_y0 = req.by * th;
                let copy_x0 = x.max(tile_x0);
                let copy_y0 = y.max(tile_y0);
                let copy_x1 = (x + w).min(tile_x0 + tw).min(ifd.width);
                let copy_y1 = (y + h).min(tile_y0 + th).min(ifd.height);
                let cw_bytes = ((copy_x1 - copy_x0) as usize) * bps;
                let src_x = ((copy_x0 - tile_x0) as usize) * bps;
                let dst_x = ((copy_x0 - x) as usize) * bps;
                let expected_tile_bytes = (tw as usize) * (th as usize) * bps;

                if zero_copy_raw && comp.len() >= expected_tile_bytes {
                    for ry in copy_y0..copy_y1 {
                        let s_off = ((ry - tile_y0) as usize) * tile_stride + src_x;
                        let d_off = dst_base + ((ry - y) as usize) * dst_stride + dst_x;
                        // Safety: distinct (chan_slot, tx, ty) cover strictly disjoint rects in `out`.
                        unsafe {
                            sync_out.write_disjoint(d_off, &comp[s_off..s_off + cw_bytes]);
                        }
                    }
                } else {
                    self.decompress_block_tls_with(
                        ifd,
                        req.block_idx,
                        comp,
                        req.block_w,
                        req.block_h,
                        1,
                        |tile| {
                            for ry in copy_y0..copy_y1 {
                                let s_off = ((ry - tile_y0) as usize) * tile_stride + src_x;
                                let d_off = dst_base + ((ry - y) as usize) * dst_stride + dst_x;
                                unsafe {
                                    sync_out.write_disjoint(d_off, &tile[s_off..s_off + cw_bytes]);
                                }
                            }
                        },
                    )?;
                }
            } else {
                let rps = ifd.rows_per_strip.max(1);
                let strip_stride = (ifd.width as usize) * bps;
                let sy0 = req.by * rps;
                let sh = req.block_h as u32;
                let copy_x0 = x;
                let copy_x1 = (x + w).min(ifd.width);
                let cw_bytes = ((copy_x1 - copy_x0) as usize) * bps;
                let src_x = (copy_x0 as usize) * bps;
                let copy_y0 = y.max(sy0);
                let copy_y1 = (y + h).min(sy0 + sh);
                let expected_strip_bytes = req.block_w * req.block_h * bps;

                if zero_copy_raw && comp.len() >= expected_strip_bytes {
                    for ry in copy_y0..copy_y1 {
                        let s_off = ((ry - sy0) as usize) * strip_stride + src_x;
                        let d_off = dst_base + ((ry - y) as usize) * dst_stride;
                        unsafe {
                            sync_out.write_disjoint(d_off, &comp[s_off..s_off + cw_bytes]);
                        }
                    }
                } else {
                    self.decompress_block_tls_with(
                        ifd,
                        req.block_idx,
                        comp,
                        req.block_w,
                        req.block_h,
                        1,
                        |strip| {
                            for ry in copy_y0..copy_y1 {
                                let s_off = ((ry - sy0) as usize) * strip_stride + src_x;
                                let d_off = dst_base + ((ry - y) as usize) * dst_stride;
                                unsafe {
                                    sync_out.write_disjoint(d_off, &strip[s_off..s_off + cw_bytes]);
                                }
                            }
                        },
                    )?;
                }
            }
            Ok(())
        };

        if tasks.len() > 1 {
            tasks.par_iter().try_for_each(decode_task)
        } else {
            tasks.iter().try_for_each(decode_task)
        }
    }

    fn read_coalesced_chunks(
        &self,
        chunks: &[CoalescedChunk],
        background: bool,
    ) -> Result<Vec<Vec<u8>>, String> {
        let pool = if background {
            crate::cache::bg_io_pool()
        } else {
            crate::cache::io_pool()
        };
        pool.install(|| {
            let read_one = |chunk: &CoalescedChunk| -> Result<Vec<u8>, String> {
                let mut buf = vec![0u8; (chunk.end_off - chunk.start_off) as usize];
                self.reader
                    .read_at_exact(chunk.start_off, &mut buf)
                    .map_err(|e| e.to_string())?;
                Ok(buf)
            };
            if chunks.len() > 1 {
                chunks.par_iter().map(read_one).collect()
            } else {
                chunks.iter().map(read_one).collect()
            }
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn read_single_ifd_region_decoupled_inner(
        &self,
        ifd: &Ifd,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        samples: usize,
        background: bool,
    ) -> Result<Vec<u8>, String> {
        let bps = (ifd.bits_per_sample / 8) as usize;
        let px_bytes = samples * bps;
        let dst_stride = (w as usize) * px_bytes;
        let total_bytes = dst_stride * (h as usize);
        let mut dst = vec![0u8; total_bytes];
        let zero_copy_raw = ifd.compression == 1 && ifd.predictor <= 1 && !self.needs_endian_swap(bps);

        if ifd.is_tiled {
            let tw = ifd.tile_width;
            let th = ifd.tile_height;
            let tiles_x = ifd.width.div_ceil(tw);
            let tx0 = x / tw;
            let ty0 = y / th;
            let tx1 = (x + w - 1) / tw;
            let ty1 = (y + h - 1) / th;
            let exact_full_tile = tx0 == tx1
                && ty0 == ty1
                && x == tx0 * tw
                && y == ty0 * th
                && w == tw
                && h == th;

            let mut reqs: Vec<BlockReq> =
                Vec::with_capacity(((ty1 - ty0 + 1) as usize) * ((tx1 - tx0 + 1) as usize));
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    let tile_x0 = tx * tw;
                    let tile_y0 = ty * th;
                    let copy_x0 = x.max(tile_x0);
                    let copy_y0 = y.max(tile_y0);
                    let copy_x1 = (x + w).min(tile_x0 + tw).min(ifd.width);
                    let copy_y1 = (y + h).min(tile_y0 + th).min(ifd.height);
                    if !exact_full_tile && (copy_x1 <= copy_x0 || copy_y1 <= copy_y0) {
                        continue;
                    }
                    let idx = (ty * tiles_x + tx) as usize;
                    let (off, count) = if idx < ifd.offsets.len() && idx < ifd.byte_counts.len() {
                        (ifd.offsets[idx], ifd.byte_counts[idx])
                    } else {
                        (0, 0)
                    };
                    if off == 0 || count == 0 {
                        continue;
                    }
                    if off.saturating_add(count) > self.file_len {
                        return Err(format!("TIFF tile out of bounds: off={off} count={count}"));
                    }
                    reqs.push(BlockReq {
                        block_idx: idx,
                        off,
                        count,
                        bx: tx,
                        by: ty,
                        block_w: tw as usize,
                        block_h: th as usize,
                    });
                }
            }
            if reqs.is_empty() {
                return Ok(dst);
            }
            let chunks = coalesce_blocks(&mut reqs);
            let chunk_bufs = self.read_coalesced_chunks(&chunks, background)?;

            if exact_full_tile {
                let req = &reqs[0];
                let rel = (req.off - chunks[0].start_off) as usize;
                let comp = &chunk_bufs[0][rel..rel + req.count as usize];
                self.decompress_block_into(
                    ifd,
                    req.block_idx,
                    comp,
                    req.block_w,
                    req.block_h,
                    samples,
                    &mut dst,
                )?;
                return Ok(dst);
            }

            let tile_stride = (tw as usize) * px_bytes;
            let expected_tile_bytes = (tw as usize) * (th as usize) * px_bytes;
            let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(reqs.len());
            for (ci, chunk) in chunks.iter().enumerate() {
                for ri in chunk.block_range.clone() {
                    tasks.push((ci, ri));
                }
            }
            let sync_dst = SyncMutBytes::new(&mut dst);
            let decode_one = |&(ci, ri): &(usize, usize)| -> Result<(), String> {
                let chunk = &chunks[ci];
                let req = &reqs[ri];
                let rel = (req.off - chunk.start_off) as usize;
                let comp = &chunk_bufs[ci][rel..rel + req.count as usize];
                let tile_x0 = req.bx * tw;
                let tile_y0 = req.by * th;
                let copy_x0 = x.max(tile_x0);
                let copy_y0 = y.max(tile_y0);
                let copy_x1 = (x + w).min(tile_x0 + tw).min(ifd.width);
                let copy_y1 = (y + h).min(tile_y0 + th).min(ifd.height);
                let cw_bytes = ((copy_x1 - copy_x0) as usize) * px_bytes;
                let src_x = ((copy_x0 - tile_x0) as usize) * px_bytes;
                let dst_x = ((copy_x0 - x) as usize) * px_bytes;

                if zero_copy_raw && comp.len() >= expected_tile_bytes {
                    for ry in copy_y0..copy_y1 {
                        let s_off = ((ry - tile_y0) as usize) * tile_stride + src_x;
                        let d_off = ((ry - y) as usize) * dst_stride + dst_x;
                        unsafe {
                            sync_dst.write_disjoint(d_off, &comp[s_off..s_off + cw_bytes]);
                        }
                    }
                } else {
                    self.decompress_block_tls_with(
                        ifd,
                        req.block_idx,
                        comp,
                        req.block_w,
                        req.block_h,
                        samples,
                        |tile| {
                            for ry in copy_y0..copy_y1 {
                                let s_off = ((ry - tile_y0) as usize) * tile_stride + src_x;
                                let d_off = ((ry - y) as usize) * dst_stride + dst_x;
                                unsafe {
                                    sync_dst.write_disjoint(d_off, &tile[s_off..s_off + cw_bytes]);
                                }
                            }
                        },
                    )?;
                }
                Ok(())
            };
            if tasks.len() > 1 {
                tasks.par_iter().try_for_each(decode_one)?;
            } else {
                tasks.iter().try_for_each(decode_one)?;
            }
        } else {
            let rps = ifd.rows_per_strip.max(1);
            let s0 = y / rps;
            let s1 = (y + h - 1) / rps;
            let strip_stride = (ifd.width as usize) * px_bytes;
            let copy_x0 = x;
            let copy_x1 = (x + w).min(ifd.width);
            if copy_x1 <= copy_x0 {
                return Ok(dst);
            }
            let cw_bytes = ((copy_x1 - copy_x0) as usize) * px_bytes;
            let src_x = (copy_x0 as usize) * px_bytes;

            let mut reqs: Vec<BlockReq> = Vec::with_capacity((s1 - s0 + 1) as usize);
            for s in s0..=s1 {
                let sy0 = s * rps;
                let sh = rps.min(ifd.height.saturating_sub(sy0));
                if sh == 0 {
                    continue;
                }
                let copy_y0 = y.max(sy0);
                let copy_y1 = (y + h).min(sy0 + sh);
                if copy_y1 <= copy_y0 {
                    continue;
                }
                let idx = s as usize;
                let (off, count) = if idx < ifd.offsets.len() && idx < ifd.byte_counts.len() {
                    (ifd.offsets[idx], ifd.byte_counts[idx])
                } else {
                    (0, 0)
                };
                if off == 0 || count == 0 {
                    continue;
                }
                if off.saturating_add(count) > self.file_len {
                    return Err(format!("TIFF strip out of bounds: off={off} count={count}"));
                }
                reqs.push(BlockReq {
                    block_idx: idx,
                    off,
                    count,
                    bx: 0,
                    by: s,
                    block_w: ifd.width as usize,
                    block_h: sh as usize,
                });
            }
            if reqs.is_empty() {
                return Ok(dst);
            }
            let chunks = coalesce_blocks(&mut reqs);
            let chunk_bufs = self.read_coalesced_chunks(&chunks, background)?;
            let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(reqs.len());
            for (ci, chunk) in chunks.iter().enumerate() {
                for ri in chunk.block_range.clone() {
                    tasks.push((ci, ri));
                }
            }
            let sync_dst = SyncMutBytes::new(&mut dst);
            let decode_one = |&(ci, ri): &(usize, usize)| -> Result<(), String> {
                let chunk = &chunks[ci];
                let req = &reqs[ri];
                let rel = (req.off - chunk.start_off) as usize;
                let comp = &chunk_bufs[ci][rel..rel + req.count as usize];
                let sy0 = req.by * rps;
                let sh = req.block_h as u32;
                let copy_y0 = y.max(sy0);
                let copy_y1 = (y + h).min(sy0 + sh);
                let expected_strip_bytes = req.block_w * req.block_h * px_bytes;

                if zero_copy_raw && comp.len() >= expected_strip_bytes {
                    for ry in copy_y0..copy_y1 {
                        let s_off = ((ry - sy0) as usize) * strip_stride + src_x;
                        let d_off = ((ry - y) as usize) * dst_stride;
                        unsafe {
                            sync_dst.write_disjoint(d_off, &comp[s_off..s_off + cw_bytes]);
                        }
                    }
                } else {
                    self.decompress_block_tls_with(
                        ifd,
                        req.block_idx,
                        comp,
                        req.block_w,
                        req.block_h,
                        samples,
                        |strip| {
                            for ry in copy_y0..copy_y1 {
                                let s_off = ((ry - sy0) as usize) * strip_stride + src_x;
                                let d_off = ((ry - y) as usize) * dst_stride;
                                unsafe {
                                    sync_dst.write_disjoint(d_off, &strip[s_off..s_off + cw_bytes]);
                                }
                            }
                        },
                    )?;
                }
                Ok(())
            };
            if tasks.len() > 1 {
                tasks.par_iter().try_for_each(decode_one)?;
            } else {
                tasks.iter().try_for_each(decode_one)?;
            }
        }
        Ok(dst)
    }

    /// Pure RAM-only composite of `(x, y, w, h)` at pyramid `level` into `(dst_w, dst_h)` ARGB pixels.
    /// Returns `Ok(true)` on 100% cache hit, `Ok(false)` immediately if ANY tile/channel is missing
    /// (zero disk/SMB I/O, zero decompression).
    #[allow(clippy::too_many_arguments)]
    pub fn composite_tile_region_cached(
        &self,
        handle_id: u64,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        ch_indices: &[u32],
        mins: &[f32],
        maxs: &[f32],
        colors: &[u32],
        invert: bool,
        gamma: f32,
        dst_w: u32,
        dst_h: u32,
        out: &mut [u32],
    ) -> Result<bool, String> {
        match self.composite_tile_region_inner(
            handle_id,
            level,
            x,
            y,
            w,
            h,
            z,
            t,
            ch_indices,
            mins,
            maxs,
            colors,
            invert,
            gamma,
            dst_w,
            dst_h,
            out,
            true,
        ) {
            Ok(()) => Ok(true),
            Err(CompositeTileError::CacheMiss) => Ok(false),
            Err(CompositeTileError::Error(msg)) => Err(msg),
        }
    }

    /// Background pre-warmer: coalesces and decodes missing `(tile, ch)` planes in
    /// `[tx0..=tx1, ty0..=ty1]` at pyramid `level` straight into `TILE_RAM` + local NVMe
    /// `cache/tiles/` via `bg_io_pool()` + global Rayon. Yields immediately if foreground is busy.
    /// Returns the number of newly loaded `(tile, channel)` planes.
    #[allow(clippy::too_many_arguments)]
    pub fn warm_tiles_region(
        &self,
        handle_id: u64,
        level: usize,
        tx0: u32,
        ty0: u32,
        tx1: u32,
        ty1: u32,
        z: u32,
        t: u32,
        ch_indices: &[u32],
    ) -> Result<usize, String> {
        crate::init_rayon_once();
        if crate::cache::is_foreground_busy() || ch_indices.is_empty() {
            return Ok(0);
        }
        let lvl = self
            .levels
            .get(level)
            .ok_or_else(|| format!("Invalid pyramid level {level}"))?;
        if level == self.preferred_overview_level() {
            let _ = self.get_or_load_overview_bg(handle_id, z, t);
            return Ok(0);
        }
        let tw = lvl.meta.tile_width.max(1);
        let th = lvl.meta.tile_height.max(1);
        let tiles_x = lvl.meta.width.div_ceil(tw);
        let tiles_y = lvl.meta.height.div_ceil(th);
        if tiles_x == 0 || tiles_y == 0 {
            return Ok(0);
        }
        let tx0 = tx0.min(tiles_x - 1);
        let ty0 = ty0.min(tiles_y - 1);
        let tx1 = tx1.min(tiles_x - 1);
        let ty1 = ty1.min(tiles_y - 1);
        if tx0 > tx1 || ty0 > ty1 {
            return Ok(0);
        }

        let mut unique_ch: Vec<u32> = Vec::with_capacity(ch_indices.len());
        for &c in ch_indices {
            if c < self.meta.size_c && !unique_ch.contains(&c) {
                unique_ch.push(c);
            }
        }
        if unique_ch.is_empty() {
            return Ok(0);
        }

        // Single-lock probe of TILE_RAM across the rectangle
        let mut missing_specs: Vec<(u32, u32, u32, u32, Vec<u32>)> = Vec::new();
        {
            let guard = tile_ram().lock();
            for ty in ty0..=ty1 {
                let tile_y0 = ty * th;
                let expected_h = lvl.meta.height.saturating_sub(tile_y0).min(th);
                for tx in tx0..=tx1 {
                    let tile_x0 = tx * tw;
                    let expected_w = lvl.meta.width.saturating_sub(tile_x0).min(tw);
                    let key = TileCacheKey {
                        handle_id,
                        level: level as u32,
                        tx,
                        ty,
                        z,
                        t,
                    };
                    let mut missing = Vec::new();
                    if let Some((_, arc)) = guard.map.get(&key) {
                        if arc.width >= expected_w && arc.height >= expected_h {
                            for &c in &unique_ch {
                                if arc.channels.get(c as usize).and_then(|o| o.as_ref()).is_none() {
                                    missing.push(c);
                                }
                            }
                        } else {
                            missing.extend_from_slice(&unique_ch);
                        }
                    } else {
                        missing.extend_from_slice(&unique_ch);
                    }
                    if !missing.is_empty() {
                        missing_specs.push((tx, ty, expected_w, expected_h, missing));
                    }
                }
            }
        }
        if missing_specs.is_empty() || crate::cache::is_foreground_busy() {
            return Ok(0);
        }

        let bps = self.meta.bytes_per_sample as usize;
        let ptype = self.meta.pixel_type_code;
        let size_c = self.meta.size_c;
        let file_id = self.file_identity_hash();
        let mut loaded_planes = 0usize;

        // Phase 1: Parallel NVMe cache/tiles/ probe before touching SMB
        let disk_results: Vec<(u32, u32, u32, u32, u32, Vec<(u32, Arc<Vec<u8>>)>, Vec<u32>)> =
            missing_specs
                .into_par_iter()
                .map(|(tx, ty, ew, eh, missing)| {
                    if crate::cache::is_foreground_busy() {
                        return (tx, ty, ew, eh, ptype, Vec::new(), Vec::new());
                    }
                    let mut got = Vec::new();
                    let mut rem = Vec::new();
                    if let Some(dp) =
                        crate::cache::tile_cache_path(&file_id, level as u32, tx, ty, z, t)
                    {
                        if let Some(mut dt) = crate::cache::load_tile_disk(&dp, &missing) {
                            let compat = dt.pixel_type_code == ptype
                                || (ptype == PIXEL_FLOAT32 && dt.pixel_type_code == PIXEL_FLOAT16);
                            if dt.width == ew && dt.height == eh && compat {
                                for &c in &missing {
                                    if let Some(p) = dt.channels.remove(&c) {
                                        got.push((c, Arc::new(p)));
                                    } else {
                                        rem.push(c);
                                    }
                                }
                                let (store_pt, store_got) = if dt.pixel_type_code == PIXEL_FLOAT32 {
                                    pack_tile_channels_for_ram(PIXEL_FLOAT32, got)
                                } else {
                                    (dt.pixel_type_code, got)
                                };
                                return (tx, ty, ew, eh, store_pt, store_got, rem);
                            }
                        }
                    }
                    (tx, ty, ew, eh, ptype, got, missing)
                })
                .collect();

        let mut smb_specs: Vec<(u32, u32, u32, u32, Vec<u32>)> = Vec::new();
        for (tx, ty, ew, eh, store_pt, got, rem) in disk_results {
            if !got.is_empty() {
                loaded_planes += got.len();
                let key = TileCacheKey {
                    handle_id,
                    level: level as u32,
                    tx,
                    ty,
                    z,
                    t,
                };
                merge_tile_ram(key, ew, eh, store_pt, size_c, got);
            }
            if !rem.is_empty() {
                smb_specs.push((tx, ty, ew, eh, rem));
            }
        }

        if smb_specs.is_empty() || crate::cache::is_foreground_busy() {
            return Ok(loaded_planes);
        }

        // Phase 2: Coalesced background SMB read on bg_io_pool() + parallel Rayon decode
        let use_direct_tiled = lvl.channels_per_ifd == 1
            && lvl
                .planes
                .get(self.plane_index(z, unique_ch[0], t))
                .is_some_and(|ifd| ifd.is_tiled && ifd.tile_width == tw && ifd.tile_height == th);

        if use_direct_tiled {
            struct BgBlock {
                spec_idx: usize,
                ch: u32,
                plane_idx: usize,
                block_idx: usize,
                off: u64,
                count: u64,
            }
            let mut per_spec: Vec<Vec<(u32, u32, Arc<Vec<u8>>)>> =
                (0..smb_specs.len()).map(|_| Vec::new()).collect();
            let mut io_reqs: Vec<BgBlock> = Vec::new();
            for (si, &(tx, ty, ew, eh, ref missing)) in smb_specs.iter().enumerate() {
                let target_pt = if ptype == PIXEL_FLOAT32 { PIXEL_FLOAT16 } else { ptype };
                let target_bps = tile_plane_bps(target_pt, self.meta.bytes_per_sample) as usize;
                let target_bytes = (ew as usize) * (eh as usize) * target_bps;
                for &c in missing {
                    let p_idx = self.plane_index(z, c, t);
                    let Some(ifd) = lvl.planes.get(p_idx) else {
                        continue;
                    };
                    let b_idx = (ty * ifd.width.div_ceil(tw) + tx) as usize;
                    let (off, count) =
                        if b_idx < ifd.offsets.len() && b_idx < ifd.byte_counts.len() {
                            (ifd.offsets[b_idx], ifd.byte_counts[b_idx])
                        } else {
                            (0, 0)
                        };
                    if off == 0 || count == 0 {
                        per_spec[si].push((c, target_pt, Arc::new(vec![0u8; target_bytes])));
                        continue;
                    }
                    if off.saturating_add(count) <= self.file_len {
                        io_reqs.push(BgBlock {
                            spec_idx: si,
                            ch: c,
                            plane_idx: p_idx,
                            block_idx: b_idx,
                            off,
                            count,
                        });
                    }
                }
            }
            if !io_reqs.is_empty() && !crate::cache::is_foreground_busy() {
                io_reqs.sort_by_key(|r| r.off);
                let mut chunks: Vec<CoalescedChunk> = Vec::with_capacity(io_reqs.len().min(32));
                for (i, r) in io_reqs.iter().enumerate() {
                    let r_end = r.off.saturating_add(r.count);
                    if let Some(last) = chunks.last_mut() {
                        let merged_end = last.end_off.max(r_end);
                        if r.off <= last.end_off.saturating_add(COALESCE_MAX_GAP)
                            && merged_end.saturating_sub(last.start_off) <= COALESCE_MAX_CHUNK
                        {
                            last.end_off = merged_end;
                            last.block_range.end = i + 1;
                            continue;
                        }
                    }
                    chunks.push(CoalescedChunk {
                        start_off: r.off,
                        end_off: r_end,
                        block_range: i..i + 1,
                    });
                }
                let chunk_bufs = self.read_coalesced_chunks(&chunks, true)?;
                let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(io_reqs.len());
                for (ci, chunk) in chunks.iter().enumerate() {
                    for ri in chunk.block_range.clone() {
                        tasks.push((ci, ri));
                    }
                }
                let decoded: Vec<(usize, u32, u32, Arc<Vec<u8>>)> = tasks
                    .par_iter()
                    .map(|&(ci, ri)| -> Result<(usize, u32, u32, Arc<Vec<u8>>), String> {
                        let chunk = &chunks[ci];
                        let req = &io_reqs[ri];
                        let ifd = &lvl.planes[req.plane_idx];
                        let rel = (req.off - chunk.start_off) as usize;
                        let comp = &chunk_bufs[ci][rel..rel + req.count as usize];
                        let (_, _, ew, eh, _) = smb_specs[req.spec_idx];
                        let mut res: Option<(u32, Arc<Vec<u8>>)> = None;
                        self.decompress_block_tls_with(
                            ifd,
                            req.block_idx,
                            comp,
                            tw as usize,
                            th as usize,
                            1,
                            |raw_tile| {
                                res = Some(crop_and_pack_direct_plane(
                                    raw_tile, tw, th, ew, eh, bps, ptype,
                                ));
                            },
                        )?;
                        let (plane_pt, arc) = res.unwrap();
                        Ok((req.spec_idx, req.ch, plane_pt, arc))
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                for (si, c, plane_pt, arc) in decoded {
                    per_spec[si].push((c, plane_pt, arc));
                }
            }
            for (si, (tx, ty, ew, eh, _)) in smb_specs.into_iter().enumerate() {
                let planes = std::mem::take(&mut per_spec[si]);
                if planes.is_empty() {
                    continue;
                }
                loaded_planes += planes.len();
                let key = TileCacheKey {
                    handle_id,
                    level: level as u32,
                    tx,
                    ty,
                    z,
                    t,
                };
                let (store_pt, store_planes) = unify_decoded_tile_channels(ptype, planes);
                let merged = merge_tile_ram(key, ew, eh, store_pt, size_c, store_planes);
                if let Some(dp) =
                    crate::cache::tile_cache_path(&file_id, level as u32, tx, ty, z, t)
                {
                    if merged.width == ew && merged.height == eh {
                        let to_save: Vec<(u32, Arc<Vec<u8>>)> = merged
                            .channels
                            .iter()
                            .enumerate()
                            .filter_map(|(ci, opt)| opt.as_ref().map(|a| (ci as u32, Arc::clone(a))))
                            .collect();
                        crate::cache::save_tile_disk_async(
                            dp,
                            ew,
                            eh,
                            merged.pixel_type_code,
                            tile_plane_bps(merged.pixel_type_code, self.meta.bytes_per_sample),
                            size_c,
                            to_save,
                        );
                    }
                }
            }
        } else {
            // Fallback for chunky/stripped TIFFs: warm tiles via read_raw_tile(background=true)
            for (tx, ty, _, _, _) in smb_specs {
                if crate::cache::is_foreground_busy() {
                    break;
                }
                if self
                    .read_raw_tile_arcs(handle_id, level, tx, ty, z, t, &unique_ch, true)
                    .is_ok()
                {
                    loaded_planes += unique_ch.len();
                }
            }
        }
        Ok(loaded_planes)
    }

    /// Composite a region `(x, y, w, h)` at pyramid `level` into `(dst_w, dst_h)` ARGB pixels
    /// backed by the off-heap decoded tile plane cache (`TILE_RAM`).
    /// Decodes ONLY requested `ch_indices` on cache miss (skipping unused channels completely!).
    #[allow(clippy::too_many_arguments)]
    pub fn composite_tile_region(
        &self,
        handle_id: u64,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        ch_indices: &[u32],
        mins: &[f32],
        maxs: &[f32],
        colors: &[u32],
        invert: bool,
        gamma: f32,
        dst_w: u32,
        dst_h: u32,
        out: &mut [u32],
    ) -> Result<(), String> {
        self.composite_tile_region_inner(
            handle_id,
            level,
            x,
            y,
            w,
            h,
            z,
            t,
            ch_indices,
            mins,
            maxs,
            colors,
            invert,
            gamma,
            dst_w,
            dst_h,
            out,
            false,
        )
        .map_err(|e| match e {
            CompositeTileError::CacheMiss => "tile cache miss".to_string(),
            CompositeTileError::Error(msg) => msg,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn composite_tile_region_inner(
        &self,
        handle_id: u64,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        ch_indices: &[u32],
        mins: &[f32],
        maxs: &[f32],
        colors: &[u32],
        invert: bool,
        gamma: f32,
        dst_w: u32,
        dst_h: u32,
        out: &mut [u32],
        cache_only: bool,
    ) -> Result<(), CompositeTileError> {
        let lvl = self
            .levels
            .get(level)
            .ok_or_else(|| CompositeTileError::Error(format!("Invalid pyramid level {level}")))?;
        if z >= self.meta.size_z || t >= self.meta.size_t {
            return Err(CompositeTileError::Error(format!("z={z}/t={t} out of range")));
        }
        let n_out = (dst_w as usize) * (dst_h as usize);
        if out.len() < n_out {
            return Err(CompositeTileError::Error("output buffer too small".into()));
        }
        let out = &mut out[..n_out];
        let bg = if invert { 0xFFFFFFFF } else { 0xFF000000 };
        if ch_indices.is_empty() || w == 0 || h == 0 || dst_w == 0 || dst_h == 0 {
            out.fill(bg);
            return Ok(());
        }
        for &c in ch_indices {
            if c >= self.meta.size_c {
                return Err(CompositeTileError::Error(format!(
                    "channel index {c} out of bounds ({})",
                    self.meta.size_c
                )));
            }
        }

        if x >= lvl.meta.width || y >= lvl.meta.height {
            out.fill(bg);
            return Ok(());
        }

        // Fast hit: ANY full OR sub-region request at preferred_overview_level() hits OVERVIEW_RAM / .qpov!
        // Avoids SMB tile reads AND keeps overview-level tiles from polluting TILE_RAM (reserved for Level 0/1).
        let ov_lvl = self.preferred_overview_level();
        if level == ov_lvl {
            let ov_opt = crate::cache::get_overview_ram(handle_id, z, t).or_else(|| {
                if !cache_only && ov_lvl > 0 {
                    self.get_or_load_overview(handle_id, z, t).ok()
                } else {
                    None
                }
            });
            if let Some(ov) = ov_opt {
                if ov.width == lvl.meta.width && ov.height == lvl.meta.height {
                    return crate::compositor::composite_overview_subregion(
                        &ov, x, y, w, h, ch_indices, mins, maxs, colors, invert, gamma, dst_w,
                        dst_h, out,
                    )
                    .map_err(CompositeTileError::Error);
                }
            }
        }

        let tw = lvl.meta.tile_width.max(1);
        let th = lvl.meta.tile_height.max(1);
        let valid_x1 = x.saturating_add(w).min(lvl.meta.width);
        let valid_y1 = y.saturating_add(h).min(lvl.meta.height);
        let tx0 = x / tw;
        let ty0 = y / th;
        let tx1 = (valid_x1 - 1) / tw;
        let ty1 = (valid_y1 - 1) / th;
        let grid_w = (tx1 - tx0 + 1) as usize;
        let grid_h = (ty1 - ty0 + 1) as usize;
        let n_grid = grid_w * grid_h;

        // Deduplicate requested channel indices while preserving order
        let mut unique_ch: Vec<u32> = Vec::with_capacity(ch_indices.len());
        for &c in ch_indices {
            if !unique_ch.contains(&c) {
                unique_ch.push(c);
            }
        }

        // Single batched lock acquisition to probe off-heap TILE_RAM across all overlapping tiles!
        let mut cached_tiles: Vec<Option<Arc<DecodedTilePlanes>>> = Vec::with_capacity(n_grid);
        let mut missing_specs: Vec<(usize, u32, u32, Vec<u32>)> = Vec::new();
        {
            let mut guard = tile_ram().lock();
            guard.tick += 1;
            let tk = guard.tick;
            for gy in 0..grid_h {
                let ty = ty0 + gy as u32;
                let tile_y0 = ty * th;
                let expected_h = lvl.meta.height.saturating_sub(tile_y0).min(th);
                for gx in 0..grid_w {
                    let tx = tx0 + gx as u32;
                    let tile_x0 = tx * tw;
                    let expected_w = lvl.meta.width.saturating_sub(tile_x0).min(tw);
                    let key = TileCacheKey {
                        handle_id,
                        level: level as u32,
                        tx,
                        ty,
                        z,
                        t,
                    };
                    let existing = if let Some((last_tick, arc)) = guard.map.get_mut(&key) {
                        if arc.width >= expected_w && arc.height >= expected_h {
                            *last_tick = tk;
                            Some(Arc::clone(arc))
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let mut missing = Vec::new();
                    if let Some(ref tile) = existing {
                        for &c in &unique_ch {
                            if tile.channels.get(c as usize).and_then(|o| o.as_ref()).is_none() {
                                missing.push(c);
                            }
                        }
                    } else {
                        missing.extend_from_slice(&unique_ch);
                    }
                    let grid_idx = gy * grid_w + gx;
                    if !missing.is_empty() {
                        if cache_only {
                            return Err(CompositeTileError::CacheMiss);
                        }
                        missing_specs.push((grid_idx, tx, ty, missing));
                    }
                    cached_tiles.push(existing);
                }
            }
        }

        // Decode ONLY missing (tile, channel) pairs: check local NVMe cache/tiles/ first,
        // then coalesce remaining SMB reads via io_pool -> global Rayon pool.
        if !missing_specs.is_empty() {
            debug_assert!(!cache_only);
            let bps = self.meta.bytes_per_sample as usize;
            let ptype = self.meta.pixel_type_code;
            let size_c = self.meta.size_c;
            let file_id = self.file_identity_hash();

            // Phase 0: Parallel NVMe cache/tiles/ probe before touching SMB
            let disk_hits: Vec<(usize, u32, u32, u32, u32, u32, Vec<(u32, Arc<Vec<u8>>)>, Vec<u32>)> =
                missing_specs
                    .into_par_iter()
                    .map(|(grid_idx, tx, ty, missing)| {
                        let ew = lvl.meta.width.saturating_sub(tx * tw).min(tw);
                        let eh = lvl.meta.height.saturating_sub(ty * th).min(th);
                        if let Some(dp) =
                            crate::cache::tile_cache_path(&file_id, level as u32, tx, ty, z, t)
                        {
                            if let Some(mut dt) = crate::cache::load_tile_disk(&dp, &missing) {
                                let compat = dt.pixel_type_code == ptype
                                    || (ptype == PIXEL_FLOAT32
                                        && dt.pixel_type_code == PIXEL_FLOAT16);
                                if dt.width == ew && dt.height == eh && compat {
                                    let mut got = Vec::new();
                                    let mut rem = Vec::new();
                                    for &c in &missing {
                                        if let Some(p) = dt.channels.remove(&c) {
                                            got.push((c, Arc::new(p)));
                                        } else {
                                            rem.push(c);
                                        }
                                    }
                                    let (store_pt, store_got) =
                                        if dt.pixel_type_code == PIXEL_FLOAT32 {
                                            pack_tile_channels_for_ram(PIXEL_FLOAT32, got)
                                        } else {
                                            (dt.pixel_type_code, got)
                                        };
                                    return (grid_idx, tx, ty, ew, eh, store_pt, store_got, rem);
                                }
                            }
                        }
                        (grid_idx, tx, ty, ew, eh, ptype, Vec::new(), missing)
                    })
                    .collect();

            let mut missing_specs: Vec<(usize, u32, u32, Vec<u32>)> = Vec::new();
            for (grid_idx, tx, ty, ew, eh, store_pt, got, rem) in disk_hits {
                if !got.is_empty() {
                    let key = TileCacheKey {
                        handle_id,
                        level: level as u32,
                        tx,
                        ty,
                        z,
                        t,
                    };
                    let updated = merge_tile_ram(key, ew, eh, store_pt, size_c, got);
                    cached_tiles[grid_idx] = Some(updated);
                }
                if !rem.is_empty() {
                    missing_specs.push((grid_idx, tx, ty, rem));
                }
            }

            if !missing_specs.is_empty() {
            let use_direct_tiled = lvl.channels_per_ifd == 1
                && lvl
                    .planes
                    .get(self.plane_index(z, unique_ch[0], t))
                    .is_some_and(|ifd| ifd.is_tiled && ifd.tile_width == tw && ifd.tile_height == th);
            let p0_idx = self.plane_index(z, 0, t);
            let use_chunky_tiled = lvl.channels_per_ifd > 1
                && lvl.planes.get(p0_idx).is_some_and(|ifd| {
                    ifd.is_tiled
                        && ifd.tile_width == tw
                        && ifd.tile_height == th
                        && ifd.planar_config == 1
                        && (ifd.samples_per_pixel as u32) >= size_c
                });

            if use_direct_tiled {
                // Fast batched tiled OME-TIFF path: coalesce all missing (tile, ch) SMB reads on io_pool,
                // then decompress all planes directly into owned Vec<u8> buffers on the global Rayon pool!
                struct MissingTileBlock {
                    spec_idx: usize,
                    ch: u32,
                    plane_idx: usize,
                    block_idx: usize,
                    off: u64,
                    count: u64,
                }

                // Preserve existing edge-tile dimensions if already present in TILE_RAM so merging
                // newly requested channels retains previously cached channels cleanly.
                let spec_dims: Vec<(u32, u32)> = missing_specs
                    .iter()
                    .map(|&(grid_idx, _, _, _)| {
                        if let Some(ref ex) = cached_tiles[grid_idx] {
                            (ex.width, ex.height)
                        } else {
                            (tw, th)
                        }
                    })
                    .collect();

                let mut per_spec_decoded: Vec<Vec<(u32, u32, Arc<Vec<u8>>)>> =
                    (0..missing_specs.len()).map(|_| Vec::new()).collect();
                let mut io_reqs: Vec<MissingTileBlock> = Vec::new();

                for (si, &(_, tx, ty, ref missing)) in missing_specs.iter().enumerate() {
                    let (target_w, target_h) = spec_dims[si];
                    let target_pt = if ptype == PIXEL_FLOAT32 { PIXEL_FLOAT16 } else { ptype };
                    let target_bps = tile_plane_bps(target_pt, self.meta.bytes_per_sample) as usize;
                    let target_bytes = (target_w as usize) * (target_h as usize) * target_bps;
                    for &c in missing {
                        let p_idx = self.plane_index(z, c, t);
                        let ifd = lvl.planes.get(p_idx).ok_or_else(|| {
                            CompositeTileError::Error(format!("Plane index {p_idx} out of range"))
                        })?;
                        let tiles_x = ifd.width.div_ceil(tw);
                        let b_idx = (ty * tiles_x + tx) as usize;
                        let (off, count) =
                            if b_idx < ifd.offsets.len() && b_idx < ifd.byte_counts.len() {
                                (ifd.offsets[b_idx], ifd.byte_counts[b_idx])
                            } else {
                                (0, 0)
                            };
                        if off == 0 || count == 0 {
                            per_spec_decoded[si].push((c, target_pt, Arc::new(vec![0u8; target_bytes])));
                            continue;
                        }
                        if off.saturating_add(count) > self.file_len {
                            return Err(CompositeTileError::Error(format!(
                                "TIFF tile out of bounds: off={off} count={count}"
                            )));
                        }
                        io_reqs.push(MissingTileBlock {
                            spec_idx: si,
                            ch: c,
                            plane_idx: p_idx,
                            block_idx: b_idx,
                            off,
                            count,
                        });
                    }
                }

                if !io_reqs.is_empty() {
                    io_reqs.sort_by_key(|r| r.off);
                    let mut chunks: Vec<CoalescedChunk> = Vec::with_capacity(io_reqs.len().min(32));
                    for (i, r) in io_reqs.iter().enumerate() {
                        let r_end = r.off.saturating_add(r.count);
                        if let Some(last) = chunks.last_mut() {
                            let merged_end = last.end_off.max(r_end);
                            if r.off <= last.end_off.saturating_add(COALESCE_MAX_GAP)
                                && merged_end.saturating_sub(last.start_off) <= COALESCE_MAX_CHUNK
                            {
                                last.end_off = merged_end;
                                last.block_range.end = i + 1;
                                continue;
                            }
                        }
                        chunks.push(CoalescedChunk {
                            start_off: r.off,
                            end_off: r_end,
                            block_range: i..i + 1,
                        });
                    }

                    // Phase 1: Foreground SMB I/O on io_pool()
                    let chunk_bufs = self
                        .read_coalesced_chunks(&chunks, false)
                        .map_err(CompositeTileError::Error)?;

                    let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(io_reqs.len());
                    for (ci, chunk) in chunks.iter().enumerate() {
                        for ri in chunk.block_range.clone() {
                            tasks.push((ci, ri));
                        }
                    }

                    // Phase 2: Parallel decompression into DECODE_TLS + parallel F32->F16 pack (zero 1 MiB F32 heap burst!)
                    let decode_one =
                        |&(ci, ri): &(usize, usize)| -> Result<(usize, u32, u32, Arc<Vec<u8>>), String> {
                            let chunk = &chunks[ci];
                            let req = &io_reqs[ri];
                            let ifd = &lvl.planes[req.plane_idx];
                            let rel = (req.off - chunk.start_off) as usize;
                            let comp = &chunk_bufs[ci][rel..rel + req.count as usize];
                            let (target_w, target_h) = spec_dims[req.spec_idx];
                            let mut res: Option<(u32, Arc<Vec<u8>>)> = None;
                            self.decompress_block_tls_with(
                                ifd,
                                req.block_idx,
                                comp,
                                tw as usize,
                                th as usize,
                                1,
                                |raw_tile| {
                                    res = Some(crop_and_pack_direct_plane(
                                        raw_tile, tw, th, target_w, target_h, bps, ptype,
                                    ));
                                },
                            )?;
                            let (plane_pt, arc) = res.unwrap();
                            Ok((req.spec_idx, req.ch, plane_pt, arc))
                        };

                    let decoded: Vec<(usize, u32, u32, Arc<Vec<u8>>)> = if tasks.len() > 1 {
                        tasks
                            .par_iter()
                            .map(decode_one)
                            .collect::<Result<Vec<_>, String>>()
                            .map_err(CompositeTileError::Error)?
                    } else {
                        tasks
                            .iter()
                            .map(decode_one)
                            .collect::<Result<Vec<_>, String>>()
                            .map_err(CompositeTileError::Error)?
                    };

                    for (si, c, plane_pt, plane_arc) in decoded {
                        per_spec_decoded[si].push((c, plane_pt, plane_arc));
                    }
                }

                for (si, (grid_idx, tx, ty, _)) in missing_specs.into_iter().enumerate() {
                    let (target_w, target_h) = spec_dims[si];
                    let key = TileCacheKey {
                        handle_id,
                        level: level as u32,
                        tx,
                        ty,
                        z,
                        t,
                    };
                    let (store_pt, store_planes) =
                        unify_decoded_tile_channels(ptype, std::mem::take(&mut per_spec_decoded[si]));
                    let updated = merge_tile_ram(
                        key,
                        target_w,
                        target_h,
                        store_pt,
                        size_c,
                        store_planes,
                    );
                    let ew = lvl.meta.width.saturating_sub(tx * tw).min(tw);
                    let eh = lvl.meta.height.saturating_sub(ty * th).min(th);
                    if updated.width == ew && updated.height == eh {
                        if let Some(dp) =
                            crate::cache::tile_cache_path(&file_id, level as u32, tx, ty, z, t)
                        {
                            let to_save: Vec<(u32, Arc<Vec<u8>>)> = updated
                                .channels
                                .iter()
                                .enumerate()
                                .filter_map(|(ci, opt)| {
                                    opt.as_ref().map(|a| (ci as u32, Arc::clone(a)))
                                })
                                .collect();
                            crate::cache::save_tile_disk_async(
                                dp,
                                ew,
                                eh,
                                updated.pixel_type_code,
                                tile_plane_bps(updated.pixel_type_code, self.meta.bytes_per_sample),
                                size_c,
                                to_save,
                            );
                        }
                    }
                    cached_tiles[grid_idx] = Some(updated);
                }
            } else if use_chunky_tiled {
                // Fast batched chunky (planar=1) tiled IFD path: coalesce ALL missing tiles across
                // the viewport into ONE parallel io_pool() read, then decompress + endian-swap +
                // single-pass deinterleave ALL tiles in parallel on the global Rayon pool!
                struct MissingChunkyTile {
                    spec_idx: usize,
                    block_idx: usize,
                    off: u64,
                    count: u64,
                    target_w: u32,
                    target_h: u32,
                }

                let ifd = &lvl.planes[p0_idx];
                let spp = ifd.samples_per_pixel as usize;
                let nc = size_c as usize;
                let tiles_x = ifd.width.div_ceil(tw);
                let expected_tile_bytes = (tw as usize) * (th as usize) * spp * bps;
                let raw_uncompressed = ifd.compression == 1 && ifd.predictor <= 1;
                let raw_swap_endian = self.needs_endian_swap(bps);

                let mut spec_dims: Vec<(u32, u32)> = Vec::with_capacity(missing_specs.len());
                let mut per_spec_decoded: Vec<Vec<(u32, Arc<Vec<u8>>)>> =
                    (0..missing_specs.len()).map(|_| Vec::new()).collect();
                let mut io_reqs: Vec<MissingChunkyTile> = Vec::with_capacity(missing_specs.len());

                for (si, &(_, tx, ty, _)) in missing_specs.iter().enumerate() {
                    let tile_x0 = tx * tw;
                    let tile_y0 = ty * th;
                    let target_w = (lvl.meta.width - tile_x0).min(tw);
                    let target_h = (lvl.meta.height - tile_y0).min(th);
                    spec_dims.push((target_w, target_h));
                    let target_plane_bytes = (target_w as usize) * (target_h as usize) * bps;

                    let b_idx = (ty * tiles_x + tx) as usize;
                    let (off, count) =
                        if b_idx < ifd.offsets.len() && b_idx < ifd.byte_counts.len() {
                            (ifd.offsets[b_idx], ifd.byte_counts[b_idx])
                        } else {
                            (0, 0)
                        };
                    if off == 0 || count == 0 {
                        let mut zeros = Vec::with_capacity(nc);
                        for c in 0..size_c {
                            zeros.push((c, Arc::new(vec![0u8; target_plane_bytes])));
                        }
                        per_spec_decoded[si] = zeros;
                        continue;
                    }
                    if off.saturating_add(count) > self.file_len {
                        return Err(CompositeTileError::Error(format!(
                            "TIFF tile out of bounds: off={off} count={count}"
                        )));
                    }
                    io_reqs.push(MissingChunkyTile {
                        spec_idx: si,
                        block_idx: b_idx,
                        off,
                        count,
                        target_w,
                        target_h,
                    });
                }

                if !io_reqs.is_empty() {
                    io_reqs.sort_by_key(|r| r.off);
                    let mut chunks: Vec<CoalescedChunk> = Vec::with_capacity(io_reqs.len().min(32));
                    for (i, r) in io_reqs.iter().enumerate() {
                        let r_end = r.off.saturating_add(r.count);
                        if let Some(last) = chunks.last_mut() {
                            let merged_end = last.end_off.max(r_end);
                            if r.off <= last.end_off.saturating_add(COALESCE_MAX_GAP)
                                && merged_end.saturating_sub(last.start_off) <= COALESCE_MAX_CHUNK
                            {
                                last.end_off = merged_end;
                                last.block_range.end = i + 1;
                                continue;
                            }
                        }
                        chunks.push(CoalescedChunk {
                            start_off: r.off,
                            end_off: r_end,
                            block_range: i..i + 1,
                        });
                    }

                    // Phase 1: Foreground SMB I/O on io_pool()
                    let chunk_bufs = self
                        .read_coalesced_chunks(&chunks, false)
                        .map_err(CompositeTileError::Error)?;

                    let mut tasks: Vec<(usize, usize)> = Vec::with_capacity(io_reqs.len());
                    for (ci, chunk) in chunks.iter().enumerate() {
                        for ri in chunk.block_range.clone() {
                            tasks.push((ci, ri));
                        }
                    }

                    // Phase 2: Parallel decompression + fused endian-swap + single-pass deinterleave
                    let decode_one = |&(ci, ri): &(usize, usize)| -> Result<(usize, Vec<(u32, Arc<Vec<u8>>)>), String> {
                        let chunk = &chunks[ci];
                        let req = &io_reqs[ri];
                        let rel = (req.off - chunk.start_off) as usize;
                        let comp = &chunk_bufs[ci][rel..rel + req.count as usize];
                        if raw_uncompressed && comp.len() >= expected_tile_bytes {
                            let pairs = deinterleave_chunky_tile_to_planes(
                                comp,
                                tw as usize,
                                req.target_w as usize,
                                req.target_h as usize,
                                spp,
                                nc,
                                bps,
                                raw_swap_endian,
                            );
                            return Ok((req.spec_idx, pairs));
                        }
                        let mut out_pairs = Vec::new();
                        self.decompress_block_tls_maybe_swap_with(
                            ifd,
                            req.block_idx,
                            comp,
                            tw as usize,
                            th as usize,
                            spp,
                            true,
                            |raw_tile, deferred_swap| {
                                out_pairs = deinterleave_chunky_tile_to_planes(
                                    raw_tile,
                                    tw as usize,
                                    req.target_w as usize,
                                    req.target_h as usize,
                                    spp,
                                    nc,
                                    bps,
                                    deferred_swap,
                                );
                            },
                        )?;
                        Ok((req.spec_idx, out_pairs))
                    };

                    let decoded: Vec<(usize, Vec<(u32, Arc<Vec<u8>>)>)> = if tasks.len() > 1 {
                        tasks
                            .par_iter()
                            .map(decode_one)
                            .collect::<Result<Vec<_>, String>>()
                            .map_err(CompositeTileError::Error)?
                    } else {
                        tasks
                            .iter()
                            .map(decode_one)
                            .collect::<Result<Vec<_>, String>>()
                            .map_err(CompositeTileError::Error)?
                    };

                    for (si, pairs) in decoded {
                        per_spec_decoded[si] = pairs;
                    }
                }

                for (si, (grid_idx, tx, ty, _)) in missing_specs.into_iter().enumerate() {
                    let (target_w, target_h) = spec_dims[si];
                    let key = TileCacheKey {
                        handle_id,
                        level: level as u32,
                        tx,
                        ty,
                        z,
                        t,
                    };
                    let (store_pt, store_planes) =
                        pack_tile_channels_for_ram(ptype, std::mem::take(&mut per_spec_decoded[si]));
                    let updated = merge_tile_ram(
                        key,
                        target_w,
                        target_h,
                        store_pt,
                        size_c,
                        store_planes,
                    );
                    let ew = lvl.meta.width.saturating_sub(tx * tw).min(tw);
                    let eh = lvl.meta.height.saturating_sub(ty * th).min(th);
                    if updated.width == ew && updated.height == eh {
                        if let Some(dp) =
                            crate::cache::tile_cache_path(&file_id, level as u32, tx, ty, z, t)
                        {
                            let to_save: Vec<(u32, Arc<Vec<u8>>)> = updated
                                .channels
                                .iter()
                                .enumerate()
                                .filter_map(|(ci, opt)| {
                                    opt.as_ref().map(|a| (ci as u32, Arc::clone(a)))
                                })
                                .collect();
                            crate::cache::save_tile_disk_async(
                                dp,
                                ew,
                                eh,
                                updated.pixel_type_code,
                                tile_plane_bps(updated.pixel_type_code, self.meta.bytes_per_sample),
                                size_c,
                                to_save,
                            );
                        }
                    }
                    cached_tiles[grid_idx] = Some(updated);
                }
            } else {
                // General fallback for stripped or planar-in-IFD multi-sample IFDs
                for (grid_idx, tx, ty, missing) in missing_specs {
                    let tile_x0 = tx * tw;
                    let tile_y0 = ty * th;
                    let tile_w = (lvl.meta.width - tile_x0).min(tw);
                    let tile_h = (lvl.meta.height - tile_y0).min(th);
                    let fetch_ch: Vec<u32> = if lvl.channels_per_ifd > 1 {
                        (0..size_c).collect()
                    } else {
                        missing
                    };
                    let plane_bytes = (tile_w as usize) * (tile_h as usize) * bps;
                    let mut raw = vec![0u8; plane_bytes * fetch_ch.len()];
                    self.read_level_region(
                        level, tile_x0, tile_y0, tile_w, tile_h, z, t, &fetch_ch, &mut raw,
                    )
                    .map_err(CompositeTileError::Error)?;
                    let mut decoded_pairs = Vec::with_capacity(fetch_ch.len());
                    for (ci, &c) in fetch_ch.iter().enumerate() {
                        let slice = raw[ci * plane_bytes..(ci + 1) * plane_bytes].to_vec();
                        decoded_pairs.push((c, Arc::new(slice)));
                    }
                    let key = TileCacheKey {
                        handle_id,
                        level: level as u32,
                        tx,
                        ty,
                        z,
                        t,
                    };
                    let (store_pt, store_planes) =
                        pack_tile_channels_for_ram(ptype, decoded_pairs);
                    let updated = merge_tile_ram(
                        key,
                        tile_w,
                        tile_h,
                        store_pt,
                        size_c,
                        store_planes,
                    );
                    cached_tiles[grid_idx] = Some(updated);
                }
            }
            }
        }

        // Ultra-fast single exact full-tile 1:1 path: zero heap allocations for <= 64 channels!
        if n_grid == 1 && dst_w == w && dst_h == h {
            let tile = cached_tiles[0]
                .as_ref()
                .ok_or_else(|| CompositeTileError::Error("missing cached tile".to_string()))?;
            let tile_x0 = tx0 * tw;
            let tile_y0 = ty0 * th;
            let valid_w = (lvl.meta.width - tile_x0).min(tile.width);
            let valid_h = (lvl.meta.height - tile_y0).min(tile.height);
            if x == tile_x0
                && y == tile_y0
                && w == tile.width
                && h == tile.height
                && valid_w == tile.width
                && valid_h == tile.height
            {
                let mut stack_slices: [&[u8]; 64] = [&[][..]; 64];
                if ch_indices.len() <= 64 {
                    for (i, &c) in ch_indices.iter().enumerate() {
                        stack_slices[i] = tile.channels[c as usize]
                            .as_deref()
                            .ok_or_else(|| {
                                CompositeTileError::Error(format!("missing decoded channel {c}"))
                            })?
                            .as_slice();
                    }
                    return crate::compositor::composite_planar_bytes_1to1(
                        &stack_slices[..ch_indices.len()],
                        tile.pixel_type_code,
                        n_out,
                        mins,
                        maxs,
                        colors,
                        invert,
                        gamma,
                        out,
                    )
                    .map_err(CompositeTileError::Error);
                } else {
                    let mut heap_slices: Vec<&[u8]> = Vec::with_capacity(ch_indices.len());
                    for &c in ch_indices {
                        heap_slices.push(
                            tile.channels[c as usize]
                                .as_deref()
                                .ok_or_else(|| {
                                    CompositeTileError::Error(format!(
                                        "missing decoded channel {c}"
                                    ))
                                })?
                                .as_slice(),
                        );
                    }
                    return crate::compositor::composite_planar_bytes_1to1(
                        &heap_slices,
                        tile.pixel_type_code,
                        n_out,
                        mins,
                        maxs,
                        colors,
                        invert,
                        gamma,
                        out,
                    )
                    .map_err(CompositeTileError::Error);
                }
            }
        }

        // Build borrowed TileGridEntry views pointing straight into off-heap TILE_RAM
        let mut grid_entries: Vec<crate::compositor::TileGridEntry<'_>> =
            Vec::with_capacity(n_grid);
        for gy in 0..grid_h {
            let ty = ty0 + gy as u32;
            for gx in 0..grid_w {
                let tx = tx0 + gx as u32;
                let tile = cached_tiles[gy * grid_w + gx]
                    .as_ref()
                    .ok_or_else(|| CompositeTileError::Error("missing cached tile".to_string()))?;
                let tile_x0 = tx * tw;
                let tile_y0 = ty * th;
                let valid_w = (lvl.meta.width - tile_x0).min(tile.width);
                let valid_h = (lvl.meta.height - tile_y0).min(tile.height);
                let mut ch_planes: Vec<&[u8]> = Vec::with_capacity(ch_indices.len());
                for &c in ch_indices {
                    ch_planes.push(
                        tile.channels[c as usize]
                            .as_deref()
                            .ok_or_else(|| {
                                CompositeTileError::Error(format!("missing decoded channel {c}"))
                            })?
                            .as_slice(),
                    );
                }
                grid_entries.push(crate::compositor::TileGridEntry {
                    tile_x0,
                    tile_y0,
                    tile_w: tile.width,
                    tile_h: tile.height,
                    valid_w,
                    valid_h,
                    pixel_type_code: tile.pixel_type_code,
                    channel_planes: ch_planes,
                });
            }
        }

        if dst_w == w && dst_h == h {
            if valid_x1 < x.saturating_add(w) || valid_y1 < y.saturating_add(h) {
                out.fill(bg);
            }
            crate::compositor::composite_tile_grid_1to1(
                &grid_entries,
                x,
                y,
                w,
                h,
                self.meta.pixel_type_code,
                mins,
                maxs,
                colors,
                invert,
                gamma,
                out,
            )
            .map_err(CompositeTileError::Error)
        } else {
            crate::compositor::composite_tile_grid_resampled(
                &grid_entries,
                tx0,
                ty0,
                grid_w,
                grid_h,
                tw,
                th,
                lvl.meta.width,
                lvl.meta.height,
                x,
                y,
                w,
                h,
                self.meta.pixel_type_code,
                mins,
                maxs,
                colors,
                invert,
                gamma,
                dst_w,
                dst_h,
                out,
            )
            .map_err(CompositeTileError::Error)
        }
    }

    /// Return the preferred overview pyramid level index (highest level <= 1M px, or lowest pyramid level).
    pub fn preferred_overview_level(&self) -> usize {
        let mut level = self.levels.len() - 1;
        let max_pixels = 1024u64 * 1024u64;
        for i in (0..self.levels.len().saturating_sub(1)).rev() {
            let l = &self.levels[i].meta;
            if (l.width as u64) * (l.height as u64) <= max_pixels {
                level = i;
            }
        }
        level
    }

    /// Get (or load via off-heap RAM cache -> local NVMe cache -> TIFF decode) the overview planes + stats.
    /// Single-flight per `(handle_id, z, t)` guarantees concurrent FX + prefetch threads never decode
    /// the same overview over SMB twice, and guards against giant single-level TIFFs (> 4M px).
    pub fn get_or_load_overview(
        &self,
        handle_id: u64,
        z: u32,
        t: u32,
    ) -> Result<Arc<crate::cache::OverviewData>, String> {
        self.get_or_load_overview_inner(handle_id, z, t, false, true)
    }

    /// Background variant of `get_or_load_overview` that routes SMB reads through the dedicated
    /// 2-thread `bg_io_pool()` and yields between chunks when foreground interaction is active.
    pub fn get_or_load_overview_bg(
        &self,
        handle_id: u64,
        z: u32,
        t: u32,
    ) -> Result<Arc<crate::cache::OverviewData>, String> {
        self.get_or_load_overview_inner(handle_id, z, t, true, true)
    }

    /// Background overview loader that never inserts into `OVERVIEW_RAM` (so thumbnail generation
    /// for closed slides can never evict the active slide's overview from memory). Uses a fresh
    /// handle ID so concurrent uncached loads for different files never contend on one single-flight lock.
    pub fn load_overview_uncached_bg(
        &self,
        z: u32,
        t: u32,
    ) -> Result<Arc<crate::cache::OverviewData>, String> {
        let temp_id = next_tiff_handle_id();
        self.get_or_load_overview_inner(temp_id, z, t, true, false)
    }

    fn get_or_load_overview_inner(
        &self,
        handle_id: u64,
        z: u32,
        t: u32,
        background: bool,
        cache_in_ram: bool,
    ) -> Result<Arc<crate::cache::OverviewData>, String> {
        let level = self.preferred_overview_level();
        let lvl = &self.levels[level];
        let w = lvl.meta.width;
        let h = lvl.meta.height;
        let pixels = (w as u64).saturating_mul(h as u64);
        let est_bytes = pixels
            .saturating_mul(self.meta.size_c as u64)
            .saturating_mul(self.meta.bytes_per_sample as u64);
        if pixels > MAX_OVERVIEW_PIXELS || est_bytes > crate::cache::ram_cap_bytes() as u64 {
            return Err("lowest level too large for overview cache".into());
        }

        if cache_in_ram {
            if let Some(hit) = crate::cache::get_overview_ram(handle_id, z, t) {
                return Ok(hit);
            }
        }

        // Single-flight deduplication per (handle_id, z, t)
        let flight_key = (handle_id, z, t);
        let key_lock = {
            let mut map = overview_inflight().lock();
            Arc::clone(map.entry(flight_key).or_insert_with(|| Arc::new(Mutex::new(()))))
        };
        let _flight_guard = key_lock.lock();
        struct InflightCleanup<'a> {
            key: (u64, u32, u32),
            arc: &'a Arc<Mutex<()>>,
        }
        impl Drop for InflightCleanup<'_> {
            fn drop(&mut self) {
                let mut map = overview_inflight().lock();
                if let Some(existing) = map.get(&self.key) {
                    if Arc::ptr_eq(existing, self.arc) && Arc::strong_count(existing) == 2 {
                        map.remove(&self.key);
                    }
                }
            }
        }
        let _cleanup = InflightCleanup {
            key: flight_key,
            arc: &key_lock,
        };

        // Re-check RAM cache after acquiring single-flight lock (another thread may have populated it!)
        if cache_in_ram {
            if let Some(hit) = crate::cache::get_overview_ram(handle_id, z, t) {
                return Ok(hit);
            }
        }

        let disk_path = crate::cache::overview_cache_path(
            &self.path,
            self.file_len,
            self.mtime_nanos,
            self.series,
            z,
            t,
        );
        if let Some(ref dp) = disk_path {
            if let Some(loaded) = crate::cache::load_overview_disk(dp) {
                let arc = Arc::new(loaded);
                if cache_in_ram {
                    crate::cache::put_overview_ram(handle_id, z, t, Arc::clone(&arc));
                }
                return Ok(arc);
            }
        }

        let bps = self.meta.bytes_per_sample as usize;
        let nc = self.meta.size_c as usize;
        let channels: Vec<u32> = (0..nc as u32).collect();
        let plane_bytes = (w as usize) * (h as usize) * bps;
        let mut buf = vec![0u8; plane_bytes * nc];
        self.read_level_region_inner(level, 0, 0, w, h, z, t, &channels, &mut buf, background)?;

        let ptype = self.meta.pixel_type_code;
        let stats: Vec<ChannelStatsJson> = (0..nc)
            .into_par_iter()
            .map(|c| {
                let slice = &buf[c * plane_bytes..(c + 1) * plane_bytes];
                compute_single_channel_stats(slice, ptype, 0.01)
            })
            .collect();
        let stats_json = serde_json::to_string(&stats).unwrap_or_else(|_| "[]".into());

        // Pack large FLOAT32 overviews (>= 8 MiB) into PIXEL_FLOAT16 after lossless stats computation:
        // cuts OVERVIEW_RAM, .qpov disk cache, HTTP overview-raw payload, and WebGL2 GPU VRAM by 2.0×!
        let (ov_pt, ov_bps, ov_planes) = if ptype == PIXEL_FLOAT32 && buf.len() >= 8 * 1024 * 1024 {
            let can_pack = (0..nc).into_par_iter().all(|c| {
                let slice = &buf[c * plane_bytes..(c + 1) * plane_bytes];
                let Ok(fp) = bytemuck::try_cast_slice::<u8, f32>(slice) else {
                    return false;
                };
                let mut max_abs = 0.0f32;
                for &v in fp {
                    let a = v.abs();
                    if !a.is_finite() || a > 60_000.0 {
                        return false;
                    }
                    if a > max_abs {
                        max_abs = a;
                    }
                }
                max_abs == 0.0 || max_abs >= 2e-4
            });
            if can_pack {
                let f16_plane_bytes = (w as usize) * (h as usize) * 2;
                let mut combined = vec![0u8; f16_plane_bytes * nc];
                combined
                    .par_chunks_mut(f16_plane_bytes)
                    .enumerate()
                    .for_each(|(c, dst_bytes)| {
                        let src_bytes = &buf[c * plane_bytes..(c + 1) * plane_bytes];
                        let src_f32 = bytemuck::cast_slice::<u8, f32>(src_bytes);
                        let dst_u16 = bytemuck::cast_slice_mut::<u8, u16>(dst_bytes);
                        pack_f32_to_f16_slice(src_f32, dst_u16);
                    });
                drop(buf);
                (PIXEL_FLOAT16, 2u32, combined)
            } else {
                (ptype, self.meta.bytes_per_sample, buf)
            }
        } else {
            (ptype, self.meta.bytes_per_sample, buf)
        };

        let arc = Arc::new(crate::cache::OverviewData {
            level,
            width: w,
            height: h,
            size_c: self.meta.size_c,
            pixel_type_code: ov_pt,
            bytes_per_sample: ov_bps,
            is_rgb: self.meta.is_rgb,
            planes: ov_planes,
            stats,
            stats_json,
        });
        if cache_in_ram {
            crate::cache::put_overview_ram(handle_id, z, t, Arc::clone(&arc));
        }
        if let Some(dp) = disk_path {
            crate::cache::save_overview_disk_async(dp, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Compute min/max/percentiles (and 1024-bin histograms) for all channels using the cached overview.
    /// When `saturation != 0.01`, derives the requested saturation range directly from the existing
    /// 1024-bin `ov.stats` histograms in `< 0.05 ms` instead of rescanning all pixels!
    pub fn compute_channel_stats(
        &self,
        handle_id: u64,
        z: u32,
        t: u32,
        saturation: f64,
    ) -> Result<Vec<ChannelStatsJson>, String> {
        let ov = self.get_or_load_overview(handle_id, z, t)?;
        if (saturation - 0.01).abs() < 1e-4 {
            return Ok(ov.stats.clone());
        }
        let stats: Vec<ChannelStatsJson> = ov
            .stats
            .iter()
            .map(|st| {
                let (display_min, display_max) =
                    display_range_from_histogram(st.min, st.max, &st.counts, saturation);
                ChannelStatsJson {
                    min: st.min,
                    max: st.max,
                    display_min,
                    display_max,
                    n_bins: st.n_bins,
                    counts: st.counts.clone(),
                }
            })
            .collect();
        Ok(stats)
    }

    #[inline]
    pub fn meta(&self) -> &TiffMetaJson {
        &self.meta
    }

    #[inline]
    pub fn path(&self) -> &str {
        &self.path
    }

    #[inline]
    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    #[inline]
    pub fn mtime_nanos(&self) -> u128 {
        self.mtime_nanos
    }

    #[inline]
    pub fn series(&self) -> usize {
        self.series
    }

    /// 128-bit identity hash of `(path, file_len, mtime_nanos, series)` for local NVMe caches.
    pub fn file_identity_hash(&self) -> String {
        file_identity_hash_for(&self.path, self.file_len, self.mtime_nanos, self.series)
    }

    #[inline]
    pub fn level_count(&self) -> usize {
        self.levels.len()
    }

    /// Return `(tiles_x, tiles_y)` grid dimensions for pyramid `level`.
    pub fn tiles_grid(&self, level: usize) -> Option<(u32, u32)> {
        let lvl = self.levels.get(level)?;
        let tw = lvl.meta.tile_width.max(1);
        let th = lvl.meta.tile_height.max(1);
        Some((lvl.meta.width.div_ceil(tw), lvl.meta.height.div_ceil(th)))
    }

    /// Zero-copy version of `read_raw_tile`: returns `Arc<Vec<u8>>` planes borrowed straight from
    /// `TILE_RAM` without cloning full tiles on cache hits.
    #[allow(clippy::too_many_arguments)]
    pub fn read_raw_tile_arcs(
        &self,
        handle_id: u64,
        level: usize,
        tx: u32,
        ty: u32,
        z: u32,
        t: u32,
        channels: &[u32],
        background: bool,
    ) -> Result<RawTileArcs, String> {
        crate::init_rayon_once();
        let lvl = self
            .levels
            .get(level)
            .ok_or_else(|| format!("Invalid pyramid level {level}"))?;
        if z >= self.meta.size_z || t >= self.meta.size_t {
            return Err(format!("z={z}/t={t} out of range"));
        }
        if channels.is_empty() {
            return Err("channels list must not be empty".into());
        }
        for &c in channels {
            if c >= self.meta.size_c {
                return Err(format!("channel index {c} out of bounds ({})", self.meta.size_c));
            }
        }
        let tw = lvl.meta.tile_width.max(1);
        let th = lvl.meta.tile_height.max(1);
        let tile_x0 = tx.saturating_mul(tw);
        let tile_y0 = ty.saturating_mul(th);
        if tile_x0 >= lvl.meta.width || tile_y0 >= lvl.meta.height {
            return Err(format!("tile ({tx},{ty}) out of bounds for level {level}"));
        }
        let actual_w = lvl.meta.width.saturating_sub(tile_x0).min(tw);
        let actual_h = lvl.meta.height.saturating_sub(tile_y0).min(th);
        let bps = self.meta.bytes_per_sample as usize;
        let plane_bytes = (actual_w as usize) * (actual_h as usize) * bps;

        // 1. Overview RAM fast path when level == preferred_overview_level()
        let ov_lvl = self.preferred_overview_level();
        if level == ov_lvl {
            let ov_res = if background {
                self.get_or_load_overview_bg(handle_id, z, t)
            } else {
                self.get_or_load_overview(handle_id, z, t)
            };
            if let Ok(ov) = ov_res {
                if ov.width == lvl.meta.width
                    && ov.height == lvl.meta.height
                    && ov.pixel_type_code == self.meta.pixel_type_code
                {
                    let ov_plane_bytes = (ov.width as usize) * (ov.height as usize) * bps;
                    let src_stride = (ov.width as usize) * bps;
                    let dst_stride = (actual_w as usize) * bps;
                    let mut planes = Vec::with_capacity(channels.len());
                    for &c in channels {
                        let src_plane = &ov.planes[(c as usize) * ov_plane_bytes..(c as usize + 1) * ov_plane_bytes];
                        if tile_x0 == 0 && tile_y0 == 0 && actual_w == ov.width && actual_h == ov.height {
                            planes.push(Arc::new(src_plane.to_vec()));
                        } else {
                            let mut dst = vec![0u8; plane_bytes];
                            for row in 0..actual_h as usize {
                                let s_off = ((tile_y0 as usize) + row) * src_stride + (tile_x0 as usize) * bps;
                                let d_off = row * dst_stride;
                                dst[d_off..d_off + dst_stride].copy_from_slice(&src_plane[s_off..s_off + dst_stride]);
                            }
                            planes.push(Arc::new(dst));
                        }
                    }
                    return Ok(RawTileArcs {
                        width: actual_w,
                        height: actual_h,
                        pixel_type_code: self.meta.pixel_type_code,
                        bytes_per_sample: self.meta.bytes_per_sample,
                        is_rgb: self.meta.is_rgb,
                        planes,
                        cache_source: TileCacheSource::OverviewRam,
                    });
                }
            }
        }

        let mut unique_ch: Vec<u32> = Vec::with_capacity(channels.len());
        for &c in channels {
            if !unique_ch.contains(&c) {
                unique_ch.push(c);
            }
        }

        let key = TileCacheKey {
            handle_id,
            level: level as u32,
            tx,
            ty,
            z,
            t,
        };

        let crop_arc = |arc: &Arc<Vec<u8>>, cw: u32, ch: u32| -> Arc<Vec<u8>> {
            if cw == actual_w && ch == actual_h && arc.len() == plane_bytes {
                return Arc::clone(arc);
            }
            let src_stride = (cw as usize) * bps;
            let dst_stride = (actual_w as usize) * bps;
            let mut dst = vec![0u8; plane_bytes];
            for row in 0..actual_h as usize {
                let s_off = row * src_stride;
                let d_off = row * dst_stride;
                if s_off + dst_stride <= arc.len() {
                    dst[d_off..d_off + dst_stride].copy_from_slice(&arc[s_off..s_off + dst_stride]);
                }
            }
            Arc::new(dst)
        };

        // 2. Check TILE_RAM (exact lossless pixel_type_code match only — never return F16-rounded raw F32!)
        let mut found: HashMap<u32, Arc<Vec<u8>>> = HashMap::with_capacity(unique_ch.len());
        let mut missing: Vec<u32> = Vec::new();
        if let Some(tile) = get_tile_ram(key) {
            if tile.width >= actual_w
                && tile.height >= actual_h
                && tile.pixel_type_code == self.meta.pixel_type_code
            {
                for &c in &unique_ch {
                    if let Some(ref arc_plane) = tile.channels.get(c as usize).and_then(|o| o.as_ref()) {
                        found.insert(c, crop_arc(arc_plane, tile.width, tile.height));
                    } else {
                        missing.push(c);
                    }
                }
            } else {
                missing.extend_from_slice(&unique_ch);
            }
        } else {
            missing.extend_from_slice(&unique_ch);
        }

        if missing.is_empty() {
            let planes = channels.iter().map(|c| Arc::clone(&found[c])).collect();
            return Ok(RawTileArcs {
                width: actual_w,
                height: actual_h,
                pixel_type_code: self.meta.pixel_type_code,
                bytes_per_sample: self.meta.bytes_per_sample,
                is_rgb: self.meta.is_rgb,
                planes,
                cache_source: TileCacheSource::TileRam,
            });
        }

        // 3. Check local NVMe compressed tile cache (`cache/tiles/`) BEFORE hitting SMB (exact lossless match only)
        let file_id = self.file_identity_hash();
        let disk_path = crate::cache::tile_cache_path(&file_id, level as u32, tx, ty, z, t);
        let mut still_missing = Vec::new();
        let mut disk_loaded_for_ram: Vec<(u32, Arc<Vec<u8>>)> = Vec::new();
        if let Some(ref dp) = disk_path {
            if let Some(mut disk_tile) = crate::cache::load_tile_disk(dp, &missing) {
                if disk_tile.width == actual_w
                    && disk_tile.height == actual_h
                    && disk_tile.pixel_type_code == self.meta.pixel_type_code
                {
                    for &c in &missing {
                        if let Some(plane) = disk_tile.channels.remove(&c) {
                            let arc = Arc::new(plane);
                            found.insert(c, Arc::clone(&arc));
                            disk_loaded_for_ram.push((c, arc));
                        } else {
                            still_missing.push(c);
                        }
                    }
                } else {
                    still_missing.extend_from_slice(&missing);
                }
            } else {
                still_missing.extend_from_slice(&missing);
            }
        } else {
            still_missing.extend_from_slice(&missing);
        }

        if !disk_loaded_for_ram.is_empty() {
            merge_tile_ram(
                key,
                actual_w,
                actual_h,
                self.meta.pixel_type_code,
                self.meta.size_c,
                disk_loaded_for_ram,
            );
        }

        if still_missing.is_empty() {
            let planes = channels.iter().map(|c| Arc::clone(&found[c])).collect();
            return Ok(RawTileArcs {
                width: actual_w,
                height: actual_h,
                pixel_type_code: self.meta.pixel_type_code,
                bytes_per_sample: self.meta.bytes_per_sample,
                is_rgb: self.meta.is_rgb,
                planes,
                cache_source: TileCacheSource::DiskTileCache,
            });
        }

        // 4. Read remaining missing channels from TIFF / SMB via io_pool (or bg_io_pool)
        let mut buf = vec![0u8; plane_bytes * still_missing.len()];
        self.read_level_region_inner(
            level,
            tile_x0,
            tile_y0,
            actual_w,
            actual_h,
            z,
            t,
            &still_missing,
            &mut buf,
            background,
        )?;

        let mut new_ram_planes: Vec<(u32, Arc<Vec<u8>>)> = Vec::with_capacity(still_missing.len());
        for (i, &c) in still_missing.iter().enumerate() {
            let plane = buf[i * plane_bytes..(i + 1) * plane_bytes].to_vec();
            let arc = Arc::new(plane);
            found.insert(c, Arc::clone(&arc));
            new_ram_planes.push((c, arc));
        }

        let merged = merge_tile_ram(
            key,
            actual_w,
            actual_h,
            self.meta.pixel_type_code,
            self.meta.size_c,
            new_ram_planes.clone(),
        );

        if let Some(dp) = disk_path {
            let to_save: Vec<(u32, Arc<Vec<u8>>)> =
                if merged.width == actual_w
                    && merged.height == actual_h
                    && merged.pixel_type_code == self.meta.pixel_type_code
                {
                    merged
                        .channels
                        .iter()
                        .enumerate()
                        .filter_map(|(ci, opt)| opt.as_ref().map(|a| (ci as u32, Arc::clone(a))))
                        .collect()
                } else {
                    new_ram_planes
                };
            crate::cache::save_tile_disk_async(
                dp,
                actual_w,
                actual_h,
                self.meta.pixel_type_code,
                self.meta.bytes_per_sample,
                self.meta.size_c,
                to_save,
            );
        }

        let planes = channels.iter().map(|c| Arc::clone(&found[c])).collect();
        Ok(RawTileArcs {
            width: actual_w,
            height: actual_h,
            pixel_type_code: self.meta.pixel_type_code,
            bytes_per_sample: self.meta.bytes_per_sample,
            is_rgb: self.meta.is_rgb,
            planes,
            cache_source: TileCacheSource::SmbRead,
        })
    }

    /// Read a single pyramid tile `(level, tx, ty, z, t)` for `channels` as contiguous planar native bytes.
    #[allow(clippy::too_many_arguments)]
    pub fn read_raw_tile(
        &self,
        handle_id: u64,
        level: usize,
        tx: u32,
        ty: u32,
        z: u32,
        t: u32,
        channels: &[u32],
        background: bool,
    ) -> Result<RawTileResult, String> {
        let r = self.read_raw_tile_arcs(handle_id, level, tx, ty, z, t, channels, background)?;
        Ok(RawTileResult {
            width: r.width,
            height: r.height,
            pixel_type_code: r.pixel_type_code,
            bytes_per_sample: r.bytes_per_sample,
            is_rgb: r.is_rgb,
            planes: r.planes.into_iter().map(|a| (*a).clone()).collect(),
            cache_source: r.cache_source,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TileCacheSource {
    OverviewRam,
    TileRam,
    DiskTileCache,
    SmbRead,
}

impl TileCacheSource {
    pub fn as_header_str(self) -> &'static str {
        match self {
            TileCacheSource::OverviewRam => "overview-ram",
            TileCacheSource::TileRam => "tile-ram",
            TileCacheSource::DiskTileCache => "disk-nvme",
            TileCacheSource::SmbRead => "smb",
        }
    }
}

pub struct RawTileResult {
    pub width: u32,
    pub height: u32,
    pub pixel_type_code: u32,
    pub bytes_per_sample: u32,
    pub is_rgb: bool,
    pub planes: Vec<Vec<u8>>,
    pub cache_source: TileCacheSource,
}

pub struct RawTileArcs {
    pub width: u32,
    pub height: u32,
    pub pixel_type_code: u32,
    pub bytes_per_sample: u32,
    pub is_rgb: bool,
    pub planes: Vec<Arc<Vec<u8>>>,
    pub cache_source: TileCacheSource,
}

/// Convert `0xAARRGGBB` (`u32`) pixels into little-endian RGBA byte order (`0xAABBGGRR`) in place,
/// using Rayon parallelism for large buffers (zero extra allocation).
pub fn argb_to_rgba_in_place(buf: &mut [u32]) {
    #[inline(always)]
    fn swizzle(px: u32) -> u32 {
        (px & 0xFF00_FF00) | ((px & 0x00FF_0000) >> 16) | ((px & 0x0000_00FF) << 16)
    }
    if buf.len() >= 65_536 {
        buf.par_chunks_mut(65_536).for_each(|chunk| {
            for px in chunk.iter_mut() {
                *px = swizzle(*px);
            }
        });
    } else {
        for px in buf.iter_mut() {
            *px = swizzle(*px);
        }
    }
}

const TLS_SCRATCH_MAX_RETAIN: usize = 2 * 1024 * 1024; // Retain up to 2 MiB per worker thread

struct DecodeTls {
    deflate: Decompress,
    raw_buf: Vec<u8>,
    tile_buf: Vec<u8>,
}

thread_local! {
    static DECODE_TLS: std::cell::RefCell<DecodeTls> = std::cell::RefCell::new(DecodeTls {
        deflate: Decompress::new(true),
        raw_buf: Vec::new(),
        tile_buf: Vec::new(),
    });
}

#[inline]
fn trim_tls_buf(buf: &mut Vec<u8>) {
    if buf.capacity() > TLS_SCRATCH_MAX_RETAIN {
        *buf = Vec::new();
    }
}

fn inflate_into(dec: &mut Decompress, compressed: &[u8], dst: &mut [u8]) -> Result<usize, String> {
    dec.reset(true);
    let mut in_pos = 0usize;
    let mut out_pos = 0usize;
    while out_pos < dst.len() {
        let prev_in = dec.total_in();
        let prev_out = dec.total_out();
        let status = dec
            .decompress(&compressed[in_pos..], &mut dst[out_pos..], FlushDecompress::None)
            .map_err(|e| format!("deflate: {e}"))?;
        in_pos = dec.total_in() as usize;
        out_pos = dec.total_out() as usize;
        match status {
            Status::StreamEnd => return Ok(out_pos),
            Status::Ok => {
                if dec.total_in() == prev_in && dec.total_out() == prev_out {
                    break;
                }
            }
            Status::BufError => {
                if out_pos >= dst.len() {
                    return Ok(out_pos);
                }
                if in_pos >= compressed.len() {
                    let st2 = dec
                        .decompress(&[], &mut dst[out_pos..], FlushDecompress::Finish)
                        .map_err(|e| format!("deflate: {e}"))?;
                    out_pos = dec.total_out() as usize;
                    if matches!(st2, Status::StreamEnd) || out_pos > prev_out as usize {
                        return Ok(out_pos);
                    }
                    return Err("deflate: unexpected EOF".into());
                }
                if dec.total_in() == prev_in && dec.total_out() == prev_out {
                    return Err("deflate: stalled with BufError".into());
                }
            }
        }
    }
    Ok(out_pos)
}

fn decompress_raw_into(
    deflate: &mut Decompress,
    ifd: &Ifd,
    block_idx: usize,
    compressed: &[u8],
    dst: &mut [u8],
) -> Result<(), String> {
    let expected_len = dst.len();
    match ifd.compression {
        1 => {
            let n = compressed.len().min(expected_len);
            dst[..n].copy_from_slice(&compressed[..n]);
            if n < expected_len {
                dst[n..].fill(0);
            }
        }
        8 | 32946 => {
            let n = inflate_into(deflate, compressed, dst)?;
            if n < expected_len {
                dst[n..].fill(0);
            }
        }
        5 => {
            // Libtiff-compatible LZW decoding directly into `dst` (zero intermediate Vec alloc).
            let mut dec = weezl::decode::Configuration::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                .with_yield_on_full_buffer(true)
                .build();
            let mut in_pos = 0usize;
            let mut out_pos = 0usize;
            while out_pos < expected_len && in_pos < compressed.len() {
                let res = dec.decode_bytes(&compressed[in_pos..], &mut dst[out_pos..]);
                in_pos += res.consumed_in;
                out_pos += res.consumed_out;
                match res.status {
                    Ok(weezl::LzwStatus::Done) | Ok(weezl::LzwStatus::NoProgress) => break,
                    Ok(weezl::LzwStatus::Ok) => {
                        if res.consumed_in == 0 && res.consumed_out == 0 {
                            break;
                        }
                    }
                    Err(e) => {
                        if out_pos >= expected_len {
                            break;
                        }
                        return Err(format!(
                            "lzw: {e} (block={block_idx}, in={in_pos}/{}, out={out_pos}/{expected_len})",
                            compressed.len()
                        ));
                    }
                }
            }
            if out_pos < expected_len {
                dst[out_pos..].fill(0);
            }
        }
        50000 => match zstd::bulk::decompress_to_buffer(compressed, dst) {
            Ok(n) => {
                if n < expected_len {
                    dst[n..].fill(0);
                }
            }
            Err(_) => {
                let dec = zstd::bulk::decompress(compressed, expected_len.max(1024 * 1024))
                    .map_err(|e| format!("zstd: {e}"))?;
                let n = dec.len().min(expected_len);
                dst[..n].copy_from_slice(&dec[..n]);
                if n < expected_len {
                    dst[n..].fill(0);
                }
            }
        },
        32773 => {
            let n = decode_packbits_into(compressed, dst);
            if n < expected_len {
                dst[n..].fill(0);
            }
        }
        7 => {
            let dec = if let Some(ref tables) = ifd.jpeg_tables {
                if tables.len() >= 4 && compressed.len() >= 2 {
                    let mut merged = Vec::with_capacity(tables.len() + compressed.len());
                    merged.extend_from_slice(&tables[..tables.len() - 2]); // strip EOI
                    merged.extend_from_slice(&compressed[2..]); // strip SOI
                    let mut decoder = zune_jpeg::JpegDecoder::new(merged);
                    decoder.decode().map_err(|e| format!("jpeg: {e:?}"))?
                } else {
                    let mut decoder = zune_jpeg::JpegDecoder::new(compressed);
                    decoder.decode().map_err(|e| format!("jpeg: {e:?}"))?
                }
            } else {
                let mut decoder = zune_jpeg::JpegDecoder::new(compressed);
                decoder.decode().map_err(|e| format!("jpeg: {e:?}"))?
            };
            let n = dec.len().min(expected_len);
            dst[..n].copy_from_slice(&dec[..n]);
            if n < expected_len {
                dst[n..].fill(0);
            }
        }
        c => return Err(format!("Unsupported compression {c}")),
    }
    Ok(())
}

struct BlockReq {
    block_idx: usize,
    off: u64,
    count: u64,
    bx: u32,
    by: u32,
    block_w: usize,
    block_h: usize,
}

struct ChannelBlockReq {
    chan_slot: usize,
    plane_idx: usize,
    block_idx: usize,
    off: u64,
    count: u64,
    bx: u32,
    by: u32,
    block_w: usize,
    block_h: usize,
    is_tiled: bool,
    exact_full_tile: bool,
}

struct CoalescedChunk {
    start_off: u64,
    end_off: u64,
    block_range: std::ops::Range<usize>,
}

fn coalesce_blocks(reqs: &mut [BlockReq]) -> Vec<CoalescedChunk> {
    if reqs.is_empty() {
        return Vec::new();
    }
    reqs.sort_by_key(|r| r.off);
    let mut chunks: Vec<CoalescedChunk> = Vec::with_capacity(reqs.len().min(32));
    for (i, r) in reqs.iter().enumerate() {
        let r_end = r.off.saturating_add(r.count);
        if let Some(last) = chunks.last_mut() {
            let merged_end = last.end_off.max(r_end);
            if r.off <= last.end_off.saturating_add(COALESCE_MAX_GAP)
                && merged_end.saturating_sub(last.start_off) <= COALESCE_MAX_CHUNK
            {
                last.end_off = merged_end;
                last.block_range.end = i + 1;
                continue;
            }
        }
        chunks.push(CoalescedChunk {
            start_off: r.off,
            end_off: r_end,
            block_range: i..i + 1,
        });
    }
    chunks
}

fn coalesce_channel_blocks(reqs: &mut [ChannelBlockReq]) -> Vec<CoalescedChunk> {
    if reqs.is_empty() {
        return Vec::new();
    }
    reqs.sort_by_key(|r| r.off);
    let mut chunks: Vec<CoalescedChunk> = Vec::with_capacity(reqs.len().min(32));
    for (i, r) in reqs.iter().enumerate() {
        let r_end = r.off.saturating_add(r.count);
        if let Some(last) = chunks.last_mut() {
            let merged_end = last.end_off.max(r_end);
            if r.off <= last.end_off.saturating_add(COALESCE_MAX_GAP)
                && merged_end.saturating_sub(last.start_off) <= COALESCE_MAX_CHUNK
            {
                last.end_off = merged_end;
                last.block_range.end = i + 1;
                continue;
            }
        }
        chunks.push(CoalescedChunk {
            start_off: r.off,
            end_off: r_end,
            block_range: i..i + 1,
        });
    }
    chunks
}

#[derive(Clone, Copy)]
struct SyncMutBytes {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for SyncMutBytes {}
unsafe impl Sync for SyncMutBytes {}

impl SyncMutBytes {
    fn new(slice: &mut [u8]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    #[inline]
    unsafe fn write_disjoint(&self, offset: usize, src: &[u8]) {
        debug_assert!(offset.checked_add(src.len()).is_some_and(|e| e <= self.len));
        if offset + src.len() <= self.len {
            unsafe {
                std::ptr::copy_nonoverlapping(src.as_ptr(), self.ptr.add(offset), src.len());
            }
        }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn slice_disjoint_mut(&self, offset: usize, len: usize) -> &mut [u8] {
        debug_assert!(offset.checked_add(len).is_some_and(|e| e <= self.len));
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset), len) }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelStatsJson {
    pub min: f64,
    pub max: f64,
    pub display_min: f64,
    pub display_max: f64,
    pub n_bins: usize,
    pub counts: Vec<u64>,
}

fn display_range_from_histogram(
    vmin: f64,
    vmax: f64,
    counts: &[u64],
    saturation: f64,
) -> (f64, f64) {
    let n_bins = counts.len();
    if !vmin.is_finite() || !vmax.is_finite() || vmin >= vmax || n_bins == 0 {
        return (vmin, vmax);
    }
    let total: u64 = counts.iter().copied().sum();
    let mut count_sum = total;
    let mut start_bin = 0usize;
    let mut end_bin = n_bins;
    if n_bins > 2 {
        if counts[0] > counts[1] {
            count_sum = count_sum.saturating_sub(counts[0]);
            start_bin = 1;
        }
        if counts[n_bins - 1] > counts[n_bins - 2] {
            count_sum = count_sum.saturating_sub(counts[n_bins - 1]);
            end_bin = n_bins - 1;
        }
    }
    let bin_w = (vmax - vmin) / (n_bins as f64);
    let mut disp_min = vmin;
    let mut disp_max = vmax;
    if saturation > 0.0 && saturation < 1.0 && count_sum > 0 {
        let count_max = (count_sum as f64) * saturation;
        let mut rem = count_max;
        for i in start_bin..end_bin {
            let c = counts[i] as f64;
            if rem < c {
                disp_min = vmin + (i as f64) * bin_w + (rem / c) * bin_w;
                break;
            }
            rem -= c;
        }
        rem = count_max;
        for i in (start_bin..end_bin).rev() {
            let c = counts[i] as f64;
            if rem < c {
                disp_max = vmin + ((i + 1) as f64) * bin_w - (rem / c) * bin_w;
                break;
            }
            rem -= c;
        }
    }
    (disp_min, disp_max)
}

fn compute_single_channel_stats(slice: &[u8], pixel_type: u32, saturation: f64) -> ChannelStatsJson {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;

    let read_vals = |f: &mut dyn FnMut(f64)| match pixel_type {
        PIXEL_FLOAT32 => {
            for ch in slice.chunks_exact(4) {
                let v = f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64;
                if v.is_finite() {
                    f(v);
                }
            }
        }
        PIXEL_UINT16 => {
            for ch in slice.chunks_exact(2) {
                f(u16::from_ne_bytes([ch[0], ch[1]]) as f64);
            }
        }
        PIXEL_UINT8 => {
            for &b in slice {
                f(b as f64);
            }
        }
        PIXEL_INT16 => {
            for ch in slice.chunks_exact(2) {
                f(i16::from_ne_bytes([ch[0], ch[1]]) as f64);
            }
        }
        PIXEL_FLOAT64 => {
            for ch in slice.chunks_exact(8) {
                let v = f64::from_ne_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
                if v.is_finite() {
                    f(v);
                }
            }
        }
        _ => {}
    };

    read_vals(&mut |v| {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    });

    if !vmin.is_finite() || !vmax.is_finite() || vmin >= vmax {
        return ChannelStatsJson {
            min: 0.0,
            max: 1.0,
            display_min: 0.0,
            display_max: 1.0,
            n_bins: 256,
            counts: vec![0; 256],
        };
    }

    let n_bins = 1024usize;
    let mut counts = vec![0u64; n_bins];
    let inv_range = (n_bins as f64) / (vmax - vmin);
    read_vals(&mut |v| {
        let b = ((v - vmin) * inv_range) as isize;
        let idx = b.clamp(0, (n_bins - 1) as isize) as usize;
        counts[idx] += 1;
    });

    // Match QuPath ImageDisplay.autoSetDisplayRange logic
    let (disp_min, disp_max) = display_range_from_histogram(vmin, vmax, &counts, saturation);

    ChannelStatsJson {
        min: vmin,
        max: vmax,
        display_min: disp_min,
        display_max: disp_max,
        n_bins,
        counts,
    }
}

fn compute_clean_downsample(base_w: u32, base_h: u32, w: u32, h: u32) -> f64 {
    let dx = base_w as f64 / w as f64;
    let dy = base_h as f64 / h as f64;
    let avg = 0.5 * (dx + dy);
    let rounded = avg.round();
    if (avg - rounded).abs() < 0.05 && rounded >= 1.0 {
        rounded
    } else {
        avg
    }
}

fn decode_packbits_into(src: &[u8], dst: &mut [u8]) -> usize {
    let expected = dst.len();
    let mut i = 0usize;
    let mut out_pos = 0usize;
    while i < src.len() && out_pos < expected {
        let n = src[i] as i8;
        i += 1;
        if n >= 0 {
            let count = ((n as usize) + 1).min(src.len() - i).min(expected - out_pos);
            dst[out_pos..out_pos + count].copy_from_slice(&src[i..i + count]);
            i += count;
            out_pos += count;
        } else if n != -128 {
            let count = (-(n as i32) + 1) as usize;
            if i < src.len() {
                let val = src[i];
                i += 1;
                let fill = count.min(expected - out_pos);
                dst[out_pos..out_pos + fill].fill(val);
                out_pos += fill;
            }
        }
    }
    out_pos
}

fn fix_endianness(buf: &mut [u8], bps: usize, endian: Endian) {
    let needs_swap = match endian {
        Endian::Little => cfg!(target_endian = "big"),
        Endian::Big => cfg!(target_endian = "little"),
    };
    if !needs_swap || bps <= 1 {
        return;
    }
    match bps {
        2 => {
            if let Ok(u16s) = bytemuck::try_cast_slice_mut::<u8, u16>(buf) {
                for v in u16s.iter_mut() {
                    *v = v.swap_bytes();
                }
            } else {
                for c in buf.chunks_exact_mut(2) {
                    c.swap(0, 1);
                }
            }
        }
        4 => {
            if let Ok(u32s) = bytemuck::try_cast_slice_mut::<u8, u32>(buf) {
                for v in u32s.iter_mut() {
                    *v = v.swap_bytes();
                }
            } else {
                for c in buf.chunks_exact_mut(4) {
                    c.reverse();
                }
            }
        }
        8 => {
            if let Ok(u64s) = bytemuck::try_cast_slice_mut::<u8, u64>(buf) {
                for v in u64s.iter_mut() {
                    *v = v.swap_bytes();
                }
            } else {
                for c in buf.chunks_exact_mut(8) {
                    c.reverse();
                }
            }
        }
        _ => {}
    }
}

/// Single-pass cache-friendly deinterleave (+ optional fused endian swap) of one chunky (`planar=1`)
/// TIFF tile (`src_w` pixels per row, `spp` interleaved samples per pixel) into `nc` planar `Vec<u8>`
/// buffers of dimensions `target_w x target_h`.
#[allow(clippy::too_many_arguments)]
fn deinterleave_chunky_tile_to_planes(
    src: &[u8],
    src_w: usize,
    target_w: usize,
    target_h: usize,
    spp: usize,
    nc: usize,
    bps: usize,
    swap_endian: bool,
) -> Vec<(u32, Arc<Vec<u8>>)> {
    let plane_bytes = target_w * target_h * bps;
    let mut planes: Vec<Vec<u8>> = (0..nc).map(|_| vec![0u8; plane_bytes]).collect();
    if target_w == 0 || target_h == 0 || nc == 0 {
        return planes
            .into_iter()
            .enumerate()
            .map(|(c, v)| (c as u32, Arc::new(v)))
            .collect();
    }

    const CH_BLOCK: usize = 16;
    match bps {
        4 => {
            if let Ok(src_u32) = bytemuck::try_cast_slice::<u8, u32>(src) {
                let mut dst_u32s: Vec<&mut [u32]> = Vec::with_capacity(nc);
                let mut all_aligned = true;
                for p in &mut planes {
                    if let Ok(s) = bytemuck::try_cast_slice_mut::<u8, u32>(p) {
                        dst_u32s.push(s);
                    } else {
                        all_aligned = false;
                        break;
                    }
                }
                if all_aligned {
                    let row_elems = src_w * spp;
                    for ch0 in (0..nc).step_by(CH_BLOCK) {
                        let ch1 = (ch0 + CH_BLOCK).min(nc);
                        let sub_dst = &mut dst_u32s[ch0..ch1];
                        if swap_endian {
                            for ry in 0..target_h {
                                let s_row = &src_u32[ry * row_elems..ry * row_elems + target_w * spp];
                                let d_base = ry * target_w;
                                for px in 0..target_w {
                                    let base = px * spp + ch0;
                                    for (k, dst) in sub_dst.iter_mut().enumerate() {
                                        dst[d_base + px] = s_row[base + k].swap_bytes();
                                    }
                                }
                            }
                        } else {
                            for ry in 0..target_h {
                                let s_row = &src_u32[ry * row_elems..ry * row_elems + target_w * spp];
                                let d_base = ry * target_w;
                                for px in 0..target_w {
                                    let base = px * spp + ch0;
                                    for (k, dst) in sub_dst.iter_mut().enumerate() {
                                        dst[d_base + px] = s_row[base + k];
                                    }
                                }
                            }
                        }
                    }
                    return planes
                        .into_iter()
                        .enumerate()
                        .map(|(c, v)| (c as u32, Arc::new(v)))
                        .collect();
                }
            }
            let row_bytes = src_w * spp * 4;
            for ry in 0..target_h {
                let s_row = &src[ry * row_bytes..];
                let d_row = ry * target_w * 4;
                for px in 0..target_w {
                    let px_off = px * spp * 4;
                    let d0 = d_row + px * 4;
                    for c in 0..nc {
                        let s0 = px_off + c * 4;
                        let mut b = [s_row[s0], s_row[s0 + 1], s_row[s0 + 2], s_row[s0 + 3]];
                        if swap_endian {
                            b.reverse();
                        }
                        planes[c][d0..d0 + 4].copy_from_slice(&b);
                    }
                }
            }
        }
        2 => {
            if let Ok(src_u16) = bytemuck::try_cast_slice::<u8, u16>(src) {
                let mut dst_u16s: Vec<&mut [u16]> = Vec::with_capacity(nc);
                let mut all_aligned = true;
                for p in &mut planes {
                    if let Ok(s) = bytemuck::try_cast_slice_mut::<u8, u16>(p) {
                        dst_u16s.push(s);
                    } else {
                        all_aligned = false;
                        break;
                    }
                }
                if all_aligned {
                    let row_elems = src_w * spp;
                    for ch0 in (0..nc).step_by(CH_BLOCK) {
                        let ch1 = (ch0 + CH_BLOCK).min(nc);
                        let sub_dst = &mut dst_u16s[ch0..ch1];
                        if swap_endian {
                            for ry in 0..target_h {
                                let s_row = &src_u16[ry * row_elems..ry * row_elems + target_w * spp];
                                let d_base = ry * target_w;
                                for px in 0..target_w {
                                    let base = px * spp + ch0;
                                    for (k, dst) in sub_dst.iter_mut().enumerate() {
                                        dst[d_base + px] = s_row[base + k].swap_bytes();
                                    }
                                }
                            }
                        } else {
                            for ry in 0..target_h {
                                let s_row = &src_u16[ry * row_elems..ry * row_elems + target_w * spp];
                                let d_base = ry * target_w;
                                for px in 0..target_w {
                                    let base = px * spp + ch0;
                                    for (k, dst) in sub_dst.iter_mut().enumerate() {
                                        dst[d_base + px] = s_row[base + k];
                                    }
                                }
                            }
                        }
                    }
                    return planes
                        .into_iter()
                        .enumerate()
                        .map(|(c, v)| (c as u32, Arc::new(v)))
                        .collect();
                }
            }
            let row_bytes = src_w * spp * 2;
            for ry in 0..target_h {
                let s_row = &src[ry * row_bytes..];
                let d_row = ry * target_w * 2;
                for px in 0..target_w {
                    let px_off = px * spp * 2;
                    let d0 = d_row + px * 2;
                    for c in 0..nc {
                        let s0 = px_off + c * 2;
                        let mut b = [s_row[s0], s_row[s0 + 1]];
                        if swap_endian {
                            b.swap(0, 1);
                        }
                        planes[c][d0..d0 + 2].copy_from_slice(&b);
                    }
                }
            }
        }
        1 => {
            let row_bytes = src_w * spp;
            for ch0 in (0..nc).step_by(CH_BLOCK) {
                let ch1 = (ch0 + CH_BLOCK).min(nc);
                let sub_dst = &mut planes[ch0..ch1];
                for ry in 0..target_h {
                    let s_row = &src[ry * row_bytes..ry * row_bytes + target_w * spp];
                    let d_base = ry * target_w;
                    for px in 0..target_w {
                        let base = px * spp + ch0;
                        for (k, dst) in sub_dst.iter_mut().enumerate() {
                            dst[d_base + px] = s_row[base + k];
                        }
                    }
                }
            }
        }
        8 => {
            if let Ok(src_u64) = bytemuck::try_cast_slice::<u8, u64>(src) {
                let mut dst_u64s: Vec<&mut [u64]> = Vec::with_capacity(nc);
                let mut all_aligned = true;
                for p in &mut planes {
                    if let Ok(s) = bytemuck::try_cast_slice_mut::<u8, u64>(p) {
                        dst_u64s.push(s);
                    } else {
                        all_aligned = false;
                        break;
                    }
                }
                if all_aligned {
                    let row_elems = src_w * spp;
                    for ch0 in (0..nc).step_by(CH_BLOCK) {
                        let ch1 = (ch0 + CH_BLOCK).min(nc);
                        let sub_dst = &mut dst_u64s[ch0..ch1];
                        for ry in 0..target_h {
                            let s_row = &src_u64[ry * row_elems..ry * row_elems + target_w * spp];
                            let d_base = ry * target_w;
                            for px in 0..target_w {
                                let base = px * spp + ch0;
                                for (k, dst) in sub_dst.iter_mut().enumerate() {
                                    let v = s_row[base + k];
                                    dst[d_base + px] = if swap_endian { v.swap_bytes() } else { v };
                                }
                            }
                        }
                    }
                    return planes
                        .into_iter()
                        .enumerate()
                        .map(|(c, v)| (c as u32, Arc::new(v)))
                        .collect();
                }
            }
            let row_bytes = src_w * spp * 8;
            for ry in 0..target_h {
                let s_row = &src[ry * row_bytes..];
                let d_row = ry * target_w * 8;
                for px in 0..target_w {
                    let px_off = px * spp * 8;
                    let d0 = d_row + px * 8;
                    for c in 0..nc {
                        let s0 = px_off + c * 8;
                        let mut b = [0u8; 8];
                        b.copy_from_slice(&s_row[s0..s0 + 8]);
                        if swap_endian {
                            b.reverse();
                        }
                        planes[c][d0..d0 + 8].copy_from_slice(&b);
                    }
                }
            }
        }
        _ => {
            let row_bytes = src_w * spp * bps;
            for ry in 0..target_h {
                let s_row = &src[ry * row_bytes..];
                let d_row = ry * target_w * bps;
                for px in 0..target_w {
                    let px_off = px * spp * bps;
                    let d0 = d_row + px * bps;
                    for c in 0..nc {
                        let s0 = px_off + c * bps;
                        let dst_s = &mut planes[c][d0..d0 + bps];
                        dst_s.copy_from_slice(&s_row[s0..s0 + bps]);
                        if swap_endian {
                            dst_s.reverse();
                        }
                    }
                }
            }
        }
    }

    planes
        .into_iter()
        .enumerate()
        .map(|(c, v)| (c as u32, Arc::new(v)))
        .collect()
}

/// Block-parallel single-pass deinterleave of chunky (`planar=1`) pixels into planar `out` slices.
/// Reads `raw` sequentially once per block instead of scanning `raw` once per channel!
fn deinterleave_chunky_region_into(
    raw: &[u8],
    npix: usize,
    spp: usize,
    bps: usize,
    channels: &[u32],
    out: &mut [u8],
    plane_bytes: usize,
) {
    let nc = channels.len();
    if npix == 0 || nc == 0 {
        return;
    }
    const BLOCK_PIX: usize = 4096;
    const CH_BLOCK: usize = 16;
    let n_blocks = npix.div_ceil(BLOCK_PIX);
    let sync_out = SyncMutBytes::new(out);

    let process_block = |blk: usize| {
        let px0 = blk * BLOCK_PIX;
        let len = (npix - px0).min(BLOCK_PIX);
        let blk_bytes = len * bps;
        let blk_byte_off = px0 * bps;

        for ch_slot0 in (0..nc).step_by(CH_BLOCK) {
            let ch_slot1 = (ch_slot0 + CH_BLOCK).min(nc);
            let sub_ch = &channels[ch_slot0..ch_slot1];
            let sub_n = sub_ch.len();

            match bps {
                4 => {
                    let src_ok = bytemuck::try_cast_slice::<u8, u32>(raw).ok();
                    let mut dst_u32s: Vec<&mut [u32]> = Vec::with_capacity(sub_n);
                    let mut all_aligned = src_ok.is_some();
                    if all_aligned {
                        for k in 0..sub_n {
                            let ci = ch_slot0 + k;
                            // Safety: distinct blocks [px0..px0+len) and distinct slots `ci` are strictly disjoint in `out`.
                            let dst_b = unsafe {
                                sync_out.slice_disjoint_mut(ci * plane_bytes + blk_byte_off, blk_bytes)
                            };
                            if let Ok(s) = bytemuck::try_cast_slice_mut::<u8, u32>(dst_b) {
                                dst_u32s.push(s);
                            } else {
                                all_aligned = false;
                                break;
                            }
                        }
                    }
                    if all_aligned {
                        let raw_u32 = &src_ok.unwrap()[px0 * spp..(px0 + len) * spp];
                        for i in 0..len {
                            let base = i * spp;
                            for k in 0..sub_n {
                                dst_u32s[k][i] = raw_u32[base + sub_ch[k] as usize];
                            }
                        }
                    } else {
                        let raw_b = &raw[px0 * spp * 4..(px0 + len) * spp * 4];
                        for k in 0..sub_n {
                            let ci = ch_slot0 + k;
                            let ch = sub_ch[k] as usize;
                            let dst_b = unsafe {
                                sync_out.slice_disjoint_mut(ci * plane_bytes + blk_byte_off, blk_bytes)
                            };
                            for i in 0..len {
                                let s0 = (i * spp + ch) * 4;
                                dst_b[i * 4..i * 4 + 4].copy_from_slice(&raw_b[s0..s0 + 4]);
                            }
                        }
                    }
                }
                2 => {
                    let src_ok = bytemuck::try_cast_slice::<u8, u16>(raw).ok();
                    let mut dst_u16s: Vec<&mut [u16]> = Vec::with_capacity(sub_n);
                    let mut all_aligned = src_ok.is_some();
                    if all_aligned {
                        for k in 0..sub_n {
                            let ci = ch_slot0 + k;
                            let dst_b = unsafe {
                                sync_out.slice_disjoint_mut(ci * plane_bytes + blk_byte_off, blk_bytes)
                            };
                            if let Ok(s) = bytemuck::try_cast_slice_mut::<u8, u16>(dst_b) {
                                dst_u16s.push(s);
                            } else {
                                all_aligned = false;
                                break;
                            }
                        }
                    }
                    if all_aligned {
                        let raw_u16 = &src_ok.unwrap()[px0 * spp..(px0 + len) * spp];
                        for i in 0..len {
                            let base = i * spp;
                            for k in 0..sub_n {
                                dst_u16s[k][i] = raw_u16[base + sub_ch[k] as usize];
                            }
                        }
                    } else {
                        let raw_b = &raw[px0 * spp * 2..(px0 + len) * spp * 2];
                        for k in 0..sub_n {
                            let ci = ch_slot0 + k;
                            let ch = sub_ch[k] as usize;
                            let dst_b = unsafe {
                                sync_out.slice_disjoint_mut(ci * plane_bytes + blk_byte_off, blk_bytes)
                            };
                            for i in 0..len {
                                let s0 = (i * spp + ch) * 2;
                                dst_b[i * 2..i * 2 + 2].copy_from_slice(&raw_b[s0..s0 + 2]);
                            }
                        }
                    }
                }
                1 => {
                    let raw_b = &raw[px0 * spp..(px0 + len) * spp];
                    let mut dsts: Vec<&mut [u8]> = Vec::with_capacity(sub_n);
                    for k in 0..sub_n {
                        let ci = ch_slot0 + k;
                        dsts.push(unsafe {
                            sync_out.slice_disjoint_mut(ci * plane_bytes + blk_byte_off, blk_bytes)
                        });
                    }
                    for i in 0..len {
                        let base = i * spp;
                        for k in 0..sub_n {
                            dsts[k][i] = raw_b[base + sub_ch[k] as usize];
                        }
                    }
                }
                _ => {
                    let raw_b = &raw[px0 * spp * bps..(px0 + len) * spp * bps];
                    for k in 0..sub_n {
                        let ci = ch_slot0 + k;
                        let ch = sub_ch[k] as usize;
                        let dst_b = unsafe {
                            sync_out.slice_disjoint_mut(ci * plane_bytes + blk_byte_off, blk_bytes)
                        };
                        for i in 0..len {
                            let s0 = (i * spp + ch) * bps;
                            let d0 = i * bps;
                            dst_b[d0..d0 + bps].copy_from_slice(&raw_b[s0..s0 + bps]);
                        }
                    }
                }
            }
        }
    };

    if n_blocks > 1 {
        (0..n_blocks).into_par_iter().for_each(process_block);
    } else {
        process_block(0);
    }
}

fn reverse_predictor_2(
    buf: &mut [u8],
    w: usize,
    h: usize,
    samples: usize,
    bps: usize,
    endian: Endian,
) {
    fix_endianness(buf, bps, endian);
    let stride = w * samples * bps;
    match bps {
        1 => {
            for y in 0..h {
                let row = &mut buf[y * stride..(y + 1) * stride];
                for x in samples..row.len() {
                    row[x] = row[x].wrapping_add(row[x - samples]);
                }
            }
        }
        2 => {
            for y in 0..h {
                let row = &mut buf[y * stride..(y + 1) * stride];
                for x in samples..(w * samples) {
                    let prev = u16::from_ne_bytes([row[(x - samples) * 2], row[(x - samples) * 2 + 1]]);
                    let cur = u16::from_ne_bytes([row[x * 2], row[x * 2 + 1]]);
                    let sum = cur.wrapping_add(prev).to_ne_bytes();
                    row[x * 2] = sum[0];
                    row[x * 2 + 1] = sum[1];
                }
            }
        }
        4 => {
            for y in 0..h {
                let row = &mut buf[y * stride..(y + 1) * stride];
                for x in samples..(w * samples) {
                    let p0 = (x - samples) * 4;
                    let c0 = x * 4;
                    let prev = u32::from_ne_bytes([row[p0], row[p0 + 1], row[p0 + 2], row[p0 + 3]]);
                    let cur = u32::from_ne_bytes([row[c0], row[c0 + 1], row[c0 + 2], row[c0 + 3]]);
                    let sum = cur.wrapping_add(prev).to_ne_bytes();
                    row[c0..c0 + 4].copy_from_slice(&sum);
                }
            }
        }
        _ => {}
    }
}

/// 16-byte Kogge-Stone SIMD-friendly horizontal byte prefix sum across a row.
/// Explicit 0-padded 16-byte shifts auto-vectorize cleanly to NEON (`ext` + `add.16b`) on Apple Silicon
/// and SSE2/AVX2 (`pslldq` + `paddb`) on x86_64.
#[inline(always)]
fn prefix_sum_row_u8(row: &mut [u8]) {
    let mut carry: u8 = 0;
    let mut chunks = row.chunks_exact_mut(16);
    for chunk in &mut chunks {
        let mut v: [u8; 16] = chunk.try_into().unwrap();
        let s1 = [
            0, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12],
            v[13], v[14],
        ];
        for i in 0..16 {
            v[i] = v[i].wrapping_add(s1[i]);
        }
        let s2 = [
            0, 0, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], v[12],
            v[13],
        ];
        for i in 0..16 {
            v[i] = v[i].wrapping_add(s2[i]);
        }
        let s4 = [
            0, 0, 0, 0, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11],
        ];
        for i in 0..16 {
            v[i] = v[i].wrapping_add(s4[i]);
        }
        let s8 = [
            0, 0, 0, 0, 0, 0, 0, 0, v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7],
        ];
        for i in 0..16 {
            v[i] = v[i].wrapping_add(s8[i]);
        }
        for i in 0..16 {
            v[i] = v[i].wrapping_add(carry);
        }
        carry = v[15];
        chunk.copy_from_slice(&v);
    }
    for b in chunks.into_remainder() {
        carry = carry.wrapping_add(*b);
        *b = carry;
    }
}

/// Unshuffle 4 byte-planes (MSB plane 0 -> LSB plane 3) directly into native-endian 32-bit floats
/// in `dst_row` (16 floats / 64 bytes per block => NEON `st4` / SSE `punpck` auto-vectorization).
#[inline(always)]
fn unshuffle_4_planes_row(src_row: &[u8], dst_row: &mut [u8], w: usize) {
    let (p0, rest) = src_row.split_at(w);
    let (p1, rest) = rest.split_at(w);
    let (p2, p3) = rest.split_at(w);
    let (b0, b1, b2, b3) = if cfg!(target_endian = "little") {
        (p3, p2, p1, p0)
    } else {
        (p0, p1, p2, p3)
    };
    let n16 = w / 16;
    for blk in 0..n16 {
        let base = blk * 16;
        let s0: &[u8; 16] = b0[base..base + 16].try_into().unwrap();
        let s1: &[u8; 16] = b1[base..base + 16].try_into().unwrap();
        let s2: &[u8; 16] = b2[base..base + 16].try_into().unwrap();
        let s3: &[u8; 16] = b3[base..base + 16].try_into().unwrap();
        let out: &mut [u8; 64] = (&mut dst_row[base * 4..base * 4 + 64]).try_into().unwrap();
        for k in 0..16 {
            out[k * 4] = s0[k];
            out[k * 4 + 1] = s1[k];
            out[k * 4 + 2] = s2[k];
            out[k * 4 + 3] = s3[k];
        }
    }
    for e in (n16 * 16)..w {
        let d = e * 4;
        dst_row[d] = b0[e];
        dst_row[d + 1] = b1[e];
        dst_row[d + 2] = b2[e];
        dst_row[d + 3] = b3[e];
    }
}

/// TIFF Technical Note 3: Floating-point horizontal differencing predictor (Predictor = 3),
/// running horizontal prefix-sum in-place on `src` and unshuffling directly into `dst` (zero temp alloc!).
fn reverse_predictor_3_into(
    src: &mut [u8],
    dst: &mut [u8],
    w: usize,
    h: usize,
    samples: usize,
    bps: usize,
) {
    if w == 0 || h == 0 || samples == 0 || bps == 0 {
        return;
    }
    if samples == 1 && bps == 4 {
        let stride = w * 4;
        for y in 0..h {
            let s0 = y * stride;
            let src_row = &mut src[s0..s0 + stride];
            let dst_row = &mut dst[s0..s0 + stride];
            prefix_sum_row_u8(src_row);
            unshuffle_4_planes_row(src_row, dst_row, w);
        }
        return;
    }

    let row_elems = w * samples;
    let stride = row_elems * bps;
    for y in 0..h {
        let s0 = y * stride;
        let row = &mut src[s0..s0 + stride];
        let out_row = &mut dst[s0..s0 + stride];
        if samples == 1 {
            prefix_sum_row_u8(row);
        } else {
            for i in samples..stride {
                row[i] = row[i].wrapping_add(row[i - samples]);
            }
        }
        if bps == 4 {
            unshuffle_4_planes_row(row, out_row, row_elems);
        } else if cfg!(target_endian = "little") {
            for e in 0..row_elems {
                for b in 0..bps {
                    out_row[e * bps + (bps - 1 - b)] = row[b * row_elems + e];
                }
            }
        } else {
            for e in 0..row_elems {
                for b in 0..bps {
                    out_row[e * bps + b] = row[b * row_elems + e];
                }
            }
        }
    }
}

/// In-place TIFF Technical Note 3 floating-point predictor reversal (Predictor = 3).
#[allow(dead_code)]
fn reverse_predictor_3(buf: &mut [u8], w: usize, h: usize, samples: usize, bps: usize) {
    if w == 0 || h == 0 || samples == 0 || bps == 0 {
        return;
    }
    let row_elems = w * samples;
    let stride = row_elems * bps;
    let mut stack_tmp = [0u8; 4096];
    let mut heap_tmp: Vec<u8> = if stride > stack_tmp.len() {
        vec![0u8; stride]
    } else {
        Vec::new()
    };
    let tmp: &mut [u8] = if stride <= stack_tmp.len() {
        &mut stack_tmp[..stride]
    } else {
        &mut heap_tmp[..stride]
    };

    if samples == 1 && bps == 4 {
        for y in 0..h {
            let row = &mut buf[y * stride..(y + 1) * stride];
            prefix_sum_row_u8(row);
            unshuffle_4_planes_row(row, tmp, w);
            row.copy_from_slice(tmp);
        }
        return;
    }

    for y in 0..h {
        let row = &mut buf[y * stride..(y + 1) * stride];
        if samples == 1 {
            prefix_sum_row_u8(row);
        } else {
            for i in samples..stride {
                row[i] = row[i].wrapping_add(row[i - samples]);
            }
        }
        if cfg!(target_endian = "little") {
            for e in 0..row_elems {
                for b in 0..bps {
                    tmp[e * bps + (bps - 1 - b)] = row[b * row_elems + e];
                }
            }
        } else {
            for e in 0..row_elems {
                for b in 0..bps {
                    tmp[e * bps + b] = row[b * row_elems + e];
                }
            }
        }
        row.copy_from_slice(tmp);
    }
}

// ============================================================================
// Off-Heap Decoded Tile Plane Cache (LRU, Evicted Outside Lock)
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct TileCacheKey {
    handle_id: u64,
    level: u32,
    tx: u32,
    ty: u32,
    z: u32,
    t: u32,
}

struct DecodedTilePlanes {
    width: u32,
    height: u32,
    pixel_type_code: u32,
    /// Per-channel decoded planar bytes (`None` if channel has not been requested/decoded yet).
    channels: Vec<Option<Arc<Vec<u8>>>>,
    total_bytes: usize,
}

struct TileRamCache {
    map: HashMap<TileCacheKey, (u64, Arc<DecodedTilePlanes>)>,
    total_bytes: usize,
    max_bytes: usize,
    tick: u64,
}

enum CompositeTileError {
    CacheMiss,
    Error(String),
}

static TILE_RAM: OnceLock<Mutex<TileRamCache>> = OnceLock::new();

fn tile_ram_cap_for_total_bytes(total: Option<u64>) -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    const MIB: usize = 1024 * 1024;
    match total {
        Some(t) if t >= 56 * GIB => 1024 * MIB,
        Some(t) if t > 36 * GIB => 768 * MIB,
        Some(t) if t >= 16 * GIB => 384 * MIB,
        Some(t) if t >= 8 * GIB => 192 * MIB,
        Some(_) => 128 * MIB,
        None => 256 * MIB,
    }
}

fn tile_ram_cap_bytes() -> usize {
    const MIB: usize = 1024 * 1024;
    if let Some(mb) = std::env::var("QUPATH_RUST_TILE_RAM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&mb| mb >= 64)
    {
        return mb * MIB;
    }
    tile_ram_cap_for_total_bytes(crate::cache::detect_system_ram_bytes())
}

fn tile_ram() -> &'static Mutex<TileRamCache> {
    TILE_RAM.get_or_init(|| {
        Mutex::new(TileRamCache {
            map: HashMap::new(),
            total_bytes: 0,
            max_bytes: tile_ram_cap_bytes(),
            tick: 0,
        })
    })
}

fn get_tile_ram(key: TileCacheKey) -> Option<Arc<DecodedTilePlanes>> {
    let mut guard = tile_ram().lock();
    guard.tick += 1;
    let tk = guard.tick;
    if let Some((last_tick, arc)) = guard.map.get_mut(&key) {
        *last_tick = tk;
        return Some(Arc::clone(arc));
    }
    None
}

fn merge_tile_ram(
    key: TileCacheKey,
    width: u32,
    height: u32,
    pixel_type_code: u32,
    size_c: u32,
    new_channels: Vec<(u32, Arc<Vec<u8>>)>,
) -> Arc<DecodedTilePlanes> {
    let mut evicted: Vec<Arc<DecodedTilePlanes>> = Vec::new();
    let result = {
        let mut guard = tile_ram().lock();
        let mut final_pt = pixel_type_code;
        let mut incoming = new_channels;
        let mut channels = if let Some((_, existing)) = guard.map.get(&key) {
            if existing.width == width
                && existing.height == height
                && existing.channels.len() == size_c as usize
            {
                if existing.pixel_type_code == pixel_type_code {
                    existing.channels.clone()
                } else if existing.pixel_type_code == PIXEL_FLOAT16
                    && pixel_type_code == PIXEL_FLOAT32
                {
                    final_pt = PIXEL_FLOAT32;
                    existing
                        .channels
                        .iter()
                        .map(|opt| opt.as_ref().map(|p| Arc::new(unpack_f16_plane_to_f32(p))))
                        .collect()
                } else if existing.pixel_type_code == PIXEL_FLOAT32
                    && pixel_type_code == PIXEL_FLOAT16
                {
                    final_pt = PIXEL_FLOAT32;
                    incoming = incoming
                        .into_iter()
                        .map(|(c, p)| (c, Arc::new(unpack_f16_plane_to_f32(&p))))
                        .collect();
                    existing.channels.clone()
                } else {
                    vec![None; size_c as usize]
                }
            } else {
                vec![None; size_c as usize]
            }
        } else {
            vec![None; size_c as usize]
        };

        for (c, plane) in incoming {
            if (c as usize) < channels.len() {
                channels[c as usize] = Some(plane);
            }
        }
        let total_bytes: usize = channels
            .iter()
            .filter_map(|o| o.as_ref().map(|v| v.len()))
            .sum::<usize>()
            + 256;

        let updated = Arc::new(DecodedTilePlanes {
            width,
            height,
            pixel_type_code: final_pt,
            channels,
            total_bytes,
        });

        if total_bytes <= guard.max_bytes {
            if let Some((_, old)) = guard.map.remove(&key) {
                guard.total_bytes = guard.total_bytes.saturating_sub(old.total_bytes);
                evicted.push(old);
            }
            while guard.total_bytes + total_bytes > guard.max_bytes && !guard.map.is_empty() {
                let eldest = guard
                    .map
                    .iter()
                    .min_by_key(|(_, (tk, _))| *tk)
                    .map(|(k, _)| *k);
                if let Some(ek) = eldest {
                    if let Some((_, old)) = guard.map.remove(&ek) {
                        guard.total_bytes = guard.total_bytes.saturating_sub(old.total_bytes);
                        evicted.push(old);
                    }
                } else {
                    break;
                }
            }
            guard.tick += 1;
            let tk = guard.tick;
            guard.total_bytes += total_bytes;
            guard.map.insert(key, (tk, Arc::clone(&updated)));
        }
        updated
    };
    // Drop evicted tile planes outside the lock so freeing multi-MB buffers never blocks callers.
    drop(evicted);
    result
}

fn evict_handle_tile_ram(handle_id: u64) {
    let mut evicted: Vec<Arc<DecodedTilePlanes>> = Vec::new();
    {
        let mut guard = tile_ram().lock();
        let keys: Vec<TileCacheKey> = guard
            .map
            .keys()
            .copied()
            .filter(|k| k.handle_id == handle_id)
            .collect();
        for k in keys {
            if let Some((_, old)) = guard.map.remove(&k) {
                guard.total_bytes = guard.total_bytes.saturating_sub(old.total_bytes);
                evicted.push(old);
            }
        }
    }
    drop(evicted);
}

/// Allocate a unique handle ID for Rust callers managing `TiffHandle` instances outside the C registry.
pub fn next_tiff_handle_id() -> u64 {
    NEXT_ID.fetch_add(1, Ordering::Relaxed)
}

/// Evict both `TILE_RAM` and `OVERVIEW_RAM` entries for `handle_id`.
pub fn evict_handle_caches(handle_id: u64) {
    evict_handle_tile_ram(handle_id);
    crate::cache::evict_handle_ram(handle_id);
}

/// Evict only `TILE_RAM` entries for `handle_id` (leaves `OVERVIEW_RAM` and disk cache intact).
pub fn evict_handle_tile_ram_only(handle_id: u64) {
    evict_handle_tile_ram(handle_id);
}

// ============================================================================
// Handle registry & C ABI exports
// ============================================================================

struct Registry {
    by_id: HashMap<u64, Arc<TiffHandle>>,
    by_key: HashMap<(String, usize), (u64, Arc<TiffHandle>)>,
}

static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static NEG_CACHE: OnceLock<Mutex<HashMap<(String, usize), (Instant, String)>>> = OnceLock::new();
static OVERVIEW_INFLIGHT: OnceLock<Mutex<HashMap<(u64, u32, u32), Arc<Mutex<()>>>>> = OnceLock::new();

thread_local! {
    static LAST_ERROR: std::cell::RefCell<Option<String>> = const { std::cell::RefCell::new(None) };
}

fn neg_cache() -> &'static Mutex<HashMap<(String, usize), (Instant, String)>> {
    NEG_CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn overview_inflight() -> &'static Mutex<HashMap<(u64, u32, u32), Arc<Mutex<()>>>> {
    OVERVIEW_INFLIGHT.get_or_init(|| Mutex::new(HashMap::new()))
}

fn set_last_error(err: String) {
    LAST_ERROR.with(|cell| {
        *cell.borrow_mut() = Some(err);
    });
}

/// Return the most recent TIFF read/open error string for the calling thread
/// (caller frees with `qupath_free_string`), or null.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_last_error() -> *mut c_char {
    LAST_ERROR.with(|cell| match cell.borrow().as_deref() {
        Some(s) => string_to_c(s.to_string()),
        None => std::ptr::null_mut(),
    })
}

fn registry() -> &'static RwLock<Registry> {
    REGISTRY.get_or_init(|| {
        RwLock::new(Registry {
            by_id: HashMap::new(),
            by_key: HashMap::new(),
        })
    })
}

/// Open a TIFF / BigTIFF / OME-TIFF / QPTIFF file (cached by `(path, series)`).
/// Returns handle > 0 on success, or 0 on error (writing error message into `err_out` if non-null).
/// Failed opens (unsupported codecs, missing files) are negatively cached for 30 s (max 256 entries)
/// so retries fail in `< 1 µs` without re-probing SMB.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_open(
    path: *const c_char,
    series: u32,
    err_out: *mut *mut c_char,
) -> u64 {
    crate::init_rayon_once();
    let Some(path_str) = (unsafe { cstr_to_str(path) }) else {
        return 0;
    };
    let key = (path_str.to_string(), series as usize);
    {
        let reg = registry().read();
        if let Some((id, _)) = reg.by_key.get(&key) {
            return *id;
        }
    }
    {
        let mut neg = neg_cache().lock();
        if let Some((ts, msg)) = neg.get(&key) {
            if ts.elapsed() < NEG_CACHE_TTL {
                let err_msg = msg.clone();
                drop(neg);
                set_last_error(err_msg.clone());
                if !err_out.is_null() {
                    unsafe {
                        *err_out = string_to_c(err_msg);
                    }
                }
                return 0;
            } else {
                neg.remove(&key);
            }
        }
    }
    match TiffHandle::open(path_str, series as usize) {
        Ok(handle) => {
            neg_cache().lock().remove(&key);
            let arc = Arc::new(handle);
            let mut dropped_dup: Option<Arc<TiffHandle>> = None;
            #[cfg(windows)]
            let mut to_drain: Vec<Arc<TiffHandle>> = Vec::new();
            let id = {
                let mut reg = registry().write();
                if let Some((existing_id, _)) = reg.by_key.get(&key) {
                    let eid = *existing_id;
                    dropped_dup = Some(arc);
                    eid
                } else {
                    let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                    reg.by_id.insert(id, Arc::clone(&arc));
                    reg.by_key.insert(key, (id, arc));
                    #[cfg(windows)]
                    if reg.by_id.len() > WIN_ACTIVE_HANDLE_POOL_LIMIT {
                        let mut candidates: Vec<(u64, Arc<TiffHandle>)> = reg
                            .by_id
                            .iter()
                            .filter(|&(&hid, _)| hid != id)
                            .map(|(_, h)| (h.reader.last_used_tick(), Arc::clone(h)))
                            .collect();
                        candidates.sort_by_key(|(tk, _)| *tk);
                        let excess = reg.by_id.len().saturating_sub(WIN_ACTIVE_HANDLE_POOL_LIMIT);
                        for (_, h) in candidates.into_iter().take(excess) {
                            to_drain.push(h);
                        }
                    }
                    id
                }
            };
            // Drop duplicate or drain idle Windows SMB handles strictly outside `registry().write()`!
            drop(dropped_dup);
            #[cfg(windows)]
            for h in to_drain {
                h.reader.drain_pool();
            }
            id
        }
        Err(e) => {
            {
                let mut neg = neg_cache().lock();
                let now = Instant::now();
                if neg.len() >= NEG_CACHE_MAX_ENTRIES {
                    neg.retain(|_, (ts, _)| now.saturating_duration_since(*ts) < NEG_CACHE_TTL);
                    if neg.len() >= NEG_CACHE_MAX_ENTRIES {
                        if let Some(oldest) = neg
                            .iter()
                            .min_by_key(|(_, (ts, _))| *ts)
                            .map(|(k, _)| k.clone())
                        {
                            neg.remove(&oldest);
                        }
                    }
                }
                neg.insert(key, (now, e.clone()));
            }
            set_last_error(e.clone());
            if !err_out.is_null() {
                unsafe {
                    *err_out = string_to_c(e);
                }
            }
            0
        }
    }
}

/// Return TIFF/OME metadata as a JSON C-string (caller frees with `qupath_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_metadata_json(handle_id: u64) -> *mut c_char {
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(h) = handle else {
        return std::ptr::null_mut();
    };
    match serde_json::to_string(&h.meta) {
        Ok(s) => string_to_c(s),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Read a region `(x, y, w, h)` at pyramid `level` (in level coordinates) for all channels
/// (if `channels_ptr` is null or `n_channels == 0`) or the specified `channels_ptr[0..n_channels]`.
/// Writes planar native-endian pixels into `out_ptr[0..out_len]`.
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_read_region(
    handle_id: u64,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    z: u32,
    t: u32,
    channels_ptr: *const u32,
    n_channels: u32,
    out_ptr: *mut u8,
    out_len: usize,
) -> i32 {
    crate::init_rayon_once();
    if out_ptr.is_null() || w == 0 || h == 0 {
        return -1;
    }
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    let channels: Vec<u32> = if channels_ptr.is_null() || n_channels == 0 {
        (0..handle.meta.size_c).collect()
    } else {
        unsafe { std::slice::from_raw_parts(channels_ptr, n_channels as usize).to_vec() }
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
    // Fast path: ANY full OR sub-region read at preferred_overview_level() (for ANY channel subset)
    // slices directly from off-heap OVERVIEW_RAM / local NVMe .qpov without polluting TILE_RAM!
    let ov_lvl = handle.preferred_overview_level();
    if (level as usize) == ov_lvl && z < handle.meta.size_z && t < handle.meta.size_t {
        let lvl = &handle.levels[ov_lvl];
        if x.checked_add(w).is_some_and(|x1| x1 <= lvl.meta.width)
            && y.checked_add(h).is_some_and(|y1| y1 <= lvl.meta.height)
            && channels.iter().all(|&c| c < handle.meta.size_c)
        {
            let bps = handle.meta.bytes_per_sample as usize;
            let dst_plane_opt = (w as usize)
                .checked_mul(h as usize)
                .and_then(|px| px.checked_mul(bps));
            let total_out_opt = dst_plane_opt.and_then(|pb| pb.checked_mul(channels.len()));
            if let (Some(dst_plane_bytes), Some(total_out)) = (dst_plane_opt, total_out_opt) {
                if out.len() >= total_out {
                    let full_req = x == 0 && y == 0 && w == lvl.meta.width && h == lvl.meta.height;
                    let ov_opt = crate::cache::get_overview_ram(handle_id, z, t).or_else(|| {
                        if ov_lvl > 0 || full_req {
                            handle.get_or_load_overview(handle_id, z, t).ok()
                        } else {
                            None
                        }
                    });
                    if let Some(ov) = ov_opt {
                        if ov.width == lvl.meta.width
                            && ov.height == lvl.meta.height
                            && ov.pixel_type_code == handle.meta.pixel_type_code
                            && ov.bytes_per_sample == handle.meta.bytes_per_sample
                        {
                            let ov_w = ov.width as usize;
                            let ov_h = ov.height as usize;
                            let ov_plane_bytes = ov_w * ov_h * bps;
                            if full_req
                                && channels.len() == (ov.size_c as usize)
                                && channels.iter().enumerate().all(|(i, &c)| c as usize == i)
                            {
                                out[..ov.planes.len()].copy_from_slice(&ov.planes);
                            } else if full_req {
                                for (ci, &c) in channels.iter().enumerate() {
                                    let src = &ov.planes
                                        [(c as usize) * ov_plane_bytes..(c as usize + 1) * ov_plane_bytes];
                                    out[ci * dst_plane_bytes..(ci + 1) * dst_plane_bytes]
                                        .copy_from_slice(src);
                                }
                            } else {
                                let src_stride = ov_w * bps;
                                let dst_stride = (w as usize) * bps;
                                let x_byte_off = (x as usize) * bps;
                                let y0 = y as usize;
                                let hh = h as usize;
                                for (ci, &c) in channels.iter().enumerate() {
                                    let src_plane = &ov.planes
                                        [(c as usize) * ov_plane_bytes..(c as usize + 1) * ov_plane_bytes];
                                    let dst_plane =
                                        &mut out[ci * dst_plane_bytes..(ci + 1) * dst_plane_bytes];
                                    if w == ov.width {
                                        let s0 = y0 * src_stride;
                                        dst_plane.copy_from_slice(&src_plane[s0..s0 + dst_plane_bytes]);
                                    } else {
                                        for ry in 0..hh {
                                            let s0 = (y0 + ry) * src_stride + x_byte_off;
                                            let d0 = ry * dst_stride;
                                            dst_plane[d0..d0 + dst_stride]
                                                .copy_from_slice(&src_plane[s0..s0 + dst_stride]);
                                        }
                                    }
                                }
                            }
                            return 0;
                        }
                    }
                }
            }
        }
    }
    // Fast path: if reading a valid full OR edge tile on a tiled level, hit or warm off-heap TILE_RAM!
    let exact_tile_key: Option<(TileCacheKey, u32, u32)> = handle.levels.get(level as usize).and_then(|lvl| {
        let tw = lvl.meta.tile_width;
        let th = lvl.meta.tile_height;
        if tw > 0
            && th > 0
            && x < lvl.meta.width
            && y < lvl.meta.height
            && x % tw == 0
            && y % th == 0
            && w > 0
            && h > 0
            && w <= tw
            && h <= th
            && lvl.planes.first().is_some_and(|ifd| ifd.is_tiled && ifd.tile_width == tw && ifd.tile_height == th)
        {
            let edge_w = (lvl.meta.width - x).min(tw);
            let edge_h = (lvl.meta.height - y).min(th);
            if w >= edge_w && h >= edge_h {
                Some((
                    TileCacheKey {
                        handle_id,
                        level,
                        tx: x / tw,
                        ty: y / th,
                        z,
                        t,
                    },
                    w,
                    h,
                ))
            } else {
                None
            }
        } else {
            None
        }
    });

    let bps = handle.meta.bytes_per_sample as usize;
    let plane_bytes = (w as usize) * (h as usize) * bps;
    if let Some((key, cache_w, cache_h)) = exact_tile_key {
        if out.len() >= plane_bytes * channels.len() {
            if let Some(cached) = get_tile_ram(key) {
                if cached.width >= cache_w
                    && cached.height >= cache_h
                    && cached.pixel_type_code == handle.meta.pixel_type_code
                    && channels
                        .iter()
                        .all(|&c| cached.channels.get(c as usize).and_then(|o| o.as_ref()).is_some())
                {
                    if cached.width == cache_w && cached.height == cache_h {
                        let ok = channels.iter().all(|&c| {
                            cached.channels[c as usize]
                                .as_ref()
                                .is_some_and(|src| src.len() >= plane_bytes)
                        });
                        if ok {
                            for (ci, &c) in channels.iter().enumerate() {
                                let src = cached.channels[c as usize].as_ref().unwrap();
                                out[ci * plane_bytes..(ci + 1) * plane_bytes]
                                    .copy_from_slice(&src[..plane_bytes]);
                            }
                            return 0;
                        }
                    } else {
                        let src_stride = (cached.width as usize) * bps;
                        let dst_stride = (cache_w as usize) * bps;
                        let ok = channels.iter().all(|&c| {
                            cached.channels[c as usize]
                                .as_ref()
                                .is_some_and(|src| src.len() >= (cache_h as usize) * src_stride)
                        });
                        if ok {
                            for (ci, &c) in channels.iter().enumerate() {
                                let src = cached.channels[c as usize].as_ref().unwrap();
                                let dst_plane = &mut out[ci * plane_bytes..(ci + 1) * plane_bytes];
                                for ry in 0..(cache_h as usize) {
                                    let s0 = ry * src_stride;
                                    let d0 = ry * dst_stride;
                                    dst_plane[d0..d0 + dst_stride]
                                        .copy_from_slice(&src[s0..s0 + dst_stride]);
                                }
                            }
                            return 0;
                        }
                    }
                }
            }
        }
    }

    match handle.read_level_region(level as usize, x, y, w, h, z, t, &channels, out) {
        Ok(()) => {
            if let Some((key, cache_w, cache_h)) = exact_tile_key {
                let total_tile_bytes = plane_bytes.saturating_mul(channels.len());
                if total_tile_bytes > 0 && total_tile_bytes <= tile_ram_cap_bytes() / 4 {
                    let mut pairs = Vec::with_capacity(channels.len());
                    for (ci, &c) in channels.iter().enumerate() {
                        let plane_vec = out[ci * plane_bytes..(ci + 1) * plane_bytes].to_vec();
                        pairs.push((c, Arc::new(plane_vec)));
                    }
                    let _ = merge_tile_ram(
                        key,
                        cache_w,
                        cache_h,
                        handle.meta.pixel_type_code,
                        handle.meta.size_c,
                        pairs,
                    );
                }
            }
            0
        }
        Err(e) => {
            set_last_error(e);
            -3
        }
    }
}

/// Compute per-channel histograms and auto-contrast min/max in parallel in Rust.
/// Returns JSON array of `ChannelStatsJson` (caller frees with `qupath_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_channel_stats_json(
    handle_id: u64,
    z: u32,
    t: u32,
    saturation: f64,
) -> *mut c_char {
    crate::init_rayon_once();
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return std::ptr::null_mut();
    };
    if (saturation - 0.01).abs() < 1e-4 {
        return match handle.get_or_load_overview(handle_id, z, t) {
            Ok(ov) => string_to_c(ov.stats_json.clone()),
            Err(_) => std::ptr::null_mut(),
        };
    }
    match handle.compute_channel_stats(handle_id, z, t, saturation) {
        Ok(stats) => serde_json::to_string(&stats)
            .map(string_to_c)
            .unwrap_or(std::ptr::null_mut()),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Non-blocking RAM-only check whether `(handle_id, z, t)` overview is currently resident in `OVERVIEW_RAM`.
/// Returns `1` if resident, `0` otherwise. NEVER performs disk or SMB I/O!
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_is_overview_in_ram(handle_id: u64, z: u32, t: u32) -> i32 {
    if crate::cache::is_overview_in_ram(handle_id, z, t) { 1 } else { 0 }
}

/// Warm the overview planes + channel stats into Rust off-heap RAM and local NVMe cache using the
/// dedicated background I/O pool (never blocking foreground tile reads on `io_pool()`).
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_preload_overview(handle_id: u64, z: u32, t: u32) -> i32 {
    crate::init_rayon_once();
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    match handle.get_or_load_overview_bg(handle_id, z, t) {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(e);
            -3
        }
    }
}

/// Write `[level, width, height]` of the preferred overview level into `out_dims[0..3]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_overview_dims(handle_id: u64, out_dims: *mut u32) -> i32 {
    if out_dims.is_null() {
        return -1;
    }
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    let lvl = handle.preferred_overview_level();
    let m = &handle.levels[lvl].meta;
    let slice = unsafe { std::slice::from_raw_parts_mut(out_dims, 3) };
    slice[0] = lvl as u32;
    slice[1] = m.width;
    slice[2] = m.height;
    0
}

/// Zero-copy direct compositor on Rust off-heap resident overview planes!
/// Eliminates Java `float[][]` allocation and 100+ MB FFM plane copies on slide switch & channel toggle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_composite_overview(
    handle_id: u64,
    z: u32,
    t: u32,
    ch_indices_ptr: *const u32,
    n_sel: u32,
    mins_ptr: *const f32,
    maxs_ptr: *const f32,
    colors_ptr: *const u32,
    invert: u32,
    gamma: f32,
    dst_w: u32,
    dst_h: u32,
    out_rgb_ptr: *mut u32,
) -> i32 {
    crate::init_rayon_once();
    if out_rgb_ptr.is_null() || dst_w == 0 || dst_h == 0 {
        return -1;
    }
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    let ov = match handle.get_or_load_overview(handle_id, z, t) {
        Ok(o) => o,
        Err(e) => {
            set_last_error(e);
            return -3;
        }
    };
    let n = n_sel as usize;
    let ch_indices = if n == 0 || ch_indices_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(ch_indices_ptr, n) }
    };
    let mins = if n == 0 || mins_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(mins_ptr, n) }
    };
    let maxs = if n == 0 || maxs_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(maxs_ptr, n) }
    };
    let colors = if n == 0 || colors_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(colors_ptr, n) }
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, (dst_w as usize) * (dst_h as usize)) };
    match crate::compositor::composite_overview_planes(
        &ov,
        ch_indices,
        mins,
        maxs,
        colors,
        invert != 0,
        gamma,
        dst_w,
        dst_h,
        out,
    ) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -4
        }
    }
}

#[allow(clippy::too_many_arguments)]
unsafe fn qupath_tiff_composite_tile_impl(
    handle_id: i64,
    level: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    z: i32,
    t: i32,
    ch_indices: *const i32,
    n_ch: i32,
    mins: *const f32,
    maxs: *const f32,
    colors: *const i32,
    invert: i32,
    gamma: f32,
    dst_w: i32,
    dst_h: i32,
    out_argb: *mut i32,
    cache_only: bool,
) -> i32 {
    crate::init_rayon_once();
    if out_argb.is_null()
        || handle_id <= 0
        || level < 0
        || x < 0
        || y < 0
        || w <= 0
        || h <= 0
        || z < 0
        || t < 0
        || n_ch < 0
        || dst_w <= 0
        || dst_h <= 0
    {
        return -1;
    }
    let hid = handle_id as u64;
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&hid).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };

    let n = n_ch as usize;
    let out_len = match (dst_w as usize).checked_mul(dst_h as usize) {
        Some(v) if v > 0 => v,
        _ => return -1,
    };
    let out_u32 = unsafe { std::slice::from_raw_parts_mut(out_argb as *mut u32, out_len) };

    if n == 0 {
        out_u32.fill(if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 });
        return 0;
    }
    if ch_indices.is_null() || mins.is_null() || maxs.is_null() || colors.is_null() {
        return -1;
    }

    let raw_ch = unsafe { std::slice::from_raw_parts(ch_indices, n) };
    let mins_slice = unsafe { std::slice::from_raw_parts(mins, n) };
    let maxs_slice = unsafe { std::slice::from_raw_parts(maxs, n) };
    let colors_u32 = unsafe { std::slice::from_raw_parts(colors as *const u32, n) };

    // Convert validated i32 channel indices to u32 on stack for <= 64 channels
    let mut stack_ch = [0u32; 64];
    let mut heap_ch: Vec<u32> = Vec::new();
    let ch_u32: &[u32] = if n <= 64 {
        for i in 0..n {
            if raw_ch[i] < 0 {
                return -1;
            }
            stack_ch[i] = raw_ch[i] as u32;
        }
        &stack_ch[..n]
    } else {
        heap_ch.reserve(n);
        for &c in raw_ch {
            if c < 0 {
                return -1;
            }
            heap_ch.push(c as u32);
        }
        &heap_ch
    };

    match handle.composite_tile_region_inner(
        hid,
        level as usize,
        x as u32,
        y as u32,
        w as u32,
        h as u32,
        z as u32,
        t as u32,
        ch_u32,
        mins_slice,
        maxs_slice,
        colors_u32,
        invert != 0,
        gamma,
        dst_w as u32,
        dst_h as u32,
        out_u32,
        cache_only,
    ) {
        Ok(()) => 0,
        Err(CompositeTileError::CacheMiss) => -5,
        Err(CompositeTileError::Error(e)) => {
            set_last_error(e);
            -4
        }
    }
}

/// Zero-copy direct tile/region compositor backed by Rust's off-heap LRU decoded tile plane cache!
/// Decodes ONLY requested `ch_indices` on cache miss (skipping unused channels completely) and
/// recomposites zoomed-in B&C slider drags from off-heap RAM in `< 2 ms` with zero Java GC pressure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_composite_tile(
    handle_id: i64,
    level: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    z: i32,
    t: i32,
    ch_indices: *const i32,
    n_ch: i32,
    mins: *const f32,
    maxs: *const f32,
    colors: *const i32,
    invert: i32,
    gamma: f32,
    dst_w: i32,
    dst_h: i32,
    out_argb: *mut i32,
) -> i32 {
    unsafe {
        qupath_tiff_composite_tile_impl(
            handle_id, level, x, y, w, h, z, t, ch_indices, n_ch, mins, maxs, colors, invert,
            gamma, dst_w, dst_h, out_argb, false,
        )
    }
}

/// Pure RAM-only tile/region compositor backed strictly by `TILE_RAM` / `OVERVIEW_RAM`.
/// NEVER touches `io_pool()`, `bg_io_pool()`, disk, SMB, or TIFF decompression!
/// Returns `0` on full cache hit (including edge tiles), or `-5` immediately if ANY tile/channel is missing.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_composite_tile_cached(
    handle_id: i64,
    level: i32,
    x: i32,
    y: i32,
    w: i32,
    h: i32,
    z: i32,
    t: i32,
    ch_indices: *const i32,
    n_ch: i32,
    mins: *const f32,
    maxs: *const f32,
    colors: *const i32,
    invert: i32,
    gamma: f32,
    dst_w: i32,
    dst_h: i32,
    out_argb: *mut i32,
) -> i32 {
    unsafe {
        qupath_tiff_composite_tile_impl(
            handle_id, level, x, y, w, h, z, t, ch_indices, n_ch, mins, maxs, colors, invert,
            gamma, dst_w, dst_h, out_argb, true,
        )
    }
}

/// Close/evict a TIFF handle from the cache (note: keeping handles cached speeds up file stepping).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_close(handle_id: u64) {
    crate::cache::evict_handle_ram(handle_id);
    evict_handle_tile_ram(handle_id);
    let (removed_id, removed_keys) = {
        let mut reg = registry().write();
        let r1 = reg.by_id.remove(&handle_id);
        let mut r2 = Vec::new();
        if r1.is_some() {
            let keys: Vec<(String, usize)> = reg
                .by_key
                .iter()
                .filter_map(|(k, (id, _))| if *id == handle_id { Some(k.clone()) } else { None })
                .collect();
            for k in keys {
                if let Some(entry) = reg.by_key.remove(&k) {
                    r2.push(entry);
                }
            }
        }
        (r1, r2)
    };
    // Drop TiffHandle (and close OS/SMB File handles) strictly outside global RwLock::write()!
    drop(removed_id);
    drop(removed_keys);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::{CStr, CString};
    use std::io::Write;

    #[test]
    fn imagej_calibration_requires_an_explicit_physical_unit() {
        for unit in ["µm", "μm", r"\u00B5m", "um", "micron"] {
            let desc = format!("ImageJ=1.53f\r\nunit={unit}\r\n");
            assert_eq!(imagej_unit_microns(&desc), Some(1.0));
        }
        assert_eq!(imagej_unit_microns("ImageJ=1\nunit=nm"), Some(0.001));
        assert_eq!(imagej_unit_microns("ImageJ=1\nunit=pixel"), None);
        assert_eq!(imagej_unit_microns("TIFF\nunit=um"), None);
    }

    #[test]
    fn ome_series_discovery_does_not_mix_plane_mappings() {
        let xml = r#"<OME><Image><Pixels SizeX="11" SizeY="7"><TiffData IFD="0"/></Pixels></Image>
            <Image><Pixels SizeX="22" SizeY="14"><TiffData IFD="2"/></Pixels></Image></OME>"#;
        for (index, width, offset) in [(0, 11, 0), (1, 22, 2)] {
            let series = parse_ome_xml(xml, index).unwrap();
            assert!(series.multiple_series);
            assert_eq!(series.size_x, width);
            assert_eq!(series.tiff_data_first_ifd, Some(offset));
        }
        assert!(parse_ome_xml(xml, 2).is_none());
    }

    fn make_req(idx: usize, off: u64, count: u64) -> BlockReq {
        BlockReq {
            block_idx: idx,
            off,
            count,
            bx: 0,
            by: idx as u32,
            block_w: 16,
            block_h: 16,
        }
    }

    #[test]
    fn coalesce_sorts_merges_and_caps_chunks() {
        let mut reqs = vec![
            make_req(2, 500_000, 10_000),              // far jump (> 64 KiB gap)
            make_req(0, 1_000, 4_000),                 // chunk 0 start
            make_req(1, 10_000, 4_000),                // 5 KiB gap -> merge with chunk 0
            make_req(3, 520_000, 3_900_000),           // 10 KiB gap -> total 3_920_000 <= 4 MiB -> merge with chunk 1
            make_req(4, 4_425_000, 400_000),           // 5 KiB gap but total 4_325_000 > 4 MiB (4_194_304) -> new chunk 2
        ];
        let chunks = coalesce_blocks(&mut reqs);
        assert_eq!(chunks.len(), 3);
        assert_eq!((chunks[0].start_off, chunks[0].end_off, chunks[0].block_range.clone()), (1_000, 14_000, 0..2));
        assert_eq!((chunks[1].start_off, chunks[1].end_off, chunks[1].block_range.clone()), (500_000, 4_420_000, 2..4));
        assert_eq!((chunks[2].start_off, chunks[2].end_off, chunks[2].block_range.clone()), (4_425_000, 4_825_000, 4..5));
    }

    #[test]
    fn buffered_range_reader_forward_backward_and_bypass() {
        let path = std::env::temp_dir().join(format!("qupath_test_buf_reader_{}.bin", std::process::id()));
        let len = 200_000usize;
        let data: Vec<u8> = (0..len).map(|i| ((i * 31 + 7) & 0xFF) as u8).collect();
        std::fs::write(&path, &data).unwrap();
        let file = File::open(&path).unwrap();
        let mut r = BufferedRangeReader::new(&file, len as u64);

        let mut tmp = vec![0u8; 64];
        r.read_exact_at(100, &mut tmp).unwrap();
        assert_eq!(&tmp[..], &data[100..164]);

        // Hit inside same 64 KiB window
        r.read_exact_at(40_000, &mut tmp).unwrap();
        assert_eq!(&tmp[..], &data[40_000..40_064]);

        // Jump forward, then backward (triggers 16 KiB look-behind)
        r.read_exact_at(120_000, &mut tmp).unwrap();
        assert_eq!(&tmp[..], &data[120_000..120_064]);
        r.read_exact_at(110_000, &mut tmp).unwrap();
        assert_eq!(&tmp[..], &data[110_000..110_064]);

        // Large read (> 64 KiB) bypasses window cleanly
        let mut big = vec![0u8; 80_000];
        r.read_exact_at(50_000, &mut big).unwrap();
        assert_eq!(&big[..], &data[50_000..130_000]);

        drop(file);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn histogram_resaturation_matches_full_pixel_scan() {
        let mut raw = Vec::with_capacity(4096 * 2);
        for i in 0u16..4096u16 {
            let v = (i.wrapping_mul(17) % 1000) + 10;
            raw.extend_from_slice(&v.to_ne_bytes());
        }
        let base = compute_single_channel_stats(&raw, PIXEL_UINT16, 0.01);
        for sat in [0.001, 0.005, 0.05, 0.1] {
            let full = compute_single_channel_stats(&raw, PIXEL_UINT16, sat);
            let (dmin, dmax) = display_range_from_histogram(base.min, base.max, &base.counts, sat);
            assert!((full.display_min - dmin).abs() < 1e-12);
            assert!((full.display_max - dmax).abs() < 1e-12);
        }
    }

    #[test]
    fn thread_local_last_error_is_isolated() {
        set_last_error("main-thread-err".into());
        let child_res = std::thread::spawn(|| {
            // Fresh thread has no error yet
            assert!(qupath_tiff_last_error().is_null());
            set_last_error("child-thread-err".into());
            let ptr = qupath_tiff_last_error();
            let s = unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() };
            unsafe { crate::qupath_free_string(ptr) };
            s
        })
        .join()
        .unwrap();
        assert_eq!(child_res, "child-thread-err");

        let ptr = qupath_tiff_last_error();
        let main_s = unsafe { CStr::from_ptr(ptr).to_string_lossy().into_owned() };
        unsafe { crate::qupath_free_string(ptr) };
        assert_eq!(main_s, "main-thread-err");
    }

    #[test]
    fn fail_fast_codec_and_negative_cache() {
        // Build a minimal Classic Little-Endian TIFF with IFD0 compression=33003 (unsupported JPEG2000)
        // and bogus ImageDescription offset that would fail with OOB if fail-fast didn't trigger first!
        let path = std::env::temp_dir().join(format!("qupath_test_failfast_{}.tif", std::process::id()));
        let mut f = File::create(&path).unwrap();
        // Header: "II", 42, IFD offset = 8
        f.write_all(b"II").unwrap();
        f.write_all(&42u16.to_le_bytes()).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap();
        // IFD0: 4 entries (Width, Length, Compression=33003, ImageDescription pointing to bogus offset 999999)
        f.write_all(&4u16.to_le_bytes()).unwrap();
        let write_entry = |f: &mut File, tag: u16, ty: u16, count: u32, val: u32| {
            f.write_all(&tag.to_le_bytes()).unwrap();
            f.write_all(&ty.to_le_bytes()).unwrap();
            f.write_all(&count.to_le_bytes()).unwrap();
            f.write_all(&val.to_le_bytes()).unwrap();
        };
        write_entry(&mut f, TAG_IMAGE_WIDTH, 4, 1, 100);
        write_entry(&mut f, TAG_IMAGE_LENGTH, 4, 1, 100);
        write_entry(&mut f, TAG_COMPRESSION, 3, 1, 33003);
        write_entry(&mut f, TAG_IMAGE_DESCRIPTION, 2, 1000, 999_999); // would fail OOB if read!
        f.write_all(&0u32.to_le_bytes()).unwrap(); // next IFD = 0
        f.flush().unwrap();
        drop(f);

        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let mut err_ptr: *mut c_char = std::ptr::null_mut();
        let h1 = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, &mut err_ptr) };
        assert_eq!(h1, 0);
        assert!(!err_ptr.is_null());
        let err1 = unsafe { CStr::from_ptr(err_ptr).to_string_lossy().into_owned() };
        unsafe { crate::qupath_free_string(err_ptr) };
        assert!(err1.contains("Unsupported TIFF compression 33003"), "got: {err1}");

        // Delete file and retry: negative cache should return the same cached error immediately!
        let _ = std::fs::remove_file(&path);
        let mut err_ptr2: *mut c_char = std::ptr::null_mut();
        let h2 = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, &mut err_ptr2) };
        assert_eq!(h2, 0);
        assert!(!err_ptr2.is_null());
        let err2 = unsafe { CStr::from_ptr(err_ptr2).to_string_lossy().into_owned() };
        unsafe { crate::qupath_free_string(err_ptr2) };
        assert_eq!(err1, err2);
    }

    #[test]
    fn giant_single_level_tiff_rejected_for_overview_cache() {
        // Minimal single-level 5000x4000 (20_000_000 px > 16_000_000) uncompressed TIFF
        let path = std::env::temp_dir().join(format!("qupath_test_giant_{}.tif", std::process::id()));
        let mut f = File::create(&path).unwrap();
        f.write_all(b"II").unwrap();
        f.write_all(&42u16.to_le_bytes()).unwrap();
        f.write_all(&8u32.to_le_bytes()).unwrap();
        f.write_all(&5u16.to_le_bytes()).unwrap();
        let write_entry = |f: &mut File, tag: u16, ty: u16, count: u32, val: u32| {
            f.write_all(&tag.to_le_bytes()).unwrap();
            f.write_all(&ty.to_le_bytes()).unwrap();
            f.write_all(&count.to_le_bytes()).unwrap();
            f.write_all(&val.to_le_bytes()).unwrap();
        };
        write_entry(&mut f, TAG_IMAGE_WIDTH, 4, 1, 5000);
        write_entry(&mut f, TAG_IMAGE_LENGTH, 4, 1, 4000);
        write_entry(&mut f, TAG_BITS_PER_SAMPLE, 3, 1, 8);
        write_entry(&mut f, TAG_COMPRESSION, 3, 1, 1);
        write_entry(&mut f, TAG_SAMPLES_PER_PIXEL, 3, 1, 1);
        f.write_all(&0u32.to_le_bytes()).unwrap();
        f.flush().unwrap();
        drop(f);

        let handle = TiffHandle::open(path.to_str().unwrap(), 0).unwrap();
        let err = handle.get_or_load_overview(999_999, 0, 0).err().unwrap();
        assert!(err.contains("lowest level too large for overview cache"), "got: {err}");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn coalesced_stripped_read_and_single_flight_overview() {
        // Minimal 16x16 u8 stripped TIFF with 4 strips (4 rows each = 64 bytes/strip)
        let path = std::env::temp_dir().join(format!("qupath_test_strips_{}.tif", std::process::id()));
        let mut buf: Vec<u8> = Vec::new();
        // Header: "II", 42, IFD offset = 8
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        // IFD at offset 8: 8 entries -> 2 + 8*12 + 4 = 102 bytes -> ends at 110
        let strip_offsets_off = 112u32;
        let strip_counts_off = 128u32;
        let data_off = 144u32;

        buf.extend_from_slice(&8u16.to_le_bytes());
        let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            b.extend_from_slice(&tag.to_le_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&count.to_le_bytes());
            b.extend_from_slice(&val.to_le_bytes());
        };
        push_entry(&mut buf, TAG_IMAGE_WIDTH, 4, 1, 16);
        push_entry(&mut buf, TAG_IMAGE_LENGTH, 4, 1, 16);
        push_entry(&mut buf, TAG_BITS_PER_SAMPLE, 3, 1, 8);
        push_entry(&mut buf, TAG_COMPRESSION, 3, 1, 1);
        push_entry(&mut buf, TAG_STRIP_OFFSETS, 4, 4, strip_offsets_off);
        push_entry(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, 1);
        push_entry(&mut buf, TAG_ROWS_PER_STRIP, 4, 1, 4);
        push_entry(&mut buf, TAG_STRIP_BYTE_COUNTS, 4, 4, strip_counts_off);
        buf.extend_from_slice(&0u32.to_le_bytes()); // next IFD = 0
        buf.resize(strip_offsets_off as usize, 0);
        for s in 0u32..4 {
            buf.extend_from_slice(&(data_off + s * 64).to_le_bytes());
        }
        assert_eq!(buf.len(), strip_counts_off as usize);
        for _ in 0..4 {
            buf.extend_from_slice(&64u32.to_le_bytes());
        }
        assert_eq!(buf.len(), data_off as usize);
        let expected: Vec<u8> = (0u16..256).map(|i| i as u8).collect();
        buf.extend_from_slice(&expected);
        std::fs::write(&path, &buf).unwrap();

        let handle = Arc::new(TiffHandle::open(path.to_str().unwrap(), 0).unwrap());
        // Read full region via coalesced stripped reader on IO_POOL
        let mut out = vec![0u8; 256];
        handle.read_level_region(0, 0, 0, 16, 16, 0, 0, &[0], &mut out).unwrap();
        assert_eq!(out, expected);

        // Concurrent get_or_load_overview (single-flight deduplication)
        let hid = 888_001u64;
        let h1 = Arc::clone(&handle);
        let h2 = Arc::clone(&handle);
        let t1 = std::thread::spawn(move || h1.get_or_load_overview(hid, 0, 0).unwrap());
        let t2 = std::thread::spawn(move || h2.get_or_load_overview(hid, 0, 0).unwrap());
        let ov1 = t1.join().unwrap();
        let ov2 = t2.join().unwrap();
        assert!(Arc::ptr_eq(&ov1, &ov2), "single-flight should share exact same Arc<OverviewData>");
        assert_eq!(ov1.planes, expected);

        // Histogram-based saturation recomputation works without pixel rescan
        let st = handle.compute_channel_stats(hid, 0, 0, 0.05).unwrap();
        assert_eq!(st.len(), 1);
        assert!(st[0].display_min >= 0.0 && st[0].display_max <= 255.0);

        crate::cache::evict_handle_ram(hid);
        let _ = std::fs::remove_file(&path);
    }

    fn reverse_predictor_3_scalar_ref(buf: &mut [u8], w: usize, h: usize, samples: usize, bps: usize) {
        let row_elems = w * samples;
        let stride = row_elems * bps;
        let mut tmp = vec![0u8; stride];
        for y in 0..h {
            let row = &mut buf[y * stride..(y + 1) * stride];
            for i in samples..stride {
                row[i] = row[i].wrapping_add(row[i - samples]);
            }
            if cfg!(target_endian = "little") {
                for e in 0..row_elems {
                    for b in 0..bps {
                        tmp[e * bps + (bps - 1 - b)] = row[b * row_elems + e];
                    }
                }
            } else {
                for e in 0..row_elems {
                    for b in 0..bps {
                        tmp[e * bps + b] = row[b * row_elems + e];
                    }
                }
            }
            row.copy_from_slice(&tmp);
        }
    }

    fn encode_predictor_3_f32_tile(raw_ne: &[u8], w: usize, h: usize) -> Vec<u8> {
        let stride = w * 4;
        let mut out = vec![0u8; h * stride];
        for y in 0..h {
            let src_row = &raw_ne[y * stride..(y + 1) * stride];
            let dst_row = &mut out[y * stride..(y + 1) * stride];
            // Shuffle into 4 byte-planes (MSB plane 0 .. LSB plane 3)
            for e in 0..w {
                if cfg!(target_endian = "little") {
                    dst_row[e] = src_row[e * 4 + 3];
                    dst_row[w + e] = src_row[e * 4 + 2];
                    dst_row[2 * w + e] = src_row[e * 4 + 1];
                    dst_row[3 * w + e] = src_row[e * 4];
                } else {
                    dst_row[e] = src_row[e * 4];
                    dst_row[w + e] = src_row[e * 4 + 1];
                    dst_row[2 * w + e] = src_row[e * 4 + 2];
                    dst_row[3 * w + e] = src_row[e * 4 + 3];
                }
            }
            // Horizontal byte differencing right-to-left
            for i in (1..stride).rev() {
                dst_row[i] = dst_row[i].wrapping_sub(dst_row[i - 1]);
            }
        }
        out
    }

    fn encode_predictor_2_u16_le_tile(raw_ne: &[u8], w: usize, h: usize) -> Vec<u8> {
        let stride = w * 2;
        let mut out = vec![0u8; h * stride];
        for y in 0..h {
            let src_row = &raw_ne[y * stride..(y + 1) * stride];
            let dst_row = &mut out[y * stride..(y + 1) * stride];
            let mut prev = 0u16;
            for x in 0..w {
                let v = u16::from_ne_bytes([src_row[x * 2], src_row[x * 2 + 1]]);
                let diff = if x == 0 { v } else { v.wrapping_sub(prev) };
                prev = v;
                let le = diff.to_le_bytes();
                dst_row[x * 2] = le[0];
                dst_row[x * 2 + 1] = le[1];
            }
        }
        out
    }

    #[test]
    fn simd_reverse_predictor_3_matches_scalar_reference() {
        // Test random noisy 512x512 float32 tile + edge widths (non-multiples of 16)
        let mut rng: u64 = 0xD1B54A32D192ED03;
        let mut next_u8 = || -> u8 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 56) as u8
        };

        for &(w, h) in &[(1usize, 3usize), (7, 5), (15, 4), (16, 4), (17, 4), (33, 9), (512, 512), (513, 3)] {
            let len = w * h * 4;
            let orig: Vec<u8> = (0..len).map(|_| next_u8()).collect();

            let mut ref_buf = orig.clone();
            reverse_predictor_3_scalar_ref(&mut ref_buf, w, h, 1, 4);

            let mut simd_inplace = orig.clone();
            reverse_predictor_3(&mut simd_inplace, w, h, 1, 4);
            assert_eq!(simd_inplace, ref_buf, "in-place P3 mismatch for {w}x{h}");

            let mut src_into = orig.clone();
            let mut dst_into = vec![0u8; len];
            reverse_predictor_3_into(&mut src_into, &mut dst_into, w, h, 1, 4);
            assert_eq!(dst_into, ref_buf, "into P3 mismatch for {w}x{h}");
        }

        // Generic fallback: (samples=3, bps=4) and (samples=1, bps=8)
        for &(w, h, samples, bps) in &[(23usize, 7usize, 3usize, 4usize), (37, 5, 1, 8)] {
            let len = w * h * samples * bps;
            let orig: Vec<u8> = (0..len).map(|_| next_u8()).collect();

            let mut ref_buf = orig.clone();
            reverse_predictor_3_scalar_ref(&mut ref_buf, w, h, samples, bps);

            let mut simd_inplace = orig.clone();
            reverse_predictor_3(&mut simd_inplace, w, h, samples, bps);
            assert_eq!(simd_inplace, ref_buf, "generic inplace P3 mismatch ({samples},{bps})");

            let mut src_into = orig.clone();
            let mut dst_into = vec![0u8; len];
            reverse_predictor_3_into(&mut src_into, &mut dst_into, w, h, samples, bps);
            assert_eq!(dst_into, ref_buf, "generic into P3 mismatch ({samples},{bps})");
        }
    }

    /// Build a valid Classic Little-Endian multi-channel tiled TIFF on disk with 2 channels,
    /// `img_w x img_h` divided into `tw x th` tiles.
    fn write_tiled_2ch_tiff(
        path: &Path,
        img_w: u32,
        img_h: u32,
        tw: u32,
        th: u32,
        bits_per_sample: u16,
        sample_format: u16,
        compression: u16,
        predictor: u16,
        encoded_tiles_per_ch: &[Vec<Vec<u8>>; 2],
    ) {
        let mut buf: Vec<u8> = Vec::new();
        // Header: II, 42, first IFD offset (patched below)
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // patch @ 4

        let mut ifd_offsets = [0u32; 2];
        let mut next_ptr_locs = [0usize; 2];

        for ch in 0..2 {
            let tiles = &encoded_tiles_per_ch[ch];
            let n_tiles = tiles.len() as u32;
            let mut tile_offs = Vec::with_capacity(tiles.len());
            let mut tile_cnts = Vec::with_capacity(tiles.len());
            for td in tiles {
                tile_offs.push(buf.len() as u32);
                tile_cnts.push(td.len() as u32);
                buf.extend_from_slice(td);
            }
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            let offs_array_off = buf.len() as u32;
            for &o in &tile_offs {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            let cnts_array_off = buf.len() as u32;
            for &c in &tile_cnts {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            ifd_offsets[ch] = buf.len() as u32;

            // 11 sorted TIFF tags
            buf.extend_from_slice(&11u16.to_le_bytes());
            let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
                b.extend_from_slice(&tag.to_le_bytes());
                b.extend_from_slice(&ty.to_le_bytes());
                b.extend_from_slice(&count.to_le_bytes());
                b.extend_from_slice(&val.to_le_bytes());
            };
            push_entry(&mut buf, TAG_IMAGE_WIDTH, 4, 1, img_w);
            push_entry(&mut buf, TAG_IMAGE_LENGTH, 4, 1, img_h);
            push_entry(&mut buf, TAG_BITS_PER_SAMPLE, 3, 1, bits_per_sample as u32);
            push_entry(&mut buf, TAG_COMPRESSION, 3, 1, compression as u32);
            push_entry(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, 1);
            push_entry(&mut buf, TAG_PREDICTOR, 3, 1, predictor as u32);
            push_entry(&mut buf, TAG_TILE_WIDTH, 4, 1, tw);
            push_entry(&mut buf, TAG_TILE_LENGTH, 4, 1, th);
            push_entry(&mut buf, TAG_TILE_OFFSETS, 4, n_tiles, offs_array_off);
            push_entry(&mut buf, TAG_TILE_BYTE_COUNTS, 4, n_tiles, cnts_array_off);
            push_entry(&mut buf, TAG_SAMPLE_FORMAT, 3, 1, sample_format as u32);
            next_ptr_locs[ch] = buf.len();
            buf.extend_from_slice(&0u32.to_le_bytes());
        }

        buf[4..8].copy_from_slice(&ifd_offsets[0].to_le_bytes());
        let loc0 = next_ptr_locs[0];
        buf[loc0..loc0 + 4].copy_from_slice(&ifd_offsets[1].to_le_bytes());
        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn decoupled_read_parity_deflate_p3_zstd_p3_lzw_multitile() {
        let img_w = 64u32;
        let img_h = 64u32;
        let tw = 32u32;
        let th = 32u32;
        let pid = std::process::id();

        // Build ground-truth 2-channel 64x64 FLOAT32 planes
        let mut f32_full: [Vec<u8>; 2] = [vec![0u8; 64 * 64 * 4], vec![0u8; 64 * 64 * 4]];
        for ch in 0..2 {
            for y in 0..64usize {
                for x in 0..64usize {
                    let val = ((x as f32) * 3.25 + (y as f32) * 1.75 + (ch as f32) * 123.5) * 0.5;
                    let off = (y * 64 + x) * 4;
                    f32_full[ch][off..off + 4].copy_from_slice(&val.to_ne_bytes());
                }
            }
        }

        // Split into 2x2 tiles of 32x32, apply P3, and compress with Deflate (8) and Zstd (50000)
        let mut deflate_tiles: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        let mut zstd_tiles: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            for ty in 0..2usize {
                for tx in 0..2usize {
                    let mut tile_raw = vec![0u8; 32 * 32 * 4];
                    for ry in 0..32usize {
                        let s = ((ty * 32 + ry) * 64 + tx * 32) * 4;
                        let d = ry * 32 * 4;
                        tile_raw[d..d + 32 * 4].copy_from_slice(&f32_full[ch][s..s + 32 * 4]);
                    }
                    let p3 = encode_predictor_3_f32_tile(&tile_raw, 32, 32);

                    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                    enc.write_all(&p3).unwrap();
                    deflate_tiles[ch].push(enc.finish().unwrap());

                    zstd_tiles[ch].push(zstd::bulk::compress(&p3, 1).unwrap());
                }
            }
        }

        // Build ground-truth 2-channel 64x64 UINT16 planes + LZW (5) + Predictor 2
        let mut u16_full: [Vec<u8>; 2] = [vec![0u8; 64 * 64 * 2], vec![0u8; 64 * 64 * 2]];
        for ch in 0..2 {
            for y in 0..64usize {
                for x in 0..64usize {
                    let val = ((x * 131 + y * 57 + ch * 1009) & 0xFFFF) as u16;
                    let off = (y * 64 + x) * 2;
                    u16_full[ch][off..off + 2].copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
        let mut lzw_tiles: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            for ty in 0..2usize {
                for tx in 0..2usize {
                    let mut tile_raw = vec![0u8; 32 * 32 * 2];
                    for ry in 0..32usize {
                        let s = ((ty * 32 + ry) * 64 + tx * 32) * 2;
                        let d = ry * 32 * 2;
                        tile_raw[d..d + 32 * 2].copy_from_slice(&u16_full[ch][s..s + 32 * 2]);
                    }
                    let p2 = encode_predictor_2_u16_le_tile(&tile_raw, 32, 32);
                    let mut lzw_enc = weezl::encode::Encoder::with_tiff_size_switch(weezl::BitOrder::Msb, 8);
                    lzw_tiles[ch].push(lzw_enc.encode(&p2).unwrap());
                }
            }
        }

        let cases: [(&str, u16, u16, u16, u16, &[Vec<Vec<u8>>; 2], &[Vec<u8>; 2], usize); 3] = [
            ("deflate_p3", 32, 3, 8, 3, &deflate_tiles, &f32_full, 4),
            ("zstd_p3", 32, 3, 50000, 3, &zstd_tiles, &f32_full, 4),
            ("lzw_p2", 16, 1, 5, 2, &lzw_tiles, &u16_full, 2),
        ];

        for (label, bits, sf, comp, pred, tiles, full_truth, bps) in cases {
            let path = std::env::temp_dir().join(format!("qupath_test_decoupled_{label}_{pid}.tif"));
            write_tiled_2ch_tiff(&path, img_w, img_h, tw, th, bits, sf, comp, pred, tiles);
            let handle = TiffHandle::open(path.to_str().unwrap(), 0).unwrap();

            // 1. Exact single full tile fast path (zero-copy direct decode into dst)
            let mut single = vec![0u8; 32 * 32 * bps * 2];
            handle.read_level_region(0, 32, 32, 32, 32, 0, 0, &[0, 1], &mut single).unwrap();
            for ch in 0..2 {
                let plane = &single[ch * 32 * 32 * bps..(ch + 1) * 32 * 32 * bps];
                for ry in 0..32usize {
                    let exp_off = ((32 + ry) * 64 + 32) * bps;
                    let got_off = ry * 32 * bps;
                    assert_eq!(
                        &plane[got_off..got_off + 32 * bps],
                        &full_truth[ch][exp_off..exp_off + 32 * bps],
                        "{label}: exact single tile mismatch ch={ch} row={ry}"
                    );
                }
            }

            // 2. Full 2x2 multi-tile region across both channels
            let mut full_out = vec![0u8; 64 * 64 * bps * 2];
            handle.read_level_region(0, 0, 0, 64, 64, 0, 0, &[0, 1], &mut full_out).unwrap();
            assert_eq!(&full_out[..64 * 64 * bps], &full_truth[0][..], "{label}: full ch0 mismatch");
            assert_eq!(&full_out[64 * 64 * bps..], &full_truth[1][..], "{label}: full ch1 mismatch");

            // 3. Unaligned cross-tile crop (13, 19, 37, 29) spanning all 4 tiles
            let (cx, cy, cw, ch_h) = (13u32, 19u32, 37u32, 29u32);
            let mut crop_out = vec![0u8; (cw * ch_h) as usize * bps * 2];
            handle
                .read_level_region(0, cx, cy, cw, ch_h, 0, 0, &[0, 1], &mut crop_out)
                .unwrap();
            for ch in 0..2 {
                let plane = &crop_out[ch * (cw * ch_h) as usize * bps..(ch + 1) * (cw * ch_h) as usize * bps];
                for ry in 0..ch_h as usize {
                    let exp_off = ((cy as usize + ry) * 64 + cx as usize) * bps;
                    let got_off = ry * (cw as usize) * bps;
                    assert_eq!(
                        &plane[got_off..got_off + (cw as usize) * bps],
                        &full_truth[ch][exp_off..exp_off + (cw as usize) * bps],
                        "{label}: cross-tile crop mismatch ch={ch} row={ry}"
                    );
                }
            }

            let _ = std::fs::remove_file(&path);
        }
    }

    #[test]
    fn offheap_tile_cache_lazy_channel_composite_and_eviction() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("qupath_test_tile_cache_{pid}.tif"));

        let mut f32_full: [Vec<u8>; 2] = [vec![0u8; 64 * 64 * 4], vec![0u8; 64 * 64 * 4]];
        for ch in 0..2 {
            for y in 0..64usize {
                for x in 0..64usize {
                    let val = if ch == 0 { (x * 4) as f32 } else { (y * 4) as f32 };
                    let off = (y * 64 + x) * 4;
                    f32_full[ch][off..off + 4].copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
        let mut deflate_tiles: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            for ty in 0..2usize {
                for tx in 0..2usize {
                    let mut tile_raw = vec![0u8; 32 * 32 * 4];
                    for ry in 0..32usize {
                        let s = ((ty * 32 + ry) * 64 + tx * 32) * 4;
                        let d = ry * 32 * 4;
                        tile_raw[d..d + 32 * 4].copy_from_slice(&f32_full[ch][s..s + 32 * 4]);
                    }
                    let p3 = encode_predictor_3_f32_tile(&tile_raw, 32, 32);
                    let mut enc = flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                    enc.write_all(&p3).unwrap();
                    deflate_tiles[ch].push(enc.finish().unwrap());
                }
            }
        }
        write_tiled_2ch_tiff(&path, 64, 64, 32, 32, 32, 3, 8, 3, &deflate_tiles);

        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let hid = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, std::ptr::null_mut()) };
        assert!(hid > 0);

        // Step 1: Composite ONLY channel 0 on tile (0,0) -> ch 1 must NOT be decoded yet!
        let mut out_t0 = vec![0i32; 32 * 32];
        let ch0 = [0i32];
        let mins0 = [0.0f32];
        let maxs0 = [255.0f32];
        let cols0 = [0x00FF0000u32 as i32];
        let rc = unsafe {
            qupath_tiff_composite_tile(
                hid as i64, 0, 0, 0, 32, 32, 0, 0,
                ch0.as_ptr(), 1, mins0.as_ptr(), maxs0.as_ptr(), cols0.as_ptr(),
                0, 1.0, 32, 32, out_t0.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);

        let key00 = TileCacheKey { handle_id: hid, level: 0, tx: 0, ty: 0, z: 0, t: 0 };
        let cached0 = get_tile_ram(key00).expect("tile (0,0) should be cached");
        assert!(cached0.channels[0].is_some(), "ch0 should be cached");
        assert!(cached0.channels[1].is_none(), "unused ch1 should be skipped lazily");

        // Step 2: Composite BOTH channels [0, 1] on full 64x64 1:1 AND resampled 47x39 with invert+gamma
        let ch01 = [0i32, 1i32];
        let mins01 = [0.0f32, 0.0f32];
        let maxs01 = [255.0f32, 255.0f32];
        let cols01 = [0x00FF0000u32 as i32, 0x0000FF00u32 as i32];

        let mut out_full = vec![0i32; 64 * 64];
        let rc = unsafe {
            qupath_tiff_composite_tile(
                hid as i64, 0, 0, 0, 64, 64, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                0, 1.0, 64, 64, out_full.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);

        let cached01 = get_tile_ram(key00).expect("tile (0,0) should still be cached");
        assert!(cached01.channels[0].is_some() && cached01.channels[1].is_some());

        // Compare against overview compositor ground truth
        let mut combined = Vec::with_capacity(64 * 64 * 4 * 2);
        combined.extend_from_slice(&f32_full[0]);
        combined.extend_from_slice(&f32_full[1]);
        let ov = crate::cache::OverviewData {
            level: 0,
            width: 64,
            height: 64,
            size_c: 2,
            pixel_type_code: PIXEL_FLOAT32,
            bytes_per_sample: 4,
            is_rgb: false,
            planes: combined,
            stats: Vec::new(),
            stats_json: "[]".into(),
        };
        let mut ref_full = vec![0u32; 64 * 64];
        crate::compositor::composite_overview_planes(
            &ov, &[0, 1], &mins01, &maxs01, &[0x00FF0000, 0x0000FF00], false, 1.0, 64, 64, &mut ref_full,
        )
        .unwrap();
        let got_full_u32: Vec<u32> = out_full.iter().map(|&v| v as u32).collect();
        assert_eq!(got_full_u32, ref_full);

        // Resampled 47x39 with invert=1 and gamma=1.6
        let mut out_res = vec![0i32; 47 * 39];
        let rc = unsafe {
            qupath_tiff_composite_tile(
                hid as i64, 0, 0, 0, 64, 64, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                1, 1.6, 47, 39, out_res.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        let mut ref_res = vec![0u32; 47 * 39];
        crate::compositor::composite_overview_planes(
            &ov, &[0, 1], &mins01, &maxs01, &[0x00FF0000, 0x0000FF00], true, 1.6, 47, 39, &mut ref_res,
        )
        .unwrap();
        let got_res_u32: Vec<u32> = out_res.iter().map(|&v| v as u32).collect();
        assert_eq!(got_res_u32, ref_res);

        // Step 3: Close handle -> TILE_RAM entries for handle must be evicted!
        qupath_tiff_close(hid);
        assert!(get_tile_ram(key00).is_none(), "qupath_tiff_close must evict TILE_RAM");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn composite_tile_cached_edge_tiles_and_no_io_on_miss() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("qupath_test_cached_edge_{pid}.tif"));

        // Non-multiple dimensions: 50x45 with 32x32 tiles -> right edge 18x32, bottom edge 32x13, corner 18x13
        let img_w = 50u32;
        let img_h = 45u32;
        let tw = 32u32;
        let th = 32u32;

        let mut f32_full: [Vec<u8>; 2] = [
            vec![0u8; (img_w * img_h * 4) as usize],
            vec![0u8; (img_w * img_h * 4) as usize],
        ];
        for ch in 0..2 {
            for y in 0..img_h as usize {
                for x in 0..img_w as usize {
                    let val = if ch == 0 { (x * 5) as f32 } else { (y * 5) as f32 };
                    let off = (y * img_w as usize + x) * 4;
                    f32_full[ch][off..off + 4].copy_from_slice(&val.to_ne_bytes());
                }
            }
        }
        let mut tiles: [Vec<Vec<u8>>; 2] = [Vec::new(), Vec::new()];
        for ch in 0..2 {
            for ty in 0..2usize {
                for tx in 0..2usize {
                    let mut tile_raw = vec![0u8; (tw * th * 4) as usize];
                    for ry in 0..th as usize {
                        let gy = ty * th as usize + ry;
                        if gy >= img_h as usize {
                            continue;
                        }
                        for rx in 0..tw as usize {
                            let gx = tx * tw as usize + rx;
                            if gx >= img_w as usize {
                                continue;
                            }
                            let s = (gy * img_w as usize + gx) * 4;
                            let d = (ry * tw as usize + rx) * 4;
                            tile_raw[d..d + 4].copy_from_slice(&f32_full[ch][s..s + 4]);
                        }
                    }
                    tiles[ch].push(tile_raw);
                }
            }
        }
        write_tiled_2ch_tiff(&path, img_w, img_h, tw, th, 32, 3, 1, 1, &tiles);

        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let hid = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, std::ptr::null_mut()) };
        assert!(hid > 0);

        let ch0 = [0i32];
        let mins0 = [0.0f32];
        let maxs0 = [255.0f32];
        let cols0 = [0x00FF0000u32 as i32];
        let ch01 = [0i32, 1i32];
        let mins01 = [0.0f32, 0.0f32];
        let maxs01 = [255.0f32, 255.0f32];
        let cols01 = [0x00FF0000u32 as i32, 0x0000FF00u32 as i32];

        // 1. Cold cache: qupath_tiff_composite_tile_cached MUST return -5 without populating TILE_RAM
        let mut out_edge = vec![0i32; 18 * 32];
        let rc_miss = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64, 0, 32, 0, 18, 32, 0, 0,
                ch0.as_ptr(), 1, mins0.as_ptr(), maxs0.as_ptr(), cols0.as_ptr(),
                0, 1.0, 18, 32, out_edge.as_mut_ptr(),
            )
        };
        assert_eq!(rc_miss, -5, "uncached edge tile must return -5");
        let key10 = TileCacheKey { handle_id: hid, level: 0, tx: 1, ty: 0, z: 0, t: 0 };
        assert!(get_tile_ram(key10).is_none(), "cached-only miss must not trigger I/O or populate TILE_RAM");

        // 2. Warm right edge tile (32, 0, 18, 32) ch0 via qupath_tiff_read_region -> MUST insert into TILE_RAM!
        let mut raw_edge = vec![0u8; 18 * 32 * 4];
        let ch0_u32 = [0u32];
        let rc_rr = unsafe {
            qupath_tiff_read_region(
                hid, 0, 32, 0, 18, 32, 0, 0,
                ch0_u32.as_ptr(), 1, raw_edge.as_mut_ptr(), raw_edge.len(),
            )
        };
        assert_eq!(rc_rr, 0);
        let cached_edge = get_tile_ram(key10).expect("qupath_tiff_read_region must cache valid edge tile in TILE_RAM");
        assert_eq!((cached_edge.width, cached_edge.height), (18, 32));

        // 3. Now qupath_tiff_composite_tile_cached hits ch0 on right edge tile and returns 0!
        let rc_hit = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64, 0, 32, 0, 18, 32, 0, 0,
                ch0.as_ptr(), 1, mins0.as_ptr(), maxs0.as_ptr(), cols0.as_ptr(),
                0, 1.0, 18, 32, out_edge.as_mut_ptr(),
            )
        };
        assert_eq!(rc_hit, 0, "cached edge tile ch0 must return 0");
        assert_ne!(out_edge[0], 0xFF000000u32 as i32, "edge tile x=32 ch0 pixel should be non-black");

        // 4. Requesting [0, 1] on same edge tile misses ch1 -> returns -5 without I/O
        let rc_miss_ch1 = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64, 0, 32, 0, 18, 32, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                0, 1.0, 18, 32, out_edge.as_mut_ptr(),
            )
        };
        assert_eq!(rc_miss_ch1, -5, "missing ch1 on cached edge tile must return -5");

        // 5. Non-cached composite merges ch1 cleanly into the existing 18x32 edge tile, preserving ch0!
        let mut out_edge_01_ref = vec![0i32; 18 * 32];
        let rc_fill = unsafe {
            qupath_tiff_composite_tile(
                hid as i64, 0, 32, 0, 18, 32, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                0, 1.0, 18, 32, out_edge_01_ref.as_mut_ptr(),
            )
        };
        assert_eq!(rc_fill, 0);
        let mut out_edge_01_cached = vec![0i32; 18 * 32];
        let rc_hit_01 = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64, 0, 32, 0, 18, 32, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                0, 1.0, 18, 32, out_edge_01_cached.as_mut_ptr(),
            )
        };
        assert_eq!(rc_hit_01, 0);
        assert_eq!(out_edge_01_cached, out_edge_01_ref);

        // 6. Warm remaining 3 tiles (interior + bottom edge + corner edge) via read_region and test full 50x45 cached composite!
        for &(rx, ry, rw, rh) in &[(0u32, 0u32, 32u32, 32u32), (0, 32, 32, 13), (32, 32, 18, 13)] {
            let mut rbuf = vec![0u8; (rw * rh * 4 * 2) as usize];
            assert_eq!(
                unsafe { qupath_tiff_read_region(hid, 0, rx, ry, rw, rh, 0, 0, std::ptr::null(), 0, rbuf.as_mut_ptr(), rbuf.len()) },
                0
            );
        }
        let mut out_full_cached = vec![0i32; (img_w * img_h) as usize];
        let rc_full = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64, 0, 0, 0, img_w as i32, img_h as i32, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                0, 1.0, img_w as i32, img_h as i32, out_full_cached.as_mut_ptr(),
            )
        };
        assert_eq!(rc_full, 0, "all 4 tiles including 3 edge tiles should hit TILE_RAM");

        let mut out_res_cached = vec![0i32; 33 * 29];
        let rc_res = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64, 0, 0, 0, img_w as i32, img_h as i32, 0, 0,
                ch01.as_ptr(), 2, mins01.as_ptr(), maxs01.as_ptr(), cols01.as_ptr(),
                0, 1.0, 33, 29, out_res_cached.as_mut_ptr(),
            )
        };
        assert_eq!(rc_res, 0, "resampled composite across cached edge tiles must hit TILE_RAM");

        qupath_tiff_close(hid);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn overview_is_in_ram_lifecycle_and_tile_ram_cap_tiers() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("qupath_test_ov_ram_{pid}.tif"));
        let tiles: [Vec<Vec<u8>>; 2] = [vec![vec![10u8; 32 * 32]; 4], vec![vec![20u8; 32 * 32]; 4]];
        write_tiled_2ch_tiff(&path, 64, 64, 32, 32, 8, 1, 1, 1, &tiles);

        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let hid = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, std::ptr::null_mut()) };
        assert!(hid > 0);

        // Before preload -> 0 (non-blocking)
        assert_eq!(qupath_tiff_is_overview_in_ram(hid, 0, 0), 0);

        // Preload via bg_io_pool -> 1
        assert_eq!(qupath_tiff_preload_overview(hid, 0, 0), 0);
        assert_eq!(qupath_tiff_is_overview_in_ram(hid, 0, 0), 1);

        // Evict -> 0
        crate::cache::evict_handle_ram(hid);
        assert_eq!(qupath_tiff_is_overview_in_ram(hid, 0, 0), 0);

        // Reload and close -> 0
        assert_eq!(qupath_tiff_preload_overview(hid, 0, 0), 0);
        assert_eq!(qupath_tiff_is_overview_in_ram(hid, 0, 0), 1);
        qupath_tiff_close(hid);
        assert_eq!(qupath_tiff_is_overview_in_ram(hid, 0, 0), 0);
        let _ = std::fs::remove_file(&path);

        // Verify TILE_RAM scaling tiers
        const GIB: u64 = 1024 * 1024 * 1024;
        const MIB: usize = 1024 * 1024;
        assert_eq!(tile_ram_cap_for_total_bytes(Some(4 * GIB)), 128 * MIB);
        assert_eq!(tile_ram_cap_for_total_bytes(Some(8 * GIB)), 192 * MIB);
        assert_eq!(tile_ram_cap_for_total_bytes(Some(12 * GIB)), 192 * MIB);
        assert_eq!(tile_ram_cap_for_total_bytes(Some(16 * GIB)), 384 * MIB);
        assert_eq!(tile_ram_cap_for_total_bytes(Some(36 * GIB)), 384 * MIB);
        assert_eq!(tile_ram_cap_for_total_bytes(Some(48 * GIB)), 768 * MIB);
        assert_eq!(tile_ram_cap_for_total_bytes(Some(64 * GIB)), 1024 * MIB);
    }

    #[test]
    fn interleaved_u16_read_handles_unaligned_output_slice() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("qupath_test_unaligned_u16_{pid}.tif"));
        // Minimal stripped 4x4 3-sample interleaved UINT16 TIFF
        let w = 4u32;
        let h = 4u32;
        let spp = 3u32;
        let mut pixels = Vec::with_capacity((w * h * spp * 2) as usize);
        for i in 0..(w * h) {
            for c in 0..spp {
                let v = ((i * 10 + c + 1) as u16).to_le_bytes();
                pixels.extend_from_slice(&v);
            }
        }
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched IFD offset
        let data_off = buf.len() as u32;
        buf.extend_from_slice(&pixels);
        let bps_off = buf.len() as u32;
        for _ in 0..spp {
            buf.extend_from_slice(&16u16.to_le_bytes());
        }
        let ifd_off = buf.len() as u32;
        buf[4..8].copy_from_slice(&ifd_off.to_le_bytes());
        let n_entries = 9u16;
        buf.extend_from_slice(&n_entries.to_le_bytes());
        let push_e = |b: &mut Vec<u8>, tag: u16, ty: u16, cnt: u32, val: u32| {
            b.extend_from_slice(&tag.to_le_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&cnt.to_le_bytes());
            b.extend_from_slice(&val.to_le_bytes());
        };
        push_e(&mut buf, TAG_IMAGE_WIDTH, 4, 1, w);
        push_e(&mut buf, TAG_IMAGE_LENGTH, 4, 1, h);
        push_e(&mut buf, TAG_BITS_PER_SAMPLE, 3, spp, bps_off);
        push_e(&mut buf, TAG_COMPRESSION, 3, 1, 1);
        push_e(&mut buf, TAG_STRIP_OFFSETS, 4, 1, data_off);
        push_e(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, spp);
        push_e(&mut buf, TAG_ROWS_PER_STRIP, 4, 1, h);
        push_e(&mut buf, TAG_STRIP_BYTE_COUNTS, 4, 1, pixels.len() as u32);
        push_e(&mut buf, TAG_PLANAR_CONFIG, 3, 1, 1);
        buf.extend_from_slice(&0u32.to_le_bytes());
        std::fs::write(&path, &buf).unwrap();

        let handle = TiffHandle::open(path.to_str().unwrap(), 0).unwrap();
        // Force a 1-byte misaligned destination slice (guaranteed misaligned for u16!)
        let mut backing = vec![0u8; pixels.len() + 1];
        let unaligned_out = &mut backing[1..];
        handle
            .read_level_region(0, 0, 0, w, h, 0, 0, &[0, 1, 2], unaligned_out)
            .unwrap();
        // Verify ch 1, pixel 3 -> 3 * 10 + 1 + 1 = 32
        let plane_bytes = (w * h * 2) as usize;
        let off = plane_bytes + 3 * 2;
        let got = u16::from_ne_bytes([unaligned_out[off], unaligned_out[off + 1]]);
        assert_eq!(got, 32);

        let _ = std::fs::remove_file(&path);
    }

    /// Write a 2-level flattened-pyramid 2-channel FLOAT32 tiled TIFF (Little-Endian, uncompressed):
    /// Level 0 = `l0_w x l0_h` (e.g. 1280x1024 > 1M px) with sparse/zero tile offsets so it's tiny on disk,
    /// Level 1 = `l1_w x l1_h` (e.g. 320x256 <= 1M px -> `preferred_overview_level() == 1`) with real pixel data!
    fn write_2level_pyramid_2ch_f32_tiff(
        path: &Path,
        l0_w: u32,
        l0_h: u32,
        l1_w: u32,
        l1_h: u32,
        tw: u32,
        th: u32,
        l1_planes: &[Vec<u8>; 2],
    ) {
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"II");
        buf.extend_from_slice(&42u16.to_le_bytes());
        buf.extend_from_slice(&0u32.to_le_bytes()); // patched @ 4

        let l0_nx = l0_w.div_ceil(tw);
        let l0_ny = l0_h.div_ceil(th);
        let l0_ntiles = (l0_nx * l0_ny) as usize;

        let l1_nx = l1_w.div_ceil(tw);
        let l1_ny = l1_h.div_ceil(th);
        let l1_ntiles = (l1_nx * l1_ny) as usize;

        let mut ifd_offsets: Vec<u32> = Vec::with_capacity(4);
        let mut next_ptr_locs: Vec<usize> = Vec::with_capacity(4);

        let push_entry = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            b.extend_from_slice(&tag.to_le_bytes());
            b.extend_from_slice(&ty.to_le_bytes());
            b.extend_from_slice(&count.to_le_bytes());
            b.extend_from_slice(&val.to_le_bytes());
        };

        // Level 0 IFDs (2 channels, sparse zero offsets so file stays tiny)
        let l0_zero_offs_off = buf.len() as u32;
        for _ in 0..l0_ntiles {
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
        let l0_zero_cnts_off = buf.len() as u32;
        for _ in 0..l0_ntiles {
            buf.extend_from_slice(&0u32.to_le_bytes());
        }
        for _ch in 0..2 {
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            ifd_offsets.push(buf.len() as u32);
            buf.extend_from_slice(&11u16.to_le_bytes());
            push_entry(&mut buf, TAG_IMAGE_WIDTH, 4, 1, l0_w);
            push_entry(&mut buf, TAG_IMAGE_LENGTH, 4, 1, l0_h);
            push_entry(&mut buf, TAG_BITS_PER_SAMPLE, 3, 1, 32);
            push_entry(&mut buf, TAG_COMPRESSION, 3, 1, 1);
            push_entry(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, 1);
            push_entry(&mut buf, TAG_PREDICTOR, 3, 1, 1);
            push_entry(&mut buf, TAG_TILE_WIDTH, 4, 1, tw);
            push_entry(&mut buf, TAG_TILE_LENGTH, 4, 1, th);
            push_entry(&mut buf, TAG_TILE_OFFSETS, 4, l0_ntiles as u32, l0_zero_offs_off);
            push_entry(&mut buf, TAG_TILE_BYTE_COUNTS, 4, l0_ntiles as u32, l0_zero_cnts_off);
            push_entry(&mut buf, TAG_SAMPLE_FORMAT, 3, 1, 3);
            next_ptr_locs.push(buf.len());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }

        // Level 1 IFDs (2 channels, real tiled F32 data)
        for ch in 0..2 {
            let mut tile_offs = Vec::with_capacity(l1_ntiles);
            let mut tile_cnts = Vec::with_capacity(l1_ntiles);
            for ty in 0..l1_ny {
                for tx in 0..l1_nx {
                    let mut tile_raw = vec![0u8; (tw * th * 4) as usize];
                    for ry in 0..th {
                        let gy = ty * th + ry;
                        if gy >= l1_h {
                            continue;
                        }
                        for rx in 0..tw {
                            let gx = tx * tw + rx;
                            if gx >= l1_w {
                                continue;
                            }
                            let s = ((gy * l1_w + gx) as usize) * 4;
                            let d = ((ry * tw + rx) as usize) * 4;
                            tile_raw[d..d + 4].copy_from_slice(&l1_planes[ch][s..s + 4]);
                        }
                    }
                    tile_offs.push(buf.len() as u32);
                    tile_cnts.push(tile_raw.len() as u32);
                    buf.extend_from_slice(&tile_raw);
                }
            }
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            let offs_off = buf.len() as u32;
            for &o in &tile_offs {
                buf.extend_from_slice(&o.to_le_bytes());
            }
            let cnts_off = buf.len() as u32;
            for &c in &tile_cnts {
                buf.extend_from_slice(&c.to_le_bytes());
            }
            while buf.len() % 4 != 0 {
                buf.push(0);
            }
            ifd_offsets.push(buf.len() as u32);
            buf.extend_from_slice(&11u16.to_le_bytes());
            push_entry(&mut buf, TAG_IMAGE_WIDTH, 4, 1, l1_w);
            push_entry(&mut buf, TAG_IMAGE_LENGTH, 4, 1, l1_h);
            push_entry(&mut buf, TAG_BITS_PER_SAMPLE, 3, 1, 32);
            push_entry(&mut buf, TAG_COMPRESSION, 3, 1, 1);
            push_entry(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, 1);
            push_entry(&mut buf, TAG_PREDICTOR, 3, 1, 1);
            push_entry(&mut buf, TAG_TILE_WIDTH, 4, 1, tw);
            push_entry(&mut buf, TAG_TILE_LENGTH, 4, 1, th);
            push_entry(&mut buf, TAG_TILE_OFFSETS, 4, l1_ntiles as u32, offs_off);
            push_entry(&mut buf, TAG_TILE_BYTE_COUNTS, 4, l1_ntiles as u32, cnts_off);
            push_entry(&mut buf, TAG_SAMPLE_FORMAT, 3, 1, 3);
            next_ptr_locs.push(buf.len());
            buf.extend_from_slice(&0u32.to_le_bytes());
        }

        buf[4..8].copy_from_slice(&ifd_offsets[0].to_le_bytes());
        for i in 0..3 {
            let loc = next_ptr_locs[i];
            buf[loc..loc + 4].copy_from_slice(&ifd_offsets[i + 1].to_le_bytes());
        }
        std::fs::write(path, &buf).unwrap();
    }

    #[test]
    fn overview_subregion_read_and_cached_composite_hit_overview_ram_without_polluting_tile_ram() {
        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("qupath_test_ov_subregion_{pid}.tif"));

        // Level 0: 1280x1024 (> 1M px), Level 1: 320x256 (<= 1M px -> preferred_overview_level() == 1!)
        let (l0_w, l0_h) = (1280u32, 1024u32);
        let (l1_w, l1_h) = (320u32, 256u32);
        let (tw, th) = (128u32, 128u32);
        let mut l1_planes: [Vec<u8>; 2] = [
            vec![0u8; (l1_w * l1_h * 4) as usize],
            vec![0u8; (l1_w * l1_h * 4) as usize],
        ];
        for ch in 0..2usize {
            for y in 0..l1_h as usize {
                for x in 0..l1_w as usize {
                    let v = ((x * 7 + y * 13 + ch * 97) % 256) as f32;
                    let off = (y * l1_w as usize + x) * 4;
                    l1_planes[ch][off..off + 4].copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
        write_2level_pyramid_2ch_f32_tiff(&path, l0_w, l0_h, l1_w, l1_h, tw, th, &l1_planes);

        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let hid = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, std::ptr::null_mut()) };
        assert!(hid > 0);
        assert_eq!(qupath_tiff_is_overview_in_ram(hid, 0, 0), 0);

        // 1. Cold tile-aligned sub-region read at overview level (level=1) for channel subset [1]:
        //    MUST populate OVERVIEW_RAM, match full level pixel-for-pixel, and NOT insert into TILE_RAM!
        let (rx, ry, rw, rh) = (128u32, 0u32, 128u32, 128u32);
        let mut sub_ch1 = vec![0u8; (rw * rh * 4) as usize];
        let ch_sub = [1u32];
        let rc = unsafe {
            qupath_tiff_read_region(
                hid,
                1,
                rx,
                ry,
                rw,
                rh,
                0,
                0,
                ch_sub.as_ptr(),
                1,
                sub_ch1.as_mut_ptr(),
                sub_ch1.len(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(
            qupath_tiff_is_overview_in_ram(hid, 0, 0),
            1,
            "sub-region read at preferred_overview_level() must warm OVERVIEW_RAM"
        );
        // Verify exact pixel match vs ground truth l1_planes[1]
        for y in 0..rh as usize {
            let s0 = ((ry as usize + y) * l1_w as usize + rx as usize) * 4;
            let d0 = y * (rw as usize) * 4;
            assert_eq!(
                &sub_ch1[d0..d0 + (rw as usize) * 4],
                &l1_planes[1][s0..s0 + (rw as usize) * 4]
            );
        }
        // Verify TILE_RAM was NOT polluted by overview-level tiles!
        for ty in 0..2u32 {
            for tx in 0..3u32 {
                let key = TileCacheKey {
                    handle_id: hid,
                    level: 1,
                    tx,
                    ty,
                    z: 0,
                    t: 0,
                };
                assert!(
                    get_tile_ram(key).is_none(),
                    "overview tile ({tx},{ty}) must NOT pollute TILE_RAM"
                );
            }
        }

        // 2. Arbitrary unaligned sub-region (37, 29, 113, 87) with reversed channel order [1, 0]
        let (ux, uy, uw, uh) = (37u32, 29u32, 113u32, 87u32);
        let ch_rev = [1u32, 0u32];
        let plane_b = (uw * uh * 4) as usize;
        let mut sub_rev = vec![0u8; plane_b * 2];
        let rc = unsafe {
            qupath_tiff_read_region(
                hid,
                1,
                ux,
                uy,
                uw,
                uh,
                0,
                0,
                ch_rev.as_ptr(),
                2,
                sub_rev.as_mut_ptr(),
                sub_rev.len(),
            )
        };
        assert_eq!(rc, 0);
        for (slot, &ch) in ch_rev.iter().enumerate() {
            let dst_p = &sub_rev[slot * plane_b..(slot + 1) * plane_b];
            for y in 0..uh as usize {
                let s0 = ((uy as usize + y) * l1_w as usize + ux as usize) * 4;
                let d0 = y * (uw as usize) * 4;
                assert_eq!(
                    &dst_p[d0..d0 + (uw as usize) * 4],
                    &l1_planes[ch as usize][s0..s0 + (uw as usize) * 4]
                );
            }
        }

        // 3. qupath_tiff_composite_tile_cached at level == preferred_overview_level() hits OVERVIEW_RAM
        //    for BOTH 1:1 sub-region AND resampled sub-region (dst_w != w), with exact parity vs full composite_overview_planes!
        let ch_i = [0i32, 1i32];
        let mins = [0.0f32, 0.0f32];
        let maxs = [255.0f32, 255.0f32];
        let cols_u32 = [0x00FF0000u32, 0x0000FF00u32];
        let cols_i = [cols_u32[0] as i32, cols_u32[1] as i32];

        // Ground-truth full 1:1 overview composite
        let mut full_ov_rgb = vec![0u32; (l1_w * l1_h) as usize];
        let ov_arc = crate::cache::get_overview_ram(hid, 0, 0).expect("overview must be in OVERVIEW_RAM");
        crate::compositor::composite_overview_planes(
            &ov_arc,
            &[0, 1],
            &mins,
            &maxs,
            &cols_u32,
            false,
            1.0,
            l1_w,
            l1_h,
            &mut full_ov_rgb,
        )
        .unwrap();

        // 3a. 1:1 sub-region (ux, uy, uw, uh) via qupath_tiff_composite_tile_cached -> returns 0!
        let mut out_sub_1to1 = vec![0i32; (uw * uh) as usize];
        let rc = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64,
                1,
                ux as i32,
                uy as i32,
                uw as i32,
                uh as i32,
                0,
                0,
                ch_i.as_ptr(),
                2,
                mins.as_ptr(),
                maxs.as_ptr(),
                cols_i.as_ptr(),
                0,
                1.0,
                uw as i32,
                uh as i32,
                out_sub_1to1.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "1:1 overview sub-region must hit OVERVIEW_RAM in composite_tile_cached");
        for y in 0..uh as usize {
            for x in 0..uw as usize {
                let got = out_sub_1to1[y * uw as usize + x] as u32;
                let exp = full_ov_rgb[(uy as usize + y) * l1_w as usize + (ux as usize + x)];
                assert_eq!(got, exp, "1:1 overview sub-region pixel mismatch at ({x},{y})");
            }
        }

        // 3b. Resampled sub-region (ux, uy, uw, uh) -> (89, 71) with invert=true, gamma=1.4 via composite_tile_cached!
        let (dw, dh) = (89u32, 71u32);
        let mut out_sub_res = vec![0i32; (dw * dh) as usize];
        let rc = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64,
                1,
                ux as i32,
                uy as i32,
                uw as i32,
                uh as i32,
                0,
                0,
                ch_i.as_ptr(),
                2,
                mins.as_ptr(),
                maxs.as_ptr(),
                cols_i.as_ptr(),
                1,
                1.4,
                dw as i32,
                dh as i32,
                out_sub_res.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0, "resampled overview sub-region must hit OVERVIEW_RAM in composite_tile_cached");
        // Build cropped OverviewData ground truth and compare against composite_overview_planes!
        let mut cropped_planes = vec![0u8; (uw * uh * 4 * 2) as usize];
        for c in 0..2usize {
            let dst_base = c * (uw * uh * 4) as usize;
            for y in 0..uh as usize {
                let s0 = ((uy as usize + y) * l1_w as usize + ux as usize) * 4;
                let d0 = dst_base + y * (uw as usize) * 4;
                cropped_planes[d0..d0 + (uw as usize) * 4]
                    .copy_from_slice(&l1_planes[c][s0..s0 + (uw as usize) * 4]);
            }
        }
        let cropped_ov = crate::cache::OverviewData {
            level: 1,
            width: uw,
            height: uh,
            size_c: 2,
            pixel_type_code: PIXEL_FLOAT32,
            bytes_per_sample: 4,
            is_rgb: false,
            planes: cropped_planes,
            stats: Vec::new(),
            stats_json: "[]".into(),
        };
        let mut ref_res = vec![0u32; (dw * dh) as usize];
        crate::compositor::composite_overview_planes(
            &cropped_ov,
            &[0, 1],
            &mins,
            &maxs,
            &cols_u32,
            true,
            1.4,
            dw,
            dh,
            &mut ref_res,
        )
        .unwrap();
        let got_res: Vec<u32> = out_sub_res.iter().map(|&v| v as u32).collect();
        assert_eq!(got_res, ref_res, "resampled overview sub-region parity mismatch");

        // 3c. Partial out-of-bounds sub-region extending past l1_w x l1_h clips cleanly to bg
        let (ox, oy, ow, oh) = (280u32, 220u32, 64u32, 64u32);
        let mut out_oob = vec![0i32; (ow * oh) as usize];
        let rc = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64,
                1,
                ox as i32,
                oy as i32,
                ow as i32,
                oh as i32,
                0,
                0,
                ch_i.as_ptr(),
                2,
                mins.as_ptr(),
                maxs.as_ptr(),
                cols_i.as_ptr(),
                0,
                1.0,
                ow as i32,
                oh as i32,
                out_oob.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        // Valid pixel (0, 0) corresponds to (280, 220)
        assert_eq!(
            out_oob[0] as u32,
            full_ov_rgb[oy as usize * l1_w as usize + ox as usize]
        );
        // Out-of-bounds pixel (45, 45) -> (325, 265) >= (320, 256) must be black bg 0xFF000000
        assert_eq!(out_oob[45 * ow as usize + 45] as u32, 0xFF000000);

        // Still ZERO overview tiles in TILE_RAM!
        for ty in 0..2u32 {
            for tx in 0..3u32 {
                assert!(get_tile_ram(TileCacheKey {
                    handle_id: hid,
                    level: 1,
                    tx,
                    ty,
                    z: 0,
                    t: 0,
                })
                .is_none());
            }
        }

        qupath_tiff_close(hid);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn batched_chunky_big_endian_f32_10ch_deflate_tiled_parity() {
        use std::io::Write;

        let pid = std::process::id();
        let path = std::env::temp_dir().join(format!("qupath_test_chunky_be_f32_10ch_{pid}.tif"));

        // Synthetic 10-ch FLOAT32 Big-Endian ("MM"), planar=1 chunky, Adobe-Deflate (8) tiled BigTIFF,
        // non-tile-multiple edge dimensions (80x70 with 32x32 tiles -> 3x3 = 9 tiles!).
        let img_w = 80u32;
        let img_h = 70u32;
        let tw = 32u32;
        let th = 32u32;
        let spp = 10u32;
        let tiles_x = img_w.div_ceil(tw);
        let tiles_y = img_h.div_ceil(th);
        let n_tiles = (tiles_x * tiles_y) as usize;

        let mut truth_f32: Vec<Vec<f32>> = (0..spp as usize)
            .map(|c| {
                let mut v = Vec::with_capacity((img_w * img_h) as usize);
                for y in 0..img_h {
                    for x in 0..img_w {
                        v.push(((x * 3 + y * 5 + (c as u32) * 19) % 256) as f32 + (c as f32) * 0.25);
                    }
                }
                v
            })
            .collect();

        // Build Big-Endian TIFF ("MM")
        let mut buf: Vec<u8> = Vec::new();
        buf.extend_from_slice(b"MM");
        buf.extend_from_slice(&42u16.to_be_bytes());
        buf.extend_from_slice(&0u32.to_be_bytes()); // patch @ 4

        let mut tile_offs = Vec::with_capacity(n_tiles);
        let mut tile_cnts = Vec::with_capacity(n_tiles);
        for ty in 0..tiles_y {
            for tx in 0..tiles_x {
                let mut raw_be = vec![0u8; (tw * th * spp * 4) as usize];
                for ry in 0..th {
                    let gy = ty * th + ry;
                    if gy >= img_h {
                        continue;
                    }
                    for rx in 0..tw {
                        let gx = tx * tw + rx;
                        if gx >= img_w {
                            continue;
                        }
                        let pix_idx = (gy * img_w + gx) as usize;
                        let dst_px = (ry * tw + rx) as usize;
                        for c in 0..spp as usize {
                            let d0 = (dst_px * spp as usize + c) * 4;
                            raw_be[d0..d0 + 4].copy_from_slice(&truth_f32[c][pix_idx].to_be_bytes());
                        }
                    }
                }
                let mut enc =
                    flate2::write::ZlibEncoder::new(Vec::new(), flate2::Compression::fast());
                enc.write_all(&raw_be).unwrap();
                let comp = enc.finish().unwrap();
                tile_offs.push(buf.len() as u32);
                tile_cnts.push(comp.len() as u32);
                buf.extend_from_slice(&comp);
            }
        }
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let bps_off = buf.len() as u32;
        for _ in 0..spp {
            buf.extend_from_slice(&32u16.to_be_bytes());
        }
        let sf_off = buf.len() as u32;
        for _ in 0..spp {
            buf.extend_from_slice(&3u16.to_be_bytes()); // FLOAT
        }
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let offs_off = buf.len() as u32;
        for &o in &tile_offs {
            buf.extend_from_slice(&o.to_be_bytes());
        }
        let cnts_off = buf.len() as u32;
        for &c in &tile_cnts {
            buf.extend_from_slice(&c.to_be_bytes());
        }
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
        let ifd_off = buf.len() as u32;
        buf[4..8].copy_from_slice(&ifd_off.to_be_bytes());

        // 12 sorted BE TIFF tags
        let push_be = |b: &mut Vec<u8>, tag: u16, ty: u16, count: u32, val: u32| {
            b.extend_from_slice(&tag.to_be_bytes());
            b.extend_from_slice(&ty.to_be_bytes());
            b.extend_from_slice(&count.to_be_bytes());
            if ty == 3 && count == 1 {
                b.extend_from_slice(&(val as u16).to_be_bytes());
                b.extend_from_slice(&0u16.to_be_bytes());
            } else {
                b.extend_from_slice(&val.to_be_bytes());
            }
        };
        buf.extend_from_slice(&12u16.to_be_bytes());
        push_be(&mut buf, TAG_IMAGE_WIDTH, 4, 1, img_w);
        push_be(&mut buf, TAG_IMAGE_LENGTH, 4, 1, img_h);
        push_be(&mut buf, TAG_BITS_PER_SAMPLE, 3, spp, bps_off);
        push_be(&mut buf, TAG_COMPRESSION, 3, 1, 8); // Adobe-Deflate
        push_be(&mut buf, TAG_SAMPLES_PER_PIXEL, 3, 1, spp);
        push_be(&mut buf, TAG_PLANAR_CONFIG, 3, 1, 1); // Chunky!
        push_be(&mut buf, TAG_PREDICTOR, 3, 1, 1);
        push_be(&mut buf, TAG_TILE_WIDTH, 4, 1, tw);
        push_be(&mut buf, TAG_TILE_LENGTH, 4, 1, th);
        push_be(&mut buf, TAG_TILE_OFFSETS, 4, n_tiles as u32, offs_off);
        push_be(&mut buf, TAG_TILE_BYTE_COUNTS, 4, n_tiles as u32, cnts_off);
        push_be(&mut buf, TAG_SAMPLE_FORMAT, 3, spp, sf_off);
        buf.extend_from_slice(&0u32.to_be_bytes());
        std::fs::write(&path, &buf).unwrap();

        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();
        let hid = unsafe { qupath_tiff_open(path_c.as_ptr(), 0, std::ptr::null_mut()) };
        assert!(hid > 0);
        let handle = {
            let reg = registry().read();
            reg.by_id.get(&hid).cloned().unwrap()
        };
        assert_eq!(handle.meta.size_c, spp);
        assert_eq!(handle.levels[0].channels_per_ifd, spp);

        // 1. Verify read_level_region (single-pass block-parallel deinterleave) matches truth_f32 bit-for-bit!
        let all_ch: Vec<u32> = (0..spp).collect();
        let plane_bytes = (img_w * img_h * 4) as usize;
        let mut raw_read = vec![0u8; plane_bytes * spp as usize];
        handle
            .read_level_region(0, 0, 0, img_w, img_h, 0, 0, &all_ch, &mut raw_read)
            .unwrap();
        for c in 0..spp as usize {
            let got_f32: &[f32] =
                bytemuck::cast_slice(&raw_read[c * plane_bytes..(c + 1) * plane_bytes]);
            assert_eq!(got_f32, &truth_f32[c][..], "read_level_region mismatch on ch {c}");
        }
        // Keep truth_f32 alive check satisfied cleanly
        let _ = &mut truth_f32;

        // 2. Verify batched chunky tiled composite_tile_region across ALL 9 tiles (1:1 and resampled)
        //    produces exact pixel parity vs OverviewData ground truth built from read_level_region!
        let ov_truth = crate::cache::OverviewData {
            level: 0,
            width: img_w,
            height: img_h,
            size_c: spp,
            pixel_type_code: PIXEL_FLOAT32,
            bytes_per_sample: 4,
            is_rgb: false,
            planes: raw_read,
            stats: Vec::new(),
            stats_json: "[]".into(),
        };
        let sel_ch: [u32; 4] = [0, 3, 7, 9];
        let mins = [0.0f32, 10.0, 5.0, 20.0];
        let maxs = [255.0f32, 240.0, 250.0, 230.0];
        let colors = [0x00FF0000u32, 0x0000FF00, 0x000000FF, 0x00FFFF00];

        // 2a. Full 80x70 1:1 (spans all 3x3 = 9 tiles including right/bottom/corner edges!)
        let mut got_1to1 = vec![0u32; (img_w * img_h) as usize];
        handle
            .composite_tile_region(
                hid, 0, 0, 0, img_w, img_h, 0, 0, &sel_ch, &mins, &maxs, &colors, false, 1.0,
                img_w, img_h, &mut got_1to1,
            )
            .unwrap();
        let mut exp_1to1 = vec![0u32; (img_w * img_h) as usize];
        crate::compositor::composite_overview_planes(
            &ov_truth, &sel_ch, &mins, &maxs, &colors, false, 1.0, img_w, img_h, &mut exp_1to1,
        )
        .unwrap();
        assert_eq!(got_1to1, exp_1to1, "batched chunky 1:1 parity mismatch");

        // 2b. Resampled 61x53 with invert + gamma across all 9 tiles
        let (dw, dh) = (61u32, 53u32);
        let mut got_res = vec![0u32; (dw * dh) as usize];
        handle
            .composite_tile_region(
                hid, 0, 0, 0, img_w, img_h, 0, 0, &sel_ch, &mins, &maxs, &colors, true, 1.35,
                dw, dh, &mut got_res,
            )
            .unwrap();
        let mut exp_res = vec![0u32; (dw * dh) as usize];
        crate::compositor::composite_overview_planes(
            &ov_truth, &sel_ch, &mins, &maxs, &colors, true, 1.35, dw, dh, &mut exp_res,
        )
        .unwrap();
        assert_eq!(got_res, exp_res, "batched chunky resampled parity mismatch");

        // 2c. Verify ALL 10 channels of every tile were populated in TILE_RAM in one batched pass:
        //     querying a COMPLETELY DIFFERENT channel subset [2, 5, 8] via composite_tile_cached returns 0!
        let alt_ch_i = [2i32, 5i32, 8i32];
        let alt_mins = [0.0f32; 3];
        let alt_maxs = [255.0f32; 3];
        let alt_cols_u32 = [0x00FF00FFu32, 0x0000FFFF, 0x00FFFFFF];
        let alt_cols_i = [
            alt_cols_u32[0] as i32,
            alt_cols_u32[1] as i32,
            alt_cols_u32[2] as i32,
        ];
        let mut out_alt = vec![0i32; (img_w * img_h) as usize];
        let rc_alt = unsafe {
            qupath_tiff_composite_tile_cached(
                hid as i64,
                0,
                0,
                0,
                img_w as i32,
                img_h as i32,
                0,
                0,
                alt_ch_i.as_ptr(),
                3,
                alt_mins.as_ptr(),
                alt_maxs.as_ptr(),
                alt_cols_i.as_ptr(),
                0,
                1.0,
                img_w as i32,
                img_h as i32,
                out_alt.as_mut_ptr(),
            )
        };
        assert_eq!(
            rc_alt, 0,
            "all 10 chunky channels must be resident in TILE_RAM after batched decode"
        );
        let mut exp_alt = vec![0u32; (img_w * img_h) as usize];
        crate::compositor::composite_overview_planes(
            &ov_truth,
            &[2, 5, 8],
            &alt_mins,
            &alt_maxs,
            &alt_cols_u32,
            false,
            1.0,
            img_w,
            img_h,
            &mut exp_alt,
        )
        .unwrap();
        let got_alt: Vec<u32> = out_alt.iter().map(|&v| v as u32).collect();
        assert_eq!(got_alt, exp_alt, "cached alternate chunky channels parity mismatch");

        qupath_tiff_close(hid);
        let _ = std::fs::remove_file(&path);
    }
}
