// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! SIMD-friendly, Rayon-parallel multi-channel display compositor.
//!
//! Replaces QuPath's scalar Java loops in `ImageDisplay.applyTransforms` + `DirectServerChannelInfo`
//! with a single fused parallel pass over planar FLOAT32 / UINT16 / UINT8 (and I16/I32/U32/F64)
//! channel banks using:
//! - Stack-allocated channel parameter tables (`<= 64` channels, zero per-call heap allocations)
//! - Precomputed `offset = -min * scale` for branchless SIMD normalize + accumulate
//! - Runtime AVX2+FMA dispatch on `x86_64` (zero scalar `fmaf` libm calls on Windows!)
//! - 3-bit `(rw != 0, gw != 0, bw != 0)` RGB mask dispatch outside inner pixel loops
//! - 1,024-pixel L1D-resident sub-tiles (`12 KiB` working set) inside `65,536`-pixel Rayon grains

use rayon::prelude::*;

/// L1D-friendly stack accumulator sub-tile size (1,024 pixels => 12 KiB for 3×f32, 6 KiB for 3×u16).
const COMPOSITE_TILE_PIXELS: usize = 1024;
/// Rayon parallel grain size (64 L1D sub-tiles per parallel task).
const PARALLEL_GRAIN_PIXELS: usize = 65536;
/// Stack-allocated channel limit before falling back to heap `Vec`.
const STACK_CHANNELS: usize = 64;
/// Stack-allocated LUT limit for U8 256-entry channel tables (16 × 3 × 512 B = 24 KiB).
const U8_STACK_CHANNELS: usize = 16;

#[derive(Clone, Copy, Default)]
struct ChannelParam {
    scale: f32,
    offset: f32,
    rw: f32,
    gw: f32,
    bw: f32,
    /// Bit 0: `rw != 0.0`, bit 1: `gw != 0.0`, bit 2: `bw != 0.0`.
    mask: u8,
}

impl ChannelParam {
    #[inline]
    fn from_min_max_color(min: f32, max: f32, color: u32) -> Self {
        let span = max - min;
        let (scale, offset) = if span > 0.0 && span.is_finite() {
            let sc = 1.0f32 / span;
            (sc, -min * sc)
        } else {
            (0.0f32, 0.0f32)
        };
        let rw = ((color >> 16) & 0xFF) as f32;
        let gw = ((color >> 8) & 0xFF) as f32;
        let bw = (color & 0xFF) as f32;
        let mask = ((rw != 0.0) as u8) | (((gw != 0.0) as u8) << 1) | (((bw != 0.0) as u8) << 2);
        Self {
            scale,
            offset,
            rw,
            gw,
            bw,
            mask,
        }
    }
}

enum SmallList<T, const N: usize> {
    Stack { buf: [T; N], len: usize },
    Heap(Vec<T>),
}

impl<T: Copy + Default, const N: usize> SmallList<T, N> {
    #[inline]
    fn with_len(len: usize) -> Self {
        if len <= N {
            Self::Stack {
                buf: [T::default(); N],
                len,
            }
        } else {
            Self::Heap(vec![T::default(); len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

enum SmallPlanes<'a, T> {
    Stack {
        buf: [&'a [T]; STACK_CHANNELS],
        len: usize,
    },
    Heap(Vec<&'a [T]>),
}

impl<'a, T> SmallPlanes<'a, T> {
    #[inline]
    fn with_len(len: usize) -> Self {
        if len <= STACK_CHANNELS {
            Self::Stack {
                buf: [&[][..]; STACK_CHANNELS],
                len,
            }
        } else {
            Self::Heap(vec![&[][..]; len])
        }
    }

    #[inline]
    fn as_slice(&self) -> &[&'a [T]] {
        match self {
            Self::Stack { buf, len } => &buf[..*len],
            Self::Heap(v) => v.as_slice(),
        }
    }

    #[inline]
    fn as_mut_slice(&mut self) -> &mut [&'a [T]] {
        match self {
            Self::Stack { buf, len } => &mut buf[..*len],
            Self::Heap(v) => v.as_mut_slice(),
        }
    }
}

#[derive(Clone, Copy)]
struct U8ChannelLut {
    r: [u16; 256],
    g: [u16; 256],
    b: [u16; 256],
    mask: u8,
}

impl Default for U8ChannelLut {
    fn default() -> Self {
        Self {
            r: [0u16; 256],
            g: [0u16; 256],
            b: [0u16; 256],
            mask: 0,
        }
    }
}

impl U8ChannelLut {
    #[inline]
    fn from_param(p: ChannelParam) -> Self {
        let mut lut = Self {
            r: [0u16; 256],
            g: [0u16; 256],
            b: [0u16; 256],
            mask: p.mask,
        };
        if p.mask == 0 {
            return lut;
        }
        let has_r = (p.mask & 1) != 0;
        let has_g = (p.mask & 2) != 0;
        let has_b = (p.mask & 4) != 0;
        for v in 0..256 {
            let norm = clamp01(fmadd_fast(v as f32, p.scale, p.offset));
            if has_r {
                lut.r[v] = (norm * p.rw) as u16;
            }
            if has_g {
                lut.g[v] = (norm * p.gw) as u16;
            }
            if has_b {
                lut.b[v] = (norm * p.bw) as u16;
            }
        }
        lut
    }
}

#[inline]
fn build_channel_params(
    mins: &[f32],
    maxs: &[f32],
    colors: &[u32],
) -> SmallList<ChannelParam, STACK_CHANNELS> {
    let nc = mins.len();
    let mut params = SmallList::<ChannelParam, STACK_CHANNELS>::with_len(nc);
    let dst = params.as_mut_slice();
    for c in 0..nc {
        dst[c] = ChannelParam::from_min_max_color(mins[c], maxs[c], colors[c]);
    }
    params
}

#[inline]
fn should_apply_gamma(gamma: f32) -> bool {
    gamma.is_finite() && gamma > 0.0 && (gamma - 1.0).abs() > 1e-4
}

/// Build 256-entry gamma LUT matching `QuPathViewer.createGammaOp(gamma)`:
/// `lut[i] = clamp((int)(pow(i / 255.0, gamma) * 255.0), 0, 255)`.
#[inline]
pub(crate) fn build_gamma_lut(gamma: f32) -> [u8; 256] {
    let mut lut = [0u8; 256];
    let g = gamma as f64;
    for i in 0..256 {
        let v = ((i as f64 / 255.0).powf(g) * 255.0).clamp(0.0, 255.0);
        lut[i] = v as u8;
    }
    lut
}

#[inline(always)]
fn clamp01(v: f32) -> f32 {
    let a = if v > 0.0 { v } else { 0.0 };
    if a < 1.0 { a } else { 1.0 }
}

#[inline(always)]
fn clamp255(v: f32) -> f32 {
    let a = if v > 0.0 { v } else { 0.0 };
    if a < 255.0 { a } else { 255.0 }
}

/// Fast multiply-add without ever calling libm `fmaf()` on baseline x86_64 SSE2 targets!
/// On `aarch64`, hardware FMA is baseline; on `x86_64`, AVX2+FMA is dispatched dynamically.
#[inline(always)]
fn fmadd_fast(a: f32, b: f32, c: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        a.mul_add(b, c)
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a * b + c
    }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma() -> bool {
    static DETECTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let v = DETECTED.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2") && std::is_x86_feature_detected!("fma");
    DETECTED.store(if ok { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    ok
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn has_avx2_fma_f16c() -> bool {
    static DETECTED: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
    let v = DETECTED.load(std::sync::atomic::Ordering::Relaxed);
    if v != 0 {
        return v == 2;
    }
    let ok = std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma")
        && std::is_x86_feature_detected!("f16c");
    DETECTED.store(if ok { 2 } else { 1 }, std::sync::atomic::Ordering::Relaxed);
    ok
}

macro_rules! fma_mode {
    (fma, $a:expr, $b:expr, $c:expr) => {
        ($a).mul_add($b, $c)
    };
    (generic, $a:expr, $b:expr, $c:expr) => {
        fmadd_fast($a, $b, $c)
    };
}

macro_rules! accumulate_f32_body {
    ($mode:ident, $src:expr, $p:expr, $acc_r:expr, $acc_g:expr, $acc_b:expr) => {{
        let len = $src
            .len()
            .min($acc_r.len())
            .min($acc_g.len())
            .min($acc_b.len());
        let src = &$src[..len];
        let acc_r = &mut $acc_r[..len];
        let acc_g = &mut $acc_g[..len];
        let acc_b = &mut $acc_b[..len];
        let sc = $p.scale;
        let off = $p.offset;
        let rw = $p.rw;
        let gw = $p.gw;
        let bw = $p.bw;
        match $p.mask {
            0 => {}
            1 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                    acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                }
            }
            2 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                    acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                }
            }
            3 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                    acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                    acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                }
            }
            4 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                    acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                }
            }
            5 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                    acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                    acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                }
            }
            6 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                    acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                    acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                }
            }
            _ => {
                if rw == gw && gw == bw {
                    for i in 0..len {
                        let w = clamp01(fma_mode!($mode, src[i], sc, off)) * rw;
                        acc_r[i] += w;
                        acc_g[i] += w;
                        acc_b[i] += w;
                    }
                } else {
                    for i in 0..len {
                        let norm = clamp01(fma_mode!($mode, src[i], sc, off));
                        acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                        acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                        acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                    }
                }
            }
        }
    }};
}

macro_rules! accumulate_u16_body {
    ($mode:ident, $src:expr, $p:expr, $acc_r:expr, $acc_g:expr, $acc_b:expr) => {{
        let len = $src
            .len()
            .min($acc_r.len())
            .min($acc_g.len())
            .min($acc_b.len());
        let src = &$src[..len];
        let acc_r = &mut $acc_r[..len];
        let acc_g = &mut $acc_g[..len];
        let acc_b = &mut $acc_b[..len];
        let sc = $p.scale;
        let off = $p.offset;
        let rw = $p.rw;
        let gw = $p.gw;
        let bw = $p.bw;
        match $p.mask {
            0 => {}
            1 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                    acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                }
            }
            2 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                    acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                }
            }
            3 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                    acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                    acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                }
            }
            4 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                    acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                }
            }
            5 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                    acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                    acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                }
            }
            6 => {
                for i in 0..len {
                    let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                    acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                    acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                }
            }
            _ => {
                if rw == gw && gw == bw {
                    for i in 0..len {
                        let w = clamp01(fma_mode!($mode, src[i] as f32, sc, off)) * rw;
                        acc_r[i] += w;
                        acc_g[i] += w;
                        acc_b[i] += w;
                    }
                } else {
                    for i in 0..len {
                        let norm = clamp01(fma_mode!($mode, src[i] as f32, sc, off));
                        acc_r[i] = fma_mode!($mode, norm, rw, acc_r[i]);
                        acc_g[i] = fma_mode!($mode, norm, gw, acc_g[i]);
                        acc_b[i] = fma_mode!($mode, norm, bw, acc_b[i]);
                    }
                }
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_f32_masked_avx2(
    src: &[f32],
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    accumulate_f32_body!(fma, src, p, acc_r, acc_g, acc_b);
}

#[inline(always)]
fn accumulate_f32_masked(
    src: &[f32],
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    if p.mask == 0 || src.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            accumulate_f32_masked_avx2(src, p, acc_r, acc_g, acc_b);
        }
        return;
    }
    accumulate_f32_body!(generic, src, p, acc_r, acc_g, acc_b);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accumulate_u16_masked_avx2(
    src: &[u16],
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    accumulate_u16_body!(fma, src, p, acc_r, acc_g, acc_b);
}

#[inline(always)]
fn accumulate_u16_masked(
    src: &[u16],
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    if p.mask == 0 || src.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            accumulate_u16_masked_avx2(src, p, acc_r, acc_g, acc_b);
        }
        return;
    }
    accumulate_u16_body!(generic, src, p, acc_r, acc_g, acc_b);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma,f16c")]
unsafe fn accumulate_f16_masked_avx2_f16c(
    src: &[u16],
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_cvtph_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_max_ps,
        _mm256_min_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_setzero_ps, _mm256_storeu_ps,
        _mm_loadu_si128,
    };
    let len = src
        .len()
        .min(acc_r.len())
        .min(acc_g.len())
        .min(acc_b.len());
    let chunks = len / 8;
    let sp = src.as_ptr();
    let rp = acc_r.as_mut_ptr();
    let gp = acc_g.as_mut_ptr();
    let bp = acc_b.as_mut_ptr();
    let v_sc = _mm256_set1_ps(p.scale);
    let v_off = _mm256_set1_ps(p.offset);
    let v_zero = _mm256_setzero_ps();
    let v_one = _mm256_set1_ps(1.0);
    let v_rw = _mm256_set1_ps(p.rw);
    let v_gw = _mm256_set1_ps(p.gw);
    let v_bw = _mm256_set1_ps(p.bw);

    macro_rules! f16_loop {
        ($body:expr) => {
            for k in 0..chunks {
                let off = k * 8;
                let h = unsafe { _mm_loadu_si128(sp.add(off) as *const _) };
                let v = _mm256_cvtph_ps(h);
                let norm = _mm256_min_ps(_mm256_max_ps(_mm256_fmadd_ps(v, v_sc, v_off), v_zero), v_one);
                ($body)(off, norm);
            }
        };
    }

    match p.mask {
        0 => return,
        1 => f16_loop!(|off: usize, norm| {
            let r = unsafe { _mm256_loadu_ps(rp.add(off)) };
            unsafe { _mm256_storeu_ps(rp.add(off), _mm256_fmadd_ps(norm, v_rw, r)) };
        }),
        2 => f16_loop!(|off: usize, norm| {
            let g = unsafe { _mm256_loadu_ps(gp.add(off)) };
            unsafe { _mm256_storeu_ps(gp.add(off), _mm256_fmadd_ps(norm, v_gw, g)) };
        }),
        3 => f16_loop!(|off: usize, norm| {
            let r = unsafe { _mm256_loadu_ps(rp.add(off)) };
            let g = unsafe { _mm256_loadu_ps(gp.add(off)) };
            unsafe { _mm256_storeu_ps(rp.add(off), _mm256_fmadd_ps(norm, v_rw, r)) };
            unsafe { _mm256_storeu_ps(gp.add(off), _mm256_fmadd_ps(norm, v_gw, g)) };
        }),
        4 => f16_loop!(|off: usize, norm| {
            let b = unsafe { _mm256_loadu_ps(bp.add(off)) };
            unsafe { _mm256_storeu_ps(bp.add(off), _mm256_fmadd_ps(norm, v_bw, b)) };
        }),
        5 => f16_loop!(|off: usize, norm| {
            let r = unsafe { _mm256_loadu_ps(rp.add(off)) };
            let b = unsafe { _mm256_loadu_ps(bp.add(off)) };
            unsafe { _mm256_storeu_ps(rp.add(off), _mm256_fmadd_ps(norm, v_rw, r)) };
            unsafe { _mm256_storeu_ps(bp.add(off), _mm256_fmadd_ps(norm, v_bw, b)) };
        }),
        6 => f16_loop!(|off: usize, norm| {
            let g = unsafe { _mm256_loadu_ps(gp.add(off)) };
            let b = unsafe { _mm256_loadu_ps(bp.add(off)) };
            unsafe { _mm256_storeu_ps(gp.add(off), _mm256_fmadd_ps(norm, v_gw, g)) };
            unsafe { _mm256_storeu_ps(bp.add(off), _mm256_fmadd_ps(norm, v_bw, b)) };
        }),
        _ => {
            if p.rw == p.gw && p.gw == p.bw {
                f16_loop!(|off: usize, norm| {
                    let w = _mm256_mul_ps(norm, v_rw);
                    let r = unsafe { _mm256_loadu_ps(rp.add(off)) };
                    let g = unsafe { _mm256_loadu_ps(gp.add(off)) };
                    let b = unsafe { _mm256_loadu_ps(bp.add(off)) };
                    unsafe { _mm256_storeu_ps(rp.add(off), _mm256_add_ps(r, w)) };
                    unsafe { _mm256_storeu_ps(gp.add(off), _mm256_add_ps(g, w)) };
                    unsafe { _mm256_storeu_ps(bp.add(off), _mm256_add_ps(b, w)) };
                });
            } else {
                f16_loop!(|off: usize, norm| {
                    let r = unsafe { _mm256_loadu_ps(rp.add(off)) };
                    let g = unsafe { _mm256_loadu_ps(gp.add(off)) };
                    let b = unsafe { _mm256_loadu_ps(bp.add(off)) };
                    unsafe { _mm256_storeu_ps(rp.add(off), _mm256_fmadd_ps(norm, v_rw, r)) };
                    unsafe { _mm256_storeu_ps(gp.add(off), _mm256_fmadd_ps(norm, v_gw, g)) };
                    unsafe { _mm256_storeu_ps(bp.add(off), _mm256_fmadd_ps(norm, v_bw, b)) };
                });
            }
        }
    }

    let tail_start = chunks * 8;
    if tail_start < len {
        let mut tail = [0.0f32; 8];
        let rem = len - tail_start;
        for i in 0..rem {
            tail[i] = crate::tiff::f16_bits_to_f32(src[tail_start + i]);
        }
        accumulate_f32_body!(
            fma,
            &tail[..rem],
            p,
            &mut acc_r[tail_start..len],
            &mut acc_g[tail_start..len],
            &mut acc_b[tail_start..len]
        );
    }
}

#[inline(always)]
fn accumulate_f16_masked(
    src: &[u16],
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    if p.mask == 0 || src.is_empty() {
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma_f16c() {
        unsafe {
            accumulate_f16_masked_avx2_f16c(src, p, acc_r, acc_g, acc_b);
        }
        return;
    }
    let len = src
        .len()
        .min(acc_r.len())
        .min(acc_g.len())
        .min(acc_b.len());
    let mut off = 0usize;
    let mut tmp = [0.0f32; COMPOSITE_TILE_PIXELS];
    while off < len {
        let n = (len - off).min(COMPOSITE_TILE_PIXELS);
        crate::tiff::unpack_f16_to_f32_slice(&src[off..off + n], &mut tmp[..n]);
        accumulate_f32_masked(
            &tmp[..n],
            p,
            &mut acc_r[off..off + n],
            &mut acc_g[off..off + n],
            &mut acc_b[off..off + n],
        );
        off += n;
    }
}

#[inline(always)]
fn accumulate_u8_lut_masked(
    src: &[u8],
    lut: &U8ChannelLut,
    acc_r: &mut [u16],
    acc_g: &mut [u16],
    acc_b: &mut [u16],
) {
    let len = src.len();
    match lut.mask {
        0 => {}
        1 => {
            let lr = &lut.r;
            for i in 0..len {
                acc_r[i] += lr[src[i] as usize];
            }
        }
        2 => {
            let lg = &lut.g;
            for i in 0..len {
                acc_g[i] += lg[src[i] as usize];
            }
        }
        3 => {
            let lr = &lut.r;
            let lg = &lut.g;
            for i in 0..len {
                let v = src[i] as usize;
                acc_r[i] += lr[v];
                acc_g[i] += lg[v];
            }
        }
        4 => {
            let lb = &lut.b;
            for i in 0..len {
                acc_b[i] += lb[src[i] as usize];
            }
        }
        5 => {
            let lr = &lut.r;
            let lb = &lut.b;
            for i in 0..len {
                let v = src[i] as usize;
                acc_r[i] += lr[v];
                acc_b[i] += lb[v];
            }
        }
        6 => {
            let lg = &lut.g;
            let lb = &lut.b;
            for i in 0..len {
                let v = src[i] as usize;
                acc_g[i] += lg[v];
                acc_b[i] += lb[v];
            }
        }
        _ => {
            let lr = &lut.r;
            let lg = &lut.g;
            let lb = &lut.b;
            for i in 0..len {
                let v = src[i] as usize;
                acc_r[i] += lr[v];
                acc_g[i] += lg[v];
                acc_b[i] += lb[v];
            }
        }
    }
}

#[inline(always)]
fn accumulate_generic_pixel_bytes_masked(
    plane: &[u8],
    pixel_type: u32,
    start_px: usize,
    len: usize,
    p: ChannelParam,
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
) {
    if p.mask == 0 || len == 0 {
        return;
    }
    match pixel_type {
        crate::tiff::PIXEL_FLOAT32 => {
            if let Ok(fp) = bytemuck::try_cast_slice::<u8, f32>(plane) {
                accumulate_f32_masked(&fp[start_px..start_px + len], p, acc_r, acc_g, acc_b);
                return;
            }
        }
        crate::tiff::PIXEL_FLOAT16 => {
            if let Ok(hp) = bytemuck::try_cast_slice::<u8, u16>(plane) {
                accumulate_f16_masked(&hp[start_px..start_px + len], p, acc_r, acc_g, acc_b);
                return;
            }
        }
        crate::tiff::PIXEL_UINT16 => {
            if let Ok(up) = bytemuck::try_cast_slice::<u8, u16>(plane) {
                accumulate_u16_masked(&up[start_px..start_px + len], p, acc_r, acc_g, acc_b);
                return;
            }
        }
        _ => {}
    }

    // Gather into a stack f32 scratch buffer (len <= COMPOSITE_TILE_PIXELS) then delegate to SIMD accumulate_f32_masked!
    debug_assert!(len <= COMPOSITE_TILE_PIXELS);
    let mut tmp = [0.0f32; COMPOSITE_TILE_PIXELS];
    let n = len.min(COMPOSITE_TILE_PIXELS);
    match pixel_type {
        crate::tiff::PIXEL_UINT8 => {
            for i in 0..n {
                tmp[i] = plane[start_px + i] as f32;
            }
        }
        crate::tiff::PIXEL_INT8 => {
            for i in 0..n {
                tmp[i] = (plane[start_px + i] as i8) as f32;
            }
        }
        crate::tiff::PIXEL_UINT16 => {
            for i in 0..n {
                let o = (start_px + i) * 2;
                tmp[i] = u16::from_ne_bytes([plane[o], plane[o + 1]]) as f32;
            }
        }
        crate::tiff::PIXEL_INT16 => {
            if let Ok(ip) = bytemuck::try_cast_slice::<u8, i16>(plane) {
                let s = &ip[start_px..start_px + n];
                for i in 0..n {
                    tmp[i] = s[i] as f32;
                }
            } else {
                for i in 0..n {
                    let o = (start_px + i) * 2;
                    tmp[i] = i16::from_ne_bytes([plane[o], plane[o + 1]]) as f32;
                }
            }
        }
        crate::tiff::PIXEL_UINT32 => {
            if let Ok(up) = bytemuck::try_cast_slice::<u8, u32>(plane) {
                let s = &up[start_px..start_px + n];
                for i in 0..n {
                    tmp[i] = s[i] as f32;
                }
            } else {
                for i in 0..n {
                    let o = (start_px + i) * 4;
                    tmp[i] = u32::from_ne_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]]) as f32;
                }
            }
        }
        crate::tiff::PIXEL_INT32 => {
            if let Ok(ip) = bytemuck::try_cast_slice::<u8, i32>(plane) {
                let s = &ip[start_px..start_px + n];
                for i in 0..n {
                    tmp[i] = s[i] as f32;
                }
            } else {
                for i in 0..n {
                    let o = (start_px + i) * 4;
                    tmp[i] = i32::from_ne_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]]) as f32;
                }
            }
        }
        crate::tiff::PIXEL_FLOAT32 => {
            for i in 0..n {
                let o = (start_px + i) * 4;
                tmp[i] = f32::from_ne_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]]);
            }
        }
        crate::tiff::PIXEL_FLOAT16 => {
            for i in 0..n {
                let o = (start_px + i) * 2;
                tmp[i] = crate::tiff::f16_bits_to_f32(u16::from_ne_bytes([plane[o], plane[o + 1]]));
            }
        }
        crate::tiff::PIXEL_FLOAT64 => {
            if let Ok(dp) = bytemuck::try_cast_slice::<u8, f64>(plane) {
                let s = &dp[start_px..start_px + n];
                for i in 0..n {
                    tmp[i] = s[i] as f32;
                }
            } else {
                for i in 0..n {
                    let o = (start_px + i) * 8;
                    tmp[i] = f64::from_ne_bytes([
                        plane[o],
                        plane[o + 1],
                        plane[o + 2],
                        plane[o + 3],
                        plane[o + 4],
                        plane[o + 5],
                        plane[o + 6],
                        plane[o + 7],
                    ]) as f32;
                }
            }
        }
        _ => return,
    }
    accumulate_f32_masked(&tmp[..n], p, acc_r, acc_g, acc_b);
}

macro_rules! pack_f32_rgb_body {
    ($acc_r:expr, $acc_g:expr, $acc_b:expr, $do_invert:expr, $use_gamma:expr, $gamma_lut:expr, $dst:expr) => {{
        let len = $dst
            .len()
            .min($acc_r.len())
            .min($acc_g.len())
            .min($acc_b.len());
        let acc_r = &$acc_r[..len];
        let acc_g = &$acc_g[..len];
        let acc_b = &$acc_b[..len];
        let dst = &mut $dst[..len];
        if !$do_invert && !$use_gamma {
            for i in 0..len {
                // Safety: clamp255 guarantees a finite value in [0.0, 255.0] for all f32 inputs including NaN/Inf.
                let r = unsafe { clamp255(acc_r[i] + 0.5).to_int_unchecked::<i32>() as u32 };
                let g = unsafe { clamp255(acc_g[i] + 0.5).to_int_unchecked::<i32>() as u32 };
                let b = unsafe { clamp255(acc_b[i] + 0.5).to_int_unchecked::<i32>() as u32 };
                dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        } else if !$do_invert {
            for i in 0..len {
                let r = $gamma_lut[unsafe { clamp255(acc_r[i] + 0.5).to_int_unchecked::<i32>() as usize }] as u32;
                let g = $gamma_lut[unsafe { clamp255(acc_g[i] + 0.5).to_int_unchecked::<i32>() as usize }] as u32;
                let b = $gamma_lut[unsafe { clamp255(acc_b[i] + 0.5).to_int_unchecked::<i32>() as usize }] as u32;
                dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        } else if !$use_gamma {
            for i in 0..len {
                let r = 255 - unsafe { clamp255(acc_r[i] + 0.5).to_int_unchecked::<i32>() as u32 };
                let g = 255 - unsafe { clamp255(acc_g[i] + 0.5).to_int_unchecked::<i32>() as u32 };
                let b = 255 - unsafe { clamp255(acc_b[i] + 0.5).to_int_unchecked::<i32>() as u32 };
                dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        } else {
            for i in 0..len {
                let r = $gamma_lut[255 - unsafe { clamp255(acc_r[i] + 0.5).to_int_unchecked::<i32>() as usize }] as u32;
                let g = $gamma_lut[255 - unsafe { clamp255(acc_g[i] + 0.5).to_int_unchecked::<i32>() as usize }] as u32;
                let b = $gamma_lut[255 - unsafe { clamp255(acc_b[i] + 0.5).to_int_unchecked::<i32>() as usize }] as u32;
                dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        }
    }};
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn pack_f32_rgb_avx2(
    acc_r: &[f32],
    acc_g: &[f32],
    acc_b: &[f32],
    do_invert: bool,
    use_gamma: bool,
    gamma_lut: &[u8; 256],
    dst: &mut [u32],
) {
    pack_f32_rgb_body!(acc_r, acc_g, acc_b, do_invert, use_gamma, gamma_lut, dst);
}

#[inline(always)]
fn pack_f32_rgb(
    acc_r: &[f32],
    acc_g: &[f32],
    acc_b: &[f32],
    do_invert: bool,
    use_gamma: bool,
    gamma_lut: &[u8; 256],
    dst: &mut [u32],
) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        unsafe {
            pack_f32_rgb_avx2(acc_r, acc_g, acc_b, do_invert, use_gamma, gamma_lut, dst);
        }
        return;
    }
    pack_f32_rgb_body!(acc_r, acc_g, acc_b, do_invert, use_gamma, gamma_lut, dst);
}

#[inline(always)]
fn pack_u16_rgb(
    acc_r: &[u16],
    acc_g: &[u16],
    acc_b: &[u16],
    do_invert: bool,
    use_gamma: bool,
    gamma_lut: &[u8; 256],
    dst: &mut [u32],
) {
    let len = dst.len();
    if !do_invert && !use_gamma {
        for i in 0..len {
            let r = acc_r[i].min(255) as u32;
            let g = acc_g[i].min(255) as u32;
            let b = acc_b[i].min(255) as u32;
            dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
    } else if !do_invert {
        for i in 0..len {
            let r = gamma_lut[acc_r[i].min(255) as usize] as u32;
            let g = gamma_lut[acc_g[i].min(255) as usize] as u32;
            let b = gamma_lut[acc_b[i].min(255) as usize] as u32;
            dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
    } else if !use_gamma {
        for i in 0..len {
            let r = 255 - (acc_r[i].min(255) as u32);
            let g = 255 - (acc_g[i].min(255) as u32);
            let b = 255 - (acc_b[i].min(255) as u32);
            dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
    } else {
        for i in 0..len {
            let r = gamma_lut[255 - (acc_r[i].min(255) as usize)] as u32;
            let g = gamma_lut[255 - (acc_g[i].min(255) as usize)] as u32;
            let b = gamma_lut[255 - (acc_b[i].min(255) as usize)] as u32;
            dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
        }
    }
}

fn composite_f32_slices(
    planes: &[&[f32]],
    params: &[ChannelParam],
    do_invert: bool,
    gamma: f32,
    out: &mut [u32],
) {
    let n_pixels = out.len();
    if n_pixels == 0 {
        return;
    }
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };

    let process_grain = |grain_idx: usize, grain_dst: &mut [u32]| {
        let grain_base = grain_idx * PARALLEL_GRAIN_PIXELS;
        let mut acc_r = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0.0f32; COMPOSITE_TILE_PIXELS];

        for (sub_idx, dst) in grain_dst.chunks_mut(COMPOSITE_TILE_PIXELS).enumerate() {
            let base = grain_base + sub_idx * COMPOSITE_TILE_PIXELS;
            let len = dst.len();
            acc_r[..len].fill(0.0);
            acc_g[..len].fill(0.0);
            acc_b[..len].fill(0.0);

            for c in 0..params.len() {
                accumulate_f32_masked(
                    &planes[c][base..base + len],
                    params[c],
                    &mut acc_r[..len],
                    &mut acc_g[..len],
                    &mut acc_b[..len],
                );
            }

            pack_f32_rgb(
                &acc_r[..len],
                &acc_g[..len],
                &acc_b[..len],
                do_invert,
                use_gamma,
                &gamma_lut,
                dst,
            );
        }
    };

    if n_pixels >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(PARALLEL_GRAIN_PIXELS)
            .enumerate()
            .for_each(|(idx, dst)| process_grain(idx, dst));
    } else {
        process_grain(0, out);
    }
}

fn composite_f16_slices(
    planes: &[&[u16]],
    params: &[ChannelParam],
    do_invert: bool,
    gamma: f32,
    out: &mut [u32],
) {
    let n_pixels = out.len();
    if n_pixels == 0 {
        return;
    }
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };

    let process_grain = |grain_idx: usize, grain_dst: &mut [u32]| {
        let grain_base = grain_idx * PARALLEL_GRAIN_PIXELS;
        let mut acc_r = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0.0f32; COMPOSITE_TILE_PIXELS];

        for (sub_idx, dst) in grain_dst.chunks_mut(COMPOSITE_TILE_PIXELS).enumerate() {
            let base = grain_base + sub_idx * COMPOSITE_TILE_PIXELS;
            let len = dst.len();
            acc_r[..len].fill(0.0);
            acc_g[..len].fill(0.0);
            acc_b[..len].fill(0.0);

            for c in 0..params.len() {
                accumulate_f16_masked(
                    &planes[c][base..base + len],
                    params[c],
                    &mut acc_r[..len],
                    &mut acc_g[..len],
                    &mut acc_b[..len],
                );
            }

            pack_f32_rgb(
                &acc_r[..len],
                &acc_g[..len],
                &acc_b[..len],
                do_invert,
                use_gamma,
                &gamma_lut,
                dst,
            );
        }
    };

    if n_pixels >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(PARALLEL_GRAIN_PIXELS)
            .enumerate()
            .for_each(|(idx, dst)| process_grain(idx, dst));
    } else {
        process_grain(0, out);
    }
}

fn composite_u16_slices(
    planes: &[&[u16]],
    params: &[ChannelParam],
    do_invert: bool,
    gamma: f32,
    out: &mut [u32],
) {
    let n_pixels = out.len();
    if n_pixels == 0 {
        return;
    }
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };

    let process_grain = |grain_idx: usize, grain_dst: &mut [u32]| {
        let grain_base = grain_idx * PARALLEL_GRAIN_PIXELS;
        let mut acc_r = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0.0f32; COMPOSITE_TILE_PIXELS];

        for (sub_idx, dst) in grain_dst.chunks_mut(COMPOSITE_TILE_PIXELS).enumerate() {
            let base = grain_base + sub_idx * COMPOSITE_TILE_PIXELS;
            let len = dst.len();
            acc_r[..len].fill(0.0);
            acc_g[..len].fill(0.0);
            acc_b[..len].fill(0.0);

            for c in 0..params.len() {
                accumulate_u16_masked(
                    &planes[c][base..base + len],
                    params[c],
                    &mut acc_r[..len],
                    &mut acc_g[..len],
                    &mut acc_b[..len],
                );
            }

            pack_f32_rgb(
                &acc_r[..len],
                &acc_g[..len],
                &acc_b[..len],
                do_invert,
                use_gamma,
                &gamma_lut,
                dst,
            );
        }
    };

    if n_pixels >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(PARALLEL_GRAIN_PIXELS)
            .enumerate()
            .for_each(|(idx, dst)| process_grain(idx, dst));
    } else {
        process_grain(0, out);
    }
}

fn composite_u8_slices(
    planes: &[&[u8]],
    params: &[ChannelParam],
    do_invert: bool,
    gamma: f32,
    out: &mut [u32],
) {
    let n_pixels = out.len();
    if n_pixels == 0 {
        return;
    }
    let nc = params.len();
    let mut luts = SmallList::<U8ChannelLut, U8_STACK_CHANNELS>::with_len(nc);
    {
        let lut_slice = luts.as_mut_slice();
        for c in 0..nc {
            lut_slice[c] = U8ChannelLut::from_param(params[c]);
        }
    }
    let lut_slice = luts.as_slice();

    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };

    let process_grain = |grain_idx: usize, grain_dst: &mut [u32]| {
        let grain_base = grain_idx * PARALLEL_GRAIN_PIXELS;
        let mut acc_r = [0u16; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0u16; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0u16; COMPOSITE_TILE_PIXELS];

        for (sub_idx, dst) in grain_dst.chunks_mut(COMPOSITE_TILE_PIXELS).enumerate() {
            let base = grain_base + sub_idx * COMPOSITE_TILE_PIXELS;
            let len = dst.len();
            acc_r[..len].fill(0);
            acc_g[..len].fill(0);
            acc_b[..len].fill(0);

            for c in 0..nc {
                accumulate_u8_lut_masked(
                    &planes[c][base..base + len],
                    &lut_slice[c],
                    &mut acc_r[..len],
                    &mut acc_g[..len],
                    &mut acc_b[..len],
                );
            }

            pack_u16_rgb(
                &acc_r[..len],
                &acc_g[..len],
                &acc_b[..len],
                do_invert,
                use_gamma,
                &gamma_lut,
                dst,
            );
        }
    };

    if n_pixels >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(PARALLEL_GRAIN_PIXELS)
            .enumerate()
            .for_each(|(idx, dst)| process_grain(idx, dst));
    } else {
        process_grain(0, out);
    }
}

/// Composite `n_channels` planar `f32` channels (each of length `n_pixels`) into packed `0xFFRRGGBB` `u32` pixels.
///
/// Channel parameters are passed as parallel arrays of length `n_channels`:
/// - `mins[c]`, `maxs[c]`: display range for channel `c`
/// - `colors[c]`: packed RGB `0x00RRGGBB` color for channel `c`
/// - `invert`: if != 0, invert final RGB (`255 - r`, `255 - g`, `255 - b`)
/// - `gamma`: if != 1.0 and > 0.0, apply gamma LUT in the same fused pass!
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_composite_f32(
    planes_ptr: *const *const f32,
    n_channels: u32,
    n_pixels: usize,
    mins_ptr: *const f32,
    maxs_ptr: *const f32,
    colors_ptr: *const u32,
    invert: u32,
    gamma: f32,
    out_rgb_ptr: *mut u32,
) -> i32 {
    crate::init_rayon_once();
    if out_rgb_ptr.is_null() || n_pixels == 0 {
        return -1;
    }
    let nc = n_channels as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, n_pixels) };
    if nc == 0
        || planes_ptr.is_null()
        || mins_ptr.is_null()
        || maxs_ptr.is_null()
        || colors_ptr.is_null()
    {
        let fill = if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 };
        out.fill(fill);
        return 0;
    }

    let plane_ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, nc) };
    let mins = unsafe { std::slice::from_raw_parts(mins_ptr, nc) };
    let maxs = unsafe { std::slice::from_raw_parts(maxs_ptr, nc) };
    let colors = unsafe { std::slice::from_raw_parts(colors_ptr, nc) };

    let mut planes = SmallPlanes::<f32>::with_len(nc);
    {
        let p_slice = planes.as_mut_slice();
        for c in 0..nc {
            if plane_ptrs[c].is_null() {
                return -2;
            }
            p_slice[c] = unsafe { std::slice::from_raw_parts(plane_ptrs[c], n_pixels) };
        }
    }
    let params = build_channel_params(mins, maxs, colors);
    composite_f32_slices(planes.as_slice(), params.as_slice(), invert != 0, gamma, out);
    0
}

/// Composite `n_channels` planar `u16` channels into packed `0xFFRRGGBB` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_composite_u16(
    planes_ptr: *const *const u16,
    n_channels: u32,
    n_pixels: usize,
    mins_ptr: *const f32,
    maxs_ptr: *const f32,
    colors_ptr: *const u32,
    invert: u32,
    gamma: f32,
    out_rgb_ptr: *mut u32,
) -> i32 {
    crate::init_rayon_once();
    if out_rgb_ptr.is_null() || n_pixels == 0 {
        return -1;
    }
    let nc = n_channels as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, n_pixels) };
    if nc == 0
        || planes_ptr.is_null()
        || mins_ptr.is_null()
        || maxs_ptr.is_null()
        || colors_ptr.is_null()
    {
        out.fill(if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 });
        return 0;
    }

    let plane_ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, nc) };
    let mins = unsafe { std::slice::from_raw_parts(mins_ptr, nc) };
    let maxs = unsafe { std::slice::from_raw_parts(maxs_ptr, nc) };
    let colors = unsafe { std::slice::from_raw_parts(colors_ptr, nc) };

    let mut planes = SmallPlanes::<u16>::with_len(nc);
    {
        let p_slice = planes.as_mut_slice();
        for c in 0..nc {
            if plane_ptrs[c].is_null() {
                return -2;
            }
            p_slice[c] = unsafe { std::slice::from_raw_parts(plane_ptrs[c], n_pixels) };
        }
    }
    let params = build_channel_params(mins, maxs, colors);
    composite_u16_slices(planes.as_slice(), params.as_slice(), invert != 0, gamma, out);
    0
}

/// Composite `n_channels` planar `u8` channels into packed `0xFFRRGGBB` `u32` pixels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_composite_u8(
    planes_ptr: *const *const u8,
    n_channels: u32,
    n_pixels: usize,
    mins_ptr: *const f32,
    maxs_ptr: *const f32,
    colors_ptr: *const u32,
    invert: u32,
    gamma: f32,
    out_rgb_ptr: *mut u32,
) -> i32 {
    crate::init_rayon_once();
    if out_rgb_ptr.is_null() || n_pixels == 0 {
        return -1;
    }
    let nc = n_channels as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, n_pixels) };
    if nc == 0
        || planes_ptr.is_null()
        || mins_ptr.is_null()
        || maxs_ptr.is_null()
        || colors_ptr.is_null()
    {
        out.fill(if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 });
        return 0;
    }

    let plane_ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, nc) };
    let mins = unsafe { std::slice::from_raw_parts(mins_ptr, nc) };
    let maxs = unsafe { std::slice::from_raw_parts(maxs_ptr, nc) };
    let colors = unsafe { std::slice::from_raw_parts(colors_ptr, nc) };

    let mut planes = SmallPlanes::<u8>::with_len(nc);
    {
        let p_slice = planes.as_mut_slice();
        for c in 0..nc {
            if plane_ptrs[c].is_null() {
                return -2;
            }
            p_slice[c] = unsafe { std::slice::from_raw_parts(plane_ptrs[c], n_pixels) };
        }
    }
    let params = build_channel_params(mins, maxs, colors);
    composite_u8_slices(planes.as_slice(), params.as_slice(), invert != 0, gamma, out);
    0
}

/// Composite 1:1 planar byte slices (all of `n_pixels` samples of `pixel_type`) directly into `out`.
pub(crate) fn composite_planar_bytes_1to1(
    planes: &[&[u8]],
    pixel_type: u32,
    n_pixels: usize,
    mins: &[f32],
    maxs: &[f32],
    colors: &[u32],
    invert: bool,
    gamma: f32,
    out: &mut [u32],
) -> Result<(), String> {
    if n_pixels == 0 {
        return Ok(());
    }
    if out.len() < n_pixels {
        return Err("output buffer too small".into());
    }
    let out = &mut out[..n_pixels];
    let nc = planes.len();
    if nc == 0 {
        out.fill(if invert { 0xFFFFFFFF } else { 0xFF000000 });
        return Ok(());
    }
    let params = build_channel_params(mins, maxs, colors);

    match pixel_type {
        crate::tiff::PIXEL_FLOAT32 => {
            let mut typed = SmallPlanes::<f32>::with_len(nc);
            let mut all_aligned = true;
            {
                let dst = typed.as_mut_slice();
                for c in 0..nc {
                    if let Ok(s) = bytemuck::try_cast_slice::<u8, f32>(planes[c]) {
                        if s.len() >= n_pixels {
                            dst[c] = &s[..n_pixels];
                            continue;
                        }
                    }
                    all_aligned = false;
                    break;
                }
            }
            if all_aligned {
                composite_f32_slices(typed.as_slice(), params.as_slice(), invert, gamma, out);
                return Ok(());
            }
        }
        crate::tiff::PIXEL_FLOAT16 => {
            let mut typed = SmallPlanes::<u16>::with_len(nc);
            let mut all_aligned = true;
            {
                let dst = typed.as_mut_slice();
                for c in 0..nc {
                    if let Ok(s) = bytemuck::try_cast_slice::<u8, u16>(planes[c]) {
                        if s.len() >= n_pixels {
                            dst[c] = &s[..n_pixels];
                            continue;
                        }
                    }
                    all_aligned = false;
                    break;
                }
            }
            if all_aligned {
                composite_f16_slices(typed.as_slice(), params.as_slice(), invert, gamma, out);
                return Ok(());
            }
        }
        crate::tiff::PIXEL_UINT16 => {
            let mut typed = SmallPlanes::<u16>::with_len(nc);
            let mut all_aligned = true;
            {
                let dst = typed.as_mut_slice();
                for c in 0..nc {
                    if let Ok(s) = bytemuck::try_cast_slice::<u8, u16>(planes[c]) {
                        if s.len() >= n_pixels {
                            dst[c] = &s[..n_pixels];
                            continue;
                        }
                    }
                    all_aligned = false;
                    break;
                }
            }
            if all_aligned {
                composite_u16_slices(typed.as_slice(), params.as_slice(), invert, gamma, out);
                return Ok(());
            }
        }
        crate::tiff::PIXEL_UINT8 => {
            if planes.iter().all(|p| p.len() >= n_pixels) {
                composite_u8_slices(planes, params.as_slice(), invert, gamma, out);
                return Ok(());
            }
        }
        _ => {}
    }

    // Generic path for I16/I32/U32/F64/I8 (or unaligned F32/U16)
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };
    let p_slice = params.as_slice();

    let process_grain = |grain_idx: usize, grain_dst: &mut [u32]| {
        let grain_base = grain_idx * PARALLEL_GRAIN_PIXELS;
        let mut acc_r = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0.0f32; COMPOSITE_TILE_PIXELS];
        for (sub_idx, dst) in grain_dst.chunks_mut(COMPOSITE_TILE_PIXELS).enumerate() {
            let base = grain_base + sub_idx * COMPOSITE_TILE_PIXELS;
            let len = dst.len();
            acc_r[..len].fill(0.0);
            acc_g[..len].fill(0.0);
            acc_b[..len].fill(0.0);
            for c in 0..nc {
                accumulate_generic_pixel_bytes_masked(
                    planes[c],
                    pixel_type,
                    base,
                    len,
                    p_slice[c],
                    &mut acc_r[..len],
                    &mut acc_g[..len],
                    &mut acc_b[..len],
                );
            }
            pack_f32_rgb(
                &acc_r[..len],
                &acc_g[..len],
                &acc_b[..len],
                invert,
                use_gamma,
                &gamma_lut,
                dst,
            );
        }
    };

    if n_pixels >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(PARALLEL_GRAIN_PIXELS)
            .enumerate()
            .for_each(|(idx, dst)| process_grain(idx, dst));
    } else {
        process_grain(0, out);
    }

    Ok(())
}

/// Pre-cast planar channel slices so alignment checks happen ONCE per composite call (not per row!).
enum TypedChannelPlanes<'a> {
    F32(SmallPlanes<'a, f32>),
    F16(SmallPlanes<'a, u16>),
    U16(SmallPlanes<'a, u16>),
    U8(SmallPlanes<'a, u8>),
    Generic {
        planes: SmallPlanes<'a, u8>,
        pixel_type: u32,
    },
}

impl<'a> TypedChannelPlanes<'a> {
    fn from_slices(slices: &[&'a [u8]], pixel_type: u32) -> Self {
        let nc = slices.len();
        match pixel_type {
            crate::tiff::PIXEL_FLOAT32 => {
                let mut typed = SmallPlanes::<f32>::with_len(nc);
                let mut ok = true;
                {
                    let dst = typed.as_mut_slice();
                    for c in 0..nc {
                        if let Ok(s) = bytemuck::try_cast_slice::<u8, f32>(slices[c]) {
                            dst[c] = s;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return Self::F32(typed);
                }
            }
            crate::tiff::PIXEL_FLOAT16 => {
                let mut typed = SmallPlanes::<u16>::with_len(nc);
                let mut ok = true;
                {
                    let dst = typed.as_mut_slice();
                    for c in 0..nc {
                        if let Ok(s) = bytemuck::try_cast_slice::<u8, u16>(slices[c]) {
                            dst[c] = s;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return Self::F16(typed);
                }
            }
            crate::tiff::PIXEL_UINT16 => {
                let mut typed = SmallPlanes::<u16>::with_len(nc);
                let mut ok = true;
                {
                    let dst = typed.as_mut_slice();
                    for c in 0..nc {
                        if let Ok(s) = bytemuck::try_cast_slice::<u8, u16>(slices[c]) {
                            dst[c] = s;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if ok {
                    return Self::U16(typed);
                }
            }
            crate::tiff::PIXEL_UINT8 => {
                let mut typed = SmallPlanes::<u8>::with_len(nc);
                typed.as_mut_slice().copy_from_slice(slices);
                return Self::U8(typed);
            }
            _ => {}
        }
        let mut generic = SmallPlanes::<u8>::with_len(nc);
        generic.as_mut_slice().copy_from_slice(slices);
        Self::Generic {
            planes: generic,
            pixel_type,
        }
    }
}

struct RowScratch {
    acc_r: [f32; COMPOSITE_TILE_PIXELS],
    acc_g: [f32; COMPOSITE_TILE_PIXELS],
    acc_b: [f32; COMPOSITE_TILE_PIXELS],
    gather_f32: [f32; COMPOSITE_TILE_PIXELS],
    u16_r: [u16; COMPOSITE_TILE_PIXELS],
    u16_g: [u16; COMPOSITE_TILE_PIXELS],
    u16_b: [u16; COMPOSITE_TILE_PIXELS],
    gather_u16: [u16; COMPOSITE_TILE_PIXELS],
    gather_u8: [u8; COMPOSITE_TILE_PIXELS],
}

impl RowScratch {
    #[inline]
    fn new() -> Self {
        Self {
            acc_r: [0.0; COMPOSITE_TILE_PIXELS],
            acc_g: [0.0; COMPOSITE_TILE_PIXELS],
            acc_b: [0.0; COMPOSITE_TILE_PIXELS],
            gather_f32: [0.0; COMPOSITE_TILE_PIXELS],
            u16_r: [0; COMPOSITE_TILE_PIXELS],
            u16_g: [0; COMPOSITE_TILE_PIXELS],
            u16_b: [0; COMPOSITE_TILE_PIXELS],
            gather_u16: [0; COMPOSITE_TILE_PIXELS],
            gather_u8: [0; COMPOSITE_TILE_PIXELS],
        }
    }
}

#[inline]
fn build_u8_luts(
    pixel_type: u32,
    params: &[ChannelParam],
) -> Option<SmallList<U8ChannelLut, U8_STACK_CHANNELS>> {
    if pixel_type != crate::tiff::PIXEL_UINT8 {
        return None;
    }
    let nc = params.len();
    let mut luts = SmallList::<U8ChannelLut, U8_STACK_CHANNELS>::with_len(nc);
    let dst = luts.as_mut_slice();
    for c in 0..nc {
        dst[c] = U8ChannelLut::from_param(params[c]);
    }
    Some(luts)
}

#[inline]
fn gather_generic_resampled(
    plane: &[u8],
    pixel_type: u32,
    s_row: usize,
    seg_x_map: &[u32],
    gather: &mut [f32],
) {
    let len = seg_x_map.len();
    match pixel_type {
        crate::tiff::PIXEL_UINT8 => {
            for i in 0..len {
                gather[i] = plane[s_row + seg_x_map[i] as usize] as f32;
            }
        }
        crate::tiff::PIXEL_INT8 => {
            for i in 0..len {
                gather[i] = (plane[s_row + seg_x_map[i] as usize] as i8) as f32;
            }
        }
        crate::tiff::PIXEL_UINT16 => {
            for i in 0..len {
                let o = (s_row + seg_x_map[i] as usize) * 2;
                gather[i] = u16::from_ne_bytes([plane[o], plane[o + 1]]) as f32;
            }
        }
        crate::tiff::PIXEL_INT16 => {
            if let Ok(ip) = bytemuck::try_cast_slice::<u8, i16>(plane) {
                let row = &ip[s_row..];
                for i in 0..len {
                    gather[i] = row[seg_x_map[i] as usize] as f32;
                }
            } else {
                for i in 0..len {
                    let o = (s_row + seg_x_map[i] as usize) * 2;
                    gather[i] = i16::from_ne_bytes([plane[o], plane[o + 1]]) as f32;
                }
            }
        }
        crate::tiff::PIXEL_INT32 => {
            if let Ok(ip) = bytemuck::try_cast_slice::<u8, i32>(plane) {
                let row = &ip[s_row..];
                for i in 0..len {
                    gather[i] = row[seg_x_map[i] as usize] as f32;
                }
            } else {
                for i in 0..len {
                    let o = (s_row + seg_x_map[i] as usize) * 4;
                    gather[i] = i32::from_ne_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]]) as f32;
                }
            }
        }
        crate::tiff::PIXEL_UINT32 => {
            if let Ok(up) = bytemuck::try_cast_slice::<u8, u32>(plane) {
                let row = &up[s_row..];
                for i in 0..len {
                    gather[i] = row[seg_x_map[i] as usize] as f32;
                }
            } else {
                for i in 0..len {
                    let o = (s_row + seg_x_map[i] as usize) * 4;
                    gather[i] = u32::from_ne_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]]) as f32;
                }
            }
        }
        crate::tiff::PIXEL_FLOAT32 => {
            for i in 0..len {
                let o = (s_row + seg_x_map[i] as usize) * 4;
                gather[i] = f32::from_ne_bytes([plane[o], plane[o + 1], plane[o + 2], plane[o + 3]]);
            }
        }
        crate::tiff::PIXEL_FLOAT16 => {
            for i in 0..len {
                let o = (s_row + seg_x_map[i] as usize) * 2;
                gather[i] = crate::tiff::f16_bits_to_f32(u16::from_ne_bytes([plane[o], plane[o + 1]]));
            }
        }
        crate::tiff::PIXEL_FLOAT64 => {
            if let Ok(dp) = bytemuck::try_cast_slice::<u8, f64>(plane) {
                let row = &dp[s_row..];
                for i in 0..len {
                    gather[i] = row[seg_x_map[i] as usize] as f32;
                }
            } else {
                for i in 0..len {
                    let o = (s_row + seg_x_map[i] as usize) * 8;
                    gather[i] = f64::from_ne_bytes([
                        plane[o],
                        plane[o + 1],
                        plane[o + 2],
                        plane[o + 3],
                        plane[o + 4],
                        plane[o + 5],
                        plane[o + 6],
                        plane[o + 7],
                    ]) as f32;
                }
            }
        }
        _ => gather[..len].fill(0.0),
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn composite_segment_1to1(
    typed: &TypedChannelPlanes<'_>,
    s_start: usize,
    params: &[ChannelParam],
    u8_luts: Option<&[U8ChannelLut]>,
    invert: bool,
    use_gamma: bool,
    gamma_lut: &[u8; 256],
    scratch: &mut RowScratch,
    dst: &mut [u32],
) {
    let len = dst.len();
    debug_assert!(len <= COMPOSITE_TILE_PIXELS);
    let nc = params.len();
    match typed {
        TypedChannelPlanes::F32(planes) => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                accumulate_f32_masked(
                    &p_slices[c][s_start..s_start + len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                dst,
            );
        }
        TypedChannelPlanes::F16(planes) => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                accumulate_f16_masked(
                    &p_slices[c][s_start..s_start + len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                dst,
            );
        }
        TypedChannelPlanes::U16(planes) => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                accumulate_u16_masked(
                    &p_slices[c][s_start..s_start + len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                dst,
            );
        }
        TypedChannelPlanes::U8(planes) => {
            if let Some(luts) = u8_luts {
                let p_slices = planes.as_slice();
                scratch.u16_r[..len].fill(0);
                scratch.u16_g[..len].fill(0);
                scratch.u16_b[..len].fill(0);
                for c in 0..nc {
                    accumulate_u8_lut_masked(
                        &p_slices[c][s_start..s_start + len],
                        &luts[c],
                        &mut scratch.u16_r[..len],
                        &mut scratch.u16_g[..len],
                        &mut scratch.u16_b[..len],
                    );
                }
                pack_u16_rgb(
                    &scratch.u16_r[..len],
                    &scratch.u16_g[..len],
                    &scratch.u16_b[..len],
                    invert,
                    use_gamma,
                    gamma_lut,
                    dst,
                );
            }
        }
        TypedChannelPlanes::Generic { planes, pixel_type } => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                accumulate_generic_pixel_bytes_masked(
                    p_slices[c],
                    *pixel_type,
                    s_start,
                    len,
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                dst,
            );
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn composite_segment_resampled(
    typed: &TypedChannelPlanes<'_>,
    s_row: usize,
    seg_x_map: &[u32],
    is_contiguous: bool,
    params: &[ChannelParam],
    u8_luts: Option<&[U8ChannelLut]>,
    invert: bool,
    use_gamma: bool,
    gamma_lut: &[u8; 256],
    scratch: &mut RowScratch,
    dst: &mut [u32],
) {
    let len = seg_x_map.len();
    if len == 0 {
        return;
    }
    if is_contiguous {
        composite_segment_1to1(
            typed,
            s_row + seg_x_map[0] as usize,
            params,
            u8_luts,
            invert,
            use_gamma,
            gamma_lut,
            scratch,
            &mut dst[..len],
        );
        return;
    }
    debug_assert!(len <= COMPOSITE_TILE_PIXELS);
    let nc = params.len();
    match typed {
        TypedChannelPlanes::F32(planes) => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                if params[c].mask == 0 {
                    continue;
                }
                let row = &p_slices[c][s_row..];
                for i in 0..len {
                    scratch.gather_f32[i] = row[seg_x_map[i] as usize];
                }
                accumulate_f32_masked(
                    &scratch.gather_f32[..len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                &mut dst[..len],
            );
        }
        TypedChannelPlanes::F16(planes) => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                if params[c].mask == 0 {
                    continue;
                }
                let row = &p_slices[c][s_row..];
                for i in 0..len {
                    scratch.gather_u16[i] = row[seg_x_map[i] as usize];
                }
                accumulate_f16_masked(
                    &scratch.gather_u16[..len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                &mut dst[..len],
            );
        }
        TypedChannelPlanes::U16(planes) => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                if params[c].mask == 0 {
                    continue;
                }
                let row = &p_slices[c][s_row..];
                for i in 0..len {
                    scratch.gather_u16[i] = row[seg_x_map[i] as usize];
                }
                accumulate_u16_masked(
                    &scratch.gather_u16[..len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                &mut dst[..len],
            );
        }
        TypedChannelPlanes::U8(planes) => {
            if let Some(luts) = u8_luts {
                let p_slices = planes.as_slice();
                scratch.u16_r[..len].fill(0);
                scratch.u16_g[..len].fill(0);
                scratch.u16_b[..len].fill(0);
                for c in 0..nc {
                    if luts[c].mask == 0 {
                        continue;
                    }
                    let row = &p_slices[c][s_row..];
                    for i in 0..len {
                        scratch.gather_u8[i] = row[seg_x_map[i] as usize];
                    }
                    accumulate_u8_lut_masked(
                        &scratch.gather_u8[..len],
                        &luts[c],
                        &mut scratch.u16_r[..len],
                        &mut scratch.u16_g[..len],
                        &mut scratch.u16_b[..len],
                    );
                }
                pack_u16_rgb(
                    &scratch.u16_r[..len],
                    &scratch.u16_g[..len],
                    &scratch.u16_b[..len],
                    invert,
                    use_gamma,
                    gamma_lut,
                    &mut dst[..len],
                );
            }
        }
        TypedChannelPlanes::Generic { planes, pixel_type } => {
            let p_slices = planes.as_slice();
            scratch.acc_r[..len].fill(0.0);
            scratch.acc_g[..len].fill(0.0);
            scratch.acc_b[..len].fill(0.0);
            for c in 0..nc {
                if params[c].mask == 0 {
                    continue;
                }
                gather_generic_resampled(
                    p_slices[c],
                    *pixel_type,
                    s_row,
                    seg_x_map,
                    &mut scratch.gather_f32[..len],
                );
                accumulate_f32_masked(
                    &scratch.gather_f32[..len],
                    params[c],
                    &mut scratch.acc_r[..len],
                    &mut scratch.acc_g[..len],
                    &mut scratch.acc_b[..len],
                );
            }
            pack_f32_rgb(
                &scratch.acc_r[..len],
                &scratch.acc_g[..len],
                &scratch.acc_b[..len],
                invert,
                use_gamma,
                gamma_lut,
                &mut dst[..len],
            );
        }
    }
}

/// Zero-copy compositor operating directly on a sub-rectangle `(x, y, w, h)` of Rust off-heap
/// resident `OverviewData` planes, with optional fused nearest-neighbor resampling to `(dst_w, dst_h)`.
/// Out-of-bounds pixels (beyond `ov.width / ov.height`) are cleanly filled with `bg`.
#[allow(clippy::too_many_arguments)]
pub fn composite_overview_subregion(
    ov: &crate::cache::OverviewData,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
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
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let n_out = dw * dh;
    if n_out == 0 {
        return Ok(());
    }
    if out.len() < n_out {
        return Err("output buffer too small".into());
    }
    let out = &mut out[..n_out];
    let bg = if invert { 0xFFFFFFFF } else { 0xFF000000 };
    let nc = ch_indices.len();
    if nc == 0 || w == 0 || h == 0 || ov.width == 0 || ov.height == 0 || x >= ov.width || y >= ov.height {
        out.fill(bg);
        return Ok(());
    }

    let sw = ov.width as usize;
    let sh = ov.height as usize;
    let src_pix = sw * sh;
    let bps = ov.bytes_per_sample as usize;
    let plane_bytes = src_pix * bps;

    for &c in ch_indices {
        if c >= ov.size_c {
            return Err(format!("channel index {c} out of bounds ({})", ov.size_c));
        }
    }

    let mut raw_planes = SmallPlanes::<u8>::with_len(nc);
    {
        let p_slice = raw_planes.as_mut_slice();
        for (i, &c) in ch_indices.iter().enumerate() {
            p_slice[i] = &ov.planes[(c as usize) * plane_bytes..(c as usize + 1) * plane_bytes];
        }
    }

    // Fast path 1: Exact full-overview 1:1 -> zero row-striding overhead!
    if x == 0 && y == 0 && w == ov.width && h == ov.height && dst_w == ov.width && dst_h == ov.height {
        return composite_planar_bytes_1to1(
            raw_planes.as_slice(),
            ov.pixel_type_code,
            n_out,
            mins,
            maxs,
            colors,
            invert,
            gamma,
            out,
        );
    }

    let params = build_channel_params(mins, maxs, colors);
    let p_slice = params.as_slice();
    let u8_luts_store = build_u8_luts(ov.pixel_type_code, p_slice);
    let u8_luts = u8_luts_store.as_ref().map(|l| l.as_slice());
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };
    let typed = TypedChannelPlanes::from_slices(raw_planes.as_slice(), ov.pixel_type_code);

    // Fast path 2: 1:1 sub-rectangle (zero gather, direct contiguous SIMD per row!)
    if dst_w == w && dst_h == h {
        let copy_w = (ov.width - x).min(w) as usize;
        let copy_h = (ov.height - y).min(h) as usize;
        let sx0 = x as usize;
        let sy0 = y as usize;
        let rows_per_band = (PARALLEL_GRAIN_PIXELS / dw.max(1)).clamp(8, 64);
        let band_pixels = dw * rows_per_band;

        let process_band = |band_idx: usize, band_out: &mut [u32]| {
            let y0 = band_idx * rows_per_band;
            let mut scratch = RowScratch::new();
            for (dy, dst_row) in band_out.chunks_exact_mut(dw).enumerate() {
                let ry = y0 + dy;
                if ry >= copy_h {
                    dst_row.fill(bg);
                    continue;
                }
                let s_row_base = (sy0 + ry) * sw + sx0;
                let mut x_off = 0usize;
                while x_off < copy_w {
                    let len = (copy_w - x_off).min(COMPOSITE_TILE_PIXELS);
                    composite_segment_1to1(
                        &typed,
                        s_row_base + x_off,
                        p_slice,
                        u8_luts,
                        invert,
                        use_gamma,
                        &gamma_lut,
                        &mut scratch,
                        &mut dst_row[x_off..x_off + len],
                    );
                    x_off += len;
                }
                if copy_w < dw {
                    dst_row[copy_w..dw].fill(bg);
                }
            }
        };

        if n_out >= PARALLEL_GRAIN_PIXELS {
            out.par_chunks_mut(band_pixels)
                .enumerate()
                .for_each(|(idx, band)| process_band(idx, band));
        } else {
            for (idx, band) in out.chunks_mut(band_pixels).enumerate() {
                process_band(idx, band);
            }
        }
        return Ok(());
    }

    // Fast path 3: Fused resampled sub-rectangle with L1D stack gather + SIMD + row deduplication
    let sx_step = w as f64 / dw as f64;
    let sy_step = h as f64 / dh as f64;
    let mut x_map: Vec<u32> = Vec::with_capacity(dw);
    for dx in 0..dw {
        let sx = (x as usize) + ((dx as f64 * sx_step) as usize).min(w as usize - 1);
        if sx >= sw {
            break;
        }
        x_map.push(sx as u32);
    }
    let valid_dw = x_map.len();
    let x_is_contiguous = valid_dw > 0 && x_map.windows(2).all(|pair| pair[1] == pair[0] + 1);

    let y_row: Vec<usize> = (0..dh)
        .map(|dy| {
            let sy = (y as usize) + ((dy as f64 * sy_step) as usize).min(h as usize - 1);
            if sy >= sh { usize::MAX } else { sy * sw }
        })
        .collect();

    let rows_per_band = (32768 / dw.max(1)).clamp(8, 32);
    let band_pixels = dw * rows_per_band;

    let process_band = |band_idx: usize, band_out: &mut [u32]| {
        let y0 = band_idx * rows_per_band;
        let n_band_rows = band_out.len() / dw;
        let mut scratch = RowScratch::new();
        let mut prev_s_row: Option<usize> = None;

        for dy in 0..n_band_rows {
            let s_row = y_row[y0 + dy];
            if dy > 0 && prev_s_row == Some(s_row) {
                let (prev_part, cur_part) = band_out.split_at_mut(dy * dw);
                cur_part[..dw].copy_from_slice(&prev_part[(dy - 1) * dw..dy * dw]);
                continue;
            }
            prev_s_row = Some(s_row);
            let dst_row = &mut band_out[dy * dw..(dy + 1) * dw];
            if s_row == usize::MAX || valid_dw == 0 {
                dst_row.fill(bg);
                continue;
            }
            let mut x_off = 0usize;
            while x_off < valid_dw {
                let len = (valid_dw - x_off).min(COMPOSITE_TILE_PIXELS);
                composite_segment_resampled(
                    &typed,
                    s_row,
                    &x_map[x_off..x_off + len],
                    x_is_contiguous,
                    p_slice,
                    u8_luts,
                    invert,
                    use_gamma,
                    &gamma_lut,
                    &mut scratch,
                    &mut dst_row[x_off..x_off + len],
                );
                x_off += len;
            }
            if valid_dw < dw {
                dst_row[valid_dw..dw].fill(bg);
            }
        }
    };

    if n_out >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(band_pixels)
            .enumerate()
            .for_each(|(idx, band)| process_band(idx, band));
    } else {
        for (idx, band) in out.chunks_mut(band_pixels).enumerate() {
            process_band(idx, band);
        }
    }

    Ok(())
}

/// Zero-copy compositor operating directly on Rust off-heap resident `OverviewData` planes,
/// with optional fused nearest-neighbor resampling to `(dst_w, dst_h)`.
/// Eliminates the 100+ MB Java -> native plane copy on every slide switch and channel toggle!
pub fn composite_overview_planes(
    ov: &crate::cache::OverviewData,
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
    composite_overview_subregion(
        ov,
        0,
        0,
        ov.width,
        ov.height,
        ch_indices,
        mins,
        maxs,
        colors,
        invert,
        gamma,
        dst_w,
        dst_h,
        out,
    )
}

/// Borrowed view of one cached tile in a tile grid for zero-copy compositing in `qupath_tiff_composite_tile`.
pub(crate) struct TileGridEntry<'a> {
    pub tile_x0: u32,
    pub tile_y0: u32,
    pub tile_w: u32,
    pub tile_h: u32,
    /// Valid pixel extent inside this tile (clamped to image bounds).
    pub valid_w: u32,
    pub valid_h: u32,
    /// Actual pixel type stored in `channel_planes` (may be `PIXEL_FLOAT16` for packed `FLOAT32` tiles).
    pub pixel_type_code: u32,
    /// One planar byte slice per requested channel (matching `mins`/`maxs`/`colors` order).
    pub channel_planes: Vec<&'a [u8]>,
}

#[derive(Clone, Copy)]
struct SyncMutU32 {
    ptr: *mut u32,
    len: usize,
}

unsafe impl Send for SyncMutU32 {}
unsafe impl Sync for SyncMutU32 {}

impl SyncMutU32 {
    #[inline]
    fn new(slice: &mut [u32]) -> Self {
        Self {
            ptr: slice.as_mut_ptr(),
            len: slice.len(),
        }
    }

    #[inline]
    #[allow(clippy::mut_from_ref)]
    unsafe fn row_slice_mut(&self, offset: usize, len: usize) -> &mut [u32] {
        debug_assert!(offset + len <= self.len);
        unsafe { std::slice::from_raw_parts_mut(self.ptr.add(offset), len) }
    }
}

/// Composite a 1:1 sub-rectangle `(src_x0, src_y0, copy_w, copy_h)` from one cached tile
/// straight into `(dst_x0, dst_y0)` of `sync_out` (with stride `dst_w`).
#[allow(clippy::too_many_arguments)]
fn composite_single_tile_subrect(
    entry: &TileGridEntry<'_>,
    pixel_type: u32,
    params: &[ChannelParam],
    u8_luts: Option<&[U8ChannelLut]>,
    invert: bool,
    use_gamma: bool,
    gamma_lut: &[u8; 256],
    src_x0: usize,
    src_y0: usize,
    dst_x0: usize,
    dst_y0: usize,
    copy_w: usize,
    copy_h: usize,
    dst_stride: usize,
    sync_out: SyncMutU32,
) {
    let tile_w = entry.tile_w as usize;
    let typed = TypedChannelPlanes::from_slices(&entry.channel_planes, pixel_type);
    let mut scratch = RowScratch::new();

    for ry in 0..copy_h {
        let s_row_base = (src_y0 + ry) * tile_w + src_x0;
        let d_row_base = (dst_y0 + ry) * dst_stride + dst_x0;
        // Safety: caller guarantees distinct (tx, ty) tiles cover strictly disjoint rectangles in `sync_out`,
        // and distinct `ry` values cover strictly disjoint rows.
        let dst_row = unsafe { sync_out.row_slice_mut(d_row_base, copy_w) };

        let mut x_off = 0usize;
        while x_off < copy_w {
            let len = (copy_w - x_off).min(COMPOSITE_TILE_PIXELS);
            composite_segment_1to1(
                &typed,
                s_row_base + x_off,
                params,
                u8_luts,
                invert,
                use_gamma,
                gamma_lut,
                &mut scratch,
                &mut dst_row[x_off..x_off + len],
            );
            x_off += len;
        }
    }
}

/// Composite a 1:1 region `(req_x, req_y, req_w, req_h)` directly from a grid of off-heap cached tiles
/// into `out` (`req_w * req_h` ARGB pixels) with zero intermediate pixel stitch buffers.
pub(crate) fn composite_tile_grid_1to1(
    tiles: &[TileGridEntry<'_>],
    req_x: u32,
    req_y: u32,
    req_w: u32,
    req_h: u32,
    pixel_type: u32,
    mins: &[f32],
    maxs: &[f32],
    colors: &[u32],
    invert: bool,
    gamma: f32,
    out: &mut [u32],
) -> Result<(), String> {
    let dw = req_w as usize;
    let dh = req_h as usize;
    let n_out = dw * dh;
    if n_out == 0 {
        return Ok(());
    }
    if out.len() < n_out {
        return Err("output buffer too small".into());
    }
    let out = &mut out[..n_out];
    let nc = mins.len();
    if nc == 0 || tiles.is_empty() {
        out.fill(if invert { 0xFFFFFFFF } else { 0xFF000000 });
        return Ok(());
    }

    // Ultra-fast single exact full-tile path: zero row-striding overhead!
    if tiles.len() == 1 {
        let t = &tiles[0];
        if req_x == t.tile_x0
            && req_y == t.tile_y0
            && req_w == t.tile_w
            && req_h == t.tile_h
            && t.valid_w == t.tile_w
            && t.valid_h == t.tile_h
        {
            return composite_planar_bytes_1to1(
                &t.channel_planes,
                t.pixel_type_code,
                n_out,
                mins,
                maxs,
                colors,
                invert,
                gamma,
                out,
            );
        }
    }

    let params = build_channel_params(mins, maxs, colors);
    let p_slice = params.as_slice();
    let u8_luts_store = build_u8_luts(pixel_type, p_slice);
    let u8_luts = u8_luts_store.as_ref().map(|l| l.as_slice());
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };

    let sync_out = SyncMutU32::new(out);

    // If a single large sub-tile (e.g. edge tile >= 65536 px), parallelize across row bands!
    if tiles.len() == 1 {
        let t = &tiles[0];
        let copy_x0 = req_x.max(t.tile_x0);
        let copy_y0 = req_y.max(t.tile_y0);
        let copy_x1 = (req_x + req_w).min(t.tile_x0 + t.valid_w);
        let copy_y1 = (req_y + req_h).min(t.tile_y0 + t.valid_h);
        if copy_x1 > copy_x0 && copy_y1 > copy_y0 {
            let src_x0 = (copy_x0 - t.tile_x0) as usize;
            let src_y0 = (copy_y0 - t.tile_y0) as usize;
            let dst_x0 = (copy_x0 - req_x) as usize;
            let dst_y0 = (copy_y0 - req_y) as usize;
            let cw = (copy_x1 - copy_x0) as usize;
            let ch = (copy_y1 - copy_y0) as usize;
            if cw * ch >= PARALLEL_GRAIN_PIXELS && ch >= 32 {
                let rows_per_band = (PARALLEL_GRAIN_PIXELS / cw.max(1)).clamp(16, ch);
                let n_bands = ch.div_ceil(rows_per_band);
                (0..n_bands).into_par_iter().for_each(|b| {
                    let y_off = b * rows_per_band;
                    let bh = (ch - y_off).min(rows_per_band);
                    composite_single_tile_subrect(
                        t,
                        t.pixel_type_code,
                        p_slice,
                        u8_luts,
                        invert,
                        use_gamma,
                        &gamma_lut,
                        src_x0,
                        src_y0 + y_off,
                        dst_x0,
                        dst_y0 + y_off,
                        cw,
                        bh,
                        dw,
                        sync_out,
                    );
                });
            } else {
                composite_single_tile_subrect(
                    t,
                    t.pixel_type_code,
                    p_slice,
                    u8_luts,
                    invert,
                    use_gamma,
                    &gamma_lut,
                    src_x0,
                    src_y0,
                    dst_x0,
                    dst_y0,
                    cw,
                    ch,
                    dw,
                    sync_out,
                );
            }
        }
        return Ok(());
    }

    // Multiple tiles: distinct tiles map to strictly disjoint rectangles in `out`.
    tiles.par_iter().for_each(|t| {
        let copy_x0 = req_x.max(t.tile_x0);
        let copy_y0 = req_y.max(t.tile_y0);
        let copy_x1 = (req_x + req_w).min(t.tile_x0 + t.valid_w);
        let copy_y1 = (req_y + req_h).min(t.tile_y0 + t.valid_h);
        if copy_x1 <= copy_x0 || copy_y1 <= copy_y0 {
            return;
        }
        let src_x0 = (copy_x0 - t.tile_x0) as usize;
        let src_y0 = (copy_y0 - t.tile_y0) as usize;
        let dst_x0 = (copy_x0 - req_x) as usize;
        let dst_y0 = (copy_y0 - req_y) as usize;
        let cw = (copy_x1 - copy_x0) as usize;
        let ch = (copy_y1 - copy_y0) as usize;
        composite_single_tile_subrect(
            t,
            t.pixel_type_code,
            p_slice,
            u8_luts,
            invert,
            use_gamma,
            &gamma_lut,
            src_x0,
            src_y0,
            dst_x0,
            dst_y0,
            cw,
            ch,
            dw,
            sync_out,
        );
    });

    Ok(())
}

/// Composite an arbitrary resampled region `(req_x, req_y, req_w, req_h)` -> `(dst_w, dst_h)`
/// directly from a grid of off-heap cached tiles (indexed row-major by `(ty - ty0) * grid_w + (tx - tx0)`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn composite_tile_grid_resampled(
    tiles: &[TileGridEntry<'_>],
    tx0: u32,
    ty0: u32,
    grid_w: usize,
    grid_h: usize,
    tw: u32,
    th: u32,
    lvl_w: u32,
    lvl_h: u32,
    req_x: u32,
    req_y: u32,
    req_w: u32,
    req_h: u32,
    pixel_type: u32,
    mins: &[f32],
    maxs: &[f32],
    colors: &[u32],
    invert: bool,
    gamma: f32,
    dst_w: u32,
    dst_h: u32,
    out: &mut [u32],
) -> Result<(), String> {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let n_out = dw * dh;
    if n_out == 0 {
        return Ok(());
    }
    if out.len() < n_out {
        return Err("output buffer too small".into());
    }
    let out = &mut out[..n_out];
    let nc = mins.len();
    let bg = if invert { 0xFFFFFFFF } else { 0xFF000000 };
    if nc == 0 || tiles.is_empty() || grid_w == 0 || grid_h == 0 {
        out.fill(bg);
        return Ok(());
    }

    let params = build_channel_params(mins, maxs, colors);
    let p_slice = params.as_slice();
    let u8_luts_store = build_u8_luts(pixel_type, p_slice);
    let u8_luts = u8_luts_store.as_ref().map(|l| l.as_slice());
    let use_gamma = should_apply_gamma(gamma);
    let gamma_lut = if use_gamma {
        build_gamma_lut(gamma)
    } else {
        [0u8; 256]
    };

    // Pre-cast all tile channel planes ONCE outside the row loop (respecting per-tile F16/F32)!
    let typed_tiles: Vec<(usize, TypedChannelPlanes<'_>)> = tiles
        .iter()
        .map(|t| {
            (
                t.tile_w as usize,
                TypedChannelPlanes::from_slices(&t.channel_planes, t.pixel_type_code),
            )
        })
        .collect();

    let sx_step = req_w as f64 / dw as f64;
    let sy_step = req_h as f64 / dh as f64;

    // Precompute (grid_col, local_x) per output column; usize::MAX means out of image bounds
    let x_lookup: Vec<(usize, u32)> = (0..dw)
        .map(|dx| {
            let sx = req_x + ((dx as f64 * sx_step) as u32).min(req_w - 1);
            if sx >= lvl_w {
                (usize::MAX, 0)
            } else {
                let tx = sx / tw;
                let gx = (tx - tx0) as usize;
                let lx = sx - tx * tw;
                if gx < grid_w { (gx, lx) } else { (usize::MAX, 0) }
            }
        })
        .collect();

    let y_lookup: Vec<(usize, usize)> = (0..dh)
        .map(|dy| {
            let sy = req_y + ((dy as f64 * sy_step) as u32).min(req_h - 1);
            if sy >= lvl_h {
                (usize::MAX, 0)
            } else {
                let ty = sy / th;
                let gy = (ty - ty0) as usize;
                let ly = (sy - ty * th) as usize;
                if gy < grid_h { (gy, ly) } else { (usize::MAX, 0) }
            }
        })
        .collect();

    let local_x_map: Vec<u32> = x_lookup.iter().map(|&(_, lx)| lx).collect();

    // Group contiguous runs of output columns sharing the same tile column `gx`,
    // tracking whether `local_x_map` is strictly contiguous 1:1 for zero-gather SIMD!
    struct XRun {
        gx: usize,
        x_start: usize,
        x_end: usize,
        is_contiguous: bool,
    }
    let mut x_runs: Vec<XRun> = Vec::with_capacity(grid_w + 2);
    {
        let mut i = 0;
        while i < dw {
            let gx = x_lookup[i].0;
            let start = i;
            while i < dw && x_lookup[i].0 == gx {
                i += 1;
            }
            let is_contiguous = gx != usize::MAX
                && i > start
                && local_x_map[start..i].windows(2).all(|pair| pair[1] == pair[0] + 1);
            x_runs.push(XRun {
                gx,
                x_start: start,
                x_end: i,
                is_contiguous,
            });
        }
    }

    let rows_per_band = (32768 / dw.max(1)).clamp(8, 32);
    let band_pixels = dw * rows_per_band;

    let process_band = |band_idx: usize, band_out: &mut [u32]| {
        let y0 = band_idx * rows_per_band;
        let n_band_rows = band_out.len() / dw;
        let mut scratch = RowScratch::new();
        let mut prev_y_key: Option<(usize, usize)> = None;

        for dy in 0..n_band_rows {
            let y_key = y_lookup[y0 + dy];
            if dy > 0 && prev_y_key == Some(y_key) {
                let (prev_part, cur_part) = band_out.split_at_mut(dy * dw);
                cur_part[..dw].copy_from_slice(&prev_part[(dy - 1) * dw..dy * dw]);
                continue;
            }
            prev_y_key = Some(y_key);
            let dst_row = &mut band_out[dy * dw..(dy + 1) * dw];
            let (gy, ly) = y_key;
            if gy == usize::MAX {
                dst_row.fill(bg);
                continue;
            }
            for run in &x_runs {
                if run.gx == usize::MAX {
                    dst_row[run.x_start..run.x_end].fill(bg);
                    continue;
                }
                let (tile_w, ref typed) = typed_tiles[gy * grid_w + run.gx];
                let s_row = ly * tile_w;
                let mut pos = run.x_start;
                while pos < run.x_end {
                    let len = (run.x_end - pos).min(COMPOSITE_TILE_PIXELS);
                    composite_segment_resampled(
                        typed,
                        s_row,
                        &local_x_map[pos..pos + len],
                        run.is_contiguous,
                        p_slice,
                        u8_luts,
                        invert,
                        use_gamma,
                        &gamma_lut,
                        &mut scratch,
                        &mut dst_row[pos..pos + len],
                    );
                    pos += len;
                }
            }
        }
    };

    if n_out >= PARALLEL_GRAIN_PIXELS {
        out.par_chunks_mut(band_pixels)
            .enumerate()
            .for_each(|(idx, band)| process_band(idx, band));
    } else {
        for (idx, band) in out.chunks_mut(band_pixels).enumerate() {
            process_band(idx, band);
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::OverviewData;

    fn reference_composite_f32(
        planes: &[Vec<f32>],
        mins: &[f32],
        maxs: &[f32],
        colors: &[u32],
        invert: bool,
        gamma: f32,
    ) -> Vec<u32> {
        let n = planes[0].len();
        let use_gamma = should_apply_gamma(gamma);
        let lut = build_gamma_lut(gamma);
        let mut out = vec![0u32; n];
        for i in 0..n {
            let (mut ar, mut ag, mut ab) = (0.0f32, 0.0f32, 0.0f32);
            for c in 0..planes.len() {
                let span = maxs[c] - mins[c];
                let sc = if span > 0.0 { 1.0 / span } else { 0.0 };
                let norm = ((planes[c][i] - mins[c]) * sc).clamp(0.0, 1.0);
                ar += norm * (((colors[c] >> 16) & 0xFF) as f32);
                ag += norm * (((colors[c] >> 8) & 0xFF) as f32);
                ab += norm * ((colors[c] & 0xFF) as f32);
            }
            let mut r = (ar + 0.5).min(255.0) as usize;
            let mut g = (ag + 0.5).min(255.0) as usize;
            let mut b = (ab + 0.5).min(255.0) as usize;
            if invert {
                r = 255 - r;
                g = 255 - g;
                b = 255 - b;
            }
            if use_gamma {
                r = lut[r] as usize;
                g = lut[g] as usize;
                b = lut[b] as usize;
            }
            out[i] = 0xFF000000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        }
        out
    }

    fn assert_rgb_within_1_lsb(actual: &[u32], expected: &[u32]) {
        assert_eq!(actual.len(), expected.len());
        for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(a >> 24, 0xFF, "alpha mismatch at px {i}");
            let dr = ((a >> 16) & 0xFF).abs_diff((e >> 16) & 0xFF);
            let dg = ((a >> 8) & 0xFF).abs_diff((e >> 8) & 0xFF);
            let db = (a & 0xFF).abs_diff(e & 0xFF);
            assert!(
                dr <= 1 && dg <= 1 && db <= 1,
                "pixel {i} mismatch: got 0x{a:08X} expected 0x{e:08X} (diff=({dr},{dg},{db}))"
            );
        }
    }

    #[test]
    fn composite_overview_1to1_and_resampled() {
        // 2-channel 64x48 u8 overview: ch0 = 255 everywhere, ch1 = 0
        let sw = 64u32;
        let sh = 48u32;
        let plane_bytes = (sw * sh) as usize;
        let mut planes = vec![0u8; plane_bytes * 2];
        planes[..plane_bytes].fill(255);
        let ov = OverviewData {
            level: 0,
            width: sw,
            height: sh,
            size_c: 2,
            pixel_type_code: crate::tiff::PIXEL_UINT8,
            bytes_per_sample: 1,
            is_rgb: false,
            planes,
            stats: Vec::new(),
            stats_json: "[]".into(),
        };

        // 1:1 path
        let mut out_1to1 = vec![0u32; plane_bytes];
        composite_overview_planes(
            &ov,
            &[0, 1],
            &[0.0, 0.0],
            &[255.0, 255.0],
            &[0x00FF0000, 0x0000FF00],
            false,
            1.0,
            sw,
            sh,
            &mut out_1to1,
        )
        .unwrap();
        assert!(out_1to1.iter().all(|&px| px == 0xFFFF0000));

        // Resampled path with non-band-multiple height (37 rows => 16 + 16 + 5)
        let dw = 53u32;
        let dh = 37u32;
        let mut out_res = vec![0u32; (dw * dh) as usize];
        composite_overview_planes(
            &ov,
            &[0, 1],
            &[0.0, 0.0],
            &[255.0, 255.0],
            &[0x000000FF, 0x0000FF00],
            false,
            1.0,
            dw,
            dh,
            &mut out_res,
        )
        .unwrap();
        assert!(out_res.iter().all(|&px| px == 0xFF0000FF));
    }

    #[test]
    fn optimized_f32_u16_u8_parity_all_masks_and_parallel_grain() {
        // 70,000 pixels > PARALLEL_GRAIN_PIXELS (65536) with non-1024 remainder
        let n = 70_000usize;
        // Exercise all 8 3-bit RGB masks + arbitrary RGB color
        let colors: [u32; 9] = [
            0x00000000, // 0b000
            0x00FF0000, // 0b001 pure R
            0x0000FF00, // 0b010 pure G
            0x00FFFF00, // 0b011 yellow
            0x000000FF, // 0b100 pure B
            0x00FF00FF, // 0b101 magenta
            0x0000FFFF, // 0b110 cyan
            0x00FFFFFF, // 0b111 white (rw==gw==bw)
            0x00C05030, // 0b111 mixed
        ];
        let mins: [f32; 9] = [10.0, 5.0, 0.0, 20.0, 15.0, 2.0, 8.0, 12.0, 4.0];
        let maxs: [f32; 9] = [200.0, 240.0, 255.0, 220.0, 210.0, 180.0, 230.0, 250.0, 190.0];

        let mut f32_planes: Vec<Vec<f32>> = Vec::with_capacity(colors.len());
        let mut u16_planes: Vec<Vec<u16>> = Vec::with_capacity(colors.len());
        let mut u8_planes: Vec<Vec<u8>> = Vec::with_capacity(colors.len());
        for c in 0..colors.len() {
            let mut pf = Vec::with_capacity(n);
            let mut pu16 = Vec::with_capacity(n);
            let mut pu8 = Vec::with_capacity(n);
            let mut x: u32 = (c as u32 + 1).wrapping_mul(0x9E3779B9);
            for _ in 0..n {
                x = x.wrapping_mul(1664525).wrapping_add(1013904223);
                let v8 = ((x >> 24) & 0xFF) as u8;
                pu8.push(v8);
                pu16.push(v8 as u16);
                pf.push(v8 as f32);
            }
            f32_planes.push(pf);
            u16_planes.push(pu16);
            u8_planes.push(pu8);
        }

        let f32_ptrs: Vec<*const f32> = f32_planes.iter().map(|v| v.as_ptr()).collect();
        let u16_ptrs: Vec<*const u16> = u16_planes.iter().map(|v| v.as_ptr()).collect();
        let u8_ptrs: Vec<*const u8> = u8_planes.iter().map(|v| v.as_ptr()).collect();

        for &(inv, gamma) in &[(false, 1.0f32), (true, 1.0), (false, 0.6), (true, 2.2)] {
            let expected = reference_composite_f32(&f32_planes, &mins, &maxs, &colors, inv, gamma);

            let mut out_f32 = vec![0u32; n];
            let rc = unsafe {
                qupath_composite_f32(
                    f32_ptrs.as_ptr(),
                    colors.len() as u32,
                    n,
                    mins.as_ptr(),
                    maxs.as_ptr(),
                    colors.as_ptr(),
                    if inv { 1 } else { 0 },
                    gamma,
                    out_f32.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            assert_rgb_within_1_lsb(&out_f32, &expected);

            let mut out_u16 = vec![0u32; n];
            let rc = unsafe {
                qupath_composite_u16(
                    u16_ptrs.as_ptr(),
                    colors.len() as u32,
                    n,
                    mins.as_ptr(),
                    maxs.as_ptr(),
                    colors.as_ptr(),
                    if inv { 1 } else { 0 },
                    gamma,
                    out_u16.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            assert_rgb_within_1_lsb(&out_u16, &expected);

            let mut out_u8 = vec![0u32; n];
            let rc = unsafe {
                qupath_composite_u8(
                    u8_ptrs.as_ptr(),
                    colors.len() as u32,
                    n,
                    mins.as_ptr(),
                    maxs.as_ptr(),
                    colors.as_ptr(),
                    if inv { 1 } else { 0 },
                    gamma,
                    out_u8.as_mut_ptr(),
                )
            };
            assert_eq!(rc, 0);
            // U8 truncates per-channel LUT entries to u16 integers so sum of 9 channels can differ by a few LSBs from f32 sum;
            // verify U8 against exact integer-LUT reference!
            let use_gamma = should_apply_gamma(gamma);
            let glut = build_gamma_lut(gamma);
            for i in 0..n {
                let (mut ar, mut ag, mut ab) = (0u16, 0u16, 0u16);
                for c in 0..colors.len() {
                    let span = maxs[c] - mins[c];
                    let sc = if span > 0.0 { 1.0 / span } else { 0.0 };
                    let norm = (((u8_planes[c][i] as f32) - mins[c]) * sc).clamp(0.0, 1.0);
                    ar += (norm * (((colors[c] >> 16) & 0xFF) as f32)) as u16;
                    ag += (norm * (((colors[c] >> 8) & 0xFF) as f32)) as u16;
                    ab += (norm * ((colors[c] & 0xFF) as f32)) as u16;
                }
                let mut r = ar.min(255) as usize;
                let mut g = ag.min(255) as usize;
                let mut b = ab.min(255) as usize;
                if inv {
                    r = 255 - r;
                    g = 255 - g;
                    b = 255 - b;
                }
                if use_gamma {
                    r = glut[r] as usize;
                    g = glut[g] as usize;
                    b = glut[b] as usize;
                }
                let exp_u8 = 0xFF000000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                let got = out_u8[i];
                assert!(
                    ((got >> 16) & 0xFF).abs_diff((exp_u8 >> 16) & 0xFF) <= 1
                        && ((got >> 8) & 0xFF).abs_diff((exp_u8 >> 8) & 0xFF) <= 1
                        && (got & 0xFF).abs_diff(exp_u8 & 0xFF) <= 1,
                    "u8 mismatch at {i}: got 0x{got:08X} expected 0x{exp_u8:08X}"
                );
            }
        }
    }

    #[test]
    fn gamma_lut_matches_qupath_viewer_curve() {
        for &gamma in &[0.4f32, 0.75, 1.0, 1.8, 2.4] {
            let lut = build_gamma_lut(gamma);
            for i in 0..256 {
                let expected = (((i as f64 / 255.0).powf(gamma as f64)) * 255.0).clamp(0.0, 255.0) as u8;
                assert_eq!(lut[i], expected, "gamma={gamma} idx={i}");
            }
        }
    }

    #[test]
    fn over_64_channels_heap_fallback_matches_reference() {
        let nc = 70usize;
        let n = 512usize;
        let mut planes = Vec::with_capacity(nc);
        let mut mins = Vec::with_capacity(nc);
        let mut maxs = Vec::with_capacity(nc);
        let mut colors = Vec::with_capacity(nc);
        for c in 0..nc {
            planes.push((0..n).map(|i| ((i + c) % 100) as f32).collect::<Vec<f32>>());
            mins.push(0.0);
            maxs.push(1000.0);
            colors.push(match c % 3 {
                0 => 0x00100000,
                1 => 0x00001000,
                _ => 0x00000010,
            });
        }
        let expected = reference_composite_f32(&planes, &mins, &maxs, &colors, false, 1.0);
        let ptrs: Vec<*const f32> = planes.iter().map(|v| v.as_ptr()).collect();
        let mut actual = vec![0u32; n];
        let rc = unsafe {
            qupath_composite_f32(
                ptrs.as_ptr(),
                nc as u32,
                n,
                mins.as_ptr(),
                maxs.as_ptr(),
                colors.as_ptr(),
                0,
                1.0,
                actual.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert_rgb_within_1_lsb(&actual, &expected);
    }

    #[test]
    fn tile_grid_1to1_and_resampled_match_overview_compositor() {
        // Full 60x50 F32 2-channel image split into 2x2 tiles of 32x32 (edge tiles valid_w=28, valid_h=18)
        let img_w = 60u32;
        let img_h = 50u32;
        let tw = 32u32;
        let th = 32u32;
        let nc = 2usize;
        let mut full = vec![0u8; (img_w * img_h) as usize * 4 * nc];
        for c in 0..nc {
            let base = c * (img_w * img_h) as usize * 4;
            for y in 0..img_h {
                for x in 0..img_w {
                    let v = ((x * 3 + y * 5 + (c as u32) * 17) % 256) as f32;
                    let off = base + ((y * img_w + x) as usize) * 4;
                    full[off..off + 4].copy_from_slice(&v.to_ne_bytes());
                }
            }
        }
        let ov = OverviewData {
            level: 0,
            width: img_w,
            height: img_h,
            size_c: nc as u32,
            pixel_type_code: crate::tiff::PIXEL_FLOAT32,
            bytes_per_sample: 4,
            is_rgb: false,
            planes: full.clone(),
            stats: Vec::new(),
            stats_json: "[]".into(),
        };

        // Build 2x2 tile buffers
        let mut tile_bufs: Vec<Vec<Vec<u8>>> = Vec::new();
        for ty in 0..2u32 {
            for tx in 0..2u32 {
                let mut chs = Vec::with_capacity(nc);
                for c in 0..nc {
                    let mut tb = vec![0u8; (tw * th) as usize * 4];
                    let vw = (img_w - tx * tw).min(tw);
                    let vh = (img_h - ty * th).min(th);
                    let base = c * (img_w * img_h) as usize * 4;
                    for ry in 0..vh {
                        let s_off = base + (((ty * th + ry) * img_w + tx * tw) as usize) * 4;
                        let d_off = (ry * tw) as usize * 4;
                        tb[d_off..d_off + (vw as usize) * 4]
                            .copy_from_slice(&full[s_off..s_off + (vw as usize) * 4]);
                    }
                    chs.push(tb);
                }
                tile_bufs.push(chs);
            }
        }
        let mut grid = Vec::new();
        for ty in 0..2u32 {
            for tx in 0..2u32 {
                let idx = (ty * 2 + tx) as usize;
                grid.push(TileGridEntry {
                    tile_x0: tx * tw,
                    tile_y0: ty * th,
                    tile_w: tw,
                    tile_h: th,
                    valid_w: (img_w - tx * tw).min(tw),
                    valid_h: (img_h - ty * th).min(th),
                    pixel_type_code: crate::tiff::PIXEL_FLOAT32,
                    channel_planes: tile_bufs[idx].iter().map(|v| v.as_slice()).collect(),
                });
            }
        }

        let mins = [0.0f32, 0.0];
        let maxs = [255.0f32, 255.0];
        let colors = [0x00FF0000u32, 0x0000FF00];

        // 1:1 across all 4 tiles
        let mut ov_1to1 = vec![0u32; (img_w * img_h) as usize];
        composite_overview_planes(&ov, &[0, 1], &mins, &maxs, &colors, false, 1.0, img_w, img_h, &mut ov_1to1)
            .unwrap();
        let mut grid_1to1 = vec![0u32; (img_w * img_h) as usize];
        composite_tile_grid_1to1(
            &grid, 0, 0, img_w, img_h, crate::tiff::PIXEL_FLOAT32, &mins, &maxs, &colors, false, 1.0,
            &mut grid_1to1,
        )
        .unwrap();
        assert_eq!(grid_1to1, ov_1to1);

        // Resampled 45x33 across all 4 tiles
        let dw = 45u32;
        let dh = 33u32;
        let mut ov_res = vec![0u32; (dw * dh) as usize];
        composite_overview_planes(&ov, &[0, 1], &mins, &maxs, &colors, false, 1.2, dw, dh, &mut ov_res)
            .unwrap();
        let mut grid_res = vec![0u32; (dw * dh) as usize];
        composite_tile_grid_resampled(
            &grid, 0, 0, 2, 2, tw, th, img_w, img_h, 0, 0, img_w, img_h, crate::tiff::PIXEL_FLOAT32,
            &mins, &maxs, &colors, false, 1.2, dw, dh, &mut grid_res,
        )
        .unwrap();
        assert_eq!(grid_res, ov_res);
    }

    #[test]
    fn bench_compositor_10ch_f32_512_and_1600x900() {
        use std::time::Instant;

        let nc = 10usize;
        let mins = [5.0f32; 10];
        let maxs = [250.0f32; 10];
        let colors: [u32; 10] = [
            0x000000FF, 0x0000FF00, 0x00FF0000, 0x00FFFF00, 0x00FF00FF,
            0x0000FFFF, 0x00FFFFFF, 0x00FF8000, 0x0080FF00, 0x008000FF,
        ];
        let ch_indices: [u32; 10] = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];

        // 1. 512x512 10-ch F32 composite_planar_bytes_1to1
        let tile_n = 512usize * 512usize;
        let tile_planes_owned: Vec<Vec<u8>> = (0..nc)
            .map(|c| {
                let mut v = vec![0u8; tile_n * 4];
                let fp: &mut [f32] = bytemuck::cast_slice_mut(&mut v);
                for (i, dst) in fp.iter_mut().enumerate() {
                    *dst = ((i.wrapping_mul(17) + c * 29) & 0xFF) as f32;
                }
                v
            })
            .collect();
        let tile_slices: Vec<&[u8]> = tile_planes_owned.iter().map(|v| v.as_slice()).collect();
        let mut out_512 = vec![0u32; tile_n];

        // Warmup
        for _ in 0..5 {
            composite_planar_bytes_1to1(
                &tile_slices,
                crate::tiff::PIXEL_FLOAT32,
                tile_n,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                &mut out_512,
            )
            .unwrap();
        }
        let iters_512 = 40;
        let t0 = Instant::now();
        for _ in 0..iters_512 {
            composite_planar_bytes_1to1(
                &tile_slices,
                crate::tiff::PIXEL_FLOAT32,
                tile_n,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                &mut out_512,
            )
            .unwrap();
        }
        let ms_512 = t0.elapsed().as_secs_f64() * 1000.0 / (iters_512 as f64);

        // 2. 1600x900 10-ch F32 composite_tile_grid_resampled (4x3 grid of 512x512 tiles, 2000x1125 -> 1600x900)
        let grid_w = 4usize;
        let grid_h = 3usize;
        let mut grid = Vec::with_capacity(grid_w * grid_h);
        for ty in 0..grid_h as u32 {
            for tx in 0..grid_w as u32 {
                grid.push(TileGridEntry {
                    tile_x0: tx * 512,
                    tile_y0: ty * 512,
                    tile_w: 512,
                    tile_h: 512,
                    valid_w: 512,
                    valid_h: 512,
                    pixel_type_code: crate::tiff::PIXEL_FLOAT32,
                    channel_planes: tile_slices.clone(),
                });
            }
        }
        let mut out_1600 = vec![0u32; 1600 * 900];
        for _ in 0..3 {
            composite_tile_grid_resampled(
                &grid,
                0,
                0,
                grid_w,
                grid_h,
                512,
                512,
                2048,
                1536,
                0,
                0,
                2000,
                1125,
                crate::tiff::PIXEL_FLOAT32,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                1600,
                900,
                &mut out_1600,
            )
            .unwrap();
        }
        let iters_1600 = 20;
        let t1 = Instant::now();
        for _ in 0..iters_1600 {
            composite_tile_grid_resampled(
                &grid,
                0,
                0,
                grid_w,
                grid_h,
                512,
                512,
                2048,
                1536,
                0,
                0,
                2000,
                1125,
                crate::tiff::PIXEL_FLOAT32,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                1600,
                900,
                &mut out_1600,
            )
            .unwrap();
        }
        let ms_grid_1600 = t1.elapsed().as_secs_f64() * 1000.0 / (iters_1600 as f64);

        // 3. 1600x900 10-ch F32 composite_overview_subregion (1800x1200 overview, sub-rect 1700x960 -> 1600x900)
        let (ov_w, ov_h) = (1800u32, 1200u32);
        let ov_plane_bytes = (ov_w * ov_h) as usize * 4;
        let mut ov_planes = vec![0u8; ov_plane_bytes * nc];
        for c in 0..nc {
            let dst: &mut [f32] =
                bytemuck::cast_slice_mut(&mut ov_planes[c * ov_plane_bytes..(c + 1) * ov_plane_bytes]);
            for (i, v) in dst.iter_mut().enumerate() {
                *v = ((i.wrapping_mul(13) + c * 31) & 0xFF) as f32;
            }
        }
        let ov = OverviewData {
            level: 2,
            width: ov_w,
            height: ov_h,
            size_c: nc as u32,
            pixel_type_code: crate::tiff::PIXEL_FLOAT32,
            bytes_per_sample: 4,
            is_rgb: false,
            planes: ov_planes,
            stats: Vec::new(),
            stats_json: "[]".into(),
        };
        for _ in 0..3 {
            composite_overview_subregion(
                &ov,
                50,
                100,
                1700,
                960,
                &ch_indices,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                1600,
                900,
                &mut out_1600,
            )
            .unwrap();
        }
        let t2 = Instant::now();
        for _ in 0..iters_1600 {
            composite_overview_subregion(
                &ov,
                50,
                100,
                1700,
                960,
                &ch_indices,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                1600,
                900,
                &mut out_1600,
            )
            .unwrap();
        }
        let ms_ov_res_1600 = t2.elapsed().as_secs_f64() * 1000.0 / (iters_1600 as f64);

        // 4. 1600x900 10-ch F32 composite_overview_subregion (1:1 sub-rect)
        let t3 = Instant::now();
        for _ in 0..iters_1600 {
            composite_overview_subregion(
                &ov,
                50,
                100,
                1600,
                900,
                &ch_indices,
                &mins,
                &maxs,
                &colors,
                false,
                1.0,
                1600,
                900,
                &mut out_1600,
            )
            .unwrap();
        }
        let ms_ov_1to1_1600 = t3.elapsed().as_secs_f64() * 1000.0 / (iters_1600 as f64);

        eprintln!(
            "[BENCH 10-ch F32] 512x512 1:1 = {ms_512:.3} ms | 1600x900 tile_grid_resampled = {ms_grid_1600:.3} ms | 1600x900 overview_subregion_resampled = {ms_ov_res_1600:.3} ms | 1600x900 overview_subregion_1to1 = {ms_ov_1to1_1600:.3} ms"
        );
        assert_ne!(out_512[0], 0);
        assert_ne!(out_1600[0], 0);
    }

    #[test]
    fn f16_roundtrip_and_compositor_parity() {
        // 1. Exact IEEE-754 SIMD vs scalar round-trip across normals, zero, negatives, subnormals
        let samples: Vec<f32> = vec![
            0.0, -0.0, 1.0, -1.0, 0.5, 0.25, 12.345, 250.75, 1024.0, 60000.0, -42.5,
            0.0001, 0.001, 0.01, 3.14159, 99.9, 17.125, 0.00003, 512.25, 4095.5,
            0.0, 2.0, 7.5, 128.0, 32768.0,
        ];
        let mut h_simd = vec![0u16; samples.len()];
        crate::tiff::pack_f32_to_f16_slice(&samples, &mut h_simd);
        for (i, &v) in samples.iter().enumerate() {
            let h_scalar = crate::tiff::f32_to_f16_bits(v);
            assert_eq!(h_simd[i], h_scalar, "pack mismatch at {i} for {v}");
        }
        let mut out_simd = vec![0.0f32; samples.len()];
        crate::tiff::unpack_f16_to_f32_slice(&h_simd, &mut out_simd);
        for (i, &h) in h_simd.iter().enumerate() {
            let f_scalar = crate::tiff::f16_bits_to_f32(h);
            assert_eq!(out_simd[i].to_bits(), f_scalar.to_bits(), "unpack mismatch at {i}");
            let orig = samples[i];
            let err = (out_simd[i] - orig).abs();
            let tol = orig.abs() * 0.001 + 1e-6;
            assert!(err <= tol, "roundtrip error too large for {orig}: got {}", out_simd[i]);
        }

        // 2. 10-channel F16 vs F32 compositor parity (1:1 and resampled, with gamma & invert)
        let tw = 64u32;
        let th = 48u32;
        let n = (tw * th) as usize;
        let nc = 10usize;
        let mins = [2.0f32; 10];
        let maxs = [250.0f32; 10];
        let colors: [u32; 10] = [
            0x000000FF, 0x0000FF00, 0x00FF0000, 0x00FFFF00, 0x00FF00FF,
            0x0000FFFF, 0x00FFFFFF, 0x00FF8000, 0x0080FF00, 0x008000FF,
        ];
        let mut f32_planes: Vec<Vec<u8>> = Vec::with_capacity(nc);
        let mut f16_planes: Vec<Vec<u8>> = Vec::with_capacity(nc);
        for c in 0..nc {
            let mut b32 = vec![0u8; n * 4];
            let fp = bytemuck::cast_slice_mut::<u8, f32>(&mut b32);
            for (i, dst) in fp.iter_mut().enumerate() {
                *dst = ((i.wrapping_mul(37) + c * 53) % 300) as f32 * 0.85;
            }
            let mut b16 = vec![0u8; n * 2];
            crate::tiff::pack_f32_to_f16_slice(
                bytemuck::cast_slice::<u8, f32>(&b32),
                bytemuck::cast_slice_mut::<u8, u16>(&mut b16),
            );
            f32_planes.push(b32);
            f16_planes.push(b16);
        }
        let s32: Vec<&[u8]> = f32_planes.iter().map(|v| v.as_slice()).collect();
        let s16: Vec<&[u8]> = f16_planes.iter().map(|v| v.as_slice()).collect();

        for &(invert, gamma) in &[(false, 1.0f32), (true, 1.25f32)] {
            let mut out32 = vec![0u32; n];
            let mut out16 = vec![0u32; n];
            composite_planar_bytes_1to1(&s32, crate::tiff::PIXEL_FLOAT32, n, &mins, &maxs, &colors, invert, gamma, &mut out32).unwrap();
            composite_planar_bytes_1to1(&s16, crate::tiff::PIXEL_FLOAT16, n, &mins, &maxs, &colors, invert, gamma, &mut out16).unwrap();
            for i in 0..n {
                for shift in [0u32, 8, 16, 24] {
                    let a = ((out32[i] >> shift) & 0xFF) as i32;
                    let b = ((out16[i] >> shift) & 0xFF) as i32;
                    assert!((a - b).abs() <= 1, "1:1 pixel {i} ch-shift {shift}: f32={a} f16={b}");
                }
            }
        }

        // 3. Mixed tile grid (tile 0 = F16, tile 1 = F32) resampled parity against all-F32 grid
        let mixed_grid = vec![
            TileGridEntry {
                tile_x0: 0,
                tile_y0: 0,
                tile_w: tw,
                tile_h: th,
                valid_w: tw,
                valid_h: th,
                pixel_type_code: crate::tiff::PIXEL_FLOAT16,
                channel_planes: s16.clone(),
            },
            TileGridEntry {
                tile_x0: tw,
                tile_y0: 0,
                tile_w: tw,
                tile_h: th,
                valid_w: tw,
                valid_h: th,
                pixel_type_code: crate::tiff::PIXEL_FLOAT32,
                channel_planes: s32.clone(),
            },
        ];
        let ref_grid = vec![
            TileGridEntry {
                tile_x0: 0,
                tile_y0: 0,
                tile_w: tw,
                tile_h: th,
                valid_w: tw,
                valid_h: th,
                pixel_type_code: crate::tiff::PIXEL_FLOAT32,
                channel_planes: s32.clone(),
            },
            TileGridEntry {
                tile_x0: tw,
                tile_y0: 0,
                tile_w: tw,
                tile_h: th,
                valid_w: tw,
                valid_h: th,
                pixel_type_code: crate::tiff::PIXEL_FLOAT32,
                channel_planes: s32.clone(),
            },
        ];
        let dw = 96u32;
        let dh = 36u32;
        let mut out_mixed = vec![0u32; (dw * dh) as usize];
        let mut out_ref = vec![0u32; (dw * dh) as usize];
        composite_tile_grid_resampled(
            &mixed_grid, 0, 0, 2, 1, tw, th, tw * 2, th, 0, 0, tw * 2, th,
            crate::tiff::PIXEL_FLOAT32, &mins, &maxs, &colors, false, 1.0, dw, dh, &mut out_mixed,
        ).unwrap();
        composite_tile_grid_resampled(
            &ref_grid, 0, 0, 2, 1, tw, th, tw * 2, th, 0, 0, tw * 2, th,
            crate::tiff::PIXEL_FLOAT32, &mins, &maxs, &colors, false, 1.0, dw, dh, &mut out_ref,
        ).unwrap();
        for i in 0..out_mixed.len() {
            for shift in [0u32, 8, 16, 24] {
                let a = ((out_ref[i] >> shift) & 0xFF) as i32;
                let b = ((out_mixed[i] >> shift) & 0xFF) as i32;
                assert!((a - b).abs() <= 1, "mixed grid px {i} shift {shift}: ref={a} mixed={b}");
            }
        }
    }
}
