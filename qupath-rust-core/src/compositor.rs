// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! SIMD-friendly, Rayon-parallel multi-channel display compositor.
//!
//! Replaces QuPath's scalar Java loops in `ImageDisplay.applyTransforms` + `DirectServerChannelInfo`
//! with a single fused parallel pass over planar FLOAT32 / UINT16 / UINT8 channel banks.

use rayon::prelude::*;

/// L1D-friendly stack accumulator tile size (4,096 pixels => 48 KiB for 3×f32, 24 KiB for 3×u16).
const COMPOSITE_TILE_PIXELS: usize = 4096;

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
    if out_rgb_ptr.is_null() || n_pixels == 0 {
        return -1;
    }
    let nc = n_channels as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, n_pixels) };
    if nc == 0 || planes_ptr.is_null() || mins_ptr.is_null() || maxs_ptr.is_null() || colors_ptr.is_null() {
        let fill = if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 };
        out.fill(fill);
        return 0;
    }

    let plane_ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, nc) };
    let mins = unsafe { std::slice::from_raw_parts(mins_ptr, nc) };
    let maxs = unsafe { std::slice::from_raw_parts(maxs_ptr, nc) };
    let colors = unsafe { std::slice::from_raw_parts(colors_ptr, nc) };

    // Precompute per-channel scale and RGB weights
    let mut scales = Vec::with_capacity(nc);
    let mut r_w = Vec::with_capacity(nc);
    let mut g_w = Vec::with_capacity(nc);
    let mut b_w = Vec::with_capacity(nc);
    let mut planes: Vec<&[f32]> = Vec::with_capacity(nc);

    for c in 0..nc {
        if plane_ptrs[c].is_null() {
            return -2;
        }
        planes.push(unsafe { std::slice::from_raw_parts(plane_ptrs[c], n_pixels) });
        let span = maxs[c] - mins[c];
        scales.push(if span > 0.0 { 1.0f32 / span } else { 0.0f32 });
        let col = colors[c];
        r_w.push(((col >> 16) & 0xFF) as f32);
        g_w.push(((col >> 8) & 0xFF) as f32);
        b_w.push((col & 0xFF) as f32);
    }

    let use_gamma = gamma > 0.0 && (gamma - 1.0).abs() > 1e-4;
    let mut gamma_lut = [0u8; 256];
    if use_gamma {
        for i in 0..256 {
            let v = ((i as f32 / 255.0).powf(gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
            gamma_lut[i] = v;
        }
    }
    let do_invert = invert != 0;

    // Parallelize in L1-cache-friendly tiles of 4,096 pixels (only parallelize if large enough)
    let chunk_size = COMPOSITE_TILE_PIXELS;
    let process_chunk = |chunk_idx: usize, dst: &mut [u32]| {
        let base = chunk_idx * chunk_size;
        let len = dst.len();
        // Accumulate into small stack/L1 buffers (~48 KiB) so LLVM auto-vectorizes NEON/AVX2 across pixels!
        let mut acc_r = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0.0f32; COMPOSITE_TILE_PIXELS];

        for c in 0..nc {
            let src = &planes[c][base..base + len];
            let mn = mins[c];
            let sc = scales[c];
            let rw = r_w[c];
            let gw = g_w[c];
            let bw = b_w[c];
            for i in 0..len {
                let norm = ((src[i] - mn) * sc).clamp(0.0, 1.0);
                acc_r[i] += norm * rw;
                acc_g[i] += norm * gw;
                acc_b[i] += norm * bw;
            }
        }

        if !do_invert && !use_gamma {
            for i in 0..len {
                let r = (acc_r[i] + 0.5).min(255.0) as u32;
                let g = (acc_g[i] + 0.5).min(255.0) as u32;
                let b = (acc_b[i] + 0.5).min(255.0) as u32;
                dst[i] = 0xFF000000 | (r << 16) | (g << 8) | b;
            }
        } else {
            for i in 0..len {
                let mut r = (acc_r[i] + 0.5).min(255.0) as usize;
                let mut g = (acc_g[i] + 0.5).min(255.0) as usize;
                let mut b = (acc_b[i] + 0.5).min(255.0) as usize;
                if do_invert {
                    r = 255 - r;
                    g = 255 - g;
                    b = 255 - b;
                }
                if use_gamma {
                    r = gamma_lut[r] as usize;
                    g = gamma_lut[g] as usize;
                    b = gamma_lut[b] as usize;
                }
                dst[i] = 0xFF000000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
            }
        }
    };

    if n_pixels >= 65536 {
        out.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(idx, dst)| process_chunk(idx, dst));
    } else {
        for (idx, dst) in out.chunks_mut(chunk_size).enumerate() {
            process_chunk(idx, dst);
        }
    }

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
    if out_rgb_ptr.is_null() || n_pixels == 0 {
        return -1;
    }
    let nc = n_channels as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, n_pixels) };
    if nc == 0 || planes_ptr.is_null() || mins_ptr.is_null() || maxs_ptr.is_null() || colors_ptr.is_null() {
        out.fill(if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 });
        return 0;
    }

    let plane_ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, nc) };
    let mins = unsafe { std::slice::from_raw_parts(mins_ptr, nc) };
    let maxs = unsafe { std::slice::from_raw_parts(maxs_ptr, nc) };
    let colors = unsafe { std::slice::from_raw_parts(colors_ptr, nc) };

    let mut scales = Vec::with_capacity(nc);
    let mut r_w = Vec::with_capacity(nc);
    let mut g_w = Vec::with_capacity(nc);
    let mut b_w = Vec::with_capacity(nc);
    let mut planes: Vec<&[u16]> = Vec::with_capacity(nc);

    for c in 0..nc {
        if plane_ptrs[c].is_null() {
            return -2;
        }
        planes.push(unsafe { std::slice::from_raw_parts(plane_ptrs[c], n_pixels) });
        let span = maxs[c] - mins[c];
        scales.push(if span > 0.0 { 1.0f32 / span } else { 0.0f32 });
        let col = colors[c];
        r_w.push(((col >> 16) & 0xFF) as f32);
        g_w.push(((col >> 8) & 0xFF) as f32);
        b_w.push((col & 0xFF) as f32);
    }

    let use_gamma = gamma > 0.0 && (gamma - 1.0).abs() > 1e-4;
    let mut gamma_lut = [0u8; 256];
    if use_gamma {
        for i in 0..256 {
            gamma_lut[i] = ((i as f32 / 255.0).powf(gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let do_invert = invert != 0;
    let chunk_size = COMPOSITE_TILE_PIXELS;

    let process_chunk = |chunk_idx: usize, dst: &mut [u32]| {
        let base = chunk_idx * chunk_size;
        let len = dst.len();
        let mut acc_r = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0.0f32; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0.0f32; COMPOSITE_TILE_PIXELS];

        for c in 0..nc {
            let src = &planes[c][base..base + len];
            let mn = mins[c];
            let sc = scales[c];
            let rw = r_w[c];
            let gw = g_w[c];
            let bw = b_w[c];
            for i in 0..len {
                let norm = (((src[i] as f32) - mn) * sc).clamp(0.0, 1.0);
                acc_r[i] += norm * rw;
                acc_g[i] += norm * gw;
                acc_b[i] += norm * bw;
            }
        }
        for i in 0..len {
            let mut r = acc_r[i].min(255.0) as usize;
            let mut g = acc_g[i].min(255.0) as usize;
            let mut b = acc_b[i].min(255.0) as usize;
            if do_invert {
                r = 255 - r;
                g = 255 - g;
                b = 255 - b;
            }
            if use_gamma {
                r = gamma_lut[r] as usize;
                g = gamma_lut[g] as usize;
                b = gamma_lut[b] as usize;
            }
            dst[i] = 0xFF000000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        }
    };

    if n_pixels >= 65536 {
        out.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(idx, dst)| process_chunk(idx, dst));
    } else {
        for (idx, dst) in out.chunks_mut(chunk_size).enumerate() {
            process_chunk(idx, dst);
        }
    }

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
    if out_rgb_ptr.is_null() || n_pixels == 0 {
        return -1;
    }
    let nc = n_channels as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, n_pixels) };
    if nc == 0 || planes_ptr.is_null() || mins_ptr.is_null() || maxs_ptr.is_null() || colors_ptr.is_null() {
        out.fill(if invert != 0 { 0xFFFFFFFF } else { 0xFF000000 });
        return 0;
    }

    let plane_ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, nc) };
    let mins = unsafe { std::slice::from_raw_parts(mins_ptr, nc) };
    let maxs = unsafe { std::slice::from_raw_parts(maxs_ptr, nc) };
    let colors = unsafe { std::slice::from_raw_parts(colors_ptr, nc) };

    // Precompute exact 256-entry RGB LUT per channel (eliminates all float math in inner loop!)
    let mut luts_r = Vec::with_capacity(nc);
    let mut luts_g = Vec::with_capacity(nc);
    let mut luts_b = Vec::with_capacity(nc);
    let mut planes: Vec<&[u8]> = Vec::with_capacity(nc);

    for c in 0..nc {
        if plane_ptrs[c].is_null() {
            return -2;
        }
        planes.push(unsafe { std::slice::from_raw_parts(plane_ptrs[c], n_pixels) });
        let span = maxs[c] - mins[c];
        let sc = if span > 0.0 { 1.0f32 / span } else { 0.0f32 };
        let col = colors[c];
        let rw = ((col >> 16) & 0xFF) as f32;
        let gw = ((col >> 8) & 0xFF) as f32;
        let bw = (col & 0xFF) as f32;
        let mut lr = [0u16; 256];
        let mut lg = [0u16; 256];
        let mut lb = [0u16; 256];
        for v in 0..256 {
            let norm = (((v as f32) - mins[c]) * sc).clamp(0.0, 1.0);
            lr[v] = (norm * rw) as u16;
            lg[v] = (norm * gw) as u16;
            lb[v] = (norm * bw) as u16;
        }
        luts_r.push(lr);
        luts_g.push(lg);
        luts_b.push(lb);
    }

    let use_gamma = gamma > 0.0 && (gamma - 1.0).abs() > 1e-4;
    let mut gamma_lut = [0u8; 256];
    if use_gamma {
        for i in 0..256 {
            gamma_lut[i] = ((i as f32 / 255.0).powf(gamma) * 255.0).round().clamp(0.0, 255.0) as u8;
        }
    }
    let do_invert = invert != 0;
    let chunk_size = COMPOSITE_TILE_PIXELS;

    let process_chunk = |chunk_idx: usize, dst: &mut [u32]| {
        let base = chunk_idx * chunk_size;
        let len = dst.len();
        let mut acc_r = [0u16; COMPOSITE_TILE_PIXELS];
        let mut acc_g = [0u16; COMPOSITE_TILE_PIXELS];
        let mut acc_b = [0u16; COMPOSITE_TILE_PIXELS];
        for c in 0..nc {
            let src = &planes[c][base..base + len];
            let lr = &luts_r[c];
            let lg = &luts_g[c];
            let lb = &luts_b[c];
            for i in 0..len {
                let v = src[i] as usize;
                acc_r[i] += lr[v];
                acc_g[i] += lg[v];
                acc_b[i] += lb[v];
            }
        }
        for i in 0..len {
            let mut r = (acc_r[i].min(255)) as usize;
            let mut g = (acc_g[i].min(255)) as usize;
            let mut b = (acc_b[i].min(255)) as usize;
            if do_invert {
                r = 255 - r;
                g = 255 - g;
                b = 255 - b;
            }
            if use_gamma {
                r = gamma_lut[r] as usize;
                g = gamma_lut[g] as usize;
                b = gamma_lut[b] as usize;
            }
            dst[i] = 0xFF000000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
        }
    };

    if n_pixels >= 65536 {
        out.par_chunks_mut(chunk_size)
            .enumerate()
            .for_each(|(idx, dst)| process_chunk(idx, dst));
    } else {
        for (idx, dst) in out.chunks_mut(chunk_size).enumerate() {
            process_chunk(idx, dst);
        }
    }

    0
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
    let nc = ch_indices.len();
    if nc == 0 {
        out.fill(if invert { 0xFFFFFFFF } else { 0xFF000000 });
        return Ok(());
    }

    let sw = ov.width as usize;
    let sh = ov.height as usize;
    if sw == 0 || sh == 0 {
        out.fill(if invert { 0xFFFFFFFF } else { 0xFF000000 });
        return Ok(());
    }
    let src_pix = sw * sh;
    let bps = ov.bytes_per_sample as usize;
    let plane_bytes = src_pix * bps;

    for &c in ch_indices {
        if c >= ov.size_c {
            return Err(format!("channel index {c} out of bounds ({})", ov.size_c));
        }
    }

    let use_gamma = gamma > 0.0 && (gamma - 1.0).abs() > 1e-4;
    let mut gamma_lut = [0u8; 256];
    if use_gamma {
        for i in 0..256 {
            gamma_lut[i] = ((i as f32 / 255.0).powf(gamma) * 255.0)
                .round()
                .clamp(0.0, 255.0) as u8;
        }
    }

    let mut scales = Vec::with_capacity(nc);
    let mut r_w = Vec::with_capacity(nc);
    let mut g_w = Vec::with_capacity(nc);
    let mut b_w = Vec::with_capacity(nc);
    for i in 0..nc {
        let span = maxs[i] - mins[i];
        scales.push(if span > 0.0 { 1.0f32 / span } else { 0.0f32 });
        let col = colors[i];
        r_w.push(((col >> 16) & 0xFF) as f32);
        g_w.push(((col >> 8) & 0xFF) as f32);
        b_w.push((col & 0xFF) as f32);
    }

    // Fast 1:1 path (no resize): delegate straight to our L1-tiled SIMD/Rayon loops!
    if dw == sw && dh == sh {
        match ov.pixel_type_code {
            crate::tiff::PIXEL_FLOAT32 => {
                let mut ptrs: Vec<*const f32> = Vec::with_capacity(nc);
                for &c in ch_indices {
                    let s = &ov.planes[(c as usize) * plane_bytes..(c as usize + 1) * plane_bytes];
                    ptrs.push(s.as_ptr() as *const f32);
                }
                let rc = unsafe {
                    qupath_composite_f32(
                        ptrs.as_ptr(),
                        nc as u32,
                        n_out,
                        mins.as_ptr(),
                        maxs.as_ptr(),
                        colors.as_ptr(),
                        if invert { 1 } else { 0 },
                        gamma,
                        out.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(format!("composite_f32 rc={rc}"));
                }
                return Ok(());
            }
            crate::tiff::PIXEL_UINT16 => {
                let mut ptrs: Vec<*const u16> = Vec::with_capacity(nc);
                for &c in ch_indices {
                    let s = &ov.planes[(c as usize) * plane_bytes..(c as usize + 1) * plane_bytes];
                    ptrs.push(s.as_ptr() as *const u16);
                }
                let rc = unsafe {
                    qupath_composite_u16(
                        ptrs.as_ptr(),
                        nc as u32,
                        n_out,
                        mins.as_ptr(),
                        maxs.as_ptr(),
                        colors.as_ptr(),
                        if invert { 1 } else { 0 },
                        gamma,
                        out.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(format!("composite_u16 rc={rc}"));
                }
                return Ok(());
            }
            crate::tiff::PIXEL_UINT8 => {
                let mut ptrs: Vec<*const u8> = Vec::with_capacity(nc);
                for &c in ch_indices {
                    let s = &ov.planes[(c as usize) * plane_bytes..(c as usize + 1) * plane_bytes];
                    ptrs.push(s.as_ptr());
                }
                let rc = unsafe {
                    qupath_composite_u8(
                        ptrs.as_ptr(),
                        nc as u32,
                        n_out,
                        mins.as_ptr(),
                        maxs.as_ptr(),
                        colors.as_ptr(),
                        if invert { 1 } else { 0 },
                        gamma,
                        out.as_mut_ptr(),
                    )
                };
                if rc != 0 {
                    return Err(format!("composite_u8 rc={rc}"));
                }
                return Ok(());
            }
            _ => {}
        }
    }

    // General fused resample + composite path (parallelized over output rows)
    let sx = sw as f64 / dw as f64;
    let sy = sh as f64 / dh as f64;
    let x_map: Vec<usize> = (0..dw).map(|x| ((x as f64 * sx) as usize).min(sw - 1)).collect();
    let y_row: Vec<usize> = (0..dh)
        .map(|y| ((y as f64 * sy) as usize).min(sh - 1) * sw)
        .collect();

    let ptype = ov.pixel_type_code;
    let raw = &ov.planes;
    // Process row bands in parallel with reusable per-thread scratch vectors (zero per-row heap allocs).
    let rows_per_band = 16usize;
    let band_pixels = dw * rows_per_band;
    out.par_chunks_mut(band_pixels)
        .enumerate()
        .map_init(
            || (vec![0.0f32; dw], vec![0.0f32; dw], vec![0.0f32; dw]),
            |(acc_r, acc_g, acc_b), (band_idx, band_out)| {
                let y0 = band_idx * rows_per_band;
                for (dy, dst_row) in band_out.chunks_exact_mut(dw).enumerate() {
                    let y = y0 + dy;
                    let s_row = y_row[y];
                    acc_r.fill(0.0);
                    acc_g.fill(0.0);
                    acc_b.fill(0.0);

                    for i in 0..nc {
                        let c = ch_indices[i] as usize;
                        let plane = &raw[c * plane_bytes..(c + 1) * plane_bytes];
                        let mn = mins[i];
                        let sc = scales[i];
                        let rw = r_w[i];
                        let gw = g_w[i];
                        let bw = b_w[i];
                        match ptype {
                            crate::tiff::PIXEL_FLOAT32 => {
                                let fp: &[f32] = bytemuck::cast_slice(plane);
                                for x in 0..dw {
                                    let v = fp[s_row + x_map[x]];
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            crate::tiff::PIXEL_UINT16 => {
                                let up: &[u16] = bytemuck::cast_slice(plane);
                                for x in 0..dw {
                                    let v = up[s_row + x_map[x]] as f32;
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            crate::tiff::PIXEL_UINT8 => {
                                for x in 0..dw {
                                    let v = plane[s_row + x_map[x]] as f32;
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            crate::tiff::PIXEL_INT16 => {
                                let ip: &[i16] = bytemuck::cast_slice(plane);
                                for x in 0..dw {
                                    let v = ip[s_row + x_map[x]] as f32;
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            crate::tiff::PIXEL_INT32 => {
                                let ip: &[i32] = bytemuck::cast_slice(plane);
                                for x in 0..dw {
                                    let v = ip[s_row + x_map[x]] as f32;
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            crate::tiff::PIXEL_UINT32 => {
                                let up: &[u32] = bytemuck::cast_slice(plane);
                                for x in 0..dw {
                                    let v = up[s_row + x_map[x]] as f32;
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            crate::tiff::PIXEL_FLOAT64 => {
                                let dp: &[f64] = bytemuck::cast_slice(plane);
                                for x in 0..dw {
                                    let v = dp[s_row + x_map[x]] as f32;
                                    let norm = ((v - mn) * sc).clamp(0.0, 1.0);
                                    acc_r[x] += norm * rw;
                                    acc_g[x] += norm * gw;
                                    acc_b[x] += norm * bw;
                                }
                            }
                            _ => {}
                        }
                    }

                    if !invert && !use_gamma {
                        for x in 0..dw {
                            let r = (acc_r[x] + 0.5).min(255.0) as u32;
                            let g = (acc_g[x] + 0.5).min(255.0) as u32;
                            let b = (acc_b[x] + 0.5).min(255.0) as u32;
                            dst_row[x] = 0xFF000000 | (r << 16) | (g << 8) | b;
                        }
                    } else {
                        for x in 0..dw {
                            let mut r = (acc_r[x] + 0.5).min(255.0) as usize;
                            let mut g = (acc_g[x] + 0.5).min(255.0) as usize;
                            let mut b = (acc_b[x] + 0.5).min(255.0) as usize;
                            if invert {
                                r = 255 - r;
                                g = 255 - g;
                                b = 255 - b;
                            }
                            if use_gamma {
                                r = gamma_lut[r] as usize;
                                g = gamma_lut[g] as usize;
                                b = gamma_lut[b] as usize;
                            }
                            dst_row[x] = 0xFF000000 | ((r as u32) << 16) | ((g as u32) << 8) | (b as u32);
                        }
                    }
                }
            },
        )
        .for_each(|()| {});

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::OverviewData;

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

        // 1:1 path (uses COMPOSITE_TILE_PIXELS = 4096)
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
}
