// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Fast Rust image processing & pixel layout conversion kernels.
//!
//! Eliminates:
//! 1. Nested Java pixel-by-pixel loops in `OpenCVTools.imageToMat` / `matToBufferedImage`
//! 2. Slow single-threaded Java ImageJ morphology/Gaussian/watershed filters in `WatershedCellDetection`

use rayon::prelude::*;

/// Transpose planar `f32` channels (`[c][y*w + x]`) -> interleaved `f32` OpenCV Mat (`[y*w*nc + x*nc + c]`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_planar_to_interleaved_f32(
    planes_ptr: *const *const f32,
    n_channels: usize,
    n_pixels: usize,
    out_ptr: *mut f32,
) -> i32 {
    if planes_ptr.is_null() || out_ptr.is_null() || n_channels == 0 || n_pixels == 0 {
        return -1;
    }
    let ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, n_channels) };
    let mut planes = Vec::with_capacity(n_channels);
    for &p in ptrs {
        if p.is_null() {
            return -2;
        }
        planes.push(unsafe { std::slice::from_raw_parts(p, n_pixels) });
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, n_pixels * n_channels) };
    let chunk_px = 8192usize;
    out.par_chunks_mut(chunk_px * n_channels)
        .enumerate()
        .for_each(|(ci, dst)| {
            let base = ci * chunk_px;
            let count = dst.len() / n_channels;
            for i in 0..count {
                let d0 = i * n_channels;
                for c in 0..n_channels {
                    dst[d0 + c] = planes[c][base + i];
                }
            }
        });
    0
}

/// Transpose interleaved `f32` OpenCV Mat -> planar `f32` channels.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_interleaved_to_planar_f32(
    src_ptr: *const f32,
    n_channels: usize,
    n_pixels: usize,
    planes_ptr: *const *mut f32,
) -> i32 {
    if src_ptr.is_null() || planes_ptr.is_null() || n_channels == 0 || n_pixels == 0 {
        return -1;
    }
    let src = unsafe { std::slice::from_raw_parts(src_ptr, n_pixels * n_channels) };
    let ptrs = unsafe { std::slice::from_raw_parts(planes_ptr, n_channels) };
    let mut planes: Vec<&mut [f32]> = Vec::with_capacity(n_channels);
    for &p in ptrs {
        if p.is_null() {
            return -2;
        }
        planes.push(unsafe { std::slice::from_raw_parts_mut(p, n_pixels) });
    }
    planes.into_par_iter().enumerate().for_each(|(c, dst)| {
        for i in 0..n_pixels {
            dst[i] = src[i * n_channels + c];
        }
    });
    0
}

/// Separable Gaussian blur on a 2D `f32` image (`w * h`), in parallel across rows/cols.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_gaussian_blur_f32(
    src_ptr: *const f32,
    dst_ptr: *mut f32,
    w: usize,
    h: usize,
    sigma: f32,
) -> i32 {
    if src_ptr.is_null() || dst_ptr.is_null() || w == 0 || h == 0 {
        return -1;
    }
    let src = unsafe { std::slice::from_raw_parts(src_ptr, w * h) };
    let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, w * h) };
    if sigma <= 0.0 {
        dst.copy_from_slice(src);
        return 0;
    }
    let radius = (sigma * 3.0).ceil().max(1.0) as isize;
    let klen = (radius * 2 + 1) as usize;
    let mut kernel = vec![0.0f32; klen];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in 0..klen {
        let d = (i as isize - radius) as f32;
        let v = (-d * d * inv_2s2).exp();
        kernel[i] = v;
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    // Horizontal pass
    let mut tmp = vec![0.0f32; w * h];
    tmp.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        let in_row = &src[y * w..(y + 1) * w];
        let wi = w as isize;
        for x in 0..w {
            let mut acc = 0.0f32;
            for k in -radius..=radius {
                let sx = (x as isize + k).clamp(0, wi - 1) as usize;
                acc += in_row[sx] * kernel[(k + radius) as usize];
            }
            out_row[x] = acc;
        }
    });

    // Vertical pass
    let hi = h as isize;
    dst.par_chunks_mut(w).enumerate().for_each(|(y, out_row)| {
        for x in 0..w {
            let mut acc = 0.0f32;
            for k in -radius..=radius {
                let sy = (y as isize + k).clamp(0, hi - 1) as usize;
                acc += tmp[sy * w + x] * kernel[(k + radius) as usize];
            }
            out_row[x] = acc;
        }
    });

    0
}

/// Fast morphological grayscale reconstruction by dilation (`marker <= mask`),
/// using Luc Vincent's hybrid scan + FIFO queue algorithm.
/// Replaces QuPath's slow `MorphologicalReconstruction.morphologicalReconstruction` Java loop.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_morph_reconstruct_f32(
    marker_ptr: *mut f32,
    mask_ptr: *const f32,
    w: usize,
    h: usize,
    conn8: u32,
) -> i32 {
    if marker_ptr.is_null() || mask_ptr.is_null() || w == 0 || h == 0 {
        return -1;
    }
    let marker = unsafe { std::slice::from_raw_parts_mut(marker_ptr, w * h) };
    let mask = unsafe { std::slice::from_raw_parts(mask_ptr, w * h) };

    // Clamp marker <= mask
    for i in 0..w * h {
        if marker[i] > mask[i] {
            marker[i] = mask[i];
        }
    }

    let c8 = conn8 != 0;
    let n_pix = w * h;

    // 1. Single fast forward raster scan (top-left -> bottom-right)
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let mut m = marker[idx];
            if x > 0 {
                m = m.max(marker[idx - 1]);
            }
            if y > 0 {
                let up = idx - w;
                m = m.max(marker[up]);
                if c8 {
                    if x > 0 { m = m.max(marker[up - 1]); }
                    if x + 1 < w { m = m.max(marker[up + 1]); }
                }
            }
            marker[idx] = m.min(mask[idx]);
        }
    }

    // 2. Single anti-raster scan + deduplicated ring-buffer FIFO queue
    let mut in_queue = vec![0u8; n_pix];
    let mut queue = std::collections::VecDeque::with_capacity(n_pix / 16);
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let idx = row + x;
            let mut m = marker[idx];
            if x + 1 < w {
                m = m.max(marker[idx + 1]);
            }
            if y + 1 < h {
                let dn = idx + w;
                m = m.max(marker[dn]);
                if c8 {
                    if x > 0 { m = m.max(marker[dn - 1]); }
                    if x + 1 < w { m = m.max(marker[dn + 1]); }
                }
            }
            let val = m.min(mask[idx]);
            marker[idx] = val;

            let mut push = false;
            if x + 1 < w {
                let n = idx + 1;
                if marker[n] < val && marker[n] < mask[n] { push = true; }
            }
            if !push && y + 1 < h {
                let dn = idx + w;
                if marker[dn] < val && marker[dn] < mask[dn] { push = true; }
                if !push && c8 {
                    if x > 0 && marker[dn - 1] < val && marker[dn - 1] < mask[dn - 1] { push = true; }
                    if x + 1 < w && marker[dn + 1] < val && marker[dn + 1] < mask[dn + 1] { push = true; }
                }
            }
            if push {
                in_queue[idx] = 1;
                queue.push_back(idx as u32);
            }
        }
    }

    // 3. Deduplicated FIFO propagation (each active pixel queued at most once at a time)
    while let Some(idx_u32) = queue.pop_front() {
        let idx = idx_u32 as usize;
        in_queue[idx] = 0;
        let x = idx % w;
        let y = idx / w;
        let val = marker[idx];

        let mut try_nb = |nb: usize| {
            if marker[nb] < val && marker[nb] < mask[nb] {
                marker[nb] = val.min(mask[nb]);
                if in_queue[nb] == 0 {
                    in_queue[nb] = 1;
                    queue.push_back(nb as u32);
                }
            }
        };

        if x > 0 { try_nb(idx - 1); }
        if x + 1 < w { try_nb(idx + 1); }
        if y > 0 {
            let up = idx - w;
            try_nb(up);
            if c8 {
                if x > 0 { try_nb(up - 1); }
                if x + 1 < w { try_nb(up + 1); }
            }
        }
        if y + 1 < h {
            let dn = idx + w;
            try_nb(dn);
            if c8 {
                if x > 0 { try_nb(dn - 1); }
                if x + 1 < w { try_nb(dn + 1); }
            }
        }
    }

    0
}
