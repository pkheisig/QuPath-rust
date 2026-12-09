// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Pure-Rust high-speed Watershed Cell Detection engine matching QuPath v0.7.0's
//! `WatershedCellDetection` pipeline and measurement schemas.
//!
//! Zero-contention design for sub-100 ms multi-threaded Windows/macOS execution:
//! - Thread-local reusable `TileScratch` buffers eliminate hundreds of concurrent
//!   `VirtualAlloc`/`VirtualFree` & CRT heap-lock contentions across Rayon workers.
//! - O(1) stack-headed intrusive linked-list bucket watershed (`head: [u32; 1024]` + flat `next`)
//!   eliminates 65,000+ per-bucket `Vec` heap allocations per request.
//! - Single-pass 3×3 local maxima on smooth LoG + 2× min-pooled smooth background reconstruction.
//! - Reusable `ContourScratch` eliminates all per-cell allocations during contour tracing,
//!   smoothing, RDP simplification, convex hull, and Feret caliper computation.
//! - Flat counting-indexed compartment buffers eliminate all per-cell `Vec` allocations for
//!   Extended 213-feature (Membrane + Median) measurements.

use std::cell::RefCell;

/// Measurement naming & compartment schema produced by `detect_cells_in_tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasurementSchemaMode {
    Classic,
    Extended,
}

/// Parameters for tile-level watershed cell detection.
#[derive(Clone, Debug)]
pub struct CellDetectTileParams {
    pub downsample: f64,
    pub pixel_size_um: f64,
    pub background_radius_px: f64,
    pub background_by_reconstruction: bool,
    pub median_radius_px: f64,
    pub sigma_px: f64,
    pub min_area_px: f64,
    pub max_area_px: f64,
    pub threshold: f64,
    pub watershed_post_process: bool,
    pub cell_expansion_px: f64,
    pub include_nuclei: bool,
    pub smooth_boundaries: bool,
    pub make_measurements: bool,
    pub schema_mode: MeasurementSchemaMode,
}

/// One detected cell (or nucleus-only detection) in full-resolution slide coordinates.
#[derive(Clone, Debug)]
pub struct DetectedCell {
    pub cell_verts: Vec<f32>,
    pub nuc_verts: Vec<f32>,
    pub bbox: [f32; 4],
    pub centroid: [f32; 2],
    pub area_px: f32,
    pub perimeter_px: f32,
    pub is_cell: bool,
    pub measurements: Vec<f32>,
}

/// Build the ordered measurement column names for `channel_names` and `mode`.
pub fn build_measurement_schema(
    channel_names: &[String],
    mode: MeasurementSchemaMode,
    has_cell_expansion: bool,
    include_nuclei: bool,
    has_pixel_size_um: bool,
) -> Vec<String> {
    let mut cols = Vec::new();
    match mode {
        MeasurementSchemaMode::Classic => {
            if include_nuclei || !has_cell_expansion {
                cols.push("Nucleus: Area".to_string());
                cols.push("Nucleus: Perimeter".to_string());
                cols.push("Nucleus: Circularity".to_string());
                cols.push("Nucleus: Max caliper".to_string());
                cols.push("Nucleus: Min caliper".to_string());
                cols.push("Nucleus: Eccentricity".to_string());
                for ch in channel_names {
                    cols.push(format!("Nucleus: {ch} mean"));
                    cols.push(format!("Nucleus: {ch} sum"));
                    cols.push(format!("Nucleus: {ch} std dev"));
                    cols.push(format!("Nucleus: {ch} max"));
                    cols.push(format!("Nucleus: {ch} min"));
                    cols.push(format!("Nucleus: {ch} range"));
                }
            }
            if has_cell_expansion {
                cols.push("Cell: Area".to_string());
                cols.push("Cell: Perimeter".to_string());
                cols.push("Cell: Circularity".to_string());
                cols.push("Cell: Max caliper".to_string());
                cols.push("Cell: Min caliper".to_string());
                cols.push("Cell: Eccentricity".to_string());
                for ch in channel_names {
                    cols.push(format!("Cell: {ch} mean"));
                    cols.push(format!("Cell: {ch} std dev"));
                    cols.push(format!("Cell: {ch} max"));
                    cols.push(format!("Cell: {ch} min"));
                }
                for ch in channel_names {
                    cols.push(format!("Cytoplasm: {ch} mean"));
                    cols.push(format!("Cytoplasm: {ch} std dev"));
                    cols.push(format!("Cytoplasm: {ch} max"));
                    cols.push(format!("Cytoplasm: {ch} min"));
                }
                if include_nuclei {
                    cols.push("Nucleus/Cell area ratio".to_string());
                }
            }
        }
        MeasurementSchemaMode::Extended => {
            let area_unit = if has_pixel_size_um { " µm^2" } else { " px^2" };
            let len_unit = if has_pixel_size_um { " µm" } else { " px" };
            if include_nuclei || !has_cell_expansion {
                cols.push(format!("Nucleus: Area{area_unit}"));
                cols.push(format!("Nucleus: Length{len_unit}"));
                cols.push("Nucleus: Circularity".to_string());
                cols.push("Nucleus: Solidity".to_string());
                cols.push(format!("Nucleus: Max diameter{len_unit}"));
                cols.push(format!("Nucleus: Min diameter{len_unit}"));
            }
            if has_cell_expansion {
                cols.push(format!("Cell: Area{area_unit}"));
                cols.push(format!("Cell: Length{len_unit}"));
                cols.push("Cell: Circularity".to_string());
                cols.push("Cell: Solidity".to_string());
                cols.push(format!("Cell: Max diameter{len_unit}"));
                cols.push(format!("Cell: Min diameter{len_unit}"));
                if include_nuclei {
                    cols.push("Nucleus/Cell area ratio".to_string());
                }
            }
            for ch in channel_names {
                if include_nuclei || !has_cell_expansion {
                    for st in ["Mean", "Median", "Min", "Max", "Std.Dev."] {
                        cols.push(format!("{ch}: Nucleus: {st}"));
                    }
                }
                if has_cell_expansion {
                    for comp in ["Cytoplasm", "Membrane", "Cell"] {
                        for st in ["Mean", "Median", "Min", "Max", "Std.Dev."] {
                            cols.push(format!("{ch}: {comp}: {st}"));
                        }
                    }
                }
            }
        }
    }
    cols
}

/// Reusable per-thread working buffers eliminating all large heap/VM allocations inside tile loops.
/// Contiguous horizontal scanline run of foreground pixels sharing one owned cell compartment.
/// `slot` is `(owned_idx << 1) | is_nuc` when cell expansion is enabled, else `owned_idx`.
#[derive(Clone, Copy, Debug)]
pub struct ClassicRun {
    pub x: u16,
    pub y: u16,
    pub len: u16,
    pub slot: u32,
}

#[derive(Default)]
struct TileScratch {
    work: Vec<f32>,
    sub: Vec<f32>,
    f32_tmp: Vec<f32>,
    f32_a: Vec<f32>,
    f32_b: Vec<f32>,
    u8_a: Vec<u8>,
    u8_b: Vec<u8>,
    u8_c: Vec<u8>,
    u8_q: Vec<u8>,
    u32_a: Vec<u32>,
    u32_b: Vec<u32>,
    u32_c: Vec<u32>,
    ws_next: Vec<u32>,
    queue: Vec<u32>,
    stack: Vec<usize>,
    v_env: Vec<usize>,
    z_env: Vec<f32>,
    fg_pix: Vec<u32>,
    fg_meta: Vec<(u32, u8)>,
    classic_runs: Vec<ClassicRun>,
    ch_vals: Vec<f32>,
    /// Reusable row buffers for row-major EDT & Voronoi (L1-cache resident, zero column stride!)
    edt_last_y: Vec<u32>,
    edt_last_l: Vec<u32>,
    bg_ds: Vec<f32>,
    bg_tmp: Vec<f32>,
    bg_out: Vec<f32>,
    bg_line_in: Vec<f32>,
    bg_line_out: Vec<f32>,
    bg_pre: Vec<f32>,
    bg_suf: Vec<f32>,
    contour: ContourScratch,
}

#[derive(Default)]
struct ContourScratch {
    edges: Vec<u8>,
    corners: Vec<[f32; 2]>,
    best: Vec<[f32; 2]>,
    smoothed: Vec<[f32; 2]>,
    keep: Vec<bool>,
    rdp_stack: Vec<(usize, usize)>,
    hull_sorted: Vec<[f32; 2]>,
    hull_lower: Vec<[f32; 2]>,
    hull_upper: Vec<[f32; 2]>,
}

thread_local! {
    static TILE_SCRATCH: RefCell<TileScratch> = RefCell::new(TileScratch::default());
}

/// Convenience entry point when all measurement planes are already decoded as full `&[f32]` slices.
#[allow(clippy::too_many_arguments)]
pub fn detect_cells_in_tile(
    w: usize,
    h: usize,
    origin_x: f64,
    origin_y: f64,
    core: [usize; 4],
    det_plane: &[f32],
    meas_planes: &[&[f32]],
    roi_mask: Option<&[u8]>,
    params: &CellDetectTileParams,
) -> Vec<DetectedCell> {
    let n_ch = if params.make_measurements { meas_planes.len() } else { 0 };
    detect_cells_in_tile_with_sampler(
        w,
        h,
        origin_x,
        origin_y,
        core,
        det_plane,
        n_ch,
        roi_mask,
        params,
        |ch, fg_indices, out_vals| {
            let plane = meas_planes[ch];
            if plane.len() >= w * h {
                for (dst, &pi) in out_vals.iter_mut().zip(fg_indices.iter()) {
                    *dst = unsafe { *plane.get_unchecked(pi as usize) };
                }
            } else {
                out_vals.fill(f32::NAN);
            }
        },
    )
}

/// Zero-copy foreground-only entry point using thread-local reusable scratch buffers.
#[allow(clippy::too_many_arguments)]
pub fn detect_cells_in_tile_with_sampler<F>(
    w: usize,
    h: usize,
    origin_x: f64,
    origin_y: f64,
    core: [usize; 4],
    det_plane: &[f32],
    n_meas_channels: usize,
    roi_mask: Option<&[u8]>,
    params: &CellDetectTileParams,
    mut sample_channel: F,
) -> Vec<DetectedCell>
where
    F: FnMut(usize, &[u32], &mut [f32]),
{
    TILE_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        if params.schema_mode == MeasurementSchemaMode::Classic {
            let mut pix_buf: Vec<u32> = Vec::new();
            let mut val_buf: Vec<f32> = Vec::new();
            detect_cells_in_tile_inner(
                &mut sc,
                w,
                h,
                origin_x,
                origin_y,
                core,
                det_plane,
                n_meas_channels,
                roi_mask,
                params,
                &mut |_, _, _| {},
                |ch, runs, stats_out| {
                    pix_buf.clear();
                    for r in runs {
                        let base = (r.y as usize) * w + (r.x as usize);
                        for dx in 0..(r.len as usize) {
                            pix_buf.push((base + dx) as u32);
                        }
                    }
                    val_buf.resize(pix_buf.len(), 0.0);
                    sample_channel(ch, &pix_buf, &mut val_buf);
                    let mut pos = 0usize;
                    for r in runs {
                        let st = unsafe { stats_out.get_unchecked_mut(r.slot as usize) };
                        let n = r.len as usize;
                        st.push_slice(&val_buf[pos..pos + n]);
                        pos += n;
                    }
                },
            )
        } else {
            detect_cells_in_tile_inner(
                &mut sc,
                w,
                h,
                origin_x,
                origin_y,
                core,
                det_plane,
                n_meas_channels,
                roi_mask,
                params,
                &mut sample_channel,
                |_, _, _| {},
            )
        }
    })
}

/// High-throughput entry point that feeds Classic measurements directly as contiguous scanline
/// runs (`ClassicRun`) into a caller-supplied accumulator, eliminating intermediate pixel buffers
/// and per-pixel tile lookups. Extended mode continues to use `sample_channel`.
#[allow(clippy::too_many_arguments)]
pub fn detect_cells_in_tile_with_run_sampler<F, R>(
    w: usize,
    h: usize,
    origin_x: f64,
    origin_y: f64,
    core: [usize; 4],
    det_plane: &[f32],
    n_meas_channels: usize,
    roi_mask: Option<&[u8]>,
    params: &CellDetectTileParams,
    mut sample_channel: F,
    accumulate_classic_runs: R,
) -> Vec<DetectedCell>
where
    F: FnMut(usize, &[u32], &mut [f32]),
    R: FnMut(usize, &[ClassicRun], &mut [RunningStats]),
{
    TILE_SCRATCH.with(|cell| {
        let mut sc = cell.borrow_mut();
        detect_cells_in_tile_inner(
            &mut sc,
            w,
            h,
            origin_x,
            origin_y,
            core,
            det_plane,
            n_meas_channels,
            roi_mask,
            params,
            &mut sample_channel,
            accumulate_classic_runs,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn detect_cells_in_tile_inner<F, R>(
    sc: &mut TileScratch,
    w: usize,
    h: usize,
    origin_x: f64,
    origin_y: f64,
    core: [usize; 4],
    det_plane: &[f32],
    n_meas_channels: usize,
    roi_mask: Option<&[u8]>,
    params: &CellDetectTileParams,
    sample_channel: &mut F,
    mut accumulate_classic_runs: R,
) -> Vec<DetectedCell>
where
    F: FnMut(usize, &[u32], &mut [f32]),
    R: FnMut(usize, &[ClassicRun], &mut [RunningStats]),
{
    let n_pix = w * h;
    if w < 3 || h < 3 || det_plane.len() < n_pix {
        return Vec::new();
    }
    if let Some(m) = roi_mask {
        if m.len() < n_pix || !m.iter().any(|&v| v != 0) {
            return Vec::new();
        }
    }

    // Sanitize NaN/Inf in detection plane into reusable `sc.work`
    sc.work.resize(n_pix, 0.0);
    for (dst, &v) in sc.work.iter_mut().zip(det_plane[..n_pix].iter()) {
        *dst = if v.is_finite() { v } else { 0.0 };
    }

    // Stage 1: Optional median filter
    if params.median_radius_px >= 0.5 {
        let r = (params.median_radius_px.round() as usize).clamp(1, 7);
        sc.f32_a.resize(n_pix, 0.0);
        median_filter_f32_into(&sc.work, &mut sc.f32_a, w, h, r);
        std::mem::swap(&mut sc.work, &mut sc.f32_a);
    }

    // Stage 2: Smooth background estimation (2× min-pooled when r >= 6) into `sc.sub`
    sc.sub.resize(n_pix, 0.0);
    if params.background_radius_px >= 1.0 {
        let r = (params.background_radius_px.round() as usize).clamp(1, 64);
        sc.f32_a.resize(n_pix, 0.0);
        estimate_background_fast_into(
            &sc.work,
            &mut sc.f32_a,
            w,
            h,
            r,
            params.background_by_reconstruction,
            &mut sc.u8_q,
            &mut sc.queue,
            &mut sc.bg_ds,
            &mut sc.bg_tmp,
            &mut sc.bg_out,
            &mut sc.bg_line_in,
            &mut sc.bg_line_out,
            &mut sc.bg_pre,
            &mut sc.bg_suf,
        );
        for i in 0..n_pix {
            sc.sub[i] = sc.work[i] - sc.f32_a[i];
        }
    } else {
        sc.sub.copy_from_slice(&sc.work);
    }

    // Stage 3: Symmetric separable Gaussian blur + 3×3 Laplacian (`log_img` in `sc.f32_b`, `bp_log` in `sc.u8_a`)
    let sigma = params.sigma_px.max(0.5) as f32;
    sc.f32_tmp.resize(n_pix, 0.0);
    sc.f32_a.resize(n_pix, 0.0);
    gaussian_blur_f32_into(&sc.sub, &mut sc.f32_tmp, &mut sc.f32_a, w, h, sigma);

    sc.f32_b.resize(n_pix, 0.0);
    sc.u8_a.resize(n_pix, 0);
    let mut max_log = 0.0f32;
    {
        let blurred = &sc.f32_a;
        let log_img = &mut sc.f32_b;
        let bp_log = &mut sc.u8_a;
        for y in 0..h {
            let ym = y.saturating_sub(1) * w;
            let y0 = y * w;
            let yp = (y + 1).min(h - 1) * w;
            for x in 0..w {
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let c = blurred[y0 + x];
                let v = 4.0 * c - blurred[y0 + xm] - blurred[y0 + xp] - blurred[ym + x] - blurred[yp + x];
                if v > 0.0 {
                    log_img[y0 + x] = v;
                    bp_log[y0 + x] = 1;
                    if v > max_log { max_log = v; }
                } else {
                    log_img[y0 + x] = 0.0;
                    bp_log[y0 + x] = 0;
                }
            }
        }
    }
    if max_log <= 0.0 {
        return Vec::new();
    }

    // Stage 4: Fast single-pass 3×3 local maxima on smooth LoG (`> 0.001`) + 4-connected seeds +
    // O(1) stack-headed intrusive linked-list bucket watershed!
    // Pre-skip pure background noise peaks whose smoothed AND subtracted intensity are far below
    // threshold (`<= 0.20 * thresh` and `<= 0.40 * thresh`) so background noise never floods!
    let seed_blur_floor = (params.threshold * 0.20).max(0.0) as f32;
    let seed_sub_floor = (params.threshold * 0.40).max(0.0) as f32;
    sc.u8_b.resize(n_pix, 0);
    {
        let log_img = &sc.f32_b;
        let blurred = &sc.f32_a;
        let sub = &sc.sub;
        let seeds = &mut sc.u8_b;
        for y in 0..h {
            let ym = y.saturating_sub(1) * w;
            let y0 = y * w;
            let yp = (y + 1).min(h - 1) * w;
            for x in 0..w {
                let idx = y0 + x;
                let v = log_img[idx];
                if v <= 0.001 || (blurred[idx] <= seed_blur_floor && sub[idx] <= seed_sub_floor) {
                    seeds[idx] = 0;
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                let is_max = v >= log_img[y0 + xm]
                    && v >= log_img[y0 + xp]
                    && v >= log_img[ym + x]
                    && v >= log_img[yp + x]
                    && v >= log_img[ym + xm]
                    && v >= log_img[ym + xp]
                    && v >= log_img[yp + xm]
                    && v >= log_img[yp + xp];
                seeds[idx] = u8::from(is_max);
            }
        }
    }

    let n_seeds = label_connected_4_into(&sc.u8_b, &mut sc.u32_a, &mut sc.stack, w, h);
    if n_seeds == 0 {
        return Vec::new();
    }
    watershed_intrusive_buckets(
        &sc.f32_b,
        &mut sc.u32_a,
        &mut sc.u8_q,
        &mut sc.ws_next,
        w,
        h,
        max_log,
        false,
    );

    // Stage 5: Single-pass mean-intensity basin filter + touching-basin merge + hole fill
    let mut sum_basin = vec![0.0f64; n_seeds + 1];
    let mut cnt_basin = vec![0u32; n_seeds + 1];
    for i in 0..n_pix {
        let lbl = sc.u32_a[i] as usize;
        if lbl > 0 {
            sum_basin[lbl] += sc.sub[i] as f64;
            cnt_basin[lbl] += 1;
        }
    }
    let thresh = params.threshold;
    let mut keep_basin = vec![0u8; n_seeds + 1];
    let mut any_kept = false;
    for lbl in 1..=n_seeds {
        let c = cnt_basin[lbl];
        if c > 0 && (sum_basin[lbl] / c as f64) > thresh {
            keep_basin[lbl] = 1;
            any_kept = true;
        }
    }
    if !any_kept {
        return Vec::new();
    }

    // Write `bp` into `sc.u8_b`, then merge touching kept basins inside `bp_log` (`sc.u8_a`) into `sc.u8_c`
    sc.u8_b.resize(n_pix, 0);
    for i in 0..n_pix {
        let lbl = sc.u32_a[i] as usize;
        sc.u8_b[i] = if lbl > 0 && keep_basin[lbl] != 0 { 1 } else { 0 };
    }
    sc.u8_c.resize(n_pix, 0);
    {
        let bp = &sc.u8_b;
        let bp_log = &sc.u8_a;
        let out = &mut sc.u8_c;
        for y in 0..h {
            let ym = y.saturating_sub(1) * w;
            let y0 = y * w;
            let yp = (y + 1).min(h - 1) * w;
            for x in 0..w {
                let idx = y0 + x;
                if bp_log[idx] == 0 {
                    out[idx] = 0;
                } else if bp[idx] != 0 {
                    out[idx] = 1;
                } else {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let any_nb = bp[ym + xm]
                        | bp[ym + x]
                        | bp[ym + xp]
                        | bp[y0 + xm]
                        | bp[y0 + xp]
                        | bp[yp + xm]
                        | bp[yp + x]
                        | bp[yp + xp];
                    out[idx] = u8::from(any_nb != 0);
                }
            }
        }
    }
    // `sc.u8_c` is now our binary nucleus mask `bp`!
    fill_holes_binary_into(&mut sc.u8_c, &mut sc.u8_q, &mut sc.stack, w, h);

    // Stage 6: Split by shape (`watershed_post_process == true`) via exact Felzenszwalb EDT + dams
    if params.watershed_post_process {
        exact_edt_binary_into(
            &sc.u8_c,
            &mut sc.f32_tmp,
            &mut sc.f32_a,
            &mut sc.v_env,
            &mut sc.z_env,
            &mut sc.edt_last_y,
            w,
            h,
        );
        // Smooth 3×3 binomial EDT into `sc.f32_b`
        sc.f32_b.resize(n_pix, 0.0);
        let mut max_edt = 0.0f32;
        {
            let bp = &sc.u8_c;
            let raw_edt = &sc.f32_a;
            let edt = &mut sc.f32_b;
            for y in 0..h {
                let ym = y.saturating_sub(1) * w;
                let y0 = y * w;
                let yp = (y + 1).min(h - 1) * w;
                for x in 0..w {
                    let idx = y0 + x;
                    if bp[idx] == 0 {
                        edt[idx] = 0.0;
                        continue;
                    }
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let v = (4.0 * raw_edt[idx]
                        + 2.0 * (raw_edt[y0 + xm] + raw_edt[y0 + xp] + raw_edt[ym + x] + raw_edt[yp + x])
                        + (raw_edt[ym + xm] + raw_edt[ym + xp] + raw_edt[yp + xm] + raw_edt[yp + xp]))
                        * (1.0 / 16.0);
                    edt[idx] = v;
                    if v > max_edt { max_edt = v; }
                }
            }
        }
        if max_edt > 1.2 {
            find_regional_maxima_pos_into(
                &sc.f32_b,
                &mut sc.f32_a,
                &mut sc.u8_b,
                &mut sc.u8_q,
                &mut sc.queue,
                w,
                h,
                0.85,
            );
            let n_edt_seeds = label_connected_8_into(&sc.u8_b, &mut sc.u32_a, &mut sc.stack, w, h);
            if n_edt_seeds > 1 {
                watershed_intrusive_buckets(
                    &sc.f32_b,
                    &mut sc.u32_a,
                    &mut sc.u8_q,
                    &mut sc.ws_next,
                    w,
                    h,
                    max_edt,
                    true,
                );
                for i in 0..n_pix {
                    if sc.u8_c[i] != 0 && sc.u32_a[i] == 0 {
                        sc.u8_c[i] = 0;
                    }
                }
            }
        }
    }

    // Mask out pixels outside target annotation ROI (if provided)
    if let Some(m) = roi_mask {
        for i in 0..n_pix {
            if m[i] == 0 {
                sc.u8_c[i] = 0;
            }
        }
    }

    // Stage 7: Minor boundary refinement (`sigma_px > 1.5`, hard-unrolled 5-tap `sigma = 1.0` LoG)
    if params.sigma_px > 1.5 {
        gaussian_blur_sigma1_into(&sc.work, &mut sc.f32_tmp, &mut sc.f32_a, w, h);
        sc.u8_b.resize(n_pix, 0);
        {
            let bp = &sc.u8_c;
            let fine = &sc.f32_a;
            let out = &mut sc.u8_b;
            for y in 0..h {
                let ym = y.saturating_sub(1) * w;
                let y0 = y * w;
                let yp = (y + 1).min(h - 1) * w;
                for x in 0..w {
                    let idx = y0 + x;
                    if bp[idx] == 0 {
                        out[idx] = 0;
                        continue;
                    }
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let all_on = bp[ym + xm] != 0
                        && bp[ym + x] != 0
                        && bp[ym + xp] != 0
                        && bp[y0 + xm] != 0
                        && bp[y0 + xp] != 0
                        && bp[yp + xm] != 0
                        && bp[yp + x] != 0
                        && bp[yp + xp] != 0;
                    if all_on {
                        out[idx] = 1;
                    } else {
                        let c = fine[idx];
                        let lap = 4.0 * c - fine[y0 + xm] - fine[y0 + xp] - fine[ym + x] - fine[yp + x];
                        out[idx] = u8::from(lap > 0.0);
                    }
                }
            }
        }
        std::mem::swap(&mut sc.u8_c, &mut sc.u8_b);
    }

    // Stage 8: Final 4-connected nucleus labeling (`sc.u32_a`) + area & mean filtering
    let n_raw_nuc = label_connected_4_into(&sc.u8_c, &mut sc.u32_a, &mut sc.stack, w, h);
    if n_raw_nuc == 0 {
        return Vec::new();
    }

    let mut raw_area = vec![0u32; n_raw_nuc + 1];
    let mut raw_sum = vec![0.0f64; n_raw_nuc + 1];
    let mut raw_sx = vec![0.0f64; n_raw_nuc + 1];
    let mut raw_sy = vec![0.0f64; n_raw_nuc + 1];
    for y in 0..h {
        let row = y * w;
        let yf = y as f64 + 0.5;
        for x in 0..w {
            let lbl = sc.u32_a[row + x] as usize;
            if lbl > 0 {
                raw_area[lbl] += 1;
                raw_sum[lbl] += sc.sub[row + x] as f64;
                raw_sx[lbl] += x as f64 + 0.5;
                raw_sy[lbl] += yf;
            }
        }
    }

    let mut remap = vec![0u32; n_raw_nuc + 1];
    let mut n_nuc = 0usize;
    let mut nuc_owned = vec![false];
    let mut nuc_bbox: Vec<[usize; 4]> = vec![[0; 4]];
    let [cx0, cy0, cx1, cy1] = core;

    for lbl in 1..=n_raw_nuc {
        let a = raw_area[lbl] as f64;
        if a <= 0.0 {
            continue;
        }
        let mean = raw_sum[lbl] / a;
        if mean < thresh {
            continue;
        }
        if params.min_area_px > 0.0 && a < params.min_area_px {
            continue;
        }
        if params.max_area_px > 0.0 && a > params.max_area_px {
            continue;
        }
        n_nuc += 1;
        remap[lbl] = n_nuc as u32;
        let mean_x = raw_sx[lbl] / a;
        let mean_y = raw_sy[lbl] / a;
        let in_core = mean_x >= cx0 as f64
            && mean_x < cx1 as f64
            && mean_y >= cy0 as f64
            && mean_y < cy1 as f64;
        let in_roi = match roi_mask {
            Some(m) => {
                let ix = (mean_x as usize).min(w - 1);
                let iy = (mean_y as usize).min(h - 1);
                m[iy * w + ix] != 0
            }
            None => true,
        };
        nuc_owned.push(in_core && in_roi);
        nuc_bbox.push([w, h, 0, 0]);
    }

    if n_nuc == 0 || !nuc_owned.iter().any(|&o| o) {
        return Vec::new();
    }

    // Write compacted `nuc_labels` into `sc.u32_b`
    sc.u32_b.resize(n_pix, 0);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let old = sc.u32_a[row + x] as usize;
            let nl = if old > 0 { remap[old] } else { 0 };
            sc.u32_b[row + x] = nl;
            if nl > 0 {
                let bb = &mut nuc_bbox[nl as usize];
                if x < bb[0] { bb[0] = x; }
                if y < bb[1] { bb[1] = y; }
                if x > bb[2] { bb[2] = x; }
                if y > bb[3] { bb[3] = y; }
            }
        }
    }

    // Stage 9: Exact O(N) Felzenszwalb-Huttenlocher nearest-seed Voronoi expansion into `sc.u32_c`
    let has_expansion = params.cell_expansion_px > 0.0;
    sc.u32_c.resize(n_pix, 0);
    if has_expansion {
        exact_voronoi_expand_into(
            &sc.u32_b,
            &mut sc.f32_tmp,
            &mut sc.u32_a,
            &mut sc.u32_c,
            &mut sc.v_env,
            &mut sc.z_env,
            &mut sc.edt_last_y,
            &mut sc.edt_last_l,
            w,
            h,
            params.cell_expansion_px as f32,
        );
        if let Some(m) = roi_mask {
            for i in 0..n_pix {
                if m[i] == 0 {
                    sc.u32_c[i] = 0;
                }
            }
        }
    } else {
        sc.u32_c.copy_from_slice(&sc.u32_b);
    }

    // Map owned nuclei to dense `0..n_owned` indices & compute tight cell bboxes + moments + fg list
    let mut owned_ids: Vec<u32> = Vec::with_capacity(n_nuc);
    let mut label_to_owned = vec![u32::MAX; n_nuc + 1];
    for lbl in 1..=n_nuc {
        if nuc_owned[lbl] {
            label_to_owned[lbl] = owned_ids.len() as u32;
            owned_ids.push(lbl as u32);
        }
    }
    let n_owned = owned_ids.len();
    if n_owned == 0 {
        return Vec::new();
    }

    let mut cell_bbox = vec![[w, h, 0, 0]; n_owned];
    let mut nuc_mom = vec![PixelMoments::default(); n_owned];
    let mut cell_mom = vec![PixelMoments::default(); n_owned];
    let do_meas = params.make_measurements && n_meas_channels > 0;
    let is_classic_meas = do_meas && params.schema_mode == MeasurementSchemaMode::Classic;
    let need_memb = do_meas && params.schema_mode == MeasurementSchemaMode::Extended && has_expansion;
    sc.fg_pix.clear();
    sc.fg_meta.clear();
    sc.classic_runs.clear();

    for y in 0..h {
        let row = y * w;
        let yf = y as f64 + 0.5;
        let mut run_slot = u32::MAX;
        let mut run_x0 = 0u16;
        let mut run_len = 0u16;
        for x in 0..w {
            let idx = row + x;
            let cl = sc.u32_c[idx];
            if cl == 0 {
                if run_slot != u32::MAX {
                    sc.classic_runs.push(ClassicRun {
                        x: run_x0,
                        y: y as u16,
                        len: run_len,
                        slot: run_slot,
                    });
                    run_slot = u32::MAX;
                }
                continue;
            }
            let oi = label_to_owned[cl as usize];
            if oi == u32::MAX {
                if run_slot != u32::MAX {
                    sc.classic_runs.push(ClassicRun {
                        x: run_x0,
                        y: y as u16,
                        len: run_len,
                        slot: run_slot,
                    });
                    run_slot = u32::MAX;
                }
                continue;
            }
            let ou = oi as usize;
            let xf = x as f64 + 0.5;
            cell_mom[ou].add(xf, yf);
            let bb = &mut cell_bbox[ou];
            if x < bb[0] { bb[0] = x; }
            if y < bb[1] { bb[1] = y; }
            if x > bb[2] { bb[2] = x; }
            if y > bb[3] { bb[3] = y; }
            let is_nuc = sc.u32_b[idx] == cl;
            if is_nuc {
                nuc_mom[ou].add(xf, yf);
            }
            if is_classic_meas {
                let slot = if has_expansion {
                    (oi << 1) | u32::from(is_nuc)
                } else {
                    oi
                };
                if slot == run_slot {
                    run_len += 1;
                } else {
                    if run_slot != u32::MAX {
                        sc.classic_runs.push(ClassicRun {
                            x: run_x0,
                            y: y as u16,
                            len: run_len,
                            slot: run_slot,
                        });
                    }
                    run_slot = slot;
                    run_x0 = x as u16;
                    run_len = 1;
                }
            } else if do_meas {
                let mut flags = if is_nuc { 1u8 } else { 2u8 };
                if need_memb {
                    let on_edge = x == 0
                        || x + 1 == w
                        || y == 0
                        || y + 1 == h
                        || sc.u32_c[idx - 1] != cl
                        || sc.u32_c[idx + 1] != cl
                        || sc.u32_c[idx - w] != cl
                        || sc.u32_c[idx + w] != cl;
                    if on_edge {
                        flags |= 4;
                    }
                }
                sc.fg_pix.push(idx as u32);
                sc.fg_meta.push((oi, flags));
            }
        }
        if run_slot != u32::MAX {
            sc.classic_runs.push(ClassicRun {
                x: run_x0,
                y: y as u16,
                len: run_len,
                slot: run_slot,
            });
        }
    }

    // Stage 10: Zero-copy foreground-only multi-channel intensity stats (zero per-cell Vec allocs!)
    let n_ch = if do_meas { n_meas_channels } else { 0 };
    let mut classic_stats: Option<ClassicChannelStats> = None;
    let mut extended_stats: Option<ExtendedChannelStats> = None;
    if n_ch > 0 {
        match params.schema_mode {
            MeasurementSchemaMode::Classic => {
                let mut nuc = Vec::with_capacity(n_ch);
                let mut cell = Vec::with_capacity(n_ch);
                let mut cyto = Vec::with_capacity(n_ch);
                let n_slots = if has_expansion { n_owned * 2 } else { n_owned };
                let mut ch_both = vec![RunningStats::default(); n_slots];
                for c in 0..n_ch {
                    ch_both.fill(RunningStats::default());
                    accumulate_classic_runs(c, &sc.classic_runs, &mut ch_both);
                    if has_expansion {
                        let mut ch_nuc = if params.include_nuclei {
                            Vec::with_capacity(n_owned)
                        } else {
                            Vec::new()
                        };
                        let mut ch_cyto = Vec::with_capacity(n_owned);
                        let mut ch_cell = Vec::with_capacity(n_owned);
                        for ou in 0..n_owned {
                            let cy = ch_both[ou * 2];
                            let nu = ch_both[ou * 2 + 1];
                            if params.include_nuclei {
                                ch_nuc.push(nu);
                            }
                            ch_cyto.push(cy);
                            ch_cell.push(RunningStats::merge(nu, cy));
                        }
                        nuc.push(ch_nuc);
                        cell.push(ch_cell);
                        cyto.push(ch_cyto);
                    } else {
                        nuc.push(ch_both.clone());
                        cell.push(Vec::new());
                        cyto.push(Vec::new());
                    }
                }
                classic_stats = Some(ClassicChannelStats { nuc, cell, cyto });
            }
            MeasurementSchemaMode::Extended => {
                sc.ch_vals.resize(sc.fg_pix.len(), 0.0);
                // Precompute flat CSR offsets ONCE across all channels (0 per-cell Vec allocs!)
                let need_nuc = params.include_nuclei || !has_expansion;
                let mut nuc_cnt = vec![0u32; n_owned];
                let mut cyto_cnt = vec![0u32; n_owned];
                let mut memb_cnt = vec![0u32; n_owned];
                let mut cell_cnt = vec![0u32; n_owned];
                for &(oi, flags) in &sc.fg_meta {
                    let ou = oi as usize;
                    if need_nuc && (flags & 1) != 0 { nuc_cnt[ou] += 1; }
                    if has_expansion {
                        cell_cnt[ou] += 1;
                        if (flags & 2) != 0 { cyto_cnt[ou] += 1; }
                        if (flags & 4) != 0 { memb_cnt[ou] += 1; }
                    }
                }
                let (nuc_off, nuc_tot) = prefix_offsets(&nuc_cnt);
                let (cyto_off, cyto_tot) = prefix_offsets(&cyto_cnt);
                let (memb_off, memb_tot) = prefix_offsets(&memb_cnt);
                let (cell_off, cell_tot) = prefix_offsets(&cell_cnt);

                let mut nuc_buf = vec![0.0f32; nuc_tot];
                let mut cyto_buf = vec![0.0f32; cyto_tot];
                let mut memb_buf = vec![0.0f32; memb_tot];
                let mut cell_buf = vec![0.0f32; cell_tot];
                let mut nuc_cur = vec![0usize; n_owned];
                let mut cyto_cur = vec![0usize; n_owned];
                let mut memb_cur = vec![0usize; n_owned];
                let mut cell_cur = vec![0usize; n_owned];

                let mut nuc_out = Vec::with_capacity(n_ch);
                let mut cyto_out = Vec::with_capacity(n_ch);
                let mut memb_out = Vec::with_capacity(n_ch);
                let mut cell_out = Vec::with_capacity(n_ch);

                for c in 0..n_ch {
                    sample_channel(c, &sc.fg_pix, &mut sc.ch_vals);
                    if need_nuc { nuc_cur.copy_from_slice(&nuc_off[..n_owned]); }
                    if has_expansion {
                        cyto_cur.copy_from_slice(&cyto_off[..n_owned]);
                        memb_cur.copy_from_slice(&memb_off[..n_owned]);
                        cell_cur.copy_from_slice(&cell_off[..n_owned]);
                    }
                    for (&v, &(oi, flags)) in sc.ch_vals.iter().zip(sc.fg_meta.iter()) {
                        let ou = oi as usize;
                        if need_nuc && (flags & 1) != 0 {
                            let p = nuc_cur[ou];
                            nuc_buf[p] = v;
                            nuc_cur[ou] = p + 1;
                        }
                        if has_expansion {
                            let pc = cell_cur[ou];
                            cell_buf[pc] = v;
                            cell_cur[ou] = pc + 1;
                            if (flags & 2) != 0 {
                                let p = cyto_cur[ou];
                                cyto_buf[p] = v;
                                cyto_cur[ou] = p + 1;
                            }
                            if (flags & 4) != 0 {
                                let p = memb_cur[ou];
                                memb_buf[p] = v;
                                memb_cur[ou] = p + 1;
                            }
                        }
                    }
                    nuc_out.push(if need_nuc {
                        (0..n_owned)
                            .map(|ou| summarize_vals(&mut nuc_buf[nuc_off[ou]..nuc_off[ou + 1]]))
                            .collect()
                    } else {
                        Vec::new()
                    });
                    cyto_out.push(if has_expansion {
                        (0..n_owned)
                            .map(|ou| summarize_vals(&mut cyto_buf[cyto_off[ou]..cyto_off[ou + 1]]))
                            .collect()
                    } else {
                        Vec::new()
                    });
                    memb_out.push(if has_expansion {
                        (0..n_owned)
                            .map(|ou| summarize_vals(&mut memb_buf[memb_off[ou]..memb_off[ou + 1]]))
                            .collect()
                    } else {
                        Vec::new()
                    });
                    cell_out.push(if has_expansion {
                        (0..n_owned)
                            .map(|ou| summarize_vals(&mut cell_buf[cell_off[ou]..cell_off[ou + 1]]))
                            .collect()
                    } else {
                        Vec::new()
                    });
                }
                extended_stats = Some(ExtendedChannelStats {
                    nuc: nuc_out,
                    cyto: cyto_out,
                    memb: memb_out,
                    cell: cell_out,
                });
            }
        }
    }

    // Extract contours + shape stats using reusable `sc.contour` (zero per-cell scratch allocs!)
    let ds = params.downsample as f32;
    let ox = origin_x as f32;
    let oy = origin_y as f32;
    let px_um = if params.pixel_size_um > 0.0 { params.pixel_size_um } else { 1.0 };
    let px_um2 = px_um * px_um;
    let simp_eps = (params.downsample.sqrt() * 0.5) as f32;

    let mut nuc_ring_buf: Vec<[f32; 2]> = Vec::with_capacity(64);
    let mut cell_ring_buf: Vec<[f32; 2]> = Vec::with_capacity(64);
    let mut out = Vec::with_capacity(n_owned);

    for ou in 0..n_owned {
        let lbl = owned_ids[ou];
        if cell_mom[ou].count == 0 {
            continue;
        }
        let nbb = nuc_bbox[lbl as usize];
        let cbb = cell_bbox[ou];

        trace_label_outer_ring_into(&sc.u32_b, w, lbl, nbb, &mut sc.contour, &mut nuc_ring_buf);
        if nuc_ring_buf.len() < 3 {
            continue;
        }
        if params.smooth_boundaries {
            smooth_and_simplify_in_place(&mut nuc_ring_buf, simp_eps, &mut sc.contour);
        }

        if has_expansion {
            trace_label_outer_ring_into(&sc.u32_c, w, lbl, cbb, &mut sc.contour, &mut cell_ring_buf);
            if cell_ring_buf.len() < 3 {
                cell_ring_buf.clear();
                cell_ring_buf.extend_from_slice(&nuc_ring_buf);
            } else if params.smooth_boundaries {
                smooth_and_simplify_in_place(&mut cell_ring_buf, simp_eps, &mut sc.contour);
            }
        } else {
            cell_ring_buf.clear();
            cell_ring_buf.extend_from_slice(&nuc_ring_buf);
        }

        let nuc_shape = compute_ring_shape(&nuc_ring_buf, &nuc_mom[ou], px_um, px_um2, &mut sc.contour);
        let cell_shape = if has_expansion {
            compute_ring_shape(&cell_ring_buf, &cell_mom[ou], px_um, px_um2, &mut sc.contour)
        } else {
            nuc_shape
        };

        let mut cell_verts = Vec::with_capacity(cell_ring_buf.len() * 2);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &[lx, ly] in &cell_ring_buf {
            let sx = (ox + lx) * ds;
            let sy = (oy + ly) * ds;
            cell_verts.push(sx);
            cell_verts.push(sy);
            if sx < min_x { min_x = sx; }
            if sy < min_y { min_y = sy; }
            if sx > max_x { max_x = sx; }
            if sy > max_y { max_y = sy; }
        }
        let nuc_verts = if has_expansion && params.include_nuclei {
            let mut nv = Vec::with_capacity(nuc_ring_buf.len() * 2);
            for &[lx, ly] in &nuc_ring_buf {
                nv.push((ox + lx) * ds);
                nv.push((oy + ly) * ds);
            }
            nv
        } else {
            Vec::new()
        };

        let cx_full = (ox + (cell_mom[ou].sx / cell_mom[ou].count as f64) as f32) * ds;
        let cy_full = (oy + (cell_mom[ou].sy / cell_mom[ou].count as f64) as f32) * ds;
        let area_full_px = (cell_shape.area_raw_px * (params.downsample * params.downsample)) as f32;
        let perim_full_px = (cell_shape.perim_raw_px * params.downsample) as f32;

        let mut meas_vec = Vec::new();
        if params.make_measurements {
            match params.schema_mode {
                MeasurementSchemaMode::Classic => {
                    let st = classic_stats.as_ref();
                    meas_vec.reserve(13 + n_ch * 14);
                    if params.include_nuclei || !has_expansion {
                        meas_vec.push(nuc_shape.area_cal as f32);
                        meas_vec.push(nuc_shape.perim_cal as f32);
                        meas_vec.push(nuc_shape.circularity as f32);
                        meas_vec.push(nuc_shape.max_caliper as f32);
                        meas_vec.push(nuc_shape.min_caliper as f32);
                        meas_vec.push(nuc_shape.eccentricity as f32);
                        if let Some(st) = st {
                            for c in 0..n_ch {
                                let s = &st.nuc[c][ou];
                                meas_vec.push(s.mean());
                                meas_vec.push(s.sum as f32);
                                meas_vec.push(s.std_dev());
                                meas_vec.push(s.max_val());
                                meas_vec.push(s.min_val());
                                meas_vec.push(s.range());
                            }
                        }
                    }
                    if has_expansion {
                        meas_vec.push(cell_shape.area_cal as f32);
                        meas_vec.push(cell_shape.perim_cal as f32);
                        meas_vec.push(cell_shape.circularity as f32);
                        meas_vec.push(cell_shape.max_caliper as f32);
                        meas_vec.push(cell_shape.min_caliper as f32);
                        meas_vec.push(cell_shape.eccentricity as f32);
                        if let Some(st) = st {
                            for c in 0..n_ch {
                                let s = &st.cell[c][ou];
                                meas_vec.push(s.mean());
                                meas_vec.push(s.std_dev());
                                meas_vec.push(s.max_val());
                                meas_vec.push(s.min_val());
                            }
                            for c in 0..n_ch {
                                let s = &st.cyto[c][ou];
                                meas_vec.push(s.mean());
                                meas_vec.push(s.std_dev());
                                meas_vec.push(s.max_val());
                                meas_vec.push(s.min_val());
                            }
                        }
                        if params.include_nuclei {
                            let ratio = if cell_shape.area_raw_px > 0.0 {
                                (nuc_shape.area_raw_px / cell_shape.area_raw_px).min(1.0)
                            } else {
                                f64::NAN
                            };
                            meas_vec.push(ratio as f32);
                        }
                    }
                }
                MeasurementSchemaMode::Extended => {
                    let st = extended_stats.as_ref();
                    meas_vec.reserve(13 + n_ch * 20);
                    if params.include_nuclei || !has_expansion {
                        meas_vec.push(nuc_shape.area_cal as f32);
                        meas_vec.push(nuc_shape.perim_cal as f32);
                        meas_vec.push(nuc_shape.circularity as f32);
                        meas_vec.push(nuc_shape.solidity as f32);
                        meas_vec.push(nuc_shape.max_caliper as f32);
                        meas_vec.push(nuc_shape.min_caliper as f32);
                    }
                    if has_expansion {
                        meas_vec.push(cell_shape.area_cal as f32);
                        meas_vec.push(cell_shape.perim_cal as f32);
                        meas_vec.push(cell_shape.circularity as f32);
                        meas_vec.push(cell_shape.solidity as f32);
                        meas_vec.push(cell_shape.max_caliper as f32);
                        meas_vec.push(cell_shape.min_caliper as f32);
                        if params.include_nuclei {
                            let ratio = if cell_shape.area_raw_px > 0.0 {
                                (nuc_shape.area_raw_px / cell_shape.area_raw_px).min(1.0)
                            } else {
                                f64::NAN
                            };
                            meas_vec.push(ratio as f32);
                        }
                    }
                    if let Some(st) = st {
                        for c in 0..n_ch {
                            if params.include_nuclei || !has_expansion {
                                meas_vec.extend_from_slice(&st.nuc[c][ou]);
                            }
                            if has_expansion {
                                meas_vec.extend_from_slice(&st.cyto[c][ou]);
                                meas_vec.extend_from_slice(&st.memb[c][ou]);
                                meas_vec.extend_from_slice(&st.cell[c][ou]);
                            }
                        }
                    }
                }
            }
        }

        out.push(DetectedCell {
            cell_verts,
            nuc_verts,
            bbox: [min_x, min_y, max_x, max_y],
            centroid: [cx_full, cy_full],
            area_px: area_full_px,
            perimeter_px: perim_full_px,
            is_cell: has_expansion && params.include_nuclei,
            measurements: meas_vec,
        });
    }

    out
}

fn prefix_offsets(counts: &[u32]) -> (Vec<usize>, usize) {
    let mut off = Vec::with_capacity(counts.len() + 1);
    let mut cur = 0usize;
    for &c in counts {
        off.push(cur);
        cur += c as usize;
    }
    off.push(cur);
    (off, cur)
}

/// Exact 3-cycle reciprocal unsigned divider for 2D tile coordinates (`idx / w`, `idx % w`).
/// For every `n <= u32::MAX` and `2 <= d <= u32::MAX`, `m = ceil(2^64 / d)` satisfies
/// `((n as u128 * m as u128) >> 64) == n / d` with zero rounding error (since `n * (d - 1) < 2^64`).
#[derive(Clone, Copy)]
struct FastDiv {
    d: usize,
    m: u64,
}

impl FastDiv {
    #[inline(always)]
    fn new(d: usize) -> Self {
        debug_assert!(d >= 1 && d <= u32::MAX as usize);
        let m = if d <= 1 {
            0
        } else {
            (((1u128 << 64) + (d as u128) - 1) / (d as u128)) as u64
        };
        Self { d, m }
    }

    #[inline(always)]
    fn div_rem(&self, n: usize) -> (usize, usize) {
        if self.m == 0 {
            return (n, 0);
        }
        if n <= u32::MAX as usize {
            let q = (((n as u32 as u128) * (self.m as u128)) >> 64) as usize;
            (q, n - q * self.d)
        } else {
            (n / self.d, n % self.d)
        }
    }
}

// ============================================================================
// Fast Background Estimation (2× Smooth Pool for Large Radii + van Herk)
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn estimate_background_fast_into(
    src: &[f32],
    bg_out: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    by_reconstruction: bool,
    in_queue: &mut Vec<u8>,
    queue: &mut Vec<u32>,
    bg_ds: &mut Vec<f32>,
    bg_tmp: &mut Vec<f32>,
    bg_buf: &mut Vec<f32>,
    line_in: &mut Vec<f32>,
    line_out: &mut Vec<f32>,
    pre: &mut Vec<f32>,
    suf: &mut Vec<f32>,
) {
    if r >= 6 && w >= 32 && h >= 32 {
        let w2 = w.div_ceil(2);
        let h2 = h.div_ceil(2);
        let n2 = w2 * h2;
        bg_ds.resize(n2, 0.0);
        for y2 in 0..h2 {
            let y0 = y2 * 2;
            let y1 = (y0 + 1).min(h - 1);
            let r0 = y0 * w;
            let r1 = y1 * w;
            let out_row = y2 * w2;
            for x2 in 0..w2 {
                let x0 = x2 * 2;
                let x1 = (x0 + 1).min(w - 1);
                bg_ds[out_row + x2] = src[r0 + x0]
                    .min(src[r0 + x1])
                    .min(src[r1 + x0])
                    .min(src[r1 + x1]);
            }
        }
        let r2 = (r / 2).max(2);
        octagonal_erode_f32_into(
            &bg_ds[..n2],
            bg_buf,
            bg_tmp,
            line_in,
            line_out,
            pre,
            suf,
            w2,
            h2,
            r2,
        );
        if by_reconstruction {
            morph_reconstruct_f32_inplace(&mut bg_buf[..n2], &bg_ds[..n2], w2, h2, true, in_queue, queue);
        } else {
            bg_ds[..n2].copy_from_slice(&bg_buf[..n2]);
            octagonal_dilate_f32_into(
                &bg_ds[..n2],
                bg_buf,
                bg_tmp,
                line_in,
                line_out,
                pre,
                suf,
                w2,
                h2,
                r2,
            );
        }
        let bg2 = &bg_buf[..n2];
        let max_y2 = (h2 - 1) as f32;
        for y in 0..h {
            let fy = ((y as f32 - 0.5) * 0.5).clamp(0.0, max_y2);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(h2 - 1);
            let wy = fy - y0 as f32;
            let wy0 = 1.0 - wy;
            let r0 = &bg2[y0 * w2..(y0 + 1) * w2];
            let r1 = &bg2[y1 * w2..(y1 + 1) * w2];
            let src_row = &src[y * w..(y + 1) * w];
            let out_row = &mut bg_out[y * w..(y + 1) * w];

            // Exact piecewise-linear 2× upsample of `fx = ((x - 0.5) * 0.5).clamp(0, w2 - 1)`:
            // x = 0 -> b[0]; for k in 0..w2-1: x = 2k+1 -> 0.75*b[k] + 0.25*b[k+1],
            // x = 2k+2 -> 0.25*b[k] + 0.75*b[k+1]; trailing even x = 2*w2-1 -> b[w2-1].
            let mut b0 = r0[0] * wy0 + r1[0] * wy;
            out_row[0] = b0.min(src_row[0]);
            for k in 0..(w2 - 1) {
                let b1 = r0[k + 1] * wy0 + r1[k + 1] * wy;
                let x_odd = k * 2 + 1;
                let x_even = x_odd + 1;
                out_row[x_odd] = (0.75 * b0 + 0.25 * b1).min(src_row[x_odd]);
                out_row[x_even] = (0.25 * b0 + 0.75 * b1).min(src_row[x_even]);
                b0 = b1;
            }
            if w == w2 * 2 {
                out_row[w - 1] = b0.min(src_row[w - 1]);
            }
        }
        return;
    }

    let n = w * h;
    octagonal_erode_f32_into(src, bg_buf, bg_tmp, line_in, line_out, pre, suf, w, h, r);
    if by_reconstruction {
        morph_reconstruct_f32_inplace(&mut bg_buf[..n], src, w, h, true, in_queue, queue);
    } else {
        bg_ds.resize(n, 0.0);
        bg_ds[..n].copy_from_slice(&bg_buf[..n]);
        octagonal_dilate_f32_into(&bg_ds[..n], bg_buf, bg_tmp, line_in, line_out, pre, suf, w, h, r);
    }
    bg_out[..n].copy_from_slice(&bg_buf[..n]);
}

fn sliding_min_1d(src: &[f32], dst: &mut [f32], r: usize, prefix: &mut [f32], suffix: &mut [f32]) {
    let n = src.len();
    if n == 0 || r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let k = 2 * r + 1;
    let mut b = 0;
    while b < n {
        let end = (b + k).min(n);
        let mut v = src[b];
        prefix[b] = v;
        for i in (b + 1)..end {
            let s = src[i];
            if s < v { v = s; }
            prefix[i] = v;
        }
        let mut v = src[end - 1];
        suffix[end - 1] = v;
        for i in (b..end - 1).rev() {
            let s = src[i];
            if s < v { v = s; }
            suffix[i] = v;
        }
        b = end;
    }
    let last = n - 1;
    let last_block_start = (last / k) * k;
    let left_end = r.min(n);
    let mid_end = n.saturating_sub(r).max(left_end);
    for i in 0..left_end {
        dst[i] = prefix[(i + r).min(last)];
    }
    for i in left_end..mid_end {
        dst[i] = suffix[i - r].min(prefix[i + r]);
    }
    for i in mid_end..n {
        let lo = i - r;
        dst[i] = if lo >= last_block_start {
            suffix[lo]
        } else {
            suffix[lo].min(prefix[last])
        };
    }
}

fn sliding_max_1d(src: &[f32], dst: &mut [f32], r: usize, prefix: &mut [f32], suffix: &mut [f32]) {
    let n = src.len();
    if n == 0 || r == 0 {
        dst.copy_from_slice(src);
        return;
    }
    let k = 2 * r + 1;
    let mut b = 0;
    while b < n {
        let end = (b + k).min(n);
        let mut v = src[b];
        prefix[b] = v;
        for i in (b + 1)..end {
            let s = src[i];
            if s > v { v = s; }
            prefix[i] = v;
        }
        let mut v = src[end - 1];
        suffix[end - 1] = v;
        for i in (b..end - 1).rev() {
            let s = src[i];
            if s > v { v = s; }
            suffix[i] = v;
        }
        b = end;
    }
    let last = n - 1;
    let last_block_start = (last / k) * k;
    let left_end = r.min(n);
    let mid_end = n.saturating_sub(r).max(left_end);
    for i in 0..left_end {
        dst[i] = prefix[(i + r).min(last)];
    }
    for i in left_end..mid_end {
        dst[i] = suffix[i - r].max(prefix[i + r]);
    }
    for i in mid_end..n {
        let lo = i - r;
        dst[i] = if lo >= last_block_start {
            suffix[lo]
        } else {
            suffix[lo].max(prefix[last])
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn octagonal_erode_f32_into(
    src: &[f32],
    out: &mut Vec<f32>,
    tmp: &mut Vec<f32>,
    line_in: &mut Vec<f32>,
    line_out: &mut Vec<f32>,
    pre: &mut Vec<f32>,
    suf: &mut Vec<f32>,
    w: usize,
    h: usize,
    r: usize,
) {
    let n = w * h;
    out.resize(n, 0.0);
    if r == 0 {
        out[..n].copy_from_slice(&src[..n]);
        return;
    }
    let r_diag = ((r as f64) * 0.4142).round() as usize;
    let r_hv = r.saturating_sub(r_diag).max(1);
    tmp.resize(n, 0.0);
    let max_dim = w.max(h);
    line_in.resize(max_dim, 0.0);
    line_out.resize(max_dim, 0.0);
    pre.resize(max_dim, 0.0);
    suf.resize(max_dim, 0.0);

    for y in 0..h {
        let row = y * w;
        sliding_min_1d(&src[row..row + w], &mut tmp[row..row + w], r_hv, &mut pre[..w], &mut suf[..w]);
    }
    for x in 0..w {
        for y in 0..h { line_in[y] = tmp[y * w + x]; }
        sliding_min_1d(&line_in[..h], &mut line_out[..h], r_hv, &mut pre[..h], &mut suf[..h]);
        for y in 0..h { out[y * w + x] = line_out[y]; }
    }
    if r_diag == 0 {
        return;
    }
    for start_x in 0..w {
        let len = (w - start_x).min(h);
        for i in 0..len { line_in[i] = out[i * w + (start_x + i)]; }
        sliding_min_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { tmp[i * w + (start_x + i)] = line_out[i]; }
    }
    for start_y in 1..h {
        let len = w.min(h - start_y);
        for i in 0..len { line_in[i] = out[(start_y + i) * w + i]; }
        sliding_min_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { tmp[(start_y + i) * w + i] = line_out[i]; }
    }
    for start_x in 0..w {
        let len = (start_x + 1).min(h);
        for i in 0..len { line_in[i] = tmp[i * w + (start_x - i)]; }
        sliding_min_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { out[i * w + (start_x - i)] = line_out[i]; }
    }
    for start_y in 1..h {
        let len = w.min(h - start_y);
        for i in 0..len { line_in[i] = tmp[(start_y + i) * w + (w - 1 - i)]; }
        sliding_min_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { out[(start_y + i) * w + (w - 1 - i)] = line_out[i]; }
    }
}

#[allow(clippy::too_many_arguments)]
fn octagonal_dilate_f32_into(
    src: &[f32],
    out: &mut Vec<f32>,
    tmp: &mut Vec<f32>,
    line_in: &mut Vec<f32>,
    line_out: &mut Vec<f32>,
    pre: &mut Vec<f32>,
    suf: &mut Vec<f32>,
    w: usize,
    h: usize,
    r: usize,
) {
    let n = w * h;
    out.resize(n, 0.0);
    if r == 0 {
        out[..n].copy_from_slice(&src[..n]);
        return;
    }
    let r_diag = ((r as f64) * 0.4142).round() as usize;
    let r_hv = r.saturating_sub(r_diag).max(1);
    tmp.resize(n, 0.0);
    let max_dim = w.max(h);
    line_in.resize(max_dim, 0.0);
    line_out.resize(max_dim, 0.0);
    pre.resize(max_dim, 0.0);
    suf.resize(max_dim, 0.0);

    for y in 0..h {
        let row = y * w;
        sliding_max_1d(&src[row..row + w], &mut tmp[row..row + w], r_hv, &mut pre[..w], &mut suf[..w]);
    }
    for x in 0..w {
        for y in 0..h { line_in[y] = tmp[y * w + x]; }
        sliding_max_1d(&line_in[..h], &mut line_out[..h], r_hv, &mut pre[..h], &mut suf[..h]);
        for y in 0..h { out[y * w + x] = line_out[y]; }
    }
    if r_diag == 0 {
        return;
    }
    for start_x in 0..w {
        let len = (w - start_x).min(h);
        for i in 0..len { line_in[i] = out[i * w + (start_x + i)]; }
        sliding_max_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { tmp[i * w + (start_x + i)] = line_out[i]; }
    }
    for start_y in 1..h {
        let len = w.min(h - start_y);
        for i in 0..len { line_in[i] = out[(start_y + i) * w + i]; }
        sliding_max_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { tmp[(start_y + i) * w + i] = line_out[i]; }
    }
    for start_x in 0..w {
        let len = (start_x + 1).min(h);
        for i in 0..len { line_in[i] = tmp[i * w + (start_x - i)]; }
        sliding_max_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { out[i * w + (start_x - i)] = line_out[i]; }
    }
    for start_y in 1..h {
        let len = w.min(h - start_y);
        for i in 0..len { line_in[i] = tmp[(start_y + i) * w + (w - 1 - i)]; }
        sliding_max_1d(&line_in[..len], &mut line_out[..len], r_diag, &mut pre[..len], &mut suf[..len]);
        for i in 0..len { out[(start_y + i) * w + (w - 1 - i)] = line_out[i]; }
    }
}

fn median_filter_f32_into(src: &[f32], out: &mut [f32], w: usize, h: usize, r: usize) {
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    let r2 = (r * r) as isize;
    for dy in -(r as isize)..=(r as isize) {
        for dx in -(r as isize)..=(r as isize) {
            if dx * dx + dy * dy <= r2 {
                offsets.push((dx, dy));
            }
        }
    }
    let mut buf = vec![0.0f32; offsets.len()];
    let mid = offsets.len() / 2;
    let wi = w as isize - 1;
    let hi = h as isize - 1;
    for y in 0..h {
        for x in 0..w {
            for (k, &(dx, dy)) in offsets.iter().enumerate() {
                let sx = (x as isize + dx).clamp(0, wi) as usize;
                let sy = (y as isize + dy).clamp(0, hi) as usize;
                buf[k] = src[sy * w + sx];
            }
            buf.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
            out[y * w + x] = buf[mid];
        }
    }
}

fn morph_reconstruct_f32_inplace(
    marker: &mut [f32],
    mask: &[f32],
    w: usize,
    h: usize,
    c8: bool,
    in_queue: &mut Vec<u8>,
    queue: &mut Vec<u32>,
) {
    let n_pix = w * h;
    for i in 0..n_pix {
        if marker[i] > mask[i] {
            marker[i] = mask[i];
        }
    }
    // Two sequential raster/anti-raster passes resolve 98%+ of concave ridges in L1 cache before
    // falling back to the FIFO queue, avoiding random-access FIFO cascades on continuous `f32` images.
    for pass in 0..2 {
        for y in 0..h {
            let row = y * w;
            if c8 {
                for x in 0..w {
                    let idx = row + x;
                    let mk = mask[idx];
                    if mk <= 0.0 && marker[idx] <= 0.0 {
                        continue;
                    }
                    let mut m = marker[idx];
                    if x > 0 { m = m.max(marker[idx - 1]); }
                    if y > 0 {
                        let up = idx - w;
                        m = m.max(marker[up]);
                        if x > 0 { m = m.max(marker[up - 1]); }
                        if x + 1 < w { m = m.max(marker[up + 1]); }
                    }
                    marker[idx] = m.min(mk);
                }
            } else {
                for x in 0..w {
                    let idx = row + x;
                    let mk = mask[idx];
                    if mk <= 0.0 && marker[idx] <= 0.0 {
                        continue;
                    }
                    let mut m = marker[idx];
                    if x > 0 { m = m.max(marker[idx - 1]); }
                    if y > 0 { m = m.max(marker[idx - w]); }
                    marker[idx] = m.min(mk);
                }
            }
        }

        if pass == 0 {
            let mut changed = false;
            for y in (0..h).rev() {
                let row = y * w;
                if c8 {
                    for x in (0..w).rev() {
                        let idx = row + x;
                        let mk = mask[idx];
                        if mk <= 0.0 && marker[idx] <= 0.0 {
                            continue;
                        }
                        let old = marker[idx];
                        let mut m = old;
                        if x + 1 < w { m = m.max(marker[idx + 1]); }
                        if y + 1 < h {
                            let dn = idx + w;
                            m = m.max(marker[dn]);
                            if x > 0 { m = m.max(marker[dn - 1]); }
                            if x + 1 < w { m = m.max(marker[dn + 1]); }
                        }
                        let val = m.min(mk);
                        if val > old {
                            marker[idx] = val;
                            changed = true;
                        }
                    }
                } else {
                    for x in (0..w).rev() {
                        let idx = row + x;
                        let mk = mask[idx];
                        if mk <= 0.0 && marker[idx] <= 0.0 {
                            continue;
                        }
                        let old = marker[idx];
                        let mut m = old;
                        if x + 1 < w { m = m.max(marker[idx + 1]); }
                        if y + 1 < h { m = m.max(marker[idx + w]); }
                        let val = m.min(mk);
                        if val > old {
                            marker[idx] = val;
                            changed = true;
                        }
                    }
                }
            }
            if !changed {
                return;
            }
            continue;
        }

        in_queue.resize(n_pix, 0);
        in_queue[..n_pix].fill(0);
        queue.clear();

        for y in (0..h).rev() {
            let row = y * w;
            for x in (0..w).rev() {
                let idx = row + x;
                let mk = mask[idx];
                if mk <= 0.0 && marker[idx] <= 0.0 {
                    continue;
                }
                let mut m = marker[idx];
                if x + 1 < w { m = m.max(marker[idx + 1]); }
                if y + 1 < h {
                    let dn = idx + w;
                    m = m.max(marker[dn]);
                    if c8 {
                        if x > 0 { m = m.max(marker[dn - 1]); }
                        if x + 1 < w { m = m.max(marker[dn + 1]); }
                    }
                }
                let val = m.min(mk);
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
                    queue.push(idx as u32);
                }
            }
        }
    }

    let fdiv = FastDiv::new(w);
    let mut head = 0usize;
    while head < queue.len() {
        let idx = queue[head] as usize;
        head += 1;
        in_queue[idx] = 0;
        let (y, x) = fdiv.div_rem(idx);
        let val = marker[idx];
        let mut try_nb = |nb: usize| {
            let mk = mask[nb];
            if marker[nb] < val && marker[nb] < mk {
                marker[nb] = val.min(mk);
                if in_queue[nb] == 0 {
                    in_queue[nb] = 1;
                    queue.push(nb as u32);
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
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gaussian_blur_f32_avx2(
    src: &[f32],
    tmp: &mut [f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    half_k: &[f32; 64],
    r: usize,
) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    let wi = w - 1;
    let k0 = half_k[0];
    let k0_v = _mm256_set1_ps(k0);
    for y in 0..h {
        let in_row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        let left_end = r.min(w);
        for x in 0..left_end {
            let mut acc = in_row[x] * k0;
            for k in 1..=r {
                acc += (in_row[x.saturating_sub(k)] + in_row[(x + k).min(wi)]) * half_k[k];
            }
            out_row[x] = acc;
        }
        if w > r * 2 {
            let right_start = w - r;
            let in_ptr = in_row.as_ptr();
            let out_ptr = out_row.as_mut_ptr();
            let mut x = left_end;
            while x + 8 <= right_start {
                unsafe {
                    let mut acc = _mm256_mul_ps(_mm256_loadu_ps(in_ptr.add(x)), k0_v);
                    for k in 1..=r {
                        let s = _mm256_add_ps(
                            _mm256_loadu_ps(in_ptr.add(x - k)),
                            _mm256_loadu_ps(in_ptr.add(x + k)),
                        );
                        acc = _mm256_fmadd_ps(s, _mm256_set1_ps(half_k[k]), acc);
                    }
                    _mm256_storeu_ps(out_ptr.add(x), acc);
                }
                x += 8;
            }
            while x < right_start {
                let mut acc = unsafe { *in_row.get_unchecked(x) } * k0;
                for k in 1..=r {
                    let s = unsafe { *in_row.get_unchecked(x - k) + *in_row.get_unchecked(x + k) };
                    acc += s * half_k[k];
                }
                out_row[x] = acc;
                x += 1;
            }
            for x in right_start..w {
                let mut acc = in_row[x] * k0;
                for k in 1..=r {
                    acc += (in_row[x.saturating_sub(k)] + in_row[(x + k).min(wi)]) * half_k[k];
                }
                out_row[x] = acc;
            }
        } else {
            for x in left_end..w {
                let mut acc = in_row[x] * k0;
                for k in 1..=r {
                    acc += (in_row[x.saturating_sub(k)] + in_row[(x + k).min(wi)]) * half_k[k];
                }
                out_row[x] = acc;
            }
        }
    }

    let hi = h - 1;
    let mut up_ptrs = [std::ptr::null::<f32>(); 64];
    let mut dn_ptrs = [std::ptr::null::<f32>(); 64];
    let mut wt_vecs = [_mm256_set1_ps(0.0); 64];
    for k in 1..=r {
        wt_vecs[k] = _mm256_set1_ps(half_k[k]);
    }
    for y in 0..h {
        let out_row = &mut dst[y * w..(y + 1) * w];
        let c_row = &tmp[y * w..(y + 1) * w];
        let out_ptr = out_row.as_mut_ptr();
        let c_ptr = c_row.as_ptr();
        for k in 1..=r {
            up_ptrs[k] = tmp[y.saturating_sub(k) * w..].as_ptr();
            dn_ptrs[k] = tmp[(y + k).min(hi) * w..].as_ptr();
        }
        let mut x = 0usize;
        while x + 8 <= w {
            unsafe {
                let mut acc = _mm256_mul_ps(_mm256_loadu_ps(c_ptr.add(x)), k0_v);
                for k in 1..=r {
                    let s = _mm256_add_ps(
                        _mm256_loadu_ps(up_ptrs[k].add(x)),
                        _mm256_loadu_ps(dn_ptrs[k].add(x)),
                    );
                    acc = _mm256_fmadd_ps(s, wt_vecs[k], acc);
                }
                _mm256_storeu_ps(out_ptr.add(x), acc);
            }
            x += 8;
        }
        while x < w {
            let mut acc = c_row[x] * k0;
            for k in 1..=r {
                unsafe {
                    acc += (*up_ptrs[k].add(x) + *dn_ptrs[k].add(x)) * half_k[k];
                }
            }
            out_row[x] = acc;
            x += 1;
        }
    }
}

fn gaussian_blur_f32_into(src: &[f32], tmp: &mut [f32], dst: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.0 {
        dst[..w * h].copy_from_slice(&src[..w * h]);
        return;
    }
    let radius = (sigma * 2.5).ceil().max(1.0) as usize;
    let mut half_k = [0.0f32; 64];
    let r = radius.min(63);
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 1.0f32;
    half_k[0] = 1.0;
    for k in 1..=r {
        let v = (-(k as f32 * k as f32) * inv_2s2).exp();
        half_k[k] = v;
        sum += 2.0 * v;
    }
    let inv_sum = 1.0 / sum;
    for k in 0..=r {
        half_k[k] *= inv_sum;
    }

    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA verified at runtime above; all slices have length >= w * h.
        unsafe {
            gaussian_blur_f32_avx2(src, tmp, dst, w, h, &half_k, r);
        }
        return;
    }

    let wi = w - 1;
    let k0 = half_k[0];
    for y in 0..h {
        let in_row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        let left_end = r.min(w);
        for x in 0..left_end {
            let mut acc = in_row[x] * k0;
            for k in 1..=r {
                acc += (in_row[x.saturating_sub(k)] + in_row[(x + k).min(wi)]) * half_k[k];
            }
            out_row[x] = acc;
        }
        if w > r * 2 {
            let right_start = w - r;
            for x in left_end..right_start {
                let mut acc = unsafe { *in_row.get_unchecked(x) } * k0;
                for k in 1..=r {
                    let s = unsafe { *in_row.get_unchecked(x - k) + *in_row.get_unchecked(x + k) };
                    acc += s * half_k[k];
                }
                out_row[x] = acc;
            }
            for x in right_start..w {
                let mut acc = in_row[x] * k0;
                for k in 1..=r {
                    acc += (in_row[x.saturating_sub(k)] + in_row[(x + k).min(wi)]) * half_k[k];
                }
                out_row[x] = acc;
            }
        } else {
            for x in left_end..w {
                let mut acc = in_row[x] * k0;
                for k in 1..=r {
                    acc += (in_row[x.saturating_sub(k)] + in_row[(x + k).min(wi)]) * half_k[k];
                }
                out_row[x] = acc;
            }
        }
    }

    let hi = h - 1;
    for y in 0..h {
        let out_row = &mut dst[y * w..(y + 1) * w];
        let c_row = &tmp[y * w..(y + 1) * w];
        for x in 0..w {
            out_row[x] = c_row[x] * k0;
        }
        for k in 1..=r {
            let wt = half_k[k];
            let r_up = &tmp[y.saturating_sub(k) * w..(y.saturating_sub(k) + 1) * w];
            let r_dn = &tmp[(y + k).min(hi) * w..((y + k).min(hi) + 1) * w];
            for x in 0..w {
                out_row[x] += (r_up[x] + r_dn[x]) * wt;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn gaussian_blur_sigma1_avx2(src: &[f32], tmp: &mut [f32], dst: &mut [f32], w: usize, h: usize) {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_fmadd_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_set1_ps, _mm256_storeu_ps};
    const K0: f32 = 0.40261996;
    const K1: f32 = 0.24420135;
    const K2: f32 = 0.05448868;
    let k0_v = _mm256_set1_ps(K0);
    let k1_v = _mm256_set1_ps(K1);
    let k2_v = _mm256_set1_ps(K2);
    let wi = w - 1;
    for y in 0..h {
        let r = &src[y * w..(y + 1) * w];
        let o = &mut tmp[y * w..(y + 1) * w];
        for x in 0..2.min(w) {
            o[x] = r[x] * K0
                + (r[x.saturating_sub(1)] + r[(x + 1).min(wi)]) * K1
                + (r[x.saturating_sub(2)] + r[(x + 2).min(wi)]) * K2;
        }
        if w > 4 {
            let r_ptr = r.as_ptr();
            let o_ptr = o.as_mut_ptr();
            let end = w - 2;
            let mut x = 2usize;
            while x + 8 <= end {
                unsafe {
                    let s0 = _mm256_mul_ps(_mm256_loadu_ps(r_ptr.add(x)), k0_v);
                    let s1 = _mm256_add_ps(_mm256_loadu_ps(r_ptr.add(x - 1)), _mm256_loadu_ps(r_ptr.add(x + 1)));
                    let s2 = _mm256_add_ps(_mm256_loadu_ps(r_ptr.add(x - 2)), _mm256_loadu_ps(r_ptr.add(x + 2)));
                    let acc = _mm256_fmadd_ps(s2, k2_v, _mm256_fmadd_ps(s1, k1_v, s0));
                    _mm256_storeu_ps(o_ptr.add(x), acc);
                }
                x += 8;
            }
            while x < end {
                o[x] = r[x] * K0 + (r[x - 1] + r[x + 1]) * K1 + (r[x - 2] + r[x + 2]) * K2;
                x += 1;
            }
            for x in end..w {
                o[x] = r[x] * K0
                    + (r[x.saturating_sub(1)] + r[(x + 1).min(wi)]) * K1
                    + (r[x.saturating_sub(2)] + r[(x + 2).min(wi)]) * K2;
            }
        } else {
            for x in 2.min(w)..w {
                o[x] = r[x] * K0
                    + (r[x.saturating_sub(1)] + r[(x + 1).min(wi)]) * K1
                    + (r[x.saturating_sub(2)] + r[(x + 2).min(wi)]) * K2;
            }
        }
    }
    let hi = h - 1;
    for y in 0..h {
        let o = &mut dst[y * w..(y + 1) * w];
        let r0 = &tmp[y * w..(y + 1) * w];
        let ru1 = &tmp[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let rd1 = &tmp[(y + 1).min(hi) * w..((y + 1).min(hi) + 1) * w];
        let ru2 = &tmp[y.saturating_sub(2) * w..(y.saturating_sub(2) + 1) * w];
        let rd2 = &tmp[(y + 2).min(hi) * w..((y + 2).min(hi) + 1) * w];
        let o_ptr = o.as_mut_ptr();
        let r0_ptr = r0.as_ptr();
        let ru1_ptr = ru1.as_ptr();
        let rd1_ptr = rd1.as_ptr();
        let ru2_ptr = ru2.as_ptr();
        let rd2_ptr = rd2.as_ptr();
        let mut x = 0usize;
        while x + 8 <= w {
            unsafe {
                let s0 = _mm256_mul_ps(_mm256_loadu_ps(r0_ptr.add(x)), k0_v);
                let s1 = _mm256_add_ps(_mm256_loadu_ps(ru1_ptr.add(x)), _mm256_loadu_ps(rd1_ptr.add(x)));
                let s2 = _mm256_add_ps(_mm256_loadu_ps(ru2_ptr.add(x)), _mm256_loadu_ps(rd2_ptr.add(x)));
                let acc = _mm256_fmadd_ps(s2, k2_v, _mm256_fmadd_ps(s1, k1_v, s0));
                _mm256_storeu_ps(o_ptr.add(x), acc);
            }
            x += 8;
        }
        while x < w {
            o[x] = r0[x] * K0 + (ru1[x] + rd1[x]) * K1 + (ru2[x] + rd2[x]) * K2;
            x += 1;
        }
    }
}

fn gaussian_blur_sigma1_into(src: &[f32], tmp: &mut [f32], dst: &mut [f32], w: usize, h: usize) {
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma") {
        // SAFETY: AVX2 + FMA verified at runtime above; all slices have length >= w * h.
        unsafe {
            gaussian_blur_sigma1_avx2(src, tmp, dst, w, h);
        }
        return;
    }
    const K0: f32 = 0.40261996;
    const K1: f32 = 0.24420135;
    const K2: f32 = 0.05448868;
    let wi = w - 1;
    for y in 0..h {
        let r = &src[y * w..(y + 1) * w];
        let o = &mut tmp[y * w..(y + 1) * w];
        for x in 0..2.min(w) {
            o[x] = r[x] * K0
                + (r[x.saturating_sub(1)] + r[(x + 1).min(wi)]) * K1
                + (r[x.saturating_sub(2)] + r[(x + 2).min(wi)]) * K2;
        }
        if w > 4 {
            for x in 2..(w - 2) {
                o[x] = r[x] * K0 + (r[x - 1] + r[x + 1]) * K1 + (r[x - 2] + r[x + 2]) * K2;
            }
            for x in (w - 2)..w {
                o[x] = r[x] * K0
                    + (r[x.saturating_sub(1)] + r[(x + 1).min(wi)]) * K1
                    + (r[x.saturating_sub(2)] + r[(x + 2).min(wi)]) * K2;
            }
        } else {
            for x in 2.min(w)..w {
                o[x] = r[x] * K0
                    + (r[x.saturating_sub(1)] + r[(x + 1).min(wi)]) * K1
                    + (r[x.saturating_sub(2)] + r[(x + 2).min(wi)]) * K2;
            }
        }
    }
    let hi = h - 1;
    for y in 0..h {
        let o = &mut dst[y * w..(y + 1) * w];
        let r0 = &tmp[y * w..(y + 1) * w];
        let ru1 = &tmp[y.saturating_sub(1) * w..(y.saturating_sub(1) + 1) * w];
        let rd1 = &tmp[(y + 1).min(hi) * w..((y + 1).min(hi) + 1) * w];
        let ru2 = &tmp[y.saturating_sub(2) * w..(y.saturating_sub(2) + 1) * w];
        let rd2 = &tmp[(y + 2).min(hi) * w..((y + 2).min(hi) + 1) * w];
        for x in 0..w {
            o[x] = r0[x] * K0 + (ru1[x] + rd1[x]) * K1 + (ru2[x] + rd2[x]) * K2;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn find_regional_maxima_pos_into(
    img: &[f32],
    marker: &mut Vec<f32>,
    out: &mut Vec<u8>,
    in_queue: &mut Vec<u8>,
    queue: &mut Vec<u32>,
    w: usize,
    h: usize,
    h_tol: f32,
) {
    let n = w * h;
    marker.resize(n, 0.0);
    for i in 0..n {
        let v = img[i];
        marker[i] = if v > h_tol { v - h_tol } else { 0.0 };
    }
    morph_reconstruct_f32_inplace(marker, img, w, h, false, in_queue, queue);
    out.resize(n, 0);
    for i in 0..n {
        out[i] = u8::from(img[i] > 0.0 && img[i] > marker[i]);
    }
}

fn label_connected_4_into(mask: &[u8], labels: &mut Vec<u32>, stack: &mut Vec<usize>, w: usize, h: usize) -> usize {
    let n = w * h;
    labels.resize(n, 0);
    labels[..n].fill(0);
    stack.clear();
    let fdiv = FastDiv::new(w);
    let mut next_lbl = 0u32;
    for i in 0..n {
        if mask[i] == 0 || labels[i] != 0 {
            continue;
        }
        next_lbl += 1;
        labels[i] = next_lbl;
        stack.push(i);
        while let Some(cur) = stack.pop() {
            let (y, x) = fdiv.div_rem(cur);
            if x > 0 {
                let nb = cur - 1;
                if mask[nb] != 0 && labels[nb] == 0 { labels[nb] = next_lbl; stack.push(nb); }
            }
            if x + 1 < w {
                let nb = cur + 1;
                if mask[nb] != 0 && labels[nb] == 0 { labels[nb] = next_lbl; stack.push(nb); }
            }
            if y > 0 {
                let nb = cur - w;
                if mask[nb] != 0 && labels[nb] == 0 { labels[nb] = next_lbl; stack.push(nb); }
            }
            if y + 1 < h {
                let nb = cur + w;
                if mask[nb] != 0 && labels[nb] == 0 { labels[nb] = next_lbl; stack.push(nb); }
            }
        }
    }
    next_lbl as usize
}

fn label_connected_8_into(mask: &[u8], labels: &mut Vec<u32>, stack: &mut Vec<usize>, w: usize, h: usize) -> usize {
    let n = w * h;
    labels.resize(n, 0);
    labels[..n].fill(0);
    stack.clear();
    let fdiv = FastDiv::new(w);
    let mut next_lbl = 0u32;
    for i in 0..n {
        if mask[i] == 0 || labels[i] != 0 {
            continue;
        }
        next_lbl += 1;
        labels[i] = next_lbl;
        stack.push(i);
        while let Some(cur) = stack.pop() {
            let (y, x) = fdiv.div_rem(cur);
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    let nb = row + nx;
                    if mask[nb] != 0 && labels[nb] == 0 {
                        labels[nb] = next_lbl;
                        stack.push(nb);
                    }
                }
            }
        }
    }
    next_lbl as usize
}

/// Zero-allocation O(N) descending watershed using stack-headed intrusive singly-linked lists
/// (`head: [u32; 1024]` on stack + single flat reusable `next: Vec<u32>`). Zero heap allocs!
#[allow(clippy::too_many_arguments)]
fn watershed_intrusive_buckets(
    surface: &[f32],
    labels: &mut [u32],
    in_q: &mut Vec<u8>,
    next: &mut Vec<u32>,
    w: usize,
    h: usize,
    max_val: f32,
    insert_dams: bool,
) {
    if max_val <= 0.0 {
        return;
    }
    const N_BUCKETS: usize = 1024;
    const NIL: u32 = u32::MAX;
    const DAM: u32 = u32::MAX;
    let scale = (N_BUCKETS - 1) as f32 / max_val;
    let n = w * h;
    in_q.resize(n, 0);
    in_q[..n].fill(0);
    next.resize(n, NIL);
    let mut heads = [NIL; N_BUCKETS];

    let mut top_b = 0usize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            if labels[idx] == 0 {
                continue;
            }
            let mut try_push = |nb: usize| {
                if labels[nb] == 0 && surface[nb] > 0.0 && in_q[nb] == 0 {
                    in_q[nb] = 1;
                    let b = ((surface[nb] * scale) as usize).min(N_BUCKETS - 1);
                    next[nb] = heads[b];
                    heads[b] = nb as u32;
                    if b > top_b { top_b = b; }
                }
            };
            if x > 0 { try_push(idx - 1); }
            if x + 1 < w { try_push(idx + 1); }
            if y > 0 { try_push(idx - w); }
            if y + 1 < h { try_push(idx + w); }
        }
    }

    let fdiv = FastDiv::new(w);
    let mut b = top_b;
    loop {
        while heads[b] != NIL {
            let idx = heads[b] as usize;
            heads[b] = next[idx];
            if labels[idx] != 0 {
                continue;
            }
            let (y, x) = fdiv.div_rem(idx);
            let mut chosen = 0u32;
            let mut conflict = false;
            let mut check_nb = |nb: usize| {
                let nl = labels[nb];
                if nl > 0 && nl != DAM {
                    if chosen == 0 {
                        chosen = nl;
                    } else if chosen != nl {
                        conflict = true;
                    }
                }
            };
            if x > 0 { check_nb(idx - 1); }
            if x + 1 < w { check_nb(idx + 1); }
            if y > 0 { check_nb(idx - w); }
            if y + 1 < h { check_nb(idx + w); }

            if chosen == 0 {
                continue;
            }
            if insert_dams && conflict {
                labels[idx] = DAM;
                continue;
            }
            labels[idx] = chosen;

            let mut push_nb = |nb: usize, cur_b: &mut usize| {
                if labels[nb] == 0 && surface[nb] > 0.0 && in_q[nb] == 0 {
                    in_q[nb] = 1;
                    let nb_b = ((surface[nb] * scale) as usize).min(N_BUCKETS - 1);
                    next[nb] = heads[nb_b];
                    heads[nb_b] = nb as u32;
                    if nb_b > *cur_b {
                        *cur_b = nb_b;
                    }
                }
            };
            if x > 0 { push_nb(idx - 1, &mut b); }
            if x + 1 < w { push_nb(idx + 1, &mut b); }
            if y > 0 { push_nb(idx - w, &mut b); }
            if y + 1 < h { push_nb(idx + w, &mut b); }
        }
        if b == 0 {
            break;
        }
        b -= 1;
    }

    if insert_dams {
        for v in labels.iter_mut() {
            if *v == DAM {
                *v = 0;
            }
        }
    }
}

fn fill_holes_binary_into(bp: &mut [u8], vis: &mut Vec<u8>, stack: &mut Vec<usize>, w: usize, h: usize) {
    let n = w * h;
    vis.resize(n, 0);
    vis[..n].fill(0);
    stack.clear();
    for x in 0..w {
        if bp[x] == 0 { vis[x] = 1; stack.push(x); }
        let bot = (h - 1) * w + x;
        if bp[bot] == 0 && vis[bot] == 0 { vis[bot] = 1; stack.push(bot); }
    }
    for y in 1..h.saturating_sub(1) {
        let l = y * w;
        if bp[l] == 0 && vis[l] == 0 { vis[l] = 1; stack.push(l); }
        let r = l + w - 1;
        if bp[r] == 0 && vis[r] == 0 { vis[r] = 1; stack.push(r); }
    }
    let fdiv = FastDiv::new(w);
    while let Some(cur) = stack.pop() {
        let (y, x) = fdiv.div_rem(cur);
        if x > 0 {
            let nb = cur - 1;
            if bp[nb] == 0 && vis[nb] == 0 { vis[nb] = 1; stack.push(nb); }
        }
        if x + 1 < w {
            let nb = cur + 1;
            if bp[nb] == 0 && vis[nb] == 0 { vis[nb] = 1; stack.push(nb); }
        }
        if y > 0 {
            let nb = cur - w;
            if bp[nb] == 0 && vis[nb] == 0 { vis[nb] = 1; stack.push(nb); }
        }
        if y + 1 < h {
            let nb = cur + w;
            if bp[nb] == 0 && vis[nb] == 0 { vis[nb] = 1; stack.push(nb); }
        }
    }
    for i in 0..n {
        if bp[i] == 0 && vis[i] == 0 {
            bp[i] = 1;
        }
    }
}

// ============================================================================
// Exact O(N) Felzenszwalb-Huttenlocher EDT & Nearest-Seed Euclidean Voronoi
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn exact_edt_binary_into(
    bp: &[u8],
    g: &mut Vec<f32>,
    out: &mut Vec<f32>,
    v: &mut Vec<usize>,
    z: &mut Vec<f32>,
    last_y: &mut Vec<u32>,
    w: usize,
    h: usize,
) {
    let n = w * h;
    let inf = 1.0e20f32;
    g.resize(n, inf);
    out.resize(n, 0.0);
    out[..n].fill(0.0);
    v.resize(w, 0);
    z.resize(w + 1, 0.0);
    last_y.resize(w, u32::MAX);
    last_y[..w].fill(u32::MAX);

    // Row-major top-down + bottom-up 1D vertical EDT (L1-sequential instead of column-strided)
    for y in 0..h {
        let row = y * w;
        let bp_row = &bp[row..row + w];
        let g_row = &mut g[row..row + w];
        let y32 = y as u32;
        for x in 0..w {
            if bp_row[x] == 0 {
                last_y[x] = y32;
                g_row[x] = 0.0;
            } else {
                let ly = last_y[x];
                if ly != u32::MAX {
                    let df = (y32 - ly) as f32;
                    g_row[x] = df * df;
                } else {
                    g_row[x] = inf;
                }
            }
        }
    }
    last_y[..w].fill(u32::MAX);
    for y in (0..h).rev() {
        let row = y * w;
        let bp_row = &bp[row..row + w];
        let g_row = &mut g[row..row + w];
        let y32 = y as u32;
        for x in 0..w {
            if bp_row[x] == 0 {
                last_y[x] = y32;
            } else {
                let ny = last_y[x];
                if ny != u32::MAX {
                    let df = (ny - y32) as f32;
                    let d2 = df * df;
                    if d2 < g_row[x] {
                        g_row[x] = d2;
                    }
                }
            }
        }
    }

    // Precomputed `0.5 / d` table for `d = 1..64` (turns 99%+ of parabola intersection divisions into 1-cycle muls)
    let mut inv_2d = [0.0f32; 64];
    for d in 1..64 {
        inv_2d[d] = 0.5 / (d as f32);
    }

    for y in 0..h {
        let row = y * w;
        let bp_row = &bp[row..row + w];
        // Rows with zero foreground pixels stay 0.0 in `out` — skip the entire parabola envelope!
        if !bp_row.iter().any(|&b| b != 0) {
            continue;
        }
        let f = &g[row..row + w];
        let mut k = 0usize;
        let mut has_any = false;
        for q in 0..w {
            let fq = f[q];
            if fq >= inf * 0.5 {
                continue;
            }
            // Interior background pixel (`f[q-1] == f[q] == f[q+1] == 0`): can never be the
            // nearest background pixel for any foreground pixel on this row (bit-exact skip!).
            if fq == 0.0 && q > 0 && q + 1 < w && f[q - 1] == 0.0 && f[q + 1] == 0.0 {
                continue;
            }
            if !has_any {
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                has_any = true;
                continue;
            }
            let qf = q as f32;
            let q_term = fq + qf * qf;
            loop {
                let vk = v[k];
                let vkf = vk as f32;
                let d = q - vk;
                let inv = if d < 64 { inv_2d[d] } else { 0.5 / (qf - vkf) };
                let s = (q_term - (f[vk] + vkf * vkf)) * inv;
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        if !has_any {
            continue;
        }
        let mut idx_k = 0usize;
        for q in 0..w {
            if bp[row + q] == 0 {
                continue;
            }
            let qf = q as f32;
            while z[idx_k + 1] < qf {
                idx_k += 1;
            }
            let vk = v[idx_k];
            let dx = qf - vk as f32;
            out[row + q] = (dx * dx + f[vk]).sqrt();
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn exact_voronoi_expand_into(
    nuc_labels: &[u32],
    g: &mut Vec<f32>,
    col_lbl: &mut Vec<u32>,
    out: &mut Vec<u32>,
    v: &mut Vec<usize>,
    z: &mut Vec<f32>,
    last_y: &mut Vec<u32>,
    last_l: &mut Vec<u32>,
    w: usize,
    h: usize,
    max_radius: f32,
) {
    let n = w * h;
    let max_r2 = max_radius * max_radius;
    let max_r_i = max_radius.ceil() as u32;
    let inf = 1.0e20f32;

    g.resize(n, inf);
    col_lbl.resize(n, 0);
    out.resize(n, 0);
    out[..n].fill(0);
    v.resize(w, 0);
    z.resize(w + 1, 0.0);
    last_y.resize(w, u32::MAX);
    last_y[..w].fill(u32::MAX);
    last_l.resize(w, 0);
    last_l[..w].fill(0);

    // Row-major top-down + bottom-up 1D vertical nearest-seed pass
    for y in 0..h {
        let row = y * w;
        let nl_row = &nuc_labels[row..row + w];
        let g_row = &mut g[row..row + w];
        let cl_row = &mut col_lbl[row..row + w];
        let y32 = y as u32;
        for x in 0..w {
            let l = nl_row[x];
            if l != 0 {
                last_y[x] = y32;
                last_l[x] = l;
                g_row[x] = 0.0;
                cl_row[x] = l;
            } else {
                let ly = last_y[x];
                if ly != u32::MAX {
                    let dy = y32 - ly;
                    if dy <= max_r_i {
                        let dyf = dy as f32;
                        g_row[x] = dyf * dyf;
                        cl_row[x] = last_l[x];
                        continue;
                    }
                }
                g_row[x] = inf;
                cl_row[x] = 0;
            }
        }
    }
    last_y[..w].fill(u32::MAX);
    for y in (0..h).rev() {
        let row = y * w;
        let nl_row = &nuc_labels[row..row + w];
        let g_row = &mut g[row..row + w];
        let cl_row = &mut col_lbl[row..row + w];
        let y32 = y as u32;
        for x in 0..w {
            let l = nl_row[x];
            if l != 0 {
                last_y[x] = y32;
                last_l[x] = l;
            } else {
                let ny = last_y[x];
                if ny != u32::MAX {
                    let dy = ny - y32;
                    if dy <= max_r_i {
                        let dyf = dy as f32;
                        let d2 = dyf * dyf;
                        if d2 < g_row[x] {
                            g_row[x] = d2;
                            cl_row[x] = last_l[x];
                        }
                    }
                }
            }
        }
    }

    let mut inv_2d = [0.0f32; 64];
    for d in 1..64 {
        inv_2d[d] = 0.5 / (d as f32);
    }

    for y in 0..h {
        let row = y * w;
        let f = &g[row..row + w];
        let cl = &col_lbl[row..row + w];
        let mut k = 0usize;
        let mut has_any = false;
        for q in 0..w {
            if cl[q] == 0 {
                continue;
            }
            if !has_any {
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                has_any = true;
                continue;
            }
            let qf = q as f32;
            let q_term = f[q] + qf * qf;
            loop {
                let vk = v[k];
                let vkf = vk as f32;
                let d = q - vk;
                let inv = if d < 64 { inv_2d[d] } else { 0.5 / (qf - vkf) };
                let s = (q_term - (f[vk] + vkf * vkf)) * inv;
                if s <= z[k] {
                    if k == 0 {
                        v[0] = q;
                        z[0] = f32::NEG_INFINITY;
                        z[1] = f32::INFINITY;
                        break;
                    }
                    k -= 1;
                } else {
                    k += 1;
                    v[k] = q;
                    z[k] = s;
                    z[k + 1] = f32::INFINITY;
                    break;
                }
            }
        }
        if !has_any {
            continue;
        }
        let mut idx_k = 0usize;
        for q in 0..w {
            let nl = nuc_labels[row + q];
            if nl != 0 {
                out[row + q] = nl;
                continue;
            }
            let qf = q as f32;
            while z[idx_k + 1] < qf {
                idx_k += 1;
            }
            let vk = v[idx_k];
            let dx = qf - vk as f32;
            if dx * dx + f[vk] <= max_r2 {
                out[row + q] = cl[vk];
            }
        }
    }
}

// ============================================================================
// Zero-Alloc Reusable Contour Tracing, Smoothing & Exact Shape Statistics
// ============================================================================

fn trace_label_outer_ring_into(
    labels: &[u32],
    w: usize,
    target_lbl: u32,
    bbox: [usize; 4],
    cs: &mut ContourScratch,
    out: &mut Vec<[f32; 2]>,
) {
    out.clear();
    let [bx0, by0, bx1, by1] = bbox;
    if bx0 > bx1 || by0 > by1 {
        return;
    }
    let bw = bx1 - bx0 + 1;
    let bh = by1 - by0 + 1;
    let gw = bw + 1;
    let gh = bh + 1;
    let g_len = gw * gh;
    cs.edges.resize(g_len, 0);
    cs.edges[..g_len].fill(0);

    for ly in 0..bh {
        let gy = by0 + ly;
        let row = gy * w;
        for lx in 0..bw {
            let gx = bx0 + lx;
            if labels[row + gx] != target_lbl {
                continue;
            }
            if ly == 0 || labels[(gy - 1) * w + gx] != target_lbl {
                cs.edges[ly * gw + lx] |= 1;
            }
            if lx + 1 == bw || labels[row + gx + 1] != target_lbl {
                cs.edges[ly * gw + lx + 1] |= 2;
            }
            if ly + 1 == bh || labels[(gy + 1) * w + gx] != target_lbl {
                cs.edges[(ly + 1) * gw + lx + 1] |= 4;
            }
            if lx == 0 || labels[row + gx - 1] != target_lbl {
                cs.edges[(ly + 1) * gw + lx] |= 8;
            }
        }
    }

    const DX: [isize; 4] = [1, 0, -1, 0];
    const DY: [isize; 4] = [0, 1, 0, -1];
    cs.best.clear();
    let mut best_area = 0.0f64;
    let max_steps = (g_len * 4).max(16);

    for sy in 0..gh {
        for sx in 0..gw {
            while cs.edges[sy * gw + sx] != 0 {
                let first_dir = cs.edges[sy * gw + sx].trailing_zeros() as usize;
                cs.edges[sy * gw + sx] &= !(1u8 << first_dir);
                let mut cx = (sx as isize + DX[first_dir]) as usize;
                let mut cy = (sy as isize + DY[first_dir]) as usize;
                let mut prev_dir = first_dir;
                cs.corners.clear();
                let mut steps = 0usize;
                while (cx != sx || cy != sy) && steps < max_steps {
                    steps += 1;
                    let idx = cy * gw + cx;
                    let bits = cs.edges[idx];
                    if bits == 0 {
                        break;
                    }
                    let right_dir = (prev_dir + 1) & 3;
                    let next_dir = if (bits & (1u8 << right_dir)) != 0 {
                        right_dir
                    } else if (bits & (1u8 << prev_dir)) != 0 {
                        prev_dir
                    } else {
                        bits.trailing_zeros() as usize
                    };
                    cs.edges[idx] &= !(1u8 << next_dir);
                    if next_dir != prev_dir {
                        cs.corners.push([(bx0 + cx) as f32, (by0 + cy) as f32]);
                    }
                    cx = (cx as isize + DX[next_dir]) as usize;
                    cy = (cy as isize + DY[next_dir]) as usize;
                    prev_dir = next_dir;
                }
                if first_dir != prev_dir {
                    cs.corners.push([(bx0 + sx) as f32, (by0 + sy) as f32]);
                }
                if cs.corners.len() >= 3 {
                    let a = ring_signed_area(&cs.corners);
                    if a > best_area {
                        best_area = a;
                        cs.best.clear();
                        cs.best.extend_from_slice(&cs.corners);
                    }
                }
            }
        }
    }
    out.extend_from_slice(&cs.best);
}

fn ring_signed_area(ring: &[[f32; 2]]) -> f64 {
    let n = ring.len();
    if n < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    for i in 0..n {
        let [x0, y0] = ring[i];
        let [x1, y1] = ring[(i + 1) % n];
        sum += (x0 as f64) * (y1 as f64) - (x1 as f64) * (y0 as f64);
    }
    0.5 * sum
}

fn smooth_and_simplify_in_place(ring: &mut Vec<[f32; 2]>, eps: f32, cs: &mut ContourScratch) {
    let n = ring.len();
    if n < 4 {
        return;
    }
    cs.smoothed.clear();
    for i in 0..n {
        let p = ring[(i + n - 1) % n];
        let c = ring[i];
        let q = ring[(i + 1) % n];
        cs.smoothed.push([
            0.25 * p[0] + 0.5 * c[0] + 0.25 * q[0],
            0.25 * p[1] + 0.5 * c[1] + 0.25 * q[1],
        ]);
    }
    if n <= 4 || eps <= 0.0 {
        ring.clear();
        ring.extend_from_slice(&cs.smoothed);
        return;
    }
    let eps2 = eps * eps;
    cs.keep.resize(n, false);
    cs.keep[..n].fill(false);
    cs.keep[0] = true;
    cs.keep[n - 1] = true;
    cs.rdp_stack.clear();
    cs.rdp_stack.push((0, n - 1));
    while let Some((a, b)) = cs.rdp_stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let pa = cs.smoothed[a];
        let pb = cs.smoothed[b];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len_sq = dx * dx + dy * dy;
        let mut max_d2 = -1.0f32;
        let mut best_i = a;
        if len_sq <= 1e-12 {
            for (i, p) in cs.smoothed.iter().enumerate().take(b).skip(a + 1) {
                let d2 = (p[0] - pa[0]).powi(2) + (p[1] - pa[1]).powi(2);
                if d2 > max_d2 { max_d2 = d2; best_i = i; }
            }
        } else {
            for (i, p) in cs.smoothed.iter().enumerate().take(b).skip(a + 1) {
                let t = (((p[0] - pa[0]) * dx + (p[1] - pa[1]) * dy) / len_sq).clamp(0.0, 1.0);
                let px = pa[0] + t * dx;
                let py = pa[1] + t * dy;
                let d2 = (p[0] - px).powi(2) + (p[1] - py).powi(2);
                if d2 > max_d2 { max_d2 = d2; best_i = i; }
            }
        }
        if max_d2 > eps2 {
            cs.keep[best_i] = true;
            cs.rdp_stack.push((a, best_i));
            cs.rdp_stack.push((best_i, b));
        }
    }
    let kept_cnt = cs.keep[..n].iter().filter(|&&k| k).count();
    ring.clear();
    if kept_cnt >= 3 {
        for i in 0..n {
            if cs.keep[i] {
                ring.push(cs.smoothed[i]);
            }
        }
    } else {
        ring.extend_from_slice(&cs.smoothed);
    }
}

#[derive(Clone, Copy, Default)]
struct PixelMoments {
    count: u32,
    sx: f64,
    sy: f64,
    sxx: f64,
    syy: f64,
    sxy: f64,
}

impl PixelMoments {
    #[inline(always)]
    fn add(&mut self, x: f64, y: f64) {
        self.count += 1;
        self.sx += x;
        self.sy += y;
        self.sxx += x * x;
        self.syy += y * y;
        self.sxy += x * y;
    }

    fn eccentricity(&self) -> f64 {
        if self.count < 2 {
            return 0.0;
        }
        let n = self.count as f64;
        let mx = self.sx / n;
        let my = self.sy / n;
        let mu20 = (self.sxx / n - mx * mx).max(0.0);
        let mu02 = (self.syy / n - my * my).max(0.0);
        let mu11 = self.sxy / n - mx * my;
        let diff = mu20 - mu02;
        let root = (diff * diff + 4.0 * mu11 * mu11).sqrt();
        let l1 = 0.5 * (mu20 + mu02 + root);
        let l2 = (0.5 * (mu20 + mu02 - root)).max(0.0);
        if l1 <= 1e-12 {
            0.0
        } else {
            (1.0 - (l2 / l1)).clamp(0.0, 1.0).sqrt()
        }
    }
}

#[derive(Clone, Copy)]
struct RingShapeStats {
    area_raw_px: f64,
    perim_raw_px: f64,
    area_cal: f64,
    perim_cal: f64,
    circularity: f64,
    solidity: f64,
    max_caliper: f64,
    min_caliper: f64,
    eccentricity: f64,
}

fn compute_ring_shape(
    ring: &[[f32; 2]],
    mom: &PixelMoments,
    px_um: f64,
    px_um2: f64,
    cs: &mut ContourScratch,
) -> RingShapeStats {
    let n = ring.len();
    let area_raw = ring_signed_area(ring).abs();
    let mut perim_raw = 0.0f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let dx = (b[0] - a[0]) as f64;
        let dy = (b[1] - a[1]) as f64;
        perim_raw += (dx * dx + dy * dy).sqrt();
    }
    let area_cal = area_raw * px_um2;
    let perim_cal = perim_raw * px_um;
    let circularity = if perim_raw > 1e-9 {
        (4.0 * std::f64::consts::PI * area_raw / (perim_raw * perim_raw)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    build_convex_hull(ring, cs);
    let hull = &cs.hull_lower;
    let hull_area = ring_signed_area(hull).abs();
    let solidity = if hull_area > 1e-9 {
        (area_raw / hull_area).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (max_c_px, min_c_px) = hull_calipers(hull);

    RingShapeStats {
        area_raw_px: area_raw,
        perim_raw_px: perim_raw,
        area_cal,
        perim_cal,
        circularity,
        solidity,
        max_caliper: max_c_px * px_um,
        min_caliper: min_c_px * px_um,
        eccentricity: mom.eccentricity(),
    }
}

fn build_convex_hull(pts: &[[f32; 2]], cs: &mut ContourScratch) {
    cs.hull_lower.clear();
    if pts.len() <= 3 {
        cs.hull_lower.extend_from_slice(pts);
        return;
    }
    cs.hull_sorted.clear();
    cs.hull_sorted.extend_from_slice(pts);
    cs.hull_sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    cs.hull_sorted.dedup();
    if cs.hull_sorted.len() <= 3 {
        cs.hull_lower.extend_from_slice(&cs.hull_sorted);
        return;
    }
    #[inline(always)]
    fn cross(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f64 {
        (a[0] - o[0]) as f64 * (b[1] - o[1]) as f64
            - (a[1] - o[1]) as f64 * (b[0] - o[0]) as f64
    }
    for &p in &cs.hull_sorted {
        while cs.hull_lower.len() >= 2
            && cross(cs.hull_lower[cs.hull_lower.len() - 2], cs.hull_lower[cs.hull_lower.len() - 1], p) <= 0.0
        {
            cs.hull_lower.pop();
        }
        cs.hull_lower.push(p);
    }
    cs.hull_upper.clear();
    for &p in cs.hull_sorted.iter().rev() {
        while cs.hull_upper.len() >= 2
            && cross(cs.hull_upper[cs.hull_upper.len() - 2], cs.hull_upper[cs.hull_upper.len() - 1], p) <= 0.0
        {
            cs.hull_upper.pop();
        }
        cs.hull_upper.push(p);
    }
    cs.hull_lower.pop();
    cs.hull_upper.pop();
    cs.hull_lower.extend_from_slice(&cs.hull_upper);
}

fn hull_calipers(hull: &[[f32; 2]]) -> (f64, f64) {
    let m = hull.len();
    if m < 2 {
        return (0.0, 0.0);
    }
    let mut max_d2 = 0.0f64;
    for i in 0..m {
        for j in (i + 1)..m {
            let dx = (hull[i][0] - hull[j][0]) as f64;
            let dy = (hull[i][1] - hull[j][1]) as f64;
            let d2 = dx * dx + dy * dy;
            if d2 > max_d2 { max_d2 = d2; }
        }
    }
    let mut min_w = f64::INFINITY;
    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let ex = (b[0] - a[0]) as f64;
        let ey = (b[1] - a[1]) as f64;
        let elen = (ex * ex + ey * ey).sqrt();
        if elen <= 1e-12 {
            continue;
        }
        let nx = -ey / elen;
        let ny = ex / elen;
        let mut pmin = f64::INFINITY;
        let mut pmax = f64::NEG_INFINITY;
        for &p in hull {
            let proj = (p[0] as f64) * nx + (p[1] as f64) * ny;
            if proj < pmin { pmin = proj; }
            if proj > pmax { pmax = proj; }
        }
        let w = pmax - pmin;
        if w < min_w { min_w = w; }
    }
    (max_d2.sqrt(), if min_w.is_finite() { min_w } else { 0.0 })
}

// ============================================================================
// Multi-Channel Compartment Statistics Helpers
// ============================================================================

#[derive(Clone, Copy)]
pub struct RunningStats {
    pub count: u32,
    pub sum: f64,
    pub sum_sq: f64,
    pub min: f32,
    pub max: f32,
}

impl Default for RunningStats {
    fn default() -> Self {
        Self {
            count: 0,
            sum: 0.0,
            sum_sq: 0.0,
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
        }
    }
}

impl RunningStats {
    #[inline(always)]
    pub fn push(&mut self, v: f32) {
        if !v.is_finite() {
            return;
        }
        let vf = v as f64;
        self.count += 1;
        self.sum += vf;
        self.sum_sq += vf * vf;
        if v < self.min { self.min = v; }
        if v > self.max { self.max = v; }
    }

    #[inline(always)]
    pub fn push_slice(&mut self, vals: &[f32]) {
        let mut cnt = self.count;
        let mut sum = self.sum;
        let mut sum_sq = self.sum_sq;
        let mut mn = self.min;
        let mut mx = self.max;
        for &v in vals {
            if v.is_finite() {
                let vf = v as f64;
                cnt += 1;
                sum += vf;
                sum_sq += vf * vf;
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
        }
        self.count = cnt;
        self.sum = sum;
        self.sum_sq = sum_sq;
        self.min = mn;
        self.max = mx;
    }

    #[inline(always)]
    pub fn merge(a: Self, b: Self) -> Self {
        if a.count == 0 {
            return b;
        }
        if b.count == 0 {
            return a;
        }
        Self {
            count: a.count + b.count,
            sum: a.sum + b.sum,
            sum_sq: a.sum_sq + b.sum_sq,
            min: a.min.min(b.min),
            max: a.max.max(b.max),
        }
    }

    #[inline(always)]
    fn mean(&self) -> f32 {
        if self.count == 0 { f32::NAN } else { (self.sum / self.count as f64) as f32 }
    }

    #[inline(always)]
    fn std_dev(&self) -> f32 {
        if self.count < 2 {
            return if self.count == 1 { 0.0 } else { f32::NAN };
        }
        let n = self.count as f64;
        let var = ((self.sum_sq - (self.sum * self.sum) / n) / (n - 1.0)).max(0.0);
        var.sqrt() as f32
    }

    #[inline(always)]
    fn min_val(&self) -> f32 {
        if self.count == 0 { f32::NAN } else { self.min }
    }

    #[inline(always)]
    fn max_val(&self) -> f32 {
        if self.count == 0 { f32::NAN } else { self.max }
    }

    #[inline(always)]
    fn range(&self) -> f32 {
        if self.count == 0 { f32::NAN } else { self.max - self.min }
    }
}

struct ClassicChannelStats {
    nuc: Vec<Vec<RunningStats>>,
    cell: Vec<Vec<RunningStats>>,
    cyto: Vec<Vec<RunningStats>>,
}

struct ExtendedChannelStats {
    nuc: Vec<Vec<[f32; 5]>>,
    cyto: Vec<Vec<[f32; 5]>>,
    memb: Vec<Vec<[f32; 5]>>,
    cell: Vec<Vec<[f32; 5]>>,
}

fn summarize_vals(vals: &mut [f32]) -> [f32; 5] {
    let mut write_i = 0usize;
    let mut st = RunningStats::default();
    for i in 0..vals.len() {
        let v = vals[i];
        if v.is_finite() {
            st.push(v);
            vals[write_i] = v;
            write_i += 1;
        }
    }
    if write_i == 0 {
        return [f32::NAN; 5];
    }
    let finite = &mut vals[..write_i];
    let mid = write_i / 2;
    finite.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    let median = if write_i % 2 == 1 {
        finite[mid]
    } else {
        let left_max = finite[..mid]
            .iter()
            .copied()
            .fold(f32::NEG_INFINITY, f32::max);
        0.5 * (left_max + finite[mid])
    };
    [st.mean(), median, st.min_val(), st.max_val(), st.std_dev()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_nuclei_tile(
        w: usize,
        h: usize,
        centers: &[(f32, f32, f32, f32)],
        bg_slope: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut dapi = vec![0.0f32; w * h];
        let mut cd8 = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let bg = 0.2 + bg_slope * (x as f32 / w as f32);
                let mut dv = bg;
                let mut cv = 0.1f32;
                for &(cx, cy, r, peak) in centers {
                    let dx = x as f32 + 0.5 - cx;
                    let dy = y as f32 + 0.5 - cy;
                    let d2 = dx * dx + dy * dy;
                    let r2 = r * r;
                    if d2 <= r2 * 2.2 {
                        dv += peak * (-d2 / (0.65 * r2)).exp();
                    }
                    let d = d2.sqrt();
                    if d >= r * 0.7 && d <= r + 4.0 {
                        cv += 5.0;
                    }
                }
                dapi[y * w + x] = dv;
                cd8[y * w + x] = cv;
            }
        }
        (dapi, cd8)
    }

    #[test]
    fn watershed_detects_isolated_and_touching_nuclei_with_exact_schemas() {
        let w = 160;
        let h = 160;
        let centers = [
            (35.0, 35.0, 6.0, 12.0),
            (115.0, 35.0, 5.5, 10.0),
            (35.0, 115.0, 6.5, 14.0),
            (105.0, 115.0, 6.0, 12.0),
            (116.5, 115.0, 6.0, 12.0),
        ];
        let (dapi, cd8) = make_synthetic_nuclei_tile(w, h, &centers, 0.8);
        let ch_names = vec!["DAPI".to_string(), "CD8".to_string()];

        let params_classic = CellDetectTileParams {
            downsample: 1.0,
            pixel_size_um: 0.5,
            background_radius_px: 16.0,
            background_by_reconstruction: true,
            median_radius_px: 0.0,
            sigma_px: 2.5,
            min_area_px: 20.0,
            max_area_px: 1600.0,
            threshold: 1.0,
            watershed_post_process: true,
            cell_expansion_px: 4.0,
            include_nuclei: true,
            smooth_boundaries: true,
            make_measurements: true,
            schema_mode: MeasurementSchemaMode::Classic,
        };
        let schema_classic = build_measurement_schema(&ch_names, MeasurementSchemaMode::Classic, true, true, true);
        assert_eq!(schema_classic.len(), 41);

        let cells = detect_cells_in_tile(
            w,
            h,
            0.0,
            0.0,
            [0, 0, w, h],
            &dapi,
            &[&dapi, &cd8],
            None,
            &params_classic,
        );
        assert_eq!(cells.len(), 5, "expected all 5 nuclei (including split touching pair), got {}", cells.len());
        for c in &cells {
            assert!(c.is_cell);
            assert!(c.cell_verts.len() >= 6);
            assert!(c.nuc_verts.len() >= 6);
            assert_eq!(c.measurements.len(), schema_classic.len());
            assert!(c.measurements[6] > 2.0, "expected high nucleus DAPI mean, got {}", c.measurements[6]);
            assert!(c.measurements[40] > 0.0 && c.measurements[40] <= 1.0, "nuc/cell ratio in (0, 1]");
        }

        let mut params_ext = params_classic.clone();
        params_ext.schema_mode = MeasurementSchemaMode::Extended;
        let schema_ext = build_measurement_schema(&ch_names, MeasurementSchemaMode::Extended, true, true, true);
        assert_eq!(schema_ext.len(), 53);
        let cells_ext = detect_cells_in_tile(
            w,
            h,
            0.0,
            0.0,
            [0, 0, w, h],
            &dapi,
            &[&dapi, &cd8],
            None,
            &params_ext,
        );
        assert_eq!(cells_ext.len(), 5);
        for c in &cells_ext {
            assert_eq!(c.measurements.len(), schema_ext.len());
            assert!(c.measurements.iter().all(|v| v.is_finite()), "all extended measurements finite");
        }
    }

    #[test]
    fn exact_voronoi_expansion_matches_brute_force() {
        let w = 40;
        let h = 36;
        let mut seeds = vec![0u32; w * h];
        seeds[10 * w + 10] = 1;
        seeds[10 * w + 25] = 2;
        seeds[24 * w + 17] = 3;
        let r = 9.5f32;
        let mut g = Vec::new();
        let mut cl = Vec::new();
        let mut got = Vec::new();
        let mut v = Vec::new();
        let mut z = Vec::new();
        let mut ly = Vec::new();
        let mut ll = Vec::new();
        exact_voronoi_expand_into(&seeds, &mut g, &mut cl, &mut got, &mut v, &mut z, &mut ly, &mut ll, w, h, r);
        let pts = [(10isize, 10isize, 1u32), (25, 10, 2), (17, 24, 3)];
        for y in 0..h {
            for x in 0..w {
                let mut best_d2 = f32::INFINITY;
                let mut best_l = 0u32;
                let mut tie = false;
                for &(sx, sy, l) in &pts {
                    let dx = (x as isize - sx) as f32;
                    let dy = (y as isize - sy) as f32;
                    let d2 = dx * dx + dy * dy;
                    if d2 <= r * r {
                        if (d2 - best_d2).abs() < 1e-5 {
                            tie = true;
                        } else if d2 < best_d2 {
                            best_d2 = d2;
                            best_l = l;
                            tie = false;
                        }
                    }
                }
                if !tie {
                    assert_eq!(got[y * w + x], best_l, "Voronoi mismatch at ({x},{y})");
                }
            }
        }
    }

    #[test]
    fn fast_div_exact_across_widths_and_bounds() {
        for d in [1usize, 2, 3, 5, 7, 16, 63, 64, 255, 256, 511, 512, 560, 562, 600, 1023, 1024, 4096] {
            let fd = FastDiv::new(d);
            for n in [0usize, 1, d.saturating_sub(1), d, d + 1, d * 7 + (d / 2), 313_599, 16_777_215, u32::MAX as usize] {
                assert_eq!(fd.div_rem(n), (n / d, n % d), "FastDiv mismatch for n={n}, d={d}");
            }
        }
    }

    #[test]
    fn sliding_min_max_matches_brute_force() {
        let mut s = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 40) as f32) / (1u64 << 24) as f32
        };
        for n in [1usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 16, 17, 31, 32, 33, 64, 100] {
            let src: Vec<f32> = (0..n).map(|_| next()).collect();
            let mut dst = vec![0.0f32; n];
            let mut pre = vec![0.0f32; n];
            let mut suf = vec![0.0f32; n];
            for r in [0usize, 1, 2, 3, 4, 5, 8, 12] {
                sliding_min_1d(&src, &mut dst, r, &mut pre, &mut suf);
                for i in 0..n {
                    let lo = i.saturating_sub(r);
                    let hi = (i + r).min(n - 1);
                    let expected = src[lo..=hi].iter().copied().fold(f32::INFINITY, f32::min);
                    assert_eq!(dst[i], expected, "sliding_min mismatch n={n} r={r} i={i}");
                }
                sliding_max_1d(&src, &mut dst, r, &mut pre, &mut suf);
                for i in 0..n {
                    let lo = i.saturating_sub(r);
                    let hi = (i + r).min(n - 1);
                    let expected = src[lo..=hi].iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    assert_eq!(dst[i], expected, "sliding_max mismatch n={n} r={r} i={i}");
                }
            }
        }
    }

    #[test]
    fn gaussian_blur_narrow_tiles_write_all_columns() {
        for w in [1usize, 2, 3, 4, 5, 6, 8, 12] {
            let h = 5usize;
            let src = vec![3.25f32; w * h];
            // Pre-poison `tmp` with a sentinel to guarantee no column is left unwritten when w <= 2*r or w <= 4
            let mut tmp = vec![9999.0f32; w * h];
            let mut dst = vec![-1.0f32; w * h];
            gaussian_blur_f32_into(&src, &mut tmp, &mut dst, w, h, 4.0);
            for (i, &v) in dst.iter().enumerate() {
                assert!((v - 3.25).abs() < 1e-3, "gaussian_blur_f32_into stale/wrong at w={w} i={i}: {v}");
            }
            tmp.fill(9999.0);
            dst.fill(-1.0);
            gaussian_blur_sigma1_into(&src, &mut tmp, &mut dst, w, h);
            for (i, &v) in dst.iter().enumerate() {
                assert!((v - 3.25).abs() < 1e-3, "gaussian_blur_sigma1_into stale/wrong at w={w} i={i}: {v}");
            }
        }
    }
}
