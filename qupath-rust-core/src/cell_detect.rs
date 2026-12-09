// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Pure-Rust high-speed Watershed Cell Detection engine matching QuPath v0.7.0's
//! `WatershedCellDetection` pipeline and measurement schemas:
//!
//! 1. Optional median filter (`median_radius_px > 0`)
//! 2. Background estimation (`background_radius_px > 0`): O(1)-per-pixel van Herk / Gil-Werman
//!    octagonal morphological erosion + Luc Vincent hybrid raster/FIFO opening-by-reconstruction
//!    (or local octagonal opening when `background_by_reconstruction == false`)
//! 3. Separable Gaussian blur (`sigma_px`) + 3×3 Laplacian (`LoG`)
//! 4. H-maxima (`h = 0.001`) + O(N) 2048-bucket descending watershed on `LoG > 0`
//! 5. Single-pass mean-intensity basin filter + touching-basin merge + hole fill
//! 6. Optional shape splitting (`watershed_post_process`): exact O(N) Felzenszwalb-Huttenlocher
//!    Euclidean Distance Transform (EDT) + H-maxima + dam-line watershed
//! 7. Optional boundary refinement (`sigma_px > 1.5`: `LoG(1.0) > 0` refinement)
//! 8. 4-connected nucleus labeling + area/mean filtering
//! 9. Exact O(N) Felzenszwalb-Huttenlocher nearest-seed Euclidean Voronoi cell expansion
//! 10. Tight-bbox boundary contour tracing, optional QuPath smoothing + RDP simplification,
//!     exact shape statistics, and fused multi-channel compartment intensity measurements
//!     supporting both QuPath Classic (`WatershedCellDetection`, 153 features for 10 ch) and
//!     QuPath 0.5+ Extended (`ObjectMeasurements`, 213 features incl. Membrane + Median).

use std::collections::VecDeque;

/// Measurement naming & compartment schema produced by `detect_cells_in_tile`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MeasurementSchemaMode {
    /// Classic QuPath `WatershedCellDetection` schema:
    /// 13 shape + 14×C intensity (`Nucleus: <Ch> {mean, sum, std dev, max, min, range}`,
    /// `Cytoplasm: <Ch> {mean, std dev, max, min}`, `Cell: <Ch> {mean, std dev, max, min}`).
    Classic,
    /// QuPath 0.5+ `ObjectMeasurements` schema (matches StarDist / `object_classifiers_fixed`):
    /// 13 shape (`µm^2`, `µm`, `Solidity`) + 20×C intensity (`<Ch>: {Nucleus,Cytoplasm,Membrane,Cell}:
    /// {Mean,Median,Min,Max,Std.Dev.}`).
    Extended,
}

/// Parameters for tile-level watershed cell detection (in working-resolution pixels, plus
/// `pixel_size_um` for calibrated measurements and `downsample` for full-res slide coordinates).
#[derive(Clone, Debug)]
pub struct CellDetectTileParams {
    /// Downsample factor from full-resolution slide coordinates to working tile pixels (`>= 1.0`).
    pub downsample: f64,
    /// Calibrated physical pixel size in µm/px at working resolution (`<= 0.0` if uncalibrated).
    pub pixel_size_um: f64,
    /// Background estimation radius in working pixels (`<= 0.0` disables background subtraction).
    pub background_radius_px: f64,
    /// `true` = opening-by-reconstruction (QuPath default); `false` = local morphological opening.
    pub background_by_reconstruction: bool,
    /// Optional median pre-filter radius in working pixels (`<= 0.0` disables).
    pub median_radius_px: f64,
    /// Gaussian smoothing sigma in working pixels for LoG detection.
    pub sigma_px: f64,
    /// Minimum nucleus area in working pixels² (`<= 0.0` disables lower bound).
    pub min_area_px: f64,
    /// Maximum nucleus area in working pixels² (`<= 0.0` disables upper bound).
    pub max_area_px: f64,
    /// Minimum mean intensity of background-subtracted detection channel inside a nucleus.
    pub threshold: f64,
    /// Split merged/touching nuclei by Euclidean distance transform watershed.
    pub watershed_post_process: bool,
    /// Cell expansion distance from nucleus boundary in working pixels (`<= 0.0` = nuclei only).
    pub cell_expansion_px: f64,
    /// Include separate nucleus ROI inside cell objects (when `cell_expansion_px > 0`).
    pub include_nuclei: bool,
    /// Smooth & simplify detected nucleus/cell polygon boundaries.
    pub smooth_boundaries: bool,
    /// Compute shape + multi-channel intensity measurements.
    pub make_measurements: bool,
    /// Output measurement naming/compartment schema.
    pub schema_mode: MeasurementSchemaMode,
}

/// One detected cell (or nucleus-only detection) in full-resolution slide coordinates.
#[derive(Clone, Debug)]
pub struct DetectedCell {
    /// Cell outer polygon vertices in full-resolution slide coordinates `[x0, y0, x1, y1, ...]`.
    pub cell_verts: Vec<f32>,
    /// Nucleus polygon vertices in full-resolution slide coordinates (empty if `!include_nuclei`
    /// or `cell_expansion_px <= 0`).
    pub nuc_verts: Vec<f32>,
    /// Bounding box `[min_x, min_y, max_x, max_y]` in full-resolution slide coordinates.
    pub bbox: [f32; 4],
    /// Cell centroid `[cx, cy]` in full-resolution slide coordinates.
    pub centroid: [f32; 2],
    /// Cell area in full-resolution `px²`.
    pub area_px: f32,
    /// Cell perimeter in full-resolution `px`.
    pub perimeter_px: f32,
    /// True when this detection represents a cell (with nucleus), false for nucleus-only.
    pub is_cell: bool,
    /// Dense measurement values ordered identically to `build_measurement_schema(...)`.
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

/// Run Watershed Cell Detection on a single `(w × h)` working tile.
///
/// - `origin_x`, `origin_y`: top-left corner of the tile in working-resolution coordinates.
/// - `core`: non-overlapping ownership rectangle `[cx0, cy0, cx1, cy1]` in **local tile pixels**
///   (`0..w`, `0..h`); only cells whose nucleus centroid falls inside `core` (and inside `roi_mask`
///   if provided) are returned, guaranteeing zero duplicate cells across adjacent tiles.
/// - `det_plane`: detection channel pixels (`w * h` `f32` values).
/// - `meas_planes`: optional slice of all measurement channel planes (`&[&[f32]]`, each `w * h`),
///   used only when `params.make_measurements == true`.
/// - `roi_mask`: optional binary mask (`w * h`, `1` = inside target annotation, `0` = outside).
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
    let n_pix = w * h;
    if w < 3 || h < 3 || det_plane.len() < n_pix {
        return Vec::new();
    }
    if let Some(m) = roi_mask {
        if m.len() < n_pix || !m.iter().any(|&v| v != 0) {
            return Vec::new();
        }
    }

    // Sanitize NaN/Inf in detection plane into working buffer
    let mut work: Vec<f32> = det_plane[..n_pix]
        .iter()
        .map(|&v| if v.is_finite() { v } else { 0.0 })
        .collect();

    // Stage 1: Optional median filter
    if params.median_radius_px >= 0.5 {
        let r = (params.median_radius_px.round() as usize).clamp(1, 7);
        work = median_filter_f32(&work, w, h, r);
    }

    // Stage 2: Optional background subtraction (van Herk octagonal erosion + reconstruction / opening)
    let sub: Vec<f32> = if params.background_radius_px >= 1.0 {
        let r = (params.background_radius_px.round() as usize).clamp(1, 64);
        let mut bg = octagonal_erode_f32(&work, w, h, r);
        if params.background_by_reconstruction {
            morph_reconstruct_f32_inplace(&mut bg, &work, w, h, true);
        } else {
            bg = octagonal_dilate_f32(&bg, w, h, r);
        }
        let mut s = vec![0.0f32; n_pix];
        for i in 0..n_pix {
            s[i] = work[i] - bg[i];
        }
        s
    } else {
        work.clone()
    };

    // Stage 3: Separable Gaussian blur + 3×3 Laplacian (LoG)
    let sigma = params.sigma_px.max(0.5) as f32;
    let blurred = gaussian_blur_f32_serial(&sub, w, h, sigma);
    let mut log_img = vec![0.0f32; n_pix];
    let mut bp_log = vec![0u8; n_pix];
    let mut max_log = 0.0f32;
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
                if v > max_log {
                    max_log = v;
                }
            }
        }
    }
    if max_log <= 0.0 {
        return Vec::new();
    }

    // Stage 4: H-maxima (h = 0.001) + 4-connected seed labeling + O(N) bucketed descending watershed
    let h_tol = (max_log * 1e-4).clamp(1e-4, 0.001);
    let seeds_mask = find_regional_maxima_pos(&log_img, w, h, h_tol);
    let (mut ws_labels, n_seeds) = label_connected_4(&seeds_mask, w, h);
    if n_seeds == 0 {
        return Vec::new();
    }
    watershed_descending_buckets(&log_img, &mut ws_labels, w, h, max_log, false);

    // Stage 5: Single-pass mean-intensity basin filter + touching-basin merge + hole fill
    let mut sum_basin = vec![0.0f64; n_seeds + 1];
    let mut cnt_basin = vec![0u32; n_seeds + 1];
    for i in 0..n_pix {
        let lbl = ws_labels[i] as usize;
        if lbl > 0 {
            sum_basin[lbl] += sub[i] as f64;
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

    let mut bp = vec![0u8; n_pix];
    for i in 0..n_pix {
        let lbl = ws_labels[i] as usize;
        if lbl > 0 && keep_basin[lbl] != 0 {
            bp[i] = 1;
        }
    }

    // Merge touching kept basins inside LoG > 0 (`3×3 MAX(bp) & bp_log`)
    let mut bp_merged = vec![0u8; n_pix];
    for y in 0..h {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        for x in 0..w {
            let idx = y * w + x;
            if bp_log[idx] == 0 {
                continue;
            }
            if bp[idx] != 0 {
                bp_merged[idx] = 1;
                continue;
            }
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let mut hit = 0u8;
            'nb: for ny in ym..=yp {
                let row = ny * w;
                for nx in xm..=xp {
                    if bp[row + nx] != 0 {
                        hit = 1;
                        break 'nb;
                    }
                }
            }
            bp_merged[idx] = hit;
        }
    }
    bp = bp_merged;
    fill_holes_binary(&mut bp, w, h);

    // Stage 6: Split by shape (`watershed_post_process == true`) via exact Felzenszwalb EDT + dams
    if params.watershed_post_process {
        let edt = exact_edt_binary(&bp, w, h);
        let max_edt = edt.iter().copied().fold(0.0f32, f32::max);
        if max_edt > 1.0 {
            let edt_maxima = find_regional_maxima_pos(&edt, w, h, 0.5);
            let (mut edt_labels, n_edt_seeds) = label_connected_8(&edt_maxima, w, h);
            if n_edt_seeds > 1 {
                watershed_descending_buckets(&edt, &mut edt_labels, w, h, max_edt, true);
                for i in 0..n_pix {
                    if bp[i] != 0 && edt_labels[i] == 0 {
                        bp[i] = 0; // watershed dam splits touching nuclei
                    }
                }
            }
        }
    }

    // Mask out pixels outside target annotation ROI (if provided)
    if let Some(m) = roi_mask {
        for i in 0..n_pix {
            if m[i] == 0 {
                bp[i] = 0;
            }
        }
    }

    // Stage 7: Minor boundary refinement (`sigma_px > 1.5`, exact QuPath step)
    if params.sigma_px > 1.5 {
        let fine_blur = gaussian_blur_f32_serial(&work, w, h, 1.0);
        let mut bp_eroded = vec![0u8; n_pix];
        let mut bp_refined = vec![0u8; n_pix];
        for y in 0..h {
            let ym = y.saturating_sub(1) * w;
            let y0 = y * w;
            let yp = (y + 1).min(h - 1) * w;
            for x in 0..w {
                let idx = y0 + x;
                if bp[idx] == 0 {
                    continue;
                }
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);
                // 3×3 MIN of bp
                let mut all_on = true;
                'er: for ny in y.saturating_sub(1)..=(y + 1).min(h - 1) {
                    let r = ny * w;
                    for nx in xm..=xp {
                        if bp[r + nx] == 0 {
                            all_on = false;
                            break 'er;
                        }
                    }
                }
                if all_on {
                    bp_eroded[idx] = 1;
                    bp_refined[idx] = 1;
                } else {
                    let c = fine_blur[idx];
                    let lap = 4.0 * c
                        - fine_blur[y0 + xm]
                        - fine_blur[y0 + xp]
                        - fine_blur[ym + x]
                        - fine_blur[yp + x];
                    if lap > 0.0 {
                        bp_refined[idx] = 1;
                    }
                }
            }
        }
        bp = bp_refined;
    }

    // Stage 8: Final 4-connected nucleus labeling + area & mean filtering
    let (raw_nuc_labels, n_raw_nuc) = label_connected_4(&bp, w, h);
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
            let lbl = raw_nuc_labels[row + x] as usize;
            if lbl > 0 {
                raw_area[lbl] += 1;
                raw_sum[lbl] += sub[row + x] as f64;
                raw_sx[lbl] += x as f64 + 0.5;
                raw_sy[lbl] += yf;
            }
        }
    }

    // Compact valid nuclei (including halo nuclei so Voronoi expansion near borders is exact!)
    let mut remap = vec![0u32; n_raw_nuc + 1];
    let mut n_nuc = 0usize;
    let mut nuc_owned = vec![false]; // 1-indexed
    let mut nuc_bbox: Vec<[usize; 4]> = vec![[0; 4]]; // [min_x, min_y, max_x, max_y]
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

    let mut nuc_labels = vec![0u32; n_pix];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let old = raw_nuc_labels[row + x] as usize;
            if old > 0 {
                let nl = remap[old];
                if nl > 0 {
                    nuc_labels[row + x] = nl;
                    let bb = &mut nuc_bbox[nl as usize];
                    if x < bb[0] { bb[0] = x; }
                    if y < bb[1] { bb[1] = y; }
                    if x > bb[2] { bb[2] = x; }
                    if y > bb[3] { bb[3] = y; }
                }
            }
        }
    }

    // Stage 9: Exact O(N) Felzenszwalb-Huttenlocher nearest-seed Euclidean Voronoi cell expansion
    let has_expansion = params.cell_expansion_px > 0.0;
    let cell_labels: Vec<u32> = if has_expansion {
        let mut cl = exact_voronoi_expand(&nuc_labels, w, h, params.cell_expansion_px as f32);
        if let Some(m) = roi_mask {
            for i in 0..n_pix {
                if m[i] == 0 {
                    cl[i] = 0;
                }
            }
        }
        cl
    } else {
        nuc_labels.clone()
    };

    // Map owned nuclei to dense `0..n_owned` indices & compute tight cell bboxes
    let mut owned_ids: Vec<u32> = Vec::new();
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
    // Track 2nd-order pixel moments for exact Eccentricity & pixel counts
    let mut nuc_mom = vec![PixelMoments::default(); n_owned];
    let mut cell_mom = vec![PixelMoments::default(); n_owned];
    for y in 0..h {
        let row = y * w;
        let yf = y as f64 + 0.5;
        for x in 0..w {
            let idx = row + x;
            let cl = cell_labels[idx] as usize;
            if cl == 0 {
                continue;
            }
            let oi = label_to_owned[cl];
            if oi == u32::MAX {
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
            if nuc_labels[idx] as usize == cl {
                nuc_mom[ou].add(xf, yf);
            }
        }
    }

    // Stage 10: Multi-channel intensity accumulation (fused single pass per channel!)
    let n_ch = if params.make_measurements { meas_planes.len() } else { 0 };
    let classic_stats = if params.make_measurements && params.schema_mode == MeasurementSchemaMode::Classic {
        Some(compute_classic_channel_stats(
            w,
            h,
            &nuc_labels,
            &cell_labels,
            &label_to_owned,
            n_owned,
            meas_planes,
            has_expansion,
            params.include_nuclei,
        ))
    } else {
        None
    };
    let extended_stats = if params.make_measurements && params.schema_mode == MeasurementSchemaMode::Extended {
        Some(compute_extended_channel_stats(
            w,
            h,
            &nuc_labels,
            &cell_labels,
            &label_to_owned,
            n_owned,
            meas_planes,
            has_expansion,
            params.include_nuclei,
        ))
    } else {
        None
    };

    // Extract contours + shape stats + assemble `DetectedCell` list
    let ds = params.downsample as f32;
    let ox = origin_x as f32;
    let oy = origin_y as f32;
    let px_um = if params.pixel_size_um > 0.0 {
        params.pixel_size_um
    } else {
        1.0
    };
    let px_um2 = px_um * px_um;
    let has_um = params.pixel_size_um > 0.0;
    let simp_eps = (params.downsample.sqrt() * 0.5) as f32;

    let mut out = Vec::with_capacity(n_owned);
    for ou in 0..n_owned {
        let lbl = owned_ids[ou];
        if cell_mom[ou].count == 0 {
            continue;
        }
        let nbb = nuc_bbox[lbl as usize];
        let cbb = cell_bbox[ou];

        let raw_nuc_ring = trace_label_outer_ring(&nuc_labels, w, h, lbl, nbb);
        if raw_nuc_ring.len() < 3 {
            continue;
        }
        let nuc_ring_local = if params.smooth_boundaries {
            smooth_and_simplify_ring(&raw_nuc_ring, simp_eps)
        } else {
            raw_nuc_ring
        };

        let cell_ring_local = if has_expansion {
            let raw_cell_ring = trace_label_outer_ring(&cell_labels, w, h, lbl, cbb);
            if raw_cell_ring.len() < 3 {
                nuc_ring_local.clone()
            } else if params.smooth_boundaries {
                smooth_and_simplify_ring(&raw_cell_ring, simp_eps)
            } else {
                raw_cell_ring
            }
        } else {
            nuc_ring_local.clone()
        };

        let nuc_shape = compute_ring_shape(&nuc_ring_local, &nuc_mom[ou], px_um, px_um2);
        let cell_shape = if has_expansion {
            compute_ring_shape(&cell_ring_local, &cell_mom[ou], px_um, px_um2)
        } else {
            nuc_shape
        };

        // Transform local working pixels -> full-resolution slide coordinates
        let mut cell_verts = Vec::with_capacity(cell_ring_local.len() * 2);
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;
        for &[lx, ly] in &cell_ring_local {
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
            let mut nv = Vec::with_capacity(nuc_ring_local.len() * 2);
            for &[lx, ly] in &nuc_ring_local {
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

        // Pack measurements matching `build_measurement_schema`
        let mut meas_vec = Vec::new();
        if params.make_measurements {
            match params.schema_mode {
                MeasurementSchemaMode::Classic => {
                    let st = classic_stats.as_ref().unwrap();
                    if params.include_nuclei || !has_expansion {
                        meas_vec.push(nuc_shape.area_cal as f32);
                        meas_vec.push(nuc_shape.perim_cal as f32);
                        meas_vec.push(nuc_shape.circularity as f32);
                        meas_vec.push(nuc_shape.max_caliper as f32);
                        meas_vec.push(nuc_shape.min_caliper as f32);
                        meas_vec.push(nuc_shape.eccentricity as f32);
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
                    if has_expansion {
                        meas_vec.push(cell_shape.area_cal as f32);
                        meas_vec.push(cell_shape.perim_cal as f32);
                        meas_vec.push(cell_shape.circularity as f32);
                        meas_vec.push(cell_shape.max_caliper as f32);
                        meas_vec.push(cell_shape.min_caliper as f32);
                        meas_vec.push(cell_shape.eccentricity as f32);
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
                    let st = extended_stats.as_ref().unwrap();
                    let _ = has_um;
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

// ============================================================================
// Fast O(1)-per-pixel van Herk / Gil-Werman Morphological Filters
// ============================================================================

/// 1D sliding minimum over window `2*r + 1` in O(N) using van Herk / Gil-Werman prefix/suffix blocks.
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
    for i in 0..n {
        let lo = i.saturating_sub(r);
        let hi = (i + r).min(last);
        dst[i] = if lo / k == hi / k {
            // Same block (only possible at clamped boundaries)
            if lo % k == 0 { prefix[hi] } else { suffix[lo].min(prefix[hi]) }
        } else {
            suffix[lo].min(prefix[hi])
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
    for i in 0..n {
        let lo = i.saturating_sub(r);
        let hi = (i + r).min(last);
        dst[i] = if lo / k == hi / k {
            if lo % k == 0 { prefix[hi] } else { suffix[lo].max(prefix[hi]) }
        } else {
            suffix[lo].max(prefix[hi])
        };
    }
}

/// Octagonal morphological erosion approximating a disk of radius `r` in O(1) ops/pixel:
/// H/V square pass of radius `r_hv` + ±45° diagonal pass of radius `r_diag`
/// (`r_hv = round(r * 0.586)`, `r_diag = round(r * 0.414)` so H/V reach = `r_hv + r_diag ≈ r`
/// and diagonal reach = `sqrt(2) * r_diag + r_hv ≈ 1.0 * r`!).
fn octagonal_erode_f32(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let r_diag = ((r as f64) * 0.4142).round() as usize;
    let r_hv = r.saturating_sub(r_diag).max(1);
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let max_dim = w.max(h);
    let mut line_in = vec![0.0f32; max_dim];
    let mut line_out = vec![0.0f32; max_dim];
    let mut pre = vec![0.0f32; max_dim];
    let mut suf = vec![0.0f32; max_dim];

    // Horizontal
    for y in 0..h {
        let row = y * w;
        sliding_min_1d(&src[row..row + w], &mut tmp[row..row + w], r_hv, &mut pre[..w], &mut suf[..w]);
    }
    // Vertical
    for x in 0..w {
        for y in 0..h {
            line_in[y] = tmp[y * w + x];
        }
        sliding_min_1d(&line_in[..h], &mut line_out[..h], r_hv, &mut pre[..h], &mut suf[..h]);
        for y in 0..h {
            out[y * w + x] = line_out[y];
        }
    }
    if r_diag == 0 {
        return out;
    }
    // +45° diagonals (dx = +1, dy = +1)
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
    // -45° diagonals (dx = -1, dy = +1)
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
    out
}

fn octagonal_dilate_f32(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let r_diag = ((r as f64) * 0.4142).round() as usize;
    let r_hv = r.saturating_sub(r_diag).max(1);
    let mut tmp = vec![0.0f32; w * h];
    let mut out = vec![0.0f32; w * h];
    let max_dim = w.max(h);
    let mut line_in = vec![0.0f32; max_dim];
    let mut line_out = vec![0.0f32; max_dim];
    let mut pre = vec![0.0f32; max_dim];
    let mut suf = vec![0.0f32; max_dim];

    for y in 0..h {
        let row = y * w;
        sliding_max_1d(&src[row..row + w], &mut tmp[row..row + w], r_hv, &mut pre[..w], &mut suf[..w]);
    }
    for x in 0..w {
        for y in 0..h {
            line_in[y] = tmp[y * w + x];
        }
        sliding_max_1d(&line_in[..h], &mut line_out[..h], r_hv, &mut pre[..h], &mut suf[..h]);
        for y in 0..h {
            out[y * w + x] = line_out[y];
        }
    }
    if r_diag == 0 {
        return out;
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
    out
}

fn median_filter_f32(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut offsets: Vec<(isize, isize)> = Vec::new();
    let r2 = (r * r) as isize;
    for dy in -(r as isize)..=(r as isize) {
        for dx in -(r as isize)..=(r as isize) {
            if dx * dx + dy * dy <= r2 {
                offsets.push((dx, dy));
            }
        }
    }
    let mut out = vec![0.0f32; w * h];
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
    out
}

/// Luc Vincent hybrid raster + anti-raster + deduplicated FIFO morphological reconstruction.
fn morph_reconstruct_f32_inplace(marker: &mut [f32], mask: &[f32], w: usize, h: usize, c8: bool) {
    let n_pix = w * h;
    for i in 0..n_pix {
        if marker[i] > mask[i] {
            marker[i] = mask[i];
        }
    }
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let idx = row + x;
            let mk = mask[idx];
            if mk == 0.0 && marker[idx] == 0.0 {
                continue;
            }
            let mut m = marker[idx];
            if x > 0 { m = m.max(marker[idx - 1]); }
            if y > 0 {
                let up = idx - w;
                m = m.max(marker[up]);
                if c8 {
                    if x > 0 { m = m.max(marker[up - 1]); }
                    if x + 1 < w { m = m.max(marker[up + 1]); }
                }
            }
            marker[idx] = m.min(mk);
        }
    }
    let mut in_queue = vec![0u8; n_pix];
    let mut queue: VecDeque<u32> = VecDeque::with_capacity(n_pix / 16);
    for y in (0..h).rev() {
        let row = y * w;
        for x in (0..w).rev() {
            let idx = row + x;
            let mk = mask[idx];
            if mk == 0.0 && marker[idx] == 0.0 {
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
                queue.push_back(idx as u32);
            }
        }
    }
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
}

/// Fast single-thread separable Gaussian blur (intended to run per tile inside outer Rayon pool).
fn gaussian_blur_f32_serial(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    if sigma <= 0.0 {
        return src.to_vec();
    }
    let radius = (sigma * 3.0).ceil().max(1.0) as usize;
    let klen = radius * 2 + 1;
    let mut kernel = vec![0.0f32; klen];
    let inv_2s2 = 1.0 / (2.0 * sigma * sigma);
    let mut sum = 0.0f32;
    for i in 0..klen {
        let d = (i as isize - radius as isize) as f32;
        let v = (-d * d * inv_2s2).exp();
        kernel[i] = v;
        sum += v;
    }
    for v in &mut kernel {
        *v /= sum;
    }

    // Horizontal pass (split border/interior so inner loop auto-vectorizes cleanly)
    let mut tmp = vec![0.0f32; w * h];
    let wi = w as isize - 1;
    let r_i = radius as isize;
    for y in 0..h {
        let in_row = &src[y * w..(y + 1) * w];
        let out_row = &mut tmp[y * w..(y + 1) * w];
        let left_end = radius.min(w);
        for x in 0..left_end {
            let mut acc = 0.0f32;
            for k in 0..klen {
                let sx = (x as isize + k as isize - r_i).clamp(0, wi) as usize;
                acc += in_row[sx] * kernel[k];
            }
            out_row[x] = acc;
        }
        if w > radius * 2 {
            let right_start = w - radius;
            for x in left_end..right_start {
                let base = x - radius;
                let mut acc = 0.0f32;
                for k in 0..klen {
                    acc += in_row[base + k] * kernel[k];
                }
                out_row[x] = acc;
            }
            for x in right_start..w {
                let mut acc = 0.0f32;
                for k in 0..klen {
                    let sx = (x as isize + k as isize - r_i).clamp(0, wi) as usize;
                    acc += in_row[sx] * kernel[k];
                }
                out_row[x] = acc;
            }
        }
    }

    // Vertical pass (row-major accumulation so inner x loop is contiguous SIMD FMA!)
    let mut dst = vec![0.0f32; w * h];
    let hi = h as isize - 1;
    for y in 0..h {
        let out_row = &mut dst[y * w..(y + 1) * w];
        for k in 0..klen {
            let sy = (y as isize + k as isize - r_i).clamp(0, hi) as usize;
            let wt = kernel[k];
            let in_row = &tmp[sy * w..(sy + 1) * w];
            for x in 0..w {
                out_row[x] += in_row[x] * wt;
            }
        }
    }
    dst
}

/// Find positive regional maxima via H-maxima (`recon = reconstruct(img - h_tol, img)`).
fn find_regional_maxima_pos(img: &[f32], w: usize, h: usize, h_tol: f32) -> Vec<u8> {
    let n = w * h;
    let mut marker = vec![0.0f32; n];
    for i in 0..n {
        let v = img[i];
        if v > h_tol {
            marker[i] = v - h_tol;
        }
    }
    morph_reconstruct_f32_inplace(&mut marker, img, w, h, false);
    let mut out = vec![0u8; n];
    for i in 0..n {
        if img[i] > 0.0 && img[i] > marker[i] {
            out[i] = 1;
        }
    }
    out
}

fn label_connected_4(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, usize) {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut stack: Vec<usize> = Vec::with_capacity(256);
    let mut next_lbl = 0u32;
    for i in 0..n {
        if mask[i] == 0 || labels[i] != 0 {
            continue;
        }
        next_lbl += 1;
        labels[i] = next_lbl;
        stack.push(i);
        while let Some(cur) = stack.pop() {
            let x = cur % w;
            let y = cur / w;
            if x > 0 {
                let nb = cur - 1;
                if mask[nb] != 0 && labels[nb] == 0 {
                    labels[nb] = next_lbl;
                    stack.push(nb);
                }
            }
            if x + 1 < w {
                let nb = cur + 1;
                if mask[nb] != 0 && labels[nb] == 0 {
                    labels[nb] = next_lbl;
                    stack.push(nb);
                }
            }
            if y > 0 {
                let nb = cur - w;
                if mask[nb] != 0 && labels[nb] == 0 {
                    labels[nb] = next_lbl;
                    stack.push(nb);
                }
            }
            if y + 1 < h {
                let nb = cur + w;
                if mask[nb] != 0 && labels[nb] == 0 {
                    labels[nb] = next_lbl;
                    stack.push(nb);
                }
            }
        }
    }
    (labels, next_lbl as usize)
}

fn label_connected_8(mask: &[u8], w: usize, h: usize) -> (Vec<u32>, usize) {
    let n = w * h;
    let mut labels = vec![0u32; n];
    let mut stack: Vec<usize> = Vec::with_capacity(256);
    let mut next_lbl = 0u32;
    for i in 0..n {
        if mask[i] == 0 || labels[i] != 0 {
            continue;
        }
        next_lbl += 1;
        labels[i] = next_lbl;
        stack.push(i);
        while let Some(cur) = stack.pop() {
            let x = cur % w;
            let y = cur / w;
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
    (labels, next_lbl as usize)
}

/// Fast O(N) 2048-bucket descending watershed on positive pixels `surface[i] > 0.0`.
/// When `insert_dams == true`, pixels adjacent to two distinct labels become watershed dams (`0`),
/// cleanly splitting touching nuclei into disjoint 4-connected components.
fn watershed_descending_buckets(
    surface: &[f32],
    labels: &mut [u32],
    w: usize,
    h: usize,
    max_val: f32,
    insert_dams: bool,
) {
    if max_val <= 0.0 {
        return;
    }
    const N_BUCKETS: usize = 2048;
    const DAM: u32 = u32::MAX;
    let scale = (N_BUCKETS - 1) as f32 / max_val;
    let n = w * h;
    let mut in_q = vec![0u8; n];
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); N_BUCKETS];

    let mut top_b = 0usize;
    // Seed initial frontier: all unlabeled positive pixels 4-adjacent to a seed label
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
                    buckets[b].push(nb as u32);
                    if b > top_b { top_b = b; }
                }
            };
            if x > 0 { try_push(idx - 1); }
            if x + 1 < w { try_push(idx + 1); }
            if y > 0 { try_push(idx - w); }
            if y + 1 < h { try_push(idx + w); }
        }
    }

    let mut b = top_b;
    loop {
        while let Some(idx_u32) = buckets[b].pop() {
            let idx = idx_u32 as usize;
            if labels[idx] != 0 {
                continue;
            }
            let x = idx % w;
            let y = idx / w;
            // Find neighbor label(s)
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

            // Push unlabeled 4-neighbors
            let mut push_nb = |nb: usize| {
                if labels[nb] == 0 && surface[nb] > 0.0 && in_q[nb] == 0 {
                    in_q[nb] = 1;
                    let nb_b = ((surface[nb] * scale) as usize).min(N_BUCKETS - 1);
                    buckets[nb_b].push(nb as u32);
                    if nb_b > b {
                        // Bucket can be higher if saddle climbed slightly; re-visit cleanly
                    }
                }
            };
            if x > 0 { push_nb(idx - 1); }
            if x + 1 < w { push_nb(idx + 1); }
            if y > 0 { push_nb(idx - w); }
            if y + 1 < h { push_nb(idx + w); }
            // Check if any pushed neighbor went to a higher bucket
            if x > 0 && in_q[idx - 1] != 0 && labels[idx - 1] == 0 {
                let nb_b = ((surface[idx - 1] * scale) as usize).min(N_BUCKETS - 1);
                if nb_b > b { b = nb_b; }
            }
            if x + 1 < w && in_q[idx + 1] != 0 && labels[idx + 1] == 0 {
                let nb_b = ((surface[idx + 1] * scale) as usize).min(N_BUCKETS - 1);
                if nb_b > b { b = nb_b; }
            }
            if y > 0 && in_q[idx - w] != 0 && labels[idx - w] == 0 {
                let nb_b = ((surface[idx - w] * scale) as usize).min(N_BUCKETS - 1);
                if nb_b > b { b = nb_b; }
            }
            if y + 1 < h && in_q[idx + w] != 0 && labels[idx + w] == 0 {
                let nb_b = ((surface[idx + w] * scale) as usize).min(N_BUCKETS - 1);
                if nb_b > b { b = nb_b; }
            }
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

/// Fill interior background holes (`0`s unreachable from tile border) in a binary mask.
fn fill_holes_binary(bp: &mut [u8], w: usize, h: usize) {
    let n = w * h;
    let mut vis = vec![0u8; n];
    let mut stack: Vec<usize> = Vec::with_capacity((w + h) * 2);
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
    while let Some(cur) = stack.pop() {
        let x = cur % w;
        let y = cur / w;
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

/// Exact Euclidean Distance Transform of binary mask `bp`: distance from each `bp[i] != 0` pixel
/// to the nearest `bp[j] == 0` pixel (or tile border if image is all-on).
fn exact_edt_binary(bp: &[u8], w: usize, h: usize) -> Vec<f32> {
    let n = w * h;
    let inf = 1.0e20f32;
    let mut g = vec![inf; n];

    // Pass 1 (columns): vertical squared distance to nearest background (0) pixel
    for x in 0..w {
        let mut d = if bp[x] == 0 { 0usize } else { h + w + 1 };
        g[x] = if d == 0 { 0.0 } else { inf };
        for y in 1..h {
            let idx = y * w + x;
            if bp[idx] == 0 {
                d = 0;
                g[idx] = 0.0;
            } else {
                d += 1;
                if d < h + w {
                    let df = d as f32;
                    g[idx] = df * df;
                }
            }
        }
        let mut d = if bp[(h - 1) * w + x] == 0 { 0usize } else { h + w + 1 };
        for y in (0..h.saturating_sub(1)).rev() {
            let idx = y * w + x;
            if bp[idx] == 0 {
                d = 0;
                g[idx] = 0.0;
            } else {
                d += 1;
                if d < h + w {
                    let df = d as f32;
                    let d2 = df * df;
                    if d2 < g[idx] {
                        g[idx] = d2;
                    }
                }
            }
        }
    }

    // Pass 2 (rows): 1D Felzenszwalb lower envelope of parabolas
    let mut out = vec![0.0f32; n];
    let mut v = vec![0usize; w];
    let mut z = vec![0.0f32; w + 1];
    for y in 0..h {
        let row = y * w;
        let f = &g[row..row + w];
        let mut k = 0usize;
        let mut has_any = false;
        for q in 0..w {
            if f[q] >= inf * 0.5 {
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
            let fq = f[q];
            loop {
                let vk = v[k];
                let vkf = vk as f32;
                let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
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
            let d2 = dx * dx + f[vk];
            out[row + q] = d2.sqrt();
        }
    }
    out
}

/// Exact O(N) nearest-seed Euclidean Voronoi expansion from `nuc_labels` (`> 0`) up to
/// `max_radius` pixels using Felzenszwalb-Huttenlocher 2-pass lower-envelope parabolas.
fn exact_voronoi_expand(nuc_labels: &[u32], w: usize, h: usize, max_radius: f32) -> Vec<u32> {
    let n = w * h;
    let max_r2 = max_radius * max_radius;
    let max_r_i = max_radius.ceil() as usize;
    let inf = 1.0e20f32;

    // Pass 1 (columns): vertical squared distance + nearest vertical seed label
    let mut g = vec![inf; n];
    let mut col_lbl = vec![0u32; n];
    for x in 0..w {
        let mut last_y = usize::MAX;
        let mut last_l = 0u32;
        for y in 0..h {
            let idx = y * w + x;
            let l = nuc_labels[idx];
            if l != 0 {
                last_y = y;
                last_l = l;
                g[idx] = 0.0;
                col_lbl[idx] = l;
            } else if last_y != usize::MAX {
                let dy = y - last_y;
                if dy <= max_r_i {
                    let dyf = dy as f32;
                    g[idx] = dyf * dyf;
                    col_lbl[idx] = last_l;
                }
            }
        }
        let mut next_y = usize::MAX;
        let mut next_l = 0u32;
        for y in (0..h).rev() {
            let idx = y * w + x;
            let l = nuc_labels[idx];
            if l != 0 {
                next_y = y;
                next_l = l;
            } else if next_y != usize::MAX {
                let dy = next_y - y;
                if dy <= max_r_i {
                    let dyf = dy as f32;
                    let d2 = dyf * dyf;
                    if d2 < g[idx] {
                        g[idx] = d2;
                        col_lbl[idx] = next_l;
                    }
                }
            }
        }
    }

    // Pass 2 (rows): lower envelope of parabolas carrying the winning seed label
    let mut out = vec![0u32; n];
    let mut v = vec![0usize; w];
    let mut z = vec![0.0f32; w + 1];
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
            let fq = f[q];
            loop {
                let vk = v[k];
                let vkf = vk as f32;
                let s = ((fq + qf * qf) - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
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
            let d2 = dx * dx + f[vk];
            if d2 <= max_r2 {
                out[row + q] = cl[vk];
            }
        }
    }
    out
}

// ============================================================================
// Tight-BBox Contour Tracing, Boundary Smoothing & Exact Shape Statistics
// ============================================================================

/// Trace the exact outer boundary polygon of `target_lbl` inside its tight bbox `[x0, y0, x1, y1]`.
fn trace_label_outer_ring(
    labels: &[u32],
    w: usize,
    _h: usize,
    target_lbl: u32,
    bbox: [usize; 4],
) -> Vec<[f32; 2]> {
    let [bx0, by0, bx1, by1] = bbox;
    if bx0 > bx1 || by0 > by1 {
        return Vec::new();
    }
    let bw = bx1 - bx0 + 1;
    let bh = by1 - by0 + 1;
    let gw = bw + 1;
    let gh = bh + 1;
    let mut edges = vec![0u8; gw * gh];

    for ly in 0..bh {
        let gy = by0 + ly;
        let row = gy * w;
        for lx in 0..bw {
            let gx = bx0 + lx;
            if labels[row + gx] != target_lbl {
                continue;
            }
            // Top edge (E: bit 0)
            if ly == 0 || labels[(gy - 1) * w + gx] != target_lbl {
                edges[ly * gw + lx] |= 1;
            }
            // Right edge (S: bit 1)
            if lx + 1 == bw || labels[row + gx + 1] != target_lbl {
                edges[ly * gw + lx + 1] |= 2;
            }
            // Bottom edge (W: bit 2)
            if ly + 1 == bh || labels[(gy + 1) * w + gx] != target_lbl {
                edges[(ly + 1) * gw + lx + 1] |= 4;
            }
            // Left edge (N: bit 3)
            if lx == 0 || labels[row + gx - 1] != target_lbl {
                edges[(ly + 1) * gw + lx] |= 8;
            }
        }
    }

    const DX: [isize; 4] = [1, 0, -1, 0];
    const DY: [isize; 4] = [0, 1, 0, -1];
    let mut best_ring: Vec<[f32; 2]> = Vec::new();
    let mut best_area = 0.0f64;
    let max_steps = (gw * gh * 4).max(16);

    for sy in 0..gh {
        for sx in 0..gw {
            while edges[sy * gw + sx] != 0 {
                let first_dir = edges[sy * gw + sx].trailing_zeros() as usize;
                edges[sy * gw + sx] &= !(1u8 << first_dir);
                let mut cx = (sx as isize + DX[first_dir]) as usize;
                let mut cy = (sy as isize + DY[first_dir]) as usize;
                let mut prev_dir = first_dir;
                let mut corners: Vec<[f32; 2]> = Vec::with_capacity(32);
                let mut steps = 0usize;
                while (cx != sx || cy != sy) && steps < max_steps {
                    steps += 1;
                    let idx = cy * gw + cx;
                    let bits = edges[idx];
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
                    edges[idx] &= !(1u8 << next_dir);
                    if next_dir != prev_dir {
                        corners.push([(bx0 + cx) as f32, (by0 + cy) as f32]);
                    }
                    cx = (cx as isize + DX[next_dir]) as usize;
                    cy = (cy as isize + DY[next_dir]) as usize;
                    prev_dir = next_dir;
                }
                if first_dir != prev_dir {
                    corners.push([(bx0 + sx) as f32, (by0 + sy) as f32]);
                }
                if corners.len() >= 3 {
                    let a = ring_signed_area(&corners);
                    if a > best_area {
                        best_area = a;
                        best_ring = corners;
                    }
                }
            }
        }
    }
    best_ring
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

fn smooth_and_simplify_ring(ring: &[[f32; 2]], eps: f32) -> Vec<[f32; 2]> {
    let n = ring.len();
    if n < 4 {
        return ring.to_vec();
    }
    // 1-pass midpoint / 3-point weighted smoothing (`0.25*prev + 0.5*cur + 0.25*next`), matching
    // QuPath's `smoothPolygonRoi` visual smoothness without shrinking nuclei noticeably.
    let mut smoothed = Vec::with_capacity(n);
    for i in 0..n {
        let p = ring[(i + n - 1) % n];
        let c = ring[i];
        let q = ring[(i + 1) % n];
        smoothed.push([
            0.25 * p[0] + 0.5 * c[0] + 0.25 * q[0],
            0.25 * p[1] + 0.5 * c[1] + 0.25 * q[1],
        ]);
    }
    simplify_ring_rdp(&smoothed, eps)
}

fn simplify_ring_rdp(ring: &[[f32; 2]], epsilon: f32) -> Vec<[f32; 2]> {
    let n = ring.len();
    if n <= 4 || epsilon <= 0.0 {
        return ring.to_vec();
    }
    let eps2 = epsilon * epsilon;
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let pa = ring[a];
        let pb = ring[b];
        let dx = pb[0] - pa[0];
        let dy = pb[1] - pa[1];
        let len_sq = dx * dx + dy * dy;
        let mut max_d2 = -1.0f32;
        let mut best_i = a;
        if len_sq <= 1e-12 {
            for (i, p) in ring.iter().enumerate().take(b).skip(a + 1) {
                let d2 = (p[0] - pa[0]).powi(2) + (p[1] - pa[1]).powi(2);
                if d2 > max_d2 { max_d2 = d2; best_i = i; }
            }
        } else {
            for (i, p) in ring.iter().enumerate().take(b).skip(a + 1) {
                let t = (((p[0] - pa[0]) * dx + (p[1] - pa[1]) * dy) / len_sq).clamp(0.0, 1.0);
                let px = pa[0] + t * dx;
                let py = pa[1] + t * dy;
                let d2 = (p[0] - px).powi(2) + (p[1] - py).powi(2);
                if d2 > max_d2 { max_d2 = d2; best_i = i; }
            }
        }
        if max_d2 > eps2 {
            keep[best_i] = true;
            stack.push((a, best_i));
            stack.push((best_i, b));
        }
    }
    let out: Vec<[f32; 2]> = ring
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| keep[i].then_some(p))
        .collect();
    if out.len() >= 3 { out } else { ring.to_vec() }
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
) -> RingShapeStats {
    let n = ring.len();
    let area_raw = ring_signed_area(ring).abs();
    let mut perim_raw = 0.0f64;
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        perim_raw += ((b[0] - a[0]) as f64).hypot((b[1] - a[1]) as f64);
    }
    let area_cal = area_raw * px_um2;
    let perim_cal = perim_raw * px_um;
    let circularity = if perim_raw > 1e-9 {
        (4.0 * std::f64::consts::PI * area_raw / (perim_raw * perim_raw)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    // Andrew's monotone chain convex hull for exact Solidity & Feret Max/Min caliper diameters
    let hull = convex_hull(ring);
    let hull_area = ring_signed_area(&hull).abs();
    let solidity = if hull_area > 1e-9 {
        (area_raw / hull_area).clamp(0.0, 1.0)
    } else {
        1.0
    };
    let (max_c_px, min_c_px) = hull_calipers(&hull);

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

fn convex_hull(pts: &[[f32; 2]]) -> Vec<[f32; 2]> {
    if pts.len() <= 3 {
        return pts.to_vec();
    }
    let mut sorted = pts.to_vec();
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    sorted.dedup();
    if sorted.len() <= 3 {
        return sorted;
    }
    #[inline(always)]
    fn cross(o: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f64 {
        (a[0] - o[0]) as f64 * (b[1] - o[1]) as f64
            - (a[1] - o[1]) as f64 * (b[0] - o[0]) as f64
    }
    let mut lower: Vec<[f32; 2]> = Vec::with_capacity(sorted.len());
    for &p in &sorted {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
            lower.pop();
        }
        lower.push(p);
    }
    let mut upper: Vec<[f32; 2]> = Vec::with_capacity(sorted.len());
    for &p in sorted.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
            upper.pop();
        }
        upper.push(p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

fn hull_calipers(hull: &[[f32; 2]]) -> (f64, f64) {
    let m = hull.len();
    if m < 2 {
        return (0.0, 0.0);
    }
    // Max Feret diameter: max pairwise distance over tiny convex hull (typically 6–14 vertices)
    let mut max_d2 = 0.0f64;
    for i in 0..m {
        for j in (i + 1)..m {
            let dx = (hull[i][0] - hull[j][0]) as f64;
            let dy = (hull[i][1] - hull[j][1]) as f64;
            let d2 = dx * dx + dy * dy;
            if d2 > max_d2 { max_d2 = d2; }
        }
    }
    // Min Feret diameter: minimum projected width perpendicular to any convex hull edge
    let mut min_w = f64::INFINITY;
    for i in 0..m {
        let a = hull[i];
        let b = hull[(i + 1) % m];
        let ex = (b[0] - a[0]) as f64;
        let ey = (b[1] - a[1]) as f64;
        let elen = ex.hypot(ey);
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
// Fused Multi-Channel Compartment Statistics (Classic153 & Extended213)
// ============================================================================

#[derive(Clone, Copy)]
struct RunningStats {
    count: u32,
    sum: f64,
    sum_sq: f64,
    min: f32,
    max: f32,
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
    fn push(&mut self, v: f32) {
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

#[allow(clippy::too_many_arguments)]
fn compute_classic_channel_stats(
    w: usize,
    h: usize,
    nuc_labels: &[u32],
    cell_labels: &[u32],
    label_to_owned: &[u32],
    n_owned: usize,
    meas_planes: &[&[f32]],
    has_expansion: bool,
    include_nuclei: bool,
) -> ClassicChannelStats {
    let n_ch = meas_planes.len();
    let n_pix = w * h;
    // Build compact list of active foreground pixel indices `(pix_idx, owned_idx, is_nuc)` ONCE
    // so every channel iterates ONLY over the ~25-35% cell pixels instead of all background pixels!
    let mut fg_pix: Vec<(u32, u32, u8)> = Vec::with_capacity(n_pix / 3);
    for i in 0..n_pix {
        let cl = cell_labels[i] as usize;
        if cl == 0 {
            continue;
        }
        let oi = label_to_owned[cl];
        if oi != u32::MAX {
            let is_nuc = if nuc_labels[i] as usize == cl { 1u8 } else { 0u8 };
            fg_pix.push((i as u32, oi, is_nuc));
        }
    }

    let mut nuc = Vec::with_capacity(n_ch);
    let mut cell = Vec::with_capacity(n_ch);
    let mut cyto = Vec::with_capacity(n_ch);

    for &plane in meas_planes {
        let mut ch_nuc = if include_nuclei || !has_expansion {
            vec![RunningStats::default(); n_owned]
        } else {
            Vec::new()
        };
        let mut ch_cell = if has_expansion {
            vec![RunningStats::default(); n_owned]
        } else {
            Vec::new()
        };
        let mut ch_cyto = if has_expansion {
            vec![RunningStats::default(); n_owned]
        } else {
            Vec::new()
        };
        if plane.len() >= n_pix {
            for &(pi, oi, is_nuc) in &fg_pix {
                let v = unsafe { *plane.get_unchecked(pi as usize) };
                let ou = oi as usize;
                if has_expansion {
                    ch_cell[ou].push(v);
                    if is_nuc != 0 {
                        if include_nuclei {
                            ch_nuc[ou].push(v);
                        }
                    } else {
                        ch_cyto[ou].push(v);
                    }
                } else {
                    ch_nuc[ou].push(v);
                }
            }
        }
        nuc.push(ch_nuc);
        cell.push(ch_cell);
        cyto.push(ch_cyto);
    }

    ClassicChannelStats { nuc, cell, cyto }
}

/// `[Mean, Median, Min, Max, Std.Dev.]` per owned cell per channel for all 4 compartments.
struct ExtendedChannelStats {
    nuc: Vec<Vec<[f32; 5]>>,
    cyto: Vec<Vec<[f32; 5]>>,
    memb: Vec<Vec<[f32; 5]>>,
    cell: Vec<Vec<[f32; 5]>>,
}

#[allow(clippy::too_many_arguments)]
fn compute_extended_channel_stats(
    w: usize,
    h: usize,
    nuc_labels: &[u32],
    cell_labels: &[u32],
    label_to_owned: &[u32],
    n_owned: usize,
    meas_planes: &[&[f32]],
    has_expansion: bool,
    include_nuclei: bool,
) -> ExtendedChannelStats {
    let n_ch = meas_planes.len();
    let n_pix = w * h;

    // Pre-index each owned cell's pixel offsets per compartment once across all channels!
    // Flags: bit 0 = nucleus, bit 1 = cytoplasm, bit 2 = membrane (4-connected outer boundary)
    let mut fg_pix: Vec<(u32, u32, u8)> = Vec::with_capacity(n_pix / 3);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            let cl = cell_labels[i];
            if cl == 0 {
                continue;
            }
            let oi = label_to_owned[cl as usize];
            if oi == u32::MAX {
                continue;
            }
            let is_nuc = nuc_labels[i] == cl;
            let mut flags = if is_nuc { 1u8 } else { 2u8 };
            if has_expansion {
                let on_edge = x == 0
                    || x + 1 == w
                    || y == 0
                    || y + 1 == h
                    || cell_labels[i - 1] != cl
                    || cell_labels[i + 1] != cl
                    || cell_labels[i - w] != cl
                    || cell_labels[i + w] != cl;
                if on_edge {
                    flags |= 4;
                }
            }
            fg_pix.push((i as u32, oi, flags));
        }
    }

    fn summarize_vals(vals: &mut [f32]) -> [f32; 5] {
        let n = vals.len();
        if n == 0 {
            return [f32::NAN; 5];
        }
        let mut st = RunningStats::default();
        for &v in vals.iter() {
            st.push(v);
        }
        let mid = n / 2;
        vals.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
        let median = if n % 2 == 1 {
            vals[mid]
        } else {
            let left_max = vals[..mid]
                .iter()
                .copied()
                .fold(f32::NEG_INFINITY, f32::max);
            0.5 * (left_max + vals[mid])
        };
        [st.mean(), median, st.min_val(), st.max_val(), st.std_dev()]
    }

    let mut nuc_out = Vec::with_capacity(n_ch);
    let mut cyto_out = Vec::with_capacity(n_ch);
    let mut memb_out = Vec::with_capacity(n_ch);
    let mut cell_out = Vec::with_capacity(n_ch);

    let mut nuc_bins: Vec<Vec<f32>> = vec![Vec::new(); n_owned];
    let mut cyto_bins: Vec<Vec<f32>> = vec![Vec::new(); n_owned];
    let mut memb_bins: Vec<Vec<f32>> = vec![Vec::new(); n_owned];
    let mut cell_bins: Vec<Vec<f32>> = vec![Vec::new(); n_owned];

    for &plane in meas_planes {
        for b in &mut nuc_bins { b.clear(); }
        for b in &mut cyto_bins { b.clear(); }
        for b in &mut memb_bins { b.clear(); }
        for b in &mut cell_bins { b.clear(); }

        if plane.len() >= n_pix {
            for &(pi, oi, flags) in &fg_pix {
                let v = unsafe { *plane.get_unchecked(pi as usize) };
                if !v.is_finite() {
                    continue;
                }
                let ou = oi as usize;
                if (flags & 1) != 0 && (include_nuclei || !has_expansion) {
                    nuc_bins[ou].push(v);
                }
                if has_expansion {
                    cell_bins[ou].push(v);
                    if (flags & 2) != 0 {
                        cyto_bins[ou].push(v);
                    }
                    if (flags & 4) != 0 {
                        memb_bins[ou].push(v);
                    }
                }
            }
        }

        nuc_out.push(if include_nuclei || !has_expansion {
            nuc_bins.iter_mut().map(|v| summarize_vals(v)).collect()
        } else {
            Vec::new()
        });
        cyto_out.push(if has_expansion {
            cyto_bins.iter_mut().map(|v| summarize_vals(v)).collect()
        } else {
            Vec::new()
        });
        memb_out.push(if has_expansion {
            memb_bins.iter_mut().map(|v| summarize_vals(v)).collect()
        } else {
            Vec::new()
        });
        cell_out.push(if has_expansion {
            cell_bins.iter_mut().map(|v| summarize_vals(v)).collect()
        } else {
            Vec::new()
        });
    }

    ExtendedChannelStats {
        nuc: nuc_out,
        cyto: cyto_out,
        memb: memb_out,
        cell: cell_out,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_synthetic_nuclei_tile(
        w: usize,
        h: usize,
        centers: &[(f32, f32, f32, f32)], // (cx, cy, radius, peak_intensity)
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
                        // Smooth Gaussian-like bright nucleus profile
                        dv += peak * (-d2 / (0.65 * r2)).exp();
                    }
                    // Cytoplasmic ring signal around radius r..(r + 4)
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
        // 3 isolated nuclei + 1 dumbbell touching pair (centers 11px apart, radius 6px)
        let centers = [
            (35.0, 35.0, 6.0, 12.0),
            (115.0, 35.0, 5.5, 10.0),
            (35.0, 115.0, 6.5, 14.0),
            (105.0, 115.0, 6.0, 12.0),
            (116.5, 115.0, 6.0, 12.0),
        ];
        let (dapi, cd8) = make_synthetic_nuclei_tile(w, h, &centers, 0.8);
        let ch_names = vec!["DAPI".to_string(), "CD8".to_string()];

        // 1. Classic schema (13 shape + 14*2 = 41 measurements)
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
            // Nucleus DAPI mean (idx 6) must be high; Cytoplasm CD8 mean (idx 36) > 1.0
            assert!(c.measurements[6] > 2.0, "expected high nucleus DAPI mean, got {}", c.measurements[6]);
            assert!(c.measurements[40] > 0.0 && c.measurements[40] <= 1.0, "nuc/cell ratio in (0, 1]");
        }

        // 2. Extended schema (13 shape + 20*2 = 53 measurements)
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
        let got = exact_voronoi_expand(&seeds, w, h, r);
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
}
