// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Tiled parallel Watershed Cell Detection runner for `qupath-desktop`.
//!
//! Optimizations for sub-100 ms interactive detection on 10-channel whole-slide imaging:
//! 1. Tight ROI sub-rect cropping per tile (skipping empty margins on boundary tissue tiles).
//! 2. Zero-copy foreground-only multi-channel sampling directly from `RawTileArcs` with a static
//!    65,536-entry `f16 -> f32` LUT (only decodes the 1 detection channel across the tile and
//!    samples measurement channels strictly at the ~15–25% owned foreground cell pixels!).
//! 3. Zero-disk-I/O in-memory `QpRustStore::from_in_memory` swap + parallel per-ring-bbox scope
//!    filtering + parallel Rayon base-slice preservation (eliminating 800 ms `.qprust` disk writes
//!    and single-threaded `point_in_rings` loops!).

use crate::geometry::{encode_wkb_rings, ring_perimeter, Ring};
use crate::slides::{generate_uuid, LiveAnnotation, OpenedSlide, SlideManager, StoreClassEntry};
use bytemuck::Zeroable;
use qupath_rust_core::cell_detect::{
    build_measurement_schema, detect_cells_in_tile_with_run_sampler, CellDetectTileParams,
    ClassicRun, DetectedCell, MeasurementSchemaMode, RunningStats,
};
use qupath_rust_core::qpdata::{
    CompactObject, QpRustStore, KIND_ANNOTATION, KIND_CELL, KIND_DETECTION, KIND_ROOT, ROI_NONE,
    ROI_POLYGON, ROI_WKB_GEOMETRY,
};
use qupath_rust_core::tiff::{
    f16_bits_to_f32, RawTileArcs, PIXEL_FLOAT16, PIXEL_FLOAT32, PIXEL_UINT16, PIXEL_UINT8,
};
use rayon::prelude::*;
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

#[derive(Clone, Copy)]
struct TileClassicRun {
    tile_slot: u16,
    len: u16,
    pix_off: u32,
    comp_slot: u32,
}

#[derive(Default)]
struct RunnerTileScratch {
    det_plane: Vec<f32>,
    fg_locs: Vec<(u16, u32)>,
    tile_runs: Vec<TileClassicRun>,
}

thread_local! {
    static RUNNER_SCRATCH: RefCell<RunnerTileScratch> = RefCell::new(RunnerTileScratch::default());
}

/// Static 256 KB L2-resident lookup table for 1-load `f16 -> f32` conversion.
fn f16_lut() -> &'static [f32; 65536] {
    static LUT: OnceLock<Box<[f32; 65536]>> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut v = vec![0.0f32; 65536];
        for i in 0..65536u32 {
            v[i as usize] = f16_bits_to_f32(i as u16);
        }
        v.into_boxed_slice().try_into().unwrap()
    })
}

/// High-level request parameters for `SlideManager::detect_cells`.
#[derive(Clone, Debug)]
pub struct CellDetectRequest {
    pub channel: usize,
    pub requested_pixel_size_um: f64,
    pub background_radius_um: f64,
    pub background_by_reconstruction: bool,
    pub median_radius_um: f64,
    pub sigma_um: f64,
    pub min_area_um2: f64,
    pub max_area_um2: f64,
    pub threshold: f64,
    pub watershed_post_process: bool,
    pub cell_expansion_um: f64,
    pub include_nuclei: bool,
    pub smooth_boundaries: bool,
    pub make_measurements: bool,
    pub schema_mode: MeasurementSchemaMode,
    pub annotation_ids: Option<Vec<String>>,
    pub region: Option<[f64; 4]>,
    pub replace_existing: bool,
}

impl Default for CellDetectRequest {
    fn default() -> Self {
        Self {
            channel: 0,
            requested_pixel_size_um: 0.5,
            background_radius_um: 8.0,
            background_by_reconstruction: true,
            median_radius_um: 0.0,
            sigma_um: 1.5,
            min_area_um2: 10.0,
            max_area_um2: 400.0,
            threshold: 0.75,
            watershed_post_process: true,
            cell_expansion_um: 5.0,
            include_nuclei: true,
            smooth_boundaries: true,
            make_measurements: true,
            schema_mode: MeasurementSchemaMode::Classic,
            annotation_ids: None,
            region: None,
            replace_existing: true,
        }
    }
}

/// Summary returned to HTTP `/api/slide/{idx}/detect-cells`.
pub struct CellDetectOutcome {
    pub detected_count: usize,
    pub elapsed_ms: u64,
    pub t_fetch_ms: u64,
    pub t_detect_ms: u64,
    pub t_store_ms: u64,
    pub tiles_processed: usize,
    pub downsample: f64,
}

struct PreparedRing<'a> {
    ring: &'a Ring,
    bbox: [f32; 4],
}

struct PreparedAnn<'a> {
    bbox: [f32; 4],
    rings: Vec<PreparedRing<'a>>,
}

impl<'a> PreparedAnn<'a> {
    fn from_ann(a: &'a LiveAnnotation) -> Self {
        let rings = a
            .rings
            .iter()
            .map(|r| {
                let mut b = [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
                for &[x, y] in r {
                    if x < b[0] { b[0] = x; }
                    if y < b[1] { b[1] = y; }
                    if x > b[2] { b[2] = x; }
                    if y > b[3] { b[3] = y; }
                }
                PreparedRing { ring: r, bbox: b }
            })
            .collect();
        Self { bbox: a.bbox, rings }
    }

    #[inline]
    fn contains(&self, x: f32, y: f32) -> bool {
        if x < self.bbox[0] || x > self.bbox[2] || y < self.bbox[1] || y > self.bbox[3] {
            return false;
        }
        // Even-odd point-in-polygon with per-ring bbox skip (touches only 1–2 rings instead of 266!)
        let mut inside = false;
        for pr in &self.rings {
            if x < pr.bbox[0] || x > pr.bbox[2] || y < pr.bbox[1] || y > pr.bbox[3] {
                continue;
            }
            let r = pr.ring;
            let n = r.len();
            if n < 3 {
                continue;
            }
            let mut j = n - 1;
            for i in 0..n {
                let yi = r[i][1];
                let yj = r[j][1];
                if (yi > y) != (yj > y) {
                    let xi = r[i][0];
                    let xj = r[j][0];
                    let x_int = xi + (y - yi) * (xj - xi) / (yj - yi);
                    if x < x_int {
                        inside = !inside;
                    }
                }
                j = i;
            }
        }
        inside
    }
}

enum TargetScope {
    Annotations(Vec<LiveAnnotation>),
    Rect([f64; 4]),
    WholeSlide,
}

impl SlideManager {
    /// Run pure-Rust tiled Watershed Cell Detection on `slide`, updating its live `QpRustStore`.
    pub fn detect_cells(
        &self,
        slide: &OpenedSlide,
        req: &CellDetectRequest,
    ) -> Result<CellDetectOutcome, String> {
        let total_started = Instant::now();
        let meta = slide.meta();
        let size_c = meta.size_c as usize;
        if size_c == 0 {
            return Err("Slide has no image channels".into());
        }
        if req.channel >= size_c {
            return Err(format!("Detection channel {} out of bounds (0..{size_c})", req.channel));
        }

        // 1. Choose finest pyramid level matching `requested_pixel_size_um` (exact QuPath logic).
        // Require both X and Y calibration to be positive & finite — matching `CellDetectionWindow`
        // so µm/µm² vs px/px² units never disagree between UI and backend!
        let has_xy_cal = meta
            .pixel_width_microns
            .is_some_and(|w| w > 0.0 && w.is_finite())
            && meta
                .pixel_height_microns
                .is_some_and(|h| h > 0.0 && h.is_finite());
        let native_um = if has_xy_cal {
            meta.pixel_width_microns.unwrap_or(0.0)
        } else {
            0.0
        };
        let requested_ds = if req.requested_pixel_size_um > 0.0 && native_um > 0.0 {
            (req.requested_pixel_size_um / native_um).max(1.0)
        } else {
            1.0
        };
        let mut chosen_level = 0usize;
        for (li, lv) in meta.levels.iter().enumerate() {
            if lv.downsample <= requested_ds + 0.05 {
                chosen_level = li;
            }
        }
        let lv = meta
            .levels
            .get(chosen_level)
            .ok_or_else(|| "Slide has no pyramid levels".to_string())?;
        let ds = lv.downsample.max(1.0);
        let lw = lv.width as usize;
        let lh = lv.height as usize;
        let tw = meta.tile_width.max(64) as usize;
        let th = meta.tile_height.max(64) as usize;
        let (ntx_u32, nty_u32) = meta
            .tiles_grid(chosen_level)
            .ok_or_else(|| "Slide tile grid unavailable".to_string())?;
        let ntx = ntx_u32 as usize;
        let nty = nty_u32 as usize;

        let px_um = if native_um > 0.0 { native_um * ds } else { 0.0 };
        let to_px = |v: f64| -> f64 {
            if px_um > 0.0 { v / px_um } else { v }
        };
        let to_px2 = |v: f64| -> f64 {
            if px_um > 0.0 { v / (px_um * px_um) } else { v }
        };

        let tile_params = CellDetectTileParams {
            downsample: ds,
            pixel_size_um: px_um,
            background_radius_px: to_px(req.background_radius_um.max(0.0)),
            background_by_reconstruction: req.background_by_reconstruction,
            median_radius_px: to_px(req.median_radius_um.max(0.0)),
            sigma_px: to_px(req.sigma_um.max(0.25)),
            min_area_px: to_px2(req.min_area_um2.max(0.0)),
            max_area_px: to_px2(req.max_area_um2.max(0.0)),
            threshold: req.threshold,
            watershed_post_process: req.watershed_post_process,
            cell_expansion_px: to_px(req.cell_expansion_um.max(0.0)),
            include_nuclei: req.include_nuclei,
            smooth_boundaries: req.smooth_boundaries,
            make_measurements: req.make_measurements,
            schema_mode: req.schema_mode,
        };

        let halo = (tile_params
            .background_radius_px
            .max(tile_params.cell_expansion_px)
            .max(tile_params.sigma_px * 3.0)
            .ceil() as usize
            + 8)
            .clamp(16, 96);

        let _pin = slide.pin_store();

        // 2. Resolve target scope
        let scope = {
            let live = slide.live.read();
            if let Some(ref ids) = req.annotation_ids {
                if !ids.is_empty() {
                    let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
                    let matched: Vec<LiveAnnotation> = live
                        .annotations
                        .iter()
                        .filter(|a| wanted.contains(a.id.as_str()) && !a.rings.is_empty())
                        .cloned()
                        .collect();
                    if matched.is_empty() {
                        return Err("Selected annotation(s) not found or have empty geometry".into());
                    }
                    TargetScope::Annotations(matched)
                } else if let Some(r) = req.region {
                    TargetScope::Rect(r)
                } else if !live.annotations.is_empty() {
                    TargetScope::Annotations(
                        live.annotations
                            .iter()
                            .filter(|a| !a.rings.is_empty())
                            .cloned()
                            .collect(),
                    )
                } else {
                    TargetScope::WholeSlide
                }
            } else if let Some(r) = req.region {
                TargetScope::Rect(r)
            } else if !live.annotations.is_empty() {
                let anns: Vec<LiveAnnotation> = live
                    .annotations
                    .iter()
                    .filter(|a| !a.rings.is_empty())
                    .cloned()
                    .collect();
                if anns.is_empty() {
                    TargetScope::WholeSlide
                } else {
                    TargetScope::Annotations(anns)
                }
            } else {
                TargetScope::WholeSlide
            }
        };

        // 3. Determine active tiles intersecting target scope
        let full_w = meta.width as f64;
        let full_h = meta.height as f64;
        let scope_bbox: [f64; 4] = match &scope {
            TargetScope::Annotations(anns) => {
                let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                for a in anns {
                    b[0] = b[0].min(a.bbox[0] as f64);
                    b[1] = b[1].min(a.bbox[1] as f64);
                    b[2] = b[2].max(a.bbox[2] as f64);
                    b[3] = b[3].max(a.bbox[3] as f64);
                }
                [
                    b[0].clamp(0.0, full_w),
                    b[1].clamp(0.0, full_h),
                    b[2].clamp(0.0, full_w),
                    b[3].clamp(0.0, full_h),
                ]
            }
            TargetScope::Rect(r) => [
                r[0].min(r[2]).clamp(0.0, full_w),
                r[1].min(r[3]).clamp(0.0, full_h),
                r[0].max(r[2]).clamp(0.0, full_w),
                r[1].max(r[3]).clamp(0.0, full_h),
            ],
            TargetScope::WholeSlide => [0.0, 0.0, full_w, full_h],
        };
        if scope_bbox[2] <= scope_bbox[0] || scope_bbox[3] <= scope_bbox[1] {
            return Err("Target detection region is empty".into());
        }

        let tx_min = ((scope_bbox[0] / ds).floor() as usize / tw).min(ntx.saturating_sub(1));
        let ty_min = ((scope_bbox[1] / ds).floor() as usize / th).min(nty.saturating_sub(1));
        let tx_max = (((scope_bbox[2] / ds).ceil() as usize).saturating_sub(1) / tw).min(ntx.saturating_sub(1));
        let ty_max = (((scope_bbox[3] / ds).ceil() as usize).saturating_sub(1) / th).min(nty.saturating_sub(1));

        // Precompute per-ring bboxes ONCE so Step 3 (`tile_intersects`), Step 4 (tile mask),
        // and Step 7 (`preserved_objs`) skip 99% of rings in O(1) instead of rescanning 38k edges!
        let prep_scope_anns: Vec<PreparedAnn<'_>> = match &scope {
            TargetScope::Annotations(anns) => anns.iter().map(PreparedAnn::from_ann).collect(),
            _ => Vec::new(),
        };

        let mut active_tiles: Vec<(usize, usize)> = Vec::new();
        for ty in ty_min..=ty_max {
            let y0_full = (ty * th) as f64 * ds;
            let y1_full = ((ty + 1) * th).min(lh) as f64 * ds;
            for tx in tx_min..=tx_max {
                let x0_full = (tx * tw) as f64 * ds;
                let x1_full = ((tx + 1) * tw).min(lw) as f64 * ds;
                let keep = match &scope {
                    TargetScope::WholeSlide | TargetScope::Rect(_) => true,
                    TargetScope::Annotations(_) => {
                        tile_intersects_prepared(x0_full, y0_full, x1_full, y1_full, &prep_scope_anns)
                    }
                };
                if keep {
                    active_tiles.push((tx, ty));
                }
            }
        }
        if active_tiles.is_empty() {
            return Ok(CellDetectOutcome {
                detected_count: 0,
                elapsed_ms: total_started.elapsed().as_millis() as u64,
                t_fetch_ms: 0,
                t_detect_ms: 0,
                t_store_ms: 0,
                tiles_processed: 0,
                downsample: ds,
            });
        }

        // 4. Pre-crop each active tile's tight ROI core bbox BEFORE fetching neighbor tiles!
        // On partial boundary tiles (e.g. Slide 0 Tissue), this skips empty tile margins & cuts
        // both tile fetches AND processed pixels by ~2.5×!
        struct TileJob {
            core_x0: usize,
            core_y0: usize,
            core_x1: usize,
            core_y1: usize,
            px0: usize,
            py0: usize,
            px1: usize,
            py1: usize,
            roi_mask: Option<Vec<u8>>,
        }

        qupath_rust_core::init_rayon_once();
        let jobs: Vec<TileJob> = active_tiles
            .par_iter()
            .filter_map(|&(tx, ty)| {
                let mut cx0 = tx * tw;
                let mut cy0 = ty * th;
                let mut cx1 = ((tx + 1) * tw).min(lw);
                let mut cy1 = ((ty + 1) * th).min(lh);

                match &scope {
                    TargetScope::WholeSlide => {
                        let px0 = cx0.saturating_sub(halo);
                        let py0 = cy0.saturating_sub(halo);
                        let px1 = (cx1 + halo).min(lw);
                        let py1 = (cy1 + halo).min(lh);
                        Some(TileJob {
                            core_x0: cx0,
                            core_y0: cy0,
                            core_x1: cx1,
                            core_y1: cy1,
                            px0,
                            py0,
                            px1,
                            py1,
                            roi_mask: None,
                        })
                    }
                    TargetScope::Rect(r) => {
                        let rx0 = (r[0].min(r[2]) / ds).floor().max(0.0) as usize;
                        let ry0 = (r[1].min(r[3]) / ds).floor().max(0.0) as usize;
                        let rx1 = ((r[0].max(r[2]) / ds).ceil() as usize).min(lw);
                        let ry1 = ((r[1].max(r[3]) / ds).ceil() as usize).min(lh);
                        cx0 = cx0.max(rx0);
                        cy0 = cy0.max(ry0);
                        cx1 = cx1.min(rx1);
                        cy1 = cy1.min(ry1);
                        if cx0 >= cx1 || cy0 >= cy1 {
                            return None;
                        }
                        let px0 = cx0.saturating_sub(halo);
                        let py0 = cy0.saturating_sub(halo);
                        let px1 = (cx1 + halo).min(lw);
                        let py1 = (cy1 + halo).min(lh);
                        let pw = px1 - px0;
                        let ph = py1 - py0;
                        // Fast check: if the entire padded box lies inside the rect, no mask needed!
                        let roi_mask = if px0 >= rx0 && py0 >= ry0 && px1 <= rx1 && py1 <= ry1 {
                            None
                        } else {
                            let mut m = vec![0u8; pw * ph];
                            let lx0 = rx0.saturating_sub(px0).min(pw);
                            let lx1 = rx1.saturating_sub(px0).min(pw);
                            let ly0 = ry0.saturating_sub(py0).min(ph);
                            let ly1 = ry1.saturating_sub(py0).min(ph);
                            for ly in ly0..ly1 {
                                m[ly * pw + lx0..ly * pw + lx1].fill(1);
                            }
                            Some(m)
                        };
                        Some(TileJob {
                            core_x0: cx0,
                            core_y0: cy0,
                            core_x1: cx1,
                            core_y1: cy1,
                            px0,
                            py0,
                            px1,
                            py1,
                            roi_mask,
                        })
                    }
                    TargetScope::Annotations(_) => {
                        // Single scanline rasterization of padded tile `(px0..px1, py0..py1)` using
                        // `prep_scope_anns` (per-ring bbox skip!), then crop tightly to non-zero core!
                        let base_px0 = cx0.saturating_sub(halo);
                        let base_py0 = cy0.saturating_sub(halo);
                        let base_px1 = (cx1 + halo).min(lw);
                        let base_py1 = (cy1 + halo).min(lh);
                        let bpw = base_px1 - base_px0;
                        let bph = base_py1 - base_py0;
                        let full = rasterize_prepared_mask(
                            &prep_scope_anns,
                            base_px0,
                            base_py0,
                            bpw,
                            bph,
                            ds,
                        );
                        let c_off_x = cx0 - base_px0;
                        let c_off_y = cy0 - base_py0;
                        let cw = cx1 - cx0;
                        let ch = cy1 - cy0;
                        let mut mx0 = cw;
                        let mut my0 = ch;
                        let mut mx1 = 0usize;
                        let mut my1 = 0usize;
                        let mut any = false;
                        for ly in 0..ch {
                            let row = &full[(c_off_y + ly) * bpw + c_off_x..(c_off_y + ly) * bpw + c_off_x + cw];
                            if let Some(first) = row.iter().position(|&v| v != 0) {
                                let last = row.iter().rposition(|&v| v != 0).unwrap();
                                any = true;
                                if first < mx0 { mx0 = first; }
                                if last > mx1 { mx1 = last; }
                                if ly < my0 { my0 = ly; }
                                my1 = ly;
                            }
                        }
                        if !any {
                            return None;
                        }
                        let tight_cx0 = cx0 + mx0;
                        let tight_cy0 = cy0 + my0;
                        let tight_cx1 = cx0 + mx1 + 1;
                        let tight_cy1 = cy0 + my1 + 1;
                        let px0 = tight_cx0.saturating_sub(halo);
                        let py0 = tight_cy0.saturating_sub(halo);
                        let px1 = (tight_cx1 + halo).min(lw);
                        let py1 = (tight_cy1 + halo).min(lh);
                        let roi_mask = if px0 == base_px0 && py0 == base_py0 && px1 == base_px1 && py1 == base_py1 {
                            full
                        } else {
                            let pw = px1 - px0;
                            let ph = py1 - py0;
                            let mut sub_m = vec![0u8; pw * ph];
                            let sx = px0 - base_px0;
                            let sy = py0 - base_py0;
                            for r in 0..ph {
                                sub_m[r * pw..(r + 1) * pw]
                                    .copy_from_slice(&full[(sy + r) * bpw + sx..(sy + r) * bpw + sx + pw]);
                            }
                            sub_m
                        };
                        Some(TileJob {
                            core_x0: tight_cx0,
                            core_y0: tight_cy0,
                            core_x1: tight_cx1,
                            core_y1: tight_cy1,
                            px0,
                            py0,
                            px1,
                            py1,
                            roi_mask: Some(roi_mask),
                        })
                    }
                }
            })
            .collect();

        if jobs.is_empty() {
            return Ok(CellDetectOutcome {
                detected_count: 0,
                elapsed_ms: total_started.elapsed().as_millis() as u64,
                t_fetch_ms: 0,
                t_detect_ms: 0,
                t_store_ms: 0,
                tiles_processed: 0,
                downsample: ds,
            });
        }

        // 5–6. Process jobs in row-coherent bounded-RAM batches so whole-slide detection never
        //      pins every tile for all channels in RAM at once (small/medium ROIs <= 64 tiles run
        //      in a single batch with zero overhead!).
        let mut jobs = jobs;
        jobs.sort_unstable_by_key(|j| (j.core_y0, j.core_x0));

        let channels_to_read: Vec<u32> = if req.make_measurements {
            (0..size_c as u32).collect()
        } else {
            vec![req.channel as u32]
        };
        let det_plane_pos = if req.make_measurements { req.channel } else { 0 };
        let lut = f16_lut();
        let tiles_processed = jobs.len();
        let n_meas_ch = if req.make_measurements { size_c } else { 0 };

        // Cap pinned `RawTileArcs` per batch (~64 TIFF tiles ≈ 200–350 MB for 10-ch F16 slides),
        // dropping each batch's `tile_map` immediately once its sub-jobs finish.
        const MAX_BATCH_JOBS: usize = 64;
        const MAX_SUB_DIM: usize = 256;
        let mut t_fetch_ns = 0u128;
        let mut t_detect_ns = 0u128;
        let mut per_tile_cells: Vec<Vec<DetectedCell>> = Vec::with_capacity(tiles_processed * 2);

        let mut job_iter = jobs.into_iter().peekable();
        while job_iter.peek().is_some() {
            let batch_jobs: Vec<TileJob> = job_iter.by_ref().take(MAX_BATCH_JOBS).collect();

            let mut unique_needed: HashSet<(u32, u32)> = HashSet::with_capacity(batch_jobs.len() * 2);
            for j in &batch_jobs {
                let ntx0 = j.px0 / tw;
                let nty0 = j.py0 / th;
                let ntx1 = (j.px1.saturating_sub(1) / tw).min(ntx - 1);
                let nty1 = (j.py1.saturating_sub(1) / th).min(nty - 1);
                for nty_i in nty0..=nty1 {
                    for ntx_i in ntx0..=ntx1 {
                        unique_needed.insert((ntx_i as u32, nty_i as u32));
                    }
                }
            }

            let fetch_started = Instant::now();
            let needed_vec: Vec<(u32, u32)> = unique_needed.into_iter().collect();
            let fetched_list: Result<Vec<((u32, u32), RawTileArcs)>, String> = needed_vec
                .into_par_iter()
                .map(|(tx_u, ty_u)| {
                    let arcs = self.read_tile_arcs_foreground(
                        slide,
                        chosen_level,
                        tx_u,
                        ty_u,
                        0,
                        0,
                        &channels_to_read,
                    )?;
                    Ok(((tx_u, ty_u), arcs))
                })
                .collect();
            let tile_map: HashMap<(u32, u32), RawTileArcs> = fetched_list?.into_iter().collect();
            t_fetch_ns += fetch_started.elapsed().as_nanos();

            // Subdivide large (`> 300 px`) tiles into L2-cache-resident `<= 256×256` core sub-jobs
            // (`~306×306` padded = `374 KB` per f32 plane -> `src + dst = 748 KB` fits inside a 1 MB
            // private L2 cache per core AND eliminates 16-on-10 wave imbalance / preemption stragglers!).
            let detect_started = Instant::now();
            let mut sub_jobs: Vec<TileJob> = Vec::with_capacity(batch_jobs.len() * 4);
            for job in batch_jobs {
            let cw = job.core_x1 - job.core_x0;
            let ch = job.core_y1 - job.core_y0;
            if cw <= 300 && ch <= 300 {
                sub_jobs.push(job);
                continue;
            }
            let nx = cw.div_ceil(MAX_SUB_DIM);
            let ny = ch.div_ceil(MAX_SUB_DIM);
            let step_x = cw.div_ceil(nx);
            let step_y = ch.div_ceil(ny);
            let old_pw = job.px1 - job.px0;
            for sy in 0..ny {
                let cy0 = job.core_y0 + sy * step_y;
                let cy1 = (cy0 + step_y).min(job.core_y1);
                if cy0 >= cy1 {
                    continue;
                }
                let py0 = cy0.saturating_sub(halo);
                let py1 = (cy1 + halo).min(lh);
                for sx in 0..nx {
                    let cx0 = job.core_x0 + sx * step_x;
                    let cx1 = (cx0 + step_x).min(job.core_x1);
                    if cx0 >= cx1 {
                        continue;
                    }
                    let px0 = cx0.saturating_sub(halo);
                    let px1 = (cx1 + halo).min(lw);
                    let sub_mask = match &job.roi_mask {
                        None => None,
                        Some(m) => {
                            let spw = px1 - px0;
                            let sph = py1 - py0;
                            let ox = px0 - job.px0;
                            let oy = py0 - job.py0;
                            // Skip sub-quadrants whose core has zero active ROI pixels
                            let core_lx0 = cx0 - job.px0;
                            let core_lx1 = cx1 - job.px0;
                            let core_ly0 = cy0 - job.py0;
                            let core_ly1 = cy1 - job.py0;
                            let mut any = false;
                            for r in core_ly0..core_ly1 {
                                if m[r * old_pw + core_lx0..r * old_pw + core_lx1]
                                    .iter()
                                    .any(|&v| v != 0)
                                {
                                    any = true;
                                    break;
                                }
                            }
                            if !any {
                                continue;
                            }
                            let mut sm = vec![0u8; spw * sph];
                            for r in 0..sph {
                                sm[r * spw..(r + 1) * spw]
                                    .copy_from_slice(&m[(oy + r) * old_pw + ox..(oy + r) * old_pw + ox + spw]);
                            }
                            Some(sm)
                        }
                    };
                    sub_jobs.push(TileJob {
                        core_x0: cx0,
                        core_y0: cy0,
                        core_x1: cx1,
                        core_y1: cy1,
                        px0,
                        py0,
                        px1,
                        py1,
                        roi_mask: sub_mask,
                    });
                }
            }
        }

            let batch_cells: Vec<Vec<DetectedCell>> = sub_jobs
                .par_iter()
                .map(|job| {
                let pw = job.px1 - job.px0;
                let ph = job.py1 - job.py0;
                let core = [
                    job.core_x0 - job.px0,
                    job.core_y0 - job.py0,
                    job.core_x1 - job.px0,
                    job.core_y1 - job.py0,
                ];

                let ntx0 = job.px0 / tw;
                let nty0 = job.py0 / th;
                let ntx1 = (job.px1.saturating_sub(1) / tw).min(ntx - 1);
                let nty1 = (job.py1.saturating_sub(1) / th).min(nty - 1);
                let grid_nx = ntx1 - ntx0 + 1;
                let grid_ny = nty1 - nty0 + 1;

                // Small local grid of `Option<&RawTileArcs>` (typically 2×2 or 3×3) for O(1) indexing!
                let mut local_tiles: Vec<Option<&RawTileArcs>> = vec![None; grid_nx * grid_ny];
                RUNNER_SCRATCH.with(|cell| {
                    let mut rsc = cell.borrow_mut();
                    let n_px = pw * ph;
                    rsc.det_plane.resize(n_px, 0.0);
                    rsc.det_plane[..n_px].fill(0.0);

                    for gy_i in 0..grid_ny {
                        let nty_i = nty0 + gy_i;
                        let tile_gy0 = nty_i * th;
                        for gx_i in 0..grid_nx {
                            let ntx_i = ntx0 + gx_i;
                            let Some(arcs) = tile_map.get(&(ntx_i as u32, nty_i as u32)) else {
                                continue;
                            };
                            local_tiles[gy_i * grid_nx + gx_i] = Some(arcs);
                            let tile_gx0 = ntx_i * tw;
                            let tile_w = arcs.width as usize;
                            let tile_h = arcs.height as usize;
                            let ov_x0 = job.px0.max(tile_gx0);
                            let ov_y0 = job.py0.max(tile_gy0);
                            let ov_x1 = job.px1.min(tile_gx0 + tile_w);
                            let ov_y1 = job.py1.min(tile_gy0 + tile_h);
                            if ov_x0 >= ov_x1 || ov_y0 >= ov_y1 {
                                continue;
                            }
                            copy_tile_channel_to_f32(
                                arcs,
                                det_plane_pos,
                                req.channel,
                                tile_w,
                                ov_x0 - tile_gx0,
                                ov_y0 - tile_gy0,
                                ov_x1 - ov_x0,
                                ov_y1 - ov_y0,
                                &mut rsc.det_plane[..n_px],
                                pw,
                                ov_x0 - job.px0,
                                ov_y0 - job.py0,
                                lut,
                            );
                        }
                    }

                    let RunnerTileScratch { det_plane, fg_locs, tile_runs } = &mut *rsc;
                    fg_locs.clear();
                    tile_runs.clear();
                    let mut tile_runs_built = false;
                    detect_cells_in_tile_with_run_sampler(
                        pw,
                        ph,
                        job.px0 as f64,
                        job.py0 as f64,
                        core,
                        &det_plane[..n_px],
                        n_meas_ch,
                        job.roi_mask.as_deref(),
                        &tile_params,
                        |ch, fg_indices, out_vals| {
                            // Fast-path: channel `req.channel` is ALREADY decoded in `det_plane`!
                            if ch == req.channel {
                                for (dst, &pi) in out_vals.iter_mut().zip(fg_indices.iter()) {
                                    *dst = unsafe { *det_plane.get_unchecked(pi as usize) };
                                }
                                return;
                            }
                            // Build `(local_tile_slot, pixel_offset)` ONCE on first non-det channel.
                            // `fg_indices` is strictly monotonically increasing in row-major order,
                            // so tracking `(row_start, ly_tile)` uses ZERO hardware divisions!
                            if fg_locs.len() != fg_indices.len() {
                                fg_locs.clear();
                                fg_locs.reserve(fg_indices.len());
                                let tw_p2 = tw.is_power_of_two();
                                let th_p2 = th.is_power_of_two();
                                let tw_sh = tw.trailing_zeros();
                                let th_sh = th.trailing_zeros();
                                let tw_mask = tw - 1;
                                let th_mask = th - 1;
                                let mut row_start = 0usize;
                                let mut row_y = 0usize;
                                for &pi in fg_indices {
                                    let p = pi as usize;
                                    while p >= row_start + pw {
                                        row_start += pw;
                                        row_y += 1;
                                    }
                                    let gx = job.px0 + (p - row_start);
                                    let gy = job.py0 + row_y;
                                    let (txi, lx) = if tw_p2 {
                                        (gx >> tw_sh, gx & tw_mask)
                                    } else {
                                        let t = gx / tw;
                                        (t, gx - t * tw)
                                    };
                                    let (tyi, ly) = if th_p2 {
                                        (gy >> th_sh, gy & th_mask)
                                    } else {
                                        let t = gy / th;
                                        (t, gy - t * th)
                                    };
                                    let slot = (tyi - nty0) * grid_nx + (txi - ntx0);
                                    if let Some(arcs) = local_tiles[slot] {
                                        let off = (ly * (arcs.width as usize) + lx) as u32;
                                        fg_locs.push((slot as u16, off));
                                    } else {
                                        fg_locs.push((u16::MAX, 0));
                                    }
                                }
                            }
                            sample_fg_channel_from_tiles(&local_tiles, ch, fg_locs, out_vals, lut);
                        },
                        |ch, runs, stats_out| {
                            // Fast-path: channel `req.channel` is ALREADY decoded in `det_plane`!
                            if ch == req.channel {
                                for r in runs {
                                    let base = (r.y as usize) * pw + (r.x as usize);
                                    let slice = &det_plane[base..base + (r.len as usize)];
                                    unsafe { stats_out.get_unchecked_mut(r.slot as usize) }.push_slice(slice);
                                }
                                return;
                            }
                            if !tile_runs_built {
                                build_tile_classic_runs(
                                    runs,
                                    &local_tiles,
                                    job.px0,
                                    job.py0,
                                    tw,
                                    th,
                                    ntx0,
                                    nty0,
                                    grid_nx,
                                    tile_runs,
                                );
                                tile_runs_built = true;
                            }
                            accumulate_classic_runs_from_tiles(&local_tiles, ch, tile_runs, stats_out, lut);
                        },
                    )
                })
            })
            .collect();

            drop(tile_map);
            t_detect_ns += detect_started.elapsed().as_nanos();
            per_tile_cells.extend(batch_cells);
        }

        let t_fetch_ms = (t_fetch_ns / 1_000_000) as u64;
        let t_detect_ms = (t_detect_ns / 1_000_000) as u64;
        let detected_count: usize = per_tile_cells.iter().map(Vec::len).sum();

        // 7. Atomically rebuild & swap in-memory `QpRustStore` (ZERO disk I/O!)
        let store_started = Instant::now();
        let _mutate = slide.store_mutate_lock.lock();

        // Prefer QuPath project channel names (matching downstream classifiers like `Nucleus: DAPI mean`),
        // then live display names, then OME-TIFF default channel names.
        let channel_names: Vec<String> = {
            if slide.entry.channel_names.len() == size_c {
                slide.entry.channel_names.clone()
            } else {
                let live = slide.live.read();
                if live.channels.len() == size_c {
                    live.channels.iter().map(|c| c.name.clone()).collect()
                } else {
                    (0..size_c)
                        .map(|i| {
                            meta.default_channels
                                .get(i)
                                .map(|c| c.name.clone())
                                .unwrap_or_else(|| format!("Channel {}", i + 1))
                        })
                        .collect()
                }
            }
        };

        let new_schema = if req.make_measurements {
            build_measurement_schema(
                &channel_names,
                req.schema_mode,
                tile_params.cell_expansion_px > 0.0,
                req.include_nuclei,
                px_um > 0.0,
            )
        } else {
            Vec::new()
        };

        // Snapshot existing store + live state under canonical lock order (`store -> store_meta -> live`)
        let (old_store_opt, old_meta, live_classes, live_anns, live_overrides) = {
            let s = slide.store.read().clone();
            let m = slide.store_meta.read().clone();
            let l = slide.live.read();
            (
                s,
                m,
                l.classes.clone(),
                l.annotations.clone(),
                l.object_class_overrides.clone(),
            )
        };

        let mut classes: Vec<StoreClassEntry> = live_classes
            .iter()
            .map(|c| StoreClassEntry {
                name: c.name.clone(),
                color: Some(c.color),
            })
            .collect();
        let mut class_name_to_idx: HashMap<String, i32> = classes
            .iter()
            .enumerate()
            .map(|(i, c)| (c.name.clone(), i as i32))
            .collect();
        let mut names = old_meta.names.clone();
        let mut meas_schemas = old_meta.measSchemas.clone();

        let new_schema_idx: i32 = if req.make_measurements && !new_schema.is_empty() {
            if let Some(pos) = meas_schemas.iter().position(|sc| *sc == new_schema) {
                pos as i32
            } else {
                let idx = meas_schemas.len() as i32;
                meas_schemas.push(new_schema.clone());
                idx
            }
        } else {
            -1
        };

        // Pre-compute total vertex / measurement sizes so we allocate ONCE!
        let new_verts_len: usize = per_tile_cells
            .iter()
            .flat_map(|v| v.iter())
            .map(|c| c.cell_verts.len() + c.nuc_verts.len())
            .sum();
        let new_meas_len: usize = if new_schema_idx >= 0 {
            per_tile_cells
                .iter()
                .flat_map(|v| v.iter())
                .map(|c| c.measurements.len())
                .sum()
        } else {
            0
        };
        let ann_verts_est: usize = live_anns
            .iter()
            .map(|a| a.rings.first().map_or(0, |r| r.len() * 2))
            .sum();

        // Single-allocation zero-copy Overlay strategy:
        // Stream preserved base cells DIRECTLY into `objects` in one pass (eliminating the
        // duplicate 28 MB `preserved_objs` allocation, 28 MB copy, and `VirtualFree` TLB shootdown!).
        let keep_any_existing = old_store_opt.is_some()
            && (!req.replace_existing || !matches!(scope, TargetScope::WholeSlide));
        let mut overlay_base: Option<Arc<QpRustStore>> = if keep_any_existing {
            old_store_opt.as_ref().map(QpRustStore::flat_base_arc)
        } else {
            None
        };
        let (base_v_len, base_w_len, base_m_len) = match &overlay_base {
            Some(fb) => (fb.verts().len(), fb.wkb().len(), fb.meas().len()),
            None => (0, 0, 0),
        };
        let mut delta_verts: Vec<f32> = Vec::with_capacity(ann_verts_est + new_verts_len);
        let mut delta_wkb: Vec<u8> = Vec::new();
        let mut delta_meas: Vec<f32> = Vec::with_capacity(new_meas_len);

        let est_preserved = if keep_any_existing {
            old_store_opt.as_ref().map_or(0, |s| s.objects().len())
        } else {
            0
        };
        let mut objects: Vec<CompactObject> =
            Vec::with_capacity(1 + live_anns.len() + est_preserved + detected_count);

        // Root object (index 0)
        let (root_hi, root_lo) = old_store_opt
            .as_ref()
            .and_then(|s| s.objects().first())
            .filter(|o| o.kind == KIND_ROOT)
            .map(|o| (o.uuid_hi, o.uuid_lo))
            .unwrap_or_else(|| {
                let (hi, lo, _) = generate_uuid();
                (hi, lo)
            });
        objects.push(CompactObject {
            uuid_hi: root_hi,
            uuid_lo: root_lo,
            parent_idx: -1,
            class_idx: -1,
            meas_schema_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });

        // Live annotations
        for ann in &live_anns {
            let class_idx = if let Some(ref cn) = ann.class_name {
                if let Some(&idx) = class_name_to_idx.get(cn) {
                    idx
                } else {
                    let idx = classes.len() as i32;
                    classes.push(StoreClassEntry {
                        name: cn.clone(),
                        color: Some(ann.color),
                    });
                    class_name_to_idx.insert(cn.clone(), idx);
                    idx
                }
            } else {
                -1
            };
            let name_idx = if let Some(ref nm) = ann.name {
                let idx = names.len() as i32;
                names.push(nm.clone());
                idx
            } else {
                -1
            };
            let (roi_kind, roi_off, roi_len) = if ann.rings.is_empty() {
                (ROI_NONE, 0, 0)
            } else if ann.rings.len() == 1 && !ann.hole_flags.first().copied().unwrap_or(false) {
                let off = u32::try_from(base_v_len + delta_verts.len())
                    .map_err(|_| "vertex buffer overflow".to_string())?;
                for &[x, y] in &ann.rings[0] {
                    delta_verts.push(x);
                    delta_verts.push(y);
                }
                (ROI_POLYGON, off, (ann.rings[0].len() * 2) as u32)
            } else {
                let encoded = encode_wkb_rings(&ann.rings, &ann.hole_flags);
                let off = u32::try_from(base_w_len + delta_wkb.len())
                    .map_err(|_| "WKB buffer overflow".to_string())?;
                let len = u32::try_from(encoded.len())
                    .map_err(|_| "WKB geometry exceeds 4 GiB limit".to_string())?;
                delta_wkb.extend_from_slice(&encoded);
                (ROI_WKB_GEOMETRY, off, len)
            };
            let perimeter = ann.rings.iter().map(|r| ring_perimeter(r)).sum::<f64>() as f32;
            let mut obj_flags = 2u8;
            if ann.locked {
                obj_flags |= 1;
            }
            objects.push(CompactObject {
                uuid_hi: ann.uuid_hi,
                uuid_lo: ann.uuid_lo,
                parent_idx: 0,
                class_idx,
                color: ann.color,
                z: ann.z,
                t: ann.t,
                roi_off,
                roi_len,
                nuc_off: 0,
                nuc_len: 0,
                meas_schema_idx: -1,
                meas_off: 0,
                meas_len: 0,
                min_x: ann.bbox[0],
                min_y: ann.bbox[1],
                max_x: ann.bbox[2],
                max_y: ann.bbox[3],
                centroid_x: ann.centroid[0],
                centroid_y: ann.centroid[1],
                area: ann.area_px as f32,
                perimeter,
                kind: KIND_ANNOTATION,
                roi_kind,
                nuc_kind: ROI_NONE,
                obj_flags,
                name_idx,
                metadata_idx: -1,
                _pad: 0,
            });
        }

        // Stream preserved existing detections/cells DIRECTLY into `objects` in a single pass,
        // folding prior-delta carry-forward inline (0 extra 28 MB alloc/copy/free!).
        let pre_preserved_len = objects.len();
        if keep_any_existing {
            if let Some(ref old_s) = old_store_opt {
                let old_objs = old_s.objects();
                let has_ov = live_overrides.len() == old_objs.len();
                let ov_v = old_s.verts_seg();
                let ov_w = old_s.wkb_seg();
                let ov_m = old_s.meas_seg();
                let has_old_delta = !ov_v.delta.is_empty() || !ov_w.delta.is_empty() || !ov_m.delta.is_empty();

                // For polygon annotations, compute a tiny 1-byte/obj keep-mask in parallel so
                // point-in-polygon scales across cores without allocating a 28 MB temp Vec.
                let ann_keep_mask: Option<Vec<u8>> = if req.replace_existing
                    && matches!(scope, TargetScope::Annotations(_))
                {
                    Some(
                        old_objs
                            .par_iter()
                            .map(|o| {
                                if o.kind == KIND_ROOT || o.kind == KIND_ANNOTATION {
                                    0u8
                                } else {
                                    u8::from(
                                        !prep_scope_anns
                                            .iter()
                                            .any(|pa| pa.contains(o.centroid_x, o.centroid_y)),
                                    )
                                }
                            })
                            .collect(),
                    )
                } else {
                    None
                };

                let rect_bounds: Option<[f32; 4]> = match &scope {
                    TargetScope::Rect(r) if req.replace_existing => Some([
                        r[0].min(r[2]) as f32,
                        r[1].min(r[3]) as f32,
                        r[0].max(r[2]) as f32,
                        r[1].max(r[3]) as f32,
                    ]),
                    _ => None,
                };

                for (i, o) in old_objs.iter().enumerate() {
                    if let Some(ref km) = ann_keep_mask {
                        if km[i] == 0 {
                            continue;
                        }
                    } else {
                        if o.kind == KIND_ROOT || o.kind == KIND_ANNOTATION {
                            continue;
                        }
                        if let Some([x0, y0, x1, y1]) = rect_bounds {
                            if o.centroid_x >= x0
                                && o.centroid_x <= x1
                                && o.centroid_y >= y0
                                && o.centroid_y <= y1
                            {
                                continue;
                            }
                        }
                    }
                    let mut copy = *o;
                    copy.parent_idx = 0;
                    if has_ov {
                        copy.class_idx = live_overrides[i];
                    }
                    if has_old_delta {
                        match copy.roi_kind {
                            ROI_NONE => {}
                            ROI_WKB_GEOMETRY => {
                                let off = copy.roi_off as usize;
                                let len = copy.roi_len as usize;
                                if off >= base_w_len && len > 0 {
                                    if let Some(sl) = ov_w.get_range(off, len) {
                                        copy.roi_off = (base_w_len + delta_wkb.len()) as u32;
                                        delta_wkb.extend_from_slice(sl);
                                    }
                                }
                            }
                            _ => {
                                let off = copy.roi_off as usize;
                                let len = copy.roi_len as usize;
                                if off >= base_v_len && len > 0 {
                                    if let Some(sl) = ov_v.get_range(off, len) {
                                        copy.roi_off = (base_v_len + delta_verts.len()) as u32;
                                        delta_verts.extend_from_slice(sl);
                                    }
                                }
                            }
                        }
                        match copy.nuc_kind {
                            ROI_NONE => {}
                            ROI_WKB_GEOMETRY => {
                                let off = copy.nuc_off as usize;
                                let len = copy.nuc_len as usize;
                                if off >= base_w_len && len > 0 {
                                    if let Some(sl) = ov_w.get_range(off, len) {
                                        copy.nuc_off = (base_w_len + delta_wkb.len()) as u32;
                                        delta_wkb.extend_from_slice(sl);
                                    }
                                }
                            }
                            _ => {
                                let off = copy.nuc_off as usize;
                                let len = copy.nuc_len as usize;
                                if off >= base_v_len && len > 0 {
                                    if let Some(sl) = ov_v.get_range(off, len) {
                                        copy.nuc_off = (base_v_len + delta_verts.len()) as u32;
                                        delta_verts.extend_from_slice(sl);
                                    }
                                }
                            }
                        }
                        if copy.meas_schema_idx >= 0 && copy.meas_len > 0 {
                            let off = copy.meas_off as usize;
                            let len = copy.meas_len as usize;
                            if off >= base_m_len {
                                if let Some(sl) = ov_m.get_range(off, len) {
                                    copy.meas_off = (base_m_len + delta_meas.len()) as u32;
                                    delta_meas.extend_from_slice(sl);
                                }
                            }
                        }
                    }
                    objects.push(copy);
                }
            }
        }
        let kept_preserved_count = objects.len() - pre_preserved_len;
        // If zero base cells survived (e.g. an annotation covered 100% of old cells), release the
        // `overlay_base` pin and shift annotation offsets down to 0 so `from_in_memory` is compact.
        let (eff_base_v, eff_base_w, eff_base_m) = if kept_preserved_count == 0 && overlay_base.is_some() {
            overlay_base = None;
            for o in &mut objects[..pre_preserved_len] {
                if o.roi_kind == ROI_WKB_GEOMETRY && o.roi_len > 0 {
                    o.roi_off = o.roi_off.saturating_sub(base_w_len as u32);
                } else if o.roi_kind != ROI_NONE && o.roi_len > 0 {
                    o.roi_off = o.roi_off.saturating_sub(base_v_len as u32);
                }
            }
            (0usize, 0usize, 0usize)
        } else {
            (base_v_len, base_w_len, base_m_len)
        };

        // Append newly detected cells using a fast SplitMix64 v4 UUID generator seeded ONCE from
        // OS entropy (avoids 15,000+ Windows `BCryptGenRandom` kernel syscalls -> 0.01 ms!).
        // Borrow `&per_tile_cells` so its 13,000+ small Vecs are freed off the critical path!
        let (seed_hi, seed_lo, _) = generate_uuid();
        let mut rng_state = seed_hi ^ seed_lo.rotate_left(17);
        let mut next_u64 = || -> u64 {
            rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = rng_state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        for tile_cells in &per_tile_cells {
            for cell in tile_cells {
                let hi = (next_u64() & !0x0000_0000_0000_F000) | 0x0000_0000_0000_4000;
                let lo = (next_u64() & 0x3FFF_FFFF_FFFF_FFFF) | 0x8000_0000_0000_0000;
                let roi_off = u32::try_from(eff_base_v + delta_verts.len())
                    .map_err(|_| "vertex buffer overflow".to_string())?;
                let roi_len = cell.cell_verts.len() as u32;
                delta_verts.extend_from_slice(&cell.cell_verts);

                let (nuc_kind, nuc_off, nuc_len) = if !cell.nuc_verts.is_empty() {
                    let off = u32::try_from(eff_base_v + delta_verts.len())
                        .map_err(|_| "vertex buffer overflow".to_string())?;
                    let len = cell.nuc_verts.len() as u32;
                    delta_verts.extend_from_slice(&cell.nuc_verts);
                    (ROI_POLYGON, off, len)
                } else {
                    (ROI_NONE, 0, 0)
                };

                let (m_sid, m_off, m_len) = if new_schema_idx >= 0 && !cell.measurements.is_empty() {
                    let off = u32::try_from(eff_base_m + delta_meas.len())
                        .map_err(|_| "measurement buffer overflow".to_string())?;
                    let len = cell.measurements.len() as u32;
                    delta_meas.extend_from_slice(&cell.measurements);
                    (new_schema_idx, off, len)
                } else {
                    (-1, 0, 0)
                };

                let _ = eff_base_w;
                objects.push(CompactObject {
                    uuid_hi: hi,
                    uuid_lo: lo,
                    parent_idx: 0,
                    class_idx: -1,
                    color: 0,
                    z: 0,
                    t: 0,
                    roi_off,
                    roi_len,
                    nuc_off,
                    nuc_len,
                    meas_schema_idx: m_sid,
                    meas_off: m_off,
                    meas_len: m_len,
                    min_x: cell.bbox[0],
                    min_y: cell.bbox[1],
                    max_x: cell.bbox[2],
                    max_y: cell.bbox[3],
                    centroid_x: cell.centroid[0],
                    centroid_y: cell.centroid[1],
                    area: cell.area_px,
                    perimeter: cell.perimeter_px,
                    kind: if cell.is_cell { KIND_CELL } else { KIND_DETECTION },
                    roi_kind: ROI_POLYGON,
                    nuc_kind,
                    obj_flags: 0,
                    name_idx: -1,
                    metadata_idx: -1,
                    _pad: 0,
                });
            }
        }

        let mut new_meta = old_meta;
        new_meta.classes = classes;
        new_meta.names = names;
        new_meta.measSchemas = meas_schemas;
        let meta_bytes = serde_json::to_vec(&new_meta).unwrap_or_else(|_| b"{}".to_vec());

        // Zero-disk-I/O & zero-base-copy `QpRustStore`!
        let new_store = Arc::new(if let Some(fb) = overlay_base {
            QpRustStore::from_overlay(fb, meta_bytes, objects, delta_verts, delta_wkb, delta_meas)
        } else {
            QpRustStore::from_in_memory(meta_bytes, objects, delta_verts, delta_wkb, delta_meas)
        });

        // Swap atomically under canonical lock order (`store -> store_meta -> qprust_path -> live -> counts_cache`)
        {
            let mut s_lock = slide.store.write();
            let mut m_lock = slide.store_meta.write();
            let mut p_lock = slide.qprust_path.write();
            let mut live = slide.live.write();
            *s_lock = Some(Arc::clone(&new_store));
            *m_lock = new_meta;
            *p_lock = None;
            live.object_class_overrides.clear();
            live.object_class_overrides.shrink_to_fit();
            live.dirty = true;
            live.edit_gen = live.edit_gen.wrapping_add(1);
            *slide.counts_cache.write() = None;
        }
        // Drop superseded store AND temporary `per_tile_cells` Vecs off the critical path; note we
        // deliberately do NOT eagerly build the 16-shard R*-tree on the global Rayon pool here
        // (it builds lazily on first spatial query, avoiding 150+ ms Rayon contention!).
        let _ = std::thread::Builder::new()
            .name("qupath-drop-store".into())
            .spawn(move || {
                drop(per_tile_cells);
                drop(old_store_opt);
            });

        let t_store_ms = store_started.elapsed().as_millis() as u64;
        let elapsed_ms = total_started.elapsed().as_millis() as u64;

        Ok(CellDetectOutcome {
            detected_count,
            elapsed_ms,
            t_fetch_ms,
            t_detect_ms,
            t_store_ms,
            tiles_processed,
            downsample: ds,
        })
    }
}

// ============================================================================
// Zero-Copy Foreground Channel Sampling & Tile Pixel Extraction Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn build_tile_classic_runs(
    runs: &[ClassicRun],
    local_tiles: &[Option<&RawTileArcs>],
    px0: usize,
    py0: usize,
    tw: usize,
    th: usize,
    ntx0: usize,
    nty0: usize,
    grid_nx: usize,
    out: &mut Vec<TileClassicRun>,
) {
    out.clear();
    out.reserve(runs.len() + 32);
    let tw_p2 = tw.is_power_of_two();
    let th_p2 = th.is_power_of_two();
    let tw_sh = tw.trailing_zeros();
    let th_sh = th.trailing_zeros();
    let tw_mask = tw - 1;
    let th_mask = th - 1;
    for r in runs {
        let gy = py0 + (r.y as usize);
        let (tyi, ly) = if th_p2 {
            (gy >> th_sh, gy & th_mask)
        } else {
            let t = gy / th;
            (t, gy - t * th)
        };
        let mut gx = px0 + (r.x as usize);
        let mut rem = r.len as usize;
        while rem > 0 {
            let (txi, lx) = if tw_p2 {
                (gx >> tw_sh, gx & tw_mask)
            } else {
                let t = gx / tw;
                (t, gx - t * tw)
            };
            let take = rem.min(tw - lx);
            let slot = (tyi - nty0) * grid_nx + (txi - ntx0);
            if let Some(arcs) = local_tiles[slot] {
                let aw = arcs.width as usize;
                let ah = arcs.height as usize;
                if ly < ah && lx < aw {
                    let safe_take = take.min(aw - lx);
                    out.push(TileClassicRun {
                        tile_slot: slot as u16,
                        len: safe_take as u16,
                        pix_off: (ly * aw + lx) as u32,
                        comp_slot: r.slot,
                    });
                }
            }
            gx += take;
            rem -= take;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn accumulate_classic_runs_f16_f16c(
    planes: &[Option<&[u8]>; 16],
    tile_runs: &[TileClassicRun],
    stats_out: &mut [RunningStats],
) {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtss_f32, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_storeu_ps};
    let mut tmp4 = [0.0f32; 4];
    for r in tile_runs {
        let Some(bytes) = planes[r.tile_slot as usize] else {
            continue;
        };
        let len = r.len as usize;
        let byte_start = (r.pix_off as usize) * 2;
        if byte_start + len * 2 > bytes.len() {
            continue;
        }
        let st = unsafe { stats_out.get_unchecked_mut(r.comp_slot as usize) };
        let mut cnt = st.count;
        let mut sum = st.sum;
        let mut sum_sq = st.sum_sq;
        let mut mn = st.min;
        let mut mx = st.max;
        let ptr = unsafe { bytes.as_ptr().add(byte_start) };
        let mut i = 0usize;
        while i + 4 <= len {
            unsafe {
                let h4 = _mm_loadl_epi64(ptr.add(i * 2) as *const _);
                _mm_storeu_ps(tmp4.as_mut_ptr(), _mm_cvtph_ps(h4));
            }
            for &v in &tmp4 {
                if v.is_finite() {
                    let vf = v as f64;
                    cnt += 1;
                    sum += vf;
                    sum_sq += vf * vf;
                    if v < mn { mn = v; }
                    if v > mx { mx = v; }
                }
            }
            i += 4;
        }
        while i < len {
            let v = unsafe {
                let o = i * 2;
                let bits = u16::from_ne_bytes([*ptr.add(o), *ptr.add(o + 1)]);
                _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)))
            };
            if v.is_finite() {
                let vf = v as f64;
                cnt += 1;
                sum += vf;
                sum_sq += vf * vf;
                if v < mn { mn = v; }
                if v > mx { mx = v; }
            }
            i += 1;
        }
        st.count = cnt;
        st.sum = sum;
        st.sum_sq = sum_sq;
        st.min = mn;
        st.max = mx;
    }
}

#[inline]
fn accumulate_classic_runs_from_tiles(
    local_tiles: &[Option<&RawTileArcs>],
    ch_idx: usize,
    tile_runs: &[TileClassicRun],
    stats_out: &mut [RunningStats],
    lut: &[f32; 65536],
) {
    let Some(first_arcs) = local_tiles.iter().flatten().next().copied() else {
        return;
    };
    if !first_arcs.is_rgb && local_tiles.len() <= 16 {
        let mut planes: [Option<&[u8]>; 16] = [None; 16];
        for (i, t) in local_tiles.iter().enumerate() {
            if let Some(a) = t {
                planes[i] = a.planes.get(ch_idx).map(|p| p.as_slice());
            }
        }
        match first_arcs.pixel_type_code {
            PIXEL_FLOAT16 => {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("f16c") {
                    // SAFETY: F16C hardware support verified at runtime above; `tile_slot < 16`.
                    unsafe {
                        accumulate_classic_runs_f16_f16c(&planes, tile_runs, stats_out);
                    }
                    return;
                }
                for r in tile_runs {
                    let Some(bytes) = planes[r.tile_slot as usize] else {
                        continue;
                    };
                    let len = r.len as usize;
                    let byte_start = (r.pix_off as usize) * 2;
                    if byte_start + len * 2 > bytes.len() {
                        continue;
                    }
                    let st = unsafe { stats_out.get_unchecked_mut(r.comp_slot as usize) };
                    let mut cnt = st.count;
                    let mut sum = st.sum;
                    let mut sum_sq = st.sum_sq;
                    let mut mn = st.min;
                    let mut mx = st.max;
                    for i in 0..len {
                        let o = byte_start + i * 2;
                        let bits = u16::from_ne_bytes(unsafe {
                            [*bytes.get_unchecked(o), *bytes.get_unchecked(o + 1)]
                        });
                        let v = unsafe { *lut.get_unchecked(bits as usize) };
                        if v.is_finite() {
                            let vf = v as f64;
                            cnt += 1;
                            sum += vf;
                            sum_sq += vf * vf;
                            if v < mn { mn = v; }
                            if v > mx { mx = v; }
                        }
                    }
                    st.count = cnt;
                    st.sum = sum;
                    st.sum_sq = sum_sq;
                    st.min = mn;
                    st.max = mx;
                }
                return;
            }
            PIXEL_FLOAT32 => {
                for r in tile_runs {
                    let Some(bytes) = planes[r.tile_slot as usize] else {
                        continue;
                    };
                    let len = r.len as usize;
                    let byte_start = (r.pix_off as usize) * 4;
                    if byte_start + len * 4 > bytes.len() {
                        continue;
                    }
                    let st = unsafe { stats_out.get_unchecked_mut(r.comp_slot as usize) };
                    let mut cnt = st.count;
                    let mut sum = st.sum;
                    let mut sum_sq = st.sum_sq;
                    let mut mn = st.min;
                    let mut mx = st.max;
                    for i in 0..len {
                        let o = byte_start + i * 4;
                        let v = f32::from_ne_bytes(unsafe {
                            [
                                *bytes.get_unchecked(o),
                                *bytes.get_unchecked(o + 1),
                                *bytes.get_unchecked(o + 2),
                                *bytes.get_unchecked(o + 3),
                            ]
                        });
                        if v.is_finite() {
                            let vf = v as f64;
                            cnt += 1;
                            sum += vf;
                            sum_sq += vf * vf;
                            if v < mn { mn = v; }
                            if v > mx { mx = v; }
                        }
                    }
                    st.count = cnt;
                    st.sum = sum;
                    st.sum_sq = sum_sq;
                    st.min = mn;
                    st.max = mx;
                }
                return;
            }
            _ => {}
        }
    }

    // Generic fallback for RGB, UINT16, UINT8, or >16 local tiles
    for r in tile_runs {
        let Some(Some(arcs)) = local_tiles.get(r.tile_slot as usize) else {
            continue;
        };
        let st = unsafe { stats_out.get_unchecked_mut(r.comp_slot as usize) };
        let len = r.len as usize;
        let off0 = r.pix_off as usize;
        if arcs.is_rgb {
            let Some(plane) = arcs.planes.first() else { continue };
            let bpp = (arcs.bytes_per_sample as usize).max(1);
            let n_px = (arcs.width as usize) * (arcs.height as usize);
            let stride: usize = if plane.len() >= n_px * 3 * bpp { 3 } else { 1 };
            let ch = ch_idx.min(stride.saturating_sub(1));
            for i in 0..len {
                let o = ((off0 + i) * stride + ch) * bpp;
                let v = if bpp == 1 && o < plane.len() {
                    plane[o] as f32
                } else if bpp == 2 && o + 2 <= plane.len() {
                    u16::from_ne_bytes([plane[o], plane[o + 1]]) as f32
                } else {
                    continue;
                };
                st.push(v);
            }
            continue;
        }
        let Some(bytes) = arcs.planes.get(ch_idx).map(|p| p.as_slice()) else {
            continue;
        };
        match arcs.pixel_type_code {
            PIXEL_FLOAT32 => {
                for i in 0..len {
                    let o = (off0 + i) * 4;
                    if o + 4 <= bytes.len() {
                        st.push(f32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]));
                    }
                }
            }
            PIXEL_FLOAT16 => {
                for i in 0..len {
                    let o = (off0 + i) * 2;
                    if o + 2 <= bytes.len() {
                        st.push(lut[u16::from_ne_bytes([bytes[o], bytes[o + 1]]) as usize]);
                    }
                }
            }
            PIXEL_UINT16 => {
                for i in 0..len {
                    let o = (off0 + i) * 2;
                    if o + 2 <= bytes.len() {
                        st.push(u16::from_ne_bytes([bytes[o], bytes[o + 1]]) as f32);
                    }
                }
            }
            PIXEL_UINT8 => {
                for i in 0..len {
                    if let Some(&b) = bytes.get(off0 + i) {
                        st.push(b as f32);
                    }
                }
            }
            _ => {}
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn sample_fg_f16_f16c(
    planes: &[Option<&[u8]>; 16],
    fg_locs: &[(u16, u32)],
    out_vals: &mut [f32],
) {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtss_f32, _mm_cvtsi32_si128};
    for (dst, &(slot, off)) in out_vals.iter_mut().zip(fg_locs.iter()) {
        if let Some(bytes) = planes.get(slot as usize).and_then(|&p| p) {
            let o = (off as usize) * 2;
            if o + 2 <= bytes.len() {
                unsafe {
                    let bits = u16::from_ne_bytes([*bytes.get_unchecked(o), *bytes.get_unchecked(o + 1)]);
                    *dst = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
                }
                continue;
            }
        }
        *dst = f32::NAN;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "f16c")]
unsafe fn copy_f16_row_f16c(src_bytes: &[u8], dst: &mut [f32], count: usize) {
    use std::arch::x86_64::{_mm_cvtph_ps, _mm_cvtss_f32, _mm_cvtsi32_si128, _mm_loadl_epi64, _mm_storeu_ps};
    let s_ptr = src_bytes.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let mut c = 0usize;
    while c + 4 <= count {
        unsafe {
            let h4 = _mm_loadl_epi64(s_ptr.add(c * 2) as *const _);
            _mm_storeu_ps(d_ptr.add(c), _mm_cvtph_ps(h4));
        }
        c += 4;
    }
    while c < count {
        unsafe {
            let o = c * 2;
            let bits = u16::from_ne_bytes([*s_ptr.add(o), *s_ptr.add(o + 1)]);
            *d_ptr.add(c) = _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(bits as i32)));
        }
        c += 1;
    }
}

#[inline]
fn sample_fg_channel_from_tiles(
    local_tiles: &[Option<&RawTileArcs>],
    ch_idx: usize,
    fg_locs: &[(u16, u32)],
    out_vals: &mut [f32],
    lut: &[f32; 65536],
) {
    // Common fast path: all tiles in the local grid share the same pixel type (`f16` or `f32`)
    let Some(first_arcs) = local_tiles.iter().flatten().next().copied() else {
        out_vals.fill(f32::NAN);
        return;
    };
    if !first_arcs.is_rgb {
        let mut planes: [Option<&[u8]>; 16] = [None; 16];
        let use_stack = local_tiles.len() <= planes.len();
        if use_stack {
            for (i, t) in local_tiles.iter().enumerate() {
                if let Some(a) = t {
                    planes[i] = a.planes.get(ch_idx).map(|p| p.as_slice());
                }
            }
        }
        match first_arcs.pixel_type_code {
            PIXEL_FLOAT16 if use_stack => {
                #[cfg(target_arch = "x86_64")]
                if std::arch::is_x86_feature_detected!("f16c") {
                    // SAFETY: F16C hardware support verified at runtime above.
                    unsafe {
                        sample_fg_f16_f16c(&planes, fg_locs, out_vals);
                    }
                    return;
                }
                for (dst, &(slot, off)) in out_vals.iter_mut().zip(fg_locs.iter()) {
                    if let Some(bytes) = planes.get(slot as usize).and_then(|&p| p) {
                        let o = (off as usize) * 2;
                        if o + 2 <= bytes.len() {
                            let bits = u16::from_ne_bytes(unsafe {
                                [*bytes.get_unchecked(o), *bytes.get_unchecked(o + 1)]
                            });
                            *dst = unsafe { *lut.get_unchecked(bits as usize) };
                            continue;
                        }
                    }
                    *dst = f32::NAN;
                }
                return;
            }
            PIXEL_FLOAT32 if use_stack => {
                for (dst, &(slot, off)) in out_vals.iter_mut().zip(fg_locs.iter()) {
                    if let Some(bytes) = planes.get(slot as usize).and_then(|&p| p) {
                        let o = (off as usize) * 4;
                        if o + 4 <= bytes.len() {
                            *dst = f32::from_ne_bytes(unsafe {
                                [
                                    *bytes.get_unchecked(o),
                                    *bytes.get_unchecked(o + 1),
                                    *bytes.get_unchecked(o + 2),
                                    *bytes.get_unchecked(o + 3),
                                ]
                            });
                            continue;
                        }
                    }
                    *dst = f32::NAN;
                }
                return;
            }
            _ => {}
        }
    }

    // Generic fallback for RGB, UINT16, UINT8, or >16 local tile grids
    for (dst, &(slot, off)) in out_vals.iter_mut().zip(fg_locs.iter()) {
        let Some(Some(arcs)) = local_tiles.get(slot as usize) else {
            *dst = f32::NAN;
            continue;
        };
        if arcs.is_rgb {
            let Some(plane) = arcs.planes.first() else { *dst = f32::NAN; continue; };
            let bpp = (arcs.bytes_per_sample as usize).max(1);
            let n_px = (arcs.width as usize) * (arcs.height as usize);
            let stride: usize = if plane.len() >= n_px * 3 * bpp { 3 } else { 1 };
            let ch = ch_idx.min(stride.saturating_sub(1));
            let o = ((off as usize) * stride + ch) * bpp;
            *dst = if bpp == 1 && o < plane.len() {
                plane[o] as f32
            } else if bpp == 2 && o + 2 <= plane.len() {
                u16::from_ne_bytes([plane[o], plane[o + 1]]) as f32
            } else {
                f32::NAN
            };
            continue;
        }
        let Some(bytes) = arcs.planes.get(ch_idx).map(|p| p.as_slice()) else {
            *dst = f32::NAN;
            continue;
        };
        *dst = match arcs.pixel_type_code {
            PIXEL_FLOAT32 => {
                let o = (off as usize) * 4;
                if o + 4 <= bytes.len() {
                    f32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]])
                } else {
                    f32::NAN
                }
            }
            PIXEL_FLOAT16 => {
                let o = (off as usize) * 2;
                if o + 2 <= bytes.len() {
                    lut[u16::from_ne_bytes([bytes[o], bytes[o + 1]]) as usize]
                } else {
                    f32::NAN
                }
            }
            PIXEL_UINT16 => {
                let o = (off as usize) * 2;
                if o + 2 <= bytes.len() {
                    u16::from_ne_bytes([bytes[o], bytes[o + 1]]) as f32
                } else {
                    f32::NAN
                }
            }
            PIXEL_UINT8 => bytes.get(off as usize).map_or(f32::NAN, |&b| b as f32),
            _ => f32::NAN,
        };
    }
}

#[allow(clippy::too_many_arguments)]
fn copy_tile_channel_to_f32(
    arcs: &RawTileArcs,
    plane_pos: usize,
    ch_idx: usize,
    tile_w: usize,
    sx0: usize,
    sy0: usize,
    copy_w: usize,
    copy_h: usize,
    dst: &mut [f32],
    dst_w: usize,
    dx0: usize,
    dy0: usize,
    lut: &[f32; 65536],
) {
    if arcs.is_rgb {
        let Some(plane) = arcs.planes.first() else { return };
        let bpp = (arcs.bytes_per_sample as usize).max(1);
        let stride: usize = if plane.len() >= tile_w * (sy0 + copy_h) * 3 * bpp { 3 } else { 1 };
        let ch = ch_idx.min(stride.saturating_sub(1));
        for r in 0..copy_h {
            let src_row = (sy0 + r) * tile_w;
            let dst_row = (dy0 + r) * dst_w + dx0;
            for c in 0..copy_w {
                let off = ((src_row + sx0 + c) * stride + ch) * bpp;
                let v = if bpp == 1 && off < plane.len() {
                    plane[off] as f32
                } else if bpp == 2 && off + 2 <= plane.len() {
                    u16::from_ne_bytes([plane[off], plane[off + 1]]) as f32
                } else {
                    0.0
                };
                dst[dst_row + c] = v;
            }
        }
        return;
    }

    let Some(plane) = arcs.planes.get(plane_pos) else { return };
    let bytes = plane.as_slice();
    match arcs.pixel_type_code {
        PIXEL_FLOAT32 => {
            for r in 0..copy_h {
                let src_base = ((sy0 + r) * tile_w + sx0) * 4;
                let dst_base = (dy0 + r) * dst_w + dx0;
                if src_base + copy_w * 4 > bytes.len() {
                    continue;
                }
                for c in 0..copy_w {
                    let o = src_base + c * 4;
                    dst[dst_base + c] =
                        f32::from_ne_bytes([bytes[o], bytes[o + 1], bytes[o + 2], bytes[o + 3]]);
                }
            }
        }
        PIXEL_FLOAT16 => {
            #[cfg(target_arch = "x86_64")]
            let use_f16c = std::arch::is_x86_feature_detected!("f16c");
            for r in 0..copy_h {
                let src_base = ((sy0 + r) * tile_w + sx0) * 2;
                let dst_base = (dy0 + r) * dst_w + dx0;
                if src_base + copy_w * 2 > bytes.len() {
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if use_f16c {
                    unsafe {
                        copy_f16_row_f16c(
                            &bytes[src_base..src_base + copy_w * 2],
                            &mut dst[dst_base..dst_base + copy_w],
                            copy_w,
                        );
                    }
                    continue;
                }
                for c in 0..copy_w {
                    let o = src_base + c * 2;
                    let bits = u16::from_ne_bytes([bytes[o], bytes[o + 1]]);
                    dst[dst_base + c] = unsafe { *lut.get_unchecked(bits as usize) };
                }
            }
        }
        PIXEL_UINT16 => {
            for r in 0..copy_h {
                let src_base = ((sy0 + r) * tile_w + sx0) * 2;
                let dst_base = (dy0 + r) * dst_w + dx0;
                if src_base + copy_w * 2 > bytes.len() {
                    continue;
                }
                for c in 0..copy_w {
                    let o = src_base + c * 2;
                    dst[dst_base + c] = u16::from_ne_bytes([bytes[o], bytes[o + 1]]) as f32;
                }
            }
        }
        PIXEL_UINT8 => {
            for r in 0..copy_h {
                let src_base = (sy0 + r) * tile_w + sx0;
                let dst_base = (dy0 + r) * dst_w + dx0;
                if src_base + copy_w > bytes.len() {
                    continue;
                }
                for c in 0..copy_w {
                    dst[dst_base + c] = bytes[src_base + c] as f32;
                }
            }
        }
        _ => {}
    }
}

fn tile_intersects_prepared(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    anns: &[PreparedAnn<'_>],
) -> bool {
    let corners = [
        (x0 as f32, y0 as f32),
        (x1 as f32, y0 as f32),
        (x1 as f32, y1 as f32),
        (x0 as f32, y1 as f32),
        (((x0 + x1) * 0.5) as f32, ((y0 + y1) * 0.5) as f32),
    ];
    for a in anns {
        if (a.bbox[2] as f64) < x0
            || (a.bbox[0] as f64) > x1
            || (a.bbox[3] as f64) < y0
            || (a.bbox[1] as f64) > y1
        {
            continue;
        }
        if corners.iter().any(|&(cx, cy)| a.contains(cx, cy)) {
            return true;
        }
        for pr in &a.rings {
            if (pr.bbox[2] as f64) < x0
                || (pr.bbox[0] as f64) > x1
                || (pr.bbox[3] as f64) < y0
                || (pr.bbox[1] as f64) > y1
            {
                continue;
            }
            if ring_intersects_rect(pr.ring, x0, y0, x1, y1) {
                return true;
            }
        }
    }
    false
}

fn ring_intersects_rect(ring: &Ring, x0: f64, y0: f64, x1: f64, y1: f64) -> bool {
    let n = ring.len();
    if n < 2 {
        return false;
    }
    for i in 0..n {
        let a = ring[i];
        let b = ring[(i + 1) % n];
        let ax = a[0] as f64;
        let ay = a[1] as f64;
        let bx = b[0] as f64;
        let by = b[1] as f64;
        if ax.max(bx) < x0 || ax.min(bx) > x1 || ay.max(by) < y0 || ay.min(by) > y1 {
            continue;
        }
        if (ax >= x0 && ax <= x1 && ay >= y0 && ay <= y1)
            || segment_intersects_aabb(ax, ay, bx, by, x0, y0, x1, y1)
        {
            return true;
        }
    }
    false
}

fn segment_intersects_aabb(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    rx0: f64,
    ry0: f64,
    rx1: f64,
    ry1: f64,
) -> bool {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;
    for (p, q) in [(-dx, x0 - rx0), (dx, rx1 - x0), (-dy, y0 - ry0), (dy, ry1 - y0)] {
        if p.abs() < 1e-12 {
            if q < 0.0 {
                return false;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 { return false; }
                if r > t0 { t0 = r; }
            } else {
                if r < t0 { return false; }
                if r < t1 { t1 = r; }
            }
        }
    }
    t0 <= t1
}

/// Fast even-odd scanline polygon rasterizer using precomputed per-ring bboxes (skips 99% of rings!).
fn rasterize_prepared_mask(
    anns: &[PreparedAnn<'_>],
    px0: usize,
    py0: usize,
    pw: usize,
    ph: usize,
    ds: f64,
) -> Vec<u8> {
    let mut mask = vec![0u8; pw * ph];
    let tile_fx0 = px0 as f64 * ds;
    let tile_fy0 = py0 as f64 * ds;
    let tile_fx1 = (px0 + pw) as f64 * ds;
    let tile_fy1 = (py0 + ph) as f64 * ds;
    let inv_ds = 1.0 / ds;

    let mut xs: Vec<f64> = Vec::with_capacity(64);
    for ann in anns {
        if (ann.bbox[2] as f64) < tile_fx0
            || (ann.bbox[0] as f64) > tile_fx1
            || (ann.bbox[3] as f64) < tile_fy0
            || (ann.bbox[1] as f64) > tile_fy1
        {
            continue;
        }
        let mut edges: Vec<(f64, f64, f64, f64)> = Vec::new();
        for pr in &ann.rings {
            // Note: even-odd scanline needs all rings overlapping `[tile_fy0, tile_fy1]` whose
            // max_x >= tile_fx0 (rings completely right of tile cannot flip parity inside tile!).
            if (pr.bbox[3] as f64) < tile_fy0
                || (pr.bbox[1] as f64) > tile_fy1
                || (pr.bbox[2] as f64) < tile_fx0
            {
                continue;
            }
            let ring = pr.ring;
            let n = ring.len();
            if n < 3 {
                continue;
            }
            for i in 0..n {
                let a = ring[i];
                let b = ring[(i + 1) % n];
                let (x0, y0, x1, y1) = if a[1] <= b[1] {
                    (a[0] as f64, a[1] as f64, b[0] as f64, b[1] as f64)
                } else {
                    (b[0] as f64, b[1] as f64, a[0] as f64, a[1] as f64)
                };
                if y1 < tile_fy0 || y0 > tile_fy1 || (y1 - y0).abs() < 1e-12 {
                    continue;
                }
                edges.push((x0, y0, x1, y1));
            }
        }
        if edges.is_empty() {
            continue;
        }
        for ly in 0..ph {
            let y = (py0 as f64 + ly as f64 + 0.5) * ds;
            xs.clear();
            for &(x0, y0, x1, y1) in &edges {
                if y >= y0 && y < y1 {
                    let t = (y - y0) / (y1 - y0);
                    xs.push(x0 + t * (x1 - x0));
                }
            }
            if xs.len() < 2 {
                continue;
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            let row = ly * pw;
            let mut k = 0;
            while k + 1 < xs.len() {
                let lx0 = ((xs[k] * inv_ds - px0 as f64).ceil() as isize).clamp(0, pw as isize) as usize;
                let lx1 = ((xs[k + 1] * inv_ds - px0 as f64).floor() as isize + 1).clamp(0, pw as isize) as usize;
                if lx0 < lx1 {
                    mask[row + lx0..row + lx1].fill(1);
                }
                k += 2;
            }
        }
    }
    mask
}
