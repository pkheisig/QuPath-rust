// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Tiled parallel Watershed Cell Detection runner for `qupath-desktop`.
//!
//! Reads tiles zero-copy via `SlideManager::read_tile_arcs_foreground` (hitting `TILE_RAM` first,
//! local NVMe `.qptl` per-channel Zstd cache second, and BigTIFF third), prunes tiles outside the
//! target annotation(s), executes `qupath_rust_core::cell_detect::detect_cells_in_tile` in parallel
//! across Rayon workers, and atomically updates `OpenedSlide`'s live `QpRustStore`.

use crate::geometry::{encode_wkb_rings, point_in_rings, ring_perimeter, Ring};
use crate::slides::{generate_uuid, LiveAnnotation, OpenedSlide, SlideManager, StoreClassEntry};
use bytemuck::Zeroable;
use qupath_rust_core::cache;
use qupath_rust_core::cell_detect::{
    build_measurement_schema, detect_cells_in_tile, CellDetectTileParams, DetectedCell,
    MeasurementSchemaMode,
};
use qupath_rust_core::qpdata::{
    write_store_file_rust, CompactObject, QpRustStore, KIND_ANNOTATION, KIND_CELL, KIND_DETECTION,
    KIND_ROOT, ROI_NONE, ROI_POLYGON, ROI_WKB_GEOMETRY,
};
use qupath_rust_core::tiff::{
    f16_bits_to_f32, RawTileArcs, PIXEL_FLOAT16, PIXEL_FLOAT32, PIXEL_UINT16, PIXEL_UINT8,
};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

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
    /// Optional annotation IDs to restrict detection to.
    pub annotation_ids: Option<Vec<String>>,
    /// Optional explicit full-res rectangle `[min_x, min_y, max_x, max_y]` (used when no
    /// `annotation_ids` are supplied, e.g. current viewport or ROI benchmark).
    pub region: Option<[f64; 4]>,
    /// Replace existing detections/cells inside the target region (default `true`).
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

        // 1. Choose finest pyramid level matching `requested_pixel_size_um` (exact QuPath logic)
        let native_um = meta
            .pixel_width_microns
            .filter(|v| *v > 0.0 && v.is_finite())
            .unwrap_or(0.0);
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
            + 12)
            .clamp(16, 96);

        let _pin = slide.pin_store();

        // 2. Resolve target scope (selected annotations -> explicit region -> all annotations -> whole slide)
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

        let mut active_tiles: Vec<(usize, usize)> = Vec::new();
        for ty in ty_min..=ty_max {
            let y0_full = (ty * th) as f64 * ds;
            let y1_full = ((ty + 1) * th).min(lh) as f64 * ds;
            for tx in tx_min..=tx_max {
                let x0_full = (tx * tw) as f64 * ds;
                let x1_full = ((tx + 1) * tw).min(lw) as f64 * ds;
                let keep = match &scope {
                    TargetScope::WholeSlide | TargetScope::Rect(_) => true,
                    TargetScope::Annotations(anns) => {
                        tile_intersects_annotations(x0_full, y0_full, x1_full, y1_full, anns)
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

        // 4. Collect every unique TIFF tile needed (including ±halo neighbor tiles) & fetch ONCE in parallel!
        let mut unique_needed: HashSet<(u32, u32)> = HashSet::with_capacity(active_tiles.len() * 2);
        for &(tx, ty) in &active_tiles {
            let cx0 = tx * tw;
            let cy0 = ty * th;
            let cx1 = ((tx + 1) * tw).min(lw);
            let cy1 = ((ty + 1) * th).min(lh);
            let px0 = cx0.saturating_sub(halo);
            let py0 = cy0.saturating_sub(halo);
            let px1 = (cx1 + halo).min(lw);
            let py1 = (cy1 + halo).min(lh);
            let ntx0 = px0 / tw;
            let nty0 = py0 / th;
            let ntx1 = (px1.saturating_sub(1) / tw).min(ntx - 1);
            let nty1 = (py1.saturating_sub(1) / th).min(nty - 1);
            for nty_i in nty0..=nty1 {
                for ntx_i in ntx0..=ntx1 {
                    unique_needed.insert((ntx_i as u32, nty_i as u32));
                }
            }
        }

        let channels_to_read: Vec<u32> = if req.make_measurements {
            (0..size_c as u32).collect()
        } else {
            vec![req.channel as u32]
        };
        let det_plane_pos = if req.make_measurements { req.channel } else { 0 };

        qupath_rust_core::init_rayon_once();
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
        let t_fetch_ms = fetch_started.elapsed().as_millis() as u64;

        // 5. Run pure-Rust Watershed Cell Detection in parallel across all active tiles!
        let detect_started = Instant::now();
        let tiles_processed = active_tiles.len();
        let per_tile_cells: Vec<Vec<DetectedCell>> = active_tiles
            .par_iter()
            .map(|&(tx, ty)| {
                let cx0 = tx * tw;
                let cy0 = ty * th;
                let cx1 = ((tx + 1) * tw).min(lw);
                let cy1 = ((ty + 1) * th).min(lh);
                let px0 = cx0.saturating_sub(halo);
                let py0 = cy0.saturating_sub(halo);
                let px1 = (cx1 + halo).min(lw);
                let py1 = (cy1 + halo).min(lh);
                let pw = px1 - px0;
                let ph = py1 - py0;
                let core = [cx0 - px0, cy0 - py0, cx1 - px0, cy1 - py0];

                let n_read_ch = channels_to_read.len();
                let mut planes_f32: Vec<Vec<f32>> = vec![vec![0.0f32; pw * ph]; n_read_ch];

                let ntx0 = px0 / tw;
                let nty0 = py0 / th;
                let ntx1 = (px1.saturating_sub(1) / tw).min(ntx - 1);
                let nty1 = (py1.saturating_sub(1) / th).min(nty - 1);

                for nty_i in nty0..=nty1 {
                    let tile_gy0 = nty_i * th;
                    for ntx_i in ntx0..=ntx1 {
                        let Some(arcs) = tile_map.get(&(ntx_i as u32, nty_i as u32)) else {
                            continue;
                        };
                        let tile_gx0 = ntx_i * tw;
                        let tile_w = arcs.width as usize;
                        let tile_h = arcs.height as usize;
                        let ov_x0 = px0.max(tile_gx0);
                        let ov_y0 = py0.max(tile_gy0);
                        let ov_x1 = px1.min(tile_gx0 + tile_w);
                        let ov_y1 = py1.min(tile_gy0 + tile_h);
                        if ov_x0 >= ov_x1 || ov_y0 >= ov_y1 {
                            continue;
                        }
                        let copy_w = ov_x1 - ov_x0;
                        let copy_h = ov_y1 - ov_y0;
                        let sx0 = ov_x0 - tile_gx0;
                        let sy0 = ov_y0 - tile_gy0;
                        let dx0 = ov_x0 - px0;
                        let dy0 = ov_y0 - py0;

                        for c_i in 0..n_read_ch {
                            let ch_idx = channels_to_read[c_i] as usize;
                            copy_tile_channel_to_f32(
                                arcs,
                                c_i,
                                ch_idx,
                                tile_w,
                                sx0,
                                sy0,
                                copy_w,
                                copy_h,
                                &mut planes_f32[c_i],
                                pw,
                                dx0,
                                dy0,
                            );
                        }
                    }
                }

                let roi_mask_opt: Option<Vec<u8>> = match &scope {
                    TargetScope::WholeSlide => None,
                    TargetScope::Rect(r) => {
                        let rx0 = (r[0].min(r[2]) / ds).floor() as isize;
                        let ry0 = (r[1].min(r[3]) / ds).floor() as isize;
                        let rx1 = (r[0].max(r[2]) / ds).ceil() as isize;
                        let ry1 = (r[1].max(r[3]) / ds).ceil() as isize;
                        let mut m = vec![0u8; pw * ph];
                        for ly in 0..ph {
                            let gy = (py0 + ly) as isize;
                            if gy < ry0 || gy >= ry1 {
                                continue;
                            }
                            let lx_start = (rx0 - px0 as isize).clamp(0, pw as isize) as usize;
                            let lx_end = (rx1 - px0 as isize).clamp(0, pw as isize) as usize;
                            if lx_start < lx_end {
                                m[ly * pw + lx_start..ly * pw + lx_end].fill(1);
                            }
                        }
                        Some(m)
                    }
                    TargetScope::Annotations(anns) => {
                        Some(rasterize_annotations_mask(anns, px0, py0, pw, ph, ds))
                    }
                };

                let det_slice = &planes_f32[det_plane_pos];
                let meas_slices: Vec<&[f32]> = if req.make_measurements {
                    planes_f32.iter().map(Vec::as_slice).collect()
                } else {
                    Vec::new()
                };

                detect_cells_in_tile(
                    pw,
                    ph,
                    px0 as f64,
                    py0 as f64,
                    core,
                    det_slice,
                    &meas_slices,
                    roi_mask_opt.as_deref(),
                    &tile_params,
                )
            })
            .collect();

        drop(tile_map);
        let t_detect_ms = detect_started.elapsed().as_millis() as u64;

        let detected_count: usize = per_tile_cells.iter().map(Vec::len).sum();

        // 6. Atomically rebuild & swap slide's live `QpRustStore`
        let store_started = Instant::now();
        let _mutate = slide.store_mutate_lock.lock();

        // Determine channel names (prefer live display names so downstream classifiers match!)
        let channel_names: Vec<String> = {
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

        let mut objects: Vec<CompactObject> = Vec::with_capacity(live_anns.len() + detected_count + 1);
        let mut verts: Vec<f32> = Vec::with_capacity(detected_count * 48);
        let mut wkb: Vec<u8> = Vec::new();
        let mut meas: Vec<f32> = Vec::with_capacity(detected_count * new_schema.len());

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
                let off = u32::try_from(verts.len())
                    .map_err(|_| "vertex buffer overflow".to_string())?;
                for &[x, y] in &ann.rings[0] {
                    verts.push(x);
                    verts.push(y);
                }
                (ROI_POLYGON, off, (ann.rings[0].len() * 2) as u32)
            } else {
                let encoded = encode_wkb_rings(&ann.rings, &ann.hole_flags);
                let off = u32::try_from(wkb.len())
                    .map_err(|_| "WKB buffer overflow".to_string())?;
                let len = u32::try_from(encoded.len())
                    .map_err(|_| "WKB geometry exceeds 4 GiB limit".to_string())?;
                wkb.extend_from_slice(&encoded);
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

        // Preserve existing detections/cells outside the replaced target scope (or all if !replace_existing)
        if let Some(ref s) = old_store_opt {
            let keep_some_existing = !req.replace_existing || !matches!(scope, TargetScope::WholeSlide);
            if keep_some_existing {
                let old_objs = s.objects();
                let old_verts = s.verts();
                let old_wkb = s.wkb();
                let old_meas = s.meas();
                let has_ov = live_overrides.len() == old_objs.len();
                for (i, o) in old_objs.iter().enumerate() {
                    if o.kind == KIND_ROOT || o.kind == KIND_ANNOTATION {
                        continue;
                    }
                    if req.replace_existing && object_in_scope(o, &scope) {
                        continue;
                    }
                    let mut copy = *o;
                    copy.parent_idx = 0;
                    if has_ov {
                        copy.class_idx = live_overrides[i];
                    }
                    match o.roi_kind {
                        ROI_NONE => {}
                        ROI_WKB_GEOMETRY => {
                            let off = o.roi_off as usize;
                            let len = o.roi_len as usize;
                            if len > 0 && off.saturating_add(len) <= old_wkb.len() {
                                copy.roi_off = u32::try_from(wkb.len())
                                    .map_err(|_| "WKB buffer overflow".to_string())?;
                                wkb.extend_from_slice(&old_wkb[off..off + len]);
                            }
                        }
                        _ => {
                            let off = o.roi_off as usize;
                            let len = o.roi_len as usize;
                            if len > 0 && off.saturating_add(len) <= old_verts.len() {
                                copy.roi_off = u32::try_from(verts.len())
                                    .map_err(|_| "vertex buffer overflow".to_string())?;
                                verts.extend_from_slice(&old_verts[off..off + len]);
                            }
                        }
                    }
                    match o.nuc_kind {
                        ROI_NONE => {}
                        ROI_WKB_GEOMETRY => {
                            let off = o.nuc_off as usize;
                            let len = o.nuc_len as usize;
                            if len > 0 && off.saturating_add(len) <= old_wkb.len() {
                                copy.nuc_off = u32::try_from(wkb.len())
                                    .map_err(|_| "WKB buffer overflow".to_string())?;
                                wkb.extend_from_slice(&old_wkb[off..off + len]);
                            }
                        }
                        _ => {
                            let off = o.nuc_off as usize;
                            let len = o.nuc_len as usize;
                            if len > 0 && off.saturating_add(len) <= old_verts.len() {
                                copy.nuc_off = u32::try_from(verts.len())
                                    .map_err(|_| "vertex buffer overflow".to_string())?;
                                verts.extend_from_slice(&old_verts[off..off + len]);
                            }
                        }
                    }
                    if o.meas_schema_idx >= 0 && o.meas_len > 0 {
                        let off = o.meas_off as usize;
                        let len = o.meas_len as usize;
                        if off.saturating_add(len) <= old_meas.len() {
                            copy.meas_off = u32::try_from(meas.len())
                                .map_err(|_| "measurement buffer overflow".to_string())?;
                            meas.extend_from_slice(&old_meas[off..off + len]);
                        }
                    }
                    objects.push(copy);
                }
            }
        }

        // Append newly detected cells
        for tile_cells in per_tile_cells {
            for cell in tile_cells {
                let (hi, lo, _) = generate_uuid();
                let roi_off = u32::try_from(verts.len())
                    .map_err(|_| "vertex buffer overflow".to_string())?;
                let roi_len = cell.cell_verts.len() as u32;
                verts.extend_from_slice(&cell.cell_verts);

                let (nuc_kind, nuc_off, nuc_len) = if !cell.nuc_verts.is_empty() {
                    let off = u32::try_from(verts.len())
                        .map_err(|_| "vertex buffer overflow".to_string())?;
                    let len = cell.nuc_verts.len() as u32;
                    verts.extend_from_slice(&cell.nuc_verts);
                    (ROI_POLYGON, off, len)
                } else {
                    (ROI_NONE, 0, 0)
                };

                let (m_sid, m_off, m_len) = if new_schema_idx >= 0 && !cell.measurements.is_empty() {
                    let off = u32::try_from(meas.len())
                        .map_err(|_| "measurement buffer overflow".to_string())?;
                    let len = cell.measurements.len() as u32;
                    meas.extend_from_slice(&cell.measurements);
                    (new_schema_idx, off, len)
                } else {
                    (-1, 0, 0)
                };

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

        // Write live store to a staging file in cache dir (automatically cleaned on next detect/save)
        let stage_dir = cache::cache_root()
            .map(|r| r.join("qpdata"))
            .unwrap_or_else(|| self.data_dir.clone());
        let _ = fs::create_dir_all(&stage_dir);
        static DETECT_LIVE_SEQ: AtomicU64 = AtomicU64::new(1);
        let live_qprust = stage_dir.join(format!(
            "detect_live_{}_{}.qprust",
            std::process::id(),
            DETECT_LIVE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        write_store_file_rust(
            &live_qprust,
            0,
            0,
            &meta_bytes,
            &objects,
            &verts,
            &wkb,
            &meas,
        )?;
        let new_store = Arc::new(QpRustStore::open(&live_qprust, 0, 0)?);

        // Swap atomically under canonical lock order (`store -> store_meta -> qprust_path -> live -> counts_cache`)
        let old_temp_path: Option<PathBuf> = {
            let mut s_lock = slide.store.write();
            let mut m_lock = slide.store_meta.write();
            let mut p_lock = slide.qprust_path.write();
            let mut live = slide.live.write();
            let prev_path = p_lock.clone();
            *s_lock = Some(Arc::clone(&new_store));
            *m_lock = new_meta;
            *p_lock = Some(live_qprust);
            live.object_class_overrides.clear();
            live.object_class_overrides.shrink_to_fit();
            live.dirty = true;
            live.edit_gen = live.edit_gen.wrapping_add(1);
            *slide.counts_cache.write() = None;
            prev_path
        };

        // Drop our old reference before attempting to remove superseded temp file
        drop(old_store_opt);
        if let Some(prev) = old_temp_path {
            if prev
                .file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("detect_live_"))
            {
                let _ = fs::remove_file(prev);
            }
        }

        // Warm R*-tree in background so immediate hit-test / vector overlay is instant
        let bg_store = Arc::clone(&new_store);
        let _ = std::thread::Builder::new()
            .name("qupath-rtree-detect".into())
            .spawn(move || bg_store.warm_rtree());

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
// Tile Pixel Extraction & Polygon Scanline Rasterization Helpers
// ============================================================================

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
            for r in 0..copy_h {
                let src_base = ((sy0 + r) * tile_w + sx0) * 2;
                let dst_base = (dy0 + r) * dst_w + dx0;
                if src_base + copy_w * 2 > bytes.len() {
                    continue;
                }
                for c in 0..copy_w {
                    let o = src_base + c * 2;
                    dst[dst_base + c] = f16_bits_to_f32(u16::from_ne_bytes([bytes[o], bytes[o + 1]]));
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

fn tile_intersects_annotations(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    anns: &[LiveAnnotation],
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
        if corners.iter().any(|&(cx, cy)| point_in_rings(cx, cy, &a.rings)) {
            return true;
        }
        for ring in &a.rings {
            if ring_intersects_rect(ring, x0, y0, x1, y1) {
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

/// Fast even-odd scanline polygon rasterizer for a padded tile `(px0..px0+pw, py0..py0+ph)`.
fn rasterize_annotations_mask(
    anns: &[LiveAnnotation],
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
        // Collect only edges whose vertical span overlaps `[tile_fy0, tile_fy1]`
        let mut edges: Vec<(f64, f64, f64, f64)> = Vec::new();
        for ring in &ann.rings {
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

fn object_in_scope(o: &CompactObject, scope: &TargetScope) -> bool {
    match scope {
        TargetScope::WholeSlide => true,
        TargetScope::Rect(r) => {
            let x0 = r[0].min(r[2]) as f32;
            let y0 = r[1].min(r[3]) as f32;
            let x1 = r[0].max(r[2]) as f32;
            let y1 = r[1].max(r[3]) as f32;
            o.centroid_x >= x0 && o.centroid_x <= x1 && o.centroid_y >= y0 && o.centroid_y <= y1
        }
        TargetScope::Annotations(anns) => anns.iter().any(|a| {
            o.centroid_x >= a.bbox[0]
                && o.centroid_x <= a.bbox[2]
                && o.centroid_y >= a.bbox[1]
                && o.centroid_y <= a.bbox[3]
                && point_in_rings(o.centroid_x, o.centroid_y, &a.rings)
        }),
    }
}
