// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Off-heap R*-tree spatial index, parallel `resolveHierarchy` point-in-polygon,
//! and parallel polygon/cell overlay rasterizer.

use parking_lot::RwLock;
use rayon::prelude::*;
use rstar::{RTree, RTreeObject, AABB};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

#[derive(Clone, Copy, Debug)]
struct IndexedBox {
    id: u32,
    z: i32,
    t: i32,
    kind: u8, // 1=annotation, 2=detection, 3=cell, 4=tile, 5=tma
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl RTreeObject for IndexedBox {
    type Envelope = AABB<[f32; 2]>;

    #[inline]
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.min_x, self.min_y], [self.max_x, self.max_y])
    }
}

pub struct SpatialIndexHandle {
    tree: RTree<IndexedBox>,
    count: usize,
}

static SPATIAL_REG: OnceLock<RwLock<HashMap<u64, Arc<SpatialIndexHandle>>>> = OnceLock::new();
static SPATIAL_NEXT_ID: AtomicU64 = AtomicU64::new(1);

fn spatial_reg() -> &'static RwLock<HashMap<u64, Arc<SpatialIndexHandle>>> {
    SPATIAL_REG.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Bulk-load an R*-tree from parallel arrays of object bounds.
/// Much faster than JTS Quadtree incremental insertion and uses zero JVM heap!
/// Returns handle > 0 on success, 0 on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_spatial_build(
    n: usize,
    ids_ptr: *const u32,
    kinds_ptr: *const u8,
    zs_ptr: *const i32,
    ts_ptr: *const i32,
    bounds_ptr: *const f32, // 4 floats per object: [min_x, min_y, max_x, max_y]
) -> u64 {
    if n == 0 {
        let handle = Arc::new(SpatialIndexHandle {
            tree: RTree::new(),
            count: 0,
        });
        let id = SPATIAL_NEXT_ID.fetch_add(1, Ordering::Relaxed);
        spatial_reg().write().insert(id, handle);
        return id;
    }
    if ids_ptr.is_null() || kinds_ptr.is_null() || zs_ptr.is_null() || ts_ptr.is_null() || bounds_ptr.is_null() {
        return 0;
    }
    let ids = unsafe { std::slice::from_raw_parts(ids_ptr, n) };
    let kinds = unsafe { std::slice::from_raw_parts(kinds_ptr, n) };
    let zs = unsafe { std::slice::from_raw_parts(zs_ptr, n) };
    let ts = unsafe { std::slice::from_raw_parts(ts_ptr, n) };
    let bounds = unsafe { std::slice::from_raw_parts(bounds_ptr, n * 4) };

    let items: Vec<IndexedBox> = (0..n)
        .into_par_iter()
        .map(|i| {
            let b = i * 4;
            let x0 = bounds[b];
            let y0 = bounds[b + 1];
            let x1 = bounds[b + 2].max(x0);
            let y1 = bounds[b + 3].max(y0);
            IndexedBox {
                id: ids[i],
                z: zs[i],
                t: ts[i],
                kind: kinds[i],
                min_x: x0,
                min_y: y0,
                max_x: x1,
                max_y: y1,
            }
        })
        .collect();

    let tree = RTree::bulk_load(items);
    let handle = Arc::new(SpatialIndexHandle { tree, count: n });
    let id = SPATIAL_NEXT_ID.fetch_add(1, Ordering::Relaxed);
    spatial_reg().write().insert(id, handle);
    id
}

/// Query all objects intersecting `[min_x, min_y, max_x, max_y]` on plane `(z, t)` (pass `z < 0` or `t < 0` to ignore plane),
/// optionally filtering by `kind_mask` (bit `k` = `(1 << kind)`, 0 = all).
/// Writes matching IDs into `out_ids[0..out_cap]`.
/// Returns total number of matches (may exceed `out_cap`, in which case caller can resize and re-query).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_spatial_query(
    handle_id: u64,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    z: i32,
    t: i32,
    kind_mask: u32,
    out_ids_ptr: *mut u32,
    out_cap: usize,
) -> usize {
    let handle = {
        let reg = spatial_reg().read();
        reg.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return 0;
    };
    let env = AABB::from_corners([min_x, min_y], [max_x.max(min_x), max_y.max(min_y)]);
    let out = if out_ids_ptr.is_null() || out_cap == 0 {
        &mut [][..]
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_ids_ptr, out_cap) }
    };
    let mut total = 0usize;
    for item in handle.tree.locate_in_envelope_intersecting(&env) {
        if z >= 0 && item.z != z {
            continue;
        }
        if t >= 0 && item.t != t {
            continue;
        }
        if kind_mask != 0 && (kind_mask & (1u32 << item.kind)) == 0 {
            continue;
        }
        if total < out.len() {
            out[total] = item.id;
        }
        total += 1;
    }
    total
}

#[unsafe(no_mangle)]
pub extern "C" fn qupath_spatial_count(handle_id: u64) -> usize {
    spatial_reg().read().get(&handle_id).map(|h| h.count).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn qupath_spatial_free(handle_id: u64) {
    spatial_reg().write().remove(&handle_id);
}

/// Ray-casting point-in-polygon test on a closed flat vertex slice `[x0, y0, x1, y1, ...]`.
#[inline]
pub fn point_in_polygon(px: f32, py: f32, verts: &[f32]) -> bool {
    let n = verts.len() / 2;
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = verts[i * 2];
        let yi = verts[i * 2 + 1];
        let xj = verts[j * 2];
        let yj = verts[j * 2 + 1];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Parallel point-in-polygon batch assignment for `resolveHierarchy`:
/// Given `n_polys` candidate parent annotations (ordered smallest-area first!) and `n_points` detection centroids,
/// assigns each detection to the index of the first containing annotation (or -1 if none).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_assign_parents_batch(
    n_polys: usize,
    poly_bounds_ptr: *const f32,  // [min_x, min_y, max_x, max_y] * n_polys
    poly_offsets_ptr: *const u32, // start float index into poly_verts (x,y pairs)
    poly_lens_ptr: *const u32,    // number of floats (2 * n_verts)
    poly_verts_ptr: *const f32,
    poly_verts_len: usize,
    n_points: usize,
    points_xy_ptr: *const f32,    // [cx, cy] * n_points
    out_parent_idx_ptr: *mut i32, // length n_points
) -> i32 {
    if n_points == 0 {
        return 0;
    }
    if out_parent_idx_ptr.is_null() || points_xy_ptr.is_null() {
        return -1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_parent_idx_ptr, n_points) };
    if n_polys == 0 {
        out.fill(-1);
        return 0;
    }
    if poly_bounds_ptr.is_null() || poly_offsets_ptr.is_null() || poly_lens_ptr.is_null() || poly_verts_ptr.is_null() {
        return -2;
    }
    let bounds = unsafe { std::slice::from_raw_parts(poly_bounds_ptr, n_polys * 4) };
    let offsets = unsafe { std::slice::from_raw_parts(poly_offsets_ptr, n_polys) };
    let lens = unsafe { std::slice::from_raw_parts(poly_lens_ptr, n_polys) };
    let verts = unsafe { std::slice::from_raw_parts(poly_verts_ptr, poly_verts_len) };
    let pts = unsafe { std::slice::from_raw_parts(points_xy_ptr, n_points * 2) };

    // Build an R-tree over annotation bounding boxes
    let poly_boxes: Vec<IndexedBox> = (0..n_polys)
        .map(|i| {
            let b = i * 4;
            IndexedBox {
                id: i as u32,
                z: 0,
                t: 0,
                kind: 1,
                min_x: bounds[b],
                min_y: bounds[b + 1],
                max_x: bounds[b + 2].max(bounds[b]),
                max_y: bounds[b + 3].max(bounds[b + 1]),
            }
        })
        .collect();
    let tree = RTree::bulk_load(poly_boxes);

    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let px = pts[i * 2];
        let py = pts[i * 2 + 1];
        let env = AABB::from_point([px, py]);
        let mut best: i32 = -1;
        for cand in tree.locate_in_envelope_intersecting(&env) {
            let pid = cand.id as i32;
            if best >= 0 && pid >= best {
                continue;
            }
            let off = offsets[cand.id as usize] as usize;
            let len = lens[cand.id as usize] as usize;
            if off + len <= verts.len() && point_in_polygon(px, py, &verts[off..off + len]) {
                best = pid;
            }
        }
        *slot = best;
    });

    0
}

/// Fast CPU rasterizer for QuPath detection overlays (`PathHierarchyImageServer` / `HierarchyOverlay`).
/// Draws filled and/or stroked polygons (or fast 1-2px dots when zoomed out) into an ARGB (`u32`) tile buffer.
///
/// - `origin_x`, `origin_y`, `downsample`: maps image `(ix, iy)` -> tile `((ix - origin_x)/downsample, (iy - origin_y)/downsample)`
/// - `mode`: bit 0 = fill, bit 1 = stroke
/// - `fill_alpha`: 0..255 opacity applied to fill
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_rasterize_polygons(
    tile_w: u32,
    tile_h: u32,
    origin_x: f32,
    origin_y: f32,
    downsample: f32,
    n_polys: usize,
    poly_offsets_ptr: *const u32,
    poly_lens_ptr: *const u32,
    poly_colors_ptr: *const u32, // 0xAARRGGBB
    verts_ptr: *const f32,
    verts_len: usize,
    mode: u32,
    fill_alpha: u8,
    out_argb_ptr: *mut u32,
) -> i32 {
    if out_argb_ptr.is_null() || tile_w == 0 || tile_h == 0 || downsample <= 0.0 {
        return -1;
    }
    let tw = tile_w as usize;
    let th = tile_h as usize;
    let out = unsafe { std::slice::from_raw_parts_mut(out_argb_ptr, tw * th) };
    if n_polys == 0 || poly_offsets_ptr.is_null() || poly_lens_ptr.is_null() || poly_colors_ptr.is_null() || verts_ptr.is_null() {
        return 0;
    }

    let offsets = unsafe { std::slice::from_raw_parts(poly_offsets_ptr, n_polys) };
    let lens = unsafe { std::slice::from_raw_parts(poly_lens_ptr, n_polys) };
    let colors = unsafe { std::slice::from_raw_parts(poly_colors_ptr, n_polys) };
    let verts = unsafe { std::slice::from_raw_parts(verts_ptr, verts_len) };

    let inv_ds = 1.0f32 / downsample;
    let do_fill = (mode & 1) != 0 && fill_alpha > 0;
    let do_stroke = (mode & 2) != 0;

    let mut xs_buf: Vec<f32> = Vec::with_capacity(64);
    let mut ys_buf: Vec<f32> = Vec::with_capacity(64);
    let mut nodes: Vec<f32> = Vec::with_capacity(32);

    for p in 0..n_polys {
        let off = offsets[p] as usize;
        let len = lens[p] as usize;
        let n_v = len / 2;
        if n_v < 2 || off + len > verts.len() {
            continue;
        }
        let col = colors[p];
        let base_rgb = col & 0x00FFFFFF;
        let stroke_col = if (col >> 24) == 0 { 0xFF000000 | base_rgb } else { col };
        let fill_col = ((fill_alpha as u32) << 24) | base_rgb;

        xs_buf.clear();
        ys_buf.clear();
        let mut min_x = f32::INFINITY;
        let mut min_y = f32::INFINITY;
        let mut max_x = f32::NEG_INFINITY;
        let mut max_y = f32::NEG_INFINITY;

        for i in 0..n_v {
            let x = (verts[off + i * 2] - origin_x) * inv_ds;
            let y = (verts[off + i * 2 + 1] - origin_y) * inv_ds;
            xs_buf.push(x);
            ys_buf.push(y);
            if x < min_x { min_x = x; }
            if x > max_x { max_x = x; }
            if y < min_y { min_y = y; }
            if y > max_y { max_y = y; }
        }

        if max_x < 0.0 || max_y < 0.0 || min_x >= tw as f32 || min_y >= th as f32 {
            continue;
        }

        // Fast path for tiny polygons (< 2px wide/tall when zoomed out)
        if (max_x - min_x) <= 2.0 && (max_y - min_y) <= 2.0 {
            let x0 = (min_x.floor() as isize).clamp(0, tw as isize - 1) as usize;
            let y0 = (min_y.floor() as isize).clamp(0, th as isize - 1) as usize;
            let x1 = (max_x.ceil() as isize).clamp(0, tw as isize - 1) as usize;
            let y1 = (max_y.ceil() as isize).clamp(0, th as isize - 1) as usize;
            for yy in y0..=y1 {
                let row = &mut out[yy * tw..(yy + 1) * tw];
                for xx in x0..=x1 {
                    row[xx] = stroke_col;
                }
            }
            continue;
        }

        if do_fill && n_v >= 3 {
            let y0 = (min_y.floor() as isize).max(0) as usize;
            let y1 = (max_y.ceil() as isize).min(th as isize - 1).max(0) as usize;
            for yy in y0..=y1 {
                let py = yy as f32 + 0.5;
                nodes.clear();
                let mut j = n_v - 1;
                for i in 0..n_v {
                    let yi = ys_buf[i];
                    let yj = ys_buf[j];
                    if (yi < py && yj >= py) || (yj < py && yi >= py) {
                        let xi = xs_buf[i];
                        let xj = xs_buf[j];
                        nodes.push(xi + (py - yi) / (yj - yi) * (xj - xi));
                    }
                    j = i;
                }
                nodes.sort_unstable_by(|a, b| a.total_cmp(b));
                let row = &mut out[yy * tw..(yy + 1) * tw];
                for pair in nodes.chunks_exact(2) {
                    let sx = (pair[0].ceil() as isize).max(0) as usize;
                    let ex = (pair[1].floor() as isize).min(tw as isize - 1);
                    if ex >= sx as isize {
                        let ex = ex as usize;
                        for xx in sx..=ex {
                            row[xx] = alpha_blend_over(row[xx], fill_col);
                        }
                    }
                }
            }
        }

        if do_stroke {
            for i in 0..n_v {
                let j = if i + 1 < n_v { i + 1 } else { 0 };
                draw_line_bresenham(
                    out,
                    tw,
                    th,
                    xs_buf[i].round() as i32,
                    ys_buf[i].round() as i32,
                    xs_buf[j].round() as i32,
                    ys_buf[j].round() as i32,
                    stroke_col,
                );
            }
        }
    }

    0
}

#[inline]
pub(crate) fn rasterize_polygon_verts(
    out: &mut [u32],
    tw: usize,
    th: usize,
    origin_x: f32,
    origin_y: f32,
    inv_ds: f32,
    verts: &[f32],
    col: u32,
    do_fill: bool,
    do_stroke: bool,
    fill_alpha: u8,
    xs_buf: &mut Vec<f32>,
    ys_buf: &mut Vec<f32>,
    nodes: &mut Vec<f32>,
) {
    let n_v = verts.len() / 2;
    if n_v < 2 {
        return;
    }
    let base_rgb = col & 0x00FFFFFF;
    let stroke_col = if (col >> 24) == 0 { 0xFF000000 | base_rgb } else { col };
    let fill_col = ((fill_alpha as u32) << 24) | base_rgb;

    xs_buf.clear();
    ys_buf.clear();
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;

    for i in 0..n_v {
        let x = (verts[i * 2] - origin_x) * inv_ds;
        let y = (verts[i * 2 + 1] - origin_y) * inv_ds;
        xs_buf.push(x);
        ys_buf.push(y);
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }

    if max_x < 0.0 || max_y < 0.0 || min_x >= tw as f32 || min_y >= th as f32 {
        return;
    }

    if (max_x - min_x) <= 2.0 && (max_y - min_y) <= 2.0 {
        let x0 = (min_x.floor() as isize).clamp(0, tw as isize - 1) as usize;
        let y0 = (min_y.floor() as isize).clamp(0, th as isize - 1) as usize;
        let x1 = (max_x.ceil() as isize).clamp(0, tw as isize - 1) as usize;
        let y1 = (max_y.ceil() as isize).clamp(0, th as isize - 1) as usize;
        for yy in y0..=y1 {
            let row = &mut out[yy * tw..(yy + 1) * tw];
            for xx in x0..=x1 {
                row[xx] = stroke_col;
            }
        }
        return;
    }

    if do_fill && n_v >= 3 {
        let y0 = (min_y.floor() as isize).max(0) as usize;
        let y1 = (max_y.ceil() as isize).min(th as isize - 1).max(0) as usize;
        for yy in y0..=y1 {
            let py = yy as f32 + 0.5;
            nodes.clear();
            let mut j = n_v - 1;
            for i in 0..n_v {
                let yi = ys_buf[i];
                let yj = ys_buf[j];
                if (yi < py && yj >= py) || (yj < py && yi >= py) {
                    let xi = xs_buf[i];
                    let xj = xs_buf[j];
                    nodes.push(xi + (py - yi) / (yj - yi) * (xj - xi));
                }
                j = i;
            }
            nodes.sort_unstable_by(|a, b| a.total_cmp(b));
            let row = &mut out[yy * tw..(yy + 1) * tw];
            for pair in nodes.chunks_exact(2) {
                let sx = (pair[0].ceil() as isize).max(0) as usize;
                let ex = (pair[1].floor() as isize).min(tw as isize - 1);
                if ex >= sx as isize {
                    let ex = ex as usize;
                    for xx in sx..=ex {
                        row[xx] = alpha_blend_over(row[xx], fill_col);
                    }
                }
            }
        }
    }

    if do_stroke {
        for i in 0..n_v {
            let j = if i + 1 < n_v { i + 1 } else { 0 };
            draw_line_bresenham(
                out,
                tw,
                th,
                xs_buf[i].round() as i32,
                ys_buf[i].round() as i32,
                xs_buf[j].round() as i32,
                ys_buf[j].round() as i32,
                stroke_col,
            );
        }
    }
}

#[inline]
pub(crate) fn alpha_blend_over(dst: u32, src: u32) -> u32 {
    let sa = (src >> 24) & 0xFF;
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    let da = (dst >> 24) & 0xFF;
    if da == 0 {
        return src;
    }
    let inv_sa = 255 - sa;
    let sr = (src >> 16) & 0xFF;
    let sg = (src >> 8) & 0xFF;
    let sb = src & 0xFF;
    let dr = (dst >> 16) & 0xFF;
    let dg = (dst >> 8) & 0xFF;
    let db = dst & 0xFF;
    let out_a = sa + ((da * inv_sa) / 255);
    let out_r = (sr * sa + dr * inv_sa) / 255;
    let out_g = (sg * sa + dg * inv_sa) / 255;
    let out_b = (sb * sa + db * inv_sa) / 255;
    (out_a.min(255) << 24) | (out_r.min(255) << 16) | (out_g.min(255) << 8) | out_b.min(255)
}

#[inline]
fn draw_line_bresenham(
    buf: &mut [u32],
    w: usize,
    h: usize,
    mut x0: i32,
    mut y0: i32,
    x1: i32,
    y1: i32,
    color: u32,
) {
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1 } else { -1 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1 } else { -1 };
    let mut err = dx + dy;
    let wi = w as i32;
    let hi = h as i32;
    loop {
        if x0 >= 0 && x0 < wi && y0 >= 0 && y0 < hi {
            buf[(y0 as usize) * w + (x0 as usize)] = color;
        }
        if x0 == x1 && y0 == y1 {
            break;
        }
        let e2 = 2 * err;
        if e2 >= dy {
            err += dy;
            x0 += sx;
        }
        if e2 <= dx {
            err += dx;
            y0 += sy;
        }
    }
}
