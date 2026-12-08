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
    crate::init_rayon_once();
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
    let Some(bounds_len) = n.checked_mul(4) else {
        return 0;
    };
    let ids = unsafe { std::slice::from_raw_parts(ids_ptr, n) };
    let kinds = unsafe { std::slice::from_raw_parts(kinds_ptr, n) };
    let zs = unsafe { std::slice::from_raw_parts(zs_ptr, n) };
    let ts = unsafe { std::slice::from_raw_parts(ts_ptr, n) };
    let bounds = unsafe { std::slice::from_raw_parts(bounds_ptr, bounds_len) };

    let items: Vec<IndexedBox> = (0..n)
        .into_par_iter()
        .filter_map(|i| {
            let b = i * 4;
            let x0 = bounds[b];
            let y0 = bounds[b + 1];
            let raw_x1 = bounds[b + 2];
            let raw_y1 = bounds[b + 3];
            if !x0.is_finite() || !y0.is_finite() || !raw_x1.is_finite() || !raw_y1.is_finite() {
                return None;
            }
            let x1 = raw_x1.max(x0);
            let y1 = raw_y1.max(y0);
            Some(IndexedBox {
                id: ids[i],
                z: zs[i],
                t: ts[i],
                kind: kinds[i],
                min_x: x0,
                min_y: y0,
                max_x: x1,
                max_y: y1,
            })
        })
        .collect();

    let count = items.len();
    let tree = RTree::bulk_load(items);
    let handle = Arc::new(SpatialIndexHandle { tree, count });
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
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return 0;
    }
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
        if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
            continue;
        }
        if total < out.len() {
            out[total] = item.id;
        }
        total += 1;
    }
    total
}

/// Fast early-exit check whether any object in the spatial index intersects
/// `[min_x, min_y, max_x, max_y]` on plane `(z, t)` (pass `z < 0` or `t < 0` to ignore plane),
/// optionally filtering by `type_mask` (bit `k` = `(1 << kind)`, 0 = all).
/// Returns `1` on the very first match, `0` if none match, or `-1` if the handle is missing.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_spatial_has_any(
    handle_id: i64,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    z: i32,
    t: i32,
    type_mask: i32,
) -> i32 {
    if handle_id <= 0 {
        return -1;
    }
    let handle = {
        let reg = spatial_reg().read();
        reg.get(&(handle_id as u64)).cloned()
    };
    let Some(handle) = handle else {
        return -1;
    };
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return 0;
    }
    let env = AABB::from_corners([min_x, min_y], [max_x.max(min_x), max_y.max(min_y)]);
    let kind_mask = type_mask as u32;
    for item in handle.tree.locate_in_envelope_intersecting(&env) {
        if z >= 0 && item.z != z {
            continue;
        }
        if t >= 0 && item.t != t {
            continue;
        }
        if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
            continue;
        }
        return 1;
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn qupath_spatial_count(handle_id: u64) -> usize {
    spatial_reg().read().get(&handle_id).map(|h| h.count).unwrap_or(0)
}

#[unsafe(no_mangle)]
pub extern "C" fn qupath_spatial_free(handle_id: u64) {
    let removed = spatial_reg().write().remove(&handle_id);
    drop(removed);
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
    crate::init_rayon_once();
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
        .filter_map(|i| {
            let b = i * 4;
            let x0 = bounds[b];
            let y0 = bounds[b + 1];
            let raw_x1 = bounds[b + 2];
            let raw_y1 = bounds[b + 3];
            if !x0.is_finite() || !y0.is_finite() || !raw_x1.is_finite() || !raw_y1.is_finite() {
                return None;
            }
            Some(IndexedBox {
                id: i as u32,
                z: 0,
                t: 0,
                kind: 1,
                min_x: x0,
                min_y: y0,
                max_x: raw_x1.max(x0),
                max_y: raw_y1.max(y0),
            })
        })
        .collect();
    let tree = RTree::bulk_load(poly_boxes);

    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let px = pts[i * 2];
        let py = pts[i * 2 + 1];
        if !px.is_finite() || !py.is_finite() {
            *slot = -1;
            return;
        }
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
    if out_argb_ptr.is_null()
        || tile_w == 0
        || tile_h == 0
        || !origin_x.is_finite()
        || !origin_y.is_finite()
        || !downsample.is_finite()
        || downsample <= 0.0
    {
        return -1;
    }
    let tw = tile_w as usize;
    let th = tile_h as usize;
    let Some(n_out) = tw.checked_mul(th) else {
        return -1;
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_argb_ptr, n_out) };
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
        if len < 4 || off.checked_add(len).map_or(true, |end| end > verts.len()) {
            continue;
        }
        rasterize_polygon_verts(
            out,
            tw,
            th,
            origin_x,
            origin_y,
            inv_ds,
            &verts[off..off + len],
            colors[p],
            do_fill,
            do_stroke,
            fill_alpha,
            &mut xs_buf,
            &mut ys_buf,
            &mut nodes,
        );
    }

    0
}

#[derive(Clone, Copy)]
struct ScanEdge {
    y_min: f32,
    y_max: f32,
    x_at_ymin: f32,
    dx_dy: f32,
}

#[inline(always)]
fn sort_nodes_fast(nodes: &mut [f32]) {
    let len = nodes.len();
    if len <= 1 {
        return;
    }
    if len == 2 {
        if nodes[0] > nodes[1] {
            nodes.swap(0, 1);
        }
        return;
    }
    if len <= 8 {
        for i in 1..len {
            let key = nodes[i];
            let mut j = i;
            while j > 0 && nodes[j - 1] > key {
                nodes[j] = nodes[j - 1];
                j -= 1;
            }
            nodes[j] = key;
        }
        return;
    }
    nodes.sort_unstable_by(|a, b| a.total_cmp(b));
}

#[inline]
fn fill_scanlines(
    out: &mut [u32],
    tw: usize,
    y0: usize,
    y1: usize,
    edges: &[ScanEdge],
    nodes: &mut Vec<f32>,
    fill_col: u32,
    fill_alpha: u8,
) {
    if edges.is_empty() {
        return;
    }
    let sa = fill_alpha as u32;
    let inv_sa = 255 - sa;
    let src_rb_scaled = (fill_col & 0x00FF00FF) * sa + 0x00800080;
    let src_ag_scaled = ((0x00FF0000 | ((fill_col >> 8) & 0x00FF)) * sa) + 0x00800080;

    for yy in y0..=y1 {
        let py = yy as f32 + 0.5;
        nodes.clear();
        for e in edges {
            if e.y_min < py && e.y_max >= py {
                nodes.push(e.x_at_ymin + (py - e.y_min) * e.dx_dy);
            }
        }
        if nodes.len() < 2 {
            continue;
        }
        sort_nodes_fast(nodes);
        let row = &mut out[yy * tw..(yy + 1) * tw];
        for pair in nodes.chunks_exact(2) {
            let sx = (pair[0].ceil() as isize).max(0) as usize;
            let ex = (pair[1].floor() as isize).min(tw as isize - 1);
            if ex >= sx as isize {
                let ex = ex as usize;
                if fill_alpha == 255 {
                    row[sx..=ex].fill(fill_col);
                } else {
                    for px in &mut row[sx..=ex] {
                        let dst = *px;
                        if dst == 0 {
                            *px = fill_col;
                        } else {
                            let rb = src_rb_scaled + (dst & 0x00FF00FF) * inv_sa;
                            let out_rb = ((rb + ((rb >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF;
                            let ag = src_ag_scaled + ((dst >> 8) & 0x00FF00FF) * inv_sa;
                            let out_ag = (ag + ((ag >> 8) & 0x00FF00FF)) & 0xFF00FF00;
                            *px = out_ag | out_rb;
                        }
                    }
                }
            }
        }
    }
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
        let vx = verts[i * 2];
        let vy = verts[i * 2 + 1];
        if !vx.is_finite() || !vy.is_finite() {
            return;
        }
        let x = (vx - origin_x) * inv_ds;
        let y = (vy - origin_y) * inv_ds;
        if !x.is_finite() || !y.is_finite() {
            return;
        }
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

    // Fast small-box stamp for tiny polygons (<= 3.5px in tile space), regardless of downsample
    if (max_x - min_x) <= 3.5 && (max_y - min_y) <= 3.5 {
        let x0 = (min_x.floor() as isize).max(0) as usize;
        let y0 = (min_y.floor() as isize).max(0) as usize;
        let x1 = (max_x.floor() as isize).min(tw as isize - 1);
        let y1 = (max_y.floor() as isize).min(th as isize - 1);
        if x1 >= x0 as isize && y1 >= y0 as isize {
            let x1 = x1 as usize;
            let y1 = y1 as usize;
            for yy in y0..=y1 {
                let row = &mut out[yy * tw..(yy + 1) * tw];
                let y_edge = yy == y0 || yy == y1;
                for xx in x0..=x1 {
                    if do_stroke && (y_edge || xx == x0 || xx == x1) {
                        row[xx] = stroke_col;
                    } else if do_fill {
                        let dst = row[xx];
                        row[xx] = if dst == 0 || fill_alpha == 255 {
                            fill_col
                        } else {
                            alpha_blend_over(dst, fill_col)
                        };
                    }
                }
            }
        }
        return;
    }

    if do_fill && n_v >= 3 {
        let y0_i = (min_y.floor() as isize).max(0);
        let y1_i = (max_y.ceil() as isize).min(th as isize - 1);
        if y1_i >= y0_i {
            let y0 = y0_i as usize;
            let y1 = y1_i as usize;
            let y_first = y0 as f32 + 0.5;
            let y_last = y1 as f32 + 0.5;

            if n_v <= 64 {
                let mut stack_edges = [ScanEdge {
                    y_min: 0.0,
                    y_max: 0.0,
                    x_at_ymin: 0.0,
                    dx_dy: 0.0,
                }; 64];
                let mut e_count = 0usize;
                let mut j = n_v - 1;
                for i in 0..n_v {
                    let yi = ys_buf[i];
                    let yj = ys_buf[j];
                    let (y_min, y_max, x0, x1) = if yi < yj {
                        (yi, yj, xs_buf[i], xs_buf[j])
                    } else {
                        (yj, yi, xs_buf[j], xs_buf[i])
                    };
                    if y_min < y_max && y_max >= y_first && y_min <= y_last {
                        stack_edges[e_count] = ScanEdge {
                            y_min,
                            y_max,
                            x_at_ymin: x0,
                            dx_dy: (x1 - x0) / (y_max - y_min),
                        };
                        e_count += 1;
                    }
                    j = i;
                }
                fill_scanlines(out, tw, y0, y1, &stack_edges[..e_count], nodes, fill_col, fill_alpha);
            } else {
                let mut heap_edges = Vec::with_capacity(n_v);
                let mut j = n_v - 1;
                for i in 0..n_v {
                    let yi = ys_buf[i];
                    let yj = ys_buf[j];
                    let (y_min, y_max, x0, x1) = if yi < yj {
                        (yi, yj, xs_buf[i], xs_buf[j])
                    } else {
                        (yj, yi, xs_buf[j], xs_buf[i])
                    };
                    if y_min < y_max && y_max >= y_first && y_min <= y_last {
                        heap_edges.push(ScanEdge {
                            y_min,
                            y_max,
                            x_at_ymin: x0,
                            dx_dy: (x1 - x0) / (y_max - y_min),
                        });
                    }
                    j = i;
                }
                fill_scanlines(out, tw, y0, y1, &heap_edges, nodes, fill_col, fill_alpha);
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
                xs_buf[i] as f64,
                ys_buf[i] as f64,
                xs_buf[j] as f64,
                ys_buf[j] as f64,
                stroke_col,
            );
        }
    }
}

#[inline(always)]
pub(crate) fn alpha_blend_over(dst: u32, src: u32) -> u32 {
    let sa = src >> 24;
    if sa == 255 {
        return src;
    }
    if sa == 0 {
        return dst;
    }
    if dst == 0 || (dst >> 24) == 0 {
        return src;
    }
    let inv_sa = 255 - sa;
    // Exact division by 255 via SWAR: ((v + 128) + ((v + 128) >> 8)) >> 8 == round(v / 255) for all v in 0..=65025
    let rb = (src & 0x00FF00FF) * sa + (dst & 0x00FF00FF) * inv_sa + 0x00800080;
    let out_rb = ((rb + ((rb >> 8) & 0x00FF00FF)) >> 8) & 0x00FF00FF;
    let ag = (0x00FF0000 | ((src >> 8) & 0x00FF)) * sa + ((dst >> 8) & 0x00FF00FF) * inv_sa + 0x00800080;
    let out_ag = (ag + ((ag >> 8) & 0x00FF00FF)) & 0xFF00FF00;
    out_ag | out_rb
}

/// Exact `f64` Liang-Barsky line clipping against `[clip_x0, clip_x1] x [clip_y0, clip_y1]`.
/// Returns `Some((cx0, cy0, cx1, cy1))` or `None` if completely outside or non-finite.
#[inline]
pub(crate) fn clip_line_liang_barsky(
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    clip_x0: f64,
    clip_y0: f64,
    clip_x1: f64,
    clip_y1: f64,
) -> Option<(f64, f64, f64, f64)> {
    if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
        return None;
    }
    let dx = x1 - x0;
    let dy = y1 - y0;
    if !dx.is_finite() || !dy.is_finite() {
        return None;
    }
    let mut t0 = 0.0f64;
    let mut t1 = 1.0f64;

    let p = [-dx, dx, -dy, dy];
    let q = [x0 - clip_x0, clip_x1 - x0, y0 - clip_y0, clip_y1 - y0];

    for i in 0..4 {
        if p[i] == 0.0 {
            if q[i] < 0.0 {
                return None;
            }
        } else {
            let r = q[i] / p[i];
            if p[i] < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    let cx0 = x0 + t0 * dx;
    let cy0 = y0 + t0 * dy;
    let cx1 = x0 + t1 * dx;
    let cy1 = y0 + t1 * dy;
    if !cx0.is_finite() || !cy0.is_finite() || !cx1.is_finite() || !cy1.is_finite() {
        return None;
    }
    Some((cx0, cy0, cx1, cy1))
}

#[inline]
fn draw_line_bresenham(
    buf: &mut [u32],
    w: usize,
    h: usize,
    fx0: f64,
    fy0: f64,
    fx1: f64,
    fy1: f64,
    color: u32,
) {
    let Some((cx0, cy0, cx1, cy1)) =
        clip_line_liang_barsky(fx0, fy0, fx1, fy1, 0.0, 0.0, w as f64, h as f64)
    else {
        return;
    };
    let mut x0 = cx0.round() as i64;
    let mut y0 = cy0.round() as i64;
    let x1 = cx1.round() as i64;
    let y1 = cy1.round() as i64;
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1i64 } else { -1i64 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1i64 } else { -1i64 };
    let mut err = dx + dy;
    let wi = w as i64;
    let hi = h as i64;
    let max_steps = (w + h).saturating_mul(2).saturating_add(8);
    for _ in 0..max_steps {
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spatial_has_any_matches_filters_and_missing_handle() {
        assert_eq!(qupath_spatial_has_any(0, 0.0, 0.0, 10.0, 10.0, 0, 0, 0), -1);
        assert_eq!(qupath_spatial_has_any(999_999_999, 0.0, 0.0, 10.0, 10.0, 0, 0, 0), -1);

        let ids: [u32; 2] = [10, 20];
        let kinds: [u8; 2] = [3, 1]; // cell=3, annotation=1
        let zs: [i32; 2] = [0, 2];
        let ts: [i32; 2] = [0, 1];
        let bounds: [f32; 8] = [
            10.0, 10.0, 20.0, 20.0,
            100.0, 100.0, 120.0, 120.0,
        ];
        let h = unsafe {
            qupath_spatial_build(
                2,
                ids.as_ptr(),
                kinds.as_ptr(),
                zs.as_ptr(),
                ts.as_ptr(),
                bounds.as_ptr(),
            )
        };
        assert!(h > 0);
        let hi = h as i64;

        // Hit cell on (0, 0)
        assert_eq!(qupath_spatial_has_any(hi, 15.0, 15.0, 25.0, 25.0, 0, 0, 1 << 3), 1);
        // Miss wrong kind
        assert_eq!(qupath_spatial_has_any(hi, 15.0, 15.0, 25.0, 25.0, 0, 0, 1 << 1), 0);
        // Miss wrong z/t
        assert_eq!(qupath_spatial_has_any(hi, 15.0, 15.0, 25.0, 25.0, 1, 0, 0), 0);
        assert_eq!(qupath_spatial_has_any(hi, 15.0, 15.0, 25.0, 25.0, 0, 1, 0), 0);
        // Wildcard z/t (-1)
        assert_eq!(qupath_spatial_has_any(hi, 105.0, 105.0, 110.0, 110.0, -1, -1, 1 << 1), 1);
        // Empty region
        assert_eq!(qupath_spatial_has_any(hi, 50.0, 50.0, 60.0, 60.0, -1, -1, 0), 0);

        qupath_spatial_free(h);
        assert_eq!(qupath_spatial_has_any(hi, 15.0, 15.0, 25.0, 25.0, 0, 0, 0), -1);
    }

    #[test]
    fn alpha_blend_over_swar_is_exact() {
        assert_eq!(alpha_blend_over(0, 0x60112233), 0x60112233);
        assert_eq!(alpha_blend_over(0xFF445566, 0x00112233), 0xFF445566);
        assert_eq!(alpha_blend_over(0xFF445566, 0xFF112233), 0xFF112233);

        for sa in [1u32, 64, 96, 127, 128, 200, 254] {
            let inv = 255 - sa;
            for (da, dr, dg, db) in [(96u32, 10u32, 128u32, 255u32), (255, 255, 0, 173)] {
                let dst = (da << 24) | (dr << 16) | (dg << 8) | db;
                let (sr, sg, sb) = (210u32, 45u32, 99u32);
                let src = (sa << 24) | (sr << 16) | (sg << 8) | sb;
                let got = alpha_blend_over(dst, src);
                let exp_a = sa + ((da * inv + 128) * 257 >> 16);
                let exp_r = (sr * sa + dr * inv + 128) * 257 >> 16;
                let exp_g = (sg * sa + dg * inv + 128) * 257 >> 16;
                let exp_b = (sb * sa + db * inv + 128) * 257 >> 16;
                let exp = (exp_a << 24) | (exp_r << 16) | (exp_g << 8) | exp_b;
                assert_eq!(got, exp, "mismatch for sa={sa}, da={da}");
            }
        }
    }

    #[test]
    fn rasterize_polygon_scanline_and_small_box() {
        let mut buf = vec![0u32; 32 * 32];
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        let mut nodes = Vec::new();

        // Larger square [4..20, 4..20] -> scanline fill + stroke
        let sq = [4.0f32, 4.0, 20.0, 4.0, 20.0, 20.0, 4.0, 20.0];
        rasterize_polygon_verts(
            &mut buf, 32, 32, 0.0, 0.0, 1.0,
            &sq, 0xFF00FF00, true, true, 96,
            &mut xs, &mut ys, &mut nodes,
        );
        assert_eq!(buf[12 * 32 + 12], 0x6000FF00);
        assert_eq!(buf[4 * 32 + 12], 0xFF00FF00);
        assert_eq!(buf[0], 0);

        // Small box [26..29, 26..29] (3px <= 3.5px) -> fast small-box stamp
        let tiny = [26.0f32, 26.0, 29.0, 26.0, 29.0, 29.0, 26.0, 29.0];
        rasterize_polygon_verts(
            &mut buf, 32, 32, 0.0, 0.0, 1.0,
            &tiny, 0xFFFF0000, true, true, 96,
            &mut xs, &mut ys, &mut nodes,
        );
        assert_eq!(buf[26 * 32 + 26], 0xFFFF0000);
        assert_eq!(buf[27 * 32 + 27], 0x60FF0000);
    }

    #[test]
    fn liang_barsky_i64_bresenham_handles_huge_overflow_edges() {
        let mut buf = vec![0u32; 64 * 64];
        let huge = 1e12f32;
        let i32_over = (i32::MAX as f32) * 4.0;
        // Giant polygon whose diagonal edge passes right through (0,0)-(63,63)
        let verts: [f32; 8] = [
            -huge, -huge,
            huge, huge,
            i32_over, -i32_over,
            -i32_over, i32_over,
        ];
        let offsets = [0u32];
        let lens = [8u32];
        let colors = [0xFF00FF00u32];

        let t0 = std::time::Instant::now();
        let rc = unsafe {
            qupath_rasterize_polygons(
                64, 64, 0.0, 0.0, 1.0,
                1, offsets.as_ptr(), lens.as_ptr(), colors.as_ptr(),
                verts.as_ptr(), verts.len(),
                3, // fill + stroke
                96,
                buf.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert!(t0.elapsed().as_millis() < 200, "clipped Bresenham must finish instantaneously");
        assert_eq!(buf[32 * 64 + 32], 0xFF00FF00, "clipped diagonal must still draw inside tile");
    }

    #[test]
    fn spatial_ffi_guards_nan_inf_and_invalid_kind() {
        let ids: [u32; 3] = [1, 2, 3];
        let kinds: [u8; 3] = [3, 200, 1]; // kind 200 >= 32!
        let zs: [i32; 3] = [0, 0, 0];
        let ts: [i32; 3] = [0, 0, 0];
        let bounds: [f32; 12] = [
            10.0, 10.0, 20.0, 20.0,
            10.0, 10.0, 20.0, 20.0,
            f32::NAN, 0.0, f32::INFINITY, 10.0, // non-finite skipped cleanly
        ];
        let h = unsafe {
            qupath_spatial_build(
                3,
                ids.as_ptr(),
                kinds.as_ptr(),
                zs.as_ptr(),
                ts.as_ptr(),
                bounds.as_ptr(),
            )
        };
        assert!(h > 0);
        assert_eq!(qupath_spatial_count(h), 2);

        // Non-finite query bounds return 0 cleanly
        let mut out = [0u32; 8];
        let n_nan = unsafe {
            qupath_spatial_query(h, f32::NAN, 0.0, 100.0, 100.0, 0, 0, 0, out.as_mut_ptr(), out.len())
        };
        assert_eq!(n_nan, 0);
        let n_inf = unsafe {
            qupath_spatial_query(h, 0.0, 0.0, f32::INFINITY, 100.0, 0, 0, 0, out.as_mut_ptr(), out.len())
        };
        assert_eq!(n_inf, 0);
        assert_eq!(qupath_spatial_has_any(h as i64, 0.0, f32::NEG_INFINITY, 100.0, 100.0, 0, 0, 0), 0);

        // kind >= 32 item does not panic on bit-shift with non-zero kind_mask
        let n_mask = unsafe {
            qupath_spatial_query(h, 0.0, 0.0, 30.0, 30.0, 0, 0, 1 << 3, out.as_mut_ptr(), out.len())
        };
        assert_eq!(n_mask, 1);
        assert_eq!(out[0], 1);

        // Non-finite origin / downsample / vertices in rasterizer
        let mut buf = vec![0u32; 16 * 16];
        let bad_verts = [f32::NAN, 0.0, 10.0, 0.0, 10.0, 10.0];
        let off = [0u32];
        let len = [6u32];
        let col = [0xFFFFFFFFu32];
        assert_eq!(
            unsafe {
                qupath_rasterize_polygons(
                    16, 16, f32::NAN, 0.0, 1.0,
                    1, off.as_ptr(), len.as_ptr(), col.as_ptr(),
                    bad_verts.as_ptr(), bad_verts.len(), 3, 128, buf.as_mut_ptr(),
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                qupath_rasterize_polygons(
                    16, 16, 0.0, 0.0, f32::INFINITY,
                    1, off.as_ptr(), len.as_ptr(), col.as_ptr(),
                    bad_verts.as_ptr(), bad_verts.len(), 3, 128, buf.as_mut_ptr(),
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                qupath_rasterize_polygons(
                    16, 16, 0.0, 0.0, 1.0,
                    1, off.as_ptr(), len.as_ptr(), col.as_ptr(),
                    bad_verts.as_ptr(), bad_verts.len(), 3, 128, buf.as_mut_ptr(),
                )
            },
            0
        );
        assert!(buf.iter().all(|&p| p == 0));

        qupath_spatial_free(h);
    }
}
