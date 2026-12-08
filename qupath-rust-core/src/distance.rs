// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Parallel R*-tree spatial distance & multi-ring polygon-filter kernels.

use rayon::prelude::*;
use rstar::{PointDistance, RTree, RTreeObject, AABB};

/// 2D line segment stored in an `rstar::RTree` for O(log M) exact Euclidean distance queries.
#[derive(Clone, Copy, Debug)]
struct Seg2D {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
}

impl RTreeObject for Seg2D {
    type Envelope = AABB<[f64; 2]>;

    #[inline]
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners(
            [self.x0.min(self.x1), self.y0.min(self.y1)],
            [self.x0.max(self.x1), self.y0.max(self.y1)],
        )
    }
}

impl PointDistance for Seg2D {
    #[inline]
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        point_segment_dist_sq(point[0], point[1], self.x0, self.y0, self.x1, self.y1)
    }
}

/// 2D point tagged with its original index for nearest-neighbor queries with optional self-exclusion.
#[derive(Clone, Copy, Debug)]
struct IndexedPoint2D {
    x: f64,
    y: f64,
    idx: u32,
}

impl RTreeObject for IndexedPoint2D {
    type Envelope = AABB<[f64; 2]>;

    #[inline]
    fn envelope(&self) -> Self::Envelope {
        AABB::from_point([self.x, self.y])
    }
}

impl PointDistance for IndexedPoint2D {
    #[inline]
    fn distance_2(&self, point: &[f64; 2]) -> f64 {
        let dx = self.x - point[0];
        let dy = self.y - point[1];
        dx * dx + dy * dy
    }
}

/// Parent polygon AABB entry in an `rstar::RTree` for batched multi-polygon parent resolution.
#[derive(Clone, Copy, Debug)]
struct ParentBox {
    parent_idx: u32,
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
}

impl RTreeObject for ParentBox {
    type Envelope = AABB<[f64; 2]>;

    #[inline]
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.min_x, self.min_y], [self.max_x, self.max_y])
    }
}

/// Segment stored in Y-slab buckets for O(1)-amortized ray-casting & exact boundary tests.
#[derive(Clone, Copy, Debug)]
struct RaySeg {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    poly_id: u32,
}

/// Exact squared Euclidean distance from `(px, py)` to segment `(x0, y0)-(x1, y1)`.
#[inline]
fn point_segment_dist_sq(px: f64, py: f64, x0: f64, y0: f64, x1: f64, y1: f64) -> f64 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len_sq = dx * dx + dy * dy;
    if len_sq == 0.0 {
        let ex = px - x0;
        let ey = py - y0;
        return ex * ex + ey * ey;
    }
    let t = (((px - x0) * dx + (py - y0) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = x0 + t * dx;
    let proj_y = y0 + t * dy;
    let ex = px - proj_x;
    let ey = py - proj_y;
    ex * ex + ey * ey
}

/// Exact sign of the 2D determinant `(x1 - x0) * (py - y0) - (y1 - y0) * (px - x0)`.
/// Uses fast f64 when clearly away from zero and falls back to exact FMA double-double
/// (`two_prod`) near collinearity so boundary & ray-crossing decisions match JTS `Orientation::index`.
#[inline]
fn orient2d_sign(x0: f64, y0: f64, x1: f64, y1: f64, px: f64, py: f64) -> i8 {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let qx = px - x0;
    let qy = py - y0;
    let p1 = dx * qy;
    let p2 = dy * qx;
    let det = p1 - p2;
    let mag = p1.abs() + p2.abs();
    // 1e-12 is >> 8 * f64::EPSILON; only nearly collinear cases pay the double-double cost.
    if det.abs() > 1e-12 * mag {
        return if det > 0.0 { 1 } else { -1 };
    }
    // Exact error-free products via FMA: p1_hi + p1_lo == dx * qy exactly.
    let p1_lo = dx.mul_add(qy, -p1);
    let p2_lo = dy.mul_add(qx, -p2);
    // Exact comparison of (p1 + p1_lo) vs (p2 + p2_lo).
    let hi_diff = p1 - p2;
    let lo_diff = p1_lo - p2_lo;
    let sum = hi_diff + lo_diff;
    if sum > 0.0 {
        1
    } else if sum < 0.0 {
        -1
    } else {
        // Check residual if hi_diff absorbed lo_diff.
        let rem = (hi_diff - sum) + lo_diff;
        if rem > 0.0 {
            1
        } else if rem < 0.0 {
            -1
        } else {
            0
        }
    }
}

/// Test a single segment against a horizontal ray from `(px, py)` to `(+inf, py)`.
/// Returns:
/// - `2`: `(px, py)` lies directly on the segment (boundary)
/// - `1`: ray strictly crosses the segment
/// - `0`: no crossing and not on segment
#[inline]
fn test_ray_segment(seg: &RaySeg, px: f64, py: f64) -> u8 {
    let min_x = seg.x0.min(seg.x1);
    let max_x = seg.x0.max(seg.x1);
    let min_y = seg.y0.min(seg.y1);
    let max_y = seg.y0.max(seg.y1);

    // Quick Y reject: if py is outside [min_y, max_y], cannot touch or cross.
    if py < min_y || py > max_y {
        return 0;
    }

    // Quick X reject: if segment is strictly left of px, cannot touch or cross ray to +inf.
    if max_x < px {
        return 0;
    }

    // Boundary check when point lies in segment's AABB.
    if px >= min_x {
        let sgn = orient2d_sign(seg.x0, seg.y0, seg.x1, seg.y1, px, py);
        if sgn == 0 {
            return 2;
        }
        // Half-open Y crossing test: exactly one endpoint strictly above py.
        if (seg.y0 > py) != (seg.y1 > py) {
            // Upward edge (y1 > y0): crossing iff orient2d > 0.
            // Downward edge (y0 > y1): crossing iff orient2d < 0.
            let crosses = if seg.y1 > seg.y0 { sgn > 0 } else { sgn < 0 };
            return if crosses { 1 } else { 0 };
        }
        return 0;
    }

    // Here px < min_x (segment is strictly to the right of px):
    // ray to +inf crosses iff segment straddles py in half-open Y interval.
    if (seg.y0 > py) != (seg.y1 > py) {
        1
    } else {
        0
    }
}

/// Uniform Y-slab CSR index over polygon rings (exterior + holes, grouped by `poly_id`).
/// Supports O(1)-amortized exact point-in-multipolygon tests including boundary detection,
/// arbitrary holes, and overlapping polygons without per-query heap allocation.
struct PolygonSlabIndex {
    min_x: f64,
    min_y: f64,
    max_x: f64,
    max_y: f64,
    n_buckets: usize,
    inv_bh: f64,
    bucket_offsets: Vec<usize>,
    bucket_segs: Vec<RaySeg>,
    tall_segs: Vec<RaySeg>,
}

impl PolygonSlabIndex {
    fn build(segs: &[RaySeg]) -> Option<Self> {
        if segs.is_empty() {
            return None;
        }
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = f64::NEG_INFINITY;
        for s in segs {
            min_x = min_x.min(s.x0).min(s.x1);
            max_x = max_x.max(s.x0).max(s.x1);
            min_y = min_y.min(s.y0).min(s.y1);
            max_y = max_y.max(s.y0).max(s.y1);
        }
        if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            return None;
        }

        let dy = max_y - min_y;
        let n_buckets = if dy <= 0.0 || segs.len() <= 32 {
            1
        } else {
            (segs.len() / 16).clamp(1, 2048)
        };
        let inv_bh = if n_buckets > 1 {
            (n_buckets as f64) / dy
        } else {
            0.0
        };
        let max_span: usize = 32;

        // First pass: count bucket entries and collect tall segments.
        let mut counts = vec![0usize; n_buckets];
        let mut tall_count = 0usize;
        for s in segs {
            let (b0, b1) = Self::seg_bucket_range(s, min_y, inv_bh, n_buckets);
            if n_buckets > 1 && (b1 - b0) > max_span {
                tall_count += 1;
            } else {
                for b in b0..=b1 {
                    counts[b] += 1;
                }
            }
        }

        let mut bucket_offsets = vec![0usize; n_buckets + 1];
        for b in 0..n_buckets {
            bucket_offsets[b + 1] = bucket_offsets[b] + counts[b];
        }
        let total_bucket_entries = bucket_offsets[n_buckets];
        let mut bucket_segs = vec![
            RaySeg {
                x0: 0.0,
                y0: 0.0,
                x1: 0.0,
                y1: 0.0,
                poly_id: 0,
            };
            total_bucket_entries
        ];
        let mut cursors = bucket_offsets[..n_buckets].to_vec();
        let mut tall_segs = Vec::with_capacity(tall_count);

        for s in segs {
            let (b0, b1) = Self::seg_bucket_range(s, min_y, inv_bh, n_buckets);
            if n_buckets > 1 && (b1 - b0) > max_span {
                tall_segs.push(*s);
            } else {
                for b in b0..=b1 {
                    let pos = cursors[b];
                    bucket_segs[pos] = *s;
                    cursors[b] = pos + 1;
                }
            }
        }

        // Ensure each bucket slice and tall_segs are sorted by poly_id for allocation-free merge scan.
        for b in 0..n_buckets {
            let slice = &mut bucket_segs[bucket_offsets[b]..bucket_offsets[b + 1]];
            if !slice.windows(2).all(|w| w[0].poly_id <= w[1].poly_id) {
                slice.sort_unstable_by_key(|s| s.poly_id);
            }
        }
        if !tall_segs.windows(2).all(|w| w[0].poly_id <= w[1].poly_id) {
            tall_segs.sort_unstable_by_key(|s| s.poly_id);
        }

        Some(Self {
            min_x,
            min_y,
            max_x,
            max_y,
            n_buckets,
            inv_bh,
            bucket_offsets,
            bucket_segs,
            tall_segs,
        })
    }

    #[inline]
    fn seg_bucket_range(s: &RaySeg, min_y: f64, inv_bh: f64, n_buckets: usize) -> (usize, usize) {
        if n_buckets <= 1 {
            return (0, 0);
        }
        let sy0 = s.y0.min(s.y1);
        let sy1 = s.y0.max(s.y1);
        let last = (n_buckets - 1) as f64;
        let b0 = ((sy0 - min_y) * inv_bh).floor().clamp(0.0, last) as usize;
        let b1 = ((sy1 - min_y) * inv_bh).floor().clamp(0.0, last) as usize;
        (b0, b1)
    }

    /// Returns `true` if `(px, py)` is inside or on the boundary of any polygon in this index.
    #[inline]
    fn contains_point(&self, px: f64, py: f64) -> bool {
        if px < self.min_x || px > self.max_x || py < self.min_y || py > self.max_y {
            return false;
        }
        let b = if self.n_buckets <= 1 {
            0
        } else {
            ((py - self.min_y) * self.inv_bh)
                .floor()
                .clamp(0.0, (self.n_buckets - 1) as f64) as usize
        };
        let s1 = &self.bucket_segs[self.bucket_offsets[b]..self.bucket_offsets[b + 1]];
        let s2 = &self.tall_segs;

        let (mut i, mut j) = (0usize, 0usize);
        while i < s1.len() || j < s2.len() {
            let pid = match (s1.get(i), s2.get(j)) {
                (Some(a), Some(c)) => a.poly_id.min(c.poly_id),
                (Some(a), None) => a.poly_id,
                (None, Some(c)) => c.poly_id,
                (None, None) => break,
            };
            let mut inside = false;
            while i < s1.len() && s1[i].poly_id == pid {
                match test_ray_segment(&s1[i], px, py) {
                    2 => return true, // boundary
                    1 => inside = !inside,
                    _ => {}
                }
                i += 1;
            }
            while j < s2.len() && s2[j].poly_id == pid {
                match test_ray_segment(&s2[j], px, py) {
                    2 => return true, // boundary
                    1 => inside = !inside,
                    _ => {}
                }
                j += 1;
            }
            if inside {
                return true;
            }
        }
        false
    }
}

/// Extract scaled closed-ring segments from flat ring arrays.
fn extract_ring_segments(
    n_rings: usize,
    ring_offsets: &[u32],
    ring_lens: &[u32],
    ring_poly_ids: &[u32],
    ring_verts: &[f64],
    pixel_width: f64,
    pixel_height: f64,
) -> (Vec<Seg2D>, Vec<RaySeg>) {
    let mut total_segs = 0usize;
    for r in 0..n_rings {
        let nv = (ring_lens[r] as usize) / 2;
        if nv >= 2 {
            total_segs += if nv >= 3 { nv } else { 1 };
        }
    }
    let mut segs = Vec::with_capacity(total_segs);
    let mut ray_segs = Vec::with_capacity(total_segs);

    for r in 0..n_rings {
        let off = ring_offsets[r] as usize;
        let len = ring_lens[r] as usize;
        let nv = len / 2;
        if nv < 2 || off + len > ring_verts.len() {
            continue;
        }
        let poly_id = ring_poly_ids[r];
        let closed = nv >= 3;
        let n_edges = if closed { nv } else { 1 };
        for i in 0..n_edges {
            let j = if i + 1 < nv { i + 1 } else { 0 };
            let x0 = ring_verts[off + i * 2] * pixel_width;
            let y0 = ring_verts[off + i * 2 + 1] * pixel_height;
            let x1 = ring_verts[off + j * 2] * pixel_width;
            let y1 = ring_verts[off + j * 2 + 1] * pixel_height;
            if !x0.is_finite() || !y0.is_finite() || !x1.is_finite() || !y1.is_finite() {
                continue;
            }
            segs.push(Seg2D { x0, y0, x1, y1 });
            if closed {
                ray_segs.push(RaySeg {
                    x0,
                    y0,
                    x1,
                    y1,
                    poly_id,
                });
            }
        }
    }
    (segs, ray_segs)
}

/// Compute exact 2D Euclidean (unsigned or signed) distances from `n_queries` points `(qx, qy)`
/// to `n_rings` target polygon rings (exterior + interior holes), scaled by `(pixel_width, pixel_height)`.
///
/// Matches JTS `IndexedPointInAreaLocator` + `DistanceToPoint` exact semantics:
/// - `signed == 0`: `0.0` for points inside or on boundary, positive distance outside.
/// - `signed != 0`: `-dist` for points strictly inside, `0.0` on boundary, `+dist` outside.
/// - `NaN` when `n_rings == 0` (or no valid segments) or query coordinates are non-finite.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_distance_to_segments_2d(
    n_queries: usize,
    query_xy_ptr: *const f64,
    n_rings: usize,
    ring_offsets_ptr: *const u32,
    ring_lens_ptr: *const u32,
    ring_poly_ids_ptr: *const u32,
    _ring_is_hole_ptr: *const u8,
    ring_verts_ptr: *const f64,
    ring_verts_len: usize,
    pixel_width: f64,
    pixel_height: f64,
    signed: i32,
    out_dist_ptr: *mut f64,
) -> i32 {
    if n_queries == 0 {
        return 0;
    }
    if query_xy_ptr.is_null() || out_dist_ptr.is_null() {
        return -1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_dist_ptr, n_queries) };
    if n_rings == 0 {
        out.fill(f64::NAN);
        return 0;
    }
    if ring_offsets_ptr.is_null()
        || ring_lens_ptr.is_null()
        || ring_poly_ids_ptr.is_null()
        || ring_verts_ptr.is_null()
    {
        return -2;
    }

    let queries = unsafe { std::slice::from_raw_parts(query_xy_ptr, n_queries * 2) };
    let ring_offsets = unsafe { std::slice::from_raw_parts(ring_offsets_ptr, n_rings) };
    let ring_lens = unsafe { std::slice::from_raw_parts(ring_lens_ptr, n_rings) };
    let ring_poly_ids = unsafe { std::slice::from_raw_parts(ring_poly_ids_ptr, n_rings) };
    let ring_verts = unsafe { std::slice::from_raw_parts(ring_verts_ptr, ring_verts_len) };

    let (segs, ray_segs) = extract_ring_segments(
        n_rings,
        ring_offsets,
        ring_lens,
        ring_poly_ids,
        ring_verts,
        pixel_width,
        pixel_height,
    );
    if segs.is_empty() {
        out.fill(f64::NAN);
        return 0;
    }

    let slab = PolygonSlabIndex::build(&ray_segs);
    let tree = RTree::bulk_load(segs);
    let is_signed = signed != 0;

    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let qx = queries[i * 2] * pixel_width;
        let qy = queries[i * 2 + 1] * pixel_height;
        if !qx.is_finite() || !qy.is_finite() {
            *slot = f64::NAN;
            return;
        }
        let inside = slab
            .as_ref()
            .map(|s| s.contains_point(qx, qy))
            .unwrap_or(false);
        if !is_signed && inside {
            *slot = 0.0;
            return;
        }
        let pt = [qx, qy];
        let dist = match tree.nearest_neighbor(&pt) {
            Some(seg) => seg.distance_2(&pt).sqrt(),
            None => f64::NAN,
        };
        if is_signed && inside && dist > 0.0 {
            *slot = -dist;
        } else if dist == 0.0 {
            *slot = 0.0;
        } else {
            *slot = dist;
        }
    });

    0
}

/// Compute exact 2D nearest-neighbor Euclidean distances from `n_queries` points to `n_targets` points,
/// scaled by `(pixel_width, pixel_height)`, in parallel with `rayon` + `rstar::RTree`.
///
/// - If `same_set != 0`, skips any target whose index equals the query index (finds nearest *other* point).
/// - If `n_targets == 0`, writes `NaN`.
/// - If `same_set != 0` and no other target exists, writes `+INFINITY`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_distance_nearest_points_2d(
    n_queries: usize,
    query_xy_ptr: *const f64,
    n_targets: usize,
    target_xy_ptr: *const f64,
    pixel_width: f64,
    pixel_height: f64,
    same_set: i32,
    out_dist_ptr: *mut f64,
) -> i32 {
    if n_queries == 0 {
        return 0;
    }
    if query_xy_ptr.is_null() || out_dist_ptr.is_null() {
        return -1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_dist_ptr, n_queries) };
    if n_targets == 0 {
        out.fill(f64::NAN);
        return 0;
    }
    if target_xy_ptr.is_null() {
        return -2;
    }

    let queries = unsafe { std::slice::from_raw_parts(query_xy_ptr, n_queries * 2) };
    let targets = unsafe { std::slice::from_raw_parts(target_xy_ptr, n_targets * 2) };

    let mut items = Vec::with_capacity(n_targets);
    for i in 0..n_targets {
        let tx = targets[i * 2] * pixel_width;
        let ty = targets[i * 2 + 1] * pixel_height;
        if tx.is_finite() && ty.is_finite() {
            items.push(IndexedPoint2D {
                x: tx,
                y: ty,
                idx: i as u32,
            });
        }
    }
    if items.is_empty() {
        out.fill(f64::NAN);
        return 0;
    }
    let exclude_self = same_set != 0;
    if exclude_self && items.len() <= 1 {
        out.fill(f64::INFINITY);
        return 0;
    }

    let tree = RTree::bulk_load(items);

    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let qx = queries[i * 2] * pixel_width;
        let qy = queries[i * 2 + 1] * pixel_height;
        if !qx.is_finite() || !qy.is_finite() {
            *slot = f64::NAN;
            return;
        }
        let pt = [qx, qy];
        if !exclude_self {
            *slot = match tree.nearest_neighbor(&pt) {
                Some(t) => t.distance_2(&pt).sqrt(),
                None => f64::INFINITY,
            };
        } else {
            let self_idx = i as u32;
            let mut found = f64::INFINITY;
            for (t, d2) in tree.nearest_neighbor_iter_with_distance_2(&pt) {
                if t.idx != self_idx {
                    found = d2.sqrt();
                    break;
                }
            }
            *slot = found;
        }
    });

    0
}

/// Test `n_queries` 2D points `(qx, qy)` in parallel against a multi-ring polygon / MultiPolygon
/// (exterior + interior hole rings packed flat, grouped by `ring_poly_ids`).
///
/// Writes `1` if the point is inside or on the boundary (matching JTS `Location != EXTERIOR`),
/// and `0` if strictly exterior or non-finite.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_filter_points_in_multipolygon(
    n_queries: usize,
    query_xy_ptr: *const f64,
    n_rings: usize,
    ring_offsets_ptr: *const u32,
    ring_lens_ptr: *const u32,
    ring_poly_ids_ptr: *const u32,
    _ring_is_hole_ptr: *const u8,
    ring_verts_ptr: *const f64,
    ring_verts_len: usize,
    out_inside_ptr: *mut u8,
) -> i32 {
    if n_queries == 0 {
        return 0;
    }
    if query_xy_ptr.is_null() || out_inside_ptr.is_null() {
        return -1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_inside_ptr, n_queries) };
    if n_rings == 0 {
        out.fill(0);
        return 0;
    }
    if ring_offsets_ptr.is_null()
        || ring_lens_ptr.is_null()
        || ring_poly_ids_ptr.is_null()
        || ring_verts_ptr.is_null()
    {
        return -2;
    }

    let queries = unsafe { std::slice::from_raw_parts(query_xy_ptr, n_queries * 2) };
    let ring_offsets = unsafe { std::slice::from_raw_parts(ring_offsets_ptr, n_rings) };
    let ring_lens = unsafe { std::slice::from_raw_parts(ring_lens_ptr, n_rings) };
    let ring_poly_ids = unsafe { std::slice::from_raw_parts(ring_poly_ids_ptr, n_rings) };
    let ring_verts = unsafe { std::slice::from_raw_parts(ring_verts_ptr, ring_verts_len) };

    let mut total_segs = 0usize;
    for r in 0..n_rings {
        let nv = (ring_lens[r] as usize) / 2;
        if nv >= 3 {
            total_segs += nv;
        }
    }
    let mut ray_segs = Vec::with_capacity(total_segs);
    for r in 0..n_rings {
        let off = ring_offsets[r] as usize;
        let len = ring_lens[r] as usize;
        let nv = len / 2;
        if nv < 3 || off + len > ring_verts.len() {
            continue;
        }
        let poly_id = ring_poly_ids[r];
        for i in 0..nv {
            let j = if i + 1 < nv { i + 1 } else { 0 };
            let x0 = ring_verts[off + i * 2];
            let y0 = ring_verts[off + i * 2 + 1];
            let x1 = ring_verts[off + j * 2];
            let y1 = ring_verts[off + j * 2 + 1];
            if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
                ray_segs.push(RaySeg {
                    x0,
                    y0,
                    x1,
                    y1,
                    poly_id,
                });
            }
        }
    }

    let Some(slab) = PolygonSlabIndex::build(&ray_segs) else {
        out.fill(0);
        return 0;
    };

    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let qx = queries[i * 2];
        let qy = queries[i * 2 + 1];
        *slot = if qx.is_finite() && qy.is_finite() && slab.contains_point(qx, qy) {
            1
        } else {
            0
        };
    });

    0
}

/// Parallel multi-ring parent assignment for `PathObjectHierarchy.insertPathObjects`:
/// Given `n_parents` candidate parent annotations (already sorted in QuPath `HIERARCHY_COMPARATOR` order:
/// smallest area first, deepest level first!), where each parent may be a Polygon with holes or MultiPolygon,
/// assigns each query centroid `(qx, qy)` to the lowest-index containing parent (or `-1` for root).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_assign_parents_multipolygon(
    n_queries: usize,
    query_xy_ptr: *const f64,
    n_parents: usize,
    n_rings: usize,
    ring_offsets_ptr: *const u32,
    ring_lens_ptr: *const u32,
    ring_parent_ids_ptr: *const u32,
    ring_subpoly_ids_ptr: *const u32,
    ring_verts_ptr: *const f64,
    ring_verts_len: usize,
    out_parent_idx_ptr: *mut i32,
) -> i32 {
    if n_queries == 0 {
        return 0;
    }
    if query_xy_ptr.is_null() || out_parent_idx_ptr.is_null() {
        return -1;
    }
    let out = unsafe { std::slice::from_raw_parts_mut(out_parent_idx_ptr, n_queries) };
    if n_parents == 0 || n_rings == 0 {
        out.fill(-1);
        return 0;
    }
    if ring_offsets_ptr.is_null()
        || ring_lens_ptr.is_null()
        || ring_parent_ids_ptr.is_null()
        || ring_subpoly_ids_ptr.is_null()
        || ring_verts_ptr.is_null()
    {
        return -2;
    }

    let queries = unsafe { std::slice::from_raw_parts(query_xy_ptr, n_queries * 2) };
    let ring_offsets = unsafe { std::slice::from_raw_parts(ring_offsets_ptr, n_rings) };
    let ring_lens = unsafe { std::slice::from_raw_parts(ring_lens_ptr, n_rings) };
    let ring_parent_ids = unsafe { std::slice::from_raw_parts(ring_parent_ids_ptr, n_rings) };
    let ring_subpoly_ids = unsafe { std::slice::from_raw_parts(ring_subpoly_ids_ptr, n_rings) };
    let ring_verts = unsafe { std::slice::from_raw_parts(ring_verts_ptr, ring_verts_len) };

    let mut per_parent_segs: Vec<Vec<RaySeg>> = vec![Vec::new(); n_parents];
    for r in 0..n_rings {
        let pid = ring_parent_ids[r] as usize;
        if pid >= n_parents {
            continue;
        }
        let off = ring_offsets[r] as usize;
        let len = ring_lens[r] as usize;
        let nv = len / 2;
        if nv < 3 || off + len > ring_verts.len() {
            continue;
        }
        let subpoly_id = ring_subpoly_ids[r];
        let segs = &mut per_parent_segs[pid];
        segs.reserve(nv);
        for i in 0..nv {
            let j = if i + 1 < nv { i + 1 } else { 0 };
            let x0 = ring_verts[off + i * 2];
            let y0 = ring_verts[off + i * 2 + 1];
            let x1 = ring_verts[off + j * 2];
            let y1 = ring_verts[off + j * 2 + 1];
            if x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite() {
                segs.push(RaySeg {
                    x0,
                    y0,
                    x1,
                    y1,
                    poly_id: subpoly_id,
                });
            }
        }
    }

    let mut slabs: Vec<Option<PolygonSlabIndex>> = Vec::with_capacity(n_parents);
    let mut parent_boxes: Vec<ParentBox> = Vec::with_capacity(n_parents);
    for (pid, segs) in per_parent_segs.into_iter().enumerate() {
        if let Some(slab) = PolygonSlabIndex::build(&segs) {
            parent_boxes.push(ParentBox {
                parent_idx: pid as u32,
                min_x: slab.min_x,
                min_y: slab.min_y,
                max_x: slab.max_x,
                max_y: slab.max_y,
            });
            slabs.push(Some(slab));
        } else {
            slabs.push(None);
        }
    }

    if parent_boxes.is_empty() {
        out.fill(-1);
        return 0;
    }

    let tree = RTree::bulk_load(parent_boxes);

    out.par_iter_mut().enumerate().for_each(|(i, slot)| {
        let qx = queries[i * 2];
        let qy = queries[i * 2 + 1];
        if !qx.is_finite() || !qy.is_finite() {
            *slot = -1;
            return;
        }
        let env = AABB::from_point([qx, qy]);
        let mut best: i32 = -1;
        for cand in tree.locate_in_envelope_intersecting(&env) {
            let pid = cand.parent_idx as i32;
            if best >= 0 && pid >= best {
                continue;
            }
            if let Some(ref slab) = slabs[cand.parent_idx as usize] {
                if slab.contains_point(qx, qy) {
                    best = pid;
                }
            }
        }
        *slot = best;
    });

    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_distance_to_polygon_with_hole_signed_and_unsigned() {
        // Outer square [0, 100] x [0, 100], inner hole [30, 70] x [30, 70]
        let verts: Vec<f64> = vec![
            // Exterior ring (4 verts)
            0.0, 0.0, 100.0, 0.0, 100.0, 100.0, 0.0, 100.0,
            // Hole ring (4 verts)
            30.0, 30.0, 70.0, 30.0, 70.0, 70.0, 30.0, 70.0,
        ];
        let offsets = [0u32, 8u32];
        let lens = [8u32, 8u32];
        let poly_ids = [0u32, 0u32];
        let is_hole = [0u8, 1u8];

        // Queries:
        // 0: (-10, 50) -> outside, dist = 10
        // 1: (10, 50)  -> inside ring, dist to outer left edge = 10 (signed = -10, unsigned = 0)
        // 2: (25, 50)  -> inside ring, dist to hole edge (x=30) = 5 (signed = -5, unsigned = 0)
        // 3: (50, 50)  -> inside hole (exterior!), dist to hole edge = 20 (signed = +20, unsigned = +20)
        // 4: (0, 50)   -> on exterior boundary -> 0.0
        // 5: (30, 50)  -> on hole boundary -> 0.0
        let queries = [
            -10.0, 50.0, 10.0, 50.0, 25.0, 50.0, 50.0, 50.0, 0.0, 50.0, 30.0, 50.0,
        ];
        let mut out_unsigned = [0.0f64; 6];
        let mut out_signed = [0.0f64; 6];

        let rc1 = unsafe {
            qupath_distance_to_segments_2d(
                6,
                queries.as_ptr(),
                2,
                offsets.as_ptr(),
                lens.as_ptr(),
                poly_ids.as_ptr(),
                is_hole.as_ptr(),
                verts.as_ptr(),
                verts.len(),
                1.0,
                1.0,
                0,
                out_unsigned.as_mut_ptr(),
            )
        };
        assert_eq!(rc1, 0);
        assert!((out_unsigned[0] - 10.0).abs() < 1e-12);
        assert!((out_unsigned[1] - 0.0).abs() < 1e-12);
        assert!((out_unsigned[2] - 0.0).abs() < 1e-12);
        assert!((out_unsigned[3] - 20.0).abs() < 1e-12);
        assert!((out_unsigned[4] - 0.0).abs() < 1e-12);
        assert!((out_unsigned[5] - 0.0).abs() < 1e-12);

        let rc2 = unsafe {
            qupath_distance_to_segments_2d(
                6,
                queries.as_ptr(),
                2,
                offsets.as_ptr(),
                lens.as_ptr(),
                poly_ids.as_ptr(),
                is_hole.as_ptr(),
                verts.as_ptr(),
                verts.len(),
                1.0,
                1.0,
                1,
                out_signed.as_mut_ptr(),
            )
        };
        assert_eq!(rc2, 0);
        assert!((out_signed[0] - 10.0).abs() < 1e-12);
        assert!((out_signed[1] - (-10.0)).abs() < 1e-12);
        assert!((out_signed[2] - (-5.0)).abs() < 1e-12);
        assert!((out_signed[3] - 20.0).abs() < 1e-12);
        assert_eq!(out_signed[4], 0.0);
        assert_eq!(out_signed[5], 0.0);
    }

    #[test]
    fn test_distance_nearest_points_with_and_without_self_exclusion() {
        let pts = [0.0, 0.0, 3.0, 0.0, 3.0, 4.0];
        let mut out_incl = [0.0f64; 3];
        let mut out_excl = [0.0f64; 3];

        let rc1 = unsafe {
            qupath_distance_nearest_points_2d(
                3,
                pts.as_ptr(),
                3,
                pts.as_ptr(),
                1.0,
                1.0,
                0,
                out_incl.as_mut_ptr(),
            )
        };
        assert_eq!(rc1, 0);
        assert_eq!(out_incl, [0.0, 0.0, 0.0]);

        let rc2 = unsafe {
            qupath_distance_nearest_points_2d(
                3,
                pts.as_ptr(),
                3,
                pts.as_ptr(),
                2.0,
                1.5,
                1,
                out_excl.as_mut_ptr(),
            )
        };
        assert_eq!(rc2, 0);
        // Scaled points: (0, 0), (6, 0), (6, 6)
        assert!((out_excl[0] - 6.0).abs() < 1e-12);
        assert!((out_excl[1] - 6.0).abs() < 1e-12);
        assert!((out_excl[2] - 6.0).abs() < 1e-12);
    }

    #[test]
    fn test_filter_and_assign_parents_multipolygon() {
        // Parent 0 (smaller): [20, 40] x [20, 40]
        // Parent 1 (larger with hole): [0, 100] x [0, 100] minus [60, 80] x [60, 80]
        let verts: Vec<f64> = vec![
            // Parent 0 exterior
            20.0, 20.0, 40.0, 20.0, 40.0, 40.0, 20.0, 40.0,
            // Parent 1 exterior
            0.0, 0.0, 100.0, 0.0, 100.0, 100.0, 0.0, 100.0,
            // Parent 1 hole
            60.0, 60.0, 80.0, 60.0, 80.0, 80.0, 60.0, 80.0,
        ];
        let offsets = [0u32, 8u32, 16u32];
        let lens = [8u32, 8u32, 8u32];
        let parent_ids = [0u32, 1u32, 1u32];
        let subpoly_ids = [0u32, 0u32, 0u32];

        let queries = [
            30.0, 30.0, // inside both -> parent 0 (smallest!)
            10.0, 10.0, // inside parent 1 only -> parent 1
            70.0, 70.0, // inside parent 1's hole -> -1 (root)
            150.0, 50.0, // outside all -> -1 (root)
            100.0, 50.0, // on parent 1 boundary -> parent 1
        ];
        let mut out_parents = [0i32; 5];
        let rc = unsafe {
            qupath_assign_parents_multipolygon(
                5,
                queries.as_ptr(),
                2,
                3,
                offsets.as_ptr(),
                lens.as_ptr(),
                parent_ids.as_ptr(),
                subpoly_ids.as_ptr(),
                verts.as_ptr(),
                verts.len(),
                out_parents.as_mut_ptr(),
            )
        };
        assert_eq!(rc, 0);
        assert_eq!(out_parents, [0, 1, -1, -1, 1]);
    }
}
