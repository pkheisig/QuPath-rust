// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Geometry utilities for QuPath-Rust desktop:
//! - OGC WKB Polygon / MultiPolygon parser & encoder (exterior + interior hole rings)
//! - Ramer-Douglas-Peucker (RDP) polygon decimation for fast viewport serialization (`ds >= 2.0`)
//! - Shoelace area, bounding box, centroid, and point-in-polygon with holes
//! - Fast tissue threshold contour tracer from `OVERVIEW_RAM` (Marching Squares)

use qupath_rust_core::cache::OverviewData;
use qupath_rust_core::tiff::{
    f16_bits_to_f32, PIXEL_FLOAT16, PIXEL_FLOAT32, PIXEL_FLOAT64, PIXEL_INT16, PIXEL_INT32,
    PIXEL_INT8, PIXEL_UINT16, PIXEL_UINT32, PIXEL_UINT8,
};
use std::collections::HashMap;

pub type Ring = Vec<[f32; 2]>;

// ============================================================================
// Basic polygon metrics & point-in-polygon
// ============================================================================

/// Signed shoelace area of a single ring (positive/negative depending on winding).
pub fn ring_signed_area(ring: &[[f32; 2]]) -> f64 {
    if ring.len() < 3 {
        return 0.0;
    }
    let mut sum = 0.0f64;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let p0 = ring[j];
        let p1 = ring[i];
        sum += (p0[0] as f64) * (p1[1] as f64) - (p1[0] as f64) * (p0[1] as f64);
        j = i;
    }
    0.5 * sum
}

pub fn ring_area(ring: &[[f32; 2]]) -> f64 {
    ring_signed_area(ring).abs()
}

pub fn ring_perimeter(ring: &[[f32; 2]]) -> f64 {
    if ring.len() < 2 {
        return 0.0;
    }
    let mut p = 0.0f64;
    let mut j = ring.len() - 1;
    for i in 0..ring.len() {
        let dx = (ring[i][0] - ring[j][0]) as f64;
        let dy = (ring[i][1] - ring[j][1]) as f64;
        p += (dx * dx + dy * dy).sqrt();
        j = i;
    }
    p
}

/// Compute net area (ring 0 exterior minus subsequent hole rings for single polygon,
/// or sum of ring areas if all are disjoint exteriors using `hole_flags`).
pub fn rings_area_and_bbox(rings: &[Ring], hole_flags: Option<&[bool]>) -> (f64, [f32; 4], [f32; 2]) {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut area = 0.0f64;
    let mut cx_sum = 0.0f64;
    let mut cy_sum = 0.0f64;
    let mut weight_sum = 0.0f64;

    for (ri, ring) in rings.iter().enumerate() {
        for &[x, y] in ring {
            if x < min_x { min_x = x; }
            if y < min_y { min_y = y; }
            if x > max_x { max_x = x; }
            if y > max_y { max_y = y; }
        }
        let a = ring_area(ring);
        let is_hole = hole_flags
            .and_then(|hf| hf.get(ri).copied())
            .unwrap_or(false);
        if is_hole {
            area -= a;
        } else {
            area += a;
            if a > 0.0 && !ring.is_empty() {
                let mut sx = 0.0f64;
                let mut sy = 0.0f64;
                for &[x, y] in ring {
                    sx += x as f64;
                    sy += y as f64;
                }
                let n = ring.len() as f64;
                cx_sum += (sx / n) * a;
                cy_sum += (sy / n) * a;
                weight_sum += a;
            }
        }
    }

    if !min_x.is_finite() {
        return (0.0, [0.0; 4], [0.0; 2]);
    }
    let centroid = if weight_sum > 0.0 {
        [(cx_sum / weight_sum) as f32, (cy_sum / weight_sum) as f32]
    } else {
        [0.5 * (min_x + max_x), 0.5 * (min_y + max_y)]
    };
    (area.max(0.0), [min_x, min_y, max_x, max_y], centroid)
}

pub fn point_in_ring(px: f32, py: f32, ring: &[[f32; 2]]) -> bool {
    let n = ring.len();
    if n < 3 {
        return false;
    }
    let mut inside = false;
    let mut j = n - 1;
    for i in 0..n {
        let xi = ring[i][0];
        let yi = ring[i][1];
        let xj = ring[j][0];
        let yj = ring[j][1];
        if ((yi > py) != (yj > py)) && (px < (xj - xi) * (py - yi) / (yj - yi) + xi) {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Point-in-polygon check supporting both multi-exterior rings and interior hole rings.
/// Uses even-odd parity across all rings (exact for exterior + interior holes as well as disjoint exteriors).
pub fn point_in_rings(px: f32, py: f32, rings: &[Ring]) -> bool {
    let mut count = 0usize;
    for ring in rings {
        if point_in_ring(px, py, ring) {
            count += 1;
        }
    }
    (count & 1) == 1
}

/// Convert flat `[x0, y0, x1, y1, ...]` vertices into `Ring`.
pub fn flat_verts_to_ring(verts: &[f32]) -> Ring {
    verts
        .chunks_exact(2)
        .map(|c| [c[0], c[1]])
        .collect()
}

// ============================================================================
// Ramer-Douglas-Peucker (RDP) decimation for fast high-vertex annotation rendering
// ============================================================================

fn sq_dist_point_to_segment(p: [f32; 2], a: [f32; 2], b: [f32; 2]) -> f32 {
    let dx = b[0] - a[0];
    let dy = b[1] - a[1];
    let len_sq = dx * dx + dy * dy;
    if len_sq <= 1e-12 {
        let ex = p[0] - a[0];
        let ey = p[1] - a[1];
        return ex * ex + ey * ey;
    }
    let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0);
    let proj_x = a[0] + t * dx;
    let proj_y = a[1] + t * dy;
    let ex = p[0] - proj_x;
    let ey = p[1] - proj_y;
    ex * ex + ey * ey
}

/// Iterative Ramer-Douglas-Peucker simplification (zero stack overflow on 262k-vertex tissue polygons!).
pub fn simplify_ring_rdp(ring: &[[f32; 2]], epsilon: f32) -> Ring {
    let n = ring.len();
    if n <= 4 || epsilon <= 0.0 || !epsilon.is_finite() {
        return ring.to_vec();
    }
    let eps_sq = epsilon * epsilon;
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;

    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(64);
    stack.push((0, n - 1));

    while let Some((start, end)) = stack.pop() {
        if end <= start + 1 {
            continue;
        }
        let a = ring[start];
        let b = ring[end];
        let mut max_d = -1.0f32;
        let mut max_i = start;
        for (i, &p) in ring.iter().enumerate().take(end).skip(start + 1) {
            let d = sq_dist_point_to_segment(p, a, b);
            if d > max_d {
                max_d = d;
                max_i = i;
            }
        }
        if max_d > eps_sq && max_i > start && max_i < end {
            keep[max_i] = true;
            stack.push((start, max_i));
            stack.push((max_i, end));
        }
    }

    let mut out: Ring = ring
        .iter()
        .enumerate()
        .filter_map(|(i, &p)| keep[i].then_some(p))
        .collect();
    if out.len() < 3 {
        // Ensure a valid polygon ring survives aggressive decimation
        let mid = n / 2;
        out = vec![ring[0], ring[mid], ring[n - 1]];
    }
    out
}

// ============================================================================
// OGC WKB Polygon / MultiPolygon parser (all rings + hole flags) & encoder
// ============================================================================

/// Parse all rings (exterior and interior holes) from an OGC WKB Polygon or MultiPolygon.
/// Returns `(rings, is_hole_flags)`.
pub fn parse_wkb_all_rings(wkb: &[u8]) -> (Vec<Ring>, Vec<bool>) {
    fn read_u32(b: &[u8], pos: &mut usize, le: bool) -> Option<u32> {
        if *pos + 4 > b.len() {
            return None;
        }
        let s = [b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]];
        *pos += 4;
        Some(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    }
    fn read_f64(b: &[u8], pos: &mut usize, le: bool) -> Option<f64> {
        if *pos + 8 > b.len() {
            return None;
        }
        let s = [
            b[*pos],
            b[*pos + 1],
            b[*pos + 2],
            b[*pos + 3],
            b[*pos + 4],
            b[*pos + 5],
            b[*pos + 6],
            b[*pos + 7],
        ];
        *pos += 8;
        Some(if le { f64::from_le_bytes(s) } else { f64::from_be_bytes(s) })
    }
    fn parse_geom(
        b: &[u8],
        pos: &mut usize,
        depth: usize,
        rings: &mut Vec<Ring>,
        holes: &mut Vec<bool>,
    ) -> bool {
        if depth > 16 || *pos >= b.len() {
            return false;
        }
        let le = b[*pos] == 1;
        *pos += 1;
        let Some(gtype_raw) = read_u32(b, pos, le) else {
            return false;
        };
        let has_srid = (gtype_raw & 0x2000_0000) != 0;
        let has_z = (gtype_raw & 0x8000_0000) != 0
            || ((gtype_raw & 0xFFFF) >= 1000 && (gtype_raw & 0xFFFF) < 2000)
            || (gtype_raw & 0xFFFF) >= 3000;
        let has_m = (gtype_raw & 0x4000_0000) != 0
            || ((gtype_raw & 0xFFFF) >= 2000 && (gtype_raw & 0xFFFF) < 4000);
        if has_srid && read_u32(b, pos, le).is_none() {
            return false;
        }
        let gtype = (gtype_raw & 0xFFFF) % 1000;
        let extra = (if has_z { 1usize } else { 0 }) + (if has_m { 1usize } else { 0 });
        let bytes_per_pt = (2 + extra) * 8;
        match gtype {
            3 => {
                // Polygon
                let Some(n_rings) = read_u32(b, pos, le) else {
                    return false;
                };
                if (n_rings as usize).saturating_mul(4) > b.len().saturating_sub(*pos) {
                    return false;
                }
                for r in 0..n_rings {
                    let Some(n_pts) = read_u32(b, pos, le) else {
                        return false;
                    };
                    let Some(needed) = (n_pts as usize).checked_mul(bytes_per_pt) else {
                        return false;
                    };
                    if needed > b.len().saturating_sub(*pos) {
                        return false;
                    }
                    let mut ring = Vec::with_capacity(n_pts as usize);
                    for _ in 0..n_pts {
                        let (Some(x), Some(y)) = (read_f64(b, pos, le), read_f64(b, pos, le)) else {
                            return false;
                        };
                        for _ in 0..extra {
                            if read_f64(b, pos, le).is_none() {
                                return false;
                            }
                        }
                        ring.push([x as f32, y as f32]);
                    }
                    // Drop duplicate closing point for compact representation
                    if ring.len() > 3 && ring.first() == ring.last() {
                        ring.pop();
                    }
                    if ring.len() >= 3 {
                        rings.push(ring);
                        holes.push(r > 0);
                    }
                }
                true
            }
            6 | 7 => {
                // MultiPolygon / GeometryCollection
                let Some(n_geoms) = read_u32(b, pos, le) else {
                    return false;
                };
                if (n_geoms as usize).saturating_mul(5) > b.len().saturating_sub(*pos) {
                    return false;
                }
                for _ in 0..n_geoms {
                    if !parse_geom(b, pos, depth + 1, rings, holes) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }

    let mut pos = 0usize;
    let mut rings = Vec::new();
    let mut holes = Vec::new();
    parse_geom(wkb, &mut pos, 0, &mut rings, &mut holes);
    (rings, holes)
}

/// Encode polygon rings (with optional hole flags) into little-endian OGC WKB (Polygon or MultiPolygon).
pub fn encode_wkb_rings(rings: &[Ring], hole_flags: &[bool]) -> Vec<u8> {
    // Group exterior rings with any subsequent hole rings
    let mut polygons: Vec<Vec<&Ring>> = Vec::new();
    for (i, ring) in rings.iter().enumerate() {
        if ring.len() < 3 {
            continue;
        }
        let is_hole = hole_flags.get(i).copied().unwrap_or(false);
        if is_hole {
            if let Some(last) = polygons.last_mut() {
                last.push(ring);
            } else {
                polygons.push(vec![ring]);
            }
        } else {
            polygons.push(vec![ring]);
        }
    }

    fn write_polygon(out: &mut Vec<u8>, poly: &[&Ring]) {
        out.push(1u8); // Little-endian NDR
        out.extend_from_slice(&3u32.to_le_bytes()); // Polygon
        out.extend_from_slice(&(poly.len() as u32).to_le_bytes());
        for ring in poly {
            let needs_close = ring.first() != ring.last();
            let n_pts = ring.len() + if needs_close { 1 } else { 0 };
            out.extend_from_slice(&(n_pts as u32).to_le_bytes());
            for &[x, y] in *ring {
                out.extend_from_slice(&(x as f64).to_le_bytes());
                out.extend_from_slice(&(y as f64).to_le_bytes());
            }
            if needs_close {
                let first = ring[0];
                out.extend_from_slice(&(first[0] as f64).to_le_bytes());
                out.extend_from_slice(&(first[1] as f64).to_le_bytes());
            }
        }
    }

    let mut out = Vec::new();
    if polygons.len() == 1 {
        write_polygon(&mut out, &polygons[0]);
    } else {
        out.push(1u8); // Little-endian
        out.extend_from_slice(&6u32.to_le_bytes()); // MultiPolygon
        out.extend_from_slice(&(polygons.len() as u32).to_le_bytes());
        for poly in &polygons {
            write_polygon(&mut out, poly);
        }
    }
    out
}

// ============================================================================
// Fast Tissue Threshold Contour Tracer from OVERVIEW_RAM (Marching Squares)
// ============================================================================

/// Threshold `channel` of `ov` at `>= threshold`, extract closed boundary contours via
/// grid-edge tracing (exact pixel-boundary contours with zero self-intersection), filter regions
/// whose scaled full-resolution area is `>= min_area_px`, and return `(rings, hole_flags)`
/// scaled by `downsample` into full-resolution slide coordinates.
pub fn threshold_overview_contours(
    ov: &OverviewData,
    channel: usize,
    threshold: f64,
    min_area_px: f64,
    downsample: f64,
) -> Result<(Vec<Ring>, Vec<bool>), String> {
    if channel >= ov.size_c as usize {
        return Err(format!("Channel {channel} out of bounds ({})", ov.size_c));
    }
    let w = ov.width as usize;
    let h = ov.height as usize;
    if w == 0 || h == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    let bps = ov.bytes_per_sample as usize;
    let plane_bytes = w * h * bps;
    let slice = &ov.planes[channel * plane_bytes..(channel + 1) * plane_bytes];

    // 1. Threshold plane into binary mask
    let mut mask = vec![0u8; w * h];
    match ov.pixel_type_code {
        PIXEL_FLOAT32 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(4)) {
                let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                if v.is_finite() && v >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_FLOAT16 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(2)) {
                let v = f16_bits_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]])) as f64;
                if v.is_finite() && v >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_UINT16 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(2)) {
                let v = u16::from_ne_bytes([chunk[0], chunk[1]]) as f64;
                if v >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_UINT8 => {
            for (dst, &b) in mask.iter_mut().zip(slice.iter()) {
                if (b as f64) >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_INT16 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(2)) {
                let v = i16::from_ne_bytes([chunk[0], chunk[1]]) as f64;
                if v >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_INT8 => {
            for (dst, &b) in mask.iter_mut().zip(slice.iter()) {
                if ((b as i8) as f64) >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_UINT32 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(4)) {
                let v = u32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                if v >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_INT32 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(4)) {
                let v = i32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) as f64;
                if v >= threshold {
                    *dst = 1;
                }
            }
        }
        PIXEL_FLOAT64 => {
            for (dst, chunk) in mask.iter_mut().zip(slice.chunks_exact(8)) {
                let v = f64::from_ne_bytes([
                    chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
                ]);
                if v.is_finite() && v >= threshold {
                    *dst = 1;
                }
            }
        }
        _ => return Err(format!("Unsupported pixel type {}", ov.pixel_type_code)),
    }

    // 2. Collect directed boundary edges around foreground pixels (pixel `(x, y)` spans `[x..x+1, y..y+1]`):
    //    Exterior boundaries wind clockwise in image space (y down), interior holes counter-clockwise.
    let mut adj: HashMap<(u32, u32), Vec<(u32, u32)>> = HashMap::new();
    let is_fg = |x: isize, y: isize| -> bool {
        if x < 0 || y < 0 || x >= w as isize || y >= h as isize {
            false
        } else {
            mask[(y as usize) * w + (x as usize)] != 0
        }
    };
    for y in 0..h as isize {
        for x in 0..w as isize {
            if !is_fg(x, y) {
                continue;
            }
            let x0 = x as u32;
            let y0 = y as u32;
            let x1 = x0 + 1;
            let y1 = y0 + 1;
            // Top edge: left -> right
            if !is_fg(x, y - 1) {
                adj.entry((x0, y0)).or_default().push((x1, y0));
            }
            // Right edge: top -> bottom
            if !is_fg(x + 1, y) {
                adj.entry((x1, y0)).or_default().push((x1, y1));
            }
            // Bottom edge: right -> left
            if !is_fg(x, y + 1) {
                adj.entry((x1, y1)).or_default().push((x0, y1));
            }
            // Left edge: bottom -> top
            if !is_fg(x - 1, y) {
                adj.entry((x0, y1)).or_default().push((x0, y0));
            }
        }
    }

    // 3. Stitch directed edges into closed loops, simplifying collinear runs on the fly
    let ds = downsample.max(1.0) as f32;
    let ds_area_scale = (downsample.max(1.0)) * (downsample.max(1.0));
    let mut exteriors: Vec<(Ring, f64)> = Vec::new();

    let keys: Vec<(u32, u32)> = adj.keys().copied().collect();
    for start in keys {
        loop {
            let next_opt = adj.get_mut(&start).and_then(|v| v.pop());
            let Some(mut curr) = next_opt else {
                break;
            };
            let mut loop_pts: Vec<(u32, u32)> = vec![start];
            let mut prev = start;
            let mut guard = 0usize;
            while curr != start && guard < (w + 1) * (h + 1) * 4 {
                guard += 1;
                loop_pts.push(curr);
                let Some(nexts) = adj.get_mut(&curr) else {
                    break;
                };
                if nexts.is_empty() {
                    break;
                }
                // On saddle vertices (degree 2), prefer turning right to keep components cleanly separated
                let chosen = if nexts.len() == 1 {
                    nexts.pop().unwrap()
                } else {
                    let dx_in = curr.0 as i64 - prev.0 as i64;
                    let dy_in = curr.1 as i64 - prev.1 as i64;
                    // Right turn in image-coords (y down): (dx, dy) -> (-dy, dx)
                    let want = (-dy_in, dx_in);
                    let pos = nexts
                        .iter()
                        .position(|&(nx, ny)| {
                            (nx as i64 - curr.0 as i64, ny as i64 - curr.1 as i64) == want
                        })
                        .unwrap_or(0);
                    nexts.swap_remove(pos)
                };
                prev = curr;
                curr = chosen;
            }

            if loop_pts.len() < 3 {
                continue;
            }
            // Compress collinear grid points
            let mut simplified: Ring = Vec::with_capacity(loop_pts.len());
            let m = loop_pts.len();
            for i in 0..m {
                let p_prev = loop_pts[(i + m - 1) % m];
                let p_curr = loop_pts[i];
                let p_next = loop_pts[(i + 1) % m];
                let collinear = (p_prev.0 == p_curr.0 && p_curr.0 == p_next.0)
                    || (p_prev.1 == p_curr.1 && p_curr.1 == p_next.1);
                if !collinear {
                    simplified.push([p_curr.0 as f32 * ds, p_curr.1 as f32 * ds]);
                }
            }
            if simplified.len() < 3 {
                continue;
            }
            let signed = ring_signed_area(&simplified);
            // Only keep exterior loops (positive signed area in image coords y-down) above min_area_px
            if signed > 0.0 && signed >= min_area_px.max(ds_area_scale) {
                let smoothed = simplify_ring_rdp(&simplified, ds * 0.5);
                exteriors.push((smoothed, signed));
            }
        }
    }

    // Largest tissue regions first
    exteriors.sort_by(|a, b| b.1.total_cmp(&a.1));
    let rings: Vec<Ring> = exteriors.into_iter().map(|(r, _)| r).collect();
    let holes = vec![false; rings.len()];
    Ok((rings, holes))
}
