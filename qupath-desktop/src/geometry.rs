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
        let dx = b[0] - a[0];
        let dy = b[1] - a[1];
        let len_sq = dx * dx + dy * dy;
        let mut max_d = -1.0f32;
        let mut max_i = start;
        if len_sq <= 1e-12 {
            for (i, &p) in ring.iter().enumerate().take(end).skip(start + 1) {
                let ex = p[0] - a[0];
                let ey = p[1] - a[1];
                let d = ex * ex + ey * ey;
                if d > max_d {
                    max_d = d;
                    max_i = i;
                }
            }
        } else {
            for (i, &p) in ring.iter().enumerate().take(end).skip(start + 1) {
                let t = (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / len_sq).clamp(0.0, 1.0);
                let ex = p[0] - (a[0] + t * dx);
                let ey = p[1] - (a[1] + t * dy);
                let d = ex * ex + ey * ey;
                if d > max_d {
                    max_d = d;
                    max_i = i;
                }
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

    // 1. Threshold plane into binary mask (Rayon-parallel on large overviews)
    use rayon::prelude::*;
    let n_pix = w * h;
    let mut mask = vec![0u8; n_pix];
    let parallel = n_pix >= 250_000;
    match ov.pixel_type_code {
        PIXEL_FLOAT32 => {
            let th = threshold as f32;
            let f = |(dst, chunk): (&mut u8, &[u8])| {
                let v = f32::from_ne_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                if v.is_finite() && v >= th {
                    *dst = 1;
                }
            };
            if parallel {
                mask.par_iter_mut().zip(slice.par_chunks_exact(4)).for_each(f);
            } else {
                mask.iter_mut().zip(slice.chunks_exact(4)).for_each(f);
            }
        }
        PIXEL_FLOAT16 => {
            let th = threshold as f32;
            let f = |(dst, chunk): (&mut u8, &[u8])| {
                let v = f16_bits_to_f32(u16::from_ne_bytes([chunk[0], chunk[1]]));
                if v.is_finite() && v >= th {
                    *dst = 1;
                }
            };
            if parallel {
                mask.par_iter_mut().zip(slice.par_chunks_exact(2)).for_each(f);
            } else {
                mask.iter_mut().zip(slice.chunks_exact(2)).for_each(f);
            }
        }
        PIXEL_UINT16 => {
            let f = |(dst, chunk): (&mut u8, &[u8])| {
                let v = u16::from_ne_bytes([chunk[0], chunk[1]]) as f64;
                if v >= threshold {
                    *dst = 1;
                }
            };
            if parallel {
                mask.par_iter_mut().zip(slice.par_chunks_exact(2)).for_each(f);
            } else {
                mask.iter_mut().zip(slice.chunks_exact(2)).for_each(f);
            }
        }
        PIXEL_UINT8 => {
            let f = |(dst, &b): (&mut u8, &u8)| {
                if (b as f64) >= threshold {
                    *dst = 1;
                }
            };
            if parallel {
                mask.par_iter_mut().zip(slice.par_iter()).for_each(f);
            } else {
                mask.iter_mut().zip(slice.iter()).for_each(f);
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

    // 2. Collect directed boundary edges into a flat 4-bit grid (`(w+1) * (h+1)` bytes) in
    //    parallel by vertex row (`gy in 0..=h`), with zero races or atomics:
    //    dir 0 (bit 0 = 1): East  (+1,  0) iff br && !tr
    //    dir 1 (bit 1 = 2): South ( 0, +1) iff bl && !br
    //    dir 2 (bit 2 = 4): West  (-1,  0) iff tl && !bl
    //    dir 3 (bit 3 = 8): North ( 0, -1) iff tr && !tl
    //    Exterior boundaries wind clockwise in image space (y down); interior holes counter-clockwise.
    let gw = w + 1;
    let gh = h + 1;
    let mut edges = vec![0u8; gw * gh];
    let fill_edge_row = |(gy, dst_row): (usize, &mut [u8])| {
        let above: Option<&[u8]> = if gy > 0 {
            Some(&mask[(gy - 1) * w..gy * w])
        } else {
            None
        };
        let below: Option<&[u8]> = if gy < h {
            Some(&mask[gy * w..(gy + 1) * w])
        } else {
            None
        };
        match (above, below) {
            (Some(ar), Some(br_row)) => {
                // Fast interior vertex row (no y-bounds checks!)
                let mut tl = 0u8;
                let mut bl = 0u8;
                for gx in 0..w {
                    let tr = ar[gx];
                    let br = br_row[gx];
                    let mut b = 0u8;
                    if br != 0 && tr == 0 {
                        b |= 1;
                    }
                    if bl != 0 && br == 0 {
                        b |= 2;
                    }
                    if tl != 0 && bl == 0 {
                        b |= 4;
                    }
                    if tr != 0 && tl == 0 {
                        b |= 8;
                    }
                    dst_row[gx] = b;
                    tl = tr;
                    bl = br;
                }
                // Right border gx == w (tr = 0, br = 0)
                let mut b = 0u8;
                if bl != 0 {
                    b |= 2;
                }
                if tl != 0 && bl == 0 {
                    b |= 4;
                }
                dst_row[w] = b;
            }
            (None, Some(br_row)) => {
                // Top border gy == 0 (tl = 0, tr = 0)
                let mut bl = 0u8;
                for gx in 0..w {
                    let br = br_row[gx];
                    let mut b = 0u8;
                    if br != 0 {
                        b |= 1;
                    }
                    if bl != 0 && br == 0 {
                        b |= 2;
                    }
                    dst_row[gx] = b;
                    bl = br;
                }
                if bl != 0 {
                    dst_row[w] = 2;
                }
            }
            (Some(ar), None) => {
                // Bottom border gy == h (bl = 0, br = 0)
                let mut tl = 0u8;
                for gx in 0..w {
                    let tr = ar[gx];
                    let mut b = 0u8;
                    if tl != 0 {
                        b |= 4;
                    }
                    if tr != 0 && tl == 0 {
                        b |= 8;
                    }
                    dst_row[gx] = b;
                    tl = tr;
                }
                if tl != 0 {
                    dst_row[w] = 4;
                }
            }
            (None, None) => {}
        }
    };
    if parallel {
        edges.par_chunks_mut(gw).enumerate().for_each(fill_edge_row);
    } else {
        edges.chunks_mut(gw).enumerate().for_each(fill_edge_row);
    }

    // 3. Stitch directed edges into closed loops, reusing ONE `corners` scratch buffer across
    //    every loop (eliminating ~79,000 heap allocations on sub-threshold specks & holes!).
    const DX: [isize; 4] = [1, 0, -1, 0];
    const DY: [isize; 4] = [0, 1, 0, -1];
    let ds = downsample.max(1.0) as f32;
    let ds_area_scale = downsample.max(1.0) * downsample.max(1.0);
    let min_area = min_area_px.max(ds_area_scale);
    let mut raw_exteriors: Vec<(Ring, f64)> = Vec::new();
    let max_steps = gw * gh * 4;
    let mut corners: Ring = Vec::with_capacity(1024);

    for sy in 0..gh {
        let row_off = sy * gw;
        let mut sx = 0usize;
        while sx < gw {
            // Fast 8-byte word skip over empty interior/exterior overview runs (~95% of grid is 0)
            if sx + 8 <= gw {
                let idx = row_off + sx;
                let w8 = u64::from_ne_bytes([
                    edges[idx],
                    edges[idx + 1],
                    edges[idx + 2],
                    edges[idx + 3],
                    edges[idx + 4],
                    edges[idx + 5],
                    edges[idx + 6],
                    edges[idx + 7],
                ]);
                if w8 == 0 {
                    sx += 8;
                    continue;
                }
            }
            let start_idx = row_off + sx;
            while edges[start_idx] != 0 {
                let first_dir = edges[start_idx].trailing_zeros() as usize;
                edges[start_idx] &= !(1u8 << first_dir);

                let mut cx = (sx as isize + DX[first_dir]) as usize;
                let mut cy = (sy as isize + DY[first_dir]) as usize;
                let mut prev_dir = first_dir;
                corners.clear();
                let mut steps = 0usize;
                let mut min_gx = sx;
                let mut max_gx = sx;
                let mut min_gy = sy;
                let mut max_gy = sy;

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
                        if cx < min_gx {
                            min_gx = cx;
                        } else if cx > max_gx {
                            max_gx = cx;
                        }
                        if cy < min_gy {
                            min_gy = cy;
                        } else if cy > max_gy {
                            max_gy = cy;
                        }
                        corners.push([cx as f32 * ds, cy as f32 * ds]);
                    }
                    cx = (cx as isize + DX[next_dir]) as usize;
                    cy = (cy as isize + DY[next_dir]) as usize;
                    prev_dir = next_dir;
                }
                if first_dir != prev_dir {
                    corners.push([sx as f32 * ds, sy as f32 * ds]);
                }

                if corners.len() < 3 {
                    continue;
                }
                // Instant O(1) bbox upper-bound reject for ~79k tiny specks before shoelace area
                let bbox_area = ((max_gx - min_gx) as f64) * ((max_gy - min_gy) as f64) * ds_area_scale;
                if bbox_area < min_area {
                    continue;
                }
                let signed = ring_signed_area(&corners);
                // Only keep exterior loops (positive signed area in image coords y-down) above min_area
                if signed > 0.0 && signed >= min_area {
                    raw_exteriors.push((corners.clone(), signed));
                }
            }
            sx += 1;
        }
    }

    // Simplify all exterior rings in parallel with Rayon (exact `ds * 0.5` tolerance parity!)
    let mut exteriors: Vec<(Ring, f64)> = if raw_exteriors.len() >= 4 {
        qupath_rust_core::init_rayon_once();
        raw_exteriors
            .into_par_iter()
            .filter_map(|(corners, signed)| {
                let smoothed = simplify_ring_rdp(&corners, ds * 0.5);
                (smoothed.len() >= 3).then_some((smoothed, signed))
            })
            .collect()
    } else {
        raw_exteriors
            .into_iter()
            .filter_map(|(corners, signed)| {
                let smoothed = simplify_ring_rdp(&corners, ds * 0.5);
                (smoothed.len() >= 3).then_some((smoothed, signed))
            })
            .collect()
    };

    // Largest tissue regions first
    exteriors.sort_by(|a, b| b.1.total_cmp(&a.1));
    let rings: Vec<Ring> = exteriors.into_iter().map(|(r, _)| r).collect();
    let holes = vec![false; rings.len()];
    Ok((rings, holes))
}

#[cfg(test)]
mod tests {
    use super::*;
    use qupath_rust_core::tiff::PIXEL_UINT8;

    fn make_u8_overview(w: usize, h: usize, data: Vec<u8>) -> OverviewData {
        OverviewData {
            level: 0,
            width: w as u32,
            height: h as u32,
            size_c: 1,
            pixel_type_code: PIXEL_UINT8,
            bytes_per_sample: 1,
            is_rgb: false,
            planes: data,
            stats: Vec::new(),
            stats_json: String::new(),
        }
    }

    #[test]
    fn threshold_overview_contours_preserves_staircase_and_excludes_holes() {
        // 16x16 synthetic mask with TWO disjoint components:
        // 1. 6x6 hollow square at x in [1..7), y in [1..7) with a 2x2 interior hole at [3..5), [3..5)
        //    -> exterior area = 36 * ds^2; interior hole must be excluded (negative signed area).
        // 2. 45-degree pixel staircase at x in [9..14), y in [9..14) where (x-9) + (y-9) <= 4
        //    -> 15 filled pixels (area = 15 * ds^2). At RDP tolerance ds * 0.5, the inner 45°
        //       staircase corners (0.707 * ds from the diagonal chord) MUST be preserved!
        let w = 16usize;
        let h = 16usize;
        let ds = 4.0f64;
        let mut mask = vec![0u8; w * h];
        for y in 1..7 {
            for x in 1..7 {
                if !(3..5).contains(&x) || !(3..5).contains(&y) {
                    mask[y * w + x] = 200;
                }
            }
        }
        for dy in 0..5 {
            for dx in 0..(5 - dy) {
                mask[(9 + dy) * w + (9 + dx)] = 200;
            }
        }

        let ov = make_u8_overview(w, h, mask);
        let (rings, holes) = threshold_overview_contours(&ov, 0, 100.0, 0.0, ds).unwrap();

        assert_eq!(rings.len(), 2, "expected 2 exterior rings (hole excluded)");
        assert_eq!(holes, vec![false, false]);

        // Ring 0 (largest): 6x6 square scaled by ds=4 -> [4,4]..[28,28], 4 vertices, area = 36*16 = 576
        assert_eq!(rings[0].len(), 4);
        assert!((ring_signed_area(&rings[0]) - 36.0 * ds * ds).abs() < 1e-3);
        let mut r0 = rings[0].clone();
        r0.sort_by(|a, b| a[0].total_cmp(&b[0]).then(a[1].total_cmp(&b[1])));
        assert_eq!(r0, vec![[4.0, 4.0], [4.0, 28.0], [28.0, 4.0], [28.0, 28.0]]);

        // Ring 1 (staircase): 15 filled pixels (exact area = 15 * ds^2 = 240).
        // With tol = ds * 0.5 (base parity), 45° staircase steps at distance 0.707*ds survive
        // (10 vertices, exact area 240.0); only the final 2x1 step (dist 1/sqrt(5) = 0.447*ds)
        // simplifies symmetrically, preserving exact area (at ds * 0.75 the entire diagonal
        // would collapse to 3 vertices and lose 2.5 * ds^2 of area).
        let expected_staircase: Vec<[f32; 2]> = vec![
            [56.0, 36.0],
            [56.0, 40.0],
            [52.0, 40.0],
            [52.0, 44.0],
            [48.0, 44.0],
            [48.0, 48.0],
            [44.0, 48.0],
            [40.0, 56.0],
            [36.0, 56.0],
            [36.0, 36.0],
        ];
        assert_eq!(rings[1], expected_staircase, "staircase vertices must match base ds * 0.5 output");
        assert!(
            (ring_signed_area(&rings[1]) - 15.0 * ds * ds).abs() < 1e-3,
            "staircase area must stay exact (got {}, expected {})",
            ring_signed_area(&rings[1]),
            15.0 * ds * ds
        );
    }

    #[test]
    fn threshold_overview_contours_matches_reference_on_random_masks() {
        // Independent straightforward reference contour builder (pixel-by-pixel directed edges,
        // no u64 skip, no bbox pre-reject) to verify exact parity across border-touching shapes,
        // holes, specks, diagonal touches, and min_area filtering.
        fn reference_contours(
            mask: &[u8],
            w: usize,
            h: usize,
            min_area_px: f64,
            ds: f64,
        ) -> Vec<Ring> {
            let gw = w + 1;
            let gh = h + 1;
            let mut edges = vec![0u8; gw * gh];
            let at = |x: isize, y: isize| -> bool {
                x >= 0 && y >= 0 && (x as usize) < w && (y as usize) < h
                    && mask[(y as usize) * w + (x as usize)] != 0
            };
            for y in 0..h {
                for x in 0..w {
                    if !at(x as isize, y as isize) {
                        continue;
                    }
                    if !at(x as isize, y as isize - 1) {
                        edges[y * gw + x] |= 1; // E
                    }
                    if !at(x as isize + 1, y as isize) {
                        edges[y * gw + (x + 1)] |= 2; // S
                    }
                    if !at(x as isize, y as isize + 1) {
                        edges[(y + 1) * gw + (x + 1)] |= 4; // W
                    }
                    if !at(x as isize - 1, y as isize) {
                        edges[(y + 1) * gw + x] |= 8; // N
                    }
                }
            }
            const DX: [isize; 4] = [1, 0, -1, 0];
            const DY: [isize; 4] = [0, 1, 0, -1];
            let mut exteriors: Vec<(Ring, f64)> = Vec::new();
            let ds_f = ds as f32;
            for sy in 0..gh {
                for sx in 0..gw {
                    while edges[sy * gw + sx] != 0 {
                        let first_dir = edges[sy * gw + sx].trailing_zeros() as usize;
                        edges[sy * gw + sx] &= !(1u8 << first_dir);
                        let mut cx = (sx as isize + DX[first_dir]) as usize;
                        let mut cy = (sy as isize + DY[first_dir]) as usize;
                        let mut prev_dir = first_dir;
                        let mut corners: Ring = Vec::new();
                        let mut steps = 0usize;
                        let max_steps = (gw * gh * 4).max(16);
                        while (cx != sx || cy != sy) && steps < max_steps {
                            steps += 1;
                            let bits = edges[cy * gw + cx];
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
                            edges[cy * gw + cx] &= !(1u8 << next_dir);
                            if next_dir != prev_dir {
                                corners.push([cx as f32 * ds_f, cy as f32 * ds_f]);
                            }
                            cx = (cx as isize + DX[next_dir]) as usize;
                            cy = (cy as isize + DY[next_dir]) as usize;
                            prev_dir = next_dir;
                        }
                        if first_dir != prev_dir {
                            corners.push([sx as f32 * ds_f, sy as f32 * ds_f]);
                        }
                        if corners.len() >= 3 {
                            let signed = ring_signed_area(&corners);
                            if signed > 0.0 && signed >= min_area_px {
                                let sm = simplify_ring_rdp(&corners, (ds * 0.5) as f32);
                                if sm.len() >= 3 {
                                    exteriors.push((sm, signed));
                                }
                            }
                        }
                    }
                }
            }
            exteriors.sort_by(|a, b| b.1.total_cmp(&a.1));
            exteriors.into_iter().map(|(r, _)| r).collect()
        }

        let mut seed: u64 = 0x9e37_79b9_7f4a_7c15;
        let mut next_u8 = || -> u8 {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            (seed & 0xFF) as u8
        };

        for &(w, h, density, min_area, ds) in &[
            (23usize, 19usize, 140u8, 0.0f64, 2.0f64),
            (64, 48, 120, 32.0, 4.0),
            (17, 33, 210, 12.0, 1.0), // dense border-touching + interior holes
            (31, 29, 45, 8.0, 3.0),   // sparse specks
        ] {
            let mut raw = vec![0u8; w * h];
            let mut bin = vec![0u8; w * h];
            for i in 0..w * h {
                let v = next_u8();
                raw[i] = v;
                if v >= density {
                    bin[i] = 1;
                }
            }
            let ov = make_u8_overview(w, h, raw);
            let (got, holes) =
                threshold_overview_contours(&ov, 0, density as f64, min_area, ds).unwrap();
            let expected = reference_contours(&bin, w, h, min_area, ds);
            assert_eq!(holes, vec![false; got.len()]);
            assert_eq!(
                got.len(),
                expected.len(),
                "ring count mismatch on {w}x{h} density={density} min_area={min_area}"
            );
            for (ri, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
                assert!(
                    (ring_signed_area(g) - ring_signed_area(e)).abs() < 1e-3,
                    "ring {ri} area mismatch on {w}x{h}"
                );
                assert_eq!(g, e, "ring {ri} vertex mismatch on {w}x{h}");
            }
        }
    }
}
