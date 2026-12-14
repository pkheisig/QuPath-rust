// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Read-only derived overlay computation for `qupath-desktop`:
//! object nearest-neighbour connections computed directly from actual `CompactObject`
//! centroids in the loaded slide's object store.
//!
//! Strictly non-destructive:
//! - Never writes to `.qpdata`, `.qprust`, or project files.
//! - Never mutates object classifications, annotations, or measurements.
//! - Never fabricates partial nearest-neighbour edges when a viewport query exceeds
//!   the safety node cap (`MAX_VIEWPORT_OBJECTS`).

use qupath_rust_core::qpdata::{KIND_CELL, KIND_DETECTION, KIND_TILE};
use serde_json::json;
use std::collections::HashSet;

use crate::api::{query_f32, query_i32, query_param, query_usize, ApiResponse};
use crate::slides::OpenedSlide;
use crate::AppState;

/// Hard cap on candidate objects in the queried viewport + halo so zoomed-out WSI views
/// with hundreds of thousands of detections stay instant and never compute misleading
/// nearest neighbours from a truncated subset.
pub const MAX_VIEWPORT_OBJECTS: usize = 12_000;

/// Hard cap on returned line segments per viewport response.
pub const MAX_CONNECTION_EDGES: usize = 25_000;

/// Maximum `k` for k-nearest / mutual-nearest methods.
pub const MAX_K_NEIGHBOURS: usize = 16;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ConnectionMethod {
    /// Undirected k-nearest neighbours within `max_distance` (Euclidean centroid distance).
    KNearest,
    /// Mutual k-nearest neighbours: edge (a, b) exists iff b is in a's top-k AND a is in b's top-k.
    MutualNearest,
    /// All centroid pairs within `max_distance`.
    Radius,
}

impl ConnectionMethod {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "knn" | "k_nearest" | "k-nearest" => Some(Self::KNearest),
            "mutual_nn" | "mutual-nn" | "mutual_nearest" => Some(Self::MutualNearest),
            "radius" | "fixed_radius" | "distance" => Some(Self::Radius),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::KNearest => "knn",
            Self::MutualNearest => "mutual_nn",
            Self::Radius => "radius",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClassFilterMode {
    All,
    SameClass,
    DifferentClass,
}

impl ClassFilterMode {
    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "all" | "" => Some(Self::All),
            "same" | "same_class" => Some(Self::SameClass),
            "different" | "diff" | "cross_class" | "different_class" => Some(Self::DifferentClass),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::SameClass => "same",
            Self::DifferentClass => "different",
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct CentroidNode {
    pub id: u32,
    pub x: f64,
    pub y: f64,
    /// Resolved live class index (`-1` = unclassified).
    pub class_idx: i32,
    /// Whether this centroid falls inside the requested viewport (vs halo margin).
    pub in_viewport: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct ConnectionParams {
    pub method: ConnectionMethod,
    pub k: usize,
    pub max_distance: f64,
    /// Metric scale in X (`pixel_width_um`, or `1.0` when uncalibrated).
    pub scale_x: f64,
    /// Metric scale in Y (`pixel_height_um`, or `1.0` when uncalibrated).
    pub scale_y: f64,
    pub class_mode: ClassFilterMode,
    pub max_edges: usize,
}

#[derive(Clone, Debug)]
pub struct ComputedConnections {
    /// Flat `[x1, y1, x2, y2, ...]` in full-resolution image pixels.
    pub segments: Vec<f32>,
    pub edge_count: usize,
    pub viewport_object_count: usize,
    pub truncated_edges: bool,
    pub mean_distance: Option<f64>,
    pub max_observed_distance: Option<f64>,
}

/// Dispatch `/api/slide/:idx/layers/...` endpoints.
pub fn handle_layers_route(
    _state: &AppState,
    slide: &OpenedSlide,
    method: &str,
    endpoint: &str,
    query: &str,
    _body: &[u8],
) -> ApiResponse {
    match (method, endpoint) {
        ("GET", "layers/connections") => handle_connections(slide, query),
        _ => ApiResponse::err_json(
            "404 Not Found",
            format!("Unknown layers route: {method} /api/slide/{}/{endpoint}", slide.index),
        ),
    }
}

fn handle_connections(slide: &OpenedSlide, query: &str) -> ApiResponse {
    let meta = slide.meta();

    let method_raw = query_param(query, "method").unwrap_or_else(|| "knn".to_string());
    let Some(method) = ConnectionMethod::parse(&method_raw) else {
        return ApiResponse::err_json(
            "400 Bad Request",
            format!("Unsupported connection method '{method_raw}'"),
        );
    };

    let class_mode_raw = query_param(query, "class_mode").unwrap_or_else(|| "all".to_string());
    let Some(class_mode) = ClassFilterMode::parse(&class_mode_raw) else {
        return ApiResponse::err_json(
            "400 Bad Request",
            format!("Unsupported class_mode '{class_mode_raw}'"),
        );
    };

    let k = query_usize(query, "k", 3).clamp(1, MAX_K_NEIGHBOURS);
    let max_distance = query_param(query, "max_distance")
        .and_then(|s| s.parse::<f64>().ok())
        .unwrap_or(25.0);
    if !max_distance.is_finite() || max_distance <= 0.0 {
        return ApiResponse::err_json(
            "400 Bad Request",
            "max_distance must be a positive finite number",
        );
    }

    let z = query_i32(query, "z", 0);
    let t = query_i32(query, "t", 0);
    if z < 0 || z >= meta.size_z as i32 || t < 0 || t >= meta.size_t as i32 {
        return ApiResponse::err_json("400 Bad Request", "z/t plane out of range");
    }

    let cal_pw = meta
        .pixel_width_microns
        .filter(|v| v.is_finite() && *v > 0.0);
    let cal_ph = meta
        .pixel_height_microns
        .filter(|v| v.is_finite() && *v > 0.0);
    let has_calibration = cal_pw.is_some() && cal_ph.is_some();

    let requested_unit = query_param(query, "unit")
        .unwrap_or_else(|| if has_calibration { "um".into() } else { "px".into() });
    let use_um = requested_unit.eq_ignore_ascii_case("um") && has_calibration;
    let (scale_x, scale_y, unit_str) = if use_um {
        (cal_pw.unwrap(), cal_ph.unwrap(), "um")
    } else {
        (1.0, 1.0, "px")
    };

    let img_w = meta.width as f32;
    let img_h = meta.height as f32;
    let min_x = query_f32(query, "min_x", 0.0).clamp(0.0, img_w);
    let min_y = query_f32(query, "min_y", 0.0).clamp(0.0, img_h);
    let max_x = query_f32(query, "max_x", img_w).clamp(0.0, img_w);
    let max_y = query_f32(query, "max_y", img_h).clamp(0.0, img_h);

    let max_edges = query_usize(query, "max_edges", MAX_CONNECTION_EDGES)
        .clamp(1, MAX_CONNECTION_EDGES);

    if max_x <= min_x || max_y <= min_y {
        return ApiResponse::ok_json(&json!({
            "derived": true,
            "method": method.as_str(),
            "k": k,
            "max_distance": max_distance,
            "unit": unit_str,
            "calibrated": has_calibration,
            "class_mode": class_mode.as_str(),
            "z": z,
            "t": t,
            "viewport_object_count": 0,
            "edge_count": 0,
            "truncated_objects": false,
            "truncated_edges": false,
            "max_objects_limit": MAX_VIEWPORT_OBJECTS,
            "max_edges_limit": max_edges,
            "mean_distance": null,
            "max_observed_distance": null,
            "segments": [],
        }));
    }

    let _pin = slide.pin_store();
    let store_opt = slide.store.read().clone();
    let Some(store) = store_opt else {
        return ApiResponse::ok_json(&json!({
            "derived": true,
            "method": method.as_str(),
            "k": k,
            "max_distance": max_distance,
            "unit": unit_str,
            "calibrated": has_calibration,
            "class_mode": class_mode.as_str(),
            "z": z,
            "t": t,
            "viewport_object_count": 0,
            "edge_count": 0,
            "truncated_objects": false,
            "truncated_edges": false,
            "max_objects_limit": MAX_VIEWPORT_OBJECTS,
            "max_edges_limit": max_edges,
            "mean_distance": null,
            "max_observed_distance": null,
            "segments": [],
        }));
    };

    // Expand query rect by halo so boundary objects find their true nearest neighbours
    // just outside the viewport. Mutual-NN uses a 2x halo so halo nodes' own top-k
    // neighbourhoods within `max_distance` are also complete.
    let halo_mult = if method == ConnectionMethod::MutualNearest {
        2.0
    } else {
        1.0
    };
    let pad_x = ((max_distance * halo_mult) / scale_x).min(meta.width as f64) as f32;
    let pad_y = ((max_distance * halo_mult) / scale_y).min(meta.height as f64) as f32;
    let q_min_x = (min_x - pad_x).max(0.0);
    let q_min_y = (min_y - pad_y).max(0.0);
    let q_max_x = (max_x + pad_x).min(img_w);
    let q_max_y = (max_y + pad_y).min(img_h);

    let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);
    let (indices, truncated) = store.query_rect(
        q_min_x,
        q_min_y,
        q_max_x,
        q_max_y,
        z,
        t,
        det_mask,
        MAX_VIEWPORT_OBJECTS + 1,
    );

    if truncated || indices.len() > MAX_VIEWPORT_OBJECTS {
        return ApiResponse::ok_json(&json!({
            "derived": true,
            "method": method.as_str(),
            "k": k,
            "max_distance": max_distance,
            "unit": unit_str,
            "calibrated": has_calibration,
            "class_mode": class_mode.as_str(),
            "z": z,
            "t": t,
            "viewport_object_count": indices.len(),
            "edge_count": 0,
            "truncated_objects": true,
            "truncated_edges": false,
            "max_objects_limit": MAX_VIEWPORT_OBJECTS,
            "max_edges_limit": max_edges,
            "mean_distance": null,
            "max_observed_distance": null,
            "segments": [],
        }));
    }

    let hidden_set: HashSet<String> = query_param(query, "hidden_classes")
        .unwrap_or_default()
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
        .collect();
    let hide_unclassified =
        hidden_set.contains("Unclassified") || hidden_set.contains("__unclassified__");

    let objs = store.objects();
    let live = slide.live.read();
    let hidden_class_flags: Vec<bool> = live
        .classes
        .iter()
        .enumerate()
        .map(|(i, c)| hidden_set.contains(&c.name) || hidden_set.contains(&i.to_string()))
        .collect();
    let use_overrides = live.object_class_overrides.len() == objs.len();

    let mut nodes = Vec::with_capacity(indices.len());
    for idx in indices {
        let i = idx as usize;
        let Some(o) = objs.get(i) else {
            continue;
        };
        if !o.centroid_x.is_finite() || !o.centroid_y.is_finite() {
            continue;
        }
        let raw_cidx = if use_overrides {
            live.object_class_overrides[i]
        } else {
            o.class_idx
        };
        let cidx = if raw_cidx >= 0 && (raw_cidx as usize) < live.classes.len() {
            raw_cidx
        } else {
            -1
        };
        if cidx < 0 {
            if hide_unclassified {
                continue;
            }
        } else if hidden_class_flags
            .get(cidx as usize)
            .copied()
            .unwrap_or(false)
        {
            continue;
        }
        let cx = o.centroid_x;
        let cy = o.centroid_y;
        let in_viewport = cx >= min_x && cx <= max_x && cy >= min_y && cy <= max_y;
        nodes.push(CentroidNode {
            id: idx,
            x: cx as f64,
            y: cy as f64,
            class_idx: cidx,
            in_viewport,
        });
    }
    drop(live);

    let result = compute_connections(
        &nodes,
        ConnectionParams {
            method,
            k,
            max_distance,
            scale_x,
            scale_y,
            class_mode,
            max_edges,
        },
    );

    ApiResponse::ok_json(&json!({
        "derived": true,
        "method": method.as_str(),
        "k": k,
        "max_distance": max_distance,
        "unit": unit_str,
        "calibrated": has_calibration,
        "class_mode": class_mode.as_str(),
        "z": z,
        "t": t,
        "viewport_object_count": result.viewport_object_count,
        "edge_count": result.edge_count,
        "truncated_objects": false,
        "truncated_edges": result.truncated_edges,
        "max_objects_limit": MAX_VIEWPORT_OBJECTS,
        "max_edges_limit": max_edges,
        "mean_distance": result.mean_distance,
        "max_observed_distance": result.max_observed_distance,
        "segments": result.segments,
    }))
}

// ============================================================================
// Pure 2D KD-Tree & Nearest-Neighbour Connection Graph
// ============================================================================

#[derive(Clone, Copy)]
struct KdPoint {
    node_idx: usize,
    mx: f64,
    my: f64,
}

struct KdNode {
    point: KdPoint,
    axis: u8,
    left: usize,
    right: usize,
}

const NO_CHILD: usize = usize::MAX;

struct KdTree2D {
    nodes: Vec<KdNode>,
    root: usize,
}

impl KdTree2D {
    fn build(mut pts: Vec<KdPoint>) -> Self {
        let mut nodes = Vec::with_capacity(pts.len());
        let root = Self::build_rec(&mut pts, 0, &mut nodes);
        Self { nodes, root }
    }

    fn build_rec(slice: &mut [KdPoint], depth: usize, out: &mut Vec<KdNode>) -> usize {
        if slice.is_empty() {
            return NO_CHILD;
        }
        let axis = (depth & 1) as u8;
        let mid = slice.len() / 2;
        slice.select_nth_unstable_by(mid, |a, b| {
            let ca = if axis == 0 { a.mx } else { a.my };
            let cb = if axis == 0 { b.mx } else { b.my };
            ca.total_cmp(&cb).then_with(|| a.node_idx.cmp(&b.node_idx))
        });
        let point = slice[mid];
        let my_idx = out.len();
        out.push(KdNode {
            point,
            axis,
            left: NO_CHILD,
            right: NO_CHILD,
        });
        let left = Self::build_rec(&mut slice[..mid], depth + 1, out);
        let right = Self::build_rec(&mut slice[mid + 1..], depth + 1, out);
        out[my_idx].left = left;
        out[my_idx].right = right;
        my_idx
    }

    /// Find up to `k` nearest neighbours of `src_idx` within `max_dist_sq` (inclusive)
    /// that satisfy `pair_allowed`, sorted deterministically by `(dist_sq, node.id)`.
    fn k_nearest(
        &self,
        src_idx: usize,
        qx: f64,
        qy: f64,
        k: usize,
        max_dist_sq: f64,
        nodes: &[CentroidNode],
        class_mode: ClassFilterMode,
        best: &mut Vec<(f64, u32, usize)>,
    ) {
        best.clear();
        if self.root == NO_CHILD || k == 0 {
            return;
        }
        let src_class = nodes[src_idx].class_idx;
        let mut stack: Vec<(usize, f64)> = Vec::with_capacity(64);
        stack.push((self.root, 0.0));

        while let Some((ti, min_axis_d2)) = stack.pop() {
            let bound_sq = if best.len() == k {
                best[k - 1].0
            } else {
                max_dist_sq
            };
            if min_axis_d2 > bound_sq {
                continue;
            }
            let kd = &self.nodes[ti];
            let cand_idx = kd.point.node_idx;
            if cand_idx != src_idx && pair_allowed(src_class, nodes[cand_idx].class_idx, class_mode)
            {
                let dx = qx - kd.point.mx;
                let dy = qy - kd.point.my;
                let d2 = dx * dx + dy * dy;
                if d2 <= max_dist_sq {
                    let cand_id = nodes[cand_idx].id;
                    let should_insert = if best.len() < k {
                        true
                    } else {
                        let last = best[k - 1];
                        d2 < last.0 || (d2 == last.0 && cand_id < last.1)
                    };
                    if should_insert {
                        let pos = best.partition_point(|&(bd, bid, _)| {
                            bd < d2 || (bd == d2 && bid < cand_id)
                        });
                        best.insert(pos, (d2, cand_id, cand_idx));
                        if best.len() > k {
                            best.pop();
                        }
                    }
                }
            }

            let diff = if kd.axis == 0 {
                qx - kd.point.mx
            } else {
                qy - kd.point.my
            };
            let (near, far) = if diff <= 0.0 {
                (kd.left, kd.right)
            } else {
                (kd.right, kd.left)
            };
            let diff_sq = diff * diff;
            let cur_bound = if best.len() == k {
                best[k - 1].0
            } else {
                max_dist_sq
            };
            if far != NO_CHILD && diff_sq <= cur_bound {
                stack.push((far, diff_sq));
            }
            if near != NO_CHILD {
                stack.push((near, 0.0));
            }
        }
    }

    /// Collect all pairs `(src_idx, cand_idx, dist_sq)` with `cand_idx > src_idx` within
    /// `max_dist_sq` passing `pair_allowed` and having at least one endpoint in the viewport.
    fn radius_pairs(
        &self,
        src_idx: usize,
        qx: f64,
        qy: f64,
        max_dist_sq: f64,
        nodes: &[CentroidNode],
        class_mode: ClassFilterMode,
        edges: &mut Vec<(usize, usize, f64)>,
        edge_limit: usize,
    ) -> bool {
        if self.root == NO_CHILD {
            return false;
        }
        let src_class = nodes[src_idx].class_idx;
        let src_in_vp = nodes[src_idx].in_viewport;
        let mut stack: Vec<(usize, f64)> = Vec::with_capacity(64);
        stack.push((self.root, 0.0));

        while let Some((ti, min_axis_d2)) = stack.pop() {
            if min_axis_d2 > max_dist_sq {
                continue;
            }
            let kd = &self.nodes[ti];
            let cand_idx = kd.point.node_idx;
            if cand_idx > src_idx
                && (src_in_vp || nodes[cand_idx].in_viewport)
                && pair_allowed(src_class, nodes[cand_idx].class_idx, class_mode)
            {
                let dx = qx - kd.point.mx;
                let dy = qy - kd.point.my;
                let d2 = dx * dx + dy * dy;
                if d2 <= max_dist_sq {
                    if edges.len() >= edge_limit {
                        return true;
                    }
                    edges.push((src_idx, cand_idx, d2));
                }
            }

            let diff = if kd.axis == 0 {
                qx - kd.point.mx
            } else {
                qy - kd.point.my
            };
            let (near, far) = if diff <= 0.0 {
                (kd.left, kd.right)
            } else {
                (kd.right, kd.left)
            };
            let diff_sq = diff * diff;
            if far != NO_CHILD && diff_sq <= max_dist_sq {
                stack.push((far, diff_sq));
            }
            if near != NO_CHILD {
                stack.push((near, 0.0));
            }
        }
        false
    }
}

#[inline]
fn pair_allowed(c1: i32, c2: i32, mode: ClassFilterMode) -> bool {
    match mode {
        ClassFilterMode::All => true,
        ClassFilterMode::SameClass => c1 >= 0 && c1 == c2,
        ClassFilterMode::DifferentClass => c1 != c2,
    }
}

/// Compute deduplicated undirected object connections from actual centroid coordinates.
pub fn compute_connections(
    nodes: &[CentroidNode],
    params: ConnectionParams,
) -> ComputedConnections {
    let viewport_object_count = nodes.iter().filter(|n| n.in_viewport).count();
    if nodes.len() < 2
        || viewport_object_count == 0
        || !params.max_distance.is_finite()
        || params.max_distance <= 0.0
        || !params.scale_x.is_finite()
        || params.scale_x <= 0.0
        || !params.scale_y.is_finite()
        || params.scale_y <= 0.0
        || params.max_edges == 0
    {
        return ComputedConnections {
            segments: Vec::new(),
            edge_count: 0,
            viewport_object_count,
            truncated_edges: false,
            mean_distance: None,
            max_observed_distance: None,
        };
    }

    let max_dist_sq = params.max_distance * params.max_distance;
    let pts: Vec<KdPoint> = nodes
        .iter()
        .enumerate()
        .map(|(i, n)| KdPoint {
            node_idx: i,
            mx: n.x * params.scale_x,
            my: n.y * params.scale_y,
        })
        .collect();
    let tree = KdTree2D::build(pts);

    let mut raw_edges: Vec<(usize, usize, f64)> = Vec::new();
    let mut truncated_edges = false;

    match params.method {
        ConnectionMethod::KNearest => {
            let k = params.k.clamp(1, MAX_K_NEIGHBOURS);
            let mut best = Vec::with_capacity(k + 1);
            for (i, n) in nodes.iter().enumerate() {
                tree.k_nearest(
                    i,
                    n.x * params.scale_x,
                    n.y * params.scale_y,
                    k,
                    max_dist_sq,
                    nodes,
                    params.class_mode,
                    &mut best,
                );
                for &(d2, _, j) in &best {
                    if n.in_viewport || nodes[j].in_viewport {
                        let (a, b) = if i < j { (i, j) } else { (j, i) };
                        raw_edges.push((a, b, d2));
                    }
                }
            }
            raw_edges.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
            raw_edges.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
        }
        ConnectionMethod::MutualNearest => {
            let k = params.k.clamp(1, MAX_K_NEIGHBOURS);
            let mut directed: Vec<Vec<usize>> = vec![Vec::new(); nodes.len()];
            let mut best = Vec::with_capacity(k + 1);
            for (i, n) in nodes.iter().enumerate() {
                tree.k_nearest(
                    i,
                    n.x * params.scale_x,
                    n.y * params.scale_y,
                    k,
                    max_dist_sq,
                    nodes,
                    params.class_mode,
                    &mut best,
                );
                directed[i] = best.iter().map(|&(_, _, j)| j).collect();
            }
            for (i, nbrs) in directed.iter().enumerate() {
                for &j in nbrs {
                    if i < j
                        && (nodes[i].in_viewport || nodes[j].in_viewport)
                        && directed[j].contains(&i)
                    {
                        let dx = (nodes[i].x - nodes[j].x) * params.scale_x;
                        let dy = (nodes[i].y - nodes[j].y) * params.scale_y;
                        raw_edges.push((i, j, dx * dx + dy * dy));
                    }
                }
            }
        }
        ConnectionMethod::Radius => {
            // Allow collecting slightly above cap only to detect truncation cleanly without O(n^2) blowup.
            let hard_cap = params.max_edges;
            for (i, n) in nodes.iter().enumerate() {
                let hit_cap = tree.radius_pairs(
                    i,
                    n.x * params.scale_x,
                    n.y * params.scale_y,
                    max_dist_sq,
                    nodes,
                    params.class_mode,
                    &mut raw_edges,
                    hard_cap,
                );
                if hit_cap {
                    truncated_edges = true;
                    break;
                }
            }
        }
    }

    if raw_edges.len() > params.max_edges {
        raw_edges.sort_unstable_by(|a, b| {
            a.2.total_cmp(&b.2)
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.cmp(&b.1))
        });
        raw_edges.truncate(params.max_edges);
        truncated_edges = true;
    }

    let edge_count = raw_edges.len();
    let mut segments = Vec::with_capacity(edge_count * 4);
    let mut dist_sum = 0.0f64;
    let mut dist_max = 0.0f64;

    for (a, b, d2) in raw_edges {
        let na = nodes[a];
        let nb = nodes[b];
        segments.push(na.x as f32);
        segments.push(na.y as f32);
        segments.push(nb.x as f32);
        segments.push(nb.y as f32);
        let d = d2.sqrt();
        dist_sum += d;
        if d > dist_max {
            dist_max = d;
        }
    }

    let (mean_distance, max_observed_distance) = if edge_count > 0 {
        (Some(dist_sum / edge_count as f64), Some(dist_max))
    } else {
        (None, None)
    };

    ComputedConnections {
        segments,
        edge_count,
        viewport_object_count,
        truncated_edges,
        mean_distance,
        max_observed_distance,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn node(id: u32, x: f64, y: f64, class_idx: i32, in_viewport: bool) -> CentroidNode {
        CentroidNode {
            id,
            x,
            y,
            class_idx,
            in_viewport,
        }
    }

    #[test]
    fn knn_respects_k_distance_limit_and_deduplicates_undirected_edges() {
        let nodes = vec![
            node(0, 0.0, 0.0, 0, true),
            node(1, 10.0, 0.0, 0, true),
            node(2, 22.0, 0.0, 0, true),
            node(3, 100.0, 0.0, 0, true), // beyond max_distance
        ];
        let res = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::KNearest,
                k: 1,
                max_distance: 15.0,
                scale_x: 1.0,
                scale_y: 1.0,
                class_mode: ClassFilterMode::All,
                max_edges: 100,
            },
        );
        // 0 <-> 1 (dist 10), 2 -> 1 (dist 12), 3 isolated. Undirected unique edges: (0,1), (1,2).
        assert_eq!(res.edge_count, 2);
        assert_eq!(res.segments.len(), 8);
        assert!(!res.truncated_edges);
        assert!((res.max_observed_distance.unwrap() - 12.0).abs() < 1e-6);
        assert!((res.mean_distance.unwrap() - 11.0).abs() < 1e-6);
    }

    #[test]
    fn mutual_nearest_drops_asymmetric_links() {
        // 0 and 1 are mutual 1-NN (dist 5). 2's 1-NN is 1 (dist 8), but 1's 1-NN is 0 (not 2).
        let nodes = vec![
            node(0, 0.0, 0.0, 0, true),
            node(1, 5.0, 0.0, 0, true),
            node(2, 13.0, 0.0, 0, true),
        ];
        let res = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::MutualNearest,
                k: 1,
                max_distance: 20.0,
                scale_x: 1.0,
                scale_y: 1.0,
                class_mode: ClassFilterMode::All,
                max_edges: 100,
            },
        );
        assert_eq!(res.edge_count, 1);
        assert_eq!(res.segments, vec![0.0, 0.0, 5.0, 0.0]);
    }

    #[test]
    fn radius_method_connects_all_pairs_and_honors_max_edges_cap() {
        let nodes = vec![
            node(0, 0.0, 0.0, 0, true),
            node(1, 3.0, 0.0, 0, true),
            node(2, 0.0, 4.0, 0, true),
            node(3, 3.0, 4.0, 0, true),
        ];
        // Complete K4 has 6 edges, max diag = 5.0
        let full = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::Radius,
                k: 1,
                max_distance: 5.01,
                scale_x: 1.0,
                scale_y: 1.0,
                class_mode: ClassFilterMode::All,
                max_edges: 100,
            },
        );
        assert_eq!(full.edge_count, 6);
        assert!(!full.truncated_edges);

        let capped = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::Radius,
                k: 1,
                max_distance: 5.01,
                scale_x: 1.0,
                scale_y: 1.0,
                class_mode: ClassFilterMode::All,
                max_edges: 3,
            },
        );
        assert_eq!(capped.edge_count, 3);
        assert!(capped.truncated_edges);
    }

    #[test]
    fn class_filter_modes_and_unclassified_handling() {
        let nodes = vec![
            node(0, 0.0, 0.0, 0, true),
            node(1, 2.0, 0.0, 0, true),
            node(2, 4.0, 0.0, 1, true),
            node(3, 6.0, 0.0, -1, true),
            node(4, 7.0, 0.0, -1, true),
        ];
        let same = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::Radius,
                k: 1,
                max_distance: 10.0,
                scale_x: 1.0,
                scale_y: 1.0,
                class_mode: ClassFilterMode::SameClass,
                max_edges: 100,
            },
        );
        // Only (0, 1) share an assigned class; unclassified (-1, -1) are not grouped as same class.
        assert_eq!(same.edge_count, 1);
        assert_eq!(same.segments, vec![0.0, 0.0, 2.0, 0.0]);

        let diff = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::KNearest,
                k: 1,
                max_distance: 10.0,
                scale_x: 1.0,
                scale_y: 1.0,
                class_mode: ClassFilterMode::DifferentClass,
                max_edges: 100,
            },
        );
        // 0->2 (dist 4), 1->2 (dist 2), 2->1 (dist 2), 3->2 (dist 2), 4->2 (dist 3)
        // Unique undirected edges: (0,2), (1,2), (2,3), (2,4) = 4 edges
        assert_eq!(diff.edge_count, 4);
    }

    #[test]
    fn anisotropic_micron_calibration_and_halo_filtering() {
        // scale_x = 0.5 um/px, scale_y = 2.0 um/px
        // (0,0) -> (20,0) = 10 um (allowed); (0,0) -> (0,10) = 20 um (excluded at 15 um)
        // halo nodes (3, 4) should not produce halo-to-halo edges, while viewport->halo edge is kept.
        let nodes = vec![
            node(0, 0.0, 0.0, 0, true),
            node(1, 20.0, 0.0, 0, false),  // halo, 10 um from node 0
            node(2, 0.0, 10.0, 0, true),  // viewport, 20 um from node 0
            node(3, 200.0, 0.0, 0, false),
            node(4, 202.0, 0.0, 0, false), // halo-to-halo 1 um apart
        ];
        let res = compute_connections(
            &nodes,
            ConnectionParams {
                method: ConnectionMethod::KNearest,
                k: 2,
                max_distance: 15.0,
                scale_x: 0.5,
                scale_y: 2.0,
                class_mode: ClassFilterMode::All,
                max_edges: 100,
            },
        );
        assert_eq!(res.viewport_object_count, 2);
        assert_eq!(res.edge_count, 1);
        assert_eq!(res.segments, vec![0.0, 0.0, 20.0, 0.0]);
        assert!((res.mean_distance.unwrap() - 10.0).abs() < 1e-6);
    }
}
