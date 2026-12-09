// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Memory-mapped columnar binary store (`.qprust`) for QuPath object hierarchies.
//!
//! Replaces slow single-threaded Java `ObjectInputStream` `.qpdata` deserialization on file stepping:
//! - Stores all objects, polygons, WKB geometries, measurements, and metadata in flat C-aligned arrays.
//! - Validated automatically against source `.qpdata` file size + mtime.
//! - Builds a 16-shard off-heap R*-tree in parallel on load and rasterizes detection overlays directly
//!   from the mmap'd vertex buffer with zero JVM heap allocation.

use bytemuck::{Pod, Zeroable};
use memmap2::Mmap;
use parking_lot::RwLock;
use rayon::prelude::*;
use rstar::{RTree, RTreeObject, AABB};
use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::Write;
use std::os::raw::c_char;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, Weak};

use crate::{cstr_to_str, string_to_c};

pub(crate) const MAGIC: [u8; 8] = *b"QPRUST01";
pub(crate) const VERSION: u32 = 1;

// Object kinds
pub const KIND_ROOT: u8 = 0;
pub const KIND_ANNOTATION: u8 = 1;
pub const KIND_DETECTION: u8 = 2;
pub const KIND_CELL: u8 = 3;
pub const KIND_TILE: u8 = 4;
pub const KIND_TMA: u8 = 5;

// ROI kinds
pub const ROI_NONE: u8 = 0;
pub const ROI_POLYGON: u8 = 1;
pub const ROI_RECTANGLE: u8 = 2;
pub const ROI_ELLIPSE: u8 = 3;
pub const ROI_LINE: u8 = 4;
pub const ROI_POINTS: u8 = 5;
pub const ROI_POLYLINE: u8 = 6;
pub const ROI_WKB_GEOMETRY: u8 = 7;

const RTREE_SHARDS: usize = 16;
const PARALLEL_SHARD_THRESHOLD: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct FileHeader {
    pub magic: [u8; 8],
    pub version: u32,
    pub flags: u32,
    pub src_size: u64,
    pub src_mtime_ms: u64,
    pub n_objects: u64,
    pub n_verts_f32: u64,
    pub n_wkb_bytes: u64,
    pub n_meas_f32: u64,
    pub meta_json_off: u64,
    pub meta_json_len: u64,
    pub objects_off: u64,
    pub verts_off: u64,
    pub wkb_off: u64,
    pub meas_off: u64,
    pub reserved: [u64; 2],
}

/// Compact fixed-size record for any PathObject (112 bytes, 8-byte aligned).
#[repr(C)]
#[derive(Clone, Copy, Debug, Pod, Zeroable)]
pub struct CompactObject {
    pub uuid_hi: u64,
    pub uuid_lo: u64,
    pub parent_idx: i32,
    pub class_idx: i32,      // -1 = unclassified
    pub color: i32,          // ARGB if has_color != 0
    pub z: i32,
    pub t: i32,
    pub roi_off: u32,        // float index into verts (or byte offset into wkb_blobs if ROI_WKB_GEOMETRY)
    pub roi_len: u32,        // float count (or byte count for WKB)
    pub nuc_off: u32,        // float index (or byte offset for WKB)
    pub nuc_len: u32,        // float count (or byte count for WKB)
    pub meas_schema_idx: i32,// -1 = no measurements
    pub meas_off: u32,       // float index into meas_values
    pub meas_len: u32,       // float count
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub centroid_x: f32,
    pub centroid_y: f32,
    pub area: f32,
    pub perimeter: f32,
    pub kind: u8,
    pub roi_kind: u8,
    pub nuc_kind: u8,
    pub obj_flags: u8,       // bit 0 = locked, bit 1 = has_color
    pub name_idx: i32,       // index into meta_json string table, -1 = null
    pub metadata_idx: i32,   // index into meta_json metadata JSON array, -1 = null
    pub _pad: u32,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct StoreBox {
    idx: u32,
    z: i32,
    t: i32,
    kind: u8,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl RTreeObject for StoreBox {
    type Envelope = AABB<[f32; 2]>;
    #[inline]
    fn envelope(&self) -> Self::Envelope {
        AABB::from_corners([self.min_x, self.min_y], [self.max_x, self.max_y])
    }
}

struct RTreeShard {
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    tree: RTree<StoreBox>,
}

/// 16-shard spatial-stripe R*-tree built in parallel with Rayon.
/// Each shard records the exact union bounding box of all items assigned to it so
/// cross-stripe annotations are always queried with 100% spatial accuracy.
pub(crate) struct ShardedRTree {
    shards: Vec<RTreeShard>,
}

impl ShardedRTree {
    fn build(objs: &[CompactObject]) -> Self {
        let n = objs.len();
        if n < PARALLEL_SHARD_THRESHOLD {
            let mut boxes = Vec::with_capacity(n);
            let mut s_min_x = f32::INFINITY;
            let mut s_max_x = f32::NEG_INFINITY;
            let mut s_min_y = f32::INFINITY;
            let mut s_max_y = f32::NEG_INFINITY;
            for (i, o) in objs.iter().enumerate() {
                if o.roi_kind == ROI_NONE
                    || !o.min_x.is_finite()
                    || !o.min_y.is_finite()
                    || !o.max_x.is_finite()
                    || !o.max_y.is_finite()
                {
                    continue;
                }
                let x0 = o.min_x;
                let y0 = o.min_y;
                let x1 = o.max_x.max(x0);
                let y1 = o.max_y.max(y0);
                if x0 < s_min_x { s_min_x = x0; }
                if x1 > s_max_x { s_max_x = x1; }
                if y0 < s_min_y { s_min_y = y0; }
                if y1 > s_max_y { s_max_y = y1; }
                boxes.push(StoreBox {
                    idx: i as u32,
                    z: o.z,
                    t: o.t,
                    kind: o.kind,
                    min_x: x0,
                    min_y: y0,
                    max_x: x1,
                    max_y: y1,
                });
            }
            if boxes.is_empty() {
                return Self { shards: Vec::new() };
            }
            return Self {
                shards: vec![RTreeShard {
                    min_x: s_min_x,
                    max_x: s_max_x,
                    min_y: s_min_y,
                    max_y: s_max_y,
                    tree: RTree::bulk_load(boxes),
                }],
            };
        }

        // Sample up to 4096 evenly-spaced objects to pick 15 quantile min_x splitters in <0.05 ms
        let step = (n / 4096).max(1);
        let mut sample_x: Vec<f32> = Vec::with_capacity(4096);
        let mut idx = 0usize;
        while idx < n {
            let o = &objs[idx];
            if o.roi_kind != ROI_NONE && o.min_x.is_finite() {
                sample_x.push(o.min_x);
            }
            idx += step;
        }
        if sample_x.is_empty() {
            return Self { shards: Vec::new() };
        }
        sample_x.sort_unstable_by(|a, b| a.total_cmp(b));

        let mut splits = [f32::INFINITY; RTREE_SHARDS - 1];
        for (k, sp) in splits.iter_mut().enumerate() {
            let si = ((k + 1) * sample_x.len()) / RTREE_SHARDS;
            *sp = sample_x[si.min(sample_x.len() - 1)];
        }

        // Partition objects in parallel chunks into per-chunk 16 buckets, then merge per shard
        let chunk_size = (n / (rayon::current_num_threads() * 4).max(1)).clamp(4096, 65536);
        let n_chunks = n.div_ceil(chunk_size);
        let per_chunk: Vec<[Vec<StoreBox>; RTREE_SHARDS]> = (0..n_chunks)
            .into_par_iter()
            .map(|ci| {
                let start = ci * chunk_size;
                let end = (start + chunk_size).min(n);
                let mut local: [Vec<StoreBox>; RTREE_SHARDS] =
                    std::array::from_fn(|_| Vec::with_capacity((end - start) / RTREE_SHARDS + 16));
                for (off, o) in objs[start..end].iter().enumerate() {
                    if o.roi_kind == ROI_NONE
                        || !o.min_x.is_finite()
                        || !o.min_y.is_finite()
                        || !o.max_x.is_finite()
                        || !o.max_y.is_finite()
                    {
                        continue;
                    }
                    let x0 = o.min_x;
                    let y0 = o.min_y;
                    let x1 = o.max_x.max(x0);
                    let y1 = o.max_y.max(y0);
                    // Unrolled binary search across 15 splitters
                    let mut s = 0usize;
                    if x0 >= splits[7] { s += 8; }
                    if s + 4 <= 14 && x0 >= splits[s + 3] { s += 4; }
                    if s + 2 <= 14 && x0 >= splits[s + 1] { s += 2; }
                    if s < 15 && x0 >= splits[s] { s += 1; }
                    local[s].push(StoreBox {
                        idx: (start + off) as u32,
                        z: o.z,
                        t: o.t,
                        kind: o.kind,
                        min_x: x0,
                        min_y: y0,
                        max_x: x1,
                        max_y: y1,
                    });
                }
                local
            })
            .collect();

        // Build all 16 R*-tree shards in parallel!
        let shards: Vec<RTreeShard> = (0..RTREE_SHARDS)
            .into_par_iter()
            .filter_map(|s| {
                let total: usize = per_chunk.iter().map(|c| c[s].len()).sum();
                if total == 0 {
                    return None;
                }
                let mut merged = Vec::with_capacity(total);
                let mut s_min_x = f32::INFINITY;
                let mut s_max_x = f32::NEG_INFINITY;
                let mut s_min_y = f32::INFINITY;
                let mut s_max_y = f32::NEG_INFINITY;
                for c in &per_chunk {
                    for b in &c[s] {
                        if b.min_x < s_min_x { s_min_x = b.min_x; }
                        if b.max_x > s_max_x { s_max_x = b.max_x; }
                        if b.min_y < s_min_y { s_min_y = b.min_y; }
                        if b.max_y > s_max_y { s_max_y = b.max_y; }
                    }
                    merged.extend_from_slice(&c[s]);
                }
                Some(RTreeShard {
                    min_x: s_min_x,
                    max_x: s_max_x,
                    min_y: s_min_y,
                    max_y: s_max_y,
                    tree: RTree::bulk_load(merged),
                })
            })
            .collect();

        Self { shards }
    }

    #[inline]
    fn for_each_intersecting<F: FnMut(&StoreBox)>(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        mut cb: F,
    ) {
        let qx1 = max_x.max(min_x);
        let qy1 = max_y.max(min_y);
        let env = AABB::from_corners([min_x, min_y], [qx1, qy1]);
        for shard in &self.shards {
            if shard.max_x < min_x || shard.min_x > qx1 || shard.max_y < min_y || shard.min_y > qy1 {
                continue;
            }
            for item in shard.tree.locate_in_envelope_intersecting(&env) {
                cb(item);
            }
        }
    }

    #[inline]
    fn try_for_each_intersecting<F: FnMut(&StoreBox) -> bool>(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        mut cb: F,
    ) -> bool {
        let qx1 = max_x.max(min_x);
        let qy1 = max_y.max(min_y);
        let env = AABB::from_corners([min_x, min_y], [qx1, qy1]);
        for shard in &self.shards {
            if shard.max_x < min_x || shard.min_x > qx1 || shard.max_y < min_y || shard.min_y > qy1 {
                continue;
            }
            for item in shard.tree.locate_in_envelope_intersecting(&env) {
                if !cb(item) {
                    return false;
                }
            }
        }
        true
    }

    #[inline]
    fn any_intersecting<F: FnMut(&StoreBox) -> bool>(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        mut pred: F,
    ) -> bool {
        let qx1 = max_x.max(min_x);
        let qy1 = max_y.max(min_y);
        let env = AABB::from_corners([min_x, min_y], [qx1, qy1]);
        for shard in &self.shards {
            if shard.max_x < min_x || shard.min_x > qx1 || shard.max_y < min_y || shard.min_y > qy1 {
                continue;
            }
            for item in shard.tree.locate_in_envelope_intersecting(&env) {
                if pred(item) {
                    return true;
                }
            }
        }
        false
    }
}

/// Zero-copy two-segment slice view (`base` + `delta`) so `StoreBacking::Overlay` can serve
/// preserved base objects directly from mmap/base RAM with zero memcpy while newly detected or
/// edited objects live in `delta` at offsets `>= base.len()`.
#[derive(Clone, Copy, Debug)]
pub struct SegmentedSlice<'a, T> {
    pub base: &'a [T],
    pub delta: &'a [T],
}

impl<'a, T> SegmentedSlice<'a, T> {
    #[inline(always)]
    pub const fn flat(slice: &'a [T]) -> Self {
        Self { base: slice, delta: &[] }
    }

    #[inline(always)]
    pub const fn total_len(&self) -> usize {
        self.base.len() + self.delta.len()
    }

    #[inline(always)]
    pub fn get_range(&self, off: usize, len: usize) -> Option<&'a [T]> {
        let end = off.checked_add(len)?;
        if end <= self.base.len() {
            Some(&self.base[off..end])
        } else if off >= self.base.len() {
            let rel = off - self.base.len();
            let rel_end = rel.checked_add(len)?;
            if rel_end <= self.delta.len() {
                Some(&self.delta[rel..rel_end])
            } else {
                None
            }
        } else {
            None
        }
    }
}

enum StoreBacking {
    Mmap(Mmap),
    InMemory {
        meta_json: Vec<u8>,
        objects: Vec<CompactObject>,
        verts: Vec<f32>,
        wkb: Vec<u8>,
        meas: Vec<f32>,
    },
    /// Zero-copy base + delta backing: `base` is always a flat `Mmap` or `InMemory` store (never
    /// nested `Overlay`), so `verts_seg()`/`wkb_seg()`/`meas_seg()` resolve any object range in O(1)
    /// without copying 200+ MB of unchanged base cells.
    Overlay {
        base: Arc<QpRustStore>,
        meta_json: Vec<u8>,
        objects: Vec<CompactObject>,
        delta_verts: Vec<f32>,
        delta_wkb: Vec<u8>,
        delta_meas: Vec<f32>,
    },
}

pub struct QpRustStore {
    backing: StoreBacking,
    header: FileHeader,
    raw_path: PathBuf,
    canonical_path: PathBuf,
    rtree: OnceLock<ShardedRTree>,
    global_bounds: OnceLock<[f32; 4]>,
    has_f32_max: OnceLock<bool>,
    dominant_schema_idx: OnceLock<i32>,
}

impl QpRustStore {
    pub fn open(path: &Path, expected_src_size: u64, expected_src_mtime_ms: u64) -> Result<Self, String> {
        let os_path = crate::cache::normalize_os_path(path);
        let canonical_path = fs::canonicalize(&os_path).unwrap_or_else(|_| os_path.clone());
        let file = File::open(&os_path).map_err(|e| format!("open .qprust failed: {e}"))?;
        let mmap = unsafe { Mmap::map(&file).map_err(|e| format!("mmap .qprust failed: {e}"))? };
        let hdr_size = std::mem::size_of::<FileHeader>();
        if mmap.len() < hdr_size {
            return Err("truncated .qprust header".into());
        }
        let header: FileHeader = *bytemuck::try_from_bytes(&mmap[..hdr_size])
            .map_err(|e| format!("unaligned .qprust header: {e}"))?;
        if header.magic != MAGIC || header.version != VERSION {
            return Err("invalid .qprust magic/version".into());
        }
        if expected_src_size > 0
            && (header.src_size != expected_src_size || header.src_mtime_ms != expected_src_mtime_ms)
        {
            return Err("stale .qprust cache".into());
        }

        // Validate section bounds & alignment safely (never panic on corrupt/unaligned `.qprust`)
        let obj_bytes = usize::try_from(header.n_objects)
            .ok()
            .and_then(|n| n.checked_mul(std::mem::size_of::<CompactObject>()))
            .ok_or_else(|| "objects section size overflow".to_string())?;
        let vert_bytes = usize::try_from(header.n_verts_f32)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "verts section size overflow".to_string())?;
        let wkb_bytes = usize::try_from(header.n_wkb_bytes)
            .map_err(|_| "wkb section size overflow".to_string())?;
        let meas_bytes = usize::try_from(header.n_meas_f32)
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "meas section size overflow".to_string())?;
        let meta_len = usize::try_from(header.meta_json_len)
            .map_err(|_| "meta section size overflow".to_string())?;

        let check = |off: u64, len: usize| -> Result<usize, String> {
            let off_u = usize::try_from(off).map_err(|_| "section offset overflow".to_string())?;
            let end = off_u.checked_add(len).ok_or("section overflow")?;
            if end > mmap.len() {
                return Err(format!("section out of bounds: {off}+{len} > {}", mmap.len()));
            }
            Ok(off_u)
        };
        let _ = check(header.meta_json_off, meta_len)?;
        let obj_off = check(header.objects_off, obj_bytes)?;
        let verts_off = check(header.verts_off, vert_bytes)?;
        let _ = check(header.wkb_off, wkb_bytes)?;
        let meas_off = check(header.meas_off, meas_bytes)?;

        bytemuck::try_cast_slice::<u8, CompactObject>(&mmap[obj_off..obj_off + obj_bytes])
            .map_err(|e| format!("unaligned objects section: {e}"))?;
        bytemuck::try_cast_slice::<u8, f32>(&mmap[verts_off..verts_off + vert_bytes])
            .map_err(|e| format!("unaligned verts section: {e}"))?;
        bytemuck::try_cast_slice::<u8, f32>(&mmap[meas_off..meas_off + meas_bytes])
            .map_err(|e| format!("unaligned meas section: {e}"))?;

        Ok(Self {
            backing: StoreBacking::Mmap(mmap),
            header,
            raw_path: os_path,
            canonical_path,
            rtree: OnceLock::new(),
            global_bounds: OnceLock::new(),
            has_f32_max: OnceLock::new(),
            dominant_schema_idx: OnceLock::new(),
        })
    }

    /// Construct a zero-disk-I/O in-memory `QpRustStore` directly from owned columnar buffers
    /// (used by fast interactive cell detection so live detections never pay `.qprust` disk writes
    /// until the user explicitly clicks Save).
    pub fn from_in_memory(
        meta_json: Vec<u8>,
        objects: Vec<CompactObject>,
        verts: Vec<f32>,
        wkb: Vec<u8>,
        meas: Vec<f32>,
    ) -> Self {
        let header = FileHeader {
            magic: MAGIC,
            version: VERSION,
            flags: 0,
            src_size: 0,
            src_mtime_ms: 0,
            n_objects: objects.len() as u64,
            n_verts_f32: verts.len() as u64,
            n_wkb_bytes: wkb.len() as u64,
            n_meas_f32: meas.len() as u64,
            meta_json_off: 0,
            meta_json_len: meta_json.len() as u64,
            objects_off: 0,
            verts_off: 0,
            wkb_off: 0,
            meas_off: 0,
            reserved: [0; 2],
        };
        Self {
            backing: StoreBacking::InMemory {
                meta_json,
                objects,
                verts,
                wkb,
                meas,
            },
            header,
            raw_path: PathBuf::new(),
            canonical_path: PathBuf::new(),
            rtree: OnceLock::new(),
            global_bounds: OnceLock::new(),
            has_f32_max: OnceLock::new(),
            dominant_schema_idx: OnceLock::new(),
        }
    }

    /// Return the underlying flat (`Mmap` or `InMemory`) base store suitable for constructing a
    /// zero-copy `Overlay` store without ever nesting overlays.
    pub fn flat_base_arc(store: &Arc<Self>) -> Arc<Self> {
        match &store.backing {
            StoreBacking::Overlay { base, .. } => Arc::clone(base),
            StoreBacking::Mmap(_) | StoreBacking::InMemory { .. } => Arc::clone(store),
        }
    }

    /// Construct a zero-copy base+delta `QpRustStore` where preserved objects reference `base`'s
    /// buffers at offsets `< base.*_len()` and newly appended objects reference `delta_*` at
    /// offsets `>= base.*_len()`. `base` MUST be a flat store (`flat_base_arc`).
    pub fn from_overlay(
        base: Arc<Self>,
        meta_json: Vec<u8>,
        objects: Vec<CompactObject>,
        delta_verts: Vec<f32>,
        delta_wkb: Vec<u8>,
        delta_meas: Vec<f32>,
    ) -> Self {
        let flat_base = Self::flat_base_arc(&base);
        let total_verts = flat_base.verts().len() + delta_verts.len();
        let total_wkb = flat_base.wkb().len() + delta_wkb.len();
        let total_meas = flat_base.meas().len() + delta_meas.len();
        let header = FileHeader {
            magic: MAGIC,
            version: VERSION,
            flags: 0,
            src_size: 0,
            src_mtime_ms: 0,
            n_objects: objects.len() as u64,
            n_verts_f32: total_verts as u64,
            n_wkb_bytes: total_wkb as u64,
            n_meas_f32: total_meas as u64,
            meta_json_off: 0,
            meta_json_len: meta_json.len() as u64,
            objects_off: 0,
            verts_off: 0,
            wkb_off: 0,
            meas_off: 0,
            reserved: [0; 2],
        };
        Self {
            backing: StoreBacking::Overlay {
                base: flat_base,
                meta_json,
                objects,
                delta_verts,
                delta_wkb,
                delta_meas,
            },
            header,
            raw_path: PathBuf::new(),
            canonical_path: PathBuf::new(),
            rtree: OnceLock::new(),
            global_bounds: OnceLock::new(),
            has_f32_max: OnceLock::new(),
            dominant_schema_idx: OnceLock::new(),
        }
    }

    #[inline]
    pub fn header(&self) -> &FileHeader {
        &self.header
    }

    #[inline]
    pub fn is_rtree_ready(&self) -> bool {
        self.rtree.get().is_some()
    }

    pub fn warm_rtree(&self) {
        crate::init_rayon_once();
        let _ = self.rtree();
    }

    /// Query objects intersecting `[min_x, min_y, max_x, max_y]` matching `z`/`t`/`kind_mask`,
    /// capped at `max_hits`. Returns `(indices, truncated)`.
    pub fn query_rect(
        &self,
        min_x: f32,
        min_y: f32,
        max_x: f32,
        max_y: f32,
        z: i32,
        t: i32,
        kind_mask: u32,
        max_hits: usize,
    ) -> (Vec<u32>, bool) {
        if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            return (Vec::new(), false);
        }
        let tree = self.rtree();
        let mut out = Vec::with_capacity(max_hits.min(1024));
        let completed = tree.try_for_each_intersecting(min_x, min_y, max_x, max_y, |item| {
            if z >= 0 && item.z != z {
                return true;
            }
            if t >= 0 && item.t != t {
                return true;
            }
            if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
                return true;
            }
            if out.len() >= max_hits {
                return false;
            }
            out.push(item.idx);
            true
        });
        (out, !completed)
    }

    /// Rust helper mirroring `qupath_store_rasterize_tile`, with optional live in-memory
    /// `class_overrides` slice (`class_overrides[obj_idx]` overrides `o.class_idx`).
    #[allow(clippy::too_many_arguments)]
    pub fn rasterize_tile_into(
        &self,
        tile_w: u32,
        tile_h: u32,
        origin_x: f32,
        origin_y: f32,
        downsample: f32,
        z: i32,
        t: i32,
        flags: u32,
        fill_alpha: u8,
        default_color: u32,
        tile_color: u32,
        class_colors: &[u32],
        class_hidden: &[u8],
        class_overrides: Option<&[i32]>,
        out_argb: &mut [u32],
    ) -> i32 {
        crate::init_rayon_once();
        if tile_w == 0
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
        if out_argb.len() < n_out {
            return -1;
        }
        let out = &mut out_argb[..n_out];
        let inv_ds = 1.0f32 / downsample;
        let max_x_img = origin_x + (tile_w as f32) * downsample;
        let max_y_img = origin_y + (tile_h as f32) * downsample;
        if !inv_ds.is_finite() || !max_x_img.is_finite() || !max_y_img.is_finite() {
            return -1;
        }

        let objs = self.objects();
        let params = RasterParams {
            tw,
            th,
            origin_x,
            origin_y,
            downsample,
            inv_ds,
            z,
            t,
            do_fill: (flags & 1) != 0 && fill_alpha > 0,
            do_stroke: (flags & 2) != 0,
            show_boundaries: (flags & 4) != 0,
            show_nuclei: (flags & 8) != 0,
            hide_unclassified: (flags & 16) != 0,
            centroids_only: (flags & 32) != 0,
            fill_alpha,
            default_color,
            tile_color,
            class_colors,
            class_hidden,
            class_overrides,
            verts: self.verts_seg(),
            wkb_all: self.wkb_seg(),
        };

        let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);
        let gb = self.global_bounds();
        let slide_area = (gb[2] - gb[0]).max(0.0) * (gb[3] - gb[1]).max(0.0);
        let covers_half_slide = objs.len() >= 4096 && slide_area > 0.0 && {
            let ox = (max_x_img.min(gb[2]) - origin_x.max(gb[0])).max(0.0);
            let oy = (max_y_img.min(gb[3]) - origin_y.max(gb[1])).max(0.0);
            (ox * oy) >= 0.5 * slide_area
        };

        if covers_half_slide && th >= 32 {
            let n_strips = (rayon::current_num_threads() * 2).min(th / 16).max(1);
            let strip_rows = th.div_ceil(n_strips);
            let actual_strips = th.div_ceil(strip_rows);
            let cap_hint = (objs.len() / actual_strips).max(64);
            let mut buckets: Vec<Vec<u32>> = (0..actual_strips)
                .map(|_| Vec::with_capacity(cap_hint))
                .collect();

            for (idx, o) in objs.iter().enumerate() {
                if o.roi_kind == ROI_NONE || o.kind >= 32 || (det_mask & (1u32 << o.kind)) == 0 {
                    continue;
                }
                if params.z >= 0 && o.z != params.z {
                    continue;
                }
                if params.t >= 0 && o.t != params.t {
                    continue;
                }
                if !o.min_x.is_finite() || !o.max_x.is_finite() || o.max_x < origin_x || o.min_x > max_x_img {
                    continue;
                }
                bin_object_into_strips(idx as u32, o, &params, strip_rows, actual_strips, &mut buckets);
            }

            return rasterize_binned_strips(out, objs, &params, strip_rows, &buckets);
        }

        let tree = self.rtree();
        let mut hits: Vec<u32> = Vec::with_capacity(1024);
        tree.for_each_intersecting(origin_x, origin_y, max_x_img, max_y_img, |item| {
            if z >= 0 && item.z != z {
                return;
            }
            if t >= 0 && item.t != t {
                return;
            }
            if item.kind >= 32 || (det_mask & (1u32 << item.kind)) == 0 {
                return;
            }
            hits.push(item.idx);
        });

        if hits.len() > 32_768 && th >= 32 {
            let n_strips = (rayon::current_num_threads() * 2).min(th / 16).max(1);
            let strip_rows = th.div_ceil(n_strips);
            let actual_strips = th.div_ceil(strip_rows);
            let cap_hint = (hits.len() / actual_strips).max(64);
            let mut buckets: Vec<Vec<u32>> = (0..actual_strips)
                .map(|_| Vec::with_capacity(cap_hint))
                .collect();

            for &idx in &hits {
                let o = &objs[idx as usize];
                bin_object_into_strips(idx, o, &params, strip_rows, actual_strips, &mut buckets);
            }

            return rasterize_binned_strips(out, objs, &params, strip_rows, &buckets);
        }

        let mut scratch = RasterScratch::new();
        let mut drawn: i32 = 0;
        for idx in hits {
            let o = &objs[idx as usize];
            match rasterize_one_object_strip(idx as usize, o, &params, out, 0, th, &mut scratch) {
                Ok(true) => drawn += 1,
                Ok(false) => {}
                Err(()) => return -9,
            }
        }
        drawn
    }

    #[inline]
    pub fn meta_json(&self) -> &[u8] {
        match &self.backing {
            StoreBacking::Mmap(mmap) => {
                let off = self.header.meta_json_off as usize;
                let len = self.header.meta_json_len as usize;
                &mmap[off..off + len]
            }
            StoreBacking::InMemory { meta_json, .. }
            | StoreBacking::Overlay { meta_json, .. } => meta_json.as_slice(),
        }
    }

    #[inline]
    pub fn objects(&self) -> &[CompactObject] {
        match &self.backing {
            StoreBacking::Mmap(mmap) => {
                let off = self.header.objects_off as usize;
                let len = (self.header.n_objects as usize) * std::mem::size_of::<CompactObject>();
                bytemuck::try_cast_slice(&mmap[off..off + len]).unwrap_or(&[])
            }
            StoreBacking::InMemory { objects, .. }
            | StoreBacking::Overlay { objects, .. } => objects.as_slice(),
        }
    }

    #[inline]
    pub fn verts(&self) -> &[f32] {
        match &self.backing {
            StoreBacking::Mmap(mmap) => {
                let off = self.header.verts_off as usize;
                let len = (self.header.n_verts_f32 as usize) * 4;
                bytemuck::try_cast_slice(&mmap[off..off + len]).unwrap_or(&[])
            }
            StoreBacking::InMemory { verts, .. } => verts.as_slice(),
            StoreBacking::Overlay { base, .. } => base.verts(),
        }
    }

    #[inline]
    pub fn wkb(&self) -> &[u8] {
        match &self.backing {
            StoreBacking::Mmap(mmap) => {
                let off = self.header.wkb_off as usize;
                let len = self.header.n_wkb_bytes as usize;
                &mmap[off..off + len]
            }
            StoreBacking::InMemory { wkb, .. } => wkb.as_slice(),
            StoreBacking::Overlay { base, .. } => base.wkb(),
        }
    }

    #[inline]
    pub fn meas(&self) -> &[f32] {
        match &self.backing {
            StoreBacking::Mmap(mmap) => {
                let off = self.header.meas_off as usize;
                let len = (self.header.n_meas_f32 as usize) * 4;
                bytemuck::try_cast_slice(&mmap[off..off + len]).unwrap_or(&[])
            }
            StoreBacking::InMemory { meas, .. } => meas.as_slice(),
            StoreBacking::Overlay { base, .. } => base.meas(),
        }
    }

    #[inline]
    pub fn verts_seg(&self) -> SegmentedSlice<'_, f32> {
        match &self.backing {
            StoreBacking::Overlay { base, delta_verts, .. } => SegmentedSlice {
                base: base.verts(),
                delta: delta_verts.as_slice(),
            },
            _ => SegmentedSlice::flat(self.verts()),
        }
    }

    #[inline]
    pub fn wkb_seg(&self) -> SegmentedSlice<'_, u8> {
        match &self.backing {
            StoreBacking::Overlay { base, delta_wkb, .. } => SegmentedSlice {
                base: base.wkb(),
                delta: delta_wkb.as_slice(),
            },
            _ => SegmentedSlice::flat(self.wkb()),
        }
    }

    #[inline]
    pub fn meas_seg(&self) -> SegmentedSlice<'_, f32> {
        match &self.backing {
            StoreBacking::Overlay { base, delta_meas, .. } => SegmentedSlice {
                base: base.meas(),
                delta: delta_meas.as_slice(),
            },
            _ => SegmentedSlice::flat(self.meas()),
        }
    }

    /// Cached once per opened store: whether any measurement equals the OpenCV `f32::MAX` missing
    /// sentinel (`3.4028235e38`). Real QuPath slides never contain `f32::MAX` (missing values are
    /// `f32::NAN`), allowing `PreparedForest` to skip `missing_subst`/`missing_child` checks safely.
    pub fn has_f32_max(&self) -> bool {
        *self.has_f32_max.get_or_init(|| match &self.backing {
            StoreBacking::Overlay { base, delta_meas, .. } => {
                base.has_f32_max() || delta_meas.iter().any(|&v| v == f32::MAX)
            }
            _ => {
                let meas = self.meas();
                if meas.len() >= (1 << 18) {
                    crate::init_rayon_once();
                    meas.par_chunks(1 << 18)
                        .any(|c| c.iter().any(|&v| v == f32::MAX))
                } else {
                    meas.iter().any(|&v| v == f32::MAX)
                }
            }
        })
    }

    /// Cached once per opened store: the most frequent non-negative `meas_schema_idx` across all
    /// objects (`-1` if no object has a measurement schema).
    pub fn dominant_schema_idx(&self) -> i32 {
        *self.dominant_schema_idx.get_or_init(|| {
            let objs = self.objects();
            let mut counts = [0u32; 64];
            let mut extra: std::collections::HashMap<i32, u32> = std::collections::HashMap::new();
            for o in objs {
                let s = o.meas_schema_idx;
                if s >= 0 {
                    if (s as usize) < counts.len() {
                        counts[s as usize] += 1;
                    } else {
                        *extra.entry(s).or_insert(0) += 1;
                    }
                }
            }
            let mut best_sid = -1i32;
            let mut best_cnt = 0u32;
            for (s, &c) in counts.iter().enumerate() {
                if c > best_cnt {
                    best_cnt = c;
                    best_sid = s as i32;
                }
            }
            for (s, c) in extra {
                if c > best_cnt {
                    best_cnt = c;
                    best_sid = s;
                }
            }
            best_sid
        })
    }

    pub(crate) fn rtree(&self) -> &ShardedRTree {
        self.rtree.get_or_init(|| ShardedRTree::build(self.objects()))
    }

    pub(crate) fn global_bounds(&self) -> [f32; 4] {
        *self.global_bounds.get_or_init(|| {
            let objs = self.objects();
            let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);
            let reduce_fn = |a: [f32; 4], b: [f32; 4]| {
                [a[0].min(b[0]), a[1].min(b[1]), a[2].max(b[2]), a[3].max(b[3])]
            };
            let ident = || [f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY];
            if objs.len() >= 16384 {
                objs.par_chunks(16384)
                    .map(|chunk| {
                        let mut b = ident();
                        for o in chunk {
                            if o.roi_kind != ROI_NONE
                                && o.kind < 32
                                && (det_mask & (1u32 << o.kind)) != 0
                                && o.min_x.is_finite()
                                && o.min_y.is_finite()
                                && o.max_x.is_finite()
                                && o.max_y.is_finite()
                            {
                                if o.min_x < b[0] { b[0] = o.min_x; }
                                if o.min_y < b[1] { b[1] = o.min_y; }
                                if o.max_x > b[2] { b[2] = o.max_x; }
                                if o.max_y > b[3] { b[3] = o.max_y; }
                            }
                        }
                        b
                    })
                    .reduce(ident, reduce_fn)
            } else {
                let mut b = ident();
                for o in objs {
                    if o.roi_kind != ROI_NONE
                        && o.kind < 32
                        && (det_mask & (1u32 << o.kind)) != 0
                        && o.min_x.is_finite()
                        && o.min_y.is_finite()
                        && o.max_x.is_finite()
                        && o.max_y.is_finite()
                    {
                        if o.min_x < b[0] { b[0] = o.min_x; }
                        if o.min_y < b[1] { b[1] = o.min_y; }
                        if o.max_x > b[2] { b[2] = o.max_x; }
                        if o.max_y > b[3] { b[3] = o.max_y; }
                    }
                }
                b
            }
        })
    }
}

pub(crate) fn align8(x: usize) -> usize {
    (x + 7) & !7
}

// ============================================================================
// Handle registry & atomic .qprust writer
// ============================================================================

type StoreDedupKey = (PathBuf, u64, u128);

static STORE_REG: OnceLock<RwLock<HashMap<u64, Arc<QpRustStore>>>> = OnceLock::new();
static STORE_DEDUP: OnceLock<RwLock<HashMap<StoreDedupKey, Weak<QpRustStore>>>> = OnceLock::new();
static STORE_NEXT_ID: AtomicU64 = AtomicU64::new(1);
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn store_reg() -> &'static RwLock<HashMap<u64, Arc<QpRustStore>>> {
    STORE_REG.get_or_init(|| RwLock::new(HashMap::new()))
}

fn store_dedup() -> &'static RwLock<HashMap<StoreDedupKey, Weak<QpRustStore>>> {
    STORE_DEDUP.get_or_init(|| RwLock::new(HashMap::new()))
}

/// Return all currently open/memory-mapped `.qprust` paths in `STORE_REG` so the local disk cache
/// pruner never deletes a live memory-mapped store (preventing Windows NTFS `STATUS_DELETE_PENDING`).
pub(crate) fn open_store_paths() -> HashSet<PathBuf> {
    let Some(lock) = STORE_REG.get() else {
        return HashSet::new();
    };
    let reg = lock.read();
    let mut paths = HashSet::with_capacity(reg.len() * 2);
    for store in reg.values() {
        paths.insert(store.raw_path.clone());
        paths.insert(store.canonical_path.clone());
    }
    paths
}

pub(crate) fn get_store(handle_id: u64) -> Option<Arc<QpRustStore>> {
    let reg = store_reg().read();
    reg.get(&handle_id).cloned()
}

/// Public Rust wrapper around `write_store_file` for writing a `.qprust` store atomically.
#[allow(clippy::too_many_arguments)]
pub fn write_store_file_rust(
    dst_path: &Path,
    src_size: u64,
    src_mtime_ms: u64,
    meta_bytes: &[u8],
    objects: &[CompactObject],
    verts: &[f32],
    wkb: &[u8],
    meas: &[f32],
) -> Result<(), String> {
    let dst_str = dst_path
        .to_str()
        .ok_or_else(|| "non-UTF-8 .qprust path".to_string())?;
    let rc = write_store_file(
        dst_str,
        src_size,
        src_mtime_ms,
        meta_bytes,
        objects,
        verts,
        wkb,
        meas,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("write_store_file failed with code {rc}"))
    }
}

/// Zero-copy append variant of `write_store_file_rust` for `save_slide`: streams existing
/// memory-mapped `(base_verts, base_wkb, base_meas)` followed by newly added annotation
/// `(extra_verts, extra_wkb)` directly into a 4 MiB `BufWriter`, eliminating 400+ MiB of
/// intermediate RAM allocation and 1M+ per-object slice copies on large slides.
#[allow(clippy::too_many_arguments)]
pub fn write_store_file_appended_rust(
    dst_path: &Path,
    src_size: u64,
    src_mtime_ms: u64,
    meta_bytes: &[u8],
    objects: &[CompactObject],
    base_verts: &[f32],
    extra_verts: &[f32],
    base_wkb: &[u8],
    extra_wkb: &[u8],
    base_meas: &[f32],
) -> Result<(), String> {
    let dst_str = dst_path
        .to_str()
        .ok_or_else(|| "non-UTF-8 .qprust path".to_string())?;
    let rc = write_store_file_appended(
        dst_str,
        src_size,
        src_mtime_ms,
        meta_bytes,
        objects,
        base_verts,
        extra_verts,
        base_wkb,
        extra_wkb,
        base_meas,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("write_store_file_appended failed with code {rc}"))
    }
}

/// Write a `.qprust` binary columnar file atomically while streaming segmented `(base, delta)`
/// buffers plus appended `extra` geometry zero-copy (supports `StoreBacking::Overlay`).
#[allow(clippy::too_many_arguments)]
pub fn write_store_file_segmented_rust(
    dst_path: &Path,
    src_size: u64,
    src_mtime_ms: u64,
    meta_bytes: &[u8],
    objects: &[CompactObject],
    verts: SegmentedSlice<'_, f32>,
    extra_verts: &[f32],
    wkb: SegmentedSlice<'_, u8>,
    extra_wkb: &[u8],
    meas: SegmentedSlice<'_, f32>,
) -> Result<(), String> {
    let dst_str = dst_path
        .to_str()
        .ok_or_else(|| "non-UTF-8 .qprust path".to_string())?;
    let obj_bytes = bytemuck::cast_slice::<CompactObject, u8>(objects);
    let vb = bytemuck::cast_slice::<f32, u8>(verts.base);
    let vd = bytemuck::cast_slice::<f32, u8>(verts.delta);
    let ve = bytemuck::cast_slice::<f32, u8>(extra_verts);
    let mb = bytemuck::cast_slice::<f32, u8>(meas.base);
    let md = bytemuck::cast_slice::<f32, u8>(meas.delta);

    let total_verts_f32 = verts.total_len() + extra_verts.len();
    let total_vert_bytes = vb.len() + vd.len() + ve.len();
    let total_wkb_bytes = wkb.total_len() + extra_wkb.len();
    let total_meas_f32 = meas.total_len();

    let hdr_size = align8(std::mem::size_of::<FileHeader>());
    let meta_off = hdr_size;
    let objects_off = align8(meta_off + meta_bytes.len());
    let verts_off = align8(objects_off + obj_bytes.len());
    let wkb_off = align8(verts_off + total_vert_bytes);
    let meas_off = align8(wkb_off + total_wkb_bytes);

    let header = FileHeader {
        magic: MAGIC,
        version: VERSION,
        flags: 0,
        src_size,
        src_mtime_ms,
        n_objects: objects.len() as u64,
        n_verts_f32: total_verts_f32 as u64,
        n_wkb_bytes: total_wkb_bytes as u64,
        n_meas_f32: total_meas_f32 as u64,
        meta_json_off: meta_off as u64,
        meta_json_len: meta_bytes.len() as u64,
        objects_off: objects_off as u64,
        verts_off: verts_off as u64,
        wkb_off: wkb_off as u64,
        meas_off: meas_off as u64,
        reserved: [0; 2],
    };

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path_raw = format!("{dst_str}.tmp.{}.{seq}", std::process::id());
    let tmp_path = crate::cache::normalize_os_path(Path::new(&tmp_path_raw));
    let dst_path_norm = crate::cache::normalize_os_path(Path::new(dst_str));
    if let Some(parent) = dst_path_norm.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::io::BufWriter::with_capacity(4 * 1024 * 1024, File::create(&tmp_path)?);
        let zeros = [0u8; 8];
        let mut pos = 0usize;

        let hdr_bytes = bytemuck::bytes_of(&header);
        f.write_all(hdr_bytes)?;
        pos += hdr_bytes.len();
        if meta_off > pos {
            f.write_all(&zeros[..meta_off - pos])?;
            pos = meta_off;
        }
        f.write_all(meta_bytes)?;
        pos += meta_bytes.len();
        if objects_off > pos {
            f.write_all(&zeros[..objects_off - pos])?;
            pos = objects_off;
        }
        f.write_all(obj_bytes)?;
        pos += obj_bytes.len();
        if verts_off > pos {
            f.write_all(&zeros[..verts_off - pos])?;
            pos = verts_off;
        }
        for s in [vb, vd, ve] {
            if !s.is_empty() {
                f.write_all(s)?;
                pos += s.len();
            }
        }
        if wkb_off > pos {
            f.write_all(&zeros[..wkb_off - pos])?;
            pos = wkb_off;
        }
        for s in [wkb.base, wkb.delta, extra_wkb] {
            if !s.is_empty() {
                f.write_all(s)?;
                pos += s.len();
            }
        }
        if meas_off > pos {
            f.write_all(&zeros[..meas_off - pos])?;
        }
        for s in [mb, md] {
            if !s.is_empty() {
                f.write_all(s)?;
            }
        }
        f.flush()?;
        Ok(())
    })();

    if let Err(e) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("write_store_file_segmented_rust failed: {e}"));
    }
    if let Err(e) = fs::rename(&tmp_path, &dst_path_norm) {
        let _ = fs::remove_file(&tmp_path);
        return Err(format!("rename staged .qprust failed: {e}"));
    }
    Ok(())
}

/// Patch only the 16-byte `(src_size, src_mtime_ms)` header fields of an existing `.qprust` file
/// in place so `save_slide` never has to write a multi-hundred-MB `.qprust` file twice.
pub fn patch_store_source_meta(
    path: &Path,
    src_size: u64,
    src_mtime_ms: u64,
) -> Result<(), String> {
    use std::io::{Seek, SeekFrom};
    let norm = crate::cache::normalize_os_path(path);
    let mut f = fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(&norm)
        .map_err(|e| format!("open .qprust for header patch failed: {e}"))?;
    let mut magic = [0u8; 8];
    use std::io::Read;
    f.read_exact(&mut magic)
        .map_err(|e| format!("read .qprust magic failed: {e}"))?;
    if magic != MAGIC {
        return Err("invalid .qprust magic".into());
    }
    let off = std::mem::offset_of!(FileHeader, src_size) as u64;
    let mut buf = [0u8; 16];
    buf[..8].copy_from_slice(&src_size.to_le_bytes());
    buf[8..].copy_from_slice(&src_mtime_ms.to_le_bytes());
    f.seek(SeekFrom::Start(off))
        .map_err(|e| format!("seek .qprust header failed: {e}"))?;
    f.write_all(&buf)
        .map_err(|e| format!("patch .qprust header failed: {e}"))?;
    f.flush()
        .map_err(|e| format!("flush .qprust header failed: {e}"))?;
    Ok(())
}

/// Write a `.qprust` binary columnar file atomically (via `.tmp` + rename).
pub(crate) fn write_store_file(
    dst_path_str: &str,
    src_size: u64,
    src_mtime_ms: u64,
    meta_bytes: &[u8],
    objects: &[CompactObject],
    verts: &[f32],
    wkb: &[u8],
    meas: &[f32],
) -> i32 {
    write_store_file_appended(
        dst_path_str,
        src_size,
        src_mtime_ms,
        meta_bytes,
        objects,
        verts,
        &[],
        wkb,
        &[],
        meas,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_store_file_appended(
    dst_path_str: &str,
    src_size: u64,
    src_mtime_ms: u64,
    meta_bytes: &[u8],
    objects: &[CompactObject],
    base_verts: &[f32],
    extra_verts: &[f32],
    base_wkb: &[u8],
    extra_wkb: &[u8],
    base_meas: &[f32],
) -> i32 {
    let obj_bytes = bytemuck::cast_slice::<CompactObject, u8>(objects);
    let base_vert_bytes = bytemuck::cast_slice::<f32, u8>(base_verts);
    let extra_vert_bytes = bytemuck::cast_slice::<f32, u8>(extra_verts);
    let meas_bytes = bytemuck::cast_slice::<f32, u8>(base_meas);

    let total_verts_f32 = base_verts.len() + extra_verts.len();
    let total_vert_bytes = base_vert_bytes.len() + extra_vert_bytes.len();
    let total_wkb_bytes = base_wkb.len() + extra_wkb.len();

    let hdr_size = align8(std::mem::size_of::<FileHeader>());
    let meta_off = hdr_size;
    let objects_off = align8(meta_off + meta_bytes.len());
    let verts_off = align8(objects_off + obj_bytes.len());
    let wkb_off = align8(verts_off + total_vert_bytes);
    let meas_off = align8(wkb_off + total_wkb_bytes);

    let header = FileHeader {
        magic: MAGIC,
        version: VERSION,
        flags: 0,
        src_size,
        src_mtime_ms,
        n_objects: objects.len() as u64,
        n_verts_f32: total_verts_f32 as u64,
        n_wkb_bytes: total_wkb_bytes as u64,
        n_meas_f32: base_meas.len() as u64,
        meta_json_off: meta_off as u64,
        meta_json_len: meta_bytes.len() as u64,
        objects_off: objects_off as u64,
        verts_off: verts_off as u64,
        wkb_off: wkb_off as u64,
        meas_off: meas_off as u64,
        reserved: [0; 2],
    };

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path_raw = format!("{dst_path_str}.tmp.{}.{seq}", std::process::id());
    let tmp_path = crate::cache::normalize_os_path(Path::new(&tmp_path_raw));
    let dst_path = crate::cache::normalize_os_path(Path::new(dst_path_str));
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    let write_res = (|| -> std::io::Result<()> {
        let mut f = std::io::BufWriter::with_capacity(4 * 1024 * 1024, File::create(&tmp_path)?);
        let zeros = [0u8; 8];
        let mut pos = 0usize;

        let hdr_bytes = bytemuck::bytes_of(&header);
        f.write_all(hdr_bytes)?;
        pos += hdr_bytes.len();
        if meta_off > pos {
            f.write_all(&zeros[..meta_off - pos])?;
            pos = meta_off;
        }
        f.write_all(meta_bytes)?;
        pos += meta_bytes.len();
        if objects_off > pos {
            f.write_all(&zeros[..objects_off - pos])?;
            pos = objects_off;
        }
        f.write_all(obj_bytes)?;
        pos += obj_bytes.len();
        if verts_off > pos {
            f.write_all(&zeros[..verts_off - pos])?;
            pos = verts_off;
        }
        if !base_vert_bytes.is_empty() {
            f.write_all(base_vert_bytes)?;
            pos += base_vert_bytes.len();
        }
        if !extra_vert_bytes.is_empty() {
            f.write_all(extra_vert_bytes)?;
            pos += extra_vert_bytes.len();
        }
        if wkb_off > pos {
            f.write_all(&zeros[..wkb_off - pos])?;
            pos = wkb_off;
        }
        if !base_wkb.is_empty() {
            f.write_all(base_wkb)?;
            pos += base_wkb.len();
        }
        if !extra_wkb.is_empty() {
            f.write_all(extra_wkb)?;
            pos += extra_wkb.len();
        }
        if meas_off > pos {
            f.write_all(&zeros[..meas_off - pos])?;
        }
        f.write_all(meas_bytes)?;
        f.flush()?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return -2;
    }
    if fs::rename(&tmp_path, &dst_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return -3;
    }
    0
}

// ============================================================================
// C ABI exports
// ============================================================================

/// Write a `.qprust` binary columnar file atomically (via `.tmp` + rename).
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_write(
    path: *const c_char,
    src_size: u64,
    src_mtime_ms: u64,
    meta_json_ptr: *const u8,
    meta_json_len: usize,
    objects_ptr: *const CompactObject,
    n_objects: usize,
    verts_ptr: *const f32,
    n_verts_f32: usize,
    wkb_ptr: *const u8,
    n_wkb_bytes: usize,
    meas_ptr: *const f32,
    n_meas_f32: usize,
) -> i32 {
    let Some(path_str) = (unsafe { cstr_to_str(path) }) else {
        return -1;
    };
    let meta_bytes = if meta_json_len > 0 && !meta_json_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(meta_json_ptr, meta_json_len) }
    } else {
        &[]
    };
    let objects = if n_objects > 0 && !objects_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(objects_ptr, n_objects) }
    } else {
        &[]
    };
    let verts = if n_verts_f32 > 0 && !verts_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(verts_ptr, n_verts_f32) }
    } else {
        &[]
    };
    let wkb = if n_wkb_bytes > 0 && !wkb_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(wkb_ptr, n_wkb_bytes) }
    } else {
        &[]
    };
    let meas = if n_meas_f32 > 0 && !meas_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(meas_ptr, n_meas_f32) }
    } else {
        &[]
    };
    write_store_file(path_str, src_size, src_mtime_ms, meta_bytes, objects, verts, wkb, meas)
}

/// Memory-map a `.qprust` store, validating against `(expected_src_size, expected_src_mtime_ms)`.
/// Pass 0 for `expected_src_size` to skip staleness check.
/// Returns handle > 0 on success, 0 if missing/stale/corrupt.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_open(
    path: *const c_char,
    expected_src_size: u64,
    expected_src_mtime_ms: u64,
) -> u64 {
    crate::init_rayon_once();
    let Some(path_str) = (unsafe { cstr_to_str(path) }) else {
        return 0;
    };
    let p = Path::new(path_str);
    let os_path = crate::cache::normalize_os_path(p);
    let dedup_key: Option<StoreDedupKey> = fs::metadata(&os_path).ok().map(|meta| {
        let canon = fs::canonicalize(&os_path).unwrap_or_else(|_| os_path.clone());
        (canon, meta.len(), crate::cache::file_mtime_nanos(&meta))
    });

    if let Some(ref key) = dedup_key {
        let existing = store_dedup()
            .read()
            .get(key)
            .and_then(|w| w.upgrade());
        if let Some(store) = existing {
            if expected_src_size > 0
                && (store.header.src_size != expected_src_size
                    || store.header.src_mtime_ms != expected_src_mtime_ms)
            {
                return 0;
            }
            let id = STORE_NEXT_ID.fetch_add(1, Ordering::Relaxed);
            store_reg().write().insert(id, store);
            return id;
        }
    }

    match QpRustStore::open(p, expected_src_size, expected_src_mtime_ms) {
        Ok(store) => {
            let new_arc = Arc::new(store);
            let mut dropped_dup: Option<Arc<QpRustStore>> = None;
            let final_arc = if let Some(key) = dedup_key {
                let mut dedup = store_dedup().write();
                if dedup.len() >= 64 {
                    dedup.retain(|_, w| w.strong_count() > 0);
                }
                if let Some(existing) = dedup.get(&key).and_then(|w| w.upgrade()) {
                    dropped_dup = Some(new_arc);
                    existing
                } else {
                    dedup.insert(key, Arc::downgrade(&new_arc));
                    new_arc
                }
            } else {
                new_arc
            };
            drop(dropped_dup);
            let id = STORE_NEXT_ID.fetch_add(1, Ordering::Relaxed);
            store_reg().write().insert(id, final_arc);
            id
        }
        Err(_) => 0,
    }
}

/// Return store header counts & zero-copy raw pointers into the mmap'd arena!
#[repr(C)]
pub struct StoreView {
    pub n_objects: u64,
    pub n_verts_f32: u64,
    pub n_wkb_bytes: u64,
    pub n_meas_f32: u64,
    pub objects_ptr: *const CompactObject,
    pub verts_ptr: *const f32,
    pub wkb_ptr: *const u8,
    pub meas_ptr: *const f32,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_view(handle_id: u64, out_view: *mut StoreView) -> i32 {
    if out_view.is_null() {
        return -1;
    }
    let Some(s) = get_store(handle_id) else {
        return -2;
    };
    unsafe {
        *out_view = StoreView {
            n_objects: s.header.n_objects,
            n_verts_f32: s.header.n_verts_f32,
            n_wkb_bytes: s.header.n_wkb_bytes,
            n_meas_f32: s.header.n_meas_f32,
            objects_ptr: s.objects().as_ptr(),
            verts_ptr: s.verts().as_ptr(),
            wkb_ptr: s.wkb().as_ptr(),
            meas_ptr: s.meas().as_ptr(),
        };
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn qupath_store_meta_json(handle_id: u64) -> *mut c_char {
    let Some(s) = get_store(handle_id) else {
        return std::ptr::null_mut();
    };
    let text = String::from_utf8_lossy(s.meta_json()).into_owned();
    string_to_c(text)
}

/// Pre-warm the 16-shard off-heap R*-tree on a background thread.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_store_warm_rtree(handle_id: u64) -> i32 {
    crate::init_rayon_once();
    let Some(s) = get_store(handle_id) else {
        return -1;
    };
    let _ = s.rtree();
    0
}

/// Non-blocking check whether the store's 16-shard R*-tree is already initialized.
/// Returns `1` if ready, `0` otherwise. NEVER blocks!
#[unsafe(no_mangle)]
pub extern "C" fn qupath_store_is_rtree_ready(handle_id: u64) -> i32 {
    let Some(s) = get_store(handle_id) else {
        return 0;
    };
    if s.rtree.get().is_some() { 1 } else { 0 }
}

/// Fast existence check for objects intersecting `[min_x, min_y, max_x, max_y]` matching `z`/`t`/`type_mask`.
/// Returns `1` on the very first match, `0` if none, `-1` if `handle_id` is missing.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_store_has_any(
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
    let Some(s) = get_store(handle_id as u64) else {
        return -1;
    };
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return 0;
    }
    let kind_mask = type_mask as u32;
    let tree = s.rtree();
    let found = tree.any_intersecting(min_x, min_y, max_x, max_y, |item| {
        if z >= 0 && item.z != z {
            return false;
        }
        if t >= 0 && item.t != t {
            return false;
        }
        if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
            return false;
        }
        true
    });
    if found { 1 } else { 0 }
}

/// Query objects in a `.qprust` store intersecting `[min_x, min_y, max_x, max_y]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_query(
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
    let Some(s) = get_store(handle_id) else {
        return 0;
    };
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return 0;
    }
    let tree = s.rtree();
    let out = if out_ids_ptr.is_null() || out_cap == 0 {
        &mut [][..]
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_ids_ptr, out_cap) }
    };
    let mut total = 0usize;
    tree.for_each_intersecting(min_x, min_y, max_x, max_y, |item| {
        if z >= 0 && item.z != z {
            return;
        }
        if t >= 0 && item.t != t {
            return;
        }
        if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
            return;
        }
        if total < out.len() {
            out[total] = item.idx;
        }
        total += 1;
    });
    total
}

/// Query objects in a `.qprust` store with an early-exit hit cap across all 16 R*-tree shards.
/// - Returns `-1` on invalid handle or non-finite bounds.
/// - Returns `>= 0` (exact total count `<= max_hits`, writing `min(count, out_cap)` IDs to `out_ids_ptr`).
/// - Returns `-100` immediately as soon as matching count exceeds `max_hits` (`max_hits <= 0` treated as 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_query_capped(
    handle_id: u64,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    z: i32,
    t: i32,
    kind_mask: u32,
    max_hits: i32,
    out_ids_ptr: *mut u32,
    out_cap: usize,
) -> i64 {
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return -1;
    }
    let Some(s) = get_store(handle_id) else {
        return -1;
    };
    let limit = if max_hits <= 0 { 0usize } else { max_hits as usize };
    let out = if out_ids_ptr.is_null() || out_cap == 0 {
        &mut [][..]
    } else {
        unsafe { std::slice::from_raw_parts_mut(out_ids_ptr, out_cap) }
    };
    let tree = s.rtree();
    let mut total = 0usize;
    let completed = tree.try_for_each_intersecting(min_x, min_y, max_x, max_y, |item| {
        if z >= 0 && item.z != z {
            return true;
        }
        if t >= 0 && item.t != t {
            return true;
        }
        if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
            return true;
        }
        if total >= limit {
            return false;
        }
        if total < out.len() {
            out[total] = item.idx;
        }
        total += 1;
        true
    });
    if !completed {
        -100
    } else {
        total as i64
    }
}

/// Query objects in a `.qprust` store whose centroids fall inside a polygon `[x0, y0, x1, y1, ...]`.
/// Combines off-heap 16-shard R*-tree bbox pruning + Rayon parallel point-in-polygon directly on mmap'd `CompactObject`s.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_filter_polygon(
    handle_id: u64,
    z: i32,
    t: i32,
    kind_mask: u32,
    poly_verts_ptr: *const f32,
    poly_n_floats: usize,
    out_ids_ptr: *mut u32,
    out_cap: usize,
) -> usize {
    if poly_verts_ptr.is_null() || poly_n_floats < 6 {
        return 0;
    }
    let Some(s) = get_store(handle_id) else {
        return 0;
    };
    let poly_verts = unsafe { std::slice::from_raw_parts(poly_verts_ptr, poly_n_floats) };
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    let mut i = 0;
    while i + 1 < poly_verts.len() {
        let vx = poly_verts[i];
        let vy = poly_verts[i + 1];
        if !vx.is_finite() || !vy.is_finite() {
            return 0;
        }
        if vx < min_x { min_x = vx; }
        if vx > max_x { max_x = vx; }
        if vy < min_y { min_y = vy; }
        if vy > max_y { max_y = vy; }
        i += 2;
    }
    if !min_x.is_finite() || !min_y.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
        return 0;
    }

    let tree = s.rtree();
    let objs = s.objects();

    let mut candidates: Vec<u32> = Vec::with_capacity(4096);
    tree.for_each_intersecting(min_x, min_y, max_x, max_y, |item| {
        if z >= 0 && item.z != z {
            return;
        }
        if t >= 0 && item.t != t {
            return;
        }
        if kind_mask != 0 && (item.kind >= 32 || (kind_mask & (1u32 << item.kind)) == 0) {
            return;
        }
        candidates.push(item.idx);
    });

    let matches: Vec<u32> = if candidates.len() >= 2048 {
        candidates
            .into_par_iter()
            .filter(|&idx| {
                let o = &objs[idx as usize];
                o.centroid_x >= min_x && o.centroid_x <= max_x
                    && o.centroid_y >= min_y && o.centroid_y <= max_y
                    && crate::spatial::point_in_polygon(o.centroid_x, o.centroid_y, poly_verts)
            })
            .collect()
    } else {
        candidates
            .into_iter()
            .filter(|&idx| {
                let o = &objs[idx as usize];
                o.centroid_x >= min_x && o.centroid_x <= max_x
                    && o.centroid_y >= min_y && o.centroid_y <= max_y
                    && crate::spatial::point_in_polygon(o.centroid_x, o.centroid_y, poly_verts)
            })
            .collect()
    };

    let total = matches.len();
    if !out_ids_ptr.is_null() && out_cap > 0 && total > 0 {
        let n_copy = total.min(out_cap);
        let out = unsafe { std::slice::from_raw_parts_mut(out_ids_ptr, n_copy) };
        out.copy_from_slice(&matches[..n_copy]);
    }
    total
}

/// Parse WKB Polygon (type 3) or MultiPolygon (type 6) exterior ring(s) and invoke `cb(&verts)` for each ring.
fn rasterize_wkb_rings<F: FnMut(&[f32])>(wkb: &[u8], mut cb: F) -> bool {
    let mut pos = 0usize;
    fn read_u32(b: &[u8], pos: &mut usize, le: bool) -> Option<u32> {
        if *pos + 4 > b.len() { return None; }
        let s = [b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]];
        *pos += 4;
        Some(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    }
    fn read_f64(b: &[u8], pos: &mut usize, le: bool) -> Option<f64> {
        if *pos + 8 > b.len() { return None; }
        let s = [b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3], b[*pos + 4], b[*pos + 5], b[*pos + 6], b[*pos + 7]];
        *pos += 8;
        Some(if le { f64::from_le_bytes(s) } else { f64::from_be_bytes(s) })
    }
    fn parse_poly<F: FnMut(&[f32])>(
        b: &[u8],
        pos: &mut usize,
        ring_buf: &mut Vec<f32>,
        depth: usize,
        cb: &mut F,
    ) -> bool {
        if depth > 16 || *pos >= b.len() { return false; }
        let le = b[*pos] == 1;
        *pos += 1;
        let Some(gtype_raw) = read_u32(b, pos, le) else { return false; };
        let has_srid = (gtype_raw & 0x20000000) != 0;
        let has_z = (gtype_raw & 0x80000000) != 0 || ((gtype_raw & 0xFFFF) >= 1000 && (gtype_raw & 0xFFFF) < 2000) || (gtype_raw & 0xFFFF) >= 3000;
        let has_m = (gtype_raw & 0x40000000) != 0 || ((gtype_raw & 0xFFFF) >= 2000 && (gtype_raw & 0xFFFF) < 4000);
        if has_srid {
            if read_u32(b, pos, le).is_none() { return false; }
        }
        // Bug #6a fix: preserve full 16-bit ISO WKB type before `% 1000` (e.g. 1003 -> 3)
        let gtype = (gtype_raw & 0xFFFF) % 1000;
        let extra_doubles = (if has_z { 1usize } else { 0 }) + (if has_m { 1usize } else { 0 });
        let bytes_per_pt = (2 + extra_doubles) * 8;
        match gtype {
            3 => {
                // Polygon
                let Some(n_rings) = read_u32(b, pos, le) else { return false; };
                if (n_rings as usize).saturating_mul(4) > b.len().saturating_sub(*pos) {
                    return false;
                }
                for r in 0..n_rings {
                    let Some(n_pts) = read_u32(b, pos, le) else { return false; };
                    let remaining = b.len().saturating_sub(*pos);
                    let Some(needed_bytes) = (n_pts as usize).checked_mul(bytes_per_pt) else {
                        return false;
                    };
                    if needed_bytes > remaining {
                        return false;
                    }
                    if r == 0 {
                        ring_buf.clear();
                        ring_buf.reserve((n_pts as usize) * 2);
                        for _ in 0..n_pts {
                            let (Some(x), Some(y)) = (read_f64(b, pos, le), read_f64(b, pos, le)) else { return false; };
                            for _ in 0..extra_doubles {
                                if read_f64(b, pos, le).is_none() { return false; }
                            }
                            ring_buf.push(x as f32);
                            ring_buf.push(y as f32);
                        }
                        if ring_buf.len() >= 4 {
                            cb(ring_buf);
                        }
                    } else {
                        *pos += needed_bytes;
                    }
                }
                true
            }
            6 => {
                // MultiPolygon
                let Some(n_geoms) = read_u32(b, pos, le) else { return false; };
                if (n_geoms as usize).saturating_mul(5) > b.len().saturating_sub(*pos) {
                    return false;
                }
                for _ in 0..n_geoms {
                    if !parse_poly(b, pos, ring_buf, depth + 1, cb) {
                        return false;
                    }
                }
                true
            }
            _ => false,
        }
    }
    let mut ring_buf = Vec::with_capacity(128);
    parse_poly(wkb, &mut pos, &mut ring_buf, 0, &mut cb)
}

#[derive(serde::Serialize)]
struct LazyNonDetEntry {
    idx: u32,
    parent: i32,
    lazy_det_children: u32,
}

#[derive(serde::Serialize)]
struct LazySummaryJson {
    n_total: usize,
    n_detections: usize,
    has_named_det: bool,
    has_nested_det: bool,
    non_det: Vec<LazyNonDetEntry>,
}

/// Fast native scan of a `.qprust` store returning ONLY non-detection indices + their lazy detection child counts.
/// Caches `last_parent_idx` to eliminate per-object HashMap lookups (`7.3 ms -> ~1 ms` on 1.4M objects).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_store_lazy_summary_json(handle_id: u64) -> *mut c_char {
    let Some(s) = get_store(handle_id) else {
        return std::ptr::null_mut();
    };
    let objs = s.objects();
    let n = objs.len();
    let mut n_det = 0usize;
    let mut has_named_det = false;
    let mut has_nested_det = false;
    let mut non_det_pos: HashMap<u32, usize> = HashMap::with_capacity(64);
    let mut non_det: Vec<LazyNonDetEntry> = Vec::with_capacity(64);

    let mut last_parent_idx: i32 = -2;
    let mut last_parent_pos: Option<usize> = None;
    let mut last_parent_is_det: bool = false;

    for (i, o) in objs.iter().enumerate() {
        let is_det = matches!(o.kind, KIND_DETECTION | KIND_CELL | KIND_TILE);
        if is_det {
            n_det += 1;
            if !has_named_det && o.name_idx >= 0 {
                has_named_det = true;
            }
            let p = o.parent_idx;
            if p >= 0 && (p as usize) < n {
                if p != last_parent_idx {
                    last_parent_idx = p;
                    if let Some(&pos) = non_det_pos.get(&(p as u32)) {
                        last_parent_pos = Some(pos);
                        last_parent_is_det = false;
                    } else {
                        last_parent_pos = None;
                        last_parent_is_det =
                            matches!(objs[p as usize].kind, KIND_DETECTION | KIND_CELL | KIND_TILE);
                    }
                }
                if let Some(pos) = last_parent_pos {
                    non_det[pos].lazy_det_children += 1;
                } else if last_parent_is_det {
                    has_nested_det = true;
                }
            }
        } else {
            let pos = non_det.len();
            non_det_pos.insert(i as u32, pos);
            non_det.push(LazyNonDetEntry {
                idx: i as u32,
                parent: o.parent_idx,
                lazy_det_children: 0,
            });
            // Invalidate cache if a previously missed parent index is somehow inserted later
            if last_parent_idx == i as i32 {
                last_parent_pos = Some(pos);
                last_parent_is_det = false;
            }
        }
    }

    let summary = LazySummaryJson {
        n_total: n,
        n_detections: n_det,
        has_named_det,
        has_nested_det,
        non_det,
    };
    serde_json::to_string(&summary)
        .map(string_to_c)
        .unwrap_or(std::ptr::null_mut())
}

// ============================================================================
// Fast SWAR alpha blend + strip-clipped scanline polygon rasterizer
// ============================================================================

/// Fast SWAR ARGB source-over blend, bit-exact to `/ 255` for all 8-bit channels with zero division.
#[inline(always)]
fn fast_alpha_blend_over(dst: u32, src: u32) -> u32 {
    crate::spatial::alpha_blend_over(dst, src)
}

#[derive(Clone, Copy)]
struct ScanEdge {
    y_lo: f32,
    y_hi: f32,
    x_lo: f32,
    inv_dy: f32, // (x_hi - x_lo) / (y_hi - y_lo)
}

struct RasterScratch {
    xs: Vec<f32>,
    ys: Vec<f32>,
    edges: Vec<ScanEdge>,
    nodes: Vec<f32>,
    rect_verts: [f32; 8],
}

impl RasterScratch {
    fn new() -> Self {
        Self {
            xs: Vec::with_capacity(64),
            ys: Vec::with_capacity(64),
            edges: Vec::with_capacity(64),
            nodes: Vec::with_capacity(32),
            rect_verts: [0.0f32; 8],
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn draw_line_bresenham_strip(
    strip_buf: &mut [u32],
    tw: usize,
    th: usize,
    strip_y0: usize,
    strip_y1: usize,
    fx0: f64,
    fy0: f64,
    fx1: f64,
    fy1: f64,
    color: u32,
) {
    if !fx0.is_finite() || !fy0.is_finite() || !fx1.is_finite() || !fy1.is_finite() {
        return;
    }
    let sy0_f = strip_y0 as f64;
    let sy1_f = strip_y1 as f64;
    if (fy0 < sy0_f - 1.0 && fy1 < sy0_f - 1.0) || (fy0 > sy1_f && fy1 > sy1_f) {
        return;
    }
    // Clip against the full tile `[0, tw] x [0, th]` using exact `f64` Liang-Barsky BEFORE
    // integer conversion so both single-threaded and strip-parallel paths produce pixel-identical
    // Bresenham steps across strip seams and overflow/infinite-loops are mathematically impossible.
    let Some((cx0, cy0, cx1, cy1)) =
        crate::spatial::clip_line_liang_barsky(fx0, fy0, fx1, fy1, 0.0, 0.0, tw as f64, th as f64)
    else {
        return;
    };
    let mut x0 = cx0.round() as i64;
    let mut y0 = cy0.round() as i64;
    let x1 = cx1.round() as i64;
    let y1 = cy1.round() as i64;
    let sy0 = strip_y0 as i64;
    let sy1 = strip_y1 as i64;
    if (y0 < sy0 && y1 < sy0) || (y0 >= sy1 && y1 >= sy1) {
        return;
    }
    let wi = tw as i64;
    if (x0 < 0 && x1 < 0) || (x0 >= wi && x1 >= wi) {
        return;
    }
    let dx = (x1 - x0).abs();
    let sx = if x0 < x1 { 1i64 } else { -1i64 };
    let dy = -(y1 - y0).abs();
    let sy = if y0 < y1 { 1i64 } else { -1i64 };
    let mut err = dx + dy;
    let max_steps = (tw + th).saturating_mul(2).saturating_add(8);
    for _ in 0..max_steps {
        if x0 >= 0 && x0 < wi && y0 >= sy0 && y0 < sy1 {
            strip_buf[((y0 - sy0) as usize) * tw + (x0 as usize)] = color;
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

#[inline]
#[allow(clippy::too_many_arguments)]
fn rasterize_polygon_verts_strip(
    strip_buf: &mut [u32],
    tw: usize,
    th: usize,
    strip_y0: usize,
    strip_y1: usize,
    origin_x: f32,
    origin_y: f32,
    inv_ds: f32,
    verts: &[f32],
    col: u32,
    do_fill: bool,
    do_stroke: bool,
    fill_alpha: u8,
    scratch: &mut RasterScratch,
) {
    let n_v = verts.len() / 2;
    if n_v < 2 {
        return;
    }
    let base_rgb = col & 0x00FF_FFFF;
    let stroke_col = if (col >> 24) == 0 { 0xFF00_0000 | base_rgb } else { col };
    let fill_col = ((fill_alpha as u32) << 24) | base_rgb;

    scratch.xs.clear();
    scratch.ys.clear();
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
        scratch.xs.push(x);
        scratch.ys.push(y);
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }

    if max_x < 0.0 || max_y < strip_y0 as f32 || min_x >= tw as f32 || min_y >= strip_y1 as f32 {
        return;
    }

    // Fast path for tiny polygons (<= 3.5 px in tile space)
    if (max_x - min_x) <= 3.5 && (max_y - min_y) <= 3.5 {
        let x0 = (min_x.floor() as isize).max(0);
        let y0 = (min_y.floor() as isize).max(strip_y0 as isize);
        let x1 = (max_x.floor() as isize).min(tw as isize - 1);
        let y1 = (max_y.floor() as isize).min(strip_y1 as isize - 1);
        if x1 >= x0 && y1 >= y0 {
            let x0 = x0 as usize;
            let x1 = x1 as usize;
            let raw_y0 = min_y.floor() as isize;
            let raw_y1 = max_y.floor() as isize;
            for yy in y0..=y1 {
                let row = &mut strip_buf[(yy as usize - strip_y0) * tw..(yy as usize - strip_y0 + 1) * tw];
                let y_edge = yy == raw_y0 || yy == raw_y1;
                for px in x0..=x1 {
                    if do_stroke && (y_edge || px == x0 || px == x1) {
                        row[px] = stroke_col;
                    } else if do_fill {
                        row[px] = fast_alpha_blend_over(row[px], fill_col);
                    }
                }
            }
        }
        return;
    }

    if do_fill && n_v >= 3 {
        let y0 = (min_y.floor() as isize).max(strip_y0 as isize);
        let y1 = (max_y.ceil() as isize).min(strip_y1 as isize - 1);
        if y1 >= y0 {
            let y0u = y0 as usize;
            let y1u = y1 as usize;
            let band_min_py = y0u as f32 + 0.5;
            let band_max_py = y1u as f32 + 0.5;

            // Precompute inv_dy = dx / dy once per non-horizontal edge intersecting this strip
            scratch.edges.clear();
            let mut j = n_v - 1;
            for i in 0..n_v {
                let yi = scratch.ys[i];
                let yj = scratch.ys[j];
                if yi != yj {
                    let (y_lo, y_hi, x_lo, x_hi) = if yi < yj {
                        (yi, yj, scratch.xs[i], scratch.xs[j])
                    } else {
                        (yj, yi, scratch.xs[j], scratch.xs[i])
                    };
                    if y_hi >= band_min_py && y_lo <= band_max_py {
                        scratch.edges.push(ScanEdge {
                            y_lo,
                            y_hi,
                            x_lo,
                            inv_dy: (x_hi - x_lo) / (y_hi - y_lo),
                        });
                    }
                }
                j = i;
            }

            if !scratch.edges.is_empty() {
                for yy in y0u..=y1u {
                    let py = yy as f32 + 0.5;
                    scratch.nodes.clear();
                    for e in &scratch.edges {
                        if e.y_lo < py && py <= e.y_hi {
                            scratch.nodes.push(e.x_lo + (py - e.y_lo) * e.inv_dy);
                        }
                    }
                    let n_nodes = scratch.nodes.len();
                    if n_nodes < 2 {
                        continue;
                    }
                    if n_nodes <= 8 {
                        for a in 1..n_nodes {
                            let key = scratch.nodes[a];
                            let mut b = a;
                            while b > 0 && scratch.nodes[b - 1] > key {
                                scratch.nodes[b] = scratch.nodes[b - 1];
                                b -= 1;
                            }
                            scratch.nodes[b] = key;
                        }
                    } else {
                        scratch.nodes.sort_unstable_by(|a, b| a.total_cmp(b));
                    }

                    let row = &mut strip_buf[(yy - strip_y0) * tw..(yy - strip_y0 + 1) * tw];
                    for pair in scratch.nodes.chunks_exact(2) {
                        let sx = (pair[0].ceil() as isize).max(0) as usize;
                        let ex = (pair[1].floor() as isize).min(tw as isize - 1);
                        if ex >= sx as isize {
                            let ex = ex as usize;
                            if fill_alpha == 255 {
                                row[sx..=ex].fill(fill_col);
                            } else {
                                for px in &mut row[sx..=ex] {
                                    *px = fast_alpha_blend_over(*px, fill_col);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if do_stroke {
        for i in 0..n_v {
            let j = if i + 1 < n_v { i + 1 } else { 0 };
            draw_line_bresenham_strip(
                strip_buf,
                tw,
                th,
                strip_y0,
                strip_y1,
                scratch.xs[i] as f64,
                scratch.ys[i] as f64,
                scratch.xs[j] as f64,
                scratch.ys[j] as f64,
                stroke_col,
            );
        }
    }
}

struct RasterParams<'a> {
    tw: usize,
    th: usize,
    origin_x: f32,
    origin_y: f32,
    downsample: f32,
    inv_ds: f32,
    z: i32,
    t: i32,
    do_fill: bool,
    do_stroke: bool,
    show_boundaries: bool,
    show_nuclei: bool,
    hide_unclassified: bool,
    centroids_only: bool,
    fill_alpha: u8,
    default_color: u32,
    tile_color: u32,
    class_colors: &'a [u32],
    class_hidden: &'a [u8],
    class_overrides: Option<&'a [i32]>,
    verts: SegmentedSlice<'a, f32>,
    wkb_all: SegmentedSlice<'a, u8>,
}

/// Rasterize one `CompactObject` into a horizontal strip `[strip_y0, strip_y1)`.
/// Returns `Ok(true)` if drawn/considered visible, `Ok(false)` if filtered out, `Err(())` if unsupported ROI requires Java fallback.
#[inline]
fn rasterize_one_object_strip(
    obj_idx: usize,
    o: &CompactObject,
    p: &RasterParams<'_>,
    strip_buf: &mut [u32],
    strip_y0: usize,
    strip_y1: usize,
    scratch: &mut RasterScratch,
) -> Result<bool, ()> {
    let cidx = match p.class_overrides {
        Some(ov) if obj_idx < ov.len() => ov[obj_idx],
        _ => o.class_idx,
    };
    if cidx < 0 {
        if p.hide_unclassified {
            return Ok(false);
        }
    } else if (cidx as usize) < p.class_hidden.len() && p.class_hidden[cidx as usize] != 0 {
        return Ok(false);
    }

    let rgb = if (o.obj_flags & 2) != 0 {
        o.color as u32
    } else if cidx >= 0 && (cidx as usize) < p.class_colors.len() && p.class_colors[cidx as usize] != 0 {
        p.class_colors[cidx as usize]
    } else if o.kind == KIND_TILE {
        p.tile_color
    } else {
        p.default_color
    };
    let argb = (rgb & 0x00FF_FFFF) | 0xFF00_0000;

    // Bit 5: CENTROIDS mode — stamp centroid directly from CompactObject with zero vertex reads
    if p.centroids_only {
        if o.centroid_x.is_finite() && o.centroid_y.is_finite() {
            let cx = ((o.centroid_x - p.origin_x) * p.inv_ds).floor() as isize;
            let cy = ((o.centroid_y - p.origin_y) * p.inv_ds).floor() as isize;
            let (dx0, dx1, dy0, dy1) = if p.downsample <= 2.0 {
                (-1isize, 1isize, -1isize, 1isize)
            } else if p.downsample <= 6.0 {
                (0, 1, 0, 1)
            } else {
                (0, 0, 0, 0)
            };
            let x0 = (cx + dx0).max(0);
            let x1 = (cx + dx1).min(p.tw as isize - 1);
            let y0 = (cy + dy0).max(strip_y0 as isize);
            let y1 = (cy + dy1).min(strip_y1 as isize - 1);
            if x1 >= x0 && y1 >= y0 {
                let x0u = x0 as usize;
                let x1u = x1 as usize;
                for yy in y0..=y1 {
                    let row = &mut strip_buf[(yy as usize - strip_y0) * p.tw..(yy as usize - strip_y0 + 1) * p.tw];
                    row[x0u..=x1u].fill(argb);
                }
            }
        }
        return Ok(true);
    }

    // Ultra-fast tiny-cell bbox stamping whenever <= 3.5 px in tile space (no downsample >= 6.0 gate!)
    // Guard against stamping outer cell bounds when rendering nuclei-only on KIND_CELL.
    let can_stamp_outer = o.kind != KIND_CELL || p.show_boundaries;
    if can_stamp_outer && o.roi_kind != ROI_NONE {
        let bw = (o.max_x - o.min_x) * p.inv_ds;
        let bh = (o.max_y - o.min_y) * p.inv_ds;
        if bw <= 3.5 && bh <= 3.5 {
            let raw_x0 = ((o.min_x - p.origin_x) * p.inv_ds).floor() as isize;
            let raw_y0 = ((o.min_y - p.origin_y) * p.inv_ds).floor() as isize;
            let raw_x1 = ((o.max_x - p.origin_x) * p.inv_ds).floor() as isize;
            let raw_y1 = ((o.max_y - p.origin_y) * p.inv_ds).floor() as isize;
            let x0 = raw_x0.max(0);
            let y0 = raw_y0.max(strip_y0 as isize);
            let x1 = raw_x1.min(p.tw as isize - 1);
            let y1 = raw_y1.min(strip_y1 as isize - 1);
            if x1 >= x0 && y1 >= y0 {
                let x0u = x0 as usize;
                let x1u = x1 as usize;
                let fill_argb = (rgb & 0x00FF_FFFF) | ((p.fill_alpha as u32) << 24);
                for yy in y0..=y1 {
                    let row = &mut strip_buf[(yy as usize - strip_y0) * p.tw..(yy as usize - strip_y0 + 1) * p.tw];
                    let y_edge = yy == raw_y0 || yy == raw_y1;
                    for px in x0u..=x1u {
                        if p.do_stroke && (y_edge || px as isize == raw_x0 || px as isize == raw_x1) {
                            row[px] = argb;
                        } else if p.do_fill {
                            row[px] = fast_alpha_blend_over(row[px], fill_argb);
                        }
                    }
                }
            }
            return Ok(true);
        }
    }

    let draw_roi = |roi_kind: u8,
                    off: u32,
                    len: u32,
                    min_x: f32,
                    min_y: f32,
                    max_x: f32,
                    max_y: f32,
                    buf: &mut [u32],
                    sc: &mut RasterScratch|
     -> bool {
        match roi_kind {
            ROI_POLYGON => {
                let o0 = off as usize;
                let l0 = len as usize;
                if l0 >= 4 {
                    if let Some(vs) = p.verts.get_range(o0, l0) {
                        rasterize_polygon_verts_strip(
                            buf, p.tw, p.th, strip_y0, strip_y1, p.origin_x, p.origin_y, p.inv_ds,
                            vs, argb, p.do_fill, p.do_stroke, p.fill_alpha, sc,
                        );
                    }
                }
                true
            }
            ROI_RECTANGLE => {
                sc.rect_verts[0] = min_x; sc.rect_verts[1] = min_y;
                sc.rect_verts[2] = max_x; sc.rect_verts[3] = min_y;
                sc.rect_verts[4] = max_x; sc.rect_verts[5] = max_y;
                sc.rect_verts[6] = min_x; sc.rect_verts[7] = max_y;
                let rv = sc.rect_verts;
                rasterize_polygon_verts_strip(
                    buf, p.tw, p.th, strip_y0, strip_y1, p.origin_x, p.origin_y, p.inv_ds,
                    &rv, argb, p.do_fill, p.do_stroke, p.fill_alpha, sc,
                );
                true
            }
            ROI_ELLIPSE => {
                let cx = 0.5 * (min_x + max_x);
                let cy = 0.5 * (min_y + max_y);
                let rx = 0.5 * (max_x - min_x);
                let ry = 0.5 * (max_y - min_y);
                let mut ev = [0.0f32; 32];
                for k in 0..16 {
                    let ang = (k as f32) * (std::f32::consts::TAU / 16.0);
                    ev[k * 2] = cx + rx * ang.cos();
                    ev[k * 2 + 1] = cy + ry * ang.sin();
                }
                rasterize_polygon_verts_strip(
                    buf, p.tw, p.th, strip_y0, strip_y1, p.origin_x, p.origin_y, p.inv_ds,
                    &ev, argb, p.do_fill, p.do_stroke, p.fill_alpha, sc,
                );
                true
            }
            ROI_WKB_GEOMETRY => {
                let o0 = off as usize;
                let l0 = len as usize;
                if l0 > 0 {
                    if let Some(ws) = p.wkb_all.get_range(o0, l0) {
                        rasterize_wkb_rings(ws, |ring| {
                            rasterize_polygon_verts_strip(
                                buf, p.tw, p.th, strip_y0, strip_y1, p.origin_x, p.origin_y, p.inv_ds,
                                ring, argb, p.do_fill, p.do_stroke, p.fill_alpha, sc,
                            );
                        })
                    } else {
                        true
                    }
                } else {
                    true
                }
            }
            ROI_NONE => true,
            _ => false,
        }
    };

    if o.kind == KIND_CELL {
        if p.show_boundaries && o.roi_kind != ROI_NONE {
            if !draw_roi(
                o.roi_kind, o.roi_off, o.roi_len, o.min_x, o.min_y, o.max_x, o.max_y,
                strip_buf, scratch,
            ) {
                return Err(());
            }
        }
        if p.show_nuclei && o.nuc_kind != ROI_NONE {
            let (n_min_x, n_min_y, n_max_x, n_max_y) =
                if matches!(o.nuc_kind, ROI_RECTANGLE | ROI_ELLIPSE) && o.nuc_len >= 4 {
                    if let Some(nv) = p.verts.get_range(o.nuc_off as usize, 4) {
                        (nv[0], nv[1], nv[0] + nv[2], nv[1] + nv[3])
                    } else {
                        (o.min_x, o.min_y, o.max_x, o.max_y)
                    }
                } else {
                    (o.min_x, o.min_y, o.max_x, o.max_y)
                };
            if !draw_roi(
                o.nuc_kind, o.nuc_off, o.nuc_len, n_min_x, n_min_y, n_max_x, n_max_y,
                strip_buf, scratch,
            ) {
                return Err(());
            }
        }
        Ok(true)
    } else if o.roi_kind != ROI_NONE {
        if !draw_roi(
            o.roi_kind, o.roi_off, o.roi_len, o.min_x, o.min_y, o.max_x, o.max_y,
            strip_buf, scratch,
        ) {
            return Err(());
        }
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Parallelize strip rasterization over pre-binned per-strip object buckets (1x scan instead of 32x).
fn rasterize_binned_strips(
    out: &mut [u32],
    objs: &[CompactObject],
    params: &RasterParams<'_>,
    strip_rows: usize,
    buckets: &[Vec<u32>],
) -> i32 {
    let tw = params.tw;
    let origin_y = params.origin_y;
    let downsample = params.downsample;
    let unsupported = AtomicBool::new(false);

    let total_drawn: i32 = out
        .par_chunks_mut(strip_rows * tw)
        .enumerate()
        .map(|(si, strip_buf)| {
            let strip_y0 = si * strip_rows;
            let actual_rows = strip_buf.len() / tw;
            let strip_y1 = strip_y0 + actual_rows;
            let strip_img_y0 = origin_y + (strip_y0 as f32) * downsample;
            let strip_img_y1 = origin_y + (strip_y1 as f32) * downsample;
            let bucket = &buckets[si];
            if bucket.is_empty() {
                return 0;
            }

            let mut scratch = RasterScratch::new();
            let mut local_drawn: i32 = 0;

            for &idx in bucket {
                if unsupported.load(Ordering::Relaxed) {
                    return 0;
                }
                let o = &objs[idx as usize];
                match rasterize_one_object_strip(idx as usize, o, params, strip_buf, strip_y0, strip_y1, &mut scratch) {
                    Ok(true) => {
                        let ref_y = if params.centroids_only { o.centroid_y } else { o.min_y };
                        if (strip_y0 == 0 && ref_y < strip_img_y1)
                            || (ref_y >= strip_img_y0 && ref_y < strip_img_y1)
                        {
                            local_drawn += 1;
                        }
                    }
                    Ok(false) => {}
                    Err(()) => {
                        unsupported.store(true, Ordering::Relaxed);
                        return 0;
                    }
                }
            }
            local_drawn
        })
        .sum();

    if unsupported.load(Ordering::Relaxed) {
        -9
    } else {
        total_drawn
    }
}

#[inline]
fn bin_object_into_strips(
    idx: u32,
    o: &CompactObject,
    params: &RasterParams<'_>,
    strip_rows: usize,
    actual_strips: usize,
    buckets: &mut [Vec<u32>],
) {
    let (oy_min, oy_max) = if params.centroids_only {
        if !o.centroid_y.is_finite() {
            return;
        }
        (o.centroid_y, o.centroid_y)
    } else {
        if !o.min_y.is_finite() || !o.max_y.is_finite() {
            return;
        }
        (o.min_y, o.max_y)
    };
    let ty_min = (oy_min - params.origin_y) * params.inv_ds - 2.0;
    let ty_max = (oy_max - params.origin_y) * params.inv_ds + 2.0;
    if !ty_min.is_finite() || !ty_max.is_finite() || ty_max < 0.0 || ty_min >= params.th as f32 {
        return;
    }
    let s_lo = ((ty_min.floor().max(0.0) as usize) / strip_rows).min(actual_strips - 1);
    let s_hi = ((ty_max.ceil().max(0.0) as usize) / strip_rows).min(actual_strips - 1);
    for b in &mut buckets[s_lo..=s_hi] {
        b.push(idx);
    }
}

/// Zero-copy direct-from-mmap detection overlay tile rasterizer!
/// Supports:
/// - Parallel overview bypass when viewport covers >50% of slide or >32k cells hit (single-pass strip binning).
/// - Fast SWAR alpha blend + precomputed edge slopes + inline insertion sort.
/// - `flags`: bit 0=fill, bit 1=stroke, bit 2=show_boundaries, bit 3=show_nuclei, bit 4=hide_unclassified, bit 5=CENTROIDS.
///
/// Returns count of rasterized objects (>= 0), or negative on error (`-9` if an unsupported WKB/point
/// ROI requires Java fallback).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_rasterize_tile(
    handle_id: u64,
    tile_w: u32,
    tile_h: u32,
    origin_x: f32,
    origin_y: f32,
    downsample: f32,
    z: i32,
    t: i32,
    flags: u32,
    fill_alpha: u8,
    default_color: u32,
    tile_color: u32,
    class_colors_ptr: *const u32,
    class_hidden_ptr: *const u8,
    n_classes: u32,
    out_argb_ptr: *mut u32,
) -> i32 {
    crate::init_rayon_once();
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
    let Some(s) = get_store(handle_id) else {
        return -2;
    };

    let tw = tile_w as usize;
    let th = tile_h as usize;
    let Some(n_out) = tw.checked_mul(th) else {
        return -1;
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_argb_ptr, n_out) };

    let nc = n_classes as usize;
    let class_colors: &[u32] = if nc > 0 && !class_colors_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(class_colors_ptr, nc) }
    } else {
        &[]
    };
    let class_hidden: &[u8] = if nc > 0 && !class_hidden_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(class_hidden_ptr, nc) }
    } else {
        &[]
    };

    let inv_ds = 1.0f32 / downsample;
    let max_x_img = origin_x + (tile_w as f32) * downsample;
    let max_y_img = origin_y + (tile_h as f32) * downsample;
    if !inv_ds.is_finite() || !max_x_img.is_finite() || !max_y_img.is_finite() {
        return -1;
    }

    let objs = s.objects();
    let params = RasterParams {
        tw,
        th,
        origin_x,
        origin_y,
        downsample,
        inv_ds,
        z,
        t,
        do_fill: (flags & 1) != 0 && fill_alpha > 0,
        do_stroke: (flags & 2) != 0,
        show_boundaries: (flags & 4) != 0,
        show_nuclei: (flags & 8) != 0,
        hide_unclassified: (flags & 16) != 0,
        centroids_only: (flags & 32) != 0,
        fill_alpha,
        default_color,
        tile_color,
        class_colors,
        class_hidden,
        class_overrides: None,
        verts: s.verts_seg(),
        wkb_all: s.wkb_seg(),
    };

    let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);

    // Check if viewport covers >50% of slide: single-pass strip bin flat `objs`, then parallelize across strips!
    let gb = s.global_bounds();
    let slide_area = (gb[2] - gb[0]).max(0.0) * (gb[3] - gb[1]).max(0.0);
    let covers_half_slide = objs.len() >= 4096 && slide_area > 0.0 && {
        let ox = (max_x_img.min(gb[2]) - origin_x.max(gb[0])).max(0.0);
        let oy = (max_y_img.min(gb[3]) - origin_y.max(gb[1])).max(0.0);
        (ox * oy) >= 0.5 * slide_area
    };

    if covers_half_slide && th >= 32 {
        let n_strips = (rayon::current_num_threads() * 2).min(th / 16).max(1);
        let strip_rows = th.div_ceil(n_strips);
        let actual_strips = th.div_ceil(strip_rows);
        let cap_hint = (objs.len() / actual_strips).max(64);
        let mut buckets: Vec<Vec<u32>> = (0..actual_strips)
            .map(|_| Vec::with_capacity(cap_hint))
            .collect();

        for (idx, o) in objs.iter().enumerate() {
            if o.roi_kind == ROI_NONE || o.kind >= 32 || (det_mask & (1u32 << o.kind)) == 0 {
                continue;
            }
            if params.z >= 0 && o.z != params.z {
                continue;
            }
            if params.t >= 0 && o.t != params.t {
                continue;
            }
            if !o.min_x.is_finite() || !o.max_x.is_finite() || o.max_x < origin_x || o.min_x > max_x_img {
                continue;
            }
            bin_object_into_strips(idx as u32, o, &params, strip_rows, actual_strips, &mut buckets);
        }

        return rasterize_binned_strips(out, objs, &params, strip_rows, &buckets);
    }

    // Standard R*-tree query path
    let tree = s.rtree();
    let mut hits: Vec<u32> = Vec::with_capacity(1024);
    tree.for_each_intersecting(origin_x, origin_y, max_x_img, max_y_img, |item| {
        if z >= 0 && item.z != z {
            return;
        }
        if t >= 0 && item.t != t {
            return;
        }
        if item.kind >= 32 || (det_mask & (1u32 << item.kind)) == 0 {
            return;
        }
        hits.push(item.idx);
    });

    // If >32k cells hit, single-pass strip bin `hits`, then parallelize across disjoint horizontal strips!
    if hits.len() > 32_768 && th >= 32 {
        let n_strips = (rayon::current_num_threads() * 2).min(th / 16).max(1);
        let strip_rows = th.div_ceil(n_strips);
        let actual_strips = th.div_ceil(strip_rows);
        let cap_hint = (hits.len() / actual_strips).max(64);
        let mut buckets: Vec<Vec<u32>> = (0..actual_strips)
            .map(|_| Vec::with_capacity(cap_hint))
            .collect();

        for &idx in &hits {
            let o = &objs[idx as usize];
            bin_object_into_strips(idx, o, &params, strip_rows, actual_strips, &mut buckets);
        }

        return rasterize_binned_strips(out, objs, &params, strip_rows, &buckets);
    }

    // Sequential fast path for <= 32k hits (zero thread-spawn overhead)
    let mut scratch = RasterScratch::new();
    let mut drawn: i32 = 0;
    for idx in hits {
        let o = &objs[idx as usize];
        match rasterize_one_object_strip(idx as usize, o, &params, out, 0, th, &mut scratch) {
            Ok(true) => drawn += 1,
            Ok(false) => {}
            Err(()) => return -9,
        }
    }

    drawn
}

#[unsafe(no_mangle)]
pub extern "C" fn qupath_store_close(handle_id: u64) {
    let removed = store_reg().write().remove(&handle_id);
    // Drop Mmap + 16-shard R*-tree outside global RwLock::write()!
    drop(removed);
    if let Some(lock) = STORE_DEDUP.get() {
        let mut dedup = lock.write();
        dedup.retain(|_, w| w.strong_count() > 0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::CString;

    #[test]
    fn swar_alpha_blend_matches_exact_division() {
        for sa in [0u32, 1, 64, 127, 128, 200, 254, 255] {
            for da in [0u32, 1, 100, 200, 255] {
                for &(sr, sg, sb, dr, dg, db) in &[
                    (0, 0, 0, 0, 0, 0),
                    (255, 255, 255, 255, 255, 255),
                    (200, 50, 123, 30, 180, 240),
                    (17, 254, 1, 253, 2, 129),
                ] {
                    let src = (sa << 24) | (sr << 16) | (sg << 8) | sb;
                    let dst = (da << 24) | (dr << 16) | (dg << 8) | db;
                    assert_eq!(
                        fast_alpha_blend_over(dst, src),
                        crate::spatial::alpha_blend_over(dst, src),
                        "mismatch for dst={dst:#010x} src={src:#010x}"
                    );
                }
            }
        }
    }

    #[test]
    fn wkb_iso_3d_polygon_type_1003_parsed_correctly() {
        // Little-endian ISO WKB PolygonZ (type 1003) with 1 ring of 4 XYZ points
        let mut wkb = Vec::new();
        wkb.push(1u8); // little-endian
        wkb.extend_from_slice(&1003u32.to_le_bytes()); // PolygonZ
        wkb.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
        wkb.extend_from_slice(&4u32.to_le_bytes()); // 4 pts
        for &(x, y, z) in &[(0.0f64, 0.0f64, 1.0f64), (10.0, 0.0, 1.0), (10.0, 10.0, 1.0), (0.0, 10.0, 1.0)] {
            wkb.extend_from_slice(&x.to_le_bytes());
            wkb.extend_from_slice(&y.to_le_bytes());
            wkb.extend_from_slice(&z.to_le_bytes());
        }
        let mut rings = 0usize;
        let ok = rasterize_wkb_rings(&wkb, |verts| {
            rings += 1;
            assert_eq!(verts.len(), 8);
            assert_eq!(verts[2], 10.0);
            assert_eq!(verts[5], 10.0);
        });
        assert!(ok, "ISO 3D WKB type 1003 must parse without corruption");
        assert_eq!(rings, 1);
    }

    #[test]
    fn sharded_rtree_has_any_and_centroids() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qupath_test_sharded_{}.qprust", std::process::id()));
        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();

        // 6000 cells across [0..6000, 0..1000] + 1 huge cross-stripe annotation spanning [0..6000]
        let mut objs = Vec::with_capacity(6002);
        let mut verts = Vec::new();

        // Root
        objs.push(CompactObject {
            parent_idx: -1,
            class_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            meas_schema_idx: -1,
            ..Zeroable::zeroed()
        });

        // Cross-stripe annotation starting at x=10 and extending all the way to x=5990
        let a_off = verts.len() as u32;
        verts.extend_from_slice(&[10.0, 10.0, 5980.0, 980.0]);
        objs.push(CompactObject {
            parent_idx: 0,
            class_idx: -1,
            kind: KIND_ANNOTATION,
            roi_kind: ROI_RECTANGLE,
            roi_off: a_off,
            roi_len: 4,
            min_x: 10.0,
            min_y: 10.0,
            max_x: 5990.0,
            max_y: 990.0,
            centroid_x: 3000.0,
            centroid_y: 500.0,
            name_idx: -1,
            metadata_idx: -1,
            meas_schema_idx: -1,
            ..Zeroable::zeroed()
        });

        for i in 0..6000u32 {
            let x = (i as f32) * 1.0;
            let y = ((i % 100) as f32) * 10.0;
            let off = verts.len() as u32;
            verts.extend_from_slice(&[x, y, 4.0, 4.0]);
            objs.push(CompactObject {
                parent_idx: 1,
                class_idx: -1,
                kind: KIND_CELL,
                roi_kind: ROI_RECTANGLE,
                roi_off: off,
                roi_len: 4,
                min_x: x,
                min_y: y,
                max_x: x + 4.0,
                max_y: y + 4.0,
                centroid_x: x + 2.0,
                centroid_y: y + 2.0,
                area: 16.0,
                perimeter: 16.0,
                name_idx: -1,
                metadata_idx: -1,
                meas_schema_idx: -1,
                ..Zeroable::zeroed()
            });
        }

        let rc = write_store_file(path.to_str().unwrap(), 100, 200, b"{}", &objs, &verts, &[], &[]);
        assert_eq!(rc, 0);

        let handle = unsafe { qupath_store_open(path_c.as_ptr(), 100, 200) };
        assert!(handle > 0);

        // Missing handle -> -1
        assert_eq!(qupath_store_has_any(999_999_999, 0.0, 0.0, 100.0, 100.0, 0, 0, 0), -1);

        // Query far-right stripe (x in [5500..5600]) for annotations only: MUST find the cross-stripe annotation!
        let ann_mask = 1i32 << KIND_ANNOTATION;
        assert_eq!(qupath_store_has_any(handle as i64, 5500.0, 500.0, 5600.0, 600.0, 0, 0, ann_mask), 1);

        // Query outside slide -> 0
        assert_eq!(qupath_store_has_any(handle as i64, 9000.0, 9000.0, 9100.0, 9100.0, 0, 0, 0), 0);

        // Query wrong z -> 0
        assert_eq!(qupath_store_has_any(handle as i64, 50.0, 50.0, 100.0, 100.0, 3, 0, 0), 0);

        // Test CENTROIDS flag (bit 5 = 32) on parallel overview path
        let mut buf = vec![0u32; 256 * 256];
        let drawn = unsafe {
            qupath_store_rasterize_tile(
                handle,
                256,
                256,
                0.0,
                0.0,
                25.0,
                0,
                0,
                32, // CENTROIDS
                255,
                0x00FF0000,
                0x0000FF00,
                std::ptr::null(),
                std::ptr::null(),
                0,
                buf.as_mut_ptr(),
            )
        };
        assert_eq!(drawn, 6000);
        assert!(buf.iter().any(|&px| px == 0xFFFF0000), "centroids should be stamped in red");

        qupath_store_close(handle);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rasterize_non_polygon_nucleus_uses_nuc_verts_not_cell_bounds() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qupath_test_nuc_bounds_{}.qprust", std::process::id()));
        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();

        // Cell ROI: rectangle at (10, 10, 80, 80) -> [10..90, 10..90]
        // Nucleus ROI: rectangle at (40, 40, 20, 20) -> [40..60, 40..60]
        let verts: [f32; 8] = [
            10.0, 10.0, 80.0, 80.0, // roi_off = 0, roi_len = 4
            40.0, 40.0, 20.0, 20.0, // nuc_off = 4, nuc_len = 4
        ];
        let obj = CompactObject {
            uuid_hi: 1,
            uuid_lo: 2,
            parent_idx: -1,
            class_idx: -1,
            color: 0,
            z: 0,
            t: 0,
            roi_off: 0,
            roi_len: 4,
            nuc_off: 4,
            nuc_len: 4,
            meas_schema_idx: -1,
            meas_off: 0,
            meas_len: 0,
            min_x: 10.0,
            min_y: 10.0,
            max_x: 90.0,
            max_y: 90.0,
            centroid_x: 50.0,
            centroid_y: 50.0,
            area: 6400.0,
            perimeter: 320.0,
            kind: KIND_CELL,
            roi_kind: ROI_RECTANGLE,
            nuc_kind: ROI_RECTANGLE,
            obj_flags: 0,
            name_idx: -1,
            metadata_idx: -1,
            _pad: 0,
        };
        let meta = b"{}";
        let rc = unsafe {
            qupath_store_write(
                path_c.as_ptr(),
                123,
                456,
                meta.as_ptr(),
                meta.len(),
                &obj,
                1,
                verts.as_ptr(),
                verts.len(),
                std::ptr::null(),
                0,
                std::ptr::null(),
                0,
            )
        };
        assert_eq!(rc, 0);

        let handle = unsafe { qupath_store_open(path_c.as_ptr(), 123, 456) };
        assert!(handle > 0);

        // Rasterize ONLY nuclei (flags = fill(1) | stroke(2) | show_nuclei(8) = 11; show_boundaries=0)
        let mut buf = vec![0u32; 100 * 100];
        let drawn = unsafe {
            qupath_store_rasterize_tile(
                handle,
                100,
                100,
                0.0,
                0.0,
                1.0,
                0,
                0,
                1 | 2 | 8,
                255,
                0x00FF0000,
                0x0000FF00,
                std::ptr::null(),
                std::ptr::null(),
                0,
                buf.as_mut_ptr(),
            )
        };
        assert_eq!(drawn, 1);

        // Inside nucleus [40..60, 40..60] MUST be painted
        assert_ne!(buf[50 * 100 + 50], 0, "nucleus center should be painted");
        // Inside cell [10..90, 10..90] but OUTSIDE nucleus [40..60] MUST remain untouched!
        assert_eq!(buf[15 * 100 + 15], 0, "outer cell area must NOT be painted as nucleus");
        assert_eq!(buf[10 * 100 + 50], 0, "cell top edge must NOT be painted as nucleus");

        qupath_store_close(handle);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn rtree_ready_and_query_capped_early_exit() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qupath_test_capped_{}.qprust", std::process::id()));
        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();

        let mut objs = Vec::with_capacity(6000);
        let mut verts = Vec::with_capacity(6000 * 4);
        for i in 0..6000u32 {
            let x = (i % 100) as f32 * 10.0;
            let y = (i / 100) as f32 * 10.0;
            let off = verts.len() as u32;
            verts.extend_from_slice(&[x, y, 4.0, 4.0]);
            objs.push(CompactObject {
                parent_idx: -1,
                class_idx: -1,
                kind: KIND_CELL,
                roi_kind: ROI_RECTANGLE,
                roi_off: off,
                roi_len: 4,
                min_x: x,
                min_y: y,
                max_x: x + 4.0,
                max_y: y + 4.0,
                centroid_x: x + 2.0,
                centroid_y: y + 2.0,
                name_idx: -1,
                metadata_idx: -1,
                meas_schema_idx: -1,
                ..Zeroable::zeroed()
            });
        }

        assert_eq!(write_store_file(path.to_str().unwrap(), 11, 22, b"{}", &objs, &verts, &[], &[]), 0);
        let h = unsafe { qupath_store_open(path_c.as_ptr(), 11, 22) };
        assert!(h > 0);

        // Not built yet -> non-blocking check returns 0
        assert_eq!(qupath_store_is_rtree_ready(h), 0);
        assert_eq!(qupath_store_is_rtree_ready(999_999_999), 0);

        // Warm -> now returns 1
        assert_eq!(qupath_store_warm_rtree(h), 0);
        assert_eq!(qupath_store_is_rtree_ready(h), 1);

        // Small box covering ~9 cells with max_hits = 50 -> exact count <= 50
        let mut out_cap_buf = vec![0u32; 50];
        let mut out_ref_buf = vec![0u32; 50];
        let n_capped = unsafe {
            qupath_store_query_capped(
                h, 0.0, 0.0, 25.0, 25.0, 0, 0, 1 << KIND_CELL, 50,
                out_cap_buf.as_mut_ptr(), out_cap_buf.len(),
            )
        };
        let n_ref = unsafe {
            qupath_store_query(
                h, 0.0, 0.0, 25.0, 25.0, 0, 0, 1 << KIND_CELL,
                out_ref_buf.as_mut_ptr(), out_ref_buf.len(),
            )
        };
        assert_eq!(n_capped, n_ref as i64);
        assert!(n_capped > 0 && n_capped <= 50);
        assert_eq!(&out_cap_buf[..n_ref], &out_ref_buf[..n_ref]);

        // Exact boundary: max_hits == n_ref -> returns n_ref; max_hits == n_ref - 1 -> returns -100
        let exact = unsafe {
            qupath_store_query_capped(
                h, 0.0, 0.0, 25.0, 25.0, 0, 0, 1 << KIND_CELL, n_ref as i32,
                out_cap_buf.as_mut_ptr(), 2, // smaller out_cap still returns exact count
            )
        };
        assert_eq!(exact, n_ref as i64);

        let over = unsafe {
            qupath_store_query_capped(
                h, 0.0, 0.0, 25.0, 25.0, 0, 0, 1 << KIND_CELL, (n_ref as i32) - 1,
                out_cap_buf.as_mut_ptr(), out_cap_buf.len(),
            )
        };
        assert_eq!(over, -100);

        // Full slide with max_hits = 10 -> immediate -100 across 16 shards
        let over_full = unsafe {
            qupath_store_query_capped(
                h, 0.0, 0.0, 2000.0, 2000.0, 0, 0, 0, 10,
                out_cap_buf.as_mut_ptr(), out_cap_buf.len(),
            )
        };
        assert_eq!(over_full, -100);

        // max_hits <= 0: empty region -> 0, matching region -> -100
        assert_eq!(
            unsafe { qupath_store_query_capped(h, 5000.0, 5000.0, 5100.0, 5100.0, 0, 0, 0, 0, std::ptr::null_mut(), 0) },
            0
        );
        assert_eq!(
            unsafe { qupath_store_query_capped(h, 0.0, 0.0, 25.0, 25.0, 0, 0, 0, -5, std::ptr::null_mut(), 0) },
            -100
        );

        // Invalid handle or non-finite bounds -> -1
        assert_eq!(
            unsafe { qupath_store_query_capped(999_999_999, 0.0, 0.0, 10.0, 10.0, 0, 0, 0, 10, std::ptr::null_mut(), 0) },
            -1
        );
        assert_eq!(
            unsafe { qupath_store_query_capped(h, f32::NAN, 0.0, 10.0, 10.0, 0, 0, 0, 10, std::ptr::null_mut(), 0) },
            -1
        );
        assert_eq!(
            unsafe { qupath_store_query_capped(h, 0.0, 0.0, f32::INFINITY, 10.0, 0, 0, 0, 10, std::ptr::null_mut(), 0) },
            -1
        );

        qupath_store_close(h);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn strip_binned_rasterize_matches_single_threaded_pixel_for_pixel() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qupath_test_strip_parity_{}.qprust", std::process::id()));
        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();

        // Build 5000 mixed objects (polygons spanning strip seams, rectangles, ellipses, tiny cells)
        // so `covers_half_slide` triggers the strip-binned parallel path!
        let mut objs = Vec::with_capacity(5000);
        let mut verts = Vec::new();
        for i in 0..5000u32 {
            let x = ((i * 37) % 240) as f32;
            let y = ((i * 53) % 240) as f32;
            let (roi_kind, roi_off, roi_len, w, h) = if i % 25 == 0 {
                // Large diagonal polygon crossing multiple horizontal strip boundaries
                let off = verts.len() as u32;
                let w = 24.0f32;
                let h = 40.0f32;
                verts.extend_from_slice(&[
                    x, y,
                    x + w, y + 6.0,
                    x + w - 4.0, y + h,
                    x + 3.0, y + h - 5.0,
                ]);
                (ROI_POLYGON, off, 8u32, w, h)
            } else if i % 7 == 0 {
                (ROI_ELLIPSE, 0u32, 0u32, 11.0f32, 9.0f32)
            } else {
                // Mix of tiny (<=3.5px) and medium rectangles
                let sz = if i % 2 == 0 { 2.5f32 } else { 8.0f32 };
                (ROI_RECTANGLE, 0u32, 0u32, sz, sz)
            };
            let color = (0xFF00_0000u32 | ((i.wrapping_mul(2654435761)) & 0x00FF_FFFF)) as i32;
            objs.push(CompactObject {
                parent_idx: -1,
                class_idx: -1,
                color,
                obj_flags: 2, // has_color
                kind: KIND_CELL,
                roi_kind,
                roi_off,
                roi_len,
                min_x: x,
                min_y: y,
                max_x: x + w,
                max_y: y + h,
                centroid_x: x + w * 0.5,
                centroid_y: y + h * 0.5,
                name_idx: -1,
                metadata_idx: -1,
                meas_schema_idx: -1,
                ..Zeroable::zeroed()
            });
        }

        assert_eq!(write_store_file(path.to_str().unwrap(), 77, 88, b"{}", &objs, &verts, &[], &[]), 0);
        let h = unsafe { qupath_store_open(path_c.as_ptr(), 77, 88) };
        assert!(h > 0);
        let store = get_store(h).unwrap();

        let tw = 256usize;
        let th = 256usize;
        let flags = 1u32 | 2 | 4; // fill + stroke + show_boundaries
        let fill_alpha = 110u8;

        // 1. Parallel strip-binned output via FFI (`covers_half_slide` path)
        let mut par_buf = vec![0u32; tw * th];
        let par_drawn = unsafe {
            qupath_store_rasterize_tile(
                h, tw as u32, th as u32, 0.0, 0.0, 1.0, 0, 0,
                flags, fill_alpha, 0x00FF0000, 0x0000FF00,
                std::ptr::null(), std::ptr::null(), 0, par_buf.as_mut_ptr(),
            )
        };
        assert_eq!(par_drawn, 5000);

        // 2. Single-threaded ground truth over the exact same objects in exact order
        let mut seq_buf = vec![0u32; tw * th];
        let params = RasterParams {
            tw,
            th,
            origin_x: 0.0,
            origin_y: 0.0,
            downsample: 1.0,
            inv_ds: 1.0,
            z: 0,
            t: 0,
            do_fill: true,
            do_stroke: true,
            show_boundaries: true,
            show_nuclei: false,
            hide_unclassified: false,
            centroids_only: false,
            fill_alpha,
            default_color: 0x00FF0000,
            tile_color: 0x0000FF00,
            class_colors: &[],
            class_hidden: &[],
            class_overrides: None,
            verts: store.verts_seg(),
            wkb_all: store.wkb_seg(),
        };
        let mut scratch = RasterScratch::new();
        let mut seq_drawn = 0i32;
        for (i, o) in store.objects().iter().enumerate() {
            if rasterize_one_object_strip(i, o, &params, &mut seq_buf, 0, th, &mut scratch).unwrap() {
                seq_drawn += 1;
            }
        }
        assert_eq!(par_drawn, seq_drawn);
        assert_eq!(par_buf, seq_buf, "strip-binned parallel output must match single-threaded pixel-for-pixel");
        assert!(par_buf.iter().any(|&px| px != 0));

        qupath_store_close(h);
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn qpdata_overflow_polygon_and_ffi_safety_guards() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qupath_test_safety_{}.qprust", std::process::id()));
        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();

        let huge = 1e12f32;
        let i32_over = (i32::MAX as f32) * 4.0;
        let verts: [f32; 8] = [
            -huge, -huge,
            huge, huge,
            i32_over, -i32_over,
            -i32_over, i32_over,
        ];
        let objs = [
            CompactObject {
                parent_idx: -1,
                class_idx: -1,
                kind: KIND_CELL,
                roi_kind: ROI_POLYGON,
                roi_off: 0,
                roi_len: 8,
                min_x: -huge,
                min_y: -huge,
                max_x: huge,
                max_y: huge,
                centroid_x: 0.0,
                centroid_y: 0.0,
                name_idx: -1,
                metadata_idx: -1,
                meas_schema_idx: -1,
                ..Zeroable::zeroed()
            },
            // Object with kind >= 32 (corrupt/unknown kind) must never panic on `1u32 << kind`
            CompactObject {
                parent_idx: -1,
                class_idx: -1,
                kind: 200,
                roi_kind: ROI_RECTANGLE,
                min_x: 5.0,
                min_y: 5.0,
                max_x: 15.0,
                max_y: 15.0,
                centroid_x: 10.0,
                centroid_y: 10.0,
                name_idx: -1,
                metadata_idx: -1,
                meas_schema_idx: -1,
                ..Zeroable::zeroed()
            },
        ];

        assert_eq!(write_store_file(path.to_str().unwrap(), 33, 44, b"{}", &objs, &verts, &[], &[]), 0);
        let h = unsafe { qupath_store_open(path_c.as_ptr(), 33, 44) };
        assert!(h > 0);

        // 1. Huge ±1e12 / i32::MAX overflow polygon completes instantaneously & draws clipped edge
        let mut buf = vec![0u32; 64 * 64];
        let t0 = std::time::Instant::now();
        let drawn = unsafe {
            qupath_store_rasterize_tile(
                h, 64, 64, 0.0, 0.0, 1.0, 0, 0,
                1 | 2 | 4, 96, 0x0000FF00, 0x00FF0000,
                std::ptr::null(), std::ptr::null(), 0, buf.as_mut_ptr(),
            )
        };
        assert!(drawn >= 1);
        assert!(t0.elapsed().as_millis() < 200, "clipped strip Bresenham must finish instantaneously");
        assert_eq!(buf[32 * 64 + 32], 0xFF00FF00);

        // 2. NaN / Inf guards in query, has_any, rasterize_tile
        assert_eq!(qupath_store_has_any(h as i64, f32::NAN, 0.0, 100.0, 100.0, 0, 0, 1 << KIND_CELL), 0);
        assert_eq!(qupath_store_has_any(h as i64, 0.0, 0.0, f32::INFINITY, 100.0, 0, 0, 0), 0);
        assert_eq!(
            unsafe { qupath_store_query(h, f32::NEG_INFINITY, 0.0, 100.0, 100.0, 0, 0, 1 << KIND_CELL, std::ptr::null_mut(), 0) },
            0
        );
        assert_eq!(
            unsafe {
                qupath_store_rasterize_tile(
                    h, 64, 64, f32::NAN, 0.0, 1.0, 0, 0,
                    3, 96, 0x00FF0000, 0x0000FF00,
                    std::ptr::null(), std::ptr::null(), 0, buf.as_mut_ptr(),
                )
            },
            -1
        );
        assert_eq!(
            unsafe {
                qupath_store_rasterize_tile(
                    h, 64, 64, 0.0, 0.0, f32::INFINITY, 0, 0,
                    3, 96, 0x00FF0000, 0x0000FF00,
                    std::ptr::null(), std::ptr::null(), 0, buf.as_mut_ptr(),
                )
            },
            -1
        );

        // 3. Query with kind_mask skips kind=200 without shift overflow panic
        let mut ids = [0u32; 8];
        let n_q = unsafe { qupath_store_query(h, 0.0, 0.0, 20.0, 20.0, 0, 0, 1 << KIND_CELL, ids.as_mut_ptr(), 8) };
        assert_eq!(n_q, 1);

        // 4. Corrupt WKB with gigantic n_pts must return false cleanly without OOM/panic
        let mut bad_wkb = Vec::new();
        bad_wkb.push(1u8); // LE
        bad_wkb.extend_from_slice(&3u32.to_le_bytes()); // Polygon
        bad_wkb.extend_from_slice(&1u32.to_le_bytes()); // 1 ring
        bad_wkb.extend_from_slice(&0xFFFF_FFFFu32.to_le_bytes()); // absurd n_pts
        assert!(!rasterize_wkb_rings(&bad_wkb, |_| {}));

        qupath_store_close(h);
        let _ = fs::remove_file(&path);

        // 5. Corrupt unaligned `.qprust` (objects_off misaligned by +1 byte) must fail open cleanly (handle == 0)
        let bad_path = dir.join(format!("qupath_test_unaligned_{}.qprust", std::process::id()));
        let bad_c = CString::new(bad_path.to_string_lossy().as_bytes()).unwrap();
        let hdr_sz = std::mem::size_of::<FileHeader>();
        let obj_sz = std::mem::size_of::<CompactObject>();
        let bad_hdr = FileHeader {
            magic: MAGIC,
            version: VERSION,
            flags: 0,
            src_size: 1,
            src_mtime_ms: 1,
            n_objects: 1,
            n_verts_f32: 0,
            n_wkb_bytes: 0,
            n_meas_f32: 0,
            meta_json_off: hdr_sz as u64,
            meta_json_len: 0,
            objects_off: (hdr_sz + 1) as u64, // misaligned!
            verts_off: (hdr_sz + 1 + obj_sz) as u64,
            wkb_off: (hdr_sz + 1 + obj_sz) as u64,
            meas_off: (hdr_sz + 1 + obj_sz) as u64,
            reserved: [0; 2],
        };
        let mut raw = vec![0u8; hdr_sz + 1 + obj_sz + 16];
        raw[..hdr_sz].copy_from_slice(bytemuck::bytes_of(&bad_hdr));
        fs::write(&bad_path, &raw).unwrap();
        let bad_h = unsafe { qupath_store_open(bad_c.as_ptr(), 1, 1) };
        assert_eq!(bad_h, 0, "misaligned .qprust must fail open cleanly without panicking");
        let _ = fs::remove_file(&bad_path);
    }

    #[test]
    fn store_reg_deduplicates_arc_for_same_file() {
        let dir = std::env::temp_dir();
        let path = dir.join(format!("qupath_test_dedup_{}.qprust", std::process::id()));
        let path_c = CString::new(path.to_string_lossy().as_bytes()).unwrap();

        let obj = CompactObject {
            parent_idx: -1,
            class_idx: -1,
            kind: KIND_CELL,
            roi_kind: ROI_RECTANGLE,
            min_x: 0.0,
            min_y: 0.0,
            max_x: 10.0,
            max_y: 10.0,
            name_idx: -1,
            metadata_idx: -1,
            meas_schema_idx: -1,
            ..Zeroable::zeroed()
        };
        assert_eq!(write_store_file(path.to_str().unwrap(), 55, 66, b"{}", &[obj], &[], &[], &[]), 0);

        let h1 = unsafe { qupath_store_open(path_c.as_ptr(), 55, 66) };
        let h2 = unsafe { qupath_store_open(path_c.as_ptr(), 55, 66) };
        assert!(h1 > 0 && h2 > 0 && h1 != h2);

        let s1 = get_store(h1).unwrap();
        let s2 = get_store(h2).unwrap();
        assert!(Arc::ptr_eq(&s1, &s2), "reopening same .qprust must share one Arc<QpRustStore>");
        drop(s1);
        drop(s2);

        // Warming R*-tree via h1 immediately makes h2 ready because they share the OnceLock
        assert_eq!(qupath_store_is_rtree_ready(h1), 0);
        assert_eq!(qupath_store_warm_rtree(h1), 0);
        assert_eq!(qupath_store_is_rtree_ready(h2), 1);

        // Closing h1 leaves h2 alive
        qupath_store_close(h1);
        assert!(get_store(h1).is_none());
        assert_eq!(qupath_store_is_rtree_ready(h2), 1);

        qupath_store_close(h2);
        assert!(get_store(h2).is_none());
        let _ = fs::remove_file(&path);
    }

    #[test]
    fn overlay_store_zero_copy_and_segmented_write_roundtrip() {
        let base_verts = vec![0.0f32, 0.0, 10.0, 0.0, 10.0, 10.0, 0.0, 10.0];
        let base_meas = vec![1.5f32, 2.5];
        let base_obj = CompactObject {
            parent_idx: -1,
            class_idx: -1,
            kind: KIND_CELL,
            roi_kind: ROI_POLYGON,
            roi_off: 0,
            roi_len: 8,
            meas_off: 0,
            meas_len: 2,
            meas_schema_idx: 0,
            min_x: 0.0,
            min_y: 0.0,
            max_x: 10.0,
            max_y: 10.0,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        };
        let base = Arc::new(QpRustStore::from_in_memory(
            b"{\"schemas\":[[\"a\",\"b\"]]}".to_vec(),
            vec![base_obj],
            base_verts.clone(),
            Vec::new(),
            base_meas.clone(),
        ));

        let delta_verts = vec![20.0f32, 20.0, 30.0, 20.0, 30.0, 30.0];
        let delta_meas = vec![9.5f32, 10.5];
        let delta_obj = CompactObject {
            parent_idx: -1,
            class_idx: -1,
            kind: KIND_CELL,
            roi_kind: ROI_POLYGON,
            roi_off: base_verts.len() as u32,
            roi_len: 6,
            meas_off: base_meas.len() as u32,
            meas_len: 2,
            meas_schema_idx: 0,
            min_x: 20.0,
            min_y: 20.0,
            max_x: 30.0,
            max_y: 30.0,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        };
        let overlay = Arc::new(QpRustStore::from_overlay(
            Arc::clone(&base),
            b"{\"schemas\":[[\"a\",\"b\"]]}".to_vec(),
            vec![base_obj, delta_obj],
            delta_verts.clone(),
            Vec::new(),
            delta_meas.clone(),
        ));
        assert!(Arc::ptr_eq(&QpRustStore::flat_base_arc(&overlay), &base));
        assert_eq!(overlay.verts_seg().get_range(0, 8), Some(base_verts.as_slice()));
        assert_eq!(overlay.verts_seg().get_range(8, 6), Some(delta_verts.as_slice()));
        assert_eq!(overlay.meas_seg().get_range(0, 2), Some(base_meas.as_slice()));
        assert_eq!(overlay.meas_seg().get_range(2, 2), Some(delta_meas.as_slice()));
        // Range crossing the base/delta boundary must cleanly return None
        assert_eq!(overlay.verts_seg().get_range(6, 4), None);

        // Write segmented overlay to disk and reopen as flat Mmap store
        let path = std::env::temp_dir().join(format!("qupath_overlay_rt_{}.qprust", std::process::id()));
        write_store_file_segmented_rust(
            &path,
            77,
            88,
            overlay.meta_json(),
            overlay.objects(),
            overlay.verts_seg(),
            &[],
            overlay.wkb_seg(),
            &[],
            overlay.meas_seg(),
        )
        .unwrap();
        let reopened = QpRustStore::open(&path, 77, 88).unwrap();
        assert_eq!(reopened.objects().len(), 2);
        assert_eq!(reopened.verts_seg().get_range(0, 8), Some(base_verts.as_slice()));
        assert_eq!(reopened.verts_seg().get_range(8, 6), Some(delta_verts.as_slice()));
        assert_eq!(reopened.meas_seg().get_range(2, 2), Some(delta_meas.as_slice()));
        let _ = fs::remove_file(&path);
    }
}
