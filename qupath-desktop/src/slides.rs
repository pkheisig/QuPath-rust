// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Lazy slide manager with LRU `TiffHandle` & `QpRustStore` lifecycle, live mutable annotation
//! and cell-classification overlay state, background neighbor preloading (yielding cleanly during
//! foreground tile reads), per-slide display settings persistence, and lossless `.qpdata` saving.

use bytemuck::Zeroable;
use parking_lot::{Mutex, RwLock};
use qupath_rust_core::cache::{self, OverviewData};
use qupath_rust_core::compositor::composite_overview_subregion;
use qupath_rust_core::qpdata::{
    patch_store_source_meta, write_store_file_segmented_rust, CompactObject, QpRustStore,
    SegmentedSlice, KIND_ANNOTATION, KIND_CELL, KIND_DETECTION, KIND_ROOT, KIND_TILE, ROI_ELLIPSE,
    ROI_LINE, ROI_NONE, ROI_POINTS, ROI_POLYGON, ROI_POLYLINE, ROI_RECTANGLE, ROI_WKB_GEOMETRY,
};
use rayon::prelude::*;
use qupath_rust_core::qpdata_transcode::transcode_qpdata_to_qprust;
use qupath_rust_core::qpdata_write::write_store_to_qpdata;
use qupath_rust_core::tiff::{
    evict_handle_caches, file_identity_hash_for, next_tiff_handle_id, RawTileArcs, RawTileResult,
    TiffHandle, PIXEL_FLOAT32, PIXEL_UINT16, PIXEL_UINT8,
};
use rand::TryRngCore;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Instant, UNIX_EPOCH};

use crate::classifier::{deterministic_class_color, run_classifier_on_store, ClassSpec, ParsedClassifier};
use crate::geometry::{
    compute_roi_metrics, ellipse_ring_from_bounds, encode_wkb_rings, flat_verts_to_ring,
    is_area_roi_kind, parse_wkb_all_rings, rect_ring_from_bounds,
    rings_area_and_bbox, roi_kind_to_wire_str, threshold_overview_contours, Ring,
    ELLIPSE_RING_SEGMENTS,
};
use crate::png_enc::encode_argb_to_png_rgb8;
use crate::project::{LoadedProject, ProjectEntry};

fn max_open_slides_lru() -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if cache::detect_system_ram_bytes().is_some_and(|b| b >= 16 * GIB) {
        32
    } else {
        2
    }
}

/// Cap heavy in-RAM object stores (`.qprust` mmaps, sharded R*-trees, parsed annotations)
/// independently of lightweight `OpenedSlide` metadata handles so stepping through 20+ mIHC
/// slides stays `< 30 ms` while keeping PrivateBytes bounded (~4 slides' R*-trees on >=16 GiB).
fn max_loaded_stores_lru() -> usize {
    const GIB: u64 = 1024 * 1024 * 1024;
    if cache::detect_system_ram_bytes().is_some_and(|b| b >= 16 * GIB) {
        4
    } else {
        2
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FastLevelMeta {
    pub level: usize,
    pub downsample: f64,
    pub width: u32,
    pub height: u32,
    pub tiles_x: u32,
    pub tiles_y: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SlideFastMeta {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub pixel_width_microns: Option<f64>,
    pub pixel_height_microns: Option<f64>,
    pub size_c: u32,
    pub size_z: u32,
    pub size_t: u32,
    pub pixel_type: String,
    pub is_rgb: bool,
    pub levels: Vec<FastLevelMeta>,
    pub overview_level: usize,
    pub file_len: u64,
    pub mtime_nanos: u128,
    pub file_identity_hash: String,
    pub default_channels: Vec<ChannelDisplay>,
}

impl SlideFastMeta {
    fn from_tiff(tiff: &TiffHandle, default_channels: Vec<ChannelDisplay>) -> Self {
        let m = tiff.meta();
        let levels = m
            .levels
            .iter()
            .enumerate()
            .map(|(level, l)| {
                let (tiles_x, tiles_y) = tiff.tiles_grid(level).unwrap_or((1, 1));
                FastLevelMeta {
                    level,
                    downsample: l.downsample,
                    width: l.width,
                    height: l.height,
                    tiles_x,
                    tiles_y,
                }
            })
            .collect();
        Self {
            width: m.width,
            height: m.height,
            tile_width: m.tile_width,
            tile_height: m.tile_height,
            pixel_width_microns: m.pixel_width_microns,
            pixel_height_microns: m.pixel_height_microns,
            size_c: m.size_c,
            size_z: m.size_z,
            size_t: m.size_t,
            pixel_type: m.pixel_type.clone(),
            is_rgb: m.is_rgb,
            levels,
            overview_level: tiff.preferred_overview_level(),
            file_len: tiff.file_len(),
            mtime_nanos: tiff.mtime_nanos(),
            file_identity_hash: tiff.file_identity_hash(),
            default_channels,
        }
    }

    pub fn tiles_grid(&self, level: usize) -> Option<(u32, u32)> {
        self.levels.get(level).map(|l| (l.tiles_x, l.tiles_y))
    }
}

fn load_fast_meta_disk(
    image_path: &str,
    file_len: u64,
    mtime_nanos: u128,
    series: usize,
) -> Option<SlideFastMeta> {
    let p = cache::meta_cache_path(image_path, file_len, mtime_nanos, series)?;
    let bytes = fs::read(cache::normalize_os_path(&p)).ok()?;
    serde_json::from_slice::<SlideFastMeta>(&bytes).ok()
}

fn save_fast_meta_disk(image_path: &str, series: usize, meta: &SlideFastMeta) {
    let Some(p) = cache::meta_cache_path(image_path, meta.file_len, meta.mtime_nanos, series) else {
        return;
    };
    let os_p = cache::normalize_os_path(&p);
    if let Some(parent) = os_p.parent() {
        let _ = fs::create_dir_all(parent);
    }
    let tmp = os_p.with_extension(format!("json.{}.tmp", std::process::id()));
    if let Ok(bytes) = serde_json::to_vec(meta) {
        if fs::write(&tmp, bytes).is_ok() {
            let _ = fs::rename(&tmp, &os_p);
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelDisplay {
    pub index: usize,
    pub name: String,
    pub color: i32,
    pub min: f64,
    pub max: f64,
    pub visible: bool,
}

#[derive(Clone, Debug)]
pub struct LiveAnnotation {
    pub id: String,
    pub uuid_hi: u64,
    pub uuid_lo: u64,
    pub name: Option<String>,
    pub class_name: Option<String>,
    pub color: i32,
    pub locked: bool,
    pub z: i32,
    pub t: i32,
    pub roi_kind: u8,
    pub rings: Vec<Ring>,
    pub hole_flags: Vec<bool>,
    pub area_px: f64,
    pub perimeter_px: f64,
    pub bbox: [f32; 4],
    pub centroid: [f32; 2],
    pub measurements: Vec<(String, f32)>,
    /// Exact `[x, y, width, height]` preserved for `ROI_RECTANGLE` / `ROI_ELLIPSE` so unrelated
    /// saves never introduce `f32` `(x + w) - x` or polygonization drift.
    pub roi_bounds: Option<[f32; 4]>,
    /// Exact raw OGC WKB bytes preserved for unmodified `ROI_WKB_GEOMETRY` annotations so
    /// unrelated edits never suffer `f64 -> f32 -> f64` precision loss or lose holes/geometry.
    pub raw_wkb: Option<Vec<u8>>,
    /// Preserved index into `StoreMetaParsed::metadatas` (`-1` if none).
    pub metadata_idx: i32,
    /// Whether `CompactObject::obj_flags` bit 1 (explicit custom color) is set.
    pub has_custom_color: bool,
    /// Preserved slice pointer into `QpRustStore::meas_seg()` (`-1` if none).
    pub meas_schema_idx: i32,
    pub meas_off: u32,
    pub meas_len: u32,
}

impl Default for LiveAnnotation {
    fn default() -> Self {
        Self {
            id: String::new(),
            uuid_hi: 0,
            uuid_lo: 0,
            name: None,
            class_name: None,
            color: 0xFFFF_D700u32 as i32,
            locked: false,
            z: 0,
            t: 0,
            roi_kind: ROI_POLYGON,
            rings: Vec::new(),
            hole_flags: Vec::new(),
            area_px: 0.0,
            perimeter_px: 0.0,
            bbox: [0.0; 4],
            centroid: [0.0; 2],
            measurements: Vec::new(),
            roi_bounds: None,
            raw_wkb: None,
            metadata_idx: -1,
            has_custom_color: true,
            meas_schema_idx: -1,
            meas_off: 0,
            meas_len: 0,
        }
    }
}

impl LiveAnnotation {
    pub fn roi_type_str(&self) -> &'static str {
        roi_kind_to_wire_str(self.roi_kind)
    }

    pub fn recompute_metrics(&mut self) {
        let m = compute_roi_metrics(
            self.roi_kind,
            &self.rings,
            Some(&self.hole_flags),
            self.roi_bounds,
        );
        self.area_px = m.area_px;
        self.perimeter_px = m.perimeter_px;
        self.bbox = m.bbox;
        self.centroid = m.centroid;
    }
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[allow(non_snake_case)]
pub struct StoreMetaParsed {
    #[serde(default)]
    pub imageType: Option<String>,
    #[serde(default)]
    pub serverBuilderJson: Option<String>,
    #[serde(default)]
    pub stainsJson: Option<String>,
    #[serde(default)]
    pub workflowJson: Option<String>,
    #[serde(default)]
    pub properties: Option<serde_json::Map<String, Value>>,
    #[serde(default)]
    pub serializedPropertiesBase64: Option<String>,
    #[serde(default)]
    pub classes: Vec<StoreClassEntry>,
    #[serde(default)]
    pub measSchemas: Vec<Vec<String>>,
    #[serde(default)]
    pub names: Vec<String>,
    #[serde(default)]
    pub metadatas: Vec<HashMap<String, String>>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
pub struct StoreClassEntry {
    pub name: String,
    #[serde(default)]
    pub color: Option<i32>,
}

pub struct LiveSlideState {
    pub(crate) history: crate::history::History,
    pub classes: Vec<ClassSpec>,
    /// Per-object live `class_idx` matching `store.objects()` length (or empty if no store).
    pub object_class_overrides: Vec<i32>,
    pub annotations: Vec<LiveAnnotation>,
    pub channels: Vec<ChannelDisplay>,
    pub dirty: bool,
    /// Monotonic counter incremented on every annotation/classification/store change (invalidates
    /// cached counts and prevents mid-save edits from having `dirty` cleared prematurely).
    pub edit_gen: u64,
}

pub struct OpenedSlide {
    pub index: usize,
    pub entry: ProjectEntry,
    pub handle_id: u64,
    pub fast_meta: SlideFastMeta,
    tiff_slot: RwLock<Option<Arc<TiffHandle>>>,
    tiff_load_lock: Mutex<()>,
    // Canonical lock hierarchy (never invert): `store` -> `store_meta` -> `qprust_path` -> `live` -> `counts_cache`.
    pub store: RwLock<Option<Arc<QpRustStore>>>,
    pub store_meta: RwLock<StoreMetaParsed>,
    pub qprust_path: RwLock<Option<PathBuf>>,
    store_loaded: AtomicBool,
    store_load_lock: Mutex<()>,
    /// Serializes `save_slide` and `classify_slide` so `object_class_overrides` can never
    /// become misaligned with `store.objects()` across a store rebuild/swap.
    pub(crate) store_mutate_lock: Mutex<()>,
    store_pins: AtomicU64,
    pub live: RwLock<LiveSlideState>,
    pub(crate) counts_cache: RwLock<Option<(u64, usize, Value, Vec<Value>)>>,
    pub stats_applied: AtomicBool,
    last_used: AtomicU64,
}

/// RAII guard preventing `unload_store_if_clean` from unloading an active slide's object store
/// and annotations during an in-flight edit, classification, tissue detection, or save.
pub struct StorePinGuard<'a>(&'a OpenedSlide);

impl Drop for StorePinGuard<'_> {
    fn drop(&mut self) {
        self.0.store_pins.fetch_sub(1, Ordering::SeqCst);
    }
}

impl OpenedSlide {
    #[inline]
    pub fn meta(&self) -> &SlideFastMeta {
        &self.fast_meta
    }

    #[inline]
    pub fn file_identity_hash(&self) -> &str {
        &self.fast_meta.file_identity_hash
    }

    #[inline]
    pub fn is_store_loaded(&self) -> bool {
        self.store_loaded.load(Ordering::Acquire)
    }

    #[inline]
    pub fn is_store_pinned(&self) -> bool {
        self.store_pins.load(Ordering::Acquire) > 0
    }

    /// Pin this slide's object store against LRU unloading and ensure `.qpdata`/`.qprust` +
    /// annotations are loaded before returning. Incrementing `store_pins` BEFORE calling
    /// `ensure_store_loaded()` guarantees `unload_store_if_clean` (which re-checks `store_pins`
    /// under `store_load_lock`) can never wipe live state during an in-flight edit/classify/save.
    pub fn pin_store(&self) -> StorePinGuard<'_> {
        self.store_pins.fetch_add(1, Ordering::SeqCst);
        let guard = StorePinGuard(self);
        self.ensure_store_loaded();
        guard
    }

    /// Return the cached `TiffHandle` only if already opened (never blocks on disk/SMB I/O).
    #[inline]
    pub fn tiff_if_open(&self) -> Option<Arc<TiffHandle>> {
        self.tiff_slot.read().clone()
    }

    /// Lazily open and cache the underlying `TiffHandle` (only needed for full-res tile reads or
    /// when a slide has no cached compact preview yet).
    pub fn tiff(&self) -> Result<Arc<TiffHandle>, String> {
        if let Some(t) = self.tiff_slot.read().as_ref() {
            return Ok(Arc::clone(t));
        }
        let _guard = self.tiff_load_lock.lock();
        if let Some(t) = self.tiff_slot.read().as_ref() {
            return Ok(Arc::clone(t));
        }
        let opened = Arc::new(TiffHandle::open(&self.entry.image_path, self.entry.series)?);
        *self.tiff_slot.write() = Some(Arc::clone(&opened));
        Ok(opened)
    }

    /// Return cached `(object_counts, class_counts)` keyed by `(live.edit_gen, store_ptr)` so
    /// repeated `/info`, `/annotations`, and post-mutation responses avoid re-scanning 417k cells.
    pub fn cached_counts(
        &self,
        store: Option<&Arc<QpRustStore>>,
        live: &LiveSlideState,
    ) -> (Value, Vec<Value>) {
        let store_ptr = store.map(|s| Arc::as_ptr(s) as usize).unwrap_or(0);
        if let Some((c_gen, ptr, obj_c, cls_c)) = self.counts_cache.read().as_ref() {
            if *c_gen == live.edit_gen && *ptr == store_ptr {
                return (obj_c.clone(), cls_c.clone());
            }
        }
        let obj_c = compute_object_counts(store, live);
        let cls_c = compute_class_counts(store, live);
        *self.counts_cache.write() = Some((live.edit_gen, store_ptr, obj_c.clone(), cls_c.clone()));
        (obj_c, cls_c)
    }

    /// Ensure `.qpdata` / `.qprust` object store, classes, and annotations are loaded once.
    /// Private so every caller must go through `pin_store()`, preventing concurrent LRU unloading
    /// while a handler reads or mutates `store`/`live`.
    fn ensure_store_loaded(&self) {
        if self.store_loaded.load(Ordering::SeqCst) {
            return;
        }
        let _guard = self.store_load_lock.lock();
        if self.store_loaded.load(Ordering::SeqCst) {
            return;
        }
        let (store_opt, qprust_path_opt) = load_or_transcode_store(&self.entry);
        let store_meta = store_opt
            .as_ref()
            .and_then(|s| serde_json::from_slice::<StoreMetaParsed>(s.meta_json()).ok())
            .unwrap_or_default();
        let classes: Vec<ClassSpec> = store_meta
            .classes
            .iter()
            .map(|c| ClassSpec {
                name: c.name.clone(),
                color: c.color.unwrap_or_else(|| deterministic_class_color(&c.name)),
            })
            .collect();
        let annotations = if let Some(ref store) = store_opt {
            extract_annotations_from_store(store, &store_meta, &classes)
        } else {
            Vec::new()
        };
        let bg_rtree = store_opt.clone();
        *self.store.write() = store_opt;
        *self.store_meta.write() = store_meta;
        *self.qprust_path.write() = qprust_path_opt;
        {
            let mut live = self.live.write();
            if !live.dirty {
                live.classes = classes;
                live.annotations = annotations;
                live.edit_gen = live.edit_gen.wrapping_add(1);
            }
        }
        self.store_loaded.store(true, Ordering::SeqCst);
        if let Some(store_arc) = bg_rtree {
            let idx = self.index;
            std::thread::Builder::new()
                .name(format!("qupath-rtree-{idx}"))
                .spawn(move || {
                    store_arc.warm_rtree();
                })
                .ok();
        }
    }

    /// Drop heavy object-store state (`.qprust` Arc, R*-tree, parsed annotations) for an inactive
    /// non-dirty, unpinned slide while keeping its lightweight `SlideFastMeta` and `PREVIEW_RAM` hot.
    ///
    /// Uses a SeqCst Dekker handshake with `pin_store()` (`store_loaded = false` BEFORE checking
    /// `store_pins`, paired with `store_pins += 1` BEFORE reading `store_loaded`) under
    /// `store_load_lock`, so no concurrent pinned edit/classify/save can ever race with an unload.
    pub fn unload_store_if_clean(&self) -> bool {
        if !self.store_loaded.load(Ordering::SeqCst) || self.store_pins.load(Ordering::SeqCst) > 0 {
            return false;
        }
        let _guard = self.store_load_lock.lock();
        if !self.store_loaded.load(Ordering::SeqCst) {
            return false;
        }
        // Step 1 (Dekker): advertise unloaded BEFORE checking pins/dirty.
        self.store_loaded.store(false, Ordering::SeqCst);
        // Step 2: check pins and dirty; abort and restore `store_loaded = true` if busy or dirty.
        if self.store_pins.load(Ordering::SeqCst) > 0 {
            self.store_loaded.store(true, Ordering::SeqCst);
            return false;
        }
        {
            let mut live = self.live.write();
            if live.dirty || self.store_pins.load(Ordering::SeqCst) > 0 {
                self.store_loaded.store(true, Ordering::SeqCst);
                return false;
            }
            live.history = Default::default();
            live.annotations.clear();
            live.annotations.shrink_to_fit();
            live.classes.clear();
            live.classes.shrink_to_fit();
            live.object_class_overrides.clear();
            live.object_class_overrides.shrink_to_fit();
            live.edit_gen = live.edit_gen.wrapping_add(1);
        }
        *self.counts_cache.write() = None;
        let old_store = self.store.write().take();
        *self.store_meta.write() = StoreMetaParsed::default();
        *self.qprust_path.write() = None;
        drop(old_store);
        true
    }

    #[cfg(test)]
    pub(crate) fn new_for_test(qpdata_path: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            index: 0,
            entry: ProjectEntry {
                index: 0,
                id: "test-slide".to_string(),
                name: "TestSlide".to_string(),
                image_path: String::new(),
                series: 0,
                qpdata_path: Some(qpdata_path.to_string_lossy().into_owned()),
                has_qpdata: qpdata_path.is_file(),
                metadata: std::collections::BTreeMap::new(),
                channel_names: Vec::new(),
                expected_width: None,
                expected_height: None,
            },
            handle_id: next_tiff_handle_id(),
            fast_meta: SlideFastMeta {
                width: 1000,
                height: 1000,
                tile_width: 256,
                tile_height: 256,
                pixel_width_microns: Some(0.5),
                pixel_height_microns: Some(0.5),
                size_c: 1,
                size_z: 4,
                size_t: 4,
                pixel_type: "UINT8".to_string(),
                is_rgb: false,
                levels: vec![FastLevelMeta {
                    level: 0,
                    downsample: 1.0,
                    width: 1000,
                    height: 1000,
                    tiles_x: 4,
                    tiles_y: 4,
                }],
                overview_level: 0,
                file_len: 0,
                mtime_nanos: 0,
                file_identity_hash: "test-slide-hash".to_string(),
                default_channels: Vec::new(),
            },
            tiff_slot: RwLock::new(None),
            tiff_load_lock: Mutex::new(()),
            store: RwLock::new(None),
            store_meta: RwLock::new(StoreMetaParsed::default()),
            qprust_path: RwLock::new(None),
            store_loaded: AtomicBool::new(false),
            store_load_lock: Mutex::new(()),
            store_mutate_lock: Mutex::new(()),
            store_pins: AtomicU64::new(0),
            live: RwLock::new(LiveSlideState {
                history: Default::default(),
                classes: Vec::new(),
                object_class_overrides: Vec::new(),
                annotations: Vec::new(),
                channels: Vec::new(),
                dirty: false,
                edit_gen: 0,
            }),
            counts_cache: RwLock::new(None),
            stats_applied: AtomicBool::new(true),
            last_used: AtomicU64::new(1),
        })
    }
}

impl Drop for OpenedSlide {
    fn drop(&mut self) {
        evict_handle_caches(self.handle_id);
    }
}

enum PrefetchJob {
    WarmTiff {
        slide: Arc<OpenedSlide>,
    },
    Halo {
        slide: Arc<OpenedSlide>,
        level: usize,
        tx0: u32,
        ty0: u32,
        tx1: u32,
        ty1: u32,
        z: u32,
        t: u32,
        channels: Vec<u32>,
    },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectCommitError {
    Superseded,
    DirtySlides,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProjectAppendError {
    ProjectChanged,
    EntryCountMismatch,
}

pub struct SlideManager {
    pub(crate) data_dir: PathBuf,
    project: RwLock<Option<LoadedProject>>,
    project_open_gen: AtomicU64,
    active_project_gen: AtomicU64,
    client_open_seq: Mutex<(Option<String>, u64)>,
    slides: Mutex<HashMap<usize, Arc<OpenedSlide>>>,
    lru_tick: AtomicU64,
    last_fg_slide: AtomicU64,
    fg_active_tiles: AtomicU64,
    preloading_set: Mutex<HashSet<usize>>,
    preloaded_done: Mutex<HashSet<usize>>,
    prefetch_slot: Arc<(std::sync::Mutex<Option<PrefetchJob>>, std::sync::Condvar)>,
}

impl SlideManager {
    pub fn new(data_dir: PathBuf) -> Self {
        let prefetch_slot = Arc::new((std::sync::Mutex::new(None::<PrefetchJob>), std::sync::Condvar::new()));
        let slot_bg = Arc::clone(&prefetch_slot);
        let _ = std::thread::Builder::new()
            .name("qupath-halo-prefetch".into())
            .spawn(move || loop {
                let job = {
                    let (lock, cv) = &*slot_bg;
                    let mut g = match lock.lock() {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                    while g.is_none() {
                        g = match cv.wait(g) {
                            Ok(g) => g,
                            Err(_) => return,
                        };
                    }
                    g.take()
                };
                let Some(mut job) = job else { continue };
                // Brief debounce so rapid pan/zoom/B&C requests never contend with background warming.
                std::thread::sleep(std::time::Duration::from_millis(45));
                if let Ok(mut g) = slot_bg.0.lock() {
                    if let Some(newer) = g.take() {
                        job = newer;
                    }
                }
                let mut waited = 0u32;
                while cache::is_foreground_busy() && waited < 200 {
                    std::thread::sleep(std::time::Duration::from_millis(2));
                    waited += 2;
                }
                if cache::is_foreground_busy() {
                    continue;
                }
                match job {
                    PrefetchJob::WarmTiff { slide } => {
                        if slide.tiff_if_open().is_none() {
                            let _ = slide.tiff();
                        }
                    }
                    PrefetchJob::Halo {
                        slide,
                        level,
                        tx0,
                        ty0,
                        tx1,
                        ty1,
                        z,
                        t,
                        channels,
                    } => {
                        if let Ok(tiff) = slide.tiff() {
                            let _ = tiff.warm_tiles_region(
                                slide.handle_id,
                                level,
                                tx0,
                                ty0,
                                tx1,
                                ty1,
                                z,
                                t,
                                &channels,
                            );
                        }
                    }
                }
            });
        Self {
            data_dir,
            project: RwLock::new(None),
            project_open_gen: AtomicU64::new(0),
            active_project_gen: AtomicU64::new(0),
            client_open_seq: Mutex::new((None, 0)),
            slides: Mutex::new(HashMap::new()),
            lru_tick: AtomicU64::new(1),
            last_fg_slide: AtomicU64::new(u64::MAX),
            fg_active_tiles: AtomicU64::new(0),
            preloading_set: Mutex::new(HashSet::new()),
            preloaded_done: Mutex::new(HashSet::new()),
            prefetch_slot,
        }
    }

    pub(crate) fn foreground_index(&self) -> Option<usize> {
        let index = self.last_fg_slide.load(Ordering::Acquire);
        (index != u64::MAX).then_some(index as usize)
    }

    pub fn current_project(&self) -> Option<LoadedProject> {
        self.project.read().clone()
    }

    /// Snapshot the currently active project together with its monotonic commit generation.
    /// Reading both under the project read lock guarantees a consistent `(active_project_gen, LoadedProject)`
    /// identity pair across concurrent project switches.
    pub fn current_project_with_gen(&self) -> Option<(u64, LoadedProject)> {
        let guard = self.project.read();
        let proj = guard.as_ref()?.clone();
        let proj_gen = self.active_project_gen.load(Ordering::Acquire);
        Some((proj_gen, proj))
    }

    /// Returns `true` if any currently open slide has unsaved annotation or classification edits.
    pub fn has_dirty_slides(&self) -> bool {
        self.slides.lock().values().any(|s| s.live.read().dirty)
    }

    pub(crate) fn dirty_slides(&self) -> Vec<Arc<OpenedSlide>> {
        let mut slides: Vec<_> = self.slides.lock().values().filter(|s| s.live.read().dirty).cloned().collect();
        slides.sort_by_key(|s| s.index);
        slides
    }

    /// Ensure at most `max_loaded_stores_lru()` non-dirty slides retain heavy `.qprust` stores,
    /// R*-trees, and annotation vectors in RAM while preserving all lightweight `OpenedSlide`
    /// handles (`SlideFastMeta` + `PREVIEW_RAM`) for sub-30 ms stepping.
    pub fn trim_loaded_stores(&self, keep_idx: usize) {
        let cap = max_loaded_stores_lru();
        let to_unload: Vec<Arc<OpenedSlide>> = {
            let map = self.slides.lock();
            let mut loaded: Vec<(u64, usize, Arc<OpenedSlide>)> = map
                .iter()
                .filter(|(_, s)| s.is_store_loaded())
                .map(|(&k, s)| (s.last_used.load(Ordering::Relaxed), k, Arc::clone(s)))
                .collect();
            if loaded.len() <= cap {
                return;
            }
            loaded.sort_by_key(|(tick, _, _)| *tick);
            let mut excess = loaded.len().saturating_sub(cap);
            let mut out = Vec::new();
            for (_, k, s) in loaded {
                if excess == 0 {
                    break;
                }
                if k == keep_idx || s.is_store_pinned() || s.live.read().dirty {
                    continue;
                }
                out.push(s);
                excess -= 1;
            }
            out
        };
        for s in to_unload {
            s.unload_store_if_clean();
        }
    }

    /// Claim a server-allocated generation token for a project open/pick operation.
    /// Ordering by `(client_id, client_seq)` is scoped to a single frontend page session so
    /// `--project` startup opens, page reloads, or second windows starting at `seq = 1` never
    /// clash with prior opens, while out-of-order requests from the same page session are rejected.
    pub fn begin_project_open(&self, client_id: Option<&str>, client_seq: Option<u64>) -> Option<u64> {
        if let (Some(cid), Some(seq)) = (client_id.filter(|s| !s.is_empty()), client_seq.filter(|&s| s > 0)) {
            let mut guard = self.client_open_seq.lock();
            if guard.0.as_deref() == Some(cid) {
                if guard.1 >= seq {
                    return None;
                }
                guard.1 = seq;
            } else {
                guard.0 = Some(cid.to_string());
                guard.1 = seq;
            }
            let open_gen = self.project_open_gen.fetch_add(1, Ordering::AcqRel) + 1;
            return Some(open_gen);
        }
        Some(self.project_open_gen.fetch_add(1, Ordering::AcqRel) + 1)
    }

    /// Commit `proj` only if `open_gen` is still the latest project-open generation AND no open
    /// slide currently has unsaved edits (checked atomically under `project` write + `slides` lock
    /// so concurrent edits or overlapping opens can never silently discard unsaved work or clobber
    /// a newer project).
    pub fn commit_project_if_latest_clean(
        &self,
        open_gen: u64,
        proj: LoadedProject,
    ) -> Result<(), ProjectCommitError> {
        let old: Vec<Arc<OpenedSlide>> = {
            let mut p = self.project.write();
            if self.project_open_gen.load(Ordering::Acquire) != open_gen {
                return Err(ProjectCommitError::Superseded);
            }
            let mut map = self.slides.lock();
            if map.values().any(|s| s.live.read().dirty) {
                return Err(ProjectCommitError::DirtySlides);
            }
            *p = Some(proj);
            self.active_project_gen.fetch_add(1, Ordering::AcqRel);
            map.drain().map(|(_, v)| v).collect()
        };
        self.last_fg_slide.store(u64::MAX, Ordering::Release);
        self.preloading_set.lock().clear();
        self.preloaded_done.lock().clear();
        drop(old);
        Ok(())
    }

    /// Commit `proj` only if `open_gen` is still the latest project-open generation and no open
    /// slide has unsaved edits.
    pub fn commit_project_if_latest(&self, open_gen: u64, proj: LoadedProject) -> bool {
        self.commit_project_if_latest_clean(open_gen, proj).is_ok()
    }

    /// Safely append newly added entries to the currently active project in-place without draining
    /// `self.slides`, retaining all existing live `OpenedSlide` handles, dirty edits, foreground
    /// index, and accurate metadata (`classes`, `classifiers`, `has_qpdata`).
    ///
    /// Rechecks project identity (`expected_project_gen`, `expected_path`, non-standalone) and the
    /// existing entry prefix atomically under the project write lock, then bumps `project_open_gen`
    /// so any stale background warmer exits before caching superseded project state.
    pub fn append_project_entries(
        &self,
        expected_project_gen: u64,
        expected_path: &str,
        expected_prev_count: usize,
        reloaded: LoadedProject,
    ) -> Result<(u64, LoadedProject), ProjectAppendError> {
        let mut guard = self.project.write();
        let Some(cur) = guard.as_mut() else {
            return Err(ProjectAppendError::ProjectChanged);
        };
        if self.active_project_gen.load(Ordering::Acquire) != expected_project_gen
            || cur.is_standalone
            || cur.path != expected_path
        {
            return Err(ProjectAppendError::ProjectChanged);
        }
        if cur.entries.len() != expected_prev_count || reloaded.entries.len() < expected_prev_count {
            return Err(ProjectAppendError::EntryCountMismatch);
        }
        for (existing, reloaded_existing) in cur.entries.iter().zip(reloaded.entries.iter()) {
            if existing.index != reloaded_existing.index || existing.id != reloaded_existing.id {
                return Err(ProjectAppendError::EntryCountMismatch);
            }
        }

        let project_dir = Path::new(&cur.dir);
        let classes_on_disk = project_dir.join("classifiers").join("classes.json").is_file();
        let classifiers_dir_on_disk = project_dir
            .join("classifiers")
            .join("object_classifiers")
            .is_dir();
        if classes_on_disk || cur.classes.is_empty() {
            cur.classes = reloaded.classes;
        }
        if classifiers_dir_on_disk || cur.classifiers.is_empty() {
            cur.classifiers = reloaded.classifiers;
        }
        for (dst, src) in cur.entries.iter_mut().zip(reloaded.entries.iter()) {
            dst.has_qpdata = src.has_qpdata;
        }
        cur.entries
            .extend(reloaded.entries.into_iter().skip(expected_prev_count));
        cur.legacy_tiff_hash = reloaded.legacy_tiff_hash;

        let warm_gen = self.project_open_gen.fetch_add(1, Ordering::AcqRel) + 1;
        Ok((warm_gen, cur.clone()))
    }

    /// Update enriched metadata (`classifiers`, `classes`, `has_qpdata`) on the active project
    /// only if `open_gen` still matches (never clobbering a newer project).
    pub fn update_enriched_project(&self, open_gen: u64, enriched: LoadedProject) {
        let mut p = self.project.write();
        if self.project_open_gen.load(Ordering::Acquire) != open_gen {
            return;
        }
        if let Some(cur) = p.as_mut() {
            if cur.path == enriched.path {
                cur.classifiers = enriched.classifiers;
                cur.classes = enriched.classes;
                for (dst, src) in cur.entries.iter_mut().zip(enriched.entries.iter()) {
                    if dst.id == src.id {
                        dst.has_qpdata = src.has_qpdata;
                    }
                }
            }
        }
    }

    /// Spawn a single low-priority background project warmer for `open_gen` that:
    /// 1. Enriches and NVMe-caches project metadata (classifiers/classes/has_qpdata) if needed.
    /// 2. Pre-warms lightweight `OpenedSlide` handles + compact F16 previews into `PREVIEW_RAM`
    ///    and NVMe (`meta` + `.qpprev`) for Slides `1..min(N, lru_cap)` while yielding whenever
    ///    foreground interaction is active.
    pub fn spawn_project_warmer(self: &Arc<Self>, open_gen: u64, enrich_needed: bool) {
        let mgr = Arc::clone(self);
        let _ = std::thread::Builder::new()
            .name(format!("qupath-proj-warm-{open_gen}"))
            .spawn(move || {
                // Brief grace period so Slide 0 renders first with 100% CPU & disk priority.
                std::thread::sleep(std::time::Duration::from_millis(180));
                if mgr.project_open_gen.load(Ordering::Acquire) != open_gen {
                    return;
                }
                let Some(proj) = mgr.current_project() else {
                    return;
                };
                if enrich_needed {
                    if let Some(enriched) =
                        crate::project::enrich_and_cache_project(&proj, &mgr.data_dir)
                    {
                        mgr.update_enriched_project(open_gen, enriched);
                    }
                }
                const GIB: u64 = 1024 * 1024 * 1024;
                if !cache::detect_system_ram_bytes().is_some_and(|b| b >= 16 * GIB) {
                    return;
                }
                let cap = max_open_slides_lru();
                let total = proj.entries.len().min(cap);
                for idx in 1..total {
                    if mgr.project_open_gen.load(Ordering::Acquire) != open_gen {
                        return;
                    }
                    let mut waited = 0u64;
                    while cache::is_foreground_busy() && waited < 3000 {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                        waited += 25;
                        if mgr.project_open_gen.load(Ordering::Acquire) != open_gen {
                            return;
                        }
                    }
                    let slide = if let Some(existing) = mgr.slides.lock().get(&idx).cloned() {
                        existing
                    } else {
                        let tick = mgr.lru_tick.fetch_add(1, Ordering::Relaxed);
                        let Ok(opened) =
                            mgr.open_slide_entry(idx, proj.entries[idx].clone(), tick, true)
                        else {
                            continue;
                        };
                        if mgr.project_open_gen.load(Ordering::Acquire) != open_gen {
                            return;
                        }
                        let mut map = mgr.slides.lock();
                        if mgr.project_open_gen.load(Ordering::Acquire) != open_gen {
                            return;
                        }
                        if !map.contains_key(&idx) && map.len() < cap {
                            map.insert(idx, Arc::clone(&opened));
                        }
                        opened
                    };
                    if let Ok(pv) = mgr.load_preview(&slide, 0, 0) {
                        if !slide.stats_applied.load(Ordering::Acquire) {
                            if !mgr.has_persisted_display(slide.file_identity_hash()) {
                                let mut live = slide.live.write();
                                apply_overview_stats_to_channels(&mut live.channels, &pv);
                            }
                            slide.stats_applied.store(true, Ordering::Release);
                        }
                    }
                    mgr.preloaded_done.lock().insert(idx);
                }
            });
    }

    pub fn set_project(&self, proj: LoadedProject) {
        let _open_gen = self.project_open_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let old: Vec<Arc<OpenedSlide>> = {
            let mut p = self.project.write();
            *p = Some(proj);
            self.active_project_gen.fetch_add(1, Ordering::AcqRel);
            let mut map = self.slides.lock();
            map.drain().map(|(_, v)| v).collect()
        };
        self.last_fg_slide.store(u64::MAX, Ordering::Release);
        self.preloading_set.lock().clear();
        self.preloaded_done.lock().clear();
        drop(old);
    }

    /// Lazily open slide `idx`, reusing an already-opened handle or loading from NVMe fast-meta
    /// cache (~2 ms) / TIFF. Never blocks on `.qpdata` transcoding or loading.
    pub fn get_or_open_slide(self: &Arc<Self>, idx: usize) -> Result<Arc<OpenedSlide>, String> {
        let tick = self.lru_tick.fetch_add(1, Ordering::Relaxed);
        let existing = self.slides.lock().get(&idx).cloned();
        if let Some(existing) = existing {
            existing.last_used.store(tick, Ordering::Relaxed);
            if !existing.stats_applied.load(Ordering::Acquire) {
                if !self.has_persisted_display(existing.file_identity_hash()) {
                    if let Ok(pv) = self.load_preview(&existing, 0, 0) {
                        let mut live = existing.live.write();
                        apply_overview_stats_to_channels(&mut live.channels, &pv);
                    }
                }
                existing.stats_applied.store(true, Ordering::Release);
            }
            if self.last_fg_slide.swap(idx as u64, Ordering::AcqRel) != idx as u64 {
                self.trim_loaded_stores(idx);
                self.spawn_neighbor_preload(idx);
            }
            return Ok(existing);
        }

        let entry = {
            let guard = self.project.read();
            let proj = guard
                .as_ref()
                .ok_or_else(|| "No project is currently open".to_string())?;
            proj.entries
                .get(idx)
                .cloned()
                .ok_or_else(|| format!("Slide index {idx} out of range (count {})", proj.entries.len()))?
        };

        let opened = self.open_slide_entry(idx, entry, tick, false)?;

        // Insert & enforce LRU cap (never evicting dirty slides!)
        let mut evicted = Vec::new();
        {
            let mut map = self.slides.lock();
            if let Some(race_winner) = map.get(&idx).cloned() {
                race_winner.last_used.store(tick, Ordering::Relaxed);
                return Ok(race_winner);
            }
            map.insert(idx, Arc::clone(&opened));
            let lru_cap = max_open_slides_lru();
            while map.len() > lru_cap {
                let candidate = map
                    .iter()
                    .filter(|(k, s)| **k != idx && !s.live.read().dirty)
                    .min_by_key(|(_, s)| s.last_used.load(Ordering::Relaxed))
                    .map(|(k, _)| *k);
                if let Some(ek) = candidate {
                    if let Some(old) = map.remove(&ek) {
                        evicted.push(old);
                    }
                } else {
                    break;
                }
            }
        }
        drop(evicted);

        // Background neighbor preloading (next + previous slide, >= 16 GiB RAM) that yields during foreground fetches
        self.last_fg_slide.store(idx as u64, Ordering::Release);
        self.trim_loaded_stores(idx);
        self.spawn_neighbor_preload(idx);

        Ok(opened)
    }

    fn spawn_neighbor_preload(self: &Arc<Self>, current_idx: usize) {
        const GIB: u64 = 1024 * 1024 * 1024;
        if !cache::detect_system_ram_bytes().is_some_and(|b| b >= 16 * GIB) {
            return;
        }
        let proj = self.current_project();
        let Some(proj) = proj else { return };
        let open_gen = self.project_open_gen.load(Ordering::Acquire);
        let mut neighbors = Vec::new();
        if current_idx + 1 < proj.entries.len() {
            neighbors.push(current_idx + 1);
        }
        if current_idx + 2 < proj.entries.len() {
            neighbors.push(current_idx + 2);
        }
        for n_idx in neighbors {
            if self.preloaded_done.lock().contains(&n_idx) {
                continue;
            }
            {
                let mut set = self.preloading_set.lock();
                if !set.insert(n_idx) {
                    continue;
                }
            }
            let mgr = Arc::clone(self);
            let entry = proj.entries[n_idx].clone();
            let _ = std::thread::Builder::new()
                .name(format!("qupath-preload-{n_idx}"))
                .spawn(move || {
                    std::thread::sleep(std::time::Duration::from_millis(80));
                    if mgr.project_open_gen.load(Ordering::Acquire) != open_gen {
                        mgr.preloading_set.lock().remove(&n_idx);
                        return;
                    }
                    let mut waited = 0u64;
                    while cache::is_foreground_busy() && waited < 2500 {
                        std::thread::sleep(std::time::Duration::from_millis(25));
                        waited += 25;
                    }
                    if cache::is_foreground_busy()
                        || mgr.project_open_gen.load(Ordering::Acquire) != open_gen
                    {
                        mgr.preloading_set.lock().remove(&n_idx);
                        return;
                    }
                    let slide_opt = if let Some(existing) = mgr.slides.lock().get(&n_idx).cloned() {
                        Some(existing)
                    } else {
                        let tick = mgr.lru_tick.fetch_add(1, Ordering::Relaxed);
                        mgr.open_slide_entry(n_idx, entry, tick, true).ok().map(|s| {
                            let mut map = mgr.slides.lock();
                            if mgr.project_open_gen.load(Ordering::Acquire) == open_gen
                                && !map.contains_key(&n_idx)
                                && map.len() < max_open_slides_lru()
                            {
                                map.insert(n_idx, Arc::clone(&s));
                            }
                            s
                        })
                    };
                    if let Some(slide) = slide_opt {
                        if let Ok(pv) = mgr.load_preview(&slide, 0, 0) {
                            if !slide.stats_applied.load(Ordering::Acquire) {
                                if !mgr.has_persisted_display(slide.file_identity_hash()) {
                                    let mut live = slide.live.write();
                                    apply_overview_stats_to_channels(&mut live.channels, &pv);
                                }
                                slide.stats_applied.store(true, Ordering::Release);
                            }
                        }
                    }
                    mgr.preloaded_done.lock().insert(n_idx);
                    mgr.preloading_set.lock().remove(&n_idx);
                });
        }
    }

    fn open_slide_entry(
        &self,
        idx: usize,
        entry: ProjectEntry,
        tick: u64,
        background: bool,
    ) -> Result<Arc<OpenedSlide>, String> {
        if entry.image_path.is_empty() {
            return Err(format!("Slide '{}' has no image path", entry.name));
        }

        // Fast path (~2 ms even on 50 GB SMB OME-TIFFs): validate `(len, mtime)` with a single stat
        // and load `SlideFastMeta` from local NVMe cache without walking TIFF IFDs or `.qpdata`.
        let os_path = cache::normalize_os_path(Path::new(&entry.image_path));
        let file_meta = fs::metadata(&os_path)
            .map_err(|e| format!("open failed ({}): {e}", os_path.display()))?;
        let file_len = file_meta.len();
        let mtime_nanos = cache::file_mtime_nanos(&file_meta);

        if let Some(fast_meta) =
            load_fast_meta_disk(&entry.image_path, file_len, mtime_nanos, entry.series)
        {
            let channels = self
                .load_persisted_display(&fast_meta.file_identity_hash)
                .filter(|chs| chs.len() == fast_meta.size_c as usize)
                .unwrap_or_else(|| fast_meta.default_channels.clone());
            let handle_id = next_tiff_handle_id();
            return Ok(Arc::new(OpenedSlide {
                index: idx,
                entry,
                handle_id,
                fast_meta,
                tiff_slot: RwLock::new(None),
                tiff_load_lock: Mutex::new(()),
                store: RwLock::new(None),
                store_meta: RwLock::new(StoreMetaParsed::default()),
                qprust_path: RwLock::new(None),
                store_loaded: AtomicBool::new(false),
                store_load_lock: Mutex::new(()),
                store_mutate_lock: Mutex::new(()),
                store_pins: AtomicU64::new(0),
                live: RwLock::new(LiveSlideState {
                history: Default::default(),
                    classes: Vec::new(),
                    object_class_overrides: Vec::new(),
                    annotations: Vec::new(),
                    channels,
                    dirty: false,
                    edit_gen: 0,
                }),
                counts_cache: RwLock::new(None),
                stats_applied: AtomicBool::new(true),
                last_used: AtomicU64::new(tick),
            }));
        }

        // Cold miss (first time ever opening this TIFF at this version): open TIFF, compute
        // default channel stats from compact preview/overview, and persist `SlideFastMeta` to NVMe.
        let tiff = Arc::new(TiffHandle::open(&entry.image_path, entry.series)?);
        let handle_id = next_tiff_handle_id();
        let id_hash = tiff.file_identity_hash();

        let mut default_channels = default_channels_from_tiff(&tiff);
        let mut stats_applied = false;
        if let Some(pv) = self.load_preview_for_tiff(&entry, &tiff, handle_id, 0, 0, background) {
            apply_overview_stats_to_channels(&mut default_channels, &pv);
            stats_applied = true;
        }
        let fast_meta = SlideFastMeta::from_tiff(&tiff, default_channels.clone());
        if stats_applied {
            save_fast_meta_disk(&entry.image_path, entry.series, &fast_meta);
        }

        let has_persisted = self.has_persisted_display(&id_hash);
        let channels = self
            .load_persisted_display(&id_hash)
            .filter(|chs| chs.len() == fast_meta.size_c as usize)
            .unwrap_or(default_channels);

        Ok(Arc::new(OpenedSlide {
            index: idx,
            entry,
            handle_id,
            fast_meta,
            tiff_slot: RwLock::new(Some(tiff)),
            tiff_load_lock: Mutex::new(()),
            store: RwLock::new(None),
            store_meta: RwLock::new(StoreMetaParsed::default()),
            qprust_path: RwLock::new(None),
            store_loaded: AtomicBool::new(false),
            store_load_lock: Mutex::new(()),
            store_mutate_lock: Mutex::new(()),
            store_pins: AtomicU64::new(0),
            live: RwLock::new(LiveSlideState {
                history: Default::default(),
                classes: Vec::new(),
                object_class_overrides: Vec::new(),
                annotations: Vec::new(),
                channels,
                dirty: false,
                edit_gen: 0,
            }),
            counts_cache: RwLock::new(None),
            stats_applied: AtomicBool::new(stats_applied || has_persisted),
            last_used: AtomicU64::new(tick),
        }))
    }

    fn load_preview_for_tiff(
        &self,
        entry: &ProjectEntry,
        tiff: &TiffHandle,
        handle_id: u64,
        z: u32,
        t: u32,
        background: bool,
    ) -> Option<Arc<OverviewData>> {
        let id_hash = tiff.file_identity_hash();
        if let Some(hit) = cache::get_preview_ram(&id_hash, z, t) {
            return Some(hit);
        }
        let pv_path = cache::preview_cache_path(
            &entry.image_path,
            tiff.file_len(),
            tiff.mtime_nanos(),
            entry.series,
            z,
            t,
        );
        if let Some(ref p) = pv_path {
            if let Some(pv) = cache::load_overview_disk(p) {
                let arc = Arc::new(pv);
                cache::put_preview_ram(&id_hash, z, t, Arc::clone(&arc));
                return Some(arc);
            }
        }
        let ov = if background {
            tiff.get_or_load_overview_bg(handle_id, z, t).ok()?
        } else {
            tiff.get_or_load_overview(handle_id, z, t).ok()?
        };
        let compact = Arc::new(cache::build_compact_preview(&ov, 1600));
        cache::put_preview_ram(&id_hash, z, t, Arc::clone(&compact));
        if let Some(p) = pv_path {
            cache::save_overview_disk_async(p, Arc::clone(&compact));
        }
        Some(compact)
    }

    /// Load a compact F16/<=1600px preview for `slide` without opening `TiffHandle` whenever
    /// `PREVIEW_RAM`, `.qpprev`, or `.qpov` is already cached locally on NVMe (~0.001–10 ms).
    pub fn load_preview(
        &self,
        slide: &OpenedSlide,
        z: u32,
        t: u32,
    ) -> Result<Arc<OverviewData>, String> {
        let id_hash = slide.file_identity_hash();
        if let Some(hit) = cache::get_preview_ram(id_hash, z, t) {
            return Ok(hit);
        }
        let pv_path = cache::preview_cache_path(
            &slide.entry.image_path,
            slide.fast_meta.file_len,
            slide.fast_meta.mtime_nanos,
            slide.entry.series,
            z,
            t,
        );
        if let Some(ref p) = pv_path {
            if let Some(pv) = cache::load_overview_disk(p) {
                let arc = Arc::new(pv);
                cache::put_preview_ram(id_hash, z, t, Arc::clone(&arc));
                return Ok(arc);
            }
        }
        // Check existing full `.qpov` on local NVMe directly before touching SMB TIFF!
        if let Some(ov_path) = cache::overview_cache_path(
            &slide.entry.image_path,
            slide.fast_meta.file_len,
            slide.fast_meta.mtime_nanos,
            slide.entry.series,
            z,
            t,
        ) {
            if let Some(ov) = cache::load_overview_disk(&ov_path) {
                let compact = Arc::new(cache::build_compact_preview(&ov, 1600));
                cache::put_preview_ram(id_hash, z, t, Arc::clone(&compact));
                if let Some(p) = pv_path {
                    cache::save_overview_disk_async(p, Arc::clone(&compact));
                }
                return Ok(compact);
            }
        }
        // Cold fallback: open TIFF and decode overview
        let tiff = slide.tiff()?;
        let ov = tiff.get_or_load_overview(slide.handle_id, z, t)?;
        let compact = Arc::new(cache::build_compact_preview(&ov, 1600));
        cache::put_preview_ram(id_hash, z, t, Arc::clone(&compact));
        if let Some(p) = pv_path {
            cache::save_overview_disk_async(p, Arc::clone(&compact));
        }
        Ok(compact)
    }

    /// Zero-copy foreground tile read returning `Arc<Vec<u8>>` planes directly from `TILE_RAM`.
    pub fn read_tile_foreground_arcs(
        &self,
        slide: &OpenedSlide,
        level: usize,
        tx: u32,
        ty: u32,
        z: u32,
        t: u32,
        channels: &[u32],
    ) -> Result<RawTileArcs, String> {
        let prev = self.fg_active_tiles.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            cache::set_foreground_busy(true);
        }
        struct FgGuard<'a>(&'a AtomicU64);
        impl Drop for FgGuard<'_> {
            fn drop(&mut self) {
                if self.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                    cache::set_foreground_busy(false);
                }
            }
        }
        let _guard = FgGuard(&self.fg_active_tiles);
        slide
            .tiff()?
            .read_raw_tile_arcs(slide.handle_id, level, tx, ty, z, t, channels, false)
    }

    /// Execute a foreground AVX2+FMA/NEON region composite into `out` (ARGB `u32`).
    /// When `cache_only == true`, never performs I/O and returns `Ok(false)` on cache miss.
    #[allow(clippy::too_many_arguments)]
    pub fn composite_region_foreground(
        &self,
        slide: &OpenedSlide,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        ch_indices: &[u32],
        mins: &[f32],
        maxs: &[f32],
        colors: &[u32],
        invert: bool,
        gamma: f32,
        dst_w: u32,
        dst_h: u32,
        cache_only: bool,
        out: &mut [u32],
    ) -> Result<bool, String> {
        // Fast path for overview-level viewports: composite directly from compact F16/<=1600px
        // preview (`PREVIEW_RAM` or NVMe `.qpprev`) without opening `TiffHandle` or touching
        // 89–125 MB F32 `.qpov` buffers whenever preview resolution covers the screen demand!
        if level == slide.fast_meta.overview_level {
            if let Some(lvl_meta) = slide.fast_meta.levels.get(level) {
                let pv_opt = if cache_only {
                    cache::get_preview_ram(slide.file_identity_hash(), z, t)
                } else {
                    self.load_preview(slide, z, t).ok()
                };
                if let Some(pv) = pv_opt {
                    let scale_x = (pv.width as f64) / (lvl_meta.width.max(1) as f64);
                    let scale_y = (pv.height as f64) / (lvl_meta.height.max(1) as f64);
                    let sw_f = (w as f64) * scale_x;
                    let sh_f = (h as f64) * scale_y;
                    let pv_is_full_level =
                        pv.width >= lvl_meta.width && pv.height >= lvl_meta.height;
                    let sharp_enough = pv_is_full_level
                        || (sw_f >= (dst_w as f64) * 0.90 && sh_f >= (dst_h as f64) * 0.90);
                    if sharp_enough && pv.width > 0 && pv.height > 0 {
                        let sx = ((x as f64) * scale_x).floor().max(0.0) as u32;
                        let sy = ((y as f64) * scale_y).floor().max(0.0) as u32;
                        let sw = (sw_f.round().max(1.0) as u32).min(pv.width.saturating_sub(sx).max(1));
                        let sh = (sh_f.round().max(1.0) as u32).min(pv.height.saturating_sub(sy).max(1));
                        if composite_overview_subregion(
                            &pv,
                            sx,
                            sy,
                            sw,
                            sh,
                            ch_indices,
                            mins,
                            maxs,
                            colors,
                            invert,
                            gamma,
                            dst_w,
                            dst_h,
                            out,
                        )
                        .is_ok()
                        {
                            return Ok(true);
                        }
                    }
                }
            }
        }

        if cache_only {
            let Some(tiff) = slide.tiff_if_open() else {
                return Ok(false);
            };
            return tiff.composite_tile_region_cached(
                slide.handle_id,
                level,
                x,
                y,
                w,
                h,
                z,
                t,
                ch_indices,
                mins,
                maxs,
                colors,
                invert,
                gamma,
                dst_w,
                dst_h,
                out,
            );
        }
        let prev = self.fg_active_tiles.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            cache::set_foreground_busy(true);
        }
        struct FgGuard<'a>(&'a AtomicU64);
        impl Drop for FgGuard<'_> {
            fn drop(&mut self) {
                if self.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                    cache::set_foreground_busy(false);
                }
            }
        }
        let _guard = FgGuard(&self.fg_active_tiles);
        slide.tiff()?.composite_tile_region(
            slide.handle_id,
            level,
            x,
            y,
            w,
            h,
            z,
            t,
            ch_indices,
            mins,
            maxs,
            colors,
            invert,
            gamma,
            dst_w,
            dst_h,
            out,
        )?;
        Ok(true)
    }

    /// Quietly pre-open `TiffHandle` in the background once a slide settles so the first zoom tick
    /// pays 0 ms of SMB IFD parsing. Never overwrites a pending tile-halo prefetch job.
    pub fn enqueue_tiff_warmup(&self, slide: Arc<OpenedSlide>) {
        if slide.tiff_if_open().is_some() {
            return;
        }
        let (lock, cv) = &*self.prefetch_slot;
        if let Ok(mut g) = lock.lock() {
            if matches!(*g, Some(PrefetchJob::Halo { .. })) {
                return;
            }
            *g = Some(PrefetchJob::WarmTiff { slide });
            cv.notify_one();
        }
    }

    /// Replace any pending background halo prefetch job with the latest viewport halo.
    #[allow(clippy::too_many_arguments)]
    pub fn enqueue_halo_prefetch(
        &self,
        slide: Arc<OpenedSlide>,
        level: usize,
        tx0: u32,
        ty0: u32,
        tx1: u32,
        ty1: u32,
        z: u32,
        t: u32,
        channels: Vec<u32>,
    ) {
        if channels.is_empty() {
            return;
        }
        let (lock, cv) = &*self.prefetch_slot;
        if let Ok(mut g) = lock.lock() {
            *g = Some(PrefetchJob::Halo {
                slide,
                level,
                tx0,
                ty0,
                tx1,
                ty1,
                z,
                t,
                channels,
            });
            cv.notify_one();
        }
    }

    /// Execute a foreground tile fetch while signaling `is_foreground_busy()` so background
    /// neighbor preloading yields immediately.
    pub fn read_tile_foreground(
        &self,
        slide: &OpenedSlide,
        level: usize,
        tx: u32,
        ty: u32,
        z: u32,
        t: u32,
        channels: &[u32],
    ) -> Result<RawTileResult, String> {
        let prev = self.fg_active_tiles.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            cache::set_foreground_busy(true);
        }
        struct FgGuard<'a>(&'a AtomicU64);
        impl Drop for FgGuard<'_> {
            fn drop(&mut self) {
                if self.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                    cache::set_foreground_busy(false);
                }
            }
        }
        let _guard = FgGuard(&self.fg_active_tiles);
        slide
            .tiff()?
            .read_raw_tile(slide.handle_id, level, tx, ty, z, t, channels, false)
    }

    /// Execute a foreground zero-copy tile arc read while signaling `is_foreground_busy()`.
    #[allow(clippy::too_many_arguments)]
    pub fn read_tile_arcs_foreground(
        &self,
        slide: &OpenedSlide,
        level: usize,
        tx: u32,
        ty: u32,
        z: u32,
        t: u32,
        channels: &[u32],
    ) -> Result<RawTileArcs, String> {
        let prev = self.fg_active_tiles.fetch_add(1, Ordering::AcqRel);
        if prev == 0 {
            cache::set_foreground_busy(true);
        }
        struct FgGuard<'a>(&'a AtomicU64);
        impl Drop for FgGuard<'_> {
            fn drop(&mut self) {
                if self.0.fetch_sub(1, Ordering::AcqRel) == 1 {
                    cache::set_foreground_busy(false);
                }
            }
        }
        let _guard = FgGuard(&self.fg_active_tiles);
        slide
            .tiff()?
            .read_raw_tile_arcs(slide.handle_id, level, tx, ty, z, t, channels, false)
    }

    pub fn load_overview(&self, slide: &OpenedSlide, z: u32, t: u32) -> Result<Arc<OverviewData>, String> {
        slide.tiff()?.get_or_load_overview(slide.handle_id, z, t)
    }

    /// Return a 256px thumbnail for slide `idx` WITHOUT opening `.qpdata`, spawning preloads,
    /// or evicting active slides from the LRU cache or `OVERVIEW_RAM`.
    /// When `live == true` (e.g. minimap), skips QuPath's static `thumbnail.jpg` shortcut and disk
    /// cache so the returned PNG always matches the viewer's current aspect ratio and display settings.
    pub fn get_slide_thumbnail(
        self: &Arc<Self>,
        idx: usize,
        z: u32,
        t: u32,
        live: bool,
    ) -> Result<(&'static str, Vec<u8>), String> {
        if live {
            let slide = self.get_or_open_slide(idx)?;
            let pv = self.load_preview(&slide, z, t)?;
            let channels = slide.live.read().channels.clone();
            let png = render_thumbnail_png(&pv, &channels)?;
            return Ok(("image/png", png));
        }

        let (proj_dir, is_standalone, entry) = {
            let guard = self.project.read();
            let proj = guard
                .as_ref()
                .ok_or_else(|| "No project is currently open".to_string())?;
            let ent = proj
                .entries
                .get(idx)
                .cloned()
                .ok_or_else(|| {
                    format!("Slide index {idx} out of range (count {})", proj.entries.len())
                })?;
            (PathBuf::from(&proj.dir), proj.is_standalone, ent)
        };

        // 1. Fast path: QuPath project already stores a small pre-rendered thumbnail next to data.qpdata.
        if !is_standalone && z == 0 && t == 0 {
            let entry_dir = proj_dir.join("data").join(&entry.id);
            for (fname, mime) in [("thumbnail.jpg", "image/jpeg"), ("thumbnail.png", "image/png")] {
                let p = entry_dir.join(fname);
                if let Ok(bytes) = fs::read(&p) {
                    if !bytes.is_empty() {
                        return Ok((mime, bytes));
                    }
                }
            }
        }

        // 2. If slide is already open in RAM, render from its compact preview directly (no LRU eviction).
        let open = self.slides.lock().get(&idx).cloned();
        if let Some(open) = open {
            let pv = self.load_preview(&open, z, t)?;
            let channels = open.live.read().channels.clone();
            let png = render_thumbnail_png(&pv, &channels)?;
            return Ok(("image/png", png));
        }

        // 3. Check local NVMe thumbnail cache keyed by file identity (path, len, mtime, series),
        //    plane (z, t), and persisted display hash BEFORE reading any cached PNG so saved B&C
        //    changes always invalidate stale thumbnails without needing to open the TIFF first.
        let (file_len, mtime_nanos) = fs::metadata(&entry.image_path)
            .map(|m| {
                let mt = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map(|d| d.as_nanos())
                    .unwrap_or(0);
                (m.len(), mt)
            })
            .unwrap_or((0, 0));
        let id_hash = file_identity_hash_for(&entry.image_path, file_len, mtime_nanos, entry.series);
        let disp_bytes = fs::read(self.display_prefs_path(&id_hash)).ok();
        let disp_hash = disp_bytes
            .as_deref()
            .map(|b| fnv1a_64_hex(&String::from_utf8_lossy(b)))
            .unwrap_or_else(|| "none".to_string());
        let thumb_dir = self.data_dir.join("thumbs");
        let cache_key = fnv1a_64_hex(&format!(
            "{}|len={}|mt={}|s={}|z={}|t={}|disp={}",
            entry.image_path, file_len, mtime_nanos, entry.series, z, t, disp_hash
        ));
        let cache_path = thumb_dir.join(format!("thumb_{cache_key}.png"));
        if let Ok(bytes) = fs::read(&cache_path) {
            if bytes.len() > 8 {
                return Ok(("image/png", bytes));
            }
        }

        // 4. Lightweight fallback: yield briefly to active foreground slide fetches, then read only
        //    the TIFF overview via the uncached background path (no `.qpdata` transcode, no slide
        //    LRU eviction, and no `OVERVIEW_RAM` insertion that could evict the active slide!).
        let mut waited = 0u32;
        while cache::is_foreground_busy() && waited < 600 {
            std::thread::sleep(std::time::Duration::from_millis(10));
            waited += 10;
        }
        if entry.image_path.is_empty() {
            return Err(format!("Slide '{}' has no image path", entry.name));
        }
        let tiff = TiffHandle::open(&entry.image_path, entry.series)?;
        let ov = tiff.load_overview_uncached_bg(z, t)?;
        let mut channels = disp_bytes
            .as_deref()
            .and_then(|b| serde_json::from_slice::<Vec<ChannelDisplay>>(b).ok())
            .filter(|chs| chs.len() == tiff.meta().size_c as usize)
            .unwrap_or_else(|| default_channels_from_tiff(&tiff));
        if disp_bytes.is_none() {
            apply_overview_stats_to_channels(&mut channels, &ov);
        }
        let png = render_thumbnail_png(&ov, &channels)?;

        let _ = fs::create_dir_all(&thumb_dir);
        let tmp_path = thumb_dir.join(format!("thumb_{cache_key}.{}.tmp", std::process::id()));
        if fs::write(&tmp_path, &png).is_ok() {
            let _ = fs::rename(&tmp_path, &cache_path);
        }
        Ok(("image/png", png))
    }

    fn display_prefs_path(&self, file_identity_hash: &str) -> PathBuf {
        self.data_dir
            .join("display")
            .join(format!("disp_{file_identity_hash}.json"))
    }

    fn has_persisted_display(&self, file_identity_hash: &str) -> bool {
        self.display_prefs_path(file_identity_hash).is_file()
    }

    fn load_persisted_display(&self, file_identity_hash: &str) -> Option<Vec<ChannelDisplay>> {
        let bytes = fs::read(self.display_prefs_path(file_identity_hash)).ok()?;
        serde_json::from_slice(&bytes).ok()
    }

    pub fn save_display_settings(
        &self,
        slide: &OpenedSlide,
        channels: Vec<ChannelDisplay>,
    ) -> Result<Vec<ChannelDisplay>, String> {
        let mut live = slide.live.write();
        live.channels = channels.clone();
        let path = self.display_prefs_path(slide.file_identity_hash());
        if let Some(parent) = path.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if let Ok(bytes) = serde_json::to_vec_pretty(&channels) {
            let _ = fs::write(&path, bytes);
        }
        Ok(channels)
    }

    /// Run a QuPath object classifier (RTrees, Threshold, or Composite) on `slide` in memory.
    pub fn classify_slide(
        &self,
        slide: &OpenedSlide,
        classifier: &ParsedClassifier,
    ) -> Result<(usize, u64, Vec<Value>, Vec<String>), String> {
        let started = Instant::now();
        let _pin = slide.pin_store();
        let _mutate = slide.store_mutate_lock.lock();
        let store_arc = slide
            .store
            .read()
            .clone()
            .ok_or_else(|| "Slide has no object hierarchy (.qpdata/.qprust) to classify".to_string())?;
        let schemas = slide.store_meta.read().measSchemas.clone();

        let (existing_classes, current_overrides) = {
            let live = slide.live.read();
            (live.classes.clone(), live.object_class_overrides.clone())
        };

        let outcome = run_classifier_on_store(
            &store_arc,
            &schemas,
            &existing_classes,
            &current_overrides,
            classifier,
        )?;

        let class_counts = {
            let mut live = slide.live.write();
            live.classes = outcome.updated_classes;
            live.object_class_overrides = outcome.new_class_indices;
            live.dirty = true;
            live.edit_gen = live.edit_gen.wrapping_add(1);
            slide.cached_counts(Some(&store_arc), &live).1
        };

        let elapsed_ms = started.elapsed().as_millis() as u64;
        Ok((
            outcome.classified_count,
            elapsed_ms,
            class_counts,
            outcome.missing_features,
        ))
    }

    /// Generate a Tissue annotation by thresholding `channel` in `OVERVIEW_RAM`.
    /// Returns `(pushed_ann_id_or_empty_ann, poly_count, total_area_px)` without cloning large rings.
    pub fn threshold_tissue(
        &self,
        slide: &OpenedSlide,
        channel: usize,
        threshold: f64,
        min_area_px: f64,
        class_name: Option<String>,
        (z, t): (u32, u32),
    ) -> Result<(Option<String>, Option<LiveAnnotation>, usize, f64), String> {
        let _pin = slide.pin_store();
        let ov = self.load_overview(slide, z, t)?;
        let downsample = slide
            .fast_meta
            .levels
            .get(ov.level)
            .map(|l| l.downsample)
            .unwrap_or(1.0);
        let (rings, hole_flags) =
            threshold_overview_contours(&ov, channel, threshold, min_area_px, downsample)?;
        let poly_count = rings.len();
        let cls = class_name.unwrap_or_else(|| "Tissue".to_string());
        let color = if cls == "Tissue" {
            0xFF32B464u32 as i32
        } else {
            deterministic_class_color(&cls)
        };
        let (hi, lo, id) = generate_uuid();
        let roi_kind = if rings.len() == 1 && !hole_flags.first().copied().unwrap_or(false) {
            ROI_POLYGON
        } else {
            ROI_WKB_GEOMETRY
        };
        let mut ann = LiveAnnotation {
            id: id.clone(),
            uuid_hi: hi,
            uuid_lo: lo,
            name: Some(format!("Tissue (ch{channel} >= {threshold})")),
            class_name: Some(cls),
            color,
            locked: false,
            z: z as i32,
            t: t as i32,
            roi_kind,
            rings,
            hole_flags,
            ..LiveAnnotation::default()
        };
        ann.recompute_metrics();
        let total_area = ann.area_px;

        if !ann.rings.is_empty() {
            let mut live = slide.live.write();
            live.append_annotation(ann);
            Ok((Some(id), None, poly_count, total_area))
        } else {
            Ok((None, Some(ann), poly_count, total_area))
        }
    }

    // Serialize the one-time migration across simultaneous saves of different slides.
    fn update_project_reader(&self, slide: &OpenedSlide) -> Result<(), String> {
        let mut active = self.project.write();
        let Some(project) = active.as_mut() else { return Ok(()) };
        let Some(hash) = &project.legacy_tiff_hash else { return Ok(()) };
        if project.entries.get(slide.index).is_none_or(|e| {
            e.qpdata_path != slide.entry.qpdata_path || e.image_path != slide.entry.image_path
                || e.series != slide.entry.series
        }) {
            return Err("The active project changed before saving".to_string());
        }
        crate::portable_tiff::migrate(Path::new(&project.path), hash)
            .map_err(|e| format!("Could not update project TIFF readers: {e}"))?;
        project.legacy_tiff_hash = None;
        Ok(())
    }

    /// Save live annotations & cell classifications losslessly back to `data/<id>/data.qpdata`
    /// via `qpdata_write.rs` and refresh the `.qprust` cache + mmap handle.
    pub fn save_slide(&self, slide: &OpenedSlide) -> Result<(String, String, usize), String> {
        let _pin = slide.pin_store();
        let _mutate = slide.store_mutate_lock.lock();
        let qpdata_path = slide
            .entry
            .qpdata_path
            .as_deref()
            .map(PathBuf::from)
            .ok_or_else(|| "Slide has no target .qpdata path".to_string())?;
        if let Some(parent) = qpdata_path.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create {}: {e}", parent.display()))?;
        }

        // Never replace an unreadable hierarchy with a new, empty store.
        if slide.store.read().is_none() && qpdata_path.try_exists().map_err(|e| e.to_string())? {
            return Err("Existing image data could not be read. Save cancelled.".into());
        }

        // Assemble a fresh `.qprust` columnar store in a staging file combining:
        // - Root object
        // - Live annotations (added / updated / deleted / subtracted)
        // - Existing detections/cells/tiles with live `object_class_overrides` (zero-copy from mmap!)
        let (snap_gen, base_store, use_base_geom, meta_bytes, objects, extra_verts, extra_wkb) =
            build_updated_qprust_payload(slide)?;
        let n_objects = objects.len();

        // Stage inside the `.qprust` cache directory so final rename is O(1) same-volume atomic
        // (avoids writing a 466 MB `.qprust` file twice!).
        let stage_dir = cache::qprust_cache_path(&qpdata_path.to_string_lossy(), 0, 0)
            .and_then(|p| p.parent().map(PathBuf::from))
            .unwrap_or_else(|| self.data_dir.clone());
        let _ = fs::create_dir_all(&stage_dir);
        static SAVE_STAGE_SEQ: AtomicU64 = AtomicU64::new(1);
        let stage_qprust = stage_dir.join(format!(
            "save_stage_{}_{}.qprust",
            std::process::id(),
            SAVE_STAGE_SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        let (base_verts, base_wkb, base_meas) = if let Some(ref s) = base_store {
            if use_base_geom {
                (s.verts_seg(), s.wkb_seg(), s.meas_seg())
            } else {
                (SegmentedSlice::flat(&[]), SegmentedSlice::flat(&[]), s.meas_seg())
            }
        } else {
            (
                SegmentedSlice::flat(&[]),
                SegmentedSlice::flat(&[]),
                SegmentedSlice::flat(&[]),
            )
        };
        write_store_file_segmented_rust(
            &stage_qprust,
            0,
            0,
            &meta_bytes,
            &objects,
            base_verts,
            &extra_verts,
            base_wkb,
            &extra_wkb,
            base_meas,
        )?;
        drop(objects);
        drop(extra_verts);
        drop(extra_wkb);
        drop(base_store);

        let write_qp_res = (|| {
            let staged_store = QpRustStore::open(&stage_qprust, 0, 0)?;
            self.update_project_reader(slide)?;
            write_store_to_qpdata(&staged_store, &qpdata_path, None, false)
        })();
        if let Err(e) = write_qp_res {
            let _ = fs::remove_file(&stage_qprust);
            return Err(e);
        }

        // Compute new `.qpdata` size + mtime, patch the 16-byte header in `stage_qprust`, and
        // move it directly into the keyed `.qprust` cache path (zero second 466 MB write!).
        let meta = fs::metadata(&qpdata_path).map_err(|e| {
            let _ = fs::remove_file(&stage_qprust);
            format!("stat saved qpdata failed: {e}")
        })?;
        let file_size = meta.len();
        let mtime_ms = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);

        let refreshed_qprust = cache::qprust_cache_path(
            &qpdata_path.to_string_lossy(),
            file_size,
            mtime_ms as i64,
        )
        .unwrap_or_else(|| qpdata_path.with_extension("qprust"));

        if let Err(e) = patch_store_source_meta(&stage_qprust, file_size, mtime_ms) {
            let _ = fs::remove_file(&stage_qprust);
            return Err(e);
        }
        if let Some(parent) = refreshed_qprust.parent() {
            let _ = fs::create_dir_all(parent);
        }
        if fs::rename(&stage_qprust, &refreshed_qprust).is_err() {
            let _ = fs::remove_file(&refreshed_qprust);
            if fs::rename(&stage_qprust, &refreshed_qprust).is_err() {
                fs::copy(&stage_qprust, &refreshed_qprust).map_err(|e| {
                    let _ = fs::remove_file(&stage_qprust);
                    format!("copy staged .qprust failed: {e}")
                })?;
                let _ = fs::remove_file(&stage_qprust);
            }
        }

        let new_store = Arc::new(QpRustStore::open(&refreshed_qprust, file_size, mtime_ms)?);
        let new_meta: StoreMetaParsed =
            serde_json::from_slice(&meta_bytes).unwrap_or_default();

        // Atomically swap live store + metadata + overrides under canonical lock order
        // (`store` -> `store_meta` -> `qprust_path` -> `live` -> `counts_cache`).
        // `store_mutate_lock` guarantees no `classify_slide` overlapped this save, so `new_store`
        // already bakes in every `object_class_overrides` entry and clearing them stays aligned
        // with `new_store`. Clear `dirty` ONLY if no annotation edit landed mid-save.
        {
            let mut s_lock = slide.store.write();
            let mut m_lock = slide.store_meta.write();
            let mut p_lock = slide.qprust_path.write();
            let mut live = slide.live.write();
            *s_lock = Some(Arc::clone(&new_store));
            *m_lock = new_meta;
            *p_lock = Some(refreshed_qprust.clone());
            live.object_class_overrides.clear();
            live.object_class_overrides.shrink_to_fit();
            if live.edit_gen == snap_gen {
                live.dirty = false;
            }
            live.edit_gen = live.edit_gen.wrapping_add(1);
            *slide.counts_cache.write() = None;
        }

        // Warm R*-tree on refreshed store in background
        let bg_store = Arc::clone(&new_store);
        let _ = std::thread::Builder::new()
            .name("qupath-rtree-postsave".into())
            .spawn(move || bg_store.warm_rtree());

        Ok((
            qpdata_path.to_string_lossy().into_owned(),
            refreshed_qprust.to_string_lossy().into_owned(),
            n_objects,
        ))
    }
}

// ============================================================================
// Helpers: store loading, annotation extraction, class counts, UUIDs, payload rebuild
// ============================================================================

fn load_or_transcode_store(entry: &ProjectEntry) -> (Option<Arc<QpRustStore>>, Option<PathBuf>) {
    let Some(qpdata_str) = entry.qpdata_path.as_deref() else {
        return (None, None);
    };
    let qpdata_path = Path::new(qpdata_str);

    // 1. If a direct sibling `data.qprust` exists (e.g. synthetic/pre-transcoded fixture) and `.qpdata` is absent
    let direct_qprust = qpdata_path.with_extension("qprust");
    if !qpdata_path.is_file() {
        if direct_qprust.is_file() {
            if let Ok(store) = QpRustStore::open(&direct_qprust, 0, 0) {
                return (Some(Arc::new(store)), Some(direct_qprust));
            }
        }
        return (None, None);
    }

    // 2. `.qpdata` exists -> check NVMe cache `.qprust` keyed by (path, size, mtime_ms)
    let Ok(meta) = fs::metadata(qpdata_path) else {
        return (None, None);
    };
    let src_size = meta.len();
    let src_mtime_ms = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0);

    let cached_qprust = cache::qprust_cache_path(qpdata_str, src_size, src_mtime_ms as i64)
        .unwrap_or_else(|| direct_qprust.clone());

    if cached_qprust.is_file() {
        if let Ok(store) = QpRustStore::open(&cached_qprust, src_size, src_mtime_ms) {
            return (Some(Arc::new(store)), Some(cached_qprust));
        }
    }

    // Also check if direct sibling `.qprust` matches the `.qpdata`
    if direct_qprust.is_file() {
        if let Ok(store) = QpRustStore::open(&direct_qprust, src_size, src_mtime_ms) {
            return (Some(Arc::new(store)), Some(direct_qprust));
        }
    }

    // Transcode `.qpdata` -> `.qprust` automatically into local NVMe cache
    if transcode_qpdata_to_qprust(qpdata_path, &cached_qprust, src_size, src_mtime_ms).is_ok() {
        if let Ok(store) = QpRustStore::open(&cached_qprust, src_size, src_mtime_ms) {
            return (Some(Arc::new(store)), Some(cached_qprust));
        }
    }

    (None, None)
}

fn apply_overview_stats_to_channels(channels: &mut [ChannelDisplay], ov: &OverviewData) {
    for (c, st) in ov.stats.iter().enumerate() {
        if let Some(ch) = channels.get_mut(c) {
            if st.display_max > st.display_min {
                ch.min = st.display_min;
                ch.max = st.display_max;
            } else if st.max > st.min {
                ch.min = st.min;
                ch.max = st.max;
            }
        }
    }
}

fn fnv1a_64_hex(s: &str) -> String {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    format!("{h:016x}")
}

fn render_thumbnail_png(ov: &OverviewData, live_channels: &[ChannelDisplay]) -> Result<Vec<u8>, String> {
    let max_dim = 256u32;
    let (dst_w, dst_h) = if ov.width >= ov.height {
        let w = ov.width.min(max_dim).max(1);
        let h = ((ov.height as f64) * (w as f64) / (ov.width.max(1) as f64))
            .round()
            .max(1.0) as u32;
        (w, h)
    } else {
        let h = ov.height.min(max_dim).max(1);
        let w = ((ov.width as f64) * (h as f64) / (ov.height.max(1) as f64))
            .round()
            .max(1.0) as u32;
        (w, h)
    };

    let mut ch_indices = Vec::new();
    let mut mins = Vec::new();
    let mut maxs = Vec::new();
    let mut colors = Vec::new();
    for ch in live_channels {
        if ch.visible && (ch.index as u32) < ov.size_c {
            ch_indices.push(ch.index as u32);
            mins.push(ch.min as f32);
            maxs.push(ch.max as f32);
            colors.push(ch.color as u32);
        }
    }
    if ch_indices.is_empty() && !live_channels.is_empty() {
        let c0 = &live_channels[0];
        ch_indices.push(0);
        mins.push(c0.min as f32);
        maxs.push(c0.max as f32);
        colors.push(c0.color as u32);
    }

    let mut argb = vec![0xFF00_0000u32; (dst_w as usize) * (dst_h as usize)];
    composite_overview_subregion(
        ov,
        0,
        0,
        ov.width,
        ov.height,
        &ch_indices,
        &mins,
        &maxs,
        &colors,
        false,
        1.0,
        dst_w,
        dst_h,
        &mut argb,
    )?;
    Ok(encode_argb_to_png_rgb8(dst_w, dst_h, &argb))
}

fn default_channels_from_tiff(tiff: &TiffHandle) -> Vec<ChannelDisplay> {
    let meta = tiff.meta();
    let (def_min, def_max) = match meta.pixel_type_code {
        PIXEL_UINT8 => (0.0, 255.0),
        PIXEL_UINT16 => (0.0, 65535.0),
        PIXEL_FLOAT32 => (0.0, 1.0),
        _ => (0.0, 255.0),
    };
    meta.channels
        .iter()
        .enumerate()
        .map(|(i, c)| ChannelDisplay {
            index: i,
            name: c.name.clone(),
            color: c.color,
            min: def_min,
            max: def_max,
            visible: i < 6 || meta.is_rgb,
        })
        .collect()
}

pub fn format_uuid(hi: u64, lo: u64) -> String {
    format!(
        "{:08x}-{:04x}-{:04x}-{:04x}-{:012x}",
        (hi >> 32) as u32,
        ((hi >> 16) & 0xFFFF) as u16,
        (hi & 0xFFFF) as u16,
        ((lo >> 48) & 0xFFFF) as u16,
        lo & 0x0000_FFFF_FFFF_FFFF
    )
}

pub fn generate_uuid() -> (u64, u64, String) {
    let mut b = [0u8; 16];
    let _ = rand::rngs::OsRng.try_fill_bytes(&mut b);
    // Set RFC 4122 UUIDv4 version & variant bits
    b[6] = (b[6] & 0x0F) | 0x40;
    b[8] = (b[8] & 0x3F) | 0x80;
    let hi = u64::from_be_bytes(b[0..8].try_into().unwrap());
    let lo = u64::from_be_bytes(b[8..16].try_into().unwrap());
    (hi, lo, format_uuid(hi, lo))
}

/// Extract rings + hole flags for a `CompactObject` ROI from `QpRustStore`.
pub fn extract_object_rings(store: &QpRustStore, o: &CompactObject) -> (Vec<Ring>, Vec<bool>) {
    let verts = store.verts_seg();
    let wkb = store.wkb_seg();
    match o.roi_kind {
        ROI_POLYGON => {
            let off = o.roi_off as usize;
            let len = o.roi_len as usize;
            if len >= 6 {
                if let Some(slice) = verts.get_range(off, len) {
                    return (vec![flat_verts_to_ring(slice)], vec![false]);
                }
            }
            (Vec::new(), Vec::new())
        }
        ROI_RECTANGLE => {
            let (x0, y0, x1, y1) = if o.roi_len >= 4 {
                if let Some(s) = verts.get_range(o.roi_off as usize, 4) {
                    (s[0], s[1], s[0] + s[2], s[1] + s[3])
                } else {
                    (o.min_x, o.min_y, o.max_x, o.max_y)
                }
            } else {
                (o.min_x, o.min_y, o.max_x, o.max_y)
            };
            (vec![rect_ring_from_bounds(x0, y0, x1, y1)], vec![false])
        }
        ROI_ELLIPSE => {
            let (x0, y0, x1, y1) = if o.roi_len >= 4 {
                if let Some(s) = verts.get_range(o.roi_off as usize, 4) {
                    (s[0], s[1], s[0] + s[2], s[1] + s[3])
                } else {
                    (o.min_x, o.min_y, o.max_x, o.max_y)
                }
            } else {
                (o.min_x, o.min_y, o.max_x, o.max_y)
            };
            (
                vec![ellipse_ring_from_bounds(x0, y0, x1, y1, ELLIPSE_RING_SEGMENTS)],
                vec![false],
            )
        }
        ROI_LINE => {
            let off = o.roi_off as usize;
            let len = o.roi_len as usize;
            if len >= 4 {
                if let Some(s) = verts.get_range(off, 4) {
                    return (vec![vec![[s[0], s[1]], [s[2], s[3]]]], vec![false]);
                }
            }
            if o.min_x.is_finite()
                && o.max_x.is_finite()
                && o.min_y.is_finite()
                && o.max_y.is_finite()
            {
                (
                    vec![vec![[o.min_x, o.min_y], [o.max_x, o.max_y]]],
                    vec![false],
                )
            } else {
                (Vec::new(), Vec::new())
            }
        }
        ROI_POINTS => {
            let off = o.roi_off as usize;
            let len = o.roi_len as usize;
            if len >= 2 {
                if let Some(slice) = verts.get_range(off, len) {
                    return (vec![flat_verts_to_ring(slice)], vec![false]);
                }
            }
            (Vec::new(), Vec::new())
        }
        ROI_POLYLINE => {
            let off = o.roi_off as usize;
            let len = o.roi_len as usize;
            if len >= 4 {
                if let Some(slice) = verts.get_range(off, len) {
                    return (vec![flat_verts_to_ring(slice)], vec![false]);
                }
            }
            (Vec::new(), Vec::new())
        }
        ROI_WKB_GEOMETRY => {
            let off = o.roi_off as usize;
            let len = o.roi_len as usize;
            if len > 0 {
                if let Some(slice) = wkb.get_range(off, len) {
                    return parse_wkb_all_rings(slice);
                }
            }
            (Vec::new(), Vec::new())
        }
        _ => (Vec::new(), Vec::new()),
    }
}

/// Extract optional nucleus polygon ring for a `KIND_CELL` object.
pub fn extract_nucleus_ring(store: &QpRustStore, o: &CompactObject) -> Option<Ring> {
    if o.nuc_kind == ROI_NONE {
        return None;
    }
    let verts = store.verts_seg();
    let wkb = store.wkb_seg();
    match o.nuc_kind {
        ROI_POLYGON => {
            let off = o.nuc_off as usize;
            let len = o.nuc_len as usize;
            if len >= 6 {
                verts.get_range(off, len).map(flat_verts_to_ring)
            } else {
                None
            }
        }
        ROI_RECTANGLE => {
            let off = o.nuc_off as usize;
            let len = o.nuc_len as usize;
            if len >= 4 {
                verts.get_range(off, 4).map(|s| {
                    rect_ring_from_bounds(s[0], s[1], s[0] + s[2], s[1] + s[3])
                })
            } else {
                None
            }
        }
        ROI_ELLIPSE => {
            let off = o.nuc_off as usize;
            let len = o.nuc_len as usize;
            if len >= 4 {
                verts.get_range(off, 4).map(|s| {
                    ellipse_ring_from_bounds(s[0], s[1], s[0] + s[2], s[1] + s[3], 32)
                })
            } else {
                None
            }
        }
        ROI_WKB_GEOMETRY => {
            let off = o.nuc_off as usize;
            let len = o.nuc_len as usize;
            if len > 0 {
                wkb.get_range(off, len).and_then(|s| {
                    let (mut rings, _) = parse_wkb_all_rings(s);
                    rings.drain(..).next()
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

pub fn extract_object_measurements(
    store: &QpRustStore,
    meta: &StoreMetaParsed,
    o: &CompactObject,
) -> Vec<(String, f32)> {
    if o.meas_schema_idx < 0 {
        return Vec::new();
    }
    let Some(schema) = meta.measSchemas.get(o.meas_schema_idx as usize) else {
        return Vec::new();
    };
    let meas = store.meas_seg();
    let off = o.meas_off as usize;
    let len = (o.meas_len as usize).min(schema.len());
    let Some(slice) = meas.get_range(off, len) else {
        return Vec::new();
    };
    schema
        .iter()
        .take(len)
        .enumerate()
        .map(|(i, name)| (name.clone(), slice[i]))
        .collect()
}

fn extract_annotations_from_store(
    store: &QpRustStore,
    meta: &StoreMetaParsed,
    classes: &[ClassSpec],
) -> Vec<LiveAnnotation> {
    let verts = store.verts_seg();
    let wkb = store.wkb_seg();
    let mut out = Vec::new();
    for o in store.objects() {
        if o.kind != KIND_ANNOTATION {
            continue;
        }
        let (rings, hole_flags) = extract_object_rings(store, o);
        let (uuid_hi, uuid_lo, id) = if o.uuid_hi != 0 || o.uuid_lo != 0 {
            (o.uuid_hi, o.uuid_lo, format_uuid(o.uuid_hi, o.uuid_lo))
        } else {
            generate_uuid()
        };
        let name = if o.name_idx >= 0 {
            meta.names.get(o.name_idx as usize).cloned()
        } else {
            None
        };
        let class_name = if o.class_idx >= 0 {
            classes.get(o.class_idx as usize).map(|c| c.name.clone())
        } else {
            None
        };
        let has_custom_color = (o.obj_flags & 2) != 0;
        let color = if has_custom_color {
            o.color
        } else if o.class_idx >= 0 {
            classes
                .get(o.class_idx as usize)
                .map(|c| c.color)
                .unwrap_or(0xFFFF_D700u32 as i32)
        } else {
            0xFFFF_D700u32 as i32
        };
        let locked = (o.obj_flags & 1) != 0;
        let measurements = extract_object_measurements(store, meta, o);
        let roi_bounds = if matches!(o.roi_kind, ROI_RECTANGLE | ROI_ELLIPSE) {
            if o.roi_len >= 4 {
                verts
                    .get_range(o.roi_off as usize, 4)
                    .map(|s| [s[0], s[1], s[2], s[3]])
            } else {
                None
            }
            .or_else(|| {
                (o.min_x.is_finite()
                    && o.max_x.is_finite()
                    && o.min_y.is_finite()
                    && o.max_y.is_finite())
                .then(|| {
                    [
                        o.min_x,
                        o.min_y,
                        (o.max_x - o.min_x).max(0.0),
                        (o.max_y - o.min_y).max(0.0),
                    ]
                })
            })
        } else {
            None
        };
        let raw_wkb = if o.roi_kind == ROI_WKB_GEOMETRY && o.roi_len > 0 {
            wkb.get_range(o.roi_off as usize, o.roi_len as usize)
                .map(|s| s.to_vec())
        } else {
            None
        };
        let mut ann = LiveAnnotation {
            id,
            uuid_hi,
            uuid_lo,
            name,
            class_name,
            color,
            locked,
            z: o.z,
            t: o.t,
            roi_kind: o.roi_kind,
            rings,
            hole_flags,
            area_px: if o.area.is_finite() { o.area as f64 } else { 0.0 },
            perimeter_px: if o.perimeter.is_finite() { o.perimeter as f64 } else { 0.0 },
            bbox: [o.min_x, o.min_y, o.max_x, o.max_y],
            centroid: [o.centroid_x, o.centroid_y],
            measurements,
            roi_bounds,
            raw_wkb,
            metadata_idx: o.metadata_idx,
            has_custom_color,
            meas_schema_idx: o.meas_schema_idx,
            meas_off: o.meas_off,
            meas_len: o.meas_len,
        };
        let bbox_valid = o.min_x.is_finite()
            && o.max_x.is_finite()
            && o.min_y.is_finite()
            && o.max_y.is_finite()
            && o.centroid_x.is_finite()
            && o.centroid_y.is_finite();
        let needs_metrics = !ann.rings.is_empty()
            && (!bbox_valid
                || (is_area_roi_kind(ann.roi_kind) && ann.area_px <= 0.0)
                || (matches!(ann.roi_kind, ROI_LINE | ROI_POLYLINE)
                    && (!o.perimeter.is_finite() || o.perimeter < 0.0)));
        if needs_metrics {
            ann.recompute_metrics();
        }
        out.push(ann);
    }
    out
}

pub fn compute_object_counts(store: Option<&Arc<QpRustStore>>, live: &LiveSlideState) -> Value {
    let annotations = live.annotations.len();
    let (detections, cells) = if let Some(s) = store {
        let objs = s.objects();
        if objs.len() >= 65_536 {
            qupath_rust_core::init_rayon_once();
            objs.par_chunks(16_384)
                .map(|chunk| {
                    let mut d = 0usize;
                    let mut c = 0usize;
                    for o in chunk {
                        match o.kind {
                            KIND_CELL => c += 1,
                            KIND_DETECTION | KIND_TILE => d += 1,
                            _ => {}
                        }
                    }
                    (d, c)
                })
                .reduce(|| (0, 0), |a, b| (a.0 + b.0, a.1 + b.1))
        } else {
            let mut d = 0usize;
            let mut c = 0usize;
            for o in objs {
                match o.kind {
                    KIND_CELL => c += 1,
                    KIND_DETECTION | KIND_TILE => d += 1,
                    _ => {}
                }
            }
            (d, c)
        }
    } else {
        (0, 0)
    };
    json!({
        "annotations": annotations,
        "detections": detections,
        "cells": cells,
        "total": annotations + detections + cells,
    })
}

pub fn compute_class_counts(store: Option<&Arc<QpRustStore>>, live: &LiveSlideState) -> Vec<Value> {
    let n_classes = live.classes.len();
    let (counts, unclassified) = if let Some(s) = store {
        let objs = s.objects();
        let overrides = live.object_class_overrides.as_slice();
        let has_ov = overrides.len() == objs.len();
        if objs.len() >= 65_536 {
            qupath_rust_core::init_rayon_once();
            objs.par_chunks(16_384)
                .enumerate()
                .map(|(ci, chunk)| {
                    let base = ci * 16_384;
                    let mut local = vec![0usize; n_classes];
                    let mut uncls = 0usize;
                    for (j, o) in chunk.iter().enumerate() {
                        if !matches!(o.kind, KIND_CELL | KIND_DETECTION | KIND_TILE) {
                            continue;
                        }
                        let cidx = if has_ov { overrides[base + j] } else { o.class_idx };
                        if cidx >= 0 && (cidx as usize) < n_classes {
                            local[cidx as usize] += 1;
                        } else {
                            uncls += 1;
                        }
                    }
                    (local, uncls)
                })
                .reduce(
                    || (vec![0usize; n_classes], 0usize),
                    |mut a, b| {
                        for (dst, src) in a.0.iter_mut().zip(b.0.iter()) {
                            *dst += *src;
                        }
                        a.1 += b.1;
                        a
                    },
                )
        } else {
            let mut counts = vec![0usize; n_classes];
            let mut unclassified = 0usize;
            for (i, o) in objs.iter().enumerate() {
                if !matches!(o.kind, KIND_CELL | KIND_DETECTION | KIND_TILE) {
                    continue;
                }
                let cidx = if has_ov { overrides[i] } else { o.class_idx };
                if cidx >= 0 && (cidx as usize) < n_classes {
                    counts[cidx as usize] += 1;
                } else {
                    unclassified += 1;
                }
            }
            (counts, unclassified)
        }
    } else {
        (vec![0usize; n_classes], 0usize)
    };
    let mut rows: Vec<(String, i32, usize)> = Vec::new();
    for (ci, spec) in live.classes.iter().enumerate() {
        let cnt = counts[ci];
        if cnt > 0 {
            rows.push((spec.name.clone(), spec.color, cnt));
        }
    }
    rows.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));
    let mut out: Vec<Value> = rows
        .into_iter()
        .map(|(name, color, count)| json!({ "name": name, "color": color, "count": count }))
        .collect();
    if unclassified > 0 {
        out.push(json!({
            "name": "Unclassified",
            "color": 0xFF888888u32 as i32,
            "count": unclassified,
        }));
    }
    out
}

/// Clip the artefact to the target, preserving islands and pre-existing holes.
pub fn subtract_artefact_from_annotations(
    annotations: &mut [LiveAnnotation],
    target_id: Option<&str>,
    artefact_rings: &[Ring],
    plane: (i32, i32),
    previous: &mut Vec<(usize, LiveAnnotation)>,
) -> Vec<String> {
    if artefact_rings.is_empty() {
        return Vec::new();
    }
    use i_overlay::{core::{fill_rule::FillRule, overlay_rule::OverlayRule}, float::single::SingleFloatOverlay};
    let (_, art_bbox, _) = rings_area_and_bbox(artefact_rings, None);
    let clip = artefact_rings.to_vec();
    let mut updated_ids = Vec::new();

    for (pos, ann) in annotations.iter_mut().enumerate() {
        if (ann.z, ann.t) != plane || ann.locked || !is_area_roi_kind(ann.roi_kind) {
            continue;
        }
        if let Some(tid) = target_id {
            if ann.id != tid {
                continue;
            }
        } else if ann.rings.is_empty() {
            continue;
        }
        // Check bbox intersection + centroid/vertex containment
        let overlaps = ann.bbox[0] <= art_bbox[2]
            && ann.bbox[2] >= art_bbox[0]
            && ann.bbox[1] <= art_bbox[3]
            && ann.bbox[3] >= art_bbox[1];
        if !overlaps {
            continue;
        }
        if ann.rings.overlay(&clip, OverlayRule::Intersect, FillRule::EvenOdd).is_empty() {
            continue;
        }
        let shapes = ann.rings.overlay(&clip, OverlayRule::Difference, FillRule::EvenOdd);
        // Removing the entire target requires the separate confirmed delete command.
        if shapes.is_empty() { continue; }
        previous.push((pos, ann.clone()));
        ann.rings.clear();
        ann.hole_flags.clear();
        for shape in shapes {
            for (index, ring) in shape.into_iter().enumerate() {
                ann.rings.push(ring);
                ann.hole_flags.push(index != 0);
            }
        }
        ann.roi_kind = ROI_WKB_GEOMETRY;
        ann.roi_bounds = None;
        ann.raw_wkb = None;
        ann.recompute_metrics();
        updated_ids.push(ann.id.clone());
    }
    updated_ids
}

type UpdatedStorePayload = (
    u64,
    Option<Arc<QpRustStore>>,
    bool,
    Vec<u8>,
    Vec<CompactObject>,
    Vec<f32>,
    Vec<u8>,
);

/// Maximum dead annotation geometry (bytes) tolerated in `.qprust` before `save_slide`
/// automatically compacts live non-annotation `verts`/`wkb` (while still streaming `base_meas`
/// zero-copy from mmap). Keeps repeated saves of large tissue rings bounded without paying RAM
/// copy overhead on normal saves.
const SAVE_DEAD_GEOM_COMPACT_BYTES: usize = 4 * 1024 * 1024;

fn build_updated_qprust_payload(slide: &OpenedSlide) -> Result<UpdatedStorePayload, String> {
    let store_opt = slide.store.read().clone();
    let old_meta = slide.store_meta.read().clone();
    let live = slide.live.read();
    let snap_gen = live.edit_gen;

    let mut classes: Vec<StoreClassEntry> = live
        .classes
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
    let ann_verts_est: usize = live
        .annotations
        .iter()
        .map(|a| match a.roi_kind {
            ROI_RECTANGLE | ROI_ELLIPSE | ROI_LINE => 4,
            ROI_WKB_GEOMETRY | ROI_NONE => 0,
            _ => a.rings.first().map_or(0, |r| r.len() * 2),
        })
        .sum();
    let raw_base_verts_len = store_opt.as_ref().map_or(0, |s| s.verts_seg().total_len());
    let raw_base_wkb_len = store_opt.as_ref().map_or(0, |s| s.wkb_seg().total_len());

    // Decide whether to stream `base_verts`/`base_wkb` zero-copy or compact orphaned annotation
    // geometry (e.g. after repeated saves of huge 262k-vertex tissue masks).
    let (use_base_geom, live_non_ann_verts, live_non_ann_wkb) = if let Some(ref s) = store_opt {
        let mut used_v = 0usize;
        let mut used_w = 0usize;
        for o in s.objects() {
            if o.kind == KIND_ROOT || o.kind == KIND_ANNOTATION {
                continue;
            }
            match o.roi_kind {
                ROI_NONE => {}
                ROI_WKB_GEOMETRY => used_w = used_w.saturating_add(o.roi_len as usize),
                _ => used_v = used_v.saturating_add(o.roi_len as usize),
            }
            match o.nuc_kind {
                ROI_NONE => {}
                ROI_WKB_GEOMETRY => used_w = used_w.saturating_add(o.nuc_len as usize),
                _ => used_v = used_v.saturating_add(o.nuc_len as usize),
            }
        }
        let dead_v_bytes = raw_base_verts_len.saturating_sub(used_v).saturating_mul(4);
        let dead_w_bytes = raw_base_wkb_len.saturating_sub(used_w);
        let near_u32_cap = raw_base_verts_len > (u32::MAX as usize) - 64 * 1024 * 1024
            || raw_base_wkb_len > (u32::MAX as usize) - 64 * 1024 * 1024;
        let should_compact =
            dead_v_bytes.saturating_add(dead_w_bytes) > SAVE_DEAD_GEOM_COMPACT_BYTES || near_u32_cap;
        (!should_compact, used_v, used_w)
    } else {
        (true, 0, 0)
    };

    let base_verts_len = if use_base_geom { raw_base_verts_len } else { 0 };
    let base_wkb_len = if use_base_geom { raw_base_wkb_len } else { 0 };
    let cap_objs = store_opt.as_ref().map_or(0, |s| s.objects().len()) + live.annotations.len() + 1;
    let mut objects = Vec::with_capacity(cap_objs);
    let mut extra_verts: Vec<f32> = Vec::with_capacity(
        ann_verts_est + if use_base_geom { 0 } else { live_non_ann_verts },
    );
    let mut extra_wkb: Vec<u8> = Vec::with_capacity(
        (64 * 1024) + if use_base_geom { 0 } else { live_non_ann_wkb },
    );

    // 1. Root object (index 0)
    let (root_hi, root_lo) = store_opt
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

    // 2. Live annotations (parent = root 0); appended after existing mmap'd verts/wkb
    for ann in &live.annotations {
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

        let (roi_kind, roi_off, roi_len) = encode_live_annotation_roi(
            ann,
            base_verts_len,
            base_wkb_len,
            &mut extra_verts,
            &mut extra_wkb,
        )?;

        let perimeter = if ann.perimeter_px.is_finite() {
            ann.perimeter_px as f32
        } else {
            0.0
        };

        let mut obj_flags = if ann.has_custom_color { 2u8 } else { 0u8 };
        if ann.locked {
            obj_flags |= 1;
        }

        let metadata_idx = if ann.metadata_idx >= 0
            && (ann.metadata_idx as usize) < old_meta.metadatas.len()
        {
            ann.metadata_idx
        } else {
            -1
        };

        let (meas_schema_idx, meas_off, meas_len) = if let Some(ref s) = store_opt {
            if ann.meas_schema_idx >= 0
                && (ann.meas_schema_idx as usize) < old_meta.measSchemas.len()
                && s.meas_seg()
                    .get_range(ann.meas_off as usize, ann.meas_len as usize)
                    .is_some()
            {
                (ann.meas_schema_idx, ann.meas_off, ann.meas_len)
            } else {
                (-1, 0, 0)
            }
        } else {
            (-1, 0, 0)
        };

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
            meas_schema_idx,
            meas_off,
            meas_len,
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
            metadata_idx,
            _pad: 0,
        });
    }

    // 3. Copy all detection/cell/tile headers with updated `class_idx`. When `use_base_geom` is
    //    true, existing `roi_off`, `nuc_off`, and `meas_off` stay 100% valid against mmap'd
    //    `base_verts`/`base_wkb`/`base_meas` (zero RAM copy). When dead annotation geometry
    //    exceeded `SAVE_DEAD_GEOM_COMPACT_BYTES`, compact only live non-annotation geometry into
    //    `extra_verts`/`extra_wkb` while still streaming `base_meas` zero-copy from mmap.
    if let Some(ref s) = store_opt {
        let overrides = if live.object_class_overrides.len() == s.objects().len() {
            Some(live.object_class_overrides.as_slice())
        } else {
            None
        };
        let old_verts = s.verts_seg();
        let old_wkb = s.wkb_seg();
        for (i, o) in s.objects().iter().enumerate() {
            if o.kind == KIND_ROOT || o.kind == KIND_ANNOTATION {
                continue;
            }
            let mut copy = *o;
            copy.parent_idx = 0;
            copy.class_idx = overrides
                .and_then(|ov| ov.get(i).copied())
                .unwrap_or(o.class_idx);

            if !use_base_geom {
                match o.roi_kind {
                    ROI_NONE => {}
                    ROI_WKB_GEOMETRY => {
                        let off = o.roi_off as usize;
                        let len = o.roi_len as usize;
                        if len > 0 {
                            if let Some(sl) = old_wkb.get_range(off, len) {
                                copy.roi_off = u32::try_from(extra_wkb.len())
                                    .map_err(|_| "compacted WKB buffer exceeds 4 GiB offset limit".to_string())?;
                                extra_wkb.extend_from_slice(sl);
                            }
                        }
                    }
                    _ => {
                        let off = o.roi_off as usize;
                        let len = o.roi_len as usize;
                        if len > 0 {
                            if let Some(sl) = old_verts.get_range(off, len) {
                                copy.roi_off = u32::try_from(extra_verts.len())
                                    .map_err(|_| "compacted vertex buffer exceeds 4 GiB f32 offset limit".to_string())?;
                                extra_verts.extend_from_slice(sl);
                            }
                        }
                    }
                }
                match o.nuc_kind {
                    ROI_NONE => {}
                    ROI_WKB_GEOMETRY => {
                        let off = o.nuc_off as usize;
                        let len = o.nuc_len as usize;
                        if len > 0 {
                            if let Some(sl) = old_wkb.get_range(off, len) {
                                copy.nuc_off = u32::try_from(extra_wkb.len())
                                    .map_err(|_| "compacted WKB buffer exceeds 4 GiB offset limit".to_string())?;
                                extra_wkb.extend_from_slice(sl);
                            }
                        }
                    }
                    _ => {
                        let off = o.nuc_off as usize;
                        let len = o.nuc_len as usize;
                        if len > 0 {
                            if let Some(sl) = old_verts.get_range(off, len) {
                                copy.nuc_off = u32::try_from(extra_verts.len())
                                    .map_err(|_| "compacted vertex buffer exceeds 4 GiB f32 offset limit".to_string())?;
                                extra_verts.extend_from_slice(sl);
                            }
                        }
                    }
                }
            }
            objects.push(copy);
        }
    }

    let mut new_meta = old_meta;
    if !slide.fast_meta.is_rgb {
        if let Some(json) = &mut new_meta.serverBuilderJson {
            crate::portable_tiff::convert_embedded(json)?;
        }
    }
    new_meta.classes = classes;
    new_meta.names = names;
    let meta_bytes = serde_json::to_vec(&new_meta).unwrap_or_else(|_| b"{}".to_vec());
    Ok((snap_gen, store_opt, use_base_geom, meta_bytes, objects, extra_verts, extra_wkb))
}

/// Encode a `LiveAnnotation`'s exact native ROI payload into `extra_verts` / `extra_wkb`
/// matching the binary layout expected by `qupath-rust-core` (`qpdata_write.rs` / `qpdata.rs`).
pub fn encode_live_annotation_roi(
    ann: &LiveAnnotation,
    base_verts_len: usize,
    base_wkb_len: usize,
    extra_verts: &mut Vec<f32>,
    extra_wkb: &mut Vec<u8>,
) -> Result<(u8, u32, u32), String> {
    let push_verts_off = |ev: &Vec<f32>| -> Result<u32, String> {
        let off_usize = base_verts_len
            .checked_add(ev.len())
            .ok_or_else(|| "vertex buffer overflow".to_string())?;
        u32::try_from(off_usize)
            .map_err(|_| "vertex buffer exceeds 4 GiB f32 offset limit".to_string())
    };
    let push_wkb_slice = |ew: &mut Vec<u8>, bytes: &[u8]| -> Result<(u8, u32, u32), String> {
        if bytes.is_empty() {
            return Ok((ROI_NONE, 0, 0));
        }
        let off_usize = base_wkb_len
            .checked_add(ew.len())
            .ok_or_else(|| "WKB buffer overflow".to_string())?;
        let off = u32::try_from(off_usize)
            .map_err(|_| "WKB buffer exceeds 4 GiB offset limit".to_string())?;
        let len = u32::try_from(bytes.len())
            .map_err(|_| "WKB geometry exceeds 4 GiB limit".to_string())?;
        ew.extend_from_slice(bytes);
        Ok((ROI_WKB_GEOMETRY, off, len))
    };

    match ann.roi_kind {
        ROI_NONE => Ok((ROI_NONE, 0, 0)),
        ROI_RECTANGLE | ROI_ELLIPSE => {
            let [x, y, w, h] = ann
                .roi_bounds
                .filter(|b| b.iter().all(|v| v.is_finite()))
                .unwrap_or_else(|| {
                    [
                        ann.bbox[0],
                        ann.bbox[1],
                        (ann.bbox[2] - ann.bbox[0]).max(0.0),
                        (ann.bbox[3] - ann.bbox[1]).max(0.0),
                    ]
                });
            let off = push_verts_off(extra_verts)?;
            extra_verts.extend_from_slice(&[x, y, w.max(0.0), h.max(0.0)]);
            Ok((ann.roi_kind, off, 4))
        }
        ROI_LINE => {
            let Some(r) = ann.rings.first().filter(|r| r.len() >= 2) else {
                return Ok((ROI_NONE, 0, 0));
            };
            let off = push_verts_off(extra_verts)?;
            extra_verts.extend_from_slice(&[r[0][0], r[0][1], r[1][0], r[1][1]]);
            Ok((ROI_LINE, off, 4))
        }
        ROI_POINTS => {
            let n_pts: usize = ann.rings.iter().map(|r| r.len()).sum();
            if n_pts == 0 {
                return Ok((ROI_NONE, 0, 0));
            }
            let off = push_verts_off(extra_verts)?;
            for r in &ann.rings {
                for &[x, y] in r {
                    extra_verts.push(x);
                    extra_verts.push(y);
                }
            }
            let len = u32::try_from(n_pts * 2)
                .map_err(|_| "points vertex count exceeds u32 limit".to_string())?;
            Ok((ROI_POINTS, off, len))
        }
        ROI_POLYLINE => {
            let Some(r) = ann.rings.first().filter(|r| r.len() >= 2) else {
                return Ok((ROI_NONE, 0, 0));
            };
            let off = push_verts_off(extra_verts)?;
            for &[x, y] in r {
                extra_verts.push(x);
                extra_verts.push(y);
            }
            let len = u32::try_from(r.len() * 2)
                .map_err(|_| "polyline vertex count exceeds u32 limit".to_string())?;
            Ok((ROI_POLYLINE, off, len))
        }
        ROI_WKB_GEOMETRY => {
            if let Some(ref raw) = ann.raw_wkb {
                if !raw.is_empty() {
                    return push_wkb_slice(extra_wkb, raw);
                }
            }
            if ann.rings.is_empty() {
                return Ok((ROI_NONE, 0, 0));
            }
            let encoded = encode_wkb_rings(&ann.rings, &ann.hole_flags);
            push_wkb_slice(extra_wkb, &encoded)
        }
        _ => {
            if ann.rings.is_empty() {
                return Ok((ROI_NONE, 0, 0));
            }
            if ann.rings.len() == 1
                && !ann.hole_flags.first().copied().unwrap_or(false)
                && ann.rings[0].len() >= 3
            {
                let off = push_verts_off(extra_verts)?;
                for &[x, y] in &ann.rings[0] {
                    extra_verts.push(x);
                    extra_verts.push(y);
                }
                let len = u32::try_from(ann.rings[0].len() * 2)
                    .map_err(|_| "polygon vertex count exceeds u32 limit".to_string())?;
                Ok((ROI_POLYGON, off, len))
            } else {
                let encoded = encode_wkb_rings(&ann.rings, &ann.hole_flags);
                push_wkb_slice(extra_wkb, &encoded)
            }
        }
    }
}

#[cfg(test)]
mod roi_roundtrip_tests {
    use super::*;

    fn make_f64_wkb_polygon_with_hole() -> Vec<u8> {
        let mut out = Vec::new();
        out.push(1u8); // LE
        out.extend_from_slice(&3u32.to_le_bytes()); // Polygon
        out.extend_from_slice(&2u32.to_le_bytes()); // exterior + 1 hole
        let ext: [(f64, f64); 5] = [
            (10.123456789, 20.987654321),
            (110.123456789, 20.987654321),
            (110.123456789, 120.987654321),
            (10.123456789, 120.987654321),
            (10.123456789, 20.987654321),
        ];
        out.extend_from_slice(&(ext.len() as u32).to_le_bytes());
        for (x, y) in ext {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
        }
        let hole: [(f64, f64); 5] = [
            (30.123456789, 40.987654321),
            (50.123456789, 40.987654321),
            (50.123456789, 60.987654321),
            (30.123456789, 60.987654321),
            (30.123456789, 40.987654321),
        ];
        out.extend_from_slice(&(hole.len() as u32).to_le_bytes());
        for (x, y) in hole {
            out.extend_from_slice(&x.to_le_bytes());
            out.extend_from_slice(&y.to_le_bytes());
        }
        out
    }

    #[test]
    fn all_roi_types_roundtrip_qpdata_preserving_uuid_metadata_planes_and_wkb_precision() {
        let tmp = std::env::temp_dir().join(format!(
            "qupath_roi_roundtrip_{}_{}",
            std::process::id(),
            generate_uuid().2
        ));
        fs::create_dir_all(&tmp).unwrap();
        let qprust1 = tmp.join("step1.qprust");
        let qpdata = tmp.join("data.qpdata");
        let qprust2 = tmp.join("step2.qprust");

        let exact_wkb = make_f64_wkb_polygon_with_hole();
        let mut metadata_map = HashMap::new();
        metadata_map.insert("author".to_string(), "tester".to_string());

        let meta_in = StoreMetaParsed {
            classes: vec![StoreClassEntry {
                name: "Tumor".to_string(),
                color: Some(0xFFC8_0000u32 as i32),
            }],
            measSchemas: vec![vec!["Custom Score".to_string()]],
            names: vec![
                "Pt".to_string(),
                "Ln".to_string(),
                "Pl".to_string(),
                "Rc".to_string(),
                "El".to_string(),
                "HolePoly".to_string(),
            ],
            metadatas: vec![metadata_map],
            ..Default::default()
        };
        let meta_bytes = serde_json::to_vec(&meta_in).unwrap();

        let make_ann = |roi_kind: u8,
                        name: &str,
                        z: i32,
                        t: i32,
                        rings: Vec<Ring>,
                        hole_flags: Vec<bool>,
                        roi_bounds: Option<[f32; 4]>,
                        raw_wkb: Option<Vec<u8>>,
                        metadata_idx: i32| {
            let (hi, lo, id) = generate_uuid();
            let mut a = LiveAnnotation {
                id,
                uuid_hi: hi,
                uuid_lo: lo,
                name: Some(name.to_string()),
                class_name: Some("Tumor".to_string()),
                color: 0xFFC8_0000u32 as i32,
                locked: name == "Rc",
                z,
                t,
                roi_kind,
                rings,
                hole_flags,
                roi_bounds,
                raw_wkb,
                metadata_idx,
                has_custom_color: true,
                meas_schema_idx: 0,
                meas_off: 0,
                meas_len: 1,
                ..LiveAnnotation::default()
            };
            a.recompute_metrics();
            a
        };

        let anns = vec![
            make_ann(
                ROI_POINTS,
                "Pt",
                2,
                3,
                vec![vec![[42.5, 99.25]]],
                vec![false],
                None,
                None,
                0,
            ),
            make_ann(
                ROI_LINE,
                "Ln",
                1,
                0,
                vec![vec![[90.0, 80.0], [10.0, 20.0]]],
                vec![false],
                None,
                None,
                -1,
            ),
            make_ann(
                ROI_POLYLINE,
                "Pl",
                0,
                2,
                vec![vec![[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]]],
                vec![false],
                None,
                None,
                -1,
            ),
            make_ann(
                ROI_RECTANGLE,
                "Rc",
                0,
                0,
                vec![rect_ring_from_bounds(50000.0, 40000.0, 50012.5, 40034.25)],
                vec![false],
                Some([50000.0, 40000.0, 12.5, 34.25]),
                None,
                -1,
            ),
            make_ann(
                ROI_ELLIPSE,
                "El",
                0,
                0,
                vec![ellipse_ring_from_bounds(10.0, 20.0, 50.0, 80.0, ELLIPSE_RING_SEGMENTS)],
                vec![false],
                Some([10.0, 20.0, 40.0, 60.0]),
                None,
                -1,
            ),
            {
                let (wr, wh) = parse_wkb_all_rings(&exact_wkb);
                make_ann(
                    ROI_WKB_GEOMETRY,
                    "HolePoly",
                    0,
                    0,
                    wr,
                    wh,
                    None,
                    Some(exact_wkb.clone()),
                    0,
                )
            },
        ];

        let mut objects = Vec::new();
        let (rhi, rlo, _) = generate_uuid();
        objects.push(CompactObject {
            uuid_hi: rhi,
            uuid_lo: rlo,
            parent_idx: -1,
            class_idx: -1,
            meas_schema_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });
        let mut verts = Vec::new();
        let mut wkb_buf = Vec::new();
        for (idx, a) in anns.iter().enumerate() {
            let (rk, roff, rlen) =
                encode_live_annotation_roi(a, 0, 0, &mut verts, &mut wkb_buf).unwrap();
            objects.push(CompactObject {
                uuid_hi: a.uuid_hi,
                uuid_lo: a.uuid_lo,
                parent_idx: 0,
                class_idx: 0,
                color: a.color,
                z: a.z,
                t: a.t,
                roi_off: roff,
                roi_len: rlen,
                nuc_off: 0,
                nuc_len: 0,
                meas_schema_idx: 0,
                meas_off: 0,
                meas_len: 1,
                min_x: a.bbox[0],
                min_y: a.bbox[1],
                max_x: a.bbox[2],
                max_y: a.bbox[3],
                centroid_x: a.centroid[0],
                centroid_y: a.centroid[1],
                area: a.area_px as f32,
                perimeter: a.perimeter_px as f32,
                kind: KIND_ANNOTATION,
                roi_kind: rk,
                nuc_kind: ROI_NONE,
                obj_flags: 2 | if a.locked { 1 } else { 0 },
                name_idx: idx as i32,
                metadata_idx: a.metadata_idx,
                _pad: 0,
            });
        }

        let meas_vals = [7.5f32];
        write_store_file_segmented_rust(
            &qprust1,
            0,
            0,
            &meta_bytes,
            &objects,
            SegmentedSlice::flat(&[]),
            &verts,
            SegmentedSlice::flat(&[]),
            &wkb_buf,
            SegmentedSlice::flat(&meas_vals),
        )
        .unwrap();

        let s1 = QpRustStore::open(&qprust1, 0, 0).unwrap();
        write_store_to_qpdata(&s1, &qpdata, None, false).unwrap();
        transcode_qpdata_to_qprust(&qpdata, &qprust2, 0, 0).unwrap();

        let s2 = QpRustStore::open(&qprust2, 0, 0).unwrap();
        let m2: StoreMetaParsed = serde_json::from_slice(s2.meta_json()).unwrap();
        let classes: Vec<ClassSpec> = m2
            .classes
            .iter()
            .map(|c| ClassSpec {
                name: c.name.clone(),
                color: c.color.unwrap_or(0),
            })
            .collect();
        let reloaded = extract_annotations_from_store(&s2, &m2, &classes);
        assert_eq!(reloaded.len(), anns.len());

        // 0: Single-point ROI_POINTS on z=2, t=3 with metadata & measurement preserved
        assert_eq!(reloaded[0].roi_kind, ROI_POINTS);
        assert_eq!(reloaded[0].id, anns[0].id);
        assert_eq!((reloaded[0].z, reloaded[0].t), (2, 3));
        assert_eq!(reloaded[0].rings, vec![vec![[42.5, 99.25]]]);
        assert!(reloaded[0].metadata_idx >= 0);
        assert_eq!(
            m2.metadatas[reloaded[0].metadata_idx as usize].get("author").map(String::as_str),
            Some("tester")
        );
        assert_eq!(reloaded[0].measurements, vec![("Custom Score".to_string(), 7.5)]);

        // 1: Reversed-direction ROI_LINE keeps exact endpoints & length 100 px
        assert_eq!(reloaded[1].roi_kind, ROI_LINE);
        assert_eq!((reloaded[1].z, reloaded[1].t), (1, 0));
        assert_eq!(reloaded[1].rings, vec![vec![[90.0, 80.0], [10.0, 20.0]]]);
        assert_eq!(reloaded[1].area_px, 0.0);
        assert!((reloaded[1].perimeter_px - 100.0).abs() < 1e-4);

        // 2: Open ROI_POLYLINE keeps exact vertices & open length 70 px
        assert_eq!(reloaded[2].roi_kind, ROI_POLYLINE);
        assert_eq!((reloaded[2].z, reloaded[2].t), (0, 2));
        assert_eq!(reloaded[2].rings, vec![vec![[0.0, 0.0], [30.0, 0.0], [30.0, 40.0]]]);
        assert_eq!(reloaded[2].area_px, 0.0);
        assert!((reloaded[2].perimeter_px - 70.0).abs() < 1e-4);

        // 3: ROI_RECTANGLE preserves exact [x, y, w, h] & locked flag
        assert_eq!(reloaded[3].roi_kind, ROI_RECTANGLE);
        assert!(reloaded[3].locked);
        assert_eq!(reloaded[3].roi_bounds, Some([50000.0, 40000.0, 12.5, 34.25]));
        assert!((reloaded[3].area_px - (12.5 * 34.25)).abs() < 1e-2);

        // 4: ROI_ELLIPSE preserves exact [x, y, w, h] & analytical area
        assert_eq!(reloaded[4].roi_kind, ROI_ELLIPSE);
        assert_eq!(reloaded[4].roi_bounds, Some([10.0, 20.0, 40.0, 60.0]));
        assert!((reloaded[4].area_px - std::f64::consts::PI * 20.0 * 30.0).abs() < 1e-2);

        // 5: ROI_WKB_GEOMETRY preserves exact raw f64 WKB bytes & interior hole!
        assert_eq!(reloaded[5].roi_kind, ROI_WKB_GEOMETRY);
        assert_eq!(reloaded[5].raw_wkb.as_deref(), Some(exact_wkb.as_slice()));
        assert_eq!(reloaded[5].hole_flags, vec![false, true]);
        assert!((reloaded[5].area_px - 9600.0).abs() < 1e-2);

        let _ = fs::remove_dir_all(&tmp);
    }

    #[test]
    fn subtract_artefact_skips_non_area_and_promotes_rect_to_wkb_with_hole() {
        let mut line = LiveAnnotation {
            id: "line-1".into(),
            roi_kind: ROI_LINE,
            rings: vec![vec![[0.0, 0.0], [100.0, 100.0]]],
            hole_flags: vec![false],
            ..LiveAnnotation::default()
        };
        line.recompute_metrics();
        let mut rect = LiveAnnotation {
            id: "rect-1".into(),
            roi_kind: ROI_RECTANGLE,
            rings: vec![rect_ring_from_bounds(0.0, 0.0, 100.0, 100.0)],
            hole_flags: vec![false],
            roi_bounds: Some([0.0, 0.0, 100.0, 100.0]),
            ..LiveAnnotation::default()
        };
        rect.recompute_metrics();

        let mut anns = vec![line, rect];
        let hole = vec![rect_ring_from_bounds(20.0, 20.0, 40.0, 40.0)];
        let mut prev = Vec::new();
        let updated = subtract_artefact_from_annotations(&mut anns, None, &hole, (0, 0), &mut prev);

        assert_eq!(updated, vec!["rect-1".to_string()]);
        assert_eq!(anns[0].roi_kind, ROI_LINE);
        assert_eq!(anns[0].rings.len(), 1);
        assert_eq!(anns[1].roi_kind, ROI_WKB_GEOMETRY);
        assert_eq!(anns[1].hole_flags, vec![false, true]);
        assert!((anns[1].area_px - 9600.0).abs() < 1e-3);
        assert!(anns[1].roi_bounds.is_none());

        // Crossing the image edge removes only the intersection, never an outside hole.
        let edge = vec![rect_ring_from_bounds(90.0, 0.0, 160.0, 100.0)];
        let first = subtract_artefact_from_annotations(&mut anns, None, &edge, (0, 0), &mut prev);
        assert_eq!(first, vec!["rect-1"]);
        assert!((anns[1].area_px - 8600.0).abs() < 1e-3);
        assert!(subtract_artefact_from_annotations(&mut anns, None, &edge, (0, 0), &mut prev).is_empty());
    }
}
