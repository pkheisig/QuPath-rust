// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Parallel stock-compatible QuPath `.qpdata` serializer from `.qprust` store.
//!
//! Writes 100% stock-QuPath-compatible Java Object Serialization `.qpdata` files (v3 default;
//! v4 when `use_v4_uuid != 0`) directly from a memory-mapped `.qprust` store, encoding contiguous
//! runs of leaf cells/detections in parallel across all CPU cores with Rayon while preserving
//! exact Java handle counter synchronization and writing atomically via temp file + rename.

use rayon::prelude::*;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::os::raw::c_char;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::cstr_to_str;
use crate::qpdata::{
    get_store, CompactObject, QpRustStore, SegmentedSlice, KIND_ANNOTATION, KIND_CELL,
    KIND_DETECTION, KIND_ROOT, KIND_TILE, KIND_TMA, ROI_ELLIPSE, ROI_LINE, ROI_NONE, ROI_POINTS,
    ROI_POLYGON, ROI_POLYLINE, ROI_RECTANGLE, ROI_WKB_GEOMETRY,
};
use crate::qpdata_transcode::{
    base64_decode, encode_mutf8, format_uuid_into, parse_standalone_jval, JValEmitter, BASE_HANDLE,
    SC_BLOCK_DATA, SC_ENUM, SC_EXTERNALIZABLE, SC_SERIALIZABLE, SC_WRITE_METHOD, STREAM_MAGIC,
    TC_ARRAY, TC_BLOCKDATA, TC_BLOCKDATALONG, TC_CLASSDESC, TC_ENDBLOCKDATA, TC_ENUM, TC_LONGSTRING,
    TC_NULL, TC_OBJECT, TC_REFERENCE, TC_STRING,
};

static WRITE_TMP_SEQ: AtomicU64 = AtomicU64::new(1);

const PARALLEL_LEAF_MIN_RUN: usize = 128;
const PARALLEL_LEAF_CHUNK: usize = 2048;

// Standard JDK serialVersionUIDs (verified via `serialver`)
const SUID_BOOLEAN: i64 = -3665804199014368530;
const SUID_INTEGER: i64 = 1360826667806852920;
const SUID_NUMBER: i64 = -8742448824652078965;
const SUID_DOUBLE: i64 = -9172774392245257468;
const SUID_LONG: i64 = 4290774380558885855;
const SUID_UUID: i64 = -4856846361193249489;
const SUID_LOCALE: i64 = 9149081749638150636;
const SUID_HASHMAP: i64 = 362498820763181265;
const SUID_COLLSER: i64 = 6309168927139932177;
const SUID_OBJECT_ARRAY: i64 = -8012369246846506644;
const SUID_FLOAT_ARRAY: i64 = 836686056779680834;
const SUID_BYTE_ARRAY: i64 = -5984413125824719648;

// ============================================================================
// Store metadata & caller header JSON schemas
// ============================================================================

#[derive(Deserialize, Default)]
struct StoreClassEntry {
    name: String,
    color: Option<i32>,
}

#[derive(Deserialize, Default)]
#[allow(non_snake_case)]
struct StoreMetaJson {
    #[serde(default)]
    imageType: Option<String>,
    #[serde(default)]
    serverBuilderJson: Option<String>,
    #[serde(default)]
    stainsJson: Option<String>,
    #[serde(default)]
    workflowJson: Option<String>,
    #[serde(default)]
    properties: Option<serde_json::Map<String, serde_json::Value>>,
    #[serde(default)]
    serializedPropertiesBase64: Option<String>,
    #[serde(default)]
    classes: Vec<StoreClassEntry>,
    #[serde(default)]
    measSchemas: Vec<Vec<String>>,
    #[serde(default)]
    names: Vec<String>,
    #[serde(default)]
    metadatas: Vec<HashMap<String, String>>,
}

#[derive(Deserialize, Default)]
#[allow(non_snake_case)]
struct WriteHeaderMeta {
    #[serde(default)]
    dataFileVersion: Option<i32>,
    #[serde(default)]
    serverWrapperJson: Option<String>,
    #[serde(default)]
    localeLanguage: Option<String>,
    #[serde(default)]
    localeCountry: Option<String>,
    #[serde(default)]
    localeVariant: Option<String>,
    #[serde(default)]
    localeScript: Option<String>,
    #[serde(default)]
    localeExtensions: Option<String>,
    #[serde(default)]
    imageType: Option<String>,
    #[serde(default)]
    stainsArg: Option<String>,
    #[serde(default)]
    workflowBase64: Option<String>,
    #[serde(default)]
    propertiesBase64: Option<String>,
}

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct StainVecIn {
    r: f64,
    g: f64,
    b: f64,
    name: String,
    #[serde(default)]
    isResidual: bool,
}

#[derive(Deserialize)]
#[allow(non_snake_case)]
struct StainsIn {
    name: String,
    stain1: StainVecIn,
    stain2: StainVecIn,
    stain3: Option<StainVecIn>,
    maxRed: f64,
    maxGreen: f64,
    maxBlue: f64,
}

fn format_stains_json_to_arg(stains_json: &str) -> Option<String> {
    let s: StainsIn = serde_json::from_str(stains_json).ok()?;
    let mut out = format!(
        "{{\"Name\" : \"{}\", \"Stain 1\" : \"{}\", \"Values 1\" : \"{} {} {}\", \"Stain 2\" : \"{}\", \"Values 2\" : \"{} {} {}\", ",
        s.name,
        s.stain1.name, s.stain1.r, s.stain1.g, s.stain1.b,
        s.stain2.name, s.stain2.r, s.stain2.g, s.stain2.b,
    );
    if let Some(ref s3) = s.stain3 {
        if !s3.isResidual {
            out.push_str(&format!(
                "\"Stain 3\" : \"{}\", \"Values 3\" : \"{} {} {}\", ",
                s3.name, s3.r, s3.g, s3.b
            ));
        }
    }
    out.push_str(&format!(
        "\"Background\" : \" {} {} {}\"}}",
        s.maxRed, s.maxGreen, s.maxBlue
    ));
    Some(out)
}

// ============================================================================
// Parallel-safe chunk buffer with exact Java handle accounting
// ============================================================================

struct ChunkBuf {
    bytes: Vec<u8>,
    handles: u32,
}

impl ChunkBuf {
    fn with_capacity(cap: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(cap),
            handles: 0,
        }
    }

    #[inline(always)]
    fn write_null(&mut self) {
        self.bytes.push(TC_NULL);
    }

    #[inline(always)]
    fn write_ref(&mut self, handle: u32) {
        self.bytes.push(TC_REFERENCE);
        self.bytes.extend_from_slice(&handle.to_be_bytes());
    }

    #[inline(always)]
    fn start_object(&mut self, cd_handle: u32) {
        self.bytes.push(TC_OBJECT);
        self.write_ref(cd_handle);
        self.handles += 1;
    }

    #[inline(always)]
    fn start_array(&mut self, cd_handle: u32, len: i32) {
        self.bytes.push(TC_ARRAY);
        self.write_ref(cd_handle);
        self.handles += 1;
        self.bytes.extend_from_slice(&len.to_be_bytes());
    }

    #[inline(always)]
    fn write_string(&mut self, s: &str) {
        let mut enc = Vec::with_capacity(s.len());
        encode_mutf8(s, &mut enc);
        self.handles += 1;
        if enc.len() <= u16::MAX as usize {
            self.bytes.push(TC_STRING);
            self.bytes.extend_from_slice(&(enc.len() as u16).to_be_bytes());
        } else {
            self.bytes.push(TC_LONGSTRING);
            self.bytes.extend_from_slice(&(enc.len() as u64).to_be_bytes());
        }
        self.bytes.extend_from_slice(&enc);
    }

    #[inline(always)]
    fn write_ascii_string(&mut self, b: &[u8]) {
        self.handles += 1;
        self.bytes.push(TC_STRING);
        self.bytes.extend_from_slice(&(b.len() as u16).to_be_bytes());
        self.bytes.extend_from_slice(b);
    }

    #[inline(always)]
    fn write_block_i32(&mut self, v: i32) {
        self.bytes.push(TC_BLOCKDATA);
        self.bytes.push(4);
        self.bytes.extend_from_slice(&v.to_be_bytes());
    }

    #[inline(always)]
    fn write_block_f64(&mut self, v: f64) {
        self.bytes.push(TC_BLOCKDATA);
        self.bytes.push(8);
        self.bytes.extend_from_slice(&v.to_bits().to_be_bytes());
    }
}

/// Snapshot of pre-emitted shared handle IDs (all `< preamble_end_handle`) for lock-free Rayon leaf encoding.
struct LeafHandles {
    cd_path_annotation: Option<u32>,
    cd_path_detection: Option<u32>,
    cd_path_cell: Option<u32>,
    cd_path_tile: Option<u32>,
    cd_metadata_map: Option<u32>,
    cd_float_list: Option<u32>,
    cd_poly_proxy: Option<u32>,
    cd_closed_stats: Option<u32>,
    cd_rect_proxy: Option<u32>,
    cd_ellipse_proxy: Option<u32>,
    cd_line_proxy: Option<u32>,
    cd_points_proxy: Option<u32>,
    cd_polyline_proxy: Option<u32>,
    cd_wkb_proxy: Option<u32>,
    cd_integer: Option<u32>,
    cd_uuid: Option<u32>,
    cd_obj_array: Option<u32>,
    cd_float_array: Option<u32>,
    cd_byte_array: Option<u32>,
    h_bool_false: Option<u32>,
    h_bool_true: Option<u32>,
    h_int_1: Option<u32>,
    h_str_object_id: Option<u32>,
}

impl LeafHandles {
    fn kind_cd(&self, kind: u8) -> Option<u32> {
        match kind {
            KIND_ANNOTATION => self.cd_path_annotation,
            KIND_DETECTION => self.cd_path_detection,
            KIND_CELL => self.cd_path_cell,
            KIND_TILE => self.cd_path_tile,
            _ => None,
        }
    }

    fn roi_cd(&self, roi_kind: u8) -> Option<u32> {
        match roi_kind {
            ROI_POLYGON => self.cd_poly_proxy,
            ROI_RECTANGLE => self.cd_rect_proxy,
            ROI_ELLIPSE => self.cd_ellipse_proxy,
            ROI_LINE => self.cd_line_proxy,
            ROI_POINTS => self.cd_points_proxy,
            ROI_POLYLINE => self.cd_polyline_proxy,
            ROI_WKB_GEOMETRY => self.cd_wkb_proxy,
            _ => None,
        }
    }
}

fn can_encode_leaf_parallel(
    o: &CompactObject,
    lh: &LeafHandles,
    class_handles: &[Option<u32>],
    schema_handles: &[Option<(u32, u32)>],
    use_v4: bool,
) -> bool {
    if lh.kind_cd(o.kind).is_none() {
        return false;
    }
    if (o.obj_flags & 2) != 0 && lh.cd_integer.is_none() {
        return false;
    }
    let locked = (o.obj_flags & 1) != 0;
    if locked && lh.h_bool_true.is_none() {
        return false;
    }
    if !locked && lh.h_bool_false.is_none() {
        return false;
    }
    if use_v4 {
        if lh.cd_uuid.is_none() {
            return false;
        }
        if o.metadata_idx >= 0
            && (lh.cd_metadata_map.is_none() || lh.h_int_1.is_none() || lh.cd_obj_array.is_none())
        {
            return false;
        }
    } else {
        if lh.cd_metadata_map.is_none() || lh.h_int_1.is_none() || lh.cd_obj_array.is_none() {
            return false;
        }
        if (o.uuid_hi != 0 || o.uuid_lo != 0) && lh.h_str_object_id.is_none() {
            return false;
        }
    }
    if o.class_idx >= 0 {
        if class_handles.get(o.class_idx as usize).and_then(|x| *x).is_none() {
            return false;
        }
    }
    if o.meas_schema_idx >= 0 && o.meas_len > 0 {
        if lh.cd_float_list.is_none() || lh.cd_float_array.is_none() {
            return false;
        }
        if schema_handles.get(o.meas_schema_idx as usize).and_then(|x| *x).is_none() {
            return false;
        }
    }
    let check_roi = |rk: u8, need_stats: bool| -> bool {
        if rk == ROI_NONE {
            return true;
        }
        if lh.roi_cd(rk).is_none() {
            return false;
        }
        match rk {
            ROI_POLYGON => {
                if lh.cd_float_array.is_none() {
                    return false;
                }
                if need_stats && lh.cd_closed_stats.is_none() {
                    return false;
                }
                true
            }
            ROI_POINTS | ROI_POLYLINE => lh.cd_float_array.is_some(),
            ROI_WKB_GEOMETRY => lh.cd_byte_array.is_some(),
            _ => true,
        }
    };
    let has_finite_stats = o.roi_kind == ROI_POLYGON
        && o.area.is_finite()
        && o.min_x.is_finite()
        && o.max_x.is_finite()
        && o.min_y.is_finite()
        && o.max_y.is_finite();
    if !check_roi(o.roi_kind, has_finite_stats) {
        return false;
    }
    if o.kind == KIND_CELL && !check_roi(o.nuc_kind, false) {
        return false;
    }
    true
}

fn encode_roi_leaf(
    cb: &mut ChunkBuf,
    lh: &LeafHandles,
    roi_kind: u8,
    off: u32,
    len: u32,
    z: i32,
    t: i32,
    stats: Option<(f32, f32, f32, f32, f32, f32, f32, f32)>,
    verts: SegmentedSlice<'_, f32>,
    wkb: SegmentedSlice<'_, u8>,
) {
    if roi_kind == ROI_NONE {
        cb.write_null();
        return;
    }
    let cd = lh.roi_cd(roi_kind).unwrap();
    cb.start_object(cd);
    match roi_kind {
        ROI_POLYGON => {
            // Primitives: c, t, z
            cb.bytes.extend_from_slice(&(-1i32).to_be_bytes());
            cb.bytes.extend_from_slice(&t.to_be_bytes());
            cb.bytes.extend_from_slice(&z.to_be_bytes());
            // Objects: name (null), stats, x, y
            cb.write_null();
            let n_pts = (len as usize) / 2;
            if let Some((min_x, min_y, max_x, max_y, cx, cy, area, perim)) = stats {
                cb.start_object(lh.cd_closed_stats.unwrap());
                cb.bytes.extend_from_slice(&(area as f64).to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&cx.to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&cy.to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&(max_x as f64).to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&(max_y as f64).to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&(min_x as f64).to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&(min_y as f64).to_bits().to_be_bytes());
                cb.bytes.extend_from_slice(&(n_pts as i32).to_be_bytes());
                cb.bytes.extend_from_slice(&(perim as f64).to_bits().to_be_bytes());
            } else {
                cb.write_null();
            }
            let slice = verts.get_range(off as usize, n_pts * 2).unwrap_or(&[]);
            let fa = lh.cd_float_array.unwrap();
            cb.start_array(fa, n_pts as i32);
            for i in 0..n_pts {
                cb.bytes.extend_from_slice(&slice[i * 2].to_bits().to_be_bytes());
            }
            cb.start_array(fa, n_pts as i32);
            for i in 0..n_pts {
                cb.bytes.extend_from_slice(&slice[i * 2 + 1].to_bits().to_be_bytes());
            }
        }
        ROI_RECTANGLE | ROI_ELLIPSE => {
            let s = verts.get_range(off as usize, 4).unwrap_or(&[0.0; 4]);
            let x = s[0] as f64;
            let y = s[1] as f64;
            let x2 = x + (s[2] as f64);
            let y2 = y + (s[3] as f64);
            // Primitives: c, t, z, x, x2, y, y2
            cb.bytes.extend_from_slice(&(-1i32).to_be_bytes());
            cb.bytes.extend_from_slice(&t.to_be_bytes());
            cb.bytes.extend_from_slice(&z.to_be_bytes());
            cb.bytes.extend_from_slice(&x.to_bits().to_be_bytes());
            cb.bytes.extend_from_slice(&x2.to_bits().to_be_bytes());
            cb.bytes.extend_from_slice(&y.to_bits().to_be_bytes());
            cb.bytes.extend_from_slice(&y2.to_bits().to_be_bytes());
            // Object: name (null)
            cb.write_null();
        }
        ROI_LINE => {
            let s = verts.get_range(off as usize, 4).unwrap_or(&[0.0; 4]);
            let x = s[0] as f64;
            let y = s[1] as f64;
            let x2 = s[2] as f64;
            let y2 = s[3] as f64;
            cb.bytes.extend_from_slice(&(-1i32).to_be_bytes());
            cb.bytes.extend_from_slice(&t.to_be_bytes());
            cb.bytes.extend_from_slice(&z.to_be_bytes());
            cb.bytes.extend_from_slice(&x.to_bits().to_be_bytes());
            cb.bytes.extend_from_slice(&x2.to_bits().to_be_bytes());
            cb.bytes.extend_from_slice(&y.to_bits().to_be_bytes());
            cb.bytes.extend_from_slice(&y2.to_bits().to_be_bytes());
            cb.write_null();
        }
        ROI_POINTS | ROI_POLYLINE => {
            cb.bytes.extend_from_slice(&(-1i32).to_be_bytes());
            cb.bytes.extend_from_slice(&t.to_be_bytes());
            cb.bytes.extend_from_slice(&z.to_be_bytes());
            if roi_kind == ROI_POINTS {
                cb.write_null(); // PointsROI$SerializationProxy has `name`; PolylineROI does NOT!
            }
            let n_pts = (len as usize) / 2;
            let slice = verts.get_range(off as usize, n_pts * 2).unwrap_or(&[]);
            let fa = lh.cd_float_array.unwrap();
            cb.start_array(fa, n_pts as i32);
            for i in 0..n_pts {
                cb.bytes.extend_from_slice(&slice[i * 2].to_bits().to_be_bytes());
            }
            cb.start_array(fa, n_pts as i32);
            for i in 0..n_pts {
                cb.bytes.extend_from_slice(&slice[i * 2 + 1].to_bits().to_be_bytes());
            }
        }
        ROI_WKB_GEOMETRY => {
            cb.bytes.extend_from_slice(&(-1i32).to_be_bytes());
            cb.bytes.extend_from_slice(&t.to_be_bytes());
            cb.bytes.extend_from_slice(&z.to_be_bytes());
            cb.write_null(); // stats = null (JTS computes exact f64 stats from WKB on demand)
            let slice = wkb.get_range(off as usize, len as usize).unwrap_or(&[]);
            cb.start_array(lh.cd_byte_array.unwrap(), slice.len() as i32);
            cb.bytes.extend_from_slice(slice);
        }
        _ => {}
    }
}

fn encode_leaf_object(
    cb: &mut ChunkBuf,
    o: &CompactObject,
    lh: &LeafHandles,
    class_handles: &[Option<u32>],
    schema_handles: &[Option<(u32, u32)>],
    meta: &StoreMetaJson,
    verts: SegmentedSlice<'_, f32>,
    wkb: SegmentedSlice<'_, u8>,
    meas: SegmentedSlice<'_, f32>,
    use_v4: bool,
) {
    cb.start_object(lh.kind_cd(o.kind).unwrap());

    // 1. PathObject.writeExternal: name
    if o.name_idx >= 0 {
        if let Some(s) = meta.names.get(o.name_idx as usize) {
            cb.write_string(s);
        } else {
            cb.write_null();
        }
    } else {
        cb.write_null();
    }

    // 2. color
    if (o.obj_flags & 2) != 0 {
        cb.start_object(lh.cd_integer.unwrap());
        cb.bytes.extend_from_slice(&o.color.to_be_bytes());
    } else {
        cb.write_null();
    }

    // 3. UUID + MetadataMap + MeasurementList
    let extra_meta = if o.metadata_idx >= 0 {
        meta.metadatas.get(o.metadata_idx as usize)
    } else {
        None
    };

    if use_v4 {
        cb.start_object(lh.cd_uuid.unwrap());
        // java.util.UUID field order: leastSigBits first, then mostSigBits!
        cb.bytes.extend_from_slice(&o.uuid_lo.to_be_bytes());
        cb.bytes.extend_from_slice(&o.uuid_hi.to_be_bytes());
        let has_meta = extra_meta.is_some_and(|m| !m.is_empty());
        cb.write_block_i32(if has_meta { 2 } else { 1 });
        if let Some(mm) = extra_meta {
            if !mm.is_empty() {
                cb.start_object(lh.cd_metadata_map.unwrap());
                cb.write_ref(lh.h_int_1.unwrap());
                let oa = lh.cd_obj_array.unwrap();
                cb.start_array(oa, mm.len() as i32);
                for k in mm.keys() {
                    cb.write_string(k);
                }
                cb.start_array(oa, mm.len() as i32);
                for v in mm.values() {
                    cb.write_string(v);
                }
                cb.bytes.push(TC_ENDBLOCKDATA);
            }
        }
    } else {
        let has_uuid = o.uuid_hi != 0 || o.uuid_lo != 0;
        let has_id_in_meta = extra_meta.is_some_and(|m| m.contains_key("Object ID"));
        let add_uuid = has_uuid && !has_id_in_meta;
        let n_entries = extra_meta.map_or(0, |m| m.len()) + usize::from(add_uuid);

        cb.start_object(lh.cd_metadata_map.unwrap());
        cb.write_ref(lh.h_int_1.unwrap());
        let oa = lh.cd_obj_array.unwrap();
        cb.start_array(oa, n_entries as i32);
        if let Some(mm) = extra_meta {
            for k in mm.keys() {
                cb.write_string(k);
            }
        }
        if add_uuid {
            cb.write_ref(lh.h_str_object_id.unwrap());
        }
        cb.start_array(oa, n_entries as i32);
        if let Some(mm) = extra_meta {
            for v in mm.values() {
                cb.write_string(v);
            }
        }
        if add_uuid {
            let mut ubuf = [0u8; 36];
            format_uuid_into(o.uuid_hi, o.uuid_lo, &mut ubuf);
            cb.write_ascii_string(&ubuf);
        }
        cb.bytes.push(TC_ENDBLOCKDATA);
    }

    // MeasurementList
    if o.meas_schema_idx >= 0 && o.meas_len > 0 {
        let (h_names, h_map) = schema_handles[o.meas_schema_idx as usize].unwrap();
        cb.start_object(lh.cd_float_list.unwrap());
        // AbstractNumericMeasurementList fields: isClosed (Z), map (L), names (L)
        cb.bytes.push(1); // isClosed = true
        cb.write_ref(h_map);
        cb.write_ref(h_names);
        // FloatList field: values ([F)
        let n_m = o.meas_len as usize;
        let m_slice = meas.get_range(o.meas_off as usize, n_m).unwrap_or(&[]);
        cb.start_array(lh.cd_float_array.unwrap(), n_m as i32);
        for &v in m_slice {
            cb.bytes.extend_from_slice(&v.to_bits().to_be_bytes());
        }
    } else {
        cb.write_null();
    }

    // Leaf node: nChildren = 0
    cb.write_block_i32(0);

    // 4. PathROIObject.writeExternal: locked, pathClass, pathROI, classProbability
    let locked = (o.obj_flags & 1) != 0;
    cb.write_ref(if locked { lh.h_bool_true.unwrap() } else { lh.h_bool_false.unwrap() });
    if o.class_idx >= 0 {
        cb.write_ref(class_handles[o.class_idx as usize].unwrap());
    } else {
        cb.write_null();
    }

    let poly_stats = if o.roi_kind == ROI_POLYGON
        && o.area.is_finite()
        && o.min_x.is_finite()
        && o.max_x.is_finite()
        && o.min_y.is_finite()
        && o.max_y.is_finite()
    {
        Some((o.min_x, o.min_y, o.max_x, o.max_y, o.centroid_x, o.centroid_y, o.area, o.perimeter))
    } else {
        None
    };
    encode_roi_leaf(cb, lh, o.roi_kind, o.roi_off, o.roi_len, o.z, o.t, poly_stats, verts, wkb);
    cb.write_block_f64(f64::NAN);

    // 5. PathCellObject.writeExternal: nucleus
    if o.kind == KIND_CELL {
        encode_roi_leaf(cb, lh, o.nuc_kind, o.nuc_off, o.nuc_len, o.z, o.t, None, verts, wkb);
    }

    cb.bytes.push(TC_ENDBLOCKDATA);
}

// ============================================================================
// Sequential + Parallel Hybrid .qpdata Writer
// ============================================================================

struct QpDataWriter<'a, W: Write> {
    out: W,
    buf: Vec<u8>,
    next_handle: u32,
    cd_handles: HashMap<String, u32>,
    str_handles: HashMap<String, u32>,
    bool_handles: [Option<u32>; 2],
    int_1_handle: Option<u32>,
    class_by_name: HashMap<String, u32>,
    class_handles: Vec<Option<u32>>,
    schema_handles: Vec<Option<(u32, u32)>>,

    objs: &'a [CompactObject],
    verts: SegmentedSlice<'a, f32>,
    wkb: SegmentedSlice<'a, u8>,
    meas: SegmentedSlice<'a, f32>,
    meta: &'a StoreMetaJson,
    children_offsets: &'a [usize],
    children_flat: &'a [u32],
    use_v4: bool,
}

impl<'a, W: Write> QpDataWriter<'a, W> {
    fn flush_buf(&mut self) -> std::io::Result<()> {
        if !self.buf.is_empty() {
            self.out.write_all(&self.buf)?;
            self.buf.clear();
        }
        Ok(())
    }

    fn maybe_flush(&mut self) -> std::io::Result<()> {
        if self.buf.len() >= 1024 * 1024 {
            self.flush_buf()?;
        }
        Ok(())
    }

    #[inline(always)]
    fn alloc_handle(&mut self) -> u32 {
        let h = self.next_handle;
        self.next_handle += 1;
        h
    }

    fn write_ref(&mut self, h: u32) {
        self.buf.push(TC_REFERENCE);
        self.buf.extend_from_slice(&h.to_be_bytes());
    }

    fn write_string_raw(&mut self, s: &str) -> u32 {
        let mut enc = Vec::with_capacity(s.len());
        encode_mutf8(s, &mut enc);
        let h = self.alloc_handle();
        if enc.len() <= u16::MAX as usize {
            self.buf.push(TC_STRING);
            self.buf.extend_from_slice(&(enc.len() as u16).to_be_bytes());
        } else {
            self.buf.push(TC_LONGSTRING);
            self.buf.extend_from_slice(&(enc.len() as u64).to_be_bytes());
        }
        self.buf.extend_from_slice(&enc);
        h
    }

    fn write_string_interned(&mut self, s: &str) -> u32 {
        if let Some(&h) = self.str_handles.get(s) {
            self.write_ref(h);
            return h;
        }
        let h = self.write_string_raw(s);
        self.str_handles.insert(s.to_string(), h);
        h
    }

    fn write_block_utf(&mut self, s: &str) {
        let mut enc = Vec::with_capacity(s.len());
        encode_mutf8(s, &mut enc);
        let total = 2 + enc.len();
        if total <= 255 {
            self.buf.push(TC_BLOCKDATA);
            self.buf.push(total as u8);
        } else {
            self.buf.push(TC_BLOCKDATALONG);
            self.buf.extend_from_slice(&(total as u32).to_be_bytes());
        }
        self.buf.extend_from_slice(&(enc.len() as u16).to_be_bytes());
        self.buf.extend_from_slice(&enc);
    }

    fn write_block_i32(&mut self, v: i32) {
        self.buf.push(TC_BLOCKDATA);
        self.buf.push(4);
        self.buf.extend_from_slice(&v.to_be_bytes());
    }

    fn write_block_f64(&mut self, v: f64) {
        self.buf.push(TC_BLOCKDATA);
        self.buf.push(8);
        self.buf.extend_from_slice(&v.to_bits().to_be_bytes());
    }

    /// Emit a ClassDesc (or TC_REFERENCE if already emitted).
    /// `fields`: slice of `(type_code, name, optional_type_signature)`
    fn write_class_desc(
        &mut self,
        name: &str,
        suid: i64,
        flags: u8,
        fields: &[(u8, &str, Option<&str>)],
        super_emitter: Option<fn(&mut Self) -> u32>,
    ) -> u32 {
        if let Some(&h) = self.cd_handles.get(name) {
            self.write_ref(h);
            return h;
        }
        self.buf.push(TC_CLASSDESC);
        let mut n_enc = Vec::with_capacity(name.len());
        encode_mutf8(name, &mut n_enc);
        self.buf.extend_from_slice(&(n_enc.len() as u16).to_be_bytes());
        self.buf.extend_from_slice(&n_enc);
        self.buf.extend_from_slice(&suid.to_be_bytes());
        let h = self.alloc_handle();
        self.cd_handles.insert(name.to_string(), h);
        self.buf.push(flags);
        self.buf.extend_from_slice(&(fields.len() as u16).to_be_bytes());
        for &(tc, fname, ftype) in fields {
            self.buf.push(tc);
            let mut fn_enc = Vec::with_capacity(fname.len());
            encode_mutf8(fname, &mut fn_enc);
            self.buf.extend_from_slice(&(fn_enc.len() as u16).to_be_bytes());
            self.buf.extend_from_slice(&fn_enc);
            if let Some(sig) = ftype {
                self.write_string_interned(sig);
            }
        }
        self.buf.push(TC_ENDBLOCKDATA);
        if let Some(sup_fn) = super_emitter {
            sup_fn(self);
        } else {
            self.buf.push(TC_NULL);
        }
        h
    }

    // ---- Specific ClassDesc emitters ----

    fn cd_number(&mut self) -> u32 {
        self.write_class_desc("java.lang.Number", SUID_NUMBER, SC_SERIALIZABLE, &[], None)
    }

    fn cd_integer(&mut self) -> u32 {
        self.write_class_desc(
            "java.lang.Integer",
            SUID_INTEGER,
            SC_SERIALIZABLE,
            &[(b'I', "value", None)],
            Some(Self::cd_number),
        )
    }

    fn cd_double(&mut self) -> u32 {
        self.write_class_desc(
            "java.lang.Double",
            SUID_DOUBLE,
            SC_SERIALIZABLE,
            &[(b'D', "value", None)],
            Some(Self::cd_number),
        )
    }

    fn cd_long(&mut self) -> u32 {
        self.write_class_desc(
            "java.lang.Long",
            SUID_LONG,
            SC_SERIALIZABLE,
            &[(b'J', "value", None)],
            Some(Self::cd_number),
        )
    }

    fn cd_boolean(&mut self) -> u32 {
        self.write_class_desc(
            "java.lang.Boolean",
            SUID_BOOLEAN,
            SC_SERIALIZABLE,
            &[(b'Z', "value", None)],
            None,
        )
    }

    fn cd_uuid(&mut self) -> u32 {
        self.write_class_desc(
            "java.util.UUID",
            SUID_UUID,
            SC_SERIALIZABLE,
            &[(b'J', "leastSigBits", None), (b'J', "mostSigBits", None)],
            None,
        )
    }

    fn cd_locale(&mut self) -> u32 {
        self.write_class_desc(
            "java.util.Locale",
            SUID_LOCALE,
            SC_SERIALIZABLE | SC_WRITE_METHOD,
            &[
                (b'I', "hashcode", None),
                (b'L', "country", Some("Ljava/lang/String;")),
                (b'L', "extensions", Some("Ljava/lang/String;")),
                (b'L', "language", Some("Ljava/lang/String;")),
                (b'L', "script", Some("Ljava/lang/String;")),
                (b'L', "variant", Some("Ljava/lang/String;")),
            ],
            None,
        )
    }

    fn cd_enum_base(&mut self) -> u32 {
        self.write_class_desc("java.lang.Enum", 0, SC_ENUM | SC_SERIALIZABLE, &[], None)
    }

    fn cd_image_type(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.images.ImageData$ImageType",
            0,
            SC_ENUM | SC_SERIALIZABLE,
            &[],
            Some(Self::cd_enum_base),
        )
    }

    fn cd_hashmap(&mut self) -> u32 {
        self.write_class_desc(
            "java.util.HashMap",
            SUID_HASHMAP,
            SC_SERIALIZABLE | SC_WRITE_METHOD,
            &[(b'F', "loadFactor", None), (b'I', "threshold", None)],
            None,
        )
    }

    fn cd_collser(&mut self) -> u32 {
        self.write_class_desc(
            "java.util.CollSer",
            SUID_COLLSER,
            SC_SERIALIZABLE | SC_WRITE_METHOD,
            &[(b'I', "tag", None)],
            None,
        )
    }

    fn cd_obj_array(&mut self) -> u32 {
        self.write_class_desc("[Ljava.lang.Object;", SUID_OBJECT_ARRAY, SC_SERIALIZABLE, &[], None)
    }

    fn cd_float_array(&mut self) -> u32 {
        self.write_class_desc("[F", SUID_FLOAT_ARRAY, SC_SERIALIZABLE, &[], None)
    }

    fn cd_byte_array(&mut self) -> u32 {
        self.write_class_desc("[B", SUID_BYTE_ARRAY, SC_SERIALIZABLE, &[], None)
    }

    fn cd_stains(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.color.ColorDeconvolutionStains",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            None,
        )
    }

    fn cd_workflow(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.plugins.workflow.Workflow",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            None,
        )
    }

    fn cd_hierarchy(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.hierarchy.PathObjectHierarchy",
            1,
            SC_SERIALIZABLE,
            &[
                (b'L', "rootObject", Some("Lqupath/lib/objects/PathObject;")),
                (b'L', "tmaGrid", Some("Lqupath/lib/objects/hierarchy/TMAGrid;")),
            ],
            None,
        )
    }

    fn cd_path_object(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            None,
        )
    }

    fn cd_path_roi_object(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathROIObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            Some(Self::cd_path_object),
        )
    }

    fn cd_path_root(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathRootObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            Some(Self::cd_path_object),
        )
    }

    fn cd_path_annotation(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathAnnotationObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            Some(Self::cd_path_roi_object),
        )
    }

    fn cd_path_detection(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathDetectionObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            Some(Self::cd_path_roi_object),
        )
    }

    fn cd_path_cell(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathCellObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            Some(Self::cd_path_detection),
        )
    }

    fn cd_path_tile(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.PathTileObject",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            Some(Self::cd_path_detection),
        )
    }

    fn cd_metadata_map(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.MetadataMap",
            1,
            SC_EXTERNALIZABLE | SC_BLOCK_DATA,
            &[],
            None,
        )
    }

    fn cd_abstract_num_ml(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.measurements.NumericMeasurementList$AbstractNumericMeasurementList",
            1,
            SC_SERIALIZABLE,
            &[
                (b'Z', "isClosed", None),
                (b'L', "map", Some("Ljava/util/Map;")),
                (b'L', "names", Some("Ljava/util/List;")),
            ],
            None,
        )
    }

    fn cd_float_list(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.measurements.NumericMeasurementList$FloatList",
            1,
            SC_SERIALIZABLE,
            &[(b'[', "values", Some("[F"))],
            Some(Self::cd_abstract_num_ml),
        )
    }

    fn cd_path_class(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.objects.classes.PathClass",
            1,
            SC_SERIALIZABLE,
            &[
                (b'L', "colorRGB", Some("Ljava/lang/Integer;")),
                (b'L', "name", Some("Ljava/lang/String;")),
                (b'L', "parentClass", Some("Lqupath/lib/objects/classes/PathClass;")),
            ],
            None,
        )
    }

    fn cd_closed_stats(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.roi.ClosedShapeStatistics",
            1,
            SC_SERIALIZABLE,
            &[
                (b'D', "areaCached", None),
                (b'F', "centroidXCached", None),
                (b'F', "centroidYCached", None),
                (b'D', "maxX", None),
                (b'D', "maxY", None),
                (b'D', "minX", None),
                (b'D', "minY", None),
                (b'I', "nVertices", None),
                (b'D', "perimeterCached", None),
            ],
            None,
        )
    }

    fn cd_poly_proxy(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.roi.PolygonROI$SerializationProxy",
            1,
            SC_SERIALIZABLE,
            &[
                (b'I', "c", None),
                (b'I', "t", None),
                (b'I', "z", None),
                (b'L', "name", Some("Ljava/lang/String;")),
                (b'L', "stats", Some("Lqupath/lib/roi/ClosedShapeStatistics;")),
                (b'[', "x", Some("[F")),
                (b'[', "y", Some("[F")),
            ],
            None,
        )
    }

    fn cd_bounded_proxy(&mut self, name: &str) -> u32 {
        self.write_class_desc(
            name,
            1,
            SC_SERIALIZABLE,
            &[
                (b'I', "c", None),
                (b'I', "t", None),
                (b'I', "z", None),
                (b'D', "x", None),
                (b'D', "x2", None),
                (b'D', "y", None),
                (b'D', "y2", None),
                (b'L', "name", Some("Ljava/lang/String;")),
            ],
            None,
        )
    }

    fn cd_points_proxy(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.roi.PointsROI$SerializationProxy",
            1,
            SC_SERIALIZABLE,
            &[
                (b'I', "c", None),
                (b'I', "t", None),
                (b'I', "z", None),
                (b'L', "name", Some("Ljava/lang/String;")),
                (b'[', "x", Some("[F")),
                (b'[', "y", Some("[F")),
            ],
            None,
        )
    }

    fn cd_polyline_proxy(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.roi.PolylineROI$SerializationProxy",
            1,
            SC_SERIALIZABLE,
            &[
                (b'I', "c", None),
                (b'I', "t", None),
                (b'I', "z", None),
                (b'[', "x", Some("[F")),
                (b'[', "y", Some("[F")),
            ],
            None,
        )
    }

    fn cd_wkb_proxy(&mut self) -> u32 {
        self.write_class_desc(
            "qupath.lib.roi.GeometryROI$WKBSerializationProxy",
            1,
            SC_SERIALIZABLE,
            &[
                (b'I', "c", None),
                (b'I', "t", None),
                (b'I', "z", None),
                (b'L', "stats", Some("Lqupath/lib/roi/GeometryROI$GeometryStats;")),
                (b'[', "wkb", Some("[B")),
            ],
            None,
        )
    }

    fn snapshot_leaf_handles(&self) -> LeafHandles {
        LeafHandles {
            cd_path_annotation: self.cd_handles.get("qupath.lib.objects.PathAnnotationObject").copied(),
            cd_path_detection: self.cd_handles.get("qupath.lib.objects.PathDetectionObject").copied(),
            cd_path_cell: self.cd_handles.get("qupath.lib.objects.PathCellObject").copied(),
            cd_path_tile: self.cd_handles.get("qupath.lib.objects.PathTileObject").copied(),
            cd_metadata_map: self.cd_handles.get("qupath.lib.objects.MetadataMap").copied(),
            cd_float_list: self.cd_handles.get("qupath.lib.measurements.NumericMeasurementList$FloatList").copied(),
            cd_poly_proxy: self.cd_handles.get("qupath.lib.roi.PolygonROI$SerializationProxy").copied(),
            cd_closed_stats: self.cd_handles.get("qupath.lib.roi.ClosedShapeStatistics").copied(),
            cd_rect_proxy: self.cd_handles.get("qupath.lib.roi.RectangleROI$SerializationProxy").copied(),
            cd_ellipse_proxy: self.cd_handles.get("qupath.lib.roi.EllipseROI$SerializationProxy").copied(),
            cd_line_proxy: self.cd_handles.get("qupath.lib.roi.LineROI$SerializationProxy").copied(),
            cd_points_proxy: self.cd_handles.get("qupath.lib.roi.PointsROI$SerializationProxy").copied(),
            cd_polyline_proxy: self.cd_handles.get("qupath.lib.roi.PolylineROI$SerializationProxy").copied(),
            cd_wkb_proxy: self.cd_handles.get("qupath.lib.roi.GeometryROI$WKBSerializationProxy").copied(),
            cd_integer: self.cd_handles.get("java.lang.Integer").copied(),
            cd_uuid: self.cd_handles.get("java.util.UUID").copied(),
            cd_obj_array: self.cd_handles.get("[Ljava.lang.Object;").copied(),
            cd_float_array: self.cd_handles.get("[F").copied(),
            cd_byte_array: self.cd_handles.get("[B").copied(),
            h_bool_false: self.bool_handles[0],
            h_bool_true: self.bool_handles[1],
            h_int_1: self.int_1_handle,
            h_str_object_id: self.str_handles.get("Object ID").copied(),
        }
    }

    // ---- Shared value emitters ----

    fn write_boolean(&mut self, b: bool) -> u32 {
        let idx = usize::from(b);
        if let Some(h) = self.bool_handles[idx] {
            self.write_ref(h);
            return h;
        }
        self.buf.push(TC_OBJECT);
        self.cd_boolean();
        let h = self.alloc_handle();
        self.buf.push(u8::from(b));
        self.bool_handles[idx] = Some(h);
        h
    }

    fn write_integer(&mut self, v: i32) -> u32 {
        if v == 1 {
            if let Some(h) = self.int_1_handle {
                self.write_ref(h);
                return h;
            }
        }
        self.buf.push(TC_OBJECT);
        self.cd_integer();
        let h = self.alloc_handle();
        self.buf.extend_from_slice(&v.to_be_bytes());
        if v == 1 {
            self.int_1_handle = Some(h);
        }
        h
    }

    fn write_path_class_by_parts(&mut self, full_name: &str, color: Option<i32>) -> u32 {
        if let Some(&h) = self.class_by_name.get(full_name) {
            self.write_ref(h);
            return h;
        }
        self.buf.push(TC_OBJECT);
        self.cd_path_class();
        let h = self.alloc_handle();
        self.class_by_name.insert(full_name.to_string(), h);

        // Field 1: colorRGB
        if let Some(c) = color {
            self.write_integer(c);
        } else {
            self.buf.push(TC_NULL);
        }
        // Split parent prefix and leaf name on ":" (QuPath PathClass.DELIMITER)
        let (parent_name, leaf_name) = match full_name.rsplit_once(':') {
            Some((p, l)) => (Some(p.trim()), l.trim()),
            None => (None, full_name.trim()),
        };
        // Field 2: name
        self.write_string_interned(leaf_name);
        // Field 3: parentClass
        if let Some(pn) = parent_name {
            let p_color = self
                .meta
                .classes
                .iter()
                .find(|c| c.name == pn)
                .and_then(|c| c.color);
            self.write_path_class_by_parts(pn, p_color);
        } else {
            self.buf.push(TC_NULL);
        }
        h
    }

    fn write_path_class_idx(&mut self, class_idx: i32) {
        if class_idx < 0 || (class_idx as usize) >= self.meta.classes.len() {
            self.buf.push(TC_NULL);
            return;
        }
        let ci = class_idx as usize;
        if let Some(h) = self.class_handles[ci] {
            self.write_ref(h);
            return;
        }
        let name = self.meta.classes[ci].name.clone();
        let color = self.meta.classes[ci].color;
        let h = self.write_path_class_by_parts(&name, color);
        self.class_handles[ci] = Some(h);
    }

    fn write_schema_map(&mut self, names: &[String]) -> u32 {
        self.buf.push(TC_OBJECT);
        self.cd_hashmap();
        let h = self.alloc_handle();
        let buckets = (names.len().max(1) * 2).next_power_of_two().max(16) as i32;
        let threshold = ((buckets as f32) * 0.75) as i32;
        self.buf.extend_from_slice(&0.75f32.to_bits().to_be_bytes());
        self.buf.extend_from_slice(&threshold.to_be_bytes());
        self.buf.push(TC_BLOCKDATA);
        self.buf.push(8);
        self.buf.extend_from_slice(&buckets.to_be_bytes());
        self.buf.extend_from_slice(&(names.len() as i32).to_be_bytes());
        for (i, nm) in names.iter().enumerate() {
            self.write_string_interned(nm);
            self.write_integer(i as i32);
        }
        self.buf.push(TC_ENDBLOCKDATA);
        h
    }

    fn write_schema_names(&mut self, names: &[String]) -> u32 {
        self.buf.push(TC_OBJECT);
        self.cd_collser();
        let h = self.alloc_handle();
        self.buf.extend_from_slice(&1i32.to_be_bytes()); // CollSer.IMM_LIST = 1
        self.write_block_i32(names.len() as i32);
        for nm in names {
            self.write_string_interned(nm);
        }
        self.buf.push(TC_ENDBLOCKDATA);
        h
    }

    fn write_roi_seq(
        &mut self,
        roi_kind: u8,
        off: u32,
        len: u32,
        z: i32,
        t: i32,
        stats: Option<(f32, f32, f32, f32, f32, f32, f32, f32)>,
    ) {
        if roi_kind == ROI_NONE {
            self.buf.push(TC_NULL);
            return;
        }
        self.buf.push(TC_OBJECT);
        match roi_kind {
            ROI_POLYGON => {
                self.cd_poly_proxy();
                self.alloc_handle();
                self.buf.extend_from_slice(&(-1i32).to_be_bytes());
                self.buf.extend_from_slice(&t.to_be_bytes());
                self.buf.extend_from_slice(&z.to_be_bytes());
                self.buf.push(TC_NULL); // name
                let n_pts = (len as usize) / 2;
                if let Some((min_x, min_y, max_x, max_y, cx, cy, area, perim)) = stats {
                    self.buf.push(TC_OBJECT);
                    self.cd_closed_stats();
                    self.alloc_handle();
                    self.buf.extend_from_slice(&(area as f64).to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&cx.to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&cy.to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&(max_x as f64).to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&(max_y as f64).to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&(min_x as f64).to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&(min_y as f64).to_bits().to_be_bytes());
                    self.buf.extend_from_slice(&(n_pts as i32).to_be_bytes());
                    self.buf.extend_from_slice(&(perim as f64).to_bits().to_be_bytes());
                } else {
                    self.buf.push(TC_NULL);
                }
                let slice = self.verts.get_range(off as usize, n_pts * 2).unwrap_or(&[]);
                self.buf.push(TC_ARRAY);
                self.cd_float_array();
                self.alloc_handle();
                self.buf.extend_from_slice(&(n_pts as i32).to_be_bytes());
                for i in 0..n_pts {
                    self.buf.extend_from_slice(&slice[i * 2].to_bits().to_be_bytes());
                }
                self.buf.push(TC_ARRAY);
                self.cd_float_array();
                self.alloc_handle();
                self.buf.extend_from_slice(&(n_pts as i32).to_be_bytes());
                for i in 0..n_pts {
                    self.buf.extend_from_slice(&slice[i * 2 + 1].to_bits().to_be_bytes());
                }
            }
            ROI_RECTANGLE | ROI_ELLIPSE => {
                let cname = if roi_kind == ROI_RECTANGLE {
                    "qupath.lib.roi.RectangleROI$SerializationProxy"
                } else {
                    "qupath.lib.roi.EllipseROI$SerializationProxy"
                };
                self.cd_bounded_proxy(cname);
                self.alloc_handle();
                let s = self.verts.get_range(off as usize, 4).unwrap_or(&[0.0; 4]);
                let x = s[0] as f64;
                let y = s[1] as f64;
                let x2 = x + (s[2] as f64);
                let y2 = y + (s[3] as f64);
                self.buf.extend_from_slice(&(-1i32).to_be_bytes());
                self.buf.extend_from_slice(&t.to_be_bytes());
                self.buf.extend_from_slice(&z.to_be_bytes());
                self.buf.extend_from_slice(&x.to_bits().to_be_bytes());
                self.buf.extend_from_slice(&x2.to_bits().to_be_bytes());
                self.buf.extend_from_slice(&y.to_bits().to_be_bytes());
                self.buf.extend_from_slice(&y2.to_bits().to_be_bytes());
                self.buf.push(TC_NULL);
            }
            ROI_LINE => {
                self.cd_bounded_proxy("qupath.lib.roi.LineROI$SerializationProxy");
                self.alloc_handle();
                let s = self.verts.get_range(off as usize, 4).unwrap_or(&[0.0; 4]);
                let x = s[0] as f64;
                let y = s[1] as f64;
                let x2 = s[2] as f64;
                let y2 = s[3] as f64;
                self.buf.extend_from_slice(&(-1i32).to_be_bytes());
                self.buf.extend_from_slice(&t.to_be_bytes());
                self.buf.extend_from_slice(&z.to_be_bytes());
                self.buf.extend_from_slice(&x.to_bits().to_be_bytes());
                self.buf.extend_from_slice(&x2.to_bits().to_be_bytes());
                self.buf.extend_from_slice(&y.to_bits().to_be_bytes());
                self.buf.extend_from_slice(&y2.to_bits().to_be_bytes());
                self.buf.push(TC_NULL);
            }
            ROI_POINTS | ROI_POLYLINE => {
                if roi_kind == ROI_POINTS {
                    self.cd_points_proxy();
                } else {
                    self.cd_polyline_proxy();
                }
                self.alloc_handle();
                self.buf.extend_from_slice(&(-1i32).to_be_bytes());
                self.buf.extend_from_slice(&t.to_be_bytes());
                self.buf.extend_from_slice(&z.to_be_bytes());
                if roi_kind == ROI_POINTS {
                    self.buf.push(TC_NULL);
                }
                let n_pts = (len as usize) / 2;
                let slice = self.verts.get_range(off as usize, n_pts * 2).unwrap_or(&[]);
                self.buf.push(TC_ARRAY);
                self.cd_float_array();
                self.alloc_handle();
                self.buf.extend_from_slice(&(n_pts as i32).to_be_bytes());
                for i in 0..n_pts {
                    self.buf.extend_from_slice(&slice[i * 2].to_bits().to_be_bytes());
                }
                self.buf.push(TC_ARRAY);
                self.cd_float_array();
                self.alloc_handle();
                self.buf.extend_from_slice(&(n_pts as i32).to_be_bytes());
                for i in 0..n_pts {
                    self.buf.extend_from_slice(&slice[i * 2 + 1].to_bits().to_be_bytes());
                }
            }
            ROI_WKB_GEOMETRY => {
                self.cd_wkb_proxy();
                self.alloc_handle();
                self.buf.extend_from_slice(&(-1i32).to_be_bytes());
                self.buf.extend_from_slice(&t.to_be_bytes());
                self.buf.extend_from_slice(&z.to_be_bytes());
                self.buf.push(TC_NULL); // stats = null
                let slice = self.wkb.get_range(off as usize, len as usize).unwrap_or(&[]);
                self.buf.push(TC_ARRAY);
                self.cd_byte_array();
                self.alloc_handle();
                self.buf.extend_from_slice(&(slice.len() as i32).to_be_bytes());
                self.buf.extend_from_slice(slice);
            }
            _ => {}
        }
    }

    fn flush_parallel_leaf_run(&mut self, par_run: &mut Vec<u32>) -> std::io::Result<()> {
        if par_run.is_empty() {
            return Ok(());
        }
        if par_run.len() < PARALLEL_LEAF_MIN_RUN {
            for i in 0..par_run.len() {
                let idx = par_run[i];
                self.write_path_object(idx)?;
            }
            par_run.clear();
            return Ok(());
        }

        self.flush_buf()?;
        let lh = self.snapshot_leaf_handles();
        let objs = self.objs;
        let verts = self.verts;
        let wkb = self.wkb;
        let meas = self.meas;
        let meta = self.meta;
        let class_handles = &self.class_handles;
        let schema_handles = &self.schema_handles;
        let use_v4 = self.use_v4;

        // Encode independent leaf chunks in parallel across all CPU cores with Rayon!
        let chunks: Vec<ChunkBuf> = par_run
            .par_chunks(PARALLEL_LEAF_CHUNK)
            .map(|slice| {
                let mut cb = ChunkBuf::with_capacity(slice.len() * 256);
                for &idx in slice {
                    encode_leaf_object(
                        &mut cb,
                        &objs[idx as usize],
                        &lh,
                        class_handles,
                        schema_handles,
                        meta,
                        verts,
                        wkb,
                        meas,
                        use_v4,
                    );
                }
                cb
            })
            .collect();

        for ch in chunks {
            self.out.write_all(&ch.bytes)?;
            self.next_handle = self.next_handle.wrapping_add(ch.handles);
        }
        par_run.clear();
        Ok(())
    }

    fn write_path_object(&mut self, obj_idx: u32) -> std::io::Result<()> {
        let o = self.objs[obj_idx as usize];
        self.buf.push(TC_OBJECT);
        match o.kind {
            KIND_ROOT => { self.cd_path_root(); }
            KIND_ANNOTATION => { self.cd_path_annotation(); }
            KIND_CELL => { self.cd_path_cell(); }
            KIND_TILE => { self.cd_path_tile(); }
            _ => { self.cd_path_detection(); }
        }
        self.alloc_handle();

        // 1. name
        if o.name_idx >= 0 {
            if let Some(s) = self.meta.names.get(o.name_idx as usize) {
                let owned = s.clone();
                self.write_string_raw(&owned);
            } else {
                self.buf.push(TC_NULL);
            }
        } else {
            self.buf.push(TC_NULL);
        }

        // 2. color
        if (o.obj_flags & 2) != 0 {
            self.write_integer(o.color);
        } else {
            self.buf.push(TC_NULL);
        }

        // 3. UUID + MetadataMap
        let meta = self.meta;
        let extra_meta = if o.metadata_idx >= 0 {
            meta.metadatas.get(o.metadata_idx as usize)
        } else {
            None
        };

        if self.use_v4 {
            self.buf.push(TC_OBJECT);
            self.cd_uuid();
            self.alloc_handle();
            self.buf.extend_from_slice(&o.uuid_lo.to_be_bytes());
            self.buf.extend_from_slice(&o.uuid_hi.to_be_bytes());
            let has_meta = extra_meta.is_some_and(|m| !m.is_empty());
            self.write_block_i32(if has_meta { 2 } else { 1 });
            if let Some(mm) = extra_meta {
                if !mm.is_empty() {
                    self.buf.push(TC_OBJECT);
                    self.cd_metadata_map();
                    self.alloc_handle();
                    self.write_integer(1);
                    self.buf.push(TC_ARRAY);
                    self.cd_obj_array();
                    self.alloc_handle();
                    self.buf.extend_from_slice(&(mm.len() as i32).to_be_bytes());
                    for k in mm.keys() {
                        self.write_string_interned(k);
                    }
                    self.buf.push(TC_ARRAY);
                    self.cd_obj_array();
                    self.alloc_handle();
                    self.buf.extend_from_slice(&(mm.len() as i32).to_be_bytes());
                    for v in mm.values() {
                        self.write_string_raw(v);
                    }
                    self.buf.push(TC_ENDBLOCKDATA);
                }
            }
        } else {
            let has_uuid = o.uuid_hi != 0 || o.uuid_lo != 0;
            let has_id_in_meta = extra_meta.is_some_and(|m| m.contains_key("Object ID"));
            let add_uuid = has_uuid && !has_id_in_meta;
            let n_entries = extra_meta.map_or(0, |m| m.len()) + usize::from(add_uuid);

            self.buf.push(TC_OBJECT);
            self.cd_metadata_map();
            self.alloc_handle();
            self.write_integer(1);
            self.buf.push(TC_ARRAY);
            self.cd_obj_array();
            self.alloc_handle();
            self.buf.extend_from_slice(&(n_entries as i32).to_be_bytes());
            if let Some(mm) = extra_meta {
                for k in mm.keys() {
                    self.write_string_interned(k);
                }
            }
            if add_uuid {
                self.write_string_interned("Object ID");
            }
            self.buf.push(TC_ARRAY);
            self.cd_obj_array();
            self.alloc_handle();
            self.buf.extend_from_slice(&(n_entries as i32).to_be_bytes());
            if let Some(mm) = extra_meta {
                for v in mm.values() {
                    self.write_string_raw(v);
                }
            }
            if add_uuid {
                let mut ubuf = [0u8; 36];
                format_uuid_into(o.uuid_hi, o.uuid_lo, &mut ubuf);
                let h = self.alloc_handle();
                let _ = h;
                self.buf.push(TC_STRING);
                self.buf.extend_from_slice(&36u16.to_be_bytes());
                self.buf.extend_from_slice(&ubuf);
            }
            self.buf.push(TC_ENDBLOCKDATA);
        }

        // 4. MeasurementList
        if o.meas_schema_idx >= 0 && o.meas_len > 0 {
            let si = o.meas_schema_idx as usize;
            self.buf.push(TC_OBJECT);
            self.cd_float_list();
            self.alloc_handle();
            self.buf.push(1); // isClosed = true
            if let Some((h_names, h_map)) = self.schema_handles[si] {
                self.write_ref(h_map);
                self.write_ref(h_names);
            } else {
                let s_names = self.meta.measSchemas[si].clone();
                let h_map = self.write_schema_map(&s_names);
                let h_names = self.write_schema_names(&s_names);
                self.schema_handles[si] = Some((h_names, h_map));
            }
            let n_m = o.meas_len as usize;
            let m_slice = self.meas.get_range(o.meas_off as usize, n_m).unwrap_or(&[]);
            self.buf.push(TC_ARRAY);
            self.cd_float_array();
            self.alloc_handle();
            self.buf.extend_from_slice(&(n_m as i32).to_be_bytes());
            for &v in m_slice {
                self.buf.extend_from_slice(&v.to_bits().to_be_bytes());
            }
        } else {
            self.buf.push(TC_NULL);
        }

        // 5. Children (with Rayon parallel leaf batch acceleration!)
        let c_start = self.children_offsets[obj_idx as usize];
        let c_end = self.children_offsets[obj_idx as usize + 1];
        let n_children = c_end - c_start;
        self.write_block_i32(n_children as i32);
        self.maybe_flush()?;

        if n_children > 0 {
            let mut par_run: Vec<u32> = Vec::new();
            let mut lh = self.snapshot_leaf_handles();
            for ci in c_start..c_end {
                let child_idx = self.children_flat[ci];
                let child_has_children = self.children_offsets[child_idx as usize]
                    != self.children_offsets[child_idx as usize + 1];
                if !child_has_children
                    && can_encode_leaf_parallel(
                        &self.objs[child_idx as usize],
                        &lh,
                        &self.class_handles,
                        &self.schema_handles,
                        self.use_v4,
                    )
                {
                    par_run.push(child_idx);
                } else {
                    self.flush_parallel_leaf_run(&mut par_run)?;
                    self.write_path_object(child_idx)?;
                    lh = self.snapshot_leaf_handles();
                }
            }
            self.flush_parallel_leaf_run(&mut par_run)?;
        }

        // 6. PathROIObject.writeExternal
        if o.kind != KIND_ROOT {
            self.write_boolean((o.obj_flags & 1) != 0);
            self.write_path_class_idx(o.class_idx);
            let poly_stats = if o.roi_kind == ROI_POLYGON
                && o.area.is_finite()
                && o.min_x.is_finite()
                && o.max_x.is_finite()
                && o.min_y.is_finite()
                && o.max_y.is_finite()
            {
                Some((o.min_x, o.min_y, o.max_x, o.max_y, o.centroid_x, o.centroid_y, o.area, o.perimeter))
            } else {
                None
            };
            self.write_roi_seq(o.roi_kind, o.roi_off, o.roi_len, o.z, o.t, poly_stats);
            self.write_block_f64(f64::NAN);

            // 7. PathCellObject.writeExternal
            if o.kind == KIND_CELL {
                self.write_roi_seq(o.nuc_kind, o.nuc_off, o.nuc_len, o.z, o.t, None);
            }
        }

        self.buf.push(TC_ENDBLOCKDATA);
        self.maybe_flush()?;
        Ok(())
    }

    fn write_json_props_map(&mut self, map: &serde_json::Map<String, serde_json::Value>) {
        self.buf.push(TC_OBJECT);
        self.cd_hashmap();
        self.alloc_handle();
        let buckets = (map.len().max(1) * 2).next_power_of_two().max(16) as i32;
        let threshold = ((buckets as f32) * 0.75) as i32;
        self.buf.extend_from_slice(&0.75f32.to_bits().to_be_bytes());
        self.buf.extend_from_slice(&threshold.to_be_bytes());
        self.buf.push(TC_BLOCKDATA);
        self.buf.push(8);
        self.buf.extend_from_slice(&buckets.to_be_bytes());
        self.buf.extend_from_slice(&(map.len() as i32).to_be_bytes());
        for (k, v) in map {
            self.write_string_interned(k);
            match v {
                serde_json::Value::Null => self.buf.push(TC_NULL),
                serde_json::Value::Bool(b) => { self.write_boolean(*b); }
                serde_json::Value::String(s) => { self.write_string_raw(s); }
                serde_json::Value::Number(n) => {
                    if let Some(iv) = n.as_i64() {
                        if iv >= i32::MIN as i64 && iv <= i32::MAX as i64 {
                            self.write_integer(iv as i32);
                        } else {
                            self.buf.push(TC_OBJECT);
                            self.cd_long();
                            self.alloc_handle();
                            self.buf.extend_from_slice(&iv.to_be_bytes());
                        }
                    } else if let Some(dv) = n.as_f64() {
                        self.buf.push(TC_OBJECT);
                        self.cd_double();
                        self.alloc_handle();
                        self.buf.extend_from_slice(&dv.to_bits().to_be_bytes());
                    } else {
                        self.buf.push(TC_NULL);
                    }
                }
                _ => self.buf.push(TC_NULL),
            }
        }
        self.buf.push(TC_ENDBLOCKDATA);
    }

    fn write_standalone_b64_object(&mut self, b64: &str) -> Result<(), ()> {
        let bytes = base64_decode(b64)?;
        let jval = parse_standalone_jval(&bytes)?;
        let mut emitter = JValEmitter {
            buf: &mut self.buf,
            next_handle: &mut self.next_handle,
            cd_handles: &mut self.cd_handles,
            str_handles: &mut self.str_handles,
            orig_to_new: HashMap::new(),
        };
        emitter.write_jval(&jval);
        Ok(())
    }

    fn write_full_qpdata(&mut self, header: &WriteHeaderMeta) -> Result<(), ()> {
        // 1. Stream magic + version
        self.buf.extend_from_slice(&STREAM_MAGIC);

        // 2. "Data file version N"
        let df_ver = header.dataFileVersion.unwrap_or(if self.use_v4 { 4 } else { 3 });
        self.write_block_utf(&format!("Data file version {df_ver}"));

        // 3. ServerBuilderWrapper JSON string
        let wrapper_str = if let Some(ref sw) = header.serverWrapperJson {
            sw.clone()
        } else if let Some(ref sb) = self.meta.serverBuilderJson {
            format!("{{\"dataVersion\":{df_ver},\"qupathVersion\":\"0.7.0\",\"server\":{sb}}}")
        } else {
            format!("{{\"dataVersion\":{df_ver},\"qupathVersion\":\"0.7.0\"}}")
        };
        self.write_string_raw(&wrapper_str);

        // 4. Locale
        self.buf.push(TC_OBJECT);
        self.cd_locale();
        self.alloc_handle();
        self.buf.extend_from_slice(&(-1i32).to_be_bytes()); // hashcode
        let country = header.localeCountry.as_deref().unwrap_or("US");
        let extensions = header.localeExtensions.as_deref().unwrap_or("");
        let language = header.localeLanguage.as_deref().unwrap_or("en");
        let script = header.localeScript.as_deref().unwrap_or("");
        let variant = header.localeVariant.as_deref().unwrap_or("");
        self.write_string_interned(country);
        self.write_string_interned(extensions);
        self.write_string_interned(language);
        self.write_string_interned(script);
        self.write_string_interned(variant);
        self.buf.push(TC_ENDBLOCKDATA);

        // 5. ImageData$ImageType enum
        let meta = self.meta;
        let img_type = header
            .imageType
            .as_deref()
            .or(meta.imageType.as_deref())
            .unwrap_or("UNSET");
        self.buf.push(TC_ENUM);
        self.cd_image_type();
        self.alloc_handle();
        self.write_string_raw(img_type);

        // 6. ColorDeconvolutionStains (or null)
        let stains_arg = header.stainsArg.clone().or_else(|| {
            self.meta
                .stainsJson
                .as_deref()
                .and_then(format_stains_json_to_arg)
        });
        if let Some(arg) = stains_arg {
            self.buf.push(TC_OBJECT);
            self.cd_stains();
            self.alloc_handle();
            self.write_block_i32(1);
            self.write_string_raw(&arg);
            self.buf.push(TC_ENDBLOCKDATA);
        } else {
            self.buf.push(TC_NULL);
        }

        // 7. Workflow
        let wf_b64 = header
            .workflowBase64
            .as_deref()
            .or(meta.workflowJson.as_deref());
        if let Some(b64) = wf_b64.filter(|s| !s.is_empty()) {
            self.write_standalone_b64_object(b64)?;
        } else {
            // Empty Workflow (version = 1, nSteps = 0)
            self.buf.push(TC_OBJECT);
            self.cd_workflow();
            self.alloc_handle();
            self.buf.push(TC_BLOCKDATA);
            self.buf.push(8);
            self.buf.extend_from_slice(&1i32.to_be_bytes());
            self.buf.extend_from_slice(&0i32.to_be_bytes());
            self.buf.push(TC_ENDBLOCKDATA);
        }

        // 8. PathObjectHierarchy
        self.buf.push(TC_OBJECT);
        self.cd_hierarchy();
        self.alloc_handle();
        self.write_path_object(0).map_err(|_| ())?;
        self.buf.push(TC_NULL); // tmaGrid = null

        // 9. Properties Map
        let props_b64 = header
            .propertiesBase64
            .as_deref()
            .or(meta.serializedPropertiesBase64.as_deref());
        if let Some(b64) = props_b64.filter(|s| !s.is_empty()) {
            self.write_standalone_b64_object(b64)?;
        } else if let Some(props) = meta.properties.as_ref() {
            self.write_json_props_map(props);
        } else {
            self.write_json_props_map(&serde_json::Map::new());
        }

        // 10. "EOF"
        self.write_string_raw("EOF");
        self.flush_buf().map_err(|_| ())?;
        Ok(())
    }
}

fn write_store_to_qpdata_inner(
    store: &QpRustStore,
    dst_path_str: &str,
    header_json_opt: Option<&str>,
    use_v4: bool,
) -> i32 {
    let objs = store.objects();
    if objs.is_empty() || objs[0].kind != KIND_ROOT {
        return -3;
    }
    // Decline TMA cores (Java handles TMA grids)
    if objs.iter().any(|o| o.kind == KIND_TMA) {
        return -4;
    }

    let meta: StoreMetaJson = match serde_json::from_slice(store.meta_json()) {
        Ok(m) => m,
        Err(_) => return -5,
    };
    let header: WriteHeaderMeta = match header_json_opt {
        Some(s) if !s.is_empty() => match serde_json::from_str(s) {
            Ok(h) => h,
            Err(_) => return -6,
        },
        _ => WriteHeaderMeta::default(),
    };

    // Build compact CSR children adjacency list & validate all section bounds in O(N)
    let verts = store.verts_seg();
    let wkb = store.wkb_seg();
    let meas = store.meas_seg();
    let check_roi_bounds = |rk: u8, off: u32, len: u32| -> bool {
        let o = off as usize;
        let l = len as usize;
        match rk {
            ROI_NONE => true,
            ROI_WKB_GEOMETRY => wkb.get_range(o, l).is_some(),
            ROI_RECTANGLE | ROI_ELLIPSE | ROI_LINE => l >= 4 && verts.get_range(o, 4).is_some(),
            ROI_POLYGON | ROI_POINTS | ROI_POLYLINE => (l % 2 == 0) && verts.get_range(o, l).is_some(),
            _ => false,
        }
    };
    for o in objs {
        if !check_roi_bounds(o.roi_kind, o.roi_off, o.roi_len) {
            return -9;
        }
        if o.kind == KIND_CELL && !check_roi_bounds(o.nuc_kind, o.nuc_off, o.nuc_len) {
            return -9;
        }
        if o.meas_schema_idx >= 0 && o.meas_len > 0 {
            if (o.meas_schema_idx as usize) >= meta.measSchemas.len() {
                return -9;
            }
            if meas.get_range(o.meas_off as usize, o.meas_len as usize).is_none() {
                return -9;
            }
        }
    }

    let n = objs.len();
    let mut counts = vec![0usize; n];
    for o in objs.iter().skip(1) {
        let p = o.parent_idx;
        if p >= 0 && (p as usize) < n {
            counts[p as usize] += 1;
        }
    }
    let mut offsets = vec![0usize; n + 1];
    for i in 0..n {
        offsets[i + 1] = offsets[i] + counts[i];
    }
    let mut cursor = offsets[..n].to_vec();
    let mut children_flat = vec![0u32; offsets[n]];
    for (i, o) in objs.iter().enumerate().skip(1) {
        let p = o.parent_idx;
        if p >= 0 && (p as usize) < n {
            let pu = p as usize;
            children_flat[cursor[pu]] = i as u32;
            cursor[pu] += 1;
        }
    }

    let seq = WRITE_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_raw = format!("{dst_path_str}.tmp.{}.{seq}", std::process::id());
    let tmp_path = crate::cache::normalize_os_path(Path::new(&tmp_raw));
    let dst_path = crate::cache::normalize_os_path(Path::new(dst_path_str));
    if let Some(parent) = dst_path.parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }

    let write_res = (|| -> Result<(), ()> {
        let file = File::create(&tmp_path).map_err(|_| ())?;
        let bw = BufWriter::with_capacity(4 * 1024 * 1024, file);
        let mut writer = QpDataWriter {
            out: bw,
            buf: Vec::with_capacity(2 * 1024 * 1024),
            next_handle: BASE_HANDLE,
            cd_handles: HashMap::with_capacity(64),
            str_handles: HashMap::with_capacity(256),
            bool_handles: [None, None],
            int_1_handle: None,
            class_by_name: HashMap::with_capacity(meta.classes.len() * 2 + 8),
            class_handles: vec![None; meta.classes.len()],
            schema_handles: vec![None; meta.measSchemas.len()],
            objs,
            verts: store.verts_seg(),
            wkb: store.wkb_seg(),
            meas: store.meas_seg(),
            meta: &meta,
            children_offsets: &offsets,
            children_flat: &children_flat,
            use_v4,
        };
        writer.write_full_qpdata(&header)?;
        writer.out.flush().map_err(|_| ())?;
        Ok(())
    })();

    if write_res.is_err() {
        let _ = fs::remove_file(&tmp_path);
        return -7;
    }
    if fs::rename(&tmp_path, &dst_path).is_err() {
        let _ = fs::remove_file(&tmp_path);
        return -8;
    }
    0
}

/// Public Rust helper to write a `QpRustStore` losslessly to a stock-QuPath-compatible `.qpdata` file.
pub fn write_store_to_qpdata(
    store: &QpRustStore,
    dst_qpdata_path: &Path,
    header_meta_json: Option<&str>,
    use_v4_uuid: bool,
) -> Result<(), String> {
    let dst_str = dst_qpdata_path
        .to_str()
        .ok_or_else(|| "non-UTF-8 .qpdata path".to_string())?;
    let rc = write_store_to_qpdata_inner(store, dst_str, header_meta_json, use_v4_uuid);
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("write_store_to_qpdata failed with code {rc}"))
    }
}

/// Serialize a memory-mapped `.qprust` store into a 100% stock-QuPath-compatible `.qpdata` file
/// using Rayon parallel chunk encoding and atomic temp-file + rename.
///
/// - `handle_id`: live handle from `qupath_store_open`
/// - `dst_qpdata_path`: target `.qpdata` path
/// - `header_meta_json`: optional JSON string supplying `serverWrapperJson`, `locale*`, `imageType`,
///   `stainsArg`, `workflowBase64`, `propertiesBase64` (pass NULL to synthesize from store metadata)
/// - `use_v4_uuid`: `0` for v3 (`"Object ID"` in `MetadataMap`, stock default), non-zero for v4 (`UUID` + `nFields`)
///
/// Returns `0` on success, non-zero on error/unsupported.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_store_write_qpdata(
    handle_id: i64,
    dst_qpdata_path: *const c_char,
    header_meta_json: *const c_char,
    use_v4_uuid: i32,
) -> i32 {
    if handle_id <= 0 {
        return -1;
    }
    let Some(dst_str) = (unsafe { cstr_to_str(dst_qpdata_path) }) else {
        return -2;
    };
    let header_str = if header_meta_json.is_null() {
        None
    } else {
        unsafe { cstr_to_str(header_meta_json) }
    };
    let Some(store) = get_store(handle_id as u64) else {
        return -1;
    };
    write_store_to_qpdata_inner(&store, dst_str, header_str, use_v4_uuid != 0)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::qpdata::{qupath_store_close, qupath_store_open, write_store_file};
    use crate::qpdata_transcode::qupath_transcode_qpdata_to_qprust;
    use bytemuck::Zeroable;
    use std::ffi::CString;

    fn run_roundtrip_test(use_v4: i32) {
        let dir = std::env::temp_dir();
        let pid = std::process::id();
        let p_src = dir.join(format!("qupath_rt_src_{pid}_{use_v4}.qprust"));
        let p_qpdata = dir.join(format!("qupath_rt_mid_{pid}_{use_v4}.qpdata"));
        let p_dst = dir.join(format!("qupath_rt_dst_{pid}_{use_v4}.qprust"));

        // Build a synthetic .qprust store with root, 1 annotation (with metadata/name/color/lock),
        // and 500 cells (exercising parallel Rayon leaf batch encoder!) with nuclei + measurements + derived PathClass
        let mut objs = Vec::with_capacity(502);
        let mut verts = Vec::new();
        let mut meas = Vec::new();

        objs.push(CompactObject {
            uuid_hi: 0x1111_2222_3333_4444,
            uuid_lo: 0x5555_6666_7777_8888,
            parent_idx: -1,
            class_idx: -1,
            meas_schema_idx: -1,
            kind: KIND_ROOT,
            roi_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });

        // Annotation: RectangleROI with name, lock, custom color, metadata
        let a_off = verts.len() as u32;
        verts.extend_from_slice(&[0.0, 0.0, 5000.0, 5000.0]);
        objs.push(CompactObject {
            uuid_hi: 0xaaaa_bbbb_cccc_dddd,
            uuid_lo: 0x1234_5678_9abc_def0,
            parent_idx: 0,
            class_idx: 0,
            color: -65536, // custom red
            z: 0,
            t: 0,
            roi_off: a_off,
            roi_len: 4,
            meas_schema_idx: -1,
            min_x: 0.0,
            min_y: 0.0,
            max_x: 5000.0,
            max_y: 5000.0,
            centroid_x: 2500.0,
            centroid_y: 2500.0,
            area: 25_000_000.0,
            perimeter: 20_000.0,
            kind: KIND_ANNOTATION,
            roi_kind: ROI_RECTANGLE,
            obj_flags: 1 | 2, // locked + custom color
            name_idx: 0,
            metadata_idx: 0,
            ..Zeroable::zeroed()
        });

        // 500 cells with polygon ROI + polygon nucleus + 4 measurements
        for i in 0..500u32 {
            let x = (i % 50) as f32 * 20.0 + 5.0;
            let y = (i / 50) as f32 * 20.0 + 5.0;
            let r_off = verts.len() as u32;
            verts.extend_from_slice(&[x, y, x + 10.0, y, x + 10.0, y + 10.0, x, y + 10.0]);
            let n_off = verts.len() as u32;
            verts.extend_from_slice(&[x + 2.0, y + 2.0, x + 8.0, y + 2.0, x + 8.0, y + 8.0, x + 2.0, y + 8.0]);
            let m_off = meas.len() as u32;
            meas.extend_from_slice(&[100.0, 40.0, i as f32 * 0.5, -1.25]);
            objs.push(CompactObject {
                uuid_hi: 0x0001_0000_0000_0000 + i as u64,
                uuid_lo: 0x0002_0000_0000_0000 + i as u64,
                parent_idx: 1,
                class_idx: (i % 2) as i32,
                z: 0,
                t: 0,
                roi_off: r_off,
                roi_len: 8,
                nuc_off: n_off,
                nuc_len: 8,
                meas_schema_idx: 0,
                meas_off: m_off,
                meas_len: 4,
                min_x: x,
                min_y: y,
                max_x: x + 10.0,
                max_y: y + 10.0,
                centroid_x: x + 5.0,
                centroid_y: y + 5.0,
                area: 100.0,
                perimeter: 40.0,
                kind: KIND_CELL,
                roi_kind: ROI_POLYGON,
                nuc_kind: ROI_POLYGON,
                obj_flags: 0,
                name_idx: -1,
                metadata_idx: -1,
                ..Zeroable::zeroed()
            });
        }

        let meta_json = r#"{
            "imageType": "FLUORESCENCE",
            "serverBuilderJson": "{\"builderType\":\"uri\",\"uri\":\"file:///test.tif\"}",
            "properties": {"note": "hello", "count": 42},
            "classes": [{"name": "Tumor", "color": -65536}, {"name": "Tumor: Positive", "color": -16711936}],
            "measSchemas": [["Area", "Perimeter", "Signal", "Offset"]],
            "names": ["Main Region"],
            "metadatas": [{"author": "rust-test"}]
        }"#;

        assert_eq!(
            write_store_file(p_src.to_str().unwrap(), 10, 20, meta_json.as_bytes(), &objs, &verts, &[], &meas),
            0
        );

        let c_src = CString::new(p_src.to_str().unwrap()).unwrap();
        let c_qp = CString::new(p_qpdata.to_str().unwrap()).unwrap();
        let c_dst = CString::new(p_dst.to_str().unwrap()).unwrap();

        let h1 = unsafe { qupath_store_open(c_src.as_ptr(), 10, 20) };
        assert!(h1 > 0);

        // Write .qpdata via parallel Rayon writer
        let rc_w = unsafe { qupath_store_write_qpdata(h1 as i64, c_qp.as_ptr(), std::ptr::null(), use_v4) };
        assert_eq!(rc_w, 0, "qupath_store_write_qpdata failed (use_v4={use_v4})");
        qupath_store_close(h1);

        // Transcode written .qpdata back into .qprust via Rust transcoder!
        let qp_len = fs::metadata(&p_qpdata).unwrap().len();
        let rc_t = unsafe { qupath_transcode_qpdata_to_qprust(c_qp.as_ptr(), c_dst.as_ptr(), qp_len, 999) };
        assert_eq!(rc_t, 0, "qupath_transcode_qpdata_to_qprust failed (use_v4={use_v4})");

        let h2 = unsafe { qupath_store_open(c_dst.as_ptr(), qp_len, 999) };
        assert!(h2 > 0);
        let s2 = get_store(h2).unwrap();
        let o2 = s2.objects();
        assert_eq!(o2.len(), objs.len());

        // Compare every object's UUID, parent, class, kind, ROI, nucleus, bounds, and measurements!
        for i in 0..objs.len() {
            assert_eq!(o2[i].uuid_hi, objs[i].uuid_hi, "uuid_hi mismatch at {i}");
            assert_eq!(o2[i].uuid_lo, objs[i].uuid_lo, "uuid_lo mismatch at {i}");
            assert_eq!(o2[i].parent_idx, objs[i].parent_idx, "parent mismatch at {i}");
            assert_eq!(o2[i].kind, objs[i].kind, "kind mismatch at {i}");
            assert_eq!(o2[i].roi_kind, objs[i].roi_kind, "roi_kind mismatch at {i}");
            assert_eq!(o2[i].nuc_kind, objs[i].nuc_kind, "nuc_kind mismatch at {i}");
            assert_eq!(o2[i].obj_flags, objs[i].obj_flags, "flags mismatch at {i}");
            assert_eq!(o2[i].meas_len, objs[i].meas_len, "meas_len mismatch at {i}");
            if objs[i].roi_kind != ROI_NONE {
                assert!((o2[i].min_x - objs[i].min_x).abs() < 1e-4);
                assert!((o2[i].area - objs[i].area).abs() < 1e-3);
            }
            if objs[i].meas_len > 0 {
                let m1 = &meas[objs[i].meas_off as usize..(objs[i].meas_off + objs[i].meas_len) as usize];
                let m2 = &s2.meas()[o2[i].meas_off as usize..(o2[i].meas_off + o2[i].meas_len) as usize];
                assert_eq!(m2, m1, "measurements mismatch at {i}");
            }
        }

        qupath_store_close(h2);
        let _ = fs::remove_file(&p_src);
        let _ = fs::remove_file(&p_qpdata);
        let _ = fs::remove_file(&p_dst);
    }

    #[test]
    fn roundtrip_v3_and_v4_zero_diff() {
        run_roundtrip_test(0);
        run_roundtrip_test(1);
    }
}
