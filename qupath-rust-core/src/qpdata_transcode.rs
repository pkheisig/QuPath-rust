// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Parallel direct `.qpdata` -> `.qprust` binary transcoder.
//!
//! Reads stock QuPath Java Object Serialization `.qpdata` files directly in Rust via SMB-safe
//! sequential 4 MB buffered I/O (never mmap'd on network shares), parses the object stream with
//! zero reflection/boxing, and decodes all big-endian vertex/measurement arrays and missing polygon
//! shape statistics in parallel with Rayon before writing an atomic `.qprust` sidecar.
//!
//! STRICT FALLBACK SAFETY: Any unrecognized Java class, custom `Serializable` token, TMA grid,
//! channel-specific ROI (`c != -1`), or back-reference to a consumed object immediately aborts
//! with a non-zero return code (removing any temp file) so `PathIO` falls back 100% seamlessly
//! to standard Java `ObjectInputStream`.

use bytemuck::Zeroable;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::raw::c_char;
use std::path::Path;

use crate::cstr_to_str;
use crate::qpdata::{
    write_store_file, CompactObject, KIND_ANNOTATION, KIND_CELL, KIND_DETECTION, KIND_ROOT,
    KIND_TILE, ROI_ELLIPSE, ROI_LINE, ROI_NONE, ROI_POINTS, ROI_POLYGON, ROI_POLYLINE,
    ROI_RECTANGLE, ROI_WKB_GEOMETRY,
};

// Java Object Serialization stream constants
pub(crate) const STREAM_MAGIC: [u8; 4] = [0xAC, 0xED, 0x00, 0x05];
pub(crate) const BASE_HANDLE: u32 = 0x007E_0000;

pub(crate) const TC_NULL: u8 = 0x70;
pub(crate) const TC_REFERENCE: u8 = 0x71;
pub(crate) const TC_CLASSDESC: u8 = 0x72;
pub(crate) const TC_OBJECT: u8 = 0x73;
pub(crate) const TC_STRING: u8 = 0x74;
pub(crate) const TC_ARRAY: u8 = 0x75;
pub(crate) const TC_CLASS: u8 = 0x76;
pub(crate) const TC_BLOCKDATA: u8 = 0x77;
pub(crate) const TC_ENDBLOCKDATA: u8 = 0x78;
pub(crate) const TC_RESET: u8 = 0x79;
pub(crate) const TC_BLOCKDATALONG: u8 = 0x7A;
pub(crate) const TC_EXCEPTION: u8 = 0x7B;
pub(crate) const TC_LONGSTRING: u8 = 0x7C;
pub(crate) const TC_PROXYCLASSDESC: u8 = 0x7D;
pub(crate) const TC_ENUM: u8 = 0x7E;

pub(crate) const SC_WRITE_METHOD: u8 = 0x01;
pub(crate) const SC_SERIALIZABLE: u8 = 0x02;
pub(crate) const SC_EXTERNALIZABLE: u8 = 0x04;
pub(crate) const SC_BLOCK_DATA: u8 = 0x08;
pub(crate) const SC_ENUM: u8 = 0x10;

// ============================================================================
// Shared RFC 4648 Base64, Modified UTF-8, UUID, and geometry stats utilities
// ============================================================================

pub(crate) fn base64_encode(input: &[u8]) -> String {
    const TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    let mut i = 0;
    while i + 3 <= input.len() {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8) | (input[i + 2] as u32);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push(TABLE[(n & 63) as usize] as char);
        i += 3;
    }
    let rem = input.len() - i;
    if rem == 1 {
        let n = (input[i] as u32) << 16;
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push('=');
        out.push('=');
    } else if rem == 2 {
        let n = ((input[i] as u32) << 16) | ((input[i + 1] as u32) << 8);
        out.push(TABLE[((n >> 18) & 63) as usize] as char);
        out.push(TABLE[((n >> 12) & 63) as usize] as char);
        out.push(TABLE[((n >> 6) & 63) as usize] as char);
        out.push('=');
    }
    out
}

pub(crate) fn base64_decode(input: &str) -> Result<Vec<u8>, ()> {
    fn val(b: u8) -> Result<u8, ()> {
        match b {
            b'A'..=b'Z' => Ok(b - b'A'),
            b'a'..=b'z' => Ok(b - b'a' + 26),
            b'0'..=b'9' => Ok(b - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(()),
        }
    }
    let bytes: Vec<u8> = input
        .bytes()
        .filter(|b| !b.is_ascii_whitespace())
        .collect();
    if bytes.len() % 4 != 0 {
        return Err(());
    }
    let mut out = Vec::with_capacity((bytes.len() / 4) * 3);
    for chunk in bytes.chunks_exact(4) {
        let a = val(chunk[0])?;
        let b = val(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = val(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = val(chunk[3])?;
                out.push((c << 6) | d);
            }
        }
    }
    Ok(out)
}

/// Decode Java Modified UTF-8 bytes into a Rust `String` (with zero-overhead ASCII fast path).
pub(crate) fn decode_mutf8(bytes: &[u8]) -> Result<String, ()> {
    if bytes.iter().all(|&b| b > 0 && b < 0x80) {
        // SAFETY: All bytes are valid 7-bit ASCII
        return Ok(unsafe { String::from_utf8_unchecked(bytes.to_vec()) });
    }
    let mut utf16 = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let b0 = bytes[i];
        if b0 < 0x80 {
            utf16.push(b0 as u16);
            i += 1;
        } else if (b0 & 0xE0) == 0xC0 {
            if i + 1 >= bytes.len() {
                return Err(());
            }
            let b1 = bytes[i + 1];
            if (b1 & 0xC0) != 0x80 {
                return Err(());
            }
            let cu = (((b0 & 0x1F) as u16) << 6) | ((b1 & 0x3F) as u16);
            utf16.push(cu);
            i += 2;
        } else if (b0 & 0xF0) == 0xE0 {
            if i + 2 >= bytes.len() {
                return Err(());
            }
            let b1 = bytes[i + 1];
            let b2 = bytes[i + 2];
            if (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80 {
                return Err(());
            }
            let cu = (((b0 & 0x0F) as u16) << 12)
                | (((b1 & 0x3F) as u16) << 6)
                | ((b2 & 0x3F) as u16);
            utf16.push(cu);
            i += 3;
        } else {
            return Err(());
        }
    }
    String::from_utf16(&utf16).map_err(|_| ())
}

/// Encode a Rust `&str` into Java Modified UTF-8 bytes.
pub(crate) fn encode_mutf8(s: &str, out: &mut Vec<u8>) {
    if s.bytes().all(|b| b > 0 && b < 0x80) {
        out.extend_from_slice(s.as_bytes());
        return;
    }
    for cu in s.encode_utf16() {
        if cu >= 0x0001 && cu <= 0x007F {
            out.push(cu as u8);
        } else if cu <= 0x07FF {
            out.push(0xC0 | ((cu >> 6) as u8 & 0x1F));
            out.push(0x80 | (cu as u8 & 0x3F));
        } else {
            out.push(0xE0 | ((cu >> 12) as u8 & 0x0F));
            out.push(0x80 | ((cu >> 6) as u8 & 0x3F));
            out.push(0x80 | (cu as u8 & 0x3F));
        }
    }
}

/// Parse a canonical 36-char UUID string (`xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx`) into `(hi, lo)`.
pub(crate) fn parse_uuid_bytes(b: &[u8]) -> Option<(u64, u64)> {
    if b.len() != 36 || b[8] != b'-' || b[13] != b'-' || b[18] != b'-' || b[23] != b'-' {
        return None;
    }
    #[inline(always)]
    fn hex(c: u8) -> Option<u64> {
        match c {
            b'0'..=b'9' => Some((c - b'0') as u64),
            b'a'..=b'f' => Some((c - b'a' + 10) as u64),
            b'A'..=b'F' => Some((c - b'A' + 10) as u64),
            _ => None,
        }
    }
    let mut hi = 0u64;
    for &i in &[0, 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17] {
        hi = (hi << 4) | hex(b[i])?;
    }
    let mut lo = 0u64;
    for &i in &[19, 20, 21, 22, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35] {
        lo = (lo << 4) | hex(b[i])?;
    }
    Some((hi, lo))
}

/// Format `(uuid_hi, uuid_lo)` into a lowercase canonical 36-byte ASCII UUID string.
pub(crate) fn format_uuid_into(hi: u64, lo: u64, out: &mut [u8; 36]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    fn write_hex(out: &mut [u8; 36], pos: usize, val: u64, digits: usize) {
        for k in 0..digits {
            let shift = (digits - 1 - k) * 4;
            out[pos + k] = HEX[((val >> shift) & 0xF) as usize];
        }
    }
    write_hex(out, 0, hi >> 32, 8);
    out[8] = b'-';
    write_hex(out, 9, (hi >> 16) & 0xFFFF, 4);
    out[13] = b'-';
    write_hex(out, 14, hi & 0xFFFF, 4);
    out[18] = b'-';
    write_hex(out, 19, lo >> 48, 4);
    out[23] = b'-';
    write_hex(out, 24, lo & 0xFFFF_FFFF_FFFF, 12);
}

/// Compute `(min_x, min_y, max_x, max_y, cx, cy, area, perimeter)` for a simple closed polygon `[x0, y0, ...]`.
pub(crate) fn compute_polygon_stats(verts: &[f32]) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let n = verts.len() / 2;
    if n == 0 {
        return (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut perimeter = 0.0f64;
    let mut signed_area2 = 0.0f64;
    let mut cx_acc = 0.0f64;
    let mut cy_acc = 0.0f64;
    let mut sum_cx = 0.0f64;
    let mut sum_cy = 0.0f64;

    for i in 0..n {
        let x0 = verts[i * 2] as f64;
        let y0 = verts[i * 2 + 1] as f64;
        if x0 < min_x { min_x = x0; }
        if x0 > max_x { max_x = x0; }
        if y0 < min_y { min_y = y0; }
        if y0 > max_y { max_y = y0; }
        let j = if i + 1 < n { i + 1 } else { 0 };
        let x1 = verts[j * 2] as f64;
        let y1 = verts[j * 2 + 1] as f64;
        let dx = x1 - x0;
        let dy = y1 - y0;
        let seg_len = (dx * dx + dy * dy).sqrt();
        perimeter += seg_len;
        let cross = x0 * y1 - x1 * y0;
        signed_area2 += cross;
        cx_acc += (x0 + x1) * cross;
        cy_acc += (y0 + y1) * cross;
        sum_cx += 0.5 * (x0 + x1) * seg_len;
        sum_cy += 0.5 * (y0 + y1) * seg_len;
    }
    let area = 0.5 * signed_area2.abs();
    let (cx, cy) = if n == 1 {
        (verts[0], verts[1])
    } else if area > 0.0 {
        ((cx_acc / (3.0 * signed_area2)) as f32, (cy_acc / (3.0 * signed_area2)) as f32)
    } else if perimeter > 0.0 {
        ((sum_cx / perimeter) as f32, (sum_cy / perimeter) as f32)
    } else {
        ((0.5 * (min_x + max_x)) as f32, (0.5 * (min_y + max_y)) as f32)
    };
    (min_x as f32, min_y as f32, max_x as f32, max_y as f32, cx, cy, area as f32, perimeter as f32)
}

fn compute_points_stats(verts: &[f32]) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let n = verts.len() / 2;
    if n == 0 {
        return (f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.0, 0.0);
    }
    let mut min_x = f64::INFINITY;
    let mut max_x = f64::NEG_INFINITY;
    let mut min_y = f64::INFINITY;
    let mut max_y = f64::NEG_INFINITY;
    let mut sum_x = 0.0f64;
    let mut sum_y = 0.0f64;
    for i in 0..n {
        let x = verts[i * 2] as f64;
        let y = verts[i * 2 + 1] as f64;
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
        sum_x += x / (n as f64);
        sum_y += y / (n as f64);
    }
    (min_x as f32, min_y as f32, max_x as f32, max_y as f32, sum_x as f32, sum_y as f32, 0.0, 0.0)
}

fn compute_polyline_stats(verts: &[f32]) -> (f32, f32, f32, f32, f32, f32, f32, f32) {
    let n = verts.len() / 2;
    if n == 0 {
        return (f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, f32::NAN, 0.0, 0.0);
    }
    let mut x = verts[0] as f64;
    let mut y = verts[1] as f64;
    let mut min_x = x;
    let mut max_x = x;
    let mut min_y = y;
    let mut max_y = y;
    let mut length = 0.0f64;
    let mut sum_cx = 0.0f64;
    let mut sum_cy = 0.0f64;
    for i in 1..n {
        let x2 = verts[i * 2] as f64;
        let y2 = verts[i * 2 + 1] as f64;
        let seg = ((x2 - x).powi(2) + (y2 - y).powi(2)).sqrt();
        length += seg;
        sum_cx += 0.5 * (x + x2) * seg;
        sum_cy += 0.5 * (y + y2) * seg;
        x = x2;
        y = y2;
        if x < min_x { min_x = x; }
        if x > max_x { max_x = x; }
        if y < min_y { min_y = y; }
        if y > max_y { max_y = y; }
    }
    let (cx, cy) = if length > 0.0 {
        ((sum_cx / length) as f32, (sum_cy / length) as f32)
    } else {
        (verts[0], verts[1])
    };
    (min_x as f32, min_y as f32, max_x as f32, max_y as f32, cx, cy, 0.0, length as f32)
}

fn compute_wkb_stats(wkb: &[u8]) -> Option<(f32, f32, f32, f32, f32, f32, f32, f32)> {
    fn r_u32(b: &[u8], pos: &mut usize, le: bool) -> Option<u32> {
        if *pos + 4 > b.len() { return None; }
        let s = [b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3]];
        *pos += 4;
        Some(if le { u32::from_le_bytes(s) } else { u32::from_be_bytes(s) })
    }
    fn r_f64(b: &[u8], pos: &mut usize, le: bool) -> Option<f64> {
        if *pos + 8 > b.len() { return None; }
        let s = [
            b[*pos], b[*pos + 1], b[*pos + 2], b[*pos + 3],
            b[*pos + 4], b[*pos + 5], b[*pos + 6], b[*pos + 7],
        ];
        *pos += 8;
        Some(if le { f64::from_le_bytes(s) } else { f64::from_be_bytes(s) })
    }
    struct Acc {
        min_x: f64, min_y: f64, max_x: f64, max_y: f64,
        area: f64, perim: f64, cx_w: f64, cy_w: f64,
    }
    fn visit(b: &[u8], pos: &mut usize, acc: &mut Acc) -> Option<()> {
        if *pos >= b.len() { return None; }
        let le = b[*pos] == 1;
        *pos += 1;
        let gtype_raw = r_u32(b, pos, le)?;
        let has_srid = (gtype_raw & 0x2000_0000) != 0;
        let iso = gtype_raw & 0xFFFF;
        let has_z = (gtype_raw & 0x8000_0000) != 0 || (iso >= 1000 && iso < 2000) || iso >= 3000;
        let has_m = (gtype_raw & 0x4000_0000) != 0 || (iso >= 2000 && iso < 4000);
        if has_srid { let _ = r_u32(b, pos, le)?; }
        let extra = (if has_z { 1 } else { 0 }) + (if has_m { 1 } else { 0 });
        let gtype = iso % 1000;
        let read_pt = |b: &[u8], pos: &mut usize, le: bool, acc: &mut Acc| -> Option<(f64, f64)> {
            let x = r_f64(b, pos, le)?;
            let y = r_f64(b, pos, le)?;
            for _ in 0..extra { let _ = r_f64(b, pos, le)?; }
            if x < acc.min_x { acc.min_x = x; }
            if x > acc.max_x { acc.max_x = x; }
            if y < acc.min_y { acc.min_y = y; }
            if y > acc.max_y { acc.max_y = y; }
            Some((x, y))
        };
        match gtype {
            1 => { let _ = read_pt(b, pos, le, acc)?; }
            2 => {
                let n = r_u32(b, pos, le)? as usize;
                let mut prev: Option<(f64, f64)> = None;
                for _ in 0..n {
                    let pt = read_pt(b, pos, le, acc)?;
                    if let Some((px, py)) = prev {
                        acc.perim += ((pt.0 - px).powi(2) + (pt.1 - py).powi(2)).sqrt();
                    }
                    prev = Some(pt);
                }
            }
            3 => {
                let n_rings = r_u32(b, pos, le)? as usize;
                for r in 0..n_rings {
                    let n_pts = r_u32(b, pos, le)? as usize;
                    let mut ring = Vec::with_capacity(n_pts);
                    for _ in 0..n_pts {
                        ring.push(read_pt(b, pos, le, acc)?);
                    }
                    if ring.len() >= 3 {
                        let mut sa2 = 0.0f64;
                        let mut cxa = 0.0f64;
                        let mut cya = 0.0f64;
                        let mut rp = 0.0f64;
                        for i in 0..ring.len() {
                            let (x0, y0) = ring[i];
                            let (x1, y1) = ring[(i + 1) % ring.len()];
                            rp += ((x1 - x0).powi(2) + (y1 - y0).powi(2)).sqrt();
                            let cr = x0 * y1 - x1 * y0;
                            sa2 += cr;
                            cxa += (x0 + x1) * cr;
                            cya += (y0 + y1) * cr;
                        }
                        let ra = 0.5 * sa2.abs();
                        acc.perim += rp;
                        let sign = if r == 0 { 1.0 } else { -1.0 };
                        acc.area += sign * ra;
                        if sa2.abs() > 0.0 {
                            let rcx = cxa / (3.0 * sa2);
                            let rcy = cya / (3.0 * sa2);
                            acc.cx_w += sign * ra * rcx;
                            acc.cy_w += sign * ra * rcy;
                        }
                    }
                }
            }
            4 | 5 | 6 | 7 => {
                let n = r_u32(b, pos, le)? as usize;
                for _ in 0..n {
                    visit(b, pos, acc)?;
                }
            }
            _ => return None,
        }
        Some(())
    }
    let mut pos = 0usize;
    let mut acc = Acc {
        min_x: f64::INFINITY, min_y: f64::INFINITY,
        max_x: f64::NEG_INFINITY, max_y: f64::NEG_INFINITY,
        area: 0.0, perim: 0.0, cx_w: 0.0, cy_w: 0.0,
    };
    visit(wkb, &mut pos, &mut acc)?;
    if !acc.min_x.is_finite() {
        return None;
    }
    let (cx, cy) = if acc.area.abs() > 0.0 {
        ((acc.cx_w / acc.area) as f32, (acc.cy_w / acc.area) as f32)
    } else {
        ((0.5 * (acc.min_x + acc.max_x)) as f32, (0.5 * (acc.min_y + acc.max_y)) as f32)
    };
    Some((
        acc.min_x as f32, acc.min_y as f32, acc.max_x as f32, acc.max_y as f32,
        cx, cy, acc.area.abs() as f32, acc.perim as f32,
    ))
}

// ============================================================================
// Generic Java Value AST (used for lossless Workflow & Properties round-trip)
// ============================================================================

#[derive(Clone, Debug)]
pub(crate) struct JFieldDesc {
    pub type_code: u8,
    pub name: String,
    pub class_name: Option<String>,
}

#[derive(Clone, Debug)]
pub(crate) struct JClassDesc {
    pub name: String,
    pub serial_uid: i64,
    pub flags: u8,
    pub fields: Vec<JFieldDesc>,
    pub super_desc: Option<Box<JClassDesc>>,
}

#[derive(Clone, Debug)]
pub(crate) enum JFieldVal {
    Byte(i8),
    Char(u16),
    Double(f64),
    Float(f32),
    Int(i32),
    Long(i64),
    Short(i16),
    Bool(bool),
    Obj(JVal),
}

#[derive(Clone, Debug)]
pub(crate) enum JAnnotation {
    BlockData(Vec<u8>),
    Object(JVal),
}

#[derive(Clone, Debug)]
pub(crate) struct JSlotData {
    pub fields: Vec<JFieldVal>,
    pub annotations: Option<Vec<JAnnotation>>,
}

#[derive(Clone, Debug)]
pub(crate) enum JArrayElems {
    Bytes(Vec<u8>),
    Chars(Vec<u16>),
    Doubles(Vec<f64>),
    Floats(Vec<f32>),
    Ints(Vec<i32>),
    Longs(Vec<i64>),
    Shorts(Vec<i16>),
    Bools(Vec<bool>),
    Objects(Vec<JVal>),
}

#[derive(Clone, Debug)]
pub(crate) enum JVal {
    Null,
    String { orig_handle: u32, val: String },
    Enum { orig_handle: u32, desc: JClassDesc, constant: String },
    Array { orig_handle: u32, desc: JClassDesc, elems: JArrayElems },
    Class { orig_handle: u32, desc: JClassDesc },
    Object { orig_handle: u32, is_externalizable: bool, chain: Vec<(JClassDesc, JSlotData)> },
}

/// Emit a `JVal` into a Java Object Serialization buffer, maintaining handle deduplication
/// against `emitted_orig` (maps original handle -> new handle) and `cd_handles` (maps class name -> handle).
pub(crate) struct JValEmitter<'a> {
    pub buf: &'a mut Vec<u8>,
    pub next_handle: &'a mut u32,
    pub cd_handles: &'a mut HashMap<String, u32>,
    pub str_handles: &'a mut HashMap<String, u32>,
    pub orig_to_new: HashMap<u32, u32>,
}

impl<'a> JValEmitter<'a> {
    fn alloc_handle(&mut self) -> u32 {
        let h = *self.next_handle;
        *self.next_handle += 1;
        h
    }

    pub fn write_string_interned(&mut self, s: &str) -> u32 {
        if let Some(&h) = self.str_handles.get(s) {
            self.buf.push(TC_REFERENCE);
            self.buf.extend_from_slice(&h.to_be_bytes());
            return h;
        }
        let h = self.write_string_raw(s);
        self.str_handles.insert(s.to_string(), h);
        h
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

    fn write_class_desc(&mut self, cd: &JClassDesc) -> u32 {
        if let Some(&h) = self.cd_handles.get(&cd.name) {
            self.buf.push(TC_REFERENCE);
            self.buf.extend_from_slice(&h.to_be_bytes());
            return h;
        }
        self.buf.push(TC_CLASSDESC);
        let mut name_enc = Vec::with_capacity(cd.name.len());
        encode_mutf8(&cd.name, &mut name_enc);
        self.buf.extend_from_slice(&(name_enc.len() as u16).to_be_bytes());
        self.buf.extend_from_slice(&name_enc);
        self.buf.extend_from_slice(&cd.serial_uid.to_be_bytes());
        let h = self.alloc_handle();
        self.cd_handles.insert(cd.name.clone(), h);
        self.buf.push(cd.flags);
        self.buf.extend_from_slice(&(cd.fields.len() as u16).to_be_bytes());
        for f in &cd.fields {
            self.buf.push(f.type_code);
            let mut fn_enc = Vec::with_capacity(f.name.len());
            encode_mutf8(&f.name, &mut fn_enc);
            self.buf.extend_from_slice(&(fn_enc.len() as u16).to_be_bytes());
            self.buf.extend_from_slice(&fn_enc);
            if matches!(f.type_code, b'L' | b'[') {
                if let Some(ref cn) = f.class_name {
                    self.write_string_interned(cn);
                }
            }
        }
        self.buf.push(TC_ENDBLOCKDATA);
        if let Some(ref sup) = cd.super_desc {
            self.write_class_desc(sup);
        } else {
            self.buf.push(TC_NULL);
        }
        h
    }

    fn write_block_bytes(&mut self, data: &[u8]) {
        if data.is_empty() {
            return;
        }
        let mut off = 0;
        while off < data.len() {
            let rem = data.len() - off;
            if rem <= 255 {
                self.buf.push(TC_BLOCKDATA);
                self.buf.push(rem as u8);
                self.buf.extend_from_slice(&data[off..off + rem]);
                off += rem;
            } else {
                let take = rem.min(65536);
                self.buf.push(TC_BLOCKDATALONG);
                self.buf.extend_from_slice(&(take as u32).to_be_bytes());
                self.buf.extend_from_slice(&data[off..off + take]);
                off += take;
            }
        }
    }

    pub fn write_jval(&mut self, v: &JVal) {
        match v {
            JVal::Null => self.buf.push(TC_NULL),
            JVal::String { orig_handle, val } => {
                if *orig_handle != 0 {
                    if let Some(&nh) = self.orig_to_new.get(orig_handle) {
                        self.buf.push(TC_REFERENCE);
                        self.buf.extend_from_slice(&nh.to_be_bytes());
                        return;
                    }
                }
                let nh = self.write_string_interned(val);
                if *orig_handle != 0 {
                    self.orig_to_new.insert(*orig_handle, nh);
                }
            }
            JVal::Enum { orig_handle, desc, constant } => {
                if *orig_handle != 0 {
                    if let Some(&nh) = self.orig_to_new.get(orig_handle) {
                        self.buf.push(TC_REFERENCE);
                        self.buf.extend_from_slice(&nh.to_be_bytes());
                        return;
                    }
                }
                self.buf.push(TC_ENUM);
                self.write_class_desc(desc);
                let nh = self.alloc_handle();
                if *orig_handle != 0 {
                    self.orig_to_new.insert(*orig_handle, nh);
                }
                self.write_string_raw(constant);
            }
            JVal::Class { orig_handle, desc } => {
                if *orig_handle != 0 {
                    if let Some(&nh) = self.orig_to_new.get(orig_handle) {
                        self.buf.push(TC_REFERENCE);
                        self.buf.extend_from_slice(&nh.to_be_bytes());
                        return;
                    }
                }
                self.buf.push(TC_CLASS);
                self.write_class_desc(desc);
                let nh = self.alloc_handle();
                if *orig_handle != 0 {
                    self.orig_to_new.insert(*orig_handle, nh);
                }
            }
            JVal::Array { orig_handle, desc, elems } => {
                if *orig_handle != 0 {
                    if let Some(&nh) = self.orig_to_new.get(orig_handle) {
                        self.buf.push(TC_REFERENCE);
                        self.buf.extend_from_slice(&nh.to_be_bytes());
                        return;
                    }
                }
                self.buf.push(TC_ARRAY);
                self.write_class_desc(desc);
                let nh = self.alloc_handle();
                if *orig_handle != 0 {
                    self.orig_to_new.insert(*orig_handle, nh);
                }
                match elems {
                    JArrayElems::Bytes(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        self.buf.extend_from_slice(xs);
                    }
                    JArrayElems::Chars(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.extend_from_slice(&x.to_be_bytes()); }
                    }
                    JArrayElems::Doubles(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.extend_from_slice(&x.to_bits().to_be_bytes()); }
                    }
                    JArrayElems::Floats(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.extend_from_slice(&x.to_bits().to_be_bytes()); }
                    }
                    JArrayElems::Ints(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.extend_from_slice(&x.to_be_bytes()); }
                    }
                    JArrayElems::Longs(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.extend_from_slice(&x.to_be_bytes()); }
                    }
                    JArrayElems::Shorts(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.extend_from_slice(&x.to_be_bytes()); }
                    }
                    JArrayElems::Bools(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for &x in xs { self.buf.push(u8::from(x)); }
                    }
                    JArrayElems::Objects(xs) => {
                        self.buf.extend_from_slice(&(xs.len() as i32).to_be_bytes());
                        for x in xs { self.write_jval(x); }
                    }
                }
            }
            JVal::Object { orig_handle, is_externalizable, chain } => {
                if *orig_handle != 0 {
                    if let Some(&nh) = self.orig_to_new.get(orig_handle) {
                        self.buf.push(TC_REFERENCE);
                        self.buf.extend_from_slice(&nh.to_be_bytes());
                        return;
                    }
                }
                let Some((leaf_desc, _)) = chain.last() else {
                    self.buf.push(TC_NULL);
                    return;
                };
                self.buf.push(TC_OBJECT);
                self.write_class_desc(leaf_desc);
                let nh = self.alloc_handle();
                if *orig_handle != 0 {
                    self.orig_to_new.insert(*orig_handle, nh);
                }
                if *is_externalizable {
                    if let Some((_, slot)) = chain.last() {
                        if let Some(ref anns) = slot.annotations {
                            for ann in anns {
                                match ann {
                                    JAnnotation::BlockData(bytes) => self.write_block_bytes(bytes),
                                    JAnnotation::Object(obj) => self.write_jval(obj),
                                }
                            }
                        }
                    }
                    self.buf.push(TC_ENDBLOCKDATA);
                } else {
                    for (_, slot) in chain {
                        for fv in &slot.fields {
                            match fv {
                                JFieldVal::Byte(x) => self.buf.push(*x as u8),
                                JFieldVal::Char(x) => self.buf.extend_from_slice(&x.to_be_bytes()),
                                JFieldVal::Double(x) => self.buf.extend_from_slice(&x.to_bits().to_be_bytes()),
                                JFieldVal::Float(x) => self.buf.extend_from_slice(&x.to_bits().to_be_bytes()),
                                JFieldVal::Int(x) => self.buf.extend_from_slice(&x.to_be_bytes()),
                                JFieldVal::Long(x) => self.buf.extend_from_slice(&x.to_be_bytes()),
                                JFieldVal::Short(x) => self.buf.extend_from_slice(&x.to_be_bytes()),
                                JFieldVal::Bool(x) => self.buf.push(u8::from(*x)),
                                JFieldVal::Obj(o) => self.write_jval(o),
                            }
                        }
                        if let Some(ref anns) = slot.annotations {
                            for ann in anns {
                                match ann {
                                    JAnnotation::BlockData(bytes) => self.write_block_bytes(bytes),
                                    JAnnotation::Object(obj) => self.write_jval(obj),
                                }
                            }
                            self.buf.push(TC_ENDBLOCKDATA);
                        }
                    }
                }
            }
        }
    }
}

pub(crate) fn serialize_jval_standalone(val: &JVal) -> Vec<u8> {
    let mut buf = Vec::with_capacity(512);
    buf.extend_from_slice(&STREAM_MAGIC);
    let mut next_handle = BASE_HANDLE;
    let mut cd_handles = HashMap::new();
    let mut str_handles = HashMap::new();
    let mut emitter = JValEmitter {
        buf: &mut buf,
        next_handle: &mut next_handle,
        cd_handles: &mut cd_handles,
        str_handles: &mut str_handles,
        orig_to_new: HashMap::new(),
    };
    emitter.write_jval(val);
    buf
}

/// Parse a standalone Java serialization stream (`0xAC 0xED 0x00 0x05 <object>`) into a `JVal`.
pub(crate) fn parse_standalone_jval(bytes: &[u8]) -> Result<JVal, ()> {
    if bytes.len() < 4 || bytes[0..4] != STREAM_MAGIC {
        return Err(());
    }
    let mut reader = QpDataReader::new(bytes);
    reader.pos = 4;
    reader.read_jval(0)
}

// ============================================================================
// Metadata JSON structures matching RustQpDataCodec.MetaJson
// ============================================================================

#[derive(Serialize)]
struct ClassEntryJson {
    name: String,
    color: Option<i32>,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct StainVectorJson {
    r: f64,
    g: f64,
    b: f64,
    name: String,
    isResidual: bool,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct ColorDeconvolutionStainsJson {
    name: String,
    stain1: StainVectorJson,
    stain2: StainVectorJson,
    stain3: StainVectorJson,
    maxRed: f64,
    maxGreen: f64,
    maxBlue: f64,
}

#[derive(Serialize)]
#[allow(non_snake_case)]
struct MetaJsonOut {
    imageType: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    serverBuilderJson: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stainsJson: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    workflowJson: Option<String>,
    properties: serde_json::Map<String, serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    serializedPropertiesBase64: Option<String>,
    classes: Vec<ClassEntryJson>,
    measSchemas: Vec<Vec<String>>,
    names: Vec<String>,
    metadatas: Vec<HashMap<String, String>>,
}

// ============================================================================
// Deferred parallel decode jobs (85%+ of file bytes processed in parallel!)
// ============================================================================

#[derive(Clone, Copy)]
enum VertJobKind {
    /// Two big-endian `float[]` arrays (`x` and `y`) of length `n_pts` -> interleaved `[x0, y0, ...]`
    InterleavedXY { x_off: usize, y_off: usize, n_pts: usize },
    /// Pre-decoded 4 floats (Rectangle / Ellipse / Line)
    Inline4([f32; 4]),
}

#[derive(Clone, Copy)]
struct VertJob {
    dst_off: usize,
    dst_len: usize,
    kind: VertJobKind,
    /// Object index needing stats computation after vertices are decoded (`u32::MAX` if not needed)
    stats_obj_idx: u32,
    /// ROI kind for stats computation (ROI_POLYGON, ROI_POINTS, ROI_POLYLINE)
    stats_roi_kind: u8,
}

#[derive(Clone, Copy)]
struct MeasJob {
    dst_off: usize,
    count: usize,
    src_off: usize,
    is_f64: bool,
}

// ============================================================================
// Compact 12-byte handle table for 20M+ handles in large .qpdata files
// ============================================================================

#[derive(Clone, Copy, Debug)]
enum HandleEntry {
    Consumed,
    InProgress,
    ClassDesc(u32),
    String(u32),
    Bool(bool),
    Int(i32),
    PathClass(i32),    // index into classes (-1 = NULL_CLASS)
    StringList(u32),   // index into meas_schemas
    IgnoredMap,        // NumericMeasurementList.map
    Enum(u32, u32),    // (class_name_str_idx, constant_str_idx)
    Generic(u32),      // index into generics Vec<JVal>
}

struct ParsedClassDesc {
    name: String,
    serial_uid: i64,
    flags: u8,
    fields: Vec<JFieldDesc>,
    super_idx: Option<u32>,
}

struct ParsedRoi {
    kind: u8,
    off: u32,
    len: u32,
    z: i32,
    t: i32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    cx: f32,
    cy: f32,
    area: f32,
    perim: f32,
    needs_stats: bool,
    vert_job_idx: Option<usize>,
}

// ============================================================================
// Core Java Object Serialization stream parser for QuPath .qpdata
// ============================================================================

struct QpDataReader<'a> {
    data: &'a [u8],
    pos: usize,
    block_rem: usize,

    handles: Vec<HandleEntry>,
    class_descs: Vec<ParsedClassDesc>,
    strings: Vec<String>,
    generics: Vec<JVal>,

    // Output tables for .qprust
    objects: Vec<CompactObject>,
    vert_jobs: Vec<VertJob>,
    total_verts_f32: usize,
    wkb_blobs: Vec<u8>,
    meas_jobs: Vec<MeasJob>,
    meas_inline_patches: Vec<(usize, Vec<f32>)>,
    total_meas_f32: usize,

    classes: Vec<ClassEntryJson>,
    class_dedup: HashMap<String, i32>,
    meas_schemas: Vec<Vec<String>>,
    schema_dedup: HashMap<Vec<String>, u32>,
    names: Vec<String>,
    metadatas: Vec<HashMap<String, String>>,
}

impl<'a> QpDataReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            block_rem: 0,
            handles: Vec::with_capacity(65536),
            class_descs: Vec::with_capacity(64),
            strings: Vec::with_capacity(4096),
            generics: Vec::with_capacity(128),
            objects: Vec::with_capacity(4096),
            vert_jobs: Vec::with_capacity(4096),
            total_verts_f32: 0,
            wkb_blobs: Vec::new(),
            meas_jobs: Vec::with_capacity(4096),
            meas_inline_patches: Vec::new(),
            total_meas_f32: 0,
            classes: Vec::new(),
            class_dedup: HashMap::new(),
            meas_schemas: Vec::new(),
            schema_dedup: HashMap::new(),
            names: Vec::new(),
            metadatas: Vec::new(),
        }
    }

    #[inline(always)]
    fn read_u8(&mut self) -> Result<u8, ()> {
        if self.pos >= self.data.len() {
            return Err(());
        }
        let b = self.data[self.pos];
        self.pos += 1;
        Ok(b)
    }

    #[inline(always)]
    fn read_exact_raw(&mut self, n: usize) -> Result<&'a [u8], ()> {
        let end = self.pos.checked_add(n).ok_or(())?;
        if end > self.data.len() {
            return Err(());
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline(always)]
    fn read_u16_raw(&mut self) -> Result<u16, ()> {
        let s = self.read_exact_raw(2)?;
        Ok(u16::from_be_bytes([s[0], s[1]]))
    }

    #[inline(always)]
    fn read_i32_raw(&mut self) -> Result<i32, ()> {
        let s = self.read_exact_raw(4)?;
        Ok(i32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline(always)]
    fn read_u32_raw(&mut self) -> Result<u32, ()> {
        let s = self.read_exact_raw(4)?;
        Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
    }

    #[inline(always)]
    fn read_i64_raw(&mut self) -> Result<i64, ()> {
        let s = self.read_exact_raw(8)?;
        Ok(i64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }

    #[inline(always)]
    fn read_u64_raw(&mut self) -> Result<u64, ()> {
        let s = self.read_exact_raw(8)?;
        Ok(u64::from_be_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }

    #[inline(always)]
    fn read_f32_raw(&mut self) -> Result<f32, ()> {
        Ok(f32::from_bits(self.read_u32_raw()?))
    }

    #[inline(always)]
    fn read_f64_raw(&mut self) -> Result<f64, ()> {
        Ok(f64::from_bits(self.read_u64_raw()?))
    }

    #[inline(always)]
    fn assign_handle(&mut self, entry: HandleEntry) -> u32 {
        let h = BASE_HANDLE + (self.handles.len() as u32);
        self.handles.push(entry);
        h
    }

    #[inline(always)]
    fn set_handle(&mut self, h: u32, entry: HandleEntry) -> Result<(), ()> {
        let idx = h.checked_sub(BASE_HANDLE).ok_or(())? as usize;
        if idx >= self.handles.len() {
            return Err(());
        }
        self.handles[idx] = entry;
        Ok(())
    }

    #[inline(always)]
    fn get_handle(&self, h: u32) -> Result<HandleEntry, ()> {
        let idx = h.checked_sub(BASE_HANDLE).ok_or(())? as usize;
        self.handles.get(idx).copied().ok_or(())
    }

    fn intern_string_slot(&mut self, s: String) -> u32 {
        let idx = self.strings.len() as u32;
        self.strings.push(s);
        idx
    }

    // ---- Block data reading (for Externalizable / writeObject primitives) ----

    fn ensure_block_data(&mut self) -> Result<(), ()> {
        while self.block_rem == 0 {
            let tag = self.read_u8()?;
            match tag {
                TC_BLOCKDATA => {
                    self.block_rem = self.read_u8()? as usize;
                }
                TC_BLOCKDATALONG => {
                    let len = self.read_i32_raw()?;
                    if len < 0 {
                        return Err(());
                    }
                    self.block_rem = len as usize;
                }
                _ => return Err(()),
            }
        }
        Ok(())
    }

    fn read_block_bytes(&mut self, dst: &mut [u8]) -> Result<(), ()> {
        let mut off = 0;
        while off < dst.len() {
            self.ensure_block_data()?;
            let take = (dst.len() - off).min(self.block_rem);
            let src = self.read_exact_raw(take)?;
            dst[off..off + take].copy_from_slice(src);
            self.block_rem -= take;
            off += take;
        }
        Ok(())
    }

    #[inline]
    fn read_block_i32(&mut self) -> Result<i32, ()> {
        let mut b = [0u8; 4];
        self.read_block_bytes(&mut b)?;
        Ok(i32::from_be_bytes(b))
    }

    #[inline]
    fn read_block_f64(&mut self) -> Result<f64, ()> {
        let mut b = [0u8; 8];
        self.read_block_bytes(&mut b)?;
        Ok(f64::from_bits(u64::from_be_bytes(b)))
    }

    fn read_block_utf(&mut self) -> Result<String, ()> {
        let mut lb = [0u8; 2];
        self.read_block_bytes(&mut lb)?;
        let len = u16::from_be_bytes(lb) as usize;
        let mut buf = vec![0u8; len];
        self.read_block_bytes(&mut buf)?;
        decode_mutf8(&buf)
    }

    #[inline]
    fn expect_end_block_data(&mut self) -> Result<(), ()> {
        if self.block_rem != 0 {
            return Err(());
        }
        let tag = self.read_u8()?;
        if tag != TC_ENDBLOCKDATA {
            return Err(());
        }
        Ok(())
    }

    /// Read next object tag, handling `TC_RESET` transparently.
    #[inline]
    fn next_object_tag(&mut self) -> Result<u8, ()> {
        if self.block_rem != 0 {
            return Err(());
        }
        loop {
            let tag = self.read_u8()?;
            if tag == TC_RESET {
                self.handles.clear();
                continue;
            }
            return Ok(tag);
        }
    }

    // ---- ClassDesc & String primitives ----

    fn read_utf_raw(&mut self) -> Result<String, ()> {
        let len = self.read_u16_raw()? as usize;
        let bytes = self.read_exact_raw(len)?;
        decode_mutf8(bytes)
    }

    fn read_string_field_type(&mut self) -> Result<String, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_STRING => {
                let s = self.read_utf_raw()?;
                let si = self.intern_string_slot(s.clone());
                self.assign_handle(HandleEntry::String(si));
                Ok(s)
            }
            TC_LONGSTRING => {
                let len = self.read_u64_raw()? as usize;
                let bytes = self.read_exact_raw(len)?;
                let s = decode_mutf8(bytes)?;
                let si = self.intern_string_slot(s.clone());
                self.assign_handle(HandleEntry::String(si));
                Ok(s)
            }
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::String(si) => Ok(self.strings[si as usize].clone()),
                    _ => Err(()),
                }
            }
            _ => Err(()),
        }
    }

    fn read_class_desc(&mut self) -> Result<Option<u32>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::ClassDesc(cd_idx) => Ok(Some(cd_idx)),
                    _ => Err(()),
                }
            }
            TC_CLASSDESC => {
                let name = self.read_utf_raw()?;
                let serial_uid = self.read_i64_raw()?;
                let cd_idx = self.class_descs.len() as u32;
                self.assign_handle(HandleEntry::ClassDesc(cd_idx));
                let flags = self.read_u8()?;
                let n_fields = self.read_u16_raw()? as usize;
                // Push placeholder before reading field type strings & superClassDesc
                self.class_descs.push(ParsedClassDesc {
                    name,
                    serial_uid,
                    flags,
                    fields: Vec::with_capacity(n_fields),
                    super_idx: None,
                });
                let mut fields = Vec::with_capacity(n_fields);
                for _ in 0..n_fields {
                    let type_code = self.read_u8()?;
                    let fname = self.read_utf_raw()?;
                    let class_name = if matches!(type_code, b'L' | b'[') {
                        Some(self.read_string_field_type()?)
                    } else {
                        None
                    };
                    fields.push(JFieldDesc {
                        type_code,
                        name: fname,
                        class_name,
                    });
                }
                // Class annotation: normally empty (immediate TC_ENDBLOCKDATA)
                self.expect_end_block_data()?;
                let super_idx = self.read_class_desc()?;
                self.class_descs[cd_idx as usize].fields = fields;
                self.class_descs[cd_idx as usize].super_idx = super_idx;
                Ok(Some(cd_idx))
            }
            TC_PROXYCLASSDESC | TC_EXCEPTION => Err(()),
            _ => Err(()),
        }
    }

    fn to_jclass_desc_guarded(
        &self,
        cd_idx: u32,
        depth: usize,
        visited: &mut Vec<u32>,
    ) -> JClassDesc {
        let Some(cd) = self.class_descs.get(cd_idx as usize) else {
            return JClassDesc {
                name: String::new(),
                serial_uid: 0,
                flags: 0,
                fields: Vec::new(),
                super_desc: None,
            };
        };
        let super_desc = if depth < 64 {
            if let Some(s) = cd.super_idx {
                if !visited.contains(&s) {
                    visited.push(s);
                    let d = Some(Box::new(self.to_jclass_desc_guarded(s, depth + 1, visited)));
                    visited.pop();
                    d
                } else {
                    None
                }
            } else {
                None
            }
        } else {
            None
        };
        JClassDesc {
            name: cd.name.clone(),
            serial_uid: cd.serial_uid,
            flags: cd.flags,
            fields: cd.fields.clone(),
            super_desc,
        }
    }

    fn to_jclass_desc(&self, cd_idx: u32) -> JClassDesc {
        let mut visited = Vec::with_capacity(8);
        visited.push(cd_idx);
        self.to_jclass_desc_guarded(cd_idx, 0, &mut visited)
    }

    /// Return superclass-first chain of class_desc indices for `leaf_cd_idx` (cycle-safe).
    fn class_chain(&self, leaf_cd_idx: u32) -> Vec<u32> {
        let mut chain = Vec::with_capacity(4);
        let mut cur = Some(leaf_cd_idx);
        while let Some(ci) = cur {
            if chain.len() >= 64 || chain.contains(&ci) {
                break;
            }
            let Some(cd) = self.class_descs.get(ci as usize) else {
                break;
            };
            chain.push(ci);
            cur = cd.super_idx;
        }
        chain.reverse();
        chain
    }

    fn read_nullable_string(&mut self) -> Result<Option<String>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_STRING => {
                let s = self.read_utf_raw()?;
                let si = self.intern_string_slot(s.clone());
                self.assign_handle(HandleEntry::String(si));
                Ok(Some(s))
            }
            TC_LONGSTRING => {
                let len = self.read_u64_raw()? as usize;
                let bytes = self.read_exact_raw(len)?;
                let s = decode_mutf8(bytes)?;
                let si = self.intern_string_slot(s.clone());
                self.assign_handle(HandleEntry::String(si));
                Ok(Some(s))
            }
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::String(si) => Ok(Some(self.strings[si as usize].clone())),
                    _ => Err(()),
                }
            }
            _ => Err(()),
        }
    }

    /// Zero-allocation string read for per-cell UUIDs: returns `Ok(Some((hi, lo)))` without allocating a `String`.
    fn read_uuid_string_fast(&mut self) -> Result<Option<(u64, u64)>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_STRING => {
                let len = self.read_u16_raw()? as usize;
                let bytes = self.read_exact_raw(len)?;
                self.assign_handle(HandleEntry::Consumed);
                Ok(parse_uuid_bytes(bytes))
            }
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::String(si) => Ok(parse_uuid_bytes(self.strings[si as usize].as_bytes())),
                    _ => Err(()),
                }
            }
            _ => Err(()),
        }
    }

    fn read_nullable_integer(&mut self) -> Result<Option<i32>, ()> {
        let tag = self.next_object_tag()?;
        self.read_nullable_integer_with_tag(tag)
    }

    fn read_nullable_integer_with_tag(&mut self, tag: u8) -> Result<Option<i32>, ()> {
        match tag {
            TC_NULL => Ok(None),
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::Int(v) => Ok(Some(v)),
                    _ => Err(()),
                }
            }
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "java.lang.Integer" {
                    return Err(());
                }
                let h = self.assign_handle(HandleEntry::Consumed);
                let val = self.read_i32_raw()?;
                self.set_handle(h, HandleEntry::Int(val))?;
                Ok(Some(val))
            }
            _ => Err(()),
        }
    }

    fn read_boolean_obj_body(&mut self) -> Result<bool, ()> {
        let h = self.assign_handle(HandleEntry::Consumed);
        let b = self.read_u8()? != 0;
        self.set_handle(h, HandleEntry::Bool(b))?;
        Ok(b)
    }

    fn read_uuid_obj_body(&mut self, cd_idx: u32) -> Result<(u64, u64), ()> {
        let _h = self.assign_handle(HandleEntry::Consumed);
        let fields = self.class_descs[cd_idx as usize].fields.clone();
        let mut lo = 0u64;
        let mut hi = 0u64;
        for f in &fields {
            if f.type_code != b'J' {
                return Err(());
            }
            let v = self.read_u64_raw()?;
            if f.name == "leastSigBits" {
                lo = v;
            } else if f.name == "mostSigBits" {
                hi = v;
            }
        }
        Ok((hi, lo))
    }

    // ---- Fast float[] / double[] / byte[] array readers (deferred byte-swap!) ----

    /// Skip a big-endian `float[]` in O(1), returning `(byte_offset, n_floats)`.
    fn read_float_array_slice(&mut self) -> Result<Option<(usize, usize)>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_ARRAY => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "[F" {
                    return Err(());
                }
                self.assign_handle(HandleEntry::Consumed);
                let len = self.read_i32_raw()?;
                if len < 0 {
                    return Err(());
                }
                let n = len as usize;
                let byte_len = n.checked_mul(4).ok_or(())?;
                let start = self.pos;
                let end = start.checked_add(byte_len).ok_or(())?;
                if end > self.data.len() {
                    return Err(());
                }
                self.pos = end;
                Ok(Some((start, n)))
            }
            _ => Err(()),
        }
    }

    /// Skip a big-endian `double[]` in O(1), returning `(byte_offset, n_doubles)`.
    fn read_double_array_slice(&mut self) -> Result<Option<(usize, usize)>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_ARRAY => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "[D" {
                    return Err(());
                }
                self.assign_handle(HandleEntry::Consumed);
                let len = self.read_i32_raw()?;
                if len < 0 {
                    return Err(());
                }
                let n = len as usize;
                let byte_len = n.checked_mul(8).ok_or(())?;
                let start = self.pos;
                let end = start.checked_add(byte_len).ok_or(())?;
                if end > self.data.len() {
                    return Err(());
                }
                self.pos = end;
                Ok(Some((start, n)))
            }
            _ => Err(()),
        }
    }

    fn read_byte_array_slice(&mut self) -> Result<Option<&'a [u8]>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_ARRAY => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "[B" {
                    return Err(());
                }
                self.assign_handle(HandleEntry::Consumed);
                let len = self.read_i32_raw()?;
                if len < 0 {
                    return Err(());
                }
                let bytes = self.read_exact_raw(len as usize)?;
                Ok(Some(bytes))
            }
            _ => Err(()),
        }
    }

    // ---- PathClass ----

    fn read_path_class(&mut self) -> Result<i32, ()> {
        let tag = self.next_object_tag()?;
        self.read_path_class_with_tag(tag)
    }

    fn read_path_class_with_tag(&mut self, tag: u8) -> Result<i32, ()> {
        match tag {
            TC_NULL => Ok(-1),
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::PathClass(idx) => Ok(idx),
                    _ => Err(()),
                }
            }
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "qupath.lib.objects.classes.PathClass" {
                    return Err(());
                }
                self.read_path_class_body(cd_idx)
            }
            _ => Err(()),
        }
    }

    fn read_path_class_body(&mut self, cd_idx: u32) -> Result<i32, ()> {
        let h = self.assign_handle(HandleEntry::InProgress);
        let fields = self.class_descs[cd_idx as usize].fields.clone();
        let mut color: Option<i32> = None;
        let mut name: Option<String> = None;
        let mut parent_idx: i32 = -1;
        for f in &fields {
            match f.name.as_str() {
                "colorRGB" => color = self.read_nullable_integer()?,
                "name" => name = self.read_nullable_string()?,
                "parentClass" => parent_idx = self.read_path_class()?,
                _ => return Err(()),
            }
        }
        let Some(leaf_name) = name else {
            self.set_handle(h, HandleEntry::PathClass(-1))?;
            return Ok(-1);
        };
        let full_name = if parent_idx >= 0 {
            format!("{}: {}", self.classes[parent_idx as usize].name, leaf_name)
        } else {
            leaf_name
        };
        let cls_idx = if let Some(&existing) = self.class_dedup.get(&full_name) {
            existing
        } else {
            let idx = self.classes.len() as i32;
            self.classes.push(ClassEntryJson {
                name: full_name.clone(),
                color,
            });
            self.class_dedup.insert(full_name, idx);
            idx
        };
        self.set_handle(h, HandleEntry::PathClass(cls_idx))?;
        Ok(cls_idx)
    }

    // ---- MetadataMap (zero-allocation fast path for v3 UUID-only metadata!) ----

    /// Returns `(optional_uuid_from_metadata, optional_remaining_metadata_map)`.
    fn read_metadata_map_body(&mut self) -> Result<(Option<(u64, u64)>, Option<HashMap<String, String>>), ()> {
        self.assign_handle(HandleEntry::Consumed);
        // 1. version Integer (usually TC_REFERENCE to Integer(1))
        let _ver = self.read_nullable_integer()?;

        // 2. keys: Object[]
        let tag_k = self.next_object_tag()?;
        if tag_k != TC_ARRAY {
            return Err(());
        }
        let cd_k = self.read_class_desc()?.ok_or(())?;
        if self.class_descs[cd_k as usize].name != "[Ljava.lang.Object;" {
            return Err(());
        }
        self.assign_handle(HandleEntry::Consumed);
        let n_keys = self.read_i32_raw()?;
        if n_keys < 0 {
            return Err(());
        }
        let n_keys = n_keys as usize;

        // Ultra-fast path: 1-key MetadataMap where key == "Object ID" (99.9% of all cells!)
        if n_keys == 1 {
            let k0 = self.read_nullable_string()?;
            let is_obj_id = k0.as_deref() == Some("Object ID");

            let tag_v = self.next_object_tag()?;
            if tag_v != TC_ARRAY {
                return Err(());
            }
            let cd_v = self.read_class_desc()?.ok_or(())?;
            if self.class_descs[cd_v as usize].name != "[Ljava.lang.Object;" {
                return Err(());
            }
            self.assign_handle(HandleEntry::Consumed);
            let n_vals = self.read_i32_raw()?;
            if n_vals != 1 {
                return Err(());
            }
            if is_obj_id {
                let uuid = self.read_uuid_string_fast()?;
                self.expect_end_block_data()?;
                return Ok((uuid, None));
            } else {
                let v0 = self.read_nullable_string()?;
                self.expect_end_block_data()?;
                let mut map = HashMap::with_capacity(1);
                if let (Some(k), Some(v)) = (k0, v0) {
                    map.insert(k, v);
                }
                return Ok((None, if map.is_empty() { None } else { Some(map) }));
            }
        }

        // General multi-key or empty MetadataMap
        let mut keys = Vec::with_capacity(n_keys);
        for _ in 0..n_keys {
            keys.push(self.read_nullable_string()?);
        }

        let tag_v = self.next_object_tag()?;
        if tag_v != TC_ARRAY {
            return Err(());
        }
        let cd_v = self.read_class_desc()?.ok_or(())?;
        if self.class_descs[cd_v as usize].name != "[Ljava.lang.Object;" {
            return Err(());
        }
        self.assign_handle(HandleEntry::Consumed);
        let n_vals = self.read_i32_raw()?;
        if n_vals < 0 || (n_vals as usize) != n_keys {
            return Err(());
        }

        let mut uuid: Option<(u64, u64)> = None;
        let mut map: Option<HashMap<String, String>> = None;
        for k_opt in keys {
            if k_opt.as_deref() == Some("Object ID") {
                if let Some(u) = self.read_uuid_string_fast()? {
                    uuid = Some(u);
                } else {
                    // Non-UUID string under "Object ID" is rare; bail to Java to preserve verbatim
                    return Err(());
                }
            } else {
                let v_opt = self.read_nullable_string()?;
                if let (Some(k), Some(v)) = (k_opt, v_opt) {
                    map.get_or_insert_with(|| HashMap::with_capacity(n_keys))
                        .insert(k, v);
                }
            }
        }
        self.expect_end_block_data()?;
        Ok((uuid, map))
    }

    // ---- MeasurementList ----

    fn intern_schema(&mut self, names: Vec<String>) -> u32 {
        if let Some(&idx) = self.schema_dedup.get(&names) {
            return idx;
        }
        let idx = self.meas_schemas.len() as u32;
        self.meas_schemas.push(names.clone());
        self.schema_dedup.insert(names, idx);
        idx
    }

    /// Skip `NumericMeasurementList.map` (`HashMap<String, Integer>`) and register it as `IgnoredMap`.
    fn skip_schema_index_map(&mut self) -> Result<(), ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(()),
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::IgnoredMap => Ok(()),
                    _ => Err(()),
                }
            }
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                let cname = self.class_descs[cd_idx as usize].name.as_str();
                if cname != "java.util.HashMap" && cname != "java.util.LinkedHashMap" {
                    return Err(());
                }
                let h = self.assign_handle(HandleEntry::IgnoredMap);
                let chain = self.class_chain(cd_idx);
                for ci in chain {
                    let cname = self.class_descs[ci as usize].name.clone();
                    let flags = self.class_descs[ci as usize].flags;
                    let fields = self.class_descs[ci as usize].fields.clone();
                    for f in &fields {
                        match f.type_code {
                            b'F' | b'I' => { let _ = self.read_i32_raw()?; }
                            b'Z' | b'B' => { let _ = self.read_u8()?; }
                            _ => return Err(()),
                        }
                    }
                    if cname == "java.util.HashMap" && (flags & SC_WRITE_METHOD) != 0 {
                        let _buckets = self.read_block_i32()?;
                        let size = self.read_block_i32()?;
                        if size < 0 {
                            return Err(());
                        }
                        for _ in 0..size {
                            let _k = self.read_nullable_string()?;
                            let _v = self.read_nullable_integer()?;
                        }
                        self.expect_end_block_data()?;
                    }
                }
                self.set_handle(h, HandleEntry::IgnoredMap)?;
                Ok(())
            }
            _ => Err(()),
        }
    }

    /// Read `NumericMeasurementList.names` (`List<String>`) and return `schema_idx`.
    fn read_schema_name_list(&mut self) -> Result<Option<u32>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::StringList(sidx) => Ok(Some(sidx)),
                    _ => Err(()),
                }
            }
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                let cname = self.class_descs[cd_idx as usize].name.clone();
                let h = self.assign_handle(HandleEntry::InProgress);
                let names: Vec<String> = match cname.as_str() {
                    "java.util.CollSer" => {
                        let tag_val = self.read_i32_raw()?;
                        if (tag_val & 0xFF) != 1 {
                            return Err(());
                        }
                        let len = self.read_block_i32()?;
                        if len < 0 {
                            return Err(());
                        }
                        let mut v = Vec::with_capacity(len as usize);
                        for _ in 0..len {
                            v.push(self.read_nullable_string()?.ok_or(())?);
                        }
                        self.expect_end_block_data()?;
                        v
                    }
                    "java.util.ArrayList" => {
                        let size = self.read_i32_raw()?;
                        if size < 0 {
                            return Err(());
                        }
                        let _cap = self.read_block_i32()?;
                        let mut v = Vec::with_capacity(size as usize);
                        for _ in 0..size {
                            v.push(self.read_nullable_string()?.ok_or(())?);
                        }
                        self.expect_end_block_data()?;
                        v
                    }
                    "java.util.Collections$EmptyList" => Vec::new(),
                    "java.util.Collections$SingletonList" => {
                        let s = self.read_nullable_string()?.ok_or(())?;
                        vec![s]
                    }
                    "java.util.Arrays$ArrayList" => {
                        let t_arr = self.next_object_tag()?;
                        if t_arr != TC_ARRAY {
                            return Err(());
                        }
                        let _cd = self.read_class_desc()?.ok_or(())?;
                        self.assign_handle(HandleEntry::Consumed);
                        let len = self.read_i32_raw()?;
                        if len < 0 {
                            return Err(());
                        }
                        let mut v = Vec::with_capacity(len as usize);
                        for _ in 0..len {
                            v.push(self.read_nullable_string()?.ok_or(())?);
                        }
                        v
                    }
                    "java.util.Collections$UnmodifiableRandomAccessList"
                    | "java.util.Collections$UnmodifiableList"
                    | "java.util.Collections$UnmodifiableCollection" => {
                        // Superclass chain: UnmodifiableCollection (c) -> UnmodifiableList (list) -> UnmodifiableRandomAccessList ()
                        let chain = self.class_chain(cd_idx);
                        let mut resolved: Option<u32> = None;
                        for ci in chain {
                            let fields = self.class_descs[ci as usize].fields.clone();
                            for f in &fields {
                                if f.name == "c" || f.name == "list" {
                                    if let Some(sidx) = self.read_schema_name_list()? {
                                        resolved = Some(sidx);
                                    }
                                } else {
                                    return Err(());
                                }
                            }
                        }
                        let sidx = resolved.ok_or(())?;
                        self.set_handle(h, HandleEntry::StringList(sidx))?;
                        return Ok(Some(sidx));
                    }
                    _ => return Err(()),
                };
                let sidx = self.intern_schema(names);
                self.set_handle(h, HandleEntry::StringList(sidx))?;
                Ok(Some(sidx))
            }
            _ => Err(()),
        }
    }

    /// Read a `MeasurementList` object body, returning `(schema_idx, meas_off, meas_len)`.
    fn read_measurement_list_body(&mut self, cd_idx: u32) -> Result<(i32, u32, u32), ()> {
        let leaf_name = self.class_descs[cd_idx as usize].name.clone();
        self.assign_handle(HandleEntry::Consumed);
        match leaf_name.as_str() {
            "qupath.lib.measurements.NumericMeasurementList$FloatList"
            | "qupath.lib.measurements.NumericMeasurementList$DoubleList" => {
                let is_f64 = leaf_name.ends_with("$DoubleList");
                let chain = self.class_chain(cd_idx);
                let mut schema_idx: Option<u32> = None;
                let mut vals_slice: Option<(usize, usize)> = None;

                for ci in chain {
                    let fields = self.class_descs[ci as usize].fields.clone();
                    for f in &fields {
                        match f.name.as_str() {
                            "isClosed" => { let _ = self.read_u8()?; }
                            "map" => self.skip_schema_index_map()?,
                            "names" => schema_idx = self.read_schema_name_list()?,
                            "values" => {
                                vals_slice = if is_f64 {
                                    self.read_double_array_slice()?
                                } else {
                                    self.read_float_array_slice()?
                                };
                            }
                            _ => return Err(()),
                        }
                    }
                }
                let Some(sidx) = schema_idx else {
                    return Ok((-1, 0, 0));
                };
                let schema_len = self.meas_schemas[sidx as usize].len();
                if schema_len == 0 {
                    return Ok((-1, 0, 0));
                }
                let Some((src_off, arr_len)) = vals_slice else {
                    return Ok((-1, 0, 0));
                };
                let n_keep = schema_len.min(arr_len);
                if n_keep == 0 {
                    return Ok((-1, 0, 0));
                }
                if self.total_meas_f32 + n_keep > u32::MAX as usize {
                    return Err(());
                }
                let dst_off = self.total_meas_f32;
                self.total_meas_f32 += n_keep;
                self.meas_jobs.push(MeasJob {
                    dst_off,
                    count: n_keep,
                    src_off,
                    is_f64,
                });
                Ok((sidx as i32, dst_off as u32, n_keep as u32))
            }
            "qupath.lib.measurements.DefaultMeasurementList" => {
                let fields = self.class_descs[cd_idx as usize].fields.clone();
                if fields.len() != 1 || fields[0].name != "list" {
                    return Err(());
                }
                let t = self.next_object_tag()?;
                if t == TC_NULL {
                    return Ok((-1, 0, 0));
                }
                if t != TC_OBJECT {
                    return Err(());
                }
                let list_cd = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[list_cd as usize].name != "java.util.ArrayList" {
                    return Err(());
                }
                self.assign_handle(HandleEntry::Consumed);
                let size = self.read_i32_raw()?;
                if size < 0 {
                    return Err(());
                }
                let _cap = self.read_block_i32()?;
                let mut m_names = Vec::with_capacity(size as usize);
                let mut m_vals = Vec::with_capacity(size as usize);
                for _ in 0..size {
                    let mt = self.next_object_tag()?;
                    if mt != TC_OBJECT {
                        return Err(());
                    }
                    let mcd = self.read_class_desc()?.ok_or(())?;
                    let mclass = self.class_descs[mcd as usize].name.clone();
                    self.assign_handle(HandleEntry::Consumed);
                    let mfields = self.class_descs[mcd as usize].fields.clone();
                    let mut mname: Option<String> = None;
                    let mut mval = f32::NAN;
                    match mclass.as_str() {
                        "qupath.lib.measurements.DoubleMeasurement" => {
                            for mf in &mfields {
                                match mf.name.as_str() {
                                    "value" => mval = self.read_f64_raw()? as f32,
                                    "name" => mname = self.read_nullable_string()?,
                                    _ => return Err(()),
                                }
                            }
                        }
                        "qupath.lib.measurements.FloatMeasurement" => {
                            for mf in &mfields {
                                match mf.name.as_str() {
                                    "value" => mval = self.read_f32_raw()?,
                                    "name" => mname = self.read_nullable_string()?,
                                    _ => return Err(()),
                                }
                            }
                        }
                        _ => return Err(()),
                    }
                    m_names.push(mname.ok_or(())?);
                    m_vals.push(mval);
                }
                self.expect_end_block_data()?;
                if m_names.is_empty() {
                    return Ok((-1, 0, 0));
                }
                let n_keep = m_vals.len();
                if self.total_meas_f32 + n_keep > u32::MAX as usize {
                    return Err(());
                }
                let sidx = self.intern_schema(m_names);
                let dst_off = self.total_meas_f32;
                self.total_meas_f32 += n_keep;
                self.meas_inline_patches.push((dst_off, m_vals));
                Ok((sidx as i32, dst_off as u32, n_keep as u32))
            }
            _ => Err(()),
        }
    }

    // ---- ClosedShapeStatistics & GeometryStats ----

    fn read_closed_shape_stats(&mut self) -> Result<Option<(f32, f32, f32, f32, f32, f32, f32, f32)>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "qupath.lib.roi.ClosedShapeStatistics" {
                    return Err(());
                }
                self.assign_handle(HandleEntry::Consumed);
                let fields = self.class_descs[cd_idx as usize].fields.clone();
                let mut area = f32::NAN;
                let mut perim = f32::NAN;
                let mut cx = f32::NAN;
                let mut cy = f32::NAN;
                let mut min_x = f32::NAN;
                let mut max_x = f32::NAN;
                let mut min_y = f32::NAN;
                let mut max_y = f32::NAN;
                for f in &fields {
                    match f.name.as_str() {
                        "areaCached" => area = self.read_f64_raw()? as f32,
                        "perimeterCached" => perim = self.read_f64_raw()? as f32,
                        "centroidXCached" => cx = self.read_f32_raw()?,
                        "centroidYCached" => cy = self.read_f32_raw()?,
                        "minX" => min_x = self.read_f64_raw()? as f32,
                        "maxX" => max_x = self.read_f64_raw()? as f32,
                        "minY" => min_y = self.read_f64_raw()? as f32,
                        "maxY" => max_y = self.read_f64_raw()? as f32,
                        "nVertices" => { let _ = self.read_i32_raw()?; }
                        _ => return Err(()),
                    }
                }
                if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
                    Ok(Some((min_x, min_y, max_x, max_y, cx, cy, area, perim)))
                } else {
                    Ok(None)
                }
            }
            _ => Err(()),
        }
    }

    fn read_geometry_stats(&mut self) -> Result<Option<(f32, f32, f32, f32, f32, f32, f32, f32)>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                if self.class_descs[cd_idx as usize].name != "qupath.lib.roi.GeometryROI$GeometryStats" {
                    return Err(());
                }
                self.assign_handle(HandleEntry::Consumed);
                let fields = self.class_descs[cd_idx as usize].fields.clone();
                let mut area = f32::NAN;
                let mut length = f32::NAN;
                let mut cx = f32::NAN;
                let mut cy = f32::NAN;
                let mut min_x = f32::NAN;
                let mut max_x = f32::NAN;
                let mut min_y = f32::NAN;
                let mut max_y = f32::NAN;
                for f in &fields {
                    match f.name.as_str() {
                        "area" => area = self.read_f64_raw()? as f32,
                        "length" => length = self.read_f64_raw()? as f32,
                        "centroidX" => cx = self.read_f64_raw()? as f32,
                        "centroidY" => cy = self.read_f64_raw()? as f32,
                        "boundsMinX" => min_x = self.read_f64_raw()? as f32,
                        "boundsMaxX" => max_x = self.read_f64_raw()? as f32,
                        "boundsMinY" => min_y = self.read_f64_raw()? as f32,
                        "boundsMaxY" => max_y = self.read_f64_raw()? as f32,
                        "error" => { let _ = self.read_nullable_string()?; }
                        _ => return Err(()),
                    }
                }
                if min_x.is_finite() && min_y.is_finite() && max_x.is_finite() && max_y.is_finite() {
                    Ok(Some((min_x, min_y, max_x, max_y, cx, cy, area, length)))
                } else {
                    Ok(None)
                }
            }
            _ => Err(()),
        }
    }

    // ---- ROI readers ----

    fn read_roi(&mut self) -> Result<Option<ParsedRoi>, ()> {
        let tag = self.next_object_tag()?;
        match tag {
            TC_NULL => Ok(None),
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                let cname = self.class_descs[cd_idx as usize].name.clone();
                let fields = self.class_descs[cd_idx as usize].fields.clone();
                self.assign_handle(HandleEntry::Consumed);

                match cname.as_str() {
                    "qupath.lib.roi.PolygonROI$SerializationProxy" => {
                        let mut c = -1i32;
                        let mut z = 0i32;
                        let mut t = 0i32;
                        let mut stats = None;
                        let mut x_arr = None;
                        let mut y_arr = None;
                        for f in &fields {
                            match f.name.as_str() {
                                "c" => c = self.read_i32_raw()?,
                                "z" => z = self.read_i32_raw()?,
                                "t" => t = self.read_i32_raw()?,
                                "name" => { let _ = self.read_nullable_string()?; }
                                "stats" => stats = self.read_closed_shape_stats()?,
                                "x" => x_arr = self.read_float_array_slice()?,
                                "y" => y_arr = self.read_float_array_slice()?,
                                _ => return Err(()),
                            }
                        }
                        if c != -1 {
                            return Err(());
                        }
                        let (x_off, nx) = x_arr.ok_or(())?;
                        let (y_off, ny) = y_arr.ok_or(())?;
                        if nx != ny {
                            return Err(());
                        }
                        let n_floats = nx.checked_mul(2).ok_or(())?;
                        if self.total_verts_f32 + n_floats > u32::MAX as usize {
                            return Err(());
                        }
                        let dst_off = self.total_verts_f32;
                        self.total_verts_f32 += n_floats;
                        let job_idx = self.vert_jobs.len();
                        self.vert_jobs.push(VertJob {
                            dst_off,
                            dst_len: n_floats,
                            kind: VertJobKind::InterleavedXY { x_off, y_off, n_pts: nx },
                            stats_obj_idx: u32::MAX,
                            stats_roi_kind: ROI_POLYGON,
                        });
                        let (min_x, min_y, max_x, max_y, cx, cy, area, perim, needs_stats) =
                            if let Some((x0, y0, x1, y1, cx, cy, a, p)) = stats {
                                (x0, y0, x1, y1, cx, cy, a, p, false)
                            } else {
                                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, true)
                            };
                        Ok(Some(ParsedRoi {
                            kind: ROI_POLYGON,
                            off: dst_off as u32,
                            len: n_floats as u32,
                            z, t,
                            min_x, min_y, max_x, max_y, cx, cy, area, perim,
                            needs_stats,
                            vert_job_idx: Some(job_idx),
                        }))
                    }
                    "qupath.lib.roi.RectangleROI$SerializationProxy"
                    | "qupath.lib.roi.EllipseROI$SerializationProxy"
                    | "qupath.lib.roi.LineROI$SerializationProxy" => {
                        let mut c = -1i32;
                        let mut z = 0i32;
                        let mut t = 0i32;
                        let mut x = 0.0f64;
                        let mut x2 = 0.0f64;
                        let mut y = 0.0f64;
                        let mut y2 = 0.0f64;
                        for f in &fields {
                            match f.name.as_str() {
                                "c" => c = self.read_i32_raw()?,
                                "z" => z = self.read_i32_raw()?,
                                "t" => t = self.read_i32_raw()?,
                                "x" => x = self.read_f64_raw()?,
                                "x2" => x2 = self.read_f64_raw()?,
                                "y" => y = self.read_f64_raw()?,
                                "y2" => y2 = self.read_f64_raw()?,
                                "name" => { let _ = self.read_nullable_string()?; }
                                _ => return Err(()),
                            }
                        }
                        if c != -1 {
                            return Err(());
                        }
                        if self.total_verts_f32 + 4 > u32::MAX as usize {
                            return Err(());
                        }
                        let dst_off = self.total_verts_f32;
                        self.total_verts_f32 += 4;
                        let min_x = x.min(x2);
                        let max_x = x.max(x2);
                        let min_y = y.min(y2);
                        let max_y = y.max(y2);
                        let w = max_x - min_x;
                        let h = max_y - min_y;
                        let cx = 0.5 * (min_x + max_x);
                        let cy = 0.5 * (min_y + max_y);

                        let (kind, inline4, area, perim) = if cname.contains("RectangleROI") {
                            (
                                ROI_RECTANGLE,
                                [min_x as f32, min_y as f32, w as f32, h as f32],
                                w * h,
                                2.0 * (w + h),
                            )
                        } else if cname.contains("EllipseROI") {
                            let a = 0.5 * w;
                            let b = 0.5 * h;
                            let p = if (w - h).abs() < 1e-5 {
                                std::f64::consts::PI * w
                            } else {
                                let hh = (a - b) * (a - b) / ((a + b) * (a + b));
                                std::f64::consts::PI * (a + b) * (1.0 + 3.0 * hh / (10.0 + (4.0 - 3.0 * hh).sqrt()))
                            };
                            (
                                ROI_ELLIPSE,
                                [min_x as f32, min_y as f32, w as f32, h as f32],
                                std::f64::consts::PI * a * b,
                                p,
                            )
                        } else {
                            let dx = x2 - x;
                            let dy = y2 - y;
                            (
                                ROI_LINE,
                                [x as f32, y as f32, x2 as f32, y2 as f32],
                                0.0,
                                (dx * dx + dy * dy).sqrt(),
                            )
                        };
                        self.vert_jobs.push(VertJob {
                            dst_off,
                            dst_len: 4,
                            kind: VertJobKind::Inline4(inline4),
                            stats_obj_idx: u32::MAX,
                            stats_roi_kind: kind,
                        });
                        Ok(Some(ParsedRoi {
                            kind,
                            off: dst_off as u32,
                            len: 4,
                            z, t,
                            min_x: min_x as f32,
                            min_y: min_y as f32,
                            max_x: max_x as f32,
                            max_y: max_y as f32,
                            cx: cx as f32,
                            cy: cy as f32,
                            area: area as f32,
                            perim: perim as f32,
                            needs_stats: false,
                            vert_job_idx: None,
                        }))
                    }
                    "qupath.lib.roi.PointsROI$SerializationProxy"
                    | "qupath.lib.roi.PolylineROI$SerializationProxy" => {
                        let is_pts = cname.contains("PointsROI");
                        let mut c = -1i32;
                        let mut z = 0i32;
                        let mut t = 0i32;
                        let mut x_arr = None;
                        let mut y_arr = None;
                        for f in &fields {
                            match f.name.as_str() {
                                "c" => c = self.read_i32_raw()?,
                                "z" => z = self.read_i32_raw()?,
                                "t" => t = self.read_i32_raw()?,
                                "name" => { let _ = self.read_nullable_string()?; }
                                "x" => x_arr = self.read_float_array_slice()?,
                                "y" => y_arr = self.read_float_array_slice()?,
                                _ => return Err(()),
                            }
                        }
                        if c != -1 {
                            return Err(());
                        }
                        let (x_off, nx) = x_arr.ok_or(())?;
                        let (y_off, ny) = y_arr.ok_or(())?;
                        if nx != ny {
                            return Err(());
                        }
                        let n_floats = nx.checked_mul(2).ok_or(())?;
                        if self.total_verts_f32 + n_floats > u32::MAX as usize {
                            return Err(());
                        }
                        let dst_off = self.total_verts_f32;
                        self.total_verts_f32 += n_floats;
                        let kind = if is_pts { ROI_POINTS } else { ROI_POLYLINE };
                        let job_idx = self.vert_jobs.len();
                        self.vert_jobs.push(VertJob {
                            dst_off,
                            dst_len: n_floats,
                            kind: VertJobKind::InterleavedXY { x_off, y_off, n_pts: nx },
                            stats_obj_idx: u32::MAX,
                            stats_roi_kind: kind,
                        });
                        Ok(Some(ParsedRoi {
                            kind,
                            off: dst_off as u32,
                            len: n_floats as u32,
                            z, t,
                            min_x: 0.0, min_y: 0.0, max_x: 0.0, max_y: 0.0,
                            cx: 0.0, cy: 0.0, area: 0.0, perim: 0.0,
                            needs_stats: true,
                            vert_job_idx: Some(job_idx),
                        }))
                    }
                    "qupath.lib.roi.GeometryROI$WKBSerializationProxy" => {
                        let mut c = -1i32;
                        let mut z = 0i32;
                        let mut t = 0i32;
                        let mut stats = None;
                        let mut wkb_opt = None;
                        for f in &fields {
                            match f.name.as_str() {
                                "c" => c = self.read_i32_raw()?,
                                "z" => z = self.read_i32_raw()?,
                                "t" => t = self.read_i32_raw()?,
                                "stats" => stats = self.read_geometry_stats()?,
                                "wkb" => wkb_opt = self.read_byte_array_slice()?,
                                _ => return Err(()),
                            }
                        }
                        if c != -1 {
                            return Err(());
                        }
                        let wkb_bytes = wkb_opt.ok_or(())?;
                        if self.wkb_blobs.len() + wkb_bytes.len() > u32::MAX as usize {
                            return Err(());
                        }
                        let wkb_off = self.wkb_blobs.len() as u32;
                        self.wkb_blobs.extend_from_slice(wkb_bytes);
                        let (min_x, min_y, max_x, max_y, cx, cy, area, perim) = match stats {
                            Some(st) => st,
                            None => compute_wkb_stats(wkb_bytes).ok_or(())?,
                        };
                        Ok(Some(ParsedRoi {
                            kind: ROI_WKB_GEOMETRY,
                            off: wkb_off,
                            len: wkb_bytes.len() as u32,
                            z, t,
                            min_x, min_y, max_x, max_y, cx, cy, area, perim,
                            needs_stats: false,
                            vert_job_idx: None,
                        }))
                    }
                    _ => Err(()),
                }
            }
            _ => Err(()),
        }
    }

    // ---- PathObject recursive parser (Externalizable) ----

    fn read_path_object(&mut self, parent_idx: i32, depth: usize) -> Result<u32, ()> {
        if depth > 64 {
            return Err(());
        }
        let tag = self.next_object_tag()?;
        if tag != TC_OBJECT {
            return Err(());
        }
        let cd_idx = self.read_class_desc()?.ok_or(())?;
        let cname = self.class_descs[cd_idx as usize].name.clone();
        let flags = self.class_descs[cd_idx as usize].flags;
        if (flags & (SC_EXTERNALIZABLE | SC_BLOCK_DATA)) != (SC_EXTERNALIZABLE | SC_BLOCK_DATA) {
            return Err(());
        }
        let kind = match cname.as_str() {
            "qupath.lib.objects.PathRootObject" => KIND_ROOT,
            "qupath.lib.objects.PathAnnotationObject" => KIND_ANNOTATION,
            "qupath.lib.objects.PathDetectionObject" => KIND_DETECTION,
            "qupath.lib.objects.PathCellObject" => KIND_CELL,
            "qupath.lib.objects.PathTileObject" => KIND_TILE,
            // TMACoreObject and any unknown PathObject subclasses fall back cleanly to Java
            _ => return Err(()),
        };

        self.assign_handle(HandleEntry::Consumed);

        // Reserve pre-order slot BEFORE recursing into children!
        let my_idx = self.objects.len();
        if my_idx > i32::MAX as usize {
            return Err(());
        }
        self.objects.push(CompactObject {
            parent_idx,
            class_idx: -1,
            meas_schema_idx: -1,
            kind,
            roi_kind: ROI_NONE,
            nuc_kind: ROI_NONE,
            name_idx: -1,
            metadata_idx: -1,
            ..Zeroable::zeroed()
        });

        // 1. PathObject.readExternal
        let name = self.read_nullable_string()?;
        let name_idx = if let Some(s) = name {
            let idx = self.names.len() as i32;
            self.names.push(s);
            idx
        } else {
            -1
        };

        let color_opt = self.read_nullable_integer()?;
        let mut obj_flags: u8 = 0;
        let color = if let Some(c) = color_opt {
            obj_flags |= 2;
            c
        } else {
            0
        };

        let mut uuid_hi = 0u64;
        let mut uuid_lo = 0u64;
        let mut metadata_map: Option<HashMap<String, String>> = None;
        let mut meas_schema_idx = -1i32;
        let mut meas_off = 0u32;
        let mut meas_len = 0u32;

        // Read nextObject: could be UUID (v4), MetadataMap (v3), MeasurementList (v1/v2), or null
        let next_tag = self.next_object_tag()?;
        match next_tag {
            TC_NULL => {
                // No metadata AND no measurement list (or v3 null metadata + next is meas list?
                // In PathObject.readExternal: if nextObject is null, neither MetadataMap nor MeasurementList matched,
                // and it does NOT call in.readObject() again!)
            }
            TC_OBJECT => {
                let ncd = self.read_class_desc()?.ok_or(())?;
                let nname = self.class_descs[ncd as usize].name.clone();
                if nname == "java.util.UUID" {
                    // Data file version >= 4!
                    let (hi, lo) = self.read_uuid_obj_body(ncd)?;
                    uuid_hi = hi;
                    uuid_lo = lo;
                    let n_fields = self.read_block_i32()?;
                    if n_fields < 0 || n_fields > 16 {
                        return Err(());
                    }
                    for _ in 0..n_fields {
                        let ft = self.next_object_tag()?;
                        match ft {
                            TC_NULL => {}
                            TC_OBJECT => {
                                let fcd = self.read_class_desc()?.ok_or(())?;
                                let fname = self.class_descs[fcd as usize].name.clone();
                                if fname == "qupath.lib.objects.MetadataMap" {
                                    let (_u, mm) = self.read_metadata_map_body()?;
                                    if mm.as_ref().is_some_and(|m| !m.is_empty()) {
                                        metadata_map = mm;
                                    }
                                } else {
                                    let (si, mo, ml) = self.read_measurement_list_body(fcd)?;
                                    meas_schema_idx = si;
                                    meas_off = mo;
                                    meas_len = ml;
                                }
                            }
                            _ => return Err(()),
                        }
                    }
                } else if nname == "qupath.lib.objects.MetadataMap" {
                    // Data file version <= 3: MetadataMap followed by MeasurementList (or null)
                    let (u_opt, mm) = self.read_metadata_map_body()?;
                    if let Some((hi, lo)) = u_opt {
                        uuid_hi = hi;
                        uuid_lo = lo;
                    }
                    metadata_map = mm;

                    // Next object is MeasurementList or null
                    let mt = self.next_object_tag()?;
                    match mt {
                        TC_NULL => {}
                        TC_OBJECT => {
                            let mcd = self.read_class_desc()?.ok_or(())?;
                            let (si, mo, ml) = self.read_measurement_list_body(mcd)?;
                            meas_schema_idx = si;
                            meas_off = mo;
                            meas_len = ml;
                        }
                        _ => return Err(()),
                    }
                } else {
                    // Legacy v1/v2 with no MetadataMap, directly MeasurementList
                    let (si, mo, ml) = self.read_measurement_list_body(ncd)?;
                    meas_schema_idx = si;
                    meas_off = mo;
                    meas_len = ml;
                }
            }
            _ => return Err(()),
        }

        let metadata_idx = if let Some(mm) = metadata_map {
            if mm.is_empty() {
                -1
            } else {
                let idx = self.metadatas.len() as i32;
                self.metadatas.push(mm);
                idx
            }
        } else {
            -1
        };

        // Read child objects (written BEFORE PathROIObject fields!)
        let n_children = self.read_block_i32()?;
        if n_children < 0 {
            return Err(());
        }
        for _ in 0..n_children {
            self.read_path_object(my_idx as i32, depth + 1)?;
        }

        // 2. PathROIObject.readExternal (for everything except PathRootObject)
        let mut class_idx = -1i32;
        let mut roi_opt: Option<ParsedRoi> = None;
        let mut nuc_opt: Option<ParsedRoi> = None;

        if kind != KIND_ROOT {
            let first_tag = self.next_object_tag()?;
            let mut locked = false;
            let cls_tag = match first_tag {
                TC_REFERENCE => {
                    let h = self.read_u32_raw()?;
                    match self.get_handle(h)? {
                        HandleEntry::Bool(b) => {
                            locked = b;
                            self.next_object_tag()?
                        }
                        HandleEntry::PathClass(ci) => {
                            class_idx = ci;
                            0 // sentinel: already parsed PathClass
                        }
                        _ => return Err(()),
                    }
                }
                TC_OBJECT => {
                    let fcd = self.read_class_desc()?.ok_or(())?;
                    let fname = self.class_descs[fcd as usize].name.as_str();
                    if fname == "java.lang.Boolean" {
                        locked = self.read_boolean_obj_body()?;
                        self.next_object_tag()?
                    } else if fname == "qupath.lib.objects.classes.PathClass" {
                        class_idx = self.read_path_class_body(fcd)?;
                        0
                    } else {
                        return Err(());
                    }
                }
                TC_NULL => {
                    // Legacy file with no Boolean locked flag and null PathClass
                    class_idx = -1;
                    0
                }
                _ => return Err(()),
            };
            if cls_tag != 0 {
                class_idx = self.read_path_class_with_tag(cls_tag)?;
            }
            if locked {
                obj_flags |= 1;
            }

            roi_opt = self.read_roi()?;
            let _class_prob = self.read_block_f64()?;

            // 3. PathCellObject.readExternal
            if kind == KIND_CELL {
                nuc_opt = self.read_roi()?;
            }
        }

        self.expect_end_block_data()?;

        // Populate our pre-order CompactObject slot
        let o = &mut self.objects[my_idx];
        o.uuid_hi = uuid_hi;
        o.uuid_lo = uuid_lo;
        o.class_idx = class_idx;
        o.color = color;
        o.meas_schema_idx = meas_schema_idx;
        o.meas_off = meas_off;
        o.meas_len = meas_len;
        o.obj_flags = obj_flags;
        o.name_idx = name_idx;
        o.metadata_idx = metadata_idx;

        if let Some(r) = roi_opt {
            o.z = r.z;
            o.t = r.t;
            o.roi_kind = r.kind;
            o.roi_off = r.off;
            o.roi_len = r.len;
            o.min_x = r.min_x;
            o.min_y = r.min_y;
            o.max_x = r.max_x;
            o.max_y = r.max_y;
            o.centroid_x = r.cx;
            o.centroid_y = r.cy;
            o.area = r.area;
            o.perimeter = r.perim;
            if r.needs_stats {
                if let Some(ji) = r.vert_job_idx {
                    self.vert_jobs[ji].stats_obj_idx = my_idx as u32;
                }
            }
        }
        if let Some(n) = nuc_opt {
            o.nuc_kind = n.kind;
            o.nuc_off = n.off;
            o.nuc_len = n.len;
        }

        Ok(my_idx as u32)
    }

    // ---- Generic JVal reader (for Workflow, Properties, Locale, etc.) ----

    fn read_annotations(&mut self, depth: usize) -> Result<Vec<JAnnotation>, ()> {
        let mut anns = Vec::new();
        loop {
            if self.block_rem > 0 {
                let mut buf = vec![0u8; self.block_rem];
                let s = self.read_exact_raw(self.block_rem)?;
                buf.copy_from_slice(s);
                self.block_rem = 0;
                anns.push(JAnnotation::BlockData(buf));
                continue;
            }
            let tag = self.read_u8()?;
            match tag {
                TC_ENDBLOCKDATA => break,
                TC_BLOCKDATA => {
                    let len = self.read_u8()? as usize;
                    let s = self.read_exact_raw(len)?;
                    anns.push(JAnnotation::BlockData(s.to_vec()));
                }
                TC_BLOCKDATALONG => {
                    let len = self.read_i32_raw()?;
                    if len < 0 {
                        return Err(());
                    }
                    let s = self.read_exact_raw(len as usize)?;
                    anns.push(JAnnotation::BlockData(s.to_vec()));
                }
                TC_RESET => {
                    self.handles.clear();
                }
                other => {
                    let val = self.read_jval_with_tag(other, depth + 1)?;
                    anns.push(JAnnotation::Object(val));
                }
            }
        }
        Ok(anns)
    }

    fn read_jval(&mut self, depth: usize) -> Result<JVal, ()> {
        let tag = self.next_object_tag()?;
        self.read_jval_with_tag(tag, depth)
    }

    fn read_jval_with_tag(&mut self, tag: u8, depth: usize) -> Result<JVal, ()> {
        if depth > 48 {
            return Err(());
        }
        match tag {
            TC_NULL => Ok(JVal::Null),
            TC_STRING => {
                let s = self.read_utf_raw()?;
                let si = self.intern_string_slot(s.clone());
                let h = self.assign_handle(HandleEntry::String(si));
                Ok(JVal::String { orig_handle: h, val: s })
            }
            TC_LONGSTRING => {
                let len = self.read_u64_raw()? as usize;
                let bytes = self.read_exact_raw(len)?;
                let s = decode_mutf8(bytes)?;
                let si = self.intern_string_slot(s.clone());
                let h = self.assign_handle(HandleEntry::String(si));
                Ok(JVal::String { orig_handle: h, val: s })
            }
            TC_REFERENCE => {
                let h = self.read_u32_raw()?;
                match self.get_handle(h)? {
                    HandleEntry::String(si) => Ok(JVal::String {
                        orig_handle: h,
                        val: self.strings[si as usize].clone(),
                    }),
                    HandleEntry::Generic(gi) => Ok(self.generics[gi as usize].clone()),
                    HandleEntry::Enum(cn, cv) => {
                        let enum_desc = JClassDesc {
                            name: self.strings[cn as usize].clone(),
                            serial_uid: 0,
                            flags: SC_ENUM | SC_SERIALIZABLE,
                            fields: Vec::new(),
                            super_desc: Some(Box::new(JClassDesc {
                                name: "java.lang.Enum".to_string(),
                                serial_uid: 0,
                                flags: SC_ENUM | SC_SERIALIZABLE,
                                fields: Vec::new(),
                                super_desc: None,
                            })),
                        };
                        Ok(JVal::Enum {
                            orig_handle: h,
                            desc: enum_desc,
                            constant: self.strings[cv as usize].clone(),
                        })
                    }
                    HandleEntry::Bool(b) => {
                        let desc = JClassDesc {
                            name: "java.lang.Boolean".to_string(),
                            serial_uid: -3665804199014368530i64,
                            flags: SC_SERIALIZABLE,
                            fields: vec![JFieldDesc {
                                type_code: b'Z',
                                name: "value".to_string(),
                                class_name: None,
                            }],
                            super_desc: None,
                        };
                        Ok(JVal::Object {
                            orig_handle: h,
                            is_externalizable: false,
                            chain: vec![(
                                desc,
                                JSlotData {
                                    fields: vec![JFieldVal::Bool(b)],
                                    annotations: None,
                                },
                            )],
                        })
                    }
                    HandleEntry::Int(v) => {
                        let num_desc = JClassDesc {
                            name: "java.lang.Number".to_string(),
                            serial_uid: -8742448824652078965i64,
                            flags: SC_SERIALIZABLE,
                            fields: Vec::new(),
                            super_desc: None,
                        };
                        let int_desc = JClassDesc {
                            name: "java.lang.Integer".to_string(),
                            serial_uid: 1360826667806852920i64,
                            flags: SC_SERIALIZABLE,
                            fields: vec![JFieldDesc {
                                type_code: b'I',
                                name: "value".to_string(),
                                class_name: None,
                            }],
                            super_desc: Some(Box::new(num_desc.clone())),
                        };
                        Ok(JVal::Object {
                            orig_handle: h,
                            is_externalizable: false,
                            chain: vec![
                                (num_desc, JSlotData { fields: Vec::new(), annotations: None }),
                                (int_desc, JSlotData { fields: vec![JFieldVal::Int(v)], annotations: None }),
                            ],
                        })
                    }
                    // Reference to Consumed (e.g. PathObjectConnections pointing to a PathObject) or InProgress (cycle):
                    // Immediately reject so PathIO falls back cleanly to Java!
                    _ => Err(()),
                }
            }
            TC_ENUM => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                let desc = self.to_jclass_desc(cd_idx);
                let h = self.assign_handle(HandleEntry::InProgress);
                let constant = self.read_string_field_type()?;
                let cn_idx = self.intern_string_slot(desc.name.clone());
                let cv_idx = self.intern_string_slot(constant.clone());
                self.set_handle(h, HandleEntry::Enum(cn_idx, cv_idx))?;
                Ok(JVal::Enum { orig_handle: h, desc, constant })
            }
            TC_CLASS => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                let desc = self.to_jclass_desc(cd_idx);
                let h = self.assign_handle(HandleEntry::InProgress);
                let val = JVal::Class { orig_handle: h, desc };
                let gi = self.generics.len() as u32;
                self.generics.push(val.clone());
                self.set_handle(h, HandleEntry::Generic(gi))?;
                Ok(val)
            }
            TC_ARRAY => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                let desc = self.to_jclass_desc(cd_idx);
                let h = self.assign_handle(HandleEntry::InProgress);
                let len = self.read_i32_raw()?;
                if len < 0 {
                    return Err(());
                }
                let n = len as usize;
                let elem_code = desc.name.as_bytes().get(1).copied().ok_or(())?;
                let elems = match elem_code {
                    b'B' => JArrayElems::Bytes(self.read_exact_raw(n)?.to_vec()),
                    b'C' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u16_raw()?); }
                        JArrayElems::Chars(v)
                    }
                    b'D' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_f64_raw()?); }
                        JArrayElems::Doubles(v)
                    }
                    b'F' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_f32_raw()?); }
                        JArrayElems::Floats(v)
                    }
                    b'I' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_i32_raw()?); }
                        JArrayElems::Ints(v)
                    }
                    b'J' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_i64_raw()?); }
                        JArrayElems::Longs(v)
                    }
                    b'S' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u16_raw()? as i16); }
                        JArrayElems::Shorts(v)
                    }
                    b'Z' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_u8()? != 0); }
                        JArrayElems::Bools(v)
                    }
                    b'L' | b'[' => {
                        let mut v = Vec::with_capacity(n);
                        for _ in 0..n { v.push(self.read_jval(depth + 1)?); }
                        JArrayElems::Objects(v)
                    }
                    _ => return Err(()),
                };
                let val = JVal::Array { orig_handle: h, desc, elems };
                let gi = self.generics.len() as u32;
                self.generics.push(val.clone());
                self.set_handle(h, HandleEntry::Generic(gi))?;
                Ok(val)
            }
            TC_OBJECT => {
                let cd_idx = self.read_class_desc()?.ok_or(())?;
                self.read_jval_object_body(cd_idx, depth)
            }
            _ => Err(()),
        }
    }

    fn read_jval_object_body(&mut self, cd_idx: u32, depth: usize) -> Result<JVal, ()> {
        let leaf_flags = self.class_descs[cd_idx as usize].flags;
        let h = self.assign_handle(HandleEntry::InProgress);

        if (leaf_flags & SC_EXTERNALIZABLE) != 0 {
            if (leaf_flags & SC_BLOCK_DATA) == 0 {
                // Protocol v1 Externalizable (no TC_ENDBLOCKDATA delimiter) -> unsupported
                return Err(());
            }
            let desc = self.to_jclass_desc(cd_idx);
            let anns = self.read_annotations(depth + 1)?;
            let val = JVal::Object {
                orig_handle: h,
                is_externalizable: true,
                chain: vec![(
                    desc,
                    JSlotData {
                        fields: Vec::new(),
                        annotations: Some(anns),
                    },
                )],
            };
            let gi = self.generics.len() as u32;
            self.generics.push(val.clone());
            self.set_handle(h, HandleEntry::Generic(gi))?;
            return Ok(val);
        }

        if (leaf_flags & SC_SERIALIZABLE) == 0 {
            return Err(());
        }

        let chain_ids = self.class_chain(cd_idx);
        let mut chain = Vec::with_capacity(chain_ids.len());
        for ci in chain_ids {
            let desc = self.to_jclass_desc(ci);
            let flags = desc.flags;
            let mut fields = Vec::with_capacity(desc.fields.len());
            for f in &desc.fields {
                let fv = match f.type_code {
                    b'B' => JFieldVal::Byte(self.read_u8()? as i8),
                    b'C' => JFieldVal::Char(self.read_u16_raw()?),
                    b'D' => JFieldVal::Double(self.read_f64_raw()?),
                    b'F' => JFieldVal::Float(self.read_f32_raw()?),
                    b'I' => JFieldVal::Int(self.read_i32_raw()?),
                    b'J' => JFieldVal::Long(self.read_i64_raw()?),
                    b'S' => JFieldVal::Short(self.read_u16_raw()? as i16),
                    b'Z' => JFieldVal::Bool(self.read_u8()? != 0),
                    b'L' | b'[' => JFieldVal::Obj(self.read_jval(depth + 1)?),
                    _ => return Err(()),
                };
                fields.push(fv);
            }
            let annotations = if (flags & SC_WRITE_METHOD) != 0 {
                Some(self.read_annotations(depth + 1)?)
            } else {
                None
            };
            chain.push((desc, JSlotData { fields, annotations }));
        }

        let val = JVal::Object {
            orig_handle: h,
            is_externalizable: false,
            chain,
        };
        let gi = self.generics.len() as u32;
        self.generics.push(val.clone());
        self.set_handle(h, HandleEntry::Generic(gi))?;
        Ok(val)
    }
}

// ============================================================================
// ColorDeconvolutionStains arg string parser -> Gson-compatible JSON
// ============================================================================

fn parse_stains_arg_to_json(arg: &str) -> Result<String, ()> {
    let map: HashMap<String, String> = serde_json::from_str(arg).map_err(|_| ())?;
    let name = map.get("Name").cloned().unwrap_or_default();

    fn parse_3_doubles(s: &str) -> Result<[f64; 3], ()> {
        let mut vals = [0.0f64; 3];
        let mut idx = 0;
        for tok in s.split(|c: char| c.is_ascii_whitespace() || c == '[' || c == ']' || c == ',') {
            let t = tok;
            if t.is_empty() {
                continue;
            }
            vals[idx] = t.parse::<f64>().map_err(|_| ())?;
            idx += 1;
            if idx == 3 {
                return Ok(vals);
            }
        }
        Err(())
    }

    fn make_stain(name: String, raw: &str, is_residual: bool) -> Result<StainVectorJson, ()> {
        let trimmed = raw.trim();
        let v = if trimmed.len() == 1 {
            match trimmed.to_ascii_lowercase().as_str() {
                "h" => [0.65, 0.70, 0.29],
                "e" => [0.2159, 0.8012, 0.5581],
                "d" => [0.27, 0.57, 0.78],
                _ => return Err(()),
            }
        } else {
            parse_3_doubles(trimmed)?
        };
        let len = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
        if len <= 0.0 || !len.is_finite() {
            return Err(());
        }
        Ok(StainVectorJson {
            r: v[0] / len,
            g: v[1] / len,
            b: v[2] / len,
            name,
            isResidual: is_residual,
        })
    }

    let s1_name = map.get("Stain 1").ok_or(())?.clone();
    let s1_vals = map.get("Values 1").ok_or(())?;
    let stain1 = make_stain(s1_name, s1_vals, false)?;

    let s2_name = map.get("Stain 2").ok_or(())?.clone();
    let s2_vals = map.get("Values 2").ok_or(())?;
    let stain2 = make_stain(s2_name, s2_vals, false)?;

    let stain3 = if let (Some(s3_name), Some(s3_vals)) = (map.get("Stain 3"), map.get("Values 3")) {
        make_stain(s3_name.clone(), s3_vals, s3_name.eq_ignore_ascii_case("Residual"))?
    } else {
        // Orthogonal residual = cross3(stain1, stain2), normalized
        let cx = stain1.g * stain2.b - stain1.b * stain2.g;
        let cy = stain1.b * stain2.r - stain1.r * stain2.b;
        let cz = stain1.r * stain2.g - stain1.g * stain2.r;
        let len = (cx * cx + cy * cy + cz * cz).sqrt();
        if len <= 0.0 || !len.is_finite() {
            return Err(());
        }
        StainVectorJson {
            r: cx / len,
            g: cy / len,
            b: cz / len,
            name: "Residual".to_string(),
            isResidual: true,
        }
    };

    let bg = parse_3_doubles(map.get("Background").ok_or(())?)?;
    let obj = ColorDeconvolutionStainsJson {
        name,
        stain1,
        stain2,
        stain3,
        maxRed: bg[0],
        maxGreen: bg[1],
        maxBlue: bg[2],
    };
    serde_json::to_string(&obj).map_err(|_| ())
}

// ============================================================================
// Top-level transcoder pipeline
// ============================================================================

static TRANSCODE_SERIAL_LOCK: std::sync::OnceLock<parking_lot::Mutex<()>> =
    std::sync::OnceLock::new();

fn read_file_buffered_smb_safe(path: &Path) -> Result<Vec<u8>, ()> {
    let os_path = crate::cache::normalize_os_path(path);
    let mut file = File::open(&os_path).map_err(|_| ())?;
    let meta_len = file.metadata().map(|m| m.len() as usize).unwrap_or(0);
    if meta_len < 4 {
        return Err(());
    }
    let mut data = Vec::with_capacity(meta_len);
    let mut chunk = vec![0u8; 4 * 1024 * 1024];
    loop {
        let n = file.read(&mut chunk).map_err(|_| ())?;
        if n == 0 {
            break;
        }
        data.extend_from_slice(&chunk[..n]);
    }
    Ok(data)
}

struct TranscodedPayload {
    meta_bytes: Vec<u8>,
    objects: Vec<CompactObject>,
    verts: Vec<f32>,
    wkb_blobs: Vec<u8>,
    meas: Vec<f32>,
}

fn transcode_bytes_extract(data: &[u8]) -> Result<TranscodedPayload, ()> {
    if data.len() < 4 || data[0..4] != STREAM_MAGIC {
        return Err(());
    }

    let mut r = QpDataReader::new(data);
    r.pos = 4;

    // 1. First line: "Data file version N"
    let first_line = r.read_block_utf()?;
    if !first_line.starts_with("Data file version") {
        return Err(());
    }

    // 2. Server string (JSON ServerBuilderWrapper or legacy "Image path: ...")
    let server_str = r.read_nullable_string()?.ok_or(())?;
    if server_str.starts_with("Image path: ") {
        // Legacy pre-v0.3 file: fall back to Java URI resolver
        return Err(());
    }
    let wrapper_val: serde_json::Value = serde_json::from_str(&server_str).map_err(|_| ())?;
    let server_builder_json = match wrapper_val.get("server") {
        Some(v) if !v.is_null() => Some(serde_json::to_string(v).map_err(|_| ())?),
        _ => None,
    };

    let mut image_type = "UNSET".to_string();
    let mut stains_json: Option<String> = None;
    let mut workflow_b64: Option<String> = None;
    let mut props_b64: Option<String> = None;
    let mut saw_hierarchy = false;

    // 3. Top-level object loop until "EOF"
    while r.pos < data.len() {
        let tag = r.next_object_tag()?;
        match tag {
            TC_NULL => continue,
            TC_STRING => {
                let s = r.read_utf_raw()?;
                let si = r.intern_string_slot(s.clone());
                r.assign_handle(HandleEntry::String(si));
                if s == "EOF" {
                    break;
                }
                return Err(());
            }
            TC_REFERENCE => {
                let h = r.read_u32_raw()?;
                match r.get_handle(h)? {
                    HandleEntry::String(si) if r.strings[si as usize] == "EOF" => break,
                    _ => return Err(()),
                }
            }
            TC_ENUM => {
                let cd_idx = r.read_class_desc()?.ok_or(())?;
                let cname = r.class_descs[cd_idx as usize].name.clone();
                let h = r.assign_handle(HandleEntry::InProgress);
                let constant = r.read_string_field_type()?;
                let cn_idx = r.intern_string_slot(cname.clone());
                let cv_idx = r.intern_string_slot(constant.clone());
                r.set_handle(h, HandleEntry::Enum(cn_idx, cv_idx))?;
                if cname == "qupath.lib.images.ImageData$ImageType" {
                    image_type = constant;
                } else {
                    return Err(());
                }
            }
            TC_OBJECT => {
                let cd_idx = r.read_class_desc()?.ok_or(())?;
                let cname = r.class_descs[cd_idx as usize].name.clone();
                match cname.as_str() {
                    "java.util.Locale" => {
                        let _ = r.read_jval_object_body(cd_idx, 0)?;
                    }
                    "qupath.lib.color.ColorDeconvolutionStains" => {
                        r.assign_handle(HandleEntry::Consumed);
                        let ver = r.read_block_i32()?;
                        if ver != 1 {
                            return Err(());
                        }
                        let arg_opt = r.read_nullable_string()?;
                        r.expect_end_block_data()?;
                        if let Some(arg) = arg_opt {
                            stains_json = Some(parse_stains_arg_to_json(&arg)?);
                        }
                    }
                    "qupath.lib.plugins.workflow.Workflow" => {
                        let wf_val = r.read_jval_object_body(cd_idx, 0)?;
                        let wf_bytes = serialize_jval_standalone(&wf_val);
                        workflow_b64 = Some(base64_encode(&wf_bytes));
                    }
                    "qupath.lib.objects.hierarchy.PathObjectHierarchy" => {
                        if saw_hierarchy {
                            return Err(());
                        }
                        r.assign_handle(HandleEntry::Consumed);
                        let fields = r.class_descs[cd_idx as usize].fields.clone();
                        for f in &fields {
                            match f.name.as_str() {
                                "rootObject" => {
                                    r.read_path_object(-1, 0)?;
                                }
                                "tmaGrid" => {
                                    // Non-null TMAGrid -> seamless Java fallback
                                    let t = r.next_object_tag()?;
                                    if t != TC_NULL {
                                        return Err(());
                                    }
                                }
                                _ => return Err(()),
                            }
                        }
                        saw_hierarchy = true;
                    }
                    "java.util.HashMap" | "java.util.LinkedHashMap" => {
                        let props_val = r.read_jval_object_body(cd_idx, 0)?;
                        let props_bytes = serialize_jval_standalone(&props_val);
                        props_b64 = Some(base64_encode(&props_bytes));
                    }
                    _ => return Err(()),
                }
            }
            _ => return Err(()),
        }
    }

    if !saw_hierarchy || r.objects.is_empty() {
        return Err(());
    }

    // Free large deserialization tables (millions of Java handle entries, class descs, strings)
    // BEFORE allocating the output vertex/measurement buffers to minimize peak native RAM!
    r.handles = Vec::new();
    r.strings = Vec::new();
    r.class_descs = Vec::new();

    // 4. Parallel Rayon decoding of all deferred big-endian vertex arrays (85%+ of file bytes!)
    let mut verts = vec![0.0f32; r.total_verts_f32];
    let vert_jobs = std::mem::take(&mut r.vert_jobs);
    let computed_stats: Vec<(u32, (f32, f32, f32, f32, f32, f32, f32, f32))> = if !vert_jobs.is_empty() {
        let n_chunks = (rayon::current_num_threads() * 4).min(vert_jobs.len()).max(1);
        let chunk_jobs = vert_jobs.len().div_ceil(n_chunks);
        let mut slice_ranges: Vec<(usize, usize, &mut [f32])> = Vec::with_capacity(n_chunks);
        let mut rem_slice = verts.as_mut_slice();
        let mut cursor_f32 = 0usize;
        let mut j_start = 0usize;
        while j_start < vert_jobs.len() {
            let j_end = (j_start + chunk_jobs).min(vert_jobs.len());
            let last_job = &vert_jobs[j_end - 1];
            let chunk_end_f32 = last_job.dst_off + last_job.dst_len;
            let len_f32 = chunk_end_f32 - cursor_f32;
            let (head, tail) = rem_slice.split_at_mut(len_f32);
            slice_ranges.push((j_start, j_end, head));
            rem_slice = tail;
            cursor_f32 = chunk_end_f32;
            j_start = j_end;
        }

        slice_ranges
            .into_par_iter()
            .flat_map_iter(|(js, je, dst_chunk)| {
                let base_f32 = vert_jobs[js].dst_off;
                let mut local_stats = Vec::new();
                for job in &vert_jobs[js..je] {
                    let local_off = job.dst_off - base_f32;
                    let out = &mut dst_chunk[local_off..local_off + job.dst_len];
                    match job.kind {
                        VertJobKind::InterleavedXY { x_off, y_off, n_pts } => {
                            let xb = &data[x_off..x_off + n_pts * 4];
                            let yb = &data[y_off..y_off + n_pts * 4];
                            for i in 0..n_pts {
                                let k = i * 4;
                                out[i * 2] = f32::from_bits(u32::from_be_bytes([
                                    xb[k], xb[k + 1], xb[k + 2], xb[k + 3],
                                ]));
                                out[i * 2 + 1] = f32::from_bits(u32::from_be_bytes([
                                    yb[k], yb[k + 1], yb[k + 2], yb[k + 3],
                                ]));
                            }
                        }
                        VertJobKind::Inline4(vals) => {
                            out.copy_from_slice(&vals);
                        }
                    }
                    if job.stats_obj_idx != u32::MAX {
                        let st = match job.stats_roi_kind {
                            ROI_POINTS => compute_points_stats(out),
                            ROI_POLYLINE => compute_polyline_stats(out),
                            _ => compute_polygon_stats(out),
                        };
                        local_stats.push((job.stats_obj_idx, st));
                    }
                }
                local_stats
            })
            .collect()
    } else {
        Vec::new()
    };
    drop(vert_jobs);

    for (obj_idx, (min_x, min_y, max_x, max_y, cx, cy, area, perim)) in computed_stats {
        let o = &mut r.objects[obj_idx as usize];
        o.min_x = min_x;
        o.min_y = min_y;
        o.max_x = max_x;
        o.max_y = max_y;
        o.centroid_x = cx;
        o.centroid_y = cy;
        o.area = area;
        o.perimeter = perim;
    }

    // 5. Parallel Rayon decoding of all deferred big-endian measurement arrays!
    let mut meas = vec![0.0f32; r.total_meas_f32];
    // Apply any inline DefaultMeasurementList patches first
    for (dst_off, vals) in std::mem::take(&mut r.meas_inline_patches) {
        meas[dst_off..dst_off + vals.len()].copy_from_slice(&vals);
    }
    let meas_jobs = std::mem::take(&mut r.meas_jobs);
    if !meas_jobs.is_empty() {
        // Notice DefaultMeasurementList inline patches may interleave between MeasJob ranges;
        // split `meas` at exact job chunk boundaries using job dst_off/count!
        let n_chunks = (rayon::current_num_threads() * 4).min(meas_jobs.len()).max(1);
        let chunk_jobs = meas_jobs.len().div_ceil(n_chunks);
        let mut slice_ranges: Vec<(usize, usize, usize, &mut [f32])> = Vec::with_capacity(n_chunks);
        let mut rem_slice = meas.as_mut_slice();
        let mut cursor_f32 = 0usize;
        let mut j_start = 0usize;
        while j_start < meas_jobs.len() {
            let j_end = (j_start + chunk_jobs).min(meas_jobs.len());
            let first_off = meas_jobs[j_start].dst_off;
            if first_off > cursor_f32 {
                let (_, tail) = rem_slice.split_at_mut(first_off - cursor_f32);
                rem_slice = tail;
                cursor_f32 = first_off;
            }
            let last_job = &meas_jobs[j_end - 1];
            let chunk_end = last_job.dst_off + last_job.count;
            let len_f32 = chunk_end - cursor_f32;
            let (head, tail) = rem_slice.split_at_mut(len_f32);
            slice_ranges.push((j_start, j_end, cursor_f32, head));
            rem_slice = tail;
            cursor_f32 = chunk_end;
            j_start = j_end;
        }

        slice_ranges.into_par_iter().for_each(|(js, je, base_f32, dst_chunk)| {
            for job in &meas_jobs[js..je] {
                let local_off = job.dst_off - base_f32;
                let out = &mut dst_chunk[local_off..local_off + job.count];
                if job.is_f64 {
                    let src = &data[job.src_off..job.src_off + job.count * 8];
                    for i in 0..job.count {
                        let k = i * 8;
                        let v = f64::from_bits(u64::from_be_bytes([
                            src[k], src[k + 1], src[k + 2], src[k + 3],
                            src[k + 4], src[k + 5], src[k + 6], src[k + 7],
                        ]));
                        out[i] = v as f32;
                    }
                } else {
                    let src = &data[job.src_off..job.src_off + job.count * 4];
                    for i in 0..job.count {
                        let k = i * 4;
                        out[i] = f32::from_bits(u32::from_be_bytes([
                            src[k], src[k + 1], src[k + 2], src[k + 3],
                        ]));
                    }
                }
            }
        });
    }
    drop(meas_jobs);

    // 6. Build MetaJson & return owned payload so caller can drop raw `.qpdata` bytes before disk write!
    let meta = MetaJsonOut {
        imageType: image_type,
        serverBuilderJson: server_builder_json,
        stainsJson: stains_json,
        workflowJson: workflow_b64,
        properties: serde_json::Map::new(),
        serializedPropertiesBase64: props_b64,
        classes: r.classes,
        measSchemas: r.meas_schemas,
        names: r.names,
        metadatas: r.metadatas,
    };
    let meta_bytes = serde_json::to_vec(&meta).map_err(|_| ())?;
    Ok(TranscodedPayload {
        meta_bytes,
        objects: r.objects,
        verts,
        wkb_blobs: r.wkb_blobs,
        meas,
    })
}

#[allow(dead_code)]
pub(crate) fn transcode_bytes_to_qprust(
    data: &[u8],
    dst_qprust_path: &str,
    src_size: u64,
    src_mtime_ms: u64,
) -> Result<(), ()> {
    let payload = transcode_bytes_extract(data)?;
    let rc = write_store_file(
        dst_qprust_path,
        src_size,
        src_mtime_ms,
        &payload.meta_bytes,
        &payload.objects,
        &payload.verts,
        &payload.wkb_blobs,
        &payload.meas,
    );
    if rc == 0 { Ok(()) } else { Err(()) }
}

/// Public Rust helper to transcode a `.qpdata` file into a `.qprust` columnar store atomically.
pub fn transcode_qpdata_to_qprust(
    src_qpdata_path: &Path,
    dst_qprust_path: &Path,
    src_size: u64,
    src_mtime_ms: u64,
) -> Result<(), String> {
    crate::init_rayon_once();
    let dst_str = dst_qprust_path
        .to_str()
        .ok_or_else(|| "non-UTF-8 .qprust destination path".to_string())?;
    let _serial_guard = TRANSCODE_SERIAL_LOCK
        .get_or_init(|| parking_lot::Mutex::new(()))
        .lock();
    let payload = {
        let data = read_file_buffered_smb_safe(src_qpdata_path)
            .map_err(|_| format!("failed to read {}", src_qpdata_path.display()))?;
        transcode_bytes_extract(&data)
            .map_err(|_| format!("failed to transcode {}", src_qpdata_path.display()))?
    };
    let rc = write_store_file(
        dst_str,
        src_size,
        src_mtime_ms,
        &payload.meta_bytes,
        &payload.objects,
        &payload.verts,
        &payload.wkb_blobs,
        &payload.meas,
    );
    if rc == 0 {
        Ok(())
    } else {
        Err(format!("write_store_file failed with code {rc}"))
    }
}

/// Directly transcode a QuPath `.qpdata` file into a `.qprust` columnar sidecar using SMB-safe
/// buffered sequential reading and Rayon parallel vertex/measurement decoding.
///
/// Returns `0` on success, non-zero if the `.qpdata` contains any unsupported class/token or fails I/O
/// (guaranteed atomic — never leaves a partial `.qprust` file on failure).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_transcode_qpdata_to_qprust(
    src_qpdata_path: *const c_char,
    dst_qprust_path: *const c_char,
    src_size: u64,
    src_mtime_ms: u64,
) -> i32 {
    crate::init_rayon_once();
    let Some(src_str) = (unsafe { cstr_to_str(src_qpdata_path) }) else {
        return -1;
    };
    let Some(dst_str) = (unsafe { cstr_to_str(dst_qprust_path) }) else {
        return -2;
    };
    // Serialize heavy `.qpdata` transcodes so at most one multi-GB file is resident in RAM/SMB at a time.
    let _serial_guard = TRANSCODE_SERIAL_LOCK
        .get_or_init(|| parking_lot::Mutex::new(()))
        .lock();
    let payload = {
        let Ok(data) = read_file_buffered_smb_safe(Path::new(src_str)) else {
            return -3;
        };
        let Ok(p) = transcode_bytes_extract(&data) else {
            return -4;
        };
        // `data` drops here BEFORE allocating BufWriter and writing `.qprust` to disk!
        p
    };
    let rc = write_store_file(
        dst_str,
        src_size,
        src_mtime_ms,
        &payload.meta_bytes,
        &payload.objects,
        &payload.verts,
        &payload.wkb_blobs,
        &payload.meas,
    );
    if rc == 0 { 0 } else { -4 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_and_mutf8_and_uuid_roundtrip() {
        for sample in [&b""[..], b"a", b"ab", b"abc", b"Hello, QuPath-Rust! \x00\xFF"] {
            let enc = base64_encode(sample);
            let dec = base64_decode(&enc).unwrap();
            assert_eq!(dec, sample);
        }

        let text = "Nucleus: Area µm² (α+β) \u{0000} 🧪";
        let mut enc = Vec::new();
        encode_mutf8(text, &mut enc);
        let dec = decode_mutf8(&enc).unwrap();
        assert_eq!(dec, text);

        let hi = 0x550e_8400_e29b_41d4u64;
        let lo = 0xa716_4466_5544_0000u64;
        let mut buf = [0u8; 36];
        format_uuid_into(hi, lo, &mut buf);
        assert_eq!(&buf, b"550e8400-e29b-41d4-a716-446655440000");
        assert_eq!(parse_uuid_bytes(&buf), Some((hi, lo)));
    }

    #[test]
    fn stains_arg_parser_computes_orthogonal_residual() {
        let arg = r#"{"Name" : "H&E default", "Stain 1" : "Hematoxylin", "Values 1" : "0.65 0.70 0.29", "Stain 2" : "Eosin", "Values 2" : "0.2159 0.8012 0.5581", "Background" : " 255 255 255"}"#;
        let json_str = parse_stains_arg_to_json(arg).unwrap();
        let v: serde_json::Value = serde_json::from_str(&json_str).unwrap();
        assert_eq!(v["name"], "H&E default");
        assert_eq!(v["stain1"]["name"], "Hematoxylin");
        assert_eq!(v["stain2"]["name"], "Eosin");
        assert_eq!(v["stain3"]["name"], "Residual");
        assert_eq!(v["stain3"]["isResidual"], true);
        assert_eq!(v["maxRed"], 255.0);
    }

    #[test]
    fn malformed_stream_declines_cleanly_without_creating_output() {
        let dir = std::env::temp_dir();
        let dst = dir.join(format!("qupath_bad_transcode_{}.qprust", std::process::id()));
        let _ = std::fs::remove_file(&dst);
        let res = transcode_bytes_to_qprust(b"NOT_A_JAVA_STREAM", dst.to_str().unwrap(), 17, 1);
        assert!(res.is_err());
        assert!(!dst.exists(), "failed transcode must never leave partial output file");
    }

    #[test]
    fn class_desc_cycle_guard_prevents_infinite_recursion() {
        let mut r = QpDataReader::new(&[]);
        r.class_descs.push(ParsedClassDesc {
            name: "CycleA".into(),
            serial_uid: 1,
            flags: 0,
            fields: Vec::new(),
            super_idx: Some(1),
        });
        r.class_descs.push(ParsedClassDesc {
            name: "CycleB".into(),
            serial_uid: 2,
            flags: 0,
            fields: Vec::new(),
            super_idx: Some(0),
        });
        let chain = r.class_chain(0);
        assert_eq!(chain.len(), 2);
        let desc = r.to_jclass_desc(0);
        assert_eq!(desc.name, "CycleA");
        let sup = desc.super_desc.expect("should include CycleB once");
        assert_eq!(sup.name, "CycleB");
        assert!(sup.super_desc.is_none(), "cycle back to CycleA must terminate");
    }
}
