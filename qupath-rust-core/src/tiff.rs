// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! Lock-free, parallel BigTIFF / Classic TIFF / OME-TIFF / QPTIFF reader.
//!
//! Eliminates Bio-Formats' synchronized reader pool and Java byte-copying overhead
//! by using OS positional I/O (`pread` / `seek_read`) + Rayon parallel tile decoding.

use flate2::read::ZlibDecoder;
use parking_lot::RwLock;
use quick_xml::events::Event;
use quick_xml::Reader;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::os::raw::c_char;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use crate::{cstr_to_str, string_to_c};

// TIFF Tag IDs
const TAG_NEW_SUBFILE_TYPE: u16 = 254;
const TAG_IMAGE_WIDTH: u16 = 256;
const TAG_IMAGE_LENGTH: u16 = 257;
const TAG_BITS_PER_SAMPLE: u16 = 258;
const TAG_COMPRESSION: u16 = 259;
const TAG_PHOTOMETRIC: u16 = 262;
const TAG_IMAGE_DESCRIPTION: u16 = 270;
const TAG_STRIP_OFFSETS: u16 = 273;
const TAG_SAMPLES_PER_PIXEL: u16 = 277;
const TAG_ROWS_PER_STRIP: u16 = 278;
const TAG_STRIP_BYTE_COUNTS: u16 = 279;
const TAG_X_RESOLUTION: u16 = 282;
const TAG_Y_RESOLUTION: u16 = 283;
const TAG_PLANAR_CONFIG: u16 = 284;
const TAG_RESOLUTION_UNIT: u16 = 296;
const TAG_PREDICTOR: u16 = 317;
const TAG_TILE_WIDTH: u16 = 322;
const TAG_TILE_LENGTH: u16 = 323;
const TAG_TILE_OFFSETS: u16 = 324;
const TAG_TILE_BYTE_COUNTS: u16 = 325;
const TAG_SUB_IFDS: u16 = 330;
const TAG_SAMPLE_FORMAT: u16 = 339;
const TAG_JPEG_TABLES: u16 = 347;

// PixelType codes matching QuPath's PixelType enum
pub const PIXEL_UINT8: u32 = 0;
pub const PIXEL_INT8: u32 = 1;
pub const PIXEL_UINT16: u32 = 2;
pub const PIXEL_INT16: u32 = 3;
pub const PIXEL_UINT32: u32 = 4;
pub const PIXEL_INT32: u32 = 5;
pub const PIXEL_FLOAT32: u32 = 6;
pub const PIXEL_FLOAT64: u32 = 7;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Endian {
    Little,
    Big,
}

#[derive(Clone, Debug)]
struct Ifd {
    width: u32,
    height: u32,
    bits_per_sample: u16,
    samples_per_pixel: u16,
    sample_format: u16, // 1=uint, 2=int, 3=float
    compression: u16,
    photometric: u16,
    planar_config: u16, // 1=chunky, 2=planar
    predictor: u16,
    subfile_type: u32,
    is_tiled: bool,
    tile_width: u32,
    tile_height: u32,
    rows_per_strip: u32,
    offsets: Vec<u64>,
    byte_counts: Vec<u64>,
    sub_ifds: Vec<Ifd>,
    jpeg_tables: Option<Vec<u8>>,
    description: Option<String>,
    x_res: Option<f64>,
    y_res: Option<f64>,
    res_unit: u16,
}

#[derive(Clone, Debug, Serialize)]
pub struct ChannelMeta {
    pub name: String,
    pub color: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct LevelMeta {
    pub width: u32,
    pub height: u32,
    pub tile_width: u32,
    pub tile_height: u32,
    pub downsample: f64,
}

#[derive(Clone, Debug, Serialize)]
pub struct TiffMetaJson {
    pub width: u32,
    pub height: u32,
    pub size_c: u32,
    pub size_z: u32,
    pub size_t: u32,
    pub pixel_type: String,
    pub pixel_type_code: u32,
    pub bytes_per_sample: u32,
    pub is_rgb: bool,
    pub tile_width: u32,
    pub tile_height: u32,
    pub pixel_width_microns: Option<f64>,
    pub pixel_height_microns: Option<f64>,
    pub z_spacing_microns: Option<f64>,
    pub channels: Vec<ChannelMeta>,
    pub levels: Vec<LevelMeta>,
    pub format: String,
}

/// Maps (level, z, t, c) -> Ifd
struct PyramidLevel {
    meta: LevelMeta,
    /// Indexed as plane_index(z, t, c) -> Ifd (for planar-per-IFD images) or plane_index(z, t, 0) for interleaved RGB
    planes: Vec<Ifd>,
    channels_per_ifd: u32,
}

pub struct TiffHandle {
    path: String,
    series: usize,
    mtime_nanos: u128,
    file: File,
    file_len: u64,
    endian: Endian,
    meta: TiffMetaJson,
    levels: Vec<PyramidLevel>,
    dim_order: String,
}

// Cross-platform lock-free positional read
#[cfg(unix)]
fn read_at_exact(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::unix::fs::FileExt;
    while !buf.is_empty() {
        let n = file.read_at(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in TIFF read_at",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[cfg(windows)]
fn read_at_exact(file: &File, mut offset: u64, mut buf: &mut [u8]) -> std::io::Result<()> {
    use std::os::windows::fs::FileExt;
    while !buf.is_empty() {
        let n = file.seek_read(buf, offset)?;
        if n == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "unexpected EOF in TIFF seek_read",
            ));
        }
        offset += n as u64;
        buf = &mut buf[n..];
    }
    Ok(())
}

#[inline]
fn r_u16(b: &[u8], e: Endian) -> u16 {
    let a = [b[0], b[1]];
    match e {
        Endian::Little => u16::from_le_bytes(a),
        Endian::Big => u16::from_be_bytes(a),
    }
}

#[inline]
fn r_u32(b: &[u8], e: Endian) -> u32 {
    let a = [b[0], b[1], b[2], b[3]];
    match e {
        Endian::Little => u32::from_le_bytes(a),
        Endian::Big => u32::from_be_bytes(a),
    }
}

#[inline]
fn r_u64(b: &[u8], e: Endian) -> u64 {
    let a = [b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]];
    match e {
        Endian::Little => u64::from_le_bytes(a),
        Endian::Big => u64::from_be_bytes(a),
    }
}

fn type_size(ty: u16) -> Option<u64> {
    match ty {
        1 | 2 | 6 | 7 => Some(1), // BYTE, ASCII, SBYTE, UNDEFINED
        3 | 8 => Some(2),         // SHORT, SSHORT
        4 | 9 | 11 | 13 => Some(4), // LONG, SLONG, FLOAT, IFD
        5 | 10 | 12 | 16 | 17 | 18 => Some(8), // RATIONAL, SRATIONAL, DOUBLE, LONG8, SLONG8, IFD8
        _ => None,
    }
}

fn read_tag_bytes(
    file: &File,
    file_len: u64,
    endian: Endian,
    bigtiff: bool,
    ty: u16,
    count: u64,
    val_field: &[u8],
) -> Result<Vec<u8>, String> {
    let elem = type_size(ty).ok_or_else(|| format!("unknown TIFF type {ty}"))?;
    let total = elem.checked_mul(count).ok_or("tag size overflow")?;
    let inline_max = if bigtiff { 8 } else { 4 };
    if total <= inline_max {
        Ok(val_field[..total as usize].to_vec())
    } else {
        let off = if bigtiff {
            r_u64(val_field, endian)
        } else {
            r_u32(val_field, endian) as u64
        };
        if off.saturating_add(total) > file_len {
            return Err(format!("TIFF tag out of bounds: off={off} total={total} len={file_len}"));
        }
        let mut buf = vec![0u8; total as usize];
        read_at_exact(file, off, &mut buf).map_err(|e| e.to_string())?;
        Ok(buf)
    }
}

fn parse_u64_vec(bytes: &[u8], ty: u16, count: u64, endian: Endian) -> Vec<u64> {
    let n = count as usize;
    let mut out = Vec::with_capacity(n);
    match ty {
        1 => {
            for i in 0..n {
                out.push(bytes[i] as u64);
            }
        }
        3 => {
            for i in 0..n {
                out.push(r_u16(&bytes[i * 2..], endian) as u64);
            }
        }
        4 | 13 => {
            for i in 0..n {
                out.push(r_u32(&bytes[i * 4..], endian) as u64);
            }
        }
        16 | 18 => {
            for i in 0..n {
                out.push(r_u64(&bytes[i * 8..], endian));
            }
        }
        _ => {}
    }
    out
}

fn parse_rational(bytes: &[u8], endian: Endian) -> Option<f64> {
    if bytes.len() < 8 {
        return None;
    }
    let num = r_u32(&bytes[0..4], endian) as f64;
    let den = r_u32(&bytes[4..8], endian) as f64;
    if den != 0.0 { Some(num / den) } else { None }
}

fn parse_ifd(
    file: &File,
    file_len: u64,
    endian: Endian,
    bigtiff: bool,
    offset: u64,
    parse_subifds: bool,
    parse_description: bool,
) -> Result<(Ifd, u64), String> {
    let (n_entries, entries_off, entry_size) = if bigtiff {
        let mut hdr = [0u8; 8];
        read_at_exact(file, offset, &mut hdr).map_err(|e| e.to_string())?;
        (r_u64(&hdr, endian), offset + 8, 20u64)
    } else {
        let mut hdr = [0u8; 2];
        read_at_exact(file, offset, &mut hdr).map_err(|e| e.to_string())?;
        (r_u16(&hdr, endian) as u64, offset + 2, 12u64)
    };

    if n_entries > 4096 {
        return Err(format!("Implausible IFD entry count: {n_entries}"));
    }
    let next_ptr_size = if bigtiff { 8u64 } else { 4u64 };
    let block_len = (n_entries * entry_size + next_ptr_size) as usize;
    let mut block = vec![0u8; block_len];
    read_at_exact(file, entries_off, &mut block).map_err(|e| e.to_string())?;

    let mut ifd = Ifd {
        width: 0,
        height: 0,
        bits_per_sample: 8,
        samples_per_pixel: 1,
        sample_format: 1,
        compression: 1,
        photometric: 1,
        planar_config: 1,
        predictor: 1,
        subfile_type: 0,
        is_tiled: false,
        tile_width: 0,
        tile_height: 0,
        rows_per_strip: 0,
        offsets: Vec::new(),
        byte_counts: Vec::new(),
        sub_ifds: Vec::new(),
        jpeg_tables: None,
        description: None,
        x_res: None,
        y_res: None,
        res_unit: 0,
    };

    let mut sub_ifd_offsets = Vec::new();
    let mut strip_offsets = Vec::new();
    let mut strip_counts = Vec::new();
    let mut tile_offsets = Vec::new();
    let mut tile_counts = Vec::new();

    for i in 0..(n_entries as usize) {
        let e = &block[i * (entry_size as usize)..(i + 1) * (entry_size as usize)];
        let tag = r_u16(&e[0..2], endian);
        let ty = r_u16(&e[2..4], endian);
        let (count, val_field) = if bigtiff {
            (r_u64(&e[4..12], endian), &e[12..20])
        } else {
            (r_u32(&e[4..8], endian) as u64, &e[8..12])
        };

        let need_tag = matches!(
            tag,
            TAG_NEW_SUBFILE_TYPE
                | TAG_IMAGE_WIDTH
                | TAG_IMAGE_LENGTH
                | TAG_BITS_PER_SAMPLE
                | TAG_COMPRESSION
                | TAG_PHOTOMETRIC
                | TAG_STRIP_OFFSETS
                | TAG_SAMPLES_PER_PIXEL
                | TAG_ROWS_PER_STRIP
                | TAG_STRIP_BYTE_COUNTS
                | TAG_X_RESOLUTION
                | TAG_Y_RESOLUTION
                | TAG_PLANAR_CONFIG
                | TAG_RESOLUTION_UNIT
                | TAG_PREDICTOR
                | TAG_TILE_WIDTH
                | TAG_TILE_LENGTH
                | TAG_TILE_OFFSETS
                | TAG_TILE_BYTE_COUNTS
                | TAG_SAMPLE_FORMAT
                | TAG_JPEG_TABLES
        ) || (tag == TAG_SUB_IFDS && parse_subifds)
            || (tag == TAG_IMAGE_DESCRIPTION && parse_description);

        if !need_tag {
            continue;
        }

        let raw = read_tag_bytes(file, file_len, endian, bigtiff, ty, count, val_field)?;
        match tag {
            TAG_NEW_SUBFILE_TYPE => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.subfile_type = v as u32;
                }
            }
            TAG_IMAGE_WIDTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.width = v as u32;
                }
            }
            TAG_IMAGE_LENGTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.height = v as u32;
                }
            }
            TAG_BITS_PER_SAMPLE => {
                let vals = parse_u64_vec(&raw, ty, count, endian);
                if let Some(&v) = vals.first() {
                    ifd.bits_per_sample = v as u16;
                }
            }
            TAG_COMPRESSION => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.compression = v as u16;
                }
            }
            TAG_PHOTOMETRIC => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.photometric = v as u16;
                }
            }
            TAG_SAMPLES_PER_PIXEL => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.samples_per_pixel = v as u16;
                }
            }
            TAG_ROWS_PER_STRIP => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.rows_per_strip = v as u32;
                }
            }
            TAG_PLANAR_CONFIG => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.planar_config = v as u16;
                }
            }
            TAG_PREDICTOR => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.predictor = v as u16;
                }
            }
            TAG_SAMPLE_FORMAT => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.sample_format = v as u16;
                }
            }
            TAG_TILE_WIDTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.tile_width = v as u32;
                }
            }
            TAG_TILE_LENGTH => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.tile_height = v as u32;
                }
            }
            TAG_TILE_OFFSETS => tile_offsets = parse_u64_vec(&raw, ty, count, endian),
            TAG_TILE_BYTE_COUNTS => tile_counts = parse_u64_vec(&raw, ty, count, endian),
            TAG_STRIP_OFFSETS => strip_offsets = parse_u64_vec(&raw, ty, count, endian),
            TAG_STRIP_BYTE_COUNTS => strip_counts = parse_u64_vec(&raw, ty, count, endian),
            TAG_SUB_IFDS => sub_ifd_offsets = parse_u64_vec(&raw, ty, count, endian),
            TAG_JPEG_TABLES => ifd.jpeg_tables = Some(raw),
            TAG_X_RESOLUTION => ifd.x_res = parse_rational(&raw, endian),
            TAG_Y_RESOLUTION => ifd.y_res = parse_rational(&raw, endian),
            TAG_RESOLUTION_UNIT => {
                if let Some(&v) = parse_u64_vec(&raw, ty, count, endian).first() {
                    ifd.res_unit = v as u16;
                }
            }
            TAG_IMAGE_DESCRIPTION => {
                let s = String::from_utf8_lossy(&raw)
                    .trim_end_matches('\0')
                    .to_string();
                ifd.description = Some(s);
            }
            _ => {}
        }
    }

    if !tile_offsets.is_empty() && ifd.tile_width > 0 && ifd.tile_height > 0 {
        ifd.is_tiled = true;
        ifd.offsets = tile_offsets;
        ifd.byte_counts = tile_counts;
    } else {
        ifd.is_tiled = false;
        ifd.offsets = strip_offsets;
        ifd.byte_counts = strip_counts;
        if ifd.rows_per_strip == 0 {
            ifd.rows_per_strip = ifd.height;
        }
        if ifd.tile_width == 0 {
            ifd.tile_width = ifd.width.min(512);
        }
        if ifd.tile_height == 0 {
            ifd.tile_height = ifd.height.min(512);
        }
    }

    if parse_subifds && !sub_ifd_offsets.is_empty() {
        let mut seen: Vec<u64> = Vec::with_capacity(sub_ifd_offsets.len() * 2);
        for sub_off in sub_ifd_offsets {
            // SubIFD pointer can be a chain or individual pointers; deduplicate if both are present
            let mut cur = sub_off;
            while cur != 0 && !seen.contains(&cur) {
                seen.push(cur);
                let (sub, next) = parse_ifd(file, file_len, endian, bigtiff, cur, false, false)?;
                ifd.sub_ifds.push(sub);
                cur = next;
            }
        }
    }

    let next_slice = &block[(n_entries * entry_size) as usize..];
    let next_ifd = if bigtiff {
        r_u64(next_slice, endian)
    } else {
        r_u32(next_slice, endian) as u64
    };

    Ok((ifd, next_ifd))
}

#[derive(Default, Debug)]
struct OmeSeriesMeta {
    size_x: u32,
    size_y: u32,
    size_z: u32,
    size_c: u32,
    size_t: u32,
    dim_order: String,
    pixel_type: String,
    phys_x: Option<f64>,
    phys_y: Option<f64>,
    phys_z: Option<f64>,
    channels: Vec<ChannelMeta>,
    tiff_data_first_ifd: Option<usize>,
    tiff_data_count: usize,
}

fn unit_to_microns(val: f64, unit: &str) -> f64 {
    match unit {
        "nm" => val * 1e-3,
        "mm" => val * 1e3,
        "cm" => val * 1e4,
        "m" => val * 1e6,
        _ => val, // µm / um default
    }
}

fn ome_color_to_qupath_rgb(ome_color: i32) -> i32 {
    // OME-XML Color is packed RGBA signed int32: (R << 24) | (G << 16) | (B << 8) | A
    // QuPath ColorTools.packRGB is (0xFF << 24) | (R << 16) | (G << 8) | B
    let u = ome_color as u32;
    let r = (u >> 24) & 0xFF;
    let g = (u >> 16) & 0xFF;
    let b = (u >> 8) & 0xFF;
    ((0xFFu32 << 24) | (r << 16) | (g << 8) | b) as i32
}

fn default_channel_color(c: usize) -> i32 {
    const PALETTE: [u32; 8] = [
        0xFF0000FF, // Blue (DAPI)
        0xFFFF0000, // Red
        0xFF00FF00, // Green
        0xFFFFFF00, // Yellow
        0xFF00FFFF, // Cyan
        0xFFFF00FF, // Magenta
        0xFFFF8000, // Orange
        0xFFFFFFFF, // White
    ];
    PALETTE[c % PALETTE.len()] as i32
}

fn parse_ome_xml(xml: &str, target_series: usize) -> Option<OmeSeriesMeta> {
    if !xml.contains("<OME") && !xml.contains(":OME") {
        return None;
    }
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut current_series: isize = -1;
    let mut in_target = false;
    let mut meta = OmeSeriesMeta::default();
    let mut found = false;

    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) | Ok(Event::Empty(ref e)) => {
                let local = e.local_name();
                let name = local.as_ref();
                if name == b"Image" {
                    current_series += 1;
                    in_target = current_series as usize == target_series;
                    if in_target {
                        found = true;
                    }
                } else if in_target && name == b"Pixels" {
                    let mut px_unit = "µm".to_string();
                    let mut py_unit = "µm".to_string();
                    let mut pz_unit = "µm".to_string();
                    let mut px_raw = None;
                    let mut py_raw = None;
                    let mut pz_raw = None;
                    for attr in e.attributes().flatten() {
                        let k = attr.key.local_name();
                        let v = attr.unescape_value().unwrap_or_default();
                        match k.as_ref() {
                            b"SizeX" => meta.size_x = v.parse().unwrap_or(0),
                            b"SizeY" => meta.size_y = v.parse().unwrap_or(0),
                            b"SizeZ" => meta.size_z = v.parse().unwrap_or(1),
                            b"SizeC" => meta.size_c = v.parse().unwrap_or(1),
                            b"SizeT" => meta.size_t = v.parse().unwrap_or(1),
                            b"DimensionOrder" => meta.dim_order = v.to_string(),
                            b"Type" => meta.pixel_type = v.to_string(),
                            b"PhysicalSizeX" => px_raw = v.parse::<f64>().ok(),
                            b"PhysicalSizeY" => py_raw = v.parse::<f64>().ok(),
                            b"PhysicalSizeZ" => pz_raw = v.parse::<f64>().ok(),
                            b"PhysicalSizeXUnit" => px_unit = v.to_string(),
                            b"PhysicalSizeYUnit" => py_unit = v.to_string(),
                            b"PhysicalSizeZUnit" => pz_unit = v.to_string(),
                            _ => {}
                        }
                    }
                    meta.phys_x = px_raw.map(|x| unit_to_microns(x, &px_unit));
                    meta.phys_y = py_raw.map(|y| unit_to_microns(y, &py_unit));
                    meta.phys_z = pz_raw.map(|z| unit_to_microns(z, &pz_unit));
                } else if in_target && name == b"Channel" {
                    let idx = meta.channels.len();
                    let mut cname = format!("Channel {}", idx + 1);
                    let mut color = default_channel_color(idx);
                    for attr in e.attributes().flatten() {
                        let k = attr.key.local_name();
                        let v = attr.unescape_value().unwrap_or_default();
                        match k.as_ref() {
                            b"Name" if !v.is_empty() => cname = v.to_string(),
                            b"Color" => {
                                if let Ok(c) = v.parse::<i32>() {
                                    color = ome_color_to_qupath_rgb(c);
                                }
                            }
                            _ => {}
                        }
                    }
                    meta.channels.push(ChannelMeta { name: cname, color });
                } else if in_target && name == b"TiffData" {
                    let mut ifd_idx: Option<usize> = None;
                    let mut plane_count: usize = 1;
                    for attr in e.attributes().flatten() {
                        let k = attr.key.local_name();
                        let v = attr.unescape_value().unwrap_or_default();
                        match k.as_ref() {
                            b"IFD" => ifd_idx = v.parse().ok(),
                            b"PlaneCount" => plane_count = v.parse().unwrap_or(1),
                            _ => {}
                        }
                    }
                    if meta.tiff_data_first_ifd.is_none() {
                        meta.tiff_data_first_ifd = ifd_idx;
                    }
                    meta.tiff_data_count += plane_count;
                }
            }
            Ok(Event::End(ref e)) => {
                if e.local_name().as_ref() == b"Image" && in_target {
                    break;
                }
            }
            Ok(Event::Eof) => break,
            Err(_) => break,
            _ => {}
        }
        buf.clear();
    }

    if found && meta.size_x > 0 && meta.size_y > 0 {
        Some(meta)
    } else {
        None
    }
}

fn parse_qpi_channel(xml: &str, idx: usize) -> Option<ChannelMeta> {
    if !xml.contains("PerkinElmer-QPI-ImageDescription") {
        return None;
    }
    let mut reader = Reader::from_str(xml);
    reader.config_mut().trim_text(true);
    let mut buf = Vec::new();
    let mut depth = 0usize;
    let mut cur_tag: Option<&'static str> = None;
    let mut name: Option<String> = None;
    let mut color: Option<i32> = None;
    let mut image_type: Option<String> = None;
    loop {
        match reader.read_event_into(&mut buf) {
            Ok(Event::Start(ref e)) => {
                depth += 1;
                if depth == 2 {
                    match e.local_name().as_ref() {
                        b"Name" => cur_tag = Some("Name"),
                        b"Color" => cur_tag = Some("Color"),
                        b"ImageType" => cur_tag = Some("ImageType"),
                        _ => cur_tag = None,
                    }
                } else {
                    cur_tag = None;
                }
            }
            Ok(Event::Text(ref t)) => {
                if let Some(tag) = cur_tag {
                    let s = t.unescape().unwrap_or_default().trim().to_string();
                    match tag {
                        "Name" if !s.is_empty() && name.is_none() => name = Some(s),
                        "ImageType" if !s.is_empty() => image_type = Some(s),
                        "Color" if color.is_none() => {
                            let parts: Vec<u32> = s
                                .split(',')
                                .filter_map(|p| p.trim().parse::<u32>().ok())
                                .collect();
                            if parts.len() == 3 {
                                let r = parts[0].min(255);
                                let g = parts[1].min(255);
                                let b = parts[2].min(255);
                                color = Some(((0xFFu32 << 24) | (r << 16) | (g << 8) | b) as i32);
                            }
                        }
                        _ => {}
                    }
                }
            }
            Ok(Event::End(_)) => {
                depth = depth.saturating_sub(1);
                cur_tag = None;
            }
            Ok(Event::Eof) | Err(_) => break,
            _ => {}
        }
        buf.clear();
    }
    if let Some(ref it) = image_type {
        if it.eq_ignore_ascii_case("Thumbnail") || it.eq_ignore_ascii_case("Overview") || it.eq_ignore_ascii_case("Label") {
            return None;
        }
    }
    Some(ChannelMeta {
        name: name.unwrap_or_else(|| format!("Channel {}", idx + 1)),
        color: color.unwrap_or_else(|| default_channel_color(idx)),
    })
}

fn determine_pixel_type(ifd: &Ifd) -> Result<(String, u32, u32), String> {
    match (ifd.sample_format, ifd.bits_per_sample) {
        (1, 8) => Ok(("UINT8".into(), PIXEL_UINT8, 1)),
        (2, 8) => Ok(("INT8".into(), PIXEL_INT8, 1)),
        (1, 16) => Ok(("UINT16".into(), PIXEL_UINT16, 2)),
        (2, 16) => Ok(("INT16".into(), PIXEL_INT16, 2)),
        (1, 32) => Ok(("UINT32".into(), PIXEL_UINT32, 4)),
        (2, 32) => Ok(("INT32".into(), PIXEL_INT32, 4)),
        (3, 32) => Ok(("FLOAT32".into(), PIXEL_FLOAT32, 4)),
        (3, 64) => Ok(("FLOAT64".into(), PIXEL_FLOAT64, 8)),
        _ => Err(format!(
            "Unsupported TIFF sample format={} bits={}",
            ifd.sample_format, ifd.bits_per_sample
        )),
    }
}

fn is_supported_compression(comp: u16) -> bool {
    matches!(comp, 1 | 5 | 7 | 8 | 32946 | 32773 | 50000)
}

impl TiffHandle {
    pub fn open(path: &str, series: usize) -> Result<Self, String> {
        let file = File::open(path).map_err(|e| format!("open failed: {e}"))?;
        let file_meta = file.metadata().map_err(|e| e.to_string())?;
        let file_len = file_meta.len();
        let mtime_nanos = crate::cache::file_mtime_nanos(&file_meta);
        if file_len < 16 {
            return Err("File too small to be TIFF".into());
        }

        let mut hdr = [0u8; 16];
        read_at_exact(&file, 0, &mut hdr).map_err(|e| e.to_string())?;
        let endian = match &hdr[0..2] {
            b"II" => Endian::Little,
            b"MM" => Endian::Big,
            _ => return Err("Not a TIFF file (bad byte order)".into()),
        };
        let magic = r_u16(&hdr[2..4], endian);
        let (bigtiff, first_ifd) = match magic {
            42 => (false, r_u32(&hdr[4..8], endian) as u64),
            43 => {
                let off_size = r_u16(&hdr[4..6], endian);
                if off_size != 8 {
                    return Err(format!("Unsupported BigTIFF offset size {off_size}"));
                }
                (true, r_u64(&hdr[8..16], endian))
            }
            _ => return Err(format!("Not a TIFF file (magic {magic})")),
        };

        // Walk all top-level IFDs
        let mut ifds = Vec::new();
        let mut cur = first_ifd;
        let mut idx = 0usize;
        let mut is_qpi = false;
        while cur != 0 {
            if idx > 16384 {
                return Err("Too many IFDs".into());
            }
            // Parse ImageDescription on IFD 0, and on subsequent IFDs (up to 64) if PerkinElmer-QPI
            let parse_desc = idx == 0 || (is_qpi && idx < 64);
            let (ifd, next) = parse_ifd(&file, file_len, endian, bigtiff, cur, true, parse_desc)?;
            if idx == 0 {
                if let Some(ref d) = ifd.description {
                    if d.contains("PerkinElmer-QPI-ImageDescription") {
                        is_qpi = true;
                    }
                }
            }
            ifds.push(ifd);
            cur = next;
            idx += 1;
        }
        if ifds.is_empty() {
            return Err("TIFF has no IFDs".into());
        }

        let ome = ifds[0]
            .description
            .as_deref()
            .and_then(|d| parse_ome_xml(d, series));

        let (size_c, size_z, size_t, dim_order, phys_x, phys_y, phys_z, mut channels, format) =
            if let Some(ref o) = ome {
                (
                    o.size_c.max(1),
                    o.size_z.max(1),
                    o.size_t.max(1),
                    if o.dim_order.is_empty() {
                        "XYZCT".into()
                    } else {
                        o.dim_order.clone()
                    },
                    o.phys_x,
                    o.phys_y,
                    o.phys_z,
                    o.channels.clone(),
                    "OME-TIFF".to_string(),
                )
            } else {
                // Non-OME TIFF (e.g., plain pyramidal TIFF or PerkinElmer/Akoya QPI/QPTIFF)
                let base_w = ifds[0].width;
                let base_h = ifds[0].height;
                let base_bps = ifds[0].bits_per_sample;
                let base_sf = ifds[0].sample_format;
                let full_res_ifds: Vec<&Ifd> = ifds
                    .iter()
                    .filter(|i| {
                        i.width == base_w
                            && i.height == base_h
                            && i.bits_per_sample == base_bps
                            && i.sample_format == base_sf
                            && (i.subfile_type & 1) == 0
                    })
                    .collect();
                let sc = if ifds[0].samples_per_pixel > 1 {
                    ifds[0].samples_per_pixel as u32
                } else {
                    (full_res_ifds.len() as u32).max(1)
                };
                let mut qpi_channels = Vec::new();
                if is_qpi && ifds[0].samples_per_pixel == 1 {
                    for (ci, fi) in full_res_ifds.iter().enumerate() {
                        if let Some(ch) = fi.description.as_deref().and_then(|d| parse_qpi_channel(d, ci)) {
                            qpi_channels.push(ch);
                        }
                    }
                }
                let (px, py) = match (ifds[0].x_res, ifds[0].y_res, ifds[0].res_unit) {
                    (Some(xr), Some(yr), 3) if xr > 0.0 && yr > 0.0 => {
                        (Some(10000.0 / xr), Some(10000.0 / yr))
                    }
                    (Some(xr), Some(yr), 2) if xr > 0.0 && yr > 0.0 => {
                        (Some(25400.0 / xr), Some(25400.0 / yr))
                    }
                    _ => (None, None),
                };
                (
                    sc,
                    1,
                    1,
                    "XYZCT".into(),
                    px,
                    py,
                    None,
                    qpi_channels,
                    if is_qpi { "QPI-TIFF".to_string() } else { "TIFF".to_string() },
                )
            };

        let first_plane_ifd = ome
            .as_ref()
            .and_then(|o| o.tiff_data_first_ifd)
            .unwrap_or(0);
        if first_plane_ifd >= ifds.len() {
            return Err("Series IFD out of bounds".into());
        }

        let base = &ifds[first_plane_ifd];
        let base_w = base.width;
        let base_h = base.height;
        let (pixel_type_name, pixel_type_code, bytes_per_sample) = determine_pixel_type(base)?;

        // Verify codecs are supported across base plane
        if !is_supported_compression(base.compression) {
            return Err(format!("Unsupported TIFF compression {}", base.compression));
        }

        let is_rgb = base.samples_per_pixel == 3
            && (base.photometric == 2 || base.photometric == 6)
            && pixel_type_code == PIXEL_UINT8
            && size_c == 3;

        let channels_per_ifd = if base.samples_per_pixel as u32 == size_c && size_c > 1 {
            size_c
        } else {
            1
        };
        let planes_per_level = if channels_per_ifd > 1 {
            (size_z * size_t) as usize
        } else {
            (size_c * size_z * size_t) as usize
        };

        if first_plane_ifd + planes_per_level > ifds.len() {
            return Err(format!(
                "TIFF IFD count ({}) smaller than expected planes ({})",
                ifds.len(),
                planes_per_level
            ));
        }

        // Build pyramid levels
        let mut levels: Vec<PyramidLevel> = Vec::new();
        let level0_planes: Vec<Ifd> = ifds[first_plane_ifd..first_plane_ifd + planes_per_level].to_vec();
        levels.push(PyramidLevel {
            meta: LevelMeta {
                width: base_w,
                height: base_h,
                tile_width: base.tile_width,
                tile_height: base.tile_height,
                downsample: 1.0,
            },
            planes: level0_planes.clone(),
            channels_per_ifd,
        });

        // Case A: SubIFDs attached to each level-0 plane (Bio-Formats 6+ / OME-TIFF standard)
        let n_sub = level0_planes[0].sub_ifds.len();
        if n_sub > 0 && level0_planes.iter().all(|p| p.sub_ifds.len() == n_sub) {
            for s in 0..n_sub {
                let mut sub_planes = Vec::with_capacity(planes_per_level);
                let mut ok = true;
                let sw = level0_planes[0].sub_ifds[s].width;
                let sh = level0_planes[0].sub_ifds[s].height;
                for p in &level0_planes {
                    let si = &p.sub_ifds[s];
                    if si.width != sw || si.height != sh || !is_supported_compression(si.compression) {
                        ok = false;
                        break;
                    }
                    sub_planes.push(si.clone());
                }
                if ok && sw < base_w && sw > 0 && sh > 0 {
                    let ds = compute_clean_downsample(base_w, base_h, sw, sh);
                    levels.push(PyramidLevel {
                        meta: LevelMeta {
                            width: sw,
                            height: sh,
                            tile_width: sub_planes[0].tile_width,
                            tile_height: sub_planes[0].tile_height,
                            downsample: ds,
                        },
                        planes: sub_planes,
                        channels_per_ifd,
                    });
                }
            }
        } else if ifds.len() > first_plane_ifd + planes_per_level {
            // Case B: Flattened pyramid IFDs following level 0 (legacy OME-TIFF / Bio-Formats / QPTIFF)
            let mut pos = first_plane_ifd + planes_per_level;
            while pos + planes_per_level <= ifds.len() {
                let cand = &ifds[pos];
                // Skip thumbnails/labels that don't match aspect ratio or sample format
                let aspect_base = base_w as f64 / base_h as f64;
                let aspect_cand = cand.width as f64 / cand.height.max(1) as f64;
                let same_group = (0..planes_per_level).all(|k| {
                    let p = &ifds[pos + k];
                    p.width == cand.width
                        && p.height == cand.height
                        && p.bits_per_sample == base.bits_per_sample
                        && p.sample_format == base.sample_format
                        && is_supported_compression(p.compression)
                });
                if same_group
                    && cand.width < base_w
                    && cand.height < base_h
                    && (aspect_base - aspect_cand).abs() / aspect_base < 0.05
                {
                    let ds = compute_clean_downsample(base_w, base_h, cand.width, cand.height);
                    levels.push(PyramidLevel {
                        meta: LevelMeta {
                            width: cand.width,
                            height: cand.height,
                            tile_width: cand.tile_width,
                            tile_height: cand.tile_height,
                            downsample: ds,
                        },
                        planes: ifds[pos..pos + planes_per_level].to_vec(),
                        channels_per_ifd,
                    });
                    pos += planes_per_level;
                } else {
                    pos += 1;
                }
            }
        }

        // Ensure channel metadata matches size_c
        while channels.len() < size_c as usize {
            let i = channels.len();
            channels.push(ChannelMeta {
                name: format!("Channel {}", i + 1),
                color: default_channel_color(i),
            });
        }
        channels.truncate(size_c as usize);

        let level_metas: Vec<LevelMeta> = levels.iter().map(|l| l.meta.clone()).collect();
        let meta = TiffMetaJson {
            width: base_w,
            height: base_h,
            size_c,
            size_z,
            size_t,
            pixel_type: pixel_type_name,
            pixel_type_code,
            bytes_per_sample,
            is_rgb,
            tile_width: base.tile_width,
            tile_height: base.tile_height,
            pixel_width_microns: phys_x,
            pixel_height_microns: phys_y,
            z_spacing_microns: phys_z,
            channels,
            levels: level_metas,
            format,
        };

        Ok(Self {
            path: path.to_string(),
            series,
            mtime_nanos,
            file,
            file_len,
            endian,
            meta,
            levels,
            dim_order,
        })
    }

    fn plane_index(&self, z: u32, c: u32, t: u32) -> usize {
        let sc = self.meta.size_c as usize;
        let sz = self.meta.size_z as usize;
        let st = self.meta.size_t as usize;
        let (z, c, t) = (z as usize, c as usize, t as usize);
        match self.dim_order.as_str() {
            "XYZCT" => z + sz * (c + sc * t),
            "XYZTC" => z + sz * (t + st * c),
            "XYCZT" => c + sc * (z + sz * t),
            "XYCTZ" => c + sc * (t + st * z),
            "XYTZC" => t + st * (z + sz * c),
            "XYTCZ" => t + st * (c + sc * z),
            _ => c + sc * (z + sz * t),
        }
    }

    fn decode_block(
        &self,
        ifd: &Ifd,
        block_idx: usize,
        block_w: usize,
        block_h: usize,
        samples: usize,
    ) -> Result<Vec<u8>, String> {
        let bps = (ifd.bits_per_sample / 8) as usize;
        let expected_len = block_w * block_h * samples * bps;
        if block_idx >= ifd.offsets.len() || block_idx >= ifd.byte_counts.len() {
            return Ok(vec![0u8; expected_len]);
        }
        let off = ifd.offsets[block_idx];
        let count = ifd.byte_counts[block_idx];
        if count == 0 || off == 0 {
            return Ok(vec![0u8; expected_len]);
        }
        if off.saturating_add(count) > self.file_len {
            return Err(format!("TIFF tile out of bounds: off={off} count={count}"));
        }

        let mut compressed = vec![0u8; count as usize];
        read_at_exact(&self.file, off, &mut compressed).map_err(|e| e.to_string())?;

        let mut decoded = match ifd.compression {
            1 => compressed,
            8 | 32946 => {
                let mut dec = ZlibDecoder::new(&compressed[..]);
                let mut out = Vec::with_capacity(expected_len);
                dec.read_to_end(&mut out).map_err(|e| format!("deflate: {e}"))?;
                out
            }
            5 => {
                // Use libtiff-compatible LZW decoding (yield_on_full stops as soon as expected_len
                // bytes are decoded instead of choking on trailing padding or missing EOI codes).
                let mut dec = weezl::decode::Configuration::with_tiff_size_switch(weezl::BitOrder::Msb, 8)
                    .with_yield_on_full_buffer(true)
                    .build();
                let mut out = vec![0u8; expected_len];
                let mut in_pos = 0usize;
                let mut out_pos = 0usize;
                while out_pos < expected_len && in_pos < compressed.len() {
                    let res = dec.decode_bytes(&compressed[in_pos..], &mut out[out_pos..]);
                    in_pos += res.consumed_in;
                    out_pos += res.consumed_out;
                    match res.status {
                        Ok(weezl::LzwStatus::Done) | Ok(weezl::LzwStatus::NoProgress) => break,
                        Ok(weezl::LzwStatus::Ok) => {
                            if res.consumed_in == 0 && res.consumed_out == 0 {
                                break;
                            }
                        }
                        Err(e) => {
                            if out_pos >= expected_len {
                                break;
                            }
                            return Err(format!(
                                "lzw: {e} (block={block_idx}, in={in_pos}/{}, out={out_pos}/{expected_len})",
                                compressed.len()
                            ));
                        }
                    }
                }
                out
            }
            50000 => zstd::bulk::decompress(&compressed, expected_len.max(1024 * 1024))
                .map_err(|e| format!("zstd: {e}"))?,
            32773 => decode_packbits(&compressed, expected_len),
            7 => {
                // JPEG (prepend JPEGTables if present)
                let jpeg_buf = if let Some(ref tables) = ifd.jpeg_tables {
                    if tables.len() >= 4 && compressed.len() >= 2 {
                        let mut merged = Vec::with_capacity(tables.len() + compressed.len());
                        merged.extend_from_slice(&tables[..tables.len() - 2]); // strip EOI
                        merged.extend_from_slice(&compressed[2..]); // strip SOI
                        merged
                    } else {
                        compressed
                    }
                } else {
                    compressed
                };
                let mut decoder = zune_jpeg::JpegDecoder::new(jpeg_buf);
                decoder.decode().map_err(|e| format!("jpeg: {e:?}"))?
            }
            c => return Err(format!("Unsupported compression {c}")),
        };

        if decoded.len() < expected_len {
            decoded.resize(expected_len, 0);
        }

        // Apply TIFF predictor reversal (and convert endianness to native)
        match ifd.predictor {
            2 => {
                // Horizontal differencing predictor (integer samples)
                reverse_predictor_2(&mut decoded, block_w, block_h, samples, bps, self.endian);
            }
            3 => {
                // Floating-point horizontal differencing predictor (IEEE 754)
                // Predictor 3 stores bytes in MSB-to-LSB order per row across samples, then converts to native endianness!
                reverse_predictor_3(&mut decoded, block_w, block_h, samples, bps);
                return Ok(decoded);
            }
            _ => {
                // No predictor: fix endianness if file endian != native endian
                fix_endianness(&mut decoded, bps, self.endian);
            }
        }

        Ok(decoded)
    }

    /// Read a tile region `(x, y, w, h)` at pyramid `level` (in level pixel coordinates!)
    /// for all channels (`channel_idx < 0`) or a single channel (`channel_idx >= 0`).
    /// Output is planar native-endian bytes: channel `k` occupies `[k * w * h * bps .. (k+1) * w * h * bps]`.
    /// For RGB (`is_rgb == true` and `channel_idx < 0`), output is packed `i32` `0xFFRRGGBB` (`w * h * 4` bytes)
    /// when `rgb_packed == true`, or planar 3x u8 when `rgb_packed == false`.
    pub fn read_level_region(
        &self,
        level: usize,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        z: u32,
        t: u32,
        channels: &[u32],
        out: &mut [u8],
    ) -> Result<(), String> {
        let lvl = self
            .levels
            .get(level)
            .ok_or_else(|| format!("Invalid pyramid level {level}"))?;
        let bps = self.meta.bytes_per_sample as usize;
        let plane_bytes = (w as usize) * (h as usize) * bps;
        if out.len() < plane_bytes * channels.len() {
            return Err(format!(
                "Output buffer too small: {} < {}",
                out.len(),
                plane_bytes * channels.len()
            ));
        }

        if lvl.channels_per_ifd > 1 {
            // Interleaved multi-sample IFD (e.g., RGB)
            let p_idx = self.plane_index(z, 0, t);
            let ifd = &lvl.planes[p_idx];
            let spp = ifd.samples_per_pixel as usize;
            let raw = self.read_single_ifd_region(ifd, x, y, w, h, spp)?;
            let npix = (w as usize) * (h as usize);
            if ifd.planar_config == 1 {
                let ch_planes: Vec<(usize, &mut [u8])> = channels
                    .iter()
                    .map(|&ch| ch as usize)
                    .zip(out.chunks_exact_mut(plane_bytes))
                    .collect();
                ch_planes.into_par_iter().for_each(|(ch, dst)| {
                    if bps == 4 {
                        let raw_u32: &[u32] = bytemuck::cast_slice(&raw);
                        let dst_u32: &mut [u32] = bytemuck::cast_slice_mut(dst);
                        let mut src_i = ch;
                        for d in dst_u32.iter_mut() {
                            *d = raw_u32[src_i];
                            src_i += spp;
                        }
                    } else if bps == 2 {
                        let raw_u16: &[u16] = bytemuck::cast_slice(&raw);
                        let dst_u16: &mut [u16] = bytemuck::cast_slice_mut(dst);
                        let mut src_i = ch;
                        for d in dst_u16.iter_mut() {
                            *d = raw_u16[src_i];
                            src_i += spp;
                        }
                    } else if bps == 1 {
                        let mut src_i = ch;
                        for d in dst.iter_mut() {
                            *d = raw[src_i];
                            src_i += spp;
                        }
                    } else {
                        for i in 0..npix {
                            let s0 = (i * spp + ch) * bps;
                            let d0 = i * bps;
                            dst[d0..d0 + bps].copy_from_slice(&raw[s0..s0 + bps]);
                        }
                    }
                });
            } else {
                // Planar within single IFD
                for (ci, &ch) in channels.iter().enumerate() {
                    let ch = ch as usize;
                    let dst = &mut out[ci * plane_bytes..(ci + 1) * plane_bytes];
                    let src = &raw[ch * plane_bytes..(ch + 1) * plane_bytes];
                    dst.copy_from_slice(src);
                }
            }
            return Ok(());
        }

        // Separate IFD per channel (standard OME-TIFF / multiplex IF!)
        // Decode ALL requested channels in parallel with Rayon!
        let chunks: Vec<(u32, &mut [u8])> = channels
            .iter()
            .copied()
            .zip(out.chunks_exact_mut(plane_bytes))
            .collect();

        chunks
            .into_par_iter()
            .try_for_each(|(c, dst)| -> Result<(), String> {
                let p_idx = self.plane_index(z, c, t);
                let ifd = lvl
                    .planes
                    .get(p_idx)
                    .ok_or_else(|| format!("Plane index {p_idx} out of range"))?;
                self.read_single_ifd_region_into(ifd, x, y, w, h, 1, dst)
            })
    }

    fn read_single_ifd_region(
        &self,
        ifd: &Ifd,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        samples: usize,
    ) -> Result<Vec<u8>, String> {
        let bps = (ifd.bits_per_sample / 8) as usize;
        let mut buf = vec![0u8; (w as usize) * (h as usize) * samples * bps];
        self.read_single_ifd_region_into(ifd, x, y, w, h, samples, &mut buf)?;
        Ok(buf)
    }

    fn read_single_ifd_region_into(
        &self,
        ifd: &Ifd,
        x: u32,
        y: u32,
        w: u32,
        h: u32,
        samples: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let bps = (ifd.bits_per_sample / 8) as usize;
        let px_bytes = samples * bps;
        let dst_stride = (w as usize) * px_bytes;

        if ifd.is_tiled {
            let tw = ifd.tile_width;
            let th = ifd.tile_height;
            let tiles_x = ifd.width.div_ceil(tw);
            let tx0 = x / tw;
            let ty0 = y / th;
            let tx1 = (x + w - 1) / tw;
            let ty1 = (y + h - 1) / th;

            // Fast path: exact single full tile match!
            if tx0 == tx1 && ty0 == ty1 && x == tx0 * tw && y == ty0 * th && w == tw && h == th {
                let idx = (ty0 * tiles_x + tx0) as usize;
                let tile = self.decode_block(ifd, idx, tw as usize, th as usize, samples)?;
                dst[..dst_stride * (h as usize)]
                    .copy_from_slice(&tile[..dst_stride * (h as usize)]);
                return Ok(());
            }

            let tile_stride = (tw as usize) * px_bytes;
            let n_tiles_req = ((ty1 - ty0 + 1) as usize) * ((tx1 - tx0 + 1) as usize);
            if n_tiles_req > 1 {
                let mut coords = Vec::with_capacity(n_tiles_req);
                for ty in ty0..=ty1 {
                    for tx in tx0..=tx1 {
                        coords.push((tx, ty));
                    }
                }
                let decoded: Result<Vec<(u32, u32, Vec<u8>)>, String> = coords
                    .into_par_iter()
                    .map(|(tx, ty)| {
                        let idx = (ty * tiles_x + tx) as usize;
                        let tile = self.decode_block(ifd, idx, tw as usize, th as usize, samples)?;
                        Ok((tx, ty, tile))
                    })
                    .collect();
                let decoded = decoded?;
                for (tx, ty, tile) in decoded {
                    let tile_x0 = tx * tw;
                    let tile_y0 = ty * th;
                    let copy_x0 = x.max(tile_x0);
                    let copy_y0 = y.max(tile_y0);
                    let copy_x1 = (x + w).min(tile_x0 + tw).min(ifd.width);
                    let copy_y1 = (y + h).min(tile_y0 + th).min(ifd.height);
                    if copy_x1 <= copy_x0 || copy_y1 <= copy_y0 {
                        continue;
                    }
                    let cw_bytes = ((copy_x1 - copy_x0) as usize) * px_bytes;
                    let src_x = ((copy_x0 - tile_x0) as usize) * px_bytes;
                    let dst_x = ((copy_x0 - x) as usize) * px_bytes;
                    for ry in copy_y0..copy_y1 {
                        let s_off = ((ry - tile_y0) as usize) * tile_stride + src_x;
                        let d_off = ((ry - y) as usize) * dst_stride + dst_x;
                        dst[d_off..d_off + cw_bytes]
                            .copy_from_slice(&tile[s_off..s_off + cw_bytes]);
                    }
                }
            } else {
                let idx = (ty0 * tiles_x + tx0) as usize;
                let tile = self.decode_block(ifd, idx, tw as usize, th as usize, samples)?;
                let tile_x0 = tx0 * tw;
                let tile_y0 = ty0 * th;
                let copy_x0 = x.max(tile_x0);
                let copy_y0 = y.max(tile_y0);
                let copy_x1 = (x + w).min(tile_x0 + tw).min(ifd.width);
                let copy_y1 = (y + h).min(tile_y0 + th).min(ifd.height);
                if copy_x1 > copy_x0 && copy_y1 > copy_y0 {
                    let cw_bytes = ((copy_x1 - copy_x0) as usize) * px_bytes;
                    let src_x = ((copy_x0 - tile_x0) as usize) * px_bytes;
                    let dst_x = ((copy_x0 - x) as usize) * px_bytes;
                    for ry in copy_y0..copy_y1 {
                        let s_off = ((ry - tile_y0) as usize) * tile_stride + src_x;
                        let d_off = ((ry - y) as usize) * dst_stride + dst_x;
                        dst[d_off..d_off + cw_bytes]
                            .copy_from_slice(&tile[s_off..s_off + cw_bytes]);
                    }
                }
            }
        } else {
            // Stripped TIFF
            let rps = ifd.rows_per_strip.max(1);
            let s0 = y / rps;
            let s1 = (y + h - 1) / rps;
            let strip_stride = (ifd.width as usize) * px_bytes;
            for s in s0..=s1 {
                let sy0 = s * rps;
                let sh = rps.min(ifd.height.saturating_sub(sy0));
                let strip = self.decode_block(ifd, s as usize, ifd.width as usize, sh as usize, samples)?;
                let copy_y0 = y.max(sy0);
                let copy_y1 = (y + h).min(sy0 + sh);
                let copy_x0 = x;
                let copy_x1 = (x + w).min(ifd.width);
                if copy_x1 <= copy_x0 || copy_y1 <= copy_y0 {
                    continue;
                }
                let cw_bytes = ((copy_x1 - copy_x0) as usize) * px_bytes;
                let src_x = (copy_x0 as usize) * px_bytes;
                for ry in copy_y0..copy_y1 {
                    let s_off = ((ry - sy0) as usize) * strip_stride + src_x;
                    let d_off = ((ry - y) as usize) * dst_stride;
                    dst[d_off..d_off + cw_bytes]
                        .copy_from_slice(&strip[s_off..s_off + cw_bytes]);
                }
            }
        }
        Ok(())
    }

    /// Return the preferred overview pyramid level index (highest level <= 1M px, or lowest pyramid level).
    pub fn preferred_overview_level(&self) -> usize {
        let mut level = self.levels.len() - 1;
        let max_pixels = 1024u64 * 1024u64;
        for i in (0..self.levels.len().saturating_sub(1)).rev() {
            let l = &self.levels[i].meta;
            if (l.width as u64) * (l.height as u64) <= max_pixels {
                level = i;
            }
        }
        level
    }

    /// Get (or load via off-heap RAM cache -> local NVMe cache -> TIFF decode) the overview planes + stats.
    /// Guarantees the overview is decoded at most ONCE per slide and shared across stats, thumbnails, and compositing!
    pub fn get_or_load_overview(
        &self,
        handle_id: u64,
        z: u32,
        t: u32,
    ) -> Result<Arc<crate::cache::OverviewData>, String> {
        if let Some(hit) = crate::cache::get_overview_ram(handle_id, z, t) {
            return Ok(hit);
        }

        let disk_path = crate::cache::overview_cache_path(
            &self.path,
            self.file_len,
            self.mtime_nanos,
            self.series,
            z,
            t,
        );
        if let Some(ref dp) = disk_path {
            if let Some(loaded) = crate::cache::load_overview_disk(dp) {
                let arc = Arc::new(loaded);
                crate::cache::put_overview_ram(handle_id, z, t, Arc::clone(&arc));
                return Ok(arc);
            }
        }

        let level = self.preferred_overview_level();
        let lvl = &self.levels[level];
        let w = lvl.meta.width;
        let h = lvl.meta.height;
        let bps = self.meta.bytes_per_sample as usize;
        let nc = self.meta.size_c as usize;
        let channels: Vec<u32> = (0..nc as u32).collect();
        let plane_bytes = (w as usize) * (h as usize) * bps;
        let mut buf = vec![0u8; plane_bytes * nc];
        self.read_level_region(level, 0, 0, w, h, z, t, &channels, &mut buf)?;

        let ptype = self.meta.pixel_type_code;
        let stats: Vec<ChannelStatsJson> = (0..nc)
            .into_par_iter()
            .map(|c| {
                let slice = &buf[c * plane_bytes..(c + 1) * plane_bytes];
                compute_single_channel_stats(slice, ptype, 0.01)
            })
            .collect();
        let stats_json = serde_json::to_string(&stats).unwrap_or_else(|_| "[]".into());

        let arc = Arc::new(crate::cache::OverviewData {
            level,
            width: w,
            height: h,
            size_c: self.meta.size_c,
            pixel_type_code: ptype,
            bytes_per_sample: self.meta.bytes_per_sample,
            is_rgb: self.meta.is_rgb,
            planes: buf,
            stats,
            stats_json,
        });
        crate::cache::put_overview_ram(handle_id, z, t, Arc::clone(&arc));
        if let Some(dp) = disk_path {
            crate::cache::save_overview_disk_async(dp, Arc::clone(&arc));
        }
        Ok(arc)
    }

    /// Compute min/max/percentiles (and 1024-bin histograms) for all channels using the cached overview.
    pub fn compute_channel_stats(
        &self,
        handle_id: u64,
        z: u32,
        t: u32,
        saturation: f64,
    ) -> Result<Vec<ChannelStatsJson>, String> {
        let ov = self.get_or_load_overview(handle_id, z, t)?;
        if (saturation - 0.01).abs() < 1e-4 {
            return Ok(ov.stats.clone());
        }
        let nc = ov.size_c as usize;
        let plane_bytes = (ov.width as usize) * (ov.height as usize) * (ov.bytes_per_sample as usize);
        let ptype = ov.pixel_type_code;
        let stats: Vec<ChannelStatsJson> = (0..nc)
            .into_par_iter()
            .map(|c| {
                let slice = &ov.planes[c * plane_bytes..(c + 1) * plane_bytes];
                compute_single_channel_stats(slice, ptype, saturation)
            })
            .collect();
        Ok(stats)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ChannelStatsJson {
    pub min: f64,
    pub max: f64,
    pub display_min: f64,
    pub display_max: f64,
    pub n_bins: usize,
    pub counts: Vec<u64>,
}

fn compute_single_channel_stats(slice: &[u8], pixel_type: u32, saturation: f64) -> ChannelStatsJson {
    let mut vmin = f64::INFINITY;
    let mut vmax = f64::NEG_INFINITY;

    let read_vals = |f: &mut dyn FnMut(f64)| match pixel_type {
        PIXEL_FLOAT32 => {
            for ch in slice.chunks_exact(4) {
                let v = f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f64;
                if v.is_finite() {
                    f(v);
                }
            }
        }
        PIXEL_UINT16 => {
            for ch in slice.chunks_exact(2) {
                f(u16::from_ne_bytes([ch[0], ch[1]]) as f64);
            }
        }
        PIXEL_UINT8 => {
            for &b in slice {
                f(b as f64);
            }
        }
        PIXEL_INT16 => {
            for ch in slice.chunks_exact(2) {
                f(i16::from_ne_bytes([ch[0], ch[1]]) as f64);
            }
        }
        PIXEL_FLOAT64 => {
            for ch in slice.chunks_exact(8) {
                let v = f64::from_ne_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]);
                if v.is_finite() {
                    f(v);
                }
            }
        }
        _ => {}
    };

    read_vals(&mut |v| {
        if v < vmin {
            vmin = v;
        }
        if v > vmax {
            vmax = v;
        }
    });

    if !vmin.is_finite() || !vmax.is_finite() || vmin >= vmax {
        return ChannelStatsJson {
            min: 0.0,
            max: 1.0,
            display_min: 0.0,
            display_max: 1.0,
            n_bins: 256,
            counts: vec![0; 256],
        };
    }

    let n_bins = 1024usize;
    let mut counts = vec![0u64; n_bins];
    let inv_range = (n_bins as f64) / (vmax - vmin);
    let mut total: u64 = 0;
    read_vals(&mut |v| {
        let b = ((v - vmin) * inv_range) as isize;
        let idx = b.clamp(0, (n_bins - 1) as isize) as usize;
        counts[idx] += 1;
        total += 1;
    });

    // Match QuPath ImageDisplay.autoSetDisplayRange logic
    let mut count_sum = total;
    let mut start_bin = 0usize;
    let mut end_bin = n_bins;
    if n_bins > 2 {
        if counts[0] > counts[1] {
            count_sum = count_sum.saturating_sub(counts[0]);
            start_bin = 1;
        }
        if counts[n_bins - 1] > counts[n_bins - 2] {
            count_sum = count_sum.saturating_sub(counts[n_bins - 1]);
            end_bin = n_bins - 1;
        }
    }
    let bin_w = (vmax - vmin) / (n_bins as f64);
    let mut disp_min = vmin;
    let mut disp_max = vmax;
    if saturation > 0.0 && saturation < 1.0 && count_sum > 0 {
        let count_max = (count_sum as f64) * saturation;
        let mut rem = count_max;
        for i in start_bin..end_bin {
            let c = counts[i] as f64;
            if rem < c {
                disp_min = vmin + (i as f64) * bin_w + (rem / c) * bin_w;
                break;
            }
            rem -= c;
        }
        rem = count_max;
        for i in (start_bin..end_bin).rev() {
            let c = counts[i] as f64;
            if rem < c {
                disp_max = vmin + ((i + 1) as f64) * bin_w - (rem / c) * bin_w;
                break;
            }
            rem -= c;
        }
    }

    ChannelStatsJson {
        min: vmin,
        max: vmax,
        display_min: disp_min,
        display_max: disp_max,
        n_bins,
        counts,
    }
}

fn compute_clean_downsample(base_w: u32, base_h: u32, w: u32, h: u32) -> f64 {
    let dx = base_w as f64 / w as f64;
    let dy = base_h as f64 / h as f64;
    let avg = 0.5 * (dx + dy);
    let rounded = avg.round();
    if (avg - rounded).abs() < 0.05 && rounded >= 1.0 {
        rounded
    } else {
        avg
    }
}

fn decode_packbits(src: &[u8], expected: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(expected);
    let mut i = 0;
    while i < src.len() && out.len() < expected {
        let n = src[i] as i8;
        i += 1;
        if n >= 0 {
            let count = (n as usize) + 1;
            let end = (i + count).min(src.len());
            out.extend_from_slice(&src[i..end]);
            i = end;
        } else if n != -128 {
            let count = (-(n as i32) + 1) as usize;
            if i < src.len() {
                let val = src[i];
                i += 1;
                out.resize((out.len() + count).min(expected), val);
            }
        }
    }
    out
}

fn fix_endianness(buf: &mut [u8], bps: usize, endian: Endian) {
    let needs_swap = match endian {
        Endian::Little => cfg!(target_endian = "big"),
        Endian::Big => cfg!(target_endian = "little"),
    };
    if !needs_swap || bps <= 1 {
        return;
    }
    match bps {
        2 => {
            for c in buf.chunks_exact_mut(2) {
                c.swap(0, 1);
            }
        }
        4 => {
            for c in buf.chunks_exact_mut(4) {
                c.reverse();
            }
        }
        8 => {
            for c in buf.chunks_exact_mut(8) {
                c.reverse();
            }
        }
        _ => {}
    }
}

fn reverse_predictor_2(
    buf: &mut [u8],
    w: usize,
    h: usize,
    samples: usize,
    bps: usize,
    endian: Endian,
) {
    fix_endianness(buf, bps, endian);
    let stride = w * samples * bps;
    match bps {
        1 => {
            for y in 0..h {
                let row = &mut buf[y * stride..(y + 1) * stride];
                for x in samples..row.len() {
                    row[x] = row[x].wrapping_add(row[x - samples]);
                }
            }
        }
        2 => {
            for y in 0..h {
                let row = &mut buf[y * stride..(y + 1) * stride];
                for x in samples..(w * samples) {
                    let prev = u16::from_ne_bytes([row[(x - samples) * 2], row[(x - samples) * 2 + 1]]);
                    let cur = u16::from_ne_bytes([row[x * 2], row[x * 2 + 1]]);
                    let sum = cur.wrapping_add(prev).to_ne_bytes();
                    row[x * 2] = sum[0];
                    row[x * 2 + 1] = sum[1];
                }
            }
        }
        4 => {
            for y in 0..h {
                let row = &mut buf[y * stride..(y + 1) * stride];
                for x in samples..(w * samples) {
                    let p0 = (x - samples) * 4;
                    let c0 = x * 4;
                    let prev = u32::from_ne_bytes([row[p0], row[p0 + 1], row[p0 + 2], row[p0 + 3]]);
                    let cur = u32::from_ne_bytes([row[c0], row[c0 + 1], row[c0 + 2], row[c0 + 3]]);
                    let sum = cur.wrapping_add(prev).to_ne_bytes();
                    row[c0..c0 + 4].copy_from_slice(&sum);
                }
            }
        }
        _ => {}
    }
}

/// TIFF Technical Note 3: Floating-point horizontal differencing predictor (Predictor = 3).
/// Each row stores `bps` byte-planes (MSB plane first, LSB plane last), each horizontally differenced.
fn reverse_predictor_3(buf: &mut [u8], w: usize, h: usize, samples: usize, bps: usize) {
    let row_elems = w * samples;
    let stride = row_elems * bps;
    let mut tmp = vec![0u8; stride];
    for y in 0..h {
        let row = &mut buf[y * stride..(y + 1) * stride];
        // Undo horizontal byte-difference across entire row with step = samples
        for i in samples..stride {
            row[i] = row[i].wrapping_add(row[i - samples]);
        }
        // Unshuffle byte-planes (MSB plane is plane 0) into native-endian floats
        if cfg!(target_endian = "little") {
            for e in 0..row_elems {
                for b in 0..bps {
                    tmp[e * bps + (bps - 1 - b)] = row[b * row_elems + e];
                }
            }
        } else {
            for e in 0..row_elems {
                for b in 0..bps {
                    tmp[e * bps + b] = row[b * row_elems + e];
                }
            }
        }
        row.copy_from_slice(&tmp);
    }
}

// ============================================================================
// Handle registry & C ABI exports
// ============================================================================

struct Registry {
    by_id: HashMap<u64, Arc<TiffHandle>>,
    by_key: HashMap<(String, usize), (u64, Arc<TiffHandle>)>,
}

static REGISTRY: OnceLock<RwLock<Registry>> = OnceLock::new();
static NEXT_ID: AtomicU64 = AtomicU64::new(1);
static LAST_ERROR: OnceLock<RwLock<Option<String>>> = OnceLock::new();

fn set_last_error(err: String) {
    let lock = LAST_ERROR.get_or_init(|| RwLock::new(None));
    *lock.write() = Some(err);
}

/// Return the most recent TIFF read/open error string (caller frees with `qupath_free_string`), or null.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_last_error() -> *mut c_char {
    let lock = LAST_ERROR.get_or_init(|| RwLock::new(None));
    match lock.read().as_deref() {
        Some(s) => string_to_c(s.to_string()),
        None => std::ptr::null_mut(),
    }
}

fn registry() -> &'static RwLock<Registry> {
    REGISTRY.get_or_init(|| {
        RwLock::new(Registry {
            by_id: HashMap::new(),
            by_key: HashMap::new(),
        })
    })
}

/// Open a TIFF / BigTIFF / OME-TIFF / QPTIFF file (cached by `(path, series)`).
/// Returns handle > 0 on success, or 0 on error (writing error message into `err_out` if non-null).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_open(
    path: *const c_char,
    series: u32,
    err_out: *mut *mut c_char,
) -> u64 {
    let Some(path_str) = (unsafe { cstr_to_str(path) }) else {
        return 0;
    };
    let key = (path_str.to_string(), series as usize);
    {
        let reg = registry().read();
        if let Some((id, _)) = reg.by_key.get(&key) {
            return *id;
        }
    }
    match TiffHandle::open(path_str, series as usize) {
        Ok(handle) => {
            let arc = Arc::new(handle);
            let mut reg = registry().write();
            if let Some((id, _)) = reg.by_key.get(&key) {
                return *id;
            }
            let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
            reg.by_id.insert(id, Arc::clone(&arc));
            reg.by_key.insert(key, (id, arc));
            id
        }
        Err(e) => {
            if !err_out.is_null() {
                unsafe {
                    *err_out = string_to_c(e);
                }
            }
            0
        }
    }
}

/// Return TIFF/OME metadata as a JSON C-string (caller frees with `qupath_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_metadata_json(handle_id: u64) -> *mut c_char {
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(h) = handle else {
        return std::ptr::null_mut();
    };
    match serde_json::to_string(&h.meta) {
        Ok(s) => string_to_c(s),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Read a region `(x, y, w, h)` at pyramid `level` (in level coordinates) for all channels
/// (if `channels_ptr` is null or `n_channels == 0`) or the specified `channels_ptr[0..n_channels]`.
/// Writes planar native-endian pixels into `out_ptr[0..out_len]`.
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_read_region(
    handle_id: u64,
    level: u32,
    x: u32,
    y: u32,
    w: u32,
    h: u32,
    z: u32,
    t: u32,
    channels_ptr: *const u32,
    n_channels: u32,
    out_ptr: *mut u8,
    out_len: usize,
) -> i32 {
    if out_ptr.is_null() || w == 0 || h == 0 {
        return -1;
    }
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    let channels: Vec<u32> = if channels_ptr.is_null() || n_channels == 0 {
        (0..handle.meta.size_c).collect()
    } else {
        unsafe { std::slice::from_raw_parts(channels_ptr, n_channels as usize).to_vec() }
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_ptr, out_len) };
    // Fast path: if reading the exact full overview level for all channels, hit off-heap RAM / NVMe cache!
    let ov_lvl = handle.preferred_overview_level();
    if (level as usize) == ov_lvl
        && x == 0
        && y == 0
        && w == handle.levels[ov_lvl].meta.width
        && h == handle.levels[ov_lvl].meta.height
        && channels.len() == (handle.meta.size_c as usize)
        && channels.iter().enumerate().all(|(i, &c)| c as usize == i)
    {
        if let Ok(ov) = handle.get_or_load_overview(handle_id, z, t) {
            if out.len() >= ov.planes.len() {
                out[..ov.planes.len()].copy_from_slice(&ov.planes);
                return 0;
            }
        }
    }
    match handle.read_level_region(level as usize, x, y, w, h, z, t, &channels, out) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -3
        }
    }
}

/// Compute per-channel histograms and auto-contrast min/max in parallel in Rust.
/// Returns JSON array of `ChannelStatsJson` (caller frees with `qupath_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_channel_stats_json(
    handle_id: u64,
    z: u32,
    t: u32,
    saturation: f64,
) -> *mut c_char {
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return std::ptr::null_mut();
    };
    if (saturation - 0.01).abs() < 1e-4 {
        return match handle.get_or_load_overview(handle_id, z, t) {
            Ok(ov) => string_to_c(ov.stats_json.clone()),
            Err(_) => std::ptr::null_mut(),
        };
    }
    match handle.compute_channel_stats(handle_id, z, t, saturation) {
        Ok(stats) => serde_json::to_string(&stats)
            .map(string_to_c)
            .unwrap_or(std::ptr::null_mut()),
        Err(_) => std::ptr::null_mut(),
    }
}

/// Warm the overview planes + channel stats into Rust off-heap RAM and local NVMe cache.
/// Returns 0 on success, non-zero on error.
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_preload_overview(handle_id: u64, z: u32, t: u32) -> i32 {
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    match handle.get_or_load_overview(handle_id, z, t) {
        Ok(_) => 0,
        Err(e) => {
            set_last_error(e);
            -3
        }
    }
}

/// Write `[level, width, height]` of the preferred overview level into `out_dims[0..3]`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_overview_dims(handle_id: u64, out_dims: *mut u32) -> i32 {
    if out_dims.is_null() {
        return -1;
    }
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    let lvl = handle.preferred_overview_level();
    let m = &handle.levels[lvl].meta;
    let slice = unsafe { std::slice::from_raw_parts_mut(out_dims, 3) };
    slice[0] = lvl as u32;
    slice[1] = m.width;
    slice[2] = m.height;
    0
}

/// Zero-copy direct compositor on Rust off-heap resident overview planes!
/// Eliminates Java `float[][]` allocation and 100+ MB FFM plane copies on slide switch & channel toggle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_tiff_composite_overview(
    handle_id: u64,
    z: u32,
    t: u32,
    ch_indices_ptr: *const u32,
    n_sel: u32,
    mins_ptr: *const f32,
    maxs_ptr: *const f32,
    colors_ptr: *const u32,
    invert: u32,
    gamma: f32,
    dst_w: u32,
    dst_h: u32,
    out_rgb_ptr: *mut u32,
) -> i32 {
    if out_rgb_ptr.is_null() || dst_w == 0 || dst_h == 0 {
        return -1;
    }
    let handle = {
        let reg = registry().read();
        reg.by_id.get(&handle_id).cloned()
    };
    let Some(handle) = handle else {
        return -2;
    };
    let ov = match handle.get_or_load_overview(handle_id, z, t) {
        Ok(o) => o,
        Err(e) => {
            set_last_error(e);
            return -3;
        }
    };
    let n = n_sel as usize;
    let ch_indices = if n == 0 || ch_indices_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(ch_indices_ptr, n) }
    };
    let mins = if n == 0 || mins_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(mins_ptr, n) }
    };
    let maxs = if n == 0 || maxs_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(maxs_ptr, n) }
    };
    let colors = if n == 0 || colors_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(colors_ptr, n) }
    };
    let out = unsafe { std::slice::from_raw_parts_mut(out_rgb_ptr, (dst_w as usize) * (dst_h as usize)) };
    match crate::compositor::composite_overview_planes(
        &ov,
        ch_indices,
        mins,
        maxs,
        colors,
        invert != 0,
        gamma,
        dst_w,
        dst_h,
        out,
    ) {
        Ok(()) => 0,
        Err(e) => {
            set_last_error(e);
            -4
        }
    }
}

/// Close/evict a TIFF handle from the cache (note: keeping handles cached speeds up file stepping).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_tiff_close(handle_id: u64) {
    crate::cache::evict_handle_ram(handle_id);
    let mut reg = registry().write();
    if reg.by_id.remove(&handle_id).is_some() {
        reg.by_key.retain(|_, (id, _)| *id != handle_id);
    }
}
