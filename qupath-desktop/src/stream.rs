// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

//! Ultra-fast frontend transport.
//!
//! * `GET /api/slide/:idx/viewport-rgba` composites the exact visible viewport straight out of
//!   `TILE_RAM` / `OVERVIEW_RAM` (or coalesced SMB/NVMe decode on miss) using AVX2+FMA / NEON
//!   SIMD + Rayon into one single `RGBA8` frame (`~4 MB` vs `367 MB` raw F32 tiles -> ~1 ms warm).
//! * `GET /api/slide/:idx/tiles-rgb-batch?tiles=L.X.Y,…` streams AVX2+FMA / NEON composited
//!   `RGB8` tiles (`768 KB` vs `10.5 MB` 10-ch F32) over one chunked response on the warm Rayon
//!   pool (zero per-request OS thread spawns).
//! * `GET /api/slide/:idx/tiles-raw-batch?tiles=L.X.Y,…` streams raw planar tiles with zero-copy
//!   `Arc` borrowing from `TILE_RAM` directly into single-allocation HTTP chunks.
//! * `GET /api/slide/:idx/cells-vector-bin` packs cell & nucleus outlines directly from mmap'd
//!   `store.verts()` (zero per-cell `Vec` allocations for `ROI_POLYGON`).

use crate::api::{
    parse_channels_param, query_f32, query_i32, query_param, query_u32, query_usize,
    WIRE_FLOAT16, WIRE_FLOAT32, WIRE_RGB8_INTERLEAVED, WIRE_UINT16, WIRE_UINT8,
};
use crate::slides::{extract_nucleus_ring, extract_object_rings, OpenedSlide};
use crate::AppState;
use qupath_rust_core::qpdata::{KIND_CELL, KIND_DETECTION, KIND_TILE, ROI_NONE, ROI_POLYGON};
use qupath_rust_core::tiff::{
    argb_to_rgba_in_place, f32_to_f16_bits, PIXEL_FLOAT16, PIXEL_FLOAT32, PIXEL_FLOAT64,
    PIXEL_INT16, PIXEL_INT32, PIXEL_INT8, PIXEL_UINT16, PIXEL_UINT32, PIXEL_UINT8,
};
use std::io::Write;
use std::net::TcpStream;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{mpsc, Arc};

/// Maximum tiles accepted in one batch request.
pub const MAX_BATCH_TILES: usize = 512;

/// Frame header: `[u32 frame_len][u32 level][u32 tx][u32 ty][u32 status]`, then the payload.
/// `frame_len` counts the 16 bytes after it plus the payload. Status 0 = raw tile wire
/// payload (16-byte raw header + planes), 1 = UTF-8 error message.
pub const FRAME_HEADER: usize = 20;

/// `/api/slide/:idx/<endpoint>` → `(idx, endpoint)` for the streaming/binary endpoints.
pub fn match_route(path: &str) -> Option<(usize, &str)> {
    let rest = path.strip_prefix("/api/slide/")?;
    let (idx, endpoint) = rest.split_once('/')?;
    match endpoint {
        "tiles-raw-batch" | "tiles-rgb-batch" | "viewport-rgba" | "viewport-raw"
        | "cells-vector-bin" | "export-csv" => Some((idx.parse().ok()?, endpoint)),
        _ => None,
    }
}

pub fn handle(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    endpoint: &str,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    match endpoint {
        "viewport-rgba" => viewport_rgba(out, state, idx, query, keep_alive),
        "viewport-raw" => viewport_raw(out, state, idx, query, keep_alive),
        "tiles-rgb-batch" => stream_rgb_tile_batch(out, state, idx, query, keep_alive),
        "tiles-raw-batch" => stream_tile_batch(out, state, idx, query, keep_alive),
        "export-csv" => stream_export_csv(out, state, idx, query, keep_alive),
        _ => cells_vector_bin(out, state, idx, query, keep_alive),
    }
}

fn write_head(
    out: &mut TcpStream,
    status: &str,
    content_type: &str,
    extra: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nCache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\n\
         X-Content-Type-Options: nosniff\r\n{extra}Connection: {}\r\n\r\n",
        if keep_alive { "keep-alive" } else { "close" }
    );
    out.write_all(head.as_bytes())
}

fn write_error(out: &mut TcpStream, status: &str, msg: &str, keep_alive: bool) -> std::io::Result<()> {
    let body = serde_json::json!({ "error": msg }).to_string();
    write_head(
        out,
        status,
        "application/json; charset=utf-8",
        &format!("Content-Length: {}\r\n", body.len()),
        keep_alive,
    )?;
    out.write_all(body.as_bytes())?;
    out.flush()
}

fn write_no_content(out: &mut TcpStream, keep_alive: bool) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 204 No Content\r\nCache-Control: no-store\r\n\
         Cross-Origin-Opener-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\n\
         X-Content-Type-Options: nosniff\r\nContent-Length: 0\r\nConnection: {}\r\n\r\n",
        if keep_alive { "keep-alive" } else { "close" }
    );
    out.write_all(head.as_bytes())?;
    out.flush()
}

fn parse_tiles(query: &str) -> Result<Vec<(usize, u32, u32)>, String> {
    let raw = query_param(query, "tiles").unwrap_or_default();
    let mut tiles = Vec::new();
    for item in raw.split(',').filter(|s| !s.is_empty()) {
        let mut it = item.split('.');
        let (Some(l), Some(x), Some(y), None) = (it.next(), it.next(), it.next(), it.next()) else {
            return Err(format!("Invalid tile '{item}'"));
        };
        let parsed = (l.parse::<u32>(), x.parse::<u32>(), y.parse::<u32>());
        let (Ok(l), Ok(x), Ok(y)) = parsed else {
            return Err(format!("Invalid tile '{item}'"));
        };
        tiles.push((l as usize, x, y));
        if tiles.len() > MAX_BATCH_TILES {
            return Err(format!("At most {MAX_BATCH_TILES} tiles per batch"));
        }
    }
    if tiles.is_empty() {
        return Err("No tiles requested".into());
    }
    Ok(tiles)
}

struct CompositeDisplay {
    ch_indices: Vec<u32>,
    mins: Vec<f32>,
    maxs: Vec<f32>,
    colors: Vec<u32>,
    invert: bool,
    gamma_op: f32,
}

/// Parse display settings from optional `disp=idx:min:max:rrggbb,...` query parameter (or fall back
/// to the slide's live channel list). Maps `gamma` -> `1.0 / gamma` and `grayscale` -> white colors
/// so output matches WebGL2 & Classic QuPath identically.
fn parse_display(slide: &OpenedSlide, query: &str) -> Result<CompositeDisplay, String> {
    let size_c = slide.meta().size_c;
    let invert = query_u32(query, "invert", 0) != 0;
    let grayscale = query_u32(query, "grayscale", 0) != 0;
    let gamma_in = query_f32(query, "gamma", 1.0);
    let gamma_op = if gamma_in.is_finite() && gamma_in > 0.0 {
        1.0 / gamma_in
    } else {
        1.0
    };

    let mut ch_indices = Vec::new();
    let mut mins = Vec::new();
    let mut maxs = Vec::new();
    let mut colors = Vec::new();

    if let Some(raw) = query_param(query, "disp") {
        let trimmed = raw.trim();
        if trimmed == "none" {
            // Explicitly all channels hidden
        } else if !trimmed.is_empty() {
            for item in trimmed.split(',').filter(|s| !s.is_empty()) {
                let mut it = item.split(':');
                let (Some(ci_s), Some(min_s), Some(max_s), Some(col_s)) =
                    (it.next(), it.next(), it.next(), it.next())
                else {
                    return Err(format!("Invalid disp spec '{item}'"));
                };
                let ci = ci_s
                    .parse::<u32>()
                    .map_err(|_| format!("Invalid channel '{ci_s}'"))?;
                if ci >= size_c {
                    return Err(format!("Channel {ci} out of bounds (size_c={size_c})"));
                }
                let lo = min_s
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid min '{min_s}'"))?;
                let hi = max_s
                    .parse::<f32>()
                    .map_err(|_| format!("Invalid max '{max_s}'"))?;
                let rgb = u32::from_str_radix(col_s.trim_start_matches('#'), 16)
                    .map_err(|_| format!("Invalid color '{col_s}'"))?
                    & 0x00FF_FFFF;
                ch_indices.push(ci);
                mins.push(if lo.is_finite() { lo } else { 0.0 });
                maxs.push(if hi.is_finite() { hi } else { 1.0 });
                colors.push(if grayscale { 0x00FF_FFFF } else { rgb });
            }
        }
    } else {
        let live = slide.live.read();
        for ch in &live.channels {
            if ch.visible && (ch.index as u32) < size_c {
                ch_indices.push(ch.index as u32);
                mins.push(ch.min as f32);
                maxs.push(ch.max as f32);
                colors.push(if grayscale {
                    0x00FF_FFFF
                } else {
                    (ch.color as u32) & 0x00FF_FFFF
                });
            }
        }
    }

    Ok(CompositeDisplay {
        ch_indices,
        mins,
        maxs,
        colors,
        invert,
        gamma_op,
    })
}

#[cfg(test)]
fn frame(level: usize, tx: u32, ty: u32, status: u32, payload: &[u8]) -> Vec<u8> {
    frame_into(
        Vec::with_capacity(FRAME_HEADER + payload.len()),
        level,
        tx,
        ty,
        status,
        payload,
    )
}

fn frame_into(
    mut f: Vec<u8>,
    level: usize,
    tx: u32,
    ty: u32,
    status: u32,
    payload: &[u8],
) -> Vec<u8> {
    f.extend_from_slice(&((16 + payload.len()) as u32).to_le_bytes());
    f.extend_from_slice(&(level as u32).to_le_bytes());
    f.extend_from_slice(&tx.to_le_bytes());
    f.extend_from_slice(&ty.to_le_bytes());
    f.extend_from_slice(&status.to_le_bytes());
    f.extend_from_slice(payload);
    f
}

/// One frame as a complete HTTP chunk (`<hex len>\r\n<frame>\r\n`), so it goes out in a
/// single write instead of three small ones (the socket runs with TCP_NODELAY).
fn chunked_frame(level: usize, tx: u32, ty: u32, status: u32, payload: &[u8]) -> Vec<u8> {
    let len = FRAME_HEADER + payload.len();
    let head = format!("{len:x}\r\n");
    let mut c = Vec::with_capacity(head.len() + len + 2);
    c.extend_from_slice(head.as_bytes());
    let mut c = frame_into(c, level, tx, ty, status, payload);
    c.extend_from_slice(b"\r\n");
    c
}

/// Pack a composited ARGB `u32` buffer straight into a single HTTP chunk containing a
/// `WIRE_RGB8_INTERLEAVED` raw tile frame (zero intermediate payload `Vec`).
fn chunked_rgb8_tile_frame(
    level: usize,
    tx: u32,
    ty: u32,
    width: u32,
    height: u32,
    argb: &[u32],
) -> Vec<u8> {
    let n_pix = (width as usize) * (height as usize);
    let payload_len = 16 + n_pix * 3;
    let frame_len = FRAME_HEADER + payload_len;
    let head = format!("{frame_len:x}\r\n");
    let mut c = Vec::with_capacity(head.len() + frame_len + 2);
    c.extend_from_slice(head.as_bytes());
    c.extend_from_slice(&((16 + payload_len) as u32).to_le_bytes());
    c.extend_from_slice(&(level as u32).to_le_bytes());
    c.extend_from_slice(&tx.to_le_bytes());
    c.extend_from_slice(&ty.to_le_bytes());
    c.extend_from_slice(&0u32.to_le_bytes());
    // 16-byte raw image header: [width, height, 3, WIRE_RGB8_INTERLEAVED]
    c.extend_from_slice(&width.to_le_bytes());
    c.extend_from_slice(&height.to_le_bytes());
    c.extend_from_slice(&3u32.to_le_bytes());
    c.extend_from_slice(&WIRE_RGB8_INTERLEAVED.to_le_bytes());
    // Pack ARGB u32 -> tight RGB8 (768 KB for 512x512, 13.6x smaller than 10-ch F32)
    let start = c.len();
    c.resize(start + n_pix * 3, 0);
    let dst = &mut c[start..];
    for (out3, &px) in dst.chunks_exact_mut(3).zip(argb.iter().take(n_pix)) {
        out3[0] = ((px >> 16) & 0xFF) as u8;
        out3[1] = ((px >> 8) & 0xFF) as u8;
        out3[2] = (px & 0xFF) as u8;
    }
    c.extend_from_slice(b"\r\n");
    c
}

/// Pack borrowed `Arc<Vec<u8>>` planes straight into a single HTTP chunk (1 allocation total,
/// eliminating both the `RawTileResult` clone and the intermediate `pack_raw_planes_wire` Vec).
fn chunked_raw_arcs_frame(
    level: usize,
    tx: u32,
    ty: u32,
    width: u32,
    height: u32,
    pixel_type_code: u32,
    is_rgb: bool,
    channels: &[u32],
    planes: &[Arc<Vec<u8>>],
) -> Vec<u8> {
    let n_pix = (width as usize) * (height as usize);
    let n_ch = planes.len() as u32;
    let rgb_fast = is_rgb
        && pixel_type_code == PIXEL_UINT8
        && channels == [0, 1, 2]
        && planes.len() == 3
        && planes[0].len() >= n_pix
        && planes[1].len() >= n_pix
        && planes[2].len() >= n_pix;

    let (wire_code, wire_ch, body_bytes) = if rgb_fast {
        (WIRE_RGB8_INTERLEAVED, 3u32, n_pix * 3)
    } else {
        match pixel_type_code {
            PIXEL_UINT8 => (WIRE_UINT8, n_ch, n_pix * planes.len()),
            PIXEL_UINT16 => (WIRE_UINT16, n_ch, n_pix * 2 * planes.len()),
            _ => (WIRE_FLOAT32, n_ch, n_pix * 4 * planes.len()),
        }
    };

    let payload_len = 16 + body_bytes;
    let frame_len = FRAME_HEADER + payload_len;
    let head = format!("{frame_len:x}\r\n");
    let mut c = Vec::with_capacity(head.len() + frame_len + 2);
    c.extend_from_slice(head.as_bytes());
    c.extend_from_slice(&((16 + payload_len) as u32).to_le_bytes());
    c.extend_from_slice(&(level as u32).to_le_bytes());
    c.extend_from_slice(&tx.to_le_bytes());
    c.extend_from_slice(&ty.to_le_bytes());
    c.extend_from_slice(&0u32.to_le_bytes());
    c.extend_from_slice(&width.to_le_bytes());
    c.extend_from_slice(&height.to_le_bytes());
    c.extend_from_slice(&wire_ch.to_le_bytes());
    c.extend_from_slice(&wire_code.to_le_bytes());

    if rgb_fast {
        let (r, g, b) = (&planes[0][..n_pix], &planes[1][..n_pix], &planes[2][..n_pix]);
        let start = c.len();
        c.resize(start + n_pix * 3, 0);
        let dst = &mut c[start..];
        for i in 0..n_pix {
            dst[i * 3] = r[i];
            dst[i * 3 + 1] = g[i];
            dst[i * 3 + 2] = b[i];
        }
    } else {
        match pixel_type_code {
            PIXEL_UINT8 => {
                for p in planes {
                    c.extend_from_slice(&p[..n_pix]);
                }
            }
            PIXEL_UINT16 => {
                let pb = n_pix * 2;
                #[cfg(target_endian = "little")]
                for p in planes {
                    c.extend_from_slice(&p[..pb]);
                }
                #[cfg(target_endian = "big")]
                for p in planes {
                    for ch in p[..pb].chunks_exact(2) {
                        c.extend_from_slice(&u16::from_ne_bytes([ch[0], ch[1]]).to_le_bytes());
                    }
                }
            }
            PIXEL_FLOAT32 => {
                let pb = n_pix * 4;
                #[cfg(target_endian = "little")]
                for p in planes {
                    c.extend_from_slice(&p[..pb]);
                }
                #[cfg(target_endian = "big")]
                for p in planes {
                    for ch in p[..pb].chunks_exact(4) {
                        c.extend_from_slice(
                            &f32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]).to_le_bytes(),
                        );
                    }
                }
            }
            other => {
                for p in planes {
                    match other {
                        PIXEL_INT8 => {
                            for &b in &p[..n_pix] {
                                c.extend_from_slice(&((b as i8) as f32).to_le_bytes());
                            }
                        }
                        PIXEL_INT16 => {
                            for ch in p[..n_pix * 2].chunks_exact(2) {
                                c.extend_from_slice(
                                    &(i16::from_ne_bytes([ch[0], ch[1]]) as f32).to_le_bytes(),
                                );
                            }
                        }
                        PIXEL_UINT32 => {
                            for ch in p[..n_pix * 4].chunks_exact(4) {
                                c.extend_from_slice(
                                    &(u32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32)
                                        .to_le_bytes(),
                                );
                            }
                        }
                        PIXEL_INT32 => {
                            for ch in p[..n_pix * 4].chunks_exact(4) {
                                c.extend_from_slice(
                                    &(i32::from_ne_bytes([ch[0], ch[1], ch[2], ch[3]]) as f32)
                                        .to_le_bytes(),
                                );
                            }
                        }
                        PIXEL_FLOAT64 => {
                            for ch in p[..n_pix * 8].chunks_exact(8) {
                                let v = f64::from_ne_bytes([
                                    ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7],
                                ]) as f32;
                                c.extend_from_slice(&v.to_le_bytes());
                            }
                        }
                        _ => c.resize(c.len() + n_pix * 4, 0),
                    }
                }
            }
        }
    }
    c.extend_from_slice(b"\r\n");
    c
}

/// 1-shot AVX2+FMA / NEON composited viewport at exact screen resolution.
///
/// Wire layout (little-endian):
/// `[u32 out_w][u32 out_h][u32 flags][u32 level]` followed by `out_w * out_h * 4` RGBA8 bytes.
/// Returns `204 No Content` when `cached_only=1` and any tile misses `TILE_RAM`.
fn viewport_rgba(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return write_error(out, "404 Not Found", &e, keep_alive),
    };
    let meta = slide.meta();
    let level = query_usize(query, "level", 0);
    let Some(lvl) = meta.levels.get(level) else {
        return write_error(out, "400 Bad Request", &format!("Invalid level {level}"), keep_alive);
    };
    let x = query_u32(query, "x", 0).min(lvl.width.saturating_sub(1));
    let y = query_u32(query, "y", 0).min(lvl.height.saturating_sub(1));
    let w = query_u32(query, "w", lvl.width)
        .max(1)
        .min(lvl.width.saturating_sub(x).max(1));
    let h = query_u32(query, "h", lvl.height)
        .max(1)
        .min(lvl.height.saturating_sub(y).max(1));
    let out_w = query_u32(query, "out_w", w).clamp(1, 4096);
    let out_h = query_u32(query, "out_h", h).clamp(1, 4096);
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);
    let cached_only = query_u32(query, "cached_only", 0) != 0;

    let disp = match parse_display(&slide, query) {
        Ok(d) => d,
        Err(e) => return write_error(out, "400 Bad Request", &e, keep_alive),
    };

    // Reuse a tiny global pool (at most 2 buffers, <= 24 MiB each on >=16 GiB RAM, <= 12 MiB on
    // smaller machines) across ALL HTTP connections so 1.5x-DPR viewports (12–17 MiB) pay ZERO
    // VirtualAlloc / OS page-fault / VirtualFree overhead while capping total scratch RAM!
    static VP_POOL: std::sync::OnceLock<parking_lot::Mutex<Vec<Vec<u32>>>> =
        std::sync::OnceLock::new();
    const VP_POOL_MAX_BUFS: usize = 2;
    let vp_pool_max_u32: usize = if qupath_rust_core::cache::detect_system_ram_bytes()
        .is_some_and(|b| b >= 16 * 1024 * 1024 * 1024)
    {
        6 * 1024 * 1024 // 24 MiB per buffer
    } else {
        3 * 1024 * 1024 // 12 MiB per buffer
    };
    let pool = VP_POOL.get_or_init(|| parking_lot::Mutex::new(Vec::new()));

    let n_pix = (out_w as usize) * (out_h as usize);
    let need = 4 + n_pix;
    let mut buf = pool.lock().pop().unwrap_or_default();
    if buf.len() < need {
        buf.resize(need, 0);
    }
    let slice = &mut buf[..need];
    let hit = match state.slides.composite_region_foreground(
        &slide,
        level,
        x,
        y,
        w,
        h,
        z,
        t,
        &disp.ch_indices,
        &disp.mins,
        &disp.maxs,
        &disp.colors,
        disp.invert,
        disp.gamma_op,
        out_w,
        out_h,
        cached_only,
        &mut slice[4..],
    ) {
        Ok(h) => h,
        Err(e) => {
            if buf.capacity() <= vp_pool_max_u32 {
                let mut g = pool.lock();
                if g.len() < VP_POOL_MAX_BUFS {
                    g.push(buf);
                }
            }
            return write_error(out, "400 Bad Request", &e, keep_alive);
        }
    };

    let io_res = if !hit {
        write_no_content(out, keep_alive)
    } else {
        argb_to_rgba_in_place(&mut slice[4..]);
        slice[0] = out_w.to_le();
        slice[1] = out_h.to_le();
        slice[2] = (if cached_only { 1u32 } else { 0u32 }).to_le();
        slice[3] = (level as u32).to_le();
        send_binary(out, bytemuck::cast_slice(slice), keep_alive)
    };
    if buf.capacity() > vp_pool_max_u32 {
        buf.truncate(vp_pool_max_u32);
        buf.shrink_to_fit();
    }
    {
        let mut g = pool.lock();
        if g.len() < VP_POOL_MAX_BUFS {
            g.push(buf);
        }
    }
    io_res?;

    // Trigger non-blocking 1-tile halo prefetch around the viewed tiles (bounded to avoid RAM/CPU storms)
    if !cached_only && level != slide.meta().overview_level && !disp.ch_indices.is_empty()
    {
        let tw = meta.tile_width.max(1);
        let th = meta.tile_height.max(1);
        let (gx, gy) = slide.meta().tiles_grid(level).unwrap_or((1, 1));
        let tx0 = x / tw;
        let ty0 = y / th;
        let tx1 = (x + w - 1) / tw;
        let ty1 = (y + h - 1) / th;
        let high_ram = qupath_rust_core::cache::detect_system_ram_bytes()
            .is_some_and(|b| b >= 32 * 1024 * 1024 * 1024);
        let halo: u32 = 1;
        let px0 = tx0.saturating_sub(halo);
        let py0 = ty0.saturating_sub(halo);
        let px1 = (tx1 + halo).min(gx.saturating_sub(1));
        let py1 = (ty1 + halo).min(gy.saturating_sub(1));
        let n_tiles = ((px1 - px0 + 1) as usize) * ((py1 - py0 + 1) as usize);
        let cap = if high_ram { 36 } else { 20 };
        if n_tiles <= cap {
            state.slides.enqueue_halo_prefetch(
                Arc::clone(&slide),
                level,
                px0,
                py0,
                px1,
                py1,
                z,
                t,
                disp.ch_indices,
            );
        }
    }

    Ok(())
}

/// Extract a 1-shot multi-channel raw viewport directly from `TILE_RAM` / `OVERVIEW_RAM` into
/// planar `WIRE_FLOAT16` (or `WIRE_UINT8`/`WIRE_UINT16`/`WIRE_RGB8_INTERLEAVED`, with automatic
/// `WIRE_FLOAT32` fallback if any float value exceeds `65000.0`). Used by the frontend WebGL2
/// shader when Brightness/Contrast is open so EVERY B&C slider drag, channel visibility toggle,
/// Auto, Reset, Grayscale, Gamma, and Invert at 1:1 zoom runs at 0 ms / 0 network on the GPU.
fn viewport_raw(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    use rayon::prelude::*;

    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return write_error(out, "404 Not Found", &e, keep_alive),
    };
    let meta = slide.meta();
    let level = query_usize(query, "level", 0);
    let Some(lvl) = meta.levels.get(level) else {
        return write_error(out, "400 Bad Request", "Invalid pyramid level", keep_alive);
    };
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);
    if z >= meta.size_z || t >= meta.size_t {
        return write_error(out, "400 Bad Request", "z/t out of range", keep_alive);
    }
    let mut channels = match parse_channels_param(query, meta.size_c) {
        Ok(v) => v,
        Err(e) => return write_error(out, "400 Bad Request", &e, keep_alive),
    };
    if channels.is_empty() {
        channels = (0..meta.size_c.min(16)).collect();
    }
    if channels.len() > 16 {
        channels.truncate(16);
    }
    let x = query_u32(query, "x", 0).min(lvl.width.saturating_sub(1));
    let y = query_u32(query, "y", 0).min(lvl.height.saturating_sub(1));
    let w = query_u32(query, "w", lvl.width).max(1).min(lvl.width.saturating_sub(x).max(1));
    let h = query_u32(query, "h", lvl.height).max(1).min(lvl.height.saturating_sub(y).max(1));
    let out_w = query_u32(query, "out_w", w).clamp(1, 1600);
    let out_h = query_u32(query, "out_h", h).clamp(1, 1600);

    let tw = meta.tile_width.max(1);
    let th = meta.tile_height.max(1);
    let tx0 = x / tw;
    let ty0 = y / th;
    let tx1 = (x + w - 1) / tw;
    let ty1 = (y + h - 1) / th;
    let grid_w = (tx1 - tx0 + 1) as usize;
    let grid_h = (ty1 - ty0 + 1) as usize;
    if grid_w.saturating_mul(grid_h) > 64 {
        return write_error(
            out,
            "400 Bad Request",
            "viewport-raw region spans too many tiles (>64)",
            keep_alive,
        );
    }

    qupath_rust_core::init_rayon_once();
    let coords: Vec<(u32, u32)> = (ty0..=ty1)
        .flat_map(|ty| (tx0..=tx1).map(move |tx| (tx, ty)))
        .collect();
    let tiles_res: Result<Vec<_>, String> = coords
        .into_par_iter()
        .map(|(tx, ty)| {
            state
                .slides
                .read_tile_arcs_foreground(&slide, level, tx, ty, z, t, &channels)
        })
        .collect();
    let tiles = match tiles_res {
        Ok(v) => v,
        Err(e) => return write_error(out, "500 Internal Server Error", &e, keep_alive),
    };
    let Some(first) = tiles.first() else {
        return write_error(out, "500 Internal Server Error", "no tiles returned", keep_alive);
    };
    let ptype = first.pixel_type_code;
    let is_rgb = first.is_rgb;
    let n_ch = channels.len();
    let ow = out_w as usize;
    let oh = out_h as usize;
    let n_pix = ow * oh;

    // Precompute source (tile_col, local_x) and (tile_row, local_y) with center sampling
    let x_map: Vec<(usize, usize)> = (0..ow)
        .map(|ox| {
            let sx = x + (((ox as f64 + 0.5) * (w as f64) / (ow as f64)) as u32).min(w - 1);
            let tcol = (sx / tw - tx0) as usize;
            let lx = (sx % tw) as usize;
            (tcol, lx)
        })
        .collect();
    let y_map: Vec<(usize, usize)> = (0..oh)
        .map(|oy| {
            let sy = y + (((oy as f64 + 0.5) * (h as f64) / (oh as f64)) as u32).min(h - 1);
            let trow = (sy / th - ty0) as usize;
            let ly = (sy % th) as usize;
            (trow, ly)
        })
        .collect();

    let mut body: Vec<u8>;
    if is_rgb && ptype == PIXEL_UINT8 && n_ch >= 3 {
        body = vec![0u8; 16 + n_pix * 3];
        body[0..4].copy_from_slice(&out_w.to_le_bytes());
        body[4..8].copy_from_slice(&out_h.to_le_bytes());
        body[8..12].copy_from_slice(&3u32.to_le_bytes());
        body[12..16].copy_from_slice(&WIRE_RGB8_INTERLEAVED.to_le_bytes());
        body[16..]
            .par_chunks_mut(ow * 3)
            .enumerate()
            .for_each(|(oy, dst_row)| {
                let (trow, ly) = y_map[oy];
                for (ox, &(tcol, lx)) in x_map.iter().enumerate() {
                    let tile = &tiles[trow * grid_w + tcol];
                    let tw_act = tile.width as usize;
                    let idx_px = ly.min(tile.height.saturating_sub(1) as usize) * tw_act
                        + lx.min(tw_act.saturating_sub(1));
                    let d = ox * 3;
                    dst_row[d] = *tile.planes[0].get(idx_px).unwrap_or(&0);
                    dst_row[d + 1] = *tile.planes[1].get(idx_px).unwrap_or(&0);
                    dst_row[d + 2] = *tile.planes[2].get(idx_px).unwrap_or(&0);
                }
            });
    } else if ptype == PIXEL_UINT8 {
        body = vec![0u8; 16 + n_pix * n_ch];
        body[0..4].copy_from_slice(&out_w.to_le_bytes());
        body[4..8].copy_from_slice(&out_h.to_le_bytes());
        body[8..12].copy_from_slice(&(n_ch as u32).to_le_bytes());
        body[12..16].copy_from_slice(&WIRE_UINT8.to_le_bytes());
        body[16..]
            .par_chunks_mut(n_pix)
            .enumerate()
            .for_each(|(ci, dst_plane)| {
                for (oy, &(trow, ly)) in y_map.iter().enumerate() {
                    let dst_row = &mut dst_plane[oy * ow..(oy + 1) * ow];
                    for (ox, &(tcol, lx)) in x_map.iter().enumerate() {
                        let tile = &tiles[trow * grid_w + tcol];
                        let tw_act = tile.width as usize;
                        let idx_px = ly.min(tile.height.saturating_sub(1) as usize) * tw_act
                            + lx.min(tw_act.saturating_sub(1));
                        dst_row[ox] = *tile.planes[ci].get(idx_px).unwrap_or(&0);
                    }
                }
            });
    } else if ptype == PIXEL_UINT16 || ptype == PIXEL_FLOAT16 {
        let wire_pt = if ptype == PIXEL_UINT16 {
            WIRE_UINT16
        } else {
            WIRE_FLOAT16
        };
        body = vec![0u8; 16 + n_pix * n_ch * 2];
        body[0..4].copy_from_slice(&out_w.to_le_bytes());
        body[4..8].copy_from_slice(&out_h.to_le_bytes());
        body[8..12].copy_from_slice(&(n_ch as u32).to_le_bytes());
        body[12..16].copy_from_slice(&wire_pt.to_le_bytes());
        body[16..]
            .par_chunks_mut(n_pix * 2)
            .enumerate()
            .for_each(|(ci, dst_plane)| {
                for (oy, &(trow, ly)) in y_map.iter().enumerate() {
                    let dst_row = &mut dst_plane[oy * ow * 2..(oy + 1) * ow * 2];
                    for (ox, &(tcol, lx)) in x_map.iter().enumerate() {
                        let tile = &tiles[trow * grid_w + tcol];
                        let tw_act = tile.width as usize;
                        let off = (ly.min(tile.height.saturating_sub(1) as usize) * tw_act
                            + lx.min(tw_act.saturating_sub(1)))
                            * 2;
                        let src = &tile.planes[ci];
                        if off + 2 <= src.len() {
                            dst_row[ox * 2] = src[off];
                            dst_row[ox * 2 + 1] = src[off + 1];
                        }
                    }
                }
            });
    } else {
        // Float32 or other numeric types -> pack compact F16 (2 B/px/ch, native WebGL2 R16F linear)
        // with automatic fallback to lossless F32 if any finite sample exceeds F16 range (>65000).
        #[inline(always)]
        fn sample_as_f32(src: &[u8], idx_px: usize, ptype: u32) -> f32 {
            match ptype {
                PIXEL_FLOAT32 => {
                    let off = idx_px * 4;
                    if off + 4 <= src.len() {
                        f32::from_ne_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]])
                    } else {
                        0.0
                    }
                }
                PIXEL_INT16 => {
                    let off = idx_px * 2;
                    if off + 2 <= src.len() {
                        i16::from_ne_bytes([src[off], src[off + 1]]) as f32
                    } else {
                        0.0
                    }
                }
                PIXEL_INT8 => src.get(idx_px).map(|&b| (b as i8) as f32).unwrap_or(0.0),
                PIXEL_UINT32 => {
                    let off = idx_px * 4;
                    if off + 4 <= src.len() {
                        u32::from_ne_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]) as f32
                    } else {
                        0.0
                    }
                }
                PIXEL_INT32 => {
                    let off = idx_px * 4;
                    if off + 4 <= src.len() {
                        i32::from_ne_bytes([src[off], src[off + 1], src[off + 2], src[off + 3]]) as f32
                    } else {
                        0.0
                    }
                }
                PIXEL_FLOAT64 => {
                    let off = idx_px * 8;
                    if off + 8 <= src.len() {
                        f64::from_ne_bytes([
                            src[off],
                            src[off + 1],
                            src[off + 2],
                            src[off + 3],
                            src[off + 4],
                            src[off + 5],
                            src[off + 6],
                            src[off + 7],
                        ]) as f32
                    } else {
                        0.0
                    }
                }
                _ => 0.0,
            }
        }

        let overflow = AtomicBool::new(false);
        body = vec![0u8; 16 + n_pix * n_ch * 2];
        body[0..4].copy_from_slice(&out_w.to_le_bytes());
        body[4..8].copy_from_slice(&out_h.to_le_bytes());
        body[8..12].copy_from_slice(&(n_ch as u32).to_le_bytes());
        body[12..16].copy_from_slice(&WIRE_FLOAT16.to_le_bytes());
        body[16..]
            .par_chunks_mut(n_pix * 2)
            .enumerate()
            .for_each(|(ci, dst_plane)| {
                let mut local_ov = false;
                for (oy, &(trow, ly)) in y_map.iter().enumerate() {
                    let dst_row = &mut dst_plane[oy * ow * 2..(oy + 1) * ow * 2];
                    for (ox, &(tcol, lx)) in x_map.iter().enumerate() {
                        let tile = &tiles[trow * grid_w + tcol];
                        let tw_act = tile.width as usize;
                        let idx_px = ly.min(tile.height.saturating_sub(1) as usize) * tw_act
                            + lx.min(tw_act.saturating_sub(1));
                        let v = sample_as_f32(&tile.planes[ci], idx_px, ptype);
                        if v.is_finite() && v.abs() > 65_000.0 {
                            local_ov = true;
                        }
                        let bits = f32_to_f16_bits(v).to_le_bytes();
                        dst_row[ox * 2] = bits[0];
                        dst_row[ox * 2 + 1] = bits[1];
                    }
                }
                if local_ov {
                    overflow.store(true, Ordering::Relaxed);
                }
            });

        if overflow.load(Ordering::Relaxed) {
            body = vec![0u8; 16 + n_pix * n_ch * 4];
            body[0..4].copy_from_slice(&out_w.to_le_bytes());
            body[4..8].copy_from_slice(&out_h.to_le_bytes());
            body[8..12].copy_from_slice(&(n_ch as u32).to_le_bytes());
            body[12..16].copy_from_slice(&WIRE_FLOAT32.to_le_bytes());
            body[16..]
                .par_chunks_mut(n_pix * 4)
                .enumerate()
                .for_each(|(ci, dst_plane)| {
                    for (oy, &(trow, ly)) in y_map.iter().enumerate() {
                        let dst_row = &mut dst_plane[oy * ow * 4..(oy + 1) * ow * 4];
                        for (ox, &(tcol, lx)) in x_map.iter().enumerate() {
                            let tile = &tiles[trow * grid_w + tcol];
                            let tw_act = tile.width as usize;
                            let idx_px = ly.min(tile.height.saturating_sub(1) as usize) * tw_act
                                + lx.min(tw_act.saturating_sub(1));
                            let v = sample_as_f32(&tile.planes[ci], idx_px, ptype);
                            let b = v.to_le_bytes();
                            let d = ox * 4;
                            dst_row[d..d + 4].copy_from_slice(&b);
                        }
                    }
                });
        }
    }

    send_binary(out, &body, keep_alive)
}

/// Stream AVX2+FMA / NEON composited `RGB8` tiles (`768 KB` per 512×512 tile) over one chunked
/// response using the already-warm global Rayon pool (zero OS thread spawning per request).
fn stream_rgb_tile_batch(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return write_error(out, "404 Not Found", &e, keep_alive),
    };
    let tiles = match parse_tiles(query) {
        Ok(t) => t,
        Err(e) => return write_error(out, "400 Bad Request", &e, keep_alive),
    };
    let disp = match parse_display(&slide, query) {
        Ok(d) => d,
        Err(e) => return write_error(out, "400 Bad Request", &e, keep_alive),
    };
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);

    write_head(
        out,
        "200 OK",
        "application/octet-stream",
        "Transfer-Encoding: chunked\r\n",
        keep_alive,
    )?;

    qupath_rust_core::init_rayon_once();
    let cancel = AtomicBool::new(false);
    let next = AtomicUsize::new(0);
    let workers = tiles.len().min((rayon::current_num_threads() / 2).clamp(2, 8));
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(workers * 2);
    let meta = slide.meta();

    let io = rayon::scope(|s| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (cancel, next, tiles, slide, disp) = (&cancel, &next, &tiles, &slide, &disp);
            let mgr = &state.slides;
            s.spawn(move |_| {
                let mut argb: Vec<u32> = Vec::new();
                loop {
                    if cancel.load(Ordering::Relaxed) {
                        break;
                    }
                    let i = next.fetch_add(1, Ordering::Relaxed);
                    let Some(&(level, tx_i, ty_i)) = tiles.get(i) else {
                        break;
                    };
                    let f = match meta.levels.get(level) {
                        Some(lvl) => {
                            let tw = meta.tile_width.max(1);
                            let th = meta.tile_height.max(1);
                            let x0 = tx_i.saturating_mul(tw);
                            let y0 = ty_i.saturating_mul(th);
                            if x0 >= lvl.width || y0 >= lvl.height {
                                chunked_frame(
                                    level,
                                    tx_i,
                                    ty_i,
                                    1,
                                    format!("tile ({tx_i},{ty_i}) out of bounds for level {level}")
                                        .as_bytes(),
                                )
                            } else {
                                let aw = lvl.width.saturating_sub(x0).min(tw);
                                let ah = lvl.height.saturating_sub(y0).min(th);
                                let npix = (aw as usize) * (ah as usize);
                                if argb.len() < npix {
                                    argb.resize(npix, 0);
                                }
                                match mgr.composite_region_foreground(
                                    slide,
                                    level,
                                    x0,
                                    y0,
                                    aw,
                                    ah,
                                    z,
                                    t,
                                    &disp.ch_indices,
                                    &disp.mins,
                                    &disp.maxs,
                                    &disp.colors,
                                    disp.invert,
                                    disp.gamma_op,
                                    aw,
                                    ah,
                                    false,
                                    &mut argb[..npix],
                                ) {
                                    Ok(_) => chunked_rgb8_tile_frame(
                                        level,
                                        tx_i,
                                        ty_i,
                                        aw,
                                        ah,
                                        &argb[..npix],
                                    ),
                                    Err(e) => chunked_frame(level, tx_i, ty_i, 1, e.as_bytes()),
                                }
                            }
                        }
                        None => chunked_frame(
                            level,
                            tx_i,
                            ty_i,
                            1,
                            format!("Invalid level {level}").as_bytes(),
                        ),
                    };
                    if tx.send(f).is_err() {
                        break;
                    }
                }
            });
        }
        drop(tx);
        for f in rx {
            if let Err(e) = out.write_all(&f) {
                cancel.store(true, Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok(())
    });
    io?;
    out.write_all(b"0\r\n\r\n")?;
    out.flush()
}

fn stream_tile_batch(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return write_error(out, "404 Not Found", &e, keep_alive),
    };
    let tiles = match parse_tiles(query) {
        Ok(t) => t,
        Err(e) => return write_error(out, "400 Bad Request", &e, keep_alive),
    };
    let channels = match parse_channels_param(query, slide.meta().size_c) {
        Ok(c) => c,
        Err(e) => return write_error(out, "400 Bad Request", &e, keep_alive),
    };
    let z = query_u32(query, "z", 0);
    let t = query_u32(query, "t", 0);

    write_head(
        out,
        "200 OK",
        "application/octet-stream",
        "Transfer-Encoding: chunked\r\n",
        keep_alive,
    )?;

    qupath_rust_core::init_rayon_once();
    let cancel = AtomicBool::new(false);
    let next = AtomicUsize::new(0);
    let workers = tiles.len().min((rayon::current_num_threads() / 2).clamp(2, 8));
    // Small bound keeps decoded-but-unsent tiles (several MB each) from piling up.
    let (tx, rx) = mpsc::sync_channel::<Vec<u8>>(workers);

    let io = rayon::scope(|s| {
        for _ in 0..workers {
            let tx = tx.clone();
            let (cancel, next, tiles, slide, channels) =
                (&cancel, &next, &tiles, &slide, &channels);
            let mgr = &state.slides;
            s.spawn(move |_| loop {
                if cancel.load(Ordering::Relaxed) {
                    break;
                }
                let i = next.fetch_add(1, Ordering::Relaxed);
                let Some(&(level, x, y)) = tiles.get(i) else {
                    break;
                };
                let f = match mgr.read_tile_foreground_arcs(slide, level, x, y, z, t, channels) {
                    Ok(tile) => chunked_raw_arcs_frame(
                        level,
                        x,
                        y,
                        tile.width,
                        tile.height,
                        tile.pixel_type_code,
                        tile.is_rgb,
                        channels,
                        &tile.planes,
                    ),
                    Err(e) => chunked_frame(level, x, y, 1, e.as_bytes()),
                };
                if tx.send(f).is_err() {
                    break;
                }
            });
        }
        drop(tx);
        for f in rx {
            if let Err(e) = out.write_all(&f) {
                // Client moved on (aborted the stream): stop decoding the rest. Leaving the loop
                // drops the receiver, so workers blocked in `send` return at once.
                cancel.store(true, Ordering::Relaxed);
                return Err(e);
            }
        }
        Ok(())
    });
    io?;
    out.write_all(b"0\r\n\r\n")?;
    out.flush()
}

/// Binary cell outlines (zero per-cell `Vec` allocations for `ROI_POLYGON`).
///
/// Layout (all little-endian, 4-byte aligned):
/// `[u32 count][u32 truncated][u32 n_classes]`, then per class `[u32 color_argb][u32 name_len][name utf8, padded to 4]`,
/// then per cell `[u32 idx][u8 kind][u8 0][i16 class][u32 color_argb][u32 n_roi][u32 n_nucleus]`
/// followed by `n_roi` and `n_nucleus` `(f32 x, f32 y)` pairs.
/// `kind`: 0 detection, 1 cell, 2 tile. `class` indexes the class table, -1 = unclassified.
fn cells_vector_bin(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return write_error(out, "404 Not Found", &e, keep_alive),
    };
    let meta = slide.meta();
    let min_x = query_f32(query, "min_x", 0.0);
    let min_y = query_f32(query, "min_y", 0.0);
    let max_x = query_f32(query, "max_x", meta.width as f32);
    let max_y = query_f32(query, "max_y", meta.height as f32);
    let z = query_i32(query, "z", 0);
    let t = query_i32(query, "t", 0);
    let max_hits = query_usize(query, "max", 8000).clamp(1, 50_000);

    let mut buf: Vec<u8> = Vec::new();
    let push = |b: &mut Vec<u8>, v: u32| b.extend_from_slice(&v.to_le_bytes());

    let _pin = slide.pin_store();
    let store_opt = slide.store.read().clone();
    let Some(store) = store_opt else {
        for v in [0u32, 0, 0] {
            push(&mut buf, v);
        }
        return send_binary(out, &buf, keep_alive);
    };

    let det_mask: u32 = (1u32 << KIND_DETECTION) | (1u32 << KIND_CELL) | (1u32 << KIND_TILE);
    let (indices, truncated) =
        store.query_rect(min_x, min_y, max_x, max_y, z, t, det_mask, max_hits);
    let objs = store.objects();
    let verts = store.verts_seg();
    let live = slide.live.read();

    push(&mut buf, indices.len() as u32);
    push(&mut buf, truncated as u32);
    push(&mut buf, live.classes.len() as u32);
    for c in &live.classes {
        push(&mut buf, c.color as u32);
        let name = c.name.as_bytes();
        push(&mut buf, name.len() as u32);
        buf.extend_from_slice(name);
        while buf.len() % 4 != 0 {
            buf.push(0);
        }
    }

    const UNCLASSIFIED: u32 = 0xFFFF_3333;
    buf.reserve(indices.len() * 28 * 8);
    let mut fallback_roi: Vec<[f32; 2]> = Vec::new();
    let mut fallback_nuc: Vec<[f32; 2]> = Vec::new();

    for idx in indices {
        let i = idx as usize;
        let o = &objs[i];
        let cidx = live
            .object_class_overrides
            .get(i)
            .copied()
            .unwrap_or(o.class_idx);
        let class_ok =
            cidx >= 0 && cidx <= i16::MAX as i32 && (cidx as usize) < live.classes.len();
        let color = if class_ok {
            live.classes[cidx as usize].color as u32
        } else if (o.obj_flags & 2) != 0 {
            o.color as u32
        } else {
            UNCLASSIFIED
        };

        // Fast zero-allocation slice directly from mmap'd/overlay `store.verts_seg()` for ROI_POLYGON (99.9%)
        let roi_slice: Option<&[f32]> = if o.roi_kind == ROI_POLYGON {
            let off = o.roi_off as usize;
            let len = (o.roi_len as usize) & !1;
            if len >= 6 {
                Some(verts.get_range(off, len).unwrap_or(&[]))
            } else {
                Some(&[])
            }
        } else {
            let (rings, _) = extract_object_rings(&store, o);
            fallback_roi = rings.into_iter().next().unwrap_or_default();
            None
        };

        let nuc_slice: Option<&[f32]> = if o.kind != KIND_CELL || o.nuc_kind == ROI_NONE {
            Some(&[])
        } else if o.nuc_kind == ROI_POLYGON {
            let off = o.nuc_off as usize;
            let len = (o.nuc_len as usize) & !1;
            if len >= 6 {
                Some(verts.get_range(off, len).unwrap_or(&[]))
            } else {
                Some(&[])
            }
        } else {
            fallback_nuc = extract_nucleus_ring(&store, o).unwrap_or_default();
            None
        };

        let n_roi = match roi_slice {
            Some(s) => s.len() / 2,
            None => fallback_roi.len(),
        };
        let n_nuc = match nuc_slice {
            Some(s) => s.len() / 2,
            None => fallback_nuc.len(),
        };
        let kind: u8 = match o.kind {
            k if k == KIND_CELL => 1,
            k if k == KIND_TILE => 2,
            _ => 0,
        };

        push(&mut buf, idx as u32);
        buf.push(kind);
        buf.push(0);
        buf.extend_from_slice(&(if class_ok { cidx as i16 } else { -1i16 }).to_le_bytes());
        push(&mut buf, color);
        push(&mut buf, n_roi as u32);
        push(&mut buf, n_nuc as u32);

        #[cfg(target_endian = "little")]
        {
            match roi_slice {
                Some(s) => buf.extend_from_slice(bytemuck::cast_slice(s)),
                None => buf.extend_from_slice(bytemuck::cast_slice(&fallback_roi)),
            }
            match nuc_slice {
                Some(s) => buf.extend_from_slice(bytemuck::cast_slice(s)),
                None => buf.extend_from_slice(bytemuck::cast_slice(&fallback_nuc)),
            }
        }
        #[cfg(target_endian = "big")]
        {
            match roi_slice {
                Some(s) => {
                    for &v in s {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                None => {
                    for p in &fallback_roi {
                        buf.extend_from_slice(&p[0].to_le_bytes());
                        buf.extend_from_slice(&p[1].to_le_bytes());
                    }
                }
            }
            match nuc_slice {
                Some(s) => {
                    for &v in s {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                None => {
                    for p in &fallback_nuc {
                        buf.extend_from_slice(&p[0].to_le_bytes());
                        buf.extend_from_slice(&p[1].to_le_bytes());
                    }
                }
            }
        }
    }
    drop(live);
    send_binary(out, &buf, keep_alive)
}

fn write_http_chunk(out: &mut TcpStream, bytes: &[u8]) -> std::io::Result<()> {
    if bytes.is_empty() {
        return Ok(());
    }
    let head = format!("{:x}\r\n", bytes.len());
    out.write_all(head.as_bytes())?;
    out.write_all(bytes)?;
    out.write_all(b"\r\n")
}

#[inline]
fn push_uuid_ascii(dst: &mut String, hi: u64, lo: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut b = [0u8; 36];
    let hi_b = hi.to_be_bytes();
    let lo_b = lo.to_be_bytes();
    let mut all = [0u8; 16];
    all[..8].copy_from_slice(&hi_b);
    all[8..].copy_from_slice(&lo_b);
    let mut p = 0usize;
    for (i, &byte) in all.iter().enumerate() {
        if i == 4 || i == 6 || i == 8 || i == 10 {
            b[p] = b'-';
            p += 1;
        }
        b[p] = HEX[(byte >> 4) as usize];
        b[p + 1] = HEX[(byte & 0x0F) as usize];
        p += 2;
    }
    // Safety: all 36 bytes are ASCII hex digits and '-'.
    dst.push_str(unsafe { std::str::from_utf8_unchecked(&b) });
}

fn csv_escape_owned(s: &str) -> String {
    if s.contains(',') || s.contains('"') || s.contains('\n') || s.contains('\r') {
        format!("\"{}\"", s.replace('"', "\"\""))
    } else {
        s.to_string()
    }
}

/// Rayon-parallel, zero-per-float-allocation chunked streaming CSV export.
/// Formats 417k cells x 220 columns across all CPU cores in bounded waves (~50x faster than
/// single-threaded `format!()` while capping peak scratch RAM to ~30 MiB instead of 775 MiB).
#[inline(always)]
fn push_f32_csv(s: &mut String, v: f32, blank_non_finite: bool) {
    use std::fmt::Write as _;
    if !v.is_finite() {
        if !blank_non_finite {
            let _ = write!(s, "{v}");
        }
        return;
    }
    if v == 0.0 {
        if v.is_sign_negative() {
            s.push_str("-0");
        } else {
            s.push('0');
        }
        return;
    }
    if v.fract() == 0.0 && (-16_777_216.0..=16_777_216.0).contains(&v) {
        let mut n = v as i32;
        if n < 0 {
            s.push('-');
            n = -n;
        }
        let mut tmp = [0u8; 12];
        let mut k = tmp.len();
        while n > 0 {
            k -= 1;
            tmp[k] = b'0' + (n % 10) as u8;
            n /= 10;
        }
        // SAFETY: `tmp[k..]` contains only ASCII digits '0'..='9'.
        s.push_str(unsafe { std::str::from_utf8_unchecked(&tmp[k..]) });
        return;
    }
    let _ = write!(s, "{v}");
}

fn stream_export_csv(
    out: &mut TcpStream,
    state: &AppState,
    idx: usize,
    query: &str,
    keep_alive: bool,
) -> std::io::Result<()> {
    use qupath_rust_core::qpdata::KIND_ANNOTATION;
    use rayon::prelude::*;
    use std::collections::{BTreeSet, HashMap, HashSet};
    use std::fmt::Write as _;

    let slide = match state.slides.get_or_open_slide(idx) {
        Ok(s) => s,
        Err(e) => return write_error(out, "404 Not Found", &e, keep_alive),
    };
    let kind = query_param(query, "kind").unwrap_or_else(|| "cells".to_string());

    let safe_name: String = slide
        .entry
        .name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    let filename = format!("{safe_name}_{kind}.csv");

    if kind == "annotations" {
        // Build the compact annotations CSV while holding `live.read()`, then drop all locks
        // BEFORE writing any bytes to the socket so a slow/stalled client never blocks edits/saves.
        let buf = {
            let _pin = slide.pin_store();
            let live = slide.live.read();
            let mut meas_cols: BTreeSet<String> = BTreeSet::new();
            for ann in &live.annotations {
                for (k, _) in &ann.measurements {
                    meas_cols.insert(k.clone());
                }
            }
            let meas_vec: Vec<String> = meas_cols.into_iter().collect();
            let mut buf = String::with_capacity(4096);
            buf.push_str("Object ID,Kind,Name,Class,Centroid X px,Centroid Y px,Area px");
            for col in &meas_vec {
                buf.push(',');
                buf.push_str(&csv_escape_owned(col));
            }
            buf.push('\n');
            for ann in &live.annotations {
                let map: HashMap<&str, f32> = ann
                    .measurements
                    .iter()
                    .map(|(k, v)| (k.as_str(), *v))
                    .collect();
                buf.push_str(&csv_escape_owned(&ann.id));
                buf.push_str(",annotation,");
                buf.push_str(&csv_escape_owned(ann.name.as_deref().unwrap_or("")));
                buf.push(',');
                buf.push_str(&csv_escape_owned(ann.class_name.as_deref().unwrap_or("")));
                let _ = write!(buf, ",{},{},{}", ann.centroid[0], ann.centroid[1], ann.area_px);
                for col in &meas_vec {
                    buf.push(',');
                    if let Some(&v) = map.get(col.as_str()) {
                        if v.is_finite() {
                            let _ = write!(buf, "{v}");
                        }
                    }
                }
                buf.push('\n');
            }
            buf
        };
        write_head(
            out,
            "200 OK",
            "text/csv; charset=utf-8",
            &format!("Content-Disposition: attachment; filename=\"{filename}\"\r\nTransfer-Encoding: chunked\r\n"),
            keep_alive,
        )?;
        write_http_chunk(out, buf.as_bytes())?;
        out.write_all(b"0\r\n\r\n")?;
        return out.flush();
    }

    // Snapshot lightweight metadata/overrides into owned buffers and release `store_meta`, `live`,
    // and `_pin` BEFORE writing any bytes to the socket. `store_opt` (`Arc<QpRustStore>`) keeps the
    // mmap alive independently while streaming so edits, overlays, and saves never stall on TCP I/O.
    let (store_opt, header, schema_col_maps, escaped_classes, escaped_names, overrides, n_meas_cols) = {
        let _pin = slide.pin_store();
        let store_guard = slide.store.read();
        let meta = slide.store_meta.read();
        let live = slide.live.read();
        let store_opt = store_guard.clone();

        let mut meas_cols: Vec<String> = Vec::new();
        let mut seen: HashSet<&str> = HashSet::new();
        for sc in &meta.measSchemas {
            for col in sc {
                if seen.insert(col.as_str()) {
                    meas_cols.push(col.clone());
                }
            }
        }
        let mut header = String::with_capacity(128 + meas_cols.len() * 24);
        header.push_str("Object ID,Kind,Name,Class,Centroid X px,Centroid Y px,Area px");
        for col in &meas_cols {
            header.push(',');
            header.push_str(&csv_escape_owned(col));
        }
        header.push('\n');

        let schema_col_maps: Vec<Vec<Option<usize>>> = meta
            .measSchemas
            .iter()
            .map(|sc| {
                let idx_map: HashMap<&str, usize> =
                    sc.iter().enumerate().map(|(i, s)| (s.as_str(), i)).collect();
                meas_cols
                    .iter()
                    .map(|col| idx_map.get(col.as_str()).copied())
                    .collect()
            })
            .collect();
        let escaped_classes: Vec<String> = live
            .classes
            .iter()
            .map(|c| csv_escape_owned(&c.name))
            .collect();
        let escaped_names: Vec<String> = meta
            .names
            .iter()
            .map(|n| csv_escape_owned(n))
            .collect();
        let overrides = if store_opt
            .as_ref()
            .is_some_and(|s| live.object_class_overrides.len() == s.objects().len())
        {
            live.object_class_overrides.clone()
        } else {
            Vec::new()
        };
        let n_meas_cols = meas_cols.len();
        (
            store_opt,
            header,
            schema_col_maps,
            escaped_classes,
            escaped_names,
            overrides,
            n_meas_cols,
        )
    };

    write_head(
        out,
        "200 OK",
        "text/csv; charset=utf-8",
        &format!("Content-Disposition: attachment; filename=\"{filename}\"\r\nTransfer-Encoding: chunked\r\n"),
        keep_alive,
    )?;
    write_http_chunk(out, header.as_bytes())?;

    if let Some(ref store) = store_opt {
        qupath_rust_core::init_rayon_once();
        let objs = store.objects();
        let meas_buf = store.meas_seg();
        let has_ov = overrides.len() == objs.len();
        let est_row_bytes = 96 + n_meas_cols * 9;
        let kind_str = |k: u8| -> &'static str {
            match k {
                KIND_ANNOTATION => "annotation",
                KIND_CELL => "cell",
                KIND_DETECTION => "detection",
                KIND_TILE => "tile",
                _ => "object",
            }
        };

        const WAVE_OBJS: usize = 32_768;
        const PAR_CHUNK: usize = 2_048;
        // Double-buffered pipeline: Rayon formats wave N+1 while the socket sends wave N.
        let cancel = AtomicBool::new(false);
        let (tx, rx) = mpsc::sync_channel::<Vec<String>>(2);
        let io_res: std::io::Result<()> = std::thread::scope(|scope| {
            let prod_cancel = &cancel;
            let prod_objs = objs;
            let prod_meas = meas_buf;
            let prod_ov = &overrides;
            let prod_cls = &escaped_classes;
            let prod_names = &escaped_names;
            let prod_maps = &schema_col_maps;
            scope.spawn(move || {
                let mut start = 0usize;
                while start < prod_objs.len() && !prod_cancel.load(Ordering::Relaxed) {
                    let end = (start + WAVE_OBJS).min(prod_objs.len());
                    let wave_chunks: Vec<String> = (start..end)
                        .step_by(PAR_CHUNK)
                        .collect::<Vec<_>>()
                        .into_par_iter()
                        .map(|c_start| {
                            let c_end = (c_start + PAR_CHUNK).min(end);
                            let mut s = String::with_capacity((c_end - c_start) * est_row_bytes);
                            for i in c_start..c_end {
                                let o = &prod_objs[i];
                                if !matches!(o.kind, KIND_CELL | KIND_DETECTION | KIND_TILE) {
                                    continue;
                                }
                                let cidx = if has_ov { prod_ov[i] } else { o.class_idx };
                                let cname = if cidx >= 0 {
                                    prod_cls.get(cidx as usize).map(|v| v.as_str()).unwrap_or("")
                                } else {
                                    ""
                                };
                                let name = if o.name_idx >= 0 {
                                    prod_names.get(o.name_idx as usize).map(|v| v.as_str()).unwrap_or("")
                                } else {
                                    ""
                                };
                                push_uuid_ascii(&mut s, o.uuid_hi, o.uuid_lo);
                                s.push(',');
                                s.push_str(kind_str(o.kind));
                                s.push(',');
                                s.push_str(name);
                                s.push(',');
                                s.push_str(cname);
                                s.push(',');
                                push_f32_csv(&mut s, o.centroid_x, false);
                                s.push(',');
                                push_f32_csv(&mut s, o.centroid_y, false);
                                s.push(',');
                                push_f32_csv(&mut s, o.area, false);

                                if o.meas_schema_idx >= 0
                                    && (o.meas_schema_idx as usize) < prod_maps.len()
                                {
                                    let cmap = &prod_maps[o.meas_schema_idx as usize];
                                    let m_row = prod_meas
                                        .get_range(o.meas_off as usize, o.meas_len as usize)
                                        .unwrap_or(&[]);
                                    for &src_col in cmap {
                                        s.push(',');
                                        if let Some(sc_idx) = src_col {
                                            if let Some(&v) = m_row.get(sc_idx) {
                                                push_f32_csv(&mut s, v, true);
                                            }
                                        }
                                    }
                                } else {
                                    for _ in 0..n_meas_cols {
                                        s.push(',');
                                    }
                                }
                                s.push('\n');
                            }
                            s
                        })
                        .collect();
                    if tx.send(wave_chunks).is_err() {
                        break;
                    }
                    start = end;
                }
            });

            for wave_chunks in rx {
                for chunk in wave_chunks {
                    if let Err(e) = write_http_chunk(out, chunk.as_bytes()) {
                        cancel.store(true, Ordering::Relaxed);
                        return Err(e);
                    }
                }
            }
            Ok(())
        });
        io_res?;
    }

    out.write_all(b"0\r\n\r\n")?;
    out.flush()
}

fn send_binary(out: &mut TcpStream, body: &[u8], keep_alive: bool) -> std::io::Result<()> {
    write_head(
        out,
        "200 OK",
        "application/octet-stream",
        &format!("Content-Length: {}\r\n", body.len()),
        keep_alive,
    )?;
    out.write_all(body)?;
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_tile_lists() {
        assert_eq!(
            parse_tiles("tiles=0.1.2,3.4.5&z=0").unwrap(),
            vec![(0, 1, 2), (3, 4, 5)]
        );
        assert!(parse_tiles("tiles=").is_err());
        assert!(parse_tiles("tiles=1.2").is_err());
        assert!(parse_tiles("tiles=1.2.3.4").is_err());
    }

    #[test]
    fn matches_routes() {
        assert_eq!(
            match_route("/api/slide/3/tiles-raw-batch"),
            Some((3, "tiles-raw-batch"))
        );
        assert_eq!(
            match_route("/api/slide/3/tiles-rgb-batch"),
            Some((3, "tiles-rgb-batch"))
        );
        assert_eq!(
            match_route("/api/slide/1/viewport-rgba"),
            Some((1, "viewport-rgba"))
        );
        assert_eq!(
            match_route("/api/slide/0/cells-vector-bin"),
            Some((0, "cells-vector-bin"))
        );
        assert_eq!(match_route("/api/slide/0/tile-raw"), None);
        assert_eq!(match_route("/api/slide/x/tiles-raw-batch"), None);
    }

    #[test]
    fn frames_are_length_prefixed() {
        let f = frame(2, 7, 9, 0, &[1, 2, 3]);
        assert_eq!(u32::from_le_bytes(f[0..4].try_into().unwrap()), 19);
        assert_eq!(u32::from_le_bytes(f[4..8].try_into().unwrap()), 2);
        assert_eq!(&f[20..], &[1, 2, 3]);
        let c = chunked_frame(2, 7, 9, 0, &[1, 2, 3]);
        assert_eq!(&c[..4], b"17\r\n");
        assert_eq!(&c[4..c.len() - 2], &f[..]);
        assert_eq!(&c[c.len() - 2..], b"\r\n");
    }

    #[test]
    fn push_f32_csv_matches_display_for_edge_values() {
        let cases = [
            0.0f32,
            -0.0f32,
            1.0,
            -1.0,
            42.0,
            -16_777_216.0,
            16_777_216.0,
            16_777_218.0,
            0.125,
            -0.1,
            1.23456e-7,
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ];
        for v in cases {
            let mut fixed = String::new();
            push_f32_csv(&mut fixed, v, false);
            assert_eq!(fixed, format!("{v}"), "fixed column mismatch for {v:?}");

            let mut meas = String::new();
            push_f32_csv(&mut meas, v, true);
            if v.is_finite() {
                assert_eq!(meas, format!("{v}"), "meas column mismatch for {v:?}");
            } else {
                assert_eq!(meas, "", "non-finite meas must be blank for {v:?}");
            }
        }
    }
}
