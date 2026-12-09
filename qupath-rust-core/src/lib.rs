// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)

//! High-performance Rust native core for QuPath.
//! Exposed via C ABI for Java 25 Foreign Function & Memory API (Project Panama).

pub mod cache;
pub mod cell_detect;
pub mod classify;
pub mod compositor;
pub mod detect;
pub mod distance;
pub mod qpdata;
pub mod qpdata_transcode;
pub mod qpdata_write;
pub mod spatial;
pub mod tiff;

use std::ffi::{CStr, CString};
use std::os::raw::c_char;
use std::sync::Once;

static RAYON_INIT: Once = Once::new();

/// Initialize the global Rayon compute thread pool once with a bounded thread count (`2..=16`)
/// and named worker threads so high-core-count workstations (e.g. 112-thread Xeons) do not spawn
/// 100+ unnamed threads, thrash futexes, or bloat per-thread decode TLS buffers.
pub fn init_rayon_once() {
    RAYON_INIT.call_once(|| {
        let cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let _ = rayon::ThreadPoolBuilder::new()
            .num_threads(cores.clamp(2, 16))
            .thread_name(|i| format!("qupath-rayon-{i}"))
            .build_global();
    });
}

/// Return library version string (caller must free with `qupath_free_string`).
#[unsafe(no_mangle)]
pub extern "C" fn qupath_rust_version() -> *mut c_char {
    init_rayon_once();
    CString::new(env!("CARGO_PKG_VERSION"))
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}

/// Free a C string returned by any `qupath_*` function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn qupath_free_string(ptr: *mut c_char) {
    if !ptr.is_null() {
        unsafe {
            let _ = CString::from_raw(ptr);
        }
    }
}

pub(crate) unsafe fn cstr_to_str<'a>(ptr: *const c_char) -> Option<&'a str> {
    if ptr.is_null() {
        return None;
    }
    unsafe { CStr::from_ptr(ptr).to_str().ok() }
}

pub(crate) fn string_to_c(s: String) -> *mut c_char {
    CString::new(s)
        .map(CString::into_raw)
        .unwrap_or(std::ptr::null_mut())
}
