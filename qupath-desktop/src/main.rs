// SPDX-License-Identifier: GPL-3.0-or-later
// Copyright (C) 2026 Paul Heisig — QuPath-Rust

#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

fn main() {
    let args: Vec<String> = std::env::args().collect();
    std::process::exit(qupath_desktop::run_cli(&args));
}
