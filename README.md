# QuPath-Rust (Unofficial Fork of QuPath v0.7.0)

> **Unofficial fork & non-affiliation notice:** QuPath-Rust is an independent, unofficial fork of [QuPath](https://github.com/qupath/qupath) v0.7.0 maintained by Paul Heisig under the **GNU General Public License v3.0 (GPL-3.0-or-later)**. It is **not affiliated with, endorsed by, or supported by** Pete Bankhead, the QuPath development team, or the University of Edinburgh. Please report any bugs or issues with this fork in this repository rather than on upstream QuPath or the image.sc forum.

> **Research use only:** This software is intended strictly for **academic and research use only**. It is **not** intended for clinical, medical, or diagnostic use, and is provided **"AS IS" without warranty of any kind** under the terms of the [GNU GPL v3.0](LICENSE).

---

## What is QuPath-Rust?

QuPath-Rust 0.3.0 packages the QuPath 0.7.0 desktop, its Java runtime and extensions, and this fork’s native Rust library together. Users keep QuPath’s original menus, tools, Script Editor, Groovy interpreter, keyboard shortcuts and project formats. No second QuPath installation or system Java is needed. The JavaFX application uses Rust for supported image and object processing and keeps the original QuPath implementations available for other operations.

**Classify** includes **Object classification**, **Pixel classification** and **Training images**. **Automate → Script editor** runs Groovy directly. Only run scripts you trust. Groovy can read and write files with your account’s permissions.

### Upgrading from 0.2.0

Save edits and export scripts before updating. The 0.2.0 viewer’s local editor tabs, preferences and command interpreter are separate from the QuPath Script Editor. Scripts using commands specific to that interpreter may need edits to use QuPath’s Groovy API.

When opening a project image without a native TMA grid, the desktop imports its 0.2.0 grid from `data/<entry>/tma-grid.json` into memory. Saving the image stores the grid in the image data and leaves the original JSON in place. For a standalone image, export the grid as `.qptma` in 0.2.0 before switching.

### Summary of modifications vs. upstream QuPath v0.7.0
- **Native Rust computational core (`qupath-rust-core`):** Parallel OME-TIFF / BigTIFF decoding (LZW, Deflate/zlib, JPEG), SIMD/Rayon multi-channel compositing, off-heap channel histograms, off-heap R*-tree spatial indexing, and direct overlay rasterization.
- **Read-only local NVMe caching:** Decoded slide overviews (`.qpov`) and memory-mapped columnar object caches (`.qprust`, written via a 2-pass 4 MB streaming writer) are stored locally (`%LOCALAPPDATA%\QuPath-Rust\cache` on Windows, `~/Library/Caches/QuPath-Rust` on macOS) so shared network drives stay strictly read-only.
- **Lazy off-heap cell hierarchy:** Large `.qpdata` slides keep cells mapped off-heap (~2 MB JVM heap while viewing and stepping) and materialize Java objects only on demand (edits, scripts, saves).
- **Parallel export, tables & measurement maps:** Lock-free parallel TSV/GeoJSON serialization, shared measurement schemas, cached project-tree thumbnails, RAM-aware cache/export budgets (tested down to 8 GB RAM PCs), and bounded display histogram sampling for large sparse mosaics.
- **In-app updater:** Optional toolbar Update button checking `version.json`, verifying SHA-256 checksums, prompting on unsaved changes, and atomically swapping the installation.

---

## Install (macOS Apple Silicon & Windows x64)

Paste into R or RStudio (no admin rights or compilers required):

```r
source("https://qupath-rust.pkheisig.workers.dev/install.R")
```

Installs to `~/Applications/QuPath-Rust.app` on Apple Silicon macOS and `%LOCALAPPDATA%\QuPath-Rust` on Windows x64.

---

### Opening an older QuPath-Rust project in standard QuPath

Open the project in the stable Rust desktop app and choose **File → Save** once.
The app backs up the project as `<project>.qpproj.pre-bioformats.bak` and switches
eligible non-RGB TIFF entries to Bio-Formats. It also updates the reader in the
saved slide’s image data. Other slides’ image data and the original TIFFs stay untouched.
Open the same project in QuPath 0.7.0 without installing an extension.
RGB images, wrapped readers and unsupported reader arguments retain their original reader.

The stable Windows ZIP must contain the same native binary as both
`QuPath-Rust/QuPath-Rust.exe` and `QuPath-Rust/QuPath-0.7.0.exe`.
The original Java updater checks the second name before installing and relaunching.

## Building the 0.3.0 desktop archives

On an Apple Silicon Mac, use JDK 25, Python 3.11 or newer, Rust, cargo-xwin and LLVM with lld. Set JAVA_HOME to the JDK and put LLVM on PATH. Use an empty output directory.

```bash
python3 tools/desktop/package.py /path/to/output --cache /path/to/cache --candidate
```

This verifies pinned upstream 0.7.0 distributions, reuses their platform launchers, runtimes and third-party dependencies, and replaces all ten application modules with the fork built from this checkout. Both packages include the matching native Rust library. Omit `--candidate` for a release from a clean checkout of origin/main.

Run [the desktop comparison](tools/parity-ui/README.md) against the extracted app and original QuPath 0.7.0. Run the synthetic object and pixel classifier tests with the packaged launcher.

```bash
tools/parity-classify/run.sh /path/to/QuPath-Rust.app/Contents/MacOS/QuPath-Rust
```

## Building the legacy 0.2.0 standalone viewer

The separate Rust/WebGL viewer remains available for development. It has a limited script interpreter and a smaller command set.

Build the frontend first so the executable embeds the current interface. The frontend tests use Node 24. The menu smoke test requires Python Playwright and Chromium.

```bash
cd qupath-frontend
npm ci
npm test
npm run build
cd ../qupath-desktop
cargo test --locked
cargo build --release --locked
cd ..
python3 qupath-frontend/tests/menu-smoke.py qupath-desktop/target/release/qupath-desktop
```

## Building the QuPath modules from source

Requirements: **JDK 25**, **Rust toolchain (2024 edition / cargo)**, and Gradle (via `./gradlew`).

```bash
# 1. Build the native Rust core library
cd qupath-rust-core
cargo build --release
cd ..

# 2. Compile and test Java modules
./gradlew :qupath-core:jar :qupath-core-processing:jar :qupath-gui-fx:jar

# Run Rust codec tests with the native library loaded (macOS example)
JAVA_TOOL_OPTIONS="-Dqupath.rust.lib=$PWD/qupath-rust-core/target/release/libqupath_rust_core.dylib" \
  ./gradlew :qupath-core:test --tests "qupath.lib.rust.*"
```

---

## License, Attribution & Citation

QuPath-Rust is free software licensed under the **GNU General Public License v3.0 or later** ([LICENSE](LICENSE)), matching upstream QuPath. All newly added code in `qupath-rust-core` and `qupath.lib.rust.*` is licensed under `GPL-3.0-or-later`; all Rust dependencies in `qupath-rust-core/Cargo.lock` are GPL-3.0 compatible (MIT, Apache-2.0, BSD-2/3-Clause, Zlib, Unlicense, Unicode-3.0, LGPL-2.1-or-later).

All credit for QuPath belongs to **Pete Bankhead** and the **QuPath development team** at the University of Edinburgh (and originally Queen's University Belfast; versions up to v0.1.2 are copyright 2014–2016 The Queen's University of Belfast, Northern Ireland):

* Upstream QuPath repository: [https://github.com/qupath/qupath](https://github.com/qupath/qupath)
* Documentation: [https://qupath.readthedocs.io](https://qupath.readthedocs.io)
* If you use QuPath or QuPath-Rust in published research, **please cite the original QuPath paper**:
  > Bankhead, P., Loughrey, M. B., Fernández, J. A., Dombrowski, Y., McArt, D. G., Dunne, P. D., McQuaid, S., Gray, R. T., Murray, L. J., Coleman, H. G., James, J. A., Salto-Tellez, M., & Hamilton, P. W. (2017). *QuPath: Open source software for digital pathology image analysis*. **Scientific Reports**, 7(1), 16878. https://doi.org/10.1038/s41598-017-17204-5
