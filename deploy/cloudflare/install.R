# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial GPL-3.0 fork of QuPath v0.7.0)
# Not affiliated with or endorsed by the QuPath team or the University of Edinburgh.
# For research use only — not intended for clinical or diagnostic use.
# Source code (GPL-3.0): https://github.com/pkheisig/QuPath-rust
# Upstream QuPath:       https://github.com/qupath/qupath
#
# QuPath-Rust Desktop App — One-Line R Installer
#
# Usage (paste into R / RStudio or a Terminal; no admin rights, no compilers, no Gatekeeper/SmartScreen popups):
#   Inside R:   source("https://qupath-rust.pkheisig.workers.dev/install.R")
#   Terminal:   Rscript -e "source('https://qupath-rust.pkheisig.workers.dev/install.R')"
#
# Installs the native QuPath-Rust desktop app:
#   macOS (Apple Silicon): ~/Applications/QuPath-Rust.app
#   Windows (x64):         %LOCALAPPDATA%\QuPath-Rust\  (+ Desktop & Start Menu shortcuts)
#
# Optional environment overrides:
#   Sys.setenv(QUPATH_RUST_INSTALL_BASE = "file:///path/to/dist")
#   Sys.setenv(QUPATH_RUST_INSTALL_DIR  = "/custom/install/dir")
#   Sys.setenv(QUPATH_RUST_SKIP_ICON    = "1")

local({
  base_url <- Sys.getenv("QUPATH_RUST_INSTALL_BASE", unset = "")
  if (!nzchar(base_url)) {
    base_url <- getOption(
      "qupath_rust.install_base",
      "https://qupath-rust.pkheisig.workers.dev/downloads"
    )
  }
  base_url <- sub("/+$", "", base_url)

  os <- tolower(Sys.info()[["sysname"]])
  arch <- tolower(Sys.info()[["machine"]])

  platform_key <- if (os == "darwin") {
    if (grepl("arm64|aarch64", arch)) {
      "darwin-arm64"
    } else {
      stop("QuPath-Rust macOS installer currently targets Apple Silicon (arm64); detected: ", arch, call. = FALSE)
    }
  } else if (os == "windows") {
    "windows-x64"
  } else {
    stop("Unsupported operating system: ", os, " (macOS Apple Silicon and Windows x64 are supported).", call. = FALSE)
  }

  ext <- if (os == "windows") "zip" else "tar.gz"
  artifact <- sprintf("QuPath-Rust-%s.%s", platform_key, ext)
  artifact_url <- sprintf("%s/%s", base_url, artifact)
  version_url <- sprintf("%s/version.json", base_url)

  old_timeout <- getOption("timeout")
  options(timeout = max(600, if (is.numeric(old_timeout)) old_timeout else 60))
  on.exit(options(timeout = old_timeout), add = TRUE)

  download_to <- function(url, dest) {
    if (startsWith(url, "file://")) {
      local_src <- sub("^file://", "", url)
      if (os == "windows" && grepl("^/[A-Za-z]:", local_src)) {
        local_src <- substring(local_src, 2L)
      }
      if (!file.exists(local_src)) stop("Local file not found: ", local_src, call. = FALSE)
      ok <- file.copy(local_src, dest, overwrite = TRUE)
      if (!isTRUE(ok)) stop("Failed copying local archive: ", local_src, call. = FALSE)
      return(invisible(TRUE))
    }
    # Prefer curl when available for reliable large downloads with progress; fall back to utils::download.file.
    curl_bin <- Sys.which(if (os == "windows") "curl.exe" else "curl")
    if (nzchar(curl_bin)) {
      rc <- suppressWarnings(system2(
        curl_bin,
        c("-fL", "--retry", "3", "--retry-delay", "2", "--progress-bar", "-o", dest, url)
      ))
      if (identical(as.integer(rc), 0L) && file.exists(dest) && file.info(dest)$size > 0) {
        return(invisible(TRUE))
      }
      unlink(dest, force = TRUE)
    }
    method <- if (os == "windows") "libcurl" else "auto"
    rc <- utils::download.file(url, destfile = dest, mode = "wb", method = method, quiet = FALSE)
    if (!identical(as.integer(rc), 0L) || !file.exists(dest) || file.info(dest)$size <= 0) {
      stop("Failed to download ", url, call. = FALSE)
    }
    invisible(TRUE)
  }

  sha256_file <- function(path) {
    if (os == "darwin") {
      out <- suppressWarnings(tryCatch(
        system2("shasum", c("-a", "256", shQuote(path)), stdout = TRUE, stderr = FALSE),
        error = function(e) character(0)
      ))
      if (length(out)) return(tolower(strsplit(trimws(out[1L]), "\\s+")[[1L]][1L]))
    } else if (os == "windows") {
      ps <- sprintf("(Get-FileHash -Algorithm SHA256 -LiteralPath '%s').Hash", gsub("'", "''", normalizePath(path, winslash = "\\", mustWork = FALSE), fixed = TRUE))
      out <- suppressWarnings(tryCatch(
        system2("powershell.exe", c("-NoProfile", "-NonInteractive", "-Command", ps), stdout = TRUE, stderr = FALSE),
        error = function(e) character(0)
      ))
      if (length(out)) return(tolower(trimws(out[length(out)])))
    }
    NA_character_
  }

  # Fetch optional version.json for SHA-256 verification
  expected_sha <- NA_character_
  version_label <- "0.7.0"
  tmp_dir <- tempfile("qupath-rust-install-")
  dir.create(tmp_dir, recursive = TRUE, showWarnings = FALSE)
  on.exit(unlink(tmp_dir, recursive = TRUE, force = TRUE), add = TRUE)

  ver_file <- file.path(tmp_dir, "version.json")
  tryCatch({
    download_to(version_url, ver_file)
    txt <- paste(readLines(ver_file, warn = FALSE, encoding = "UTF-8"), collapse = "\n")
    m_ver <- regmatches(txt, regexec("\"version\"\\s*:\\s*\"([^\"]+)\"", txt))[[1L]]
    if (length(m_ver) >= 2L) version_label <- m_ver[[2L]]
    key_pat <- sprintf("\"%s\"\\s*:\\s*\\{[^}]*\"sha256\"\\s*:\\s*\"([0-9a-fA-F]{64})\"", gsub("\\.", "\\\\.", artifact))
    m_sha <- regmatches(txt, regexec(key_pat, txt))[[1L]]
    if (length(m_sha) >= 2L) expected_sha <- tolower(m_sha[[2L]])
  }, error = function(e) NULL)

  archive_path <- file.path(tmp_dir, artifact)
  message(sprintf("Downloading QuPath-Rust %s (%s)...", version_label, platform_key))
  download_to(artifact_url, archive_path)
  sz_mb <- file.info(archive_path)$size / (1024 * 1024)
  message(sprintf("Downloaded %.1f MB.", sz_mb))

  skip_sha <- identical(Sys.getenv("QUPATH_RUST_SKIP_SHA", unset = ""), "1")
  if (!skip_sha) {
    if (is.na(expected_sha)) {
      stop("Could not verify download integrity (version.json unavailable). Set QUPATH_RUST_SKIP_SHA=1 to override.", call. = FALSE)
    }
    actual_sha <- sha256_file(archive_path)
    if (is.na(actual_sha)) {
      stop("Could not compute SHA-256 checksum on this system. Set QUPATH_RUST_SKIP_SHA=1 to override.", call. = FALSE)
    }
    if (!identical(actual_sha, expected_sha)) {
      stop(sprintf("SHA-256 mismatch for %s:\n  expected: %s\n  actual:   %s", artifact, expected_sha, actual_sha), call. = FALSE)
    }
    message("SHA-256 verified.")
  }

  stage_dir <- file.path(tmp_dir, "stage")
  dir.create(stage_dir, recursive = TRUE, showWarnings = FALSE)

  if (os == "darwin") {
    message("Extracting QuPath-Rust.app...")
    rc <- system2("tar", c("-xzf", archive_path, "-C", stage_dir))
    if (!identical(as.integer(rc), 0L)) stop("Failed extracting ", artifact, call. = FALSE)

    apps <- list.files(stage_dir, pattern = "\\.app$", full.names = TRUE, include.dirs = TRUE)
    if (!length(apps)) stop("No .app bundle found inside ", artifact, call. = FALSE)
    src_app <- apps[1L]

    install_parent <- Sys.getenv("QUPATH_RUST_INSTALL_DIR", unset = "")
    if (!nzchar(install_parent)) install_parent <- file.path(path.expand("~"), "Applications")
    dir.create(install_parent, recursive = TRUE, showWarnings = FALSE)
    dest_app <- file.path(install_parent, "QuPath-Rust.app")

    # Strip quarantine before moving into ~/Applications so Gatekeeper does not block launch
    suppressWarnings(system2("xattr", c("-dr", "com.apple.quarantine", src_app), stdout = FALSE, stderr = FALSE))

    backup_app <- paste0(dest_app, ".prev")
    unlink(backup_app, recursive = TRUE, force = TRUE)
    if (dir.exists(dest_app)) {
      file.rename(dest_app, backup_app)
    }
    moved <- file.rename(src_app, dest_app)
    if (!isTRUE(moved)) {
      rc_cp <- system2("cp", c("-R", src_app, dest_app))
      if (!identical(as.integer(rc_cp), 0L)) {
        if (dir.exists(backup_app)) file.rename(backup_app, dest_app)
        stop("Failed installing ", dest_app, call. = FALSE)
      }
    }
    unlink(backup_app, recursive = TRUE, force = TRUE)
    suppressWarnings(system2("xattr", c("-dr", "com.apple.quarantine", dest_app), stdout = FALSE, stderr = FALSE))

    # Apply custom bundle icon via NSWorkspace so macOS 26+ keeps the freeform icon in the Dock without a grey tile
    icns_file <- file.path(dest_app, "Contents", "Resources", "QuPath-0.7.0-arm64.icns")
    if (file.exists(icns_file)) {
      jxa <- 'ObjC.import("AppKit"); function run(argv) { var img = $.NSImage.alloc.initWithContentsOfFile(argv[1]); if (img) $.NSWorkspace.sharedWorkspace.setIconForFileOptions(img, argv[0], 0); }'
      suppressWarnings(system2("/usr/bin/osascript", c("-l", "JavaScript", "-e", jxa, dest_app, icns_file), stdout = FALSE, stderr = FALSE))
    }

    # Smoke-test version
    macos_dir <- file.path(dest_app, "Contents", "MacOS")
    bins <- list.files(macos_dir, full.names = TRUE)
    if (length(bins)) {
      ver_out <- suppressWarnings(tryCatch(system2(bins[1L], "--version", stdout = TRUE, stderr = FALSE), error = function(e) character(0)))
      ver_out <- ver_out[!grepl("^WARNING:", ver_out)]
      if (length(ver_out)) message("Verified: ", paste(ver_out, collapse = " | "))
    }

    message("")
    message("Done! QuPath-Rust is installed at:")
    message("  ", dest_app)
    message("Open it from Spotlight (\"QuPath-Rust\") or double-click ~/Applications/QuPath-Rust.app.")
    message("Re-run this same R command any time to update.")
  } else if (os == "windows") {
    message("Extracting QuPath-Rust...")
    ps_unzip <- sprintf(
      "Expand-Archive -LiteralPath '%s' -DestinationPath '%s' -Force",
      gsub("'", "''", normalizePath(archive_path, winslash = "\\", mustWork = FALSE), fixed = TRUE),
      gsub("'", "''", normalizePath(stage_dir, winslash = "\\", mustWork = FALSE), fixed = TRUE)
    )
    rc <- suppressWarnings(system2("powershell.exe", c("-NoProfile", "-NonInteractive", "-Command", ps_unzip)))
    if (!identical(as.integer(rc), 0L)) {
      utils::unzip(archive_path, exdir = stage_dir)
    }

    # Find extracted QuPath-Rust root (contains an .exe)
    exes <- list.files(stage_dir, pattern = "\\.exe$", recursive = TRUE, full.names = TRUE)
    exes <- exes[!grepl("console", basename(exes), ignore.case = TRUE)]
    if (!length(exes)) stop("No QuPath-Rust executable found inside ", artifact, call. = FALSE)
    # The Java updater also requires a QuPath-0.7.0.exe alias. Prefer the native launcher.
    stable <- exes[tolower(basename(exes)) == "qupath-rust.exe"]
    if (length(stable)) exes <- stable
    src_root <- dirname(exes[1L])
    exe_name <- basename(exes[1L])

    install_dir <- Sys.getenv("QUPATH_RUST_INSTALL_DIR", unset = "")
    if (!nzchar(install_dir)) {
      local_app <- Sys.getenv("LOCALAPPDATA", unset = path.expand("~/AppData/Local"))
      install_dir <- file.path(local_app, "QuPath-Rust")
    }
    install_dir_win <- normalizePath(install_dir, winslash = "\\", mustWork = FALSE)

    backup_dir <- paste0(install_dir, ".prev")
    unlink(backup_dir, recursive = TRUE, force = TRUE)
    if (dir.exists(install_dir)) {
      ok_mv <- file.rename(install_dir, backup_dir)
      if (!isTRUE(ok_mv)) {
        stop("Could not replace existing QuPath-Rust folder (is QuPath-Rust currently running? Close it and re-run).", call. = FALSE)
      }
    }
    dir.create(dirname(install_dir), recursive = TRUE, showWarnings = FALSE)
    ok_inst <- file.rename(src_root, install_dir)
    if (!isTRUE(ok_inst)) {
      dir.create(install_dir, recursive = TRUE, showWarnings = FALSE)
      ps_cp <- sprintf(
        "Copy-Item -Path '%s\\*' -Destination '%s' -Recurse -Force",
        gsub("'", "''", normalizePath(src_root, winslash = "\\", mustWork = FALSE), fixed = TRUE),
        gsub("'", "''", install_dir_win, fixed = TRUE)
      )
      rc_cp <- system2("powershell.exe", c("-NoProfile", "-NonInteractive", "-Command", ps_cp))
      if (!identical(as.integer(rc_cp), 0L)) {
        if (dir.exists(backup_dir)) file.rename(backup_dir, install_dir)
        stop("Failed installing QuPath-Rust to ", install_dir_win, call. = FALSE)
      }
    }
    unlink(backup_dir, recursive = TRUE, force = TRUE)

    # Remove Mark-of-the-Web so SmartScreen does not block launching
    ps_unblock <- sprintf(
      "Get-ChildItem -LiteralPath '%s' -Recurse -File | Unblock-File -ErrorAction SilentlyContinue",
      gsub("'", "''", install_dir_win, fixed = TRUE)
    )
    suppressWarnings(system2("powershell.exe", c("-NoProfile", "-NonInteractive", "-Command", ps_unblock), stdout = FALSE, stderr = FALSE))

    exe_path_win <- normalizePath(file.path(install_dir, exe_name), winslash = "\\", mustWork = FALSE)
    ico_path <- file.path(install_dir, "QuPath-Rust.ico")
    if (!file.exists(ico_path)) ico_path <- file.path(install_dir, "app", "QuPath-Rust.ico")
    icon_target_win <- if (file.exists(ico_path)) {
      normalizePath(ico_path, winslash = "\\", mustWork = FALSE)
    } else {
      exe_path_win
    }

    if (!identical(Sys.getenv("QUPATH_RUST_SKIP_ICON", unset = ""), "1")) {
      ps_shortcuts <- sprintf(paste(
        "$ws = New-Object -ComObject WScript.Shell;",
        "$targets = @(",
        "  (Join-Path ([Environment]::GetFolderPath('Desktop')) 'QuPath-Rust.lnk'),",
        "  (Join-Path ([Environment]::GetFolderPath('Programs')) 'QuPath-Rust.lnk')",
        ");",
        "foreach ($lnk in $targets) {",
        "  $s = $ws.CreateShortcut($lnk);",
        "  $s.TargetPath = '%s';",
        "  $s.WorkingDirectory = '%s';",
        "  $s.IconLocation = '%s,0';",
        "  $s.Description = 'QuPath-Rust (Unofficial GPL-3.0 Fork of QuPath v0.7.0)';",
        "  $s.Save();",
        "};",
        "Start-Process -FilePath 'ie4uinit.exe' -ArgumentList '-show' -WindowStyle Hidden -ErrorAction SilentlyContinue"
      ), gsub("'", "''", exe_path_win, fixed = TRUE), gsub("'", "''", install_dir_win, fixed = TRUE), gsub("'", "''", icon_target_win, fixed = TRUE))
      suppressWarnings(system2("powershell.exe", c("-NoProfile", "-NonInteractive", "-Command", ps_shortcuts), stdout = FALSE, stderr = FALSE))
    }

    message("")
    message("Done! QuPath-Rust is installed at:")
    message("  ", install_dir_win)
    message("Launch it from your Desktop or Start Menu shortcut (\"QuPath-Rust\").")
    message("Re-run this same R command any time to update.")
  }
})
