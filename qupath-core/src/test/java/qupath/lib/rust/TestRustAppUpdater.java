/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.rust;

import com.sun.net.httpserver.HttpServer;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;

import java.io.IOException;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.security.MessageDigest;
import java.util.HexFormat;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicReference;
import java.util.zip.ZipEntry;
import java.util.zip.ZipOutputStream;

import static org.junit.jupiter.api.Assertions.*;

class TestRustAppUpdater {

    @Test
    void testParseManifestUpdateAvailableAndUpToDate() {
        String json = """
                {
                  "version": "0.7.0-rust",
                  "commit": "abc1234",
                  "built_at": "2026-12-02T22:00:00Z",
                  "artifacts": {
                    "QuPath-Rust-darwin-arm64.tar.gz": {
                      "sha256": "deadbeef",
                      "size": 12345
                    },
                    "QuPath-Rust-windows-x64.zip": {
                      "sha256": "cafebabe",
                      "size": 67890
                    }
                  }
                }
                """;

        var avail = RustAppUpdater.parseManifest(
                json, "https://example.test/downloads", "QuPath-Rust-darwin-arm64.tar.gz", "old0000", true);
        assertFalse(avail.isError());
        assertTrue(avail.updateAvailable());
        assertEquals("abc1234", avail.remoteCommit());
        assertEquals("https://example.test/downloads/QuPath-Rust-darwin-arm64.tar.gz", avail.downloadUrl());
        assertEquals("deadbeef", avail.sha256());
        assertEquals(12345L, avail.sizeBytes());

        var current = RustAppUpdater.parseManifest(
                json, "https://example.test/downloads", "QuPath-Rust-darwin-arm64.tar.gz", "abc1234", true);
        assertFalse(current.isError());
        assertFalse(current.updateAvailable());
    }

    @Test
    void testWindowsZipExtractAndZipSlipGuard(@TempDir Path tmp) throws Exception {
        Path goodZip = tmp.resolve("good.zip");
        try (ZipOutputStream zos = new ZipOutputStream(Files.newOutputStream(goodZip))) {
            zos.putNextEntry(new ZipEntry("QuPath-Rust/QuPath-0.7.0.exe"));
            zos.write("MZ-fake-exe".getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();
            zos.putNextEntry(new ZipEntry("QuPath-Rust/app/qupath-rust-version.json"));
            zos.write("{\"commit\":\"new1234\"}".getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();
        }
        Path extracted = RustAppUpdater.extractWindowsZip(goodZip, tmp.resolve("out"));
        assertTrue(Files.isRegularFile(extracted.resolve("QuPath-0.7.0.exe")));
        assertTrue(Files.isRegularFile(extracted.resolve("app").resolve("qupath-rust-version.json")));

        Path badZip = tmp.resolve("bad.zip");
        try (ZipOutputStream zos = new ZipOutputStream(Files.newOutputStream(badZip))) {
            zos.putNextEntry(new ZipEntry("../escape.txt"));
            zos.write("nope".getBytes(StandardCharsets.UTF_8));
            zos.closeEntry();
        }
        assertThrows(IOException.class, () -> RustAppUpdater.extractWindowsZip(badZip, tmp.resolve("out_bad")));
    }

    @Test
    void testSwapScriptsPreserveProjectPath() {
        String mac = RustAppUpdater.buildMacSwapScript(
                4242L,
                Path.of("/Users/test/Applications/QuPath-Rust.app"),
                Path.of("/Users/test/Applications/.staging/QuPath-Rust.app"),
                Path.of("/Users/test/Applications/.staging"),
                Path.of("/Users/test/proj/my project.qpproj"));
        assertTrue(mac.contains("cd /tmp"));
        assertTrue(mac.contains("PID=4242"));
        assertTrue(mac.contains("open -n -a \"$TARGET\" --args -p \"$PROJECT\""));
        assertTrue(mac.contains("my project.qpproj"));
        assertFalse(mac.contains("setIconForFileOptions"), "A Finder icon override invalidates the signed bundle");
        assertFalse(mac.contains("xattr"), "Preserve macOS file attributes during the swap");

        String win = RustAppUpdater.buildWindowsSwapScript(
                9999L,
                Path.of("C:\\Users\\test\\AppData\\Local\\QuPath-Rust"),
                Path.of("C:\\Users\\test\\AppData\\Local\\.staging\\QuPath-Rust"),
                Path.of("C:\\Users\\test\\AppData\\Local\\.staging"),
                Path.of("C:\\Users\\test\\AppData\\Local\\QuPath-Rust\\QuPath-0.7.0.exe"),
                Path.of("Z:\\Projects\\sample\\my project.qpproj"));
        assertTrue(win.contains("Set-Location -LiteralPath $env:TEMP"));
        assertTrue(win.contains("$pidToWait = 9999"));
        assertTrue(win.contains("Start-Process -FilePath $exe -ArgumentList @('-p', $project)"));
        assertTrue(win.contains("my project.qpproj"));
    }

    @Test
    void testEndToEndDownloadVerifyAndExtractMac(@TempDir Path tmp) throws Exception {
        if (!RustAppUpdater.isMacOs()) return;

        // Build a tiny valid QuPath-Rust.app tar.gz archive
        Path srcDir = tmp.resolve("src");
        Path fakeApp = srcDir.resolve("QuPath-Rust.app");
        Files.createDirectories(fakeApp.resolve("Contents").resolve("MacOS"));
        Files.createDirectories(fakeApp.resolve("Contents").resolve("app"));
        Files.writeString(fakeApp.resolve("Contents").resolve("MacOS").resolve("QuPath-0.7.0-arm64"), "fakebin");
        Files.writeString(fakeApp.resolve("Contents").resolve("app").resolve("qupath-rust-version.json"),
                "{\"version\":\"0.7.0-rust\",\"commit\":\"new9999\"}");

        Path tarGz = tmp.resolve("QuPath-Rust-darwin-arm64.tar.gz");
        int rc = new ProcessBuilder("/usr/bin/tar", "-C", srcDir.toString(), "-czf", tarGz.toString(), "QuPath-Rust.app")
                .start().waitFor();
        assertEquals(0, rc);
        byte[] archiveBytes = Files.readAllBytes(tarGz);
        String sha = HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256").digest(archiveBytes));

        String manifest = String.format(
                "{\"version\":\"0.7.0-rust\",\"commit\":\"new9999\",\"built_at\":\"2026-12-02T22:00:00Z\","
                        + "\"artifacts\":{\"QuPath-Rust-darwin-arm64.tar.gz\":{\"sha256\":\"%s\",\"size\":%d}}}",
                sha, archiveBytes.length);

        HttpServer server = HttpServer.create(new InetSocketAddress("127.0.0.1", 0), 0);
        server.createContext("/downloads/version.json", ex -> {
            byte[] b = manifest.getBytes(StandardCharsets.UTF_8);
            ex.sendResponseHeaders(200, b.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(b); }
        });
        server.createContext("/downloads/QuPath-Rust-darwin-arm64.tar.gz", ex -> {
            ex.sendResponseHeaders(200, archiveBytes.length);
            try (OutputStream os = ex.getResponseBody()) { os.write(archiveBytes); }
        });
        server.start();

        Path installedApp = tmp.resolve("install").resolve("QuPath-Rust.app");
        Files.createDirectories(installedApp.resolve("Contents").resolve("app"));
        Files.writeString(installedApp.resolve("Contents").resolve("app").resolve("qupath-rust-version.json"),
                "{\"version\":\"0.7.0-rust\",\"commit\":\"old1111\"}");

        String oldBase = System.getProperty("qupath.rust.updateBaseUrl");
        String oldRoot = System.getProperty("qupath.rust.testInstallRoot");
        String oldArt = System.getProperty("qupath.rust.updateArtifact");
        try {
            int port = server.getAddress().getPort();
            System.setProperty("qupath.rust.updateBaseUrl", "http://127.0.0.1:" + port + "/downloads");
            System.setProperty("qupath.rust.testInstallRoot", installedApp.toString());
            System.setProperty("qupath.rust.updateArtifact", "QuPath-Rust-darwin-arm64.tar.gz");

            var check = RustAppUpdater.checkForUpdate();
            assertFalse(check.isError(), check.errorMessage());
            assertTrue(check.updateAvailable());
            assertEquals("old1111", check.installedCommit());
            assertEquals("new9999", check.remoteCommit());
            assertTrue(check.canSelfUpdate());

            AtomicReference<Double> maxProg = new AtomicReference<>(0.0);
            var prepared = RustAppUpdater.prepareUpdate(check, p -> maxProg.set(Math.max(maxProg.get(), p)), new AtomicBoolean(false));
            assertEquals(1.0, maxProg.get(), 1e-6);
            assertTrue(Files.isDirectory(prepared.extractedAppRoot().resolve("Contents").resolve("MacOS")));
            RustAppUpdater.cleanupStagingQuietly(prepared);
            assertFalse(Files.exists(prepared.stagingDir()));
        } finally {
            server.stop(0);
            restoreProp("qupath.rust.updateBaseUrl", oldBase);
            restoreProp("qupath.rust.testInstallRoot", oldRoot);
            restoreProp("qupath.rust.updateArtifact", oldArt);
        }
    }

    private static void restoreProp(String k, String v) {
        if (v == null) System.clearProperty(k);
        else System.setProperty(k, v);
    }
}
