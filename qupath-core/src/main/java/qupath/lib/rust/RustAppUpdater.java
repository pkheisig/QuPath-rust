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

import com.google.gson.Gson;
import com.google.gson.JsonObject;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.io.IOException;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.URI;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.security.MessageDigest;
import java.time.Duration;
import java.util.Comparator;
import java.util.HexFormat;
import java.util.Locale;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.function.DoubleConsumer;
import java.util.zip.ZipEntry;
import java.util.zip.ZipInputStream;

/**
 * Self-updater backend for packaged QuPath-Rust desktop builds (macOS Apple Silicon &amp; Windows x64).
 * <p>
 * Fetches {@code version.json} from the Cloudflare R2 release server, compares the remote commit SHA
 * against the locally installed {@code qupath-rust-version.json}, streams &amp; SHA-256-verifies the
 * platform archive into a sibling staging folder, pre-extracts it, and spawns a detached OS helper
 * script that waits for the current process to exit, atomically swaps the installation, and relaunches
 * QuPath-Rust (preserving the currently open project if any).
 */
public final class RustAppUpdater {

    private static final Logger logger = LoggerFactory.getLogger(RustAppUpdater.class);

    public static final String DEFAULT_BASE_URL = "https://qupath-rust.pkheisig.workers.dev/downloads";
    public static final String LOCAL_VERSION_FILE = "qupath-rust-version.json";

    private static final Gson GSON = new Gson();
    private static final ExecutorService IO_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "qupath-rust-updater");
        t.setDaemon(true);
        return t;
    });

    private static volatile HttpClient sharedHttpClient;

    private RustAppUpdater() {}

    public record InstalledVersion(String version, String commit, String builtAt) {}

    public record InstallTarget(
            Path installRoot,
            Path appDir,
            Path relaunchExecutable,
            boolean isMacAppBundle,
            boolean writable) {}

    public record UpdateCheckResult(
            boolean updateAvailable,
            String installedCommit,
            String remoteCommit,
            String remoteVersion,
            String builtAt,
            String artifactName,
            String downloadUrl,
            String sha256,
            long sizeBytes,
            boolean canSelfUpdate,
            String errorMessage) {

        public boolean isError() {
            return errorMessage != null && !errorMessage.isEmpty();
        }
    }

    public record PreparedUpdate(
            UpdateCheckResult checkResult,
            InstallTarget target,
            Path stagingDir,
            Path extractedAppRoot) {}

    private static HttpClient httpClient() {
        HttpClient c = sharedHttpClient;
        if (c == null) {
            c = HttpClient.newBuilder()
                    .followRedirects(HttpClient.Redirect.NORMAL)
                    .connectTimeout(Duration.ofSeconds(10))
                    .build();
            sharedHttpClient = c;
        }
        return c;
    }

    public static String getBaseUrl() {
        String prop = System.getProperty("qupath.rust.updateBaseUrl");
        if (prop == null || prop.isBlank()) {
            prop = System.getenv("QUPATH_RUST_INSTALL_BASE");
        }
        String url = (prop == null || prop.isBlank()) ? DEFAULT_BASE_URL : prop.trim();
        while (url.endsWith("/")) {
            url = url.substring(0, url.length() - 1);
        }
        return url;
    }

    /**
     * Returns the R2 artifact filename for the current OS/architecture, or {@code null} if unsupported.
     */
    public static String detectArtifactName() {
        String override = System.getProperty("qupath.rust.updateArtifact");
        if (override != null && !override.isBlank()) {
            return override.trim();
        }
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        String arch = System.getProperty("os.arch", "").toLowerCase(Locale.ROOT);
        if (os.contains("mac") || os.contains("darwin")) {
            if (arch.contains("aarch64") || arch.contains("arm64")) {
                return "QuPath-Rust-darwin-arm64.tar.gz";
            }
            return null;
        }
        if (os.contains("win")) {
            if (arch.contains("64")) {
                return "QuPath-Rust-windows-x64.zip";
            }
            return null;
        }
        return null;
    }

    public static boolean isMacOs() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        return os.contains("mac") || os.contains("darwin");
    }

    public static boolean isWindows() {
        String os = System.getProperty("os.name", "").toLowerCase(Locale.ROOT);
        return os.contains("win");
    }

    /**
     * Detects the packaged installation directory when running from a jpackage macOS {@code .app}
     * bundle or Windows {@code QuPath-Rust\} directory. Returns {@code null} when running from a
     * Gradle/IDE dev checkout.
     */
    public static InstallTarget detectInstallTarget() {
        String testRoot = System.getProperty("qupath.rust.testInstallRoot");
        if (testRoot != null && !testRoot.isBlank()) {
            Path root = Path.of(testRoot).toAbsolutePath().normalize();
            boolean macBundle = isMacOs() && root.getFileName() != null && root.getFileName().toString().endsWith(".app");
            Path appDir = macBundle ? root.resolve("Contents").resolve("app") : root.resolve("app");
            Path exe = macBundle ? root : root.resolve("QuPath-0.7.0.exe");
            boolean writable = root.getParent() != null && Files.isWritable(root.getParent());
            return new InstallTarget(root, appDir, exe, macBundle, writable);
        }

        // 1. Prefer jpackage.app-path (set automatically by jpackage native launchers on macOS & Windows)
        String jpackageAppPath = System.getProperty("jpackage.app-path");
        if (jpackageAppPath != null && !jpackageAppPath.isBlank()) {
            Path exePath = Path.of(jpackageAppPath).toAbsolutePath().normalize();
            InstallTarget t = resolveTargetFromLauncher(exePath);
            if (t != null) return t;
        }

        // 2. Fallback: inspect code-source location of qupath-core JAR
        try {
            var cs = RustAppUpdater.class.getProtectionDomain().getCodeSource();
            if (cs != null && cs.getLocation() != null) {
                Path jarPath = Path.of(cs.getLocation().toURI()).toAbsolutePath().normalize();
                Path parent = jarPath.getParent();
                if (parent != null && "app".equals(parent.getFileName() != null ? parent.getFileName().toString() : "")) {
                    Path grand = parent.getParent();
                    if (grand != null) {
                        if (isMacOs() && "Contents".equals(grand.getFileName() != null ? grand.getFileName().toString() : "")) {
                            Path bundle = grand.getParent();
                            if (bundle != null && bundle.getFileName() != null && bundle.getFileName().toString().endsWith(".app")) {
                                boolean writable = bundle.getParent() != null && Files.isWritable(bundle.getParent());
                                return new InstallTarget(bundle, parent, bundle, true, writable);
                            }
                        } else if (isWindows()) {
                            Path exe = grand.resolve("QuPath-0.7.0.exe");
                            if (Files.isRegularFile(exe)) {
                                boolean writable = grand.getParent() != null && Files.isWritable(grand.getParent());
                                return new InstallTarget(grand, parent, exe, false, writable);
                            }
                        }
                    }
                }
            }
        } catch (Exception e) {
            logger.debug("Could not resolve install target from codeSource: {}", e.toString());
        }
        return null;
    }

    static InstallTarget resolveTargetFromLauncher(Path exePath) {
        if (isMacOs()) {
            // <dir>/QuPath-Rust.app/Contents/MacOS/QuPath-0.7.0-arm64
            Path macosDir = exePath.getParent();
            Path contentsDir = macosDir != null ? macosDir.getParent() : null;
            Path bundleDir = contentsDir != null ? contentsDir.getParent() : null;
            if (bundleDir != null
                    && contentsDir.getFileName() != null && "Contents".equals(contentsDir.getFileName().toString())
                    && bundleDir.getFileName() != null && bundleDir.getFileName().toString().endsWith(".app")) {
                Path appDir = contentsDir.resolve("app");
                boolean writable = bundleDir.getParent() != null && Files.isWritable(bundleDir.getParent());
                return new InstallTarget(bundleDir, appDir, bundleDir, true, writable);
            }
        } else if (isWindows()) {
            // <dir>\QuPath-0.7.0.exe or <dir>\QuPath-0.7.0 (console).exe
            Path root = exePath.getParent();
            if (root != null && Files.isDirectory(root.resolve("app"))) {
                Path guiExe = root.resolve("QuPath-0.7.0.exe");
                Path relaunch = Files.isRegularFile(guiExe) ? guiExe : exePath;
                boolean writable = root.getParent() != null && Files.isWritable(root.getParent());
                return new InstallTarget(root, root.resolve("app"), relaunch, false, writable);
            }
        }
        return null;
    }

    /**
     * Reads the locally installed build version/commit metadata from {@code app/qupath-rust-version.json}.
     */
    public static InstalledVersion getInstalledVersion() {
        String overrideCommit = System.getProperty("qupath.rust.installedCommit");
        if (overrideCommit != null && !overrideCommit.isBlank()) {
            return new InstalledVersion("0.7.0-rust", overrideCommit.trim(), "");
        }
        InstallTarget target = detectInstallTarget();
        if (target != null && target.appDir() != null) {
            Path vFile = target.appDir().resolve(LOCAL_VERSION_FILE);
            if (Files.isRegularFile(vFile)) {
                try {
                    String json = Files.readString(vFile, StandardCharsets.UTF_8);
                    JsonObject obj = GSON.fromJson(json, JsonObject.class);
                    if (obj != null) {
                        String version = getStr(obj, "version", "0.7.0-rust");
                        String commit = getStr(obj, "commit", "");
                        String builtAt = getStr(obj, "built_at", "");
                        return new InstalledVersion(version, commit, builtAt);
                    }
                } catch (Exception e) {
                    logger.debug("Failed reading {}: {}", vFile, e.toString());
                }
            }
        }
        return new InstalledVersion("0.7.0-rust", "", "");
    }

    /**
     * Asynchronously checks the release server for a newer build.
     */
    public static CompletableFuture<UpdateCheckResult> checkForUpdateAsync() {
        return CompletableFuture.supplyAsync(RustAppUpdater::checkForUpdate, IO_POOL);
    }

    /**
     * Synchronously fetches {@code version.json} and compares it with the installed commit.
     */
    public static UpdateCheckResult checkForUpdate() {
        InstalledVersion local = getInstalledVersion();
        String artifactName = detectArtifactName();
        InstallTarget target = detectInstallTarget();
        boolean canSelfUpdate = artifactName != null && target != null && target.writable();

        if (artifactName == null) {
            return new UpdateCheckResult(false, local.commit(), "", "", "", null, null, null, 0,
                    false, "Unsupported platform for automatic updates.");
        }

        String baseUrl = getBaseUrl();
        String manifestUrl = baseUrl + "/version.json";
        try {
            HttpRequest req = HttpRequest.newBuilder(URI.create(manifestUrl))
                    .header("Cache-Control", "no-cache")
                    .header("User-Agent", "QuPath-Rust-Updater/0.7.0")
                    .timeout(Duration.ofSeconds(15))
                    .GET()
                    .build();
            HttpResponse<String> resp = httpClient().send(req, HttpResponse.BodyHandlers.ofString(StandardCharsets.UTF_8));
            if (resp.statusCode() != 200) {
                return new UpdateCheckResult(false, local.commit(), "", "", "", artifactName, null, null, 0,
                        canSelfUpdate, "Server returned HTTP " + resp.statusCode());
            }
            return parseManifest(resp.body(), baseUrl, artifactName, local.commit(), canSelfUpdate);
        } catch (Exception e) {
            logger.debug("Update check failed: {}", e.toString());
            return new UpdateCheckResult(false, local.commit(), "", "", "", artifactName, null, null, 0,
                    canSelfUpdate, friendlyNetworkError(e));
        }
    }

    private static String friendlyNetworkError(Throwable e) {
        Throwable cur = e;
        while (cur != null) {
            if (cur instanceof java.net.ConnectException
                    || cur instanceof java.net.UnknownHostException
                    || cur instanceof java.net.http.HttpConnectTimeoutException
                    || cur instanceof java.net.http.HttpTimeoutException) {
                return "Could not reach the update server.";
            }
            cur = cur.getCause();
        }
        String msg = e.getMessage();
        return (msg != null && !msg.isBlank()) ? msg : "Could not check for updates.";
    }

    static UpdateCheckResult parseManifest(
            String manifestJson,
            String baseUrl,
            String artifactName,
            String installedCommit,
            boolean canSelfUpdate) {
        JsonObject root = GSON.fromJson(manifestJson, JsonObject.class);
        if (root == null) {
            return new UpdateCheckResult(false, installedCommit, "", "", "", artifactName, null, null, 0,
                    canSelfUpdate, "Invalid version manifest.");
        }
        String remoteVersion = getStr(root, "version", "0.7.0-rust");
        String remoteCommit = getStr(root, "commit", "");
        String builtAt = getStr(root, "built_at", "");
        JsonObject artifacts = root.has("artifacts") && root.get("artifacts").isJsonObject()
                ? root.getAsJsonObject("artifacts")
                : null;
        if (artifacts == null || !artifacts.has(artifactName) || !artifacts.get(artifactName).isJsonObject()) {
            return new UpdateCheckResult(false, installedCommit, remoteCommit, remoteVersion, builtAt,
                    artifactName, null, null, 0, canSelfUpdate, "No package found for " + artifactName);
        }
        JsonObject art = artifacts.getAsJsonObject(artifactName);
        String sha256 = getStr(art, "sha256", "");
        long size = art.has("size") && art.get("size").isJsonPrimitive() ? art.get("size").getAsLong() : 0L;
        if (sha256.isEmpty()) {
            return new UpdateCheckResult(false, installedCommit, remoteCommit, remoteVersion, builtAt,
                    artifactName, null, null, size, canSelfUpdate, "Manifest missing SHA-256.");
        }
        boolean updateAvailable = !remoteCommit.isEmpty() && !remoteCommit.equalsIgnoreCase(installedCommit);
        String downloadUrl = baseUrl + "/" + artifactName;
        return new UpdateCheckResult(updateAvailable, installedCommit, remoteCommit, remoteVersion, builtAt,
                artifactName, downloadUrl, sha256, size, canSelfUpdate, null);
    }

    /**
     * Downloads, SHA-256 verifies, and pre-extracts the update package into a staging folder.
     *
     * @param check            result returned by {@link #checkForUpdate()}
     * @param progressCallback optional callback receiving progress in {@code [0.0, 1.0]}
     * @param cancelled        optional cancellation flag
     */
    public static PreparedUpdate prepareUpdate(
            UpdateCheckResult check,
            DoubleConsumer progressCallback,
            AtomicBoolean cancelled) throws IOException, InterruptedException {
        if (check == null || check.downloadUrl() == null || check.sha256() == null) {
            throw new IOException("No valid update metadata.");
        }
        InstallTarget target = detectInstallTarget();
        if (target == null) {
            throw new IOException("Automatic updates are only available in the installed desktop app.");
        }
        if (!target.writable()) {
            throw new IOException("Install directory is not writable: " + target.installRoot().getParent());
        }

        long pid = ProcessHandle.current().pid();
        Path parent = target.installRoot().getParent();
        Path stagingDir = parent.resolve(".qupath-rust-update-" + pid + "-" + System.currentTimeMillis());
        Files.createDirectories(stagingDir);
        boolean success = false;
        try {
            Path archivePath = stagingDir.resolve(check.artifactName());
            downloadAndVerify(check.downloadUrl(), archivePath, check.sha256(), check.sizeBytes(), progressCallback, cancelled);

            if (cancelled != null && cancelled.get()) {
                throw new InterruptedException("Update cancelled.");
            }
            if (progressCallback != null) progressCallback.accept(0.88);

            Path extractDir = stagingDir.resolve("extracted");
            Files.createDirectories(extractDir);
            Path extractedAppRoot;
            if (target.isMacAppBundle()) {
                extractedAppRoot = extractMacTarGz(archivePath, extractDir);
            } else {
                extractedAppRoot = extractWindowsZip(archivePath, extractDir);
            }
            Files.deleteIfExists(archivePath);

            if (progressCallback != null) progressCallback.accept(1.0);
            success = true;
            return new PreparedUpdate(check, target, stagingDir, extractedAppRoot);
        } finally {
            if (!success) {
                deleteRecursivelyQuietly(stagingDir);
            }
        }
    }

    private static void downloadAndVerify(
            String url,
            Path destFile,
            String expectedSha256,
            long expectedSize,
            DoubleConsumer progressCallback,
            AtomicBoolean cancelled) throws IOException, InterruptedException {
        HttpRequest req = HttpRequest.newBuilder(URI.create(url))
                .header("Cache-Control", "no-cache")
                .header("User-Agent", "QuPath-Rust-Updater/0.7.0")
                .timeout(Duration.ofMinutes(15))
                .GET()
                .build();
        HttpResponse<InputStream> resp = httpClient().send(req, HttpResponse.BodyHandlers.ofInputStream());
        if (resp.statusCode() != 200) {
            try (InputStream ignored = resp.body()) {
                throw new IOException("Download failed with HTTP " + resp.statusCode());
            }
        }
        long total = resp.headers().firstValueAsLong("Content-Length").orElse(expectedSize);
        MessageDigest sha;
        try {
            sha = MessageDigest.getInstance("SHA-256");
        } catch (Exception e) {
            throw new IOException("SHA-256 unavailable", e);
        }

        byte[] buf = new byte[65536];
        long readTotal = 0L;
        long lastNotify = 0L;
        try (InputStream in = resp.body(); OutputStream out = Files.newOutputStream(destFile)) {
            int n;
            while ((n = in.read(buf)) != -1) {
                if (cancelled != null && cancelled.get()) {
                    throw new InterruptedException("Update cancelled.");
                }
                out.write(buf, 0, n);
                sha.update(buf, 0, n);
                readTotal += n;
                if (progressCallback != null && total > 0) {
                    long now = System.nanoTime();
                    if (now - lastNotify > 40_000_000L) { // ~25 Hz max UI updates
                        progressCallback.accept(Math.min(0.85, 0.85 * ((double) readTotal / (double) total)));
                        lastNotify = now;
                    }
                }
            }
        }
        if (readTotal <= 0) {
            throw new IOException("Downloaded archive is empty.");
        }
        String actualSha = HexFormat.of().formatHex(sha.digest());
        if (!actualSha.equalsIgnoreCase(expectedSha256.trim())) {
            throw new IOException("SHA-256 mismatch (expected " + expectedSha256 + ", got " + actualSha + ")");
        }
    }

    private static Path extractMacTarGz(Path tarGz, Path extractDir) throws IOException, InterruptedException {
        Process p = new ProcessBuilder("/usr/bin/tar", "-xzf", tarGz.toString(), "-C", extractDir.toString())
                .redirectErrorStream(true)
                .start();
        String out = new String(p.getInputStream().readAllBytes(), StandardCharsets.UTF_8);
        int rc = p.waitFor();
        if (rc != 0) {
            throw new IOException("Failed to extract macOS archive (exit " + rc + "): " + out.trim());
        }
        Path appRoot = extractDir.resolve("QuPath-Rust.app");
        if (!Files.isDirectory(appRoot.resolve("Contents").resolve("MacOS"))) {
            throw new IOException("Extracted archive missing QuPath-Rust.app/Contents/MacOS.");
        }
        try {
            new ProcessBuilder("/usr/bin/xattr", "-dr", "com.apple.quarantine", appRoot.toString())
                    .redirectErrorStream(true)
                    .start()
                    .waitFor();
        } catch (Exception ignored) {}
        return appRoot;
    }

    static Path extractWindowsZip(Path zipPath, Path extractDir) throws IOException {
        Path normDest = extractDir.toAbsolutePath().normalize();
        byte[] buf = new byte[65536];
        try (ZipInputStream zis = new ZipInputStream(Files.newInputStream(zipPath))) {
            ZipEntry entry;
            while ((entry = zis.getNextEntry()) != null) {
                Path target = normDest.resolve(entry.getName()).normalize();
                if (!target.startsWith(normDest)) {
                    throw new IOException("Unsafe zip entry: " + entry.getName());
                }
                if (entry.isDirectory()) {
                    Files.createDirectories(target);
                } else {
                    Path parent = target.getParent();
                    if (parent != null) Files.createDirectories(parent);
                    try (OutputStream out = Files.newOutputStream(target)) {
                        int n;
                        while ((n = zis.read(buf)) != -1) {
                            out.write(buf, 0, n);
                        }
                    }
                }
                zis.closeEntry();
            }
        }
        Path appRoot = normDest.resolve("QuPath-Rust");
        if (!Files.isRegularFile(appRoot.resolve("QuPath-0.7.0.exe"))) {
            throw new IOException("Extracted Windows archive missing QuPath-Rust/QuPath-0.7.0.exe.");
        }
        return appRoot;
    }

    /**
     * Spawns a detached OS helper script that waits for the current JVM to exit,
     * atomically swaps the staged app into place, and relaunches QuPath-Rust.
     */
    public static void spawnSwapAndRelaunchHelper(PreparedUpdate prepared, Path openProjectPath) throws IOException {
        long pid = ProcessHandle.current().pid();
        Path tmpDir = Path.of(System.getProperty("java.io.tmpdir"));
        if (prepared.target().isMacAppBundle()) {
            Path script = tmpDir.resolve("qupath-rust-swap-" + pid + ".sh");
            String content = buildMacSwapScript(
                    pid,
                    prepared.target().installRoot(),
                    prepared.extractedAppRoot(),
                    prepared.stagingDir(),
                    openProjectPath);
            Files.writeString(script, content, StandardCharsets.UTF_8);
            try {
                Files.setPosixFilePermissions(script, Set.of(
                        PosixFilePermission.OWNER_READ,
                        PosixFilePermission.OWNER_WRITE,
                        PosixFilePermission.OWNER_EXECUTE));
            } catch (Exception ignored) {}
            new ProcessBuilder("/bin/sh", "-c",
                    "nohup /bin/sh " + shQuote(script.toString()) + " >/dev/null 2>&1 </dev/null &")
                    .directory(tmpDir.toFile())
                    .start();
        } else {
            Path script = tmpDir.resolve("qupath-rust-swap-" + pid + ".ps1");
            String content = buildWindowsSwapScript(
                    pid,
                    prepared.target().installRoot(),
                    prepared.extractedAppRoot(),
                    prepared.stagingDir(),
                    prepared.target().relaunchExecutable(),
                    openProjectPath);
            Files.writeString(script, content, StandardCharsets.UTF_8);
            new ProcessBuilder(
                    "cmd.exe", "/c", "start", "\"\"", "/b",
                    "powershell.exe", "-NoProfile", "-WindowStyle", "Hidden",
                    "-ExecutionPolicy", "Bypass", "-File", script.toString())
                    .directory(tmpDir.toFile())
                    .start();
        }
    }

    static String buildMacSwapScript(
            long pid, Path target, Path staged, Path stagingParent, Path openProjectPath) {
        String proj = openProjectPath != null ? openProjectPath.toAbsolutePath().normalize().toString() : "";
        return "#!/bin/sh\n"
                + "cd /tmp 2>/dev/null || cd /\n"
                + "PID=" + pid + "\n"
                + "TARGET=" + shQuote(target.toString()) + "\n"
                + "STAGED=" + shQuote(staged.toString()) + "\n"
                + "BACKUP=" + shQuote(target.toString() + ".old." + pid) + "\n"
                + "STAGING_PARENT=" + shQuote(stagingParent.toString()) + "\n"
                + "PROJECT=" + shQuote(proj) + "\n"
                + "i=0\n"
                + "while kill -0 \"$PID\" 2>/dev/null && [ $i -lt 150 ]; do\n"
                + "  sleep 0.2\n"
                + "  i=$((i + 1))\n"
                + "done\n"
                + "rm -rf \"$BACKUP\"\n"
                + "if mv \"$TARGET\" \"$BACKUP\"; then\n"
                + "  if mv \"$STAGED\" \"$TARGET\"; then\n"
                + "    rm -rf \"$BACKUP\"\n"
                + "    /usr/bin/xattr -dr com.apple.quarantine \"$TARGET\" 2>/dev/null || true\n"
                + "    ICNS=\"$TARGET/Contents/Resources/QuPath-0.7.0-arm64.icns\"\n"
                + "    if [ -f \"$ICNS\" ]; then\n"
                + "      /usr/bin/osascript -l JavaScript -e 'ObjC.import(\"AppKit\"); function run(argv) { var img = $.NSImage.alloc.initWithContentsOfFile(argv[1]); if (img) $.NSWorkspace.sharedWorkspace.setIconForFileOptions(img, argv[0], 0); }' \"$TARGET\" \"$ICNS\" >/dev/null 2>&1 || true\n"
                + "    fi\n"
                + "  else\n"
                + "    mv \"$BACKUP\" \"$TARGET\" 2>/dev/null || true\n"
                + "  fi\n"
                + "fi\n"
                + "rm -rf \"$STAGING_PARENT\"\n"
                + "if [ -n \"$PROJECT\" ] && [ -f \"$PROJECT\" ]; then\n"
                + "  /usr/bin/open -n -a \"$TARGET\" --args -p \"$PROJECT\"\n"
                + "else\n"
                + "  /usr/bin/open -n -a \"$TARGET\"\n"
                + "fi\n"
                + "rm -f \"$0\"\n";
    }

    static String buildWindowsSwapScript(
            long pid, Path target, Path staged, Path stagingParent, Path relaunchExe, Path openProjectPath) {
        String proj = openProjectPath != null ? openProjectPath.toAbsolutePath().normalize().toString() : "";
        return "$ErrorActionPreference = 'Stop'\n"
                + "Set-Location -LiteralPath $env:TEMP\n"
                + "$pidToWait = " + pid + "\n"
                + "$target = " + psQuote(target.toString()) + "\n"
                + "$staged = " + psQuote(staged.toString()) + "\n"
                + "$backup = " + psQuote(target.toString() + ".old." + pid) + "\n"
                + "$stagingParent = " + psQuote(stagingParent.toString()) + "\n"
                + "$exe = " + psQuote(relaunchExe.toString()) + "\n"
                + "$project = " + psQuote(proj) + "\n"
                + "for ($i = 0; $i -lt 150; $i++) {\n"
                + "  if (-not (Get-Process -Id $pidToWait -ErrorAction SilentlyContinue)) { break }\n"
                + "  Start-Sleep -Milliseconds 200\n"
                + "}\n"
                + "Start-Sleep -Milliseconds 300\n"
                + "$swapped = $false\n"
                + "for ($attempt = 0; $attempt -lt 15; $attempt++) {\n"
                + "  try {\n"
                + "    if (Test-Path -LiteralPath $backup) { Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction SilentlyContinue }\n"
                + "    Move-Item -LiteralPath $target -Destination $backup\n"
                + "    try {\n"
                + "      Move-Item -LiteralPath $staged -Destination $target\n"
                + "      $swapped = $true\n"
                + "      break\n"
                + "    } catch {\n"
                + "      if (Test-Path -LiteralPath $backup) { Move-Item -LiteralPath $backup -Destination $target -ErrorAction SilentlyContinue }\n"
                + "      throw\n"
                + "    }\n"
                + "  } catch {\n"
                + "    Start-Sleep -Milliseconds 400\n"
                + "  }\n"
                + "}\n"
                + "if ($swapped -and (Test-Path -LiteralPath $backup)) {\n"
                + "  Remove-Item -LiteralPath $backup -Recurse -Force -ErrorAction SilentlyContinue\n"
                + "}\n"
                + "if ($swapped) {\n"
                + "  try {\n"
                + "    $ico = Join-Path (Join-Path $target 'app') 'QuPath-Rust.ico'\n"
                + "    $iconLoc = if (Test-Path -LiteralPath $ico) { \"$ico,0\" } else { \"$exe,0\" }\n"
                + "    $ws = New-Object -ComObject WScript.Shell\n"
                + "    foreach ($lnk in @((Join-Path ([Environment]::GetFolderPath('Desktop')) 'QuPath-Rust.lnk'), (Join-Path ([Environment]::GetFolderPath('Programs')) 'QuPath-Rust.lnk'))) {\n"
                + "      if (Test-Path -LiteralPath $lnk) {\n"
                + "        $s = $ws.CreateShortcut($lnk)\n"
                + "        $s.IconLocation = $iconLoc\n"
                + "        $s.Save()\n"
                + "      }\n"
                + "    }\n"
                + "    Start-Process -FilePath 'ie4uinit.exe' -ArgumentList '-show' -WindowStyle Hidden -ErrorAction SilentlyContinue\n"
                + "  } catch {}\n"
                + "}\n"
                + "if (Test-Path -LiteralPath $stagingParent) {\n"
                + "  Remove-Item -LiteralPath $stagingParent -Recurse -Force -ErrorAction SilentlyContinue\n"
                + "}\n"
                + "if ($project -and (Test-Path -LiteralPath $project)) {\n"
                + "  Start-Process -FilePath $exe -ArgumentList @('-p', $project)\n"
                + "} else {\n"
                + "  Start-Process -FilePath $exe\n"
                + "}\n"
                + "Remove-Item -LiteralPath $MyInvocation.MyCommand.Path -Force -ErrorAction SilentlyContinue\n";
    }

    public static void cleanupStagingQuietly(PreparedUpdate prepared) {
        if (prepared != null && prepared.stagingDir() != null) {
            deleteRecursivelyQuietly(prepared.stagingDir());
        }
    }

    private static void deleteRecursivelyQuietly(Path dir) {
        if (dir == null || !Files.exists(dir)) return;
        try (var stream = Files.walk(dir)) {
            stream.sorted(Comparator.reverseOrder()).forEach(p -> {
                try {
                    Files.deleteIfExists(p);
                } catch (Exception ignored) {}
            });
        } catch (Exception ignored) {}
    }

    private static String shQuote(String s) {
        return "'" + s.replace("'", "'\"'\"'") + "'";
    }

    private static String psQuote(String s) {
        return "'" + s.replace("'", "''") + "'";
    }

    private static String getStr(JsonObject obj, String key, String def) {
        if (obj == null || !obj.has(key) || obj.get(key).isJsonNull()) return def;
        try {
            return obj.get(key).getAsString();
        } catch (Exception e) {
            return def;
        }
    }
}
