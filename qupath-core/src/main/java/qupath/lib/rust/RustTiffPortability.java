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
import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParseException;
import com.google.gson.JsonPrimitive;
import qupath.lib.images.servers.ImageServerBuilder;
import qupath.lib.images.servers.ImageServerBuilder.DefaultImageServerBuilder;
import qupath.lib.images.servers.ImageServerBuilder.ServerBuilder;
import qupath.lib.images.servers.ImageServerProvider;
import qupath.lib.images.servers.ImageServers;
import qupath.lib.io.GsonTools;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.FileAlreadyExistsException;
import java.nio.file.Files;
import java.nio.file.LinkOption;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.nio.file.attribute.BasicFileAttributes;
import java.nio.file.attribute.DosFileAttributes;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.security.SecureRandom;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Comparator;
import java.util.EnumSet;
import java.util.HexFormat;
import java.util.List;
import java.util.Locale;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;

/**
 * Compatibility helpers for persisting eligible simple non-RGB TIFF {@link ServerBuilder}
 * entries using stock QuPath's Bio-Formats provider so projects and {@code .qpdata} files
 * reopen cleanly in vanilla QuPath without requiring {@code qupath.lib.rust.RustTiffServerBuilder}.
 * <p>
 * Mirrors {@code qupath-desktop/src/portable_tiff.rs}:
 * <ul>
 *     <li>Only converts unwrapped {@code builderType="uri"} builders using
 *         {@code qupath.lib.rust.RustTiffServerBuilder} with explicit {@code metadata.isRGB=false},
 *         a simple {@code .tif}/{@code .tiff}/{@code .btf}/{@code .qptiff} URI (no query/fragment),
 *         and {@code args} equal to {@code []} or {@code ["--series", "<non-negative-int>"]}.</li>
 *     <li>When {@code args} is empty, writes {@code ["--series", "0"]} so vanilla Bio-Formats opens
 *         series 0 (matching Rust's default) rather than potentially selecting a different largest series.</li>
 *     <li>Never mutates files at open; project migrations run only on explicit save with hash
 *         verification, a non-destructive {@code .pre-bioformats.bak} backup, and atomic replacement.</li>
 * </ul>
 */
public final class RustTiffPortability {

    public static final String RUST_TIFF_PROVIDER = "qupath.lib.rust.RustTiffServerBuilder";
    public static final String BIOFORMATS_PROVIDER = "qupath.lib.images.servers.bioformats.BioFormatsServerBuilder";
    public static final String PRE_BIOFORMATS_BACKUP_SUFFIX = ".pre-bioformats.bak";

    private static final String[] SUPPORTED_TIFF_EXTENSIONS = { ".tif", ".tiff", ".btf", ".qptiff" };
    private static final SecureRandom RANDOM = new SecureRandom();
    private static final HexFormat HEX = HexFormat.of();

    static {
        // Ensure ImageServers registers the ServerBuilder SubTypeAdapterFactory on GsonTools.
        ImageServers.getServerBuilderFactory();
    }

    private RustTiffPortability() {}

    /**
     * Ensure {@link ImageServers} has registered its Gson {@link ServerBuilder} type adapters.
     */
    public static void ensureGsonRegistered() {
        ImageServers.getServerBuilderFactory();
    }

    /**
     * Snapshot captured before migrating a legacy {@code .qpproj} file during {@code syncChanges()}.
     */
    public record LegacyProjectSnapshot(byte[] originalBytes, Set<PosixFilePermission> posixPermissions) {}

    /**
     * Check whether the stock Bio-Formats {@link ImageServerBuilder} is installed in the current runtime.
     */
    public static boolean isBioFormatsInstalled() {
        return findInstalledBioFormatsProviderClass() != null;
    }

    /**
     * Find the installed {@code BioFormatsServerBuilder} provider class via {@link ImageServerProvider},
     * or {@code null} if {@code qupath-extension-bioformats} is not on the classpath.
     */
    @SuppressWarnings("unchecked")
    public static Class<? extends ImageServerBuilder<BufferedImage>> findInstalledBioFormatsProviderClass() {
        for (ImageServerBuilder<BufferedImage> provider :
                ImageServerProvider.getInstalledImageServerBuilders(BufferedImage.class)) {
            if (BIOFORMATS_PROVIDER.equals(provider.getClass().getName())) {
                return (Class<? extends ImageServerBuilder<BufferedImage>>) provider.getClass();
            }
        }
        return null;
    }

    /**
     * Check whether a URI string refers to a simple TIFF path eligible for Rust/Bio-Formats portability
     * (no query or fragment, ending in {@code .tif}, {@code .tiff}, {@code .btf}, or {@code .qptiff}).
     */
    public static boolean isEligibleTiffUriString(String uri) {
        if (uri == null || uri.isEmpty())
            return false;
        if (uri.indexOf('?') >= 0 || uri.indexOf('#') >= 0)
            return false;
        String lower = uri.toLowerCase(Locale.ROOT);
        for (String ext : SUPPORTED_TIFF_EXTENSIONS) {
            if (lower.endsWith(ext))
                return true;
        }
        return false;
    }

    /**
     * Check whether a {@link URI} is eligible for Rust/Bio-Formats TIFF portability.
     */
    public static boolean isEligibleTiffUri(URI uri) {
        return uri != null
                && uri.getRawQuery() == null
                && uri.getRawFragment() == null
                && isEligibleTiffUriString(uri.toString());
    }

    /**
     * Check whether {@code value} is an ASCII non-negative 32-bit integer string (e.g. {@code "0"}, {@code "2"}).
     */
    public static boolean isNonNegativeSeriesString(String value) {
        if (value == null || value.isEmpty())
            return false;
        for (int i = 0; i < value.length(); i++) {
            char c = value.charAt(i);
            if (c < '0' || c > '9')
                return false;
        }
        try {
            Integer.parseInt(value);
            return true;
        } catch (NumberFormatException e) {
            return false;
        }
    }

    /**
     * Parse Rust-supported TIFF builder arguments.
     *
     * @return non-negative series index if {@code args} is empty or {@code ["--series", "<non-negative-int>"]},
     *         or {@code -1} if any unsupported flag, malformed value, or extra argument is present.
     */
    public static int parseSupportedSeriesArgs(String... args) {
        if (args == null || args.length == 0)
            return 0;
        if (args.length == 2 && "--series".equals(args[0]) && isNonNegativeSeriesString(args[1])) {
            return Integer.parseInt(args[1]);
        }
        return -1;
    }

    /**
     * Check whether {@code args} is supported by the Rust TIFF reader and portable Bio-Formats conversion.
     */
    public static boolean isSupportedSeriesArgs(String... args) {
        return parseSupportedSeriesArgs(args) >= 0;
    }

    /**
     * Check whether a serialized {@code ServerBuilder} JSON element is an eligible legacy
     * {@code RustTiffServerBuilder} simple non-RGB TIFF builder.
     */
    public static boolean isEligibleLegacyBuilderJson(JsonElement element) {
        if (element == null || !element.isJsonObject())
            return false;
        JsonObject obj = element.getAsJsonObject();
        if (!hasStringField(obj, "builderType", "uri"))
            return false;
        if (!hasStringField(obj, "providerClassName", RUST_TIFF_PROVIDER))
            return false;
        JsonElement metaEl = obj.get("metadata");
        if (metaEl == null || !metaEl.isJsonObject())
            return false;
        JsonElement isRgbEl = metaEl.getAsJsonObject().get("isRGB");
        if (isRgbEl == null || !isRgbEl.isJsonPrimitive())
            return false;
        JsonPrimitive isRgbPrim = isRgbEl.getAsJsonPrimitive();
        if (!isRgbPrim.isBoolean() || isRgbPrim.getAsBoolean())
            return false;

        JsonElement uriEl = obj.get("uri");
        if (uriEl == null || !uriEl.isJsonPrimitive() || !uriEl.getAsJsonPrimitive().isString())
            return false;
        if (!isEligibleTiffUriString(uriEl.getAsString()))
            return false;

        JsonElement argsEl = obj.get("args");
        if (argsEl == null || !argsEl.isJsonArray())
            return false;
        JsonArray args = argsEl.getAsJsonArray();
        if (args.isEmpty())
            return true;
        if (args.size() == 2) {
            JsonElement flagEl = args.get(0);
            JsonElement valEl = args.get(1);
            return flagEl != null && flagEl.isJsonPrimitive() && flagEl.getAsJsonPrimitive().isString()
                    && "--series".equals(flagEl.getAsString())
                    && valEl != null && valEl.isJsonPrimitive() && valEl.getAsJsonPrimitive().isString()
                    && isNonNegativeSeriesString(valEl.getAsString());
        }
        return false;
    }

    /**
     * Check whether a serialized {@code ServerBuilder} JSON element uses {@code RustTiffServerBuilder}
     * (regardless of eligibility).
     */
    public static boolean isRustTiffBuilderJson(JsonElement element) {
        if (element == null || !element.isJsonObject())
            return false;
        JsonObject obj = element.getAsJsonObject();
        return hasStringField(obj, "providerClassName", RUST_TIFF_PROVIDER);
    }

    /**
     * Check whether a project {@code images} JSON array contains any eligible legacy
     * {@code RustTiffServerBuilder} entry.
     */
    public static boolean hasEligibleLegacyEntries(JsonElement imagesElement) {
        if (imagesElement == null || !imagesElement.isJsonArray())
            return false;
        for (JsonElement item : imagesElement.getAsJsonArray()) {
            if (item != null && item.isJsonObject()
                    && isEligibleLegacyBuilderJson(item.getAsJsonObject().get("serverBuilder"))) {
                return true;
            }
        }
        return false;
    }

    /**
     * Convert an eligible legacy {@code RustTiffServerBuilder} JSON object in place to
     * {@code BioFormatsServerBuilder}, inserting {@code ["--series", "0"]} when {@code args} is empty.
     *
     * @return {@code true} if the element was modified, {@code false} otherwise.
     */
    public static boolean convertServerBuilderJsonInPlace(JsonElement element) {
        if (!isEligibleLegacyBuilderJson(element))
            return false;
        JsonObject obj = element.getAsJsonObject();
        obj.addProperty("providerClassName", BIOFORMATS_PROVIDER);
        JsonArray args = obj.getAsJsonArray("args");
        if (args.isEmpty()) {
            JsonArray explicitZero = new JsonArray(2);
            explicitZero.add("--series");
            explicitZero.add("0");
            obj.add("args", explicitZero);
        }
        return true;
    }

    /**
     * Convert an embedded {@code ServerBuilder} JSON string if eligible; otherwise return it unchanged.
     */
    public static String convertEmbeddedServerBuilderJson(String json) {
        if (json == null || !json.contains(RUST_TIFF_PROVIDER))
            return json;
        ensureGsonRegistered();
        Gson gson = GsonTools.getInstance();
        JsonElement element = gson.fromJson(json, JsonElement.class);
        if (convertServerBuilderJsonInPlace(element)) {
            return gson.toJson(element);
        }
        return json;
    }

    /**
     * Check whether an in-memory {@link ServerBuilder} is an eligible legacy {@code RustTiffServerBuilder}.
     */
    public static boolean isEligibleLegacyServerBuilder(ServerBuilder<?> builder) {
        if (!(builder instanceof DefaultImageServerBuilder<?>))
            return false;
        ensureGsonRegistered();
        JsonElement tree = GsonTools.getInstance().toJsonTree(builder, ServerBuilder.class);
        return isEligibleLegacyBuilderJson(tree);
    }

    /**
     * Serialize a {@link ServerBuilder} to JSON, converting eligible legacy {@code RustTiffServerBuilder}
     * instances to portable {@code BioFormatsServerBuilder} unless {@code preserveLegacy} is {@code true}.
     */
    public static JsonElement toPortableServerBuilderJson(Gson gson, ServerBuilder<?> builder, boolean preserveLegacy) {
        ensureGsonRegistered();
        JsonElement tree = gson.toJsonTree(builder, ServerBuilder.class);
        if (!preserveLegacy) {
            convertServerBuilderJsonInPlace(tree);
        }
        return tree;
    }

    /**
     * Convert an eligible legacy {@link ServerBuilder} instance to a portable {@code BioFormatsServerBuilder}
     * {@link ServerBuilder} instance; ineligible builders are returned unchanged.
     */
    @SuppressWarnings("unchecked")
    public static <T> ServerBuilder<T> toPortableServerBuilder(ServerBuilder<T> builder) {
        if (!(builder instanceof DefaultImageServerBuilder<?>))
            return builder;
        ensureGsonRegistered();
        Gson gson = GsonTools.getInstance();
        JsonElement tree = gson.toJsonTree(builder, ServerBuilder.class);
        if (!convertServerBuilderJsonInPlace(tree))
            return builder;
        return (ServerBuilder<T>) gson.fromJson(tree, ServerBuilder.class);
    }

    /**
     * Prevent saving an entry from regressing an existing non-Rust {@link DefaultImageServerBuilder}
     * (e.g. a vanilla {@code BioFormatsServerBuilder} for an RGB TIFF opened through the Rust fast path)
     * into {@code RustTiffServerBuilder} for the same URI, while preserving any updated metadata.
     */
    @SuppressWarnings("unchecked")
    public static <T> ServerBuilder<T> preserveOriginalProviderIfRustReplaced(
            ServerBuilder<T> original,
            ServerBuilder<T> candidate) {
        if (original == null || candidate == null)
            return candidate;
        if (!(original instanceof DefaultImageServerBuilder<?> origDef)
                || !(candidate instanceof DefaultImageServerBuilder<?> candDef)) {
            return candidate;
        }
        if (!Objects.equals(origDef.getURI(), candDef.getURI()))
            return candidate;
        ensureGsonRegistered();
        Gson gson = GsonTools.getInstance();
        JsonElement origTree = gson.toJsonTree(original, ServerBuilder.class);
        JsonElement candTree = gson.toJsonTree(candidate, ServerBuilder.class);
        if (origTree == null || !origTree.isJsonObject() || candTree == null || !candTree.isJsonObject())
            return candidate;
        JsonObject origObj = origTree.getAsJsonObject();
        JsonObject candObj = candTree.getAsJsonObject();
        if (!hasStringField(candObj, "providerClassName", RUST_TIFF_PROVIDER))
            return candidate;
        JsonElement origProviderEl = origObj.get("providerClassName");
        if (origProviderEl == null || !origProviderEl.isJsonPrimitive() || !origProviderEl.getAsJsonPrimitive().isString())
            return candidate;
        String origProvider = origProviderEl.getAsString();
        if (RUST_TIFF_PROVIDER.equals(origProvider))
            return candidate;

        // Keep original providerClassName and args, adopt updated metadata from candidate when present.
        if (candObj.has("metadata")) {
            origObj.add("metadata", candObj.get("metadata"));
        }
        return (ServerBuilder<T>) gson.fromJson(origObj, ServerBuilder.class);
    }

    /**
     * Rewrite eligible legacy {@code RustTiffServerBuilder} entries in a {@code .qpproj} JSON string
     * by replacing only the exact {@code providerClassName} (and empty {@code args}) JSON tokens,
     * preserving all formatting, dates, floats, extension fields, non-eligible entries, and unrelated
     * strings byte-for-byte.
     */
    public static String convertProjectJson(String src) throws IOException {
        if (src == null)
            throw new IOException("Project JSON is null");
        ensureGsonRegistered();
        Gson gson = GsonTools.getInstance();
        try {
            JsonElement parsed = gson.fromJson(src, JsonElement.class);
            if (parsed == null || !parsed.isJsonObject())
                throw new IOException("Expected a JSON object for QuPath project");
        } catch (JsonParseException e) {
            throw new IOException("Invalid project JSON: " + e.getMessage(), e);
        }

        JsonSpanScanner scanner = new JsonSpanScanner(src, gson);
        Span rootSpan = scanner.readRootObjectSpan();
        List<FieldSpan> rootFields = scanner.readObjectFieldSpans(rootSpan);
        Span imagesSpan = null;
        for (FieldSpan field : rootFields) {
            if ("images".equals(field.key())) {
                imagesSpan = field.valueSpan();
                break;
            }
        }
        if (imagesSpan == null || src.charAt(imagesSpan.start()) != '[') {
            return src;
        }

        List<Span> imageItems = scanner.readArrayElementSpans(imagesSpan);
        List<TokenEdit> edits = new ArrayList<>();
        for (Span itemSpan : imageItems) {
            if (itemSpan.start() >= itemSpan.end() || src.charAt(itemSpan.start()) != '{')
                continue;
            Span builderSpan = null;
            for (FieldSpan field : scanner.readObjectFieldSpans(itemSpan)) {
                if ("serverBuilder".equals(field.key())) {
                    builderSpan = field.valueSpan();
                }
            }
            if (builderSpan == null || src.charAt(builderSpan.start()) != '{')
                continue;
            String rawBuilder = src.substring(builderSpan.start(), builderSpan.end());
            JsonElement builderJson;
            try {
                builderJson = gson.fromJson(rawBuilder, JsonElement.class);
            } catch (JsonParseException e) {
                throw new IOException("Invalid serverBuilder JSON: " + e.getMessage(), e);
            }
            if (!isEligibleLegacyBuilderJson(builderJson))
                continue;

            Span providerSpan = null;
            Span argsSpan = null;
            for (FieldSpan field : scanner.readObjectFieldSpans(builderSpan)) {
                if ("providerClassName".equals(field.key())) {
                    if (providerSpan != null)
                        throw new IOException("Duplicate providerClassName field in serverBuilder");
                    providerSpan = field.valueSpan();
                } else if ("args".equals(field.key())) {
                    if (argsSpan != null)
                        throw new IOException("Duplicate args field in serverBuilder");
                    argsSpan = field.valueSpan();
                }
            }
            if (providerSpan == null || argsSpan == null)
                continue;

            edits.add(new TokenEdit(providerSpan, "\"" + BIOFORMATS_PROVIDER + "\""));
            JsonArray args = builderJson.getAsJsonObject().getAsJsonArray("args");
            if (args.isEmpty()) {
                edits.add(new TokenEdit(argsSpan, "[\"--series\",\"0\"]"));
            }
        }

        if (edits.isEmpty())
            return src;

        edits.sort(Comparator.comparingInt(e -> e.span().start()));
        StringBuilder out = new StringBuilder(src.length() + edits.size() * 48);
        int cursor = 0;
        for (TokenEdit edit : edits) {
            int start = edit.span().start();
            int end = edit.span().end();
            if (start < cursor)
                throw new IOException("Overlapping JSON token edits while converting project");
            out.append(src, cursor, start);
            out.append(edit.replacement());
            cursor = end;
        }
        out.append(src, cursor, src.length());
        return out.toString();
    }

    /**
     * Compute the {@code .pre-bioformats.bak} sibling path for a project file.
     */
    public static Path preBioFormatsBackupPath(Path projectPath) {
        return projectPath.resolveSibling(projectPath.getFileName().toString() + PRE_BIOFORMATS_BACKUP_SUFFIX);
    }

    /**
     * Compute the lowercase SHA-256 hex digest of {@code bytes}.
     */
    public static String sha256Hex(byte[] bytes) {
        try {
            MessageDigest md = MessageDigest.getInstance("SHA-256");
            return HEX.formatHex(md.digest(bytes));
        } catch (NoSuchAlgorithmException e) {
            throw new IllegalStateException("SHA-256 unavailable", e);
        }
    }

    /**
     * Migrate an existing legacy {@code .qpproj} file in place on explicit save.
     * Refuses symlinks, read-only files, stale/modified files, and conflicting existing backups.
     *
     * @return {@code true} if the project file was updated, {@code false} if no eligible changes were needed.
     */
    public static boolean migrateProjectFile(Path path, String expectedHash) throws IOException {
        Set<PosixFilePermission> posixPerms = verifyWritableRegularFileAndReadPerms(path);
        byte[] originalBytes = Files.readAllBytes(path);
        verifyExpectedHash(originalBytes, expectedHash);

        String original = new String(originalBytes, StandardCharsets.UTF_8);
        String converted = convertProjectJson(original);
        if (converted.equals(original)) {
            return false;
        }

        ensurePreBioFormatsBackup(path, originalBytes, posixPerms);

        Path tmp = createTempSiblingPath(path);
        writeNewFile(tmp, converted.getBytes(StandardCharsets.UTF_8), posixPerms);
        boolean replaced = false;
        try {
            verifyUnchangedOnDisk(path, originalBytes);
            replaceFile(tmp, path);
            replaced = true;
            return true;
        } finally {
            if (!replaced) {
                try {
                    Files.deleteIfExists(tmp);
                } catch (IOException ignored) {
                }
            }
        }
    }

    /**
     * Validate a legacy {@code .qpproj} file and write its one-time {@code .pre-bioformats.bak} backup
     * before a full {@code syncChanges()} write.
     */
    public static LegacyProjectSnapshot prepareLegacyProjectBackup(Path path, String expectedHash) throws IOException {
        Set<PosixFilePermission> posixPerms = verifyWritableRegularFileAndReadPerms(path);
        byte[] originalBytes = Files.readAllBytes(path);
        verifyExpectedHash(originalBytes, expectedHash);
        ensurePreBioFormatsBackup(path, originalBytes, posixPerms);
        return new LegacyProjectSnapshot(originalBytes, posixPerms);
    }

    /**
     * Verify that {@code path} on disk still contains {@code expectedOriginalBytes}.
     */
    public static void verifyUnchangedOnDisk(Path path, byte[] expectedOriginalBytes) throws IOException {
        byte[] currentBytes = Files.readAllBytes(path);
        if (!Arrays.equals(currentBytes, expectedOriginalBytes)) {
            throw new IOException("Project changed on disk. Reopen it before saving.");
        }
    }

    /**
     * Read POSIX permissions of {@code path} if it exists on a POSIX filesystem, otherwise return {@code null}.
     */
    public static Set<PosixFilePermission> readPosixPermissionsIfExists(Path path) {
        if (path == null || !Files.exists(path, LinkOption.NOFOLLOW_LINKS))
            return null;
        try {
            return Files.getPosixFilePermissions(path, LinkOption.NOFOLLOW_LINKS);
        } catch (UnsupportedOperationException | IOException e) {
            return null;
        }
    }

    /**
     * Create a unique temporary sibling path for atomic project writes.
     */
    public static Path createTempSiblingPath(Path target) {
        return target.resolveSibling(target.getFileName().toString() + "." + randomTokenHex() + ".tmp");
    }

    /**
     * Create a brand-new file (failing if it already exists), preserving POSIX permissions when supported
     * (never starting with broader permissions even if a share rejects {@code chmod}), writing all bytes
     * and syncing to disk. Deletes the partial file on write/sync failure.
     */
    public static void writeNewFile(Path path, byte[] bytes, Set<PosixFilePermission> posixPerms) throws IOException {
        var options = EnumSet.of(StandardOpenOption.WRITE, StandardOpenOption.CREATE_NEW);
        FileChannel channel;
        if (posixPerms != null) {
            try {
                channel = FileChannel.open(path, options, PosixFilePermissions.asFileAttribute(posixPerms));
            } catch (UnsupportedOperationException e) {
                channel = FileChannel.open(path, options);
            }
        } else {
            channel = FileChannel.open(path, options);
        }

        boolean ok = false;
        try (FileChannel ch = channel) {
            if (posixPerms != null) {
                try {
                    // Restore any bits masked by umask where supported; ignore SMB shares prohibiting chmod.
                    Files.setPosixFilePermissions(path, posixPerms);
                } catch (UnsupportedOperationException | IOException ignored) {
                }
            }
            ByteBuffer buf = ByteBuffer.wrap(bytes);
            while (buf.hasRemaining()) {
                ch.write(buf);
            }
            ch.force(true);
            ok = true;
        } finally {
            if (!ok) {
                try {
                    Files.deleteIfExists(path);
                } catch (IOException ignored) {
                }
            }
        }
    }

    /**
     * Atomically replace {@code target} with {@code tmp}, falling back to standard replace when
     * the filesystem does not support {@link StandardCopyOption#ATOMIC_MOVE}.
     */
    public static void replaceFile(Path tmp, Path target) throws IOException {
        try {
            Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING, StandardCopyOption.ATOMIC_MOVE);
        } catch (AtomicMoveNotSupportedException e) {
            Files.move(tmp, target, StandardCopyOption.REPLACE_EXISTING);
        }
    }

    private static Set<PosixFilePermission> verifyWritableRegularFileAndReadPerms(Path path) throws IOException {
        return verifyWritableRegularFileAndReadPerms(path, Files::isWritable, RustTiffPortability::isDosReadOnly);
    }

    static Set<PosixFilePermission> verifyWritableRegularFileAndReadPerms(
            Path path, Predicate<Path> isWritableCheck) throws IOException {
        return verifyWritableRegularFileAndReadPerms(path, isWritableCheck, RustTiffPortability::isDosReadOnly);
    }

    static Set<PosixFilePermission> verifyWritableRegularFileAndReadPerms(
            Path path, Predicate<Path> isWritableCheck, Predicate<Path> dosReadOnlyCheck) throws IOException {
        BasicFileAttributes attrs = Files.readAttributes(path, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
        if (!attrs.isRegularFile()) {
            throw new IOException("Expected a writable regular project file");
        }
        Set<PosixFilePermission> posixPerms = null;
        try {
            posixPerms = Files.getPosixFilePermissions(path, LinkOption.NOFOLLOW_LINKS);
        } catch (UnsupportedOperationException | IOException ignored) {
        }
        if (posixPerms != null) {
            boolean anyWriteBit = posixPerms.contains(PosixFilePermission.OWNER_WRITE)
                    || posixPerms.contains(PosixFilePermission.GROUP_WRITE)
                    || posixPerms.contains(PosixFilePermission.OTHERS_WRITE);
            if (!anyWriteBit) {
                throw new IOException("Expected a writable regular project file");
            }
        }
        if (dosReadOnlyCheck.test(path)) {
            throw new IOException("Expected a writable regular project file");
        }
        if (!isWritableCheck.test(path)) {
            IOException writeProbeError = probeOpenForWrite(path, posixPerms != null);
            if (writeProbeError != null) {
                throw new IOException("Expected a writable regular project file", writeProbeError);
            }
        }
        return posixPerms;
    }

    private static boolean isDosReadOnly(Path path) {
        try {
            DosFileAttributes dosAttrs = Files.readAttributes(path, DosFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
            return dosAttrs.isReadOnly();
        } catch (UnsupportedOperationException | IOException ignored) {
            return false;
        }
    }

    /**
     * Authoritative non-destructive write-access probe used when {@link Files#isWritable(Path)}
     * returns {@code false} on a non-read-only regular file.
     * <p>
     * On Windows SMB/UNC shares granting write access through Active Directory domain-local
     * groups (AGDLP), OpenJDK's {@code Files.isWritable(Path)} runs local Win32
     * {@code AccessCheck} against the workstation token and returns false negatives
     * (JDK-8034057 / JDK-8255250). Opening the existing file for write without modifying or
     * truncating it delegates the permission check to the file server.
     *
     * @return {@code null} if the file can be opened for write, or the failing {@link IOException}.
     */
    static IOException probeOpenForWrite(Path path, boolean isPosix) {
        // On POSIX, pass NOFOLLOW_LINKS (O_NOFOLLOW) so a concurrent symlink swap cannot be
        // followed. On Windows, omit NOFOLLOW_LINKS here because it maps to
        // FILE_FLAG_OPEN_REPARSE_POINT, which can break regular files backed by Windows Server
        // Data Deduplication or Cloud Files / OneDrive filter drivers; symlinks and junctions
        // are already rejected via NOFOLLOW_LINKS attribute checks.
        try {
            if (isPosix) {
                try (FileChannel ignored = FileChannel.open(path, StandardOpenOption.WRITE, LinkOption.NOFOLLOW_LINKS)) {
                    return null;
                } catch (UnsupportedOperationException ignored) {
                    // Fall through to plain open after re-checking NOFOLLOW_LINKS attributes.
                }
            }
            BasicFileAttributes attrs = Files.readAttributes(path, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
            if (!attrs.isRegularFile()) {
                return new IOException("Not a regular file");
            }
            try (FileChannel ignored = FileChannel.open(path, StandardOpenOption.WRITE)) {
                return null;
            }
        } catch (IOException e) {
            return e;
        }
    }

    private static void verifyExpectedHash(byte[] originalBytes, String expectedHash) throws IOException {
        if (expectedHash == null || !sha256Hex(originalBytes).equals(expectedHash)) {
            throw new IOException("Project changed on disk. Reopen it before saving.");
        }
    }

    private static void ensurePreBioFormatsBackup(
            Path projectPath,
            byte[] originalBytes,
            Set<PosixFilePermission> posixPerms) throws IOException {
        Path backup = preBioFormatsBackupPath(projectPath);
        try {
            writeNewFile(backup, originalBytes, posixPerms);
        } catch (FileAlreadyExistsException e) {
            BasicFileAttributes backupAttrs = Files.readAttributes(
                    backup, BasicFileAttributes.class, LinkOption.NOFOLLOW_LINKS);
            if (!backupAttrs.isRegularFile() || !Arrays.equals(Files.readAllBytes(backup), originalBytes)) {
                throw new IOException("A different project backup already exists", e);
            }
        }
    }

    private static String randomTokenHex() {
        byte[] bytes = new byte[16];
        RANDOM.nextBytes(bytes);
        return HEX.formatHex(bytes);
    }

    private static boolean hasStringField(JsonObject obj, String key, String expected) {
        JsonElement el = obj.get(key);
        return el != null
                && el.isJsonPrimitive()
                && el.getAsJsonPrimitive().isString()
                && expected.equals(el.getAsString());
    }

    private record Span(int start, int end) {}

    private record FieldSpan(String key, Span valueSpan) {}

    private record TokenEdit(Span span, String replacement) {}

    /**
     * Minimal RFC 8259 (plus lenient NaN/Infinity tokens) span scanner for exact token-level JSON edits.
     */
    private static final class JsonSpanScanner {
        private final String src;
        private final int len;
        private final Gson gson;
        private int pos;

        JsonSpanScanner(String src, Gson gson) {
            this.src = src;
            this.len = src.length();
            this.gson = gson;
        }

        Span readRootObjectSpan() throws IOException {
            pos = 0;
            skipWhitespace();
            if (pos >= len || src.charAt(pos) != '{')
                throw new IOException("Expected JSON object at start of project file");
            Span span = skipObjectSpan();
            skipWhitespace();
            if (pos != len)
                throw new IOException("Unexpected trailing tokens in project JSON");
            return span;
        }

        List<FieldSpan> readObjectFieldSpans(Span objectSpan) throws IOException {
            pos = objectSpan.start();
            expect('{');
            skipWhitespace();
            List<FieldSpan> fields = new ArrayList<>();
            if (pos < objectSpan.end() && src.charAt(pos) == '}') {
                pos++;
                return fields;
            }
            while (pos < objectSpan.end()) {
                skipWhitespace();
                Span keySpan = readStringSpan();
                String key = decodeJsonString(keySpan);
                skipWhitespace();
                expect(':');
                skipWhitespace();
                Span valueSpan = skipValueSpan();
                fields.add(new FieldSpan(key, valueSpan));
                skipWhitespace();
                if (pos >= len)
                    throw new IOException("Unterminated JSON object");
                char c = src.charAt(pos);
                if (c == ',') {
                    pos++;
                } else if (c == '}') {
                    pos++;
                    break;
                } else {
                    throw new IOException("Expected ',' or '}' in JSON object at offset " + pos);
                }
            }
            return fields;
        }

        List<Span> readArrayElementSpans(Span arraySpan) throws IOException {
            pos = arraySpan.start();
            expect('[');
            skipWhitespace();
            List<Span> elements = new ArrayList<>();
            if (pos < arraySpan.end() && src.charAt(pos) == ']') {
                pos++;
                return elements;
            }
            while (pos < arraySpan.end()) {
                skipWhitespace();
                elements.add(skipValueSpan());
                skipWhitespace();
                if (pos >= len)
                    throw new IOException("Unterminated JSON array");
                char c = src.charAt(pos);
                if (c == ',') {
                    pos++;
                } else if (c == ']') {
                    pos++;
                    break;
                } else {
                    throw new IOException("Expected ',' or ']' in JSON array at offset " + pos);
                }
            }
            return elements;
        }

        private Span skipValueSpan() throws IOException {
            skipWhitespace();
            if (pos >= len)
                throw new IOException("Unexpected end of JSON");
            char c = src.charAt(pos);
            return switch (c) {
                case '"' -> readStringSpan();
                case '{' -> skipObjectSpan();
                case '[' -> skipArraySpan();
                default -> skipPrimitiveSpan();
            };
        }

        private Span skipObjectSpan() throws IOException {
            int start = pos;
            expect('{');
            skipWhitespace();
            if (pos < len && src.charAt(pos) == '}') {
                pos++;
                return new Span(start, pos);
            }
            while (true) {
                skipWhitespace();
                readStringSpan();
                skipWhitespace();
                expect(':');
                skipValueSpan();
                skipWhitespace();
                if (pos >= len)
                    throw new IOException("Unterminated JSON object");
                char c = src.charAt(pos);
                if (c == ',') {
                    pos++;
                } else if (c == '}') {
                    pos++;
                    return new Span(start, pos);
                } else {
                    throw new IOException("Expected ',' or '}' in JSON object at offset " + pos);
                }
            }
        }

        private Span skipArraySpan() throws IOException {
            int start = pos;
            expect('[');
            skipWhitespace();
            if (pos < len && src.charAt(pos) == ']') {
                pos++;
                return new Span(start, pos);
            }
            while (true) {
                skipValueSpan();
                skipWhitespace();
                if (pos >= len)
                    throw new IOException("Unterminated JSON array");
                char c = src.charAt(pos);
                if (c == ',') {
                    pos++;
                } else if (c == ']') {
                    pos++;
                    return new Span(start, pos);
                } else {
                    throw new IOException("Expected ',' or ']' in JSON array at offset " + pos);
                }
            }
        }

        private Span readStringSpan() throws IOException {
            int start = pos;
            expect('"');
            while (pos < len) {
                char c = src.charAt(pos++);
                if (c == '"') {
                    return new Span(start, pos);
                }
                if (c == '\\') {
                    if (pos >= len)
                        throw new IOException("Unterminated escape in JSON string");
                    char esc = src.charAt(pos++);
                    if (esc == 'u') {
                        if (pos + 4 > len)
                            throw new IOException("Truncated unicode escape in JSON string");
                        pos += 4;
                    }
                } else if (c < 0x20) {
                    throw new IOException("Unescaped control character in JSON string");
                }
            }
            throw new IOException("Unterminated JSON string");
        }

        private Span skipPrimitiveSpan() throws IOException {
            int start = pos;
            while (pos < len) {
                char c = src.charAt(pos);
                if (c == ',' || c == '}' || c == ']' || isWhitespace(c))
                    break;
                pos++;
            }
            if (pos == start)
                throw new IOException("Unexpected token in JSON at offset " + pos);
            return new Span(start, pos);
        }

        private String decodeJsonString(Span span) throws IOException {
            try {
                return gson.fromJson(src.substring(span.start(), span.end()), String.class);
            } catch (JsonParseException e) {
                throw new IOException("Invalid JSON string at offset " + span.start(), e);
            }
        }

        private void expect(char expected) throws IOException {
            if (pos >= len || src.charAt(pos) != expected) {
                throw new IOException("Expected '" + expected + "' in JSON at offset " + pos);
            }
            pos++;
        }

        private void skipWhitespace() {
            while (pos < len && isWhitespace(src.charAt(pos))) {
                pos++;
            }
        }

        private static boolean isWhitespace(char c) {
            return c == ' ' || c == '\t' || c == '\r' || c == '\n';
        }
    }
}
