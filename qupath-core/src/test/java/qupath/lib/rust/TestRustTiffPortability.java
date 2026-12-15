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
import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.ImageServerBuilder.DefaultImageServerBuilder;
import qupath.lib.images.servers.ImageServerBuilder.ServerBuilder;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.PixelType;
import qupath.lib.images.servers.RotatedImageServer;
import qupath.lib.io.GsonTools;
import qupath.lib.io.PathIO;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.projects.Project;
import qupath.lib.projects.ProjectIO;
import qupath.lib.projects.ProjectImageEntry;
import qupath.lib.projects.Projects;

import java.awt.image.BufferedImage;
import java.io.ByteArrayInputStream;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.net.URI;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.PosixFilePermission;
import java.nio.file.attribute.PosixFilePermissions;
import java.util.List;
import java.util.Set;

import static org.junit.jupiter.api.Assertions.*;

class TestRustTiffPortability {

    private static final String RUST = RustTiffPortability.RUST_TIFF_PROVIDER;
    private static final String BIO = RustTiffPortability.BIOFORMATS_PROVIDER;

    private static ImageServerMetadata nonRgbMeta(String name, double pixelWidthMicrons) {
        return new ImageServerMetadata.Builder()
                .name(name)
                .width(1088)
                .height(1024)
                .rgb(false)
                .pixelType(PixelType.UINT16)
                .channels(ImageChannel.getDefaultChannelList(2))
                .pixelSizeMicrons(pixelWidthMicrons, pixelWidthMicrons)
                .levelsFromDownsamples(1.0)
                .build();
    }

    private static ImageServerMetadata rgbMeta(String name, double pixelWidthMicrons) {
        return new ImageServerMetadata.Builder()
                .name(name)
                .width(1088)
                .height(1024)
                .rgb(true)
                .pixelType(PixelType.UINT8)
                .channels(ImageChannel.getDefaultRGBChannels())
                .pixelSizeMicrons(pixelWidthMicrons, pixelWidthMicrons)
                .levelsFromDownsamples(1.0)
                .build();
    }

    @SuppressWarnings("unchecked")
    private static ServerBuilder<BufferedImage> serverBuilderFromJson(JsonObject obj) {
        RustTiffPortability.ensureGsonRegistered();
        return GsonTools.getInstance().fromJson(obj, ServerBuilder.class);
    }

    private static JsonObject serverBuilderToJson(ServerBuilder<?> builder) {
        RustTiffPortability.ensureGsonRegistered();
        return GsonTools.getInstance().toJsonTree(builder, ServerBuilder.class).getAsJsonObject();
    }

    private static JsonObject rawUriBuilder(String provider, String uri, List<String> args, JsonObject metadata) {
        JsonObject obj = new JsonObject();
        obj.addProperty("builderType", "uri");
        obj.addProperty("providerClassName", provider);
        obj.addProperty("uri", uri);
        if (args != null) {
            JsonArray arr = new JsonArray();
            for (String a : args) {
                arr.add(a);
            }
            obj.add("args", arr);
        }
        if (metadata != null) {
            obj.add("metadata", metadata);
        }
        return obj;
    }

    @Test
    void onlyKnownNonRgbTiffBuildersAreConverted() {
        Gson gson = GsonTools.getInstance();
        JsonObject metaFalse = new JsonObject();
        metaFalse.addProperty("isRGB", false);

        JsonObject base = rawUriBuilder(RUST, "file:///Z:/A.ome.tif", List.of(), metaFalse);
        String convertedRaw = RustTiffPortability.convertEmbeddedServerBuilderJson(gson.toJson(base));
        JsonObject actual = gson.fromJson(convertedRaw, JsonObject.class);
        assertEquals(BIO, actual.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(actual.getAsJsonArray("args")));

        // Explicit series is preserved across all supported TIFF extensions (case-insensitive)
        for (String uri : List.of("file:///Z:/A.tif", "file:///Z:/A.TIFF", "file:///Z:/A.btf", "file:///Z:/A.QPTIFF")) {
            JsonObject withSeries = rawUriBuilder(RUST, uri, List.of("--series", "2"), metaFalse.deepCopy());
            JsonObject out = gson.fromJson(
                    RustTiffPortability.convertEmbeddedServerBuilderJson(gson.toJson(withSeries)),
                    JsonObject.class);
            assertEquals(BIO, out.get("providerClassName").getAsString());
            assertEquals(List.of("--series", "2"), jsonStringList(out.getAsJsonArray("args")));
        }

        // Ineligible builders must remain byte-for-byte untouched
        JsonObject metaTrue = new JsonObject();
        metaTrue.addProperty("isRGB", true);
        JsonObject metaStringFalse = new JsonObject();
        metaStringFalse.addProperty("isRGB", "false");

        List<JsonObject> ineligible = List.of(
                withField(base, "providerClassName", gson.toJsonTree("other.Builder")),
                withField(base, "metadata", new JsonObject()),
                withField(base, "metadata", metaTrue),
                withField(base, "metadata", metaStringFalse),
                withoutField(base, "metadata"),
                withField(base, "args", gson.toJsonTree(List.of("--series", "-1"))),
                withField(base, "args", gson.toJsonTree(List.of("--series", "+0"))),
                withField(base, "args", gson.toJsonTree(List.of("--series", "999999999999"))),
                withField(base, "args", gson.toJsonTree(List.of("--series"))),
                withField(base, "args", gson.toJsonTree(List.of("--series", "0", "--extra"))),
                withField(base, "args", gson.toJsonTree(List.of("--name", "macro"))),
                withField(base, "args", gson.toJsonTree(List.of("--dims", "XYTCZ"))),
                withField(base, "args", gson.toJsonTree(List.of("--bfOptions", "k=v"))),
                withoutField(base, "args"),
                withField(base, "builderType", gson.toJsonTree("rotated")),
                withField(base, "uri", gson.toJsonTree("file:///other.svs")),
                withField(base, "uri", gson.toJsonTree("file:///other.svs?x=.tif")),
                withField(base, "uri", gson.toJsonTree("file:///Z:/A.ome.tif?series=1")),
                withField(base, "uri", gson.toJsonTree("file:///Z:/A.ome.tif#1"))
        );
        for (JsonObject candidate : ineligible) {
            String src = gson.toJson(candidate);
            assertEquals(src, RustTiffPortability.convertEmbeddedServerBuilderJson(src),
                    "Ineligible builder should remain unchanged: " + src);
        }

        // Strict argument parser checks
        assertEquals(0, RustTiffPortability.parseSupportedSeriesArgs());
        assertEquals(0, RustTiffPortability.parseSupportedSeriesArgs((String[]) null));
        assertEquals(0, RustTiffPortability.parseSupportedSeriesArgs("--series", "0"));
        assertEquals(7, RustTiffPortability.parseSupportedSeriesArgs("--series", "7"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("--series", "-1"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("--series"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("-s", "0"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("--dims", "XYTCZ"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("--bfOptions", "a=b"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("--name", "macro"));
        assertEquals(-1, RustTiffPortability.parseSupportedSeriesArgs("--series", "0", "--dims", "XYTCZ"));
    }

    @Test
    void tokenPreservingProjectConversionPreservesFormattingUnrelatedStringsAndIneligibleEntries() throws IOException {
        String original = """
                {
                  "version": "0.7.0",
                  "createTimestamp": 1700000000000,
                  "modifyTimestamp": 1700000000001,
                  "customExtensionField": 1.0000,
                  "images": [
                    {
                      "entryID": 1,
                      "imageName": "qupath.lib.rust.RustTiffServerBuilder",
                      "serverBuilder": {
                        "builderType": "uri",
                        "providerClassName": "qupath.lib.rust.RustTiffServerBuilder",
                        "uri": "file:///Z:/LN%20&%20PT/slide.ome.tif",
                        "args": [],
                        "metadata": {
                          "isRGB": false,
                          "magnification": NaN,
                          "width": 1088,
                          "height": 1024
                        }
                      }
                    },
                    {
                      "entryID": 2,
                      "serverBuilder": {
                        "builderType": "uri",
                        "providerClassName": "qupath.lib.rust.RustTiffServerBuilder",
                        "uri": "file:///Z:/LN%20&%20PT/multi.ome.tif",
                        "args": [
                          "--series",
                          "2"
                        ],
                        "metadata": {
                          "isRGB": false
                        }
                      }
                    },
                    {
                      "entryID": 3,
                      "serverBuilder": {
                        "builderType": "uri",
                        "providerClassName": "qupath.lib.rust.RustTiffServerBuilder",
                        "uri": "file:///Z:/rgb.tif",
                        "args": [],
                        "metadata": {
                          "isRGB": true
                        }
                      }
                    },
                    {
                      "entryID": 4,
                      "serverBuilder": {
                        "builderType": "rotated",
                        "rotation": "ROTATE_90",
                        "builder": {
                          "builderType": "uri",
                          "providerClassName": "qupath.lib.rust.RustTiffServerBuilder",
                          "uri": "file:///Z:/rot.ome.tif",
                          "args": [],
                          "metadata": {
                            "isRGB": false
                          }
                        }
                      }
                    }
                  ]
                }
                """;

        String converted = RustTiffPortability.convertProjectJson(original);
        assertTrue(converted.contains("\"customExtensionField\": 1.0000"), "Exact float formatting must survive");
        assertTrue(converted.contains("\"imageName\": \"qupath.lib.rust.RustTiffServerBuilder\""),
                "Unrelated strings containing the Rust provider name must survive");
        assertTrue(converted.contains("\"magnification\": NaN"), "Lenient NaN metadata tokens must survive");

        JsonObject parsed = GsonTools.getInstance().fromJson(converted, JsonObject.class);
        JsonArray images = parsed.getAsJsonArray("images");

        JsonObject sb1 = images.get(0).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals(BIO, sb1.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(sb1.getAsJsonArray("args")));

        JsonObject sb2 = images.get(1).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals(BIO, sb2.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "2"), jsonStringList(sb2.getAsJsonArray("args")));

        JsonObject sb3 = images.get(2).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals(RUST, sb3.get("providerClassName").getAsString());

        JsonObject sb4 = images.get(3).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals("rotated", sb4.get("builderType").getAsString());
        assertEquals(RUST, sb4.getAsJsonObject("builder").get("providerClassName").getAsString());
    }

    @Test
    void migrateRefusesStaleProjectConflictingBackupSymlinkReadOnlyAndRespectsPrivatePerms(@TempDir Path root) throws IOException {
        Path projectPath = root.resolve("Tumor.qpproj");
        Path backupPath = RustTiffPortability.preBioFormatsBackupPath(projectPath);
        String src = "{\"images\":[{\"serverBuilder\":{\"providerClassName\":\"" + RUST
                + "\",\"uri\":\"a.tif\",\"builderType\":\"uri\",\"metadata\":{\"isRGB\":false},\"args\":[]}}]}";
        String expectedHash = RustTiffPortability.sha256Hex(src.getBytes(StandardCharsets.UTF_8));

        // 1. Stale project changed on disk must be refused without creating backup
        Files.writeString(projectPath, "newer");
        assertThrows(IOException.class, () -> RustTiffPortability.migrateProjectFile(projectPath, expectedHash));
        assertEquals("newer", Files.readString(projectPath));
        assertFalse(Files.exists(backupPath));

        // 2. Existing backup with different contents must never be overwritten
        Files.writeString(projectPath, src);
        Files.writeString(backupPath, "older-different-backup");
        assertThrows(IOException.class, () -> RustTiffPortability.migrateProjectFile(projectPath, expectedHash));
        assertEquals(src, Files.readString(projectPath));
        assertEquals("older-different-backup", Files.readString(backupPath));

        // 3. Identical existing backup is accepted
        Files.writeString(backupPath, src);
        assertTrue(RustTiffPortability.migrateProjectFile(projectPath, expectedHash));
        assertTrue(Files.readString(projectPath).contains(BIO));
        assertEquals(src, Files.readString(backupPath));

        // 4. Symlink project path must be refused
        Path realTarget = root.resolve("real.qpproj");
        Files.writeString(realTarget, src);
        Path linkPath = root.resolve("link.qpproj");
        try {
            Files.createSymbolicLink(linkPath, realTarget);
            assertThrows(IOException.class, () -> RustTiffPortability.migrateProjectFile(linkPath, expectedHash));
            assertEquals(src, Files.readString(realTarget));
        } catch (UnsupportedOperationException | IOException ignored) {
            // Symlinks may be unavailable on some platforms
        }

        // 5. Private POSIX permissions respected on new file creation & read-only project refused
        try {
            Set<PosixFilePermission> mode0600 = PosixFilePermissions.fromString("rw-------");
            Path privFile = root.resolve("private.tmp");
            RustTiffPortability.writeNewFile(privFile, "project".getBytes(StandardCharsets.UTF_8), mode0600);
            assertEquals(mode0600, Files.getPosixFilePermissions(privFile));
            assertEquals("project", Files.readString(privFile));

            Path roPath = root.resolve("readonly.qpproj");
            Files.writeString(roPath, src);
            Files.setPosixFilePermissions(roPath, PosixFilePermissions.fromString("r--r--r--"));
            try {
                assertThrows(IOException.class, () -> RustTiffPortability.migrateProjectFile(roPath, expectedHash));
                assertEquals(src, Files.readString(roPath));
            } finally {
                Files.setPosixFilePermissions(roPath, PosixFilePermissions.fromString("rw-r--r--"));
            }
        } catch (UnsupportedOperationException ignored) {
            // Non-POSIX filesystem
        }
    }

    @Test
    void verifyWritableFallsBackToWriteOpenProbeWhenIsWritableFalseNegatives(@TempDir Path root) throws IOException {
        Path projectPath = root.resolve("smb-project.qpproj");
        String content = "{\"version\":\"0.6.0\",\"images\":[]}";
        Files.writeString(projectPath, content, StandardCharsets.UTF_8);
        var originalMtime = Files.getLastModifiedTime(projectPath);

        // Simulate Windows SMB/UNC cross-domain -DL ACL where Files.isWritable() falsely returns false
        // even though the file server grants write access.
        RustTiffPortability.verifyWritableRegularFileAndReadPerms(projectPath, p -> false);
        assertNull(RustTiffPortability.probeOpenForWrite(projectPath, false));
        assertEquals(content, Files.readString(projectPath, StandardCharsets.UTF_8));
        assertEquals(originalMtime, Files.getLastModifiedTime(projectPath));

        // DOS read-only files must be rejected even when Files.isWritable() returns true.
        IOException dosRoEx = assertThrows(IOException.class,
                () -> RustTiffPortability.verifyWritableRegularFileAndReadPerms(projectPath, p -> true, p -> true));
        assertEquals("Expected a writable regular project file", dosRoEx.getMessage());

        try {
            var dosView = Files.getFileAttributeView(projectPath, java.nio.file.attribute.DosFileAttributeView.class,
                    java.nio.file.LinkOption.NOFOLLOW_LINKS);
            if (dosView != null) {
                dosView.setReadOnly(true);
                try {
                    IOException realDosEx = assertThrows(IOException.class,
                            () -> RustTiffPortability.verifyWritableRegularFileAndReadPerms(projectPath, p -> true));
                    assertEquals("Expected a writable regular project file", realDosEx.getMessage());
                } finally {
                    dosView.setReadOnly(false);
                }
            }
        } catch (UnsupportedOperationException | IOException ignored) {
            // DosFileAttributeView unavailable on this filesystem (e.g. macOS APFS)
        }

        // Directory and symlink must still be rejected even with the fallback check.
        Path dirPath = root.resolve("subdir");
        Files.createDirectory(dirPath);
        assertThrows(IOException.class,
                () -> RustTiffPortability.verifyWritableRegularFileAndReadPerms(dirPath, p -> false));
        assertNotNull(RustTiffPortability.probeOpenForWrite(dirPath, false));

        Path linkPath = root.resolve("link.qpproj");
        try {
            Files.createSymbolicLink(linkPath, projectPath);
            assertThrows(IOException.class,
                    () -> RustTiffPortability.verifyWritableRegularFileAndReadPerms(linkPath, p -> false));
            assertNotNull(RustTiffPortability.probeOpenForWrite(linkPath, false));
        } catch (UnsupportedOperationException | IOException ignored) {
            // Symlinks may be unavailable on some platforms
        }

        // Genuinely unwritable file where write bits exist (e.g. group-writable 0464 owned by current user
        // without owner-write) must fail the write-open probe with a preserved IOException cause.
        try {
            Path deniedPath = root.resolve("owner-denied.qpproj");
            Files.writeString(deniedPath, content, StandardCharsets.UTF_8);
            Files.setPosixFilePermissions(deniedPath, PosixFilePermissions.fromString("r--rw-r--"));
            try {
                if (!Files.isWritable(deniedPath)) {
                    IOException ex = assertThrows(IOException.class,
                            () -> RustTiffPortability.verifyWritableRegularFileAndReadPerms(deniedPath, p -> false));
                    assertEquals("Expected a writable regular project file", ex.getMessage());
                    assertNotNull(ex.getCause(), "Underlying write-probe IOException should be preserved as cause");
                    assertNotNull(RustTiffPortability.probeOpenForWrite(deniedPath, false));
                    assertEquals(content, Files.readString(deniedPath, StandardCharsets.UTF_8));
                }
            } finally {
                Files.setPosixFilePermissions(deniedPath, PosixFilePermissions.fromString("rw-r--r--"));
            }
        } catch (UnsupportedOperationException ignored) {
            // Non-POSIX filesystem
        }
    }

    @Test
    void projectOpenMakesNoChangesAndSaveMigratesQpprojAndQpdataPortably(@TempDir Path root) throws Exception {
        Path projectPath = root.resolve("Tumor.qpproj");
        Path slide1UriPath = root.resolve("slide1.ome.tif");
        Path slide2UriPath = root.resolve("slide2.ome.tif");
        Path rgbUriPath = root.resolve("rgb.tif");
        Path rotUriPath = root.resolve("rot.ome.tif");
        Path noRgbFlagPath = root.resolve("unknown_rgb.ome.tif");

        JsonObject meta1 = GsonTools.getInstance().toJsonTree(nonRgbMeta("qupath.lib.rust.RustTiffServerBuilder", 0.5)).getAsJsonObject();
        JsonObject meta2 = GsonTools.getInstance().toJsonTree(nonRgbMeta("slide2", 0.5)).getAsJsonObject();
        JsonObject metaRgb = GsonTools.getInstance().toJsonTree(rgbMeta("rgb", 0.5)).getAsJsonObject();

        JsonObject sb1 = rawUriBuilder(RUST, slide1UriPath.toUri().toString(), List.of(), meta1);
        JsonObject sb2 = rawUriBuilder(RUST, slide2UriPath.toUri().toString(), List.of("--series", "2"), meta2);
        JsonObject sb3 = rawUriBuilder(RUST, rgbUriPath.toUri().toString(), List.of(), metaRgb);
        JsonObject sb4Inner = rawUriBuilder(RUST, rotUriPath.toUri().toString(), List.of(), meta2.deepCopy());
        JsonObject sb4 = new JsonObject();
        sb4.addProperty("builderType", "rotated");
        sb4.addProperty("rotation", "ROTATE_90");
        sb4.add("builder", sb4Inner);
        JsonObject sb5 = rawUriBuilder(RUST, noRgbFlagPath.toUri().toString(), List.of(), new JsonObject());

        JsonArray images = new JsonArray();
        images.add(projectEntryJson(1, RUST, sb1));
        images.add(projectEntryJson(2, "slide2", sb2));
        images.add(projectEntryJson(3, "rgb", sb3));
        images.add(projectEntryJson(4, "rot", sb4));
        images.add(projectEntryJson(5, "unknown_rgb", sb5));

        JsonObject proj = new JsonObject();
        proj.addProperty("version", "0.7.0");
        proj.addProperty("createTimestamp", 1700000000000L);
        proj.addProperty("modifyTimestamp", 1700000000001L);
        proj.addProperty("uri", projectPath.toUri().toString());
        proj.addProperty("lastID", 5L);
        proj.add("images", images);

        String originalProjectText = GsonTools.getInstance(true).toJson(proj);
        Files.writeString(projectPath, originalProjectText, StandardCharsets.UTF_8);

        // Pre-populate untouched slide 2 qpdata to verify saving slide 1 never modifies other slides
        Path data2 = root.resolve("data").resolve("2").resolve("data.qpdata");
        Files.createDirectories(data2.getParent());
        byte[] untouchedSlide2Bytes = "untouched-other-slide-bytes".getBytes(StandardCharsets.UTF_8);
        Files.write(data2, untouchedSlide2Bytes);

        // 1. Open project: NO automatic writes to .qpproj, no backup, no data changes
        Project<BufferedImage> loaded = ProjectIO.loadProject(projectPath.toFile(), BufferedImage.class);
        assertEquals(originalProjectText, Files.readString(projectPath, StandardCharsets.UTF_8));
        Path preBackup = RustTiffPortability.preBioFormatsBackupPath(projectPath);
        assertFalse(Files.exists(preBackup));

        ProjectImageEntry<BufferedImage> entry1 = loaded.getImageList().get(0);
        ImageData<BufferedImage> imageData1 = entry1.readImageData();
        // Reading ImageData must still make zero changes to .qpproj
        assertEquals(originalProjectText, Files.readString(projectPath, StandardCharsets.UTF_8));
        assertFalse(Files.exists(preBackup));

        // 2. Explicit slide save (File -> Save) migrates .qpproj + writes portable data.qpdata + server.json
        entry1.saveImageData(imageData1);

        assertTrue(Files.exists(preBackup), "One-time .pre-bioformats.bak must be written");
        assertEquals(originalProjectText, Files.readString(preBackup, StandardCharsets.UTF_8));

        JsonObject migratedProj = GsonTools.getInstance().fromJson(Files.readString(projectPath), JsonObject.class);
        JsonArray migratedImages = migratedProj.getAsJsonArray("images");

        // Entry 1: eligible empty-args -> BioFormats with explicit --series 0, imageName preserved
        assertEquals(RUST, migratedImages.get(0).getAsJsonObject().get("imageName").getAsString());
        JsonObject mSb1 = migratedImages.get(0).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals(BIO, mSb1.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(mSb1.getAsJsonArray("args")));

        // Entry 2: eligible --series 2 -> BioFormats preserving --series 2
        JsonObject mSb2 = migratedImages.get(1).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals(BIO, mSb2.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "2"), jsonStringList(mSb2.getAsJsonArray("args")));

        // Entry 3 (RGB), Entry 4 (wrapped rotated), Entry 5 (missing isRGB): all preserved unchanged
        assertEquals(RUST, migratedImages.get(2).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("providerClassName").getAsString());
        assertEquals("rotated", migratedImages.get(3).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("builderType").getAsString());
        assertEquals(RUST, migratedImages.get(4).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("providerClassName").getAsString());

        // Saved slide 1 data.qpdata and server.json are portable
        Path data1 = root.resolve("data").resolve("1").resolve("data.qpdata");
        ServerBuilder<BufferedImage> extracted1 = PathIO.extractServerBuilder(data1);
        JsonObject extractedJson = serverBuilderToJson(extracted1);
        assertEquals(BIO, extractedJson.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(extractedJson.getAsJsonArray("args")));

        Path serverJson1 = root.resolve("data").resolve("1").resolve("server.json");
        assertTrue(Files.exists(serverJson1));
        JsonObject savedServerJson1 = GsonTools.getInstance().fromJson(Files.readString(serverJson1), JsonObject.class);
        assertEquals(BIO, savedServerJson1.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(savedServerJson1.getAsJsonArray("args")));

        // Other slide's data.qpdata remains completely untouched
        assertArrayEquals(untouchedSlide2Bytes, Files.readAllBytes(data2));

        // 3. Subsequent project.syncChanges() preserves portable entries AND keeps Entry 5 (missing isRGB) untouched
        loaded.syncChanges();
        assertEquals(originalProjectText, Files.readString(preBackup, StandardCharsets.UTF_8));
        JsonObject syncedProj = GsonTools.getInstance().fromJson(Files.readString(projectPath), JsonObject.class);
        JsonArray syncedImages = syncedProj.getAsJsonArray("images");
        assertEquals(BIO, syncedImages.get(0).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("providerClassName").getAsString());
        assertEquals(BIO, syncedImages.get(1).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("providerClassName").getAsString());
        assertEquals(List.of("--series", "2"), jsonStringList(
                syncedImages.get(1).getAsJsonObject().getAsJsonObject("serverBuilder").getAsJsonArray("args")));
        assertEquals(RUST, syncedImages.get(2).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("providerClassName").getAsString());
        assertEquals("rotated", syncedImages.get(3).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("builderType").getAsString());
        assertEquals(RUST, syncedImages.get(4).getAsJsonObject().getAsJsonObject("serverBuilder")
                .get("providerClassName").getAsString());
    }

    @Test
    void staleProjectRefusesSaveAndSyncChangesMigratesCleanly(@TempDir Path root) throws Exception {
        Path projectPath = root.resolve("Stale.qpproj");
        JsonObject meta = GsonTools.getInstance().toJsonTree(nonRgbMeta("slide1", 0.5)).getAsJsonObject();
        JsonObject sb = rawUriBuilder(RUST, root.resolve("slide1.ome.tif").toUri().toString(), List.of(), meta);

        JsonArray images = new JsonArray();
        images.add(projectEntryJson(1, "slide1", sb));

        JsonObject proj = new JsonObject();
        proj.addProperty("version", "0.7.0");
        proj.addProperty("createTimestamp", 1700000000000L);
        proj.addProperty("modifyTimestamp", 1700000000001L);
        proj.addProperty("uri", projectPath.toUri().toString());
        proj.addProperty("lastID", 1L);
        proj.add("images", images);

        String originalText = GsonTools.getInstance(true).toJson(proj);
        Files.writeString(projectPath, originalText, StandardCharsets.UTF_8);

        Project<BufferedImage> loaded = ProjectIO.loadProject(projectPath.toFile(), BufferedImage.class);
        ProjectImageEntry<BufferedImage> entry = loaded.getImageList().get(0);
        ImageData<BufferedImage> imageData = entry.readImageData();

        // Externally modify project file on disk after open
        String externalEdit = originalText + "\n";
        Files.writeString(projectPath, externalEdit, StandardCharsets.UTF_8);

        Path preBackup = RustTiffPortability.preBioFormatsBackupPath(projectPath);
        assertThrows(IOException.class, () -> entry.saveImageData(imageData));
        assertThrows(IOException.class, loaded::syncChanges);
        assertEquals(externalEdit, Files.readString(projectPath, StandardCharsets.UTF_8));
        assertFalse(Files.exists(preBackup));
        assertFalse(Files.exists(root.resolve("data").resolve("1").resolve("data.qpdata")));

        // Reopen and syncChanges directly (without saveImageData)
        Project<BufferedImage> reloaded = ProjectIO.loadProject(projectPath.toFile(), BufferedImage.class);
        reloaded.syncChanges();
        assertTrue(Files.exists(preBackup));
        assertEquals(externalEdit, Files.readString(preBackup, StandardCharsets.UTF_8));
        JsonObject updated = GsonTools.getInstance().fromJson(Files.readString(projectPath), JsonObject.class);
        JsonObject updatedSb = updated.getAsJsonArray("images").get(0).getAsJsonObject().getAsJsonObject("serverBuilder");
        assertEquals(BIO, updatedSb.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(updatedSb.getAsJsonArray("args")));
    }

    @Test
    void pathIOWriteImageDataWritesPortableBuilderForEligibleNonRgbTiffs(@TempDir Path root) throws Exception {
        URI tiffUri = root.resolve("sample.ome.tif").toUri();

        // 1. Eligible non-RGB empty args -> BioFormats with --series 0 (both Path and OutputStream overloads)
        ServerBuilder<BufferedImage> rustEmpty = DefaultImageServerBuilder.createInstance(
                RustTiffServerBuilder.class, nonRgbMeta("sample", 0.5), tiffUri);
        ImageData<BufferedImage> dataEmpty = new ImageData<>(rustEmpty, new PathObjectHierarchy(), ImageData.ImageType.FLUORESCENCE);

        Path outFile = root.resolve("empty_args.qpdata");
        PathIO.writeImageData(outFile, dataEmpty);
        JsonObject extractedFile = serverBuilderToJson(PathIO.extractServerBuilder(outFile));
        assertEquals(BIO, extractedFile.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(extractedFile.getAsJsonArray("args")));

        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        PathIO.writeImageData(baos, dataEmpty);
        Path outStreamFile = root.resolve("stream_args.qpdata");
        Files.write(outStreamFile, baos.toByteArray());
        JsonObject extractedStream = serverBuilderToJson(PathIO.extractServerBuilder(outStreamFile));
        assertEquals(BIO, extractedStream.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(extractedStream.getAsJsonArray("args")));

        // 2. Eligible non-RGB explicit --series 3 -> preserves --series 3
        ServerBuilder<BufferedImage> rustSeries3 = DefaultImageServerBuilder.createInstance(
                RustTiffServerBuilder.class, nonRgbMeta("sample", 0.5), tiffUri, "--series", "3");
        Path outSeries3 = root.resolve("series3.qpdata");
        PathIO.writeImageData(outSeries3, new ImageData<>(rustSeries3, new PathObjectHierarchy(), ImageData.ImageType.FLUORESCENCE));
        JsonObject extractedSeries3 = serverBuilderToJson(PathIO.extractServerBuilder(outSeries3));
        assertEquals(BIO, extractedSeries3.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "3"), jsonStringList(extractedSeries3.getAsJsonArray("args")));

        // 3. Ineligible RGB -> retains RustTiffServerBuilder
        ServerBuilder<BufferedImage> rustRgb = DefaultImageServerBuilder.createInstance(
                RustTiffServerBuilder.class, rgbMeta("rgb", 0.5), tiffUri);
        Path outRgb = root.resolve("rgb.qpdata");
        PathIO.writeImageData(outRgb, new ImageData<>(rustRgb, new PathObjectHierarchy(), ImageData.ImageType.BRIGHTFIELD_H_E));
        JsonObject extractedRgb = serverBuilderToJson(PathIO.extractServerBuilder(outRgb));
        assertEquals(RUST, extractedRgb.get("providerClassName").getAsString());

        // 4. Ineligible wrapped rotated builder -> retains rotated wrapper
        ServerBuilder<BufferedImage> rotated = RotatedImageServer.getRotatedBuilder(rustEmpty, RotatedImageServer.Rotation.ROTATE_90);
        Path outRot = root.resolve("rotated.qpdata");
        PathIO.writeImageData(outRot, new ImageData<>(rotated, new PathObjectHierarchy(), ImageData.ImageType.FLUORESCENCE));
        JsonObject extractedRot = serverBuilderToJson(PathIO.extractServerBuilder(outRot));
        assertEquals("rotated", extractedRot.get("builderType").getAsString());
        assertEquals(RUST, extractedRot.getAsJsonObject("builder").get("providerClassName").getAsString());

        // 5. Reading via ByteArrayInputStream also round-trips cleanly
        ImageData<BufferedImage> readBack = PathIO.readImageData(
                new ByteArrayInputStream(Files.readAllBytes(outSeries3)),
                (ServerBuilder<BufferedImage>) null);
        JsonObject readBackSb = serverBuilderToJson(readBack.getServerBuilder());
        assertEquals(BIO, readBackSb.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "3"), jsonStringList(readBackSb.getAsJsonArray("args")));
    }

    @Test
    void preserveOriginalProviderPreventsRegressingBioFormatsRgbToRust(@TempDir Path root) {
        URI uri = root.resolve("brightfield.tif").toUri();
        JsonObject origMeta = GsonTools.getInstance().toJsonTree(rgbMeta("bf", 1.0)).getAsJsonObject();
        ServerBuilder<BufferedImage> origBioFormats = serverBuilderFromJson(
                rawUriBuilder(BIO, uri.toString(), List.of("--series", "0"), origMeta));

        ServerBuilder<BufferedImage> rustCandidate = DefaultImageServerBuilder.createInstance(
                RustTiffServerBuilder.class, rgbMeta("bf", 0.25), uri);

        ServerBuilder<BufferedImage> merged = RustTiffPortability.preserveOriginalProviderIfRustReplaced(
                origBioFormats, rustCandidate);
        JsonObject mergedJson = serverBuilderToJson(merged);
        assertEquals(BIO, mergedJson.get("providerClassName").getAsString());
        assertEquals(List.of("--series", "0"), jsonStringList(mergedJson.getAsJsonArray("args")));
        assertEquals(0.25, merged.getMetadata().orElseThrow().getPixelWidthMicrons(), 1e-9);
    }

    @Test
    void rustTiffTryOpenDeclinesUnsupportedArgsAndUriSelectors(@TempDir Path root) throws IOException {
        Path dummyTiff = root.resolve("dummy.ome.tif");
        Files.write(dummyTiff, new byte[16]);
        URI uri = dummyTiff.toUri();

        assertNull(RustTiffImageServer.tryOpen(uri, "--dims", "XYTCZ"));
        assertNull(RustTiffImageServer.tryOpen(uri, "--bfOptions", "zeissczi.autostitch=false"));
        assertNull(RustTiffImageServer.tryOpen(uri, "--name", "macro"));
        assertNull(RustTiffImageServer.tryOpen(uri, "-n", "macro"));
        assertNull(RustTiffImageServer.tryOpen(uri, "-s", "0"));
        assertNull(RustTiffImageServer.tryOpen(uri, "--series", "-1"));
        assertNull(RustTiffImageServer.tryOpen(uri, "--series"));
        assertNull(RustTiffImageServer.tryOpen(uri, "--series", "0", "--dims", "XYTCZ"));
        assertNull(RustTiffImageServer.tryOpen(URI.create(uri + "?series=0")));
        assertNull(RustTiffImageServer.tryOpen(URI.create(uri + "#0")));

        assertNull(RustTiffImageServer.tryOpenForBioFormats(uri, "--dims", "XYTCZ"));
        assertNull(RustTiffImageServer.tryOpenForBioFormats(uri, "--bfOptions", "zeissczi.autostitch=false"));
        assertNull(RustTiffImageServer.tryOpenForBioFormats(uri, "--name", "macro"));
        assertNull(RustTiffImageServer.tryOpenForBioFormats(uri, "--series", "-1"));
        assertNull(RustTiffImageServer.tryOpenForBioFormats(URI.create(uri + "?series=0")));
        assertNull(RustTiffImageServer.tryOpenForBioFormats(URI.create(uri + "#0")));
    }

    @Test
    void packedRgbUsesQuPathChannelNamesAndColors(@TempDir Path root) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");
        Path tiff = root.resolve("rgb.tif");
        var image = new BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB);
        assertTrue(javax.imageio.ImageIO.write(image, "TIFF", tiff.toFile()));
        try (var server = RustTiffImageServer.tryOpenForBioFormats(tiff.toUri())) {
            assertNotNull(server);
            assertTrue(server.isRGB());
            assertEquals(ImageChannel.getDefaultRGBChannels(), server.getMetadata().getChannels());
            assertFalse(server.getPixelCalibration().hasPixelSizeMicrons());
        }
    }

    @Test
    void syntheticNonRgbTiffOpensInRustAndSavesPortablyToProjectAndQpData(@TempDir Path root) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");

        Path tiffPath = root.resolve("synthetic_2ch.ome.tif");
        writeSynthetic2ChUint16Tiff(tiffPath);
        URI tiffUri = tiffPath.toUri();

        try (RustTiffImageServer server = RustTiffImageServer.tryOpenForBioFormats(tiffUri, "--series", "0")) {
            assertNotNull(server, "Synthetic 2-channel non-RGB TIFF should open via Rust fast path");
            assertFalse(server.isRGB());
            assertEquals(32, server.getWidth());
            assertEquals(32, server.getHeight());
            assertEquals(2, server.nChannels());

            // Unsupported flags and URI selectors still decline even on a valid TIFF
            assertNull(RustTiffImageServer.tryOpen(tiffUri, "--dims", "XYTCZ"));
            assertNull(RustTiffImageServer.tryOpen(URI.create(tiffUri + "#0")));
            assertNull(RustTiffImageServer.tryOpenForBioFormats(tiffUri, "--dims", "XYTCZ"));
            assertNull(RustTiffImageServer.tryOpenForBioFormats(URI.create(tiffUri + "#0")));

            Path projectDir = root.resolve("proj");
            Files.createDirectories(projectDir);
            Project<BufferedImage> project = Projects.createProject(projectDir.toFile(), BufferedImage.class);
            ProjectImageEntry<BufferedImage> entry = project.addImage(server.getBuilder());
            ImageData<BufferedImage> imageData = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
            entry.saveImageData(imageData);
            project.syncChanges();

            // Verify .qpproj, server.json, and data.qpdata all store portable BioFormatsServerBuilder
            JsonObject savedProj = GsonTools.getInstance().fromJson(Files.readString(project.getPath()), JsonObject.class);
            JsonObject projSb = savedProj.getAsJsonArray("images").get(0).getAsJsonObject().getAsJsonObject("serverBuilder");
            assertEquals(BIO, projSb.get("providerClassName").getAsString());
            assertEquals(List.of("--series", "0"), jsonStringList(projSb.getAsJsonArray("args")));

            Path qpdata = entry.getEntryPath().resolve("data.qpdata");
            JsonObject qpdataSb = serverBuilderToJson(PathIO.extractServerBuilder(qpdata));
            assertEquals(BIO, qpdataSb.get("providerClassName").getAsString());
            assertEquals(List.of("--series", "0"), jsonStringList(qpdataSb.getAsJsonArray("args")));

            Path serverJson = entry.getEntryPath().resolve("server.json");
            JsonObject savedServerSb = GsonTools.getInstance().fromJson(Files.readString(serverJson), JsonObject.class);
            assertEquals(BIO, savedServerSb.get("providerClassName").getAsString());
            assertEquals(List.of("--series", "0"), jsonStringList(savedServerSb.getAsJsonArray("args")));
        }
    }

    /**
     * Write a minimal valid 2-channel 32x32 16-bit uncompressed tiled classic Little-Endian TIFF.
     */
    private static void writeSynthetic2ChUint16Tiff(Path path) throws IOException {
        int tileBytes = 32 * 32 * 2; // 2048 bytes per channel
        ByteArrayOutputStream baos = new ByteArrayOutputStream();
        // Header: II (LE), magic 42, first IFD offset (patched after writing tiles)
        baos.write(new byte[] { 'I', 'I', 42, 0, 0, 0, 0, 0 });

        int[] ifdOffsets = new int[2];
        int[] nextIfdPtrLocs = new int[2];
        for (int ch = 0; ch < 2; ch++) {
            int tileOffset = baos.size();
            byte[] pixels = new byte[tileBytes];
            for (int i = 0; i < 32 * 32; i++) {
                int v = (ch + 1) * 100 + (i & 31);
                pixels[i * 2] = (byte) (v & 0xFF);
                pixels[i * 2 + 1] = (byte) ((v >>> 8) & 0xFF);
            }
            baos.write(pixels);
            while (baos.size() % 4 != 0) {
                baos.write(0);
            }
            ifdOffsets[ch] = baos.size();
            writeLe16(baos, 11);
            writeIfdEntry(baos, 256, 4, 1, 32);         // ImageWidth
            writeIfdEntry(baos, 257, 4, 1, 32);         // ImageLength
            writeIfdEntry(baos, 258, 3, 1, 16);         // BitsPerSample
            writeIfdEntry(baos, 259, 3, 1, 1);          // Compression = None
            writeIfdEntry(baos, 277, 3, 1, 1);          // SamplesPerPixel = 1
            writeIfdEntry(baos, 317, 3, 1, 1);          // Predictor = None
            writeIfdEntry(baos, 322, 4, 1, 32);         // TileWidth
            writeIfdEntry(baos, 323, 4, 1, 32);         // TileLength
            writeIfdEntry(baos, 324, 4, 1, tileOffset); // TileOffsets (inline, count=1)
            writeIfdEntry(baos, 325, 4, 1, tileBytes);  // TileByteCounts (inline, count=1)
            writeIfdEntry(baos, 339, 3, 1, 1);          // SampleFormat = UnsignedInt
            nextIfdPtrLocs[ch] = baos.size();
            writeLe32(baos, 0);
        }

        byte[] bytes = baos.toByteArray();
        ByteBuffer bb = ByteBuffer.wrap(bytes).order(ByteOrder.LITTLE_ENDIAN);
        bb.putInt(4, ifdOffsets[0]);
        bb.putInt(nextIfdPtrLocs[0], ifdOffsets[1]);
        Files.write(path, bytes);
    }

    private static void writeLe16(ByteArrayOutputStream out, int v) {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
    }

    private static void writeLe32(ByteArrayOutputStream out, int v) {
        out.write(v & 0xFF);
        out.write((v >>> 8) & 0xFF);
        out.write((v >>> 16) & 0xFF);
        out.write((v >>> 24) & 0xFF);
    }

    private static void writeIfdEntry(ByteArrayOutputStream out, int tag, int type, int count, int value) {
        writeLe16(out, tag);
        writeLe16(out, type);
        writeLe32(out, count);
        writeLe32(out, value);
    }

    private static JsonObject projectEntryJson(long entryID, String imageName, JsonObject serverBuilder) {
        JsonObject entry = new JsonObject();
        entry.addProperty("entryID", entryID);
        entry.addProperty("imageName", imageName);
        entry.add("serverBuilder", serverBuilder);
        return entry;
    }

    private static JsonObject withField(JsonObject base, String key, JsonElement value) {
        JsonObject copy = base.deepCopy();
        copy.add(key, value);
        return copy;
    }

    private static JsonObject withoutField(JsonObject base, String key) {
        JsonObject copy = base.deepCopy();
        copy.remove(key);
        return copy;
    }

    private static List<String> jsonStringList(JsonArray array) {
        return array.asList().stream().map(JsonElement::getAsString).toList();
    }
}
