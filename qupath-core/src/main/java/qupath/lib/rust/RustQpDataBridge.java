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

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Path;

/**
 * Optional Java 25 FFM (Panama) bridge for direct Rust {@code .qpdata} transcoding and parallel
 * {@code .qpdata} saving exported by {@code qupath-rust-core}.
 */
public final class RustQpDataBridge {

    private static final Logger logger = LoggerFactory.getLogger(RustQpDataBridge.class);

    private static final MethodHandle MH_TRANSCODE_QPDATA = RustCore.bindOptionalSymbol(
            "qupath_transcode_qpdata_to_qprust",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.JAVA_LONG
            )
    );

    private static final MethodHandle MH_STORE_WRITE_QPDATA = RustCore.bindOptionalSymbol(
            "qupath_store_write_qpdata",
            FunctionDescriptor.of(
                    ValueLayout.JAVA_INT,
                    ValueLayout.JAVA_LONG,
                    ValueLayout.ADDRESS,
                    ValueLayout.ADDRESS,
                    ValueLayout.JAVA_INT
            )
    );

    private RustQpDataBridge() {}

    /**
     * Returns {@code true} if the native Rust {@code .qpdata -> .qprust} transcoder symbol is loaded.
     */
    public static boolean isTranscodeAvailable() {
        return RustCore.isAvailable() && MH_TRANSCODE_QPDATA != null;
    }

    /**
     * Returns {@code true} if the native Rust parallel {@code .qprust -> .qpdata} saver symbol is loaded.
     */
    public static boolean isStoreWriteQpDataAvailable() {
        return RustCore.isAvailable() && MH_STORE_WRITE_QPDATA != null;
    }

    /**
     * Directly transcode a {@code .qpdata} file into a {@code .qprust} sidecar in Rust.
     *
     * @return {@code 0} on success, non-zero if unavailable, unsupported, or failed (clean Java fallback).
     */
    public static int transcodeQpDataToQpRust(Path srcQpData, Path dstQpRust, long srcSize, long srcMtimeMs) {
        if (!isTranscodeAvailable() || srcQpData == null || dstQpRust == null) {
            return -1;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment srcSeg = arena.allocateFrom(srcQpData.toAbsolutePath().normalize().toString());
            MemorySegment dstSeg = arena.allocateFrom(dstQpRust.toAbsolutePath().normalize().toString());
            return (int) MH_TRANSCODE_QPDATA.invokeExact(srcSeg, dstSeg, srcSize, srcMtimeMs);
        } catch (Throwable t) {
            logger.debug("Rust qupath_transcode_qpdata_to_qprust failed for {}: {}", srcQpData, t.toString());
            return -99;
        }
    }

    /**
     * Write a stock-compatible {@code .qpdata} file in parallel from a live {@code .qprust} store handle.
     *
     * @param storeHandle    active native store handle from {@link RustCore#storeOpen}
     * @param dstQpData      target {@code .qpdata} file path (written atomically via temp file + rename)
     * @param headerMetaJson optional JSON header overrides (server wrapper, locale, imageType, stains, workflow, properties)
     * @param useV4Uuid      {@code true} to write v4 UUID format, {@code false} for stock v3 format
     * @return {@code 0} on success, non-zero on error/unsupported.
     */
    public static int storeWriteQpData(long storeHandle, Path dstQpData, String headerMetaJson, boolean useV4Uuid) {
        if (!isStoreWriteQpDataAvailable() || storeHandle <= 0L || dstQpData == null) {
            return -1;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment dstSeg = arena.allocateFrom(dstQpData.toAbsolutePath().normalize().toString());
            MemorySegment hdrSeg = (headerMetaJson != null && !headerMetaJson.isEmpty())
                    ? arena.allocateFrom(headerMetaJson)
                    : MemorySegment.NULL;
            return (int) MH_STORE_WRITE_QPDATA.invokeExact(storeHandle, dstSeg, hdrSeg, useV4Uuid ? 1 : 0);
        } catch (Throwable t) {
            logger.debug("Rust qupath_store_write_qpdata failed for {}: {}", dstQpData, t.toString());
            return -99;
        }
    }
}
