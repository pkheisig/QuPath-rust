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
import java.lang.foreign.Linker;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.SymbolLookup;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

/**
 * Java 25 Foreign Function & Memory (Panama) bridge to {@code qupath-rust-core}.
 * <p>
 * Enabled by default whenever the native library is present; disable with {@code -Dqupath.rust=false}
 * for A/B head-to-head benchmarking against pure-Java QuPath.
 */
public final class RustCore {

    private static final Logger logger = LoggerFactory.getLogger(RustCore.class);

    public static final int PIXEL_UINT8 = 0;
    public static final int PIXEL_INT8 = 1;
    public static final int PIXEL_UINT16 = 2;
    public static final int PIXEL_INT16 = 3;
    public static final int PIXEL_UINT32 = 4;
    public static final int PIXEL_INT32 = 5;
    public static final int PIXEL_FLOAT32 = 6;
    public static final int PIXEL_FLOAT64 = 7;

    // CompactObject byte size & field offsets (must match src/qpdata.rs #[repr(C)] CompactObject)
    public static final int COMPACT_OBJECT_SIZE = 112;

    private static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("qupath.rust", "true"));
    private static final boolean AVAILABLE;
    private static final String VERSION;
    private static final SymbolLookup SYMBOL_LOOKUP;

    private static final MethodHandle MH_VERSION;
    private static final MethodHandle MH_FREE_STRING;

    // TIFF
    private static final MethodHandle MH_TIFF_OPEN;
    private static final MethodHandle MH_TIFF_META_JSON;
    private static final MethodHandle MH_TIFF_READ_REGION;
    private static final MethodHandle MH_TIFF_CHANNEL_STATS;
    private static final MethodHandle MH_TIFF_PRELOAD_OVERVIEW;
    private static final MethodHandle MH_TIFF_OVERVIEW_DIMS;
    private static final MethodHandle MH_TIFF_COMPOSITE_OVERVIEW;
    private static final MethodHandle MH_TIFF_COMPOSITE_TILE_CACHED;
    private static final MethodHandle MH_TIFF_IS_OVERVIEW_IN_RAM;
    private static final MethodHandle MH_SET_FOREGROUND_BUSY;
    private static final MethodHandle MH_TIFF_CLOSE;
    private static final MethodHandle MH_TIFF_LAST_ERROR;
    private static final MethodHandle MH_CACHE_QPRUST_PATH;

    // Compositor
    private static final MethodHandle MH_COMPOSITE_F32;
    private static final MethodHandle MH_COMPOSITE_U16;
    private static final MethodHandle MH_COMPOSITE_U8;

    // Spatial & Rasterizer
    private static final MethodHandle MH_SPATIAL_BUILD;
    private static final MethodHandle MH_SPATIAL_QUERY;
    private static final MethodHandle MH_SPATIAL_FREE;
    private static final MethodHandle MH_ASSIGN_PARENTS;
    private static final MethodHandle MH_RASTERIZE_POLYS;

    // Columnar Store (.qprust)
    private static final MethodHandle MH_STORE_WRITE;
    private static final MethodHandle MH_STORE_OPEN;
    private static final MethodHandle MH_STORE_VIEW;
    private static final MethodHandle MH_STORE_META_JSON;
    private static final MethodHandle MH_STORE_WARM_RTREE;
    private static final MethodHandle MH_STORE_IS_RTREE_READY;
    private static final MethodHandle MH_STORE_QUERY;
    private static final MethodHandle MH_STORE_QUERY_CAPPED;
    private static final MethodHandle MH_STORE_HAS_ANY;
    private static final MethodHandle MH_STORE_FILTER_POLYGON;
    private static final MethodHandle MH_STORE_LAZY_SUMMARY;
    private static final MethodHandle MH_STORE_RASTERIZE_TILE;
    private static final MethodHandle MH_STORE_CLOSE;

    // Reusable per-thread native scratch arena to avoid OS mmap/munmap page faults on hot paths.
    // Capped at 32 MB per thread; oversized one-shot requests use a confined Arena that frees immediately.
    private static final long MAX_RETAINED_SCRATCH_BYTES = 32L * 1024L * 1024L;
    private static final java.lang.ref.Cleaner SCRATCH_CLEANER = java.lang.ref.Cleaner.create();
    private static final ThreadLocal<NativeScratch> SCRATCH = ThreadLocal.withInitial(NativeScratch::new);

    private static final class ScratchLease implements AutoCloseable {
        final MemorySegment seg;
        private final Arena tempArena;

        ScratchLease(MemorySegment seg, Arena tempArena) {
            this.seg = seg;
            this.tempArena = tempArena;
        }

        @Override
        public void close() {
            if (tempArena != null) {
                tempArena.close();
            }
        }
    }

    private static final class NativeScratch {
        private final java.util.concurrent.atomic.AtomicReference<Arena> arenaRef =
                new java.util.concurrent.atomic.AtomicReference<>();
        private MemorySegment seg;
        private ScratchLease retainedLease;
        private long cap;

        NativeScratch() {
            var ref = this.arenaRef;
            SCRATCH_CLEANER.register(this, () -> {
                Arena a = ref.getAndSet(null);
                if (a != null) {
                    a.close();
                }
            });
        }

        ScratchLease acquire(long bytes) {
            long aligned = (bytes + 63L) & ~63L;
            if (aligned > MAX_RETAINED_SCRATCH_BYTES) {
                Arena temp = Arena.ofConfined();
                return new ScratchLease(temp.allocate(aligned, 64), temp);
            }
            if (aligned > cap || seg == null) {
                Arena prev = arenaRef.getAndSet(null);
                if (prev != null) {
                    prev.close();
                }
                long alloc = Math.min(MAX_RETAINED_SCRATCH_BYTES, Math.max(aligned, 4L * 1024L * 1024L));
                Arena next = Arena.ofShared();
                arenaRef.set(next);
                seg = next.allocate(alloc, 64);
                retainedLease = new ScratchLease(seg, null);
                cap = alloc;
            }
            return retainedLease;
        }
    }

    // Detect / OpenCV helpers
    private static final MethodHandle MH_PLANAR_TO_INTERLEAVED_F32;
    private static final MethodHandle MH_INTERLEAVED_TO_PLANAR_F32;
    private static final MethodHandle MH_GAUSSIAN_BLUR_F32;
    private static final MethodHandle MH_MORPH_RECONSTRUCT_F32;

    static {
        boolean ok = false;
        String ver = null;
        SymbolLookup resolvedLookup = null;
        MethodHandle mhVersion = null, mhFreeString = null;
        MethodHandle mhTiffOpen = null, mhTiffMeta = null, mhTiffRead = null, mhTiffStats = null, mhTiffPreload = null, mhTiffOvDims = null, mhTiffCompOv = null, mhTiffCompTileCached = null, mhTiffIsOvInRam = null, mhSetFgBusy = null, mhTiffClose = null, mhTiffLastErr = null, mhCacheQprust = null;
        MethodHandle mhCompF32 = null, mhCompU16 = null, mhCompU8 = null;
        MethodHandle mhSpBuild = null, mhSpQuery = null, mhSpFree = null, mhAssign = null, mhRast = null;
        MethodHandle mhStWrite = null, mhStOpen = null, mhStView = null, mhStMeta = null, mhStWarm = null, mhStIsRtreeReady = null, mhStQuery = null, mhStQueryCapped = null, mhStHasAny = null, mhStFilterPoly = null, mhStLazySum = null, mhStRastTile = null, mhStClose = null;
        MethodHandle mhP2I = null, mhI2P = null, mhGauss = null, mhMorph = null;

        if (ENABLED) {
            try {
                SymbolLookup lookup = loadNativeLibrary();
                if (lookup != null) {
                    resolvedLookup = lookup;
                    Linker linker = Linker.nativeLinker();
                    var ADDR = ValueLayout.ADDRESS;
                    var I32 = ValueLayout.JAVA_INT;
                    var I64 = ValueLayout.JAVA_LONG;
                    var F32 = ValueLayout.JAVA_FLOAT;
                    var F64 = ValueLayout.JAVA_DOUBLE;
                    var U8 = ValueLayout.JAVA_BYTE;

                    mhVersion = bind(linker, lookup, "qupath_rust_version", FunctionDescriptor.of(ADDR));
                    mhFreeString = bind(linker, lookup, "qupath_free_string", FunctionDescriptor.ofVoid(ADDR));

                    mhTiffOpen = bind(linker, lookup, "qupath_tiff_open", FunctionDescriptor.of(I64, ADDR, I32, ADDR));
                    mhTiffMeta = bind(linker, lookup, "qupath_tiff_metadata_json", FunctionDescriptor.of(ADDR, I64));
                    mhTiffRead = bind(linker, lookup, "qupath_tiff_read_region",
                            FunctionDescriptor.of(I32, I64, I32, I32, I32, I32, I32, I32, I32, ADDR, I32, ADDR, I64));
                    mhTiffStats = bind(linker, lookup, "qupath_tiff_channel_stats_json",
                            FunctionDescriptor.of(ADDR, I64, I32, I32, F64));
                    mhTiffPreload = bindOptional(linker, lookup, "qupath_tiff_preload_overview",
                            FunctionDescriptor.of(I32, I64, I32, I32));
                    mhTiffOvDims = bindOptional(linker, lookup, "qupath_tiff_overview_dims",
                            FunctionDescriptor.of(I32, I64, ADDR));
                    mhTiffCompOv = bindOptional(linker, lookup, "qupath_tiff_composite_overview",
                            FunctionDescriptor.of(I32, I64, I32, I32, ADDR, I32, ADDR, ADDR, ADDR, I32, F32, I32, I32, ADDR));
                    mhTiffCompTileCached = bindOptional(linker, lookup, "qupath_tiff_composite_tile_cached",
                            FunctionDescriptor.of(
                                    I32,
                                    I64, I32, I32, I32, I32, I32, I32, I32,
                                    ADDR, I32, ADDR, ADDR, ADDR,
                                    I32, F32, I32, I32, ADDR));
                    mhTiffIsOvInRam = bindOptional(linker, lookup, "qupath_tiff_is_overview_in_ram",
                            FunctionDescriptor.of(I32, I64, I32, I32));
                    mhSetFgBusy = bindOptional(linker, lookup, "qupath_set_foreground_busy",
                            FunctionDescriptor.ofVoid(I32));
                    mhTiffClose = bind(linker, lookup, "qupath_tiff_close", FunctionDescriptor.ofVoid(I64));
                    mhTiffLastErr = bindOptional(linker, lookup, "qupath_tiff_last_error",
                            FunctionDescriptor.of(ADDR));
                    mhCacheQprust = bindOptional(linker, lookup, "qupath_cache_qprust_path",
                            FunctionDescriptor.of(ADDR, ADDR, I64, I64));

                    FunctionDescriptor compDesc = FunctionDescriptor.of(I32, ADDR, I32, I64, ADDR, ADDR, ADDR, I32, F32, ADDR);
                    mhCompF32 = bind(linker, lookup, "qupath_composite_f32", compDesc);
                    mhCompU16 = bind(linker, lookup, "qupath_composite_u16", compDesc);
                    mhCompU8 = bind(linker, lookup, "qupath_composite_u8", compDesc);

                    mhSpBuild = bind(linker, lookup, "qupath_spatial_build",
                            FunctionDescriptor.of(I64, I64, ADDR, ADDR, ADDR, ADDR, ADDR));
                    mhSpQuery = bind(linker, lookup, "qupath_spatial_query",
                            FunctionDescriptor.of(I64, I64, F32, F32, F32, F32, I32, I32, I32, ADDR, I64));
                    mhSpFree = bind(linker, lookup, "qupath_spatial_free", FunctionDescriptor.ofVoid(I64));
                    mhAssign = bind(linker, lookup, "qupath_assign_parents_batch",
                            FunctionDescriptor.of(I32, I64, ADDR, ADDR, ADDR, ADDR, I64, I64, ADDR, ADDR));
                    mhRast = bind(linker, lookup, "qupath_rasterize_polygons",
                            FunctionDescriptor.of(I32, I32, I32, F32, F32, F32, I64, ADDR, ADDR, ADDR, ADDR, I64, I32, U8, ADDR));

                    mhStWrite = bind(linker, lookup, "qupath_store_write",
                            FunctionDescriptor.of(I32, ADDR, I64, I64, ADDR, I64, ADDR, I64, ADDR, I64, ADDR, I64, ADDR, I64));
                    mhStOpen = bind(linker, lookup, "qupath_store_open",
                            FunctionDescriptor.of(I64, ADDR, I64, I64));
                    mhStView = bind(linker, lookup, "qupath_store_view",
                            FunctionDescriptor.of(I32, I64, ADDR));
                    mhStMeta = bind(linker, lookup, "qupath_store_meta_json",
                            FunctionDescriptor.of(ADDR, I64));
                    mhStWarm = bind(linker, lookup, "qupath_store_warm_rtree",
                            FunctionDescriptor.of(I32, I64));
                    mhStIsRtreeReady = bindOptional(linker, lookup, "qupath_store_is_rtree_ready",
                            FunctionDescriptor.of(I32, I64));
                    mhStQuery = bind(linker, lookup, "qupath_store_query",
                            FunctionDescriptor.of(I64, I64, F32, F32, F32, F32, I32, I32, I32, ADDR, I64));
                    mhStQueryCapped = bindOptional(linker, lookup, "qupath_store_query_capped",
                            FunctionDescriptor.of(I64, I64, F32, F32, F32, F32, I32, I32, I32, I32, ADDR, I64));
                    mhStHasAny = bindOptional(linker, lookup, "qupath_store_has_any",
                            FunctionDescriptor.of(I32, I64, F32, F32, F32, F32, I32, I32, I32));
                    mhStFilterPoly = bind(linker, lookup, "qupath_store_filter_polygon",
                            FunctionDescriptor.of(I64, I64, I32, I32, I32, ADDR, I64, ADDR, I64));
                    mhStLazySum = bindOptional(linker, lookup, "qupath_store_lazy_summary_json",
                            FunctionDescriptor.of(ADDR, I64));
                    mhStRastTile = bindOptional(linker, lookup, "qupath_store_rasterize_tile",
                            FunctionDescriptor.of(I32, I64, I32, I32, F32, F32, F32, I32, I32, I32, U8, I32, I32, ADDR, ADDR, I32, ADDR));
                    mhStClose = bind(linker, lookup, "qupath_store_close",
                            FunctionDescriptor.ofVoid(I64));

                    mhP2I = bind(linker, lookup, "qupath_planar_to_interleaved_f32",
                            FunctionDescriptor.of(I32, ADDR, I64, I64, ADDR));
                    mhI2P = bind(linker, lookup, "qupath_interleaved_to_planar_f32",
                            FunctionDescriptor.of(I32, ADDR, I64, I64, ADDR));
                    mhGauss = bind(linker, lookup, "qupath_gaussian_blur_f32",
                            FunctionDescriptor.of(I32, ADDR, ADDR, I64, I64, F32));
                    mhMorph = bind(linker, lookup, "qupath_morph_reconstruct_f32",
                            FunctionDescriptor.of(I32, ADDR, ADDR, I64, I64, I32));

                    MemorySegment verPtr = (MemorySegment) mhVersion.invokeExact();
                    if (!verPtr.equals(MemorySegment.NULL)) {
                        ver = verPtr.reinterpret(256).getString(0);
                        mhFreeString.invokeExact(verPtr);
                    }
                    ok = true;
                    logger.info("Loaded qupath-rust-core v{}", ver);
                }
            } catch (Throwable t) {
                logger.warn("qupath-rust-core unavailable, falling back to pure Java: {}", t.toString());
            }
        }

        AVAILABLE = ok;
        VERSION = ver;
        SYMBOL_LOOKUP = ok ? resolvedLookup : null;
        MH_VERSION = mhVersion;
        MH_FREE_STRING = mhFreeString;
        MH_TIFF_OPEN = mhTiffOpen;
        MH_TIFF_META_JSON = mhTiffMeta;
        MH_TIFF_READ_REGION = mhTiffRead;
        MH_TIFF_CHANNEL_STATS = mhTiffStats;
        MH_TIFF_PRELOAD_OVERVIEW = mhTiffPreload;
        MH_TIFF_OVERVIEW_DIMS = mhTiffOvDims;
        MH_TIFF_COMPOSITE_OVERVIEW = mhTiffCompOv;
        MH_TIFF_COMPOSITE_TILE_CACHED = mhTiffCompTileCached;
        MH_TIFF_IS_OVERVIEW_IN_RAM = mhTiffIsOvInRam;
        MH_SET_FOREGROUND_BUSY = mhSetFgBusy;
        MH_TIFF_CLOSE = mhTiffClose;
        MH_TIFF_LAST_ERROR = mhTiffLastErr;
        MH_CACHE_QPRUST_PATH = mhCacheQprust;
        MH_COMPOSITE_F32 = mhCompF32;
        MH_COMPOSITE_U16 = mhCompU16;
        MH_COMPOSITE_U8 = mhCompU8;
        MH_SPATIAL_BUILD = mhSpBuild;
        MH_SPATIAL_QUERY = mhSpQuery;
        MH_SPATIAL_FREE = mhSpFree;
        MH_ASSIGN_PARENTS = mhAssign;
        MH_RASTERIZE_POLYS = mhRast;
        MH_STORE_WRITE = mhStWrite;
        MH_STORE_OPEN = mhStOpen;
        MH_STORE_VIEW = mhStView;
        MH_STORE_META_JSON = mhStMeta;
        MH_STORE_WARM_RTREE = mhStWarm;
        MH_STORE_IS_RTREE_READY = mhStIsRtreeReady;
        MH_STORE_QUERY = mhStQuery;
        MH_STORE_QUERY_CAPPED = mhStQueryCapped;
        MH_STORE_HAS_ANY = mhStHasAny;
        MH_STORE_FILTER_POLYGON = mhStFilterPoly;
        MH_STORE_LAZY_SUMMARY = mhStLazySum;
        MH_STORE_RASTERIZE_TILE = mhStRastTile;
        MH_STORE_CLOSE = mhStClose;
        MH_PLANAR_TO_INTERLEAVED_F32 = mhP2I;
        MH_INTERLEAVED_TO_PLANAR_F32 = mhI2P;
        MH_GAUSSIAN_BLUR_F32 = mhGauss;
        MH_MORPH_RECONSTRUCT_F32 = mhMorph;
    }

    private RustCore() {}

    private static MethodHandle bind(Linker linker, SymbolLookup lookup, String name, FunctionDescriptor desc) {
        MemorySegment sym = lookup.find(name)
                .orElseThrow(() -> new UnsatisfiedLinkError("Missing symbol: " + name));
        return linker.downcallHandle(sym, desc);
    }

    private static MethodHandle bindOptional(Linker linker, SymbolLookup lookup, String name, FunctionDescriptor desc) {
        return lookup.find(name)
                .map(sym -> linker.downcallHandle(sym, desc))
                .orElse(null);
    }

    /**
     * Bind an optional native symbol exported by {@code qupath-rust-core}, or {@code null} if absent.
     */
    public static MethodHandle bindOptionalSymbol(String name, FunctionDescriptor desc) {
        SymbolLookup lookup = SYMBOL_LOOKUP;
        if (!AVAILABLE || lookup == null)
            return null;
        return lookup.find(name)
                .map(sym -> Linker.nativeLinker().downcallHandle(sym, desc))
                .orElse(null);
    }

    /**
     * Read a NUL-terminated UTF-8 C string allocated by {@code qupath-rust-core} and free it.
     */
    public static String readAndFreeCString(MemorySegment ptr) {
        if (ptr == null || ptr.equals(MemorySegment.NULL))
            return null;
        try {
            return ptr.reinterpret(Long.MAX_VALUE).getString(0);
        } finally {
            try {
                if (MH_FREE_STRING != null)
                    MH_FREE_STRING.invokeExact(ptr);
            } catch (Throwable ignored) {}
        }
    }

    private static SymbolLookup loadNativeLibrary() {
        String os = System.getProperty("os.name", "").toLowerCase();
        String libName = os.contains("mac") ? "libqupath_rust_core.dylib"
                : os.contains("win") ? "qupath_rust_core.dll"
                : "libqupath_rust_core.so";

        List<Path> candidates = new ArrayList<>();
        String explicit = System.getProperty("qupath.rust.lib");
        if (explicit != null && !explicit.isBlank()) {
            candidates.add(Path.of(explicit));
        }
        String cwd = System.getProperty("user.dir", ".");
        candidates.add(Path.of(cwd, "qupath-rust-core", "target", "release", libName));
        candidates.add(Path.of(cwd, "lib", libName));
        candidates.add(Path.of(cwd, libName));

        // Relative to this JAR/classes location
        try {
            var loc = RustCore.class.getProtectionDomain().getCodeSource().getLocation();
            if (loc != null) {
                Path p = Path.of(loc.toURI());
                Path dir = Files.isDirectory(p) ? p : p.getParent();
                for (int up = 0; up < 5 && dir != null; up++) {
                    candidates.add(dir.resolve(libName));
                    candidates.add(dir.resolve("native").resolve(libName));
                    candidates.add(dir.resolve("qupath-rust-core").resolve("target").resolve("release").resolve(libName));
                    dir = dir.getParent();
                }
            }
        } catch (Exception ignored) {}

        for (Path cand : candidates) {
            if (Files.isRegularFile(cand)) {
                logger.debug("Loading qupath-rust-core from {}", cand.toAbsolutePath());
                return SymbolLookup.libraryLookup(cand.toAbsolutePath(), Arena.global());
            }
        }
        try {
            return SymbolLookup.libraryLookup(libName, Arena.global());
        } catch (Throwable t) {
            logger.debug("Could not find {} in library path", libName);
            return null;
        }
    }

    public static boolean isAvailable() {
        return AVAILABLE;
    }

    public static String getVersion() {
        return VERSION;
    }

    private static String consumeCString(MemorySegment ptr) {
        if (ptr == null || ptr.equals(MemorySegment.NULL))
            return null;
        try {
            return ptr.reinterpret(Long.MAX_VALUE).getString(0);
        } finally {
            try {
                MH_FREE_STRING.invokeExact(ptr);
            } catch (Throwable ignored) {}
        }
    }

    // ==================== TIFF ====================

    public static long tiffOpen(String path, int series) {
        if (!AVAILABLE) return 0L;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cPath = arena.allocateFrom(path);
            MemorySegment errOut = arena.allocate(ValueLayout.ADDRESS);
            errOut.set(ValueLayout.ADDRESS, 0, MemorySegment.NULL);
            long h = (long) MH_TIFF_OPEN.invokeExact(cPath, series, errOut);
            if (h == 0L) {
                MemorySegment errPtr = errOut.get(ValueLayout.ADDRESS, 0);
                String err = consumeCString(errPtr);
                if (err != null) {
                    logger.debug("Rust TIFF open declined {} (series {}): {}", path, series, err);
                }
            }
            return h;
        } catch (Throwable t) {
            logger.debug("Rust tiffOpen failed: {}", t.toString());
            return 0L;
        }
    }

    public static String tiffMetadataJson(long handle) {
        if (!AVAILABLE || handle == 0L) return null;
        try {
            MemorySegment ptr = (MemorySegment) MH_TIFF_META_JSON.invokeExact(handle);
            return consumeCString(ptr);
        } catch (Throwable t) {
            return null;
        }
    }

    public static int tiffReadRegion(
            long handle, int level, int x, int y, int w, int h, int z, int t,
            int[] channels, MemorySegment outBuf, long outLen) {
        if (!AVAILABLE || handle == 0L) return -1;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment chSeg = MemorySegment.NULL;
            int nCh = 0;
            if (channels != null && channels.length > 0) {
                chSeg = arena.allocateFrom(ValueLayout.JAVA_INT, channels);
                nCh = channels.length;
            }
            return (int) MH_TIFF_READ_REGION.invokeExact(
                    handle, level, x, y, w, h, z, t, chSeg, nCh, outBuf, outLen);
        } catch (Throwable e) {
            logger.debug("Rust tiffReadRegion failed: {}", e.toString());
            return -99;
        }
    }

    public static String tiffChannelStatsJson(long handle, int z, int t, double saturation) {
        if (!AVAILABLE || handle == 0L) return null;
        try {
            MemorySegment ptr = (MemorySegment) MH_TIFF_CHANNEL_STATS.invokeExact(handle, z, t, saturation);
            return consumeCString(ptr);
        } catch (Throwable e) {
            return null;
        }
    }

    public static String tiffLastError() {
        if (!AVAILABLE || MH_TIFF_LAST_ERROR == null) return null;
        try {
            MemorySegment ptr = (MemorySegment) MH_TIFF_LAST_ERROR.invokeExact();
            return consumeCString(ptr);
        } catch (Throwable e) {
            return null;
        }
    }

    public static boolean tiffPreloadOverview(long handle, int z, int t) {
        if (!AVAILABLE || handle == 0L || MH_TIFF_PRELOAD_OVERVIEW == null) return false;
        try {
            return (int) MH_TIFF_PRELOAD_OVERVIEW.invokeExact(handle, z, t) == 0;
        } catch (Throwable e) {
            return false;
        }
    }

    public static int[] tiffOverviewDims(long handle) {
        if (!AVAILABLE || handle == 0L || MH_TIFF_OVERVIEW_DIMS == null) return null;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment seg = arena.allocate(ValueLayout.JAVA_INT, 3);
            int rc = (int) MH_TIFF_OVERVIEW_DIMS.invokeExact(handle, seg);
            if (rc != 0) return null;
            return new int[] {
                    seg.getAtIndex(ValueLayout.JAVA_INT, 0),
                    seg.getAtIndex(ValueLayout.JAVA_INT, 1),
                    seg.getAtIndex(ValueLayout.JAVA_INT, 2)
            };
        } catch (Throwable e) {
            return null;
        }
    }

    public static boolean tiffCompositeOverview(
            long handle, int z, int t,
            int[] chIndices, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int dstW, int dstH, int[] outRgb) {
        if (!AVAILABLE || handle == 0L || MH_TIFF_COMPOSITE_OVERVIEW == null || outRgb == null) return false;
        int nPix = dstW * dstH;
        if (nPix <= 0 || outRgb.length < nPix) return false;
        int nSel = chIndices == null ? 0 : chIndices.length;
        long idxBytes = align16((long) Math.max(1, nSel) * 4L);
        long minBytes = align16((long) Math.max(1, nSel) * 4L);
        long maxBytes = align16((long) Math.max(1, nSel) * 4L);
        long colBytes = align16((long) Math.max(1, nSel) * 4L);
        long outBytes = align16((long) nPix * 4L);
        try (ScratchLease lease = SCRATCH.get().acquire(idxBytes + minBytes + maxBytes + colBytes + outBytes)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment idxSeg = base.asSlice(off, idxBytes); off += idxBytes;
            MemorySegment minSeg = base.asSlice(off, minBytes); off += minBytes;
            MemorySegment maxSeg = base.asSlice(off, maxBytes); off += maxBytes;
            MemorySegment colSeg = base.asSlice(off, colBytes); off += colBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            if (nSel > 0) {
                MemorySegment.copy(chIndices, 0, idxSeg, ValueLayout.JAVA_INT, 0, nSel);
                MemorySegment.copy(mins, 0, minSeg, ValueLayout.JAVA_FLOAT, 0, nSel);
                MemorySegment.copy(maxs, 0, maxSeg, ValueLayout.JAVA_FLOAT, 0, nSel);
                MemorySegment.copy(colors, 0, colSeg, ValueLayout.JAVA_INT, 0, nSel);
            }
            MemorySegment idxArg = nSel > 0 ? idxSeg : MemorySegment.NULL;
            MemorySegment minArg = nSel > 0 ? minSeg : MemorySegment.NULL;
            MemorySegment maxArg = nSel > 0 ? maxSeg : MemorySegment.NULL;
            MemorySegment colArg = nSel > 0 ? colSeg : MemorySegment.NULL;
            int rc = (int) MH_TIFF_COMPOSITE_OVERVIEW.invokeExact(
                    handle, z, t,
                    idxArg, nSel, minArg, maxArg, colArg,
                    invert ? 1 : 0, gamma, dstW, dstH, outSeg);
            if (rc != 0) return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outRgb, 0, nPix);
            return true;
        } catch (Throwable e) {
            logger.warn("Rust tiffCompositeOverview failed: {}", e.toString(), e);
            return false;
        }
    }

    public static boolean isTiffCompositeTileCachedAvailable() {
        return AVAILABLE && MH_TIFF_COMPOSITE_TILE_CACHED != null;
    }

    /**
     * Non-blocking zero-copy composite of a pyramid level region {@code (level, x, y, w, h, z, t)}
     * strictly from Rust's off-heap {@code TILE_RAM} cache into {@code outArgb[0..dstW*dstH]}.
     * Never touches disk, SMB, or decodes on a miss (returns {@code false} immediately on {@code -5} or error).
     */
    public static boolean tiffCompositeTileCached(
            long handle,
            int level, int x, int y, int w, int h, int z, int t,
            int[] chIndices, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma,
            int dstW, int dstH,
            int[] outArgb) {
        if (!AVAILABLE || handle == 0L || MH_TIFF_COMPOSITE_TILE_CACHED == null || outArgb == null)
            return false;
        if (level < 0 || x < 0 || y < 0 || w <= 0 || h <= 0 || z < 0 || t < 0 || dstW <= 0 || dstH <= 0)
            return false;
        long nPixLong = (long) dstW * (long) dstH;
        if (nPixLong <= 0 || nPixLong > outArgb.length)
            return false;
        int nPix = (int) nPixLong;
        int nSel = chIndices == null ? 0 : chIndices.length;
        if (nSel > 0 && (mins == null || maxs == null || colors == null
                || mins.length < nSel || maxs.length < nSel || colors.length < nSel)) {
            return false;
        }
        long paramBytes = align16((long) Math.max(1, nSel) * 4L);
        long outBytes = align16(nPixLong * 4L);
        long total = paramBytes * 4L + outBytes;
        try (ScratchLease lease = SCRATCH.get().acquire(total)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment idxSeg = base.asSlice(off, paramBytes); off += paramBytes;
            MemorySegment minSeg = base.asSlice(off, paramBytes); off += paramBytes;
            MemorySegment maxSeg = base.asSlice(off, paramBytes); off += paramBytes;
            MemorySegment colSeg = base.asSlice(off, paramBytes); off += paramBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            if (nSel > 0) {
                MemorySegment.copy(chIndices, 0, idxSeg, ValueLayout.JAVA_INT, 0, nSel);
                MemorySegment.copy(mins, 0, minSeg, ValueLayout.JAVA_FLOAT, 0, nSel);
                MemorySegment.copy(maxs, 0, maxSeg, ValueLayout.JAVA_FLOAT, 0, nSel);
                MemorySegment.copy(colors, 0, colSeg, ValueLayout.JAVA_INT, 0, nSel);
            }
            MemorySegment idxArg = nSel > 0 ? idxSeg : MemorySegment.NULL;
            MemorySegment minArg = nSel > 0 ? minSeg : MemorySegment.NULL;
            MemorySegment maxArg = nSel > 0 ? maxSeg : MemorySegment.NULL;
            MemorySegment colArg = nSel > 0 ? colSeg : MemorySegment.NULL;

            int rc = (int) MH_TIFF_COMPOSITE_TILE_CACHED.invokeExact(
                    handle, level, x, y, w, h, z, t,
                    idxArg, nSel, minArg, maxArg, colArg,
                    invert ? 1 : 0, gamma, dstW, dstH, outSeg);
            if (rc != 0)
                return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outArgb, 0, nPix);
            return true;
        } catch (Throwable e) {
            logger.debug("Rust tiffCompositeTileCached failed: {}", e.toString());
            return false;
        }
    }

    /**
     * Non-blocking check whether the overview for {@code (handle, z, t)} is currently resident in Rust's
     * off-heap {@code OVERVIEW_RAM}.
     *
     * @return {@code 1} if resident, {@code 0} if not resident, or {@code -1} if native symbol is unavailable
     */
    public static int tiffIsOverviewInRamStatus(long handle, int z, int t) {
        if (!AVAILABLE || handle == 0L || MH_TIFF_IS_OVERVIEW_IN_RAM == null)
            return -1;
        try {
            return (int) MH_TIFF_IS_OVERVIEW_IN_RAM.invokeExact(handle, z, t);
        } catch (Throwable e) {
            return -1;
        }
    }

    /**
     * Non-blocking check whether the overview for {@code (handle, z, t)} is currently resident in Rust's
     * off-heap {@code OVERVIEW_RAM}. Never touches disk or SMB.
     */
    public static boolean tiffIsOverviewInRam(long handle, int z, int t) {
        return tiffIsOverviewInRamStatus(handle, z, t) > 0;
    }

    /**
     * Signal to Rust background I/O and transcoding loops whether interactive foreground work is active.
     * When {@code busy == true}, Rust background workers yield between chunks.
     */
    public static void setForegroundBusy(boolean busy) {
        if (!AVAILABLE || MH_SET_FOREGROUND_BUSY == null)
            return;
        try {
            MH_SET_FOREGROUND_BUSY.invokeExact(busy ? 1 : 0);
        } catch (Throwable ignored) {}
    }

    public static String cacheQprustPath(String qpdataPath, long fileSize, long mtimeMs) {
        if (!AVAILABLE || MH_CACHE_QPRUST_PATH == null || qpdataPath == null) return null;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment pathSeg = arena.allocateFrom(qpdataPath);
            MemorySegment ptr = (MemorySegment) MH_CACHE_QPRUST_PATH.invokeExact(pathSeg, fileSize, mtimeMs);
            return consumeCString(ptr);
        } catch (Throwable e) {
            return null;
        }
    }

    public static void tiffClose(long handle) {
        if (!AVAILABLE || handle == 0L) return;
        try {
            MH_TIFF_CLOSE.invokeExact(handle);
        } catch (Throwable ignored) {}
    }

    // ==================== Compositor ====================

    private static long align16(long x) {
        return (x + 15L) & ~15L;
    }

    public static boolean compositeF32(
            float[][] planes, int nPixels, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int[] outRgb) {
        if (!AVAILABLE || planes == null || planes.length == 0 || nPixels <= 0) return false;
        int nc = planes.length;
        long ptrsBytes = align16((long) nc * 8L);
        long minsBytes = align16((long) nc * 4L);
        long maxsBytes = align16((long) nc * 4L);
        long colsBytes = align16((long) nc * 4L);
        long planeBytes = align16((long) nPixels * 4L);
        long allPlanesBytes = planeBytes * nc;
        long outBytes = align16((long) nPixels * 4L);
        long total = ptrsBytes + minsBytes + maxsBytes + colsBytes + allPlanesBytes + outBytes;

        try (ScratchLease lease = SCRATCH.get().acquire(total)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment ptrs = base.asSlice(off, ptrsBytes); off += ptrsBytes;
            MemorySegment minsSeg = base.asSlice(off, minsBytes); off += minsBytes;
            MemorySegment maxsSeg = base.asSlice(off, maxsBytes); off += maxsBytes;
            MemorySegment colsSeg = base.asSlice(off, colsBytes); off += colsBytes;
            MemorySegment allPlanes = base.asSlice(off, allPlanesBytes); off += allPlanesBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            MemorySegment.copy(mins, 0, minsSeg, ValueLayout.JAVA_FLOAT, 0, nc);
            MemorySegment.copy(maxs, 0, maxsSeg, ValueLayout.JAVA_FLOAT, 0, nc);
            MemorySegment.copy(colors, 0, colsSeg, ValueLayout.JAVA_INT, 0, nc);
            for (int c = 0; c < nc; c++) {
                MemorySegment dst = allPlanes.asSlice((long) c * planeBytes, planeBytes);
                MemorySegment.copy(planes[c], 0, dst, ValueLayout.JAVA_FLOAT, 0, nPixels);
                ptrs.setAtIndex(ValueLayout.ADDRESS, c, dst);
            }
            int rc = (int) MH_COMPOSITE_F32.invokeExact(
                    ptrs, nc, (long) nPixels, minsSeg, maxsSeg, colsSeg, invert ? 1 : 0, gamma, outSeg);
            if (rc != 0) return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outRgb, 0, nPixels);
            return true;
        } catch (Throwable t) {
            logger.debug("Rust compositeF32 failed: {}", t.toString());
            return false;
        }
    }

    public static boolean compositeU16(
            short[][] planes, int nPixels, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int[] outRgb) {
        if (!AVAILABLE || planes == null || planes.length == 0 || nPixels <= 0) return false;
        int nc = planes.length;
        long ptrsBytes = align16((long) nc * 8L);
        long minsBytes = align16((long) nc * 4L);
        long maxsBytes = align16((long) nc * 4L);
        long colsBytes = align16((long) nc * 4L);
        long planeBytes = align16((long) nPixels * 2L);
        long allPlanesBytes = planeBytes * nc;
        long outBytes = align16((long) nPixels * 4L);
        long total = ptrsBytes + minsBytes + maxsBytes + colsBytes + allPlanesBytes + outBytes;

        try (ScratchLease lease = SCRATCH.get().acquire(total)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment ptrs = base.asSlice(off, ptrsBytes); off += ptrsBytes;
            MemorySegment minsSeg = base.asSlice(off, minsBytes); off += minsBytes;
            MemorySegment maxsSeg = base.asSlice(off, maxsBytes); off += maxsBytes;
            MemorySegment colsSeg = base.asSlice(off, colsBytes); off += colsBytes;
            MemorySegment allPlanes = base.asSlice(off, allPlanesBytes); off += allPlanesBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            MemorySegment.copy(mins, 0, minsSeg, ValueLayout.JAVA_FLOAT, 0, nc);
            MemorySegment.copy(maxs, 0, maxsSeg, ValueLayout.JAVA_FLOAT, 0, nc);
            MemorySegment.copy(colors, 0, colsSeg, ValueLayout.JAVA_INT, 0, nc);
            for (int c = 0; c < nc; c++) {
                MemorySegment dst = allPlanes.asSlice((long) c * planeBytes, planeBytes);
                MemorySegment.copy(planes[c], 0, dst, ValueLayout.JAVA_SHORT, 0, nPixels);
                ptrs.setAtIndex(ValueLayout.ADDRESS, c, dst);
            }
            int rc = (int) MH_COMPOSITE_U16.invokeExact(
                    ptrs, nc, (long) nPixels, minsSeg, maxsSeg, colsSeg, invert ? 1 : 0, gamma, outSeg);
            if (rc != 0) return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outRgb, 0, nPixels);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    public static boolean compositeU8(
            byte[][] planes, int nPixels, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int[] outRgb) {
        if (!AVAILABLE || planes == null || planes.length == 0 || nPixels <= 0) return false;
        int nc = planes.length;
        long ptrsBytes = align16((long) nc * 8L);
        long minsBytes = align16((long) nc * 4L);
        long maxsBytes = align16((long) nc * 4L);
        long colsBytes = align16((long) nc * 4L);
        long planeBytes = align16(nPixels);
        long allPlanesBytes = planeBytes * nc;
        long outBytes = align16((long) nPixels * 4L);
        long total = ptrsBytes + minsBytes + maxsBytes + colsBytes + allPlanesBytes + outBytes;

        try (ScratchLease lease = SCRATCH.get().acquire(total)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment ptrs = base.asSlice(off, ptrsBytes); off += ptrsBytes;
            MemorySegment minsSeg = base.asSlice(off, minsBytes); off += minsBytes;
            MemorySegment maxsSeg = base.asSlice(off, maxsBytes); off += maxsBytes;
            MemorySegment colsSeg = base.asSlice(off, colsBytes); off += colsBytes;
            MemorySegment allPlanes = base.asSlice(off, allPlanesBytes); off += allPlanesBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            MemorySegment.copy(mins, 0, minsSeg, ValueLayout.JAVA_FLOAT, 0, nc);
            MemorySegment.copy(maxs, 0, maxsSeg, ValueLayout.JAVA_FLOAT, 0, nc);
            MemorySegment.copy(colors, 0, colsSeg, ValueLayout.JAVA_INT, 0, nc);
            for (int c = 0; c < nc; c++) {
                MemorySegment dst = allPlanes.asSlice((long) c * planeBytes, planeBytes);
                MemorySegment.copy(planes[c], 0, dst, ValueLayout.JAVA_BYTE, 0, nPixels);
                ptrs.setAtIndex(ValueLayout.ADDRESS, c, dst);
            }
            int rc = (int) MH_COMPOSITE_U8.invokeExact(
                    ptrs, nc, (long) nPixels, minsSeg, maxsSeg, colsSeg, invert ? 1 : 0, gamma, outSeg);
            if (rc != 0) return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outRgb, 0, nPixels);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    // ==================== Spatial & Rasterizer ====================

    public static long spatialBuild(int[] ids, byte[] kinds, int[] zs, int[] ts, float[] bounds) {
        if (!AVAILABLE) return 0L;
        int n = ids.length;
        try (Arena arena = Arena.ofConfined()) {
            if (n == 0) {
                return (long) MH_SPATIAL_BUILD.invokeExact(
                        0L, MemorySegment.NULL, MemorySegment.NULL, MemorySegment.NULL, MemorySegment.NULL, MemorySegment.NULL);
            }
            MemorySegment idsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, ids);
            MemorySegment kindsSeg = arena.allocateFrom(ValueLayout.JAVA_BYTE, kinds);
            MemorySegment zsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, zs);
            MemorySegment tsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, ts);
            MemorySegment boundsSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, bounds);
            return (long) MH_SPATIAL_BUILD.invokeExact((long) n, idsSeg, kindsSeg, zsSeg, tsSeg, boundsSeg);
        } catch (Throwable t) {
            return 0L;
        }
    }

    public static int[] spatialQuery(
            long handle, float minX, float minY, float maxX, float maxY, int z, int t, int kindMask) {
        if (!AVAILABLE || handle == 0L) return null;
        try {
            int cap = 65536;
            long total;
            try (ScratchLease lease = SCRATCH.get().acquire((long) cap * 4L)) {
                MemorySegment outSeg = lease.seg;
                total = (long) MH_SPATIAL_QUERY.invokeExact(
                        handle, minX, minY, maxX, maxY, z, t, kindMask, outSeg, (long) cap);
                if (total < 0) return null;
                if (total <= cap) {
                    int count = (int) total;
                    int[] res = new int[count];
                    if (count > 0) {
                        MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
                    }
                    return res;
                }
            }
            try (ScratchLease bigLease = SCRATCH.get().acquire(total * 4L)) {
                MemorySegment outSeg = bigLease.seg;
                total = (long) MH_SPATIAL_QUERY.invokeExact(
                        handle, minX, minY, maxX, maxY, z, t, kindMask, outSeg, total);
                if (total < 0) return null;
                int count = (int) total;
                int[] res = new int[count];
                if (count > 0) {
                    MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
                }
                return res;
            }
        } catch (Throwable e) {
            return null;
        }
    }

    public static void spatialFree(long handle) {
        if (!AVAILABLE || handle == 0L) return;
        try {
            MH_SPATIAL_FREE.invokeExact(handle);
        } catch (Throwable ignored) {}
    }

    public static int[] assignParentsBatch(
            float[] polyBounds, int[] polyOffsets, int[] polyLens, float[] polyVerts, float[] pointsXY) {
        if (!AVAILABLE) return null;
        int nPolys = polyOffsets.length;
        int nPoints = pointsXY.length / 2;
        if (nPoints == 0) return new int[0];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment bSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, polyBounds);
            MemorySegment oSeg = arena.allocateFrom(ValueLayout.JAVA_INT, polyOffsets);
            MemorySegment lSeg = arena.allocateFrom(ValueLayout.JAVA_INT, polyLens);
            MemorySegment vSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, polyVerts);
            MemorySegment pSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, pointsXY);
            MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_INT, nPoints);
            int rc = (int) MH_ASSIGN_PARENTS.invokeExact(
                    (long) nPolys, bSeg, oSeg, lSeg, vSeg, (long) polyVerts.length, (long) nPoints, pSeg, outSeg);
            if (rc != 0) return null;
            int[] res = new int[nPoints];
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, nPoints);
            return res;
        } catch (Throwable t) {
            return null;
        }
    }

    public static boolean rasterizePolygons(
            int tileW, int tileH, float originX, float originY, float downsample,
            int[] polyOffsets, int[] polyLens, int[] polyColors, float[] verts,
            int mode, int fillAlpha, int[] outArgb) {
        if (!AVAILABLE || polyOffsets.length == 0) return false;
        int nPolys = polyOffsets.length;
        int nPix = tileW * tileH;
        long oBytes = align16((long) nPolys * 4L);
        long lBytes = align16((long) nPolys * 4L);
        long cBytes = align16((long) nPolys * 4L);
        long vBytes = align16((long) verts.length * 4L);
        long outBytes = align16((long) nPix * 4L);
        try (ScratchLease lease = SCRATCH.get().acquire(oBytes + lBytes + cBytes + vBytes + outBytes)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment oSeg = base.asSlice(off, oBytes); off += oBytes;
            MemorySegment lSeg = base.asSlice(off, lBytes); off += lBytes;
            MemorySegment cSeg = base.asSlice(off, cBytes); off += cBytes;
            MemorySegment vSeg = base.asSlice(off, vBytes); off += vBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            MemorySegment.copy(polyOffsets, 0, oSeg, ValueLayout.JAVA_INT, 0, nPolys);
            MemorySegment.copy(polyLens, 0, lSeg, ValueLayout.JAVA_INT, 0, nPolys);
            MemorySegment.copy(polyColors, 0, cSeg, ValueLayout.JAVA_INT, 0, nPolys);
            MemorySegment.copy(verts, 0, vSeg, ValueLayout.JAVA_FLOAT, 0, verts.length);
            MemorySegment.copy(outArgb, 0, outSeg, ValueLayout.JAVA_INT, 0, nPix);
            int rc = (int) MH_RASTERIZE_POLYS.invokeExact(
                    tileW, tileH, originX, originY, downsample,
                    (long) nPolys, oSeg, lSeg, cSeg, vSeg, (long) verts.length,
                    mode, (byte) (fillAlpha & 0xFF), outSeg);
            if (rc != 0) return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outArgb, 0, nPix);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    // ==================== Columnar .qprust Store ====================

    public static int storeWrite(
            String path, long srcSize, long srcMtimeMs,
            byte[] metaJson, MemorySegment objectsSeg, long nObjects,
            MemorySegment vertsSeg, long nVertsF32,
            MemorySegment wkbSeg, long nWkbBytes,
            MemorySegment measSeg, long nMeasF32) {
        if (!AVAILABLE) return -1;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cPath = arena.allocateFrom(path);
            MemorySegment metaSeg = metaJson.length > 0 ? arena.allocateFrom(ValueLayout.JAVA_BYTE, metaJson) : MemorySegment.NULL;
            MemorySegment oSeg = objectsSeg != null ? objectsSeg : MemorySegment.NULL;
            MemorySegment vSeg = vertsSeg != null ? vertsSeg : MemorySegment.NULL;
            MemorySegment wSeg = wkbSeg != null ? wkbSeg : MemorySegment.NULL;
            MemorySegment mSeg = measSeg != null ? measSeg : MemorySegment.NULL;
            return (int) MH_STORE_WRITE.invokeExact(
                    cPath, srcSize, srcMtimeMs,
                    metaSeg, (long) metaJson.length,
                    oSeg, nObjects,
                    vSeg, nVertsF32,
                    wSeg, nWkbBytes,
                    mSeg, nMeasF32);
        } catch (Throwable t) {
            logger.debug("Rust storeWrite failed: {}", t.toString());
            return -99;
        }
    }

    public static long storeOpen(String path, long expectedSrcSize, long expectedSrcMtimeMs) {
        if (!AVAILABLE) return 0L;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment cPath = arena.allocateFrom(path);
            return (long) MH_STORE_OPEN.invokeExact(cPath, expectedSrcSize, expectedSrcMtimeMs);
        } catch (Throwable t) {
            return 0L;
        }
    }

    public record StoreView(
            long nObjects, long nVertsF32, long nWkbBytes, long nMeasF32,
            MemorySegment objects, MemorySegment verts, MemorySegment wkb, MemorySegment meas) {}

    public static StoreView storeView(long handle) {
        if (!AVAILABLE || handle == 0L) return null;
        try (Arena arena = Arena.ofConfined()) {
            // StoreView struct: 4 * u64 + 4 * ptr = 64 bytes
            MemorySegment seg = arena.allocate(64, 8);
            int rc = (int) MH_STORE_VIEW.invokeExact(handle, seg);
            if (rc != 0) return null;
            long nObj = seg.get(ValueLayout.JAVA_LONG, 0);
            long nVerts = seg.get(ValueLayout.JAVA_LONG, 8);
            long nWkb = seg.get(ValueLayout.JAVA_LONG, 16);
            long nMeas = seg.get(ValueLayout.JAVA_LONG, 24);
            MemorySegment objPtr = seg.get(ValueLayout.ADDRESS, 32).reinterpret(nObj * COMPACT_OBJECT_SIZE);
            MemorySegment vertPtr = seg.get(ValueLayout.ADDRESS, 40).reinterpret(nVerts * 4L);
            MemorySegment wkbPtr = seg.get(ValueLayout.ADDRESS, 48).reinterpret(nWkb);
            MemorySegment measPtr = seg.get(ValueLayout.ADDRESS, 56).reinterpret(nMeas * 4L);
            return new StoreView(nObj, nVerts, nWkb, nMeas, objPtr, vertPtr, wkbPtr, measPtr);
        } catch (Throwable t) {
            return null;
        }
    }

    public static String storeMetaJson(long handle) {
        if (!AVAILABLE || handle == 0L) return null;
        try {
            MemorySegment ptr = (MemorySegment) MH_STORE_META_JSON.invokeExact(handle);
            return consumeCString(ptr);
        } catch (Throwable t) {
            return null;
        }
    }

    public static void storeWarmRtree(long handle) {
        if (!AVAILABLE || handle == 0L) return;
        try {
            int ignored = (int) MH_STORE_WARM_RTREE.invokeExact(handle);
        } catch (Throwable ignored) {}
    }

    /**
     * Non-blocking check whether the 16-shard R*-tree spatial index is built for {@code handle}.
     *
     * @return {@code 1} if ready, {@code 0} if not yet built, or {@code -1} if native symbol is unavailable
     */
    public static int storeIsRtreeReadyStatus(long handle) {
        if (!AVAILABLE || handle == 0L || MH_STORE_IS_RTREE_READY == null) return -1;
        try {
            return (int) MH_STORE_IS_RTREE_READY.invokeExact(handle);
        } catch (Throwable ignored) {
            return -1;
        }
    }

    /**
     * Non-blocking check whether the 16-shard R*-tree spatial index is built for {@code handle}.
     * Falls back to {@code true} on older native libraries that do not export {@code qupath_store_is_rtree_ready}.
     */
    public static boolean storeIsRtreeReady(long handle) {
        if (!AVAILABLE || handle == 0L) return false;
        int st = storeIsRtreeReadyStatus(handle);
        return st < 0 || st > 0;
    }

    /**
     * Early-exit R*-tree existence check on a {@code .qprust} store handle.
     *
     * @return {@code 1} if at least one matching object intersects the box,
     *         {@code 0} if none match, or {@code -1} if unavailable or handle missing
     */
    public static int storeHasAny(
            long handle, float minX, float minY, float maxX, float maxY,
            int z, int t, int kindMask) {
        if (!AVAILABLE || handle == 0L || MH_STORE_HAS_ANY == null) return -1;
        try {
            return (int) MH_STORE_HAS_ANY.invokeExact(handle, minX, minY, maxX, maxY, z, t, kindMask);
        } catch (Throwable ignored) {
            return -1;
        }
    }

    /**
     * Capped spatial query against a {@code .qprust} store that stops early if more than {@code maxHits}
     * objects match (returning {@code null} on truncation {@code -100} or error).
     * When {@code maxHits <= 0}, delegates to uncapped {@link #storeQuery}.
     */
    public static int[] storeQueryCapped(
            long handle, float minX, float minY, float maxX, float maxY,
            int z, int t, int kindMask, int maxHits) {
        if (!AVAILABLE || handle == 0L) return null;
        if (maxHits <= 0) {
            return storeQuery(handle, minX, minY, maxX, maxY, z, t, kindMask);
        }
        if (MH_STORE_QUERY_CAPPED == null) {
            int[] hits = storeQuery(handle, minX, minY, maxX, maxY, z, t, kindMask);
            if (hits == null || hits.length > maxHits) return null;
            return hits;
        }
        try (ScratchLease lease = SCRATCH.get().acquire((long) maxHits * 4L)) {
            MemorySegment outSeg = lease.seg;
            long rc = (long) MH_STORE_QUERY_CAPPED.invokeExact(
                    handle, minX, minY, maxX, maxY, z, t, kindMask, maxHits, outSeg, (long) maxHits);
            if (rc < 0 || rc > maxHits) {
                return null;
            }
            int count = (int) rc;
            int[] res = new int[count];
            if (count > 0) {
                MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
            }
            return res;
        } catch (Throwable e) {
            return null;
        }
    }

    public static int[] storeQuery(
            long handle, float minX, float minY, float maxX, float maxY, int z, int t, int kindMask) {
        if (!AVAILABLE || handle == 0L) return null;
        try {
            int cap = 65536;
            long total;
            try (ScratchLease lease = SCRATCH.get().acquire((long) cap * 4L)) {
                MemorySegment outSeg = lease.seg;
                total = (long) MH_STORE_QUERY.invokeExact(
                        handle, minX, minY, maxX, maxY, z, t, kindMask, outSeg, (long) cap);
                if (total < 0) return null;
                if (total <= cap) {
                    int count = (int) total;
                    int[] res = new int[count];
                    if (count > 0) {
                        MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
                    }
                    return res;
                }
            }
            try (ScratchLease bigLease = SCRATCH.get().acquire(total * 4L)) {
                MemorySegment outSeg = bigLease.seg;
                total = (long) MH_STORE_QUERY.invokeExact(
                        handle, minX, minY, maxX, maxY, z, t, kindMask, outSeg, total);
                if (total < 0) return null;
                int count = (int) total;
                int[] res = new int[count];
                if (count > 0) {
                    MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
                }
                return res;
            }
        } catch (Throwable e) {
            return null;
        }
    }

    public static int[] storeFilterPolygon(
            long handle, int z, int t, int kindMask, float[] polyVerts) {
        if (!AVAILABLE || handle == 0L || polyVerts == null || polyVerts.length < 6) return null;
        try {
            long polyBytes = align16((long) polyVerts.length * 4L);
            int cap = 131072;
            long outBytes = (long) cap * 4L;
            long total;
            try (ScratchLease lease = SCRATCH.get().acquire(polyBytes + outBytes)) {
                MemorySegment base = lease.seg;
                MemorySegment polySeg = base.asSlice(0, polyBytes);
                MemorySegment outSeg = base.asSlice(polyBytes, outBytes);
                MemorySegment.copy(polyVerts, 0, polySeg, ValueLayout.JAVA_FLOAT, 0, polyVerts.length);
                total = (long) MH_STORE_FILTER_POLYGON.invokeExact(
                        handle, z, t, kindMask, polySeg, (long) polyVerts.length, outSeg, (long) cap);
                if (total < 0) return null;
                if (total <= cap) {
                    int count = (int) total;
                    int[] res = new int[count];
                    if (count > 0) {
                        MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
                    }
                    return res;
                }
            }
            try (ScratchLease bigLease = SCRATCH.get().acquire(polyBytes + total * 4L)) {
                MemorySegment base = bigLease.seg;
                MemorySegment polySeg = base.asSlice(0, polyBytes);
                MemorySegment outSeg = base.asSlice(polyBytes, total * 4L);
                MemorySegment.copy(polyVerts, 0, polySeg, ValueLayout.JAVA_FLOAT, 0, polyVerts.length);
                total = (long) MH_STORE_FILTER_POLYGON.invokeExact(
                        handle, z, t, kindMask, polySeg, (long) polyVerts.length, outSeg, total);
                if (total < 0) return null;
                int count = (int) total;
                int[] res = new int[count];
                if (count > 0) {
                    MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, res, 0, count);
                }
                return res;
            }
        } catch (Throwable e) {
            return null;
        }
    }

    public static String storeLazySummaryJson(long handle) {
        if (!AVAILABLE || handle == 0L || MH_STORE_LAZY_SUMMARY == null) return null;
        try {
            MemorySegment ptr = (MemorySegment) MH_STORE_LAZY_SUMMARY.invokeExact(handle);
            return consumeCString(ptr);
        } catch (Throwable e) {
            return null;
        }
    }

    public static int storeRasterizeTile(
            long handle, int tileW, int tileH,
            float originX, float originY, float downsample,
            int z, int t, int flags, int fillAlpha,
            int defaultColor, int tileColor,
            int[] classColors, byte[] classHidden,
            int[] outArgb) {
        if (!AVAILABLE || handle == 0L || MH_STORE_RASTERIZE_TILE == null || outArgb == null) return -1;
        int nPix = tileW * tileH;
        if (nPix <= 0 || outArgb.length < nPix) return -1;
        int nc = classColors == null ? 0 : classColors.length;
        long ccBytes = align16((long) Math.max(1, nc) * 4L);
        long chBytes = align16((long) Math.max(1, nc));
        long outBytes = align16((long) nPix * 4L);
        try (ScratchLease lease = SCRATCH.get().acquire(ccBytes + chBytes + outBytes)) {
            MemorySegment base = lease.seg;
            long off = 0;
            MemorySegment ccSeg = base.asSlice(off, ccBytes); off += ccBytes;
            MemorySegment chSeg = base.asSlice(off, chBytes); off += chBytes;
            MemorySegment outSeg = base.asSlice(off, outBytes);

            if (nc > 0) {
                MemorySegment.copy(classColors, 0, ccSeg, ValueLayout.JAVA_INT, 0, nc);
                MemorySegment.copy(classHidden, 0, chSeg, ValueLayout.JAVA_BYTE, 0, nc);
            }
            outSeg.fill((byte) 0);
            MemorySegment ccArg = nc > 0 ? ccSeg : MemorySegment.NULL;
            MemorySegment chArg = nc > 0 ? chSeg : MemorySegment.NULL;
            int rc = (int) MH_STORE_RASTERIZE_TILE.invokeExact(
                    handle, tileW, tileH, originX, originY, downsample,
                    z, t, flags, (byte) (fillAlpha & 0xFF),
                    defaultColor, tileColor,
                    ccArg, chArg,
                    nc, outSeg);
            if (rc > 0) {
                MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outArgb, 0, nPix);
            }
            return rc;
        } catch (Throwable e) {
            logger.debug("Rust storeRasterizeTile failed: {}", e.toString());
            return -99;
        }
    }

    public static void storeClose(long handle) {
        if (!AVAILABLE || handle == 0L) return;
        try {
            MH_STORE_CLOSE.invokeExact(handle);
        } catch (Throwable ignored) {}
    }

    // ==================== Detect / OpenCV ====================

    public static boolean morphReconstructF32(float[] marker, float[] mask, int w, int h, boolean conn8) {
        if (!AVAILABLE || marker.length < w * h || mask.length < w * h) return false;
        int n = w * h;
        long planeBytes = align16((long) n * 4L);
        try (ScratchLease lease = SCRATCH.get().acquire(planeBytes * 2L)) {
            MemorySegment base = lease.seg;
            MemorySegment mkSeg = base.asSlice(0, planeBytes);
            MemorySegment msSeg = base.asSlice(planeBytes, planeBytes);
            MemorySegment.copy(marker, 0, mkSeg, ValueLayout.JAVA_FLOAT, 0, n);
            MemorySegment.copy(mask, 0, msSeg, ValueLayout.JAVA_FLOAT, 0, n);
            int rc = (int) MH_MORPH_RECONSTRUCT_F32.invokeExact(mkSeg, msSeg, (long) w, (long) h, conn8 ? 1 : 0);
            if (rc != 0) return false;
            MemorySegment.copy(mkSeg, ValueLayout.JAVA_FLOAT, 0, marker, 0, n);
            return true;
        } catch (Throwable t) {
            return false;
        }
    }

    public static boolean planarToInterleavedF32(float[][] planes, int nPixels, MemorySegment outNativeF32) {
        if (!AVAILABLE || planes.length == 0 || nPixels <= 0) return false;
        int nc = planes.length;
        long ptrsBytes = align16((long) nc * 8L);
        long planeBytes = align16((long) nPixels * 4L);
        long total = ptrsBytes + planeBytes * nc;
        try (ScratchLease lease = SCRATCH.get().acquire(total)) {
            MemorySegment base = lease.seg;
            MemorySegment ptrs = base.asSlice(0, ptrsBytes);
            MemorySegment all = base.asSlice(ptrsBytes, planeBytes * nc);
            for (int c = 0; c < nc; c++) {
                MemorySegment dst = all.asSlice((long) c * planeBytes, planeBytes);
                MemorySegment.copy(planes[c], 0, dst, ValueLayout.JAVA_FLOAT, 0, nPixels);
                ptrs.setAtIndex(ValueLayout.ADDRESS, c, dst);
            }
            int rc = (int) MH_PLANAR_TO_INTERLEAVED_F32.invokeExact(ptrs, (long) nc, (long) nPixels, outNativeF32);
            return rc == 0;
        } catch (Throwable t) {
            return false;
        }
    }
}
