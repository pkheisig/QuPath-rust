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
import java.lang.ref.Cleaner;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Java 25 Foreign Function &amp; Memory (Panama) bridge for direct off-heap Rust tile compositing
 * ({@code qupath_tiff_composite_tile}).
 * <p>
 * Binds optionally via {@link RustCore#bindOptionalSymbol(String, FunctionDescriptor)} so older native
 * builds degrade gracefully to the standard compositor path.
 */
public final class RustTiffTileBridge {

    private static final Logger logger = LoggerFactory.getLogger(RustTiffTileBridge.class);

    private static final MethodHandle MH_TIFF_COMPOSITE_TILE;

    // Reusable per-thread native scratch arena (capped at 16 MiB; larger one-shot outputs use a confined Arena)
    private static final long MAX_RETAINED_SCRATCH_BYTES = 16L * 1024L * 1024L;
    private static final Cleaner SCRATCH_CLEANER = Cleaner.create();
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
        private final AtomicReference<Arena> arenaRef = new AtomicReference<>();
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
                long alloc = Math.min(MAX_RETAINED_SCRATCH_BYTES, Math.max(aligned, 2L * 1024L * 1024L));
                Arena next = Arena.ofShared();
                arenaRef.set(next);
                seg = next.allocate(alloc, 64);
                retainedLease = new ScratchLease(seg, null);
                cap = alloc;
            }
            return retainedLease;
        }
    }

    static {
        MethodHandle mh = null;
        if (RustCore.isAvailable()) {
            try {
                var ADDR = ValueLayout.ADDRESS;
                var I32 = ValueLayout.JAVA_INT;
                var I64 = ValueLayout.JAVA_LONG;
                var F32 = ValueLayout.JAVA_FLOAT;
                mh = RustCore.bindOptionalSymbol(
                        "qupath_tiff_composite_tile",
                        FunctionDescriptor.of(
                                I32,
                                I64, I32, I32, I32, I32, I32, I32, I32,
                                ADDR, I32, ADDR, ADDR, ADDR,
                                I32, F32, I32, I32, ADDR));
            } catch (Throwable t) {
                logger.debug("Failed to bind qupath_tiff_composite_tile: {}", t.toString());
            }
        }
        MH_TIFF_COMPOSITE_TILE = mh;
    }

    private RustTiffTileBridge() {}

    public static boolean isAvailable() {
        return MH_TIFF_COMPOSITE_TILE != null;
    }

    private static long align16(long x) {
        return (x + 15L) & ~15L;
    }

    /**
     * Composite a pyramid level region {@code (level, x, y, w, h, z, t)} straight from Rust's off-heap
     * decoded tile plane cache into {@code outArgb[0..dstW*dstH]} ({@code 0xFFRRGGBB}).
     *
     * @return {@code true} on success, {@code false} if unavailable or native error occurred
     */
    public static boolean compositeTile(
            long handle,
            int level, int x, int y, int w, int h, int z, int t,
            int[] chIndices, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma,
            int dstW, int dstH,
            int[] outArgb) {
        if (MH_TIFF_COMPOSITE_TILE == null || handle == 0L || outArgb == null)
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

            int rc = (int) MH_TIFF_COMPOSITE_TILE.invokeExact(
                    handle, level, x, y, w, h, z, t,
                    idxArg, nSel, minArg, maxArg, colArg,
                    invert ? 1 : 0, gamma, dstW, dstH, outSeg);
            if (rc != 0)
                return false;
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, outArgb, 0, nPix);
            return true;
        } catch (Throwable e) {
            logger.debug("Rust tiffCompositeTile failed: {}", e.toString());
            return false;
        }
    }
}
