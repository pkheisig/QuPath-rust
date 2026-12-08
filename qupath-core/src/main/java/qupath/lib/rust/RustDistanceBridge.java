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

import org.locationtech.jts.geom.CoordinateSequence;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.GeometryCollection;
import org.locationtech.jts.geom.LinearRing;
import org.locationtech.jts.geom.Polygon;
import org.locationtech.jts.geom.Polygonal;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.roi.interfaces.ROI;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * Java 25 Panama FFM bridge for parallel Rust R*-tree spatial distance and multi-ring polygon kernels
 * in {@code qupath-rust-core/src/distance.rs}.
 * <p>
 * Binds optional symbols via {@link RustCore#bindOptionalSymbol(String, FunctionDescriptor)} so older native
 * builds or {@code -Dqupath.rust=false} transparently fall back to pure Java/JTS.
 */
public final class RustDistanceBridge {

    private static final Logger logger = LoggerFactory.getLogger(RustDistanceBridge.class);

    private static final MethodHandle MH_DIST_TO_SEGMENTS;
    private static final MethodHandle MH_DIST_NEAREST_POINTS;
    private static final MethodHandle MH_FILTER_MULTIPOLYGON;
    private static final MethodHandle MH_ASSIGN_PARENTS_MULTIPOLYGON;

    private static final Map<ROI, PackedRings> ROI_RING_CACHE =
            Collections.synchronizedMap(new WeakHashMap<>());

    static {
        var ADDR = ValueLayout.ADDRESS;
        var I32 = ValueLayout.JAVA_INT;
        var I64 = ValueLayout.JAVA_LONG;
        var F64 = ValueLayout.JAVA_DOUBLE;

        MH_DIST_TO_SEGMENTS = RustCore.bindOptionalSymbol(
                "qupath_distance_to_segments_2d",
                FunctionDescriptor.of(I32, I64, ADDR, I64, ADDR, ADDR, ADDR, ADDR, ADDR, I64, F64, F64, I32, ADDR));

        MH_DIST_NEAREST_POINTS = RustCore.bindOptionalSymbol(
                "qupath_distance_nearest_points_2d",
                FunctionDescriptor.of(I32, I64, ADDR, I64, ADDR, F64, F64, I32, ADDR));

        MH_FILTER_MULTIPOLYGON = RustCore.bindOptionalSymbol(
                "qupath_filter_points_in_multipolygon",
                FunctionDescriptor.of(I32, I64, ADDR, I64, ADDR, ADDR, ADDR, ADDR, ADDR, I64, ADDR));

        MH_ASSIGN_PARENTS_MULTIPOLYGON = RustCore.bindOptionalSymbol(
                "qupath_assign_parents_multipolygon",
                FunctionDescriptor.of(I32, I64, ADDR, I64, I64, ADDR, ADDR, ADDR, ADDR, ADDR, I64, ADDR));
    }

    private RustDistanceBridge() {}

    public static boolean isAvailable() {
        return RustCore.isAvailable()
                && MH_DIST_TO_SEGMENTS != null
                && MH_DIST_NEAREST_POINTS != null
                && MH_FILTER_MULTIPOLYGON != null
                && MH_ASSIGN_PARENTS_MULTIPOLYGON != null;
    }

    public static boolean isDistanceToSegmentsAvailable() {
        return RustCore.isAvailable() && MH_DIST_TO_SEGMENTS != null;
    }

    public static boolean isNearestPointsAvailable() {
        return RustCore.isAvailable() && MH_DIST_NEAREST_POINTS != null;
    }

    public static boolean isFilterMultiPolygonAvailable() {
        return RustCore.isAvailable() && MH_FILTER_MULTIPOLYGON != null;
    }

    public static boolean isAssignParentsMultiPolygonAvailable() {
        return RustCore.isAvailable() && MH_ASSIGN_PARENTS_MULTIPOLYGON != null;
    }

    /**
     * Flat packed representation of one or more polygonal JTS geometries (exterior + interior hole rings).
     */
    public static final class PackedRings {
        public final int nRings;
        public final int[] ringOffsets;
        public final int[] ringLens;
        public final int[] ringPolyIds;
        public final byte[] ringIsHole;
        public final double[] ringVerts;
        public final double minX;
        public final double minY;
        public final double maxX;
        public final double maxY;

        public PackedRings(
                int nRings,
                int[] ringOffsets,
                int[] ringLens,
                int[] ringPolyIds,
                byte[] ringIsHole,
                double[] ringVerts,
                double minX,
                double minY,
                double maxX,
                double maxY) {
            this.nRings = nRings;
            this.ringOffsets = ringOffsets;
            this.ringLens = ringLens;
            this.ringPolyIds = ringPolyIds;
            this.ringIsHole = ringIsHole;
            this.ringVerts = ringVerts;
            this.minX = minX;
            this.minY = minY;
            this.maxX = maxX;
            this.maxY = maxY;
        }
    }

    /**
     * Flat packed representation of ordered candidate parent polygons (each possibly with holes / MultiPolygon).
     */
    public static final class PackedParentPolygons {
        public final int nParents;
        public final int nRings;
        public final int[] ringOffsets;
        public final int[] ringLens;
        public final int[] ringParentIds;
        public final int[] ringSubpolyIds;
        public final double[] ringVerts;

        public PackedParentPolygons(
                int nParents,
                int nRings,
                int[] ringOffsets,
                int[] ringLens,
                int[] ringParentIds,
                int[] ringSubpolyIds,
                double[] ringVerts) {
            this.nParents = nParents;
            this.nRings = nRings;
            this.ringOffsets = ringOffsets;
            this.ringLens = ringLens;
            this.ringParentIds = ringParentIds;
            this.ringSubpolyIds = ringSubpolyIds;
            this.ringVerts = ringVerts;
        }
    }

    /**
     * Return cached {@link PackedRings} for an immutable {@link ROI} and its polygonal JTS {@link Geometry},
     * or {@code null} if the geometry is empty or non-polygonal.
     */
    public static PackedRings getPackedRingsForROI(ROI roi, Geometry geom) {
        if (roi == null || geom == null || geom.isEmpty() || !(geom instanceof Polygonal))
            return null;
        PackedRings cached = ROI_RING_CACHE.get(roi);
        if (cached != null)
            return cached;
        PackedRings packed = packPolygonalGeometry(geom);
        if (packed != null) {
            ROI_RING_CACHE.put(roi, packed);
        }
        return packed;
    }

    /**
     * Pack a single polygonal JTS geometry (Polygon or MultiPolygon) into flat ring arrays.
     * Returns {@code null} if non-polygonal or empty.
     */
    public static PackedRings packPolygonalGeometry(Geometry geom) {
        if (geom == null || geom.isEmpty() || !(geom instanceof Polygonal))
            return null;
        return packPolygonalGeometries(List.of(geom));
    }

    /**
     * Pack a collection of polygonal JTS geometries (Polygons, MultiPolygons, or GeometryCollections of Polygons)
     * into flat ring arrays. Returns {@code null} if any non-polygonal component is encountered or if no valid rings exist.
     */
    public static PackedRings packPolygonalGeometries(Collection<? extends Geometry> geometries) {
        if (geometries == null || geometries.isEmpty())
            return null;
        RingBuilder builder = new RingBuilder();
        int[] nextPolyId = new int[] { 0 };
        for (Geometry g : geometries) {
            if (g == null || g.isEmpty())
                continue;
            if (!appendPolygonal(g, builder, nextPolyId))
                return null;
        }
        return builder.build();
    }

    /**
     * Pack an ordered list of candidate parent geometries (each polygonal) for batched parent assignment.
     * Returns {@code null} if any geometry is non-polygonal.
     */
    public static PackedParentPolygons packParentGeometries(List<? extends Geometry> parentGeometries) {
        if (parentGeometries == null || parentGeometries.isEmpty())
            return null;
        ParentRingBuilder builder = new ParentRingBuilder(parentGeometries.size());
        for (int pid = 0; pid < parentGeometries.size(); pid++) {
            Geometry g = parentGeometries.get(pid);
            if (g == null || g.isEmpty())
                continue;
            int[] nextSubpolyId = new int[] { 0 };
            if (!appendParentPolygonal(g, pid, builder, nextSubpolyId))
                return null;
        }
        return builder.build();
    }

    private static boolean appendPolygonal(Geometry g, RingBuilder builder, int[] nextPolyId) {
        if (g instanceof Polygon poly) {
            if (poly.isEmpty())
                return true;
            int polyId = nextPolyId[0]++;
            builder.addRing(poly.getExteriorRing(), polyId, (byte) 0);
            int nHoles = poly.getNumInteriorRing();
            for (int h = 0; h < nHoles; h++) {
                builder.addRing(poly.getInteriorRingN(h), polyId, (byte) 1);
            }
            return true;
        } else if (g instanceof GeometryCollection gc) {
            int n = gc.getNumGeometries();
            for (int i = 0; i < n; i++) {
                if (!appendPolygonal(gc.getGeometryN(i), builder, nextPolyId))
                    return false;
            }
            return true;
        }
        return false;
    }

    private static boolean appendParentPolygonal(
            Geometry g, int parentId, ParentRingBuilder builder, int[] nextSubpolyId) {
        if (g instanceof Polygon poly) {
            if (poly.isEmpty())
                return true;
            int subId = nextSubpolyId[0]++;
            builder.addRing(poly.getExteriorRing(), parentId, subId);
            int nHoles = poly.getNumInteriorRing();
            for (int h = 0; h < nHoles; h++) {
                builder.addRing(poly.getInteriorRingN(h), parentId, subId);
            }
            return true;
        } else if (g instanceof GeometryCollection gc) {
            int n = gc.getNumGeometries();
            for (int i = 0; i < n; i++) {
                if (!appendParentPolygonal(gc.getGeometryN(i), parentId, builder, nextSubpolyId))
                    return false;
            }
            return true;
        }
        return false;
    }

    /**
     * Compute exact 2D Euclidean (signed or unsigned) distances from {@code queryXY} points to {@code rings},
     * scaled by {@code (pixelWidth, pixelHeight)}.
     *
     * @return distance array of length {@code queryXY.length / 2}, or {@code null} if Rust is unavailable/failed.
     */
    public static double[] distanceToSegments2D(
            double[] queryXY,
            PackedRings rings,
            double pixelWidth,
            double pixelHeight,
            boolean signed) {
        if (!isDistanceToSegmentsAvailable() || queryXY == null || rings == null)
            return null;
        int nQueries = queryXY.length / 2;
        if (nQueries == 0)
            return new double[0];
        if (rings.nRings == 0 || rings.ringVerts.length == 0) {
            double[] nan = new double[nQueries];
            Arrays.fill(nan, Double.NaN);
            return nan;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, queryXY);
            MemorySegment offSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rings.ringOffsets);
            MemorySegment lenSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rings.ringLens);
            MemorySegment pidSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rings.ringPolyIds);
            MemorySegment holeSeg = arena.allocateFrom(ValueLayout.JAVA_BYTE, rings.ringIsHole);
            MemorySegment vertSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, rings.ringVerts);
            MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, nQueries);

            int rc = (int) MH_DIST_TO_SEGMENTS.invokeExact(
                    (long) nQueries,
                    qSeg,
                    (long) rings.nRings,
                    offSeg,
                    lenSeg,
                    pidSeg,
                    holeSeg,
                    vertSeg,
                    (long) rings.ringVerts.length,
                    pixelWidth,
                    pixelHeight,
                    signed ? 1 : 0,
                    outSeg);
            if (rc != 0)
                return null;
            double[] out = new double[nQueries];
            MemorySegment.copy(outSeg, ValueLayout.JAVA_DOUBLE, 0, out, 0, nQueries);
            return out;
        } catch (Throwable t) {
            logger.debug("Rust distanceToSegments2D failed, falling back to JTS: {}", t.toString());
            return null;
        }
    }

    /**
     * Compute exact 2D nearest-neighbor Euclidean distances from {@code queryXY} to {@code targetXY},
     * scaled by {@code (pixelWidth, pixelHeight)}.
     *
     * @param sameSet if {@code true}, skips matching index {@code targetIdx == queryIdx} (finds nearest other point)
     * @return distance array of length {@code queryXY.length / 2}, or {@code null} if Rust is unavailable/failed.
     */
    public static double[] distanceNearestPoints2D(
            double[] queryXY,
            double[] targetXY,
            double pixelWidth,
            double pixelHeight,
            boolean sameSet) {
        if (!isNearestPointsAvailable() || queryXY == null || targetXY == null)
            return null;
        int nQueries = queryXY.length / 2;
        if (nQueries == 0)
            return new double[0];
        int nTargets = targetXY.length / 2;
        if (nTargets == 0) {
            double[] nan = new double[nQueries];
            Arrays.fill(nan, Double.NaN);
            return nan;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, queryXY);
            MemorySegment tSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, targetXY);
            MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_DOUBLE, nQueries);

            int rc = (int) MH_DIST_NEAREST_POINTS.invokeExact(
                    (long) nQueries,
                    qSeg,
                    (long) nTargets,
                    tSeg,
                    pixelWidth,
                    pixelHeight,
                    sameSet ? 1 : 0,
                    outSeg);
            if (rc != 0)
                return null;
            double[] out = new double[nQueries];
            MemorySegment.copy(outSeg, ValueLayout.JAVA_DOUBLE, 0, out, 0, nQueries);
            return out;
        } catch (Throwable t) {
            logger.debug("Rust distanceNearestPoints2D failed, falling back to JTS: {}", t.toString());
            return null;
        }
    }

    /**
     * Test {@code queryXY} points in parallel against multi-ring polygon {@code rings}.
     *
     * @return byte array of length {@code queryXY.length / 2} ({@code 1} = inside or on boundary, {@code 0} = exterior),
     *         or {@code null} if Rust is unavailable/failed.
     */
    public static byte[] filterPointsInMultiPolygon(double[] queryXY, PackedRings rings) {
        if (!isFilterMultiPolygonAvailable() || queryXY == null || rings == null)
            return null;
        int nQueries = queryXY.length / 2;
        if (nQueries == 0)
            return new byte[0];
        if (rings.nRings == 0 || rings.ringVerts.length == 0)
            return new byte[nQueries];
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, queryXY);
            MemorySegment offSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rings.ringOffsets);
            MemorySegment lenSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rings.ringLens);
            MemorySegment pidSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rings.ringPolyIds);
            MemorySegment holeSeg = arena.allocateFrom(ValueLayout.JAVA_BYTE, rings.ringIsHole);
            MemorySegment vertSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, rings.ringVerts);
            MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_BYTE, nQueries);

            int rc = (int) MH_FILTER_MULTIPOLYGON.invokeExact(
                    (long) nQueries,
                    qSeg,
                    (long) rings.nRings,
                    offSeg,
                    lenSeg,
                    pidSeg,
                    holeSeg,
                    vertSeg,
                    (long) rings.ringVerts.length,
                    outSeg);
            if (rc != 0)
                return null;
            byte[] out = new byte[nQueries];
            MemorySegment.copy(outSeg, ValueLayout.JAVA_BYTE, 0, out, 0, nQueries);
            return out;
        } catch (Throwable t) {
            logger.debug("Rust filterPointsInMultiPolygon failed, falling back to JTS: {}", t.toString());
            return null;
        }
    }

    /**
     * Assign each query point in {@code queryXY} to the lowest-index containing parent polygon
     * in {@code parents} (already sorted by QuPath {@code HIERARCHY_COMPARATOR}), or {@code -1} if none.
     *
     * @return int array of length {@code queryXY.length / 2}, or {@code null} if Rust is unavailable/failed.
     */
    public static int[] assignParentsMultiPolygon(double[] queryXY, PackedParentPolygons parents) {
        if (!isAssignParentsMultiPolygonAvailable() || queryXY == null || parents == null)
            return null;
        int nQueries = queryXY.length / 2;
        if (nQueries == 0)
            return new int[0];
        if (parents.nParents == 0 || parents.nRings == 0 || parents.ringVerts.length == 0) {
            int[] none = new int[nQueries];
            Arrays.fill(none, -1);
            return none;
        }
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment qSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, queryXY);
            MemorySegment offSeg = arena.allocateFrom(ValueLayout.JAVA_INT, parents.ringOffsets);
            MemorySegment lenSeg = arena.allocateFrom(ValueLayout.JAVA_INT, parents.ringLens);
            MemorySegment pidSeg = arena.allocateFrom(ValueLayout.JAVA_INT, parents.ringParentIds);
            MemorySegment subSeg = arena.allocateFrom(ValueLayout.JAVA_INT, parents.ringSubpolyIds);
            MemorySegment vertSeg = arena.allocateFrom(ValueLayout.JAVA_DOUBLE, parents.ringVerts);
            MemorySegment outSeg = arena.allocate(ValueLayout.JAVA_INT, nQueries);

            int rc = (int) MH_ASSIGN_PARENTS_MULTIPOLYGON.invokeExact(
                    (long) nQueries,
                    qSeg,
                    (long) parents.nParents,
                    (long) parents.nRings,
                    offSeg,
                    lenSeg,
                    pidSeg,
                    subSeg,
                    vertSeg,
                    (long) parents.ringVerts.length,
                    outSeg);
            if (rc != 0)
                return null;
            int[] out = new int[nQueries];
            MemorySegment.copy(outSeg, ValueLayout.JAVA_INT, 0, out, 0, nQueries);
            return out;
        } catch (Throwable t) {
            logger.debug("Rust assignParentsMultiPolygon failed, falling back to JTS: {}", t.toString());
            return null;
        }
    }

    private static final class RingBuilder {
        private int nRings = 0;
        private int[] offsets = new int[16];
        private int[] lens = new int[16];
        private int[] polyIds = new int[16];
        private byte[] isHole = new byte[16];
        private double[] verts = new double[256];
        private int vertLen = 0;
        private double minX = Double.POSITIVE_INFINITY;
        private double minY = Double.POSITIVE_INFINITY;
        private double maxX = Double.NEGATIVE_INFINITY;
        private double maxY = Double.NEGATIVE_INFINITY;

        void addRing(LinearRing ring, int polyId, byte holeFlag) {
            if (ring == null || ring.isEmpty())
                return;
            CoordinateSequence seq = ring.getCoordinateSequence();
            int n = seq.size();
            if (n >= 2 && seq.getX(0) == seq.getX(n - 1) && seq.getY(0) == seq.getY(n - 1)) {
                n--;
            }
            if (n < 3)
                return;
            if (nRings == offsets.length) {
                int newCap = offsets.length * 2;
                offsets = Arrays.copyOf(offsets, newCap);
                lens = Arrays.copyOf(lens, newCap);
                polyIds = Arrays.copyOf(polyIds, newCap);
                isHole = Arrays.copyOf(isHole, newCap);
            }
            int needed = vertLen + n * 2;
            if (needed > verts.length) {
                verts = Arrays.copyOf(verts, Math.max(needed, verts.length * 2));
            }
            offsets[nRings] = vertLen;
            lens[nRings] = n * 2;
            polyIds[nRings] = polyId;
            isHole[nRings] = holeFlag;
            nRings++;
            for (int i = 0; i < n; i++) {
                double x = seq.getX(i);
                double y = seq.getY(i);
                verts[vertLen++] = x;
                verts[vertLen++] = y;
                if (x < minX) minX = x;
                if (x > maxX) maxX = x;
                if (y < minY) minY = y;
                if (y > maxY) maxY = y;
            }
        }

        PackedRings build() {
            if (nRings == 0)
                return null;
            return new PackedRings(
                    nRings,
                    Arrays.copyOf(offsets, nRings),
                    Arrays.copyOf(lens, nRings),
                    Arrays.copyOf(polyIds, nRings),
                    Arrays.copyOf(isHole, nRings),
                    Arrays.copyOf(verts, vertLen),
                    minX, minY, maxX, maxY);
        }
    }

    private static final class ParentRingBuilder {
        private final int nParents;
        private int nRings = 0;
        private int[] offsets = new int[16];
        private int[] lens = new int[16];
        private int[] parentIds = new int[16];
        private int[] subpolyIds = new int[16];
        private double[] verts = new double[256];
        private int vertLen = 0;

        ParentRingBuilder(int nParents) {
            this.nParents = nParents;
        }

        void addRing(LinearRing ring, int parentId, int subpolyId) {
            if (ring == null || ring.isEmpty())
                return;
            CoordinateSequence seq = ring.getCoordinateSequence();
            int n = seq.size();
            if (n >= 2 && seq.getX(0) == seq.getX(n - 1) && seq.getY(0) == seq.getY(n - 1)) {
                n--;
            }
            if (n < 3)
                return;
            if (nRings == offsets.length) {
                int newCap = offsets.length * 2;
                offsets = Arrays.copyOf(offsets, newCap);
                lens = Arrays.copyOf(lens, newCap);
                parentIds = Arrays.copyOf(parentIds, newCap);
                subpolyIds = Arrays.copyOf(subpolyIds, newCap);
            }
            int needed = vertLen + n * 2;
            if (needed > verts.length) {
                verts = Arrays.copyOf(verts, Math.max(needed, verts.length * 2));
            }
            offsets[nRings] = vertLen;
            lens[nRings] = n * 2;
            parentIds[nRings] = parentId;
            subpolyIds[nRings] = subpolyId;
            nRings++;
            for (int i = 0; i < n; i++) {
                verts[vertLen++] = seq.getX(i);
                verts[vertLen++] = seq.getY(i);
            }
        }

        PackedParentPolygons build() {
            if (nRings == 0)
                return null;
            return new PackedParentPolygons(
                    nParents,
                    nRings,
                    Arrays.copyOf(offsets, nRings),
                    Arrays.copyOf(lens, nRings),
                    Arrays.copyOf(parentIds, nRings),
                    Arrays.copyOf(subpolyIds, nRings),
                    Arrays.copyOf(verts, vertLen));
        }
    }
}
