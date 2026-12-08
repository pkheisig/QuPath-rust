/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.analysis;

import org.junit.jupiter.api.Test;
import org.locationtech.jts.algorithm.locate.IndexedPointInAreaLocator;
import org.locationtech.jts.geom.Coordinate;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.Location;
import org.locationtech.jts.geom.prep.PreparedGeometry;
import org.locationtech.jts.geom.prep.PreparedGeometryFactory;
import qupath.lib.lazy.interfaces.LazyValue;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.RoiTools;
import qupath.lib.roi.interfaces.ROI;
import qupath.lib.rust.RustDistanceBridge;

import java.text.NumberFormat;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Locale;
import java.util.Random;
import java.util.Set;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Exact-parity unit tests for Speedster 5 optimizations:
 * <ul>
 *   <li>Batched {@link PathObjectHierarchy#insertPathObjects} on nested annotations with holes</li>
 *   <li>Rust R*-tree {@link DistanceTools} (signed/unsigned annotation &amp; centroid distances)</li>
 *   <li>Fast {@code ValueFormatter} vs {@link java.text.DecimalFormat} exact parity</li>
 *   <li>{@code GeometryROI} filtering in {@link PathObjectHierarchy#getAllDetectionsForROI} and
 *       {@link PathObjectTools#filterByROICovers}</li>
 * </ul>
 */
public class TestSpatialAndDistanceSpeedups {

    private static ROI createComplexMultiPolygonWithHoles(ImagePlane plane) {
        // Outer square [0, 400] x [0, 400] with two holes: [60, 140] x [60, 140] and [220, 320] x [220, 320]
        ROI outer = ROIs.createRectangleROI(0, 0, 400, 400, plane);
        ROI hole1 = ROIs.createRectangleROI(60, 60, 80, 80, plane);
        ROI hole2 = ROIs.createRectangleROI(220, 220, 100, 100, plane);
        ROI withHoles = RoiTools.subtract(outer, hole1, hole2);
        // Add a second disjoint island [500, 620] x [50, 200] to form a MultiPolygon GeometryROI
        ROI island = ROIs.createRectangleROI(500, 50, 120, 150, plane);
        return RoiTools.union(withHoles, island);
    }

    @Test
    void testInsertPathObjectsBulkParityNestedWithHoles() {
        ImagePlane p0 = ImagePlane.getDefaultPlane();
        ImagePlane p1 = ImagePlane.getPlane(1, 0);

        ROI outerWithHole = RoiTools.subtract(
                ROIs.createRectangleROI(0, 0, 300, 300, p0),
                ROIs.createRectangleROI(100, 100, 100, 100, p0));
        ROI innerNested = ROIs.createRectangleROI(10, 10, 70, 70, p0);
        ROI island = ROIs.createRectangleROI(350, 50, 80, 80, p0);
        ROI z1Ann = ROIs.createRectangleROI(0, 0, 300, 300, p1);

        PathObjectHierarchy hBulk = new PathObjectHierarchy();
        PathObjectHierarchy hSeq = new PathObjectHierarchy();

        for (PathObjectHierarchy h : List.of(hBulk, hSeq)) {
            PathObject aOuter = PathObjects.createAnnotationObject(outerWithHole);
            aOuter.setName("outer");
            PathObject aInner = PathObjects.createAnnotationObject(innerNested);
            aInner.setName("inner");
            PathObject aIsland = PathObjects.createAnnotationObject(island);
            aIsland.setName("island");
            PathObject aZ1 = PathObjects.createAnnotationObject(z1Ann);
            aZ1.setName("z1");
            h.addObjects(List.of(aOuter, aInner, aIsland, aZ1));
            h.resolveHierarchy();
        }

        // Generate 260 detections covering every region: inner nested, outer ring, hole, island, outside, z=1
        Random rng = new Random(42);
        List<PathObject> bulkDets = new ArrayList<>();
        List<PathObject> seqDets = new ArrayList<>();
        for (int i = 0; i < 240; i++) {
            double cx = -30 + rng.nextDouble() * 500;
            double cy = -30 + rng.nextDouble() * 380;
            ImagePlane plane = (i % 6 == 0) ? p1 : p0;
            ROI r = ROIs.createEllipseROI(cx - 3, cy - 3, 6, 6, plane);
            PathObject d1 = PathObjects.createDetectionObject(r);
            d1.setName("det-" + i);
            PathObject d2 = PathObjects.createDetectionObject(r);
            d2.setName("det-" + i);
            bulkDets.add(d1);
            seqDets.add(d2);
        }
        // Explicit edge & hole-center probes
        double[][] probes = {
                {45, 45},   // inside inner nested
                {150, 150}, // inside hole -> root
                {250, 250}, // inside outer ring
                {390, 90},  // inside island
                {0, 150},   // on outer left boundary
                {300, 150}, // on outer right boundary
                {-20, -20}, // outside everything -> root
        };
        for (int i = 0; i < probes.length; i++) {
            ROI r = ROIs.createEllipseROI(probes[i][0] - 2, probes[i][1] - 2, 4, 4, p0);
            PathObject d1 = PathObjects.createDetectionObject(r);
            d1.setName("probe-" + i);
            PathObject d2 = PathObjects.createDetectionObject(r);
            d2.setName("probe-" + i);
            bulkDets.add(d1);
            seqDets.add(d2);
        }

        AtomicInteger bulkEvents = new AtomicInteger(0);
        hBulk.addListener(e -> bulkEvents.incrementAndGet());

        assertTrue(hBulk.insertPathObjects(bulkDets));
        assertEquals(1, bulkEvents.get(), "Bulk insertPathObjects must fire a single hierarchy change event");

        for (PathObject d : seqDets) {
            hSeq.insertPathObject(d, false);
        }

        for (int i = 0; i < bulkDets.size(); i++) {
            PathObject bp = bulkDets.get(i).getParent();
            PathObject sp = seqDets.get(i).getParent();
            assertNotNull(bp, "Bulk parent must not be null for " + bulkDets.get(i).getName());
            assertNotNull(sp, "Seq parent must not be null for " + seqDets.get(i).getName());
            String bName = bp.isRootObject() ? "<root>" : bp.getName();
            String sName = sp.isRootObject() ? "<root>" : sp.getName();
            assertEquals(sName, bName, "Parent mismatch at index " + i + " (" + bulkDets.get(i).getName() + ")");
        }
    }

    @Test
    void testDetectionToAnnotationDistancesSignedAndUnsignedParity() {
        ImagePlane p0 = ImagePlane.getDefaultPlane();
        ImagePlane p1 = ImagePlane.getPlane(1, 0);

        ROI complexROI = createComplexMultiPolygonWithHoles(p0);
        PathObject ann0 = PathObjects.createAnnotationObject(complexROI, PathClass.StandardPathClasses.TUMOR);
        // No annotation on p1 -> detections on p1 must stay NaN (no measurement added)

        Random rng = new Random(123);
        List<PathObject> dets = new ArrayList<>();
        for (int i = 0; i < 200; i++) {
            double cx = -50 + rng.nextDouble() * 750;
            double cy = -50 + rng.nextDouble() * 500;
            ImagePlane plane = (i % 10 == 0) ? p1 : p0;
            dets.add(PathObjects.createDetectionObject(
                    ROIs.createEllipseROI(cx - 4, cy - 4, 8, 8, plane)));
        }
        // Add specific interior, hole, boundary, and exterior points
        double[][] specials = {
                {100, 100}, // center of hole1
                {270, 270}, // center of hole2
                {20, 200},  // inside outer ring
                {550, 120}, // inside disjoint island
                {0, 200},   // on exterior boundary
                {60, 100},  // on hole boundary
                {-30, 100}, // exterior
        };
        for (double[] s : specials) {
            dets.add(PathObjects.createDetectionObject(
                    ROIs.createEllipseROI(s[0] - 2, s[1] - 2, 4, 4, p0)));
        }

        List<PathObject> targets = List.of(ann0);

        double[][] scales = { {1.0, 1.0}, {0.5, 1.25} };
        boolean[] signedModes = { false, true };
        for (double[] scale : scales) {
            for (boolean signed : signedModes) {
                String mRust = "rust_" + scale[0] + "_" + scale[1] + "_" + signed;
                String mJava = "java_" + scale[0] + "_" + scale[1] + "_" + signed;
                DistanceTools.centroidToBoundsDistance2D(dets, targets, scale[0], scale[1], mRust, signed);
                DistanceTools.centroidToBoundsDistance2DJava(dets, targets, scale[0], scale[1], mJava, signed);

                for (int i = 0; i < dets.size(); i++) {
                    double vRust = dets.get(i).getMeasurementList().get(mRust);
                    double vJava = dets.get(i).getMeasurementList().get(mJava);
                    if (Double.isNaN(vJava)) {
                        assertTrue(Double.isNaN(vRust), "Expected NaN at detection " + i);
                    } else {
                        assertEquals(vJava, vRust, 1e-6,
                                "Distance mismatch for " + mRust + " at detection " + i);
                    }
                }
            }
        }
    }

    @Test
    void testDetectionCentroidDistancesAndSelfExclusionParity() {
        ImagePlane p0 = ImagePlane.getDefaultPlane();
        ImagePlane p1 = ImagePlane.getPlane(1, 0);
        Random rng = new Random(77);

        List<PathObject> tumor = new ArrayList<>();
        List<PathObject> stroma = new ArrayList<>();
        for (int i = 0; i < 120; i++) {
            double x = rng.nextInt(500);
            double y = rng.nextInt(500);
            ImagePlane pl = (i % 5 == 0) ? p1 : p0;
            tumor.add(PathObjects.createDetectionObject(
                    ROIs.createRectangleROI(x - 3, y - 3, 6, 6, pl), PathClass.StandardPathClasses.TUMOR));
        }
        for (int i = 0; i < 90; i++) {
            double x = rng.nextInt(500);
            double y = rng.nextInt(500);
            ImagePlane pl = (i % 5 == 0) ? p1 : p0;
            stroma.add(PathObjects.createDetectionObject(
                    ROIs.createRectangleROI(x - 3, y - 3, 6, 6, pl), PathClass.StandardPathClasses.STROMA));
        }

        List<PathObject> all = new ArrayList<>(tumor.size() + stroma.size());
        all.addAll(tumor);
        all.addAll(stroma);

        double pw = 0.325;
        double ph = 0.65;

        // Cross-class + self-class distance to Tumor (matches JTS DistanceTools within 1 PrecisionModel(100) quantum on .xx5 ties)
        DistanceTools.centroidToCentroidDistance2D(all, tumor, pw, ph, "rust_to_tumor");
        DistanceTools.centroidToCentroidDistance2DJava(all, tumor, pw, ph, "java_to_tumor");
        for (int i = 0; i < all.size(); i++) {
            double vr = all.get(i).getMeasurementList().get("rust_to_tumor");
            double vj = all.get(i).getMeasurementList().get("java_to_tumor");
            assertEquals(vj, vr, 0.015, "Centroid distance mismatch at " + i);
        }

        // Exact (< 1e-6) parity when pixel calibration has no JTS PrecisionModel(100) half-cent tie flip
        DistanceTools.centroidToCentroidDistance2D(all, tumor, 1.0, 1.0, "rust_to_tumor_1x");
        DistanceTools.centroidToCentroidDistance2DJava(all, tumor, 1.0, 1.0, "java_to_tumor_1x");
        for (int i = 0; i < all.size(); i++) {
            double vr = all.get(i).getMeasurementList().get("rust_to_tumor_1x");
            double vj = all.get(i).getMeasurementList().get("java_to_tumor_1x");
            assertEquals(vj, vr, 1e-6, "Exact 1x centroid distance mismatch at " + i);
        }

        // Also test RustDistanceBridge.distanceNearestPoints2D with sameSet=true (nearest OTHER cell)
        if (RustDistanceBridge.isNearestPointsAvailable()) {
            int n = 40;
            double[] pts = new double[n * 2];
            for (int i = 0; i < n; i++) {
                pts[i * 2] = rng.nextDouble() * 200.0;
                pts[i * 2 + 1] = rng.nextDouble() * 200.0;
            }
            double[] rustNearestOther = RustDistanceBridge.distanceNearestPoints2D(pts, pts, pw, ph, true);
            assertNotNull(rustNearestOther);
            assertEquals(n, rustNearestOther.length);
            for (int i = 0; i < n; i++) {
                double best = Double.POSITIVE_INFINITY;
                for (int j = 0; j < n; j++) {
                    if (i == j) continue;
                    double dx = (pts[i * 2] - pts[j * 2]) * pw;
                    double dy = (pts[i * 2 + 1] - pts[j * 2 + 1]) * ph;
                    double d = Math.hypot(dx, dy);
                    if (d < best) best = d;
                }
                assertEquals(best, rustNearestOther[i], 1e-12, "Nearest-other mismatch at " + i);
            }
        }
    }

    @Test
    void testValueFormatterExactDecimalFormatParity() {
        Locale prev = Locale.getDefault(Locale.Category.FORMAT);
        LazyValue<Number, Number> lazyVal = LazyValue.createNumeric("v", "", n -> n);
        try {
            double[] edgeCases = {
                    0.0, -0.0, 1e-9, -1e-9, 1e-5, -1e-5,
                    0.5, 1.5, 2.5, 3.5, -0.5, -1.5, -2.5,
                    5.245, -5.245, 2.55, -2.55, 1.005, 1.015, 1.025,
                    0.99999, -0.99999, 9.9999, -9.9999, 999.999, 1000.001,
                    123456.789, -123456.789, 1e12, 1e15, -1e15,
                    Double.NaN, Double.POSITIVE_INFINITY, Double.NEGATIVE_INFINITY
            };
            Random rng = new Random(99);
            double[] values = new double[edgeCases.length + 150];
            System.arraycopy(edgeCases, 0, values, 0, edgeCases.length);
            for (int i = edgeCases.length; i < values.length; i++) {
                double sign = rng.nextBoolean() ? 1.0 : -1.0;
                double mag = Math.pow(10.0, rng.nextDouble() * 8.0 - 4.0);
                values[i] = sign * mag * rng.nextDouble();
            }

            int[] dps = { -4, -3, -2, -1, 0, 1, 2, 3, 4, 6, LazyValue.DEFAULT_DECIMAL_PLACES, Integer.MAX_VALUE };

            for (Locale locale : List.of(Locale.US, Locale.FRANCE, Locale.CHINESE)) {
                Locale.setDefault(Locale.Category.FORMAT, locale);
                for (int dp : dps) {
                    for (double v : values) {
                        String actual = lazyVal.getStringValue(v, dp);
                        String expected = referenceFormat(v, dp, locale);
                        assertEquals(expected, actual,
                                "Mismatch for locale=" + locale + ", dp=" + dp + ", val=" + v);
                    }
                }
            }
        } finally {
            Locale.setDefault(Locale.Category.FORMAT, prev);
        }
    }

    private static String referenceFormat(double val, int decimalPlaces, Locale locale) {
        if (Double.isNaN(val))
            return "NaN";
        if (decimalPlaces == 0)
            return Long.toString(Math.round(val));
        if (decimalPlaces == Integer.MAX_VALUE)
            return Double.toString(val);
        NumberFormat nf = NumberFormat.getInstance(locale);
        nf.setGroupingUsed(false);
        if (decimalPlaces == LazyValue.DEFAULT_DECIMAL_PLACES) {
            double absVal = Math.abs(val);
            int dp = absVal > 1000 ? 1 : absVal > 10 ? 2 : absVal > 1 ? 3 : 4;
            nf.setMaximumFractionDigits(dp);
            return nf.format(val);
        } else if (decimalPlaces < 0) {
            nf.setMaximumFractionDigits(-decimalPlaces);
            return nf.format(val);
        } else {
            nf.setMinimumFractionDigits(decimalPlaces);
            nf.setMaximumFractionDigits(decimalPlaces);
            return nf.format(val);
        }
    }

    @Test
    void testGeometryRoiFilteringAndFilterByROICoversParity() {
        ImagePlane p0 = ImagePlane.getDefaultPlane();
        ROI complexROI = createComplexMultiPolygonWithHoles(p0);
        Geometry geom = complexROI.getGeometry();
        IndexedPointInAreaLocator locator = new IndexedPointInAreaLocator(geom);
        PreparedGeometry prepared = PreparedGeometryFactory.prepare(geom);

        Random rng = new Random(31415);
        List<PathObject> dets = new ArrayList<>();
        // 250 random detections across the entire bounding box and outside
        for (int i = 0; i < 250; i++) {
            double x = -30 + rng.nextDouble() * 680;
            double y = -30 + rng.nextDouble() * 460;
            double rad = 3.0 + rng.nextDouble() * 12.0;
            ROI r = (i % 2 == 0)
                    ? ROIs.createRectangleROI(x - rad, y - rad, rad * 2, rad * 2, p0)
                    : ROIs.createEllipseROI(x - rad, y - rad, rad * 2, rad * 2, p0);
            dets.add(PathObjects.createDetectionObject(r));
        }
        // Add boundary-straddling detections on outer edges and hole edges
        double[][] boundaryCenters = {
                {0, 200}, {400, 200}, {200, 0}, {200, 400},
                {60, 100}, {140, 100}, {220, 270}, {320, 270},
                {500, 120}, {620, 120}, {100, 100}, {270, 270}
        };
        for (double[] bc : boundaryCenters) {
            dets.add(PathObjects.createDetectionObject(
                    ROIs.createRectangleROI(bc[0] - 5, bc[1] - 5, 10, 10, p0)));
            dets.add(PathObjects.createDetectionObject(
                    ROIs.createEllipseROI(bc[0] - 5, bc[1] - 5, 10, 10, p0)));
        }

        // 1. Verify PathObjectHierarchy.getAllDetectionsForROI(GeometryROI) matches JTS centroid location
        PathObjectHierarchy hierarchy = new PathObjectHierarchy();
        hierarchy.addObjects(dets);
        Set<PathObject> actualHierarchy = new HashSet<>(hierarchy.getAllDetectionsForROI(complexROI));
        Set<PathObject> expectedHierarchy = new HashSet<>();
        for (PathObject d : dets) {
            ROI r = d.getROI();
            if (locator.locate(new Coordinate(r.getCentroidX(), r.getCentroidY())) != Location.EXTERIOR) {
                expectedHierarchy.add(d);
            }
        }
        assertEquals(expectedHierarchy, actualHierarchy,
                "getAllDetectionsForROI(GeometryROI) must match JTS IndexedPointInAreaLocator 100%");

        // 2. Verify PathObjectTools.filterByROICovers(GeometryROI, dets) matches JTS PreparedGeometry.covers 100%
        List<PathObject> actualCovers = new ArrayList<>(PathObjectTools.filterByROICovers(complexROI, dets));
        List<PathObject> expectedCovers = new ArrayList<>();
        for (PathObject d : dets) {
            if (prepared.covers(d.getROI().getGeometry())) {
                expectedCovers.add(d);
            }
        }
        assertEquals(expectedCovers, actualCovers,
                "filterByROICovers(GeometryROI) must match JTS PreparedGeometry.covers 100% (including order)");
    }
}
