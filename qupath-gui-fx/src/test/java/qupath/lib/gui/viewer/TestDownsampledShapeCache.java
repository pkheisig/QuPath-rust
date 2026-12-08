/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.gui.viewer;

import org.junit.jupiter.api.Test;
import org.locationtech.jts.geom.Coordinate;
import org.locationtech.jts.geom.GeometryFactory;
import org.locationtech.jts.geom.LinearRing;
import org.locationtech.jts.geom.MultiPolygon;
import org.locationtech.jts.geom.Polygon;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.interfaces.ROI;

import java.awt.Rectangle;
import java.awt.Shape;
import java.awt.geom.PathIterator;
import java.awt.geom.Rectangle2D;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Benchmarks and verifies RDP simplification and per-ring clip culling in {@link DownsampledShapeCache}.
 */
class TestDownsampledShapeCache {

    private static ROI buildSyntheticMultiPolygon(int nRings, int vertsPerRing) {
        GeometryFactory gf = new GeometryFactory();
        Polygon[] polys = new Polygon[nRings];
        int gridCols = 20;
        double spacing = 500.0;
        double baseRadius = 180.0;
        for (int r = 0; r < nRings; r++) {
            double cx = (r % gridCols) * spacing + 250.0;
            double cy = (r / gridCols) * spacing + 250.0;
            Coordinate[] coords = new Coordinate[vertsPerRing + 1];
            for (int v = 0; v < vertsPerRing; v++) {
                double theta = (2.0 * Math.PI * v) / vertsPerRing;
                double rad = baseRadius + 12.0 * Math.sin(5.0 * theta) + 4.0 * Math.cos(13.0 * theta);
                coords[v] = new Coordinate(cx + rad * Math.cos(theta), cy + rad * Math.sin(theta));
            }
            coords[vertsPerRing] = coords[0];
            LinearRing shell = gf.createLinearRing(coords);
            polys[r] = gf.createPolygon(shell);
        }
        MultiPolygon mp = gf.createMultiPolygon(polys);
        return GeometryTools.geometryToROI(mp, ImagePlane.getDefaultPlane());
    }

    private static int countPathVertices(Shape shape) {
        PathIterator iter = shape.getPathIterator(null);
        double[] seg = new double[6];
        int count = 0;
        while (!iter.isDone()) {
            int type = iter.currentSegment(seg);
            if (type == PathIterator.SEG_MOVETO || type == PathIterator.SEG_LINETO) {
                count++;
            }
            iter.next();
        }
        return count;
    }

    private static int countPathRings(Shape shape) {
        PathIterator iter = shape.getPathIterator(null);
        double[] seg = new double[6];
        int rings = 0;
        while (!iter.isDone()) {
            if (iter.currentSegment(seg) == PathIterator.SEG_MOVETO) {
                rings++;
            }
            iter.next();
        }
        return rings;
    }

    @Test
    void testGiantMultiPolygonRdpSimplificationSpeedReductionBoundsAndClipCulling() {
        // Warm up JIT lightly on a tiny dummy polygon first so cold class-loading doesn't skew timing
        ROI warmupRoi = buildSyntheticMultiPolygon(8, 200);
        DownsampledShapeCache.getShapeForDownsample(warmupRoi, 16.0);
        DownsampledShapeCache.getShapeForDownsample(warmupRoi, 1.0, new Rectangle(0, 0, 500, 500));

        // 200 rings x 500 vertices = 100,000+ vertices
        ROI giantRoi = buildSyntheticMultiPolygon(200, 500);
        int origVertices = countPathVertices(giantRoi.getShape());
        assertTrue(origVertices >= 100_000, "Expected >= 100,000 source vertices, got " + origVertices);
        Rectangle2D origBounds = giantRoi.getShape().getBounds2D();
        int origWinding = giantRoi.getShape().getPathIterator(null).getWindingRule();

        // First paint at ds = 16.0 must complete in < 50 ms (typically ~5-15 ms)
        long t0 = System.nanoTime();
        Shape simplified16 = DownsampledShapeCache.getShapeForDownsample(giantRoi, 16.0);
        double firstPaintMs = (System.nanoTime() - t0) / 1e6;

        assertNotNull(simplified16);
        int verts16 = countPathVertices(simplified16);
        double reduction = (double) origVertices / Math.max(1, verts16);
        System.out.printf("DownsampledShapeCache 100k-vertex MultiPolygon: first paint at ds=16.0 took %.2f ms (%d -> %d vertices, %.1fx reduction)%n",
                firstPaintMs, origVertices, verts16, reduction);

        assertTrue(firstPaintMs < 50.0, "First paint at ds=16.0 took " + firstPaintMs + " ms (limit 50 ms)");
        assertTrue(reduction > 10.0, "Expected >10x vertex reduction at ds=16.0, got " + reduction + "x (" + origVertices + " -> " + verts16 + ")");
        assertEquals(origWinding, simplified16.getPathIterator(null).getWindingRule(), "Winding rule must be preserved");

        // Bounds preserved within ~1.5 * ds tolerance
        Rectangle2D simpBounds = simplified16.getBounds2D();
        double boundTol = 24.0;
        assertEquals(origBounds.getMinX(), simpBounds.getMinX(), boundTol, "minX drift");
        assertEquals(origBounds.getMinY(), simpBounds.getMinY(), boundTol, "minY drift");
        assertEquals(origBounds.getMaxX(), simpBounds.getMaxX(), boundTol, "maxX drift");
        assertEquals(origBounds.getMaxY(), simpBounds.getMaxY(), boundTol, "maxY drift");

        // ds = 2.0 must ALSO simplify now (minDownsample lowered from 4.0 -> 2.0)
        Shape simplified2 = DownsampledShapeCache.getShapeForDownsample(giantRoi, 2.0);
        int verts2 = countPathVertices(simplified2);
        assertTrue(verts2 < origVertices / 4, "ds=2.0 should simplify significantly, got " + verts2 + " vs " + origVertices);

        // Ring-indexed clip culling at ds = 1.0 around ring (0,0) only
        Rectangle smallClip = new Rectangle(50, 50, 400, 400);
        long tClip0 = System.nanoTime();
        Shape clipped1 = DownsampledShapeCache.getShapeForDownsample(giantRoi, 1.0, smallClip);
        double firstClipMs = (System.nanoTime() - tClip0) / 1e6;

        long tClip1 = System.nanoTime();
        Shape clipped1Warm = DownsampledShapeCache.getShapeForDownsample(giantRoi, 1.0, smallClip);
        double warmClipMs = (System.nanoTime() - tClip1) / 1e6;
        System.out.printf("DownsampledShapeCache clip culling at ds=1.0: cold=%.2f ms, warm=%.3f ms, rings=%d (of 200)%n",
                firstClipMs, warmClipMs, countPathRings(clipped1Warm));

        assertEquals(1, countPathRings(clipped1), "Small clip around first ring should retain only 1 ring");
        assertEquals(1, countPathRings(clipped1Warm));
        assertTrue(countPathVertices(clipped1Warm) <= 600, "Clipped vertices should be ~500, got " + countPathVertices(clipped1Warm));

        // Disjoint clip outside all rings returns empty shape
        Shape emptyClip = DownsampledShapeCache.getShapeForDownsample(giantRoi, 1.0, new Rectangle(-5000, -5000, 100, 100));
        assertEquals(0, countPathRings(emptyClip), "Disjoint clip should cull all rings");
    }
}
