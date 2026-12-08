/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 */

package qupath.lib.roi;

import org.junit.jupiter.api.Test;
import qupath.lib.regions.ImagePlane;

import java.awt.Shape;
import java.awt.geom.Path2D;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies exact numerical parity between the fast Shoelace simple-polygon path in
 * {@link ClosedShapeStatistics} and the reference {@link java.awt.geom.Area} path,
 * plus benchmarks 100,000 x 32-vertex {@link PolygonROI}s.
 */
class TestClosedShapeStatisticsParity {

    private static final double TOL = 1e-5;

    private static void assertMatchesReferenceArea(
            String label, float[] xs, float[] ys, double pixelWidth, double pixelHeight) {
        Vertices vertices = VerticesFactory.createVertices(xs, ys, true);
        ClosedShapeStatistics fast = new ClosedShapeStatistics(vertices, pixelWidth, pixelHeight);

        Path2D path = new Path2D.Float();
        if (xs.length > 0) {
            path.moveTo(xs[0], ys[0]);
            for (int i = 1; i < xs.length; i++) {
                path.lineTo(xs[i], ys[i]);
            }
            path.closePath();
        }
        @SuppressWarnings("deprecation")
        ClosedShapeStatistics ref = new ClosedShapeStatistics((Shape) path, pixelWidth, pixelHeight);

        double areaTol = Math.max(TOL, Math.abs(ref.getArea()) * 1e-6);
        double perimTol = Math.max(TOL, Math.abs(ref.getPerimeter()) * 1e-6);
        double coordTol = Math.max(TOL, Math.max(Math.abs(ref.getCentroidX()), Math.abs(ref.getCentroidY())) * 1e-5);

        assertEquals(ref.getArea(), fast.getArea(), areaTol, label + " area mismatch");
        if (Double.isNaN(ref.getPerimeter())) {
            assertTrue(Double.isNaN(fast.getPerimeter()), label + " expected NaN perimeter");
        } else {
            assertEquals(ref.getPerimeter(), fast.getPerimeter(), perimTol, label + " perimeter mismatch");
        }
        assertEquals(ref.getCentroidX(), fast.getCentroidX(), coordTol, label + " centroidX mismatch");
        assertEquals(ref.getCentroidY(), fast.getCentroidY(), coordTol, label + " centroidY mismatch");
        assertEquals(ref.getBoundsX(), fast.getBoundsX(), TOL, label + " boundsX mismatch");
        assertEquals(ref.getBoundsY(), fast.getBoundsY(), TOL, label + " boundsY mismatch");
        assertEquals(ref.getBoundsWidth(), fast.getBoundsWidth(), TOL, label + " boundsWidth mismatch");
        assertEquals(ref.getBoundsHeight(), fast.getBoundsHeight(), TOL, label + " boundsHeight mismatch");
    }

    @Test
    void testConvexPolygons() {
        // Triangle (CCW and CW)
        assertMatchesReferenceArea("triangle-ccw",
                new float[]{10f, 50f, 25f},
                new float[]{10f, 15f, 60f}, 1.0, 1.0);
        assertMatchesReferenceArea("triangle-cw",
                new float[]{10f, 25f, 50f},
                new float[]{10f, 60f, 15f}, 1.0, 1.0);

        // Rectangle with repeated closing vertex and collinear midpoint
        assertMatchesReferenceArea("rect-closing-dup",
                new float[]{100f, 150f, 200f, 200f, 100f, 100f},
                new float[]{200f, 200f, 200f, 280f, 280f, 200f}, 1.0, 1.0);

        // Large-offset WSI coordinates (e.g. LN V2 at ~50,000 px)
        assertMatchesReferenceArea("wsi-offset-octagon",
                new float[]{50000f, 50008f, 50014f, 50014f, 50008f, 50000f, 49994f, 49994f},
                new float[]{60000f, 60000f, 60006f, 60014f, 60020f, 60020f, 60014f, 60006f}, 1.0, 1.0);
    }

    @Test
    void testConcaveSimplePolygons() {
        // L-shape
        assertMatchesReferenceArea("concave-L",
                new float[]{0f, 40f, 40f, 15f, 15f, 0f},
                new float[]{0f, 0f, 15f, 15f, 50f, 50f}, 1.0, 1.0);

        // Non-convex kidney / crescent shape
        assertMatchesReferenceArea("concave-crescent",
                new float[]{10f, 30f, 45f, 35f, 25f, 22f, 28f, 15f, 5f},
                new float[]{10f, 5f, 25f, 45f, 40f, 28f, 18f, 25f, 30f}, 1.0, 1.0);

        // Star-shaped simple polygon (16 vertices alternating radius)
        int n = 16;
        float[] sx = new float[n];
        float[] sy = new float[n];
        for (int i = 0; i < n; i++) {
            double ang = 2.0 * Math.PI * i / n;
            double r = (i % 2 == 0) ? 30.0 : 12.0;
            sx[i] = (float) (500.0 + r * Math.cos(ang));
            sy[i] = (float) (700.0 + r * Math.sin(ang));
        }
        assertMatchesReferenceArea("concave-star-16", sx, sy, 1.0, 1.0);
    }

    @Test
    void testStarDist32VertexPolygonsAndScaledPixels() {
        Random rng = new Random(42L);
        for (int s = 0; s < 100; s++) {
            int n = 32;
            float[] xs = new float[n];
            float[] ys = new float[n];
            double cx = 1000.0 + rng.nextDouble() * 40000.0;
            double cy = 1000.0 + rng.nextDouble() * 40000.0;
            double baseR = 5.0 + rng.nextDouble() * 15.0;
            double phase = rng.nextDouble() * Math.PI * 2.0;
            for (int i = 0; i < n; i++) {
                double ang = 2.0 * Math.PI * i / n;
                // Smooth radial modulation -> mix of convex and slightly concave cell polygons
                double r = baseR * (1.0 + 0.18 * Math.sin(2 * ang + phase) + 0.10 * Math.cos(3 * ang - phase));
                xs[i] = (float) (cx + r * Math.cos(ang));
                ys[i] = (float) (cy + r * Math.sin(ang));
            }
            assertMatchesReferenceArea("stardist-unit-" + s, xs, ys, 1.0, 1.0);
            assertMatchesReferenceArea("stardist-scaled-" + s, xs, ys, 0.25, 0.5);
            assertMatchesReferenceArea("stardist-aniso-" + s, xs, ys, 0.325, 0.65);
        }
    }

    @Test
    void testSelfIntersectingAndFallbackPolygons() {
        // Bowtie / figure-8 (self-intersecting)
        assertMatchesReferenceArea("bowtie",
                new float[]{0f, 20f, 20f, 0f},
                new float[]{0f, 20f, 0f, 20f}, 1.0, 1.0);
        assertMatchesReferenceArea("bowtie-scaled",
                new float[]{10f, 30f, 30f, 10f},
                new float[]{10f, 30f, 10f, 30f}, 0.5, 0.25);

        // Pentagram (all turns same strict sign, winding number 2 -> MUST reject convex fast-accept & fall back!)
        float[] px = new float[5];
        float[] py = new float[5];
        int[] order = {0, 2, 4, 1, 3};
        for (int i = 0; i < 5; i++) {
            double ang = 2.0 * Math.PI * order[i] / 5.0;
            px[i] = (float) (100.0 + 40.0 * Math.cos(ang));
            py[i] = (float) (100.0 + 40.0 * Math.sin(ang));
        }
        assertMatchesReferenceArea("pentagram-winding2", px, py, 1.0, 1.0);

        // Pinched figure-8 touching at a single vertex
        assertMatchesReferenceArea("pinched-vertex",
                new float[]{0f, 10f, 20f, 20f, 10f, 0f},
                new float[]{0f, 10f, 0f, 20f, 10f, 20f}, 1.0, 1.0);

        // 180-degree spike fold-back
        assertMatchesReferenceArea("spike-foldback",
                new float[]{0f, 20f, 10f, 20f, 0f},
                new float[]{0f, 0f, 0f, 20f, 20f}, 1.0, 1.0);

        // > 128 vertices (exceeds fast-path cap, falls back seamlessly)
        int bigN = 160;
        float[] bx = new float[bigN];
        float[] by = new float[bigN];
        for (int i = 0; i < bigN; i++) {
            double ang = 2.0 * Math.PI * i / bigN;
            bx[i] = (float) (200.0 + 50.0 * Math.cos(ang));
            by[i] = (float) (200.0 + 50.0 * Math.sin(ang));
        }
        assertMatchesReferenceArea("large-160-verts", bx, by, 1.0, 1.0);
    }

    @Test
    void benchmark100kStarDistPolygons() {
        final int count = 100_000;
        final int n = 32;
        ImagePlane plane = ImagePlane.getDefaultPlane();
        PolygonROI[] rois = new PolygonROI[count];
        Random rng = new Random(12345L);
        for (int k = 0; k < count; k++) {
            float[] xs = new float[n];
            float[] ys = new float[n];
            double cx = 100.0 + (k % 500) * 30.0;
            double cy = 100.0 + (k / 500) * 30.0;
            double baseR = 6.0 + (k % 7) * 1.1;
            double mod = (k % 5 == 0) ? 0.22 : 0.08; // mix of concave and convex
            double phase = rng.nextDouble() * Math.PI * 2.0;
            for (int i = 0; i < n; i++) {
                double ang = 2.0 * Math.PI * i / n;
                double r = baseR * (1.0 + mod * Math.sin(3 * ang + phase));
                xs[i] = (float) (cx + r * Math.cos(ang));
                ys[i] = (float) (cy + r * Math.sin(ang));
            }
            rois[k] = new PolygonROI(xs, ys, plane, false);
        }

        // Warmup a small batch
        double warmupSum = 0;
        for (int k = 0; k < 2_000; k++) {
            warmupSum += rois[k].getCentroidX() + rois[k].getCentroidY();
        }
        assertTrue(Double.isFinite(warmupSum));

        // Recreate fresh uncached stats for clean 100k measurement
        for (int k = 0; k < 2_000; k++) {
            rois[k] = new PolygonROI(rois[k].getVertices().getX(null), rois[k].getVertices().getY(null), plane, false);
        }

        long t0 = System.nanoTime();
        double checksum = 0;
        for (int k = 0; k < count; k++) {
            checksum += rois[k].getCentroidX() + rois[k].getCentroidY();
        }
        long elapsedNs = System.nanoTime() - t0;
        double elapsedMs = elapsedNs / 1_000_000.0;
        System.out.printf("ClosedShapeStatistics Shoelace fast-path: %d x %d-vertex PolygonROIs in %.2f ms (%.3f us/poly, checksum=%.1f)%n",
                count, n, elapsedMs, (elapsedNs / 1000.0) / count, checksum);
        assertTrue(Double.isFinite(checksum) && checksum > 0);
        // Should easily finish well under 5 seconds (typically < 150 ms)
        assertTrue(elapsedMs < 5_000.0, "Expected 100k 32-vertex PolygonROIs to compute quickly, took " + elapsedMs + " ms");
    }
}
