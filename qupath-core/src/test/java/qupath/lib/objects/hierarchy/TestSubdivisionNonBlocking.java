/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 */

package qupath.lib.objects.hierarchy;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.lib.analysis.DelaunayTools;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.objects.PathCellObject;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;
import qupath.lib.rust.RustCore;
import qupath.lib.rust.RustLazyHierarchyBacking;
import qupath.lib.rust.RustQpDataCodec;

import java.awt.image.BufferedImage;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies non-blocking subdivision cache semantics in {@link PathObjectHierarchy}:
 * <ul>
 *   <li>{@link PathObjectHierarchy#getCachedCellSubdivision(ImagePlane)} and
 *       {@link PathObjectHierarchy#getCachedDetectionSubdivision(ImagePlane)} return {@code null}
 *       immediately without triggering computation or blocking.</li>
 *   <li>Separate {@link PathObjectHierarchy} instances maintain isolated subdivision caches
 *       (regression test for the upstream static {@code subdivisionMap} bug).</li>
 *   <li>Computing a subdivision does NOT hold {@link PathObjectHierarchy}'s monitor, so concurrent
 *       hierarchy queries and cache peeks never block while Delaunay triangulation runs.</li>
 * </ul>
 */
class TestSubdivisionNonBlocking {

    private static ROI createBlockingCentroidRoi(
            double x, double y, double w, double h, ImagePlane plane,
            CountDownLatch entered, CountDownLatch release, AtomicBoolean centroidCalled) {
        ROI delegate = ROIs.createRectangleROI(x, y, w, h, plane);
        return (ROI) Proxy.newProxyInstance(
                ROI.class.getClassLoader(),
                new Class<?>[]{ROI.class},
                (proxy, method, args) -> {
                    if ("getCentroidX".equals(method.getName())) {
                        centroidCalled.set(true);
                        if (entered != null)
                            entered.countDown();
                        if (release != null) {
                            assertTrue(release.await(10, TimeUnit.SECONDS), "Timed out waiting for test latch");
                        }
                    }
                    return method.invoke(delegate, args);
                });
    }

    @Test
    void testGetCachedReturnsNullWithoutComputingOrBlocking() {
        ImagePlane plane = ImagePlane.getDefaultPlane();
        PathObjectHierarchy hierarchy = new PathObjectHierarchy();
        CountDownLatch neverBlock = new CountDownLatch(1);
        AtomicBoolean centroidCalled = new AtomicBoolean(false);
        ROI probeRoi = createBlockingCentroidRoi(10, 10, 8, 8, plane, null, neverBlock, centroidCalled);
        PathObject cell = PathObjects.createCellObject(probeRoi, null, null, null);
        hierarchy.addObject(cell);

        assertNull(hierarchy.getCachedCellSubdivision(plane),
                "Uncached cell subdivision must return null immediately");
        assertNull(hierarchy.getCachedDetectionSubdivision(plane),
                "Uncached detection subdivision must return null immediately");
        assertFalse(centroidCalled.get(),
                "getCachedCellSubdivision must not invoke centroid calculation or materialize objects");
    }

    @Test
    void testGetCachedDoesNotMaterializeLazyRustBacking(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");

        Path fakeQpData = tempDir.resolve("lazy-subdiv.qpdata");
        Files.writeString(fakeQpData, "dummy");

        var server = new WrappedBufferedImageServer("test-lazy", new BufferedImage(600, 600, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> src = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
        ImagePlane plane = ImagePlane.getDefaultPlane();
        List<PathObject> cells = new ArrayList<>(2500);
        for (int i = 0; i < 2500; i++) {
            double x = (i % 50) * 10.0;
            double y = (i / 50) * 10.0;
            ROI roi = ROIs.createPolygonROI(new double[]{x, x + 6, x + 6, x}, new double[]{y, y, y + 6, y + 6}, plane);
            cells.add(PathObjects.createCellObject(roi, null));
        }
        src.getHierarchy().addObjects(cells);

        assertTrue(RustQpDataCodec.writeSidecarSync(fakeQpData, src));
        ImageData<BufferedImage> loaded = RustQpDataCodec.tryReadSidecar(fakeQpData, server, null);
        assertNotNull(loaded);

        PathObjectHierarchy lazyHierarchy = loaded.getHierarchy();
        RustLazyHierarchyBacking backing = lazyHierarchy.getLazyRustBacking();
        assertNotNull(backing, "2500-cell sidecar should load with a lazy Rust backing");
        assertFalse(backing.isMaterialized());

        assertNull(lazyHierarchy.getCachedCellSubdivision(plane));
        assertNull(lazyHierarchy.getCachedDetectionSubdivision(plane));
        assertFalse(backing.isMaterialized(),
                "getCachedCellSubdivision / getCachedDetectionSubdivision must NEVER materialize lazy detections");
    }

    @Test
    void testSeparateHierarchiesDoNotShareSubdivisionCache() {
        ImagePlane plane = ImagePlane.getDefaultPlane();

        PathObjectHierarchy h1 = new PathObjectHierarchy();
        PathObject c1a = PathObjects.createCellObject(ROIs.createRectangleROI(10, 10, 10, 10, plane), null);
        PathObject c1b = PathObjects.createCellObject(ROIs.createRectangleROI(30, 10, 10, 10, plane), null);
        PathObject c1c = PathObjects.createCellObject(ROIs.createRectangleROI(20, 30, 10, 10, plane), null);
        h1.addObjects(List.of(c1a, c1b, c1c));

        PathObjectHierarchy h2 = new PathObjectHierarchy();
        PathObject c2a = PathObjects.createCellObject(ROIs.createRectangleROI(500, 500, 10, 10, plane), null);
        PathObject c2b = PathObjects.createCellObject(ROIs.createRectangleROI(520, 500, 10, 10, plane), null);
        PathObject c2c = PathObjects.createCellObject(ROIs.createRectangleROI(510, 520, 10, 10, plane), null);
        h2.addObjects(List.of(c2a, c2b, c2c));

        DelaunayTools.Subdivision s1 = h1.getCellSubdivision(plane);
        assertNotNull(s1);
        assertFalse(s1.isEmpty());

        // h2 must NOT see h1's cached subdivision!
        assertNull(h2.getCachedCellSubdivision(plane),
                "Separate PathObjectHierarchy must not share subdivisionMap with another hierarchy");

        DelaunayTools.Subdivision s2 = h2.getCellSubdivision(plane);
        assertNotNull(s2);
        assertNotSame(s1, s2, "Each hierarchy must compute and cache its own Subdivision instance");
        assertSame(s1, h1.getCachedCellSubdivision(plane),
                "Computing h2's subdivision must not clobber h1's cached subdivision");
        assertSame(s2, h2.getCachedCellSubdivision(plane));

        // Clearing h2 must not clear h1
        h2.clearAll();
        assertNull(h2.getCachedCellSubdivision(plane));
        assertSame(s1, h1.getCachedCellSubdivision(plane),
                "Clearing h2 must not invalidate h1's cached subdivision");
    }

    @Test
    void testInFlightSubdivisionDoesNotHoldHierarchyMonitorOrBlockCachePeek() throws Exception {
        ImagePlane plane = ImagePlane.getDefaultPlane();
        PathObjectHierarchy hierarchy = new PathObjectHierarchy();

        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        AtomicBoolean centroidCalled = new AtomicBoolean(false);
        ROI slowRoi = createBlockingCentroidRoi(10, 10, 10, 10, plane, entered, release, centroidCalled);

        PathCellObject c1 = (PathCellObject) PathObjects.createCellObject(slowRoi, null);
        PathCellObject c2 = (PathCellObject) PathObjects.createCellObject(ROIs.createRectangleROI(40, 10, 10, 10, plane), null);
        PathCellObject c3 = (PathCellObject) PathObjects.createCellObject(ROIs.createRectangleROI(25, 40, 10, 10, plane), null);
        hierarchy.addObjects(List.of(c1, c2, c3));

        ExecutorService exec = Executors.newSingleThreadExecutor();
        try {
            Future<DelaunayTools.Subdivision> future = exec.submit(() -> hierarchy.getCellSubdivision(plane));
            assertTrue(entered.await(5, TimeUnit.SECONDS), "Background thread should enter Delaunay computation");

            // While slow Delaunay is actively running:
            long t0 = System.nanoTime();
            assertNull(hierarchy.getCachedCellSubdivision(plane),
                    "getCachedCellSubdivision must return null immediately while computation is in-flight");
            // Synchronized hierarchy methods must NOT be blocked by the in-flight subdivision!
            assertFalse(hierarchy.isEmpty());
            assertEquals(3, hierarchy.nObjects());
            long elapsedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);
            assertTrue(elapsedMs < 500, "Hierarchy monitor & cache peek must not block during subdivision build, took " + elapsedMs + " ms");

            // Release the slow computation and verify cached result appears
            release.countDown();
            DelaunayTools.Subdivision result = future.get(5, TimeUnit.SECONDS);
            assertNotNull(result);
            assertFalse(result.isEmpty());
            assertSame(result, hierarchy.getCachedCellSubdivision(plane));
        } finally {
            release.countDown();
            exec.shutdownNow();
        }
    }
}
