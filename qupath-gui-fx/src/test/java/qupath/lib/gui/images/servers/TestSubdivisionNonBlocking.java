/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 */

package qupath.lib.gui.images.servers;

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.lib.analysis.DelaunayTools;
import qupath.lib.gui.viewer.OverlayOptions;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.AbstractImageServer;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.ImageServerBuilder;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.PixelType;
import qupath.lib.images.servers.TileRequest;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.objects.DefaultPathObjectConnectionGroup;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectConnections;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;
import qupath.lib.rust.RustCore;
import qupath.lib.rust.RustLazyHierarchyBacking;
import qupath.lib.rust.RustQpDataCodec;

import java.awt.image.BufferedImage;
import java.lang.reflect.Proxy;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies {@link PathHierarchyImageServer} never blocks on Delaunay subdivision computation inside
 * {@link PathHierarchyImageServer#isEmptyRegion(RegionRequest)} and skips subdivision builds in
 * {@link PathHierarchyImageServer#readTile(TileRequest)} when legacy {@code OBJECT_CONNECTIONS} exist.
 */
class TestSubdivisionNonBlocking {

    private static final class DummyImageServer extends AbstractImageServer<BufferedImage> {
        private final String id;
        private final ImageServerMetadata meta;

        DummyImageServer(String id) {
            super(BufferedImage.class);
            this.id = id;
            this.meta = new ImageServerMetadata.Builder(DummyImageServer.class, id, 2048, 2048)
                    .channels(ImageChannel.getDefaultRGBChannels())
                    .rgb(true)
                    .pixelType(PixelType.UINT8)
                    .preferredTileSize(256, 256)
                    .levelsFromDownsamples(1.0, 4.0)
                    .build();
        }

        @Override
        protected ImageServerBuilder.ServerBuilder<BufferedImage> createServerBuilder() {
            return null;
        }

        @Override
        protected String createID() {
            return id;
        }

        @Override
        public Collection<URI> getURIs() {
            return Collections.emptyList();
        }

        @Override
        public String getServerType() {
            return "DummyImageServer";
        }

        @Override
        public ImageServerMetadata getOriginalMetadata() {
            return meta;
        }

        @Override
        public BufferedImage readRegion(RegionRequest request) {
            return new BufferedImage(256, 256, BufferedImage.TYPE_INT_ARGB);
        }
    }

    private static ROI createSlowCentroidRoi(
            double x, double y, double w, double h, ImagePlane plane,
            CountDownLatch entered, CountDownLatch release,
            AtomicBoolean armed, AtomicBoolean centroidCalled) {
        ROI delegate = ROIs.createRectangleROI(x, y, w, h, plane);
        return (ROI) Proxy.newProxyInstance(
                ROI.class.getClassLoader(),
                new Class<?>[]{ROI.class},
                (proxy, method, args) -> {
                    if ("getCentroidX".equals(method.getName()) && armed.get()) {
                        centroidCalled.set(true);
                        if (entered != null)
                            entered.countDown();
                        if (release != null) {
                            assertTrue(release.await(10, TimeUnit.SECONDS), "Timed out waiting for release latch");
                        }
                    }
                    return method.invoke(delegate, args);
                });
    }

    @Test
    void testIsEmptyRegionNeverBlocksOnSlowSubdivisionWithShowConnections() throws Exception {
        ImagePlane plane = ImagePlane.getDefaultPlane();
        DummyImageServer baseServer = new DummyImageServer("test://subdiv-nonblocking");
        ImageData<BufferedImage> imageData = new ImageData<>(baseServer);
        PathObjectHierarchy hierarchy = imageData.getHierarchy();

        CountDownLatch entered = new CountDownLatch(1);
        CountDownLatch release = new CountDownLatch(1);
        AtomicBoolean armed = new AtomicBoolean(false);
        AtomicBoolean centroidCalled = new AtomicBoolean(false);
        ROI slowRoi = createSlowCentroidRoi(10, 10, 10, 10, plane, entered, release, armed, centroidCalled);

        PathObject c1 = PathObjects.createCellObject(slowRoi, null);
        PathObject c2 = PathObjects.createCellObject(ROIs.createRectangleROI(40, 10, 10, 10, plane), null);
        PathObject c3 = PathObjects.createCellObject(ROIs.createRectangleROI(25, 40, 10, 10, plane), null);
        hierarchy.addObjects(List.of(c1, c2, c3));
        armed.set(true);

        OverlayOptions options = new OverlayOptions();
        options.setShowConnections(true);
        PathHierarchyImageServer overlayServer = new PathHierarchyImageServer(imageData, options);

        // Request an empty far-away region (no detections inside it, so isEmptyRegion reaches the connections check)
        RegionRequest farRegion = RegionRequest.createInstance(overlayServer.getPath(), 1.0, 1000, 1000, 256, 256, 0, 0);

        // 1. Before any subdivision has been computed: must return false immediately without computing
        long t0 = System.nanoTime();
        assertFalse(overlayServer.isEmptyRegion(farRegion),
                "isEmptyRegion must return false immediately when subdivisions are uncached");
        long elapsedUncachedMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t0);
        assertTrue(elapsedUncachedMs < 200, "Uncached isEmptyRegion should not block, took " + elapsedUncachedMs + " ms");
        assertFalse(centroidCalled.get(),
                "isEmptyRegion must not trigger synchronous subdivision computation");

        // 2. While a background worker is blocked computing getCellSubdivision: must still return false immediately
        ExecutorService exec = Executors.newSingleThreadExecutor();
        try {
            Future<DelaunayTools.Subdivision> future = exec.submit(() -> hierarchy.getCellSubdivision(plane));
            assertTrue(entered.await(5, TimeUnit.SECONDS), "Background worker should be inside Delaunay computation");

            long t1 = System.nanoTime();
            assertFalse(overlayServer.isEmptyRegion(farRegion),
                    "isEmptyRegion must return false immediately while subdivision is being built on another thread");
            long elapsedInFlightMs = TimeUnit.NANOSECONDS.toMillis(System.nanoTime() - t1);
            assertTrue(elapsedInFlightMs < 200, "In-flight isEmptyRegion should not block, took " + elapsedInFlightMs + " ms");

            release.countDown();
            assertNotNull(future.get(5, TimeUnit.SECONDS));

            // 3. Once both cell & detection subdivisions are cached, far-away region with no connections reports empty=true
            assertNotNull(hierarchy.getDetectionSubdivision(plane));
            assertTrue(overlayServer.isEmptyRegion(farRegion),
                    "Once both subdivisions are cached, far-away empty region should return true");
        } finally {
            release.countDown();
            exec.shutdownNow();
            overlayServer.close();
            baseServer.close();
        }
    }

    @Test
    void testReadTileSkipsSubdivisionWhenLegacyConnectionsPresent() throws Exception {
        ImagePlane plane = ImagePlane.getDefaultPlane();
        DummyImageServer baseServer = new DummyImageServer("test://legacy-connections");
        ImageData<BufferedImage> imageData = new ImageData<>(baseServer);
        PathObjectHierarchy hierarchy = imageData.getHierarchy();

        AtomicBoolean armed = new AtomicBoolean(false);
        AtomicBoolean centroidCalled = new AtomicBoolean(false);
        ROI probeRoi = createSlowCentroidRoi(10, 10, 10, 10, plane, null, new CountDownLatch(1), armed, centroidCalled);
        PathObject c1 = PathObjects.createCellObject(probeRoi, null);
        hierarchy.addObject(c1);
        armed.set(true);

        // Install legacy OBJECT_CONNECTIONS
        PathObjectConnections legacyConnections = new PathObjectConnections();
        legacyConnections.addGroup(new DefaultPathObjectConnectionGroup());
        imageData.setProperty(DefaultPathObjectConnectionGroup.KEY_OBJECT_CONNECTIONS, legacyConnections);

        OverlayOptions options = new OverlayOptions();
        options.setShowConnections(true);
        PathHierarchyImageServer overlayServer = new PathHierarchyImageServer(imageData, options);

        try {
            TileRequest tileRequest = overlayServer.getTileRequestManager().getTileRequest(0, 1000, 1000, 0, 0);
            assertNotNull(tileRequest);
            overlayServer.readTile(tileRequest);
            assertNull(hierarchy.getCachedCellSubdivision(plane),
                    "readTile must not compute cell subdivision when legacy OBJECT_CONNECTIONS is set");
            assertNull(hierarchy.getCachedDetectionSubdivision(plane),
                    "readTile must not compute detection subdivision when legacy OBJECT_CONNECTIONS is set");
            assertFalse(centroidCalled.get(),
                    "readTile must not touch centroids for Delaunay when legacy OBJECT_CONNECTIONS is set");
        } finally {
            overlayServer.close();
            baseServer.close();
        }
    }

    @Test
    void testGetCachedAndIsEmptyRegionDoNotMaterializeLazyRustBacking(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");

        Path fakeQpData = tempDir.resolve("lazy-subdiv-gui.qpdata");
        Files.writeString(fakeQpData, "dummy");

        var baseServer = new WrappedBufferedImageServer("test-lazy-gui", new BufferedImage(1024, 1024, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> src = new ImageData<>(baseServer, ImageData.ImageType.FLUORESCENCE);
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
        ImageData<BufferedImage> loaded = RustQpDataCodec.tryReadSidecar(fakeQpData, baseServer, null);
        assertNotNull(loaded);

        PathObjectHierarchy lazyHierarchy = loaded.getHierarchy();
        RustLazyHierarchyBacking backing = lazyHierarchy.getLazyRustBacking();
        assertNotNull(backing, "2500-cell sidecar should load with a lazy Rust backing");
        assertFalse(backing.isMaterialized());

        OverlayOptions options = new OverlayOptions();
        options.setShowConnections(true);
        PathHierarchyImageServer overlayServer = new PathHierarchyImageServer(loaded, options);
        try {
            assertNull(lazyHierarchy.getCachedCellSubdivision(plane));
            assertNull(lazyHierarchy.getCachedDetectionSubdivision(plane));

            RegionRequest emptyCorner = RegionRequest.createInstance(overlayServer.getPath(), 1.0, 750, 750, 256, 256, 0, 0);
            assertFalse(overlayServer.isEmptyRegion(emptyCorner),
                    "isEmptyRegion must return false immediately without computing subdivision on uncached lazy hierarchy");
            assertFalse(backing.isMaterialized(),
                    "getCached*Subdivision and isEmptyRegion must NEVER materialize lazy Rust detections");
        } finally {
            overlayServer.close();
            baseServer.close();
        }
    }
}
