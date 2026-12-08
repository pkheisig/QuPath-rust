/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.gui.images.stores;

import org.junit.jupiter.api.Test;
import qupath.lib.images.servers.AbstractImageServer;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.ImageServerBuilder;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.PixelType;
import qupath.lib.regions.ImageRegion;
import qupath.lib.regions.RegionRequest;
import qupath.lib.rust.RustSlideCache;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.net.URI;
import java.util.Collection;
import java.util.Collections;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Tests {@link AbstractImageRegionStore}'s stale-tile skip ({@link TileListener#requiresTileRegion}),
 * pending-request cancellation ({@link AbstractImageRegionStore#cancelPendingRequests}), and
 * foreground I/O signaling around {@code server.readRegion}.
 */
class TestAbstractImageRegionStoreCancellation {

    private static final class CountingTestServer extends AbstractImageServer<BufferedImage> {
        private final String id;
        private final ImageServerMetadata meta;
        final AtomicInteger readCalls = new AtomicInteger(0);
        final AtomicBoolean sawForegroundBusy = new AtomicBoolean(false);
        volatile CountDownLatch blockInRead = null;
        volatile CountDownLatch enteredRead = null;

        CountingTestServer(String id) {
            super(BufferedImage.class);
            this.id = id;
            this.meta = new ImageServerMetadata.Builder(CountingTestServer.class, id, 2048, 2048)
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
            return "CountingTestServer";
        }

        @Override
        public ImageServerMetadata getOriginalMetadata() {
            return meta;
        }

        @Override
        public BufferedImage readRegion(RegionRequest request) throws IOException {
            readCalls.incrementAndGet();
            if (RustSlideCache.isForegroundBusy()) {
                sawForegroundBusy.set(true);
            }
            CountDownLatch entered = enteredRead;
            if (entered != null) {
                entered.countDown();
            }
            CountDownLatch gate = blockInRead;
            if (gate != null) {
                try {
                    gate.await(5, TimeUnit.SECONDS);
                } catch (InterruptedException e) {
                    Thread.currentThread().interrupt();
                }
            }
            return new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB);
        }
    }

    @Test
    void testDefaultTileWorkerSkipsObsoleteTileWithoutCallingReadRegion() throws Exception {
        DefaultImageRegionStore store = new DefaultImageRegionStore(16L * 1024L * 1024L);
        CountingTestServer server = new CountingTestServer("test://obsolete-slide");
        try {
            AtomicInteger requiresCalls = new AtomicInteger(0);
            TileListener<BufferedImage> listener = new TileListener<>() {
                @Override
                public void tileAvailable(String serverPath, ImageRegion region, BufferedImage tile) {}

                @Override
                public boolean requiresTileRegion(String serverPath, ImageRegion region) {
                    requiresCalls.incrementAndGet();
                    return false; // User already stepped away or panned past this tile
                }
            };
            store.addTileListener(listener);

            RegionRequest req = RegionRequest.createInstance(server.getPath(), 1.0, 0, 0, 256, 256);
            Object res = store.requestImageTile(server, req, store.getCache(), false);
            assertInstanceOf(TileWorker.class, res);

            @SuppressWarnings("unchecked")
            TileWorker<BufferedImage> worker = (TileWorker<BufferedImage>) res;
            BufferedImage tile = worker.get(5, TimeUnit.SECONDS);

            assertNull(tile, "Obsolete tile should return null without decoding");
            assertTrue(requiresCalls.get() >= 1, "requiresTileRegion must be polled before readRegion");
            assertEquals(0, server.readCalls.get(), "server.readRegion must NOT be called for obsolete tiles");
        } finally {
            store.close();
            server.close();
        }
    }

    @Test
    void testDefaultTileWorkerTracksForegroundIoForRequiredTile() throws Exception {
        DefaultImageRegionStore store = new DefaultImageRegionStore(16L * 1024L * 1024L);
        CountingTestServer server = new CountingTestServer("test://active-slide");
        try {
            TileListener<BufferedImage> listener = new TileListener<>() {
                @Override
                public void tileAvailable(String serverPath, ImageRegion region, BufferedImage tile) {}

                @Override
                public boolean requiresTileRegion(String serverPath, ImageRegion region) {
                    return true;
                }
            };
            store.addTileListener(listener);

            RegionRequest req = RegionRequest.createInstance(server.getPath(), 1.0, 0, 0, 256, 256);
            Object res = store.requestImageTile(server, req, store.getCache(), false);
            assertInstanceOf(TileWorker.class, res);

            @SuppressWarnings("unchecked")
            TileWorker<BufferedImage> worker = (TileWorker<BufferedImage>) res;
            BufferedImage tile = worker.get(5, TimeUnit.SECONDS);

            assertNotNull(tile);
            assertEquals(1, server.readCalls.get());
            assertTrue(server.sawForegroundBusy.get(), "RustSlideCache.beginForegroundIo() should be active during readRegion");
            assertFalse(RustSlideCache.isForegroundBusy(), "RustSlideCache.endForegroundIo() should reset busy state after readRegion");
        } finally {
            store.close();
            server.close();
        }
    }

    @Test
    void testCancelPendingRequestsCancelsQueuedTilesAndPreservesCache() throws Exception {
        DefaultImageRegionStore store = new DefaultImageRegionStore(16L * 1024L * 1024L);
        CountingTestServer oldServer = new CountingTestServer("test://old-slide");
        try {
            // Seed one already-cached tile that must survive cancelPendingRequests()
            RegionRequest cachedReq = RegionRequest.createInstance(oldServer.getPath(), 1.0, 1024, 1024, 256, 256);
            BufferedImage cachedImg = new BufferedImage(16, 16, BufferedImage.TYPE_INT_RGB);
            store.getCache().put(cachedReq, cachedImg);

            // Saturate all pool threads so subsequent requests sit queued (not yet started)
            int poolSize = Math.max(8, Math.min(Runtime.getRuntime().availableProcessors() * 4, 32));
            CountDownLatch gate = new CountDownLatch(1);
            CountDownLatch allRunning = new CountDownLatch(poolSize);
            oldServer.blockInRead = gate;
            oldServer.enteredRead = allRunning;

            // Submit poolSize blocking tasks to fill the thread pool
            for (int i = 0; i < poolSize; i++) {
                RegionRequest r = RegionRequest.createInstance(oldServer.getPath(), 1.0, i * 16, 0, 16, 16);
                store.requestImageTile(oldServer, r, store.getCache(), true);
            }
            assertTrue(allRunning.await(5, TimeUnit.SECONDS), "Pool threads should become occupied");

            // Now submit additional queued tasks for oldServer that have NOT started yet
            @SuppressWarnings("unchecked")
            TileWorker<BufferedImage>[] queued = new TileWorker[8];
            for (int i = 0; i < queued.length; i++) {
                RegionRequest r = RegionRequest.createInstance(oldServer.getPath(), 1.0, i * 16, 512, 16, 16);
                Object res = store.requestImageTile(oldServer, r, store.getCache(), true);
                assertInstanceOf(TileWorker.class, res);
                queued[i] = (TileWorker<BufferedImage>) res;
            }

            int readsBeforeCancel = oldServer.readCalls.get();

            // Cancel all pending requests for oldServer
            store.cancelPendingRequests(oldServer);

            for (TileWorker<BufferedImage> w : queued) {
                assertTrue(w.isCancelled(), "Queued worker for oldServer must be cancelled");
            }

            // Release the blocking workers
            gate.countDown();
            Thread.sleep(100);

            // None of the cancelled queued tasks should have invoked readRegion
            assertEquals(readsBeforeCancel, oldServer.readCalls.get(),
                    "Cancelled queued tiles must never call server.readRegion");
            // Already-cached tiles are preserved
            assertSame(cachedImg, store.getCachedTile(oldServer, cachedReq),
                    "cancelPendingRequests must preserve already-cached tiles");
        } finally {
            store.close();
            oldServer.close();
        }
    }
}
