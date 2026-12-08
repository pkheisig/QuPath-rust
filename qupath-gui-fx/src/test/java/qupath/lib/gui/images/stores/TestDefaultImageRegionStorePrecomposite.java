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
import qupath.lib.color.ColorModelFactory;
import qupath.lib.common.ColorTools;
import qupath.lib.display.ChannelDisplayInfo;
import qupath.lib.display.ImageDisplay;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.AbstractImageServer;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.ImageServerBuilder;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.PixelType;
import qupath.lib.regions.RegionRequest;

import java.awt.Graphics2D;
import java.awt.Rectangle;
import java.awt.image.BandedSampleModel;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.DataBuffer;
import java.awt.image.DataBufferFloat;
import java.awt.image.DataBufferInt;
import java.awt.image.Raster;
import java.awt.image.WritableRaster;
import java.io.IOException;
import java.net.URI;
import java.util.Collection;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies {@link DefaultImageRegionStore}'s off-FX RGB tile pre-compositing on background
 * {@code region-store-*} workers and suppression of new tile requests when {@code allowNewTileRequests == false}.
 */
class TestDefaultImageRegionStorePrecomposite {

    private static final class MultiChannelFloatTestServer extends AbstractImageServer<BufferedImage> {
        private final String id;
        private final ImageServerMetadata meta;
        private final ColorModel colorModel;
        final AtomicInteger readCalls = new AtomicInteger(0);

        MultiChannelFloatTestServer(String id) {
            super(BufferedImage.class);
            this.id = id;
            List<ImageChannel> channels = List.of(
                    ImageChannel.getInstance("Red", ColorTools.packRGB(255, 0, 0)),
                    ImageChannel.getInstance("Green", ColorTools.packRGB(0, 255, 0))
            );
            this.meta = new ImageServerMetadata.Builder(MultiChannelFloatTestServer.class, id, 512, 512)
                    .channels(channels)
                    .rgb(false)
                    .pixelType(PixelType.FLOAT32)
                    .preferredTileSize(256, 256)
                    .levelsFromDownsamples(1.0)
                    .build();
            this.colorModel = ColorModelFactory.createColorModel(PixelType.FLOAT32, channels);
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
            return "MultiChannelFloatTestServer";
        }

        @Override
        public ImageServerMetadata getOriginalMetadata() {
            return meta;
        }

        @Override
        public BufferedImage readRegion(RegionRequest request) throws IOException {
            readCalls.incrementAndGet();
            int w = Math.max(1, (int) Math.round(request.getWidth() / request.getDownsample()));
            int h = Math.max(1, (int) Math.round(request.getHeight() / request.getDownsample()));
            int nPix = w * h;
            float[][] banks = new float[2][nPix];
            for (int i = 0; i < nPix; i++) {
                banks[0][i] = 100f;
                banks[1][i] = 50f;
            }
            BandedSampleModel sm = new BandedSampleModel(DataBuffer.TYPE_FLOAT, w, h, 2);
            WritableRaster raster = Raster.createWritableRaster(sm, new DataBufferFloat(banks, nPix), null);
            return new BufferedImage(colorModel, raster, false, null);
        }
    }

    @Test
    void testOffFxWorkerPreCompositesRgbDisplayCacheEntry() throws Exception {
        DefaultImageRegionStore store = new DefaultImageRegionStore(32L * 1024L * 1024L);
        MultiChannelFloatTestServer server = new MultiChannelFloatTestServer("test://precomp-float-slide");
        try {
            ImageData<BufferedImage> imageData = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
            ImageDisplay display = ImageDisplay.create(imageData);
            for (ChannelDisplayInfo ch : display.availableChannels()) {
                display.setMinMaxDisplay(ch, 0f, 100f);
            }

            // Register active display snapshot (as paintRegion does on FX)
            store.updateActiveDisplaySnapshot(server, display);

            // Request a tile asynchronously via DefaultTileWorker on region-store-* thread
            RegionRequest tileReq = RegionRequest.createInstance(server.getPath(), 1.0, 0, 0, 256, 256, 0, 0);
            Object res = store.requestImageTile(server, tileReq, store.getCache(), true);
            assertInstanceOf(TileWorker.class, res);

            @SuppressWarnings("unchecked")
            TileWorker<BufferedImage> worker = (TileWorker<BufferedImage>) res;
            BufferedImage rawTile = worker.get(5, TimeUnit.SECONDS);
            assertNotNull(rawTile, "Raw tile should be decoded by worker");

            // The RGB display cache key must ALREADY be populated by the worker thread before FX paints!
            String displayCachePath = server.getPath() + display.getUniqueID();
            RegionRequest displayCacheKey = RegionRequest.createInstance(displayCachePath, tileReq.getDownsample(), tileReq);
            BufferedImage preComposited = store.getCache().get(displayCacheKey);
            assertNotNull(preComposited, "RGB display cache key must be pre-composited on background worker thread");
            assertEquals(BufferedImage.TYPE_INT_RGB, preComposited.getType());

            // Verify pixel values match applyTransforms(rawTile, null)
            BufferedImage expected = display.applyTransforms(rawTile, null);
            int[] expPixels = ((DataBufferInt) expected.getRaster().getDataBuffer()).getData();
            int[] gotPixels = ((DataBufferInt) preComposited.getRaster().getDataBuffer()).getData();
            assertArrayEquals(expPixels, gotPixels, "Pre-composited RGB tile must match applyTransforms pixel-for-pixel");
        } finally {
            store.close();
            server.close();
        }
    }

    @Test
    void testPaintRegionWithAllowNewTileRequestsFalseSpawnsNoWorkers() throws Exception {
        DefaultImageRegionStore store = new DefaultImageRegionStore(16L * 1024L * 1024L);
        MultiChannelFloatTestServer server = new MultiChannelFloatTestServer("test://zoom-debounce-slide");
        try {
            ImageData<BufferedImage> imageData = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
            ImageDisplay display = ImageDisplay.create(imageData);
            server.readCalls.set(0); // Reset after histogram creation

            BufferedImage canvas = new BufferedImage(256, 256, BufferedImage.TYPE_INT_RGB);
            Graphics2D g2d = canvas.createGraphics();
            try {
                store.paintRegion(server, g2d, new Rectangle(0, 0, 512, 512), 0, 0, 1.0, null, null, display, false);
            } finally {
                g2d.dispose();
            }

            // Wait briefly to confirm no background worker was queued
            Thread.sleep(100);
            assertEquals(0, server.readCalls.get(),
                    "paintRegion(..., allowNewTileRequests=false) must NOT spawn tile reads on cache miss");
        } finally {
            store.close();
            server.close();
        }
    }
}
