/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.display;

import org.junit.jupiter.api.Test;
import qupath.lib.color.ColorModelFactory;
import qupath.lib.common.ColorTools;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.PixelType;
import qupath.lib.images.servers.WrappedBufferedImageServer;

import java.awt.image.BandedSampleModel;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.DataBuffer;
import java.awt.image.DataBufferFloat;
import java.awt.image.DataBufferInt;
import java.awt.image.DataBufferUShort;
import java.awt.image.Raster;
import java.awt.image.WritableRaster;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies that {@link ImageDisplay#applyTransformsFromSnapshot} produces pixel-identical RGB output
 * to {@link ImageDisplay#applyTransforms} and is safe for concurrent use across background worker threads.
 */
class TestImageDisplaySnapshotTransforms {

    private static BufferedImage createSyntheticFloatTile(int w, int h, int nChannels) {
        int nPix = w * h;
        float[][] banks = new float[nChannels][nPix];
        for (int c = 0; c < nChannels; c++) {
            for (int y = 0; y < h; y++) {
                for (int x = 0; x < w; x++) {
                    int idx = y * w + x;
                    banks[c][idx] = ((x * (c + 3) + y * (c + 5)) % 257) * 0.5f;
                }
            }
        }
        List<ImageChannel> channels = List.of(
                ImageChannel.getInstance("DAPI", ColorTools.packRGB(0, 0, 255)),
                ImageChannel.getInstance("FITC", ColorTools.packRGB(0, 255, 0)),
                ImageChannel.getInstance("TRITC", ColorTools.packRGB(255, 0, 0)),
                ImageChannel.getInstance("Cy5", ColorTools.packRGB(255, 0, 255))
        ).subList(0, nChannels);
        ColorModel cm = ColorModelFactory.createColorModel(PixelType.FLOAT32, channels);
        BandedSampleModel sm = new BandedSampleModel(DataBuffer.TYPE_FLOAT, w, h, nChannels);
        WritableRaster raster = Raster.createWritableRaster(sm, new DataBufferFloat(banks, nPix), null);
        return new BufferedImage(cm, raster, false, null);
    }

    private static BufferedImage createSyntheticU16Tile(int w, int h) {
        int nPix = w * h;
        short[][] banks = new short[2][nPix];
        for (int i = 0; i < nPix; i++) {
            banks[0][i] = (short) ((i * 37) % 1000);
            banks[1][i] = (short) ((i * 73) % 1000);
        }
        List<ImageChannel> channels = List.of(
                ImageChannel.getInstance("Ch0", ColorTools.packRGB(255, 128, 0)),
                ImageChannel.getInstance("Ch1", ColorTools.packRGB(0, 200, 255))
        );
        ColorModel cm = ColorModelFactory.createColorModel(PixelType.UINT16, channels);
        BandedSampleModel sm = new BandedSampleModel(DataBuffer.TYPE_USHORT, w, h, 2);
        WritableRaster raster = Raster.createWritableRaster(sm, new DataBufferUShort(banks, nPix), null);
        return new BufferedImage(cm, raster, false, null);
    }

    private static void assertImagesPixelIdentical(BufferedImage expected, BufferedImage actual, String context) {
        assertNotNull(actual, context + ": actual image is null");
        assertEquals(expected.getWidth(), actual.getWidth(), context + ": width mismatch");
        assertEquals(expected.getHeight(), actual.getHeight(), context + ": height mismatch");
        int[] expPixels = ((DataBufferInt) expected.getRaster().getDataBuffer()).getData();
        int[] actPixels = ((DataBufferInt) actual.getRaster().getDataBuffer()).getData();
        assertEquals(expPixels.length, actPixels.length, context + ": buffer length mismatch");
        for (int i = 0; i < expPixels.length; i++) {
            if ((expPixels[i] & 0x00FFFFFF) != (actPixels[i] & 0x00FFFFFF)) {
                fail(String.format("%s: pixel mismatch at %d: expected 0x%06X, actual 0x%06X",
                        context, i, expPixels[i] & 0x00FFFFFF, actPixels[i] & 0x00FFFFFF));
            }
        }
    }

    @Test
    void testApplyTransformsFromSnapshotMatchesApplyTransformsAcrossModesAndTypes() throws Exception {
        BufferedImage floatTile = createSyntheticFloatTile(64, 48, 4);
        List<ImageChannel> channels = List.of(
                ImageChannel.getInstance("DAPI", ColorTools.packRGB(0, 0, 255)),
                ImageChannel.getInstance("FITC", ColorTools.packRGB(0, 255, 0)),
                ImageChannel.getInstance("TRITC", ColorTools.packRGB(255, 0, 0)),
                ImageChannel.getInstance("Cy5", ColorTools.packRGB(255, 0, 255))
        );
        WrappedBufferedImageServer server = new WrappedBufferedImageServer("snapshot-test-f32", floatTile, channels);
        ImageData<BufferedImage> imageData = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
        ImageDisplay display = ImageDisplay.create(imageData);

        float[][] ranges = { {5f, 110f}, {10f, 120f}, {0f, 95f}, {15f, 130f} };
        for (int i = 0; i < display.availableChannels().size(); i++) {
            display.setMinMaxDisplay(display.availableChannels().get(i), ranges[i][0], ranges[i][1]);
        }

        // Test COLOR, INVERTED_COLOR, GRAYSCALE, INVERTED_GRAYSCALE
        boolean[][] modeFlags = {
                {false, false},
                {false, true},
                {true, false},
                {true, true}
        };
        for (boolean[] flags : modeFlags) {
            display.setUseGrayscaleLuts(flags[0]);
            display.setUseInvertedBackground(flags[1]);
            ImageDisplay.DisplaySnapshot snap = display.captureDirectSnapshot();
            assertNotNull(snap);

            BufferedImage ref = display.applyTransforms(floatTile, null);
            BufferedImage got = ImageDisplay.applyTransformsFromSnapshot(floatTile, snap, null);
            assertImagesPixelIdentical(ref, got, "F32 gray=" + flags[0] + " inv=" + flags[1]);

            // Also verify sub-image (forces pure-Java fallback path since raster.getParent() != null)
            BufferedImage subTile = floatTile.getSubimage(4, 4, 32, 24);
            BufferedImage refSub = display.applyTransforms(subTile, null);
            BufferedImage gotSub = ImageDisplay.applyTransformsFromSnapshot(subTile, snap, null);
            assertImagesPixelIdentical(refSub, gotSub, "F32 subimage gray=" + flags[0] + " inv=" + flags[1]);
        }

        // Also test UINT16
        BufferedImage u16Tile = createSyntheticU16Tile(32, 32);
        List<ImageChannel> u16Channels = List.of(
                ImageChannel.getInstance("Ch0", ColorTools.packRGB(255, 128, 0)),
                ImageChannel.getInstance("Ch1", ColorTools.packRGB(0, 200, 255))
        );
        WrappedBufferedImageServer u16Server = new WrappedBufferedImageServer("snapshot-test-u16", u16Tile, u16Channels);
        ImageDisplay u16Display = ImageDisplay.create(new ImageData<>(u16Server, ImageData.ImageType.FLUORESCENCE));
        for (ChannelDisplayInfo ch : u16Display.availableChannels()) {
            u16Display.setMinMaxDisplay(ch, 50f, 950f);
        }
        ImageDisplay.DisplaySnapshot u16Snap = u16Display.captureDirectSnapshot();
        assertImagesPixelIdentical(
                u16Display.applyTransforms(u16Tile, null),
                ImageDisplay.applyTransformsFromSnapshot(u16Tile, u16Snap, null),
                "UINT16 COLOR");
    }

    @Test
    void testApplyTransformsFromSnapshotIsThreadSafeUnderConcurrency() throws Exception {
        BufferedImage floatTile = createSyntheticFloatTile(128, 128, 4);
        List<ImageChannel> channels = List.of(
                ImageChannel.getInstance("DAPI", ColorTools.packRGB(0, 0, 255)),
                ImageChannel.getInstance("FITC", ColorTools.packRGB(0, 255, 0)),
                ImageChannel.getInstance("TRITC", ColorTools.packRGB(255, 0, 0)),
                ImageChannel.getInstance("Cy5", ColorTools.packRGB(255, 0, 255))
        );
        WrappedBufferedImageServer server = new WrappedBufferedImageServer("snapshot-concurrent-f32", floatTile, channels);
        ImageDisplay display = ImageDisplay.create(new ImageData<>(server, ImageData.ImageType.FLUORESCENCE));
        for (ChannelDisplayInfo ch : display.availableChannels()) {
            display.setMinMaxDisplay(ch, 5f, 120f);
        }

        ImageDisplay.DisplaySnapshot snap = display.captureDirectSnapshot();
        assertNotNull(snap);
        BufferedImage expected = display.applyTransforms(floatTile, null);

        int nThreads = 8;
        int itersPerThread = 15;
        ExecutorService exec = Executors.newFixedThreadPool(nThreads);
        try {
            List<Future<Void>> futures = new ArrayList<>();
            for (int t = 0; t < nThreads; t++) {
                int tid = t;
                futures.add(exec.submit((Callable<Void>) () -> {
                    BufferedImage reuse = null;
                    for (int i = 0; i < itersPerThread; i++) {
                        BufferedImage out = ImageDisplay.applyTransformsFromSnapshot(floatTile, snap, reuse);
                        assertImagesPixelIdentical(expected, out, "thread=" + tid + " iter=" + i);
                        reuse = out;
                    }
                    return null;
                }));
            }
            for (Future<Void> f : futures) {
                f.get();
            }
        } finally {
            exec.shutdownNow();
        }
    }
}
