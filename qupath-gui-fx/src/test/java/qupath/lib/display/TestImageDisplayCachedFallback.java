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
import qupath.lib.rust.RustCore;

import java.awt.image.BandedSampleModel;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.DataBuffer;
import java.awt.image.DataBufferFloat;
import java.awt.image.Raster;
import java.awt.image.WritableRaster;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Verifies that {@link RustCore#tiffCompositeTileCached} fails fast without I/O on miss/invalid handle,
 * and {@link ImageDisplay#applyTransforms} cleanly falls back to compositing the already-in-RAM Java
 * {@link BufferedImage} without blocking I/O.
 */
class TestImageDisplayCachedFallback {

    @Test
    void testCachedTileCompositeReturnsFalseImmediatelyOnMiss() {
        int[] out = new int[16 * 16];
        // Handle 0 / non-existent handle must return false immediately without touching disk/SMB
        boolean hit = RustCore.tiffCompositeTileCached(
                0L, 0, 0, 0, 16, 16, 0, 0,
                new int[] { 0 }, new float[] { 0f }, new float[] { 100f }, new int[] { 0xFF0000 },
                false, 1.0f, 16, 16, out);
        assertFalse(hit);
    }

    @Test
    void testApplyTransformsFallsBackCleanlyToInRamBufferedImageComposite() throws Exception {
        int w = 8;
        int h = 8;
        int nPix = w * h;
        float[][] banks = new float[2][nPix];
        // Channel 0 = full red (value 100), Channel 1 = half green (value 50)
        for (int i = 0; i < nPix; i++) {
            banks[0][i] = 100f;
            banks[1][i] = 50f;
        }
        List<ImageChannel> channels = List.of(
                ImageChannel.getInstance("RedCh", ColorTools.packRGB(255, 0, 0)),
                ImageChannel.getInstance("GreenCh", ColorTools.packRGB(0, 255, 0))
        );
        ColorModel cm = ColorModelFactory.createColorModel(PixelType.FLOAT32, channels);
        BandedSampleModel sm = new BandedSampleModel(DataBuffer.TYPE_FLOAT, w, h, 2);
        WritableRaster raster = Raster.createWritableRaster(sm, new DataBufferFloat(banks, nPix), null);
        BufferedImage tile = new BufferedImage(cm, raster, false, null);

        WrappedBufferedImageServer server = new WrappedBufferedImageServer("fallback-test", tile, channels);
        ImageData<BufferedImage> imageData = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
        ImageDisplay display = ImageDisplay.create(imageData);

        // Set explicit 0..100 ranges on both channels
        for (ChannelDisplayInfo info : display.availableChannels()) {
            display.setMinMaxDisplay(info, 0f, 100f);
        }

        BufferedImage out = display.applyTransforms(tile, null);
        assertNotNull(out);
        assertEquals(w, out.getWidth());
        assertEquals(h, out.getHeight());

        int rgb = out.getRGB(0, 0);
        int r = ColorTools.red(rgb);
        int g = ColorTools.green(rgb);
        int b = ColorTools.blue(rgb);
        assertEquals(255, r, 2, "Red channel should composite to ~255");
        assertEquals(128, g, 2, "Green channel should composite to ~128");
        assertEquals(0, b, 2, "Blue channel should remain 0");
    }
}
