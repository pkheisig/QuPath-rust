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

import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.ImageServerBuilder;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.net.URI;
import java.util.Locale;

/**
 * {@link ImageServerBuilder} backed by {@link RustTiffImageServer}.
 */
public class RustTiffServerBuilder implements ImageServerBuilder<BufferedImage> {

    @Override
    public ImageServer<BufferedImage> buildServer(URI uri, String... args) {
        return RustTiffImageServer.tryOpen(uri, args);
    }

    @Override
    public UriImageSupport<BufferedImage> checkImageSupport(URI uri, String... args) throws IOException {
        if (!RustCore.isAvailable() || uri == null)
            return null;
        RustTiffImageServer server = RustTiffImageServer.tryOpen(uri, args);
        if (server == null)
            return null;
        try {
            // Bio-Formats enumerates all series for the chooser. Explicit series still use Rust.
            // New RGB imports also need a portable provider for reopening in stock QuPath.
            if ((server.isRGB() || (server.hasMultipleSeries() && (args == null || args.length == 0)))
                    && RustTiffPortability.isBioFormatsInstalled())
                return null;
            String path = uri.getPath() == null ? "" : uri.getPath().toLowerCase(Locale.ROOT);
            float support = (path.endsWith(".ome.tif") || path.endsWith(".ome.tiff") || path.endsWith(".qptiff")) ? 5.5f : 4.5f;
            return UriImageSupport.createInstance(getClass(), support, server.getBuilder());
        } finally {
            try {
                server.close();
            } catch (Exception ignored) {}
        }
    }

    @Override
    public String getName() {
        return "Rust OME-TIFF builder";
    }

    @Override
    public String getDescription() {
        return "High-performance lock-free parallel OME-TIFF / BigTIFF / QPTIFF reader implemented in Rust.";
    }

    @Override
    public Class<BufferedImage> getImageType() {
        return BufferedImage.class;
    }
}
