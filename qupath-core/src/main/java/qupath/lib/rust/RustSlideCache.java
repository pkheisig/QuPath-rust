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

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.projects.Project;
import qupath.lib.projects.ProjectImageEntry;
import qupath.lib.regions.RegionRequest;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.function.Function;

/**
 * Memory-bounded adaptive LRU slide cache + project-wide background preloader + pre-composited RGB frame cache.
 * <p>
 * Eliminates both cold SMB/disk stalls and warm slide-switch re-compositing:
 * <ul>
 *   <li>Scales LRU capacity automatically with available RAM (up to 64 slides on 32-64 GB workstations)</li>
 *   <li>On project open, preloads headers, off-heap Rust overview planes, local NVMe caches, histograms, and
 *       {@code .qprust} hierarchies across the entire project in the background</li>
 *   <li>Caches display-ready RGB overview frames keyed by {@code (serverPath, displaySignature, z, t, w, h)} so
 *       stepping across slides is a single framebuffer blit (&lt; 10 ms)</li>
 * </ul>
 */
public final class RustSlideCache {

    private static final Logger logger = LoggerFactory.getLogger(RustSlideCache.class);

    private static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("qupath.rust.slideCache", "true"));
    private static final long MAX_HEAP_MB = Runtime.getRuntime().maxMemory() / (1024L * 1024L);
    private static final int MAX_ENTRIES = computeMaxEntries();
    private static final int MAX_RGB_THUMBS = MAX_HEAP_MB <= 4200L ? 24 : 64;
    private static final int MAX_PROJECT_PRELOAD = Integer.getInteger(
            "qupath.rust.maxProjectPreload",
            MAX_HEAP_MB <= 4200L ? 8 : (MAX_HEAP_MB <= 8400L ? 24 : 64));

    private static int computeMaxEntries() {
        String explicit = System.getProperty("qupath.rust.slideCacheSize");
        if (explicit != null && !explicit.isBlank()) {
            try {
                return Math.max(2, Integer.parseInt(explicit.trim()));
            } catch (NumberFormatException ignored) {}
        }
        if (MAX_HEAP_MB <= 4200L) {
            return 6;
        }
        return (int) Math.max(12, Math.min(64, MAX_HEAP_MB / 256L));
    }

    private static final AtomicInteger THREAD_ID = new AtomicInteger(1);
    private static final ExecutorService PREFETCH_POOL = Executors.newFixedThreadPool(
            MAX_HEAP_MB <= 4200L
                    ? 1
                    : Math.max(2, Math.min(4, Runtime.getRuntime().availableProcessors() / 3)),
            r -> {
                Thread t = new Thread(r, "qupath-slide-prefetch-" + THREAD_ID.getAndIncrement());
                t.setDaemon(true);
                t.setPriority(Thread.NORM_PRIORITY - 1);
                return t;
            });

    private static final ExecutorService PROJECT_PRELOAD_POOL = Executors.newFixedThreadPool(
            MAX_HEAP_MB <= 8400L ? 1 : 2,
            r -> {
                Thread t = new Thread(r, "qupath-project-preload-" + THREAD_ID.getAndIncrement());
                t.setDaemon(true);
                t.setPriority(Thread.MIN_PRIORITY);
                return t;
            });

    private static volatile long lastUserInteractionNanos = 0L;

    private static final class CachedSlide {
        final ImageData<BufferedImage> imageData;
        final long qpdataMtime;
        final long qpdataSize;

        CachedSlide(ImageData<BufferedImage> imageData, long mtime, long size) {
            this.imageData = imageData;
            this.qpdataMtime = mtime;
            this.qpdataSize = size;
        }
    }

    private static final Map<String, CachedSlide> LRU = Collections.synchronizedMap(
            new LinkedHashMap<>(32, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, CachedSlide> eldest) {
                    return size() > MAX_ENTRIES;
                }
            });

    private static final Map<String, BufferedImage> RGB_THUMB_LRU = Collections.synchronizedMap(
            new LinkedHashMap<>(64, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, BufferedImage> eldest) {
                    return size() > MAX_RGB_THUMBS;
                }
            });

    private static final Map<String, CompletableFuture<CachedSlide>> IN_FLIGHT = new ConcurrentHashMap<>();
    private static volatile long projectEpoch = 0L;

    private RustSlideCache() {}

    private static String entryKey(ProjectImageEntry<BufferedImage> entry) {
        return entry.getEntryPath().toAbsolutePath().toString();
    }

    private static long[] fileStamp(ProjectImageEntry<BufferedImage> entry) {
        Path qp = entry.getEntryPath().resolve("data.qpdata");
        try {
            if (Files.isRegularFile(qp)) {
                return new long[] { Files.getLastModifiedTime(qp).toMillis(), Files.size(qp) };
            }
        } catch (IOException ignored) {}
        return new long[] { -1L, -1L };
    }

    private static String rgbThumbKey(String serverPath, String displaySig, int z, int t, int w, int h) {
        return serverPath + "|" + displaySig + "|" + z + ":" + t + ":" + w + "x" + h;
    }

    /**
     * Fetch a pre-composited RGB overview thumbnail matching the exact display settings.
     */
    public static BufferedImage getPrecompositedThumbnail(
            String serverPath, String displaySig, int z, int t, int w, int h) {
        if (!ENABLED || serverPath == null || displaySig == null) return null;
        return RGB_THUMB_LRU.get(rgbThumbKey(serverPath, displaySig, z, t, w, h));
    }

    /**
     * Store a composited RGB overview thumbnail for instant future slide switches.
     */
    public static void putPrecompositedThumbnail(
            String serverPath, String displaySig, int z, int t, int w, int h, BufferedImage img) {
        if (!ENABLED || serverPath == null || displaySig == null || img == null) return;
        RGB_THUMB_LRU.put(rgbThumbKey(serverPath, displaySig, z, t, w, h), img);
    }

    /**
     * Read {@link ImageData} for a project entry, hitting the warm LRU cache or joining an in-flight prefetch.
     */
    public static ImageData<BufferedImage> getOrLoad(ProjectImageEntry<BufferedImage> entry) throws IOException {
        lastUserInteractionNanos = System.nanoTime();
        if (!ENABLED || !RustCore.isAvailable() || entry == null) {
            return entry.readImageData();
        }
        String key = entryKey(entry);
        long[] stamp = fileStamp(entry);

        // 1. Check warm LRU cache
        CachedSlide hit = LRU.get(key);
        if (hit != null && hit.qpdataMtime == stamp[0] && hit.qpdataSize == stamp[1]) {
            logger.debug("RustSlideCache HIT for {}", entry.getImageName());
            return hit.imageData;
        }

        // 2. Check if already being prefetched in background
        CompletableFuture<CachedSlide> fut = IN_FLIGHT.get(key);
        if (fut != null) {
            try {
                CachedSlide prefetched = fut.get();
                if (prefetched != null && prefetched.qpdataMtime == stamp[0] && prefetched.qpdataSize == stamp[1]) {
                    logger.debug("RustSlideCache PREFETCH-JOIN HIT for {}", entry.getImageName());
                    LRU.put(key, prefetched);
                    return prefetched.imageData;
                }
            } catch (Exception ignored) {}
        }

        // 3. Cold load & store in LRU
        ImageData<BufferedImage> loaded = entry.readImageData();
        if (loaded != null) {
            LRU.put(key, new CachedSlide(loaded, stamp[0], stamp[1]));
        }
        return loaded;
    }

    /**
     * Invalidate cache entry (call after saving changes to an entry).
     */
    public static void invalidate(ProjectImageEntry<BufferedImage> entry) {
        if (entry == null) return;
        String key = entryKey(entry);
        LRU.remove(key);
        IN_FLIGHT.remove(key);
    }

    /**
     * Project-wide background preloader: when a project opens, warm Rust TIFF handles, off-heap overview planes,
     * local NVMe caches, channel stats, and {@code .qprust} hierarchies for all slides in the project!
     */
    public static void preloadProject(Project<BufferedImage> project) {
        projectEpoch++;
        if (!ENABLED || !RustCore.isAvailable() || project == null)
            return;
        final long myEpoch = projectEpoch;
        List<ProjectImageEntry<BufferedImage>> entries = new java.util.ArrayList<>(project.getImageList());
        // Preload lightweight standard slides first, huge composite/training slides last so user clicks stay instant
        entries.sort(java.util.Comparator.comparingLong(e -> fileStamp(e)[1]));
        int limit = Math.min(entries.size(), MAX_PROJECT_PRELOAD);
        logger.info("Starting background project preload for {}/{} slides (LRU cap={})", limit, entries.size(), MAX_ENTRIES);
        for (int i = 0; i < limit; i++) {
            final ProjectImageEntry<BufferedImage> entry = entries.get(i);
            PROJECT_PRELOAD_POOL.execute(() -> {
                if (projectEpoch != myEpoch)
                    return;
                // Yield briefly if the user is actively switching slides so foreground interaction gets 100% bandwidth
                long sinceUserMs = (System.nanoTime() - lastUserInteractionNanos) / 1_000_000L;
                if (sinceUserMs < 400L) {
                    try {
                        Thread.sleep(Math.min(400L, 400L - sinceUserMs));
                    } catch (InterruptedException ignored) {
                        Thread.currentThread().interrupt();
                        return;
                    }
                    if (projectEpoch != myEpoch)
                        return;
                }
                schedulePrefetch(entry, PROJECT_PRELOAD_POOL, null, null);
            });
        }
    }

    /**
     * Trigger high-priority background prefetch of adjacent slides ({@code i+1}, {@code i-1}, {@code i+2}, {@code i-2}),
     * optionally pre-compositing display-ready RGB thumbnails using the active viewer's display settings.
     */
    public static void prefetchNeighbors(Project<BufferedImage> project, ProjectImageEntry<BufferedImage> current) {
        prefetchNeighbors(project, current, null, null);
    }

    public static void prefetchNeighbors(
            Project<BufferedImage> project,
            ProjectImageEntry<BufferedImage> current,
            String displaySig,
            Function<RustTiffImageServer, BufferedImage> precompositeFn) {
        if (!ENABLED || !RustCore.isAvailable() || project == null || current == null)
            return;
        List<ProjectImageEntry<BufferedImage>> list = project.getImageList();
        int idx = list.indexOf(current);
        if (idx < 0)
            return;
        int[] offsets = new int[] { 1, -1, 2, -2 };
        for (int d : offsets) {
            int j = idx + d;
            if (j >= 0 && j < list.size()) {
                schedulePrefetch(list.get(j), PREFETCH_POOL, displaySig, precompositeFn);
            }
        }
    }

    private static void schedulePrefetch(
            ProjectImageEntry<BufferedImage> entry,
            ExecutorService pool,
            String displaySig,
            Function<RustTiffImageServer, BufferedImage> precompositeFn) {
        String key = entryKey(entry);
        long[] stamp = fileStamp(entry);
        CachedSlide existing = LRU.get(key);
        if (existing != null && existing.qpdataMtime == stamp[0] && existing.qpdataSize == stamp[1]) {
            // Even if ImageData is already cached, pre-composite its RGB thumbnail for the current display settings!
            if (displaySig != null && precompositeFn != null
                    && existing.imageData.getServer() instanceof RustTiffImageServer rustServer) {
                pool.execute(() -> {
                    try {
                        precompositeFn.apply(rustServer);
                    } catch (Exception ignored) {}
                });
            }
            return;
        }
        IN_FLIGHT.computeIfAbsent(key, k -> CompletableFuture.supplyAsync(() -> {
            try {
                long t0 = System.nanoTime();
                ImageData<BufferedImage> data = entry.readImageData();
                if (data != null) {
                    ImageServer<BufferedImage> server = data.getServer();
                    if (server instanceof RustTiffImageServer rustServer) {
                        int z = server.nZSlices() / 2;
                        int t = server.nTimepoints() / 2;
                        // Warms off-heap Rust overview RAM + local NVMe .qpov cache + 1024-bin channel stats in ONE shot!
                        rustServer.preloadOverview(z, t);
                        rustServer.getOrComputeChannelStats(z, t, 0.01);
                        if (displaySig != null && precompositeFn != null) {
                            precompositeFn.apply(rustServer);
                        }
                    } else {
                        int lvl = server.nResolutions() - 1;
                        double ds = server.getDownsampleForResolution(lvl);
                        long totalPx = (long) server.getWidth() * (long) server.getHeight();
                        if (totalPx > 8_000_000L && ds <= 1.0) {
                            ds = Math.max(1.0, Math.max(server.getWidth(), server.getHeight()) / 1000.0);
                        }
                        var req = RegionRequest.createInstance(
                                server.getPath(), ds, 0, 0, server.getWidth(), server.getHeight(),
                                server.nZSlices() / 2, server.nTimepoints() / 2);
                        server.readRegion(req);
                    }

                    CachedSlide cs = new CachedSlide(data, stamp[0], stamp[1]);
                    LRU.put(k, cs);
                    logger.debug("Prefetched slide {} in {} ms",
                            entry.getImageName(), String.format("%.1f", (System.nanoTime() - t0) / 1e6));
                    return cs;
                }
            } catch (Exception e) {
                logger.debug("Prefetch skipped for {}: {}", entry.getImageName(), e.getMessage());
            } finally {
                IN_FLIGHT.remove(k);
            }
            return null;
        }, pool));
    }

    public static void clear() {
        projectEpoch++;
        LRU.clear();
        RGB_THUMB_LRU.clear();
        IN_FLIGHT.clear();
    }
}
