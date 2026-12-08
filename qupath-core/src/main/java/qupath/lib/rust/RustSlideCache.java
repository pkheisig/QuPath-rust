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
import qupath.lib.images.servers.ImageServerBuilder.DefaultImageServerBuilder;
import qupath.lib.projects.Project;
import qupath.lib.projects.ProjectImageEntry;
import qupath.lib.regions.RegionRequest;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Function;

/**
 * Memory-bounded adaptive LRU slide cache + non-blocking background preloader + pre-composited RGB frame cache.
 * <p>
 * Designed for zero UI freezes, zero FIFO convoys, and bounded heap usage even on multi-GB SMB projects:
 * <ul>
 *   <li>Zero synchronous SMB I/O or {@code stat()} calls on the JavaFX Application Thread</li>
 *   <li>Never deserializes cold multi-GB {@code .qpdata} files in the background — only slides that already have
 *       a valid local NVMe {@code .qprust} sidecar are warmed into {@link ImageData} LRU; cold slides only warm
 *       lightweight TIFF headers/overviews into local NVMe {@code .qpov} while idle</li>
 *   <li>Tracks only actively-executing loads in {@code IN_FLIGHT} so foreground opens never queue behind a background backlog</li>
 *   <li>Separately caps heavy eager Java slides ({@code lazyRustBacking == null}) at 2 entries while allowing up to
 *       {@code MAX_ENTRIES} lightweight lazy Rust-backed slides (~2 MB heap each)</li>
 * </ul>
 */
public final class RustSlideCache {

    private static final Logger logger = LoggerFactory.getLogger(RustSlideCache.class);

    private static final boolean ENABLED = !"false".equalsIgnoreCase(System.getProperty("qupath.rust.slideCache", "true"));
    private static final long MAX_HEAP_MB = Runtime.getRuntime().maxMemory() / (1024L * 1024L);
    private static final int MAX_ENTRIES = computeMaxEntries();
    private static final int MAX_HEAVY_ENTRIES = computeMaxHeavyEntries();
    private static final int MAX_RGB_THUMBS = MAX_HEAP_MB <= 4200L ? 24 : 64;
    private static final int MAX_PROJECT_PRELOAD = Integer.getInteger(
            "qupath.rust.maxProjectPreload",
            MAX_HEAP_MB <= 4200L ? 8 : (MAX_HEAP_MB <= 8400L ? 24 : 64));
    private static final long PREFETCH_IDLE_YIELD_MS = 1500L;
    private static final long PROJECT_PRELOAD_IDLE_YIELD_MS = 3000L;
    private static final long LOW_RAM_TRANSCODE_MAX_BYTES = 512L * 1024L * 1024L;
    public static final long MAX_OVERVIEW_PIXELS = 16_000_000L;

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

    private static int computeMaxHeavyEntries() {
        if (MAX_HEAP_MB >= 12L * 1024L) {
            return 8;
        }
        if (MAX_HEAP_MB >= 6L * 1024L) {
            return 4;
        }
        return 2;
    }

    private static boolean shouldBackgroundTranscode(long fileSizeBytes) {
        if (fileSizeBytes < 0L)
            return false;
        if (MAX_HEAP_MB >= 6L * 1024L)
            return true;
        return fileSizeBytes <= LOW_RAM_TRANSCODE_MAX_BYTES;
    }

    private static final AtomicInteger THREAD_ID = new AtomicInteger(1);

    private static final ExecutorService PREFETCH_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "qupath-slide-prefetch-" + THREAD_ID.getAndIncrement());
        t.setDaemon(true);
        t.setPriority(Thread.NORM_PRIORITY - 1);
        return t;
    });

    private static final ExecutorService PROJECT_PRELOAD_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "qupath-project-preload");
        t.setDaemon(true);
        t.setPriority(Thread.MIN_PRIORITY);
        return t;
    });

    private static volatile long lastUserInteractionNanos = 0L;
    private static final AtomicLong PROJECT_EPOCH = new AtomicLong(0L);
    private static final AtomicInteger FOREGROUND_ACTIVE_LOADS = new AtomicInteger(0);
    private static final AtomicInteger FOREGROUND_IO_ACTIVE = new AtomicInteger(0);
    private static final AtomicInteger PREFETCH_ACTIVE = new AtomicInteger(0);
    private static final AtomicLong PREFETCH_GEN = new AtomicLong(0L);
    private static final Object FOREGROUND_IDLE_LOCK = new Object();
    private static boolean lastRustForegroundBusy = false;
    private static final Set<String> WARMED_COLD_OVERVIEWS = ConcurrentHashMap.newKeySet();

    private static final class CachedSlide {
        final ImageData<BufferedImage> imageData;
        final long qpdataMtime;
        final long qpdataSize;
        final boolean lazyRustBacked;
        final long epoch;

        CachedSlide(ImageData<BufferedImage> imageData, long mtime, long size, boolean lazyRustBacked, long epoch) {
            this.imageData = imageData;
            this.qpdataMtime = mtime;
            this.qpdataSize = size;
            this.lazyRustBacked = lazyRustBacked;
            this.epoch = epoch;
        }
    }

    // Access must always be synchronized on LRU
    private static final LinkedHashMap<String, CachedSlide> LRU = new LinkedHashMap<>(32, 0.75f, true) {
        @Override
        protected boolean removeEldestEntry(Map.Entry<String, CachedSlide> eldest) {
            return size() > MAX_ENTRIES;
        }
    };

    private static final Map<String, BufferedImage> RGB_THUMB_LRU = Collections.synchronizedMap(
            new LinkedHashMap<>(64, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, BufferedImage> eldest) {
                    return size() > MAX_RGB_THUMBS;
                }
            });

    // Contains ONLY actively-executing loads (never queued background tasks), preventing FIFO convoys
    private static final Map<String, CompletableFuture<CachedSlide>> IN_FLIGHT = new ConcurrentHashMap<>();

    private RustSlideCache() {}

    /**
     * Record a user interaction so low-priority background preloading yields immediately.
     */
    public static void noteUserInteraction() {
        lastUserInteractionNanos = System.nanoTime();
    }

    private static void syncForegroundBusyState(boolean wakeIfIdle) {
        synchronized (FOREGROUND_IDLE_LOCK) {
            boolean busy = (FOREGROUND_ACTIVE_LOADS.get() + FOREGROUND_IO_ACTIVE.get()) > 0;
            if (busy != lastRustForegroundBusy) {
                lastRustForegroundBusy = busy;
                RustCore.setForegroundBusy(busy);
            }
            if (!busy && wakeIfIdle) {
                FOREGROUND_IDLE_LOCK.notifyAll();
            }
        }
    }

    /**
     * Mark that a foreground slide open is actively using SMB/disk bandwidth.
     * All background preloading and neighbor prefetching pauses immediately until balanced by {@link #endForegroundLoad()}.
     */
    public static void beginForegroundLoad() {
        FOREGROUND_ACTIVE_LOADS.incrementAndGet();
        noteUserInteraction();
        syncForegroundBusyState(false);
    }

    /**
     * Mark completion of a foreground slide open and wake paused background workers once all foreground loads finish.
     */
    public static void endForegroundLoad() {
        FOREGROUND_ACTIVE_LOADS.updateAndGet(v -> Math.max(0, v - 1));
        syncForegroundBusyState(true);
    }

    /**
     * Mark that an interactive foreground tile read (pan/zoom) is actively using SMB/disk bandwidth.
     * Background prefetch/preload and Rust background I/O yield until balanced by {@link #endForegroundIo()}.
     */
    public static void beginForegroundIo() {
        FOREGROUND_IO_ACTIVE.incrementAndGet();
        noteUserInteraction();
        syncForegroundBusyState(false);
    }

    /**
     * Mark completion of an interactive foreground tile read.
     */
    public static void endForegroundIo() {
        FOREGROUND_IO_ACTIVE.updateAndGet(v -> Math.max(0, v - 1));
        syncForegroundBusyState(true);
    }

    /**
     * Returns {@code true} while any foreground slide open is actively executing.
     */
    public static boolean isForegroundLoadActive() {
        return FOREGROUND_ACTIVE_LOADS.get() > 0;
    }

    /**
     * Returns {@code true} while any foreground slide open OR interactive tile I/O read is actively executing.
     */
    public static boolean isForegroundBusy() {
        return FOREGROUND_ACTIVE_LOADS.get() > 0 || FOREGROUND_IO_ACTIVE.get() > 0;
    }

    /**
     * Asynchronously warm the Rust R*-tree spatial index for a lazy-backed {@link ImageData}.
     */
    public static void warmLazyRtreeAsync(ImageData<?> data, boolean highPriority) {
        if (!RustCore.isAvailable() || data == null)
            return;
        var hierarchy = data.getHierarchy();
        if (hierarchy == null)
            return;
        var lazy = hierarchy.getLazyRustBacking();
        if (lazy != null && !lazy.isMaterialized()) {
            RustQpDataCodec.warmRtreeAsync(lazy, highPriority);
        }
    }

    /**
     * Synchronously warm the Rust R*-tree spatial index for a lazy-backed {@link ImageData} off the FX thread,
     * preventing priority inversion when {@code qupath_store_has_any()} runs on the JavaFX Application Thread.
     */
    public static void warmLazyRtree(ImageData<?> data) {
        if (!RustCore.isAvailable() || data == null)
            return;
        var hierarchy = data.getHierarchy();
        if (hierarchy == null)
            return;
        var lazy = hierarchy.getLazyRustBacking();
        if (lazy != null && !lazy.isMaterialized()) {
            RustCore.storeWarmRtree(lazy.getStoreHandle());
            java.lang.ref.Reference.reachabilityFence(lazy);
        }
    }

    /**
     * Check whether the lowest resolution pyramid level fits within the overview pixel budget.
     */
    public static boolean isOverviewWithinPixelLimit(ImageServer<?> server) {
        if (server == null || server.nResolutions() <= 0)
            return false;
        var levelMeta = server.getMetadata().getLevel(server.nResolutions() - 1);
        long pixels = (long) levelMeta.getWidth() * (long) levelMeta.getHeight();
        return pixels > 0L && pixels <= MAX_OVERVIEW_PIXELS;
    }

    private static boolean isLazyRustBacked(ImageData<BufferedImage> data) {
        if (data == null)
            return false;
        var h = data.getHierarchy();
        return h != null && h.getLazyRustBacking() != null;
    }

    static String entryKey(ProjectImageEntry<BufferedImage> entry) {
        Path p = entry.getEntryPath();
        return p != null ? p.toAbsolutePath().toString() : ("id:" + entry.getID());
    }

    static long currentEpoch() {
        return PROJECT_EPOCH.get();
    }

    private static long[] fileStamp(ProjectImageEntry<BufferedImage> entry) {
        Path ep = entry.getEntryPath();
        if (ep == null)
            return new long[] { -1L, -1L };
        Path qp = ep.resolve("data.qpdata");
        try {
            BasicFileAttributes attrs = Files.readAttributes(qp, BasicFileAttributes.class);
            if (attrs.isRegularFile()) {
                return new long[] { attrs.lastModifiedTime().toMillis(), attrs.size() };
            }
        } catch (IOException ignored) {}
        return new long[] { -1L, -1L };
    }

    /**
     * Returns {@code true} iff a valid local NVMe {@code .qprust} sidecar exists for this entry's {@code data.qpdata}.
     * Must only be called on background threads (never on the FX Application Thread).
     */
    private static boolean hasLocalSidecar(ProjectImageEntry<BufferedImage> entry, long[] stamp) {
        if (entry == null || stamp == null || stamp[1] < 0L)
            return false;
        Path ep = entry.getEntryPath();
        if (ep == null)
            return false;
        return RustQpDataCodec.hasLocalSidecar(ep.resolve("data.qpdata"), stamp[1], stamp[0]);
    }

    private static CachedSlide getFromLru(String key) {
        synchronized (LRU) {
            return LRU.get(key);
        }
    }

    private static void putInLru(String key, CachedSlide cs) {
        synchronized (LRU) {
            LRU.put(key, cs);
            if (!cs.lazyRustBacked) {
                int heavyCount = 0;
                for (CachedSlide v : LRU.values()) {
                    if (!v.lazyRustBacked)
                        heavyCount++;
                }
                if (heavyCount > MAX_HEAVY_ENTRIES) {
                    Iterator<Map.Entry<String, CachedSlide>> it = LRU.entrySet().iterator();
                    while (it.hasNext() && heavyCount > MAX_HEAVY_ENTRIES) {
                        Map.Entry<String, CachedSlide> e = it.next();
                        if (!e.getValue().lazyRustBacked && !e.getKey().equals(key)) {
                            it.remove();
                            heavyCount--;
                        }
                    }
                }
            }
        }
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
     * Non-blocking, zero-I/O cache lookup for the JavaFX Application Thread.
     * Returns the cached {@link ImageData} if warm for the current project epoch, or {@code null} on a miss.
     */
    public static ImageData<BufferedImage> getIfCached(ProjectImageEntry<BufferedImage> entry) {
        if (!ENABLED || !RustCore.isAvailable() || entry == null)
            return null;
        String key = entryKey(entry);
        CachedSlide hit = getFromLru(key);
        if (hit != null && hit.epoch == PROJECT_EPOCH.get()) {
            logger.debug("RustSlideCache INSTANT HIT for {}", entry.getImageName());
            return hit.imageData;
        }
        return null;
    }

    /**
     * Read {@link ImageData} for a project entry, hitting the warm LRU cache, joining an actively-running load,
     * or loading immediately on the caller thread without queueing behind background preloads.
     */
    public static ImageData<BufferedImage> getOrLoad(ProjectImageEntry<BufferedImage> entry) throws IOException {
        noteUserInteraction();
        if (!ENABLED || !RustCore.isAvailable() || entry == null) {
            return entry == null ? null : entry.readImageData();
        }
        long myEpoch = PROJECT_EPOCH.get();
        String key = entryKey(entry);
        long[] stamp = fileStamp(entry);

        // 1. Check warm LRU cache
        CachedSlide hit = getFromLru(key);
        if (hit != null && hit.qpdataMtime == stamp[0] && hit.qpdataSize == stamp[1]) {
            logger.debug("RustSlideCache HIT for {}", entry.getImageName());
            return hit.imageData;
        }

        // 2. Join ONLY if another worker is actively loading this exact slide right now
        CompletableFuture<CachedSlide> active = IN_FLIGHT.get(key);
        if (active != null) {
            try {
                CachedSlide prefetched = active.get();
                if (prefetched != null && prefetched.qpdataMtime == stamp[0] && prefetched.qpdataSize == stamp[1]) {
                    logger.debug("RustSlideCache ACTIVE-JOIN HIT for {}", entry.getImageName());
                    if (PROJECT_EPOCH.get() == myEpoch) {
                        putInLru(key, prefetched);
                    }
                    return prefetched.imageData;
                }
            } catch (Exception ignored) {}
        }

        // 3. Load immediately on caller thread; register in IN_FLIGHT while actively running
        CompletableFuture<CachedSlide> myFuture = new CompletableFuture<>();
        CompletableFuture<CachedSlide> raced = IN_FLIGHT.putIfAbsent(key, myFuture);
        if (raced != null) {
            try {
                CachedSlide prefetched = raced.get();
                if (prefetched != null && prefetched.qpdataMtime == stamp[0] && prefetched.qpdataSize == stamp[1]) {
                    if (PROJECT_EPOCH.get() == myEpoch) {
                        putInLru(key, prefetched);
                    }
                    return prefetched.imageData;
                }
            } catch (Exception ignored) {}
        }

        try {
            ImageData<BufferedImage> loaded = entry.readImageData();
            if (loaded != null) {
                // Always schedule R*-tree warming upon load so an unwarmed slide never sits in LRU even if superseded
                warmLazyRtreeAsync(loaded, true);
                CachedSlide cs = new CachedSlide(loaded, stamp[0], stamp[1], isLazyRustBacked(loaded), myEpoch);
                if (PROJECT_EPOCH.get() == myEpoch) {
                    putInLru(key, cs);
                }
                myFuture.complete(cs);
                return loaded;
            }
            myFuture.complete(null);
            return null;
        } catch (IOException e) {
            myFuture.complete(null);
            throw e;
        } catch (Throwable t) {
            myFuture.complete(null);
            throw t;
        } finally {
            if (!myFuture.isDone()) {
                myFuture.complete(null);
            }
            IN_FLIGHT.remove(key, myFuture);
        }
    }

    /**
     * Invalidate cache entry (call after saving changes to an entry).
     */
    public static void invalidate(ProjectImageEntry<BufferedImage> entry) {
        if (entry == null) return;
        String key = entryKey(entry);
        synchronized (LRU) {
            LRU.remove(key);
        }
        IN_FLIGHT.remove(key);
    }

    /**
     * Project-wide background preloader.
     * <p>
     * Returns immediately on the caller (JavaFX) thread with zero SMB I/O or {@code stat()} calls.
     * On the single {@code MIN_PRIORITY} daemon thread:
     * <ul>
     *   <li>Slides with an existing local NVMe {@code .qprust} sidecar are warmed into {@code LRU} + TIFF overview</li>
     *   <li>Cold slides (no local {@code .qprust} sidecar) NEVER trigger {@code readImageData()}; only up to
     *       {@code MAX_COLD_OVERVIEW_PRELOAD} slides warm lightweight TIFF headers/overviews into local NVMe {@code .qpov}
     *       when the user has been idle for &ge; 1500 ms</li>
     * </ul>
     */
    public static void preloadProject(Project<BufferedImage> project) {
        final long myEpoch = PROJECT_EPOCH.incrementAndGet();
        PREFETCH_GEN.incrementAndGet();
        synchronized (LRU) {
            LRU.clear();
        }
        IN_FLIGHT.clear();
        WARMED_COLD_OVERVIEWS.clear();
        synchronized (FOREGROUND_IDLE_LOCK) {
            FOREGROUND_IDLE_LOCK.notifyAll();
        }
        if (!ENABLED || !RustCore.isAvailable() || project == null)
            return;

        // Snapshot entry list in memory only — zero SMB stat() or sorting on FX thread!
        final List<ProjectImageEntry<BufferedImage>> entries = new ArrayList<>(project.getImageList());
        if (entries.isEmpty())
            return;

        PROJECT_PRELOAD_POOL.execute(() -> {
            try {
                runProjectPreloadLoop(entries, myEpoch);
            } catch (Throwable t) {
                logger.warn("Background project preload terminated with error: {}", t.toString(), t);
            }
        });
    }

    private static void runProjectPreloadLoop(List<ProjectImageEntry<BufferedImage>> entries, long myEpoch) {
        int warmLoaded = 0;
        int warmLimit = Math.min(MAX_PROJECT_PRELOAD, MAX_ENTRIES);
        logger.debug("Starting background project preload scan for {} slides (warmCap={})",
                entries.size(), warmLimit);

        for (ProjectImageEntry<BufferedImage> entry : entries) {
            if (!waitUntilUserIdle(myEpoch))
                return;

            try {
                String key = entryKey(entry);
                long[] stamp = fileStamp(entry);
                if (!waitUntilUserIdle(myEpoch))
                    return;

                CachedSlide existing = getFromLru(key);
                if (existing != null && existing.qpdataMtime == stamp[0] && existing.qpdataSize == stamp[1]) {
                    warmLoaded++;
                    continue;
                }

                if (hasLocalSidecar(entry, stamp)) {
                    if (warmLoaded < warmLimit) {
                        if (loadActiveSlide(entry, key, stamp, myEpoch, null, null)) {
                            warmLoaded++;
                        }
                    } else if (!WARMED_COLD_OVERVIEWS.contains(key)) {
                        if (warmColdTiffOverviewOnly(entry, key, null, null)) {
                            WARMED_COLD_OVERVIEWS.add(key);
                        }
                    }
                } else {
                    // Cold slide: first warm lightweight TIFF overview into local NVMe .qpov (if not yet warmed)
                    if (!WARMED_COLD_OVERVIEWS.contains(key)) {
                        if (warmColdTiffOverviewOnly(entry, key, null, null)) {
                            WARMED_COLD_OVERVIEWS.add(key);
                        }
                    }
                    if (!waitUntilUserIdle(myEpoch))
                        return;
                    // Pure native Rust transcode (< 5 MB Java heap, NEVER Java ObjectInputStream fallback)
                    if (stamp[1] >= 0L && shouldBackgroundTranscode(stamp[1])) {
                        Path ep = entry.getEntryPath();
                        if (ep != null && RustQpDataCodec.transcodeIfMissing(ep.resolve("data.qpdata"), stamp[1], stamp[0])) {
                            if (!waitUntilUserIdle(myEpoch))
                                return;
                            if (warmLoaded < warmLimit && loadActiveSlide(entry, key, stamp, myEpoch, null, null)) {
                                warmLoaded++;
                            }
                        }
                    }
                }
            } catch (Throwable t) {
                logger.warn("Background preload failed for {}: {}", entry.getImageName(), t.toString());
            }
        }
    }

    private static boolean waitWhileForegroundBusy(long expectedEpoch) {
        while (PROJECT_EPOCH.get() == expectedEpoch) {
            if (!isForegroundBusy())
                return true;
            synchronized (FOREGROUND_IDLE_LOCK) {
                if (!isForegroundBusy() || PROJECT_EPOCH.get() != expectedEpoch)
                    return PROJECT_EPOCH.get() == expectedEpoch;
                try {
                    FOREGROUND_IDLE_LOCK.wait(100L);
                } catch (InterruptedException ignored) {
                    Thread.currentThread().interrupt();
                    return false;
                }
            }
        }
        return false;
    }

    private static boolean waitWhileForegroundBusyForPrefetch(long expectedEpoch, long expectedGen) {
        while (PROJECT_EPOCH.get() == expectedEpoch && PREFETCH_GEN.get() == expectedGen) {
            if (isForegroundBusy()) {
                synchronized (FOREGROUND_IDLE_LOCK) {
                    if (isForegroundBusy()
                            && PROJECT_EPOCH.get() == expectedEpoch
                            && PREFETCH_GEN.get() == expectedGen) {
                        try {
                            FOREGROUND_IDLE_LOCK.wait(100L);
                        } catch (InterruptedException ignored) {
                            Thread.currentThread().interrupt();
                            return false;
                        }
                    }
                }
                continue;
            }
            long last = lastUserInteractionNanos;
            if (last != 0L) {
                long sinceUserMs = (System.nanoTime() - last) / 1_000_000L;
                if (sinceUserMs < PREFETCH_IDLE_YIELD_MS) {
                    long waitMs = Math.min(200L, PREFETCH_IDLE_YIELD_MS - sinceUserMs);
                    synchronized (FOREGROUND_IDLE_LOCK) {
                        if (PROJECT_EPOCH.get() != expectedEpoch || PREFETCH_GEN.get() != expectedGen)
                            return false;
                        try {
                            FOREGROUND_IDLE_LOCK.wait(Math.max(10L, waitMs));
                        } catch (InterruptedException ignored) {
                            Thread.currentThread().interrupt();
                            return false;
                        }
                    }
                    continue;
                }
            }
            if (!isForegroundBusy())
                return true;
        }
        return false;
    }

    private static boolean waitUntilUserIdle(long myEpoch) {
        while (PROJECT_EPOCH.get() == myEpoch) {
            if (!waitWhileForegroundBusy(myEpoch))
                return false;
            if (PREFETCH_ACTIVE.get() > 0) {
                synchronized (FOREGROUND_IDLE_LOCK) {
                    if (PREFETCH_ACTIVE.get() > 0 && PROJECT_EPOCH.get() == myEpoch) {
                        try {
                            FOREGROUND_IDLE_LOCK.wait(100L);
                        } catch (InterruptedException ignored) {
                            Thread.currentThread().interrupt();
                            return false;
                        }
                    }
                }
                continue;
            }
            long last = lastUserInteractionNanos;
            if (last == 0L) {
                if (!isForegroundBusy() && PREFETCH_ACTIVE.get() <= 0)
                    return true;
                continue;
            }
            long sinceUserMs = (System.nanoTime() - last) / 1_000_000L;
            if (sinceUserMs >= PROJECT_PRELOAD_IDLE_YIELD_MS) {
                if (!isForegroundBusy() && PREFETCH_ACTIVE.get() <= 0)
                    return true;
                continue;
            }
            long sleepMs = Math.min(200L, PROJECT_PRELOAD_IDLE_YIELD_MS - sinceUserMs);
            try {
                Thread.sleep(Math.max(10L, sleepMs));
            } catch (InterruptedException ignored) {
                Thread.currentThread().interrupt();
                return false;
            }
        }
        return false;
    }

    /**
     * Trigger background prefetch of immediate adjacent slides ({@code i+1}, {@code i+2}, {@code i-1} in priority order),
     * pre-transcoding cold {@code .qpdata} files purely in native Rust (&lt; 5 MB Java heap), warming R*-tree + {@code .qpov}
     * overview + channel stats, and optionally pre-compositing display-ready RGB thumbnails using an immutable display snapshot.
     * <p>
     * Never performs SMB {@code stat()} on the caller thread, never falls back to eager Java {@code ObjectInputStream}
     * in the background, and pauses immediately whenever a foreground slide load is active.
     */
    public static void prefetchNeighbors(Project<BufferedImage> project, ProjectImageEntry<BufferedImage> current) {
        prefetchNeighbors(project, current, null, null);
    }

    public static void prefetchNeighbors(
            Project<BufferedImage> project,
            ProjectImageEntry<BufferedImage> current,
            String displaySig,
            Function<RustTiffImageServer, BufferedImage> precompositeFn) {
        final long myGen = PREFETCH_GEN.incrementAndGet();
        synchronized (FOREGROUND_IDLE_LOCK) {
            FOREGROUND_IDLE_LOCK.notifyAll();
        }
        if (!ENABLED || !RustCore.isAvailable() || project == null || current == null)
            return;
        final long myEpoch = PROJECT_EPOCH.get();
        List<ProjectImageEntry<BufferedImage>> list = project.getImageList();
        int idx = list.indexOf(current);
        if (idx < 0)
            return;

        // Exact priority order: i+1, i+2, i-1
        int[] offsets = new int[] { 1, 2, -1 };
        List<ProjectImageEntry<BufferedImage>> neighbors = new ArrayList<>(3);
        for (int d : offsets) {
            int j = idx + d;
            if (j >= 0 && j < list.size()) {
                neighbors.add(list.get(j));
            }
        }
        if (neighbors.isEmpty())
            return;

        for (ProjectImageEntry<BufferedImage> neighbor : neighbors) {
            PREFETCH_POOL.execute(() -> {
                if (PROJECT_EPOCH.get() != myEpoch || PREFETCH_GEN.get() != myGen)
                    return;
                try {
                    prefetchOneNeighbor(neighbor, myEpoch, myGen, displaySig, precompositeFn);
                } catch (Throwable t) {
                    logger.warn("Neighbor prefetch failed for {}: {}", neighbor.getImageName(), t.toString());
                }
            });
        }
    }

    private static void prefetchOneNeighbor(
            ProjectImageEntry<BufferedImage> entry,
            long myEpoch,
            long myGen,
            String displaySig,
            Function<RustTiffImageServer, BufferedImage> precompositeFn) {
        if (!waitWhileForegroundBusyForPrefetch(myEpoch, myGen))
            return;

        PREFETCH_ACTIVE.incrementAndGet();
        try {
            String key = entryKey(entry);
            long[] stamp = fileStamp(entry);
            if (!waitWhileForegroundBusyForPrefetch(myEpoch, myGen))
                return;

            CachedSlide existing = getFromLru(key);
            if (existing != null && existing.qpdataMtime == stamp[0] && existing.qpdataSize == stamp[1]) {
                warmLazyRtree(existing.imageData);
                if (displaySig != null && precompositeFn != null
                        && existing.imageData.getServer() instanceof RustTiffImageServer rustServer
                        && isOverviewWithinPixelLimit(rustServer)) {
                    try {
                        precompositeFn.apply(rustServer);
                    } catch (Throwable t) {
                        logger.warn("RGB overview precomposite failed for {}: {}", entry.getImageName(), t.toString());
                    }
                }
                return;
            }

            boolean hasSidecar = hasLocalSidecar(entry, stamp);
            if (!hasSidecar && stamp[1] >= 0L && shouldBackgroundTranscode(stamp[1])) {
                if (!waitWhileForegroundBusyForPrefetch(myEpoch, myGen))
                    return;
                Path ep = entry.getEntryPath();
                if (ep != null) {
                    // Pure native Rust transcode only — NEVER fall back to eager Java ObjectInputStream in background!
                    hasSidecar = RustQpDataCodec.transcodeIfMissing(ep.resolve("data.qpdata"), stamp[1], stamp[0]);
                }
            }

            if (!waitWhileForegroundBusyForPrefetch(myEpoch, myGen))
                return;

            if (hasSidecar) {
                loadActiveSlide(entry, key, stamp, myEpoch, displaySig, precompositeFn);
            } else {
                // Transcode declined or unavailable: warm TIFF overview + optional RGB thumb only
                if (warmColdTiffOverviewOnly(entry, key, displaySig, precompositeFn)) {
                    WARMED_COLD_OVERVIEWS.add(key);
                }
            }
        } finally {
            if (PREFETCH_ACTIVE.decrementAndGet() == 0) {
                synchronized (FOREGROUND_IDLE_LOCK) {
                    FOREGROUND_IDLE_LOCK.notifyAll();
                }
            }
        }
    }

    /**
     * Load a warm-sidecar slide into LRU while registering it in {@code IN_FLIGHT} ONLY for the duration of active execution.
     * <p>
     * INVARIANT (prevents AB-BA deadlock with {@link #getOrLoad(ProjectImageEntry)}):
     * Any wait on foreground-busy state MUST happen strictly BEFORE publishing {@code myFuture} to {@code IN_FLIGHT}.
     * Once published in {@code IN_FLIGHT}, this method runs straight to completion without blocking on
     * {@code FOREGROUND_ACTIVE_LOADS} or {@code FOREGROUND_IO_ACTIVE}.
     */
    static boolean loadActiveSlide(
            ProjectImageEntry<BufferedImage> entry,
            String key,
            long[] stamp,
            long myEpoch,
            String displaySig,
            Function<RustTiffImageServer, BufferedImage> precompositeFn) {
        if (!waitWhileForegroundBusy(myEpoch))
            return false;

        CompletableFuture<CachedSlide> myFuture = new CompletableFuture<>();
        if (IN_FLIGHT.putIfAbsent(key, myFuture) != null) {
            // Another worker or foreground thread is already actively loading this exact slide
            return false;
        }

        try {
            if (PROJECT_EPOCH.get() != myEpoch) {
                myFuture.complete(null);
                return false;
            }
            long t0 = System.nanoTime();
            ImageData<BufferedImage> data = entry.readImageData();
            if (data != null) {
                if (PROJECT_EPOCH.get() != myEpoch) {
                    myFuture.complete(null);
                    return false;
                }
                // Warm Rust R*-tree off-FX so qupath_store_has_any() never stalls on FX thread
                warmLazyRtree(data);

                ImageServer<BufferedImage> server = data.getServer();
                if (server instanceof RustTiffImageServer rustServer) {
                    if (isOverviewWithinPixelLimit(rustServer)) {
                        int z = server.nZSlices() / 2;
                        int t = 0;
                        rustServer.preloadOverview(z, t);
                        rustServer.getOrComputeChannelStats(z, t, 0.01);
                        WARMED_COLD_OVERVIEWS.add(key);
                        if (displaySig != null && precompositeFn != null) {
                            precompositeFn.apply(rustServer);
                        }
                    }
                } else if (server != null) {
                    int lvl = server.nResolutions() - 1;
                    double ds = server.getDownsampleForResolution(lvl);
                    long totalPx = (long) server.getWidth() * (long) server.getHeight();
                    if (totalPx > 8_000_000L && ds <= 1.0) {
                        ds = Math.max(1.0, Math.max(server.getWidth(), server.getHeight()) / 1000.0);
                    }
                    var req = RegionRequest.createInstance(
                            server.getPath(), ds, 0, 0, server.getWidth(), server.getHeight(),
                            server.nZSlices() / 2, 0);
                    server.readRegion(req);
                }

                CachedSlide cs = new CachedSlide(data, stamp[0], stamp[1], isLazyRustBacked(data), myEpoch);
                if (PROJECT_EPOCH.get() == myEpoch) {
                    putInLru(key, cs);
                    myFuture.complete(cs);
                    logger.debug("Prefetched warm-sidecar slide {} in {} ms",
                            entry.getImageName(), String.format("%.1f", (System.nanoTime() - t0) / 1e6));
                    return true;
                }
            }
            myFuture.complete(null);
            return false;
        } catch (Throwable t) {
            myFuture.complete(null);
            logger.warn("Background slide load failed for {}: {}", entry.getImageName(), t.toString());
            return false;
        } finally {
            if (!myFuture.isDone()) {
                myFuture.complete(null);
            }
            IN_FLIGHT.remove(key, myFuture);
        }
    }

    /**
     * Warm ONLY the Rust TIFF header, off-heap overview, and local NVMe {@code .qpov} cache for a cold slide
     * without touching {@code data.qpdata} or opening Bio-Formats.
     */
    private static boolean warmColdTiffOverviewOnly(
            ProjectImageEntry<BufferedImage> entry,
            String key,
            String displaySig,
            Function<RustTiffImageServer, BufferedImage> precompositeFn) {
        try {
            var builder = entry.getServerBuilder();
            URI uri = null;
            String[] args = new String[0];
            if (builder instanceof DefaultImageServerBuilder<BufferedImage> defBuilder) {
                uri = defBuilder.getURI();
                String[] a = defBuilder.getArgs();
                if (a != null) args = a;
            } else {
                var uris = entry.getURIs();
                if (uris != null && uris.size() == 1) {
                    uri = uris.iterator().next();
                }
            }
            if (uri == null)
                return false;

            try (RustTiffImageServer rustServer = RustTiffImageServer.tryOpen(uri, args)) {
                if (rustServer != null && isOverviewWithinPixelLimit(rustServer)) {
                    int z = rustServer.nZSlices() / 2;
                    int t = 0;
                    rustServer.preloadOverview(z, t);
                    rustServer.getOrComputeChannelStats(z, t, 0.01);
                    if (displaySig != null && precompositeFn != null) {
                        precompositeFn.apply(rustServer);
                    }
                    return true;
                }
            }
        } catch (Throwable t) {
            logger.warn("Cold TIFF overview warmup skipped for {}: {}", entry.getImageName(), t.toString());
        }
        return false;
    }

    public static void clear() {
        PROJECT_EPOCH.incrementAndGet();
        PREFETCH_GEN.incrementAndGet();
        synchronized (LRU) {
            LRU.clear();
        }
        RGB_THUMB_LRU.clear();
        IN_FLIGHT.clear();
        WARMED_COLD_OVERVIEWS.clear();
        synchronized (FOREGROUND_IDLE_LOCK) {
            FOREGROUND_IDLE_LOCK.notifyAll();
        }
    }
}
