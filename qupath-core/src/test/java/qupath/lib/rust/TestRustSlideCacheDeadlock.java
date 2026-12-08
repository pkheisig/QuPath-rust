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

import org.junit.jupiter.api.AfterEach;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.projects.ProjectImageEntry;

import java.awt.image.BufferedImage;
import java.lang.reflect.Proxy;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.Future;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicInteger;

import static org.junit.jupiter.api.Assertions.*;

/**
 * Targeted concurrency tests for {@link RustSlideCache}:
 * verifies that concurrent {@code loadActiveSlide} + {@code beginForegroundLoad} + {@code getOrLoad}
 * cannot AB-BA deadlock, and verifies combined foreground load/IO refcounting.
 */
class TestRustSlideCacheDeadlock {

    @AfterEach
    void cleanup() {
        RustSlideCache.clear();
    }

    @SuppressWarnings("unchecked")
    private static ProjectImageEntry<BufferedImage> stubEntry(
            Path entryDir, String id, String name, ThrowingSupplier<ImageData<BufferedImage>> reader) {
        return (ProjectImageEntry<BufferedImage>) Proxy.newProxyInstance(
                ProjectImageEntry.class.getClassLoader(),
                new Class<?>[] { ProjectImageEntry.class },
                (proxy, method, args) -> switch (method.getName()) {
                    case "getEntryPath" -> entryDir;
                    case "getID" -> id;
                    case "getImageName" -> name;
                    case "readImageData" -> reader.get();
                    case "equals" -> proxy == args[0];
                    case "hashCode" -> System.identityHashCode(proxy);
                    case "toString" -> "StubEntry[" + id + "]";
                    default -> throw new UnsupportedOperationException("Unexpected call: " + method.getName());
                });
    }

    @FunctionalInterface
    private interface ThrowingSupplier<T> {
        T get() throws Exception;
    }

    @Test
    void testLoadActiveSlideAndForegroundGetOrLoadNoDeadlock(@TempDir Path tempDir) throws Exception {
        RustSlideCache.clear();
        Path qpdata = tempDir.resolve("data.qpdata");
        Files.writeString(qpdata, "test-qpdata");
        long mtime = Files.getLastModifiedTime(qpdata).toMillis();
        long size = Files.size(qpdata);

        var server = new WrappedBufferedImageServer("deadlock-test", new BufferedImage(32, 32, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> expected = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);

        CountDownLatch enteredRead = new CountDownLatch(1);
        CountDownLatch fgStarted = new CountDownLatch(1);
        AtomicInteger readCount = new AtomicInteger(0);

        ProjectImageEntry<BufferedImage> entry = stubEntry(tempDir, "slide-1", "slide-1.ome.tif", () -> {
            readCount.incrementAndGet();
            enteredRead.countDown();
            // Wait until foreground thread has called beginForegroundLoad() and is attempting getOrLoad()
            assertTrue(fgStarted.await(3, TimeUnit.SECONDS), "Foreground thread should start");
            return expected;
        });

        String key = RustSlideCache.entryKey(entry);
        long epoch = RustSlideCache.currentEpoch();
        long[] stamp = new long[] { mtime, size };

        ExecutorService exec = Executors.newFixedThreadPool(2);
        try {
            // Thread 1: background loadActiveSlide publishes IN_FLIGHT future, then runs readImageData()
            Future<Boolean> bgFuture = exec.submit(() ->
                    RustSlideCache.loadActiveSlide(entry, key, stamp, epoch, null, null));

            assertTrue(enteredRead.await(3, TimeUnit.SECONDS), "Background loadActiveSlide should enter readImageData");

            // Thread 2: foreground slide open increments FOREGROUND_ACTIVE_LOADS and joins IN_FLIGHT via getOrLoad()
            Future<ImageData<BufferedImage>> fgFuture = exec.submit(() -> {
                RustSlideCache.beginForegroundLoad();
                try {
                    fgStarted.countDown();
                    return RustSlideCache.getOrLoad(entry);
                } finally {
                    RustSlideCache.endForegroundLoad();
                }
            });

            // Both threads must finish promptly without AB-BA deadlock
            Boolean bgOk = bgFuture.get(5, TimeUnit.SECONDS);
            ImageData<BufferedImage> fgLoaded = fgFuture.get(5, TimeUnit.SECONDS);

            assertTrue(Boolean.TRUE.equals(bgOk), "Background loadActiveSlide should succeed");
            assertSame(expected, fgLoaded, "Foreground getOrLoad should receive the loaded ImageData");
            if (RustCore.isAvailable()) {
                assertEquals(1, readCount.get(), "Foreground getOrLoad should join IN_FLIGHT instead of double-reading");
            }
        } finally {
            exec.shutdownNow();
        }
    }

    @Test
    void testForegroundLoadAndIoCombinedRefcount() {
        assertFalse(RustSlideCache.isForegroundBusy());
        assertFalse(RustSlideCache.isForegroundLoadActive());

        RustSlideCache.beginForegroundLoad();
        assertTrue(RustSlideCache.isForegroundLoadActive());
        assertTrue(RustSlideCache.isForegroundBusy());

        RustSlideCache.beginForegroundIo();
        assertTrue(RustSlideCache.isForegroundBusy());

        RustSlideCache.endForegroundLoad();
        assertFalse(RustSlideCache.isForegroundLoadActive());
        // Still busy because foreground tile I/O is active
        assertTrue(RustSlideCache.isForegroundBusy());

        RustSlideCache.endForegroundIo();
        assertFalse(RustSlideCache.isForegroundBusy());
    }
}
