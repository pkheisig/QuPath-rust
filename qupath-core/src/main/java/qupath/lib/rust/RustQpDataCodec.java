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

import com.google.gson.Gson;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.io.WKBReader;
import org.locationtech.jts.io.WKBWriter;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.color.ColorDeconvolutionStains;
import qupath.lib.geom.Point2;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.ImageServerBuilder.ServerBuilder;
import qupath.lib.io.GsonTools;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.objects.PathAnnotationObject;
import qupath.lib.objects.PathCellObject;
import qupath.lib.objects.PathDetectionObject;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.PathRootObject;
import qupath.lib.objects.PathTileObject;
import qupath.lib.objects.TMACoreObject;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.plugins.workflow.Workflow;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.EllipseROI;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.LineROI;
import qupath.lib.roi.PointsROI;
import qupath.lib.roi.PolygonROI;
import qupath.lib.roi.PolylineROI;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.RectangleROI;
import qupath.lib.roi.interfaces.ROI;

import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Cleaner;
import java.nio.ByteBuffer;
import java.nio.ByteOrder;
import java.nio.channels.FileChannel;
import java.nio.charset.StandardCharsets;
import java.nio.file.AtomicMoveNotSupportedException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.StandardCopyOption;
import java.nio.file.StandardOpenOption;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Lossless binary columnar sidecar cache ({@code .qprust}) for QuPath {@code .qpdata} files.
 * <p>
 * Validated automatically against {@code data.qpdata} size + mtime. Provides:
 * <ul>
 *   <li>Memory-mapped zero-copy vertices ({@code RustVertices}) and measurements ({@link RustMeasurementList})</li>
 *   <li>Pre-warmable off-heap Rust R*-tree spatial index</li>
 *   <li>Async background sidecar creation on cold {@code .qpdata} loads so subsequent file steps are near-instant</li>
 * </ul>
 */
public final class RustQpDataCodec {

    private static final Logger logger = LoggerFactory.getLogger(RustQpDataCodec.class);
    private static final Cleaner CLEANER = Cleaner.create();

    private static final ExecutorService WRITER_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "qupath-qprust-writer");
        t.setDaemon(true);
        t.setPriority(Thread.MIN_PRIORITY);
        return t;
    });

    private static final ExecutorService RTREE_WARM_POOL = Executors.newSingleThreadExecutor(r -> {
        Thread t = new Thread(r, "qupath-qprust-rtree-warm");
        t.setDaemon(true);
        t.setPriority(Thread.MIN_PRIORITY);
        return t;
    });

    private static final int MAX_PENDING_ASYNC_WRITES = 2;
    private static final double ASYNC_WRITE_HEAP_LIMIT_RATIO = 0.70;
    private record PendingAsyncWrite(Path qpdataPath, java.lang.ref.WeakReference<ImageData<?>> imageDataRef) {}
    private static final Object PENDING_WRITE_LOCK = new Object();
    private static final java.util.ArrayDeque<PendingAsyncWrite> PENDING_WRITES = new java.util.ArrayDeque<>(MAX_PENDING_ASYNC_WRITES + 1);
    private static boolean writerDrainActive = false;

    private static void scheduleWarmRtree(StoreSession session) {
        java.lang.ref.WeakReference<StoreSession> ref = new java.lang.ref.WeakReference<>(session);
        RTREE_WARM_POOL.execute(() -> {
            StoreSession s = ref.get();
            if (s == null)
                return;
            try {
                RustCore.storeWarmRtree(s.handle);
            } finally {
                java.lang.ref.Reference.reachabilityFence(s);
            }
        });
    }

    // Kind constants matching src/qpdata.rs
    public static final byte KIND_ROOT = 0;
    public static final byte KIND_ANNOTATION = 1;
    public static final byte KIND_DETECTION = 2;
    public static final byte KIND_CELL = 3;
    public static final byte KIND_TILE = 4;
    public static final byte KIND_TMA = 5;

    // ROI kind constants matching src/qpdata.rs
    public static final byte ROI_NONE = 0;
    public static final byte ROI_POLYGON = 1;
    public static final byte ROI_RECTANGLE = 2;
    public static final byte ROI_ELLIPSE = 3;
    public static final byte ROI_LINE = 4;
    public static final byte ROI_POINTS = 5;
    public static final byte ROI_POLYLINE = 6;
    public static final byte ROI_WKB_GEOMETRY = 7;

    /**
     * Retains the native mmap handle alive for as long as any ROI/MeasurementList/Hierarchy references it.
     */
    public static final class StoreSession {
        public final long handle;
        public final RustCore.StoreView view;
        private final Cleaner.Cleanable cleanable;

        StoreSession(long handle, RustCore.StoreView view) {
            this.handle = handle;
            this.view = view;
            long h = handle;
            this.cleanable = CLEANER.register(this, () -> RustCore.storeClose(h));
        }
    }

    private static final class ClassEntry {
        String name;
        Integer color;
    }

    private static final class LazyNonDetDto {
        int idx;
        int parent;
        int lazy_det_children;
    }

    private static final class LazySummaryDto {
        int n_total;
        int n_detections;
        boolean has_named_det;
        boolean has_nested_det;
        List<LazyNonDetDto> non_det;
    }

    private static final class MetaJson {
        String imageType;
        String serverBuilderJson;
        String stainsJson;
        String workflowJson;
        Map<String, Object> properties;
        String serializedPropertiesBase64;
        List<ClassEntry> classes;
        List<List<String>> measSchemas;
        List<String> names;
        List<Map<String, String>> metadatas;
    }

    private static final java.util.Set<Path> WRITING_IN_FLIGHT = java.util.concurrent.ConcurrentHashMap.newKeySet();

    private RustQpDataCodec() {}

    public static Path sidecarPath(Path qpdataPath) {
        return qpdataPath.resolveSibling(qpdataPath.getFileName().toString() + ".qprust");
    }

    private static final boolean SIBLING_SIDECAR = Boolean.getBoolean("qupath.rust.siblingSidecar");
    private static final boolean LAZY_HIERARCHY = !"false".equalsIgnoreCase(System.getProperty("qupath.rust.lazyHierarchy", "true"));
    private static final int LAZY_DETECTION_THRESHOLD = Integer.getInteger("qupath.rust.lazyThreshold", 2000);

    /**
     * Resolve the local NVMe cache path for a {@code .qpdata} file's {@code .qprust} sidecar.
     */
    public static Path localCacheSidecarPath(Path qpdataPath, long srcSize, long srcMtime) {
        String p = RustCore.cacheQprustPath(qpdataPath.toAbsolutePath().normalize().toString(), srcSize, srcMtime);
        return (p != null && !p.isEmpty()) ? Path.of(p) : null;
    }

    private static Path resolveSidecarForRead(Path qpdataPath, long srcSize, long srcMtime) {
        // NEVER stat or mmap sibling .qprust files on SMB/network shares unless explicitly enabled
        if (!SIBLING_SIDECAR) {
            Path local = localCacheSidecarPath(qpdataPath, srcSize, srcMtime);
            return (local != null && Files.isRegularFile(local)) ? local : null;
        }
        Path local = localCacheSidecarPath(qpdataPath, srcSize, srcMtime);
        if (local != null && Files.isRegularFile(local))
            return local;
        Path sibling = sidecarPath(qpdataPath);
        if (Files.isRegularFile(sibling))
            return sibling;
        return null;
    }

    private static Path resolveSidecarForWrite(Path qpdataPath, long srcSize, long srcMtime) {
        if (!SIBLING_SIDECAR) {
            return localCacheSidecarPath(qpdataPath, srcSize, srcMtime);
        }
        return sidecarPath(qpdataPath);
    }

    /**
     * Try loading an {@link ImageData} from a valid {@code .qprust} sidecar (local NVMe cache first, then sibling).
     * Returns {@code null} if unavailable, stale, or not yet generated.
     */
    public static <T> ImageData<T> tryReadSidecar(Path qpdataPath, ImageServer<T> server, ServerBuilder<T> builder) {
        if (!RustCore.isAvailable() || qpdataPath == null)
            return null;

        long t0 = System.nanoTime();
        Path sidecar = null;
        try {
            if (!Files.isRegularFile(qpdataPath))
                return null;
            long srcSize = Files.size(qpdataPath);
            long srcMtime = Files.getLastModifiedTime(qpdataPath).toMillis();
            sidecar = resolveSidecarForRead(qpdataPath, srcSize, srcMtime);
            if (sidecar == null)
                return null;
            long handle = RustCore.storeOpen(sidecar.toAbsolutePath().toString(), srcSize, srcMtime);
            if (handle == 0L)
                return null;

            RustCore.StoreView view = RustCore.storeView(handle);
            String metaStr = RustCore.storeMetaJson(handle);
            if (view == null || metaStr == null) {
                RustCore.storeClose(handle);
                return null;
            }

            StoreSession session = new StoreSession(handle, view);
            Gson gson = GsonTools.getInstance();
            MetaJson meta = gson.fromJson(metaStr, MetaJson.class);
            if (meta == null) {
                return null;
            }

            // Reconstruct PathClasses
            PathClass[] classTable = new PathClass[meta.classes == null ? 0 : meta.classes.size()];
            for (int i = 0; i < classTable.length; i++) {
                ClassEntry ce = meta.classes.get(i);
                if (ce != null && ce.name != null) {
                    PathClass pc = PathClass.fromString(ce.name);
                    if (ce.color != null)
                        pc.setColor(ce.color);
                    classTable[i] = pc;
                }
            }

            // Reconstruct shared MeasurementList schemas
            RustMeasurementList.Schema[] schemas = new RustMeasurementList.Schema[
                    meta.measSchemas == null ? 0 : meta.measSchemas.size()];
            for (int i = 0; i < schemas.length; i++) {
                schemas[i] = new RustMeasurementList.Schema(meta.measSchemas.get(i));
            }

            int nObj = (int) view.nObjects();
            MemorySegment objsSeg = view.objects();
            MemorySegment vertsSeg = view.verts();
            MemorySegment wkbSeg = view.wkb();
            MemorySegment measSeg = view.meas();

            ThreadLocal<WKBReader> tlWkb = ThreadLocal.withInitial(() -> new WKBReader(GeometryTools.getDefaultFactory()));
            final PathClass[] finalClassTable = classTable;
            final RustMeasurementList.Schema[] finalSchemas = schemas;
            final List<String> finalNames = meta.names;
            final List<Map<String, String>> finalMetadatas = meta.metadatas;

            // Fast native Rust summary scan (~2 ms for 1.4M objects, zero large Java array allocations!)
            LazySummaryDto lazySum = null;
            if (LAZY_HIERARCHY && nObj > LAZY_DETECTION_THRESHOLD) {
                String sumJson = RustCore.storeLazySummaryJson(session.handle);
                if (sumJson != null) {
                    lazySum = gson.fromJson(sumJson, LazySummaryDto.class);
                }
            }

            PathObjectHierarchy hierarchy = new PathObjectHierarchy();
            boolean useLazy = lazySum != null
                    && lazySum.n_detections >= LAZY_DETECTION_THRESHOLD
                    && !lazySum.has_nested_det
                    && lazySum.non_det != null;

            if (useLazy) {
                // Warm Rust R*-tree on dedicated low-priority thread (never saturate ForkJoinPool.commonPool())
                scheduleWarmRtree(session);

                Map<Integer, PathObject> nonDetMap = new HashMap<>(Math.max(16, lazySum.non_det.size() * 2));
                for (LazyNonDetDto nd : lazySum.non_det) {
                    PathObject po = reconstructOneObject(
                            nd.idx, objsSeg, vertsSeg, wkbSeg, measSeg, session,
                            finalClassTable, finalSchemas, finalNames, finalMetadatas, tlWkb);
                    nonDetMap.put(nd.idx, po);
                }

                PathObject rootCandidate = nonDetMap.get(0);
                if (rootCandidate instanceof PathRootObject) {
                    long rHi = objsSeg.get(ValueLayout.JAVA_LONG, 0);
                    long rLo = objsSeg.get(ValueLayout.JAVA_LONG, 8);
                    if (rHi != 0L || rLo != 0L) {
                        hierarchy.getRootObject().setIDBits(rHi, rLo);
                    }
                    nonDetMap.put(0, hierarchy.getRootObject());
                }

                Map<Integer, List<PathObject>> nonDetChildren = new HashMap<>();
                for (LazyNonDetDto nd : lazySum.non_det) {
                    if (nd.idx == 0) continue;
                    PathObject parent = nonDetMap.get(nd.parent);
                    PathObject child = nonDetMap.get(nd.idx);
                    if (parent != null && child != null) {
                        nonDetChildren.computeIfAbsent(nd.parent, k -> new ArrayList<>()).add(child);
                    }
                }
                for (var entry : nonDetChildren.entrySet()) {
                    nonDetMap.get(entry.getKey()).attachChildrenFast(entry.getValue().toArray(PathObject[]::new));
                }

                RustLazyHierarchyBacking backing = new RustLazyHierarchyBacking(
                        session, nObj, lazySum.n_detections, lazySum.has_named_det,
                        finalClassTable, finalSchemas, finalNames, finalMetadatas,
                        nonDetMap);
                Runnable materializer = () -> backing.materializeInto(hierarchy);
                for (LazyNonDetDto nd : lazySum.non_det) {
                    if (nd.lazy_det_children > 0) {
                        PathObject parent = nonDetMap.get(nd.idx);
                        if (parent != null) {
                            parent.setLazyDetectionChildren(nd.lazy_det_children, materializer);
                        }
                    }
                }
                hierarchy.attachLazyRustBacking(backing);
                hierarchy.attachRustStoreSparse(session, session.handle, nonDetMap);
            } else {
                PathObject[] objs = new PathObject[nObj];
                int[] parentIdx = new int[nObj];
                // Parallel eager reconstruction across CPU cores from read-only mmap'd CompactObject records
                int chunk = 4096;
                int nChunks = (nObj + chunk - 1) / chunk;
                java.util.stream.IntStream.range(0, nChunks).parallel().forEach(ci -> {
                    int start = ci * chunk;
                    int end = Math.min(nObj, start + chunk);
                    for (int i = start; i < end; i++) {
                        long base = (long) i * RustCore.COMPACT_OBJECT_SIZE;
                        parentIdx[i] = objsSeg.get(ValueLayout.JAVA_INT, base + 16);
                        objs[i] = reconstructOneObject(
                                i, objsSeg, vertsSeg, wkbSeg, measSeg, session,
                                finalClassTable, finalSchemas, finalNames, finalMetadatas, tlWkb);
                    }
                });

                scheduleWarmRtree(session);

                if (nObj > 0 && objs[0] instanceof PathRootObject) {
                    long rHi = objsSeg.get(ValueLayout.JAVA_LONG, 0);
                    long rLo = objsSeg.get(ValueLayout.JAVA_LONG, 8);
                    if (rHi != 0L || rLo != 0L) {
                        hierarchy.getRootObject().setIDBits(rHi, rLo);
                    }
                    objs[0] = hierarchy.getRootObject();
                }

                int[] childCounts = new int[nObj];
                for (int i = 1; i < nObj; i++) {
                    int p = parentIdx[i];
                    if (p >= 0 && p < nObj) childCounts[p]++;
                }
                PathObject[][] childrenByParent = new PathObject[nObj][];
                int[] writeCursor = new int[nObj];
                List<Integer> parentIndices = new ArrayList<>();
                for (int i = 0; i < nObj; i++) {
                    if (childCounts[i] > 0) {
                        childrenByParent[i] = new PathObject[childCounts[i]];
                        parentIndices.add(i);
                    }
                }
                for (int i = 1; i < nObj; i++) {
                    int p = parentIdx[i];
                    if (p >= 0 && p < nObj && childrenByParent[p] != null) {
                        childrenByParent[p][writeCursor[p]++] = objs[i];
                    }
                }
                for (int p : parentIndices) {
                    objs[p].attachChildrenFast(childrenByParent[p]);
                }
                hierarchy.attachRustStore(session, session.handle, objs);
            }

            ImageData.ImageType imgType = ImageData.ImageType.UNSET;
            if (meta.imageType != null) {
                try {
                    imgType = ImageData.ImageType.valueOf(meta.imageType);
                } catch (IllegalArgumentException ignored) {}
            }

            @SuppressWarnings("unchecked")
            ServerBuilder<T> effectiveBuilder = builder;
            if (server == null && effectiveBuilder == null && meta.serverBuilderJson != null && !meta.serverBuilderJson.isEmpty()) {
                effectiveBuilder = (ServerBuilder<T>) gson.fromJson(meta.serverBuilderJson, ServerBuilder.class);
            }
            if (server == null && effectiveBuilder == null) {
                return null;
            }
            ImageData<T> imageData = server != null
                    ? new ImageData<>(server, hierarchy, imgType)
                    : new ImageData<>(effectiveBuilder, hierarchy, imgType);

            if (meta.stainsJson != null && !meta.stainsJson.isEmpty()) {
                var stains = gson.fromJson(meta.stainsJson, ColorDeconvolutionStains.class);
                if (stains != null)
                    imageData.setColorDeconvolutionStains(stains);
            }
            // Clear constructor/setter-generated workflow steps so cached loads restore the exact saved workflow
            imageData.getHistoryWorkflow().clear();
            if (meta.workflowJson != null && !meta.workflowJson.isEmpty()) {
                try {
                    byte[] wfBytes = java.util.Base64.getDecoder().decode(meta.workflowJson);
                    try (var ois = qupath.lib.io.PathIO.createObjectInputStream(new java.io.ByteArrayInputStream(wfBytes))) {
                        Object objWf = ois.readObject();
                        if (objWf instanceof Workflow wf) {
                            imageData.getHistoryWorkflow().addSteps(wf.getSteps());
                        }
                    }
                } catch (Exception ignored) {}
            }
            if (meta.properties != null) {
                for (var e : meta.properties.entrySet()) {
                    imageData.setProperty(e.getKey(), e.getValue());
                }
            }
            if (meta.serializedPropertiesBase64 != null && !meta.serializedPropertiesBase64.isEmpty()) {
                byte[] propBytes = java.util.Base64.getDecoder().decode(meta.serializedPropertiesBase64);
                try (var ois = qupath.lib.io.PathIO.createObjectInputStream(new java.io.ByteArrayInputStream(propBytes))) {
                    Object objProps = ois.readObject();
                    if (objProps instanceof Map<?, ?> propMap) {
                        for (var e : propMap.entrySet()) {
                            if (e.getKey() instanceof String k) {
                                imageData.setProperty(k, e.getValue());
                            }
                        }
                    }
                }
            }
            imageData.setLastSavedPath(qpdataPath.toAbsolutePath().toString(), true);

            double ms = (System.nanoTime() - t0) / 1e6;
            logger.info("Loaded .qprust sidecar {} ({} objects) in {} ms",
                    sidecar.getFileName(), nObj, String.format("%.1f", ms));
            return imageData;
        } catch (Exception e) {
            logger.warn("Failed reading .qprust sidecar {}, falling back to .qpdata: {}", sidecar, e.toString());
            return null;
        }
    }

    private static PathObject reconstructOneObject(
            int i,
            MemorySegment objsSeg, MemorySegment vertsSeg, MemorySegment wkbSeg, MemorySegment measSeg,
            StoreSession session,
            PathClass[] finalClassTable, RustMeasurementList.Schema[] finalSchemas,
            List<String> finalNames, List<Map<String, String>> finalMetadatas,
            ThreadLocal<WKBReader> tlWkb) {
        long base = (long) i * RustCore.COMPACT_OBJECT_SIZE;
        long uuidHi = objsSeg.get(ValueLayout.JAVA_LONG, base);
        long uuidLo = objsSeg.get(ValueLayout.JAVA_LONG, base + 8);
        int clsIdx = objsSeg.get(ValueLayout.JAVA_INT, base + 20);
        int color = objsSeg.get(ValueLayout.JAVA_INT, base + 24);
        int z = objsSeg.get(ValueLayout.JAVA_INT, base + 28);
        int t = objsSeg.get(ValueLayout.JAVA_INT, base + 32);
        int roiOff = objsSeg.get(ValueLayout.JAVA_INT, base + 36);
        int roiLen = objsSeg.get(ValueLayout.JAVA_INT, base + 40);
        int nucOff = objsSeg.get(ValueLayout.JAVA_INT, base + 44);
        int nucLen = objsSeg.get(ValueLayout.JAVA_INT, base + 48);
        int schemaIdx = objsSeg.get(ValueLayout.JAVA_INT, base + 52);
        int measOff = objsSeg.get(ValueLayout.JAVA_INT, base + 56);
        int measLen = objsSeg.get(ValueLayout.JAVA_INT, base + 60);
        float minX = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 64);
        float minY = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 68);
        float maxX = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 72);
        float maxY = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 76);
        float cx = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 80);
        float cy = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 84);
        float area = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 88);
        float perim = objsSeg.get(ValueLayout.JAVA_FLOAT, base + 92);
        byte kind = objsSeg.get(ValueLayout.JAVA_BYTE, base + 96);
        byte roiKind = objsSeg.get(ValueLayout.JAVA_BYTE, base + 97);
        byte nucKind = objsSeg.get(ValueLayout.JAVA_BYTE, base + 98);
        byte objFlags = objsSeg.get(ValueLayout.JAVA_BYTE, base + 99);
        int nameIdx = objsSeg.get(ValueLayout.JAVA_INT, base + 100);
        int metaIdx = objsSeg.get(ValueLayout.JAVA_INT, base + 104);

        PathClass pc = (clsIdx >= 0 && clsIdx < finalClassTable.length) ? finalClassTable[clsIdx] : null;
        MeasurementList ml = (schemaIdx >= 0 && schemaIdx < finalSchemas.length && measLen > 0)
                ? new RustMeasurementList(session, measSeg, measOff, measLen, finalSchemas[schemaIdx])
                : null;

        ImagePlane plane = (z == 0 && t == 0) ? ImagePlane.getDefaultPlane() : ImagePlane.getPlane(z, t);
        ROI roi = null;
        if (roiKind != ROI_NONE) {
            if (roiKind == ROI_WKB_GEOMETRY) {
                try {
                    byte[] bytes = new byte[roiLen];
                    MemorySegment.copy(wkbSeg, ValueLayout.JAVA_BYTE, roiOff, bytes, 0, roiLen);
                    Geometry geom = tlWkb.get().read(bytes);
                    roi = GeometryTools.geometryToROI(geom, plane);
                } catch (Exception e) {
                    throw new RuntimeException(e);
                }
            } else {
                roi = readSimpleRoi(session, vertsSeg, roiKind, roiOff, roiLen, plane,
                        minX, minY, maxX, maxY, cx, cy, area, perim);
            }
        }

        PathObject obj;
        switch (kind) {
            case KIND_ROOT -> obj = new PathRootObject();
            case KIND_ANNOTATION -> {
                obj = PathObjects.createAnnotationObject(roi, pc, ml);
                if ((objFlags & 1) != 0) obj.setLocked(true);
            }
            case KIND_CELL -> {
                ROI nucRoi = null;
                if (nucKind != ROI_NONE) {
                    if (nucKind == ROI_WKB_GEOMETRY) {
                        try {
                            byte[] bytes = new byte[nucLen];
                            MemorySegment.copy(wkbSeg, ValueLayout.JAVA_BYTE, nucOff, bytes, 0, nucLen);
                            nucRoi = GeometryTools.geometryToROI(tlWkb.get().read(bytes), plane);
                        } catch (Exception e) {
                            throw new RuntimeException(e);
                        }
                    } else {
                        nucRoi = readSimpleRoi(session, vertsSeg, nucKind, nucOff, nucLen, plane,
                                Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN, Float.NaN);
                    }
                }
                obj = PathObjects.createCellObject(roi, nucRoi, pc, ml);
            }
            case KIND_TILE -> obj = PathObjects.createTileObject(roi, pc, ml);
            case KIND_DETECTION -> obj = PathObjects.createDetectionObject(roi, pc, ml);
            default -> obj = roi != null ? PathObjects.createDetectionObject(roi, pc, ml) : new PathRootObject();
        }

        if (uuidHi != 0L || uuidLo != 0L) {
            obj.setIDBits(uuidHi, uuidLo);
        }
        if ((objFlags & 2) != 0 && pc == null) {
            obj.setColor(color);
        }
        if (nameIdx >= 0 && finalNames != null && nameIdx < finalNames.size()) {
            obj.setName(finalNames.get(nameIdx));
        }
        if (metaIdx >= 0 && finalMetadatas != null && metaIdx < finalMetadatas.size()) {
            Map<String, String> mm = finalMetadatas.get(metaIdx);
            if (mm != null && !mm.isEmpty()) {
                obj.getMetadata().putAll(mm);
            }
        }
        return obj;
    }

    static void materializeLazyDetections(RustLazyHierarchyBacking backing, PathObjectHierarchy hierarchy) {
        int nObj = backing.nTotalObjects;
        StoreSession session = backing.session;
        RustCore.StoreView view = session.view;
        MemorySegment objsSeg = view.objects();
        MemorySegment vertsSeg = view.verts();
        MemorySegment wkbSeg = view.wkb();
        MemorySegment measSeg = view.meas();
        PathObject[] objs = new PathObject[nObj];
        for (var e : backing.nonDetObjects.entrySet()) {
            objs[e.getKey()] = e.getValue();
        }
        int[] parentIdx = new int[nObj];
        ThreadLocal<WKBReader> tlWkb = ThreadLocal.withInitial(() -> new WKBReader(GeometryTools.getDefaultFactory()));

        int chunk = 4096;
        int nChunks = (nObj + chunk - 1) / chunk;
        java.util.stream.IntStream.range(0, nChunks).parallel().forEach(ci -> {
            int start = ci * chunk;
            int end = Math.min(nObj, start + chunk);
            for (int i = start; i < end; i++) {
                long base = (long) i * RustCore.COMPACT_OBJECT_SIZE;
                parentIdx[i] = objsSeg.get(ValueLayout.JAVA_INT, base + 16);
                if (objs[i] != null) continue;
                objs[i] = reconstructOneObject(
                        i, objsSeg, vertsSeg, wkbSeg, measSeg, session,
                        backing.classTable, backing.schemas, backing.names, backing.metadatas, tlWkb);
            }
        });

        // Bulk-attach newly materialized detections to their non-detection parents
        int[] detCounts = new int[nObj];
        for (int i = 1; i < nObj; i++) {
            if (objs[i] != null && objs[i].isDetection()) {
                int p = parentIdx[i];
                if (p >= 0 && p < nObj) detCounts[p]++;
            }
        }
        PathObject[][] detByParent = new PathObject[nObj][];
        int[] cursor = new int[nObj];
        List<Integer> parents = new ArrayList<>();
        for (int p : backing.nonDetObjects.keySet()) {
            if (detCounts[p] > 0) {
                detByParent[p] = new PathObject[detCounts[p]];
                parents.add(p);
            }
        }
        for (int i = 1; i < nObj; i++) {
            PathObject po = objs[i];
            if (po != null && po.isDetection()) {
                int p = parentIdx[i];
                if (p >= 0 && p < nObj && detByParent[p] != null) {
                    detByParent[p][cursor[p]++] = po;
                }
            }
        }
        for (int p : parents) {
            objs[p].attachChildrenFast(detByParent[p]);
        }
        hierarchy.attachRustStore(session, session.handle, objs);
    }

    private static ROI readSimpleRoi(
            StoreSession session, MemorySegment vertsSeg, byte kind, int off, int len, ImagePlane plane,
            float minX, float minY, float maxX, float maxY, float cx, float cy, float area, float perim) {
        return switch (kind) {
            case ROI_POLYGON -> PolygonROI.createRustBacked(
                    session, vertsSeg, off, len / 2, plane, minX, minY, maxX, maxY, cx, cy, area, perim);
            case ROI_RECTANGLE -> {
                float x = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off);
                float y = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 1);
                float w = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 2);
                float h = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 3);
                yield ROIs.createRectangleROI(x, y, w, h, plane);
            }
            case ROI_ELLIPSE -> {
                float x = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off);
                float y = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 1);
                float w = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 2);
                float h = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 3);
                yield ROIs.createEllipseROI(x, y, w, h, plane);
            }
            case ROI_LINE -> {
                float x1 = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off);
                float y1 = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 1);
                float x2 = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 2);
                float y2 = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 3);
                yield ROIs.createLineROI(x1, y1, x2, y2, plane);
            }
            case ROI_POINTS -> {
                int n = len / 2;
                List<Point2> pts = new ArrayList<>(n);
                for (int i = 0; i < n; i++) {
                    pts.add(new Point2(
                            vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L),
                            vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L + 1L)));
                }
                yield ROIs.createPointsROI(pts, plane);
            }
            case ROI_POLYLINE -> {
                int n = len / 2;
                List<Point2> pts = new ArrayList<>(n);
                for (int i = 0; i < n; i++) {
                    pts.add(new Point2(
                            vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L),
                            vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L + 1L)));
                }
                yield ROIs.createPolylineROI(pts, plane);
            }
            default -> null;
        };
    }

    private static final byte[] QPRUST_MAGIC = "QPRUST01".getBytes(StandardCharsets.US_ASCII);
    private static final int QPRUST_VERSION = 1;
    private static final int FILE_HEADER_SIZE = 128;
    private static final int STREAM_BUF_BYTES = 4 * 1024 * 1024;
    private static final long MAX_U32 = 0xFFFF_FFFFL;

    /**
     * Schedule an asynchronous background write of {@code .qprust} sidecar after a cold {@code .qpdata} load.
     * Uses a bounded weak-reference queue (max 2 latest entries) and skips under heap pressure (&gt;70%)
     * so rapid slide stepping never pins multi-GB {@link ImageData} instances in JVM heap.
     */
    public static void writeSidecarAsync(Path qpdataPath, ImageData<?> imageData) {
        if (!RustCore.isAvailable() || qpdataPath == null || imageData == null)
            return;
        Path norm = qpdataPath.toAbsolutePath().normalize();
        boolean shouldSchedule;
        synchronized (PENDING_WRITE_LOCK) {
            PENDING_WRITES.removeIf(p -> p.qpdataPath().equals(norm) || p.imageDataRef().get() == null);
            while (PENDING_WRITES.size() >= MAX_PENDING_ASYNC_WRITES) {
                PENDING_WRITES.pollFirst();
            }
            PENDING_WRITES.addLast(new PendingAsyncWrite(norm, new java.lang.ref.WeakReference<>(imageData)));
            shouldSchedule = !writerDrainActive;
            if (shouldSchedule) {
                writerDrainActive = true;
            }
        }
        if (shouldSchedule) {
            WRITER_POOL.execute(RustQpDataCodec::drainPendingAsyncWrites);
        }
    }

    private static void drainPendingAsyncWrites() {
        try {
            while (true) {
                PendingAsyncWrite next;
                synchronized (PENDING_WRITE_LOCK) {
                    next = PENDING_WRITES.pollFirst();
                    if (next == null) {
                        writerDrainActive = false;
                        return;
                    }
                }
                ImageData<?> img = next.imageDataRef().get();
                if (img == null) {
                    continue;
                }
                Runtime rt = Runtime.getRuntime();
                long maxMem = rt.maxMemory();
                long usedMem = rt.totalMemory() - rt.freeMemory();
                if (maxMem > 0 && maxMem != Long.MAX_VALUE && usedMem > (long) (maxMem * ASYNC_WRITE_HEAP_LIMIT_RATIO)) {
                    logger.debug("Skipping background .qprust sidecar write for {} due to heap pressure ({} MB / {} MB)",
                            next.qpdataPath(), usedMem / (1024L * 1024L), maxMem / (1024L * 1024L));
                    continue;
                }
                try {
                    writeSidecarSync(next.qpdataPath(), img);
                } catch (Throwable t) {
                    logger.warn("Background .qprust sidecar writer failed for {}: {}", next.qpdataPath(), t.toString());
                }
            }
        } catch (Throwable t) {
            synchronized (PENDING_WRITE_LOCK) {
                writerDrainActive = false;
            }
            logger.warn("Background .qprust sidecar drain aborted: {}", t.toString());
        }
    }

    /**
     * Write {@code .qprust} sidecar synchronously using a streaming 2-pass {@link FileChannel} writer.
     * <p>
     * Uses only a single 4 MB reusable direct {@link ByteBuffer} instead of materializing gigabyte vertex
     * or measurement arrays in Java heap, allowing 1.4M+ cell slides to cache cleanly even on 8 GB PCs.
     */
    public static boolean writeSidecarSync(Path qpdataPath, ImageData<?> imageData) {
        if (!RustCore.isAvailable() || qpdataPath == null || imageData == null)
            return false;
        if (!Files.isRegularFile(qpdataPath))
            return false;
        Path norm = qpdataPath.toAbsolutePath().normalize();
        if (!WRITING_IN_FLIGHT.add(norm))
            return false;

        long t0 = System.nanoTime();
        Path tmp = null;
        try {
            // Skip TMA grids for now (fallback to .qpdata seamlessly)
            if (imageData.getHierarchy().getTMAGrid() != null)
                return false;

            // Partition properties: JSON-safe primitives directly in MetaJson, non-primitive Serializable
            // objects (e.g. PathObjectConnections) serialized as a Base64 blob; bail only if non-Serializable
            Map<String, Object> safeProps = new LinkedHashMap<>();
            Map<String, Object> serializableProps = new LinkedHashMap<>();
            for (var e : imageData.getProperties().entrySet()) {
                Object v = e.getValue();
                if (v == null || v instanceof String || v instanceof Number || v instanceof Boolean) {
                    safeProps.put(e.getKey(), v);
                } else if (v instanceof java.io.Serializable) {
                    serializableProps.put(e.getKey(), v);
                } else {
                    logger.debug("Skipping .qprust sidecar due to non-Serializable property {} ({})", e.getKey(), v.getClass().getName());
                    return false;
                }
            }

            long srcSize = Files.size(qpdataPath);
            long srcMtime = Files.getLastModifiedTime(qpdataPath).toMillis();

            // Flatten hierarchy in pre-order (parent always before child)
            List<PathObject> flatObjs = new ArrayList<>(4096);
            IntList parentIds = new IntList(4096);
            flattenTree(imageData.getHierarchy().getRootObject(), -1, flatObjs, parentIds);

            int nObj = flatObjs.size();
            Map<PathClass, Integer> classIdxMap = new HashMap<>();
            List<ClassEntry> classList = new ArrayList<>();
            Map<List<String>, Integer> schemaIdxMap = new HashMap<>();
            List<List<String>> schemaList = new ArrayList<>();
            List<String> namesList = new ArrayList<>();
            List<Map<String, String>> metasList = new ArrayList<>();
            Map<Long, byte[]> wkbCache = new HashMap<>();
            WKBWriter wkbWriter = new WKBWriter();

            int[] schemaIds = new int[nObj];
            int[] measLens = new int[nObj];
            int[] nameIds = new int[nObj];
            int[] metaIds = new int[nObj];
            long totalVertsF32 = 0L;
            long totalWkbBytes = 0L;
            long totalMeasF32 = 0L;

            // Pass 1: build metadata tables and compute exact section sizes without allocating vertex/measurement buffers
            for (int i = 0; i < nObj; i++) {
                PathObject o = flatObjs.get(i);
                PathClass pc = o.getPathClass();
                if (pc != null) {
                    classIdxMap.computeIfAbsent(pc, k -> {
                        ClassEntry ce = new ClassEntry();
                        ce.name = k.toString();
                        ce.color = k.getColor();
                        classList.add(ce);
                        return classList.size() - 1;
                    });
                }

                ROI roi = o.getROI();
                if (roi != null) {
                    long packed = measureRoiStorage(roi, ((long) i) << 1, wkbCache, wkbWriter);
                    byte kind = (byte) (packed >>> 56);
                    long len = packed & 0x00FF_FFFF_FFFF_FFFFL;
                    if (kind == ROI_WKB_GEOMETRY) totalWkbBytes += len;
                    else totalVertsF32 += len;
                }
                if (o instanceof PathCellObject cell && cell.hasNucleus()) {
                    ROI nRoi = cell.getNucleusROI();
                    if (nRoi != null) {
                        long packed = measureRoiStorage(nRoi, (((long) i) << 1) | 1L, wkbCache, wkbWriter);
                        byte kind = (byte) (packed >>> 56);
                        long len = packed & 0x00FF_FFFF_FFFF_FFFFL;
                        if (kind == ROI_WKB_GEOMETRY) totalWkbBytes += len;
                        else totalVertsF32 += len;
                    }
                }

                int sIdx = -1;
                int mLen = 0;
                if (o.hasMeasurements()) {
                    MeasurementList ml = o.getMeasurementList();
                    int sz = ml.size();
                    if (sz > 0) {
                        List<String> names = ml.getNames();
                        sIdx = schemaIdxMap.computeIfAbsent(names, k -> {
                            schemaList.add(List.copyOf(k));
                            return schemaList.size() - 1;
                        });
                        mLen = sz;
                        totalMeasF32 += sz;
                    }
                }
                schemaIds[i] = sIdx;
                measLens[i] = mLen;

                String name = o.getName();
                if (name != null) {
                    nameIds[i] = namesList.size();
                    namesList.add(name);
                } else {
                    nameIds[i] = -1;
                }
                if (o.hasMetadata()) {
                    metaIds[i] = metasList.size();
                    metasList.add(new LinkedHashMap<>(o.getMetadata()));
                } else {
                    metaIds[i] = -1;
                }
            }

            if (totalVertsF32 > MAX_U32 || totalWkbBytes > MAX_U32 || totalMeasF32 > MAX_U32) {
                logger.warn("Skipping .qprust sidecar for {}: section exceeds u32 offset limit (verts={}, wkb={}, meas={})",
                        qpdataPath, totalVertsF32, totalWkbBytes, totalMeasF32);
                return false;
            }

            Gson gson = GsonTools.getInstance();
            MetaJson meta = new MetaJson();
            meta.imageType = imageData.getImageType() == null ? "UNSET" : imageData.getImageType().name();
            if (imageData.getServerBuilder() != null) {
                meta.serverBuilderJson = gson.toJson(imageData.getServerBuilder(), ServerBuilder.class);
            }
            if (imageData.getColorDeconvolutionStains() != null) {
                meta.stainsJson = gson.toJson(imageData.getColorDeconvolutionStains());
            }
            if (imageData.getHistoryWorkflow() != null && !imageData.getHistoryWorkflow().isEmpty()) {
                try (var baos = new java.io.ByteArrayOutputStream();
                     var oos = new java.io.ObjectOutputStream(baos)) {
                    oos.writeObject(imageData.getHistoryWorkflow());
                    oos.flush();
                    meta.workflowJson = java.util.Base64.getEncoder().encodeToString(baos.toByteArray());
                }
            }
            meta.properties = safeProps;
            if (!serializableProps.isEmpty()) {
                try (var baos = new java.io.ByteArrayOutputStream();
                     var oos = new java.io.ObjectOutputStream(baos)) {
                    oos.writeObject(serializableProps);
                    oos.flush();
                    meta.serializedPropertiesBase64 = java.util.Base64.getEncoder().encodeToString(baos.toByteArray());
                } catch (Exception e) {
                    logger.debug("Skipping .qprust sidecar because serializing complex properties failed: {}", e.toString());
                    return false;
                }
            }
            meta.classes = classList;
            meta.measSchemas = schemaList;
            meta.names = namesList;
            meta.metadatas = metasList;

            byte[] metaBytes = gson.toJson(meta).getBytes(StandardCharsets.UTF_8);

            long metaOff = align8(FILE_HEADER_SIZE);
            long objectsOff = align8(metaOff + metaBytes.length);
            long objBytesLen = (long) nObj * RustCore.COMPACT_OBJECT_SIZE;
            long vertsOff = align8(objectsOff + objBytesLen);
            long wkbOff = align8(vertsOff + totalVertsF32 * 4L);
            long measOff = align8(wkbOff + totalWkbBytes);

            Path sidecar = resolveSidecarForWrite(qpdataPath, srcSize, srcMtime);
            if (sidecar == null)
                return false;
            if (sidecar.getParent() != null) {
                Files.createDirectories(sidecar.getParent());
            }
            tmp = sidecar.resolveSibling(sidecar.getFileName().toString() + ".tmp." + ProcessHandle.current().pid());

            // Pass 2: stream header, metadata, CompactObjects, vertices, WKB blobs, and measurements sequentially
            ByteBuffer buf = ByteBuffer.allocateDirect(STREAM_BUF_BYTES).order(ByteOrder.LITTLE_ENDIAN);
            try (FileChannel ch = FileChannel.open(tmp,
                    StandardOpenOption.CREATE, StandardOpenOption.TRUNCATE_EXISTING, StandardOpenOption.WRITE)) {
                long pos = 0L;

                // 1. FileHeader (128 bytes)
                buf.put(QPRUST_MAGIC);
                buf.putInt(QPRUST_VERSION);
                buf.putInt(0); // flags
                buf.putLong(srcSize);
                buf.putLong(srcMtime);
                buf.putLong(nObj);
                buf.putLong(totalVertsF32);
                buf.putLong(totalWkbBytes);
                buf.putLong(totalMeasF32);
                buf.putLong(metaOff);
                buf.putLong(metaBytes.length);
                buf.putLong(objectsOff);
                buf.putLong(vertsOff);
                buf.putLong(wkbOff);
                buf.putLong(measOff);
                buf.putLong(0L);
                buf.putLong(0L);
                pos += FILE_HEADER_SIZE;
                pos = writePadding(ch, buf, pos, metaOff);

                // 2. Metadata JSON
                writeBytes(ch, buf, metaBytes);
                pos += metaBytes.length;
                pos = writePadding(ch, buf, pos, objectsOff);

                // 3. CompactObject records (112 bytes each)
                long curVertOff = 0L;
                long curWkbOff = 0L;
                long curMeasOff = 0L;
                for (int i = 0; i < nObj; i++) {
                    PathObject o = flatObjs.get(i);
                    ensureSpace(ch, buf, RustCore.COMPACT_OBJECT_SIZE);

                    UUID id = o.getID();
                    buf.putLong(id == null ? 0L : id.getMostSignificantBits());
                    buf.putLong(id == null ? 0L : id.getLeastSignificantBits());
                    buf.putInt(parentIds.get(i));

                    PathClass pc = o.getPathClass();
                    int cIdx = pc == null ? -1 : classIdxMap.getOrDefault(pc, -1);
                    buf.putInt(cIdx);

                    Integer col = o.getColor();
                    byte flags = 0;
                    if (o.isLocked()) flags |= 1;
                    if (col != null) flags |= 2;
                    buf.putInt(col == null ? 0 : col);

                    byte kind;
                    if (o instanceof PathRootObject) kind = KIND_ROOT;
                    else if (o instanceof PathAnnotationObject) kind = KIND_ANNOTATION;
                    else if (o instanceof PathCellObject) kind = KIND_CELL;
                    else if (o instanceof PathTileObject) kind = KIND_TILE;
                    else if (o instanceof TMACoreObject) kind = KIND_TMA;
                    else kind = KIND_DETECTION;

                    ROI roi = o.getROI();
                    int z = roi == null ? 0 : roi.getZ();
                    int t = roi == null ? 0 : roi.getT();
                    buf.putInt(z);
                    buf.putInt(t);

                    byte roiKind = ROI_NONE;
                    int roiOff = 0, roiLen = 0;
                    float minX = 0, minY = 0, maxX = 0, maxY = 0, cx = 0, cy = 0, area = 0, perim = 0;
                    if (roi != null) {
                        minX = (float) roi.getBoundsX();
                        minY = (float) roi.getBoundsY();
                        maxX = (float) (roi.getBoundsX() + roi.getBoundsWidth());
                        maxY = (float) (roi.getBoundsY() + roi.getBoundsHeight());
                        cx = (float) roi.getCentroidX();
                        cy = (float) roi.getCentroidY();
                        area = (float) roi.getArea();
                        perim = (float) roi.getLength();
                        long packed = peekRoiStorage(roi, ((long) i) << 1, wkbCache);
                        roiKind = (byte) (packed >>> 56);
                        int len = (int) (packed & 0xFFFF_FFFFL);
                        if (roiKind == ROI_WKB_GEOMETRY) {
                            roiOff = (int) curWkbOff;
                            curWkbOff += len;
                        } else if (roiKind != ROI_NONE) {
                            roiOff = (int) curVertOff;
                            curVertOff += len;
                        }
                        roiLen = len;
                    }

                    byte nucKind = ROI_NONE;
                    int nucOff = 0, nucLen = 0;
                    if (o instanceof PathCellObject cell && cell.hasNucleus()) {
                        ROI nRoi = cell.getNucleusROI();
                        if (nRoi != null) {
                            long packed = peekRoiStorage(nRoi, (((long) i) << 1) | 1L, wkbCache);
                            nucKind = (byte) (packed >>> 56);
                            int len = (int) (packed & 0xFFFF_FFFFL);
                            if (nucKind == ROI_WKB_GEOMETRY) {
                                nucOff = (int) curWkbOff;
                                curWkbOff += len;
                            } else if (nucKind != ROI_NONE) {
                                nucOff = (int) curVertOff;
                                curVertOff += len;
                            }
                            nucLen = len;
                        }
                    }

                    buf.putInt(roiOff);
                    buf.putInt(roiLen);
                    buf.putInt(nucOff);
                    buf.putInt(nucLen);

                    int mLen = measLens[i];
                    int mOff = mLen > 0 ? (int) curMeasOff : 0;
                    curMeasOff += mLen;
                    buf.putInt(schemaIds[i]);
                    buf.putInt(mOff);
                    buf.putInt(mLen);

                    buf.putFloat(minX);
                    buf.putFloat(minY);
                    buf.putFloat(maxX);
                    buf.putFloat(maxY);
                    buf.putFloat(cx);
                    buf.putFloat(cy);
                    buf.putFloat(area);
                    buf.putFloat(perim);
                    buf.put(kind);
                    buf.put(roiKind);
                    buf.put(nucKind);
                    buf.put(flags);
                    buf.putInt(nameIds[i]);
                    buf.putInt(metaIds[i]);
                    buf.putInt(0);
                }
                pos += objBytesLen;
                pos = writePadding(ch, buf, pos, vertsOff);

                // 4. Vertices (f32 little-endian, streamed directly)
                float[] polyScratch = new float[256];
                for (int i = 0; i < nObj; i++) {
                    PathObject o = flatObjs.get(i);
                    ROI roi = o.getROI();
                    if (roi != null) {
                        polyScratch = streamRoiVerts(ch, buf, roi, polyScratch);
                    }
                    if (o instanceof PathCellObject cell && cell.hasNucleus()) {
                        ROI nRoi = cell.getNucleusROI();
                        if (nRoi != null) {
                            polyScratch = streamRoiVerts(ch, buf, nRoi, polyScratch);
                        }
                    }
                }
                pos += totalVertsF32 * 4L;
                pos = writePadding(ch, buf, pos, wkbOff);

                // 5. WKB blobs (if any)
                if (!wkbCache.isEmpty()) {
                    for (int i = 0; i < nObj; i++) {
                        byte[] bMain = wkbCache.get(((long) i) << 1);
                        if (bMain != null) writeBytes(ch, buf, bMain);
                        byte[] bNuc = wkbCache.get((((long) i) << 1) | 1L);
                        if (bNuc != null) writeBytes(ch, buf, bNuc);
                    }
                }
                pos += totalWkbBytes;
                pos = writePadding(ch, buf, pos, measOff);

                // 6. Measurements (f32 little-endian, streamed directly without holding all floats in heap)
                for (int i = 0; i < nObj; i++) {
                    int mLen = measLens[i];
                    if (mLen <= 0) continue;
                    MeasurementList ml = flatObjs.get(i).getMeasurementList();
                    double[] vals = ml.values();
                    int nAvail = vals.length;
                    for (int m = 0; m < mLen; m++) {
                        ensureSpace(ch, buf, 4);
                        buf.putFloat(m < nAvail ? (float) vals[m] : Float.NaN);
                    }
                }
                flushBuffer(ch, buf);
            }

            try {
                Files.move(tmp, sidecar, StandardCopyOption.ATOMIC_MOVE, StandardCopyOption.REPLACE_EXISTING);
            } catch (AtomicMoveNotSupportedException e) {
                Files.move(tmp, sidecar, StandardCopyOption.REPLACE_EXISTING);
            }
            tmp = null;

            double ms = (System.nanoTime() - t0) / 1e6;
            logger.info("Wrote .qprust sidecar {} ({} objects, {} MB) in {} ms",
                    sidecar.getFileName(), nObj,
                    String.format("%.1f", Files.size(sidecar) / (1024.0 * 1024.0)),
                    String.format("%.1f", ms));
            return true;
        } catch (Throwable t) {
            logger.warn("Failed writing .qprust sidecar for {}: {}", qpdataPath, t.toString());
            if (tmp != null) {
                try {
                    Files.deleteIfExists(tmp);
                } catch (IOException ignored) {}
            }
        } finally {
            WRITING_IN_FLIGHT.remove(norm);
        }
        return false;
    }

    private static long align8(long x) {
        return (x + 7L) & ~7L;
    }

    private static void flushBuffer(FileChannel ch, ByteBuffer buf) throws IOException {
        buf.flip();
        while (buf.hasRemaining()) {
            ch.write(buf);
        }
        buf.clear();
    }

    private static void ensureSpace(FileChannel ch, ByteBuffer buf, int bytesNeeded) throws IOException {
        if (buf.remaining() < bytesNeeded) {
            flushBuffer(ch, buf);
        }
    }

    private static void writeBytes(FileChannel ch, ByteBuffer buf, byte[] data) throws IOException {
        int off = 0;
        while (off < data.length) {
            if (buf.remaining() == 0) {
                flushBuffer(ch, buf);
            }
            int chunk = Math.min(buf.remaining(), data.length - off);
            buf.put(data, off, chunk);
            off += chunk;
        }
    }

    private static long writePadding(FileChannel ch, ByteBuffer buf, long pos, long target) throws IOException {
        int pad = (int) (target - pos);
        if (pad > 0) {
            ensureSpace(ch, buf, pad);
            for (int i = 0; i < pad; i++) {
                buf.put((byte) 0);
            }
        }
        return target;
    }

    private static long measureRoiStorage(ROI roi, long slotKey, Map<Long, byte[]> wkbCache, WKBWriter wkbWriter) {
        byte kind;
        long len;
        if (roi instanceof PolygonROI poly) {
            kind = ROI_POLYGON;
            len = poly.getNumPoints() * 2L;
        } else if (roi instanceof RectangleROI) {
            kind = ROI_RECTANGLE;
            len = 4L;
        } else if (roi instanceof EllipseROI) {
            kind = ROI_ELLIPSE;
            len = 4L;
        } else if (roi instanceof LineROI) {
            kind = ROI_LINE;
            len = 4L;
        } else if (roi instanceof PointsROI || roi instanceof PolylineROI) {
            kind = (roi instanceof PointsROI) ? ROI_POINTS : ROI_POLYLINE;
            len = roi.getAllPoints().size() * 2L;
        } else {
            kind = ROI_WKB_GEOMETRY;
            byte[] bytes = wkbWriter.write(roi.getGeometry());
            wkbCache.put(slotKey, bytes);
            len = bytes.length;
        }
        return ((long) (kind & 0xFF) << 56) | (len & 0x00FF_FFFF_FFFF_FFFFL);
    }

    private static long peekRoiStorage(ROI roi, long slotKey, Map<Long, byte[]> wkbCache) {
        byte kind;
        long len;
        if (roi instanceof PolygonROI poly) {
            kind = ROI_POLYGON;
            len = poly.getNumPoints() * 2L;
        } else if (roi instanceof RectangleROI) {
            kind = ROI_RECTANGLE;
            len = 4L;
        } else if (roi instanceof EllipseROI) {
            kind = ROI_ELLIPSE;
            len = 4L;
        } else if (roi instanceof LineROI) {
            kind = ROI_LINE;
            len = 4L;
        } else if (roi instanceof PointsROI || roi instanceof PolylineROI) {
            kind = (roi instanceof PointsROI) ? ROI_POINTS : ROI_POLYLINE;
            len = roi.getAllPoints().size() * 2L;
        } else {
            kind = ROI_WKB_GEOMETRY;
            byte[] bytes = wkbCache.get(slotKey);
            len = bytes == null ? 0L : bytes.length;
        }
        return ((long) (kind & 0xFF) << 56) | (len & 0x00FF_FFFF_FFFF_FFFFL);
    }

    private static float[] streamRoiVerts(FileChannel ch, ByteBuffer buf, ROI roi, float[] polyScratch) throws IOException {
        if (roi instanceof PolygonROI poly) {
            int nFloats = poly.getNumPoints() * 2;
            if (nFloats > polyScratch.length) {
                polyScratch = new float[Math.max(nFloats, polyScratch.length * 2)];
            }
            poly.copyCoordinatesInterleaved(polyScratch, 0);
            for (int i = 0; i < nFloats; i++) {
                ensureSpace(ch, buf, 4);
                buf.putFloat(polyScratch[i]);
            }
        } else if (roi instanceof RectangleROI || roi instanceof EllipseROI) {
            ensureSpace(ch, buf, 16);
            buf.putFloat((float) roi.getBoundsX());
            buf.putFloat((float) roi.getBoundsY());
            buf.putFloat((float) roi.getBoundsWidth());
            buf.putFloat((float) roi.getBoundsHeight());
        } else if (roi instanceof LineROI line) {
            ensureSpace(ch, buf, 16);
            buf.putFloat((float) line.getX1());
            buf.putFloat((float) line.getY1());
            buf.putFloat((float) line.getX2());
            buf.putFloat((float) line.getY2());
        } else if (roi instanceof PointsROI || roi instanceof PolylineROI) {
            List<Point2> pts = roi.getAllPoints();
            for (Point2 p : pts) {
                ensureSpace(ch, buf, 8);
                buf.putFloat((float) p.getX());
                buf.putFloat((float) p.getY());
            }
        }
        return polyScratch;
    }

    private static void flattenTree(PathObject node, int parentIdx, List<PathObject> out, IntList parentIds) {
        int myIdx = out.size();
        out.add(node);
        parentIds.add(parentIdx);
        if (node.hasChildObjects()) {
            for (PathObject child : node.getChildObjectsAsArray()) {
                flattenTree(child, myIdx, out, parentIds);
            }
        }
    }

    // Minimal primitive dynamic list to avoid boxing overhead
    private static final class IntList {
        int[] data;
        int size;
        IntList(int cap) { data = new int[cap]; }
        void add(int v) {
            if (size == data.length) data = Arrays.copyOf(data, data.length * 2);
            data[size++] = v;
        }
        int get(int i) { return data[i]; }
    }
}
