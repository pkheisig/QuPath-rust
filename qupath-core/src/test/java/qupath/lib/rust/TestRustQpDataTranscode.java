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

import org.junit.jupiter.api.Assumptions;
import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.lib.color.ColorDeconvolutionStains;
import qupath.lib.color.StainVector;
import qupath.lib.common.ColorTools;
import qupath.lib.geom.Point2;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.io.PathIO;
import qupath.lib.objects.PathAnnotationObject;
import qupath.lib.objects.PathCellObject;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.TMACoreObject;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.hierarchy.DefaultTMAGrid;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.plugins.workflow.DefaultScriptableWorkflowStep;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.PolygonROI;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.RoiTools;
import qupath.lib.roi.interfaces.ROI;

import java.awt.image.BufferedImage;
import java.io.BufferedInputStream;
import java.io.OutputStream;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.List;
import java.util.Map;
import java.util.UUID;

import static org.junit.jupiter.api.Assertions.*;

class TestRustQpDataTranscode {

    @Test
    @SuppressWarnings("deprecation")
    void testColdTranscodeAndParallelSaveZeroDiffRoundTrip(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(
                RustCore.isAvailable()
                        && RustQpDataBridge.isTranscodeAvailable()
                        && RustQpDataBridge.isStoreWriteQpDataAvailable(),
                "Rust transcoder / parallel saver symbols not loaded in test JVM");

        var server = new WrappedBufferedImageServer("test-slide", new BufferedImage(800, 800, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> src = new ImageData<>(server, ImageData.ImageType.BRIGHTFIELD_H_E);

        // Custom color deconvolution stains
        ColorDeconvolutionStains customStains = new ColorDeconvolutionStains(
                "Custom H&E",
                StainVector.createStainVector("Hematoxylin", 0.64, 0.71, 0.28),
                StainVector.createStainVector("Eosin", 0.22, 0.80, 0.56),
                240.0, 241.0, 242.0);
        src.setColorDeconvolutionStains(customStains);

        // History workflow + simple properties
        src.getHistoryWorkflow().addStep(new DefaultScriptableWorkflowStep(
                "Set stain vectors",
                Map.of("stainName", "Custom H&E", "threshold", 0.25),
                "setColorDeconvolutionStains('Custom H&E')"));
        src.setProperty("slideLabel", "BATCH-42");
        src.setProperty("pixelScale", 0.5);
        src.setProperty("validated", Boolean.TRUE);

        PathObjectHierarchy hierarchy = src.getHierarchy();
        ImagePlane plane = ImagePlane.getDefaultPlane();

        PathClass tumor = PathClass.fromString("Tumor");
        PathClass tumorPos = PathClass.fromString("Tumor: Positive");
        PathClass stroma = PathClass.fromString("Stroma");

        // 1. Polygon annotation with name, lock, metadata, custom color WITH PathClass (Bug #6b), and a nested child
        ROI poly = ROIs.createPolygonROI(new double[]{10, 80, 80, 10}, new double[]{10, 10, 60, 60}, plane);
        PathAnnotationObject annPoly = (PathAnnotationObject) PathObjects.createAnnotationObject(poly, tumorPos);
        annPoly.setName("Tumor Core");
        annPoly.setLocked(true);
        annPoly.setColor(ColorTools.packRGB(220, 45, 190));
        annPoly.getMetadata().put("region", "core-1");
        annPoly.getMetadata().put("reviewer", "qa");

        PathObject nestedDet = PathObjects.createDetectionObject(
                ROIs.createRectangleROI(20, 20, 10, 10, plane), stroma);
        nestedDet.getMeasurementList().put("NestedScore", 42.5);
        annPoly.addChildObject(nestedDet);

        // 2. Remaining ROI types: Rectangle, Ellipse, Line, Points, Polyline, WKB Area (with hole), and a Tile
        PathObject annRect = PathObjects.createAnnotationObject(ROIs.createRectangleROI(5, 5, 20, 30, plane), stroma);
        PathObject annEllipse = PathObjects.createAnnotationObject(ROIs.createEllipseROI(100, 100, 40, 20, plane));
        PathObject annLine = PathObjects.createAnnotationObject(ROIs.createLineROI(0, 0, 15, 25, plane));
        PathObject annPts = PathObjects.createAnnotationObject(
                ROIs.createPointsROI(List.of(new Point2(1, 2), new Point2(3, 4), new Point2(5, 6)), plane));
        PathObject annPolyline = PathObjects.createAnnotationObject(
                ROIs.createPolylineROI(List.of(new Point2(5, 6), new Point2(7, 8), new Point2(9, 10)), plane));
        ROI areaRoi = RoiTools.combineROIs(
                ROIs.createRectangleROI(200, 200, 50, 50, plane),
                ROIs.createRectangleROI(210, 210, 10, 10, plane),
                RoiTools.CombineOp.SUBTRACT);
        PathObject annWkb = PathObjects.createAnnotationObject(areaRoi, tumor);
        PathObject tileObj = PathObjects.createTileObject(
                ROIs.createRectangleROI(300, 300, 32, 32, plane), stroma, null);
        tileObj.getMeasurementList().put("TileArea", 1024.0);

        hierarchy.addObjects(List.of(annPoly, annRect, annEllipse, annLine, annPts, annPolyline, annWkb, tileObj));

        // 3. 2,500 cells (crosses both lazy threshold and Rayon PARALLEL_LEAF_CHUNK=2048!)
        int nCells = 2500;
        List<PathObject> cells = new ArrayList<>(nCells);
        for (int i = 0; i < nCells; i++) {
            double x = (i % 50) * 12.0 + 10.0;
            double y = (i / 50) * 12.0 + 10.0;
            ROI cellRoi = ROIs.createPolygonROI(
                    new double[]{x, x + 8, x + 8, x},
                    new double[]{y, y, y + 8, y + 8}, plane);
            ROI nucRoi = ROIs.createPolygonROI(
                    new double[]{x + 2, x + 6, x + 6, x + 2},
                    new double[]{y + 2, y + 2, y + 6, y + 6}, plane);
            PathClass cls = (i % 3 == 0) ? tumorPos : ((i % 3 == 1) ? stroma : null);
            PathCellObject cell = (PathCellObject) PathObjects.createCellObject(cellRoi, nucRoi, cls);
            var ml = cell.getMeasurementList();
            for (int m = 0; m < 12; m++) {
                ml.put("Feat_" + m, i * 0.125 + m);
            }
            cells.add(cell);
        }
        hierarchy.addObjects(cells);

        // --- STEP 1: Write stock Java .qpdata via OutputStream (pure ObjectOutputStream) ---
        Path stockQpData = tempDir.resolve("stock_java.qpdata");
        try (OutputStream out = Files.newOutputStream(stockQpData)) {
            PathIO.writeImageData(out, src);
        }
        long srcSize = Files.size(stockQpData);
        long srcMtime = Files.getLastModifiedTime(stockQpData).toMillis();
        assertTrue(srcSize > 0, "Stock Java .qpdata must be non-empty");

        // Baseline: pure stock Java read of stock Java .qpdata
        ImageData<BufferedImage> stockBaseline;
        try (var in = new BufferedInputStream(Files.newInputStream(stockQpData))) {
            stockBaseline = PathIO.readImageData(in, null, server, BufferedImage.class);
        }
        assertNotNull(stockBaseline);

        // --- STEP 2: Direct cold Rust transcode .qpdata -> .qprust ---
        Path directStore = tempDir.resolve("direct_transcoded.qprust");
        int trRc = RustQpDataBridge.transcodeQpDataToQpRust(stockQpData, directStore, srcSize, srcMtime);
        assertEquals(0, trRc, "Direct Rust cold transcoder must succeed on standard .qpdata");
        assertTrue(Files.isRegularFile(directStore) && Files.size(directStore) > 64,
                "Transcoded .qprust must exist and be non-empty");

        // --- STEP 3: Cold open via PathIO.readImageData(Path, ImageServer) + PathIO.readHierarchy(Path) ---
        ImageData<BufferedImage> transcodedImg = PathIO.readImageData(stockQpData, server);
        assertNotNull(transcodedImg);
        assertImageDataParity(src, transcodedImg, "Cold Rust transcoded ImageData");

        PathObjectHierarchy fastHierarchy = PathIO.readHierarchy(stockQpData);
        assertNotNull(fastHierarchy);
        assertEquals(src.getHierarchy().nObjects(), fastHierarchy.nObjects(),
                "PathIO.readHierarchy(Path) object count parity");

        // --- STEP 4: Parallel Rust save to v3 .qpdata and verify with pure stock Java ObjectInputStream ---
        Path rustV3QpData = tempDir.resolve("rust_parallel_v3.qpdata");
        Map<String, Object> props = new HashMap<>(src.getProperties());
        boolean fastSaved = RustQpDataCodec.tryWriteQpDataFast(
                rustV3QpData, src, "{\"dataVersion\":3,\"id\":\"test-slide\"}", 3, props, true);
        assertTrue(fastSaved, "Parallel Rust .qpdata v3 save must succeed");
        assertTrue(Files.isRegularFile(rustV3QpData) && Files.size(rustV3QpData) > 0);

        ImageData<BufferedImage> stockReadV3;
        try (var in = new BufferedInputStream(Files.newInputStream(rustV3QpData))) {
            stockReadV3 = PathIO.readImageData(in, null, server, BufferedImage.class);
        }
        assertNotNull(stockReadV3);
        assertImageDataParity(stockBaseline, stockReadV3, "Pure stock Java read of Rust-written v3 .qpdata");

        // --- STEP 5: Parallel Rust save to v4 .qpdata (UUID field format) and verify with pure stock Java ---
        Path rustV4QpData = tempDir.resolve("rust_parallel_v4.qpdata");
        long storeHandle = RustCore.storeOpen(directStore.toAbsolutePath().toString(), srcSize, srcMtime);
        assertTrue(storeHandle > 0, "Should open transcoded .qprust handle");
        try {
            int wRc = RustQpDataBridge.storeWriteQpData(storeHandle, rustV4QpData, null, true);
            assertEquals(0, wRc, "Parallel Rust .qpdata v4 save must succeed");
        } finally {
            RustCore.storeClose(storeHandle);
        }

        ImageData<BufferedImage> stockReadV4;
        try (var in = new BufferedInputStream(Files.newInputStream(rustV4QpData))) {
            stockReadV4 = PathIO.readImageData(in, null, server, BufferedImage.class);
        }
        assertNotNull(stockReadV4);
        assertImageDataParity(stockBaseline, stockReadV4, "Pure stock Java read of Rust-written v4 .qpdata");
    }

    @Test
    void testBug5DoesNotClobberExistingPathClassColor(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");

        String className = "Bug5PreserveColor_" + UUID.randomUUID().toString().substring(0, 8);
        int oldColor = ColorTools.packRGB(17, 34, 51);
        int newColor = ColorTools.packRGB(200, 100, 50);

        PathClass pc = PathClass.fromString(className, oldColor);
        pc.setColor(oldColor);

        var server = new WrappedBufferedImageServer("bug5", new BufferedImage(200, 200, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> src = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
        src.getHierarchy().addObject(PathObjects.createAnnotationObject(
                ROIs.createRectangleROI(10, 10, 20, 20, ImagePlane.getDefaultPlane()), pc));

        Path fakeQpData = tempDir.resolve("bug5.qpdata");
        Files.writeString(fakeQpData, "bug5-dummy");
        assertTrue(RustQpDataCodec.writeSidecarSync(fakeQpData, src));

        // User/project changes the PathClass color after sidecar was written
        pc.setColor(newColor);
        assertEquals(newColor, PathClass.fromString(className).getColor());

        // Loading the .qprust sidecar must NEVER clobber the existing PathClass color
        ImageData<BufferedImage> loaded = RustQpDataCodec.tryReadSidecar(fakeQpData, server, null);
        assertNotNull(loaded);
        assertEquals(newColor, PathClass.fromString(className).getColor(),
                "Bug #5 regression: loading .qprust must not overwrite existing PathClass color");
    }

    @Test
    void testBug6bRestoresCustomColorEvenWithPathClass(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");

        var server = new WrappedBufferedImageServer("bug6b", new BufferedImage(200, 200, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> src = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
        PathClass tumor = PathClass.fromString("Tumor");
        int customRgb = ColorTools.packRGB(250, 12, 99);

        PathObject ann = PathObjects.createAnnotationObject(
                ROIs.createRectangleROI(15, 15, 30, 30, ImagePlane.getDefaultPlane()), tumor);
        ann.setColor(customRgb);
        src.getHierarchy().addObject(ann);

        Path fakeQpData = tempDir.resolve("bug6b.qpdata");
        Files.writeString(fakeQpData, "bug6b-dummy");
        assertTrue(RustQpDataCodec.writeSidecarSync(fakeQpData, src));

        ImageData<BufferedImage> loaded = RustQpDataCodec.tryReadSidecar(fakeQpData, server, null);
        assertNotNull(loaded);
        PathObject loadedAnn = loaded.getHierarchy().getAnnotationObjects().iterator().next();
        assertEquals("Tumor", loadedAnn.getPathClass().getName());
        assertEquals(customRgb, loadedAnn.getColor(),
                "Bug #6b regression: custom per-object color must be restored even when PathClass is non-null");
    }

    @Test
    void testStrictFallbackOnCorruptAndTmaQpData(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(
                RustCore.isAvailable() && RustQpDataBridge.isTranscodeAvailable(),
                "Rust transcoder not loaded in test JVM");

        // 1. Corrupt bytes must return non-zero and leave NO partial .qprust file
        Path corruptSrc = tempDir.resolve("corrupt.qpdata");
        Files.write(corruptSrc, new byte[]{0x01, 0x02, 0x03, 0x04, 0x05});
        Path corruptDst = tempDir.resolve("corrupt.qprust");
        int corruptRc = RustQpDataBridge.transcodeQpDataToQpRust(corruptSrc, corruptDst, 5L, 1234L);
        assertNotEquals(0, corruptRc, "Corrupt .qpdata must return non-zero");
        assertFalse(Files.exists(corruptDst), "Failed transcode must never leave a partial .qprust file");

        // 2. TMA grid .qpdata must be cleanly declined by Rust transcoder and loaded seamlessly via Java fallback
        var server = new WrappedBufferedImageServer("tma", new BufferedImage(400, 400, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> tmaSrc = new ImageData<>(server, ImageData.ImageType.BRIGHTFIELD_H_E);
        ImagePlane plane = ImagePlane.getDefaultPlane();
        List<TMACoreObject> cores = List.of(
                PathObjects.createTMACoreObject(50, 50, 40, 40, false, plane),
                PathObjects.createTMACoreObject(150, 50, 40, 40, true, plane));
        tmaSrc.getHierarchy().setTMAGrid(DefaultTMAGrid.create(cores, 2));

        Path tmaQpData = tempDir.resolve("tma.qpdata");
        try (OutputStream out = Files.newOutputStream(tmaQpData)) {
            PathIO.writeImageData(out, tmaSrc);
        }
        Path tmaDst = tempDir.resolve("tma.qprust");
        int tmaRc = RustQpDataBridge.transcodeQpDataToQpRust(
                tmaQpData, tmaDst, Files.size(tmaQpData), Files.getLastModifiedTime(tmaQpData).toMillis());
        assertNotEquals(0, tmaRc, "TMA grid .qpdata must decline fast transcode");
        assertFalse(Files.exists(tmaDst), "Declined TMA transcode must not write partial .qprust");

        ImageData<BufferedImage> tmaLoaded = PathIO.readImageData(tmaQpData, server);
        assertNotNull(tmaLoaded);
        assertNotNull(tmaLoaded.getHierarchy().getTMAGrid(), "Java fallback must preserve TMAGrid");
        assertEquals(2, tmaLoaded.getHierarchy().getTMAGrid().nCores());
    }

    @Test
    void testPolygonRoiGetNumPointsMatchesVertices() {
        PolygonROI poly = (PolygonROI) ROIs.createPolygonROI(
                new double[]{0, 10, 20, 15, 5},
                new double[]{0, 2, 10, 20, 12},
                ImagePlane.getDefaultPlane());
        assertEquals(5, poly.getNumPoints());
        assertEquals(poly.getAllPoints().size(), poly.getNumPoints());
    }

    private static void assertImageDataParity(
            ImageData<?> expected, ImageData<?> actual, String label) {
        assertEquals(expected.getImageType(), actual.getImageType(), label + ": ImageType");

        // Stains parity
        ColorDeconvolutionStains expStains = expected.getColorDeconvolutionStains();
        ColorDeconvolutionStains actStains = actual.getColorDeconvolutionStains();
        if (expStains != null) {
            assertNotNull(actStains, label + ": stains must be non-null");
            assertEquals(expStains.getName(), actStains.getName(), label + ": stains name");
            assertEquals(expStains.getMaxRed(), actStains.getMaxRed(), 1e-6, label + ": maxRed");
            assertEquals(expStains.getMaxGreen(), actStains.getMaxGreen(), 1e-6, label + ": maxGreen");
            assertEquals(expStains.getMaxBlue(), actStains.getMaxBlue(), 1e-6, label + ": maxBlue");
            for (int s = 1; s <= 3; s++) {
                StainVector es = expStains.getStain(s);
                StainVector as = actStains.getStain(s);
                assertEquals(es.getName(), as.getName(), label + ": stain " + s + " name");
                assertEquals(es.isResidual(), as.isResidual(), label + ": stain " + s + " residual");
                assertEquals(es.getRed(), as.getRed(), 1e-5, label + ": stain " + s + " R");
                assertEquals(es.getGreen(), as.getGreen(), 1e-5, label + ": stain " + s + " G");
                assertEquals(es.getBlue(), as.getBlue(), 1e-5, label + ": stain " + s + " B");
            }
        }

        // Workflow steps parity
        assertEquals(
                expected.getHistoryWorkflow().getSteps().size(),
                actual.getHistoryWorkflow().getSteps().size(),
                label + ": workflow step count");
        for (int i = 0; i < expected.getHistoryWorkflow().getSteps().size(); i++) {
            assertEquals(
                    expected.getHistoryWorkflow().getSteps().get(i).getName(),
                    actual.getHistoryWorkflow().getSteps().get(i).getName(),
                    label + ": workflow step " + i + " name");
        }

        // Properties parity
        assertEquals(expected.getProperties().size(), actual.getProperties().size(), label + ": properties size");
        for (var e : expected.getProperties().entrySet()) {
            Object actVal = actual.getProperty(e.getKey());
            if (e.getValue() instanceof Number expNum && actVal instanceof Number actNum) {
                assertEquals(expNum.doubleValue(), actNum.doubleValue(), 1e-6, label + ": prop " + e.getKey());
            } else {
                assertEquals(e.getValue(), actVal, label + ": prop " + e.getKey());
            }
        }

        // Full object hierarchy parity by UUID
        PathObjectHierarchy expH = expected.getHierarchy();
        PathObjectHierarchy actH = actual.getHierarchy();
        assertEquals(expH.nObjects(), actH.nObjects(), label + ": total object count");
        assertEquals(expH.getAnnotationObjects().size(), actH.getAnnotationObjects().size(), label + ": annotations");
        assertEquals(expH.getDetectionObjects().size(), actH.getDetectionObjects().size(), label + ": detections");

        Collection<PathObject> expAll = expH.getFlattenedObjectList(null);
        Collection<PathObject> actAll = actH.getFlattenedObjectList(null);
        assertEquals(expAll.size(), actAll.size(), label + ": flattened count");

        Map<UUID, PathObject> actById = new HashMap<>(actAll.size() * 2);
        for (PathObject o : actAll) {
            actById.put(o.getID(), o);
        }

        for (PathObject eo : expAll) {
            if (eo.isRootObject()) {
                continue;
            }
            PathObject ao = actById.get(eo.getID());
            assertNotNull(ao, label + ": missing object UUID " + eo.getID());
            assertEquals(eo.getClass(), ao.getClass(), label + ": object class for " + eo.getID());
            assertEquals(eo.getName(), ao.getName(), label + ": name for " + eo.getID());
            assertEquals(eo.isLocked(), ao.isLocked(), label + ": locked for " + eo.getID());
            assertEquals(eo.getColor(), ao.getColor(), label + ": custom color for " + eo.getID());
            assertEquals(eo.getPathClass(), ao.getPathClass(), label + ": PathClass for " + eo.getID());
            assertEquals(new HashMap<>(eo.getMetadata()), new HashMap<>(ao.getMetadata()),
                    label + ": metadata for " + eo.getID());

            // Parent parity
            PathObject ep = eo.getParent();
            PathObject ap = ao.getParent();
            assertNotNull(ap, label + ": parent non-null for " + eo.getID());
            if (ep.isRootObject()) {
                assertTrue(ap.isRootObject(), label + ": parent should be root for " + eo.getID());
            } else {
                assertEquals(ep.getID(), ap.getID(), label + ": parent UUID for " + eo.getID());
            }

            // ROI parity
            assertRoiParity(eo.getROI(), ao.getROI(), label + " ROI " + eo.getID());

            // Nucleus parity for cells
            if (eo instanceof PathCellObject ec && ao instanceof PathCellObject ac) {
                assertEquals(ec.hasNucleus(), ac.hasNucleus(), label + ": hasNucleus for " + eo.getID());
                if (ec.hasNucleus()) {
                    assertRoiParity(ec.getNucleusROI(), ac.getNucleusROI(), label + " nucleus " + eo.getID());
                }
            }

            // Measurements parity
            var eml = eo.getMeasurementList();
            var aml = ao.getMeasurementList();
            assertEquals(eml.size(), aml.size(), label + ": measurement count for " + eo.getID());
            for (String mn : eml.getNames()) {
                assertEquals(eml.get(mn), aml.get(mn), 1e-3,
                        label + ": measurement " + mn + " for " + eo.getID());
            }
        }
    }

    private static void assertRoiParity(ROI exp, ROI act, String label) {
        if (exp == null) {
            assertNull(act, label);
            return;
        }
        assertNotNull(act, label);
        assertEquals(exp.getZ(), act.getZ(), label + ": z");
        assertEquals(exp.getT(), act.getT(), label + ": t");
        assertEquals(exp.getC(), act.getC(), label + ": c");
        assertEquals(exp.getBoundsX(), act.getBoundsX(), 1e-3, label + ": boundsX");
        assertEquals(exp.getBoundsY(), act.getBoundsY(), 1e-3, label + ": boundsY");
        assertEquals(exp.getBoundsWidth(), act.getBoundsWidth(), 1e-3, label + ": boundsW");
        assertEquals(exp.getBoundsHeight(), act.getBoundsHeight(), 1e-3, label + ": boundsH");
        if (exp.isArea()) {
            assertEquals(exp.getArea(), act.getArea(), 1e-2, label + ": area");
            assertTrue(GeometryTools.roiToGeometry(act).getArea() > 0, label + ": geometry area > 0");
        }
        if (exp instanceof PolygonROI expPoly && act instanceof PolygonROI actPoly) {
            assertEquals(expPoly.getNumPoints(), actPoly.getNumPoints(), label + ": polygon numPoints");
            List<Point2> ep = expPoly.getAllPoints();
            List<Point2> ap = actPoly.getAllPoints();
            for (int i = 0; i < ep.size(); i++) {
                assertEquals(ep.get(i).getX(), ap.get(i).getX(), 1e-3, label + ": vx " + i);
                assertEquals(ep.get(i).getY(), ap.get(i).getY(), 1e-3, label + ": vy " + i);
            }
        }
    }
}
