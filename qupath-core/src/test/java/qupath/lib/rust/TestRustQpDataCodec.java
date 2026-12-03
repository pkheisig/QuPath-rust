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
import qupath.lib.geom.Point2;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.objects.PathAnnotationObject;
import qupath.lib.objects.PathCellObject;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.RoiTools;
import qupath.lib.roi.interfaces.ROI;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;

import static org.junit.jupiter.api.Assertions.*;

class TestRustQpDataCodec {

    @Test
    void testStreamingSidecarRoundTripAllRoiTypes(@TempDir Path tempDir) throws Exception {
        Assumptions.assumeTrue(RustCore.isAvailable(), "Rust native core not loaded in test JVM");

        Path fakeQpData = tempDir.resolve("data.qpdata");
        Files.writeString(fakeQpData, "dummy-qpdata-content");

        var server = new WrappedBufferedImageServer("test", new BufferedImage(600, 600, BufferedImage.TYPE_INT_RGB));
        ImageData<BufferedImage> src = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
        var hierarchy = src.getHierarchy();
        ImagePlane plane = ImagePlane.getDefaultPlane();

        PathClass tumor = PathClass.fromString("Tumor");
        PathClass stroma = PathClass.fromString("Stroma");

        // 1. Polygon annotation with metadata and name
        ROI poly = ROIs.createPolygonROI(new double[]{10, 50, 50, 10}, new double[]{10, 10, 40, 40}, plane);
        PathAnnotationObject annPoly = (PathAnnotationObject) PathObjects.createAnnotationObject(poly, tumor);
        annPoly.setName("Region A");
        annPoly.setLocked(true);
        annPoly.getMetadata().put("source", "unit-test");

        // 2. Rectangle, Ellipse, Line, Points, Polyline, and WKB Area ROI
        PathObject annRect = PathObjects.createAnnotationObject(ROIs.createRectangleROI(5, 5, 20, 30, plane), stroma);
        PathObject annEllipse = PathObjects.createAnnotationObject(ROIs.createEllipseROI(100, 100, 40, 20, plane));
        PathObject annLine = PathObjects.createAnnotationObject(ROIs.createLineROI(0, 0, 15, 25, plane));
        PathObject annPts = PathObjects.createAnnotationObject(
                ROIs.createPointsROI(List.of(new Point2(1, 2), new Point2(3, 4)), plane));
        PathObject annLinePoly = PathObjects.createAnnotationObject(
                ROIs.createPolylineROI(List.of(new Point2(5, 6), new Point2(7, 8), new Point2(9, 10)), plane));
        ROI areaRoi = RoiTools.combineROIs(
                ROIs.createRectangleROI(200, 200, 50, 50, plane),
                ROIs.createRectangleROI(210, 210, 10, 10, plane),
                RoiTools.CombineOp.SUBTRACT);
        PathObject annWkb = PathObjects.createAnnotationObject(areaRoi, tumor);

        hierarchy.addObjects(List.of(annPoly, annRect, annEllipse, annLine, annPts, annLinePoly, annWkb));

        // 3. 2,500 cells with nuclei & measurements (exercises lazy hierarchy threshold + streaming flush)
        List<PathObject> cells = new ArrayList<>(2500);
        for (int i = 0; i < 2500; i++) {
            double x = (i % 50) * 10.0;
            double y = (i / 50) * 10.0;
            ROI cellRoi = ROIs.createPolygonROI(
                    new double[]{x, x + 6, x + 6, x},
                    new double[]{y, y, y + 6, y + 6}, plane);
            ROI nucRoi = ROIs.createPolygonROI(
                    new double[]{x + 1, x + 5, x + 5, x + 1},
                    new double[]{y + 1, y + 1, y + 5, y + 5}, plane);
            PathCellObject cell = (PathCellObject) PathObjects.createCellObject(cellRoi, nucRoi, (i % 2 == 0) ? tumor : stroma);
            var ml = cell.getMeasurementList();
            for (int m = 0; m < 12; m++) {
                ml.put("M" + m, i * 0.25 + m);
            }
            cells.add(cell);
        }
        hierarchy.addObjects(cells);

        boolean wrote = RustQpDataCodec.writeSidecarSync(fakeQpData, src);
        assertTrue(wrote, "Streaming writeSidecarSync should succeed");

        ImageData<BufferedImage> loaded = RustQpDataCodec.tryReadSidecar(fakeQpData, server, null);
        assertNotNull(loaded, "tryReadSidecar should load streaming .qprust file");

        var loadedHierarchy = loaded.getHierarchy();
        assertEquals(src.getHierarchy().nObjects(), loadedHierarchy.nObjects());
        assertEquals(src.getHistoryWorkflow().getSteps().size(), loaded.getHistoryWorkflow().getSteps().size(),
                "Cached load must not duplicate setImageType workflow step");
        assertEquals(2500, loadedHierarchy.getDetectionObjects().size());
        assertEquals(7, loadedHierarchy.getAnnotationObjects().size());

        // Verify metadata, lock, and WKB geometry survived lossless round-trip
        PathObject loadedAnnPoly = loadedHierarchy.getAnnotationObjects().stream()
                .filter(o -> "Region A".equals(o.getName()))
                .findFirst().orElseThrow();
        assertTrue(loadedAnnPoly.isLocked());
        assertEquals("unit-test", loadedAnnPoly.getMetadata().get("source"));
        assertEquals("Tumor", loadedAnnPoly.getPathClass().getName());

        PathObject loadedWkb = loadedHierarchy.getAnnotationObjects().stream()
                .filter(o -> o.getID().equals(annWkb.getID()))
                .findFirst().orElseThrow();
        assertEquals(areaRoi.getArea(), loadedWkb.getROI().getArea(), 1e-3);
        assertTrue(GeometryTools.roiToGeometry(loadedWkb.getROI()).getArea() > 0);

        // Verify cell nucleus + measurements survived lossless round-trip
        PathCellObject firstSrc = (PathCellObject) cells.get(1234);
        PathCellObject firstLoaded = (PathCellObject) loadedHierarchy.getDetectionObjects().stream()
                .filter(o -> o.getID().equals(firstSrc.getID()))
                .findFirst().orElseThrow();
        assertTrue(firstLoaded.hasNucleus());
        assertEquals(12, firstLoaded.getMeasurementList().size());
        assertEquals(1234 * 0.25 + 7, firstLoaded.getMeasurementList().get("M7"), 1e-3);
    }
}
