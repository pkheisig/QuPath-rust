/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2026 QuPath developers, The University of Edinburgh
 * %%
 * QuPath is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 * 
 * QuPath is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License 
 * along with QuPath.  If not, see <https://www.gnu.org/licenses/>.
 * #L%
 */

package qupath.lib.classifiers.object;

import org.junit.jupiter.api.Test;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.io.GsonTools;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.classes.PathClassTools;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;

import java.awt.image.BufferedImage;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

@SuppressWarnings("javadoc")
class TestCompositeAndSimpleClassifiers {

	private static PathObject createCell(double x, double y) {
		var roi = ROIs.createRectangleROI(x, y, 10, 10, ImagePlane.getDefaultPlane());
		var nuc = ROIs.createRectangleROI(x + 2, y + 2, 6, 6, ImagePlane.getDefaultPlane());
		return PathObjects.createCellObject(roi, nuc, null, null);
	}

	private static PathObject createTile(double x, double y) {
		var roi = ROIs.createRectangleROI(x, y, 20, 20, ImagePlane.getDefaultPlane());
		return PathObjects.createTileObject(roi, null, null);
	}

	private static PathObject createAnnotation(double x, double y) {
		var roi = ROIs.createRectangleROI(x, y, 50, 50, ImagePlane.getDefaultPlane());
		return PathObjects.createAnnotationObject(roi);
	}

	private static ObjectClassifier<BufferedImage> markerClassifier(
			String measurement, double threshold, String aboveClass, String belowClass, PathObjectFilter filter) {
		var builder = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>(measurement)
				.filter(filter)
				.threshold(threshold)
				.aboveEquals(aboveClass);
		if (belowClass != null)
			builder.below(belowClass);
		return builder.build();
	}

	@Test
	void testSimpleClassifierIgnoreBelowStandalone() {
		var classifier = markerClassifier("Cytoplasm: TIM3: Mean", 10.0, "TIM3", "Ignore*", PathObjectFilter.CELLS);

		var lowCell = createCell(0, 0);
		lowCell.setPathClass(PathClass.fromString("Tumor"));
		lowCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 2.0);

		var highCell = createCell(20, 0);
		highCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 15.0);

		int changed = classifier.classifyObjects(null, List.of(lowCell, highCell), true);
		assertEquals(2, changed);
		assertNull(lowCell.getPathClass(), "Standalone Ignore* below threshold should leave cell unclassified (null)");
		assertEquals(PathClass.fromString("TIM3"), highCell.getPathClass());
	}

	@Test
	void testCompositeClassifierFiveMarkersWithIgnoreBelow() {
		var cTim3 = markerClassifier("Cytoplasm: TIM3: Mean", 10.0, "TIM3", "Ignore*", PathObjectFilter.CELLS);
		var cCd3 = markerClassifier("Cytoplasm: CD3: Mean", 10.0, "CD3", "Ignore*", PathObjectFilter.CELLS);
		var cCd8 = markerClassifier("Cytoplasm: CD8: Mean", 10.0, "CD8", "Ignore*", PathObjectFilter.CELLS);
		var cFoxp3 = markerClassifier("Nucleus: Foxp3: Mean", 10.0, "Foxp3", "Ignore*", PathObjectFilter.CELLS);
		var cPd1 = markerClassifier("Membrane: PD1: Mean", 10.0, "PD1", "Background*", PathObjectFilter.CELLS);

		var composite = ObjectClassifiers.createCompositeClassifier(cTim3, cCd3, cCd8, cFoxp3, cPd1);

		var tim3Cd3Cell = createCell(0, 0);
		tim3Cd3Cell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 25.0);
		tim3Cd3Cell.getMeasurementList().put("Cytoplasm: CD3: Mean", 18.0);
		tim3Cd3Cell.getMeasurementList().put("Cytoplasm: CD8: Mean", 1.0);
		tim3Cd3Cell.getMeasurementList().put("Nucleus: Foxp3: Mean", 2.0);
		tim3Cd3Cell.getMeasurementList().put("Membrane: PD1: Mean", 0.5);

		var allNegativeCell = createCell(20, 0);
		allNegativeCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 1.0);
		allNegativeCell.getMeasurementList().put("Cytoplasm: CD3: Mean", 2.0);
		allNegativeCell.getMeasurementList().put("Cytoplasm: CD8: Mean", 3.0);
		allNegativeCell.getMeasurementList().put("Nucleus: Foxp3: Mean", 4.0);
		allNegativeCell.getMeasurementList().put("Membrane: PD1: Mean", 5.0);

		var allPositiveCell = createCell(40, 0);
		allPositiveCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 20.0);
		allPositiveCell.getMeasurementList().put("Cytoplasm: CD3: Mean", 20.0);
		allPositiveCell.getMeasurementList().put("Cytoplasm: CD8: Mean", 20.0);
		allPositiveCell.getMeasurementList().put("Nucleus: Foxp3: Mean", 20.0);
		allPositiveCell.getMeasurementList().put("Membrane: PD1: Mean", 20.0);

		composite.classifyObjects(null, List.of(tim3Cd3Cell, allNegativeCell, allPositiveCell), true);

		assertEquals(PathClass.fromString("TIM3: CD3"), tim3Cd3Cell.getPathClass());
		assertFalse(PathClassTools.isIgnoredClass(tim3Cd3Cell.getPathClass()));
		assertNull(allNegativeCell.getPathClass());
		assertEquals(PathClass.fromString("TIM3: CD3: CD8: Foxp3: PD1"), allPositiveCell.getPathClass());
	}

	@Test
	void testNonIgnoredBelowClassPreserved() {
		var cTim3 = markerClassifier("Cytoplasm: TIM3: Mean", 10.0, "TIM3", "TIM3-", PathObjectFilter.CELLS);
		var cCd3 = markerClassifier("Cytoplasm: CD3: Mean", 10.0, "CD3", "Negative", PathObjectFilter.CELLS);
		var composite = ObjectClassifiers.createCompositeClassifier(cTim3, cCd3);

		var cell = createCell(0, 0);
		cell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 2.0);
		cell.getMeasurementList().put("Cytoplasm: CD3: Mean", 3.0);

		composite.classifyObjects(null, List.of(cell), true);
		assertEquals(PathClass.fromString("TIM3-: Negative"), cell.getPathClass());

		// Standalone check
		cCd3.classifyObjects(null, List.of(cell), true);
		assertEquals(PathClass.fromString("Negative"), cell.getPathClass());
	}

	@Test
	void testSwapLegacyIntensityMeasurementName() {
		// All 4 compartments bidirectional
		assertEquals("Cytoplasm: TIM3: Mean", ObjectClassifiers.swapLegacyIntensityMeasurementName("TIM3: Cytoplasm: Mean"));
		assertEquals("TIM3: Cytoplasm: Mean", ObjectClassifiers.swapLegacyIntensityMeasurementName("Cytoplasm: TIM3: Mean"));

		assertEquals("Nucleus: Foxp3: Median", ObjectClassifiers.swapLegacyIntensityMeasurementName("Foxp3: Nucleus: Median"));
		assertEquals("Foxp3: Nucleus: Median", ObjectClassifiers.swapLegacyIntensityMeasurementName("Nucleus: Foxp3: Median"));

		assertEquals("Membrane: PD1: Std.Dev.", ObjectClassifiers.swapLegacyIntensityMeasurementName("PD1: Membrane: Std.Dev."));
		assertEquals("PD1: Membrane: Std.Dev.", ObjectClassifiers.swapLegacyIntensityMeasurementName("Membrane: PD1: Std.Dev."));

		assertEquals("Cell: DAPI: Max", ObjectClassifiers.swapLegacyIntensityMeasurementName("DAPI: Cell: Max"));
		assertEquals("DAPI: Cell: Max", ObjectClassifiers.swapLegacyIntensityMeasurementName("Cell: DAPI: Max"));

		// Channel names containing ": "
		assertEquals("Cytoplasm: Opal: 520: Mean", ObjectClassifiers.swapLegacyIntensityMeasurementName("Opal: 520: Cytoplasm: Mean"));
		assertEquals("Opal: 520: Cytoplasm: Mean", ObjectClassifiers.swapLegacyIntensityMeasurementName("Cytoplasm: Opal: 520: Mean"));

		// Smoothed prefix
		assertEquals("Smoothed: 25 µm: Cytoplasm: TIM3: Mean",
				ObjectClassifiers.swapLegacyIntensityMeasurementName("Smoothed: 25 µm: TIM3: Cytoplasm: Mean"));
		assertEquals("Smoothed: 25 µm: TIM3: Cytoplasm: Mean",
				ObjectClassifiers.swapLegacyIntensityMeasurementName("Smoothed: 25 µm: Cytoplasm: TIM3: Mean"));

		// Non-matching / unrelated formats must NOT be aliased
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName("Nucleus: CD3 mean"));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName("Nucleus: Area"));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName("Cell: Perimeter"));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName("Nucleus: Cytoplasm: Mean"));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName("Smoothed: 25 µm: Nucleus: Area"));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName("Distance to annotation"));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName(""));
		assertNull(ObjectClassifiers.swapLegacyIntensityMeasurementName(null));
	}

	@Test
	void testExactMatchPrecedenceAndNaNHandling() {
		var cell = createCell(0, 0);
		var ml = cell.getMeasurementList();
		ml.put("Cytoplasm: TIM3: Mean", Double.NaN);
		ml.put("TIM3: Cytoplasm: Mean", 42.0);

		// Exact key exists with NaN -> must NOT fall back to legacy key
		assertTrue(Double.isNaN(ObjectClassifiers.getMeasurementWithLegacyFallback(ml, "Cytoplasm: TIM3: Mean")));
		assertEquals("Cytoplasm: TIM3: Mean", ObjectClassifiers.resolveMeasurementName(ml, "Cytoplasm: TIM3: Mean"));

		// Exact key exists with value -> returns exact value, not swapped value
		ml.put("Cytoplasm: TIM3: Mean", 7.5);
		assertEquals(7.5, ObjectClassifiers.getMeasurementWithLegacyFallback(ml, "Cytoplasm: TIM3: Mean"));
		assertEquals(42.0, ObjectClassifiers.getMeasurementWithLegacyFallback(ml, "TIM3: Cytoplasm: Mean"));
	}

	@Test
	void testMixedV05AndV06CompositeClassifierAndMissingFeatures() {
		// v0.5 channel-first classifier + v0.6+ compartment-first classifiers in one composite
		var cTim3V05 = markerClassifier("TIM3: Cytoplasm: Mean", 10.0, "TIM3", "Ignore*", PathObjectFilter.CELLS);
		var cCd3V06 = markerClassifier("Cytoplasm: CD3: Mean", 10.0, "CD3", "Ignore*", PathObjectFilter.CELLS);
		var cFoxp3V06 = markerClassifier("Nucleus: Foxp3: Mean", 10.0, "Foxp3", "Ignore*", PathObjectFilter.CELLS);
		var composite = ObjectClassifiers.createCompositeClassifier(cTim3V05, cCd3V06, cFoxp3V06);

		// Cell with v0.5 measurements
		var v05Cell = createCell(0, 0);
		v05Cell.getMeasurementList().put("TIM3: Cytoplasm: Mean", 20.0);
		v05Cell.getMeasurementList().put("CD3: Cytoplasm: Mean", 15.0);
		v05Cell.getMeasurementList().put("Foxp3: Nucleus: Mean", 2.0);

		// Cell with v0.6+ measurements
		var v06Cell = createCell(20, 0);
		v06Cell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 20.0);
		v06Cell.getMeasurementList().put("Cytoplasm: CD3: Mean", 3.0);
		v06Cell.getMeasurementList().put("Nucleus: Foxp3: Mean", 18.0);

		var cells = List.of(v05Cell, v06Cell);
		assertTrue(composite.getMissingFeatures(null, cells).isEmpty(),
				"Fallback-matched v0.5/v0.6 features should not be reported as missing");

		composite.classifyObjects(null, cells, true);
		assertEquals(PathClass.fromString("TIM3: CD3"), v05Cell.getPathClass());
		assertEquals(PathClass.fromString("TIM3: Foxp3"), v06Cell.getPathClass());

		// Genuinely missing Watershed feature must NOT be aliased and MUST be reported as missing
		var watershedClassifier = markerClassifier("Nucleus: CD3 mean", 10.0, "CD3", "Ignore*", PathObjectFilter.CELLS);
		var missing = watershedClassifier.getMissingFeatures(null, cells);
		assertEquals(Map.of("Nucleus: CD3 mean", 2), missing);
		watershedClassifier.classifyObjects(null, cells, true);
		assertNull(v05Cell.getPathClass());
		assertNull(v06Cell.getPathClass());
	}

	@Test
	void testJsonRoundTripPreservesSchemaAndBehavior() {
		var cTim3 = markerClassifier("TIM3: Cytoplasm: Mean", 10.0, "TIM3", "Ignore*", PathObjectFilter.CELLS);
		var cCd3 = markerClassifier("Cytoplasm: CD3: Mean", 10.0, "CD3", "Ignore*", PathObjectFilter.CELLS);
		var composite = ObjectClassifiers.createCompositeClassifier(cTim3, cCd3);

		var gson = GsonTools.getDefaultBuilder()
				.registerTypeAdapterFactory(ObjectClassifiers.getTypeAdapterFactory())
				.setPrettyPrinting()
				.create();
		String json = gson.toJson(composite, ObjectClassifier.class);
		assertFalse(json.contains("altMeasurement"), "Transient cache field must not be serialized to JSON");

		@SuppressWarnings("unchecked")
		ObjectClassifier<BufferedImage> roundTripped = gson.fromJson(json, ObjectClassifier.class);

		var v06Cell = createCell(0, 0);
		v06Cell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 20.0);
		v06Cell.getMeasurementList().put("Cytoplasm: CD3: Mean", 2.0);

		assertTrue(roundTripped.getMissingFeatures(null, List.of(v06Cell)).isEmpty());
		roundTripped.classifyObjects(null, List.of(v06Cell), true);
		assertEquals(PathClass.fromString("TIM3"), v06Cell.getPathClass());
	}

	@Test
	void testCompositeClassifierRespectsPerSubClassifierFilter() {
		var cellClassifier = markerClassifier("Cytoplasm: CD3: Mean", 10.0, "CD3", "Ignore*", PathObjectFilter.CELLS);
		var tileClassifier = markerClassifier("Tile: Score", 5.0, "HighTile", "LowTile", PathObjectFilter.TILES);
		var allDetectionsClassifier = markerClassifier("Common: Score", 1.0, "Detected", "Ignore*", PathObjectFilter.DETECTIONS_ALL);

		var compositeCellsAndTiles = ObjectClassifiers.createCompositeClassifier(cellClassifier, tileClassifier);
		var compositeWithAllDetections = ObjectClassifiers.createCompositeClassifier(cellClassifier, tileClassifier, allDetectionsClassifier);

		var cell = createCell(0, 0);
		cell.getMeasurementList().put("Cytoplasm: CD3: Mean", 20.0);
		cell.getMeasurementList().put("Tile: Score", 100.0); // Present, but cell must NOT be classified by TILES classifier
		cell.getMeasurementList().put("Common: Score", 2.0);

		var tile = createTile(30, 0);
		tile.getMeasurementList().put("Cytoplasm: CD3: Mean", 100.0); // Present, but tile must NOT be classified by CELLS classifier
		tile.getMeasurementList().put("Tile: Score", 10.0);
		tile.getMeasurementList().put("Common: Score", 2.0);

		var annotation = createAnnotation(60, 0);
		annotation.setPathClass(PathClass.fromString("Region"));

		// Test with ImageData hierarchy
		var server = new WrappedBufferedImageServer("test", new BufferedImage(256, 256, BufferedImage.TYPE_INT_RGB));
		ImageData<BufferedImage> imageData = new ImageData<>(server, ImageData.ImageType.FLUORESCENCE);
		imageData.getHierarchy().addObjects(List.of(cell, tile, annotation));

		var compatible = compositeCellsAndTiles.getCompatibleObjects(imageData);
		assertEquals(2, compatible.size());
		assertTrue(compatible.contains(cell));
		assertTrue(compatible.contains(tile));
		assertFalse(compatible.contains(annotation));

		// Classify via ImageData
		compositeCellsAndTiles.classifyObjects(imageData, true);
		assertEquals(PathClass.fromString("CD3"), cell.getPathClass(), "Cell should only receive CELLS classifier");
		assertEquals(PathClass.fromString("HighTile"), tile.getPathClass(), "Tile should only receive TILES classifier");
		assertEquals(PathClass.fromString("Region"), annotation.getPathClass(), "Annotation must remain untouched");

		// Now test with CELLS + TILES + DETECTIONS_ALL
		compositeWithAllDetections.classifyObjects(imageData, true);
		assertEquals(PathClass.fromString("CD3: Detected"), cell.getPathClass());
		assertEquals(PathClass.fromString("HighTile: Detected"), tile.getPathClass());
		assertEquals(PathClass.fromString("Region"), annotation.getPathClass());

		// Test missing features per filter: cell lacks Tile: Score, tile lacks Cytoplasm: CD3: Mean
		var cleanCell = createCell(100, 0);
		cleanCell.getMeasurementList().put("Cytoplasm: CD3: Mean", 20.0);

		var cleanTile = createTile(130, 0);
		cleanTile.getMeasurementList().put("Tile: Score", 10.0);

		assertTrue(compositeCellsAndTiles.getMissingFeatures(null, List.of(cleanCell, cleanTile)).isEmpty(),
				"Cell-only feature should not be checked on tiles and tile-only feature should not be checked on cells");

		// Verify genuinely missing cell feature reports count 1 (cell only), not 2
		var missingCell = createCell(160, 0);
		assertEquals(Map.of("Cytoplasm: CD3: Mean", 1),
				compositeCellsAndTiles.getMissingFeatures(null, List.of(missingCell, cleanTile)));
	}

}
