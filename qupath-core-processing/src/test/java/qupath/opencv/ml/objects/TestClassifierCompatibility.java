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

package qupath.opencv.ml.objects;

import org.bytedeco.javacpp.indexer.FloatIndexer;
import org.bytedeco.javacpp.indexer.IntIndexer;
import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_ml.DTrees;
import org.junit.jupiter.api.Test;
import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.io.GsonTools;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;
import qupath.lib.scripting.QP;
import qupath.opencv.ml.OpenCVClassifiers;
import qupath.opencv.ml.OpenCVClassifiers.OpenCVStatModel;
import qupath.opencv.ml.objects.features.FeatureExtractor;
import qupath.opencv.ml.objects.features.FeatureExtractors;

import java.awt.image.BufferedImage;
import java.nio.FloatBuffer;
import java.util.List;
import java.util.Map;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertTrue;

@SuppressWarnings("javadoc")
class TestClassifierCompatibility {

	private static PathObject createCell(double x, double y) {
		var roi = ROIs.createRectangleROI(x, y, 10, 10, ImagePlane.getDefaultPlane());
		var nuc = ROIs.createRectangleROI(x + 2, y + 2, 6, 6, ImagePlane.getDefaultPlane());
		return PathObjects.createCellObject(roi, nuc, null, null);
	}

	/**
	 * Train a tiny deterministic 1-feature {@link DTrees} model separating low (~0-4.5) vs high (~20-29) values.
	 */
	private static OpenCVStatModel createTrainedThresholdModel() {
		var model = OpenCVClassifiers.createStatModel(DTrees.class);
		int nPerClass = 15;
		int nTotal = nPerClass * 2;
		try (Mat samples = new Mat(nTotal, 1, opencv_core.CV_32FC1);
			 Mat targets = new Mat(nTotal, 1, opencv_core.CV_32SC1)) {
			FloatIndexer sIdx = samples.createIndexer();
			IntIndexer tIdx = targets.createIndexer();
			for (int i = 0; i < nPerClass; i++) {
				sIdx.put(i, 0, i * 0.25f);
				tIdx.put(i, 0, 0);
				sIdx.put(nPerClass + i, 0, 20.0f + i * 0.5f);
				tIdx.put(nPerClass + i, 0, 1);
			}
			sIdx.release();
			tIdx.release();
			var trainData = model.createTrainData(samples, targets, null, false);
			model.train(trainData);
			trainData.close();
		}
		return model;
	}

	@Test
	void testDefaultFeatureExtractorV05AndV06BidirectionalFallback() {
		// Ensure Gson type adapters are registered
		@SuppressWarnings("unused")
		var dummy = QP.getCoreClasses();

		// v0.5 channel-first feature names extracting from v0.6+ compartment-first cells
		var v05FeatureNames = List.of(
				"TIM3: Cytoplasm: Mean",
				"CD3: Membrane: Median",
				"Foxp3: Nucleus: Max",
				"DAPI: Cell: Std.Dev.",
				"Opal: 520: Cytoplasm: Mean"
		);
		FeatureExtractor<BufferedImage> v05Extractor = FeatureExtractors.createMeasurementListFeatureExtractor(v05FeatureNames);

		var v06Cell = createCell(0, 0);
		v06Cell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 11.5);
		v06Cell.getMeasurementList().put("Membrane: CD3: Median", 22.5);
		v06Cell.getMeasurementList().put("Nucleus: Foxp3: Max", 33.5);
		v06Cell.getMeasurementList().put("Cell: DAPI: Std.Dev.", 44.5);
		v06Cell.getMeasurementList().put("Cytoplasm: Opal: 520: Mean", 55.5);

		assertTrue(v05Extractor.getMissingFeatures(null, v06Cell).isEmpty());
		FloatBuffer buf1 = FloatBuffer.allocate(v05FeatureNames.size());
		v05Extractor.extractFeatures(null, List.of(v06Cell), buf1);
		assertEquals(11.5f, buf1.get(0), 1e-5f);
		assertEquals(22.5f, buf1.get(1), 1e-5f);
		assertEquals(33.5f, buf1.get(2), 1e-5f);
		assertEquals(44.5f, buf1.get(3), 1e-5f);
		assertEquals(55.5f, buf1.get(4), 1e-5f);

		// v0.6+ compartment-first feature names extracting from v0.5 channel-first cells
		var v06FeatureNames = List.of(
				"Cytoplasm: TIM3: Mean",
				"Membrane: CD3: Median",
				"Nucleus: Foxp3: Max",
				"Cell: DAPI: Std.Dev.",
				"Nucleus: CD3 mean" // Genuinely absent Watershed format
		);
		FeatureExtractor<BufferedImage> v06Extractor = FeatureExtractors.createMeasurementListFeatureExtractor(v06FeatureNames);

		var v05Cell = createCell(20, 0);
		v05Cell.getMeasurementList().put("TIM3: Cytoplasm: Mean", 1.25);
		v05Cell.getMeasurementList().put("CD3: Membrane: Median", 2.5);
		v05Cell.getMeasurementList().put("Foxp3: Nucleus: Max", 3.75);
		v05Cell.getMeasurementList().put("DAPI: Cell: Std.Dev.", 4.5);

		assertEquals(List.of("Nucleus: CD3 mean"), v06Extractor.getMissingFeatures(null, v05Cell));
		FloatBuffer buf2 = FloatBuffer.allocate(v06FeatureNames.size());
		v06Extractor.extractFeatures(null, List.of(v05Cell), buf2);
		assertEquals(1.25f, buf2.get(0), 1e-5f);
		assertEquals(2.5f, buf2.get(1), 1e-5f);
		assertEquals(3.75f, buf2.get(2), 1e-5f);
		assertEquals(4.5f, buf2.get(3), 1e-5f);
		assertTrue(Float.isNaN(buf2.get(4)), "Genuinely absent Watershed measurement must remain NaN");

		// Verify JSON round-trip does not serialize transient cache and still falls back after deserialization
		var gson = GsonTools.getInstance(true);
		String json = gson.toJson(v05Extractor, FeatureExtractor.class);
		assertFalse(json.contains("cachedAltMeasurements"));
		@SuppressWarnings("unchecked")
		FeatureExtractor<BufferedImage> deserialized = gson.fromJson(json, FeatureExtractor.class);
		assertTrue(deserialized.getMissingFeatures(null, v06Cell).isEmpty());
		FloatBuffer buf3 = FloatBuffer.allocate(v05FeatureNames.size());
		deserialized.extractFeatures(null, List.of(v06Cell), buf3);
		assertEquals(11.5f, buf3.get(0), 1e-5f);
		assertEquals(55.5f, buf3.get(4), 1e-5f);
	}

	@Test
	void testOpenCVMLClassifierCompositeDoesNotDuplicateIntensityClass() {
		var extractor = FeatureExtractors.<BufferedImage>createMeasurementListFeatureExtractor(
				List.of("TIM3: Cytoplasm: Mean"));
		var mlClassifier = OpenCVMLClassifier.create(
				createTrainedThresholdModel(),
				PathObjectFilter.CELLS,
				extractor,
				List.of(PathClass.fromString("Ignore*"), PathClass.fromString("CD3")));

		// 1. Pre-classified Positive cell + composite ML classifier predicting CD3 -> Positive: CD3 (NOT Positive: CD3: Positive)
		var posCell = createCell(0, 0);
		posCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 25.0); // also exercises v0.5->v0.6 fallback in OpenCVMLClassifier!
		posCell.setPathClass(PathClass.fromString("Positive"));

		// 2. Pre-classified Tumor: Positive cell + composite ML classifier predicting CD3 -> Tumor: Positive: CD3
		var tumorPosCell = createCell(20, 0);
		tumorPosCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 25.0);
		tumorPosCell.setPathClass(PathClass.fromString("Tumor: Positive"));

		// 3. Pre-classified Negative cell + composite ML classifier predicting Ignore* -> Negative (NOT Negative: Negative)
		var negCell = createCell(40, 0);
		negCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 1.0);
		negCell.setPathClass(PathClass.fromString("Negative"));

		// 4. Pre-classified Tumor: 2+ cell + composite ML classifier predicting CD3 -> Tumor: 2+: CD3 (NOT Tumor: 2+: CD3: 2+)
		var gradedCell = createCell(60, 0);
		gradedCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 25.0);
		gradedCell.setPathClass(PathClass.fromString("Tumor: 2+"));

		var cells = List.of(posCell, tumorPosCell, negCell, gradedCell);
		assertEquals(Map.of(), mlClassifier.getMissingFeatures(null, cells));

		// Run with resetExistingClass = false (exact mode used inside CompositeClassifier)
		mlClassifier.classifyObjects(null, cells, false);

		assertEquals(PathClass.fromString("Positive: CD3"), posCell.getPathClass());
		assertEquals(PathClass.fromString("Tumor: Positive: CD3"), tumorPosCell.getPathClass());
		assertEquals(PathClass.fromString("Negative"), negCell.getPathClass());
		assertEquals(PathClass.fromString("Tumor: 2+: CD3"), gradedCell.getPathClass());

		// Also verify end-to-end inside a CompositeClassifier where sub-classifier 1 sets Positive/Negative
		var step1 = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Cytoplasm: Marker1: Mean")
				.cells()
				.threshold(10.0)
				.aboveEquals("Positive")
				.below("Negative")
				.build();
		var composite = ObjectClassifiers.createCompositeClassifier(step1, mlClassifier);

		var compPosCell = createCell(80, 0);
		compPosCell.getMeasurementList().put("Cytoplasm: Marker1: Mean", 20.0);
		compPosCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 25.0);

		var compNegCell = createCell(100, 0);
		compNegCell.getMeasurementList().put("Cytoplasm: Marker1: Mean", 2.0);
		compNegCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 1.0);

		composite.classifyObjects(null, List.of(compPosCell, compNegCell), true);
		assertEquals(PathClass.fromString("Positive: CD3"), compPosCell.getPathClass());
		assertEquals(PathClass.fromString("Negative"), compNegCell.getPathClass());

		// 5. Verify standalone (resetExistingClass = true) still retains intensity class as expected
		var standaloneCell = createCell(120, 0);
		standaloneCell.getMeasurementList().put("Cytoplasm: TIM3: Mean", 25.0);
		standaloneCell.setPathClass(PathClass.fromString("Tumor: 2+"));

		mlClassifier.classifyObjects(null, List.of(standaloneCell), true);
		assertEquals(PathClass.fromString("CD3: 2+"), standaloneCell.getPathClass());
	}

}
