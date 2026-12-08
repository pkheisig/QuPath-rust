/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.opencv.ml.objects;

import org.bytedeco.javacpp.indexer.FloatIndexer;
import org.bytedeco.javacpp.indexer.IntIndexer;
import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.global.opencv_ml;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.TermCriteria;
import org.bytedeco.opencv.opencv_ml.DTrees;
import org.bytedeco.opencv.opencv_ml.RTrees;
import org.bytedeco.opencv.opencv_ml.TrainData;
import org.junit.jupiter.api.Test;
import qupath.lib.classifiers.object.ObjectClassifier;
import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.io.GsonTools;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.measurements.MeasurementListFactory;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;
import qupath.lib.rust.RustMeasurementList;
import qupath.lib.scripting.QP;
import qupath.opencv.ml.CompiledTreeForest;
import qupath.opencv.ml.OpenCVClassifiers;
import qupath.opencv.ml.OpenCVClassifiers.OpenCVStatModel;
import qupath.opencv.ml.objects.features.DefaultFeatureExtractor;
import qupath.opencv.ml.objects.features.FeatureExtractor;
import qupath.opencv.ml.objects.features.FeatureExtractors;

import java.awt.image.BufferedImage;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Random;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertFalse;
import static org.junit.jupiter.api.Assertions.assertNotNull;
import static org.junit.jupiter.api.Assertions.assertTrue;

/**
 * Exhaustive bit-exact parity tests for {@link CompiledTreeForest}, native {@code classify.rs},
 * {@link OpenCVMLClassifier}, {@link DefaultFeatureExtractor}, and flattened parallel
 * {@code SimpleClassifier} / {@code CompositeClassifier} against stock OpenCV 4.11.0.
 */
@SuppressWarnings("javadoc")
class TestCompiledTreeParity {

    private static PathObject createCell(double x, double y, MeasurementList ml) {
        var roi = ROIs.createRectangleROI(x, y, 10, 10, ImagePlane.getDefaultPlane());
        var nuc = ROIs.createRectangleROI(x + 2, y + 2, 6, 6, ImagePlane.getDefaultPlane());
        return PathObjects.createCellObject(roi, nuc, null, ml);
    }

    private static PathObject createTile(double x, double y, MeasurementList ml) {
        var roi = ROIs.createRectangleROI(x, y, 20, 20, ImagePlane.getDefaultPlane());
        return PathObjects.createTileObject(roi, null, ml);
    }

    private static PathObject createAnnotation(double x, double y) {
        var roi = ROIs.createRectangleROI(x, y, 50, 50, ImagePlane.getDefaultPlane());
        return PathObjects.createAnnotationObject(roi);
    }

    /**
     * Train a raw OpenCV {@link RTrees} model on synthetic multi-class data with the given label values.
     */
    private static RTrees trainRawRTrees(int nFeatures, int[] labelValues, int nPerClass, int nTrees, long seed) {
        opencv_core.setRNGSeed(1012);
        Random rng = new Random(seed);
        int nClasses = labelValues.length;
        int nTotal = nClasses * nPerClass;

        RTrees rt = RTrees.create();
        rt.setMaxDepth(10);
        rt.setMinSampleCount(2);
        rt.setCVFolds(0);
        rt.setUseSurrogates(false);
        rt.setTermCriteria(new TermCriteria(TermCriteria.COUNT, nTrees, 0));

        try (Mat samples = new Mat(nTotal, nFeatures, opencv_core.CV_32FC1);
             Mat targets = new Mat(nTotal, 1, opencv_core.CV_32SC1)) {
            FloatIndexer sIdx = samples.createIndexer();
            IntIndexer tIdx = targets.createIndexer();
            int row = 0;
            for (int c = 0; c < nClasses; c++) {
                float center = c * 12.0f;
                for (int i = 0; i < nPerClass; i++) {
                    for (int f = 0; f < nFeatures; f++) {
                        float v = center + (float) (rng.nextGaussian() * 4.5) + (f % 3) * 0.5f;
                        // Inject occasional FLT_MAX in training data too
                        if (rng.nextDouble() < 0.02)
                            v = Float.MAX_VALUE;
                        sIdx.put(row, f, v);
                    }
                    tIdx.put(row, 0, labelValues[c]);
                    row++;
                }
            }
            sIdx.release();
            tIdx.release();
            try (TrainData td = TrainData.create(samples, opencv_ml.ROW_SAMPLE, targets)) {
                rt.train(td);
            }
        }
        return rt;
    }

    /**
     * Train a raw OpenCV {@link DTrees} model on synthetic multi-class data with the given label values.
     */
    private static DTrees trainRawDTrees(int nFeatures, int[] labelValues, int nPerClass, long seed) {
        opencv_core.setRNGSeed(1012);
        Random rng = new Random(seed);
        int nClasses = labelValues.length;
        int nTotal = nClasses * nPerClass;

        DTrees dt = DTrees.create();
        dt.setMaxDepth(10);
        dt.setMinSampleCount(2);
        dt.setCVFolds(0);
        dt.setUseSurrogates(false);
        dt.setUse1SERule(false);

        try (Mat samples = new Mat(nTotal, nFeatures, opencv_core.CV_32FC1);
             Mat targets = new Mat(nTotal, 1, opencv_core.CV_32SC1)) {
            FloatIndexer sIdx = samples.createIndexer();
            IntIndexer tIdx = targets.createIndexer();
            int row = 0;
            for (int c = 0; c < nClasses; c++) {
                float center = c * 10.0f;
                for (int i = 0; i < nPerClass; i++) {
                    for (int f = 0; f < nFeatures; f++) {
                        float v = center + (float) (rng.nextGaussian() * 3.5);
                        sIdx.put(row, f, v);
                    }
                    tIdx.put(row, 0, labelValues[c]);
                    row++;
                }
            }
            sIdx.release();
            tIdx.release();
            try (TrainData td = TrainData.create(samples, opencv_ml.ROW_SAMPLE, targets)) {
                dt.train(td);
            }
        }
        return dt;
    }

    /**
     * Build a challenging test matrix containing normal values, NaNs, FLT_MAX, mixed NaN+FLT_MAX,
     * and extreme floats to exercise every OpenCV 4.11.0 branch rule.
     */
    private static float[] generateAdversarialSamples(int nRows, int nFeatures, int nClasses, long seed) {
        Random rng = new Random(seed);
        float[] data = new float[nRows * nFeatures];
        for (int r = 0; r < nRows; r++) {
            float base = (r % nClasses) * 12.0f;
            int mode = r % 10;
            for (int f = 0; f < nFeatures; f++) {
                float v = base + (float) (rng.nextGaussian() * 6.0);
                if (mode == 1 && f % 3 == 0) {
                    v = Float.NaN;
                } else if (mode == 2 && f % 3 == 1) {
                    v = Float.MAX_VALUE;
                } else if (mode == 3) {
                    v = (f % 2 == 0) ? Float.NaN : Float.MAX_VALUE;
                } else if (mode == 4 && f == 0) {
                    v = Float.POSITIVE_INFINITY;
                } else if (mode == 5 && f == 0) {
                    v = Float.NEGATIVE_INFINITY;
                } else if (mode == 6) {
                    v = Float.NaN;
                } else if (mode == 7) {
                    v = Float.MAX_VALUE;
                }
                data[r * nFeatures + f] = v;
            }
        }
        return data;
    }

    private static void assertRTreesDenseParity(RTrees rt, int nFeatures, int nRows, int nClasses, boolean contiguousLabels) {
        CompiledTreeForest forest = CompiledTreeForest.compile(rt);
        assertNotNull(forest, "RTrees model should compile cleanly");
        assertTrue(forest.isRTrees());
        assertEquals(nClasses, forest.getNumClasses());

        float[] sampleData = generateAdversarialSamples(nRows, nFeatures, nClasses, 4242L + nClasses);
        int[] refLabels = new int[nRows];
        float[] refWinProbs = new float[nRows];
        float[] refAllProbs = contiguousLabels ? new float[nRows * nClasses] : null;

        // Ground-truth OpenCV 4.11.0 predict + getVotes
        try (Mat samples = new Mat(nRows, nFeatures, opencv_core.CV_32FC1);
             Mat rawResults = new Mat();
             Mat votes = new Mat()) {
            FloatBuffer sb = samples.createBuffer();
            sb.put(sampleData);

            rt.predict(samples, rawResults, RTrees.PREDICT_AUTO);
            rawResults.convertTo(rawResults, opencv_core.CV_32SC1);
            IntIndexer rIdx = rawResults.createIndexer();
            for (int i = 0; i < nRows; i++) {
                refLabels[i] = rIdx.get(i);
            }
            rIdx.release();

            rt.getVotes(samples, votes, RTrees.PREDICT_AUTO);
            IntIndexer vIdx = votes.createIndexer();
            int vc = votes.cols();
            int[] orderedClasses = new int[vc];
            for (int c = 0; c < vc; c++) {
                orderedClasses[c] = vIdx.get(0, c);
            }
            for (int i = 0; i < nRows; i++) {
                double sum = 0;
                int maxCount = -1;
                int maxInd = -1;
                for (int c = 0; c < vc; c++) {
                    int cnt = vIdx.get(i + 1, c);
                    if (cnt > maxCount) {
                        maxCount = cnt;
                        maxInd = c;
                    }
                    sum += cnt;
                }
                assertEquals(refLabels[i], orderedClasses[maxInd], "OpenCV predict vs getVotes sanity check row " + i);
                refWinProbs[i] = (float) (maxCount / sum);
                if (refAllProbs != null) {
                    for (int c = 0; c < vc; c++) {
                        refAllProbs[i * nClasses + orderedClasses[c]] = (float) (vIdx.get(i + 1, c) / sum);
                    }
                }
            }
            vIdx.release();
        }

        // 1. Java parallel dense parity
        int[] javaLabels = new int[nRows];
        float[] javaWinProbs = new float[nRows];
        float[] javaAllProbs = contiguousLabels ? new float[nRows * nClasses] : null;
        forest.predictDenseJava(sampleData, nRows, nFeatures, javaLabels, javaWinProbs, javaAllProbs);

        int mismatches = 0;
        for (int i = 0; i < nRows; i++) {
            if (javaLabels[i] != refLabels[i])
                mismatches++;
            assertEquals(refWinProbs[i], javaWinProbs[i], 0.0f, "Java winning prob mismatch at row " + i);
            if (refAllProbs != null) {
                for (int c = 0; c < nClasses; c++) {
                    assertEquals(refAllProbs[i * nClasses + c], javaAllProbs[i * nClasses + c], 0.0f,
                            "Java class prob mismatch at row " + i + " col " + c);
                }
            }
        }
        assertEquals(0, mismatches, "Java CompiledTreeForest must have 0 label mismatches vs OpenCV 4.11.0");

        // 2. Native Rust dense parity (when native library is loaded)
        if (CompiledTreeForest.isNativeDenseAvailable()) {
            int[] rustLabels = new int[nRows];
            float[] rustWinProbs = new float[nRows];
            float[] rustAllProbs = contiguousLabels ? new float[nRows * nClasses] : null;
            assertTrue(forest.tryPredictDenseRust(sampleData, nRows, nFeatures, rustLabels, rustWinProbs, rustAllProbs),
                    "Native Rust qupath_classify_rtrees_dense should succeed");

            int rustMismatches = 0;
            for (int i = 0; i < nRows; i++) {
                if (rustLabels[i] != refLabels[i])
                    rustMismatches++;
                assertEquals(refWinProbs[i], rustWinProbs[i], 0.0f, "Rust winning prob mismatch at row " + i);
                if (refAllProbs != null) {
                    for (int c = 0; c < nClasses; c++) {
                        assertEquals(refAllProbs[i * nClasses + c], rustAllProbs[i * nClasses + c], 0.0f,
                                "Rust class prob mismatch at row " + i + " col " + c);
                    }
                }
            }
            assertEquals(0, rustMismatches, "Rust qupath_classify_rtrees_dense must have 0 label mismatches vs OpenCV 4.11.0");
        }
    }

    @Test
    void testRTreesMultiClassAndBinaryBitExactParity() {
        // Multi-class (4 classes, 16 features, 50 trees, 3000 rows -> exercises parallel paths!)
        RTrees multi = trainRawRTrees(16, new int[] { 0, 1, 2, 3 }, 60, 50, 1001L);
        assertRTreesDenseParity(multi, 16, 3000, 4, true);

        // Binary (2 classes, 10 features, 30 trees, 2500 rows)
        RTrees binary = trainRawRTrees(10, new int[] { 0, 1 }, 80, 30, 2002L);
        assertRTreesDenseParity(binary, 10, 2500, 2, true);
    }

    @Test
    void testNonContiguousClassLabelsParity() {
        // Non-contiguous class_labels = [0, 2, 5] for both RTrees and DTrees!
        int[] labels = new int[] { 0, 2, 5 };
        RTrees rt = trainRawRTrees(8, labels, 50, 40, 3003L);
        assertRTreesDenseParity(rt, 8, 2500, 3, false);

        DTrees dt = trainRawDTrees(8, labels, 50, 4004L);
        CompiledTreeForest dtForest = CompiledTreeForest.compile(dt);
        assertNotNull(dtForest, "DTrees model with non-contiguous labels should compile cleanly");
        assertFalse(dtForest.isRTrees());

        int nRows = 2500;
        float[] sampleData = generateAdversarialSamples(nRows, 8, 3, 5005L);
        int[] refLabels = new int[nRows];
        try (Mat samples = new Mat(nRows, 8, opencv_core.CV_32FC1);
             Mat rawResults = new Mat()) {
            FloatBuffer sb = samples.createBuffer();
            sb.put(sampleData);
            dt.predict(samples, rawResults, 0);
            rawResults.convertTo(rawResults, opencv_core.CV_32SC1);
            IntIndexer rIdx = rawResults.createIndexer();
            for (int i = 0; i < nRows; i++) {
                refLabels[i] = rIdx.get(i);
            }
            rIdx.release();
        }

        int[] javaLabels = new int[nRows];
        dtForest.predictDenseJava(sampleData, nRows, 8, javaLabels, null, null);
        for (int i = 0; i < nRows; i++) {
            assertEquals(refLabels[i], javaLabels[i], "DTrees Java mismatch at row " + i);
        }

        if (CompiledTreeForest.isNativeDenseAvailable()) {
            int[] rustLabels = new int[nRows];
            assertTrue(dtForest.tryPredictDenseRust(sampleData, nRows, 8, rustLabels, null, null));
            for (int i = 0; i < nRows; i++) {
                assertEquals(refLabels[i], rustLabels[i], "DTrees Rust mismatch at row " + i);
            }
        }
    }

    @Test
    void testMixedMeasurementListsV05V06SwapExactKeyNaNAndRustMmapParity() {
        @SuppressWarnings("unused")
        var dummy = QP.getCoreClasses();

        // Classifier expects 8 features using v0.6+ compartment-first names + 2 unused extra features (total 10)
        List<String> modelFeatures = List.of(
                "Cytoplasm: CD3: Mean",
                "Cytoplasm: CD8: Mean",
                "Nucleus: Foxp3: Mean",
                "Membrane: PD1: Mean",
                "Cell: DAPI: Mean",
                "Cytoplasm: TIM3: Mean",
                "Nucleus: Area",
                "Cell: Perimeter",
                "Unused: Extra1",
                "Unused: Extra2"
        );
        int nFeatures = modelFeatures.size();
        RTrees rawRt = trainRawRTrees(nFeatures, new int[] { 0, 1, 2 }, 60, 40, 6006L);
        OpenCVStatModel statModel = OpenCVClassifiers.wrapStatModel(rawRt);
        CompiledTreeForest forest = statModel.getCompiledTreeForest();
        assertNotNull(forest);

        List<PathClass> pathClasses = List.of(
                PathClass.fromString("Ignore*"),
                PathClass.fromString("CD3"),
                PathClass.fromString("Tumor")
        );

        // v0.5 channel-first schema (swapped names!)
        List<String> v05SchemaNames = List.of(
                "CD3: Cytoplasm: Mean",
                "CD8: Cytoplasm: Mean",
                "Foxp3: Nucleus: Mean",
                "PD1: Membrane: Mean",
                "DAPI: Cell: Mean",
                "TIM3: Cytoplasm: Mean",
                "Nucleus: Area",
                "Cell: Perimeter",
                "Unused: Extra1",
                "Unused: Extra2"
        );

        // Schema with BOTH exact v0.6 key and legacy v0.5 key (tests exact-key NaN precedence!)
        List<String> bothKeysSchema = new ArrayList<>(modelFeatures);
        bothKeysSchema.add("CD3: Cytoplasm: Mean");

        int nCells = 2400;
        float[] denseRef = generateAdversarialSamples(nCells, nFeatures, 3, 7007L);
        // Force row 0..9 to have NaN in feature 0 for exact-key precedence verification
        for (int i = 0; i < 10; i++) {
            denseRef[i * nFeatures] = Float.NaN;
        }

        // Compute ground-truth OpenCV predictions & winning probabilities
        int[] refPreds = new int[nCells];
        float[] refProbs = new float[nCells];
        try (Mat samples = new Mat(nCells, nFeatures, opencv_core.CV_32FC1);
             Mat votes = new Mat()) {
            FloatBuffer sb = samples.createBuffer();
            sb.put(denseRef);
            rawRt.getVotes(samples, votes, RTrees.PREDICT_AUTO);
            IntIndexer vIdx = votes.createIndexer();
            int vc = votes.cols();
            int[] ordered = new int[vc];
            for (int c = 0; c < vc; c++)
                ordered[c] = vIdx.get(0, c);
            for (int i = 0; i < nCells; i++) {
                double sum = 0;
                int best = -1, bestIdx = 0;
                for (int c = 0; c < vc; c++) {
                    int cnt = vIdx.get(i + 1, c);
                    if (cnt > best) {
                        best = cnt;
                        bestIdx = c;
                    }
                    sum += cnt;
                }
                refPreds[i] = ordered[bestIdx];
                refProbs[i] = (float) (best / sum);
            }
            vIdx.release();
        }

        // Allocate a real native memory segment backing RustMeasurementList rows (first 1600 cells)
        int nRustCells = 1600;
        int strideBoth = bothKeysSchema.size();
        try (Arena arena = Arena.ofShared()) {
            // Layout: cells [0..10) use bothKeysSchema (stride 11), [10..800) use modelFeatures (stride 10), [800..1600) use v05SchemaNames (stride 10)
            int totalFloats = 10 * strideBoth + (nRustCells - 10) * nFeatures;
            MemorySegment measSeg = arena.allocate(ValueLayout.JAVA_FLOAT, totalFloats);
            Object keepAlive = new Object();
            var schemaV06 = new RustMeasurementList.Schema(modelFeatures);
            var schemaV05 = new RustMeasurementList.Schema(v05SchemaNames);
            var schemaBoth = new RustMeasurementList.Schema(bothKeysSchema);

            List<PathObject> cells = new ArrayList<>(nCells);
            int curOff = 0;
            for (int i = 0; i < nCells; i++) {
                MeasurementList ml;
                if (i < 10) {
                    // Exact key = NaN, legacy fallback key = 999.0 -> MUST read NaN (exact key wins!)
                    for (int f = 0; f < nFeatures; f++) {
                        measSeg.setAtIndex(ValueLayout.JAVA_FLOAT, curOff + f, denseRef[i * nFeatures + f]);
                    }
                    measSeg.setAtIndex(ValueLayout.JAVA_FLOAT, curOff + nFeatures, 999.0f);
                    ml = new RustMeasurementList(keepAlive, measSeg, curOff, strideBoth, schemaBoth);
                    curOff += strideBoth;
                } else if (i < 800) {
                    for (int f = 0; f < nFeatures; f++) {
                        measSeg.setAtIndex(ValueLayout.JAVA_FLOAT, curOff + f, denseRef[i * nFeatures + f]);
                    }
                    ml = new RustMeasurementList(keepAlive, measSeg, curOff, nFeatures, schemaV06);
                    curOff += nFeatures;
                } else if (i < nRustCells) {
                    for (int f = 0; f < nFeatures; f++) {
                        measSeg.setAtIndex(ValueLayout.JAVA_FLOAT, curOff + f, denseRef[i * nFeatures + f]);
                    }
                    ml = new RustMeasurementList(keepAlive, measSeg, curOff, nFeatures, schemaV05);
                    curOff += nFeatures;
                    // Mutate one RustMeasurementList to exercise copy-on-write delegate handling!
                    if (i == 900) {
                        ml.put("CD3: Cytoplasm: Mean", denseRef[i * nFeatures]);
                        ml.close();
                    }
                } else if (i < 2000) {
                    // Closed FloatList (half v0.6, half v0.5)
                    float[] vals = new float[nFeatures];
                    System.arraycopy(denseRef, i * nFeatures, vals, 0, nFeatures);
                    ml = MeasurementListFactory.createClosedFloatList((i % 2 == 0) ? modelFeatures : v05SchemaNames, vals);
                } else if (i < 2200) {
                    // Closed DoubleList
                    ml = MeasurementListFactory.createMeasurementList(nFeatures, MeasurementList.MeasurementListType.DOUBLE);
                    List<String> keys = (i % 2 == 0) ? modelFeatures : v05SchemaNames;
                    for (int f = 0; f < nFeatures; f++) {
                        ml.put(keys.get(f), denseRef[i * nFeatures + f]);
                    }
                    ml.close();
                } else {
                    // Open (unclosed) FloatList
                    ml = MeasurementListFactory.createMeasurementList(nFeatures, MeasurementList.MeasurementListType.FLOAT);
                    List<String> keys = (i % 2 == 0) ? modelFeatures : v05SchemaNames;
                    for (int f = 0; f < nFeatures; f++) {
                        ml.put(keys.get(f), denseRef[i * nFeatures + f]);
                    }
                }
                cells.add(createCell(i * 12, 0, ml));
            }

            FeatureExtractor<BufferedImage> extractor = FeatureExtractors.createMeasurementListFeatureExtractor(modelFeatures);
            var mlClassifier = OpenCVMLClassifier.create(statModel, PathObjectFilter.CELLS, extractor, pathClasses);

            // Schema-cached missing features check must report 0 missing across all 2400 mixed cells
            assertTrue(mlClassifier.getMissingFeatures(null, cells).isEmpty());

            // 1. Test requestProbabilityEstimate = true with resetExistingClass = true
            int classified = OpenCVMLClassifier.classifyObjects(
                    extractor, statModel, pathClasses, null, cells, true, true);
            assertEquals(nCells, classified);
            for (int i = 0; i < nCells; i++) {
                int pred = refPreds[i];
                PathClass expected = (pred == 0) ? null : pathClasses.get(pred); // class 0 is Ignore*
                assertEquals(expected, cells.get(i).getPathClass(), "Class mismatch (prob=true) at cell " + i);
                if (pred == 0) {
                    assertTrue(Double.isNaN(cells.get(i).getClassProbability()), "Ignored class prob must be NaN at cell " + i);
                } else {
                    assertEquals(refProbs[i], cells.get(i).getClassProbability(), 0.0, "Prob mismatch at cell " + i);
                }
            }

            // 2. Test requestProbabilityEstimate = false with resetExistingClass = true
            classified = OpenCVMLClassifier.classifyObjects(
                    extractor, statModel, pathClasses, null, cells, true, false);
            assertEquals(nCells, classified);
            for (int i = 0; i < nCells; i++) {
                int pred = refPreds[i];
                PathClass expected = (pred == 0) ? null : pathClasses.get(pred);
                assertEquals(expected, cells.get(i).getPathClass(), "Class mismatch (prob=false) at cell " + i);
                assertTrue(Double.isNaN(cells.get(i).getClassProbability()), "Prob must be NaN when not requested");
            }

            // 3. Explicitly verify pure-Java object evaluator AND native Rust mmap evaluator directly
            DefaultFeatureExtractor<BufferedImage> dfe = (DefaultFeatureExtractor<BufferedImage>) extractor;
            int[] activeIdx = forest.getActiveFeatureIndices();
            String[] allNames = dfe.getFeatureNameArray();
            String[] allAlts = dfe.getAltFeatureNameArray();
            String[] activeNames = new String[activeIdx.length];
            String[] activeAlts = new String[activeIdx.length];
            for (int k = 0; k < activeIdx.length; k++) {
                activeNames[k] = allNames[activeIdx[k]];
                activeAlts[k] = allAlts[activeIdx[k]];
            }

            int[] javaPreds = new int[nCells];
            float[] javaProbs = new float[nCells];
            forest.predictObjectsJava(cells, activeNames, activeAlts, javaPreds, javaProbs);
            for (int i = 0; i < nCells; i++) {
                assertEquals(refPreds[i], javaPreds[i], "Java object fast-path mismatch at cell " + i);
                assertEquals(refProbs[i], javaProbs[i], 0.0f, "Java object prob mismatch at cell " + i);
            }

            if (CompiledTreeForest.isNativeFlatAvailable()) {
                int[] rustPreds = new int[nCells];
                float[] rustProbs = new float[nCells];
                assertTrue(forest.tryPredictObjectsRustMmap(cells, activeNames, activeAlts, rustPreds, rustProbs, 1));
                for (int i = 0; i < nCells; i++) {
                    assertEquals(refPreds[i], rustPreds[i], "Rust mmap fast-path mismatch at cell " + i);
                    assertEquals(refProbs[i], rustProbs[i], 0.0f, "Rust mmap prob mismatch at cell " + i);
                }
            }
        }
    }

    @Test
    void testNestedFourLevelCompositeWithFiltersIgnoreAndIntensityClasses() {
        @SuppressWarnings("unused")
        var dummy = QP.getCoreClasses();

        // Train a deterministic 1-feature RTrees separating low (<5) -> Ignore* vs high (>15) -> MLHit
        OpenCVStatModel rtModel = OpenCVClassifiers.createStatModel(RTrees.class);
        try (Mat samples = new Mat(40, 1, opencv_core.CV_32FC1);
             Mat targets = new Mat(40, 1, opencv_core.CV_32SC1)) {
            FloatIndexer sIdx = samples.createIndexer();
            IntIndexer tIdx = targets.createIndexer();
            for (int i = 0; i < 20; i++) {
                sIdx.put(i, 0, i * 0.2f);
                tIdx.put(i, 0, 0);
                sIdx.put(20 + i, 0, 20.0f + i * 0.5f);
                tIdx.put(20 + i, 0, 1);
            }
            sIdx.release();
            tIdx.release();
            try (TrainData td = rtModel.createTrainData(samples, targets, null, false)) {
                rtModel.train(td);
            }
        }

        var mlCellClassifier = OpenCVMLClassifier.<BufferedImage>create(
                rtModel,
                PathObjectFilter.CELLS,
                FeatureExtractors.createMeasurementListFeatureExtractor(List.of("TIM3: Cytoplasm: Mean")),
                List.of(PathClass.fromString("Ignore*"), PathClass.fromString("MLHit")));

        var cIntensity = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Cytoplasm: Intensity: Mean")
                .cells()
                .threshold(10.0)
                .aboveEquals("2+")
                .below("Negative")
                .build();
        var cCd3 = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("CD3: Cytoplasm: Mean")
                .cells()
                .threshold(10.0)
                .aboveEquals("CD3")
                .below("Ignore*")
                .build();
        var cCd8 = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Cytoplasm: CD8: Mean")
                .cells()
                .threshold(10.0)
                .aboveEquals("CD8")
                .below("Background*")
                .build();
        var cTile = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Tile: Score")
                .tiles()
                .threshold(5.0)
                .aboveEquals("HighTile")
                .below("LowTile")
                .build();
        var cAllDet = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Common: Score")
                .detections()
                .threshold(1.0)
                .aboveEquals("Positive")
                .below("Ignore*")
                .build();

        // Build a 4-level nested CompositeClassifier
        var level1 = ObjectClassifiers.createCompositeClassifier(cIntensity, cCd3);
        var level2 = ObjectClassifiers.createCompositeClassifier(level1, cCd8);
        var level3 = ObjectClassifiers.createCompositeClassifier(level2, mlCellClassifier, cTile);
        var level4 = ObjectClassifiers.createCompositeClassifier(level3, cAllDet);

        // Create 5000 cells + 100 tiles + 5 annotations (crosses PARALLEL_THRESHOLD = 4096!)
        List<String> cellSchema = List.of(
                "Cytoplasm: Intensity: Mean",
                "Cytoplasm: CD3: Mean",
                "Cytoplasm: CD8: Mean",
                "Cytoplasm: TIM3: Mean",
                "Common: Score"
        );
        List<String> tileSchema = List.of("Tile: Score", "Common: Score");

        List<PathObject> allObjects = new ArrayList<>(5105);
        for (int i = 0; i < 5000; i++) {
            float inten = (i % 2 == 0) ? 20.0f : 2.0f;
            float cd3 = (i % 3 == 0) ? 15.0f : 1.0f;
            float cd8 = (i % 5 == 0) ? 15.0f : 1.0f;
            float tim3 = (i % 7 == 0) ? 25.0f : 1.0f;
            float common = (i % 11 == 0) ? 2.0f : 0.0f;
            MeasurementList ml = MeasurementListFactory.createClosedFloatList(
                    cellSchema, new float[] { inten, cd3, cd8, tim3, common });
            allObjects.add(createCell(i, 0, ml));
        }
        for (int i = 0; i < 100; i++) {
            float score = (i % 2 == 0) ? 8.0f : 1.0f;
            float common = (i % 3 == 0) ? 2.0f : 0.0f;
            MeasurementList ml = MeasurementListFactory.createClosedFloatList(
                    tileSchema, new float[] { score, common });
            allObjects.add(createTile(i, 50, ml));
        }
        for (int i = 0; i < 5; i++) {
            PathObject ann = createAnnotation(i * 60, 100);
            ann.setPathClass(PathClass.fromString("KeepAnnotation"));
            allObjects.add(ann);
        }

        // Verify per-filter missing features (cells lack Tile: Score, tiles lack cell features -> 0 missing!)
        assertEquals(Map.of(), level4.getMissingFeatures(null, allObjects));

        int changed = level4.classifyObjects(null, allObjects, true);
        assertEquals(5100, changed, "All 5000 cells + 100 tiles should change from null, annotations untouched");

        for (int i = 0; i < 5000; i++) {
            List<String> expectedParts = new ArrayList<>();
            expectedParts.add((i % 2 == 0) ? "2+" : "Negative");
            if (i % 3 == 0) expectedParts.add("CD3");
            if (i % 5 == 0) expectedParts.add("CD8");
            if (i % 7 == 0) expectedParts.add("MLHit");
            if (i % 11 == 0) expectedParts.add("Positive");
            assertEquals(PathClass.fromCollection(expectedParts), allObjects.get(i).getPathClass(),
                    "Cell " + i + " nested composite class mismatch");
        }
        for (int i = 0; i < 100; i++) {
            List<String> expectedParts = new ArrayList<>();
            expectedParts.add((i % 2 == 0) ? "HighTile" : "LowTile");
            if (i % 3 == 0) expectedParts.add("Positive");
            assertEquals(PathClass.fromCollection(expectedParts), allObjects.get(5000 + i).getPathClass(),
                    "Tile " + i + " nested composite class mismatch");
        }
        for (int i = 0; i < 5; i++) {
            assertEquals(PathClass.fromString("KeepAnnotation"), allObjects.get(5100 + i).getPathClass());
        }

        // Verify standalone resetExistingClass=true still retains intensity class (Tumor: 2+ -> MLHit: 2+)
        PathObject gradedCell = createCell(0, 200, MeasurementListFactory.createClosedFloatList(
                List.of("Cytoplasm: TIM3: Mean"), new float[] { 25.0f }));
        gradedCell.setPathClass(PathClass.fromString("Tumor: 2+"));
        mlCellClassifier.classifyObjects(null, List.of(gradedCell), true);
        assertEquals(PathClass.fromString("MLHit: 2+"), gradedCell.getPathClass());

        // Verify JSON serialization contains no transient cache fields
        String json = GsonTools.getInstance(true).toJson(level4, ObjectClassifier.class);
        assertFalse(json.contains("flatClassifiers"), "Transient flatClassifiers must not be serialized");
        assertFalse(json.contains("compiledForest"), "Transient compiledForest must not be serialized");
        assertFalse(json.contains("cachedMeasurementNames"), "Transient cachedMeasurementNames must not be serialized");
    }

    @Test
    void testCompiledForestInvalidatedOnRetrain() {
        OpenCVStatModel model = OpenCVClassifiers.createStatModel(RTrees.class);
        try (Mat samples = new Mat(30, 1, opencv_core.CV_32FC1);
             Mat targets = new Mat(30, 1, opencv_core.CV_32SC1)) {
            FloatIndexer sIdx = samples.createIndexer();
            IntIndexer tIdx = targets.createIndexer();
            for (int i = 0; i < 15; i++) {
                sIdx.put(i, 0, i * 0.2f);
                tIdx.put(i, 0, 0);
                sIdx.put(15 + i, 0, 20.0f + i * 0.2f);
                tIdx.put(15 + i, 0, 1);
            }
            sIdx.release();
            tIdx.release();
            try (TrainData td = model.createTrainData(samples, targets, null, false)) {
                model.train(td);
            }
        }

        var extractor = FeatureExtractors.<BufferedImage>createMeasurementListFeatureExtractor(List.of("F0"));
        var classes = List.of(PathClass.fromString("ClassA"), PathClass.fromString("ClassB"));
        var classifier = OpenCVMLClassifier.create(model, PathObjectFilter.CELLS, extractor, classes);

        PathObject lowCell = createCell(0, 0, MeasurementListFactory.createClosedFloatList(List.of("F0"), new float[] { 1.0f }));
        PathObject highCell = createCell(20, 0, MeasurementListFactory.createClosedFloatList(List.of("F0"), new float[] { 25.0f }));

        classifier.classifyObjects(null, List.of(lowCell, highCell), true);
        assertEquals(PathClass.fromString("ClassA"), lowCell.getPathClass());
        assertEquals(PathClass.fromString("ClassB"), highCell.getPathClass());

        // Retrain with inverted labels -> cached CompiledTreeForest MUST be invalidated!
        try (Mat samples = new Mat(30, 1, opencv_core.CV_32FC1);
             Mat targets = new Mat(30, 1, opencv_core.CV_32SC1)) {
            FloatIndexer sIdx = samples.createIndexer();
            IntIndexer tIdx = targets.createIndexer();
            for (int i = 0; i < 15; i++) {
                sIdx.put(i, 0, i * 0.2f);
                tIdx.put(i, 0, 1);
                sIdx.put(15 + i, 0, 20.0f + i * 0.2f);
                tIdx.put(15 + i, 0, 0);
            }
            sIdx.release();
            tIdx.release();
            try (TrainData td = model.createTrainData(samples, targets, null, false)) {
                model.train(td);
            }
        }

        classifier.classifyObjects(null, List.of(lowCell, highCell), true);
        assertEquals(PathClass.fromString("ClassB"), lowCell.getPathClass());
        assertEquals(PathClass.fromString("ClassA"), highCell.getPathClass());
    }
}
