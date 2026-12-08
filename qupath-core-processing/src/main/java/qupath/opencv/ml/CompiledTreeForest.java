/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.opencv.ml;

import com.google.gson.JsonArray;
import com.google.gson.JsonElement;
import com.google.gson.JsonObject;
import com.google.gson.JsonParser;
import com.google.gson.Strictness;
import com.google.gson.stream.JsonReader;
import java.io.StringReader;
import org.bytedeco.javacpp.BytePointer;
import org.bytedeco.javacpp.IntPointer;
import org.bytedeco.javacpp.indexer.IntIndexer;
import org.bytedeco.opencv.global.opencv_core;
import org.bytedeco.opencv.opencv_core.FileStorage;
import org.bytedeco.opencv.opencv_core.Mat;
import org.bytedeco.opencv.opencv_core.Scalar;
import org.bytedeco.opencv.opencv_ml.DTrees;
import org.bytedeco.opencv.opencv_ml.RTrees;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.measurements.NumericMeasurementList;
import qupath.lib.objects.PathObject;
import qupath.lib.rust.RustCore;
import qupath.lib.rust.RustMeasurementList;

import java.lang.foreign.Arena;
import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;
import java.lang.ref.Reference;
import java.nio.FloatBuffer;
import java.nio.IntBuffer;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.stream.IntStream;

/**
 * Compiled flat-array evaluator for OpenCV {@link RTrees} and {@link DTrees} classifiers.
 * <p>
 * Preserves bit-exact parity with OpenCV 4.11.0 {@code DTreesImpl::predictTrees}:
 * <ul>
 *   <li>{@code val == Float.MAX_VALUE}: substitutes {@code missingSubst} if present, else branches to {@code defaultDir < 0 ? left : right}</li>
 *   <li>{@code Float.isNaN(val)}: {@code val == Float.MAX_VALUE} is false and {@code val <= thresh} is false, always branching right (or left if split is inversed)</li>
 *   <li>Multi-tree vote ties break toward the lowest class index ({@code votes[c] > bestVotes})</li>
 *   <li>Probability estimates match OpenCV {@code (float)((double) bestVotes / nTrees)}</li>
 * </ul>
 * <p>
 * Evaluates in parallel across all CPU cores, either zero-copy in native Rust ({@code classify.rs})
 * directly over mmap'd {@link RustMeasurementList} / dense {@link Mat} memory, or in pure Java
 * over schema-cached {@link NumericMeasurementList} arrays without allocating an OpenCV feature {@link Mat}.
 */
public final class CompiledTreeForest {

    private static final Logger logger = LoggerFactory.getLogger(CompiledTreeForest.class);

    private static final int JAVA_PARALLEL_THRESHOLD = 2048;
    private static final int RUST_MMAP_MIN_ROWS = 512;
    private static final int RUST_DENSE_MIN_ROWS = 256;

    private static final MethodHandle MH_CLASSIFY_FLAT;
    private static final MethodHandle MH_CLASSIFY_DENSE;

    static {
        var ADDR = ValueLayout.ADDRESS;
        var I32 = ValueLayout.JAVA_INT;
        var I64 = ValueLayout.JAVA_LONG;

        MH_CLASSIFY_FLAT = RustCore.bindOptionalSymbol(
                "qupath_classify_rtrees_flat",
                FunctionDescriptor.of(
                        I32,
                        I64,  // n_rows
                        ADDR, // meas_base_ptr
                        I64,  // meas_total_floats
                        ADDR, // row_offsets_ptr
                        ADDR, // row_counts_ptr
                        ADDR, // row_schema_ids_ptr
                        I64,  // n_schemas
                        I64,  // n_active
                        ADDR, // col_maps_ptr
                        I64,  // n_trees
                        ADDR, // tree_roots_ptr
                        I64,  // n_nodes
                        ADDR, // node_feat_ptr
                        ADDR, // node_thresh_ptr
                        ADDR, // node_left_ptr
                        ADDR, // node_right_ptr
                        ADDR, // node_missing_child_ptr
                        ADDR, // node_class_idx_ptr
                        ADDR, // node_missing_subst_ptr
                        I64,  // n_classes
                        ADDR, // class_labels_ptr
                        ADDR, // out_labels_ptr
                        ADDR  // out_probs_ptr
                ));

        MH_CLASSIFY_DENSE = RustCore.bindOptionalSymbol(
                "qupath_classify_rtrees_dense",
                FunctionDescriptor.of(
                        I32,
                        I64,  // n_rows
                        I64,  // n_cols
                        ADDR, // samples_ptr
                        I64,  // n_trees
                        ADDR, // tree_roots_ptr
                        I64,  // n_nodes
                        ADDR, // node_feat_ptr
                        ADDR, // node_thresh_ptr
                        ADDR, // node_left_ptr
                        ADDR, // node_right_ptr
                        ADDR, // node_missing_child_ptr
                        ADDR, // node_class_idx_ptr
                        ADDR, // node_missing_subst_ptr
                        I64,  // n_classes
                        ADDR, // class_labels_ptr
                        ADDR, // out_labels_ptr
                        ADDR, // out_win_probs_ptr
                        ADDR  // out_all_probs_ptr
                ));
    }

    private final boolean isRTrees;
    private final int expectedVarCount;
    private final int expectedVarAll;
    private final boolean hasVarIdx;
    private final int maxFeatureIdx;
    private final int[] treeRoots;
    private final int[] nodeFeatIdx;
    private final int[] nodeCompactFeatIdx;
    private final float[] nodeThresh;
    private final int[] nodeLeft;
    private final int[] nodeRight;
    private final int[] nodeMissingChild;
    private final int[] nodeClassIdx;
    private final float[] nodeMissingSubst; // null when model has no missing_subst
    private final int[] classLabels;
    private final int[] activeFeatureIndices;
    private final boolean allClassLabelsInRange;

    private CompiledTreeForest(
            boolean isRTrees,
            int expectedVarCount,
            int expectedVarAll,
            boolean hasVarIdx,
            int maxFeatureIdx,
            int[] treeRoots,
            int[] nodeFeatIdx,
            int[] nodeCompactFeatIdx,
            float[] nodeThresh,
            int[] nodeLeft,
            int[] nodeRight,
            int[] nodeMissingChild,
            int[] nodeClassIdx,
            float[] nodeMissingSubst,
            int[] classLabels,
            int[] activeFeatureIndices) {
        this.isRTrees = isRTrees;
        this.expectedVarCount = expectedVarCount;
        this.expectedVarAll = expectedVarAll;
        this.hasVarIdx = hasVarIdx;
        this.maxFeatureIdx = maxFeatureIdx;
        this.treeRoots = treeRoots;
        this.nodeFeatIdx = nodeFeatIdx;
        this.nodeCompactFeatIdx = nodeCompactFeatIdx;
        this.nodeThresh = nodeThresh;
        this.nodeLeft = nodeLeft;
        this.nodeRight = nodeRight;
        this.nodeMissingChild = nodeMissingChild;
        this.nodeClassIdx = nodeClassIdx;
        this.nodeMissingSubst = nodeMissingSubst;
        this.classLabels = classLabels;
        this.activeFeatureIndices = activeFeatureIndices;

        boolean inRange = true;
        int nc = classLabels.length;
        for (int lbl : classLabels) {
            if (lbl < 0 || lbl >= nc) {
                inRange = false;
                break;
            }
        }
        this.allClassLabelsInRange = inRange;
    }

    public static boolean isNativeFlatAvailable() {
        return MH_CLASSIFY_FLAT != null;
    }

    public static boolean isNativeDenseAvailable() {
        return MH_CLASSIFY_DENSE != null;
    }

    /**
     * Compile an OpenCV {@link RTrees} or {@link DTrees} classifier into a flat array representation.
     * Returns {@code null} if the model is not eligible (e.g. Boost, regression, surrogates,
     * categorical predictors, or non-empty priors), signaling the caller to fall back cleanly to OpenCV.
     */
    public static CompiledTreeForest compile(DTrees model) {
        if (model == null || !model.isTrained() || !model.isClassifier())
            return null;

        boolean isRTrees = model instanceof RTrees;
        boolean isExactDTrees = model.getClass() == DTrees.class;
        if (!isRTrees && !isExactDTrees)
            return null; // Exclude Boost and any unknown subclasses

        if (model.getUseSurrogates())
            return null;

        try (Mat priors = model.getPriors()) {
            if (priors != null && !priors.empty())
                return null;
        } catch (Exception e) {
            logger.debug("CompiledTreeForest declined model (priors check failed): {}", e.getMessage());
            return null;
        }

        // Reject models with categorical split subsets
        try (IntPointer subsetsPtr = model.getSubsets()) {
            if (subsetsPtr != null && !subsetsPtr.isNull() && subsetsPtr.limit() > 0)
                return null;
        } catch (Exception e) {
            logger.debug("CompiledTreeForest declined model (subsets check failed): {}", e.getMessage());
            return null;
        }

        int[] treeRoots;
        try (IntPointer rootsPtr = model.getRoots()) {
            if (rootsPtr == null || rootsPtr.isNull() || rootsPtr.limit() <= 0)
                return null;
            int nTrees = (int) rootsPtr.limit();
            if (!isRTrees && nTrees != 1)
                return null;
            treeRoots = new int[nTrees];
            rootsPtr.get(treeRoots, 0, nTrees);
        }

        int nNodes;
        int[] rawLeft;
        int[] rawRight;
        int[] rawSplit;
        int[] rawDefaultDir;
        int[] rawClassIdx;
        double[] rawLeafValue;
        try (DTrees.Node nodesPtr = model.getNodes()) {
            if (nodesPtr == null || nodesPtr.isNull() || nodesPtr.limit() <= 0)
                return null;
            nNodes = (int) nodesPtr.limit();
            rawLeft = new int[nNodes];
            rawRight = new int[nNodes];
            rawSplit = new int[nNodes];
            rawDefaultDir = new int[nNodes];
            rawClassIdx = new int[nNodes];
            rawLeafValue = new double[nNodes];
            for (int i = 0; i < nNodes; i++) {
                nodesPtr.position(i);
                rawLeft[i] = nodesPtr.left();
                rawRight[i] = nodesPtr.right();
                rawSplit[i] = nodesPtr.split();
                rawDefaultDir[i] = nodesPtr.defaultDir();
                rawClassIdx[i] = nodesPtr.classIdx();
                rawLeafValue[i] = nodesPtr.value();
            }
            nodesPtr.position(0);
        }

        int nSplits;
        int[] splitVarIdx;
        int[] splitNext;
        float[] splitThresh;
        boolean[] splitInversed;
        try (DTrees.Split splitsPtr = model.getSplits()) {
            if (splitsPtr == null || splitsPtr.isNull() || splitsPtr.limit() <= 0) {
                nSplits = 0;
                splitVarIdx = new int[0];
                splitNext = new int[0];
                splitThresh = new float[0];
                splitInversed = new boolean[0];
            } else {
                nSplits = (int) splitsPtr.limit();
                splitVarIdx = new int[nSplits];
                splitNext = new int[nSplits];
                splitThresh = new float[nSplits];
                splitInversed = new boolean[nSplits];
                for (int i = 0; i < nSplits; i++) {
                    splitsPtr.position(i);
                    splitVarIdx[i] = splitsPtr.varIdx();
                    splitNext[i] = splitsPtr.next();
                    splitThresh[i] = splitsPtr.c();
                    splitInversed[i] = splitsPtr.inversed();
                }
                splitsPtr.position(0);
            }
        }

        // Read metadata (var_type, var_idx, missing_subst, class_labels) via in-memory FileStorage
        int varCount = model.getVarCount();
        int varAll = -1;
        int[] varType = null;
        int[] varIdx = null;
        float[] missingSubst = null;
        int[] classLabels = null;

        try (FileStorage fs = new FileStorage()) {
            fs.open("model.json", FileStorage.FORMAT_JSON + FileStorage.WRITE + FileStorage.MEMORY);
            BytePointer defNameBp = model.getDefaultName();
            String defName = (defNameBp != null && !defNameBp.isNull()) ? defNameBp.getString() : null;
            model.write(fs, defNameBp);
            String json = fs.releaseAndGetString().getString();
            JsonReader jr = new JsonReader(new StringReader(json));
            jr.setStrictness(Strictness.LENIENT);
            JsonElement parsed = JsonParser.parseReader(jr);
            JsonObject root = (parsed != null && parsed.isJsonObject()) ? parsed.getAsJsonObject() : null;
            JsonObject body = null;
            if (root != null) {
                if (defName != null && root.has(defName) && root.get(defName).isJsonObject()) {
                    body = root.getAsJsonObject(defName);
                } else {
                    for (var entry : root.entrySet()) {
                        if (entry.getValue().isJsonObject()) {
                            body = entry.getValue().getAsJsonObject();
                            break;
                        }
                    }
                }
            }
            if (body == null)
                return null;
            if (body.has("is_classifier") && body.get("is_classifier").getAsInt() == 0)
                return null;
            if (body.has("var_all"))
                varAll = body.get("var_all").getAsInt();
            if (body.has("training_params") && body.get("training_params").isJsonObject()) {
                JsonObject tp = body.getAsJsonObject("training_params");
                if (tp.has("use_surrogates") && tp.get("use_surrogates").getAsInt() != 0)
                    return null;
            }
            varType = readJsonIntArray(body.get("var_type"));
            varIdx = readJsonIntArray(body.get("var_idx"));
            missingSubst = readJsonFloatArray(body.get("missing_subst"));
            classLabels = readJsonIntArray(body.get("class_labels"));
        } catch (Exception e) {
            logger.debug("CompiledTreeForest declined model (FileStorage metadata read failed): {}", e.getMessage());
            return null;
        }

        // Cross-check classLabels against RTrees.getVotes row 0 (ground-truth OpenCV C++ vector)
        if (isRTrees) {
            int dummyCols = (varIdx != null && varIdx.length > 0 && varAll > 1) ? (varAll - 1) : varCount;
            if (dummyCols > 0) {
                try (Mat dummy = new Mat(1, dummyCols, opencv_core.CV_32FC1, Scalar.ZERO);
                     Mat votes = new Mat()) {
                    ((RTrees) model).getVotes(dummy, votes, RTrees.PREDICT_AUTO);
                    if (!votes.empty() && votes.rows() >= 1 && votes.cols() > 0) {
                        int nc = votes.cols();
                        int[] voteLabels = new int[nc];
                        IntIndexer idx = votes.createIndexer();
                        for (int c = 0; c < nc; c++) {
                            voteLabels[c] = idx.get(0, c);
                        }
                        idx.release();
                        if (classLabels == null) {
                            classLabels = voteLabels;
                        } else if (!Arrays.equals(classLabels, voteLabels)) {
                            logger.debug("CompiledTreeForest declined model (class_labels mismatch with getVotes)");
                            return null;
                        }
                    }
                } catch (Exception e) {
                    logger.debug("CompiledTreeForest declined model (getVotes check failed): {}", e.getMessage());
                    return null;
                }
            }
        }

        if (classLabels == null || classLabels.length == 0)
            return null;

        boolean hasVarIdx = varIdx != null && varIdx.length > 0;
        boolean hasMissingSubst = missingSubst != null && missingSubst.length > 0;

        int[] nodeFeatIdx = new int[nNodes];
        Arrays.fill(nodeFeatIdx, -1);
        float[] nodeThresh = new float[nNodes];
        int[] nodeLeft = new int[nNodes];
        Arrays.fill(nodeLeft, -1);
        int[] nodeRight = new int[nNodes];
        Arrays.fill(nodeRight, -1);
        int[] nodeMissingChild = new int[nNodes];
        Arrays.fill(nodeMissingChild, -1);
        int[] nodeClassIdx = new int[nNodes];
        float[] nodeMissingSubst = hasMissingSubst ? new float[nNodes] : null;

        // Walk all reachable nodes from roots, validating bounds, ordered predictors, and acyclicity
        // state: 0 = unvisited, 1 = active on DFS stack, 2 = validated
        byte[] state = new byte[nNodes];
        int[] dfsNode = new int[Math.max(64, nNodes)];
        boolean[] dfsExpanded = new boolean[Math.max(64, nNodes)];
        int maxFeatureIdx = -1;

        for (int root : treeRoots) {
            if (root < 0 || root >= nNodes)
                return null;
            if (state[root] == 2)
                continue;
            int top = 0;
            dfsNode[top] = root;
            dfsExpanded[top] = false;
            top++;
            while (top > 0) {
                top--;
                int n = dfsNode[top];
                boolean expanded = dfsExpanded[top];
                if (expanded) {
                    state[n] = 2;
                    continue;
                }
                if (state[n] == 2)
                    continue;
                if (state[n] == 1)
                    return null; // cycle
                state[n] = 1;

                int origLeft = rawLeft[n];
                if (origLeft < 0) {
                    int cidx = rawClassIdx[n];
                    if (cidx < 0 || cidx >= classLabels.length)
                        return null;
                    if (!isRTrees) {
                        double lv = rawLeafValue[n];
                        if (!Double.isFinite(lv) || lv != (double) classLabels[cidx])
                            return null;
                    }
                    nodeLeft[n] = -1;
                    nodeRight[n] = -1;
                    nodeMissingChild[n] = -1;
                    nodeClassIdx[n] = cidx;
                    state[n] = 2;
                } else {
                    int origRight = rawRight[n];
                    int sidx = rawSplit[n];
                    if (origLeft >= nNodes || origRight < 0 || origRight >= nNodes)
                        return null;
                    if (sidx < 0 || sidx >= nSplits)
                        return null;
                    if (splitNext[sidx] >= 0)
                        return null; // surrogate split chain present

                    int vi = splitVarIdx[sidx];
                    if (vi < 0)
                        return null;
                    if (varType != null) {
                        if (vi >= varType.length || varType[vi] != 0)
                            return null; // categorical predictor
                    }
                    int svidx = hasVarIdx ? (vi < varIdx.length ? varIdx[vi] : -1) : vi;
                    if (svidx < 0)
                        return null;
                    if (hasMissingSubst) {
                        if (vi >= missingSubst.length)
                            return null;
                        nodeMissingSubst[n] = missingSubst[vi];
                    }

                    // Fold split.inversed into left/right while keeping nodeMissingChild faithful to origDefaultDir
                    boolean inv = splitInversed[sidx];
                    int missChild = rawDefaultDir[n] < 0 ? origLeft : origRight;
                    nodeFeatIdx[n] = svidx;
                    nodeThresh[n] = splitThresh[sidx];
                    nodeLeft[n] = inv ? origRight : origLeft;
                    nodeRight[n] = inv ? origLeft : origRight;
                    nodeMissingChild[n] = missChild;
                    nodeClassIdx[n] = rawClassIdx[n];
                    if (svidx > maxFeatureIdx)
                        maxFeatureIdx = svidx;

                    if (state[origLeft] == 1 || state[origRight] == 1)
                        return null;
                    if (top + 3 >= dfsNode.length) {
                        int nextLen = dfsNode.length * 2;
                        dfsNode = Arrays.copyOf(dfsNode, nextLen);
                        dfsExpanded = Arrays.copyOf(dfsExpanded, nextLen);
                    }
                    dfsNode[top] = n;
                    dfsExpanded[top] = true;
                    top++;
                    if (state[origLeft] == 0) {
                        dfsNode[top] = origLeft;
                        dfsExpanded[top] = false;
                        top++;
                    }
                    if (state[origRight] == 0 && origRight != origLeft) {
                        dfsNode[top] = origRight;
                        dfsExpanded[top] = false;
                        top++;
                    }
                }
            }
        }

        // Build compact active feature index table (only features actually split on)
        int[] activeFeatureIndices;
        int[] nodeCompactFeatIdx = new int[nNodes];
        Arrays.fill(nodeCompactFeatIdx, -1);

        if (maxFeatureIdx < 0) {
            activeFeatureIndices = new int[0];
        } else {
            boolean[] used = new boolean[maxFeatureIdx + 1];
            int nActive = 0;
            for (int n = 0; n < nNodes; n++) {
                if (state[n] == 2 && nodeLeft[n] >= 0) {
                    int f = nodeFeatIdx[n];
                    if (!used[f]) {
                        used[f] = true;
                        nActive++;
                    }
                }
            }
            activeFeatureIndices = new int[nActive];
            int[] origToCompact = new int[maxFeatureIdx + 1];
            Arrays.fill(origToCompact, -1);
            int k = 0;
            for (int f = 0; f <= maxFeatureIdx; f++) {
                if (used[f]) {
                    activeFeatureIndices[k] = f;
                    origToCompact[f] = k;
                    k++;
                }
            }
            for (int n = 0; n < nNodes; n++) {
                if (state[n] == 2 && nodeLeft[n] >= 0) {
                    nodeCompactFeatIdx[n] = origToCompact[nodeFeatIdx[n]];
                }
            }
        }

        int expectedVarAll = varAll > 0 ? (varAll - 1) : varCount;
        return new CompiledTreeForest(
                isRTrees,
                varCount,
                expectedVarAll,
                hasVarIdx,
                maxFeatureIdx,
                treeRoots,
                nodeFeatIdx,
                nodeCompactFeatIdx,
                nodeThresh,
                nodeLeft,
                nodeRight,
                nodeMissingChild,
                nodeClassIdx,
                nodeMissingSubst,
                classLabels,
                activeFeatureIndices);
    }

    private static int[] readJsonIntArray(JsonElement el) {
        if (el == null)
            return null;
        if (el.isJsonObject() && el.getAsJsonObject().has("data"))
            el = el.getAsJsonObject().get("data");
        if (!el.isJsonArray())
            return null;
        JsonArray arr = el.getAsJsonArray();
        int n = arr.size();
        int[] out = new int[n];
        for (int i = 0; i < n; i++)
            out[i] = arr.get(i).getAsInt();
        return out;
    }

    private static float[] readJsonFloatArray(JsonElement el) {
        if (el == null)
            return null;
        if (el.isJsonObject() && el.getAsJsonObject().has("data"))
            el = el.getAsJsonObject().get("data");
        if (!el.isJsonArray())
            return null;
        JsonArray arr = el.getAsJsonArray();
        int n = arr.size();
        float[] out = new float[n];
        for (int i = 0; i < n; i++)
            out[i] = arr.get(i).getAsFloat();
        return out;
    }

    public boolean isRTrees() {
        return isRTrees;
    }

    public boolean supportsProbabilities() {
        return isRTrees;
    }

    public int getNumTrees() {
        return treeRoots.length;
    }

    public int getNumNodes() {
        return nodeLeft.length;
    }

    public int getNumClasses() {
        return classLabels.length;
    }

    public int[] getActiveFeatureIndices() {
        return activeFeatureIndices.clone();
    }

    public boolean canPredictFeatureCount(int nFeatures) {
        if (nFeatures <= maxFeatureIdx)
            return false;
        if (!hasVarIdx) {
            return nFeatures == expectedVarCount;
        }
        return nFeatures == expectedVarAll || nFeatures == expectedVarCount;
    }

    public boolean canPredictMat(Mat samples, boolean wantProbabilities) {
        if (samples == null || samples.empty()
                || samples.type() != opencv_core.CV_32FC1
                || !samples.isContinuous()) {
            return false;
        }
        if (!canPredictFeatureCount(samples.cols()))
            return false;
        if (wantProbabilities && (!isRTrees || !allClassLabelsInRange))
            return false;
        return true;
    }

    /**
     * Predict directly from a continuous {@code CV_32FC1} OpenCV {@link Mat}.
     * Matches {@code RTreesClassifier.predictWithLock} and {@code DTreesClassifier.predictWithLock} bit-for-bit.
     */
    public void predictMat(Mat samples, Mat results, Mat probabilities) {
        int nRows = samples.rows();
        int nCols = samples.cols();
        int nClasses = classLabels.length;
        boolean wantAllProbs = probabilities != null && isRTrees;

        results.create(nRows, 1, opencv_core.CV_32SC1);
        if (probabilities != null) {
            if (wantAllProbs) {
                probabilities.create(nRows, nClasses, opencv_core.CV_32FC1);
            } else {
                probabilities.create(0, 0, opencv_core.CV_32FC1);
            }
        }
        if (nRows == 0)
            return;

        // Zero-copy native Rust path directly over OpenCV Mat native buffers
        if (MH_CLASSIFY_DENSE != null && nRows >= RUST_DENSE_MIN_ROWS
                && results.isContinuous() && (!wantAllProbs || probabilities.isContinuous())) {
            try {
                long samplesBytes = (long) nRows * nCols * 4L;
                long labelsBytes = (long) nRows * 4L;
                long probsBytes = (long) nRows * nClasses * 4L;
                MemorySegment samplesSeg = samplesBytes > 0
                        ? MemorySegment.ofAddress(samples.data().address()).reinterpret(samplesBytes)
                        : MemorySegment.NULL;
                MemorySegment outLabelsSeg = MemorySegment.ofAddress(results.data().address()).reinterpret(labelsBytes);
                MemorySegment outAllProbsSeg = wantAllProbs
                        ? MemorySegment.ofAddress(probabilities.data().address()).reinterpret(probsBytes)
                        : MemorySegment.NULL;

                int rc = invokeNativeDense(nRows, nCols, samplesSeg, outLabelsSeg, MemorySegment.NULL, outAllProbsSeg);
                if (rc == 0)
                    return;
            } catch (Throwable t) {
                logger.debug("Native qupath_classify_rtrees_dense failed, falling back to Java: {}", t.toString());
            } finally {
                Reference.reachabilityFence(samples);
                Reference.reachabilityFence(results);
                Reference.reachabilityFence(probabilities);
            }
        }

        // Java fallback on Mat buffers
        float[] sampleArr = new float[nRows * nCols];
        if (sampleArr.length > 0) {
            FloatBuffer sBuf = samples.createBuffer();
            sBuf.get(sampleArr);
        }
        int[] outLabels = new int[nRows];
        float[] outAllProbs = wantAllProbs ? new float[nRows * nClasses] : null;
        predictDenseJava(sampleArr, nRows, nCols, outLabels, null, outAllProbs);

        IntBuffer rBuf = results.createBuffer();
        rBuf.put(outLabels);
        if (wantAllProbs) {
            FloatBuffer pBuf = probabilities.createBuffer();
            pBuf.put(outAllProbs);
        }
    }

    /**
     * Evaluate a contiguous row-major {@code nRows × nCols} float array (uses Rust native path if available, else Java).
     */
    public void predictDense(
            float[] samples, int nRows, int nCols,
            int[] outLabels, float[] outWinProbs, float[] outAllProbs) {
        if (nRows == 0)
            return;
        if (MH_CLASSIFY_DENSE != null) {
            if (tryPredictDenseRust(samples, nRows, nCols, outLabels, outWinProbs, outAllProbs))
                return;
        }
        predictDenseJava(samples, nRows, nCols, outLabels, outWinProbs, outAllProbs);
    }

    /**
     * Explicit Rust native dense evaluator (returns {@code true} on success, {@code false} if unavailable or failed).
     */
    public boolean tryPredictDenseRust(
            float[] samples, int nRows, int nCols,
            int[] outLabels, float[] outWinProbs, float[] outAllProbs) {
        if (MH_CLASSIFY_DENSE == null)
            return false;
        if (nRows == 0)
            return true;
        int nClasses = classLabels.length;
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment samplesSeg = (nCols > 0)
                    ? arena.allocateFrom(ValueLayout.JAVA_FLOAT, samples)
                    : MemorySegment.NULL;
            MemorySegment outLabelsSeg = arena.allocate(ValueLayout.JAVA_INT, nRows);
            MemorySegment outWinSeg = outWinProbs != null
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, nRows)
                    : MemorySegment.NULL;
            MemorySegment outAllSeg = outAllProbs != null
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, (long) nRows * nClasses)
                    : MemorySegment.NULL;

            int rc = invokeNativeDense(nRows, nCols, samplesSeg, outLabelsSeg, outWinSeg, outAllSeg);
            if (rc != 0)
                return false;

            MemorySegment.copy(outLabelsSeg, ValueLayout.JAVA_INT, 0, outLabels, 0, nRows);
            if (outWinProbs != null) {
                MemorySegment.copy(outWinSeg, ValueLayout.JAVA_FLOAT, 0, outWinProbs, 0, nRows);
            }
            if (outAllProbs != null) {
                MemorySegment.copy(outAllSeg, ValueLayout.JAVA_FLOAT, 0, outAllProbs, 0, nRows * nClasses);
            }
            return true;
        } catch (Throwable t) {
            logger.debug("Native qupath_classify_rtrees_dense failed: {}", t.toString());
            return false;
        }
    }

    private int invokeNativeDense(
            int nRows, int nCols,
            MemorySegment samplesSeg,
            MemorySegment outLabelsSeg,
            MemorySegment outWinProbsSeg,
            MemorySegment outAllProbsSeg) throws Throwable {
        try (Arena arena = Arena.ofConfined()) {
            MemorySegment rootsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, treeRoots);
            MemorySegment featSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeFeatIdx);
            MemorySegment threshSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, nodeThresh);
            MemorySegment leftSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeLeft);
            MemorySegment rightSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeRight);
            MemorySegment missSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeMissingChild);
            MemorySegment classIdxSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeClassIdx);
            MemorySegment substSeg = nodeMissingSubst != null
                    ? arena.allocateFrom(ValueLayout.JAVA_FLOAT, nodeMissingSubst)
                    : MemorySegment.NULL;
            MemorySegment labelsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, classLabels);

            return (int) MH_CLASSIFY_DENSE.invokeExact(
                    (long) nRows,
                    (long) nCols,
                    samplesSeg,
                    (long) treeRoots.length,
                    rootsSeg,
                    (long) nodeLeft.length,
                    featSeg,
                    threshSeg,
                    leftSeg,
                    rightSeg,
                    missSeg,
                    classIdxSeg,
                    substSeg,
                    (long) classLabels.length,
                    labelsSeg,
                    outLabelsSeg,
                    outWinProbsSeg,
                    outAllProbsSeg);
        }
    }

    /**
     * Pure-Java parallel dense evaluator (exact OpenCV 4.11.0 parity).
     */
    public void predictDenseJava(
            float[] samples, int nRows, int nCols,
            int[] outLabels, float[] outWinProbs, float[] outAllProbs) {
        if (nRows == 0)
            return;
        if (nRows >= JAVA_PARALLEL_THRESHOLD) {
            int nChunks = Math.min(Runtime.getRuntime().availableProcessors(), (nRows + JAVA_PARALLEL_THRESHOLD - 1) / JAVA_PARALLEL_THRESHOLD);
            int chunkSize = (nRows + nChunks - 1) / nChunks;
            IntStream.range(0, nChunks).parallel().forEach(chunk -> {
                int start = chunk * chunkSize;
                int end = Math.min(nRows, start + chunkSize);
                predictDenseRangeJava(samples, start, end, nCols, outLabels, outWinProbs, outAllProbs);
            });
        } else {
            predictDenseRangeJava(samples, 0, nRows, nCols, outLabels, outWinProbs, outAllProbs);
        }
    }

    private void predictDenseRangeJava(
            float[] samples, int start, int end, int nCols,
            int[] outLabels, float[] outWinProbs, float[] outAllProbs) {
        int[] roots = this.treeRoots;
        int nTrees = roots.length;
        int[] feat = this.nodeFeatIdx;
        float[] thresh = this.nodeThresh;
        int[] left = this.nodeLeft;
        int[] right = this.nodeRight;
        int[] miss = this.nodeMissingChild;
        int[] cidx = this.nodeClassIdx;
        float[] msubst = this.nodeMissingSubst;
        int[] labels = this.classLabels;
        int nClasses = labels.length;
        double nTreesD = nTrees;
        int[] votes = (nTrees > 1 || outAllProbs != null) ? new int[nClasses] : null;

        for (int row = start; row < end; row++) {
            int base = row * nCols;
            if (nTrees == 1) {
                int n = roots[0];
                int l;
                while ((l = left[n]) >= 0) {
                    float val = samples[base + feat[n]];
                    if (val == Float.MAX_VALUE) {
                        if (msubst != null) {
                            val = msubst[n];
                            n = (val <= thresh[n]) ? l : right[n];
                        } else {
                            n = miss[n];
                        }
                    } else {
                        n = (val <= thresh[n]) ? l : right[n];
                    }
                }
                int clsIdx = cidx[n];
                outLabels[row] = labels[clsIdx];
                if (outWinProbs != null)
                    outWinProbs[row] = 1.0f;
                if (outAllProbs != null) {
                    int pBase = row * nClasses;
                    for (int c = 0; c < nClasses; c++)
                        outAllProbs[pBase + c] = 0.0f;
                    outAllProbs[pBase + labels[clsIdx]] = 1.0f;
                }
            } else {
                Arrays.fill(votes, 0);
                for (int t = 0; t < nTrees; t++) {
                    int n = roots[t];
                    int l;
                    while ((l = left[n]) >= 0) {
                        float val = samples[base + feat[n]];
                        if (val == Float.MAX_VALUE) {
                            if (msubst != null) {
                                val = msubst[n];
                                n = (val <= thresh[n]) ? l : right[n];
                            } else {
                                n = miss[n];
                            }
                        } else {
                            n = (val <= thresh[n]) ? l : right[n];
                        }
                    }
                    votes[cidx[n]]++;
                }
                int bestIdx = 0;
                int bestVotes = votes[0];
                for (int c = 1; c < nClasses; c++) {
                    if (votes[c] > bestVotes) {
                        bestVotes = votes[c];
                        bestIdx = c;
                    }
                }
                outLabels[row] = labels[bestIdx];
                if (outWinProbs != null)
                    outWinProbs[row] = (float) (bestVotes / nTreesD);
                if (outAllProbs != null) {
                    int pBase = row * nClasses;
                    for (int c = 0; c < nClasses; c++) {
                        outAllProbs[pBase + labels[c]] = (float) (votes[c] / nTreesD);
                    }
                }
            }
        }
    }

    /**
     * Evaluate a batch of {@link PathObject}s reading ONLY the {@code activeFeatureNames} directly
     * via schema-cached column indices (zero OpenCV {@link Mat} allocation, zero per-cell string lookups).
     * Automatically dispatches zero-copy to Rust {@code qupath_classify_rtrees_flat} when backed by
     * a shared {@link RustMeasurementList} mmap segment, otherwise evaluates in parallel Java.
     */
    public void predictObjects(
            List<? extends PathObject> objects,
            String[] activeFeatureNames,
            String[] activeAltNames,
            int[] outLabels,
            float[] outProbs) {
        int n = objects.size();
        if (n == 0)
            return;

        if (MH_CLASSIFY_FLAT != null && n >= RUST_MMAP_MIN_ROWS) {
            if (tryPredictObjectsRustMmap(objects, activeFeatureNames, activeAltNames, outLabels, outProbs, RUST_MMAP_MIN_ROWS))
                return;
        }
        predictObjectsJava(objects, activeFeatureNames, activeAltNames, outLabels, outProbs);
    }

    /**
     * Attempt zero-copy native Rust mmap evaluation for {@link RustMeasurementList}-backed objects.
     * Any non-mmap or secondary-segment objects in a mixed batch are seamlessly finished in Java.
     * Returns {@code true} if the batch was evaluated, or {@code false} if fewer than {@code minMmapRows}
     * objects shared a native mmap segment (or native invocation failed).
     */
    public boolean tryPredictObjectsRustMmap(
            List<? extends PathObject> objects,
            String[] activeFeatureNames,
            String[] activeAltNames,
            int[] outLabels,
            float[] outProbs,
            int minMmapRows) {
        if (MH_CLASSIFY_FLAT == null)
            return false;
        int n = objects.size();
        if (n == 0)
            return true;

        // Detect primary native mmap segment from first unmodified RustMeasurementList
        MemorySegment primarySeg = null;
        Object primaryKeepAlive = null;
        for (int i = 0; i < n; i++) {
            MeasurementList ml = objects.get(i).getMeasurementList();
            if (ml instanceof RustMeasurementList rml) {
                MemorySegment seg = rml.getMmapSegmentIfUnmodified();
                if (seg != null && seg.isNative() && seg.byteSize() > 0) {
                    primarySeg = seg;
                    primaryKeepAlive = rml.getKeepAliveObject();
                    break;
                }
            }
        }
        if (primarySeg == null)
            return false;

        long primaryAddr = primarySeg.address();
        long primaryBytes = primarySeg.byteSize();
        long totalFloats = primaryBytes / 4L;
        int nActive = activeFeatureNames.length;

        int[] rowOffsets = new int[n];
        int[] rowCounts = new int[n];
        int[] rowSchemaIds = new int[n];

        IdentityHashMap<RustMeasurementList.Schema, Integer> schemaIdMap = new IdentityHashMap<>(8);
        List<int[]> resolvedColMaps = new ArrayList<>(4);
        RustMeasurementList.Schema lastSchema = null;
        int lastSchemaId = -1;
        int nMmap = 0;

        for (int i = 0; i < n; i++) {
            MeasurementList ml = objects.get(i).getMeasurementList();
            if (ml instanceof RustMeasurementList rml) {
                MemorySegment seg = rml.getMmapSegmentIfUnmodified();
                RustMeasurementList.Schema sc = rml.getSharedSchemaIfUnmodified();
                if (seg != null && sc != null
                        && seg.address() == primaryAddr && seg.byteSize() == primaryBytes) {
                    int sid;
                    if (sc == lastSchema) {
                        sid = lastSchemaId;
                    } else {
                        Integer boxed = schemaIdMap.get(sc);
                        if (boxed == null) {
                            sid = resolvedColMaps.size();
                            schemaIdMap.put(sc, sid);
                            resolvedColMaps.add(ObjectClassifiers.resolveFeatureIndices(sc, activeFeatureNames, activeAltNames));
                        } else {
                            sid = boxed;
                        }
                        lastSchema = sc;
                        lastSchemaId = sid;
                    }
                    rowOffsets[i] = rml.getMmapFloatOffset();
                    rowCounts[i] = rml.getMmapCount();
                    rowSchemaIds[i] = sid;
                    nMmap++;
                    continue;
                }
            }
            rowOffsets[i] = -1;
            rowCounts[i] = 0;
            rowSchemaIds[i] = 0;
        }

        if (nMmap < minMmapRows)
            return false;

        int nSchemas = resolvedColMaps.size();
        int[] flatColMaps = new int[nSchemas * nActive];
        for (int s = 0; s < nSchemas; s++) {
            System.arraycopy(resolvedColMaps.get(s), 0, flatColMaps, s * nActive, nActive);
        }

        try (Arena arena = Arena.ofConfined()) {
            MemorySegment offsetsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rowOffsets);
            MemorySegment countsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, rowCounts);
            MemorySegment sidsSeg = nSchemas > 1
                    ? arena.allocateFrom(ValueLayout.JAVA_INT, rowSchemaIds)
                    : MemorySegment.NULL;
            MemorySegment colMapsSeg = nActive > 0
                    ? arena.allocateFrom(ValueLayout.JAVA_INT, flatColMaps)
                    : MemorySegment.NULL;
            MemorySegment rootsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, treeRoots);
            MemorySegment featSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeCompactFeatIdx);
            MemorySegment threshSeg = arena.allocateFrom(ValueLayout.JAVA_FLOAT, nodeThresh);
            MemorySegment leftSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeLeft);
            MemorySegment rightSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeRight);
            MemorySegment missSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeMissingChild);
            MemorySegment classIdxSeg = arena.allocateFrom(ValueLayout.JAVA_INT, nodeClassIdx);
            MemorySegment substSeg = nodeMissingSubst != null
                    ? arena.allocateFrom(ValueLayout.JAVA_FLOAT, nodeMissingSubst)
                    : MemorySegment.NULL;
            MemorySegment labelsSeg = arena.allocateFrom(ValueLayout.JAVA_INT, classLabels);
            MemorySegment outLabelsSeg = arena.allocate(ValueLayout.JAVA_INT, n);
            MemorySegment outProbsSeg = outProbs != null
                    ? arena.allocate(ValueLayout.JAVA_FLOAT, n)
                    : MemorySegment.NULL;

            int rc = (int) MH_CLASSIFY_FLAT.invokeExact(
                    (long) n,
                    primarySeg,
                    totalFloats,
                    offsetsSeg,
                    countsSeg,
                    sidsSeg,
                    (long) nSchemas,
                    (long) nActive,
                    colMapsSeg,
                    (long) treeRoots.length,
                    rootsSeg,
                    (long) nodeLeft.length,
                    featSeg,
                    threshSeg,
                    leftSeg,
                    rightSeg,
                    missSeg,
                    classIdxSeg,
                    substSeg,
                    (long) classLabels.length,
                    labelsSeg,
                    outLabelsSeg,
                    outProbsSeg);
            if (rc != 0)
                return false;

            MemorySegment.copy(outLabelsSeg, ValueLayout.JAVA_INT, 0, outLabels, 0, n);
            if (outProbs != null) {
                MemorySegment.copy(outProbsSeg, ValueLayout.JAVA_FLOAT, 0, outProbs, 0, n);
            }
        } catch (Throwable t) {
            logger.debug("Native qupath_classify_rtrees_flat failed, falling back to Java: {}", t.toString());
            return false;
        } finally {
            Reference.reachabilityFence(primaryKeepAlive);
        }

        // Complete any remaining non-mmap rows in a mixed batch using Java
        if (nMmap < n) {
            int[] votes = treeRoots.length > 1 ? new int[classLabels.length] : null;
            float[] scratch = nActive > 0 ? new float[nActive] : null;
            Object lastJavaSchema = null;
            int[] lastJavaCols = null;
            IdentityHashMap<Object, int[]> javaSchemaCache = null;

            for (int i = 0; i < n; i++) {
                if (rowOffsets[i] >= 0)
                    continue;
                MeasurementList ml = objects.get(i).getMeasurementList();
                Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
                int[] cols = null;
                if (schema != null) {
                    if (schema == lastJavaSchema) {
                        cols = lastJavaCols;
                    } else {
                        if (javaSchemaCache == null)
                            javaSchemaCache = new IdentityHashMap<>(8);
                        cols = javaSchemaCache.get(schema);
                        if (cols == null) {
                            cols = ObjectClassifiers.resolveFeatureIndices(schema, activeFeatureNames, activeAltNames);
                            javaSchemaCache.put(schema, cols);
                        }
                        lastJavaSchema = schema;
                        lastJavaCols = cols;
                    }
                }
                evalSingleObjectJava(ml, schema, cols, activeFeatureNames, activeAltNames, scratch, votes, i, outLabels, outProbs);
            }
        }
        return true;
    }

    /**
     * Pure-Java parallel object evaluator reading only active features via schema-cached column indices.
     */
    public void predictObjectsJava(
            List<? extends PathObject> objects,
            String[] activeFeatureNames,
            String[] activeAltNames,
            int[] outLabels,
            float[] outProbs) {
        int n = objects.size();
        if (n == 0)
            return;
        if (n >= JAVA_PARALLEL_THRESHOLD) {
            int nChunks = Math.min(Runtime.getRuntime().availableProcessors(), (n + JAVA_PARALLEL_THRESHOLD - 1) / JAVA_PARALLEL_THRESHOLD);
            int chunkSize = (n + nChunks - 1) / nChunks;
            IntStream.range(0, nChunks).parallel().forEach(chunk -> {
                int start = chunk * chunkSize;
                int end = Math.min(n, start + chunkSize);
                predictObjectsRangeJava(objects, start, end, activeFeatureNames, activeAltNames, outLabels, outProbs);
            });
        } else {
            predictObjectsRangeJava(objects, 0, n, activeFeatureNames, activeAltNames, outLabels, outProbs);
        }
    }

    private void predictObjectsRangeJava(
            List<? extends PathObject> objects,
            int start, int end,
            String[] activeFeatureNames,
            String[] activeAltNames,
            int[] outLabels,
            float[] outProbs) {
        int nActive = activeFeatureNames.length;
        int[] votes = treeRoots.length > 1 ? new int[classLabels.length] : null;
        float[] scratch = nActive > 0 ? new float[nActive] : null;

        Object lastSchema = null;
        int[] lastCols = null;
        IdentityHashMap<Object, int[]> schemaCols = null;

        for (int i = start; i < end; i++) {
            MeasurementList ml = objects.get(i).getMeasurementList();
            Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
            int[] cols = null;
            if (schema != null) {
                if (schema == lastSchema) {
                    cols = lastCols;
                } else {
                    if (schemaCols == null)
                        schemaCols = new IdentityHashMap<>(8);
                    cols = schemaCols.get(schema);
                    if (cols == null) {
                        cols = ObjectClassifiers.resolveFeatureIndices(schema, activeFeatureNames, activeAltNames);
                        schemaCols.put(schema, cols);
                    }
                    lastSchema = schema;
                    lastCols = cols;
                }
            }
            evalSingleObjectJava(ml, schema, cols, activeFeatureNames, activeAltNames, scratch, votes, i, outLabels, outProbs);
        }
    }

    private void evalSingleObjectJava(
            MeasurementList ml,
            Object schema,
            int[] cols,
            String[] activeFeatureNames,
            String[] activeAltNames,
            float[] scratch,
            int[] votes,
            int outIndex,
            int[] outLabels,
            float[] outProbs) {
        if (cols != null) {
            if (ml instanceof RustMeasurementList rml) {
                MemorySegment seg = rml.getMmapSegmentIfUnmodified();
                if (seg != null && rml.getSharedSchemaIfUnmodified() == schema) {
                    int rowOff = rml.getMmapFloatOffset();
                    int rowCnt = rml.getMmapCount();
                    Object keepAlive = rml.getKeepAliveObject();
                    try {
                        evalOnMmapSegment(seg, rowOff, rowCnt, cols, votes, outIndex, outLabels, outProbs);
                    } finally {
                        Reference.reachabilityFence(keepAlive);
                    }
                    return;
                }
                ml = rml.getMutableDelegate();
            }
            if (ml instanceof NumericMeasurementList.FloatList fl) {
                float[] vals = fl.getClosedValuesIfSchemaMatches(schema);
                if (vals != null) {
                    evalOnFloatArray(vals, cols, votes, outIndex, outLabels, outProbs);
                    return;
                }
            } else if (ml instanceof NumericMeasurementList.DoubleList dl) {
                double[] vals = dl.getClosedValuesIfSchemaMatches(schema);
                if (vals != null) {
                    evalOnDoubleArray(vals, cols, votes, outIndex, outLabels, outProbs);
                    return;
                }
            }
        }

        // General / open MeasurementList fallback: read only the active features into scratch
        int nActive = activeFeatureNames.length;
        for (int k = 0; k < nActive; k++) {
            scratch[k] = (float) ObjectClassifiers.getMeasurementWithLegacyFallback(ml, activeFeatureNames[k], activeAltNames[k]);
        }
        evalOnCompactScratch(scratch, votes, outIndex, outLabels, outProbs);
    }

    private void evalOnMmapSegment(
            MemorySegment seg, int rowOff, int rowCnt, int[] cols,
            int[] votes, int outIndex, int[] outLabels, float[] outProbs) {
        int[] roots = this.treeRoots;
        int nTrees = roots.length;
        int[] cfeat = this.nodeCompactFeatIdx;
        float[] thresh = this.nodeThresh;
        int[] left = this.nodeLeft;
        int[] right = this.nodeRight;
        int[] miss = this.nodeMissingChild;
        int[] cidx = this.nodeClassIdx;
        float[] msubst = this.nodeMissingSubst;
        int[] labels = this.classLabels;

        if (nTrees == 1) {
            int n = roots[0];
            int l;
            while ((l = left[n]) >= 0) {
                int col = cols[cfeat[n]];
                float val = (col >= 0 && col < rowCnt)
                        ? seg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) rowOff + col)
                        : Float.NaN;
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            outLabels[outIndex] = labels[cidx[n]];
            if (outProbs != null)
                outProbs[outIndex] = 1.0f;
            return;
        }

        Arrays.fill(votes, 0);
        for (int t = 0; t < nTrees; t++) {
            int n = roots[t];
            int l;
            while ((l = left[n]) >= 0) {
                int col = cols[cfeat[n]];
                float val = (col >= 0 && col < rowCnt)
                        ? seg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) rowOff + col)
                        : Float.NaN;
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            votes[cidx[n]]++;
        }
        finishVotes(votes, labels, nTrees, outIndex, outLabels, outProbs);
    }

    private void evalOnFloatArray(
            float[] vals, int[] cols,
            int[] votes, int outIndex, int[] outLabels, float[] outProbs) {
        int[] roots = this.treeRoots;
        int nTrees = roots.length;
        int[] cfeat = this.nodeCompactFeatIdx;
        float[] thresh = this.nodeThresh;
        int[] left = this.nodeLeft;
        int[] right = this.nodeRight;
        int[] miss = this.nodeMissingChild;
        int[] cidx = this.nodeClassIdx;
        float[] msubst = this.nodeMissingSubst;
        int[] labels = this.classLabels;
        int len = vals.length;

        if (nTrees == 1) {
            int n = roots[0];
            int l;
            while ((l = left[n]) >= 0) {
                int col = cols[cfeat[n]];
                float val = (col >= 0 && col < len) ? vals[col] : Float.NaN;
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            outLabels[outIndex] = labels[cidx[n]];
            if (outProbs != null)
                outProbs[outIndex] = 1.0f;
            return;
        }

        Arrays.fill(votes, 0);
        for (int t = 0; t < nTrees; t++) {
            int n = roots[t];
            int l;
            while ((l = left[n]) >= 0) {
                int col = cols[cfeat[n]];
                float val = (col >= 0 && col < len) ? vals[col] : Float.NaN;
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            votes[cidx[n]]++;
        }
        finishVotes(votes, labels, nTrees, outIndex, outLabels, outProbs);
    }

    private void evalOnDoubleArray(
            double[] vals, int[] cols,
            int[] votes, int outIndex, int[] outLabels, float[] outProbs) {
        int[] roots = this.treeRoots;
        int nTrees = roots.length;
        int[] cfeat = this.nodeCompactFeatIdx;
        float[] thresh = this.nodeThresh;
        int[] left = this.nodeLeft;
        int[] right = this.nodeRight;
        int[] miss = this.nodeMissingChild;
        int[] cidx = this.nodeClassIdx;
        float[] msubst = this.nodeMissingSubst;
        int[] labels = this.classLabels;
        int len = vals.length;

        if (nTrees == 1) {
            int n = roots[0];
            int l;
            while ((l = left[n]) >= 0) {
                int col = cols[cfeat[n]];
                float val = (col >= 0 && col < len) ? (float) vals[col] : Float.NaN;
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            outLabels[outIndex] = labels[cidx[n]];
            if (outProbs != null)
                outProbs[outIndex] = 1.0f;
            return;
        }

        Arrays.fill(votes, 0);
        for (int t = 0; t < nTrees; t++) {
            int n = roots[t];
            int l;
            while ((l = left[n]) >= 0) {
                int col = cols[cfeat[n]];
                float val = (col >= 0 && col < len) ? (float) vals[col] : Float.NaN;
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            votes[cidx[n]]++;
        }
        finishVotes(votes, labels, nTrees, outIndex, outLabels, outProbs);
    }

    private void evalOnCompactScratch(
            float[] scratch,
            int[] votes, int outIndex, int[] outLabels, float[] outProbs) {
        int[] roots = this.treeRoots;
        int nTrees = roots.length;
        int[] cfeat = this.nodeCompactFeatIdx;
        float[] thresh = this.nodeThresh;
        int[] left = this.nodeLeft;
        int[] right = this.nodeRight;
        int[] miss = this.nodeMissingChild;
        int[] cidx = this.nodeClassIdx;
        float[] msubst = this.nodeMissingSubst;
        int[] labels = this.classLabels;

        if (nTrees == 1) {
            int n = roots[0];
            int l;
            while ((l = left[n]) >= 0) {
                float val = scratch[cfeat[n]];
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            outLabels[outIndex] = labels[cidx[n]];
            if (outProbs != null)
                outProbs[outIndex] = 1.0f;
            return;
        }

        Arrays.fill(votes, 0);
        for (int t = 0; t < nTrees; t++) {
            int n = roots[t];
            int l;
            while ((l = left[n]) >= 0) {
                float val = scratch[cfeat[n]];
                if (val == Float.MAX_VALUE) {
                    if (msubst != null) {
                        val = msubst[n];
                        n = (val <= thresh[n]) ? l : right[n];
                    } else {
                        n = miss[n];
                    }
                } else {
                    n = (val <= thresh[n]) ? l : right[n];
                }
            }
            votes[cidx[n]]++;
        }
        finishVotes(votes, labels, nTrees, outIndex, outLabels, outProbs);
    }

    private static void finishVotes(
            int[] votes, int[] labels, int nTrees,
            int outIndex, int[] outLabels, float[] outProbs) {
        int bestIdx = 0;
        int bestVotes = votes[0];
        for (int c = 1; c < labels.length; c++) {
            if (votes[c] > bestVotes) {
                bestVotes = votes[c];
                bestIdx = c;
            }
        }
        outLabels[outIndex] = labels[bestIdx];
        if (outProbs != null) {
            outProbs[outIndex] = (float) (bestVotes / (double) nTrees);
        }
    }
}
