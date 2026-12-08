/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2025 QuPath developers, The University of Edinburgh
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

package qupath.lib.gui.viewer;

import qupath.lib.roi.interfaces.ROI;

import java.awt.Rectangle;
import java.awt.Shape;
import java.awt.geom.Path2D;
import java.awt.geom.PathIterator;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.List;
import java.util.Map;
import java.util.WeakHashMap;

/**
 * Helper class for managing simplified versions of a shape for rendering shapes at lower resolutions,
 * plus fast per-ring bounding-box culling for complex multi-ring polygons when zoomed in.
 * @since v0.6.0
 */
public class DownsampledShapeCache {

    // No simplification for any shape with fewer points than this
    private static final int pointCountThreshold = 1000;

    // Minimum downsample at which RDP simplification begins (powers of 2: 2, 4, 8, 16, 32, ...)
    private static final double minDownsample = 2.0;

    // Ring spatial index threshold for fast clip culling without Area.intersect CSG
    private static final int RING_INDEX_MIN_RINGS = 4;
    private static final int RING_INDEX_MIN_POINTS = 2000;

    private static final Shape EMPTY_SHAPE = new Path2D.Float();

    // Downsamples calculated as powers of 2
    private final double downsampleStep;

    private final DownsampledShape shape;
    private final boolean canSimplify;
    private final List<DownsampledShape> downsampledShapes;

    // (Only if shape simplification is often used for detection objects)
    private static final Map<ROI, DownsampledShapeCache> shapeCache = Collections.synchronizedMap(new WeakHashMap<>());

    /**
     * Get the instance of the cache for a particular ROI.
     * Note that this method should generally only be called for ROI objects that are likely to be reused,
     * and which have sufficiently many points to benefit from simplification.
     * @param roi
     * @return
     */
    private static DownsampledShapeCache getInstance(ROI roi) {
        return shapeCache.computeIfAbsent(roi, DownsampledShapeCache::new);
    }

    /**
     * Get the shape for a particular downsample.
     * <b>Important!</b> Because the purpose of this class is efficiency, the returned shape must not be modified.
     * Also, it is permitted to return {@link ROI#getShape()} for simple shapes that can already be rendered
     * efficiently.
     * @param roi the roi for which to get the shape
     * @param downsample the downsample factor
     * @return the shape to render at the specified downsample
     */
    public static Shape getShapeForDownsample(ROI roi, double downsample) {
        return getShapeForDownsample(roi, downsample, null);
    }

    /**
     * Get the shape for a particular downsample, optionally culled to rings whose bounding boxes
     * intersect {@code clip} (expanded by {@code downsample * 4} for stroke width).
     * <b>Important!</b> The returned shape must not be modified.
     *
     * @param roi the roi for which to get the shape
     * @param downsample the downsample factor
     * @param clip optional viewport clip rectangle in full-resolution image coordinates
     * @return the shape to render at the specified downsample
     */
    public static Shape getShapeForDownsample(ROI roi, double downsample, Rectangle clip) {
        if (roi == null)
            return null;
        if (roi.isArea() && roi.getNumPoints() > pointCountThreshold) {
            return DownsampledShapeCache.getInstance(roi).getForDownsample(downsample, clip);
        } else {
            return roi.getShape();
        }
    }

    private DownsampledShapeCache(ROI roi) {
        int nPoints = roi.getNumPoints();
        this.shape = new DownsampledShape(roi.getShape(), 1.0, nPoints);
        this.canSimplify = nPoints > pointCountThreshold && roi.isArea();
        this.downsampleStep = 2.0;
        if (canSimplify) {
            downsampledShapes = new ArrayList<>(6);
        } else {
            downsampledShapes = Collections.emptyList();
        }
    }

    private Shape getForDownsample(double downsample, Rectangle clip) {
        DownsampledShape selected = selectDownsampledShape(downsample);
        if (clip != null) {
            return selected.getClippedShape(downsample, clip);
        }
        return selected.shape;
    }

    private synchronized DownsampledShape selectDownsampledShape(double downsample) {
        if (!canSimplify || downsample < minDownsample) {
            return shape;
        }
        DownsampledShape lastShape = shape;
        double nextDownsample = minDownsample;
        int ind = 0;
        while (true) {
            if (lastShape.nPoints < pointCountThreshold || nextDownsample > downsample) {
                return lastShape;
            }
            DownsampledShape currentShape;
            if (ind >= downsampledShapes.size()) {
                currentShape = downsampleShape(lastShape.shape, nextDownsample);
                downsampledShapes.add(currentShape);
            } else {
                currentShape = downsampledShapes.get(ind);
            }
            lastShape = currentShape;
            nextDownsample = currentShape.downsample * downsampleStep;
            ind++;
        }
    }

    private static final class DownsampledShape {
        final Shape shape;
        final double downsample;
        final int nPoints;
        private volatile IndexedRings indexedRings;
        private volatile boolean ringIndexChecked;

        DownsampledShape(Shape shape, double downsample, int nPoints) {
            this.shape = shape;
            this.downsample = downsample;
            this.nPoints = nPoints;
        }

        Shape getClippedShape(double requestedDownsample, Rectangle clip) {
            if (clip == null || nPoints <= RING_INDEX_MIN_POINTS) {
                return shape;
            }
            IndexedRings ir = this.indexedRings;
            if (!this.ringIndexChecked) {
                synchronized (this) {
                    if (!this.ringIndexChecked) {
                        ir = buildIndexedRings(shape);
                        this.indexedRings = ir;
                        this.ringIndexChecked = true;
                    } else {
                        ir = this.indexedRings;
                    }
                }
            }
            if (ir == null) {
                return shape;
            }
            return ir.filterByClip(shape, clip, requestedDownsample);
        }
    }

    private static final class IndexedRings {
        final int windingRule;
        final float[] minX;
        final float[] minY;
        final float[] maxX;
        final float[] maxY;
        final Path2D.Float[] rings;
        final float boundsMinX;
        final float boundsMinY;
        final float boundsMaxX;
        final float boundsMaxY;

        IndexedRings(int windingRule,
                     float[] minX, float[] minY, float[] maxX, float[] maxY,
                     Path2D.Float[] rings,
                     float boundsMinX, float boundsMinY, float boundsMaxX, float boundsMaxY) {
            this.windingRule = windingRule;
            this.minX = minX;
            this.minY = minY;
            this.maxX = maxX;
            this.maxY = maxY;
            this.rings = rings;
            this.boundsMinX = boundsMinX;
            this.boundsMinY = boundsMinY;
            this.boundsMaxX = boundsMaxX;
            this.boundsMaxY = boundsMaxY;
        }

        Shape filterByClip(Shape fullShape, Rectangle clip, double downsample) {
            double pad = Math.max(1.0, downsample * 4.0);
            float cx0 = (float) (clip.getMinX() - pad);
            float cy0 = (float) (clip.getMinY() - pad);
            float cx1 = (float) (clip.getMaxX() + pad);
            float cy1 = (float) (clip.getMaxY() + pad);

            if (cx0 <= boundsMinX && cy0 <= boundsMinY && cx1 >= boundsMaxX && cy1 >= boundsMaxY) {
                return fullShape;
            }
            if (cx1 < boundsMinX || cx0 > boundsMaxX || cy1 < boundsMinY || cy0 > boundsMaxY) {
                return EMPTY_SHAPE;
            }

            int n = rings.length;
            int hitCount = 0;
            for (int i = 0; i < n; i++) {
                if (maxX[i] >= cx0 && minX[i] <= cx1 && maxY[i] >= cy0 && minY[i] <= cy1) {
                    hitCount++;
                }
            }
            if (hitCount == 0) {
                return EMPTY_SHAPE;
            }
            if (hitCount == n) {
                return fullShape;
            }
            Path2D.Float out = new Path2D.Float(windingRule);
            for (int i = 0; i < n; i++) {
                if (maxX[i] >= cx0 && minX[i] <= cx1 && maxY[i] >= cy0 && minY[i] <= cy1) {
                    out.append(rings[i], false);
                }
            }
            return out;
        }
    }

    private static IndexedRings buildIndexedRings(Shape shape) {
        if (shape == null)
            return null;
        PathIterator iter = shape.getPathIterator(null);
        int windingRule = iter.getWindingRule();
        double[] seg = new double[6];

        List<Path2D.Float> ringList = new ArrayList<>();
        float[] minXs = new float[16];
        float[] minYs = new float[16];
        float[] maxXs = new float[16];
        float[] maxYs = new float[16];
        int ringCount = 0;
        int totalPoints = 0;

        Path2D.Float curRing = null;
        int curPoints = 0;
        float rMinX = Float.POSITIVE_INFINITY;
        float rMinY = Float.POSITIVE_INFINITY;
        float rMaxX = Float.NEGATIVE_INFINITY;
        float rMaxY = Float.NEGATIVE_INFINITY;

        float allMinX = Float.POSITIVE_INFINITY;
        float allMinY = Float.POSITIVE_INFINITY;
        float allMaxX = Float.NEGATIVE_INFINITY;
        float allMaxY = Float.NEGATIVE_INFINITY;

        while (!iter.isDone()) {
            int type = iter.currentSegment(seg);
            switch (type) {
                case PathIterator.SEG_MOVETO -> {
                    if (curRing != null && curPoints > 0) {
                        if (ringCount == minXs.length) {
                            int nextCap = ringCount * 2;
                            minXs = Arrays.copyOf(minXs, nextCap);
                            minYs = Arrays.copyOf(minYs, nextCap);
                            maxXs = Arrays.copyOf(maxXs, nextCap);
                            maxYs = Arrays.copyOf(maxYs, nextCap);
                        }
                        minXs[ringCount] = rMinX;
                        minYs[ringCount] = rMinY;
                        maxXs[ringCount] = rMaxX;
                        maxYs[ringCount] = rMaxY;
                        ringList.add(curRing);
                        ringCount++;
                        if (rMinX < allMinX) allMinX = rMinX;
                        if (rMinY < allMinY) allMinY = rMinY;
                        if (rMaxX > allMaxX) allMaxX = rMaxX;
                        if (rMaxY > allMaxY) allMaxY = rMaxY;
                    }
                    curRing = new Path2D.Float(windingRule);
                    float x = (float) seg[0];
                    float y = (float) seg[1];
                    curRing.moveTo(x, y);
                    curPoints = 1;
                    totalPoints++;
                    rMinX = rMaxX = x;
                    rMinY = rMaxY = y;
                }
                case PathIterator.SEG_LINETO -> {
                    if (curRing == null) {
                        curRing = new Path2D.Float(windingRule);
                        curRing.moveTo((float) seg[0], (float) seg[1]);
                        rMinX = rMaxX = (float) seg[0];
                        rMinY = rMaxY = (float) seg[1];
                    } else {
                        float x = (float) seg[0];
                        float y = (float) seg[1];
                        curRing.lineTo(x, y);
                        if (x < rMinX) rMinX = x;
                        if (x > rMaxX) rMaxX = x;
                        if (y < rMinY) rMinY = y;
                        if (y > rMaxY) rMaxY = y;
                    }
                    curPoints++;
                    totalPoints++;
                }
                case PathIterator.SEG_QUADTO -> {
                    if (curRing != null) {
                        float x1 = (float) seg[0], y1 = (float) seg[1];
                        float x2 = (float) seg[2], y2 = (float) seg[3];
                        curRing.quadTo(x1, y1, x2, y2);
                        rMinX = Math.min(rMinX, Math.min(x1, x2));
                        rMaxX = Math.max(rMaxX, Math.max(x1, x2));
                        rMinY = Math.min(rMinY, Math.min(y1, y2));
                        rMaxY = Math.max(rMaxY, Math.max(y1, y2));
                        curPoints += 2;
                        totalPoints += 2;
                    }
                }
                case PathIterator.SEG_CUBICTO -> {
                    if (curRing != null) {
                        float x1 = (float) seg[0], y1 = (float) seg[1];
                        float x2 = (float) seg[2], y2 = (float) seg[3];
                        float x3 = (float) seg[4], y3 = (float) seg[5];
                        curRing.curveTo(x1, y1, x2, y2, x3, y3);
                        rMinX = Math.min(rMinX, Math.min(x1, Math.min(x2, x3)));
                        rMaxX = Math.max(rMaxX, Math.max(x1, Math.max(x2, x3)));
                        rMinY = Math.min(rMinY, Math.min(y1, Math.min(y2, y3)));
                        rMaxY = Math.max(rMaxY, Math.max(y1, Math.max(y2, y3)));
                        curPoints += 3;
                        totalPoints += 3;
                    }
                }
                case PathIterator.SEG_CLOSE -> {
                    if (curRing != null && curPoints > 0) {
                        curRing.closePath();
                        if (ringCount == minXs.length) {
                            int nextCap = ringCount * 2;
                            minXs = Arrays.copyOf(minXs, nextCap);
                            minYs = Arrays.copyOf(minYs, nextCap);
                            maxXs = Arrays.copyOf(maxXs, nextCap);
                            maxYs = Arrays.copyOf(maxYs, nextCap);
                        }
                        minXs[ringCount] = rMinX;
                        minYs[ringCount] = rMinY;
                        maxXs[ringCount] = rMaxX;
                        maxYs[ringCount] = rMaxY;
                        ringList.add(curRing);
                        ringCount++;
                        if (rMinX < allMinX) allMinX = rMinX;
                        if (rMinY < allMinY) allMinY = rMinY;
                        if (rMaxX > allMaxX) allMaxX = rMaxX;
                        if (rMaxY > allMaxY) allMaxY = rMaxY;
                    }
                    curRing = null;
                    curPoints = 0;
                }
                default -> {}
            }
            iter.next();
        }
        if (curRing != null && curPoints > 0) {
            if (ringCount == minXs.length) {
                int nextCap = ringCount * 2;
                minXs = Arrays.copyOf(minXs, nextCap);
                minYs = Arrays.copyOf(minYs, nextCap);
                maxXs = Arrays.copyOf(maxXs, nextCap);
                maxYs = Arrays.copyOf(maxYs, nextCap);
            }
            minXs[ringCount] = rMinX;
            minYs[ringCount] = rMinY;
            maxXs[ringCount] = rMaxX;
            maxYs[ringCount] = rMaxY;
            ringList.add(curRing);
            ringCount++;
            if (rMinX < allMinX) allMinX = rMinX;
            if (rMinY < allMinY) allMinY = rMinY;
            if (rMaxX > allMaxX) allMaxX = rMaxX;
            if (rMaxY > allMaxY) allMaxY = rMaxY;
        }

        if (ringCount < RING_INDEX_MIN_RINGS || totalPoints <= RING_INDEX_MIN_POINTS) {
            return null;
        }
        return new IndexedRings(
                windingRule,
                Arrays.copyOf(minXs, ringCount),
                Arrays.copyOf(minYs, ringCount),
                Arrays.copyOf(maxXs, ringCount),
                Arrays.copyOf(maxYs, ringCount),
                ringList.toArray(Path2D.Float[]::new),
                allMinX, allMinY, allMaxX, allMaxY);
    }

    private static DownsampledShape downsampleShape(Shape shape, double downsample) {
        double flatness = Math.max(0.25, downsample * 0.25);
        PathIterator iter = shape.getPathIterator(null, flatness);
        int windingRule = iter.getWindingRule();
        Path2D.Float pathNew = new Path2D.Float(windingRule);

        double tol = Math.max(0.5, downsample * 0.65);
        double tolSq = tol * tol;
        double minRingSize = downsample * 0.75;

        double[] xs = new double[1024];
        double[] ys = new double[1024];
        boolean[] keep = new boolean[1024];
        int[] stack = new int[256];
        double[] seg = new double[6];

        int count = 0;
        double rMinX = Double.POSITIVE_INFINITY;
        double rMinY = Double.POSITIVE_INFINITY;
        double rMaxX = Double.NEGATIVE_INFINITY;
        double rMaxY = Double.NEGATIVE_INFINITY;

        int totalKept = 0;

        while (!iter.isDone()) {
            int type = iter.currentSegment(seg);
            switch (type) {
                case PathIterator.SEG_MOVETO -> {
                    if (count >= 3) {
                        if (keep.length < count + 1) {
                            keep = new boolean[Math.max(keep.length * 2, count + 1)];
                        }
                        if (xs.length < count + 1) {
                            int nextCap = Math.max(xs.length * 2, count + 1);
                            xs = Arrays.copyOf(xs, nextCap);
                            ys = Arrays.copyOf(ys, nextCap);
                        }
                        totalKept += simplifyAndEmitRing(xs, ys, count, rMinX, rMinY, rMaxX, rMaxY,
                                minRingSize, tolSq, keep, stack, pathNew);
                    }
                    count = 0;
                    double x = seg[0];
                    double y = seg[1];
                    xs[0] = x;
                    ys[0] = y;
                    count = 1;
                    rMinX = rMaxX = x;
                    rMinY = rMaxY = y;
                }
                case PathIterator.SEG_LINETO -> {
                    double x = seg[0];
                    double y = seg[1];
                    if (count == 0 || xs[count - 1] != x || ys[count - 1] != y) {
                        if (count + 1 >= xs.length) {
                            int nextCap = xs.length * 2;
                            xs = Arrays.copyOf(xs, nextCap);
                            ys = Arrays.copyOf(ys, nextCap);
                        }
                        xs[count] = x;
                        ys[count] = y;
                        count++;
                        if (x < rMinX) rMinX = x;
                        if (x > rMaxX) rMaxX = x;
                        if (y < rMinY) rMinY = y;
                        if (y > rMaxY) rMaxY = y;
                    }
                }
                case PathIterator.SEG_CLOSE -> {
                    if (count >= 3) {
                        if (keep.length < count + 1) {
                            keep = new boolean[Math.max(keep.length * 2, count + 1)];
                        }
                        if (xs.length < count + 1) {
                            int nextCap = Math.max(xs.length * 2, count + 1);
                            xs = Arrays.copyOf(xs, nextCap);
                            ys = Arrays.copyOf(ys, nextCap);
                        }
                        totalKept += simplifyAndEmitRing(xs, ys, count, rMinX, rMinY, rMaxX, rMaxY,
                                minRingSize, tolSq, keep, stack, pathNew);
                    }
                    count = 0;
                    rMinX = Double.POSITIVE_INFINITY;
                    rMinY = Double.POSITIVE_INFINITY;
                    rMaxX = Double.NEGATIVE_INFINITY;
                    rMaxY = Double.NEGATIVE_INFINITY;
                }
                default -> throw new RuntimeException("Invalid path iterator " + iter + " - only line connections are allowed");
            }
            iter.next();
        }

        if (count >= 3) {
            if (keep.length < count + 1) {
                keep = new boolean[Math.max(keep.length * 2, count + 1)];
            }
            if (xs.length < count + 1) {
                int nextCap = Math.max(xs.length * 2, count + 1);
                xs = Arrays.copyOf(xs, nextCap);
                ys = Arrays.copyOf(ys, nextCap);
            }
            totalKept += simplifyAndEmitRing(xs, ys, count, rMinX, rMinY, rMaxX, rMaxY,
                    minRingSize, tolSq, keep, stack, pathNew);
        }

        if (totalKept == 0) {
            return new DownsampledShape(shape.getBounds2D(), downsample, 4);
        }
        return new DownsampledShape(pathNew, downsample, totalKept);
    }

    private static int simplifyAndEmitRing(
            double[] xs, double[] ys, int count,
            double minX, double minY, double maxX, double maxY,
            double minRingSize, double tolSq,
            boolean[] keep, int[] stack,
            Path2D.Float pathNew) {
        // Strip trailing vertices identical to start vertex
        while (count > 1 && xs[count - 1] == xs[0] && ys[count - 1] == ys[0]) {
            count--;
        }
        if (count < 3) {
            return 0;
        }
        // Cull tiny sub-pixel rings
        if (Math.max(maxX - minX, maxY - minY) < minRingSize) {
            return 0;
        }
        if (count == 3) {
            pathNew.moveTo((float) xs[0], (float) ys[0]);
            pathNew.lineTo((float) xs[1], (float) ys[1]);
            pathNew.lineTo((float) xs[2], (float) ys[2]);
            pathNew.closePath();
            return 3;
        }

        // Append closing vertex at index count so closed ring splits cleanly into [0..furthest] and [furthest..count]
        xs[count] = xs[0];
        ys[count] = ys[0];

        double x0 = xs[0];
        double y0 = ys[0];
        int furthest = 1;
        double maxDistSq = -1.0;
        for (int i = 1; i < count; i++) {
            double dx = xs[i] - x0;
            double dy = ys[i] - y0;
            double dSq = dx * dx + dy * dy;
            if (dSq > maxDistSq) {
                maxDistSq = dSq;
                furthest = i;
            }
        }
        if (maxDistSq <= tolSq) {
            return 0;
        }

        Arrays.fill(keep, 0, count + 1, false);
        keep[0] = true;
        keep[furthest] = true;
        keep[count] = true;

        int sp = 0;
        if (furthest > 1) {
            stack[sp++] = 0;
            stack[sp++] = furthest;
        }
        if (count - furthest > 1) {
            stack[sp++] = furthest;
            stack[sp++] = count;
        }

        while (sp > 0) {
            int end = stack[--sp];
            int start = stack[--sp];
            double x1 = xs[start];
            double y1 = ys[start];
            double x2 = xs[end];
            double y2 = ys[end];
            double dx = x2 - x1;
            double dy = y2 - y1;
            double lenSq = dx * dx + dy * dy;

            double bestDistSq = -1.0;
            int bestIdx = -1;
            if (lenSq == 0.0) {
                for (int i = start + 1; i < end; i++) {
                    double px = xs[i] - x1;
                    double py = ys[i] - y1;
                    double dSq = px * px + py * py;
                    if (dSq > bestDistSq) {
                        bestDistSq = dSq;
                        bestIdx = i;
                    }
                }
            } else {
                double invLenSq = 1.0 / lenSq;
                for (int i = start + 1; i < end; i++) {
                    double t = ((xs[i] - x1) * dx + (ys[i] - y1) * dy) * invLenSq;
                    if (t < 0.0) t = 0.0;
                    else if (t > 1.0) t = 1.0;
                    double px = xs[i] - (x1 + t * dx);
                    double py = ys[i] - (y1 + t * dy);
                    double dSq = px * px + py * py;
                    if (dSq > bestDistSq) {
                        bestDistSq = dSq;
                        bestIdx = i;
                    }
                }
            }

            if (bestIdx > 0 && bestDistSq > tolSq) {
                keep[bestIdx] = true;
                if (sp + 4 > stack.length) {
                    stack = Arrays.copyOf(stack, stack.length * 2);
                }
                int leftLen = bestIdx - start;
                int rightLen = end - bestIdx;
                // Push larger sub-interval first so stack depth stays O(log n)
                if (leftLen >= rightLen) {
                    if (leftLen > 1) {
                        stack[sp++] = start;
                        stack[sp++] = bestIdx;
                    }
                    if (rightLen > 1) {
                        stack[sp++] = bestIdx;
                        stack[sp++] = end;
                    }
                } else {
                    if (rightLen > 1) {
                        stack[sp++] = bestIdx;
                        stack[sp++] = end;
                    }
                    if (leftLen > 1) {
                        stack[sp++] = start;
                        stack[sp++] = bestIdx;
                    }
                }
            }
        }

        int kept = 0;
        for (int i = 0; i < count; i++) {
            if (keep[i]) kept++;
        }
        if (kept < 3) {
            return 0;
        }

        boolean first = true;
        for (int i = 0; i < count; i++) {
            if (keep[i]) {
                if (first) {
                    pathNew.moveTo((float) xs[i], (float) ys[i]);
                    first = false;
                } else {
                    pathNew.lineTo((float) xs[i], (float) ys[i]);
                }
            }
        }
        pathNew.closePath();
        return kept;
    }

}
