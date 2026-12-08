/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.roi;

import qupath.lib.geom.Point2;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.util.AbstractList;
import java.util.List;

/**
 * Zero-copy {@link Vertices} view directly into a memory-mapped {@code .qprust} native vertex buffer.
 * <p>
 * Stores interleaved {@code [x0, y0, x1, y1, ...]} floats starting at float index {@code floatOffset}.
 * Eliminates millions of per-cell {@code float[]} heap allocations during slide loading.
 */
final class RustVertices implements Vertices {

    private final Object keepAlive; // retains strong ref to RustStoreSession so mmap stays mapped
    private final MemorySegment vertsSeg;
    private final int floatOffset;
    private final int nVertices;

    RustVertices(Object keepAlive, MemorySegment vertsSeg, int floatOffset, int nVertices) {
        this.keepAlive = keepAlive;
        this.vertsSeg = vertsSeg;
        this.floatOffset = floatOffset;
        this.nVertices = nVertices;
    }

    @Override
    public boolean isEmpty() {
        return nVertices == 0;
    }

    @Override
    public int size() {
        return nVertices;
    }

    @Override
    public float getX(int idx) {
        try {
            return vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + (long) idx * 2L);
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    @Override
    public float getY(int idx) {
        try {
            return vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + (long) idx * 2L + 1L);
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    @Override
    public float[] getX(float[] xArray) {
        if (xArray == null || xArray.length < nVertices)
            xArray = new float[nVertices];
        try {
            for (int i = 0; i < nVertices; i++) {
                xArray[i] = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + (long) i * 2L);
            }
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
        return xArray;
    }

    @Override
    public float[] getY(float[] yArray) {
        if (yArray == null || yArray.length < nVertices)
            yArray = new float[nVertices];
        try {
            for (int i = 0; i < nVertices; i++) {
                yArray[i] = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + (long) i * 2L + 1L);
            }
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
        return yArray;
    }

    @Override
    public Point2 get(int idx) {
        try {
            long base = (long) floatOffset + (long) idx * 2L;
            return new Point2(
                    vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, base),
                    vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, base + 1L));
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    @Override
    public List<Point2> getPoints() {
        return new AbstractList<>() {
            @Override
            public Point2 get(int index) {
                return RustVertices.this.get(index);
            }

            @Override
            public int size() {
                return nVertices;
            }
        };
    }

    @Override
    public Vertices duplicate() {
        return VerticesFactory.createVertices(getX(null), getY(null), false);
    }

    @Override
    public void compact() {
        // Already zero-copy off-heap
    }

    Object getKeepAlive() {
        return keepAlive;
    }
}
