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

import qupath.lib.measurements.Measurement;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.measurements.MeasurementListFactory;

import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.util.AbstractMap;
import java.util.AbstractSet;
import java.util.ArrayList;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.List;
import java.util.Map;
import java.util.Set;

/**
 * Zero-copy {@link MeasurementList} backed directly by a memory-mapped {@code .qprust} native float array.
 * <p>
 * Uses copy-on-write on mutation ({@link #put}, {@link #remove}, {@link #clear}) and implements
 * {@link #writeReplace()} so standard Java serialization writes a normal QuPath {@code FloatList}.
 */
public final class RustMeasurementList implements MeasurementList {

    private static final long serialVersionUID = 1L;

    public static final class Schema {
        private final List<String> names;
        private final Map<String, Integer> indexMap;

        public Schema(List<String> names) {
            this.names = List.copyOf(names);
            Map<String, Integer> map = new HashMap<>(this.names.size() * 2);
            for (int i = 0; i < this.names.size(); i++) {
                map.put(this.names.get(i), i);
            }
            this.indexMap = Collections.unmodifiableMap(map);
        }

        public List<String> getNames() {
            return names;
        }

        public int indexOf(String name) {
            Integer idx = indexMap.get(name);
            return idx == null ? -1 : idx;
        }

        public int size() {
            return names.size();
        }
    }

    private transient final Object keepAlive;
    private transient final MemorySegment measSeg;
    private transient final int floatOffset;
    private transient final int count;
    private transient final Schema schema;

    // Copy-on-write fallback if any script/tool mutates measurements on this cell
    private volatile MeasurementList mutableDelegate;
    private transient volatile Map<String, Number> mapView;

    public RustMeasurementList(Object keepAlive, MemorySegment measSeg, int floatOffset, int count, Schema schema) {
        this.keepAlive = keepAlive;
        this.measSeg = measSeg;
        this.floatOffset = floatOffset;
        this.count = count;
        this.schema = schema;
    }

    private float[] copyMmapFloats(int n) {
        float[] vals = new float[n];
        if (n > 0) {
            try {
                MemorySegment.copy(measSeg, ValueLayout.JAVA_FLOAT, (long) floatOffset * 4L, vals, 0, n);
            } finally {
                Reference.reachabilityFence(keepAlive);
            }
        }
        return vals;
    }

    private synchronized MeasurementList materializeMutable() {
        if (mutableDelegate != null)
            return mutableDelegate;
        List<String> names = schema.getNames();
        int n = Math.min(count, names.size());
        List<String> subNames = (n == names.size()) ? names : names.subList(0, n);
        MeasurementList list = MeasurementListFactory.createClosedFloatList(subNames, copyMmapFloats(n));
        mutableDelegate = list;
        return list;
    }

    private Object writeReplace() {
        var del = mutableDelegate;
        if (del != null)
            return del;
        // Return a transient closed FloatList without retaining it in mutableDelegate (zero O(N^2) put & zero heap bloat!)
        List<String> names = schema.getNames();
        int n = Math.min(count, names.size());
        List<String> subNames = (n == names.size()) ? names : names.subList(0, n);
        return MeasurementListFactory.createClosedFloatList(subNames, copyMmapFloats(n));
    }

    /**
     * Returns the shared immutable schema if still mmap-backed (not detached to mutable delegate), else {@code null}.
     */
    public Schema getSharedSchemaIfUnmodified() {
        return mutableDelegate == null ? schema : null;
    }

    /**
     * Alias for {@link #getSharedSchemaIfUnmodified()}.
     */
    public Schema getSchema() {
        return mutableDelegate == null ? schema : null;
    }

    /**
     * Returns the copy-on-write mutable delegate if this list was mutated, else {@code null}.
     */
    public MeasurementList getMutableDelegate() {
        return mutableDelegate;
    }

    /**
     * Fast direct index lookup when the caller has already resolved the index against {@link #getSharedSchemaIfUnmodified()}.
     */
    public double getDirectByIndex(int idx) {
        if (idx < 0 || idx >= count)
            return Double.NaN;
        try {
            return measSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + idx);
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    /**
     * Fast direct primitive float lookup by column index when unmodified.
     */
    public float getDirectFloatByIndex(int idx) {
        if (idx < 0 || idx >= count)
            return Float.NaN;
        try {
            return measSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + idx);
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    /**
     * Returns the underlying native mmap {@link MemorySegment} if still unmodified, or {@code null} if mutated.
     * Callers accessing native memory directly must retain {@link #getKeepAliveObject()} via
     * {@link Reference#reachabilityFence(Object)} across the native call.
     */
    public MemorySegment getMmapSegmentIfUnmodified() {
        return mutableDelegate == null ? measSeg : null;
    }

    /**
     * Returns the starting float element offset of this row within {@link #getMmapSegmentIfUnmodified()}.
     */
    public int getMmapFloatOffset() {
        return floatOffset;
    }

    /**
     * Returns the number of float elements in this row within {@link #getMmapSegmentIfUnmodified()}.
     */
    public int getMmapCount() {
        return count;
    }

    /**
     * Returns the keep-alive owner object guarding the underlying mmap segment.
     */
    public Object getKeepAliveObject() {
        return keepAlive;
    }

    @Override
    public int size() {
        var del = mutableDelegate;
        return del != null ? del.size() : count;
    }

    @Override
    public boolean isEmpty() {
        return size() == 0;
    }

    @Override
    public List<String> getNames() {
        var del = mutableDelegate;
        return del != null ? del.getNames() : schema.getNames();
    }

    @Override
    public boolean containsKey(String name) {
        var del = mutableDelegate;
        return del != null ? del.containsKey(name) : schema.indexOf(name) >= 0;
    }

    @Override
    public double get(String name) {
        var del = mutableDelegate;
        if (del != null) return del.get(name);
        int idx = schema.indexOf(name);
        if (idx < 0 || idx >= count)
            return Double.NaN;
        try {
            return measSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + idx);
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    @Override
    public double[] values() {
        var del = mutableDelegate;
        if (del != null) return del.values();
        double[] out = new double[count];
        try {
            for (int i = 0; i < count; i++) {
                out[i] = measSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + i);
            }
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
        return out;
    }

    private record SimpleMeasurement(String getName, double getValue) implements Measurement {}

    @Override
    public Measurement getByIndex(int ind) {
        var del = mutableDelegate;
        if (del != null) return del.getByIndex(ind);
        try {
            return new SimpleMeasurement(
                    schema.getNames().get(ind),
                    measSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + ind));
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
    }

    @Override
    public List<Measurement> getMeasurements() {
        var del = mutableDelegate;
        if (del != null) return del.getMeasurements();
        List<String> names = schema.getNames();
        int n = Math.min(count, names.size());
        List<Measurement> out = new ArrayList<>(n);
        try {
            for (int i = 0; i < n; i++) {
                out.add(new SimpleMeasurement(
                        names.get(i),
                        measSeg.getAtIndex(ValueLayout.JAVA_FLOAT, (long) floatOffset + i)));
            }
        } finally {
            Reference.reachabilityFence(keepAlive);
        }
        return Collections.unmodifiableList(out);
    }

    @Override
    public void put(String name, double value) {
        materializeMutable().put(name, value);
    }

    @Override
    public double remove(String name) {
        return materializeMutable().remove(name);
    }

    @Override
    public void removeAll(String... measurementNames) {
        materializeMutable().removeAll(measurementNames);
    }

    @Override
    public void clear() {
        materializeMutable().clear();
    }

    @Override
    public void close() {
        var del = mutableDelegate;
        if (del != null) del.close();
    }

    @Override
    public Map<String, Number> asMap() {
        var mv = mapView;
        if (mv == null) {
            synchronized (this) {
                mv = mapView;
                if (mv == null) {
                    mv = Collections.synchronizedMap(new AbstractMap<>() {
                        @Override
                        public Number get(Object key) {
                            if (!(key instanceof String s)) return null;
                            if (!containsKey(s)) return null;
                            return RustMeasurementList.this.get(s);
                        }

                        @Override
                        public boolean containsKey(Object key) {
                            return key instanceof String s && RustMeasurementList.this.containsKey(s);
                        }

                        @Override
                        public Number put(String key, Number value) {
                            Number old = get(key);
                            if (value == null) {
                                remove(key);
                            } else {
                                RustMeasurementList.this.put(key, value.doubleValue());
                            }
                            return old;
                        }

                        @Override
                        public Number remove(Object key) {
                            if (!(key instanceof String s) || !containsKey(s)) return null;
                            return RustMeasurementList.this.remove(s);
                        }

                        @Override
                        public int size() {
                            return RustMeasurementList.this.size();
                        }

                        @Override
                        public Set<Entry<String, Number>> entrySet() {
                            return new AbstractSet<>() {
                                @Override
                                public Iterator<Entry<String, Number>> iterator() {
                                    List<String> names = RustMeasurementList.this.getNames();
                                    return new Iterator<>() {
                                        int i = 0;
                                        @Override public boolean hasNext() { return i < names.size(); }
                                        @Override public Entry<String, Number> next() {
                                            String k = names.get(i++);
                                            return new SimpleEntry<>(k, RustMeasurementList.this.get(k));
                                        }
                                    };
                                }
                                @Override public int size() { return RustMeasurementList.this.size(); }
                            };
                        }
                    });
                    mapView = mv;
                }
            }
        }
        return mv;
    }

    Object getKeepAlive() {
        return keepAlive;
    }
}
