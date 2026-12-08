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

import java.lang.foreign.FunctionDescriptor;
import java.lang.foreign.ValueLayout;
import java.lang.invoke.MethodHandle;

/**
 * Optional FFM bridge for fast early-exit spatial/store existence queries
 * ({@code qupath_spatial_has_any} and {@code qupath_store_has_any}).
 */
public final class RustSpatialBridge {

    private static final FunctionDescriptor HAS_ANY_DESC = FunctionDescriptor.of(
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_LONG,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_FLOAT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT,
            ValueLayout.JAVA_INT);

    private static final MethodHandle MH_SPATIAL_HAS_ANY =
            RustCore.bindOptionalSymbol("qupath_spatial_has_any", HAS_ANY_DESC);

    private static final MethodHandle MH_STORE_HAS_ANY =
            RustCore.bindOptionalSymbol("qupath_store_has_any", HAS_ANY_DESC);

    private RustSpatialBridge() {}

    /**
     * Early-exit R*-tree existence check on a standalone spatial index handle.
     *
     * @return {@code 1} if at least one matching object intersects the box,
     *         {@code 0} if none match, or {@code -1} if unavailable or handle missing.
     */
    public static int spatialHasAny(
            long handle, float minX, float minY, float maxX, float maxY,
            int z, int t, int typeMask) {
        if (handle == 0L || MH_SPATIAL_HAS_ANY == null)
            return -1;
        try {
            return (int) MH_SPATIAL_HAS_ANY.invokeExact(
                    handle, minX, minY, maxX, maxY, z, t, typeMask);
        } catch (Throwable ignored) {
            return -1;
        }
    }

    /**
     * Early-exit R*-tree existence check on a {@code .qprust} store handle.
     *
     * @return {@code 1} if at least one matching object intersects the box,
     *         {@code 0} if none match, or {@code -1} if unavailable or handle missing.
     */
    public static int storeHasAny(
            long handle, float minX, float minY, float maxX, float maxY,
            int z, int t, int typeMask) {
        if (handle == 0L || MH_STORE_HAS_ANY == null)
            return -1;
        try {
            return (int) MH_STORE_HAS_ANY.invokeExact(
                    handle, minX, minY, maxX, maxY, z, t, typeMask);
        } catch (Throwable ignored) {
            return -1;
        }
    }
}
