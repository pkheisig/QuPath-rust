/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2018 - 2020 QuPath developers, The University of Edinburgh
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

package qupath.opencv.ml.objects.features;

import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.images.ImageData;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.measurements.NumericMeasurementList;
import qupath.lib.objects.PathObject;
import qupath.lib.rust.RustMeasurementList;

import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;

/**
 * {@link FeatureExtractor} that takes features from the existing {@link MeasurementList} of each object.
 * 
 * @author Pete Bankhead
 * @param <T> 
 *
 */
public class DefaultFeatureExtractor<T> implements FeatureExtractor<T> {
	
	private List<String> measurements = new ArrayList<>();
	private transient volatile String[] cachedMeasurementNames;
	private transient volatile String[] cachedAltMeasurements;
	
	DefaultFeatureExtractor(final Collection<String> measurements) {
		this.measurements.addAll(measurements);
	}

	/**
	 * Returns a cached array of the requested feature names (do not mutate).
	 */
	public String[] getFeatureNameArray() {
		String[] names = cachedMeasurementNames;
		int n = measurements.size();
		if (names == null || names.length != n) {
			names = measurements.toArray(String[]::new);
			cachedMeasurementNames = names;
		}
		return names;
	}

	/**
	 * Returns a cached array of precomputed v0.5/v0.6 swapped alternate feature names (do not mutate).
	 */
	public String[] getAltFeatureNameArray() {
		return getAltMeasurements();
	}

	private String[] getAltMeasurements() {
		String[] alts = cachedAltMeasurements;
		int n = measurements.size();
		if (alts == null || alts.length != n) {
			alts = new String[n];
			for (int i = 0; i < n; i++) {
				alts[i] = ObjectClassifiers.swapLegacyIntensityMeasurementName(measurements.get(i));
			}
			cachedAltMeasurements = alts;
		}
		return alts;
	}
	
	@Override
	public void extractFeatures(ImageData<T> imageData, Collection<? extends PathObject> pathObjects, FloatBuffer buffer) {
		int n = measurements.size();
		if (n == 0 || pathObjects.isEmpty())
			return;
		String[] names = getFeatureNameArray();
		String[] alts = getAltMeasurements();

		Object lastSchema = null;
		int[] lastCols = null;
		IdentityHashMap<Object, int[]> schemaCols = null;

		for (var pathObject : pathObjects) {
			MeasurementList ml = pathObject.getMeasurementList();
			Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
			if (schema != null) {
				int[] cols;
				if (schema == lastSchema) {
					cols = lastCols;
				} else {
					if (schemaCols == null)
						schemaCols = new IdentityHashMap<>(8);
					cols = schemaCols.get(schema);
					if (cols == null) {
						cols = ObjectClassifiers.resolveFeatureIndices(schema, names, alts);
						schemaCols.put(schema, cols);
					}
					lastSchema = schema;
					lastCols = cols;
				}
				extractRowByIndices(ml, schema, cols, n, buffer);
			} else {
				for (int i = 0; i < n; i++) {
					double value = ObjectClassifiers.getMeasurementWithLegacyFallback(ml, names[i], alts[i]);
					buffer.put((float) value);
				}
			}
		}
	}

	private static void extractRowByIndices(MeasurementList ml, Object schema, int[] cols, int n, FloatBuffer buffer) {
		if (ml instanceof RustMeasurementList rml) {
			if (rml.getSharedSchemaIfUnmodified() == schema) {
				for (int i = 0; i < n; i++) {
					int col = cols[i];
					buffer.put(col >= 0 ? rml.getDirectFloatByIndex(col) : Float.NaN);
				}
				return;
			}
			ml = rml.getMutableDelegate();
		}
		if (ml instanceof NumericMeasurementList.FloatList fl) {
			float[] vals = fl.getClosedValuesIfSchemaMatches(schema);
			if (vals != null) {
				int len = vals.length;
				for (int i = 0; i < n; i++) {
					int col = cols[i];
					buffer.put((col >= 0 && col < len) ? vals[col] : Float.NaN);
				}
				return;
			}
		} else if (ml instanceof NumericMeasurementList.DoubleList dl) {
			double[] vals = dl.getClosedValuesIfSchemaMatches(schema);
			if (vals != null) {
				int len = vals.length;
				for (int i = 0; i < n; i++) {
					int col = cols[i];
					buffer.put((col >= 0 && col < len) ? (float) vals[col] : Float.NaN);
				}
				return;
			}
		}
		for (int i = 0; i < n; i++) {
			int col = cols[i];
			buffer.put(col >= 0 ? ObjectClassifiers.getMeasurementFloatByResolvedIndex(ml, schema, col) : Float.NaN);
		}
	}
	
	@Override
	public List<String> getFeatureNames() {
		return Collections.unmodifiableList(measurements);
	}
	
	@Override
	public int nFeatures() {
		return measurements.size();
	}
	
	@Override
	public Collection<String> getMissingFeatures(ImageData<T> imageData, PathObject pathObject) {
		List<String> missing = null;
		var ml = pathObject.getMeasurementList();
		String[] names = getFeatureNameArray();
		String[] alts = getAltMeasurements();
		int n = names.length;
		Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
		if (schema != null) {
			for (int i = 0; i < n; i++) {
				if (ObjectClassifiers.resolveFeatureIndex(schema, names[i], alts[i]) < 0) {
					if (missing == null)
						missing = new ArrayList<>();
					missing.add(names[i]);
				}
			}
		} else {
			for (int i = 0; i < n; i++) {
				if (ObjectClassifiers.resolveMeasurementName(ml, names[i], alts[i]) == null) {
					if (missing == null)
						missing = new ArrayList<>();
					missing.add(names[i]);
				}
			}
		}
		return missing == null ? Collections.emptyList() : missing;
	}

	/**
	 * Batch schema-cached missing-feature tally across all objects.
	 * Evaluates missing features once per unique measurement schema instead of per object.
	 */
	public Map<String, Integer> getMissingFeatures(ImageData<T> imageData, Collection<? extends PathObject> pathObjects) {
		int n = measurements.size();
		if (n == 0 || pathObjects == null || pathObjects.isEmpty())
			return Collections.emptyMap();
		String[] names = getFeatureNameArray();
		String[] alts = getAltMeasurements();

		int[] missingCounts = new int[n];
		Object lastSchema = null;
		int[] lastSchemaCounter = null;
		IdentityHashMap<Object, int[]> schemaCounters = null;

		for (var pathObject : pathObjects) {
			MeasurementList ml = pathObject.getMeasurementList();
			Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
			if (schema != null) {
				if (schema == lastSchema) {
					lastSchemaCounter[0]++;
				} else {
					if (schemaCounters == null)
						schemaCounters = new IdentityHashMap<>(8);
					int[] counter = schemaCounters.get(schema);
					if (counter == null) {
						counter = new int[] { 1 };
						schemaCounters.put(schema, counter);
					} else {
						counter[0]++;
					}
					lastSchema = schema;
					lastSchemaCounter = counter;
				}
			} else {
				for (int i = 0; i < n; i++) {
					if (ObjectClassifiers.resolveMeasurementName(ml, names[i], alts[i]) == null) {
						missingCounts[i]++;
					}
				}
			}
		}

		if (schemaCounters != null) {
			for (var entry : schemaCounters.entrySet()) {
				Object schema = entry.getKey();
				int count = entry.getValue()[0];
				int[] cols = ObjectClassifiers.resolveFeatureIndices(schema, names, alts);
				for (int i = 0; i < n; i++) {
					if (cols[i] < 0) {
						missingCounts[i] += count;
					}
				}
			}
		}

		Map<String, Integer> result = null;
		for (int i = 0; i < n; i++) {
			if (missingCounts[i] > 0) {
				if (result == null)
					result = new LinkedHashMap<>();
				result.put(names[i], missingCounts[i]);
			}
		}
		return result == null ? Collections.emptyMap() : result;
	}
	
}