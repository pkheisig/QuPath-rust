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

package qupath.lib.classifiers.object;

import qupath.lib.classifiers.object.ObjectClassifiers.ClassifyByMeasurementFunction;
import qupath.lib.classifiers.object.ObjectClassifiers.PathClassMergeCache;
import qupath.lib.images.ImageData;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.classes.PathClassTools;

import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.IdentityHashMap;
import java.util.List;
import java.util.Map;
import java.util.function.Function;
import java.util.stream.IntStream;

class SimpleClassifier<T> extends AbstractObjectClassifier<T> {
	
	private static final int PARALLEL_THRESHOLD = 4096;

	private Function<PathObject, PathClass> function;
	private Collection<PathClass> pathClasses;
	
	SimpleClassifier(PathObjectFilter filter, Function<PathObject, PathClass> function, Collection<PathClass> pathClasses) {
		super(filter);
		this.function = function;
		this.pathClasses = Collections.unmodifiableList(new ArrayList<>(pathClasses));
	}

	ClassifyByMeasurementFunction getMeasurementFunctionOrNull() {
		return function instanceof ClassifyByMeasurementFunction cbmf ? cbmf : null;
	}

	@Override
	public Collection<PathClass> getPathClasses() {
		return pathClasses;
	}

	@Override
	public int classifyObjects(ImageData<T> imageData, Collection<? extends PathObject> pathObjects, boolean resetExistingClass) {
		if (pathObjects == null || pathObjects.isEmpty())
			return 0;
		if (function instanceof ClassifyByMeasurementFunction cbmf) {
			return classifyByMeasurementFast(cbmf, pathObjects, resetExistingClass);
		}
		int n = 0;
		PathClassMergeCache mergeCache = resetExistingClass ? null : new PathClassMergeCache();
		for (var pathObject : pathObjects) {
			var previousClass = pathObject.getPathClass();
			if (resetExistingClass)
				pathObject.resetPathClass();
			
			var pathClass = function.apply(pathObject);
			if (PathClassTools.isIgnoredClass(pathClass))
				pathClass = null;
			if (pathClass != null) {
				var currentClass = pathObject.getPathClass();
				if (currentClass == null)
					pathObject.setPathClass(pathClass);
				else
					pathObject.setPathClass(mergeCache != null
							? mergeCache.merge(currentClass, pathClass)
							: PathClassTools.mergeClasses(currentClass, pathClass));
			}
			if (previousClass != pathObject.getPathClass())
				n++;
		}
		return n;
	}

	private static int classifyByMeasurementFast(
			ClassifyByMeasurementFunction cbmf,
			Collection<? extends PathObject> pathObjects,
			boolean resetExistingClass) {
		String name = cbmf.getMeasurement();
		String alt = cbmf.getAltMeasurement();
		double threshold = cbmf.getThreshold();
		PathClass above = PathClassTools.isIgnoredClass(cbmf.getPathClassAbove()) ? null : cbmf.getPathClassAbove();
		PathClass below = PathClassTools.isIgnoredClass(cbmf.getPathClassBelow()) ? null : cbmf.getPathClassBelow();
		PathClass equals = PathClassTools.isIgnoredClass(cbmf.getPathClassEquals()) ? null : cbmf.getPathClassEquals();

		int size = pathObjects.size();
		if (size >= PARALLEL_THRESHOLD) {
			PathObject[] objs = pathObjects.toArray(PathObject[]::new);
			int nChunks = Math.min(Runtime.getRuntime().availableProcessors(), (size + PARALLEL_THRESHOLD - 1) / PARALLEL_THRESHOLD);
			int chunkSize = (size + nChunks - 1) / nChunks;
			return IntStream.range(0, nChunks).parallel().map(chunk -> {
				int start = chunk * chunkSize;
				int end = Math.min(size, start + chunkSize);
				return classifyRange(objs, start, end, name, alt, threshold, below, equals, above, resetExistingClass);
			}).sum();
		}

		if (pathObjects instanceof List<? extends PathObject> list) {
			return classifyList(list, name, alt, threshold, below, equals, above, resetExistingClass);
		}
		return classifyIterable(pathObjects, name, alt, threshold, below, equals, above, resetExistingClass);
	}

	private static int classifyRange(
			PathObject[] objs, int start, int end,
			String name, String alt, double threshold,
			PathClass below, PathClass equals, PathClass above,
			boolean resetExistingClass) {
		int changed = 0;
		Object lastSchema = null;
		int lastCol = -1;
		IdentityHashMap<Object, Integer> schemaCols = null;
		PathClassMergeCache mergeCache = resetExistingClass ? null : new PathClassMergeCache();

		for (int i = start; i < end; i++) {
			PathObject po = objs[i];
			PathClass previousClass = po.getPathClass();
			if (resetExistingClass)
				po.resetPathClass();

			double val;
			if (name == null) {
				val = Double.NaN;
			} else {
				MeasurementList ml = po.getMeasurementList();
				Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
				if (schema != null) {
					int col;
					if (schema == lastSchema) {
						col = lastCol;
					} else {
						if (schemaCols == null)
							schemaCols = new IdentityHashMap<>(8);
						Integer boxed = schemaCols.get(schema);
						if (boxed == null) {
							col = ObjectClassifiers.resolveFeatureIndex(schema, name, alt);
							schemaCols.put(schema, col);
						} else {
							col = boxed;
						}
						lastSchema = schema;
						lastCol = col;
					}
					val = col >= 0 ? ObjectClassifiers.getMeasurementByResolvedIndex(ml, schema, col) : Double.NaN;
				} else {
					val = ObjectClassifiers.getMeasurementWithLegacyFallback(ml, name, alt);
				}
			}

			PathClass pathClass = classifyThreshold(val, threshold, below, equals, above);
			if (pathClass != null) {
				PathClass currentClass = resetExistingClass ? null : previousClass;
				if (currentClass == null)
					po.setPathClass(pathClass);
				else
					po.setPathClass(mergeCache.merge(currentClass, pathClass));
			}
			if (previousClass != po.getPathClass())
				changed++;
		}
		return changed;
	}

	private static int classifyList(
			List<? extends PathObject> list,
			String name, String alt, double threshold,
			PathClass below, PathClass equals, PathClass above,
			boolean resetExistingClass) {
		int changed = 0;
		Object lastSchema = null;
		int lastCol = -1;
		IdentityHashMap<Object, Integer> schemaCols = null;
		PathClassMergeCache mergeCache = resetExistingClass ? null : new PathClassMergeCache();
		int size = list.size();

		for (int i = 0; i < size; i++) {
			PathObject po = list.get(i);
			PathClass previousClass = po.getPathClass();
			if (resetExistingClass)
				po.resetPathClass();

			double val;
			if (name == null) {
				val = Double.NaN;
			} else {
				MeasurementList ml = po.getMeasurementList();
				Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
				if (schema != null) {
					int col;
					if (schema == lastSchema) {
						col = lastCol;
					} else {
						if (schemaCols == null)
							schemaCols = new IdentityHashMap<>(8);
						Integer boxed = schemaCols.get(schema);
						if (boxed == null) {
							col = ObjectClassifiers.resolveFeatureIndex(schema, name, alt);
							schemaCols.put(schema, col);
						} else {
							col = boxed;
						}
						lastSchema = schema;
						lastCol = col;
					}
					val = col >= 0 ? ObjectClassifiers.getMeasurementByResolvedIndex(ml, schema, col) : Double.NaN;
				} else {
					val = ObjectClassifiers.getMeasurementWithLegacyFallback(ml, name, alt);
				}
			}

			PathClass pathClass = classifyThreshold(val, threshold, below, equals, above);
			if (pathClass != null) {
				PathClass currentClass = resetExistingClass ? null : previousClass;
				if (currentClass == null)
					po.setPathClass(pathClass);
				else
					po.setPathClass(mergeCache.merge(currentClass, pathClass));
			}
			if (previousClass != po.getPathClass())
				changed++;
		}
		return changed;
	}

	private static int classifyIterable(
			Collection<? extends PathObject> pathObjects,
			String name, String alt, double threshold,
			PathClass below, PathClass equals, PathClass above,
			boolean resetExistingClass) {
		int changed = 0;
		Object lastSchema = null;
		int lastCol = -1;
		IdentityHashMap<Object, Integer> schemaCols = null;
		PathClassMergeCache mergeCache = resetExistingClass ? null : new PathClassMergeCache();

		for (var po : pathObjects) {
			PathClass previousClass = po.getPathClass();
			if (resetExistingClass)
				po.resetPathClass();

			double val;
			if (name == null) {
				val = Double.NaN;
			} else {
				MeasurementList ml = po.getMeasurementList();
				Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
				if (schema != null) {
					int col;
					if (schema == lastSchema) {
						col = lastCol;
					} else {
						if (schemaCols == null)
							schemaCols = new IdentityHashMap<>(8);
						Integer boxed = schemaCols.get(schema);
						if (boxed == null) {
							col = ObjectClassifiers.resolveFeatureIndex(schema, name, alt);
							schemaCols.put(schema, col);
						} else {
							col = boxed;
						}
						lastSchema = schema;
						lastCol = col;
					}
					val = col >= 0 ? ObjectClassifiers.getMeasurementByResolvedIndex(ml, schema, col) : Double.NaN;
				} else {
					val = ObjectClassifiers.getMeasurementWithLegacyFallback(ml, name, alt);
				}
			}

			PathClass pathClass = classifyThreshold(val, threshold, below, equals, above);
			if (pathClass != null) {
				PathClass currentClass = resetExistingClass ? null : previousClass;
				if (currentClass == null)
					po.setPathClass(pathClass);
				else
					po.setPathClass(mergeCache.merge(currentClass, pathClass));
			}
			if (previousClass != po.getPathClass())
				changed++;
		}
		return changed;
	}

	static PathClass classifyThreshold(
			double val, double threshold,
			PathClass below, PathClass equals, PathClass above) {
		if (Double.isNaN(val))
			return null;
		if (val > threshold)
			return above;
		if (val < threshold)
			return below;
		if (val == threshold)
			return equals;
		return null;
	}
	
	@Override
	public Map<String, Integer> getMissingFeatures(ImageData<T> imageData, Collection<? extends PathObject> pathObjects) {
		if (pathObjects == null)
			pathObjects = getCompatibleObjects(imageData);
		if (function instanceof ClassifyByMeasurementFunction cbmf) {
			int nMissing = 0;
			var name = cbmf.getMeasurement();
			if (name != null && !pathObjects.isEmpty()) {
				String alt = cbmf.getAltMeasurement();
				Object lastSchema = null;
				boolean lastMissing = false;
				IdentityHashMap<Object, Boolean> schemaMissing = null;
				for (var pathObject : pathObjects) {
					var ml = pathObject.getMeasurementList();
					Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
					if (schema != null) {
						boolean missing;
						if (schema == lastSchema) {
							missing = lastMissing;
						} else {
							if (schemaMissing == null)
								schemaMissing = new IdentityHashMap<>(8);
							Boolean cached = schemaMissing.get(schema);
							if (cached == null) {
								missing = ObjectClassifiers.resolveFeatureIndex(schema, name, alt) < 0;
								schemaMissing.put(schema, missing);
							} else {
								missing = cached;
							}
							lastSchema = schema;
							lastMissing = missing;
						}
						if (missing)
							nMissing++;
					} else if (ObjectClassifiers.resolveMeasurementName(ml, name, alt) == null) {
						nMissing++;
					}
				}
			}
			if (nMissing > 0)
				return Map.of(name, nMissing);
		}
		return Collections.emptyMap();
	}

}