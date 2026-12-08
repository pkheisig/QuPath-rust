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

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.classifiers.object.ObjectClassifiers.ClassifyByMeasurementFunction;
import qupath.lib.classifiers.object.ObjectClassifiers.PathClassMergeCache;
import qupath.lib.images.ImageData;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.classes.PathClassTools;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.IdentityHashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;
import java.util.stream.IntStream;

/**
 * Apply a collection of classifiers sequentially.
 * This may be used as an alternative approach of creating a multi-class classifier.
 * 
 * @author Pete Bankhead
 * @param <T> 
 */
class CompositeClassifier<T> implements ObjectClassifier<T> {

	private static final Logger logger = LoggerFactory.getLogger(CompositeClassifier.class);

	private static final Field ABSTRACT_FILTER_FIELD = findAbstractFilterField();

	private static Field findAbstractFilterField() {
		try {
			var field = AbstractObjectClassifier.class.getDeclaredField("filter");
			field.setAccessible(true);
			return field;
		} catch (Exception e) {
			logger.debug("Unable to access AbstractObjectClassifier.filter directly: {}", e.getMessage());
			return null;
		}
	}

	private static final int PARALLEL_THRESHOLD = 4096;

	private List<ObjectClassifier<T>> classifiers;
	
	private transient Collection<PathClass> pathClasses;
	private transient volatile List<ObjectClassifier<T>> flatClassifiers;
	
	CompositeClassifier(Collection<ObjectClassifier<T>> classifiers) {
		this.classifiers = new ArrayList<>(classifiers);
	}

	private List<ObjectClassifier<T>> getFlatClassifiers() {
		List<ObjectClassifier<T>> flat = flatClassifiers;
		if (flat == null) {
			List<ObjectClassifier<T>> out = new ArrayList<>();
			collectLeafClassifiers(this.classifiers, out);
			flat = Collections.unmodifiableList(out);
			flatClassifiers = flat;
		}
		return flat;
	}

	@SuppressWarnings("unchecked")
	private static <T> void collectLeafClassifiers(List<ObjectClassifier<T>> list, List<ObjectClassifier<T>> out) {
		if (list == null)
			return;
		for (var c : list) {
			if (c instanceof CompositeClassifier<?> cc) {
				collectLeafClassifiers((List<ObjectClassifier<T>>) (List<?>) cc.classifiers, out);
			} else if (c != null) {
				out.add(c);
			}
		}
	}

	@Override
	public synchronized Collection<PathClass> getPathClasses() {
		if (pathClasses == null) {
			pathClasses = new LinkedHashSet<>();
			for (var c : getFlatClassifiers())
				pathClasses.addAll(c.getPathClasses());
			pathClasses = Collections.unmodifiableCollection(pathClasses);
		}
		return pathClasses;
	}

	@Override
	public int classifyObjects(ImageData<T> imageData, boolean resetExistingClass) {
		return classifyObjects(imageData, getCompatibleObjects(imageData), resetExistingClass);
	}
	
	@Override
	public int classifyObjects(ImageData<T> imageData, Collection<? extends PathObject> pathObjects, boolean resetExistingClass) {
		if (pathObjects == null || pathObjects.isEmpty())
			return 0;

		@SuppressWarnings("unchecked")
		List<PathObject> objectList = (pathObjects instanceof List<?> && pathObjects instanceof java.util.RandomAccess)
				? (List<PathObject>) pathObjects
				: new ArrayList<>(pathObjects);
		int total = objectList.size();

		// Snapshot initial classifications into a flat array (zero HashMap allocation across nested levels)
		PathClass[] beforeClasses = new PathClass[total];
		for (int i = 0; i < total; i++) {
			beforeClasses[i] = objectList.get(i).getPathClass();
		}
		List<ObjectClassifier<T>> leaves = getFlatClassifiers();
		int nLeaves = leaves.size();
		IdentityHashMap<PathObjectFilter, List<PathObject>> filterCache = new IdentityHashMap<>(4);

		if (resetExistingClass) {
			boolean resetAll = false;
			for (int j = 0; j < nLeaves; j++) {
				var leaf = leaves.get(j);
				if (ABSTRACT_FILTER_FIELD == null || !(leaf instanceof AbstractObjectClassifier<?>)) {
					resetAll = true;
					break;
				}
				if (extractDirectFilter(leaf) == null) {
					resetAll = true;
					break;
				}
			}
			if (resetAll) {
				for (int i = 0; i < total; i++) {
					objectList.get(i).resetPathClass();
				}
			} else {
				for (int j = 0; j < nLeaves; j++) {
					var leaf = leaves.get(j);
					PathObjectFilter f = extractDirectFilter(leaf);
					if (filterCache.containsKey(f))
						continue;
					List<PathObject> matched = filterCompatibleObjectsCached(leaf, f, imageData, objectList, filterCache);
					for (int i = 0, m = matched.size(); i < m; i++) {
						matched.get(i).resetPathClass();
					}
				}
			}
		}

		int idx = 0;
		while (idx < nLeaves) {
			var c = leaves.get(idx);

			// Fuse consecutive SimpleClassifier(ClassifyByMeasurementFunction) leaves that share the same filter
			if (ABSTRACT_FILTER_FIELD != null && c instanceof SimpleClassifier<?> sc0 && sc0.getMeasurementFunctionOrNull() != null) {
				PathObjectFilter sharedFilter = extractDirectFilter(sc0);
				int end = idx + 1;
				while (end < nLeaves
						&& leaves.get(end) instanceof SimpleClassifier<?> scNext
						&& scNext.getMeasurementFunctionOrNull() != null
						&& extractDirectFilter(scNext) == sharedFilter) {
					end++;
				}
				if (end - idx >= 2) {
					List<PathObject> compatible = filterCompatibleObjectsCached(c, sharedFilter, imageData, objectList, filterCache);
					if (!compatible.isEmpty()) {
						applyFusedSimpleClassifiers(leaves, idx, end, compatible);
					}
					if (Thread.currentThread().isInterrupted()) {
						rollbackClassifications(objectList, beforeClasses);
						return 0;
					}
					idx = end;
					continue;
				}
			}

			PathObjectFilter directFilter = extractDirectFilter(c);
			List<PathObject> compatibleObjects = filterCompatibleObjectsCached(c, directFilter, imageData, objectList, filterCache);
			if (!compatibleObjects.isEmpty())
				c.classifyObjects(imageData, compatibleObjects, false);
			if (Thread.currentThread().isInterrupted()) {
				rollbackClassifications(objectList, beforeClasses);
				return 0;
			}
			idx++;
		}

		int n = 0;
		for (int i = 0; i < total; i++) {
			if (!Objects.equals(beforeClasses[i], objectList.get(i).getPathClass()))
				n++;
		}
		return n;
	}

	private static void rollbackClassifications(List<PathObject> objectList, PathClass[] beforeClasses) {
		int total = objectList.size();
		for (int i = 0; i < total; i++) {
			objectList.get(i).setPathClass(beforeClasses[i]);
		}
	}

	private static <T> void applyFusedSimpleClassifiers(
			List<ObjectClassifier<T>> leaves,
			int startLeaf,
			int endLeaf,
			List<PathObject> compatible) {
		int k = endLeaf - startLeaf;
		String[] names = new String[k];
		String[] alts = new String[k];
		double[] thresholds = new double[k];
		PathClass[] belows = new PathClass[k];
		PathClass[] equals = new PathClass[k];
		PathClass[] aboves = new PathClass[k];

		for (int j = 0; j < k; j++) {
			ClassifyByMeasurementFunction fn = ((SimpleClassifier<?>) leaves.get(startLeaf + j)).getMeasurementFunctionOrNull();
			names[j] = fn.getMeasurement();
			alts[j] = fn.getAltMeasurement();
			thresholds[j] = fn.getThreshold();
			PathClass b = fn.getPathClassBelow();
			PathClass eq = fn.getPathClassEquals();
			PathClass a = fn.getPathClassAbove();
			belows[j] = PathClassTools.isIgnoredClass(b) ? null : b;
			equals[j] = PathClassTools.isIgnoredClass(eq) ? null : eq;
			aboves[j] = PathClassTools.isIgnoredClass(a) ? null : a;
		}

		int nObj = compatible.size();
		if (nObj >= PARALLEL_THRESHOLD) {
			int nChunks = Math.min(Runtime.getRuntime().availableProcessors(), (nObj + PARALLEL_THRESHOLD - 1) / PARALLEL_THRESHOLD);
			int chunkSize = (nObj + nChunks - 1) / nChunks;
			IntStream.range(0, nChunks).parallel().forEach(chunk -> {
				int start = chunk * chunkSize;
				int end = Math.min(nObj, start + chunkSize);
				applyFusedRange(compatible, start, end, k, names, alts, thresholds, belows, equals, aboves);
			});
		} else {
			applyFusedRange(compatible, 0, nObj, k, names, alts, thresholds, belows, equals, aboves);
		}
	}

	private static void applyFusedRange(
			List<PathObject> compatible, int start, int end, int k,
			String[] names, String[] alts, double[] thresholds,
			PathClass[] belows, PathClass[] equals, PathClass[] aboves) {
		Object lastSchema = null;
		int[] lastCols = null;
		IdentityHashMap<Object, int[]> schemaCols = null;
		PathClassMergeCache mergeCache = new PathClassMergeCache();

		for (int i = start; i < end; i++) {
			PathObject po = compatible.get(i);
			MeasurementList ml = po.getMeasurementList();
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
						cols = ObjectClassifiers.resolveFeatureIndices(schema, names, alts);
						schemaCols.put(schema, cols);
					}
					lastSchema = schema;
					lastCols = cols;
				}
			}

			PathClass current = po.getPathClass();
			boolean updated = false;
			for (int j = 0; j < k; j++) {
				double val;
				if (cols != null) {
					int col = cols[j];
					val = col >= 0 ? ObjectClassifiers.getMeasurementByResolvedIndex(ml, schema, col) : Double.NaN;
				} else {
					val = ObjectClassifiers.getMeasurementWithLegacyFallback(ml, names[j], alts[j]);
				}
				PathClass pc = SimpleClassifier.classifyThreshold(val, thresholds[j], belows[j], equals[j], aboves[j]);
				if (pc != null) {
					current = current == null ? pc : mergeCache.merge(current, pc);
					updated = true;
				}
			}
			if (updated) {
				po.setPathClass(current);
			}
		}
	}

	private static PathObjectFilter extractDirectFilter(ObjectClassifier<?> classifier) {
		if (classifier instanceof AbstractObjectClassifier<?> ac && ABSTRACT_FILTER_FIELD != null) {
			try {
				return (PathObjectFilter) ABSTRACT_FILTER_FIELD.get(ac);
			} catch (IllegalAccessException e) {
				logger.debug("Unable to read filter from {}: {}", classifier, e.getMessage());
			}
		}
		return null;
	}
	
	Map<PathObject, PathClass> createMap(Collection<? extends PathObject> pathObjects) {
		var map = new HashMap<PathObject, PathClass>();
		for (var pathObject : pathObjects)
			map.put(pathObject, pathObject.getPathClass());
		return map;
	}
	
	void resetClassifications(Collection<? extends PathObject> pathObjects, Map<PathObject, PathClass> map) {
		pathObjects.stream().forEach(p -> p.setPathClass(map.get(p)));
	}

	@Override
	public Collection<PathObject> getCompatibleObjects(ImageData<T> imageData) {
		Set<PathObject> set = new LinkedHashSet<>();
		for (var classifier : getFlatClassifiers())
			set.addAll(classifier.getCompatibleObjects(imageData));
		return set;
	}

	@Override
	public Map<String, Integer> getMissingFeatures(ImageData<T> imageData, Collection<? extends PathObject> pathObjects) {
		if (pathObjects == null)
			pathObjects = getCompatibleObjects(imageData);
		if (pathObjects.isEmpty())
			return Collections.emptyMap();
		@SuppressWarnings("unchecked")
		List<PathObject> objectList = (pathObjects instanceof List<?> && pathObjects instanceof java.util.RandomAccess)
				? (List<PathObject>) pathObjects
				: new ArrayList<>(pathObjects);

		Map<String, Integer> missingFeatures = new LinkedHashMap<>();
		IdentityHashMap<PathObjectFilter, List<PathObject>> filterCache = new IdentityHashMap<>(4);
		for (var classifier : getFlatClassifiers()) {
			PathObjectFilter directFilter = extractDirectFilter(classifier);
			var compatibleObjects = filterCompatibleObjectsCached(classifier, directFilter, imageData, objectList, filterCache);
			if (compatibleObjects.isEmpty())
				continue;
			var newMissing = classifier.getMissingFeatures(imageData, compatibleObjects);
			if (newMissing.isEmpty())
				continue;
			if (missingFeatures.isEmpty())
				missingFeatures.putAll(newMissing);
			else {
				// Note that conceivably this might not be correct if different classifiers using the same feature names 
				// to refer to different features... but that seems rather unlikely in practice
				for (var entry : newMissing.entrySet())
					missingFeatures.merge(entry.getKey(), entry.getValue(), (i, i2) -> Math.max(i, i2));
			}
		}
		return missingFeatures;
	}

	private List<PathObject> filterCompatibleObjectsCached(
			ObjectClassifier<T> classifier,
			PathObjectFilter directFilter,
			ImageData<T> imageData,
			List<PathObject> pathObjects,
			IdentityHashMap<PathObjectFilter, List<PathObject>> filterCache) {
		if (pathObjects.isEmpty())
			return pathObjects;
		if (classifier instanceof AbstractObjectClassifier<?> && ABSTRACT_FILTER_FIELD != null) {
			if (directFilter == null)
				return pathObjects;
			List<PathObject> cached = filterCache.get(directFilter);
			if (cached != null)
				return cached;
			List<PathObject> filtered = filterListByPredicate(pathObjects, directFilter);
			filterCache.put(directFilter, filtered);
			return filtered;
		}
		if (classifier instanceof CompositeClassifier<?>) {
			return pathObjects;
		}
		if (imageData != null) {
			var compatible = classifier.getCompatibleObjects(imageData);
			if (compatible.isEmpty())
				return Collections.emptyList();
			Set<?> compatibleSet = compatible instanceof Set<?> ? (Set<?>) compatible : new HashSet<>(compatible);
			return filterListByPredicate(pathObjects, compatibleSet::contains);
		}
		return pathObjects;
	}

	private static List<PathObject> filterListByPredicate(
			List<PathObject> pathObjects,
			Predicate<PathObject> predicate) {
		List<PathObject> filtered = null;
		int size = pathObjects.size();
		for (int i = 0; i < size; i++) {
			PathObject po = pathObjects.get(i);
			if (predicate.test(po)) {
				if (filtered != null)
					filtered.add(po);
			} else if (filtered == null) {
				filtered = new ArrayList<>(Math.max(16, i));
				for (int j = 0; j < i; j++) {
					filtered.add(pathObjects.get(j));
				}
			}
		}
		return filtered == null ? pathObjects : filtered;
	}

}