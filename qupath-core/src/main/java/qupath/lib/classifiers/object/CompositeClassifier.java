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
import qupath.lib.images.ImageData;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.classes.PathClass;

import java.lang.reflect.Field;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.function.Predicate;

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

	private List<ObjectClassifier<T>> classifiers;
	
	private transient Collection<PathClass> pathClasses;
	
	CompositeClassifier(Collection<ObjectClassifier<T>> classifiers) {
		this.classifiers = new ArrayList<>(classifiers);
	}

	@Override
	public synchronized Collection<PathClass> getPathClasses() {
		if (pathClasses == null) {
			pathClasses = new LinkedHashSet<>();
			for (var c : classifiers)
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
		var beforeMap = createMap(pathObjects);
//		pathObjects.stream().forEach(p -> p.setPathClass(null)); // Reset classifications
		if (resetExistingClass)
			pathObjects.stream().forEach(p -> p.resetPathClass());
		for (var c : classifiers) {
			var compatibleObjects = filterCompatibleObjects(c, imageData, pathObjects);
			if (!compatibleObjects.isEmpty())
				c.classifyObjects(imageData, compatibleObjects, false);
			if (Thread.currentThread().isInterrupted()) {
				resetClassifications(pathObjects, beforeMap);
				return 0;
			}
		}
		var afterMap = createMap(pathObjects);
		int n = 0;
		for (var pathObject : pathObjects) {
			if (!Objects.equals(beforeMap.get(pathObject), afterMap.get(pathObject)))
				n++;
		}
		return n;
	}
	
	Map<PathObject, PathClass> createMap(Collection<? extends PathObject> pathObjects) {
		var map = new HashMap<PathObject, PathClass>();
		for (var pathObject : pathObjects)
			map.put(pathObject, pathObject.getPathClass());
		return map;
//		return pathObjects.stream().collect(Collectors.toMap(p -> p, p -> p.getPathClass()));
	}
	
	void resetClassifications(Collection<? extends PathObject> pathObjects, Map<PathObject, PathClass> map) {
		pathObjects.stream().forEach(p -> p.setPathClass(map.get(p)));
	}

	@Override
	public Collection<PathObject> getCompatibleObjects(ImageData<T> imageData) {
		Set<PathObject> set = new LinkedHashSet<>();
		for (var classifier : classifiers)
			set.addAll(classifier.getCompatibleObjects(imageData));
		return set;
	}

	@Override
	public Map<String, Integer> getMissingFeatures(ImageData<T> imageData, Collection<? extends PathObject> pathObjects) {
		if (pathObjects == null)
			pathObjects = getCompatibleObjects(imageData);
		Map<String, Integer> missingFeatures = new LinkedHashMap<>();
		for (var classifier: classifiers) {
			var compatibleObjects = filterCompatibleObjects(classifier, imageData, pathObjects);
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

	private Collection<? extends PathObject> filterCompatibleObjects(
			ObjectClassifier<T> classifier,
			ImageData<T> imageData,
			Collection<? extends PathObject> pathObjects) {
		if (pathObjects.isEmpty())
			return pathObjects;
		if (classifier instanceof AbstractObjectClassifier<?> ac && ABSTRACT_FILTER_FIELD != null) {
			try {
				PathObjectFilter filter = (PathObjectFilter) ABSTRACT_FILTER_FIELD.get(ac);
				if (filter == null)
					return pathObjects;
				return filterByPredicate(pathObjects, filter);
			} catch (IllegalAccessException e) {
				logger.debug("Unable to read filter from {}: {}", classifier, e.getMessage());
			}
		}
		if (classifier instanceof CompositeClassifier<?>) {
			return pathObjects;
		}
		if (imageData != null) {
			var compatible = classifier.getCompatibleObjects(imageData);
			if (compatible.isEmpty())
				return Collections.emptyList();
			Set<?> compatibleSet = compatible instanceof Set<?> ? (Set<?>) compatible : new HashSet<>(compatible);
			return filterByPredicate(pathObjects, compatibleSet::contains);
		}
		return pathObjects;
	}

	private static Collection<? extends PathObject> filterByPredicate(
			Collection<? extends PathObject> pathObjects,
			Predicate<PathObject> predicate) {
		List<PathObject> filtered = null;
		int index = 0;
		for (var pathObject : pathObjects) {
			if (predicate.test(pathObject)) {
				if (filtered != null)
					filtered.add(pathObject);
			} else if (filtered == null) {
				filtered = index == 0 ? new ArrayList<>() : new ArrayList<>(index);
				if (index > 0) {
					int i = 0;
					for (var prev : pathObjects) {
						if (i++ >= index)
							break;
						filtered.add(prev);
					}
				}
			}
			index++;
		}
		return filtered == null ? pathObjects : filtered;
	}

}