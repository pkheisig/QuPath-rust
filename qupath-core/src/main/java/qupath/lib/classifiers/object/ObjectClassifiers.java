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

import com.google.gson.Gson;
import com.google.gson.TypeAdapter;
import com.google.gson.TypeAdapterFactory;
import com.google.gson.reflect.TypeToken;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.io.GsonTools;
import qupath.lib.io.GsonTools.SubTypeAdapterFactory;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.measurements.NumericMeasurementList;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.classes.PathClassTools;
import qupath.lib.rust.RustMeasurementList;

import java.io.IOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.Arrays;
import java.util.Collection;
import java.util.IdentityHashMap;
import java.util.Set;
import java.util.concurrent.ConcurrentHashMap;
import java.util.function.Function;

/**
 * Helper class for creating {@linkplain ObjectClassifier ObjectClassifiers}.
 * 
 * @author Pete Bankhead
 */
public class ObjectClassifiers {

	private static final Logger logger = LoggerFactory.getLogger(ObjectClassifiers.class);

	private static final Set<String> INTENSITY_COMPARTMENTS = Set.of("Nucleus", "Cytoplasm", "Membrane", "Cell");
	private static final String SMOOTHED_PREFIX = "Smoothed: ";
	private static final int MAX_LOGGED_FALLBACK_MAPPINGS = 256;
	private static final Set<String> LOGGED_FALLBACK_MAPPINGS = ConcurrentHashMap.newKeySet();
	private static volatile boolean fallbackLogLimitReached = false;

	/**
	 * Convert between QuPath v0.5 ({@code <Channel>: <Compartment>: <Stat>}) and
	 * QuPath v0.6+ ({@code <Compartment>: <Channel>: <Stat>}) intensity measurement names.
	 * Also handles {@code Smoothed: <FWHM>: ...} prefixed intensity measurements.
	 * <p>
	 * Returns {@code null} if {@code name} does not match either compartment/channel pattern
	 * (for example, Watershed measurements like {@code "Nucleus: CD3 mean"} or morphology features).
	 *
	 * @param name the measurement name to convert
	 * @return the alternate-convention measurement name, or {@code null} if not applicable
	 */
	public static String swapLegacyIntensityMeasurementName(String name) {
		if (name == null || name.isEmpty())
			return null;
		if (name.startsWith(SMOOTHED_PREFIX)) {
			int secondSep = name.indexOf(": ", SMOOTHED_PREFIX.length());
			if (secondSep > 0 && secondSep + 2 < name.length()) {
				String swapped = swapLegacyIntensityMeasurementNameCore(name.substring(secondSep + 2));
				if (swapped != null)
					return name.substring(0, secondSep + 2) + swapped;
			}
			return null;
		}
		return swapLegacyIntensityMeasurementNameCore(name);
	}

	private static String swapLegacyIntensityMeasurementNameCore(String name) {
		int firstSep = name.indexOf(": ");
		if (firstSep <= 0)
			return null;
		int lastSep = name.lastIndexOf(": ");
		if (lastSep <= firstSep)
			return null;
		String stat = name.substring(lastSep + 2);
		if (stat.isEmpty() || INTENSITY_COMPARTMENTS.contains(stat))
			return null;

		int prevSep = name.lastIndexOf(": ", lastSep - 1);
		String firstPart = name.substring(0, firstSep);
		String prevPart = name.substring(prevSep + 2, lastSep);
		boolean firstIsComp = INTENSITY_COMPARTMENTS.contains(firstPart);
		boolean prevIsComp = INTENSITY_COMPARTMENTS.contains(prevPart);

		if (firstIsComp == prevIsComp)
			return null;

		if (firstIsComp) {
			String channel = name.substring(firstSep + 2, lastSep);
			if (channel.isEmpty())
				return null;
			return channel + ": " + firstPart + ": " + stat;
		} else {
			String channel = name.substring(0, prevSep);
			if (channel.isEmpty())
				return null;
			return prevPart + ": " + channel + ": " + stat;
		}
	}

	private static void logLegacyMeasurementFallbackOnce(String requestedName, String resolvedName) {
		if (fallbackLogLimitReached)
			return;
		if (LOGGED_FALLBACK_MAPPINGS.size() >= MAX_LOGGED_FALLBACK_MAPPINGS) {
			fallbackLogLimitReached = true;
			return;
		}
		String key = requestedName + "\0" + resolvedName;
		if (LOGGED_FALLBACK_MAPPINGS.add(key)) {
			logger.info("Measurement '{}' not found; using compatible name '{}'", requestedName, resolvedName);
			if (LOGGED_FALLBACK_MAPPINGS.size() >= MAX_LOGGED_FALLBACK_MAPPINGS)
				fallbackLogLimitReached = true;
		}
	}

	/**
	 * Returns an immutable schema identity object for fast O(1) identity-cached column indexing
	 * when {@code ml} is backed by a shared schema ({@link RustMeasurementList} or closed
	 * {@link NumericMeasurementList.AbstractNumericMeasurementList}), or {@code null} otherwise.
	 */
	public static Object getFastSchemaIdentity(MeasurementList ml) {
		if (ml instanceof RustMeasurementList rml) {
			var sc = rml.getSharedSchemaIfUnmodified();
			if (sc != null)
				return sc;
			ml = rml.getMutableDelegate();
		}
		if (ml instanceof NumericMeasurementList.AbstractNumericMeasurementList nml) {
			return nml.getSchemaIdentity();
		}
		return null;
	}

	/**
	 * Resolve a single exact measurement name against a schema identity returned by
	 * {@link #getFastSchemaIdentity(MeasurementList)}, returning its column index or {@code -1}.
	 */
	public static int resolveExactIndexInSchema(Object schema, String name) {
		if (schema == null || name == null)
			return -1;
		if (schema instanceof RustMeasurementList.Schema rsc)
			return rsc.indexOf(name);
		return NumericMeasurementList.resolveIndexInSchema(schema, name);
	}

	/**
	 * Resolve a single measurement name against a fast schema with v0.5/v0.6 intensity fallback.
	 * Preserves exact-key precedence: if {@code name} exists in {@code schema}, its column index
	 * is always returned even if a specific object stores {@code NaN} at that column.
	 */
	public static int resolveFeatureIndex(Object schema, String name, String precomputedAlt) {
		if (schema == null || name == null)
			return -1;
		int idx = resolveExactIndexInSchema(schema, name);
		if (idx >= 0)
			return idx;
		if (precomputedAlt != null) {
			int altIdx = resolveExactIndexInSchema(schema, precomputedAlt);
			if (altIdx >= 0) {
				logLegacyMeasurementFallbackOnce(name, precomputedAlt);
				return altIdx;
			}
		}
		return -1;
	}

	/**
	 * Resolve an array of feature names against a fast schema once per schema, preserving exact-key
	 * precedence over swapped v0.5/v0.6 alternate names. Missing features map to {@code -1}.
	 */
	public static int[] resolveFeatureIndices(Object schema, String[] featureNames, String[] altNames) {
		int n = featureNames.length;
		int[] indices = new int[n];
		for (int i = 0; i < n; i++) {
			String alt = (altNames != null && i < altNames.length) ? altNames[i] : null;
			indices[i] = resolveFeatureIndex(schema, featureNames[i], alt);
		}
		return indices;
	}

	/**
	 * Read a measurement value by pre-resolved column index for a list whose schema matches {@code schema}.
	 */
	public static double getMeasurementByResolvedIndex(MeasurementList ml, Object schema, int colIdx) {
		if (colIdx < 0 || ml == null)
			return Double.NaN;
		if (ml instanceof RustMeasurementList rml) {
			if (rml.getSharedSchemaIfUnmodified() == schema)
				return rml.getDirectByIndex(colIdx);
			ml = rml.getMutableDelegate();
		}
		if (ml instanceof NumericMeasurementList.AbstractNumericMeasurementList nml) {
			return nml.getDoubleByIndex(colIdx);
		}
		return Double.NaN;
	}

	/**
	 * Read a primitive float measurement value by pre-resolved column index for a list whose schema matches {@code schema}.
	 */
	public static float getMeasurementFloatByResolvedIndex(MeasurementList ml, Object schema, int colIdx) {
		if (colIdx < 0 || ml == null)
			return Float.NaN;
		if (ml instanceof RustMeasurementList rml) {
			if (rml.getSharedSchemaIfUnmodified() == schema)
				return rml.getDirectFloatByIndex(colIdx);
			ml = rml.getMutableDelegate();
		}
		if (ml instanceof NumericMeasurementList.AbstractNumericMeasurementList nml) {
			return nml.getFloatByIndex(colIdx);
		}
		return Float.NaN;
	}

	/**
	 * Lightweight per-batch / per-thread cache for {@link PathClassTools#mergeClasses(PathClass, PathClass)}
	 * keyed by singleton {@link PathClass} object identity.
	 */
	public static final class PathClassMergeCache {
		private final IdentityHashMap<PathClass, IdentityHashMap<PathClass, PathClass>> map = new IdentityHashMap<>(16);

		public PathClass merge(PathClass baseClass, PathClass additionalClass) {
			if (baseClass == additionalClass)
				return baseClass;
			if (baseClass == null || baseClass == PathClass.NULL_CLASS)
				return additionalClass == PathClass.NULL_CLASS ? null : additionalClass;
			if (additionalClass == null || additionalClass == PathClass.NULL_CLASS)
				return baseClass;
			IdentityHashMap<PathClass, PathClass> inner = map.get(baseClass);
			if (inner != null) {
				PathClass cached = inner.get(additionalClass);
				if (cached != null)
					return cached;
			} else {
				inner = new IdentityHashMap<>(8);
				map.put(baseClass, inner);
			}
			PathClass merged = PathClassTools.mergeClasses(baseClass, additionalClass);
			if (merged != null)
				inner.put(additionalClass, merged);
			return merged;
		}
	}

	/**
	 * Resolve a measurement name against a {@link MeasurementList}, falling back between
	 * QuPath v0.5 and v0.6+ intensity measurement naming conventions if an exact match is not present.
	 *
	 * @param ml the measurement list to check
	 * @param name the requested measurement name
	 * @return {@code name} if present, the swapped legacy/modern name if present, or {@code null} otherwise
	 */
	public static String resolveMeasurementName(MeasurementList ml, String name) {
		if (ml == null || name == null)
			return null;
		if (ml.containsKey(name))
			return name;
		return resolveMeasurementNameFallback(ml, name, swapLegacyIntensityMeasurementName(name));
	}

	/**
	 * Resolve a measurement name against a {@link MeasurementList} using a precomputed alternate name.
	 *
	 * @param ml the measurement list to check
	 * @param name the requested measurement name
	 * @param precomputedAlt precomputed result of {@link #swapLegacyIntensityMeasurementName(String)} (may be {@code null})
	 * @return {@code name} if present, {@code precomputedAlt} if present, or {@code null} otherwise
	 */
	public static String resolveMeasurementName(MeasurementList ml, String name, String precomputedAlt) {
		if (ml == null || name == null)
			return null;
		if (ml.containsKey(name))
			return name;
		return resolveMeasurementNameFallback(ml, name, precomputedAlt);
	}

	private static String resolveMeasurementNameFallback(MeasurementList ml, String name, String alt) {
		if (alt != null && ml.containsKey(alt)) {
			logLegacyMeasurementFallbackOnce(name, alt);
			return alt;
		}
		return null;
	}

	/**
	 * Get a measurement value from a {@link MeasurementList}, falling back between
	 * QuPath v0.5 and v0.6+ intensity measurement naming conventions if an exact match is not present.
	 *
	 * @param ml the measurement list to query
	 * @param name the requested measurement name
	 * @return the measurement value, or {@code Double.NaN} if neither the exact name nor its swapped form is present
	 */
	public static double getMeasurementWithLegacyFallback(MeasurementList ml, String name) {
		if (ml == null || name == null)
			return Double.NaN;
		double val = ml.get(name);
		if (!Double.isNaN(val) || ml.containsKey(name))
			return val;
		return getMeasurementFallbackValue(ml, name, swapLegacyIntensityMeasurementName(name));
	}

	/**
	 * Get a measurement value from a {@link MeasurementList} using a precomputed alternate name
	 * to avoid per-object string parsing in hot loops.
	 *
	 * @param ml the measurement list to query
	 * @param name the requested measurement name
	 * @param precomputedAlt precomputed result of {@link #swapLegacyIntensityMeasurementName(String)} (may be {@code null})
	 * @return the measurement value, or {@code Double.NaN} if neither the exact name nor {@code precomputedAlt} is present
	 */
	public static double getMeasurementWithLegacyFallback(MeasurementList ml, String name, String precomputedAlt) {
		if (ml == null || name == null)
			return Double.NaN;
		double val = ml.get(name);
		if (!Double.isNaN(val) || ml.containsKey(name))
			return val;
		return getMeasurementFallbackValue(ml, name, precomputedAlt);
	}

	private static double getMeasurementFallbackValue(MeasurementList ml, String name, String alt) {
		if (alt != null) {
			double altVal = ml.get(alt);
			if (!Double.isNaN(altVal) || ml.containsKey(alt)) {
				logLegacyMeasurementFallbackOnce(name, alt);
				return altVal;
			}
		}
		return Double.NaN;
	}

	/**
	 * {@link TypeAdapterFactory} to help with serializing {@linkplain ObjectClassifier ObjectClassifiers} to and from JSON.
	 */
	public static class ObjectClassifierTypeAdapterFactory implements TypeAdapterFactory {

		private ObjectClassifierTypeAdapterFactory() {}
		
		private static String typeName = "object_classifier_type";
		
		private static final SubTypeAdapterFactory<ObjectClassifier> objectClassifierTypeAdapter = 
				GsonTools.createSubTypeAdapterFactory(ObjectClassifier.class, typeName)
//					.registerSubtype(OpenCVMLClassifier.class)
					.registerSubtype(CompositeClassifier.class)
					.registerSubtype(SimpleClassifier.class);
//					.registerSubtype(ResetClassifier.class);
		
		private static final SubTypeAdapterFactory<Function> classifierFunTypeAdapter = 
				GsonTools.createSubTypeAdapterFactory(Function.class, "classifier_fun")
					.registerSubtype(ClassifyByMeasurementFunction.class);
		
		/**
		 * Register a new {@link ObjectClassifier} subtype for compatibility with Gson serialization.
		 * @param cls
		 */
		public static void registerSubtype(Class<? extends ObjectClassifier> cls) {
			objectClassifierTypeAdapter.registerSubtype(cls);
		}
		
		@Override
		public <T> TypeAdapter<T> create(Gson gson, TypeToken<T> type) {
			var adaptor = classifierFunTypeAdapter.create(gson, type);
			if (adaptor != null)
				return adaptor;
			return objectClassifierTypeAdapter.create(gson, type);
		}
		
	}
	
	private static final TypeAdapterFactory factory = new ObjectClassifierTypeAdapterFactory();
	
	/**
	 * Get a {@link TypeAdapterFactory} to handle {@link ObjectClassifier} instances.
	 * @return
	 */
	public static TypeAdapterFactory getTypeAdapterFactory() {
		return factory;
	}
	
	/**
	 * Create a composite {@link ObjectClassifier}, which sequentially applies multiple (usually single-class) classifiers.
	 * This can be used for multiplexed images, where a single classifier may be trained for each marker.
	 * @param <T>
	 * @param classifiers an array of classifiers to combine
	 * @return the composite object classifier
	 */
	public static <T> ObjectClassifier<T> createCompositeClassifier(ObjectClassifier<T>... classifiers) {
		return new CompositeClassifier<>(Arrays.asList(classifiers));
	}
	
	/**
	 * Create a composite {@link ObjectClassifier}, which sequentially applies multiple (usually single-class) classifiers.
	 * This can be used for multiplexed images, where a single classifier may be trained for each marker.
	 * @param <T>
	 * @param classifiers a collection of classifiers to combine
	 * @return the composite object classifier
	 */
	public static <T> ObjectClassifier<T> createCompositeClassifier(Collection<ObjectClassifier<T>> classifiers) {
		return new CompositeClassifier<>(classifiers);
	}
	
//	/**
//	 * Create a classifier that only resets the classification.
//	 * This can be useful as the first input to a {@link CompositeClassifier}.
//	 * 
//	 * @param filter filter to select objects that should be classified
//	 * @return the 'classifier' that sets the classification to null
//	 */
//	public static <T> ObjectClassifier<T> createResetClassifier(PathObjectFilter filter) {
//		return new ResetClassifier<T>(filter);
//	}
	
	/**
	 * Create a classifier that thresholds a single measurement, assigning a class based on an {@link ImageChannel} 
	 * if the value is &ge; threshold.
	 * 
	 * @param filter filter to apply, typically {@code PathObjectFilter.CELLS}
	 * @param channel {@link ImageChannel} from which the {@link PathClass} should be derived.
	 * @param measurement name of the measurement (within the object's {@link MeasurementList})
	 * @param threshold threshold to apply to the measurement
	 * @return the object classifier
	 * 
	 * @see PathObjectFilter
	 */
	public static <T> ObjectClassifier<T> createChannelClassifier(PathObjectFilter filter, ImageChannel channel, String measurement, double threshold) {
		var pathClass = PathClass.fromString(channel.getName(), channel.getColor());
		return new ClassifyByMeasurementBuilder<T>(measurement)
			.threshold(threshold)
			.filter(filter)
			.aboveEquals(pathClass)
			.build();
	}
	
	
	/**
	 * Read the classifier from a file.
	 * @param <T>
	 * @param path
	 * @return 
	 * @throws IOException
	 */
	public static <T> ObjectClassifier<T> readClassifier(Path path) throws IOException {
		try (var reader = Files.newBufferedReader(path, StandardCharsets.UTF_8)) {
			return GsonTools.getInstance().fromJson(reader, ObjectClassifier.class);
		}
	}
	
	/**
	 * Write the classifier to a file.
	 * @param <T>
	 * @param classifier
	 * @param path
	 * @throws IOException
	 */
	public static <T> void writeClassifier(ObjectClassifier<T> classifier, Path path) throws IOException {
		try (var writer = Files.newBufferedWriter(path, StandardCharsets.UTF_8)) {
			GsonTools.getInstance(true).toJson(classifier, ObjectClassifier.class, writer);
		}
	}
	
	
	/**
	 * Builder to create a simple {@link ObjectClassifier} that assigns a classification based upon whether the 
	 * measurement of an object is above, equal to or below a specified threshold.
	 * 
	 * @param <T>
	 */
	public static class ClassifyByMeasurementBuilder<T> {
		
		private PathObjectFilter filter = PathObjectFilter.DETECTIONS_ALL;
		private String measurementName;
		private Double threshold;
		private PathClass pathClassBelow, pathClassEquals, pathClassAbove;
		
		/**
		 * Constructor.
		 * @param measurementName name of the measurement used for classification (should be present within the object's {@link MeasurementList}).
		 */
		public ClassifyByMeasurementBuilder(String measurementName) {
			this.measurementName = measurementName;
		}

		/**
		 * Define the filter used to identify objects compatible with this classifier.
		 * @param filter
		 * @return this builder
		 */
		public ClassifyByMeasurementBuilder<T> filter(PathObjectFilter filter) {
			this.filter = filter;
			return this;
		}
		
		/**
		 * Set the filter to accept cell objects only.
		 * @return this builder
		 */
		public ClassifyByMeasurementBuilder<T> cells() {
			return filter(PathObjectFilter.CELLS);
		}
		
		/**
		 * Set the filter to accept tile objects only.
		 * @return this builder
		 */
		public ClassifyByMeasurementBuilder<T> tiles() {
			return filter(PathObjectFilter.TILES);
		}
		
		/**
		 * Set the filter to accept all detection objects only.
		 * @return this builder
		 */
		public ClassifyByMeasurementBuilder<T> detections() {
			return filter(PathObjectFilter.DETECTIONS_ALL);
		}

		/**
		 * Set the threshold value used for the classification.
		 * @param threshold 
		 * @return this builder
		 */
		public ClassifyByMeasurementBuilder<T> threshold(double threshold) {
			this.threshold = threshold;
			return this;
		}
		
		/**
		 * Set the classification (by name) for objects for which the specified measurement has a value above the threshold.
		 * @param pathClassName 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> above(String pathClassName) {
			var pathClass = PathClass.fromString(pathClassName);
			this.pathClassAbove = pathClass;
			return this;
		}
		
		/**
		 * Set the classification (by name) for objects for which the specified measurement has a value above or equal to the threshold.
		 * @param pathClassName 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> aboveEquals(String pathClassName) {
			var pathClass = PathClass.fromString(pathClassName);
			this.pathClassAbove = pathClass;
			this.pathClassEquals = pathClass;
			return this;
		}
		
		/**
		 * Set the classification (by name) for objects for which the specified measurement has a value below or equal to the threshold.
		 * @param pathClassName 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> belowEquals(String pathClassName) {
			var pathClass = PathClass.fromString(pathClassName);
			this.pathClassBelow = pathClass;
			this.pathClassEquals = pathClass;
			return this;
		}
		
		/**
		 * Set the classification (by name) for objects for which the specified measurement has a value below the threshold.
		 * @param pathClassName 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> below(String pathClassName) {
			var pathClass = PathClass.fromString(pathClassName);
			this.pathClassBelow = pathClass;
			return this;
		}
		
		/**
		 * Set the classification (by name) for objects for which the specified measurement has a value exactly equal to the threshold.
		 * @param pathClassName 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> equalTo(String pathClassName) {
			var pathClass = PathClass.fromString(pathClassName);
			this.pathClassEquals = pathClass;
			return this;
		}
		
		
		/**
		 * Set the classification for objects for which the specified measurement has a value above the threshold.
		 * @param pathClass 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> above(PathClass pathClass) {
			this.pathClassAbove = pathClass;
			return this;
		}
		
		/**
		 * Set the classification for objects for which the specified measurement has a value above or equal to the threshold.
		 * @param pathClass 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> aboveEquals(PathClass pathClass) {
			this.pathClassAbove = pathClass;
			this.pathClassEquals = pathClass;
			return this;
		}
		
		/**
		 * Set the classification for objects for which the specified measurement has a value below or equal to the threshold.
		 * @param pathClass 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> belowEquals(PathClass pathClass) {
			this.pathClassBelow = pathClass;
			this.pathClassEquals = pathClass;
			return this;
		}
		
		/**
		 * Set the classification for objects for which the specified measurement has a value below the threshold.
		 * @param pathClass 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> below(PathClass pathClass) {
			this.pathClassBelow = pathClass;
			return this;
		}
		
		/**
		 * Set the classification for objects for which the specified measurement has a value exactly equal to the threshold.
		 * @param pathClass 
		 * @return this builder
		 * @see #threshold(double)
		 */
		public ClassifyByMeasurementBuilder<T> equalTo(PathClass pathClass) {
			this.pathClassEquals = pathClass;
			return this;
		}
		
		
		/**
		 * Build the classifier defined by the parameters of this builder.
		 * @return the object classifier
		 */
		public ObjectClassifier<T> build() {
			if (threshold == null)
				throw new IllegalArgumentException("No threshold is specified!");
			var fun = new ClassifyByMeasurementFunction(
					measurementName, threshold,
					pathClassBelow, pathClassEquals, pathClassAbove);
			return new SimpleClassifier<>(
					filter,
					fun,
					Arrays.asList(fun.pathClassBelow, fun.pathClassEquals, fun.pathClassAbove)
						.stream().filter(p -> p != null)
						.distinct()
						.toList());
		}
		
		
	}
	
	

	static class ClassifyByMeasurementFunction implements Function<PathObject, PathClass> {

		private String measurement;
		private PathClass pathClassBelow, pathClassEquals, pathClassAbove;
		private double threshold;
		private transient String altMeasurement;
		private transient volatile boolean altMeasurementInitialized;

		ClassifyByMeasurementFunction(String measurement, double threshold, PathClass pathClassBelow, PathClass pathClassEquals, PathClass pathClassAbove) {
			this.measurement = measurement;
			this.threshold = threshold;
			this.pathClassBelow = pathClassBelow == PathClass.NULL_CLASS ? null : pathClassBelow;
			this.pathClassEquals = pathClassEquals == PathClass.NULL_CLASS ? null : pathClassEquals;
			this.pathClassAbove = pathClassAbove == PathClass.NULL_CLASS ? null : pathClassAbove;
		}
		
		/**
		 * Get the name of the measurement used for classification.
		 * @return
		 */
		public String getMeasurement() {
			return measurement;
		}

		String getAltMeasurement() {
			if (!altMeasurementInitialized) {
				altMeasurement = swapLegacyIntensityMeasurementName(measurement);
				altMeasurementInitialized = true;
			}
			return altMeasurement;
		}

		double getThreshold() {
			return threshold;
		}

		PathClass getPathClassBelow() {
			return pathClassBelow;
		}

		PathClass getPathClassEquals() {
			return pathClassEquals;
		}

		PathClass getPathClassAbove() {
			return pathClassAbove;
		}

		PathClass classifyValue(double val) {
			if (Double.isNaN(val))
				return null;
			if (val > threshold)
				return pathClassAbove;
			if (val < threshold)
				return pathClassBelow;
			if (val == threshold)
				return pathClassEquals;
			return null;
		}

		@Override
		public PathClass apply(PathObject pathObject) {
			double val = getMeasurementWithLegacyFallback(pathObject.getMeasurementList(), measurement, getAltMeasurement());
			return classifyValue(val);
		}
	}


//	static class ResetClassifier<T> extends AbstractObjectClassifier<T> {
//
//		protected ResetClassifier(PathObjectFilter filter) {
//			super(filter);
//		}
//
//		@Override
//		public Collection<PathClass> getPathClasses() {
//			return Collections.emptyList();
//		}
//
//		@Override
//		public int classifyObjects(ImageData<T> imageData, Collection<? extends PathObject> pathObjects) {
//			int n = 0;
//			for (var pathObject : pathObjects) {
//				if (pathObject.getPathClass() != null) {
//					pathObject.setPathClass(null);
//					n++;
//				}
//			}
//			return n++;
//		}
//		
//	}

}