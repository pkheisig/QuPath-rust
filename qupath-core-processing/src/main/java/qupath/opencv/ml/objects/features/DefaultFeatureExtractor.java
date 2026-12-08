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
import qupath.lib.objects.PathObject;

import java.nio.FloatBuffer;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.List;

/**
 * {@link FeatureExtractor} that takes features from the existing {@link MeasurementList} of each object.
 * 
 * @author Pete Bankhead
 * @param <T> 
 *
 */
class DefaultFeatureExtractor<T> implements FeatureExtractor<T> {
	
	private List<String> measurements = new ArrayList<>();
	private transient volatile String[] cachedAltMeasurements;
	
	DefaultFeatureExtractor(final Collection<String> measurements) {
		this.measurements.addAll(measurements);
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
		String[] names = measurements.toArray(String[]::new);
		String[] alts = getAltMeasurements();
		for (var pathObject : pathObjects) {
			var measurementList = pathObject.getMeasurementList();
			for (int i = 0; i < n; i++) {
				double value = ObjectClassifiers.getMeasurementWithLegacyFallback(measurementList, names[i], alts[i]);
				buffer.put((float)value);
			}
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
		String[] alts = getAltMeasurements();
		int n = measurements.size();
		for (int i = 0; i < n; i++) {
			var name = measurements.get(i);
			if (ObjectClassifiers.resolveMeasurementName(ml, name, alts[i]) == null) {
				if (missing == null)
					missing = new ArrayList<>();
				missing.add(name);
			}
		}
		return missing == null ? Collections.emptyList() : missing;
	}
	
}