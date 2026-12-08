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

package qupath.lib.analysis;

import org.locationtech.jts.algorithm.distance.DistanceToPoint;
import org.locationtech.jts.algorithm.distance.PointPairDistance;
import org.locationtech.jts.algorithm.locate.IndexedPointInAreaLocator;
import org.locationtech.jts.algorithm.locate.PointOnGeometryLocator;
import org.locationtech.jts.algorithm.locate.SimplePointInAreaLocator;
import org.locationtech.jts.geom.Coordinate;
import org.locationtech.jts.geom.Envelope;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.Lineal;
import org.locationtech.jts.geom.Location;
import org.locationtech.jts.geom.Polygonal;
import org.locationtech.jts.geom.PrecisionModel;
import org.locationtech.jts.geom.Puntal;
import org.locationtech.jts.geom.util.AffineTransformation;
import org.locationtech.jts.geom.util.GeometryCombiner;
import org.locationtech.jts.index.strtree.ItemBoundable;
import org.locationtech.jts.index.strtree.ItemDistance;
import org.locationtech.jts.index.strtree.STRtree;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.images.ImageData;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.classes.PathClassTools;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.interfaces.ROI;
import qupath.lib.rust.RustDistanceBridge;

import java.util.ArrayList;
import java.util.Collection;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.stream.Collectors;
import java.util.stream.IntStream;

/**
 * Static methods for calculating distances between objects.
 * 
 * @author Pete Bankhead
 */
public class DistanceTools {
	
	private static final Logger logger = LoggerFactory.getLogger(DistanceTools.class);
	
	/**
	 * Compute the distance for all detection object centroids to the closest annotation with each valid, not-ignored classification and add 
	 * the result to the detection measurement list.
	 * @param imageData
	 * @param splitClassNames if true, split the classification name. For example, if an image contains classifications for both "CD3: CD4" and "CD3: CD8",
	 *                        distances will be calculated for all components (e.g. "CD3", "CD4" and "CD8").
	 * @see DistanceTools#detectionToAnnotationDistances(ImageData, boolean, boolean)
	 */
	public static void detectionToAnnotationDistances(ImageData<?> imageData, boolean splitClassNames) {
		detectionToAnnotationDistances(imageData, splitClassNames, false);
	}
	
	/**
	 * Compute the signed distance for all detection object centroids to the closest annotation with each valid, not-ignored classification and add 
	 * the result to the detection measurement list.
	 * @param imageData
	 * @param splitClassNames if true, split the classification name. For example, if an image contains classifications for both "CD3: CD4" and "CD3: CD8",
	 *                        distances will be calculated for all components (e.g. "CD3", "CD4" and "CD8").
	 * @see DistanceTools#detectionToAnnotationDistances(ImageData, boolean, boolean)
	 * @since v0.4.0
	 */
	public static void detectionToAnnotationDistancesSigned(ImageData<?> imageData, boolean splitClassNames) {
		detectionToAnnotationDistances(imageData, splitClassNames, true);
	}

	/**
	 * Compute the distance for all detection object centroids to the closest annotation with each valid, not-ignored classification and add 
	 * the result to the detection measurement list.
	 * @param imageData
	 * @param splitClassNames if true, split the classification name. For example, if an image contains classifications for both "CD3: CD4" and "CD3: CD8",
	 *                        distances will be calculated for all components (e.g. "CD3", "CD4" and "CD8").
	 * @param signedDistances optionally calculate signed distances, i.e. negative values for source centroids that occur inside target objects representing the distance to the target object boundary
	 * @since v0.4.0
	 */
	public static void detectionToAnnotationDistances(ImageData<?> imageData, boolean splitClassNames, boolean signedDistances) {
		var server = imageData.getServer();
		var hierarchy = imageData.getHierarchy();
		var annotations = hierarchy.getAnnotationObjects();
		var detections = hierarchy.getCellObjects();
		if (detections.isEmpty())
			detections = hierarchy.getDetectionObjects();
		
		// TODO: Support TMA cores
		if (hierarchy.getTMAGrid() != null)
			logger.warn("Detection to annotation distances command currently ignores TMA grid information!");
		
		var pathClasses = annotations.stream()
				.map(p -> p.getPathClass())
				.filter(p -> p != null && p.isValid() && !PathClassTools.isIgnoredClass(p))
				.collect(Collectors.toSet());
		
		var cal = server.getPixelCalibration();
		String distanceString = signedDistances ? "Signed distance" : "Distance";
		String xUnit = cal.getPixelWidthUnit();
		String yUnit = cal.getPixelHeightUnit();
		double pixelWidth = cal.getPixelWidth().doubleValue();
		double pixelHeight = cal.getPixelHeight().doubleValue();
		if (!xUnit.equals(yUnit))
			throw new IllegalArgumentException("Pixel width & height units do not match! Width " + xUnit + ", height " + yUnit);
		String unit = xUnit;
		
		Set<String> computedSplitNames = splitClassNames ? new HashSet<>() : null;
		for (PathClass pathClass : pathClasses) {
			if (splitClassNames) {
				var names = PathClassTools.splitNames(pathClass);
				for (var name : names) {
					if (!computedSplitNames.add(name))
						continue;
					logger.debug("Computing distances for {}", pathClass);
					var filteredAnnotations = annotations.stream().filter(a -> PathClassTools.containsName(a.getPathClass(), name)).toList();
					if (!filteredAnnotations.isEmpty()) {
						String measurementName = distanceString + " to annotation with " + name + " " + unit;
						centroidToBoundsDistance2D(detections, filteredAnnotations, pixelWidth, pixelHeight, measurementName, signedDistances);
					}
				}
			} else {
				logger.debug("Computing distances for {}", pathClass);
				var filteredAnnotations = annotations.stream().filter(a -> a.getPathClass() == pathClass).toList();
				if (!filteredAnnotations.isEmpty()) {
					String name = distanceString + " to annotation " + pathClass + " " + unit;
					centroidToBoundsDistance2D(detections, filteredAnnotations, pixelWidth, pixelHeight, name, signedDistances);
				}
			}
		}
		hierarchy.fireObjectMeasurementsChangedEvent(DistanceTools.class, detections);
	}
	
	/**
	 * Compute the distance for all detection object centroids to the closest annotation with each valid, not-ignored classification and add 
	 * the result to the detection measurement list.
	 * @param imageData
	 * @param splitClassNames if true, split the classification name. For example, if an image contains classifications for both "CD3: CD4" and "CD3: CD8",
	 *                        distances will be calculated for all components (e.g. "CD3", "CD4" and "CD8").
	 */
	public static void detectionCentroidDistances(ImageData<?> imageData, boolean splitClassNames) {
		var server = imageData.getServer();
		var hierarchy = imageData.getHierarchy();
		var detections = hierarchy.getCellObjects();
		if (detections.isEmpty())
			detections = hierarchy.getDetectionObjects();
		
		// TODO: Support TMA cores
		if (hierarchy.getTMAGrid() != null)
			logger.warn("Detection centroid distances command currently ignores TMA grid information!");
		
		var pathClasses = detections.stream()
				.map(p -> p.getPathClass())
				.filter(p -> p != null && p.isValid() && !PathClassTools.isIgnoredClass(p))
				.collect(Collectors.toSet());
		
		var cal = server.getPixelCalibration();
		String xUnit = cal.getPixelWidthUnit();
		String yUnit = cal.getPixelHeightUnit();
		double pixelWidth = cal.getPixelWidth().doubleValue();
		double pixelHeight = cal.getPixelHeight().doubleValue();
		if (!xUnit.equals(yUnit))
			throw new IllegalArgumentException("Pixel width & height units do not match! Width " + xUnit + ", height " + yUnit);
		String unit = xUnit;
		
		Set<String> computedSplitNames = splitClassNames ? new HashSet<>() : null;
		for (PathClass pathClass : pathClasses) {
			if (splitClassNames) {
				var names = PathClassTools.splitNames(pathClass);
				for (var name : names) {
					if (!computedSplitNames.add(name))
						continue;
					logger.debug("Computing distances for {}", pathClass);
					var filteredDetections = detections.stream().filter(a -> PathClassTools.containsName(a.getPathClass(), name)).toList();
					if (!filteredDetections.isEmpty()) {
						String measurementName = "Distance to detection with " + name + " " + unit;
						centroidToCentroidDistance2D(detections, filteredDetections, pixelWidth, pixelHeight, measurementName);
					}
				}
			} else {
				logger.debug("Computing distances for {}", pathClass);
				var filteredDetections = detections.stream().filter(a -> a.getPathClass() == pathClass).toList();
				if (!filteredDetections.isEmpty()) {
					String name = "Distance to detection " + pathClass + " " + unit;
					centroidToCentroidDistance2D(detections, filteredDetections, pixelWidth, pixelHeight, name);
				}
			}
		}
		hierarchy.fireObjectMeasurementsChangedEvent(DistanceTools.class, detections);
	}
	
	/**
	 * Calculate the distance between source object centroids and the boundary of specified target objects, adding the result to the measurement list of the source objects.
	 * Calculations are all made in 2D; distances will not be calculated between objects occurring on different z-planes of at different timepoints.
	 * 
	 * @param sourceObjects source objects; measurements will be added based on centroid distances
	 * @param targetObjects target objects; no measurements will be added
	 * @param pixelWidth pixel width to use in Geometry conversion (use 1 for pixel units)
	 * @param pixelHeight pixel height to use in Geometry conversion (use 1 for pixel units)
	 * @param measurementName the name of the measurement to add to the measurement list
	 */
	public static void centroidToBoundsDistance2D(Collection<PathObject> sourceObjects, Collection<PathObject> targetObjects, double pixelWidth, double pixelHeight, String measurementName) {		
		centroidToBoundsDistance2D(sourceObjects, targetObjects, pixelWidth, pixelHeight, measurementName, false);
	}
	
	
	/**
	 * Calculate the (optionally signed) distance between source object centroids and the boundary of specified target objects, adding the result to the measurement list of the source objects.
	 * Calculations are all made in 2D; distances will not be calculated between objects occurring on different z-planes of at different timepoints.
	 * 
	 * @param sourceObjects source objects; measurements will be added based on centroid distances
	 * @param targetObjects target objects; no measurements will be added
	 * @param pixelWidth pixel width to use in Geometry conversion (use 1 for pixel units)
	 * @param pixelHeight pixel height to use in Geometry conversion (use 1 for pixel units)
	 * @param measurementName the name of the measurement to add to the measurement list
	 * @param signedDistances optionally calculate signed distances, i.e. negative values for source centroids that occur inside target objects representing the distance to the target object boundary
	 * @since v0.4.0
	 */
	public static void centroidToBoundsDistance2D(Collection<PathObject> sourceObjects, Collection<PathObject> targetObjects, double pixelWidth, double pixelHeight, String measurementName, boolean signedDistances) {
		centroidToObjectsDistance2D(sourceObjects, targetObjects, pixelWidth, pixelHeight, measurementName, signedDistances, DistanceType.CENTROID_TO_BOUNDS, true);
	}

	/**
	 * Pure-Java JTS reference implementation (package-private for exact-parity unit tests).
	 */
	static void centroidToBoundsDistance2DJava(Collection<PathObject> sourceObjects, Collection<PathObject> targetObjects, double pixelWidth, double pixelHeight, String measurementName, boolean signedDistances) {
		centroidToObjectsDistance2D(sourceObjects, targetObjects, pixelWidth, pixelHeight, measurementName, signedDistances, DistanceType.CENTROID_TO_BOUNDS, false);
	}

	/**
	 * Pure-Java JTS reference implementation (package-private for exact-parity unit tests).
	 */
	static void centroidToCentroidDistance2DJava(Collection<PathObject> sourceObjects, Collection<PathObject> targetObjects, double pixelWidth, double pixelHeight, String measurementName) {
		centroidToObjectsDistance2D(sourceObjects, targetObjects, pixelWidth, pixelHeight, measurementName, false, DistanceType.CENTROID_TO_CENTROID, false);
	}

	/**
	 * Define the distance type.
	 * This is used to avoid needing to pre-compute centroids, risking inconsistency.
	 * See https://github.com/qupath/qupath/issues/1249
	 * @since v0.5.0
	 */
	private enum DistanceType {
		CENTROID_TO_CENTROID,
		CENTROID_TO_BOUNDS
	}

	private static long planeKey(int z, int t) {
		return (((long) z) << 32) | (t & 0xFFFFFFFFL);
	}

	private static boolean tryRustCentroidToCentroid2D(
			Collection<PathObject> sourceObjects,
			Collection<PathObject> targetObjects,
			double pixelWidth,
			double pixelHeight,
			String measurementName,
			boolean preferNucleusForCentroids) {
		if (!RustDistanceBridge.isNearestPointsAvailable())
			return false;
		if (sourceObjects.isEmpty() || targetObjects.isEmpty())
			return true;

		Set<PathObject> targetSet = targetObjects instanceof Set<PathObject> s ? s : new HashSet<>(targetObjects);
		PrecisionModel precisionModel = GeometryTools.getDefaultFactory().getPrecisionModel();

		Map<Long, List<PathObject>> targetsByPlane = new HashMap<>();
		for (PathObject tObj : targetObjects) {
			ROI roi = PathObjectTools.getROI(tObj, preferNucleusForCentroids);
			if (roi == null || roi.isEmpty())
				continue;
			targetsByPlane.computeIfAbsent(planeKey(roi.getZ(), roi.getT()), k -> new ArrayList<>()).add(tObj);
		}
		if (targetsByPlane.isEmpty())
			return true;

		Map<Long, List<PathObject>> sourcesByPlane = new HashMap<>();
		for (PathObject sObj : sourceObjects) {
			ROI roi = PathObjectTools.getROI(sObj, preferNucleusForCentroids);
			if (roi == null)
				continue;
			long key = planeKey(roi.getZ(), roi.getT());
			if (targetsByPlane.containsKey(key)) {
				sourcesByPlane.computeIfAbsent(key, k -> new ArrayList<>()).add(sObj);
			}
		}

		for (var entry : sourcesByPlane.entrySet()) {
			List<PathObject> planeSources = entry.getValue();
			List<PathObject> planeTargets = targetsByPlane.get(entry.getKey());
			if (planeTargets == null || planeTargets.isEmpty())
				continue;

			double[] targetXY = new double[planeTargets.size() * 2];
			int nValidTargets = 0;
			for (PathObject tObj : planeTargets) {
				ROI r = PathObjectTools.getROI(tObj, preferNucleusForCentroids);
				double cx = r.getCentroidX();
				double cy = r.getCentroidY();
				if (!Double.isFinite(cx) || !Double.isFinite(cy))
					continue;
				targetXY[nValidTargets * 2] = precisionModel.makePrecise(cx * pixelWidth);
				targetXY[nValidTargets * 2 + 1] = precisionModel.makePrecise(cy * pixelHeight);
				nValidTargets++;
			}
			if (nValidTargets == 0)
				continue;
			if (nValidTargets < planeTargets.size()) {
				targetXY = java.util.Arrays.copyOf(targetXY, nValidTargets * 2);
			}

			List<PathObject> sameTargets = new ArrayList<>();
			List<PathObject> querySources = new ArrayList<>(planeSources.size());
			for (PathObject sObj : planeSources) {
				if (targetSet.contains(sObj)) {
					sameTargets.add(sObj);
				} else {
					querySources.add(sObj);
				}
			}

			if (!querySources.isEmpty()) {
				int nQueries = querySources.size();
				double[] queryXY = new double[nQueries * 2];
				for (int i = 0; i < nQueries; i++) {
					ROI r = PathObjectTools.getROI(querySources.get(i), preferNucleusForCentroids);
					queryXY[i * 2] = precisionModel.makePrecise(r.getCentroidX() * pixelWidth);
					queryXY[i * 2 + 1] = precisionModel.makePrecise(r.getCentroidY() * pixelHeight);
				}
				double[] dists = RustDistanceBridge.distanceNearestPoints2D(queryXY, targetXY, 1.0, 1.0, false);
				if (dists == null || dists.length != nQueries)
					return false;
				IntStream.range(0, nQueries).parallel().forEach(i -> {
					try (var ml = querySources.get(i).getMeasurementList()) {
						ml.put(measurementName, dists[i]);
					}
				});
			}

			if (!sameTargets.isEmpty()) {
				sameTargets.parallelStream().forEach(p -> {
					try (var ml = p.getMeasurementList()) {
						ml.put(measurementName, 0.0);
					}
				});
			}
		}
		return true;
	}

	private static void centroidToObjectsDistance2D(Collection<PathObject> sourceObjects, Collection<PathObject> targetObjects, double pixelWidth, double pixelHeight, String measurementName, boolean signedDistances, DistanceType distanceType, boolean useRust) {
		// Use the nucleus ROI, if available, for all centroids (source and target)
		boolean preferNucleusForCentroids = true;
		// Use the nucleus ROI, if available, for targets where we aren't looking for the centroid
		boolean preferNucleusForNonCentroidTargets = false;

		if (sourceObjects.isEmpty() || targetObjects.isEmpty())
			return;

		// Fast path: Rust R*-tree parallel nearest-neighbor centroid-to-centroid distances
		if (useRust && distanceType == DistanceType.CENTROID_TO_CENTROID
				&& tryRustCentroidToCentroid2D(sourceObjects, targetObjects, pixelWidth, pixelHeight, measurementName, preferNucleusForCentroids)) {
			return;
		}

		// We can optimize centroid tests slightly by using a set if we have many targets, since we'll frequently test 'contains'
		if (distanceType == DistanceType.CENTROID_TO_CENTROID && targetObjects.size() > 50 && !(targetObjects instanceof Set)) {
			targetObjects = new HashSet<>(targetObjects);
		}

		var timePoints = new TreeSet<Integer>();
		var zSlices = new TreeSet<Integer>();
		for (var temp : sourceObjects) {
			timePoints.add(temp.getROI().getT());
			zSlices.add(temp.getROI().getZ());
		}
		
		var transform = pixelWidth == 1 && pixelHeight == 1 ? null : AffineTransformation.scaleInstance(pixelWidth, pixelHeight);
//		var builder = new GeometryTools.GeometryConverter.Builder()
//				.pixelSize(pixelWidth, pixelHeight);
////		
//		var converter = builder.build();

		for (int t : timePoints) {
			for (int z : zSlices) {
				
				PrecisionModel precision = null;
				
				List<Geometry> areaGeometries = new ArrayList<>();
				List<Geometry> lineGeometries = new ArrayList<>();
				List<Geometry> pointGeometries = new ArrayList<>();
				for (var annotation : targetObjects) {
					var roi = annotation.getROI();
					if (roi != null && roi.getZ() == z && roi.getT() == t) {
						Geometry geom;

						// Convert to centroid if required
						if (distanceType == DistanceType.CENTROID_TO_CENTROID) {
							 geom = PathObjectTools.getROI(annotation, preferNucleusForCentroids).getGeometry();
							 geom = geom.getCentroid();
						} else {
							 geom = PathObjectTools.getROI(annotation, preferNucleusForNonCentroidTargets).getGeometry();
						}

						if (transform != null) {
							geom = transform.transform(geom);
							if (precision == null)
								precision = geom.getPrecisionModel();
						}
//						var geom = converter.roiToGeometry(annotation.getROI());
						if (geom instanceof Puntal)
							pointGeometries.add(geom);
						else if (geom instanceof Lineal)
							lineGeometries.add(geom);
						else if (geom instanceof Polygonal)
							areaGeometries.add(geom);
						else {
							for (int i = 0; i < geom.getNumGeometries(); i++) {
								var geom2 = geom.getGeometryN(i);
								if (geom2 instanceof Puntal)
									pointGeometries.add(geom2);
								else if (geom2 instanceof Lineal)
									lineGeometries.add(geom2);
								else if (geom2 instanceof Polygonal)
									areaGeometries.add(geom2);
								else
									logger.warn("Unexpected nested Geometry collection, some Geometries may be ignored");
							}
						}
					}
				}
		
				if (areaGeometries.isEmpty() && pointGeometries.isEmpty() && lineGeometries.isEmpty())
					continue;
				
				var precisionModel = precision == null ? GeometryTools.getDefaultFactory().getPrecisionModel() : precision;

				// Fast path: Rust R*-tree segment & Y-slab signed/unsigned distances for polygonal annotations
				if (useRust && distanceType == DistanceType.CENTROID_TO_BOUNDS
						&& !areaGeometries.isEmpty() && lineGeometries.isEmpty() && pointGeometries.isEmpty()
						&& RustDistanceBridge.isDistanceToSegmentsAvailable()) {
					List<PathObject> planeSources = new ArrayList<>();
					for (PathObject p : sourceObjects) {
						var roi = PathObjectTools.getROI(p, preferNucleusForCentroids);
						if (roi != null && roi.getZ() == z && roi.getT() == t)
							planeSources.add(p);
					}
					if (!planeSources.isEmpty()) {
						var packed = RustDistanceBridge.packPolygonalGeometries(areaGeometries);
						if (packed != null) {
							int nQueries = planeSources.size();
							double[] queryXY = new double[nQueries * 2];
							for (int i = 0; i < nQueries; i++) {
								var roi = PathObjectTools.getROI(planeSources.get(i), preferNucleusForCentroids);
								queryXY[i * 2] = precisionModel.makePrecise(roi.getCentroidX() * pixelWidth);
								queryXY[i * 2 + 1] = precisionModel.makePrecise(roi.getCentroidY() * pixelHeight);
							}
							// areaGeometries are already scaled by transform (pixelWidth, pixelHeight)
							double[] dists = RustDistanceBridge.distanceToSegments2D(queryXY, packed, 1.0, 1.0, signedDistances);
							if (dists != null && dists.length == nQueries) {
								IntStream.range(0, nQueries).parallel().forEach(i -> {
									try (var ml = planeSources.get(i).getMeasurementList()) {
										ml.put(measurementName, dists[i]);
									}
								});
								continue;
							}
						}
					} else {
						continue;
					}
				}

				// Fast path: Rust R*-tree nearest-point distances for point-only annotation targets
				if (useRust && distanceType == DistanceType.CENTROID_TO_BOUNDS
						&& !pointGeometries.isEmpty() && areaGeometries.isEmpty() && lineGeometries.isEmpty()
						&& RustDistanceBridge.isNearestPointsAvailable()) {
					List<PathObject> planeSources = new ArrayList<>();
					for (PathObject p : sourceObjects) {
						var roi = PathObjectTools.getROI(p, preferNucleusForCentroids);
						if (roi != null && roi.getZ() == z && roi.getT() == t)
							planeSources.add(p);
					}
					if (!planeSources.isEmpty()) {
						List<Coordinate> pts = new ArrayList<>();
						for (var geom : pointGeometries) {
							for (var coord : geom.getCoordinates()) {
								precisionModel.makePrecise(coord);
								pts.add(coord);
							}
						}
						if (!pts.isEmpty()) {
							double[] targetXY = new double[pts.size() * 2];
							for (int i = 0; i < pts.size(); i++) {
								Coordinate c = pts.get(i);
								targetXY[i * 2] = c.x;
								targetXY[i * 2 + 1] = c.y;
							}
							int nQueries = planeSources.size();
							double[] queryXY = new double[nQueries * 2];
							for (int i = 0; i < nQueries; i++) {
								var roi = PathObjectTools.getROI(planeSources.get(i), preferNucleusForCentroids);
								queryXY[i * 2] = precisionModel.makePrecise(roi.getCentroidX() * pixelWidth);
								queryXY[i * 2 + 1] = precisionModel.makePrecise(roi.getCentroidY() * pixelHeight);
							}
							double[] dists = RustDistanceBridge.distanceNearestPoints2D(queryXY, targetXY, 1.0, 1.0, false);
							if (dists != null && dists.length == nQueries) {
								IntStream.range(0, nQueries).parallel().forEach(i -> {
									try (var ml = planeSources.get(i).getMeasurementList()) {
										ml.put(measurementName, dists[i]);
									}
								});
								continue;
							}
						}
					} else {
						continue;
					}
				}
				
				List<Coordinate> pointCoords = new ArrayList<>();
				
				Geometry temp = null;
				if (!areaGeometries.isEmpty())
					temp = areaGeometries.size() == 1 ? areaGeometries.get(0) : GeometryCombiner.combine(areaGeometries);
				Geometry shapeGeometry = temp;
				
				temp = null;
				if (!lineGeometries.isEmpty())
					temp = lineGeometries.size() == 1 ? lineGeometries.get(0) : GeometryCombiner.combine(lineGeometries);
				Geometry lineGeometry = temp;
				
				// Identify points, and create an STRtree to find nearest neighbors more quickly if there are a lot of them
				if (!pointGeometries.isEmpty()) {
					for (var geom : pointGeometries) {
						for (var coord : geom.getCoordinates()) {
							precisionModel.makePrecise(coord);
							pointCoords.add(coord);
						}
					}
				}
				STRtree pointTree = pointCoords != null && pointCoords.size() > 1000 ? createCoordinateCache(pointCoords) : null;
				CoordinateDistance coordinateDistance = new CoordinateDistance();
				
				int zi = z;
				int ti = t;
				
				
				var locator = shapeGeometry == null ? null : new IndexedPointInAreaLocator(shapeGeometry);
				// See https://github.com/locationtech/jts/issues/571
				if (locator != null)
					locator.locate(new Coordinate(0, 0));

				var finalTargets = targetObjects;

				sourceObjects.parallelStream().forEach(p -> {
					var roi = PathObjectTools.getROI(p, preferNucleusForCentroids);
					if (roi.getZ() != zi || roi.getT() != ti)
						return;

					double distance;
					if (distanceType == DistanceType.CENTROID_TO_CENTROID && finalTargets.contains(p)) {
						// If we are getting distances between centroids, then we know it's zero if the centroids are the same
						distance = 0.0;
					} else {
						// Find the distance to the closest point, line or shape
						Coordinate coord = new Coordinate(roi.getCentroidX() * pixelWidth, roi.getCentroidY() * pixelHeight);
						precisionModel.makePrecise(coord);

						double pointDistance = pointCoords == null ? Double.POSITIVE_INFINITY : computeCoordinateDistance(coord, pointCoords, pointTree, coordinateDistance);
						double lineDistance = lineGeometry == null ? Double.POSITIVE_INFINITY : computeDistance(coord, lineGeometry, null, false);
						double shapeDistance = shapeGeometry == null ? Double.POSITIVE_INFINITY : computeDistance(coord, shapeGeometry, locator, signedDistances);
						distance = Math.min(lineDistance, Math.min(pointDistance, shapeDistance));
					}

					try (var ml = p.getMeasurementList()) {
						ml.put(measurementName, distance);
					}
				});
			}
		}
	}
	
	
	/**
	 * Calculate the distance between source object centroids and the centroid of specified target objects, adding the result to the measurement list of the source objects.
	 * Calculations are all made in 2D; distances will not be calculated between objects occurring on different z-planes of at different timepoints.
	 * 
	 * @param sourceObjects source objects; measurements will be added based on centroid distances
	 * @param targetObjects target objects; no measurements will be added
	 * @param pixelWidth pixel width to use in Geometry conversion (use 1 for pixel units)
	 * @param pixelHeight pixel height to use in Geometry conversion (use 1 for pixel units)
	 * @param measurementName the name of the measurement to add to the measurement list
	 */
	public static void centroidToCentroidDistance2D(Collection<PathObject> sourceObjects, Collection<PathObject> targetObjects, double pixelWidth, double pixelHeight, String measurementName) {
		centroidToObjectsDistance2D(sourceObjects, targetObjects, pixelWidth, pixelHeight, measurementName, false, DistanceType.CENTROID_TO_CENTROID, true);
	}
	
	
	/**
	 * Compute the shortest distance from a coordinate to one of a collection of target coordinates.
	 * @param coord
	 * @param targets
	 * @return
	 */
	public static double computeCoordinateDistance(Coordinate coord, Collection<Coordinate> targets) {
		double d = Double.POSITIVE_INFINITY;
		for (var target : targets)
			d = Math.min(d, coord.distance(target));
		return d;
	}
	
	/**
	 * Compute the distance to the nearest coordinate stored within an {@link STRtree}.
	 * This assumes that all items in the tree are coordinates (and nothing else!).
	 * @param coord the query coordinate
	 * @param tree the {@link STRtree} containing existing coordinates
	 * @return distance to the closest coordinate found in tree, or Double.POSITIVE_INFINITY is no coordinate is found
	 * 
	 * @see #createCoordinateCache(Collection)
	 */
	public static double computeCoordinateDistance(Coordinate coord, STRtree tree) {
		return computeCoordinateDistance(coord, tree, new CoordinateDistance());
	}
	
	/**
	 * Create an {@link STRtree} to enable nearest neighbor searching for a collection of coordinates.
	 * @param coords the coordinates to insert into the tree
	 * @return the tree
	 */
	public static STRtree createCoordinateCache(Collection<Coordinate> coords) {
		var tree = new STRtree();
		for (var c : coords) {
			tree.insert(new Envelope(c), c);							
		}
		return tree;
	}

	
	private static double computeCoordinateDistance(Coordinate coord, STRtree tree, ItemDistance distance) {
		if (tree.isEmpty())
			return Double.POSITIVE_INFINITY;
		var env = new Envelope(coord);
		var nearest = (Coordinate)tree.nearestNeighbour(env, coord, new CoordinateDistance());
		return nearest == null ? Double.POSITIVE_INFINITY : coord.distance(nearest);
	}
	
	private static double computeCoordinateDistance(Coordinate coord, Collection<Coordinate> targets, STRtree tree, ItemDistance distance) {
		if (tree != null) {
			return computeCoordinateDistance(coord, tree, distance);
		}
		double d = Double.POSITIVE_INFINITY;
		for (var target : targets)
			d = Math.min(d, coord.distance(target));
		return d;
	}
	
	private static class CoordinateDistance implements ItemDistance {

		@Override
		public double distance(ItemBoundable item1, ItemBoundable item2) {
			var o1 = (Coordinate)item1.getItem();
			var o2 = (Coordinate)item2.getItem();
			return o1.distance(o2);
		}
		
	}
	
	/**
	 * Compute the (unsigned) shortest distance from a coordinate to a target geometry, or zero if the coordinate occurs 
	 * within
	 * 
	 * @param coord the coordinate
	 * @param geometry the target geometry
	 * @param locator a locator created for the target Geometry or null; if available, computations may be faster
	 * @return
	 * @see DistanceTools#computeDistance(Coordinate, Geometry, PointOnGeometryLocator, boolean)
	 */
	public static double computeDistance(Coordinate coord, Geometry geometry, PointOnGeometryLocator locator) {
		return computeDistance(coord, geometry, locator, false);
	}
	
	/**
	 * Compute the shortest distance from a coordinate to a target geometry.
	 * This is primarily intended for computing distances for exterior coordinates, however a signed distance can 
	 * optionally be returned for interior coordinates.
	 * 
	 * @param coord the coordinate
	 * @param geometry the target geometry
	 * @param locator a locator created for the target Geometry or null; if available, computations may be faster
	 * @param signedDistance if false, return 0 for coordinates occurring inside areas;
	 *                       if true, return a negative value representing the distance to the boundary of the area
	 *                       
	 * @return
	 * @since v0.4.0
	 */
	public static double computeDistance(Coordinate coord, Geometry geometry, PointOnGeometryLocator locator, boolean signedDistance) {
		if (locator == null) {
			PointPairDistance dist = new PointPairDistance();
			DistanceToPoint.computeDistance(geometry, coord, dist);
			double distance = dist.getDistance();
			if (signedDistance && distance != 0.0 && SimplePointInAreaLocator.isContained(coord, geometry)) {
				return -distance;
			} else
				return distance;
		}
		int location = locator.locate(coord);
		double distance = 0;
		if (location == Location.EXTERIOR) {
			PointPairDistance dist = new PointPairDistance();
			DistanceToPoint.computeDistance(geometry, coord, dist);
			distance = dist.getDistance();
		} else if (signedDistance && location == Location.INTERIOR) {
			PointPairDistance dist = new PointPairDistance();
			DistanceToPoint.computeDistance(geometry, coord, dist);
			distance = -dist.getDistance();
		}
		return distance;
	}

}