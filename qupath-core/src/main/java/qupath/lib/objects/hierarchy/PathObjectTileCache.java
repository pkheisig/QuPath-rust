/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2014 - 2016 The Queen's University of Belfast, Northern Ireland
 * Contact: IP Management (ipmanagement@qub.ac.uk)
 * Copyright (C) 2018 - 2025 QuPath developers, The University of Edinburgh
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
  * 
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
*/

package qupath.lib.objects.hierarchy;

import org.locationtech.jts.algorithm.locate.SimplePointInAreaLocator;
import org.locationtech.jts.geom.Coordinate;
import org.locationtech.jts.geom.Envelope;
import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.geom.Location;
import org.locationtech.jts.index.SpatialIndex;
import org.locationtech.jts.index.quadtree.Quadtree;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.TemporaryObject;
import qupath.lib.objects.hierarchy.events.PathObjectHierarchyEvent;
import qupath.lib.objects.hierarchy.events.PathObjectHierarchyEvent.HierarchyEventType;
import qupath.lib.objects.hierarchy.events.PathObjectHierarchyListener;
import qupath.lib.regions.ImageRegion;
import qupath.lib.roi.interfaces.ROI;

import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Objects;
import java.util.WeakHashMap;
import java.util.concurrent.locks.Lock;
import java.util.concurrent.locks.ReentrantReadWriteLock;

/**
 * A tile cache that keeps a reference to a collection of PathObjects as flat lists.
 * It endeavors to keep itself synchronized with a PathObjectHierarchy,
 * responding to its change events.
 * <p>
 * In practice, the cache itself is constructed lazily whenever a request is made 
 * through getObjectsForRegion, to avoid rebuilding it too often when the hierarchy
 * is changing a lot.
 * 
 * @author Pete Bankhead
 *
 */
class PathObjectTileCache implements PathObjectHierarchyListener {
	
	private static final Logger logger = LoggerFactory.getLogger(PathObjectTileCache.class);
	
	/**
	 * Largest positive envelope, used when all objects are requested.
	 */
	private static final Envelope MAX_ENVELOPE = new Envelope(-Double.MAX_VALUE, Double.MAX_VALUE, -Double.MAX_VALUE, Double.MAX_VALUE);
	
	/**
	 * Store a spatial index according to the class of PathObject.
	 */
	private final Map<Class<? extends PathObject>, SpatialIndex> map = new HashMap<>();
	
	/**
	 * Map to cache Geometries, specifically for annotations.
	 */
	private static final Map<ROI, Geometry> geometryMap = Collections.synchronizedMap(new WeakHashMap<>());

	/**
	 * Map to cache helper classes to determine the relationship between ROIs.
	 * This is important when relationships are expensive (e.g. for complex geometries).
	 */
	private static final Map<ROI, RoiRelate> relateMap = Collections.synchronizedMap(new WeakHashMap<>());

	private final PathObjectHierarchy hierarchy;
	private volatile boolean isActive = false;

	// Off-heap Rust R*-tree spatial index (replaces JTS Quadtree when RustCore is available)
	private static final java.lang.ref.Cleaner RUST_CLEANER = java.lang.ref.Cleaner.create();
	private static final class RustTreeHolder {
		final long handle;
		final PathObject[] objects;
		final Map<Integer, PathObject> sparseObjects;
		final boolean isStoreHandle;
		final Object keepAlive;
		private final java.lang.ref.Cleaner.Cleanable cleanable;
		RustTreeHolder(long handle, PathObject[] objects) {
			this.handle = handle;
			this.objects = objects;
			this.sparseObjects = null;
			this.isStoreHandle = false;
			this.keepAlive = null;
			long h = handle;
			this.cleanable = RUST_CLEANER.register(this, () -> qupath.lib.rust.RustCore.spatialFree(h));
		}
		RustTreeHolder(Object keepAlive, long storeHandle, PathObject[] objects) {
			this.handle = storeHandle;
			this.objects = objects;
			this.sparseObjects = null;
			this.isStoreHandle = true;
			this.keepAlive = keepAlive;
			this.cleanable = null;
		}
		RustTreeHolder(Object keepAlive, long storeHandle, Map<Integer, PathObject> sparseObjects) {
			this.handle = storeHandle;
			this.objects = null;
			this.sparseObjects = sparseObjects;
			this.isStoreHandle = true;
			this.keepAlive = keepAlive;
			this.cleanable = null;
		}
		PathObject objectAt(int idx) {
			if (objects != null)
				return (idx >= 0 && idx < objects.length) ? objects[idx] : null;
			return sparseObjects != null ? sparseObjects.get(idx) : null;
		}
		int[] query(float minX, float minY, float maxX, float maxY, int z, int t, int mask) {
			try {
				return isStoreHandle
						? qupath.lib.rust.RustCore.storeQuery(handle, minX, minY, maxX, maxY, z, t, mask)
						: qupath.lib.rust.RustCore.spatialQuery(handle, minX, minY, maxX, maxY, z, t, mask);
			} finally {
				java.lang.ref.Reference.reachabilityFence(this);
				java.lang.ref.Reference.reachabilityFence(keepAlive);
			}
		}
		int hasAny(float minX, float minY, float maxX, float maxY, int z, int t, int mask) {
			try {
				return isStoreHandle
						? qupath.lib.rust.RustSpatialBridge.storeHasAny(handle, minX, minY, maxX, maxY, z, t, mask)
						: qupath.lib.rust.RustSpatialBridge.spatialHasAny(handle, minX, minY, maxX, maxY, z, t, mask);
			} finally {
				java.lang.ref.Reference.reachabilityFence(this);
				java.lang.ref.Reference.reachabilityFence(keepAlive);
			}
		}
		void close() {
			if (cleanable != null) cleanable.clean();
		}
	}
	private volatile RustTreeHolder rustTree = null;

	public boolean hasRustTree() {
		return rustTree != null;
	}

	/**
	 * Direct Rust R*-tree + Rayon point-in-polygon query on mmap'd store objects (zero Java centroid extraction).
	 * Returns null if not store-backed or not applicable (caller falls back to general path).
	 */
	public List<PathObject> getDetectionsForPolygonFast(
			Class<? extends PathObject> cls, qupath.lib.roi.PolygonROI poly, boolean includeSubclasses) {
		if (cls == null || !qupath.lib.objects.PathDetectionObject.class.isAssignableFrom(cls))
			return null;
		hierarchy.ensureMaterialized();
		ensureCacheConstructed();
		r.lock();
		try {
			var rt = rustTree;
			if (rt == null || !rt.isStoreHandle)
				return null;
			int mask = classKindMask(cls, includeSubclasses);
			if (mask == 0)
				return null;
			int nv = poly.getNumPoints();
			if (nv < 3)
				return Collections.emptyList();
			float[] polyVerts = new float[nv * 2];
			poly.copyCoordinatesInterleaved(polyVerts, 0);
			int[] hits;
			try {
				hits = qupath.lib.rust.RustCore.storeFilterPolygon(
						rt.handle, poly.getZ(), poly.getT(), mask, polyVerts);
			} finally {
				java.lang.ref.Reference.reachabilityFence(rt);
				java.lang.ref.Reference.reachabilityFence(rt.keepAlive);
			}
			if (hits == null)
				return null;
			if (hits.length == 0)
				return Collections.emptyList();
			List<PathObject> result = new java.util.ArrayList<>(hits.length);
			for (int idx : hits) {
				PathObject po = rt.objectAt(idx);
				if (po != null && (po.getParent() != null || po.isRootObject())) {
					result.add(po);
				}
			}
			return result;
		} finally {
			r.unlock();
		}
	}

	public void attachRustStoreSparse(Object keepAlive, long storeHandle, Map<Integer, PathObject> sparseObjects) {
		w.lock();
		try {
			var old = rustTree;
			rustTree = new RustTreeHolder(keepAlive, storeHandle, sparseObjects);
			map.clear();
			if (old != null) old.close();
			isActive = true;
		} finally {
			w.unlock();
		}
	}

	public void attachRustStore(Object keepAlive, long storeHandle, PathObject[] objects) {
		w.lock();
		try {
			var old = rustTree;
			rustTree = new RustTreeHolder(keepAlive, storeHandle, objects);
			map.clear();
			isActive = true;
			if (old != null) old.close();
		} finally {
			w.unlock();
		}
	}
	
	private final ReentrantReadWriteLock rwl = new ReentrantReadWriteLock();
    private final Lock r = rwl.readLock();
    private final Lock w = rwl.writeLock();
	
	
	public PathObjectTileCache(PathObjectHierarchy hierarchy) {
		this.hierarchy = hierarchy;
		if (hierarchy != null)
			hierarchy.addListener(this);
	}
	
	public void resetCache() {
		w.lock();
		try {
			isActive = false;
			var old = rustTree;
			rustTree = null;
			if (old != null)
				old.close();
			logger.trace("Cache reset!");
		} finally {
			w.unlock();
		}
	}

	private static byte objectKindCode(PathObject obj) {
		if (obj instanceof qupath.lib.objects.PathAnnotationObject) return 1;
		if (obj instanceof qupath.lib.objects.PathCellObject) return 3;
		if (obj instanceof qupath.lib.objects.PathTileObject) return 4;
		if (obj instanceof qupath.lib.objects.TMACoreObject) return 5;
		if (obj instanceof qupath.lib.objects.PathDetectionObject) return 2;
		return 6;
	}

	private static int classKindMask(Class<? extends PathObject> cls, boolean includeSubclasses) {
		if (cls == null) return 0; // all
		if (cls == qupath.lib.objects.PathAnnotationObject.class) return 1 << 1;
		if (cls == qupath.lib.objects.PathCellObject.class) return 1 << 3;
		if (cls == qupath.lib.objects.PathTileObject.class) return 1 << 4;
		if (cls == qupath.lib.objects.TMACoreObject.class) return 1 << 5;
		if (cls == qupath.lib.objects.PathDetectionObject.class) {
			return includeSubclasses ? ((1 << 2) | (1 << 3) | (1 << 4)) : (1 << 2);
		}
		return 0; // filter in Java for custom subclasses
	}

	private static void collectRoiObjects(PathObject node, java.util.List<PathObject> out) {
		if (node.hasROI()) {
			out.add(node);
		}
		if (!(node instanceof TemporaryObject) && node.hasChildObjects()) {
			for (PathObject child : node.getChildObjectsAsArray()) {
				collectRoiObjects(child, out);
			}
		}
	}
	
//	int cacheCounter = 0;

	private void constructCache(Class<? extends PathObject> limitToClass) {
		// Materialize any lazy Rust detections BEFORE acquiring w.lock() to prevent AB-BA deadlock
		// with RustLazyHierarchyBacking.materializeInto() -> attachRustStore() -> w.lock()
		if (limitToClass == null && !rwl.isWriteLockedByCurrentThread()) {
			hierarchy.ensureMaterialized();
		}
		w.lock();
		try {
			if (limitToClass == null && isActive) {
				return;
			}
	//		logger.info("Skipping cache reconstruction...");
			long startTime = System.currentTimeMillis();
			if (limitToClass == null && qupath.lib.rust.RustCore.isAvailable()) {
				var old = rustTree;
				rustTree = null;
				if (old != null) old.close();
				map.clear();
				java.util.ArrayList<PathObject> list = new java.util.ArrayList<>(4096);
				collectRoiObjects(hierarchy.getRootObject(), list);
				int n = list.size();
				PathObject[] arr = list.toArray(new PathObject[0]);
				int[] ids = new int[n];
				byte[] kinds = new byte[n];
				int[] zs = new int[n];
				int[] ts = new int[n];
				float[] bounds = new float[n * 4];
				for (int i = 0; i < n; i++) {
					PathObject p = arr[i];
					ROI roi = p.getROI();
					ids[i] = i;
					kinds[i] = objectKindCode(p);
					zs[i] = roi.getZ();
					ts[i] = roi.getT();
					int b = i * 4;
					double bx = roi.getBoundsX();
					double by = roi.getBoundsY();
					bounds[b] = (float) bx;
					bounds[b + 1] = (float) by;
					bounds[b + 2] = (float) (bx + roi.getBoundsWidth());
					bounds[b + 3] = (float) (by + roi.getBoundsHeight());
				}
				long handle = qupath.lib.rust.RustCore.spatialBuild(ids, kinds, zs, ts, bounds);
				if (handle != 0L) {
					rustTree = new RustTreeHolder(handle, arr);
					isActive = true;
					long endTime = System.currentTimeMillis();
					logger.debug("Rust R*-tree built for {} objects in {} ms", n, endTime - startTime);
					return;
				}
			}
			if (limitToClass == null)
				map.clear();
			else
				map.remove(limitToClass);
			addToCacheInternal(hierarchy.getRootObject(), true, limitToClass);
			isActive = true;
			long endTime = System.currentTimeMillis();
            logger.debug("Cache reconstructed in {} ms", endTime - startTime);
		} finally {
			w.unlock();
		}
//		cacheCounter += (endTime - startTime);
//		logger.info("Cache count: " + (cacheCounter)/1000.);
	}
	
	private void ensureCacheConstructed() {
		if (!isActive())
			constructCache(null);
	}
	
	// TRUE if the cache has been constructed
	public boolean isActive() {
		return isActive;
	}
	
	/**
	 * Add a PathObject to the cache, optionally including children.
	 * 
	 * @param pathObject
	 * @param includeChildren
	 * @param limitToClass
	 */
	private void addToCache(PathObject pathObject, boolean includeChildren, Class<? extends PathObject> limitToClass) {
		// If the cache isn't active, we can ignore this... it will be constructed when it is needed
		if (!isActive())
			return;
		addToCacheInternal(pathObject, includeChildren, limitToClass);
	}

	private void addToCacheInternal(PathObject pathObject, boolean includeChildren, Class<? extends PathObject> limitToClass) {
		if (pathObject.hasROI()) {
			Class<? extends PathObject> cls = pathObject.getClass();
			if (limitToClass == null || cls == limitToClass) {
                SpatialIndex mapObjects = map.computeIfAbsent(cls, k -> createSpatialIndex());
                Envelope envelope = getEnvelope(pathObject);
				mapObjects.insert(envelope, pathObject);
			}
		}
		
		// Add the children
		if (includeChildren && !(pathObject instanceof TemporaryObject) && pathObject.hasChildObjects()) {
			for (PathObject child : pathObject.getChildObjectsAsArray())
				addToCacheInternal(child, includeChildren, limitToClass);
		}
	}

	Geometry getGeometry(ROI roi) {
		var geometry = geometryMap.get(roi);
		if (geometry == null)
			return roi.getGeometry();
		else
			return geometry;
	}

	private Coordinate getCentroidCoordinate(ROI roi) {
		// It's faster not to rely on a synchronized map
		return new Coordinate(roi.getCentroidX(), roi.getCentroidY());
	}

	boolean covers(PathObject possibleParent, PathObject possibleChild) {
		var roi = possibleParent.getROI();
		var roiChild = possibleChild.getROI();
		if (roi == null || roi.isEmpty() || roiChild == null || roiChild.isEmpty())
			return false;
		return getRoiRelate(roi).coversWithTolerance(roiChild);
	}

	RoiRelate getRoiRelate(ROI roi) {
		return relateMap.computeIfAbsent(roi, r -> new RoiRelate(r, getGeometry(r)));
	}

	boolean containsCentroid(PathObject possibleParent, PathObject possibleChild) {
		getRoiRelate(possibleParent.getROI());
		return containsCentroid(possibleParent.getROI(), possibleChild.getROI());
	}

	private boolean containsCentroid(ROI roi, ROI roiChild) {
		if (roi == null || roi.isEmpty())
			return false;

		Coordinate centroid = getCentroidCoordinate(roiChild);
		// Use a RoiRelate if we have one, but don't create a new one if we don't
		var relate = relateMap.getOrDefault(roi, null);
		if (relate != null)
			return relate.contains(centroid);
		else
			return SimplePointInAreaLocator.locate(
					centroid, getGeometry(roi)) != Location.EXTERIOR;
	}
	
	
	private SpatialIndex createSpatialIndex() {
		return new Quadtree();
	}
	
	private Envelope getEnvelope(PathObject pathObject) {
		return getEnvelope(pathObject.getROI());
	}
	
	private Envelope getEnvelope(ROI roi) {
		return new Envelope(roi.getBoundsX(), roi.getBoundsX() + roi.getBoundsWidth(),
				roi.getBoundsY(), roi.getBoundsY() + roi.getBoundsHeight());
	}

	private Envelope getEnvelope(ImageRegion region) {
		return new Envelope(region.getMinX(), region.getMaxX(),
				region.getMinY(), region.getMaxY());
	}
	
	
	
	/**
	 * This doesn't acquire the lock! The locking is done first.
	 * 
	 * @param pathObject
	 * @param removeChildren
	 */
	private void removeFromCache(PathObject pathObject, boolean removeChildren) {
		// If the cache isn't active, then nothing to remove
		if (!isActive())
			return;
		
		SpatialIndex mapObjects = map.get(pathObject.getClass());
		
		// We can remove objects from a Quadtree
		if (mapObjects instanceof Quadtree) {
			if (mapObjects.remove(MAX_ENVELOPE, pathObject)) {
				logger.debug("Removed {} from cache", pathObject);
			} else
				logger.debug("Unable to remove {} from cache", pathObject);
			// Remove the children
			if (removeChildren) {
				for (PathObject child : pathObject.getChildObjectsAsArray())
					removeFromCache(child, removeChildren);
			}
		} else if (mapObjects != null && !removeChildren) {
			// We can't remove objects from a STRtree, but since we're just removing one object we can rebuild only the cache for this class
			constructCache(pathObject.getClass());
		} else {
			// If we need to remove multiple objects, better to just rebuild the entire cache
			isActive = false;
			constructCache(null);
		}
	}

	
	/**
	 * Get all the PathObjects stored in this cache of a specified type and having ROIs with bounds overlapping a specified region.
	 * This does not guarantee that the ROI (which may not be rectangular) overlaps the region...
	 * but a quick test is preferred over a more expensive one.
	 * <p>
	 * Note that pathObjects will be added to the collection provided, if there is one.
	 * The same object will be added to this collection multiple times if it overlaps different tiles -
	 * again in the interests of speed, no check is made.
	 * However this can be addressed by using a Set as the collection.
	 * <p>
	 * If a collection is not provided, another Collection is created & used instead.
	 * 
	 * @param cls a PathObject class, or null if all object types should be returned
	 * @param region an image region, or null if all objects with ROIs should be return
	 * @param pathObjects an (optional) existing collection to which PathObjects should be added
	 * @param includeSubclasses true if subclasses of the specified class should be included
	 * @return
	 */
	private static boolean isNonDetectionQuery(Class<? extends PathObject> cls) {
		return cls != null
				&& (qupath.lib.objects.PathAnnotationObject.class.isAssignableFrom(cls)
						|| qupath.lib.objects.TMACoreObject.class.isAssignableFrom(cls));
	}

	/**
	 * Atomically query unique objects for a region, using a zero-hash ArrayList when served by the Rust index
	 * and a deduplicating HashSet when served by the JTS Quadtree fallback (eliminating check-then-lock races).
	 */
	Collection<PathObject> getUniqueObjectsForRegion(Class<? extends PathObject> cls, ImageRegion region, boolean includeSubclasses) {
		return getObjectsForRegionImpl(cls, region, null, includeSubclasses, true);
	}

	public Collection<PathObject> getObjectsForRegion(Class<? extends PathObject> cls, ImageRegion region, Collection<PathObject> pathObjects, boolean includeSubclasses) {
		return getObjectsForRegionImpl(cls, region, pathObjects, includeSubclasses, false);
	}

	private Collection<PathObject> getObjectsForRegionImpl(
			Class<? extends PathObject> cls, ImageRegion region, Collection<PathObject> pathObjects,
			boolean includeSubclasses, boolean preferListForRust) {
		boolean nonDetQuery = isNonDetectionQuery(cls);
		if (!nonDetQuery) {
			hierarchy.ensureMaterialized();
		}
		ensureCacheConstructed();
		
		var envelope = region == null ? MAX_ENVELOPE : getEnvelope(region);
		
		int z = region == null ? -1 : region.getZ();
		int t = region == null ? -1 : region.getT();
		r.lock();
		try {
			var rt = rustTree;
			if (rt != null) {
				// Zero-wait fast path for annotations/TMA cores in sparse lazy mode:
				// scan sparseObjects directly in Java (< 0.05 ms) without blocking on RustCore.storeQuery / OnceLock R*-tree build!
				if (rt.objects == null && rt.sparseObjects != null && nonDetQuery) {
					for (PathObject po : rt.sparseObjects.values()) {
						if (po == null) continue;
						if (!(includeSubclasses ? cls.isInstance(po) : po.getClass() == cls))
							continue;
						ROI roi = po.getROI();
						if (roi == null) continue;
						if (po.getParent() == null && !po.isRootObject()) continue;
						if (region != null) {
							if (roi.getZ() != z || roi.getT() != t)
								continue;
							double bx = roi.getBoundsX();
							double by = roi.getBoundsY();
							if (bx > region.getMaxX() || (bx + roi.getBoundsWidth()) < region.getMinX()
									|| by > region.getMaxY() || (by + roi.getBoundsHeight()) < region.getMinY())
								continue;
						}
						if (pathObjects == null) {
							pathObjects = preferListForRust
									? new java.util.ArrayList<>(Math.max(16, rt.sparseObjects.size()))
									: new HashSet<>(Math.max(16, rt.sparseObjects.size() * 2));
						}
						pathObjects.add(po);
					}
					return pathObjects == null ? Collections.emptySet() : pathObjects;
				}
				int mask = classKindMask(cls, includeSubclasses);
				float minX = region == null ? -Float.MAX_VALUE : region.getMinX();
				float minY = region == null ? -Float.MAX_VALUE : region.getMinY();
				float maxX = region == null ? Float.MAX_VALUE : region.getMaxX();
				float maxY = region == null ? Float.MAX_VALUE : region.getMaxY();
				int[] hits = rt.query(minX, minY, maxX, maxY, z, t, mask);
				if (hits != null) {
					if (hits.length == 0)
						return pathObjects == null ? Collections.emptySet() : pathObjects;
					if (pathObjects == null) {
						pathObjects = preferListForRust
								? new java.util.ArrayList<>(hits.length)
								: new HashSet<>(Math.max(16, hits.length * 2));
					}
					for (int idx : hits) {
						PathObject po = rt.objectAt(idx);
						if (po == null) continue;
						if (cls != null) {
							if (includeSubclasses ? !cls.isInstance(po) : po.getClass() != cls)
								continue;
						}
						if (po.getParent() != null || po.isRootObject()) {
							pathObjects.add(po);
						}
					}
					return pathObjects;
				}
			}
			// Iterate through all the classes, getting objects of the specified class or subclasses thereof
			for (Entry<Class<? extends PathObject>, SpatialIndex> entry : map.entrySet()) {
				if (cls == null || (includeSubclasses && cls.isAssignableFrom(entry.getKey())) || Objects.equals(cls, entry.getKey())) {
					if (entry.getValue() != null) {
						List<PathObject> list = entry.getValue().query(envelope);
						if (list.isEmpty())
							continue;
						
						if (pathObjects == null)
							pathObjects = new HashSet<>();
						
						// Add all objects that have a parent, i.e. might be in the hierarchy
						for (PathObject pathObject : list) {
							var roi = pathObject.getROI();
							if (roi == null || region == null || (roi.getZ() == z && roi.getT() == t)) {
								if (pathObject.getParent() != null || pathObject.isRootObject()) {
									if (envelope.intersects(getEnvelope(pathObject)))
										pathObjects.add(pathObject);
								}
							}
						}
					}
				}
			}
			if (pathObjects == null)
				return Collections.emptySet();
			return pathObjects;
		} finally {
			r.unlock();
		}
	}
	
	public boolean hasObjectsForRegion(Class<? extends PathObject> cls, ImageRegion region, boolean includeSubclasses) {
		boolean nonDetQuery = isNonDetectionQuery(cls);
		if (cls != null && classKindMask(cls, includeSubclasses) == 0 && !nonDetQuery) {
			hierarchy.ensureMaterialized();
		}
		ensureCacheConstructed();
		
		var envelope = region == null ? MAX_ENVELOPE : getEnvelope(region);
		
		int z = region == null ? -1 : region.getZ();
		int t = region == null ? -1 : region.getT();
		r.lock();
		try {
			var rt = rustTree;
			if (rt != null) {
				// Zero-wait fast path for annotations/TMA cores in sparse lazy mode
				if (rt.objects == null && rt.sparseObjects != null && nonDetQuery) {
					for (PathObject po : rt.sparseObjects.values()) {
						if (po == null) continue;
						if (!(includeSubclasses ? cls.isInstance(po) : po.getClass() == cls))
							continue;
						ROI roi = po.getROI();
						if (roi == null) continue;
						if (po.getParent() == null && !po.isRootObject()) continue;
						if (region == null)
							return true;
						if (roi.getZ() != z || roi.getT() != t)
							continue;
						if (region.intersects(roi.getBoundsX(), roi.getBoundsY(), roi.getBoundsWidth(), roi.getBoundsHeight()))
							return true;
					}
					return false;
				}
				int mask = classKindMask(cls, includeSubclasses);
				float minX = region == null ? -Float.MAX_VALUE : region.getMinX();
				float minY = region == null ? -Float.MAX_VALUE : region.getMinY();
				float maxX = region == null ? Float.MAX_VALUE : region.getMaxX();
				float maxY = region == null ? Float.MAX_VALUE : region.getMaxY();
				int any = rt.hasAny(minX, minY, maxX, maxY, z, t, mask);
				if (any == 0)
					return false;
				if (any > 0 && (cls == null || mask != 0))
					return true;
				int[] hits = rt.query(minX, minY, maxX, maxY, z, t, mask);
				if (hits != null) {
					if (hits.length == 0)
						return false;
					if (cls == null || mask != 0)
						return true;
					for (int idx : hits) {
						PathObject po = rt.objectAt(idx);
						if (po != null && (includeSubclasses ? cls.isInstance(po) : po.getClass() == cls))
							return true;
					}
					return false;
				}
			}
			// Iterate through all the classes, getting objects of the specified class or subclasses thereof
			for (Entry<Class<? extends PathObject>, SpatialIndex> entry : map.entrySet()) {
				if (cls == null || Objects.equals(cls, entry.getKey()) || (includeSubclasses && cls.isAssignableFrom(entry.getKey()))) {
					if (entry.getValue() != null) {
						var list = (List<PathObject>)entry.getValue().query(envelope);
						for (var pathObject : list) {
							var roi = pathObject.getROI();
							if (roi == null)
								continue;
							if (region == null)
								return true;
							if (roi.getZ() != z || roi.getT() != t)
								continue;
							if (region.intersects(roi.getBoundsX(), roi.getBoundsY(), roi.getBoundsWidth(), roi.getBoundsHeight())) {
								return true;
							}
						}
					}
				}
			}
			return false;
		} finally {
			r.unlock();
		}
	}


	@Override
	public void hierarchyChanged(final PathObjectHierarchyEvent event) {
		w.lock();
		try {
			if (rustTree != null) {
				if (!event.isStructureChangeEvent()
						&& (event.getEventType() == HierarchyEventType.CHANGE_CLASSIFICATION
								|| event.getEventType() == HierarchyEventType.CHANGE_MEASUREMENTS)) {
					return;
				}
				if (!event.isChanging())
					resetCache();
				return;
			}
			boolean singleChange = event.getChangedObjects().size() == 1;
			PathObject singleObject = singleChange ? event.getChangedObjects().getFirst() : null;
			if (singleChange && event.getEventType() == HierarchyEventType.ADDED) {
				removeFromCache(singleObject, false);
				addToCache(singleObject, false, singleObject.getClass());
			} else if (singleChange && event.getEventType() == HierarchyEventType.REMOVED) {
				removeFromCache(singleObject, false);
			} else if (event.getEventType() == HierarchyEventType.OTHER_STRUCTURE_CHANGE || event.getEventType() == HierarchyEventType.CHANGE_OTHER) {
				if (!event.isChanging())
					resetCache();
			}
		} finally {
			w.unlock();
		}
	}
	
}
