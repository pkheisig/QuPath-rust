/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2014 - 2016 The Queen's University of Belfast, Northern Ireland
 * Contact: IP Management (ipmanagement@qub.ac.uk)
 * Copyright (C) 2018 - 2024 QuPath developers, The University of Edinburgh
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

package qupath.lib.gui.viewer.overlays;

import javafx.application.Platform;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.analysis.DelaunayTools;
import qupath.lib.awt.common.AwtTools;
import qupath.lib.color.ColorToolsAwt;
import qupath.lib.common.ColorTools;
import qupath.lib.common.GeneralTools;
import qupath.lib.common.ThreadTools;
import qupath.lib.geom.Point2;
import qupath.lib.gui.images.servers.PathHierarchyImageServer;
import qupath.lib.gui.images.stores.DefaultImageRegionStore;
import qupath.lib.gui.prefs.PathPrefs;
import qupath.lib.gui.tools.ColorToolsFX;
import qupath.lib.gui.viewer.OverlayOptions;
import qupath.lib.gui.viewer.PathObjectPainter;
import qupath.lib.images.ImageData;
import qupath.lib.objects.DefaultPathObjectComparator;
import qupath.lib.objects.DefaultPathObjectConnectionGroup;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectConnections;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.ImageRegion;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.EllipseROI;
import qupath.lib.roi.LineROI;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.RectangleROI;
import qupath.lib.roi.interfaces.ROI;

import java.awt.AlphaComposite;
import java.awt.Color;
import java.awt.Composite;
import java.awt.Font;
import java.awt.Graphics2D;
import java.awt.RenderingHints;
import java.awt.Shape;
import java.awt.geom.Line2D;
import java.awt.geom.Rectangle2D;
import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashSet;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.TreeSet;
import java.util.WeakHashMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.LinkedBlockingQueue;
import java.util.concurrent.ThreadPoolExecutor;
import java.util.concurrent.TimeUnit;


/**
 * An overlay capable of painting a {@link PathObjectHierarchy}, <i>except</i> for any 
 * TMA grid (which is handled by {@link TMAGridOverlay}).
 * 
 * @author Pete Bankhead
 *
 */
public class HierarchyOverlay extends AbstractOverlay {
	
	private static final Logger logger = LoggerFactory.getLogger(HierarchyOverlay.class);

	private ImageData<BufferedImage> imageData;
	private PathHierarchyImageServer overlayServer = null;

	private DefaultImageRegionStore regionStore = null;
	
	private long overlayOptionsTimestamp;
	
	private int lastPointRadius = PathPrefs.pointRadiusProperty().get();
	
	private Font font = new Font("SansSerif", Font.BOLD, 10);

	// Map of points around which names should be displayed, to avoid frequent searches
	private final Map<ROI, Point2> nameConnectionPointMap = Collections.synchronizedMap(new WeakHashMap<>());

	// Map of colors to use for displaying names, to avoid generating new color objects too often
	private final Map<Integer, Color> nameColorMap = new ConcurrentHashMap<>();

	// Deduplicates in-flight asynchronous subdivision builds per (hierarchy, plane) without retaining closed hierarchies
	private final Map<PathObjectHierarchy, Set<ImagePlane>> pendingSubdivisions =
			Collections.synchronizedMap(new WeakHashMap<>());

	private static final ExecutorService SUBDIVISION_EXECUTOR = createSubdivisionExecutor();

	private static ExecutorService createSubdivisionExecutor() {
		ThreadPoolExecutor executor = new ThreadPoolExecutor(
				1, 2, 30L, TimeUnit.SECONDS,
				new LinkedBlockingQueue<>(),
				ThreadTools.createThreadFactory("subdivision-builder-", true));
		executor.allowCoreThreadTimeOut(true);
		return executor;
	}

	/**
	 * Comparator to determine the order in which detections should be painted.
	 * This should be used with caution! Check out the docs for the class for details.
	 */
	private final transient DetectionComparator comparator = new DetectionComparator();

	private static final int MAX_LAZY_VECTOR_DETECTIONS = 25_000;
	private static final long MAX_HEAP_MB = Runtime.getRuntime().maxMemory() / (1024L * 1024L);
	private static final int MAX_OVERLAY_SERVER_CACHE_SIZE =
			MAX_HEAP_MB >= 16L * 1024L ? 12 : (MAX_HEAP_MB >= 6L * 1024L ? 8 : 4);

	private long lastPaintedHierarchyEventCount = -1L;

	private record CachedLazyViewport(
			qupath.lib.rust.RustLazyHierarchyBacking backing,
			int z,
			int t,
			long hierarchyEventCount,
			long overlayOptionsTimestamp,
			int minX,
			int minY,
			int maxX,
			int maxY,
			List<PathObject> objects) {
		boolean matches(
				qupath.lib.rust.RustLazyHierarchyBacking b,
				int zPos, int tPos,
				long hCount, long optTs,
				ImageRegion region) {
			return b == backing && !b.isMaterialized()
					&& z == zPos && t == tPos
					&& hierarchyEventCount == hCount
					&& overlayOptionsTimestamp == optTs
					&& region.getMinX() >= minX
					&& region.getMinY() >= minY
					&& region.getMaxX() <= maxX
					&& region.getMaxY() <= maxY;
		}
	}

	private volatile CachedLazyViewport cachedLazyViewport = null;

	private static final class CachedOverlayEntry {
		final PathHierarchyImageServer server;
		long hierarchyEventCount;

		CachedOverlayEntry(PathHierarchyImageServer server, long hierarchyEventCount) {
			this.server = server;
			this.hierarchyEventCount = hierarchyEventCount;
		}
	}

	// Bounded heap-scaled LRU with strong server references so tiles in regionStore are never
	// orphaned by premature GC; evicted entries explicitly clear their regionStore tiles, and
	// resetImageData() clears everything to prevent strong leaks.
	private final LinkedHashMap<ImageData<BufferedImage>, CachedOverlayEntry> overlayServerCache =
			new LinkedHashMap<>(Math.min(32, MAX_OVERLAY_SERVER_CACHE_SIZE + 2), 0.75f, true);

	/**
	 * Constructor. Note that a {@link HierarchyOverlay} cannot adapt very efficient to changes in {@link ImageData}, and therefore 
	 * should not be reused across viewers.
	 * @param regionStore region store to cache image tiles
	 * @param overlayOptions overlay options to control display
	 * @param imageData current image data
	 */
	public HierarchyOverlay(final DefaultImageRegionStore regionStore, final OverlayOptions overlayOptions, final ImageData<BufferedImage> imageData) {
		super(overlayOptions);
		this.regionStore = regionStore;
		this.imageData = imageData;
		updateOverlayServer();
	}
	
	
	private void updateOverlayServer() {
		if (imageData == null) {
			overlayServer = null;
			lastPaintedHierarchyEventCount = -1L;
			return;
		}
		long eventCount = imageData.getHierarchy() != null ? imageData.getHierarchy().getEventCount() : -1L;
		PathHierarchyImageServer toClearStale = null;
		PathHierarchyImageServer toClearEvicted = null;
		synchronized (overlayServerCache) {
			CachedOverlayEntry entry = overlayServerCache.get(imageData);
			if (entry != null && entry.server != null) {
				if (entry.hierarchyEventCount != eventCount) {
					toClearStale = entry.server;
					entry.hierarchyEventCount = eventCount;
				}
				overlayServer = entry.server;
			} else {
				PathHierarchyImageServer created = new PathHierarchyImageServer(imageData, getOverlayOptions());
				overlayServerCache.put(imageData, new CachedOverlayEntry(created, eventCount));
				if (overlayServerCache.size() > MAX_OVERLAY_SERVER_CACHE_SIZE) {
					var iter = overlayServerCache.entrySet().iterator();
					if (iter.hasNext()) {
						var eldest = iter.next();
						if (eldest.getKey() != imageData) {
							iter.remove();
							if (eldest.getValue() != null)
								toClearEvicted = eldest.getValue().server;
						}
					}
				}
				overlayServer = created;
			}
		}
		if (regionStore != null) {
			if (toClearStale != null)
				regionStore.clearCacheForServer(toClearStale);
			if (toClearEvicted != null)
				regionStore.clearCacheForServer(toClearEvicted);
		}
		lastPaintedHierarchyEventCount = eventCount;
	}


	/**
	 * Reset the last image data.
	 * The hierarchy overlay stores the last-seen image data internally to assist with caching, but retaining a reference
	 * too long could become a memory leak.
	 */
	public void resetImageData() {
		clearAllCachedOverlays();
		synchronized (overlayServerCache) {
			overlayServerCache.clear();
		}
		this.imageData = null;
		this.overlayServer = null;
		this.lastPaintedHierarchyEventCount = -1L;
		this.cachedLazyViewport = null;
	}
	

	@Override
	public void paintOverlay(final Graphics2D g2d, final ImageRegion imageRegion, final double downsampleFactor, final ImageData<BufferedImage> imageData, final boolean paintCompletely) {
		
		if (this.imageData != imageData) {
			this.imageData = imageData;
			updateOverlayServer();
		}
		
		// Get the selection model, which can influence colours (TODO: this might not be the best way to do it!)
		PathObjectHierarchy hierarchy = imageData == null ? null : imageData.getHierarchy();
		if (hierarchy == null)
			return;

		// Never paint stale overlay tiles if hierarchy changed (e.g. background classifier) before FX listener ran
		long currentEventCount = hierarchy.getEventCount();
		if (lastPaintedHierarchyEventCount != currentEventCount) {
			if (lastPaintedHierarchyEventCount != -1L && regionStore != null && overlayServer != null) {
				regionStore.clearCacheForServer(overlayServer);
			}
			lastPaintedHierarchyEventCount = currentEventCount;
			synchronized (overlayServerCache) {
				CachedOverlayEntry entry = overlayServerCache.get(imageData);
				if (entry != null) {
					entry.hierarchyEventCount = currentEventCount;
				}
			}
		}
		
		if (!isVisible() && hierarchy.getSelectionModel().noSelection())
			return;

		// Default RenderingHints (may be temporarily changed in some places)
		var defaultAntiAlias = RenderingHints.VALUE_ANTIALIAS_ON;
		var defaultStroke = RenderingHints.VALUE_STROKE_PURE;
		
		OverlayOptions overlayOptions = getOverlayOptions();
		long timestamp = overlayOptions.lastChangeTimestamp().get();
		int pointRadius = PathPrefs.pointRadiusProperty().get();
		if (overlayOptionsTimestamp != timestamp || pointRadius != lastPointRadius) {
			lastPointRadius = pointRadius;
			overlayOptionsTimestamp = timestamp;
			clearAllCachedOverlays();
		}
		
		int t = imageRegion.getT();
		int z = imageRegion.getZ();
		
		// Ensure antialias is on...?
		g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, defaultAntiAlias);
		
		// Get the displayed clip bounds for fast checking if ROIs need to be drawn
		Shape shapeRegion = g2d.getClip();
		if (shapeRegion == null) {
			shapeRegion = AwtTools.getBounds(imageRegion);
			g2d.setClip(shapeRegion);
		}
		var boundsDisplayed = shapeRegion.getBounds();
		
		// Note: the following was commented out for v0.4.0, because objects becoming invisible 
		// when outside the image turned out to be problematic more than helpful
		
		if (boundsDisplayed.width <= 0 || boundsDisplayed.height <= 0)
			return;

		// Determine the visible region
		ImageRegion region = AwtTools.getImageRegion(boundsDisplayed, z, t);

		// Get the annotations & selected objects (which must be painted directly)
		Set<PathObject> paintableSelectedObjects = new LinkedHashSet<>(hierarchy.getSelectionModel().getSelectedObjects());
		paintableSelectedObjects.removeIf(p -> p == null || !roiBoundsIntersectsRegion(p.getROI(), region));

		// Get all visible objects (including selected ones)
		boolean showAnnotations = overlayOptions.getShowAnnotations();
		boolean showDetections = overlayOptions.getShowDetections();
		// We only need detections if we're painting them directly - otherwise we use cached tiles instead.
		// This means that detection names don't display when zoomed out, but that's probably OK and possibly even desirable.
		// Without this, repainting with a large number of detections is made more sluggish by continually requesting
		// the detections from the hierarchy, even when viewing the image at a low resolution & the only purpose of
		// requesting them is to check if they have names (which is almost never the case).
		var lazyBacking = hierarchy.getLazyRustBacking();
		boolean useLazyRustOverlay = lazyBacking != null
				&& overlayServer != null
				&& regionStore != null
				&& !overlayOptions.getShowConnections()
				&& overlayOptions.getMeasurementMapper() == null
				&& overlayOptions.getShowObjectPredicate() == null
				&& overlayOptions.getDetectionDisplayMode() != OverlayOptions.DetectionDisplayMode.CENTROIDS
				&& (!overlayOptions.getShowNames() || !lazyBacking.hasNamedDetections());

		Collection<PathObject> paintableDetections = Collections.emptyList();
		boolean paintedLazyVectorsDirectly = false;
		if (showDetections && downsampleFactor <= 1.0) {
			if (useLazyRustOverlay) {
				if (Platform.isFxApplicationThread() && !lazyBacking.isRtreeReady()) {
					// Never block FX on OnceLock<ShardedRTree>; warm at high priority and fall back to async tiled rendering
					qupath.lib.rust.RustQpDataCodec.warmRtreeAsync(lazyBacking, true);
				} else {
					List<PathObject> lazyViewport = getOrQueryLazyViewportDetections(
							lazyBacking, region, z, t, currentEventCount, timestamp, overlayOptions);
					if (lazyViewport != null) {
						paintableDetections = lazyViewport;
						paintedLazyVectorsDirectly = true;
					}
				}
			} else {
				paintableDetections = hierarchy.getAllDetectionsForRegion(region);
			}
		}

		Collection<PathObject> paintableAnnotations = showAnnotations ?
				hierarchy.getAnnotationsForRegion(region) :
				Collections.emptyList();

		// Return if nothing visible
		if (!showDetections && paintableSelectedObjects.isEmpty() && paintableDetections.isEmpty() && paintableAnnotations.isEmpty())
			return;

		// Paint detection objects, if required
		long startTime = System.currentTimeMillis();
		if (overlayOptions.getShowDetections()) {
			if (paintedLazyVectorsDirectly) {
				if (!paintableDetections.isEmpty()) {
					g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_OFF);
					PathObjectPainter.paintSpecifiedObjects(g2d, paintableDetections, overlayOptions, hierarchy.getSelectionModel(), downsampleFactor);
				}
			} else if (overlayServer == null || regionStore == null || !paintableDetections.isEmpty()) {
				Collection<PathObject> detectionsToPaint;
				try {
					detectionsToPaint = new TreeSet<>(comparator);
					detectionsToPaint.addAll(paintableDetections);
				} catch (IllegalArgumentException e) {
					// This can happen (rarely) in a multithreaded environment if the level of a detection changes.
					// However, protecting against this fully by caching the level with integer boxing/unboxing would be expensive.
					logger.debug("Exception requesting detections to paint: " + e.getLocalizedMessage(), e);
					detectionsToPaint = paintableDetections;
				}
				// Paint selected objects at the end
				detectionsToPaint.removeIf(paintableSelectedObjects::contains);
				g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_OFF);
				PathObjectPainter.paintSpecifiedObjects(g2d, detectionsToPaint, overlayOptions, hierarchy.getSelectionModel(), downsampleFactor);

				if (overlayOptions.getShowConnections()) {
					// If we have connections from the legacy 'Delaunay cluster features 2D', show those
					Object connections = imageData.getProperty(DefaultPathObjectConnectionGroup.KEY_OBJECT_CONNECTIONS);
					if (connections instanceof PathObjectConnections conn)
						PathObjectPainter.paintConnections(conn,
								hierarchy,
								g2d,
								imageData.isFluorescence() ? ColorToolsAwt.TRANSLUCENT_WHITE : ColorToolsAwt.TRANSLUCENT_BLACK,
								downsampleFactor,
								imageRegion.getImagePlane());
					else {
						// If we have cells, show them
						// Otherwise, show any detections we have
						ImagePlane plane = imageRegion.getImagePlane();
						DelaunayTools.Subdivision subdiv;
						if (Platform.isFxApplicationThread()) {
							// Never block JavaFX Application Thread computing Delaunay subdivisions;
							// use cached subdivision if ready, else build off-FX and repaint when done.
							subdiv = hierarchy.getCachedCellSubdivision(plane);
							if (subdiv == null) {
								warmSubdivisionAsync(hierarchy, plane, imageData);
							} else if (subdiv.isEmpty()) {
								subdiv = hierarchy.getCachedDetectionSubdivision(plane);
								if (subdiv == null) {
									warmSubdivisionAsync(hierarchy, plane, imageData);
								}
							}
						} else {
							subdiv = hierarchy.getCellSubdivision(plane);
							if (subdiv.isEmpty())
								subdiv = hierarchy.getDetectionSubdivision(plane);
						}

						if (subdiv != null && !subdiv.isEmpty()) {
							PathObjectPainter.paintConnections(
									subdiv,
									hierarchy,
									g2d,
									imageData.isFluorescence() ? ColorToolsAwt.TRANSLUCENT_WHITE : ColorToolsAwt.TRANSLUCENT_BLACK,
									downsampleFactor,
									plane
							);
						}
					}
				}
			} else {
				// Never block the interactive JavaFX thread for up to 5 seconds rasterizing uncached
				// overlay tiles; paintRegion() paints cached tiles immediately and streams missing tiles
				// asynchronously via tileAvailable(). Keep paintRegionCompletely strictly for off-FX exports.
				if (paintCompletely && !Platform.isFxApplicationThread()) {
					regionStore.paintRegionCompletely(overlayServer, g2d, shapeRegion, z, t, downsampleFactor, null, null, 5000);
				} else {
					regionStore.paintRegion(overlayServer, g2d, shapeRegion, z, t, downsampleFactor, null, null, null);
				}
			}
		}

		long endTime = System.currentTimeMillis();
		if (endTime - startTime > 500)
			logger.debug("Painting time: {} seconds", GeneralTools.formatNumber((endTime-startTime)/1000.0, 4));

		// The setting below stops some weird 'jiggling' effects during zooming in/out, or poor rendering of shape ROIs
		g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, defaultAntiAlias);
		g2d.setRenderingHint(RenderingHints.KEY_STROKE_CONTROL, defaultStroke);

		// Paint annotations, using a defined order based on hierarchy level and area
		var annotationsToPaint = paintableAnnotations.stream()
				.filter(p -> !paintableSelectedObjects.contains(p))
				.sorted(Comparator.comparingInt(PathObject::getLevel).reversed()
						.thenComparing((PathObject p) -> -p.getROI().getArea()))
				.toList();
		PathObjectPainter.paintSpecifiedObjects(g2d, annotationsToPaint, overlayOptions, null, downsampleFactor);
		
		// Ensure that selected objects are painted last, to make sure they aren't obscured
		if (!paintableSelectedObjects.isEmpty()) {
			Composite previousComposite = g2d.getComposite();
			float opacity = overlayOptions.getOpacity();
			if (opacity < 1) {
				g2d.setComposite(AlphaComposite.getInstance(AlphaComposite.SRC_OVER));
				PathObjectPainter.paintSpecifiedObjects(g2d, paintableSelectedObjects, overlayOptions, hierarchy.getSelectionModel(), downsampleFactor);
				g2d.setComposite(previousComposite);
			} else {
				PathObjectPainter.paintSpecifiedObjects(g2d, paintableSelectedObjects, overlayOptions, hierarchy.getSelectionModel(), downsampleFactor);
			}
		}
		
		// Paint labels
		if (overlayOptions.getShowNames()) {

			// Get all objects with names that we might need to paint
			Set<PathObject> objectsWithNames = new LinkedHashSet<>();
			paintableDetections.stream().filter(p -> p.getName() != null).forEach(objectsWithNames::add);
			paintableAnnotations.stream().filter(p -> p.getName() != null).forEach(objectsWithNames::add);
			paintableSelectedObjects.stream().filter(p -> p.getName() != null).forEach(objectsWithNames::add);

			var detectionDisplayMode = overlayOptions.getDetectionDisplayMode();

			double requestedFontSize = overlayOptions.getFontSize();
			if (requestedFontSize <= 0 || !Double.isFinite(requestedFontSize)) {
				// Get it from the location font size instead
				switch (PathPrefs.locationFontSizeProperty().get()) {
				case HUGE:
					requestedFontSize = 24;
					break;
				case LARGE:
					requestedFontSize = 18;
					break;
				case SMALL:
					requestedFontSize = 10;
					break;
				case TINY:
					requestedFontSize = 8;
					break;
				case MEDIUM:
				default:
					requestedFontSize = 14;
					break;
				}
			}
			double fontDownsample = Math.min(downsampleFactor, 16);
			float fontSize = (float)(requestedFontSize * fontDownsample);
			if (!GeneralTools.almostTheSame(font.getSize2D(), fontSize, 0.001))
				font = font.deriveFont(fontSize);
			
			g2d.setFont(font);
			var metrics = g2d.getFontMetrics(font);
			var rect = new Rectangle2D.Double();
			var connector = new Line2D.Double();
			g2d.setRenderingHint(RenderingHints.KEY_FRACTIONALMETRICS, RenderingHints.VALUE_FRACTIONALMETRICS_ON);
			g2d.setRenderingHint(RenderingHints.KEY_TEXT_ANTIALIASING, RenderingHints.VALUE_TEXT_ANTIALIAS_ON);

			for (var namedObject : objectsWithNames) {
				var name = namedObject.getName();

				var roi = namedObject.getROI();
				if (namedObject.isCell()) {
					if (detectionDisplayMode == OverlayOptions.DetectionDisplayMode.NUCLEI_ONLY) {
						roi = PathObjectTools.getNucleusOrMainROI(namedObject);
					} else if (detectionDisplayMode == OverlayOptions.DetectionDisplayMode.CENTROIDS) {
						roi = PathObjectTools.getNucleusOrMainROI(namedObject);
						roi = ROIs.createPointsROI(roi.getCentroidX(), roi.getCentroidY(), roi.getImagePlane());
					}
				}
				
				if (name != null && !name.isBlank() && roi != null && !overlayOptions.isHidden(namedObject)) {

					var bounds = metrics.getStringBounds(name, g2d);

					// Find a point to connect to within the ROI
					Point2 point = nameConnectionPointMap.computeIfAbsent(roi, this::findNamePointForROI);
					if (point == null) {
						logger.trace("No suitable point found for roi {}", roi);
						continue;
					}

					double pad = 5.0 * fontDownsample;
					double x = point.getX() - bounds.getWidth()/2.0;
					double y = point.getY() - (bounds.getY() + metrics.getAscent() + pad*4);
					rect.setFrame(x+bounds.getX()-pad, y+bounds.getY()-pad, bounds.getWidth()+pad*2, bounds.getHeight()+pad*2);

					// Get the object color
					int objectColorInt;
					if (hierarchy.getSelectionModel().isSelected(namedObject) && PathPrefs.useSelectedColorProperty().get())
						objectColorInt = PathPrefs.colorSelectedObjectProperty().get();
					else
						objectColorInt = ColorToolsFX.getDisplayedColorARGB(namedObject).intValue();

					// Draw a line to where the name box will be
					var objectColor = ColorToolsAwt.getCachedColor(objectColorInt);
					float thickness = (float)(PathPrefs.annotationStrokeThicknessProperty().get() * fontDownsample);
					g2d.setColor(objectColor);
					g2d.setStroke(PathObjectPainter.getCachedStroke(thickness));
					connector.setLine(rect.getCenterX(), rect.getMaxY(), point.getX(), point.getY());
					g2d.draw(connector);

					// Draw a name box
					g2d.draw(rect);
					var colorTranslucent = nameColorMap.computeIfAbsent(objectColorInt, this::getNameRectangleColor);
					g2d.setColor(colorTranslucent);
					g2d.fill(rect);
					g2d.setColor(Color.WHITE);

					// Draw the text
					g2d.drawString(name, (float)x, (float)y);
				}
			}
		}
	}

	/**
	 * Quick test to see if an ROI's bounds intersect a specified region.
	 * @param roi
	 * @param region
	 * @return true if the roi is non-null and its bounds intersect the region, false otherwise
	 */
	private static boolean roiBoundsIntersectsRegion(ROI roi, ImageRegion region) {
		return roi != null && roi.getZ() == region.getZ() && roi.getT() == region.getT() &&
				region.intersects(
						roi.getBoundsX(),
						roi.getBoundsY(),
						Math.max(roi.getBoundsWidth(), 1e-3), // Handle points / lines with 0 width or height
						Math.max(roi.getBoundsHeight(), 1e-3));
	}


	/**
	 * Get a color to use to fill the bounding box when showing an object's name
	 * @param objectColorInt
	 * @return
	 */
	private Color getNameRectangleColor(Integer objectColorInt) {
		float darken = 0.6f;
		return ColorToolsAwt.getCachedColor(
				Math.round(ColorTools.red(objectColorInt) * darken),
				Math.round(ColorTools.green(objectColorInt) * darken),
				Math.round(ColorTools.blue(objectColorInt) * darken),
				128
		);
	}

	/**
	 * Find a point around which to display an object's name, if required.
	 * @param roi the ROI
	 * @return a suitable point, or null if no point could be found
	 */
	private Point2 findNamePointForROI(ROI roi) {
		double x = getTargetNamePointX(roi);
		double y = getTargetNamePointY(roi);
		if (Double.isNaN(x) || Double.isNaN(y) || roi.isEmpty())
			return null;
		if (roi instanceof RectangleROI || roi instanceof EllipseROI) {
			// Use top centre for rectangle and ellipses
			return new Point2(x, y);
		} else if (roi instanceof LineROI) {
			// Use centroids for lines (2 points only)
			return new Point2(roi.getCentroidX(), roi.getCentroidY());
		} else {
			Point2 target = new Point2(x, y);
			return roi.getAllPoints().stream()
					.filter(p -> Math.abs(p.getY() - target.getY()) < 1e-3)
					.min(Comparator.comparingDouble(p -> p.distanceSq(target)))
					.orElse(null);
		}
	}

	/*
	 * Get the x-coordinate corresponding to where we'd like the name to be displayed
	 * (close to the ROI center).
	 */
	private static double getTargetNamePointX(ROI roi) {
		double x = roi.getCentroidX();
		if (Double.isFinite(x))
			return x;
		return roi.getBoundsX() + roi.getBoundsWidth() / 2.0;
	}

	/*
	 * Get the x-coordinate corresponding to where we'd like the name to be displayed
	 * (close to the top).
	 */
	private static double getTargetNamePointY(ROI roi) {
		return roi.getBoundsY();
	}
	
	private List<PathObject> getOrQueryLazyViewportDetections(
			qupath.lib.rust.RustLazyHierarchyBacking lazyBacking,
			ImageRegion region,
			int z, int t,
			long hierarchyEventCount,
			long optTimestamp,
			OverlayOptions overlayOptions) {
		CachedLazyViewport cached = this.cachedLazyViewport;
		if (cached != null && cached.matches(lazyBacking, z, t, hierarchyEventCount, optTimestamp, region)) {
			return cached.objects();
		}
		// Build 1.5x-padded world bounding rectangle (25% margin on each side) to amortize pan/zoom and tileAvailable repaints
		int padX = Math.max(64, (int) Math.ceil(region.getWidth() * 0.25));
		int padY = Math.max(64, (int) Math.ceil(region.getHeight() * 0.25));
		int pMinX = region.getMinX() - padX;
		int pMinY = region.getMinY() - padY;
		int pWidth = region.getWidth() + padX * 2;
		int pHeight = region.getHeight() + padY * 2;
		ImageRegion paddedRegion = ImageRegion.createInstance(pMinX, pMinY, pWidth, pHeight, z, t);
		List<PathObject> paddedList = PathHierarchyImageServer.readLazyDetectionsForRegion(
				lazyBacking, paddedRegion, MAX_LAZY_VECTOR_DETECTIONS, overlayOptions);
		if (paddedList != null) {
			this.cachedLazyViewport = new CachedLazyViewport(
					lazyBacking, z, t, hierarchyEventCount, optTimestamp,
					paddedRegion.getMinX(), paddedRegion.getMinY(),
					paddedRegion.getMaxX(), paddedRegion.getMaxY(),
					paddedList);
			return paddedList;
		}
		// Padded region exceeded cap: retry exact viewport once so tileAvailable repaints at same view still hit cache
		List<PathObject> exactList = PathHierarchyImageServer.readLazyDetectionsForRegion(
				lazyBacking, region, MAX_LAZY_VECTOR_DETECTIONS, overlayOptions);
		if (exactList != null) {
			this.cachedLazyViewport = new CachedLazyViewport(
					lazyBacking, z, t, hierarchyEventCount, optTimestamp,
					region.getMinX(), region.getMinY(),
					region.getMaxX(), region.getMaxY(),
					exactList);
		}
		return exactList;
	}

	private void warmSubdivisionAsync(
			final PathObjectHierarchy hierarchy,
			final ImagePlane plane,
			final ImageData<BufferedImage> targetImageData) {
		synchronized (pendingSubdivisions) {
			Set<ImagePlane> planes = pendingSubdivisions.computeIfAbsent(hierarchy, h -> new HashSet<>());
			if (!planes.add(plane)) {
				return;
			}
		}
		SUBDIVISION_EXECUTOR.submit(() -> {
			try {
				var subdiv = hierarchy.getCellSubdivision(plane);
				if (subdiv.isEmpty()) {
					hierarchy.getDetectionSubdivision(plane);
				}
			} catch (Exception e) {
				logger.warn("Error computing subdivision asynchronously: {}", e.getLocalizedMessage(), e);
			} finally {
				synchronized (pendingSubdivisions) {
					Set<ImagePlane> planes = pendingSubdivisions.get(hierarchy);
					if (planes != null) {
						planes.remove(plane);
						if (planes.isEmpty()) {
							pendingSubdivisions.remove(hierarchy);
						}
					}
				}
				Platform.runLater(() -> {
					if (this.imageData != targetImageData) {
						return;
					}
					clearCachedOverlay();
					if (regionStore != null && overlayServer != null) {
						regionStore.notifyTileListeners(overlayServer.getPath(), null);
					}
				});
			}
		});
	}

	/**
	 * Clear previously-cached tiles for this overlay.
	 */
	public void clearCachedOverlay() {
		this.cachedLazyViewport = null;
		if (regionStore != null && overlayServer != null)
			regionStore.clearCacheForServer(overlayServer);
		syncCurrentEventCount();
	}

	private void clearAllCachedOverlays() {
		this.cachedLazyViewport = null;
		List<PathHierarchyImageServer> serversToClear = new ArrayList<>();
		synchronized (overlayServerCache) {
			for (CachedOverlayEntry entry : overlayServerCache.values()) {
				if (entry != null && entry.server != null)
					serversToClear.add(entry.server);
			}
		}
		PathHierarchyImageServer currentServer = this.overlayServer;
		if (regionStore != null) {
			for (PathHierarchyImageServer s : serversToClear) {
				regionStore.clearCacheForServer(s);
			}
			if (currentServer != null && !serversToClear.contains(currentServer))
				regionStore.clearCacheForServer(currentServer);
		}
		syncCurrentEventCount();
	}

	private void syncCurrentEventCount() {
		ImageData<BufferedImage> current = this.imageData;
		if (current == null || current.getHierarchy() == null) {
			this.lastPaintedHierarchyEventCount = -1L;
			return;
		}
		long eventCount = current.getHierarchy().getEventCount();
		this.lastPaintedHierarchyEventCount = eventCount;
		synchronized (overlayServerCache) {
			CachedOverlayEntry entry = overlayServerCache.get(current);
			if (entry != null) {
				entry.hierarchyEventCount = eventCount;
			}
		}
	}
	
	/**
	 * Clear previously-cached tiles for a specified region of this overlay.
	 * @param region the region for which tiles should be removed
	 */
	public void clearCachedOverlayForRegion(ImageRegion region) {
		this.cachedLazyViewport = null;
		if (regionStore != null && overlayServer != null)
			regionStore.clearCacheForRequestOverlap(RegionRequest.createInstance(overlayServer.getPath(), 1, region));
		syncCurrentEventCount();
	}

	
	/**
	 * Comparator that makes use of levels, not only location.
	 * <p>
	 * Warning! Because levels are mutable, this can fail if used for sorting while the object hierarchy is being modified
	 * in another thread.
	 */
	private static class DetectionComparator implements Comparator<PathObject> {
		
		private Comparator<PathObject> baseComparator = DefaultPathObjectComparator.getInstance();

		@Override
		public int compare(PathObject o1, PathObject o2) {
			int level = Integer.compare(o1.getLevel(), o2.getLevel());
			if (level == 0)
				return baseComparator.compare(o1, o2);
			return level;
		}
		
	}
	
	
}
