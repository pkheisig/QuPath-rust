/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2014 - 2016 The Queen's University of Belfast, Northern Ireland
 * Contact: IP Management (ipmanagement@qub.ac.uk)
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
  * 
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
*/

package qupath.lib.gui.images.servers;

import org.locationtech.jts.geom.Geometry;
import org.locationtech.jts.io.WKBReader;
import qupath.lib.analysis.DelaunayTools;
import qupath.lib.awt.common.AwtTools;
import qupath.lib.color.ColorToolsAwt;
import qupath.lib.geom.Point2;
import qupath.lib.gui.viewer.OverlayOptions;
import qupath.lib.gui.viewer.PathObjectPainter;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.AbstractTileableImageServer;
import qupath.lib.images.servers.GeneratingImageServer;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.ImageServerBuilder.ServerBuilder;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.ImageServerMetadata.ImageResolutionLevel;
import qupath.lib.images.servers.PixelType;
import qupath.lib.images.servers.TileRequest;
import qupath.lib.objects.DefaultPathObjectConnectionGroup;
import qupath.lib.objects.PathDetectionObject;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectConnections;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.lib.regions.ImagePlane;
import qupath.lib.regions.ImageRegion;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.GeometryTools;
import qupath.lib.roi.ROIs;
import qupath.lib.roi.interfaces.ROI;
import qupath.lib.rust.RustCore;
import qupath.lib.rust.RustLazyHierarchyBacking;
import qupath.lib.rust.RustQpDataCodec;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.ref.Reference;
import java.net.URI;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collection;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.UUID;
import java.util.stream.Collectors;


/**
 * A special {@link ImageServer} implementation that doesn't have a backing image, but rather
 * constructs tiles on request from a {@link PathObjectHierarchy} and its detection objects.
 * 
 * @author Pete Bankhead
 *
 */
public class PathHierarchyImageServer extends AbstractTileableImageServer implements GeneratingImageServer<BufferedImage> {
	
//	public static String DEFAULT_PREFIX = "OVERLAY::";
	static long counter = 0;
	
	private static final int LAZY_DET_KIND_MASK =
			(1 << RustQpDataCodec.KIND_DETECTION)
			| (1 << RustQpDataCodec.KIND_CELL)
			| (1 << RustQpDataCodec.KIND_TILE);

	private static final ThreadLocal<WKBReader> TL_WKB_READER =
			ThreadLocal.withInitial(() -> new WKBReader(GeometryTools.getDefaultFactory()));

	/**
	 * Prefix used for the path of all instances of this class.
	 * This can be used to help with caching (and in particular with clearing caches selectively).
	 */
	public static String DEFAULT_PREFIX = "OVERLAY::";
	
	private ImageServerMetadata originalMetadata;
	
	private String prefix;
	private ImageData<BufferedImage> imageData;
	private ImageServer<BufferedImage> server;
	private OverlayOptions options;
	private PathObjectHierarchy hierarchy;
	
	/**
	 * Constructor.
	 * @param imageData the image data
	 * @param options options defining how objects will be painted
	 */
	public PathHierarchyImageServer(final ImageData<BufferedImage> imageData, final OverlayOptions options) {
		this(DEFAULT_PREFIX + " " + counter + "::", imageData, options);
	}
	
//	public PathHierarchyImageServer(final ImageServer<BufferedImage> server, final PathObjectHierarchy hierarchy, final OverlayOptions options) {
//		this(DEFAULT_PREFIX + " " + counter + "::", server, hierarchy, options);
//	}
	
	
	private PathHierarchyImageServer(final String prefix, final ImageData<BufferedImage> imageData, final OverlayOptions options) {
		super();
		this.imageData = imageData;
		this.prefix = prefix;
		this.server = imageData.getServer();
		this.hierarchy = imageData.getHierarchy();
		this.options = options;
		
		double minDim = Math.min(server.getWidth(), server.getHeight());
//		double maxDim = Math.max(server.getWidth(), server.getHeight());
		double nextDownsample = 1.0;
		var levelBuilder = new ImageResolutionLevel.Builder(server.getWidth(), server.getHeight());
		do {
			levelBuilder.addLevelByDownsample(nextDownsample);
			nextDownsample *= 4.0;
		} while ((minDim / nextDownsample) >= 512);
		
//		String path = getPath();
//		cache.entrySet().removeIf(r -> path.equals(r.getKey().getPath()));
		
		// Set metadata, using the underlying server as a basis
		this.originalMetadata = new ImageServerMetadata.Builder(server.getOriginalMetadata())
				.preferredTileSize(256, 256)
				.levels(levelBuilder.build())
				.pixelType(PixelType.UINT8)
				.channels(ImageChannel.getDefaultRGBChannels())
				.rgb(true)
				.build();
	}
	
	/**
	 * Returns null (does not support ServerBuilders).
	 */
	@Override
	protected ServerBuilder<BufferedImage> createServerBuilder() {
		return null;
	}
	
	@Override
	public Collection<URI> getURIs() {
		return Collections.emptyList();
	}
	
	/**
	 * Returns a unique overlay server ID starting with {@link #DEFAULT_PREFIX} and containing the
	 * underlying image server's path so {@code QuPathViewer.tileAvailable()} and
	 * {@code QuPathViewer.requiresTileRegion()} match async overlay tiles.
	 */
	@Override
	protected String createID() {
		String idPrefix = (prefix != null && prefix.startsWith(DEFAULT_PREFIX)) ? prefix : DEFAULT_PREFIX;
		String basePath = server != null ? server.getPath() : "";
		return idPrefix + UUID.randomUUID() + "::" + basePath;
	}

	private Collection<PathObject> getObjectsToPaint(RegionRequest request) {
//		Rectangle region = request.getBounds();
		return hierarchy.getAllDetectionsForRegion(request, null);
	}
	
	/**
	 * Returns true if there are no objects to be painted within the requested region.
	 */
	@Override
	public boolean isEmptyRegion(RegionRequest request) {
		var lazy = hierarchy.getLazyRustBacking();
		if (lazy != null && !lazy.isMaterialized()
				&& javafx.application.Platform.isFxApplicationThread()
				&& !lazy.isRtreeReady()) {
			RustQpDataCodec.warmRtreeAsync(lazy, true);
			// Never block FX waiting for R*-tree build; allow async tile workers to render once ready
			return false;
		}
		// We have detections in the region
		if (hierarchy.hasObjectsForRegion(PathDetectionObject.class, request))
			return false;
		// We don't have detections, and we definitely don't have connections to paint
		if (!options.getShowConnections())
			return true;
		// We have legacy connections to paint - these may overlap the region
		if (imageData.getProperty(DefaultPathObjectConnectionGroup.KEY_OBJECT_CONNECTIONS) != null)
			return false;
		// Check if we have a cached subdivision that overlaps the region; never compute synchronously here
		ImagePlane plane = request.getImagePlane();
		var cellSubdivision = hierarchy.getCachedCellSubdivision(plane);
		var detectionSubdivision = hierarchy.getCachedDetectionSubdivision(plane);
		if (cellSubdivision == null || detectionSubdivision == null)
			return false;
		return cellSubdivision.getObjectsForRegion(request).isEmpty()
				&& detectionSubdivision.getObjectsForRegion(request).isEmpty();
	}

	@Override
	public String getServerType() {
		return "Overlay";
	}

	@Override
	public ImageServerMetadata getOriginalMetadata() {
		return originalMetadata;
	}

	/**
	 * Throws an exception - metadata should not be set for a hierarchy image server directly.  Any changes should be made to the underlying
	 * image server for which this server represents an object hierarchy.
	 */
	@Override
	public void setMetadata(ImageServerMetadata metadata) {
		throw new IllegalArgumentException("Metadata cannot be set for a hierarchy image server!");
	}

	@Override
	protected BufferedImage createDefaultRGBImage(int width, int height) {
//		GraphicsConfiguration gc = GraphicsEnvironment.getLocalGraphicsEnvironment().getDefaultScreenDevice().getDefaultConfiguration();
//		return gc.createCompatibleImage(width, height, Transparency.TRANSLUCENT);
		return new BufferedImage(width, height, BufferedImage.TYPE_INT_ARGB);
	}
	
	@Override
	protected BufferedImage readTile(TileRequest tileRequest) throws IOException {
		RegionRequest request = tileRequest.getRegionRequest();
//		long startTime = System.currentTimeMillis();
		
		// Get connections
		Object o = options.getShowConnections() ? imageData.getProperty(DefaultPathObjectConnectionGroup.KEY_OBJECT_CONNECTIONS) : null;
		PathObjectConnections connections = (o instanceof PathObjectConnections) ? (PathObjectConnections)o : null;

		// If we have cells, show them
		// Otherwise, show any detections we have (only when no legacy connections are present)
		DelaunayTools.Subdivision subdivision = null;
		if (options.getShowConnections() && connections == null) {
			subdivision = hierarchy.getCellSubdivision(tileRequest.getImagePlane());
			if (subdivision.isEmpty())
				subdivision = hierarchy.getDetectionSubdivision(tileRequest.getImagePlane());
		}

		// Zero-copy fast path: rasterize visible detections directly from mmap'd .qprust store without
		// materializing a single Java PathCellObject!
		var lazy = hierarchy.getLazyRustBacking();
		if (lazy != null
				&& !options.getShowConnections()
				&& options.getMeasurementMapper() == null
				&& options.getShowObjectPredicate() == null
				&& options.getDetectionDisplayMode() != qupath.lib.gui.viewer.OverlayOptions.DetectionDisplayMode.CENTROIDS) {
			double downsampleFactor = request.getDownsample();
			int width = tileRequest.getTileWidth();
			int height = tileRequest.getTileHeight();
			BufferedImage img = createDefaultRGBImage(width, height);
			var db = img.getRaster().getDataBuffer();
			if (db instanceof java.awt.image.DataBufferInt dbi) {
				boolean showBoundaries = options.getShowCellBoundaries();
				boolean showNuclei = options.getShowCellNuclei();
				boolean fill = options.getFillDetections();
				int flags = (fill ? 1 : 0) | 2 | (showBoundaries ? 4 : 0) | (showNuclei ? 8 : 0);
				if (options.isPathClassHidden(null)) {
					flags |= 16;
				}
				int fillAlpha = fill ? 96 : 0;
				int defaultColor = qupath.lib.gui.prefs.PathPrefs.colorDefaultObjectsProperty().getValue();
				int tileColor = qupath.lib.gui.prefs.PathPrefs.colorTileProperty().getValue();
				var classTable = lazy.getClassTable();
				int nc = classTable == null ? 0 : classTable.length;
				int[] classColors = new int[nc];
				byte[] classHidden = new byte[nc];
				for (int i = 0; i < nc; i++) {
					var pc = classTable[i];
					if (pc != null) {
						Integer col = pc.getColor();
						classColors[i] = col != null ? col : 0;
						classHidden[i] = options.isPathClassHidden(pc) ? (byte) 1 : (byte) 0;
					}
				}
				int drawn = lazy.rasterizeTile(
						width, height,
						(float) request.getX(), (float) request.getY(), (float) downsampleFactor,
						request.getZ(), request.getT(),
						flags, fillAlpha, defaultColor, tileColor,
						classColors, classHidden, dbi.getData());
				if (drawn == 0) {
					return null;
				}
				if (drawn > 0) {
					return img;
				}
				// drawn < 0 (e.g. -9 for WKB detection ROI): paint ONLY this tile in Java directly from the mmap'd store
				// WITHOUT triggering full 1.4M-object hierarchy.ensureMaterialized()!
				if (!lazy.isMaterialized()) {
					Arrays.fill(dbi.getData(), 0);
					List<PathObject> tileObjects = readLazyDetectionsForRegion(lazy, request, 0, options);
					if (tileObjects != null) {
						if (tileObjects.isEmpty()) {
							return null;
						}
						Graphics2D g2d = img.createGraphics();
						g2d.setClip(0, 0, width, height);
						double scale = 1.0 / downsampleFactor;
						g2d.scale(scale, scale);
						g2d.translate(-request.getX(), -request.getY());
						g2d.setClip(AwtTools.getBounds(request));
						PathObjectPainter.paintSpecifiedObjects(g2d, tileObjects, options, null, downsampleFactor);
						g2d.dispose();
						return img;
					}
				}
			}
		}

		// Use HashSet-backed getObjectsToPaint(request) so JTS Quadtree fallback never emits duplicate PathObjects
		// (prevents IllegalStateException: Duplicate key in Collectors.toMap and avoids double-painting).
		Collection<PathObject> objectsToPaint = getObjectsToPaint(request);
		List<PathObject> pathObjects = objectsToPaint.isEmpty()
				? Collections.emptyList()
				: new ArrayList<>(objectsToPaint);
		if (pathObjects.isEmpty()) {
			// We can only return null if no connections - otherwise we might still need to draw something
			if (!options.getShowConnections()) {
				return null;
			}
			if (connections == null && (subdivision == null || subdivision.isEmpty()))
				return null;
		}
		
		double downsampleFactor = request.getDownsample();
		int width = tileRequest.getTileWidth();
		int height = tileRequest.getTileHeight();
		BufferedImage img = createDefaultRGBImage(width, height);

		boolean canRustRasterize = qupath.lib.rust.RustCore.isAvailable()
				&& !options.getShowConnections()
				&& options.getShowObjectPredicate() == null
				&& options.getDetectionDisplayMode() != qupath.lib.gui.viewer.OverlayOptions.DetectionDisplayMode.CENTROIDS
				&& pathObjects.size() >= 64;

		if (canRustRasterize) {
			// Check if all objects share one hierarchy level (typical for detections/cells); only sort if multi-level
			int firstLevel = pathObjects.get(0).getLevel();
			boolean multiLevel = false;
			for (int i = 1; i < pathObjects.size(); i++) {
				if (pathObjects.get(i).getLevel() != firstLevel) {
					multiLevel = true;
					break;
				}
			}
			if (multiLevel) {
				var levels = pathObjects.stream().collect(Collectors.toMap(p -> p, p -> p.getLevel(), (a, b) -> a));
				Comparator<PathObject> comparator = Comparator.comparingInt((PathObject p) -> levels.get(p))
						.thenComparing(p -> p.getID());
				Collections.sort(pathObjects, comparator);
			}
			if (tryRustRasterizeTile(img, pathObjects, request, downsampleFactor)) {
				return img;
			}
		} else {
			// Because levels *can* change, we need to extract them first to avoid breaking the contract for comparable
			// in a multithreaded environment
			var levels = pathObjects.stream().collect(Collectors.toMap(p -> p, p -> p.getLevel(), (a, b) -> a));
			Comparator<PathObject> comparator = Comparator.comparingInt((PathObject p) -> levels.get(p))
					.thenComparing(p -> p.getID());
			Collections.sort(pathObjects, comparator);
		}

		Graphics2D g2d = img.createGraphics();
		g2d.setClip(0, 0, width, height);
//		g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
		double scale = 1.0/downsampleFactor;
		
//		g2d.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
		g2d.scale(scale, scale);
		g2d.translate(-request.getX(), -request.getY());
		// Note we don't want to pass a selection model, as selections shouldn't be included
		if (pathObjects != null && !pathObjects.isEmpty()) {
			g2d.setClip(AwtTools.getBounds(request));
			PathObjectPainter.paintSpecifiedObjects(g2d, pathObjects, options, null, downsampleFactor);
		}
		
		// See if we have any connections to draw
		if (connections != null) {
			// If we have connections from the legacy 'Delaunay cluster features 2D' command, show these
			PathObjectPainter.paintConnections(
					connections,
					hierarchy,
					g2d,
					imageData.isFluorescence() ? ColorToolsAwt.TRANSLUCENT_WHITE : ColorToolsAwt.TRANSLUCENT_BLACK,
					downsampleFactor,
					tileRequest.getImagePlane());
		} else if (subdivision != null) {
			PathObjectPainter.paintConnections(
					subdivision,
					hierarchy,
					g2d,
					imageData.isFluorescence() ? ColorToolsAwt.TRANSLUCENT_WHITE : ColorToolsAwt.TRANSLUCENT_BLACK,
					downsampleFactor,
					tileRequest.getImagePlane());
		}
		g2d.dispose();
		return img;
	}

	private boolean tryRustRasterizeTile(
			BufferedImage img, List<PathObject> pathObjects, RegionRequest request, double downsampleFactor) {
		var db = img.getRaster().getDataBuffer();
		if (!(db instanceof java.awt.image.DataBufferInt dbi))
			return false;
		boolean showBoundaries = options.getShowCellBoundaries();
		boolean showNuclei = options.getShowCellNuclei();
		boolean fill = options.getFillDetections();
		int mode = (fill ? 1 : 0) | 2; // fill + stroke
		int fillAlpha = fill ? 96 : 0;

		var mapper = options.getMeasurementMapper();
		var validMapper = (mapper != null && mapper.isValid()) ? mapper : null;

		double invDs = 1.0 / downsampleFactor;
		double originX = request.getX();
		double originY = request.getY();
		int tileW = img.getWidth();
		int tileH = img.getHeight();
		int[] pixels = dbi.getData();

		int[] offsets = null;
		int[] lens = null;
		int[] colors = null;
		float[] verts = null;
		int pCount = 0;
		int vCount = 0;

		int defaultColor = qupath.lib.gui.prefs.PathPrefs.colorDefaultObjectsProperty().getValue();
		int tileColor = qupath.lib.gui.prefs.PathPrefs.colorTileProperty().getValue();
		int tmaColor = qupath.lib.gui.prefs.PathPrefs.colorTMAProperty().getValue();
		List<PathObject> fallbackObjs = null;

		for (PathObject obj : pathObjects) {
			if (options.isHidden(obj))
				continue;
			int rgb;
			if (validMapper != null && obj.isDetection()) {
				if (!obj.hasMeasurements())
					continue;
				Integer mapped = validMapper.getColorForObject(obj);
				if (mapped == null)
					continue;
				int mappedAlpha = mapped >>> 24;
				// Filled tiles omit stroke under MeasurementMapper; translucent colormaps need per-object fill alpha
				if ((fill && obj.isTile()) || (mappedAlpha != 0 && mappedAlpha < 255)) {
					if (fallbackObjs == null) fallbackObjs = new ArrayList<>();
					fallbackObjs.add(obj);
					continue;
				}
				rgb = mapped;
			} else {
				Integer cObj = obj.getColor();
				if (cObj == null) {
					var pc = obj.getPathClass();
					if (pc != null)
						cObj = pc.getColor();
				}
				rgb = cObj != null ? cObj
						: (obj instanceof qupath.lib.objects.PathTileObject ? tileColor
						: (obj instanceof qupath.lib.objects.TMACoreObject ? tmaColor : defaultColor));
			}
			int argb = (rgb & 0x00FFFFFF) | 0xFF000000;

			{
				var primaryRoi = (obj instanceof qupath.lib.objects.PathCellObject cell)
						? (showBoundaries ? cell.getROI() : (showNuclei && cell.hasNucleus() ? cell.getNucleusROI() : null))
						: obj.getROI();
				if (primaryRoi != null
						&& primaryRoi.getBoundsWidth() * invDs <= 3.5
						&& primaryRoi.getBoundsHeight() * invDs <= 3.5) {
					int x0 = Math.max(0, (int) Math.floor((primaryRoi.getBoundsX() - originX) * invDs));
					int y0 = Math.max(0, (int) Math.floor((primaryRoi.getBoundsY() - originY) * invDs));
					int x1 = Math.min(tileW - 1, (int) Math.floor((primaryRoi.getBoundsX() + primaryRoi.getBoundsWidth() - originX) * invDs));
					int y1 = Math.min(tileH - 1, (int) Math.floor((primaryRoi.getBoundsY() + primaryRoi.getBoundsHeight() - originY) * invDs));
					if (x0 <= x1 && y0 <= y1) {
						int fillArgb = (rgb & 0x00FFFFFF) | (fillAlpha << 24);
						for (int py = y0; py <= y1; py++) {
							int rowOff = py * tileW;
							boolean yEdge = (py == y0 || py == y1);
							for (int px = x0; px <= x1; px++) {
								if (yEdge || px == x0 || px == x1) {
									pixels[rowOff + px] = argb;
								} else if (fill) {
									pixels[rowOff + px] = fillArgb;
								}
							}
						}
					}
					continue;
				}
			}

			if (offsets == null) {
				int estPolys = Math.max(64, downsampleFactor >= 6.0 ? 64 : pathObjects.size() * (showBoundaries && showNuclei ? 2 : 1));
				offsets = new int[estPolys];
				lens = new int[estPolys];
				colors = new int[estPolys];
				verts = new float[Math.max(1024, estPolys * 24)];
			}
			if (obj instanceof qupath.lib.objects.PathCellObject cell) {
				boolean fallbackCell = false;
				if (showBoundaries) {
					var r = cell.getROI();
					if (r instanceof qupath.lib.roi.PolygonROI poly) {
						int n = poly.getNumPoints();
						if (pCount == offsets.length) {
							offsets = java.util.Arrays.copyOf(offsets, offsets.length * 2);
							lens = java.util.Arrays.copyOf(lens, lens.length * 2);
							colors = java.util.Arrays.copyOf(colors, colors.length * 2);
						}
						if (vCount + n * 2 > verts.length) {
							verts = java.util.Arrays.copyOf(verts, Math.max(verts.length * 2, vCount + n * 2 + 1024));
						}
						offsets[pCount] = vCount;
						lens[pCount] = n * 2;
						colors[pCount] = argb;
						poly.copyCoordinatesInterleaved(verts, vCount);
						vCount += n * 2;
						pCount++;
					} else if (r != null) {
						fallbackCell = true;
					}
				}
				if (showNuclei && cell.hasNucleus() && !fallbackCell) {
					var nr = cell.getNucleusROI();
					if (nr instanceof qupath.lib.roi.PolygonROI poly) {
						int n = poly.getNumPoints();
						if (pCount == offsets.length) {
							offsets = java.util.Arrays.copyOf(offsets, offsets.length * 2);
							lens = java.util.Arrays.copyOf(lens, lens.length * 2);
							colors = java.util.Arrays.copyOf(colors, colors.length * 2);
						}
						if (vCount + n * 2 > verts.length) {
							verts = java.util.Arrays.copyOf(verts, Math.max(verts.length * 2, vCount + n * 2 + 1024));
						}
						offsets[pCount] = vCount;
						lens[pCount] = n * 2;
						colors[pCount] = argb;
						poly.copyCoordinatesInterleaved(verts, vCount);
						vCount += n * 2;
						pCount++;
					} else if (nr != null) {
						fallbackCell = true;
					}
				}
				if (fallbackCell) {
					if (fallbackObjs == null) fallbackObjs = new ArrayList<>();
					fallbackObjs.add(obj);
				}
			} else {
				var r = obj.getROI();
				if (r instanceof qupath.lib.roi.PolygonROI poly) {
					int n = poly.getNumPoints();
					if (pCount == offsets.length) {
						offsets = java.util.Arrays.copyOf(offsets, offsets.length * 2);
						lens = java.util.Arrays.copyOf(lens, lens.length * 2);
						colors = java.util.Arrays.copyOf(colors, colors.length * 2);
					}
					if (vCount + n * 2 > verts.length) {
						verts = java.util.Arrays.copyOf(verts, Math.max(verts.length * 2, vCount + n * 2 + 1024));
					}
					offsets[pCount] = vCount;
					lens[pCount] = n * 2;
					colors[pCount] = argb;
					poly.copyCoordinatesInterleaved(verts, vCount);
					vCount += n * 2;
					pCount++;
				} else if (r != null) {
					if (fallbackObjs == null) fallbackObjs = new ArrayList<>();
					fallbackObjs.add(obj);
				}
			}
		}
		if (pCount > 0) {
			if (pCount < offsets.length) {
				offsets = java.util.Arrays.copyOf(offsets, pCount);
				lens = java.util.Arrays.copyOf(lens, pCount);
				colors = java.util.Arrays.copyOf(colors, pCount);
			}
			if (vCount < verts.length) {
				verts = java.util.Arrays.copyOf(verts, vCount);
			}
			if (!qupath.lib.rust.RustCore.rasterizePolygons(
					img.getWidth(), img.getHeight(),
					(float) request.getX(), (float) request.getY(), (float) downsampleFactor,
					offsets, lens, colors, verts,
					mode, fillAlpha, dbi.getData())) {
				return false;
			}
		}
		if (fallbackObjs != null && !fallbackObjs.isEmpty()) {
			Graphics2D g2d = img.createGraphics();
			g2d.setClip(0, 0, img.getWidth(), img.getHeight());
			double scale = 1.0 / downsampleFactor;
			g2d.scale(scale, scale);
			g2d.translate(-request.getX(), -request.getY());
			g2d.setClip(AwtTools.getBounds(request));
			PathObjectPainter.paintSpecifiedObjects(g2d, fallbackObjs, options, null, downsampleFactor);
			g2d.dispose();
		}
		return true;
	}

	/**
	 * Reconstruct only the detections overlapping {@code region} directly from the mmap'd lazy Rust store
	 * without materializing the full hierarchy.
	 *
	 * @param lazy       the lazy Rust hierarchy backing
	 * @param region     visible image region (including z and t plane)
	 * @param maxObjects maximum number of intersecting detections to reconstruct ({@code <= 0} for unlimited);
	 *                   returns {@code null} if exceeded so the caller can fall back to tiled rasterization
	 * @return reconstructed detections (possibly empty), or {@code null} if unavailable, over limit, or on error
	 */
	public static List<PathObject> readLazyDetectionsForRegion(
			RustLazyHierarchyBacking lazy, ImageRegion region, int maxObjects) {
		return readLazyDetectionsForRegion(lazy, region, maxObjects, null);
	}

	/**
	 * Reconstruct only the visible detections overlapping {@code region} directly from the mmap'd lazy Rust store
	 * without materializing the full hierarchy.
	 *
	 * @param lazy       the lazy Rust hierarchy backing
	 * @param region     visible image region (including z and t plane)
	 * @param maxObjects maximum number of intersecting detections to reconstruct ({@code <= 0} for unlimited);
	 *                   returns {@code null} if exceeded so the caller can fall back to tiled rasterization
	 * @param options    optional {@link OverlayOptions} used to skip hidden classes and unneeded nucleus ROIs early
	 * @return reconstructed detections (possibly empty), or {@code null} if unavailable, over limit, or on error
	 */
	public static List<PathObject> readLazyDetectionsForRegion(
			RustLazyHierarchyBacking lazy, ImageRegion region, int maxObjects, OverlayOptions options) {
		if (lazy == null || lazy.isMaterialized() || region == null)
			return null;
		if (javafx.application.Platform.isFxApplicationThread() && !lazy.isRtreeReady()) {
			RustQpDataCodec.warmRtreeAsync(lazy, true);
			return null;
		}
		long handle = lazy.getStoreHandle();
		if (handle == 0L)
			return null;
		try {
			int[] hits = RustCore.storeQueryCapped(
					handle,
					(float) region.getMinX(), (float) region.getMinY(),
					(float) region.getMaxX(), (float) region.getMaxY(),
					region.getZ(), region.getT(),
					LAZY_DET_KIND_MASK,
					maxObjects);
			if (hits == null)
				return null;
			if (hits.length == 0)
				return Collections.emptyList();
			if (maxObjects > 0 && hits.length > maxObjects)
				return null;
			if (hits.length > 1)
				Arrays.sort(hits);
			RustCore.StoreView view = RustCore.storeView(handle);
			if (view == null)
				return null;
			MemorySegment objsSeg = view.objects();
			MemorySegment vertsSeg = view.verts();
			MemorySegment wkbSeg = view.wkb();
			PathClass[] classTable = lazy.getClassTable();
			boolean needNuclei = options == null || options.getShowCellNuclei();
			List<PathObject> result = new ArrayList<>(hits.length);
			WKBReader wkbReader = null;
			for (int idx : hits) {
				long base = (long) idx * RustCore.COMPACT_OBJECT_SIZE;
				int clsIdx = objsSeg.get(ValueLayout.JAVA_INT, base + 20);
				PathClass pc = (classTable != null && clsIdx >= 0 && clsIdx < classTable.length) ? classTable[clsIdx] : null;
				if (options != null && options.isPathClassHidden(pc))
					continue;
				int color = objsSeg.get(ValueLayout.JAVA_INT, base + 24);
				int z = objsSeg.get(ValueLayout.JAVA_INT, base + 28);
				int t = objsSeg.get(ValueLayout.JAVA_INT, base + 32);
				int roiOff = objsSeg.get(ValueLayout.JAVA_INT, base + 36);
				int roiLen = objsSeg.get(ValueLayout.JAVA_INT, base + 40);
				int nucOff = objsSeg.get(ValueLayout.JAVA_INT, base + 44);
				int nucLen = objsSeg.get(ValueLayout.JAVA_INT, base + 48);
				byte kind = objsSeg.get(ValueLayout.JAVA_BYTE, base + 96);
				byte roiKind = objsSeg.get(ValueLayout.JAVA_BYTE, base + 97);
				byte nucKind = objsSeg.get(ValueLayout.JAVA_BYTE, base + 98);
				byte objFlags = objsSeg.get(ValueLayout.JAVA_BYTE, base + 99);

				ImagePlane plane = (z == 0 && t == 0) ? ImagePlane.getDefaultPlane() : ImagePlane.getPlane(z, t);
				if ((roiKind == RustQpDataCodec.ROI_WKB_GEOMETRY
						|| (needNuclei && nucKind == RustQpDataCodec.ROI_WKB_GEOMETRY)) && wkbReader == null) {
					wkbReader = TL_WKB_READER.get();
				}
				ROI roi = decodeLazyRoi(roiKind, roiOff, roiLen, vertsSeg, wkbSeg, plane, wkbReader);
				if (roi == null)
					continue;
				PathObject obj;
				if (kind == RustQpDataCodec.KIND_CELL) {
					ROI nucRoi = (needNuclei && nucKind != RustQpDataCodec.ROI_NONE)
							? decodeLazyRoi(nucKind, nucOff, nucLen, vertsSeg, wkbSeg, plane, wkbReader)
							: null;
					obj = PathObjects.createCellObject(roi, nucRoi, pc, null);
				} else if (kind == RustQpDataCodec.KIND_TILE) {
					obj = PathObjects.createTileObject(roi, pc, null);
				} else {
					obj = PathObjects.createDetectionObject(roi, pc, null);
				}
				if ((objFlags & 2) != 0) {
					obj.setColor(color);
				}
				result.add(obj);
			}
			return result;
		} catch (Exception e) {
			return null;
		} finally {
			Reference.reachabilityFence(lazy);
		}
	}

	private static ROI decodeLazyRoi(
			byte kind, int off, int len,
			MemorySegment vertsSeg, MemorySegment wkbSeg,
			ImagePlane plane, WKBReader wkbReader) throws Exception {
		if (kind == RustQpDataCodec.ROI_NONE)
			return null;
		if (kind == RustQpDataCodec.ROI_WKB_GEOMETRY) {
			byte[] bytes = new byte[len];
			MemorySegment.copy(wkbSeg, ValueLayout.JAVA_BYTE, off, bytes, 0, len);
			Geometry geom = wkbReader.read(bytes);
			return GeometryTools.geometryToROI(geom, plane);
		}
		return switch (kind) {
			case RustQpDataCodec.ROI_POLYGON -> {
				int n = len / 2;
				double[] xs = new double[n];
				double[] ys = new double[n];
				for (int i = 0; i < n; i++) {
					xs[i] = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L);
					ys[i] = vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L + 1L);
				}
				yield ROIs.createPolygonROI(xs, ys, plane);
			}
			case RustQpDataCodec.ROI_RECTANGLE -> ROIs.createRectangleROI(
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 1L),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 2L),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 3L),
					plane);
			case RustQpDataCodec.ROI_ELLIPSE -> ROIs.createEllipseROI(
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 1L),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 2L),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 3L),
					plane);
			case RustQpDataCodec.ROI_LINE -> ROIs.createLineROI(
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 1L),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 2L),
					vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + 3L),
					plane);
			case RustQpDataCodec.ROI_POINTS -> {
				int n = len / 2;
				List<Point2> pts = new ArrayList<>(n);
				for (int i = 0; i < n; i++) {
					pts.add(new Point2(
							vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L),
							vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L + 1L)));
				}
				yield ROIs.createPointsROI(pts, plane);
			}
			case RustQpDataCodec.ROI_POLYLINE -> {
				int n = len / 2;
				List<Point2> pts = new ArrayList<>(n);
				for (int i = 0; i < n; i++) {
					pts.add(new Point2(
							vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L),
							vertsSeg.getAtIndex(ValueLayout.JAVA_FLOAT, off + i * 2L + 1L)));
				}
				yield ROIs.createPolylineROI(pts, plane);
			}
			default -> null;
		};
	}

}