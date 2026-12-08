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
 */

package qupath.lib.gui.images.stores;

import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.awt.common.AwtTools;
import qupath.lib.display.ImageDisplay;
import qupath.lib.images.servers.GeneratingImageServer;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.ImageServerMetadata.ChannelType;
import qupath.lib.images.servers.PixelType;
import qupath.lib.regions.RegionRequest;
import qupath.lib.rust.RustCore;
import qupath.lib.rust.RustTiffImageServer;

import java.awt.Color;
import java.awt.Graphics;
import java.awt.Graphics2D;
import java.awt.Rectangle;
import java.awt.Shape;
import java.awt.geom.AffineTransform;
import java.awt.geom.Rectangle2D;
import java.awt.image.BufferedImage;
import java.awt.image.ImageObserver;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CancellationException;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.TimeoutException;


/**
 * An ImageRegionStore suitable for either Swing or JavaFX applications.
 *
 * @author Pete Bankhead
 *
 */
public class DefaultImageRegionStore extends AbstractImageRegionStore<BufferedImage> implements ImageRegionRenderer {

	private static final int DEFAULT_THUMBNAIL_WIDTH = 1000;

	/**
	 * Pyramid-gap tolerance for multi-level {@link RustTiffImageServer} slides (e.g. 4x pyramids [1, 4, 16]):
	 * when the next coarser pyramid level is within 1.25x of the requested downsample (and requested ds > 1.25),
	 * use the coarser level to avoid exploding tile count over SMB for a sub-25% resolution difference.
	 */
	static final double PYRAMID_GAP_TOLERANCE = 1.25;

	private static final int MAX_DIRECT_COMPOSITE_DIM = 4096;

	private static final Logger logger = LoggerFactory.getLogger(DefaultImageRegionStore.class);
	
	private static boolean DEBUG_TILES = false;

	private record ActiveDisplaySpec(
			String displayCachePath,
			long displayTimestamp,
			ImageDisplay.DisplaySnapshot snapshot) {}

	private final ConcurrentHashMap<String, ActiveDisplaySpec> activeDisplaySpecs = new ConcurrentHashMap<>();

	DefaultImageRegionStore(int thumbnailWidth, long tileCacheSize) {
		super(new BufferedImageSizeEstimator(), thumbnailWidth, tileCacheSize);
	}

	DefaultImageRegionStore(long tileCacheSize) {
		this(DEFAULT_THUMBNAIL_WIDTH, tileCacheSize);
	}

	/**
	 * Compute the effective paint downsample for {@code server}, applying a 1.25x pyramid-gap tolerance
	 * on multi-resolution {@link RustTiffImageServer}s when {@code downsampleFactor > 1.25} while keeping
	 * full resolution for {@code downsampleFactor <= 1.25}.
	 */
	public static double effectivePaintDownsample(ImageServer<?> server, double downsampleFactor) {
		if (!(server instanceof RustTiffImageServer) || server.nResolutions() <= 1 || downsampleFactor <= PYRAMID_GAP_TOLERANCE) {
			return downsampleFactor;
		}
		double limit = downsampleFactor * PYRAMID_GAP_TOLERANCE;
		double bestCoarser = -1.0;
		for (double d : server.getPreferredDownsamples()) {
			if (!Double.isFinite(d))
				continue;
			if (d > downsampleFactor && d <= limit) {
				if (bestCoarser < 0.0 || d < bestCoarser) {
					bestCoarser = d;
				}
			}
		}
		return bestCoarser > 0.0 ? bestCoarser : downsampleFactor;
	}

	private static boolean shouldUseDisplayCache(ImageServer<?> server) {
		return server != null
				&& !server.isRGB()
				&& server.getMetadata().getChannelType() != ChannelType.CLASSIFICATION
				&& (server.nChannels() > 1 || server.getPixelType() != PixelType.UINT8);
	}

	/**
	 * Capture the current immutable {@link ImageDisplay.DisplaySnapshot} for {@code server} so background
	 * {@code region-store-*} worker threads can pre-composite RGB display tiles off the JavaFX Application Thread.
	 */
	public void updateActiveDisplaySnapshot(ImageServer<BufferedImage> server, ImageRenderer imageDisplay) {
		if (server == null)
			return;
		String serverPath = server.getPath();
		if (serverPath == null)
			return;
		if (!shouldUseDisplayCache(server) || !(imageDisplay instanceof ImageDisplay display)) {
			activeDisplaySpecs.remove(serverPath);
			return;
		}
		long ts = display.getLastChangeTimestamp();
		String displayCachePath = serverPath + display.getUniqueID();
		ActiveDisplaySpec existing = activeDisplaySpecs.get(serverPath);
		if (existing != null
				&& existing.displayTimestamp() == ts
				&& existing.displayCachePath().equals(displayCachePath)) {
			return;
		}
		ImageDisplay.DisplaySnapshot snap = display.captureDirectSnapshot();
		if (snap != null && display.getLastChangeTimestamp() == ts) {
			activeDisplaySpecs.put(serverPath, new ActiveDisplaySpec(displayCachePath, ts, snap));
		} else if (snap == null) {
			activeDisplaySpecs.remove(serverPath);
		}
	}

	@Override
	protected void onTileLoadedOffThread(
			final ImageServer<BufferedImage> server,
			final RegionRequest request,
			final BufferedImage imgTile,
			final Map<RegionRequest, BufferedImage> targetCache) {
		if (server == null || request == null || imgTile == null || targetCache == null)
			return;
		if (server instanceof GeneratingImageServer || !shouldUseDisplayCache(server))
			return;
		String serverPath = server.getPath();
		if (serverPath == null)
			return;
		ActiveDisplaySpec spec = activeDisplaySpecs.get(serverPath);
		if (spec == null)
			return;
		RegionRequest requestCache = RegionRequest.createInstance(spec.displayCachePath(), request.getDownsample(), request);
		if (targetCache.containsKey(requestCache))
			return;
		BufferedImage rgbTile = ImageDisplay.applyTransformsFromSnapshot(imgTile, spec.snapshot(), null);
		if (rgbTile != null && activeDisplaySpecs.get(serverPath) == spec) {
			targetCache.put(requestCache, rgbTile);
		}
	}
	

	/**
	 * Similar to paintRegion, but wait until all the tiles have arrived (or abort if it is taking too long)
	 *
	 * @param server
	 * @param g
	 * @param clipShapeVisible
	 * @param zPosition
	 * @param tPosition
	 * @param downsampleFactor
	 * @param observer
	 * @param imageDisplay
	 * @param timeoutMilliseconds Timeout after which a request is made from the PathImageServer directly, rather than waiting for tile requests.
	 */
	@Override
	@SuppressWarnings("unchecked")
	public void paintRegionCompletely(ImageServer<BufferedImage> server, Graphics g, Shape clipShapeVisible, int zPosition, int tPosition, double downsampleFactor, ImageObserver observer, ImageRenderer imageDisplay, long timeoutMilliseconds) {

//		if (downsampleFactor > 1)
//			((Graphics2D)g).setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_BILINEAR);
//		else
//			((Graphics2D)g).setRenderingHint(RenderingHints.KEY_INTERPOLATION, RenderingHints.VALUE_INTERPOLATION_NEAREST_NEIGHBOR);


		// Loop through and create the image
		List<TileWorker<BufferedImage>> workers = new ArrayList<>();
		BufferedImage imgTemp = null;

		for (RegionRequest request : ImageRegionStoreHelpers.getTilesToRequest(server, clipShapeVisible, downsampleFactor, zPosition, tPosition, null)) {

			Object result = requestImageTile(server, request, cache, true);

			// If we have an image, paint it & record coordinates
			if (result instanceof BufferedImage) {
				if (imageDisplay != null) {
					imgTemp = imageDisplay.applyTransforms((BufferedImage)result, imgTemp);
					g.drawImage(imgTemp, request.getX(), request.getY(), request.getWidth(), request.getHeight(), observer);
				} else
					g.drawImage((BufferedImage)result, request.getX(), request.getY(), request.getWidth(), request.getHeight(), observer);
			} else if (result instanceof TileWorker) {
				// If we've a tile worker, prepare for requesting its results soon...
				workers.add((TileWorker<BufferedImage>)result);
			}
		}

		// Loop through any workers now, drawing their tiles too
		for (TileWorker<BufferedImage> worker : workers) {
			BufferedImage imgTile = null;
			try {
				imgTile = worker.get(timeoutMilliseconds, TimeUnit.MILLISECONDS);
			} catch (CancellationException e) {
				logger.debug("Repaint skipped...");
				continue;
			} catch (InterruptedException e) {
				logger.debug("Tile request interrupted in 'paintRegionCompletely': {}", e.getLocalizedMessage());
				return;
			} catch (ExecutionException e) {
				logger.error("Execution exception in 'paintRegionCompletely'", e);
				return;
			} catch (TimeoutException e) {
				// If we timed out, try reading directly
				logger.warn("Timed out requesting region ({} ms)... {}", timeoutMilliseconds, worker.getRequest());
				RegionRequest request = worker.getRequest();
				if (server.isEmptyRegion(request))
					imgTile = null;
				else {
					if (worker.cancel(false)) {
						try {
							imgTile = server.readRegion(request);
							if (imgTile != null)
								cache.put(request, imgTile);
						} catch (IOException e1) {
							logger.warn("Unable to read tile for " + request, e1);
						}
					} else
						try {
							imgTile = worker.get();
						} catch (InterruptedException e1) {
							logger.warn("Tile request interrupted; {}", e1.getLocalizedMessage());
						} catch (ExecutionException e1) {
							logger.warn("Execution exception during tile request: {}", e1.getLocalizedMessage());
						} catch (CancellationException e1) {
							logger.warn("Tile request cancelled: {}", e1.getLocalizedMessage());
						}
				}
			}
			if (imgTile == null)
				continue;
			RegionRequest request = worker.getRequest();
			if (imageDisplay != null) {
				imgTemp = imageDisplay.applyTransforms(imgTile, imgTemp);
				g.drawImage(imgTemp, request.getX(), request.getY(), request.getWidth(), request.getHeight(), observer);

			} else
				g.drawImage(imgTile, request.getX(), request.getY(), request.getWidth(), request.getHeight(), observer);
		}

	}


	@Override
	public void paintRegion(ImageServer<BufferedImage> server, Graphics g, Shape clipShapeVisible, int zPosition, int tPosition, double downsampleFactor, BufferedImage imgThumbnail, ImageObserver observer, ImageRenderer imageDisplay) {
		paintRegion(server, g, clipShapeVisible, zPosition, tPosition, downsampleFactor, imgThumbnail, observer, imageDisplay, true);
	}

	/**
	 * Paint an image region, optionally suppressing new asynchronous tile requests (e.g. during active
	 * interactive scroll-wheel zooming so transient intermediate zoom levels render from cached tiles /
	 * off-heap RAM at 60 FPS without flooding I/O).
	 */
	public void paintRegion(ImageServer<BufferedImage> server, Graphics g, Shape clipShapeVisible, int zPosition, int tPosition, double downsampleFactor, BufferedImage imgThumbnail, ImageObserver observer, ImageRenderer imageDisplay, boolean allowNewTileRequests) {
		double effectiveDs = effectivePaintDownsample(server, downsampleFactor);
		updateActiveDisplaySnapshot(server, imageDisplay);
		boolean paintedDirect = paintRegionInternal(server, g, clipShapeVisible, zPosition, tPosition, effectiveDs, imgThumbnail, observer, imageDisplay, allowNewTileRequests);
		if (allowNewTileRequests && !paintedDirect) {
			registerRequest(null, server, clipShapeVisible, effectiveDs, zPosition, tPosition);
		}
	}

	private boolean tryPaintViewportDirectCached(
			RustTiffImageServer rustServer,
			Graphics g,
			Shape clipShapeVisible,
			int zPosition,
			int tPosition,
			double effectiveDownsample,
			ImageObserver observer,
			ImageDisplay display,
			long displayTimestamp) {
		if (!RustCore.isTiffCompositeTileCachedAvailable()
				|| clipShapeVisible == null
				|| !(g instanceof Graphics2D g2d)) {
			return false;
		}
		int level = rustServer.resolveLevelForDownsample(effectiveDownsample);
		if (level < 0 || level >= rustServer.nResolutions()) {
			return false;
		}
		double lds = rustServer.getDownsampleForResolution(level);
		var lvlMeta = rustServer.getMetadata().getLevel(level);
		int lvlW = lvlMeta.getWidth();
		int lvlH = lvlMeta.getHeight();
		if (lvlW <= 0 || lvlH <= 0 || lds <= 0.0 || !Double.isFinite(lds)) {
			return false;
		}

		Rectangle2D clipRect = clipShapeVisible.getBounds2D();
		double visMinX = Math.max(0.0, clipRect.getMinX());
		double visMinY = Math.max(0.0, clipRect.getMinY());
		double visMaxX = Math.min(rustServer.getWidth(), clipRect.getMaxX());
		double visMaxY = Math.min(rustServer.getHeight(), clipRect.getMaxY());
		if (visMaxX <= visMinX || visMaxY <= visMinY) {
			return true;
		}

		int lx = Math.max(0, Math.min(lvlW - 1, (int) Math.floor(visMinX / lds)));
		int ly = Math.max(0, Math.min(lvlH - 1, (int) Math.floor(visMinY / lds)));
		int lx1 = Math.max(lx + 1, Math.min(lvlW, (int) Math.ceil(visMaxX / lds)));
		int ly1 = Math.max(ly + 1, Math.min(lvlH, (int) Math.ceil(visMaxY / lds)));
		int lw = lx1 - lx;
		int lh = ly1 - ly;
		if (lw <= 0 || lh <= 0) {
			return false;
		}

		int worldX = (int) Math.round(lx * lds);
		int worldY = (int) Math.round(ly * lds);
		int worldW = (int) Math.round(lx1 * lds - worldX);
		int worldH = (int) Math.round(ly1 * lds - worldY);
		if (worldW <= 0 || worldH <= 0) {
			return false;
		}

		AffineTransform tx = g2d.getTransform();
		double pxPerWorldX = Math.hypot(tx.getScaleX(), tx.getShearY());
		double pxPerWorldY = Math.hypot(tx.getShearX(), tx.getScaleY());
		int screenW = (Double.isFinite(pxPerWorldX) && pxPerWorldX > 0.0)
				? (int) Math.ceil(worldW * pxPerWorldX)
				: (int) Math.ceil(worldW / Math.max(effectiveDownsample, 1e-6));
		int screenH = (Double.isFinite(pxPerWorldY) && pxPerWorldY > 0.0)
				? (int) Math.ceil(worldH * pxPerWorldY)
				: (int) Math.ceil(worldH / Math.max(effectiveDownsample, 1e-6));

		int dstW = Math.max(1, Math.min(Math.min(lw, MAX_DIRECT_COMPOSITE_DIM), Math.max(1, screenW)));
		int dstH = Math.max(1, Math.min(Math.min(lh, MAX_DIRECT_COMPOSITE_DIM), Math.max(1, screenH)));

		BufferedImage vpImg = display.tryCompositeRegionDirectCached(
				rustServer, level, lx, ly, lw, lh, zPosition, tPosition, dstW, dstH, 1.0f, null);
		if (vpImg == null) {
			return false;
		}
		if (displayTimestamp != display.getLastChangeTimestamp()) {
			return true;
		}
		g2d.drawImage(vpImg, worldX, worldY, worldW, worldH, observer);
		return true;
	}

	private boolean paintRegionInternal(ImageServer<BufferedImage> server, Graphics g, Shape clipShapeVisible, int zPosition, int tPosition, double downsampleFactor, BufferedImage imgThumbnail, ImageObserver observer, ImageRenderer imageDisplay, boolean allowNewTileRequests) {

		double effectiveDs = effectivePaintDownsample(server, downsampleFactor);

		// If we're compositing channels, it's worthwhile to cache RGB tiles for so long as the ImageDisplay remains constant
		boolean useDisplayCache = shouldUseDisplayCache(server);
		long displayTimestamp = imageDisplay == null ? 0L : imageDisplay.getLastChangeTimestamp();

		// 1-shot non-blocking viewport composite directly from Rust OVERVIEW_RAM / TILE_RAM:
		// composites only visible screen pixels instead of looping over 30+ tiles on the FX thread.
		if (server instanceof RustTiffImageServer rustServer
				&& imageDisplay instanceof ImageDisplay display
				&& useDisplayCache
				&& !(server instanceof GeneratingImageServer)) {
			if (tryPaintViewportDirectCached(rustServer, g, clipShapeVisible, zPosition, tPosition, effectiveDs, observer, display, displayTimestamp)) {
				return true;
			}
		}

		// Check if we have all the regions required for this request
		List<RegionRequest> requests = ImageRegionStoreHelpers.getTilesToRequest(server, clipShapeVisible, effectiveDs, zPosition, tPosition, null);

		// If we should be painting recursively, ending up with the thumbnail (or Rust overview RAM), do so
		boolean allowRecursiveFallback = imgThumbnail != null
				|| (server instanceof RustTiffImageServer && server.nResolutions() > 1);
		if (allowRecursiveFallback) {
			Rectangle missingBounds = null;
			for (RegionRequest request : requests) {
				// Load the image
				BufferedImage img = getCachedTile(server, request);
				if (img == null && !cache.containsKey(request)) {
					if (missingBounds == null)
						missingBounds = AwtTools.getBounds(request);
					else
						missingBounds = missingBounds.union(AwtTools.getBounds(request));
				}
			}

			// If we are missing regions, try (recursively) to repaint at a lower resolution
			if (missingBounds != null) {
				double[] preferredDownsamples = server.getPreferredDownsamples();
				Arrays.sort(preferredDownsamples);
				double nextDownsample = -1; // -1 is the flag that indicates that we don't have a lower resolution to go to
				for (double d : preferredDownsamples) {
					if (d > Math.max(effectiveDs, 1)) {
						nextDownsample = d;
						break;
					}
				}
				// Get the next downsample level if we can
				if (nextDownsample > 0) {
					boolean fallbackAllowNew = imgThumbnail != null && allowNewTileRequests;
					paintRegionInternal(server, g, missingBounds, zPosition, tPosition, nextDownsample, imgThumbnail, observer, imageDisplay, fallbackAllowNew);
				} else if (imgThumbnail != null) {
					// The best we can do is paint the thumbnail
					if (imageDisplay != null) {
						BufferedImage imgTemp = imageDisplay.applyTransforms(imgThumbnail, null);
						imgThumbnail = imgTemp;
					}
					g.drawImage(imgThumbnail, 0, 0, server.getWidth(), server.getHeight(), observer);
				}
			}
		}

		String displayCachePath = null;
		if (useDisplayCache) {
			if (imageDisplay == null)
				displayCachePath = "RGB::" + server.getPath();
			else if (server != null)
				displayCachePath = server.getPath() + imageDisplay.getUniqueID();
		}

		// Loop through and draw whatever tiles we've got
		BufferedImage imgTemp = null;
		for (RegionRequest request : requests) {
			// Load the image (suppress spawning new workers during active interactive zoom window)
			BufferedImage img = allowNewTileRequests
					? getCachedRegion(server, request)
					: getCachedTile(server, request);

			// If there is no image tile, try to get a lower-resolution version to draw -
			// this can actually paint over previously-available regions, but they will be repainted again when this region's request comes through
			if (img == null)
				continue;

			// If we have an image, paint it & record coordinates
			// Apply any required color transformations
			if (imageDisplay != null || useDisplayCache) {
				// We can abort now - we know the display has changed, additional painting is futile...
				if (imageDisplay != null && displayTimestamp != imageDisplay.getLastChangeTimestamp())
					return false;
				if (useDisplayCache) {
					// Apply transforms, creating & caching new temp images
					RegionRequest requestCache = RegionRequest.createInstance(displayCachePath, request.getDownsample(), request);
					imgTemp = cache.get(requestCache);
					if (imgTemp == null) {
						if (imageDisplay != null)
							imgTemp = imageDisplay.applyTransforms(img, null);
						else {
							imgTemp = new BufferedImage(img.getWidth(), img.getHeight(), BufferedImage.TYPE_INT_ARGB);
							Graphics2D g2d = imgTemp.createGraphics();
							g2d.drawImage(img, 0, 0, null);
							g2d.dispose();
						}
						// Store this if we know we've still got the same display settings
						// This avoids making the cache inconsistent
						if (imgTemp != null && (imageDisplay == null || displayTimestamp == imageDisplay.getLastChangeTimestamp()))
							cache.put(requestCache, imgTemp);
						else
							return false;
					}
				} else {
					// Apply transforms, trying to reuse temp image
					if (imgTemp != null && (imgTemp.getWidth() != img.getWidth() || imgTemp.getHeight() != img.getHeight()))
						imgTemp = null;
					if (imageDisplay != null)
						imgTemp = imageDisplay.applyTransforms(img, imgTemp);
					else
						imgTemp = img;
				}
				img = imgTemp;
			}
			g.drawImage(img, request.getX(), request.getY(), request.getWidth(), request.getHeight(), observer);
			if (DEBUG_TILES) {
				g.setColor(Color.RED);
				g.drawRect(request.getX(), request.getY(), request.getWidth(), request.getHeight());				
			}
		}
		return false;
	}

	@Override
	public synchronized void clearCache(final boolean stopWaiting) {
		activeDisplaySpecs.clear();
		super.clearCache(stopWaiting);
	}

	@Override
	public synchronized void clearCacheForServer(final ImageServer<BufferedImage> server) {
		if (server != null && server.getPath() != null) {
			activeDisplaySpecs.remove(server.getPath());
		}
		super.clearCacheForServer(server);
	}

	@Override
	public void close() {
		activeDisplaySpecs.clear();
		super.close();
	}


}
