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
  * 
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
*/

package qupath.lib.images.servers;

import org.locationtech.jts.geom.Geometry;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.color.ColorModelFactory;
import qupath.lib.images.servers.ImageServerBuilder.ServerBuilder;
import qupath.lib.regions.ImageRegion;
import qupath.lib.regions.RegionRequest;
import qupath.lib.roi.GeometryTools;

import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.WritableRaster;
import java.io.IOException;
import java.net.URI;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.LinkedHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Map.Entry;
import java.util.Set;
import java.util.TreeSet;
import java.util.UUID;
import java.util.concurrent.ConcurrentHashMap;

/**
 * An ImageServer that combines regions from multiple separate ImageServers, 
 * repositioning these as necessary to generate one larger field of view.
 * <p>
 * Regions are currently defined within a JSON file passed as the 'path' argument, 
 * and this also contains the full paths to the other ImageServers.
 * 
 * @author Pete Bankhead
 *
 */
public class SparseImageServer extends AbstractTileableImageServer {
	
	private static final Logger logger = LoggerFactory.getLogger(SparseImageServer.class);
	
	private final ImageServerMetadata metadata;
	
	private String path;
	
	private SparseImageServerManager manager;
	
	private transient ColorModel colorModel;
	
	private int originZ = 0, originT = 0;
	private int originX = 0, originY = 0;
	
	SparseImageServer(List<SparseImageServerManagerRegion> regions, String path) throws IOException {
		this(createManager(regions), path);
	}
	
	/**
	 * Create a new SparseImageServer.
	 * @param manager manager defining the regions to include
	 * @param path path to use as an identifier for the server
	 * @throws IOException
	 */
	private SparseImageServer(SparseImageServerManager manager, String path) throws IOException {
		super();
		
		logger.trace("Creating SparseImageServer with path {}", path);
		
		this.manager = manager;
		
		ImageServerMetadata metadata = null;
		
		int x1 = Integer.MAX_VALUE, y1 = Integer.MAX_VALUE, x2 = -Integer.MAX_VALUE, y2 = -Integer.MAX_VALUE;
		
		List<String> paths = new ArrayList<>();
		
		int minZ = Integer.MAX_VALUE;
		int maxZ = -Integer.MAX_VALUE;
		int minT = Integer.MAX_VALUE;
		int maxT = -Integer.MAX_VALUE;
		
		for (ImageRegion region: manager.getRegions()) {
			if (region.getX() < x1)
				x1 = region.getX();
			if (region.getY() < y1)
				y1 = region.getY();
			if (region.getX() + region.getWidth() > x2)
				x2 = region.getX() + region.getWidth();
			if (region.getY() + region.getHeight() > y2)
				y2 = region.getY() + region.getHeight();
			
			if (region.getZ() < minZ)
				minZ = region.getZ();
			if (region.getZ() > maxZ)
				maxZ = region.getZ();
			
			if (region.getT() < minT)
				minT = region.getT();
			if (region.getT() > maxT)
				maxT = region.getT();

			ImageServer<BufferedImage> server = null;
			
			// Read the first server if we need it
			if (metadata == null || path == null) {
				server = manager.getServer(region, 1);
				if (metadata == null) {
					metadata = server.getMetadata();
					colorModel = metadata.isRGB()
							? new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB).getColorModel()
							: ColorModelFactory.createColorModel(metadata.getPixelType(), metadata.getChannels());
				}
				if (path == null)
					paths.add(region.toString() + " (" + server.getPath() + ")");
			}
		}
		if (path == null)
			path = getClass().getName() + ": " + String.join(", ", paths);
		// Here, we assume origin at zero
//		int width = x2;
//		int height = y2;
		
		this.path = path;
		
		originX = x1;
		originY = y1;
		int width = x2 - x1;
		int height = y2 - y1;
		originZ = minZ;
		originT = minT;
		
		this.metadata = new ImageServerMetadata.Builder(metadata)
//				.id(path)
//				.id(UUID.randomUUID().toString())
				.name("Sparse image (" + manager.getRegions().size() + " regions)")
				.sizeZ(maxZ - minZ + 1) // TODO: Handle non-zero bases for z-stacks
				.sizeT(maxT - minT + 1) // TODO: Handle non-zero bases for time points
				.width(width)
				.height(height)
				.preferredTileSize(1024, 1024)
				.levelsFromDownsamples(manager.getAvailableDownsamples())
				.build();
		
	}
	
	@Override
	protected ColorModel getDefaultColorModel() {
		return colorModel;
	}
	
	@Override
	public Collection<URI> getURIs() {
		Set<URI> uris = new LinkedHashSet<>();
		for (var builder : manager.serverMap.keySet())
			uris.addAll(builder.getURIs());
		return uris;
	}
	
	/**
	 * Returns a UUID.
	 */
	@Override
	protected String createID() {
		return path;
	}
	
	/**
	 * Get the manager, which defines from whence the regions originate.
	 * @return
	 */
	public SparseImageServerManager getManager() {
		return manager;
	}

	@Override
	public String getServerType() {
		return "Sparse image server";
	}

	@Override
	public ImageServerMetadata getOriginalMetadata() {
		return metadata;
	}
	
	@Override
	protected ServerBuilder<BufferedImage> createServerBuilder() {
		List<SparseImageServerManagerRegion> resolutions = new ArrayList<>();
		for (var entry : manager.regionMap.entrySet())
			resolutions.add(new SparseImageServerManagerRegion(entry.getKey(), entry.getValue()));
		return new ImageServers.SparseImageServerBuilder(getMetadata(), resolutions, getPath());
	}
	
	@Override
	public void close() throws Exception {
		manager.close();
		super.close();
	}
	

	@Override
	protected BufferedImage readTile(final TileRequest tileRequest) throws IOException {
		
		WritableRaster raster = null;
		ColorModel tileColorModel = colorModel;
		
		for (ImageRegion subRegion : manager.getRegions()) {
			
			if (subRegion.getZ() != tileRequest.getZ() + originZ ||
					subRegion.getT() != tileRequest.getT() + originT)
				continue;
			
			double downsample = tileRequest.getRegionRequest().getDownsample();
			if (subRegion.intersects(tileRequest.getImageX() + originX, tileRequest.getImageY() + originY, tileRequest.getImageWidth(), tileRequest.getImageHeight())) {
				// If we overlap, request the overlapping portion
				ImageServer<BufferedImage> serverTemp = manager.getServer(subRegion, downsample);
				
				// Get image coordinates for bounding box of valid region
				int x1 = Math.max(tileRequest.getImageX() + originX, subRegion.getX());
				int y1 = Math.max(tileRequest.getImageY() + originY, subRegion.getY());
				int x2 = Math.min(tileRequest.getImageX() + originX + tileRequest.getImageWidth(), subRegion.getX() + subRegion.getWidth());
				int y2 = Math.min(tileRequest.getImageY() + originY + tileRequest.getImageHeight(), subRegion.getY() + subRegion.getHeight());
				
				// Determine request coordinates
				// TODO: Test whether sparse images with pyramidal regions work, or images stored as single planes at pre-specified downsamples
				int xr = x1 - subRegion.getX();
				int yr = y1 - subRegion.getY();
				int xr2 = x2 - subRegion.getX();
				int yr2 = y2 - subRegion.getY();
				double requestDownsample = downsample;

				RegionRequest requestTemp = RegionRequest.createInstance(
						serverTemp.getPath(), requestDownsample,
						xr, yr, xr2-xr, yr2-yr, tileRequest.getZ() + originZ, tileRequest.getT() + originT);
				
				BufferedImage imgTemp = null;
				if (serverTemp instanceof qupath.lib.rust.RustTiffImageServer) {
					imgTemp = serverTemp.readRegion(requestTemp);
				} else {
					synchronized (serverTemp) {
						imgTemp = serverTemp.readRegion(requestTemp);
					}
				}
				
				if (imgTemp == null)
					continue;
				
				// If we don't have an output image yet, create a compatible one
				if (raster == null) {
					raster = imgTemp.getRaster().createCompatibleWritableRaster(tileRequest.getTileWidth(), tileRequest.getTileHeight());
					if (tileColorModel == null || !tileColorModel.isCompatibleRaster(raster)) {
						tileColorModel = imgTemp.getColorModel();
					}
				}
				
				int x = (int)Math.round((x1 - tileRequest.getImageX() - originX) / downsample);
				int y = (int)Math.round((y1 - tileRequest.getImageY() - originY) / downsample);
				int w = Math.min(imgTemp.getWidth(), raster.getWidth()-x);
				int h = Math.min(imgTemp.getHeight(), raster.getHeight()-y);
				raster.setDataElements(x, y, w, h, imgTemp.getRaster().getDataElements(0, 0, w, h, null));
			}
		}
		
		// To avoid problems with returning nulls, create an empty compatible raster where needed - 
		// reusing an existing raster where possible to reduce memory requirements.
		if (raster == null) {
			return getEmptyTile(tileRequest.getTileWidth(), tileRequest.getTileHeight(), true);
		}
		return new BufferedImage(tileColorModel, raster, false, null);
	}

	/**
	 * Read a bounded set of representative samples from sub-regions on plane {@code (z, t)} for display
	 * histogram computation, avoiding full-resolution mosaic rasterization across large sparse canvases.
	 *
	 * @param z zero-based z-slice index in this server's coordinates
	 * @param t zero-based timepoint index in this server's coordinates
	 * @param maxTotalPixels approximate upper bound on total pixels across all returned samples
	 * @return map of mosaic-coordinate region requests to sampled images
	 * @throws IOException if reading a sub-region fails
	 */
	public Map<RegionRequest, BufferedImage> readHistogramSamples(int z, int t, long maxTotalPixels) throws IOException {
		List<ImageRegion> matching = new ArrayList<>();
		for (ImageRegion r : manager.getRegions()) {
			if (r.getZ() == z + originZ && r.getT() == t + originT) {
				matching.add(r);
			}
		}
		if (matching.isEmpty()) {
			return Collections.emptyMap();
		}
		int maxRegions = Math.min(matching.size(), 8);
		List<ImageRegion> picked = new ArrayList<>(maxRegions);
		if (matching.size() <= maxRegions) {
			picked.addAll(matching);
		} else {
			for (int i = 0; i < maxRegions; i++) {
				int idx = (int) Math.round((double) i * (matching.size() - 1) / (maxRegions - 1));
				picked.add(matching.get(idx));
			}
		}

		long budget = Math.max(65_536L, maxTotalPixels);
		long perRegionBudget = Math.max(16_384L, budget / Math.max(1, picked.size()));
		double baseDownsample = getDownsampleForResolution(nResolutions() - 1);
		Map<RegionRequest, BufferedImage> samples = new LinkedHashMap<>();

		for (ImageRegion sub : picked) {
			ImageServer<BufferedImage> subServer = manager.getServer(sub, baseDownsample);
			if (subServer == null) {
				continue;
			}
			int subW = Math.min(sub.getWidth(), subServer.getWidth());
			int subH = Math.min(sub.getHeight(), subServer.getHeight());
			if (subW <= 0 || subH <= 0) {
				continue;
			}
			long subPixels = (long) subW * subH;
			RegionRequest subReq;
			double reqDownsample;
			if (subServer.nResolutions() <= 1 && subPixels > 2_097_152L) {
				// Single-resolution sub-server > 2M px: crop a centered window at downsample=1.0
				// so AbstractTileableImageServer never allocates a huge full-res intermediate raster.
				double scale = Math.sqrt((double) perRegionBudget / subPixels);
				int cw = Math.max(64, Math.min(subW, (int) Math.round(subW * scale)));
				int ch = Math.max(64, Math.min(subH, (int) Math.round(subH * scale)));
				int cx = (subW - cw) / 2;
				int cy = (subH - ch) / 2;
				reqDownsample = 1.0;
				subReq = RegionRequest.createInstance(subServer.getPath(), 1.0, cx, cy, cw, ch, sub.getZ(), sub.getT());
			} else {
				reqDownsample = Math.max(1.0, Math.sqrt((double) subPixels / perRegionBudget));
				subReq = RegionRequest.createInstance(subServer.getPath(), reqDownsample, 0, 0, subW, subH, sub.getZ(), sub.getT());
			}
			BufferedImage img;
			if (subServer instanceof qupath.lib.rust.RustTiffImageServer) {
				img = subServer.readRegion(subReq);
			} else {
				synchronized (subServer) {
					img = subServer.readRegion(subReq);
				}
			}
			if (img != null) {
				RegionRequest mosaicKey = RegionRequest.createInstance(
						this.path,
						reqDownsample,
						sub.getX() - originX + subReq.getX(),
						sub.getY() - originY + subReq.getY(),
						subReq.getWidth(),
						subReq.getHeight(),
						z,
						t);
				samples.put(mosaicKey, img);
			}
		}
		return samples;
	}
	
	
	/**
	 * Builder to create a new {@link SparseImageServer}.
	 */
	public static class Builder {
		
		private SparseImageServerManager manager = new SparseImageServerManager();
		
		/**
		 * Add a region based on a JSON representation of an ImageServer.
		 * @param region the region within this image where the pixels requested from the server should be positioned
		 * @param downsample the downsample value for the represented region
		 * @param builder the ServerBuilder representation of the server to include
		 * @return
		 * 
		 * @see ImageServers
		 */
		public synchronized Builder jsonRegion(ImageRegion region, double downsample, ServerBuilder<BufferedImage> builder) {
			manager.addRegionServer(region, downsample, builder);
			return this;
		}
		
		/**
		 * Add a region based on an existing ImageServer.
		 * @param region the region within this image where the pixels requested from the server should be positioned
		 * @param downsample the downsample value for the represented region
		 * @param server the server to include, supplying pixels for the region
		 * @return
		 */
		public synchronized Builder serverRegion(ImageRegion region, double downsample, ImageServer<BufferedImage> server) {
			manager.addRegionServer(region, downsample, server);
			return this;
		}
		
		/**
		 * Build a new SparseImageServer.
		 * @return
		 * @throws IOException
		 */
		public SparseImageServer build() throws IOException {
			return new SparseImageServer(manager, null);
		}
		
	}
	
	
	List<SparseImageServerManagerRegion> getRegions() {
		List<SparseImageServerManagerRegion> regions = new ArrayList<>();
		for (Entry<ImageRegion, List<SparseImageServerManagerResolution>> entry : manager.regionMap.entrySet()) {
			regions.add(new SparseImageServerManagerRegion(entry.getKey(), entry.getValue()));
		}
		return regions;
	}
	
	
	/**
	 * Split a {@link SparseImageServer} into multiple servers, whereby each split server represents one connected region.
	 * This can be useful whenever a sparse server contains (for example) multiple pieces of tissue with a substantial gap between them, 
	 * because it allows each piece to be treated as a separate image.
	 * 
	 * @param server the sparse server to be split
	 * @param distancePixels the maximum separation between regions for them to be considered part of the same server after splitting.
	 *                       Must be a positive value or zero; suggested default is 1.
	 * @param permitBoundsOverlap if true, the bounding boxes for each server may overlap. If unsure, it is strongly advised to use 'false', since 
	 *                            otherwise part of a returned server may be 'empty' because the corresponding region was assigned to another server, 
	 *                            creating the misleading impression there was nothing there.
	 * @return
	 * @throws IOException
	 */
	public static List<SparseImageServer> splitConnectedRegions(SparseImageServer server, double distancePixels, boolean permitBoundsOverlap) throws IOException {
		if (distancePixels < 0)
			throw new IllegalArgumentException("Minimum pixel distance must be >= 0");
		
		// Create a union of all regions
		var regions = server.getRegions();
		var map = new LinkedHashMap<SparseImageServerManagerRegion, Geometry>();
		for (var region : regions) {
			map.put(region, GeometryTools.regionToGeometry(region.getRegion()));
		}
		var allGeometries = GeometryTools.union(map.values());
		
		// Buffer if necessary
		if (distancePixels > 0)
			allGeometries = allGeometries.buffer(distancePixels);
				
		// If we are using bounding boxes, we need another round
		if (allGeometries.getNumGeometries() > 1 && !permitBoundsOverlap) {
			var bounds = new ArrayList<Geometry>();
			for (int i = 0; i < allGeometries.getNumGeometries(); i++) {
				bounds.add(allGeometries.getGeometryN(i).getEnvelope());
			}
			allGeometries = GeometryTools.union(bounds);
		}
		
		// Check how many distinct geometries we have
		if (allGeometries.getNumGeometries() == 1)
			return Collections.singletonList(server);

		// Return a new server for each distinct geometry
		var splitMap = new LinkedHashMap<Geometry, List<SparseImageServerManagerRegion>>();
		for (int i = 0; i < allGeometries.getNumGeometries(); i++) {
			splitMap.put(allGeometries.getGeometryN(i), new ArrayList<>());
		}
		for (var entry : map.entrySet()) {
			var region = entry.getKey();
			var geom = entry.getValue();
			for (var entrySplit : splitMap.entrySet()) {
				if (entrySplit.getKey().covers(geom))
					entrySplit.getValue().add(region);
			}
		}
		var servers = new ArrayList<SparseImageServer>();
		for (var list : splitMap.values()) {
			servers.add(new SparseImageServer(list, UUID.randomUUID().toString()));
		}
		return servers;
	}
	

	static SparseImageServerManager createManager(List<SparseImageServerManagerRegion> regions) {
		SparseImageServerManager manager = new SparseImageServerManager();
		for (SparseImageServerManagerRegion region : regions) {
			for (SparseImageServerManagerResolution resolution : region.resolutions)
				manager.addRegionServer(region.region, resolution.getDownsample(), resolution.getServerBuilder());
		} 
		return manager;
	}
	
		
	/**
	 * Helper class for SparseImageServers, capable of returning the appropriate ImageServer for 
	 * different ImageRegions and different resolutions.
	 * <p>
	 * This also allows serialization/deserialization with JSON.
	 */
	public static class SparseImageServerManager implements AutoCloseable {
		
		private Map<ImageRegion, List<SparseImageServerManagerResolution>> regionMap = new LinkedHashMap<>();
		private Set<Double> downsamples = new TreeSet<>();
		
		private transient List<ImageRegion> regionList;
		private transient Map<ServerBuilder<BufferedImage>, ImageServer<BufferedImage>> serverMap = new ConcurrentHashMap<>();
		private transient ConcurrentHashMap<ServerBuilder<BufferedImage>, Object> builderLocks = new ConcurrentHashMap<>();
		
		/**
		 * Add the path to a new ImageServer for a specified region & downsample.
		 * 
		 * @param region
		 * @param downsample
		 * @param serverBuilder
		 */
		private synchronized void addRegionServer(ImageRegion region, double downsample, ServerBuilder<BufferedImage> serverBuilder) {
			resetCaches();
			
			List<SparseImageServerManagerResolution> resolutions = regionMap.get(region);
			if (resolutions == null) {
				resolutions = new ArrayList<>();
				regionMap.put(region, resolutions);
			}
			downsamples.add(downsample);
			int ind = 0;
			while (ind < resolutions.size() && downsample > resolutions.get(ind).getDownsample()) {
				ind++;
			}
			resolutions.add(ind, new SparseImageServerManagerResolution(serverBuilder, downsample));
		}
		
		/**
		 * Add a new ImageServer for a specified region & downsample.
		 * <p>
		 * This is useful for creating a sparse server in a script, relying on pre-created servers.
		 * 
		 * @param region
		 * @param downsample
		 * @param server
		 */
		private synchronized void addRegionServer(ImageRegion region, double downsample, ImageServer<BufferedImage> server) {
			ServerBuilder<BufferedImage> builder = server.getBuilder();
			 if (!serverMap.containsKey(builder))
				serverMap.put(builder, server);
			 addRegionServer(region, downsample, builder);
		 }
		
		private void resetCaches() {
			regionList = null;
		}
		

		/**
		 * Get an unmodifiable collection for all available regions.
		 * <p>
		 * This can be used to iterate through regions to check which overlap a request.
		 * @return
		 */
		public synchronized Collection<ImageRegion> getRegions() {
			if (regionList == null) {
				regionList = new ArrayList<>(regionMap.keySet());
				regionList = Collections.unmodifiableList(regionList);
			}
			return regionList;
		}
		
		/**
		 * Request the server for a specific downsample.
		 * <p>
		 * Note that this does not aim to return a server for any arbitrary region; rather, 
		 * a server <i>must</i> exist for the specified region and downsample, otherwise this will return {@code null}. 
		 * 
		 * @param region specified region to which the server should correspond (must be found within {@code getRegions()})
		 * @param downsample specified downsample for the server (must be found within {@code getDownsamples()})
		 * @return
		 * @throws IOException 
		 */
		public ImageServer<BufferedImage> getServer(ImageRegion region, double downsample) throws IOException {
			// Resolve builder under monitor briefly, then build outside synchronized(this) using a per-builder lock
			ServerBuilder<BufferedImage> builder;
			synchronized (this) {
				// Get the best resolution map for the specified region & return null if none found
				List<SparseImageServerManagerResolution> resolutions = regionMap.get(region);
				if (resolutions == null || resolutions.isEmpty())
					return null;
				int level = resolutions.size() - 1;
				while (level > 0 && resolutions.get(level).getDownsample() > downsample) {
					level--;
				}
				builder = resolutions.get(level).getServerBuilder();
			}

			// Create a new ImageServer if we need to, or reuse an existing one
			// Note: the same server might be reused for multiple regions/resolutions if they have the same path
			ImageServer<BufferedImage> server = serverMap.get(builder);
			if (server != null)
				return server;

			Object lock = builderLocks.computeIfAbsent(builder, k -> new Object());
			synchronized (lock) {
				server = serverMap.get(builder);
				if (server == null) {
					try {
						server = builder.build();
					} catch (IOException e) {
						throw e;
					} catch (Exception e) {
						throw new IOException(e);
					}
					serverMap.put(builder, server);
				}
			}
			return server;
		}

		@Override
		public void close() throws Exception {
			for (ImageServer<BufferedImage> server : serverMap.values())
				server.close();
		}
		
		double[] getAvailableDownsamples() {
			return downsamples.stream().mapToDouble(d -> d).toArray();
		}
		
	}
	
	static class SparseImageServerManagerRegion {
		
		private ImageRegion region;
		private List<SparseImageServerManagerResolution> resolutions;
		
		SparseImageServerManagerRegion(ImageRegion region, List<SparseImageServerManagerResolution> resolutions) {
			this.region = region;
			this.resolutions = resolutions;
		}
		
		public ImageRegion getRegion() {
			return region;
		}
		
		public List<SparseImageServerManagerResolution> getResolutions() {
			return Collections.unmodifiableList(resolutions);
		}
		
	}
	
	
	static class SparseImageServerManagerResolution {
		
		private final double downsample;
		private final ServerBuilder<BufferedImage> serverBuilder;

		SparseImageServerManagerResolution(ServerBuilder<BufferedImage> serverBuilder, double downsample) {
			this.serverBuilder = serverBuilder;
			this.downsample = downsample;
		}
		
		ServerBuilder<BufferedImage> getServerBuilder() {
			return serverBuilder;
		}
		
		double getDownsample() {
			return downsample;
		}
				
	}
	
}