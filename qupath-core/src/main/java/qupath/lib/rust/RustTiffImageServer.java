/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 */

package qupath.lib.rust;

import com.google.gson.Gson;
import com.google.gson.reflect.TypeToken;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.color.ColorModelFactory;
import qupath.lib.common.GeneralTools;
import qupath.lib.images.servers.AbstractTileableImageServer;
import qupath.lib.images.servers.ImageChannel;
import qupath.lib.images.servers.ImageServerBuilder.DefaultImageServerBuilder;
import qupath.lib.images.servers.ImageServerBuilder.ServerBuilder;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.ImageServerMetadata.ImageResolutionLevel;
import qupath.lib.images.servers.PixelType;
import qupath.lib.images.servers.ServerTools;
import qupath.lib.images.servers.TileRequest;

import java.awt.image.BandedSampleModel;
import java.awt.image.BufferedImage;
import java.awt.image.ColorModel;
import java.awt.image.DataBuffer;
import java.awt.image.DataBufferByte;
import java.awt.image.DataBufferDouble;
import java.awt.image.DataBufferFloat;
import java.awt.image.DataBufferInt;
import java.awt.image.DataBufferShort;
import java.awt.image.DataBufferUShort;
import java.awt.image.Raster;
import java.awt.image.WritableRaster;
import java.io.IOException;
import java.lang.foreign.Arena;
import java.lang.foreign.MemorySegment;
import java.lang.foreign.ValueLayout;
import java.lang.reflect.Type;
import java.net.URI;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.Collections;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.concurrent.ConcurrentHashMap;

/**
 * High-performance lock-free parallel OME-TIFF / BigTIFF / QPTIFF ImageServer backed by {@code qupath-rust-core}.
 * <p>
 * Decodes all channels of a tile in parallel via OS positional I/O ({@code pread}/{@code seek_read}) + Rayon,
 * bypassing Bio-Formats' synchronized reader pool and Java byte-parsing loops.
 */
public class RustTiffImageServer extends AbstractTileableImageServer {

    private static final Logger logger = LoggerFactory.getLogger(RustTiffImageServer.class);
    private static final Gson GSON = new Gson();

    private final URI uri;
    private final String[] args;
    private final int series;
    private final boolean openedByBioFormats;
    private final boolean multipleSeries;

    boolean hasMultipleSeries() {
        return multipleSeries;
    }
    private final long handle;
    private final ImageServerMetadata originalMetadata;
    private final ColorModel colorModel;
    private final int bytesPerSample;
    private final PixelType pixelType;
    private final boolean isRGB;

    private static final long NEGATIVE_CACHE_TTL_NANOS = 30_000_000_000L; // 30 s
    private static final int NEGATIVE_CACHE_MAX_ENTRIES = 256;
    private static final ConcurrentHashMap<String, Long> NEGATIVE_CACHE = new ConcurrentHashMap<>();

    private static final int MAX_OVERVIEW_CACHE_ENTRIES = 4;
    private static final int MAX_WARMED_OVERVIEW_KEYS = 256;
    private static final long MAX_RETAINED_SCRATCH_BYTES = 16L * 1024L * 1024L;

    // Tracks (handle, z, t) planes known to have been loaded into Rust's off-heap OVERVIEW_RAM
    private static final Map<String, Boolean> WARMED_OVERVIEWS = Collections.synchronizedMap(
            new LinkedHashMap<>(64, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, Boolean> eldest) {
                    return size() > MAX_WARMED_OVERVIEW_KEYS;
                }
            });

    // Cache precomputed Rust channel stats by (z, t) matching Rust's cached 0.01 histograms
    private final Map<String, List<ChannelStats>> statsCache = new ConcurrentHashMap<>();

    // Bounded LRU cache of full lowest-resolution overview BufferedImages by (level, z, t)
    // (Rust already caches overviews off-heap in OVERVIEW_RAM)
    private final Map<String, BufferedImage> overviewCache = Collections.synchronizedMap(
            new LinkedHashMap<>(8, 0.75f, true) {
                @Override
                protected boolean removeEldestEntry(Map.Entry<String, BufferedImage> eldest) {
                    return size() > MAX_OVERVIEW_CACHE_ENTRIES;
                }
            });

    // Reusable per-thread native scratch arena (capped at 16 MB; larger requests use a confined arena)
    private static final ThreadLocal<ScratchBuffer> SCRATCH = ThreadLocal.withInitial(ScratchBuffer::new);

    private static final class ScratchBuffer {
        private Arena arena;
        private MemorySegment seg;
        private long cap;

        MemorySegment ensure(long bytes) {
            if (bytes > cap || seg == null) {
                long alloc = Math.min(MAX_RETAINED_SCRATCH_BYTES, Math.max(bytes, 4L * 1024L * 1024L));
                arena = Arena.ofAuto();
                seg = arena.allocate(alloc, 16);
                cap = alloc;
            }
            return seg;
        }
    }

    // JSON DTOs matching src/tiff.rs
    private static final class ChannelDto {
        String name;
        int color;
    }

    private static final class LevelDto {
        int width;
        int height;
        int tile_width;
        int tile_height;
        double downsample;
    }

    private static final class MetaDto {
        int width;
        int height;
        int size_c;
        int size_z;
        int size_t;
        String pixel_type;
        int bytes_per_sample;
        boolean is_rgb;
        boolean multiple_series;
        int tile_width;
        int tile_height;
        Double pixel_width_microns;
        Double pixel_height_microns;
        Double z_spacing_microns;
        List<ChannelDto> channels;
        List<LevelDto> levels;
        String format;
    }

    public static final class ChannelStats {
        public double min;
        public double max;
        public double display_min;
        public double display_max;
        public int n_bins;
        public long[] counts;
    }

    private static void recordNegative(String key, long nowNanos) {
        if (NEGATIVE_CACHE.size() >= NEGATIVE_CACHE_MAX_ENTRIES) {
            NEGATIVE_CACHE.entrySet().removeIf(e -> nowNanos - e.getValue() >= NEGATIVE_CACHE_TTL_NANOS);
            if (NEGATIVE_CACHE.size() >= NEGATIVE_CACHE_MAX_ENTRIES) {
                NEGATIVE_CACHE.clear();
            }
        }
        NEGATIVE_CACHE.put(key, nowNanos);
    }

    public static RustTiffImageServer tryOpen(URI uri, String... args) {
        return tryOpenInternal(uri, false, args);
    }

    /** Keep Bio-Formats as the project's reader when accelerating its TIFF reads. */
    public static RustTiffImageServer tryOpenForBioFormats(URI uri, String... args) {
        return tryOpenInternal(uri, true, args);
    }

    private static RustTiffImageServer tryOpenInternal(URI uri, boolean openedByBioFormats, String... args) {
        if (!RustCore.isAvailable() || uri == null)
            return null;
        if (!"file".equalsIgnoreCase(uri.getScheme()))
            return null;
        // Preserve exact Bio-Formats semantics for URIs carrying query or fragment selectors (e.g. #2, ?series=, ?name=)
        if (uri.getRawQuery() != null || uri.getRawFragment() != null)
            return null;
        Path path = GeneralTools.toPath(uri);
        if (path == null)
            return null;
        Path fileName = path.getFileName();
        if (fileName == null)
            return null;
        String lower = fileName.toString().toLowerCase(Locale.ROOT);
        if (!(lower.endsWith(".tif") || lower.endsWith(".tiff") || lower.endsWith(".qptiff") || lower.endsWith(".btf")))
            return null;
        // Only accept empty args or ["--series", "<non-negative-int>"]; decline any other Bio-Formats flags
        // (e.g. --dims, --bfOptions, --name, -s, negative series, extra args) so Bio-Formats keeps exact semantics.
        int series = RustTiffPortability.parseSupportedSeriesArgs(args);
        if (series < 0)
            return null;
        String absPath = path.toAbsolutePath().toString();
        String negKey = absPath + "#" + series;
        long now = System.nanoTime();
        Long cachedNeg = NEGATIVE_CACHE.get(negKey);
        if (cachedNeg != null) {
            if (now - cachedNeg < NEGATIVE_CACHE_TTL_NANOS) {
                return null;
            }
            NEGATIVE_CACHE.remove(negKey, cachedNeg);
        }
        if (!Files.isRegularFile(path)) {
            recordNegative(negKey, now);
            return null;
        }
        try {
            RustTiffImageServer server = new RustTiffImageServer(uri, absPath, series, openedByBioFormats, args);
            if (openedByBioFormats && server.hasMultipleSeries() && server.args.length == 0) {
                server.close();
                return null; // Bio-Formats selects its default series when none was requested.
            }
            NEGATIVE_CACHE.remove(negKey);
            return server;
        } catch (Exception e) {
            recordNegative(negKey, System.nanoTime());
            logger.debug("RustTiffImageServer declined {}: {}", uri, e.getMessage());
            return null;
        }
    }

    private RustTiffImageServer(URI uri, String filePath, int series, boolean openedByBioFormats, String... args) throws IOException {
        super();
        this.uri = uri;
        this.args = args == null ? new String[0] : args.clone();
        this.series = series;
        this.openedByBioFormats = openedByBioFormats;

        long t0 = System.nanoTime();
        this.handle = RustCore.tiffOpen(filePath, series);
        if (this.handle == 0L) {
            throw new IOException("Rust TIFF reader could not open " + filePath);
        }
        String metaJson = RustCore.tiffMetadataJson(this.handle);
        if (metaJson == null) {
            throw new IOException("Failed to fetch Rust TIFF metadata for " + filePath);
        }
        MetaDto dto = GSON.fromJson(metaJson, MetaDto.class);
        if (dto == null || dto.width <= 0 || dto.height <= 0 || dto.levels == null || dto.levels.isEmpty()) {
            throw new IOException("Invalid Rust TIFF metadata for " + filePath);
        }

        this.pixelType = PixelType.valueOf(dto.pixel_type);
        this.bytesPerSample = dto.bytes_per_sample;
        this.isRGB = dto.is_rgb;
        this.multipleSeries = dto.multiple_series;

        List<ImageChannel> channels = new ArrayList<>(dto.size_c);
        // Match BioFormatsImageServer for packed RGB. The native reader also
        // supplies fallback channel names, which would mask Red, Green and Blue.
        if (isRGB) {
            channels.addAll(ImageChannel.getDefaultRGBChannels());
        } else if (dto.channels != null && dto.channels.size() == dto.size_c) {
            for (ChannelDto ch : dto.channels) {
                channels.add(ImageChannel.getInstance(ch.name, ch.color));
            }
        } else {
            channels.addAll(ImageChannel.getDefaultChannelList(dto.size_c));
        }

        var levelBuilder = new ImageResolutionLevel.Builder(dto.width, dto.height);
        for (LevelDto lvl : dto.levels) {
            levelBuilder.addLevel(lvl.downsample, lvl.width, lvl.height);
        }

        String imageName = Path.of(filePath).getFileName().toString();
        var metaBuilder = new ImageServerMetadata.Builder(
                getClass(),
                uri.toString(),
                dto.width,
                dto.height)
                .name(imageName)
                .sizeZ(dto.size_z)
                .sizeT(dto.size_t)
                .channels(channels)
                .rgb(isRGB)
                .pixelType(pixelType)
                .preferredTileSize(dto.tile_width > 0 ? dto.tile_width : 512, dto.tile_height > 0 ? dto.tile_height : 512)
                .levels(levelBuilder.build());

        if (dto.pixel_width_microns != null && dto.pixel_height_microns != null
                && dto.pixel_width_microns > 0 && dto.pixel_height_microns > 0) {
            metaBuilder.pixelSizeMicrons(dto.pixel_width_microns, dto.pixel_height_microns);
        }
        if (dto.size_z > 1 && dto.z_spacing_microns != null && dto.z_spacing_microns > 0) {
            metaBuilder.zSpacingMicrons(dto.z_spacing_microns);
        }

        this.originalMetadata = metaBuilder.build();
        this.colorModel = isRGB
                ? ColorModel.getRGBdefault()
                : ColorModelFactory.createColorModel(pixelType, channels);

        double ms = (System.nanoTime() - t0) / 1e6;
        logger.info("RustTiffImageServer opened {} ({}x{}, {}ch {}, {} levels) in {} ms",
                imageName, dto.width, dto.height, dto.size_c, pixelType, dto.levels.size(),
                String.format("%.1f", ms));
    }

    public static final String TILE_TAG_PROPERTY = "QUPATH_RUST_TILE_TAG";

    /**
     * Lightweight identity tag attached to pyramid-level {@link BufferedImage} tiles returned by
     * {@link RustTiffImageServer}, allowing {@code ImageDisplay.applyTransforms} to recomposite
     * directly from Rust's off-heap tile plane cache without copying Java pixel banks across FFM.
     */
    public record TileTag(
            RustTiffImageServer server,
            int level,
            int x,
            int y,
            int width,
            int height,
            int z,
            int t) {}

    public long getNativeHandle() {
        return handle;
    }

    /**
     * Return the preferred pyramid resolution level index for {@code downsample}.
     */
    public int resolveLevelForDownsample(double downsample) {
        return ServerTools.getPreferredResolutionLevel(this, downsample);
    }

    private volatile int[] cachedOverviewDims;

    /**
     * Return {@code [level, width, height]} of the preferred overview level cached off-heap in Rust.
     */
    public int[] getOverviewDims() {
        int[] d = cachedOverviewDims;
        if (d == null) {
            d = RustCore.tiffOverviewDims(handle);
            if (d != null) cachedOverviewDims = d;
        }
        return d;
    }

    private String warmedKey(int z, int t) {
        return handle + ":" + z + ":" + t;
    }

    /**
     * Lightweight O(1) check whether the overview for {@code (z, t)} is currently resident in Rust's
     * off-heap {@code OVERVIEW_RAM} cache. Never touches disk or SMB.
     * Queries Rust directly so evicted overviews never trigger synchronous FX-thread re-decompression.
     */
    public boolean hasCachedOverview(int z, int t) {
        int status = RustCore.tiffIsOverviewInRamStatus(handle, z, t);
        if (status >= 0) {
            return status > 0;
        }
        // Fallback only when running against an older dylib without qupath_tiff_is_overview_in_ram
        return WARMED_OVERVIEWS.containsKey(warmedKey(z, t));
    }

    /**
     * Warm the lowest-resolution overview planes + channel histograms into Rust off-heap RAM
     * and the local NVMe cache without allocating any Java pixel arrays.
     */
    public boolean preloadOverview(int z, int t) {
        boolean ok = RustCore.tiffPreloadOverview(handle, z, t);
        if (ok) {
            WARMED_OVERVIEWS.put(warmedKey(z, t), Boolean.TRUE);
        }
        return ok;
    }

    /**
     * Zero-copy direct composite of this slide's overview straight from Rust off-heap RAM into an RGB BufferedImage.
     * Avoids allocating or copying 100+ MB Java float[][] channel banks on every slide switch or channel toggle!
     */
    public BufferedImage compositeOverviewDirect(
            int z, int t,
            int[] chIndices, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int dstW, int dstH,
            BufferedImage reuse) {
        if (dstW <= 0 || dstH <= 0) return null;
        BufferedImage out = (reuse != null && reuse.getType() == BufferedImage.TYPE_INT_RGB
                && reuse.getWidth() == dstW && reuse.getHeight() == dstH)
                ? reuse
                : new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
        int[] dstPixels = ((DataBufferInt) out.getRaster().getDataBuffer()).getData();
        boolean ok = RustCore.tiffCompositeOverview(
                handle, z, t, chIndices, mins, maxs, colors, invert, gamma, dstW, dstH, dstPixels);
        if (ok) {
            WARMED_OVERVIEWS.put(warmedKey(z, t), Boolean.TRUE);
            return out;
        }
        return null;
    }

    /**
     * Non-blocking zero-copy direct composite of a pyramid level region {@code (level, x, y, w, h, z, t)}
     * strictly from Rust's off-heap {@code TILE_RAM} cache into an RGB {@link BufferedImage}.
     * <p>
     * Returns {@code null} immediately on any cache miss ({@code -5}) without touching disk, SMB, or decoding.
     */
    public BufferedImage compositeTileDirectCached(
            int level, int x, int y, int w, int h, int z, int t,
            int[] chIndices, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int dstW, int dstH,
            BufferedImage reuse) {
        if (!RustCore.isTiffCompositeTileCachedAvailable() || w <= 0 || h <= 0 || dstW <= 0 || dstH <= 0)
            return null;
        if (level < 0 || level >= nResolutions())
            return null;
        BufferedImage out = (reuse != null && reuse.getType() == BufferedImage.TYPE_INT_RGB
                && reuse.getWidth() == dstW && reuse.getHeight() == dstH)
                ? reuse
                : new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
        int[] dstPixels = ((DataBufferInt) out.getRaster().getDataBuffer()).getData();
        boolean ok = RustCore.tiffCompositeTileCached(
                handle, level, x, y, w, h, z, t,
                chIndices, mins, maxs, colors, invert, gamma, dstW, dstH, dstPixels);
        return ok ? out : null;
    }

    /**
     * Zero-copy direct composite of a pyramid level region {@code (level, x, y, w, h, z, t)}
     * straight from Rust's off-heap LRU decoded tile plane cache into an RGB {@link BufferedImage}
     * of size {@code dstW x dstH}.
     * <p>
     * Decodes only requested {@code chIndices} on cache miss (skipping unused channels) and
     * recomposites zoomed-in B&amp;C slider drags from off-heap RAM in &lt; 2 ms with zero
     * Java {@code DataBufferFloat} copies or GC pressure.
     */
    public BufferedImage compositeTileDirect(
            int level, int x, int y, int w, int h, int z, int t,
            int[] chIndices, float[] mins, float[] maxs, int[] colors,
            boolean invert, float gamma, int dstW, int dstH,
            BufferedImage reuse) {
        if (!RustTiffTileBridge.isAvailable() || w <= 0 || h <= 0 || dstW <= 0 || dstH <= 0)
            return null;
        if (level < 0 || level >= nResolutions())
            return null;
        BufferedImage out = (reuse != null && reuse.getType() == BufferedImage.TYPE_INT_RGB
                && reuse.getWidth() == dstW && reuse.getHeight() == dstH)
                ? reuse
                : new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
        int[] dstPixels = ((DataBufferInt) out.getRaster().getDataBuffer()).getData();
        boolean ok = RustTiffTileBridge.compositeTile(
                handle, level, x, y, w, h, z, t,
                chIndices, mins, maxs, colors, invert, gamma, dstW, dstH, dstPixels);
        return ok ? out : null;
    }

    /**
     * Compute (and cache) per-channel histograms and display ranges in parallel in Rust.
     */
    public List<ChannelStats> getOrComputeChannelStats(int z, int t, double saturation) {
        String key = z + ":" + t;
        return statsCache.computeIfAbsent(key, k -> {
            String json = RustCore.tiffChannelStatsJson(handle, z, t, 0.01);
            if (json == null)
                return null;
            Type listType = new TypeToken<List<ChannelStats>>() {}.getType();
            List<ChannelStats> parsed = GSON.fromJson(json, listType);
            if (parsed != null) {
                WARMED_OVERVIEWS.put(warmedKey(z, t), Boolean.TRUE);
            }
            return parsed;
        });
    }

    @Override
    public BufferedImage readRegion(final qupath.lib.regions.RegionRequest request) throws IOException {
        // Fast path: for multi-tile requests at an exact pyramid resolution level, decode all overlapping tiles
        // in parallel in Rust in one shot and bypass AWT WritableRaster.setRect pixel-by-pixel stitching!
        if (request != null && request.getX() >= 0 && request.getY() >= 0
                && request.getMaxX() <= getWidth() && request.getMaxY() <= getHeight()) {
            double reqDs = request.getDownsample();
            int matchLevel = -1;
            for (int lvl = 0; lvl < nResolutions(); lvl++) {
                double lds = getDownsampleForResolution(lvl);
                if (Math.abs(lds - reqDs) / Math.max(1.0, lds) < 1e-3) {
                    matchLevel = lvl;
                    break;
                }
            }
            if (matchLevel >= 0) {
                var tiles = getTileRequestManager().getTileRequests(request);
                if (tiles.size() > 1) {
                    double lds = getDownsampleForResolution(matchLevel);
                    var levelMeta = getMetadata().getLevel(matchLevel);
                    int lx = (int) Math.round(request.getX() / lds);
                    int ly = (int) Math.round(request.getY() / lds);
                    int lw = Math.max(1, Math.min(levelMeta.getWidth() - lx, (int) Math.round(request.getWidth() / reqDs)));
                    int lh = Math.max(1, Math.min(levelMeta.getHeight() - ly, (int) Math.round(request.getHeight() / reqDs)));
                    if (lx >= 0 && ly >= 0 && lx < levelMeta.getWidth() && ly < levelMeta.getHeight()) {
                        boolean isFullOverview = (matchLevel == nResolutions() - 1)
                                && lx == 0 && ly == 0
                                && lw == levelMeta.getWidth() && lh == levelMeta.getHeight();
                        if (isFullOverview) {
                            String ovKey = matchLevel + ":" + request.getZ() + ":" + request.getT();
                            BufferedImage cached = overviewCache.get(ovKey);
                            if (cached != null) {
                                return cached;
                            }
                            BufferedImage fresh = readLevelRegionDirect(matchLevel, lx, ly, lw, lh, request.getZ(), request.getT());
                            overviewCache.put(ovKey, fresh);
                            return fresh;
                        }
                        return readLevelRegionDirect(matchLevel, lx, ly, lw, lh, request.getZ(), request.getT());
                    }
                }
            } else {
                // Fast path for full-image thumbnails and sub-regions (e.g. CroppedImageServer) requested at
                // downsample > lowest pyramid level (e.g. thumbnail asks for ~1000px when lowest level is 2056px).
                int lastLvl = nResolutions() - 1;
                double lastDs = getDownsampleForResolution(lastLvl);
                var levelMeta = getMetadata().getLevel(lastLvl);
                long ovPixels = (long) levelMeta.getWidth() * levelMeta.getHeight();
                if (reqDs > lastDs && ovPixels <= 16_000_000L) {
                    String ovKey = lastLvl + ":" + request.getZ() + ":" + request.getT();
                    BufferedImage ov = overviewCache.get(ovKey);
                    if (ov == null) {
                        ov = readLevelRegionDirect(lastLvl, 0, 0, levelMeta.getWidth(), levelMeta.getHeight(), request.getZ(), request.getT());
                        overviewCache.put(ovKey, ov);
                    }
                    double scaleX = (double) ov.getWidth() / getWidth();
                    double scaleY = (double) ov.getHeight() / getHeight();
                    double sx0 = request.getX() * scaleX;
                    double sy0 = request.getY() * scaleY;
                    double sw = request.getWidth() * scaleX;
                    double sh = request.getHeight() * scaleY;
                    int dstW = Math.max(1, (int) Math.round(request.getWidth() / reqDs));
                    int dstH = Math.max(1, (int) Math.round(request.getHeight() / reqDs));
                    BufferedImage sliced = downsampleBufferedImage(ov, sx0, sy0, sw, sh, dstW, dstH);
                    if (sliced != null) {
                        return sliced;
                    }
                }
            }
        }
        return super.readRegion(request);
    }

    private BufferedImage downsampleBufferedImage(
            BufferedImage src, double sx0, double sy0, double sw, double sh, int dstW, int dstH) {
        int srcW = src.getWidth();
        int srcH = src.getHeight();
        if (sx0 == 0.0 && sy0 == 0.0 && sw == srcW && sh == srcH && srcW == dstW && srcH == dstH)
            return src;
        double sx = sw / dstW;
        double sy = sh / dstH;
        int[] xMap = new int[dstW];
        for (int x = 0; x < dstW; x++) {
            xMap[x] = Math.max(0, Math.min(srcW - 1, (int) (sx0 + x * sx)));
        }
        int[] yRowMap = new int[dstH];
        for (int y = 0; y < dstH; y++) {
            yRowMap[y] = Math.max(0, Math.min(srcH - 1, (int) (sy0 + y * sy))) * srcW;
        }
        if (isRGB && src.getType() == BufferedImage.TYPE_INT_RGB) {
            BufferedImage dst = new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
            int[] s = ((DataBufferInt) src.getRaster().getDataBuffer()).getData();
            int[] d = ((DataBufferInt) dst.getRaster().getDataBuffer()).getData();
            for (int y = 0; y < dstH; y++) {
                int sRow = yRowMap[y];
                int dRow = y * dstW;
                for (int x = 0; x < dstW; x++) {
                    d[dRow + x] = s[sRow + xMap[x]];
                }
            }
            return dst;
        }
        DataBuffer srcDb = src.getRaster().getDataBuffer();
        int nc = nChannels();
        int dstPix = dstW * dstH;

        DataBuffer dstDb;
        int dataType;
        if (srcDb instanceof DataBufferFloat dbf) {
            float[][] sb = dbf.getBankData();
            float[][] db = new float[nc][dstPix];
            for (int c = 0; c < nc; c++) {
                float[] sc = sb[c];
                float[] dc = db[c];
                for (int y = 0; y < dstH; y++) {
                    int sRow = yRowMap[y];
                    int dRow = y * dstW;
                    for (int x = 0; x < dstW; x++) dc[dRow + x] = sc[sRow + xMap[x]];
                }
            }
            dstDb = new DataBufferFloat(db, dstPix);
            dataType = DataBuffer.TYPE_FLOAT;
        } else if (srcDb instanceof DataBufferUShort dbu) {
            short[][] sb = dbu.getBankData();
            short[][] db = new short[nc][dstPix];
            for (int c = 0; c < nc; c++) {
                short[] sc = sb[c];
                short[] dc = db[c];
                for (int y = 0; y < dstH; y++) {
                    int sRow = yRowMap[y];
                    int dRow = y * dstW;
                    for (int x = 0; x < dstW; x++) dc[dRow + x] = sc[sRow + xMap[x]];
                }
            }
            dstDb = new DataBufferUShort(db, dstPix);
            dataType = DataBuffer.TYPE_USHORT;
        } else if (srcDb instanceof DataBufferByte dbb) {
            byte[][] sb = dbb.getBankData();
            byte[][] db = new byte[nc][dstPix];
            for (int c = 0; c < nc; c++) {
                byte[] sc = sb[c];
                byte[] dc = db[c];
                for (int y = 0; y < dstH; y++) {
                    int sRow = yRowMap[y];
                    int dRow = y * dstW;
                    for (int x = 0; x < dstW; x++) dc[dRow + x] = sc[sRow + xMap[x]];
                }
            }
            dstDb = new DataBufferByte(db, dstPix);
            dataType = DataBuffer.TYPE_BYTE;
        } else if (srcDb instanceof DataBufferShort dbs) {
            short[][] sb = dbs.getBankData();
            short[][] db = new short[nc][dstPix];
            for (int c = 0; c < nc; c++) {
                short[] sc = sb[c];
                short[] dc = db[c];
                for (int y = 0; y < dstH; y++) {
                    int sRow = yRowMap[y];
                    int dRow = y * dstW;
                    for (int x = 0; x < dstW; x++) dc[dRow + x] = sc[sRow + xMap[x]];
                }
            }
            dstDb = new DataBufferShort(db, dstPix);
            dataType = DataBuffer.TYPE_SHORT;
        } else if (srcDb instanceof DataBufferInt dbi) {
            int[][] sb = dbi.getBankData();
            int[][] db = new int[nc][dstPix];
            for (int c = 0; c < nc; c++) {
                int[] sc = sb[c];
                int[] dc = db[c];
                for (int y = 0; y < dstH; y++) {
                    int sRow = yRowMap[y];
                    int dRow = y * dstW;
                    for (int x = 0; x < dstW; x++) dc[dRow + x] = sc[sRow + xMap[x]];
                }
            }
            dstDb = new DataBufferInt(db, dstPix);
            dataType = DataBuffer.TYPE_INT;
        } else if (srcDb instanceof DataBufferDouble dbd) {
            double[][] sb = dbd.getBankData();
            double[][] db = new double[nc][dstPix];
            for (int c = 0; c < nc; c++) {
                double[] sc = sb[c];
                double[] dc = db[c];
                for (int y = 0; y < dstH; y++) {
                    int sRow = yRowMap[y];
                    int dRow = y * dstW;
                    for (int x = 0; x < dstW; x++) dc[dRow + x] = sc[sRow + xMap[x]];
                }
            }
            dstDb = new DataBufferDouble(db, dstPix);
            dataType = DataBuffer.TYPE_DOUBLE;
        } else {
            return null;
        }
        BandedSampleModel sm = new BandedSampleModel(dataType, dstW, dstH, nc);
        return new BufferedImage(colorModel, Raster.createWritableRaster(sm, dstDb, null), false, null);
    }

    @Override
    protected BufferedImage readTile(TileRequest tileRequest) throws IOException {
        return readLevelRegionDirect(
                tileRequest.getLevel(),
                tileRequest.getTileX(),
                tileRequest.getTileY(),
                tileRequest.getTileWidth(),
                tileRequest.getTileHeight(),
                tileRequest.getZ(),
                tileRequest.getT());
    }

    private BufferedImage readLevelRegionDirect(
            int level, int x, int y, int w, int h, int z, int t) throws IOException {
        int nc = nChannels();
        int nPix = w * h;
        long totalBytes = (long) nPix * nc * bytesPerSample;

        if (totalBytes > MAX_RETAINED_SCRATCH_BYTES) {
            try (Arena confined = Arena.ofConfined()) {
                MemorySegment buf = confined.allocate(totalBytes, 16);
                return readLevelRegionIntoBuffer(level, x, y, w, h, z, t, nc, nPix, totalBytes, buf);
            }
        }
        MemorySegment buf = SCRATCH.get().ensure(totalBytes);
        return readLevelRegionIntoBuffer(level, x, y, w, h, z, t, nc, nPix, totalBytes, buf);
    }

    private BufferedImage readLevelRegionIntoBuffer(
            int level, int x, int y, int w, int h, int z, int t,
            int nc, int nPix, long totalBytes, MemorySegment buf) throws IOException {
        int rc = RustCore.tiffReadRegion(handle, level, x, y, w, h, z, t, null, buf, totalBytes);
        if (rc != 0) {
            String detail = RustCore.tiffLastError();
            throw new IOException("Rust TIFF readRegion failed (rc=" + rc + ") for level=" + level + " " + x + "," + y + " " + w + "x" + h
                    + (detail != null ? ": " + detail : ""));
        }

        if (isRGB && nc == 3 && pixelType == PixelType.UINT8) {
            BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB);
            int[] dst = ((DataBufferInt) img.getRaster().getDataBuffer()).getData();
            byte[] r = new byte[nPix];
            byte[] g = new byte[nPix];
            byte[] b = new byte[nPix];
            MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, 0, r, 0, nPix);
            MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, nPix, g, 0, nPix);
            MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, 2L * nPix, b, 0, nPix);
            for (int i = 0; i < nPix; i++) {
                dst[i] = ((r[i] & 0xFF) << 16) | ((g[i] & 0xFF) << 8) | (b[i] & 0xFF);
            }
            return img;
        }

        long planeBytes = (long) nPix * bytesPerSample;
        DataBuffer dataBuffer;
        int dataType;
        switch (pixelType) {
            case FLOAT32 -> {
                float[][] banks = new float[nc][nPix];
                for (int c = 0; c < nc; c++) {
                    MemorySegment.copy(buf, ValueLayout.JAVA_FLOAT, c * planeBytes, banks[c], 0, nPix);
                }
                dataBuffer = new DataBufferFloat(banks, nPix);
                dataType = DataBuffer.TYPE_FLOAT;
            }
            case UINT16 -> {
                short[][] banks = new short[nc][nPix];
                for (int c = 0; c < nc; c++) {
                    MemorySegment.copy(buf, ValueLayout.JAVA_SHORT, c * planeBytes, banks[c], 0, nPix);
                }
                dataBuffer = new DataBufferUShort(banks, nPix);
                dataType = DataBuffer.TYPE_USHORT;
            }
            case INT16 -> {
                short[][] banks = new short[nc][nPix];
                for (int c = 0; c < nc; c++) {
                    MemorySegment.copy(buf, ValueLayout.JAVA_SHORT, c * planeBytes, banks[c], 0, nPix);
                }
                dataBuffer = new DataBufferShort(banks, nPix);
                dataType = DataBuffer.TYPE_SHORT;
            }
            case UINT8, INT8 -> {
                byte[][] banks = new byte[nc][nPix];
                for (int c = 0; c < nc; c++) {
                    MemorySegment.copy(buf, ValueLayout.JAVA_BYTE, c * planeBytes, banks[c], 0, nPix);
                }
                dataBuffer = new DataBufferByte(banks, nPix);
                dataType = DataBuffer.TYPE_BYTE;
            }
            case INT32, UINT32 -> {
                int[][] banks = new int[nc][nPix];
                for (int c = 0; c < nc; c++) {
                    MemorySegment.copy(buf, ValueLayout.JAVA_INT, c * planeBytes, banks[c], 0, nPix);
                }
                dataBuffer = new DataBufferInt(banks, nPix);
                dataType = DataBuffer.TYPE_INT;
            }
            case FLOAT64 -> {
                double[][] banks = new double[nc][nPix];
                for (int c = 0; c < nc; c++) {
                    MemorySegment.copy(buf, ValueLayout.JAVA_DOUBLE, c * planeBytes, banks[c], 0, nPix);
                }
                dataBuffer = new DataBufferDouble(banks, nPix);
                dataType = DataBuffer.TYPE_DOUBLE;
            }
            default -> throw new IOException("Unsupported pixel type: " + pixelType);
        }

        BandedSampleModel sampleModel = new BandedSampleModel(dataType, w, h, nc);
        WritableRaster raster = Raster.createWritableRaster(sampleModel, dataBuffer, null);
        java.util.Hashtable<String, Object> props = new java.util.Hashtable<>(2);
        props.put(TILE_TAG_PROPERTY, new TileTag(this, level, x, y, w, h, z, t));
        return new BufferedImage(colorModel, raster, false, props);
    }

    @Override
    protected ServerBuilder<BufferedImage> createServerBuilder() {
        if (openedByBioFormats) {
            var bfProvider = RustTiffPortability.findInstalledBioFormatsProviderClass();
            if (bfProvider != null) {
                String[] builderArgs = (!isRGB && args.length == 0)
                        ? new String[] { "--series", "0" }
                        : args;
                return DefaultImageServerBuilder.createInstance(
                        bfProvider,
                        getMetadata(),
                        uri,
                        builderArgs);
            }
        }
        if (!isRGB && RustTiffPortability.isEligibleTiffUri(uri) && RustTiffPortability.isSupportedSeriesArgs(args)) {
            var bfProvider = RustTiffPortability.findInstalledBioFormatsProviderClass();
            if (bfProvider != null) {
                String[] builderArgs = args.length == 0
                        ? new String[] { "--series", "0" }
                        : args;
                return DefaultImageServerBuilder.createInstance(
                        bfProvider,
                        getMetadata(),
                        uri,
                        builderArgs);
            }
        }
        return DefaultImageServerBuilder.createInstance(
                RustTiffServerBuilder.class,
                getMetadata(),
                uri,
                args);
    }

    @Override
    protected String createID() {
        return ServerTools.createDefaultID(getClass(), uri, args);
    }

    @Override
    public java.util.Collection<URI> getURIs() {
        return Collections.singletonList(uri);
    }

    @Override
    public String getServerType() {
        return "Rust OME-TIFF";
    }

    @Override
    public ImageServerMetadata getOriginalMetadata() {
        return originalMetadata;
    }

    @Override
    public void close() throws Exception {
        super.close();
        // Keep Rust handle cached in native registry for instant slide re-open during file stepping!
    }
}
