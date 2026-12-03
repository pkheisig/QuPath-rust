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
import java.util.List;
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
    private final long handle;
    private final ImageServerMetadata originalMetadata;
    private final ColorModel colorModel;
    private final int bytesPerSample;
    private final PixelType pixelType;
    private final boolean isRGB;

    // Cache precomputed Rust channel stats by (z, t, saturation)
    private final Map<String, List<ChannelStats>> statsCache = new ConcurrentHashMap<>();

    // Cache full lowest-resolution overview BufferedImages by (level, z, t) so slide switches hit memory in <0.1 ms
    private final Map<String, BufferedImage> overviewCache = new ConcurrentHashMap<>();

    // Reusable per-thread native scratch arena to avoid repeated malloc/free on tile reads
    private static final ThreadLocal<ScratchBuffer> SCRATCH = ThreadLocal.withInitial(ScratchBuffer::new);

    private static final class ScratchBuffer {
        private Arena arena;
        private MemorySegment seg;
        private long cap;

        MemorySegment ensure(long bytes) {
            if (bytes > cap || seg == null) {
                if (arena != null) {
                    arena.close();
                }
                long alloc = Math.max(bytes, 4L * 1024L * 1024L);
                arena = Arena.ofShared();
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

    public static RustTiffImageServer tryOpen(URI uri, String... args) {
        if (!RustCore.isAvailable() || uri == null)
            return null;
        if (!"file".equalsIgnoreCase(uri.getScheme()))
            return null;
        Path path = GeneralTools.toPath(uri);
        if (path == null || !Files.isRegularFile(path))
            return null;
        String lower = path.getFileName().toString().toLowerCase();
        if (!(lower.endsWith(".tif") || lower.endsWith(".tiff") || lower.endsWith(".qptiff") || lower.endsWith(".btf")))
            return null;
        // Skip Bio-Formats special flags Rust doesn't mirror yet (e.g. dimension swapping)
        int series = 0;
        if (args != null) {
            for (int i = 0; i < args.length; i++) {
                if ("--series".equals(args[i]) && i + 1 < args.length) {
                    try {
                        series = Integer.parseInt(args[i + 1]);
                    } catch (NumberFormatException e) {
                        return null;
                    }
                } else if ("--swap-dimensions".equals(args[i]) || "--name".equals(args[i])) {
                    return null;
                }
            }
        }
        try {
            return new RustTiffImageServer(uri, path.toAbsolutePath().toString(), series, args);
        } catch (Exception e) {
            logger.debug("RustTiffImageServer declined {}: {}", uri, e.getMessage());
            return null;
        }
    }

    private RustTiffImageServer(URI uri, String filePath, int series, String... args) throws IOException {
        super();
        this.uri = uri;
        this.args = args == null ? new String[0] : args.clone();
        this.series = series;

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

        List<ImageChannel> channels = new ArrayList<>(dto.size_c);
        if (dto.channels != null && dto.channels.size() == dto.size_c) {
            for (ChannelDto ch : dto.channels) {
                channels.add(ImageChannel.getInstance(ch.name, ch.color));
            }
        } else if (isRGB) {
            channels.addAll(ImageChannel.getDefaultRGBChannels());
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
        if (dto.z_spacing_microns != null && dto.z_spacing_microns > 0) {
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

    public long getNativeHandle() {
        return handle;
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

    /**
     * Warm the lowest-resolution overview planes + channel histograms into Rust off-heap RAM
     * and the local NVMe cache without allocating any Java pixel arrays.
     */
    public boolean preloadOverview(int z, int t) {
        return RustCore.tiffPreloadOverview(handle, z, t);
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
        return ok ? out : null;
    }

    /**
     * Compute (and cache) per-channel histograms and display ranges in parallel in Rust.
     */
    public List<ChannelStats> getOrComputeChannelStats(int z, int t, double saturation) {
        String key = z + ":" + t + ":" + String.format("%.4f", saturation);
        return statsCache.computeIfAbsent(key, k -> {
            String json = RustCore.tiffChannelStatsJson(handle, z, t, saturation);
            if (json == null)
                return null;
            Type listType = new TypeToken<List<ChannelStats>>() {}.getType();
            return GSON.fromJson(json, listType);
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
                // Fast path for full-image thumbnails requested at downsample > lowest pyramid level
                // (e.g. ImageRegionStore.getThumbnail asks for ~1000px thumbnail when lowest level is 2056px).
                int lastLvl = nResolutions() - 1;
                double lastDs = getDownsampleForResolution(lastLvl);
                if (reqDs > lastDs && request.getX() == 0 && request.getY() == 0
                        && request.getWidth() == getWidth() && request.getHeight() == getHeight()) {
                    var levelMeta = getMetadata().getLevel(lastLvl);
                    String ovKey = lastLvl + ":" + request.getZ() + ":" + request.getT();
                    BufferedImage ov = overviewCache.get(ovKey);
                    if (ov == null) {
                        ov = readLevelRegionDirect(lastLvl, 0, 0, levelMeta.getWidth(), levelMeta.getHeight(), request.getZ(), request.getT());
                        overviewCache.put(ovKey, ov);
                    }
                    int dstW = Math.max(1, (int) Math.round(request.getWidth() / reqDs));
                    int dstH = Math.max(1, (int) Math.round(request.getHeight() / reqDs));
                    return downsampleBufferedImage(ov, dstW, dstH);
                }
            }
        }
        return super.readRegion(request);
    }

    private BufferedImage downsampleBufferedImage(BufferedImage src, int dstW, int dstH) {
        int srcW = src.getWidth();
        int srcH = src.getHeight();
        if (srcW == dstW && srcH == dstH)
            return src;
        if (isRGB && src.getType() == BufferedImage.TYPE_INT_RGB) {
            BufferedImage dst = new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
            int[] s = ((DataBufferInt) src.getRaster().getDataBuffer()).getData();
            int[] d = ((DataBufferInt) dst.getRaster().getDataBuffer()).getData();
            double sx = (double) srcW / dstW;
            double sy = (double) srcH / dstH;
            int[] xMap = new int[dstW];
            for (int x = 0; x < dstW; x++) xMap[x] = Math.min(srcW - 1, (int) (x * sx));
            for (int y = 0; y < dstH; y++) {
                int sRow = Math.min(srcH - 1, (int) (y * sy)) * srcW;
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
        double sx = (double) srcW / dstW;
        double sy = (double) srcH / dstH;
        int[] xMap = new int[dstW];
        for (int x = 0; x < dstW; x++) xMap[x] = Math.min(srcW - 1, (int) (x * sx));
        int[] yRowMap = new int[dstH];
        for (int y = 0; y < dstH; y++) yRowMap[y] = Math.min(srcH - 1, (int) (y * sy)) * srcW;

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
        } else {
            return src;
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

        MemorySegment buf = SCRATCH.get().ensure(totalBytes);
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
        return new BufferedImage(colorModel, raster, false, null);
    }

    @Override
    protected ServerBuilder<BufferedImage> createServerBuilder() {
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
