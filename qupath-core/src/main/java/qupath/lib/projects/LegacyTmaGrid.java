// SPDX-License-Identifier: GPL-3.0-or-later
package qupath.lib.projects;

import com.google.gson.Gson;
import org.slf4j.LoggerFactory;
import qupath.lib.images.ImageData;
import qupath.lib.objects.PathObjects;
import qupath.lib.objects.TMACoreObject;
import qupath.lib.objects.hierarchy.DefaultTMAGrid;
import qupath.lib.regions.ImagePlane;

import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.NoSuchFileException;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.UUID;

/** Import 0.2 project grids in memory. The original JSON stays untouched, even after Save. */
final class LegacyTmaGrid {
    private static final String IMPORTED = "qupath.rust.importedTmaGrid";
    private static final int MAX_BYTES = 16 * 1024 * 1024;

    private record Grid(int schema_version, int grid_width, int grid_height, List<Core> cores) {}
    private record Core(String id, String name, Double x, Double y, double diameter_x, double diameter_y,
                        int z, int t, boolean missing, String case_id, Map<String, String> metadata) {}

    private LegacyTmaGrid() {}

    static void restore(Path directory, ImageData<?> data) {
        // The property persists with the hierarchy, including when the user deliberately removes a grid.
        if (data.getProperty(IMPORTED) != null || data.getHierarchy().getTMAGrid() != null)
            return;
        var path = directory.resolve("tma-grid.json");
        if (!Files.isRegularFile(path))
            return;
        try (var stream = Files.newInputStream(path)) {
            var bytes = stream.readNBytes(MAX_BYTES + 1);
            if (bytes.length > MAX_BYTES)
                throw new IOException("TMA grid exceeds the import limit");
            var grid = new Gson().fromJson(new String(bytes, java.nio.charset.StandardCharsets.UTF_8), Grid.class);
            if (grid == null || grid.schema_version != 1 || grid.grid_width < 1 || grid.grid_width > 500
                    || grid.grid_height < 1 || grid.grid_height > 500 || grid.cores == null
                    || grid.cores.size() > 25_000 || grid.cores.size() != grid.grid_width * grid.grid_height)
                throw new IOException("Invalid TMA grid dimensions or version");
            var objects = new ArrayList<TMACoreObject>();
            var ids = new HashSet<UUID>();
            var meta = data.getServerMetadata();
            for (var c : grid.cores) {
                if (c == null || c.x == null || c.y == null || !Double.isFinite(c.x) || !Double.isFinite(c.y)
                        || !Double.isFinite(c.diameter_x) || !Double.isFinite(c.diameter_y)
                        || c.diameter_x <= 0 || c.diameter_y <= 0
                        || c.z < 0 || c.z >= meta.getSizeZ() || c.t < 0 || c.t >= meta.getSizeT())
                    throw new IOException("Invalid TMA core geometry");
                var core = PathObjects.createTMACoreObject(c.x - c.diameter_x / 2, c.y - c.diameter_y / 2,
                        c.diameter_x, c.diameter_y, c.missing, ImagePlane.getPlane(c.z, c.t));
                if (c.id != null && !c.id.isBlank()) {
                    // Older browsers used a local identifier instead of a UUID.
                    UUID id = c.id.startsWith("tma-")
                            ? UUID.nameUUIDFromBytes(c.id.getBytes(java.nio.charset.StandardCharsets.UTF_8))
                            : UUID.fromString(c.id);
                    if (!ids.add(id))
                        throw new IOException("Duplicate TMA core ID");
                    core.setID(id);
                }
                core.setName(c.name);
                if (c.metadata != null)
                    core.getMetadata().putAll(c.metadata);
                if (c.case_id != null)
                    core.setCaseID(c.case_id);
                objects.add(core);
            }
            // Never install a partially parsed grid. Preserve existing annotations and detections.
            var hierarchy = data.getHierarchy();
            hierarchy.ensureMaterialized();
            hierarchy.setTMAGrid(DefaultTMAGrid.create(objects, grid.grid_width));
            data.setProperty(IMPORTED, Boolean.TRUE);
        } catch (NoSuchFileException ignored) {
            // The sidecar was removed between lookup and read.
        } catch (IOException | RuntimeException e) {
            LoggerFactory.getLogger(LegacyTmaGrid.class).warn("Unable to import grid {}", path, e);
        }
    }
}
