// SPDX-License-Identifier: GPL-3.0-or-later
package qupath.lib.projects;

import org.junit.jupiter.api.Test;
import org.junit.jupiter.api.io.TempDir;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.WrappedBufferedImageServer;
import qupath.lib.io.PathIO;
import qupath.lib.objects.PathObjects;
import qupath.lib.regions.ImagePlane;
import qupath.lib.roi.ROIs;

import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;

import static org.junit.jupiter.api.Assertions.*;

class TestLegacyTmaGrid {
    private static final String JSON = """
            {"schema_version":1,"grid_width":1,"grid_height":1,"cores":[
              {"id":"tma-123","name":"A-1","x":40,"y":50,"diameter_x":20,"diameter_y":16,
               "missing":true,"case_id":"case-7","metadata":{"grade":"2"}}]}
            """;

    @Test
    void importSurvivesSaveAndHonorsLaterDeletion(@TempDir Path dir) throws IOException {
        var file = Files.writeString(dir.resolve("tma-grid.json"), JSON);
        var server = new WrappedBufferedImageServer("test", new BufferedImage(100, 100, BufferedImage.TYPE_INT_RGB));
        var data = new ImageData<>(server);
        data.getHierarchy().addObject(PathObjects.createAnnotationObject(
                ROIs.createRectangleROI(10, 10, 30, 40, ImagePlane.getDefaultPlane())));
        LegacyTmaGrid.restore(dir, data);
        var grid = data.getHierarchy().getTMAGrid();
        assertNotNull(grid);
        var core = grid.getTMACore(0, 0);
        assertEquals(40, core.getROI().getCentroidX());
        assertEquals(50, core.getROI().getCentroidY());
        assertEquals(16, core.getROI().getBoundsHeight());
        assertEquals(20, core.getROI().getBoundsWidth());
        assertEquals("case-7", core.getCaseID());
        assertEquals("2", core.getMetadata().get("grade"));
        assertTrue(core.isMissing());
        var path = dir.resolve("data.qpdata");
        PathIO.writeImageData(path, data);
        var read = PathIO.readImageData(path, server);
        assertEquals(1, read.getHierarchy().getAnnotationObjects().size());
        assertEquals(core.getID(), read.getHierarchy().getTMAGrid().getTMACore(0, 0).getID());
        read.getHierarchy().setTMAGrid(null);
        PathIO.writeImageData(path, read);
        var deleted = PathIO.readImageData(path, server);
        LegacyTmaGrid.restore(dir, deleted);
        assertNull(deleted.getHierarchy().getTMAGrid());
        assertEquals(JSON, Files.readString(file));
    }

    @Test
    void invalidGridDoesNotChangeImage(@TempDir Path dir) throws IOException {
        var data = new ImageData<>(new WrappedBufferedImageServer("test",
                new BufferedImage(100, 100, BufferedImage.TYPE_INT_RGB)));
        for (String invalid : new String[]{"{", JSON.replace("20,", "-1,"), JSON.replace("width\":1", "width\":2")}) {
            Files.writeString(dir.resolve("tma-grid.json"), invalid);
            LegacyTmaGrid.restore(dir, data);
            assertNull(data.getHierarchy().getTMAGrid());
        }
    }
}
