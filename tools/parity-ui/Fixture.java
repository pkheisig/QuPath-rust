package qupath.lib.gui.scripting;

import java.awt.Color;
import java.awt.RenderingHints;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.nio.file.Path;
import java.util.Random;
import javax.imageio.ImageIO;

/** Seeded RGB TIFF with distinct regions, no project or patient data. */
final class Fixture {
    static void write(Path file) throws IOException {
        var image = new BufferedImage(1280, 960, BufferedImage.TYPE_3BYTE_BGR);
        var g = image.createGraphics();
        g.setRenderingHint(RenderingHints.KEY_ANTIALIASING, RenderingHints.VALUE_ANTIALIAS_ON);
        g.setColor(new Color(252, 248, 248));
        g.fillRect(0, 0, image.getWidth(), image.getHeight());
        var random = new Random(17);
        for (int i = 0; i < 80; i++) {
            double cx = random.nextDouble() * 1280, cy = random.nextDouble() * 960;
            double radius = 45 + random.nextDouble() * 85;
            for (int j = 0; j < 380; j++) {
                double angle = random.nextDouble() * 2 * Math.PI;
                double r = (0.34 + 0.66 * random.nextDouble()) * radius;
                int x = (int)(cx + r * Math.cos(angle));
                int y = (int)(cy + r * Math.sin(angle) * 0.76);
                g.setColor(new Color(225, 141, 181, 42));
                g.fillOval(x - 9, y - 10, 18, 20);
                if (j % 4 == 0) {
                    g.setColor(new Color(82, 50, 124, random.nextInt(75, 181)));
                    g.fillOval(x - 3, y - 4, 6, 8);
                }
            }
        }
        g.dispose();
        if (!ImageIO.write(image, "TIFF", file.toFile()))
            throw new IOException("Missing TIFF writer");
    }
}
