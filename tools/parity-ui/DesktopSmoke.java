package qupath.lib.gui.scripting;

import java.awt.image.BufferedImage;
import java.nio.file.Files;
import java.nio.file.Path;
import java.util.ArrayList;
import java.util.List;
import java.util.concurrent.Callable;
import java.util.concurrent.FutureTask;
import java.util.concurrent.TimeUnit;
import java.util.function.BooleanSupplier;
import javax.imageio.ImageIO;

import javafx.application.Platform;
import javafx.embed.swing.SwingFXUtils;
import javafx.event.Event;
import javafx.geometry.Rectangle2D;
import javafx.scene.SnapshotParameters;
import javafx.scene.control.ContextMenu;
import javafx.scene.control.Menu;
import javafx.scene.control.MenuBar;
import javafx.scene.control.MenuItem;
import javafx.scene.control.SeparatorMenuItem;
import javafx.scene.input.KeyCode;
import javafx.scene.input.KeyCombination;
import javafx.scene.input.KeyEvent;
import javafx.scene.input.MouseButton;
import javafx.scene.input.MouseEvent;
import javafx.scene.paint.Color;
import javafx.scene.transform.Transform;
import javafx.stage.PopupWindow;
import javafx.stage.Stage;
import javafx.stage.Window;
import javafx.stage.WindowEvent;

import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.prefs.PathPrefs;
import qupath.lib.gui.scripting.richtextfx.RichScriptEditor;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServers;

/** Real desktop menus, viewer, extension dialogs and Groovy editor on a virtual display. */
public final class DesktopSmoke {
    private static final int WIDTH = 1728, HEIGHT = 1117, SCALE = 2;
    private static final String SCRIPT = """
            import qupath.lib.objects.PathObjects
            import qupath.lib.roi.ROIs
            import qupath.lib.regions.ImagePlane

            def plane = ImagePlane.getDefaultPlane()
            for (int i = 0; i < 3; i++) {
                def roi = ROIs.createRectangleROI(180 + 340 * i, 320, 220, 200, plane)
                def region = PathObjects.createAnnotationObject(roi)
                region.setName("Region " + (i + 1))
                addObject(region)
            }
            println "Annotations: " + getAnnotationObjects().size()
            """;
    private final Path out;
    private QuPathGUI gui;
    private final List<String> inventory = new ArrayList<>(List.of("path\tkind\taccelerator\tvisible\tdisabled"));

    private DesktopSmoke(Path out) { this.out = out; }

    public static void main(String[] args) {
        try {
            var out = Path.of(args[0]);
            Path image = args[1].isEmpty() ? Path.of("Parity.tif").toAbsolutePath() : Path.of(args[1]);
            if (args[1].isEmpty()) Fixture.write(image);
            Platform.startup(() -> Platform.setImplicitExit(false));
            new DesktopSmoke(out).run(image);
            // Exit on the JavaFX thread, as the desktop does. On macOS,
            // WebKit can race a concurrent exit from the main thread.
            fx(() -> {
                System.out.println("PASS");
                System.exit(0);
            });
        } catch (Throwable failure) {
            failure.printStackTrace();
            System.exit(1);
        }
    }

    private void run(Path image) throws Exception {
        gui = fx(() -> {
            PathPrefs.userPathProperty().set(Path.of("user").toAbsolutePath().toString());
            var main = new Stage();
            var app = QuPathGUI.createInstance(main);
            main.setX(0);
            main.setY(0);
            main.setWidth(WIDTH);
            main.setHeight(HEIGHT);
            return app;
        });
        var server = ImageServers.buildServer(image.toUri());
        System.out.println("Image server " + server + " " + server.getClass());
        try (server) {
            boolean reference = Boolean.parseBoolean(System.getenv("PARITY_REFERENCE"));
            boolean rust = server.getClass().getName().equals("qupath.lib.rust.RustTiffImageServer");
            check(reference != rust, reference ? "Expected stock reader" : "Expected Rust TIFF server");
            var data = new ImageData<>(server, ImageData.ImageType.BRIGHTFIELD_H_E);
            fx(() -> { gui.getViewer().setImageData(data); return null; });
            await("Processing extension wand", () -> gui.getToolManager().getTools().stream()
                    .anyMatch(tool -> "Wand".equals(tool.getName())));
            fx(() -> {
                check(gui.getImageData() == data, "Viewer image mismatch");
                check(gui.getScriptEditor() instanceof RichScriptEditor, "Rich script editor not installed");
                inventory("Main", gui.getMenuBar().getMenus());
                for (var tool : gui.getToolManager().getTools()) {
                    var action = gui.getToolManager().getToolAction(tool);
                    inventory.add("Toolbar > " + tool.getName() + "\tTool\t" + action.getAccelerator() +
                            "\ttrue\t" + action.isDisabled());
                }
            });
            Thread.sleep(800);
            capture("01-viewer", 0);
            for (var menu : fx(() -> List.copyOf(gui.getMenuBar().getMenus()))) {
                String label = fx(menu::getText);
                if (label.equals("Classify") || label.equals("Automate")) continue;
                fx(menu::show);
                capture("01-menu-" + label, 1);
                fx(menu::hide);
            }
            var classify = fx(() -> gui.getMenu("Classify", false));
            fx(() -> {
                checkLabels(classify, "Object classification", "Pixel classification", "Training images");
                checkLabels((Menu)item(classify, "Object classification"),
                        "Reset detection classifications", "Load object classifier...", "Train object classifier...",
                        "Create single measurement classifier...", "Create composite classifier...",
                        "Set cell intensity classifications...");
                checkLabels((Menu)item(classify, "Pixel classification"),
                        "Load pixel classifier...", "Train pixel classifier...", "Create thresholder...");
                checkLabels((Menu)item(classify, "Training images"),
                        "Create region annotations...", "Create training image...",
                        "Create duplicate channel training images...", "Split project train/validation/test...");
            });
            fx(classify::show);
            capture("02-classify", 1);
            exercise(classify, "Object classification", "Train object classifier...", "Shortcut+Shift+D",
                    "Train object classifier", "03-object", "04-train-object");
            exercise(classify, "Pixel classification", "Train pixel classifier...", "Shortcut+Shift+P",
                    "Train pixel classifier", "05-pixel", "06-train-pixel");
            exercise(classify, "Training images", "Create region annotations...", null,
                    "Create regions", "07-training-images", "08-create-regions");
            exercise(classify, "Object classification", "Load object classifier...", null,
                    "Object Classifiers", "08a-object", "08b-load");
            exercise(classify, "Pixel classification", "Create thresholder...", null,
                    "Create thresholder", "08c-pixel", "08d-threshold");
            exerciseScript();
            Files.write(out.resolve("inventory.tsv"), inventory);
            capture("14-annotations", 0);
            exerciseShortcuts();
            fx(() -> {
                gui.getViewer().resetImageData();
                gui.getImageRegionStore().close();
                gui.getThreadPoolManager().close();
            });
        }
    }

    private void exercise(Menu classify, String name, String action, String keys,
                          String title, String menuShot, String dialogShot) throws Exception {
        var sub = fx(() -> (Menu)item(classify, name));
        fx(() -> {
            if (!classify.isShowing()) classify.show();
        });
        fx(() -> sub.getStyleableNode().fireEvent(new MouseEvent(MouseEvent.MOUSE_ENTERED,
                0, 0, 0, 0, MouseButton.NONE, 0, false, false, false, false,
                false, false, false, false, false, false, null)));
        capture(menuShot, 2);
        fx(() -> fire(classify, sub, action, keys));
        await(title, () -> stage(title) != null);
        capture(dialogShot, 0);
        fx(() -> {
            var dialog = stage(title);
            dialog.fireEvent(new WindowEvent(dialog, WindowEvent.WINDOW_CLOSE_REQUEST));
            check(!dialog.isShowing(), "Dialog did not close " + title);
        });
    }

    private void exerciseScript() throws Exception {
        var automate = fx(() -> gui.getMenu("Automate", false));
        fx(automate::show);
        capture("09-automate", 1);
        fx(() -> fire(automate, automate, "Script editor", "Shortcut+["));
        var editor = fx(() -> (DefaultScriptEditor)gui.getScriptEditor());
        var stage = fx(editor::getStage);
        fx(() -> {
            check(stage.isShowing(), "Script editor is closed");
            stage.setWidth(1024);
            stage.setHeight(720);
            stage.centerOnScreen();
            check(gui.getImageData().getHierarchy().getAnnotationObjects().isEmpty(), "Expected an empty hierarchy");
        });
        capture("10-editor", 0);
        var run = fx(() -> {
            var bar = (MenuBar)stage.getScene().lookup(".menu-bar");
            inventory("Editor", bar.getMenus());
            editor.getCurrentEditorControl().setText(SCRIPT);
            return bar.getMenus().stream().filter(m -> "Run".equals(m.getText())).findFirst().orElseThrow();
        });
        capture("11-script", 0);
        fx(run::show);
        capture("12-run", 1);
        fx(() -> fire(run, run, "Run", "Shortcut+R"));
        await("Groovy output", () -> !editor.scriptRunning().getValue() &&
                editor.getCurrentConsoleControl().getText().contains("Annotations: 3"));
        fx(() -> {
            var annotations = gui.getImageData().getHierarchy().getAnnotationObjects();
            check(annotations.size() == 3, "Expected three annotations, got " + annotations.size());
            System.out.println(editor.getCurrentConsoleControl().getText());
        });
        capture("13-console", 0);
        fx(stage::hide);
    }

    private void exerciseShortcuts() throws Exception {
        fx(() -> {
            for (var code : List.of(KeyCode.R, KeyCode.O, KeyCode.L, KeyCode.P, KeyCode.V,
                    KeyCode.B, KeyCode.W, KeyCode.M)) {
                press(gui.getStage(), code, false, false);
                var manager = gui.getToolManager();
                var tool = manager.getSelectedTool();
                check(manager.getToolAction(tool).getAccelerator().equals(KeyCombination.valueOf(code.getName())),
                        code + " selected " + tool.getName());
                System.out.println(code + " selected " + tool.getName());
            }
        });
        fx(() -> press(gui.getStage(), KeyCode.PERIOD, false, false));
        await("Points tool", () -> stage("Points") != null);
        fx(() -> {
            check("Points".equals(gui.getToolManager().getSelectedTool().getName()), "Expected Points");
            stage("Points").hide();
            press(gui.getStage(), KeyCode.M, false, false);
            System.out.println("Period selected Points");
        });
        for (var code : List.of(KeyCode.D, KeyCode.P)) {
            String title = code == KeyCode.D ? "Train object classifier" : "Train pixel classifier";
            fx(() -> press(gui.getStage(), code, true, true));
            await(title, () -> stage(title) != null);
            fx(() -> {
                var dialog = stage(title);
                dialog.fireEvent(new WindowEvent(dialog, WindowEvent.WINDOW_CLOSE_REQUEST));
                check(!dialog.isShowing(), "Dialog did not close " + title);
                System.out.println("Shift+Shortcut+" + code + " opened " + title);
            });
        }
        var editor = fx(() -> (DefaultScriptEditor)gui.getScriptEditor());
        // OpenJFX 25 Monocle maps the '[' character to VK_BRACELEFT.
        fx(() -> press(gui.getStage(), KeyCode.BRACELEFT, false, true));
        await("Script editor shortcut", () -> editor.getStage().isShowing());
        fx(() -> editor.getCurrentEditorControl().setText("println 'Shortcut executed'"));
        fx(() -> press(editor.getStage(), KeyCode.R, false, true));
        await("Run shortcut", () -> !editor.scriptRunning().getValue() &&
                editor.getCurrentConsoleControl().getText().contains("Shortcut executed"));
        fx(() -> editor.getStage().hide());
    }

    private static void press(Stage stage, KeyCode code, boolean shift, boolean shortcut) {
        // JavaFX scene events only. No Robot, system input, clipboard or native display.
        for (var type : List.of(KeyEvent.KEY_PRESSED, KeyEvent.KEY_RELEASED)) {
            var key = new KeyEvent(type, "", code.getChar(), code, shift, false, false, shortcut);
            if (shortcut && !key.isShortcutDown())
                key = new KeyEvent(type, "", code.getChar(), code, shift, true, false, false);
            Event.fireEvent(stage.getScene(), key);
        }
    }

    private void inventory(String parent, List<? extends MenuItem> items) {
        for (var item : items) {
            if (item instanceof SeparatorMenuItem) continue;
            var path = parent + " > " + item.getText();
            inventory.add(path + "\t" + item.getClass().getSimpleName() + "\t" +
                    (item.getAccelerator() == null ? "" : item.getAccelerator().getName()) +
                    "\t" + item.isVisible() + "\t" + item.isDisable());
            if (item instanceof Menu menu) inventory(path, menu.getItems());
        }
    }

    private static List<MenuItem> commands(Menu menu) {
        return menu.getItems().stream().filter(m -> m.isVisible() && !(m instanceof SeparatorMenuItem)).toList();
    }

    private static void checkLabels(Menu menu, String... expected) {
        var labels = commands(menu).stream().map(MenuItem::getText).toList();
        check(labels.equals(List.of(expected)), "Unexpected " + menu.getText() + " commands " + labels);
    }

    private static MenuItem item(Menu menu, String name) {
        return commands(menu).stream().filter(m -> name.equals(m.getText())).findFirst()
                .orElseThrow(() -> new AssertionError(menu.getText() + " missing " + name));
    }

    private static void fire(Menu root, Menu menu, String name, String keys) {
        var command = item(menu, name);
        check(!command.isDisable(), "Disabled " + name);
        if (keys != null)
            check(KeyCombination.valueOf(keys).equals(command.getAccelerator()), name + " " + command.getAccelerator());
        root.hide();
        command.fire();
    }

    private static Stage stage(String title) {
        return Window.getWindows().stream().filter(w -> w instanceof Stage s && title.equals(s.getTitle()))
                .map(Stage.class::cast).findFirst().orElse(null);
    }

    private void capture(String name, int popups) throws Exception {
        boolean save = !"false".equalsIgnoreCase(System.getenv("PARITY_SCREENSHOTS"));
        Thread.sleep(save ? 300 : 100);
        if (!save) {
            fx(() -> check(Window.getWindows().stream().filter(w -> w instanceof ContextMenu &&
                    owned(w, gui.getStage())).count() == popups, name + " menu count"));
            return;
        }
        var image = fx(() -> {
            var main = gui.getStage();
            check(main.getScene().getWidth() == WIDTH && main.getScene().getHeight() == HEIGHT, "Desktop size");
            var canvas = new BufferedImage(WIDTH * SCALE, HEIGHT * SCALE, BufferedImage.TYPE_INT_RGB);
            var g = canvas.createGraphics();
            int menus = 0;
            try {
                for (Window w : List.copyOf(Window.getWindows())) {
                    if (!owned(w, main)) continue;
                    if (w instanceof ContextMenu) menus++;
                    var scene = w.getScene();
                    var params = new SnapshotParameters();
                    params.setTransform(Transform.scale(SCALE, SCALE));
                    params.setViewport(new Rectangle2D(0, 0, scene.getWidth() * SCALE, scene.getHeight() * SCALE));
                    params.setFill(scene.getFill() == null ? Color.TRANSPARENT : scene.getFill());
                    var pixels = SwingFXUtils.fromFXImage(scene.getRoot().snapshot(params, null), null);
                    int x = (int)Math.round((w.getX() - main.getX() + scene.getX()) * SCALE);
                    int y = (int)Math.round((w.getY() - main.getY() + scene.getY()) * SCALE);
                    g.drawImage(pixels, x, y, null);
                    System.out.printf("%s %s at %d,%d %dx%d%n", name,
                            w instanceof Stage s ? s.getTitle() : w.getClass().getSimpleName(),
                            x, y, pixels.getWidth(), pixels.getHeight());
                }
            } finally { g.dispose(); }
            check(menus == popups, name + " expected " + popups + " context menus, got " + menus);
            return canvas;
        });
        check(ImageIO.write(image, "PNG", out.resolve(name + ".png").toFile()), "Missing PNG writer");
    }

    private static boolean owned(Window window, Stage main) {
        if (window == main) return true;
        if (window instanceof PopupWindow popup) return owned(popup.getOwnerWindow(), main);
        return window instanceof Stage stage && owned(stage.getOwner(), main);
    }

    private static void await(String what, BooleanSupplier ready) throws Exception {
        long deadline = System.nanoTime() + TimeUnit.SECONDS.toNanos(20);
        while (!fx(ready::getAsBoolean)) {
            check(System.nanoTime() < deadline, "Timed out waiting for " + what);
            Thread.sleep(100);
        }
    }

    private static void check(boolean ok, String message) {
        if (!ok) throw new AssertionError(message);
    }

    private static void fx(Runnable action) throws Exception {
        fx(() -> { action.run(); return null; });
    }

    private static <T> T fx(Callable<T> action) throws Exception {
        var task = new FutureTask<>(action);
        Platform.runLater(task);
        return task.get(45, TimeUnit.SECONDS);
    }
}
