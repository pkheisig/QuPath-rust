# JavaFX desktop smoke test

Run from the checkout root on Apple silicon after assembling the desktop distribution.
Use a dedicated output directory. The harness compiles with JDK 25 and uses the
matching OpenJFX graphics source archive in the Gradle cache. Set `JAVA_HOME` and
`JAVAFX_SOURCES` explicitly if those files are elsewhere.

```sh
out="$HOME/.codex/runtime/QuPath-rust-parity-ui"
tools/parity-ui/run.sh "$out/fork"
```

The optional second argument is a directory of application jars and native
libraries, such as a packaged app's `Contents/app`. The optional third argument
is a test RGB TIFF. By default the harness generates a seeded 1280 × 960 TIFF
in a temporary directory. It uses an isolated home, in-memory preferences,
a temporary QuPath user directory and JavaFX's Monocle headless display.

To compare with an unmodified QuPath 0.7.0 installation, run the same workflow
with its jars, then compare the inventory files. A nonzero diff flags any
difference in command order, labels, type, accelerators, visibility or disabled
state. Use the same TIFF and extension set for both runs.

```sh
PARITY_REFERENCE=true PARITY_SCREENSHOTS=false tools/parity-ui/run.sh \
    "$out/reference" /Applications/QuPath-0.7.0-arm64.app/Contents/app
diff -u "$out/reference/inventory.tsv" "$out/fork/inventory.tsv"
```

The default run requires the Rust TIFF reader. It opens every main menu,
checks all three Classify submenus in order, opens five dialogs and runs
Groovy in the rich editor. It verifies three annotations and exercises the
nine tool shortcuts, both training shortcuts, opening the editor and Run.
The inventory includes commands that the smoke test does not execute.
The editor inventory records the initial empty script.

Each PNG combines the live JavaFX scenes of the main window, its dialogs
and popups at their own positions on a 1728 × 1117 display rendered at 2×.
Native title bars and the macOS menu bar are outside those scenes.
`PARITY_SCREENSHOTS=false` skips PNG output while running the same actions.
