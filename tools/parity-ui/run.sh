#!/usr/bin/env bash
# Run against an already assembled desktop distribution. No Gradle or native build.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
out=${1:?Usage: run.sh OUTPUT_DIR [DISTRIBUTION_LIB_DIR] [TIFF]}
lib=${2:-"$root/build/install/QuPath/lib"}
jdk=${JAVA_HOME:-$(find "$HOME/.gradle/jdks" -path '*/jdk-25*/Contents/Home/bin/javac' -print -quit | sed 's@/bin/javac$@@')}
graphics=$(find "$lib" -name 'javafx-graphics-*-mac-aarch64.jar' -print -quit)
version=$(basename "$graphics" | sed -E 's/javafx-graphics-(.*)-mac-aarch64.jar/\1/')
sources=${JAVAFX_SOURCES:-$(find "$HOME/.gradle/caches/modules-2/files-2.1/org.openjfx/javafx-graphics/$version" -name '*-sources.jar' -print -quit)}
[[ -x "$jdk/bin/javac" && -f "$sources" ]] || { echo "Set JAVA_HOME to JDK 25 and JAVAFX_SOURCES to javafx-graphics $version sources" >&2; exit 1; }
mkdir -p "$out"
out=$(cd "$out" && pwd)
lib=$(cd "$lib" && pwd)
image=${3:-}
if [[ -n "$image" ]]; then image=$(cd "$(dirname "$image")" && pwd)/$(basename "$image"); fi
run=$(mktemp -d "$out/run.XXXXXX")
trap 'rm -rf "$run"' EXIT
mkdir -p "$run/classes" "$run/home" "$run/tmp" "$run/user"
export HOME="$run/home" TMPDIR="$run/tmp" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=3
cd "$run"
# The desktop JavaFX binaries omit Monocle. Compile its matching headless
# backend from the cached OpenJFX sources, without changing application jars.
"$jdk/bin/jar" xf "$sources" com/sun/glass/ui/monocle
"$jdk/bin/javac" -J-XX:ActiveProcessorCount=3 -proc:none -cp "$lib/*" -d classes \
    com/sun/glass/ui/monocle/*.java "$here"/*.java
# HeadlessPlatform uses NullCursor. The source archive omits its raw resources.
for cursor in $(sed -n 's/.*return "\([A-Za-z]*\)";.*/\1/p' com/sun/glass/ui/monocle/MonocleCursor.java); do
    head -c 1024 /dev/zero > "classes/com/sun/glass/ui/monocle/Cursor${cursor}Translucent.raw"
done
"$jdk/bin/java" -Xmx2g -XX:ActiveProcessorCount=3 --enable-native-access=ALL-UNNAMED \
    -Djava.awt.headless=true -Dglass.platform=Monocle -Dmonocle.platform=Headless \
    -Dheadless.geometry=1728x1117 -Dprism.order=sw -Duser.home="$HOME" -Djava.io.tmpdir="$TMPDIR" \
    -Djava.util.prefs.PreferencesFactory=qupath.lib.gui.scripting.TestPreferences \
    -Duser.language=en -Duser.country=US -Dqupath.enableSystemMenuBar=false -Dqupath.startup.script=false \
    -Dqupath.rust.lib="$lib/libqupath_rust_core.dylib" -cp "$run/classes:$lib/*" \
    qupath.lib.gui.scripting.DesktopSmoke "$out" "$image"
