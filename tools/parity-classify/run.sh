#!/usr/bin/env bash
# Exercise the packaged launcher if supplied, otherwise the Gradle installDist jars.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../.." && pwd)
scratch=$(mktemp -d "${TMPDIR:-/tmp}/qupath-classify.XXXXXX")
trap 'rm -rf "$scratch"' EXIT
export HOME="$scratch" TMPDIR="$scratch" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 RAYON_NUM_THREADS=3
export JAVA_TOOL_OPTIONS="-Duser.home=\"$scratch\" -Djava.util.prefs.userRoot=\"$scratch\" -Djava.awt.headless=true -XX:ActiveProcessorCount=3 -Xmx1g"
if [[ $# -eq 1 ]]; then
    app=("$1")
else
    lib="$root/build/install/QuPath/lib"
    app=("${JAVA_HOME:?Set JAVA_HOME to JDK 25}/bin/java" --enable-native-access=ALL-UNNAMED -cp "$lib/*" qupath.QuPath)
fi

"${app[@]}" script "$here/classify_smoke.groovy" --args "$scratch"
project="$scratch/run-output/qupath-project/project.qpproj"
test -s "$project"
"${app[@]}" script -p "$project" -i synthetic_slide_1.png "$here/project_batch_verify.groovy"

# Windows editors can prefix a script with a UTF-8 BOM. Also exercise the
# non-zero exit path after the image server has created background threads.
python3 - "$scratch" "$project" "${app[@]}" <<'PY'
from pathlib import Path
import subprocess
import sys

scratch, project, *launcher = sys.argv[1:]
script = Path(scratch) / 'windows.groovy'
for source, marker, expected in [
    ('println "read " + getDetectionObjects().size()', 'read 600', 0),
    ('assert false : "expected assertion"', 'expected assertion', 1),
]:
    script.write_text(source, encoding='utf-8-sig')
    proc = subprocess.run([*launcher, 'script', '-p', project, '-i', 'synthetic_slide_1.png', str(script)],
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    if proc.returncode != expected or marker not in proc.stdout:
        raise SystemExit(proc.stdout + f'Unexpected script result (exit {proc.returncode})')
print('Passed Windows script encoding and assertion failure checks')
PY
