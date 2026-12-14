/*
 * Companion CLI project-mode verification script.
 * Invoked via:
 *   qupath.QuPath script -p <project.qpproj> -i synthetic_slide_1.png project_batch_verify.groovy
 *
 * Validates that QuPath's built-in CLI project loader, default QPEx static imports,
 * saved project object/pixel classifiers, and native RustCore work together seamlessly.
 */

import qupath.lib.objects.classes.PathClass
import qupath.lib.rust.RustCore

def check = { boolean condition, String message ->
    if (!condition) {
        throw new IllegalStateException("CLI PROJECT VERIFY FAILED: " + message)
    }
}

println "=== [START] CLI -p project batch verification ==="
check(RustCore.isAvailable(), "RustCore.isAvailable() must be true in CLI -p mode")

def proj = getProject()
def imgData = getCurrentImageData()
check(proj != null, "getProject() must be non-null in -p mode")
check(imgData != null, "getCurrentImageData() must be non-null in -p mode")

def cells = getCellObjects()
check(cells.size() == 600, "Expected 600 saved cells on synthetic_slide_1.png, got " + cells.size())
println "  Loaded cell measurement list type: " + cells[0].getMeasurementList().getClass().getName()

// 1. Reset + run saved composite object classifier using default QPEx static imports
resetDetectionClassifications()
check(cells.every { it.getPathClass() == null }, "resetDetectionClassifications() failed in -p mode")

runObjectClassifier("smoke_composite")
int nC0 = cells.count { it.getPathClass() == PathClass.fromString("Class0") }
int nC1 = cells.count { it.getPathClass() == PathClass.fromString("MarkerA: Class1") }
int nC2 = cells.count { it.getPathClass() == PathClass.fromString("MarkerA: MarkerB: Class2") }
check(nC0 == 200 && nC1 == 200 && nC2 == 200,
    "CLI -p runObjectClassifier('smoke_composite') mismatch: ${nC0}/${nC1}/${nC2}")

// 2. Apply intensity classification on top of composite classifications
setCellIntensityClassifications("Cell: Intensity: Mean", 10.0d, 20.0d, 30.0d)
int nC2_3p = cells.count { it.getPathClass() == PathClass.fromString("MarkerA: MarkerB: Class2: 3+") }
check(nC2_3p == 50, "Expected 50 'MarkerA: MarkerB: Class2: 3+' cells, got " + nC2_3p)

// 3. Load and apply saved pixel classifier by project name
createAnnotationsFromPixelClassifier("smoke_pixel_rtrees", 10.0, 10.0, "DELETE_EXISTING", "SPLIT")
def anns = getAnnotationObjects()
check(anns.size() >= 2, "Expected >=2 annotations from smoke_pixel_rtrees in -p mode, got " + anns.size())
check(anns.any { it.getPathClass() == PathClass.fromString("Tumor") }, "Missing Tumor annotation in -p mode")
check(anns.any { it.getPathClass() == PathClass.fromString("Stroma") }, "Missing Stroma annotation in -p mode")

println "=== [PASS]  CLI -p project batch verification (cells=600, anns=${anns.size()}, RustCore=${RustCore.getVersion()}) ==="
