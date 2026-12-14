/*
 * End-to-end headless Groovy smoke script for packaged QuPath 0.7.0 with native Rust loaded.
 *
 * Exercises:
 *   1. Native RustCore & CompiledTreeForest availability
 *   2. Synthetic multi-channel RGB images + QuPath Project creation, save, and reload
 *   3. Object classifier: single-measurement threshold, channel classifier, v0.5/v0.6 legacy name fallback
 *   4. Object classifier: intensity classifications (binary Positive/Negative, 3-tier 1+/2+/3+) & intensity reset
 *   5. Object classifier: OpenCV training & prediction (RTrees compiled fast-path + NormalBayesClassifier)
 *   6. Object classifier: composite classifier (threshold + OpenCV ML + Ignore* handling)
 *   7. Object classifier: save/load via Project ResourceManager, file JSON, QP.loadObjectClassifier/runObjectClassifier, & reset
 *   8. Pixel classifier: threshold (ThresholdPixelClassifier & ImageOps pipeline) + annotations/detections/centroids/measurements
 *   9. Pixel classifier: OpenCV RTrees training via PixelClassifierTraining & prediction (CLASSIFICATION + PROBABILITY)
 *  10. Pixel classifier: save/load via Project ResourceManager, file JSON, QP.loadPixelClassifier + prediction parity
 *  11. Training regions & multi-image project: Region* annotations -> SparseImageServer training image -> pixel training & prediction
 *  12. Project entry ImageData persistence & reload with classified detections
 *
 * Usage:
 *   qupath.QuPath script /path/to/classify_smoke.groovy --args <scratchDir>
 */

import org.bytedeco.javacpp.indexer.FloatIndexer
import org.bytedeco.javacpp.indexer.IntIndexer
import org.bytedeco.opencv.global.opencv_core
import org.bytedeco.opencv.opencv_core.Mat
import org.bytedeco.opencv.opencv_ml.NormalBayesClassifier
import org.bytedeco.opencv.opencv_ml.RTrees

import qupath.lib.classifiers.object.ObjectClassifier
import qupath.lib.classifiers.object.ObjectClassifiers
import qupath.lib.classifiers.pixel.PixelClassifier
import qupath.lib.classifiers.pixel.PixelClassifierMetadata
import qupath.lib.images.ImageData
import qupath.lib.images.ImageData.ImageType
import qupath.lib.images.servers.ColorTransforms
import qupath.lib.images.servers.ImageChannel
import qupath.lib.images.servers.ImageServer
import qupath.lib.images.servers.ImageServerMetadata.ChannelType
import qupath.lib.images.servers.ImageServers
import qupath.lib.images.servers.PixelCalibration
import qupath.lib.images.servers.ServerTools
import qupath.lib.images.servers.SparseImageServer
import qupath.lib.images.servers.TransformedServerBuilder
import qupath.lib.objects.PathCellObject
import qupath.lib.objects.PathDetectionObject
import qupath.lib.objects.PathObject
import qupath.lib.objects.PathObjectFilter
import qupath.lib.objects.PathObjects
import qupath.lib.objects.classes.PathClass
import qupath.lib.objects.classes.PathClassTools
import qupath.lib.projects.Project
import qupath.lib.projects.ProjectIO
import qupath.lib.projects.Projects
import qupath.lib.regions.ImagePlane
import qupath.lib.regions.ImageRegion
import qupath.lib.regions.RegionRequest
import qupath.lib.roi.ROIs
import qupath.lib.rust.RustCore
import qupath.lib.scripting.QP
import qupath.opencv.ml.CompiledTreeForest
import qupath.opencv.ml.OpenCVClassifiers
import qupath.opencv.ml.objects.OpenCVMLClassifier
import qupath.opencv.ml.objects.features.FeatureExtractors
import qupath.opencv.ml.pixel.PixelClassifierTools
import qupath.opencv.ml.pixel.PixelClassifiers
import qupath.opencv.ops.ImageOps
import qupath.process.gui.commands.ml.PixelClassifierTraining

import javax.imageio.ImageIO
import java.awt.Color
import java.awt.image.BufferedImage
import java.nio.file.Files
import java.nio.file.Path
import java.nio.file.Paths

// ---------------------------------------------------------------------------
// Harness helpers
// ---------------------------------------------------------------------------
int passedSections = 0
List<String> sectionLog = []

def runSection = { String name, Closure body ->
    long t0 = System.currentTimeMillis()
    println "=== [START] ${name} ==="
    body.call()
    long dt = System.currentTimeMillis() - t0
    passedSections++
    sectionLog.add("${name} (${dt} ms)")
    println "=== [PASS]  ${name} (${dt} ms) ==="
}

def check = { boolean condition, String message ->
    if (!condition) {
        throw new IllegalStateException("ASSERTION FAILED: " + message)
    }
}

def writeSyntheticImage = { Path outFile, boolean invertHalves ->
    int w = 128
    int h = 128
    BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_INT_RGB)
    for (int y = 0; y < h; y++) {
        for (int x = 0; x < w; x++) {
            boolean tumorSide = invertHalves ? (x >= 64) : (x < 64)
            // Small deterministic spatial variation so tree splits aren't degenerate on constants
            int jitter = ((x * 7 + y * 13) % 11) - 5
            int r, g, b
            if (tumorSide) {
                // High Red, low Green/Blue -> Tumor
                r = Math.max(0, Math.min(255, 225 + jitter))
                g = Math.max(0, Math.min(255, 30 + jitter))
                b = Math.max(0, Math.min(255, 35 + jitter))
            } else {
                // Low Red, high Green/Blue -> Stroma
                r = Math.max(0, Math.min(255, 30 + jitter))
                g = Math.max(0, Math.min(255, 205 + jitter))
                b = Math.max(0, Math.min(255, 215 + jitter))
            }
            img.setRGB(x, y, new Color(r, g, b).getRGB())
        }
    }
    Files.createDirectories(outFile.getParent())
    boolean ok = ImageIO.write(img, "png", outFile.toFile())
    check(ok && Files.isRegularFile(outFile), "Failed to write synthetic PNG: " + outFile)
    return outFile
}

def createCell = { double x, double y, double markerA, double markerB, double intensity, double area ->
    def cellRoi = ROIs.createRectangleROI(x, y, 4, 4, ImagePlane.getDefaultPlane())
    def nucRoi = ROIs.createRectangleROI(x + 1, y + 1, 2, 2, ImagePlane.getDefaultPlane())
    def cell = PathObjects.createCellObject(cellRoi, nucRoi, null, null)
    def ml = cell.getMeasurementList()
    ml.put("Cytoplasm: MarkerA: Mean", markerA)
    ml.put("Nucleus: MarkerB: Mean", markerB)
    ml.put("Cell: Intensity: Mean", intensity)
    ml.put("Nucleus: Area", area)
    ml.close()
    return cell
}

// Refuse to reuse a previous run or delete anything at a caller-supplied path.
check(args != null && args.length == 1 && !args[0].isBlank(), "Expected an isolated scratch folder")
Path workDir = Files.createDirectory(Paths.get(args[0]).toAbsolutePath().resolve("run-output"))
println "Scratch work directory: ${workDir}"

// Ensure Gson type adapters & core classes are initialized
QP.getCoreClasses()

// Shared state across sections
Path img1Path = workDir.resolve("images/synthetic_slide_1.png")
Path img2Path = workDir.resolve("images/synthetic_slide_2.png")
Path projectDir = workDir.resolve("qupath-project")
Path standaloneDir = workDir.resolve("standalone-classifiers")
Files.createDirectories(projectDir)
Files.createDirectories(standaloneDir)

Project<BufferedImage> project = null
ImageData<BufferedImage> imageData = null
ImageServer<BufferedImage> server1 = null
ImageServer<BufferedImage> server2 = null
List<PathObject> allCells = []
ObjectClassifier<BufferedImage> threshClassifierA = null
ObjectClassifier<BufferedImage> threshClassifierB = null
ObjectClassifier<BufferedImage> mlRtreesClassifier = null
ObjectClassifier<BufferedImage> compositeClassifier = null
PixelClassifier pixelThreshClassifier = null
PixelClassifier pixelOpThreshClassifier = null
PixelClassifier pixelTrainedClassifier = null

try {
    // -----------------------------------------------------------------------
    // 1. Native Rust core & compiled tree forest availability
    // -----------------------------------------------------------------------
    runSection("1. Native RustCore & CompiledTreeForest availability") {
        boolean rustAvail = RustCore.isAvailable()
        String rustVer = RustCore.getVersion()
        boolean flatAvail = CompiledTreeForest.isNativeFlatAvailable()
        boolean denseAvail = CompiledTreeForest.isNativeDenseAvailable()
        println "  RustCore.isAvailable=${rustAvail}, version=${rustVer}, nativeFlat=${flatAvail}, nativeDense=${denseAvail}"
        check(rustAvail, "RustCore.isAvailable() must be true")
        check(rustVer != null && !rustVer.isBlank(), "RustCore.getVersion() must be non-empty")
        check(flatAvail, "CompiledTreeForest.isNativeFlatAvailable() must be true")
        check(denseAvail, "CompiledTreeForest.isNativeDenseAvailable() must be true")
    }

    // -----------------------------------------------------------------------
    // 2. Synthetic image generation + QuPath Project creation, save, reload
    // -----------------------------------------------------------------------
    runSection("2. Synthetic images & QuPath Project creation/reload") {
        writeSyntheticImage(img1Path, false)
        writeSyntheticImage(img2Path, true)

        project = Projects.createProject(projectDir.toFile(), BufferedImage.class)
        project.setPathClasses([
            PathClass.fromString("Tumor"),
            PathClass.fromString("Stroma"),
            PathClass.fromString("MarkerA"),
            PathClass.fromString("MarkerB"),
            PathClass.fromString("Class0"),
            PathClass.fromString("Class1"),
            PathClass.fromString("Class2"),
            PathClass.StandardPathClasses.REGION,
            PathClass.StandardPathClasses.IGNORE
        ])

        server1 = ImageServers.buildServer(img1Path.toUri())
        check(server1.getWidth() == 128 && server1.getHeight() == 128, "Expected 128x128 synthetic image 1")
        check(server1.nChannels() == 3, "Expected 3 RGB channels on synthetic image 1")

        def entry1 = project.addImage(server1.getBuilder())
        entry1.setImageName("synthetic_slide_1.png")
        imageData = new ImageData<>(server1, ImageType.OTHER)
        entry1.saveImageData(imageData)
        project.syncChanges()

        Path qpprojPath = project.getPath()
        check(Files.isRegularFile(qpprojPath), "Project file project.qpproj must exist on disk")

        // Reload project from disk to verify persistence
        Project<BufferedImage> reloadedProject = ProjectIO.loadProject(qpprojPath.toFile(), BufferedImage.class)
        check(reloadedProject.getImageList().size() == 1, "Reloaded project must have 1 image entry")
        check(reloadedProject.getImageList().get(0).getImageName() == "synthetic_slide_1.png", "Reloaded entry name mismatch")
        project = reloadedProject

        // Bind project & imageData for QP.* scripting APIs
        QP.setBatchProjectAndImage(project, imageData)
        check(QP.getProject() == project, "QP.getProject() must match bound project")
        check(QP.getCurrentImageData() == imageData, "QP.getCurrentImageData() must match bound imageData")
    }

    // -----------------------------------------------------------------------
    // 3. Synthetic cells + Object Classifier (Threshold, Channel, v0.5/v0.6 fallback)
    // -----------------------------------------------------------------------
    runSection("3. Object classifier: threshold, channel, and legacy name fallback") {
        // 600 cells in 3 clear groups of 200 (exceeds RUST_DENSE_MIN_ROWS=256 and RUST_MMAP_MIN_ROWS=512)
        // Group 0 (0..199):   MarkerA low (1..5),   MarkerB low (1..5),   Area ~12
        // Group 1 (200..399): MarkerA high (22..28), MarkerB low (1..5),   Area ~25
        // Group 2 (400..599): MarkerA high (22..28), MarkerB high (22..28), Area ~40
        // Intensity cycles across 4 tiers [5, 15, 25, 35] -> 150 cells per tier across all 600 cells
        double[] intensityTiers = [5.0d, 15.0d, 25.0d, 35.0d] as double[]
        for (int i = 0; i < 600; i++) {
            double x = 2.0 + (i % 30) * 4.0
            double y = 2.0 + ((int)(i / 30)) * 6.0
            double jitter = (i % 7) * 0.5
            double markerA, markerB, area
            if (i < 200) {
                markerA = 1.0 + jitter
                markerB = 1.0 + jitter
                area = 10.0 + jitter
            } else if (i < 400) {
                markerA = 22.0 + jitter
                markerB = 1.0 + jitter
                area = 24.0 + jitter
            } else {
                markerA = 22.0 + jitter
                markerB = 22.0 + jitter
                area = 38.0 + jitter
            }
            double intensity = intensityTiers[i % 4]
            allCells.add(createCell(x, y, markerA, markerB, intensity, area))
        }
        // Add a non-cell tile object to verify PathObjectFilter.CELLS ignores non-cells
        def nonCellTile = PathObjects.createTileObject(
            ROIs.createRectangleROI(0, 0, 10, 10, ImagePlane.getDefaultPlane()), null, null)
        nonCellTile.getMeasurementList().put("Cytoplasm: MarkerA: Mean", 100.0)
        nonCellTile.getMeasurementList().close()

        imageData.getHierarchy().addObjects(allCells)
        imageData.getHierarchy().addObject(nonCellTile)
        check(imageData.getHierarchy().getCellObjects().size() == 600, "Expected 600 cell objects in hierarchy")

        // 3a. Single-measurement threshold classifier (with Ignore* below threshold)
        threshClassifierA = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Cytoplasm: MarkerA: Mean")
            .cells()
            .threshold(10.0)
            .aboveEquals("MarkerA")
            .below("Ignore*")
            .build()

        threshClassifierB = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("Nucleus: MarkerB: Mean")
            .cells()
            .threshold(10.0)
            .aboveEquals("MarkerB")
            .below("Ignore*")
            .build()

        int classifiedCount = threshClassifierA.classifyObjects(imageData, true)
        check(classifiedCount == 400, "Threshold classifier should change 400 cells (null -> MarkerA; 200 stay null via Ignore*), got " + classifiedCount)
        check(nonCellTile.getPathClass() == null, "Non-cell tile must not be classified by CELLS-filtered classifier")

        int nNull = allCells.subList(0, 200).count { it.getPathClass() == null }
        int nMarkerA = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA") }
        check(nNull == 200, "Expected 200 Group 0 cells unclassified (Ignore*), got " + nNull)
        check(nMarkerA == 400, "Expected 400 Group 1+2 cells classified as MarkerA, got " + nMarkerA)

        // 3b. Channel classifier
        def chan = ImageChannel.getInstance("MarkerB_Ch", Color.GREEN.getRGB())
        def chanClassifier = ObjectClassifiers.createChannelClassifier(
            PathObjectFilter.CELLS, chan, "Nucleus: MarkerB: Mean", 10.0)
        chanClassifier.classifyObjects(imageData, true)
        int nChanPos = allCells.subList(400, 600).count { it.getPathClass() == PathClass.fromString("MarkerB_Ch") }
        int nChanNeg = allCells.subList(0, 400).count { it.getPathClass() == null }
        check(nChanPos == 200 && nChanNeg == 400, "Channel classifier expected 200 pos / 400 null, got ${nChanPos}/${nChanNeg}")

        // 3c. Legacy v0.5 channel-first measurement name fallback against v0.6+ compartment-first cells
        def legacyClassifier = new ObjectClassifiers.ClassifyByMeasurementBuilder<BufferedImage>("MarkerA: Cytoplasm: Mean")
            .cells()
            .threshold(10.0)
            .aboveEquals("MarkerA")
            .below("Ignore*")
            .build()
        check(legacyClassifier.getMissingFeatures(imageData, allCells).isEmpty(), "Legacy fallback should report no missing features")
        legacyClassifier.classifyObjects(imageData, true)
        int nLegacyPos = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA") }
        check(nLegacyPos == 400, "Legacy fallback classifier expected 400 MarkerA cells, got " + nLegacyPos)
    }

    // -----------------------------------------------------------------------
    // 4. Object Classifier: Intensity Classifications & Intensity Reset
    // -----------------------------------------------------------------------
    runSection("4. Object classifier: intensity classifications (binary & 1+/2+/3+) and reset") {
        // Leave Group 0 unclassified (null) and Groups 1+2 classified as MarkerA from step 3c
        // 4a. Binary intensity threshold (10.0): [5] -> Negative (150), [15,25,35] -> Positive (450)
        QP.setCellIntensityClassifications("Cell: Intensity: Mean", 10.0d)
        int g0Neg = allCells.subList(0, 200).count { it.getPathClass() == PathClass.fromString("Negative") }
        int g0Pos = allCells.subList(0, 200).count { it.getPathClass() == PathClass.fromString("Positive") }
        int g12Neg = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: Negative") }
        int g12Pos = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: Positive") }
        check(g0Neg == 50 && g0Pos == 150, "Binary intensity Group 0 expected 50 Neg / 150 Pos, got ${g0Neg}/${g0Pos}")
        check(g12Neg == 100 && g12Pos == 300, "Binary intensity Group 1+2 expected 100 MarkerA:Negative / 300 MarkerA:Positive, got ${g12Neg}/${g12Pos}")

        // 4b. 3-tier graded intensity thresholds (10, 20, 30): Negative / 1+ / 2+ / 3+
        QP.setCellIntensityClassifications("Cell: Intensity: Mean", 10.0d, 20.0d, 30.0d)
        int cNeg = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: Negative") }
        int c1p  = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: 1+") }
        int c2p  = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: 2+") }
        int c3p  = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: 3+") }
        check(cNeg == 100 && c1p == 100 && c2p == 100 && c3p == 100,
            "3-tier intensity expected 100 each of Negative/1+/2+/3+, got ${cNeg}/${c1p}/${c2p}/${c3p}")

        // 4c. Reset intensity classifications while preserving base class
        QP.resetIntensityClassifications(imageData.getHierarchy())
        int g0After = allCells.subList(0, 200).count { it.getPathClass() == null }
        int g12After = allCells.subList(200, 600).count { it.getPathClass() == PathClass.fromString("MarkerA") }
        check(g0After == 200 && g12After == 400, "resetIntensityClassifications should strip intensity and preserve MarkerA")
    }

    // -----------------------------------------------------------------------
    // 5. Object Classifier: Train & Predict with OpenCV (RTrees + NormalBayes)
    // -----------------------------------------------------------------------
    runSection("5. Object classifier: OpenCV training & prediction (RTrees & NormalBayes)") {
        List<String> featureNames = [
            "Cytoplasm: MarkerA: Mean",
            "Nucleus: MarkerB: Mean",
            "Nucleus: Area"
        ]
        def extractor = FeatureExtractors.<BufferedImage>createMeasurementListFeatureExtractor(featureNames)
        List<PathClass> mlClasses = [
            PathClass.fromString("Class0"),
            PathClass.fromString("Class1"),
            PathClass.fromString("Class2")
        ]

        // Sample 30 training cells per class (90 total), leaving 510 unseen test cells
        List<PathObject> trainCells = []
        List<Integer> trainLabels = []
        for (int c = 0; c < 3; c++) {
            int offset = c * 200
            for (int k = 0; k < 30; k++) {
                trainCells.add(allCells.get(offset + k))
                trainLabels.add(c)
            }
        }

        int nTrain = trainCells.size()
        int nFeat = featureNames.size()
        Mat samples = new Mat(nTrain, nFeat, opencv_core.CV_32FC1)
        Mat targets = new Mat(nTrain, 1, opencv_core.CV_32SC1)
        try {
            def buf = samples.createBuffer()
            extractor.extractFeatures(imageData, trainCells, buf)
            IntIndexer tIdx = targets.createIndexer()
            for (int i = 0; i < nTrain; i++) {
                tIdx.put(i, 0, trainLabels.get(i))
            }
            tIdx.release()

            // 5a. RTrees (compiled flat-tree fast path + Rust parity)
            def rtreesModel = OpenCVClassifiers.createStatModel(RTrees.class)
            def tdRtrees = rtreesModel.createTrainData(samples, targets, null, false)
            rtreesModel.train(tdRtrees)
            tdRtrees.close()
            check(rtreesModel.isTrained(), "RTrees model must report isTrained()==true")
            def compiledForest = rtreesModel.getCompiledTreeForest()
            check(compiledForest != null, "Trained RTrees must compile to CompiledTreeForest")
            println "  RTrees compiled forest active features: ${compiledForest.getActiveFeatureIndices().length}"

            mlRtreesClassifier = OpenCVMLClassifier.create(
                rtreesModel, PathObjectFilter.CELLS, extractor, mlClasses)

            QP.resetDetectionClassifications()
            mlRtreesClassifier.classifyObjects(imageData, allCells, true)
            int r0 = allCells.subList(0, 200).count { it.getPathClass() == mlClasses[0] }
            int r1 = allCells.subList(200, 400).count { it.getPathClass() == mlClasses[1] }
            int r2 = allCells.subList(400, 600).count { it.getPathClass() == mlClasses[2] }
            println "  RTrees 600-cell predictions: Class0=${r0}/200, Class1=${r1}/200, Class2=${r2}/200"
            check(r0 == 200 && r1 == 200 && r2 == 200, "RTrees expected 200/200/200 accuracy, got ${r0}/${r1}/${r2}")

            // 5b. NormalBayesClassifier (exercises non-compiled OpenCV Mat predict path)
            def bayesModel = OpenCVClassifiers.createStatModel(NormalBayesClassifier.class)
            def tdBayes = bayesModel.createTrainData(samples, targets, null, false)
            bayesModel.train(tdBayes)
            tdBayes.close()
            check(bayesModel.isTrained(), "NormalBayes model must report isTrained()==true")
            def bayesClassifier = OpenCVMLClassifier.create(
                bayesModel, PathObjectFilter.CELLS, extractor, mlClasses)

            QP.resetDetectionClassifications()
            bayesClassifier.classifyObjects(imageData, allCells, true)
            int b0 = allCells.subList(0, 200).count { it.getPathClass() == mlClasses[0] }
            int b1 = allCells.subList(200, 400).count { it.getPathClass() == mlClasses[1] }
            int b2 = allCells.subList(400, 600).count { it.getPathClass() == mlClasses[2] }
            println "  NormalBayes 600-cell predictions: Class0=${b0}/200, Class1=${b1}/200, Class2=${b2}/200"
            check(b0 == 200 && b1 == 200 && b2 == 200, "NormalBayes expected 200/200/200 accuracy, got ${b0}/${b1}/${b2}")
        } finally {
            samples.close()
            targets.close()
        }
    }

    // -----------------------------------------------------------------------
    // 6. Object Classifier: Composite Classifier
    // -----------------------------------------------------------------------
    runSection("6. Object classifier: composite classifier (threshold + OpenCV ML)") {
        // Combine MarkerA threshold, MarkerB threshold, and OpenCV RTrees ML classifier
        compositeClassifier = ObjectClassifiers.createCompositeClassifier([
            threshClassifierA, threshClassifierB, mlRtreesClassifier
        ])

        QP.resetDetectionClassifications()
        compositeClassifier.classifyObjects(imageData, allCells, true)

        int m0 = allCells.subList(0, 200).count { it.getPathClass() == PathClass.fromString("Class0") }
        int m1 = allCells.subList(200, 400).count { it.getPathClass() == PathClass.fromString("MarkerA: Class1") }
        int m2 = allCells.subList(400, 600).count { it.getPathClass() == PathClass.fromString("MarkerA: MarkerB: Class2") }
        println "  Composite predictions: Class0=${m0}/200, MarkerA:Class1=${m1}/200, MarkerA:MarkerB:Class2=${m2}/200"
        check(m0 == 200 && m1 == 200 && m2 == 200,
            "Composite classifier expected 200/200/200 exact merged classes, got ${m0}/${m1}/${m2}")
    }

    // -----------------------------------------------------------------------
    // 7. Object Classifier: Save/Load (Project + File + QP.*) & Reset
    // -----------------------------------------------------------------------
    runSection("7. Object classifier: save/load (project, file, QP) and reset") {
        def objMgr = project.getObjectClassifiers()
        objMgr.put("smoke_thresh_a", threshClassifierA)
        objMgr.put("smoke_thresh_b", threshClassifierB)
        objMgr.put("smoke_rtrees_ml", mlRtreesClassifier)
        objMgr.put("smoke_composite", compositeClassifier)

        check(objMgr.contains("smoke_thresh_a"), "Project must contain smoke_thresh_a")
        check(objMgr.contains("smoke_rtrees_ml"), "Project must contain smoke_rtrees_ml")
        check(objMgr.contains("smoke_composite"), "Project must contain smoke_composite")

        // Also test standalone JSON file write/read round-trip
        Path fileComposite = standaloneDir.resolve("composite_obj.json")
        Path fileRtrees = standaloneDir.resolve("rtrees_obj.json")
        ObjectClassifiers.writeClassifier(compositeClassifier, fileComposite)
        ObjectClassifiers.writeClassifier(mlRtreesClassifier, fileRtrees)
        check(Files.isRegularFile(fileComposite) && Files.size(fileComposite) > 0, "Standalone composite JSON not written")
        check(Files.isRegularFile(fileRtrees) && Files.size(fileRtrees) > 0, "Standalone RTrees JSON not written")

        // Reset detection classifications (while keeping an annotation classified to verify scope)
        def testAnn = PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(0, 0, 16, 16, ImagePlane.getDefaultPlane()),
            PathClass.fromString("Tumor"))
        imageData.getHierarchy().addObject(testAnn)
        QP.resetDetectionClassifications()
        check(allCells.every { it.getPathClass() == null }, "resetDetectionClassifications() must clear all 600 cells")
        check(testAnn.getPathClass() == PathClass.fromString("Tumor"), "resetDetectionClassifications() must not clear annotations")

        // Reload via QP.runObjectClassifier(name) from project
        QP.runObjectClassifier("smoke_composite")
        check(allCells.subList(0, 200).every { it.getPathClass() == PathClass.fromString("Class0") }, "Reloaded project composite failed on Group 0")
        check(allCells.subList(200, 400).every { it.getPathClass() == PathClass.fromString("MarkerA: Class1") }, "Reloaded project composite failed on Group 1")
        check(allCells.subList(400, 600).every { it.getPathClass() == PathClass.fromString("MarkerA: MarkerB: Class2") }, "Reloaded project composite failed on Group 2")

        // Reload via QP.runObjectClassifier(multiple names -> dynamic composite)
        QP.resetDetectionClassifications()
        QP.runObjectClassifier("smoke_thresh_a", "smoke_thresh_b")
        check(allCells.subList(0, 200).every { it.getPathClass() == null }, "Multi-name runObjectClassifier failed on Group 0")
        check(allCells.subList(200, 400).every { it.getPathClass() == PathClass.fromString("MarkerA") }, "Multi-name runObjectClassifier failed on Group 1")
        check(allCells.subList(400, 600).every { it.getPathClass() == PathClass.fromString("MarkerA: MarkerB") }, "Multi-name runObjectClassifier failed on Group 2")

        // Reload from standalone file and verify identical RTrees predictions
        QP.resetClassifications(PathCellObject.class)
        check(allCells.every { it.getPathClass() == null }, "resetClassifications(PathCellObject) must clear all cells")
        def loadedFileRtrees = ObjectClassifiers.<BufferedImage>readClassifier(fileRtrees)
        loadedFileRtrees.classifyObjects(imageData, allCells, true)
        check(allCells.subList(0, 200).every { it.getPathClass() == PathClass.fromString("Class0") }, "File-reloaded RTrees failed Group 0")
        check(allCells.subList(200, 400).every { it.getPathClass() == PathClass.fromString("Class1") }, "File-reloaded RTrees failed Group 1")
        check(allCells.subList(400, 600).every { it.getPathClass() == PathClass.fromString("Class2") }, "File-reloaded RTrees failed Group 2")

        // Remove a temporary classifier resource to verify ResourceManager.remove
        objMgr.put("temp_to_delete", threshClassifierA)
        check(objMgr.contains("temp_to_delete"), "temp_to_delete should exist before removal")
        check(objMgr.remove("temp_to_delete"), "ResourceManager.remove should return true")
        check(!objMgr.contains("temp_to_delete"), "temp_to_delete should not exist after removal")

        // Clean up temporary annotation
        imageData.getHierarchy().removeObject(testAnn, true)
    }

    // -----------------------------------------------------------------------
    // 8. Pixel Classifier: Threshold (ThresholdPixelClassifier + ImageOps) & Tools
    // -----------------------------------------------------------------------
    runSection("8. Pixel classifier: threshold prediction, annotations, detections, centroids, measurements") {
        def cal = server1.getPixelCalibration()
        def tumorClass = PathClass.fromString("Tumor")
        def stromaClass = PathClass.fromString("Stroma")

        // 8a. Direct ThresholdPixelClassifier on Red channel (channel 0, threshold 128)
        pixelThreshClassifier = PixelClassifiers.createThresholdClassifier(
            cal, 0, 128.0, stromaClass, tumorClass)

        def fullReq = RegionRequest.createInstance(server1.getPath(), 1.0, 0, 0, 128, 128)
        BufferedImage predImg = pixelThreshClassifier.applyClassification(imageData, fullReq)
        check(predImg.getWidth() == 128 && predImg.getHeight() == 128, "Pixel prediction dimensions mismatch")
        def raster = predImg.getRaster()
        int leftTumor = 0
        int rightStroma = 0
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                int lbl = raster.getSample(x, y, 0)
                if (x < 64 && lbl == 1) leftTumor++
                if (x >= 64 && lbl == 0) rightStroma++
            }
        }
        check(leftTumor == 64 * 128 && rightStroma == 64 * 128,
            "ThresholdPixelClassifier expected exact 8192/8192 split, got ${leftTumor}/${rightStroma}")

        // 8b. ImageOps threshold pipeline (Gaussian blur + Threshold, as created by SimpleThresholdCommand)
        def opPipeline = ImageOps.buildImageDataOp(ColorTransforms.createChannelExtractor(0))
            .appendOps(ImageOps.Filters.gaussianBlur(1.0), ImageOps.Threshold.threshold(128.0))
        pixelOpThreshClassifier = PixelClassifiers.createClassifier(
            opPipeline, cal, [0: stromaClass, 1: tumorClass])
        BufferedImage opPredImg = pixelOpThreshClassifier.applyClassification(imageData, fullReq)
        def opRaster = opPredImg.getRaster()
        int opLeftCorrect = 0
        int opRightCorrect = 0
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 60; x++) if (opRaster.getSample(x, y, 0) == 1) opLeftCorrect++
            for (int x = 68; x < 128; x++) if (opRaster.getSample(x, y, 0) == 0) opRightCorrect++
        }
        check(opLeftCorrect == 60 * 128 && opRightCorrect == 60 * 128,
            "ImageOps Gaussian+Threshold expected exact interior split, got ${opLeftCorrect}/${opRightCorrect}")

        // 8c. Create annotations from pixel classifier via QP
        imageData.getHierarchy().clearAll()
        QP.createAnnotationsFromPixelClassifier(pixelThreshClassifier, 10.0, 10.0, "DELETE_EXISTING", "SPLIT")
        def createdAnns = imageData.getHierarchy().getAnnotationObjects()
        check(createdAnns.size() == 2, "Expected 2 annotations (Tumor & Stroma), got " + createdAnns.size())
        double tumorArea = createdAnns.find { it.getPathClass() == tumorClass }?.getROI()?.getArea() ?: -1.0
        double stromaArea = createdAnns.find { it.getPathClass() == stromaClass }?.getROI()?.getArea() ?: -1.0
        check(Math.abs(tumorArea - 8192.0) < 1e-3 && Math.abs(stromaArea - 8192.0) < 1e-3,
            "Expected Tumor/Stroma areas 8192/8192, got ${tumorArea}/${stromaArea}")

        // 8d. Create detections from pixel classifier via QP
        imageData.getHierarchy().clearAll()
        QP.createDetectionsFromPixelClassifier(pixelThreshClassifier, 10.0, 10.0, "SPLIT")
        def createdDets = imageData.getHierarchy().getDetectionObjects()
        check(createdDets.size() == 2, "Expected 2 detections from pixel classifier, got " + createdDets.size())
        check(createdDets.any { it.getPathClass() == tumorClass } && createdDets.any { it.getPathClass() == stromaClass },
            "Detections from pixel classifier must contain both Tumor and Stroma")

        // 8e. Classify detections by centroid + addPixelClassifierMeasurements on a full-image annotation
        imageData.getHierarchy().clearAll()
        def wholeAnn = PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(0, 0, 128, 128, ImagePlane.getDefaultPlane()))
        def leftDet = PathObjects.createDetectionObject(
            ROIs.createRectangleROI(20, 50, 8, 8, ImagePlane.getDefaultPlane()))
        def rightDet = PathObjects.createDetectionObject(
            ROIs.createRectangleROI(90, 50, 8, 8, ImagePlane.getDefaultPlane()))
        imageData.getHierarchy().addObjects([wholeAnn, leftDet, rightDet])
        QP.classifyDetectionsByCentroid(pixelThreshClassifier)
        check(leftDet.getPathClass() == tumorClass, "Left detection centroid should be Tumor, got " + leftDet.getPathClass())
        check(rightDet.getPathClass() == stromaClass, "Right detection centroid should be Stroma, got " + rightDet.getPathClass())

        imageData.getHierarchy().getSelectionModel().setSelectedObject(wholeAnn)
        QP.addPixelClassifierMeasurements(pixelThreshClassifier, "ThreshPix")
        double pctTumor = wholeAnn.getMeasurementList().get("ThreshPix: Tumor %")
        double pctStroma = wholeAnn.getMeasurementList().get("ThreshPix: Stroma %")
        println "  addPixelClassifierMeasurements: Tumor=${pctTumor}%, Stroma=${pctStroma}%"
        check(Math.abs(pctTumor - 50.0) < 0.5 && Math.abs(pctStroma - 50.0) < 0.5,
            "Expected ~50%/50% pixel classifier measurements, got ${pctTumor}%/${pctStroma}%")
    }

    // -----------------------------------------------------------------------
    // 9. Pixel Classifier: OpenCV RTrees Training & Prediction (Classification + Probability)
    // -----------------------------------------------------------------------
    runSection("9. Pixel classifier: OpenCV RTrees training (PixelClassifierTraining) & prediction") {
        def tumorClass = PathClass.fromString("Tumor")
        def stromaClass = PathClass.fromString("Stroma")

        // Place unlocked training annotations inside each half (leaving most of the image unseen)
        imageData.getHierarchy().getSelectionModel().clearSelection()
        imageData.getHierarchy().clearAll()
        def trainTumorAnn = PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(12, 16, 28, 28, ImagePlane.getDefaultPlane()), tumorClass)
        def trainStromaAnn = PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(84, 72, 28, 28, ImagePlane.getDefaultPlane()), stromaClass)
        imageData.getHierarchy().addObjects([trainTumorAnn, trainStromaAnn])

        // Feature calculator using RGB channels + identity & Gaussian blur
        def featureCalc = ImageOps.buildImageDataOp(
            ColorTransforms.createChannelExtractor(0),
            ColorTransforms.createChannelExtractor(1),
            ColorTransforms.createChannelExtractor(2)
        ).appendOps(
            ImageOps.Core.splitMerge(
                ImageOps.Core.identity(),
                ImageOps.Filters.gaussianBlur(1.0)
            )
        )

        def trainer = new PixelClassifierTraining(featureCalc)
        trainer.setResolution(server1.getPixelCalibration())
        def trainingData = trainer.createTrainingData(imageData)
        check(trainingData != null, "PixelClassifierTraining.createTrainingData returned null")
        def labelMap = trainingData.getLabelMap()
        check(labelMap.size() == 2 && labelMap.containsKey(tumorClass) && labelMap.containsKey(stromaClass),
            "Expected 2 training classes (Tumor, Stroma), got " + labelMap)

        def rawTd = trainingData.getTrainData()
        def trainSamples = rawTd.getTrainSamples()
        def trainResponses = rawTd.getTrainResponses()
        println "  Pixel training matrix: ${trainSamples.rows()} samples x ${trainSamples.cols()} features"
        check(trainSamples.rows() >= 500 && trainSamples.cols() == 6,
            "Expected >=500 pixel samples x 6 features, got ${trainSamples.rows()} x ${trainSamples.cols()}")

        def pixelModel = OpenCVClassifiers.createStatModel(RTrees.class)
        def formattedTd = pixelModel.createTrainData(trainSamples, trainResponses, null, false)
        pixelModel.train(formattedTd)
        formattedTd.close()
        rawTd.close()
        check(pixelModel.isTrained(), "Trained pixel RTrees model must report isTrained()==true")
        check(pixelModel.getCompiledTreeForest() != null, "Trained pixel RTrees must compile to CompiledTreeForest")

        // Build classification metadata & classifier
        Map<Integer, PathClass> invLabels = new TreeMap<>()
        labelMap.each { k, v -> invLabels.put(v, k) }
        def channels = ServerTools.classificationLabelsToChannels(invLabels, true)

        def classMeta = new PixelClassifierMetadata.Builder()
            .inputResolution(server1.getPixelCalibration())
            .inputShape(128, 128)
            .setChannelType(ChannelType.CLASSIFICATION)
            .outputChannels(channels)
            .build()
        pixelTrainedClassifier = PixelClassifiers.createClassifier(pixelModel, featureCalc, classMeta, true)

        def fullReq = RegionRequest.createInstance(server1.getPath(), 1.0, 0, 0, 128, 128)
        BufferedImage predClassImg = pixelTrainedClassifier.applyClassification(imageData, fullReq)
        int tumorLabel = labelMap.get(tumorClass)
        int stromaLabel = labelMap.get(stromaClass)
        def predRaster = predClassImg.getRaster()
        int correct = 0
        int total = 128 * 128
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                int expected = (x < 64) ? tumorLabel : stromaLabel
                if (predRaster.getSample(x, y, 0) == expected) correct++
            }
        }
        double acc = 100.0 * correct / total
        println "  Trained RTrees pixel classifier accuracy (16384 px, incl. unseen regions): ${String.format('%.2f', acc)}%"
        check(acc >= 97.0, "Trained pixel classifier accuracy too low: ${acc}%")

        // Also verify PROBABILITY output mode (8-bit probabilities summing to ~255)
        def probMeta = new PixelClassifierMetadata.Builder()
            .inputResolution(server1.getPixelCalibration())
            .inputShape(128, 128)
            .setChannelType(ChannelType.PROBABILITY)
            .outputChannels(channels)
            .build()
        def probClassifier = PixelClassifiers.createClassifier(pixelModel, featureCalc, probMeta, true)
        BufferedImage probImg = probClassifier.applyClassification(imageData, fullReq)
        check(probImg.getRaster().getNumBands() == 2, "Probability output must have 2 bands")
        int pTumorLeft = probImg.getRaster().getSample(16, 100, tumorLabel)
        int pStromaRight = probImg.getRaster().getSample(110, 20, stromaLabel)
        println "  Probability output on unseen regions: P(Tumor|left)=${pTumorLeft}/255, P(Stroma|right)=${pStromaRight}/255"
        check(pTumorLeft >= 200 && pStromaRight >= 200, "Expected high probability (>=200/255) on unseen regions")
    }

    // -----------------------------------------------------------------------
    // 10. Pixel Classifier: Resource Save/Reload & Bit-Exact Prediction Parity
    // -----------------------------------------------------------------------
    runSection("10. Pixel classifier: project resource & file save/reload parity") {
        def pixMgr = project.getPixelClassifiers()
        pixMgr.put("smoke_pixel_thresh", pixelThreshClassifier)
        pixMgr.put("smoke_pixel_op_thresh", pixelOpThreshClassifier)
        pixMgr.put("smoke_pixel_rtrees", pixelTrainedClassifier)
        project.syncChanges()

        check(pixMgr.contains("smoke_pixel_thresh"), "Project must contain smoke_pixel_thresh")
        check(pixMgr.contains("smoke_pixel_op_thresh"), "Project must contain smoke_pixel_op_thresh")
        check(pixMgr.contains("smoke_pixel_rtrees"), "Project must contain smoke_pixel_rtrees")

        // Write standalone JSON files
        Path filePixThresh = standaloneDir.resolve("pixel_thresh.json")
        Path filePixRtrees = standaloneDir.resolve("pixel_rtrees.json")
        PixelClassifiers.writeClassifier(pixelThreshClassifier, filePixThresh)
        PixelClassifiers.writeClassifier(pixelTrainedClassifier, filePixRtrees)
        check(Files.isRegularFile(filePixThresh) && Files.size(filePixThresh) > 0, "Standalone pixel threshold JSON missing")
        check(Files.isRegularFile(filePixRtrees) && Files.size(filePixRtrees) > 0, "Standalone pixel RTrees JSON missing")

        // Reload entire project from disk & rebind QP
        project = ProjectIO.loadProject(project.getPath().toFile(), BufferedImage.class)
        QP.setBatchProjectAndImage(project, imageData)

        def reloadedThresh = QP.loadPixelClassifier("smoke_pixel_thresh")
        def reloadedRtreesProj = QP.loadPixelClassifier("smoke_pixel_rtrees")
        def reloadedRtreesFile = PixelClassifiers.readClassifier(filePixRtrees)

        def fullReq = RegionRequest.createInstance(server1.getPath(), 1.0, 0, 0, 128, 128)
        BufferedImage origPred = pixelTrainedClassifier.applyClassification(imageData, fullReq)
        BufferedImage projPred = reloadedRtreesProj.applyClassification(imageData, fullReq)
        BufferedImage filePred = reloadedRtreesFile.applyClassification(imageData, fullReq)
        BufferedImage threshPred = reloadedThresh.applyClassification(imageData, fullReq)

        int mismatchesProj = 0
        int mismatchesFile = 0
        for (int y = 0; y < 128; y++) {
            for (int x = 0; x < 128; x++) {
                int v0 = origPred.getRaster().getSample(x, y, 0)
                if (projPred.getRaster().getSample(x, y, 0) != v0) mismatchesProj++
                if (filePred.getRaster().getSample(x, y, 0) != v0) mismatchesFile++
            }
        }
        check(mismatchesProj == 0, "Project-reloaded pixel RTrees had ${mismatchesProj} pixel mismatches")
        check(mismatchesFile == 0, "File-reloaded pixel RTrees had ${mismatchesFile} pixel mismatches")
        check(threshPred.getRaster().getSample(10, 10, 0) == 1 && threshPred.getRaster().getSample(100, 10, 0) == 0,
            "Reloaded threshold pixel classifier prediction mismatch")

        // Verify QP.createAnnotationsFromPixelClassifier by project resource name
        imageData.getHierarchy().getSelectionModel().clearSelection()
        imageData.getHierarchy().clearAll()
        QP.createAnnotationsFromPixelClassifier("smoke_pixel_rtrees", 10.0, 10.0, "DELETE_EXISTING", "SPLIT")
        def anns = imageData.getHierarchy().getAnnotationObjects()
        check(anns.size() >= 2, "Expected >=2 annotations from reloaded smoke_pixel_rtrees, got " + anns.size())
    }

    // -----------------------------------------------------------------------
    // 11. Training Regions & Multi-Image Project (SparseImageServer training image)
    // -----------------------------------------------------------------------
    runSection("11. Training regions & multi-image project (SparseImageServer training image)") {
        server2 = ImageServers.buildServer(img2Path.toUri())
        def entry2 = project.addImage(server2.getBuilder())
        entry2.setImageName("synthetic_slide_2.png")
        def imageData2 = new ImageData<>(server2, ImageType.OTHER)

        // Add Region* training-region rectangles to both slides (mirrors CreateTrainingImageCommand)
        def regionClass = PathClass.StandardPathClasses.REGION
        imageData.getHierarchy().clearAll()
        imageData.getHierarchy().addObject(PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(32, 32, 64, 64, ImagePlane.getDefaultPlane()), regionClass))
        project.getImageList().get(0).saveImageData(imageData)

        imageData2.getHierarchy().addObject(PathObjects.createAnnotationObject(
            ROIs.createRectangleROI(32, 32, 64, 64, ImagePlane.getDefaultPlane()), regionClass))
        entry2.saveImageData(imageData2)
        project.syncChanges()

        // Build SparseImageServer combining Region* crops from both project entries
        def sparseBuilder = new SparseImageServer.Builder()
        List<ImageServer<BufferedImage>> openSrcServers = []
        int cursorX = 0
        try {
            for (def entry : project.getImageList()) {
                def h = entry.readHierarchy()
                def regAnns = h.getAnnotationObjects().findAll { it.getPathClass() == regionClass }
                check(regAnns.size() == 1, "Expected 1 Region* annotation in " + entry.getImageName())
                def srcServer = entry.getServerBuilder().build()
                openSrcServers.add(srcServer)
                for (def ann : regAnns) {
                    def cropRegion = ImageRegion.createInstance(ann.getROI())
                    def croppedServer = new TransformedServerBuilder(srcServer).crop(cropRegion).build()
                    def outRegion = ImageRegion.createInstance(cursorX, 0, cropRegion.getWidth(), cropRegion.getHeight(), 0, 0)
                    sparseBuilder.serverRegion(outRegion, 1.0, croppedServer)
                    cursorX += cropRegion.getWidth()
                }
            }
            SparseImageServer sparseServer = sparseBuilder.build()
            try {
                check(sparseServer.getWidth() == 128 && sparseServer.getHeight() == 64,
                    "Expected combined SparseImageServer 128x64, got ${sparseServer.getWidth()}x${sparseServer.getHeight()}")
                // Add sparse training image to project (serializes SparseImageServerBuilder into project.qpproj)
                def trainEntry = project.addImage(sparseServer.getBuilder())
                trainEntry.setImageName("training_regions_combined")
                project.syncChanges()
            } finally {
                sparseServer.close()
            }
        } finally {
            openSrcServers.each { try { it.close() } catch (Exception ignored) {} }
        }

        // Reload project and open the persisted SparseImageServer training image from disk
        project = ProjectIO.loadProject(project.getPath().toFile(), BufferedImage.class)
        def reloadedTrainEntry = project.getImageList().find { it.getImageName() == "training_regions_combined" }
        check(reloadedTrainEntry != null, "Reloaded project must contain training_regions_combined entry")
        def trainImageData = reloadedTrainEntry.readImageData()
        try {
            def reloadedSparseServer = trainImageData.getServer()
            check(reloadedSparseServer.getWidth() == 128 && reloadedSparseServer.getHeight() == 64,
                "Reloaded SparseImageServer expected 128x64, got ${reloadedSparseServer.getWidth()}x${reloadedSparseServer.getHeight()}")

            // Annotate Tumor & Stroma across both cropped halves inside the combined training image:
            // Slide 1 crop [0..64):  [0..32) is Tumor (red), [32..64) is Stroma (cyan)
            // Slide 2 crop [64..128): [64..96) is Stroma (cyan), [96..128) is Tumor (red)
            def tumorClass = PathClass.fromString("Tumor")
            def stromaClass = PathClass.fromString("Stroma")
            trainImageData.getHierarchy().addObjects([
                PathObjects.createAnnotationObject(ROIs.createRectangleROI(4, 8, 22, 48, ImagePlane.getDefaultPlane()), tumorClass),
                PathObjects.createAnnotationObject(ROIs.createRectangleROI(38, 8, 22, 48, ImagePlane.getDefaultPlane()), stromaClass),
                PathObjects.createAnnotationObject(ROIs.createRectangleROI(68, 8, 22, 48, ImagePlane.getDefaultPlane()), stromaClass),
                PathObjects.createAnnotationObject(ROIs.createRectangleROI(102, 8, 22, 48, ImagePlane.getDefaultPlane()), tumorClass)
            ])
            reloadedTrainEntry.saveImageData(trainImageData)
            project.syncChanges()

            // Train pixel classifier directly on the reloaded combined SparseImageServer training image
            def featCalc = ImageOps.buildImageDataOp(
                ColorTransforms.createChannelExtractor(0),
                ColorTransforms.createChannelExtractor(1),
                ColorTransforms.createChannelExtractor(2)
            )
            def sparseTrainer = new PixelClassifierTraining(featCalc)
            sparseTrainer.setResolution(reloadedSparseServer.getPixelCalibration())
            def tdWrap = sparseTrainer.createTrainingData(trainImageData)
            check(tdWrap != null, "Sparse training image createTrainingData returned null")
            def tdRaw = tdWrap.getTrainData()
            def sparseModel = OpenCVClassifiers.createStatModel(RTrees.class)
            def tdFmt = sparseModel.createTrainData(tdRaw.getTrainSamples(), tdRaw.getTrainResponses(), null, false)
            sparseModel.train(tdFmt)
            tdFmt.close()
            tdRaw.close()

            Map<Integer, PathClass> invMap = new TreeMap<>()
            tdWrap.getLabelMap().each { k, v -> invMap.put(v, k) }
            def sparseMeta = new PixelClassifierMetadata.Builder()
                .inputResolution(reloadedSparseServer.getPixelCalibration())
                .inputShape(128, 128)
                .setChannelType(ChannelType.CLASSIFICATION)
                .outputChannels(ServerTools.classificationLabelsToChannels(invMap, true))
                .build()
            def sparseClassifier = PixelClassifiers.createClassifier(sparseModel, featCalc, sparseMeta, true)

            // Predict on slide 2 (inverted layout: left=Stroma, right=Tumor)
            def req2 = RegionRequest.createInstance(server2.getPath(), 1.0, 0, 0, 128, 128)
            BufferedImage pred2 = sparseClassifier.applyClassification(imageData2, req2)
            int tLbl = tdWrap.getLabelMap().get(tumorClass)
            int sLbl = tdWrap.getLabelMap().get(stromaClass)
            int ok2 = 0
            for (int y = 0; y < 128; y++) {
                for (int x = 0; x < 128; x++) {
                    int exp = (x >= 64) ? tLbl : sLbl
                    if (pred2.getRaster().getSample(x, y, 0) == exp) ok2++
                }
            }
            double acc2 = 100.0 * ok2 / (128 * 128)
            println "  SparseImageServer-trained classifier accuracy on inverted slide 2: ${String.format('%.2f', acc2)}%"
            check(acc2 >= 99.0, "Sparse-trained classifier expected >=99% accuracy on slide 2, got ${acc2}%")
        } finally {
            trainImageData.close()
        }
    }

    // -----------------------------------------------------------------------
    // 12. Save cells + ImageData into Project Entry and verify reload for CLI -p pass
    // -----------------------------------------------------------------------
    runSection("12. Project entry ImageData save/reload with cells & classifications") {
        // Put the 600 synthetic cells back onto slide 1 & save entry so project is ready for batch CLI verification
        imageData.getHierarchy().clearAll()
        imageData.getHierarchy().addObjects(allCells)
        QP.setBatchProjectAndImage(project, imageData)
        QP.resetDetectionClassifications()
        QP.runObjectClassifier("smoke_composite")

        def entry1 = project.getImageList().find { it.getImageName() == "synthetic_slide_1.png" }
        check(entry1 != null, "Could not locate synthetic_slide_1.png in project")
        entry1.saveImageData(imageData)
        project.syncChanges()

        // Reload ImageData from project entry and verify classifications + measurements survived
        def reloadedData = entry1.readImageData()
        try {
            def reloadedCells = reloadedData.getHierarchy().getCellObjects()
            check(reloadedCells.size() == 600, "Reloaded entry1 expected 600 cells, got " + reloadedCells.size())
            println "  Reloaded entry1 measurement list type: " + reloadedCells.iterator().next().getMeasurementList().getClass().getName()
            int nC0 = reloadedCells.count { it.getPathClass() == PathClass.fromString("Class0") }
            int nC1 = reloadedCells.count { it.getPathClass() == PathClass.fromString("MarkerA: Class1") }
            int nC2 = reloadedCells.count { it.getPathClass() == PathClass.fromString("MarkerA: MarkerB: Class2") }
            check(nC0 == 200 && nC1 == 200 && nC2 == 200,
                "Reloaded entry1 cell class counts mismatch: ${nC0}/${nC1}/${nC2}")
        } finally {
            reloadedData.close()
        }
    }

    println ""
    println "ALL ${passedSections} CLASSIFICATION PARITY SMOKE SECTIONS PASSED:"
    sectionLog.each { println "  - ${it}" }
    println "Project path: ${project.getPath()}"
} finally {
    QP.resetBatchProjectAndImage()
    if (server1 != null) try { server1.close() } catch (Exception ignored) {}
    if (server2 != null) try { server2.close() } catch (Exception ignored) {}
}
