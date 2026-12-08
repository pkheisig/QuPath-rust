/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2018 - 2020 QuPath developers, The University of Edinburgh
 * %%
 * QuPath is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as
 * published by the Free Software Foundation, either version 3 of the
 * License, or (at your option) any later version.
 * 
 * QuPath is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 * 
 * You should have received a copy of the GNU General Public License 
 * along with QuPath.  If not, see <https://www.gnu.org/licenses/>.
 * #L%
 */

package qupath.process.gui.commands;

import javafx.application.Platform;
import javafx.beans.binding.Bindings;
import javafx.beans.property.SimpleStringProperty;
import javafx.beans.property.StringProperty;
import javafx.beans.value.ChangeListener;
import javafx.beans.value.ObservableValue;
import javafx.collections.FXCollections;
import javafx.collections.ObservableList;
import javafx.collections.transformation.FilteredList;
import javafx.geometry.Pos;
import javafx.scene.chart.NumberAxis;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonType;
import javafx.scene.control.CheckBox;
import javafx.scene.control.ComboBox;
import javafx.scene.control.Dialog;
import javafx.scene.control.Label;
import javafx.scene.control.Slider;
import javafx.scene.control.TextField;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.GridPane;
import javafx.stage.Modality;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.fx.dialogs.Dialogs;
import qupath.fx.utils.FXUtils;
import qupath.fx.utils.GridPaneUtils;
import qupath.lib.analysis.stats.Histogram;
import qupath.lib.classifiers.object.ObjectClassifier;
import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.classifiers.object.ObjectClassifiers.ClassifyByMeasurementBuilder;
import qupath.lib.common.ColorTools;
import qupath.lib.common.GeneralTools;
import qupath.lib.common.ThreadTools;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.charts.ChartThresholdPane;
import qupath.lib.gui.charts.HistogramChart;
import qupath.lib.gui.tools.GuiTools;
import qupath.lib.gui.viewer.QuPathViewer;
import qupath.lib.images.ImageData;
import qupath.lib.measurements.MeasurementList;
import qupath.lib.objects.PathCellObject;
import qupath.lib.objects.PathDetectionObject;
import qupath.lib.objects.PathObject;
import qupath.lib.objects.PathObjectFilter;
import qupath.lib.objects.PathObjectTools;
import qupath.lib.objects.PathTileObject;
import qupath.lib.objects.classes.PathClass;
import qupath.lib.objects.hierarchy.PathObjectHierarchy;
import qupath.process.gui.commands.ml.ProjectClassifierBindings;

import java.awt.image.BufferedImage;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashMap;
import java.util.IdentityHashMap;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.RandomAccess;
import java.util.Set;
import java.util.WeakHashMap;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Predicate;
import java.util.stream.IntStream;

/**
 * Command to (sub)classify objects based on a single measurement.
 * 
 * @author Pete Bankhead
 */
public class SingleMeasurementClassificationCommand implements Runnable {
	
	private static final Logger logger = LoggerFactory.getLogger(SingleMeasurementClassificationCommand.class);
	
	private static String title = "Single measurement classifier";
	
	private QuPathGUI qupath;
	
	private Map<QuPathViewer, SingleMeasurementPane> paneMap = new WeakHashMap<>();
	
	/**
	 * Constructor.
	 * @param qupath
	 */
	public SingleMeasurementClassificationCommand(QuPathGUI qupath) {
		this.qupath = qupath;
	}

	@Override
	public void run() {
		var viewer = qupath.getViewer();
		var pane = paneMap.get(viewer);
		if (pane == null) {
			pane = new SingleMeasurementPane(qupath, viewer);
			paneMap.put(viewer, pane);
		}
		if (pane.dialog != null) {
			pane.dialog.getDialogPane().requestFocus();
		} else {
			pane.show();
		}
	}
	
	
	
	static class SingleMeasurementPane implements ChangeListener<ImageData<BufferedImage>> {
		
		private QuPathGUI qupath;
		private QuPathViewer viewer;
		
		private GridPane pane;

		private Predicate<String> ALWAYS_TRUE = m -> true;
		private String NO_CHANNEL_FILTER = "No filter (allow all channels)";
		private ComboBox<String> comboChannels = new ComboBox<>();

		private ComboBox<PathObjectFilter> comboFilter = new ComboBox<>();
		
		/**
		 * Map storing previous threshold values used for specific measurements.
		 */
		private Map<String, Double> previousThresholds = new HashMap<>();
		
		private ObservableList<String> measurements = FXCollections.observableArrayList();
		private FilteredList<String> measurementsFiltered = measurements.filtered(ALWAYS_TRUE);
		
		private ComboBox<String> comboMeasurements = new ComboBox<>(measurementsFiltered);
		
		private Slider sliderThreshold = new Slider();
		private ComboBox<PathClass> comboAbove;
		private ComboBox<PathClass> comboBelow;
		
		private CheckBox cbLivePreview = new CheckBox("Live preview");
		
		private HistogramChart histogramPane = new HistogramChart();
		
		private static final ExecutorService STATS_POOL = Executors.newSingleThreadExecutor(
				ThreadTools.createThreadFactory("single-measurement-stats-", true));

		private final AtomicLong optionsSeq = new AtomicLong();
		private final AtomicLong histogramSeq = new AtomicLong();

		private boolean updatingMeasurements = false;
		private boolean updatingSlider = false;

		private volatile ClassificationRequest<BufferedImage> nextRequest;
		
		private TextField tfSaveName = new TextField();
		
		private Dialog<ButtonType> dialog;
		
		private StringProperty titleProperty = new SimpleStringProperty(title);
		
		private ExecutorService pool;
		
		SingleMeasurementPane(QuPathGUI qupath, QuPathViewer viewer) {
			this.qupath = qupath;
			this.viewer = viewer;
			
			// Object selection filter
			this.comboFilter.getItems().setAll(
					PathObjectFilter.DETECTIONS_ALL,
					PathObjectFilter.DETECTIONS,
					PathObjectFilter.CELLS,
					PathObjectFilter.TILES
					);
			comboFilter.getSelectionModel().select(PathObjectFilter.DETECTIONS_ALL);
			
			// Set up text fields
			var tf = new TextField();
			tf.setPrefColumnCount(6);
			FXUtils.bindSliderAndTextField(sliderThreshold, tf, true);
			GuiTools.installRangePrompt(sliderThreshold);
			
			// Initialize pane
			pane = new GridPane();
			pane.setHgap(5.0);
			pane.setVgap(5.0);

			comboAbove = new ComboBox<>(qupath.getAvailablePathClasses());
			comboBelow = new ComboBox<>(qupath.getAvailablePathClasses());
			
			int row = 0;
			
			var labelFilter = new Label("Object filter");
			GridPaneUtils.addGridRow(pane, row++, 0, "Select objects to classify", labelFilter, comboFilter, comboFilter);

			var labelChannels = new Label("Channel filter");
			GridPaneUtils.addGridRow(pane, row++, 0, "Optionally filter measurement lists & classifications by channel name", labelChannels, comboChannels, comboChannels);

			var labelMeasurements = new Label("Measurement");
			GridPaneUtils.addGridRow(pane, row++, 0, "Select measurement to threshold", labelMeasurements, comboMeasurements, comboMeasurements);
			
			var labelThreshold = new Label("Threshold");
			GridPaneUtils.addGridRow(pane, row++, 0, "Select threshold value", labelThreshold, sliderThreshold, tf);

			var labelAbove = new Label("Above threshold");
			GridPaneUtils.addGridRow(pane, row++, 0, "Specify the classification for objects above (or equal to) the threshold", labelAbove, comboAbove, comboAbove);

			var labelBelow = new Label("Below threshold");
			GridPaneUtils.addGridRow(pane, row++, 0, "Specify the classification for objects below the threshold", labelBelow, comboBelow, comboBelow);

			GridPaneUtils.addGridRow(pane, row++, 0, "Turn on/off live preview while changing settings", cbLivePreview, cbLivePreview, cbLivePreview);

			var btnSave = new Button("Save");
			btnSave.setOnAction(e -> {
				tryToSave();
				tfSaveName.requestFocus();
				btnSave.requestFocus();
			});
			var labelSave = new Label("Classifier name");
			tfSaveName.setMaxWidth(Double.MAX_VALUE);
			tfSaveName.setPromptText("Enter object classifier name");
			ProjectClassifierBindings.bindObjectClassifierNameInput(tfSaveName, qupath.projectProperty());
			btnSave.setMaxWidth(Double.MAX_VALUE);
			btnSave.disableProperty().bind(comboMeasurements.valueProperty().isNull().or(tfSaveName.textProperty().isEmpty()));
			GridPaneUtils.addGridRow(pane, row++, 0, "Specify name of the classifier - this will be used to save to "
					+ "save the classifier in the current project, so it may be used for scripting later", labelSave, tfSaveName, btnSave);
			
			var chartPane = new ChartThresholdPane(histogramPane);
			chartPane.setIsInteractive(true);
			chartPane.addThreshold(sliderThreshold.valueProperty());
			
			histogramPane.getYAxis().setTickLabelsVisible(false);
			histogramPane.setAnimated(false);
			
			GridPaneUtils.setToExpandGridPaneHeight(chartPane);
			GridPaneUtils.setToExpandGridPaneWidth(chartPane);
			GridPaneUtils.setToExpandGridPaneWidth(comboFilter, comboChannels, comboMeasurements, sliderThreshold,
					comboAbove, comboBelow, tfSaveName, cbLivePreview);
			
			chartPane.setPrefSize(200, 80);


			pane.add(
					addLogHistogramCheckbox(chartPane, histogramPane),
					pane.getColumnCount(), 0, 1, pane.getRowCount()-1);
			
			// Add listeners
			comboChannels.valueProperty().addListener((v, o, n) -> {
				updateChannelFilter();
			});
			comboMeasurements.valueProperty().addListener((v, o, n) -> {
				if (o != null)
					previousThresholds.put(o, getThreshold());
				if (!updatingMeasurements) {
					updateHistogramAndThreshold();
				}
			});
			sliderThreshold.valueProperty().addListener((v, o, n) -> {
				if (!updatingSlider)
					maybePreview();
			});
			comboAbove.valueProperty().addListener((v, o, n) -> maybePreview());
			comboBelow.valueProperty().addListener((v, o, n) -> maybePreview());
			cbLivePreview.selectedProperty().addListener((v, o, n) -> maybePreview());
		}


		/**
		 * Wrap in a BorderPane to add a checkbox for log histograms.
		 * TODO: Find a better place for this method...
		 * @param chartPane
		 * @param histogramPane
		 * @return
		 */
		static BorderPane addLogHistogramCheckbox(ChartThresholdPane chartPane, HistogramChart histogramPane) {
			// Optionally show a log histogram
			var cbLogHistogram = new CheckBox("Log histogram");
			histogramPane.countsTransformProperty().bind(Bindings.createObjectBinding(() -> {
				if (cbLogHistogram.isSelected())
					return HistogramChart.CountsTransformMode.LOGARITHM;
				else
					return HistogramChart.CountsTransformMode.RAW;
			}, cbLogHistogram.selectedProperty()));
			// We don't have a proper log axis, so we need to try to avoid showing regular ticks since this is
			// misleading (using log spacing would be preferable, but showing no ticks is better than confusing ticks)
			if (histogramPane.getYAxis() instanceof NumberAxis yAxis) {
				yAxis.minorTickCountProperty().bind(Bindings.createIntegerBinding(() -> {
					if (cbLogHistogram.isSelected())
						return 0;
					else
						return 5;
				}, cbLogHistogram.selectedProperty()));
			}
			BorderPane.setAlignment(cbLogHistogram, Pos.CENTER);
			var chartBorderPane = new BorderPane(chartPane);
			chartBorderPane.setBottom(cbLogHistogram);
			return chartBorderPane;
		}
		
		
		void updateChannelFilter() {
			var selected = comboChannels.getSelectionModel().getSelectedItem();
			var selectedMeasurement = comboMeasurements.getValue();
			if (selected == null || selected.isBlank() || NO_CHANNEL_FILTER.equals(selected)) {
				measurementsFiltered.setPredicate(ALWAYS_TRUE);
				// ensure the same value is selected, because combobox may retain selected index with a filtered list
				comboMeasurements.getSelectionModel().select(selectedMeasurement);
			} else {
				var lowerSelected = selected.trim().toLowerCase();
				Predicate<String> predicate = m -> m.toLowerCase().contains(lowerSelected);
				if (measurements.stream().anyMatch(predicate))
					measurementsFiltered.setPredicate(predicate);
				else
					measurementsFiltered.setPredicate(ALWAYS_TRUE);
				// if the filtered list contains the previous measurement, fine. Otherwise, select nothing
				if (comboMeasurements.getItems().contains(selectedMeasurement)) {
					comboMeasurements.getSelectionModel().select(selectedMeasurement);
				} else {
					comboMeasurements.valueProperty().set(null);
				}

				var imageData = getImageData();
				var pathClass = qupath.getAvailablePathClasses().stream()
						.filter(p -> p.toString().toLowerCase().contains(lowerSelected))
						.findFirst().orElse(null);
				if (imageData != null && pathClass != null) {
					comboAbove.getSelectionModel().select(pathClass);
					comboBelow.getSelectionModel().select(null);
				}
			}
		}
		
		
		private final Map<PathObjectHierarchy, Map<PathObject, PathClass>> mapPrevious = new WeakHashMap<>();
		
		/**
		 * Store the classifications for the current hierarchy, so these may be reset if the user cancels.
		 * Invoked lazily right before the first live preview classification so opening the dialog is instant.
		 * @param hierarchy 
		 */
		void storeClassificationMap(PathObjectHierarchy hierarchy) {
			if (hierarchy == null)
				return;
			synchronized (mapPrevious) {
				if (mapPrevious.containsKey(hierarchy))
					return;
			}
			var pathObjects = hierarchy.getFlattenedObjectList(null);
			Map<PathObject, PathClass> snapshot = new HashMap<>((int) (pathObjects.size() / 0.75f) + 1);
			for (var pathObject : pathObjects) {
				snapshot.put(pathObject, pathObject.getPathClass());
			}
			synchronized (mapPrevious) {
				mapPrevious.putIfAbsent(hierarchy, snapshot);
			}
		}
		
		public void show() {
			var imageData = viewer.getImageData();
			if (imageData == null) {
				GuiTools.showNoImageError(title);
				return;
			}
			
			viewer.imageDataProperty().addListener(this);
			
			pool = Executors.newSingleThreadExecutor(ThreadTools.createThreadFactory("single-measurement-classifier", true));
			
			refreshTitle();
			refreshChannels();
			
			dialog = new Dialog<>();
			dialog.initOwner(qupath.getStage());
			dialog.titleProperty().bind(titleProperty);
			dialog.getDialogPane().setContent(pane);
			dialog.getDialogPane().getButtonTypes().setAll(ButtonType.APPLY, ButtonType.CANCEL);
			dialog.initModality(Modality.NONE);
			
			dialog.getDialogPane().focusedProperty().addListener((v, o, n) -> {
				if (n)
					refreshTitle();
			});
			
			dialog.setOnCloseRequest(e -> {
				var applyClassifier = ButtonType.APPLY.equals(dialog.getResult());
				cleanup(applyClassifier);
			});
			dialog.show();
			refreshMeasurementsAndHistogramAsync();
		}
		
		
		/**
		 * Cleanup after the dialog is closed.
		 * @param applyLastClassifier
		 */
		void cleanup(boolean applyLastClassifier) {
			optionsSeq.incrementAndGet();
			histogramSeq.incrementAndGet();
			if (pool != null) {
				pool.shutdown();
				try {
					pool.awaitTermination(5000L, TimeUnit.SECONDS);
				} catch (InterruptedException e) {
					logger.debug("Exception waiting for classification to complete: " + e.getLocalizedMessage(), e);
				}
			}
			if (applyLastClassifier) {
				// Make sure we ran the last command, then log it in the workflow
				var finalRequest = getUpdatedRequest();
				if (finalRequest != null) {
					String name = null;
					if (tfSaveName.getText() != null && !tfSaveName.getText().isEmpty())
						name = tryToSave();
					if (name == null) {
						Dialogs.showWarningNotification("Object classifier", "Classifier was not saved, so will not appear in the command history");
					}
					final String savedName = name;
					if (Platform.isFxApplicationThread()) {
						ObjectClassifierLoadCommand.CLASSIFIER_RUN_POOL.execute(() -> {
							try {
								var pathObjects = finalRequest.classifier.getCompatibleObjects(finalRequest.imageData);
								finalRequest.classifier.classifyObjects(finalRequest.imageData, pathObjects, true);
								Platform.runLater(() -> {
									finalRequest.imageData.getHierarchy().fireObjectClassificationsChangedEvent(
											finalRequest.classifier, pathObjects);
									if (savedName != null) {
										finalRequest.imageData.getHistoryWorkflow().addStep(
												ObjectClassifierLoadCommand.createObjectClassifierStep(savedName));
									}
								});
							} catch (Exception ex) {
								logger.error("Error applying single measurement classifier", ex);
								Platform.runLater(() -> Dialogs.showErrorMessage(title, ex));
							}
						});
					} else {
						finalRequest.doClassification();
						if (savedName != null) {
							finalRequest.imageData.getHistoryWorkflow().addStep(
									ObjectClassifierLoadCommand.createObjectClassifierStep(savedName));
						}
					}
				}
			} else {
				// Restore classifications if the user cancelled (only populated if live preview ran)
				Map<PathObjectHierarchy, Map<PathObject, PathClass>> snapshot;
				synchronized (mapPrevious) {
					snapshot = new HashMap<>(mapPrevious);
				}
				for (var entry : snapshot.entrySet())
					resetClassifications(entry.getKey(), entry.getValue());
			}
			synchronized (mapPrevious) {
				mapPrevious.clear();
			}
			viewer.imageDataProperty().removeListener(this);
			dialog = null;
		}
		
		
		
		ImageData<BufferedImage> getImageData() {
			return viewer.getImageData();
		}
		
		PathObjectHierarchy getHierarchy() {
			var imageData = getImageData();
			return imageData == null ? null : imageData.getHierarchy();
		}
		
		/**
		 * Get objects for which the classification should be applied (depending upon image and filter).
		 * @return
		 */
		Collection<? extends PathObject> getCurrentObjects() {
			return getMatchingObjects(getHierarchy(), comboFilter.getValue());
		}

		private static List<PathObject> getMatchingObjects(PathObjectHierarchy hierarchy, PathObjectFilter filter) {
			if (hierarchy == null)
				return Collections.emptyList();
			int est = Math.max(16, hierarchy.nObjects() + 1);
			if (filter == PathObjectFilter.DETECTIONS_ALL) {
				List<PathObject> list = new ArrayList<>(est);
				hierarchy.getObjects(list, PathDetectionObject.class);
				return list;
			}
			if (filter == PathObjectFilter.CELLS) {
				List<PathObject> list = new ArrayList<>(est);
				hierarchy.getObjects(list, PathCellObject.class);
				return list;
			}
			if (filter == PathObjectFilter.TILES) {
				List<PathObject> list = new ArrayList<>(est);
				hierarchy.getObjects(list, PathTileObject.class);
				return list;
			}
			var pathObjects = hierarchy.getFlattenedObjectList(new ArrayList<>(est));
			if (filter != null)
				pathObjects.removeIf(filter.negate());
			return pathObjects;
		}
		
		String getSelectedMeasurement() {
			return comboMeasurements.valueProperty().get();
		}
		
		double getThreshold() {
			return sliderThreshold.getValue();
		}
		
		void refreshTitle() {
			var imageData = getImageData();
			var project = qupath.getProject();
			if (imageData == null)
				titleProperty.set(title);
			else {
				String imageName = null;
				if (project != null) {
					var entry = project.getEntry(imageData);
					if (entry != null)
						imageName = entry.getImageName();
				}
				if (imageName == null)
					imageName = imageData.getServerMetadata().getName();
				titleProperty.set(title + " (" + imageName + ")");
			}
		}
		
		/**
		 * Refresh all displayed options to match the current image
		 */
		void refreshOptions() {
			refreshTitle();
			refreshChannels();
			refreshMeasurementsAndHistogramAsync();
		}

		private void refreshMeasurementsAndHistogramAsync() {
			var hierarchy = getHierarchy();
			var filter = comboFilter.getValue();
			var selectedMeasurement = getSelectedMeasurement();
			long seq = optionsSeq.incrementAndGet();
			long histSeq = histogramSeq.incrementAndGet();
			if (hierarchy == null) {
				updatingMeasurements = true;
				try {
					this.measurements.clear();
				} finally {
					updatingMeasurements = false;
				}
				clearHistogramAndSlider();
				return;
			}
			STATS_POOL.execute(() -> {
				if (seq != optionsSeq.get())
					return;
				List<PathObject> pathObjects = getMatchingObjects(hierarchy, filter);
				if (seq != optionsSeq.get())
					return;
				Set<String> available = extractAvailableFeaturesFast(pathObjects);
				if (seq != optionsSeq.get())
					return;
				HistogramStats precomputed = (selectedMeasurement != null && available.contains(selectedMeasurement))
						? computeHistogramParallel(pathObjects, selectedMeasurement, 100)
						: null;
				Platform.runLater(() -> {
					if (seq != optionsSeq.get() || dialog == null)
						return;
					updatingMeasurements = true;
					try {
						String prevSelected = getSelectedMeasurement();
						this.measurements.setAll(available);
						if (prevSelected != null && this.measurements.contains(prevSelected)) {
							comboMeasurements.getSelectionModel().select(prevSelected);
						}
						updateChannelFilter();
					} finally {
						updatingMeasurements = false;
					}
					String currentSelected = getSelectedMeasurement();
					if (currentSelected == null) {
						clearHistogramAndSlider();
					} else if (histSeq == histogramSeq.get()
							&& Objects.equals(currentSelected, selectedMeasurement)
							&& precomputed != null) {
						applyHistogramStats(currentSelected, precomputed);
						maybePreview();
					} else {
						updateHistogramAndThreshold();
					}
				});
			});
		}
		
		void refreshChannels() {
			var list = new ArrayList<String>();
			list.add(NO_CHANNEL_FILTER);
			var imageData = getImageData();
			if (imageData != null) {
				var stains = imageData.getColorDeconvolutionStains();
				if (stains != null) {
					for (int s = 1; s <= 3; s++) {
						var stain = stains.getStain(s);
						if (!stain.isResidual())
							list.add(stain.getName());
					}
				}
				for (var channel : imageData.getServerMetadata().getChannels()) {
					list.add(channel.getName());
				}
			}
			comboChannels.getItems().setAll(list);
			if (comboChannels.getSelectionModel().getSelectedItem() == null)
				comboChannels.getSelectionModel().selectFirst();
		}

		
		void resetClassifications(PathObjectHierarchy hierarchy, Map<PathObject, PathClass> mapPrevious) {
			// Restore classifications if the user cancelled
			var changed = PathObjectTools.restoreClassificationsFromMap(mapPrevious);
			if (hierarchy != null && !changed.isEmpty())
				hierarchy.fireObjectClassificationsChangedEvent(this, changed);
		}

		private void clearHistogramAndSlider() {
			updatingSlider = true;
			try {
				sliderThreshold.setMin(0);
				sliderThreshold.setMax(1);
				sliderThreshold.setValue(0);
			} finally {
				updatingSlider = false;
			}
			histogramPane.getHistogramData().clear();
		}

		private void applyHistogramStats(String measurement, HistogramStats stats) {
			if (stats == null || stats.count() == 0 || stats.histogram() == null) {
				clearHistogramAndSlider();
				return;
			}
			histogramPane.getHistogramData().setAll(
					HistogramChart.createHistogramData(stats.histogram(), ColorTools.packARGB(100, 200, 20, 20)));
			double value = previousThresholds.getOrDefault(measurement, stats.mean());
			updatingSlider = true;
			try {
				if (stats.min() > sliderThreshold.getMax()) {
					sliderThreshold.setMax(stats.max());
					sliderThreshold.setMin(stats.min());
				} else {
					sliderThreshold.setMin(stats.min());
					sliderThreshold.setMax(stats.max());
				}
				sliderThreshold.setValue(value);
			} finally {
				updatingSlider = false;
			}
		}
		
		void updateHistogramAndThreshold() {
			var measurement = getSelectedMeasurement();
			var hierarchy = getHierarchy();
			var filter = comboFilter.getValue();
			long seq = histogramSeq.incrementAndGet();
			if (measurement == null || hierarchy == null) {
				clearHistogramAndSlider();
				return;
			}
			if (Platform.isFxApplicationThread()) {
				STATS_POOL.execute(() -> {
					if (seq != histogramSeq.get())
						return;
					List<PathObject> pathObjects = getMatchingObjects(hierarchy, filter);
					if (seq != histogramSeq.get())
						return;
					HistogramStats stats = computeHistogramParallel(pathObjects, measurement, 100);
					Platform.runLater(() -> {
						if (seq != histogramSeq.get())
							return;
						applyHistogramStats(measurement, stats);
						maybePreview();
					});
				});
			} else {
				List<PathObject> pathObjects = getMatchingObjects(hierarchy, filter);
				HistogramStats stats = computeHistogramParallel(pathObjects, measurement, 100);
				applyHistogramStats(measurement, stats);
			}
		}

		record HistogramStats(Histogram histogram, double min, double max, double mean, long count) {}

		private static final class Pass1ChunkStats {
			double min = Double.POSITIVE_INFINITY;
			double max = Double.NEGATIVE_INFINITY;
			double sum = 0.0;
			long count = 0L;
			boolean isInteger = true;
		}

		/**
		 * Compute min, max, mean, count, and a precomputed histogram in parallel using O(1) schema-indexed
		 * lookups with zero intermediate value-array or DescriptiveStatistics allocations.
		 */
		static HistogramStats computeHistogramParallel(Collection<? extends PathObject> pathObjects, String measurement, int nBins) {
			if (measurement == null || pathObjects == null || pathObjects.isEmpty() || nBins <= 0)
				return null;
			List<? extends PathObject> objects = (pathObjects instanceof List<?> && pathObjects instanceof RandomAccess)
					? (List<? extends PathObject>) pathObjects
					: new ArrayList<>(pathObjects);
			int n = objects.size();
			int nChunks = n < 4096
					? 1
					: Math.min(Math.max(1, ThreadTools.getParallelism() * 2), (n + 4095) / 4096);
			int chunkSize = (n + nChunks - 1) / nChunks;

			Pass1ChunkStats[] pass1 = new Pass1ChunkStats[nChunks];
			IntStream pass1Stream = IntStream.range(0, nChunks);
			if (nChunks > 1)
				pass1Stream = pass1Stream.parallel();
			pass1Stream.forEach(c -> {
				int start = c * chunkSize;
				int end = Math.min(n, start + chunkSize);
				if (start >= end)
					return;
				Pass1ChunkStats s = new Pass1ChunkStats();
				Object lastSchema = null;
				int lastColIdx = -1;
				for (int i = start; i < end; i++) {
					PathObject p = objects.get(i);
					if (!p.hasMeasurements())
						continue;
					MeasurementList ml = p.getMeasurementList();
					if (ml == null)
						continue;
					double v;
					Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
					if (schema != null) {
						if (schema != lastSchema) {
							lastSchema = schema;
							lastColIdx = ObjectClassifiers.resolveExactIndexInSchema(schema, measurement);
						}
						if (lastColIdx < 0)
							continue;
						v = ObjectClassifiers.getMeasurementByResolvedIndex(ml, schema, lastColIdx);
					} else {
						v = ml.get(measurement);
					}
					if (Double.isFinite(v)) {
						if (v < s.min) s.min = v;
						if (v > s.max) s.max = v;
						s.sum += v;
						s.count++;
						if (s.isInteger && v != (int) v)
							s.isInteger = false;
					}
				}
				pass1[c] = s;
			});

			double min = Double.POSITIVE_INFINITY;
			double max = Double.NEGATIVE_INFINITY;
			double sum = 0.0;
			long count = 0L;
			boolean isInteger = true;
			for (Pass1ChunkStats s : pass1) {
				if (s == null || s.count == 0L)
					continue;
				if (s.min < min) min = s.min;
				if (s.max > max) max = s.max;
				sum += s.sum;
				count += s.count;
				if (!s.isInteger) isInteger = false;
			}
			if (count == 0L)
				return null;

			double mean = sum / count;
			if (min == max) {
				if (isInteger) {
					long[] counts = new long[]{ count };
					return new HistogramStats(Histogram.createFromPrecomputed(counts, min, min + 1.0, true), min, max, mean, count);
				} else {
					long[] counts = new long[nBins];
					counts[0] = count;
					return new HistogramStats(Histogram.createFromPrecomputed(counts, min, max, false), min, max, mean, count);
				}
			}

			int effectiveBins = nBins;
			double edgeMin = min;
			double edgeMax = max;
			double binWidth = (edgeMax - edgeMin) / effectiveBins;
			if (!Double.isFinite(binWidth)) {
				return new HistogramStats(Histogram.createFromPrecomputed(new long[0], edgeMin, edgeMax, isInteger), min, max, mean, count);
			}
			if (isInteger && binWidth < 1.0) {
				binWidth = 1.0;
				effectiveBins = (int) (edgeMax - edgeMin + 1);
				edgeMax = edgeMin + effectiveBins;
			}

			final int bins = effectiveBins;
			final double minEdge = edgeMin;
			final double maxVal = max;
			final double invBinWidth = 1.0 / binWidth;

			long[][] chunkCounts = new long[nChunks][];
			IntStream pass2Stream = IntStream.range(0, nChunks);
			if (nChunks > 1)
				pass2Stream = pass2Stream.parallel();
			pass2Stream.forEach(c -> {
				int start = c * chunkSize;
				int end = Math.min(n, start + chunkSize);
				if (start >= end)
					return;
				long[] localCounts = new long[bins];
				Object lastSchema = null;
				int lastColIdx = -1;
				for (int i = start; i < end; i++) {
					PathObject p = objects.get(i);
					if (!p.hasMeasurements())
						continue;
					MeasurementList ml = p.getMeasurementList();
					if (ml == null)
						continue;
					double v;
					Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
					if (schema != null) {
						if (schema != lastSchema) {
							lastSchema = schema;
							lastColIdx = ObjectClassifiers.resolveExactIndexInSchema(schema, measurement);
						}
						if (lastColIdx < 0)
							continue;
						v = ObjectClassifiers.getMeasurementByResolvedIndex(ml, schema, lastColIdx);
					} else {
						v = ml.get(measurement);
					}
					if (Double.isFinite(v) && v >= minEdge && v <= maxVal) {
						int bin = (int) ((v - minEdge) * invBinWidth);
						if (bin < 0) bin = 0;
						else if (bin >= bins) bin = bins - 1;
						localCounts[bin]++;
					}
				}
				chunkCounts[c] = localCounts;
			});

			long[] totalCounts = new long[bins];
			for (long[] local : chunkCounts) {
				if (local == null)
					continue;
				for (int b = 0; b < bins; b++) {
					totalCounts[b] += local[b];
				}
			}

			Histogram histogram = Histogram.createFromPrecomputed(totalCounts, edgeMin, edgeMax, isInteger);
			return new HistogramStats(histogram, min, max, mean, count);
		}

		/**
		 * Fast parallel schema-identity-deduplicated extraction of available measurement names.
		 */
		static Set<String> extractAvailableFeaturesFast(List<? extends PathObject> pathObjects) {
			int n = pathObjects == null ? 0 : pathObjects.size();
			if (n == 0)
				return Collections.emptySet();
			if (n < 4096)
				return collectAvailableFeaturesRange(pathObjects, 0, n);

			int nChunks = Math.min(Math.max(1, ThreadTools.getParallelism() * 2), (n + 4095) / 4096);
			int chunkSize = (n + nChunks - 1) / nChunks;
			@SuppressWarnings("unchecked")
			Set<String>[] partials = new Set[nChunks];
			IntStream.range(0, nChunks).parallel().forEach(c -> {
				int start = c * chunkSize;
				int end = Math.min(n, start + chunkSize);
				if (start < end)
					partials[c] = collectAvailableFeaturesRange(pathObjects, start, end);
			});
			Set<String> result = new LinkedHashSet<>();
			for (Set<String> part : partials) {
				if (part != null)
					result.addAll(part);
			}
			return result;
		}

		private static Set<String> collectAvailableFeaturesRange(List<? extends PathObject> pathObjects, int start, int end) {
			Set<String> featureSet = new LinkedHashSet<>();
			Object lastSchema = null;
			List<String> lastNames = null;
			IdentityHashMap<Object, Boolean> seenSchemas = null;
			for (int i = start; i < end; i++) {
				PathObject p = pathObjects.get(i);
				if (!p.hasMeasurements())
					continue;
				MeasurementList ml = p.getMeasurementList();
				if (ml == null)
					continue;
				Object schema = ObjectClassifiers.getFastSchemaIdentity(ml);
				if (schema != null) {
					if (schema == lastSchema)
						continue;
					lastSchema = schema;
					if (seenSchemas == null)
						seenSchemas = new IdentityHashMap<>(4);
					if (seenSchemas.put(schema, Boolean.TRUE) == null)
						featureSet.addAll(ml.getNames());
				} else {
					List<String> list = ml.getNames();
					if (lastNames != list) {
						featureSet.addAll(list);
						lastNames = list;
					}
				}
			}
			return featureSet;
		}
		
		/**
		 * Update measurements according to current image and filter.
		 */
		void updateAvailableMeasurements() {
			var measurements = extractAvailableFeaturesFast(getMatchingObjects(getHierarchy(), comboFilter.getValue()));
			this.measurements.setAll(measurements);
		}
		
		/**
		 * Try to save the classifier & return the name of the saved classifier if successful
		 * @return
		 */
		String tryToSave() {
			var project = qupath.getProject();
			if (project == null) {
				Dialogs.showErrorMessage(title, "You need a project to save this classifier!");
				return null;
			}
			var name = GeneralTools.stripInvalidFilenameChars(tfSaveName.getText());
			if (name.isBlank()) {
				Dialogs.showErrorMessage(title, "Please enter a name for the classifier!");
				return null;
			}
			var classifier = updateClassifier();
			if (classifier == null) {
				Dialogs.showErrorMessage(title, "Not enough information to create a classifier!");
				return null;
			}
			try {
				if (project.getObjectClassifiers().contains(name)) {
					if (!Dialogs.showConfirmDialog(title, "Do you want to overwrite the existing classifier '" + name + "'?"))
						return null;
				}
				project.getObjectClassifiers().put(name, classifier);
				ObjectClassifierLoadCommand.invalidateCachedClassifier(project, name);
				Dialogs.showInfoNotification(title, "Saved classifier as '" + name + "'");
				return name;
			} catch (Exception e) {
				Dialogs.showErrorNotification(title, e);
				logger.error(e.getMessage(), e);
				return null;
			}
		}
		
		/**
		 * Request a preview of the classification update, asynchronously.
		 * This will only have an effect if there is an {@link ExecutorService} ready (and thereby may be suppressed during initialization 
		 * by delaying the creation of the service), and also if 'live preview' is selected.
		 */
		void maybePreview() {
			if (!cbLivePreview.isSelected() || pool == null || pool.isShutdown())
				return;

			nextRequest = getUpdatedRequest();
			pool.execute(() -> processRequest());
		}
				
		ClassificationRequest<BufferedImage> getUpdatedRequest() {
			var imageData = getImageData();
			if (imageData == null) {
				return null;
			}
			var classifier = updateClassifier();
			if (classifier == null)
				return null;
			return new ClassificationRequest<>(imageData, classifier);
		}
		
		ObjectClassifier<BufferedImage> updateClassifier() {
			var filter = comboFilter.getValue();
			var measurement = getSelectedMeasurement();
			var threshold = getThreshold();
			var classAbove = comboAbove.getValue();
			var classBelow = comboBelow.getValue();
			var classEquals = classAbove; // We use >= and if this changes the tooltip must change too!
			
			if (measurement == null || Double.isNaN(threshold))
				return null;
			
			return new ClassifyByMeasurementBuilder<BufferedImage>(measurement)
					.threshold(threshold)
					.filter(filter)
					.above(classAbove)
					.equalTo(classEquals)
					.below(classBelow)
					.build();
		}
		
		synchronized void processRequest() {
			var req = nextRequest;
			if (req == null || req.isComplete())
				return;
			storeClassificationMap(req.imageData.getHierarchy());
			req.doClassification();
		}

		@Override
		public void changed(ObservableValue<? extends ImageData<BufferedImage>> observable,
				ImageData<BufferedImage> oldValue, ImageData<BufferedImage> newValue) {
			refreshOptions();
		}
		
		
	}
	
	
	/**
	 * Encapsulate the requirements for a intensity classification into a single object.
	 * @param <T> 
	 */
	static class ClassificationRequest<T> {
		
		private ImageData<T> imageData;
		private ObjectClassifier<T> classifier;
		
		private boolean isComplete = false;
		
		ClassificationRequest(ImageData<T> imageData, ObjectClassifier<T> classifier) {
			this.imageData = imageData;
			this.classifier = classifier;
		}
		
		public synchronized void doClassification() {
			var pathObjects = classifier.getCompatibleObjects(imageData);
			classifier.classifyObjects(imageData, pathObjects, true);
			if (Platform.isFxApplicationThread()) {
				imageData.getHierarchy().fireObjectClassificationsChangedEvent(classifier, pathObjects);
			} else {
				Platform.runLater(() -> imageData.getHierarchy().fireObjectClassificationsChangedEvent(classifier, pathObjects));
			}
			isComplete = true;
		}
		
		public synchronized boolean isComplete() {
			return isComplete;
		}
		
	}
	

}