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
import javafx.beans.property.BooleanProperty;
import javafx.beans.property.SimpleBooleanProperty;
import javafx.collections.ObservableList;
import javafx.geometry.Insets;
import javafx.geometry.Pos;
import javafx.scene.Cursor;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonType;
import javafx.scene.control.ContextMenu;
import javafx.scene.control.Label;
import javafx.scene.control.ListView;
import javafx.scene.control.MenuItem;
import javafx.scene.control.SelectionMode;
import javafx.scene.input.Dragboard;
import javafx.scene.input.TransferMode;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.Priority;
import javafx.scene.text.TextAlignment;
import javafx.stage.Stage;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.fx.dialogs.Dialogs;
import qupath.fx.dialogs.FileChoosers;
import qupath.fx.utils.FXUtils;
import qupath.fx.utils.GridPaneUtils;
import qupath.lib.classifiers.object.ObjectClassifier;
import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.common.GeneralTools;
import qupath.lib.common.ThreadTools;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.commands.UpdateUrisCommand;
import qupath.lib.images.ImageData;
import qupath.lib.io.GsonTools;
import qupath.lib.io.UriResource;
import qupath.lib.io.UriUpdater;
import qupath.lib.plugins.workflow.DefaultScriptableWorkflowStep;
import qupath.lib.plugins.workflow.WorkflowStep;
import qupath.lib.projects.Project;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.nio.file.Files;
import java.nio.file.Path;
import java.nio.file.attribute.BasicFileAttributes;
import java.util.ArrayList;
import java.util.Arrays;
import java.util.Collections;
import java.util.HashMap;
import java.util.Iterator;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Map;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Collectors;
/**
 * Command to apply a pre-trained object classifier to an image.
 * 
 * @author Pete Bankhead
 *
 */
public final class ObjectClassifierLoadCommand implements Runnable {
	
	private static final Logger logger = LoggerFactory.getLogger(ObjectClassifierLoadCommand.class);

	static final ExecutorService CLASSIFIER_IO_POOL = Executors.newSingleThreadExecutor(
			ThreadTools.createThreadFactory("classifier-io-", true));

	static final ExecutorService CLASSIFIER_RUN_POOL = Executors.newSingleThreadExecutor(
			ThreadTools.createThreadFactory("classifier-run-", true));

	private static final int MAX_CACHED_CLASSIFIERS = 16;

	private record ClassifierCacheKey(String projectBasePath, String name, long fileSize, long fileMtime) {}

	private static final Map<ClassifierCacheKey, ObjectClassifier<?>> PARSED_CLASSIFIER_CACHE =
			new LinkedHashMap<>(32, 0.75f, true) {
				@Override
				protected boolean removeEldestEntry(Map.Entry<ClassifierCacheKey, ObjectClassifier<?>> eldest) {
					return size() > MAX_CACHED_CLASSIFIERS;
				}
			};

	private final String title = "Object Classifiers";
	
	private QuPathGUI qupath;
	private Project<BufferedImage> project;
	
	private final Map<String, ObjectClassifier<BufferedImage>> cachedClassifiers = new ConcurrentHashMap<>();
	
	
	/**
	 * Will hold external object classifiers (i.e. not from the project directory)
	 */
	private Map<String, ObjectClassifier<BufferedImage>> externalObjectClassifiers;

	private final AtomicLong refreshSeq = new AtomicLong();
	
	/**
	 * Constructor.
	 * @param qupath
	 */
	public ObjectClassifierLoadCommand(QuPathGUI qupath) {
		this.qupath = qupath;
	}

	@Override
	public void run() {
		
		project = qupath.getProject();
		
		var listClassifiers = new ListView<String>();
		
		externalObjectClassifiers = new ConcurrentHashMap<>();
		
		listClassifiers.getSelectionModel().setSelectionMode(SelectionMode.MULTIPLE);
		var labelPlaceholder = new Label("Object classifiers in the\n" + "current project will appear here");
		labelPlaceholder.setAlignment(Pos.CENTER);
		labelPlaceholder.setTextAlignment(TextAlignment.CENTER);
		listClassifiers.setPlaceholder(labelPlaceholder);
		
		refreshNames(listClassifiers);

		
		// Provide an option to remove a classifier
		var popup = new ContextMenu();
		
		var miAdd = new MenuItem("Add classifier");
		miAdd.setOnAction(e -> {
			List<File> files = FileChoosers.promptForMultipleFiles(title,
					FileChoosers.createExtensionFilter("QuPath classifier file", "*.json"));
			if (files == null || files.isEmpty())
				return;

			try {
				addClassifierFiles(files);
				refreshNames(listClassifiers);
			} catch (IOException ex) {
				Dialogs.showErrorMessage(title, ex);
				logger.error(ex.getMessage(), ex);
			}
		});
		
		var miRemove = new MenuItem("Delete selected");
		popup.getItems().setAll(miAdd, miRemove);
		miRemove.disableProperty().bind(listClassifiers.getSelectionModel().selectedItemProperty().isNull());
		listClassifiers.setContextMenu(popup);
		miRemove.setOnAction(e -> {
			var selectedItems = new ArrayList<>(listClassifiers.getSelectionModel().getSelectedItems());
			if (selectedItems.isEmpty() || project == null)
				return;
			try {
				String message = selectedItems.size() == 1 ? "'" + selectedItems.get(0) + "'" : selectedItems.size() + " classifiers";
				if (!Dialogs.showConfirmDialog(title, "Are you sure you want to delete " + message + "?"))
					return;
				for (var selected : selectedItems) {
					if (!project.getObjectClassifiers().getNames().contains(selected)) {
						Dialogs.showErrorMessage(title, "Unable to delete " + selected + " - not found in the current project");
						return;
					}
					project.getObjectClassifiers().remove(selected);
					cachedClassifiers.remove(selected);
					invalidateCachedClassifier(project, selected);
					listClassifiers.getItems().remove(selected);
				}
			} catch (Exception ex) {
				Dialogs.showErrorMessage("Error deleting classifier", ex);
				logger.error(ex.getMessage(), ex);
			}
		});
		
		// Support drag & drop for classifiers
		listClassifiers.setOnDragOver(e -> {
			e.acceptTransferModes(TransferMode.COPY);
			e.consume();
		});
		
		listClassifiers.setOnDragDropped(e -> {
			Dragboard dragboard = e.getDragboard();
			if (dragboard.hasFiles()) {
				logger.trace("File(s) dragged onto classifier listView");
				try {
					var files = dragboard.getFiles()
							.stream()
							.filter(f -> f.isFile() && !f.isHidden())
							.toList();
					
					addClassifierFiles(files);
				} catch (Exception ex) {
					String plural = dragboard.getFiles().size() == 1 ? "" : "s";
					Dialogs.showErrorMessage("Error adding classifier" + plural, ex.getLocalizedMessage());
				}
			}
			refreshNames(listClassifiers);
			e.consume();
		});

		var label = new Label("Choose classifier");
		label.setLabelFor(listClassifiers);
		
		BooleanProperty running = new SimpleBooleanProperty(false);
		var btnApplyClassifier = new Button("Apply classifier");
		btnApplyClassifier.textProperty().bind(Bindings.createStringBinding(() -> {
			if (listClassifiers.getSelectionModel().getSelectedItems().size() > 1)
				return "Apply classifiers sequentially";
			return "Apply classifier";
		}, listClassifiers.getSelectionModel().getSelectedItems()));
		btnApplyClassifier.disableProperty().bind(
				running.or(listClassifiers.getSelectionModel().selectedItemProperty().isNull()));
		
		var pane = new GridPane();
		pane.setPadding(new Insets(10.0));
		pane.setHgap(5);
		pane.setVgap(10);
		int row = 0;
		GridPaneUtils.setFillWidth(Boolean.TRUE, label, listClassifiers, btnApplyClassifier);
		GridPaneUtils.setVGrowPriority(Priority.ALWAYS, listClassifiers);
		GridPaneUtils.setHGrowPriority(Priority.ALWAYS, label, listClassifiers, btnApplyClassifier);
		GridPaneUtils.setMaxWidth(Double.MAX_VALUE, label, listClassifiers, btnApplyClassifier);
		GridPaneUtils.addGridRow(pane, row++, 0, "Choose object classification model to apply to the current image", label);
		GridPaneUtils.addGridRow(pane, row++, 0, "Drag and drop a file here to add a new classifier", listClassifiers);
		GridPaneUtils.addGridRow(pane, row++, 0, "Apply object classification to all open images", btnApplyClassifier);
		
		GridPaneUtils.setMaxWidth(Double.MAX_VALUE, listClassifiers, btnApplyClassifier);
				
		var stage = new Stage();
		FXUtils.addCloseWindowShortcuts(stage);
		stage.setTitle(title);
		stage.setScene(new Scene(pane));
		stage.initOwner(qupath.getStage());
		stage.setWidth(300);
		stage.setHeight(400);
		
		btnApplyClassifier.setOnAction(e -> {
			var imageData = qupath.getImageData();
			if (imageData == null) {
				Dialogs.showErrorMessage(title, "No image open!");
				return;
			}
			runClassifier(imageData, project, externalObjectClassifiers,
					listClassifiers.getSelectionModel().getSelectedItems(), true, stage, running);
		});
		
		stage.focusedProperty().addListener((v, o, n) -> {
			if (n)
				refreshNames(listClassifiers);
		});
		
		stage.show();
		
	}
	
	
	private void addClassifierFiles(List<File> files) throws IOException {
		String plural = files.size() > 1 ? "s" : "";
		ButtonType response = Dialogs.showYesNoCancelDialog("Copy classifier file" + plural, "Copy classifier" + plural + " to the current project?");
		if (response == ButtonType.CANCEL)
			return;
		
		List<File> fails = new ArrayList<>();
		for (var file: files) {
			try {
				if (!GeneralTools.getExtension(file).get().equals(".json"))
					Dialogs.showErrorNotification(String.format("Could not add '%s'", file.getName()), 
							String.format("Classifier files should be JSON files (.json), not %s", GeneralTools.getExtension(file).get()));
				else {
					ObjectClassifier<BufferedImage> classifier;
					try (var json = Files.newBufferedReader(file.toPath())) {
						// TODO: Check if classifier is valid before adding it
						classifier = GsonTools.getInstance().fromJson(json, ObjectClassifier.class);
					}
					
					// Fix duplicate name
					int index = 1;
					String name = GeneralTools.getNameWithoutExtension(file);
					while (project.getObjectClassifiers().contains(name) || externalObjectClassifiers.containsKey(name))
						name = GeneralTools.getNameWithoutExtension(file) + " (" + index++ + ")";
					
					if (response == ButtonType.YES) {
						project.getObjectClassifiers().put(name, classifier);
						invalidateCachedClassifier(project, name);
					} else
						externalObjectClassifiers.put(name, classifier);
				}				
			}  catch (IOException ex) {
				Dialogs.showErrorNotification(String.format("Could not add %s", file.getName()), ex.getLocalizedMessage());
				fails.add(file);
			}
		}
		
		if (!fails.isEmpty()) {
			String failedClassifiers = fails.stream().map(e -> "- " + e.getName()).collect(Collectors.joining(System.lineSeparator()));
			String pluralize = fails.size() == 1 ? "" : "s";
			Dialogs.showErrorMessage("Error adding classifier" + pluralize, String.format("Could not add the following classifier%s:%s%s", 
					pluralize,
					System.lineSeparator(), 
					failedClassifiers)
			);
		}
		
		int nSuccess = files.size() - fails.size();
		String plural2 = nSuccess > 1 ? "s" : "";
		if (nSuccess > 0)
			Dialogs.showInfoNotification("Classifier" + plural2 + " added successfully", String.format("%d classifier" + plural2 + " added", nSuccess));
	}

	/**
	 * Refresh names from the current project asynchronously without blocking the FX thread,
	 * preserving the current selection.
	 * @param listClassifiers list view to update
	 */
	private void refreshNames(ListView<String> listClassifiers) {
		var currentProject = this.project;
		long seq = refreshSeq.incrementAndGet();
		if (currentProject == null) {
			if (Platform.isFxApplicationThread()) {
				listClassifiers.getItems().clear();
			} else {
				Platform.runLater(() -> {
					if (seq == refreshSeq.get())
						listClassifiers.getItems().clear();
				});
			}
			return;
		}
		
		CLASSIFIER_IO_POOL.execute(() -> {
			if (seq != refreshSeq.get())
				return;
			try {
				List<String> names = new ArrayList<>(currentProject.getObjectClassifiers().getNames());
				if (externalObjectClassifiers != null)
					names.addAll(externalObjectClassifiers.keySet());
				Platform.runLater(() -> {
					if (seq != refreshSeq.get())
						return;
					ObservableList<String> availableClassifiers = listClassifiers.getItems();
					if (availableClassifiers.equals(names))
						return;
					var sm = listClassifiers.getSelectionModel();
					var selected = new ArrayList<>(sm.getSelectedItems());
					availableClassifiers.setAll(names);
					if (!selected.isEmpty()) {
						sm.clearSelection();
						for (String item : selected) {
							int idx = availableClassifiers.indexOf(item);
							if (idx >= 0)
								sm.select(idx);
						}
					}
				});
			} catch (IOException e) {
				logger.error("Error refreshing classifier names", e);
				Platform.runLater(() -> {
					if (seq == refreshSeq.get())
						Dialogs.showErrorMessage(title, e.getLocalizedMessage());
				});
			}
		});
	}
	
	
	/**
	 * Run a classifier (or composite classifier), and optionally log the fact that it was run in the workflow.
	 * 
	 * @param imageData
	 * @param project
	 * @param externalClassifiers
	 * @param selectedClassifiersNames
	 * @param logWorkflow
	 */
	private void runClassifier(ImageData<BufferedImage> imageData, Project<BufferedImage> project, Map<String, ObjectClassifier<BufferedImage>> externalClassifiers, List<String> selectedClassifiersNames, boolean logWorkflow) {
		runClassifier(imageData, project, externalClassifiers, selectedClassifiersNames, logWorkflow, null, null);
	}

	private void runClassifier(ImageData<BufferedImage> imageData, Project<BufferedImage> project,
			Map<String, ObjectClassifier<BufferedImage>> externalClassifiers,
			List<String> selectedClassifiersNames, boolean logWorkflow,
			Stage stage, BooleanProperty runningProperty) {
		if (selectedClassifiersNames == null || selectedClassifiersNames.isEmpty())
			return;

		if (!Platform.isFxApplicationThread()) {
			runClassifierSync(imageData, project, externalClassifiers, selectedClassifiersNames, logWorkflow);
			return;
		}

		// Snapshot live JavaFX collections before handing off to background worker
		List<String> selectedNames = new ArrayList<>(selectedClassifiersNames);
		Map<String, ObjectClassifier<BufferedImage>> externalSnapshot = externalClassifiers == null
				? Collections.emptyMap()
				: new HashMap<>(externalClassifiers);

		if (runningProperty != null)
			runningProperty.set(true);
		Scene dialogScene = stage == null ? null : stage.getScene();
		Stage mainStage = qupath == null ? null : qupath.getStage();
		Scene mainScene = mainStage == null ? null : mainStage.getScene();
		if (dialogScene != null)
			dialogScene.setCursor(Cursor.WAIT);
		if (mainScene != null)
			mainScene.setCursor(Cursor.WAIT);

		CLASSIFIER_RUN_POOL.execute(() -> {
			try {
				ObjectClassifier<BufferedImage> classifier;
				try {
					classifier = getClassifier(project, externalSnapshot, selectedNames, true);
				} catch (IOException ex) {
					logger.error(ex.getMessage(), ex);
					Platform.runLater(() -> Dialogs.showErrorMessage("Object classifier", ex));
					return;
				}
				if (classifier == null) {
					logger.info("Classifier is null for {}", selectedNames);
					return;
				}

				logger.info("Running classifier: {}", selectedNames);
				var pathObjects = classifier.getCompatibleObjects(imageData);
				if (pathObjects.isEmpty()) {
					Platform.runLater(() -> Dialogs.showWarningNotification(title, "No compatible objects found for " + selectedNames));
					return;
				}

				var missingCounts = classifier.getMissingFeatures(imageData, pathObjects);
				String missingWarningText = null;
				if (!missingCounts.isEmpty()) {
					var sb = new StringBuilder("There are missing features!");
					int n = pathObjects.size();
					for (var entry : missingCounts.entrySet()) {
						double percent = entry.getValue() * 100.0 / n;
						sb.append("\t").append(entry.getKey()).append(": ")
							.append(entry.getValue()).append(" objects (")
							.append(GeneralTools.formatNumber(percent, 2)).append("%)")
							.append("\n");
					}
					if (missingCounts.size() == 1)
						missingWarningText = "Missing feature: " + missingCounts.keySet().iterator().next() + "\n\nSee the log for more details.";
					else
						missingWarningText = missingCounts.size() + " missing features!\n\nSee the log for more details.";
					logger.warn(sb.toString());
				} else {
					logger.debug("No missing features found");
				}

				int nClassified = classifier.classifyObjects(imageData, pathObjects, true);
				final String finalMissingWarning = missingWarningText;
				Platform.runLater(() -> {
					if (finalMissingWarning != null)
						Dialogs.showWarningNotification("Missing features", finalMissingWarning);
					if (nClassified > 0) {
						imageData.getHierarchy().fireObjectClassificationsChangedEvent(classifier, pathObjects);
						if (logWorkflow)
							imageData.getHistoryWorkflow().addStep(createObjectClassifierStep(selectedNames));
					} else {
						Dialogs.showWarningNotification(title, "No objects could be classified for " + selectedNames);
					}
				});
			} catch (Exception ex) {
				logger.error("Error running object classifier {}", selectedNames, ex);
				Platform.runLater(() -> Dialogs.showErrorMessage("Object classifier", ex));
			} finally {
				Platform.runLater(() -> {
					if (runningProperty != null)
						runningProperty.set(false);
					if (dialogScene != null)
						dialogScene.setCursor(Cursor.DEFAULT);
					if (mainScene != null)
						mainScene.setCursor(Cursor.DEFAULT);
				});
			}
		});
	}

	private void runClassifierSync(ImageData<BufferedImage> imageData, Project<BufferedImage> project,
			Map<String, ObjectClassifier<BufferedImage>> externalClassifiers,
			List<String> selectedClassifiersNames, boolean logWorkflow) {
		ObjectClassifier<BufferedImage> classifier;
		try {
			classifier = getClassifier(project, externalClassifiers, selectedClassifiersNames, false);
		} catch (IOException ex) {
			Dialogs.showErrorMessage("Object classifier", ex);
			logger.error(ex.getMessage(), ex);
			return;
		}
		if (classifier == null) {
			logger.info("Classifier is null for {}", selectedClassifiersNames);
			return;
		}
		
		// Perform sanity check for missing features
		logger.info("Running classifier: {}", selectedClassifiersNames);
		var pathObjects = classifier.getCompatibleObjects(imageData);
		if (pathObjects.isEmpty()) {
			Dialogs.showWarningNotification(title, "No compatible objects found for " + selectedClassifiersNames);
			return;
		}
		var missingCounts = classifier.getMissingFeatures(imageData, pathObjects);
		if (!missingCounts.isEmpty()) {
			var sb = new StringBuilder("There are missing features!");
			int n = pathObjects.size();
			for (var entry : missingCounts.entrySet()) {
				double percent = entry.getValue() * 100.0/n;
				sb.append("\t").append(entry.getKey()).append(": ")
					.append(entry.getValue()).append(" objects (")
					.append(GeneralTools.formatNumber(percent, 2)).append("%)")
					.append("\n");
			}
			if (missingCounts.size() == 1)
				Dialogs.showWarningNotification("Missing features", "Missing feature: " + missingCounts.keySet().iterator().next() + "\n\nSee the log for more details.");
			else
				Dialogs.showWarningNotification("Missing features", missingCounts.size() + " missing features!\n\nSee the log for more details.");
			logger.warn(sb.toString());
		} else
			logger.debug("No missing features found");
		
		if (classifier.classifyObjects(imageData, pathObjects, true) > 0) {
			imageData.getHierarchy().fireObjectClassificationsChangedEvent(classifier, pathObjects);
			if (logWorkflow)
				imageData.getHistoryWorkflow().addStep(createObjectClassifierStep(selectedClassifiersNames));
		} else {
			Dialogs.showWarningNotification(title, "No objects could be classified for " + selectedClassifiersNames);
		}
	}

	static WorkflowStep createObjectClassifierStep(String... classifierNames) {
		return createObjectClassifierStep(Arrays.asList(classifierNames));
	}
	
	static WorkflowStep createObjectClassifierStep(List<String> classifierNames) {
		String names = classifierNames.stream().map(n -> "\"" + n + "\"").collect(Collectors.joining(", "));
		return new DefaultScriptableWorkflowStep("Run object classifier",
						"runObjectClassifier(" + names + ")"
						);
	}
	
	
	/**
	 * Quietly fix classifier URIs.
	 */
	private static boolean fixQuietly = true;

	private static Path resolveProjectBaseDir(Project<?> project) {
		if (project == null)
			return null;
		Path projectPath = project.getPath();
		if (projectPath == null)
			return null;
		Path fileName = projectPath.getFileName();
		if (fileName != null && fileName.toString().endsWith(".qpproj"))
			return projectPath.getParent();
		return Files.isDirectory(projectPath) ? projectPath : projectPath.getParent();
	}

	private static BasicFileAttributes readRegularFileAttributes(Path file) {
		try {
			BasicFileAttributes attrs = Files.readAttributes(file, BasicFileAttributes.class);
			return attrs.isRegularFile() ? attrs : null;
		} catch (IOException e) {
			return null;
		}
	}

	/**
	 * Load a project object classifier using a bounded in-memory LRU cache keyed by
	 * (projectBasePath, name, fileSize, fileMtime), falling back to
	 * {@link Project#getObjectClassifiers()} if the file path cannot be resolved directly.
	 */
	@SuppressWarnings("unchecked")
	static <T> ObjectClassifier<T> loadProjectClassifierCached(Project<T> project, String name) throws IOException {
		if (project == null || name == null || name.isBlank())
			return null;
		Path baseDir = resolveProjectBaseDir(project);
		if (baseDir != null) {
			Path classifierDir = baseDir.resolve(ObjectClassifier.PROJECT_LOCATION);
			Path file = classifierDir.resolve(name + ".json");
			BasicFileAttributes attrs = readRegularFileAttributes(file);
			if (attrs == null && Files.isDirectory(classifierDir)) {
				String target = name + ".json";
				try (var stream = Files.list(classifierDir)) {
					Path matched = stream
							.filter(p -> p.getFileName() != null
									&& p.getFileName().toString().equalsIgnoreCase(target))
							.findFirst()
							.orElse(null);
					if (matched != null) {
						file = matched;
						attrs = readRegularFileAttributes(file);
					}
				} catch (IOException e) {
					logger.debug("Unable to scan classifier directory {}: {}", classifierDir, e.getMessage());
				}
			}
			if (attrs != null) {
				var key = new ClassifierCacheKey(
						baseDir.toString(),
						name,
						attrs.size(),
						attrs.lastModifiedTime().toMillis());
				synchronized (PARSED_CLASSIFIER_CACHE) {
					ObjectClassifier<?> cached = PARSED_CLASSIFIER_CACHE.get(key);
					if (cached != null) {
						logger.debug("Classifier '{}' read from parsed LRU cache", name);
						return (ObjectClassifier<T>) cached;
					}
				}
				ObjectClassifier<T> loaded = ObjectClassifiers.readClassifier(file);
				if (loaded != null) {
					synchronized (PARSED_CLASSIFIER_CACHE) {
						PARSED_CLASSIFIER_CACHE.put(key, loaded);
					}
					logger.debug("Classifier '{}' read from {} and cached", name, file);
				}
				return loaded;
			}
			if ("qupath.lib.projects.DefaultProject".equals(project.getClass().getName()))
				return null;
		}
		if (project.getObjectClassifiers().contains(name)) {
			var loaded = project.getObjectClassifiers().get(name);
			logger.debug("Classifier {} read from project", name);
			return loaded;
		}
		return null;
	}

	/**
	 * Invalidate cached entries for a given project classifier name (e.g. after overwrite or delete).
	 */
	static void invalidateCachedClassifier(Project<?> project, String name) {
		if (project == null || name == null)
			return;
		Path baseDir = resolveProjectBaseDir(project);
		if (baseDir == null)
			return;
		String baseStr = baseDir.toString();
		synchronized (PARSED_CLASSIFIER_CACHE) {
			Iterator<ClassifierCacheKey> it = PARSED_CLASSIFIER_CACHE.keySet().iterator();
			while (it.hasNext()) {
				ClassifierCacheKey key = it.next();
				if (baseStr.equals(key.projectBasePath()) && name.equalsIgnoreCase(key.name()))
					it.remove();
			}
		}
	}
	
	/**
	 * Load a single or composite classifier. The returned classifier can be fetched from either 
	 * the project directory or from an external source (gathered in {@code externalClassifiers}).
	 * @param project
	 * @param externalClassifiers
	 * @param names
	 * @return
	 * @throws IOException
	 */
	private ObjectClassifier<BufferedImage> getClassifier(Project<BufferedImage> project,
			Map<String, ObjectClassifier<BufferedImage>> externalClassifiers,
			List<String> names, boolean marshalPromptsToFx) throws IOException {
		if (names.isEmpty())
			return null;
				
		List<ObjectClassifier<BufferedImage>> classifiers = new ArrayList<>();
		Map<String, UriResource> uriClassifiers = new LinkedHashMap<>();
		for (var s : names) {
			var classifier = cachedClassifiers.getOrDefault(s, null);
			if (classifier == null) {
				if (project != null) {
					classifier = loadProjectClassifierCached(project, s);
				}
				if (classifier == null && externalClassifiers != null && externalClassifiers.containsKey(s)) {
					classifier = externalClassifiers.get(s);				
					logger.debug("Classifier {} read from external map", s);
				}
				if (classifier == null) {
					logger.error("Classifier '{}' not found!", s);
					return null;
				}
			} else {
				logger.debug("Classifier {} read from cache", s);
			}
			classifiers.add(classifier);
			if (classifier instanceof UriResource) {
				var resource = (UriResource)classifier;
				if (fixQuietly) {
					UriUpdater.fixUris(resource, project);
				}
				uriClassifiers.put(s, (UriResource)classifier);
			}
		}
		
		// Check for classifiers that depend upon URIs that may have moved
		if (!uriClassifiers.isEmpty()) {
			var previousBase = project == null ? null : project.getPreviousURI();
			var currentBase = project == null ? null : project.getURI();
			int nChanged;
			if (!marshalPromptsToFx || Platform.isFxApplicationThread()) {
				nChanged = UpdateUrisCommand.promptToUpdateUris(uriClassifiers.values(), previousBase, currentBase, true);
			} else {
				CompletableFuture<Integer> future = new CompletableFuture<>();
				Platform.runLater(() -> {
					try {
						future.complete(UpdateUrisCommand.promptToUpdateUris(uriClassifiers.values(), previousBase, currentBase, true));
					} catch (Throwable t) {
						future.completeExceptionally(t);
					}
				});
				try {
					nChanged = future.get();
				} catch (InterruptedException ie) {
					Thread.currentThread().interrupt();
					return null;
				} catch (ExecutionException ee) {
					if (ee.getCause() instanceof IOException ioe)
						throw ioe;
					if (ee.getCause() instanceof RuntimeException re)
						throw re;
					throw new IOException(ee.getCause());
				}
			}
			if (nChanged < 0)
				return null;
			if (nChanged > 0) {
				// TODO: Save changes? For now we just cache the changes for the current session
				logger.info("Storing updated classifiers {} in temporary cache", uriClassifiers.keySet());
				for (var entry : uriClassifiers.entrySet())
					cachedClassifiers.put(entry.getKey(), (ObjectClassifier<BufferedImage>)entry.getValue());
			}
		}
		
		if (names.size() == 1)
			return classifiers.get(0);
		return ObjectClassifiers.createCompositeClassifier(classifiers);
	}
	
}