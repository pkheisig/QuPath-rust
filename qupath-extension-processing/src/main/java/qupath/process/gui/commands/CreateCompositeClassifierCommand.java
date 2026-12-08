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
import javafx.event.ActionEvent;
import javafx.geometry.Pos;
import javafx.scene.Cursor;
import javafx.scene.Node;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonType;
import javafx.scene.control.Dialog;
import javafx.scene.control.Label;
import javafx.scene.control.TextField;
import javafx.scene.control.Tooltip;
import javafx.scene.layout.BorderPane;
import javafx.scene.layout.GridPane;
import javafx.scene.layout.Priority;
import javafx.stage.Stage;
import org.controlsfx.control.ListSelectionView;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.fx.dialogs.Dialogs;
import qupath.fx.dialogs.FileChoosers;
import qupath.fx.utils.GridPaneUtils;
import qupath.lib.classifiers.object.ObjectClassifier;
import qupath.lib.classifiers.object.ObjectClassifiers;
import qupath.lib.common.GeneralTools;
import qupath.lib.gui.QuPathGUI;
import qupath.lib.gui.tools.GuiTools;
import qupath.lib.images.ImageData;
import qupath.lib.plugins.workflow.DefaultScriptableWorkflowStep;
import qupath.lib.plugins.workflow.WorkflowStep;
import qupath.lib.projects.Project;
import qupath.process.gui.commands.ml.ProjectClassifierBindings;

import java.awt.image.BufferedImage;
import java.io.File;
import java.io.IOException;
import java.util.ArrayList;
import java.util.Collection;
import java.util.Collections;
import java.util.HashSet;
import java.util.LinkedHashSet;
import java.util.List;
import java.util.Set;
import java.util.concurrent.CompletableFuture;
import java.util.concurrent.ExecutionException;
import java.util.concurrent.atomic.AtomicLong;
import java.util.function.Supplier;
import java.util.stream.Collectors;

/**
 * Command to create a composite classifier by merging together two or more other classifiers.
 * 
 * @author Pete Bankhead
 */
public class CreateCompositeClassifierCommand implements Runnable {
	
	private static final Logger logger = LoggerFactory.getLogger(CreateCompositeClassifierCommand.class);
	
	private static String title = "Create composite classifier";
	
	private QuPathGUI qupath;
	
	/**
	 * Constructor.
	 * @param qupath
	 */
	public CreateCompositeClassifierCommand(QuPathGUI qupath) {
		this.qupath = qupath;
	}

	@Override
	public void run() {
		
		ListSelectionView<ClassifierWrapper<BufferedImage>> view = GuiTools.createListSelectionView();
		AtomicLong refreshSeq = new AtomicLong();
		refreshAvailableClassifiersAsync(view, refreshSeq);
		
		String instructions = 
				"Move individual classifiers to the column on the right to be included in the composite classifier.\n" +
				"Note that the order of classifiers in the list determines the order in which they will be applied.";
				
		var labelInstructions = new Label(instructions);
		labelInstructions.setAlignment(Pos.CENTER);
		
		view.setTooltip(new Tooltip("Classifier selection view."));
		
		var paneName = new GridPane();
		var labelName = new Label("Classifier name");
		var tfName = new TextField();
		ProjectClassifierBindings.bindObjectClassifierNameInput(tfName, qupath.projectProperty());
		tfName.setPromptText("Enter composite classifier name");
		labelName.setLabelFor(tfName);
		GridPaneUtils.setMaxWidth(Double.MAX_VALUE, tfName);
		GridPaneUtils.setFillWidth(Boolean.TRUE, tfName);
		GridPaneUtils.setHGrowPriority(Priority.ALWAYS, tfName);
		
		Button btnSave = new Button("Save");
		btnSave.setTooltip(new Tooltip("Save the composite classifier without applying it"));
		
		GridPaneUtils.addGridRow(paneName, 0, 0, "Enter a name for the composite classifier", labelName, tfName, btnSave);
		paneName.setHgap(5.0);
		
		var pane = new BorderPane(view);
		pane.setTop(labelInstructions);
		pane.setBottom(paneName);
		
		var dialog = new Dialog<ButtonType>();
		dialog.initOwner(qupath.getStage());
		dialog.setTitle(title);
		dialog.getDialogPane().setContent(pane);
		dialog.getDialogPane().getButtonTypes().setAll(ButtonType.APPLY, ButtonType.CANCEL);
		Node btnApply = dialog.getDialogPane().lookupButton(ButtonType.APPLY);
		if (btnApply instanceof Button button)
			button.setText("Save & apply");

		btnSave.setOnAction(e -> runSaveAsync(dialog, btnSave, btnApply, view, tfName, false));
		if (btnApply != null) {
			btnApply.addEventFilter(ActionEvent.ACTION, e -> {
				e.consume();
				runSaveAsync(dialog, btnSave, btnApply, view, tfName, true);
			});
		}

		dialog.setOnShown(e -> {
			Scene scene = dialog.getDialogPane().getScene();
			var window = scene == null ? null : scene.getWindow();
			if (window != null) {
				window.focusedProperty().addListener((v, o, n) -> {
					if (n)
						refreshAvailableClassifiersAsync(view, refreshSeq);
				});
			}
		});

		dialog.showAndWait();
	}

	private void runSaveAsync(Dialog<ButtonType> dialog, Button btnSave, Node btnApply,
			ListSelectionView<ClassifierWrapper<BufferedImage>> view, TextField tfName, boolean applyToImage) {
		Project<BufferedImage> project = qupath.getProject();
		ImageData<BufferedImage> imageData = applyToImage ? qupath.getImageData() : null;
		List<ClassifierWrapper<BufferedImage>> wrappers = new ArrayList<>(view.getTargetItems());
		String rawName = tfName.getText();

		if (wrappers.size() < 2) {
			Dialogs.showErrorMessage(title, "At least two different classifiers must be selected to create a composite!");
			return;
		}

		btnSave.setDisable(true);
		if (btnApply != null)
			btnApply.setDisable(true);
		Scene dialogScene = dialog.getDialogPane().getScene();
		Stage mainStage = qupath.getStage();
		Scene mainScene = mainStage == null ? null : mainStage.getScene();
		if (dialogScene != null)
			dialogScene.setCursor(Cursor.WAIT);
		if (mainScene != null)
			mainScene.setCursor(Cursor.WAIT);

		ObjectClassifierLoadCommand.CLASSIFIER_RUN_POOL.execute(() -> {
			boolean succeeded = false;
			try {
				var composite = buildCompositeOffFx(wrappers);
				if (composite == null) {
					Platform.runLater(() -> Dialogs.showErrorMessage(title,
							"At least two different classifiers must be selected to create a composite!"));
					return;
				}

				String name = rawName == null ? null : GeneralTools.stripInvalidFilenameChars(rawName);
				if (project != null && name != null && !name.isBlank()) {
					if (project.getObjectClassifiers().contains(name)) {
						String existingName = name;
						Boolean overwrite = callOnFxThread(() -> Dialogs.showConfirmDialog(
								title, "Overwrite existing classifier called '" + existingName + "'?"));
						if (!Boolean.TRUE.equals(overwrite))
							return;
					}
					logger.info("Saving classifier to project as {}", name);
					project.getObjectClassifiers().put(name, composite);
					ObjectClassifierLoadCommand.invalidateCachedClassifier(project, name);
					String savedProjectName = name;
					Platform.runLater(() -> Dialogs.showInfoNotification(title,
							"Classifier written to project as " + savedProjectName));
				} else {
					String defaultName = name;
					File file = callOnFxThread(() -> FileChoosers.promptToSaveFile(
							title,
							defaultName == null ? null : new File(defaultName),
							FileChoosers.createExtensionFilter("JSON", ".json")));
					if (file == null)
						return;
					logger.info("Writing classifier to {}", file.getAbsolutePath());
					name = file.getAbsolutePath().replaceAll("\\\\", "/");
					ObjectClassifiers.writeClassifier(composite, file.toPath());
					String writtenPath = file.getAbsolutePath();
					Platform.runLater(() -> Dialogs.showInfoNotification(title,
							"Classifier written to " + writtenPath));
				}

				if (applyToImage && imageData != null) {
					final String savedName = name;
					var pathObjects = composite.getCompatibleObjects(imageData);
					String missingWarningText = null;
					boolean noCompatible = pathObjects.isEmpty();
					if (!noCompatible) {
						var missingCounts = composite.getMissingFeatures(imageData, pathObjects);
						if (!missingCounts.isEmpty()) {
							var sb = new StringBuilder("There are missing features!\n");
							int n = pathObjects.size();
							for (var missingEntry : missingCounts.entrySet()) {
								double percent = missingEntry.getValue() * 100.0 / n;
								sb.append("\t").append(missingEntry.getKey()).append(": ")
									.append(missingEntry.getValue()).append(" objects (")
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
					}
					int nClassified = composite.classifyObjects(imageData, pathObjects, true);
					final String finalMissingWarning = missingWarningText;
					Platform.runLater(() -> {
						if (noCompatible) {
							Dialogs.showWarningNotification(title, "No compatible objects found for " + savedName);
						} else if (finalMissingWarning != null) {
							Dialogs.showWarningNotification("Missing features", finalMissingWarning);
						}
						if (nClassified > 0)
							imageData.getHierarchy().fireObjectClassificationsChangedEvent(composite, pathObjects);
						if (savedName != null && !savedName.isBlank()) {
							logger.debug("Adding object classifier '{}' to the workflow", savedName);
							imageData.getHistoryWorkflow().addStep(
									createObjectClassifierStep(Collections.singletonList(savedName)));
						} else {
							logger.warn("Object classifier has no name, so cannot be written to the workflow - sorry...");
						}
					});
				}
				succeeded = true;
			} catch (Exception e) {
				logger.error(e.getMessage(), e);
				Platform.runLater(() -> Dialogs.showErrorMessage(title, e));
			} finally {
				final boolean closeDialog = applyToImage && succeeded;
				Platform.runLater(() -> {
					if (dialogScene != null)
						dialogScene.setCursor(Cursor.DEFAULT);
					if (mainScene != null)
						mainScene.setCursor(Cursor.DEFAULT);
					btnSave.setDisable(false);
					if (btnApply != null)
						btnApply.setDisable(false);
					if (closeDialog && dialog.isShowing()) {
						dialog.setResult(ButtonType.APPLY);
						dialog.close();
					} else if (!applyToImage && dialog.isShowing()) {
						tfName.requestFocus();
						btnSave.requestFocus();
					}
				});
			}
		});
	}

	private static <T> T callOnFxThread(Supplier<T> supplier) {
		if (Platform.isFxApplicationThread())
			return supplier.get();
		CompletableFuture<T> future = new CompletableFuture<>();
		Platform.runLater(() -> {
			try {
				future.complete(supplier.get());
			} catch (Throwable t) {
				future.completeExceptionally(t);
			}
		});
		try {
			return future.get();
		} catch (InterruptedException e) {
			Thread.currentThread().interrupt();
			return null;
		} catch (ExecutionException e) {
			Throwable cause = e.getCause();
			if (cause instanceof RuntimeException re)
				throw re;
			throw new RuntimeException(cause);
		}
	}
	
	static WorkflowStep createObjectClassifierStep(List<String> classifierNames) {
		String names = classifierNames.stream().map(n -> "\"" + n + "\"").collect(Collectors.joining(", "));
		return new DefaultScriptableWorkflowStep("Run object classifier",
						"runObjectClassifier(" + names + ")"
						);
	}

	private static ObjectClassifier<BufferedImage> buildCompositeOffFx(Collection<ClassifierWrapper<BufferedImage>> wrappers) throws IOException {
		var classifiers = new LinkedHashSet<ObjectClassifier<BufferedImage>>();
		for (var wrapper : wrappers) {
			var classifier = wrapper.getClassifier();
			if (classifier != null)
				classifiers.add(classifier);
		}
		if (classifiers.size() < 2)
			return null;
		return ObjectClassifiers.createCompositeClassifier(classifiers);
	}
	
	/**
	 * Ensure we have all classifiers for the current project represented asynchronously without blocking the FX thread,
	 * preserving existing target/source selection.
	 * @param view
	 * @param refreshSeq
	 */
	private void refreshAvailableClassifiersAsync(ListSelectionView<ClassifierWrapper<BufferedImage>> view, AtomicLong refreshSeq) {
		var project = qupath.getProject();
		long seq = refreshSeq.incrementAndGet();
		if (project == null)
			return;
		ObjectClassifierLoadCommand.CLASSIFIER_IO_POOL.execute(() -> {
			if (seq != refreshSeq.get())
				return;
			try {
				var names = new ArrayList<>(project.getObjectClassifiers().getNames());
				Set<String> nameSet = new HashSet<>(names);
				Platform.runLater(() -> {
					if (seq != refreshSeq.get())
						return;
					var source = view.getSourceItems();
					var target = view.getTargetItems();
					source.removeIf(w -> w instanceof ProjectClassifierWrapper<?> pw
							&& project.equals(pw.project)
							&& !nameSet.contains(pw.name));
					for (String name : names) {
						var wrapper = new ProjectClassifierWrapper<>(project, name);
						if (!source.contains(wrapper) && !target.contains(wrapper))
							source.add(wrapper);
					}
				});
			} catch (IOException e) {
				logger.error(e.getMessage(), e);
				Platform.runLater(() -> {
					if (seq == refreshSeq.get())
						Dialogs.showErrorNotification(title, e);
				});
			}
		});
	}
	
	
	static interface ClassifierWrapper<T> {
		
		public ObjectClassifier<T> getClassifier() throws IOException ;
		
	}
	
	static class ProjectClassifierWrapper<T> implements ClassifierWrapper<T> {
		
		private Project<T> project;
		private String name;
		
		public ProjectClassifierWrapper(Project<T> project, String name) {
			this.project = project;
			this.name = name;
		}
		
		@Override
		public ObjectClassifier<T> getClassifier() throws IOException {
			if (project != null) {
				var cached = ObjectClassifierLoadCommand.loadProjectClassifierCached(project, name);
				if (cached != null)
					return cached;
			}
			return project.getObjectClassifiers().get(name);
		}
		
		@Override
		public String toString() {
			return name;
		}

		@Override
		public int hashCode() {
			final int prime = 31;
			int result = 1;
			result = prime * result + ((name == null) ? 0 : name.hashCode());
			result = prime * result + ((project == null) ? 0 : project.hashCode());
			return result;
		}

		@Override
		public boolean equals(Object obj) {
			if (this == obj)
				return true;
			if (obj == null)
				return false;
			if (getClass() != obj.getClass())
				return false;
			ProjectClassifierWrapper other = (ProjectClassifierWrapper) obj;
			if (name == null) {
				if (other.name != null)
					return false;
			} else if (!name.equals(other.name))
				return false;
			if (project == null) {
				if (other.project != null)
					return false;
			} else if (!project.equals(other.project))
				return false;
			return true;
		}
		
	}
	

}