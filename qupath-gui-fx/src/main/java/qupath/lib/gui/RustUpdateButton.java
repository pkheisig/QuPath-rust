/*
 * SPDX-License-Identifier: GPL-3.0-or-later
 * Copyright (C) 2026 Paul Heisig — QuPath-Rust (unofficial fork of QuPath v0.7.0)
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

package qupath.lib.gui;

import javafx.animation.Animation;
import javafx.animation.Interpolator;
import javafx.animation.PauseTransition;
import javafx.animation.RotateTransition;
import javafx.application.Platform;
import javafx.beans.value.ChangeListener;
import javafx.beans.value.ObservableValue;
import javafx.css.PseudoClass;
import javafx.geometry.Pos;
import javafx.scene.Group;
import javafx.scene.Node;
import javafx.scene.Scene;
import javafx.scene.control.Button;
import javafx.scene.control.ButtonBar;
import javafx.scene.control.ButtonType;
import javafx.scene.control.ContentDisplay;
import javafx.scene.control.Tooltip;
import javafx.scene.shape.Arc;
import javafx.scene.shape.ArcType;
import javafx.scene.shape.Circle;
import javafx.scene.shape.Rectangle;
import javafx.scene.text.Text;
import javafx.stage.Window;
import javafx.util.Duration;
import org.controlsfx.glyphfont.FontAwesome;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.fx.dialogs.Dialogs;
import qupath.lib.gui.localization.QuPathResources;
import qupath.lib.gui.tools.IconFactory;
import qupath.lib.gui.tools.IconFactory.PathIcons;
import qupath.lib.rust.RustAppUpdater;
import qupath.lib.rust.RustAppUpdater.PreparedUpdate;
import qupath.lib.rust.RustAppUpdater.UpdateCheckResult;

import java.nio.file.Path;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Toolbar button to check for, download and install QuPath-Rust updates.
 */
class RustUpdateButton extends Button {

	private static final Logger logger = LoggerFactory.getLogger(RustUpdateButton.class);

	/**
	 * System property used to show a fixed state, without any network access.
	 */
	private static final String PROP_PREVIEW_STATE = "qupath.rust.uiPreviewState";

	private static final Duration STARTUP_CHECK_DELAY = Duration.seconds(2);

	private enum State {
		IDLE, CHECKING, AVAILABLE, UPDATING;

		private final PseudoClass pseudoClass = PseudoClass.getPseudoClass(name().toLowerCase(Locale.ROOT));
	}

	private final QuPathGUI qupath;

	private final Tooltip tooltip = new Tooltip();
	private final Node iconCheck = IconFactory.createNode(QuPathGUI.TOOLBAR_ICON_SIZE, QuPathGUI.TOOLBAR_ICON_SIZE, PathIcons.REFRESH);
	private final Node iconAvailable = IconFactory.createNode(FontAwesome.Glyph.ARROW_CIRCLE_DOWN);
	private final Arc progressArc = new Arc();
	private final Node iconProgress = createProgressRing(progressArc);
	private final RotateTransition spin = new RotateTransition(Duration.seconds(1), iconCheck);

	private State state;
	private UpdateCheckResult availableUpdate;

	@SuppressWarnings("unused")
	private final ObservableValue<Boolean> windowShowing; // Keep to prevent garbage collection

	RustUpdateButton(QuPathGUI qupath) {
		this.qupath = qupath;
		setId("rustUpdateButton");
		getStyleClass().add("update-button");
		setTooltip(tooltip);
		setOnAction(e -> handleClick());

		spin.setByAngle(360);
		spin.setInterpolator(Interpolator.LINEAR);
		spin.setCycleCount(Animation.INDEFINITE);

		setState(State.IDLE);

		windowShowing = sceneProperty().flatMap(Scene::windowProperty).flatMap(Window::showingProperty);
		windowShowing.addListener(new ChangeListener<>() {
			@Override
			public void changed(ObservableValue<? extends Boolean> v, Boolean o, Boolean n) {
				if (Boolean.TRUE.equals(n)) {
					windowShowing.removeListener(this);
					handleFirstShown();
				}
			}
		});
	}

	private void handleFirstShown() {
		String preview = System.getProperty(PROP_PREVIEW_STATE);
		if (preview != null && !preview.isBlank()) {
			showPreviewState(preview.strip());
			return;
		}
		var delay = new PauseTransition(STARTUP_CHECK_DELAY);
		delay.setOnFinished(e -> checkSilently());
		delay.play();
	}

	private void showPreviewState(String preview) {
		switch (preview) {
			case "available" -> setState(State.AVAILABLE);
			case "downloading" -> {
				setState(State.UPDATING);
				setProgress(0.64);
			}
			case "dialog" -> {
				setState(State.AVAILABLE);
				Platform.runLater(this::promptToUpdate);
			}
			default -> setState(State.IDLE);
		}
	}

	private void handleClick() {
		switch (state) {
			case IDLE -> checkInteractively();
			case AVAILABLE -> promptToUpdate();
			default -> logger.trace("Update already in progress");
		}
	}

	/**
	 * Check without any user-visible effect, unless an update is found while the button is still idle.
	 */
	private void checkSilently() {
		RustAppUpdater.checkForUpdateAsync().whenComplete((result, ex) -> Platform.runLater(() -> {
			if (ex != null)
				logger.debug("Update check failed", ex);
			else if (result.isError())
				logger.debug("Update check failed: {}", result.errorMessage());
			else if (result.updateAvailable() && state == State.IDLE)
				setAvailable(result);
		}));
	}

	private void checkInteractively() {
		setState(State.CHECKING);
		RustAppUpdater.checkForUpdateAsync().whenComplete((result, ex) -> Platform.runLater(() -> {
			if (ex != null) {
				setState(State.IDLE);
				showFailure(ex);
			} else if (result.isError()) {
				setState(State.IDLE);
				showFailure(result.errorMessage());
			} else if (result.updateAvailable()) {
				setAvailable(result);
				promptToUpdate();
			} else {
				setState(State.IDLE);
				Dialogs.showInfoNotification(getString("upToDate"), getString("upToDate.message"));
			}
		}));
	}

	private void setAvailable(UpdateCheckResult result) {
		availableUpdate = result;
		setState(State.AVAILABLE);
	}

	private void promptToUpdate() {
		var update = new ButtonType(getString("update"), ButtonBar.ButtonData.OK_DONE);
		var cancel = new ButtonType(getString("cancel"), ButtonBar.ButtonData.CANCEL_CLOSE);
		var response = Dialogs.builder()
				.owner(qupath.getStage())
				.title(getString("update"))
				.contentText(getString("confirm"))
				.buttons(cancel, update)
				.showAndWait()
				.orElse(cancel);
		// There is no update to install when previewing
		if (response != update || availableUpdate == null || state != State.AVAILABLE)
			return;
		if (!availableUpdate.canSelfUpdate())
			showFailure(getString("notInstalled"));
		else
			downloadUpdate(availableUpdate);
	}

	private void downloadUpdate(UpdateCheckResult update) {
		setState(State.UPDATING);
		var cancelled = new AtomicBoolean(false);
		var thread = new Thread(() -> {
			try {
				var prepared = RustAppUpdater.prepareUpdate(
						update,
						progress -> Platform.runLater(() -> setProgress(progress)),
						cancelled);
				Platform.runLater(() -> quitAndInstall(prepared));
			} catch (Exception ex) {
				logger.error("Update failed", ex);
				Platform.runLater(() -> {
					setState(State.AVAILABLE);
					showFailure(ex);
				});
			}
		}, "qupath-rust-update-download");
		thread.setDaemon(true);
		// Remove a partial download if QuPath is closed before it completes
		Runtime.getRuntime().addShutdownHook(new Thread(() -> {
			cancelled.set(true);
			try {
				thread.join(2000);
			} catch (InterruptedException ex) {
				Thread.currentThread().interrupt();
			}
		}));
		thread.start();
	}

	private void quitAndInstall(PreparedUpdate prepared) {
		var project = qupath.getProject();
		Path openProject = project != null ? project.getPath() : null;
		boolean quitting = qupath.tryQuitWithHook(() -> {
			try {
				RustAppUpdater.spawnSwapAndRelaunchHelper(prepared, openProject);
			} catch (Exception ex) {
				logger.error("Failed to launch updater helper", ex);
			}
		});
		if (!quitting) {
			setState(State.AVAILABLE);
			Thread.ofVirtual().start(() -> RustAppUpdater.cleanupStagingQuietly(prepared));
		}
	}

	private static void showFailure(Throwable ex) {
		showFailure(ex.getMessage() == null ? ex.getClass().getSimpleName() : ex.getMessage());
	}

	private static void showFailure(String message) {
		Dialogs.showErrorNotification(getString("failed"), message);
	}

	private void setState(State newState) {
		state = newState;
		for (var s : State.values())
			pseudoClassStateChanged(s.pseudoClass, s == newState);

		boolean showSpin = newState == State.CHECKING && !Platform.getPreferences().isReducedMotion();
		if (showSpin) {
			spin.playFromStart();
		} else {
			spin.stop();
			iconCheck.setRotate(0);
		}

		setMinWidth(USE_COMPUTED_SIZE);
		setAlignment(Pos.CENTER);
		switch (newState) {
			case IDLE -> showIconOnly(getString("check"));
			case CHECKING -> showIconOnly(getString("checking"));
			case AVAILABLE -> showIconAndText(iconAvailable, getString("update"), getString("available"));
			case UPDATING -> {
				showIconAndText(iconProgress, null, getString("updating"));
				setProgress(0);
				fixWidthForProgress();
			}
		}
	}

	private void showIconOnly(String description) {
		setText(null);
		setGraphic(iconCheck);
		setContentDisplay(ContentDisplay.GRAPHIC_ONLY);
		setDescription(description);
	}

	private void showIconAndText(Node icon, String text, String description) {
		setText(text);
		setGraphic(icon);
		setContentDisplay(ContentDisplay.LEFT);
		setDescription(description);
	}

	private void setDescription(String description) {
		tooltip.setText(description);
		setAccessibleText(getText() == null ? description : null);
	}

	private void setProgress(double progress) {
		// Late progress updates should not replace the text of another state
		if (state != State.UPDATING)
			return;
		double value = Math.clamp(progress, 0.0, 1.0);
		progressArc.setLength(-360 * value);
		setText(getProgressText((int) (value * 100)));
	}

	private static String getProgressText(int percent) {
		return String.format(getString("updatingPercent"), percent);
	}

	/**
	 * Reserve space for the widest progress text, so that the button does not move as the percentage changes.
	 */
	private void fixWidthForProgress() {
		applyCss(); // Font and insets are needed below
		var text = new Text(getProgressText(100));
		text.setFont(getFont());
		setMinWidth(Math.ceil(text.getLayoutBounds().getWidth()
				+ QuPathGUI.TOOLBAR_ICON_SIZE + getGraphicTextGap()
				+ snappedLeftInset() + snappedRightInset()));
		setAlignment(Pos.CENTER_LEFT);
	}

	private static Node createProgressRing(Arc arc) {
		double size = QuPathGUI.TOOLBAR_ICON_SIZE;
		double center = size / 2;
		double radius = center - 2;

		var track = new Circle(center, center, radius);
		track.getStyleClass().add("update-progress-track");

		arc.setCenterX(center);
		arc.setCenterY(center);
		arc.setRadiusX(radius);
		arc.setRadiusY(radius);
		arc.setStartAngle(90);
		arc.setType(ArcType.OPEN);
		arc.getStyleClass().add("update-progress-arc");

		// Transparent bounds keep the size constant as the arc grows
		var bounds = new Rectangle(size, size);
		bounds.setFill(null);
		return new Group(bounds, track, arc);
	}

	private static String getString(String key) {
		return QuPathResources.getString("Toolbar.rustUpdate." + key);
	}

}
