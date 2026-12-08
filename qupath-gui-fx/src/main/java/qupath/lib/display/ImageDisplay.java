/*-
 * #%L
 * This file is part of QuPath.
 * %%
 * Copyright (C) 2014 - 2016 The Queen's University of Belfast, Northern Ireland
 * Contact: IP Management (ipmanagement@qub.ac.uk)
 * Copyright (C) 2018 - 2025 QuPath developers, The University of Edinburgh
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
  * 
 * Modified 2026 by Paul Heisig (QuPath-Rust unofficial fork): native Rust acceleration & performance optimizations.
*/

package qupath.lib.display;

import com.google.gson.Gson;
import com.google.gson.GsonBuilder;
import com.google.gson.JsonArray;
import com.google.gson.JsonObject;
import com.google.gson.reflect.TypeToken;
import javafx.beans.binding.Bindings;
import javafx.beans.binding.ObjectBinding;
import javafx.beans.property.BooleanProperty;
import javafx.beans.property.LongProperty;
import javafx.beans.property.ObjectProperty;
import javafx.beans.property.SimpleBooleanProperty;
import javafx.beans.property.SimpleLongProperty;
import javafx.beans.property.SimpleObjectProperty;
import javafx.beans.value.ObservableValue;
import javafx.collections.FXCollections;
import javafx.collections.ListChangeListener;
import javafx.collections.ObservableList;
import org.slf4j.Logger;
import org.slf4j.LoggerFactory;
import qupath.lib.analysis.stats.Histogram;
import qupath.lib.common.ColorTools;
import qupath.lib.display.ChannelDisplayInfo.ModifiableChannelDisplayInfo;
import qupath.lib.gui.images.stores.AbstractImageRenderer;
import qupath.lib.gui.prefs.PathPrefs;
import qupath.lib.images.ImageData;
import qupath.lib.images.servers.ImageServer;
import qupath.lib.images.servers.ImageServerMetadata;
import qupath.lib.images.servers.ImageServerProvider;
import qupath.lib.images.servers.PixelType;
import qupath.lib.regions.RegionRequest;

import java.awt.Graphics2D;
import java.awt.image.BufferedImage;
import java.io.IOException;
import java.lang.reflect.Type;
import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.HashMap;
import java.util.HashSet;
import java.util.List;
import java.util.Map;
import java.util.Objects;
import java.util.Set;
import java.util.TreeMap;
import java.util.concurrent.ConcurrentHashMap;
import java.util.concurrent.atomic.AtomicLong;
import java.util.stream.Collectors;

/**
 * Class used to look after the color transforms that may be applied to an image,
 * including brightness/contrast settings.
 * <p>
 * Warning! This implementation is likely to change in a future version.
 * 
 * @author Pete Bankhead
 */
public class ImageDisplay extends AbstractImageRenderer {

	/**
	 * TODO: This needs to be updated to make it properly observable and consistent.
	 *       In particular, ImageData changes aren't observable.
	 *       The problem is that changing the ImageData results in changes to available
	 *       channels, and both should be viewable immediately.
	 *       Storing internally as separate properties, then updating their values, doesn't
	 *       work because then listeners bound to one property can be notified before the
	 *       other changes.
	 */

	private static final Logger logger = LoggerFactory.getLogger(ImageDisplay.class);
	
	/**
	 * Identifier used when storing/retrieving display settings from ImageData properties.
	 */
	private static final String PROPERTY_DISPLAY = ImageDisplay.class.getName();

	// Image & color transform-related variables
	private final BooleanProperty useGrayscaleLuts = new SimpleBooleanProperty();
	private final BooleanProperty useInvertedBackground = new SimpleBooleanProperty(false);

	private ImageData<BufferedImage> imageData;
	private ChannelManager channelManager = null;

	private final ObservableList<ChannelDisplayInfo> availableChannels = FXCollections.observableArrayList();
	private final ObservableList<ChannelDisplayInfo> availableChannelsReadOnly = FXCollections.unmodifiableObservableList(availableChannels);

	private final ObservableList<ChannelDisplayInfo> selectedChannels = FXCollections.observableArrayList();
	private final ObservableList<ChannelDisplayInfo> selectedChannelsReadOnly = FXCollections.unmodifiableObservableList(selectedChannels);
	private ChannelDisplayInfo lastSelectedChannel = null;

	private final AtomicLong eventCount = new AtomicLong(0L);
	private final LongProperty eventCountProperty = new SimpleLongProperty(eventCount.get());
	
	private final ObjectBinding<ChannelDisplayMode> displayMode = Bindings.createObjectBinding(this::calculateDisplayMode,
			useGrayscaleLutProperty(), useInvertedBackgroundProperty());

	private static final Map<String, HistogramManager> cachedHistograms = Collections.synchronizedMap(new HashMap<>());
	private static final Map<String, Set<RegionRequest>> cachedHistogramRegions = Collections.synchronizedMap(new HashMap<>());
	private static final Map<String, Set<String>> cachedHistogramChannelKeys = new ConcurrentHashMap<>();
	private static final Set<String> ASYNC_HISTOGRAM_IN_FLIGHT = ConcurrentHashMap.newKeySet();
	private static final java.util.concurrent.ExecutorService ASYNC_HISTOGRAM_POOL =
			java.util.concurrent.Executors.newSingleThreadExecutor(r -> {
				Thread t = new Thread(r, "qupath-display-histogram");
				t.setDaemon(true);
				t.setPriority(Thread.NORM_PRIORITY - 1);
				return t;
			});
	private static final BufferedImage DUMMY_HISTOGRAM_IMAGE = new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB);
	private final Object histogramImageLock = new Object();
	private HistogramManager histogramManager = null;

	private static final Comparator<RegionRequest> regionComparator = Comparator.comparing(RegionRequest::getPath)
			.thenComparingInt(RegionRequest::getZ)
			.thenComparingInt(RegionRequest::getT)
			.thenComparingInt(RegionRequest::getX)
			.thenComparingInt(RegionRequest::getY)
			.thenComparingInt(RegionRequest::getWidth)
			.thenComparingInt(RegionRequest::getHeight)
			.thenComparingDouble(RegionRequest::getDownsample);

	private volatile Map<RegionRequest, BufferedImage> imagesForHistograms = new TreeMap<>(regionComparator); // Cache images needed to recompute histograms

	private static final BooleanProperty showAllRGBTransforms = PathPrefs.createPersistentPreference("showAllRGBTransforms", true);

	// Used to store the channel colors before switching to grayscale, so this can be restored later
	// We use the names rather than the actual channels so that the colors are preserved if the image is changed,
	// and we still do our best to preserve the matching channels
	private final transient Set<String> beforeGrayscaleChannels = new HashSet<>();

	// Used to store the channel that should be selected when switching to grayscale (optional).
	// This is useful to develop more intuitive interfaces & prevent surprises when switching to grayscale mode.
	// For example, this could be in the selected item in a list or table (independent of whether the channel is
	// shown or hidden).
	private final transient ObjectProperty<ChannelDisplayInfo> switchToGrayscaleChannel = new SimpleObjectProperty<>();

	// Flag when the image data is being set, to prevent other changes or events being processed
	private boolean settingImageData = false;

	/**
	 * Create a new image display, and set the specified image data.
	 * @param imageData the image to set initially; may be null
	 * @return a new instance
	 * @throws IOException if an exception occurs when trying to set the image
	 */
	public static ImageDisplay create(ImageData<BufferedImage> imageData) throws IOException {
		var display = new ImageDisplay();
		if (imageData != null)
			display.setImageData(imageData, false);
		return display;
	}

	/**
	 * Constructor.
	 */
	public ImageDisplay() {
		useGrayscaleLuts.addListener(this::handleUseGrayscaleLutsChange);
		useInvertedBackground.addListener(this::handleInvertedBackgroundChange);
		selectedChannels.addListener(this::handleSelectedChannelsChange);
	}

	private void handleInvertedBackgroundChange(ObservableValue<? extends Boolean> observable, Boolean oldValue, Boolean newValue) {
		saveChannelColorProperties();
	}

	private void handleSelectedChannelsChange(ListChangeListener.Change<? extends ChannelDisplayInfo> change) {
		if (change.getList().contains(null)) {
			logger.warn("Null channel selected");
		}
	}

	/**
	 * Set the {@link ImageData} to a new value
	 * @param imageData image data that should be displayed
	 * @param retainDisplaySettings if true, retain the same display settings as for the previous image if possible 
	 *                              (i.e. the images have similar channels)
	 */
	public void setImageData(ImageData<BufferedImage> imageData, boolean retainDisplaySettings) throws IOException {
		if (this.imageData == imageData)
			return;

		settingImageData = true;
		try {
			// Retain display settings if requested *and* we have two similar images
			// (i.e. same bit depth, same number and names for channels)
			String lastDisplayJSON;
			if (retainDisplaySettings && this.imageData != null && imageData != null) {
				ImageServer<?> lastServer = this.imageData.getServer();
				ImageServer<?> nextServer = imageData.getServer();
				retainDisplaySettings = lastServer.nChannels() == nextServer.nChannels() &&
						lastServer.getPixelType() == nextServer.getPixelType();
				if (retainDisplaySettings) {
					for (int c = 0; c < lastServer.nChannels(); c++) {
						if (!lastServer.getChannel(c).getName().equals(nextServer.getChannel(c).getName())) {
							retainDisplaySettings = false;
						}
					}
				}
			}
			lastDisplayJSON = retainDisplaySettings ? toJSON() : null;

			this.imageData = imageData;
			if (imageData != null)
				channelManager = new ChannelManager(imageData);
			else
				channelManager = null;

			updateChannelOptions(true);
			ImageServer<BufferedImage> nextServer = imageData == null ? null : imageData.getServer();
			boolean deferHistogramOnFx = nextServer != null
					&& cachedHistograms.get(nextServer.getPath()) == null
					&& javafx.application.Platform.isFxApplicationThread()
					&& (isLowestLevelOversized(nextServer)
						|| (nextServer instanceof qupath.lib.rust.RustTiffImageServer rs
							&& !rs.hasCachedOverview(nextServer.nZSlices() / 2, nextServer.nTimepoints() / 2)));
			if (nextServer == null) {
				this.imagesForHistograms = Collections.emptyMap();
			} else if (cachedHistograms.get(nextServer.getPath()) != null) {
				// Histograms are already cached for this server: skip getImagesForHistogram(...) completely
				// on warm slide switches to avoid synchronous SMB/pixel reads on the FX thread.
				this.imagesForHistograms = buildCachedRegionPlaceholderMap(cachedHistogramRegions.get(nextServer.getPath()));
			} else if (deferHistogramOnFx) {
				// Cold RustTiffImageServer overview or shallow pyramid (>16M px at lowest level):
				// never stall the FX thread loading .qpov / computing histograms synchronously!
				this.imagesForHistograms = Collections.emptyMap();
				this.histogramManager = new HistogramManager();
			} else {
				this.imagesForHistograms = getImagesForHistogram(nextServer);
			}
			if (!deferHistogramOnFx) {
				updateHistogramMap();
			}
			boolean hadSavedOrRetainedDisplay = false;
			if (imageData != null) {
				// Load any existing color properties
				hadSavedOrRetainedDisplay = loadChannelColorProperties();
				// Update from the last image, if required
				if (lastDisplayJSON != null && !lastDisplayJSON.isEmpty()) {
					if (updateFromJSON(lastDisplayJSON)) {
						hadSavedOrRetainedDisplay = true;
					}
				}
			}
			if (deferHistogramOnFx) {
				scheduleAsyncHistogram(imageData, nextServer, !hadSavedOrRetainedDisplay);
			}
		} finally {
			settingImageData = false;
			incrementEventCount();
		}
	}

	/**
	 * Increment the event count property.
	 * Listeners may then respond, e.g. to fire a repaint operation.
	 */
	private void incrementEventCount() {
		eventCountProperty.set(eventCount.incrementAndGet());
	}

	/**
	 * Get the current image data
	 * @return
	 */
	public ImageData<BufferedImage> getImageData() {
		return imageData;
	}
	
	/**
	 * Property that specifies whether grayscale lookup tables should be preferred to color lookup tables
	 * @return
	 */
	public BooleanProperty useGrayscaleLutProperty() {
		return useGrayscaleLuts;
	}
	
	/**
	 * Get the value of {@link #useGrayscaleLutProperty()}
	 * @return
	 */
	public boolean useGrayscaleLuts() {
		return useGrayscaleLuts.get();
	}

	/**
	 * Set the value of {@link #useGrayscaleLutProperty()}
	 * @param useGrayscaleLuts
	 */
	public void setUseGrayscaleLuts(boolean useGrayscaleLuts) {
		this.useGrayscaleLuts.set(useGrayscaleLuts);
	}

	private void handleUseGrayscaleLutsChange(ObservableValue<? extends Boolean> observable, Boolean oldValue, Boolean newValue) {
		if (newValue) {
			// Snapshot the names of channels active before switching to grayscale
			selectedChannels.stream().map(ChannelDisplayInfo::getName).forEach(beforeGrayscaleChannels::add);
			var switchToGrayscale = switchToGrayscaleChannel.get();
			if (switchToGrayscale != null) {
				if (!availableChannelsReadOnly.contains(switchToGrayscale)) {
					// If we have a different object to represent the channel, search for it by name -
					// because we need to be careful not to select a channel that isn't 'available'
					// See https://github.com/qupath/qupath/pull/1482
					String switchToGrayscaleChannelName = switchToGrayscale.getName();
					switchToGrayscale = availableChannelsReadOnly.stream()
							.filter(c -> Objects.equals(c.getName(), switchToGrayscaleChannelName))
							.findFirst().orElse(null);
				}
				if (switchToGrayscale != null)
					setChannelSelected(switchToGrayscale, true);
			}
			if (lastSelectedChannel != null)
				setChannelSelected(lastSelectedChannel, true);
			else if (!selectedChannels.isEmpty())
				setChannelSelected(selectedChannels.getFirst(), true);
			else if (!availableChannelsReadOnly.isEmpty()) {
				setChannelSelected(availableChannelsReadOnly.getFirst(), true);
			}
		} else {
			// Restore the channels that were active before switching to grayscale, if possible
			if (!beforeGrayscaleChannels.isEmpty()) {
				var channelsToSelect = availableChannels().stream().filter(c -> beforeGrayscaleChannels.contains(c.getName())).toList();
				if (!channelsToSelect.isEmpty()) {
					selectedChannels.setAll(channelsToSelect);
				}
			}
			beforeGrayscaleChannels.clear();
		}
		saveChannelColorProperties();
	}
	
	/**
	 * Property that specifies whether the background should be inverted (i.e. to make fluorescence resemble brightfield, and vice versa)
	 * @return
	 */
	public BooleanProperty useInvertedBackgroundProperty() {
		return useInvertedBackground;
	}
	
	/**
	 * Get the value of {@link #useInvertedBackgroundProperty()}
	 * @return
	 */
	public boolean useInvertedBackground() {
		return useInvertedBackground.get();
	}
	
	/**
	 * Get the value of {@link #useInvertedBackgroundProperty()}
	 * @return
	 */
	public ObjectBinding<ChannelDisplayMode> displayMode() {
		return displayMode;
	}
	
	private ChannelDisplayMode calculateDisplayMode() {
		if (useGrayscaleLuts()) {
			if (useInvertedBackground())
				return ChannelDisplayMode.INVERTED_GRAYSCALE;
			else
				return ChannelDisplayMode.GRAYSCALE;
		} else if (useInvertedBackground())
			return ChannelDisplayMode.INVERTED_COLOR;
		else
			return ChannelDisplayMode.COLOR;
	}

	/**
	 * Set the value of {@link #useInvertedBackgroundProperty()}
	 * @param useInvertedBackground
	 */
	public void setUseInvertedBackground(boolean useInvertedBackground) {
		this.useInvertedBackground.set(useInvertedBackground);
	}
	
	/**
	 * The opposite of {@link #useGrayscaleLuts()}
	 * @return
	 */
	public boolean useColorLUTs() {
		return !useGrayscaleLuts();
	}


	/**
	 * Get the event count, which is here used as an alternative to a timestamp.
	 * @return
	 */
	@Override
	public long getLastChangeTimestamp() {
		return eventCountProperty.get();
	}
	
	/**
	 * Counter for the number of display changes that have been made.
	 * <p>
	 * Note: This replaces a timestamp property used before v0.6.0.
	 *       It should be more reliable, because changes occurring in quick succession can still be captured -
	 *       whereas previously any changes that were faster than the millisecond close might get lost.
	 * @return
	 */
	public LongProperty eventCountProperty() {
		return eventCountProperty;
	}

	/**
	 * Refresh the channel options. This may be used if an underlying property of the image has changed, such 
	 * as the channel names or lookup tables.
	 */
	public void refreshChannelOptions() {
		updateChannelOptions(false);
	}

	/**
	 * Property indicating which channel should be used if {@link #useGrayscaleLutProperty()} is turned on.
	 * This is useful to develop more intuitive interfaces and prevent surprises when switching to grayscale mode.
	 * <p>
	 * Settings this value does not have any immediate effect on whether channels are selected or not, but rather it
	 * is only used when switching to grayscale mode.
	 * @return
	 * @since v0.5.0
	 */
	public ObjectProperty<ChannelDisplayInfo> switchToGrayscaleChannelProperty() {
		return switchToGrayscaleChannel;
	}

	/**
	 * Set the value of {@link #switchToGrayscaleChannelProperty()}.
	 * @param channel
	 * @since v0.5.0
	 */
	public void setSwitchToGrayscaleChannel(ChannelDisplayInfo channel) {
		switchToGrayscaleChannel.set(channel);
	}

	/**
	 * Get the value of {@link #switchToGrayscaleChannelProperty()}.
	 * @return
	 * @since v0.5.0
	 */
	public ChannelDisplayInfo getSwitchToGrayscaleChannel() {
		return switchToGrayscaleChannel.get();
	}


	private void updateChannelOptions(boolean serverChanged) {
		
		logger.trace("Updating channel options (serverChanged={})", serverChanged);
		
		var metadata = imageData == null ? null : imageData.getServerMetadata();
		if (metadata == null || channelManager == null) {
			selectedChannels.clear();
			availableChannels.clear();
			if (!switchToGrayscaleChannel.isBound())
				switchToGrayscaleChannel.set(null);
			return;
		}
		
		List<ChannelDisplayInfo> tempChannelOptions = channelManager.getAvailableChannels(showAllRGBTransforms.get());
		List<ChannelDisplayInfo> tempSelectedChannels = selectedChannels.stream()
				.filter(tempChannelOptions::contains)
				.collect(Collectors.toCollection(ArrayList::new));
		// Select all the channels
		if (serverChanged || tempSelectedChannels.isEmpty()) {
			tempSelectedChannels = new ArrayList<>();
			if (tempChannelOptions.getFirst() instanceof RGBDirectChannelInfo || !useColorLUTs()) {
				tempSelectedChannels.add(tempChannelOptions.getFirst());
			} else if (useColorLUTs())
				tempSelectedChannels.addAll(
						tempChannelOptions.stream()
						.filter(c -> c instanceof DirectServerChannelInfo).toList());
		}

		if (!availableChannels.equals(tempChannelOptions)) {
			availableChannels.setAll(tempChannelOptions);
		}
		if (!selectedChannels.equals(tempSelectedChannels)) {
			selectedChannels.setAll(tempSelectedChannels);
		}

		// Ensure channel colors are set
		ensureChannelColorsUpdated(imageData.getServerMetadata());

		// Attempt to preserve the switchToGrayscaleChannel, if possible
		if (!switchToGrayscaleChannel.isBound()) {
			var switchToGrayscale = switchToGrayscaleChannel.get();
			if (switchToGrayscale != null) {
				if (!availableChannels.contains(switchToGrayscale))
					switchToGrayscaleChannel.set(
							availableChannels.stream().filter(c -> Objects.equals(c.getName(), switchToGrayscale.getName())).findFirst().orElse(null)
					);
			}
		}
	}

	private void ensureChannelColorsUpdated(ImageServerMetadata metadata) {
		boolean colorsUpdated = false;
		for (var option : availableChannels) {
			if (option instanceof DirectServerChannelInfo directChannel) {
				var channel = metadata.getChannel(directChannel.getChannel());
				if (!Objects.equals(option.getColor(), channel.getColor())) {
					directChannel.setLUTColor(channel.getColor());
					colorsUpdated = true;
				}
			}
		}
		if (colorsUpdated) {
			saveChannelColorProperties();
		}
	}

	
	/**
	 * Load any channel colors stored in the image properties.
	 * 
	 * @return
	 */
	private boolean loadChannelColorProperties() {
		if (imageData == null) {
			return false;
		}
		// Parse display from JSON
		Object property = imageData.getProperty(PROPERTY_DISPLAY);
		if (property instanceof String json) {
			try {
				updateFromJSON(json);
				return true;
			} catch (Exception e) {
				logger.warn("Unable to parse display settings from {}", property);
			}
		}
		
		// Legacy code for the old color-only-storing property approach
		int n = 0;
		for (ChannelDisplayInfo info : availableChannels) {
			if (info instanceof DirectServerChannelInfo multiInfo) {
				Integer colorOld = multiInfo.getColor();
				Object colorNew = imageData.getProperty("COLOR_CHANNEL:" + info.getName());
				if (colorNew instanceof Integer colorInt && colorInt.equals(colorOld)) {
					multiInfo.setLUTColor(colorInt);
					n++;
				}
			}
		}
		if (n == 1)
			logger.info("Loaded color channel info for one channel");
		else if (n > 1)
            logger.info("Loaded color channel info for {} channels", n);
		return n > 0;
	}
	
	
	/**
	 * Set the min/max display values for a specified ChannelDisplayInfo.
	 * <p>
	 * The benefit of calling this method is that it will update the ImageData metadata if appropriate.
	 * 
	 * @param info
	 * @param minDisplay
	 * @param maxDisplay
	 */
	public void setMinMaxDisplay(final ChannelDisplayInfo info , float minDisplay, float maxDisplay) {
		setMinMaxDisplay(info, minDisplay, maxDisplay, true);
	}
	
	private void setMinMaxDisplay(final ChannelDisplayInfo info , float minDisplay, float maxDisplay, boolean fireUpdate) {
		if (info instanceof ModifiableChannelDisplayInfo modifiableInfo) {
			if (modifiableInfo.getMinDisplay() == minDisplay && modifiableInfo.getMaxDisplay() == maxDisplay)
				return;
			modifiableInfo.setMinDisplay(minDisplay);
			modifiableInfo.setMaxDisplay(maxDisplay);
		}
		if (fireUpdate && availableChannels.contains(info))
			saveChannelColorProperties();		
	}
	
	
	/**
	 * Save color channels in the ImageData properties.  This lets them be deserialized later.
	 */
	public void saveChannelColorProperties() {
		// Don't process a change if we're still setting the image data
		if (settingImageData)
			return;
		if (imageData == null) {
			logger.warn("Cannot save color channel properties - no ImageData available");
			return;
		}
		// Store the current display settings in the ImageData
		imageData.setProperty(PROPERTY_DISPLAY, toJSON(false));
		incrementEventCount();
	}


	/**
	 * Read-only observable list containing the channels currently selected for display.
	 * @return the selected channels
	 * @see #availableChannels()
	 */
	public ObservableList<ChannelDisplayInfo> selectedChannels() {
		return selectedChannelsReadOnly;
	}

	/**
	 * Read-only observable list containing the channels currently available for display.
	 * @return the available channels
	 * @see #selectedChannels()
	 */
	public ObservableList<ChannelDisplayInfo> availableChannels() {
		return availableChannelsReadOnly;
	}


	/**
	 * Set the selection of a channel on or off.
	 * <p>
	 * If a channel's isAdditive() method returns false, all other selected channels will be cleared.
	 * Otherwise, other selected channels will be cleared if they are non-additive - but kept if they are additive
	 * (and therefore can be sensibly displayed in combination with this channel).
	 * 
	 * @param channel the channel
	 * @param selected true if the channel should be selected, false if it should not
	 */
	public void setChannelSelected(ChannelDisplayInfo channel, boolean selected) {
		// Try to minimize the number of events fired
		List<ChannelDisplayInfo> tempSelectedChannels = new ArrayList<>(selectedChannels);
		if (selected) {
			// If this channel can't be combined with existing channels, clear the existing ones
			if (!useColorLUTs() || !channel.isAdditive() || (!tempSelectedChannels.isEmpty()) && !tempSelectedChannels.getFirst().isAdditive())
				tempSelectedChannels.clear();
			if (!tempSelectedChannels.contains(channel))
				tempSelectedChannels.add(channel);
			lastSelectedChannel = channel;
		} else {
			tempSelectedChannels.remove(channel);
			lastSelectedChannel = null;
		}
		// For a brightfield image, revert to the original if all channels are turned off
		if (tempSelectedChannels.isEmpty() && imageData.isBrightfield()) {
			channel = availableChannels.getFirst();
			tempSelectedChannels.add(channel);
			lastSelectedChannel = channel;
		}
		if (lastSelectedChannel == null && !tempSelectedChannels.isEmpty())
			lastSelectedChannel = tempSelectedChannels.getFirst();
		
		selectedChannels.setAll(tempSelectedChannels);
		saveChannelColorProperties();
	}




	/**
	 * Immutable snapshot of direct-channel display settings so background prefetchers and async workers
	 * can composite overviews without touching FX {@link ObservableList} {@code selectedChannels}.
	 */
	public record DisplaySnapshot(int[] chIdx, float[] mins, float[] maxs, int[] colors, boolean invert, String signature) {}

	/**
	 * Compact signature describing the currently selected channels, ranges, colors, and display mode,
	 * used to key pre-composited RGB overview frames for instant slide switching.
	 */
	public String getDisplaySignature() {
		ChannelDisplayMode mode = displayMode().getValue();
		ChannelDisplayInfo[] sel = selectedChannels.toArray(ChannelDisplayInfo[]::new);
		return buildDisplaySignature(mode, sel);
	}

	private static String buildDisplaySignature(ChannelDisplayMode mode, ChannelDisplayInfo[] sel) {
		StringBuilder sb = new StringBuilder(128);
		sb.append(mode == null ? "COLOR" : mode.name());
		for (ChannelDisplayInfo info : sel) {
			if (info instanceof DirectServerChannelInfo direct) {
				sb.append('|')
						.append(direct.getChannel()).append(':')
						.append(Float.floatToIntBits(direct.getMinDisplay())).append(':')
						.append(Float.floatToIntBits(direct.getMaxDisplay())).append(':')
						.append(direct.getColor());
			} else if (info != null) {
				sb.append('|').append(info.getClass().getSimpleName()).append(':').append(info.getName());
			}
		}
		return sb.toString();
	}

	/**
	 * Capture an immutable snapshot of the current direct-channel display settings.
	 * Returns {@code null} if any selected channel is not a {@link DirectServerChannelInfo}.
	 */
	public DisplaySnapshot captureDirectSnapshot() {
		ChannelDisplayMode mode = displayMode().getValue();
		if (mode == null)
			mode = ChannelDisplayMode.COLOR;
		ChannelDisplayInfo[] sel = selectedChannels.toArray(ChannelDisplayInfo[]::new);
		String sig = buildDisplaySignature(mode, sel);
		boolean isGray = mode == ChannelDisplayMode.GRAYSCALE || mode == ChannelDisplayMode.INVERTED_GRAYSCALE;
		boolean isInv = mode.invertColors();
		int nc = sel.length;
		if (nc == 0) {
			return new DisplaySnapshot(new int[0], new float[0], new float[0], new int[0], isInv, sig);
		}
		int[] chIdx = new int[nc];
		float[] mins = new float[nc];
		float[] maxs = new float[nc];
		int[] colors = new int[nc];
		for (int i = 0; i < nc; i++) {
			ChannelDisplayInfo info = sel[i];
			if (!(info instanceof DirectServerChannelInfo direct))
				return null;
			int c = direct.getChannel();
			if (c < 0)
				return null;
			chIdx[i] = c;
			mins[i] = direct.getMinDisplay();
			maxs[i] = direct.getMaxDisplay();
			if (isGray) {
				colors[i] = 0x00FFFFFF;
			} else {
				Integer col = direct.getColor();
				int rgb = col == null ? 0x00FFFFFF : col;
				if (isInv) {
					int r = 255 - ColorTools.red(rgb);
					int g = 255 - ColorTools.green(rgb);
					int b = 255 - ColorTools.blue(rgb);
					colors[i] = (r << 16) | (g << 8) | b;
				} else {
					colors[i] = rgb & 0x00FFFFFF;
				}
			}
		}
		return new DisplaySnapshot(chIdx, mins, maxs, colors, isInv, sig);
	}

	/**
	 * Thread-safe zero-copy composite directly from a {@link qupath.lib.rust.RustTiffImageServer}'s off-heap resident
	 * overview planes using an immutable {@link DisplaySnapshot}.
	 */
	public static BufferedImage compositeOverviewFromSnapshot(
			qupath.lib.rust.RustTiffImageServer rustServer, int z, int t,
			int dstW, int dstH, BufferedImage reuse, DisplaySnapshot snap) {
		if (!qupath.lib.rust.RustCore.isAvailable() || rustServer == null || snap == null || dstW <= 0 || dstH <= 0)
			return null;
		int[] chIdx = snap.chIdx();
		if (chIdx.length == 0) {
			BufferedImage out = (reuse != null && reuse.getType() == BufferedImage.TYPE_INT_RGB
					&& reuse.getWidth() == dstW && reuse.getHeight() == dstH)
					? reuse : new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
			int fill = snap.invert() ? 0xFFFFFFFF : 0xFF000000;
			java.util.Arrays.fill(((java.awt.image.DataBufferInt) out.getRaster().getDataBuffer()).getData(), fill);
			return out;
		}
		int serverCh = rustServer.nChannels();
		for (int c : chIdx) {
			if (c < 0 || c >= serverCh)
				return null;
		}
		return rustServer.compositeOverviewDirect(
				z, t, chIdx, snap.mins(), snap.maxs(), snap.colors(), snap.invert(), 1.0f, dstW, dstH, reuse);
	}

	/**
	 * Zero-copy composite directly from a {@link qupath.lib.rust.RustTiffImageServer}'s off-heap resident
	 * overview planes into an RGB {@link BufferedImage} of size {@code dstW x dstH}.
	 * Returns {@code null} if this display uses non-direct channels (caller falls back to standard path).
	 */
	public BufferedImage tryCompositeOverviewDirect(
			qupath.lib.rust.RustTiffImageServer rustServer, int z, int t,
			int dstW, int dstH, BufferedImage reuse) {
		if (!qupath.lib.rust.RustCore.isAvailable() || rustServer == null)
			return null;
		DisplaySnapshot snap = captureDirectSnapshot();
		return compositeOverviewFromSnapshot(rustServer, z, t, dstW, dstH, reuse, snap);
	}

	/**
	 * Return the active viewer gamma from {@link PathPrefs#viewerGammaProperty()},
	 * sanitized to {@code 1.0f} if non-finite or non-positive.
	 * <p>
	 * Note: {@code QuPathViewer.updateBufferedImage}, {@code RenderedImageServer}, and {@code MiniViewers}
	 * apply their own {@code gammaOp} post-pass to the composited canvas, so {@link #applyTransforms} and
	 * the default direct overview/region helpers keep {@code gamma = 1.0f} to avoid double-applying gamma.
	 * Callers that bypass {@code QuPathViewer}'s post-pass can fuse {@code getViewerGamma()} in one pass
	 * via {@link #tryCompositeRegionDirect(qupath.lib.rust.RustTiffImageServer, int, int, int, int, int, int, int, int, int, float, BufferedImage)}.
	 */
	public static float getViewerGamma() {
		double g = PathPrefs.viewerGammaProperty().get();
		if (!Double.isFinite(g) || g <= 0.0)
			return 1.0f;
		return (float) g;
	}

	/**
	 * Thread-safe non-blocking zero-copy composite strictly from a {@link qupath.lib.rust.RustTiffImageServer}'s
	 * off-heap {@code TILE_RAM} cache using an immutable {@link DisplaySnapshot}.
	 * Returns {@code null} immediately on any cache miss without touching disk, SMB, or decoding.
	 */
	public static BufferedImage compositeRegionFromSnapshotCached(
			qupath.lib.rust.RustTiffImageServer rustServer,
			int level, int x, int y, int w, int h, int z, int t,
			int dstW, int dstH, float gamma, BufferedImage reuse, DisplaySnapshot snap) {
		if (!qupath.lib.rust.RustCore.isTiffCompositeTileCachedAvailable()
				|| rustServer == null || snap == null || w <= 0 || h <= 0 || dstW <= 0 || dstH <= 0)
			return null;
		int[] chIdx = snap.chIdx();
		if (chIdx.length == 0) {
			BufferedImage out = (reuse != null && reuse.getType() == BufferedImage.TYPE_INT_RGB
					&& reuse.getWidth() == dstW && reuse.getHeight() == dstH)
					? reuse : new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
			int fill = snap.invert() ? 0xFFFFFFFF : 0xFF000000;
			java.util.Arrays.fill(((java.awt.image.DataBufferInt) out.getRaster().getDataBuffer()).getData(), fill);
			return out;
		}
		int serverCh = rustServer.nChannels();
		for (int c : chIdx) {
			if (c < 0 || c >= serverCh)
				return null;
		}
		return rustServer.compositeTileDirectCached(
				level, x, y, w, h, z, t,
				chIdx, snap.mins(), snap.maxs(), snap.colors(),
				snap.invert(), gamma, dstW, dstH, reuse);
	}

	/**
	 * Non-blocking zero-copy direct composite strictly from a {@link qupath.lib.rust.RustTiffImageServer}'s
	 * off-heap {@code TILE_RAM} cache with an explicit fused {@code gamma}.
	 * Never touches disk, SMB, or decodes on a miss.
	 */
	public BufferedImage tryCompositeRegionDirectCached(
			qupath.lib.rust.RustTiffImageServer rustServer,
			int level, int x, int y, int w, int h, int z, int t,
			int dstW, int dstH, float gamma, BufferedImage reuse) {
		if (!qupath.lib.rust.RustCore.isTiffCompositeTileCachedAvailable() || rustServer == null)
			return null;
		DisplaySnapshot snap = captureDirectSnapshot();
		return compositeRegionFromSnapshotCached(rustServer, level, x, y, w, h, z, t, dstW, dstH, gamma, reuse, snap);
	}

	/**
	 * Thread-safe zero-copy composite directly from a {@link qupath.lib.rust.RustTiffImageServer}'s off-heap
	 * LRU decoded tile plane cache using an immutable {@link DisplaySnapshot}.
	 */
	public static BufferedImage compositeRegionFromSnapshot(
			qupath.lib.rust.RustTiffImageServer rustServer,
			int level, int x, int y, int w, int h, int z, int t,
			int dstW, int dstH, float gamma, BufferedImage reuse, DisplaySnapshot snap) {
		if (!qupath.lib.rust.RustCore.isAvailable() || !qupath.lib.rust.RustTiffTileBridge.isAvailable()
				|| rustServer == null || snap == null || w <= 0 || h <= 0 || dstW <= 0 || dstH <= 0)
			return null;
		int[] chIdx = snap.chIdx();
		if (chIdx.length == 0) {
			BufferedImage out = (reuse != null && reuse.getType() == BufferedImage.TYPE_INT_RGB
					&& reuse.getWidth() == dstW && reuse.getHeight() == dstH)
					? reuse : new BufferedImage(dstW, dstH, BufferedImage.TYPE_INT_RGB);
			int fill = snap.invert() ? 0xFFFFFFFF : 0xFF000000;
			java.util.Arrays.fill(((java.awt.image.DataBufferInt) out.getRaster().getDataBuffer()).getData(), fill);
			return out;
		}
		int serverCh = rustServer.nChannels();
		for (int c : chIdx) {
			if (c < 0 || c >= serverCh)
				return null;
		}
		return rustServer.compositeTileDirect(
				level, x, y, w, h, z, t,
				chIdx, snap.mins(), snap.maxs(), snap.colors(),
				snap.invert(), gamma, dstW, dstH, reuse);
	}

	/**
	 * Zero-copy direct composite of a pyramid level region straight from a
	 * {@link qupath.lib.rust.RustTiffImageServer}'s off-heap tile cache (without double-applying viewer gamma).
	 */
	public BufferedImage tryCompositeRegionDirect(
			qupath.lib.rust.RustTiffImageServer rustServer,
			int level, int x, int y, int w, int h, int z, int t,
			int dstW, int dstH, BufferedImage reuse) {
		return tryCompositeRegionDirect(rustServer, level, x, y, w, h, z, t, dstW, dstH, 1.0f, reuse);
	}

	/**
	 * Zero-copy direct composite of a pyramid level region straight from a
	 * {@link qupath.lib.rust.RustTiffImageServer}'s off-heap tile cache with an explicit fused {@code gamma}.
	 */
	public BufferedImage tryCompositeRegionDirect(
			qupath.lib.rust.RustTiffImageServer rustServer,
			int level, int x, int y, int w, int h, int z, int t,
			int dstW, int dstH, float gamma, BufferedImage reuse) {
		if (!qupath.lib.rust.RustCore.isAvailable() || !qupath.lib.rust.RustTiffTileBridge.isAvailable()
				|| rustServer == null)
			return null;
		DisplaySnapshot snap = captureDirectSnapshot();
		return compositeRegionFromSnapshot(rustServer, level, x, y, w, h, z, t, dstW, dstH, gamma, reuse, snap);
	}

	/**
	 * Zero-copy direct composite of a {@link RegionRequest} straight from a
	 * {@link qupath.lib.rust.RustTiffImageServer}'s off-heap tile cache into an RGB {@link BufferedImage}.
	 */
	public BufferedImage tryCompositeRegionDirect(
			qupath.lib.rust.RustTiffImageServer rustServer, RegionRequest request, BufferedImage reuse) {
		if (!qupath.lib.rust.RustCore.isAvailable() || !qupath.lib.rust.RustTiffTileBridge.isAvailable()
				|| rustServer == null || request == null)
			return null;
		if (request.getX() < 0 || request.getY() < 0
				|| request.getMaxX() > rustServer.getWidth() || request.getMaxY() > rustServer.getHeight())
			return null;
		int level = rustServer.resolveLevelForDownsample(request.getDownsample());
		double lds = rustServer.getDownsampleForResolution(level);
		var lvlMeta = rustServer.getMetadata().getLevel(level);
		int lx = Math.max(0, (int) Math.floor(request.getX() / lds));
		int ly = Math.max(0, (int) Math.floor(request.getY() / lds));
		int lx1 = Math.min(lvlMeta.getWidth(), (int) Math.ceil(request.getMaxX() / lds));
		int ly1 = Math.min(lvlMeta.getHeight(), (int) Math.ceil(request.getMaxY() / lds));
		int lw = lx1 - lx;
		int lh = ly1 - ly;
		if (lw <= 0 || lh <= 0)
			return null;
		int dstW = Math.max(1, (int) Math.round(request.getWidth() / request.getDownsample()));
		int dstH = Math.max(1, (int) Math.round(request.getHeight() / request.getDownsample()));
		return tryCompositeRegionDirect(rustServer, level, lx, ly, lw, lh,
				request.getZ(), request.getT(), dstW, dstH, 1.0f, reuse);
	}

	/**
	 * Apply the required transforms to a BufferedImage to get the appropriate display.
	 * <p>
	 * Warning: This is not thread-safe.
	 * @param imgInput the input image; this should not be null, and should be of a type that matches the {@code ImageData}
	 *                 (i.e. same number of channels, same bit-depth).
	 * @param imgOutput the output image (optional); if not null, this should be an RGB image
	 *                  (usually {@code TYPE_INT_RGB}).
	 * @return the transformed image; this may be the same as {@code imgOutput}, if provided
	 */
	@Override
	public BufferedImage applyTransforms(BufferedImage imgInput, BufferedImage imgOutput) {
		// Non-blocking off-heap Rust tile compositor fast path: recomposite directly from Rust's
		// off-heap TILE_RAM strictly on a cache hit (never triggers SMB/disk decode on miss!).
		// On miss, falls straight through to tryRustComposite(imgInput, ...) using the already-in-RAM Java tile.
		if (imgInput != null && qupath.lib.rust.RustCore.isTiffCompositeTileCachedAvailable()) {
			var server = getServer();
			if (server instanceof qupath.lib.rust.RustTiffImageServer rustServer
					&& imgInput.getRaster().getParent() == null) {
				Object tagObj = imgInput.getProperty(qupath.lib.rust.RustTiffImageServer.TILE_TAG_PROPERTY);
				if (tagObj instanceof qupath.lib.rust.RustTiffImageServer.TileTag tag
						&& tag.server() == rustServer
						&& tag.width() == imgInput.getWidth()
						&& tag.height() == imgInput.getHeight()) {
					BufferedImage direct = tryCompositeRegionDirectCached(
							rustServer,
							tag.level(), tag.x(), tag.y(), tag.width(), tag.height(),
							tag.z(), tag.t(),
							tag.width(), tag.height(),
							1.0f,
							imgOutput);
					if (direct != null) {
						return direct;
					}
				}
			}
		}
        return applyTransforms(imgInput, imgOutput, selectedChannels, displayMode().getValue());
	}

	
	/**
	 * Convert an image to RGB by applying the specified {@linkplain ChannelDisplayInfo ChannelDisplayInfos} and {@link ChannelDisplayMode}.
	 * 
	 * @param imgInput the input image to transform
	 * @param imgOutput optional output image (must be the same size as the input image, and RGB)
	 * @param selectedChannels the channels to use
	 * @param mode the mode used to determine RGB colors for each channel
	 * @return an RGB image determined by transforming the input image using the specified channels
	 */
	public static BufferedImage applyTransforms(BufferedImage imgInput, BufferedImage imgOutput,
												List<? extends ChannelDisplayInfo> selectedChannels,
												ChannelDisplayMode mode) {
		int width = imgInput.getWidth();
		int height = imgInput.getHeight();

		if (imgOutput == null || imgOutput.getWidth() != width || imgOutput.getHeight() != height) {
			imgOutput = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
		}
		
		// Ensure we have a mode
		if (mode == null)
			mode = ChannelDisplayMode.COLOR;
		
		boolean invertBackground = mode.invertColors();
		boolean isGrayscale = mode == ChannelDisplayMode.GRAYSCALE || mode == ChannelDisplayMode.INVERTED_GRAYSCALE;
				
		// Check if we have any changes to make - if not, just copy the image
		// Sometimes the first entry of selectedChannels was null... not sure why... this test is therefore to paper over the cracks...
		if (selectedChannels.size() == 1 && (selectedChannels.getFirst() == null || !selectedChannels.getFirst().doesSomething()) && !invertBackground && !isGrayscale) {
			if (imgInput == imgOutput) {
				return imgOutput;
			}
			Graphics2D g2d = imgOutput.createGraphics();
			g2d.drawImage(imgInput, 0, 0, null);
			g2d.dispose();
			return imgOutput;
		}

		// Fast Rust SIMD/Rayon path for multi-channel DirectServerChannelInfo compositing
		if (qupath.lib.rust.RustCore.isAvailable() && !selectedChannels.isEmpty()
				&& tryRustComposite(imgInput, imgOutput, selectedChannels, mode)) {
			return imgOutput;
		}

		// Loop through the channels & build up an image as needed
		boolean firstChannel = true;

		// TODO: DEAL WITH BGR POSSIBILITY...?  Currently forces RGB - may need to benchmark on Linux in case this is a performance issue
		// The line below worked well for Java 7 & 8 on a Mac, but terribly (killing acceleration) for Java 6
		//		int[] pixels = ((DataBufferInt)imgOutput.getRaster().getDataBuffer()).getData();
		
		// I don't know exactly why, but I can't set this to null if there are multiple channels displayed additively...
		int[] pixels = selectedChannels.size() <= 1 ? null : new int[imgInput.getWidth() * imgInput.getHeight()];
		
		try {
			for (ChannelDisplayInfo info : selectedChannels.toArray(ChannelDisplayInfo[]::new)) {
				if (firstChannel) {
					pixels = info.getRGB(imgInput, pixels, mode);
					firstChannel = false;
				} else {
					info.updateRGBAdditive(imgInput, pixels, mode);
				}
			}
		} catch (Exception e) {
			logger.error("Error extracting pixels for display", e);
		}

		// If we have no channels, we might have no pixels
		// But we allow that to happen because we may still have to invert
		if (pixels == null)
			pixels = new int[imgOutput.getWidth() * imgOutput.getHeight()];

		// Apply inversion
		if (mode.invertColors()) {
			invertRGB(pixels);
		}
		imgOutput.getRaster().setDataElements(0, 0, imgOutput.getWidth(), imgOutput.getHeight(), pixels);
		return imgOutput;
	}
	
	
	private static void invertRGB(int[] pixels) {
		for (int i = 0; i < pixels.length; i++) {
			int val = pixels[i];
			int r = ColorTools.red(val);
			int g = ColorTools.green(val);
			int b = ColorTools.blue(val);
			pixels[i] = ColorTools.packRGB(255 - r, 255 - g, 255 - b);
		}
	}

	/**
	 * Thread-safe static transform of an image tile to {@link BufferedImage#TYPE_INT_RGB} using an
	 * immutable {@link DisplaySnapshot}. Safe to run on background {@code region-store-*} worker threads
	 * without touching FX properties or {@link ImageDisplay} instance state.
	 *
	 * @param imgInput input tile image
	 * @param snapshot immutable direct-channel display snapshot
	 * @param imgOutput optional reusable RGB output image
	 * @return composited RGB image, or {@code null} if {@code imgInput} or {@code snapshot} is null or incompatible
	 */
	public static BufferedImage applyTransformsFromSnapshot(
			BufferedImage imgInput, DisplaySnapshot snapshot, BufferedImage imgOutput) {
		if (imgInput == null || snapshot == null)
			return null;
		int width = imgInput.getWidth();
		int height = imgInput.getHeight();
		if (width <= 0 || height <= 0)
			return null;

		// Non-blocking off-heap Rust TILE_RAM fast path if tile carries a RustTiffImageServer TileTag
		if (qupath.lib.rust.RustCore.isTiffCompositeTileCachedAvailable()
				&& imgInput.getRaster().getParent() == null) {
			Object tagObj = imgInput.getProperty(qupath.lib.rust.RustTiffImageServer.TILE_TAG_PROPERTY);
			if (tagObj instanceof qupath.lib.rust.RustTiffImageServer.TileTag tag
					&& tag.server() != null
					&& tag.width() == width
					&& tag.height() == height) {
				BufferedImage direct = compositeRegionFromSnapshotCached(
						tag.server(),
						tag.level(), tag.x(), tag.y(), tag.width(), tag.height(),
						tag.z(), tag.t(),
						width, height,
						1.0f,
						imgOutput,
						snapshot);
				if (direct != null) {
					return direct;
				}
			}
		}

		if (imgOutput == null || imgOutput.getType() != BufferedImage.TYPE_INT_RGB
				|| imgOutput.getWidth() != width || imgOutput.getHeight() != height) {
			imgOutput = new BufferedImage(width, height, BufferedImage.TYPE_INT_RGB);
		}

		int[] chIdx = snapshot.chIdx();
		if (chIdx.length == 0) {
			int fill = snapshot.invert() ? 0xFFFFFFFF : 0xFF000000;
			java.util.Arrays.fill(((java.awt.image.DataBufferInt) imgOutput.getRaster().getDataBuffer()).getData(), fill);
			return imgOutput;
		}

		// Fast Rust SIMD/Rayon path directly from planar Java banks
		if (qupath.lib.rust.RustCore.isAvailable()
				&& tryRustCompositeArrays(imgInput, imgOutput,
						chIdx, snapshot.mins(), snapshot.maxs(), snapshot.colors(), snapshot.invert())) {
			return imgOutput;
		}

		// Thread-safe pure-Java fallback matching DirectServerChannelInfo LUT + additive math
		return compositeJavaFromSnapshot(imgInput, imgOutput, snapshot);
	}

	private static BufferedImage compositeJavaFromSnapshot(
			BufferedImage imgInput, BufferedImage imgOutput, DisplaySnapshot snapshot) {
		var raster = imgInput.getRaster();
		int width = imgInput.getWidth();
		int height = imgInput.getHeight();
		int nPixels = width * height;
		int numBands = raster.getNumBands();
		int[] chIdx = snapshot.chIdx();
		float[] mins = snapshot.mins();
		float[] maxs = snapshot.maxs();
		int[] colors = snapshot.colors();

		for (int c : chIdx) {
			if (c < 0 || c >= numBands)
				return null;
		}

		int[] outPixels = ((java.awt.image.DataBufferInt) imgOutput.getRaster().getDataBuffer()).getData();
		java.util.Arrays.fill(outPixels, 0);
		float[] samples = new float[nPixels];
		int[] rLut = new int[256];
		int[] gLut = new int[256];
		int[] bLut = new int[256];

		boolean firstChannel = true;
		for (int i = 0; i < chIdx.length; i++) {
			float min = mins[i];
			float max = maxs[i];
			if (!firstChannel && max == min)
				continue;
			int col = colors[i];
			int cr = ColorTools.red(col);
			int cg = ColorTools.green(col);
			int cb = ColorTools.blue(col);
			for (int k = 0; k < 256; k++) {
				rLut[k] = ColorTools.do8BitRangeCheck(cr / 255.0 * k);
				gLut[k] = ColorTools.do8BitRangeCheck(cg / 255.0 * k);
				bLut[k] = ColorTools.do8BitRangeCheck(cb / 255.0 * k);
			}
			raster.getSamples(0, 0, width, height, chIdx[i], samples);
			float scale = 255.0f / (max - min);
			if (firstChannel) {
				for (int p = 0; p < nPixels; p++) {
					int idx = ColorTools.do8BitRangeCheck((samples[p] - min) * scale);
					outPixels[p] = (rLut[idx] << 16) | (gLut[idx] << 8) | bLut[idx];
				}
				firstChannel = false;
			} else {
				for (int p = 0; p < nPixels; p++) {
					int idx = ColorTools.do8BitRangeCheck((samples[p] - min) * scale);
					int rAdd = rLut[idx];
					int gAdd = gLut[idx];
					int bAdd = bLut[idx];
					if (rAdd == 0 && gAdd == 0 && bAdd == 0)
						continue;
					int prev = outPixels[p];
					int r = Math.min(255, ((prev >> 16) & 0xFF) + rAdd);
					int g = Math.min(255, ((prev >> 8) & 0xFF) + gAdd);
					int b = Math.min(255, (prev & 0xFF) + bAdd);
					outPixels[p] = (r << 16) | (g << 8) | b;
				}
			}
		}

		if (snapshot.invert()) {
			for (int p = 0; p < nPixels; p++) {
				int val = outPixels[p];
				int r = 255 - ((val >> 16) & 0xFF);
				int g = 255 - ((val >> 8) & 0xFF);
				int b = 255 - (val & 0xFF);
				outPixels[p] = 0xFF000000 | (r << 16) | (g << 8) | b;
			}
		} else {
			for (int p = 0; p < nPixels; p++) {
				outPixels[p] |= 0xFF000000;
			}
		}
		return imgOutput;
	}

	private static boolean tryRustComposite(
			BufferedImage imgInput, BufferedImage imgOutput,
			List<? extends ChannelDisplayInfo> selectedChannels,
			ChannelDisplayMode mode) {
		ChannelDisplayInfo[] selChannels = selectedChannels.toArray(ChannelDisplayInfo[]::new);
		int nc = selChannels.length;
		if (nc == 0)
			return false;

		int[] chIdx = new int[nc];
		float[] mins = new float[nc];
		float[] maxs = new float[nc];
		int[] colors = new int[nc];
		boolean isGray = mode == ChannelDisplayMode.GRAYSCALE || mode == ChannelDisplayMode.INVERTED_GRAYSCALE;
		boolean isInv = mode.invertColors();

		for (int i = 0; i < nc; i++) {
			ChannelDisplayInfo info = selChannels[i];
			if (!(info instanceof DirectServerChannelInfo direct))
				return false;
			int c = direct.getChannel();
			if (c < 0)
				return false;
			chIdx[i] = c;
			mins[i] = direct.getMinDisplay();
			maxs[i] = direct.getMaxDisplay();
			if (isGray) {
				colors[i] = 0x00FFFFFF;
			} else {
				Integer col = direct.getColor();
				int rgb = col == null ? 0x00FFFFFF : col;
				if (isInv) {
					int r = 255 - ColorTools.red(rgb);
					int g = 255 - ColorTools.green(rgb);
					int b = 255 - ColorTools.blue(rgb);
					colors[i] = (r << 16) | (g << 8) | b;
				} else {
					colors[i] = rgb & 0x00FFFFFF;
				}
			}
		}
		return tryRustCompositeArrays(imgInput, imgOutput, chIdx, mins, maxs, colors, isInv);
	}

	private static boolean tryRustCompositeArrays(
			BufferedImage imgInput, BufferedImage imgOutput,
			int[] chIdx, float[] mins, float[] maxs, int[] colors, boolean isInv) {
		var raster = imgInput.getRaster();
		var outRaster = imgOutput.getRaster();
		if (raster.getParent() != null || outRaster.getParent() != null)
			return false;
		var db = raster.getDataBuffer();
		var outDb = outRaster.getDataBuffer();
		if (!(outDb instanceof java.awt.image.DataBufferInt outIntDb))
			return false;
		if (db.getOffset() != 0 || outIntDb.getOffset() != 0)
			return false;
		if (!(raster.getSampleModel() instanceof java.awt.image.BandedSampleModel bsm))
			return false;
		int width = imgInput.getWidth();
		int height = imgInput.getHeight();
		if (bsm.getScanlineStride() != width)
			return false;
		if (outRaster.getSampleModel() instanceof java.awt.image.SinglePixelPackedSampleModel outSp
				&& outSp.getScanlineStride() != width)
			return false;
		int[] bankIndices = bsm.getBankIndices();
		int[] bandOffsets = bsm.getBandOffsets();
		if (bankIndices.length != bandOffsets.length)
			return false;
		for (int b = 0; b < bankIndices.length; b++) {
			if (bankIndices[b] != b || bandOffsets[b] != 0)
				return false;
		}
		for (int off : db.getOffsets()) {
			if (off != 0)
				return false;
		}

		int nc = chIdx.length;
		if (nc == 0)
			return false;
		for (int c : chIdx) {
			if (c < 0 || c >= db.getNumBanks() || c >= bankIndices.length)
				return false;
		}

		int nPixels = width * height;
		int[] outPixels = outIntDb.getData();
		if (outPixels.length < nPixels)
			return false;

		if (db instanceof java.awt.image.DataBufferFloat dbf) {
			float[][] allBanks = dbf.getBankData();
			float[][] sel = new float[nc][];
			for (int i = 0; i < nc; i++) {
				float[] bank = allBanks[chIdx[i]];
				if (bank.length < nPixels) return false;
				sel[i] = bank;
			}
			return qupath.lib.rust.RustCore.compositeF32(sel, nPixels, mins, maxs, colors, isInv, 1.0f, outPixels);
		} else if (db instanceof java.awt.image.DataBufferUShort dbu) {
			short[][] allBanks = dbu.getBankData();
			short[][] sel = new short[nc][];
			for (int i = 0; i < nc; i++) {
				short[] bank = allBanks[chIdx[i]];
				if (bank.length < nPixels) return false;
				sel[i] = bank;
			}
			return qupath.lib.rust.RustCore.compositeU16(sel, nPixels, mins, maxs, colors, isInv, 1.0f, outPixels);
		} else if (db instanceof java.awt.image.DataBufferByte dbb) {
			byte[][] allBanks = dbb.getBankData();
			byte[][] sel = new byte[nc][];
			for (int i = 0; i < nc; i++) {
				byte[] bank = allBanks[chIdx[i]];
				if (bank.length < nPixels) return false;
				sel[i] = bank;
			}
			return qupath.lib.rust.RustCore.compositeU8(sel, nPixels, mins, maxs, colors, isInv, 1.0f, outPixels);
		}
		return false;
	}


	/**
	 * Get a string representation of a transformed pixel value, using the currently-selected channels.
	 * @param img image providing the value
	 * @param x x-coordinate of the pixel
	 * @param y y-coordinate of the pixels
	 * @return a String representation of the pixel's transformed value
	 */
	public String getTransformedValueAsString(BufferedImage img, int x, int y) {
		if (selectedChannels.isEmpty() || selectedChannels.getFirst() == null)
			return "";
		if (selectedChannels.size() == 1)
			return selectedChannels.getFirst().getValueAsString(img, x, y);

		return availableChannels.stream()
				.filter(selectedChannels::contains)
				.map(c -> c.getValueAsString(img, x, y))
				.collect(Collectors.joining(","));
	}



	private static boolean isLowestLevelOversized(ImageServer<?> server) {
		if (server == null || server.nResolutions() <= 0)
			return false;
		var lowest = server.getMetadata().getLevel(server.nResolutions() - 1);
		return (long) lowest.getWidth() * (long) lowest.getHeight() > 16_000_000L;
	}

	private void scheduleAsyncHistogram(
			final ImageData<BufferedImage> targetData,
			final ImageServer<BufferedImage> targetServer,
			final boolean applyAutoRanges) {
		final String serverPath = targetServer.getPath();
		final List<ChannelDisplayInfo> channelsSnapshot = new ArrayList<>(availableChannels);
		if (!ASYNC_HISTOGRAM_IN_FLIGHT.add(serverPath)) {
			return;
		}
		ASYNC_HISTOGRAM_POOL.execute(() -> {
			try {
				if (this.imageData != targetData)
					return;
				int z = targetServer.nZSlices() / 2;
				int t = targetServer.nTimepoints() / 2;
				int level = getPreferredHistogramPyramidLevel(targetServer);
				var levelInfo = targetServer.getMetadata().getLevel(level);
				long levelPixels = (long) levelInfo.getWidth() * levelInfo.getHeight();
				boolean allDirectChannels = !channelsSnapshot.isEmpty()
						&& channelsSnapshot.stream().allMatch(c -> c instanceof DirectServerChannelInfo);
				Map<RegionRequest, BufferedImage> histImages = null;
				if (targetServer instanceof qupath.lib.rust.RustTiffImageServer rustServer
						&& levelPixels <= 16_000_000L
						&& !targetServer.isRGB()
						&& allDirectChannels) {
					double downsample = targetServer.getDownsampleForResolution(level);
					var request = RegionRequest.createInstance(serverPath, downsample, 0, 0, targetServer.getWidth(), targetServer.getHeight(), z, t);
					var stats = rustServer.getOrComputeChannelStats(z, t, 0.01);
					if (stats != null && stats.size() == targetServer.nChannels()) {
						Map<RegionRequest, BufferedImage> map = new TreeMap<>(regionComparator);
						map.put(request, new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB));
						histImages = map;
					}
				}
				if (histImages == null) {
					histImages = readRealImagesForHistogram(targetServer, z, t, level, levelPixels);
				}
				if (histImages == null || histImages.isEmpty())
					return;
				final Map<RegionRequest, BufferedImage> resolvedImages = histImages;
				HistogramManager computed = new HistogramManager();
				computed.updateChannels(targetServer, channelsSnapshot, resolvedImages);
				cachedHistogramRegions.put(serverPath, Set.copyOf(resolvedImages.keySet()));
				for (ChannelDisplayInfo ch : channelsSnapshot) {
					recordCachedHistogramChannel(serverPath, ch);
				}
				cachedHistograms.put(serverPath, computed);
				javafx.application.Platform.runLater(() -> {
					if (this.imageData != targetData)
						return;
					this.imagesForHistograms = resolvedImages;
					this.histogramManager = computed;
					if (applyAutoRanges) {
						if (targetServer.getPixelType() == PixelType.UINT8) {
							availableChannels.stream()
									.filter(c -> !(c instanceof DirectServerChannelInfo))
									.forEach(this::autoSetDisplayRangeWithoutUpdate);
							if (!targetServer.isRGB()) {
								availableChannels.stream()
										.filter(c -> c instanceof DirectServerChannelInfo)
										.forEach(c -> autoSetDisplayRange(c, computed.getHistogram(targetServer, c, resolvedImages), 0, false));
							}
						} else {
							availableChannels.stream()
									.forEach(this::autoSetDisplayRangeWithoutUpdate);
						}
						saveChannelColorProperties();
					} else {
						incrementEventCount();
					}
				});
			} catch (Throwable ex) {
				logger.warn("Async histogram computation failed for {}: {}", serverPath, ex.getMessage());
			} finally {
				ASYNC_HISTOGRAM_IN_FLIGHT.remove(serverPath);
			}
		});
	}

	private void updateHistogramMap() {
		ImageServer<BufferedImage> server = imageData == null ? null : imageData.getServer();
		if (server == null) {
			histogramManager = null;
			return;
		}
		
		histogramManager = cachedHistograms.get(server.getPath());
		if (histogramManager == null) {
			histogramManager = new HistogramManager();
			Map<RegionRequest, BufferedImage> usedImages = getImagesForHistograms();
			histogramManager.updateChannels(server, availableChannels, usedImages);
			cachedHistogramRegions.put(server.getPath(), Set.copyOf(usedImages.keySet()));
			for (ChannelDisplayInfo ch : availableChannels) {
				recordCachedHistogramChannel(server.getPath(), ch);
			}
			if (server.getPixelType() == PixelType.UINT8) {
				availableChannels.parallelStream()
						.filter(c -> !(c instanceof DirectServerChannelInfo))
						.forEach(this::autoSetDisplayRangeWithoutUpdate);
				if (!server.isRGB()) {
					// For direct 8-bit, non-RGB set using the min and max from the histogram
					// This is intended to deal with labeled images, e.g. a pixel classifier's output -
					// where the values are usually low
					availableChannels.parallelStream()
							.filter(c -> c instanceof DirectServerChannelInfo)
							.forEach(c -> autoSetDisplayRange(c, 0));
				}
			} else {
				availableChannels.parallelStream()
						.forEach(this::autoSetDisplayRangeWithoutUpdate);
			}
			cachedHistograms.put(server.getPath(), histogramManager);
		} else {
			boolean skipMutableOnWarmSwitch = isPlaceholderHistogramMap(imagesForHistograms);
			availableChannels.parallelStream()
					.filter(c -> !skipMutableOnWarmSwitch || !(c instanceof SingleChannelDisplayInfo sc && sc.isMutable()))
					.forEach(this::autoSetDisplayRangeWithoutUpdate);
		}
	}


	private Map<RegionRequest, BufferedImage> getImagesForHistogram(final ImageServer<BufferedImage> server) throws IOException {
		if (server == null)
			return Collections.emptyMap();
		int z = server.nZSlices() / 2;
		int t = server.nTimepoints() / 2;
		int level = getPreferredHistogramPyramidLevel(server);
		var levelInfo = server.getMetadata().getLevel(level);
		long levelPixels = (long) levelInfo.getWidth() * levelInfo.getHeight();

		// Fast path: RustTiffImageServer computes all direct channel histograms natively in parallel without reading a full BufferedImage here!
		// Guard against huge single-level images (> 4M px) and against RGB / brightfield / derived channels which require real pixel data.
		boolean allDirectChannels = !availableChannels.isEmpty()
				&& availableChannels.stream().allMatch(c -> c instanceof DirectServerChannelInfo);
		if (server instanceof qupath.lib.rust.RustTiffImageServer rustServer
				&& levelPixels <= 16_000_000L
				&& !server.isRGB()
				&& allDirectChannels) {
			double downsample = server.getDownsampleForResolution(level);
			var request = RegionRequest.createInstance(server.getPath(), downsample, 0, 0, server.getWidth(), server.getHeight(), z, t);
			var stats = rustServer.getOrComputeChannelStats(z, t, 0.01);
			if (stats != null && stats.size() == server.nChannels()) {
				Map<RegionRequest, BufferedImage> map = new TreeMap<>(regionComparator);
				map.put(request, new BufferedImage(1, 1, BufferedImage.TYPE_INT_RGB));
				return map;
			}
		}
		return readRealImagesForHistogram(server, z, t, level, levelPixels);
	}

	private Map<RegionRequest, BufferedImage> readRealImagesForHistogram(
			final ImageServer<BufferedImage> server, int z, int t, int level, long levelPixels) throws IOException {
		// Try to get the first image 'normally', so that if there is an exception it can be handled
		Map<RegionRequest, BufferedImage> map = new TreeMap<>(regionComparator);
		long maxHeapMb = Runtime.getRuntime().maxMemory() / (1024L * 1024L);
		long maxHistPixels = maxHeapMb <= 4200L ? 1_048_576L : 2_097_152L;

		// Sparse mosaics (e.g. multi-tile training strips) often have only 1 pyramid level with tens of millions
		// of pixels; reading the whole canvas allocates a multi-GB raster and OOMs on 8 GB PCs.
		if (server instanceof qupath.lib.images.servers.SparseImageServer sparse && levelPixels > maxHistPixels) {
			var samples = sparse.readHistogramSamples(z, t, maxHistPixels);
			if (!samples.isEmpty()) {
				map.putAll(samples);
				return map;
			}
		}

		// Any other huge single-level server (> 4M px at lowest resolution): sample evenly spaced single tiles
		if (levelPixels > 16_000_000L) {
			var levelTiles = server.getTileRequestManager().getTileRequestsForLevel(level).stream()
					.filter(tr -> tr.getZ() == z && tr.getT() == t)
					.toList();
			if (levelTiles.size() > 1) {
				long tilePixels = Math.max(1L, (long) levelTiles.getFirst().getTileWidth() * levelTiles.getFirst().getTileHeight());
				int maxTiles = (int) Math.max(1L, Math.min(levelTiles.size(), Math.max(1L, maxHistPixels / tilePixels)));
				for (int i = 0; i < maxTiles; i++) {
					int idx = maxTiles == 1
							? levelTiles.size() / 2
							: (int) Math.round((double) i * (levelTiles.size() - 1) / (maxTiles - 1));
					var tileReq = levelTiles.get(idx).getRegionRequest();
					BufferedImage tileImg = server.readRegion(tileReq);
					if (tileImg != null) {
						map.put(tileReq, tileImg);
					}
				}
				if (!map.isEmpty()) {
					return map;
				}
			}
		}

		// Request the central slice at the preferred resolution
		double downsample = server.getDownsampleForResolution(level);
		var request = RegionRequest.createInstance(server.getPath(), downsample, 0, 0, server.getWidth(), server.getHeight(), z, t);
		map.put(request, server.readRegion(request));
		// Before v0.6.0 we tried to read all z-slices and time points - but this could be much too expensive
		// (and also require too much memory)
		return map;
	}

    /**
     * Get the resolution level to use by default when building histograms here.
     * In v0.6.0 the lowest resolution was always chosen, but this could cause trouble:
     * see https://github.com/qupath/qupath/issues/1958
     * Therefore here we <i>usually</i> select the lowest resolution - but may be slightly higher
     * the resulting image still has no more than 2<sup>20</sup> pixels.
     * @param server the image
     * @return the resolution level
     */
    private static int getPreferredHistogramPyramidLevel(ImageServer<?> server) {
        int level = server.nResolutions()-1;
        long maxPixels = 1024L * 1024L;
        for (var i = server.nResolutions()-2; i >= 0; i--) {
            var tempLevel = server.getMetadata().getLevel(i);
            if ((long)tempLevel.getWidth() * tempLevel.getHeight() <= maxPixels)
                level = i;
        }
        // Log using 1-based level index (for easier comparison with total number of resolutions)
        logger.debug("Building histograms for level {} of {}", level+1, server.nResolutions());
        return level;
    }


	private void autoSetDisplayRange(ChannelDisplayInfo info, Histogram histogram, double saturation, boolean fireUpdate) {
		if (histogram == null) {
			// TODO: Look at other times whenever no histogram will be provided
			if (!(info instanceof RGBDirectChannelInfo))
				logger.warn("Cannot set display range for {} - no histogram found", info);
			return;
		}
		// For unsupported saturation values, just set to the min/max
		if (saturation <= 0 || saturation >= 1) {
			setMinMaxDisplay(info, (float)histogram.getEdgeMin(), (float)histogram.getEdgeMax());
			return;
		}

		long countSum = histogram.getCountSum();
		int nBins = histogram.nBins();
		int ind = 0;
		// Possibly skip the first and/or last bins; these can often represent unscanned/clipped regions
		if (nBins > 2) {
			long firstCount = histogram.getCountsForBin(0);
			if (firstCount > histogram.getCountsForBin(1)) {
				countSum -= histogram.getCountsForBin(0);
				ind = 1;
			}
			long lastCount = histogram.getCountsForBin(nBins-1);
			if (lastCount > histogram.getCountsForBin(nBins-2)) {
				countSum -= lastCount;
				nBins -= 1;
			}
		}
		
		double countMax = countSum * saturation;
		double count = countMax;
		double minDisplay = histogram.getEdgeMin();
		while (ind < histogram.nBins()) {
			double nextCount = histogram.getCountsForBin(ind);
			if (count < nextCount) {
				minDisplay = histogram.getBinLeftEdge(ind) + (count / nextCount) * histogram.getBinWidth(ind);
				break;
			}
			count -= nextCount;
			ind++;
		}

		count = countMax;
		double maxDisplay = histogram.getEdgeMax();
		ind = histogram.nBins()-1;
		while (ind >= 0) {
			double nextCount = histogram.getCountsForBin(ind);
			if (count < nextCount) {
				maxDisplay = histogram.getBinRightEdge(ind) - (count / nextCount) * histogram.getBinWidth(ind);
				break;
			}
			count -= nextCount;
			ind--;
		}
		logger.debug(String.format("Display range for {}: %.3f - %.3f (saturation %.3f)",  minDisplay, maxDisplay, saturation), info.getName());
		setMinMaxDisplay(info, (float)minDisplay, (float)maxDisplay, fireUpdate);
	}

	private static double getDefaultSaturationProportion() {
		return PathPrefs.autoBrightnessContrastSaturationPercentProperty().get()/100.0;
	}

	private void autoSetDisplayRangeWithoutUpdate(ChannelDisplayInfo info) {
		autoSetDisplayRange(info, getHistogram(info), getDefaultSaturationProportion(), false);
	}

	/**
	 * Automatically set the display range for a channel, using the default saturation defined in {@link PathPrefs#autoBrightnessContrastSaturationPercentProperty()}.
	 * @param info channel to update
	 */
	public void autoSetDisplayRange(ChannelDisplayInfo info) {
		autoSetDisplayRange(info, getHistogram(info), getDefaultSaturationProportion(), true);
	}
	
	/**
	 * Automatically set the display range for a channel.
	 * @param info channel to update
	 * @param saturation proportion of pixels that may be saturated, i.e. have the max/min display values (between 0.0 and 1.0)
	 */
	public void autoSetDisplayRange(ChannelDisplayInfo info, double saturation) {
		autoSetDisplayRange(info, getHistogram(info), saturation, true);
	}

	
	private ImageServer<BufferedImage> getServer() {
		return imageData == null ? null : imageData.getServer();
	}
	

	/**
	 * Returns a histogram for a channel of the current image.
	 * @param channel the channel
	 * @return the histogram for the specified channel, or null if no histogram is available (e.g. the channel is a
	 * 		   packed RGB representation that can't have a single histogram associated with it)
	 */
	public Histogram getHistogram(ChannelDisplayInfo channel) {
		if (channel == null || histogramManager == null)
			return null;
		var server = getServer();
		if (server != null) {
			if (javafx.application.Platform.isFxApplicationThread()
					&& ASYNC_HISTOGRAM_IN_FLIGHT.contains(server.getPath())
					&& cachedHistograms.get(server.getPath()) == null) {
				return null;
			}
			Map<RegionRequest, BufferedImage> currentMap = imagesForHistograms;
			boolean isPlaceholder = isPlaceholderHistogramMap(currentMap);
			boolean isMutable = channel instanceof SingleChannelDisplayInfo sc && sc.isMutable();
			boolean channelCached = isChannelHistogramCached(server.getPath(), channel);
			boolean needRealImages = false;
			if (isPlaceholder) {
				if (isMutable || (!channelCached && channel instanceof SingleChannelDisplayInfo && !(channel instanceof DirectServerChannelInfo))) {
					needRealImages = true;
				}
			} else if (!(channel instanceof DirectServerChannelInfo) && isDummyHistogramMap(server, currentMap)) {
				if (isMutable || !channelCached) {
					needRealImages = true;
				}
			} else if (currentMap.isEmpty() && channel instanceof SingleChannelDisplayInfo && (isMutable || !channelCached)) {
				needRealImages = true;
			}
			if (needRealImages) {
				synchronized (histogramImageLock) {
					Map<RegionRequest, BufferedImage> latest = imagesForHistograms;
					boolean stillNeedsLoad = isPlaceholderHistogramMap(latest)
							|| isDummyHistogramMap(server, latest)
							|| latest.isEmpty();
					if (stillNeedsLoad) {
						try {
							int z = server.nZSlices() / 2;
							int t = server.nTimepoints() / 2;
							int level = getPreferredHistogramPyramidLevel(server);
							var levelInfo = server.getMetadata().getLevel(level);
							long levelPixels = (long) levelInfo.getWidth() * levelInfo.getHeight();
							Map<RegionRequest, BufferedImage> realImages = readRealImagesForHistogram(server, z, t, level, levelPixels);
							imagesForHistograms = realImages;
							cachedHistogramRegions.put(server.getPath(), Set.copyOf(realImages.keySet()));
						} catch (IOException e) {
							logger.warn("Unable to read real histogram image for {}: {}", channel.getName(), e.getMessage());
						}
					}
				}
			}
		}
		Histogram h = histogramManager.getHistogram(server, channel, getImagesForHistograms());
		if (server != null && h != null) {
			recordCachedHistogramChannel(server.getPath(), channel);
		}
		return h;
	}

	private static String histogramChannelKey(ChannelDisplayInfo channel) {
		return channel.getClass().getName() + "::" + channel.getName();
	}

	private static void recordCachedHistogramChannel(String serverPath, ChannelDisplayInfo channel) {
		if (serverPath == null || channel == null)
			return;
		cachedHistogramChannelKeys.computeIfAbsent(serverPath, k -> ConcurrentHashMap.newKeySet())
				.add(histogramChannelKey(channel));
	}

	private static boolean isChannelHistogramCached(String serverPath, ChannelDisplayInfo channel) {
		if (serverPath == null || channel == null)
			return false;
		Set<String> keys = cachedHistogramChannelKeys.get(serverPath);
		return keys != null && keys.contains(histogramChannelKey(channel));
	}

	private static Map<RegionRequest, BufferedImage> buildCachedRegionPlaceholderMap(Set<RegionRequest> regions) {
		if (regions == null || regions.isEmpty())
			return Collections.emptyMap();
		Map<RegionRequest, BufferedImage> map = new TreeMap<>(regionComparator);
		for (RegionRequest req : regions) {
			map.put(req, DUMMY_HISTOGRAM_IMAGE);
		}
		return map;
	}

	private static boolean isPlaceholderHistogramMap(Map<RegionRequest, BufferedImage> map) {
		if (map == null || map.isEmpty())
			return false;
		for (BufferedImage img : map.values()) {
			if (img != DUMMY_HISTOGRAM_IMAGE)
				return false;
		}
		return true;
	}

	private static boolean isDummyHistogramMap(ImageServer<?> server, Map<RegionRequest, BufferedImage> map) {
		if (map == null || map.size() != 1)
			return false;
		if (server.getWidth() <= 1 && server.getHeight() <= 1)
			return false;
		BufferedImage img = map.values().iterator().next();
		return img != null && img.getWidth() == 1 && img.getHeight() == 1;
	}

	private Map<RegionRequest, BufferedImage> getImagesForHistograms() {
		var server = getServer();
		Map<RegionRequest, BufferedImage> current = imagesForHistograms;
		if (server == null || server.nZSlices() * server.nTimepoints() == current.size()
				|| isPlaceholderHistogramMap(current))
			return current;

		// Get all the cached tiles we can
		Map<RegionRequest, BufferedImage> images = new TreeMap<>(regionComparator);
        int level = getPreferredHistogramPyramidLevel(server);
		long nPixelsCached = 0;
		for (var tile : server.getTileRequestManager().getTileRequestsForLevel(level)) {
			var img = server.getCachedTile(tile);
			if (img != null) {
				nPixelsCached += (long) img.getWidth() * img.getHeight();
				images.put(tile.getRegionRequest(), img);
			}
		}

		// If we don't have anything, search the main cache
		if (images.isEmpty()) {
			double downsample = server.getDownsampleForResolution(server.nResolutions()-1);
			var cache = ImageServerProvider.getCache(BufferedImage.class);
			cache.entrySet()
					.stream()
					.filter(e -> e.getKey().getPath().equals(server.getPath()) &&
							e.getKey().getDownsample() == downsample)
					.forEach(e -> images.put(e.getKey(), e.getValue()));
		}

		// Get the original histogram pixels
		long nPixelsBackup = 0;
		for (var img : current.values()) {
			nPixelsBackup += (long) img.getWidth() * img.getHeight();
		}

		// Return whichever images gives us the most pixels to work with
		return nPixelsBackup >= nPixelsCached ? current : images;
	}

	
	/**
	 * Create a JSON representation of the main components of the current display.
	 * 
	 * @return
	 */
	private String toJSON() {
		return toJSON(false);
	}
	
	/**
	 * Create a JSON representation of the main components of the current display.
	 * @param prettyPrint optionally request pretty printing
	 * @return the Json representation, or null if no image has been set
	 */
	public String toJSON(final boolean prettyPrint) {
		if (this.imageData == null)
			return null;
		JsonArray array = new JsonArray();
		for (ChannelDisplayInfo info : availableChannels) {
			JsonObject obj = new JsonObject();
			obj.addProperty("name", info.getName());
			obj.addProperty("class", info.getClass().getName());
			obj.addProperty("minDisplay", info.getMinDisplay());
			obj.addProperty("maxDisplay", info.getMaxDisplay());
			obj.addProperty("color", info.getColor());
			obj.addProperty("selected", selectedChannels.contains(info));			
			array.add(obj);
		}
		if (prettyPrint) {
			Gson gson = new GsonBuilder().setPrettyPrinting().create();
			return gson.toJson(array);
		} else
			return array.toString();
	}

	/**
	 * Check if an image display is 'compatible' with this one.
	 * Compatible means that they have the same number of channels, and the same channel names.
	 * @param display the other display with which to check compatibility
	 * @return true if the display is compatible, false otherwise
	 */
	public boolean isCompatible(ImageDisplay display) {
		var available = availableChannels();
		var other = display.availableChannels();
		if (available.size() != other.size())
			return false;
		for (int i = 0; i < available.size(); i++) {
			if (!Objects.equals(available.get(i).getClass(), other.get(i).getClass()))
				return false;
			if (!Objects.equals(available.get(i).getName(), other.get(i).getName()))
				return false;
		}
		return true;
	}

	/**
	 * Update the current display based upon a different display.
	 * This only makes changes if {@link #isCompatible(ImageDisplay)} returns true.
	 * <p>
	 * This method exists to make it easier to sync display settings across viewers.
	 * @param display
	 * @return
	 */
	public boolean updateFromDisplay(ImageDisplay display) {
		if (this == display)
			return false;
		if (isCompatible(display)) {
			useGrayscaleLuts.set(display.useGrayscaleLuts());
			useInvertedBackground.set(display.useInvertedBackground());
			if (updateFromJSON(display.toJSON()))
				saveChannelColorProperties();
			return true;
		}
		return false;
	}
	
	/**
	 * Update current display info based on deserializing a JSON String.
	 * This will match as many channels as possible.
	 * @param json
	 * @return true if changes were made, false otherwise
	 */
	private boolean updateFromJSON(final String json) {
		Gson gson = new Gson();
		Type type = new TypeToken<List<JsonHelperChannelInfo>>(){}.getType();
		List<JsonHelperChannelInfo> helperList = gson.fromJson(json, type);
		// Try updating everything
		List<ChannelDisplayInfo> newSelectedChannels = new ArrayList<>();
		boolean changes = false;
		for (JsonHelperChannelInfo helper : helperList) {
			for (ChannelDisplayInfo info : availableChannels) {
				if (helper.matches(info)) {
					// Set the min/max display & color if needed
					if (helper.updateInfo(info)) {
						changes = true;
					}
					// Store whether the channel is selected
					if (helper.isSelected()) {
						newSelectedChannels.add(info);
					}
				}
			}
		}
		if (!newSelectedChannels.equals(selectedChannels)) {
			selectedChannels.setAll(newSelectedChannels);
			changes = true;
		}
		return changes;
	}

}
