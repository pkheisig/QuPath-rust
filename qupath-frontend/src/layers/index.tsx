import type { MenuEntry } from '../components/Toolbar';
import { useStore } from '../state/store';
import { LayerOverlay } from './LayerOverlay';
import { LayerWindows } from './LayerWindows';
import {
  disableConnections,
  disablePixelClassifier,
  handleLayerOverlayToggle,
  openConnectionsWindow,
  openPixelClassifierWindow,
  useLayersStore,
} from './store';
import type { LayerOverlayProps, LayerToolbarState } from './types';

export {
  LayerOverlay,
  LayerWindows,
  handleLayerOverlayToggle,
  openConnectionsWindow,
  openPixelClassifierWindow,
  disableConnections,
  disablePixelClassifier,
};
export type { LayerOverlayProps, LayerToolbarState };

/**
 * Menu entries for `MenuBar` (`Analyze` and `Classify`).
 */
export function useLayerMenus(): { analyze: MenuEntry[]; classify: MenuEntry[] } {
  const hasSlide = useStore((s) => !!s.info);
  const connEnabled = useLayersStore((s) => s.connections.enabled);
  const pixelEnabled = useLayersStore((s) => s.pixel.enabled);

  return {
    analyze: [
      { label: 'Object connections...', disabled: !hasSlide, onClick: openConnectionsWindow },
      { label: 'Disable object connections', disabled: !hasSlide || !connEnabled, onClick: disableConnections },
    ],
    classify: [
      { label: 'Create pixel thresholder...', disabled: !hasSlide, onClick: openPixelClassifierWindow },
      {
        label: 'Disable pixel classification preview',
        disabled: !hasSlide || !pixelEnabled,
        onClick: disablePixelClassifier,
      },
    ],
  };
}

/**
 * Active toolbar button state for `connections` and `pixelClassification`.
 * True only when the derived layer is explicitly enabled AND its `s.overlays` toggle is on.
 */
export function useLayerToolbarState(): LayerToolbarState {
  const overlays = useStore((s) => s.overlays);
  const connEnabled = useLayersStore((s) => s.connections.enabled);
  const pixelEnabled = useLayersStore((s) => s.pixel.enabled);
  return {
    connections: connEnabled && overlays.connections,
    pixelClassification: pixelEnabled && overlays.pixelClassification,
  };
}
