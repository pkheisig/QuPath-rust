import { useEffect } from 'react';
import type { MenuEntry } from '../components/Toolbar';
import { toggleOverlay } from '../state/actions';
import { setState, useStore } from '../state/store';
import { coreRowCol } from './model';
import {
  addColumnToGrid,
  addRowToGrid,
  deleteTmaGrid,
  openTmaWindow,
  removeSelectedColumn,
  removeSelectedRow,
  resetAllTmaMetadata,
  setRepositionMode,
  showTmaMeasurements,
  syncSlideTma,
  toggleSelectedCoreMissing,
  toggleShowTmaLabels,
  triggerExportQptma,
  triggerImportQptmaFile,
  undoTmaGrid,
  useTmaStore,
} from './store';
import './tma.css';

export { TmaOverlay, type TmaOverlayProps } from './TmaOverlay';
export { TmaWindows } from './TmaWindows';
export { flushPendingTmaSave, showTmaMeasurements } from './store';

export function useTmaMenu(): MenuEntry[] {
  const projectPath = useStore((s) => s.project?.path ?? '');
  const slideIndex = useStore((s) => s.slideIndex);
  const infoId = useStore((s) => s.info?.id ?? '');
  const hasSlide = useStore((s) => !!s.info);
  const showGrid = useStore((s) => s.overlays.tmaGrid);

  const grid = useTmaStore((s) => s.grid);
  const selectedCoreId = useTmaStore((s) => s.selectedCoreId);
  const showLabels = useTmaStore((s) => s.showLabels);
  const repositionMode = useTmaStore((s) => s.repositionMode);
  const hasUndo = useTmaStore((s) => !!s.undoGrid);

  useEffect(() => {
    const key = infoId && slideIndex >= 0 ? `${projectPath}:${slideIndex}:${infoId}` : '';
    syncSlideTma(slideIndex, key);
  }, [projectPath, slideIndex, infoId]);

  const hasGrid = hasSlide && !!grid && grid.cores.length > 0;
  const selectedCore = hasGrid && selectedCoreId ? grid.cores.find((c) => c.id === selectedCoreId) ?? null : null;
  const hasSelectedCore = !!selectedCore;

  const confirmRemoveRow = () => {
    if (!grid || !selectedCoreId) return;
    const pos = coreRowCol(grid, selectedCoreId);
    if (!pos) return;
    const question =
      grid.grid_height <= 1 ? 'Delete TMA grid?' : `Remove TMA row ${pos.row + 1}?`;
    setState({
      confirm: {
        question,
        action: grid.grid_height <= 1 ? 'Delete' : 'Remove',
        run: () => void removeSelectedRow(),
      },
    });
  };

  const confirmRemoveColumn = () => {
    if (!grid || !selectedCoreId) return;
    const pos = coreRowCol(grid, selectedCoreId);
    if (!pos) return;
    const question =
      grid.grid_width <= 1 ? 'Delete TMA grid?' : `Remove TMA column ${pos.col + 1}?`;
    setState({
      confirm: {
        question,
        action: grid.grid_width <= 1 ? 'Delete' : 'Remove',
        run: () => void removeSelectedColumn(),
      },
    });
  };

  const confirmResetMetadata = () => {
    setState({
      confirm: {
        question: 'Reset TMA metadata?',
        action: 'Reset',
        run: () => void resetAllTmaMetadata(),
      },
    });
  };

  const confirmDeleteGrid = () => {
    setState({
      confirm: {
        question: 'Delete TMA grid?',
        action: 'Delete',
        run: () => void deleteTmaGrid(),
      },
    });
  };

  return [
    { label: 'Specify TMA grid...', disabled: !hasSlide, onClick: () => openTmaWindow('specify') },
    { label: 'Import TMA data (.qptma)...', disabled: !hasSlide, onClick: triggerImportQptmaFile },
    {},
    { label: 'TMA core editor...', disabled: !hasGrid, onClick: () => openTmaWindow('editor') },
    {
      label: 'Move TMA cores',
      disabled: !hasGrid,
      checked: repositionMode === 'core',
      onClick: () => setRepositionMode(repositionMode === 'core' ? 'none' : 'core'),
    },
    {
      label: 'Move entire TMA grid',
      disabled: !hasGrid,
      checked: repositionMode === 'grid',
      onClick: () => setRepositionMode(repositionMode === 'grid' ? 'none' : 'grid'),
    },
    ...(hasUndo
      ? [{ label: 'Undo TMA edit', disabled: !hasSlide, onClick: () => void undoTmaGrid() }]
      : []),
    {},
    { label: 'Add TMA row above selected', disabled: !hasGrid, onClick: () => void addRowToGrid('before') },
    { label: 'Add TMA row below selected', disabled: !hasGrid, onClick: () => void addRowToGrid('after') },
    { label: 'Add TMA column before selected', disabled: !hasGrid, onClick: () => void addColumnToGrid('before') },
    { label: 'Add TMA column after selected', disabled: !hasGrid, onClick: () => void addColumnToGrid('after') },
    { label: 'Remove TMA row', disabled: !hasSelectedCore, onClick: confirmRemoveRow },
    { label: 'Remove TMA column', disabled: !hasSelectedCore, onClick: confirmRemoveColumn },
    {},
    {
      label: 'Mark core missing',
      disabled: !hasSelectedCore,
      checked: selectedCore?.missing ?? false,
      onClick: () => void toggleSelectedCoreMissing(),
    },
    { label: 'Relabel TMA grid...', disabled: !hasGrid, onClick: () => openTmaWindow('relabel') },
    { label: 'Reset TMA metadata', disabled: !hasGrid, onClick: confirmResetMetadata },
    { label: 'Delete TMA grid', disabled: !hasGrid, onClick: confirmDeleteGrid },
    {},
    {
      label: 'Show TMA grid',
      disabled: !hasSlide,
      checked: showGrid,
      onClick: () => toggleOverlay('tmaGrid'),
    },
    {
      label: 'Show TMA grid labels',
      disabled: !hasSlide,
      checked: showLabels,
      onClick: toggleShowTmaLabels,
    },
    {},
    { label: 'Show TMA measurements', disabled: !hasSlide, onClick: showTmaMeasurements },
    { label: 'Export TMA data (.qptma)...', disabled: !hasGrid, onClick: () => void triggerExportQptma() },
  ];
}
