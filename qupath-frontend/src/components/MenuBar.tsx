// QuPath's main menu bar (File … Help). Items are QuPath's own command names; only the
// commands this build implements are listed.

import { useEffect, useRef, useState } from 'react';
import {
  openClassic,
  openProjectPath,
  pickProject,
  saveSlide,
  toggleOverlay,
  toggleSelectionMode,
  toggleViewerOption,
  toggleWindow,
  viewerCmd,
} from '../state/actions';
import { setState, useStore } from '../state/store';
import { type MenuEntry, Popup } from './Toolbar';

function projectLabel(p: string): string {
  const parts = p.split(/[\\/]/).filter(Boolean);
  const file = parts[parts.length - 1] ?? p;
  return /\.qpproj$/i.test(file) && parts.length > 1 ? parts.slice(-2).join('/') : file;
}

const MENUS = ['File', 'Edit', 'Tools', 'View', 'Objects', 'TMA', 'Measure', 'Automate', 'Analyze', 'Classify', 'Extensions', 'Window', 'Help'] as const;
type MenuName = (typeof MENUS)[number];

export function MenuBar() {
  const [open, setOpen] = useState<MenuName | null>(null);
  const ref = useRef<HTMLDivElement>(null);
  const hasSlide = useStore((s) => !!s.info);
  const hasProject = useStore((s) => !!s.project);
  const recents = useStore((s) => s.status?.recent_projects);
  const overlays = useStore((s) => s.overlays);
  const viewerOptions = useStore((s) => s.viewerOptions);
  const leftOpen = useStore((s) => s.leftOpen);
  const selectionMode = useStore((s) => s.selectionMode);
  const classic = useStore((s) => s.status?.classic_qupath_available ?? false);

  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(null);
    };
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(null);
    window.addEventListener('pointerdown', close, true);
    window.addEventListener('keydown', esc);
    return () => {
      window.removeEventListener('pointerdown', close, true);
      window.removeEventListener('keydown', esc);
    };
  }, [open]);

  const items: Record<MenuName, MenuEntry[]> = {
    File: [
      { label: 'Open project...', onClick: () => void pickProject() },
      ...(recents ?? []).slice(0, 10).map((p) => ({ label: projectLabel(p), onClick: () => void openProjectPath(p) })),
      {},
      { label: 'Save', disabled: !hasSlide, onClick: () => void saveSlide() },
    ],
    Edit: [],
    Tools: [],
    View: [
      { label: 'Show analysis pane', checked: leftOpen, onClick: () => setState({ leftOpen: !leftOpen }) },
      {},
      { label: 'Brightness/Contrast', disabled: !hasSlide, onClick: () => toggleWindow('bc') },
      {},
      { label: 'Zoom to fit', disabled: !hasSlide, onClick: () => viewerCmd.fit() },
      {},
      { label: 'Show slide overview', checked: viewerOptions.overview, onClick: () => toggleViewerOption('overview') },
      { label: 'Show cursor location', checked: viewerOptions.location, onClick: () => toggleViewerOption('location') },
      { label: 'Show scalebar', checked: viewerOptions.scalebar, onClick: () => toggleViewerOption('scalebar') },
      {},
      { label: 'Selection mode', checked: selectionMode, onClick: toggleSelectionMode },
      {},
      { label: 'Show annotations', checked: overlays.annotations, onClick: () => toggleOverlay('annotations') },
      { label: 'Fill annotations', checked: overlays.fillAnnotations, onClick: () => toggleOverlay('fillAnnotations') },
      { label: 'Show names', checked: overlays.names, onClick: () => toggleOverlay('names') },
      { label: 'Show detections', checked: overlays.detections, onClick: () => toggleOverlay('detections') },
      { label: 'Fill detections', checked: overlays.fill, onClick: () => toggleOverlay('fill') },
      { label: 'Show cell nuclei', checked: overlays.nuclei, onClick: () => toggleOverlay('nuclei') },
    ],
    Objects: [],
    TMA: [],
    Measure: [
      { label: 'Show annotation measurements', disabled: !hasSlide, onClick: () => toggleWindow('measurements', 'annotations') },
      { label: 'Show detection measurements', disabled: !hasSlide, onClick: () => toggleWindow('measurements', 'cells') },
    ],
    Automate: [],
    Analyze: [
      { label: 'Cell detection...', disabled: !hasSlide, onClick: () => toggleWindow('cells') },
      { label: 'Tissue detection...', disabled: !hasSlide, onClick: () => toggleWindow('tissue') },
    ],
    Classify: [{ label: 'Load object classifier', disabled: !hasSlide, onClick: () => toggleWindow('classify') }],
    Extensions: classic ? [{ label: 'Open in QuPath', disabled: !hasProject, onClick: () => void openClassic() }] : [],
    Window: [],
    Help: [],
  };

  return (
    <div className="qp-menubar" ref={ref} role="menubar">
      {MENUS.map((m) => (
        <div key={m} className="qp-menu-wrap">
          <button
            type="button"
            role="menuitem"
            aria-haspopup="menu"
            aria-expanded={open === m}
            className={`qp-menu${open === m ? ' is-showing' : ''}`}
            onPointerDown={(e) => {
              e.preventDefault();
              setOpen(open === m ? null : m);
            }}
            onPointerEnter={() => open && open !== m && setOpen(m)}
          >
            {m}
          </button>
          {open === m && items[m].length > 0 && <Popup items={items[m]} onClose={() => setOpen(null)} />}
        </div>
      ))}
    </div>
  );
}
