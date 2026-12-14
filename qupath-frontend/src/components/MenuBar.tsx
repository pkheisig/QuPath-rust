// QuPath's main menu bar (File … Help). Items are QuPath's own command names; only the
// commands this build implements are listed.

import { useEffect, useRef, useState } from 'react';
import {
  handleUpdateButtonClick,
  reportError,
  stepSlide,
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
import { api } from '../api/client';
import { restoreEdit, saveAll, utility } from '../state/desktop';
import { createProject, addImages, isEditableProject } from '../projects';
import { useAutomationMenu } from '../automation';
import { useLayerMenus } from '../layers';
import { useTmaMenu, showTmaMeasurements } from '../tma';
import { useExtensionsMenu } from '../extensions';
import { useToolsMenu, useObjectsMenu } from '../objects';
import { closeFrontWindow, arrangeWindows } from './FxWindow';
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
  const layers = useLayerMenus();
  const hasSlide = useStore((s) => !!s.info);
  const editable = useStore((s) => isEditableProject(s.project));
  const hasProject = useStore((s) => !!s.project);
  const recents = useStore((s) => s.status?.recent_projects);
  const overlays = useStore((s) => s.overlays);
  const viewerOptions = useStore((s) => s.viewerOptions);
  const leftOpen = useStore((s) => s.leftOpen);
  const selectionMode = useStore((s) => s.selectionMode);
  const slideIndex = useStore((s) => s.slideIndex);
  const projectRev = useStore((s) => s.projectRev);
  const entries = useStore((s) => s.project?.entries);
  const loading = useStore((s) => s.projectLoading || s.saving);
  const leftTab = useStore((s) => s.leftTab);
  const pos = entries?.findIndex((e) => e.index === slideIndex) ?? -1;
  const [history, setHistory] = useState({ undo: false, redo: false });
  useEffect(() => {
    if (open !== 'Edit' || !hasSlide) return;
    let active = true;
    void api.history(slideIndex).then((h) => { if (active) setHistory(h); }).catch(reportError);
    return () => { active = false; };
  }, [open, hasSlide, slideIndex, projectRev]);

  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(null);
    };
    const esc = (e: KeyboardEvent) => {
      if (e.key === 'Escape') {
        e.preventDefault();
        ref.current?.querySelector<HTMLButtonElement>('.qp-menu.is-showing')?.focus();
        setOpen(null);
      } else if (e.key === 'Tab') setOpen(null);
    };
    const closeOnBlur = () => setOpen(null);
    window.addEventListener('blur', closeOnBlur);
    window.addEventListener('pointerdown', close, true);
    window.addEventListener('keydown', esc);
    return () => {
      window.removeEventListener('pointerdown', close, true);
      window.removeEventListener('keydown', esc);
      window.removeEventListener('blur', closeOnBlur);
    };
  }, [open]);

  const items: Record<MenuName, MenuEntry[]> = {
    File: [
      { label: 'Create project...', disabled: loading, onClick: () => void createProject() },
      { label: 'Open project...', disabled: loading, onClick: () => void pickProject() },
      { label: 'Add images...', disabled: loading || !editable, onClick: () => void addImages() },
      ...((recents?.length ?? 0) > 0 ? [{}] : []),
      ...(recents ?? []).slice(0, 10).map((p) => ({ label: projectLabel(p), onClick: () => void openProjectPath(p) })),
      {},
      { label: 'Save', disabled: !hasSlide || loading, onClick: () => void saveSlide() },
      { label: 'Save all', disabled: !hasProject || loading, onClick: () => void saveAll() },
    ],
    Edit: [
      { label: 'Undo annotation edit', disabled: !hasSlide || loading || !history.undo, onClick: () => void restoreEdit('undo') },
      { label: 'Redo annotation edit', disabled: !hasSlide || loading || !history.redo, onClick: () => void restoreEdit('redo') },
      {},
      { label: 'Preferences...', onClick: () => utility('preferences') },
    ],
    Tools: useToolsMenu(),
    View: [
      { label: 'Show analysis pane', checked: leftOpen, onClick: () => setState({ leftOpen: !leftOpen }) },
      {},
      { label: 'Brightness/Contrast', disabled: !hasSlide, onClick: () => toggleWindow('bc') },
      {},
      { label: 'Actual size', disabled: !hasSlide, onClick: () => viewerCmd.oneToOne() },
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
    Objects: useObjectsMenu(),
    TMA: useTmaMenu(),
    Measure: [
      { label: 'Show annotation measurements', disabled: !hasSlide, onClick: () => toggleWindow('measurements', 'annotations') },
      { label: 'Show detection measurements', disabled: !hasSlide, onClick: () => toggleWindow('measurements', 'cells') },
      { label: 'Show TMA measurements', disabled: !hasSlide, onClick: showTmaMeasurements },
    ],
    Automate: useAutomationMenu(),
    Analyze: [
      ...layers.analyze,
      { label: 'Cell detection...', disabled: !hasSlide, onClick: () => toggleWindow('cells') },
      { label: 'Tissue detection...', disabled: !hasSlide, onClick: () => toggleWindow('tissue') },
    ],
    Classify: [...layers.classify, { label: 'Load object classifier', disabled: !hasSlide, onClick: () => toggleWindow('classify') }],
    Extensions: useExtensionsMenu(),
    Window: [
      { label: 'Previous image', disabled: pos <= 0, onClick: () => stepSlide(-1) },
      { label: 'Next image', disabled: pos < 0 || pos + 1 >= (entries?.length ?? 0), onClick: () => stepSlide(1) },
      {},
      ...(['project', 'image', 'annotations', 'hierarchy', 'workflow'] as const).map((tab) => ({
        label: tab[0].toUpperCase() + tab.slice(1),
        checked: leftOpen && leftTab === tab,
        onClick: () => setState({ leftOpen: true, leftTab: tab }),
      })),
      {},
      { label: 'Cascade windows', disabled: !document.querySelector('.fx-window'), onClick: arrangeWindows },
      { label: 'Close window', disabled: !document.querySelector('.fx-window'), onClick: closeFrontWindow },
    ],
    Help: [
      { label: 'Keyboard shortcuts', onClick: () => utility('help') },
      { label: 'Show log', onClick: () => utility('log') },
      { label: 'Check for updates', onClick: () => void handleUpdateButtonClick() },
      {},
      { label: 'About QuPath-Rust', onClick: () => utility('about') },
    ],
  };

  return (
    <div className="qp-menubar" ref={ref} role="menubar" onKeyDown={(e) => {
      const current = (e.target as HTMLElement).closest('.qp-menu-wrap');
      const buttons = Array.from(ref.current!.querySelectorAll<HTMLButtonElement>('.qp-menu'));
      const i = buttons.findIndex((b) => b.parentElement === current);
      if (i < 0) return;
      if (e.key === 'ArrowRight' || e.key === 'ArrowLeft') {
        e.preventDefault();
        const next = (i + (e.key === 'ArrowRight' ? 1 : -1) + buttons.length) % buttons.length;
        buttons[next].focus();
        if (open) setOpen(MENUS[next]);
      }
    }}>
      {MENUS.map((m) => (
        <div key={m} className="qp-menu-wrap">
          <button
            type="button"
            role="menuitem"
            aria-haspopup="menu"
            aria-expanded={open === m}
            className={`qp-menu${open === m ? ' is-showing' : ''}`}
            onKeyDown={(e) => {
              if (['Enter', ' ', 'ArrowDown', 'ArrowUp'].includes(e.key)) {
                e.preventDefault();
                const wrap = e.currentTarget.parentElement;
                setOpen(m);
                requestAnimationFrame(() => {
                  const enabled = wrap?.querySelectorAll<HTMLButtonElement>('.qp-popup-item:enabled');
                  enabled?.[e.key === 'ArrowUp' ? enabled.length - 1 : 0]?.focus();
                });
              }
            }}
            onClick={(e) => { if (e.detail === 0) setOpen(m); }}
            onPointerDown={(e) => {
              if (e.button !== 0) return;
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
