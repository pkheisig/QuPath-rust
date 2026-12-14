// Main toolbar, item for item as built by qupath.lib.gui.ToolBarComponent (+ the ImageJ
// extension button and the QuPath-Rust update button).

import { type ReactNode, useEffect, useLayoutEffect, useRef, useState } from 'react';
import { openScriptEditor } from '../automation';
import { handleLayerOverlayToggle, useLayerToolbarState } from '../layers';
import { showTmaMeasurements } from '../tma';
import { useImageJMenu } from '../extensions';
import { utility } from '../state/desktop';
import microscope from '../assets/microscope.gif';
import { handleUpdateButtonClick, setTool, toggleOverlay, toggleSelectionMode, toggleViewerOption, toggleWindow, viewerCmd } from '../state/actions';
import { type OverlayToggles, type Tool, setState, useStore, useView } from '../state/store';
import { Icons } from './QuPathIcons';

const TOOLS: { id: Tool; label: string; icon: () => ReactNode; extended?: boolean }[] = [
  { id: 'move', label: 'Move', icon: Icons.move },
  { id: 'rectangle', label: 'Rectangle', icon: Icons.rectangle },
  { id: 'ellipse', label: 'Ellipse', icon: Icons.ellipse },
  { id: 'line', label: 'Line', icon: Icons.line, extended: true },
  { id: 'polygon', label: 'Polygon', icon: Icons.polygon },
  { id: 'polyline', label: 'Polyline', icon: Icons.polyline },
  { id: 'brush', label: 'Brush', icon: Icons.brush },
  { id: 'wand', label: 'Wand', icon: Icons.wand },
  { id: 'points', label: 'Points', icon: Icons.points },
];

const OVERLAYS: { key: keyof OverlayToggles; label: string; icon: () => ReactNode }[] = [
  { key: 'annotations', label: 'Show annotations', icon: Icons.annotations },
  { key: 'fillAnnotations', label: 'Fill annotations', icon: Icons.fillAnnotations },
  { key: 'names', label: 'Show names', icon: Icons.names },
  { key: 'tmaGrid', label: 'Show TMA grid', icon: Icons.tmaGrid },
  { key: 'detections', label: 'Show detections', icon: Icons.detections },
  { key: 'fill', label: 'Fill detections', icon: Icons.fillDetections },
  { key: 'connections', label: 'Show object connections', icon: Icons.connections },
  { key: 'pixelClassification', label: 'Show pixel classification', icon: Icons.pixelClassification },
];

function Btn({
  label,
  selected,
  disabled,
  onClick,
  children,
  extended,
  badge,
}: {
  label: string;
  selected?: boolean;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
  extended?: boolean;
  badge?: boolean;
}) {
  return (
    <button
      type="button"
      className={`qp-tb-btn${selected ? ' is-selected' : ''}`}
      title={label}
      aria-label={label}
      aria-pressed={selected}
      disabled={disabled}
      onClick={onClick}
    >
      <span className="qp-icon">{children}</span>
      {extended && <span className="qp-extended" aria-hidden="true" />}
      {badge && <span className="qp-badge" aria-hidden="true" />}
    </button>
  );
}

function Sep() {
  return <span className="qp-sep" aria-hidden="true" />;
}

export interface MenuEntry {
  label?: string;
  onClick?: () => void;
  disabled?: boolean;
  checked?: boolean;
}

export function Popup({ items, onClose }: { items: MenuEntry[]; onClose: () => void }) {
  const ref = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    const popup = ref.current!;
    const extra = popup.getBoundingClientRect().right - innerWidth + 4;
    if (extra > 0) popup.style.left = `${-extra}px`;
  }, []);
  return (
    <div className="qp-popup" role="menu" ref={ref} onKeyDown={(e) => {
      if (!['ArrowDown', 'ArrowUp', 'Home', 'End'].includes(e.key)) return;
      e.preventDefault();
      const enabled = Array.from(e.currentTarget.querySelectorAll<HTMLButtonElement>('button:enabled'));
      const i = enabled.indexOf(e.target as HTMLButtonElement);
      const next = e.key === 'Home' ? 0 : e.key === 'End' ? enabled.length - 1
        : (i + (e.key === 'ArrowDown' ? 1 : -1) + enabled.length) % enabled.length;
      enabled[next]?.focus();
    }}>
      {items.map((it, i) =>
        it.label === undefined ? (
          <div key={i} className="qp-popup-sep" role="separator" />
        ) : (
          <button
            key={i}
            type="button"
            role={it.checked === undefined ? 'menuitem' : 'menuitemcheckbox'}
            aria-checked={it.checked}
            className="qp-popup-item"
            disabled={it.disabled}
            onClick={() => {
              onClose();
              it.onClick?.();
            }}
          >
            <span className="qp-check">{it.checked ? '✓' : ''}</span>
            {it.label}
          </button>
        ),
      )}
    </div>
  );
}

function usePopup() {
  const [open, setOpen] = useState(false);
  const ref = useRef<HTMLDivElement>(null);
  useEffect(() => {
    if (!open) return;
    const close = (e: PointerEvent) => {
      if (!ref.current?.contains(e.target as Node)) setOpen(false);
    };
    const esc = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false);
    window.addEventListener('pointerdown', close, true);
    window.addEventListener('keydown', esc);
    return () => {
      window.removeEventListener('pointerdown', close, true);
      window.removeEventListener('keydown', esc);
    };
  }, [open]);
  return { open, setOpen, ref };
}

function MenuBtn({ label, icon, items }: { label: string; icon: ReactNode; items: MenuEntry[] }) {
  const { open, setOpen, ref } = usePopup();
  return (
    <div className="qp-menubtn-wrap" ref={ref}>
      <button
        type="button"
        className={`qp-tb-btn qp-menubtn${open ? ' is-showing' : ''}`}
        title={label}
        aria-label={label}
        aria-haspopup="menu"
        aria-expanded={open}
        onClick={() => setOpen(!open)}
      >
        <span className="qp-icon">{icon}</span>
        <span className="qp-arrow" aria-hidden="true" />
      </button>
      {open && <Popup items={items} onClose={() => setOpen(false)} />}
    </div>
  );
}

function MagnificationLabel() {
  const info = useStore((s) => s.info);
  const ds = useView((v) => v.ds);
  const full = info?.magnification ?? 1;
  const text = info ? `${(full / ds).toFixed(2)}x` : '1x';
  return (
    <button
      type="button"
      className="qp-mag"
      title="Magnification"
      onClick={() => {
        if (!info) return;
        const v = Number.parseFloat(window.prompt('Set magnification', (full / ds).toFixed(3)) ?? '');
        if (Number.isFinite(v) && v > 0) viewerCmd.setDownsample(full / v);
      }}
    >
      {text}
    </button>
  );
}

export function Toolbar() {
  const imageJ = useImageJMenu();
  const tool = useStore((s) => s.tool);
  const leftOpen = useStore((s) => s.leftOpen);
  const overlays = { ...useStore((s) => s.overlays), ...useLayerToolbarState() };
  const opacity = useStore((s) => s.overlayOpacity);
  const selectionMode = useStore((s) => s.selectionMode);
  const viewerOptions = useStore((s) => s.viewerOptions);
  const updateInfo = useStore((s) => s.updateInfo);
  const updateChecking = useStore((s) => s.updateChecking);
  const updateApplying = useStore((s) => s.updateApplying);
  const hasUpdate = !!updateInfo?.update_available;
  const updateLabel = updateApplying
    ? 'Updating...'
    : updateChecking
      ? 'Checking for updates...'
      : hasUpdate
        ? `Update available (${updateInfo.remote_commit.slice(0, 7)})`
        : 'Check for updates';
  const hasSlide = useStore((s) => !!s.info);

  return (
    <div className="qp-toolbar" role="toolbar" aria-label="Main toolbar">
      <Btn label="Show analysis pane" selected={leftOpen} onClick={() => setState({ leftOpen: !leftOpen })}>
        <Icons.analysisPane />
      </Btn>
      <Sep />
      {TOOLS.map(({ id, label, icon: I, extended }) => (
        <Btn key={id} label={label} selected={hasSlide && tool === id} onClick={() => setTool(id)} extended={extended}>
          <I />
        </Btn>
      ))}
      <Sep />
      <Btn label="Selection mode" selected={selectionMode} onClick={toggleSelectionMode}>
        <Icons.selectionMode />
      </Btn>
      <Sep />
      <Btn label="Brightness/Contrast" onClick={() => hasSlide && toggleWindow('bc')}>
        <Icons.contrast />
      </Btn>
      <Sep />
      <MagnificationLabel />
      <Btn label="Zoom to fit" onClick={() => viewerCmd.fit()}>
        <Icons.zoomToFit />
      </Btn>
      <Sep />
      {OVERLAYS.map(({ key, label, icon: I }) => (
        <Btn key={key} label={label} selected={overlays[key]} disabled={!hasSlide && (key === 'connections' || key === 'pixelClassification')}
          onClick={() => key === 'connections' || key === 'pixelClassification' ? handleLayerOverlayToggle(key) : toggleOverlay(key)}>
          <I />
        </Btn>
      ))}
      <input
        className="qp-slider"
        type="range"
        min={0}
        max={1}
        step={0.01}
        value={opacity}
        title="Overlay opacity"
        aria-label="Overlay opacity"
        onChange={(e) => setState({ overlayOpacity: Number(e.target.value) })}
      />
      <Sep />
      <MenuBtn
        label="Show measurements table"
        icon={<Icons.table />}
        items={[
          { label: 'Show annotation measurements', onClick: () => hasSlide && toggleWindow('measurements', 'annotations') },
          { label: 'Show detection measurements', onClick: () => hasSlide && toggleWindow('measurements', 'cells') },
          { label: 'Show TMA measurements', disabled: !hasSlide, onClick: showTmaMeasurements },
        ]}
      />
      <Btn label="Script editor" onClick={() => openScriptEditor()}>
        <Icons.scriptEditor />
      </Btn>
      <Sep />
      <MenuBtn
        label="Viewer"
        icon={<Icons.viewer />}
        items={[
          { label: 'Show slide overview', checked: viewerOptions.overview, onClick: () => toggleViewerOption('overview') },
          { label: 'Show cursor location', checked: viewerOptions.location, onClick: () => toggleViewerOption('location') },
          { label: 'Show scalebar', checked: viewerOptions.scalebar, onClick: () => toggleViewerOption('scalebar') },
        ]}
      />
      <Sep />
      <Btn label="Show help viewer" onClick={() => utility('help')} badge>
        <Icons.help />
      </Btn>
      <Btn label="Show log" onClick={() => utility('log')}>
        <Icons.log />
      </Btn>
      <Btn label="Preferences..." onClick={() => utility('preferences')}>
        <Icons.preferences />
      </Btn>
      <Sep />
      <MenuBtn
        label="ImageJ commands"
        icon={<img src={microscope} alt="" width={16} height={16} />}
        items={imageJ}
      />
      <span className="qp-spacer" />
      <Btn
        label={updateLabel}
        badge={hasUpdate}
        disabled={updateChecking || updateApplying}
        onClick={() => void handleUpdateButtonClick()}
      >
        <Icons.refresh />
      </Btn>
    </div>
  );
}
