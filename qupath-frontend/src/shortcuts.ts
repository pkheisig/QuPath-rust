import {
  saveSlide,
  setTool,
  stepSlide,
  toggleChannel,
  toggleOverlay,
  toggleSelectionMode,
  toggleWindow,
} from './state/actions';
import { type OverlayToggles, type Tool, getState, setState } from './state/store';

// Accelerators as declared in QuPath's ToolManager / OverlayActions / CommonActions.
const TOOL_KEYS: Record<string, Tool> = {
  m: 'move',
  r: 'rectangle',
  o: 'ellipse',
  l: 'line',
  p: 'polygon',
  v: 'polyline',
  b: 'brush',
  w: 'wand',
  '.': 'points',
};

const OVERLAY_KEYS: Record<string, keyof OverlayToggles> = {
  a: 'annotations',
  n: 'names',
  g: 'tmaGrid',
  d: 'detections',
  f: 'fill',
  c: 'pixelClassification',
};

function isTyping(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  const tag = el.tagName;
  if (tag === 'TEXTAREA' || el.isContentEditable) return true;
  if (tag === 'INPUT') {
    const type = (el as HTMLInputElement).type;
    return !['range', 'checkbox', 'radio', 'color', 'button'].includes(type);
  }
  return tag === 'SELECT';
}

export function installShortcuts(): () => void {
  const onKey = (e: KeyboardEvent) => {
    if (e.defaultPrevented) return;
    const mod = e.metaKey || e.ctrlKey;
    if (mod && e.key.toLowerCase() === 's') {
      e.preventDefault();
      void saveSlide();
      return;
    }
    if (mod || e.altKey || isTyping(e.target)) return;
    if (getState().confirm) return;
    const key = e.key;
    const lower = key.length === 1 ? key.toLowerCase() : key;

    if (e.shiftKey) {
      if (lower === 'c') toggleWindow('bc');
      else if (lower === 's') toggleSelectionMode();
      else if (lower === 'a') setState((s) => ({ leftOpen: !s.leftOpen }));
      else if (lower === 'f') toggleOverlay('fillAnnotations');
      else return;
      e.preventDefault();
      return;
    }

    if (!getState().project) return;
    if (key === 'ArrowUp' || key === 'ArrowDown') {
      const el = e.target as HTMLElement | null;
      if (el?.getAttribute('role') === 'slider') return;
      e.preventDefault();
      stepSlide(key === 'ArrowUp' ? -1 : 1);
      return;
    }
    if (/^[1-9]$/.test(key)) {
      toggleChannel(Number(key) - 1);
      return;
    }
    if (lower in TOOL_KEYS) {
      setTool(TOOL_KEYS[lower]);
    } else if (lower in OVERLAY_KEYS) {
      toggleOverlay(OVERLAY_KEYS[lower]);
    } else {
      return;
    }
    e.preventDefault();
  };
  window.addEventListener('keydown', onKey);
  return () => window.removeEventListener('keydown', onKey);
}
