import { type ReactNode, useEffect, useRef, useState } from 'react';

let zTop = 100;
const windows = new Map<number, { close: () => void; move: (x: number, y: number) => void }>();

export function closeFrontWindow() {
  windows.get(Math.max(...windows.keys()))?.close();
}

export function arrangeWindows() {
  [...windows.keys()].sort((a, b) => a - b).forEach((z, i) => {
    const offset = (i % 8) * 28;
    windows.get(z)?.move(48 + offset, 76 + offset);
  });
}

/** A floating utility window drawn like a JavaFX stage with the platform's own title bar. */
export function FxWindow({
  title,
  onClose,
  children,
  width,
  height,
  initial,
  resizable = true,
}: {
  title: string;
  onClose: () => void;
  children: ReactNode;
  width: number;
  height?: number;
  initial: { x: number; y: number };
  resizable?: boolean;
}) {
  const [pos, setPos] = useState(() => ({
    x: Math.max(8, Math.min(initial.x, window.innerWidth - width - 8)),
    y: Math.max(8, Math.min(initial.y, window.innerHeight - 120)),
  }));
  const [z, setZ] = useState(() => ++zTop);
  const drag = useRef<{ dx: number; dy: number } | null>(null);

  useEffect(() => {
    windows.set(z, { close: onClose, move: (x, y) => setPos({
      x: Math.max(8, Math.min(x, innerWidth - width - 8)),
      y: Math.min(y, innerHeight - 80),
    }) });
    const onKey = (e: KeyboardEvent) => {
      if (!e.defaultPrevented && e.key === 'w' && (e.metaKey || e.ctrlKey) && z === Math.max(...windows.keys())) {
        e.preventDefault();
        onClose();
      }
    };
    window.addEventListener('keydown', onKey);
    return () => {
      windows.delete(z);
      window.removeEventListener('keydown', onKey);
    };
  }, [onClose, z, width]);

  return (
    <section
      className={`fx-window${resizable ? ' is-resizable' : ''}`}
      style={{ left: pos.x, top: pos.y, width, height, zIndex: z }}
      role="dialog"
      aria-label={title}
      onPointerDownCapture={() => z !== zTop && setZ(++zTop)}
    >
      <header
        className="fx-titlebar"
        onPointerDown={(e) => {
          if ((e.target as HTMLElement).closest('button')) return;
          e.currentTarget.setPointerCapture(e.pointerId);
          drag.current = { dx: e.clientX - pos.x, dy: e.clientY - pos.y };
        }}
        onPointerMove={(e) => {
          if (!drag.current) return;
          setPos({
            x: Math.min(Math.max(e.clientX - drag.current.dx, -width + 80), window.innerWidth - 80),
            y: Math.min(Math.max(e.clientY - drag.current.dy, 0), window.innerHeight - 28),
          });
        }}
        onPointerUp={() => (drag.current = null)}
      >
        {document.documentElement.classList.contains('is-mac') ? (
          <>
            <div className="traffic">
              <button type="button" className="tl tl-close" aria-label="Close" onClick={onClose} />
              <span className="tl tl-min" aria-hidden="true" />
              <span className="tl tl-max" aria-hidden="true" />
            </div>
            <span className="fx-title">{title}</span>
          </>
        ) : (
          <>
            <span className="win-title">{title}</span>
            <span className="win-caption" aria-hidden="true">
              <svg width="10" height="10" viewBox="0 0 10 10">
                <path d="M0 5.5h10" stroke="currentColor" />
              </svg>
            </span>
            <span className="win-caption" aria-hidden="true">
              <svg width="10" height="10" viewBox="0 0 10 10">
                <rect x="0.5" y="0.5" width="9" height="9" fill="none" stroke="currentColor" />
              </svg>
            </span>
            <button type="button" className="win-caption win-close" aria-label="Close" onClick={onClose}>
              <svg width="10" height="10" viewBox="0 0 10 10">
                <path d="M0.5 0.5l9 9M9.5 0.5l-9 9" stroke="currentColor" />
              </svg>
            </button>
          </>
        )}
      </header>
      <div className="fx-window-body">{children}</div>
    </section>
  );
}

export function Check({
  checked,
  onChange,
  children,
  disabled,
}: {
  checked: boolean;
  onChange: (v: boolean) => void;
  children?: ReactNode;
  disabled?: boolean;
}) {
  return (
    <label className={`fx-check${disabled ? ' is-disabled' : ''}`}>
      <input type="checkbox" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      <span className="fx-box" aria-hidden="true" />
      {children !== undefined && <span>{children}</span>}
    </label>
  );
}
