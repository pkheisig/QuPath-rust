// QuPath toolbar icons, reproduced from qupath.lib.gui.tools.IconFactory:
// IcoMoon / FontAwesome glyphs come from QuPath's own font files, and the
// programmatic JavaFX shapes are redrawn here with the same geometry (16 px).

import type { CSSProperties, ReactNode } from 'react';

const OBJECT = '#ff0000'; // PathPrefs.colorDefaultObjects
const DETECTION = 'rgba(20, 180, 120, 0.9)'; // IconFactory.DETECTION_COLOR
const TMA = 'rgb(102, 128, 230)'; // PathPrefs.colorTMA
const S = 16; // QuPathGUI.TOOLBAR_ICON_SIZE

function Glyph({ font, code, color, style }: { font: 'ico' | 'fa'; code: number; color?: string; style?: CSSProperties }) {
  return (
    <span className={`qp-glyph qp-${font}`} style={{ color, ...style }} aria-hidden="true">
      {String.fromCharCode(code)}
    </span>
  );
}

function Svg({ children }: { children: ReactNode }) {
  return (
    <svg className="qp-svg" width={S} height={S} viewBox={`0 0 ${S} ${S}`} aria-hidden="true">
      {children}
    </svg>
  );
}

const nodes = (pts: [number, number][], size = 2) =>
  pts.map(([x, y], i) => <rect key={i} x={x - size / 2} y={y - size / 2} width={size} height={size} fill={OBJECT} />);

export const Icons = {
  analysisPane: () => <Glyph font="ico" code={0xe90e} />,
  move: () => <Glyph font="ico" code={0xe90f} />,
  rectangle: () => (
    <Svg>
      <rect x={2} y={S / 5} width={S - 4} height={S - (2 * S) / 5} fill="none" stroke={OBJECT} strokeWidth={1} />
    </Svg>
  ),
  ellipse: () => (
    <Svg>
      <ellipse cx={8} cy={8} rx={6} ry={8 - S / 6} fill="none" stroke={OBJECT} strokeWidth={1} />
    </Svg>
  ),
  line: () => (
    <Svg>
      <path d="M2 14 L14 2" stroke={OBJECT} strokeWidth={1} fill="none" />
    </Svg>
  ),
  polygon: () => {
    const pts: [number, number][] = [
      [14, 3],
      [S / 3, 3],
      [2, 8],
      [2, 13],
      [14, 13],
      [10, 8],
    ];
    return (
      <Svg>
        <path d={`M${pts.map((p) => p.join(' ')).join(' L')} Z`} fill="none" stroke={OBJECT} strokeWidth={1} />
        {nodes(pts)}
      </Svg>
    );
  },
  polyline: () => {
    const pts: [number, number][] = [
      [14, S / 3],
      [S / 3, 2],
      [2, 14],
      [14, 14],
    ];
    return (
      <Svg>
        <path d={`M${pts.map((p) => p.join(' ')).join(' L')}`} fill="none" stroke={OBJECT} strokeWidth={1} />
        {nodes(pts)}
      </Svg>
    );
  },
  brush: () => (
    <Svg>
      <path
        d={`M8 0 Q${S / 8} 0 ${S / 3} 8 Q0 16 8 16 Q16 16 ${(S * 2) / 3} 8 Q${S - S / 8} 0 8 0 Z`}
        transform="rotate(30 8 8)"
        fill="none"
        stroke={OBJECT}
        strokeWidth={1}
      />
    </Svg>
  ),
  wand: () => <Glyph font="ico" code={0xe91c} color={OBJECT} />,
  points: () => {
    const r = 14 / 5;
    return (
      <Svg>
        {[
          [1 + 7, 1 + r],
          [1 + r, 1 + 14 - r],
          [1 + 14 - r, 1 + 14 - r],
        ].map(([cx, cy], i) => (
          <circle key={i} cx={cx} cy={cy} r={r} fill="none" stroke={OBJECT} strokeWidth={1} />
        ))}
      </Svg>
    );
  },
  selectionMode: () => (
    <Svg>
      <circle cx={8} cy={8} r={7.5} fill="none" stroke={OBJECT} strokeDasharray="3 3" opacity={0.5} />
      <text x={8} y={12.2} textAnchor="middle" className="qp-svg-text" fill={OBJECT}>
        S
      </text>
    </Svg>
  ),
  contrast: () => <Glyph font="ico" code={0xe906} />,
  zoomToFit: () => <Glyph font="ico" code={0xe91f} />,
  annotations: () => <Glyph font="ico" code={0xe901} color={OBJECT} />,
  fillAnnotations: () => (
    <span className="qp-stack" aria-hidden="true">
      <Glyph font="ico" code={0xe900} color={OBJECT} style={{ opacity: 0.5 }} />
      <Glyph font="ico" code={0xe901} color={OBJECT} />
    </span>
  ),
  names: () => (
    <span className="qp-text-icon" style={{ color: OBJECT }} aria-hidden="true">
      N
    </span>
  ),
  tmaGrid: () => <Glyph font="ico" code={0xe91b} color={TMA} />,
  detections: () => <Glyph font="ico" code={0xe908} color={DETECTION} />,
  fillDetections: () => (
    <span className="qp-stack" aria-hidden="true">
      <Glyph font="ico" code={0xe907} color={DETECTION} style={{ opacity: 0.75 }} />
      <Glyph font="ico" code={0xe908} color={DETECTION} />
    </span>
  ),
  connections: () => {
    const p: [number, number][] = [
      [2, 2],
      [14, 2],
      [2, 14],
      [14, 14],
      [8, 8],
    ];
    return (
      <Svg>
        <path
          d="M2 2 L14 2 L14 14 L2 14 L2 2 L8 8 L14 2 M8 8 L2 14 M8 8 L14 14"
          fill="none"
          stroke="currentColor"
          strokeWidth={1}
          opacity={0.4}
        />
        {p.map(([x, y], i) => (
          <circle key={i} cx={x} cy={y} r={2} fill="rgba(20, 180, 120, 0.75)" stroke={DETECTION} strokeWidth={1} />
        ))}
      </Svg>
    );
  },
  pixelClassification: () => (
    <span className="qp-text-icon" aria-hidden="true">
      C
    </span>
  ),
  table: () => <Glyph font="ico" code={0xe91a} />,
  scriptEditor: () => <Glyph font="fa" code={0xf121} />,
  viewer: () => <Glyph font="fa" code={0xf108} />,
  help: () => <Glyph font="fa" code={0xf059} />,
  log: () => <Glyph font="fa" code={0xf022} />,
  preferences: () => <Glyph font="fa" code={0xf013} />,
  refresh: () => <Glyph font="fa" code={0xf021} />,
};
