import { useMemo, useState } from 'react';
import type { Annotation } from '../api/types';
import { Check, FxWindow } from '../components/FxWindow';
import { areaUm2, formatInt, formatNumber } from '../components/ui';
import { viewerCmd } from '../state/actions';
import { EMPTY, annKey, setState, toast, useStore } from '../state/store';
import { polylineLengthUm, ringArea } from '../viewer/geometry';
import { isAreaRoi, isOpenRoi, isPointRoi, resolveRoiType, roiTypeLabel } from '../viewer/roiTypes';
import { setToolSettings, useToolSettings } from '../viewer/toolSettings';
import { addAnnotation, updateAnnotation, updateRingsPreservingHoles } from './apiHelpers';
import {
  bufferPolygonRings,
  buildSpecifiedRoi,
  flipRings,
  scaleRings,
  simplifyAnnotationRings,
  translateRings,
} from './geometryOps';
import { getSelectedAnnotations, setSelectedIds, useSelectedIds } from './selection';
import { closeObjectWindow, useObjectWindows } from './windowState';

function useAvailableClasses(): { name: string; color: string }[] {
  const projectClasses = useStore((s) => s.project?.classes ?? EMPTY);
  const counts = useStore((s) => s.classCounts);
  return useMemo(() => {
    const map = new Map<string, { name: string; color: string }>();
    for (const c of projectClasses) map.set(c.name, { name: c.name, color: c.color });
    for (const c of counts) if (!map.has(c.name)) map.set(c.name, { name: c.name, color: c.color });
    return [...map.values()];
  }, [projectClasses, counts]);
}

function useSelectedAnnotationList(): Annotation[] {
  const annotations = useStore((s) => s.annotations);
  const selectedAnnotation = useStore((s) => s.selectedAnnotation);
  const selectedIds = useSelectedIds();
  return useMemo(() => {
    const ids = new Set(selectedIds.length > 0 ? selectedIds : selectedAnnotation ? [selectedAnnotation] : []);
    if (ids.size === 0) return [];
    return annotations.filter((a) => ids.has(annKey(a.id)));
  }, [annotations, selectedAnnotation, selectedIds]);
}

// ------------------------------------------------------------------ brush & wand options

function BrushWandOptionsWindow() {
  const brushRadius = useStore((s) => s.brushRadius);
  const brushMode = useStore((s) => s.brushMode);
  const wandTolerance = useToolSettings((s) => s.wandTolerance);
  const wandSigma = useToolSettings((s) => s.wandSigma);
  const wandRadiusPx = useToolSettings((s) => s.wandRadiusPx);

  const sliderStyle = { gridTemplateColumns: '104px 1fr 64px' } as const;

  return (
    <FxWindow
      title="Brush & wand options"
      onClose={() => closeObjectWindow('toolOptions')}
      width={336}
      initial={{ x: window.innerWidth - 366, y: 92 }}
      resizable={false}
    >
      <div className="fx-dialog-body fx-grid-form">
        <label>
          <span>Brush mode</span>
          <select
            className="fx-combo"
            value={brushMode}
            onChange={(e) => setState({ brushMode: e.target.value as 'add' | 'subtract_artefact' })}
          >
            <option value="add">Add region</option>
            <option value="subtract_artefact">Subtract from annotations</option>
          </select>
        </label>
        <div className="fx-slider-row" style={sliderStyle}>
          <span>Brush radius</span>
          <input
            className="fx-slider"
            type="range"
            min={2}
            max={120}
            step={1}
            value={brushRadius}
            aria-label="Brush radius"
            onChange={(e) => setState({ brushRadius: Number(e.target.value) })}
          />
          <input
            className="fx-text fx-num"
            type="number"
            min={2}
            max={120}
            value={brushRadius}
            aria-label="Brush radius px"
            onChange={(e) => {
              const v = Number(e.target.value);
              if (Number.isFinite(v)) setState({ brushRadius: Math.min(120, Math.max(2, Math.round(v))) });
            }}
          />
        </div>

        <hr className="fx-form-rule" />

        <div className="fx-slider-row" style={sliderStyle}>
          <span>Wand tolerance</span>
          <input
            className="fx-slider"
            type="range"
            min={2}
            max={140}
            step={1}
            value={wandTolerance}
            aria-label="Wand tolerance"
            onChange={(e) => setToolSettings({ wandTolerance: Number(e.target.value) })}
          />
          <input
            className="fx-text fx-num"
            type="number"
            min={2}
            max={140}
            value={wandTolerance}
            aria-label="Wand tolerance value"
            onChange={(e) => setToolSettings({ wandTolerance: Number(e.target.value) })}
          />
        </div>
        <div className="fx-slider-row" style={sliderStyle}>
          <span>Wand sigma</span>
          <input
            className="fx-slider"
            type="range"
            min={0}
            max={4}
            step={0.25}
            value={wandSigma}
            aria-label="Wand sigma"
            onChange={(e) => setToolSettings({ wandSigma: Number(e.target.value) })}
          />
          <input
            className="fx-text fx-num"
            type="number"
            min={0}
            max={4}
            step={0.25}
            value={wandSigma}
            aria-label="Wand sigma value"
            onChange={(e) => setToolSettings({ wandSigma: Number(e.target.value) })}
          />
        </div>
        <div className="fx-slider-row" style={sliderStyle}>
          <span>Wand radius</span>
          <input
            className="fx-slider"
            type="range"
            min={16}
            max={320}
            step={4}
            value={wandRadiusPx}
            aria-label="Wand radius"
            onChange={(e) => setToolSettings({ wandRadiusPx: Number(e.target.value) })}
          />
          <input
            className="fx-text fx-num"
            type="number"
            min={16}
            max={320}
            value={wandRadiusPx}
            aria-label="Wand radius px"
            onChange={(e) => setToolSettings({ wandRadiusPx: Number(e.target.value) })}
          />
        </div>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeObjectWindow('toolOptions')}>
            Close
          </button>
        </div>
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ annotation properties

function AnnotationPropertiesInner({ ann }: { ann: Annotation }) {
  const info = useStore((s) => s.info);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const classes = useAvailableClasses();
  const kind = resolveRoiType(ann);

  const [name, setName] = useState(ann.name ?? '');
  const [cls, setCls] = useState(ann.class_name ?? '');
  const [color, setColor] = useState(ann.color && ann.color.length === 7 ? ann.color : '#ffd700');
  const [colorEdited, setColorEdited] = useState(false);
  const [locked, setLocked] = useState(ann.locked);
  const [busy, setBusy] = useState(false);

  const vertexCount = ann.rings.reduce((acc, r) => acc + r.length, 0);
  const pw = info?.pixel_width_um ?? null;
  const ph = info?.pixel_height_um ?? null;

  const metricRow: [string, string] | null = isPointRoi(kind)
    ? null
    : isOpenRoi(kind)
      ? (() => {
          const len = polylineLengthUm(ann.rings[0] ?? [], pw, ph);
          return ['Length', `${formatNumber(len.value)} ${len.unit}`];
        })()
      : ['Area', areaUm2(ann.area_px, pw, ph)];

  const [x0, y0, x1, y1] = ann.bbox;
  const boundsText = `${formatInt(Math.round(x0))}, ${formatInt(Math.round(y0))} – ${formatInt(Math.round(x1))}, ${formatInt(Math.round(y1))} px`;

  const submit = async () => {
    setBusy(true);
    const trimmedCls = cls.trim();
    const matchedClassColor = classes.find((c) => c.name === trimmedCls)?.color;
    await updateAnnotation(ann.id, {
      name: name.trim() || null,
      class_name: trimmedCls || null,
      color: colorEdited ? color : matchedClassColor ?? (ann.color ?? undefined),
      locked,
      roi_type: kind,
    });
    setBusy(false);
    closeObjectWindow('properties');
  };

  return (
    <form
      className="fx-dialog-body fx-grid-form"
      onSubmit={(e) => {
        e.preventDefault();
        void submit();
      }}
    >
      <label>
        <span>Name</span>
        <input className="fx-text" value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <label>
        <span>Classification</span>
        <input
          className="fx-text"
          list="obj-prop-classes"
          value={cls}
          onChange={(e) => {
            setCls(e.target.value);
            const match = classes.find((c) => c.name === e.target.value);
            if (match && !colorEdited) setColor(match.color);
          }}
        />
        <datalist id="obj-prop-classes">
          {classes.map((c) => (
            <option key={c.name} value={c.name} />
          ))}
        </datalist>
      </label>
      <div style={{ display: 'grid', gridTemplateColumns: '130px 1fr', alignItems: 'center', gap: 10 }}>
        <span>Color</span>
        <span className="fx-cell-flex">
          <label className="fx-color" style={{ background: color }}>
            <input
              type="color"
              value={color}
              aria-label="Annotation color"
              onChange={(e) => {
                setColor(e.target.value);
                setColorEdited(true);
              }}
            />
          </label>
          <Check checked={locked} onChange={setLocked}>
            Locked
          </Check>
        </span>
      </div>

      <div className="fx-table-wrap">
        <table className="fx-table">
          <tbody>
            <tr>
              <td>Type</td>
              <td>{roiTypeLabel(kind)}</td>
            </tr>
            <tr>
              <td>Plane</td>
              <td>{`Z ${z + 1}, T ${t + 1}`}</td>
            </tr>
            <tr>
              <td>{isPointRoi(kind) ? 'Points' : 'Vertices'}</td>
              <td>{formatInt(vertexCount)}</td>
            </tr>
            {metricRow && (
              <tr>
                <td>{metricRow[0]}</td>
                <td>{metricRow[1]}</td>
              </tr>
            )}
            <tr>
              <td>Bounds</td>
              <td title={boundsText}>{boundsText}</td>
            </tr>
          </tbody>
        </table>
      </div>

      <div className="fx-button-row fx-end">
        <button type="button" className="fx-btn" onClick={() => closeObjectWindow('properties')}>
          Cancel
        </button>
        <button type="submit" className="fx-btn fx-default" disabled={busy}>
          Apply
        </button>
      </div>
    </form>
  );
}

function AnnotationPropertiesWindow() {
  const selected = useSelectedAnnotationList();
  const ann = selected[0] ?? null;
  if (!ann) {
    return (
      <FxWindow title="Annotation properties" onClose={() => closeObjectWindow('properties')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
        <div className="fx-dialog-body">
          <span className="fx-dim">No annotation selected</span>
          <div className="fx-button-row fx-end">
            <button type="button" className="fx-btn" onClick={() => closeObjectWindow('properties')}>
              Close
            </button>
          </div>
        </div>
      </FxWindow>
    );
  }
  return (
    <FxWindow title="Annotation properties" onClose={() => closeObjectWindow('properties')} width={340} initial={{ x: 380, y: 120 }} resizable={false}>
      <AnnotationPropertiesInner key={annKey(ann.id)} ann={ann} />
    </FxWindow>
  );
}

// ------------------------------------------------------------------ specify annotation

function SpecifyAnnotationWindow() {
  const info = useStore((s) => s.info);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const drawClass = useStore((s) => s.drawClass);
  const classes = useAvailableClasses();
  const calibrated = !!(info?.pixel_width_um && info?.pixel_height_um);

  const [shape, setShape] = useState<'rectangle' | 'ellipse' | 'line' | 'points'>('rectangle');
  const [unit, setUnit] = useState<'px' | 'um'>(calibrated ? 'um' : 'px');
  const ux0 = calibrated && info?.pixel_width_um ? info.pixel_width_um : 1;
  const uy0 = calibrated && info?.pixel_height_um ? info.pixel_height_um : 1;
  const [x, setX] = useState(() => (info ? String(Math.round((info.width / 2) * ux0)) : '0'));
  const [y, setY] = useState(() => (info ? String(Math.round((info.height / 2) * uy0)) : '0'));
  const [width, setWidth] = useState(calibrated ? '200' : '256');
  const [height, setHeight] = useState(calibrated ? '200' : '256');
  const [x2, setX2] = useState(() => (info ? String(Math.round((info.width / 2) * ux0 + (calibrated ? 200 : 256))) : '200'));
  const [y2, setY2] = useState(() => (info ? String(Math.round((info.height / 2) * uy0)) : '0'));
  const [centered, setCentered] = useState(true);
  const [name, setName] = useState('');
  const [cls, setCls] = useState(drawClass ?? '');
  const [busy, setBusy] = useState(false);

  if (!info) return null;
  const uLabel = unit === 'um' ? 'µm' : 'px';

  const switchUnit = (next: 'px' | 'um') => {
    if (next === unit || !info.pixel_width_um || !info.pixel_height_um) {
      setUnit(next);
      return;
    }
    const fx = next === 'um' ? info.pixel_width_um : 1 / info.pixel_width_um;
    const fy = next === 'um' ? info.pixel_height_um : 1 / info.pixel_height_um;
    const scaleStr = (s: string, f: number) => {
      const v = Number(s);
      return Number.isFinite(v) ? String(Number((v * f).toFixed(2))) : s;
    };
    setX((s) => scaleStr(s, fx));
    setY((s) => scaleStr(s, fy));
    setWidth((s) => scaleStr(s, fx));
    setHeight((s) => scaleStr(s, fy));
    setX2((s) => scaleStr(s, fx));
    setY2((s) => scaleStr(s, fy));
    setUnit(next);
  };

  const submit = async () => {
    const built = buildSpecifiedRoi({
      shape,
      x: Number(x),
      y: Number(y),
      width: Number(width),
      height: Number(height),
      x2: Number(x2),
      y2: Number(y2),
      centered,
      unit,
      pixelWidthUm: info.pixel_width_um,
      pixelHeightUm: info.pixel_height_um,
      imageWidth: info.width,
      imageHeight: info.height,
    });
    if (!built) {
      toast('Invalid annotation geometry', 'error');
      return;
    }
    setBusy(true);
    const created = await addAnnotation({
      roi_type: built.roiType,
      rings: built.rings,
      class_name: cls.trim() || null,
      name: name.trim() || null,
      z,
      t,
    });
    setBusy(false);
    if (created) {
      setSelectedIds([annKey(created.id)]);
      viewerCmd.showBBox(created.bbox);
      closeObjectWindow('specify');
    }
  };

  return (
    <FxWindow title="Specify annotation" onClose={() => closeObjectWindow('specify')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <label>
          <span>Shape</span>
          <select className="fx-combo" value={shape} onChange={(e) => setShape(e.target.value as typeof shape)}>
            <option value="rectangle">Rectangle</option>
            <option value="ellipse">Ellipse</option>
            <option value="line">Line</option>
            <option value="points">Point</option>
          </select>
        </label>
        {calibrated && (
          <label>
            <span>Units</span>
            <select className="fx-combo" value={unit} onChange={(e) => switchUnit(e.target.value as 'px' | 'um')}>
              <option value="um">µm</option>
              <option value="px">px</option>
            </select>
          </label>
        )}
        <label>
          <span>{shape === 'line' ? `X1 (${uLabel})` : `X (${uLabel})`}</span>
          <input className="fx-text fx-num" type="number" step="any" value={x} onChange={(e) => setX(e.target.value)} />
        </label>
        <label>
          <span>{shape === 'line' ? `Y1 (${uLabel})` : `Y (${uLabel})`}</span>
          <input className="fx-text fx-num" type="number" step="any" value={y} onChange={(e) => setY(e.target.value)} />
        </label>
        {(shape === 'rectangle' || shape === 'ellipse') && (
          <>
            <label>
              <span>{`Width (${uLabel})`}</span>
              <input className="fx-text fx-num" type="number" min={0} step="any" value={width} onChange={(e) => setWidth(e.target.value)} />
            </label>
            <label>
              <span>{`Height (${uLabel})`}</span>
              <input className="fx-text fx-num" type="number" min={0} step="any" value={height} onChange={(e) => setHeight(e.target.value)} />
            </label>
            <Check checked={centered} onChange={setCentered}>
              Center at X, Y
            </Check>
          </>
        )}
        {shape === 'line' && (
          <>
            <label>
              <span>{`X2 (${uLabel})`}</span>
              <input className="fx-text fx-num" type="number" step="any" value={x2} onChange={(e) => setX2(e.target.value)} />
            </label>
            <label>
              <span>{`Y2 (${uLabel})`}</span>
              <input className="fx-text fx-num" type="number" step="any" value={y2} onChange={(e) => setY2(e.target.value)} />
            </label>
          </>
        )}
        <hr className="fx-form-rule" />
        <label>
          <span>Name</span>
          <input className="fx-text" value={name} onChange={(e) => setName(e.target.value)} />
        </label>
        <label>
          <span>Classification</span>
          <input className="fx-text" list="specify-classes" value={cls} onChange={(e) => setCls(e.target.value)} />
          <datalist id="specify-classes">
            {classes.map((c) => (
              <option key={c.name} value={c.name} />
            ))}
          </datalist>
        </label>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeObjectWindow('specify')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy}>
            Create
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ select by class / type

function SelectByClassWindow() {
  const annotations = useStore((s) => s.annotations);
  const classes = useAvailableClasses();
  const [clsFilter, setClsFilter] = useState('__any__');
  const [roiFilter, setRoiFilter] = useState<'any' | 'area' | 'line' | 'polyline' | 'points'>('any');
  const [lockFilter, setLockFilter] = useState<'any' | 'unlocked' | 'locked'>('any');

  const classOptions = useMemo(() => {
    const names = new Set(classes.map((c) => c.name));
    for (const a of annotations) if (a.class_name) names.add(a.class_name);
    return [...names].sort();
  }, [classes, annotations]);

  const matches = useMemo(() => {
    return annotations.filter((a) => {
      if (clsFilter === '__none__' && a.class_name) return false;
      if (clsFilter !== '__any__' && clsFilter !== '__none__' && a.class_name !== clsFilter) return false;
      const kind = resolveRoiType(a);
      if (roiFilter === 'area' && !isAreaRoi(kind)) return false;
      if (roiFilter === 'line' && kind !== 'line') return false;
      if (roiFilter === 'polyline' && kind !== 'polyline') return false;
      if (roiFilter === 'points' && kind !== 'points') return false;
      if (lockFilter === 'unlocked' && a.locked) return false;
      if (lockFilter === 'locked' && !a.locked) return false;
      return true;
    });
  }, [annotations, clsFilter, roiFilter, lockFilter]);

  return (
    <FxWindow title="Select annotations" onClose={() => closeObjectWindow('selectByClass')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          setSelectedIds(matches.map((a) => annKey(a.id)));
          toast(`Selected ${matches.length} ${matches.length === 1 ? 'annotation' : 'annotations'}`);
          closeObjectWindow('selectByClass');
        }}
      >
        <label>
          <span>Classification</span>
          <select className="fx-combo" value={clsFilter} onChange={(e) => setClsFilter(e.target.value)}>
            <option value="__any__">Any</option>
            <option value="__none__">Unclassified</option>
            {classOptions.map((c) => (
              <option key={c} value={c}>
                {c}
              </option>
            ))}
          </select>
        </label>
        <label>
          <span>ROI type</span>
          <select className="fx-combo" value={roiFilter} onChange={(e) => setRoiFilter(e.target.value as typeof roiFilter)}>
            <option value="any">Any</option>
            <option value="area">Area</option>
            <option value="line">Line</option>
            <option value="polyline">Polyline</option>
            <option value="points">Points</option>
          </select>
        </label>
        <label>
          <span>Lock state</span>
          <select className="fx-combo" value={lockFilter} onChange={(e) => setLockFilter(e.target.value as typeof lockFilter)}>
            <option value="any">Any</option>
            <option value="unlocked">Unlocked</option>
            <option value="locked">Locked</option>
          </select>
        </label>
        <div className="fx-button-row">
          <span className="fx-dim fx-grow">{`${formatInt(matches.length)} matching`}</span>
          <button type="button" className="fx-btn" onClick={() => closeObjectWindow('selectByClass')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={matches.length === 0}>
            Select
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ set classification

function SetClassificationWindow() {
  const selected = useSelectedAnnotationList();
  const classes = useAvailableClasses();
  const [cls, setCls] = useState(selected[0]?.class_name ?? classes[0]?.name ?? '');
  const [busy, setBusy] = useState(false);

  const applyClass = async (rawClass: string) => {
    const targets = getSelectedAnnotations();
    if (targets.length === 0) return;
    setBusy(true);
    const trimmed = rawClass.trim();
    const matchColor = classes.find((c) => c.name === trimmed)?.color;
    for (const a of targets) {
      await updateAnnotation(a.id, {
        class_name: trimmed || null,
        color: matchColor,
        roi_type: resolveRoiType(a),
      });
    }
    setBusy(false);
    closeObjectWindow('setClass');
  };

  return (
    <FxWindow title="Set classification" onClose={() => closeObjectWindow('setClass')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          void applyClass(cls);
        }}
      >
        <label>
          <span>Classification</span>
          <input className="fx-text" list="set-cls-list" value={cls} onChange={(e) => setCls(e.target.value)} />
          <datalist id="set-cls-list">
            {classes.map((c) => (
              <option key={c.name} value={c.name} />
            ))}
          </datalist>
        </label>
        <div className="fx-button-row">
          <span className="fx-dim fx-grow">{`${selected.length} selected`}</span>
          <button
            type="button"
            className="fx-btn"
            disabled={busy || selected.length === 0}
            onClick={() => void applyClass('')}
          >
            Clear
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || selected.length === 0}>
            Apply
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ transform

function TransformAnnotationWindow() {
  const info = useStore((s) => s.info);
  const selected = useSelectedAnnotationList();
  const unlocked = selected.filter((a) => !a.locked);
  const calibrated = !!(info?.pixel_width_um && info?.pixel_height_um);
  const [unit, setUnit] = useState<'px' | 'um'>(calibrated ? 'um' : 'px');
  const [dx, setDx] = useState('0');
  const [dy, setDy] = useState('0');
  const [sx, setSx] = useState('1');
  const [sy, setSy] = useState('1');
  const [busy, setBusy] = useState(false);

  if (!info) return null;
  const uLabel = unit === 'um' ? 'µm' : 'px';

  const switchUnit = (next: 'px' | 'um') => {
    if (next === unit || !info.pixel_width_um || !info.pixel_height_um) {
      setUnit(next);
      return;
    }
    const fx = next === 'um' ? info.pixel_width_um : 1 / info.pixel_width_um;
    const fy = next === 'um' ? info.pixel_height_um : 1 / info.pixel_height_um;
    const scaleStr = (s: string, f: number) => {
      const v = Number(s);
      return Number.isFinite(v) ? String(Number((v * f).toFixed(2))) : s;
    };
    setDx((s) => scaleStr(s, fx));
    setDy((s) => scaleStr(s, fy));
    setUnit(next);
  };

  const applyTransform = async () => {
    if (unlocked.length === 0) return;
    const fx = unit === 'um' && info.pixel_width_um ? 1 / info.pixel_width_um : 1;
    const fy = unit === 'um' && info.pixel_height_um ? 1 / info.pixel_height_um : 1;
    const dxPx = (Number(dx) || 0) * fx;
    const dyPx = (Number(dy) || 0) * fy;
    const scaleX = Number(sx) || 1;
    const scaleY = Number(sy) || 1;
    if (scaleX <= 0 || scaleY <= 0) {
      toast('Scale must be positive', 'error');
      return;
    }
    setBusy(true);
    for (const a of unlocked) {
      let rings = a.rings;
      if (scaleX !== 1 || scaleY !== 1) rings = scaleRings(rings, scaleX, scaleY, info.width, info.height);
      if (dxPx !== 0 || dyPx !== 0) rings = translateRings(rings, dxPx, dyPx, info.width, info.height);
      await updateRingsPreservingHoles(a.id, rings, resolveRoiType(a));
    }
    setBusy(false);
    closeObjectWindow('transform');
  };

  const applyFlip = async (axis: 'x' | 'y') => {
    if (unlocked.length === 0) return;
    setBusy(true);
    for (const a of unlocked) {
      const rings = flipRings(a.rings, axis, info.width, info.height);
      await updateRingsPreservingHoles(a.id, rings, resolveRoiType(a));
    }
    setBusy(false);
  };

  return (
    <FxWindow title="Transform annotation" onClose={() => closeObjectWindow('transform')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          void applyTransform();
        }}
      >
        {calibrated && (
          <label>
            <span>Units</span>
            <select className="fx-combo" value={unit} onChange={(e) => switchUnit(e.target.value as 'px' | 'um')}>
              <option value="um">µm</option>
              <option value="px">px</option>
            </select>
          </label>
        )}
        <label>
          <span>{`Shift X (${uLabel})`}</span>
          <input className="fx-text fx-num" type="number" step="any" value={dx} onChange={(e) => setDx(e.target.value)} />
        </label>
        <label>
          <span>{`Shift Y (${uLabel})`}</span>
          <input className="fx-text fx-num" type="number" step="any" value={dy} onChange={(e) => setDy(e.target.value)} />
        </label>
        <label>
          <span>Scale X</span>
          <input className="fx-text fx-num" type="number" min={0.01} step="any" value={sx} onChange={(e) => setSx(e.target.value)} />
        </label>
        <label>
          <span>Scale Y</span>
          <input className="fx-text fx-num" type="number" min={0.01} step="any" value={sy} onChange={(e) => setSy(e.target.value)} />
        </label>
        <div className="fx-button-row">
          <button type="button" className="fx-btn" disabled={busy || unlocked.length === 0} onClick={() => void applyFlip('x')}>
            Flip horizontal
          </button>
          <button type="button" className="fx-btn" disabled={busy || unlocked.length === 0} onClick={() => void applyFlip('y')}>
            Flip vertical
          </button>
        </div>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeObjectWindow('transform')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || unlocked.length === 0}>
            Apply
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ simplify shape

function SimplifyShapeWindow() {
  const info = useStore((s) => s.info);
  const selected = useSelectedAnnotationList();
  const editable = selected.filter((a) => {
    const k = resolveRoiType(a);
    return !a.locked && (isAreaRoi(k) || k === 'polyline');
  });
  const calibrated = !!(info?.pixel_width_um && info?.pixel_height_um);
  const [tol, setTol] = useState(calibrated ? '2' : '4');
  const [busy, setBusy] = useState(false);

  const tolPx = (Number(tol) || 0) / (calibrated && info?.pixel_width_um ? info.pixel_width_um : 1);

  const previewCounts = useMemo(() => {
    let before = 0;
    let after = 0;
    for (const a of editable) {
      for (const r of a.rings) before += r.length;
      const simp = simplifyAnnotationRings(a.rings, resolveRoiType(a), Math.max(0, tolPx));
      for (const r of simp) after += r.length;
    }
    return { before, after };
  }, [editable, tolPx]);

  const submit = async () => {
    if (editable.length === 0 || tolPx <= 0) return;
    setBusy(true);
    for (const a of editable) {
      const kind = resolveRoiType(a);
      const simp = simplifyAnnotationRings(a.rings, kind, tolPx);
      if (simp.length > 0) await updateRingsPreservingHoles(a.id, simp, kind);
    }
    setBusy(false);
    closeObjectWindow('simplify');
  };

  return (
    <FxWindow title="Simplify shape" onClose={() => closeObjectWindow('simplify')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <label>
          <span>{`Tolerance (${calibrated ? 'µm' : 'px'})`}</span>
          <input className="fx-text fx-num" type="number" min={0.1} step="any" value={tol} onChange={(e) => setTol(e.target.value)} />
        </label>
        <div className="fx-button-row">
          <span className="fx-dim fx-grow">
            {editable.length > 0 ? `${formatInt(previewCounts.before)} → ${formatInt(previewCounts.after)} vertices` : 'No editable selection'}
          </span>
          <button type="button" className="fx-btn" onClick={() => closeObjectWindow('simplify')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || editable.length === 0 || tolPx <= 0}>
            Simplify
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ expand / erode

function ExpandErodeWindow() {
  const info = useStore((s) => s.info);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const selected = useSelectedAnnotationList();
  const areaTargets = selected.filter((a) => !a.locked && isAreaRoi(resolveRoiType(a)));
  const calibrated = !!(info?.pixel_width_um && info?.pixel_height_um);
  const [dist, setDist] = useState(calibrated ? '10' : '20');
  const [keepOriginal, setKeepOriginal] = useState(false);
  const [busy, setBusy] = useState(false);

  if (!info) return null;

  const submit = async () => {
    if (areaTargets.length === 0) return;
    const raw = Number(dist);
    if (!Number.isFinite(raw) || raw === 0) return;
    const pxScale = calibrated && info.pixel_width_um ? 1 / info.pixel_width_um : 1;
    const deltaPx = raw * pxScale;

    setBusy(true);
    let applied = 0;
    const createdIds: string[] = [];
    for (const a of areaTargets) {
      const parts = bufferPolygonRings(a.rings, deltaPx, info.width, info.height);
      if (parts.exteriors.length === 0 || parts.exteriors.every((r) => ringArea(r) <= 0)) {
        continue;
      }
      if (keepOriginal) {
        const created = await addAnnotation({
          roi_type: 'polygon',
          rings: [...parts.exteriors, ...parts.holes],
          class_name: a.class_name,
          name: a.name ? `${a.name} (${raw > 0 ? '+' : ''}${raw})` : null,
          color: a.color,
          z,
          t,
        });
        if (created) {
          createdIds.push(annKey(created.id));
          applied++;
        }
      } else {
        const updated = await updateAnnotation(a.id, { rings: [...parts.exteriors, ...parts.holes], roi_type: 'polygon' });
        if (updated) {
          applied++;
        }
      }
    }
    setBusy(false);
    if (applied === 0) {
      toast('Resulting area is empty', 'error');
      return;
    }
    if (createdIds.length > 0) setSelectedIds(createdIds);
    closeObjectWindow('buffer');
  };

  return (
    <FxWindow title="Expand / erode" onClose={() => closeObjectWindow('buffer')} width={330} initial={{ x: 380, y: 120 }} resizable={false}>
      <form
        className="fx-dialog-body fx-grid-form"
        onSubmit={(e) => {
          e.preventDefault();
          void submit();
        }}
      >
        <label>
          <span>{`Distance (${calibrated ? 'µm' : 'px'})`}</span>
          <input className="fx-text fx-num" type="number" step="any" value={dist} onChange={(e) => setDist(e.target.value)} />
        </label>
        <Check checked={keepOriginal} onChange={setKeepOriginal}>
          Keep original
        </Check>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={() => closeObjectWindow('buffer')}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || areaTargets.length === 0}>
            Apply
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ root mount

export function ObjectWindows() {
  const hasSlide = useStore((s) => !!s.info);
  const wins = useObjectWindows();
  if (!hasSlide) return null;

  return (
    <>
      {wins.toolOptions && <BrushWandOptionsWindow />}
      {wins.properties && <AnnotationPropertiesWindow />}
      {wins.specify && <SpecifyAnnotationWindow />}
      {wins.selectByClass && <SelectByClassWindow />}
      {wins.setClass && <SetClassificationWindow />}
      {wins.transform && <TransformAnnotationWindow />}
      {wins.simplify && <SimplifyShapeWindow />}
      {wins.buffer && <ExpandErodeWindow />}
    </>
  );
}
