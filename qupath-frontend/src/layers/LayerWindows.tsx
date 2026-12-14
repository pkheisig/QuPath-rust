import './layers.css';
import { useEffect, useMemo, useRef, useState } from 'react';
import type { ChannelHistogram, PathClass } from '../api/types';
import { FxWindow } from '../components/FxWindow';
import { formatInt } from '../components/ui';
import { toggleOverlay } from '../state/actions';
import { EMPTY, useStore } from '../state/store';
import { defaultThresholdForChannel } from './pixelMath';
import {
  addPixelRule,
  closeConnectionsWindow,
  closePixelClassifierWindow,
  disableConnections,
  disablePixelClassifier,
  removePixelRule,
  requestConnectionsCompute,
  resetPixelClassifier,
  setPixelEnabled,
  updateConnectionsConfig,
  updatePixelConfig,
  updatePixelRule,
  useLayersStore,
} from './store';
import type { ConnectionClassMode, ConnectionMethod, PixelClassTarget, PixelCombineMode, PixelRuleOp } from './types';

const CH_W = 300;
const CH_H = 88;
const IGNORE_VALUE = '__ignore__';
const FALLBACK_CLASSES: PathClass[] = [
  { name: 'Positive', color: '#22c55e' },
  { name: 'Negative', color: '#3b82f6' },
  { name: 'Tumor', color: '#ef4444' },
  { name: 'Stroma', color: '#f59e0b' },
];
const SIGMA_OPTIONS = [0, 0.5, 1, 2, 4] as const;
const LINE_WIDTH_OPTIONS = [1, 1.5, 2, 3] as const;

function typeMax(pixelType: string | undefined): number {
  const p = (pixelType ?? '').toLowerCase();
  if (p.includes('16')) return 65535;
  if (p.includes('float') || p.includes('32')) return 1;
  return 255;
}

function roundThreshold(v: number, span: number): number {
  if (!Number.isFinite(v)) return 0;
  if (span >= 100) return Math.round(v * 10) / 10;
  if (span >= 10) return Math.round(v * 100) / 100;
  return Math.round(v * 1000) / 1000;
}

function ThresholdHistogram({
  channelColor,
  hist,
  domain,
  threshold,
  op,
  accentColor,
  onChange,
}: {
  channelColor: string;
  hist: ChannelHistogram | undefined;
  domain: [number, number];
  threshold: number;
  op: PixelRuleOp;
  accentColor: string;
  onChange: (v: number) => void;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [d0, d1] = domain;
  const span = d1 - d0 || 1;

  const path = useMemo(() => {
    if (!hist || hist.bins.length === 0) return '';
    let peak = 0;
    for (const b of hist.bins) peak = Math.max(peak, Math.log1p(b));
    if (peak <= 0) return '';
    const hx = (v: number) => ((v - d0) / span) * CH_W;
    const bw = (hist.max - hist.min) / hist.bins.length;
    let d = `M${hx(hist.min).toFixed(2)} ${CH_H}`;
    hist.bins.forEach((b, i) => {
      const y = CH_H - (Math.log1p(b) / peak) * (CH_H - 4);
      d += ` L${hx(hist.min + i * bw).toFixed(2)} ${y.toFixed(2)} L${hx(hist.min + (i + 1) * bw).toFixed(2)} ${y.toFixed(2)}`;
    });
    return `${d} L${hx(hist.max).toFixed(2)} ${CH_H} Z`;
  }, [hist, d0, span]);

  const tx = Math.min(1, Math.max(0, (threshold - d0) / span)) * CH_W;
  const shadeX = op === '>=' ? tx : 0;
  const shadeW = op === '>=' ? CH_W - tx : tx;

  const startDrag = (e: React.PointerEvent<HTMLDivElement>) => {
    e.preventDefault();
    const el = ref.current;
    if (!el) return;
    el.setPointerCapture(e.pointerId);
    const apply = (clientX: number) => {
      const r = el.getBoundingClientRect();
      const frac = Math.min(1, Math.max(0, (clientX - r.left) / Math.max(1, r.width)));
      onChange(roundThreshold(d0 + frac * span, span));
    };
    apply(e.clientX);
    const onMove = (ev: PointerEvent) => apply(ev.clientX);
    const onUp = () => {
      el.removeEventListener('pointermove', onMove);
      el.removeEventListener('pointerup', onUp);
      el.removeEventListener('pointercancel', onUp);
    };
    el.addEventListener('pointermove', onMove);
    el.addEventListener('pointerup', onUp);
    el.addEventListener('pointercancel', onUp);
  };

  return (
    <div
      className="fx-chart"
      ref={ref}
      tabIndex={0}
      onPointerDown={startDrag}
      onKeyDown={(e) => {
        const delta = e.shiftKey ? span / 25 : span / 100;
        if (e.key === 'ArrowLeft' || e.key === 'ArrowDown') {
          e.preventDefault();
          onChange(roundThreshold(Math.max(d0, threshold - delta), span));
        } else if (e.key === 'ArrowRight' || e.key === 'ArrowUp') {
          e.preventDefault();
          onChange(roundThreshold(Math.min(d1, threshold + delta), span));
        }
      }}
      role="slider"
      aria-label="Channel threshold"
      aria-valuemin={d0}
      aria-valuemax={d1}
      aria-valuenow={threshold}
    >
      <svg viewBox={`0 0 ${CH_W} ${CH_H}`} preserveAspectRatio="none" aria-hidden="true">
        <rect x={shadeX} y={0} width={Math.max(0, shadeW)} height={CH_H} fill={accentColor} fillOpacity={0.14} />
        {[0.25, 0.5, 0.75].map((g) => (
          <line key={g} x1={g * CH_W} x2={g * CH_W} y1={0} y2={CH_H} className="fx-grid" />
        ))}
        {path && <path d={path} fill={channelColor} fillOpacity={0.5} stroke={channelColor} strokeWidth={0.8} />}
        <line x1={tx} x2={tx} y1={0} y2={CH_H} className="qp-layer-threshold-line" stroke={accentColor} />
      </svg>
    </div>
  );
}

function ClassTargetPicker({
  label,
  target,
  classes,
  onChange,
}: {
  label: string;
  target: PixelClassTarget;
  classes: PathClass[];
  onChange: (next: PixelClassTarget) => void;
}) {
  const options = useMemo(() => {
    const merged = classes.length > 0 ? [...classes] : [...FALLBACK_CLASSES];
    if (target.name && !merged.some((c) => c.name === target.name)) {
      merged.unshift({ name: target.name, color: target.color });
    }
    return merged;
  }, [classes, target.name, target.color]);

  return (
    <label>
      <span>{label}</span>
      <div className="qp-layer-target">
        {target.name !== null ? (
          <label className="fx-color" style={{ background: target.color }}>
            <input
              type="color"
              value={target.color.length === 7 ? target.color : '#22c55e'}
              aria-label={`${label} color`}
              onChange={(e) => onChange({ ...target, color: e.target.value })}
            />
          </label>
        ) : (
          <span className="fx-swatch" style={{ background: 'transparent', borderStyle: 'dashed' }} aria-hidden="true" />
        )}
        <select
          className="fx-combo"
          value={target.name ?? IGNORE_VALUE}
          onChange={(e) => {
            const v = e.target.value;
            if (v === IGNORE_VALUE) {
              onChange({ ...target, name: null });
            } else {
              const found = options.find((c) => c.name === v);
              onChange({ name: v, color: found?.color ?? target.color });
            }
          }}
        >
          <option value={IGNORE_VALUE}>Ignore*</option>
          {options.map((c) => (
            <option key={c.name} value={c.name}>
              {c.name}
            </option>
          ))}
        </select>
      </div>
    </label>
  );
}

function PixelClassifierWindow() {
  const info = useStore((s) => s.info);
  const channels = useStore((s) => s.channels);
  const histograms = useStore((s) => s.histograms);
  const projectClasses = useStore((s) => s.project?.classes ?? EMPTY);
  const showOverlay = useStore((s) => s.overlays.pixelClassification);

  const enabled = useLayersStore((s) => s.pixel.enabled);
  const config = useLayersStore((s) => s.pixel.config);
  const loading = useLayersStore((s) => s.pixel.loading);
  const error = useLayersStore((s) => s.pixel.error);
  const stats = useLayersStore((s) => s.pixel.stats);

  const availChannels = channels.length > 0 ? channels : (info?.channels ?? EMPTY);
  const [activeRuleId, setActiveRuleId] = useState<string>(() => config.rules[0]?.id ?? '');
  const [thresholdText, setThresholdText] = useState<string | null>(null);
  const [editedRule, setEditedRule] = useState(false);

  const activeRule = config.rules.find((r) => r.id === activeRuleId) ?? config.rules[0];

  useEffect(() => {
    if (activeRule && activeRule.id !== activeRuleId) {
      setActiveRuleId(activeRule.id);
    }
  }, [activeRule, activeRuleId]);

  // If histograms arrive after the window opened and the user hasn't touched or enabled yet, align default threshold.
  useEffect(() => {
    if (editedRule || enabled || !histograms || config.rules.length !== 1) return;
    const rule = config.rules[0];
    if (!rule) return;
    const hist = histograms.channels.find((h) => h.index === rule.channel);
    if (!hist) return;
    const ch = availChannels.find((c) => c.index === rule.channel);
    const next = defaultThresholdForChannel(hist, ch, info?.pixel_type);
    if (next !== rule.threshold) {
      updatePixelRule(rule.id, { threshold: next });
    }
  }, [histograms, editedRule, enabled, config.rules, availChannels, info?.pixel_type]);

  if (!info || !activeRule) return null;

  const activeCh = availChannels.find((c) => c.index === activeRule.channel) ?? availChannels[0];
  const activeHist = histograms?.channels.find((h) => h.index === activeRule.channel);
  const tmax = typeMax(info.pixel_type);
  const d0 = Math.min(activeHist?.min ?? 0, activeCh?.min ?? 0, activeRule.threshold);
  const d1 = Math.max(activeHist?.max ?? tmax, activeCh?.max ?? tmax, activeRule.threshold, d0 + 1);
  const span = d1 - d0;
  const digits = span < 10 ? 3 : span < 100 ? 1 : 0;
  const multi = config.rules.length > 1;
  const accentColor = config.above.name !== null ? config.above.color : '#0096c9';

  const matchedPct = stats && stats.totalPixels > 0 ? ((stats.matchedPixels / stats.totalPixels) * 100).toFixed(1) : null;

  return (
    <FxWindow
      title="Pixel thresholder"
      onClose={closePixelClassifierWindow}
      width={360}
      initial={{ x: Math.max(40, window.innerWidth - 396), y: 84 }}
      resizable={false}
    >
      <div className="qp-layer-body fx-grid-form">
        <ThresholdHistogram
          channelColor={activeCh?.color ?? '#0096c9'}
          hist={activeHist}
          domain={[d0, d1]}
          threshold={activeRule.threshold}
          op={activeRule.op}
          accentColor={accentColor}
          onChange={(v) => {
            setEditedRule(true);
            setThresholdText(null);
            updatePixelRule(activeRule.id, { threshold: v });
          }}
        />

        {!multi ? (
          <>
            <label>
              <span>Channel</span>
              <select
                className="fx-combo"
                value={activeRule.channel}
                onChange={(e) => {
                  const chIdx = Number(e.target.value);
                  const ch = availChannels.find((c) => c.index === chIdx);
                  const h = histograms?.channels.find((x) => x.index === chIdx);
                  const def = defaultThresholdForChannel(h, ch, info.pixel_type);
                  setEditedRule(true);
                  setThresholdText(null);
                  updatePixelRule(activeRule.id, { channel: chIdx, threshold: def });
                }}
              >
                {availChannels.map((c) => (
                  <option key={c.index} value={c.index}>
                    {c.name}
                  </option>
                ))}
              </select>
            </label>
            <div className="qp-layer-slider-row">
              <span>Threshold</span>
              <input
                className="fx-slider"
                type="range"
                min={d0}
                max={d1}
                step={span / 500}
                value={activeRule.threshold}
                aria-label="Threshold"
                onChange={(e) => {
                  setEditedRule(true);
                  setThresholdText(null);
                  updatePixelRule(activeRule.id, { threshold: roundThreshold(Number(e.target.value), span) });
                }}
              />
              <input
                className="fx-text fx-num"
                value={thresholdText ?? activeRule.threshold.toFixed(digits)}
                aria-label="Threshold value"
                onFocus={() => setThresholdText(activeRule.threshold.toFixed(digits))}
                onChange={(e) => setThresholdText(e.target.value)}
                onBlur={() => {
                  const v = Number(thresholdText);
                  if (thresholdText !== null && Number.isFinite(v)) {
                    setEditedRule(true);
                    updatePixelRule(activeRule.id, { threshold: v });
                  }
                  setThresholdText(null);
                }}
                onKeyDown={(e) => e.key === 'Enter' && (e.target as HTMLInputElement).blur()}
              />
            </div>
          </>
        ) : (
          <div className="qp-layer-rules">
            <label>
              <span>Match</span>
              <select
                className="fx-combo"
                value={config.combine}
                onChange={(e) => updatePixelConfig({ combine: e.target.value as PixelCombineMode })}
              >
                <option value="all">All rules (AND)</option>
                <option value="any">Any rule (OR)</option>
              </select>
            </label>
            {config.rules.map((r) => (
              <div
                key={r.id}
                className={`qp-layer-rule${r.id === activeRule.id ? ' is-active' : ''}`}
                onClick={() => {
                  setActiveRuleId(r.id);
                  setThresholdText(null);
                }}
              >
                <select
                  className="fx-combo"
                  value={r.channel}
                  aria-label="Rule channel"
                  onChange={(e) => {
                    const chIdx = Number(e.target.value);
                    const ch = availChannels.find((c) => c.index === chIdx);
                    const h = histograms?.channels.find((x) => x.index === chIdx);
                    setEditedRule(true);
                    updatePixelRule(r.id, {
                      channel: chIdx,
                      threshold: defaultThresholdForChannel(h, ch, info.pixel_type),
                    });
                  }}
                >
                  {availChannels.map((c) => (
                    <option key={c.index} value={c.index}>
                      {c.name}
                    </option>
                  ))}
                </select>
                <select
                  className="fx-combo"
                  value={r.op}
                  aria-label="Comparison"
                  onChange={(e) => {
                    setEditedRule(true);
                    updatePixelRule(r.id, { op: e.target.value as PixelRuleOp });
                  }}
                >
                  <option value=">=">≥</option>
                  <option value="<">&lt;</option>
                </select>
                <input
                  className="fx-text fx-num"
                  type="number"
                  step="any"
                  value={r.threshold}
                  aria-label="Rule threshold"
                  onChange={(e) => {
                    const v = Number(e.target.value);
                    if (Number.isFinite(v)) {
                      setEditedRule(true);
                      updatePixelRule(r.id, { threshold: v });
                    }
                  }}
                />
                <button
                  type="button"
                  className="fx-btn qp-layer-rule-rm"
                  aria-label="Remove rule"
                  onClick={(e) => {
                    e.stopPropagation();
                    removePixelRule(r.id);
                  }}
                >
                  ×
                </button>
              </div>
            ))}
          </div>
        )}

        {availChannels.length > 1 && config.rules.length < 4 && (
          <div className="qp-layer-rule-bar">
            <button type="button" className="fx-btn fx-btn-sm" onClick={addPixelRule}>
              + Channel rule
            </button>
          </div>
        )}

        <label>
          <span>Smoothing</span>
          <select
            className="fx-combo"
            value={config.sigma}
            onChange={(e) => updatePixelConfig({ sigma: Number(e.target.value) })}
          >
            {SIGMA_OPTIONS.map((s) => (
              <option key={s} value={s}>
                {s === 0 ? 'None' : `Gaussian σ = ${s} px`}
              </option>
            ))}
          </select>
        </label>

        <ClassTargetPicker
          label={multi ? 'Matched' : 'Above threshold'}
          target={config.above}
          classes={projectClasses}
          onChange={(above) => updatePixelConfig({ above })}
        />

        <ClassTargetPicker
          label={multi ? 'Unmatched' : 'Below threshold'}
          target={config.below}
          classes={projectClasses}
          onChange={(below) => updatePixelConfig({ below })}
        />

        <div className="qp-layer-slider-row">
          <span>Opacity</span>
          <input
            className="fx-slider"
            type="range"
            min={0.05}
            max={1}
            step={0.05}
            value={config.opacity}
            aria-label="Preview opacity"
            onChange={(e) => updatePixelConfig({ opacity: Number(e.target.value) })}
          />
          <span className="fx-num">{Math.round(config.opacity * 100)}%</span>
        </div>

        {error && <div className="qp-layer-warn">{error}</div>}
        {!error && enabled && !showOverlay && (
          <div className="qp-layer-readout">
            <span className="fx-dim">Hidden in toolbar</span>
            <button type="button" className="fx-btn fx-btn-sm" onClick={() => toggleOverlay('pixelClassification')}>
              Show
            </button>
          </div>
        )}
        {!error && enabled && showOverlay && (
          <div className="qp-layer-readout">
            <span className="fx-dim">Preview only (not saved)</span>
            <span>{loading ? 'Updating…' : matchedPct !== null ? `${matchedPct}% matched` : ''}</span>
          </div>
        )}

        <div className="qp-layer-footer">
          <button
            type="button"
            className="fx-btn"
            onClick={() => {
              setEditedRule(false);
              setThresholdText(null);
              resetPixelClassifier();
            }}
          >
            Reset
          </button>
          <div className="fx-button-row">
            <button type="button" className="fx-btn" onClick={closePixelClassifierWindow}>
              Close
            </button>
            {enabled ? (
              <button type="button" className="fx-btn" onClick={disablePixelClassifier}>
                Disable preview
              </button>
            ) : (
              <button
                type="button"
                className="fx-btn fx-default"
                disabled={availChannels.length === 0}
                onClick={() => setPixelEnabled(true)}
              >
                Enable preview
              </button>
            )}
          </div>
        </div>
      </div>
    </FxWindow>
  );
}

function ConnectionsWindow() {
  const info = useStore((s) => s.info);
  const showOverlay = useStore((s) => s.overlays.connections);

  const enabled = useLayersStore((s) => s.connections.enabled);
  const config = useLayersStore((s) => s.connections.config);
  const loading = useLayersStore((s) => s.connections.loading);
  const error = useLayersStore((s) => s.connections.error);
  const result = useLayersStore((s) => s.connections.result);

  const [distText, setDistText] = useState<string>(() => String(config.maxDistance));
  const [kText, setKText] = useState<string>(() => String(config.k));

  useEffect(() => {
    setDistText(String(config.maxDistance));
  }, [config.maxDistance]);

  useEffect(() => {
    setKText(String(config.k));
  }, [config.k]);

  if (!info) return null;

  const calibrated = !!(
    info.pixel_width_um &&
    info.pixel_width_um > 0 &&
    info.pixel_height_um &&
    info.pixel_height_um > 0
  );
  const unitLabel = calibrated ? 'µm' : 'px';
  const parsedDist = Number(distText);
  const distValid = Number.isFinite(parsedDist) && parsedDist > 0;

  const commitDistance = () => {
    const v = Number(distText);
    if (Number.isFinite(v) && v > 0) {
      updateConnectionsConfig({ maxDistance: v });
    } else {
      setDistText(String(config.maxDistance));
    }
  };

  const commitK = () => {
    const v = Math.round(Number(kText));
    if (Number.isFinite(v) && v >= 1 && v <= 16) {
      updateConnectionsConfig({ k: v });
    } else {
      setKText(String(config.k));
    }
  };

  const submit = (e: React.FormEvent) => {
    e.preventDefault();
    const v = Number(distText);
    const kv = Math.max(1, Math.min(16, Math.round(Number(kText) || config.k)));
    if (!Number.isFinite(v) || v <= 0) return;
    updateConnectionsConfig({ maxDistance: v, k: kv });
    requestConnectionsCompute();
  };

  return (
    <FxWindow
      title="Object connections"
      onClose={closeConnectionsWindow}
      width={344}
      initial={{ x: 380, y: 112 }}
      resizable={false}
    >
      <form className="qp-layer-body fx-grid-form" onSubmit={submit}>
        <label>
          <span>Method</span>
          <select
            className="fx-combo"
            value={config.method}
            onChange={(e) => updateConnectionsConfig({ method: e.target.value as ConnectionMethod })}
          >
            <option value="knn">k-Nearest neighbours</option>
            <option value="mutual_nn">Mutual nearest neighbours</option>
            <option value="radius">Fixed radius</option>
          </select>
        </label>

        {config.method !== 'radius' && (
          <label>
            <span>Neighbours (k)</span>
            <input
              className="fx-text fx-num"
              type="number"
              min={1}
              max={16}
              step={1}
              value={kText}
              onChange={(e) => setKText(e.target.value)}
              onBlur={commitK}
            />
          </label>
        )}

        <label>
          <span>Max distance</span>
          <div className="qp-layer-unit-field">
            <input
              className="fx-text fx-num"
              type="number"
              min={0.01}
              step="any"
              value={distText}
              onChange={(e) => setDistText(e.target.value)}
              onBlur={commitDistance}
            />
            <span className="qp-layer-unit">{unitLabel}</span>
          </div>
        </label>

        <label>
          <span>Class filter</span>
          <select
            className="fx-combo"
            value={config.classMode}
            onChange={(e) => updateConnectionsConfig({ classMode: e.target.value as ConnectionClassMode })}
          >
            <option value="all">All classes</option>
            <option value="same">Same class only</option>
            <option value="different">Different classes only</option>
          </select>
        </label>

        <label>
          <span>Line</span>
          <div className="qp-layer-line-ctrl">
            <label className="fx-color" style={{ background: config.color }}>
              <input
                type="color"
                value={config.color.length === 7 ? config.color : '#38d9ff'}
                aria-label="Connection line color"
                onChange={(e) => updateConnectionsConfig({ color: e.target.value })}
              />
            </label>
            <select
              className="fx-combo"
              value={config.lineWidth}
              aria-label="Connection line width"
              onChange={(e) => updateConnectionsConfig({ lineWidth: Number(e.target.value) })}
            >
              {LINE_WIDTH_OPTIONS.map((w) => (
                <option key={w} value={w}>
                  {w} px
                </option>
              ))}
            </select>
          </div>
        </label>

        {error && <div className="qp-layer-warn">{error}</div>}
        {!error && enabled && !showOverlay && (
          <div className="qp-layer-readout">
            <span className="fx-dim">Hidden in toolbar</span>
            <button type="button" className="fx-btn fx-btn-sm" onClick={() => toggleOverlay('connections')}>
              Show
            </button>
          </div>
        )}
        {!error && enabled && showOverlay && loading && (
          <div className="qp-layer-readout">
            <span className="fx-dim">Derived view (not saved)</span>
            <span>Computing…</span>
          </div>
        )}
        {!error && enabled && showOverlay && !loading && result && (
          result.truncated_objects ? (
            <div className="qp-layer-warn">
              Zoom in — over {formatInt(result.max_objects_limit)} objects in view
            </div>
          ) : result.viewport_object_count === 0 ? (
            <div className="qp-layer-readout">
              <span className="fx-dim">No detections in view</span>
            </div>
          ) : (
            <div className="qp-layer-readout">
              <span className="fx-dim">Derived view (not saved)</span>
              <span>
                {formatInt(result.edge_count)} edges{result.truncated_edges ? '+' : ''}
                {result.mean_distance !== null
                  ? `, mean ${result.mean_distance.toFixed(1)} ${result.unit === 'um' ? 'µm' : 'px'}`
                  : ''}
              </span>
            </div>
          )
        )}

        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={closeConnectionsWindow}>
            Close
          </button>
          {enabled && (
            <button type="button" className="fx-btn" onClick={disableConnections}>
              Disable
            </button>
          )}
          <button type="submit" className="fx-btn fx-default" disabled={!distValid || loading}>
            {enabled ? 'Recompute' : 'Compute'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

export function LayerWindows() {
  const hasSlide = useStore((s) => !!s.info);
  const pixelOpen = useLayersStore((s) => s.windows.pixel);
  const connOpen = useLayersStore((s) => s.windows.connections);

  if (!hasSlide) return null;
  return (
    <>
      {pixelOpen && <PixelClassifierWindow />}
      {connOpen && <ConnectionsWindow />}
    </>
  );
}
