import { useEffect, useState } from 'react';
import { api, type Preferences } from '../api/client';
import { reportError } from '../state/actions';
import { applyPreferences, utility } from '../state/desktop';
import { getState, setState, useStore } from '../state/store';
import { Check, FxWindow } from './FxWindow';

const titles = { preferences: 'Preferences', help: 'QuPath help', log: 'Log', about: 'About QuPath-Rust' };

function PreferencesForm() {
  const [values, set] = useState<Preferences>(() => {
    const { viewerOptions, brushRadius, fillAlpha } = getState();
    return { ...viewerOptions, brushRadius, fillAlpha };
  });
  const [busy, setBusy] = useState(false);
  async function save() {
    setBusy(true);
    try {
      applyPreferences(await api.savePreferences(values));
      if (getState().utility === 'preferences') utility(null);
    } catch (e) { reportError(e); }
    finally { setBusy(false); }
  }
  return <form className="fx-dialog-body" onSubmit={(e) => { e.preventDefault(); void save(); }}>
    {([['overview', 'Show slide overview'], ['location', 'Show cursor location'], ['scalebar', 'Show scalebar']] as const).map(([k, label]) =>
      <Check key={k} checked={values[k]} onChange={(v) => set({ ...values, [k]: v })}>{label}</Check>)}
    <label className="qp-pref">Brush radius (px)
      <input className="fx-field" type="number" min={1} max={512} required value={values.brushRadius || ''}
        onChange={(e) => set({ ...values, brushRadius: Number(e.target.value) })} />
    </label>
    <label className="qp-pref">Fill opacity
      <input className="qp-slider" type="range" min={0} max={1} step={0.01} value={values.fillAlpha}
        onChange={(e) => set({ ...values, fillAlpha: Number(e.target.value) })} />
    </label>
    <div className="fx-button-row">
      <button type="button" className="fx-btn" onClick={() => utility(null)}>Cancel</button>
      <button className="fx-btn fx-default" disabled={busy}>Apply</button>
    </div>
  </form>;
}

const help = [
  ['Open project', 'Ctrl / ⌘ O'],
  ['Save / save all', 'Ctrl / ⌘ S, Shift S'],
  ['Undo / redo annotation', 'Ctrl / ⌘ Z, Shift Z'],
  ['Previous / next image', '↑ / ↓'],
  ['Move, rectangle, ellipse', 'M, R, O'],
  ['Line, polygon, polyline', 'L, P, V'],
  ['Brush, wand, points', 'B, W, .'],
  ['Selection mode', 'Shift S'],
  ['Analysis pane', 'Shift A'],
  ['Brightness/Contrast', 'Shift C'],
  ['Channels', '1 – 9'],
  ['Annotations, names, detections', 'A, N, D'],
  ['Fill annotations / detections', 'Shift F / F'],
  ['Show TMA grid', 'G'],
  ['Close active window', 'Ctrl / ⌘ W'],
];

export function Utilities() {
  const kind = useStore((s) => s.utility);
  const log = useStore((s) => s.log);
  const status = useStore((s) => s.status);
  useEffect(() => {
    let active = true;
    void api.preferences().then((p) => {
      if (p && active) applyPreferences(p);
    }).catch(reportError);
    return () => { active = false; };
  }, []);
  if (!kind) return null;
  const width = kind === 'log' ? 580 : kind === 'help' ? 422 : 346;
  return <FxWindow key={kind} title={titles[kind]} onClose={() => utility(null)} width={width}
    height={kind === 'log' ? 350 : undefined} resizable={kind === 'log' || kind === 'help'}
    initial={{ x: (innerWidth - width) / 2, y: Math.max(70, (innerHeight - 430) / 2) }}>
    {kind === 'preferences' && <PreferencesForm />}
    {kind === 'about' && <div className="fx-dialog-body qp-copyable">
      <strong>QuPath-Rust {status?.version}</strong>
      <span>{status?.commit.slice(0, 10)}</span>
      <span>GNU General Public License v3.0 or later</span>
    </div>}
    {kind === 'help' && <table className="qp-shortcuts"><tbody>
      {help.map(([action, key]) => <tr key={action}><td>{action}</td><td>{key}</td></tr>)}
    </tbody></table>}
    {kind === 'log' && <>
      <div className="qp-log qp-copyable" role="log">
        <div>QuPath-Rust {status?.version} ({status?.commit.slice(0, 10)})</div>
        {log.map((entry) => <div key={entry.id} className={entry.tone}>{entry.text}</div>)}
      </div>
      <div className="fx-dialog-body"><button className="fx-btn" disabled={!log.length} onClick={() => setState({ log: [] })}>Clear log</button></div>
    </>}
  </FxWindow>;
}
