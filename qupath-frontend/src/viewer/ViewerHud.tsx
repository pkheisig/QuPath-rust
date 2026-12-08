import { setPlane } from '../state/actions';
import { useStore, useView } from '../state/store';

function niceLength(target: number): number {
  const exp = Math.floor(Math.log10(target));
  const base = 10 ** exp;
  const m = target / base;
  return (m >= 5 ? 5 : m >= 2 ? 2 : 1) * base;
}

function formatUm(v: number): string {
  if (v >= 1000) return `${+(v / 1000).toFixed(2)} mm`;
  if (v >= 1) return `${+v.toFixed(0)} µm`;
  return `${+v.toFixed(2)} µm`;
}

function fmt(v: number): string {
  return v.toLocaleString('en-US', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
}

/** Scale bar, cursor location and z/t sliders drawn over the viewer, as in QuPath. */
export function ViewerHud() {
  const info = useStore((s) => s.info);
  const z = useStore((s) => s.z);
  const t = useStore((s) => s.t);
  const ds = useView((v) => v.ds);
  const cursor = useView((v) => v.cursor);
  const options = useStore((s) => s.viewerOptions);
  if (!info) return null;
  const pw = info.pixel_width_um;
  const ph = info.pixel_height_um;
  const unit = pw ? pw * ds : ds;
  const len = niceLength(100 * unit);
  const barW = len / unit;

  return (
    <>
      {options.scalebar && (
        <div className="hud-scalebar" aria-label="Scale bar">
          <span className="hud-scalebar-label">{pw ? formatUm(len) : `${len} px`}</span>
          <span className="hud-scalebar-line" style={{ width: barW }} />
        </div>
      )}
      {options.location && cursor && (
        <div className="viewer-overlay-box hud-location">
          {pw && ph ? `${fmt(cursor[0] * pw)} µm, ${fmt(cursor[1] * ph)} µm` : `${fmt(cursor[0])} px, ${fmt(cursor[1])} px`}
        </div>
      )}
      {(info.n_z > 1 || info.n_t > 1) && (
        <div className="viewer-overlay-box hud-dims">
          {info.n_z > 1 && (
            <label>
              <span>Z</span>
              <input type="range" min={0} max={info.n_z - 1} value={z} onChange={(e) => setPlane(Number(e.target.value), t)} />
              <output>{z + 1}</output>
            </label>
          )}
          {info.n_t > 1 && (
            <label>
              <span>T</span>
              <input type="range" min={0} max={info.n_t - 1} value={t} onChange={(e) => setPlane(z, Number(e.target.value))} />
              <output>{t + 1}</output>
            </label>
          )}
        </div>
      )}
    </>
  );
}
