export function formatInt(n: number): string {
  return n.toLocaleString('en-US');
}

export function formatNumber(v: number | string | null | undefined): string {
  if (v === null || v === undefined || v === '') return '–';
  if (typeof v === 'string') return v;
  if (!Number.isFinite(v)) return String(v);
  if (Number.isInteger(v)) return formatInt(v);
  const a = Math.abs(v);
  if (a >= 1000) return formatInt(Math.round(v));
  if (a >= 10) return v.toFixed(2);
  if (a >= 0.01) return v.toFixed(3);
  return v.toExponential(2);
}

export function formatCompact(n: number): string {
  if (n >= 1e6) return `${+(n / 1e6).toFixed(1)}M`;
  if (n >= 1e4) return `${+(n / 1e3).toFixed(1)}k`;
  return formatInt(n);
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  if (n < 1024 ** 2) return `${(n / 1024).toFixed(0)} KB`;
  if (n < 1024 ** 3) return `${(n / 1024 ** 2).toFixed(1)} MB`;
  return `${(n / 1024 ** 3).toFixed(2)} GB`;
}

export function areaUm2(areaPx: number, pw: number | null | undefined, ph: number | null | undefined): string {
  if (pw && ph) {
    const um2 = areaPx * pw * ph;
    if (um2 >= 1e6) return `${(um2 / 1e6).toFixed(2)} mm²`;
    return `${formatNumber(Math.round(um2))} µm²`;
  }
  return `${formatNumber(Math.round(areaPx))} px²`;
}
