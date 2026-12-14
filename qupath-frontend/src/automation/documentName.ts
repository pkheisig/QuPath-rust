// The native picker validates the suggested name before it opens.
export function documentName(name: string, kind: 'script' | 'workflow'): string {
  const clean = name.trim().replace(/[\\/:*?"<>|\p{Cc}]/gu, '_').replace(/^[. ]+/, '');
  const suffix = kind === 'workflow' ? /\.qpworkflow\.json$/i : /\.(groovy|qp|txt)$/i;
  const extension = clean.match(suffix)?.[0] ?? (kind === 'workflow' ? '.qpworkflow.json' : '.groovy');
  let stem = clean.replace(suffix, '').replace(/[. ]+$/, '') || kind;
  if (/^(con|prn|aux|nul|com[1-9]|lpt[1-9])(\.|$)/i.test(stem)) stem = '_' + stem;

  const encoder = new TextEncoder();
  let bytes = extension.length;
  let result = '';
  for (const char of stem) {
    bytes += encoder.encode(char).length;
    if (bytes > 255) break;
    result += char;
  }
  return result + extension;
}
