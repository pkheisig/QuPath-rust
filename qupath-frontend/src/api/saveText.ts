import { api } from './client';
import { toast } from '../state/store';

function native() {
  return (window as Window & { __QUPATH_DESKTOP__?: { headless: boolean } }).__QUPATH_DESKTOP__?.headless === false;
}

function download(url: string, name: string) {
  const link = document.createElement('a');
  link.href = url;
  link.download = name;
  document.body.appendChild(link);
  link.click();
  link.remove();
}

export async function saveText(name: string, content: string, mime: string): Promise<boolean> {
  const filename = name.replace(/[\\/:*?"<>|]/g, '_').replace(/^\.+/, '_');
  try {
    if (native()) return !!(await api.saveDocument(filename, content)).name;
    const url = URL.createObjectURL(new Blob([content], { type: mime }));
    download(url, filename);
    window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    return true;
  } catch (error) {
    toast(String(error), 'error');
    return false;
  }
}

export async function saveCsv(index: number, kind: 'annotations' | 'cells', name = kind + '.csv') {
  try {
    if (native()) await api.saveCsv(index, kind);
    else download(api.exportCsvUrl(index, kind), name);
  } catch (error) {
    toast(String(error), 'error');
  }
}
