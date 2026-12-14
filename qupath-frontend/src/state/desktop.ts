import { flushPendingTmaSave } from '../tma/store';
import { api, type Preferences } from '../api/client';
import { loadAnnotations, reportError } from './actions';
import { type AppState, getState, setState, toast } from './store';

export function utility(utility: AppState['utility']) {
  setState({ utility });
}

export function applyPreferences(p: Preferences) {
  const { brushRadius, fillAlpha, ...viewerOptions } = p;
  setState({ brushRadius, fillAlpha, viewerOptions });
}

export async function restoreEdit(action: 'undo' | 'redo') {
  const s = getState();
  if (!s.info || s.projectLoading || s.saving || s.confirm) return;
  try {
    await api.restore(s.slideIndex, action);
    const now = getState();
    if (s.projectRev !== now.projectRev || s.slideIndex !== now.slideIndex) return;
    setState({ selectedAnnotation: null, hit: null, dirty: true });
    await loadAnnotations();
  } catch (e) {
    reportError(e);
  }
}

export async function saveAll() {
  const s = getState();
  if (!s.project || s.saving || s.projectLoading) return;
  setState({ saving: true });
  try {
    if (!await flushPendingTmaSave() || s.projectRev !== getState().projectRev) return;
    const { saved, dirty } = await api.saveAll();
    if (getState().projectRev !== s.projectRev) return;
    if (dirty) toast('Some images have newer unsaved edits', 'error');
    else toast(saved ? `Saved ${saved} ${saved === 1 ? 'image' : 'images'}` : 'No unsaved changes');
  } catch (e) {
    reportError(e);
  } finally {
    setState({ saving: false });
    if (getState().projectRev === s.projectRev && getState().info) await loadAnnotations();
  }
}
