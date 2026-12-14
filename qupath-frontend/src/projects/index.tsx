import { useEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { api } from '../api/client';
import type { Project } from '../api/types';
import { Check, FxWindow } from '../components/FxWindow';
import { applyProject, reportError, selectSlide } from '../state/actions';
import { getState, setState, toast, useStore } from '../state/store';
import { flushPendingTmaSave } from '../tma/store';
import {
  type ImageErrorItem,
  type InspectedImage,
  ProjectApiError,
  isEditableProject,
  projectEditApi,
} from './api';
import './projects.css';

// ------------------------------------------------------------------ local window store

interface ProjectUiState {
  createOpen: boolean;
  createPath: string;
  createBusy: boolean;
  addOpen: boolean;
  pickerUnavailable: boolean;
}

let uiState: ProjectUiState = {
  createOpen: false,
  createPath: '',
  createBusy: false,
  addOpen: false,
  pickerUnavailable: false,
};

const listeners = new Set<() => void>();

function setUi(patch: Partial<ProjectUiState>): void {
  uiState = { ...uiState, ...patch };
  for (const l of listeners) l();
}

function subscribeUi(l: () => void): () => void {
  listeners.add(l);
  return () => listeners.delete(l);
}

function useProjectUi<T>(selector: (s: ProjectUiState) => T): T {
  return useSyncExternalStore(subscribeUi, () => selector(uiState), () => selector(uiState));
}

// ------------------------------------------------------------------ helpers

function fileBaseName(p: string): string {
  const parts = p.split(/[\\/]/).filter(Boolean);
  return parts[parts.length - 1] ?? p;
}

function itemKey(it: Pick<InspectedImage, 'path' | 'series'>): string {
  return `${it.path}::${it.series}`;
}

function formatDims(w: number, h: number): string {
  return `${w.toLocaleString()} × ${h.toLocaleString()}`;
}

async function flushTmaBeforeSubmit(): Promise<boolean> {
  return await flushPendingTmaSave();
}

async function saveAllDirtySlides(): Promise<boolean> {
  if (!(await flushTmaBeforeSubmit())) return false;
  const start = getState();
  if (start.saving || start.projectLoading) return false;
  setState({ saving: true });
  try {
    const { dirty } = await api.saveAll();
    if (getState().projectRev !== start.projectRev) return false;
    if (dirty) {
      toast('Some images have newer unsaved edits', 'error');
      return false;
    }
    setState({ dirty: false });
    return true;
  } catch (e) {
    reportError(e);
    return false;
  } finally {
    setState({ saving: false });
  }
}

function applyUpdatedProject(project: Project, firstAddedIndex?: number): void {
  const prev = getState();
  if (prev.project && prev.project.path !== project.path) return;
  const prevSlideIndex = prev.slideIndex;
  const keepCurrent =
    prevSlideIndex >= 0 && project.entries.some((e) => e.index === prevSlideIndex);

  setState((s) => ({
    project,
    leftTab: 'project',
    status: s.status
      ? {
          ...s.status,
          current_project_path: project.path,
          recent_projects: [project.path, ...s.status.recent_projects.filter((p) => p !== project.path)].slice(0, 12),
        }
      : s.status,
  }));

  if (!keepCurrent && project.entries.length > 0) {
    const target = firstAddedIndex !== undefined ? firstAddedIndex : project.entries[0].index;
    void selectSlide(target);
  }
}

// ------------------------------------------------------------------ exported actions

async function createProjectInDir(dir: string): Promise<boolean> {
  const trimmed = dir.trim();
  if (!trimmed) {
    toast('Enter a folder path.', 'error');
    return false;
  }
  if (uiState.createBusy || getState().projectLoading || getState().saving) return false;
  setUi({ createBusy: true });
  setState({ projectLoading: true });
  try {
    if (!(await flushTmaBeforeSubmit())) {
      setUi({ createBusy: false });
      setState({ projectLoading: false });
      return false;
    }
    const created = await projectEditApi.createProject(trimmed);
    setUi({ createOpen: false, createPath: '', createBusy: false });
    applyProject(created);
    setState({ leftTab: 'project' });
    toast('Project created');
    return true;
  } catch (e) {
    setUi({ createBusy: false });
    setState({ projectLoading: false });
    if (e instanceof ProjectApiError && e.status === 409 && e.code === 'unsaved_changes') {
      setState({
        confirm: {
          question: 'Save unsaved changes before creating a new project?',
          action: 'Save all',
          run: () => {
            void (async () => {
              if (await saveAllDirtySlides()) {
                await createProjectInDir(trimmed);
              }
            })();
          },
        },
      });
      return false;
    }
    reportError(e);
    return false;
  }
}

async function runCreateFlow(): Promise<void> {
  if (uiState.createBusy || getState().projectLoading || getState().saving) return;
  setUi({ createBusy: true });
  try {
    const picked = await projectEditApi.pickFolder();
    setUi({ createBusy: false });
    if (picked.cancelled) return;
    if (picked.unavailable || !picked.path) {
      setUi({ createOpen: true, pickerUnavailable: true });
      return;
    }
    await createProjectInDir(picked.path);
  } catch (e) {
    setUi({ createBusy: false });
    reportError(e);
  }
}

export async function createProject(): Promise<void> {
  if (uiState.createBusy || getState().projectLoading || getState().saving) return;
  if (getState().dirty) {
    setState({
      confirm: {
        question: 'Save unsaved changes before creating a new project?',
        action: 'Save all',
        run: () => {
          void (async () => {
            if (await saveAllDirtySlides()) {
              await runCreateFlow();
            }
          })();
        },
      },
    });
    return;
  }
  await runCreateFlow();
}

export function addImages(): void {
  const proj = getState().project;
  if (!isEditableProject(proj)) {
    toast('Create or open a QuPath project first.', 'error');
    return;
  }
  setUi({ addOpen: true });
}

export { isEditableProject };

// ------------------------------------------------------------------ Create project fallback window

function CreateProjectWindow() {
  const path = useProjectUi((s) => s.createPath);
  const busy = useProjectUi((s) => s.createBusy);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    inputRef.current?.focus();
  }, []);

  const close = () => {
    if (!busy) setUi({ createOpen: false });
  };

  return (
    <FxWindow
      title="Create project"
      onClose={close}
      width={420}
      resizable={false}
      initial={{ x: Math.max(24, Math.round((window.innerWidth - 420) / 2)), y: 120 }}
    >
      <form
        className="qp-proj-form"
        onSubmit={(e) => {
          e.preventDefault();
          void createProjectInDir(path);
        }}
      >
        <label className="qp-proj-field">
          <span>Folder</span>
          <input
            ref={inputRef}
            className="fx-text"
            value={path}
            disabled={busy}
            placeholder="Folder path"
            spellCheck={false}
            onChange={(e) => setUi({ createPath: e.target.value })}
          />
        </label>
        <div className="fx-button-row fx-end">
          <button type="button" className="fx-btn" onClick={close} disabled={busy}>
            Cancel
          </button>
          <button type="submit" className="fx-btn fx-default" disabled={busy || !path.trim()}>
            {busy ? 'Creating' : 'Create'}
          </button>
        </div>
      </form>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ Add images window

function AddImagesWindow() {
  const projectPath = useStore((s) => s.project?.path ?? '');
  const [items, setItems] = useState<InspectedImage[]>([]);
  const [selected, setSelected] = useState<Record<string, boolean>>({});
  const [errors, setErrors] = useState<ImageErrorItem[]>([]);
  const [allowDuplicates, setAllowDuplicates] = useState(false);
  const [probing, setProbing] = useState(false);
  const [importing, setImporting] = useState(false);
  const [showPathInput, setShowPathInput] = useState(() => uiState.pickerUnavailable);
  const [manualPath, setManualPath] = useState('');

  // Reset staged list if user switches projects while window is open.
  useEffect(() => {
    setItems([]);
    setSelected({});
    setErrors([]);
  }, [projectPath]);

  const close = () => {
    if (!importing) setUi({ addOpen: false });
  };

  const inspectAndMerge = async (paths: string[]) => {
    const cleaned = paths.map((p) => p.trim()).filter(Boolean);
    if (cleaned.length === 0) return;
    const startProjectPath = getState().project?.path ?? '';
    setProbing(true);
    try {
      const res = await projectEditApi.inspectImages(cleaned);
      if ((getState().project?.path ?? '') !== startProjectPath) return;
      setItems((prev) => {
        const existing = new Set(prev.map(itemKey));
        const next = [...prev];
        for (const it of res.items) {
          const k = itemKey(it);
          if (!existing.has(k)) {
            existing.add(k);
            next.push(it);
          }
        }
        return next;
      });
      setSelected((prev) => {
        const next = { ...prev };
        for (const it of res.items) {
          const k = itemKey(it);
          if (!(k in next)) {
            next[k] = !it.duplicate || allowDuplicates;
          }
        }
        return next;
      });
      setErrors(res.errors);
    } catch (e) {
      reportError(e);
    } finally {
      setProbing(false);
    }
  };

  const handleChooseFiles = async () => {
    if (probing || importing) return;
    try {
      const picked = await projectEditApi.pickImages();
      if (picked.cancelled) return;
      if (picked.unavailable) {
        setUi({ pickerUnavailable: true });
        setShowPathInput(true);
        return;
      }
      if (picked.paths && picked.paths.length > 0) {
        await inspectAndMerge(picked.paths);
      }
    } catch (e) {
      reportError(e);
    }
  };

  const handleAddManualPath = () => {
    const raw = manualPath.trim();
    if (!raw) return;
    const parts = raw
      .split(/\r?\n/)
      .map((s) => s.trim())
      .filter(Boolean);
    setManualPath('');
    void inspectAndMerge(parts);
  };

  const hasDuplicates = useMemo(() => items.some((it) => it.duplicate), [items]);

  const selectableItems = useMemo(
    () => items.filter((it) => !it.duplicate || allowDuplicates),
    [items, allowDuplicates],
  );

  const checkedItems = useMemo(
    () => selectableItems.filter((it) => selected[itemKey(it)]),
    [selectableItems, selected],
  );

  const allChecked = selectableItems.length > 0 && checkedItems.length === selectableItems.length;

  const toggleAll = (v: boolean) => {
    setSelected((prev) => {
      const next = { ...prev };
      for (const it of selectableItems) next[itemKey(it)] = v;
      return next;
    });
  };

  const toggleAllowDuplicates = (v: boolean) => {
    setAllowDuplicates(v);
    setSelected((prev) => {
      const next = { ...prev };
      for (const it of items) {
        if (it.duplicate) next[itemKey(it)] = v;
      }
      return next;
    });
  };

  const executeImport = async () => {
    if (checkedItems.length === 0 || importing) return;
    const targetProjectPath = getState().project?.path ?? '';
    setImporting(true);
    try {
      if (!(await flushTmaBeforeSubmit())) return;
      if ((getState().project?.path ?? '') !== targetProjectPath) return;

      const res = await projectEditApi.addImages({
        images: checkedItems.map((it) => ({
          path: it.path,
          series: it.series,
          name: it.name,
        })),
        duplicate_policy: allowDuplicates ? 'allow' : 'skip',
      });

      if ((getState().project?.path ?? '') !== targetProjectPath) return;

      if (res.project && (getState().project?.path ?? '') === res.project.path) {
        applyUpdatedProject(res.project, res.added[0]?.index);
      }

      const addedCount = res.added.length;
      const skipCount = res.skipped_duplicates.length;
      const errCount = res.errors.length;

      if (addedCount > 0) {
        const noun = addedCount === 1 ? 'image' : 'images';
        const extras: string[] = [];
        if (skipCount > 0) extras.push(`${skipCount} skipped`);
        if (errCount > 0) extras.push(`${errCount} failed`);
        toast(extras.length > 0 ? `Imported ${addedCount} ${noun} (${extras.join(', ')})` : `Imported ${addedCount} ${noun}`);
        setUi({ addOpen: false });
      } else if (errCount > 0) {
        setErrors(res.errors);
        toast(res.errors[0].error, 'error');
      } else if (skipCount > 0) {
        toast('Selected images are already in the project.');
      }
    } catch (e) {
      if (e instanceof ProjectApiError && e.status === 409 && e.code === 'unsaved_changes') {
        setState({
          confirm: {
            question: 'Save unsaved changes before adding images?',
            action: 'Save all',
            run: () => {
              void (async () => {
                if (await saveAllDirtySlides()) {
                  await executeImport();
                }
              })();
            },
          },
        });
      } else {
        reportError(e);
      }
    } finally {
      setImporting(false);
    }
  };

  const handleImportClick = () => {
    if (checkedItems.length === 0 || importing) return;
    void executeImport();
  };

  return (
    <FxWindow
      title="Add images"
      onClose={close}
      width={520}
      height={390}
      initial={{ x: Math.max(24, Math.round((window.innerWidth - 520) / 2)), y: 96 }}
    >
      <div className="qp-proj-add">
        <div className="qp-proj-bar">
          <button
            type="button"
            className="fx-btn"
            onClick={() => void handleChooseFiles()}
            disabled={probing || importing}
          >
            {probing ? 'Reading...' : 'Choose files...'}
          </button>
          <button
            type="button"
            className="fx-btn"
            disabled={(items.length === 0 && errors.length === 0) || probing || importing}
            onClick={() => {
              setItems([]);
              setSelected({});
              setErrors([]);
            }}
          >
            Clear
          </button>
          <span className="fx-spacer" />
          {items.length > 0 && (
            <span className="fx-dim">
              {checkedItems.length} of {items.length}
            </span>
          )}
        </div>

        {showPathInput && (
          <div className="qp-proj-path-row">
            <input
              className="fx-text"
              value={manualPath}
              disabled={probing || importing}
              placeholder="Image path"
              aria-label="Image path"
              spellCheck={false}
              onChange={(e) => setManualPath(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter') {
                  e.preventDefault();
                  handleAddManualPath();
                }
              }}
            />
            <button
              type="button"
              className="fx-btn"
              disabled={!manualPath.trim() || probing || importing}
              onClick={handleAddManualPath}
            >
              Add
            </button>
          </div>
        )}

        <div className="fx-table-wrap fx-grow qp-proj-table-wrap">
          {items.length > 0 && (
            <table className="fx-table fx-select-table qp-proj-table">
              <thead>
                <tr>
                  <th className="fx-col-check">
                    <Check
                      checked={allChecked}
                      disabled={selectableItems.length === 0 || importing}
                      onChange={toggleAll}
                    />
                  </th>
                  <th>Image</th>
                  <th className="qp-proj-num">Size</th>
                  <th className="qp-proj-num">Ch</th>
                </tr>
              </thead>
              <tbody>
                {items.map((it) => {
                  const k = itemKey(it);
                  const blocked = it.duplicate && !allowDuplicates;
                  const checked = !blocked && !!selected[k];
                  return (
                    <tr
                      key={k}
                      className={blocked ? 'qp-proj-row-dup' : undefined}
                      onClick={() => {
                        if (!blocked && !importing) {
                          setSelected((prev) => ({ ...prev, [k]: !prev[k] }));
                        }
                      }}
                    >
                      <td className="fx-col-check" onClick={(e) => e.stopPropagation()}>
                        <Check
                          checked={checked}
                          disabled={blocked || importing}
                          onChange={(v) => setSelected((prev) => ({ ...prev, [k]: v }))}
                        />
                      </td>
                      <td title={it.path}>
                        {it.name}
                        {it.duplicate && <span className="qp-proj-dup-tag">Duplicate</span>}
                      </td>
                      <td className="qp-proj-num">{formatDims(it.width, it.height)}</td>
                      <td className="qp-proj-num">{it.n_channels}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          )}
        </div>

        {errors.length > 0 && (
          <div className="qp-proj-errors" role="alert">
            {errors.map((err, i) => (
              <div key={`${err.path}:${err.series ?? 0}:${i}`} className="qp-proj-error-row" title={`${err.path}: ${err.error}`}>
                {fileBaseName(err.path)}: {err.error}
              </div>
            ))}
          </div>
        )}

        <div className="qp-proj-footer">
          <div>
            {hasDuplicates && (
              <Check checked={allowDuplicates} disabled={importing} onChange={toggleAllowDuplicates}>
                Allow duplicates
              </Check>
            )}
          </div>
          <div className="fx-button-row fx-end">
            <button type="button" className="fx-btn" onClick={close} disabled={importing}>
              Cancel
            </button>
            <button
              type="button"
              className="fx-btn fx-default"
              disabled={checkedItems.length === 0 || importing || probing}
              onClick={handleImportClick}
            >
              {importing ? 'Importing' : 'Import'}
            </button>
          </div>
        </div>
      </div>
    </FxWindow>
  );
}

// ------------------------------------------------------------------ mounted host

export function ProjectWindows() {
  const createOpen = useProjectUi((s) => s.createOpen);
  const addOpen = useProjectUi((s) => s.addOpen);
  const canAdd = useStore((s) => isEditableProject(s.project));
  if (!createOpen && !(addOpen && canAdd)) return null;
  return (
    <>
      {createOpen && <CreateProjectWindow />}
      {addOpen && canAdd && <AddImagesWindow />}
    </>
  );
}
