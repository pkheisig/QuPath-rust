import { useSyncExternalStore } from 'react';
import { openClassic, reportError } from '../state/actions';
import { documentName } from './documentName';
import { api } from '../api/client';
import { getState, setState, toast } from '../state/store';
import {
  buildScriptFromSteps,
  getSlideHistory,
  makeSlideKey,
  parseWorkflowJson,
  serializeWorkflow,
} from './history';
import { executeScript, executeWorkflow } from './runtime';
import type { ConsoleEntry, RunResult, ScriptDiagnostic, ScriptTab, WorkflowStep } from './types';
import { validateScript } from './validator';

type Listener = () => void;

const STORAGE_KEY = 'qpr.automation.scripts.v1';

interface PersistedTabs {
  activeTabId: string;
  tabs: { id: string; name: string; content: string }[];
}

export interface AutomationState {
  editorOpen: boolean;
  interpreterOpen: boolean;
  workflowOpen: boolean;
  tabs: ScriptTab[];
  activeTabId: string;
  consoleEntries: ConsoleEntry[];
  lastDiagnostics: ScriptDiagnostic[];
  needsClassicHandoff: boolean;
  running: boolean;
  workflowName: string;
  workflowSteps: WorkflowStep[];
  workflowStepStatus: Record<string, 'idle' | 'running' | 'ok' | 'error'>;
  workflowError: string | null;
}

interface FsWritable {
  write(data: string): Promise<void>;
  close(): Promise<void>;
}

interface FsFileHandle {
  name: string;
  getFile(): Promise<File>;
  createWritable(): Promise<FsWritable>;
}

type WindowWithFs = Window & {
  showOpenFilePicker?: (opts?: unknown) => Promise<FsFileHandle[]>;
  showSaveFilePicker?: (opts?: unknown) => Promise<FsFileHandle>;
};

let tabSeq = 1;
let consoleSeq = 0;
let activeRunCtrl: AbortController | null = null;
const fileHandles = new Map<string, FsFileHandle>();

function createDefaultTab(): ScriptTab {
  return {
    id: 'tab-1',
    name: 'Untitled.groovy',
    content: '',
    savedContent: '',
  };
}

function loadInitialTabs(): { tabs: ScriptTab[]; activeTabId: string } {
  try {
    const raw = localStorage.getItem(STORAGE_KEY);
    if (raw) {
      const parsed = JSON.parse(raw) as Partial<PersistedTabs>;
      if (Array.isArray(parsed.tabs) && parsed.tabs.length > 0) {
        const tabs: ScriptTab[] = parsed.tabs
          .filter((t) => t && typeof t.id === 'string' && typeof t.name === 'string' && typeof t.content === 'string')
          .map((t) => ({
            id: t.id,
            name: t.name || 'Untitled.groovy',
            content: t.content,
            savedContent: t.content,
          }));
        if (tabs.length > 0) {
          tabSeq = tabs.length + 1;
          const active = tabs.some((t) => t.id === parsed.activeTabId) ? parsed.activeTabId! : tabs[0].id;
          return { tabs, activeTabId: active };
        }
      }
    }
  } catch {
    /* ignore storage issues */
  }
  const def = createDefaultTab();
  return { tabs: [def], activeTabId: def.id };
}

function persistTabs(tabs: ScriptTab[], activeTabId: string): void {
  try {
    const payload: PersistedTabs = {
      activeTabId,
      tabs: tabs.map((t) => ({ id: t.id, name: t.name, content: t.content })),
    };
    localStorage.setItem(STORAGE_KEY, JSON.stringify(payload));
  } catch {
    /* ignore storage quota errors */
  }
}

const initTabs = loadInitialTabs();

let autoState: AutomationState = {
  editorOpen: false,
  interpreterOpen: false,
  workflowOpen: false,
  tabs: initTabs.tabs,
  activeTabId: initTabs.activeTabId,
  consoleEntries: [],
  lastDiagnostics: [],
  needsClassicHandoff: false,
  running: false,
  workflowName: 'Workflow',
  workflowSteps: [],
  workflowStepStatus: {},
  workflowError: null,
};

const listeners = new Set<Listener>();

export function getAutomationState(): AutomationState {
  return autoState;
}

function setAutoState(
  patch: Partial<AutomationState> | ((s: AutomationState) => Partial<AutomationState>),
): void {
  const next = typeof patch === 'function' ? patch(autoState) : patch;
  autoState = { ...autoState, ...next };
  for (const l of listeners) l();
}

export function subscribeAutomation(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function useAutomationStore<T>(selector: (s: AutomationState) => T): T {
  return useSyncExternalStore(
    subscribeAutomation,
    () => selector(autoState),
    () => selector(autoState),
  );
}

// ------------------------------------------------------------------ console helpers

export function appendConsole(
  level: ConsoleEntry['level'],
  text: string,
  line?: number,
): void {
  const entry: ConsoleEntry = {
    id: ++consoleSeq,
    timestamp: Date.now(),
    level,
    text,
    line,
  };
  setAutoState((s) => ({
    consoleEntries: [...s.consoleEntries.slice(-299), entry],
  }));
}

export function clearConsole(): void {
  setAutoState({ consoleEntries: [], lastDiagnostics: [], needsClassicHandoff: false });
}

// ------------------------------------------------------------------ window controls

export function openScriptEditor(initial?: { name?: string; source?: string }): void {
  if (initial && initial.source !== undefined) {
    const id = `tab-${++tabSeq}`;
    const name = initial.name?.trim() || `Script_${tabSeq}.groovy`;
    const tab: ScriptTab = {
      id,
      name,
      content: initial.source,
      savedContent: '',
    };
    const nextTabs = [...autoState.tabs, tab];
    persistTabs(nextTabs, id);
    setAutoState({
      editorOpen: true,
      tabs: nextTabs,
      activeTabId: id,
      lastDiagnostics: [],
      needsClassicHandoff: false,
    });
    return;
  }
  setAutoState({ editorOpen: true });
}

export function closeScriptEditor(): void {
  setAutoState({ editorOpen: false });
}

export function openScriptInterpreter(): void {
  setAutoState({ interpreterOpen: true });
}

export function closeScriptInterpreter(): void {
  setAutoState({ interpreterOpen: false });
}

export function openWorkflowWindow(steps?: WorkflowStep[], name?: string): void {
  if (steps) {
    setAutoState({
      workflowOpen: true,
      workflowName: name?.trim() || 'Workflow',
      workflowSteps: steps.map((s) => ({ ...s })),
      workflowStepStatus: {},
      workflowError: null,
    });
    return;
  }
  setAutoState({ workflowOpen: true });
}

export function closeWorkflowWindow(): void {
  setAutoState({ workflowOpen: false });
}

export function showWorkflowHistory(): void {
  setState({ leftOpen: true, leftTab: 'workflow' });
}

export function getActiveSlideKey(): string | null {
  const s = getState();
  if (s.slideIndex < 0 || !s.info) return null;
  return makeSlideKey(s.project?.path, s.slideIndex, s.info.id);
}

export function openWorkflowFromHistory(): void {
  const key = getActiveSlideKey();
  const entries = getSlideHistory(key);
  if (entries.length === 0) {
    toast('No recorded commands on this slide');
    return;
  }
  const slideName = getState().info?.name ?? 'Workflow';
  openWorkflowWindow(
    entries.map((e) => ({
      id: e.id,
      name: e.name,
      summary: e.summary,
      command: e.command,
      params: e.params,
      timestamp: e.timestamp,
    })),
    slideName,
  );
}

export function createScriptFromHistory(): void {
  const key = getActiveSlideKey();
  const entries = getSlideHistory(key);
  if (entries.length === 0) {
    toast('No recorded commands on this slide');
    return;
  }
  const slideName = getState().info?.name ?? 'Slide';
  const source = buildScriptFromSteps(entries, `Generated from command history (${slideName})`);
  const safeBase = slideName.replace(/[^A-Za-z0-9._-]+/g, '_').replace(/\.[^.]+$/, '') || 'workflow';
  openScriptEditor({ name: `${safeBase}.groovy`, source });
}

// ------------------------------------------------------------------ script tab management

export function createNewTab(): void {
  const id = `tab-${++tabSeq}`;
  const tab: ScriptTab = {
    id,
    name: `Untitled_${tabSeq}.groovy`,
    content: '',
    savedContent: '',
  };
  const tabs = [...autoState.tabs, tab];
  persistTabs(tabs, id);
  setAutoState({ tabs, activeTabId: id, lastDiagnostics: [], needsClassicHandoff: false });
}

export function selectTab(id: string): void {
  if (!autoState.tabs.some((t) => t.id === id)) return;
  persistTabs(autoState.tabs, id);
  setAutoState({ activeTabId: id, lastDiagnostics: [], needsClassicHandoff: false });
}

export function updateTabContent(id: string, content: string): void {
  const tabs = autoState.tabs.map((t) => (t.id === id ? { ...t, content } : t));
  persistTabs(tabs, autoState.activeTabId);
  setAutoState({ tabs });
}

export function renameTab(id: string, name: string): void {
  const clean = name.trim();
  if (!clean) return;
  const finalName = documentName(clean, 'script');
  const tabs = autoState.tabs.map((t) => (t.id === id ? { ...t, name: finalName } : t));
  persistTabs(tabs, autoState.activeTabId);
  setAutoState({ tabs });
}

export function closeTab(id: string): void {
  fileHandles.delete(id);
  const remaining = autoState.tabs.filter((t) => t.id !== id);
  if (remaining.length === 0) {
    const def = createDefaultTab();
    persistTabs([def], def.id);
    setAutoState({ tabs: [def], activeTabId: def.id, lastDiagnostics: [], needsClassicHandoff: false });
    return;
  }
  const activeTabId = autoState.activeTabId === id ? remaining[remaining.length - 1].id : autoState.activeTabId;
  persistTabs(remaining, activeTabId);
  setAutoState({ tabs: remaining, activeTabId, lastDiagnostics: [], needsClassicHandoff: false });
}

export function insertSnippetIntoActiveTab(code: string): void {
  const cur = autoState.tabs.find((t) => t.id === autoState.activeTabId);
  if (!cur) return;
  const sep = cur.content.length === 0 || cur.content.endsWith('\n') ? '' : '\n';
  updateTabContent(cur.id, `${cur.content}${sep}${code}\n`);
}

// ------------------------------------------------------------------ script validation & execution

export function validateActiveScript(): void {
  const tab = autoState.tabs.find((t) => t.id === autoState.activeTabId);
  if (!tab) return;
  const app = getState();
  const res = validateScript(tab.content, {
    hasProject: !!app.project,
    hasSlide: !!app.info,
    slideLoading: app.infoLoading,
  });
  setAutoState({ lastDiagnostics: res.diagnostics, needsClassicHandoff: res.needsClassic });
  if (res.ok) {
    appendConsole(
      'ok',
      res.statementCount === 0
        ? 'Valid (empty script)'
        : `Valid (${res.statementCount} ${res.statementCount === 1 ? 'statement' : 'statements'})`,
    );
  } else {
    for (const d of res.diagnostics) {
      appendConsole('error', `Line ${d.line}:${d.col}: ${d.message}`, d.line);
    }
  }
}

export async function runActiveScript(): Promise<RunResult | null> {
  if (autoState.running) return null;
  const tab = autoState.tabs.find((t) => t.id === autoState.activeTabId);
  if (!tab) return null;

  const ctrl = new AbortController();
  activeRunCtrl = ctrl;
  setAutoState({ running: true, lastDiagnostics: [], needsClassicHandoff: false });
  appendConsole('info', `Running ${tab.name}...`);

  try {
    const res = await executeScript(tab.content, {
      signal: ctrl.signal,
      onLog: (level, text, line) => appendConsole(level, text, line),
    });
    setAutoState({
      running: false,
      lastDiagnostics: res.diagnostics,
      needsClassicHandoff: Boolean(res.needsClassic),
    });
    if (res.ok) {
      appendConsole(
        'ok',
        `Finished (${res.executedCount} ${res.executedCount === 1 ? 'statement' : 'statements'})`,
      );
    } else {
      for (const d of res.diagnostics) {
        const prefix = d.line > 0 ? `Line ${d.line}:${d.col}: ` : '';
        appendConsole(d.severity === 'warning' ? 'warn' : 'error', `${prefix}${d.message}`, d.line || undefined);
      }
    }
    return res;
  } finally {
    if (activeRunCtrl === ctrl) activeRunCtrl = null;
    setAutoState({ running: false });
  }
}

export function stopActiveRun(): void {
  activeRunCtrl?.abort();
}

// ------------------------------------------------------------------ workflow operations

export function setWorkflowSteps(steps: WorkflowStep[], name?: string): void {
  setAutoState((s) => ({
    workflowSteps: steps,
    workflowName: name !== undefined ? name : s.workflowName,
    workflowStepStatus: {},
    workflowError: null,
  }));
}

export function moveWorkflowStep(index: number, delta: -1 | 1): void {
  const steps = [...autoState.workflowSteps];
  const target = index + delta;
  if (target < 0 || target >= steps.length) return;
  const [item] = steps.splice(index, 1);
  steps.splice(target, 0, item);
  setWorkflowSteps(steps);
}

export function removeWorkflowStep(index: number): void {
  const steps = autoState.workflowSteps.filter((_, i) => i !== index);
  setWorkflowSteps(steps);
}

export async function runCurrentWorkflow(): Promise<RunResult | null> {
  if (autoState.running) return null;
  const steps = autoState.workflowSteps;
  if (steps.length === 0) return null;

  const ctrl = new AbortController();
  activeRunCtrl = ctrl;
  const initStatus: Record<string, 'idle' | 'running' | 'ok' | 'error'> = {};
  for (const s of steps) initStatus[s.id] = 'idle';
  setAutoState({ running: true, workflowStepStatus: initStatus, workflowError: null });

  try {
    const res = await executeWorkflow(steps, {
      signal: ctrl.signal,
      onStepChange: (index, status) => {
        const step = steps[index];
        if (!step) return;
        setAutoState((s) => ({
          workflowStepStatus: { ...s.workflowStepStatus, [step.id]: status },
        }));
      },
      onLog: (level, text, line) => appendConsole(level, text, line),
    });
    if (!res.ok) {
      const msg = res.diagnostics[0]?.message ?? 'Workflow failed.';
      setAutoState({ workflowError: msg });
      toast(msg, 'error');
    } else {
      toast(`Workflow completed (${res.executedCount} ${res.executedCount === 1 ? 'step' : 'steps'})`);
    }
    return res;
  } finally {
    if (activeRunCtrl === ctrl) activeRunCtrl = null;
    setAutoState({ running: false });
  }
}

// ------------------------------------------------------------------ file load / save helpers

function nativeApp() {
  return (window as Window & { __QUPATH_DESKTOP__?: { headless: boolean } }).__QUPATH_DESKTOP__?.headless === false;
}

function triggerTextDownload(filename: string, content: string, mime = 'text/plain;charset=utf-8'): void {
  const blob = new Blob([content], { type: mime });
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  document.body.removeChild(a);
  window.setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function pickFileFallback(accept: string): Promise<{ name: string; text: string } | null> {
  return new Promise((resolve) => {
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = accept;
    input.onchange = async () => {
      const file = input.files?.[0];
      if (!file) {
        resolve(null);
        return;
      }
      try {
        resolve({ name: file.name, text: await file.text() });
      } catch {
        resolve(null);
      }
    };
    input.click();
  });
}

export async function openScriptFromDisk(): Promise<void> {
  const win = window as WindowWithFs;
  if (typeof win.showOpenFilePicker === 'function') {
    try {
      const [handle] = await win.showOpenFilePicker({
        multiple: false,
        types: [
          {
            description: 'QuPath scripts',
            accept: { 'text/plain': ['.groovy', '.qp', '.txt'] },
          },
        ],
      });
      if (!handle) return;
      const file = await handle.getFile();
      const text = await file.text();
      const id = `tab-${++tabSeq}`;
      fileHandles.set(id, handle);
      const tab: ScriptTab = { id, name: file.name, content: text, savedContent: text };
      const tabs = [...autoState.tabs, tab];
      persistTabs(tabs, id);
      setAutoState({ editorOpen: true, tabs, activeTabId: id, lastDiagnostics: [], needsClassicHandoff: false });
      return;
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return;
    }
  }
  const picked = await pickFileFallback('.groovy,.qp,.txt');
  if (!picked) return;
  const id = `tab-${++tabSeq}`;
  const tab: ScriptTab = { id, name: picked.name, content: picked.text, savedContent: picked.text };
  const tabs = [...autoState.tabs, tab];
  persistTabs(tabs, id);
  setAutoState({ editorOpen: true, tabs, activeTabId: id, lastDiagnostics: [], needsClassicHandoff: false });
}

export async function saveActiveScriptToDisk(saveAs = false): Promise<boolean> {
  const tab = autoState.tabs.find((t) => t.id === autoState.activeTabId);
  if (!tab) return false;
  const filename = documentName(tab.name, 'script');
  const win = window as WindowWithFs;

  if (nativeApp()) {
    try {
      const result = await api.saveDocument(filename, tab.content);
      if (!result.name) return false;
      const tabs = autoState.tabs.map((t) => t.id === tab.id
        ? { ...t, name: result.name!, savedContent: tab.content } : t);
      persistTabs(tabs, autoState.activeTabId);
      setAutoState({ tabs });
      toast(`Saved ${result.name}`);
      return true;
    } catch (e) {
      reportError(e);
      return false;
    }
  }
  let handle = saveAs ? undefined : fileHandles.get(tab.id);
  if (!handle && typeof win.showSaveFilePicker === 'function') {
    try {
      handle = await win.showSaveFilePicker({
        suggestedName: filename,
        types: [
          {
            description: 'QuPath Groovy script',
            accept: { 'text/plain': ['.groovy'] },
          },
        ],
      });
      if (handle) fileHandles.set(tab.id, handle);
    } catch (e) {
      if (e instanceof DOMException && e.name === 'AbortError') return false;
    }
  }

  if (handle) {
    try {
      const writable = await handle.createWritable();
      await writable.write(tab.content);
      await writable.close();
      const nextName = handle.name || filename;
      const tabs = autoState.tabs.map((t) =>
        t.id === tab.id ? { ...t, name: nextName, savedContent: tab.content } : t,
      );
      persistTabs(tabs, autoState.activeTabId);
      setAutoState({ tabs });
      toast(`Saved ${nextName}`);
      return true;
    } catch (e) {
      toast(`Save failed: ${e instanceof Error ? e.message : String(e)}`, 'error');
      return false;
    }
  }

  triggerTextDownload(filename, tab.content);
  const tabs = autoState.tabs.map((t) =>
    t.id === tab.id ? { ...t, savedContent: tab.content } : t,
  );
  persistTabs(tabs, autoState.activeTabId);
  setAutoState({ tabs });
  toast(`Downloaded ${filename}`);
  return true;
}

export async function loadWorkflowFromDisk(): Promise<void> {
  const picked = await pickFileFallback('.json,.qpworkflow.json');
  if (!picked) return;
  const parsed = parseWorkflowJson(picked.text);
  if (!parsed.ok) {
    setAutoState({ workflowError: parsed.error });
    toast(parsed.error, 'error');
    return;
  }
  setWorkflowSteps(parsed.steps, parsed.name);
}

export async function saveWorkflowToDisk(): Promise<void> {
  const { workflowName, workflowSteps } = autoState;
  if (workflowSteps.length === 0) return;
  const filename = documentName(workflowName, 'workflow');
  const json = serializeWorkflow(workflowName, workflowSteps);
  if (nativeApp()) {
    try {
      const result = await api.saveDocument(filename, json);
      if (result.name) toast(`Saved ${result.name}`);
    } catch (e) { reportError(e); }
    return;
  }
  triggerTextDownload(filename, json, 'application/json;charset=utf-8');
  toast(`Saved ${filename}`);
}

// ------------------------------------------------------------------ explicit Classic QuPath handoff

async function executeClassicHandoff(tab: ScriptTab): Promise<void> {
  const filename = documentName(tab.name, 'script');
  let copied = false;
  try {
    if (navigator.clipboard && typeof navigator.clipboard.writeText === 'function') {
      await navigator.clipboard.writeText(tab.content);
      copied = true;
    }
  } catch {
    copied = false;
  }
  if (!copied) {
    if (nativeApp()) {
      try {
        const result = await api.saveDocument(filename, tab.content);
        if (!result.name) return;
      } catch (e) { reportError(e); return; }
    } else triggerTextDownload(filename, tab.content);
  }
  const launched = await openClassic();
  if (!launched) {
    appendConsole('error', 'Could not launch Classic QuPath.');
    return;
  }
  const delivery = copied ? 'Copied script to clipboard' : `Downloaded ${filename}`;
  const msg = `${delivery} and launched Classic QuPath. Paste or open the script in Classic Script Editor to run full Groovy.`;
  appendConsole('info', msg);
  toast(copied ? 'Copied script & launched Classic QuPath' : 'Downloaded script & launched Classic QuPath');
}

export function handoffActiveScriptToClassic(): void {
  const app = getState();
  if (!app.status?.classic_qupath_available) {
    appendConsole('error', 'Classic QuPath is not configured on this system.');
    toast('Classic QuPath is not configured', 'error');
    return;
  }
  const tab = autoState.tabs.find((t) => t.id === autoState.activeTabId);
  if (!tab) return;

  if (app.dirty) {
    toast('Save all changes before opening in Classic QuPath.', 'error');
    return;
  }
  void executeClassicHandoff(tab);
}
