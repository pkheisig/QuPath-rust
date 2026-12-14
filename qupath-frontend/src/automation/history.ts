import { useSyncExternalStore } from 'react';
import type { HistoryEntry, ScriptValue, SerializedWorkflow, WorkflowStep } from './types';

type Listener = () => void;

const MAX_HISTORY_PER_SLIDE = 200;
const COALESCE_WINDOW_MS = 4000;

let entrySeq = 0;
let recordingPauseDepth = 0;
const historyBySlide = new Map<string, HistoryEntry[]>();
const listeners = new Set<Listener>();
const EMPTY_HISTORY: HistoryEntry[] = [];

function emit(): void {
  for (const l of listeners) l();
}

export function subscribeHistory(listener: Listener): () => void {
  listeners.add(listener);
  return () => listeners.delete(listener);
}

export function makeSlideKey(projectPath: string | null | undefined, slideIndex: number, slideId?: string | null): string {
  const proj = projectPath?.trim() || '__standalone__';
  const idPart = slideId ? `:${slideId}` : '';
  return `${proj}#${slideIndex}${idPart}`;
}

export function getSlideHistory(slideKey: string | null): HistoryEntry[] {
  if (!slideKey) return EMPTY_HISTORY;
  return historyBySlide.get(slideKey) ?? EMPTY_HISTORY;
}

export function useSlideHistory(slideKey: string | null): HistoryEntry[] {
  return useSyncExternalStore(
    subscribeHistory,
    () => getSlideHistory(slideKey),
    () => EMPTY_HISTORY,
  );
}

export function isRecordingPaused(): boolean {
  return recordingPauseDepth > 0;
}

export async function withRecordingPaused<T>(fn: () => Promise<T> | T): Promise<T> {
  recordingPauseDepth++;
  try {
    return await fn();
  } finally {
    recordingPauseDepth = Math.max(0, recordingPauseDepth - 1);
  }
}

export interface RecordCommandInput {
  slideKey: string;
  slideIndex: number;
  slideName: string;
  name: string;
  summary: string;
  command: string;
  params: Record<string, ScriptValue>;
  coalesceKey?: string;
}

export function recordCommand(input: RecordCommandInput): HistoryEntry | null {
  if (recordingPauseDepth > 0) return null;
  const now = Date.now();
  const prevList = historyBySlide.get(input.slideKey) ?? [];
  const last = prevList[prevList.length - 1];

  if (
    input.coalesceKey &&
    last &&
    last.coalesceKey === input.coalesceKey &&
    now - last.timestamp <= COALESCE_WINDOW_MS
  ) {
    const updated: HistoryEntry = {
      ...last,
      summary: input.summary,
      command: input.command,
      params: input.params,
      timestamp: now,
    };
    const next = [...prevList.slice(0, -1), updated];
    historyBySlide.set(input.slideKey, next);
    emit();
    return updated;
  }

  const entry: HistoryEntry = {
    id: `hist-${++entrySeq}`,
    slideKey: input.slideKey,
    slideIndex: input.slideIndex,
    slideName: input.slideName,
    name: input.name,
    summary: input.summary,
    command: input.command,
    params: input.params,
    timestamp: now,
    coalesceKey: input.coalesceKey,
  };
  const next = prevList.length >= MAX_HISTORY_PER_SLIDE
    ? [...prevList.slice(prevList.length - MAX_HISTORY_PER_SLIDE + 1), entry]
    : [...prevList, entry];
  historyBySlide.set(input.slideKey, next);
  emit();
  return entry;
}

export function clearSlideHistory(slideKey: string): void {
  if (!historyBySlide.has(slideKey)) return;
  historyBySlide.delete(slideKey);
  emit();
}

export function resetAllHistory(): void {
  historyBySlide.clear();
  recordingPauseDepth = 0;
  emit();
}

// ------------------------------------------------------------------ script & workflow formatting

export function quoteGroovyString(s: string): string {
  const escaped = s
    .replace(/\\/g, '\\\\')
    .replace(/'/g, "\\'")
    .replace(/\r/g, '\\r')
    .replace(/\n/g, '\\n')
    .replace(/\t/g, '\\t');
  return `'${escaped}'`;
}

export function formatScriptValue(v: ScriptValue): string {
  if (v === null) return 'null';
  if (typeof v === 'string') return quoteGroovyString(v);
  if (typeof v === 'number') return Number.isFinite(v) ? String(v) : '0';
  if (typeof v === 'boolean') return v ? 'true' : 'false';
  if (Array.isArray(v)) return `[${v.map(formatScriptValue).join(', ')}]`;
  const pairs = Object.entries(v);
  if (pairs.length === 0) return '[:]';
  return `[${pairs.map(([k, val]) => `${/^[A-Za-z_][A-Za-z0-9_]*$/.test(k) ? k : quoteGroovyString(k)}: ${formatScriptValue(val)}`).join(', ')}]`;
}

export function buildScriptFromSteps(steps: Pick<WorkflowStep, 'command'>[], headerComment?: string): string {
  const lines: string[] = [];
  if (headerComment) {
    lines.push(`// ${headerComment}`);
  }
  for (const step of steps) {
    const cmd = step.command.trim();
    if (cmd) lines.push(cmd);
  }
  return `${lines.join('\n')}\n`;
}

export function serializeWorkflow(name: string, steps: WorkflowStep[]): string {
  const payload: SerializedWorkflow = {
    format: 'qupath-rust-workflow',
    version: 1,
    name: name.trim() || 'Workflow',
    steps: steps.map((s) => ({
      name: s.name,
      summary: s.summary,
      command: s.command,
      params: s.params,
    })),
  };
  return `${JSON.stringify(payload, null, 2)}\n`;
}

function isPlainScriptValue(v: unknown, depth = 0): v is ScriptValue {
  if (depth > 8) return false;
  if (v === null || typeof v === 'string' || typeof v === 'boolean') return true;
  if (typeof v === 'number') return Number.isFinite(v);
  if (Array.isArray(v)) return v.every((item) => isPlainScriptValue(item, depth + 1));
  if (typeof v === 'object') {
    return Object.values(v as Record<string, unknown>).every((item) => isPlainScriptValue(item, depth + 1));
  }
  return false;
}

export function parseWorkflowJson(text: string): { ok: true; name: string; steps: WorkflowStep[] } | { ok: false; error: string } {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch (e) {
    return { ok: false, error: `Invalid workflow JSON: ${e instanceof Error ? e.message : String(e)}` };
  }
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) {
    return { ok: false, error: 'Workflow file must contain a JSON object.' };
  }
  const obj = raw as Record<string, unknown>;
  if (obj.format !== 'qupath-rust-workflow' || obj.version !== 1) {
    return { ok: false, error: 'Unsupported workflow format or version (expected qupath-rust-workflow v1).' };
  }
  if (!Array.isArray(obj.steps)) {
    return { ok: false, error: 'Workflow file is missing a steps array.' };
  }
  const name = typeof obj.name === 'string' && obj.name.trim() ? obj.name.trim() : 'Workflow';
  const steps: WorkflowStep[] = [];
  for (let i = 0; i < obj.steps.length; i++) {
    const item = obj.steps[i];
    if (!item || typeof item !== 'object' || Array.isArray(item)) {
      return { ok: false, error: `Workflow step ${i + 1} must be an object.` };
    }
    const rec = item as Record<string, unknown>;
    if (typeof rec.command !== 'string' || !rec.command.trim()) {
      return { ok: false, error: `Workflow step ${i + 1} is missing a command string.` };
    }
    const stepName = typeof rec.name === 'string' && rec.name.trim() ? rec.name.trim() : `Step ${i + 1}`;
    const summary = typeof rec.summary === 'string' ? rec.summary : rec.command.trim();
    const params: Record<string, ScriptValue> = {};
    if (rec.params !== undefined) {
      if (!rec.params || typeof rec.params !== 'object' || Array.isArray(rec.params)) {
        return { ok: false, error: `Workflow step ${i + 1} params must be an object.` };
      }
      for (const [k, v] of Object.entries(rec.params as Record<string, unknown>)) {
        if (!isPlainScriptValue(v)) {
          return { ok: false, error: `Workflow step ${i + 1} parameter "${k}" has an unsupported value.` };
        }
        params[k] = v;
      }
    }
    steps.push({
      id: `wf-${++entrySeq}`,
      name: stepName,
      summary,
      command: rec.command.trim(),
      params,
      timestamp: Date.now(),
    });
  }
  return { ok: true, name, steps };
}
