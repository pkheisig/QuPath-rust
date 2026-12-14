import { useEffect, useRef, useState } from 'react';
import { FxWindow } from '../components/FxWindow';
import { executeScript, formatRuntimeValue } from './runtime';
import { closeScriptInterpreter, openScriptEditor, useAutomationStore } from './store';
import type { ConsoleEntry, ScriptValue } from './types';

let replLogSeq = 0;

export function ScriptInterpreterWindow() {
  const globalRunning = useAutomationStore((s) => s.running);
  const [input, setInput] = useState('');
  const [entries, setEntries] = useState<ConsoleEntry[]>([]);
  const [busy, setBusy] = useState(false);
  const [cmdHistory, setCmdHistory] = useState<string[]>([]);
  const [histCursor, setHistCursor] = useState(-1);
  const varsRef = useRef<Record<string, ScriptValue>>({});
  const ctrlRef = useRef<AbortController | null>(null);
  const outRef = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    const el = outRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [entries.length]);

  useEffect(() => () => ctrlRef.current?.abort(), []);

  const push = (level: ConsoleEntry['level'], text: string) => {
    setEntries((prev) => [...prev.slice(-299), { id: ++replLogSeq, timestamp: Date.now(), level, text }]);
  };

  const submit = async () => {
    const line = input.trim();
    if (!line || busy || globalRunning) return;
    setInput('');
    setHistCursor(-1);
    setCmdHistory((prev) => [...prev, line]);
    push('input', `> ${line}`);

    const ctrl = new AbortController();
    ctrlRef.current = ctrl;
    setBusy(true);
    try {
      const res = await executeScript(line, {
        signal: ctrl.signal,
        variables: varsRef.current,
        onLog: (level, text) => push(level, text),
      });
      if (!res.ok) {
        for (const d of res.diagnostics) {
          push(d.severity === 'warning' ? 'warn' : 'error', d.message);
        }
      } else if (res.lastValue !== undefined) {
        push('result', formatRuntimeValue(res.lastValue));
      }
    } finally {
      if (ctrlRef.current === ctrl) ctrlRef.current = null;
      setBusy(false);
      requestAnimationFrame(() => inputRef.current?.focus());
    }
  };

  return (
    <FxWindow
      title="Script interpreter"
      onClose={closeScriptInterpreter}
      width={Math.min(620, window.innerWidth - 80)}
      height={Math.min(400, window.innerHeight - 110)}
      initial={{ x: Math.max(60, Math.round((window.innerWidth - 620) / 2) + 36), y: 112 }}
    >
      <div className="qp-auto-root">
        <div className="qp-auto-toolbar" role="toolbar" aria-label="Script interpreter actions">
          <button
            type="button"
            className="fx-btn"
            disabled={cmdHistory.length === 0}
            onClick={() =>
              openScriptEditor({
                name: 'interpreter.groovy',
                source: `${cmdHistory.join('\n')}\n`,
              })
            }
          >
            Open in editor
          </button>
          <button
            type="button"
            className="fx-btn"
            onClick={() => {
              varsRef.current = {};
              push('info', 'Variables cleared');
            }}
          >
            Reset variables
          </button>
          <span className="qp-auto-spacer" />
          <button type="button" className="fx-btn" onClick={() => setEntries([])}>
            Clear
          </button>
        </div>

        <div className="qp-auto-console fx-grow" ref={outRef} role="log" aria-live="polite" aria-label="Interpreter output">
          {entries.map((e) => (
            <div key={e.id} className={`qp-auto-log-row is-${e.level}`}>
              <span>{e.text}</span>
            </div>
          ))}
        </div>

        <form
          className="qp-auto-repl-input"
          onSubmit={(e) => {
            e.preventDefault();
            void submit();
          }}
        >
          <span className="qp-auto-repl-prompt" aria-hidden="true">
            &gt;
          </span>
          <input
            ref={inputRef}
            className="qp-auto-repl-field"
            value={input}
            disabled={busy || globalRunning}
            placeholder="Command"
            aria-label="Interpreter command"
            spellCheck={false}
            autoCapitalize="off"
            autoCorrect="off"
            onChange={(e) => {
              setInput(e.target.value);
              setHistCursor(-1);
            }}
            onKeyDown={(e) => {
              if (e.key === 'ArrowUp' && cmdHistory.length > 0) {
                e.preventDefault();
                const nextIdx = histCursor < 0 ? cmdHistory.length - 1 : Math.max(0, histCursor - 1);
                setHistCursor(nextIdx);
                setInput(cmdHistory[nextIdx]);
              } else if (e.key === 'ArrowDown' && histCursor >= 0) {
                e.preventDefault();
                const nextIdx = histCursor + 1;
                if (nextIdx >= cmdHistory.length) {
                  setHistCursor(-1);
                  setInput('');
                } else {
                  setHistCursor(nextIdx);
                  setInput(cmdHistory[nextIdx]);
                }
              }
            }}
          />
          {busy ? (
            <button type="button" className="fx-btn" onClick={() => ctrlRef.current?.abort()}>
              Stop
            </button>
          ) : (
            <button type="submit" className="fx-btn fx-default" disabled={!input.trim() || globalRunning}>
              Run
            </button>
          )}
        </form>
      </div>
    </FxWindow>
  );
}
