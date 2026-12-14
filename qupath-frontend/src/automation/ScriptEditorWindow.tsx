import { useEffect, useMemo, useRef, useState } from 'react';
import { FxWindow } from '../components/FxWindow';
import { Popup } from '../components/Toolbar';
import { useStore } from '../state/store';
import { COMMAND_SNIPPETS } from './commands';
import {
  clearConsole,
  closeScriptEditor,
  closeTab,
  createNewTab,
  handoffActiveScriptToClassic,
  insertSnippetIntoActiveTab,
  openScriptFromDisk,
  renameTab,
  runActiveScript,
  saveActiveScriptToDisk,
  selectTab,
  stopActiveRun,
  updateTabContent,
  useAutomationStore,
  validateActiveScript,
} from './store';

function formatTime(ts: number): string {
  const d = new Date(ts);
  const pad = (n: number) => String(n).padStart(2, '0');
  return `${pad(d.getHours())}:${pad(d.getMinutes())}:${pad(d.getSeconds())}`;
}

export function ScriptEditorWindow() {
  const tabs = useAutomationStore((s) => s.tabs);
  const activeTabId = useAutomationStore((s) => s.activeTabId);
  const consoleEntries = useAutomationStore((s) => s.consoleEntries);
  const diagnostics = useAutomationStore((s) => s.lastDiagnostics);
  const needsClassic = useAutomationStore((s) => s.needsClassicHandoff);
  const running = useAutomationStore((s) => s.running);
  const classicAvailable = useStore((s) => s.status?.classic_qupath_available ?? false);

  const activeTab = tabs.find((t) => t.id === activeTabId) ?? tabs[0];
  const [snippetsOpen, setSnippetsOpen] = useState(false);
  const snippetsRef = useRef<HTMLDivElement>(null);
  const gutterRef = useRef<HTMLDivElement>(null);
  const codeRef = useRef<HTMLTextAreaElement>(null);
  const consoleRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    if (!snippetsOpen) return;
    const onDown = (e: PointerEvent) => {
      if (!snippetsRef.current?.contains(e.target as Node)) setSnippetsOpen(false);
    };
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && setSnippetsOpen(false);
    window.addEventListener('pointerdown', onDown, true);
    window.addEventListener('keydown', onKey);
    return () => {
      window.removeEventListener('pointerdown', onDown, true);
      window.removeEventListener('keydown', onKey);
    };
  }, [snippetsOpen]);

  useEffect(() => {
    const el = consoleRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [consoleEntries.length]);

  const lineCount = useMemo(() => {
    if (!activeTab) return 1;
    let count = 1;
    for (let i = 0; i < activeTab.content.length; i++) {
      if (activeTab.content[i] === '\n') count++;
    }
    return count;
  }, [activeTab]);

  const errorLines = useMemo(() => {
    const set = new Set<number>();
    for (const d of diagnostics) {
      if (d.severity === 'error' && d.line > 0) set.add(d.line);
    }
    return set;
  }, [diagnostics]);

  if (!activeTab) return null;
  const isDirty = activeTab.content !== activeTab.savedContent;

  return (
    <FxWindow
      title={`Script editor: ${activeTab.name}${isDirty ? ' *' : ''}`}
      onClose={closeScriptEditor}
      width={Math.min(760, window.innerWidth - 60)}
      height={Math.min(540, window.innerHeight - 90)}
      initial={{ x: Math.max(40, Math.round((window.innerWidth - 760) / 2)), y: 74 }}
    >
      <div className="qp-auto-root">
        <div className="qp-auto-toolbar" role="toolbar" aria-label="Script editor actions">
          {running ? (
            <button type="button" className="fx-btn" onClick={stopActiveRun}>
              Stop
            </button>
          ) : (
            <button type="button" className="fx-btn fx-default" onClick={() => void runActiveScript()}>
              Run
            </button>
          )}
          <button type="button" className="fx-btn" disabled={running} onClick={validateActiveScript}>
            Validate
          </button>
          <span className="qp-auto-sep" aria-hidden="true" />
          <button type="button" className="fx-btn" onClick={createNewTab}>
            New
          </button>
          <button type="button" className="fx-btn" onClick={() => void openScriptFromDisk()}>
            Open
          </button>
          <button type="button" className="fx-btn" onClick={() => void saveActiveScriptToDisk(false)}>
            Save
          </button>
          <span className="qp-auto-sep" aria-hidden="true" />
          <div className="qp-auto-menu-anchor" ref={snippetsRef}>
            <button
              type="button"
              className={`fx-btn${snippetsOpen ? ' is-selected' : ''}`}
              aria-haspopup="menu"
              aria-expanded={snippetsOpen}
              onClick={() => setSnippetsOpen((v) => !v)}
            >
              Insert
            </button>
            {snippetsOpen && (
              <Popup
                items={COMMAND_SNIPPETS.map((sn) => ({
                  label: sn.label,
                  onClick: () => {
                    insertSnippetIntoActiveTab(sn.code);
                    codeRef.current?.focus();
                  },
                }))}
                onClose={() => setSnippetsOpen(false)}
              />
            )}
          </div>
          <span className="qp-auto-spacer" />
          {classicAvailable && (
            <button
              type="button"
              className={`fx-btn${needsClassic ? ' fx-default' : ''}`}
              onClick={handoffActiveScriptToClassic}
            >
              Open in Classic
            </button>
          )}
        </div>

        <div className="qp-auto-tabbar" role="tablist" aria-label="Open scripts">
          {tabs.map((tab) => {
            const active = tab.id === activeTab.id;
            const dirty = tab.content !== tab.savedContent;
            return (
              <div
                key={tab.id}
                role="tab"
                aria-selected={active}
                tabIndex={active ? 0 : -1}
                className={`qp-auto-tab${active ? ' is-selected' : ''}`}
                onClick={() => selectTab(tab.id)}
                onDoubleClick={() => {
                  const next = window.prompt('Script name', tab.name);
                  if (next) renameTab(tab.id, next);
                }}
              >
                <span className="qp-auto-tab-name" title={tab.name}>
                  {tab.name}
                  {dirty ? ' *' : ''}
                </span>
                <button
                  type="button"
                  className="qp-auto-tab-close"
                  aria-label={`Close ${tab.name}`}
                  onClick={(e) => {
                    e.stopPropagation();
                    closeTab(tab.id);
                  }}
                >
                  ×
                </button>
              </div>
            );
          })}
        </div>

        <div className="qp-auto-split">
          <div className="qp-auto-editor-wrap">
            <div className="qp-auto-gutter" ref={gutterRef} aria-hidden="true">
              {Array.from({ length: lineCount }, (_, i) => {
                const ln = i + 1;
                return (
                  <div key={ln} className={`qp-auto-gutter-line${errorLines.has(ln) ? ' is-error' : ''}`}>
                    {ln}
                  </div>
                );
              })}
            </div>
            <textarea
              ref={codeRef}
              className="qp-auto-code"
              value={activeTab.content}
              spellCheck={false}
              autoCapitalize="off"
              autoCorrect="off"
              aria-label="Script source"
              onScroll={(e) => {
                if (gutterRef.current) gutterRef.current.scrollTop = e.currentTarget.scrollTop;
              }}
              onChange={(e) => updateTabContent(activeTab.id, e.target.value)}
              onKeyDown={(e) => {
                const mod = e.metaKey || e.ctrlKey;
                if (mod && (e.key === 'Enter' || e.key.toLowerCase() === 'r')) {
                  e.preventDefault();
                  if (!running) void runActiveScript();
                  return;
                }
                if (mod && e.key.toLowerCase() === 's') {
                  e.preventDefault();
                  void saveActiveScriptToDisk(e.shiftKey);
                  return;
                }
                if (e.key === 'Tab') {
                  e.preventDefault();
                  const el = e.currentTarget;
                  const start = el.selectionStart;
                  const end = el.selectionEnd;
                  const next = `${activeTab.content.slice(0, start)}  ${activeTab.content.slice(end)}`;
                  updateTabContent(activeTab.id, next);
                  requestAnimationFrame(() => {
                    el.selectionStart = el.selectionEnd = start + 2;
                  });
                }
              }}
            />
          </div>

          <div className="qp-auto-console-wrap">
            <div className="qp-auto-console-header">
              <span>Console</span>
              <span className="qp-auto-spacer" />
              <button type="button" className="fx-btn fx-btn-sm" onClick={clearConsole}>
                Clear
              </button>
            </div>
            <div className="qp-auto-console" ref={consoleRef} role="log" aria-live="polite" aria-label="Script console">
              {consoleEntries.map((entry) => (
                <div key={entry.id} className={`qp-auto-log-row is-${entry.level}`}>
                  <span className="qp-auto-log-time">{formatTime(entry.timestamp)}</span>
                  <span>{entry.text}</span>
                </div>
              ))}
            </div>
          </div>
        </div>
      </div>
    </FxWindow>
  );
}
