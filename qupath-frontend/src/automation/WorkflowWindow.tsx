import { useEffect, useState } from 'react';
import { FxWindow } from '../components/FxWindow';
import { useStore } from '../state/store';
import { buildScriptFromSteps, formatScriptValue } from './history';
import {
  closeWorkflowWindow,
  loadWorkflowFromDisk,
  moveWorkflowStep,
  openScriptEditor,
  removeWorkflowStep,
  runCurrentWorkflow,
  saveWorkflowToDisk,
  setWorkflowSteps,
  stopActiveRun,
  useAutomationStore,
} from './store';

function statusSymbol(status: 'idle' | 'running' | 'ok' | 'error' | undefined): string {
  if (status === 'running') return '•';
  if (status === 'ok') return '✓';
  if (status === 'error') return '×';
  return '';
}

export function WorkflowWindow() {
  const workflowName = useAutomationStore((s) => s.workflowName);
  const steps = useAutomationStore((s) => s.workflowSteps);
  const stepStatus = useAutomationStore((s) => s.workflowStepStatus);
  const error = useAutomationStore((s) => s.workflowError);
  const running = useAutomationStore((s) => s.running);
  const hasSlide = useStore((s) => !!s.info);
  const [selectedIndex, setSelectedIndex] = useState(0);

  useEffect(() => {
    if (selectedIndex >= steps.length) {
      setSelectedIndex(Math.max(0, steps.length - 1));
    }
  }, [steps.length, selectedIndex]);

  const selected = steps[selectedIndex] ?? null;
  const paramRows = selected ? Object.entries(selected.params) : [];

  return (
    <FxWindow
      title={`Workflow: ${workflowName}`}
      onClose={closeWorkflowWindow}
      width={Math.min(540, window.innerWidth - 80)}
      height={Math.min(440, window.innerHeight - 100)}
      initial={{ x: Math.max(48, Math.round((window.innerWidth - 540) / 2)), y: 92 }}
    >
      <div className="qp-auto-root">
        <div className="qp-auto-toolbar" role="toolbar" aria-label="Workflow actions">
          {running ? (
            <button type="button" className="fx-btn" onClick={stopActiveRun}>
              Stop
            </button>
          ) : (
            <button
              type="button"
              className="fx-btn fx-default"
              disabled={steps.length === 0 || !hasSlide}
              onClick={() => void runCurrentWorkflow()}
            >
              Run
            </button>
          )}
          <button
            type="button"
            className="fx-btn"
            disabled={steps.length === 0}
            onClick={() => {
              const src = buildScriptFromSteps(steps, `Workflow: ${workflowName}`);
              const safe = workflowName.replace(/[^A-Za-z0-9._-]+/g, '_') || 'workflow';
              openScriptEditor({ name: `${safe}.groovy`, source: src });
            }}
          >
            Create script
          </button>
          <span className="qp-auto-sep" aria-hidden="true" />
          <button type="button" className="fx-btn" disabled={running} onClick={() => void loadWorkflowFromDisk()}>
            Load
          </button>
          <button type="button" className="fx-btn" disabled={steps.length === 0} onClick={saveWorkflowToDisk}>
            Save
          </button>
          <span className="qp-auto-spacer" />
          <button
            type="button"
            className="fx-btn"
            disabled={running || selectedIndex <= 0}
            onClick={() => {
              moveWorkflowStep(selectedIndex, -1);
              setSelectedIndex((i) => Math.max(0, i - 1));
            }}
          >
            Up
          </button>
          <button
            type="button"
            className="fx-btn"
            disabled={running || selectedIndex >= steps.length - 1}
            onClick={() => {
              moveWorkflowStep(selectedIndex, 1);
              setSelectedIndex((i) => Math.min(steps.length - 1, i + 1));
            }}
          >
            Down
          </button>
          <button
            type="button"
            className="fx-btn"
            disabled={running || !selected}
            onClick={() => removeWorkflowStep(selectedIndex)}
          >
            Remove
          </button>
          <button
            type="button"
            className="fx-btn"
            disabled={running || steps.length === 0}
            onClick={() => setWorkflowSteps([])}
          >
            Clear
          </button>
        </div>

        <div className="qp-wf-window-body">
          {error && (
            <div className="qp-wf-error" role="alert">
              {error}
            </div>
          )}

          <div className="fx-list qp-wf-list" role="listbox" aria-label="Workflow steps">
            {steps.map((step, i) => {
              const active = i === selectedIndex;
              const st = stepStatus[step.id];
              return (
                <button
                  key={step.id}
                  type="button"
                  role="option"
                  aria-selected={active}
                  className={`qp-wf-row${active ? ' is-selected' : ''}${i % 2 ? ' is-odd' : ''}`}
                  onClick={() => setSelectedIndex(i)}
                  title={step.command}
                >
                  <span className="qp-wf-index">{i + 1}</span>
                  <span className="qp-wf-name">{step.name}</span>
                  <span className="qp-wf-summary">{step.summary}</span>
                  {st && st !== 'idle' && <span className={`qp-wf-status is-${st}`}>{statusSymbol(st)}</span>}
                </button>
              );
            })}
          </div>

          {selected && (
            <div className="qp-wf-detail">
              <div className="fx-table-wrap fx-grow">
                <table className="fx-table">
                  <thead>
                    <tr>
                      <th>Parameter</th>
                      <th>Value</th>
                    </tr>
                  </thead>
                  <tbody>
                    {paramRows.length > 0 ? (
                      paramRows.map(([k, v]) => (
                        <tr key={k}>
                          <td title={k}>{k}</td>
                          <td title={formatScriptValue(v)}>{typeof v === 'string' ? v : formatScriptValue(v)}</td>
                        </tr>
                      ))
                    ) : (
                      <tr>
                        <td>Command</td>
                        <td title={selected.command}>{selected.command}</td>
                      </tr>
                    )}
                  </tbody>
                </table>
              </div>
              {paramRows.length > 0 && (
                <div className="qp-wf-command" title={selected.command}>
                  {selected.command}
                </div>
              )}
            </div>
          )}
        </div>
      </div>
    </FxWindow>
  );
}
