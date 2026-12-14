import { useEffect, useState } from 'react';
import { useStore } from '../state/store';
import './automation.css';
import { formatScriptValue, makeSlideKey, useSlideHistory } from './history';
import { createScriptFromHistory, openWorkflowFromHistory } from './store';

export function WorkflowTab() {
  const projectPath = useStore((s) => s.project?.path ?? null);
  const slideIndex = useStore((s) => s.slideIndex);
  const slideId = useStore((s) => s.info?.id ?? null);
  const slideKey = slideIndex >= 0 && slideId ? makeSlideKey(projectPath, slideIndex, slideId) : null;
  const entries = useSlideHistory(slideKey);
  const [selectedId, setSelectedId] = useState<string | null>(null);

  useEffect(() => {
    if (selectedId && !entries.some((e) => e.id === selectedId)) {
      setSelectedId(null);
    }
  }, [entries, selectedId]);

  const selected = entries.find((e) => e.id === selectedId) ?? entries[entries.length - 1] ?? null;
  const paramRows = selected ? Object.entries(selected.params) : [];

  return (
    <div className="qp-project">
      <div className="qp-titled qp-wf-list">
        <div className="qp-titled-title">Command history</div>
        <div className="qp-tree" role="listbox" aria-label="Command history">
          {entries.map((entry, i) => {
            const active = selected?.id === entry.id;
            return (
              <button
                key={entry.id}
                type="button"
                role="option"
                aria-selected={active}
                className={`qp-wf-row${active ? ' is-selected' : ''}${i % 2 ? ' is-odd' : ''}`}
                onClick={() => setSelectedId(entry.id)}
                title={entry.command}
              >
                <span className="qp-wf-index">{i + 1}</span>
                <span className="qp-wf-name">{entry.name}</span>
                <span className="qp-wf-summary">{entry.summary}</span>
              </button>
            );
          })}
        </div>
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
        </div>
      )}

      <div className="qp-project-buttons qp-wf-buttons">
        <button
          type="button"
          className="qp-btn"
          disabled={entries.length === 0}
          onClick={openWorkflowFromHistory}
        >
          Create workflow
        </button>
        <button
          type="button"
          className="qp-btn"
          disabled={entries.length === 0}
          onClick={createScriptFromHistory}
        >
          Create script
        </button>
      </div>
    </div>
  );
}
