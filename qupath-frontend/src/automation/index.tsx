import type { MenuEntry } from '../components/Toolbar';
import { getState, useStore } from '../state/store';
import './automation.css';
import { getSlideHistory, makeSlideKey, useSlideHistory } from './history';
import { ScriptEditorWindow } from './ScriptEditorWindow';
import { ScriptInterpreterWindow } from './ScriptInterpreterWindow';
import {
  createScriptFromHistory,
  openScriptEditor,
  openScriptFromDisk,
  openScriptInterpreter,
  openWorkflowFromHistory,
  openWorkflowWindow,
  showWorkflowHistory,
  useAutomationStore,
} from './store';
import { WorkflowTab } from './WorkflowTab';
import { WorkflowWindow } from './WorkflowWindow';

function buildAutomationMenu(hasHistory: boolean): MenuEntry[] {
  return [
    { label: 'Script editor', onClick: () => openScriptEditor() },
    { label: 'Script interpreter', onClick: () => openScriptInterpreter() },
    { label: 'Open script...', onClick: () => void openScriptFromDisk() },
    {},
    { label: 'Show workflow command history', onClick: () => showWorkflowHistory() },
    { label: 'Create workflow', disabled: !hasHistory, onClick: () => openWorkflowFromHistory() },
    { label: 'Create command history script', disabled: !hasHistory, onClick: () => createScriptFromHistory() },
    {},
    { label: 'Open workflow...', onClick: () => openWorkflowWindow() },
  ];
}

export function automationMenu(): MenuEntry[] {
  const s = getState();
  const key = s.slideIndex >= 0 && s.info ? makeSlideKey(s.project?.path, s.slideIndex, s.info.id) : null;
  const hasHistory = getSlideHistory(key).length > 0;
  return buildAutomationMenu(hasHistory);
}

export function useAutomationMenu(): MenuEntry[] {
  const projectPath = useStore((s) => s.project?.path ?? null);
  const slideIndex = useStore((s) => s.slideIndex);
  const slideId = useStore((s) => s.info?.id ?? null);
  const key = slideIndex >= 0 && slideId ? makeSlideKey(projectPath, slideIndex, slideId) : null;
  const history = useSlideHistory(key);
  return buildAutomationMenu(history.length > 0);
}

export function AutomationWindows() {
  const editorOpen = useAutomationStore((s) => s.editorOpen);
  const interpreterOpen = useAutomationStore((s) => s.interpreterOpen);
  const workflowOpen = useAutomationStore((s) => s.workflowOpen);
  return (
    <>
      {editorOpen && <ScriptEditorWindow />}
      {interpreterOpen && <ScriptInterpreterWindow />}
      {workflowOpen && <WorkflowWindow />}
    </>
  );
}

export {
  WorkflowTab,
  createScriptFromHistory,
  openScriptEditor,
  openScriptInterpreter,
  openWorkflowFromHistory,
  openWorkflowWindow,
  showWorkflowHistory,
};
