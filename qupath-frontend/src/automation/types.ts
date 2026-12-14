export interface SourcePos {
  line: number;
  col: number;
}

export interface SourceSpan {
  start: SourcePos;
  end: SourcePos;
}

export type ScriptValue =
  | string
  | number
  | boolean
  | null
  | ScriptValue[]
  | { [key: string]: ScriptValue };

export type ValueType = 'string' | 'number' | 'boolean' | 'null' | 'array' | 'map' | 'any' | 'void';

export interface ScriptDiagnostic {
  severity: 'error' | 'warning';
  line: number;
  col: number;
  message: string;
  code:
    | 'SYNTAX_ERROR'
    | 'UNSUPPORTED_GROOVY'
    | 'UNKNOWN_COMMAND'
    | 'INVALID_ARGS'
    | 'UNDEFINED_VAR'
    | 'MISSING_CONTEXT'
    | 'RUNTIME_ERROR';
  /** True when the construct looks like full Groovy that requires Classic QuPath. */
  needsClassic?: boolean;
}

// ------------------------------------------------------------------ AST

export type ExprNode =
  | { kind: 'literal'; value: string | number | boolean | null; span: SourceSpan }
  | { kind: 'ident'; name: string; span: SourceSpan }
  | { kind: 'array'; elements: ExprNode[]; span: SourceSpan }
  | { kind: 'map'; entries: { key: string; value: ExprNode; span: SourceSpan }[]; span: SourceSpan }
  | { kind: 'unary'; op: '-' | '+' | '!'; operand: ExprNode; span: SourceSpan }
  | { kind: 'binary'; op: '+' | '-' | '*' | '/'; left: ExprNode; right: ExprNode; span: SourceSpan }
  | { kind: 'call'; name: string; args: CallArgNode[]; span: SourceSpan };

export interface CallArgNode {
  name?: string;
  value: ExprNode;
  span: SourceSpan;
}

export type StmtNode =
  | { kind: 'def'; name: string; value: ExprNode; span: SourceSpan }
  | { kind: 'call'; call: Extract<ExprNode, { kind: 'call' }>; span: SourceSpan };

export interface ProgramAst {
  statements: StmtNode[];
}

// ------------------------------------------------------------------ history & workflow

export interface WorkflowStep {
  id: string;
  name: string;
  summary: string;
  command: string;
  params: Record<string, ScriptValue>;
  timestamp: number;
}

export interface HistoryEntry extends WorkflowStep {
  slideKey: string;
  slideIndex: number;
  slideName: string;
  coalesceKey?: string;
}

export interface SerializedWorkflow {
  format: 'qupath-rust-workflow';
  version: 1;
  name: string;
  steps: {
    name: string;
    summary: string;
    command: string;
    params: Record<string, ScriptValue>;
  }[];
}

// ------------------------------------------------------------------ runtime & console

export interface ConsoleEntry {
  id: number;
  timestamp: number;
  level: 'info' | 'ok' | 'warn' | 'error' | 'input' | 'result';
  text: string;
  line?: number;
}

export interface RunResult {
  ok: boolean;
  executedCount: number;
  lastValue?: ScriptValue;
  diagnostics: ScriptDiagnostic[];
  aborted?: boolean;
  needsClassic?: boolean;
}

export interface ActionOutcome<T = void> {
  ok: boolean;
  value?: T;
  error?: string;
}

export interface ScriptTab {
  id: string;
  name: string;
  content: string;
  savedContent: string;
}
