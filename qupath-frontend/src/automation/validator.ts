import { CLASSIC_ONLY_COMMANDS, COMMAND_REGISTRY, suggestCommand } from './commands';
import { parseScript } from './parser';
import type { ExprNode, ProgramAst, ScriptDiagnostic, ScriptValue } from './types';

export interface ValidationContext {
  hasProject: boolean;
  hasSlide: boolean;
  slideLoading?: boolean;
  /** Pre-existing session variables (for the interactive Script Interpreter). */
  initialVars?: Record<string, ScriptValue>;
}

export interface ValidationResult {
  ok: boolean;
  ast: ProgramAst;
  diagnostics: ScriptDiagnostic[];
  needsClassic: boolean;
  statementCount: number;
}

interface StaticEval {
  known: boolean;
  value?: ScriptValue;
}

function evalStaticExpr(
  expr: ExprNode,
  env: Map<string, StaticEval>,
  diagnostics: ScriptDiagnostic[],
  ctx: ValidationContext,
  willHaveSlide: boolean,
): StaticEval {
  switch (expr.kind) {
    case 'literal':
      return { known: true, value: expr.value };
    case 'ident': {
      if (!env.has(expr.name)) {
        const classicNote = CLASSIC_ONLY_COMMANDS[expr.name]
          ? ` ${CLASSIC_ONLY_COMMANDS[expr.name]}`
          : '';
        diagnostics.push({
          severity: 'error',
          line: expr.span.start.line,
          col: expr.span.start.col,
          code: 'UNDEFINED_VAR',
          needsClassic: Boolean(CLASSIC_ONLY_COMMANDS[expr.name]),
          message: `Undefined variable "${expr.name}".${classicNote}`,
        });
        return { known: false };
      }
      return env.get(expr.name)!;
    }
    case 'array': {
      let allKnown = true;
      const out: ScriptValue[] = [];
      for (const el of expr.elements) {
        const res = evalStaticExpr(el, env, diagnostics, ctx, willHaveSlide);
        if (!res.known) allKnown = false;
        else out.push(res.value!);
      }
      return allKnown ? { known: true, value: out } : { known: false };
    }
    case 'map': {
      let allKnown = true;
      const out: { [k: string]: ScriptValue } = {};
      const seen = new Set<string>();
      for (const entry of expr.entries) {
        if (seen.has(entry.key)) {
          diagnostics.push({
            severity: 'error',
            line: entry.span.start.line,
            col: entry.span.start.col,
            code: 'INVALID_ARGS',
            message: `Duplicate map key "${entry.key}".`,
          });
        }
        seen.add(entry.key);
        const res = evalStaticExpr(entry.value, env, diagnostics, ctx, willHaveSlide);
        if (!res.known) allKnown = false;
        else out[entry.key] = res.value!;
      }
      return allKnown ? { known: true, value: out } : { known: false };
    }
    case 'unary': {
      const inner = evalStaticExpr(expr.operand, env, diagnostics, ctx, willHaveSlide);
      if (!inner.known) return { known: false };
      if (expr.op === '!') {
        if (typeof inner.value !== 'boolean') {
          diagnostics.push({
            severity: 'error',
            line: expr.span.start.line,
            col: expr.span.start.col,
            code: 'INVALID_ARGS',
            message: 'Unary "!" requires a boolean operand.',
          });
          return { known: false };
        }
        return { known: true, value: !inner.value };
      }
      if (typeof inner.value !== 'number') {
        diagnostics.push({
          severity: 'error',
          line: expr.span.start.line,
          col: expr.span.start.col,
          code: 'INVALID_ARGS',
          message: `Unary "${expr.op}" requires a numeric operand.`,
        });
        return { known: false };
      }
      return { known: true, value: expr.op === '-' ? -inner.value : +inner.value };
    }
    case 'binary': {
      const l = evalStaticExpr(expr.left, env, diagnostics, ctx, willHaveSlide);
      const r = evalStaticExpr(expr.right, env, diagnostics, ctx, willHaveSlide);
      if (!l.known || !r.known) return { known: false };
      if (expr.op === '+') {
        if (typeof l.value === 'string' || typeof r.value === 'string') {
          return { known: true, value: `${String(l.value ?? 'null')}${String(r.value ?? 'null')}` };
        }
        if (typeof l.value === 'number' && typeof r.value === 'number') {
          return { known: true, value: l.value + r.value };
        }
        diagnostics.push({
          severity: 'error',
          line: expr.span.start.line,
          col: expr.span.start.col,
          code: 'INVALID_ARGS',
          message: '"+" requires two numbers or string concatenation.',
        });
        return { known: false };
      }
      if (typeof l.value !== 'number' || typeof r.value !== 'number') {
        diagnostics.push({
          severity: 'error',
          line: expr.span.start.line,
          col: expr.span.start.col,
          code: 'INVALID_ARGS',
          message: `Operator "${expr.op}" requires numeric operands.`,
        });
        return { known: false };
      }
      if (expr.op === '/' && r.value === 0) {
        diagnostics.push({
          severity: 'error',
          line: expr.span.start.line,
          col: expr.span.start.col,
          code: 'INVALID_ARGS',
          message: 'Division by zero.',
        });
        return { known: false };
      }
      const val =
        expr.op === '-'
          ? l.value - r.value
          : expr.op === '*'
            ? l.value * r.value
            : l.value / r.value;
      return { known: true, value: val };
    }
    case 'call': {
      validateCallExpr(expr, env, diagnostics, ctx, willHaveSlide);
      // Command results depend on live slide/runtime state.
      return { known: false };
    }
  }
}

function validateCallExpr(
  call: Extract<ExprNode, { kind: 'call' }>,
  env: Map<string, StaticEval>,
  diagnostics: ScriptDiagnostic[],
  ctx: ValidationContext,
  willHaveSlide: boolean,
): void {
  const spec = COMMAND_REGISTRY.get(call.name);
  if (!spec) {
    const classicMsg = CLASSIC_ONLY_COMMANDS[call.name];
    if (classicMsg) {
      diagnostics.push({
        severity: 'error',
        line: call.span.start.line,
        col: call.span.start.col,
        code: 'UNSUPPORTED_GROOVY',
        needsClassic: true,
        message: `${call.name}() is not supported in QuPath-Rust. ${classicMsg}`,
      });
      return;
    }
    const suggestion = suggestCommand(call.name);
    diagnostics.push({
      severity: 'error',
      line: call.span.start.line,
      col: call.span.start.col,
      code: 'UNKNOWN_COMMAND',
      needsClassic: !suggestion,
      message: suggestion
        ? `Unknown command "${call.name}()". Did you mean "${suggestion}()"?`
        : `Unknown command "${call.name}()". Not in the safe QuPath-Rust command subset; Open in Classic QuPath for full Groovy.`,
    });
    return;
  }

  if (spec.requiresProject && !ctx.hasProject) {
    diagnostics.push({
      severity: 'error',
      line: call.span.start.line,
      col: call.span.start.col,
      code: 'MISSING_CONTEXT',
      message: `${call.name}() requires an open project.`,
    });
  } else if (spec.requiresSlide && !willHaveSlide) {
    diagnostics.push({
      severity: 'error',
      line: call.span.start.line,
      col: call.span.start.col,
      code: 'MISSING_CONTEXT',
      message: ctx.slideLoading
        ? `${call.name}() cannot run while the active slide is still loading.`
        : `${call.name}() requires an open slide.`,
    });
  }

  const positional: (ScriptValue | undefined)[] = [];
  const knownPos: boolean[] = [];
  const named: Record<string, ScriptValue | undefined> = {};
  const knownNamed: Record<string, boolean> = {};

  for (const arg of call.args) {
    const evaluated = evalStaticExpr(arg.value, env, diagnostics, ctx, willHaveSlide);
    if (arg.name !== undefined) {
      if (arg.name in named) {
        diagnostics.push({
          severity: 'error',
          line: arg.span.start.line,
          col: arg.span.start.col,
          code: 'INVALID_ARGS',
          message: `Duplicate named argument "${arg.name}" in ${call.name}().`,
        });
      }
      named[arg.name] = evaluated.value;
      knownNamed[arg.name] = evaluated.known;
    } else {
      positional.push(evaluated.value);
      knownPos.push(evaluated.known);
    }
  }

  const argErr = spec.validateArgs(positional, named, knownPos, knownNamed);
  if (argErr) {
    const msg = typeof argErr === 'string' ? argErr : argErr.error;
    const needsClassic = typeof argErr === 'string' ? false : Boolean(argErr.needsClassic);
    diagnostics.push({
      severity: 'error',
      line: call.span.start.line,
      col: call.span.start.col,
      code: needsClassic ? 'UNSUPPORTED_GROOVY' : 'INVALID_ARGS',
      needsClassic,
      message: `${call.name}(): ${msg}`,
    });
  }
}

export function validateScript(source: string, ctx: ValidationContext): ValidationResult {
  const { ast, diagnostics } = parseScript(source);
  const env = new Map<string, StaticEval>();

  if (ctx.initialVars) {
    for (const [k, v] of Object.entries(ctx.initialVars)) {
      env.set(k, { known: true, value: v });
    }
  }

  let willHaveSlide = ctx.hasSlide && !ctx.slideLoading;

  for (const stmt of ast.statements) {
    if (stmt.kind === 'def') {
      if (COMMAND_REGISTRY.has(stmt.name)) {
        diagnostics.push({
          severity: 'error',
          line: stmt.span.start.line,
          col: stmt.span.start.col,
          code: 'INVALID_ARGS',
          message: `Variable "${stmt.name}" cannot shadow built-in command "${stmt.name}()".`,
        });
      } else if (env.has(stmt.name) && !(ctx.initialVars && stmt.name in ctx.initialVars)) {
        diagnostics.push({
          severity: 'error',
          line: stmt.span.start.line,
          col: stmt.span.start.col,
          code: 'INVALID_ARGS',
          message: `Variable "${stmt.name}" is already defined in this script.`,
        });
      }
      const val = evalStaticExpr(stmt.value, env, diagnostics, ctx, willHaveSlide);
      env.set(stmt.name, val);
    } else {
      validateCallExpr(stmt.call, env, diagnostics, ctx, willHaveSlide);
      if (stmt.call.name === 'selectSlide' && ctx.hasProject) {
        willHaveSlide = true;
      }
    }
  }

  const errors = diagnostics.filter((d) => d.severity === 'error');
  const needsClassic = diagnostics.some((d) => d.needsClassic);

  return {
    ok: errors.length === 0,
    ast,
    diagnostics,
    needsClassic,
    statementCount: ast.statements.length,
  };
}
