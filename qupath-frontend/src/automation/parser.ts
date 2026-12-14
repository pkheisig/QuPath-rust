import type { CallArgNode, ExprNode, ProgramAst, ScriptDiagnostic, SourcePos, SourceSpan, StmtNode } from './types';

type TokenKind =
  | 'ident'
  | 'number'
  | 'string'
  | 'lparen'
  | 'rparen'
  | 'lbracket'
  | 'rbracket'
  | 'lbrace'
  | 'rbrace'
  | 'comma'
  | 'colon'
  | 'semi'
  | 'dot'
  | 'eq'
  | 'plus'
  | 'minus'
  | 'star'
  | 'slash'
  | 'bang'
  | 'newline'
  | 'eof';

interface Token {
  kind: TokenKind;
  text: string;
  value?: string | number;
  line: number;
  col: number;
  endLine: number;
  endCol: number;
}

const UNSUPPORTED_KEYWORDS = new Set([
  'import',
  'package',
  'class',
  'interface',
  'trait',
  'enum',
  'extends',
  'implements',
  'if',
  'else',
  'for',
  'while',
  'do',
  'switch',
  'case',
  'default',
  'try',
  'catch',
  'finally',
  'return',
  'throw',
  'throws',
  'new',
  'static',
  'public',
  'private',
  'protected',
  'final',
  'void',
  'break',
  'continue',
  'assert',
  'in',
  'as',
  'instanceof',
  'synchronized',
  'this',
  'super',
]);

const BARE_ARG_COMMANDS = new Set(['print', 'println']);

export interface ParseResult {
  ast: ProgramAst;
  diagnostics: ScriptDiagnostic[];
}

function makeSpan(start: SourcePos, end: SourcePos): SourceSpan {
  return { start, end };
}

function posOf(t: Token): SourcePos {
  return { line: t.line, col: t.col };
}

function endOf(t: Token): SourcePos {
  return { line: t.endLine, col: t.endCol };
}

function tokenize(source: string): { tokens: Token[]; diagnostics: ScriptDiagnostic[] } {
  const tokens: Token[] = [];
  const diagnostics: ScriptDiagnostic[] = [];
  let i = 0;
  let line = 1;
  let col = 1;
  const n = source.length;

  const advance = (): string => {
    const ch = source[i++];
    if (ch === '\n') {
      line++;
      col = 1;
    } else {
      col++;
    }
    return ch;
  };

  while (i < n) {
    const ch = source[i];
    if (ch === ' ' || ch === '\t' || ch === '\r') {
      advance();
      continue;
    }
    if (ch === '\n') {
      const sl = line;
      const sc = col;
      advance();
      tokens.push({ kind: 'newline', text: '\n', line: sl, col: sc, endLine: line, endCol: col });
      continue;
    }
    // Line comment
    if (ch === '/' && source[i + 1] === '/') {
      while (i < n && source[i] !== '\n') advance();
      continue;
    }
    // Block comment
    if (ch === '/' && source[i + 1] === '*') {
      const sl = line;
      const sc = col;
      advance();
      advance();
      let closed = false;
      while (i < n) {
        if (source[i] === '*' && source[i + 1] === '/') {
          advance();
          advance();
          closed = true;
          break;
        }
        advance();
      }
      if (!closed) {
        diagnostics.push({
          severity: 'error',
          line: sl,
          col: sc,
          code: 'SYNTAX_ERROR',
          message: 'Unterminated block comment (/* ... */).',
        });
      }
      continue;
    }

    // String literals: '...', "...", '''...''', """..."""
    if (ch === "'" || ch === '"') {
      const sl = line;
      const sc = col;
      const quote = ch;
      const isTriple = source[i + 1] === quote && source[i + 2] === quote;
      advance();
      if (isTriple) {
        advance();
        advance();
      }
      let out = '';
      let closed = false;
      while (i < n) {
        const cur = source[i];
        if (!isTriple && cur === '\n') break;
        if (isTriple && cur === quote && source[i + 1] === quote && source[i + 2] === quote) {
          advance();
          advance();
          advance();
          closed = true;
          break;
        }
        if (!isTriple && cur === quote) {
          advance();
          closed = true;
          break;
        }
        if (quote === '"' && cur === '$' && (source[i + 1] === '{' || /[A-Za-z_]/.test(source[i + 1] ?? ''))) {
          diagnostics.push({
            severity: 'error',
            line,
            col,
            code: 'UNSUPPORTED_GROOVY',
            needsClassic: true,
            message: 'Groovy GString interpolation ($var / ${...}) is not supported in the safe script subset. Use + concatenation or Open in Classic.',
          });
          advance();
          continue;
        }
        if (cur === '\\') {
          advance();
          if (i >= n) break;
          const esc = advance();
          switch (esc) {
            case 'n':
              out += '\n';
              break;
            case 'r':
              out += '\r';
              break;
            case 't':
              out += '\t';
              break;
            case '\\':
              out += '\\';
              break;
            case "'":
              out += "'";
              break;
            case '"':
              out += '"';
              break;
            case '$':
              out += '$';
              break;
            default:
              out += esc;
              break;
          }
        } else {
          out += advance();
        }
      }
      if (!closed) {
        diagnostics.push({
          severity: 'error',
          line: sl,
          col: sc,
          code: 'SYNTAX_ERROR',
          message: `Unterminated ${isTriple ? 'multiline ' : ''}string literal.`,
        });
      }
      tokens.push({
        kind: 'string',
        text: source.slice(0, 0),
        value: out,
        line: sl,
        col: sc,
        endLine: line,
        endCol: col,
      });
      continue;
    }

    // Numbers
    if (/[0-9]/.test(ch) || (ch === '.' && /[0-9]/.test(source[i + 1] ?? ''))) {
      const sl = line;
      const sc = col;
      let raw = '';
      let hasDot = false;
      while (i < n && /[0-9_]/.test(source[i])) {
        const c = advance();
        if (c !== '_') raw += c;
      }
      if (i < n && source[i] === '.' && /[0-9]/.test(source[i + 1] ?? '')) {
        hasDot = true;
        raw += advance();
        while (i < n && /[0-9_]/.test(source[i])) {
          const c = advance();
          if (c !== '_') raw += c;
        }
      }
      if (i < n && (source[i] === 'e' || source[i] === 'E')) {
        raw += advance();
        if (i < n && (source[i] === '+' || source[i] === '-')) raw += advance();
        let expDigits = 0;
        while (i < n && /[0-9]/.test(source[i])) {
          raw += advance();
          expDigits++;
        }
        if (expDigits === 0) {
          diagnostics.push({
            severity: 'error',
            line: sl,
            col: sc,
            code: 'SYNTAX_ERROR',
            message: `Invalid number literal "${raw}".`,
          });
        }
      }
      // Reject Groovy numeric suffixes like 10L / 2.5d? Actually handle d/f/L gracefully or warn?
      // Common in QuPath Groovy scripts: 1.5d, 100L -> allow safe numeric suffix d/D/f/F/L/l
      if (i < n && /[dDfFlL]/.test(source[i]) && !/[A-Za-z0-9_]/.test(source[i + 1] ?? '')) {
        advance();
      }
      const num = Number(raw);
      if (!Number.isFinite(num)) {
        diagnostics.push({
          severity: 'error',
          line: sl,
          col: sc,
          code: 'SYNTAX_ERROR',
          message: `Number literal "${raw}" is not finite.`,
        });
      } else if (hasDot && raw === '.') {
        diagnostics.push({
          severity: 'error',
          line: sl,
          col: sc,
          code: 'SYNTAX_ERROR',
          message: 'Invalid number literal.',
        });
      }
      tokens.push({ kind: 'number', text: raw, value: num, line: sl, col: sc, endLine: line, endCol: col });
      continue;
    }

    // Identifiers
    if (/[A-Za-z_]/.test(ch)) {
      const sl = line;
      const sc = col;
      let ident = '';
      while (i < n && /[A-Za-z0-9_]/.test(source[i])) {
        ident += advance();
      }
      tokens.push({ kind: 'ident', text: ident, line: sl, col: sc, endLine: line, endCol: col });
      continue;
    }

    // Punctuation & operators
    const sl = line;
    const sc = col;
    const singleMap: Record<string, TokenKind> = {
      '(': 'lparen',
      ')': 'rparen',
      '[': 'lbracket',
      ']': 'rbracket',
      '{': 'lbrace',
      '}': 'rbrace',
      ',': 'comma',
      ':': 'colon',
      ';': 'semi',
      '.': 'dot',
      '+': 'plus',
      '-': 'minus',
      '*': 'star',
      '/': 'slash',
    };

    if (ch === '=' && source[i + 1] !== '=') {
      advance();
      tokens.push({ kind: 'eq', text: '=', line: sl, col: sc, endLine: line, endCol: col });
      continue;
    }
    if (ch === '!' && source[i + 1] !== '=') {
      advance();
      tokens.push({ kind: 'bang', text: '!', line: sl, col: sc, endLine: line, endCol: col });
      continue;
    }
    if (ch in singleMap) {
      advance();
      tokens.push({ kind: singleMap[ch], text: ch, line: sl, col: sc, endLine: line, endCol: col });
      continue;
    }

    // Known Groovy multi-char operators that aren't in the safe subset
    const two = source.slice(i, i + 2);
    if (['==', '!=', '<=', '>=', '&&', '||', '->', '?.', '*.', '=~', '==~', '++', '--', '+=', '-=', '*=', '/='].includes(two)) {
      advance();
      advance();
      diagnostics.push({
        severity: 'error',
        line: sl,
        col: sc,
        code: 'UNSUPPORTED_GROOVY',
        needsClassic: true,
        message: `Groovy operator "${two}" is not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
      });
      continue;
    }
    if (ch === '<' || ch === '>' || ch === '?' || ch === '@' || ch === '&' || ch === '|' || ch === '^' || ch === '%' || ch === '~') {
      advance();
      diagnostics.push({
        severity: 'error',
        line: sl,
        col: sc,
        code: 'UNSUPPORTED_GROOVY',
        needsClassic: true,
        message: `Groovy syntax "${ch}" is not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
      });
      continue;
    }

    advance();
    diagnostics.push({
      severity: 'error',
      line: sl,
      col: sc,
      code: 'SYNTAX_ERROR',
      message: `Unexpected character "${ch}".`,
    });
  }

  tokens.push({ kind: 'eof', text: '', line, col, endLine: line, endCol: col });
  return { tokens, diagnostics };
}

export function parseScript(source: string): ParseResult {
  const { tokens, diagnostics } = tokenize(source);
  let idx = 0;

  const peek = (offset = 0): Token => tokens[Math.min(idx + offset, tokens.length - 1)];
  const next = (): Token => tokens[Math.min(idx++, tokens.length - 1)];
  const skipNewlines = (): void => {
    while (peek().kind === 'newline') next();
  };
  const skipSeparators = (): void => {
    while (peek().kind === 'newline' || peek().kind === 'semi') next();
  };

  const skipToNextStmt = (): void => {
    let braceDepth = 0;
    while (peek().kind !== 'eof') {
      const k = peek().kind;
      if (k === 'lbrace') {
        braceDepth++;
        next();
        continue;
      }
      if (k === 'rbrace') {
        if (braceDepth > 0) braceDepth--;
        next();
        if (braceDepth === 0) break;
        continue;
      }
      if (braceDepth === 0 && (k === 'newline' || k === 'semi')) {
        next();
        break;
      }
      next();
    }
  };

  const pushErr = (
    tok: Token,
    code: ScriptDiagnostic['code'],
    message: string,
    needsClassic = false,
  ): void => {
    diagnostics.push({ severity: 'error', line: tok.line, col: tok.col, code, message, needsClassic });
  };

  function parsePrimary(): ExprNode | null {
    const t = peek();
    if (t.kind === 'string') {
      next();
      return { kind: 'literal', value: String(t.value ?? ''), span: makeSpan(posOf(t), endOf(t)) };
    }
    if (t.kind === 'number') {
      next();
      return { kind: 'literal', value: Number(t.value ?? 0), span: makeSpan(posOf(t), endOf(t)) };
    }
    if (t.kind === 'ident') {
      if (t.text === 'true' || t.text === 'false') {
        next();
        return { kind: 'literal', value: t.text === 'true', span: makeSpan(posOf(t), endOf(t)) };
      }
      if (t.text === 'null') {
        next();
        return { kind: 'literal', value: null, span: makeSpan(posOf(t), endOf(t)) };
      }
      if (UNSUPPORTED_KEYWORDS.has(t.text)) {
        pushErr(
          t,
          'UNSUPPORTED_GROOVY',
          `Groovy keyword "${t.text}" is not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
          true,
        );
        return null;
      }
      next();
      if (peek().kind === 'lparen') {
        return parseCallAfterName(t);
      }
      if (peek().kind === 'dot') {
        const dot = peek();
        pushErr(
          dot,
          'UNSUPPORTED_GROOVY',
          `Property or method access ("${t.text}. ...") is not supported in the safe script subset. Use built-in commands directly or Open in Classic QuPath.`,
          true,
        );
        return null;
      }
      if (peek().kind === 'lbracket') {
        pushErr(
          peek(),
          'UNSUPPORTED_GROOVY',
          `Subscript indexing ("${t.text}[...]") is not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
          true,
        );
        return null;
      }
      if (peek().kind === 'lbrace') {
        pushErr(
          peek(),
          'UNSUPPORTED_GROOVY',
          'Groovy closures ("{ ... }") are not supported in the safe script subset. Open in Classic QuPath for full Groovy.',
          true,
        );
        return null;
      }
      return { kind: 'ident', name: t.text, span: makeSpan(posOf(t), endOf(t)) };
    }
    if (t.kind === 'lparen') {
      next();
      skipNewlines();
      const inner = parseExpr();
      skipNewlines();
      if (peek().kind === 'rparen') {
        next();
      } else {
        pushErr(peek(), 'SYNTAX_ERROR', 'Expected closing ")".');
      }
      return inner;
    }
    if (t.kind === 'lbracket') {
      return parseArrayOrMap();
    }
    if (t.kind === 'lbrace') {
      pushErr(
        t,
        'UNSUPPORTED_GROOVY',
        'Groovy blocks and closures ("{ ... }") are not supported in the safe script subset. Open in Classic QuPath for full Groovy.',
        true,
      );
      return null;
    }
    pushErr(t, 'SYNTAX_ERROR', `Expected an expression, found ${t.kind === 'eof' ? 'end of script' : `"${t.text}"`}.`);
    return null;
  }

  function parseArrayOrMap(): ExprNode | null {
    const startTok = next(); // consume '['
    skipNewlines();
    // Empty list `[]`
    if (peek().kind === 'rbracket') {
      const endTok = next();
      return { kind: 'array', elements: [], span: makeSpan(posOf(startTok), endOf(endTok)) };
    }
    // Empty Groovy map `[:]`
    if (peek().kind === 'colon' && peek(1).kind === 'rbracket') {
      next();
      const endTok = next();
      return { kind: 'map', entries: [], span: makeSpan(posOf(startTok), endOf(endTok)) };
    }

    const isMapStart =
      (peek().kind === 'ident' || peek().kind === 'string') && peek(1).kind === 'colon';

    if (isMapStart) {
      const entries: { key: string; value: ExprNode; span: SourceSpan }[] = [];
      while (peek().kind !== 'eof' && peek().kind !== 'rbracket') {
        skipNewlines();
        const keyTok = peek();
        if (keyTok.kind !== 'ident' && keyTok.kind !== 'string') {
          pushErr(keyTok, 'SYNTAX_ERROR', 'Expected map key name or string.');
          return null;
        }
        next();
        const key = keyTok.kind === 'string' ? String(keyTok.value ?? '') : keyTok.text;
        if (peek().kind !== 'colon') {
          pushErr(peek(), 'SYNTAX_ERROR', `Expected ":" after map key "${key}".`);
          return null;
        }
        next();
        skipNewlines();
        const val = parseExpr();
        if (!val) return null;
        entries.push({ key, value: val, span: makeSpan(posOf(keyTok), val.span.end) });
        skipNewlines();
        if (peek().kind === 'comma') {
          next();
          skipNewlines();
        } else {
          break;
        }
      }
      if (peek().kind !== 'rbracket') {
        pushErr(peek(), 'SYNTAX_ERROR', 'Expected "]" to close map literal.');
        return null;
      }
      const endTok = next();
      return { kind: 'map', entries, span: makeSpan(posOf(startTok), endOf(endTok)) };
    }

    const elements: ExprNode[] = [];
    while (peek().kind !== 'eof' && peek().kind !== 'rbracket') {
      skipNewlines();
      const el = parseExpr();
      if (!el) return null;
      elements.push(el);
      skipNewlines();
      if (peek().kind === 'comma') {
        next();
        skipNewlines();
      } else {
        break;
      }
    }
    if (peek().kind !== 'rbracket') {
      pushErr(peek(), 'SYNTAX_ERROR', 'Expected "]" to close list literal.');
      return null;
    }
    const endTok = next();
    return { kind: 'array', elements, span: makeSpan(posOf(startTok), endOf(endTok)) };
  }

  function parseCallAfterName(nameTok: Token): Extract<ExprNode, { kind: 'call' }> | null {
    next(); // consume '('
    const args: CallArgNode[] = [];
    skipNewlines();
    while (peek().kind !== 'eof' && peek().kind !== 'rparen') {
      skipNewlines();
      const t = peek();
      let argName: string | undefined;
      const argStart = posOf(t);
      if ((t.kind === 'ident' || t.kind === 'string') && peek(1).kind === 'colon') {
        next();
        next(); // ':'
        argName = t.kind === 'string' ? String(t.value ?? '') : t.text;
        skipNewlines();
      }
      const val = parseExpr();
      if (!val) return null;
      args.push({ name: argName, value: val, span: makeSpan(argStart, val.span.end) });
      skipNewlines();
      if (peek().kind === 'comma') {
        next();
        skipNewlines();
      } else {
        break;
      }
    }
    if (peek().kind !== 'rparen') {
      pushErr(peek(), 'SYNTAX_ERROR', `Expected ")" to close call to ${nameTok.text}.`);
      return null;
    }
    const endTok = next();
    if (peek().kind === 'dot') {
      pushErr(
        peek(),
        'UNSUPPORTED_GROOVY',
        `Chained property or method calls after ${nameTok.text}(...) are not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
        true,
      );
      return null;
    }
    if (peek().kind === 'lbrace') {
      pushErr(
        peek(),
        'UNSUPPORTED_GROOVY',
        `Trailing Groovy closures after ${nameTok.text}(...) are not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
        true,
      );
      return null;
    }
    return { kind: 'call', name: nameTok.text, args, span: makeSpan(posOf(nameTok), endOf(endTok)) };
  }

  function parseUnary(): ExprNode | null {
    const t = peek();
    if (t.kind === 'minus' || t.kind === 'plus' || t.kind === 'bang') {
      next();
      const operand = parseUnary();
      if (!operand) return null;
      const op = t.kind === 'minus' ? '-' : t.kind === 'plus' ? '+' : '!';
      return { kind: 'unary', op, operand, span: makeSpan(posOf(t), operand.span.end) };
    }
    return parsePrimary();
  }

  function parseMulDiv(): ExprNode | null {
    let left = parseUnary();
    if (!left) return null;
    while (peek().kind === 'star' || peek().kind === 'slash') {
      const opTok = next();
      const right = parseUnary();
      if (!right) return null;
      left = {
        kind: 'binary',
        op: opTok.kind === 'star' ? '*' : '/',
        left,
        right,
        span: makeSpan(left.span.start, right.span.end),
      };
    }
    return left;
  }

  function parseExpr(): ExprNode | null {
    let left = parseMulDiv();
    if (!left) return null;
    while (peek().kind === 'plus' || peek().kind === 'minus') {
      const opTok = next();
      const right = parseMulDiv();
      if (!right) return null;
      left = {
        kind: 'binary',
        op: opTok.kind === 'plus' ? '+' : '-',
        left,
        right,
        span: makeSpan(left.span.start, right.span.end),
      };
    }
    return left;
  }

  const statements: StmtNode[] = [];
  skipSeparators();
  while (peek().kind !== 'eof') {
    const t = peek();
    if (t.kind === 'ident' && UNSUPPORTED_KEYWORDS.has(t.text)) {
      const kw = t.text;
      const extra =
        kw === 'import'
          ? 'Remove imports for built-in QuPath commands, or Open in Classic QuPath for full Groovy.'
          : 'Open in Classic QuPath to run full Groovy scripts.';
      pushErr(t, 'UNSUPPORTED_GROOVY', `Groovy "${kw}" statements are not supported in the safe script subset. ${extra}`, true);
      skipToNextStmt();
      skipSeparators();
      continue;
    }

    if (t.kind === 'ident' && t.text === 'def') {
      const defTok = next();
      const nameTok = peek();
      if (nameTok.kind !== 'ident') {
        pushErr(nameTok, 'SYNTAX_ERROR', 'Expected variable name after "def".');
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      if (UNSUPPORTED_KEYWORDS.has(nameTok.text) || nameTok.text === 'def' || nameTok.text === 'true' || nameTok.text === 'false' || nameTok.text === 'null') {
        pushErr(nameTok, 'SYNTAX_ERROR', `"${nameTok.text}" cannot be used as a variable name.`);
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      next();
      if (peek().kind === 'lparen') {
        pushErr(
          peek(),
          'UNSUPPORTED_GROOVY',
          `Custom Groovy method definitions ("def ${nameTok.text}(...)") are not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
          true,
        );
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      if (peek().kind !== 'eq') {
        pushErr(peek(), 'SYNTAX_ERROR', `Expected "=" after "def ${nameTok.text}".`);
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      next();
      const value = parseExpr();
      if (!value) {
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      if (peek().kind !== 'eof' && peek().kind !== 'newline' && peek().kind !== 'semi') {
        pushErr(peek(), 'SYNTAX_ERROR', `Unexpected token "${peek().text}" after variable declaration.`);
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      statements.push({
        kind: 'def',
        name: nameTok.text,
        value,
        span: makeSpan(posOf(defTok), value.span.end),
      });
      skipSeparators();
      continue;
    }

    if (t.kind === 'ident') {
      const nameTok = next();
      if (peek().kind === 'lparen') {
        const call = parseCallAfterName(nameTok);
        if (!call) {
          skipToNextStmt();
          skipSeparators();
          continue;
        }
        if (peek().kind !== 'eof' && peek().kind !== 'newline' && peek().kind !== 'semi') {
          pushErr(peek(), 'SYNTAX_ERROR', `Unexpected token "${peek().text}" after command call.`);
          skipToNextStmt();
          skipSeparators();
          continue;
        }
        statements.push({ kind: 'call', call, span: call.span });
        skipSeparators();
        continue;
      }

      // Support Groovy paren-less `println "hello"` / `print value` on the same line
      if (BARE_ARG_COMMANDS.has(nameTok.text) && peek().kind !== 'newline' && peek().kind !== 'semi' && peek().kind !== 'eof') {
        const argExpr = parseExpr();
        if (!argExpr) {
          skipToNextStmt();
          skipSeparators();
          continue;
        }
        if (peek().kind !== 'eof' && peek().kind !== 'newline' && peek().kind !== 'semi') {
          pushErr(peek(), 'SYNTAX_ERROR', `Unexpected token "${peek().text}" after ${nameTok.text}.`);
          skipToNextStmt();
          skipSeparators();
          continue;
        }
        const call: Extract<ExprNode, { kind: 'call' }> = {
          kind: 'call',
          name: nameTok.text,
          args: [{ value: argExpr, span: argExpr.span }],
          span: makeSpan(posOf(nameTok), argExpr.span.end),
        };
        statements.push({ kind: 'call', call, span: call.span });
        skipSeparators();
        continue;
      }

      if (peek().kind === 'eq') {
        pushErr(
          peek(),
          'UNSUPPORTED_GROOVY',
          `Variable reassignment ("${nameTok.text} = ...") is not supported; use "def ${nameTok.text} = ..." once.`,
          true,
        );
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      if (peek().kind === 'dot') {
        pushErr(
          peek(),
          'UNSUPPORTED_GROOVY',
          `Property or method calls ("${nameTok.text}. ...") are not supported in the safe script subset. Use built-in commands directly or Open in Classic QuPath.`,
          true,
        );
        skipToNextStmt();
        skipSeparators();
        continue;
      }
      if (peek().kind === 'lbrace') {
        pushErr(
          peek(),
          'UNSUPPORTED_GROOVY',
          `Groovy closures ("${nameTok.text} { ... }") are not supported in the safe script subset. Open in Classic QuPath for full Groovy.`,
          true,
        );
        skipToNextStmt();
        skipSeparators();
        continue;
      }

      pushErr(
        nameTok,
        'SYNTAX_ERROR',
        `Expected a command call like "${nameTok.text}(...)" or "def ${nameTok.text} = ...".`,
      );
      skipToNextStmt();
      skipSeparators();
      continue;
    }

    if (t.kind === 'lbrace') {
      pushErr(
        t,
        'UNSUPPORTED_GROOVY',
        'Groovy blocks ("{ ... }") are not supported in the safe script subset. Open in Classic QuPath for full Groovy.',
        true,
      );
      skipToNextStmt();
      skipSeparators();
      continue;
    }

    pushErr(t, 'SYNTAX_ERROR', `Unexpected token "${t.text}" at start of statement.`);
    skipToNextStmt();
    skipSeparators();
  }

  return { ast: { statements }, diagnostics };
}
