// Minimal BibTeX reader for the site's own papers.bib (al-folio flavoured).
// It understands entries, {braced} / "quoted" / bare values and `#` concatenation,
// and fails loudly on malformed input so a typo breaks the build, not the page.

export interface BibEntry {
  readonly type: string;
  readonly key: string;
  readonly fields: Readonly<Record<string, string>>;
  /** Exact source text of the entry, from "@" to its closing brace. */
  readonly raw: string;
}

const SKIPPED_TYPES = new Set(['comment', 'string', 'preamble']);

class Cursor {
  pos = 0;
  constructor(readonly text: string) {}

  get done(): boolean {
    return this.pos >= this.text.length;
  }
  peek(): string {
    return this.text[this.pos] ?? '';
  }
  skipSpace(): void {
    while (!this.done && /\s/.test(this.peek())) this.pos++;
  }
  /** Read characters while `test` matches; returns what was read. */
  take(test: RegExp): string {
    const start = this.pos;
    while (!this.done && test.test(this.peek())) this.pos++;
    return this.text.slice(start, this.pos);
  }
}

function fail(message: string, key: string, c: Cursor): never {
  const line = c.text.slice(0, c.pos).split('\n').length;
  throw new Error(`papers.bib: ${message} in entry "${key}" (line ${line})`);
}

/** Read a {...} group; cursor sits on the opening brace. Returns the inside. */
function readBraced(c: Cursor, key: string): string {
  const start = ++c.pos;
  let depth = 1;
  while (!c.done) {
    const ch = c.peek();
    if (ch === '\\') c.pos++;
    else if (ch === '{') depth++;
    else if (ch === '}' && --depth === 0) return c.text.slice(start, c.pos++);
    c.pos++;
  }
  return fail('unterminated "{"', key, c);
}

/** Read a "..." string; quotes inside braces do not end it. */
function readQuoted(c: Cursor, key: string): string {
  const start = ++c.pos;
  let depth = 0;
  while (!c.done) {
    const ch = c.peek();
    if (ch === '\\') c.pos++;
    else if (ch === '{') depth++;
    else if (ch === '}') depth--;
    else if (ch === '"' && depth === 0) return c.text.slice(start, c.pos++);
    c.pos++;
  }
  return fail('unterminated string', key, c);
}

function readValue(c: Cursor, key: string): string {
  const parts: string[] = [];
  for (;;) {
    c.skipSpace();
    const ch = c.peek();
    if (ch === '{') parts.push(readBraced(c, key));
    else if (ch === '"') parts.push(readQuoted(c, key));
    else {
      const bare = c.take(/[^\s,}#]/);
      if (!bare) fail('missing value', key, c);
      parts.push(bare);
    }
    c.skipSpace();
    if (c.peek() !== '#') return parts.join('');
    c.pos++;
  }
}

function readFields(c: Cursor, key: string): Record<string, string> {
  const fields: Record<string, string> = {};
  for (;;) {
    c.take(/[\s,]/);
    if (c.done) fail('unterminated entry', key, c);
    if (c.peek() === '}') {
      c.pos++;
      return fields;
    }
    const name = c.take(/[\w-]/).toLowerCase();
    if (!name) fail(`unexpected "${c.peek()}"`, key, c);
    c.skipSpace();
    if (c.peek() !== '=') fail(`expected "=" after "${name}"`, key, c);
    c.pos++;
    fields[name] = readValue(c, key);
  }
}

export function parseBib(text: string): BibEntry[] {
  const c = new Cursor(text);
  const entries: BibEntry[] = [];
  while (!c.done) {
    if (c.peek() !== '@') {
      c.pos++;
      continue;
    }
    const start = c.pos++;
    const type = c.take(/[A-Za-z]/).toLowerCase();
    c.skipSpace();
    if (!type || c.peek() !== '{') continue;
    if (SKIPPED_TYPES.has(type)) {
      readBraced(c, `@${type}`);
      continue;
    }
    c.pos++;
    c.skipSpace();
    const key = c.take(/[^\s,}]/);
    const fields = readFields(c, key);
    entries.push({ type, key, fields, raw: text.slice(start, c.pos) });
  }
  return entries;
}
