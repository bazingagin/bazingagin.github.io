// Turn the small amount of LaTeX found in BibTeX fields into plain Unicode text.
// Deliberately modest: it covers what bibliographies actually contain.

const MATH_SYMBOLS: Readonly<Record<string, string>> = {
  times: '×',
  alpha: 'α',
  beta: 'β',
  gamma: 'γ',
  lambda: 'λ',
  mu: 'μ',
  pi: 'π',
  approx: '≈',
  sim: '∼',
  leq: '≤',
  geq: '≥',
  neq: '≠',
  pm: '±',
  infty: '∞',
  rightarrow: '→',
  to: '→',
};

const ACCENTS: Readonly<Record<string, string>> = {
  '"': '\u0308',
  "'": '\u0301',
  '`': '\u0300',
  '^': '\u0302',
  '~': '\u0303',
  c: '\u0327',
  v: '\u030C',
};

const KEPT_TILDE = '\u0000';
const KEPT_DOLLAR = '\u0001';

// Letters LaTeX writes as commands: {\o} {\L} {\ss} ...
const LETTERS: Readonly<Record<string, string>> = {
  o: 'ø', O: 'Ø', l: 'ł', L: 'Ł', ss: 'ß', ae: 'æ', AE: 'Æ', aa: 'å', AA: 'Å', oe: 'œ', OE: 'Œ', i: 'ı', j: 'ȷ',
};
const LETTER = /\\(ss|ae|AE|aa|AA|oe|OE|[oOlLij])(?![A-Za-z])\s?/g;
const ESCAPED = /\\([%&$#_])/g;
const SYMBOL = /\\([a-zA-Z]+)\s?/g;
// \"o  \"{o}  \'\i  \'{\i}  — braces are only ever consumed in pairs.
const ACCENT = /\\(["'`^~])(?:\{\\?([A-Za-z])\}|\\?([A-Za-z]))/g;
// \c{c}  \v{s}
const ACCENT_NAMED = /\\([cv])\{([A-Za-z])\}/g;
const FORMATTING = /\\(?:emph|textit|textbf|texttt|textsc|text|mathrm|mathit|mathbf|mathsf|mathcal|mathbb|boldsymbol|bm|operatorname)\{([^{}]*)\}/g;

function convertMath(body: string): string {
  return body.replace(SYMBOL, (whole, name: string) => MATH_SYMBOLS[name] ?? whole);
}

function stripBraces(text: string): string {
  let out = text;
  for (let prev = ''; prev !== out; ) {
    prev = out;
    out = out.replace(/\{([^{}]*)\}/g, '$1');
  }
  return out;
}

const accented = (letter: string, mark: string) => (letter + ACCENTS[mark]).normalize('NFC');

export function latexToText(input: string): string {
  const text = input
    .replace(/\s+/g, ' ')
    // An escaped dollar is money, not the start of maths.
    .replace(/\\\$/g, KEPT_DOLLAR)
    .replace(/\{``\}|``/g, '“')
    .replace(/\{''\}|''/g, '”')
    .replace(/\{'\}/g, '’')
    .replace(/\{--\}|(?<!-)--(?!-)/g, '–')
    .replace(/---/g, '—')
    .replace(ACCENT, (_m, mark: string, braced: string | undefined, bare: string | undefined) => accented(braced ?? bare ?? '', mark))
    .replace(ACCENT_NAMED, (_m, mark: string, letter: string) => accented(letter, mark))
    .replace(LETTER, (_m, name: string) => LETTERS[name])
    .replace(/\$([^$]*)\$/g, (_m, body: string) => convertMath(body))
    .replace(FORMATTING, '$1')
    .replace(/\{\\([%&$#_])\}/g, '$1')
    .replace(ESCAPED, '$1')
    // "~" is a non-breaking space in LaTeX, except when it starts a number
    // ("a ~2.0x improvement"), where the author means "about".
    .replace(/(?<=^|[\s(])~(?=\d)/g, KEPT_TILDE)
    .replace(/~/g, ' ')
    .replaceAll(KEPT_TILDE, '~')
    .replaceAll(KEPT_DOLLAR, '$');
  return stripBraces(text).replace(/\s+/g, ' ').trim();
}
