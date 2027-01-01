// Turns the math in the FrameWAM post ($…$ and $$…$$, written for MathJax in the bundle)
// into KaTeX markup, the way the site's other posts get theirs at build time. The post's
// blocks are raw HTML, which the site's markdown step does not look into for math, so
// it is done here, once, at import.
//
// Math is looked for where MathJax looks for it on the bundle's own page: in text, not
// inside tags, <code> or <pre>, with "\$" standing for a dollar sign. What MathJax would
// set and this tool cannot (\( \), \[ \], a bare \begin) stops the import.
//
// Usage: node render_math.mjs <the post's .md>
import { readFileSync, writeFileSync } from 'node:fs';
import katex from 'katex';

/** Where no math is looked for: code, math that is already set, and the tags themselves. */
const SKIPPED = /<pre\b[\s\S]*?<\/pre>|<code\b[\s\S]*?<\/code>|<annotation\b[\s\S]*?<\/annotation>|<(?:"[^"]*"|'[^']*'|[^'">])*>/g;
const MATH = /\$\$([\s\S]+?)\$\$|\$([^$\n]+?)\$/g;
const ESCAPED_DOLLAR = /\\\$/g;
const DOLLAR_ENTITY = '&#36;';
const UNSUPPORTED = /\\\(|\\\[|\\begin\{/;
const ENTITIES = { '&amp;': '&', '&lt;': '<', '&gt;': '>', [DOLLAR_ENTITY]: '\\$' };
const FRONT_MATTER_END = '\n---';

/**
 * TeX as the author wrote it (the page's HTML escapes &, < and >), on one line: KaTeX
 * copies the source into its output, and line breaks mean nothing in math.
 */
function unescape(tex) {
  return tex.replace(/&(?:amp|lt|gt|#36);/g, (entity) => ENTITIES[entity]).replace(/\s+/g, ' ');
}

function render(tex, displayMode) {
  // throwOnError: a formula KaTeX cannot set stops the import instead of shipping red text.
  const markup = katex.renderToString(unescape(tex).trim(), { displayMode, throwOnError: true, strict: false });
  // KaTeX draws a root sign as an SVG path whose data is written over several lines.
  // The post's blocks are raw HTML in markdown, where a blank line would end the block,
  // so the formula is kept on one line (in path data a line break is only a separator).
  return markup.replace(/\s*\n\s*/g, ' ');
}

/** One stretch of text between tags, its math set. Returns the new text and how many formulas it held. */
function renderText(text) {
  const kept = text.replace(ESCAPED_DOLLAR, DOLLAR_ENTITY);
  const around = kept.replace(MATH, ' ');
  if (around.includes('$')) throw new Error(`a "$" without its partner: ${around.trim().slice(0, 80)}`);
  if (UNSUPPORTED.test(around)) throw new Error(`math written with \\( \\[ or \\begin, which this tool does not set: ${around.trim().slice(0, 80)}`);
  const formulas = [...kept.matchAll(MATH)];
  const set = kept.replace(MATH, (_whole, display, inline) => (display !== undefined ? render(display, true) : render(inline, false)));
  return { text: set, count: formulas.length };
}

/** The post's body with its math set: every stretch of text, with what is skipped left as it is. */
function renderBody(body) {
  const skips = [...body.matchAll(SKIPPED)];
  const starts = [0, ...skips.map((skip) => skip.index + skip[0].length)];
  const pieces = starts.map((start, i) => renderText(body.slice(start, i < skips.length ? skips[i].index : body.length)));
  const text = pieces.map((piece, i) => piece.text + (i < skips.length ? skips[i][0] : '')).join('');
  return { text, count: pieces.reduce((sum, piece) => sum + piece.count, 0) };
}

function main() {
  const path = process.argv[2];
  if (!path) throw new Error("usage: node render_math.mjs <the post's .md>");
  const source = readFileSync(path, 'utf8');
  const close = source.indexOf(FRONT_MATTER_END, FRONT_MATTER_END.length);
  if (!source.startsWith('---\n') || close < 0) throw new Error(`${path} has no front matter`);
  const end = close + FRONT_MATTER_END.length;
  const body = renderBody(source.slice(end));
  writeFileSync(path, source.slice(0, end) + body.text);
  process.stderr.write(`math: ${body.count} formulas rendered\n`);
}

try {
  main();
} catch (error) {
  process.stderr.write(`render_math: ${error instanceof Error ? error.message : String(error)}\n`);
  process.exit(1);
}
