#!/usr/bin/env node
// Render ONE blog markdown file through the same pipeline the site uses
// (GFM + remark-math + KaTeX) and report problems, without running a full build.
//
//   node scripts/check-post.mjs src/content/blog/gzip.md [--out /tmp/gzip.html]
//
// Exit code 1 when there are KaTeX errors or missing images.
import { readFile, writeFile, access } from 'node:fs/promises';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { unified } from 'unified';
import remarkParse from 'remark-parse';
import remarkGfm from 'remark-gfm';
import remarkMath from 'remark-math';
import remarkRehype from 'remark-rehype';
import rehypeKatex from 'rehype-katex';
import rehypeStringify from 'rehype-stringify';

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const [file, ...rest] = process.argv.slice(2);
if (!file) {
  console.error('usage: node scripts/check-post.mjs <post.md> [--out file.html]');
  process.exit(2);
}
const outIdx = rest.indexOf('--out');
const outFile = outIdx >= 0 ? rest[outIdx + 1] : null;

const raw = await readFile(path.resolve(file), 'utf8');
const fm = raw.match(/^---\n([\s\S]*?)\n---\n/);
const body = fm ? raw.slice(fm[0].length) : raw;

const katexErrors = [];
const vfile = await unified()
  .use(remarkParse)
  .use(remarkGfm)
  .use(remarkMath)
  .use(remarkRehype, { allowDangerousHtml: true })
  .use(rehypeKatex, { strict: false, throwOnError: false })
  .use(rehypeStringify, { allowDangerousHtml: true })
  .process(body);
for (const m of vfile.messages) katexErrors.push(String(m));
const html = String(vfile);

const count = (re) => (html.match(re) || []).length;
const errorSpans = count(/class="katex-error"/g);
const imgs = [...html.matchAll(/<img[^>]*\ssrc="([^"]+)"/g)].map((m) => m[1]);
const missing = [];
for (const src of imgs) {
  if (/^https?:/.test(src)) continue;
  try {
    await access(path.join(root, 'public', decodeURIComponent(src)));
  } catch {
    missing.push(src);
  }
}
const leftovers = [...body.matchAll(/\{\{[^}]*\}\}|\{%[^%]*%\}|<d-[a-z-]+|\{:[^}]*\}/g)].map((m) => m[0]);

console.log(`front matter : ${fm ? 'yes' : 'MISSING'}`);
console.log(`headings     : h2=${count(/<h2/g)} h3=${count(/<h3/g)} h4=${count(/<h4/g)}`);
console.log(`math         : inline=${count(/class="katex"/g) - count(/class="katex-display"/g)} display=${count(/class="katex-display"/g)}`);
console.log(`code blocks  : ${count(/<pre>/g)}`);
console.log(`images       : ${imgs.length} (${missing.length} missing)`);
console.log(`katex errors : ${errorSpans + katexErrors.length}`);
for (const e of katexErrors) console.log('  - ' + e);
for (const m of missing) console.log('  - missing image: ' + m);
for (const l of leftovers) console.log('  - leftover Jekyll/distill syntax: ' + l);
// Raw "$" left in the output usually means math that failed to parse as math.
const stray = [...html.replace(/<annotation[\s\S]*?<\/annotation>/g, '').replace(/<pre>[\s\S]*?<\/pre>/g, '').matchAll(/[^<>\n]{0,40}\$[^<>\n]{0,40}/g)].map((m) => m[0]);
if (stray.length) {
  console.log(`stray "$"    : ${stray.length}`);
  for (const s of stray.slice(0, 20)) console.log('  - ' + s.trim());
}
if (outFile) {
  await writeFile(outFile, `<!doctype html><meta charset="utf-8"><link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16/dist/katex.min.css"><body style="max-width:720px;margin:2rem auto;font:16px/1.6 system-ui">${html}`);
  console.log(`wrote ${outFile}`);
}
process.exit(errorSpans + katexErrors.length + missing.length + leftovers.length > 0 ? 1 : 0);
