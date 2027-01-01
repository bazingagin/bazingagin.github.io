// A tiny inline-markdown subset for short site copy (bio, project blurbs):
// [text](url), *em*, **strong**, `code`. Everything else is literal text.

const LINK = /\[([^\]]+)\]\(([^)\s]+)\)/g;
const STRONG = /\*\*([^*]+)\*\*/g;
const EM = /\*([^*]+)\*/g;
const CODE = /`([^`]+)`/g;
// http(s), mailto, or a path on this site ("/x" but not "//host" or "/\\host").
const SAFE_URL = /^(https?:\/\/|mailto:|\/(?![/\\]))/;
const HELD = /\u0000(\d+)\u0000/g;

function escapeHtml(text: string): string {
  return text
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function link(label: string, url: string): string {
  if (!SAFE_URL.test(url)) return label;
  const external = !url.startsWith('/');
  return `<a href="${url}"${external ? ' target="_blank" rel="noopener"' : ''}>${label}</a>`;
}

function emphasis(text: string): string {
  return text.replace(STRONG, '<strong>$1</strong>').replace(EM, '<em>$1</em>');
}

export function inlineToHtml(source: string): string {
  // Finished links and code are held aside so emphasis markers inside a URL or
  // a code span are never rewritten.
  const held: string[] = [];
  const hold = (html: string) => `\u0000${held.push(html) - 1}\u0000`;
  const text = escapeHtml(source)
    .replace(CODE, (_m, code: string) => hold(`<code>${code}</code>`))
    .replace(LINK, (_m, label: string, url: string) => hold(link(emphasis(label), url)));
  return emphasis(text).replace(HELD, (_m, index: string) => held[Number(index)]);
}

export function inlineToText(source: string): string {
  return source.replace(LINK, '$1').replace(STRONG, '$1').replace(EM, '$1').replace(CODE, '$1');
}
