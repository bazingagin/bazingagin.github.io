// Takes a rendered blog post apart so the dial can show it at different sizes: the
// opening, then one part per second-level heading. It works on the HTML the markdown
// renderer produced and only cuts it; nothing is rewritten (see the "loses nothing" test).

export interface PostSection {
  /** The heading's anchor, e.g. "main-idea". */
  readonly id: string;
  /** The heading as plain text. */
  readonly title: string;
  /** The heading's own markup (it can hold emphasis or math). */
  readonly heading: string;
  /** Everything from after the heading up to the next second-level heading. */
  readonly body: string;
}

export interface PostParts {
  /** Everything before the first second-level heading. */
  readonly opening: string;
  readonly sections: readonly PostSection[];
}

const SECTION_TAG = 'h2';
/** A whole second-level heading: its attributes and what is inside it. */
const SECTION_HEADING = /<h2\b([^>]*)>([\s\S]*?)<\/h2>/;
const ID_ATTRIBUTE = /\bid="([^"]*)"/;
const TAG = /<[^>]*>/g;
/** One tag, in parts: "/" if it closes, its name, and its attributes (a quoted value may hold a ">"). */
const TAG_PARTS = /<(\/?)([a-zA-Z][a-zA-Z0-9-]*)((?:"[^"]*"|'[^']*'|[^'">])*)>/g;
/** Elements that are never closed, so they do not count towards how deep a tag is. */
const VOID_TAGS: ReadonlySet<string> = new Set(['area', 'base', 'br', 'col', 'embed', 'hr', 'img', 'input', 'link', 'meta', 'source', 'track', 'wbr']);
/** An `id`, or a link to a place on the same page, among a tag's attributes. */
const ID_OR_PLACE = /(?<=\s)(id|href)="(#?)([^"]*)"/g;
const LINK_TAG = /<\/?a(?:\s[^>]*)?>/gi;
/** Put in front of an id that had to make way (see freeIds). */
const FREED_PREFIX = 'post-';
const ENTITY = /&(#x[0-9a-f]+|#\d+|[a-z]+);/gi;
const NAMED_ENTITIES: Readonly<Record<string, string>> = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' };
const HEX = 16;
/** A paragraph that says only "tl;dr" (in bold), directly followed by a list. */
const TLDR_LABEL = /<p>\s*<(strong|b)>\s*tl;?dr:?\s*<\/\1>\s*:?\s*<\/p>\s*<(ol|ul)\b[^>]*>/i;
/** A paragraph that opens with a numbered marker, "[3] …": one footnote or reference. */
const NUMBERED_ENTRY = /<p>\s*\[\d+\]/g;
/** Where a numbered list opens. */
const NUMBERED_LIST = /<ol\b[^>]*>/i;
/** A list, or a list item, opening or closing. */
const LIST_MARK = /<(\/?)(ol|ul|li)\b[^>]*>/gi;
/** Headings of the parts that come after the text proper. */
const APPARATUS = /^(references?|footnotes?|notes|bibliography|acknowledge?ments?)$/i;

function decodeEntity(whole: string, name: string): string {
  if (name.startsWith('#x') || name.startsWith('#X')) return String.fromCodePoint(Number.parseInt(name.slice(2), HEX));
  if (name.startsWith('#')) return String.fromCodePoint(Number(name.slice(1)));
  return NAMED_ENTITIES[name.toLowerCase()] ?? whole;
}

function plainText(html: string): string {
  return html.replace(TAG, '').replace(ENTITY, decodeEntity).trim();
}

/** Where each second-level heading that is not inside another element (a quote, a footnotes block) starts. */
function topLevelHeadings(html: string): number[] {
  let depth = 0;
  const starts: number[] = [];
  for (const tag of html.matchAll(TAG_PARTS)) {
    const name = tag[2].toLowerCase();
    const opens = tag[1] === '' && !VOID_TAGS.has(name) && !tag[3].endsWith('/');
    if (opens && depth === 0 && name === SECTION_TAG) starts.push(tag.index);
    if (opens) depth += 1;
    else if (tag[1] === '/') depth -= 1;
  }
  return starts;
}

/**
 * Cuts a rendered post at its second-level headings. Only headings that stand on their
 * own are cut at: one inside a quote or a footnotes block stays in the part it is in.
 */
export function splitPost(html: string): PostParts {
  const headingAt = new RegExp(SECTION_HEADING.source, 'y');
  const headings = topLevelHeadings(html).flatMap((start) => {
    headingAt.lastIndex = start;
    const found = headingAt.exec(html);
    return found ? [{ start, whole: found[0], attributes: found[1], inner: found[2] }] : [];
  });
  const sections = headings.map((heading, index) => ({
    id: ID_ATTRIBUTE.exec(heading.attributes)?.[1] || `section-${index + 1}`,
    title: plainText(heading.inner),
    heading: heading.inner,
    body: html.slice(heading.start + heading.whole.length, headings[index + 1]?.start ?? html.length),
  }));
  return { opening: headings.length > 0 ? html.slice(0, headings[0].start) : html, sections };
}

/** Every id in the HTML (only real attributes, not text that looks like one). */
function idsIn(html: string): Set<string> {
  const ids = [...html.matchAll(TAG_PARTS)].flatMap((tag) => [...tag[3].matchAll(ID_OR_PLACE)].filter((found) => found[1] === 'id').map((found) => found[3]));
  return new Set(ids);
}

/**
 * Renames the ids in `html` that are `taken` (the page needs those names for itself:
 * "#summary" is a setting of the dial, not a heading called Summary), and the links
 * inside the same HTML that point at them. Everything else is left as it is.
 */
export function freeIds(html: string, taken: ReadonlySet<string>): string {
  const ids = idsIn(html);
  const clash = [...ids].find((id) => taken.has(id) && ids.has(freedId(id, taken)));
  if (clash !== undefined) throw new Error(`freeIds: cannot rename the id "${clash}", "${freedId(clash, taken)}" is in use too`);
  const rename = (whole: string, name: string, hash: string, value: string): string => {
    const namesPlace = name === 'href' ? hash === '#' : hash === '';
    return namesPlace ? `${name}="${hash}${freedId(value, taken)}"` : whole;
  };
  return html.replace(TAG_PARTS, (tag, closing: string, name: string, attributes: string) =>
    closing === '/' ? tag : `<${name}${attributes.replace(ID_OR_PLACE, rename)}>`,
  );
}

/** The id a block ends up with on the page: its own, or the one freeIds gives it when `taken` claims that name. */
export function freedId(id: string, taken: ReadonlySet<string>): string {
  return taken.has(id) ? `${FREED_PREFIX}${id}` : id;
}

/** A piece of markup without its links: the words stay, the <a> tags go. For putting a heading inside a link. */
export function unlink(html: string): string {
  return html.replace(LINK_TAG, '');
}

/** Where the list that opens just before `from` ends (after its closing tag), or null if it never does. */
function closingOf(html: string, tag: string, from: number): number | null {
  const marks = new RegExp(`<(/?)${tag}\\b[^>]*>`, 'gi');
  marks.lastIndex = from;
  let depth = 1;
  for (let mark = marks.exec(html); mark; mark = marks.exec(html)) {
    depth += mark[1] === '/' ? -1 : 1;
    if (depth === 0) return mark.index + mark[0].length;
  }
  return null;
}

/**
 * The post's own tl;dr, if it has one: the list that follows a paragraph saying only
 * "tl;dr". Returned as written, so the author's summary is shown in the author's words.
 */
export function liftTldr(opening: string): string | null {
  const label = TLDR_LABEL.exec(opening);
  if (!label) return null;
  const afterOpenTag = label.index + label[0].length;
  const end = closingOf(opening, label[2], afterOpenTag);
  return end === null ? null : opening.slice(label.index + label[0].lastIndexOf('<'), end);
}

/** Whether a section is apparatus (references, footnotes) rather than part of the text. */
export function isApparatus(title: string): boolean {
  return APPARATUS.test(title.trim());
}

/** The keys of `notes` that name none of `sections`: a draft written for a heading (or a post) that has since changed. */
export function unknownKeys(notes: Readonly<Record<string, unknown>>, sections: readonly { readonly id: string }[]): string[] {
  const ids = new Set(sections.map((section) => section.id));
  return Object.keys(notes).filter((key) => !ids.has(key));
}

/** How many items the first numbered list in `body` holds. The items of a list inside an item are part of that item. */
function numberedListItems(body: string): number {
  const open = NUMBERED_LIST.exec(body);
  if (!open) return 0;
  const marks = new RegExp(LIST_MARK.source, LIST_MARK.flags);
  marks.lastIndex = open.index + open[0].length;
  let depth = 1;
  let items = 0;
  for (let mark = marks.exec(body); mark && depth > 0; mark = marks.exec(body)) {
    const closing = mark[1] === '/';
    if (mark[2].toLowerCase() !== 'li') depth += closing ? -1 : 1;
    else if (!closing && depth === 1) items += 1;
  }
  return items;
}

/**
 * How many numbered entries a references or footnotes section holds: its paragraphs
 * that open with a marker ("[1] …") or, when it has none, the items of its numbered list.
 */
export function countEntries(body: string): number {
  return body.match(NUMBERED_ENTRY)?.length ?? numberedListItems(body);
}
