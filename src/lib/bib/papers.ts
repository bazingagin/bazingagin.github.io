// papers.bib entries -> display-ready publications.
import { latexToText } from './latex';
import { parseBib, type BibEntry } from './parse';

export interface Author {
  readonly name: string;
  readonly isMe: boolean;
  /** Marked with "*" in the bibliography: equal contribution. */
  readonly equal: boolean;
}

export interface PaperLink {
  readonly label: string;
  readonly href: string;
}

export interface Paper {
  readonly key: string;
  readonly title: string;
  readonly authors: readonly Author[];
  readonly venue: string;
  /** Short venue tag, e.g. "CVPR 2026". */
  readonly abbr: string;
  readonly year: number;
  readonly abstract: string | null;
  readonly links: readonly PaperLink[];
  readonly selected: boolean;
  /** Awards found in the venue text, e.g. "Best Paper Award". */
  readonly badges: readonly string[];
  /** Clean BibTeX for copy/paste (site-only fields removed). */
  readonly bibtex: string;
}

export interface LoadOptions {
  readonly me: { readonly given: string; readonly family: string };
}

// An award counts only as a note at the very end of the venue ("…, Best Paper Award,"),
// so ordinary names like "Behavioral and Brain Sciences" are left alone.
const AWARDS: ReadonlyArray<readonly [RegExp, string]> = [
  [/[\s,(]+Best Paper Award[\s,.)]*$/i, 'Best Paper Award'],
  [/[\s,(]+Spotlight[\s,.)]*$/i, 'Spotlight'],
  [/[\s,(]+Oral(?: Presentation)?[\s,.)]*$/i, 'Oral'],
];
/** al-folio keeps files named without a URL (pdf={paper.pdf}) in this folder. */
const LOCAL_FILE_DIR = '/assets/pdf/';

// Fields that only exist to drive the website, not part of the citation.
const SITE_ONLY_FIELDS = new Set(['abbr', 'selected', 'abstract', 'pdf', 'html', 'supp', 'arxiv', 'code', 'bibtex_show', 'preview']);

function parseAuthor(raw: string, me: LoadOptions['me']): Author {
  const text = latexToText(raw);
  if (text.toLowerCase() === 'others') return { name: 'et al.', isMe: false, equal: false };
  const equal = text.includes('*');
  const clean = text.replace(/\*/g, '').trim();
  const comma = clean.indexOf(',');
  const [given, family] =
    comma >= 0
      ? [clean.slice(comma + 1).trim(), clean.slice(0, comma).trim()]
      : [clean.split(' ').slice(0, -1).join(' '), clean.split(' ').slice(-1)[0]];
  const isMe = family === me.family && given.startsWith(me.given);
  return { name: `${given} ${family}`.trim(), isMe, equal };
}

/** Split award notes ("..., Best Paper Award,") off a venue string. */
function stripAwards(text: string): { venue: string; badges: string[] } {
  const found = AWARDS.find(([pattern]) => pattern.test(text));
  if (!found) return { venue: text.replace(/[\s,.]+$/, ''), badges: [] };
  // Peel one trailing award off and look again ("…, Oral, Best Paper Award").
  const rest = stripAwards(text.replace(found[0], ''));
  return { venue: rest.venue, badges: [...rest.badges, found[1]] };
}

function fileLink(value: string | undefined): string | undefined {
  if (!value) return undefined;
  return /^(https?:)?\/\//.test(value) || value.startsWith('/') ? value : `${LOCAL_FILE_DIR}${value}`;
}

function parseVenue(raw: string): { venue: string; badges: string[] } {
  return stripAwards(latexToText(raw));
}

function buildLinks(f: BibEntry['fields']): PaperLink[] {
  const candidates: Array<[string, string | undefined]> = [
    ['arXiv', f.arxiv && `https://arxiv.org/abs/${f.arxiv}`],
    ['HTML', f.html],
    ['PDF', fileLink(f.pdf)],
    ['Supp', fileLink(f.supp)],
    ['Code', f.code],
  ];
  const links = candidates.flatMap(([label, href]) => (href ? [{ label, href }] : []));
  return links.length === 0 && f.url ? [{ label: 'Paper', href: f.url }] : links;
}

export function prettyAbbr(abbr: string | undefined): string {
  return (abbr ?? '').replace(/^([A-Za-z]+)(\d{4})$/, '$1 $2');
}

export function toBibtex(entry: BibEntry): string {
  const lines = Object.entries(entry.fields)
    .filter(([name]) => !SITE_ONLY_FIELDS.has(name))
    .map(([name, raw]) => {
      const value = raw.replace(/\s+/g, ' ').trim();
      if (name === 'month' && /^[a-z]{3}$/.test(value)) return `  month = ${value}`;
      if (name === 'booktitle') return `  booktitle = {${stripAwards(value).venue}}`;
      return `  ${name} = {${value}}`;
    });
  return `@${entry.type}{${entry.key},\n${lines.join(',\n')}\n}`;
}

export function toPaper(entry: BibEntry, opts: LoadOptions): Paper {
  const f = entry.fields;
  const year = Number(f.year);
  if (!Number.isInteger(year)) throw new Error(`papers.bib: entry "${entry.key}" has no valid year`);
  const { venue, badges } = parseVenue(f.booktitle ?? f.journal ?? '');
  return {
    key: entry.key,
    title: latexToText(f.title ?? ''),
    authors: (f.author ?? '').split(/\s+and\s+/).filter(Boolean).map((a) => parseAuthor(a, opts.me)),
    venue,
    abbr: prettyAbbr(f.abbr),
    year,
    abstract: f.abstract ? latexToText(f.abstract) : null,
    links: buildLinks(f),
    selected: f.selected === 'true',
    badges,
    bibtex: toBibtex(entry),
  };
}

/** Newest year first; within a year the order of the .bib file is kept. */
export function loadPapers(bibText: string, opts: LoadOptions): Paper[] {
  const entries = parseBib(bibText);
  const repeated = entries.find((entry, i) => entries.findIndex((other) => other.key === entry.key) !== i);
  if (repeated) throw new Error(`papers.bib: the key "${repeated.key}" is used by more than one entry`);
  return entries
    .map((entry, index) => ({ paper: toPaper(entry, opts), index }))
    .sort((a, b) => b.paper.year - a.paper.year || a.index - b.index)
    .map(({ paper }) => paper);
}

export function groupByYear(papers: readonly Paper[]): Array<{ year: number; papers: Paper[] }> {
  const groups = new Map<number, Paper[]>();
  for (const p of papers) groups.set(p.year, [...(groups.get(p.year) ?? []), p]);
  return [...groups.entries()].sort((a, b) => b[0] - a[0]).map(([year, list]) => ({ year, papers: list }));
}
