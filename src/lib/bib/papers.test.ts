import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { describe, expect, it } from 'vitest';
import { groupByYear, loadPapers, prettyAbbr, toBibtex } from './papers';
import { parseBib } from './parse';

const ME = { given: 'Zhiying', family: 'Jiang' };
const load = (bib: string) => loadPapers(bib, { me: ME });

describe('loadPapers', () => {
  it('normalises authors in both "Family, Given" and "Given Family" form', () => {
    const [p] = load('@misc{a, year={2020}, author={Nogueira, Rodrigo* and Zhiying Jiang and Lin, Jimmy}}');
    expect(p.authors).toEqual([
      { name: 'Rodrigo Nogueira', isMe: false, equal: true },
      { name: 'Zhiying Jiang', isMe: true, equal: false },
      { name: 'Jimmy Lin', isMe: false, equal: false },
    ]);
  });

  it('marks equal contribution on the site owner too', () => {
    const [p] = load('@misc{a, year={2020}, author={Jiang, Zhiying*}}');
    expect(p.authors[0]).toEqual({ name: 'Zhiying Jiang', isMe: true, equal: true });
  });

  it('prefers booktitle over journal and pulls awards out as badges', () => {
    const [best, spot] = load(`
      @inproceedings{a, year={2023}, booktitle={Proceedings of ACL, Best Paper Award,}}
      @inproceedings{b, year={2022}, journal={arXiv preprint}, booktitle={Proceedings of NeurIPS (NeurIPS) Spotlight.}}`);
    expect(best.venue).toBe('Proceedings of ACL');
    expect(best.badges).toEqual(['Best Paper Award']);
    expect(spot.venue).toBe('Proceedings of NeurIPS (NeurIPS)');
    expect(spot.badges).toEqual(['Spotlight']);
  });

  it('does not mistake ordinary venue names for awards', () => {
    const [a, b, c] = load(`
      @article{a, year={2020}, journal={Behavioral and Brain Sciences}}
      @inproceedings{b, year={2020}, booktitle={ACL Doctoral Consortium}}
      @inproceedings{c, year={2020}, booktitle={Proc. of X, Oral, Best Paper Award}}`);
    expect([a.venue, a.badges]).toEqual(['Behavioral and Brain Sciences', []]);
    expect([b.venue, b.badges]).toEqual(['ACL Doctoral Consortium', []]);
    expect([c.venue, c.badges]).toEqual(['Proc. of X', ['Oral', 'Best Paper Award']]);
  });

  it('shows "and others" as et al., and points bare file names at /assets/pdf/', () => {
    const [p] = load('@misc{a, year={2020}, author={Smith, John and others}, pdf={paper.pdf}, supp={/files/s.pdf}}');
    expect(p.authors.map((a) => a.name)).toEqual(['John Smith', 'et al.']);
    expect(p.links).toEqual([
      { label: 'PDF', href: '/assets/pdf/paper.pdf' },
      { label: 'Supp', href: '/files/s.pdf' },
    ]);
  });

  it('rejects two entries with the same key', () => {
    expect(() => load('@misc{a, year={2020}}\n@misc{a, year={2021}}')).toThrow(/more than one entry/);
  });

  it('builds links in a fixed order and falls back to url', () => {
    const [full, bare, none] = load(`
      @misc{a, year={2026}, arxiv={2603.06741}, supp={https://x/s.pdf}, pdf={https://x/p.pdf}, html={https://x/h}, code={https://x/c}, url={https://x/u}}
      @misc{b, year={2026}, url={https://x/u}}
      @misc{c, year={2026}}`);
    expect(full.links).toEqual([
      { label: 'arXiv', href: 'https://arxiv.org/abs/2603.06741' },
      { label: 'HTML', href: 'https://x/h' },
      { label: 'PDF', href: 'https://x/p.pdf' },
      { label: 'Supp', href: 'https://x/s.pdf' },
      { label: 'Code', href: 'https://x/c' },
    ]);
    expect(bare.links).toEqual([{ label: 'Paper', href: 'https://x/u' }]);
    expect(none.links).toEqual([]);
  });

  it('sorts by year, newest first, keeping file order within a year', () => {
    const papers = load('@misc{a, year={2020}}\n@misc{b, year={2023}}\n@misc{c, year={2020}}\n@misc{d, year={2023}}');
    expect(papers.map((p) => p.key)).toEqual(['b', 'd', 'a', 'c']);
    expect(groupByYear(papers).map((g) => [g.year, g.papers.length])).toEqual([
      [2023, 2],
      [2020, 2],
    ]);
  });

  it('reads the selected flag and cleans title and abstract', () => {
    const [p] = load('@misc{a, year={2023}, selected={true}, title={What the {DAAM}}, abstract={by 16$\\times$\n more}}');
    expect(p.selected).toBe(true);
    expect(p.title).toBe('What the DAAM');
    expect(p.abstract).toBe('by 16× more');
  });

  it('rejects an entry without a valid year', () => {
    expect(() => load('@misc{a, title={x}}')).toThrow(/year/);
  });
});

describe('prettyAbbr', () => {
  it('separates the venue from the year', () => {
    expect(prettyAbbr('CVPR2026')).toBe('CVPR 2026');
    expect(prettyAbbr('Tech Report')).toBe('Tech Report');
    expect(prettyAbbr(undefined)).toBe('');
  });
});

describe('toBibtex', () => {
  it('drops site-only fields and keeps the rest verbatim', () => {
    const [e] = parseBib('@article{k, abbr={X}, title="A {B}", selected={true}, abstract={long}, pdf={u}, year={2020}}');
    expect(toBibtex(e)).toBe('@article{k,\n  title = {A {B}},\n  year = {2020}\n}');
  });

  it('writes month macros bare and keeps award notes out of the citation', () => {
    const [e] = parseBib('@inproceedings{k, booktitle={Proc. of ACL, Best Paper Award,}, month=jul}');
    expect(toBibtex(e)).toBe('@inproceedings{k,\n  booktitle = {Proc. of ACL},\n  month = jul\n}');
  });
});

describe('the real papers.bib', () => {
  const bib = readFileSync(fileURLToPath(new URL('../../data/papers.bib', import.meta.url)), 'utf8');
  const papers = load(bib);

  it('has all 15 publications, each with the site owner as an author', () => {
    expect(papers).toHaveLength(15);
    for (const p of papers) expect(p.authors.some((a) => a.isMe), p.key).toBe(true);
  });

  it('matches the year groups of the live publications page', () => {
    expect(groupByYear(papers).map((g) => [g.year, g.papers.length])).toEqual([
      [2026, 2],
      [2025, 1],
      [2023, 3],
      [2022, 1],
      [2021, 2],
      [2020, 4],
      [2019, 1],
      [2018, 1],
    ]);
  });

  it('keeps the 8 selected papers and both awards', () => {
    expect(papers.filter((p) => p.selected)).toHaveLength(8);
    expect(papers.flatMap((p) => p.badges).sort()).toEqual(['Best Paper Award', 'Spotlight']);
  });

  it('leaves no LaTeX markup in titles, venues or abstracts', () => {
    for (const p of papers) {
      for (const text of [p.title, p.venue, p.abstract ?? '']) expect(text, p.key).not.toMatch(/[{}\\$]/);
    }
  });
});
