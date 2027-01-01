// Publications, parsed once at build time from papers.bib (the single source of truth).
import { groupByYear, loadPapers } from '../lib/bib/papers';
import bib from './papers.bib?raw';
import { site } from './site';

export const papers = loadPapers(bib, { me: site.me });
export const paperGroups = groupByYear(papers);
export const selectedCount = papers.filter((p) => p.selected).length;
