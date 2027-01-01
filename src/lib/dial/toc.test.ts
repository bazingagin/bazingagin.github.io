import { describe, expect, it } from 'vitest';
import { groupToc, type TocEntry } from './toc';

const entry = (depth: number, slug: string): TocEntry => ({ depth, slug, text: slug.toUpperCase() });

describe('groupToc', () => {
  it('puts each sub-section under the section before it', () => {
    const groups = groupToc([entry(2, 'a'), entry(3, 'a1'), entry(3, 'a2'), entry(2, 'b'), entry(3, 'b1')]);
    expect(groups.map((group) => group.slug)).toEqual(['a', 'b']);
    expect(groups[0].parts.map((part) => part.slug)).toEqual(['a1', 'a2']);
    expect(groups[1].parts.map((part) => part.slug)).toEqual(['b1']);
  });

  it('gives a section without sub-sections an empty list', () => {
    expect(groupToc([entry(2, 'a'), entry(2, 'b')]).map((group) => group.parts)).toEqual([[], []]);
  });

  it('keeps the text and address of every entry', () => {
    const [group] = groupToc([entry(2, 'main-idea'), entry(3, 'intuition')]);
    expect(group).toMatchObject({ slug: 'main-idea', text: 'MAIN-IDEA' });
    expect(group.parts[0]).toMatchObject({ slug: 'intuition', text: 'INTUITION' });
  });

  it('lets a sub-section that comes before any section stand on its own', () => {
    const groups = groupToc([entry(3, 'early'), entry(2, 'a'), entry(3, 'a1')]);
    expect(groups.map((group) => group.slug)).toEqual(['early', 'a']);
    expect(groups[0].parts).toEqual([]);
  });

  it('returns nothing for no entries', () => {
    expect(groupToc([])).toEqual([]);
  });

  it('does not change the list it was given', () => {
    const items = [entry(2, 'a'), entry(3, 'a1')];
    const copy = structuredClone(items);
    groupToc(items);
    expect(items).toEqual(copy);
  });
});
