import { describe, expect, it } from 'vitest';
import { parseBib } from './parse';

describe('parseBib', () => {
  it('parses braces, quotes and bare values', () => {
    const [e] = parseBib(`@inproceedings{key-1,
      abbr={ACL2023},
      title = "What the {DAAM}: Interpreting",
      month = jul,
      year = 2023,
      selected={true}
    }`);
    expect(e.type).toBe('inproceedings');
    expect(e.key).toBe('key-1');
    expect(e.fields).toEqual({
      abbr: 'ACL2023',
      title: 'What the {DAAM}: Interpreting',
      month: 'jul',
      year: '2023',
      selected: 'true',
    });
  });

  it('keeps nested braces and commas inside values', () => {
    const [e] = parseBib('@article{k, title={A {B, C} D}, note = "x, y", }');
    expect(e.fields.title).toBe('A {B, C} D');
    expect(e.fields.note).toBe('x, y');
  });

  it('ignores Jekyll front matter and text between entries', () => {
    const out = parseBib('---\n---\n@misc{a, year={2020}}\n\nstray text\n@misc{b, year={2021}}');
    expect(out.map((e) => e.key)).toEqual(['a', 'b']);
  });

  it('skips @comment, @string and @preamble blocks', () => {
    const out = parseBib('@comment{ignore me}\n@string{acl = "ACL"}\n@misc{a, year={2020}}');
    expect(out.map((e) => e.key)).toEqual(['a']);
  });

  it('joins values concatenated with #', () => {
    const [e] = parseBib('@misc{a, title = "one " # {two}}');
    expect(e.fields.title).toBe('one two');
  });

  it('lower-cases field names and entry types', () => {
    const [e] = parseBib('@ARTICLE{a, Title={T}}');
    expect(e.type).toBe('article');
    expect(e.fields.title).toBe('T');
  });

  it('records the raw source of each entry', () => {
    const src = '@misc{a, year={2020}}';
    expect(parseBib(`junk ${src} more`)[0].raw).toBe(src);
  });

  it('fails fast on an unterminated entry', () => {
    expect(() => parseBib('@misc{a, title={never closed')).toThrow(/a/);
  });

  it('fails fast on a field with no "="', () => {
    expect(() => parseBib('@misc{a, title {x}}')).toThrow(/expected "="/);
  });
});
