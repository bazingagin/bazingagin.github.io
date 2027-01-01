import { describe, expect, it } from 'vitest';
import { buildVisibleText, indexOfSource, slicesFor, type TextToken } from './visible-text';

const text = (value: string): TextToken => ({ kind: 'text', value });
const BREAK: TextToken = { kind: 'break' };

describe('buildVisibleText', () => {
  it('joins inline text and collapses whitespace', () => {
    expect(buildVisibleText([text('  Hi,\n   I’m '), text('Gin'), text('.  ')]).text).toBe('Hi, I’m Gin.');
  });

  it('puts one line break between blocks, however many breaks there are', () => {
    const tokens = [BREAK, text('about'), BREAK, BREAK, text(' papers '), BREAK, text('\n'), BREAK, text('contact'), BREAK];
    expect(buildVisibleText(tokens).text).toBe('about\npapers\ncontact');
  });

  it('is empty for no text', () => {
    expect(buildVisibleText([]).text).toBe('');
    expect(buildVisibleText([BREAK, text('   '), BREAK]).text).toBe('');
  });

  it('remembers where every character came from', () => {
    const visible = buildVisibleText([text('  ab'), BREAK, text('c  d')]);
    expect(visible.text).toBe('ab\nc d');
    expect(visible.tokenOf).toEqual([0, 0, -1, 2, 2, 2]);
    expect(visible.offsetOf).toEqual([2, 3, -1, 0, 1, 3]);
  });

  it('maps a collapsed space to the first whitespace character of its run', () => {
    const visible = buildVisibleText([text('a'), text('   '), text('b')]);
    expect(visible.text).toBe('a b');
    expect(visible.tokenOf).toEqual([0, 1, 2]);
    expect(visible.offsetOf).toEqual([0, 0, 0]);
  });
});

describe('slicesFor', () => {
  const visible = buildVisibleText([text('one  two'), text(' three'), BREAK, text('four')]);

  it('gives one slice per source token', () => {
    expect(visible.text).toBe('one two three\nfour');
    expect(slicesFor(visible, 4, 13)).toEqual([
      { token: 0, from: 5, to: 8 },
      { token: 1, from: 0, to: 6 },
    ]);
  });

  it('covers collapsed whitespace inside a token', () => {
    expect(slicesFor(visible, 0, 7)).toEqual([{ token: 0, from: 0, to: 8 }]);
  });

  it('skips line breaks, which have no source', () => {
    expect(slicesFor(visible, 8, 18)).toEqual([
      { token: 1, from: 1, to: 6 },
      { token: 3, from: 0, to: 4 },
    ]);
  });

  it('is empty for an empty or reversed range', () => {
    expect(slicesFor(visible, 3, 3)).toEqual([]);
    expect(slicesFor(visible, 9, 2)).toEqual([]);
  });

  it('rejects a range outside the text', () => {
    expect(() => slicesFor(visible, -1, 2)).toThrow(RangeError);
    expect(() => slicesFor(visible, 0, 99)).toThrow(RangeError);
  });
});

describe('indexOfSource', () => {
  const visible = buildVisibleText([text('  ab'), BREAK, text('c  d')]);

  it('finds the visible character for a position in a source token', () => {
    expect(indexOfSource(visible, 0, 2)).toBe(0);
    expect(indexOfSource(visible, 0, 3)).toBe(1);
    expect(indexOfSource(visible, 2, 3)).toBe(5);
  });

  it('lands on the nearest earlier character inside collapsed whitespace', () => {
    expect(indexOfSource(visible, 2, 2)).toBe(4);
  });

  it('returns null for a token with no visible text, or a position before it starts', () => {
    expect(indexOfSource(visible, 1, 0)).toBeNull();
    expect(indexOfSource(visible, 7, 0)).toBeNull();
    expect(indexOfSource(visible, 0, 0)).toBeNull();
  });
});
