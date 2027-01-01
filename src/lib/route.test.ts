import { describe, expect, it } from 'vitest';
import { formatHash, parseHash, postSlugFromUrl } from './route';
import { filterItems } from './search';

describe('parseHash / formatHash', () => {
  it('reads an app and an optional argument', () => {
    expect(parseHash('#papers')).toEqual({ app: 'papers' });
    expect(parseHash('#post/gzip')).toEqual({ app: 'post', arg: 'gzip' });
    expect(parseHash('#/papers/jiang-2025-paris')).toEqual({ app: 'papers', arg: 'jiang-2025-paris' });
    expect(parseHash('#papers/')).toEqual({ app: 'papers' });
  });

  it('rejects empty or odd-looking hashes', () => {
    expect(parseHash('')).toBeNull();
    expect(parseHash('#')).toBeNull();
    expect(parseHash('#a/b/c')).toBeNull();
    expect(parseHash('#<script>')).toBeNull();
    expect(parseHash('#post/"x"')).toBeNull();
  });

  it('round-trips', () => {
    expect(formatHash({ app: 'post', arg: 'gzip' })).toBe('#post/gzip');
    expect(formatHash({ app: 'about' })).toBe('#about');
    expect(formatHash(null)).toBe('');
    expect(parseHash(formatHash({ app: 'post', arg: 'gzip' }))).toEqual({ app: 'post', arg: 'gzip' });
  });
});

describe('postSlugFromUrl', () => {
  const origins = ['http://localhost:4323', 'https://bazingagin.github.io'];
  it('recognises post links, relative or absolute', () => {
    expect(postSlugFromUrl('/blog/2023/gzip/', origins)).toBe('gzip');
    expect(postSlugFromUrl('https://bazingagin.github.io/blog/2023/compression/', origins)).toBe('compression');
    expect(postSlugFromUrl('http://localhost:4323/blog/2023/gzip', origins)).toBe('gzip');
  });

  it('ignores everything else', () => {
    expect(postSlugFromUrl('/blog/', origins)).toBeNull();
    expect(postSlugFromUrl('https://example.com/blog/2023/gzip/', origins)).toBeNull();
    expect(postSlugFromUrl('/publications/', origins)).toBeNull();
    expect(postSlugFromUrl('http://[bad', origins)).toBeNull();
  });
});

describe('filterItems', () => {
  const items = [
    { kind: 'app', label: 'Papers' },
    { kind: 'paper', label: 'Paris: A Decentralized Trained Open-Weight Diffusion Model', keywords: '2025 tech report' },
    { kind: 'post', label: 'gzip+kNN' },
  ];
  it('returns everything for an empty query, up to the limit', () => {
    expect(filterItems(items, '  ')).toHaveLength(3);
    expect(filterItems(items, '', 2)).toHaveLength(2);
  });

  it('needs every word to match label, kind or keywords', () => {
    expect(filterItems(items, 'pap').map((i) => i.label)).toEqual(['Papers', 'Paris: A Decentralized Trained Open-Weight Diffusion Model']);
    expect(filterItems(items, 'paper 2025').map((i) => i.kind)).toEqual(['paper']);
    expect(filterItems(items, 'GZIP')).toHaveLength(1);
    expect(filterItems(items, 'gzip paris')).toHaveLength(0);
  });
});
