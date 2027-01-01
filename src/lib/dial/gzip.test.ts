import { gzipSync } from 'node:zlib';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { gzipSize, hasGzip } from './gzip';

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('gzipSize', () => {
  it('matches zlib for the same text', async () => {
    const text = 'good representations remove accidental complexity '.repeat(8);
    expect(await gzipSize(text)).toBe(gzipSync(text).length);
  });

  it('makes very short text bigger (the gzip wrapper costs bytes)', async () => {
    const text = 'researcher and builder';
    expect(await gzipSize(text)).toBeGreaterThan(text.length);
  });

  it('makes repetitive text much smaller', async () => {
    const text = 'less is more. '.repeat(200);
    expect(await gzipSize(text)).toBeLessThan(text.length / 10);
  });

  it('takes raw bytes as well as text', async () => {
    const bytes = new Uint8Array(4096).fill(7);
    expect(await gzipSize(bytes)).toBe(gzipSync(bytes).length);
  });

  it('measures text and the same text as bytes alike', async () => {
    const text = 'less is more. '.repeat(20);
    expect(await gzipSize(new TextEncoder().encode(text))).toBe(await gzipSize(text));
  });

  it('fails clearly where the browser has no gzip', async () => {
    vi.stubGlobal('CompressionStream', undefined);
    expect(hasGzip()).toBe(false);
    await expect(gzipSize('x')).rejects.toThrow(/gzip/);
  });
});

describe('hasGzip', () => {
  it('is true where CompressionStream exists', () => {
    expect(hasGzip()).toBe(true);
  });
});
