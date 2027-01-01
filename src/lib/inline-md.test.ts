import { describe, expect, it } from 'vitest';
import { inlineToHtml, inlineToText } from './inline-md';

describe('inlineToHtml', () => {
  it('renders links, emphasis, strong and code', () => {
    expect(inlineToHtml('a [b](https://x.io) *c* **d** `e`')).toBe(
      'a <a href="https://x.io" target="_blank" rel="noopener">b</a> <em>c</em> <strong>d</strong> <code>e</code>',
    );
  });

  it('keeps site-relative links in the same tab', () => {
    expect(inlineToHtml('[post](/blog/2023/gzip/)')).toBe('<a href="/blog/2023/gzip/">post</a>');
  });

  it('escapes HTML in the source text', () => {
    expect(inlineToHtml('<script>&"')).toBe('&lt;script&gt;&amp;&quot;');
  });

  it('refuses unsafe link targets', () => {
    expect(inlineToHtml('[x](javascript:alert(1))')).not.toContain('href');
    expect(inlineToHtml('[x](//evil.example)')).not.toContain('href');
    expect(inlineToHtml('[x](/\\evil.example)')).not.toContain('href');
  });

  it('leaves emphasis markers inside URLs and code alone', () => {
    expect(inlineToHtml('[a *b*](https://x.io/*y*/z) `*c*`')).toBe(
      '<a href="https://x.io/*y*/z" target="_blank" rel="noopener">a <em>b</em></a> <code>*c*</code>',
    );
  });
});

describe('inlineToText', () => {
  it('strips the markup and keeps the words', () => {
    expect(inlineToText('a [b](https://x.io) *c* **d** `e`')).toBe('a b c d e');
  });
});
