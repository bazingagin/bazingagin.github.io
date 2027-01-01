import { describe, expect, it } from 'vitest';
import { HOME, ownPostLinks } from './paths';

const SITE = 'https://example.org';

describe('HOME', () => {
  it('is the root of the site', () => {
    expect(HOME).toBe('/');
  });
});

describe('ownPostLinks', () => {
  it('marks a link to one of the site’s posts so that it carries the dial’s level', () => {
    expect(ownPostLinks('<a href="/blog/2023/gzip/">gzip+kNN</a>', SITE)).toBe('<a href="/blog/2023/gzip/" data-carry-level>gzip+kNN</a>');
  });

  it('turns a link written with the site’s full address into a path on the site', () => {
    expect(ownPostLinks('see <a href="https://example.org/blog/2023/compression/">another blog</a>.', SITE)).toBe(
      'see <a href="/blog/2023/compression/" data-carry-level>another blog</a>.',
    );
    expect(ownPostLinks('<a href="https://example.org/blog/2023/compression">x</a>', `${SITE}/`)).toBe(
      '<a href="/blog/2023/compression" data-carry-level>x</a>',
    );
  });

  it('keeps a link to a place inside a post pointing at that place, without a level', () => {
    expect(ownPostLinks('<a href="/blog/2023/gzip/#main-idea">x</a>', SITE)).toBe('<a href="/blog/2023/gzip/#main-idea">x</a>');
    expect(ownPostLinks('<a href="https://example.org/blog/2023/gzip/#main-idea">x</a>', SITE)).toBe('<a href="/blog/2023/gzip/#main-idea">x</a>');
  });

  it('finds the address wherever it stands among the link’s attributes', () => {
    expect(ownPostLinks('<a class="x" href="/blog/2023/gzip/" title="t">g</a>', SITE)).toBe('<a class="x" href="/blog/2023/gzip/" data-carry-level title="t">g</a>');
  });

  it('marks every such link in the text', () => {
    const html = '<a href="/blog/2023/a/">a</a> and <a href="/blog/2024/b/">b</a>';
    expect(ownPostLinks(html, SITE).match(/data-carry-level/g)).toHaveLength(2);
  });

  it.each([
    '<a href="/blog/">all posts</a>',
    '<a href="https://other.example/blog/2023/gzip/">elsewhere</a>',
    '<a href="https://example.org.evil.test/blog/2023/gzip/">not this site</a>',
    '<a href="/assets/blog/2023/gzip/">a file</a>',
    '<p>/blog/2023/gzip/ in plain text</p>',
    '<code>href="/blog/2023/gzip/"</code>',
    '<link href="/blog/2023/gzip/">',
  ])('leaves %s alone', (html) => {
    expect(ownPostLinks(html, SITE)).toBe(html);
  });
});
