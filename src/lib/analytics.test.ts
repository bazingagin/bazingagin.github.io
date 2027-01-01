import { describe, expect, it } from 'vitest';
import { googleTag } from './analytics';

describe('googleTag', () => {
  it('is null when nothing is configured: analytics is off', () => {
    expect(googleTag('')).toBeNull();
    expect(googleTag('   ')).toBeNull();
  });

  it('takes a tag ID that starts with GTM- as a container', () => {
    expect(googleTag('GTM-AB12CD3')).toEqual({ kind: 'container', id: 'GTM-AB12CD3' });
  });

  it('takes an ID that starts with G- as a measurement ID', () => {
    expect(googleTag('G-AB12CD34EF')).toEqual({ kind: 'measurement', id: 'G-AB12CD34EF' });
  });

  it('forgives space around the ID', () => {
    expect(googleTag('  GTM-AB12CD3\n')).toEqual({ kind: 'container', id: 'GTM-AB12CD3' });
  });

  it.each(['UA-12345678-1', 'g-ab12cd34ef', 'gtm-ab12cd3', 'G-', 'GTM-', 'G-AB 12', 'AB12CD34EF', 'AW-123456789'])(
    'refuses "%s", which is not an ID this site knows how to install',
    (value) => {
      expect(() => googleTag(value)).toThrow(/GTM-XXXXXXX/);
    },
  );

  it('refuses anything that could break out of the tag it is written into', () => {
    expect(() => googleTag('GTM-ABC123"></script><script>alert(1)</script>')).toThrow();
    expect(() => googleTag("G-ABC123');alert(1);('")).toThrow();
    expect(() => googleTag('GTM-ABC123&l=other')).toThrow();
  });
});
