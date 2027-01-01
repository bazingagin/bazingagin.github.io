import { describe, expect, it } from 'vitest';
import { measurementId } from './analytics';

describe('measurementId', () => {
  it('is null when nothing is configured: analytics is off', () => {
    expect(measurementId('')).toBeNull();
    expect(measurementId('   ')).toBeNull();
  });

  it('returns a GA4 measurement ID as it is', () => {
    expect(measurementId('G-AB12CD34EF')).toBe('G-AB12CD34EF');
  });

  it('forgives space around the ID', () => {
    expect(measurementId('  G-AB12CD34EF\n')).toBe('G-AB12CD34EF');
  });

  it.each(['UA-12345678-1', 'g-ab12cd34ef', 'G-', 'G-AB 12', 'AB12CD34EF', 'GTM-ABC1234'])('refuses "%s", which is not a GA4 ID', (value) => {
    expect(() => measurementId(value)).toThrow(/G-XXXXXXXXXX/);
  });

  it('refuses anything that could break out of the tag it is written into', () => {
    expect(() => measurementId('G-ABC123"></script><script>alert(1)</script>')).toThrow();
    expect(() => measurementId("G-ABC123');alert(1);('")).toThrow();
  });
});
