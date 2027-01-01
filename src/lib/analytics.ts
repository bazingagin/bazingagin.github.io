// Google Analytics 4 is switched on by giving it a measurement ID (src/data/analytics.ts).
// The ID is written into every page, so it is checked here first.

/** A GA4 measurement ID: "G-", then capital letters and digits. */
const MEASUREMENT_ID = /^G-[A-Z0-9]{6,}$/;

/**
 * The measurement ID to use, or null when none is configured (analytics is off).
 * Anything else is a mistake in the configuration, and fails the build: better that
 * than a site that quietly reports to nowhere, or a stray character in a script tag.
 */
export function measurementId(configured: string): string | null {
  const id = configured.trim();
  if (id === '') return null;
  if (!MEASUREMENT_ID.test(id)) throw new Error(`analytics: "${configured}" is not a GA4 measurement ID (it should look like G-XXXXXXXXXX)`);
  return id;
}
