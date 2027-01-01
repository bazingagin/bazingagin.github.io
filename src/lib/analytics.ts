// Google's tag is switched on by giving it an ID (src/data/analytics.ts). The ID is
// written into every page, so it is checked here first.

export interface GoogleTag {
  /**
   * How Google says to install an ID of this kind:
   * - "container": a Google tag ID that starts with GTM-. Loaded from gtm.js; what it
   *   reports, and where, is configured on Google's side.
   * - "measurement": a Google Analytics measurement ID (G-). Loaded from gtag/js and
   *   started with a `config` command.
   */
  readonly kind: 'container' | 'measurement';
  readonly id: string;
}

const CONTAINER_ID = /^GTM-[A-Z0-9]{4,}$/;
const MEASUREMENT_ID = /^G-[A-Z0-9]{6,}$/;

/**
 * The tag to install, or null when no ID is configured (analytics is off).
 * Anything else is a mistake in the configuration, and fails the build: better that
 * than a site that quietly reports to nowhere, or a stray character in a script tag.
 */
export function googleTag(configured: string): GoogleTag | null {
  const id = configured.trim();
  if (id === '') return null;
  if (CONTAINER_ID.test(id)) return { kind: 'container', id };
  if (MEASUREMENT_ID.test(id)) return { kind: 'measurement', id };
  throw new Error(`analytics: "${configured}" is not a Google tag ID this site can install (it should look like GTM-XXXXXXX or G-XXXXXXXXXX)`);
}
