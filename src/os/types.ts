import type { SiteFsData } from '../lib/shell/site-fs';

/** The JSON blob index.astro embeds for the client. */
export interface OsData {
  readonly version: string;
  readonly email: { readonly user: string; readonly domain: string };
  readonly apps: ReadonlyArray<{ id: string; label: string; title: string; desc: string; width: number; height: number; reader: boolean }>;
  readonly posts: ReadonlyArray<{ slug: string; title: string; url: string }>;
  readonly fs: SiteFsData;
  readonly facts: ReadonlyArray<readonly [string, string]>;
}
