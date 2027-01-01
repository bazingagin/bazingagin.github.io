// Deep links: "#papers", "#papers/jiang-2025-paris", "#post/gzip".

export interface Route {
  readonly app: string;
  readonly arg?: string;
}

const SAFE = /^[\w.-]+$/;

export function parseHash(hash: string): Route | null {
  const [app, arg, ...rest] = hash.replace(/^#\/?/, '').split('/');
  if (!app || !SAFE.test(app) || rest.length > 0) return null;
  if (arg === undefined || arg === '') return { app };
  return SAFE.test(arg) ? { app, arg } : null;
}

export function formatHash(route: Route | null): string {
  if (!route) return '';
  return `#${route.app}${route.arg ? `/${route.arg}` : ''}`;
}

/** The slug if `href` points at a blog post of this site ("/blog/2023/gzip/"), else null. */
export function postSlugFromUrl(href: string, origins: readonly string[]): string | null {
  let url: URL;
  try {
    url = new URL(href, origins[0]);
  } catch {
    return null;
  }
  if (!origins.includes(url.origin)) return null;
  const match = /^\/blog\/\d{4}\/([\w-]+)\/?$/.exec(url.pathname);
  return match ? match[1] : null;
}
