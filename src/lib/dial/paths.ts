// The site's own addresses, and how links between its pages are written.

export const HOME = '/';
/** On a link to another page of the site: the page script makes it arrive at the reader's current setting of the dial. */
const CARRY_LEVEL = 'data-carry-level';
/** A blog post's address: /blog/<year>/<name>/. */
const POST_PATH = String.raw`/blog/\d{4}/[^"/#?]+/?`;
const REGEXP_SPECIALS = /[.*+?^${}()|[\]\\]/g;
/** An opening <a …> tag, attributes and all (a quoted value may hold a ">"). */
const LINK_TAG = /<a\s(?:"[^"]*"|'[^']*'|[^'">])*>/gi;

/**
 * Rewrites the links in a piece of HTML that lead to one of this site's blog posts: a
 * link written with the site's full address (`siteUrl`) becomes a path on the site, so
 * it works wherever the site is served from, and the link is marked to carry the
 * dial's level. Only the address of an <a> changes, never the words of the link or
 * any other text.
 */
export function ownPostLinks(html: string, siteUrl: string): string {
  const site = siteUrl.replace(/\/+$/, '').replace(REGEXP_SPECIALS, '\\$&');
  const postAddress = new RegExp(`(?<=\\s)href="(?:${site})?(${POST_PATH})(#[^"]*)?"`);
  const onSite = (_address: string, path: string, place: string | undefined): string =>
    // A link to a place inside a post keeps pointing at that place, so it cannot also name a level.
    place ? `href="${path}${place}"` : `href="${path}" ${CARRY_LEVEL}`;
  return html.replace(LINK_TAG, (tag) => tag.replace(postAddress, onSite));
}
