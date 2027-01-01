// Blog posts open in windows: fetch the post's own page and lift out its <article>.
import { h } from '../dom';

const cache = new Map<string, HTMLElement>();

async function fetchArticle(url: string): Promise<HTMLElement> {
  const response = await fetch(url);
  if (!response.ok) throw new Error(`HTTP ${response.status}`);
  const page = new DOMParser().parseFromString(await response.text(), 'text/html');
  const article = page.querySelector<HTMLElement>('article.post');
  if (!article) throw new Error('post body not found');
  return document.adoptNode(article);
}

/** Fill `holder` with the post; on failure, offer a retry (in place) and a plain link. */
function load(holder: HTMLElement, url: string): void {
  holder.replaceChildren(h('p', { class: 'muted' }, ['loading…']));
  fetchArticle(url)
    .then((article) => holder.replaceChildren(article))
    .catch((cause: unknown) => {
      console.error(`GinOS: could not load ${url}`, cause);
      const retry = h('button', { class: 'pill', type: 'button' }, ['try again']);
      retry.addEventListener('click', () => load(holder, url));
      holder.replaceChildren(h('p', {}, ['This post did not load. ', retry, ' or ', h('a', { href: url, target: '_blank', rel: 'noopener' }, ['open it as a page'])]));
    });
}

/** A container that shows "loading…", then the post. One per post, reused on reopen. */
export function postContent(slug: string, url: string): HTMLElement {
  const cached = cache.get(slug);
  if (cached) return cached;
  const holder = h('div', { class: 'post-holder' });
  cache.set(slug, holder);
  load(holder, url);
  return holder;
}
