// Finding the page's own elements, loudly: a missing id is a bug in the template,
// so it throws instead of being worked around.

export function byId<T extends HTMLElement>(id: string, type: new () => T): T {
  const element = document.getElementById(id);
  if (!(element instanceof type)) throw new Error(`dial: #${id} is missing from the page (or is not a ${type.name})`);
  return element;
}
