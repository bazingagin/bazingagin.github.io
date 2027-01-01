/** Put the real address into [data-email] links (it is kept out of the HTML itself). */
export function wireEmail(email: { readonly user: string; readonly domain: string }): void {
  const address = `${email.user}@${email.domain}`;
  document.querySelectorAll<HTMLAnchorElement>('[data-email]').forEach((link) => {
    link.href = `mailto:${address}`;
    if (link.hasAttribute('data-email-text')) link.textContent = address;
  });
}
