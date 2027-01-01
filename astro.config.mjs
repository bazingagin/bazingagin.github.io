import { defineConfig } from 'astro/config';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

// Static site. Blog posts are markdown with LaTeX math (rendered by KaTeX at build time).
export default defineConfig({
  site: 'https://bazingagin.github.io',
  trailingSlash: 'ignore',
  // Addresses the old site had as pages of their own; they are sections of the home page now.
  redirects: {
    '/blog': '/#blog',
    '/publications': '/#publications',
  },
  markdown: {
    remarkPlugins: [remarkMath],
    rehypePlugins: [[rehypeKatex, { strict: false }]],
    shikiConfig: { theme: 'github-light' },
  },
  server: { port: 4323 },
});
