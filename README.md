# bazingagin.github.io — personal website

The source of [bazingagin.github.io](https://bazingagin.github.io). It is a static site
built with [Astro](https://astro.build).

The site is a **compression dial**: one control sets how much of the site is shown, from a
single line to everything ("lossless"). Blog posts work the same way: title, tl;dr, a gist
of each section, the post, and at lossless its footnotes and references too.

| URL | What |
| --- | --- |
| `/` | The home page: bio, publications, projects, blog, contact, all on the dial. |
| `/blog/2023/gzip/`, `/blog/2023/compression/` | Blog posts (the same addresses as always). |
| `/blog/`, `/publications/` | Old addresses; they lead to those sections of the home page. |

A level can be linked: `/#tldr`, `/#summary`, `/#full`, `/#lossless` (and the same after a
post's address). Without a level in the link a visitor lands on the summary.

## Publishing

The repository has two branches that matter:

- `source` — this project. **Push here to update the site.**
- `master` — the built site, which GitHub Pages serves. Do not edit it by hand.

Every push to `source` runs `.github/workflows/publish.yml`: it installs, runs the tests
and the type check, builds, and commits the built files to `master`. If a test fails,
nothing is published and the live site stays as it was. The run can also be started by
hand from the repository's Actions tab.

The Jekyll (al-folio) site that was here before is kept as two branches:
`archive/jekyll-source` (its source) and `archive/jekyll-site` (its built pages).

## Develop

```bash
pnpm install
pnpm dev          # http://localhost:4323
pnpm build        # static output -> dist/
pnpm test         # unit tests (vitest)
pnpm test:coverage
```

## Where the content lives

| What | File | Notes |
| --- | --- | --- |
| Name, bio, quote, avatar, links | `src/data/site.ts` | Copied from the old `_pages/about.md`. |
| Publications | `src/data/papers.bib` | The same al-folio `.bib` file as the old site, verbatim. Add an entry and it appears. `selected={true}` puts it in the "selected" filter. |
| Blog posts | `src/content/blog/*.md` | Markdown + LaTeX (`$…$`, `$$…$$`), rendered by KaTeX at build time. |
| Projects | `src/data/projects.ts` | **Draft**: the old site's projects page was empty, so this is seeded from the bio, abstracts and GitHub. Please review. |
| Images | `public/assets/img/…` | Same paths as the old site. |

### Adding a paper

Append a BibTeX entry to `src/data/papers.bib`. Site-only fields that are understood:
`abbr` (the tag, e.g. `ACL2023`), `selected`, `abstract`, `arxiv` (just the id), `html`,
`pdf`, `supp`, `code`. Awards written into `booktitle` ("…, Best Paper Award,",
"… Spotlight.") become orange badges. A typo in the file fails the build with the entry
name and line.

### Adding a blog post

Create `src/content/blog/my-post.md`:

```md
---
title: "My post"
date: 2027-01-15
tags: ["compression"]
---

Text with $inline$ math.
```

Check it without a full build: `pnpm check:post src/content/blog/my-post.md`.

## How the site is built

- `src/pages/index.astro` is the home page and `src/pages/blog/[year]/[slug].astro` a
  post. The content is ordinary HTML; every block lists the dial levels it is shown at
  and the stylesheet opens the matching ones, so without JavaScript a page is simply its
  lossless version.
- `src/dial-page/` — the page's parts (`components/`) and its script: the dial itself
  (`dial.ts`), the numbers in the margin (`meter.ts`: bytes shown, real gzip size, ratio),
  the x-ray of repeated text (`xray.ts`), opening a row by clicking it (`step-in.ts`),
  keeping the reader's place while the page changes (`hold.ts`), and the starlings under
  the name (`flock.ts`, `flock-note.ts`, `flock-tune.ts`).
- `src/lib/dial/` — the pure logic behind all of that, with unit tests.
- `src/data/dial-levels.ts` — the short texts for the compressed settings: the tl;dr and
  summary bios, and each post's tl;dr and section gists. **They are drafts: rewrite them
  in your own voice.** A post without an entry still works, with less to show when
  compressed.
- `src/styles/dial.css`, `src/styles/dial-post.css` — the dial's own styles. Posts are
  otherwise styled by `src/styles/prose.css`.

## Earlier designs (kept, not published)

Two earlier designs, and one more prototype, live in this project and share its content.
They are not part of the published site: a file or folder in `src/pages` whose name
starts with `_` is left out of the build. To look at one again, remove the underscore
(and move the page that has its address out of the way).

| File | Design |
| --- | --- |
| `src/pages/_ginos.astro` | **GinOS** — the site as a small desktop: windows, a dock, a terminal, a flock of starlings behind it. Its plain post and list pages are `_ginos-blog/` and `_ginos-publications/`. |
| `src/pages/_flock.astro` | **Murmuration** — no windows; hover a word and the flock spells it. |
| `src/pages/_denoise.astro` | **Denoise** — a prototype. |

The rest of this section describes GinOS.

- `src/pages/_ginos.astro` renders every app's content as ordinary HTML sections. With
  JavaScript, `src/os/` lifts each section into a window. Without JavaScript the page is
  simply one long readable document.
- `src/os/` — the desktop: `wm.ts` (the window manager; see below), `dock.ts`,
  `launcher.ts` (⌘K), `terminal.ts`, `boot.ts`, `sky.ts` (the flock), `apps/`
  (per-window behaviour).
- `src/lib/` — pure logic with unit tests:
  - `bib/` — BibTeX reader and LaTeX → text.
  - `wm/` — where windows go: the layouts, the tiling geometry and order, placement of
    free-floating windows, and which window closing leads back to.
  - `flock/` — the starling simulation (see below).
  - `shell/` — the terminal's filesystem, commands and tab completion; `ncd.ts` is the
    Normalized Compression Distance from the gzip paper.
- `src/styles/tokens.css` — every colour and font. Edit here to re-skin both designs.

### The starlings

`src/lib/flock/` is a boids simulation: each bird follows three rules (separation,
alignment, cohesion) using only its **7 nearest neighbours**, like real starlings. Defaults
are in `params.ts`. `runner.ts` draws it on a canvas, pauses when the tab is hidden, and
stays still for visitors who ask for reduced motion. The bird outline is in `render.ts`
(body proportions are the constants at the top) and the wing beat in `wing.ts`.

### Windows

There are three layouts. The button in the menu bar steps through them and the choice
is remembered (`src/lib/wm/mode.ts`).

- **One at a time** (`[M]`, the default). The desktop shows one window. Opening another
  replaces it: the old one shrinks into the dock (dashed chip) and one click on the chip
  or its icon brings it back. Closing a window shows the desktop again, except when it
  was opened from inside another window (a post from the blog list, anything from the
  terminal): then closing leads back to that window (`src/lib/wm/trail.ts`).
- **Tiled** (`[]=`). The main window sits on the left and the others share a column
  beside it, sliding over to make room when a new one opens. Nothing piles up. When
  there is no room left, the window opened longest ago shrinks into the dock and comes
  back when space frees up. Drag a title bar onto another window to swap their places.
- **Floating** (`><>`). Windows can be dragged and resized; new ones open where they
  cover the least.

In every layout:

- A window grows out of whatever was clicked to open it, and shrinks into its dock chip
  when put away.
- Double-click a title bar (or the green button) to zoom one window; again to undo.
- Apps marked `reader: true` in `src/data/apps.ts` take the main spot and may grow;
  the rest are small utilities that keep their size.
- Tuning: `DEFAULT_TILE` in `src/lib/wm/tile.ts` (gap, minimum tile size, how far a
  window may grow); animation timings in `src/os/wm-motion.ts` and `--tile-ms` in
  `src/styles/os.css`.

### Terminal

`help`, `ls`, `cd`, `cat`, `tree`, `grep`, `open`, `neofetch`, `ncd "a" "b"`,
`gzip <file>`, `flock [n|scatter|off]`, `theme`, `reboot`. The filesystem is the site:
`~/about.md`, `~/papers/*.bib`, `~/projects/*.md`, `~/blog/*.md`.
