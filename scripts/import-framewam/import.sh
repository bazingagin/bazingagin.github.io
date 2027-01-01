#!/bin/sh
# Brings a version of the FrameWAM post's bundle into the site: the post's text, its
# styles, its script, and its media and data files.
#
#   scripts/import-framewam/import.sh <folder of the unpacked bundle, the one holding index.html>
#
# What it writes (all of it generated; see the header of each file):
#   src/content/blog/framewam.md                    the post, its math already set (its front matter, which
#                                                   is the owner's, is kept as it is)
#   src/post-extras/framewam/framewam-base.css      the bundle's styles, scoped to the post's blocks
#   src/post-extras/framewam/framewam-figures.css
#   src/post-extras/framewam/bundle-script.js       the bundle's script, with a few marked changes
#   public/assets/framewam/media/, data/            the bundle's files, copied as they are
#
# scripts/import-framewam/site-edits.json lists where the site's post differs from the
# bundle on purpose (a passage reworded, left out or moved); that is put back on every import.
#
# Not generated, and to be checked by hand after an import: the drafts for the dial's
# compressed settings in src/data/dial-levels.ts (they are keyed by the headings), and
# src/post-extras/framewam/framewam-site.css (the site's colours and the few rules that
# fit the bundle's blocks into a post here).
set -eu

if [ "$#" -ne 1 ] || [ ! -f "$1/index.html" ]; then
  echo "usage: $0 <folder of the unpacked bundle, the one holding index.html>" >&2
  exit 2
fi
bundle=$(cd "$1" && pwd)
# The bundle's media and data replace the ones in the site, so an incomplete bundle must not get that far.
for part in media data; do
  if [ ! -d "$bundle/$part" ] || [ -z "$(ls -A "$bundle/$part")" ]; then
    echo "the bundle has no $part/ (or it is empty): nothing was changed" >&2
    exit 2
  fi
done
here=$(cd "$(dirname "$0")" && pwd)
site=$(cd "$here/../.." && pwd)
extras="$site/src/post-extras/framewam"
assets="$site/public/assets/framewam"

post="$site/src/content/blog/framewam.md"
if [ ! -f "$post" ]; then
  echo "$post needs to exist with its front matter first (date, tags and author are the owner's to set)" >&2
  exit 2
fi
# The post is put together in a scratch folder and goes into the site last, in one piece.
# A dev server that is running then re-reads it once, after its styles, script and files
# are in place, and never sees it half-made (its math still unset).
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cp "$post" "$work/framewam.md"
python3 -I "$here/convert_post.py" "$bundle/index.html" "$work/framewam.md" /assets/framewam/
# The bundle writes its math for MathJax; the site sets math with KaTeX, at build time.
node "$here/render_math.mjs" "$work/framewam.md"
python3 -I "$here/scope_css.py" "$bundle/index.html" "$extras"
python3 -I "$here/port_script.py" "$bundle/index.html" "$extras/bundle-script.js"
mkdir -p "$assets/media" "$assets/data"
# The bundle's files replace the ones here: a file the new version no longer has is removed.
# The bundle's own demo video is not copied: the post on the site shows the owner's newer
# one in its place (site-edits.json), which is kept in public/assets/framewam/site/.
rsync --archive --delete --exclude '.DS_Store' --exclude 'demo_diverse_keys_15s*' "$bundle/media/" "$assets/media/"
rsync --archive --delete --exclude '.DS_Store' "$bundle/data/" "$assets/data/"
cp "$work/framewam.md" "$post"
echo "Imported. Now check src/data/dial-levels.ts against the post's headings, then run the tests and the type check."
