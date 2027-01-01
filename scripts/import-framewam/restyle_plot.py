"""Gives one of the owner's standalone plots (an SVG) the colours of the post's own drawings.

The plots in framewam-stability-plots-editable.zip and framewam-section4-inference-pack.zip
were drawn with the palette of the owner's old site; the drawings already in the post
(public/assets/framewam/media/illus_*.svg) use another one. Only colours change, and each
is swapped for the colour the post's drawings use for the same thing, so that "failed" and
"safe" look the same in every figure. Shapes, numbers and words are left as they are.

The result goes in public/assets/framewam/site/, which an import of the bundle does not touch.

Usage: restyle_plot.py <plot.svg> <output.svg>
"""
import re
import sys

# The plot's colour -> the post's colour for the same thing.
COLOURS = {
    "#d6453d": "#d95d2b",  # the run that crashed; the slow or failed path
    "#4c8c32": "#1f7a53",  # the run that stayed safe; the fast or passing path
    "#6ab04c": "#6da98f",  # a second, lighter green: the drawings' green, lightened by a third
    "#c97a16": "#b86b0f",  # amber: a narrow fail
    "#16181a": "#1a1917",  # titles
    "#5f666d": "#4a4741",  # labels and ticks
    "#c8cfc4": "#ded8cc",  # axes
    "#e6e9e4": "#e7e3da",  # grid
}
# Left as they are: the white ground (the page blends it away or keeps it as a plate),
# and the blue, which is already the blue of the post's drawings.
KEPT = {"#ffffff", "#2563a6"}
# What must not be in a picture the site serves: it is shown as an image, so nothing in it may load or run.
ACTIVE = re.compile(r"<script|<foreignObject|<image|\son\w+=|href=|url\(", re.I)
# How a colour may be written for this tool to see it: #rrggbb, or "none". Anything else
# (#rgb, rgb(), a colour's name, a style attribute) would pass through unchanged and unnoticed.
PAINT = re.compile(r'\b(?:fill|stroke|stop-color|color)="([^"]*)"')
SEEN_PAINT = re.compile(r"#[0-9a-fA-F]{6}|none")
# An SVG file: its root element, after an XML declaration and comments if it has them.
SVG_START = re.compile(r"\s*(<\?xml[^>]*\?>\s*)?(<!--[\s\S]*?-->\s*)*<svg\b")


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit("usage: restyle_plot.py <plot.svg> <output.svg>")
    source = open(sys.argv[1], encoding="utf-8").read()
    if not SVG_START.match(source):
        raise SystemExit(f"{sys.argv[1]} is not an SVG file")
    if ACTIVE.search(source):
        raise SystemExit(f"{sys.argv[1]} has a script, a link or an embedded file in it: look at it by hand")
    unseen = sorted({paint for paint in PAINT.findall(source) if not SEEN_PAINT.fullmatch(paint)})
    if unseen or re.search(r'\sstyle="', source):
        raise SystemExit(f"{sys.argv[1]} sets colours in a way this tool does not read ({', '.join(unseen) or 'a style attribute'}): look at it by hand")
    found = {colour.lower() for colour in re.findall(r"#[0-9a-fA-F]{6}\b", source)}
    unknown = sorted(found - set(COLOURS) - KEPT)
    if unknown:
        raise SystemExit(f"colours this tool has no counterpart for: {', '.join(unknown)}")
    restyled = re.sub(r"#[0-9a-fA-F]{6}\b", lambda found: COLOURS.get(found.group(0).lower(), found.group(0)), source)
    open(sys.argv[2], "w", encoding="utf-8").write(restyled)
    print("restyled:", sys.argv[2], "| colours swapped:", len(found & set(COLOURS)))


main()
