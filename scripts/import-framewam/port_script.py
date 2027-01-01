"""Carries the FrameWAM bundle's script over to the site with a few marked changes.

Each change is an exact text replacement that must match exactly once, so a new version
of the bundle that no longer matches fails loudly instead of being ported wrongly.

Usage: port_script.py <bundle index.html> <output .js>
"""
import re
import sys

HEADER = '''// The FrameWAM post's interactive figures. This is the script of the post's original
// standalone page, carried over as it was written so that every interaction behaves the
// same here. It is plain JavaScript on purpose: keeping it close to the original lets a
// new version of the bundle be compared line by line.
//
// Figure numbers in this file are the bundle's (0, 3 and 5). The post on the site
// numbers the same figures 1, 2 and 3 (scripts/import-framewam/site-edits.json).
//
// What differs from the original (each place is marked "site:"):
//   1. It is a function that is called once the post's data has loaded, instead of
//      running by itself (src/post-extras/framewam/start.ts calls it).
//   2. Media addresses go through asset(), because the files live under
//      /assets/framewam/ and not beside the page.
//   3. The keyboard shortcuts of Figure 5 only act while the figure can be seen: on this
//      site the dial can fold the figure away, and a hidden figure must not take the
//      space bar or the arrow keys.
//   4. Playback stops when the figure is folded away.
//   5. The keyboard shortcuts leave key presses with Cmd, Ctrl or Alt alone, so the
//      browser's own shortcuts (select all, back, save) keep working over Figure 5.
//   6. The standalone page's light/dark button is gone: the site has its own, and the
//      figures follow it through the stylesheet.
//   7. The "Direct: WebM · MP4" links under the videos are not on the site (site-edits.json
//      takes them out of the post), so the video switcher does not update them.
//
// Generated from the bundle's index.html. To take a new version, regenerate it.

/**
 * @param {string} assetBase Where the bundle's files are served from, ending in "/".
 */
'''

# How many places in the script set the address of a file (an image's src, a video's
# poster, a link's href). Each was checked to go through asset(); a new one must be too.
FILE_ADDRESSES = re.compile(r"\.(src|poster|href) = ")
KNOWN_FILE_ADDRESSES = 7

CHANGES = [
    ("(function () {\n"
     "  // ---- 0. Light / Dark Theme Toggle (matching bazingagin.github.io) ----\n"
     "  const themeBtn = document.getElementById(\"themeToggleBtn\");\n"
     "  themeBtn.addEventListener(\"click\", () => {\n"
     "    const html = document.documentElement;\n"
     "    const next = html.getAttribute(\"data-theme\") === \"dark\" ? \"light\" : \"dark\";\n"
     "    html.setAttribute(\"data-theme\", next);\n"
     "    themeBtn.textContent = next === \"dark\" ? \"Light\" : \"Dark\";\n"
     "  });\n"
     "\n",
     "export function startFramewam(assetBase) {\n"
     "  // site: the standalone page's light/dark button is not here (the site has its own).\n"
     "  // site: media addresses in the bundle are relative to its own page.\n"
     "  const asset = (path) => assetBase + path;\n"
     "  // site: whether an element can be seen (the dial folds parts of the post away).\n"
     "  const isShown = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility === \"visible\";\n"),
    ('    document.getElementById("attnImgFlat").src = cs.image;\n    document.getElementById("attnImgAxial").src = cs.image;\n',
     '    document.getElementById("attnImgFlat").src = asset(cs.image); // site: asset()\n    document.getElementById("attnImgAxial").src = asset(cs.image); // site: asset()\n'),
    ('      const webm = `media/sidebyside_4way_${slug}_cfg3.webm`;\n      const mp4 = `media/sidebyside_4way_${slug}_cfg3.mp4`;\n      vid.poster = `media/sidebyside_4way_${slug}_cfg3_poster.png`;\n',
     '      const webm = asset(`media/sidebyside_4way_${slug}_cfg3.webm`); // site: asset()\n      const mp4 = asset(`media/sidebyside_4way_${slug}_cfg3.mp4`); // site: asset()\n      vid.poster = asset(`media/sidebyside_4way_${slug}_cfg3_poster.png`); // site: asset()\n'),
    ('      document.getElementById("exp3SheetImg").src = `media/contact_4row_${slug}_cfg3.png`;\n',
     '      document.getElementById("exp3SheetImg").src = asset(`media/contact_4row_${slug}_cfg3.png`); // site: asset()\n'),
    ('      img.src = src;\n      frameImgCache.set(src, entry);\n',
     '      img.src = asset(src); // site: asset() (the cache stays keyed by the bundle\'s own path)\n      frameImgCache.set(src, entry);\n'),
    ('  function playbackLoop(ts) {\n    if (!playing) return;\n',
     '  function playbackLoop(ts) {\n    if (!playing) return;\n'
     '    // site: stop when the figure has been folded away.\n'
     '    if (!isShown(document.getElementById("inspectorCard"))) { stopPlay(); return; }\n'),
    ('    const rect = document.getElementById("inspectorCard").getBoundingClientRect();\n    if (rect.bottom < 0 || rect.top > window.innerHeight) return;\n',
     '    // site: a figure the dial has folded away takes no keys.\n'
     '    if (!isShown(document.getElementById("inspectorCard"))) return;\n'
     '    // site: shortcuts with a modifier key belong to the browser.\n'
     '    if (e.metaKey || e.ctrlKey || e.altKey) return;\n'
     '    const rect = document.getElementById("inspectorCard").getBoundingClientRect();\n    if (rect.bottom < 0 || rect.top > window.innerHeight) return;\n'),
    ('      document.getElementById("exp3LinkWebm").href = webm;\n      document.getElementById("exp3LinkMp4").href = mp4;\n',
     '      // site: the direct links under the video are not on the site, so there are none to update.\n'),
    ("  setOverlay(true);\n})();\n", "  setOverlay(true);\n}\n"),
]


def main() -> None:
    source = open(sys.argv[1], encoding="utf-8").read()
    start = source.index("<script>\n", source.index('<script src="data/inspector_data.js">')) + len("<script>\n")
    script = source[start: source.index("</script>", start)]
    for old, new in CHANGES:
        if script.count(old) != 1:
            raise SystemExit(f"expected exactly one match, found {script.count(old)}: {old[:70]!r}")
        script = script.replace(old, new)
    if "media/" in script.replace("asset(`media/", ""):
        raise SystemExit("a media address is still written without asset()")
    found = len(FILE_ADDRESSES.findall(script))
    if found != KNOWN_FILE_ADDRESSES:
        raise SystemExit(f"the script sets a file address in {found} places, not {KNOWN_FILE_ADDRESSES}: check the new one uses asset()")
    for leftover in ("themeToggleBtn", "data-theme"):
        if leftover in script:
            raise SystemExit(f"the script still refers to the standalone page's theme switch: {leftover}")
    open(sys.argv[2], "w", encoding="utf-8").write(HEADER + script)
    print("changes applied:", len(CHANGES), "lines:", script.count("\n"))


main()
