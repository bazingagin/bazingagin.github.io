"""Scopes the FrameWAM bundle's stylesheet to the post's own blocks.

Every rule is kept as written and only its selector changes, so it applies inside the
<div class="fw"> wrappers of the post and nowhere else on the site:

- an ordinary rule gets ".dl-post .fw" in front;
- the page's palette (":root, html[data-theme=light]" and "html[data-theme=dark]") is
  put on the post as a whole, the dark one under the site's own dark-theme switch;
- a rule for the page's article ("article.d-article p") becomes one for the blocks,
  written so that it still outranks the same rules it outranked in the bundle;
- the marks that stand in running text (citation and footnote numbers, figure links)
  apply to the whole post, because running text is outside the blocks;
- rules for the standalone page's chrome (top bar, title block, byline, contents
  sidebar, footer) are left out: the site provides those.

Writes two files into the output folder: framewam-base.css and framewam-figures.css
(the interactive figures). framewam-site.css, beside them, is written by hand and is
not touched.

Usage: scope_css.py <bundle index.html> <output folder>
"""
import re
import sys

POST = ".dl-post"
SCOPE = f"{POST} .fw"
# Stands for "article.d-article": one class and one element name more than SCOPE, as there.
ARTICLE = f"{POST} div.fw.fw"
DARK = f":root[data-theme='dark'] {POST}"
PALETTE_LIGHT = ':root, html[data-theme="light"]'
PALETTE_DARK = 'html[data-theme="dark"]'
# Parts of the standalone page that the site replaces. A rule is chrome when every one of
# its selectors starts with one of these.
CHROME_ROOTS = (".site-nav", ".site-nav-inner", ".site-nav-links", ".site-brand", ".theme-btn", ".d-title",
                ".d-title-inner", ".d-byline", ".d-byline-inner", ".byline-col", ".distill-layout", ".d-contents",
                ".site-footer")
CHROME_EXACT = {"html"}
# Marks that stand in running text, which is outside the blocks (with or without a state, ":hover").
IN_TEXT = re.compile(r"\.(cite-ref|fn-ref|fig-ref)(:[\w-]+)*$")
# Of the page's <body> rule, only what sets the type is wanted (not the page margin or background).
BODY_KEEPS = ("color", "font-family", "font-size", "line-height", "-webkit-font-smoothing")
# Where the second file starts: the first rule of the interactive cards.
FIGURES_START = "/* Interactive Widget Cards"


def rules(css):
    """Top-level rules of a stylesheet as (prelude, body), comments kept with the rule after them."""
    out, i, n = [], 0, len(css)
    while i < n:
        j = css.find("{", i)
        if j < 0:
            break
        depth, k = 1, j + 1
        while depth:
            if css[k] == "{":
                depth += 1
            elif css[k] == "}":
                depth -= 1
            k += 1
        out.append((css[i:j].strip(), css[j + 1:k - 1]))
        i = k
    return out


def split_comment(prelude):
    comments = re.findall(r"/\*[\s\S]*?\*/", prelude)
    return comments, re.sub(r"/\*[\s\S]*?\*/", "", prelude).strip()


def parts_of(selector):
    # A comma inside brackets (":is(a, b)") is not a list of selectors; this tool does not split those.
    if re.search(r"\([^)]*,", selector):
        raise SystemExit(f"a selector with a comma inside brackets needs handling by hand: {selector}")
    return [part.strip() for part in selector.split(",")]


def is_chrome(part):
    return part in CHROME_EXACT or any(part == root or re.match(re.escape(root) + r"[\s.:\[>]", part) for root in CHROME_ROOTS)


def scoped_part(part):
    if IN_TEXT.match(part):
        # In the text, and in the blocks with the weight every other rule has there.
        return f"{POST} {part},\n{SCOPE} {part}"
    if part.startswith("article.d-article "):
        return f"{ARTICLE} {part[len('article.d-article '):]}"
    if re.match(r"(html|body|:root|article)\b", part):
        raise SystemExit(f"a selector on the page itself that this tool does not know how to scope: {part}")
    return f"{SCOPE} {part}"


def clean(body):
    lines = [line.strip() for line in body.strip().split("\n") if line.strip()]
    return "\n".join("  " + line for line in lines)


def body_type(body):
    """Of the <body> rule, the declarations that set the type, one per line."""
    declarations = [d.strip() for d in body.split(";") if d.strip()]
    return "\n".join(f"  {d};" for d in declarations if d.split(":")[0].strip() in BODY_KEEPS)


def emit_media(head, selector, body, dropped):
    inner = [text for text in (emit(p, b, dropped) for p, b in rules(body)) if text]
    if not inner:
        return ""
    nested = "\n".join("  " + line if line else line for text in inner for line in text.split("\n"))
    return f"{head}{selector} {{\n{nested}\n}}"


def emit(prelude, body, dropped):
    comments, selector = split_comment(prelude)
    head = "".join(comment + "\n" for comment in comments)
    if selector.startswith("@media"):
        return emit_media(head, selector, body, dropped)
    if selector.startswith("@"):
        raise SystemExit(f"an at-rule this tool does not know how to scope: {selector}")
    if selector == PALETTE_LIGHT:
        return f"{head}{POST} {{\n{clean(body)}\n}}"
    if selector == PALETTE_DARK:
        return f"{head}{DARK} {{\n{clean(body)}\n}}"
    if selector == "body":
        return f"{head}{SCOPE} {{\n{body_type(body)}\n}}"
    if selector == "*":
        return f"{head}{SCOPE},\n{SCOPE} * {{\n{clean(body)}\n}}"
    parts = parts_of(selector)
    chrome = [part for part in parts if is_chrome(part)]
    if chrome and len(chrome) != len(parts):
        raise SystemExit(f"a rule shared by the page's chrome and its content needs handling by hand: {selector}")
    if chrome:
        dropped.append(selector)
        return ""
    return f"{head}" + ",\n".join(scoped_part(part) for part in parts) + f" {{\n{clean(body)}\n}}"


BASE_HEAD = """/* The FrameWAM post ("Lessons Learnt from Training World Action Models From Scratch in
   Zelda") brings its own figures, callouts and interactive cards. This is the stylesheet
   of the post's original standalone page, kept rule for rule; only the selectors are
   changed, so that it applies inside the post's own blocks (the <div class="fw">
   wrappers in src/content/blog/framewam.md) and nowhere else:

   - an ordinary rule has ".dl-post .fw" put in front of it;
   - the page's palette sits on the post as a whole (".dl-post"), its dark half under
     the site's dark-theme switch;
   - "article.d-article x" is written ".dl-post div.fw.fw x": one class and one element
     name more than the ordinary prefix, so these rules outrank the same rules here as
     they do in the bundle;
   - the marks that stand in running text (.cite-ref, .fn-ref, .fig-ref) apply to the
     whole post, because running text is outside the blocks.

   Left out: the standalone page's chrome (top bar, title block, byline, contents
   sidebar, footer), which the site provides. The post's running text is set like every
   other post.

   Generated from the bundle's index.html, like framewam-figures.css (the interactive
   cards). framewam-site.css holds the hand-written rules that fit it into the site. To
   take a new version of the bundle, regenerate the two generated files. */

"""
FIGURES_HEAD = """/* The FrameWAM post, continued from framewam-base.css: the styles of its cards and
   interactive figures (the pipeline, the attention maps, the one-hop reach grids and
   the rollout inspector), and of its footnote and reference lists. Same rules as there.
   Generated from the bundle's index.html. */

"""


def main():
    source = open(sys.argv[1], encoding="utf-8").read()
    if len(re.findall(r"<style\b", source)) != 1:
        raise SystemExit("expected the page to have exactly one <style> block")
    css = source[source.index("<style>") + len("<style>"): source.index("</style>")]
    if any("{" in comment or "}" in comment for comment in re.findall(r"/\*[\s\S]*?\*/", css)):
        raise SystemExit("a comment with a brace in it (a rule that was commented out?) needs removing by hand")
    dropped = []
    blocks = [emit(prelude, body, dropped) for prelude, body in rules(css)]
    scoped_css = "\n\n".join(block for block in blocks if block) + "\n"
    if scoped_css.count(FIGURES_START) != 1:
        raise SystemExit("the stylesheet no longer has the comment that starts the interactive cards")
    for palette in (f"\n{POST} {{", f"\n{DARK} {{"):
        if scoped_css.count(palette) != 1:
            raise SystemExit(f"expected the page's palette exactly once, as '{palette.strip()}'")
    cut = scoped_css.index(FIGURES_START)
    out = sys.argv[2]
    open(f"{out}/framewam-base.css", "w", encoding="utf-8").write(BASE_HEAD + scoped_css[:cut].rstrip() + "\n")
    open(f"{out}/framewam-figures.css", "w", encoding="utf-8").write(FIGURES_HEAD + scoped_css[cut:].rstrip() + "\n")
    print("rules in:", len(rules(css)), "rules out:", sum(1 for b in blocks if b))
    print("left out (page chrome):", "; ".join(dropped))


main()
