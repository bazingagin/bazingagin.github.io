"""Turns the FrameWAM bundle's index.html into a markdown post for the site.

The bundle's page (its "Distill" layout) is a title block, a byline, a contents sidebar
and an article. Only the article is content; the site provides the rest. Every block of
the article is passed through as raw HTML, untouched except for: media addresses (made
absolute), the authoring tool's data-edit-id attributes (removed), and blank lines
(removed, because a blank line ends a raw HTML block in markdown).

- Headings become markdown headings, so the site gives them their addresses and lists
  them in the post's contents like any other post's. (The bundle's own heading ids were
  only used by its contents sidebar.) Math in a heading is written out as plain text,
  because the contents list shows headings as text.
- Figures, cards, drawers, callouts, equations and the footnote and reference lists are
  wrapped in <div class="fw">, so the bundle's own styles apply inside them only.
- Math ($…$, $$…$$) is left as written here; render_math.mjs turns it into KaTeX markup.

Where the site's post differs from the bundle on purpose (site-edits.json, beside this
file), the difference is put back after the conversion. An entry is one of
  {"from": a block of the bundle, "to": the site's block}   reworded
  {"remove": a block of the bundle}                         left out
  {"cut": text}                                             the text is taken out of the one block
                                                            holding it; the rest of the block stays
  {"swap": text, "for": text}                               a few words exchanged inside the one block
                                                            holding them (for a block too large to repeat
                                                            whole in a "from")
  {"renumber": "ref-"}                                      the marks [n] that link to #ref-n are numbered
                                                            in the order they first appear in the post,
                                                            and the list they point into is put in that
                                                            order ("fn-" does the same for footnotes);
                                                            it belongs after every entry that moves or
                                                            adds a block
  {"move": text, "before": text}                            the one block holding the first
                                                            text goes before the one holding the second
  {"insert": a block, "before": text}                       a block the bundle does not have goes
                                                            before the one holding the text
  {"part": a file of site-parts/, "before": text}           a passage the bundle does not have (a whole
                                                            section, say), written in the bundle's own
                                                            markup; it is converted like the article and
                                                            its blocks go before the one holding the text
  {"never": text}                                           the text must not be anywhere in the finished
                                                            post (what the site leaves out of every block,
                                                            also of one a later bundle adds)
each with a "why". An entry that no longer finds its block stops the import: the author
has changed that passage, and someone has to choose.

The post's front matter must exist already and is kept as it is: its title, date, tags
and author are the owner's to set (the title and the author differ from the bundle's on
purpose). The bundle's title is reported when it is not the post's.

Usage: convert_post.py <bundle index.html> <the post's .md> <asset base, e.g. /assets/framewam/>
"""
from __future__ import annotations

import functools
import html
import json
import os
import re
import sys
from html.parser import HTMLParser

VOID = {"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "track", "wbr"}
HEADINGS = {"h2": "##", "h3": "###", "h4": "####"}
PROSE = {"p", "ul", "ol"}
# Lists that are set the bundle's way (small print at the end), not as running text.
BUNDLE_LISTS = {"footnotes-list", "refs-list"}
# Math that may stand in a heading, as plain text.
HEADING_MATH = {r"\tau": "τ", r"\gamma": "γ"}
# What markdown would read as markup in a heading. (Quotes and dashes are left to the
# site's typography, as in every other post's headings.)
HEADING_UNSAFE = re.compile(r"[*_`\[\]<>\\]")
# The standalone page, part by part, as (element, class). Anything else on it would be
# content this tool does not carry over, so a page of another shape stops the import.
PAGE_PARTS = [("nav", "site-nav"), ("header", "d-title"), ("div", "d-byline"), ("div", "distill-layout"),
              ("footer", "site-footer"), ("script", ""), ("script", "")]
LAYOUT_PARTS = [("aside", "d-contents"), ("article", "d-article")]
# Elements whose line breaks and indentation are content; tidy() would change them.
VERBATIM = re.compile(r"<(pre|textarea)\b", re.I)
# An address still relative to the bundle's own page after tidy() (srcset, url(), single quotes).
RELATIVE_MEDIA = re.compile(r"""["'(,]\s*(?:\./)?media/""")
DROPPED = []  # (what, why), reported at the end
HERE = os.path.dirname(os.path.abspath(__file__))
SITE_EDITS = os.path.join(HERE, "site-edits.json")
# Where the passages are kept that the site adds to the post (see "part" above).
SITE_PARTS = os.path.join(HERE, "site-parts")
# What an entry of site-edits.json may hold besides its "why".
EDIT_KINDS = {("from", "to"), ("remove",), ("cut",), ("for", "swap"), ("renumber",), ("never",),
              ("before", "move"), ("before", "insert"), ("before", "part")}
# A top-level element of a fragment: its name, its attributes, its exact source text.
Block = tuple[str, dict, str]
# The name of a file in site-parts/ (a name, never a path).
PART_NAME = re.compile(r"[\w.-]+\.html")
COMMENT = re.compile(r"<!--[\s\S]*?-->")
# An address that would be read against the post's own address, where nothing is.
RELATIVE_ADDRESS = re.compile(r"""\b(?:src|href|poster)=(["'])(?!/|#|https?://|mailto:)""")


class TopLevel(HTMLParser):
    """Collects the top-level elements of a fragment, each with its exact source text."""

    def __init__(self, text: str) -> None:
        super().__init__(convert_charrefs=False)
        self.text = text
        self.line_starts = [0] + [m.end() for m in re.finditer("\n", text)]
        self.depth = 0
        self.start = None
        self.blocks = []

    def where(self) -> int:
        line, column = self.getpos()
        return self.line_starts[line - 1] + column

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in VOID:
            if self.depth == 0:  # an element that stands alone at the top level (<img>, <hr>)
                self.blocks.append((tag, dict(attrs), self.get_starttag_text()))
            return
        if self.depth == 0:
            self.start = (tag, dict(attrs), self.where())
        self.depth += 1

    def handle_data(self, data: str) -> None:
        if self.depth == 0 and data.strip():
            raise SystemExit(f"text outside any block, which would be lost: {data.strip()[:60]!r}")

    def handle_endtag(self, tag: str) -> None:
        if tag in VOID:
            return
        self.depth -= 1
        if self.depth < 0:
            raise SystemExit(f"a closing </{tag}> without its opening tag")
        if self.depth == 0:
            name, attrs, begin = self.start
            end = self.text.index(">", self.where()) + 1
            self.blocks.append((name, attrs, self.text[begin:end]))


class Words(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.words = []

    def handle_data(self, data: str) -> None:
        self.words.append(data)


def plain(markup: str) -> str:
    """The words of a piece of markup, with whitespace evened out."""
    parser = Words()
    parser.feed(markup)
    parser.close()
    return " ".join(" ".join(parser.words).split())


def top_level(fragment: str) -> list[Block]:
    parser = TopLevel(fragment)
    parser.feed(fragment)
    parser.close()
    if parser.depth != 0:
        raise SystemExit("an element is never closed, so the blocks after it cannot be told apart")
    return parser.blocks


def inner(block: str) -> str:
    return block[block.index(">") + 1: block.rindex("<")]


def tidy(block: str, base: str) -> str:
    if VERBATIM.search(block):
        raise SystemExit("a block with <pre> or <textarea> in it: its line breaks are content, and this tool would change them")
    block = re.sub(r'\sdata-edit-id="[^"]*"', "", block)
    block = re.sub(r'\b(src|href|poster)="media/', lambda m: f'{m.group(1)}="{base}media/', block)
    left = RELATIVE_MEDIA.search(block)
    if left:
        raise SystemExit(f"a media address this tool did not make absolute: {block[left.start(): left.start() + 70]!r}")
    lines = [line.rstrip() for line in block.split("\n") if line.strip()]
    rest = lines[1:]
    indent = min((len(line) - len(line.lstrip()) for line in rest), default=0)
    return "\n".join([lines[0].lstrip()] + [line[indent:] for line in rest])


def heading_text(block: str) -> str:
    """A heading's words; math in it is written out as plain text."""
    def as_text(found: re.Match) -> str:
        tex = found.group(1)
        for command, letter in HEADING_MATH.items():
            tex = tex.replace(command, letter)
        if "\\" in tex:
            raise SystemExit(f"math in a heading that cannot be written as plain text: {found.group(0)}")
        return tex
    markup = inner(block)
    if "<" in markup:
        raise SystemExit(f"a heading with markup in it needs handling by hand: {markup.strip()[:80]}")
    text = re.sub(r"\$([^$]+)\$", as_text, html.unescape(" ".join(markup.split())))
    if HEADING_UNSAFE.search(text) or text.endswith("#"):
        raise SystemExit(f"a heading that markdown would not leave as written: {text}")
    return text


def blocks_of(article: str) -> list[Block]:
    """The article's blocks in order; a <section> is only a wrapper, so its blocks are taken in its place."""
    out = []
    for name, attrs, block in top_level(article):
        if name == "section":
            out.extend(top_level(inner(block)))
        else:
            out.append((name, attrs, block))
    return out


def convert_blocks(blocks: list[Block], base: str) -> list[str]:
    """The post's blocks as markdown, in order."""
    out, carry = [], ""
    for name, attrs, block in blocks:
        classes = set((attrs.get("class") or "").split())
        wrapped = name not in HEADINGS and name != "span" and not (name in PROSE and not classes & BUNDLE_LISTS)
        if carry and not wrapped and name != "span":
            raise SystemExit(f"an anchor stands before a {name}, where this tool cannot keep it: {carry.strip()[:80]}")
        if name in HEADINGS:
            out.append(f"{HEADINGS[name]} {heading_text(block)}")
        elif name in PROSE and not classes & BUNDLE_LISTS:
            out.append(tidy(block, base))
        elif name == "span":
            carry += tidy(block, base) + "\n"  # an anchor that belongs with the block after it
        else:
            out.append(f'<div class="fw">\n{carry}{tidy(block, base)}\n</div>')
            carry = ""
    if carry:
        raise SystemExit("an anchor was left without a block to attach to")
    return out


def check_links(out: list[str]) -> None:
    """Every link to a place on the page must have that place in the post, and no place may be there twice."""
    text = COMMENT.sub("", "\n".join(out))
    ids = [found[1] for found in re.findall(r"""\sid=(["'])(.+?)\1""", text)]
    twice = sorted({name for name in ids if ids.count(name) > 1})
    if twice:
        raise SystemExit(f"places the post has more than once, so a link to one cannot tell which: {', '.join(twice)}")
    missing = sorted({found[1] for found in re.findall(r"""href=(["'])#(.+?)\1""", text)} - set(ids))
    if missing:
        raise SystemExit(f"links to places the post does not have: {', '.join(missing)}")


def check_sections(blocks: list[str]) -> None:
    """The numbered sections must count up from 1 (the site renumbers some, and a later bundle may add one)."""
    found = [re.match(r"## (\d+)\. ", block) for block in blocks]
    numbers = [int(heading.group(1)) for heading in found if heading]
    if numbers != list(range(1, len(numbers) + 1)):
        raise SystemExit(f"the numbered sections do not count up from 1 without a gap or a repeat: {numbers}")


def check_never(blocks: list[str], edits: list[dict]) -> None:
    """What the site leaves out of every block must not have come back (see "never" at the top of this file)."""
    for edit in edits:
        if "never" in edit and any(edit["never"] in block for block in blocks):
            raise SystemExit(f"the post has something the site leaves out on purpose ({edit['why']}): {edit['never']}")


def byline(source: str) -> dict[str, str]:
    """The byline's columns, by label: {"Author": "…", "Project": "…", …}."""
    columns = re.findall(r'<div class="byline-col"><strong>([^<]*)</strong>([\s\S]*?)</div>', source)
    return {label.strip(): plain(value) for label, value in columns}


def shape(blocks: list[Block]) -> list[tuple[str, str]]:
    return [(name, attrs.get("class") or "") for name, attrs, _block in blocks]


def page_parts(source: str) -> tuple[str, str]:
    """The title block and the article of the standalone page, after checking it has nothing else to carry over."""
    start = source.index(">", source.index("<body")) + 1
    parts = top_level(source[start: source.rindex("</body>")])
    if shape(parts) != PAGE_PARTS:
        raise SystemExit(f"the page is not laid out as this tool expects, so part of it could be lost: {shape(parts)}")
    layout = top_level(inner(parts[PAGE_PARTS.index(("div", "distill-layout"))][2]))
    if shape(layout) != LAYOUT_PARTS:
        raise SystemExit(f"beside the article there is something this tool does not know: {shape(layout)}")
    return parts[PAGE_PARTS.index(("header", "d-title"))][2], inner(layout[1][2])


def letters(markup: str) -> str:
    """The text of a piece of markup without any white space, for comparing two versions of it."""
    return "".join(plain(markup).split())


def words_in(lead: str, article: str) -> str:
    """What the bundle's page says: its lead and its article, a heading's math written out as it will be here."""
    as_here = re.sub(r"<(h[234])\b[^>]*>[\s\S]*?</\1>", lambda found: html.escape(heading_text(found.group(0))), article)
    return letters(lead + " " + as_here)


def words_out(out: list[str]) -> str:
    """What the converted post says, read back from the markdown that was written."""
    return letters(" ".join(html.escape(re.sub(r"^#{2,4} ", "", block)) if block.startswith("#") else block for block in out))


def convert(source: str, base: str) -> tuple[str, dict[str, str], list[str]]:
    header, article = page_parts(source)
    title_block = re.search(r"<h1[\s\S]*?</h1>", header).group(0)
    lead = re.search(r'<p class="lead"[\s\S]*?</p>', header).group(0)
    if plain(header) != plain(title_block + " " + lead):
        raise SystemExit("the title block holds more than a title and one line under it")
    title = plain(title_block)
    out = [tidy(lead, base)] + convert_blocks(blocks_of(article), base)
    check_links(out)
    # Nothing may be lost on the way: what the written post says is what the page said.
    if words_in(lead, article) != words_out(out):
        raise SystemExit("the converted post does not have the same words as the bundle's page")
    DROPPED.extend([
        ("the page's own top bar, with its light/dark button", "the site has its own"),
        ("the contents sidebar", "the site's contents list does this"),
        ("the footer", "it points at the bundle's other page, which is not on the site"),
    ])
    who = byline(source)
    DROPPED.extend((f"the byline's '{label}' line ({value})", "the site's post header shows the date, author and tags of the post's front matter")
                   for label, value in who.items())
    return title, who, out


def front_matter(path: str) -> str:
    """The post's front matter, which is the owner's and is kept as it is."""
    try:
        found = re.match(r"---\n([\s\S]*?)\n---", open(path, encoding="utf-8").read())
    except FileNotFoundError:
        found = None
    if not found:
        raise SystemExit(f"{path} needs its front matter first (date and tags are the owner's to set)")
    return found.group(0)


def site_edits() -> list[dict]:
    """The site's own changes to the post, as site-edits.json lists them (see the top of this file)."""
    try:
        edits = json.load(open(SITE_EDITS, encoding="utf-8"))
    except FileNotFoundError:
        return []
    except json.JSONDecodeError as problem:
        raise SystemExit(f"{SITE_EDITS} cannot be read as JSON ({problem}): nothing was changed")
    if not isinstance(edits, list) or not all(isinstance(edit, dict) for edit in edits):
        raise SystemExit(f"{SITE_EDITS} must be a list of entries")
    for edit in edits:
        keys = tuple(sorted(key for key in edit if key != "why"))
        if keys not in EDIT_KINDS or not all(isinstance(edit.get(key), str) and edit[key].strip() for key in keys + ("why",)):
            raise SystemExit(f"{SITE_EDITS}: an entry is 'from' and 'to', 'swap' and 'for', or 'remove', 'cut', 'renumber' or 'never', or 'move', 'insert' or 'part' with 'before', each with a 'why'")
        if "\n\n" in edit.get("to", "") + edit.get("insert", "") + edit.get("for", ""):
            raise SystemExit(f"{SITE_EDITS}: a block cannot have a blank line in it")
    return edits


def part_blocks(name: str, base: str) -> list[str]:
    """A passage the site adds (a file of site-parts/, in the bundle's own markup), as the post's blocks."""
    if not PART_NAME.fullmatch(name):
        raise SystemExit(f"{SITE_EDITS}: a 'part' is the name of an .html file in site-parts/, not a path: {name}")
    try:
        with open(os.path.join(SITE_PARTS, name), encoding="utf-8") as file:
            fragment = COMMENT.sub("", file.read())  # a comment is a note to whoever edits the file, not content
    except OSError as problem:
        raise SystemExit(f"{SITE_EDITS} names a part that cannot be read from site-parts/ ({problem})") from None
    out = convert_blocks(blocks_of(fragment), base)
    if not out:
        raise SystemExit(f"site-parts/{name} has no blocks in it")
    if words_in("", fragment) != words_out(out):
        raise SystemExit(f"site-parts/{name}: the converted passage does not have the same words as the file")
    relative = RELATIVE_ADDRESS.search("\n".join(out))
    if relative:
        raise SystemExit(f"site-parts/{name}: an address that is relative to nothing on the site: "
                         f"{relative.string[relative.start(): relative.start() + 70]!r}")
    return out


def with_part(edit: dict, base: str) -> dict:
    """An entry as with_site_edit takes it: a 'part' comes with its converted blocks."""
    return {**edit, "blocks": part_blocks(edit["part"], base)} if "part" in edit else edit


def one_block(blocks: list[str], text: str, whole: bool) -> int:
    """Where the one block is that is `text` (whole) or holds it; the import stops unless there is exactly one."""
    found = [i for i, block in enumerate(blocks) if (block == text if whole else text in block)]
    if len(found) != 1:
        raise SystemExit(f"the site changes a passage on purpose (see {os.path.basename(SITE_EDITS)}), but the bundle has it "
                         f"{len(found)} times, not once; it may have been rewritten: {text[:90]}")
    return found[0]


def with_passage(block: str, text: str, instead: str) -> str:
    """The block with one passage of it exchanged for another, or cut when there is nothing to put in its place.

    A line left empty goes too: a blank line would end the raw HTML block.
    """
    name = os.path.basename(SITE_EDITS)
    if block.count(text) != 1:
        raise SystemExit(f"{name}: the passage is in its block more than once: {text[:90]}")
    kept = "\n".join(line for line in block.replace(text, instead).split("\n") if line.strip())
    if not kept:
        raise SystemExit(f"{name}: nothing would be left of the block (use 'remove' for a whole block): {text[:90]}")
    if kept.startswith("<") and len(top_level(kept)) != 1:
        raise SystemExit(f"{name}: the change would leave its block's markup broken: {text[:90]}")
    return kept


def numbered_list(blocks: list[str], prefix: str) -> tuple[int, int, int, dict[int, str]]:
    """Where the list is whose items are <li id="<prefix>n">: its block, its first and last line, and the items by number."""
    item = re.compile(rf'\s*<li id="{re.escape(prefix)}(\d+)">.*</li>')
    holding = [i for i, block in enumerate(blocks) if any(item.fullmatch(line) for line in block.split("\n"))]
    if len(holding) != 1:
        raise SystemExit(f"renumbering {prefix}: the post has {len(holding)} lists of such items, not one")
    lines = blocks[holding[0]].split("\n")
    at = [n for n, line in enumerate(lines) if item.fullmatch(line)]
    if at != list(range(at[0], at[-1] + 1)):
        raise SystemExit(f"renumbering {prefix}: an item of the list runs over more than one line, which this tool does not take apart")
    items = {int(item.fullmatch(lines[n]).group(1)): lines[n] for n in at}
    if len(items) != len(at):
        raise SystemExit(f"renumbering {prefix}: two items of the list have the same number")
    return holding[0], at[0], at[-1], items


def renumbered(blocks: list[str], prefix: str) -> list[str]:
    """The blocks with the marks [n] that link to #<prefix>n numbered as they first appear, and their list in that order."""
    mark = re.compile(rf'(<a\b[^>]*\bhref="#{re.escape(prefix)})(\d+)("[^>]*>\[)(\d+)(\]</a>)')
    found = [match for block in blocks for match in mark.finditer(block)]
    if any(match.group(2) != match.group(4) for match in found):
        raise SystemExit(f"renumbering {prefix}: a mark shows another number than the one it links to")
    if len(found) != sum(len(re.findall(rf'href="#{re.escape(prefix)}\d+"', block)) for block in blocks):
        raise SystemExit(f"renumbering {prefix}: a link to an item is not a mark of the form [n], so its words cannot be kept right")
    where, first, last, items = numbered_list(blocks, prefix)
    cited = list(dict.fromkeys(int(match.group(2)) for match in found))
    unlisted = sorted(set(cited) - set(items))
    if unlisted:
        raise SystemExit(f"renumbering {prefix}: marks point at items the list does not have: {unlisted}")
    order = cited + [number for number in items if number not in cited]  # an item nobody cites keeps its place at the end
    new = {old: position for position, old in enumerate(order, start=1)}
    out = [mark.sub(lambda m: f"{m.group(1)}{new[int(m.group(2))]}{m.group(3)}{new[int(m.group(2))]}{m.group(5)}", block)
           for block in blocks]
    lines = out[where].split("\n")
    moved = [items[old].replace(f'id="{prefix}{old}"', f'id="{prefix}{new[old]}"', 1) for old in order]
    # The list's own lines are taken from before the marks were renumbered, so marks inside them are done here.
    moved = [mark.sub(lambda m: f"{m.group(1)}{new[int(m.group(2))]}{m.group(3)}{new[int(m.group(2))]}{m.group(5)}", line)
             for line in moved]
    return out[:where] + ["\n".join(lines[:first] + moved + lines[last + 1:])] + out[where + 1:]


def with_site_edit(blocks: list[str], edit: dict) -> list[str]:
    """The post's blocks with one of the site's changes made; the list given is left as it was."""
    if "from" in edit:
        at = one_block(blocks, edit["from"], whole=True)
        return blocks[:at] + [edit["to"]] + blocks[at + 1:]
    if "remove" in edit:
        at = one_block(blocks, edit["remove"], whole=True)
        return blocks[:at] + blocks[at + 1:]
    if "cut" in edit or "swap" in edit:
        passage = edit.get("cut") or edit["swap"]
        at = one_block(blocks, passage, whole=False)
        return blocks[:at] + [with_passage(blocks[at], passage, edit.get("for", ""))] + blocks[at + 1:]
    if "renumber" in edit:
        return renumbered(blocks, edit["renumber"])
    if "never" in edit:
        return blocks  # nothing to change: check_never looks at the finished post
    if "insert" in edit:
        to = one_block(blocks, edit["before"], whole=False)
        return blocks[:to] + [edit["insert"]] + blocks[to:]
    if "part" in edit:
        to = one_block(blocks, edit["before"], whole=False)
        return blocks[:to] + edit["blocks"] + blocks[to:]
    at = one_block(blocks, edit["move"], whole=False)
    others = blocks[:at] + blocks[at + 1:]
    to = one_block(others, edit["before"], whole=False)
    return others[:to] + [blocks[at]] + others[to:]


def describe(edit: dict) -> str:
    if "from" in edit:
        return f"reworded: {plain(edit['to'])[:60]} …"
    if "remove" in edit:
        return f"left out: {plain(edit['remove'])[:60]} …"
    if "cut" in edit:
        return f"cut out of its block: {edit['cut'][:70]} …"
    if "swap" in edit:
        return f"a few words changed: {edit['for'][:70]} …"
    if "renumber" in edit:
        return f"numbered in order of first appearance: the marks and the list of #{edit['renumber']}n"
    if "never" in edit:
        return f"checked to be nowhere in the post: {edit['never']}"
    if "insert" in edit:
        return f"added: {plain(edit['insert'])[:60]} …"
    if "part" in edit:
        return f"added: site-parts/{edit['part']} ({len(edit['blocks'])} blocks), before the block with {edit['before']!r}"
    return f"moved: the block with {edit['move']!r} now stands before the one with {edit['before']!r}"


def main() -> None:
    src_path, out_path, base = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(src_path, encoding="utf-8") as file:
        title, who, converted = convert(file.read(), base)
    edits = [with_part(edit, base) for edit in site_edits()]
    blocks = functools.reduce(with_site_edit, edits, converted)
    for block in blocks:
        if "\n\n" in block:
            raise SystemExit("a block still has a blank line in it")
    check_links(blocks)  # once more: a passage the site adds has links too, and a change may take a target away
    check_sections(blocks)
    check_never(blocks, edits)
    front = front_matter(out_path)
    with open(out_path, "w", encoding="utf-8") as file:
        file.write(front + "\n\n" + "\n\n".join(blocks) + "\n")
    if json.dumps(title, ensure_ascii=False) not in front:
        print("the bundle's title is not the post's, which is kept:", title)
    print("byline:", who)
    print("blocks:", len(blocks))
    for edit in edits:
        print("site's own change kept --", describe(edit))
    for what, why in DROPPED:
        print("dropped:", what, "--", why)


main()
