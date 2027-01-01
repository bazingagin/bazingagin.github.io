import { describe, expect, it } from 'vitest';
import { countEntries, freeIds, freedId, isApparatus, liftTldr, splitPost, unknownKeys, unlink } from './post-parts';

const POST = [
  '<p>Opening words.</p>',
  '<p><strong>tl;dr</strong></p>',
  '<ol>\n<li>First point.</li>\n<li>Second, with parts:<ol><li>a</li><li>b</li></ol></li>\n</ol>',
  '<p>What follows.</p>',
  '<h2 id="main-idea">Main Idea</h2>',
  '<h3 id="intuition">Intuition</h3>',
  '<p>Compressors capture regularity.</p>',
  '<h2 id="what-excites-me">What <em>excites</em> me</h2>',
  '<p>Possibilities.</p>',
  '<h2 id="reference">Reference</h2>',
  '<p>[1] A paper.</p>',
].join('\n');

describe('splitPost', () => {
  it('keeps everything before the first second-level heading as the opening', () => {
    const { opening } = splitPost(POST);
    expect(opening).toContain('<p>Opening words.</p>');
    expect(opening).toContain('<p>What follows.</p>');
    expect(opening).not.toContain('<h2');
  });

  it('makes one section per second-level heading, in order', () => {
    const { sections } = splitPost(POST);
    expect(sections.map((section) => section.id)).toEqual(['main-idea', 'what-excites-me', 'reference']);
  });

  it('gives a section its body without the heading, up to the next heading', () => {
    const [first, second] = splitPost(POST).sections;
    expect(first.body.trim()).toBe('<h3 id="intuition">Intuition</h3>\n<p>Compressors capture regularity.</p>');
    expect(second.body.trim()).toBe('<p>Possibilities.</p>');
  });

  it('keeps the markup of a heading and also gives it as plain text', () => {
    const second = splitPost(POST).sections[1];
    expect(second.heading).toBe('What <em>excites</em> me');
    expect(second.title).toBe('What excites me');
  });

  it('decodes the entities a heading can contain', () => {
    const [section] = splitPost('<h2 id="q">Q &amp; A: is 1 &lt; 2 &#x26; it&#39;s &quot;so&quot;?</h2><p>Yes.</p>').sections;
    expect(section.title).toBe('Q & A: is 1 < 2 & it\'s "so"?');
  });

  it('loses nothing: the parts put back together are the post', () => {
    const { opening, sections } = splitPost(POST);
    const rebuilt = opening + sections.map((section) => `<h2 id="${section.id}">${section.heading}</h2>${section.body}`).join('');
    expect(rebuilt).toBe(POST);
  });

  it('numbers a heading that has no id', () => {
    const { sections } = splitPost('<h2>One</h2><p>a</p><h2 class="x">Two</h2><p>b</p>');
    expect(sections.map((section) => section.id)).toEqual(['section-1', 'section-2']);
  });

  it('returns a post without headings as all opening', () => {
    expect(splitPost('<p>Short note.</p>')).toEqual({ opening: '<p>Short note.</p>', sections: [] });
  });

  it('returns an empty post as empty', () => {
    expect(splitPost('')).toEqual({ opening: '', sections: [] });
  });

  it('does not cut at a heading that is inside another block', () => {
    const quoted = '<h2 id="a">A</h2><blockquote>\n<h2 id="q">Quoted</h2>\n<p>x</p>\n</blockquote><p>after</p>';
    const { sections } = splitPost(quoted);
    expect(sections.map((section) => section.id)).toEqual(['a']);
    expect(sections[0].body).toContain('<h2 id="q">Quoted</h2>');
    expect(sections[0].body).toContain('<p>after</p>');
  });

  it('keeps a footnotes block whole, in the section it follows', () => {
    const notes = '<section data-footnotes class="footnotes"><h2 class="sr-only" id="footnote-label">Footnotes</h2>\n<ol><li>n</li></ol>\n</section>';
    const { sections } = splitPost(`<p>intro</p><h2 id="a">A</h2><p>text</p>\n${notes}`);
    expect(sections).toHaveLength(1);
    expect(sections[0].body).toContain(notes);
  });

  it('is not thrown by void elements, self-closed ones or a ">" inside an attribute', () => {
    const html = '<p>a<br>b <img src="x.png" alt="1 > 0"> <svg><path d="M0 0"/></svg></p><hr><h2 id="a">A</h2><p>x</p>';
    expect(splitPost(html).sections.map((section) => section.id)).toEqual(['a']);
  });

  it('cuts around blocks of raw markup with form controls, media and drawings in them', () => {
    const card = [
      '<div class="fw"><div class="card" id="fig5">',
      '<button type="button" class="tab-btn">Play</button><input type="range" min="0" max="24" value="8"><select><option value="a" selected>A</option></select>',
      '<video controls muted loop poster="/p.png"><source src="/a.webm" type="video/webm"><source src="/a.mp4" type="video/mp4">No video.</video>',
      '<canvas width="128" height="112"></canvas><svg viewBox="0 0 10 10"><defs><marker id="m"><path d="M0 0"></path></marker></defs><rect x="1" y="1" width="2" height="2"/></svg>',
      '<details><summary>More</summary><table><thead><tr><th>a</th></tr></thead><tbody><tr><td>b</td></tr></tbody></table></details>',
      '</div></div>',
    ].join('\n');
    const html = `<p>intro</p>\n${card}\n<h2 id="one">One</h2>\n${card}\n<h3 id="sub">Sub</h3><p>x</p>\n<h2 id="two">Two</h2>\n<p>y</p>`;
    const { opening, sections } = splitPost(html);
    expect(sections.map((section) => section.id)).toEqual(['one', 'two']);
    expect(opening).toContain(card);
    expect(sections[0].body).toContain(card);
    expect(sections[0].body).toContain('<h3 id="sub">Sub</h3>');
  });

  it('does not take a third-level heading for a section', () => {
    expect(splitPost('<h3 id="a">A</h3><p>x</p>').sections).toEqual([]);
  });
});

describe('liftTldr', () => {
  it('returns the list that follows a paragraph saying only "tl;dr"', () => {
    const list = liftTldr(splitPost(POST).opening);
    expect(list?.startsWith('<ol>')).toBe(true);
    expect(list?.endsWith('</ol>')).toBe(true);
    expect(list).toContain('First point.');
  });

  it('takes the whole list when it has a list inside it', () => {
    const list = liftTldr(splitPost(POST).opening) ?? '';
    expect(list).toContain('<ol><li>a</li><li>b</li></ol></li>');
    expect(list).not.toContain('What follows');
  });

  it('accepts other spellings of the label and an unordered list', () => {
    expect(liftTldr('<p><strong>TL;DR:</strong></p>\n<ul><li>x</li></ul>')).toBe('<ul><li>x</li></ul>');
    expect(liftTldr('<p><b>tldr</b></p><ul class="k"><li>x</li></ul>')).toBe('<ul class="k"><li>x</li></ul>');
  });

  it('returns null when the post has no tl;dr of its own', () => {
    expect(liftTldr('<p>Opening words.</p><ol><li>a list</li></ol>')).toBeNull();
  });

  it('returns null when the label is not followed by a list', () => {
    expect(liftTldr('<p><strong>tl;dr</strong></p><p>Just a sentence.</p>')).toBeNull();
  });

  it('returns null when the list is never closed', () => {
    expect(liftTldr('<p><strong>tl;dr</strong></p><ol><li>broken')).toBeNull();
  });
});

describe('isApparatus', () => {
  it.each(['Reference', 'References', 'Footnote', 'footnotes', ' Notes ', 'Bibliography', 'Acknowledgements', 'Acknowledgments'])(
    'treats "%s" as apparatus',
    (title) => {
      expect(isApparatus(title)).toBe(true);
    },
  );

  it.each(['Main Idea', 'Limitations', 'A note on references', ''])('treats "%s" as part of the text', (title) => {
    expect(isApparatus(title)).toBe(false);
  });
});

describe('freeIds', () => {
  const TAKEN = new Set(['summary', 'tldr', '2']);

  it('renames an id that is taken, and leaves the others', () => {
    const html = '<h3 id="summary">Summary</h3><h3 id="summary-1">Summary</h3><h3 id="intuition">Intuition</h3>';
    expect(freeIds(html, TAKEN)).toBe('<h3 id="post-summary">Summary</h3><h3 id="summary-1">Summary</h3><h3 id="intuition">Intuition</h3>');
  });

  it('keeps links inside the post pointing at the renamed heading', () => {
    const html = '<a href="#summary">see the summary</a> <a href="#intuition">x</a><h3 id="summary">Summary</h3>';
    expect(freeIds(html, TAKEN)).toContain('<a href="#post-summary">see the summary</a> <a href="#intuition">x</a>');
  });

  it('does not touch other attributes, other links or the text', () => {
    const html = '<p data-id="summary" title="summary">id="summary" <a href="/x#summary">far</a> <a href="https://e.org/#tldr">out</a></p>';
    expect(freeIds(html, TAKEN)).toBe(html);
  });

  it('returns the HTML unchanged when nothing is taken', () => {
    const html = '<h2 id="main-idea">Main Idea</h2>';
    expect(freeIds(html, TAKEN)).toBe(html);
  });

  it('refuses to make two blocks share an id', () => {
    expect(() => freeIds('<h3 id="summary">a</h3><h3 id="post-summary">b</h3>', TAKEN)).toThrow(/post-summary/);
  });
});

describe('freedId', () => {
  const TAKEN = new Set(['summary']);

  it('gives the name freeIds gives to an id that is taken', () => {
    expect(freedId('summary', TAKEN)).toBe('post-summary');
    expect(freeIds('<h3 id="summary">Summary</h3>', TAKEN)).toContain(`id="${freedId('summary', TAKEN)}"`);
  });

  it('leaves a free id as it is', () => {
    expect(freedId('main-idea', TAKEN)).toBe('main-idea');
  });
});

describe('unlink', () => {
  it('takes the links out of a piece of markup and keeps their words', () => {
    expect(unlink('The <a href="https://e.org" target="_blank">gzip</a> <em>paper</em>')).toBe('The gzip <em>paper</em>');
  });

  it('leaves markup without links alone', () => {
    expect(unlink('What <em>excites</em> me')).toBe('What <em>excites</em> me');
  });

  it('does not mistake other tags that start with "a"', () => {
    expect(unlink('<abbr title="x">NCD</abbr> <annotation>k</annotation>')).toBe('<abbr title="x">NCD</abbr> <annotation>k</annotation>');
  });
});

describe('unknownKeys', () => {
  it('lists the keys that name no section', () => {
    const { sections } = splitPost(POST);
    expect(unknownKeys({ 'main-idea': 'x', 'main-ideas': 'y', gone: 'z' }, sections)).toEqual(['main-ideas', 'gone']);
  });

  it('is empty when every key names a section', () => {
    expect(unknownKeys({ reference: 'x' }, splitPost(POST).sections)).toEqual([]);
  });
});

describe('countEntries', () => {
  it('counts the paragraphs that open with a numbered marker', () => {
    expect(countEntries('<p>[1] One.</p>\n<p>[2] Two,<br>on two lines.</p>\n<p> [10] Ten.</p>')).toBe(3);
  });

  it('does not count a marker in the middle of a paragraph', () => {
    expect(countEntries('<p>As shown in [1] and [2].</p>')).toBe(0);
  });

  it('counts the items of a numbered list, but not the items of a list inside one of them', () => {
    const list = '<div class="fw">\n<ol class="refs-list">\n<li id="ref-1">One.</li>\n<li id="ref-2">Two, in parts:<ul><li>a</li><li>b</li></ul></li>\n<li id="ref-3">Three.</li>\n</ol>\n</div>';
    expect(countEntries(list)).toBe(3);
  });

  it('counts only the first numbered list', () => {
    expect(countEntries('<ol><li>One.</li></ol>\n<p>Then:</p>\n<ol><li>a</li><li>b</li></ol>')).toBe(1);
  });

  it('does not count the items of a list that is not numbered', () => {
    expect(countEntries('<ul><li>One.</li><li>Two.</li></ul>')).toBe(0);
  });

  it('goes by the numbered paragraphs when a section has both', () => {
    expect(countEntries('<p>[1] One.</p>\n<ol><li>a</li><li>b</li></ol>')).toBe(1);
  });

  it('is zero for a section without entries', () => {
    expect(countEntries('')).toBe(0);
  });
});
