import { describe, expect, it } from 'vitest';
import { latexToText } from './latex';

describe('latexToText', () => {
  it('converts LaTeX quotes and dashes', () => {
    expect(latexToText("{``}Low-Resource{''} that{'}s 24--48GB head{--}dependent")).toBe(
      '“Low-Resource” that’s 24–48GB head–dependent',
    );
  });

  it('unescapes special characters', () => {
    expect(latexToText('30{\\%}, 24\\% \\& more \\_ \\#1')).toBe('30%, 24% & more _ #1');
  });

  it('turns simple inline math into unicode', () => {
    expect(latexToText('16$\\times$ less, PixArt-$\\alpha$, a $k$-nearest')).toBe(
      '16× less, PixArt-α, a k-nearest',
    );
  });

  it('drops protective braces, including nested ones', () => {
    expect(latexToText('What the {DAAM}: {{B}ERT}')).toBe('What the DAAM: BERT');
  });

  it('unwraps text formatting commands', () => {
    expect(latexToText('\\emph{very} \\textbf{bold} \\texttt{code}')).toBe('very bold code');
  });

  it('converts accents', () => {
    expect(latexToText('Vit{\\\'a}nyi G{\\"o}del \\c{c}')).toBe('Vitányi Gödel ç');
  });

  it('converts accents inside a protected word without eating its braces', () => {
    expect(latexToText("{Jos\\'e} {Universit\\'e} Mart{\\'\\i}nez G\\\"{o}del")).toBe('José Université Martínez Gödel');
  });

  it('converts letters written as commands', () => {
    expect(latexToText('S{\\o}ren {\\L}ukasz Stra{\\ss}e \\AE on')).toBe('Søren Łukasz Straße Æon');
  });

  it('unwraps math fonts and leaves escaped dollars as money', () => {
    expect(latexToText('$\\mathcal{O}(n)$ costs \\$5 and \\$10')).toBe('O(n) costs $5 and $10');
  });

  it('collapses whitespace and newlines', () => {
    expect(latexToText('expected to solve\nface   the situation ')).toBe(
      'expected to solve face the situation',
    );
  });

  it('keeps "~" before a number (meaning "about") and treats other "~" as a space', () => {
    expect(latexToText('a ~2.0x improvement, Fig.~3')).toBe('a ~2.0x improvement, Fig. 3');
  });

  it('leaves plain text untouched', () => {
    expect(latexToText('Plain title: with punctuation (ACL).')).toBe(
      'Plain title: with punctuation (ACL).',
    );
  });
});
