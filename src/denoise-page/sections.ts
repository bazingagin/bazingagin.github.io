// The page's sections. Each one is denoised by its own "expert" (see src/lib/denoise/experts.ts).
// `id` is the section's anchor and the key for its colour in denoise.css.

export interface SectionInfo {
  readonly id: string;
  readonly label: string;
}

export const SECTIONS: readonly SectionInfo[] = [
  { id: 'about', label: 'about' },
  { id: 'papers', label: 'publications' },
  { id: 'projects', label: 'projects' },
  { id: 'blog', label: 'blog' },
  { id: 'contact', label: 'contact' },
];
