// DRAFT — please review.
// The live site's "projects" page is empty (only the theme's placeholder pages),
// so this list is seeded from what the live site already says elsewhere: the bio,
// the paper abstracts and the public GitHub repos. Edit, reorder or delete freely.

export interface ProjectLink {
  readonly label: string;
  readonly href: string;
}

export interface Project {
  readonly id: string;
  readonly name: string;
  readonly tagline: string;
  /** Role / context line. */
  readonly role: string;
  readonly when: string;
  /** Inline markdown. */
  readonly description: string;
  readonly links: readonly ProjectLink[];
  /** Keys in papers.bib. */
  readonly papers: readonly string[];
}

export const projects: readonly Project[] = [
  {
    id: 'paris',
    name: 'Paris',
    tagline: 'decentralized diffusion models',
    role: 'Bagel Labs · project lead',
    when: '2025 – now',
    description:
      'A decentralized diffusion framework: generative models trained through independently trained experts on distributed, heterogeneous, and consumer-grade hardware. It began with text-to-image generation, expanded to text-to-video, and is now exploring action-conditioned world models for robotics and games.',
    links: [
      { label: 'Paris (arXiv)', href: 'https://arxiv.org/abs/2510.03434' },
      { label: 'Paris 2.0 (arXiv)', href: 'https://arxiv.org/abs/2605.26064' },
      { label: 'HDDM, CVPR 2026', href: 'https://arxiv.org/abs/2603.06741' },
    ],
    papers: ['jiang-2026-heterogeneous', 'rouzbayani-2026-paris2', 'jiang-2025-paris'],
  },
  {
    id: 'afaik',
    name: 'AFAIK.io',
    tagline: 'personalized learning platform',
    role: 'co-founder · NextAI 2024 cohort',
    when: '2024',
    description:
      'Knowledge graphs and adaptive learning tools to make systematic, reliable learning more accessible.',
    links: [{ label: 'afaik.io', href: 'https://afaik.io' }],
    papers: [],
  },
  {
    id: 'npc-gzip',
    name: 'npc_gzip',
    tagline: 'gzip + kNN text classification',
    role: 'open source · ACL 2023',
    when: '2023',
    description:
      'A parameter-free alternative to deep networks for text classification: a simple compressor like gzip combined with a k-nearest-neighbor classifier. I wrote about what it is (and is not) in [gzip+kNN](/blog/2023/gzip/).',
    links: [
      { label: 'GitHub', href: 'https://github.com/bazingagin/npc_gzip' },
      { label: 'Paper', href: 'https://aclanthology.org/2023.findings-acl.426/' },
    ],
    papers: ['jiang-etal-2023-low'],
  },
  {
    id: 'npc-lv',
    name: 'NPC-LV',
    tagline: 'non-parametric learning by compression with latent variables',
    role: 'open source · NeurIPS 2022 spotlight',
    when: '2022',
    description:
      'A learning framework for any dataset with abundant unlabeled data but very few labeled ones: train a generative model without labels, use it as a compressor, and classify with a compressor-based distance. Background in [Learning and Compression](/blog/2023/compression/).',
    links: [
      { label: 'GitHub', href: 'https://github.com/bazingagin/npc_lv' },
      { label: 'Paper', href: 'https://arxiv.org/pdf/2206.11573.pdf' },
    ],
    papers: ['jiang2022few'],
  },
  {
    id: 'iba',
    name: 'IBA',
    tagline: 'information bottlenecks for attribution in transformers',
    role: 'open source · EMNLP 2020 Findings',
    when: '2020',
    description:
      'Applies information bottlenecks to analyze which features a black-box transformer relies on for a prediction, and how information flows through its layers.',
    links: [
      { label: 'GitHub', href: 'https://github.com/bazingagin/IBA' },
      { label: 'Paper', href: 'https://www.aclweb.org/anthology/2020.findings-emnlp.343.pdf' },
    ],
    papers: ['jiang2020inserting'],
  },
];
