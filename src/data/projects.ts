// DRAFT — please review.
// The old site's "projects" page was empty (only the theme's placeholder pages),
// so this list is seeded from what the old site already said elsewhere: the bio,
// the paper abstracts and the public GitHub repos. Edit, reorder or delete freely.
//
// Checked against those sources before the site was published (January 2027): every
// statement below is in the bio or the publication list, and a project's `when` is the
// year(s) of its papers. Things only the owner knows (when a project really started,
// for one) were taken out then and are the owner's to add.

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
    when: '2025–2026',
    description:
      'Project Paris and the development of a decentralized diffusion framework. The goal is to train generative models through independently trained experts on distributed, heterogeneous, and consumer-grade hardware. It began with text-to-image generation, expanded to text-to-video, and is now exploring action-conditioned world models for robotics and games.',
    links: [
      { label: 'Paris (arXiv)', href: 'https://arxiv.org/abs/2510.03434' },
      { label: 'Paris 2.0 (arXiv)', href: 'https://arxiv.org/abs/2605.26064' },
      { label: 'CVPR 2026 paper (arXiv)', href: 'https://arxiv.org/abs/2603.06741' },
    ],
    papers: ['jiang-2026-heterogeneous', 'rouzbayani-2026-paris2', 'jiang-2025-paris'],
  },
  {
    id: 'afaik',
    name: 'AFAIK.io',
    tagline: 'personalized learning platform',
    role: 'co-founder · NextAI 2024 cohort',
    when: '',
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
      'A parameter-free alternative to deep networks for text classification: a simple compressor like gzip combined with a k-nearest-neighbor classifier. More in the post [gzip+kNN](/blog/2023/gzip/).',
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
