// Identity, bio and links — copied from the live site's about page.
// Short copy uses a tiny inline-markdown subset: [text](url), *em*, **strong**.

export const site = {
  name: 'Zhiying (Gin) Jiang',
  shortName: 'Gin Jiang',
  handle: 'gin',
  /** How the site owner appears in papers.bib (used to highlight the name). */
  me: { given: 'Zhiying', family: 'Jiang' },
  tagline: 'researcher and builder',
  url: 'https://bazingagin.github.io',

  quote:
    'If the human brain were so simple that we could understand it, we would be so simple that we couldn’t.',

  avatar: {
    src: '/assets/img/avatar.png',
    alt: 'Hand-drawn Don’t Starve-style character of Gin: spiky dark hair, glasses, black T-shirt',
    caption:
      '[@Quinn](https://twitter.com/YiqinDai) drew this [Don’t Starve](https://www.klei.com/games/dont-starve) character of me',
  },

  bio: [
    'Hi, I’m Gin, a researcher and builder interested in how representations shape both machine learning and human learning.',
    'I currently work on decentralized AI at Bagel Labs, where I lead Project Paris and the development of a decentralized diffusion framework. Our goal is to train generative models through independently trained experts on distributed, heterogeneous, and consumer-grade hardware. We began with text-to-image generation, expanded to text-to-video, and are now exploring action-conditioned world models for robotics and games.',
    'Previously, I co-founded [AFAIK.io](https://afaik.io), a personalized learning platform from the NextAI 2024 cohort. We built knowledge graphs and adaptive learning tools to make systematic, reliable learning more accessible.',
    'I earned my PhD in Computer Science from the University of Waterloo. My thesis, *Less is More: Restricted Representations for Better Interpretability and Generalizability*, explored how constrained representations can improve generalization and interpretability.',
    'Across my work, I keep returning to one idea: good representations remove accidental complexity while preserving the structure needed to reason, generalize, and create.',
    'Outside machine learning, I’m interested in neuroscience, physics, architecture, film, violin, and food science.',
  ],

  // Kept in two halves so the address is not sitting in the HTML for scrapers.
  email: { user: 'bazingagin', domain: 'gmail.com' },

  links: [
    { id: 'scholar', label: 'Google Scholar', href: 'https://scholar.google.com/citations?user=eJ5MnJ8AAAAJ' },
    { id: 'github', label: 'GitHub', href: 'https://github.com/bazingagin' },
    { id: 'twitter', label: 'Twitter / X', href: 'https://twitter.com/ZhiyingJ' },
  ],

  blog: {
    name: 'papyrus',
    description: 'open to debate, grounded in curiosity, and mindful of my own biases',
  },
} as const;

export type Site = typeof site;
