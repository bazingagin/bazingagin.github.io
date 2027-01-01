// DRAFT — please rewrite in your own voice.
//
// Shorter versions of the bio for the compressed settings of the dial on the home page.
// They were written by condensing the six paragraphs of `site.bio` (src/data/site.ts).
// One thing in them is not taken from there but from the owner directly (January
// 2027): they lead with the work, said the owner's way, "decentralized training and
// world models at Bagel Labs" (the full bio says "decentralized AI"). Everything else
// is said in the full bio. The longest setting does not use this file at all: it
// shows `site.bio` itself.
//
// Same inline markdown as the bio: [text](url), *em*, **strong**.

export interface BioDrafts {
  /** Dial level "tl;dr": one sentence. The work first, then the interest (paragraphs 2 and 1). */
  readonly tldr: string;
  /** Dial level "summary": one short paragraph. Condensed from paragraphs 1 to 5, the work first. */
  readonly summary: string;
}

export const bioDrafts: BioDrafts = {
  tldr: 'I work on decentralized training and world models at Bagel Labs, where I lead Project Paris, and I’m interested in how representations shape both machine learning and human learning.',

  summary:
    'Hi, I’m Gin, a researcher and builder. ' +
    'I work on decentralized training and world models at Bagel Labs, where I lead Project Paris: generative models trained through independently trained experts on distributed, heterogeneous, and consumer-grade hardware. ' +
    'We began with text-to-image generation, expanded to text-to-video, and now work on action-conditioned world models for robotics and games. ' +
    'Previously, I co-founded [AFAIK.io](https://afaik.io), a personalized learning platform. ' +
    'I earned my PhD in Computer Science from the University of Waterloo; my thesis is *Less is More: Restricted Representations for Better Interpretability and Generalizability*. ' +
    'I’m interested in how representations shape both machine learning and human learning, and I keep returning to one idea: good representations remove accidental complexity while preserving the structure needed to reason, generalize, and create.',
};

// DRAFT — please rewrite in your own voice.
//
// The compressed settings of the dial for each blog post (/blog/<year>/<name>/), keyed by
// the post's file name. Everything here was written by condensing the post itself and
// adds nothing that is not said there. "Full text" and "lossless" do not use this
// file: they show the post.
//
// Same inline markdown as above. A post that is missing here still works, with less
// to show when compressed: its own tl;dr if it has one, and the section headings
// without a gist. A name here that matches no post fails the build.

export interface PostDraft {
  /**
   * Dial level "tl;dr", as a short list (at least one point). `null` means the post
   * has a tl;dr of its own (a paragraph saying "tl;dr" followed by a list), which is
   * shown as written.
   */
  readonly tldr: readonly string[] | null;
  /**
   * Dial level "summary": the gist of each section, keyed by the heading's anchor
   * (the part after # in the section's link). The build fails if a key matches no heading.
   */
  readonly gists: Readonly<Record<string, string>>;
}

export const postDrafts: Readonly<Record<string, PostDraft>> = {
  gzip: {
    tldr: null,
    gists: {
      'main-idea':
        'Compressors are good at capturing regularity, and objects from the same category share more regularity than those from different categories. ' +
        '*Normalized Compression Distance* (NCD) uses a compressor to approximate *information distance*, which is not computable; ' +
        'a test point then gets its label by the majority vote of its nearest training points (*k*NN).',
      'concerns-regarding-to-accuracy-calculation':
        'The code does not calculate top-*k* accuracy: it reports the maximum accuracy when votes are tied, a choice documented in Appendix C of the paper. ' +
        'Comparing only that upper bound to other methods is still an unfair comparison, so results with the `random` and `minimum` strategies are added.',
      'suitable-scenarios':
        '*gzip*+*k*NN is easy to understand and implement, universal, and needs only a CPU. ' +
        'It suits low-resource datasets that pretrained models haven’t seen a lot, and datasets that are compressible.',
      limitations:
        'Our paper only explores topic classification, so its findings may not be extrapolated to tasks like sentiment analysis and natural language inference. ' +
        'For the method itself the top concern is speed, due to the O(n²) computational complexity of *k*NN.',
      'what-excites-me':
        'Possibilities! *gzip* is just a tool that helps us approximate *information distance*. ' +
        'In the framework, *Non-Parametric learning with Compression* (NPC), both the compressor and the aggregation are replaceable, ' +
        'and another direction is to optimize *information distance* directly.',
    },
  },
  compression: {
    tldr: [
      'Unsupervised learning can be viewed as compression: optimizing certain generative models is minimizing code length.',
      'Compression can help supervised learning: a compressor gives a distance between two samples, which a *k*NN classifier can use.',
      'Combined: unsupervised learning improves the compressor, and the compressor helps supervised learning.',
    ],
    gists: {
      'when-unsupervised-learning-is-compression':
        'Unsupervised learning is learning to capture regularity, and how well it is captured is reflected by how short the estimated compressed length can be. ' +
        'For VAEs and for autoregressive models like GPT, optimizing the model is equivalent to minimizing code length, so the value of the loss function can be used as the estimated code length.',
      'when-compression-helps-supervised-learning':
        'The similarity our intuition sees between two objects can be captured by the minimum length of the program that converts one to the other: *information distance*. ' +
        'It rests on Kolmogorov complexity, which is incomputable but can be approximated with a compressor. ' +
        'That gives *Normalized Compression Distance* (NCD), and with a distance a *k*NN classifier can do supervised learning.',
      'when-the-above-two-combined':
        'Unsupervised learning optimizes towards the minimum code length, so it helps approximate Kolmogorov complexity better. ' +
        'A VAE or GPT can therefore be the compressor: use nELBO or the log probability directly as the estimated compressed length, then classify with NCD and *k*NN.',
    },
  },
};
