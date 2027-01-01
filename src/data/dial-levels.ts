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
  /** Dial level "summary": one short paragraph, kept short at the owner's request. Condensed from paragraphs 1 to 4, the work first. */
  readonly summary: string;
}

export const bioDrafts: BioDrafts = {
  tldr: 'I work on decentralized training and world models at Bagel Labs, where I lead Project Paris, and I’m interested in how representations shape both machine learning and human learning.',

  summary:
    'Hi, I’m Gin, a researcher and builder. ' +
    'I work on decentralized training and world models at Bagel Labs, where I lead Project Paris. Our goal is to train generative models through independently trained experts on distributed, heterogeneous, and consumer-grade hardware. ' +
    'Previously, I co-founded [AFAIK.io](https://afaik.io), a personalized learning platform. ' +
    'I earned my PhD in Computer Science from the University of Waterloo. ' +
    'I’m interested in how representations shape both machine learning and human learning.',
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
  // Condensed from the post and its own words where possible: each tl;dr point follows
  // the "Summary" box of one section, and the last is the three lessons the post ends with.
  framewam: {
    tldr: [
      'Calibrate your validation metric with a visual decode ruler before trusting a 10x drop in loss: when task-critical objects occupy only ~8–16 pixels, lossless RGB patching preserves sprite detail and single-frame action responsiveness far better than a heavily compressed video VAE.',
      'Long training runs kept diverging around step 80,000 while attention logits were silently climbing. If you use QK-Norm on long video sequences, make sure the learnable scale γ is enabled; bias-free QKV + RoPE removes routine logit blowups, and QK-Clip adds a zero-overhead safety net.',
      'At the exact same 130M parameter budget, Flat produced noticeably sharper moving sprites, while Axial trains about 1.4x faster, runs 2.3x–3x faster at cached inference and uses half the KV cache.',
      'Exact within-frame KV caching + torch.compile speeds up inference 12x (5.6 s → 0.45 s at 64 steps) in under 2 GB of VRAM. Always verify inference optimizations recursively over multi-step rollouts: cached BF16 and batch-2 CFG silently drifted over 32 steps, whereas compiled FP32 and dual-stream parallel CFG held steady.',
      'When mixing unlabeled web video with exact-action data, match spatial scale (pixels per tile / action step) across sources before anything else, and test explicit Stay pauses.',
      'Three lessons carry over to robotics World Action Models: offline accuracy does not guarantee closed-loop control — especially on small task-critical objects; attention design quietly decides what a model can copy, control, and generalize; and data alignment and conditioning choices matter as much as backbone architecture.',
    ],
    gists: {
      '1-how-low-is-low-enough-calibrating-error-before-choosing-a-representation':
        'On an early 135M Zelda attempt using a pretrained temporal video VAE, validation MSE fell 10x down to 0.130, yet decoded frames were blurry and closed-loop rollouts turned into mush within a second: we were still roughly 13x short of a usable frame. ' +
        'Link is 16x18 pixels in the native game, 8x9 at the 128x112 working resolution, and just a 2x2 smudge at 8x spatial downsampling, so I moved directly to **raw pixels**: 8x8 patching is lossless packing, and the 58M pixel pilot trained 22x faster and rendered sharp sprites within 2.5 hours.',
      '2-why-long-runs-died-silently-at-step-80000':
        'At 130M parameters and 33-frame windows, long training runs kept diverging around step 80,000 while the training loss stayed nearly flat: attention logits were silently climbing from ~30 to past 3 million. ' +
        'QK-Norm stopped every crash, yet without a learnable scale γ the generated frames turned soft. Bias-free QKV + RoPE removes routine logit blowups, and QK-Clip adds a zero-overhead safety net. Under logit-normal flow schedules, avoid querying exact τ = 0 at inference time.',
      '3-flat-vs-axial-attention-the-speedsharpness-tradeoff':
        'A 33-frame window is 7,392 visual tokens. **Flat** runs full joint self-attention across every space-time pair; **Axial** splits each block into a same-frame spatial pass followed by a same-position temporal pass. ' +
        'At the exact same 130M parameter budget, Axial trains about 1.4x faster, runs 2.3x–3x faster at cached inference and uses half the KV cache, while Flat still produced noticeably sharper moving sprites. ' +
        'Reinvesting Axial\'s compute savings into depth (*Deeper Axial, 215M*) boosted directional steering from 21/48 to 30/48 hits.',
      '4-making-inference-12x-faster-without-breaking-rollouts':
        'Naive inference started out painfully slow: one 64-step frame with the 130M Axial model initially took 5.6 seconds, because every denoising step re-encoded all 32 past context frames from scratch. Encoding their keys and values **once** and reusing them, paired with torch.compile, cut that to 0.45 seconds (12x faster) while using under 2 GB of VRAM. ' +
        'Single-frame checks are not enough for autoregressive world models: cached BF16 and batch-2 CFG silently drifted over 32 steps, whereas compiled FP32 and dual-stream parallel CFG held steady. Cutting denoising steps alone hits an ~86 ms context ceiling (~10 FPS).',
      '5-two-data-traps-when-mixing-web-video-and-exact-actions':
        'Trap A: rebuilding the web dataset as a cleaner full-screen version shrank each tile from 9.8 to 7.9 pixels, so pressing Right once moved Link a different pixel distance in web vs. emulator frames, and validation loss got much worse. ' +
        'Trap B: pseudo-labeled web actions missed true pauses (only 35% recall on Stay), and what looked, in a round-trip test, like the model forgetting vertical terrain came from 32-frame window eviction, not directional bias.',
      '6-inspecting-rollout-failure-modes--and-lessons-for-robotics':
        'Figure 3 steps through pre-rendered rollouts and 5-direction counterfactual branches from the exact same starting frame, for Axial · 215M, Flat · 130M and Axial · 130M, to see where rollouts hold up versus break down. ' +
        'It ends with what Zelda taught me about robotics World Action Models: offline accuracy does not guarantee closed-loop control, attention design quietly decides what a model can copy, control, and generalize, and data alignment and conditioning choices matter as much as backbone architecture.',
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
