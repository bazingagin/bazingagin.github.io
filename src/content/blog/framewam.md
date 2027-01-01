---
title: "What Zelda Taught Me About World Action Models"
date: 2026-12-31
tags: ["world action models"]
author: "Gin"
---

<div class="fw">
<figure>
  <video controls playsinline muted loop preload="metadata" poster="/assets/framewam/site/demo_v2_52s_diverse_keys_poster.png">
    <source src="/assets/framewam/site/demo_v2_52s_diverse_keys.webm" type="video/webm" />
    <source src="/assets/framewam/site/demo_v2_52s_diverse_keys.mp4" type="video/mp4" />
  </video>
  <figcaption><strong>Selected 52-second showcase (215M WAM + 26.5M display upscaler):</strong> actions do affect both Link and the background, but the model still misses background details from time to time, even within the 32-frame context window. Failure modes are covered in Sections 5 and 6.</figcaption>
</figure>
</div>

<p>
  Reading recent papers on <strong>World Action Models (WAMs)</strong> makes the recipe sound pretty straightforward: compress video with a pretrained autoencoder, condition a diffusion transformer on action inputs, mix in internet gameplay footage, and roll out the future.
</p>

<p>
  Yet once you try to train even a small interactive world model from scratch, the interesting parts happen in the gaps between the clean block diagrams and actual rollouts. Classic 2D pixel art turns out to be a great microscope for this. When a model blurs small sprites, cheats with a shortcut, or loses track of a room boundary, you do not need a fancy benchmark to tell you — you see it with your own eyes on frame one.
</p>

<p>
  In this post, I'd like to share the concrete pitfalls I ran into while training a 58M to 215M pixel transformer family (<strong>FrameWAM</strong>) on <em>The Legend of Zelda: A Link to the Past</em> earlier this year — as a way to celebrate Zelda's 40th birthday : )
</p>

<div class="fw">
<div class="scope-note">
  <strong>Disclaimer:</strong> FrameWAM is a short-term toy research project for learning how World Action Models behave under the hood. The point of this post is not to claim a solved simulator, but to document pitfalls that keep showing up in practice — including in real robotics world models — while keeping the scope in mind (small scale, 2D pixel space)<a class="fn-ref" href="#fn-1">[1]</a>.
</div>
</div>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/illus_01_hero_framewam.svg" alt="FrameWAM overview showing 32 past Zelda frames and an action input entering a pixel transformer to predict the next 128 by 112 frame" />
  <figcaption><strong>FrameWAM at a glance:</strong> 32 past RGB frames and the player's action command enter a raw-pixel transformer to predict the next 128x112 frame (224 patches with 8x reduction per side), with no temporal video VAE. On this zoomed crop, Link is ~10x14 pixels (about 4-6 patches on the 14x16 grid).</figcaption>
</figure>
</div>

<div class="fw">
<div class="card" id="fig0">
  <div class="card-title">
    <span>Figure 1 · How FrameWAM Predicts One Frame</span>
    <span style="font-weight:400;text-transform:none;">Click any stage to inspect</span>
  </div>
  <div class="arch-legend" aria-label="Figure 1 color key">
    <span class="arch-legend-item"><span class="arch-swatch" style="background:#edf4fc;border:1.5px solid #2563a6;"></span>Visual RGB frames</span>
    <span class="arch-legend-item"><span class="arch-swatch" style="background:#fdf0ea;border:1.5px solid #d95d2b;"></span>Action &amp; noise conditioning</span>
    <span class="arch-legend-item"><span class="arch-swatch" style="background:#f5f2ec;border:1.5px solid #4a4741;"></span>Transformer model &amp; KV cache</span>
  </div>
  <svg class="arch-svg" viewBox="0 0 720 330" role="img" aria-label="Interactive five-stage FrameWAM architecture diagram">
    <defs>
      <marker id="arr-ink" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#5c5851"/>
      </marker>
      <marker id="arr-accent" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#d95d2b"/>
      </marker>
      <marker id="arr-blue" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#2563a6"/>
      </marker>
    </defs>
    <rect x="206" y="16" width="340" height="236" rx="14" fill="#faf8f4" stroke="#ded8cc" stroke-width="1.2" stroke-dasharray="5 4"/>
    <text x="376" y="34" text-anchor="middle" font-size="10.5" font-weight="600" fill="#767168" font-family="ui-monospace, monospace">PER-FRAME FLOW DENOISING (8-64 EULER STEPS)</text>
    <line x1="176" y1="100" x2="244" y2="100" stroke="#2563a6" stroke-width="2.0" marker-end="url(#arr-blue)"/>
    <line x1="504" y1="100" x2="564" y2="100" stroke="#2563a6" stroke-width="2.0" marker-end="url(#arr-blue)"/>
    <line x1="176" y1="196" x2="244" y2="132" stroke="#d95d2b" stroke-width="1.9" stroke-dasharray="4 3" marker-end="url(#arr-accent)"/>
    <line x1="354" y1="152" x2="354" y2="180" stroke="#5c5851" stroke-width="1.7" marker-end="url(#arr-ink)"/>
    <line x1="398" y1="180" x2="398" y2="152" stroke="#5c5851" stroke-width="1.7" marker-end="url(#arr-ink)"/>
    <path d="M 636 144 L 636 292 L 98 292 L 98 148" fill="none" stroke="#2563a6" stroke-width="1.8" stroke-dasharray="5 3" marker-end="url(#arr-blue)"/>
    <rect x="163" y="278" width="408" height="26" rx="13" fill="#edf4fc" stroke="#bdd6f2" stroke-width="1"/>
    <text x="367" y="295" text-anchor="middle" font-size="10.5" font-weight="600" fill="#2563a6" font-family="ui-monospace, monospace">Autoregressive loop → slide into 32-frame history</text>
    <g class="arch-node" data-node="history">
      <rect class="node-box" x="20" y="54" width="154" height="90" rx="10" fill="#edf4fc" stroke="#2563a6" stroke-width="1.6"/>
      <rect x="34" y="68" width="24" height="18" rx="3" fill="#ffffff" stroke="#8eb4df" stroke-width="1"/>
      <rect x="39" y="72" width="24" height="18" rx="3" fill="#ffffff" stroke="#5c93d1" stroke-width="1"/>
      <rect x="44" y="76" width="24" height="18" rx="3" fill="#d8e9fa" stroke="#2563a6" stroke-width="1.2"/>
      <text x="78" y="82" font-size="12" font-weight="700" fill="#184273">1. History</text>
      <text x="78" y="98" font-size="10.5" fill="#3a526e">32 past frames</text>
      <text x="97" y="120" text-anchor="middle" font-size="10" fill="#4a5e78" font-family="ui-monospace, monospace">8x8 patches · 224/frame</text>
      <text x="97" y="134" text-anchor="middle" font-size="9.5" fill="#2563a6" font-family="ui-monospace, monospace">no video VAE</text>
    </g>
    <g class="arch-node" data-node="cond">
      <rect class="node-box" x="20" y="164" width="154" height="74" rx="10" fill="#fdf0ea" stroke="#d95d2b" stroke-width="1.6"/>
      <text x="97" y="187" text-anchor="middle" font-size="12" font-weight="700" fill="#a93f16">2. Action + Noise τ</text>
      <text x="97" y="205" text-anchor="middle" font-size="10.5" fill="#5e3d2f">Action input + flow time</text>
      <text x="97" y="223" text-anchor="middle" font-size="9.8" fill="#a93f16" font-family="ui-monospace, monospace">Known / Stay / Null</text>
    </g>
    <g class="arch-node selected" data-node="trunk">
      <rect class="node-box" x="248" y="50" width="256" height="102" rx="11" fill="#ffffff" stroke="#4a4741" stroke-width="1.8"/>
      <text x="376" y="76" text-anchor="middle" font-size="14" font-weight="750" fill="#1a1917">3. Pixel DiT Backbone</text>
      <text x="376" y="96" text-anchor="middle" font-size="11.5" fill="#4a4741">Flat (full 7,392) vs. Axial (spatial + temporal)</text>
      <rect x="270" y="109" width="212" height="28" rx="6" fill="#f5f2ec" stroke="#ded8cc" stroke-width="1"/>
      <text x="376" y="127" text-anchor="middle" font-size="10.5" font-weight="600" fill="#1a1917" font-family="ui-monospace, monospace">130M-215M · RoPE · QK-Clip</text>
    </g>
    <g class="arch-node" data-node="cache">
      <rect class="node-box" x="252" y="182" width="248" height="58" rx="10" fill="#f5f2ec" stroke="#5c5851" stroke-width="1.6"/>
      <text x="376" y="205" text-anchor="middle" font-size="12" font-weight="700" fill="#1a1917">4. Exact Context KV Cache</text>
      <text x="376" y="224" text-anchor="middle" font-size="10.2" fill="#4a4741">Encode 32 past frames once · ~12x faster</text>
    </g>
    <g class="arch-node" data-node="output">
      <rect class="node-box" x="568" y="54" width="136" height="90" rx="10" fill="#edf4fc" stroke="#2563a6" stroke-width="1.6"/>
      <text x="636" y="80" text-anchor="middle" font-size="12.5" font-weight="700" fill="#184273">5. Next Frame</text>
      <text x="636" y="100" text-anchor="middle" font-size="11" fill="#2563a6" font-weight="600" font-family="ui-monospace, monospace">128x112 RGB</text>
      <text x="636" y="119" text-anchor="middle" font-size="10" fill="#3a526e">Fed back into history</text>
      <text x="636" y="133" text-anchor="middle" font-size="9.5" fill="#5c7696">(opt. 2x display upscaler)</text>
    </g>
  </svg>
  <div id="archDetail" class="arch-detail">
    <div class="arch-stage-note" data-node="history"><strong>1. History (32 Past Frames):</strong> 32 past 128x112 RGB frames sliced directly into 8x8 patches (224 tokens per frame, no video VAE). Keeping one grid per frame avoids temporal action chunking and preserves small sprites.</div>
    <div class="arch-stage-note" data-node="cond"><strong>2. Action + Noise Conditioning:</strong> Each frame receives its action vector and its own diffusion-forcing noise level τ. Separating explicit Stay, unknown web action, and classifier-free guidance null tokens prevents pause drift.</div>
    <div class="arch-stage-note active" data-node="trunk"><strong>3. Pixel DiT Backbone (130M-215M):</strong> Every frame becomes 224 lossless 8x8 RGB patches, giving 7,392 tokens across a 33-frame window. At the exact same 130M size, <strong>Flat</strong> attends across all tokens in one hop, while <strong>Axial</strong> splits each block into same-frame spatial and same-position temporal passes.</div>
    <div class="arch-stage-note" data-node="cache"><strong>4. Exact Context KV Cache:</strong> Across 8-64 Euler denoising steps for frame t, the 32 past frames never change. Computing their keys and values once speeds up both Flat and Axial by about 12x at 64 steps.</div>
    <div class="arch-stage-note" data-node="output"><strong>5. Next Frame &amp; Autoregressive Loop:</strong> The denoised 128x112 RGB frame slides into the 32-frame history (lightly re-noised to match diffusion-forcing training) to predict the next step. An optional 26.5M display upscaler doubles resolution to 256x224 for viewing only.</div>
  </div>
</div>
</div>

## 1. How Low Is Low Enough? Calibrating Error Before Choosing a Representation

### Intuition

<p>
  If you start building a video world model today, the standard instinct is to compress frames with a pretrained temporal video VAE — typically 8x spatial downsampling and 4 frames per latent step<a class="cite-ref" href="#ref-1">[1]</a>. On an early 135M Zelda attempt using that recipe, validation MSE fell 10x down to 0.130 over 33 hours of training. Looking at the loss curve alone, things looked healthy. Yet when we decoded the predicted videos back to RGB, single frames were blurry, Link disappeared, and closed-loop rollouts turned into mush within a second.
</p>

<p>
  Wait — was latent MSE lying to us? Not really. We just had no ruler for what <code>0.130</code> actually looks like in pixels, or how low latent error needed to go before sprites become legible.
</p>

<p>
  To measure that bar directly, we took real frames, encoded them through the VAE, injected known amounts of noise into the latents, and decoded them back to RGB. The answer jumped off the screen immediately: MSE 0.002 and 0.008 stay sharp, 0.033 is already breaking down, and 0.130 is completely destroyed. A 10x drop in loss felt reassuring only because we had no visual ruler; we were still roughly 13x short of a usable frame.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/fig_decode_ruler.png" alt="2x3 Decode Ruler comparing Ground Truth, latent MSE 0.002, 0.008, 0.033, 0.130, and 135M latent model output" />
  <figcaption><strong>The Decode Ruler.</strong> Top row: ground truth, plus real latents corrupted to MSE 0.002 (crisp) and 0.008 (still sharp). Bottom row: MSE 0.033 (breaking down), MSE 0.130 (destroyed — right where the 135M latent model sat), and the model's actual 1-step decoded output.</figcaption>
</figure>
</div>

### Mechanism: Why Compression Crushes Small Sprites (and Why Patching Does Not)

<p>
  Seeing that ruler naturally raised a second, more basic question: instead of spending 10x more compute chasing 0.01 latent MSE, should we use a compressed video VAE on Zelda at all? A validation number only measures progress inside the representation you chose.
</p>

<p>
  Looking at Link makes the bottleneck obvious. In the native SNES game (256x224), Link is already just 16x18 pixels. Downsampling 2x to our 128x112 working resolution brings him to 8x9 pixels — compact, yet still clearly recognizable. Push the native frame through an 8x spatial video VAE, and Link collapses into a 2x2 green smudge. Compressing 4 frames together temporally also forces control into 4-frame chunks instead of single-frame responses.
</p>

<div class="fw">
<figure style="max-width:390px;margin:22px auto;">
  <img class="illus-img" src="/assets/framewam/media/fig_link_scale.png" alt="Link sprite at Native 1x, 2x downsampled, 4x, and 8x" />
  <figcaption><strong>Why I kept raw pixels at 128x112:</strong> Link is 16x18 px native, 8x9 px at 2x downsample (still sharp), and just a 2x2 smudge at 8x spatial downsampling.</figcaption>
</figure>
</div>

<p>
  That observation made me drop the video VAE and move directly to <strong>raw pixels</strong><a class="cite-ref" href="#ref-2">[2]</a>. I built FrameWAM from scratch as a 58M-parameter pixel transformer operating on 128x112 RGB frames (one frame per step, trained with per-frame diffusion forcing<a class="cite-ref" href="#ref-3">[3]</a>). Rather than compressing through a VAE, each 128x112 frame is sliced into non-overlapping 8x8-pixel patches — an 8x reduction on each side (<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>16</mn><mo>×</mo><mn>14</mn><mo>=</mo><mn>224</mn></mrow><annotation encoding="application/x-tex">16 \times 14 = 224</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">16</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">×</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">14</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">224</span></span></span></span> tokens per frame).
</p>

<p>
  Notice the key distinction: <strong>8x8 patching is lossless packing, not lossy compression.</strong> Each patch token retains all <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>8</mn><mo>×</mo><mn>8</mn><mo>×</mo><mn>3</mn><mo>=</mo><mn>192</mn></mrow><annotation encoding="application/x-tex">8 \times 8 \times 3 = 192</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">8</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">×</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">8</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">×</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">3</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">192</span></span></span></span> exact RGB values, projects them linearly into the transformer's hidden dimension, and unpacks straight back to 8x8 pixels at the output. Dropping the VAE removed both the spatial blur bottleneck and 4-frame control chunking at once: the 58M pixel pilot trained <strong>22x faster</strong> on the same hardware and rendered sharp sprites on held-out dungeons within 2.5 hours.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/fig_pixel_rebuild_22k.png" alt="Four consecutive steps comparing Ground Truth, 58M 1-step prediction, and 58M open-loop rollout" />
  <figcaption><strong>58M raw-pixel pilot after ~2.5 hours (4 consecutive steps):</strong> 1-step predictions (middle row) stay sharp on held-out sprites without any VAE, while open-loop rollout (bottom row) still drifts after 1-2 steps — motivating larger context and cleaner dynamics next.</figcaption>
</figure>
</div>

<div class="fw">
<details>
  <summary>Quick numbers · Video-VAE baseline vs. 58M raw-pixel pilot</summary>
  <div class="details-body">
    <table>
      <thead>
        <tr>
          <th style="width:24%;">Measurement</th>
          <th style="width:26%;">Video-VAE DiT (135M)</th>
          <th style="width:25%;">Pixel Pilot (58M, 50k)</th>
          <th style="width:25%;">Pixel Pilot (58M, 150k)</th>
        </tr>
      </thead>
      <tbody>
        <tr><td>Representation</td><td>4-frame Video-VAE latent</td><td>Raw RGB pixels (1 frame)</td><td>Raw RGB pixels (1 frame)</td></tr>
        <tr><td>Training speed</td><td>~6 samples/s</td><td>134.8 samples/s (22x)</td><td>134.8 samples/s</td></tr>
        <tr><td>Held-out 1-step visual</td><td>Blurry / sprites gone</td><td>Sharp (by ~2.5 h)</td><td>Sharp</td></tr>
        <tr><td>Autoregressive horizon</td><td>Mush in 3-4 steps</td><td>Holds ~6-8 frames</td><td>Holds ~6-8 frames, slower fade</td></tr>
      </tbody>
    </table>
  </div>
</details>
</div>

<div class="fw">
<div class="summary-box" id="rep-summary">
  <div class="summary-box-title">Summary</div>
  <ul>
    <li>Always calibrate your validation metric with a visual decode ruler before trusting a 10x drop in loss.</li>
    <li>When task-critical objects occupy only ~8–16 pixels, lossless RGB patching preserves both sprite detail and single-frame action responsiveness far better than a heavily compressed video VAE.</li>
  </ul>
</div>
</div>

## 2. Why Long Runs Died Silently at Step 80,000

### Intuition

<p>
  Once I scaled FrameWAM to 130M parameters and 33-frame windows, a strange failure appeared. Long training runs kept diverging around step 80,000 — well <em>after</em> peak learning rate, when cosine decay had already pulled the step size way down. Even weirder, the training loss stayed nearly flat while gradient norms doubled every ~150 steps until every update clipped to zero.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/site/stability_full_run_2k_90k.svg" alt="Two-panel chart over training steps 2k to 90k: gradient norm on a log scale and training loss, for the run with no protection and the run with bias-free RoPE and QK-Clip" />
  <figcaption><strong>Silent late-training instability (full run, steps 2k–90k):</strong> the same 130M Flat model with no protection (biased QKV; crashed near step 84k) and with bias-free RoPE + QK-Clip (0 clips, 0 skips). (Left) Gradient norm on a log scale: a ~75x surge after the learning rate had already decayed by about three quarters. (Right) Training loss over the same steps: it looks flat right up to the crash.</figcaption>
</figure>
</div>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/site/stability_crash_zoom_78k_84k.svg" alt="Two-panel chart zoomed to training steps 78k to 84k: gradient norm on a log scale and training loss, for the run with no protection and the run with bias-free RoPE and QK-Clip" />
  <figcaption><strong>Crash zoom (steps 78k–84k):</strong> (Left) The gradient norm doubles every ~150 steps; the guard starts skipping updates just before step 84k, and the run hard-stops once every update is being skipped. (Right) The training loss barely ticks up during the entire 75x gradient surge.</figcaption>
</figure>
</div>

<p>
  Probing the raw attention logits inside those unprotected runs solved two mysteries at once. First, attention logits were silently climbing from ~30 into the hundreds of thousands — and past 3 million — right before the crash. Second, a late checkpoint that had briefly fooled us by looking unusually crisp on one test frame wasn't healthier at all: it was a lucky snapshot inside a dying run, where saturated near-argmax attention acted like brittle pixel copying right before hitting infinity (and broke completely on other scenes).
</p>

### Derivation: Why Unscaled QK-Norm Turned Sprites Blurry

<p>
  Naturally, my first instinct was to add <strong>QK-Norm</strong><a class="cite-ref" href="#ref-4">[4]</a> — the standard stabilization trick used across production image and video transformers like SD3<a class="cite-ref" href="#ref-5">[5]</a>, FLUX.1<a class="cite-ref" href="#ref-6">[6]</a>, and Wan 2.1<a class="cite-ref" href="#ref-7">[7]</a>. It stopped every single crash immediately. Yet the generated frames turned soft and rollouts collapsed.
</p>

<p>
  What just happened? Why did the exact trick that works everywhere else break our pixel transformer? It came down to one tiny omitted detail: I normalized <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>Q</mi></mrow><annotation encoding="application/x-tex">Q</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.8778em;vertical-align:-0.1944em;"></span><span class="mord mathnormal">Q</span></span></span></span> and <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>K</mi></mrow><annotation encoding="application/x-tex">K</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6833em;"></span><span class="mord mathnormal" style="margin-right:0.0715em;">K</span></span></span></span> <em>without a learnable scale parameter</em> <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow><annotation encoding="application/x-tex">\gamma</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal" style="margin-right:0.0556em;">γ</span></span></span></span> (an easy bug if you hand-write functional normalization or copy DiT's<a class="cite-ref" href="#ref-8">[8]</a> affine-free norm setting; PyTorch 2.4+'s built-in <code>nn.RMSNorm</code> and <code>nn.LayerNorm</code> include <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow><annotation encoding="application/x-tex">\gamma</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal" style="margin-right:0.0556em;">γ</span></span></span></span> by default).
</p>

<p>
  You can see why that single missing <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow><annotation encoding="application/x-tex">\gamma</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal" style="margin-right:0.0556em;">γ</span></span></span></span> blurs long video sequences straight from the softmax formula<a class="fn-ref" href="#fn-2">[2]</a>. Suppose a head has dimension <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>d</mi><mi>h</mi></msub><mo>=</mo><mn>64</mn></mrow><annotation encoding="application/x-tex">d_h = 64</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.8444em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">64</span></span></span></span>, and RMS-normalizing queries and keys without a learnable scale enforces <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi></mrow><mo stretchy="false">(</mo><mi>q</mi><mo stretchy="false">)</mo><mo>=</mo><mrow><mi mathvariant="normal">R</mi><mi mathvariant="normal">M</mi><mi mathvariant="normal">S</mi></mrow><mo stretchy="false">(</mo><mi>k</mi><mo stretchy="false">)</mo><mo>=</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">\mathrm{RMS}(q) = \mathrm{RMS}(k) = 1</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord"><span class="mord mathrm">RMS</span></span><span class="mopen">(</span><span class="mord mathnormal" style="margin-right:0.0359em;">q</span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord"><span class="mord mathrm">RMS</span></span><span class="mopen">(</span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">1</span></span></span></span>, so <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∥</mi><mi>q</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mo>=</mo><mi mathvariant="normal">∥</mi><mi>k</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mo>=</mo><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt></mrow><annotation encoding="application/x-tex">\|q\|_2 = \|k\|_2 = \sqrt{d_h}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0359em;">q</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.04em;vertical-align:-0.1828em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span></span></span></span>. By Cauchy-Schwarz, the scaled attention logit <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi></mrow><annotation encoding="application/x-tex">L</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6833em;"></span><span class="mord mathnormal">L</span></span></span></span> on any key is strictly upper-bounded:
</p>

<div class="fw">
<div class="equation-block">
  <span class="katex-display"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mi>L</mi><mo>=</mo><mfrac><mrow><msup><mi>q</mi><mi mathvariant="normal">⊤</mi></msup><mi>k</mi></mrow><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt></mfrac><mtext>  </mtext><mo>≤</mo><mtext>  </mtext><mfrac><mrow><mi mathvariant="normal">∥</mi><mi>q</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mtext> </mtext><mi mathvariant="normal">∥</mi><mi>k</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub></mrow><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt></mfrac><mtext>  </mtext><mo>=</mo><mtext>  </mtext><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt><mtext>  </mtext><mo>=</mo><mtext>  </mtext><msqrt><mn>64</mn></msqrt><mtext>  </mtext><mo>=</mo><mtext>  </mtext><mn>8.</mn></mrow><annotation encoding="application/x-tex">L = \frac{q^\top k}{\sqrt{d_h}} \;\le\; \frac{\|q\|_2\,\|k\|_2}{\sqrt{d_h}} \;=\; \sqrt{d_h} \;=\; \sqrt{64} \;=\; 8.</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6833em;"></span><span class="mord mathnormal">L</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:2.4561em;vertical-align:-0.93em;"></span><span class="mord"><span class="mopen nulldelimiter"></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:1.5261em;"><span style="top:-2.2528em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span></span></span><span style="top:-3.23em;"><span class="pstrut" style="height:3em;"></span><span class="frac-line" style="border-bottom-width:0.04em;"></span></span><span style="top:-3.677em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">q</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8491em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">⊤</span></span></span></span></span></span></span></span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.93em;"><span></span></span></span></span></span><span class="mclose nulldelimiter"></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≤</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:2.357em;vertical-align:-0.93em;"></span><span class="mord"><span class="mopen nulldelimiter"></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:1.427em;"><span style="top:-2.2528em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span></span></span><span style="top:-3.23em;"><span class="pstrut" style="height:3em;"></span><span class="frac-line" style="border-bottom-width:0.04em;"></span></span><span style="top:-3.677em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0359em;">q</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.93em;"><span></span></span></span></span></span><span class="mclose nulldelimiter"></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.24em;vertical-align:-0.2339em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:1.0061em;"><span class="svg-align" style="top:-3.2em;"><span class="pstrut" style="height:3.2em;"></span><span class="mord" style="padding-left:1em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.9661em;"><span class="pstrut" style="height:3.2em;"></span><span class="hide-tail" style="min-width:1.02em;height:1.28em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.28em" viewBox="0 0 400000 1296" preserveAspectRatio="xMinYMin slice"><path d="M263,681c0.7,0,18,39.7,52,119 c34,79.3,68.167,158.7,102.5,238c34.3,79.3,51.8,119.3,52.5,120 c340,-704.7,510.7,-1060.3,512,-1067 l0 -0 c4.7,-7.3,11,-11,19,-11 H40000v40H1012.3 s-271.3,567,-271.3,567c-38.7,80.7,-84,175,-136,283c-52,108,-89.167,185.3,-111.5,232 c-22.3,46.7,-33.8,70.3,-34.5,71c-4.7,4.7,-12.3,7,-23,7s-12,-1,-12,-1 s-109,-253,-109,-253c-72.7,-168,-109.3,-252,-110,-252c-10.7,8,-22,16.7,-34,26 c-22,17.3,-33.3,26,-34,26s-26,-26,-26,-26s76,-59,76,-59s76,-60,76,-60z M1001 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.2339em;"><span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.04em;vertical-align:-0.0839em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.9561em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord">64</span></span></span><span style="top:-2.9161em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.0839em;"><span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">8.</span></span></span></span></span>
</div>
</div>

<p>
  Now consider one query patch trying to copy a single matching past patch out of our <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>=</mo><mn>33</mn><mo>×</mo><mn>224</mn><mo>=</mo><mn>7,392</mn></mrow><annotation encoding="application/x-tex">N = 33 \times 224 = 7{,}392</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6833em;"></span><span class="mord mathnormal" style="margin-right:0.109em;">N</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">33</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">×</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">224</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.8389em;vertical-align:-0.1944em;"></span><span class="mord">7</span><span class="mord"><span class="mpunct">,</span></span><span class="mord">392</span></span></span></span> video tokens, where the other <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>N</mi><mo>−</mo><mn>1</mn><mo>=</mo><mn>7,391</mn></mrow><annotation encoding="application/x-tex">N - 1 = 7{,}391</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7667em;vertical-align:-0.0833em;"></span><span class="mord mathnormal" style="margin-right:0.109em;">N</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">1</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.8389em;vertical-align:-0.1944em;"></span><span class="mord">7</span><span class="mord"><span class="mpunct">,</span></span><span class="mord">391</span></span></span></span> tokens sit around score <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>0</mn></mrow><annotation encoding="application/x-tex">0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span>. Even at the mathematical maximum <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>=</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">L = 8</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6833em;"></span><span class="mord mathnormal">L</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">8</span></span></span></span>, the softmax attention kept on that single true match is capped at:
</p>

<div class="fw">
<div class="equation-block">
  <span class="katex-display"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><msub><mi>p</mi><mi>max</mi><mo>⁡</mo></msub><mo stretchy="false">(</mo><mi>L</mi><mo stretchy="false">)</mo><mtext>  </mtext><mo>=</mo><mtext>  </mtext><mfrac><msup><mi>e</mi><mi>L</mi></msup><mrow><msup><mi>e</mi><mi>L</mi></msup><mo>+</mo><mo stretchy="false">(</mo><mi>N</mi><mo>−</mo><mn>1</mn><mo stretchy="false">)</mo></mrow></mfrac><mtext>  </mtext><mtext>  </mtext><mo>⟹</mo><mtext>  </mtext><mtext>  </mtext><msub><mi>p</mi><mi>max</mi><mo>⁡</mo></msub><mo stretchy="false">(</mo><mn>8</mn><mo stretchy="false">)</mo><mtext>  </mtext><mo>=</mo><mtext>  </mtext><mfrac><msup><mi>e</mi><mn>8</mn></msup><mrow><msup><mi>e</mi><mn>8</mn></msup><mo>+</mo><mn>7,391</mn></mrow></mfrac><mtext>  </mtext><mo>≈</mo><mtext>  </mtext><mn>28.7</mn><mi mathvariant="normal">%</mi><mi mathvariant="normal">.</mi></mrow><annotation encoding="application/x-tex">p_{\max}(L) \;=\; \frac{e^{L}}{e^{L} + (N - 1)} \;\implies\; p_{\max}(8) \;=\; \frac{e^8}{e^8 + 7{,}391} \;\approx\; 28.7\%.</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord"><span class="mord mathnormal">p</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.1514em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mop mtight"><span class="mtight">m</span><span class="mtight">a</span><span class="mtight">x</span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mopen">(</span><span class="mord mathnormal">L</span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:2.4543em;vertical-align:-0.936em;"></span><span class="mord"><span class="mopen nulldelimiter"></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:1.5183em;"><span style="top:-2.314em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord mathnormal">e</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.7673em;"><span style="top:-2.989em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mathnormal mtight">L</span></span></span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">+</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mopen">(</span><span class="mord mathnormal" style="margin-right:0.109em;">N</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mord">1</span><span class="mclose">)</span></span></span><span style="top:-3.23em;"><span class="pstrut" style="height:3em;"></span><span class="frac-line" style="border-bottom-width:0.04em;"></span></span><span style="top:-3.677em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord mathnormal">e</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8413em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mathnormal mtight">L</span></span></span></span></span></span></span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.936em;"><span></span></span></span></span></span><span class="mclose nulldelimiter"></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">⟹</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord"><span class="mord mathnormal">p</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.1514em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mop mtight"><span class="mtight">m</span><span class="mtight">a</span><span class="mtight">x</span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mopen">(</span><span class="mord">8</span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:2.3715em;vertical-align:-0.8804em;"></span><span class="mord"><span class="mopen nulldelimiter"></span><span class="mfrac"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:1.4911em;"><span style="top:-2.314em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord mathnormal">e</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.7401em;"><span style="top:-2.989em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">8</span></span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">+</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mord">7</span><span class="mord"><span class="mpunct">,</span></span><span class="mord">391</span></span></span><span style="top:-3.23em;"><span class="pstrut" style="height:3em;"></span><span class="frac-line" style="border-bottom-width:0.04em;"></span></span><span style="top:-3.677em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord mathnormal">e</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8141em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">8</span></span></span></span></span></span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.8804em;"><span></span></span></span></span></span><span class="mclose nulldelimiter"></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≈</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.8056em;vertical-align:-0.0556em;"></span><span class="mord">28.7%.</span></span></span></span></span>
</div>
</div>

<p>
  Over <strong>71% of the attention mass leaks into the 7,391 background tokens</strong> — averaging unrelated patches together and blurring crisp sprites! Once you keep the learnable scale <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow><annotation encoding="application/x-tex">\gamma</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal" style="margin-right:0.0556em;">γ</span></span></span></span>, the matching score can reach <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>≈</mo><mn>13.5</mn></mrow><annotation encoding="application/x-tex">L \approx 13.5</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6833em;"></span><span class="mord mathnormal">L</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≈</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">13.5</span></span></span></span>, giving <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>p</mi><mi>max</mi><mo>⁡</mo></msub><mo stretchy="false">(</mo><mn>13.5</mn><mo stretchy="false">)</mo><mo>≈</mo><mn>99</mn><mi mathvariant="normal">%</mi></mrow><annotation encoding="application/x-tex">p_{\max}(13.5) \approx 99\%</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord"><span class="mord mathnormal">p</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.1514em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mop mtight"><span class="mtight">m</span><span class="mtight">a</span><span class="mtight">x</span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mopen">(</span><span class="mord">13.5</span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≈</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.8056em;vertical-align:-0.0556em;"></span><span class="mord">99%</span></span></span></span> sharp copying while still preventing blowups.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/illus_03_stability_qknorm_trap.svg" alt="Two-panel stability chart: Peak attention scores by setup and Softmax competition curve over 7,392 tokens" />
  <figcaption><strong>Attention stability overview:</strong> (Left) Peak attention scores across four setups — unprotected biased QKV exploded past 3M, QK-Clip held biased QKV at its ceiling, and bias-free QKV with RoPE kept both 130M and 215M runs safely below the ceiling with zero clips triggered. (Right) Softmax competition <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msup><mi>e</mi><mi>L</mi></msup><mi mathvariant="normal">/</mi><mo stretchy="false">(</mo><msup><mi>e</mi><mi>L</mi></msup><mo>+</mo><mn>7,391</mn><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">e^L / (e^L + 7{,}391)</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1.0913em;vertical-align:-0.25em;"></span><span class="mord"><span class="mord mathnormal">e</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8413em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">L</span></span></span></span></span></span></span></span><span class="mord">/</span><span class="mopen">(</span><span class="mord"><span class="mord mathnormal">e</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8413em;"><span style="top:-3.063em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">L</span></span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">+</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">7</span><span class="mord"><span class="mpunct">,</span></span><span class="mord">391</span><span class="mclose">)</span></span></span></span> showing why unscaled QK-Norm caps a single matching patch at 28.7%.</figcaption>
</figure>
</div>

### Bias-Free RoPE, QK-Clip, and the Unseen τ = 0 Boundary

<p>
  Two other stabilization lessons turned out to be just as practical:
</p>

<ul>
  <li><strong>Bias-free QKV with RoPE prevents routine blowups, and QK-Clip works as a clean seatbelt.</strong> Switching to bias-free QKV projections with rotary embeddings (RoPE<a class="cite-ref" href="#ref-9">[9]</a>) plus <strong>QK-Clip</strong> — a threshold-based weight rescaling method used at scale in Kimi K2<a class="cite-ref" href="#ref-10">[10]</a> — kept attention logits safely below the 1,200 ceiling on both our 130M models and the 215M demo model (0 clips triggered over their full runs)<a class="fn-ref" href="#fn-3">[3]</a>.</li>
  <li><strong>Watch the <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">\tau = 0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span> boundary under logit-normal flow schedules.</strong> When implementing flow matching<a class="cite-ref" href="#ref-11">[11]</a> from scratch with SD3-style logit-normal noise sampling<a class="cite-ref" href="#ref-5">[5]</a>, training concentrates near the middle of the noise schedule and leaves almost zero samples near pure noise (<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">\tau = 0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span>). Starting Euler inference at exact <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">\tau = 0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span> then forces extrapolation at an unseen boundary, causing dark dungeon rooms to flash bright white on frame 1. Flooring the time-conditioning input slightly above zero (<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>≥</mo><mn>0.01</mn></mrow><annotation encoding="application/x-tex">\tau \ge 0.01</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7719em;vertical-align:-0.136em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≥</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.01</span></span></span></span>) fixes the flash immediately without retraining.</li>
</ul>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/fig_tau_flash.png" alt="Dark room comparing exact tau=0 start versus floored tau >= 0.01 using the same frozen checkpoint" />
  <figcaption><strong>The unseen <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">\tau = 0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span> boundary flash:</strong> starting Euler sampling at exact <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">\tau = 0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span> blew out dark rooms on the first generated step (top row); flooring the time input slightly above zero restored Link and the room immediately using the exact same weights (bottom row).</figcaption>
</figure>
</div>

<div class="fw">
<div class="summary-box" id="stab-summary">
  <div class="summary-box-title">Summary</div>
  <ul>
    <li>If you use QK-Norm on long video sequences, make sure the learnable scale <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow><annotation encoding="application/x-tex">\gamma</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal" style="margin-right:0.0556em;">γ</span></span></span></span> is enabled (otherwise <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>≤</mo><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt></mrow><annotation encoding="application/x-tex">L \le \sqrt{d_h}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.8193em;vertical-align:-0.136em;"></span><span class="mord mathnormal">L</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≤</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.04em;vertical-align:-0.1828em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span></span></span></span> blurs copying).</li>
    <li>Bias-free QKV + RoPE removes routine logit blowups; QK-Clip adds a zero-overhead safety net.</li>
    <li>Under logit-normal flow schedules, avoid querying exact <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>τ</mi><mo>=</mo><mn>0</mn></mrow><annotation encoding="application/x-tex">\tau = 0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.4306em;"></span><span class="mord mathnormal" style="margin-right:0.1132em;">τ</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0</span></span></span></span> at inference time.</li>
  </ul>
</div>
</div>

## 3. Flat vs. Axial Attention: The Speed–Sharpness Tradeoff

### Intuition

<p>
  Across a 33-frame window at 128x112 with 8x8 patches, the model sees <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mn>33</mn><mo>×</mo><mn>224</mn><mo>=</mo><mn>7,392</mn></mrow><annotation encoding="application/x-tex">33 \times 224 = 7{,}392</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.7278em;vertical-align:-0.0833em;"></span><span class="mord">33</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">×</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">224</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.8389em;vertical-align:-0.1944em;"></span><span class="mord">7</span><span class="mord"><span class="mpunct">,</span></span><span class="mord">392</span></span></span></span> visual tokens. Running full joint self-attention across every space-time pair (<strong>Flat</strong>) scales quadratically in all 7,392 tokens. A popular way to save compute in video transformers is <strong>Axial</strong> (divided space-time) attention<a class="cite-ref" href="#ref-12">[12]</a>: each block splits attention into a same-frame spatial pass (224 keys) followed by a same-position temporal pass across frames (33 keys).
</p>

<p>
  When I compared both architectures cleanly at the exact same 130M parameter budget (matched per-frame conditioning, fast attention kernels, and exact context KV caching), the engineering tradeoff became crisp: Axial trains about <strong>1.4x faster</strong>, runs <strong>2.3x–3x faster</strong> at cached inference, and uses <strong>half the KV cache</strong> (252 vs. 504 MB), at roughly the same training memory.
</p>

<p>
  So why did equal-size Flat still produce noticeably sharper moving sprites and cleaner loop returns across 12 held-out scenes? Looking at what a single pass can actually reach makes the intuition clear right away:
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/illus_02_two_paths.svg" alt="Unified conceptual comparison of Flat Joint Attention versus Axial Factorized Attention on the same 3-frame video strip" />
  <figcaption><strong>Flat Joint vs. Axial Factorized attention on the same 3-frame strip:</strong> orange = query patch on frame <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow><annotation encoding="application/x-tex">t</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6151em;"></span><span class="mord mathnormal">t</span></span></span></span>, blue = reachable keys in 1 pass, gray = masked. Flat reads Link's shifted tile on frame <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>−</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">t-1</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6984em;vertical-align:-0.0833em;"></span><span class="mord mathnormal">t</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">1</span></span></span></span> directly in one hop; Axial splits space (Pass A) and time (Pass B), masking shifted past tiles in a single temporal hop.</figcaption>
</figure>
</div>

### Mechanism & Measured Softmax Attention Maps

<p>
  Let's look directly at the attention formula. For a query patch at frame <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow><annotation encoding="application/x-tex">t</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6151em;"></span><span class="mord mathnormal">t</span></span></span></span> and spatial grid coordinate <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>h</mi><mo separator="true">,</mo><mi>w</mi><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">(h, w)</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mopen">(</span><span class="mord mathnormal">h</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="mclose">)</span></span></span></span>:
</p>

<div class="fw">
<div class="equation-block">
  <span class="katex-display"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mtext>Flat: </mtext><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">n</mi></mrow><mtext>joint</mtext></msub><mo stretchy="false">(</mo><mi>t</mi><mo separator="true">,</mo><mi>h</mi><mo separator="true">,</mo><mi>w</mi><mo stretchy="false">)</mo><mtext> attends over </mtext><mo stretchy="false">{</mo><mo stretchy="false">(</mo><msup><mi>t</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo separator="true">,</mo><msup><mi>h</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo separator="true">,</mo><msup><mi>w</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo stretchy="false">)</mo><mo>:</mo><msup><mi>t</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo>≤</mo><mi>t</mi><mo stretchy="false">}</mo><mspace width="1em"/><mo stretchy="false">(</mo><mn>7,392</mn><mtext> keys</mtext><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">\text{Flat: } \mathrm{Attn}_{\text{joint}}(t, h, w) \text{ attends over } \{(t&#x27;, h&#x27;, w&#x27;) : t&#x27; \le t\} \quad (7{,}392 \text{ keys})</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1.088em;vertical-align:-0.2861em;"></span><span class="mord text"><span class="mord">Flat: </span></span><span class="mord"><span class="mord"><span class="mord mathrm">Attn</span></span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3175em;"><span style="top:-2.55em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord text mtight"><span class="mord mtight">joint</span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.2861em;"><span></span></span></span></span></span></span><span class="mopen">(</span><span class="mord mathnormal">t</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal">h</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="mclose">)</span><span class="mord text"><span class="mord"> attends over </span></span><span class="mopen">{(</span><span class="mord"><span class="mord mathnormal">t</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord"><span class="mord mathnormal">h</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">:</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.9379em;vertical-align:-0.136em;"></span><span class="mord"><span class="mord mathnormal">t</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≤</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord mathnormal">t</span><span class="mclose">}</span><span class="mspace" style="margin-right:1em;"></span><span class="mopen">(</span><span class="mord">7</span><span class="mord"><span class="mpunct">,</span></span><span class="mord">392</span><span class="mord text"><span class="mord"> keys</span></span><span class="mclose">)</span></span></span></span></span>
  <span class="katex-display"><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML" display="block"><semantics><mrow><mtext>Axial: </mtext><munder><munder><mrow><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">n</mi></mrow><mtext>spatial</mtext></msub><mo stretchy="false">(</mo><mi>t</mi><mo separator="true">,</mo><mi>h</mi><mo separator="true">,</mo><mi>w</mi><mo stretchy="false">)</mo><mtext> over </mtext><mo stretchy="false">{</mo><mo stretchy="false">(</mo><mi>t</mi><mo separator="true">,</mo><msup><mi>h</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo separator="true">,</mo><msup><mi>w</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo stretchy="false">)</mo><mo stretchy="false">}</mo></mrow><mo stretchy="true">⏟</mo></munder><mrow><mn>224</mn><mtext> keys (same frame)</mtext></mrow></munder><mtext>  </mtext><mo>+</mo><mtext>  </mtext><munder><munder><mrow><msub><mrow><mi mathvariant="normal">A</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">t</mi><mi mathvariant="normal">n</mi></mrow><mtext>temporal</mtext></msub><mo stretchy="false">(</mo><mi>t</mi><mo separator="true">,</mo><mi>h</mi><mo separator="true">,</mo><mi>w</mi><mo stretchy="false">)</mo><mtext> over </mtext><mo stretchy="false">{</mo><mo stretchy="false">(</mo><msup><mi>t</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo separator="true">,</mo><mi>h</mi><mo separator="true">,</mo><mi>w</mi><mo stretchy="false">)</mo><mo>:</mo><msup><mi>t</mi><mo mathvariant="normal" lspace="0em" rspace="0em">′</mo></msup><mo>≤</mo><mi>t</mi><mo stretchy="false">}</mo></mrow><mo stretchy="true">⏟</mo></munder><mrow><mn>33</mn><mtext> keys (fixed coordinate)</mtext></mrow></munder></mrow><annotation encoding="application/x-tex">\text{Axial: } \underbrace{\mathrm{Attn}_{\text{spatial}}(t, h, w) \text{ over } \{(t, h&#x27;, w&#x27;)\}}_{224 \text{ keys (same frame)}} \;+\; \underbrace{\mathrm{Attn}_{\text{temporal}}(t, h, w) \text{ over } \{(t&#x27;, h, w) : t&#x27; \le t\}}_{33 \text{ keys (fixed coordinate)}}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:2.636em;vertical-align:-1.8341em;"></span><span class="mord text"><span class="mord">Axial: </span></span><span class="mspace" style="margin-right:0.1667em;"></span><span class="minner munder"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-1.3409em;"><span class="pstrut" style="height:3em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">224</span><span class="mord text mtight"><span class="mord mtight"> keys (same frame)</span></span></span></span></span><span style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="minner munder"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span class="svg-align" style="top:-2.0659em;"><span class="pstrut" style="height:3em;"></span><span class="stretchy" style="height:0.548em;min-width:1.6em;"><span class="brace-left" style="height:0.548em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="0.548em" viewBox="0 0 400000 548" preserveAspectRatio="xMinYMin slice"><path d="M0 6l6-6h17c12.688 0 19.313.3 20 1 4 4 7.313 8.3 10 13 35.313 51.3 80.813 93.8 136.5 127.5 55.688 33.7 117.188 55.8 184.5 66.5.688 0 2 .3 4 1 18.688 2.7 76 4.3 172 5h399450v120H429l-6-1c-124.688-8-235-61.7 -331-161C60.687 138.7 32.312 99.3 7 54L0 41V6z"/></svg></span><span class="brace-center" style="height:0.548em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="0.548em" viewBox="0 0 400000 548" preserveAspectRatio="xMidYMin slice"><path d="M199572 214 c100.7 8.3 195.3 44 280 108 55.3 42 101.7 93 139 153l9 14c2.7-4 5.7-8.7 9-14 53.3-86.7 123.7-153 211-199 66.7-36 137.3-56.3 212-62h199568v120H200432c-178.3 11.7-311.7 78.3-403 201-6 8-9.7 12-11 12-.7.7-6.7 1-18 1s-17.3-.3-18-1c-1.3 0 -5-4-11-12-44.7-59.3-101.3-106.3-170-141s-145.3-54.3-229-60H0V214z"/></svg></span><span class="brace-right" style="height:0.548em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="0.548em" viewBox="0 0 400000 548" preserveAspectRatio="xMaxYMin slice"><path d="M399994 0l6 6v35l-6 11c-56 104-135.3 181.3-238 232-57.3 28.7-117 45-179 50H-300V214h399897c43.3-7 81-15 113-26 100.7-33 179.7-91 237 -174 2.7-5 6-9 10-13 .7-1 7.3-1 20-1h17z"/></svg></span></span></span><span style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord"><span class="mord mathrm">Attn</span></span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord text mtight"><span class="mord mtight">spatial</span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.2861em;"><span></span></span></span></span></span></span><span class="mopen">(</span><span class="mord mathnormal">t</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal">h</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="mclose">)</span><span class="mord text"><span class="mord"> over </span></span><span class="mopen">{(</span><span class="mord mathnormal">t</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord"><span class="mord mathnormal">h</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mclose">)}</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.9341em;"><span></span></span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:1.8341em;"><span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">+</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:2.636em;vertical-align:-1.8341em;"></span><span class="minner munder"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-1.3409em;"><span class="pstrut" style="height:3em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">33</span><span class="mord text mtight"><span class="mord mtight"> keys (fixed coordinate)</span></span></span></span></span><span style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="minner munder"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span class="svg-align" style="top:-2.0659em;"><span class="pstrut" style="height:3em;"></span><span class="stretchy" style="height:0.548em;min-width:1.6em;"><span class="brace-left" style="height:0.548em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="0.548em" viewBox="0 0 400000 548" preserveAspectRatio="xMinYMin slice"><path d="M0 6l6-6h17c12.688 0 19.313.3 20 1 4 4 7.313 8.3 10 13 35.313 51.3 80.813 93.8 136.5 127.5 55.688 33.7 117.188 55.8 184.5 66.5.688 0 2 .3 4 1 18.688 2.7 76 4.3 172 5h399450v120H429l-6-1c-124.688-8-235-61.7 -331-161C60.687 138.7 32.312 99.3 7 54L0 41V6z"/></svg></span><span class="brace-center" style="height:0.548em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="0.548em" viewBox="0 0 400000 548" preserveAspectRatio="xMidYMin slice"><path d="M199572 214 c100.7 8.3 195.3 44 280 108 55.3 42 101.7 93 139 153l9 14c2.7-4 5.7-8.7 9-14 53.3-86.7 123.7-153 211-199 66.7-36 137.3-56.3 212-62h199568v120H200432c-178.3 11.7-311.7 78.3-403 201-6 8-9.7 12-11 12-.7.7-6.7 1-18 1s-17.3-.3-18-1c-1.3 0 -5-4-11-12-44.7-59.3-101.3-106.3-170-141s-145.3-54.3-229-60H0V214z"/></svg></span><span class="brace-right" style="height:0.548em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="0.548em" viewBox="0 0 400000 548" preserveAspectRatio="xMaxYMin slice"><path d="M399994 0l6 6v35l-6 11c-56 104-135.3 181.3-238 232-57.3 28.7-117 45-179 50H-300V214h399897c43.3-7 81-15 113-26 100.7-33 179.7-91 237 -174 2.7-5 6-9 10-13 .7-1 7.3-1 20-1h17z"/></svg></span></span></span><span style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord"><span class="mord"><span class="mord"><span class="mord mathrm">Attn</span></span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord text mtight"><span class="mord mtight">temporal</span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.2861em;"><span></span></span></span></span></span></span><span class="mopen">(</span><span class="mord mathnormal">t</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal">h</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="mclose">)</span><span class="mord text"><span class="mord"> over </span></span><span class="mopen">{(</span><span class="mord"><span class="mord mathnormal">t</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal">h</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="mclose">)</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">:</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mord"><span class="mord mathnormal">t</span><span class="msupsub"><span class="vlist-t"><span class="vlist-r"><span class="vlist" style="height:0.8019em;"><span style="top:-3.113em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight"><span class="mord mtight">′</span></span></span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≤</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mord mathnormal">t</span><span class="mclose">}</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.9341em;"><span></span></span></span></span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:1.8341em;"><span></span></span></span></span></span></span></span></span></span>
</div>
</div>

<p>
  Inspecting the real post-RoPE softmax attention maps from both 130M checkpoints on the exact same frames (<a class="fig-ref" href="#fig3">Figure 2</a>) shows that the visual difference follows straight out of those two equations. When Link moves, Flat routes over <strong>70% of its previous-frame attention outside the exact same patch</strong> (and up to 81% on individual walking heads onto the 8 surrounding tiles). Axial's temporal pass cannot do that in one hop: by construction, 100% of its temporal attention stays locked to the exact same coordinate <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mo stretchy="false">(</mo><mi>h</mi><mo separator="true">,</mo><mi>w</mi><mo stretchy="false">)</mo></mrow><annotation encoding="application/x-tex">(h, w)</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mopen">(</span><span class="mord mathnormal">h</span><span class="mpunct">,</span><span class="mspace" style="margin-right:0.1667em;"></span><span class="mord mathnormal" style="margin-right:0.0269em;">w</span><span class="mclose">)</span></span></span></span>.
</p>

<div class="fw">
<div class="card" id="fig3">
  <div class="card-title">
    <span>Interactive Figure 2 · Where Attention Actually Looks (Flat vs. Axial)</span>
    <span style="font-weight:400;text-transform:none;">Same 130M size · Measured softmax attention maps</span>
  </div>
  <div class="tabs" id="fig3ModeTabs">
    <button class="tab-btn active" data-f3mode="learned">Measured Attention Maps (Side by Side)</button>
    <button class="tab-btn" data-f3mode="geom">Click-a-Patch 1-Hop Reach (Flat vs. Axial)</button>
  </div>
  <div id="fig3LearnedPane">
    <div class="fig-takeaway">
      <strong>What this figure shows:</strong> When Link moves from frame t-1 to frame t, <strong>Flat</strong> looks sideways across frame t-1 to where Link just came from (bright magenta inside the yellow ring). <strong>Axial's temporal pass</strong> stays 100% locked on the single cyan tile — switch Axial's Axis dropdown to <strong>Spatial</strong> to see that Axial only mixes sideways within frame t.
    </div>
    <div class="ctrl-row" id="attnSceneTabs">
      <span class="ctrl-label">Scene:</span>
      <button class="tab-btn active" data-scene="118_web_palace">Palace Grounds (Active Walk)</button>
      <button class="tab-btn" data-scene="006_emulator">Emulator Clearing</button>
    </div>
    <div class="ctrl-row">
      <span class="ctrl-label">Query:</span>
      <button class="tab-btn active" id="qBtnLink" data-qkind="link">Link's Patch</button>
      <button class="tab-btn" id="qBtnBg" data-qkind="background">Background Tile</button>
      <span class="ctrl-label" style="margin-left:10px;min-width:auto;">Flat View:</span>
      <button class="tab-btn active" data-flatview="c1_head">Walking Head (L5)</button>
      <button class="tab-btn" data-flatview="c1_mean">All-Layer Mean</button>
    </div>
    <div class="attn-compare-grid">
      <div class="attn-col">
        <div class="attn-col-head">
          <span style="color:var(--global-accent-blue);">Flat (130M) · Frame t-1</span>
          <span id="flatBadgeStat" style="font-family:var(--mono);font-size:11px;color:#b8146b;flex-shrink:0;">—</span>
        </div>
        <div class="attn-img-wrap">
          <img id="attnImgFlat" src="/assets/framewam/media/attn_ctx_118_web_palace.png" alt="Flat model softmax attention map on frame t-1" />
          <div class="attn-grid-overlay" id="attnGridFlat"></div>
          <div class="frame-badge-overlay" id="flatOverlayLbl">Flat · Layer 5 Head</div>
        </div>
        <div class="share-title">Share of frame t-1 attention (all 224 patches = 100%):</div>
        <div class="bar-meter">
          <div class="bar-seg" id="fBarSame" style="background:#00a8c6;width:10%;"></div>
          <div class="bar-seg" id="fBarNbr" style="background:#e59500;width:70%;"></div>
          <div class="bar-seg" id="fBarRest" style="background:#7a746c;width:20%;"></div>
        </div>
        <div class="share-list">
          <div class="share-row"><span><span class="legend-dot" style="background:#00a8c6;"></span>Exact same patch (1 tile)</span><strong id="fSame">—</strong></div>
          <div class="share-row"><span><span class="legend-dot" style="background:#e59500;"></span>8 surrounding patches (3x3 ring)</span><strong id="fNbr">—</strong></div>
          <div class="share-row"><span><span class="legend-dot" style="background:#7a746c;"></span>Other 215 patches on frame</span><strong id="fRest">—</strong></div>
        </div>
      </div>
      <div class="attn-col">
        <div class="attn-col-head">
          <span style="color:var(--global-theme-dark);">Axial (130M)</span>
          <label style="display:inline-flex;align-items:center;gap:5px;font-size:11.5px;font-weight:500;color:var(--global-text-muted);">
            <span>Axis:</span>
            <select id="axialAxisSelect" class="ctrl-select" aria-label="Choose Axial attention axis">
              <option value="temp" selected>Temporal (frame t-1)</option>
              <option value="spat">Spatial (same frame t)</option>
            </select>
          </label>
        </div>
        <div class="attn-img-wrap">
          <img id="attnImgAxial" src="/assets/framewam/media/attn_ctx_118_web_palace.png" alt="Axial model softmax attention map" />
          <div class="attn-grid-overlay" id="attnGridAxial"></div>
          <div class="frame-badge-overlay" id="axialOverlayLbl">Axial · Temporal (locked 1x1)</div>
        </div>
        <div class="share-title" id="axialShareTitle">Share of frame t-1 temporal attention (100%):</div>
        <div class="bar-meter">
          <div class="bar-seg" id="aBarSame" style="background:#00a8c6;width:100%;"></div>
          <div class="bar-seg" id="aBarNbr" style="background:#e59500;width:0%;"></div>
          <div class="bar-seg" id="aBarRest" style="background:#7a746c;width:0%;"></div>
        </div>
        <div class="share-list">
          <div class="share-row"><span><span class="legend-dot" style="background:#00a8c6;"></span>Exact same patch (1 tile)</span><strong id="aSame">100.0%</strong></div>
          <div class="share-row"><span><span class="legend-dot" style="background:#e59500;"></span>8 surrounding patches (3x3 ring)</span><strong id="aNbr">0.0%</strong></div>
          <div class="share-row"><span><span class="legend-dot" style="background:#7a746c;"></span>Other 215 patches on frame</span><strong id="aRest">0.0%</strong></div>
        </div>
      </div>
    </div>
    <div style="font-size:11.5px;color:var(--global-caption);font-family:var(--mono);margin-top:10px;display:flex;gap:14px;flex-wrap:wrap;">
      <span><span class="legend-dot" style="background:transparent;border:2px solid #00b8d4;"></span>Query patch on frame t</span>
      <span><span class="legend-dot" style="background:#e81486;"></span>Softmax attention probability (not model weights)</span>
      <span><span class="legend-dot" style="background:transparent;border:2px solid #e5a800;"></span>8 surrounding patches (3x3 ring)</span>
    </div>
    <p id="attnCompareSummary" style="margin:10px 0 0;font-size:13.5px;color:var(--global-text-muted);line-height:1.55;"></p>
  </div>
  <div id="fig3GeomPane" style="display:none;">
    <div class="tabs" id="rfTabs">
      <button class="tab-btn active" data-layout="axial">Axial (1x1 Temporal)</button>
      <button class="tab-btn" data-layout="flat">Flat (Full 14x16 Temporal)</button>
    </div>
    <p id="rfDesc" style="font-size:14px;color:var(--global-text-muted);margin-bottom:10px;"></p>
    <div class="rf-grids">
      <div class="rf-frame-box">
        <div class="rf-frame-label">
          <span><strong>Frame t-1</strong> (past)</span>
          <span style="font-weight:600;">□ Link was 1 patch left</span>
        </div>
        <div class="patch-grid" id="gridTm1"></div>
      </div>
      <div class="rf-frame-box">
        <div class="rf-frame-label">
          <span><strong>Frame t</strong> (click any patch)</span>
          <span style="color:#d95d2b;font-weight:600;">■ Selected query</span>
        </div>
        <div class="patch-grid" id="gridT0"></div>
      </div>
    </div>
    <div class="rf-stats">
      <div class="stat-box"><div class="stat-k">Past Patches Visible</div><div class="stat-v" id="stKeys">—</div></div>
      <div class="stat-box"><div class="stat-k">Attention Pairs / Layer</div><div class="stat-v" id="stEntries">—</div></div>
      <div class="stat-box"><div class="stat-k">Sees Shifted Link?</div><div class="stat-v" id="stLink">—</div></div>
      <div class="stat-box"><div class="stat-k">Cached Step Time</div><div class="stat-v" id="stCache">—</div></div>
    </div>
    <p class="card-caption"><strong>How to read this:</strong> Click any patch on frame t (right) to move the orange query tile. <strong>Attention Pairs / Layer</strong> counts query-key pairs across the 33-frame window; <strong>Cached Step Time</strong> is measured per generated frame on one A100 (64 Euler steps, CFG 3).</p>
  </div>
</div>
</div>

<p>
  Three practical behaviors follow directly from that factorization:
</p>

<ol>
  <li><strong>Causal masks prevent Axial from pre-shifting features.</strong> When pressing Right moves Link sideways, Flat reads his previous tile in one hop across every layer while already knowing the new action (<a class="fig-ref" href="#fig3">Figure 2</a>). In Axial, frame <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi><mo>−</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">t-1</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6984em;vertical-align:-0.0833em;"></span><span class="mord mathnormal">t</span><span class="mspace" style="margin-right:0.2222em;"></span><span class="mbin">−</span><span class="mspace" style="margin-right:0.2222em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">1</span></span></span></span> is causally masked from frame <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>t</mi></mrow><annotation encoding="application/x-tex">t</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.6151em;"></span><span class="mord mathnormal">t</span></span></span></span>'s action, so it cannot pre-shift Link ahead of time — shifted pixels must travel straight up in time at their old coordinate and wait for the next block's spatial layer to move them sideways.</li>
  <li><strong>Flat damps classifier-free guidance overshoot.</strong> Under strong CFG 3<a class="cite-ref" href="#ref-13">[13]</a>, Flat's larger 7,392-key denominator keeps motion calmer and cuts loop-return drift. Axial's tiny 33-key temporal softmax reacts more aggressively to action conditioning — responsive on clean data, yet more prone to visual jumps when web action labels are noisy (cleaning up the action semantics removed those jumps on Axial).</li>
  <li><strong>Axial's speed budget buys depth.</strong> Reinvesting Axial's compute savings into depth — growing from 6 to 10 blocks (<em>Deeper Axial, 215M</em>) — adds more spatial-temporal relay hops, boosting directional steering from 21/48 to 30/48 hits across 12 held-out scenes while still running faster than cached 130M Flat (1.13 s vs. 1.56 s per frame at CFG 3).</li>
</ol>

<div class="fw">
<div class="card">
  <div class="card-title">
    <span>Synchronized 32-Step Square Walk (Right → Down → Left → Up)</span>
    <span style="font-weight:400;text-transform:none;">Same Frame 0 across three models</span>
  </div>
  <div class="tabs" id="exp3SceneTabs">
    <button class="tab-btn active" data-e3slug="006_emulator">Emulator Clearing</button>
    <button class="tab-btn" data-e3slug="118_palace">Palace Grounds</button>
    <button class="tab-btn" data-e3slug="temple_court">Temple Court (Held-Out Web)</button>
  </div>
  <figure style="margin:0 0 12px;">
    <video id="exp3Video" controls playsinline muted loop preload="metadata" poster="/assets/framewam/media/sidebyside_4way_006_emulator_cfg3_poster.png">
      <source id="exp3SrcWebm" src="/assets/framewam/media/sidebyside_4way_006_emulator_cfg3.webm" type="video/webm" />
      <source id="exp3SrcMp4" src="/assets/framewam/media/sidebyside_4way_006_emulator_cfg3.mp4" type="video/mp4" />
    </video>
    <figcaption>
      <strong>Identical starting frame and 32-step square walk:</strong> compare <strong>Flat (130M, 90k steps)</strong>, <strong>Axial (130M, 90k steps)</strong>, and <strong>Axial (215M, 150k steps)</strong> side by side.
    </figcaption>
  </figure>
  <details style="margin:0;">
    <summary>View 3-row frame-by-frame contact sheet (steps 0, 8, 16, 24, 32)</summary>
    <div class="details-body" style="padding:10px;">
      <img id="exp3SheetImg" src="/assets/framewam/media/contact_4row_006_emulator_cfg3.png" alt="3-row contact sheet for 32-step square walk" style="width:100%;height:auto;border-radius:6px;border:1px solid var(--global-border);display:block;" />
    </div>
  </details>
</div>
</div>

<div class="fw">
<div class="summary-box" id="attn-summary">
  <div class="summary-box-title">Summary</div>
  <ul>
    <li>At equal parameter count, Flat wins on 1-step sprite sharpness and calmer CFG because shifted motion is a 1-hop read.</li>
    <li>At equal compute or latency budget, Axial wins: cutting attention pairs ~30x lets you scale depth (215M Axial) to steer better than 130M Axial while still running faster than 130M Flat.</li>
  </ul>
</div>
</div>

## 4. Making Inference 12x Faster Without Breaking Rollouts

### Intuition

<p>
  So far, most of this post has focused on things that broke. Yet one of the nicest surprises in FrameWAM was how lightweight and fast a pixel world model can become once you respect how it computes.
</p>

<p>
  Most recent World Action Model papers make interactive video modeling look like a billion-parameter, multi-hundred-GPU project. In practice, our 130M raw-pixel models only needed about <strong>14 to 18 GB of VRAM per GPU</strong> during training — small enough to fit on a single 24 GB consumer GPU with gradient accumulation — and a full Axial run finished in roughly <strong>8 hours on 8xA100</strong>.
</p>

<p>
  Even so, naive inference started out painfully slow. Generating one 64-step frame with our 130M Axial model initially took <strong>5.6 seconds</strong>, nowhere near interactive play. The reason was obvious once we profiled it: on every single denoising step for frame t, the transformer was re-encoding all 32 past context frames from scratch, even though those 32 past frames never change while denoising frame t.
</p>

### Mechanism: Exact Context Caching, Recursive Checks, and the Context Wall

<p>
  Because those 32 past frames stay fixed across every denoising step of the current frame, we can encode their keys and values <strong>once</strong> and reuse them across all remaining steps. Pairing that exact context KV cache with torch.compile cut 64-step generation (without guidance) from <strong>5.6 seconds down to 0.45 seconds (12x faster)</strong> on one A100 — and down to about <strong>0.13 seconds (~8 FPS)</strong> at 8 steps — while using <strong>under 2 GB of VRAM</strong>. The same caching trick speeds up equal-size Flat attention by roughly the same 12x factor.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/site/fig_inference_speedup.svg" alt="Two-panel inference chart showing the exact KV cache speedup from 8 to 64 steps (up to 12x) and the 86 ms fixed context prepass wall from 8 down to 1 step" />
  <figcaption><strong>Context KV caching and the next bottleneck:</strong> (A) Encoding the 32 past frames once, plus torch.compile, cuts 64-step 130M Axial latency 12x (5.6 s → 0.45 s) in under 2 GB of VRAM. (B) Even as solver steps drop from 8 down to 1, a fixed ~86 ms context prepass caps speed near 10 FPS.</figcaption>
</figure>
</div>

<p>
  Getting that speedup to stay accurate taught a surprisingly useful lesson: <strong>single-frame checks are not enough for autoregressive world models.</strong> Because every generated frame feeds right back into the 32-frame history, tiny numerical errors compound over time. Checking optimizations over 32-step recursive rollouts caught two tempting shortcuts that looked fine on frame one yet quietly broke longer rollouts:
</p>

<ul>
  <li><strong>Low-precision caching drifted over time.</strong> Running the cached model in BF16 looked normal on single-frame previews, yet accumulated noticeable drift over 32 autoregressive steps. Compiled FP32 stayed faithful to full recomputation across long rollouts while keeping the full 12x speedup.</li>
  <li><strong>Batching CFG drifted; overlapping two streams stayed exact.</strong> Classifier-free guidance<a class="cite-ref" href="#ref-13">[13]</a> runs two passes per step (one conditioned on the action, one unconditional). Packing both into a single batch-2 call changed matrix-multiplication rounding slightly — enough to drift over 32 steps. Running the two single-item passes in parallel on <strong>two CUDA streams</strong> was actually faster (~1.2x speedup for CFG 3) while keeping long rollouts <strong>bit-identical</strong> to running them one after another.</li>
</ul>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/site/fig_recursive_verification.svg" alt="Two-panel systems chart showing 32-step autoregressive drift gate across FP32, BF16, Batch-2 CFG, and Dual-Stream CFG, plus 64-to-8 distillation adapter placement" />
  <figcaption><strong>Recursive verification and adapter placement:</strong> (A) Testing over 32 recursive steps catches drift in cached BF16 and batch-2 CFG while qualifying compiled FP32 and bit-identical dual-stream CFG. (B) In 64→8 distillation, placing small adapters inside the target-frame blocks cuts rollout error by about a third, whereas an output-only adapter makes rollouts worse.</figcaption>
</figure>
</div>

<p>
  With caching solved, we also tested distilling 64 denoising steps down to 8. Full-model distillation failed, and attaching an adapter only at the output repeated our Section 1 lesson: 1-step loss improved slightly while multi-step rollouts got worse. Putting a handful of tiny residual adapters inside the <strong>target-frame blocks</strong> (while keeping the 32-frame context prepass frozen) worked much better, cutting 8-step rollout error by about a third and reaching roughly <strong>6 FPS</strong> with guidance on — a promising step toward real time, though still short of matching full 64-step quality.
</p>

<p>
  Timing the model all the way down from 8 steps to 1 also revealed the next real wall. Re-encoding the 32-frame context window already takes <strong>~86 ms</strong> on every new frame. That means even a 1-step solver tops out around <strong>10 FPS</strong>; pushing past it requires carrying context keys and values <em>across</em> consecutive frames rather than just shrinking the number of denoising steps.
</p>

<p>
  Finally, for display clarity, we trained a small separate 3-frame regression U-Net to upscale generated 128x112 frames 2x to 256x224. Plain regression beat flow-matching upscalers on temporal steadiness (no frame-to-frame popping), and hue augmentation stopped it from repainting Link's green tunic blue. Keeping it strictly <strong>outside</strong> the autoregressive loop lets it sharpen what humans see without feeding invented details back into the world model's state.
</p>

<div class="fw">
<div class="summary-box" id="inf-summary">
  <div class="summary-box-title">Summary</div>
  <ul>
    <li><strong>Exact within-frame KV caching + torch.compile</strong> speeds up inference <strong>12x</strong> (5.6 s → 0.45 s at 64 steps) in <strong>under 2 GB of VRAM</strong>, while full 130M training fits in <strong>14 to 18 GB per GPU</strong> (~8 hours on 8xA100 for Axial).</li>
    <li><strong>Always verify inference optimizations recursively over multi-step rollouts:</strong> cached BF16 and batch-2 CFG silently drifted over 32 steps, whereas compiled FP32 and dual-stream parallel CFG held steady.</li>
    <li><strong>Cutting denoising steps alone hits an ~86 ms context ceiling (~10 FPS):</strong> going faster requires reusing context across consecutive frames alongside step distillation.</li>
  </ul>
</div>
</div>

## 5. Two Data Traps When Mixing Web Video and Exact Actions

<p>
  Mixing large internet gameplay video with smaller exact-action emulator logs is the standard recipe for interactive world models. Two surprisingly subtle data traps showed up in practice.
</p>

### Trap A · Cleaning the Web Crop Broke Exact-Action Transfer

<p>
  Our initial web dataset had messy zoomed crops without the top status HUD, so I rebuilt a cleaner full-screen version showing the complete SNES frame. Counterintuitively, validation loss got <em>much</em> worse: <strong>37% higher</strong> on web frames and <strong>60% higher</strong> on emulator frames.
</p>

<p>
  Measuring SNES tile width revealed why right away. Our exact-action emulator frames happened to use a zoomed center crop without the HUD (<strong>9.8 pixels per tile</strong>), and the messy web crop matched that exact scale. Switching web frames to full-screen shrank each tile to <strong>7.9 pixels (~20% smaller)</strong>. Suddenly, pressing Right once moved Link a different pixel distance in web vs. emulator frames — breaking transfer from our only exact controller source.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/fig_framing_mismatch.png" alt="Same gameplay moment comparing zoomed crop versus full-screen crop with HUD" />
  <figcaption><strong>Same gameplay moment, two crops:</strong> original zoomed crop (left, 9.8 px/tile, matching emulator scale) vs. cleaned full-screen crop with HUD (right, 7.9 px/tile, shrinking tile spacing by ~20%).</figcaption>
</figure>
</div>

### Trap B · Standing Still Is Harder Than Walking — and the 32-Frame Memory Illusion

<p>
  Because web gameplay videos have no controller logs, I pseudo-labeled them with a frozen Inverse Dynamics Model (following the VPT paradigm<a class="cite-ref" href="#ref-14">[14]</a>). It detected walking reliably, yet missed true pauses badly (only <strong>35% recall on Stay</strong>). When we added 1-second pauses into rollouts, commanding Stay more than doubled scene jumps on web frames because the model learned that "no clear arrow" still meant forward drift. On exact-label emulator scenes, Stay held Link completely steady.
</p>

<p>
  While testing round trips, I also ran into a classic sliding-window memory illusion. An early test (walk Right/Left first, then Down/Up) made it look as if the model remembered horizontal backgrounds well yet forgot vertical terrain. Flipping the order across 12 held-out scenes proved <strong>the entire gap came from 32-frame window eviction, not directional bias</strong>: whichever axis runs first (inside the 32-frame window) recovers the starting terrain cleanly, and whichever runs second at frame 48 — after Frame 0 scrolls out — drifts sharply.
</p>

<p>
  Pinning Frame 0 in slot 0 at inference time as an attention sink<a class="cite-ref" href="#ref-15">[15]</a> recovered only ~10% of the gap because RoPE<a class="cite-ref" href="#ref-9">[9]</a> had never been trained on a temporal jump from slot 0 to slot 1. Meanwhile, oversampling exact emulator clips from 17% to 25% hurt rollouts by overfitting our narrow set of emulator rooms.
</p>

<div class="fw">
<figure>
  <img class="illus-img" src="/assets/framewam/media/memory_sink_006_emulator.png" alt="Counterbalanced horizontal-first versus vertical-first memory test on emulator clearing" />
  <figcaption><strong>Flip the walk order, flip which axis forgets:</strong> horizontal first (top row) recovers the upper-right rocky ridge at frame 24 and loses both cliffs at frame 48; vertical first (bottom row) recovers the left wooden cliff at frame 24 and drifts on horizontal return at frame 48 once Frame 0 is evicted.</figcaption>
</figure>
</div>

<div class="fw">
<div class="card">
  <div class="card-title">
    <span>Emulator vs. Web Rollouts (Same 215M Model)</span>
    <span style="font-weight:400;text-transform:none;">Exact controller labels vs. inferred web labels</span>
  </div>
  <div class="grid-2" style="margin:0;">
    <figure style="margin:0;">
      <video controls playsinline muted loop preload="metadata" poster="/assets/framewam/media/rollout_006_emulator_hbs_poster.png">
        <source src="/assets/framewam/media/rollout_006_emulator_hbs.webm" type="video/webm" />
        <source src="/assets/framewam/media/rollout_006_emulator_hbs.mp4" type="video/mp4" />
      </video>
      <figcaption><strong>Emulator scene (exact labels, with Stay pauses):</strong> exact controller labels let Stay hold Link and the clearing steady. </figcaption>
    </figure>
    <figure style="margin:0;">
      <video controls playsinline muted loop preload="metadata" poster="/assets/framewam/media/rollout_151_web_hbr_poster.png">
        <source src="/assets/framewam/media/rollout_151_web_hbr.webm" type="video/webm" />
        <source src="/assets/framewam/media/rollout_151_web_hbr.mp4" type="video/mp4" />
      </video>
      <figcaption><strong>Web scene (inferred labels, round trip):</strong> mostly preserves terrain while Frame 0 stays inside the 32-frame context window. </figcaption>
    </figure>
  </div>
</div>
</div>

<div class="fw">
<div class="summary-box" id="data-summary">
  <div class="summary-box-title">Summary</div>
  <ul>
    <li>When mixing unlabeled web video with exact-action data, match spatial scale (pixels per tile / action step) across sources before anything else.</li>
    <li>Test explicit <strong>Stay</strong> pauses and counterbalance long-horizon test orders so sliding-window eviction does not masquerade as directional bias.</li>
  </ul>
</div>
</div>

## 6. Inspecting Rollout Failure Modes — and Lessons for Robotics

<p>
  Hosting a public GPU server for every concurrent reader is expensive, so I pre-rendered both 72-frame rollouts and 5-direction counterfactual branches from the exact same starting frame in one scene across our three models (<strong>Axial · 215M</strong>, <strong>Flat · 130M</strong>, and <strong>Axial · 130M</strong>). Use <a class="fig-ref" href="#fig5">Figure 3</a> below to step through where rollouts hold up versus break down — for example, in 5-Direction mode, pressing <strong>Up</strong> follows the open dirt corridor cleanly, while holding <strong>Left</strong> into the impassable cliff wall forces the 130M models to phase through the cliff and hallucinate a new room.
</p>

<div class="fw">
<span id="fig5" style="display:block;scroll-margin-top:76px;"></span>
<div class="card" id="inspectorCard">
  <div class="card-title">
    <span>Interactive Figure 3 · Rollout Failure-Mode &amp; Motion Inspector</span>
    <span style="font-weight:400;text-transform:none;">Click Arrows · Space = Play · ←/→ = Step</span>
  </div>
  <div class="tabs" id="inspModeTabs" style="margin-bottom:10px;">
    <button class="tab-btn active" data-imode="long">Long-Horizon Rollouts (72 Frames)</button>
    <button class="tab-btn" data-imode="playable">5-Direction Actions (24 Frames)</button>
  </div>
  <div id="playableControls" style="margin-bottom:10px;display:none;">
    <div class="ctrl-row" id="playGroupTabs" style="margin-bottom:4px;">
      <span class="ctrl-label">Model:</span>
      <button class="tab-btn active" data-pgroup="play_006_215m">Axial · 215M</button>
      <button class="tab-btn" data-pgroup="play_006_c1_90k">Flat · 130M</button>
      <button class="tab-btn" data-pgroup="play_006_a1_90k">Axial · 130M</button>
    </div>
  </div>
  <div class="tabs" id="scenarioTabs" style="display:flex;"></div>
  <p id="scenarioSubtitle" style="font-size:12.5px;color:var(--global-caption);margin:-2px 0 12px;font-family:var(--mono);"></p>
  <div class="inspector-stage">
    <div>
      <div class="canvas-wrap" id="stageWrap">
        <canvas class="stage-canvas" id="stageCanvas" width="128" height="112" aria-label="FrameWAM rollout frame"></canvas>
        <canvas class="overlay-canvas" id="overlayCanvas" width="512" height="448"></canvas>
        <div class="frame-badge-overlay" id="frameOverlayText">GEN #8 · RIGHT</div>
        <div class="rf-banner-overlay" id="rfBannerOverlay">
          <span id="rfBannerText">Axial 1x1: 223 outside patches dimmed</span>
          <span id="rfBannerPct" style="color:#00e5ff;font-weight:700;">—</span>
        </div>
      </div>
      <div class="scrubber-bar">
        <button type="button" class="ctrl-btn primary" id="btnPlay">▶ Play</button>
        <button type="button" class="ctrl-btn" id="btnPrev">←</button>
        <input type="range" id="frameSlider" min="0" max="72" value="8" />
        <button type="button" class="ctrl-btn" id="btnNext">→</button>
      </div>
      <div class="action-strip" id="actionStrip" title="Command timeline from Frame 0 to end"></div>
      <div class="action-legend">
        <span><span class="legend-dot" style="background:#d95d2b;"></span>Right</span>
        <span><span class="legend-dot" style="background:#2563a6;"></span>Left</span>
        <span><span class="legend-dot" style="background:#1f7a53;"></span>Up</span>
        <span><span class="legend-dot" style="background:#6b46c1;"></span>Down</span>
        <span><span class="legend-dot" style="background:#9c968a;"></span>Stay / Start</span>
      </div>
    </div>
    <div class="dpad-panel">
      <div id="dpadHeaderLabel" style="font-size:11px;font-family:var(--mono);color:var(--global-theme-dark);font-weight:700;text-align:center;margin-bottom:4px;">COMMANDED INPUT</div>
      <div class="dpad">
        <div class="dkey empty"></div>
        <button type="button" class="dkey clickable" id="dkUp" data-dir="up" title="Walk Up (W)">↑</button>
        <div class="dkey empty"></div>
        <button type="button" class="dkey clickable" id="dkLeft" data-dir="left" title="Walk Left (A)">←</button>
        <button type="button" class="dkey stay clickable" id="dkStay" data-dir="stay" title="Stay still (S)">●</button>
        <button type="button" class="dkey clickable" id="dkRight" data-dir="right" title="Walk Right (D)">→</button>
        <div class="dkey empty"></div>
        <button type="button" class="dkey clickable" id="dkDown" data-dir="down" title="Walk Down (X)">↓</button>
        <div class="dkey empty"></div>
      </div>
      <div class="telem-row"><span>Frame</span><strong id="tFrame">8 / 72</strong></div>
      <div class="telem-row"><span>Command</span><strong id="tAction">RIGHT</strong></div>
      <div class="telem-row"><span>Frame Motion</span><strong id="tDelta">0.0 / 255</strong></div>
      <div class="telem-row"><span>Drift vs. Start</span><strong id="tStart">0.0 / 255</strong></div>
      <div class="telem-row"><span>Cached Step</span><strong id="tGen">—</strong></div>
    </div>
  </div>
  <div class="motion-box">
    <div class="ctrl-row" style="margin-bottom:8px;gap:10px;">
      <label class="switch-toggle" title="Toggle pixel-motion and 1-hop mask overlay">
        <input type="checkbox" id="toggleOverlaySwitch" checked />
        <span class="switch-track"><span class="switch-thumb"></span></span>
        <span>Motion Overlay</span>
        <span class="switch-state" id="overlayStateText">ON</span>
      </label>
      <div id="hmLayoutTabs" style="display:inline-flex;align-items:center;gap:6px;flex-wrap:wrap;">
        <span class="ctrl-label" style="min-width:auto;">1-Hop Mask:</span>
        <button type="button" class="tab-btn active" data-hmlayout="axial">Axial (1x1 tile)</button>
        <button type="button" class="tab-btn" data-hmlayout="flat">Flat (all 224 tiles)</button>
        <button type="button" class="tab-btn" id="btnAutoTrack" style="display:none;">↺ Follow Peak Motion</button>
      </div>
    </div>
    <p id="hmExplain" style="margin:0 0 10px;font-size:13px;color:var(--global-text-muted);line-height:1.5;">
      <strong>Motion Overlay</strong> highlights moving pixels in <strong>bright magenta</strong> and compares what a single temporal attention layer can see. Under <strong>Axial (1x1 tile)</strong>, the 223 patches outside the cyan tile are dimmed because 1-hop temporal attention cannot read them; switch to <strong>Flat (all 224 tiles)</strong> to lift the mask across the whole frame. Click any tile on the frame to pin the cyan square.
    </p>
    <div class="rf-stats" style="margin-top:0;">
      <div class="stat-box"><div class="stat-k">Past Patches Visible</div><div class="stat-v" id="hmVisible">1 / 224</div></div>
      <div class="stat-box"><div class="stat-k">Motion Visible (1 Hop)</div><div class="stat-v" id="hmCapture" style="color:var(--global-theme-dark);">—</div></div>
      <div class="stat-box"><div class="stat-k">Motion Outside View</div><div class="stat-v" id="hmBlind" style="color:var(--global-accent-warm);">—</div></div>
      <div class="stat-box"><div class="stat-k">Tile <span id="selPatchCoord">(7, 8)</span> Change</div><div class="stat-v" id="hmPatchVal">—</div></div>
    </div>
    <p class="card-caption"><strong>How to read these metrics:</strong> <strong>Past Patches Visible</strong> counts how many of the 224 patches on frame t-1 one temporal layer can read directly (1 for Axial, 224 for Flat). <strong>Motion Visible / Outside View</strong> splits total frame-to-frame pixel change between tiles inside vs. outside that 1-hop view. <strong>Tile Change</strong>, <strong>Frame Motion</strong>, and <strong>Drift vs. Start</strong> measure average absolute RGB change per pixel on the 0-255 color scale.</p>
  </div>
</div>
</div>

### What Zelda Taught Me About Robotics World Action Models

<p>
  FrameWAM predicts future frames from actions; robotics WAMs flip the emphasis and predict robot action chunks alongside future visual states. Different goals, yet three lessons carry over to robotics WAMs:
</p>

<ol>
  <li><strong>Offline accuracy does not guarantee closed-loop control — especially on small task-critical objects.</strong> Whether it is a small character sprite blurred by a video VAE in Zelda or a robot gripper missing a narrow handle, global reconstruction loss hides fine detail loss, and offline forecast metrics can improve while closed-loop performance drops. Build a visual or behavioral check early, and always test on multi-step closed-loop rollouts.</li>
  <li><strong>Attention design quietly decides what a model can copy, control, and generalize.</strong> In FrameWAM, small attention choices — biased QKV projections, a missing normalization scale, or whether shifted motion is reachable in one hop — decided whether runs stayed stable and sprites stayed sharp. Robotics models face the same sensitivity across modalities rather than just space and time: how an action head reads video representations strongly shapes generalization even when the visual features look equally good (WAMU<a class="cite-ref" href="#ref-16">[16]</a>), dense camera tokens tend to overshadow language instructions unless image and text conditions are injected in alternating layers (RDT-1B<a class="cite-ref" href="#ref-17">[17]</a>), and structured attention masks decide which of vision, language, state, future frames, and action chunks can read which (<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>π</mi><mn>0</mn></msub></mrow><annotation encoding="application/x-tex">\pi_0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">π</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">0</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span><a class="cite-ref" href="#ref-18">[18]</a>, Next-WAM<a class="cite-ref" href="#ref-19">[19]</a>).</li>
  <li><strong>Data alignment and conditioning choices matter as much as backbone architecture.</strong> Matching spatial scale across data sources and preserving clean Stay/null action semantics both moved closed-loop quality.</li>
</ol>

<p><strong>Acknowledgements:</strong> Thanks to Marcos (@mdvillagra24) for collecting the gameplay data, and to Bagel Labs (@bageldotcom) for the resources and freedom to run these experiments!</p>

## Footnotes

<div class="fw">
<ol class="footnotes-list">
  <li id="fn-1">Because FrameWAM operates on small 2D pixel grids (128x112) and discrete SNES actions, exact speed ratios and optimal spatial-temporal patch sizes will differ on high-resolution 3D robotics camera streams; treat the failure mechanisms as diagnostic checks rather than universal hyperparameter recipes.</li>
  <li id="fn-2">Under unit-<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>L</mi><mn>2</mn></msub></mrow><annotation encoding="application/x-tex">L_2</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.8333em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal">L</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span> normalization (<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∥</mi><mi>q</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mo>=</mo><mi mathvariant="normal">∥</mi><mi>k</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mo>=</mo><mn>1</mn></mrow><annotation encoding="application/x-tex">\|q\|_2 = \|k\|_2 = 1</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0359em;">q</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">1</span></span></span></span>), the scaled logit is even tighter (<span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>≤</mo><mn>1</mn><mi mathvariant="normal">/</mi><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt><mo>=</mo><mn>0.125</mn></mrow><annotation encoding="application/x-tex">L \le 1/\sqrt{d_h} = 0.125</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.8193em;vertical-align:-0.136em;"></span><span class="mord mathnormal">L</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≤</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.1072em;vertical-align:-0.25em;"></span><span class="mord">1/</span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">0.125</span></span></span></span>). Under RMSNorm / LayerNorm without an affine scale <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>γ</mi></mrow><annotation encoding="application/x-tex">\gamma</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.625em;vertical-align:-0.1944em;"></span><span class="mord mathnormal" style="margin-right:0.0556em;">γ</span></span></span></span>, <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi mathvariant="normal">∥</mi><mi>q</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mo>=</mo><mi mathvariant="normal">∥</mi><mi>k</mi><msub><mi mathvariant="normal">∥</mi><mn>2</mn></msub><mo>=</mo><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt></mrow><annotation encoding="application/x-tex">\|q\|_2 = \|k\|_2 = \sqrt{d_h}</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0359em;">q</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1em;vertical-align:-0.25em;"></span><span class="mord">∥</span><span class="mord mathnormal" style="margin-right:0.0315em;">k</span><span class="mord"><span class="mord">∥</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">2</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.04em;vertical-align:-0.1828em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span></span></span></span>, giving the exact <span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><mi>L</mi><mo>≤</mo><msqrt><msub><mi>d</mi><mi>h</mi></msub></msqrt><mo>=</mo><mn>8</mn></mrow><annotation encoding="application/x-tex">L \le \sqrt{d_h} = 8</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.8193em;vertical-align:-0.136em;"></span><span class="mord mathnormal">L</span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">≤</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:1.04em;vertical-align:-0.1828em;"></span><span class="mord sqrt"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.8572em;"><span class="svg-align" style="top:-3em;"><span class="pstrut" style="height:3em;"></span><span class="mord" style="padding-left:0.833em;"><span class="mord"><span class="mord mathnormal">d</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3361em;"><span style="top:-2.55em;margin-left:0em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mathnormal mtight">h</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span><span style="top:-2.8172em;"><span class="pstrut" style="height:3em;"></span><span class="hide-tail" style="min-width:0.853em;height:1.08em;"><svg xmlns="http://www.w3.org/2000/svg" width="400em" height="1.08em" viewBox="0 0 400000 1080" preserveAspectRatio="xMinYMin slice"><path d="M95,702 c-2.7,0,-7.17,-2.7,-13.5,-8c-5.8,-5.3,-9.5,-10,-9.5,-14 c0,-2,0.3,-3.3,1,-4c1.3,-2.7,23.83,-20.7,67.5,-54 c44.2,-33.3,65.8,-50.3,66.5,-51c1.3,-1.3,3,-2,5,-2c4.7,0,8.7,3.3,12,10 s173,378,173,378c0.7,0,35.3,-71,104,-213c68.7,-142,137.5,-285,206.5,-429 c69,-144,104.5,-217.7,106.5,-221 l0 -0 c5.3,-9.3,12,-14,20,-14 H400000v40H845.2724 s-225.272,467,-225.272,467s-235,486,-235,486c-2.7,4.7,-9,7,-19,7 c-6,0,-10,-1,-12,-3s-194,-422,-194,-422s-65,47,-65,47z M834 80h400000v40h-400000z"/></svg></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.1828em;"><span></span></span></span></span></span><span class="mspace" style="margin-right:0.2778em;"></span><span class="mrel">=</span><span class="mspace" style="margin-right:0.2778em;"></span></span><span class="base"><span class="strut" style="height:0.6444em;"></span><span class="mord">8</span></span></span></span> ceiling plotted in Section 2.</li>
  <li id="fn-3">Across our runs, one separate 215M data-crop variant briefly crossed the 1,200 QK-Clip threshold (reaching 1,285 late in training) and was contained cleanly without loss spikes — showing why keeping QK-Clip enabled costs nothing while protecting against rare late-step drift.</li>
</ol>
</div>

## References

<div class="fw">
<ol class="refs-list">
  <li id="ref-1">Weijie Kong et al. <em>HunyuanVideo: A Systematic Framework For Large Video Generative Models.</em> <a href="https://arxiv.org/abs/2412.03603" target="_blank" rel="noopener">arXiv:2412.03603</a>, 2024.</li>
  <li id="ref-2">Eloi Alonso, Adam Jelley, Vincent Micheli, Anssi Kanervisto, Amos Storkey, Tim Pearce, and François Fleuret. <em>Diffusion for World Modeling: Visual Details Matter in Atari (DIAMOND).</em> NeurIPS 2024 (<a href="https://arxiv.org/abs/2405.12399" target="_blank" rel="noopener">arXiv:2405.12399</a>).</li>
  <li id="ref-3">Boyuan Chen, Diego Martí Monsó, Yilun Du, Max Simchowitz, Russ Tedrake, and Vincent Sitzmann. <em>Diffusion Forcing: Next-token Prediction Meets Full-Sequence Diffusion.</em> NeurIPS 2024 (<a href="https://arxiv.org/abs/2407.01392" target="_blank" rel="noopener">arXiv:2407.01392</a>).</li>
  <li id="ref-4">Alex Henry, Prudhvi Raj Dachapally, Shubham Pawar, and Yuxuan Chen. <em>Query-Key Normalization for Transformers.</em> EMNLP Findings 2020 (<a href="https://arxiv.org/abs/2010.04245" target="_blank" rel="noopener">arXiv:2010.04245</a>); and Mostafa Dehghani et al., <em>Scaling Vision Transformers to 22 Billion Parameters</em>, ICML 2023 (<a href="https://arxiv.org/abs/2302.05442" target="_blank" rel="noopener">arXiv:2302.05442</a>).</li>
  <li id="ref-5">Patrick Esser et al. <em>Scaling Rectified Flow Transformers for High-Resolution Image Synthesis (Stable Diffusion 3).</em> ICML 2024 (<a href="https://arxiv.org/abs/2403.03206" target="_blank" rel="noopener">arXiv:2403.03206</a>).</li>
  <li id="ref-6">Black Forest Labs. <em>Announcing Black Forest Labs (FLUX.1).</em> 2024 (<a href="https://blackforestlabs.ai/announcing-black-forest-labs/" target="_blank" rel="noopener">blackforestlabs.ai</a>).</li>
  <li id="ref-7">Wan Team (Alibaba Group). <em>Wan: Open and Advanced Large-Scale Video Generative Models (Wan 2.1).</em> <a href="https://arxiv.org/abs/2503.20314" target="_blank" rel="noopener">arXiv:2503.20314</a>, 2025.</li>
  <li id="ref-8">William Peebles and Saining Xie. <em>Scalable Diffusion Models with Transformers (DiT).</em> ICCV 2023 (<a href="https://arxiv.org/abs/2212.09748" target="_blank" rel="noopener">arXiv:2212.09748</a>).</li>
  <li id="ref-9">Jianlin Su, Yu Lu, Shengfeng Pan, Ahmed Murtadha, Bo Wen, and Yunfeng Liu. <em>RoFormer: Enhanced Transformer with Rotary Position Embedding.</em> <a href="https://arxiv.org/abs/2104.09864" target="_blank" rel="noopener">arXiv:2104.09864</a>, 2021.</li>
  <li id="ref-10">Kimi Team (Moonshot AI). <em>Kimi K2: Open Agentic Intelligence (MuonClip / QK-Clip).</em> <a href="https://arxiv.org/abs/2507.20534" target="_blank" rel="noopener">arXiv:2507.20534</a>, 2025.</li>
  <li id="ref-11">Yaron Lipman, Ricky T. Q. Chen, Heli Ben-Hamu, Maximilian Nickel, and Matt Le. <em>Flow Matching for Generative Modeling.</em> ICLR 2023 (<a href="https://arxiv.org/abs/2210.02747" target="_blank" rel="noopener">arXiv:2210.02747</a>).</li>
  <li id="ref-12">Jonathan Ho, Nal Kalchbrenner, Dirk Weissenborn, and Tim Salimans. <em>Axial Attention in Multidimensional Transformers.</em> <a href="https://arxiv.org/abs/1912.12180" target="_blank" rel="noopener">arXiv:1912.12180</a>, 2019; and Gedas Bertasius, Heng Wang, and Lorenzo Torresani, <em>Is Space-Time Attention All You Need for Video Understanding? (TimeSformer)</em>, ICML 2021 (<a href="https://arxiv.org/abs/2102.05095" target="_blank" rel="noopener">arXiv:2102.05095</a>).</li>
  <li id="ref-13">Jonathan Ho and Tim Salimans. <em>Classifier-Free Diffusion Guidance.</em> <a href="https://arxiv.org/abs/2207.12598" target="_blank" rel="noopener">arXiv:2207.12598</a>, 2022.</li>
  <li id="ref-14">Bowen Baker et al. <em>Video PreTraining (VPT): Learning to Act by Watching Unlabeled Online Videos.</em> NeurIPS 2022 (<a href="https://arxiv.org/abs/2206.11795" target="_blank" rel="noopener">arXiv:2206.11795</a>).</li>
  <li id="ref-15">Guangxuan Xiao, Yuandong Tian, Beidi Chen, Song Han, and Mike Lewis. <em>Efficient Streaming Language Models with Attention Sinks (StreamingLLM).</em> ICLR 2024 (<a href="https://arxiv.org/abs/2309.17453" target="_blank" rel="noopener">arXiv:2309.17453</a>).</li>
  <li id="ref-16">Lishan Yang et al. <em>WAMU: Understanding How World Action Models Use Video Representations to Generalize.</em> <a href="https://arxiv.org/abs/2612.21654" target="_blank" rel="noopener">arXiv:2612.21654</a>, 2026.</li>
  <li id="ref-17">Songming Liu et al. <em>RDT-1B: a Diffusion Foundation Model for Bimanual Manipulation.</em> <a href="https://arxiv.org/abs/2410.07864" target="_blank" rel="noopener">arXiv:2410.07864</a>, 2024.</li>
  <li id="ref-18">Kevin Black et al. <em><span class="katex"><span class="katex-mathml"><math xmlns="http://www.w3.org/1998/Math/MathML"><semantics><mrow><msub><mi>π</mi><mn>0</mn></msub></mrow><annotation encoding="application/x-tex">\pi_0</annotation></semantics></math></span><span class="katex-html" aria-hidden="true"><span class="base"><span class="strut" style="height:0.5806em;vertical-align:-0.15em;"></span><span class="mord"><span class="mord mathnormal" style="margin-right:0.0359em;">π</span><span class="msupsub"><span class="vlist-t vlist-t2"><span class="vlist-r"><span class="vlist" style="height:0.3011em;"><span style="top:-2.55em;margin-left:-0.0359em;margin-right:0.05em;"><span class="pstrut" style="height:2.7em;"></span><span class="sizing reset-size6 size3 mtight"><span class="mord mtight">0</span></span></span></span><span class="vlist-s">​</span></span><span class="vlist-r"><span class="vlist" style="height:0.15em;"><span></span></span></span></span></span></span></span></span></span>: A Vision-Language-Action Flow Model for General Robot Control.</em> <a href="https://arxiv.org/abs/2410.24164" target="_blank" rel="noopener">arXiv:2410.24164</a>, 2024.</li>
  <li id="ref-19">Dongming Wu et al. <em>Next-WAM: Any-to-any World Action Model for Robotic Manipulation.</em> <a href="https://arxiv.org/abs/2612.05971" target="_blank" rel="noopener">arXiv:2612.05971</a>, 2026.</li>
</ol>
</div>
