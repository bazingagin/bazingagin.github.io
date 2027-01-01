// The FrameWAM post's interactive figures. This is the script of the post's original
// standalone page, carried over as it was written so that every interaction behaves the
// same here. It is plain JavaScript on purpose: keeping it close to the original lets a
// new version of the bundle be compared line by line.
//
// Figure numbers in this file are the bundle's (0, 3 and 5). The post on the site
// numbers the same figures 1, 2 and 3 (scripts/import-framewam/site-edits.json).
//
// What differs from the original (each place is marked "site:"):
//   1. It is a function that is called once the post's data has loaded, instead of
//      running by itself (src/post-extras/framewam/start.ts calls it).
//   2. Media addresses go through asset(), because the files live under
//      /assets/framewam/ and not beside the page.
//   3. The keyboard shortcuts of Figure 5 only act while the figure can be seen: on this
//      site the dial can fold the figure away, and a hidden figure must not take the
//      space bar or the arrow keys.
//   4. Playback stops when the figure is folded away.
//   5. The keyboard shortcuts leave key presses with Cmd, Ctrl or Alt alone, so the
//      browser's own shortcuts (select all, back, save) keep working over Figure 5.
//   6. The standalone page's light/dark button is gone: the site has its own, and the
//      figures follow it through the stylesheet.
//   7. The "Direct: WebM · MP4" links under the videos are not on the site (site-edits.json
//      takes them out of the post), so the video switcher does not update them.
//
// Generated from the bundle's index.html. To take a new version, regenerate it.

/**
 * @param {string} assetBase Where the bundle's files are served from, ending in "/".
 */
export function startFramewam(assetBase) {
  // site: the standalone page's light/dark button is not here (the site has its own).
  // site: media addresses in the bundle are relative to its own page.
  const asset = (path) => assetBase + path;
  // site: whether an element can be seen (the dial folds parts of the post away).
  const isShown = (el) => el.getClientRects().length > 0 && getComputedStyle(el).visibility === "visible";
  // ---- 1. Figure 0 Interactive Pipeline ----
  document.querySelectorAll(".arch-node").forEach((node) => {
    node.addEventListener("click", () => {
      document.querySelectorAll(".arch-node").forEach((n) => n.classList.remove("selected"));
      node.classList.add("selected");
      const key = node.dataset.node;
      document.querySelectorAll("#archDetail .arch-stage-note").forEach((el) => {
        el.classList.toggle("active", el.dataset.node === key);
      });
    });
  });

  // ---- 2. Interactive Figure 3: Softmax Attention Maps + 1-Hop Reach ----
  const H = 14, W = 16;
  const exp1 = window.FRAMEWAM_EXP1_ATTN;
  const flatGridEl = document.getElementById("attnGridFlat");
  const axialGridEl = document.getElementById("attnGridAxial");
  for (let i = 0; i < H * W; i++) {
    const c1 = document.createElement("div"); c1.className = "attn-cell"; flatGridEl.appendChild(c1);
    const c2 = document.createElement("div"); c2.className = "attn-cell"; axialGridEl.appendChild(c2);
  }

  let atScene = "118_web_palace";
  let atQKind = "link";
  let flatView = "c1_head";
  let axialMode = "temp";

  function paintAttnGrid(gridEl, grid, qr, qc) {
    let maxV = 1e-6, totalV = 0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        if (grid[r][c] > maxV) maxV = grid[r][c];
        totalV += grid[r][c];
      }
    }
    const denom = totalV > 1e-9 ? totalV : 1.0;
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const cell = gridEl.children[r * W + c];
        const v = grid[r][c];
        const rel = v / maxV;
        if (rel > 0.05) {
          const norm = Math.pow(rel, 0.78);
          const alpha = Math.min(0.90, 0.12 + 0.78 * norm);
          cell.style.backgroundColor = `rgba(232, 20, 134, ${alpha.toFixed(3)})`;
        } else {
          cell.style.backgroundColor = "rgba(14, 13, 20, 0.24)";
        }
        const isQ = (r === qr && c === qc);
        const isNbr = !isQ && Math.abs(r - qr) <= 1 && Math.abs(c - qc) <= 1;
        cell.classList.toggle("q-site", isQ);
        cell.classList.toggle("q-nbr", isNbr);
        cell.title = `Patch (${r}, ${c}) · ${(100 * v / denom).toFixed(2)}% of frame attention`;
      }
    }
  }

  function renderSideBySideAttn() {
    if (!exp1 || !exp1.cases) return;
    const prefMode = atScene === "118_web_palace" ? "ground_truth_real" : "cmd_right";
    const cs =
      exp1.cases.find((c) => c.scene === atScene && c.mode === prefMode && c.tau === 0.85) ||
      exp1.cases.find((c) => c.scene === atScene) ||
      exp1.cases[0];
    const q = cs.queries[atQKind];
    const [qr, qc] = q.patch;
    document.getElementById("attnImgFlat").src = asset(cs.image); // site: asset()
    document.getElementById("attnImgAxial").src = asset(cs.image); // site: asset()

    let fGrid, fSame, fNbr, fRest, fLbl;
    if (flatView === "c1_head") {
      const ld = q.c1_layers["5"];
      fGrid = ld.top_head_tm1;
      let tot = 0, sVal = 0, nVal = 0;
      for (let r = 0; r < H; r++) {
        for (let c = 0; c < W; c++) {
          const v = fGrid[r][c]; tot += v;
          if (r === qr && c === qc) sVal += v;
          else if (Math.abs(r - qr) <= 1 && Math.abs(c - qc) <= 1) nVal += v;
        }
      }
      fSame = tot > 0 ? sVal / tot : 0;
      fNbr = tot > 0 ? nVal / tot : 0;
      fRest = Math.max(0, 1 - fSame - fNbr);
      fLbl = `Flat · Layer 5 Head #${ld.top_offcenter_head} (t-1)`;
    } else {
      fGrid = q.c1_mean_grids.tm1_grid;
      fSame = q.c1_12layer_within_tm1.same_site;
      fNbr = q.c1_12layer_within_tm1.offcenter_3x3;
      fRest = q.c1_12layer_within_tm1.rest_of_frame;
      fLbl = "Flat · 12-Layer Mean (t-1)";
    }
    paintAttnGrid(flatGridEl, fGrid, qr, qc);
    document.getElementById("flatOverlayLbl").textContent = fLbl;
    document.getElementById("flatBadgeStat").textContent = `${(100 * (fNbr + fRest)).toFixed(0)}% off-center`;
    document.getElementById("fSame").textContent = (100 * fSame).toFixed(1) + "%";
    document.getElementById("fNbr").textContent = (100 * fNbr).toFixed(1) + "%";
    document.getElementById("fRest").textContent = (100 * fRest).toFixed(1) + "%";
    document.getElementById("fBarSame").style.width = (100 * fSame).toFixed(1) + "%";
    document.getElementById("fBarNbr").style.width = (100 * fNbr).toFixed(1) + "%";
    document.getElementById("fBarRest").style.width = (100 * fRest).toFixed(1) + "%";

    const md = q.a1_macroblocks["2"];
    let aGrid, aSame, aNbr, aRest;
    if (axialMode === "temp") {
      aGrid = Array.from({ length: H }, (_, r) =>
        Array.from({ length: W }, (_, c) => (r === qr && c === qc ? md.temporal_tm1_same_site : 0.0))
      );
      aSame = 1.0; aNbr = 0.0; aRest = 0.0;
      document.getElementById("axialOverlayLbl").textContent = "Axial · Temporal (locked 1x1)";
      document.getElementById("axialShareTitle").textContent = "Share of frame t-1 temporal attention (100%):";
    } else {
      aGrid = md.spatial_t0_grid;
      aSame = md.spatial_same_site;
      aNbr = md.spatial_3x3_offcenter;
      aRest = Math.max(0, 1 - aSame - aNbr);
      document.getElementById("axialOverlayLbl").textContent = "Axial · Spatial (same frame t)";
      document.getElementById("axialShareTitle").textContent = "Share of frame t spatial attention (all 224 patches = 100%):";
    }
    paintAttnGrid(axialGridEl, aGrid, qr, qc);
    document.getElementById("aSame").textContent = (100 * aSame).toFixed(1) + "%";
    document.getElementById("aNbr").textContent = (100 * aNbr).toFixed(1) + "%";
    document.getElementById("aRest").textContent = (100 * aRest).toFixed(1) + "%";
    document.getElementById("aBarSame").style.width = (100 * aSame).toFixed(1) + "%";
    document.getElementById("aBarNbr").style.width = (100 * aNbr).toFixed(1) + "%";
    document.getElementById("aBarRest").style.width = (100 * aRest).toFixed(1) + "%";

    const targetName = atQKind === "link" ? "Link's patch" : "a background tile";
    document.getElementById("attnCompareSummary").innerHTML =
      axialMode === "temp"
        ? `Each map shows normalized softmax attention probabilities (not parameter weights) when predicting ${targetName} at (${qr}, ${qc}). On frame t-1, <strong>Flat</strong> puts <strong>${(100 * fNbr).toFixed(1)}%</strong> of its attention on the 8 surrounding patches inside the yellow 3x3 ring (and <strong>${(100 * (fNbr + fRest)).toFixed(1)}%</strong> outside the cyan center patch). On the same frame, <strong>Axial's temporal pass</strong> keeps 100.0% on the single cyan center tile — <strong>0.0%</strong> on surrounding tiles in one hop.`
        : `Switched to Axial's <strong>Spatial</strong> pass on frame t: Axial puts <strong>${(100 * aNbr).toFixed(1)}%</strong> of its same-frame attention onto the 8 surrounding patches. Because Temporal (t-1) and Spatial (t) are separate layers, shifted features from frame t-1 must relay across multiple blocks.`;
  }

  document.querySelectorAll("#attnSceneTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#attnSceneTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active"); atScene = btn.dataset.scene; renderSideBySideAttn();
    });
  });
  ["qBtnLink", "qBtnBg"].forEach((id) => {
    document.getElementById(id).addEventListener("click", (e) => {
      document.getElementById("qBtnLink").classList.toggle("active", id === "qBtnLink");
      document.getElementById("qBtnBg").classList.toggle("active", id === "qBtnBg");
      atQKind = e.currentTarget.dataset.qkind; renderSideBySideAttn();
    });
  });
  document.querySelectorAll("[data-flatview]").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("[data-flatview]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active"); flatView = btn.dataset.flatview; renderSideBySideAttn();
    });
  });
  document.getElementById("axialAxisSelect").addEventListener("change", (e) => {
    axialMode = e.target.value; renderSideBySideAttn();
  });

  // Mode B: 1-Hop Reach
  let rfLayout = "axial", qR = 7, qC = 8;
  const rfMeta = {
    axial: {
      desc: "<strong>Axial (130M):</strong> Temporal attention only connects tile (h, w) to the exact same coordinate (h, w) in past frames. All 223 other past tiles are masked in 1 hop — including Link's previous tile one patch left.",
      keys: "1 / 224 (0.4%)", entries: "1.73M (31.6x less)", cache: "0.68 s / frame",
      inRF: (r, c, qr, qc) => r === qr && c === qc
    },
    flat: {
      desc: "<strong>Flat (130M):</strong> Every query patch on frame t attends directly to all 224 patches on frame t-1 (and all 32 past frames) in one hop, reading Link's shifted tile immediately.",
      keys: "224 / 224 (100%)", entries: "54.6M (full)", cache: "1.56 s / frame",
      inRF: () => true
    }
  };
  function buildRFGrid(elId, isQ) {
    const el = document.getElementById(elId); el.innerHTML = "";
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const cell = document.createElement("div"); cell.className = "pcell";
        cell.title = `${isQ ? "Frame t" : "Frame t-1"} · patch (${r}, ${c})`;
        cell.addEventListener("click", () => { qR = r; qC = c; renderRF(); });
        el.appendChild(cell);
      }
    }
  }
  buildRFGrid("gridTm1", false); buildRFGrid("gridT0", true);
  function renderRF() {
    const meta = rfMeta[rfLayout];
    document.getElementById("rfDesc").innerHTML = meta.desc;
    const prevC = Math.max(0, qC - 1);
    const sees = meta.inRF(qR, prevC, qR, qC);
    const tm1 = document.getElementById("gridTm1").children;
    const t0 = document.getElementById("gridT0").children;
    for (let i = 0; i < H * W; i++) {
      const r = Math.floor(i / W), c = i % W;
      tm1[i].className = "pcell " + (meta.inRF(r, c, qR, qC) ? "in-rf" : "blind");
      if (r === qR && c === prevC) tm1[i].classList.add("link-prev");
      t0[i].className = "pcell " + (r === qR && c === qC ? "query-cell" : "in-rf-spatial");
    }
    document.getElementById("stKeys").textContent = meta.keys;
    document.getElementById("stEntries").textContent = meta.entries;
    const stL = document.getElementById("stLink");
    stL.textContent = sees ? "Yes (1 hop)" : "No (blocked)";
    stL.style.color = sees ? "var(--global-theme-dark)" : "var(--global-accent-warm)";
    document.getElementById("stCache").textContent = meta.cache;
  }
  document.querySelectorAll("#rfTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#rfTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active"); rfLayout = btn.dataset.layout; renderRF();
    });
  });
  document.querySelectorAll("#fig3ModeTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#fig3ModeTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const m = btn.dataset.f3mode;
      document.getElementById("fig3LearnedPane").style.display = m === "learned" ? "" : "none";
      document.getElementById("fig3GeomPane").style.display = m === "geom" ? "" : "none";
    });
  });
  renderSideBySideAttn(); renderRF();

  // ---- 3. Synchronized 3-Model Video Switcher ----
  document.querySelectorAll("#exp3SceneTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#exp3SceneTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      const slug = btn.dataset.e3slug;
      const vid = document.getElementById("exp3Video");
      const webm = asset(`media/sidebyside_4way_${slug}_cfg3.webm`); // site: asset()
      const mp4 = asset(`media/sidebyside_4way_${slug}_cfg3.mp4`); // site: asset()
      vid.poster = asset(`media/sidebyside_4way_${slug}_cfg3_poster.png`); // site: asset()
      document.getElementById("exp3SrcWebm").src = webm;
      document.getElementById("exp3SrcMp4").src = mp4;
      // site: the direct links under the video are not on the site, so there are none to update.
      document.getElementById("exp3SheetImg").src = asset(`media/contact_4row_${slug}_cfg3.png`); // site: asset()
      vid.load();
    });
  });

  // ---- 4. Interactive Figure 5 (Dual-Canvas Cached Renderer) ----
  const data = window.FRAMEWAM_INSPECTOR_DATA;
  if (!data || !data.scenarios || !data.scenarios.length) return;

  let inspMode = "long", playGroup = "play_006_215m", playDir = "right";
  let scIdx = 0, fIdx = 8, playing = false, rafId = null, lastStepMs = 0;
  let overlayOn = true, hmLayout = "axial", selPatch = [7, 8], autoSnap = true, currentFrameSrc = "";
  const frameImgCache = new Map();

  const scTabs = document.getElementById("scenarioTabs");
  const scSub = document.getElementById("scenarioSubtitle");
  const stageCanvas = document.getElementById("stageCanvas");
  const stageCtx = stageCanvas.getContext("2d");
  stageCtx.imageSmoothingEnabled = false;
  const overlayCanvas = document.getElementById("overlayCanvas");
  const ovCtx = overlayCanvas.getContext("2d");
  const frameOverlayText = document.getElementById("frameOverlayText");
  const rfBanner = document.getElementById("rfBannerOverlay");
  const slider = document.getElementById("frameSlider");
  const btnPlay = document.getElementById("btnPlay");
  const actionStrip = document.getElementById("actionStrip");
  const toggleOverlaySwitch = document.getElementById("toggleOverlaySwitch");
  const overlayStateText = document.getElementById("overlayStateText");
  const btnAutoTrack = document.getElementById("btnAutoTrack");

  const actionColors = { right: "#d95d2b", left: "#2563a6", up: "#1f7a53", down: "#6b46c1", stay: "#9c968a" };
  const humanModelLabel = {
    play_006_215m: "Axial · 215M · Emulator Clearing",
    play_006_c1_90k: "Flat · 130M · Emulator Clearing",
    play_006_a1_90k: "Axial · 130M · Emulator Clearing"
  };

  function preloadSrc(src) {
    let entry = frameImgCache.get(src);
    if (!entry) {
      const img = new Image();
      entry = { img, loaded: false };
      img.onload = () => {
        entry.loaded = true;
        if (currentFrameSrc === src) {
          stageCtx.imageSmoothingEnabled = false;
          stageCtx.drawImage(img, 0, 0, stageCanvas.width, stageCanvas.height);
        }
      };
      img.src = asset(src); // site: asset() (the cache stays keyed by the bundle's own path)
      frameImgCache.set(src, entry);
    }
    return entry;
  }

  overlayCanvas.addEventListener("click", (e) => {
    const rect = overlayCanvas.getBoundingClientRect();
    const c = Math.max(0, Math.min(W - 1, Math.floor(((e.clientX - rect.left) / rect.width) * W)));
    const r = Math.max(0, Math.min(H - 1, Math.floor(((e.clientY - rect.top) / rect.height) * H)));
    autoSnap = false;
    btnAutoTrack.style.display = "inline-block";
    selPatch = [r, c];
    if (!overlayOn) setOverlay(true);
    else renderHeatmap();
  });

  const longChoices = [
    { idx: 0, label: "Emulator Clearing · With Stay Pauses" },
    { idx: 1, label: "Emulator Clearing · Continuous Walk" }
  ];
  longChoices.forEach((item, pos) => {
    if (!data.scenarios[item.idx]) return;
    const btn = document.createElement("button");
    btn.type = "button";
    btn.className = "tab-btn" + (pos === 0 ? " active" : "");
    btn.dataset.sidx = item.idx;
    btn.textContent = item.label;
    btn.addEventListener("click", () => { btn.blur(); selectScenario(item.idx, false, 0, true); });
    scTabs.appendChild(btn);
  });

  function setOverlay(on) {
    overlayOn = !!on;
    toggleOverlaySwitch.checked = overlayOn;
    overlayStateText.textContent = overlayOn ? "ON" : "OFF";
    overlayCanvas.style.display = overlayOn ? "block" : "none";
    rfBanner.style.display = overlayOn ? "flex" : "none";
    if (overlayOn) {
      const sc = data.scenarios[scIdx];
      if (!playing && fIdx === 0 && sc.frames.length > 8) { fIdx = 8; renderFrame(); }
      else renderHeatmap();
    }
  }

  function selectPlayableBranch(group, dir, keepFrame, forceFrame, autoPlayAfter) {
    if (!data.playable_groups || !data.playable_groups[group]) return;
    const targetIdx = data.playable_groups[group][dir];
    if (targetIdx === undefined) return;
    playGroup = group; playDir = dir;
    document.querySelectorAll("#playGroupTabs .tab-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.pgroup === playGroup);
    });
    selectScenario(targetIdx, keepFrame, forceFrame, autoPlayAfter);
  }

  function selectScenario(idx, keepFrame, forceFrame, autoPlayAfter) {
    const wasPlaying = playing;
    stopPlay();
    const prevF = fIdx;
    scIdx = idx;
    const sc = data.scenarios[scIdx];
    if (typeof forceFrame === "number") fIdx = Math.max(0, Math.min(forceFrame, sc.frames.length - 1));
    else if (keepFrame) fIdx = Math.max(0, Math.min(prevF, sc.frames.length - 1));
    else fIdx = sc.frames.length > 8 ? 8 : 0;

    Array.from(scTabs.children).forEach((b) => b.classList.toggle("active", parseInt(b.dataset.sidx, 10) === scIdx));
    scSub.textContent = inspMode === "playable" ? (humanModelLabel[playGroup] || sc.subtitle) : `${sc.title} · Axial · 215M`;
    slider.max = sc.frames.length - 1;
    slider.value = fIdx;

    actionStrip.innerHTML = "";
    const n = sc.frames.length;
    sc.frames.forEach((fr) => {
      const seg = document.createElement("div");
      seg.className = "action-seg";
      seg.style.width = (100 / n) + "%";
      seg.style.background = actionColors[fr.action] || "#ccc";
      actionStrip.appendChild(seg);
      preloadSrc(fr.src);
    });

    renderFrame();
    if (autoPlayAfter === true || (autoPlayAfter === undefined && wasPlaying)) startPlay();
  }

  function renderFrame() {
    const sc = data.scenarios[scIdx];
    const fr = sc.frames[fIdx];
    currentFrameSrc = fr.src;
    const cached = preloadSrc(fr.src);
    if (cached.loaded && cached.img.naturalWidth > 0) {
      stageCtx.imageSmoothingEnabled = false;
      stageCtx.drawImage(cached.img, 0, 0, stageCanvas.width, stageCanvas.height);
    }
    slider.value = fIdx;
    const dispAct = (inspMode === "playable" && fr.idx === 0 && sc.direction) ? sc.direction : fr.action;
    const roleTag = fr.role === "real" ? "REAL START (f0)" : `GEN #${fr.idx}`;
    frameOverlayText.textContent = `${roleTag} · ${dispAct.toUpperCase()}`;

    ["Up", "Down", "Left", "Right", "Stay"].forEach((k) => {
      document.getElementById("dk" + k).classList.toggle("active", dispAct === k.toLowerCase());
    });
    document.getElementById("tFrame").textContent = `${fr.idx} / ${sc.frames.length - 1}`;
    document.getElementById("tAction").textContent = dispAct.toUpperCase();
    document.getElementById("tDelta").textContent = fr.delta_l1.toFixed(1) + " / 255";
    document.getElementById("tStart").textContent = fr.start_mae.toFixed(1) + " / 255";
    if (fr.gen_s === null) document.getElementById("tGen").textContent = "Context f0";
    else if (inspMode === "playable" && fr.idx === 1 && sc.frames.length > 2 && sc.frames[2].gen_s !== null)
      document.getElementById("tGen").textContent = sc.frames[2].gen_s.toFixed(2) + " s";
    else document.getElementById("tGen").textContent = fr.gen_s.toFixed(2) + " s";

    if (autoSnap && fr.top_patch) selPatch = [fr.top_patch[0], fr.top_patch[1]];
    renderHeatmap();
  }

  function renderHeatmap() {
    const fr = data.scenarios[scIdx].frames[fIdx];
    const pm = fr.patch_motion;
    const [pr, pc] = selPatch;
    let totalMotion = 0, insideMotion = 0, maxVal = 0;
    const isFlat = hmLayout === "flat";
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const val = pm[r][c];
        totalMotion += val;
        if (val > maxVal) maxVal = val;
        if (isFlat || (r === pr && c === pc)) insideMotion += val;
      }
    }
    const hasMotion = totalMotion > 5.0 && maxVal >= 8.0;
    const capPct = hasMotion ? (100 * insideMotion / totalMotion) : (isFlat ? 100 : 0);
    const blindPct = hasMotion ? Math.max(0, 100 - capPct) : 0;

    document.getElementById("selPatchCoord").textContent = `(${pr}, ${pc})`;
    document.getElementById("hmVisible").textContent = isFlat ? "224 / 224" : "1 / 224";
    document.getElementById("hmCapture").textContent = hasMotion ? `${capPct.toFixed(1)}%` : "No motion";
    document.getElementById("hmBlind").textContent = hasMotion ? `${blindPct.toFixed(1)}%` : "—";
    document.getElementById("hmPatchVal").textContent = pm[pr][pc].toFixed(1) + " / 255";
    if (!overlayOn) return;

    const cw = overlayCanvas.width / W, ch = overlayCanvas.height / H;
    ovCtx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        const val = pm[r][c], inRF = isFlat || (r === pr && c === pc);
        const rel = maxVal > 1e-6 ? val / maxVal : 0;
        const isStrong = val >= 10.0 && rel >= 0.22;
        const x = c * cw, y = r * ch;
        if (!inRF) {
          ovCtx.fillStyle = isStrong
            ? `rgba(232, 20, 134, ${Math.min(0.68, 0.22 + 0.46 * Math.pow(rel, 0.7)).toFixed(2)})`
            : (hasMotion ? "rgba(12, 12, 20, 0.36)" : "rgba(12, 12, 20, 0.14)");
          ovCtx.fillRect(x, y, cw, ch);
        } else if (isStrong) {
          ovCtx.fillStyle = `rgba(232, 20, 134, ${Math.min(0.62, 0.18 + 0.44 * Math.pow(rel, 0.7)).toFixed(2)})`;
          ovCtx.fillRect(x, y, cw, ch);
        } else if (!isFlat) {
          ovCtx.fillStyle = "rgba(0, 229, 255, 0.14)";
          ovCtx.fillRect(x, y, cw, ch);
        }
        ovCtx.strokeStyle = "rgba(255, 255, 255, 0.14)";
        ovCtx.lineWidth = 1;
        ovCtx.strokeRect(x + 0.5, y + 0.5, cw - 1, ch - 1);
      }
    }
    if (isFlat) {
      ovCtx.strokeStyle = "#00d4ff"; ovCtx.lineWidth = 5;
      ovCtx.strokeRect(2.5, 2.5, overlayCanvas.width - 5, overlayCanvas.height - 5);
    }
    const qx = pc * cw, qy = pr * ch;
    ovCtx.strokeStyle = "rgba(0, 0, 0, 0.85)"; ovCtx.lineWidth = 5; ovCtx.strokeRect(qx + 1, qy + 1, cw - 2, ch - 2);
    ovCtx.strokeStyle = "#00e5ff"; ovCtx.lineWidth = 3; ovCtx.strokeRect(qx + 1.5, qy + 1.5, cw - 3, ch - 3);

    if (!hasMotion) {
      document.getElementById("rfBannerText").textContent = "Almost no motion on this frame (Stay or Frame 0) — click ↑ ↓ ← →";
      document.getElementById("rfBannerPct").textContent = "";
    } else if (isFlat) {
      document.getElementById("rfBannerText").textContent = "FLAT: all 224 past patches visible in 1 hop (magenta = peak motion)";
      document.getElementById("rfBannerPct").textContent = "100% visible · 0% outside";
      document.getElementById("rfBannerPct").style.color = "#00e5ff";
    } else {
      document.getElementById("rfBannerText").textContent = `AXIAL 1x1 at (${pr},${pc}): 223 outside patches dimmed`;
      document.getElementById("rfBannerPct").textContent = `${blindPct.toFixed(0)}% motion outside 1x1`;
      document.getElementById("rfBannerPct").style.color = "#ff78b8";
    }
  }

  toggleOverlaySwitch.addEventListener("change", () => { toggleOverlaySwitch.blur(); setOverlay(toggleOverlaySwitch.checked); });
  document.querySelectorAll("#hmLayoutTabs .tab-btn[data-hmlayout]").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.blur();
      document.querySelectorAll("#hmLayoutTabs .tab-btn[data-hmlayout]").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      hmLayout = btn.dataset.hmlayout;
      if (!overlayOn) setOverlay(true);
      else if (!playing && fIdx === 0 && data.scenarios[scIdx].frames.length > 8) { fIdx = 8; renderFrame(); }
      else renderHeatmap();
    });
  });
  btnAutoTrack.addEventListener("click", () => {
    btnAutoTrack.blur(); autoSnap = true; btnAutoTrack.style.display = "none";
    const sc = data.scenarios[scIdx];
    if (!playing && fIdx === 0 && sc.frames.length > 8) { fIdx = 8; if (!overlayOn) setOverlay(true); renderFrame(); return; }
    const fr = sc.frames[fIdx];
    if (fr.top_patch) selPatch = [fr.top_patch[0], fr.top_patch[1]];
    if (!overlayOn) setOverlay(true); else renderHeatmap();
  });

  function steerDirection(dir) {
    if (inspMode !== "playable") {
      inspMode = "playable";
      document.querySelectorAll("#inspModeTabs .tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.imode === "playable"));
      document.getElementById("playableControls").style.display = "";
      scTabs.style.display = "none";
      document.getElementById("dpadHeaderLabel").textContent = "CLICK ARROW TO PLAY";
    }
    selectPlayableBranch(playGroup, dir, false, 0, true);
  }
  document.querySelectorAll(".dkey.clickable").forEach((dk) => dk.addEventListener("click", () => { dk.blur(); steerDirection(dk.dataset.dir); }));
  document.querySelectorAll("#inspModeTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      btn.blur();
      document.querySelectorAll("#inspModeTabs .tab-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      inspMode = btn.dataset.imode;
      const isPlay = inspMode === "playable";
      document.getElementById("playableControls").style.display = isPlay ? "" : "none";
      scTabs.style.display = isPlay ? "none" : "flex";
      document.getElementById("dpadHeaderLabel").textContent = isPlay ? "CLICK ARROW TO PLAY" : "COMMANDED INPUT";
      if (isPlay) selectPlayableBranch(playGroup, playDir, false, 0, true);
      else selectScenario(longChoices[0].idx, false, 0, true);
    });
  });
  document.querySelectorAll("#playGroupTabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => { btn.blur(); selectPlayableBranch(btn.dataset.pgroup, playDir, true); });
  });

  function playbackLoop(ts) {
    if (!playing) return;
    // site: stop when the figure has been folded away.
    if (!isShown(document.getElementById("inspectorCard"))) { stopPlay(); return; }
    if (!lastStepMs) lastStepMs = ts;
    if (ts - lastStepMs >= 100) {
      lastStepMs = ts;
      try {
        fIdx = (fIdx + 1) % data.scenarios[scIdx].frames.length;
        renderFrame();
      } catch (err) { console.error(err); }
    }
    rafId = window.requestAnimationFrame(playbackLoop);
  }
  function startPlay() {
    if (rafId !== null) { window.cancelAnimationFrame(rafId); rafId = null; }
    playing = true; lastStepMs = 0; btnPlay.textContent = "❚❚ Pause";
    rafId = window.requestAnimationFrame(playbackLoop);
  }
  function stopPlay() {
    playing = false; btnPlay.textContent = "▶ Play";
    if (rafId !== null) { window.cancelAnimationFrame(rafId); rafId = null; }
  }
  btnPlay.addEventListener("click", () => { btnPlay.blur(); playing ? stopPlay() : startPlay(); });
  document.getElementById("btnPrev").addEventListener("click", (e) => { e.currentTarget.blur(); stopPlay(); fIdx = Math.max(0, fIdx - 1); renderFrame(); });
  document.getElementById("btnNext").addEventListener("click", (e) => { e.currentTarget.blur(); stopPlay(); fIdx = Math.min(data.scenarios[scIdx].frames.length - 1, fIdx + 1); renderFrame(); });
  slider.addEventListener("input", () => { stopPlay(); fIdx = parseInt(slider.value, 10); renderFrame(); });

  window.addEventListener("keydown", (e) => {
    if (e.target.tagName === "INPUT" || e.target.tagName === "TEXTAREA" || e.target.tagName === "SELECT" || e.target.isContentEditable) return;
    // site: a figure the dial has folded away takes no keys.
    if (!isShown(document.getElementById("inspectorCard"))) return;
    // site: shortcuts with a modifier key belong to the browser.
    if (e.metaKey || e.ctrlKey || e.altKey) return;
    const rect = document.getElementById("inspectorCard").getBoundingClientRect();
    if (rect.bottom < 0 || rect.top > window.innerHeight) return;
    if (e.key === "ArrowLeft") { e.preventDefault(); stopPlay(); fIdx = Math.max(0, fIdx - 1); renderFrame(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); stopPlay(); fIdx = Math.min(data.scenarios[scIdx].frames.length - 1, fIdx + 1); renderFrame(); }
    else if (e.key === " ") { e.preventDefault(); playing ? stopPlay() : startPlay(); }
    else if (inspMode === "playable") {
      const k = e.key.toLowerCase();
      if (k === "w") steerDirection("up");
      else if (k === "a") steerDirection("left");
      else if (k === "s" || k === ".") steerDirection("stay");
      else if (k === "d") steerDirection("right");
      else if (k === "x") steerDirection("down");
    }
  });

  selectScenario(longChoices[0].idx, false, 8, false);
  setOverlay(true);
}
