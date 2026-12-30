/* DJ Gallery — 3D Photo Universe (100% Offline, True Multi-Face 512-D Distance Engine) */
(() => {
  const puState = {
    sub: "cosmos", // "cosmos" | "radar"
    layout: "umap", // "umap" | "pca"
    groupFilter: "all", // "all" | "solo" | "duo" | "group" | "video"
    album: "",
    maxPhotos: 220,
    radarLimit: 120,
    yearFilter: "all",
    colorLens: "era", // "album" | "era" | "size" | "distance"
    linkMode: "ruler", // "off" | "ruler" | "strong"
    showLabels: false,
    showAxes: true,
    autoDrift: false, // NEVER auto-scroll/rotate unless user asks!
    targetMediaId: null,
    selectedId: null,
    hoveredId: null,
    compareData: null,
    cosmosData: null,
    radarData: null,

    cam: {
      yaw: 0.48,
      pitch: 0.24,
      zoom: 1.05,
      tx: 0,
      ty: 0,
      tz: 0,
      vyaw: 0,
      vpitch: 0,
      fly: null,
    },

    rafId: null,
    _mouseupHandler: null,
    _keydownHandler: null,
    _fsHandler: null,
    _activeCanvas: null,
    _ambientStars: null,
    thumbCache: new Map(), // media_id -> { canvas, w, h } | "loading" | "err"
    api: null,
    esc: null,
    showSnackbar: null,
    safeAction: null,
    openPerson: null,
    openMediaById: null,
    renderApp: null,
  };

  const ALBUM_PALETTE = [
    "#38bdf8", "#818cf8", "#f472b6", "#34d399", "#fbbf24",
    "#fb923c", "#a78bfa", "#2dd4bf", "#f87171", "#60a5fa",
  ];

  function hashColor(str) {
    let h = 0;
    const s = String(str || "");
    for (let i = 0; i < s.length; i++) h = ((h << 5) - h + s.charCodeAt(i)) | 0;
    return ALBUM_PALETTE[Math.abs(h) % ALBUM_PALETTE.length];
  }

  function lerp(a, b, t) { return a + (b - a) * t; }

  function lerpRgb(c1, c2, t) {
    const k = Math.max(0, Math.min(1, t));
    return `rgb(${Math.round(lerp(c1[0], c2[0], k))},${Math.round(lerp(c1[1], c2[1], k))},${Math.round(lerp(c1[2], c2[2], k))})`;
  }

  function eraColor(year, range) {
    if (!year || !range || range[0] == null || range[1] == null) return "#64748b";
    const t = Math.max(0, Math.min(1, (year - range[0]) / Math.max(1, range[1] - range[0])));
    if (t < 0.5) return lerpRgb([56, 189, 248], [167, 139, 250], t * 2);
    return lerpRgb([167, 139, 250], [251, 191, 36], (t - 0.5) * 2);
  }

  function distColor(d) {
    // 0.0 close = bright emerald, 0.45 mid = amber, 0.85+ far = rose
    const t = Math.max(0, Math.min(1, d / 0.85));
    if (t < 0.5) return lerpRgb([52, 211, 153], [251, 191, 36], t * 2);
    return lerpRgb([251, 191, 36], [244, 63, 94], (t - 0.5) * 2);
  }

  function sizeColor(fc) {
    if (fc >= 5) return "#f472b6";
    if (fc >= 3) return "#fbbf24";
    if (fc === 2) return "#34d399";
    return "#38bdf8";
  }

  function isDark() {
    return document.documentElement.getAttribute("data-theme") !== "light";
  }

  function stopAnim() {
    if (puState.rafId) { cancelAnimationFrame(puState.rafId); puState.rafId = null; }
    if (puState._mouseupHandler) { window.removeEventListener("mouseup", puState._mouseupHandler); puState._mouseupHandler = null; }
    if (puState._keydownHandler) { window.removeEventListener("keydown", puState._keydownHandler); puState._keydownHandler = null; }
    if (puState._fsHandler) { document.removeEventListener("fullscreenchange", puState._fsHandler); puState._fsHandler = null; }
    puState._activeCanvas = null;
  }

  function getAmbientStars() {
    if (puState._ambientStars) return puState._ambientStars;
    const arr = [];
    let seed = 4242;
    const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return seed / 4294967296; };
    for (let i = 0; i < 210; i++) {
      arr.push({ x: rnd(), y: rnd(), r: 0.5 + rnd() * 1.35, a: 0.14 + rnd() * 0.42, p: rnd() * 0.12 + 0.03 });
    }
    puState._ambientStars = arr;
    return arr;
  }

  function getThumbSprite(mediaId) {
    const key = Number(mediaId);
    const hit = puState.thumbCache.get(key);
    if (hit === "loading" || hit === "err") return null;
    if (hit) return hit;

    if (puState.thumbCache.size > 520) {
      const oldest = puState.thumbCache.keys().next().value;
      puState.thumbCache.delete(oldest);
    }
    puState.thumbCache.set(key, "loading");
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      try {
        const maxSide = 128;
        const iw = img.naturalWidth || 96;
        const ih = img.naturalHeight || 96;
        const scale = Math.min(1, maxSide / Math.max(iw, ih));
        const dw = Math.max(24, Math.round(iw * scale));
        const dh = Math.max(24, Math.round(ih * scale));
        const off = document.createElement("canvas");
        off.width = dw;
        off.height = dh;
        const octx = off.getContext("2d");
        const rad = Math.min(10, dw * 0.12, dh * 0.12);
        octx.beginPath();
        if (octx.roundRect) octx.roundRect(0, 0, dw, dh, rad);
        else octx.rect(0, 0, dw, dh);
        octx.closePath();
        octx.clip();
        octx.drawImage(img, 0, 0, dw, dh);
        puState.thumbCache.set(key, { canvas: off, w: dw, h: dh });
      } catch (_e) {
        puState.thumbCache.set(key, "err");
      }
    };
    img.onerror = () => puState.thumbCache.set(key, "err");
    img.src = `/thumb/${key}`;
    return null;
  }

  function resizeCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(260, Math.round(rect.width));
    const h = Math.max(260, Math.round(rect.height));
    const tw = Math.round(w * dpr), th = Math.round(h * dpr);
    if (canvas.width !== tw || canvas.height !== th) { canvas.width = tw; canvas.height = th; }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function projectPoint(x, y, z, w, h, cam) {
    const px = x - cam.tx, py = y - cam.ty, pz = z - cam.tz;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const x1 = px * cy - pz * sy;
    const z1 = px * sy + pz * cy;
    const y2 = py * cp - z1 * sp;
    const z2 = py * sp + z1 * cp;
    const fov = 3.1;
    const denom = fov + z2;
    if (denom <= 0.2) return null;
    const persp = fov / denom;
    const base = Math.min(w, h) * 0.43 * cam.zoom;
    return { sx: w * 0.5 + x1 * base * persp, sy: h * 0.5 - y2 * base * persp, depth: z2, persp };
  }

  function panCamera(dx, dy, w, h) {
    const cam = puState.cam;
    const base = Math.min(w, h) * 0.43 * cam.zoom;
    const wdx = -dx / Math.max(60, base), wdy = dy / Math.max(60, base);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    cam.tx = Math.max(-1.6, Math.min(1.6, cam.tx + wdx * cy + wdy * sy * sp));
    cam.ty = Math.max(-1.6, Math.min(1.6, cam.ty + wdy * cp));
    cam.tz = Math.max(-1.6, Math.min(1.6, cam.tz + wdx * -sy + wdy * cy * sp));
    cam.fly = null;
  }

  function flyTo(node, zoom = null) {
    puState.cam.fly = {
      tx: node.x, ty: node.y, tz: node.z,
      zoom: zoom ?? Math.max(puState.cam.zoom, 1.85),
      yaw: null, pitch: null,
    };
    puState.cam.vyaw = 0; puState.cam.vpitch = 0;
  }

  function resetCamera() {
    puState.cam.fly = {
      tx: 0, ty: 0, tz: 0,
      zoom: puState.sub === "radar" ? 1.08 : 1.05,
      yaw: 0.48, pitch: 0.24,
    };
    puState.cam.vyaw = 0; puState.cam.vpitch = 0;
  }

  function cardBorderColor(node, yearRange, selNode) {
    if (puState.sub === "radar") {
      if (node.is_target) return "#ffffff";
      if (puState.colorLens === "era") return eraColor(node.year, yearRange);
      if (puState.colorLens === "size") return sizeColor(node.face_count);
      if (puState.colorLens === "album") return hashColor(node.album_name);
      return distColor(node.cosine_dist ?? 0.5);
    }
    if (puState.colorLens === "distance" && selNode && selNode.media_id !== node.media_id) {
      const nb = (selNode.top_neighbors || []).find(x => x.media_id === node.media_id);
      if (nb) return distColor(nb.cosine_dist);
      return "#334155";
    }
    if (puState.colorLens === "album") return hashColor(node.album_name);
    if (puState.colorLens === "size") return sizeColor(node.face_count);
    return eraColor(node.year, yearRange);
  }

  function drawAxesAndRings(ctx, w, h, cam, dark) {
    const isRadar = puState.sub === "radar";
    if (puState.showAxes) {
      const axes = [
        [[-1.1, 0, 0], [1.1, 0, 0], "X"],
        [[0, -0.85, 0], [0, 0.85, 0], "Y"],
        [[0, 0, -1.1], [0, 0, 1.1], "Z"],
      ];
      ctx.save();
      ctx.font = "600 10px system-ui, sans-serif";
      for (const [a, b, lbl] of axes) {
        const pa = projectPoint(a[0], a[1], a[2], w, h, cam);
        const pb = projectPoint(b[0], b[1], b[2], w, h, cam);
        if (!pa || !pb) continue;
        ctx.strokeStyle = dark ? "rgba(148,163,184,0.12)" : "rgba(15,23,42,0.12)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
        ctx.fillStyle = dark ? "rgba(148,163,184,0.45)" : "rgba(15,23,42,0.45)";
        ctx.fillText(lbl, pb.sx + 4, pb.sy + 3);
      }
      ctx.restore();
    }

    const rings = isRadar
      ? [
          { r: 0.2, lbl: "d=0.20 • 80% • 37°", col: "52,211,153" },
          { r: 0.4, lbl: "d=0.40 • 60% • 53°", col: "56,189,248" },
          { r: 0.6, lbl: "d=0.60 • 40% • 66°", col: "251,191,36" },
          { r: 0.8, lbl: "d=0.80 • 20% • 78°", col: "244,63,94" },
        ]
      : [
          { r: 0.65, lbl: "", col: "56,189,248" },
          { r: 1.05, lbl: "", col: "167,139,250" },
        ];

    for (const rg of rings) {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= 72; i++) {
        const a = (i / 72) * Math.PI * 2;
        const p = projectPoint(Math.cos(a) * rg.r, 0, Math.sin(a) * rg.r, w, h, cam);
        if (!p) { started = false; continue; }
        if (!started) { ctx.moveTo(p.sx, p.sy); started = true; } else ctx.lineTo(p.sx, p.sy);
      }
      ctx.strokeStyle = dark ? `rgba(${rg.col},${isRadar ? 0.28 : 0.11})` : `rgba(${rg.col},${isRadar ? 0.45 : 0.22})`;
      ctx.lineWidth = isRadar ? 1.25 : 1;
      ctx.stroke();

      if (rg.lbl) {
        const lp = projectPoint(rg.r, 0, 0, w, h, cam);
        if (lp) {
          ctx.font = "600 10px system-ui, sans-serif";
          const tw = ctx.measureText(rg.lbl).width + 8;
          ctx.fillStyle = dark ? "rgba(4,8,18,0.82)" : "rgba(255,255,255,0.88)";
          ctx.beginPath();
          if (ctx.roundRect) ctx.roundRect(lp.sx - tw * 0.5, lp.sy - 8, tw, 15, 7);
          else ctx.rect(lp.sx - tw * 0.5, lp.sy - 8, tw, 15);
          ctx.fill();
          ctx.fillStyle = `rgb(${rg.col})`;
          ctx.textAlign = "center";
          ctx.textBaseline = "middle";
          ctx.fillText(rg.lbl, lp.sx, lp.sy - 0.5);
        }
      }
    }
  }

  function renderFrame(canvas) {
    const isRadar = puState.sub === "radar";
    const data = isRadar ? puState.radarData : puState.cosmosData;
    const { ctx, w, h } = resizeCanvas(canvas);
    const cam = puState.cam;
    const dark = isDark();

    // Deep cosmic backdrop (static — never spins unless user enables Drift!)
    if (dark) {
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.48, 24, w * 0.5, h * 0.5, Math.max(w, h) * 0.8);
      bg.addColorStop(0, "#0b1224");
      bg.addColorStop(0.55, "#050914");
      bg.addColorStop(1, "#020308");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      const nx = w * (0.28 + Math.sin(cam.yaw * 0.6) * 0.05);
      const ny = h * (0.36 + Math.cos(cam.pitch * 0.6) * 0.04);
      const neb = ctx.createRadialGradient(nx, ny, 10, nx, ny, Math.min(w, h) * 0.48);
      neb.addColorStop(0, "rgba(14,165,233,0.08)");
      neb.addColorStop(1, "rgba(14,165,233,0)");
      ctx.fillStyle = neb;
      ctx.fillRect(0, 0, w, h);

      const nx2 = w * (0.74 - Math.sin(cam.yaw * 0.5) * 0.05);
      const ny2 = h * (0.62 - Math.cos(cam.pitch * 0.5) * 0.04);
      const neb2 = ctx.createRadialGradient(nx2, ny2, 10, nx2, ny2, Math.min(w, h) * 0.48);
      neb2.addColorStop(0, "rgba(244,114,182,0.07)");
      neb2.addColorStop(1, "rgba(244,114,182,0)");
      ctx.fillStyle = neb2;
      ctx.fillRect(0, 0, w, h);

      for (const s of getAmbientStars()) {
        const sx = (((s.x + cam.yaw * s.p) % 1) + 1) % 1;
        const sy = (((s.y + cam.pitch * s.p) % 1) + 1) % 1;
        ctx.fillStyle = `rgba(226,232,240,${s.a.toFixed(2)})`;
        ctx.fillRect(sx * w, sy * h, s.r, s.r);
      }
    } else {
      ctx.fillStyle = "#eef2f7";
      ctx.fillRect(0, 0, w, h);
    }

    if (!data) return;
    drawAxesAndRings(ctx, w, h, cam, dark);

    // Extra real photos as faint cosmic sparks in Cosmos mode
    if (!isRadar && data.stars && data.stars.length) {
      ctx.fillStyle = dark ? "rgba(148,163,184,0.34)" : "rgba(71,85,105,0.22)";
      for (const st of data.stars) {
        const p = projectPoint(st[0], st[1], st[2], w, h, cam);
        if (!p || p.sx < -4 || p.sx > w + 4 || p.sy < -4 || p.sy > h + 4) continue;
        const r = Math.max(0.8, Math.min(2.2, 1.4 * p.persp));
        ctx.fillRect(p.sx - r * 0.5, p.sy - r * 0.5, r, r);
      }
    }

    const allNodes = isRadar ? [data.target, ...data.nodes] : data.nodes;
    const nodeById = new Map(allNodes.map(n => [n.media_id, n]));
    const selNode = nodeById.get(puState.selectedId) || (isRadar ? data.target : null);
    const hovNode = nodeById.get(puState.hoveredId) || null;
    const yearRange = (isRadar ? (puState.cosmosData && puState.cosmosData.year_range) : data.year_range) || [null, null];

    const projected = [];
    const projMap = new Map();
    for (const n of allNodes) {
      const p = projectPoint(n.x, n.y, n.z, w, h, cam);
      if (!p || p.sx < -90 || p.sx > w + 90 || p.sy < -90 || p.sy > h + 90) continue;
      const baseLong = n.is_target ? 54 : (isRadar ? 34 : 28 + Math.min(14, n.face_count * 2.2));
      const longSide = Math.max(13, Math.min(96, baseLong * p.persp * Math.pow(Math.max(0.55, cam.zoom), 0.72)));
      const ar = n.aspect || 1;
      const cw = ar >= 1 ? longSide : Math.max(10, longSide * ar);
      const ch = ar >= 1 ? Math.max(10, longSide / ar) : longSide;
      const entry = { node: n, id: n.media_id, sx: p.sx, sy: p.sy, depth: p.depth, persp: p.persp, cw, ch };
      projected.push(entry);
      projMap.set(n.media_id, entry);
    }

    // Laser ruler beams (true 512-D distance & angle!)
    const activeLinks = new Set();
    if (puState.linkMode !== "off") {
      if (isRadar) {
        const tp = projMap.get(data.target.media_id);
        const focus = hovNode && hovNode.media_id !== data.target.media_id ? hovNode : (selNode && selNode.media_id !== data.target.media_id ? selNode : null);
        if (tp && focus) {
          const fp = projMap.get(focus.media_id);
          if (fp) {
            activeLinks.add(focus.media_id);
            const col = distColor(focus.cosine_dist);
            ctx.save();
            ctx.strokeStyle = col;
            ctx.lineWidth = 2.4;
            ctx.beginPath(); ctx.moveTo(tp.sx, tp.sy); ctx.lineTo(fp.sx, fp.sy); ctx.stroke();
            const mx = (tp.sx + fp.sx) * 0.5, my = (tp.sy + fp.sy) * 0.5;
            const lbl = `d=${focus.cosine_dist.toFixed(3)} • ${Math.round(focus.sim * 100)}% • ${focus.angle_deg}°`;
            ctx.font = "700 11px system-ui, sans-serif";
            const tw = ctx.measureText(lbl).width + 14;
            ctx.fillStyle = dark ? "rgba(4,8,18,0.92)" : "rgba(255,255,255,0.95)";
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(mx - tw * 0.5, my - 10, tw, 20, 10);
            else ctx.rect(mx - tw * 0.5, my - 10, tw, 20);
            ctx.fill();
            ctx.fillStyle = col; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(lbl, mx, my);
            ctx.restore();
          }
        }
      } else if (selNode) {
        const sp = projMap.get(selNode.media_id);
        if (sp) {
          for (const nb of selNode.top_neighbors || []) {
            const np = projMap.get(nb.media_id);
            if (!np) continue;
            activeLinks.add(nb.media_id);
            const col = distColor(nb.cosine_dist);
            ctx.save();
            ctx.strokeStyle = col;
            ctx.lineWidth = Math.max(1.2, 2.6 - nb.cosine_dist * 1.4);
            ctx.globalAlpha = hovNode && hovNode.media_id === nb.media_id ? 1 : 0.72;
            ctx.beginPath(); ctx.moveTo(sp.sx, sp.sy); ctx.lineTo(np.sx, np.sy); ctx.stroke();
            const mx = (sp.sx + np.sx) * 0.5, my = (sp.sy + np.sy) * 0.5;
            const lbl = `${Math.round(nb.sim * 100)}% • ${nb.angle_deg}°`;
            ctx.font = "700 10px system-ui, sans-serif";
            const tw = ctx.measureText(lbl).width + 10;
            ctx.fillStyle = dark ? "rgba(4,8,18,0.88)" : "rgba(255,255,255,0.94)";
            ctx.beginPath();
            if (ctx.roundRect) ctx.roundRect(mx - tw * 0.5, my - 8, tw, 16, 8);
            else ctx.rect(mx - tw * 0.5, my - 8, tw, 16);
            ctx.fill();
            ctx.fillStyle = col; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(lbl, mx, my);
            ctx.restore();
          }
        }
      } else if (puState.linkMode === "strong") {
        const seen = new Set();
        for (const n of allNodes) {
          const pa = projMap.get(n.media_id);
          if (!pa) continue;
          for (const nb of n.top_neighbors || []) {
            if (nb.sim < 0.62) continue;
            const k = n.media_id < nb.media_id ? `${n.media_id}:${nb.media_id}` : `${nb.media_id}:${n.media_id}`;
            if (seen.has(k)) continue;
            seen.add(k);
            const pb = projMap.get(nb.media_id);
            if (!pb) continue;
            ctx.strokeStyle = dark ? "rgba(56,189,248,0.22)" : "rgba(14,116,144,0.20)";
            ctx.lineWidth = 1.1;
            ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
          }
        }
      }
    }

    projected.sort((a, b) => b.depth - a.depth);
    canvas._puHits = projected;

    const focusActive = puState.selectedId != null && !isRadar;
    for (const p of projected) {
      const n = p.node;
      const isSel = n.media_id === puState.selectedId || !!n.is_target;
      const isHov = n.media_id === puState.hoveredId;
      const isNbr = activeLinks.has(n.media_id);
      const scale = isSel ? 1.24 : (isHov ? 1.16 : 1.0);
      const dw = p.cw * scale, dh = p.ch * scale;
      const x0 = p.sx - dw * 0.5, y0 = p.sy - dh * 0.5;
      const borderCol = cardBorderColor(n, yearRange, selNode);
      const alpha = focusActive && !isSel && !isHov && !isNbr ? 0.34 : Math.max(0.55, Math.min(1, 1.04 - p.depth * 0.22));

      ctx.save();
      ctx.globalAlpha = alpha;

      // Subtle card halo when focused/hovered
      if ((isSel || isHov || isNbr) && dark) {
        ctx.shadowColor = isSel ? "#38bdf8" : borderCol;
        ctx.shadowBlur = isSel ? 22 : 12;
      }

      const sprite = getThumbSprite(n.media_id);
      const rad = Math.min(8, dw * 0.14, dh * 0.14);
      if (sprite) {
        ctx.drawImage(sprite.canvas, x0, y0, dw, dh);
      } else {
        ctx.fillStyle = dark ? "#1e293b" : "#cbd5e1";
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x0, y0, dw, dh, rad);
        else ctx.rect(x0, y0, dw, dh);
        ctx.fill();
      }
      ctx.shadowBlur = 0;

      ctx.strokeStyle = isSel ? "#ffffff" : (isHov ? "#e0f2fe" : borderCol);
      ctx.lineWidth = isSel ? 2.6 : (isHov || isNbr ? 2.1 : 1.3);
      ctx.beginPath();
      if (ctx.roundRect) ctx.roundRect(x0, y0, dw, dh, rad);
      else ctx.rect(x0, y0, dw, dh);
      ctx.stroke();

      // Tiny face-count pill on multi-face photos (proves ALL faces are represented!)
      if (dw >= 26 && n.face_count >= 2) {
        const badge = `${n.face_count}`;
        ctx.font = "700 9.5px system-ui, sans-serif";
        ctx.fillStyle = "rgba(2,6,23,0.82)";
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(x0 + dw - 16, y0 + 2, 14, 13, 6);
        else ctx.rect(x0 + dw - 16, y0 + 2, 14, 13);
        ctx.fill();
        ctx.fillStyle = "#fde68a";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(badge, x0 + dw - 9, y0 + 8.5);
      }
      if (dw >= 24 && n.is_video) {
        ctx.fillStyle = "rgba(251,191,36,0.92)";
        ctx.beginPath();
        ctx.arc(x0 + 8, y0 + 8, 5, 0, Math.PI * 2);
        ctx.fill();
      }

      if (puState.showLabels || isSel || isHov) {
        const lbl = isRadar && !n.is_target
          ? `d=${n.cosine_dist.toFixed(2)} • ${Math.round(n.sim * 100)}%`
          : (n.year ? `${n.year} • ${n.face_count}f` : `${n.face_count}f`);
        ctx.font = "600 10px system-ui, sans-serif";
        const tw = ctx.measureText(lbl).width + 8;
        ctx.fillStyle = dark ? "rgba(4,8,18,0.82)" : "rgba(255,255,255,0.9)";
        ctx.beginPath();
        if (ctx.roundRect) ctx.roundRect(p.sx - tw * 0.5, y0 + dh + 3, tw, 14, 7);
        else ctx.rect(p.sx - tw * 0.5, y0 + dh + 3, tw, 14);
        ctx.fill();
        ctx.fillStyle = dark ? "#e2e8f0" : "#0f172a";
        ctx.textAlign = "center"; ctx.textBaseline = "middle";
        ctx.fillText(lbl, p.sx, y0 + dh + 10);
      }

      ctx.restore();
    }
  }

  function buildInspectorHtml() {
    const esc = puState.esc;
    const isRadar = puState.sub === "radar";
    const data = isRadar ? puState.radarData : puState.cosmosData;
    if (!data) return "";
    const allNodes = isRadar ? [data.target, ...data.nodes] : data.nodes;
    const nodeById = new Map(allNodes.map(n => [n.media_id, n]));
    const sel = nodeById.get(puState.selectedId) || (isRadar ? data.target : null);

    if (!sel) {
      return `
        <div class="fu-card">
          <div class="fu-eyebrow">3D PHOTO UNIVERSE</div>
          <strong style="font-size:15.5px">${data.total_indexed_photos.toLocaleString()} face-indexed photos</strong>
          <div class="fu-muted">Showing ${data.nodes.length} real photos (+${(data.stars || []).length} sparks) using <strong>ALL ${data.total_faces.toLocaleString()} face vectors</strong> — never just one main face!</div>
          <div class="fu-stat-grid">
            <div><span>Fidelity r</span><strong style="color:${data.distance_fidelity >= 0.5 ? "#34d399" : "#fbbf24"}">${data.distance_fidelity}</strong></div>
            <div><span>Layout</span><strong>${data.layout === "umap" ? "k-NN" : "PCA"}</strong></div>
            <div><span>Build</span><strong>${data.compute_ms}ms</strong></div>
          </div>
          <div class="fu-tip-list">
            <div>• <strong>Click</strong> any photo to measure exact 512-D distance &amp; angle</div>
            <div>• <strong>Double-click</strong> to launch <strong>Exact Distance Radar</strong> across all ${data.total_indexed_photos.toLocaleString()} photos</div>
            <div>• <strong>Static by default</strong> — drags &amp; scrolls only when you move it</div>
          </div>
        </div>
      `;
    }

    const facesStrip = (sel.faces || []).map(f => `
      <button class="pu-face-pill" data-pu-person="${f.person_id || ""}" title="${esc(f.person_name)}">
        <img src="/face/${f.face_id}" alt=""/>
        <span>${esc(f.person_name).slice(0, 10)}</span>
      </button>`).join("");

    const compareHtml = puState.compareData && puState.compareData.media_a === sel.media_id ? `
      <div class="fu-card">
        <div class="fu-eyebrow">EXACT FACE-TO-FACE RULER</div>
        <div class="fu-muted">${esc(puState.compareData.file_a)} (${puState.compareData.face_count_a}f) ↔ ${esc(puState.compareData.file_b)} (${puState.compareData.face_count_b}f)</div>
        <div class="fu-stat-grid">
          <div><span>Dist d</span><strong style="color:${distColor(puState.compareData.cosine_dist)}">${puState.compareData.cosine_dist.toFixed(3)}</strong></div>
          <div><span>Angle θ</span><strong>${puState.compareData.angle_deg}°</strong></div>
          <div><span>Chord</span><strong>${puState.compareData.chord_dist.toFixed(3)}</strong></div>
        </div>
        <div class="fu-list" style="max-height:170px">
          ${(puState.compareData.matched_pairs || []).map(mp => `
            <div class="pu-cmp-row">
              <img src="/face/${mp.face_a}" alt=""/>
              <div class="pu-cmp-mid"><strong style="color:${distColor(1 - mp.sim)}">${Math.round(mp.sim * 100)}%</strong><span>${mp.angle_deg}°</span></div>
              <img src="/face/${mp.face_b}" alt=""/>
            </div>`).join("")}
        </div>
      </div>` : "";

    const nbrs = isRadar && sel.is_target
      ? data.nodes.slice(0, 10).map(n => ({ ...n, ref: n }))
      : (sel.top_neighbors || []).map(nb => ({ ...nb, ref: nodeById.get(nb.media_id) })).filter(x => x.ref);

    return `
      <div class="fu-card">
        <div class="pu-hero-photo"><img src="/thumb/${sel.media_id}" alt="${esc(sel.file_name)}"/></div>
        <strong style="font-size:13.5px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(sel.file_name)}</strong>
        <div class="fu-muted">${esc(sel.album_name)} • ${sel.year || "—"} • ${sel.face_count} face(s)${sel.is_video ? " • Video" : ""}</div>
        ${isRadar && !sel.is_target ? `
          <div class="fu-stat-grid">
            <div><span>Dist d</span><strong style="color:${distColor(sel.cosine_dist)}">${sel.cosine_dist.toFixed(3)}</strong></div>
            <div><span>Angle θ</span><strong>${sel.angle_deg}°</strong></div>
            <div><span>Chord</span><strong>${sel.chord_dist.toFixed(3)}</strong></div>
          </div>` : ""}
        <div class="fu-btn-row">
          <button class="btn btn-primary btn-sm" id="puOpenFullBtn">Open Photo</button>
          ${isRadar && sel.is_target
            ? `<button class="btn btn-sm" id="puBackCosmosBtn">← Cosmos</button>`
            : `<button class="btn btn-sm" id="puRadarBtn">◎ Exact Radar</button>`}
        </div>
      </div>
      <div class="fu-card">
        <div class="fu-eyebrow">ALL FACES IN THIS PHOTO (${sel.face_count})</div>
        <div class="pu-faces-grid">${facesStrip || `<span class="fu-muted">No faces</span>`}</div>
      </div>
      ${compareHtml}
      ${nbrs.length ? `<div class="fu-card"><div class="fu-eyebrow">${isRadar && sel.is_target ? "CLOSEST IN ENTIRE LIBRARY" : "CLOSEST BY REAL DISTANCE"}</div><div class="fu-list">${nbrs.map(x => `
        <div class="fu-row-wrap">
          <button class="fu-row" data-pu-fly="${x.ref.media_id}">
            <img src="/thumb/${x.ref.media_id}" style="border-radius:6px" alt=""/>
            <div class="fu-row-main"><strong>${esc(x.ref.file_name)}</strong><span>d=${x.cosine_dist.toFixed(3)} • ${x.angle_deg}° • ${x.shared_people_count} shared</span></div>
            <span class="fu-badge" style="color:${distColor(x.cosine_dist)}">${Math.round(x.sim * 100)}%</span>
          </button>
          ${sel.media_id !== x.ref.media_id ? `<div class="fu-mini-actions"><button class="btn btn-sm" data-pu-cmp="${x.ref.media_id}">Compare Faces</button></div>` : ""}
        </div>`).join("")}</div></div>` : ""}
    `;
  }

  async function renderPhotoUniverse(root, mySeq, isCurrentSeq, hooks) {
    Object.assign(puState, hooks);
    stopAnim();
    const esc = puState.esc;

    try {
      if (puState.sub === "radar" && puState.targetMediaId) {
        puState.radarData = await puState.api(`/api/photo-universe/radar/${puState.targetMediaId}?limit=${puState.radarLimit}`);
      } else {
        puState.sub = "cosmos";
        const qp = new URLSearchParams({
          max_photos: String(puState.maxPhotos),
          group_filter: puState.groupFilter,
          album: puState.album,
          layout: puState.layout,
        });
        if (puState.yearFilter !== "all") {
          qp.set("year_from", puState.yearFilter);
          qp.set("year_to", puState.yearFilter);
        }
        puState.cosmosData = await puState.api(`/api/photo-universe/cosmos?${qp.toString()}`);
      }
    } catch (e) {
      if (!isCurrentSeq()) return;
      root.innerHTML = `<div class="empty-state"><h3>Photo Universe unavailable</h3><p>${esc(e.message)}</p></div>`;
      return;
    }
    if (!isCurrentSeq()) return;

    const isRadar = puState.sub === "radar";
    const data = isRadar ? puState.radarData : puState.cosmosData;
    const albums = (puState.cosmosData && puState.cosmosData.albums) || [];
    const yr = (puState.cosmosData && puState.cosmosData.year_range) || [null, null];
    const yearOpts = [];
    if (yr[0] != null && yr[1] != null) {
      for (let y = yr[1]; y >= yr[0]; y--) yearOpts.push(y);
    }

    root.innerHTML = `
      <div class="pu-shell">
        <div class="pu-stage" id="puStage">
          <canvas class="pu-canvas" id="puCanvas"></canvas>

          <div class="fu-hud-top">
            ${isRadar ? `
              <button class="fu-pill active" id="puTopBackPill">← Back to Cosmos</button>
              <span class="fu-pill" style="cursor:default">Exact Metric Radar • Center = Target • Radius = real distance d (1 − sim) across ${data.searched_photos.toLocaleString()} photos</span>
            ` : `
              <select class="fu-pill-select" id="puGroupSel">
                <option value="all" ${puState.groupFilter === "all" ? "selected" : ""}>All photos</option>
                <option value="solo" ${puState.groupFilter === "solo" ? "selected" : ""}>Solo (1 face)</option>
                <option value="duo" ${puState.groupFilter === "duo" ? "selected" : ""}>Duo (2 faces)</option>
                <option value="group" ${puState.groupFilter === "group" ? "selected" : ""}>Group (3+)</option>
                <option value="video" ${puState.groupFilter === "video" ? "selected" : ""}>Videos</option>
              </select>
              <select class="fu-pill-select" id="puAlbumSel" style="max-width:170px">
                <option value="">All albums</option>
                ${albums.map(a => `<option value="${esc(a)}" ${puState.album === a ? "selected" : ""}>${esc(a)}</option>`).join("")}
              </select>
              <select class="fu-pill-select" id="puYearSel">
                <option value="all">All years</option>
                ${yearOpts.map(y => `<option value="${y}" ${String(puState.yearFilter) === String(y) ? "selected" : ""}>${y}</option>`).join("")}
              </select>
              <select class="fu-pill-select" id="puMaxSel">
                ${[120, 220, 320, 420].map(v => `<option value="${v}" ${puState.maxPhotos === v ? "selected" : ""}>${v} photos</option>`).join("")}
              </select>
              <select class="fu-pill-select" id="puLayoutSel">
                <option value="umap" ${puState.layout === "umap" ? "selected" : ""}>k-NN Space</option>
                <option value="pca" ${puState.layout === "pca" ? "selected" : ""}>Linear PCA</option>
              </select>
            `}
            <span style="flex:1"></span>
            <button class="fu-pill active" id="puFullscreenBtn" title="Shortcut: F">⛶ Fullscreen</button>
          </div>

          <div class="fu-hud-bottom">
            <div class="fu-pill-group">
              <button class="fu-pill ${puState.colorLens === "era" ? "active" : ""}" data-pu-lens="era">Era</button>
              <button class="fu-pill ${puState.colorLens === "album" ? "active" : ""}" data-pu-lens="album">Album</button>
              <button class="fu-pill ${puState.colorLens === "size" ? "active" : ""}" data-pu-lens="size">Group Size</button>
              <button class="fu-pill ${puState.colorLens === "distance" ? "active" : ""}" data-pu-lens="distance">Distance</button>
            </div>
            <div class="fu-pill-group">
              <button class="fu-pill ${puState.linkMode === "off" ? "active" : ""}" data-pu-link="off">Links Off</button>
              <button class="fu-pill ${puState.linkMode === "ruler" ? "active" : ""}" data-pu-link="ruler">Ruler</button>
              ${!isRadar ? `<button class="fu-pill ${puState.linkMode === "strong" ? "active" : ""}" data-pu-link="strong">Strong</button>` : ""}
            </div>
            <div class="fu-pill-group">
              <button class="fu-pill ${puState.showAxes ? "active" : ""}" id="puAxesBtn">Axes</button>
              <button class="fu-pill ${puState.showLabels ? "active" : ""}" id="puLabelsBtn">Labels</button>
              <button class="fu-pill ${puState.autoDrift ? "active" : ""}" id="puDriftBtn">Drift</button>
              <button class="fu-pill" id="puResetBtn" title="Shortcut: R">Reset</button>
            </div>
          </div>

          <div class="fu-tooltip" id="puTip"></div>
        </div>

        <aside class="fu-inspector" id="puInsp">${buildInspectorHtml()}</aside>
      </div>
    `;

    const stage = document.getElementById("puStage");
    const canvas = document.getElementById("puCanvas");
    const tip = document.getElementById("puTip");
    const insp = document.getElementById("puInsp");
    puState._activeCanvas = canvas;

    function refreshInsp() {
      if (!insp) return;
      insp.innerHTML = buildInspectorHtml();
      bindInsp();
    }

    function launchRadar(mid) {
      puState.sub = "radar";
      puState.targetMediaId = mid;
      puState.selectedId = mid;
      puState.compareData = null;
      puState.cam.tx = 0; puState.cam.ty = 0; puState.cam.tz = 0; puState.cam.zoom = 1.08; puState.cam.fly = null;
      puState.renderApp();
    }

    function backToCosmos() {
      puState.sub = "cosmos";
      puState.targetMediaId = null;
      puState.compareData = null;
      puState.cam.tx = 0; puState.cam.ty = 0; puState.cam.tz = 0; puState.cam.zoom = 1.05; puState.cam.fly = null;
      puState.renderApp();
    }

    function toggleFullscreen() {
      if (!stage) return;
      if (document.fullscreenElement === stage) {
        document.exitFullscreen().catch(() => {});
      } else if (stage.classList.contains("pu-fullscreen")) {
        stage.classList.remove("pu-fullscreen");
      } else if (stage.requestFullscreen) {
        stage.requestFullscreen().catch(() => stage.classList.add("pu-fullscreen"));
      } else {
        stage.classList.add("pu-fullscreen");
      }
    }

    function bindInsp() {
      if (!insp) return;
      const b = id => document.getElementById(id);
      if (b("puOpenFullBtn")) b("puOpenFullBtn").onclick = () => {
        const list = isRadar ? [data.target, ...data.nodes] : data.nodes;
        const n = list.find(x => x.media_id === (puState.selectedId ?? (isRadar ? data.target.media_id : null)));
        if (n) puState.openMediaById(n);
      };
      if (b("puRadarBtn")) b("puRadarBtn").onclick = () => { if (puState.selectedId) launchRadar(puState.selectedId); };
      if (b("puBackCosmosBtn")) b("puBackCosmosBtn").onclick = backToCosmos;
      insp.querySelectorAll("[data-pu-person]").forEach(btn => {
        btn.onclick = () => { const pid = +btn.dataset.puPerson; if (pid > 0) puState.openPerson(pid); };
      });
      insp.querySelectorAll("[data-pu-fly]").forEach(btn => {
        btn.onclick = () => {
          const mid = +btn.dataset.puFly;
          const list = isRadar ? [data.target, ...data.nodes] : data.nodes;
          const t = list.find(x => x.media_id === mid);
          if (t) { puState.selectedId = mid; flyTo(t, 1.9); refreshInsp(); }
        };
      });
      insp.querySelectorAll("[data-pu-cmp]").forEach(btn => {
        btn.onclick = () => puState.safeAction(async () => {
          const a = puState.selectedId ?? (isRadar ? data.target.media_id : null);
          const bId = +btn.dataset.puCmp;
          if (!a || !bId) return;
          puState.compareData = await puState.api(`/api/photo-universe/compare?media_a=${a}&media_b=${bId}`);
          refreshInsp();
        });
      });
    }

    // Wire HUD controls
    const bp = document.getElementById("puTopBackPill"); if (bp) bp.onclick = backToCosmos;
    const gs = document.getElementById("puGroupSel"); if (gs) gs.onchange = e => { puState.groupFilter = e.target.value; puState.selectedId = null; puState.renderApp(); };
    const als = document.getElementById("puAlbumSel"); if (als) als.onchange = e => { puState.album = e.target.value; puState.selectedId = null; puState.renderApp(); };
    const ys = document.getElementById("puYearSel"); if (ys) ys.onchange = e => { puState.yearFilter = e.target.value; puState.selectedId = null; puState.renderApp(); };
    const ms = document.getElementById("puMaxSel"); if (ms) ms.onchange = e => { puState.maxPhotos = +e.target.value; puState.renderApp(); };
    const ls = document.getElementById("puLayoutSel"); if (ls) ls.onchange = e => { puState.layout = e.target.value; puState.renderApp(); };
    const fsBtn = document.getElementById("puFullscreenBtn"); if (fsBtn) fsBtn.onclick = toggleFullscreen;
    puState._fsHandler = () => {
      if (fsBtn) fsBtn.textContent = document.fullscreenElement === stage ? "✕ Exit Fullscreen" : "⛶ Fullscreen";
    };
    document.addEventListener("fullscreenchange", puState._fsHandler);

    root.querySelectorAll("[data-pu-lens]").forEach(btn => btn.onclick = () => {
      puState.colorLens = btn.dataset.puLens;
      root.querySelectorAll("[data-pu-lens]").forEach(b => b.classList.toggle("active", b === btn));
    });
    root.querySelectorAll("[data-pu-link]").forEach(btn => btn.onclick = () => {
      puState.linkMode = btn.dataset.puLink;
      root.querySelectorAll("[data-pu-link]").forEach(b => b.classList.toggle("active", b === btn));
    });
    const axBtn = document.getElementById("puAxesBtn"); if (axBtn) axBtn.onclick = () => { puState.showAxes = !puState.showAxes; axBtn.classList.toggle("active", puState.showAxes); };
    const lbBtn = document.getElementById("puLabelsBtn"); if (lbBtn) lbBtn.onclick = () => { puState.showLabels = !puState.showLabels; lbBtn.classList.toggle("active", puState.showLabels); };
    const drBtn = document.getElementById("puDriftBtn"); if (drBtn) drBtn.onclick = () => { puState.autoDrift = !puState.autoDrift; drBtn.classList.toggle("active", puState.autoDrift); };
    const rsBtn = document.getElementById("puResetBtn"); if (rsBtn) rsBtn.onclick = () => resetCamera();

    // Interactions (static until user interacts!)
    let dragging = false, panning = false, moved = false, lastX = 0, lastY = 0;
    canvas.oncontextmenu = ev => ev.preventDefault();
    canvas.onmousedown = ev => {
      const r = canvas.getBoundingClientRect();
      lastX = ev.clientX - r.left; lastY = ev.clientY - r.top;
      dragging = true; panning = ev.button === 2 || ev.shiftKey; moved = false;
      puState.cam.fly = null; puState.cam.vyaw = 0; puState.cam.vpitch = 0;
    };
    canvas.onmousemove = ev => {
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      if (dragging) {
        const dx = mx - lastX, dy = my - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        lastX = mx; lastY = my;
        if (panning) panCamera(dx, dy, r.width, r.height);
        else {
          puState.cam.yaw += dx * 0.0075;
          puState.cam.pitch = Math.max(-1.42, Math.min(1.42, puState.cam.pitch + dy * 0.0075));
          puState.cam.vyaw = dx * 0.004;
          puState.cam.vpitch = dy * 0.004;
        }
        return;
      }
      const hit = (canvas._puHits || []).slice().reverse().find(h => Math.abs(mx - h.sx) <= h.cw * 0.56 && Math.abs(my - h.sy) <= h.ch * 0.56);
      puState.hoveredId = hit ? hit.id : null;
      if (hit) {
        const n = hit.node;
        canvas.style.cursor = "pointer";
        const extra = isRadar && !n.is_target
          ? `d=${n.cosine_dist.toFixed(3)} • ${Math.round(n.sim * 100)}% • ${n.angle_deg}° • ${n.shared_people_count} shared`
          : `${n.album_name} • ${n.year || "—"} • ${n.face_count} face(s)`;
        tip.innerHTML = `<div style="display:flex;gap:8px;align-items:center"><img src="/thumb/${n.media_id}" style="width:46px;height:46px;border-radius:8px;object-fit:cover"/><div><strong>${esc(n.file_name)}</strong><div class="fu-muted">${esc(extra)}</div></div></div>`;
        tip.style.display = "block";
        tip.style.left = `${Math.min(r.width - 270, Math.max(10, mx + 14))}px`;
        tip.style.top = `${Math.min(r.height - 80, Math.max(10, my - 10))}px`;
      } else {
        canvas.style.cursor = "grab";
        tip.style.display = "none";
      }
    };
    puState._mouseupHandler = () => { dragging = false; panning = false; };
    window.addEventListener("mouseup", puState._mouseupHandler);

    canvas.onclick = ev => {
      if (moved) return;
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const hit = (canvas._puHits || []).slice().reverse().find(h => Math.abs(mx - h.sx) <= h.cw * 0.56 && Math.abs(my - h.sy) <= h.ch * 0.56);
      if (hit) {
        puState.selectedId = hit.id;
        puState.compareData = null;
        flyTo(hit.node, Math.max(puState.cam.zoom, 1.55));
      } else {
        puState.selectedId = isRadar ? data.target.media_id : null;
      }
      refreshInsp();
    };
    canvas.ondblclick = ev => {
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const hit = (canvas._puHits || []).slice().reverse().find(h => Math.abs(mx - h.sx) <= h.cw * 0.56 && Math.abs(my - h.sy) <= h.ch * 0.56);
      if (!hit) { resetCamera(); return; }
      if (isRadar && hit.node.is_target) puState.openMediaById(hit.node);
      else launchRadar(hit.id);
    };
    canvas.onwheel = ev => {
      ev.preventDefault();
      puState.cam.fly = null;
      puState.cam.zoom = Math.max(0.45, Math.min(5.5, puState.cam.zoom * (ev.deltaY < 0 ? 1.13 : 0.885)));
    };

    puState._keydownHandler = ev => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "f" || ev.key === "F") { toggleFullscreen(); }
      else if (ev.key === "r" || ev.key === "R") { resetCamera(); }
      else if (ev.key === " ") { ev.preventDefault(); puState.autoDrift = !puState.autoDrift; if (drBtn) drBtn.classList.toggle("active", puState.autoDrift); }
      else if (ev.key === "Escape") {
        if (stage && stage.classList.contains("pu-fullscreen")) { stage.classList.remove("pu-fullscreen"); return; }
        if (isRadar) backToCosmos();
        else if (puState.selectedId != null) { puState.selectedId = null; refreshInsp(); }
      }
    };
    window.addEventListener("keydown", puState._keydownHandler);

    bindInsp();

    const tick = () => {
      if (puState._activeCanvas !== canvas || !canvas.isConnected) { stopAnim(); return; }
      const cam = puState.cam;
      if (cam.fly) {
        const k = 0.13;
        cam.tx = lerp(cam.tx, cam.fly.tx, k);
        cam.ty = lerp(cam.ty, cam.fly.ty, k);
        cam.tz = lerp(cam.tz, cam.fly.tz, k);
        cam.zoom = lerp(cam.zoom, cam.fly.zoom, k);
        if (cam.fly.yaw != null) cam.yaw = lerp(cam.yaw, cam.fly.yaw, k);
        if (cam.fly.pitch != null) cam.pitch = lerp(cam.pitch, cam.fly.pitch, k);
        if (Math.abs(cam.tx - cam.fly.tx) < 0.004 && Math.abs(cam.ty - cam.fly.ty) < 0.004 && Math.abs(cam.tz - cam.fly.tz) < 0.004 && Math.abs(cam.zoom - cam.fly.zoom) < 0.01 && (cam.fly.yaw == null || Math.abs(cam.yaw - cam.fly.yaw) < 0.005)) {
          cam.fly = null;
        }
      } else if (!dragging) {
        cam.yaw += cam.vyaw;
        cam.pitch = Math.max(-1.42, Math.min(1.42, cam.pitch + cam.vpitch));
        cam.vyaw *= 0.88;
        cam.vpitch *= 0.88;
        if (puState.autoDrift && Math.abs(cam.vyaw) < 0.0004) {
          cam.yaw += 0.0014;
        }
      }
      renderFrame(canvas);
      puState.rafId = requestAnimationFrame(tick);
    };
    puState.rafId = requestAnimationFrame(tick);
  }

  window.DJPhotoUniverse = { render: renderPhotoUniverse, stop: stopAnim };
})();
