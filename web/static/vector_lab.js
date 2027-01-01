/* DJ Gallery — 3D Face Universe (100% Offline, Zero-Dependency Spatial Engine) */
(() => {
  const vlState = {
    mode: "universe", // "universe" | "raw_pca" | "raw_axes" | "face_radar" | "duplicates" | "histogram" | "network"
    sub: "cosmos", // "cosmos" | "island"
    rawMaxFaces: 650,
    rawDims: [0, 1, 2],
    rawPersonFilter: null,
    rawData: null,
    radarFaceId: null,
    radarLimit: 140,
    radarIncludeFar: false,
    faceRadarData: null,
    layout: "umap", // "umap" | "pca"
    colorLens: "identity", // "identity" | "era" | "tightness" | "video"
    linkMode: "similarity", // "off" | "similarity" | "together"
    minPhotos: 2,
    maxPeople: 240,
    netMaxPeople: 55,
    netKinds: { merge_candidate: true, borderline: false, weak: false, rejected: true },
    netPositions: null,
    selectedEdge: null,
    outlierThresh: null,
    showLabels: true,
    autoDrift: false, // stay still until user explicitly drags or enables Drift
    personId: null,
    selectedId: null,
    hoveredItem: null,
    searchQuery: "",

    // Duplicates view state
    dupMinPhotos: 10,
    dupMinSim: 0.70,
    selectedDupKeys: new Set(),
    lastMergeUndoable: false,

    // Cached API payloads
    universeData: null,
    islandData: null,
    galaxyData: null,
    dupData: null,
    histData: null,

    // 3D camera + smooth inertia + fly-to state
    cam: {
      yaw: 0.55,
      pitch: 0.28,
      zoom: 1.05,
      tx: 0,
      ty: 0,
      tz: 0,
      vyaw: 0,
      vpitch: 0,
      fly: null, // { tx, ty, tz, zoom, yaw?, pitch? }
    },

    // Runtime handles
    rafId: null,
    _mouseupHandler: null,
    _keydownHandler: null,
    _resizeObserver: null,
    _ambientStars: null,
    _activeCanvas: null,
    spriteCache: new Map(), // face_id -> HTMLCanvasElement (circular pre-baked) | "loading" | "err"
    rawCache: new Map(), // face_id -> HTMLImageElement

    // App hooks
    api: null,
    esc: null,
    showSnackbar: null,
    safeAction: null,
    refreshOverview: null,
    openPerson: null,
    openMediaById: null,
    getOverview: null,
    renderApp: null,
  };

  const PALETTE = [
    "#38bdf8", "#818cf8", "#f472b6", "#34d399", "#fbbf24",
    "#fb923c", "#a78bfa", "#2dd4bf", "#f87171", "#60a5fa",
  ];

  function colorForId(id) {
    return PALETTE[Math.abs(Number(id) || 0) % PALETTE.length];
  }

  function lerp(a, b, t) { return a + (b - a) * t; }

  function lerpRgb(c1, c2, t) {
    const k = Math.max(0, Math.min(1, t));
    return `rgb(${Math.round(lerp(c1[0], c2[0], k))},${Math.round(lerp(c1[1], c2[1], k))},${Math.round(lerp(c1[2], c2[2], k))})`;
  }

  function eraColor(year, range) {
    if (!year || !range || range[0] == null || range[1] == null) return "#64748b";
    const span = Math.max(1, range[1] - range[0]);
    const t = Math.max(0, Math.min(1, (year - range[0]) / span));
    // Oldest cyan -> middle violet -> newest warm gold
    if (t < 0.5) return lerpRgb([56, 189, 248], [167, 139, 250], t * 2);
    return lerpRgb([167, 139, 250], [251, 191, 36], (t - 0.5) * 2);
  }

  function simColor(sim, lo = 0.25, hi = 0.78) {
    const t = Math.max(0, Math.min(1, (sim - lo) / Math.max(0.01, hi - lo)));
    if (t < 0.5) return lerpRgb([248, 113, 113], [251, 191, 36], t * 2);
    return lerpRgb([251, 191, 36], [52, 211, 153], (t - 0.5) * 2);
  }

  function cssVar(name, fallback) {
    return getComputedStyle(document.documentElement).getPropertyValue(name).trim() || fallback;
  }

  function isDarkTheme() {
    return document.documentElement.getAttribute("data-theme") !== "light";
  }

  function stopAnim() {
    if (vlState.rafId) {
      cancelAnimationFrame(vlState.rafId);
      vlState.rafId = null;
    }
    if (vlState._mouseupHandler) {
      window.removeEventListener("mouseup", vlState._mouseupHandler);
      vlState._mouseupHandler = null;
    }
    if (vlState._keydownHandler) {
      window.removeEventListener("keydown", vlState._keydownHandler);
      vlState._keydownHandler = null;
    }
    if (vlState._resizeObserver) {
      vlState._resizeObserver.disconnect();
      vlState._resizeObserver = null;
    }
    vlState._activeCanvas = null;
  }

  function getAmbientStars() {
    if (vlState._ambientStars) return vlState._ambientStars;
    const arr = [];
    // Deterministic pseudo-random deep starfield
    let seed = 1337;
    const rnd = () => {
      seed = (seed * 1664525 + 1013904223) >>> 0;
      return seed / 4294967296;
    };
    for (let i = 0; i < 190; i++) {
      arr.push({
        x: rnd(),
        y: rnd(),
        r: 0.5 + rnd() * 1.4,
        a: 0.14 + rnd() * 0.45,
        phase: rnd() * Math.PI * 2,
        speed: 0.5 + rnd() * 1.4,
        parallax: 0.04 + rnd() * 0.14,
      });
    }
    vlState._ambientStars = arr;
    return arr;
  }

  function getFaceSprite(faceId) {
    if (!faceId) return null;
    const key = Number(faceId);
    const cached = vlState.spriteCache.get(key);
    if (cached === "loading" || cached === "err") return null;
    if (cached) return cached;

    if (vlState.spriteCache.size > 750) {
      // Keep memory bounded while scrolling massive galleries
      const firstKey = vlState.spriteCache.keys().next().value;
      vlState.spriteCache.delete(firstKey);
    }
    vlState.spriteCache.set(key, "loading");
    const img = new Image();
    img.decoding = "async";
    img.onload = () => {
      try {
        const size = 80;
        const off = document.createElement("canvas");
        off.width = size;
        off.height = size;
        const octx = off.getContext("2d");
        octx.beginPath();
        octx.arc(size / 2, size / 2, size / 2, 0, Math.PI * 2);
        octx.closePath();
        octx.clip();
        const iw = img.naturalWidth || size;
        const ih = img.naturalHeight || size;
        const scale = Math.max(size / iw, size / ih);
        const dw = iw * scale;
        const dh = ih * scale;
        octx.drawImage(img, (size - dw) / 2, (size - dh) / 2, dw, dh);
        vlState.spriteCache.set(key, off);
      } catch (_e) {
        vlState.spriteCache.set(key, "err");
      }
    };
    img.onerror = () => vlState.spriteCache.set(key, "err");
    img.src = `/face/${key}`;
    return null;
  }

  function resizeCanvas(canvas) {
    const rect = canvas.parentElement.getBoundingClientRect();
    const dpr = Math.min(2, window.devicePixelRatio || 1);
    const w = Math.max(240, Math.round(rect.width));
    const h = Math.max(240, Math.round(rect.height));
    const targetW = Math.round(w * dpr);
    const targetH = Math.round(h * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function projectPoint(x, y, z, w, h, cam) {
    const px = x - cam.tx;
    const py = y - cam.ty;
    const pz = z - cam.tz;
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    const x1 = px * cy - pz * sy;
    const z1 = px * sy + pz * cy;
    const y2 = py * cp - z1 * sp;
    const z2 = py * sp + z1 * cp;
    const fov = 3.2;
    const denom = fov + z2;
    if (denom <= 0.18) return null;
    const persp = fov / denom;
    const base = Math.min(w, h) * 0.42 * cam.zoom;
    return {
      sx: w * 0.5 + x1 * base * persp,
      sy: h * 0.5 - y2 * base * persp,
      depth: z2,
      persp,
    };
  }

  function panCameraByScreenDelta(dx, dy, w, h) {
    const cam = vlState.cam;
    const base = Math.min(w, h) * 0.42 * cam.zoom;
    const worldDx = -dx / Math.max(60, base);
    const worldDy = dy / Math.max(60, base);
    const cy = Math.cos(cam.yaw), sy = Math.sin(cam.yaw);
    const cp = Math.cos(cam.pitch), sp = Math.sin(cam.pitch);
    // Right vector in world coords = (cy, 0, -sy)
    cam.tx += worldDx * cy;
    cam.tz += worldDx * -sy;
    // Up vector in world coords = (sy*sp, cp, cy*sp)
    cam.tx += worldDy * sy * sp;
    cam.ty += worldDy * cp;
    cam.tz += worldDy * cy * sp;
    cam.tx = Math.max(-1.6, Math.min(1.6, cam.tx));
    cam.ty = Math.max(-1.6, Math.min(1.6, cam.ty));
    cam.tz = Math.max(-1.6, Math.min(1.6, cam.tz));
    cam.fly = null;
  }

  function flyToItem(item, zoomTarget = null, resetAngles = false) {
    vlState.cam.fly = {
      tx: item.x,
      ty: item.y,
      tz: item.z,
      zoom: zoomTarget ?? Math.max(vlState.cam.zoom, vlState.sub === "cosmos" ? 1.85 : 1.75),
      yaw: resetAngles ? 0.55 : null,
      pitch: resetAngles ? 0.28 : null,
    };
    vlState.cam.vyaw = 0;
    vlState.cam.vpitch = 0;
  }

  function resetCamera() {
    vlState.cam.fly = {
      tx: 0,
      ty: 0,
      tz: 0,
      zoom: vlState.sub === "cosmos" ? 1.05 : 1.12,
      yaw: 0.55,
      pitch: 0.28,
    };
    vlState.cam.vyaw = 0;
    vlState.cam.vpitch = 0;
  }

  function formatVideoTime(ms) {
    if (ms == null) return "";
    const total = Math.max(0, Math.floor(Number(ms) / 1000));
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${m}:${String(s).padStart(2, "0")}`;
  }

  function islandNodeColor(node, yearRange) {
    if (vlState.colorLens === "era") return eraColor(node.median_year, yearRange);
    if (vlState.colorLens === "tightness") return simColor(node.cohesion, 0.36, 0.80);
    if (vlState.colorLens === "video") {
      if (node.video_face_count > 0) return "#fbbf24";
      return simColor(node.avg_quality, 0.35, 0.82);
    }
    return colorForId(node.person_id);
  }

  function faceNodeColor(face, yearRange) {
    if (face.is_foreign) return "#f472b6";
    if (vlState.colorLens === "era") return eraColor(face.year, yearRange);
    if (vlState.colorLens === "tightness") return simColor(face.sim, 0.28, 0.82);
    if (vlState.colorLens === "video") return face.is_video ? "#fbbf24" : simColor(face.quality_score, 0.35, 0.82);
    return face.is_locked ? "#34d399" : "#38bdf8";
  }

  function drawOrbitalRings(ctx, w, h, cam, dark) {
    const rings = vlState.sub === "island"
      ? [{ r: 0.45, alpha: 0.14, color: "56,189,248" }, { r: 0.85, alpha: 0.20, color: "56,189,248" }, { r: 1.08, alpha: 0.16, color: "244,114,182" }]
      : [{ r: 0.72, alpha: 0.08, color: "56,189,248" }, { r: 1.15, alpha: 0.11, color: "129,140,248" }];
    for (const ring of rings) {
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= 72; i++) {
        const a = (i / 72) * Math.PI * 2;
        const p = projectPoint(Math.cos(a) * ring.r, 0, Math.sin(a) * ring.r, w, h, cam);
        if (!p) { started = false; continue; }
        if (!started) { ctx.moveTo(p.sx, p.sy); started = true; }
        else ctx.lineTo(p.sx, p.sy);
      }
      ctx.strokeStyle = dark
        ? `rgba(${ring.color},${ring.alpha})`
        : `rgba(30,64,175,${ring.alpha * 0.75})`;
      ctx.lineWidth = 1;
      ctx.stroke();
    }
  }

  function drawBackdrop(ctx, w, h, cam, nowSec, dark) {
    if (dark) {
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.46, 30, w * 0.5, h * 0.5, Math.max(w, h) * 0.78);
      bg.addColorStop(0, "#0b1429");
      bg.addColorStop(0.55, "#060b18");
      bg.addColorStop(1, "#02040a");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);

      // Subtle parallax nebula clouds
      const nx1 = w * (0.28 + Math.sin(cam.yaw * 0.7) * 0.06);
      const ny1 = h * (0.34 + Math.cos(cam.pitch * 0.7) * 0.05);
      const n1 = ctx.createRadialGradient(nx1, ny1, 10, nx1, ny1, Math.min(w, h) * 0.45);
      n1.addColorStop(0, "rgba(56,189,248,0.09)");
      n1.addColorStop(1, "rgba(56,189,248,0)");
      ctx.fillStyle = n1;
      ctx.fillRect(0, 0, w, h);

      const nx2 = w * (0.72 - Math.sin(cam.yaw * 0.5) * 0.06);
      const ny2 = h * (0.64 - Math.cos(cam.pitch * 0.5) * 0.05);
      const n2 = ctx.createRadialGradient(nx2, ny2, 10, nx2, ny2, Math.min(w, h) * 0.46);
      n2.addColorStop(0, "rgba(139,92,246,0.09)");
      n2.addColorStop(1, "rgba(139,92,246,0)");
      ctx.fillStyle = n2;
      ctx.fillRect(0, 0, w, h);

      // Twinkling parallax micro-stars
      const stars = getAmbientStars();
      for (const s of stars) {
        const ox = ((s.x + cam.yaw * s.parallax) % 1 + 1) % 1;
        const oy = ((s.y + cam.pitch * s.parallax) % 1 + 1) % 1;
        const twinkle = 0.72 + 0.28 * Math.sin(nowSec * s.speed + s.phase);
        ctx.fillStyle = `rgba(219,234,254,${(s.a * twinkle).toFixed(3)})`;
        ctx.beginPath();
        ctx.arc(ox * w, oy * h, s.r, 0, Math.PI * 2);
        ctx.fill();
      }
    } else {
      const bg = ctx.createRadialGradient(w * 0.5, h * 0.46, 30, w * 0.5, h * 0.5, Math.max(w, h) * 0.78);
      bg.addColorStop(0, "#f8fafc");
      bg.addColorStop(1, "#e2e8f0");
      ctx.fillStyle = bg;
      ctx.fillRect(0, 0, w, h);
    }
  }

  function renderUniverseFrame(canvas, nowSec) {
    const isCosmos = vlState.sub === "cosmos";
    const data = isCosmos ? vlState.universeData : vlState.islandData;
    const { ctx, w, h } = resizeCanvas(canvas);
    const cam = vlState.cam;
    const dark = isDarkTheme();

    drawBackdrop(ctx, w, h, cam, nowSec, dark);
    if (!data) return;

    drawOrbitalRings(ctx, w, h, cam, dark);

    // Real background dust stars (extra clusters projected into the same 3D basis)
    if (isCosmos && data.stars && data.stars.length) {
      ctx.fillStyle = dark ? "rgba(148,163,184,0.34)" : "rgba(71,85,105,0.22)";
      for (const st of data.stars) {
        const p = projectPoint(st[0], st[1], st[2], w, h, cam);
        if (!p || p.sx < -4 || p.sx > w + 4 || p.sy < -4 || p.sy > h + 4) continue;
        const sr = Math.max(0.7, Math.min(2.2, 1.35 * p.persp));
        ctx.fillRect(p.sx - sr * 0.5, p.sy - sr * 0.5, sr, sr);
      }
    }

    // Island glowing core beacon
    if (!isCosmos) {
      const cp = projectPoint(0, 0, 0, w, h, cam);
      if (cp) {
        const gr = Math.max(24, 65 * cp.persp * Math.min(1.5, cam.zoom));
        const grad = ctx.createRadialGradient(cp.sx, cp.sy, 2, cp.sx, cp.sy, gr);
        grad.addColorStop(0, dark ? "rgba(56,189,248,0.26)" : "rgba(14,165,233,0.20)");
        grad.addColorStop(1, "rgba(56,189,248,0)");
        ctx.fillStyle = grad;
        ctx.beginPath();
        ctx.arc(cp.sx, cp.sy, gr, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    const items = isCosmos
      ? data.nodes
      : [...data.faces, ...(data.neighbors || [])];
    const yearRange = data.year_range;

    const projMap = new Map();
    const projected = [];
    for (const it of items) {
      const p = projectPoint(it.x, it.y, it.z, w, h, cam);
      if (!p || p.sx < -60 || p.sx > w + 60 || p.sy < -60 || p.sy > h + 60) continue;
      const id = isCosmos ? it.person_id : it.face_id;
      const baseR = isCosmos
        ? Math.min(30, 8.5 + Math.sqrt(Math.max(1, it.photo_count)) * 1.45)
        : (it.is_foreign ? 14 : 11 + Math.max(0, it.quality_score || 0.5) * 7.5);
      const r = Math.max(4.2, Math.min(46, baseR * p.persp * Math.sqrt(Math.max(0.55, cam.zoom))));
      const entry = { item: it, id, sx: p.sx, sy: p.sy, depth: p.depth, persp: p.persp, r };
      projMap.set(id, entry);
      projected.push(entry);
    }

    const selId = vlState.selectedId;
    const hovId = vlState.hoveredItem ? (isCosmos ? vlState.hoveredItem.person_id : vlState.hoveredItem.face_id) : null;
    const focusId = selId ?? hovId;
    const activeNeighborIds = new Set();

    // Draw True 512-D similarity laser filaments OR Social Gravity co-occurrence arcs
    if (vlState.linkMode !== "off") {
      if (isCosmos && vlState.linkMode === "together") {
        const edges = data.co_edges || [];
        for (const e of edges) {
          const isFocusEdge = focusId != null && (e.a === focusId || e.b === focusId);
          if (focusId != null && !isFocusEdge) continue;
          if (focusId == null && e.count < 4) continue;
          const pa = projMap.get(e.a);
          const pb = projMap.get(e.b);
          if (!pa || !pb) continue;
          if (isFocusEdge) activeNeighborIds.add(e.a === focusId ? e.b : e.a);
          const alpha = isFocusEdge ? 0.85 : Math.min(0.42, 0.1 + e.count * 0.025);
          ctx.strokeStyle = `rgba(251,191,36,${alpha.toFixed(3)})`;
          ctx.lineWidth = isFocusEdge ? Math.min(4, 1.4 + Math.log2(e.count) * 0.65) : 1.1;
          // Gentle curved arc
          const mx = (pa.sx + pb.sx) * 0.5;
          const my = (pa.sy + pb.sy) * 0.5 - Math.min(40, Math.hypot(pa.sx - pb.sx, pa.sy - pb.sy) * 0.16);
          ctx.beginPath();
          ctx.moveTo(pa.sx, pa.sy);
          ctx.quadraticCurveTo(mx, my, pb.sx, pb.sy);
          ctx.stroke();
          if (isFocusEdge) {
            ctx.font = "600 10.5px system-ui, sans-serif";
            const txt = `${e.count} together`;
            const tw = ctx.measureText(txt).width + 10;
            ctx.fillStyle = dark ? "rgba(15,23,42,0.88)" : "rgba(255,255,255,0.92)";
            ctx.beginPath();
            ctx.roundRect(mx - tw * 0.5, my - 9, tw, 17, 9);
            ctx.fill();
            ctx.fillStyle = dark ? "#fde68a" : "#92400e";
            ctx.textAlign = "center";
            ctx.textBaseline = "middle";
            ctx.fillText(txt, mx, my);
          }
        }
      } else if (vlState.linkMode === "similarity") {
        if (focusId != null) {
          const src = projMap.get(focusId);
          if (src && src.item.top_neighbors) {
            for (const nb of src.item.top_neighbors) {
              const nid = isCosmos ? nb.person_id : nb.face_id;
              const dst = projMap.get(nid);
              if (!dst) continue;
              activeNeighborIds.add(nid);
              const col = nb.rejected ? "#f87171" : (nb.is_foreign ? "#f472b6" : simColor(nb.sim, 0.30, 0.80));
              ctx.save();
              ctx.strokeStyle = col;
              ctx.lineWidth = Math.max(1.3, 1.0 + nb.sim * 2.1);
              ctx.globalAlpha = 0.86;
              if (nb.rejected) ctx.setLineDash([5, 5]);
              ctx.beginPath();
              ctx.moveTo(src.sx, src.sy);
              ctx.lineTo(dst.sx, dst.sy);
              ctx.stroke();
              ctx.restore();

              const mx = (src.sx + dst.sx) * 0.5;
              const my = (src.sy + dst.sy) * 0.5;
              const pct = `${Math.round(nb.sim * 100)}%`;
              ctx.font = "700 10.5px system-ui, sans-serif";
              const tw = ctx.measureText(pct).width + 10;
              ctx.fillStyle = dark ? "rgba(6,11,24,0.88)" : "rgba(255,255,255,0.92)";
              ctx.beginPath();
              ctx.roundRect(mx - tw * 0.5, my - 9, tw, 17, 9);
              ctx.fill();
              ctx.fillStyle = col;
              ctx.textAlign = "center";
              ctx.textBaseline = "middle";
              ctx.fillText(pct, mx, my);
            }
          }
        } else if (isCosmos) {
          // Ambient constellation: only draw top very-high-sim bridges so space stays airy
          const thresh = Math.max(0.55, (data.thresholds && data.thresholds.merge_thresh) || 0.58);
          const seenPairs = new Set();
          for (const node of data.nodes) {
            const pa = projMap.get(node.person_id);
            if (!pa) continue;
            for (const nb of node.top_neighbors || []) {
              if (nb.rejected || nb.sim < thresh) continue;
              const pk = node.person_id < nb.person_id ? `${node.person_id}:${nb.person_id}` : `${nb.person_id}:${node.person_id}`;
              if (seenPairs.has(pk)) continue;
              seenPairs.add(pk);
              const pb = projMap.get(nb.person_id);
              if (!pb) continue;
              ctx.strokeStyle = dark ? "rgba(56,189,248,0.28)" : "rgba(14,116,144,0.24)";
              ctx.lineWidth = 1.25;
              ctx.beginPath();
              ctx.moveTo(pa.sx, pa.sy);
              ctx.lineTo(pb.sx, pb.sy);
              ctx.stroke();
            }
          }
        }
      }
    }

    // Back-to-front painter's sort
    projected.sort((a, b) => b.depth - a.depth);
    canvas._vlHits = projected;

    const searchQ = vlState.searchQuery.trim().toLowerCase();
    for (const p of projected) {
      const it = p.item;
      const isSel = p.id === selId;
      const isHov = p.id === hovId;
      const isNbr = activeNeighborIds.has(p.id);
      const isDimmed = (focusId != null && !isSel && !isHov && !isNbr) ||
        (isCosmos && searchQ && !it.name.toLowerCase().includes(searchQ) && !String(it.person_id).includes(searchQ));

      const col = isCosmos ? islandNodeColor(it, yearRange) : faceNodeColor(it, yearRange);
      const faceId = isCosmos ? it.cover_face_id : it.face_id;
      const alpha = isDimmed ? 0.24 : Math.max(0.45, Math.min(1.0, 1.0 - p.depth * 0.24));
      const drawR = isSel ? p.r * 1.22 : (isHov ? p.r * 1.14 : p.r);

      ctx.save();
      ctx.globalAlpha = alpha;

      // Cosmic glow halo for prominent, hovered, selected, or neighbor nodes
      if ((isSel || isHov || isNbr || drawR >= 11) && dark) {
        const glowR = drawR * (isSel ? 2.15 : (isHov || isNbr ? 1.8 : 1.55));
        const g = ctx.createRadialGradient(p.sx, p.sy, drawR * 0.4, p.sx, p.sy, glowR);
        g.addColorStop(0, isSel ? "rgba(255,255,255,0.38)" : `${col}55`);
        g.addColorStop(1, "rgba(0,0,0,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, glowR, 0, Math.PI * 2);
        ctx.fill();
      }

      // LOD: crisp circular face portrait once large enough on screen (or focused/hovered/neighbor)
      const wantSprite = isSel || isHov || isNbr || drawR >= 7.5;
      const sprite = wantSprite ? getFaceSprite(faceId) : null;
      if (sprite) {
        ctx.drawImage(sprite, p.sx - drawR, p.sy - drawR, drawR * 2, drawR * 2);
      } else {
        ctx.fillStyle = col;
        ctx.beginPath();
        ctx.arc(p.sx, p.sy, drawR, 0, Math.PI * 2);
        ctx.fill();
      }

      // Luminous ring border (highlights outliers < slider live inside Island view!)
      const isLiveOutlier = !isCosmos && !it.is_foreign && it.sim < (vlState.outlierThresh ?? (data.person && data.person.outlier_thresh) ?? 0);
      ctx.strokeStyle = isSel ? "#ffffff" : (isHov ? "#e0f2fe" : (isLiveOutlier ? "#ef4444" : col));
      ctx.lineWidth = isSel ? 3.2 : (isHov || isNbr || isLiveOutlier ? 2.5 : (it.is_named ? 2.0 : 1.4));
      if (!isCosmos && it.is_foreign && !isSel) {
        ctx.setLineDash([4, 3]);
      }
      ctx.beginPath();
      ctx.arc(p.sx, p.sy, drawR, 0, Math.PI * 2);
      ctx.stroke();
      ctx.setLineDash([]);

      // Subtle video indicator dot
      if (isCosmos ? it.video_face_count > 0 && vlState.colorLens === "video" : it.is_video) {
        ctx.fillStyle = "#fbbf24";
        ctx.beginPath();
        ctx.arc(p.sx + drawR * 0.68, p.sy - drawR * 0.68, Math.max(3, drawR * 0.22), 0, Math.PI * 2);
        ctx.fill();
      }

      // Clean non-crowded floating label
      const showLabel = vlState.showLabels && (
        isSel || isHov || isNbr ||
        (isCosmos && (it.is_pinned || (it.is_named && drawR >= 11) || drawR >= 19)) ||
        (!isCosmos && it.is_foreign && (isSel || isHov || drawR >= 14))
      );
      if (showLabel) {
        const label = isCosmos
          ? it.name
          : (it.is_foreign ? `${it.person_name} (${Math.round(it.sim * 100)}%)` : `${Math.round(it.sim * 100)}%`);
        ctx.font = `${isSel || isHov ? "700" : "600"} ${isSel ? 12 : 11}px system-ui, sans-serif`;
        const short = label.length > 20 ? label.slice(0, 19) + "…" : label;
        const tw = ctx.measureText(short).width + 10;
        const ly = p.sy + drawR + 11;
        ctx.fillStyle = dark ? "rgba(6,11,24,0.78)" : "rgba(255,255,255,0.88)";
        ctx.beginPath();
        ctx.roundRect(p.sx - tw * 0.5, ly - 8, tw, 16, 8);
        ctx.fill();
        ctx.fillStyle = isSel ? (dark ? "#ffffff" : "#0f172a") : (dark ? "#e2e8f0" : "#1e293b");
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(short, p.sx, ly);
      }

      ctx.restore();
    }
  }

  function buildUniverseInspectorHtml() {
    const esc = vlState.esc;
    const isCosmos = vlState.sub === "cosmos";
    if (isCosmos) {
      const data = vlState.universeData;
      if (!data) return "";
      const sel = data.nodes.find(n => n.person_id === vlState.selectedId);
      if (!sel) {
        const namedTop = data.nodes.filter(n => n.is_named).slice(0, 6);
        const loose = [...data.nodes].filter(n => n.photo_count >= 5).sort((a, b) => a.cohesion - b.cohesion).slice(0, 6);
        return `
          <div class="fu-card">
            <div class="fu-eyebrow">3D FACE UNIVERSE</div>
            <strong style="font-size:16px">${data.total_faces_all.toLocaleString()} faces • ${data.total_people_all.toLocaleString()} clusters</strong>
            <div class="fu-muted">Showing top ${data.nodes.length} islands (+${(data.stars || []).length} background stars) in ${data.compute_ms}ms • ${data.layout === "umap" ? "k-NN Manifold" : "Linear PCA"}.</div>
            <div class="fu-tip-list">
              <div>• <strong>Click</strong> any face island to fly to it &amp; see true 512-D beams</div>
              <div>• <strong>Double-click</strong> to warp inside their private star cluster</div>
              <div>• <strong>Drag</strong> orbit • <strong>Shift+Drag</strong> pan • <strong>Scroll</strong> zoom</div>
            </div>
          </div>
          ${namedTop.length ? `<div class="fu-card"><div class="fu-eyebrow">QUICK FLY TO</div><div class="fu-list">${namedTop.map(n => `
            <button class="fu-row" data-fu-fly="${n.person_id}">
              <img src="/face/${n.cover_face_id}" alt=""/>
              <div class="fu-row-main"><strong>${esc(n.name)}</strong><span>${n.photo_count} photos${n.first_year ? ` • ${n.first_year}–${n.last_year}` : ""}</span></div>
              <span class="fu-badge">Fly →</span>
            </button>`).join("")}</div></div>` : ""}
          ${loose.length ? `<div class="fu-card"><div class="fu-eyebrow">NEEDS A CHECK (LOOSEST)</div><div class="fu-list">${loose.map(n => `
            <button class="fu-row" data-fu-fly="${n.person_id}">
              <img src="/face/${n.cover_face_id}" alt=""/>
              <div class="fu-row-main"><strong>${esc(n.name)}</strong><span>${n.photo_count}p • Tightness ${Math.round(n.cohesion * 100)}%</span></div>
              <span class="fu-badge warn">${Math.round(n.cohesion * 100)}%</span>
            </button>`).join("")}</div></div>` : ""}
        `;
      }

      const nodeMap = new Map(data.nodes.map(n => [n.person_id, n]));
      const span = sel.first_year ? (sel.first_year === sel.last_year ? `${sel.first_year}` : `${sel.first_year}–${sel.last_year}`) : "—";
      const nbrs = (sel.top_neighbors || []).map(nb => ({ ...nb, node: nodeMap.get(nb.person_id) })).filter(x => x.node);
      const coList = (sel.co_people || []).map(cp => ({ ...cp, node: nodeMap.get(cp.person_id) })).filter(x => x.node);
      return `
        <div class="fu-card">
          <div style="display:flex;gap:10px;align-items:center">
            <img class="fu-hero-avatar" src="/face/${sel.cover_face_id}" style="border-color:${colorForId(sel.person_id)}" alt=""/>
            <div style="min-width:0;flex:1">
              <strong style="font-size:15px;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(sel.name)}</strong>
              <span class="fu-muted">${sel.photo_count} photos • ${sel.face_count} faces${sel.video_face_count ? ` • ${sel.video_face_count} video` : ""}</span>
            </div>
          </div>
          <div class="fu-stat-grid">
            <div><span>Active</span><strong>${span}</strong></div>
            <div><span>Tightness</span><strong style="color:${simColor(sel.cohesion, 0.36, 0.80)}">${Math.round(sel.cohesion * 100)}%</strong></div>
            <div><span>Quality</span><strong>${Math.round(sel.avg_quality * 100)}%</strong></div>
          </div>
          <div class="fu-btn-row">
            <button class="btn btn-primary btn-sm" id="fuWarpInBtn">✦ Warp Inside</button>
            <button class="btn btn-sm" id="fuOpenAlbumBtn">Open Album</button>
            <button class="btn btn-sm" id="fuRenameBtn">Rename</button>
          </div>
        </div>
        ${nbrs.length ? `<div class="fu-card"><div class="fu-eyebrow">TRUE 512-D NEIGHBORS</div><div class="fu-list">${nbrs.map(x => `
          <div class="fu-row-wrap">
            <button class="fu-row" data-fu-fly="${x.person_id}">
              <img src="/face/${x.node.cover_face_id}" alt=""/>
              <div class="fu-row-main"><strong>${esc(x.node.name)}</strong><span>${x.node.photo_count}p${x.rejected ? " • Blocked" : ""}</span></div>
              <span class="fu-badge" style="color:${x.rejected ? "#f87171" : simColor(x.sim, 0.30, 0.78)}">${Math.round(x.sim * 100)}%</span>
            </button>
            ${x.rejected ? "" : `<div class="fu-mini-actions">
              <button class="btn btn-sm" data-fu-merge="${x.person_id}">Merge</button>
              <button class="btn btn-sm" data-fu-block="${x.person_id}">Different</button>
            </div>`}
          </div>`).join("")}</div></div>` : ""}
        ${coList.length ? `<div class="fu-card"><div class="fu-eyebrow">OFTEN SEEN TOGETHER</div><div class="fu-list">${coList.map(x => `
          <button class="fu-row" data-fu-fly="${x.person_id}">
            <img src="/face/${x.node.cover_face_id}" alt=""/>
            <div class="fu-row-main"><strong>${esc(x.node.name)}</strong><span>${x.count} shared photos</span></div>
            <span class="fu-badge gold">${x.count}×</span>
          </button>`).join("")}</div></div>` : ""}
      `;
    }

    // Island view inspector
    const data = vlState.islandData;
    if (!data) return "";
    const allItems = [...data.faces, ...(data.neighbors || [])];
    const itemMap = new Map(allItems.map(f => [f.face_id, f]));
    const sel = itemMap.get(vlState.selectedId);
    const outTh = vlState.outlierThresh ?? data.person.outlier_thresh;
    const outliers = data.faces.filter(f => f.sim < outTh).sort((a, b) => a.sim - b.sim);
    if (!sel) {
      const shownStrip = outliers.length ? outliers.slice(0, 12) : [...data.faces].sort((a, b) => a.sim - b.sim).slice(0, 9);
      const foreignCount = (data.neighbors || []).length;
      return `
        <div class="fu-card">
          <div style="display:flex;gap:10px;align-items:center">
            <img class="fu-hero-avatar" src="/face/${data.person.cover_face_id}" alt=""/>
            <div>
              <div class="fu-eyebrow">INSIDE ISLAND</div>
              <strong style="font-size:15px">${esc(data.person.name)}</strong>
              <div class="fu-muted">${data.person.shown_faces}/${data.person.total_faces} faces • +${foreignCount} lookalikes orbiting</div>
            </div>
          </div>
          <div class="fu-muted" style="margin-top:4px">Core = strongest match. Outer rim = outliers. <span style="color:#f472b6">Pink dashed ring</span> = closest faces from OTHER people across the entire library.</div>
          <div class="fu-btn-row">
            <button class="btn btn-sm" id="fuBackCosmosBtn">← Universe</button>
            <button class="btn btn-sm" id="fuOpenAlbumIslandBtn">Open Album</button>
          </div>
        </div>
        <div class="fu-card">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:6px">
            <div class="fu-eyebrow">${outliers.length ? `OUTLIERS < ${Math.round(outTh * 100)}% (${outliers.length})` : "FARTHEST FROM CORE"}</div>
            ${outliers.length ? `<button class="btn btn-sm btn-danger" id="fuRejectAllOutliersBtn">Remove ${outliers.length}</button>` : ""}
          </div>
          <div class="vl-face-strip">${shownStrip.map(f => `
            <div class="vl-face-chip ${f.sim < outTh ? "out" : ""}" data-fu-face="${f.face_id}" title="${esc(f.file_name)}">
              <img src="/face/${f.face_id}" alt=""/>
              <span>${Math.round(f.sim * 100)}%</span>
            </div>`).join("")}</div>
        </div>
      `;
    }

    const nbrs = (sel.top_neighbors || []).map(nb => ({ ...nb, f: itemMap.get(nb.face_id) })).filter(x => x.f);
    return `
      <div class="fu-card">
        <div style="display:flex;gap:10px;align-items:center">
          <img class="fu-hero-avatar" src="/face/${sel.face_id}" style="border-color:${sel.is_foreign ? "#f472b6" : "#38bdf8"}" alt=""/>
          <div style="min-width:0;flex:1">
            <div class="fu-eyebrow" style="color:${sel.is_foreign ? "#f472b6" : "#38bdf8"}">${sel.is_foreign ? "FOREIGN LOOKALIKE" : "CLUSTER FACE"}</div>
            <strong style="font-size:14px;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(sel.is_foreign ? sel.person_name : data.person.name)}</strong>
            <span class="fu-muted">${sel.year || "—"} • ${esc(sel.file_name).slice(0, 26)}${sel.is_video ? ` • ▶ ${formatVideoTime(sel.video_timestamp_ms)}` : ""}</span>
          </div>
        </div>
        <div class="fu-stat-grid">
          <div><span>Core match</span><strong style="color:${simColor(sel.sim, 0.28, 0.80)}">${Math.round(sel.sim * 100)}%</strong></div>
          <div><span>Quality</span><strong>${Math.round(sel.quality_score * 100)}%</strong></div>
          <div><span>Type</span><strong>${sel.is_video ? "Video" : (sel.is_locked ? "Locked" : "Auto")}</strong></div>
        </div>
        <div class="fu-btn-row">
          <button class="btn btn-primary btn-sm" id="fuOpenPhotoBtn">Open Photo</button>
          <button class="btn btn-sm" id="fuLaunchFaceRadarBtn">◉ Exact Radar</button>
          ${sel.is_foreign
            ? `${sel.person_id ? `<button class="btn btn-sm" id="fuWarpForeignBtn">Warp to Island</button><button class="btn btn-sm" id="fuMergeForeignBtn">Merge Person</button>` : ""}`
            : `<button class="btn btn-sm" id="fuSetCoverBtn">Set Cover</button>
               <button class="btn btn-sm" id="fuSplitFaceBtn">Split</button>
               <button class="btn btn-danger btn-sm" id="fuEjectFaceBtn">Eject</button>
               <button class="btn btn-sm" id="fuIgnoreFaceBtn">Ignore Box</button>`}
        </div>
      </div>
      ${nbrs.length ? `<div class="fu-card"><div class="fu-eyebrow">CLOSEST FACES (TRUE 512-D)</div><div class="fu-list">${nbrs.map(x => `
        <button class="fu-row" data-fu-face="${x.face_id}">
          <img src="/face/${x.face_id}" alt=""/>
          <div class="fu-row-main"><strong>${esc(x.f.is_foreign ? x.f.person_name : data.person.name)}</strong><span>${x.f.year || "—"}${x.f.is_foreign ? " • Other cluster" : ""}</span></div>
          <span class="fu-badge" style="color:${x.f.is_foreign ? "#f472b6" : simColor(x.sim, 0.30, 0.80)}">${Math.round(x.sim * 100)}%</span>
        </button>`).join("")}</div></div>` : ""}
    `;
  }

  function renderHistogramCanvas(canvas, hoverX = null) {
    const data = vlState.histData;
    if (!data) return;
    const { ctx, w, h } = resizeCanvas(canvas);
    const padL = 48, padR = 20, padT = 32, padB = 34;
    const cw = w - padL - padR, ch = h - padT - padB;
    ctx.clearRect(0, 0, w, h);

    const edges = data.bin_edges || [];
    const series = data.series || {};
    const samePct = series.intra_pct || data.same_counts || [];
    const diffPct = series.inter_nn_pct || data.diff_counts || [];
    const sameRaw = series.intra_raw || samePct;
    const diffRaw = series.inter_nn_raw || diffPct;
    const n = Math.min(samePct.length, diffPct.length);
    if (!n) return;

    const lo = edges.length >= 2 ? edges[0] : -0.10;
    const hi = edges.length >= 2 ? edges[edges.length - 1] : 1.00;
    const span = Math.max(0.01, hi - lo);
    const maxVal = Math.max(1, ...samePct, ...diffPct);
    const xOf = s => padL + Math.max(0, Math.min(1, (s - lo) / span)) * cw;

    ctx.strokeStyle = "rgba(148,163,184,0.16)";
    ctx.lineWidth = 1;
    for (let i = 0; i <= 4; i++) {
      const y = padT + (ch * i) / 4;
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(w - padR, y); ctx.stroke();
    }
    const barW = Math.max(2, cw / n - 1);
    for (let i = 0; i < n; i++) {
      const bx = padL + (i / n) * cw;
      const dh = (diffPct[i] / maxVal) * ch;
      const sh = (samePct[i] / maxVal) * ch;
      ctx.fillStyle = "rgba(239,68,68,0.55)"; ctx.fillRect(bx, padT + ch - dh, barW, dh);
      ctx.fillStyle = "rgba(34,197,94,0.65)"; ctx.fillRect(bx, padT + ch - sh, barW, sh);
    }
    ctx.fillStyle = cssVar("--muted", "#94a3b8");
    ctx.font = "11px system-ui, sans-serif";
    ctx.textAlign = "center";
    for (let t = 0; t <= 10; t += 2) ctx.fillText(`${t * 10}%`, xOf(t / 10), h - 10);

    const markers = Array.isArray(data.markers) && data.markers.length
      ? data.markers
      : [
          { label: "Assign", value: data.thresholds?.assign ?? 0.50, color: "#38bdf8" },
        ];
    for (let i = 0; i < markers.length; i++) {
      const m = markers[i];
      if (m == null || typeof m.value !== "number") continue;
      const tx = xOf(m.value);
      ctx.strokeStyle = m.color || "#38bdf8";
      ctx.lineWidth = 1.6;
      ctx.setLineDash([4, 4]);
      ctx.beginPath(); ctx.moveTo(tx, padT); ctx.lineTo(tx, padT + ch); ctx.stroke(); ctx.setLineDash([]);
      ctx.fillStyle = m.color || "#38bdf8";
      ctx.font = "bold 10px system-ui, sans-serif";
      const ly = (i % 2 === 0) ? (padT - 16) : (padT - 5);
      ctx.fillText(`${m.label} ${Math.round(m.value * 100)}%`, tx, ly);
    }
    if (hoverX !== null && hoverX >= padL && hoverX <= w - padR) {
      const bi = Math.max(0, Math.min(n - 1, Math.floor(((hoverX - padL) / cw) * n)));
      const b0 = edges.length > bi ? edges[bi] : (lo + (bi / n) * span);
      const b1 = edges.length > bi + 1 ? edges[bi + 1] : (b0 + span / n);
      ctx.strokeStyle = "rgba(255,255,255,0.4)";
      ctx.beginPath(); ctx.moveTo(hoverX, padT); ctx.lineTo(hoverX, padT + ch); ctx.stroke();
      const tip = document.getElementById("vlHistTip");
      if (tip) {
        tip.style.display = "block";
        tip.style.left = `${Math.min(w - 210, Math.max(10, hoverX + 12))}px`;
        tip.style.top = "38px";
        tip.innerHTML = `<strong>${Math.round(b0 * 100)}%–${Math.round(b1 * 100)}%</strong><br><span style="color:#22c55e">Same: ${sameRaw[bi]} (${samePct[bi]}%)</span><br><span style="color:#f87171">Diff: ${diffRaw[bi]} (${diffPct[bi]}%)</span>`;
      }
    }
  }

  function topModeBarHtml() {
    return `
      <div class="fu-topbar">
        <div class="chip-row" style="margin:0">
          <button class="chip ${vlState.mode === "universe" ? "active" : ""}" data-vl-mode="universe">✦ 3D Universe</button>
          <button class="chip ${vlState.mode === "raw_pca" ? "active" : ""}" data-vl-mode="raw_pca" title="Pure untouched individual-face linear PCA (zero k-NN, zero repulsion)">◎ Raw PCA</button>
          <button class="chip ${vlState.mode === "raw_axes" ? "active" : ""}" data-vl-mode="raw_axes" title="Literal untouched raw vector coordinates (dim X, Y, Z)">◫ Raw 3 Axes</button>
          <button class="chip ${vlState.mode === "face_radar" ? "active" : ""}" data-vl-mode="face_radar" title="Exact 512-D distance radar around 1 face">◉ Face Radar</button>
          <button class="chip ${vlState.mode === "duplicates" ? "active" : ""}" data-vl-mode="duplicates">Duplicate Pairs</button>
          <button class="chip ${vlState.mode === "histogram" ? "active" : ""}" data-vl-mode="histogram">Match Chart</button>
          <button class="chip ${vlState.mode === "network" ? "active" : ""}" data-vl-mode="network">Network</button>
        </div>
        ${vlState.mode === "universe" && vlState.sub === "island" && vlState.islandData ? `
          <div class="fu-breadcrumb">
            <button class="btn btn-sm" id="fuTopBackBtn">← Universe</button>
            <span>/</span>
            <strong>${vlState.esc(vlState.islandData.person.name)}</strong>
          </div>` : ""}
      </div>
    `;
  }

  function bindModeTabs(root) {
    root.querySelectorAll("[data-vl-mode]").forEach(btn => {
      btn.onclick = () => {
        vlState.mode = btn.dataset.vlMode;
        vlState.selectedId = null;
        vlState.hoveredItem = null;
        vlState.renderApp();
      };
    });
  }

  async function renderDuplicatesMode(root, esc) {
    const data = vlState.dupData;
    const validKeys = new Set(data.pairs.map(p => `${p.person_a}:${p.person_b}`));
    vlState.selectedDupKeys = new Set([...vlState.selectedDupKeys].filter(k => validKeys.has(k)));
    const pairs = data.pairs;
    const selCount = vlState.selectedDupKeys.size;

    root.innerHTML = `
      ${topModeBarHtml()}
      <div class="chip-row vl-controls">
        <label class="vl-ctl">Min photos <select id="vlDupMinPhotos">
          ${[2, 5, 10, 20, 40].map(v => `<option value="${v}" ${vlState.dupMinPhotos === v ? "selected" : ""}>${v}+</option>`).join("")}
        </select></label>
        <label class="vl-ctl">Min match <select id="vlDupMinSim">
          ${[0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80].map(v => `<option value="${v}" ${Math.abs(vlState.dupMinSim - v) < 0.005 ? "selected" : ""}>${Math.round(v * 100)}%</option>`).join("")}
        </select></label>
        <span class="person-count">${pairs.length} pairs shown • ${data.compute_ms}ms</span>
      </div>
      ${(pairs.length || vlState.lastMergeUndoable) ? `
      <div class="vl-bulk-bar">
        <button class="btn btn-sm" id="vlSelCleanBtn">Select Clean</button>
        <button class="btn btn-sm" id="vlSelCollageBtn">Select Collage</button>
        <button class="btn btn-sm" id="vlSelAllBtn">Select All</button>
        <button class="btn btn-sm" id="vlClearSelBtn" ${selCount ? "" : "disabled"}>Clear (${selCount})</button>
        <span style="flex:1"></span>
        <button class="btn btn-sm" id="vlUndoMergeBtn" ${vlState.lastMergeUndoable ? "" : "disabled"}>↩ Undo Last Merge</button>
        <button class="btn btn-sm" id="vlBulkBlockBtn" ${selCount ? "" : "disabled"}>Mark Different (${selCount})</button>
        <button class="btn btn-primary btn-sm" id="vlBulkMergeBtn" ${selCount ? "" : "disabled"}>Merge Selected (${selCount})</button>
      </div>` : ""}
      ${!pairs.length
        ? `<div class="empty-state"><h3>Clean! No duplicate pairs above ${Math.round(vlState.dupMinSim * 100)}%</h3><p>Lower "Min match" or explore the 3D Universe to discover hidden links.</p></div>`
        : `<div class="vl-dup-list">${pairs.map(p => {
            const pk = `${p.person_a}:${p.person_b}`;
            const isSel = vlState.selectedDupKeys.has(pk);
            const rCls = p.reason === "collage_or_mirror" ? "collage" : (p.reason === "same_photo_clash" ? "clash" : "clean");
            const rTxt = p.reason === "collage_or_mirror" ? "Likely collage / mirror" : (p.reason === "same_photo_clash" ? `Clash in ${p.clash_count} photo(s)` : "Safe to merge");
            return `<div class="vl-dup-card ${isSel ? "selected" : ""}">
              <label class="vl-dup-check-wrap"><input type="checkbox" class="vl-dup-check" data-dp-chk="${pk}" ${isSel ? "checked" : ""}/></label>
              <div class="vl-dup-top">
                <div class="vl-dup-person" data-dp-open="${p.person_a}"><img src="/face/${p.cover_a}" alt=""/><strong>${esc(p.name_a)}</strong><span class="person-count">${p.photo_count_a}p</span></div>
                <div class="vl-dup-mid"><div class="vl-dup-pct" style="color:${simColor(p.similarity, 0.45, 0.85)}">${Math.round(p.similarity * 100)}%</div><div class="vl-dup-reason ${rCls}">${esc(rTxt)}${p.worst_clash_sim !== null && p.worst_clash_sim !== undefined ? ` (lowest ${Math.round(p.worst_clash_sim * 100)}%)` : ""}</div></div>
                <div class="vl-dup-person" data-dp-open="${p.person_b}"><img src="/face/${p.cover_b}" alt=""/><strong>${esc(p.name_b)}</strong><span class="person-count">${p.photo_count_b}p</span></div>
              </div>
              ${p.sample_clashes && p.sample_clashes.length ? `
                <div class="vl-clash-links">
                  ${p.sample_clashes.map(sc => `<button class="vl-clash-pill" data-clash-mid="${sc.media_id}" data-clash-fn="${esc(sc.file_name)}" title="View clash photo">👁 ${esc(sc.file_name)} (${Math.round(sc.sim * 100)}%)</button>`).join("")}
                </div>` : ""}
              <div class="vl-dup-actions">
                <button class="btn btn-sm" data-dp-fly="${p.person_a}">✦ View in 3D</button>
                <button class="btn btn-sm" data-dp-block="${p.person_a}:${p.person_b}">Different</button>
                <button class="btn btn-primary btn-sm" data-dp-merge="${p.person_a}:${p.person_b}">Merge</button>
              </div>
            </div>`;
          }).join("")}</div>`}
    `;
    bindModeTabs(root);
    const mp = document.getElementById("vlDupMinPhotos"); if (mp) mp.onchange = e => { vlState.dupMinPhotos = +e.target.value; vlState.renderApp(); };
    const ms = document.getElementById("vlDupMinSim"); if (ms) ms.onchange = e => { vlState.dupMinSim = +e.target.value; vlState.renderApp(); };
    root.querySelectorAll("[data-dp-open]").forEach(el => el.onclick = () => vlState.openPerson(+el.dataset.dpOpen));
    root.querySelectorAll("[data-clash-mid]").forEach(el => el.onclick = () => vlState.openMediaById({ media_id: +el.dataset.clashMid, file_name: el.dataset.clashFn || "" }));
    root.querySelectorAll("[data-dp-fly]").forEach(el => el.onclick = () => {
      vlState.mode = "universe"; vlState.sub = "island"; vlState.personId = +el.dataset.dpFly; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp();
    });
    const updateSelUI = () => {
      const c = vlState.selectedDupKeys.size;
      const cl = document.getElementById("vlClearSelBtn"); if (cl) { cl.textContent = `Clear (${c})`; cl.disabled = !c; }
      const bb = document.getElementById("vlBulkBlockBtn"); if (bb) { bb.textContent = `Mark Different (${c})`; bb.disabled = !c; }
      const bm = document.getElementById("vlBulkMergeBtn"); if (bm) { bm.textContent = `Merge Selected (${c})`; bm.disabled = !c; }
    };
    root.querySelectorAll("[data-dp-chk]").forEach(chk => chk.onchange = () => {
      if (chk.checked) vlState.selectedDupKeys.add(chk.dataset.dpChk); else vlState.selectedDupKeys.delete(chk.dataset.dpChk);
      chk.closest(".vl-dup-card")?.classList.toggle("selected", chk.checked); updateSelUI();
    });
    const setSel = pred => {
      vlState.selectedDupKeys.clear();
      pairs.forEach(p => { if (pred(p)) vlState.selectedDupKeys.add(`${p.person_a}:${p.person_b}`); });
      root.querySelectorAll("[data-dp-chk]").forEach(c => { const on = vlState.selectedDupKeys.has(c.dataset.dpChk); c.checked = on; c.closest(".vl-dup-card")?.classList.toggle("selected", on); });
      updateSelUI();
    };
    const sc = document.getElementById("vlSelCleanBtn"); if (sc) sc.onclick = () => setSel(p => p.reason === "no_clash");
    const scl = document.getElementById("vlSelCollageBtn"); if (scl) scl.onclick = () => setSel(p => p.reason === "collage_or_mirror");
    const sa = document.getElementById("vlSelAllBtn"); if (sa) sa.onclick = () => setSel(() => true);
    const clr = document.getElementById("vlClearSelBtn"); if (clr) clr.onclick = () => setSel(() => false);
    const undo = document.getElementById("vlUndoMergeBtn"); if (undo) undo.onclick = () => vlState.safeAction(async () => {
      const res = await vlState.api("/api/people/undo-merge", { method: "POST" });
      vlState.lastMergeUndoable = !!res.undo_available;
      vlState.showSnackbar("Undid last merge"); await vlState.refreshOverview(); vlState.renderApp();
    });
    const runBulk = action => vlState.safeAction(async () => {
      const chosen = pairs.filter(p => vlState.selectedDupKeys.has(`${p.person_a}:${p.person_b}`)).map(p => ({ person_a: p.person_a, person_b: p.person_b }));
      if (!chosen.length) return;
      const res = await vlState.api("/api/people/bulk-pair-action", { method: "POST", body: JSON.stringify({ action, pairs: chosen }) });
      vlState.selectedDupKeys.clear();
      const count = res.processed ?? (action === "merge" ? res.merged_people : res.blocked_pairs) ?? 0;
      if (action === "merge") vlState.lastMergeUndoable = !!res.undo_available;
      vlState.showSnackbar(action === "merge" ? `Merged ${count} people` : `Marked ${count} pair(s) different`);
      await vlState.refreshOverview(); vlState.renderApp();
    });
    const bm = document.getElementById("vlBulkMergeBtn"); if (bm) bm.onclick = () => runBulk("merge");
    const bb = document.getElementById("vlBulkBlockBtn"); if (bb) bb.onclick = () => runBulk("reject");
    root.querySelectorAll("[data-dp-merge]").forEach(btn => btn.onclick = () => vlState.safeAction(async () => {
      const [pa, pb] = btn.dataset.dpMerge.split(":").map(Number);
      const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [pb], target_id: pa }) });
      vlState.lastMergeUndoable = !!res.undo_available;
      vlState.showSnackbar("Merged both!"); await vlState.refreshOverview(); vlState.renderApp();
    }));
    root.querySelectorAll("[data-dp-block]").forEach(btn => btn.onclick = () => vlState.safeAction(async () => {
      const [pa, pb] = btn.dataset.dpBlock.split(":").map(Number);
      await vlState.api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: pa, person_b: pb }) });
      vlState.showSnackbar("Marked different"); await vlState.refreshOverview(); vlState.renderApp();
    }));
  }

  function renderHistogramMode(root) {
    const h = vlState.histData || {};
    const th = h.thresholds || {};
    const stats = h.stats || {};
    const sameMed = stats.intra?.p50 ?? h.same_stats?.median ?? 0;
    const diffMed = stats.inter_nn?.p50 ?? h.diff_stats?.median ?? 0;
    const ov = vlState.getOverview && vlState.getOverview();
    const curStrict = (ov && ov.settings && ov.settings.strictness) || h.strictness || "balanced";
    const gap = Math.round((sameMed - diffMed) * 100);
    const assignPct = th.assign != null ? `${Math.round(th.assign * 100)}%` : "—";
    const mergePct = th.merge != null ? `${Math.round(th.merge * 100)}%` : (th.merge_thresh != null ? `${Math.round(th.merge_thresh * 100)}%` : assignPct);
    root.innerHTML = `
      ${topModeBarHtml()}
      <div class="vl-kpi-row">
        <div class="vl-kpi"><span class="person-count">Same-person median</span><strong>${Math.round(sameMed * 100)}%</strong></div>
        <div class="vl-kpi"><span class="person-count">Different-person median</span><strong>${Math.round(diffMed * 100)}%</strong></div>
        <div class="vl-kpi"><span class="person-count">Active thresholds</span><strong>${assignPct} / ${mergePct}</strong></div>
      </div>
      <div class="vl-verdict">
        <strong>Separation gap: ${gap}%</strong> — Green bars = same person, Red bars = different people.
        ${gap >= 30 ? "Model separates identities cleanly." : "Tight overlap — prefer Strict/Balanced mode or review Duplicate Pairs."}
        <div class="chip-row" style="margin-top:8px;align-items:center">
          <span class="person-count">Strictness:</span>
          ${["strict", "balanced", "broad"].map(k => `<button class="chip ${curStrict === k ? "active" : ""}" data-vl-strict="${k}">${k[0].toUpperCase() + k.slice(1)}</button>`).join("")}
          <button class="btn btn-sm btn-primary" id="vlHistReclusterBtn">↻ Re-cluster now</button>
        </div>
      </div>
      <div class="vl-stage" style="height:400px">
        <canvas class="vl-canvas" id="vlHistCanvas" style="cursor:crosshair"></canvas>
        <div class="vl-tooltip" id="vlHistTip"></div>
      </div>
    `;
    bindModeTabs(root);
    root.querySelectorAll("[data-vl-strict]").forEach(btn => btn.onclick = () => vlState.safeAction(async () => {
      await vlState.api("/api/settings", { method: "POST", body: JSON.stringify({ strictness: btn.dataset.vlStrict }) });
      await vlState.refreshOverview(); vlState.renderApp();
    }));
    const rb = document.getElementById("vlHistReclusterBtn");
    if (rb) rb.onclick = () => vlState.safeAction(async () => {
      await vlState.api("/api/recluster", { method: "POST" });
      vlState.showSnackbar("Re-clustered library!");
      await vlState.refreshOverview(); vlState.renderApp();
    });
    const hc = document.getElementById("vlHistCanvas");
    if (hc) {
      renderHistogramCanvas(hc);
      hc.onmousemove = ev => { const r = hc.getBoundingClientRect(); renderHistogramCanvas(hc, ev.clientX - r.left); };
      hc.onmouseleave = () => { const tip = document.getElementById("vlHistTip"); if (tip) tip.style.display = "none"; renderHistogramCanvas(hc); };
    }
  }

  function pointToSegDist(px, py, ax, ay, bx, by) {
    const dx = bx - ax, dy = by - ay;
    const len2 = dx * dx + dy * dy;
    if (len2 < 1e-6) return Math.hypot(px - ax, py - ay);
    const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2));
    return Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
  }

  function computeNetLayout(data) {
    const nodes = data.nodes || [];
    const edges = (data.edges || []).filter(e => vlState.netKinds[e.kind]);
    const pos = new Map();
    const vel = new Map();
    nodes.forEach(n => {
      pos.set(n.person_id, { x: n.x * 0.85, y: n.y * 0.85 });
      vel.set(n.person_id, { x: 0, y: 0 });
    });
    const ids = nodes.map(n => n.person_id);
    for (let it = 0; it < 90; it++) {
      const temp = 1.0 - it / 90;
      for (let i = 0; i < ids.length; i++) {
        const pa = pos.get(ids[i]), va = vel.get(ids[i]);
        for (let j = i + 1; j < ids.length; j++) {
          const pb = pos.get(ids[j]);
          const dx = pa.x - pb.x, dy = pa.y - pb.y;
          const d2 = dx * dx + dy * dy + 0.004;
          if (d2 > 0.9) continue;
          const d = Math.sqrt(d2);
          const f = (0.006 * (0.4 + temp)) / d2;
          const fx = (dx / d) * f, fy = (dy / d) * f;
          va.x += fx; va.y += fy;
          vel.get(ids[j]).x -= fx; vel.get(ids[j]).y -= fy;
        }
      }
      for (const e of edges) {
        const pa = pos.get(e.a), pb = pos.get(e.b);
        if (!pa || !pb) continue;
        const dx = pb.x - pa.x, dy = pb.y - pa.y;
        const d = Math.sqrt(dx * dx + dy * dy) + 1e-4;
        const target = e.kind === "rejected" ? 0.6 : Math.max(0.14, (0.95 - e.sim) * 0.5);
        const pull = (d - target) * (e.kind === "rejected" ? 0.03 : 0.09);
        const fx = (dx / d) * pull, fy = (dy / d) * pull;
        vel.get(e.a).x += fx; vel.get(e.a).y += fy;
        vel.get(e.b).x -= fx; vel.get(e.b).y -= fy;
      }
      for (const id of ids) {
        const p = pos.get(id), v = vel.get(id);
        v.x = (v.x - p.x * 0.03) * 0.72;
        v.y = (v.y - p.y * 0.03) * 0.72;
        p.x = Math.max(-1.05, Math.min(1.05, p.x + v.x * 0.16));
        p.y = Math.max(-1.05, Math.min(1.05, p.y + v.y * 0.16));
      }
    }
    return pos;
  }

  function renderNetworkCanvas(canvas) {
    const { ctx, w, h } = resizeCanvas(canvas);
    const data = vlState.galaxyData;
    ctx.fillStyle = cssVar("--surface", "#121216");
    ctx.fillRect(0, 0, w, h);
    if (!data || !data.nodes.length) return;
    if (!vlState.netPositions) vlState.netPositions = computeNetLayout(data);
    const pos = vlState.netPositions;
    const pad = 48;
    const zoom = vlState.cam.zoom;
    const toScreen = id => {
      const p = pos.get(id) || { x: 0, y: 0 };
      return { sx: w * 0.5 + p.x * (w * 0.5 - pad) * zoom, sy: h * 0.5 + p.y * (h * 0.5 - pad) * zoom };
    };
    const nodeById = new Map(data.nodes.map(n => [n.person_id, n]));
    const edgeHits = [];
    ctx.save();
    for (const e of data.edges || []) {
      if (!vlState.netKinds[e.kind]) continue;
      const a = toScreen(e.a), b = toScreen(e.b);
      const isSel = vlState.selectedEdge && vlState.selectedEdge.a === e.a && vlState.selectedEdge.b === e.b;
      ctx.setLineDash(e.kind === "rejected" ? [5, 5] : []);
      ctx.strokeStyle = e.kind === "rejected" ? "rgba(239,68,68,0.8)" : e.kind === "merge_candidate" ? "rgba(34,197,94,0.72)" : e.kind === "borderline" ? "rgba(245,158,11,0.55)" : "rgba(148,163,184,0.22)";
      ctx.lineWidth = isSel ? 3.5 : 2;
      ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
      edgeHits.push({ ax: a.sx, ay: a.sy, bx: b.sx, by: b.sy, edge: e });
    }
    ctx.restore();
    const maxPhotos = Math.max(1, ...data.nodes.map(n => n.photo_count));
    const nodeHits = [];
    for (const n of data.nodes) {
      const p = toScreen(n.person_id);
      const r = Math.max(12, Math.min(28, 12 + Math.sqrt(n.photo_count / maxPhotos) * 16));
      const isSel = vlState.selectedId === n.person_id;
      const sprite = getFaceSprite(n.cover_face_id);
      ctx.save();
      if (sprite) {
        ctx.drawImage(sprite, p.sx - r, p.sy - r, r * 2, r * 2);
      } else {
        ctx.fillStyle = colorForId(n.person_id);
        ctx.beginPath(); ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2); ctx.fill();
      }
      ctx.lineWidth = isSel ? 3 : 2;
      ctx.strokeStyle = isSel ? "#fff" : simColor(n.cohesion, 0.42, 0.80);
      ctx.beginPath(); ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2); ctx.stroke();
      if (vlState.showLabels) {
        ctx.font = "11px -apple-system, Segoe UI, sans-serif";
        ctx.fillStyle = cssVar("--text", "#f5f7fa");
        ctx.textAlign = "center";
        ctx.fillText(n.name, p.sx, p.sy + r + 13);
      }
      ctx.restore();
      nodeHits.push({ sx: p.sx, sy: p.sy, r: r + 4, item: n });
    }
    canvas._vlNodeHits = nodeHits;
    canvas._vlEdgeHits = edgeHits;
    canvas._vlNodeMap = nodeById;
  }

  function renderNetworkMode(root, esc) {
    const gData = vlState.galaxyData;
    root.innerHTML = `
      ${topModeBarHtml()}
      <div class="chip-row vl-controls">
        <label class="vl-ctl">Show top <select id="vlNetMaxPeople">${[30, 55, 90, 140].map(v => `<option value="${v}" ${vlState.netMaxPeople === v ? "selected" : ""}>${v}</option>`).join("")}</select></label>
        <button class="chip ${vlState.netKinds.merge_candidate ? "active" : ""}" data-vl-nk="merge_candidate">Green (Merge)</button>
        <button class="chip ${vlState.netKinds.borderline ? "active" : ""}" data-vl-nk="borderline">Amber (Borderline)</button>
        <button class="chip ${vlState.netKinds.rejected ? "active" : ""}" data-vl-nk="rejected">Red (Blocked)</button>
        <button class="btn btn-sm" id="vlNetResetBtn">Reset Layout</button>
      </div>
      <div class="vl-layout">
        <div class="vl-stage">
          <canvas class="vl-canvas" id="vlNetCanvas"></canvas>
          <div class="vl-tooltip" id="vlNetTip"></div>
          <div class="vl-hud">Drag nodes • Click node or edge • Double-click to warp in 3D • Scroll zoom</div>
        </div>
        <aside class="vl-inspector" id="vlNetInsp"></aside>
      </div>
    `;
    bindModeTabs(root);
    const canvas = document.getElementById("vlNetCanvas");
    const tip = document.getElementById("vlNetTip");
    const insp = document.getElementById("vlNetInsp");
    const draw = () => renderNetworkCanvas(canvas);
    function refreshNetInsp() {
      if (!insp) return;
      if (vlState.selectedEdge) {
        const e = vlState.selectedEdge;
        const na = gData.nodes.find(n => n.person_id === e.a);
        const nb = gData.nodes.find(n => n.person_id === e.b);
        insp.innerHTML = `<div class="vl-insp-card">
          <strong>${esc(na?.name || "")} ↔ ${esc(nb?.name || "")}</strong>
          <div class="vl-kv"><span>Match</span><strong>${Math.round(e.sim * 100)}%</strong></div>
          <div class="vl-kv"><span>Type</span><strong>${esc(e.kind)}</strong></div>
          <button class="btn btn-primary btn-sm" id="vlNetMergeEdgeBtn">Merge Both</button>
          <button class="btn btn-sm" id="vlNetBlockEdgeBtn">Mark Different</button>
        </div>`;
        const mb = document.getElementById("vlNetMergeEdgeBtn");
        if (mb) mb.onclick = () => vlState.safeAction(async () => {
          const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [e.b], target_id: e.a }) });
          vlState.lastMergeUndoable = !!res.undo_available;
          vlState.selectedEdge = null; vlState.showSnackbar("Merged both!"); await vlState.refreshOverview(); vlState.renderApp();
        });
        const bb = document.getElementById("vlNetBlockEdgeBtn");
        if (bb) bb.onclick = () => vlState.safeAction(async () => {
          await vlState.api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: e.a, person_b: e.b }) });
          vlState.selectedEdge = null; vlState.showSnackbar("Blocked edge"); await vlState.refreshOverview(); vlState.renderApp();
        });
        return;
      }
      const sel = gData.nodes.find(n => n.person_id === vlState.selectedId);
      if (!sel) {
        insp.innerHTML = `<div class="vl-insp-card"><strong>2D Network Graph</strong><span class="person-count">${gData.nodes.length} nodes • ${(gData.edges || []).filter(e => vlState.netKinds[e.kind]).length} visible links</span><span class="person-count">Click any node or line to inspect, merge, or block.</span></div>`;
        return;
      }
      insp.innerHTML = `<div class="vl-insp-card">
        <div style="display:flex;gap:10px;align-items:center">
          <img class="vl-insp-avatar" src="/face/${sel.cover_face_id}" alt=""/>
          <div><strong>${esc(sel.name)}</strong><div class="person-count">${sel.photo_count}p • Tightness ${Math.round(sel.cohesion * 100)}%</div></div>
        </div>
        <button class="btn btn-primary btn-sm" id="vlNetWarpBtn">✦ Warp Inside 3D</button>
        <button class="btn btn-sm" id="vlNetOpenBtn">Open Album</button>
      </div>`;
      const wb = document.getElementById("vlNetWarpBtn");
      if (wb) wb.onclick = () => { vlState.mode = "universe"; vlState.sub = "island"; vlState.personId = sel.person_id; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp(); };
      const ob = document.getElementById("vlNetOpenBtn");
      if (ob) ob.onclick = () => vlState.openPerson(sel.person_id);
    }
    const maxSel = document.getElementById("vlNetMaxPeople");
    if (maxSel) maxSel.onchange = e => { vlState.netMaxPeople = +e.target.value; vlState.netPositions = null; vlState.renderApp(); };
    const rst = document.getElementById("vlNetResetBtn");
    if (rst) rst.onclick = () => { vlState.cam.zoom = 1.0; vlState.netPositions = computeNetLayout(gData); draw(); };
    root.querySelectorAll("[data-vl-nk]").forEach(btn => btn.onclick = () => {
      const k = btn.dataset.vlNk; vlState.netKinds[k] = !vlState.netKinds[k]; btn.classList.toggle("active", vlState.netKinds[k]);
      vlState.netPositions = computeNetLayout(gData); draw(); refreshNetInsp();
    });
    let dragging = false, moved = false, dragNodeId = null, lastX = 0, lastY = 0;
    canvas.onmousedown = ev => {
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      dragging = true; moved = false; lastX = mx; lastY = my; dragNodeId = null;
      const hit = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
      if (hit) dragNodeId = hit.item.person_id;
    };
    canvas.onmousemove = ev => {
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      if (dragging && dragNodeId !== null && vlState.netPositions) {
        const dx = mx - lastX, dy = my - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        lastX = mx; lastY = my;
        const p = vlState.netPositions.get(dragNodeId);
        if (p) { p.x += dx / Math.max(100, (r.width * 0.5 - 48) * vlState.cam.zoom); p.y += dy / Math.max(100, (r.height * 0.5 - 48) * vlState.cam.zoom); }
        draw(); return;
      }
      const nh = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
      if (nh) {
        tip.style.display = "block"; tip.style.left = `${Math.min(r.width - 230, mx + 12)}px`; tip.style.top = `${Math.max(10, my - 10)}px`;
        tip.innerHTML = `<strong>${esc(nh.item.name)}</strong><div class="person-count">${nh.item.photo_count}p • ${Math.round(nh.item.cohesion * 100)}% tight</div>`;
        return;
      }
      const eh = (canvas._vlEdgeHits || []).find(h => pointToSegDist(mx, my, h.ax, h.ay, h.bx, h.by) <= 6);
      if (eh) {
        const na = canvas._vlNodeMap.get(eh.edge.a), nb = canvas._vlNodeMap.get(eh.edge.b);
        tip.style.display = "block"; tip.style.left = `${Math.min(r.width - 230, mx + 12)}px`; tip.style.top = `${Math.max(10, my - 10)}px`;
        tip.innerHTML = `<strong>${esc(na?.name || "")} ↔ ${esc(nb?.name || "")}</strong><div class="person-count">${Math.round(eh.edge.sim * 100)}% match</div>`;
        return;
      }
      tip.style.display = "none";
    };
    if (vlState._mouseupHandler) window.removeEventListener("mouseup", vlState._mouseupHandler);
    vlState._mouseupHandler = () => { dragging = false; dragNodeId = null; };
    window.addEventListener("mouseup", vlState._mouseupHandler);
    canvas.onclick = ev => {
      if (moved) return;
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const nh = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
      if (nh) { vlState.selectedId = nh.item.person_id; vlState.selectedEdge = null; }
      else {
        const eh = (canvas._vlEdgeHits || []).find(h => pointToSegDist(mx, my, h.ax, h.ay, h.bx, h.by) <= 6);
        vlState.selectedEdge = eh ? eh.edge : null; vlState.selectedId = null;
      }
      refreshNetInsp(); draw();
    };
    canvas.ondblclick = ev => {
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const nh = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
      if (nh) { vlState.mode = "universe"; vlState.sub = "island"; vlState.personId = nh.item.person_id; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp(); }
    };
    canvas.onwheel = ev => { ev.preventDefault(); vlState.cam.zoom = Math.max(0.55, Math.min(4.0, vlState.cam.zoom * (ev.deltaY < 0 ? 1.12 : 0.89))); draw(); };
    draw(); refreshNetInsp();
    // Re-draw lightly once initial face sprites finish loading
    setTimeout(() => { if (vlState.mode === "network" && canvas.isConnected) draw(); }, 450);
  }

  function renderPureSpaceMode(root, esc) {
    const mode = vlState.mode;
    const isRadar = mode === "face_radar";
    const isAxes = mode === "raw_axes";
    const data = isRadar ? vlState.faceRadarData : vlState.rawData;
    const faces = isRadar ? [data.target, ...data.faces] : data.faces;
    const faceMap = new Map(faces.map(f => [f.face_id, f]));
    const ev = data.explained_variance || [0, 0, 0];
    const sumEv = (ev[0] + ev[1] + ev[2]).toFixed(1);

    function buildPureInsp() {
      const sel = faceMap.get(vlState.selectedId) || (isRadar ? data.target : null);
      if (!sel) {
        if (isAxes) {
          return `
            <div class="fu-card">
              <div class="fu-eyebrow">RAW 3 AXES (100% UNTOUCHED)</div>
              <strong style="font-size:15px">${data.shown_faces} / ${data.total_faces_all.toLocaleString()} faces</strong>
              <div class="fu-muted">Literal raw numbers from SQLite BLOB: <code>emb[${data.dims[0]}]</code>, <code>emb[${data.dims[1]}]</code>, <code>emb[${data.dims[2]}]</code>. ZERO PCA, ZERO k-NN, ZERO repulsion!</div>
              <div class="fu-stat-grid">
                <div><span>Axes var</span><strong>${sumEv}%</strong></div>
                <div><span>Fidelity r</span><strong>${data.distance_fidelity}</strong></div>
                <div><span>Dims</span><strong>${data.emb_dim}</strong></div>
              </div>
              <div class="fu-muted">Top variance raw dimensions: <strong>${(data.top_var_dims || []).slice(0, 6).join(", ")}</strong></div>
              <button class="btn btn-sm btn-primary" id="prTopVarBtn">⚡ Use Top-3 Variance Axes</button>
            </div>`;
        }
        return `
          <div class="fu-card">
            <div class="fu-eyebrow">RAW PCA (INDIVIDUAL FACES)</div>
            <strong style="font-size:15px">${data.shown_faces} / ${data.total_faces_all.toLocaleString()} faces</strong>
            <div class="fu-muted">Pure linear shadow <code>(PC1, PC2, PC3)</code> of individual L2-normalized 512-D embeddings. <strong>ZERO</strong> person centroids, <strong>ZERO</strong> k-NN, <strong>ZERO</strong> repulsion.</div>
            <div class="fu-stat-grid">
              <div><span>Var kept</span><strong style="color:#fbbf24">${sumEv}%</strong></div>
              <div><span>Fidelity r</span><strong style="color:${data.distance_fidelity >= 0.45 ? "#34d399" : "#fbbf24"}">${data.distance_fidelity}</strong></div>
              <div><span>Build</span><strong>${data.compute_ms}ms</strong></div>
            </div>
            <div class="fu-muted">PC1: ${ev[0]}% • PC2: ${ev[1]}% • PC3: ${ev[2]}%<br>Baaki ${(100 - parseFloat(sumEv)).toFixed(1)}% information 509 hidden dimensions mein hai.</div>
            <div class="fu-muted">Click any face to inspect raw coords or launch <strong>Exact Metric Radar</strong>!</div>
          </div>`;
      }

      return `
        <div class="fu-card">
          <div style="display:flex;gap:10px;align-items:center">
            <img class="fu-hero-avatar" src="/face/${sel.face_id}" style="border-color:${isRadar ? (sel.is_target ? "#fff" : (sel.same_person ? "#34d399" : "#f472b6")) : colorForId(sel.person_id)}" alt=""/>
            <div style="min-width:0;flex:1">
              <div class="fu-eyebrow">${isRadar ? (sel.is_target ? "RADAR CENTER (0,0,0)" : (sel.same_person ? "SAME PERSON" : "DIFFERENT PERSON")) : "UNTOUCHED FACE VECTOR"}</div>
              <strong style="font-size:14px;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(sel.person_name)}</strong>
              <span class="fu-muted">${sel.year || "—"} • ${esc(sel.file_name).slice(0, 26)}</span>
            </div>
          </div>
          ${isRadar ? `
            <div class="fu-stat-grid">
              <div><span>Dist d</span><strong style="color:${simColor(sel.sim, 0.25, 0.80)}">${sel.cosine_dist.toFixed(4)}</strong></div>
              <div><span>Angle θ</span><strong>${sel.angle_deg}°</strong></div>
              <div><span>Chord</span><strong>${sel.chord_dist.toFixed(4)}</strong></div>
            </div>
            <div class="fu-muted">Center search: ${data.searched_faces.toLocaleString()} faces • Same: <strong style="color:#34d399">${data.same_count}</strong> • Diff: <strong style="color:#f472b6">${data.diff_count}</strong></div>` : `
            <div class="fu-stat-grid">
              <div><span>${isAxes ? `dim[${data.dims[0]}]` : "PC1"}</span><strong>${sel.raw_x.toFixed(4)}</strong></div>
              <div><span>${isAxes ? `dim[${data.dims[1]}]` : "PC2"}</span><strong>${sel.raw_y.toFixed(4)}</strong></div>
              <div><span>${isAxes ? `dim[${data.dims[2]}]` : "PC3"}</span><strong>${sel.raw_z.toFixed(4)}</strong></div>
            </div>`}
          <div class="fu-btn-row">
            <button class="btn btn-primary btn-sm" id="prOpenPhotoBtn">Open Photo</button>
            ${!sel.is_target ? `<button class="btn btn-sm" id="prCenterRadarBtn">◉ Radar From Here</button>` : ""}
            ${sel.person_id ? `<button class="btn btn-sm" id="prOpenPersonBtn">Open Person</button>` : ""}
          </div>
        </div>
        ${isRadar && sel.is_target ? `
          <div class="fu-card"><div class="fu-eyebrow">CLOSEST IN ALL ${data.searched_faces.toLocaleString()} FACES</div>
            <div class="fu-list">${data.faces.slice(0, 12).map(f => `
              <button class="fu-row" data-pr-fly="${f.face_id}">
                <img src="/face/${f.face_id}" alt=""/>
                <div class="fu-row-main"><strong>${esc(f.person_name)}</strong><span>d=${f.cosine_dist.toFixed(3)} • ${f.angle_deg}°${f.same_person ? " • Same" : " • Diff"}</span></div>
                <span class="fu-badge" style="color:${f.same_person ? "#34d399" : "#f472b6"}">${Math.round(f.sim * 100)}%</span>
              </button>`).join("")}</div>
          </div>` : ""}
      `;
    }

    root.innerHTML = `
      ${topModeBarHtml()}
      <div class="fu-shell">
        <div class="fu-stage" id="prStage">
          <canvas class="fu-canvas" id="prCanvas"></canvas>
          <div class="fu-hud-top">
            ${isRadar ? `
              <span class="fu-pill active" style="cursor:default">Exact Metric Radar • r = 1 − sim (0% radial error)</span>
              <select class="fu-pill-select" id="prRadarLimit">
                ${[80, 140, 220, 280].map(v => `<option value="${v}" ${vlState.radarLimit === v ? "selected" : ""}>${v} faces</option>`).join("")}
              </select>
              <button class="fu-pill ${vlState.radarIncludeFar ? "active" : ""}" id="prFarToggleBtn">${vlState.radarIncludeFar ? "Near + Far Shells" : "Closest Only"}</button>
            ` : isAxes ? `
              <label class="fu-pill" style="display:inline-flex;align-items:center;gap:4px">X <input id="prDimX" type="number" min="0" max="${data.emb_dim - 1}" value="${data.dims[0]}" style="width:52px;background:transparent;color:#fff;border:1px solid rgba(148,163,184,0.35);border-radius:6px;padding:1px 4px"/></label>
              <label class="fu-pill" style="display:inline-flex;align-items:center;gap:4px">Y <input id="prDimY" type="number" min="0" max="${data.emb_dim - 1}" value="${data.dims[1]}" style="width:52px;background:transparent;color:#fff;border:1px solid rgba(148,163,184,0.35);border-radius:6px;padding:1px 4px"/></label>
              <label class="fu-pill" style="display:inline-flex;align-items:center;gap:4px">Z <input id="prDimZ" type="number" min="0" max="${data.emb_dim - 1}" value="${data.dims[2]}" style="width:52px;background:transparent;color:#fff;border:1px solid rgba(148,163,184,0.35);border-radius:6px;padding:1px 4px"/></label>
              <button class="fu-pill active" id="prApplyAxesBtn">Apply</button>
              <button class="fu-pill" id="prTopVarHudBtn">⚡ Top Var</button>
              <select class="fu-pill-select" id="prMaxFaces">
                ${[250, 650, 1000, 1500].map(v => `<option value="${v}" ${vlState.rawMaxFaces === v ? "selected" : ""}>${v} faces</option>`).join("")}
              </select>
            ` : `
              <span class="fu-pill active" style="cursor:default">Untouched Raw PCA • ${sumEv}% variance • ZERO repulsion</span>
              <select class="fu-pill-select" id="prMaxFaces">
                ${[250, 650, 1000, 1500].map(v => `<option value="${v}" ${vlState.rawMaxFaces === v ? "selected" : ""}>${v} faces</option>`).join("")}
              </select>
            `}
            <span style="flex:1"></span>
            <button class="fu-pill active" id="prFsBtn" title="Fullscreen">⛶ Fullscreen</button>
          </div>
          <div class="fu-hud-bottom">
            <span class="fu-pill" style="cursor:default">${isRadar ? "Green = same person • Pink = different person • Hover any face for exact ruler" : "Static untouched coordinates • Drag orbit • Shift+Drag pan • Scroll zoom"}</span>
            <button class="fu-pill ${vlState.autoDrift ? "active" : ""}" id="prDriftBtn">Drift</button>
            <button class="fu-pill" id="prResetBtn">Reset</button>
          </div>
          <div class="fu-tooltip" id="prTip"></div>
        </div>
        <aside class="fu-inspector" id="prInsp">${buildPureInsp()}</aside>
      </div>
    `;
    bindModeTabs(root);

    const stage = document.getElementById("prStage");
    const canvas = document.getElementById("prCanvas");
    const tip = document.getElementById("prTip");
    const insp = document.getElementById("prInsp");
    vlState._activeCanvas = canvas;

    function refreshPrInsp() {
      if (!insp) return;
      insp.innerHTML = buildPureInsp();
      bindPrInsp();
    }

    function applyTopVar() {
      const tv = data.top_var_dims || [0, 1, 2];
      vlState.rawDims = [tv[0] ?? 0, tv[1] ?? 1, tv[2] ?? 2];
      vlState.renderApp();
    }

    function bindPrInsp() {
      const b = id => document.getElementById(id);
      if (b("prTopVarBtn")) b("prTopVarBtn").onclick = applyTopVar;
      if (b("prOpenPhotoBtn")) b("prOpenPhotoBtn").onclick = () => {
        const f = faceMap.get(vlState.selectedId) || (isRadar ? data.target : null);
        if (f) vlState.openMediaById(f);
      };
      if (b("prOpenPersonBtn")) b("prOpenPersonBtn").onclick = () => {
        const f = faceMap.get(vlState.selectedId) || (isRadar ? data.target : null);
        if (f && f.person_id) vlState.openPerson(f.person_id);
      };
      if (b("prCenterRadarBtn")) b("prCenterRadarBtn").onclick = () => {
        const f = faceMap.get(vlState.selectedId);
        if (!f) return;
        vlState.mode = "face_radar";
        vlState.radarFaceId = f.face_id;
        vlState.selectedId = f.face_id;
        vlState.cam.tx = 0; vlState.cam.ty = 0; vlState.cam.tz = 0; vlState.cam.zoom = 1.1; vlState.cam.fly = null;
        vlState.renderApp();
      };
      if (insp) insp.querySelectorAll("[data-pr-fly]").forEach(btn => btn.onclick = () => {
        const fid = +btn.dataset.prFly;
        const f = faceMap.get(fid);
        if (f) { vlState.selectedId = fid; flyToItem(f, 1.85); refreshPrInsp(); }
      });
    }
    bindPrInsp();

    const mf = document.getElementById("prMaxFaces"); if (mf) mf.onchange = e => { vlState.rawMaxFaces = +e.target.value; vlState.renderApp(); };
    const rl = document.getElementById("prRadarLimit"); if (rl) rl.onchange = e => { vlState.radarLimit = +e.target.value; vlState.renderApp(); };
    const ft = document.getElementById("prFarToggleBtn"); if (ft) ft.onclick = () => { vlState.radarIncludeFar = !vlState.radarIncludeFar; vlState.renderApp(); };
    const tvb = document.getElementById("prTopVarHudBtn"); if (tvb) tvb.onclick = applyTopVar;
    const apb = document.getElementById("prApplyAxesBtn"); if (apb) apb.onclick = () => {
      const clamp = v => Math.max(0, Math.min(data.emb_dim - 1, Math.floor(Number(v) || 0)));
      vlState.rawDims = [clamp(document.getElementById("prDimX").value), clamp(document.getElementById("prDimY").value), clamp(document.getElementById("prDimZ").value)];
      vlState.renderApp();
    };
    const fsb = document.getElementById("prFsBtn"); if (fsb) fsb.onclick = () => {
      if (document.fullscreenElement === stage) document.exitFullscreen().catch(() => {});
      else if (stage.requestFullscreen) stage.requestFullscreen().catch(() => stage.classList.toggle("pu-fullscreen"));
      else stage.classList.toggle("pu-fullscreen");
    };
    const drb = document.getElementById("prDriftBtn"); if (drb) drb.onclick = () => { vlState.autoDrift = !vlState.autoDrift; drb.classList.toggle("active", vlState.autoDrift); };
    const rsb = document.getElementById("prResetBtn"); if (rsb) rsb.onclick = () => resetCamera();

    function drawPure() {
      const { ctx, w, h } = resizeCanvas(canvas);
      const cam = vlState.cam;
      const dark = isDarkTheme();
      drawBackdrop(ctx, w, h, cam, 0, dark);

      // Clean X/Y/Z axis crosshairs
      const axes = isAxes
        ? [[[-1.05, 0, 0], [1.05, 0, 0], `dim[${data.dims[0]}]`], [[0, -1.05, 0], [0, 1.05, 0], `dim[${data.dims[1]}]`], [[0, 0, -1.05], [0, 0, 1.05], `dim[${data.dims[2]}]`]]
        : isRadar
          ? [[[-1.05, 0, 0], [1.05, 0, 0], ""], [[0, -0.85, 0], [0, 0.85, 0], ""], [[0, 0, -1.05], [0, 0, 1.05], ""]]
          : [[[-1.05, 0, 0], [1.05, 0, 0], "PC1"], [[0, -1.05, 0], [0, 1.05, 0], "PC2"], [[0, 0, -1.05], [0, 0, 1.05], "PC3"]];
      ctx.save();
      ctx.font = "600 10.5px system-ui, sans-serif";
      for (const [a, b, lbl] of axes) {
        const pa = projectPoint(a[0], a[1], a[2], w, h, cam);
        const pb = projectPoint(b[0], b[1], b[2], w, h, cam);
        if (!pa || !pb) continue;
        ctx.strokeStyle = dark ? "rgba(148,163,184,0.22)" : "rgba(15,23,42,0.18)";
        ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(pa.sx, pa.sy); ctx.lineTo(pb.sx, pb.sy); ctx.stroke();
        if (lbl) { ctx.fillStyle = dark ? "#93c5fd" : "#1d4ed8"; ctx.fillText(lbl, pb.sx + 5, pb.sy + 3); }
      }
      ctx.restore();

      if (isRadar) {
        const rings = [
          { r: 0.2, lbl: "d=0.20 • 80% • 37°", col: "52,211,153" },
          { r: 0.4, lbl: "d=0.40 • 60% • 53°", col: "56,189,248" },
          { r: 0.6, lbl: "d=0.60 • 40% • 66°", col: "251,191,36" },
          { r: 0.8, lbl: "d=0.80 • 20% • 78°", col: "244,63,94" },
        ];
        for (const rg of rings) {
          ctx.beginPath(); let st = false;
          for (let i = 0; i <= 72; i++) {
            const ang = (i / 72) * Math.PI * 2;
            const p = projectPoint(Math.cos(ang) * rg.r, 0, Math.sin(ang) * rg.r, w, h, cam);
            if (!p) { st = false; continue; }
            if (!st) { ctx.moveTo(p.sx, p.sy); st = true; } else ctx.lineTo(p.sx, p.sy);
          }
          ctx.strokeStyle = `rgba(${rg.col},${dark ? 0.30 : 0.48})`; ctx.lineWidth = 1.25; ctx.stroke();
          const lp = projectPoint(rg.r, 0, 0, w, h, cam);
          if (lp) {
            ctx.font = "600 10px system-ui, sans-serif";
            const tw = ctx.measureText(rg.lbl).width + 8;
            ctx.fillStyle = dark ? "rgba(4,8,18,0.84)" : "rgba(255,255,255,0.9)";
            ctx.fillRect(lp.sx - tw * 0.5, lp.sy - 7, tw, 14);
            ctx.fillStyle = `rgb(${rg.col})`; ctx.textAlign = "center"; ctx.textBaseline = "middle";
            ctx.fillText(rg.lbl, lp.sx, lp.sy);
          }
        }
      }

      const proj = [];
      const pMap = new Map();
      for (const f of faces) {
        const p = projectPoint(f.x, f.y, f.z, w, h, cam);
        if (!p || p.sx < -50 || p.sx > w + 50 || p.sy < -50 || p.sy > h + 50) continue;
        const baseR = f.is_target ? 22 : (isRadar ? 13 : 7.5);
        const r = Math.max(4, Math.min(34, baseR * p.persp * Math.pow(Math.max(0.55, cam.zoom), 0.7)));
        const e = { item: f, id: f.face_id, sx: p.sx, sy: p.sy, depth: p.depth, r };
        proj.push(e); pMap.set(f.face_id, e);
      }

      // Live exact laser ruler in Face Radar
      if (isRadar) {
        const tp = pMap.get(data.target.face_id);
        const hov = vlState.hoveredItem ? pMap.get(vlState.hoveredItem.face_id) : null;
        const sel = vlState.selectedId && vlState.selectedId !== data.target.face_id ? pMap.get(vlState.selectedId) : null;
        const focus = hov && hov.id !== data.target.face_id ? hov : sel;
        if (tp && focus) {
          const f = focus.item;
          const col = f.same_person ? "#34d399" : "#f472b6";
          ctx.save();
          ctx.strokeStyle = col; ctx.lineWidth = 2.2;
          ctx.beginPath(); ctx.moveTo(tp.sx, tp.sy); ctx.lineTo(focus.sx, focus.sy); ctx.stroke();
          const mx = (tp.sx + focus.sx) * 0.5, my = (tp.sy + focus.sy) * 0.5;
          const lbl = `d=${f.cosine_dist.toFixed(4)} • ${Math.round(f.sim * 100)}% • ${f.angle_deg}°`;
          ctx.font = "700 10.5px system-ui, sans-serif";
          const tw = ctx.measureText(lbl).width + 12;
          ctx.fillStyle = dark ? "rgba(4,8,18,0.9)" : "rgba(255,255,255,0.95)";
          ctx.fillRect(mx - tw * 0.5, my - 9, tw, 18);
          ctx.fillStyle = col; ctx.textAlign = "center"; ctx.textBaseline = "middle";
          ctx.fillText(lbl, mx, my);
          ctx.restore();
        }
      }

      proj.sort((a, b) => b.depth - a.depth);
      canvas._prHits = proj;
      for (const p of proj) {
        const f = p.item;
        const isSel = f.face_id === vlState.selectedId || !!f.is_target;
        const isHov = vlState.hoveredItem && vlState.hoveredItem.face_id === f.face_id;
        const drawR = isSel ? p.r * 1.25 : (isHov ? p.r * 1.18 : p.r);
        const col = isRadar
          ? (f.is_target ? "#ffffff" : (f.same_person ? "#34d399" : "#f472b6"))
          : colorForId(f.person_id);
        const spr = (isSel || isHov || drawR >= 7) ? getFaceSprite(f.face_id) : null;
        ctx.save();
        if (spr) ctx.drawImage(spr, p.sx - drawR, p.sy - drawR, drawR * 2, drawR * 2);
        else { ctx.fillStyle = col; ctx.beginPath(); ctx.arc(p.sx, p.sy, drawR, 0, Math.PI * 2); ctx.fill(); }
        ctx.strokeStyle = isSel ? "#fff" : (isHov ? "#e0f2fe" : col);
        ctx.lineWidth = isSel ? 2.6 : (isHov ? 2.2 : 1.3);
        ctx.beginPath(); ctx.arc(p.sx, p.sy, drawR, 0, Math.PI * 2); ctx.stroke();
        ctx.restore();
      }
    }

    let dragging = false, panning = false, moved = false, lastX = 0, lastY = 0;
    canvas.oncontextmenu = ev => ev.preventDefault();
    canvas.onmousedown = ev => {
      const r = canvas.getBoundingClientRect();
      lastX = ev.clientX - r.left; lastY = ev.clientY - r.top;
      dragging = true; panning = ev.button === 2 || ev.shiftKey; moved = false;
      vlState.cam.fly = null; vlState.cam.vyaw = 0; vlState.cam.vpitch = 0;
    };
    canvas.onmousemove = ev => {
      const r = canvas.getBoundingClientRect();
      const mx = ev.clientX - r.left, my = ev.clientY - r.top;
      if (dragging) {
        const dx = mx - lastX, dy = my - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        lastX = mx; lastY = my;
        if (panning) panCameraByScreenDelta(dx, dy, r.width, r.height);
        else { vlState.cam.yaw += dx * 0.0075; vlState.cam.pitch = Math.max(-1.42, Math.min(1.42, vlState.cam.pitch + dy * 0.0075)); }
        return;
      }
      const hit = (canvas._prHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= Math.max(8, h.r + 3));
      vlState.hoveredItem = hit ? hit.item : null;
      if (hit) {
        const f = hit.item;
        const txt = isRadar && !f.is_target
          ? `d=${f.cosine_dist.toFixed(4)} • ${Math.round(f.sim * 100)}% • ${f.angle_deg}° • ${f.same_person ? "Same" : "Diff"}`
          : (isAxes ? `[${f.raw_x.toFixed(3)}, ${f.raw_y.toFixed(3)}, ${f.raw_z.toFixed(3)}]` : `PC(${f.raw_x.toFixed(3)}, ${f.raw_y.toFixed(3)}, ${f.raw_z.toFixed(3)})`);
        tip.innerHTML = `<div style="display:flex;gap:8px;align-items:center"><img src="/face/${f.face_id}" style="width:38px;height:38px;border-radius:50%;object-fit:cover"/><div><strong>${esc(f.person_name)}</strong><div class="fu-muted">${txt}</div></div></div>`;
        tip.style.display = "block";
        tip.style.left = `${Math.min(r.width - 255, Math.max(10, mx + 12))}px`;
        tip.style.top = `${Math.max(10, my - 10)}px`;
      } else {
        tip.style.display = "none";
      }
    };
    if (vlState._mouseupHandler) window.removeEventListener("mouseup", vlState._mouseupHandler);
    vlState._mouseupHandler = () => { dragging = false; panning = false; };
    window.addEventListener("mouseup", vlState._mouseupHandler);
    canvas.onclick = ev => {
      if (moved) return;
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const hit = (canvas._prHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= Math.max(8, h.r + 3));
      if (hit) { vlState.selectedId = hit.id; flyToItem(hit.item, Math.max(vlState.cam.zoom, 1.45)); }
      else vlState.selectedId = isRadar ? data.target.face_id : null;
      refreshPrInsp();
    };
    canvas.ondblclick = ev => {
      const r = canvas.getBoundingClientRect(), mx = ev.clientX - r.left, my = ev.clientY - r.top;
      const hit = (canvas._prHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= Math.max(8, h.r + 3));
      if (!hit) { resetCamera(); return; }
      vlState.mode = "face_radar"; vlState.radarFaceId = hit.id; vlState.selectedId = hit.id;
      vlState.cam.tx = 0; vlState.cam.ty = 0; vlState.cam.tz = 0; vlState.cam.zoom = 1.1; vlState.cam.fly = null;
      vlState.renderApp();
    };
    canvas.onwheel = ev => { ev.preventDefault(); vlState.cam.fly = null; vlState.cam.zoom = Math.max(0.45, Math.min(5.8, vlState.cam.zoom * (ev.deltaY < 0 ? 1.14 : 0.88))); };

    const tick = () => {
      if (vlState._activeCanvas !== canvas || !canvas.isConnected) { stopAnim(); return; }
      const cam = vlState.cam;
      if (cam.fly) {
        cam.tx = lerp(cam.tx, cam.fly.tx, 0.13); cam.ty = lerp(cam.ty, cam.fly.ty, 0.13); cam.tz = lerp(cam.tz, cam.fly.tz, 0.13);
        cam.zoom = lerp(cam.zoom, cam.fly.zoom, 0.13);
        if (cam.fly.yaw != null) cam.yaw = lerp(cam.yaw, cam.fly.yaw, 0.13);
        if (cam.fly.pitch != null) cam.pitch = lerp(cam.pitch, cam.fly.pitch, 0.13);
        if (Math.abs(cam.tx - cam.fly.tx) < 0.004 && Math.abs(cam.ty - cam.fly.ty) < 0.004 && Math.abs(cam.tz - cam.fly.tz) < 0.004 && Math.abs(cam.zoom - cam.fly.zoom) < 0.01) cam.fly = null;
      } else if (vlState.autoDrift && !dragging) {
        cam.yaw += 0.0016;
      }
      drawPure();
      vlState.rafId = requestAnimationFrame(tick);
    };
    vlState.rafId = requestAnimationFrame(tick);
  }

  async function renderVectorLab(root, mySeq, isCurrentSeq, hooks) {
    Object.assign(vlState, hooks);
    stopAnim();
    const esc = vlState.esc;

    try {
      if (vlState.mode === "duplicates") {
        vlState.dupData = await vlState.api(`/api/vector-lab/duplicates?min_photos=${vlState.dupMinPhotos}&min_sim=${vlState.dupMinSim}&limit=120`);
      } else if (vlState.mode === "histogram") {
        vlState.histData = await vlState.api("/api/vector-lab/histogram");
      } else if (vlState.mode === "network") {
        vlState.galaxyData = await vlState.api(`/api/vector-lab/galaxy?min_photos=${vlState.minPhotos}&max_people=${vlState.netMaxPeople}`);
        vlState.netPositions = null;
      } else if (vlState.mode === "raw_pca" || vlState.mode === "raw_axes") {
        const qp = new URLSearchParams({
          mode: vlState.mode,
          max_faces: String(vlState.rawMaxFaces),
          dim_x: String(vlState.rawDims[0]),
          dim_y: String(vlState.rawDims[1]),
          dim_z: String(vlState.rawDims[2]),
        });
        vlState.rawData = await vlState.api(`/api/vector-lab/raw-faces?${qp.toString()}`);
      } else if (vlState.mode === "face_radar") {
        if (!vlState.radarFaceId) {
          if (vlState.universeData && vlState.universeData.nodes && vlState.universeData.nodes.length) {
            vlState.radarFaceId = vlState.universeData.nodes[0].cover_face_id;
          } else {
            const seedRaw = await vlState.api("/api/vector-lab/raw-faces?mode=raw_pca&max_faces=50");
            vlState.radarFaceId = seedRaw.faces && seedRaw.faces.length ? seedRaw.faces[0].face_id : null;
          }
        }
        if (!vlState.radarFaceId) throw new Error("No faces available yet.");
        vlState.faceRadarData = await vlState.api(`/api/vector-lab/face-radar/${vlState.radarFaceId}?limit=${vlState.radarLimit}&include_far=${vlState.radarIncludeFar}`);
      } else if (vlState.sub === "island" && vlState.personId) {
        if (!vlState.universeData) {
          vlState.universeData = await vlState.api(`/api/vector-lab/universe?min_photos=${vlState.minPhotos}&max_people=${vlState.maxPeople}&layout=${vlState.layout}`);
        }
        vlState.islandData = await vlState.api(`/api/vector-lab/universe/island/${vlState.personId}?max_faces=240&neighbor_faces=36`);
      } else {
        vlState.sub = "cosmos";
        vlState.universeData = await vlState.api(`/api/vector-lab/universe?min_photos=${vlState.minPhotos}&max_people=${vlState.maxPeople}&layout=${vlState.layout}`);
      }
    } catch (e) {
      if (!isCurrentSeq()) return;
      if (vlState.sub === "island") {
        vlState.sub = "cosmos";
        vlState.personId = null;
        vlState.selectedId = null;
        vlState.renderApp();
        return;
      }
      root.innerHTML = `<div class="empty-state"><h3>Face Universe unavailable</h3><p>${esc(e.message)}</p></div>`;
      return;
    }
    if (!isCurrentSeq()) return;

    if (vlState.mode === "duplicates") { await renderDuplicatesMode(root, esc); return; }
    if (vlState.mode === "histogram") { renderHistogramMode(root); return; }
    if (vlState.mode === "network") { renderNetworkMode(root, esc); return; }
    if (vlState.mode === "raw_pca" || vlState.mode === "raw_axes" || vlState.mode === "face_radar") { renderPureSpaceMode(root, esc); return; }

    // === 3D FACE UNIVERSE HERO VIEW ===
    const isCosmos = vlState.sub === "cosmos";
    const data = isCosmos ? vlState.universeData : vlState.islandData;
    const yr = data && data.year_range ? data.year_range : [null, null];
    const eraLegend = vlState.colorLens === "era" && yr[0] != null
      ? `<span class="fu-era-legend"><span>${yr[0]}</span><i class="fu-era-bar"></i><span>${yr[1]}</span></span>`
      : "";

    const pickerList = (vlState.universeData && vlState.universeData.search_index) || [];
    const curOutTh = !isCosmos && vlState.islandData ? (vlState.outlierThresh ?? vlState.islandData.person.outlier_thresh) : 0.35;
    root.innerHTML = `
      ${topModeBarHtml()}
      <div class="fu-shell">
        <div class="fu-stage" id="fuStage">
          <canvas class="fu-canvas" id="fuCanvas"></canvas>

          <div class="fu-hud-top">
            ${isCosmos ? `
              <div class="fu-search-wrap">
                <input type="text" id="fuSearch" placeholder="Fly to person… (/)" value="${esc(vlState.searchQuery)}" autocomplete="off"/>
                <div class="fu-search-results" id="fuSearchResults"></div>
              </div>
              <select class="fu-pill-select" id="fuLayoutSel" title="3D projection math">
                <option value="umap" ${vlState.layout === "umap" ? "selected" : ""}>k-NN Space</option>
                <option value="pca" ${vlState.layout === "pca" ? "selected" : ""}>Linear PCA</option>
              </select>
              <select class="fu-pill-select" id="fuMinPhotosSel" title="Minimum photos per island">
                ${[2, 5, 10, 20].map(v => `<option value="${v}" ${vlState.minPhotos === v ? "selected" : ""}>${v}+ photos</option>`).join("")}
              </select>
              <select class="fu-pill-select" id="fuMaxPeopleSel" title="Maximum islands shown">
                ${[55, 120, 240, 400, 550].map(v => `<option value="${v}" ${vlState.maxPeople === v ? "selected" : ""}>Top ${v}</option>`).join("")}
              </select>
            ` : `
              <button class="fu-pill active" id="fuIslandBackPill">← Universe</button>
              <select class="fu-pill-select" id="fuPersonSel" title="Jump to person island" style="max-width:190px">
                ${pickerList.slice(0, 200).map(p => `<option value="${p.person_id}" ${p.person_id === vlState.personId ? "selected" : ""}>${esc(p.name)} (${p.photo_count}p)</option>`).join("")}
              </select>
              <label class="fu-pill" style="display:inline-flex;align-items:center;gap:6px;cursor:default">
                Outlier &lt; <strong id="fuOutVal">${Math.round(curOutTh * 100)}%</strong>
                <input type="range" id="fuOutSlider" min="0.15" max="0.70" step="0.01" value="${curOutTh}" style="width:82px"/>
              </label>
            `}
          </div>

          <div class="fu-hud-bottom">
            <div class="fu-pill-group">
              <button class="fu-pill ${vlState.colorLens === "identity" ? "active" : ""}" data-fu-lens="identity">Identity</button>
              <button class="fu-pill ${vlState.colorLens === "era" ? "active" : ""}" data-fu-lens="era">Era</button>
              <button class="fu-pill ${vlState.colorLens === "tightness" ? "active" : ""}" data-fu-lens="tightness">${isCosmos ? "Tightness" : "Match"}</button>
              <button class="fu-pill ${vlState.colorLens === "video" ? "active" : ""}" data-fu-lens="video">Video</button>
            </div>
            <div class="fu-pill-group">
              <button class="fu-pill ${vlState.linkMode === "off" ? "active" : ""}" data-fu-link="off">Links Off</button>
              <button class="fu-pill ${vlState.linkMode === "similarity" ? "active" : ""}" data-fu-link="similarity">512-D Sim</button>
              ${isCosmos ? `<button class="fu-pill ${vlState.linkMode === "together" ? "active" : ""}" data-fu-link="together">Together</button>` : ""}
            </div>
            <div class="fu-pill-group">
              <button class="fu-pill ${vlState.showLabels ? "active" : ""}" id="fuLabelsBtn">Labels</button>
              <button class="fu-pill ${vlState.autoDrift ? "active" : ""}" id="fuDriftBtn">Drift</button>
              <button class="fu-pill" id="fuResetBtn" title="Shortcut: R">Reset</button>
            </div>
            ${eraLegend}
          </div>

          <div class="fu-tooltip" id="fuTip"></div>
        </div>

        <aside class="fu-inspector" id="fuInsp">${buildUniverseInspectorHtml()}</aside>
      </div>
    `;

    bindModeTabs(root);

    const canvas = document.getElementById("fuCanvas");
    const tip = document.getElementById("fuTip");
    const insp = document.getElementById("fuInsp");
    vlState._activeCanvas = canvas;

    function refreshInsp() {
      if (!insp) return;
      insp.innerHTML = buildUniverseInspectorHtml();
      bindInsp();
    }

    function warpIntoPerson(pid) {
      vlState.sub = "island";
      vlState.personId = pid;
      vlState.selectedId = null;
      vlState.hoveredItem = null;
      vlState.cam.tx = 0; vlState.cam.ty = 0; vlState.cam.tz = 0; vlState.cam.zoom = 1.12; vlState.cam.fly = null;
      vlState.renderApp();
    }

    function backToCosmos() {
      vlState.sub = "cosmos";
      vlState.personId = null;
      vlState.selectedId = null;
      vlState.hoveredItem = null;
      vlState.cam.tx = 0; vlState.cam.ty = 0; vlState.cam.tz = 0; vlState.cam.zoom = 1.05; vlState.cam.fly = null;
      vlState.renderApp();
    }

    function bindInsp() {
      if (!insp) return;
      insp.querySelectorAll("[data-fu-fly]").forEach(el => {
        el.onclick = () => {
          const pid = +el.dataset.fuFly;
          const target = vlState.universeData && vlState.universeData.nodes.find(n => n.person_id === pid);
          if (target) {
            vlState.selectedId = pid;
            flyToItem(target, 1.9);
            refreshInsp();
          }
        };
      });
      insp.querySelectorAll("[data-fu-face]").forEach(el => {
        el.onclick = () => {
          const fid = +el.dataset.fuFace;
          if (!vlState.islandData) return;
          const target = [...vlState.islandData.faces, ...(vlState.islandData.neighbors || [])].find(f => f.face_id === fid);
          if (target) {
            vlState.selectedId = fid;
            flyToItem(target, 1.8);
            refreshInsp();
          }
        };
      });
      insp.querySelectorAll("[data-fu-merge]").forEach(btn => {
        btn.onclick = () => vlState.safeAction(async () => {
          const otherPid = +btn.dataset.fuMerge;
          const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [otherPid], target_id: vlState.selectedId }) });
          vlState.lastMergeUndoable = !!res.undo_available;
          vlState.showSnackbar("Merged into selected person");
          await vlState.refreshOverview();
          vlState.renderApp();
        });
      });
      insp.querySelectorAll("[data-fu-block]").forEach(btn => {
        btn.onclick = () => vlState.safeAction(async () => {
          const otherPid = +btn.dataset.fuBlock;
          await vlState.api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: vlState.selectedId, person_b: otherPid }) });
          vlState.showSnackbar("Marked different");
          await vlState.refreshOverview();
          vlState.renderApp();
        });
      });
      const b = id => document.getElementById(id);
      if (b("fuWarpInBtn")) b("fuWarpInBtn").onclick = () => warpIntoPerson(vlState.selectedId);
      if (b("fuOpenAlbumBtn")) b("fuOpenAlbumBtn").onclick = () => vlState.openPerson(vlState.selectedId);
      if (b("fuRenameBtn")) b("fuRenameBtn").onclick = () => vlState.safeAction(async () => {
        const cur = vlState.universeData.nodes.find(n => n.person_id === vlState.selectedId);
        const nm = prompt("Rename person (blank = Unnamed):", cur && cur.is_named ? cur.name : "");
        if (nm === null) return;
        await vlState.api(`/api/people/${vlState.selectedId}/rename`, { method: "POST", body: JSON.stringify({ name: nm }) });
        vlState.showSnackbar("Renamed");
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (b("fuBackCosmosBtn")) b("fuBackCosmosBtn").onclick = backToCosmos;
      if (b("fuOpenAlbumIslandBtn")) b("fuOpenAlbumIslandBtn").onclick = () => vlState.openPerson(vlState.islandData.person.person_id);
      if (b("fuOpenPhotoBtn")) b("fuOpenPhotoBtn").onclick = () => {
        const all = [...vlState.islandData.faces, ...(vlState.islandData.neighbors || [])];
        const f = all.find(x => x.face_id === vlState.selectedId);
        if (f) vlState.openMediaById(f);
      };
      if (b("fuLaunchFaceRadarBtn")) b("fuLaunchFaceRadarBtn").onclick = () => {
        if (!vlState.selectedId) return;
        vlState.mode = "face_radar";
        vlState.radarFaceId = vlState.selectedId;
        vlState.cam.tx = 0; vlState.cam.ty = 0; vlState.cam.tz = 0; vlState.cam.zoom = 1.1; vlState.cam.fly = null;
        vlState.renderApp();
      };
      if (b("fuWarpForeignBtn")) b("fuWarpForeignBtn").onclick = () => {
        const f = (vlState.islandData.neighbors || []).find(x => x.face_id === vlState.selectedId);
        if (f && f.person_id) warpIntoPerson(f.person_id);
      };
      if (b("fuMergeForeignBtn")) b("fuMergeForeignBtn").onclick = () => vlState.safeAction(async () => {
        const f = (vlState.islandData.neighbors || []).find(x => x.face_id === vlState.selectedId);
        if (!f || !f.person_id) return;
        if (!confirm(`Merge "${f.person_name}" into "${vlState.islandData.person.name}"?`)) return;
        const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [f.person_id], target_id: vlState.islandData.person.person_id }) });
        vlState.lastMergeUndoable = !!res.undo_available;
        vlState.showSnackbar(`Merged "${f.person_name}"!`);
        vlState.selectedId = null;
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (b("fuSetCoverBtn")) b("fuSetCoverBtn").onclick = () => vlState.safeAction(async () => {
        await vlState.api(`/api/people/${vlState.islandData.person.person_id}/cover`, { method: "POST", body: JSON.stringify({ face_id: vlState.selectedId }) });
        vlState.showSnackbar("Cover updated");
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (b("fuSplitFaceBtn")) b("fuSplitFaceBtn").onclick = () => vlState.safeAction(async () => {
        const nm = prompt("New person name (blank = Unnamed):");
        if (nm === null) return;
        await vlState.api("/api/faces/split", { method: "POST", body: JSON.stringify({ face_ids: [vlState.selectedId], old_person_id: vlState.islandData.person.person_id, new_name: nm }) });
        vlState.showSnackbar("Split to new person");
        vlState.selectedId = null;
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (b("fuEjectFaceBtn")) b("fuEjectFaceBtn").onclick = () => vlState.safeAction(async () => {
        await vlState.api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: [vlState.selectedId], person_id: vlState.islandData.person.person_id, suggest_similar: false }) });
        vlState.showSnackbar("Ejected & blocked face");
        vlState.selectedId = null;
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (b("fuIgnoreFaceBtn")) b("fuIgnoreFaceBtn").onclick = () => vlState.safeAction(async () => {
        await vlState.api("/api/faces/ignore", { method: "POST", body: JSON.stringify({ face_ids: [vlState.selectedId] }) });
        vlState.showSnackbar("Ignored face box");
        vlState.selectedId = null;
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (b("fuRejectAllOutliersBtn")) b("fuRejectAllOutliersBtn").onclick = () => vlState.safeAction(async () => {
        const thOut = vlState.outlierThresh ?? vlState.islandData.person.outlier_thresh;
        const ids = vlState.islandData.faces.filter(f => f.sim < thOut).map(f => f.face_id);
        if (!ids.length || !confirm(`Remove ${ids.length} outlier face(s) (< ${Math.round(thOut * 100)}%) from "${vlState.islandData.person.name}"?`)) return;
        await vlState.api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: ids, person_id: vlState.islandData.person.person_id, suggest_similar: false }) });
        vlState.showSnackbar(`Removed ${ids.length} outliers`);
        vlState.selectedId = null;
        await vlState.refreshOverview();
        vlState.renderApp();
      });
    }

    // Wire HUD pills & controls
    const topBack = document.getElementById("fuTopBackBtn"); if (topBack) topBack.onclick = backToCosmos;
    const pillBack = document.getElementById("fuIslandBackPill"); if (pillBack) pillBack.onclick = backToCosmos;
    const layoutSel = document.getElementById("fuLayoutSel"); if (layoutSel) layoutSel.onchange = e => { vlState.layout = e.target.value; vlState.renderApp(); };
    const minSel = document.getElementById("fuMinPhotosSel"); if (minSel) minSel.onchange = e => { vlState.minPhotos = +e.target.value; vlState.renderApp(); };
    const maxPeopleSel = document.getElementById("fuMaxPeopleSel"); if (maxPeopleSel) maxPeopleSel.onchange = e => { vlState.maxPeople = +e.target.value; vlState.renderApp(); };
    const pSel = document.getElementById("fuPersonSel"); if (pSel) pSel.onchange = e => { vlState.outlierThresh = null; warpIntoPerson(+e.target.value); };
    const outSlider = document.getElementById("fuOutSlider"); if (outSlider) outSlider.oninput = e => {
      vlState.outlierThresh = +e.target.value;
      const lbl = document.getElementById("fuOutVal");
      if (lbl) lbl.textContent = `${Math.round(vlState.outlierThresh * 100)}%`;
      refreshInsp();
    };
    root.querySelectorAll("[data-fu-lens]").forEach(btn => btn.onclick = () => {
      vlState.colorLens = btn.dataset.fuLens;
      root.querySelectorAll("[data-fu-lens]").forEach(b => b.classList.toggle("active", b === btn));
      const oldLeg = root.querySelector(".fu-era-legend");
      if (oldLeg) oldLeg.remove();
      if (vlState.colorLens === "era" && yr[0] != null) {
        const bottom = root.querySelector(".fu-hud-bottom");
        if (bottom) bottom.insertAdjacentHTML("beforeend", `<span class="fu-era-legend"><span>${yr[0]}</span><i class="fu-era-bar"></i><span>${yr[1]}</span></span>`);
      }
    });
    root.querySelectorAll("[data-fu-link]").forEach(btn => btn.onclick = () => {
      vlState.linkMode = btn.dataset.fuLink;
      root.querySelectorAll("[data-fu-link]").forEach(b => b.classList.toggle("active", b === btn));
    });
    const lblBtn = document.getElementById("fuLabelsBtn"); if (lblBtn) lblBtn.onclick = () => { vlState.showLabels = !vlState.showLabels; lblBtn.classList.toggle("active", vlState.showLabels); };
    const drfBtn = document.getElementById("fuDriftBtn"); if (drfBtn) drfBtn.onclick = () => { vlState.autoDrift = !vlState.autoDrift; drfBtn.classList.toggle("active", vlState.autoDrift); };
    const rstBtn = document.getElementById("fuResetBtn"); if (rstBtn) rstBtn.onclick = () => resetCamera();

    // Search-to-Fly
    const searchEl = document.getElementById("fuSearch");
    const searchRes = document.getElementById("fuSearchResults");
    function updateSearchList() {
      if (!searchEl || !searchRes || !vlState.universeData) return;
      const q = searchEl.value.trim().toLowerCase();
      vlState.searchQuery = searchEl.value;
      if (!q) { searchRes.innerHTML = ""; searchRes.style.display = "none"; return; }
      const matches = vlState.universeData.nodes
        .filter(n => n.name.toLowerCase().includes(q) || String(n.person_id).includes(q))
        .slice(0, 7);
      if (!matches.length) {
        searchRes.innerHTML = `<div class="fu-sr-empty">No matching island in view</div>`;
        searchRes.style.display = "block";
        return;
      }
      searchRes.innerHTML = matches.map(n => `
        <button class="fu-sr-item" data-sr-pid="${n.person_id}">
          <img src="/face/${n.cover_face_id}" alt=""/>
          <span><strong>${esc(n.name)}</strong><small>${n.photo_count}p</small></span>
        </button>`).join("");
      searchRes.style.display = "block";
      searchRes.querySelectorAll("[data-sr-pid]").forEach(btn => {
        btn.onclick = () => {
          const pid = +btn.dataset.srPid;
          const target = vlState.universeData.nodes.find(n => n.person_id === pid);
          if (target) {
            vlState.selectedId = pid;
            flyToItem(target, 2.05);
            refreshInsp();
          }
          searchRes.style.display = "none";
        };
      });
    }
    if (searchEl) {
      searchEl.oninput = updateSearchList;
      searchEl.onfocus = updateSearchList;
    }

    // Pointer interaction (orbit, Shift/Right-pan, scroll-zoom, click fly-to, dblclick warp)
    let dragging = false, panning = false, moved = false, lastX = 0, lastY = 0;
    canvas.oncontextmenu = ev => ev.preventDefault();
    canvas.onmousedown = ev => {
      if (searchRes) searchRes.style.display = "none";
      const rect = canvas.getBoundingClientRect();
      lastX = ev.clientX - rect.left; lastY = ev.clientY - rect.top;
      dragging = true; panning = ev.button === 2 || ev.shiftKey; moved = false;
      vlState.cam.fly = null;
      vlState.cam.vyaw = 0; vlState.cam.vpitch = 0;
    };
    canvas.onmousemove = ev => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      if (dragging) {
        const dx = mx - lastX, dy = my - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        lastX = mx; lastY = my;
        if (panning) {
          panCameraByScreenDelta(dx, dy, rect.width, rect.height);
        } else {
          vlState.cam.yaw += dx * 0.0075;
          vlState.cam.pitch = Math.max(-1.42, Math.min(1.42, vlState.cam.pitch + dy * 0.0075));
          vlState.cam.vyaw = dx * 0.0045;
          vlState.cam.vpitch = dy * 0.0045;
        }
        return;
      }
      const hit = (canvas._vlHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= Math.max(8, h.r + 3));
      vlState.hoveredItem = hit ? hit.item : null;
      if (hit) {
        canvas.style.cursor = "pointer";
        const it = hit.item;
        const html = isCosmos
          ? `<div style="display:flex;gap:8px;align-items:center"><img src="/face/${it.cover_face_id}" style="width:40px;height:40px;border-radius:50%;object-fit:cover"/><div><strong>${esc(it.name)}</strong><div class="fu-muted">${it.photo_count}p • Tight ${Math.round(it.cohesion * 100)}%${it.first_year ? ` • ${it.first_year}–${it.last_year}` : ""}</div><div class="fu-muted" style="font-size:10px">Click: Fly • Double-click: Warp inside</div></div></div>`
          : `<div style="display:flex;gap:8px;align-items:center"><img src="/face/${it.face_id}" style="width:40px;height:40px;border-radius:50%;object-fit:cover"/><div><strong>${esc(it.is_foreign ? it.person_name : data.person.name)}</strong><div class="fu-muted">${Math.round(it.sim * 100)}% match • ${it.year || "—"}${it.is_foreign ? " • Foreign" : ""}</div></div></div>`;
        tip.innerHTML = html;
        tip.style.display = "block";
        tip.style.left = `${Math.min(rect.width - 255, Math.max(10, mx + 14))}px`;
        tip.style.top = `${Math.min(rect.height - 84, Math.max(10, my - 10))}px`;
      } else {
        canvas.style.cursor = dragging ? "grabbing" : "grab";
        tip.style.display = "none";
      }
    };
    if (vlState._mouseupHandler) window.removeEventListener("mouseup", vlState._mouseupHandler);
    vlState._mouseupHandler = () => { dragging = false; panning = false; };
    window.addEventListener("mouseup", vlState._mouseupHandler);

    canvas.onclick = ev => {
      if (moved) return;
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      const hit = (canvas._vlHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= Math.max(8, h.r + 3));
      if (hit) {
        vlState.selectedId = hit.id;
        flyToItem(hit.item, isCosmos ? Math.max(vlState.cam.zoom, 1.55) : Math.max(vlState.cam.zoom, 1.55));
      } else {
        vlState.selectedId = null;
      }
      refreshInsp();
    };
    canvas.ondblclick = ev => {
      const rect = canvas.getBoundingClientRect();
      const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      const hit = (canvas._vlHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= Math.max(8, h.r + 3));
      if (!hit) { resetCamera(); return; }
      if (isCosmos) {
        warpIntoPerson(hit.id);
      } else if (hit.item.is_foreign && hit.item.person_id) {
        warpIntoPerson(hit.item.person_id);
      } else {
        vlState.openMediaById(hit.item);
      }
    };
    canvas.onwheel = ev => {
      ev.preventDefault();
      vlState.cam.fly = null;
      vlState.cam.zoom = Math.max(0.45, Math.min(5.2, vlState.cam.zoom * (ev.deltaY < 0 ? 1.13 : 0.885)));
    };

    // Keyboard shortcuts (ignored while typing inside inputs/selects)
    vlState._keydownHandler = ev => {
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      if (ev.key === "/") {
        if (searchEl) { ev.preventDefault(); searchEl.focus(); }
      } else if (ev.key === "r" || ev.key === "R") {
        resetCamera();
      } else if (ev.key === " ") {
        ev.preventDefault();
        vlState.autoDrift = !vlState.autoDrift;
        if (drfBtn) drfBtn.classList.toggle("active", vlState.autoDrift);
      } else if (ev.key === "Escape") {
        if (vlState.selectedId != null) { vlState.selectedId = null; refreshInsp(); }
        else if (!isCosmos) backToCosmos();
      } else if ((ev.key === "f" || ev.key === "F") && vlState.selectedId != null) {
        const list = isCosmos ? vlState.universeData.nodes : [...vlState.islandData.faces, ...(vlState.islandData.neighbors || [])];
        const t = list.find(x => (isCosmos ? x.person_id : x.face_id) === vlState.selectedId);
        if (t) flyToItem(t, 2.1);
      }
    };
    window.addEventListener("keydown", vlState._keydownHandler);

    // Responsive canvas sizing
    if (window.ResizeObserver && canvas.parentElement) {
      vlState._resizeObserver = new ResizeObserver(() => {});
      vlState._resizeObserver.observe(canvas.parentElement);
    }

    bindInsp();

    // Silky 60 FPS animation loop (auto-stops when view unmounts)
    const tick = ms => {
      if (vlState._activeCanvas !== canvas || !canvas.isConnected || vlState.mode !== "universe") {
        stopAnim();
        return;
      }
      const cam = vlState.cam;
      if (cam.fly) {
        const k = 0.12;
        cam.tx = lerp(cam.tx, cam.fly.tx, k);
        cam.ty = lerp(cam.ty, cam.fly.ty, k);
        cam.tz = lerp(cam.tz, cam.fly.tz, k);
        cam.zoom = lerp(cam.zoom, cam.fly.zoom, k);
        if (cam.fly.yaw != null) cam.yaw = lerp(cam.yaw, cam.fly.yaw, k);
        if (cam.fly.pitch != null) cam.pitch = lerp(cam.pitch, cam.fly.pitch, k);
        const done = Math.abs(cam.tx - cam.fly.tx) < 0.004 &&
          Math.abs(cam.ty - cam.fly.ty) < 0.004 &&
          Math.abs(cam.tz - cam.fly.tz) < 0.004 &&
          Math.abs(cam.zoom - cam.fly.zoom) < 0.01 &&
          (cam.fly.yaw == null || Math.abs(cam.yaw - cam.fly.yaw) < 0.005);
        if (done) cam.fly = null;
      } else if (!dragging) {
        cam.yaw += cam.vyaw;
        cam.pitch = Math.max(-1.42, Math.min(1.42, cam.pitch + cam.vpitch));
        cam.vyaw *= 0.90;
        cam.vpitch *= 0.90;
        if (vlState.autoDrift && Math.abs(cam.vyaw) < 0.0005) {
          cam.yaw += isCosmos ? 0.0014 : 0.0022;
        }
      }
      renderUniverseFrame(canvas, ms * 0.001);
      vlState.rafId = requestAnimationFrame(tick);
    };
    vlState.rafId = requestAnimationFrame(tick);
  }

  window.DJVectorLab = { render: renderVectorLab, stop: stopAnim };
})();
