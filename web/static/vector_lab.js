/* DJ Gallery — Vector Lab v2 (Simple-first: Duplicate People cards, Clean 3D Outliers, Plain Match Chart, Compact Network) */
(() => {
  const vlState = {
    mode: "duplicates", // "duplicates" | "galaxy" | "histogram" | "network"
    galaxySub: "people", // "people" | "person"
    dupMinPhotos: 10,
    dupMinSim: 0.70,
    selectedDupKeys: new Set(),
    lastMergeUndoable: false,
    minPhotos: 10,
    maxPeople: 55, // clean default — no hairball!
    colorBy: "purity",
    showEdges: false, // clean default — zero spiderweb!
    showLabels: true,
    autoSpin: false,
    edgeMinSim: 0.42,
    netKinds: { merge_candidate: true, borderline: false, weak: false, rejected: true },
    personId: null,
    outlierThresh: null,
    yaw: 0.65,
    pitch: 0.35,
    zoom: 1.0,
    dupData: null,
    galaxyData: null,
    personData: null,
    histData: null,
    selectedId: null,
    selectedEdge: null,
    hoveredItem: null,
    rafId: null,
    _mouseupHandler: null,
    avatarImgs: new Map(),
    netPositions: null,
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
    "#2384ff", "#22c55e", "#f59e0b", "#ec4899", "#a855f7",
    "#06b6d4", "#f97316", "#84cc16", "#6366f1", "#14b8a6",
  ];

  function colorForId(id) {
    return PALETTE[Math.abs(Number(id) || 0) % PALETTE.length];
  }

  function colorForSim(sim, lo = 0.25, hi = 0.78) {
    const t = Math.max(0, Math.min(1, (sim - lo) / Math.max(0.01, hi - lo)));
    const r = Math.round(239 * (1 - t) + 34 * t);
    const g = Math.round(68 * (1 - t) + 197 * t);
    const b = Math.round(68 * (1 - t) + 94 * t);
    return `rgb(${r},${g},${b})`;
  }

  function cssVar(name, fallback) {
    const v = getComputedStyle(document.documentElement).getPropertyValue(name).trim();
    return v || fallback;
  }

  function stopAnim() {
    if (vlState.rafId !== null) {
      cancelAnimationFrame(vlState.rafId);
      vlState.rafId = null;
    }
    if (vlState._mouseupHandler) {
      window.removeEventListener("mouseup", vlState._mouseupHandler);
      vlState._mouseupHandler = null;
    }
  }

  function getAvatarImg(faceId) {
    if (!faceId) return null;
    let img = vlState.avatarImgs.get(faceId);
    if (!img) {
      img = new Image();
      img.src = `/face/${faceId}`;
      vlState.avatarImgs.set(faceId, img);
    }
    return img;
  }

  function resizeCanvas(canvas) {
    const rect = canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(100, Math.round(rect.width));
    const h = Math.max(100, Math.round(rect.height));
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }

  function project3D(x, y, z, w, h) {
    const cy = Math.cos(vlState.yaw), sy = Math.sin(vlState.yaw);
    const cp = Math.cos(vlState.pitch), sp = Math.sin(vlState.pitch);
    const x1 = x * cy - z * sy;
    const z1 = x * sy + z * cy;
    const y2 = y * cp - z1 * sp;
    const z2 = y * sp + z1 * cp;
    const fov = 3.1;
    const scale = (Math.min(w, h) * 0.41 * vlState.zoom) * (fov / (fov + z2 + 1.15));
    return { sx: w * 0.5 + x1 * scale, sy: h * 0.5 - y2 * scale, depth: z2, scale };
  }

  function setTooltip(el, html, x, y, container) {
    if (!el) return;
    if (!html) { el.style.display = "none"; return; }
    el.innerHTML = html;
    el.style.display = "block";
    const rect = container.getBoundingClientRect();
    const tw = el.offsetWidth || 210;
    const th = el.offsetHeight || 90;
    el.style.left = `${Math.max(8, Math.min(rect.width - tw - 8, x + 14))}px`;
    el.style.top = `${Math.max(8, Math.min(rect.height - th - 8, y + 14))}px`;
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

  function renderGalaxyCanvas(canvas) {
    const { ctx, w, h } = resizeCanvas(canvas);
    ctx.fillStyle = cssVar("--surface", "#121216");
    ctx.fillRect(0, 0, w, h);

    const border = cssVar("--border", "rgba(255,255,255,0.08)");
    const muted = cssVar("--muted", "#9aa3b2");
    ctx.save();
    ctx.strokeStyle = border;
    ctx.lineWidth = 1;
    ctx.font = "11px -apple-system, Segoe UI, sans-serif";
    ctx.fillStyle = muted;
    for (const [vec, lbl] of [[[1.05, 0, 0], "Axis 1"], [[0, 1.05, 0], "Axis 2"], [[0, 0, 1.05], "Axis 3"]]) {
      const p1 = project3D(-vec[0], -vec[1], -vec[2], w, h);
      const p2 = project3D(vec[0], vec[1], vec[2], w, h);
      ctx.beginPath(); ctx.moveTo(p1.sx, p1.sy); ctx.lineTo(p2.sx, p2.sy); ctx.stroke();
      ctx.fillText(lbl, p2.sx + 4, p2.sy + 3);
    }
    ctx.restore();

    const hits = [];
    if (vlState.galaxySub === "people" && vlState.galaxyData) {
      const data = vlState.galaxyData;
      const nodeMap = new Map();
      const proj = data.nodes.map(n => {
        const it = { ...n, ...project3D(n.x, n.y, n.z, w, h) };
        nodeMap.set(n.person_id, it);
        return it;
      });
      if (vlState.showEdges && data.edges) {
        ctx.save();
        for (const e of data.edges) {
          if (e.kind === "weak") continue;
          const a = nodeMap.get(e.a), b = nodeMap.get(e.b);
          if (!a || !b) continue;
          ctx.setLineDash(e.kind === "rejected" ? [4, 4] : []);
          ctx.strokeStyle = e.kind === "rejected" ? "rgba(239,68,68,0.65)" : e.kind === "merge_candidate" ? "rgba(34,197,94,0.45)" : "rgba(245,158,11,0.35)";
          ctx.lineWidth = 1.4;
          ctx.beginPath(); ctx.moveTo(a.sx, a.sy); ctx.lineTo(b.sx, b.sy); ctx.stroke();
        }
        ctx.restore();
      }
      proj.sort((a, b) => b.depth - a.depth);
      const maxPhotos = Math.max(1, ...data.nodes.map(n => n.photo_count));
      for (const p of proj) {
        const r = Math.max(7, Math.min(22, (8 + Math.sqrt(p.photo_count / maxPhotos) * 14) * Math.max(0.7, Math.min(1.3, p.scale / 170))));
        const isSel = vlState.selectedId === p.person_id;
        const isHov = vlState.hoveredItem && vlState.hoveredItem.person_id === p.person_id;
        ctx.save();
        ctx.globalAlpha = isSel || isHov ? 1 : Math.max(0.42, Math.min(1, 0.9 - p.depth * 0.28));
        ctx.beginPath(); ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = vlState.colorBy === "purity" ? colorForSim(p.cohesion, 0.42, 0.80) : colorForId(p.person_id);
        ctx.fill();
        if (isSel || isHov) { ctx.lineWidth = 3; ctx.strokeStyle = "#fff"; ctx.stroke(); }
        if (vlState.showLabels && (isSel || isHov || p.is_named || p.photo_count >= maxPhotos * 0.35)) {
          ctx.font = "11px -apple-system, Segoe UI, sans-serif";
          ctx.fillStyle = cssVar("--text", "#f5f7fa");
          ctx.fillText(`${p.name} (${p.photo_count})`, p.sx + r + 5, p.sy + 4);
        }
        ctx.restore();
        hits.push({ sx: p.sx, sy: p.sy, r: r + 5, item: p });
      }
    } else if (vlState.galaxySub === "person" && vlState.personData) {
      const data = vlState.personData;
      const thOut = vlState.outlierThresh ?? data.stats.outlier_thresh;
      const orig = project3D(0, 0, 0, w, h);
      ctx.save();
      ctx.strokeStyle = "#ffffff55"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.arc(orig.sx, orig.sy, 11, 0, Math.PI * 2); ctx.stroke();
      ctx.restore();
      const proj = data.faces.map(f => ({ ...f, ...project3D(f.x, f.y, f.z, w, h) }));
      proj.sort((a, b) => b.depth - a.depth);
      for (const f of proj) {
        const isOut = f.sim < thOut;
        const isSel = vlState.selectedId === f.face_id;
        const isHov = vlState.hoveredItem && vlState.hoveredItem.face_id === f.face_id;
        const r = Math.max(4, Math.min(13, (isOut ? 7.5 : 5) * Math.max(0.75, Math.min(1.4, f.scale / 170))));
        ctx.save();
        ctx.globalAlpha = isOut || isSel || isHov ? 1 : Math.max(0.32, Math.min(0.92, 0.84 - f.depth * 0.32));
        ctx.beginPath(); ctx.arc(f.sx, f.sy, r, 0, Math.PI * 2);
        ctx.fillStyle = colorForSim(f.sim, 0.22, 0.78);
        ctx.fill();
        if (f.same_photo_conflict || isSel || isHov) {
          ctx.lineWidth = isSel ? 3 : 2;
          ctx.strokeStyle = isSel ? "#fff" : "#ef4444";
          ctx.stroke();
        }
        ctx.restore();
        hits.push({ sx: f.sx, sy: f.sy, r: r + 4, item: f });
      }
    }
    canvas._vlHits = hits;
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
    const toScreen = id => {
      const p = pos.get(id) || { x: 0, y: 0 };
      return { sx: w * 0.5 + p.x * (w * 0.5 - pad) * vlState.zoom, sy: h * 0.5 + p.y * (h * 0.5 - pad) * vlState.zoom };
    };
    const nodeById = new Map(data.nodes.map(n => [n.person_id, n]));
    const edgeHits = [];
    ctx.save();
    for (const e of data.edges || []) {
      if (!vlState.netKinds[e.kind]) continue;
      if (e.kind === "weak" && e.sim < vlState.edgeMinSim) continue;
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
      ctx.save();
      ctx.beginPath(); ctx.arc(p.sx, p.sy, r, 0, Math.PI * 2); ctx.closePath();
      ctx.fillStyle = colorForId(n.person_id); ctx.fill();
      ctx.save(); ctx.clip();
      const img = getAvatarImg(n.cover_face_id);
      if (img) {
        if (img.complete && img.naturalWidth > 0) ctx.drawImage(img, p.sx - r, p.sy - r, r * 2, r * 2);
        else if (!img._vlBound) {
          img._vlBound = true;
          img.addEventListener("load", () => { if (vlState.mode === "network" && canvas.isConnected) renderNetworkCanvas(canvas); }, { once: true });
        }
      }
      ctx.restore();
      ctx.lineWidth = isSel ? 3 : 2;
      ctx.strokeStyle = isSel ? "#fff" : colorForSim(n.cohesion, 0.42, 0.80);
      ctx.stroke();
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

  function renderHistogramCanvas(canvas, hoverX = null) {
    const { ctx, w, h } = resizeCanvas(canvas);
    const data = vlState.histData;
    ctx.fillStyle = cssVar("--surface", "#121216");
    ctx.fillRect(0, 0, w, h);
    if (!data) return;
    const muted = cssVar("--muted", "#9aa3b2");
    const border = cssVar("--border", "rgba(255,255,255,0.08)");
    const padL = 48, padR = 22, padT = 36, padB = 46;
    const pw = Math.max(80, w - padL - padR), ph = Math.max(80, h - padT - padB);
    const edges = data.bin_edges, nBins = edges.length - 1;
    const lo = edges[0], hi = edges[edges.length - 1];
    const xOf = v => padL + ((v - lo) / (hi - lo)) * pw;
    const sIntra = data.series.intra_pct || [], sInter = data.series.inter_nn_pct || [], sSame = data.series.same_photo_pct || [];
    const maxY = Math.max(5, ...sIntra, ...sInter, ...sSame) * 1.15;
    const yOf = pct => padT + ph - (pct / maxY) * ph;

    ctx.save();
    ctx.strokeStyle = border; ctx.fillStyle = muted; ctx.font = "11px -apple-system, Segoe UI, sans-serif";
    ctx.textAlign = "right";
    for (let i = 0; i <= 4; i++) {
      const val = (maxY * i) / 4, y = yOf(val);
      ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(padL + pw, y); ctx.stroke();
      ctx.fillText(`${val.toFixed(0)}%`, padL - 6, y + 4);
    }
    ctx.textAlign = "center";
    for (let v = 0; v <= 1.001; v += 0.1) {
      const x = xOf(v);
      ctx.fillText(`${Math.round(v * 100)}%`, x, padT + ph + 18);
    }
    ctx.fillText("Face Match Score (0% = different, 100% = identical)", padL + pw * 0.5, h - 10);

    const drawCurve = (arr, fill, stroke) => {
      const bw = pw / nBins;
      ctx.fillStyle = fill;
      for (let i = 0; i < nBins; i++) {
        const y = yOf(arr[i] || 0);
        ctx.fillRect(padL + i * bw + 1, y, Math.max(1, bw - 2), padT + ph - y);
      }
      ctx.strokeStyle = stroke; ctx.lineWidth = 2.2; ctx.beginPath();
      for (let i = 0; i < nBins; i++) {
        const cx = padL + (i + 0.5) * bw, cy = yOf(arr[i] || 0);
        if (i === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
      }
      ctx.stroke();
    };
    drawCurve(sInter, "rgba(35,132,255,0.20)", "#2384ff");
    drawCurve(sIntra, "rgba(34,197,94,0.22)", "#22c55e");
    drawCurve(sSame, "rgba(239,68,68,0.16)", "#ef4444");

    const curX = xOf(data.thresholds.assign);
    ctx.strokeStyle = "#fff"; ctx.lineWidth = 2.2; ctx.setLineDash([5, 4]);
    ctx.beginPath(); ctx.moveTo(curX, padT); ctx.lineTo(curX, padT + ph); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = "#fff"; ctx.font = "600 11px -apple-system, Segoe UI, sans-serif";
    ctx.fillText(`Current cutoff: ${Math.round(data.thresholds.assign * 100)}%`, curX, padT - 10);

    if (hoverX !== null && hoverX >= padL && hoverX <= padL + pw) {
      canvas._vlHoverBin = Math.max(0, Math.min(nBins - 1, Math.floor(((hoverX - padL) / pw) * nBins)));
      ctx.strokeStyle = "rgba(255,255,255,0.35)"; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(hoverX, padT); ctx.lineTo(hoverX, padT + ph); ctx.stroke();
    } else canvas._vlHoverBin = null;
    ctx.restore();
  }

  function buildPeopleInspectorHtml(data) {
    const esc = vlState.esc;
    const sel = vlState.selectedId ? data.nodes.find(n => n.person_id === vlState.selectedId) : null;
    const avatarTag = (faceId, cls = "vl-insp-avatar") =>
      faceId ? `<img src="/face/${faceId}" class="${cls}" alt="face"/>` : `<div class="${cls}" style="background:var(--border)"></div>`;
    if (sel) {
      return `
        <div class="vl-insp-card">
          <div style="display:flex;align-items:center;gap:12px">
            ${avatarTag(sel.cover_face_id)}
            <div style="min-width:0"><div style="font-weight:700;font-size:15px">${esc(sel.name)}</div><div class="person-count">${sel.photo_count} photos</div></div>
          </div>
          <div class="vl-kv"><span>Purity (cleanliness)</span><strong style="color:${colorForSim(sel.cohesion, 0.42, 0.80)}">${Math.round(sel.cohesion * 100)}%</strong></div>
          <div class="vl-kv"><span>Closest lookalike</span><strong>${sel.nearest_name ? `${esc(sel.nearest_name)} (${Math.round(sel.nearest_sim * 100)}%)` : "—"}</strong></div>
          <button class="btn btn-primary btn-sm" id="vlOpenPersonBtn">Open Person Photos</button>
          <button class="btn btn-sm" id="vlZoomOutliersBtn">🔍 Check Outliers inside</button>
          ${sel.nearest_pid ? `<button class="btn btn-sm" id="vlMergeNearestBtn">⇄ Merge w/ ${esc(sel.nearest_name)} (${Math.round(sel.nearest_sim * 100)}%)</button><button class="btn btn-sm btn-danger" id="vlBlockNearestBtn">✕ Different</button>` : ""}
        </div>`;
    }
    if (vlState.selectedEdge) {
      const e = vlState.selectedEdge;
      const na = data.nodes.find(n => n.person_id === e.a), nb = data.nodes.find(n => n.person_id === e.b);
      if (na && nb) {
        return `
          <div class="vl-insp-card">
            <div style="font-weight:700">Connection: ${Math.round(e.sim * 100)}% match</div>
            <div style="display:flex;justify-content:center;align-items:center;gap:14px;padding:6px 0">
              <div style="text-align:center"><img src="/face/${na.cover_face_id}" class="vl-insp-avatar"/><div style="font-size:12px">${esc(na.name)}</div></div>
              <span>↔</span>
              <div style="text-align:center"><img src="/face/${nb.cover_face_id}" class="vl-insp-avatar"/><div style="font-size:12px">${esc(nb.name)}</div></div>
            </div>
            <button class="btn btn-primary btn-sm" id="vlMergeEdgeBtn">✓ Merge Both</button>
            ${e.kind !== "rejected" ? `<button class="btn btn-sm btn-danger" id="vlBlockEdgeBtn">✕ Different (Block)</button>` : ""}
          </div>`;
      }
    }
    const alerts = data.low_cohesion_alerts || [];
    return `
      <div class="vl-insp-card">
        <div style="font-weight:700;font-size:13.5px">⚠ Most Mixed People</div>
        <div class="person-count">Lower % = more likely a wrong face sneaked in. Click to clean!</div>
        <div class="vl-alert-list">
          ${alerts.slice(0, 12).map(a => `
            <button class="vl-alert-row" data-vl-jump="${a.person_id}">
              <span style="overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(a.name)}</span>
              <span style="color:${colorForSim(a.cohesion, 0.42, 0.80)};font-weight:700">${Math.round(a.cohesion * 100)}% • ${a.photo_count}p</span>
            </button>`).join("") || `<div class="person-count">No clusters yet.</div>`}
        </div>
      </div>`;
  }

  function buildPersonInspectorHtml(data) {
    const esc = vlState.esc;
    const thOut = vlState.outlierThresh ?? data.stats.outlier_thresh;
    const outliers = data.faces.filter(f => f.sim < thOut);
    const sel = vlState.selectedId ? data.faces.find(f => f.face_id === vlState.selectedId) : null;
    const selCard = sel ? `
      <div class="vl-insp-card" style="border-color:var(--accent)">
        <div style="display:flex;align-items:center;gap:12px">
          <img src="/face/${sel.face_id}" class="vl-insp-avatar" alt="face"/>
          <div style="min-width:0">
            <div style="font-weight:700;font-size:13px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${esc(sel.file_name)}</div>
            <div class="person-count">Match: <strong style="color:${colorForSim(sel.sim, 0.22, 0.78)}">${Math.round(sel.sim * 100)}%</strong></div>
            ${sel.same_photo_conflict ? `<div style="color:#f87171;font-size:11px;font-weight:600">⚠ Same photo clash</div>` : ""}
          </div>
        </div>
        <button class="btn btn-sm" id="vlViewFacePhotoBtn">Open Full Photo</button>
        <button class="btn btn-sm btn-danger" id="vlRejectFaceBtn">✕ Not this person (Remove)</button>
        <button class="btn btn-sm" id="vlSplitFaceBtn">✂ Move to New Person</button>
        <button class="btn btn-sm" id="vlIgnoreFaceBtn">Ignore Face Box</button>
      </div>` : "";
    return `${selCard}
      <div class="vl-insp-card">
        <div style="display:flex;justify-content:space-between;align-items:center">
          <strong style="font-size:13.5px">Lowest Matches (${outliers.length})</strong>
          ${outliers.length ? `<button class="btn btn-sm btn-danger" id="vlRejectAllOutliersBtn">Remove ${outliers.length}</button>` : ""}
        </div>
        <div class="person-count">Avg ${Math.round(data.stats.mean_sim * 100)}% • Lowest ${Math.round(data.stats.min_sim * 100)}%</div>
        <div class="vl-face-strip">
          ${data.faces.slice(0, 36).map(f => `
            <div class="vl-face-chip ${f.sim < thOut ? "out" : ""} ${vlState.selectedId === f.face_id ? "sel" : ""}" data-vl-face="${f.face_id}" title="${esc(f.file_name)}">
              <img loading="lazy" src="/face/${f.face_id}" alt="face"/>
              <span>${Math.round(f.sim * 100)}%</span>
            </div>`).join("")}
        </div>
      </div>`;
  }

  async function renderVectorLab(root, mySeq, isCurrentSeq, hooks) {
    Object.assign(vlState, hooks);
    stopAnim();
    const esc = vlState.esc;
    const s = vlState.getOverview().settings;

    const topTabs = `
      <div class="page-header" style="margin-bottom:12px">
        <div>
          <div class="page-title">Vector Lab</div>
          <div class="page-sub">Find duplicate people, clean mixed faces, and understand your grouping — 100% offline</div>
        </div>
        <div class="chip-row">
          <button class="chip ${vlState.mode === "duplicates" ? "active" : ""}" data-vl-mode="duplicates">Duplicate People</button>
          <button class="chip ${vlState.mode === "galaxy" ? "active" : ""}" data-vl-mode="galaxy">3D Outliers</button>
          <button class="chip ${vlState.mode === "histogram" ? "active" : ""}" data-vl-mode="histogram">Match Chart</button>
          <button class="chip ${vlState.mode === "network" ? "active" : ""}" data-vl-mode="network">Network</button>
        </div>
      </div>`;

    const bindModeTabs = scope => {
      scope.querySelectorAll("[data-vl-mode]").forEach(btn => {
        btn.onclick = () => {
          vlState.mode = btn.dataset.vlMode;
          vlState.selectedId = null;
          vlState.selectedEdge = null;
          vlState.renderApp();
        };
      });
    };

    try {
      if (vlState.mode === "duplicates") {
        vlState.dupData = await vlState.api(`/api/vector-lab/duplicates?min_photos=${vlState.dupMinPhotos}&min_sim=${vlState.dupMinSim}&limit=120`);
      } else if (vlState.mode === "histogram") {
        vlState.histData = await vlState.api("/api/vector-lab/histogram");
      } else if (vlState.mode === "galaxy" && vlState.galaxySub === "person") {
        if (!vlState.galaxyData) vlState.galaxyData = await vlState.api(`/api/vector-lab/galaxy?min_photos=${vlState.minPhotos}&max_people=${vlState.maxPeople}&edge_min_sim=${vlState.edgeMinSim}`);
        if (!vlState.personId) {
          const first = vlState.galaxyData.low_cohesion_alerts?.[0] || vlState.galaxyData.person_picker?.[0];
          vlState.personId = first ? first.person_id : null;
        }
        if (vlState.personId) {
          vlState.personData = await vlState.api(`/api/vector-lab/person/${vlState.personId}`);
          if (vlState.outlierThresh === null) vlState.outlierThresh = vlState.personData.stats.outlier_thresh;
        }
      } else {
        vlState.galaxyData = await vlState.api(`/api/vector-lab/galaxy?min_photos=${vlState.minPhotos}&max_people=${vlState.maxPeople}&edge_min_sim=${vlState.edgeMinSim}`);
        vlState.netPositions = null;
      }
    } catch (err) {
      if (isCurrentSeq()) {
        root.innerHTML = `${topTabs}<div class="empty-card"><h3>Could not load Vector Lab</h3><p>${esc(err.message)}</p><button class="btn btn-primary" id="vlRetryBtn">↻ Retry</button></div>`;
        const rb = document.getElementById("vlRetryBtn");
        if (rb) rb.onclick = () => vlState.renderApp();
        bindModeTabs(root);
      }
      return;
    }
    if (!isCurrentSeq()) return;

    // ─── MODE 1: DUPLICATE PEOPLE (DEFAULT — DEAD SIMPLE + MULTI-SELECT BULK!) ───
    if (vlState.mode === "duplicates") {
      const dd = vlState.dupData;
      const keyOf = p => `${p.person_a}:${p.person_b}`;
      const liveKeys = new Set(dd.pairs.map(keyOf));
      for (const k of [...vlState.selectedDupKeys]) {
        if (!liveKeys.has(k)) vlState.selectedDupKeys.delete(k);
      }
      const selCount = vlState.selectedDupKeys.size;
      const collageCount = dd.pairs.filter(p => p.reason === "collage_likely").length;
      root.innerHTML = `
        ${topTabs}
        <div class="vl-verdict">
          <strong>${dd.total_above_min} duplicate cluster pair(s)</strong> look ≥ <strong>${Math.round(vlState.dupMinSim * 100)}% similar</strong>.
          ${collageCount ? ` <strong>${collageCount}</strong> of them were kept apart mainly because of <strong>B612 / PicsArt / collage photos</strong>.` : ""}
          Tick multiple cards to <strong>Merge Selected</strong> or <strong>Mark Different</strong> in one click.
        </div>
        <div class="chip-row" style="margin-bottom:10px">
          ${[[0.90, "90%+ Almost Identical"], [0.70, "70%+ Very Likely"], [0.55, "55%+ All Matches"]].map(([v, lbl]) => `<button class="chip ${Math.abs(vlState.dupMinSim - v) < 0.01 ? "active" : ""}" data-dup-sim="${v}">${lbl}</button>`).join("")}
          <label class="vl-ctl">Min photos <select id="vlDupMinPhotos">${[2, 5, 10, 20, 50].map(v => `<option value="${v}" ${vlState.dupMinPhotos === v ? "selected" : ""}>${v}+</option>`).join("")}</select></label>
          ${vlState.lastMergeUndoable ? `<button class="btn btn-sm" id="vlUndoMergeBtn">↩ Undo Last Merge</button>` : ""}
          <span class="person-count" style="margin-left:auto">${dd.compute_ms} ms</span>
        </div>
        ${dd.pairs.length ? `
          <div class="vl-bulk-bar">
            <button class="btn btn-sm" id="vlDupSelAllBtn">${selCount === dd.pairs.length ? "Unselect All" : `Select All (${dd.pairs.length})`}</button>
            <span class="person-count" id="vlDupSelCount" style="font-weight:600;color:${selCount ? "var(--text)" : "var(--muted)"}">${selCount} selected</span>
            <button class="btn btn-primary btn-sm" id="vlDupBulkMergeBtn" ${selCount ? "" : "disabled"}>✓ Merge Selected</button>
            <button class="btn btn-danger btn-sm" id="vlDupBulkDiffBtn" ${selCount ? "" : "disabled"}>✕ Not Same (Block)</button>
            ${selCount ? `<button class="btn btn-sm" id="vlDupClearSelBtn">Clear</button>` : ""}
          </div>
          <div class="vl-dup-list">
            ${dd.pairs.map((p, idx) => {
              const pk = keyOf(p);
              const isSel = vlState.selectedDupKeys.has(pk);
              const reasonCls = p.reason === "collage_likely" ? "collage" : p.reason === "same_photo_blocked" ? "clash" : "clean";
              const reasonTxt = p.reason === "collage_likely"
                ? `⚠ Blocked by ${p.clash_count} collage/B612 clash${p.clash_count === 1 ? "" : "es"}`
                : p.reason === "same_photo_blocked"
                  ? `⚠ Blocked by ${p.clash_count} same-photo clash${p.clash_count === 1 ? "" : "es"}`
                  : "✓ Zero photo clashes";
              return `
                <div class="vl-dup-card ${isSel ? "selected" : ""}" data-dup-card="${idx}">
                  <label class="vl-dup-check-wrap" title="Select pair">
                    <input type="checkbox" class="vl-dup-check" data-dup-chk="${esc(pk)}" ${isSel ? "checked" : ""} />
                  </label>
                  <div class="vl-dup-top">
                    <div class="vl-dup-person" data-dup-open="${p.person_a}" title="Open ${esc(p.name_a)}">
                      ${p.cover_a ? `<img loading="lazy" src="/face/${p.cover_a}" alt="face"/>` : `<div style="width:64px;height:64px;border-radius:50%;background:var(--border)"></div>`}
                      <strong>${esc(p.name_a)}</strong>
                      <span class="person-count">${p.photo_count_a} photos</span>
                    </div>
                    <div class="vl-dup-mid">
                      <div class="vl-dup-pct" style="color:${colorForSim(p.similarity, 0.50, 0.90)}">${Math.round(p.similarity * 100)}%</div>
                      <div class="person-count">${p.photo_count_a + p.photo_count_b} total</div>
                    </div>
                    <div class="vl-dup-person" data-dup-open="${p.person_b}" title="Open ${esc(p.name_b)}">
                      ${p.cover_b ? `<img loading="lazy" src="/face/${p.cover_b}" alt="face"/>` : `<div style="width:64px;height:64px;border-radius:50%;background:var(--border)"></div>`}
                      <strong>${esc(p.name_b)}</strong>
                      <span class="person-count">${p.photo_count_b} photos</span>
                    </div>
                  </div>
                  <div class="vl-dup-reason ${reasonCls}">${reasonTxt}${p.worst_clash_sim !== null ? ` (lowest ${Math.round(p.worst_clash_sim * 100)}%)` : ""}</div>
                  ${p.sample_clashes.length ? `
                    <div class="vl-clash-links">
                      ${p.sample_clashes.map(sc => `<button class="vl-clash-pill" data-clash-mid="${sc.media_id}" data-clash-fn="${esc(sc.file_name)}" title="View clash photo">👁 ${esc(sc.file_name)} (${Math.round(sc.sim * 100)}%)</button>`).join("")}
                    </div>` : ""}
                  <div class="vl-dup-actions">
                    <button class="btn btn-primary btn-sm" data-dup-merge="${idx}">✓ Merge Both</button>
                    <button class="btn btn-danger btn-sm" data-dup-diff="${idx}">✕ Different</button>
                  </div>
                </div>`;
            }).join("")}
          </div>
        ` : `<div class="empty-card"><h3>No duplicate pairs above ${Math.round(vlState.dupMinSim * 100)}%</h3><p>Try lowering the match filter to 55%+.</p></div>`}
      `;
      bindModeTabs(root);
      const doUndoMerge = () => vlState.safeAction(async () => {
        const res = await vlState.api("/api/people/undo-merge", { method: "POST" });
        vlState.lastMergeUndoable = false;
        vlState.showSnackbar(`Undid merge! Restored ${res.restored_persons} people & ${res.restored_faces} faces (blocked re-merge).`);
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (document.getElementById("vlUndoMergeBtn")) document.getElementById("vlUndoMergeBtn").onclick = doUndoMerge;
      root.querySelectorAll("[data-dup-sim]").forEach(btn => btn.onclick = () => { vlState.dupMinSim = +btn.dataset.dupSim; vlState.selectedDupKeys.clear(); vlState.renderApp(); });
      const dmp = document.getElementById("vlDupMinPhotos");
      if (dmp) dmp.onchange = e => { vlState.dupMinPhotos = +e.target.value; vlState.selectedDupKeys.clear(); vlState.renderApp(); };
      const updateBulkBar = () => {
        const n = vlState.selectedDupKeys.size;
        const cntEl = document.getElementById("vlDupSelCount");
        if (cntEl) { cntEl.textContent = `${n} selected`; cntEl.style.color = n ? "var(--text)" : "var(--muted)"; }
        const bm = document.getElementById("vlDupBulkMergeBtn");
        const bd = document.getElementById("vlDupBulkDiffBtn");
        const sa = document.getElementById("vlDupSelAllBtn");
        if (bm) bm.disabled = n === 0;
        if (bd) bd.disabled = n === 0;
        if (sa) sa.textContent = n === dd.pairs.length ? "Unselect All" : `Select All (${dd.pairs.length})`;
      };
      root.querySelectorAll("[data-dup-chk]").forEach(chk => {
        chk.onchange = () => {
          const k = chk.dataset.dupChk;
          if (chk.checked) vlState.selectedDupKeys.add(k);
          else vlState.selectedDupKeys.delete(k);
          chk.closest(".vl-dup-card")?.classList.toggle("selected", chk.checked);
          updateBulkBar();
        };
      });
      if (document.getElementById("vlDupSelAllBtn")) document.getElementById("vlDupSelAllBtn").onclick = () => {
        if (vlState.selectedDupKeys.size === dd.pairs.length) vlState.selectedDupKeys.clear();
        else dd.pairs.forEach(p => vlState.selectedDupKeys.add(keyOf(p)));
        root.querySelectorAll("[data-dup-chk]").forEach(chk => {
          const on = vlState.selectedDupKeys.has(chk.dataset.dupChk);
          chk.checked = on;
          chk.closest(".vl-dup-card")?.classList.toggle("selected", on);
        });
        updateBulkBar();
      };
      if (document.getElementById("vlDupClearSelBtn")) document.getElementById("vlDupClearSelBtn").onclick = () => {
        vlState.selectedDupKeys.clear();
        vlState.renderApp();
      };
      const runBulk = action => vlState.safeAction(async () => {
        const chosen = dd.pairs.filter(p => vlState.selectedDupKeys.has(keyOf(p))).map(p => ({ person_a: p.person_a, person_b: p.person_b }));
        if (!chosen.length) return;
        const msg = action === "merge"
          ? `Merge ${chosen.length} selected pair(s)?`
          : `Mark ${chosen.length} selected pair(s) as DIFFERENT (permanently blocked)?`;
        if (!confirm(msg)) return;
        const res = await vlState.api("/api/people/bulk-pair-action", {
          method: "POST",
          body: JSON.stringify({ action, pairs: chosen }),
        });
        vlState.selectedDupKeys.clear();
        if (action === "merge") {
          vlState.lastMergeUndoable = !!res.undo_available;
          vlState.showSnackbar(`Merged ${res.processed} pair(s)!`, doUndoMerge);
        } else {
          vlState.showSnackbar(`Marked ${res.processed} pair(s) as different`);
        }
        await vlState.refreshOverview();
        vlState.renderApp();
      });
      if (document.getElementById("vlDupBulkMergeBtn")) document.getElementById("vlDupBulkMergeBtn").onclick = () => runBulk("merge");
      if (document.getElementById("vlDupBulkDiffBtn")) document.getElementById("vlDupBulkDiffBtn").onclick = () => runBulk("reject");

      root.querySelectorAll("[data-dup-open]").forEach(el => el.onclick = () => vlState.openPerson(+el.dataset.dupOpen));
      root.querySelectorAll("[data-clash-mid]").forEach(btn => btn.onclick = () => vlState.openMediaById({ media_id: +btn.dataset.clashMid, file_name: btn.dataset.clashFn, is_video: 0, date_taken_ms: 0 }));
      root.querySelectorAll("[data-dup-merge]").forEach(btn => btn.onclick = () => vlState.safeAction(async () => {
        const p = dd.pairs[+btn.dataset.dupMerge];
        const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [p.person_b], target_id: p.person_a }) });
        vlState.lastMergeUndoable = !!res.undo_available;
        vlState.selectedDupKeys.delete(keyOf(p));
        vlState.showSnackbar(`Merged into "${p.name_a}"!`, doUndoMerge);
        await vlState.refreshOverview();
        vlState.renderApp();
      }));
      root.querySelectorAll("[data-dup-diff]").forEach(btn => btn.onclick = () => vlState.safeAction(async () => {
        const p = dd.pairs[+btn.dataset.dupDiff];
        await vlState.api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: p.person_a, person_b: p.person_b }) });
        vlState.selectedDupKeys.delete(keyOf(p));
        vlState.showSnackbar("Marked as different people");
        await vlState.refreshOverview();
        vlState.renderApp();
      }));
      return;
    }

    // ─── MODE 2: SIMPLE MATCH CHART ───
    if (vlState.mode === "histogram") {
      const hData = vlState.histData;
      const st = hData.stats;
      root.innerHTML = `
        ${topTabs}
        <div class="vl-verdict">
          <strong>What this chart shows:</strong>
          Most photos of the <strong>same person</strong> match around <strong>${Math.round(st.intra.p50 * 100)}%</strong> (green).
          Your <strong>closest lookalike clusters</strong> (blue) jump up to <strong>${Math.round(st.inter_nn.p95 * 100)}%</strong> — mainly because collage/B612 photos split the same people into 2 groups.
          Out of <strong>${st.same_photo.count}</strong> same-photo collisions (red), only <strong>${st.same_photo_suspicious_count}</strong> look truly suspicious (&lt; 60%).
        </div>
        <div class="vl-kpi-row">
          <div class="vl-kpi"><div class="person-count">Same Person (Avg)</div><strong style="color:var(--green)">${Math.round(st.intra.p50 * 100)}%</strong><div class="person-count">Typical range: ${Math.round(st.intra.p05 * 100)}% – ${Math.round(st.intra.p95 * 100)}%</div></div>
          <div class="vl-kpi"><div class="person-count">Closest Other Group</div><strong style="color:var(--accent)">${Math.round(st.inter_nn.p50 * 100)}%</strong><div class="person-count">Top 5% reach ${Math.round(st.inter_nn.p95 * 100)}% (split!)</div></div>
          <div class="vl-kpi"><div class="person-count">Suspicious Same-Photo</div><strong style="color:#f87171">${st.same_photo_suspicious_count}</strong><div class="person-count">of ${st.same_photo.count} total (rest look like collages)</div></div>
        </div>
        <div class="panel" style="padding:14px">
          <div style="display:flex;gap:14px;font-size:12px;flex-wrap:wrap;margin-bottom:8px">
            <span><span class="vl-dot" style="background:#22c55e"></span>Same person photos</span>
            <span><span class="vl-dot" style="background:#2384ff"></span>Closest other group</span>
            <span><span class="vl-dot" style="background:#ef4444"></span>Same photo clashes</span>
          </div>
          <div style="position:relative;height:350px">
            <canvas id="vlCanvas" class="vl-canvas"></canvas>
            <div id="vlTooltip" class="vl-tooltip"></div>
          </div>
          <div class="chip-row" style="margin-top:10px;align-items:center">
            <span class="person-count">Strictness:</span>
            ${["strict", "balanced", "broad"].map(k => `<button class="chip ${s.strictness === k ? "active" : ""}" data-vl-strict="${k}">${k[0].toUpperCase() + k.slice(1)}</button>`).join("")}
            <button class="btn btn-sm btn-primary" id="vlHistReclusterBtn">↻ Re-cluster now</button>
          </div>
        </div>`;
      bindModeTabs(root);
      const canvas = document.getElementById("vlCanvas"), tip = document.getElementById("vlTooltip");
      renderHistogramCanvas(canvas);
      canvas.onmousemove = ev => {
        const rect = canvas.getBoundingClientRect();
        const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
        renderHistogramCanvas(canvas, mx);
        const bi = canvas._vlHoverBin;
        if (bi !== null && bi !== undefined) {
          setTooltip(tip, `<strong>${Math.round(hData.bin_edges[bi] * 100)}% – ${Math.round(hData.bin_edges[bi + 1] * 100)}% match</strong><div class="person-count">Same person: ${hData.series.intra_raw[bi]}</div><div class="person-count">Other group: ${hData.series.inter_nn_raw[bi]}</div><div class="person-count">Same photo: ${hData.series.same_photo_raw[bi]}</div>`, mx, my, canvas.parentElement);
        } else setTooltip(tip, "");
      };
      canvas.onmouseleave = () => { renderHistogramCanvas(canvas); setTooltip(tip, ""); };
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
      return;
    }

    // ─── MODE 3 & 4: CLEAN 3D OUTLIERS / COMPACT NETWORK ───
    const isNet = vlState.mode === "network";
    const gData = vlState.galaxyData, pData = vlState.personData;
    const pickerOpts = (gData.person_picker || []).map(p => `<option value="${p.person_id}" ${vlState.personId === p.person_id ? "selected" : ""}>${esc(p.name)} (${p.photo_count}p)</option>`).join("");
    const controlsHtml = isNet ? `
      <div class="chip-row">
        <label class="vl-ctl">Show top <select id="vlMaxPeople">${[30, 55, 90, 140].map(v => `<option value="${v}" ${vlState.maxPeople === v ? "selected" : ""}>${v}</option>`).join("")}</select></label>
        <button class="chip ${vlState.netKinds.merge_candidate ? "active" : ""}" data-vl-nk="merge_candidate">Green (Merge)</button>
        <button class="chip ${vlState.netKinds.borderline ? "active" : ""}" data-vl-nk="borderline">Amber (Borderline)</button>
        <button class="chip ${vlState.netKinds.rejected ? "active" : ""}" data-vl-nk="rejected">Red (Blocked)</button>
        <button class="btn btn-sm" id="vlResetCamBtn">Reset</button>
      </div>` : vlState.galaxySub === "people" ? `
      <div class="chip-row">
        <button class="chip active" data-vl-sub="people">Top People</button>
        <button class="chip" data-vl-sub="person">1 Person Outliers</button>
        <label class="vl-ctl">Show top <select id="vlMaxPeople">${[30, 55, 100, 180].map(v => `<option value="${v}" ${vlState.maxPeople === v ? "selected" : ""}>${v}</option>`).join("")}</select></label>
        <button class="chip ${vlState.colorBy === "purity" ? "active" : ""}" id="vlColorBtn">Color: ${vlState.colorBy === "purity" ? "Purity" : "Cluster"}</button>
        <button class="chip ${vlState.showEdges ? "active" : ""}" id="vlEdgesBtn">Lines</button>
        <button class="chip ${vlState.autoSpin ? "active" : ""}" id="vlSpinBtn">Spin</button>
        <button class="btn btn-sm" id="vlResetCamBtn">Reset</button>
      </div>` : `
      <div class="chip-row">
        <button class="chip" data-vl-sub="people">Top People</button>
        <button class="chip active" data-vl-sub="person">1 Person Outliers</button>
        <select id="vlPersonSelect" class="vl-select">${pickerOpts}</select>
        <label class="vl-ctl">Outlier &lt; <strong id="vlOutVal">${Math.round((vlState.outlierThresh ?? 0.35) * 100)}%</strong> <input type="range" id="vlOutSlider" min="0.15" max="0.70" step="0.01" value="${vlState.outlierThresh ?? 0.35}" style="width:90px"/></label>
        <button class="chip ${vlState.autoSpin ? "active" : ""}" id="vlSpinBtn">Spin</button>
        <button class="btn btn-sm" id="vlResetCamBtn">Reset</button>
      </div>`;

    root.innerHTML = `
      ${topTabs}
      <div class="vl-controls">${controlsHtml}</div>
      <div class="vl-layout">
        <div class="vl-stage">
          <canvas id="vlCanvas" class="vl-canvas"></canvas>
          <div id="vlTooltip" class="vl-tooltip"></div>
          <div class="vl-hud">
            ${isNet ? `Showing top ${gData.nodes.length} • Drag bubbles or click a line to Merge/Block` : vlState.galaxySub === "people" ? `Top ${gData.nodes.length} people • Green = clean, Red = mixed • Double-click to inspect outliers` : `${pData ? `${pData.stats.shown_faces} faces` : "0"} • Green = good match, Red = outlier (far from face average)`}
          </div>
        </div>
        <aside class="vl-inspector" id="vlInspector">
          ${vlState.galaxySub === "person" && !isNet && pData ? buildPersonInspectorHtml(pData) : buildPeopleInspectorHtml(gData)}
        </aside>
      </div>`;
    bindModeTabs(root);
    const canvas = document.getElementById("vlCanvas"), tip = document.getElementById("vlTooltip"), insp = document.getElementById("vlInspector");
    const draw = () => isNet ? renderNetworkCanvas(canvas) : renderGalaxyCanvas(canvas);
    const refreshInsp = () => {
      if (!insp) return;
      insp.innerHTML = (vlState.galaxySub === "person" && !isNet && pData) ? buildPersonInspectorHtml(pData) : buildPeopleInspectorHtml(gData);
      bindInsp();
    };
    function bindInsp() {
      if (!insp) return;
      insp.querySelectorAll("[data-vl-jump]").forEach(btn => btn.onclick = () => { vlState.personId = +btn.dataset.vlJump; vlState.galaxySub = "person"; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp(); });
      insp.querySelectorAll("[data-vl-face]").forEach(el => el.onclick = () => { vlState.selectedId = +el.dataset.vlFace; refreshInsp(); draw(); });
      const b = id => document.getElementById(id);
      if (b("vlOpenPersonBtn")) b("vlOpenPersonBtn").onclick = () => vlState.openPerson(vlState.selectedId);
      if (b("vlZoomOutliersBtn")) b("vlZoomOutliersBtn").onclick = () => { vlState.personId = vlState.selectedId; vlState.galaxySub = "person"; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp(); };
      if (b("vlMergeNearestBtn")) b("vlMergeNearestBtn").onclick = () => vlState.safeAction(async () => {
        const sel = gData.nodes.find(n => n.person_id === vlState.selectedId); if (!sel || !sel.nearest_pid) return;
        const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [sel.person_id], target_id: sel.nearest_pid }) });
        vlState.lastMergeUndoable = !!res.undo_available;
        vlState.showSnackbar(`Merged into "${sel.nearest_name}"`); vlState.selectedId = null; await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlBlockNearestBtn")) b("vlBlockNearestBtn").onclick = () => vlState.safeAction(async () => {
        const sel = gData.nodes.find(n => n.person_id === vlState.selectedId); if (!sel || !sel.nearest_pid) return;
        await vlState.api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: sel.person_id, person_b: sel.nearest_pid }) });
        vlState.showSnackbar("Marked different"); await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlMergeEdgeBtn")) b("vlMergeEdgeBtn").onclick = () => vlState.safeAction(async () => {
        const e = vlState.selectedEdge; if (!e) return;
        const res = await vlState.api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [e.b], target_id: e.a }) });
        vlState.lastMergeUndoable = !!res.undo_available;
        vlState.showSnackbar("Merged both!"); vlState.selectedEdge = null; await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlBlockEdgeBtn")) b("vlBlockEdgeBtn").onclick = () => vlState.safeAction(async () => {
        const e = vlState.selectedEdge; if (!e) return;
        await vlState.api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: e.a, person_b: e.b }) });
        vlState.showSnackbar("Blocked edge"); vlState.selectedEdge = null; await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlViewFacePhotoBtn")) b("vlViewFacePhotoBtn").onclick = () => { const f = pData.faces.find(x => x.face_id === vlState.selectedId); if (f) vlState.openMediaById(f); };
      if (b("vlRejectFaceBtn")) b("vlRejectFaceBtn").onclick = () => vlState.safeAction(async () => {
        await vlState.api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: [vlState.selectedId], person_id: pData.person.person_id, suggest_similar: false }) });
        vlState.showSnackbar("Removed & blocked face"); vlState.selectedId = null; await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlSplitFaceBtn")) b("vlSplitFaceBtn").onclick = () => vlState.safeAction(async () => {
        const nm = prompt("New person name (blank = Unnamed):"); if (nm === null) return;
        await vlState.api("/api/faces/split", { method: "POST", body: JSON.stringify({ face_ids: [vlState.selectedId], old_person_id: pData.person.person_id, new_name: nm }) });
        vlState.showSnackbar("Moved to new person"); vlState.selectedId = null; await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlIgnoreFaceBtn")) b("vlIgnoreFaceBtn").onclick = () => vlState.safeAction(async () => {
        await vlState.api("/api/faces/ignore", { method: "POST", body: JSON.stringify({ face_ids: [vlState.selectedId] }) });
        vlState.showSnackbar("Ignored face box"); vlState.selectedId = null; await vlState.refreshOverview(); vlState.renderApp();
      });
      if (b("vlRejectAllOutliersBtn")) b("vlRejectAllOutliersBtn").onclick = () => vlState.safeAction(async () => {
        const thOut = vlState.outlierThresh ?? pData.stats.outlier_thresh;
        const ids = pData.faces.filter(f => f.sim < thOut).map(f => f.face_id);
        if (!ids.length || !confirm(`Remove ${ids.length} outlier face(s) (< ${Math.round(thOut * 100)}%) from "${pData.person.name}"?`)) return;
        await vlState.api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: ids, person_id: pData.person.person_id, suggest_similar: false }) });
        vlState.showSnackbar(`Removed ${ids.length} outliers`); vlState.selectedId = null; await vlState.refreshOverview(); vlState.renderApp();
      });
    }

    root.querySelectorAll("[data-vl-sub]").forEach(btn => btn.onclick = () => { vlState.galaxySub = btn.dataset.vlSub; vlState.selectedId = null; vlState.selectedEdge = null; vlState.outlierThresh = null; vlState.renderApp(); });
    const maxSel = document.getElementById("vlMaxPeople"); if (maxSel) maxSel.onchange = e => { vlState.maxPeople = +e.target.value; vlState.netPositions = null; vlState.renderApp(); };
    const pSel = document.getElementById("vlPersonSelect"); if (pSel) pSel.onchange = e => { vlState.personId = +e.target.value; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp(); };
    const outS = document.getElementById("vlOutSlider"); if (outS) outS.oninput = e => { vlState.outlierThresh = +e.target.value; const l = document.getElementById("vlOutVal"); if (l) l.textContent = `${Math.round(vlState.outlierThresh * 100)}%`; draw(); refreshInsp(); };
    const colBtn = document.getElementById("vlColorBtn"); if (colBtn) colBtn.onclick = () => { vlState.colorBy = vlState.colorBy === "purity" ? "cluster" : "purity"; colBtn.classList.toggle("active", vlState.colorBy === "purity"); colBtn.textContent = `Color: ${vlState.colorBy === "purity" ? "Purity" : "Cluster"}`; draw(); };
    const edgesBtn = document.getElementById("vlEdgesBtn"); if (edgesBtn) edgesBtn.onclick = () => { vlState.showEdges = !vlState.showEdges; edgesBtn.classList.toggle("active", vlState.showEdges); draw(); };
    const spinBtn = document.getElementById("vlSpinBtn"); if (spinBtn) spinBtn.onclick = () => { vlState.autoSpin = !vlState.autoSpin; spinBtn.classList.toggle("active", vlState.autoSpin); if (vlState.autoSpin) startSpin(); else stopAnim(); };
    const resetBtn = document.getElementById("vlResetCamBtn"); if (resetBtn) resetBtn.onclick = () => { vlState.yaw = 0.65; vlState.pitch = 0.35; vlState.zoom = 1.0; if (isNet) vlState.netPositions = computeNetLayout(gData); draw(); };
    root.querySelectorAll("[data-vl-nk]").forEach(btn => btn.onclick = () => { const k = btn.dataset.vlNk; vlState.netKinds[k] = !vlState.netKinds[k]; btn.classList.toggle("active", vlState.netKinds[k]); vlState.netPositions = computeNetLayout(gData); draw(); });

    let dragging = false, moved = false, dragNodeId = null, lastX = 0, lastY = 0;
    canvas.onmousedown = ev => {
      const rect = canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      dragging = true; moved = false; lastX = mx; lastY = my; dragNodeId = null;
      if (isNet) { const hit = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r); if (hit) dragNodeId = hit.item.person_id; }
    };
    canvas.onmousemove = ev => {
      const rect = canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      if (dragging) {
        const dx = mx - lastX, dy = my - lastY;
        if (Math.abs(dx) > 2 || Math.abs(dy) > 2) moved = true;
        lastX = mx; lastY = my;
        if (isNet && dragNodeId !== null && vlState.netPositions) {
          const p = vlState.netPositions.get(dragNodeId);
          if (p) { p.x += dx / Math.max(100, (rect.width * 0.5 - 48) * vlState.zoom); p.y += dy / Math.max(100, (rect.height * 0.5 - 48) * vlState.zoom); }
          draw(); return;
        } else if (!isNet) {
          vlState.yaw += dx * 0.008; vlState.pitch = Math.max(-1.4, Math.min(1.4, vlState.pitch + dy * 0.008)); draw(); return;
        }
      }
      if (isNet) {
        const nh = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
        if (nh) { vlState.hoveredItem = nh.item; setTooltip(tip, `<div style="display:flex;gap:8px;align-items:center"><img src="/face/${nh.item.cover_face_id}" style="width:42px;height:42px;border-radius:50%;object-fit:cover"/><div><strong>${esc(nh.item.name)}</strong><div class="person-count">${nh.item.photo_count}p • Purity ${Math.round(nh.item.cohesion * 100)}%</div></div></div>`, mx, my, canvas.parentElement); draw(); return; }
        const eh = (canvas._vlEdgeHits || []).find(h => pointToSegDist(mx, my, h.ax, h.ay, h.bx, h.by) <= 6);
        if (eh) { const na = canvas._vlNodeMap.get(eh.edge.a), nb = canvas._vlNodeMap.get(eh.edge.b); setTooltip(tip, `<strong>${esc(na?.name || "")} ↔ ${esc(nb?.name || "")}</strong><div class="person-count">${Math.round(eh.edge.sim * 100)}% match</div>`, mx, my, canvas.parentElement); draw(); return; }
        vlState.hoveredItem = null; setTooltip(tip, ""); draw();
      } else {
        const hit = (canvas._vlHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
        if (hit) {
          vlState.hoveredItem = hit.item;
          if (vlState.galaxySub === "people") setTooltip(tip, `<div style="display:flex;gap:8px;align-items:center"><img src="/face/${hit.item.cover_face_id}" style="width:42px;height:42px;border-radius:50%;object-fit:cover"/><div><strong>${esc(hit.item.name)}</strong><div class="person-count">${hit.item.photo_count}p • Purity ${Math.round(hit.item.cohesion * 100)}%</div></div></div>`, mx, my, canvas.parentElement);
          else setTooltip(tip, `<div style="display:flex;gap:8px;align-items:center"><img src="/face/${hit.item.face_id}" style="width:42px;height:42px;border-radius:50%;object-fit:cover"/><div><strong>${Math.round(hit.item.sim * 100)}% match</strong><div class="person-count">${esc(hit.item.file_name)}</div></div></div>`, mx, my, canvas.parentElement);
        } else { vlState.hoveredItem = null; setTooltip(tip, ""); }
        draw();
      }
    };
    if (vlState._mouseupHandler) window.removeEventListener("mouseup", vlState._mouseupHandler);
    vlState._mouseupHandler = () => { dragging = false; dragNodeId = null; };
    window.addEventListener("mouseup", vlState._mouseupHandler);
    canvas.onclick = ev => {
      if (moved) return;
      const rect = canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      if (isNet) {
        const nh = (canvas._vlNodeHits || []).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
        if (nh) { vlState.selectedId = nh.item.person_id; vlState.selectedEdge = null; }
        else { const eh = (canvas._vlEdgeHits || []).find(h => pointToSegDist(mx, my, h.ax, h.ay, h.bx, h.by) <= 6); vlState.selectedEdge = eh ? eh.edge : null; vlState.selectedId = null; }
      } else {
        const hit = (canvas._vlHits || []).slice().reverse().find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
        vlState.selectedId = hit ? (vlState.galaxySub === "people" ? hit.item.person_id : hit.item.face_id) : null;
      }
      refreshInsp(); draw();
    };
    canvas.ondblclick = ev => {
      if (vlState.galaxySub !== "people" && !isNet) return;
      const rect = canvas.getBoundingClientRect(), mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
      const hit = (isNet ? (canvas._vlNodeHits || []) : (canvas._vlHits || []).slice().reverse()).find(h => Math.hypot(mx - h.sx, my - h.sy) <= h.r);
      if (hit) { vlState.mode = "galaxy"; vlState.galaxySub = "person"; vlState.personId = hit.item.person_id; vlState.outlierThresh = null; vlState.selectedId = null; vlState.renderApp(); }
    };
    canvas.onwheel = ev => { ev.preventDefault(); vlState.zoom = Math.max(0.55, Math.min(4.5, vlState.zoom * (ev.deltaY < 0 ? 1.12 : 0.89))); draw(); };
    function startSpin() {
      stopAnim();
      const tick = () => { if (!vlState.autoSpin || vlState.mode !== "galaxy" || !canvas.isConnected) { stopAnim(); return; } if (!dragging) { vlState.yaw += 0.005; draw(); } vlState.rafId = requestAnimationFrame(tick); };
      vlState.rafId = requestAnimationFrame(tick);
    }
    draw(); bindInsp();
    if (vlState.autoSpin && !isNet) startSpin();
  }

  window.DJVectorLab = { render: renderVectorLab, stop: stopAnim };
})();
