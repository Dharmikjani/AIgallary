const state = {
      tab: "pictures",
      activePersonId: null,
      activeAlbum: null,
      filterFav: false,
      filterVid: false,
      filterNoFaces: false,
      filterPersonIds: [],
      search: "",
      cols: 5,
      overview: null,
      selectedPersons: new Set(),
      viewerList: [],
      viewerIdx: 0,
      viewerFaces: [],
      showFaceBoxes: true,
      snackbarTimer: null,
      similarPayload: null,
      scrollPositions: {},
      lastViewKey: "pictures",
      mediaItems: [],
      mediaTotal: 0,
      mediaHasMore: false,
      mediaLoadingMore: false,
      lastPeopleList: [],
      selectedPersonCache: new Map(),
      mergeTargetId: null,
      isPoppingHistory: false,
      searchDebounce: null,
      renderSeq: 0,
      viewerSeq: 0,
      peopleSort: "photos",
      showHiddenPeople: false,
      personSelectMode: false,
      selectedPersonFaces: new Set(),
      viewerZoom: 1,
      viewerPanX: 0,
      viewerPanY: 0,
      activeFaceAction: null,
    };

    let mediaObserver = null;

    function pushNavState() {
      if (state.isPoppingHistory) return;
      const snap = {
        tab: state.tab,
        activePersonId: state.activePersonId,
        activeAlbum: state.activeAlbum,
        filterFav: state.filterFav,
        filterVid: state.filterVid,
        filterNoFaces: state.filterNoFaces,
        filterPersonIds: [...state.filterPersonIds],
        viewerOpen: $("viewerModal").classList.contains("open"),
      };
      const cur = history.state;
      if (
        cur &&
        cur.tab === snap.tab &&
        cur.activePersonId === snap.activePersonId &&
        cur.activeAlbum === snap.activeAlbum &&
        cur.filterFav === snap.filterFav &&
        cur.filterVid === snap.filterVid &&
        Boolean(cur.filterNoFaces) === snap.filterNoFaces &&
        JSON.stringify(cur.filterPersonIds || []) === JSON.stringify(snap.filterPersonIds) &&
        cur.viewerOpen === snap.viewerOpen
      ) {
        return;
      }
      history.pushState(snap, "");
    }

    function updateLiveScanUI() {
      if (!state.overview) return;
      const prog = state.overview.progress;
      const scan = state.overview.scan;
      $("badge-pictures").textContent = prog.total;
      $("badge-people").textContent = prog.people;
      $("topScanBtn").textContent = scan.running ? "⏸ Pause Scan" : (prog.pending > 0 ? `Scan (${prog.pending})` : "Synced");

      const meta = $("scanMeta");
      if (meta) {
        const batchProg = scan.total > 0 ? `${scan.processed}/${scan.total}` : `${prog.scanned}/${prog.total}`;
        const foundTxt = scan.faces_found > 0 ? ` • +${scan.faces_found} faces` : "";
        const bulkNote = scan.total > 200 ? " • clustering at end" : "";
        const base = scan.running
          ? `${scan.message} (${batchProg}${foundTxt}) • ${scan.photos_per_sec.toFixed(1)}/s${scan.eta_text ? " • " + scan.eta_text : ""}${bulkNote} • overall ${prog.scanned}/${prog.total}`
          : prog.pending > 0
            ? `Indexed ${prog.scanned} of ${prog.total} • ${prog.faces} faces • ${prog.pending} pending`
            : `All ${prog.total} items checked • ${prog.faces} faces`;
        meta.innerHTML = `${esc(base)}${scan.last_error ? `<div class="scan-err">⚠ ${esc(scan.last_error)}</div>` : ""}`;
      }
      const fill = document.querySelector(".progress-fill");
      if (fill) {
        if (scan.running && scan.total > 0) {
          fill.style.width = `${Math.min(100, Math.round((scan.processed / scan.total) * 100))}%`;
        } else if (prog.total > 0) {
          fill.style.width = `${Math.round((prog.scanned / prog.total) * 100)}%`;
        }
      }
      const cardBtn = $("cardScanBtn");
      if (cardBtn) {
        const pending = (state.overview && state.overview.progress && state.overview.progress.pending) || 0;
        cardBtn.textContent = scan.running ? "⏸ Pause" : (pending > 0 ? `▶ Scan (${pending})` : "✓ Synced");
        cardBtn.classList.toggle("btn-primary", !scan.running && pending > 0);
      }
    }

    function getViewKey() {
      if (state.tab === "people" && state.activePersonId) return `person:${state.activePersonId}`;
      if (state.tab === "pictures" && state.filterPersonIds.length) return `pictures:together:${state.filterPersonIds.join(",")}`;
      if (state.tab === "pictures" && state.activeAlbum) return `album:${state.activeAlbum}`;
      if (state.tab === "pictures" && state.filterNoFaces) return "pictures:nofaces";
      if (state.tab === "pictures" && state.filterFav) return "pictures:fav";
      if (state.tab === "pictures" && state.filterVid) return "pictures:vid";
      return state.tab;
    }

    function saveScrollPosition() {
      const root = $("viewRoot");
      if (root) state.scrollPositions[state.lastViewKey] = root.scrollTop;
    }

    function restoreScrollPosition(key) {
      const root = $("viewRoot");
      const saved = state.scrollPositions[key] ?? 0;
      requestAnimationFrame(() => {
        if (root) root.scrollTop = saved;
      });
    }

    const $ = id => document.getElementById(id);

    async function api(url, opts = {}) {
      const timeoutMs = opts.timeoutMs ?? 30000;
      const ctrl = new AbortController();
      const timer = setTimeout(() => ctrl.abort(), timeoutMs);
      try {
        const { timeoutMs: _t, ...fetchOpts } = opts;
        const res = await fetch(url, {
          headers: { "Content-Type": "application/json" },
          signal: ctrl.signal,
          ...fetchOpts,
        });
        if (!res.ok) {
          const err = await res.json().catch(() => ({ detail: res.statusText }));
          throw new Error(err.detail || res.statusText);
        }
        return res.json();
      } catch (e) {
        if (e && e.name === "AbortError") {
          throw new Error("Request timed out (server may be busy scanning). Please try again.");
        }
        throw e;
      } finally {
        clearTimeout(timer);
      }
    }

    async function safeAction(fn) {
      try {
        return await fn();
      } catch (err) {
        showSnackbar(`Error: ${err && err.message ? err.message : err}`);
        return null;
      }
    }

    function showTabLoading(root, title, subtitle) {
      root.innerHTML = `
        <div class="empty-card" style="padding:64px 24px">
          <div class="spinner"></div>
          <h3>${esc(title)}</h3>
          <p>${esc(subtitle)}</p>
        </div>`;
    }

    function showTabError(root, title, message) {
      root.innerHTML = `
        <div class="empty-card" style="padding:52px 24px">
          <h3>${esc(title)}</h3>
          <p>${esc(message)}</p>
          <button class="btn btn-primary" id="retryTabBtn">↻ Retry</button>
        </div>`;
      const rb = $("retryTabBtn");
      if (rb) rb.onclick = () => render();
    }

    function fmtDuration(ms) {
      if (!ms) return "0:00";
      const s = Math.floor(ms / 1000);
      const m = Math.floor(s / 60);
      return `${m}:${String(s % 60).padStart(2, "0")}`;
    }

    function showSnackbar(text, undoFn = null) {
      clearTimeout(state.snackbarTimer);
      $("snackbarText").textContent = text;
      const u = $("snackbarUndo");
      if (undoFn) {
        u.style.display = "inline";
        u.onclick = () => {
          undoFn();
          $("snackbar").classList.remove("show");
          clearTimeout(state.snackbarTimer);
        };
      } else {
        u.style.display = "none";
      }
      $("snackbar").classList.add("show");
      state.snackbarTimer = setTimeout(() => $("snackbar").classList.remove("show"), 5000);
    }

    function esc(str) {
      return String(str ?? "").replace(/[&<>"']/g, c => ({ "&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;","'":"&#39;" }[c]));
    }

    async function refreshOverview() {
      state.overview = await api("/api/overview");
      const p = state.overview.progress;
      const s = state.overview.settings;
      $("badge-pictures").textContent = p.total;
      $("badge-people").textContent = p.people;
      document.documentElement.setAttribute("data-theme", s.theme);
      $("themeToggle").textContent = s.theme === "dark" ? "Light" : "Dark";
      const scan = state.overview.scan;
      $("topScanBtn").textContent = scan.running ? "⏸ Pause Scan" : (p.pending > 0 ? `Scan (${p.pending})` : "Synced");
      const footerEl = $("sidebarEngineText");
      if (footerEl) {
        const modeLbl = s.recognizer_profile === "extreme_adaface" ? "Max Accuracy" : "Fast Mode";
        footerEl.textContent = `${modeLbl}${s.flip_tta ? " • Enhanced TTA" : ""}`;
      }
    }

    function updateMergeBar() {
      const bar = $("mergeBar");
      const show = state.tab === "people" && !state.activePersonId && state.selectedPersons.size >= 2;
      if (show) {
        $("mergeBarText").textContent = `${state.selectedPersons.size} people selected`;
        bar.classList.add("show");
      } else {
        bar.classList.remove("show");
      }
      document.body.classList.toggle("has-merge-bar", show);
    }

    async function addFolderInteractive() {
      try {
        const picked = await api("/api/folders/pick", { method: "POST" });
        if (picked.cancelled || !picked.path) return;
        const added = await api("/api/folders", {
          method: "POST",
          body: JSON.stringify({ path: picked.path }),
        });
        showSnackbar(`Indexed ${added.added_items} new items from folder`);
        await refreshOverview();
        render();
      } catch (e) {
        const manual = prompt("Enter full Windows folder path to index (read-only):");
        if (!manual) return;
        try {
          const added = await api("/api/folders", { method: "POST", body: JSON.stringify({ path: manual }) });
          showSnackbar(`Indexed ${added.added_items} new items`);
          await refreshOverview();
          render();
        } catch (err) {
          showSnackbar(`Error: ${err.message}`);
        }
      }
    }

    async function render(preserveScroll = false) {
      const mySeq = ++state.renderSeq;
      if (state.tab !== "vectorlab" && window.DJVectorLab && window.DJVectorLab.stop) window.DJVectorLab.stop();
      if (state.tab !== "photouniverse" && window.DJPhotoUniverse && window.DJPhotoUniverse.stop) window.DJPhotoUniverse.stop();
      document.documentElement.style.setProperty("--cols", state.cols);
      document.querySelectorAll(".nav-item").forEach(el => el.classList.toggle("active", el.dataset.tab === state.tab));
      updateMergeBar();
      const root = $("viewRoot");
      if (!preserveScroll) {
        const loadingLabels = {
          pictures: ["Loading pictures...", "Fetching timeline items from local library."],
          people: ["Loading people...", "Reading face clusters from local database."],
          albums: ["Loading albums...", "Preparing folder summaries."],
          cleanup: ["Scanning for near-duplicates...", "Comparing 64-bit dHash fingerprints across indexed photos (may take a moment while a scan is running)."],
          vectorlab: ["Mapping 3D Face Universe...", "Computing offline 512-D k-NN manifold & social gravity."],
          photouniverse: ["Building 3D Photo Universe...", "Computing exact multi-face 512-D distances across all faces in each photo."],
          settings: ["Loading settings...", "Reading engine configuration."],
        };
        const [lt, ls] = loadingLabels[state.tab] || ["Loading...", ""];
        showTabLoading(root, lt, ls);
      }
      try {
        if (!state.overview) await refreshOverview();
        if (mySeq !== state.renderSeq) return;
      } catch (err) {
        if (mySeq === state.renderSeq) showTabError(root, "Could not reach local server", err.message);
        return;
      }
      const s = state.overview.settings;
      const prog = state.overview.progress;
      const scan = state.overview.scan;
      const viewKey = getViewKey();
      const savedBeforeRender = preserveScroll ? root.scrollTop : (state.scrollPositions[viewKey] ?? 0);
      if (viewKey !== state.lastViewKey) {
        state.scrollPositions[state.lastViewKey] = root.scrollTop;
        state.lastViewKey = viewKey;
      }

      if (state.tab === "pictures") {
        const s = state.overview.settings;
        const params = new URLSearchParams({ offset: "0", limit: "200" });
        if (state.activeAlbum) params.set("album", state.activeAlbum);
        if (state.filterFav) params.set("favorite", "true");
        if (state.filterVid) params.set("video", "true");
        if (state.filterNoFaces) params.set("no_faces", "true");
        if (state.filterPersonIds.length) params.set("person_ids", state.filterPersonIds.join(","));
        if (s.hide_clutter_timeline) params.set("hide_clutter", "true");
        if (state.search.trim()) params.set("q", state.search.trim());
        let page;
        try {
          page = await api(`/api/media?${params}`);
        } catch (err) {
          if (mySeq === state.renderSeq) showTabError(root, "Could not load pictures", err.message);
          return;
        }
        if (mySeq !== state.renderSeq) return;
        state.mediaItems = page.items;
        state.mediaTotal = page.total;
        state.mediaHasMore = page.has_more;

        if (!state.mediaItems.length && prog.total === 0) {
          root.innerHTML = `
            <div class="empty-card">
              <div style="font-size:44px">📁</div>
              <h2>No folders indexed yet</h2>
              <p>Add any local folder (e.g. a small test folder, Pictures, or a Google Takeout backup). Original files stay 100% read-only.</p>
              <button class="btn btn-primary" id="emptyAddBtn">+ Add Folder</button>
            </div>`;
          $("emptyAddBtn").onclick = addFolderInteractive;
          return;
        }

        const renderMediaGridHtml = () => {
          const groups = new Map();
          const jumpMonths = new Map();
          for (const m of state.mediaItems) {
            if (!groups.has(m.date_label)) groups.set(m.date_label, []);
            groups.get(m.date_label).push(m);
            const parts = String(m.date_label || "").split(" ");
            const ym = parts.length === 3 ? `${parts[0]} ${parts[2]}` : m.date_label;
            if (ym && !jumpMonths.has(ym)) jumpMonths.set(ym, `grp-${m.date_label.replace(/[^a-zA-Z0-9]/g, "-")}`);
          }
          const heading = state.filterPersonIds.length
            ? "Photos Together"
            : (state.filterNoFaces ? "No Faces Detected" : (state.activeAlbum || (state.filterFav ? "Favorites" : state.filterVid ? "Videos" : "Pictures")));
          return `
            <div class="page-header">
              <div>
                <div class="page-title">${esc(heading)}</div>
                <div class="page-sub">Showing ${state.mediaItems.length} of ${state.mediaTotal} items • ${prog.faces} faces detected offline</div>
              </div>
              <div class="chip-row">
                ${(state.activeAlbum || state.filterFav || state.filterVid || state.filterNoFaces || state.filterPersonIds.length) ? `<button class="btn btn-sm" id="clearFilterBtn">← All</button>` : ""}
                ${state.filterNoFaces ? `<button class="btn btn-sm btn-primary" id="retryZeroFacesBtn">🎯 Retry 0-face (SCRFD-10G @0.38)</button>` : ""}
                <button class="chip ${s.hide_clutter_timeline ? "active" : ""}" id="clutterChip">Hide clutter</button>
                <label style="display:flex;align-items:center;gap:8px;font-size:12.5px;color:var(--muted)">
                  Cols <input type="range" min="3" max="7" value="${state.cols}" id="colSlider" style="width:90px"/>
                </label>
              </div>
            </div>
            ${jumpMonths.size > 1 ? `
              <div class="jump-bar">
                ${[...jumpMonths.entries()].map(([lbl, anchor]) => `<button class="jump-pill" data-jump="${anchor}">${esc(lbl)}</button>`).join("")}
              </div>
            ` : ""}
            ${[...groups.entries()].map(([date, list]) => `
              <div class="date-header" id="grp-${date.replace(/[^a-zA-Z0-9]/g, "-")}"><span>${esc(date)}</span><span>${list.length}</span></div>
              <div class="media-grid">
                ${list.map(m => `
                  <div class="tile" data-open="${m.media_id}">
                    <img loading="lazy" src="/thumb/${m.media_id}" alt="${esc(m.file_name)}"/>
                    ${m.is_favorite ? `<span class="tile-fav">♥</span>` : ""}
                    ${m.is_video ? `<span class="tile-badge">▶ ${fmtDuration(m.duration_ms)}</span>` : (m.face_count ? `<span class="tile-badge">${m.face_count}</span>` : "")}
                  </div>
                `).join("")}
              </div>
            `).join("") || `<div class="empty-card"><p>No items match this filter or search query.</p></div>`}
            ${state.mediaHasMore ? `
              <div id="loadMoreWrap" style="display:flex;justify-content:center;padding:24px 0">
                <button class="btn" id="loadMoreBtn">Load more (${state.mediaTotal - state.mediaItems.length} remaining)</button>
              </div>
            ` : ""}
          `;
        };

        const bindMediaEvents = () => {
          $("colSlider").oninput = e => { state.cols = +e.target.value; document.documentElement.style.setProperty("--cols", state.cols); };
          root.querySelectorAll("[data-jump]").forEach(el => el.onclick = () => {
            const target = document.getElementById(el.dataset.jump);
            if (target) target.scrollIntoView({ behavior: "smooth", block: "start" });
          });
          $("clutterChip").onclick = async () => {
            await api("/api/settings", { method: "POST", body: JSON.stringify({ hide_clutter_timeline: !s.hide_clutter_timeline }) });
            await refreshOverview(); render(true);
          };
          if ($("clearFilterBtn")) $("clearFilterBtn").onclick = () => {
            const wasTogether = state.filterPersonIds.length > 0;
            state.activeAlbum = null;
            state.filterFav = false;
            state.filterVid = false;
            state.filterNoFaces = false;
            state.filterPersonIds = [];
            state.tab = wasTogether ? "people" : "albums";
            pushNavState();
            render();
          };
          if ($("retryZeroFacesBtn")) $("retryZeroFacesBtn").onclick = () => safeAction(async () => {
            await api("/api/scan/retry-zero-faces?score_thresh=0.38", { method: "POST" });
            showSnackbar("Started SCRFD-10G (@0.38) retry on 0-face photos!");
            await refreshOverview();
            state.tab = "people";
            state.filterNoFaces = false;
            pushNavState();
            render();
          });
          root.querySelectorAll("[data-open]").forEach(el => el.onclick = () => openViewer(state.mediaItems, +el.dataset.open));
          const btn = $("loadMoreBtn");
          if (btn) btn.onclick = loadMoreMedia;
          if (mediaObserver) mediaObserver.disconnect();
          const sentinel = $("loadMoreWrap");
          if (sentinel && state.mediaHasMore) {
            mediaObserver = new IntersectionObserver(entries => {
              if (entries[0].isIntersecting) loadMoreMedia();
            }, { root: root, rootMargin: "320px" });
            mediaObserver.observe(sentinel);
          }
        };

        const renderTileHtml = m => `
          <div class="tile" data-open="${m.media_id}">
            <img loading="lazy" src="/thumb/${m.media_id}" alt="${esc(m.file_name)}"/>
            ${m.is_favorite ? `<span class="tile-fav">♥</span>` : ""}
            ${m.is_video ? `<span class="tile-badge">▶ ${fmtDuration(m.duration_ms)}</span>` : (m.face_count ? `<span class="tile-badge">${m.face_count}</span>` : "")}
          </div>`;

        const bindTileClicks = container => {
          container.querySelectorAll("[data-open]").forEach(el => {
            el.onclick = () => openViewer(state.mediaItems, +el.dataset.open);
          });
        };

        async function loadMoreMedia() {
          if (state.mediaLoadingMore || !state.mediaHasMore || mySeq !== state.renderSeq) return;
          state.mediaLoadingMore = true;
          const b = $("loadMoreBtn");
          if (b) b.textContent = "Loading...";
          try {
            const p2 = new URLSearchParams({ offset: String(state.mediaItems.length), limit: "200" });
            if (state.activeAlbum) p2.set("album", state.activeAlbum);
            if (state.filterFav) p2.set("favorite", "true");
            if (state.filterVid) p2.set("video", "true");
            if (state.filterNoFaces) p2.set("no_faces", "true");
            if (state.filterPersonIds.length) p2.set("person_ids", state.filterPersonIds.join(","));
            if (s.hide_clutter_timeline) p2.set("hide_clutter", "true");
            if (state.search.trim()) p2.set("q", state.search.trim());
            const next = await api(`/api/media?${p2}`);
            if (mySeq !== state.renderSeq) return;
            state.mediaItems = state.mediaItems.concat(next.items);
            state.mediaTotal = next.total;
            state.mediaHasMore = next.has_more;

            // Append ONLY newly loaded items instead of destroying & flickering existing DOM/images!
            const sentinel = $("loadMoreWrap");
            const sub = root.querySelector(".page-sub");
            if (sub) sub.textContent = `Showing ${state.mediaItems.length} of ${state.mediaTotal} items • ${prog.faces} faces detected offline`;

            const newGroups = new Map();
            for (const m of next.items) {
              if (!newGroups.has(m.date_label)) newGroups.set(m.date_label, []);
              newGroups.get(m.date_label).push(m);
            }
            const frag = document.createDocumentFragment();
            for (const [date, list] of newGroups.entries()) {
              const anchorId = `grp-${date.replace(/[^a-zA-Z0-9]/g, "-")}`;
              const existingHeader = document.getElementById(anchorId);
              if (existingHeader && existingHeader.nextElementSibling && existingHeader.nextElementSibling.classList.contains("media-grid")) {
                const grid = existingHeader.nextElementSibling;
                const tmp = document.createElement("div");
                tmp.innerHTML = list.map(renderTileHtml).join("");
                bindTileClicks(tmp);
                while (tmp.firstChild) grid.appendChild(tmp.firstChild);
                const cntEl = existingHeader.querySelector("span:last-child");
                if (cntEl) cntEl.textContent = String(grid.children.length);
              } else {
                const hdr = document.createElement("div");
                hdr.className = "date-header";
                hdr.id = anchorId;
                hdr.innerHTML = `<span>${esc(date)}</span><span>${list.length}</span>`;
                const grid = document.createElement("div");
                grid.className = "media-grid";
                grid.innerHTML = list.map(renderTileHtml).join("");
                bindTileClicks(grid);
                frag.appendChild(hdr);
                frag.appendChild(grid);
              }
            }
            if (sentinel && sentinel.parentNode === root) {
              root.insertBefore(frag, sentinel);
              if (state.mediaHasMore) {
                const btn = $("loadMoreBtn");
                if (btn) btn.textContent = `Load more (${state.mediaTotal - state.mediaItems.length} remaining)`;
              } else {
                if (mediaObserver) mediaObserver.disconnect();
                sentinel.remove();
              }
            }
          } catch (err) {
            showSnackbar(`Error loading more: ${err.message}`);
            const btn = $("loadMoreBtn");
            if (btn) btn.textContent = `Retry load (${state.mediaTotal - state.mediaItems.length} remaining)`;
          } finally {
            state.mediaLoadingMore = false;
          }
        }

        root.innerHTML = renderMediaGridHtml();
        bindMediaEvents();
        restoreScrollPosition(viewKey);
        if (preserveScroll) root.scrollTop = savedBeforeRender;
      }

      else if (state.tab === "people") {
        if (state.activePersonId) {
          let data;
          try {
            data = await api(`/api/people/${state.activePersonId}`);
          } catch (err) {
            if (mySeq !== state.renderSeq) return;
            state.activePersonId = null;
            showSnackbar("Person is no longer available (returned to People).");
            render();
            return;
          }
          if (mySeq !== state.renderSeq) return;
          const p = data.person;
          const items = data.media;
          const selCount = state.selectedPersonFaces.size;
          root.innerHTML = `
            <div class="page-header">
              <div>
                <div class="page-title">${esc(p.name || "Unnamed Person")}${p.is_hidden ? ' <small style="color:var(--muted);font-size:14px">(Hidden)</small>' : ""}</div>
                <div class="page-sub">${items.length} photos & videos • 12-anchor cluster • Top-3 consensus</div>
              </div>
              <div class="chip-row">
                <button class="btn" id="backPeopleBtn">← People</button>
                <button class="btn ${state.personSelectMode ? "btn-primary" : ""}" id="togglePersonSelBtn">${state.personSelectMode ? `Done (${selCount})` : "☑ Select"}</button>
                <button class="btn" id="renameBtn">✎ Rename</button>
                <button class="btn" id="pinBtn">${p.is_pinned ? "★ Unpin" : "☆ Pin"}</button>
                <button class="btn" id="hidePersonBtn">${p.is_hidden ? "👁 Unhide" : "🚫 Hide"}</button>
              </div>
            </div>
            ${state.personSelectMode && selCount > 0 ? `
              <div class="engine-card" style="padding:12px 16px;margin-bottom:14px;flex-direction:row;align-items:center;justify-content:space-between;flex-wrap:wrap">
                <strong>${selCount} selected</strong>
                <div class="chip-row">
                  ${selCount === 1 ? `<button class="btn btn-sm" id="bulkCoverBtn">⭐ Set Cover</button>` : ""}
                  <button class="btn btn-sm" id="bulkSplitBtn">⑂ Split to New</button>
                  <button class="btn btn-sm btn-danger" id="bulkRejectBtn">✕ Not This Person</button>
                  <button class="btn btn-sm" id="bulkIgnoreBtn">🙈 Ignore</button>
                </div>
              </div>
            ` : ""}
            <div class="media-grid">
              ${items.map(m => {
                const isSel = state.selectedPersonFaces.has(m.face_id);
                return `
                <div class="tile ${isSel ? "selected" : ""}" data-open="${m.media_id}" data-fid="${m.face_id}">
                  <img loading="lazy" src="/thumb/${m.media_id}" alt="${esc(m.file_name)}"/>
                  ${isSel ? `<div class="tile-sel-dot">✓</div>` : ""}
                  ${m.is_video ? `<span class="tile-badge">▶ ${m.video_timestamp_ms != null ? fmtDuration(m.video_timestamp_ms) : fmtDuration(m.duration_ms)}</span>` : ""}
                  ${!state.personSelectMode ? `<button class="btn btn-sm btn-danger" data-reject="${m.face_id}" style="position:absolute;top:6px;right:6px;padding:3px 7px;font-size:11px" title="Not This Person">✕</button>` : ""}
                </div>`;
              }).join("")}
            </div>
          `;
          $("backPeopleBtn").onclick = () => {
            saveScrollPosition();
            state.activePersonId = null;
            state.personSelectMode = false;
            state.selectedPersonFaces.clear();
            pushNavState();
            render();
          };
          $("togglePersonSelBtn").onclick = () => {
            state.personSelectMode = !state.personSelectMode;
            if (!state.personSelectMode) {
              state.selectedPersonFaces.clear();
            }
            render(true);
          };
          $("renameBtn").onclick = async () => {
            const nxt = prompt("Enter name for this person:", p.name || "");
            if (nxt === null) return;
            await api(`/api/people/${p.person_id}/rename`, { method: "POST", body: JSON.stringify({ name: nxt }) });
            showSnackbar(`Saved name "${nxt.trim() || "Unnamed"}"`);
            render(true);
          };
          $("pinBtn").onclick = async () => {
            await api(`/api/people/${p.person_id}/pin`, { method: "POST" });
            render(true);
          };
          $("hidePersonBtn").onclick = async () => {
            const r = await api(`/api/people/${p.person_id}/hide`, { method: "POST" });
            showSnackbar(r.is_hidden ? "Person hidden" : "Person unhidden");
            render(true);
          };
          if ($("bulkCoverBtn")) $("bulkCoverBtn").onclick = () => safeAction(async () => {
            const fid = [...state.selectedPersonFaces][0];
            await api(`/api/people/${p.person_id}/cover`, { method: "POST", body: JSON.stringify({ face_id: fid }) });
            showSnackbar("Updated cover photo");
            state.personSelectMode = false; state.selectedPersonFaces.clear();
            await refreshOverview(); render(true);
          });
          if ($("bulkSplitBtn")) $("bulkSplitBtn").onclick = () => safeAction(async () => {
            const nm = prompt("Optional name for new person:", "");
            if (nm === null) return;
            const fids = [...state.selectedPersonFaces];
            const res = await api("/api/faces/split", { method: "POST", body: JSON.stringify({ face_ids: fids, old_person_id: p.person_id, new_name: nm }) });
            showSnackbar(`Split ${res.count} faces into new person`);
            state.personSelectMode = false; state.selectedPersonFaces.clear();
            await refreshOverview(); render(true);
          });
          if ($("bulkRejectBtn")) $("bulkRejectBtn").onclick = () => safeAction(async () => {
            const fids = [...state.selectedPersonFaces];
            const res = await api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: fids, person_id: p.person_id, suggest_similar: true }) });
            state.personSelectMode = false; state.selectedPersonFaces.clear();
            showSnackbar(`Removed ${fids.length} photos from this person`, () => safeAction(async () => {
              await api("/api/faces/undo", { method: "POST", body: JSON.stringify({ snapshot: res.undo_snapshot }) });
              render(true);
            }));
            if (res.similar_wrong_faces && res.similar_wrong_faces.length) {
              openSimilarDialog(p.person_id, p.name || "this person", res.similar_wrong_faces);
            }
            await refreshOverview(); render(true);
          });
          if ($("bulkIgnoreBtn")) $("bulkIgnoreBtn").onclick = () => safeAction(async () => {
            const fids = [...state.selectedPersonFaces];
            await api("/api/faces/ignore", { method: "POST", body: JSON.stringify({ face_ids: fids }) });
            showSnackbar(`Ignored ${fids.length} face box${fids.length === 1 ? "" : "es"}`);
            state.personSelectMode = false; state.selectedPersonFaces.clear();
            await refreshOverview(); render(true);
          });
          root.querySelectorAll("[data-reject]").forEach(btn => {
            btn.onclick = async e => {
              e.stopPropagation();
              const fid = +btn.dataset.reject;
              const res = await api("/api/faces/reject", {
                method: "POST",
                body: JSON.stringify({ face_ids: [fid], person_id: p.person_id, suggest_similar: true }),
              });
              showSnackbar("Removed & blocked from this person", async () => {
                await api("/api/faces/undo", { method: "POST", body: JSON.stringify({ snapshot: res.undo_snapshot }) });
                render(true);
              });
              if (res.similar_wrong_faces && res.similar_wrong_faces.length) {
                openSimilarDialog(p.person_id, p.name || "this person", res.similar_wrong_faces);
              }
              await refreshOverview();
              render(true);
            };
          });
          root.querySelectorAll("[data-open]").forEach(el => el.onclick = () => {
            if (state.personSelectMode) {
              const fid = +el.dataset.fid;
              if (state.selectedPersonFaces.has(fid)) state.selectedPersonFaces.delete(fid);
              else state.selectedPersonFaces.add(fid);
              render(true);
            } else {
              openViewer(items, +el.dataset.open);
            }
          });
          requestAnimationFrame(() => { root.scrollTop = savedBeforeRender; });
          return;
        }

        const params = new URLSearchParams({
          hide_single: String(s.hide_single),
          include_hidden: String(state.showHiddenPeople),
          sort: state.peopleSort,
        });
        if (state.search.trim()) params.set("q", state.search.trim());
        let people;
        try {
          people = await api(`/api/people?${params}`);
        } catch (err) {
          if (mySeq === state.renderSeq) showTabError(root, "Could not load people", err.message);
          return;
        }
        if (mySeq !== state.renderSeq) return;
        state.lastPeopleList = people;
        for (const p of people) state.selectedPersonCache.set(p.person_id, p);
        const pct = scan.running && scan.total > 0
          ? Math.min(100, Math.round((scan.processed / scan.total) * 100))
          : (prog.total > 0 ? Math.round((prog.scanned / prog.total) * 100) : 0);
        const batchProg = scan.total > 0 ? `${scan.processed}/${scan.total}` : `${prog.scanned}/${prog.total}`;
        const foundTxt = scan.faces_found > 0 ? ` • +${scan.faces_found} faces` : "";
        const bulkNote = scan.total > 200 ? " • clustering at end" : "";
        const statusLine = scan.running
          ? `${scan.message} (${batchProg}${foundTxt}) • ${scan.photos_per_sec.toFixed(1)}/s${scan.eta_text ? " • " + scan.eta_text : ""}${bulkNote} • overall ${prog.scanned}/${prog.total}`
          : prog.pending > 0
            ? `Indexed ${prog.scanned} of ${prog.total} • ${prog.faces} faces • ${prog.pending} pending`
            : `All ${prog.total} items checked • ${prog.faces} faces`;

        root.innerHTML = `
          <div class="page-header">
            <div>
              <div class="page-title">People</div>
              <div class="page-sub">${people.length} groups • 100% Offline • Shift-click or right-click to select & merge</div>
            </div>
          </div>
          <div class="engine-card">
            <div class="engine-top">
              <div>
                <div class="engine-title">Offline Face Engine • ${s.recognizer_profile === "extreme_adaface" ? "Max Accuracy" : "Fast Mode"}${s.flip_tta ? " • Enhanced TTA" : ""}</div>
                <div class="engine-meta" id="scanMeta">${esc(statusLine)}</div>
              </div>
              <div style="display:flex;gap:8px">
                <button class="btn" id="reclusterBtn">↻ Re-cluster</button>
                <button class="btn ${scan.running ? "" : (prog.pending > 0 ? "btn-primary" : "")}" id="cardScanBtn">${scan.running ? "⏸ Pause" : (prog.pending > 0 ? `▶ Scan (${prog.pending})` : "✓ Synced")}</button>
              </div>
            </div>
            <div class="progress-track"><div class="progress-fill" style="width:${pct}%"></div></div>
            <div class="chip-row">
              ${[["fast_mbf","⚡ Fast (w600k_mbf)"],["extreme_adaface","🎯 Extreme (AdaFace)"]].map(([k,lbl]) => `<button class="chip ${s.recognizer_profile===k?"active":""}" data-rec="${k}">${lbl}</button>`).join("")}
              <button class="chip ${s.flip_tta?"active":""}" id="flipTtaBtn">Flip TTA</button>
            </div>
            <div class="chip-row">
              ${["strict","balanced","broad"].map(st => `<button class="chip ${s.strictness===st?"active":""}" data-strict="${st}">${st[0].toUpperCase()+st.slice(1)}</button>`).join("")}
              ${["extreme","balanced"].map(md => `<button class="chip ${s.model_mode===md?"active":""}" data-mode="${md}">${md==="extreme"?"SCRFD-10G":"SCRFD-2.5G"}</button>`).join("")}
              <button class="chip ${s.hide_single?"active":""}" id="hideSingleBtn">Hide 1-photo</button>
              <button class="chip" id="reviewSingleBtn">Review 1-photo</button>
              <button class="chip" id="samePhotoReviewBtn">👥 Same-photo</button>
              <button class="chip" id="pairReviewBtn">✨ Smart Review</button>
              <button class="chip ${state.showHiddenPeople?"active":""}" id="showHiddenBtn">Show hidden</button>
              <button class="chip ${state.peopleSort==="photos"?"active":""}" data-psort="photos">Most items</button>
              <button class="chip ${state.peopleSort==="name"?"active":""}" data-psort="name">A–Z</button>
              <button class="chip" id="viewNoFacesBtn">🚫 0-face photos</button>
              <button class="chip" id="peopleRetryZeroBtn">🎯 Retry 0-face (10G)</button>
              <button class="chip ${s.include_videos?"active":""}" id="vidScanBtn">🎬 Videos in scan</button>
            </div>
          </div>
          ${people.length ? `
            <div class="people-grid">
              ${people.map(p => `
                <div class="person-card ${state.selectedPersons.has(p.person_id) ? "selected" : ""}" data-person="${p.person_id}">
                  ${p.is_pinned ? `<div class="pin-badge"><svg class="ico ico-sm" style="width:12px;height:12px;fill:#fff;stroke:#fff" viewBox="0 0 24 24"><path d="m12 2 3.1 6.3 6.9 1-5 4.9 1.2 6.8L12 17.8 5.8 21l1.2-6.8-5-4.9 6.9-1Z"/></svg></div>` : ""}
                  <div class="avatar">${p.cover_face_id ? `<img loading="lazy" src="/face/${p.cover_face_id}" alt="face"/>` : ""}</div>
                  <div class="person-name ${p.name ? "" : "unnamed"}">${esc(p.name || "Add name")}</div>
                  <div class="person-count">${p.photo_count} ${p.photo_count === 1 ? "photo" : "photos"}</div>
                </div>
              `).join("")}
            </div>
          ` : `<div class="empty-card"><p>No face groups yet. Add a folder and click <strong>Scan</strong>.</p></div>`}
        `;
        $("cardScanBtn").onclick = toggleScan;
        $("reclusterBtn").onclick = () => safeAction(async () => { await api("/api/recluster", { method: "POST" }); showSnackbar("Re-clustered people"); render(); });
        $("hideSingleBtn").onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ hide_single: !s.hide_single }) }); await refreshOverview(); render(); };
        $("showHiddenBtn").onclick = () => { state.showHiddenPeople = !state.showHiddenPeople; render(true); };
        root.querySelectorAll("[data-psort]").forEach(el => el.onclick = () => { state.peopleSort = el.dataset.psort; render(true); });
        $("samePhotoReviewBtn").onclick = openSamePhotoReview;
        $("pairReviewBtn").onclick = openPairReview;
        $("reviewSingleBtn").onclick = async () => {
          const rows = await api("/api/people/single-review");
          $("singleReviewGrid").innerHTML = rows.length
            ? rows.map(r => `<div class="sim-card" style="border-color:var(--border)" data-sr="${r.person_id}"><img src="/face/${r.cover_face_id}" alt="face"/></div>`).join("")
            : `<p style="grid-column:1/-1;color:var(--muted);font-size:13px">No 1-photo unnamed faces found.</p>`;
          $("singleReviewGrid").querySelectorAll("[data-sr]").forEach(el => el.onclick = () => {
            $("singleReviewDialog").classList.remove("open");
            saveScrollPosition();
            state.activePersonId = +el.dataset.sr;
            pushNavState();
            render();
          });
          $("singleReviewDialog").classList.add("open");
        };
        $("vidScanBtn").onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ include_videos: !s.include_videos }) }); await refreshOverview(); render(); };
        if ($("viewNoFacesBtn")) $("viewNoFacesBtn").onclick = () => {
          saveScrollPosition();
          state.activeAlbum = null;
          state.filterFav = false;
          state.filterVid = false;
          state.filterPersonIds = [];
          state.filterNoFaces = true;
          state.activePersonId = null;
          state.tab = "pictures";
          pushNavState();
          render();
        };
        if ($("peopleRetryZeroBtn")) $("peopleRetryZeroBtn").onclick = () => safeAction(async () => {
          await api("/api/scan/retry-zero-faces?score_thresh=0.38", { method: "POST" });
          showSnackbar("Started SCRFD-10G (@0.38) retry on 0-face photos!");
          await refreshOverview();
          render(true);
        });
        root.querySelectorAll("[data-strict]").forEach(el => el.onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ strictness: el.dataset.strict }) }); await refreshOverview(); render(); });
        root.querySelectorAll("[data-mode]").forEach(el => el.onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ model_mode: el.dataset.mode }) }); await refreshOverview(); render(); });
        root.querySelectorAll("[data-rec]").forEach(el => el.onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ recognizer_profile: el.dataset.rec }) }); await refreshOverview(); render(); });
        $("flipTtaBtn").onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ flip_tta: !s.flip_tta }) }); await refreshOverview(); render(); };
        root.querySelectorAll("[data-person]").forEach(el => {
          const pid = +el.dataset.person;
          el.onclick = e => {
            if (e.shiftKey || state.selectedPersons.size > 0) {
              state.selectedPersons.has(pid) ? state.selectedPersons.delete(pid) : state.selectedPersons.add(pid);
              render(true);
            } else {
              saveScrollPosition();
              state.activePersonId = pid;
              pushNavState();
              render();
            }
          };
          el.oncontextmenu = e => {
            e.preventDefault();
            state.selectedPersons.has(pid) ? state.selectedPersons.delete(pid) : state.selectedPersons.add(pid);
            render(true);
          };
        });
        requestAnimationFrame(() => { root.scrollTop = savedBeforeRender; });
      }

      else if (state.tab === "albums") {
        let data;
        try {
          data = await api("/api/albums");
        } catch (err) {
          if (mySeq === state.renderSeq) showTabError(root, "Could not load albums", err.message);
          return;
        }
        if (mySeq !== state.renderSeq) return;
        $("badge-albums").textContent = data.albums.length;
        root.innerHTML = `
          <div class="page-header"><div><div class="page-title">Albums</div><div class="page-sub">${data.albums.length} folders indexed in-place</div></div></div>
          <div class="smart-row">
            <div class="smart-tile" id="smartFav"><div class="smart-ico" style="color:var(--heart)"><svg class="ico ico-lg" style="fill:currentColor" viewBox="0 0 24 24"><path d="M20.8 4.6a5.5 5.5 0 0 0-7.8 0L12 5.7l-1-1.1a5.5 5.5 0 0 0-7.8 7.8l1 1.1L12 21.3l7.8-7.8 1-1.1a5.5 5.5 0 0 0 0-7.8Z"/></svg></div><div><strong>Favorites</strong><div class="person-count">${data.favorites_count} items</div></div></div>
            <div class="smart-tile" id="smartVid"><div class="smart-ico" style="color:var(--accent)"><svg class="ico ico-lg" viewBox="0 0 24 24"><rect x="2" y="5" width="20" height="14" rx="2.5"/><path d="m10 9 5 3-5 3V9Z"/></svg></div><div><strong>Videos</strong><div class="person-count">${data.videos_count} clips</div></div></div>
            <div class="smart-tile" id="smartClean"><div class="smart-ico" style="color:var(--amber)"><svg class="ico ico-lg" viewBox="0 0 24 24"><path d="m12 3-1.9 5.8L4 10.7l6.1 1.9L12 18.5l1.9-5.9L20 10.7l-6.1-1.9Z"/></svg></div><div><strong>Smart Cleanup</strong><div class="person-count">Near duplicates</div></div></div>
            <div class="smart-tile" id="smartNoFaces"><div class="smart-ico" style="color:var(--muted)"><svg class="ico ico-lg" viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="m4.9 4.9 14.2 14.2"/></svg></div><div><strong>No Faces</strong><div class="person-count">${data.no_faces_count ?? 0} photos</div></div></div>
          </div>
          <div class="albums-grid">
            ${data.albums.map(a => `
              <div class="album-card" data-album="${esc(a.album_name)}">
                <div class="album-cover"><img loading="lazy" src="/thumb/${a.cover_id}" alt="${esc(a.album_name)}"/></div>
                <div class="album-info"><strong>${esc(a.album_name)}</strong><div class="person-count">${a.item_count} items</div></div>
              </div>
            `).join("")}
          </div>
        `;
        $("smartFav").onclick = () => { saveScrollPosition(); state.filterFav = true; state.filterVid = false; state.filterNoFaces = false; state.filterPersonIds = []; state.activeAlbum = null; state.tab = "pictures"; pushNavState(); render(); };
        $("smartVid").onclick = () => { saveScrollPosition(); state.filterVid = true; state.filterFav = false; state.filterNoFaces = false; state.filterPersonIds = []; state.activeAlbum = null; state.tab = "pictures"; pushNavState(); render(); };
        $("smartClean").onclick = () => { saveScrollPosition(); state.tab = "cleanup"; pushNavState(); render(); };
        $("smartNoFaces").onclick = () => { saveScrollPosition(); state.filterNoFaces = true; state.filterFav = false; state.filterVid = false; state.filterPersonIds = []; state.activeAlbum = null; state.tab = "pictures"; pushNavState(); render(); };
        root.querySelectorAll("[data-album]").forEach(el => el.onclick = () => { saveScrollPosition(); state.activeAlbum = el.dataset.album; state.filterFav = false; state.filterVid = false; state.filterNoFaces = false; state.filterPersonIds = []; state.tab = "pictures"; pushNavState(); render(); });
        requestAnimationFrame(() => { root.scrollTop = savedBeforeRender; });
      }

      else if (state.tab === "cleanup") {
        let data;
        try {
          data = await api("/api/cleanup", { timeoutMs: 45000 });
        } catch (err) {
          if (mySeq === state.renderSeq) showTabError(root, "Smart Cleanup unavailable right now", err.message);
          return;
        }
        if (mySeq !== state.renderSeq) return;
        root.innerHTML = `
          <div class="page-header"><div><div class="page-title">Smart Cleanup</div><div class="page-sub">${data.groups.length} near-duplicate groups verified by dHash + visual color check • Moves safely to Windows Recycle Bin</div></div></div>
          ${data.groups.length ? data.groups.map((g, i) => `
            <div class="dup-group">
              <div style="display:flex;justify-content:space-between;align-items:center;gap:12px">
                <div><strong>Group #${i + 1}</strong> <span style="color:var(--muted);font-size:12px">• ${g.items.length} similar photos</span></div>
                ${g.items.length > 1 ? `<button class="btn btn-sm btn-danger" data-trash-group="${g.items.filter(it => it.media_id !== g.recommended_keep_id).map(it => it.media_id).join(",")}">Trash ${g.items.length - 1} duplicate${g.items.length > 2 ? "s" : ""}</button>` : ""}
              </div>
              <div class="dup-row">
                ${g.items.map(it => {
                  const keep = it.media_id === g.recommended_keep_id;
                  return `<div class="dup-item ${keep ? "keep" : ""}">
                    <img loading="lazy" src="/thumb/${it.media_id}" alt="${esc(it.file_name)}"/>
                    <div class="dup-meta"><span style="color:${keep ? "var(--green)" : "var(--amber)"};font-weight:700">${keep ? "✓ Sharpest" : "Duplicate"}</span><span>${(it.sharpness || 0).toFixed(0)}</span></div>
                    ${keep ? "" : `<div style="padding:0 10px 8px"><button class="btn btn-sm btn-danger" style="width:100%;justify-content:center" data-trash-id="${it.media_id}">Recycle Bin</button></div>`}
                  </div>`;
                }).join("")}
              </div>
            </div>
          `).join("") : `<div class="empty-card"><p>No duplicate groups found yet. Scan some photo folders first!</p></div>`}
        `;
        const trashIds = async ids => {
          if (!ids.length) return;
          if (!confirm(`Move ${ids.length} file${ids.length === 1 ? "" : "s"} to the Windows Recycle Bin?\n\nYou can restore them from the Recycle Bin anytime.`)) return;
          try {
            const res = await api("/api/media/trash", { method: "POST", body: JSON.stringify({ media_ids: ids }) });
            showSnackbar(res.errors && res.errors.length ? `Moved ${res.trashed}; ${res.errors.length} failed` : `Moved ${res.trashed} file(s) to Recycle Bin`);
            await refreshOverview();
            render(true);
          } catch (err) {
            showSnackbar(`Error: ${err.message}`);
          }
        };
        root.querySelectorAll("[data-trash-id]").forEach(btn => btn.onclick = () => trashIds([+btn.dataset.trashId]));
        root.querySelectorAll("[data-trash-group]").forEach(btn => btn.onclick = () => trashIds(btn.dataset.trashGroup.split(",").map(Number).filter(Boolean)));
      }

      else if (state.tab === "settings") {
        root.innerHTML = `
          <div class="page-header"><div><div class="page-title">Folders & Engine</div><div class="page-sub">Strict 127.0.0.1 offline server • Models shared with Android project</div></div></div>
          <div class="settings-grid">
            <div class="panel">
              <h3>Indexed Folders (${state.overview.folders.length})</h3>
              ${state.overview.folders.map(f => `
                <div class="folder-item">
                  <span class="folder-path">${esc(f.path)}</span>
                  <button class="btn btn-sm btn-danger" data-rm-folder="${f.folder_id}">Remove</button>
                </div>
              `).join("") || `<p style="font-size:13px;color:var(--muted)">No folders added yet.</p>`}
              <div style="display:flex;gap:8px;flex-wrap:wrap">
                <button class="btn btn-primary" id="settingsAddBtn">+ Add Folder</button>
                <button class="btn" id="refreshFoldersBtn">↻ Refresh Files</button>
                <button class="btn" id="backfillExifBtn">📅 Fix EXIF Dates</button>
                <button class="btn btn-danger" id="rescanAllBtn">Full Rescan</button>
              </div>
            </div>
            <div class="panel">
              <h3>ONNX Models</h3>
              <div class="folder-item"><span class="folder-path">${esc(state.overview.models_dir)}</span></div>
              <div class="setting-row">
                <div><strong>Include videos in face scan</strong><div class="person-count">Samples up to 6 keyframes/video with timestamps</div></div>
                <button class="switch ${s.include_videos ? "on" : ""}" id="swVid"></button>
              </div>
              <div class="setting-row">
                <div><strong>Skip clutter in face scan</strong><div class="person-count">Screenshots, receipts, WhatsApp images (default OFF)</div></div>
                <button class="switch ${s.skip_clutter ? "on" : ""}" id="swClut"></button>
              </div>
              <div style="display:flex;gap:8px;flex-wrap:wrap">
                <button class="btn" id="exportCurationBtn">⬇ Export Backup</button>
                <button class="btn" id="importCurationBtn">⬆ Import Backup</button>
                <input type="file" id="importCurationInput" accept="application/json" style="display:none" />
              </div>
            </div>
          </div>
        `;
        $("exportCurationBtn").onclick = async () => {
          const data = await api("/api/curation/export");
          const blob = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
          const url = URL.createObjectURL(blob);
          const a = document.createElement("a");
          a.href = url;
          a.download = `dj_gallery_backup_${new Date().toISOString().slice(0,10)}.json`;
          a.click();
          URL.revokeObjectURL(url);
          showSnackbar(`Exported ${data.persons.length} named people & ${data.labels.length} labels`);
        };
        $("importCurationBtn").onclick = () => $("importCurationInput").click();
        $("importCurationInput").onchange = async e => {
          const file = e.target.files && e.target.files[0];
          if (!file) return;
          try {
            const parsed = JSON.parse(await file.text());
            const res = await api("/api/curation/import", { method: "POST", body: JSON.stringify(parsed) });
            showSnackbar(`Restored ${res.restored_persons} people & ${res.restored_labels} face labels`);
            await refreshOverview(); render();
          } catch (err) {
            showSnackbar(`Import failed: ${err.message}`);
          }
          e.target.value = "";
        };
        $("settingsAddBtn").onclick = addFolderInteractive;
        $("refreshFoldersBtn").onclick = async () => { const r = await api("/api/folders/refresh", { method: "POST" }); showSnackbar(`Found ${r.added_items} new items`); await refreshOverview(); render(); };
        if ($("backfillExifBtn")) $("backfillExifBtn").onclick = () => safeAction(async () => {
          $("backfillExifBtn").textContent = "Reading EXIF...";
          $("backfillExifBtn").disabled = true;
          try {
            const r = await api("/api/media/backfill-exif", { method: "POST", timeoutMs: 120000 });
            showSnackbar(`Updated ${r.updated} photo dates from EXIF (checked ${r.checked})`);
          } finally {
            $("backfillExifBtn").textContent = "📅 Fix EXIF Dates";
            $("backfillExifBtn").disabled = false;
          }
        });
        $("rescanAllBtn").onclick = () => safeAction(async () => { await api("/api/scan/rescan", { method: "POST" }); showSnackbar("Full rescan started"); state.tab = "people"; await refreshOverview(); render(); });
        $("swVid").onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ include_videos: !s.include_videos }) }); await refreshOverview(); render(); };
        $("swClut").onclick = async () => { await api("/api/settings", { method: "POST", body: JSON.stringify({ skip_clutter: !s.skip_clutter }) }); await refreshOverview(); render(); };
        root.querySelectorAll("[data-rm-folder]").forEach(btn => btn.onclick = async () => {
          await api(`/api/folders/${btn.dataset.rmFolder}`, { method: "DELETE" });
          showSnackbar("Removed folder from index (files untouched on disk)");
          await refreshOverview(); render();
        });
      }

      else if (state.tab === "vectorlab") {
        if (!window.DJVectorLab || typeof window.DJVectorLab.render !== "function") {
          showTabError(root, "Face Universe script failed to load", "Press Ctrl+Shift+R to hard refresh the browser.");
          return;
        }
        try {
          await window.DJVectorLab.render(root, mySeq, () => mySeq === state.renderSeq, {
            api,
            esc,
            showSnackbar,
            safeAction,
            refreshOverview,
            getOverview: () => state.overview,
            renderApp: () => render(),
            openPerson: pid => {
              saveScrollPosition();
              state.activePersonId = pid;
              state.tab = "people";
              pushNavState();
              render();
            },
            openMediaById: f => {
              const dateLabel = f.date_taken_ms ? new Date(f.date_taken_ms).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : "";
              openViewer([{ media_id: f.media_id, file_name: f.file_name || "", date_label: dateLabel, album_name: "", path: "", is_video: f.is_video ? 1 : 0 }], f.media_id);
            },
          });
        } catch (err) {
          console.error("Face Universe render error:", err);
          if (mySeq === state.renderSeq) {
            showTabError(root, "Face Universe error", (err && err.message) ? err.message : String(err));
          }
        }
      }

      else if (state.tab === "photouniverse") {
        if (!window.DJPhotoUniverse || typeof window.DJPhotoUniverse.render !== "function") {
          showTabError(root, "Photo Universe script failed to load", "Press Ctrl+Shift+R to hard refresh the browser.");
          return;
        }
        try {
          await window.DJPhotoUniverse.render(root, mySeq, () => mySeq === state.renderSeq, {
            api,
            esc,
            showSnackbar,
            safeAction,
            renderApp: () => render(),
            openPerson: pid => {
              saveScrollPosition();
              state.activePersonId = pid;
              state.tab = "people";
              pushNavState();
              render();
            },
            openMediaById: f => {
              const dateLabel = f.date_taken_ms ? new Date(f.date_taken_ms).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : "";
              openViewer([{ media_id: f.media_id, file_name: f.file_name || "", date_label: dateLabel, album_name: f.album_name || "", path: "", is_video: f.is_video ? 1 : 0 }], f.media_id);
            },
          });
        } catch (err) {
          console.error("Photo Universe render error:", err);
          if (mySeq === state.renderSeq) {
            showTabError(root, "Photo Universe error", (err && err.message) ? err.message : String(err));
          }
        }
      }
    }

    function openSimilarDialog(personId, name, cands) {
      state.similarPayload = { personId, selected: new Set(cands.map(c => c.face_id)) };
      $("similarText").textContent = `These ${cands.length} photos in "${name}" look similar to the rejected face. Remove them too?`;
      $("similarGrid").innerHTML = cands.map(c => `
        <div class="sim-card" data-sim="${c.face_id}">
          <img src="/face/${c.face_id}" alt="similar"/>
          <span class="sim-pct">${Math.round(c.similarity * 100)}%</span>
        </div>
      `).join("");
      $("similarGrid").querySelectorAll("[data-sim]").forEach(el => {
        el.onclick = () => {
          const fid = +el.dataset.sim;
          if (state.similarPayload.selected.has(fid)) {
            state.similarPayload.selected.delete(fid);
            el.style.opacity = "0.4";
          } else {
            state.similarPayload.selected.add(fid);
            el.style.opacity = "1";
          }
        };
      });
      $("similarDialog").classList.add("open");
    }

    let scanPickerState = { recognizer_profile: "fast_mbf", model_mode: "extreme", flip_tta: true, include_videos: false };

    function renderScanPicker() {
      $("pickFastCheck").textContent = scanPickerState.recognizer_profile === "fast_mbf" ? "✓" : "";
      $("pickExtremeCheck").textContent = scanPickerState.recognizer_profile === "extreme_adaface" ? "✓" : "";
      $("pickFastBtn").style.borderColor = scanPickerState.recognizer_profile === "fast_mbf" ? "var(--accent)" : "var(--border)";
      $("pickExtremeBtn").style.borderColor = scanPickerState.recognizer_profile === "extreme_adaface" ? "var(--accent)" : "var(--border)";
      $("pickDet10g").classList.toggle("active", scanPickerState.model_mode === "extreme");
      $("pickDet25g").classList.toggle("active", scanPickerState.model_mode === "balanced");
      $("pickFlipTta").classList.toggle("active", scanPickerState.flip_tta);
      $("pickIncludeVideos").classList.toggle("active", scanPickerState.include_videos);
    }

    async function toggleScan() {
      await refreshOverview();
      if (state.overview.scan.running) {
        await api("/api/scan/pause", { method: "POST" });
        showSnackbar("Pausing scan...");
        await refreshOverview();
        render();
        return;
      }
      const s = state.overview.settings;
      scanPickerState = {
        recognizer_profile: s.recognizer_profile || "fast_mbf",
        model_mode: s.model_mode || "extreme",
        flip_tta: Boolean(s.flip_tta),
        include_videos: Boolean(s.include_videos),
      };
      renderScanPicker();
      $("scanPickerDialog").classList.add("open");
    }

    $("pickFastBtn").onclick = () => { scanPickerState.recognizer_profile = "fast_mbf"; renderScanPicker(); };
    $("pickExtremeBtn").onclick = () => { scanPickerState.recognizer_profile = "extreme_adaface"; renderScanPicker(); };
    $("pickDet10g").onclick = () => { scanPickerState.model_mode = "extreme"; renderScanPicker(); };
    $("pickDet25g").onclick = () => { scanPickerState.model_mode = "balanced"; renderScanPicker(); };
    $("pickFlipTta").onclick = () => { scanPickerState.flip_tta = !scanPickerState.flip_tta; renderScanPicker(); };
    $("pickIncludeVideos").onclick = () => { scanPickerState.include_videos = !scanPickerState.include_videos; renderScanPicker(); };
    $("cancelScanPickerBtn").onclick = () => $("scanPickerDialog").classList.remove("open");
    $("confirmScanPickerBtn").onclick = () => safeAction(async () => {
      $("scanPickerDialog").classList.remove("open");
      const res = await api("/api/scan/start", { method: "POST", body: JSON.stringify(scanPickerState) });
      await refreshOverview();
      const prog = state.overview.progress || {};
      const scan = state.overview.scan || {};
      if (!scan.running && (prog.pending || 0) === 0 && !res.started) {
        showSnackbar("All items already scanned! Use Settings → Full Rescan or switch recognizer model.");
      } else {
        showSnackbar(`Started ${scanPickerState.recognizer_profile === "fast_mbf" ? "Fast (w600k_mbf)" : "Extreme (AdaFace IR-101)"} scan`);
      }
      state.tab = "people";
      render();
      setTimeout(async () => {
        try {
          await refreshOverview();
          if (state.tab === "people" && !state.activePersonId) updateLiveScanUI();
        } catch {}
      }, 600);
    });

    function applyViewerTransform() {
      const inner = $("viewerInner");
      if (!inner) return;
      inner.style.transform = `translate(${state.viewerPanX}px, ${state.viewerPanY}px) scale(${state.viewerZoom})`;
    }

    function resetViewerTransform() {
      state.viewerZoom = 1;
      state.viewerPanX = 0;
      state.viewerPanY = 0;
      applyViewerTransform();
    }

    async function openViewer(list, id) {
      state.viewerList = list;
      state.viewerIdx = Math.max(0, list.findIndex(m => m.media_id === id));
      resetViewerTransform();
      await renderViewer();
      $("viewerModal").classList.add("open");
      pushNavState();
    }

    function closeViewer() {
      const v = $("viewerVideo");
      if (v) {
        try { v.pause(); v.removeAttribute("src"); v.load(); } catch {}
      }
      $("viewerModal").classList.remove("open");
    }

    async function renderViewer() {
      const m = state.viewerList[state.viewerIdx];
      if (!m) return;
      const myViewerSeq = ++state.viewerSeq;
      resetViewerTransform();
      let loadedFaces = [];
      try {
        loadedFaces = await api(`/api/media/${m.media_id}/faces`);
      } catch (err) {
        showSnackbar(`Could not load face boxes: ${err.message}`);
      }
      if (myViewerSeq !== state.viewerSeq) return;
      state.viewerFaces = loadedFaces;
      $("viewerTitle").textContent = m.file_name;
      $("viewerSub").textContent = `${state.viewerIdx + 1} / ${state.viewerList.length} • ${m.date_label}`;
      $("viewerFavBtn").textContent = m.is_favorite ? "♥ Favorited" : "♡ Favorite";
      $("toggleFacesBtn").textContent = state.showFaceBoxes ? "Hide Face Boxes" : "Show Face Boxes";

      const mediaTag = m.is_video
        ? `<video id="viewerVideo" controls src="/file/${m.media_id}"></video>`
        : `<img draggable="false" src="/file/${m.media_id}" alt="${esc(m.file_name)}"/>`;
      const boxes = !m.is_video && state.showFaceBoxes
        ? state.viewerFaces.map(f => `
            <div class="face-box" style="left:${f.left_norm*100}%;top:${f.top_norm*100}%;width:${(f.right_norm-f.left_norm)*100}%;height:${(f.bottom_norm-f.top_norm)*100}%;border-color:${f.assignment_source?"#22c55e":"#f59e0b"}" data-face-idx="${f.face_id}">
              <div class="face-box-label">${f.assignment_source ? "✓" : "•"} ${esc(f.person_name || "Unnamed")}</div>
            </div>
          `).join("")
        : "";
      $("viewerInner").innerHTML = mediaTag + boxes;
      $("viewerInner").querySelectorAll("[data-face-idx]").forEach(el => {
        el.onclick = e => {
          e.stopPropagation();
          const fid = +el.dataset.faceIdx;
          const f = state.viewerFaces.find(x => x.face_id === fid);
          if (!f) return;
          state.activeFaceAction = f;
          $("faceActionTitle").textContent = f.person_name || "Unnamed Face";
          $("faceActionDialog").classList.add("open");
        };
      });

      const tsBlock = m.is_video && state.viewerFaces.length
        ? `<div><div style="font-size:12px;color:#9aa3b2;margin-bottom:6px">Detected faces (click to seek)</div><div style="display:flex;gap:6px;flex-wrap:wrap">
            ${state.viewerFaces.map(f => `<button class="seek-chip" data-seek="${(f.video_timestamp_ms||0)/1000}">⏱ ${fmtDuration(f.video_timestamp_ms||0)} • ${esc(f.person_name || "Unnamed")}</button>`).join("")}
          </div></div>` : "";
      $("viewerSide").innerHTML = `
        <h3>Details</h3>
        <div style="font-size:12.5px;color:#9aa3b2">Album: <span style="color:#fff">${esc(m.album_name)}</span></div>
        <div style="font-size:12.5px;color:#9aa3b2">Faces: <span style="color:#fff">${state.viewerFaces.length}</span></div>
        <div style="font-size:11px;color:#9aa3b2;word-break:break-all;background:#1b1b22;padding:10px;border-radius:10px;font-family:ui-monospace,Consolas,monospace">${esc(m.path || "")}</div>
        ${tsBlock}
        <div style="margin-top:auto;font-size:11.5px;color:#9aa3b2;line-height:1.5">Wheel / Double-click: Zoom<br>F: Favorite • R: Explorer<br>Space: Play/Pause • ←/→: Swipe</div>
      `;
      $("viewerSide").querySelectorAll("[data-seek]").forEach(btn => {
        btn.onclick = () => {
          const v = $("viewerVideo");
          if (v) { v.currentTime = +btn.dataset.seek; v.play(); }
        };
      });
    }

    // Events
    document.querySelectorAll(".nav-item").forEach(el => el.onclick = () => {
      saveScrollPosition();
      state.tab = el.dataset.tab;
      state.activePersonId = null;
      state.activeAlbum = null;
      state.filterFav = false;
      state.filterVid = false;
      state.filterNoFaces = false;
      state.filterPersonIds = [];
      state.selectedPersons.clear();
      state.personSelectMode = false;
      state.selectedPersonFaces.clear();
      pushNavState();
      render();
    });
    $("globalSearch").oninput = e => {
      state.search = e.target.value;
      clearTimeout(state.searchDebounce);
      if (state.tab === "pictures" || (state.tab === "people" && !state.activePersonId)) {
        state.searchDebounce = setTimeout(() => render(), 250);
      }
    };
    $("addFolderTopBtn").onclick = addFolderInteractive;
    $("topScanBtn").onclick = toggleScan;
    $("themeToggle").onclick = async () => {
      const next = state.overview?.settings.theme === "dark" ? "light" : "dark";
      await api("/api/settings", { method: "POST", body: JSON.stringify({ theme: next }) });
      await refreshOverview();
    };
    $("closeViewerBtn").onclick = () => {
      closeViewer();
      pushNavState();
    };
    $("toggleFacesBtn").onclick = () => { state.showFaceBoxes = !state.showFaceBoxes; renderViewer(); };
    $("viewerFavBtn").onclick = async () => {
      const m = state.viewerList[state.viewerIdx]; if (!m) return;
      const res = await api(`/api/media/${m.media_id}/favorite`, { method: "POST" });
      m.is_favorite = res.is_favorite; renderViewer();
    };
    $("viewerPrev").onclick = () => { if (state.viewerIdx > 0) { state.viewerIdx--; renderViewer(); } };
    $("viewerNext").onclick = () => { if (state.viewerIdx < state.viewerList.length - 1) { state.viewerIdx++; renderViewer(); } };
    $("dismissSimilarBtn").onclick = () => $("similarDialog").classList.remove("open");
    $("confirmSimilarBtn").onclick = () => safeAction(async () => {
      $("similarDialog").classList.remove("open");
      const pl = state.similarPayload; if (!pl || !pl.selected.size) return;
      await api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: [...pl.selected], person_id: pl.personId, suggest_similar: false }) });
      showSnackbar(`Removed ${pl.selected.size} similar wrong faces`);
      await refreshOverview(); render();
    });
    $("cancelMergeBtn").onclick = () => { state.selectedPersons.clear(); render(true); };
    $("showTogetherBtn").onclick = () => {
      const ids = [...state.selectedPersons];
      if (ids.length < 2) return;
      saveScrollPosition();
      state.selectedPersons.clear();
      state.filterPersonIds = ids;
      state.activeAlbum = null;
      state.filterFav = false;
      state.filterVid = false;
      state.filterNoFaces = false;
      state.activePersonId = null;
      state.tab = "pictures";
      pushNavState();
      render();
    };
    $("doMergeBtn").onclick = () => {
      const ids = [...state.selectedPersons];
      const chosen = ids.map(id => state.lastPeopleList.find(p => p.person_id === id) || state.selectedPersonCache.get(id)).filter(Boolean);
      const defaultTarget = chosen.find(p => p.name) || chosen[0];
      state.mergeTargetId = defaultTarget ? defaultTarget.person_id : ids[0];
      const renderMergeChoices = () => {
        $("mergeTargetList").innerHTML = chosen.map(p => {
          const active = p.person_id === state.mergeTargetId;
          return `<button class="btn" data-mtarget="${p.person_id}" style="justify-content:space-between;border-color:${active ? "var(--accent)" : "var(--border)"}">
            <span style="display:flex;align-items:center;gap:10px">
              ${p.cover_face_id ? `<img src="/face/${p.cover_face_id}" style="width:34px;height:34px;border-radius:50%;object-fit:cover"/>` : ""}
              <strong>${esc(p.name || "Unnamed")}</strong> <small style="color:var(--muted)">(${p.photo_count} items)</small>
            </span>
            <span>${active ? "✓ Keep" : ""}</span>
          </button>`;
        }).join("");
        $("mergeTargetList").querySelectorAll("[data-mtarget]").forEach(el => {
          el.onclick = () => { state.mergeTargetId = +el.dataset.mtarget; renderMergeChoices(); };
        });
      };
      renderMergeChoices();
      $("mergeTargetDialog").classList.add("open");
    };
    $("cancelMergeTargetBtn").onclick = () => $("mergeTargetDialog").classList.remove("open");
    $("confirmMergeTargetBtn").onclick = () => safeAction(async () => {
      $("mergeTargetDialog").classList.remove("open");
      const ids = [...state.selectedPersons];
      const targetId = state.mergeTargetId ?? ids[0];
      const targetPerson = state.lastPeopleList.find(p => p.person_id === targetId) || state.selectedPersonCache.get(targetId);
      const sources = ids.filter(id => id !== targetId);
      const res = await api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: sources, target_id: targetId }) });
      state.selectedPersons.clear();
      const tName = targetPerson?.name || "selected person";
      showSnackbar(`Merged ${res.merged_count} into "${tName}"${res.auto_pulled_count ? ` (+${res.auto_pulled_count} auto-pulled)` : ""}`);
      await refreshOverview(); render(true);
    });

    window.addEventListener("popstate", e => {
      const snap = e.state;
      if (!snap) return;
      state.isPoppingHistory = true;
      try {
        if (snap.viewerOpen) {
          $("viewerModal").classList.add("open");
        } else {
          closeViewer();
        }
        state.tab = snap.tab || "pictures";
        state.activePersonId = snap.activePersonId ?? null;
        state.activeAlbum = snap.activeAlbum ?? null;
        state.filterFav = Boolean(snap.filterFav);
        state.filterVid = Boolean(snap.filterVid);
        state.filterNoFaces = Boolean(snap.filterNoFaces);
        state.filterPersonIds = Array.isArray(snap.filterPersonIds) ? snap.filterPersonIds : [];
        render();
      } finally {
        state.isPoppingHistory = false;
      }
    });
    $("revealBtn").onclick = async () => {
      const m = state.viewerList[state.viewerIdx]; if (!m) return;
      try {
        await api(`/api/media/${m.media_id}/reveal`, { method: "POST" });
        showSnackbar("Opened in Windows Explorer");
      } catch (e) { showSnackbar(`Error: ${e.message}`); }
    };
    $("faCloseBtn").onclick = () => $("faceActionDialog").classList.remove("open");
    $("faOpenPersonBtn").onclick = () => {
      const f = state.activeFaceAction; $("faceActionDialog").classList.remove("open");
      if (!f || !f.person_id) return;
      closeViewer();
      saveScrollPosition();
      state.personSelectMode = false;
      state.selectedPersonFaces.clear();
      state.activePersonId = f.person_id;
      state.tab = "people";
      pushNavState();
      render();
    };
    $("faSetCoverBtn").onclick = async () => {
      const f = state.activeFaceAction; $("faceActionDialog").classList.remove("open");
      if (!f || !f.person_id) return;
      await api(`/api/people/${f.person_id}/cover`, { method: "POST", body: JSON.stringify({ face_id: f.face_id }) });
      showSnackbar("Updated cover photo");
    };
    $("faReassignBtn").onclick = () => safeAction(async () => {
      const f = state.activeFaceAction; $("faceActionDialog").classList.remove("open");
      if (!f) return;
      const nm = prompt("Move face to new person name (leave blank for Unnamed):");
      if (nm === null) return;
      await api("/api/faces/reassign", { method: "POST", body: JSON.stringify({ face_id: f.face_id, previous_person_id: f.person_id, new_name: nm }) });
      showSnackbar(`Moved face to "${nm.trim() || "Unnamed"}"`);
      await refreshOverview(); await renderViewer();
    });
    $("faSplitBtn").onclick = () => safeAction(async () => {
      const f = state.activeFaceAction; $("faceActionDialog").classList.remove("open");
      if (!f) return;
      const nm = prompt("Split face into new person name (leave blank for Unnamed):");
      if (nm === null) return;
      await api("/api/faces/split", { method: "POST", body: JSON.stringify({ face_ids: [f.face_id], old_person_id: f.person_id, new_name: nm }) });
      showSnackbar(`Split face into "${nm.trim() || "Unnamed"}"`);
      await refreshOverview(); await renderViewer();
    });
    $("faRejectBtn").onclick = () => safeAction(async () => {
      const f = state.activeFaceAction; $("faceActionDialog").classList.remove("open");
      if (!f || !f.person_id) return;
      const res = await api("/api/faces/reject", { method: "POST", body: JSON.stringify({ face_ids: [f.face_id], person_id: f.person_id, suggest_similar: true }) });
      showSnackbar("Removed & blocked from this person", () => safeAction(async () => {
        await api("/api/faces/undo", { method: "POST", body: JSON.stringify({ snapshot: res.undo_snapshot }) });
        await renderViewer();
      }));
      await refreshOverview(); await renderViewer();
    });
    $("faIgnoreBtn").onclick = () => safeAction(async () => {
      const f = state.activeFaceAction; $("faceActionDialog").classList.remove("open");
      if (!f) return;
      await api("/api/faces/ignore", { method: "POST", body: JSON.stringify({ face_ids: [f.face_id] }) });
      showSnackbar("Ignored face box");
      await refreshOverview(); await renderViewer();
    });
    $("closeSingleReviewBtn").onclick = () => $("singleReviewDialog").classList.remove("open");
    $("closeSamePhotoBtn").onclick = () => $("samePhotoDialog").classList.remove("open");
    $("closePairReviewBtn").onclick = () => $("pairReviewDialog").classList.remove("open");

    async function openSamePhotoReview() {
      const items = await api("/api/people/same-photo-review");
      $("samePhotoSub").textContent = items.length
        ? `${items.length} still photo(s) have 2+ faces grouped as the same person (lowest similarity first).`
        : "No same-photo duplicate people found!";
      const listEl = $("samePhotoList");
      listEl.innerHTML = items.map((it, idx) => `
        <div class="folder-item" style="flex-direction:column;align-items:stretch;gap:8px;padding:12px">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap">
            <div>
              <strong>${esc(it.person_name)}</strong>
              <span style="font-size:12px;color:var(--muted)"> • ${esc(it.file_name)}</span>
            </div>
            <span class="chip" style="pointer-events:none;background:${it.likely_collage ? "rgba(34,197,94,.2)" : "rgba(239,68,68,.2)"};color:${it.likely_collage ? "var(--green)" : "#f87171"}">
              ${Math.round(it.min_similarity * 100)}% • ${it.likely_collage ? "Collage/Mirror likely" : "Likely wrong merge"}
            </span>
          </div>
          <div style="display:flex;align-items:center;gap:10px;flex-wrap:wrap">
            <img src="/thumb/${it.media_id}" style="height:86px;border-radius:10px;object-fit:cover;cursor:pointer" data-sp-open="${it.media_id}" alt="photo"/>
            ${it.faces.map(f => `<img src="/face/${f.face_id}" style="width:64px;height:64px;border-radius:50%;object-fit:cover;border:2px solid var(--border)" alt="face"/>`).join("")}
            <div style="margin-left:auto;display:flex;gap:6px;flex-wrap:wrap">
              <button class="btn btn-sm" data-sp-confirm="${idx}">✓ Same (Keep)</button>
              <button class="btn btn-sm btn-danger" data-sp-split="${idx}">✕ Split & Block</button>
            </div>
          </div>
        </div>
      `).join("") || `<p style="font-size:13px;color:var(--muted)">Clean! Zero same-photo duplicate people.</p>`;

      listEl.querySelectorAll("[data-sp-open]").forEach(el => {
        el.onclick = () => {
          const mid = +el.dataset.spOpen;
          const it = items.find(x => x.media_id === mid);
          const dateLabel = it && it.date_taken_ms ? new Date(it.date_taken_ms).toLocaleDateString(undefined, { month: "short", day: "numeric", year: "numeric" }) : "";
          $("samePhotoDialog").classList.remove("open");
          openViewer([{ media_id: mid, file_name: it ? it.file_name : "", date_label: dateLabel, album_name: it ? it.person_name : "", path: "", is_video: 0 }], mid);
        };
      });
      listEl.querySelectorAll("[data-sp-confirm]").forEach(btn => {
        btn.onclick = async () => {
          const it = items[+btn.dataset.spConfirm];
          await api("/api/faces/confirm", { method: "POST", body: JSON.stringify({ face_ids: it.faces.map(f => f.face_id) }) });
          showSnackbar("Confirmed as same person (collage/mirror)");
          await openSamePhotoReview();
        };
      });
      listEl.querySelectorAll("[data-sp-split]").forEach(btn => {
        btn.onclick = async () => {
          const it = items[+btn.dataset.spSplit];
          const secondFace = it.faces[1];
          await api("/api/faces/split", { method: "POST", body: JSON.stringify({ face_ids: [secondFace.face_id], old_person_id: it.person_id, new_name: "" }) });
          showSnackbar("Split into separate person & blocked!");
          await refreshOverview();
          await openSamePhotoReview();
        };
      });
      $("samePhotoDialog").classList.add("open");
    }

    let pairReviewQueue = [];
    let pairReviewIdx = 0;
    function renderCurrentPair() {
      const body = $("pairReviewBody");
      if (pairReviewIdx >= pairReviewQueue.length) {
        body.innerHTML = `<p style="font-size:14px;color:var(--muted);padding:16px 0">All done! No more high-impact borderline pairs right now.</p>`;
        return;
      }
      const p = pairReviewQueue[pairReviewIdx];
      $("pairReviewSub").textContent = `Pair ${pairReviewIdx + 1} of ${pairReviewQueue.length} • ${Math.round(p.similarity * 100)}% match`;
      body.innerHTML = `
        <div style="display:flex;justify-content:center;align-items:center;gap:24px;padding:16px 0">
          <div style="text-align:center">
            <img src="/face/${p.cover_face_a}" style="width:104px;height:104px;border-radius:50%;object-fit:cover;border:3px solid var(--accent)"/>
            <div style="font-weight:700;margin-top:6px">${esc(p.name_a)}</div>
            <div style="font-size:12px;color:var(--muted)">${p.count_a} faces</div>
          </div>
          <div style="font-size:22px;color:var(--muted)">?</div>
          <div style="text-align:center">
            <img src="/face/${p.cover_face_b}" style="width:104px;height:104px;border-radius:50%;object-fit:cover;border:3px solid var(--accent)"/>
            <div style="font-weight:700;margin-top:6px">${esc(p.name_b)}</div>
            <div style="font-size:12px;color:var(--muted)">${p.count_b} faces</div>
          </div>
        </div>
        <div style="display:flex;justify-content:center;gap:10px;flex-wrap:wrap">
          <button class="btn btn-primary" id="prYesBtn">✓ Yes, Same (${p.count_a + p.count_b})</button>
          <button class="btn btn-danger" id="prNoBtn">✕ Different</button>
          <button class="btn" id="prSkipBtn">Skip</button>
        </div>
      `;
      $("prYesBtn").onclick = () => safeAction(async () => {
        const res = await api("/api/people/merge", { method: "POST", body: JSON.stringify({ source_ids: [p.person_b], target_id: p.person_a }) });
        showSnackbar(`Merged! (+${res.auto_pulled_count || 0} pulled)`);
        pairReviewIdx++;
        renderCurrentPair();
        await refreshOverview();
      });
      $("prNoBtn").onclick = () => safeAction(async () => {
        await api("/api/people/pair-reject", { method: "POST", body: JSON.stringify({ person_a: p.person_a, person_b: p.person_b }) });
        showSnackbar("Marked as different people");
        pairReviewIdx++;
        renderCurrentPair();
      });
      $("prSkipBtn").onclick = () => {
        pairReviewIdx++;
        renderCurrentPair();
      };
    }

    async function openPairReview() {
      pairReviewQueue = await api("/api/people/pair-review");
      pairReviewIdx = 0;
      renderCurrentPair();
      $("pairReviewDialog").classList.add("open");
    }

    // Viewer mouse wheel zoom + drag pan + double-click toggle
    (() => {
      const inner = $("viewerInner");
      let dragging = false, startX = 0, startY = 0;
      inner.addEventListener("wheel", e => {
        const m = state.viewerList[state.viewerIdx];
        if (!m || m.is_video) return;
        e.preventDefault();
        const delta = e.deltaY < 0 ? 0.35 : -0.35;
        state.viewerZoom = Math.max(1, Math.min(5, +(state.viewerZoom + delta).toFixed(2)));
        if (state.viewerZoom === 1) { state.viewerPanX = 0; state.viewerPanY = 0; }
        applyViewerTransform();
      }, { passive: false });
      inner.addEventListener("dblclick", () => {
        const m = state.viewerList[state.viewerIdx];
        if (!m || m.is_video) return;
        if (state.viewerZoom > 1) resetViewerTransform();
        else { state.viewerZoom = 2.5; applyViewerTransform(); }
      });
      inner.addEventListener("mousedown", e => {
        if (state.viewerZoom <= 1) return;
        dragging = true;
        startX = e.clientX - state.viewerPanX;
        startY = e.clientY - state.viewerPanY;
        inner.classList.add("dragging");
      });
      window.addEventListener("mousemove", e => {
        if (!dragging) return;
        const stage = inner.parentElement;
        const maxPanX = stage ? Math.max(0, (inner.offsetWidth * state.viewerZoom - stage.clientWidth) * 0.5 + 80) : 600;
        const maxPanY = stage ? Math.max(0, (inner.offsetHeight * state.viewerZoom - stage.clientHeight) * 0.5 + 80) : 600;
        state.viewerPanX = Math.max(-maxPanX, Math.min(maxPanX, e.clientX - startX));
        state.viewerPanY = Math.max(-maxPanY, Math.min(maxPanY, e.clientY - startY));
        applyViewerTransform();
      });
      const endDrag = () => {
        dragging = false;
        inner.classList.remove("dragging");
      };
      window.addEventListener("mouseup", endDrag);
      window.addEventListener("blur", endDrag);
    })();

    // Close any dialog by clicking on its backdrop
    document.querySelectorAll(".dialog-backdrop").forEach(bd => {
      bd.addEventListener("click", e => {
        if (e.target === bd) bd.classList.remove("open");
      });
    });

    window.addEventListener("keydown", e => {
      const tag = (document.activeElement && document.activeElement.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      const openDialogs = [...document.querySelectorAll(".dialog-backdrop.open")];
      if (e.key === "Escape" && openDialogs.length) {
        openDialogs[openDialogs.length - 1].classList.remove("open");
        return;
      }
      if (openDialogs.length) return;
      if (!$("viewerModal").classList.contains("open")) return;
      if (e.key === "Escape") { closeViewer(); pushNavState(); }
      if (e.key === "ArrowLeft" && state.viewerIdx > 0) { state.viewerIdx--; renderViewer(); }
      if (e.key === "ArrowRight" && state.viewerIdx < state.viewerList.length - 1) { state.viewerIdx++; renderViewer(); }
      if (e.key.toLowerCase() === "f") $("viewerFavBtn").click();
      if (e.key.toLowerCase() === "r") $("revealBtn").click();
      if (e.key === " ") {
        const v = $("viewerVideo");
        if (v) { e.preventDefault(); v.paused ? v.play() : v.pause(); }
      }
    });

    // Non-overlapping live polling (fast while scanning, relaxed when idle, paused when tab hidden)
    let pollingOverview = false;
    async function pollScanLoop() {
      let nextDelay = 15000;
      if (!document.hidden && !pollingOverview) {
        pollingOverview = true;
        try {
          const wasRunning = state.overview?.scan?.running;
          await refreshOverview();
          if (state.overview.scan.running) {
            updateLiveScanUI();
            nextDelay = 2500;
          } else if (wasRunning) {
            render(true);
            nextDelay = 5000;
          }
        } catch {
          nextDelay = 8000;
        } finally {
          pollingOverview = false;
        }
      } else if (document.hidden) {
        nextDelay = 5000;
      }
      setTimeout(pollScanLoop, nextDelay);
    }
    setTimeout(pollScanLoop, 2500);

    // Sideways laptop rotate mode: "0" -> "-90" (head left) -> "90" (head right) -> "0"
    let rotateMode = localStorage.getItem("dj_rotate_mode") || "0";
    function applyRotateMode(mode) {
      rotateMode = (mode === "-90" || mode === "90") ? mode : "0";
      document.documentElement.classList.toggle("rotate-ccw", rotateMode === "-90");
      document.documentElement.classList.toggle("rotate-cw", rotateMode === "90");
      document.body.classList.toggle("rotate-ccw", rotateMode === "-90");
      document.body.classList.toggle("rotate-cw", rotateMode === "90");
      const label = rotateMode === "-90" ? "↺ -90°" : rotateMode === "90" ? "↻ +90°" : "↻ 0°";
      const topBtn = $("rotateModeBtn");
      const vBtn = $("viewerRotateBtn");
      if (topBtn) {
        topBtn.textContent = label;
        topBtn.classList.toggle("rotate-active", rotateMode !== "0");
      }
      if (vBtn) vBtn.textContent = label;
    }
    function cycleRotateMode() {
      const next = rotateMode === "0" ? "-90" : rotateMode === "-90" ? "90" : "0";
      localStorage.setItem("dj_rotate_mode", next);
      applyRotateMode(next);
      showSnackbar(
        next === "-90" ? "Rotated -90° (head left)" :
        next === "90" ? "Rotated +90° (head right)" : "Rotation reset (0°)"
      );
    }
    if ($("rotateModeBtn")) $("rotateModeBtn").onclick = cycleRotateMode;
    if ($("viewerRotateBtn")) $("viewerRotateBtn").onclick = cycleRotateMode;
    applyRotateMode(rotateMode);

    function syncFullscreenUI() {
      const isFs = !!document.fullscreenElement;
      document.body.classList.toggle("viewer-fullscreen", isFs);
      const fsBtn = $("viewerFullscreenBtn");
      if (fsBtn) fsBtn.textContent = isFs ? "✕ Exit Full" : "⛶ Fullscreen";
    }
    if ($("viewerFullscreenBtn")) {
      $("viewerFullscreenBtn").onclick = () => {
        if (!document.fullscreenElement) {
          document.documentElement.requestFullscreen?.().catch(() => {});
        } else {
          document.exitFullscreen?.().catch(() => {});
        }
      };
    }
    document.addEventListener("fullscreenchange", syncFullscreenUI);

    history.replaceState({ tab: state.tab, activePersonId: null, activeAlbum: null, filterFav: false, filterVid: false, filterNoFaces: false, filterPersonIds: [], viewerOpen: false }, "");
    refreshOverview().then(render).catch(err => {
      const root = $("viewRoot");
      if (root) showTabError(root, "Could not reach local server", err?.message || String(err));
    });
