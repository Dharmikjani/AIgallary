# DJ Gallery — Open Review Points (5 Remaining)

> All previously agreed points (#1, #2 Web, #6, #7, #8 Release ABI, #9, #10) have been **resolved**.
> Below are the **5 open points** where **Ramesh** and **Creator** have different opinions — kept here with both a **simple everyday explanation** and the **technical trade-off** so you can decide later.

---

## 1. Point #2 (Android Only) — Clustering Speed & Memory on Phone
*(Already solved on Web via NumPy vectorization.)*

- **Simple explanation:**
  When your phone has 12,000 photos, the app has to compare thousands of face groups to merge matching people. Right now it checks pairs one-by-one and keeps all face math in memory while organizing. The debate is whether that's already fast enough for your phone or needs a fancier shortcut.
- **Ramesh's view:**
  At ~12k photos (~25k–30k faces, 3k–5k groups), comparing pairs one-by-one in Kotlin uses extra CPU/battery, and loading every face vector into RAM at once isn't ideal. Adding chunked loading + a quick pre-filter will scale better.
- **Creator's view:**
  25k face vectors take only **~50 MB RAM** (your Galaxy M14 has 6 GB RAM + `largeHeap`), and comparing ~3k groups finishes in **~1–2 seconds**. Building a complex shortcut right now adds code risk with little real benefit unless you actually see slowness or plan to go well past 12k photos.
- **Question to decide:** Have you noticed `Re-cluster` feeling slow or crashing on your phone?

---

## 2. Point #3 — Small / Back-Row Faces in Group Photos (vs Samsung Gallery)

- **Simple explanation:**
  Before scanning for faces, the app shrinks every photo down to `640×640` pixels so scanning is fast. In big wedding/group photos, people standing in the back row become tiny (like 12–18 pixels), so the app skips them — even though Samsung Gallery finds them. Cutting big photos into 4 overlapping pieces finds those tiny faces, but takes 4× longer.
- **Ramesh's view:**
  For the final one-time scan (where you're okay waiting up to 1 day), automatically splitting large photos (`width >= 2000` or `>= 3` faces) into `2×2` overlapping tiles will catch back-row faces and match Samsung Gallery's recall.
- **Creator's view:**
  Most 12 MP photos only have 1–2 big, clear faces, so tiling every large photo wastes **4× CPU/time** and can cause duplicate/false detections along tile edges. A better middle ground is an optional **"High-Recall (Small Faces)" toggle** plus manual face-box tagging when a face is missed.
- **Question to decide:** Do you want automatic `2×2` tiling on big group photos, or just an opt-in toggle?

---

## 3. Point #4 — Formal Accuracy Test Set (200 Labeled Pairs)

- **Simple explanation:**
  Right now, deciding between settings (`Strict / Balanced / Broad`, `Flip TTA`, or `AdaFace vs Fast`) happens by looking at your photos yourself and seeing what feels better. A formal test set means manually marking 100–200 photo pairs as "same person" or "different person" so a script can print exact accuracy percentages.
- **Ramesh's view:**
  Without hard numbers (Precision, Recall, False Merge Rate), tweaking thresholds is guesswork — fixing 1 wrong merge can accidentally split 50 right ones. Spending 1–2 hours once to build a labeled test set makes every future decision measurable.
- **Creator's view:**
  For a personal app, labeling 100–200 pairs and maintaining an evaluation script takes more time than just testing 15–20 tricky real photos (siblings, glasses, beard, kids, low-light) and adjusting visually.
- **Question to decide:** Do you want to invest 1–2 hours once for data-driven accuracy scores, or keep tuning visually on real photos?

---

## 4. Point #5 — Shared Test File Between Web (Python) and Android (Kotlin)

- **Simple explanation:**
  The brain behind grouping faces exists in two languages — **Python** (for laptop Web) and **Kotlin** (for Android). Whenever you change a rule, you have to update both places. A shared test file checks that both produce the exact same answers on sample inputs so they never drift apart.
- **Ramesh's view:**
  Maintaining two separate copies without a shared `golden_vectors.json` test suite risks silent mismatches where Web behaves differently from Android over time.
- **Creator's view:**
  For a solo personal project, maintaining a cross-language test harness adds extra friction on every small edit. Most real bugs happen in UI, databases, OS permissions, or video/image decoders (`OpenCV` vs Android `MediaMetadataRetriever`), not in cosine similarity math — so a shared JSON file wouldn't catch them anyway.
- **Question to decide:** Will you keep tweaking the core clustering math frequently, or is it mostly settled now?

---

## 5. Point #8 (FP16 Part Only) — Shrinking `AdaFace IR-101` Model & Phone Storage
*(Release APK already trimmed to `arm64-v8a` only.)*

- **Simple explanation:**
  The high-accuracy face model (`AdaFace IR-101`) is large (**~260 MB**). Because Android has to copy models from inside the app to phone storage to run them fast, the app uses roughly **~620 MB** total on your phone. Converting the model to half-precision (**FP16**) shrinks it roughly in half (~130 MB), saving space — but it needs testing to be sure accuracy doesn't drop and speed doesn't get worse.
- **Ramesh's view:**
  Converting `AdaFace IR-101` to FP16 cuts APK size, copied phone storage, and RAM nearly in half (~300 MB saved on Galaxy M14), usually with negligible accuracy loss.
- **Creator's view:**
  The APK (~340 MB) is already well under your **500 MB limit**. Quantizing without a proper accuracy test (Point #4) is risky, and on some mobile CPUs (`arm64`), FP16 models can actually run **slower** than FP32 if hardware FP16 kernels aren't used natively.
- **Question to decide:** Is saving ~300 MB on your phone a higher priority than keeping the untouched original FP32 accuracy and predictable CPU speed?
