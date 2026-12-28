# Research Findings & Model Benchmarks (`noramlmanga`)

This document summarizes our 10-agent literature sweep, Neon XHigh synthesis, and head-to-head local benchmarks on Apple M5 (16 GB unified memory) against **93 real black-and-white manga pages** (*Soul Eater* Chapters 0.2 & 5: 4 pages with explicit/ecchi nudity containing 12+ explicit regions, 89 clean SFW pages).

---

## 1. Verdict on TypeSafe AI Jev 1.16

We evaluated **Jev 1.16** (`jev-1.16.0`, released Dec 16, 2026 by TypeSafe AI) as a candidate localizer/gatekeeper. **Verdict: Hard Reject.**

- **Cloud-only & closed weights:** Zero offline/local viability (`api.typesafe.ai` only; no downloadable weights or LoRA).
- **Single-box `Box` primitive:** Returns strictly **one** bounding box per question with **no "not found" state** (always emits a box). A single manga page with 3 characters and 6 explicit regions cannot be localized in one pass.
- **Spatial accuracy on dense layouts:** Independent Dec 2026 benchmarks report only **36% IoU >= 0.50** on dense small targets (with high confidence on misses) and **0.17–0.40 IoU** on irregular/overlapping regions.
- **AUP / Automated Safety-Signal Risk:** TypeSafe's Dec 17, 2026 AUP (§1.7, §2.1) and ZDR Policy (§5.1, §6.1) run automated abuse monitoring (`Safety Signals`) during transient processing. Sending teen shonen manga bath/ecchi scenes to any US cloud API creates unacceptable false-positive moderation/suspension risk.

---

## 2. The Core Technical Bottleneck: "Monochrome Barbie-Doll Ecchi"

Mainstream shonen/ecchi manga (*Soul Eater*, *Fire Force*, *Fairy Tail*, etc.) presents a unique domain failure mode for standard NSFW detectors:

1. **No RGB skin colorimetry:** Bare skin is pure `#FFFFFF` paper with halftone screentone dots — pixel-identical to white shirts and speech bubbles.
2. **Barbie-doll anatomy:** Characters are drawn nude *without nipples or genital lines* (smooth breast contours, bare side-boob, bare buttocks, bare pelvic/crotch mound).
3. **Overlapping speech bubbles & tight torso gaps:** Dialogue ovals frequently overlap bare hips/buttocks, while the torso between breasts and crotch must remain visible and readable.

---

## 3. Empirical Head-to-Head Benchmark (93 Real Pages, Apple M5)

| Model / Pipeline | Size | Recall on 12 Circled Scrawl Regions | SFW False Positives | Latency (M5) | Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **NudeNet v3 (`320n.onnx`)** | 12 MB | ~25% (missed `015`, `041`, 5/6 on `032`) | 0 / 15 | 62 ms | Fails on B&W manga |
| **`deepghs/anime_censor_detection` (`v1.0_s`)** | 43 MB | ~20% (0% breasts, 0% buttocks; only 3 weak crotch hits) | 0 / 15 | 189 ms | Misses nippleless ecchi |
| **`krau/anime-body-part-yolo26m`** | 82 MB | Moderate (missed several bare chests) | **7 / 15 (47%)** | 375 ms | No bare-vs-clothed split |
| **`Qwen3-VL-2B-abliterated` (4-bit MLX)** | 1.8 GB | Collapsed (whole-body boxes, loop truncation) | **6 / 6 (100%)** | 5–21 s | Unusable |
| **`Qwen3-VL-4B-abliterated` (4-bit MLX)** | 3.1 GB | ~75% (good `015`, missed side panel `014`, merged bodies `032`) | **0 / 4 (0%)** | 1.3s SFW / 6–11s NSFW | Too slow for live scroll; good offline teacher |
| **WINNER: 3-Stage Local Cascade (`anime_dbrating` + `booru_s_aa11` + `ogkalu`/`manga109`)** | **~82 MB total** | **12 / 12 (100%!)** + background nude figures | **0 / 89 (0.0% at `conf>=0.50`)** | **~30 ms SFW / ~0 ms cached** | **Best accuracy, speed & MIT/Apache stack** |

### Why `deepghs/booru_yolo` (`yolov8s_aa11`) Dominated
Unlike generic body-part models (`krau`, `booru_m_as03`) or explicit-landmark models (`anime_censor_detection`), **`yolov8s_aa11`** (MIT license, ONNX) was trained on 2D anime/manga art with **contrastive covered-vs-bare classes**:
- Covered (ignored): `bust`, `shld`, `butt`, `belly`
- Exposed bare (blurred): `boob`, `sideb`, `ass`, `nopan`, `sprd`, `vsprd`

This solves the barbie-doll ecchi gap out of the box without needing nipples or genital lines, while achieving **0 / 89 false positives** on clothed B&W manga pages at `conf >= 0.50`.

---

## 4. Speech-Bubble & Torso-Gap Preservation

Because Stage 2 runs **only on the ~4–5% of pages confirmed to contain nudity**, we can afford exact speech-bubble & text protection with negligible amortized latency:
- **`ogkalu/comic-text-and-bubble-detector` (`detector-v4-s_int8.onnx`, 11 MB)** locates curved speech bubbles (`cls=0`) and text lines (`cls=1,2`) at `0.95+` confidence.
- **`deepghs/manga109_yolo` (`v2023.12.07_n_yv11`, 10 MB)** provides panel `frame` boxes (for small background-panel refinement), `face` shields, and extra `text` shields.
- Pure-Blood superellipse masking (`|x/rx|^3 + |y/ry|^3 <= 1`) blurs each explicit region independently (never bridging breasts and crotch across the torso) and subtracts feathered oval bubble masks (`M_final = M_censor * (1 - M_protect)`).

---

## 5. Next Phases (Roadmap)

1. **Phase 1 (Shipped Today):** Native Blood `v0.0.25` CLI + localhost live HTTP daemon (`noramlmanga serve`) + Brave MV3 Extension (`extension/`) with `document_start` anti-FOUC shielding, 3200px lookahead prefetching, zero-copy `file://` support, and `<1 ms` cache hits.
2. **Phase 2 (Zero-Dylib Apple Neural Engine Speedup):** Export static-shape `[1, 3, 384, 384]` / `[1, 3, 640, 640]` FP16 CoreML `.mlpackage` models and swap `ort_shim.c` for an ~80-line Objective-C ARC `coreml_shim.m` (`MLComputeUnitsCPUAndNeuralEngine`), cutting latency by ~5–8× (~2–5 ms/page amortized on M5 ANE, ~2W draw, zero external Homebrew dylibs) + add an ephemeral idle auto-exit worker for 0 MB idle RAM.
3. **Phase 3 (Custom Tiny Distilled Detector + Native Messaging):** Fine-tune a single **~5 MB `YOLO26n-seg`** (with contrastive confuser classes: `clothed_cleavage`, `swimsuit_bikini`, `male_bare_chest` + synthetic XDoG/screentone augmentation) to get tight polygon masks in one pass, and add a Brave Native Messaging host + macOS menu bar toggle ("turn on -> always ready").
