<img src="assets/icon_1024.png" width="88" height="88" alt="Mango icon">

# Mango

Ultra-fast, 100% local, cross-platform native desktop privacy shield that tracks and blurs explicit manga body parts in real time at 60–120 Hz as you scroll across **any** browser or manga reader — written in **[Blood](https://github.com/anomalyco/blood) (`v0.0.25`)** with Blood's Rune-inspired GPU UI (`pkg/ui`).

## Highlights (v0.3)

- **Zero-lag scroll-delta tracking (`0.23 ms` p50):** Uses Apple `Accelerate` (`vDSP`) multi-strip anchor-keyframe phase correlation to measure exact screen-pixel scroll shift and shift active blurs immediately — **144× faster** than re-running AI per scroll tick, saving **86.8%** of neural network calls with `2.5 px` mean error.
- **Live GPU blur (`CABackdropLayer`) + zero-copy `SCStream`:** Captures frames via persistent `ScreenCaptureKit` (`0%` CPU on static screens, `0 MB/s` steady heap churn, `7.5%` CPU at 60 Hz active scroll — **20× less CPU** than v0.2) and blurs directly on WindowServer GPU behind click-through superellipse masks.
- **100% Apple Neural Engine 5-model cascade (zero fine-tuning):**
  - **Stage 0 Gatekeeper:** `anime_rating_mnv3_v1` (`1.16 ms` ANE, `0.801` AUC)
  - **Stage 1 Anatomy Detector:** `booru_yolov11m_aa24` (`11.97 ms` live `384×640` / `20.3 ms` `640²` ANE — natively catches stylized B&W manga *and* dark cross-hatched scenes like *Berserk* `007.jpg`)
  - **Stage 1B Male-Chest Veto:** `nevermore_v2_big_640` (`9.07 ms` ANE, invoked only on chest hits — eliminates shirtless male false blurs for **0/155 SFW false positives** across *Soul Eater* + *Berserk*!)
  - **Stage 2 Speech-Bubble, Text & Face Shields:** `marco_balloon_v8n_480` (`3.42 ms` ANE — **43× faster** than CPU `ogkalu`) + `manga109_yolo11n` (`3.98 ms` ANE)
- **Menu bar resident (`0%` idle UI CPU):** Closing the settings window puts the UI thread to sleep on a zero-CPU wakeup pipe while live protection stays armed in the menu bar.

## Measured Benchmarks (Apple M5, macOS 27)

### Live 60 Hz Scroll Performance (180 Real *Soul Eater* + *Berserk* Frames)

| Method | Overlay Latency (p50) | CPU @ 60 Hz Scroll | Heap Churn | Mean Box Lag | ANE Calls Saved |
|---|---:|---:|---:|---:|---:|
| M1 — Baseline v0.2 | `33.50 ms` | `151.8%` | `1,855 MB/s` | `44.8 px` | `0%` |
| M2 — NEON Prep + `vImage` ROI | `15.47 ms` | `57.9%` | `0 MB/s` | `18.6 px` | `0%` |
| M3 — GPU `CABackdropLayer` | `14.57 ms` | `46.9%` | `0 MB/s` | `14.4 px` | `0%` |
| **M4 — Mango v0.3 Engine (Default)** | **`0.23 ms`** (`144×`) | **`7.5%`** (`20×`) | **`0 MB/s`** | **`2.5 px`** (`18×`) | **`86.8%`** |

### Off-the-Shelf Model Accuracy (185 Real Pages: 93 *Soul Eater* + 92 *Berserk* Ch A0)

- **Soul Eater (93 pages):** `4 / 4` explicit pages (`100%`), `0 / 89` SFW false blurs (`0.0%`).
- **Berserk Ch A0 (92 pages):** Catches `007.jpg` cross-hatched sex scene + `23–24 / 25` nude Puck pages, and **vetoes `029.jpg` shirtless male torturer** (`0 / 155` combined SFW false blurs).

## Install & Build

### macOS (Apple Silicon, macOS 15+)

```sh
brew install onnxruntime
export PATH="$HOME/.blood/bin:$PATH"

./scripts/fetch_models.sh
blood check && blood lint && blood test
./scripts/build-app.sh --install --open
```

Installs **`~/Applications/Mango.app`** (or `/Applications/Mango.app` if writable) and **`~/.local/bin/mango`**. On first launch, click **Grant Screen Access** in the **Live Shield** tab.

### Linux

```sh
./scripts/fetch_models.sh
./scripts/install-linux.sh
```

## CLI Usage

```sh
mango                                 # Launch native desktop app & menu bar shield
mango blur page.webp out.jpg          # Blur a single manga image
mango scan ./chapter --out ./blurred  # Batch-scan a manga chapter folder
mango qa-render ./ui_qa               # Render Retina 2x headless UI QA screenshots
```
