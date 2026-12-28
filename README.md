<img src="assets/icon_1024.png" width="80" height="80" alt="NoramlManga icon">

# NoramlManga

Fast, 100% local, cross-platform native desktop privacy shield that blurs explicit manga body parts in real time as you scroll across **any** browser or manga reader — written in **[Blood](https://github.com/anomalyco/blood) (`v0.0.25`)** with Blood's Rune-inspired GPU UI (`pkg/ui`).

## What It Does

- **Works in any app or browser (no browser extension):** Captures the active screen locally via `ScreenCaptureKit` (excluding itself so there is zero feedback loop) and floats a click-through, capture-invisible blur overlay directly over explicit manga anatomy as you scroll.
- **Selective body-part blur only:** Blurs exposed breasts, side-boob, bare buttocks, and bare crotch — including stylized shonen/ecchi "barbie-doll" monochrome nudity — while keeping torso gaps, backgrounds, character faces, speech bubbles, and dialogue text sharp and readable.
- **Apple Neural Engine speed (1.1–13 ms):** Uses static-shape FP16 ONNX models via CoreML `MLProgram` (`CPUAndNeuralEngine`, 0% GPU) plus an ultra-fast coarse frame-diff hash (`<0.1 ms` on static frames).
- **Menu bar background resident + full native settings UI:** Lives cleanly in the menu bar (`NoramlManga.app`) with 6 configuration panels: **Live Shield**, **Detection**, **Blur Style** (`Gaussian`, `Frosted Steam`, `Pixel Mosaic`, `Soft Dim`), **Apps & System**, **Appearance** (Dark/Light + 6 Anomaly accent swatches), and an offline **Test Lab** with side-by-side GPU previews.
- **Zero cloud, zero telemetry:** All models (~56 MB FP16) run strictly on-device; settings persist to `~/.config/noramlmanga/config.json`.

## Measured Benchmarks (Apple M5, Compiled Blood Release Binary, CoreML ANE FP16)

| Corpus | Pages | Explicit Recall | SFW False Positives | Avg End-to-End Speed (incl. decode) | ANE Stage Latency |
|---|---:|---:|---:|---:|---|
| ***Soul Eater* Ch 0.2 & Ch 5** | 93 | **4 / 4 pages (100%)**, 12/12 user regions | **0 / 89 (0.0%)** | **61 ms/page** (5.67 s total) | Gate `4 ms`, Det `14 ms` |
| ***Berserk* Ch A0 (default `--gate 0.35`)** | 92 | **21 / 25** nude Puck pages (incl. small-panel recovery) | **1 / 66 (1.5%)** (`029` shirtless torturer; 0 on monsters/armor/Guts) | **88 ms/page** (8.12 s total) | Gate `5 ms`, Det `13–14 ms` |
| ***Berserk* Ch A0 (`--strict-seinen`)** | 92 | **+ catches `007.jpg`** cross-hatched sex scene | 4 / 66 (opt-in strict mode) | **98 ms/page** (9.02 s total) | Gate `5 ms`, Det `13–14 ms` |

Live screen shield frame latency (without disk JPEG decode/encode): **1.1 ms** on SFW frames (`anime_dbrating`), **13.3 ms** on explicit frames (`anime_dbrating` + `booru_s_aa11` + `manga109_yolo`).

See [docs/research-findings.md](docs/research-findings.md) for the full 10-agent literature synthesis, why **TypeSafe AI Jev 1.16** was rejected, and head-to-head model comparisons.

## Install & Build

### macOS (Apple Silicon, macOS 15+)

```sh
# 1. Install ONNX Runtime & Blood v0.0.25+
brew install onnxruntime
export PATH="$HOME/.blood/bin:$PATH"

# 2. Download models & build static FP16 Apple Neural Engine variants
./scripts/fetch_models.sh

# 3. Verify, build, sign, and install /Applications/NoramlManga.app
blood check && blood lint && blood test
./scripts/build-app.sh --install --open
```

On first launch, click **Grant Screen Access** in the Live Shield tab to enable macOS Screen Recording (the app stays signed with a stable bundle ID so permission persists across rebuilds).

### Linux

```sh
./scripts/fetch_models.sh
./scripts/install-linux.sh
```

Installs `~/.local/bin/noramlmanga`, `~/.local/share/applications/noramlmanga.desktop`, and `~/.config/systemd/user/noramlmanga.service`.

## CLI Usage

```sh
noramlmanga                                 # Launch native desktop app & menu bar shield
noramlmanga blur page.webp out.jpg          # Blur a single manga image
noramlmanga scan ./chapter --out ./blurred  # Batch-scan a manga folder
noramlmanga qa-render ./ui_qa               # Render headless Retina 2x UI QA screenshots + strict layout lint
```

## Architecture

- **ML & Blur Engine:** `types.blood`, `preprocess.blood`, `nms.blood`, `blur.blood`, `pipeline.blood`, `ort.blood`, `c/ort_shim.c` (zero `std.Unsafe`).
- **Native Screen Shield & Menu Bar:** `shield.blood`, `c/shield.h`, `c/shield_macos.m` (`ScreenCaptureKit` + `NSWindowSharingNone` click-through overlay + `NSStatusItem` + LaunchAgent), `c/shield_linux.c` (18-symbol parity).
- **Native GPU UI (`pkg/ui`):** `config.blood`, `ui_theme.blood`, `ui_widgets.blood`, `ui_views.blood`, `ui_app.blood`, `main.blood`.
- **Packaging:** `scripts/build-app.sh` (recursive dylib bundler with zero `/opt/homebrew` leaks), `scripts/prepare_ane_models.py`, `scripts/generate-icon.py`, `packaging/noramlmanga.desktop`, `packaging/noramlmanga.service`.
