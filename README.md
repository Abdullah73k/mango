<img src="assets/icon.svg" width="64" height="64" alt="">

# noramlmanga

Fast, local, zero-cloud selective blurring of explicit body parts in manga as you browse — written in **[Blood](https://github.com/anomalyco/blood) (`v0.0.25`)** with a live **Brave Browser MV3 extension**.

## What It Does

- **Selective body-part blur only:** Blurs exposed breasts, side-boob, bare buttocks, and bare pelvic/crotch regions — including stylized shonen/ecchi "barbie-doll" monochrome nudity drawn without nipples or genital lines.
- **Keeps dialogue, faces, and torso gaps readable:** Uses dedicated speech-bubble (`ogkalu` RT-DETR-v4-S) and manga text/face (`manga109_yolo`) protection masks so overlapping speech bubbles stay razor sharp, and superellipse region masks never merge across a character's torso.
- **Live while scrolling:** Start the Blood daemon (`./noramlmanga serve`), turn on the Brave extension, and browse any manga site or local `file://` offline reader with zero URL pasting, anti-FOUC shielding, 3200px lookahead prefetching, and `<1 ms` cache hits.
- **100% local & lightweight:** ~82 MB total ONNX models (MIT/Apache), zero cloud calls, zero GPU/VLM bloat.

## Measured Results (93 Real *Soul Eater* B&W Pages on Apple M5)

Evaluated across *Soul Eater* Chapters 0.2 (42 pages) and 5 (51 pages) using the compiled native Blood binary (`./noramlmanga`):

- **Positive page recall:** `4 / 4` (`100%`)
- **Circled explicit-region recall:** `12 / 12` (`100%`, plus additional background/bottom-panel regions)
- **Clean SFW false positives:** `0 / 89` (`0.0%`)
- **Clean SFW page latency:** `~35 ms` uncached (`0 ms` cached)
- **Explicit page latency:** `~960 ms` uncached (`0 ms` cached; prefetched ahead of scroll)

See [docs/research-findings.md](docs/research-findings.md) for the full 10-agent literature synthesis, why **TypeSafe AI Jev 1.16** was rejected, and head-to-head benchmarks against `NudeNet`, `anime_censor_detection`, `krau/anime-body-part-yolo26m`, and `Qwen3-VL-2B/4B-abliterated` (MLX).

## Setup (macOS Apple Silicon)

1. **Dependencies:**
   ```sh
   brew install onnxruntime
   # Blood v0.0.25+
   export PATH="$HOME/.blood/bin:$PATH"
   ```
2. **Download the 4 tiny ONNX models (~82 MB total):**
   ```sh
   ./scripts/fetch_models.sh
   ```
3. **Build & test in Blood:**
   ```sh
   blood check && blood lint && blood test
   blood build -o ./noramlmanga
   ```

## Usage

### 1. Live Browsing in Brave (Recommended)

Start the local Blood daemon:

```sh
./noramlmanga serve
```

Load the extension in Brave:
1. Open `brave://extensions` and enable **Developer mode**.
2. Click **Load unpacked** and select the `extension/` folder.
3. For offline `file://` HTML manga readers, click **Details** on `noramlmanga` and enable **Allow access to file URLs**.

Browse normally — pages ahead of your scroll are prefetched and revealed cleanly with zero flash of unblurred nudity.

### 2. CLI Single-Page Blur & Chapter Scan

```sh
# Blur a single manga page (WebP / PNG / JPEG)
./noramlmanga blur path/to/page.webp blurred.jpg

# Scan an entire chapter folder (optionally write blurred pages to --out)
./noramlmanga scan path/to/chapter-dir --out blurred-chapter/
```

## Architecture

- **`preprocess.blood`, `nms.blood`, `blur.blood`, `pipeline.blood`, `types.blood`:** Pure Blood (`pkg/image` WebP/PNG/JPEG decode/encode, anti-aliased area downsampling, class-aware NMS, O(W×H) 3-pass separable Gaussian blur, superellipse alpha mattes, oval speech-bubble/text/face protection).
- **`c/ort_shim.c` + `ort.blood`:** Minimal C17 shim linking `libonnxruntime.dylib` (zero `std.Unsafe` in Blood).
- **`server.blood`:** Native Blood localhost HTTP/1.1 daemon (`127.0.0.1:7788`) with `xxh64` content cache (`GET /health`, `POST /blur`, `POST /blur-file`, `POST /shutdown`).
- **`extension/`:** Brave MV3 extension with `document_start` anti-FOUC CSS, Service Worker loopback/CORS bridge, `file://` zero-copy path forwarding, and 3200px lookahead prefetching.
