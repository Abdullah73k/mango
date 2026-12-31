<p align="center">
  <img src="assets/icon_1024.png" width="96" height="96" alt="Mango icon">
</p>

<h1 align="center">Mango</h1>

<p align="center">
  <strong>A fast, private desktop app that automatically blurs explicit manga scenes while you read — without hiding speech bubbles, faces, or the rest of the page.</strong>
</p>

---

## What Mango does

- **Blurs only the explicit parts:** Covers bare chests and explicit areas while leaving speech bubbles, text, faces, and shirtless male characters clear and readable.
- **Moves smoothly as you scroll:** Tracks your scrolling in real time so blurs stay locked to the artwork instead of lagging behind.
- **Works in any browser or manga reader:** Runs natively on your desktop — no browser extension or links needed.
- **100% private and offline:** Everything runs on your own computer. No screenshots or pages are ever uploaded anywhere.

---

## Step 1: Download Mango

Click the download for your computer (no coding tools needed):

| Computer | Direct Download | What's included |
| --- | --- | --- |
| **Mac** *(M1 / M2 / M3 / M4 / M5, macOS 15+)* | [**Download Mango for Mac (.dmg)**](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-macos-arm64.dmg) | Full live screen blur, menu bar app, auto-updates, single-page & chapter blur |
| **Windows** *(64-bit)* | [**Download Mango Installer (.exe)**](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-windows-x86_64-setup.exe) · [Portable .zip](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-windows-x86_64.zip) | Desktop app & single-page / chapter blur *(live screen blur coming soon)* |
| **Linux** *(Intel/AMD 64-bit)* | [**Download .deb (Ubuntu/Debian)**](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-linux-x86_64.deb) · [Portable .tar.gz](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-linux-x86_64.tar.gz) | Desktop app & single-page / chapter blur *(live screen blur coming soon)* |
| **Linux** *(ARM64)* | [**Download .deb (ARM64)**](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-linux-arm64.deb) · [Portable .tar.gz](https://github.com/Abdullah73k/mango/releases/download/v0.4.0/Mango-0.4.0-linux-arm64.tar.gz) | Desktop app & single-page / chapter blur *(live screen blur coming soon)* |

All downloads and checksums (`SHA256SUMS.txt`) are also listed on the [**v0.4.0 Releases page**](https://github.com/Abdullah73k/mango/releases/tag/v0.4.0).

---

## Step 2: Download the AI Models (One-Time Setup)

Mango uses five small, free, open-source AI files (~75 MB total) so detection runs completely offline on your computer. You only have to do this once.

### Option A — One-line automatic download (fastest)

- **On Mac or Linux:** Open the **Terminal** app, paste this line, and press **Enter**:
  ```sh
  curl -fsSL https://raw.githubusercontent.com/Abdullah73k/mango/main/scripts/fetch_models.sh | bash
  ```
- **On Windows:** Open **PowerShell**, paste this line, and press **Enter**:
  ```powershell
  irm https://raw.githubusercontent.com/Abdullah73k/mango/main/scripts/fetch_models.ps1 | iex
  ```

<details>
<summary><strong>Option B — Click to download manually (no Terminal needed)</strong></summary>

1. Download these 5 files and save them with the exact filenames shown:

   | File to save as | Direct Download Link | What it does |
   | --- | --- | --- |
   | `anime_rating_mnv3_v1_384.onnx` | [Download (~8 MB)](https://huggingface.co/deepghs/anime_rating/resolve/main/mobilenetv3_v1_pruned_ls0.1/model.onnx) | Fast safe-vs-explicit page check |
   | `booru_yolov8s_aa11.onnx` | [Download (~21 MB)](https://huggingface.co/deepghs/booru_yolo/resolve/main/yolov8s_aa11/model.onnx) | Finds explicit body areas |
   | `nevermore_v2_big_640.onnx` | [Download (~36 MB)](https://huggingface.co/kinkyrvn/nevermore/resolve/main/det_v2_big/det_v2_big_640.onnx) | Avoids blurring shirtless male characters |
   | `marco_balloon_v8n_480.onnx` | [Download (~6 MB)](https://huggingface.co/marco0antonio/Manga-Balloon-Detector/resolve/main/yolo.onnx) | Keeps speech bubbles sharp |
   | `manga109_yolo11n.onnx` | [Download (~5 MB)](https://huggingface.co/deepghs/manga109_yolo/resolve/main/v2023.12.07_n_yv11/model.onnx) | Protects character faces and text |

2. Put all 5 files into your Mango models folder (create it if it doesn't exist):
   - **Mac / Linux:** `~/.cache/mango/models` *(in Finder, press `Cmd + Shift + G`, type `~/.cache/mango/models`, and press Enter)*
   - **Windows:** `%LOCALAPPDATA%\mango\models` *(paste `%LOCALAPPDATA%\mango\models` into the File Explorer address bar and press Enter)*

</details>

---

## Step 3: Install & Open

### Mac
1. Double-click **`Mango-0.4.0-macos-arm64.dmg`** and drag **Mango** into **Applications**.
2. Open **Mango** from Applications.
   - *If macOS says it couldn't verify the developer:* open **System Settings → Privacy & Security**, scroll down, and click **Open Anyway**.
3. Click **Grant Screen Access** inside Mango's **Live Shield** tab and turn Mango on in System Settings.
4. Open any manga in your browser or reader — Mango blurs explicit areas automatically as you scroll, runs quietly from your menu bar, and notifies you automatically when a new update is ready.

### Windows
1. Double-click **`Mango-0.4.0-windows-x86_64-setup.exe`** and follow the installer.
   - *If Windows SmartScreen appears:* click **More info → Run anyway**.
2. Open **Mango** from the Start Menu.

### Linux
- **Ubuntu / Debian:**
  ```sh
  sudo apt install ./Mango-0.4.0-linux-x86_64.deb
  mango
  ```
- **Any Linux distro (portable `.tar.gz`):**
  ```sh
  tar -xzf Mango-0.4.0-linux-x86_64.tar.gz
  cd mango-0.4.0-linux-x86_64
  ./install.sh
  mango
  ```

---

## Speed & Accuracy (Apple Silicon)

Tested live across 338 continuous-scroll viewport frames and 7,806 manga pages from 47 series:

| Metric | Measured Result |
| --- | --- |
| Fast pass latency (1280px ANE) | `12.9 ms` (`29.0 ms/page` avg across 7,806 pages) |
| Continuous scroll flicker | `0.00%` drops · `0-frame` instant bounce-back restore |
| Scroll lock speed | `0.12 ms/frame` · `0` stationary false wipes |
| Clean SFW false-blur rate | `0.42%` stratified (`0%` Frieren, Monster, Haikyuu, JJK) |

---

## Terminal Commands (Optional)

You can use Mango purely through its desktop window, or run it from the terminal:

```sh
mango                                 # Open the desktop app
mango blur page.webp blurred.jpg      # Blur explicit areas on one image
mango scan ./chapter --out ./blurred  # Blur a whole folder of manga pages
mango status                          # Check if the live shield is running
mango doctor                          # Check models, permissions, and setup
```

---

## For Developers: Build from Source

Mango is written in [Blood](https://github.com/anomalyco/blood) (`v0.0.25`) with a native C / Objective-C engine. You **do not** need any of the tools below if you used the installers above.

### Exact Prerequisite Downloads

| Prerequisite | Direct Download / Install Link | Needed on |
| --- | --- | --- |
| **Blood `v0.0.25`** | [Mac Apple Silicon](https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-macos-arm64.tar.gz) · [Linux x86_64](https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-linux-x86_64.tar.gz) · [Linux arm64](https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-linux-arm64.tar.gz) · [Windows x86_64](https://github.com/anomalyco/blood/releases/download/v0.0.25/blood-0.0.25-windows-x86_64.zip) | All OSes |
| **ONNX Runtime** | Mac: [Homebrew](https://brew.sh/) (`brew install onnxruntime`)<br>Linux: [x86_64 `1.20.1`](https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-x64-1.20.1.tgz) · [arm64 `1.20.1`](https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-linux-aarch64-1.20.1.tgz)<br>Windows: [x86_64 `1.20.1`](https://github.com/microsoft/onnxruntime/releases/download/v1.20.1/onnxruntime-win-x64-1.20.1.zip) *(extract to `vendor/onnxruntime`)* | All OSes |
| **`wgpu-native` `v29.0.1.1`** | [Linux x86_64](https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-linux-x86_64-release.zip) · [Linux arm64](https://github.com/gfx-rs/wgpu-native/releases/download/v29.0.1.1/wgpu-linux-aarch64-release.zip) *(copy `include/webgpu` & `libwgpu_native.so` to `/usr/local`)* | Linux only |
| **C Compiler & SDK** | Mac: Xcode Command Line Tools (`xcode-select --install`)<br>Linux: `clang-19` + `lld-19`<br>Windows: [LLVM / Clang](https://github.com/llvm/llvm-project/releases) + [Visual Studio Build Tools](https://visualstudio.microsoft.com/visual-cpp-build-tools/) *(+ optional [Inno Setup 6](https://jrsoftware.org/isdl.php) for `.exe`)* | All OSes |

### Check & Build Commands

```sh
# 1. Fetch locked Blood packages and run all checks & tests
blood pkg fetch
./scripts/check

# 2. Download AI models
./scripts/fetch_models.sh

# 3. Build installers
./scripts/release-macos.sh            # Mac: dist/release/Mango-0.4.0-macos-arm64.dmg + .zip
./scripts/release-linux.sh            # Linux: dist/release/Mango-0.4.0-linux-<arch>.deb + .tar.gz
```

```powershell
# Windows: build dist\release\Mango-0.4.0-windows-x86_64-setup.exe + .zip
powershell -File scripts\release-windows.ps1
```

### Project Layout

```text
.
├── package.blood          # Blood package manifest and per-OS native links
├── main.blood             # Entry point (desktop app + CLI commands)
├── ui_*.blood             # Native desktop UI built with Blood pkg/ui
├── config.blood           # Settings persistence and defaults
├── pipeline.blood         # Detection cascade, masking, and blur orchestration
├── c/                     # Native OS shims (macOS, Linux, Windows), scroll tracker & ONNX bridge
├── packaging/             # Desktop entries, macOS entitlements, Windows Inno Setup manifest
├── scripts/               # Build, check, model download, and OS installer scripts
└── assets/                # App icons (.icns, .ico, .png) and menu bar icons
```
