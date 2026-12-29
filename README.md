<p align="center">
  <img src="assets/icon_1024.png" width="96" height="96" alt="Mango icon">
</p>

<h1 align="center">Mango</h1>

<p align="center">
  <strong>A fast, private desktop app that blurs explicit manga panels while you read — without hiding speech bubbles, faces, or the rest of the page.</strong>
</p>

---

## What Mango does

- **Blurs only the explicit parts:** Detects bare chests and explicit body regions while protecting speech bubbles, text, character faces, and shirtless male characters so the manga stays easy to read.
- **Follows your scrolling:** Tracks page movement in real time so blurs stay locked to the art as you scroll instead of lagging behind.
- **Works in any app or browser:** Runs natively on your desktop — no browser extension or manga URL needed.
- **100% local and private:** Every AI model runs directly on your machine. No screenshots or data ever leave your computer.

## Download & Install

Grab the installer for your OS from the [**Releases**](https://github.com/Abdullah73k/mango/releases) page:

| OS | Installer | Platform status |
| --- | --- | --- |
| **macOS** (Apple Silicon, macOS 15+) | `Mango-0.3.0-macos-arm64.dmg` | Full live screen shield, GPU blur, menu bar app, auto-updates, CLI |
| **Linux** (`x86_64` & `arm64`) | `Mango-0.3.0-linux-<arch>.deb` or `.tar.gz` | Native GPU desktop app, CLI, offline page & chapter blur *(live screen overlay in progress)* |
| **Windows** (`x86_64`) | `Mango-0.3.0-windows-x86_64-setup.exe` or `.zip` | Native CLI & offline page/chapter blur *(desktop window pending upstream Blood Windows UI support)* |

### macOS
1. Open `Mango-0.3.0-macos-arm64.dmg` and drag **Mango** into **Applications**.
2. Download the open-source AI models once (see below).
3. Launch **Mango** and click **Grant Screen Access** in the **Live Shield** tab.
4. Open any manga in your browser or reader — Mango blurs explicit areas automatically as you scroll and sits quietly in your menu bar.

### Linux
- **Debian / Ubuntu:**
  ```sh
  sudo apt install ./Mango-0.3.0-linux-x86_64.deb
  /usr/share/mango/fetch_models.sh
  mango
  ```
- **Portable tarball (any distro):**
  ```sh
  tar -xzf Mango-0.3.0-linux-x86_64.tar.gz
  cd mango-0.3.0-linux-x86_64
  ./install.sh
  ./scripts/fetch_models.sh
  mango
  ```

### Windows
1. Run `Mango-0.3.0-windows-x86_64-setup.exe` (or unzip `Mango-0.3.0-windows-x86_64.zip`).
2. Download the AI models once in PowerShell:
   ```powershell
   powershell -File scripts\fetch_models.ps1
   ```
3. Blur a manga page or whole chapter from PowerShell:
   ```powershell
   mango blur page.webp blurred.jpg
   mango scan .\chapter --out .\blurred
   ```

## Download AI Models (One-Time Setup)

Mango uses open-source ONNX models hosted on Hugging Face (~75 MB total) stored locally on your machine:

```sh
# macOS & Linux (saves to ~/.cache/mango/models)
./scripts/fetch_models.sh
```

```powershell
# Windows (saves to %LOCALAPPDATA%\mango\models)
powershell -File scripts\fetch_models.ps1
```

## Quick Commands

You can use Mango from the desktop app or directly from the terminal:

```sh
mango                                 # Open the desktop app & menu bar shield
mango blur page.webp blurred.jpg      # Blur explicit regions on a single page
mango scan ./chapter --out ./blurred  # Blur an entire manga chapter folder
mango status                          # Check live shield status
mango doctor                          # Run quick diagnostics (models, permissions, signing)
```

## Measured Performance (Apple Silicon)

Tested live in Brave Browser and across 6,421 manga pages spanning 12 series:

| Metric | Measured Result |
| --- | --- |
| Live detection latency (Apple Neural Engine) | `~10 ms` end-to-end |
| Scroll tracking drift | `0.9 px` normal scroll · `2.0 px` fast flick |
| Idle CPU / RAM | `0%` CPU when still · `~186 MB` flat RAM |
| False blurs on clean pages & shirtless men | `0 / 384` tested safe & action pages |

## Build from Source

Mango is written in [Blood](https://github.com/anomalyco/blood) (`v0.0.25`) with a small native C / Objective-C engine for GPU blur, scroll tracking, and ONNX Runtime inference.

### Prerequisites
- [Blood `v0.0.25`](https://github.com/anomalyco/blood/releases/tag/v0.0.25) (`blood --version`)
- [ONNX Runtime](https://github.com/microsoft/onnxruntime/releases) (`brew install onnxruntime` on macOS)

### Verify & Build Installers

```sh
# Fetch locked Blood packages and run all checks
blood pkg fetch
./scripts/check

# Build & install Mango.app locally on macOS
./scripts/build-app.sh --install --open

# Build distributable installers
./scripts/release-macos.sh            # -> dist/release/Mango-0.3.0-macos-arm64.dmg + .zip
./scripts/release-linux.sh            # -> dist/release/Mango-0.3.0-linux-<arch>.deb + .tar.gz
```

```powershell
# Windows (after placing onnxruntime-win-x64 into vendor\onnxruntime)
powershell -File scripts\release-windows.ps1   # -> dist\release\Mango-0.3.0-windows-x86_64-setup.exe + .zip
```

## Project Layout

```text
.
├── package.blood          # Blood package manifest and per-OS native links
├── main.blood             # CLI entry point (app, blur, scan, status, doctor)
├── ui_*.blood             # Native desktop UI built with Blood pkg/ui
├── config.blood           # Settings persistence and defaults
├── pipeline.blood         # Detection cascade, masking, and blur orchestration
├── c/                     # Native OS shims (macOS, Linux, Windows), scroll tracker & ONNX bridge
├── packaging/             # Desktop entries, macOS entitlements, Windows Inno Setup manifest
├── scripts/               # Build, check, model download, and OS installer scripts
└── assets/                # App icons (.icns, .ico, .png) and menu bar icons
```
