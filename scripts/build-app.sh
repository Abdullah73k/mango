#!/usr/bin/env bash
# Build self-contained NoramlManga.app for macOS (Apple Silicon / Intel).
# Usage:
#   scripts/build-app.sh [--install] [--open] [--bundle-models] [--skip-build] [--agent-only]
#
# Environment overrides:
#   NORAMLMANGA_SIGN_IDENTITY   Codesign identity (default: auto-detected Apple Development cert, else "-" ad-hoc)
#   NORAMLMANGA_VERSION         CFBundleShortVersionString (default: parsed from package.blood)
#   NORAMLMANGA_BUILD_NUMBER    CFBundleVersion (default: git rev-list --count HEAD)
#   NORAMLMANGA_MODELS          Models dir when --bundle-models is passed
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
APP_NAME="NoramlManga"
BUNDLE_ID="com.abdullah.noramlmanga"
EXEC_NAME="noramlmanga"

# Default to ad-hoc signing ("-") for instant, zero-prompt local builds.
# Set NORAMLMANGA_SIGN_IDENTITY="Apple Development: ..." to opt into Keychain signing manually.
IDENTITY="${NORAMLMANGA_SIGN_IDENTITY:--}"

DO_INSTALL=0
DO_OPEN=0
BUNDLE_MODELS=0
SKIP_BUILD=0
AGENT_ONLY=0

while [ $# -gt 0 ]; do
  case "$1" in
    --install)       DO_INSTALL=1 ;;
    --open)          DO_OPEN=1 ;;
    --bundle-models) BUNDLE_MODELS=1 ;;
    --skip-build)    SKIP_BUILD=1 ;;
    --agent-only)    AGENT_ONLY=1 ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

export PATH="$HOME/.blood/bin:$PATH"
VERSION="${NORAMLMANGA_VERSION:-$(awk -F'"' '/^[[:space:]]*version:/ { print $2; exit }' "$ROOT/package.blood")}"
VERSION="${VERSION:-0.2.0}"
BUILD_NUMBER="${NORAMLMANGA_BUILD_NUMBER:-$(git -C "$ROOT" rev-list --count HEAD 2>/dev/null || echo 1)}"
LSUI_VAL="false"
[ "$AGENT_ONLY" = 1 ] && LSUI_VAL="true"

OUT_DIR="$ROOT/dist"
BUNDLE="$OUT_DIR/$APP_NAME.app"
BUILT_BIN="$OUT_DIR/$EXEC_NAME.release"

mkdir -p "$OUT_DIR"

# 1. Build release Blood binary
if [ "$SKIP_BUILD" = 0 ]; then
  if ! command -v blood >/dev/null 2>&1; then
    echo "error: 'blood' toolchain not found in PATH" >&2
    exit 1
  fi
  echo "==> Building release binary ($APP_NAME $VERSION #$BUILD_NUMBER)..."
  (cd "$ROOT" && blood build --release -o "$BUILT_BIN")
else
  BUILT_BIN="$ROOT/$EXEC_NAME"
  [ -x "$BUILT_BIN" ] || { echo "error: $BUILT_BIN not found" >&2; exit 1; }
fi

# 2. Ensure AppIcon.icns & menu bar icons exist
if [ ! -f "$ROOT/assets/AppIcon.icns" ]; then
  if [ -f "$ROOT/scripts/generate-icon.py" ]; then
    echo "==> Generating AppIcon.icns and menu bar icons..."
    python3 "$ROOT/scripts/generate-icon.py" "$ROOT/assets"
  else
    echo "error: missing $ROOT/assets/AppIcon.icns" >&2
    exit 1
  fi
fi

# 3. Assemble .app directory structure
echo "==> Assembling $BUNDLE..."
rm -rf "$BUNDLE"
mkdir -p \
  "$BUNDLE/Contents/MacOS" \
  "$BUNDLE/Contents/Frameworks" \
  "$BUNDLE/Contents/Resources/icons"

cp "$BUILT_BIN" "$BUNDLE/Contents/MacOS/$EXEC_NAME"
chmod 0755 "$BUNDLE/Contents/MacOS/$EXEC_NAME"
cp "$ROOT/assets/AppIcon.icns" "$BUNDLE/Contents/Resources/AppIcon.icns"
for icon in menubar-idle@2x.png menubar-active@2x.png; do
  [ -f "$ROOT/assets/$icon" ] && cp "$ROOT/assets/$icon" "$BUNDLE/Contents/Resources/icons/$icon"
done
[ -f "$ROOT/LICENSE" ] && cp "$ROOT/LICENSE" "$BUNDLE/Contents/Resources/LICENSE"

if [ "$BUNDLE_MODELS" = 1 ]; then
  MODELS_SRC="${NORAMLMANGA_MODELS:-$HOME/.cache/noramlmanga/models}"
  if [ ! -d "$MODELS_SRC" ]; then
    echo "==> Fetching ONNX models into $MODELS_SRC..."
    "$ROOT/scripts/fetch_models.sh" "$MODELS_SRC"
  fi
  mkdir -p "$BUNDLE/Contents/Resources/models"
  cp "$MODELS_SRC"/*.onnx "$BUNDLE/Contents/Resources/models/"
fi

# 4. Write Info.plist
cat > "$BUNDLE/Contents/Info.plist" <<PLIST
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>CFBundleDevelopmentRegion</key><string>en</string>
  <key>CFBundleDisplayName</key><string>${APP_NAME}</string>
  <key>CFBundleExecutable</key><string>${EXEC_NAME}</string>
  <key>CFBundleIconFile</key><string>AppIcon</string>
  <key>CFBundleIconName</key><string>AppIcon</string>
  <key>CFBundleIdentifier</key><string>${BUNDLE_ID}</string>
  <key>CFBundleInfoDictionaryVersion</key><string>6.0</string>
  <key>CFBundleName</key><string>${APP_NAME}</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>${VERSION}</string>
  <key>CFBundleVersion</key><string>${BUILD_NUMBER}</string>
  <key>LSApplicationCategoryType</key><string>public.app-category.utilities</string>
  <key>LSMinimumSystemVersion</key><string>15.0</string>
  <key>LSUIElement</key><${LSUI_VAL}/>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSSupportsAutomaticGraphicsSwitching</key><true/>
  <key>NSScreenCaptureUsageDescription</key><string>NoramlManga captures screen frames locally to detect and blur explicit manga regions in real time. All AI inference runs 100% on-device; frames never leave your Mac.</string>
</dict>
</plist>
PLIST

# 5. Recursively bundle all non-system dylibs (libonnxruntime + transitive Homebrew deps)
echo "==> Bundling non-system frameworks and rewriting @rpath..."
python3 - "$BUNDLE/Contents/MacOS/$EXEC_NAME" "$BUNDLE/Contents/Frameworks" <<'PY'
import os, shutil, subprocess, sys
from collections import deque

main_bin, fw_dir = sys.argv[1], sys.argv[2]

def otool_deps(path):
    out = subprocess.check_output(["otool", "-L", path], text=True)
    return [line.strip().split(" (")[0] for line in out.splitlines()[1:] if line.strip()]

def otool_rpaths(path):
    out = subprocess.check_output(["otool", "-l", path], text=True)
    rpaths, lines = [], out.splitlines()
    for i, line in enumerate(lines):
        if "cmd LC_RPATH" in line:
            for j in range(i + 1, min(i + 6, len(lines))):
                s = lines[j].strip()
                if s.startswith("path "):
                    rpaths.append(s.split("path ", 1)[1].split(" (offset")[0])
                    break
    return rpaths

def is_external(dep):
    return not (dep.startswith("/System/") or dep.startswith("/usr/lib/") or dep.startswith("@"))

real_to_name, name_to_real, rewrite = {}, {}, {}
queue = deque(d for d in otool_deps(main_bin) if is_external(d))

while queue:
    dep = queue.popleft()
    if dep in rewrite:
        continue
    rp = os.path.realpath(dep)
    if not os.path.isfile(rp):
        raise SystemExit(f"error: missing referenced dylib: {dep} (resolved: {rp})")
    if rp in real_to_name:
        bundled = real_to_name[rp]
    else:
        bundled = os.path.basename(dep)
        if bundled in name_to_real and name_to_real[bundled] != rp:
            bundled = os.path.basename(rp)
        real_to_name[rp] = bundled
        name_to_real[bundled] = rp
        dst = os.path.join(fw_dir, bundled)
        shutil.copy2(rp, dst)
        os.chmod(dst, 0o755)
        for child in otool_deps(rp):
            if is_external(child):
                queue.append(child)
    rewrite[dep] = f"@rpath/{bundled}"

cmd = ["install_name_tool"]
existing_rpaths = otool_rpaths(main_bin)
for rp in existing_rpaths:
    if rp != "@executable_path/../Frameworks":
        cmd += ["-delete_rpath", rp]
if "@executable_path/../Frameworks" not in existing_rpaths:
    cmd += ["-add_rpath", "@executable_path/../Frameworks"]
for dep in otool_deps(main_bin):
    if dep in rewrite:
        cmd += ["-change", dep, rewrite[dep]]
if len(cmd) > 1:
    subprocess.run(cmd + [main_bin], check=True, stderr=subprocess.DEVNULL)

for bundled in sorted(name_to_real):
    p = os.path.join(fw_dir, bundled)
    cmd = ["install_name_tool", "-id", f"@rpath/{bundled}"]
    for dep in otool_deps(p):
        if dep in rewrite:
            cmd += ["-change", dep, rewrite[dep]]
    subprocess.run(cmd + [p], check=True, stderr=subprocess.DEVNULL)

print(f"    Bundled {len(name_to_real)} dylibs into Contents/Frameworks/")
PY

# Verify zero /opt/homebrew or /usr/local leaks remain
for f in "$BUNDLE/Contents/MacOS/$EXEC_NAME" "$BUNDLE/Contents/Frameworks/"*.dylib; do
  [ -e "$f" ] || continue
  if otool -L "$f" | tail -n +2 | grep -Eq '(/opt/homebrew|/usr/local)'; then
    echo "error: external dylib reference leaked in $f:" >&2
    otool -L "$f" | grep -E '(/opt/homebrew|/usr/local)' >&2
    exit 1
  fi
done

# 6. Codesign Frameworks -> Executable -> App Bundle
sign_bundle() {
  local id="$1"
  if compgen -G "$BUNDLE/Contents/Frameworks/*.dylib" >/dev/null; then
    if [ "$id" = "-" ]; then
      codesign --force --sign - "$BUNDLE/Contents/Frameworks/"*.dylib 2>/dev/null
    else
      codesign --force --timestamp=none --sign "$id" "$BUNDLE/Contents/Frameworks/"*.dylib 2>/dev/null
    fi
  fi
  if [ "$id" = "-" ]; then
    codesign --force --sign - "$BUNDLE/Contents/MacOS/$EXEC_NAME" 2>/dev/null
    codesign --force --deep --sign - "$BUNDLE" 2>/dev/null
  else
    codesign --force --timestamp=none --sign "$id" "$BUNDLE/Contents/MacOS/$EXEC_NAME" 2>/dev/null
    codesign --force --deep --timestamp=none --sign "$id" "$BUNDLE" 2>/dev/null
  fi
}

echo "==> Signing $APP_NAME.app (identity: $IDENTITY)..."
if ! sign_bundle "$IDENTITY"; then
  if [ "$IDENTITY" != "-" ]; then
    echo "    warning: Apple Development signing failed (keychain locked?); falling back to ad-hoc '-'" >&2
    IDENTITY="-"
    sign_bundle "-"
  else
    exit 1
  fi
fi

codesign --verify --deep --strict --verbose=2 "$BUNDLE"
echo "==> Built: $BUNDLE ($(du -sh "$BUNDLE" | awk '{print $1}'))"

# 7. Optional --install -> atomic swap into /Applications (or ~/Applications if not writable) + CLI symlink
if [ "$DO_INSTALL" = 1 ]; then
  if [ -n "${NORAMLMANGA_INSTALL_DIR:-}" ]; then
    INSTALL_DIR="$NORAMLMANGA_INSTALL_DIR"
  elif [ -w "/Applications" ]; then
    INSTALL_DIR="/Applications"
  else
    INSTALL_DIR="$HOME/Applications"
  fi
  mkdir -p "$INSTALL_DIR"
  INSTALLED="$INSTALL_DIR/$APP_NAME.app"
  STAGED="$INSTALL_DIR/.$APP_NAME.app.installing"

  if [ -e "$INSTALLED" ] || [ -L "$INSTALLED" ]; then
    EXISTING_ID="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$INSTALLED/Contents/Info.plist" 2>/dev/null || true)"
    if [ "$EXISTING_ID" != "$BUNDLE_ID" ]; then
      echo "error: refusing to overwrite $INSTALLED (CFBundleIdentifier=$EXISTING_ID != $BUNDLE_ID)" >&2
      exit 1
    fi
  fi

  echo "==> Installing to $INSTALLED..."
  rm -rf "$STAGED"
  /usr/bin/ditto "$BUNDLE" "$STAGED"

  if pgrep -f "$INSTALLED/Contents/MacOS/$EXEC_NAME" >/dev/null 2>&1; then
    pkill -TERM -f "$INSTALLED/Contents/MacOS/$EXEC_NAME" || true
    for _ in $(seq 1 20); do
      pgrep -f "$INSTALLED/Contents/MacOS/$EXEC_NAME" >/dev/null 2>&1 || break
      sleep 0.25
    done
  fi

  rm -rf "$INSTALLED"
  mv "$STAGED" "$INSTALLED"

  mkdir -p "$HOME/.local/bin"
  ln -sf "$INSTALLED/Contents/MacOS/$EXEC_NAME" "$HOME/.local/bin/$EXEC_NAME"
  echo "==> Installed: $INSTALLED"
  echo "==> CLI symlink: $HOME/.local/bin/$EXEC_NAME -> $INSTALLED/Contents/MacOS/$EXEC_NAME"

  if [ "$DO_OPEN" = 1 ]; then
    /usr/bin/open "$INSTALLED"
  fi
fi
