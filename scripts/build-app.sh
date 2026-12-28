#!/usr/bin/env bash
# Build self-contained Mango.app for macOS with permanent zero-prompt local signing.
# Usage:
#   scripts/build-app.sh [--install] [--open] [--bundle-models] [--skip-build] [--agent-only] [--test-build]
#
# Environment overrides:
#   MANGO_SIGN_IDENTITY     Codesign identity (default: auto-setup permanent local Mango keychain!)
#   MANGO_SIGN_KEYCHAIN     Keychain path for signing identity
#   MANGO_VERSION           CFBundleShortVersionString (default: parsed from package.blood)
#   MANGO_BUILD_NUMBER      CFBundleVersion (default: git rev-list --count HEAD)
#   MANGO_MODELS            Models dir when --bundle-models is passed
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
APP_NAME="Mango"
BUNDLE_ID="com.abdullah.mango"
EXEC_NAME="mango"

DO_INSTALL=0
DO_OPEN=0
BUNDLE_MODELS=0
SKIP_BUILD=0
AGENT_ONLY=0
TEST_BUILD=0

while [ $# -gt 0 ]; do
  case "$1" in
    --install)       DO_INSTALL=1 ;;
    --open)          DO_OPEN=1 ;;
    --bundle-models) BUNDLE_MODELS=1 ;;
    --skip-build)    SKIP_BUILD=1 ;;
    --agent-only)    AGENT_ONLY=1 ;;
    --test-build)    TEST_BUILD=1 ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

# Following Anomaly Hex: isolate ad-hoc test builds under a separate bundle ID
# so throwaway builds NEVER corrupt the installed Mango.app Screen Recording TCC grant.
if [ "$TEST_BUILD" = 1 ]; then
  APP_NAME="Mango Test"
  BUNDLE_ID="com.abdullah.mango.test"
  IDENTITY="-"
  SIGN_KEYCHAIN=""
  SIGN_IS_SELF_SIGNED=0
else
  LOCAL_KC="$HOME/Library/Keychains/mango-signing.keychain-db"
  LOCAL_PASS_FILE="$HOME/.config/mango/signing-keychain-pass"
  LOCAL_SHA1_FILE="$HOME/.config/mango/signing-cert-sha1"
  SIGN_IS_SELF_SIGNED=0

  if [ -n "${MANGO_SIGN_IDENTITY:-}" ]; then
    IDENTITY="$MANGO_SIGN_IDENTITY"
    SIGN_KEYCHAIN="${MANGO_SIGN_KEYCHAIN:-}"
  else
    # Ensure our isolated, zero-prompt 10-year local signing keychain exists
    if [ ! -f "$LOCAL_KC" ] || [ ! -f "$LOCAL_PASS_FILE" ] || [ ! -f "$LOCAL_SHA1_FILE" ]; then
      "$ROOT/scripts/setup-local-signing.sh"
    fi
    security unlock-keychain -p "$(cat "$LOCAL_PASS_FILE")" "$LOCAL_KC"
    IDENTITY="$(cat "$LOCAL_SHA1_FILE")"
    SIGN_KEYCHAIN="$LOCAL_KC"
    SIGN_IS_SELF_SIGNED=1
  fi
fi

export PATH="$HOME/.blood/bin:$PATH"
VERSION="${MANGO_VERSION:-$(awk -F'"' '/^[[:space:]]*version:/ { print $2; exit }' "$ROOT/package.blood")}"
VERSION="${VERSION:-0.3.0}"
BUILD_NUMBER="${MANGO_BUILD_NUMBER:-$(git -C "$ROOT" rev-list --count HEAD 2>/dev/null || echo 1)}"
LSUI_VAL="false"
[ "$AGENT_ONLY" = 1 ] && LSUI_VAL="true"

OUT_DIR="$ROOT/dist"
BUNDLE="$OUT_DIR/$APP_NAME.app"
BUILT_BIN="$OUT_DIR/$EXEC_NAME.release"

mkdir -p "$OUT_DIR"
# Clean up retired NoramlManga legacy bundle if present
rm -rf "$OUT_DIR/NoramlManga.app"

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

# 2. Ensure AppIcon.icns exists
if [ ! -f "$ROOT/assets/AppIcon.icns" ]; then
  echo "error: missing $ROOT/assets/AppIcon.icns" >&2
  exit 1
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
for icon in logo_128.png menubar-idle@2x.png menubar-active@2x.png; do
  [ -f "$ROOT/assets/$icon" ] && cp "$ROOT/assets/$icon" "$BUNDLE/Contents/Resources/icons/$icon"
done
[ -f "$ROOT/LICENSE" ] && cp "$ROOT/LICENSE" "$BUNDLE/Contents/Resources/LICENSE"

if [ "$BUNDLE_MODELS" = 1 ]; then
  MODELS_SRC="${MANGO_MODELS:-$HOME/.cache/mango/models}"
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
  <key>NSScreenCaptureUsageDescription</key><string>Mango reads screen frames locally to blur explicit manga panels in real time. Everything stays on this Mac.</string>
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

# 6. Inside-out codesign WITHOUT --deep (Anomaly Hex & Spaceman pattern)
sign_items() {
  if [ "$IDENTITY" = "-" ]; then
    codesign --force --sign - "$@" 2>/dev/null
  else
    local kc_args=()
    [ -n "${SIGN_KEYCHAIN:-}" ] && kc_args=(--keychain "$SIGN_KEYCHAIN")
    codesign --force --timestamp=none "${kc_args[@]}" --sign "$IDENTITY" "$@" 2>/dev/null
  fi
}

sign_bundle() {
  if compgen -G "$BUNDLE/Contents/Frameworks/*.dylib" >/dev/null; then
    # Sign all bundled dylibs in one codesign invocation (10x faster than 86 sequential spawns)
    sign_items "$BUNDLE/Contents/Frameworks/"*.dylib
  fi
  local dr_args=()
  if [ "$SIGN_IS_SELF_SIGNED" = 1 ]; then
    # Self-signed local cert: pin exact leaf SHA-1 so Designated Requirement is
    # 100% permanent across every rebuild (macOS TCC never invalidates on update!)
    dr_args=(--requirements "=designated => identifier \"$BUNDLE_ID\" and certificate leaf = H\"$IDENTITY\"")
  fi
  sign_items --identifier "$BUNDLE_ID" "${dr_args[@]}" "$BUNDLE/Contents/MacOS/$EXEC_NAME"
  sign_items --identifier "$BUNDLE_ID" "${dr_args[@]}" "$BUNDLE"
}

echo "==> Signing $APP_NAME.app (identity: $IDENTITY)..."
sign_bundle
codesign --verify --deep --strict --verbose=2 "$BUNDLE"
echo "==> Built: $BUNDLE ($(du -sh "$BUNDLE" | awk '{print $1}'))"

# 7. Optional --install -> rollback-safe swap into ~/Applications (or /Applications) + CLI symlink
if [ "$DO_INSTALL" = 1 ]; then
  if [ -n "${MANGO_INSTALL_DIR:-}" ]; then
    INSTALL_DIR="$MANGO_INSTALL_DIR"
  elif [ -d "$HOME/Applications/$APP_NAME.app" ] || [ ! -w "/Applications" ]; then
    INSTALL_DIR="$HOME/Applications"
  else
    INSTALL_DIR="/Applications"
  fi
  mkdir -p "$INSTALL_DIR"
  INSTALLED="$INSTALL_DIR/$APP_NAME.app"
  STAGED="$INSTALL_DIR/.$APP_NAME.app.installing"
  BACKUP="$INSTALL_DIR/.$APP_NAME.app.previous"

  if [ -e "$INSTALLED" ] || [ -L "$INSTALLED" ]; then
    EXISTING_ID="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$INSTALLED/Contents/Info.plist" 2>/dev/null || true)"
    if [ "$EXISTING_ID" != "$BUNDLE_ID" ]; then
      echo "error: refusing to overwrite $INSTALLED (CFBundleIdentifier=$EXISTING_ID != $BUNDLE_ID)" >&2
      exit 1
    fi
  fi

  echo "==> Installing to $INSTALLED..."
  # Ask any running Mango to quit cleanly before swap
  if [ "$TEST_BUILD" = 0 ] && [ -x "$HOME/.local/bin/mango" ]; then
    "$HOME/.local/bin/mango" quit >/dev/null 2>&1 || true
  fi
  pkill -TERM -f "/$APP_NAME.app/Contents/MacOS/$EXEC_NAME" 2>/dev/null || true
  sleep 0.3

  rm -rf "$STAGED" "$BACKUP"
  ditto "$BUNDLE" "$STAGED"
  codesign --verify --deep --strict "$STAGED" >/dev/null

  if [ -e "$INSTALLED" ]; then
    mv "$INSTALLED" "$BACKUP"
  fi
  if ! mv "$STAGED" "$INSTALLED"; then
    [ -e "$BACKUP" ] && mv "$BACKUP" "$INSTALLED"
    echo "error: failed swapping $STAGED into $INSTALLED (rolled back)" >&2
    exit 1
  fi
  rm -rf "$BACKUP"

  # Remove stale legacy app/symlink if present
  rm -rf "$HOME/Applications/NoramlManga.app" "$HOME/.local/bin/noramlmanga"

  if [ "$TEST_BUILD" = 0 ]; then
    mkdir -p "$HOME/.local/bin"
    ln -sfn "$INSTALLED/Contents/MacOS/$EXEC_NAME" "$HOME/.local/bin/$EXEC_NAME"
    echo "==> CLI symlink: $HOME/.local/bin/$EXEC_NAME -> $INSTALLED/Contents/MacOS/$EXEC_NAME"
  fi
  echo "==> Installed: $INSTALLED"
fi

if [ "$DO_OPEN" = 1 ]; then
  TARGET="${INSTALLED:-$BUNDLE}"
  echo "==> Launching $TARGET..."
  open "$TARGET"
fi
