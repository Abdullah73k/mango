#!/usr/bin/env bash
# Build, sign, optionally notarize, and package Mango.app for macOS arm64 distribution.
#
# Usage:
#   scripts/release-macos.sh [--notarize] [--bundle-models] [--skip-build] [--out-dir DIR]
#
# Produces in <out-dir> (default: dist/release):
#   - Mango-<version>-macos-arm64.zip   (for in-app auto-updater)
#   - Mango-<version>-macos-arm64.dmg   (compressed UDZO with Applications symlink)
#   - SHA256SUMS.txt                    (verified by c/updater_macos.m)
#
# Environment variables:
#   MANGO_VERSION         Override CFBundleShortVersionString (default: package.blood)
#   MANGO_SIGN_IDENTITY   Developer ID Application identity (if unset, builds ad-hoc/local)
#   MANGO_SIGN_KEYCHAIN   Optional keychain holding MANGO_SIGN_IDENTITY
#   MANGO_NOTARY_KEY      App Store Connect .p8 API key path (for --notarize)
#   MANGO_NOTARY_KEY_ID   App Store Connect API Key ID (for --notarize)
#   MANGO_NOTARY_ISSUER   App Store Connect Issuer ID (for --notarize)
#   MANGO_NOTARY_PROFILE  Keychain notarytool profile alternative (for --notarize)
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
APP_NAME="Mango"
BUNDLE_ID="com.abdullah.mango"
EXEC_NAME="mango"
ENTITLEMENTS="$ROOT/packaging/mango.entitlements"

DO_NOTARIZE=0
BUNDLE_MODELS=0
SKIP_BUILD=0
OUT_DIR="$ROOT/dist/release"

while [ $# -gt 0 ]; do
  case "$1" in
    --notarize)      DO_NOTARIZE=1 ;;
    --bundle-models) BUNDLE_MODELS=1 ;;
    --skip-build)    SKIP_BUILD=1 ;;
    --out-dir)
      shift
      [ $# -gt 0 ] || { echo "error: --out-dir requires a path" >&2; exit 2; }
      OUT_DIR="$1"
      ;;
    -h|--help)
      sed -n '2,20p' "$0"
      exit 0
      ;;
    *)
      echo "error: unknown option: $1" >&2
      exit 2
      ;;
  esac
  shift
done

export PATH="$HOME/.blood/bin:$PATH"
VERSION="${MANGO_VERSION:-$(awk -F'"' '/^[[:space:]]*version:/ { print $2; exit }' "$ROOT/package.blood")}"
VERSION="${VERSION:-0.3.0}"

SIGN_IDENTITY="${MANGO_SIGN_IDENTITY:-}"
SIGN_KEYCHAIN="${MANGO_SIGN_KEYCHAIN:-}"

if [ "$DO_NOTARIZE" = 1 ]; then
  if [ -z "$SIGN_IDENTITY" ] || [ "$SIGN_IDENTITY" = "-" ]; then
    echo "error: --notarize requires MANGO_SIGN_IDENTITY set to a Developer ID Application identity" >&2
    exit 1
  fi
  if [ -z "${MANGO_NOTARY_PROFILE:-}" ] && {
    [ -z "${MANGO_NOTARY_KEY:-}" ] || [ -z "${MANGO_NOTARY_KEY_ID:-}" ] || [ -z "${MANGO_NOTARY_ISSUER:-}" ]
  }; then
    echo "error: --notarize requires either MANGO_NOTARY_PROFILE or MANGO_NOTARY_KEY + MANGO_NOTARY_KEY_ID + MANGO_NOTARY_ISSUER" >&2
    exit 1
  fi
fi

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$OUT_DIR"
OUT_DIR="$(CDPATH='' cd -- "$OUT_DIR" && pwd)"

# 1. Build Mango.app via scripts/build-app.sh
BUILD_ARGS=()
[ "$BUNDLE_MODELS" = 1 ] && BUILD_ARGS+=(--bundle-models)
[ "$SKIP_BUILD" = 1 ] && BUILD_ARGS+=(--skip-build)

if [ -n "$SIGN_IDENTITY" ]; then
  MANGO_VERSION="$VERSION" MANGO_SIGN_IDENTITY="$SIGN_IDENTITY" MANGO_SIGN_KEYCHAIN="$SIGN_KEYCHAIN" \
    "$ROOT/scripts/build-app.sh" ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}
else
  MANGO_VERSION="$VERSION" "$ROOT/scripts/build-app.sh" ${BUILD_ARGS[@]+"${BUILD_ARGS[@]}"}
fi

SRC_APP="$ROOT/dist/${APP_NAME}.app"
[ -d "$SRC_APP" ] || { echo "error: missing built bundle at $SRC_APP" >&2; exit 1; }

# Stage a clean copy in $WORK so dist/Mango.app is not mutated mid-notarization.
APP="$WORK/${APP_NAME}.app"
/usr/bin/ditto "$SRC_APP" "$APP"

ACTUAL_ID="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$APP/Contents/Info.plist")"
ACTUAL_VER="$(/usr/libexec/PlistBuddy -c 'Print :CFBundleShortVersionString' "$APP/Contents/Info.plist")"
[ "$ACTUAL_ID" = "$BUNDLE_ID" ] || { echo "error: unexpected CFBundleIdentifier: $ACTUAL_ID" >&2; exit 1; }
[ "$ACTUAL_VER" = "$VERSION" ] || { echo "error: unexpected CFBundleShortVersionString: $ACTUAL_VER != $VERSION" >&2; exit 1; }

# 2. Release inside-out signing (hardened runtime + secure timestamp, NO --deep)
sign_release() {
  local target="$1"
  shift
  local args=(--force --timestamp --options runtime --sign "$SIGN_IDENTITY")
  [ -n "$SIGN_KEYCHAIN" ] && args+=(--keychain "$SIGN_KEYCHAIN")
  /usr/bin/codesign "${args[@]}" "$@" "$target"
}

notarize_file() {
  local target="$1"
  if [ -n "${MANGO_NOTARY_PROFILE:-}" ]; then
    xcrun notarytool submit "$target" --keychain-profile "$MANGO_NOTARY_PROFILE" --wait --timeout 45m
  else
    xcrun notarytool submit "$target" \
      --key "$MANGO_NOTARY_KEY" \
      --key-id "$MANGO_NOTARY_KEY_ID" \
      --issuer "$MANGO_NOTARY_ISSUER" \
      --wait --timeout 45m
  fi
}

if [ -n "$SIGN_IDENTITY" ] && [ "$SIGN_IDENTITY" != "-" ]; then
  echo "==> Release-signing $APP_NAME.app (hardened runtime, timestamp, inside-out)..."
  if [ -d "$APP/Contents/Frameworks" ]; then
    while IFS= read -r -d '' dylib; do
      sign_release "$dylib"
    done < <(find "$APP/Contents/Frameworks" -type f -name '*.dylib' -print0 | LC_ALL=C sort -z)
  fi
  sign_release "$APP/Contents/MacOS/$EXEC_NAME" --identifier "$BUNDLE_ID" --entitlements "$ENTITLEMENTS"
  sign_release "$APP" --identifier "$BUNDLE_ID" --entitlements "$ENTITLEMENTS"
fi

echo "==> Verifying bundle signature..."
/usr/bin/codesign --verify --deep --strict --verbose=2 "$APP"

# 3. Optional notarization + stapling of .app BEFORE zipping/DMG (exact Hex pattern)
if [ "$DO_NOTARIZE" = 1 ]; then
  echo "==> Notarizing $APP_NAME.app..."
  /usr/bin/ditto -c -k --sequesterRsrc --keepParent "$APP" "$WORK/notarize-app.zip"
  notarize_file "$WORK/notarize-app.zip"
  xcrun stapler staple "$APP"
  xcrun stapler validate "$APP"
fi

ZIP_NAME="${APP_NAME}-${VERSION}-macos-arm64.zip"
DMG_NAME="${APP_NAME}-${VERSION}-macos-arm64.dmg"
ZIP_OUT="$OUT_DIR/$ZIP_NAME"
DMG_OUT="$OUT_DIR/$DMG_NAME"
SUMS_OUT="$OUT_DIR/SHA256SUMS.txt"

rm -f "$ZIP_OUT" "$DMG_OUT" "$SUMS_OUT"

# 4. Create auto-updater ZIP
echo "==> Creating $ZIP_NAME..."
/usr/bin/ditto -c -k --sequesterRsrc --keepParent "$APP" "$ZIP_OUT"

# 5. Create compressed UDZO DMG with Applications symlink + volume icon
echo "==> Creating $DMG_NAME..."
DMG_STAGE="$WORK/dmg-staging"
mkdir -p "$DMG_STAGE"
/usr/bin/ditto "$APP" "$DMG_STAGE/${APP_NAME}.app"
ln -s /Applications "$DMG_STAGE/Applications"
if [ -f "$ROOT/assets/AppIcon.icns" ]; then
  cp "$ROOT/assets/AppIcon.icns" "$DMG_STAGE/.VolumeIcon.icns"
  if command -v SetFile >/dev/null 2>&1; then
    SetFile -a C "$DMG_STAGE" 2>/dev/null || true
  fi
fi

# Retry hdiutil to handle intermittent macOS runner "Resource busy" failures.
for attempt in 1 2 3 4 5; do
  if hdiutil create -volname "$APP_NAME" -srcfolder "$DMG_STAGE" -ov -format UDZO -fs APFS "$DMG_OUT"; then
    break
  fi
  if [ "$attempt" -eq 5 ]; then
    echo "error: hdiutil create failed after 5 attempts" >&2
    exit 1
  fi
  echo "hdiutil create failed (attempt $attempt); retrying in 10s..." >&2
  rm -f "$DMG_OUT"
  sleep 10
done

echo "==> Verifying $DMG_NAME mounts and contains signed $APP_NAME.app..."
DMG_MNT="$WORK/dmg-verify"
mkdir -p "$DMG_MNT"
hdiutil attach "$DMG_OUT" -nobrowse -readonly -mountpoint "$DMG_MNT" >/dev/null
if [ ! -d "$DMG_MNT/${APP_NAME}.app" ] || [ ! -L "$DMG_MNT/Applications" ]; then
  hdiutil detach "$DMG_MNT" -force >/dev/null 2>&1 || true
  echo "error: DMG verification failed (missing ${APP_NAME}.app or Applications symlink)" >&2
  exit 1
fi
/usr/bin/codesign --verify --deep --strict "$DMG_MNT/${APP_NAME}.app"
hdiutil detach "$DMG_MNT" >/dev/null || hdiutil detach "$DMG_MNT" -force >/dev/null

if [ -n "$SIGN_IDENTITY" ] && [ "$SIGN_IDENTITY" != "-" ]; then
  echo "==> Signing $DMG_NAME..."
  args=(--force --timestamp --sign "$SIGN_IDENTITY")
  [ -n "$SIGN_KEYCHAIN" ] && args+=(--keychain "$SIGN_KEYCHAIN")
  /usr/bin/codesign "${args[@]}" "$DMG_OUT"
fi

if [ "$DO_NOTARIZE" = 1 ]; then
  echo "==> Notarizing $DMG_NAME..."
  notarize_file "$DMG_OUT"
  xcrun stapler staple "$DMG_OUT"
  xcrun stapler validate "$DMG_OUT"
fi

# 6. Write SHA256SUMS.txt matching c/updater_macos.m verification format
echo "==> Writing SHA256SUMS.txt..."
(
  cd "$OUT_DIR"
  /usr/bin/shasum -a 256 "$ZIP_NAME" "$DMG_NAME" > SHA256SUMS.txt
)

cat "$SUMS_OUT"
ls -lh "$ZIP_OUT" "$DMG_OUT" "$SUMS_OUT"
echo "==> Release artifacts ready in $OUT_DIR"
