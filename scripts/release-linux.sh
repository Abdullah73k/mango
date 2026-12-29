#!/usr/bin/env bash
# Build and package self-contained Linux installers (.deb + .tar.gz + SHA256SUMS.txt) for Mango.
#
# Usage:
#   scripts/release-linux.sh [--skip-build] [--out-dir DIR] [--arch x86_64|arm64]
#
# Produces in <out-dir> (default: dist/release):
#   - Mango-<version>-linux-<arch>.tar.gz  (portable bundle with install.sh + libonnxruntime.so)
#   - Mango-<version>-linux-<arch>.deb     (Debian/Ubuntu package when dpkg-deb is available)
#   - SHA256SUMS.txt
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
APP_NAME="Mango"
EXEC_NAME="mango"

SKIP_BUILD=0
OUT_DIR="$ROOT/dist/release"
ARCH_OVERRIDE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --skip-build) SKIP_BUILD=1 ;;
    --out-dir)
      shift
      [ $# -gt 0 ] || { echo "error: --out-dir requires a path" >&2; exit 2; }
      OUT_DIR="$1"
      ;;
    --arch)
      shift
      [ $# -gt 0 ] || { echo "error: --arch requires x86_64 or arm64" >&2; exit 2; }
      ARCH_OVERRIDE="$1"
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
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

UNAME_ARCH="${ARCH_OVERRIDE:-$(uname -m)}"
case "$UNAME_ARCH" in
  x86_64|amd64)   PKG_ARCH="x86_64"; DEB_ARCH="amd64" ;;
  aarch64|arm64)  PKG_ARCH="arm64";  DEB_ARCH="arm64" ;;
  *) echo "error: unsupported Linux architecture: $UNAME_ARCH" >&2; exit 1 ;;
esac

WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$OUT_DIR" "$ROOT/dist"
OUT_DIR="$(CDPATH='' cd -- "$OUT_DIR" && pwd)"
BUILT_BIN="$ROOT/dist/${EXEC_NAME}.linux-${PKG_ARCH}"

if [ "$SKIP_BUILD" = 0 ]; then
  command -v blood >/dev/null 2>&1 || { echo "error: 'blood' toolchain not found in PATH" >&2; exit 1; }
  echo "==> Building release binary ($APP_NAME $VERSION linux-$PKG_ARCH)..."
  (cd "$ROOT" && blood build --release -o "$BUILT_BIN")
else
  [ -x "$BUILT_BIN" ] || BUILT_BIN="$ROOT/$EXEC_NAME"
  [ -x "$BUILT_BIN" ] || { echo "error: missing built binary at $BUILT_BIN" >&2; exit 1; }
fi

# Locate bundled shared libraries (libonnxruntime.so* + libwgpu_native.so*) so end users need zero extra installs
BUNDLED_LIBS=()
for libdir in "${MANGO_ORT_LIB_DIR:-}" /usr/local/lib /usr/lib /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu; do
  [ -n "$libdir" ] && [ -d "$libdir" ] || continue
  while IFS= read -r -d '' f; do
    BUNDLED_LIBS+=("$f")
  done < <(find "$libdir" -maxdepth 1 \( -type f -o -type l \) \( -name 'libonnxruntime.so*' -o -name 'libwgpu_native.so*' \) -print0 2>/dev/null)
  [ "${#BUNDLED_LIBS[@]}" -gt 0 ] && break
done

# 1. Build portable .tar.gz bundle
TAR_ROOT="$WORK/mango-${VERSION}-linux-${PKG_ARCH}"
mkdir -p \
  "$TAR_ROOT/bin" \
  "$TAR_ROOT/lib" \
  "$TAR_ROOT/share/applications" \
  "$TAR_ROOT/share/icons/hicolor/512x512/apps" \
  "$TAR_ROOT/share/systemd/user" \
  "$TAR_ROOT/scripts"

cp "$BUILT_BIN" "$TAR_ROOT/bin/$EXEC_NAME"
chmod 0755 "$TAR_ROOT/bin/$EXEC_NAME"

if [ "${#BUNDLED_LIBS[@]}" -gt 0 ]; then
  cp -a "${BUNDLED_LIBS[@]}" "$TAR_ROOT/lib/"
fi

if command -v patchelf >/dev/null 2>&1; then
  patchelf --set-rpath '$ORIGIN/../lib' "$TAR_ROOT/bin/$EXEC_NAME"
fi

[ -f "$ROOT/assets/icon_1024.png" ] && cp "$ROOT/assets/icon_1024.png" "$TAR_ROOT/share/icons/hicolor/512x512/apps/mango.png"
cp "$ROOT/packaging/mango.desktop" "$TAR_ROOT/share/applications/mango.desktop"
cp "$ROOT/packaging/mango.service" "$TAR_ROOT/share/systemd/user/mango.service"
cp "$ROOT/scripts/fetch_models.sh" "$TAR_ROOT/scripts/fetch_models.sh"
chmod 0755 "$TAR_ROOT/scripts/fetch_models.sh"

cat > "$TAR_ROOT/install.sh" <<'EOF'
#!/usr/bin/env bash
set -euo pipefail
HERE="$(CDPATH='' cd -- "$(dirname -- "$0")" && pwd)"
PREFIX="${PREFIX:-$HOME/.local}"
mkdir -p \
  "$PREFIX/bin" \
  "$PREFIX/lib/mango" \
  "$PREFIX/share/applications" \
  "$PREFIX/share/icons/hicolor/512x512/apps" \
  "$HOME/.config/systemd/user"
cp "$HERE/bin/mango" "$PREFIX/bin/mango"
chmod 0755 "$PREFIX/bin/mango"
if compgen -G "$HERE/lib/*.so*" >/dev/null; then
  cp -a "$HERE/lib/"*.so* "$PREFIX/lib/mango/"
  if command -v patchelf >/dev/null 2>&1; then
    patchelf --set-rpath '$ORIGIN/../lib/mango' "$PREFIX/bin/mango"
  fi
fi
cp "$HERE/share/icons/hicolor/512x512/apps/mango.png" "$PREFIX/share/icons/hicolor/512x512/apps/mango.png"
sed "s|@MANGO_BIN@|$PREFIX/bin/mango|g" "$HERE/share/applications/mango.desktop" > "$PREFIX/share/applications/mango.desktop"
cp "$HERE/share/systemd/user/mango.service" "$HOME/.config/systemd/user/mango.service"
command -v update-desktop-database >/dev/null 2>&1 && update-desktop-database "$PREFIX/share/applications" 2>/dev/null || true
echo "Installed Mango to $PREFIX/bin/mango"
echo "Run $HERE/scripts/fetch_models.sh once to download the AI detection models."
EOF
chmod 0755 "$TAR_ROOT/install.sh"

TAR_NAME="${APP_NAME}-${VERSION}-linux-${PKG_ARCH}.tar.gz"
TAR_OUT="$OUT_DIR/$TAR_NAME"
rm -f "$TAR_OUT"
echo "==> Creating $TAR_NAME..."
tar -czf "$TAR_OUT" -C "$WORK" "mango-${VERSION}-linux-${PKG_ARCH}"

ARTIFACTS=("$TAR_NAME")

# 2. Build native Debian/Ubuntu .deb package when dpkg-deb is available
if command -v dpkg-deb >/dev/null 2>&1; then
  DEB_ROOT="$WORK/deb-root"
  mkdir -p \
    "$DEB_ROOT/DEBIAN" \
    "$DEB_ROOT/usr/bin" \
    "$DEB_ROOT/usr/lib/mango" \
    "$DEB_ROOT/usr/share/applications" \
    "$DEB_ROOT/usr/share/icons/hicolor/512x512/apps" \
    "$DEB_ROOT/usr/share/mango" \
    "$DEB_ROOT/usr/lib/systemd/user"

  cp "$BUILT_BIN" "$DEB_ROOT/usr/bin/$EXEC_NAME"
  chmod 0755 "$DEB_ROOT/usr/bin/$EXEC_NAME"

  if [ "${#BUNDLED_LIBS[@]}" -gt 0 ]; then
    cp -a "${BUNDLED_LIBS[@]}" "$DEB_ROOT/usr/lib/mango/"
  fi

  if command -v patchelf >/dev/null 2>&1; then
    patchelf --set-rpath '/usr/lib/mango' "$DEB_ROOT/usr/bin/$EXEC_NAME"
  fi

  [ -f "$ROOT/assets/icon_1024.png" ] && cp "$ROOT/assets/icon_1024.png" "$DEB_ROOT/usr/share/icons/hicolor/512x512/apps/mango.png"
  sed "s|@MANGO_BIN@|/usr/bin/mango|g" "$ROOT/packaging/mango.desktop" > "$DEB_ROOT/usr/share/applications/mango.desktop"
  sed "s|%h/.local/bin/mango|/usr/bin/mango|g" "$ROOT/packaging/mango.service" > "$DEB_ROOT/usr/lib/systemd/user/mango.service"
  cp "$ROOT/scripts/fetch_models.sh" "$DEB_ROOT/usr/share/mango/fetch_models.sh"
  chmod 0755 "$DEB_ROOT/usr/share/mango/fetch_models.sh"

  INSTALLED_KB="$(du -sk "$DEB_ROOT/usr" | awk '{print $1}')"
  cat > "$DEB_ROOT/DEBIAN/control" <<CONTROL
Package: mango
Version: ${VERSION}
Section: utils
Priority: optional
Architecture: ${DEB_ARCH}
Installed-Size: ${INSTALLED_KB}
Maintainer: Abdullah73k <https://github.com/Abdullah73k/mango>
Description: Local manga privacy shield
 Mango detects and blurs explicit manga body parts locally on your device
 while keeping speech bubbles, faces, and surrounding panels readable.
CONTROL

  cat > "$DEB_ROOT/DEBIAN/postinst" <<'POSTINST'
#!/bin/sh
set -e
if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database /usr/share/applications >/dev/null 2>&1 || true
fi
if command -v gtk-update-icon-cache >/dev/null 2>&1; then
  gtk-update-icon-cache -q /usr/share/icons/hicolor >/dev/null 2>&1 || true
fi
POSTINST
  chmod 0755 "$DEB_ROOT/DEBIAN/postinst"

  DEB_NAME="${APP_NAME}-${VERSION}-linux-${PKG_ARCH}.deb"
  DEB_OUT="$OUT_DIR/$DEB_NAME"
  rm -f "$DEB_OUT"
  echo "==> Creating $DEB_NAME..."
  dpkg-deb --root-owner-group --build "$DEB_ROOT" "$DEB_OUT"
  ARTIFACTS+=("$DEB_NAME")
fi

# 3. Write SHA256SUMS.txt
echo "==> Writing SHA256SUMS.txt..."
(
  cd "$OUT_DIR"
  sha256sum "${ARTIFACTS[@]}" > SHA256SUMS.txt
)
cat "$OUT_DIR/SHA256SUMS.txt"
ls -lh "$OUT_DIR"
echo "==> Linux release artifacts ready in $OUT_DIR"
