#!/usr/bin/env bash
# Build and install Mango for Linux desktops (XDG .desktop + hicolor icon + systemd user service).
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
export PATH="$HOME/.blood/bin:$PATH"

mkdir -p \
  "$HOME/.local/bin" \
  "$HOME/.local/share/applications" \
  "$HOME/.local/share/icons/hicolor/512x512/apps" \
  "$HOME/.config/systemd/user"

echo "==> Building release binary..."
(cd "$ROOT" && blood build --release -o "$HOME/.local/bin/mango")
chmod 0755 "$HOME/.local/bin/mango"

if [ -f "$ROOT/assets/icon_1024.png" ]; then
  cp "$ROOT/assets/icon_1024.png" "$HOME/.local/share/icons/hicolor/512x512/apps/mango.png"
fi

sed "s|@MANGO_BIN@|$HOME/.local/bin/mango|g" \
  "$ROOT/packaging/mango.desktop" > "$HOME/.local/share/applications/mango.desktop"

cp "$ROOT/packaging/mango.service" "$HOME/.config/systemd/user/mango.service"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
fi
if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload 2>/dev/null || true
fi

echo "==> Installed: $HOME/.local/bin/mango"
