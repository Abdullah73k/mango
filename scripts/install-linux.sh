#!/usr/bin/env bash
# Build and install NoramlManga for Linux desktops (XDG .desktop + hicolor icon + systemd user service).
set -euo pipefail

ROOT="$(CDPATH='' cd -- "$(dirname -- "$0")/.." && pwd)"
export PATH="$HOME/.blood/bin:$PATH"

mkdir -p \
  "$HOME/.local/bin" \
  "$HOME/.local/share/applications" \
  "$HOME/.local/share/icons/hicolor/512x512/apps" \
  "$HOME/.config/systemd/user"

echo "==> Building release binary..."
(cd "$ROOT" && blood build --release -o "$HOME/.local/bin/noramlmanga")
chmod 0755 "$HOME/.local/bin/noramlmanga"

if [ -f "$ROOT/assets/icon_1024.png" ]; then
  cp "$ROOT/assets/icon_1024.png" "$HOME/.local/share/icons/hicolor/512x512/apps/noramlmanga.png"
fi

sed "s|@NORAMLMANGA_BIN@|$HOME/.local/bin/noramlmanga|g" \
  "$ROOT/packaging/noramlmanga.desktop" > "$HOME/.local/share/applications/noramlmanga.desktop"

cp "$ROOT/packaging/noramlmanga.service" "$HOME/.config/systemd/user/noramlmanga.service"

if command -v update-desktop-database >/dev/null 2>&1; then
  update-desktop-database "$HOME/.local/share/applications" 2>/dev/null || true
fi
if command -v systemctl >/dev/null 2>&1; then
  systemctl --user daemon-reload 2>/dev/null || true
fi

echo "==> Installed: $HOME/.local/bin/noramlmanga"
