#!/bin/sh
# Fabiocolor Deflicker for Linux: install (default) or uninstall.
#   sudo ./install.sh                OFX effect to /usr/OFX/Plugins, command line to /opt/fabiocolor-deflicker
#   sudo ./install.sh --plugin-only  OFX effect only
#   sudo ./install.sh --uninstall
# Without sudo the OFX effect goes to ~/OFX/Plugins (point your host there with
# OFX_PLUGIN_PATH=$HOME/OFX/Plugins) and the command line to ~/.local/share,
# linked from ~/.local/bin.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
BUNDLE=FabiocolorDeflicker.ofx.bundle
if [ "$(id -u)" = 0 ]; then
  OFX_DIR=/usr/OFX/Plugins; CLI_DIR=/opt/fabiocolor-deflicker; BIN_DIR=/usr/local/bin
else
  OFX_DIR="$HOME/OFX/Plugins"; CLI_DIR="$HOME/.local/share/fabiocolor-deflicker"; BIN_DIR="$HOME/.local/bin"
fi

if [ "${1:-}" = "--uninstall" ]; then
  rm -rf "$OFX_DIR/$BUNDLE" "$CLI_DIR"
  if [ -L "$BIN_DIR/fabiocolor-deflicker" ]; then rm -f "$BIN_DIR/fabiocolor-deflicker"; fi
  echo "Fabiocolor Deflicker uninstalled."
  exit 0
fi

mkdir -p "$OFX_DIR"
rm -rf "$OFX_DIR/$BUNDLE"
cp -R "$HERE/$BUNDLE" "$OFX_DIR/"
echo "OFX effect installed to $OFX_DIR/$BUNDLE"
if [ "${1:-}" != "--plugin-only" ]; then
  rm -rf "$CLI_DIR"
  mkdir -p "$(dirname "$CLI_DIR")" "$BIN_DIR"
  cp -R "$HERE/cli" "$CLI_DIR"
  ln -sfn "$CLI_DIR/fabiocolor-deflicker" "$BIN_DIR/fabiocolor-deflicker"
  echo "Command line installed to $CLI_DIR, linked from $BIN_DIR/fabiocolor-deflicker"
fi
echo "Restart your OFX host (DaVinci Resolve, Nuke and others)."
