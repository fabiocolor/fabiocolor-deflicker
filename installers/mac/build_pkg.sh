#!/bin/bash
set -euo pipefail
# Build the macOS installer from the release plugin and CLI archives.
#   bash installers/mac/build_pkg.sh <version> <dist folder>
# <dist> holds FabiocolorDeflicker-<version>-macos-arm64.zip and
# FabiocolorDeflickerCLI-<version>-macos-arm64.tar.gz; the .pkg is written there.
# Set FCD_PKG_SIGN_IDENTITY to a "Developer ID Installer" identity to sign.
VERSION="$1"
DIST="$(cd "$2" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
WORK="$(mktemp -d "${TMPDIR:-/tmp}/fcd-pkg.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT

mkdir -p "$WORK/plugin-root/Library/OFX/Plugins" "$WORK/cli-root/usr/local" "$WORK/unpack" "$WORK/scripts-plugin" "$WORK/scripts-cli"
ditto -x -k "$DIST/FabiocolorDeflicker-$VERSION-macos-arm64.zip" "$WORK/unpack"
ditto "$WORK/unpack/FabiocolorDeflicker.ofx.bundle" "$WORK/plugin-root/Library/OFX/Plugins/FabiocolorDeflicker.ofx.bundle"
tar -xzf "$DIST/FabiocolorDeflickerCLI-$VERSION-macos-arm64.tar.gz" -C "$WORK/unpack"
ditto "$WORK/unpack/FabiocolorDeflickerCLI-$VERSION-macos-arm64" "$WORK/cli-root/usr/local/fabiocolor-deflicker"
xattr -cr "$WORK/plugin-root" "$WORK/cli-root"

perl -pe 's/\r$//' "$HERE/scripts/preinstall-plugin" > "$WORK/scripts-plugin/preinstall"
perl -pe 's/\r$//' "$HERE/scripts/postinstall-cli" > "$WORK/scripts-cli/postinstall"
chmod +x "$WORK/scripts-plugin/preinstall" "$WORK/scripts-cli/postinstall"

# Install exactly at the given paths: never "upgrade" a bundle found elsewhere on the disk.
COMPONENTS="$WORK/components.plist"
pkgbuild --analyze --root "$WORK/plugin-root" "$COMPONENTS"
for key in BundleIsRelocatable BundleIsVersionChecked; do
  /usr/libexec/PlistBuddy -c "Delete :0:$key" "$COMPONENTS" >/dev/null 2>&1 || true
  /usr/libexec/PlistBuddy -c "Add :0:$key bool false" "$COMPONENTS"
done
pkgbuild --root "$WORK/plugin-root" --component-plist "$COMPONENTS" --identifier com.fabiocolor.FabiocolorDeflicker \
  --version "$VERSION" --scripts "$WORK/scripts-plugin" "$WORK/FabiocolorDeflicker-plugin.pkg"
pkgbuild --root "$WORK/cli-root" --identifier com.fabiocolor.FabiocolorDeflicker.cli \
  --version "$VERSION" --scripts "$WORK/scripts-cli" "$WORK/FabiocolorDeflicker-cli.pkg"

sed -E "s/version=\"[0-9]+\.[0-9]+\.[0-9]+\"/version=\"$VERSION\"/g" "$HERE/distribution.xml" > "$WORK/distribution.xml"
SIGN=()
if [ -n "${FCD_PKG_SIGN_IDENTITY:-}" ]; then SIGN=(--sign "$FCD_PKG_SIGN_IDENTITY"); fi
OUT="$DIST/FabiocolorDeflicker-$VERSION-macos.pkg"
[ ! -e "$OUT" ] || { echo "$OUT exists" >&2; exit 1; }
productbuild --distribution "$WORK/distribution.xml" --resources "$HERE" --package-path "$WORK" ${SIGN[@]+"${SIGN[@]}"} "$OUT"
echo "Built: $OUT"
