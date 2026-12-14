#!/bin/sh
# Build the Linux installer tarball from the release plugin and CLI archives.
#   sh installers/linux/build_tarball.sh <version> <dist folder>
set -eu
VERSION=$1
DIST=$(cd "$2" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
WORK=$(mktemp -d)
trap 'rm -rf "$WORK"' EXIT
NAME="FabiocolorDeflicker-$VERSION-linux-x86_64"
mkdir -p "$WORK/$NAME" "$WORK/unpack"
(cd "$WORK/unpack" && unzip -q "$DIST/FabiocolorDeflicker-$VERSION-linux-x64.zip" && tar -xzf "$DIST/FabiocolorDeflickerCLI-$VERSION-linux-x64.tar.gz")
cp -R "$WORK/unpack/FabiocolorDeflicker.ofx.bundle" "$WORK/$NAME/"
cp -R "$WORK/unpack/FabiocolorDeflickerCLI-$VERSION-linux-x64" "$WORK/$NAME/cli"
cp "$ROOT/LICENSE" "$HERE/install.sh" "$WORK/$NAME/"
chmod +x "$WORK/$NAME/install.sh"
OUT="$DIST/$NAME.tar.gz"
if [ -e "$OUT" ]; then echo "$OUT exists" >&2; exit 1; fi
tar -C "$WORK" -czf "$OUT" "$NAME"
echo "Built: $OUT"
