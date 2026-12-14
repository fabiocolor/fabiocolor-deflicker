# Install on macOS

macOS 13 or later on Apple silicon. The plugin renders with Metal. Intel Macs
are not supported.

## Installer

1. Quit your OFX host.
2. Download `FabiocolorDeflicker-<version>-macos.pkg` from the
   [releases page](https://github.com/fabiocolor/fabiocolor-deflicker/releases)
   and open it. The package is unsigned, so macOS blocks it the first time:
   - macOS 15 and later: System Settings → Privacy & Security → **Open Anyway**.
   - macOS 14 and earlier: right-click the `.pkg` → **Open** → **Open**.

   Or clear the quarantine flag in Terminal:

   ```sh
   xattr -dr com.apple.quarantine ~/Downloads/FabiocolorDeflicker-<version>-macos.pkg
   ```

3. Keep **Command line** ticked to install `fabiocolor-deflicker` in
   `/usr/local/fabiocolor-deflicker`, linked from `/usr/local/bin`.
4. Start your host. The effect is **Fabiocolor Deflicker**, under **Fabiocolor**.

## Manual install

1. Download `FabiocolorDeflicker-<version>-macos-arm64.zip` and check it against
   `SHA256SUMS.txt`.
2. Extract it, copy `FabiocolorDeflicker.ofx.bundle` into `/Library/OFX/Plugins/`
   and clear the quarantine flag:

   ```sh
   sudo xattr -dr com.apple.quarantine /Library/OFX/Plugins/FabiocolorDeflicker.ofx.bundle
   ```

The command line on its own is `FabiocolorDeflickerCLI-<version>-macos-arm64.tar.gz`.
Extract it anywhere, clear its quarantine flag the same way, and keep
`_internal` and `engines` next to `fabiocolor-deflicker`.

## Uninstall

```sh
sudo rm -rf /Library/OFX/Plugins/FabiocolorDeflicker.ofx.bundle /usr/local/fabiocolor-deflicker /usr/local/bin/fabiocolor-deflicker
sudo pkgutil --forget com.fabiocolor.FabiocolorDeflicker
sudo pkgutil --forget com.fabiocolor.FabiocolorDeflicker.cli
```

## Updating from 1.0

Version 1.1 has new control names and a new plugin identifier. Projects made
with 1.0 need the effect added again. The 1.0 settings are not carried over.
