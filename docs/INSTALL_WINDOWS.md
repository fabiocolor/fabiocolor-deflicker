# Install on Windows

Windows 10 or 11, 64-bit, with one of:

- an NVIDIA GPU, Pascal or newer, with a driver that supports CUDA 12 (CUDA engine), or
- an AMD or Intel GPU, or an NVIDIA GPU without a usable CUDA driver, with an
  OpenCL 1.2 driver (OpenCL engine).

The plugin picks the engine itself. The Microsoft Visual C++ x64 runtime is
needed. DaVinci Resolve, Nuke and Phoenix install it.

## winget

```sh
winget install FabioColor.FabiocolorDeflicker
```

This runs the setup program below and installs both the OFX effect and the
command line.

## Installer

1. Close your OFX host.
2. Download `FabiocolorDeflicker-Setup-<version>.exe` from the
   [releases page](https://github.com/fabiocolor/fabiocolor-deflicker/releases)
   and run it. The installer is unsigned, so SmartScreen appears: click
   **More info** → **Run anyway**.
3. Choose **OFX effect and command line**, or the effect only. The command line
   goes to `C:\Program Files\Fabiocolor Deflicker\cli` and is added to the PATH.
4. Start your host. The effect is **Fabiocolor Deflicker**, under **Fabiocolor**.

To uninstall, use **Settings → Apps → Installed apps → Fabiocolor Deflicker**
(or `winget uninstall FabioColor.FabiocolorDeflicker`).

## DustBuster+ allowlist

DIAMANT-Film DustBuster+ only loads OFX plugins listed in
`C:\Diamant\bin64\config\OFXPluginWhitelist.txt`. Add `FabiocolorDeflicker`
under `[bundles]` and `com.fabiocolor.FabiocolorDeflicker` under `[plugins]`,
then restart DustBuster+.

## Manual install

1. Download `FabiocolorDeflicker-<version>-windows-x64.zip` and check it against
   `SHA256SUMS.txt`.
2. Extract it and copy `FabiocolorDeflicker.ofx.bundle` into
   `C:\Program Files\Common Files\OFX\Plugins\` (administrator rights).

The command line on its own is `FabiocolorDeflickerCLI-<version>-windows-x64.zip`.
Extract it anywhere and keep `_internal` and `engines` next to
`fabiocolor-deflicker.exe`.

## Updating from 1.0

Version 1.1 has new control names and a new plugin identifier. Projects made
with 1.0 need the effect added again. The 1.0 settings are not carried over.
