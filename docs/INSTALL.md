# Installing the plugin

Fabiocolor Deflicker is an OpenFX plugin. It renders on the GPU inside the
host and needs no Python, command line or setup step.

| System | GPU | Engine |
|---|---|---|
| macOS 13+ on Apple silicon | Apple GPU | Metal |
| Windows 10/11 x64 | NVIDIA, Pascal or newer, driver supporting CUDA 12 | CUDA |
| Windows 10/11 x64 | AMD, Intel, or NVIDIA where CUDA is unusable | OpenCL 1.2 |
| Linux x86-64 | NVIDIA / AMD / Intel | CUDA / OpenCL |

The plugin picks the engine itself. Hosts that pass GPU images (CUDA, OpenCL or
Metal) are rendered on those images directly; hosts that pass CPU images work
too. There is no CPU fallback: without a usable GPU the plugin reports an error
instead of rendering.

## Windows

1. Close the host application.
2. Extract `FabiocolorDeflicker-<version>-windows-x64.zip` and copy
   `FabiocolorDeflicker.ofx.bundle` into
   `C:\Program Files\Common Files\OFX\Plugins\` (administrator rights).
3. Start the host. The effect is **Fabiocolor Deflicker**, in the
   **Fabiocolor** group.

The Microsoft Visual C++ x64 runtime is required; most hosts install it.

## macOS

1. Quit the host application.
2. Extract the macOS archive and copy `FabiocolorDeflicker.ofx.bundle` into
   `/Library/OFX/Plugins/`.
3. The bundle is not notarized. Clear the download quarantine, or the host
   may refuse to load it:
   `sudo xattr -dr com.apple.quarantine /Library/OFX/Plugins/FabiocolorDeflicker.ofx.bundle`
4. Start the host.

## Linux

Copy `FabiocolorDeflicker.ofx.bundle` into `/usr/OFX/Plugins/`. Keep
`libfcd_cuda_engine.so` inside the bundle's `Contents/Linux-x86-64` folder; it
is loaded only on systems with an NVIDIA driver.

## Using it

Apply the effect to the clip as it was scanned, before grading, resizing or
retiming. Each shot is handled on its own: temporal context stops at the edit
points the host reports. Start from the defaults; raise **Motion Range** for
fast motion and lower **Detail to Restore** if restored grain looks too strong.

Older projects that used the first preview (plugin ID
`com.fabiocolor.deflicker`, Detail as a 0.5 / 0.75 / 1.0 menu) still open.

## Diagnostics

The plugin keeps a log, on by default. If something goes wrong, send this file
(and `deflicker.log.1` to `.4` if present):

- Windows: `%LOCALAPPDATA%\Fabiocolor\Deflicker\Logs\deflicker.log`
- macOS: `~/Library/Logs/Fabiocolor/Deflicker/deflicker.log`
- Linux: `~/.local/state/fabiocolor/deflicker/deflicker.log`

It records the plugin build, host and OS, the GPU and engine chosen and why, one
line per rendered frame with every control value and its time, and every error
with its message (many hosts do not display plugin errors). It holds at most
50 MiB (five 10 MiB files).

- `FABIOCOLOR_DEFLICKER_LOG=debug` adds every host diagnostic and the full
  per-frame receipt; `=errors` keeps errors only; `=0` turns the log off.
- `FABIOCOLOR_DEFLICKER_LOG_DIR` puts the log somewhere else.
- `FABIOCOLOR_DEFLICKER_ENGINE=cuda` or `=opencl` (Windows/Linux) pins an engine.
