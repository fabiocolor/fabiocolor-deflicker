# Install on Linux

x86-64 with glibc 2.35 or newer, and one of:

- an NVIDIA GPU with its proprietary driver (CUDA engine), or
- an AMD or Intel GPU with an OpenCL driver, for example `intel-opencl-icd`
  for Intel graphics or ROCm for AMD (OpenCL engine).

The plugin picks the engine itself. Without either driver it reports that no
GPU is usable instead of rendering.

## Installer

```sh
tar -xzf FabiocolorDeflicker-<version>-linux-x86_64.tar.gz
cd FabiocolorDeflicker-<version>-linux-x86_64
sudo ./install.sh
```

This puts the effect in `/usr/OFX/Plugins` and the command line in
`/opt/fabiocolor-deflicker`, linked from `/usr/local/bin`. Use
`sudo ./install.sh --plugin-only` for the effect alone, and
`sudo ./install.sh --uninstall` to remove both.

Without `sudo`, the effect goes to `~/OFX/Plugins` and the command line to
`~/.local/share/fabiocolor-deflicker`, linked from `~/.local/bin`. Start your
host with `OFX_PLUGIN_PATH=$HOME/OFX/Plugins` so it finds the effect.

Restart your host afterwards. The effect is **Fabiocolor Deflicker**, under
**Fabiocolor**.

## Manual install

Copy `FabiocolorDeflicker.ofx.bundle` from
`FabiocolorDeflicker-<version>-linux-x64.zip` into `/usr/OFX/Plugins/`. Keep
`libfcd_cuda_engine.so` inside the bundle's `Contents/Linux-x86-64` folder.

The command line on its own is `FabiocolorDeflickerCLI-<version>-linux-x64.tar.gz`.
Extract it anywhere and keep `_internal` and `engines` next to
`fabiocolor-deflicker`.

## Updating from 1.0

Version 1.1 has new control names and a new plugin identifier. Projects made
with 1.0 need the effect added again. The 1.0 settings are not carried over.
