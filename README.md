# Fabiocolor Deflicker

GPU temporal deflicker and detail restoration for film scans, as an OpenFX
plugin and as a command line.

Fabiocolor Deflicker removes frame-to-frame brightness and colour flicker. It
compares each frame with up to five frames either side, aligned with optical
flow. The detail the temporal filter softens is then restored, so grain and
texture survive. It does not leave the shot: context never crosses a cut.

- **Plugin:** OpenFX for Windows x64, macOS (Apple silicon) and Linux x86-64.
  Renders on the GPU inside the host: CUDA on NVIDIA, OpenCL on AMD and Intel,
  Metal on Apple silicon. No Python, no setup step.
- **Command line:** `fabiocolor-deflicker render` runs the plugin's own engine on
  DPX and EXR sequences without a host, for batch work, scripts and AI agents.
  Its output is bit-identical to the plugin's.

## Download

Get the plugin bundle and the command line for your platform from
[Releases](../../releases). Check each archive against `SHA256SUMS.txt`.

- Plugin installation: [docs/INSTALL.md](docs/INSTALL.md)
- Command line: [docs/CLI.md](docs/CLI.md)
- Tested hosts, platforms and GPUs: [docs/TESTED.md](docs/TESTED.md)

## Command line in one minute

```sh
# Whole shot, plugin defaults, output in the input format
fabiocolor-deflicker render --input /scans/shot010 --output /renders/shot010

# Frame range, float EXR, a few controls
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --frames 1001-1100 \
  --output-format exr --motion-range medium --detail 0.75

# Show the plan and the engine it would use; writes nothing
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --dry-run

# Every control with its default and range, as JSON (handy for agents)
fabiocolor-deflicker controls
```

Every run prints a JSON summary: inputs, controls, engine, per-frame timings,
output hashes and clipping. Existing files are never overwritten, and the input
folder is never written to.

## Controls

| Control | Default | Range |
|---|---|---|
| Motion Range | Small | Small / Medium / Large (raise for fast motion) |
| Detail to Restore | 1 | 0–1 (0 = temporal filtering only) |
| Luma Threshold | 100 | 0–100 |
| Chroma Threshold | 100 | 0–100 |
| Motion Threshold | 100 | 0–100 |
| Legacy detail | off | on/off (older height-based detail-restoration scale) |
| Frame rate override | 0 (host) | 0–240 (declares cadence only; frames are not retimed) |

## Building from source

Requirements: CMake 3.21+, and per platform:

- **Windows:** Visual Studio 2022 and a CUDA toolkit (12.9 keeps Pascal GPUs;
  13.x drops them).
- **Linux:** GCC or Clang, and a CUDA toolkit for the CUDA engine.
- **macOS:** Xcode command-line tools (arm64 only).

```sh
cmake -S ofx -B ofx/build -DCMAKE_BUILD_TYPE=Release
cmake --build ofx/build --config Release
```

The bundle is `ofx/build/FabiocolorDeflicker.ofx.bundle`. The same build also
produces the engine libraries the command line loads. To run the command line
from a checkout, with NumPy and OpenEXR installed:

```sh
PYTHONPATH=src python -m fabiocolor_deflicker render --input ... --output ...
```

Release archives come from `tools/build_plugin.py` (the plugin) and
`tools/package_cli.py` (the command line).

## Support

The plugin writes a size-capped log, on by default. Attach it to a bug report;
[docs/INSTALL.md](docs/INSTALL.md#diagnostics) says where it is.

## Licence

MIT; see [LICENSE](LICENSE). The bundled OpenFX headers and OpenCL headers keep
their own licences (`ofx/vendor`).
