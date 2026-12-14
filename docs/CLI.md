# Command line

`fabiocolor-deflicker render` runs Fabiocolor Deflicker without an OFX host. It
loads the plugin's own GPU engine library, so scripts and AI agents get exactly
the plugin's pixels: same kernels, same compile options, same arithmetic.

## Install

Download the archive for your platform from Releases. Verify its SHA-256
against `SHA256SUMS.txt`, extract it into a user-writable location, and run the
executable from the extracted folder. Keep `_internal` and `engines` beside it.
Python, a CUDA toolkit and an OFX host are not needed.

| Package | Runtime requirement |
|---|---|
| Windows x64 | Current NVIDIA driver (CUDA) or an OpenCL GPU driver, and the Microsoft Visual C++ x64 runtime |
| macOS arm64 | Apple silicon and Metal |
| Linux x64 | glibc 2.35 or newer, and an NVIDIA (CUDA) or OpenCL GPU driver |

```powershell
& .\fabiocolor-deflicker.exe --version
& .\fabiocolor-deflicker.exe render -i D:\scans\shot010 -o D:\renders\shot010 --output-format exr --dry-run
```

```sh
./fabiocolor-deflicker --version
./fabiocolor-deflicker render -i /scans/shot010 -o /renders/shot010 --output-format exr --dry-run
```

On macOS, clear the download quarantine first (the archive is not notarized):
`xattr -dr com.apple.quarantine <extracted folder>`.

Drop `--dry-run` to render. Each archive includes `manifest.json` with the
source commit, dependency versions and engine hashes.

## How a frame is rendered

The command does what the plugin does around the engine:

- **Temporal window:** the target frame and up to 5 frames either side
  (`lo = max(shot_first, t-5)`, `hi = min(shot_last, t+5)`), never crossing a
  shot boundary. Only the target frame is written.
- **Shot boundaries:** in a host, the plugin uses the edit points the host
  reports. Here the shot is the whole sequence on disk unless you set
  `--shot-range FIRST-LAST`; `--cut N` starts a new shot at frame N.
- **Pixels:** frames are passed as top-down float32 RGB, as the plugin passes
  host images. Alpha, if present, is copied from the target frame. Non-finite
  input RGB is refused.
- **Engine choice:** `--backend auto` picks CUDA where the library loads and a
  CUDA device is usable, otherwise OpenCL (Windows/Linux); Metal on macOS.
- **Frame reuse:** the engine reuses frames and flow fields between consecutive
  targets, as inside the plugin. Output does not depend on it.

## Usage

```sh
# Whole sequence (DPX or EXR folder), plugin defaults, output in the input format
fabiocolor-deflicker render --input /scans/reel1_shot010 --output /renders/shot010

# Frame range of a longer sequence, float EXR out, several controls
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1_1001_1100 \
  --frames 1001-1100 --output-format exr \
  --motion-range medium --detail 0.75 --legacy-detail --luma 60 --chroma 80 --motion 40

# One frame; its numbered neighbours on disk give the temporal context
fabiocolor-deflicker render -i /scans/reel1/reel1.0001050.dpx -o /renders/check_1050

# Shot boundaries: context never crosses 1040 or the cut at 1072
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --shot-range 1040-1120 --cut 1072

# Validate and print the plan (windows, output files, engine library); writes nothing
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --frames 1001-1010 --dry-run

# The controls, with the plugin's names, labels, defaults and ranges, as JSON
fabiocolor-deflicker controls
```

`--input` takes a folder holding one numbered sequence, one frame file (its
numbered siblings with the same prefix, padding and extension give the context),
or a pattern such as `reel1.#######.dpx` or `reel1.%07d.dpx`. `--frames` takes
lists and ranges (`1001-1010,1020`). Its default is the frame given as
`--input`, otherwise every frame in the shot range.

### Controls

| Plugin parameter | Label | CLI | Default | Range |
|---|---|---|---|---|
| `motion_range` | Motion Range | `--motion-range small\|medium\|large` | small | Small / Medium / Large |
| `detail` | Detail to Restore | `--detail` | 1 | 0–1 (0 = temporal filtering only) |
| `legacy_detail` | Legacy detail | `--legacy-detail` | off | on/off |
| `luma` | Luma Threshold | `--luma` | 100 | 0–100 |
| `chroma` | Chroma Threshold | `--chroma` | 100 | 0–100 |
| `motion` | Motion Threshold | `--motion` | 100 | 0–100 |
| `frame_rate_override` | Frame rate override (0 = host) | `--frame-rate-override` | 0 | 0–240 |

The plugin's own parameter names (`--motion_range`, `--legacy_detail`,
`--frame_rate_override`) are accepted as aliases. The legacy Choice plugin
(`com.fabiocolor.deflicker`) offers Detail 0.5 / 0.75 / 1.0, which are the same
values on `--detail`. The frame-rate override only declares cadence; the engine
does not use it, so it is recorded in the summary but does not change pixels.
The plugin has **no automatic or analysis modes**: every control is a fixed
value. Values outside a range are rejected (exit 2).

### Formats

| | Read | Write |
|---|---|---|
| DPX | RGB/RGBA, 8-bit, 10-bit filled (method A or B), 12-bit filled, 16-bit; either byte order | 10-bit filled method A or 16-bit, same byte order and header as the input frame (timecode, film and user data kept) |
| EXR | single-part, R G B (+A), HALF or FLOAT, data window = display window | R G B (+A) FLOAT (default) or HALF, ZIP/PIZ/none, input header attributes kept |

DPX code values are normalized by the largest code of their bit depth
(`code / 1023` for 10-bit). No transfer, log/lin, gamma or primaries conversion is
applied in either direction; that matches what the plugin receives from a host
that delivers DPX codes as 0–1 floats. Output defaults to the input format
(`--output-format same`). EXR FLOAT output keeps every engine value. The
deflicker gain can move values slightly below 0 or above 1. DPX output clips
those values and reports them in the summary (`clipped_low`, `clipped_high`,
`max_clip_error`, plus the rounding error `max_quantization_error`) and on
stderr, so prefer EXR when that matters. DPX
output keeps the input bit depth when it is 10 or 16 and uses 16-bit otherwise
(`--dpx-bit-depth`).

### Output rules

- The output folder is created if missing. It must not be the input folder or
  inside it.
- Existing files are never overwritten: if any output frame or the summary
  already exists, nothing is rendered (exit 2). Frames are written to a temporary
  name and renamed only when complete.
- Output frames keep the input file names, with the extension of the output
  format.

### JSON summary and exit status

The summary is printed on stdout and written to
`OUTPUT/fabiocolor-deflicker-render.json` (or `--summary PATH`). Progress lines
and errors go to stderr (`--quiet` hides progress). Schema
`fabiocolor-deflicker-headless/1`:

- `status` (`ok`, `failed`, `dry_run`), `exit_code`, `started_utc`, `finished_utc`
- `tool`: argv, plugin identifier and version, Python and platform
- `input`: folder, pattern, format, frames on disk, geometry, channels, bit depth
  or pixel type, DPX transfer/colorimetric codes, decode rule
- `output`: folder, format, summary path
- `params`: every control as used
- `shot_range`, `cuts`, `targets`
- `backend`: requested and selected backend, library path and SHA-256, engine
  identity (`fcd-cuda-engine-1:<source sha256>`), device, skipped backends
- For EXR input or output, `io.openexr_threads` records the shared OpenEXR
  worker count. The CLI enables up to 16 workers with OpenEXR 3.5 and newer and
  respects an existing process-wide pool. Older OpenEXR bindings report zero.
- `timings` records the wait for required input frames, engine time, write
  time and total elapsed seconds. Prefetched EXR reads and writes can overlap
  other work.
- `frames[]`: frame, input and output paths, `window`, `center`, `shot`, frames
  read, per-stage seconds, output SHA-256, and `stats` (input/output mean RGB,
  output min/max, mean/max/RMS absolute change, clipped samples, clipping and
  rounding error)
- `errors[]`, `warnings[]`; `plan[]` in a dry run

| Exit | Meaning |
|---|---|
| 0 | success (or a valid dry run) |
| 1 | render or file failure while running (the summary lists frames already written) |
| 2 | invalid arguments or inputs, refused output (input folder, existing files), missing context frames |
| 3 | no usable engine library or GPU |

Argument syntax errors (unknown option, value out of range) come from argparse,
exit 2 and print the usage on stderr without a JSON document.

## Running from a source checkout

Build the engine library (see the README), then:

```sh
PYTHONPATH=src python -m fabiocolor_deflicker render --input ... --output ...
```

The command looks for the engine library in this order: `--engine-library PATH`
(with `--backend`), `FABIOCOLOR_DEFLICKER_CUDA_ENGINE` / `..._OPENCL_ENGINE` /
`..._METAL_ENGINE`, the folder `FABIOCOLOR_DEFLICKER_ENGINE_DIR`, then
`ofx/build/Release`, `ofx/build`, `build/Release` and `build`. `--dry-run`
reports which library it would use. It needs NumPy and the OpenEXR package.

## Checking the command line against the plugin

`tools/headless_parity.py` renders the same decoded frames twice and compares
every float bit for bit: once with `fabiocolor-deflicker render` (float EXR
output, nothing quantized) and once with the compiled plugin bundle, loaded by
`ofx/tests/headless_parity_host.cpp` through the OFX render action with the shot
as the host timeline bounds. `--host-route` also exercises the engine entry for
host GPU images.

```sh
cmake --build ofx/build --config Release --target fabiocolor_ofx_headless_parity
python tools/headless_parity.py \
  --plugin <bundle>/Contents/Win64/FabiocolorDeflicker.ofx \
  --host ofx/build/Release/fabiocolor_ofx_headless_parity.exe \
  --engine-library ofx/build/Release/fcd_cuda_engine.dll \
  --cases cases.json --work <fresh folder> --report report.json --host-route
```

This covers the engine and the window rule on identical decoded floats. How a
host decodes DPX (data levels, colour management) is outside it: give the
command line the same values the host gives the plugin.
