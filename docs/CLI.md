# Command line

`fabiocolor-deflicker render` runs Fabiocolor Deflicker on DPX and EXR
sequences without an OFX host. It loads the plugin's own GPU engine, so a
script or an AI agent gets exactly the pixels the plugin gives for the same
frames and controls.

| Command | What it does |
|---|---|
| `fabiocolor-deflicker render` | Renders frames. `render` can be left out |
| `fabiocolor-deflicker measure` | Measures how much a shot changes from frame to frame, before a render or of a render against its source. No GPU, writes nothing |
| `fabiocolor-deflicker controls` | Every control and render option as JSON |
| `fabiocolor-deflicker guide` | Instructions for an AI agent, as plain text |
| `fabiocolor-deflicker --version` | The version |

## Install

The command line is part of each installer (see the README), and is also
released on its own. Download the archive for your platform from the
[releases page](https://github.com/fabiocolor/fabiocolor-deflicker/releases),
check it against `SHA256SUMS.txt`, extract it into a user-writable folder and
run the executable from there. Keep `_internal` and `engines` beside it.
Python, a CUDA toolkit and an OFX host are not needed.

| Archive | Needs |
|---|---|
| Windows x64 | An NVIDIA driver (CUDA) or an OpenCL GPU driver, and the Microsoft Visual C++ x64 runtime |
| macOS arm64 | Apple silicon. Clear the quarantine flag first: `xattr -dr com.apple.quarantine <folder>` |
| Linux x64 | glibc 2.35 or newer, and an NVIDIA driver (CUDA) or an OpenCL GPU driver |

```sh
fabiocolor-deflicker --version
fabiocolor-deflicker render -i /scans/shot010 -o /renders/shot010 --output-format exr --dry-run
```

Each archive has a `manifest.json` with the source commit, dependency versions
and engine hashes.

## How a frame is rendered

- **Temporal window:** the target frame and up to five frames on either side,
  never across a shot boundary. Only the target frame is written.
- **Shot boundaries:** in a host the plugin uses the host's edit points. Here
  the shot is the whole sequence on disk, unless `--shot-range FIRST-LAST`
  sets it. `--cut N` starts a new shot at frame N and can be repeated.
- **Pixels:** frames go to the engine as float RGB, as the plugin passes host
  images. Alpha, if present, is copied from the target frame. Frames with
  infinite or NaN values are refused.
- **Engine:** `--backend auto` picks CUDA where an NVIDIA driver and GPU are
  usable, otherwise OpenCL (Windows and Linux), and Metal on macOS.

## Usage

```sh
# A whole sequence (DPX or EXR folder), plugin defaults, output in the input format
fabiocolor-deflicker render --input /scans/reel1_shot010 --output /renders/shot010

# A frame range of a longer sequence, float EXR, several controls
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1_1001_1100 \
  --frames 1001-1100 --output-format exr \
  --movement moderate --texture-recovery 75 --brightness-tolerance 60 --motion-tolerance 40

# One frame; its numbered neighbours on disk give the temporal context
fabiocolor-deflicker render -i /scans/reel1/reel1.0001050.dpx -o /renders/check_1050

# Shot boundaries: context never crosses 1040 or the cut at 1072
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --shot-range 1040-1120 --cut 1072

# Only the picture: a 2K scan without the optical sound track on its left
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1_picture --region 180,60,1700,1420

# Check inputs, windows, output files and the engine; nothing is written
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --frames 1001-1010 --dry-run

# Every control with its name, label, default and range, as JSON
fabiocolor-deflicker controls

# How far each frame sits from its neighbours, inside the picture area
fabiocolor-deflicker measure -i /scans/reel1 --shot-range 1040-1120 --region 180,60,1700,1420

# The same frames of a render and of its source
fabiocolor-deflicker measure -i /renders/r1_picture --against /scans/reel1 --region 180,60,1700,1420
```

`--input` takes a folder with one numbered sequence, one frame file (its
numbered neighbours with the same prefix, padding and extension give the
context), or a pattern such as `reel1.#######.dpx` or `reel1.%07d.dpx`.
`--frames` takes lists and ranges (`1001-1010,1020`). Without it, the frame
given as `--input` is rendered, or every frame in the shot range.

### Controls

The same controls as the plugin, with the same defaults and ranges.
[CONTROLS.md](CONTROLS.md) explains each one.

| Plugin control | Option | Default | Range |
|---|---|---|---|
| Movement | `--movement` | slow | slow, moderate, fast |
| Brightness Tolerance | `--brightness-tolerance` | 100 | 0 to 100 |
| Colour Tolerance | `--colour-tolerance` (or `--color-tolerance`) | 100 | 0 to 100 |
| Motion Tolerance | `--motion-tolerance` | 100 | 0 to 100 |
| Texture Recovery | `--texture-recovery` (or `--texture`) | 100 | 0 to 100 (%) |
| Texture Scale | `--texture-scale` | resolution | resolution, height |
| Source Frame Rate | `--source-frame-rate` | 0 | 0 to 240 |

Source Frame Rate only records the cadence and does not change pixels. Values
outside a range are refused (exit 2) and never clamped. The plugin refuses the
same values when it renders.

The plugin has these seven parameters and nothing else: no presets, no
buttons, no view or diagnostic output, and no automatic mode. They cannot be
animated in a host, and are one value for a render here.

`fabiocolor-deflicker controls` prints them as JSON (schema
`fabiocolor-deflicker-headless/1`; fields are only ever added to it):

- `controls[]`: `name`, `ofx_id` (the plugin's parameter id, the same as
  `name`), `option`, `label`, `group`, `type`, `default`, `min` and `max` or
  `choices` and `plugin_choices` (the labels in the plugin, in its order), and
  `hint`
- `render_options[]`: the options that are not plugin controls (input, output,
  frames, shot range, cuts, region, output format and the engine), with what
  does the same in a host (`plugin_equivalent`)
- `guide`: the lines of `fabiocolor-deflicker guide`
- `auto_modes` (empty) and `notes`

### Picture area

`--region X,Y,WIDTH,HEIGHT` keeps the effect inside one rectangle, in whole
pixels from the top left corner of the picture. Use it to leave out the
optical sound track, the perforations or the frame edges, which are not
picture and would otherwise be measured with it.

- The engine gets the rectangle of every frame of the window as its own
  picture. This is what the plugin does with a region of interest drawn in
  DustBuster+. The result inside equals a render of the same frames cropped to
  the rectangle, value for value.
- Everything outside the rectangle keeps the source's values. Written as float
  EXR, or as DPX at the input bit depth, those pixels are identical to the
  source. Alpha is copied from the whole target frame.
- Texture Scale by resolution follows the size of the rectangle, as it follows
  the size of any picture.
- A rectangle that is not inside the picture is refused before anything is
  rendered (exit 2). Without `--region` the whole picture is used.

It is an option of the command line, not a control of the plugin. In a host,
use the host's own region, shape or window.

### Options that are refused

An option that would change nothing is refused before anything is rendered
(exit 2), so a mistake is not mistaken for a setting:

- `--cut` at a frame outside the shot. A cut at the first frame of the shot is
  accepted.
- `--dpx-bit-depth` when the output is EXR, and `--exr-pixel-type` or
  `--exr-compression` when the output is DPX.
- `--engine-library` without `--backend`.
- `--region` smaller than 2 x 2 pixels, which the engine does not take.

### Formats

| | Read | Write |
|---|---|---|
| DPX | RGB/RGBA, 8-bit, 10-bit filled (method A or B), 12-bit filled, 16-bit, either byte order | 10-bit filled method A or 16-bit, same byte order and header as the input frame (timecode, film and user data kept) |
| EXR | single-part, R G B (+A), HALF or FLOAT, data window = display window | R G B (+A) FLOAT (default) or HALF, ZIP/PIZ/none, input header attributes kept |

DPX code values are normalised by the largest code of their bit depth
(`code / 1023` for 10-bit). No transfer, log/lin, gamma or primaries conversion is
applied in either direction, the same as a host that
delivers DPX codes as floats from 0 to 1. Output defaults to the input format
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
- `output`: folder, format, summary path, and what was written: EXR pixel type
  and compression, or DPX bit depth
- `params`: every control as used
- `engine_controls`: the values the engine was given for them (`motion_range`,
  `detail` from 0 to 1, `legacy_detail`, `luma`, `chroma`, `motion`)
- `shot_range`, `cuts`, `targets`
- `region`: `x`, `y`, `width`, `height` and `whole_picture`, or null without
  `--region`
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
  rounding error). The stats are of the whole written frame, also with
  `--region`
- `errors[]` and `warnings[]`, and `plan[]` in a dry run

| Exit | Meaning |
|---|---|
| 0 | success (or a valid dry run) |
| 1 | render or file failure while running (the summary lists frames already written) |
| 2 | invalid arguments or inputs, refused output (input folder, existing files), missing context frames, a region outside the picture, an option that would change nothing |
| 3 | no usable engine library or GPU |

Argument syntax errors (unknown option, value out of range) come from argparse,
exit 2 and print the usage on stderr without a JSON document.

## Measuring flicker

Flicker is a change over time: one frame of a flickering shot looks fine.
`fabiocolor-deflicker measure` reads the frames of a shot and prints how far
each one sits from its neighbours. It needs no GPU and no engine library,
writes nothing, and prints JSON on stdout.

```sh
fabiocolor-deflicker measure --input SHOT [--frames A-B] [--shot-range FIRST-LAST] [--cut FRAME]
                             [--region X,Y,WIDTH,HEIGHT] [--against SOURCE] [--per-frame]
```

- Every frame is compared with the average of the frame before and the frame
  after in its shot. The picture area is averaged down to at most 64 x 36
  cells. The figure of a frame is the median over the cells of the difference
  of `log(level + 0.02)`, times 100: percent of the picture level. It is given
  for brightness (`luma`, a weighted sum of the three records) and for red,
  green and blue.
- `measurement.frame_to_frame_percent` is the size of that change through the
  measured frames: the RMS of the frames' figures divided by the square root
  of 1.5, which is the frame-to-frame deviation of a level that varies
  independently from frame to frame. A level that drifts steadily gives zero.
  `red_against_green` and `blue_against_green` are the same for the difference
  of two records: a tint that pulses.
- `measurement.worst_frames` lists up to six frames furthest from their
  neighbours, no two of them next to each other. `--per-frame` adds the figure
  of every frame.
- `--shot-range`, `--cut` and `--region` mean what they mean in `render`.
  Frames are never compared across a shot boundary. A frame is measured when
  the frame before and the frame after are on disk and in its shot; the others
  are listed in `frames_not_measured`.
- `--against SOURCE` measures the same frames of a second sequence, with the
  same cuts and region: give the render as `--input` and what it was rendered
  from as `--against`. `against_measurement` is the source's, and
  `change.frame_to_frame_percent` gives each figure as `[source, render]`. A
  render holds only its target frames, so its first and last frame are not
  measured.
- Exit 0 measured, 1 a read failure, 2 invalid arguments or nothing to
  measure.

The figures are evidence, not a verdict. Light that really changes in the
scene measures the same way. A slow drift over seconds, and flicker in a small
part of the picture, do not show. Borders that do not change weaken the
figure, so give `--region` on overscanned frames. Texture, grain and ghosts
are judged on full-size frames and in playback.

## Guide for AI agents

`fabiocolor-deflicker guide` prints how to work with the command line: what it
is for and where it sits among the other restoration steps, measuring before
rendering, the defaults first and then one change at a time, which control
answers which fault of a result and in which direction, how to check a render
against its input, what the output format does to the values, and what is
refused. `fabiocolor-deflicker controls` carries the same lines as `guide`.

## Running from a source checkout

Build the engine library (see the README), then:

```sh
PYTHONPATH=src python -m fabiocolor_deflicker render --input ... --output ...
PYTHONPATH=src python -m fabiocolor_deflicker guide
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
