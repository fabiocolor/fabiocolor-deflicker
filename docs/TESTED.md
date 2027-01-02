# What has been tested

## Command line on different GPUs (1.1.0, December 2026)

The same real scans were rendered with the command line on each machine and
compared, float by float, with renders made on an NVIDIA RTX 3090 under
Windows: 16 output frames of 2K float EXR and HD 10-bit DPX, with default and
non-default controls, both shot edges and a cut. Every machine also rendered
each case twice, and the two renders were identical on every machine.

| GPU | System | Engine | Result |
|---|---|---|---|
| NVIDIA RTX 3090 | Windows 11 | CUDA and OpenCL | Reference |
| NVIDIA RTX 4500 Ada | Windows 11 | CUDA and OpenCL | Identical to the reference on every value |
| NVIDIA RTX A4000 | Arch Linux | CUDA and OpenCL | Identical to the reference on every value |
| Apple M5 Pro | macOS 27 | Metal | Within 0.00002 of the reference, up to 0.0006 with Texture Recovery at 0 |
| Intel UHD 630 | Ubuntu 24.04 | OpenCL | Not run: no OpenCL driver installed, reported clearly (exit 3) |

On NVIDIA cards the CUDA engine gives the same values across GPU generations
and between Windows and Linux. OpenCL gives the same values as itself on other
NVIDIA cards, and differs from CUDA by up to about 0.0004.

## Picture area on the command line (1.2.0, December 2026)

`--region` was rendered on a real 2K 10-bit DPX scan (2048 x 1556) with a
1700 x 1420 rectangle, and on the Mac also with a 64 x 48 one. The same frames
were cropped to the rectangle and rendered as a sequence of their own.

| GPU | System | Engine | Result |
|---|---|---|---|
| NVIDIA RTX 4500 Ada | Windows 11 | CUDA | Inside the rectangle identical to the cropped render on every value. Outside identical to the source, in float EXR and in 10-bit DPX |
| Apple M5 Pro | macOS 27 | Metal | The same, for both rectangles |

These runs used the 1.1.0 engine libraries with the new command line. The
engine source is the same in 1.2.0.

## Command line 1.3.0 against 1.2.0 (January 2027)

The 1.3.0 command line, run from source with the engine libraries of the 1.2.0
Linux package, was compared with that package on real overscanned 10-bit DPX
film frames (720 x 546, picture area 594 x 433).

| GPU | System | Engine | Result |
|---|---|---|---|
| AMD Radeon 680M | Arch Linux, Mesa | OpenCL | Every written file identical to 1.2.0, byte for byte: 8 frames with `--region` and the defaults as 10-bit DPX, 8 frames with `--region`, every control that affects pixels changed, a shot range and a cut as float EXR, and 4 frames of the whole picture at the start of the shot as 10-bit DPX |

On the same frames `measure` read 0.64 % frame to frame in brightness in the
source and 0.06 % in the render with the defaults (6 frames inside the picture
area).

CUDA and Metal were not run for 1.3.0. The engine source is the same as in
1.2.0.

## Hosts

| Host | Platform | Result |
|---|---|---|
| DaVinci Resolve Studio 21.0, 21.1 | Windows, NVIDIA | Fusion, Color and Edit pages, trims, short clips, partial renders, chained effects, cancel and re-render, render cache, compound and adjacent clips. Color and Edit pages render the same values as the Fusion page |
| DaVinci Resolve Studio 21.1 | Windows, NVIDIA RTX 4500 Ada | 1.1.0 at HD and 2K |
| DaVinci Resolve 21.1 | macOS, Apple M5 Pro | 1.1.0 at HD and 2K, Fusion, Color and Edit pages, SD to UHD |
| DaVinci Resolve Studio 21.1 | Windows, AMD | Renders in every scenario through OpenCL |
| Nuke Indie 17.0, 17.1 | Windows and macOS | 1.1.0 live Metal and CUDA renders, grades, reformats, chained instances, bounding boxes smaller than the frame |
| Phoenix Finish 2025.4, 2026.3 | Windows, NVIDIA | 1.1.0 live timeline renders, scene-cut reels, trimmed and 3-frame shots. Context stops at each cut |
| Nucoda 2025.4 | Windows, NVIDIA | Full renders, trims and retimes |
| DustBuster+ 15.0 | Windows, NVIDIA | 1.1.0 full-frame and region-of-interest renders (requires `OFXPluginWhitelist.txt` entry) |
| Natron 2.5, 2.6 | Windows (NVIDIA) and macOS (Apple silicon) | 1.1.0 full renders, bit-identical to the command line |

## Other GPUs

| GPU | Engine | Result |
|---|---|---|
| NVIDIA RTX 5090 (Blackwell) | CUDA | Renders in Resolve |
| NVIDIA Quadro P5000 (Pascal) | CUDA (CUDA 12.9 build) | Renders in Resolve, Phoenix 2025.4 and DustBuster+ 15 |
| AMD RX 5700 XT (RDNA 1) | OpenCL | Renders in every Resolve scenario |
| AMD RX 580 (GCN 4) | OpenCL | Renders outside a host, about 58 ms per HD frame in the engine |

## Command line against the plugin

`fabiocolor-deflicker render` and the plugin give the same values for the same
decoded frames and controls. This was checked on 38 frames of real 2K and HD
film scans (EXR float, 10-bit DPX in printing-density and logarithmic
encodings), including both shot edges, a cut, a shot range and a one-frame
shot, through CUDA and OpenCL. `tools/headless_parity.py` repeats the check.

`tests/test_headless_cli.py` (no GPU needed) covers DPX and EXR round trips,
both DPX byte orders and packings, the window at sequence edges, cuts and shot
ranges, refused outputs and options, exit codes, that the documented controls
match the plugin's parameters and ranges, that the guide names only options
that exist, that the summary records every setting, and `measure` on
synthetic flicker, drift, tint, cuts and borders.

## Not yet tested

- Intel GPUs with a working OpenCL driver, and AMD GPUs under Linux.
- Linux inside an OFX host.
- Apple M1 to M4.
- 4K on Windows.
- Real 8, 12 and 16-bit DPX, HALF EXR and RGBA sources on the command line
  (their readers are tested on synthetic files).

## Known host behaviour

- Nuke crops neighbouring frames to the current bounding box under an animated
  transform. Merge the clip over a black Constant first.
- DustBuster+ clips images to 16-bit integers before the effect.
- The Phoenix command-line export tested writes half float, so its output
  carries half-float precision.
