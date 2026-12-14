# What has been tested

Host testing used the release-candidate builds just before 1.0.0. Version 1.0.0
changed only region-of-interest handling and error logging; the GPU engines are
the same source.

## Hosts

| Host | Platform | Result |
|---|---|---|
| DaVinci Resolve Studio 21.0 and 21.1 | Windows, NVIDIA | Fusion, Color and Edit pages; trims, short clips, partial renders, chained effects, cancel and re-render, render cache, compound and adjacent clips. Color and Edit pages render bit-identically to the Fusion page |
| DaVinci Resolve 21.1 | macOS, Apple silicon | Fusion, Color and Edit pages, SD to UHD and 4K scans |
| DaVinci Resolve Studio 21.1 | Windows, AMD | Renders on all scenarios through OpenCL |
| Nuke Indie 17.0 / 17.1 | Windows and macOS | Grades, reformats, chained instances, bounding boxes smaller than the frame |
| Phoenix 2026.3 | Windows, NVIDIA | Scene-cut reels, trimmed and 3-frame shots; context stops at each cut |
| Nucoda 2025.4 | Windows, NVIDIA | Full renders, trims and retimes |
| DustBuster+ 15.0 | Windows, NVIDIA | Full-frame renders; region-of-interest renders since 1.0.0 |

## GPUs

| GPU | Engine | Result |
|---|---|---|
| NVIDIA RTX 3090 (Ampere), RTX 5090 (Blackwell) | CUDA | Pass |
| NVIDIA Quadro P5000 (Pascal) | CUDA (CUDA 12.9 build) | Pass |
| AMD RX 5700 XT (RDNA 1) | OpenCL | Renders in every host scenario |
| AMD RX 580 (GCN 4) | OpenCL | Renders; outside a host only. About 58 ms per HD frame in the engine |
| Apple M5 Pro | Metal | Pass |

## Command line

`fabiocolor-deflicker render` was compared with the 1.0.0 plugin bundle on the
same decoded frames: 88 frames of real 2K and HD film scans (EXR float, 10-bit
DPX in printing-density and logarithmic encodings), covering default and
non-default controls, both shot edges, a cut, a shot range and a one-frame shot.
Every frame matches on every float32 bit, through CUDA and OpenCL on an
RTX 3090 (Windows 11). The engine entry for host GPU images gives the same bits.

`tests/test_headless_cli.py` (no GPU needed) covers DPX and EXR round trips, both
DPX byte orders and packings, the window rule at sequence edges, cuts and shot
ranges, refused outputs, exit codes, and that the documented controls match the
plugin source.

## Not yet tested

- Linux in any host (the plugin and the command line build and package).
- Intel GPUs; NVIDIA Turing, Ampere and Ada cards other than the RTX 3090 inside
  a host; Apple M1 to M4.
- 4K on Windows.
- The command line's Linux and macOS libraries on real footage, and real 8-, 12-
  and 16-bit DPX, HALF EXR and RGBA sources (their readers are tested on
  synthetic files).

## Known host behaviour

- Nuke crops neighbouring frames to the current bounding box under an animated
  transform. Merge the clip over a black Constant first.
- DustBuster+ clips images to 16-bit integers before the effect.
- The Phoenix command-line export tested writes half float, so its output carries half-float precision.
