# Fabiocolor Deflicker

[![Version](https://img.shields.io/badge/version-1.3.0-blue?style=flat-square)](https://github.com/fabiocolor/fabiocolor-deflicker/releases)
[![Licence](https://img.shields.io/badge/licence-MIT-green?style=flat-square)](LICENSE)
[![Platform](https://img.shields.io/badge/platform-macOS%20%7C%20Windows%20%7C%20Linux-lightgrey?style=flat-square)](#install)

Free, open-source OFX plugin that removes flicker from film scans, for DaVinci
Resolve, Nuke, Phoenix, DustBuster+, Natron and other OFX hosts. It also runs
from the command line, for batch work and AI agents. Built for archives,
educators and small restoration projects.

![Fabiocolor Deflicker 1.1: multi-host side-by-side demo](assets/documentation/demo-1.1.gif)

[Full-quality MP4 (1080p, 29 s)](assets/documentation/demo-1.1.mp4) — captured
in Nuke 17.1 (macOS Metal), Phoenix Finish 2025.4 and DustBuster+ 15
(Windows CUDA). Footage: *Breathless* (1983)
and *Point Blank* (1967) trailers, Fabio Bedoya collection; *Emigrants Landing
at Ellis Island* (1903), Library of Congress, Paper Print Collection.

Flicker is the brightness and colour pumping between frames that comes from
uneven exposure, processing or printing. Fabiocolor Deflicker compares each
frame with up to five frames on either side, lined up with optical flow, and
evens out brightness and colour where the frames agree. The temporal filter
also softens grain, so the grain and fine detail of the original frame are
put back afterwards. Temporal context stops at the edit points the host
reports, so a shot never borrows frames from the next one.

Runs on the GPU: Apple Metal, NVIDIA CUDA, and OpenCL for AMD, Intel and
NVIDIA cards without a usable CUDA driver. The command line runs the same
engine as the plugin and gives the same pixels.

## What's in it

One effect, with its controls in two groups:

- **Flicker:** **Movement** (Slow, Moderate or Fast) sets how far the picture
  moves between frames. **Brightness Tolerance**, **Colour Tolerance** and
  **Motion Tolerance** set how different a neighbouring frame can be and still
  be used. Lower them if moving highlights smear, colours bleed or fast
  movement leaves ghosts.
- **Texture:** **Texture Recovery** (0 to 100%) puts grain and fine detail
  back after the flicker is evened out. 0 keeps only the flicker correction.
  **Texture Scale** sizes the grain by resolution (default) or by picture
  height, as in earlier versions.
- **Shot boundaries:** context stops at edit points, trims and cuts, so the
  effect can be applied to a whole timeline.
- **Command line:** `fabiocolor-deflicker render` works on DPX and EXR
  sequences without a host, with the same controls, and writes a JSON summary
  of every frame. `--region` keeps it inside a rectangle of the picture, for
  example without the optical sound track.
- **Diagnostics:** a small log, on by default, records the GPU, the engine and
  every render, for bug reports.

Full descriptions: [docs/CONTROLS.md](docs/CONTROLS.md).

## Install

The installers are unsigned. I don't pay for an Apple Developer ID or a Windows
code-signing certificate, so the first time you'll get a warning. Full steps,
manual installs and uninstalling are in [macOS](docs/INSTALL_MACOS.md),
[Windows](docs/INSTALL_WINDOWS.md) and [Linux](docs/INSTALL_LINUX.md). Each
installer also offers the command line.

**macOS (Apple silicon).** Download `FabiocolorDeflicker-<version>-macos.pkg`
from the [releases page](https://github.com/fabiocolor/fabiocolor-deflicker/releases)
and open it. macOS will block it the first time:

- macOS 15 and later: System Settings → Privacy & Security → **Open Anyway**.
- macOS 14 and earlier: right-click the `.pkg` → **Open** → **Open**.

**Windows.** Install with winget:

```sh
winget install FabioColor.FabiocolorDeflicker
```

Or download and run `FabiocolorDeflicker-Setup-<version>.exe` from the
[releases page](https://github.com/fabiocolor/fabiocolor-deflicker/releases).
When SmartScreen appears, click **More info** → **Run anyway**.

**Linux.**

```sh
tar -xzf FabiocolorDeflicker-<version>-linux-x86_64.tar.gz
cd FabiocolorDeflicker-<version>-linux-x86_64
sudo ./install.sh
```

Restart your host afterwards. The plugin goes in the standard OFX folder:
`/Library/OFX/Plugins` (macOS), `C:\Program Files\Common Files\OFX\Plugins`
(Windows) or `/usr/OFX/Plugins` (Linux).

## Quick start

1. Add **Fabiocolor Deflicker** (under **Fabiocolor**) to the scanned clip,
   before grading, resizing or retiming:
   - **DaVinci Resolve:** on a Color page node, as an Edit page effect or in
     Fusion.
   - **Nuke & Natron:** Tab → "Fabiocolor Deflicker".
   - **Phoenix & Nucoda:** add **Fabiocolor Deflicker** as a clip or layer
     OFX effect.
   - **DustBuster+:** whitelist `FabiocolorDeflicker` / `com.fabiocolor.FabiocolorDeflicker`
     in `OFXPluginWhitelist.txt` (see [docs/INSTALL_WINDOWS.md](docs/INSTALL_WINDOWS.md)),
     then add it to a Filter Track.
2. Start with the defaults. Raise **Movement** for pans and fast action.
3. If grain looks too strong, lower **Texture Recovery**.
4. If something moving leaves a trail, lower the tolerance for it:
   **Brightness**, **Colour** or **Motion**.

## Command line

The command line needs no host, Python or CUDA toolkit. It is in the installers
above, and as a standalone archive on the releases page.

```sh
# A whole shot, plugin defaults, output in the input format
fabiocolor-deflicker render --input /scans/shot010 --output /renders/shot010

# A frame range, float EXR, a few controls
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --frames 1001-1100 \
  --output-format exr --movement moderate --texture-recovery 75

# Check the plan and the engine first, without writing anything
fabiocolor-deflicker render -i /scans/reel1 -o /renders/r1 --dry-run

# Every control with its default and range, as JSON
fabiocolor-deflicker controls

# How much the shot changes from frame to frame, before and after
fabiocolor-deflicker measure -i /scans/shot010
fabiocolor-deflicker measure -i /renders/shot010 --against /scans/shot010

# How an AI agent should work with it
fabiocolor-deflicker guide
```

Existing files are never overwritten, and nothing is written into the input
folder. Formats, shot boundaries and the summary are in [docs/CLI.md](docs/CLI.md).

## Limits & notes

- There is no CPU fallback. Without a usable GPU the plugin reports an error
  instead of rendering.
- Results on OpenCL differ very slightly from CUDA and Metal, by up to about
  0.0004 on a 0 to 1 scale, because OpenCL uses approximate division on some
  GPUs.
- In Nuke, an animated transform before the effect crops neighbouring frames
  to the current bounding box. Merge the clip over a black Constant first.
- DustBuster+ clips images to 16-bit integers before the effect.
- OpenFX plugins load in both DaVinci Resolve Free and Studio; release testing
  so far has been in DaVinci Resolve Studio 21 (Windows CUDA and OpenCL, macOS
  Metal), Nuke 17 (Windows and macOS), Phoenix 2025.4 and 2026.3, Nucoda
  2025.4, DustBuster+ 15 and Natron 2.5 / 2.6 (reports from Resolve Free are
  welcome). See [docs/TESTED.md](docs/TESTED.md) for platforms, GPUs and what
  is not yet tested.

## Build from source

```sh
cmake -S ofx -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

Windows needs Visual Studio 2022 and a CUDA toolkit (12.9 keeps Pascal GPUs).
Linux needs a CUDA toolkit for the CUDA engine, and macOS the Xcode
command-line tools. The same build produces the engine libraries the command
line loads. Release archives and installers come from `tools/build_plugin.py`,
`tools/package_cli.py` and the scripts in `installers/`.

## Other free film restoration tools

See all five [free film restoration tools](https://fabiocolor.github.io/experimental-film-restoration-ml/tools/) for how these fit together on a scan (gate weave, flicker, single-frame dust and faded colour).

## Support

Fabiocolor Deflicker is free and open source. Developing it is not free,
though: inference, AI subscriptions and compute all cost money. If it is
useful to you, you can support the work on
[Ko-fi](https://ko-fi.com/fabiocolor) or
[PayPal](https://paypal.me/fabiocolor). Any help is welcome, and thank you.
Bug reports, test footage and results from other OFX hosts and GPUs are
always welcome. Attach the plugin log.
[docs/TROUBLESHOOTING.md](docs/TROUBLESHOOTING.md) says where it is.

- [GitHub Issues](https://github.com/fabiocolor/fabiocolor-deflicker/issues)

## Licence

- **Source code:** MIT ([LICENSE](LICENSE))
- **OpenFX headers** in `ofx/vendor/openfx`: BSD 3-Clause
- **OpenCL headers** in `ofx/vendor/opencl-headers`: Apache 2.0
