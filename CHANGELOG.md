# Changelog

## 1.3.0

- Command line: `fabiocolor-deflicker guide` prints instructions for an AI
  agent: measure the shot first, render with the defaults, then change one
  control at a time, with the control that answers each fault of a result.
  The same text is in `fabiocolor-deflicker controls`, as `guide`.
- Command line: `fabiocolor-deflicker measure` gives how far each frame of a
  shot sits from the frame before and the frame after, in brightness and in
  each colour record, for the whole picture or a `--region`. With `--against`
  it measures a render and its source on the same frames. It needs no GPU and
  writes nothing.
- `fabiocolor-deflicker controls` gives the plugin parameter of each control
  (`ofx_id`) and lists the render options that are not plugin controls
  (`render_options`).
- Options that would change nothing are refused (exit 2) before anything is
  rendered, where they were ignored: a `--cut` outside the shot,
  `--dpx-bit-depth` with EXR output, and `--exr-pixel-type` or
  `--exr-compression` with DPX output. `--engine-library` without `--backend`
  and a `--region` smaller than 2 x 2 pixels are refused the same way.
- The render summary also records the EXR compression, the DPX bit depth that
  was written when none was asked for, and the values the engine was given
  (`engine_controls`).
- `fabiocolor-deflicker --version` also works from a source checkout.
- The plugin and the engine are unchanged. Same pixels as 1.2 for the same
  settings.

## 1.2.0

- Command line: `--region X,Y,WIDTH,HEIGHT` works only inside a rectangle of
  the picture, for example the picture without the optical sound track or the
  frame edges. The engine gets the rectangle as its own picture, as the plugin
  does with a region of interest drawn in DustBuster+, so nothing outside it
  is measured or changed. The rest of each frame keeps the source's values.
- Linux command line: a GPU driver that needs a newer C++ runtime than the one
  in the package now loads. The package loaded its own older copy first, so on
  a recent distribution the OpenCL driver failed to load and the render stopped
  with "no OpenCL driver is installed for this GPU" (exit 3).
- The plugin is unchanged. Same pixels as 1.1 for the same settings.

## 1.1.0

- New control names, help text and sections. **Flicker:** Movement (Slow,
  Moderate, Fast), Brightness Tolerance, Colour Tolerance, Motion Tolerance.
  **Texture:** Texture Recovery (0 to 100%), Texture Scale (By resolution, By
  height). Source Frame Rate. The command-line options follow the same names.
- New plugin identifier `com.fabiocolor.FabiocolorDeflicker`, and one plugin
  instead of two. Projects made with 1.0 need the effect added again.
- Installers for every OS: a Windows setup program (and winget package), a
  macOS package and a Linux install script, each with the command line as an
  option.
- Fix macOS host-Metal negotiation for non-Resolve hosts such as Natron 2.6,
  and log host-cancelled renders at info level rather than as errors.
- Clearer messages when no NVIDIA or OpenCL driver is installed.
- Same pixels as 1.0 for the same settings.

## 1.0.0

First public release.

- OpenFX plugin for Windows x64, macOS arm64 and Linux x86-64, with in-process
  GPU engines: CUDA (NVIDIA), OpenCL (AMD, Intel, and NVIDIA without a usable
  CUDA driver) and Metal (Apple silicon).
- `fabiocolor-deflicker` command line: runs the plugin's own engine on DPX and
  EXR sequences without a host, bit-identical to the plugin.
- Region-of-interest renders in DustBuster+ are processed as their own picture.
- Always-on, size-capped plugin log for support.
