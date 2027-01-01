# Changelog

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
