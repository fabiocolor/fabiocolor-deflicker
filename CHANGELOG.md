# Changelog

## 1.0.0

First public release.

- OpenFX plugin for Windows x64, macOS arm64 and Linux x86-64, with in-process
  GPU engines: CUDA (NVIDIA), OpenCL (AMD, Intel, and NVIDIA without a usable
  CUDA driver) and Metal (Apple silicon).
- `fabiocolor-deflicker` command line: runs the plugin's own engine on DPX and
  EXR sequences without a host, bit-identical to the plugin.
- Region-of-interest renders in DustBuster+ are processed as their own picture.
- Always-on, size-capped plugin log for support.
