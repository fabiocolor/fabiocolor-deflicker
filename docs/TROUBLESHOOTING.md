# Troubleshooting

## The plugin log

The plugin keeps a small log, on by default. Many hosts do not show plugin
error messages, so the log is the first thing to check, and the one file to
attach to a bug report (with `deflicker.log.1` to `.4` if they exist):

- Windows: `%LOCALAPPDATA%\Fabiocolor\Deflicker\Logs\deflicker.log`
- macOS: `~/Library/Logs/Fabiocolor/Deflicker/deflicker.log`
- Linux: `~/.local/state/fabiocolor/deflicker/deflicker.log`

It records the plugin build, the host and OS, the GPU and engine chosen and
why, one line per rendered frame with every control value and its time, and
every error. It holds at most 50 MB.

- `FABIOCOLOR_DEFLICKER_LOG=debug` adds every host detail and a full receipt
  per frame, `errors` keeps errors only and `0` turns the log off.
- `FABIOCOLOR_DEFLICKER_LOG_DIR` moves the log.

## No usable GPU

The plugin and the command line need a GPU engine. The log, or the command
line's error (exit code 3), says what was tried:

- "no NVIDIA driver": install the NVIDIA driver, or use an AMD or Intel GPU
  with OpenCL.
- "OpenCL platforms: error -1001": no OpenCL driver is installed. On Linux with
  Intel graphics install `intel-opencl-icd`, and on AMD the AMDGPU or ROCm
  OpenCL runtime.

On Windows and Linux, `FABIOCOLOR_DEFLICKER_ENGINE=cuda` or `opencl` pins one
engine, which helps to check each one on its own.

## The effect does not appear in the host

- Check that `FabiocolorDeflicker.ofx.bundle` is in the standard OFX folder
  (see the install page for your OS) and restart the host.
- On macOS, clear the quarantine flag on the bundle.
- DaVinci Resolve keeps a list of plugins that failed to load. If the effect
  crashed the host once, remove `OFXPluginCacheV2.xml` from Resolve's support
  folder and start it again.

## Ghosts, smears or soft grain

- Trails behind moving objects: lower **Motion Tolerance**, or raise
  **Movement** for faster motion.
- Highlights or flashes smearing into the next frames: lower **Brightness
  Tolerance**.
- Colours bleeding between frames: lower **Colour Tolerance**.
- Grain too strong or too soft: adjust **Texture Recovery**.
