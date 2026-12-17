# Fabiocolor Deflicker 1.1: social media package

Media and post copy for the 1.1 release.

## Files

| File | Format | Use |
|---|---|---|
| [../../documentation/demo-1.1.mp4](../../documentation/demo-1.1.mp4) | 16:9, 1920×1080, 24 fps, 36.79 s, H.264, no audio | LinkedIn, YouTube, X |
| [fabiocolor-deflicker-1.1-9x16.mp4](fabiocolor-deflicker-1.1-9x16.mp4) | 9:16, 1080×1920, 24 fps, 34.63 s, H.264, no audio | Instagram Reels, YouTube Shorts |
| [cover-16x9.jpg](cover-16x9.jpg) | 1920×1080 still from the 16:9 video | LinkedIn and YouTube thumbnail |
| [cover-9x16.jpg](cover-9x16.jpg) | 1080×1920 still from the 9:16 video | Reel and Short cover |

Both videos fade in from black, so the covers are frames taken from the videos themselves.

Footage: *Breathless* (1983) and *Point Blank* (1967) trailers, Fabio Bedoya collection; *Emigrants Landing at Ellis Island* (1903), Library of Congress, Paper Print Collection. Captured in Nuke 17.1 (macOS Metal), Phoenix Finish 2025.4, DustBuster+ 15 and Natron 2.5 (Windows CUDA), plus the command line.

## Instagram Reel (9:16)

Video: `fabiocolor-deflicker-1.1-9x16.mp4`, cover `cover-9x16.jpg`, link in bio.

```
Fabiocolor Deflicker 1.1 is out.

It's a free, open-source plugin that removes flicker from film scans. It compares each frame with its neighbours, evens out the brightness and colour, and then puts the grain and fine detail back.

It works in DaVinci Resolve, Nuke, Phoenix, DustBuster+ and Natron, on macOS, Windows and Linux, and from the command line for batch work.

It needs a GPU, and you still need to check every shot. If something moving leaves a trail, lower the tolerance for it.

Made for archives, educators and small restoration projects. Link in bio.

#filmrestoration #filmpreservation #filmarchive #davinciresolve #opensource
```

## YouTube Short (9:16)

Video: `fabiocolor-deflicker-1.1-9x16.mp4`, cover `cover-9x16.jpg`.

Title:
```
Fabiocolor Deflicker 1.1, free deflicker for film scans
```

Description:
```
A free, open-source OFX plugin that removes flicker from film scans and puts the grain back afterwards. DaVinci Resolve, Nuke, Phoenix, DustBuster+ and Natron, on macOS, Windows and Linux, plus a command line.

Download: https://github.com/fabiocolor/fabiocolor-deflicker

Footage: Breathless (1983) and Point Blank (1967) trailers, Fabio Bedoya collection. Emigrants Landing at Ellis Island (1903), Library of Congress, Paper Print Collection.
```

## YouTube (16:9)

Video: `demo-1.1.mp4`, thumbnail `cover-16x9.jpg`.

Title:
```
Fabiocolor Deflicker 1.1: free, open-source deflicker for film scans
```

Description:
```
Fabiocolor Deflicker is a free, open-source OFX plugin that removes flicker from film scans. Flicker is the brightness and colour pumping between frames that comes from uneven exposure, processing or printing.

It compares each frame with up to five frames on either side, lined up with optical flow, and evens out brightness and colour where the frames agree. The temporal filter also softens grain, so Texture Recovery puts the grain and fine detail of the original frame back afterwards. Context stops at edit points, so a shot never borrows frames from the next one.

In this video it runs in Nuke 17.1 on macOS (Metal), Phoenix Finish 2025.4, DustBuster+ 15 and Natron 2.5 on Windows (CUDA), and from the command line.

New in 1.1: renamed controls in two groups (Flicker and Texture), and installers for macOS, Windows and Linux with the command line as an option. Same pixels as 1.0 for the same settings.

Limits: it needs a GPU (Metal, CUDA or OpenCL), there is no CPU fallback. The installers are unsigned, so your system will warn you the first time.

Download and docs: https://github.com/fabiocolor/fabiocolor-deflicker
Release notes: https://github.com/fabiocolor/fabiocolor-deflicker/releases/tag/v1.1.0

Footage: Breathless (1983) and Point Blank (1967) trailers, Fabio Bedoya collection. Emigrants Landing at Ellis Island (1903), Library of Congress, Paper Print Collection.
```

## LinkedIn (16:9)

Video: `demo-1.1.mp4` as native video, thumbnail `cover-16x9.jpg`.

```
Hi everybody,

Fabiocolor Deflicker 1.1 is out. It's the free, open-source OFX plugin I've been building to remove flicker from film scans, for DaVinci Resolve, Nuke, Phoenix, DustBuster+, Natron and other OFX hosts.

It compares each frame with up to five frames on either side, lined up with optical flow, and evens out brightness and colour where the frames agree. Because that also softens the grain, Texture Recovery puts the grain and fine detail of the original frame back afterwards. It stops at edit points, so you can put it on a whole timeline.

In 1.1 the controls are simpler, and there are installers for macOS, Windows and Linux. It also runs from the command line, with the same engine and the same pixels as the plugin, for batch work on DPX and EXR.

To be honest about the limits: it needs a GPU, there is no CPU fallback. If a moving highlight smears or fast movement leaves a ghost, you need to lower the tolerance for it. So you still need to check every shot.

It's made for archives, educators and small restoration projects. If you try it and something doesn't work, just open an issue on GitHub.

https://github.com/fabiocolor/fabiocolor-deflicker

Footage: Breathless (1983) and Point Blank (1967) trailers, from my collection. Emigrants Landing at Ellis Island (1903), Library of Congress.

#filmrestoration #filmpreservation #filmarchive #opensource
```

## X (16:9)

Video: `demo-1.1.mp4`.

```
Fabiocolor Deflicker 1.1 is out.

A free, open-source plugin that removes flicker from film scans and puts the grain back afterwards. Resolve, Nuke, Phoenix, DustBuster+ and Natron, on macOS, Windows and Linux, plus a command line.

https://github.com/fabiocolor/fabiocolor-deflicker
```
