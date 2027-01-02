"""Headless Fabiocolor Deflicker: the OFX plugin's engine without an OFX host.

    fabiocolor-deflicker render --input SHOT/ --output OUT/ [controls] [--frames A-B] [--region X,Y,W,H]
    fabiocolor-deflicker measure --input SHOT/ [--against SOURCE/] [--region X,Y,W,H]
    fabiocolor-deflicker controls
    fabiocolor-deflicker guide

Each target frame is rendered exactly as the plugin renders it: the window is
the target and up to five frames either side, never crossing the shot
boundaries, passed to the plugin's GPU engine (engine_library). Only target
frames are written. A JSON summary goes to stdout and next to the output.

With --region the engine gets that rectangle of every frame as its own
picture, as the plugin does with a region of interest a host supplies. The
rest of each written frame keeps the source's values.

measure reads frames and prints how far each one sits from its two neighbours:
flicker is a change over time and is measured before a render and after it.
guide prints the instructions for an agent that are also in controls.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
from itertools import islice
import math
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np

from . import engine_library as engines
from . import image_sequence as images

SCHEMA = 'fabiocolor-deflicker-headless/1'
PLUGIN_ID = 'com.fabiocolor.FabiocolorDeflicker'
PLUGIN_VERSION = '1.3.0'
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NO_ENGINE = 0, 1, 2, 3
MOVEMENTS = ('slow', 'moderate', 'fast')          # the engine's motion search ranges, in order
TEXTURE_SCALES = ('resolution', 'height')

# The plugin's controls (ofx/src/deflicker.cpp, defineControls), with their OFX
# names, labels, defaults and ranges.
CONTROLS = [
    {'name': 'movement', 'option': '--movement', 'label': 'Movement', 'group': 'Flicker', 'type': 'choice',
     'choices': list(MOVEMENTS), 'plugin_choices': ['Slow', 'Moderate', 'Fast'], 'default': 'slow',
     'hint': 'How far the picture moves between frames. Use fast for quick pans and action; slow is quicker to render.'},
    {'name': 'brightness_tolerance', 'option': '--brightness-tolerance', 'label': 'Brightness Tolerance',
     'group': 'Flicker', 'type': 'double', 'default': 100.0, 'min': 0.0, 'max': 100.0,
     'hint': "How different a neighbouring frame's brightness may be and still count. Lower it if moving highlights smear."},
    {'name': 'colour_tolerance', 'option': '--colour-tolerance', 'label': 'Colour Tolerance',
     'group': 'Flicker', 'type': 'double', 'default': 100.0, 'min': 0.0, 'max': 100.0,
     'hint': "How different a neighbouring frame's colour may be and still count. Lower it if colours bleed between frames."},
    {'name': 'motion_tolerance', 'option': '--motion-tolerance', 'label': 'Motion Tolerance',
     'group': 'Flicker', 'type': 'double', 'default': 100.0, 'min': 0.0, 'max': 100.0,
     'hint': 'How much uncertain motion is still trusted. Lower it if fast movement leaves ghosts.'},
    {'name': 'texture_recovery', 'option': '--texture-recovery', 'label': 'Texture Recovery', 'group': 'Texture',
     'type': 'double', 'default': 100.0, 'min': 0.0, 'max': 100.0, 'increment': 1.0,
     'hint': 'How much grain and fine detail to put back, in percent. 0 keeps only the flicker correction.'},
    {'name': 'texture_scale', 'option': '--texture-scale', 'label': 'Texture Scale', 'group': 'Texture',
     'type': 'choice', 'choices': list(TEXTURE_SCALES), 'plugin_choices': ['By resolution', 'By height'],
     'default': 'resolution',
     'hint': 'Size of the grain that is put back: by resolution (default), or by picture height as in earlier versions.'},
    {'name': 'source_frame_rate', 'option': '--source-frame-rate', 'label': 'Source Frame Rate', 'type': 'double',
     'default': 0.0, 'min': 0.0, 'max': 240.0,
     'hint': "The real frame rate when the host reports it wrongly. 0 uses the host's rate. Frames are never retimed; "
             'the engine does not use it, so it is only recorded in the summary.'},
]
# Each control's name is the plugin's parameter id (tests/test_headless_cli.py checks it against the source).
CONTROLS = [{'name': control['name'], 'ofx_id': control['name'], **control} for control in CONTROLS]

# Options of render that are not plugin controls. In a host, the host does these.
RENDER_OPTIONS = [
    {'name': 'input', 'option': '--input', 'type': 'path', 'required': True,
     'hint': 'Sequence folder, one frame file (its numbered siblings give the context) or a NAME.####.EXT pattern. '
             'DPX or EXR.', 'plugin_equivalent': 'The clip the effect is on.'},
    {'name': 'output', 'option': '--output', 'type': 'path', 'required': True,
     'hint': 'Output folder. Never the input folder or inside it; existing files are never overwritten.',
     'plugin_equivalent': "The host's render."},
    {'name': 'frames', 'option': '--frames', 'type': 'frame list', 'default': None,
     'hint': 'Target frames to write, for example 1001-1100 or 1001,1005,1010-1020. Default: the frame given as '
             '--input, else every frame of the shot. Context frames are read but not written.',
     'plugin_equivalent': "The host's render range."},
    {'name': 'shot_range', 'option': '--shot-range', 'type': 'FIRST-LAST', 'default': None,
     'hint': 'The shot. Temporal context never crosses its first and last frame. Default: the whole sequence on disk.',
     'plugin_equivalent': "The clip's edit points, which the host reports."},
    {'name': 'cut', 'option': '--cut', 'type': 'frame', 'repeatable': True, 'default': [],
     'hint': 'A new shot starts at this frame. Context never crosses a cut. A cut outside the shot is refused.',
     'plugin_equivalent': "The host's edit points between clips."},
    {'name': 'region', 'option': '--region', 'type': 'X,Y,WIDTH,HEIGHT', 'default': None,
     'hint': 'Work only inside this rectangle, in whole pixels from the top left corner, at least 2 x 2 and inside '
             "the picture. The engine gets it as its own picture; the rest of each frame keeps the source's values. "
             'Default: the whole picture.',
     'plugin_equivalent': "A region of interest, window, shape or mask of the host."},
    {'name': 'output_format', 'option': '--output-format', 'type': 'choice', 'choices': ['same', 'exr', 'dpx'],
     'default': 'same',
     'hint': 'same keeps the input format. EXR keeps every float value. DPX clips to 0..1 and rounds to code values, '
             'and counts both in the summary.', 'plugin_equivalent': "The host's output format."},
    {'name': 'exr_pixel_type', 'option': '--exr-pixel-type', 'type': 'choice', 'choices': ['float', 'half'],
     'default': 'float', 'hint': 'EXR output only. float keeps every engine value. Refused with DPX output.',
     'plugin_equivalent': "The host's output format."},
    {'name': 'exr_compression', 'option': '--exr-compression', 'type': 'choice', 'choices': ['zip', 'piz', 'none'],
     'default': 'zip', 'hint': 'EXR output only; all three are lossless. Refused with DPX output.',
     'plugin_equivalent': "The host's output format."},
    {'name': 'dpx_bit_depth', 'option': '--dpx-bit-depth', 'type': 'choice', 'choices': [10, 16], 'default': None,
     'hint': 'DPX output only. Default: the input DPX depth when it is 10 or 16, else 16. Refused with EXR output.',
     'plugin_equivalent': "The host's output format."},
    {'name': 'backend', 'option': '--backend', 'type': 'choice', 'choices': ['auto', 'cuda', 'opencl', 'metal'],
     'default': 'auto',
     'hint': 'auto picks as the plugin does: CUDA where usable, else OpenCL; Metal on macOS. cuda and opencl exist '
             'on Windows and Linux, metal on macOS.', 'plugin_equivalent': "The plugin's own engine choice."},
    {'name': 'dry_run', 'option': '--dry-run', 'type': 'flag', 'default': False,
     'hint': 'Check inputs, controls, windows, output files and the engine library, and print the plan. Nothing is '
             'rendered or written.', 'plugin_equivalent': None},
]
RENDER_OPTIONS = [{'name': option['name'], 'ofx_id': None, **option} for option in RENDER_OPTIONS]

PLACE = ('Where this tool sits. Usual signal path for a film scan: 1. signal adjustment (Faded Balancer, '
         '`faded-balancer`); 2. stabilisation and position (FilmGate Stabilizer, `fgs_cli`, then Fabiocolor '
         'Deflicker, `fabiocolor-deflicker`); 3. damage fixes (Advanced Dirt Removal, `adr`, for single-frame dust '
         'and dirt, then scratches and larger damage); 4. long steps such as diffusion healing last, in the '
         'background. It is the usual order, not a law: each step should receive the best signal the steps before '
         'it can give, a step whose damage the shot does not have is skipped, and a step may start from an earlier '
         'version when a later one cost it something it needs.')

# Instructions for an agent: `fabiocolor-deflicker guide`, and "guide" in `fabiocolor-deflicker controls`.
GUIDE = (
    'Fabiocolor Deflicker command line: guide for an agent',
    '',
    'WHAT IT IS FOR',
    'It removes flicker from film scans: brightness and colour that pump from frame to frame through a shot, from '
    'uneven exposure, processing or printing.',
    'Each frame is compared with up to five frames on either side of it, inside the same shot. The neighbours are '
    'lined up with optical flow and blended where they agree with the frame, which evens out brightness and colour. '
    'Grain and fine detail of the original frame are put back afterwards.',
    "It runs the OFX plugin's own GPU engine on numbered DPX or EXR frames, so the same decoded frames and controls "
    'give the pixels the plugin gives. It applies no retime and no colour, log or transfer conversion. It is not a '
    'repair for dust, scratches or other damage on single frames.',
    '',
    'COMMANDS',
    'fabiocolor-deflicker guide: this text.',
    'fabiocolor-deflicker controls: every plugin control and render option as JSON, with plugin ids, defaults, '
    'ranges and choices, and this guide.',
    'fabiocolor-deflicker measure: how far each frame of a shot sits from its neighbours, before a render, or of a '
    'render against its source. It needs no GPU and writes nothing.',
    'fabiocolor-deflicker render: the render. Run it with --dry-run first: that checks the frames, the windows and '
    'the output files, finds the engine library without loading it, and writes nothing.',
    '',
    PLACE,
    '',
    'MEASURE FIRST: FLICKER IS NEVER DIAGNOSED FROM STILLS',
    'One frame of a flickering shot looks fine. Flicker is a change over time, so do not diagnose it, or rule it '
    'out, from single frames or a contact sheet. Measure the shot over time:',
    '  fabiocolor-deflicker measure --input SHOT --shot-range FIRST-LAST --region X,Y,WIDTH,HEIGHT',
    'Every frame is compared with the average of the frame before and the frame after in its shot, as the median '
    'over the picture area, in brightness (luma) and in each colour record, in percent of the picture level.',
    'frame_to_frame_percent is the size of that change through the measured frames. One colour record well above '
    'the others, or a high red_against_green or blue_against_green, is a tint that pulses rather than brightness. '
    'worst_frames names the frames furthest from their neighbours: look at those beside their neighbours.',
    'Give one shot at a time (--shot-range, --cut) and only the picture (--region). A frame at a shot edge has one '
    'neighbour and is not measured, and borders that do not change weaken the figure.',
    'The figures are evidence, not a verdict. Light that really changes in the scene measures the same way. A slow '
    'drift over seconds, and flicker in a small part of the picture, do not show. When a person sees flicker in '
    'playback, that outweighs a low figure.',
    '',
    'WORK AS THE PLUGIN IS WORKED',
    '1. The shot. Temporal context must stay inside one shot. The shot is the whole sequence on disk unless '
    '--shot-range FIRST-LAST sets it. --cut FRAME starts a new shot at FRAME and can be repeated. --frames limits '
    'which frames are written and leaves the context intact.',
    '2. The picture. On frames with overscan (frame edges, perforations, an optical sound track) give '
    '--region X,Y,WIDTH,HEIGHT, in whole pixels from the top left corner. The engine gets the rectangle as its own '
    "picture, and everything outside keeps the source's values.",
    "3. Defaults first. Render with no control options. The defaults are the plugin's: --movement slow, the three "
    'tolerances at 100, --texture-recovery 100, --texture-scale resolution.',
    '4. Check the result over time against its input (see below).',
    '5. Then one change at a time, each render into a fresh output folder, and measure again. Changing several '
    'controls at once hides which one did what.',
    '',
    'WHICH CONTROL ANSWERS WHICH FAULT',
    'Flicker remains. The three tolerances are strongest at 100, their default: raise one only if it was lowered. '
    'Where the picture moves (pans, handheld camera, action) slow can miss the motion: raise --movement one step, '
    'from slow to moderate to fast. slow is the quickest to render.',
    'Flicker remains in one part of the picture. --texture-recovery also sets how broad the correction is. At 100 '
    "only broad changes of brightness and colour are applied and all finer detail stays the source's. Lower values "
    'apply finer parts of the blend too, so lower --texture-recovery in steps and watch the grain, which it smooths.',
    'Moving things leave ghosts or double edges. Lower --motion-tolerance: uncertain motion is trusted less. If the '
    'whole picture moves fast, raise --movement first.',
    'Moving highlights or a flash smear into the following frames. Lower --brightness-tolerance.',
    'Colours bleed between frames, for example a red object passing a grey wall. Lower --colour-tolerance.',
    'Colour pulsing remains. --colour-tolerance is strongest at 100: raise it if it was lowered. At 100, treat it '
    'as flicker that remains (--movement).',
    'Texture or grain is softened. Raise --texture-recovery: 100, the default, puts back the most, and 0 keeps only '
    'the flicker correction. --texture-scale sets the size of the grain put back: resolution (default) follows the '
    'size of the picture, or of --region; height follows the picture height as earlier versions did, and is only '
    'for matching renders made with them.',
    'A cut is pulled into its neighbours. Mark it: --cut FRAME with the first frame of the new shot, or '
    '--shot-range for one shot. Context never crosses them.',
    'A flash frame or a damaged frame is pulled into its neighbours. Lower --brightness-tolerance. To keep it out '
    'of its neighbours altogether, make it a shot of its own: --cut at that frame and --cut at the frame after it.',
    'Borders, overscan or a sound track pull the result. Give --region with the picture only.',
    'Lowering a tolerance weakens the flicker correction as well. Lower in steps and measure after each.',
    '',
    'CHECK A RENDER AGAINST ITS INPUT, OVER TIME',
    '  fabiocolor-deflicker measure --input RENDER --against SOURCE --region X,Y,WIDTH,HEIGHT',
    'The same frames of both are measured, with the cuts and the region given. change gives each figure for the '
    'source and for the render: frame_to_frame_percent should fall, and the worst frames of the source should no '
    'longer stand out. If it has not fallen, change one control and render again into a fresh folder.',
    'The render receipt (fabiocolor-deflicker-render.json in the output folder, also printed) records every setting '
    'used, the engine, and for each frame its window, the SHA-256 of the written file and its change from the '
    'source (mean, maximum and RMS).',
    'Texture, grain and ghosts are judged on full-size frames and in playback, not from these figures.',
    '',
    'OUTPUT FORMAT',
    '--output-format same (default) keeps the input format. EXR FLOAT keeps every engine value. The correction can '
    'move values slightly below 0 or above 1: DPX output clips them and rounds to code values, and counts both in '
    'the receipt (clipped_low, clipped_high, max_clip_error, max_quantization_error). DPX output keeps a 10 or '
    '16-bit input depth and is 16-bit otherwise (--dpx-bit-depth).',
    "With --region, the pixels outside the rectangle are the source's own values in float EXR, and in DPX at the "
    'input bit depth.',
    '',
    'WHAT IS REFUSED',
    "A value outside a control's range is refused (exit 2) and never clamped. The plugin refuses the same values "
    'when it renders.',
    'Also refused with exit 2, before anything is rendered: a region that is not inside the picture or is smaller '
    'than 2 x 2, a --cut outside the shot, target frames outside the shot or not on disk, context frames missing '
    'inside a shot (mark the gap with --cut), an option for the other output format (--dpx-bit-depth with EXR '
    'output, --exr-pixel-type or --exr-compression with DPX output), --engine-library without --backend, an output '
    'folder that is the input folder or inside it, and any output file that already exists.',
    'Exit 3 means no usable engine library or GPU. Exit 1 is a failure while rendering; the receipt lists the '
    'frames already written.',
    '',
    'NEVER',
    'Never write over source scans or an accepted render. Use a fresh output folder for every render.',
    'Never judge flicker, or a deflickered result, from one frame.',
    'Never run across cuts without marking them, or on an overscanned frame without --region.',
    'Never change several controls between two renders.',
    '--source-frame-rate does not change pixels: it is only recorded, and frames are never retimed.',
)


class UsageError(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def controls_document():
    return {'schema': SCHEMA, 'plugin': {'identifier': PLUGIN_ID, 'version': PLUGIN_VERSION},
            'controls': CONTROLS,
            'render_options': RENDER_OPTIONS,
            'auto_modes': [],
            'guide': list(GUIDE),
            'notes': ['The plugin has no automatic or analysis modes, no presets, no buttons and no view or '
                      'diagnostic output: every control is a fixed value.',
                      "A value outside a control's range is refused (exit 2), never clamped. The plugin refuses "
                      'the same values when it renders.',
                      'The controls cannot be animated in the plugin, and are one value for a render here.',
                      'Temporal window: the target frame and up to 5 frames either side, inside its shot.',
                      'Picture area: --region X,Y,WIDTH,HEIGHT gives the engine that rectangle as its own picture, '
                      "as the plugin does with a host's region of interest. It is not a plugin control."]}


# ----------------------------------------------------------------------------- arguments

def _unit(name, low, high):
    def parse(text):
        try:
            value = float(text)
        except ValueError:
            raise argparse.ArgumentTypeError(f'{name} must be a number')
        if not math.isfinite(value) or value < low or value > high:
            raise argparse.ArgumentTypeError(f'{name} must be between {low:g} and {high:g}')
        return value
    return parse


def parse_frames(text):
    """'1001-1010,1020' -> sorted unique frame numbers."""
    frames = set()
    for part in text.replace(' ', '').split(','):
        if not part:
            continue
        if '-' in part[1:]:
            split = part.index('-', 1)
            a, b = int(part[:split]), int(part[split + 1:])
            if b < a:
                raise UsageError(f'frame range {part} runs backwards')
            frames.update(range(a, b + 1))
        else:
            frames.add(int(part))
    if not frames:
        raise UsageError('empty frame list')
    return sorted(frames)


def _range(text):
    frames = parse_frames(text)
    if frames != list(range(frames[0], frames[-1] + 1)):
        raise UsageError(f'--shot-range {text} must be one contiguous FIRST-LAST range')
    return frames[0], frames[-1]


def parse_region(text):
    """'X,Y,WIDTH,HEIGHT' in pixels from the top left corner -> (x, y, width, height)."""
    parts = text.replace(' ', '').split(',')
    try:
        x, y, width, height = (int(part) for part in parts)
    except ValueError:
        raise UsageError(f'--region {text} must be X,Y,WIDTH,HEIGHT in whole pixels from the top left corner')
    if x < 0 or y < 0 or width < 1 or height < 1:
        raise UsageError(f'--region {text}: X and Y start at 0, and WIDTH and HEIGHT are at least 1')
    if width < 2 or height < 2:
        raise UsageError(f'--region {text}: the engine needs a picture of at least 2 x 2 pixels')
    return x, y, width, height


def check_region(region, layout):
    """Refuses a region that is not inside the picture."""
    x, y, width, height = region
    if x + width > layout.width or y + height > layout.height:
        raise UsageError(f'--region {x},{y},{width},{height} is not inside the {layout.width}x{layout.height} picture')
    return {'x': x, 'y': y, 'width': width, 'height': height,
            'whole_picture': (x, y, width, height) == (0, 0, layout.width, layout.height)}


def build_parser():
    parser = argparse.ArgumentParser(
        prog='fabiocolor-deflicker render',
        description='Render Fabiocolor Deflicker headless with the OFX plugin\'s own engine. Reads DPX/EXR '
                    'sequences or single frames, uses neighbouring frames for temporal context, writes only the '
                    'target frames to a separate folder and prints a JSON summary.',
        epilog='Exit status: 0 success, 1 render/IO failure, 2 invalid arguments or refused output, '
               '3 no usable engine. Other commands: fabiocolor-deflicker guide (how to work with it, for an agent), '
               'fabiocolor-deflicker controls (every control and option as JSON), fabiocolor-deflicker measure '
               '(frame-to-frame change of a shot, before and after a render).')
    io = parser.add_argument_group('input and output')
    io.add_argument('--input', '-i', required=True,
                    help='Sequence folder, one frame file (its numbered siblings give temporal context), or a '
                         'NAME.####.EXT / NAME.%%07d.EXT pattern. DPX (8/10/12/16-bit RGB/RGBA) or EXR (HALF/FLOAT).')
    io.add_argument('--output', '-o', required=True,
                    help='Output folder (created if missing). Must not be the input folder or inside it; '
                         'existing files are never overwritten.')
    io.add_argument('--frames', '-f',
                    help='Target frames to write, e.g. 1001-1100 or 1001,1005,1010-1020. Default: the frame given '
                         'as --input file, else every frame of the shot range.')
    io.add_argument('--shot-range',
                    help='FIRST-LAST frames of the shot (the edit points). Temporal context never crosses them. '
                         'Default: the whole sequence on disk.')
    io.add_argument('--cut', action='append', type=int, default=[], metavar='FRAME',
                    help='A new shot starts at FRAME (repeatable). Context never crosses a cut. '
                         'A cut outside the shot is refused.')
    io.add_argument('--output-format', choices=['same', 'exr', 'dpx'], default='same',
                    help='Output file format. same (default) keeps the input format. EXR keeps every float value; '
                         'DPX quantizes and clips to 0..1 (clipped samples are counted in the summary).')
    io.add_argument('--exr-pixel-type', choices=['float', 'half'],
                    help='EXR output channel type (default float, lossless for the engine output). '
                         'Refused with DPX output.')
    io.add_argument('--exr-compression', choices=['zip', 'piz', 'none'],
                    help='EXR output compression (default zip; all lossless). Refused with DPX output.')
    io.add_argument('--dpx-bit-depth', type=int, choices=[10, 16],
                    help='DPX output bit depth. Default: the input DPX depth (10 or 16), else 16. '
                         'Refused with EXR output.')
    io.add_argument('--summary', help='Summary JSON path (default OUTPUT/fabiocolor-deflicker-render.json).')
    area = parser.add_argument_group('picture area')
    area.add_argument('--region', metavar='X,Y,WIDTH,HEIGHT',
                      help='Work only inside this rectangle, in pixels from the top left corner: for example the '
                           'picture without the optical sound track or the frame edges. The engine gets the rectangle '
                           "as its own picture, as the plugin does with a host's region of interest, so nothing "
                           'outside it is measured or changed. Default: the whole picture.')
    controls = parser.add_argument_group('plugin controls (same defaults and ranges as the OFX plugin)')
    controls.add_argument('--movement', default='slow', type=str.lower, choices=MOVEMENTS,
                          help='Movement: how far the picture moves between frames (default slow).')
    controls.add_argument('--brightness-tolerance', type=_unit('brightness tolerance', 0, 100), default=100.0,
                          help='Brightness Tolerance, 0..100 (default 100).')
    controls.add_argument('--colour-tolerance', '--color-tolerance', dest='colour_tolerance',
                          type=_unit('colour tolerance', 0, 100), default=100.0,
                          help='Colour Tolerance, 0..100 (default 100).')
    controls.add_argument('--motion-tolerance', type=_unit('motion tolerance', 0, 100), default=100.0,
                          help='Motion Tolerance, 0..100 (default 100).')
    controls.add_argument('--texture-recovery', '--texture', dest='texture_recovery',
                          type=_unit('texture recovery', 0, 100), default=100.0,
                          help='Texture Recovery in percent, 0..100 (default 100; 0 = flicker correction only).')
    controls.add_argument('--texture-scale', default='resolution', type=str.lower, choices=TEXTURE_SCALES,
                          help='Texture Scale: resolution (default) or height.')
    controls.add_argument('--source-frame-rate', type=_unit('source frame rate', 0, 240), default=0.0,
                          help='Source Frame Rate, 0..240 (default 0 = from the source). Recorded only; '
                               'pixels are unaffected.')
    run = parser.add_argument_group('execution')
    run.add_argument('--backend', choices=['auto', *engines.backends_for_platform()], default='auto',
                     help='Engine backend. auto picks as the plugin does: CUDA where usable, else OpenCL (Metal on macOS).')
    run.add_argument('--engine-library', help='Path to the engine library (fcd_cuda_engine.dll, ...). Needs --backend.')
    run.add_argument('--dry-run', action='store_true',
                     help='Validate inputs, controls and outputs and print the plan (windows, files, engine library) '
                          'without rendering or writing anything.')
    run.add_argument('--quiet', '-q', action='store_true', help='No progress lines on stderr.')
    run.add_argument('--io-threads', type=int, default=min(8, os.cpu_count() or 4), help=argparse.SUPPRESS)
    return parser


# ----------------------------------------------------------------------------- planning

def _shot_bounds(frame, shot, cuts):
    start, end = shot
    for cut in cuts:
        if cut <= frame:
            start = max(start, cut)
        else:
            end = min(end, cut - 1)
    return start, end


def _inside(child, parent):
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _shot_and_cuts(args, sequence):
    available = sorted(sequence.frames)
    shot = _range(args.shot_range) if args.shot_range else (available[0], available[-1])
    cuts = sorted(set(args.cut))
    stray = [cut for cut in cuts if not shot[0] <= cut <= shot[1]]
    if stray:
        raise UsageError(f'--cut {_compact(stray)} is outside the shot {shot[0]}-{shot[1]}; '
                         'give the first frame of a new shot inside it')
    return available, shot, cuts


def plan(args):
    sequence, given = images.discover(args.input)
    output = Path(args.output).expanduser().resolve()
    if output == sequence.directory or _inside(output, sequence.directory):
        raise UsageError(f'refusing to write into the input folder {sequence.directory}; choose a separate --output')
    if output.exists() and not output.is_dir():
        raise UsageError(f'--output {output} exists and is not a folder')
    if args.engine_library and args.backend == 'auto':
        raise UsageError('--engine-library needs an explicit --backend')
    available, shot, cuts = _shot_and_cuts(args, sequence)
    region = parse_region(args.region) if args.region else None
    if args.frames:
        targets = parse_frames(args.frames)
    elif given is not None:
        targets = [given]
    else:
        targets = [f for f in available if shot[0] <= f <= shot[1]]
    if not targets:
        raise UsageError('no target frames')
    missing = [f for f in targets if f not in sequence.frames]
    if missing:
        raise UsageError(f'target frames not on disk: {_compact(missing)}')
    outside = [f for f in targets if not shot[0] <= f <= shot[1]]
    if outside:
        raise UsageError(f'target frames outside --shot-range {shot[0]}-{shot[1]}: {_compact(outside)}')
    windows = []
    for frame in targets:
        start, end = _shot_bounds(frame, shot, cuts)
        lo, hi = max(start, frame - engines.CONTEXT), min(end, frame + engines.CONTEXT)
        gap = [f for f in range(lo, hi + 1) if f not in sequence.frames]
        if gap:
            raise UsageError(f'frame {frame} needs context frames {lo}-{hi} but {_compact(gap)} are missing; '
                             'mark the gap as a shot boundary with --cut or --shot-range')
        windows.append({'frame': frame, 'window': [lo, hi], 'center': frame - lo, 'shot': [start, end]})

    out_format = sequence.format if args.output_format == 'same' else args.output_format
    # An option for the other output format would change nothing: refuse it rather than ignore it.
    if out_format == 'exr' and args.dpx_bit_depth:
        raise UsageError('--dpx-bit-depth applies to DPX output, and the output format is EXR')
    for option, value in (('--exr-pixel-type', args.exr_pixel_type), ('--exr-compression', args.exr_compression)):
        if out_format == 'dpx' and value:
            raise UsageError(f'{option} applies to EXR output, and the output format is DPX')
    out_ext = '.exr' if out_format == 'exr' else '.dpx'
    if sequence.extension.lower() == out_ext:
        out_ext = sequence.extension
    summary = Path(args.summary).expanduser().resolve() if args.summary else output / 'fabiocolor-deflicker-render.json'
    if _inside(summary, sequence.directory):
        raise UsageError('refusing to write the summary into the input folder')
    if summary.exists():
        raise UsageError(f'summary {summary} already exists; outputs are never overwritten')
    inputs = {p.resolve() for p in sequence.frames.values()}
    files = []
    for row in windows:
        name = sequence.name(row['frame'], out_ext) if sequence.padding else f'{sequence.prefix}{out_ext}'
        path = output / name
        if path.resolve() in inputs:
            raise UsageError(f'refusing to overwrite input {path}')
        if path.exists():
            raise UsageError(f'{path} already exists; outputs are never overwritten (choose a new --output)')
        row['output'] = str(path)
        row['input'] = str(sequence.frames[row['frame']])
        files.append(path)
    return {'sequence': sequence, 'targets': targets, 'shot': shot, 'cuts': cuts, 'windows': windows,
            'output': output, 'summary': summary, 'format': out_format, 'region': region,
            'exr_pixel_type': args.exr_pixel_type or 'float', 'exr_compression': args.exr_compression or 'zip'}


def _compact(frames):
    frames = sorted(frames)
    runs, start = [], frames[0]
    for a, b in zip(frames, frames[1:] + [None]):
        if b != a + 1:
            runs.append(str(start) if start == a else f'{start}-{a}')
            start = b
    return ','.join(runs)


def _params(args):
    return {'movement': args.movement, 'brightness_tolerance': args.brightness_tolerance,
            'colour_tolerance': args.colour_tolerance, 'motion_tolerance': args.motion_tolerance,
            'texture_recovery': args.texture_recovery, 'texture_scale': args.texture_scale,
            'source_frame_rate': args.source_frame_rate}


def engine_controls(params):
    """The engine's arguments for the controls, converted exactly as the plugin converts them."""
    return {'motion_range': engines.MOTION_RANGES[MOVEMENTS.index(params['movement'])],
            'detail': params['texture_recovery'] / 100.0, 'legacy_detail': params['texture_scale'] == 'height',
            'luma': params['brightness_tolerance'], 'chroma': params['colour_tolerance'],
            'motion': params['motion_tolerance']}


def _layout_summary(layout, sequence):
    row = {'width': layout.width, 'height': layout.height, 'channels': layout.channels}
    if isinstance(layout, images.DpxLayout):
        row.update(bit_depth=layout.bits, packing=layout.packing, endian='big' if layout.endian == '>' else 'little',
                   dpx_transfer=layout.transfer, dpx_colorimetric=layout.colorimetric,
                   decode='code / (2^bits - 1); no transfer, log or colour conversion')
    else:
        row.update(pixel_type=layout.pixel_type, decode='channel values as stored (HALF widened exactly)')
    return row


# ----------------------------------------------------------------------------- rendering

def _stats(source, result):
    delta = np.subtract(result, source, dtype=np.float64)
    np.abs(delta, out=delta)
    mean_abs_delta, max_abs_delta = float(delta.mean()), float(delta.max())
    np.square(delta, out=delta)
    return {
        'input_mean_rgb': [float(channel.mean(dtype=np.float64)) for channel in np.moveaxis(source, -1, 0)],
        'output_mean_rgb': [float(channel.mean(dtype=np.float64)) for channel in np.moveaxis(result, -1, 0)],
        'output_min': float(result.min()), 'output_max': float(result.max()),
        'mean_abs_delta': mean_abs_delta, 'max_abs_delta': max_abs_delta,
        'rms_delta': float(np.sqrt(delta.mean())),
    }


class FrameCache:
    def __init__(self, sequence, pool, region=None):
        self.sequence, self.pool, self.frames = sequence, pool, {}
        self.pending = {}
        self.geometry = None
        self.region = region

    def _load(self, frame):
        pixels, layout = images.read_frame(self.sequence.frames[frame])
        rgb = np.ascontiguousarray(pixels[..., :3], dtype=np.float32)
        if not np.isfinite(rgb).all():
            raise ValueError(f'frame {frame}: nonfinite RGB input')
        alpha = np.ascontiguousarray(pixels[..., 3]) if pixels.shape[-1] == 4 else None
        # What the engine gets: the whole picture, or the region as its own picture.
        picture = rgb
        if self.region:
            x, y, width, height = self.region
            check_region(self.region, layout)
            picture = np.ascontiguousarray(rgb[y:y + height, x:x + width])
        return rgb, alpha, layout, picture

    def prefetch(self, frames, limit=None):
        missing = (frame for frame in frames if frame not in self.frames and frame not in self.pending)
        for frame in islice(missing, limit):
            self.pending[frame] = self.pool.submit(self._load, frame)

    def window(self, lo, hi):
        """Returns the frames lo..hi and the wait for newly required frames."""
        for stale in [f for f in self.frames if f < lo or f > hi]:
            del self.frames[stale]
        needed = [f for f in range(lo, hi + 1) if f not in self.frames]
        started = time.perf_counter()
        self.prefetch(needed)
        for frame in needed:
            loaded = self.pending.pop(frame).result()
            layout = loaded[2]
            geometry = (layout.width, layout.height, layout.channels)
            if self.geometry is None:
                self.geometry = geometry
            elif geometry != self.geometry:
                raise ValueError(f'frame {frame} is {geometry[0]}x{geometry[1]} with {geometry[2]} channels; '
                                 f'the sequence is {self.geometry[0]}x{self.geometry[1]} with {self.geometry[2]}')
            self.frames[frame] = loaded
        return [self.frames[f] for f in range(lo, hi + 1)], time.perf_counter() - started, len(needed)


def _dpx_bits(requested, layout):
    """The DPX output depth: as asked, else the input DPX depth when it is 10 or 16, else 16."""
    return requested or (layout.bits if isinstance(layout, images.DpxLayout) and layout.bits in (10, 16) else 16)


def _write(path, rgb, alpha, layout, args, planned):
    pixels = rgb if alpha is None else np.concatenate([rgb, alpha[..., None]], axis=-1)
    if planned['format'] == 'exr':
        header = layout.header if isinstance(layout, images.ExrLayout) else None
        quant = images.write_exr(path, pixels, planned['exr_pixel_type'], header, planned['exr_compression'])
    else:
        bits = _dpx_bits(args.dpx_bit_depth, layout)
        dpx_layout = layout if isinstance(layout, images.DpxLayout) else images.new_dpx_layout(*pixels.shape[1::-1], pixels.shape[2])
        quant = images.write_dpx(path, pixels, dpx_layout, bits, name=Path(path).name)
    return quant, engines.sha256(path)


def render(args, planned, summary, log):
    sequence = planned['sequence']
    params = _params(args)
    try:
        engine, selection = engines.open_engine(args.backend, args.engine_library)
    except engines.EngineError as exc:
        summary['backend'] = {'requested': args.backend, 'error': str(exc)}
        raise
    summary['backend'] = selection
    log(f"engine {selection['selected']} {selection['engine_identity']} ({selection['library']})")
    totals = {'read_seconds': 0.0, 'engine_seconds': 0.0, 'write_seconds': 0.0}
    planned['output'].mkdir(parents=True, exist_ok=True)
    first = min(sequence.frames)
    with engine, ThreadPoolExecutor(max(1, args.io_threads)) as pool, ThreadPoolExecutor(2) as writers:
        if sequence.format == 'exr' or planned['format'] == 'exr':
            summary['io'] = {'openexr_threads': images.configure_exr_threads()}
        region = planned['region']
        cache = FrameCache(sequence, pool, region)
        pending = []
        windows = planned['windows']
        for index, row in enumerate(windows):
            lo, hi = row['window']
            loaded, read_seconds, fresh = cache.window(lo, hi)
            if sequence.format == 'exr':
                # Queue at most one new source frame per upcoming window.
                # Small look-ahead overlaps decode with GPU work and export.
                for upcoming in windows[index + 1:index + 4]:
                    if len(cache.pending) >= 3:
                        break
                    start, end = upcoming['window']
                    cache.prefetch(range(start, end + 1), limit=1)
            if index == 0:
                summary['input'].update(_layout_summary(loaded[row['center']][2], sequence))
                if planned['format'] == 'dpx':
                    summary['output']['dpx_bit_depth'] = _dpx_bits(args.dpx_bit_depth, loaded[row['center']][2])
            started = time.perf_counter()
            result = engine.render([f[3] for f in loaded], row['center'], **engine_controls(params),
                                   keys=[f - first + 1 for f in range(lo, hi + 1)])
            engine_seconds = time.perf_counter() - started
            if not np.isfinite(result).all():
                raise RuntimeError(f'frame {row["frame"]}: nonfinite engine output')
            source, alpha, layout = loaded[row['center']][:3]
            if region:
                # The engine's picture goes back in its place; the rest of the frame is the source.
                x, y, width, height = region
                inside, result = result, source.copy()
                result[y:y + height, x:x + width] = inside
            record = {'frame': row['frame'], 'input': row['input'], 'output': row['output'],
                      'window': row['window'], 'center': row['center'], 'shot': row['shot'],
                      'frames_read': fresh, 'read_seconds': read_seconds, 'engine_seconds': engine_seconds,
                      'stats': _stats(source, result)}
            summary['frames'].append(record)
            totals['read_seconds'] += read_seconds
            totals['engine_seconds'] += engine_seconds

            def publish(record=record, result=result, alpha=alpha, layout=layout):
                started = time.perf_counter()
                quant, digest = _write(record['output'], result, alpha, layout, args, planned)
                record['write_seconds'] = time.perf_counter() - started
                record['stats'].update(quant)
                record['output_sha256'] = digest
                return record
            pending.append(writers.submit(publish))
            while len(pending) > 4:
                _finish(pending.pop(0), totals, log, args)
            log(f"frame {row['frame']} window {lo}-{hi} engine {engine_seconds:.3f}s")
        while pending:
            _finish(pending.pop(0), totals, log, args)
    return totals


def _finish(future, totals, log, args):
    record = future.result()
    totals['write_seconds'] += record['write_seconds']
    stats = record['stats']
    if stats.get('clipped_low') or stats.get('clipped_high'):
        log(f"frame {record['frame']}: {stats['clipped_low']} samples below 0 and {stats['clipped_high']} above 1 "
            'were clipped by DPX output (use --output-format exr to keep them)')


def run(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    log = (lambda message: None) if args.quiet else (lambda message: print(message, file=sys.stderr, flush=True))
    started = time.perf_counter()
    summary = {'schema': SCHEMA, 'status': 'running', 'exit_code': None, 'dry_run': bool(args.dry_run),
               'started_utc': _now(), 'finished_utc': None,
               'tool': {'command': 'fabiocolor-deflicker render', 'argv': list(sys.argv[1:] if argv is None else argv),
                        'plugin': PLUGIN_ID, 'plugin_version': PLUGIN_VERSION, 'python': platform.python_version(),
                        'platform': platform.platform()},
               'input': {'spec': args.input}, 'output': {'directory': str(Path(args.output).expanduser().resolve())},
               'params': _params(args), 'engine_controls': engine_controls(_params(args)),
               'frames': [], 'errors': [], 'warnings': []}
    planned = None
    rendering = False
    code = EXIT_OK
    try:
        planned = plan(args)
        sequence = planned['sequence']
        summary['input'].update({'directory': str(sequence.directory), 'pattern': sequence.pattern,
                                 'format': sequence.format, 'frames_on_disk': [min(sequence.frames), max(sequence.frames)],
                                 'frame_count_on_disk': len(sequence.frames)})
        summary['output'].update({'format': planned['format'], 'summary': str(planned['summary']),
                                  'exr_pixel_type': planned['exr_pixel_type'] if planned['format'] == 'exr' else None,
                                  'exr_compression': planned['exr_compression'] if planned['format'] == 'exr' else None,
                                  'dpx_bit_depth': args.dpx_bit_depth if planned['format'] == 'dpx' else None})
        summary['shot_range'] = list(planned['shot'])
        summary['cuts'] = planned['cuts']
        summary['targets'] = {'count': len(planned['targets']), 'frames': _compact(planned['targets'])}
        summary['region'] = None
        if planned['region'] or args.dry_run:
            _, layout = images.read_frame(planned['windows'][0]['input'])
            if planned['region']:
                summary['region'] = check_region(planned['region'], layout)
        if args.dry_run:
            summary['input'].update(_layout_summary(layout, sequence))
            if planned['format'] == 'dpx':
                summary['output']['dpx_bit_depth'] = _dpx_bits(args.dpx_bit_depth, layout)
            libraries = {}
            for backend in ([args.backend] if args.backend != 'auto' else engines.backends_for_platform()):
                try:
                    found = engines.find_library(backend, args.engine_library)
                except FileNotFoundError as exc:
                    found = None
                    summary['errors'].append({'message': str(exc)})
                libraries[backend] = str(found) if found else None
            summary['backend'] = {'requested': args.backend, 'libraries': libraries,
                                  'note': 'dry run: the engine is not loaded'}
            summary['plan'] = planned['windows']
            if not any(libraries.values()):
                summary['warnings'].append('no engine library found; a real run would exit 3')
            summary['status'] = 'dry_run'
        else:
            rendering = True
            summary['timings'] = render(args, planned, summary, log)
            summary['status'] = 'ok'
    except (UsageError, ValueError, FileNotFoundError) as exc:
        code = EXIT_USAGE if not rendering else EXIT_FAILED
        summary['errors'].append({'message': str(exc)})
    except engines.EngineError as exc:
        code = EXIT_NO_ENGINE if 'backend' in summary and 'error' in summary['backend'] else EXIT_FAILED
        summary['errors'].append({'message': str(exc)})
    except Exception as exc:  # any failure is reported in the summary and the exit code
        code = EXIT_FAILED
        summary['errors'].append({'message': f'{type(exc).__name__}: {exc}'})
    if code != EXIT_OK:
        summary['status'] = 'failed'
        done = {r['frame'] for r in summary['frames'] if 'output_sha256' in r}
        if summary['frames']:
            summary['warnings'].append(f'{len(done)} of {len(summary["frames"])} rendered frames were written before the failure')
    summary['exit_code'] = code
    summary['finished_utc'] = _now()
    summary.setdefault('timings', {})['total_seconds'] = time.perf_counter() - started
    text = json.dumps(summary, indent=2, allow_nan=False)
    if planned is not None and not args.dry_run and planned['output'].is_dir():
        try:
            with open(planned['summary'], 'x', encoding='utf-8') as handle:
                handle.write(text + '\n')
        except OSError as exc:
            print(f'cannot write summary {planned["summary"]}: {exc}', file=sys.stderr)
            code = code or EXIT_FAILED
    print(text)
    for error in summary['errors']:
        print(f"error: {error['message']}", file=sys.stderr)
    return code


# ----------------------------------------------------------------------------- measuring

MEASURE_ROWS, MEASURE_COLUMNS = 36, 64   # the picture area is averaged down to at most this many cells
LEVEL_OFFSET = 0.02                      # added before the logarithm, so noise in near-black does not count
RECORDS = ('luma', 'red', 'green', 'blue')


def build_measure_parser():
    parser = argparse.ArgumentParser(
        prog='fabiocolor-deflicker measure',
        description='Measure how far each frame of a shot sits from its two neighbours: flicker is a change over '
                    'time and cannot be seen in one frame. Every frame is compared with the average of the frame '
                    'before and the frame after in its shot, as the median over the picture area, in brightness '
                    'and in each colour record, in percent of the picture level. Needs no GPU, writes nothing and '
                    'prints JSON.',
        epilog='Exit status: 0 measured, 1 read failure, 2 invalid arguments or nothing to measure. The figures are '
               'evidence, not a verdict: light that really changes in the scene measures the same way, and a slow '
               'drift or flicker in a small part of the picture does not show.')
    parser.add_argument('--input', '-i', required=True,
                        help='The shot: a sequence folder, one frame file or a NAME.####.EXT pattern (DPX or EXR). '
                             'With --against, the render.')
    parser.add_argument('--against', metavar='SOURCE',
                        help='What --input was rendered from. The same frames of both are measured and compared.')
    parser.add_argument('--frames', '-f',
                        help='Frames to measure, e.g. 1001-1100. Default: the frame given as --input file, else '
                             'every frame of the shot. A frame is measured when the frame before and the frame '
                             'after are on disk and in its shot.')
    parser.add_argument('--shot-range', help='FIRST-LAST frames of the shot. Default: the whole sequence on disk.')
    parser.add_argument('--cut', action='append', type=int, default=[], metavar='FRAME',
                        help='A new shot starts at FRAME (repeatable). Frames are never compared across a cut.')
    parser.add_argument('--region', metavar='X,Y,WIDTH,HEIGHT',
                        help='Measure only this rectangle, in pixels from the top left corner: the picture without '
                             'the frame edges or the sound track. Default: the whole picture.')
    parser.add_argument('--per-frame', action='store_true', help='Add the figure of every measured frame.')
    parser.add_argument('--io-threads', type=int, default=min(8, os.cpu_count() or 4), help=argparse.SUPPRESS)
    return parser


def _levels(path, region):
    """Logarithm of the level of each cell of the picture area, per record (luma, red, green, blue)."""
    pixels, layout = images.read_frame(path)
    rgb = pixels[..., :3]
    if region:
        check_region(region, layout)
        x, y, width, height = region
        rgb = rgb[y:y + height, x:x + width]
    if not np.isfinite(rgb).all():
        raise ValueError(f'{path}: nonfinite RGB input')
    height, width = rgb.shape[:2]
    rows = np.linspace(0, height, min(MEASURE_ROWS, height) + 1).astype(int)
    columns = np.linspace(0, width, min(MEASURE_COLUMNS, width) + 1).astype(int)
    cells = np.add.reduceat(np.add.reduceat(rgb.astype(np.float64), rows[:-1], axis=0), columns[:-1], axis=1)
    cells /= (np.diff(rows)[:, None] * np.diff(columns)[None, :])[..., None]
    records = np.concatenate([(cells @ np.array([0.2126, 0.7152, 0.0722]))[..., None], cells], axis=-1)
    return np.log(np.maximum(records, 0.0) + LEVEL_OFFSET)


def _offsets(sequence, rows, region, pool):
    """{frame: percent it sits off the average of its two neighbours, per record}; rows are (before, frame, after)."""
    needed = sorted({frame for row in rows for frame in row})
    levels, offsets, queue = {}, {}, list(rows)
    for start in range(0, len(needed), 64):
        batch = needed[start:start + 64]
        levels.update(zip(batch, pool.map(lambda frame: _levels(sequence.frames[frame], region), batch)))
        while queue and queue[0][2] in levels:
            before, frame, after = queue.pop(0)
            if not levels[before].shape == levels[frame].shape == levels[after].shape:
                raise ValueError(f'frames {before}-{after} of {sequence.directory} differ in size')
            middle = levels[frame] - (levels[before] + levels[after]) / 2
            offsets[frame] = np.median(middle.reshape(-1, len(RECORDS)), axis=0) * 100.0
        for frame in [frame for frame in levels if not queue or frame < queue[0][0]]:
            del levels[frame]
    return offsets


def _flicker(offsets, frames, per_frame):
    table = np.array([offsets[frame] for frame in frames])

    def size(values):
        # A level that varies independently from frame to frame with deviation s puts a frame
        # sqrt(1.5) s, as RMS, off the average of its neighbours. A steady drift gives zero.
        return round(float(np.sqrt(np.mean(np.square(values)) / 1.5)), 4)

    figures = {name: size(table[:, index]) for index, name in enumerate(RECORDS)}
    figures['red_against_green'] = size(table[:, 1] - table[:, 2])
    figures['blue_against_green'] = size(table[:, 3] - table[:, 2])
    worst = []                               # the six furthest off, no two of them neighbours
    for index in sorted(range(len(frames)), key=lambda index: -float(np.abs(table[index]).max())):
        if len(worst) < 6 and all(abs(frames[index] - frames[taken]) > 1 for taken in worst):
            worst.append(index)
    result = {'frames_measured': len(frames), 'frames': _compact(frames), 'frame_to_frame_percent': figures,
              'worst_frames': [{'frame': frames[index], **{f'{name}_percent': round(float(table[index, k]), 4)
                                                           for k, name in enumerate(RECORDS)}} for index in worst]}
    if per_frame:
        result['per_frame_percent'] = {'columns': ['frame', *RECORDS],
                                       'rows': [[frame, *(round(float(v), 4) for v in offsets[frame])] for frame in frames]}
    return result


def _sequence_summary(sequence):
    return {'directory': str(sequence.directory), 'pattern': sequence.pattern, 'format': sequence.format,
            'frames_on_disk': [min(sequence.frames), max(sequence.frames)], 'frame_count_on_disk': len(sequence.frames)}


def measure(argv=None):
    args = build_measure_parser().parse_args(argv)
    document = {'schema': SCHEMA, 'status': 'failed', 'exit_code': None,
                'tool': {'command': 'fabiocolor-deflicker measure', 'argv': list(sys.argv[2:] if argv is None else argv),
                         'plugin': PLUGIN_ID, 'plugin_version': PLUGIN_VERSION},
                'method': 'Each frame against the average of the frame before and the frame after in its shot: the '
                          'median, over the cells of the picture area, of the difference of log(level + '
                          f'{LEVEL_OFFSET:g}), times 100. frame_to_frame_percent is its RMS over the measured frames '
                          'divided by the square root of 1.5.',
                'errors': []}
    code = EXIT_OK
    reading = False
    try:
        sequence, given = images.discover(args.input)
        available, shot, cuts = _shot_and_cuts(args, sequence)
        region = parse_region(args.region) if args.region else None
        targets = parse_frames(args.frames) if args.frames else [given] if given is not None else [
            frame for frame in available if shot[0] <= frame <= shot[1]]
        missing = [frame for frame in targets if frame not in sequence.frames]
        if missing:
            raise UsageError(f'frames not on disk: {_compact(missing)}')
        outside = [frame for frame in targets if not shot[0] <= frame <= shot[1]]
        if outside:
            raise UsageError(f'frames outside --shot-range {shot[0]}-{shot[1]}: {_compact(outside)}')
        rows = []
        for frame in targets:
            start, end = _shot_bounds(frame, shot, cuts)
            if start < frame < end and frame - 1 in sequence.frames and frame + 1 in sequence.frames:
                rows.append((frame - 1, frame, frame + 1))
        measured = [row[1] for row in rows]
        document.update(input=_sequence_summary(sequence), shot_range=list(shot), cuts=cuts, region=None,
                        frames_not_measured=_compact([f for f in targets if f not in measured]) if len(measured) < len(targets) else None)
        if not rows:
            raise UsageError('no frame has the frame before and the frame after on disk and in its shot: '
                             'nothing to measure')
        _, layout = images.read_frame(sequence.frames[measured[0]])
        if region:
            document['region'] = check_region(region, layout)
        document['input'].update(width=layout.width, height=layout.height)
        other = None
        if args.against:
            other, _ = images.discover(args.against)
            absent = sorted({frame for row in rows for frame in row if frame not in other.frames})
            if absent:
                raise UsageError(f'--against {other.directory} has no frames {_compact(absent)}')
        reading = True
        with ThreadPoolExecutor(max(1, args.io_threads)) as pool:
            document['measurement'] = _flicker(_offsets(sequence, rows, region, pool), measured, args.per_frame)
            if other is not None:
                document['against'] = _sequence_summary(other)
                document['against_measurement'] = _flicker(_offsets(other, rows, region, pool), measured, args.per_frame)
                document['change'] = {
                    'reads': '[--against, --input]: the source first, then the render',
                    'frame_to_frame_percent': {name: [document['against_measurement']['frame_to_frame_percent'][name], value]
                                               for name, value in document['measurement']['frame_to_frame_percent'].items()}}
        document['status'] = 'ok'
    except (UsageError, ValueError, FileNotFoundError) as exc:
        code = EXIT_USAGE if not reading else EXIT_FAILED
        document['errors'].append({'message': str(exc)})
    except Exception as exc:  # any failure is reported in the document and the exit code
        code = EXIT_FAILED
        document['errors'].append({'message': f'{type(exc).__name__}: {exc}'})
    document['exit_code'] = code
    print(json.dumps(document, indent=2, allow_nan=False))
    for error in document['errors']:
        print(f"error: {error['message']}", file=sys.stderr)
    return code


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv == ['--version']:
        print(f'fabiocolor-deflicker {PLUGIN_VERSION}')
        return EXIT_OK
    if argv and argv[0] in ('controls', 'guide'):
        if argv[1:]:
            print(f'error: fabiocolor-deflicker {argv[0]} takes no arguments', file=sys.stderr)
            return EXIT_USAGE
        print(json.dumps(controls_document(), indent=2) if argv[0] == 'controls' else '\n'.join(GUIDE))
        return EXIT_OK
    if argv and argv[0] == 'measure':
        return measure(argv[1:])
    if argv and argv[0] == 'render':
        argv = argv[1:]
    return run(argv)


if __name__ == '__main__':
    sys.exit(main())
