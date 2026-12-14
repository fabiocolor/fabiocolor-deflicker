"""Headless Fabiocolor Deflicker: the OFX plugin's engine without an OFX host.

    fabiocolor-deflicker render --input SHOT/ --output OUT/ [controls] [--frames A-B]
    fabiocolor-deflicker controls

Each target frame is rendered exactly as the plugin renders it: the window is
the target and up to five frames either side, never crossing the shot
boundaries, passed to the plugin's GPU engine (engine_library). Only target
frames are written. A JSON summary goes to stdout and next to the output.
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
PLUGIN_ID = 'com.fabiocolor.deflicker.slider'
PLUGIN_VERSION = '1.0.0'
EXIT_OK, EXIT_FAILED, EXIT_USAGE, EXIT_NO_ENGINE = 0, 1, 2, 3

# The plugin's parameters (ofx/src/deflicker.cpp, describeInContext), with
# their OFX names, labels, defaults and ranges.
CONTROLS = [
    {'name': 'motion_range', 'option': '--motion-range', 'label': 'Motion Range', 'type': 'choice',
     'choices': ['small', 'medium', 'large'], 'plugin_choices': ['Small', 'Medium', 'Large'], 'default': 'small',
     'hint': 'Content-dependent motion search range.'},
    {'name': 'detail', 'option': '--detail', 'label': 'Detail to Restore', 'type': 'double', 'default': 1.0,
     'min': 0.0, 'max': 1.0, 'increment': 0.01,
     'hint': 'Continuous detail restoration from 0 (temporal filtering only) to 1. The legacy Choice plugin '
             '(com.fabiocolor.deflicker) entries 0.5/0.75/1.0 are the same values.'},
    {'name': 'legacy_detail', 'option': '--legacy-detail', 'label': 'Legacy detail', 'type': 'boolean', 'default': False,
     'hint': 'Use the older height-based detail-restoration scale. Off uses '
             'the modern resolution-based scale; temporal filtering and motion estimation are unchanged.'},
    {'name': 'frame_rate_override', 'option': '--frame-rate-override', 'label': 'Frame rate override (0 = host)',
     'type': 'double', 'default': 0.0, 'min': 0.0, 'max': 240.0,
     'hint': 'Declares cadence only; frames are not retimed. The engine does not use it; recorded in the summary.'},
    {'name': 'luma', 'option': '--luma', 'label': 'Luma Threshold', 'type': 'double', 'default': 100.0,
     'min': 0.0, 'max': 100.0},
    {'name': 'chroma', 'option': '--chroma', 'label': 'Chroma Threshold', 'type': 'double', 'default': 100.0,
     'min': 0.0, 'max': 100.0},
    {'name': 'motion', 'option': '--motion', 'label': 'Motion Threshold', 'type': 'double', 'default': 100.0,
     'min': 0.0, 'max': 100.0},
]


class UsageError(Exception):
    pass


def _now():
    return datetime.now(timezone.utc).isoformat(timespec='milliseconds').replace('+00:00', 'Z')


def controls_document():
    return {'schema': SCHEMA, 'plugin': {'identifier': PLUGIN_ID, 'version': PLUGIN_VERSION,
                                         'legacy_identifier': 'com.fabiocolor.deflicker'},
            'controls': CONTROLS,
            'auto_modes': [],
            'notes': ['The plugin has no automatic or analysis modes: every control is a fixed value.',
                      'Temporal window: the target frame and up to 5 frames either side, inside its shot.']}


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


def build_parser():
    parser = argparse.ArgumentParser(
        prog='fabiocolor-deflicker render',
        description='Render Fabiocolor Deflicker headless with the OFX plugin\'s own engine. Reads DPX/EXR '
                    'sequences or single frames, uses neighbouring frames for temporal context, writes only the '
                    'target frames to a separate folder and prints a JSON summary.',
        epilog='Exit status: 0 success, 1 render/IO failure, 2 invalid arguments or refused output, '
               '3 no usable engine. Controls and their ranges: fabiocolor-deflicker controls.')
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
                    help='A new shot starts at FRAME (repeatable). Context never crosses a cut.')
    io.add_argument('--output-format', choices=['same', 'exr', 'dpx'], default='same',
                    help='Output file format. same (default) keeps the input format. EXR keeps every float value; '
                         'DPX quantizes and clips to 0..1 (clipped samples are counted in the summary).')
    io.add_argument('--exr-pixel-type', choices=['float', 'half'], default='float',
                    help='EXR output channel type (default float, lossless for the engine output).')
    io.add_argument('--exr-compression', choices=['zip', 'piz', 'none'], default='zip')
    io.add_argument('--dpx-bit-depth', type=int, choices=[10, 16],
                    help='DPX output bit depth. Default: the input DPX depth (10 or 16), else 16.')
    io.add_argument('--summary', help='Summary JSON path (default OUTPUT/fabiocolor-deflicker-render.json).')
    controls = parser.add_argument_group('plugin controls (same names, defaults and ranges as the OFX plugin)')
    controls.add_argument('--motion-range', '--motion_range', dest='motion_range', default='small',
                          type=str.lower, choices=engines.MOTION_RANGES, help='Motion Range (default small).')
    controls.add_argument('--detail', type=_unit('detail', 0, 1), default=1.0,
                          help='Detail to Restore, 0..1 (default 1).')
    controls.add_argument('--legacy-detail', '--legacy_detail', dest='legacy_detail', action='store_true',
                          help='Legacy detail model (default off).')
    controls.add_argument('--luma', type=_unit('luma', 0, 100), default=100.0, help='Luma Threshold, 0..100 (default 100).')
    controls.add_argument('--chroma', type=_unit('chroma', 0, 100), default=100.0, help='Chroma Threshold, 0..100 (default 100).')
    controls.add_argument('--motion', type=_unit('motion', 0, 100), default=100.0, help='Motion Threshold, 0..100 (default 100).')
    controls.add_argument('--frame-rate-override', '--frame_rate_override', dest='frame_rate_override',
                          type=_unit('frame rate override', 0, 240), default=0.0,
                          help='Frame rate override, 0..240 (default 0 = source). Cadence metadata only; pixels are unaffected.')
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


def plan(args):
    sequence, given = images.discover(args.input)
    output = Path(args.output).expanduser().resolve()
    if output == sequence.directory or _inside(output, sequence.directory):
        raise UsageError(f'refusing to write into the input folder {sequence.directory}; choose a separate --output')
    if output.exists() and not output.is_dir():
        raise UsageError(f'--output {output} exists and is not a folder')
    available = sorted(sequence.frames)
    shot = _range(args.shot_range) if args.shot_range else (available[0], available[-1])
    cuts = sorted(set(args.cut))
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
            'output': output, 'summary': summary, 'format': out_format}


def _compact(frames):
    frames = sorted(frames)
    runs, start = [], frames[0]
    for a, b in zip(frames, frames[1:] + [None]):
        if b != a + 1:
            runs.append(str(start) if start == a else f'{start}-{a}')
            start = b
    return ','.join(runs)


def _params(args):
    return {'motion_range': args.motion_range, 'detail': args.detail, 'legacy_detail': bool(args.legacy_detail),
            'luma': args.luma, 'chroma': args.chroma, 'motion': args.motion,
            'frame_rate_override': args.frame_rate_override}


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
    def __init__(self, sequence, pool):
        self.sequence, self.pool, self.frames = sequence, pool, {}
        self.pending = {}
        self.geometry = None

    def _load(self, frame):
        pixels, layout = images.read_frame(self.sequence.frames[frame])
        rgb = np.ascontiguousarray(pixels[..., :3], dtype=np.float32)
        if not np.isfinite(rgb).all():
            raise ValueError(f'frame {frame}: nonfinite RGB input')
        alpha = np.ascontiguousarray(pixels[..., 3]) if pixels.shape[-1] == 4 else None
        return rgb, alpha, layout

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


def _write(path, rgb, alpha, layout, args, out_format):
    pixels = rgb if alpha is None else np.concatenate([rgb, alpha[..., None]], axis=-1)
    if out_format == 'exr':
        header = layout.header if isinstance(layout, images.ExrLayout) else None
        quant = images.write_exr(path, pixels, args.exr_pixel_type, header, args.exr_compression)
    else:
        bits = args.dpx_bit_depth or (layout.bits if isinstance(layout, images.DpxLayout) and layout.bits in (10, 16) else 16)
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
        cache = FrameCache(sequence, pool)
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
            started = time.perf_counter()
            result = engine.render([f[0] for f in loaded], row['center'], params['motion_range'], params['detail'],
                                   params['legacy_detail'], params['luma'], params['chroma'], params['motion'],
                                   keys=[f - first + 1 for f in range(lo, hi + 1)])
            engine_seconds = time.perf_counter() - started
            if not np.isfinite(result).all():
                raise RuntimeError(f'frame {row["frame"]}: nonfinite engine output')
            source, alpha, layout = loaded[row['center']]
            record = {'frame': row['frame'], 'input': row['input'], 'output': row['output'],
                      'window': row['window'], 'center': row['center'], 'shot': row['shot'],
                      'frames_read': fresh, 'read_seconds': read_seconds, 'engine_seconds': engine_seconds,
                      'stats': _stats(source, result)}
            summary['frames'].append(record)
            totals['read_seconds'] += read_seconds
            totals['engine_seconds'] += engine_seconds

            def publish(record=record, result=result, alpha=alpha, layout=layout):
                started = time.perf_counter()
                quant, digest = _write(record['output'], result, alpha, layout, args, planned['format'])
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
               'params': _params(args), 'frames': [], 'errors': [], 'warnings': []}
    planned = None
    code = EXIT_OK
    try:
        planned = plan(args)
        sequence = planned['sequence']
        summary['input'].update({'directory': str(sequence.directory), 'pattern': sequence.pattern,
                                 'format': sequence.format, 'frames_on_disk': [min(sequence.frames), max(sequence.frames)],
                                 'frame_count_on_disk': len(sequence.frames)})
        summary['output'].update({'format': planned['format'], 'summary': str(planned['summary']),
                                  'exr_pixel_type': args.exr_pixel_type if planned['format'] == 'exr' else None,
                                  'dpx_bit_depth': args.dpx_bit_depth if planned['format'] == 'dpx' else None})
        summary['shot_range'] = list(planned['shot'])
        summary['cuts'] = planned['cuts']
        summary['targets'] = {'count': len(planned['targets']), 'frames': _compact(planned['targets'])}
        if args.dry_run:
            first = planned['windows'][0]
            _, layout = images.read_frame(first['input'])
            summary['input'].update(_layout_summary(layout, sequence))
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
            summary['timings'] = render(args, planned, summary, log)
            summary['status'] = 'ok'
    except (UsageError, ValueError, FileNotFoundError) as exc:
        code = EXIT_USAGE if planned is None or args.dry_run else EXIT_FAILED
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


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == 'controls':
        print(json.dumps(controls_document(), indent=2))
        return EXIT_OK
    if argv and argv[0] == 'render':
        argv = argv[1:]
    return run(argv)


if __name__ == '__main__':
    sys.exit(main())
