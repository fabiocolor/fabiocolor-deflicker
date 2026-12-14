"""Parity of the headless renderer with the compiled OFX plugin.

For each case the same decoded frames are rendered twice:
  - by `fabiocolor-deflicker render` (headless, engine library, float EXR out);
  - by the plugin bundle itself, loaded by ofx/tests/headless_parity_host.cpp
    through its OFX entry point (Float RGBA host images, shot edges as host
    timeline bounds, as an editing host presents an edit).
Optionally also by the engine's host-GPU-buffer route (host CUDA/OpenCL images).
Every output float is compared bit for bit.

usage: python tools/headless_parity.py --plugin X.ofx --host parity_host.exe
         --engine-library fcd_cuda_engine.dll --work DIR --report REPORT.json
         --case NAME INPUT FRAMES [--shot-range A-B] [--cut N] -- [control flags] ...
Cases are given as a JSON file with --cases (see docs/CLI.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fabiocolor_deflicker import engine_library as engines  # noqa: E402
from fabiocolor_deflicker import headless, image_sequence as images  # noqa: E402

CONTROL_DEFAULTS = {'movement': 'slow', 'brightness_tolerance': 100.0, 'colour_tolerance': 100.0,
                    'motion_tolerance': 100.0, 'texture_recovery': 100.0, 'texture_scale': 'resolution'}


def control_flags(controls):
    return ['--movement', controls['movement'], '--brightness-tolerance', repr(controls['brightness_tolerance']),
            '--colour-tolerance', repr(controls['colour_tolerance']),
            '--motion-tolerance', repr(controls['motion_tolerance']),
            '--texture-recovery', repr(controls['texture_recovery']), '--texture-scale', controls['texture_scale']]


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def compare(a, b):
    a = np.ascontiguousarray(a, np.float32); b = np.ascontiguousarray(b, np.float32)
    diff = a.view(np.uint32) != b.view(np.uint32)
    delta = np.abs(a.astype(np.float64) - b)
    return {'bit_identical': bool(not diff.any()), 'mismatched_values': int(diff.sum()), 'values': int(a.size),
            'max_abs': float(delta.max()), 'mean_abs': float(delta.mean())}


def run_case(case, args, work, report_cases):
    name = case['name']
    controls = {**CONTROL_DEFAULTS, **case.get('controls', {})}
    folder = work / name
    folder.mkdir(parents=True, exist_ok=False)
    cli_out = folder / 'cli'
    cli = [sys.executable, '-m', 'fabiocolor_deflicker.headless', 'render', '--input', case['input'], '--output', str(cli_out),
           '--frames', case['frames'], '--output-format', 'exr', '--exr-pixel-type', 'float', '--quiet',
           '--backend', args.backend, '--engine-library', args.engine_library, *control_flags(controls)]
    if case.get('shot_range'):
        cli += ['--shot-range', case['shot_range']]
    for cut in case.get('cuts', []):
        cli += ['--cut', str(cut)]
    started = time.perf_counter()
    done = subprocess.run(cli, cwd=ROOT, capture_output=True, text=True, env={**os.environ, 'PYTHONPATH': str(ROOT / 'src')})
    cli_seconds = time.perf_counter() - started
    if done.returncode != 0:
        raise RuntimeError(f'{name}: headless render failed ({done.returncode}): {done.stderr[-2000:]}')
    summary = json.loads(done.stdout)
    sequence, _ = images.discover(case['input'])
    media = (min(sequence.frames), max(sequence.frames))
    shot = summary['shot_range']
    cuts = summary['cuts']
    rows = summary['frames']

    # The plugin sees one edit per host instance: group targets by shot.
    frames_dir = folder / 'frames'
    frames_dir.mkdir()
    needed = sorted({f for r in rows for f in range(r['window'][0], r['window'][1] + 1)})
    input_hashes = {}
    width = height = None
    for frame in needed:
        pixels, layout = images.read_frame(sequence.frames[frame])
        rgb = np.ascontiguousarray(pixels[..., :3], np.float32)
        height, width = rgb.shape[:2]
        data = rgb.tobytes()
        input_hashes[frame] = sha256_bytes(data)
        (frames_dir / f'{frame}.rgb32').write_bytes(data)
    plugin_out = folder / 'plugin'
    groups = {}
    for r in rows:
        groups.setdefault(tuple(r['shot']), []).append(r['frame'])
    plugin_seconds = 0.0
    for (first, last), targets in groups.items():
        command = [args.host, args.plugin, str(frames_dir), str(width), str(height), str(media[0]), str(media[1]),
                   str(first), str(last), str(headless.MOVEMENTS.index(controls['movement'])),
                   repr(controls['texture_recovery']), str(headless.TEXTURE_SCALES.index(controls['texture_scale'])),
                   repr(controls['brightness_tolerance']), repr(controls['colour_tolerance']),
                   repr(controls['motion_tolerance']), str(plugin_out), *map(str, targets)]
        started = time.perf_counter()
        # Keep the plugin's log out of the user's host log.
        hosted = subprocess.run(command, capture_output=True, text=True,
                                env={**os.environ, 'FABIOCOLOR_DEFLICKER_LOG_DIR': str(work / 'plugin-log')})
        plugin_seconds += time.perf_counter() - started
        if hosted.returncode != 0:
            raise RuntimeError(f'{name}: plugin host failed: {hosted.stdout[-1000:]} {hosted.stderr[-2000:]}')

    host_engine = None
    if args.host_route:
        host_engine = engines.Engine(args.backend, args.engine_library)
    results = []
    try:
        for r in rows:
            frame = r['frame']
            headless_rgb, _ = images.read_exr(r['output'])
            plugin_rgb = np.fromfile(plugin_out / f'{frame}.rgb32', np.float32).reshape(height, width, 3)
            row = {'frame': frame, 'window': r['window'], 'center': r['center'], 'shot': r['shot'],
                   'headless_vs_plugin': compare(headless_rgb[..., :3], plugin_rgb),
                   'output_sha256_rgb32': sha256_bytes(np.ascontiguousarray(plugin_rgb).tobytes()),
                   'mean_abs_change': r['stats']['mean_abs_delta']}
            if host_engine is not None:
                lo, hi = r['window']
                window = [np.fromfile(frames_dir / f'{f}.rgb32', np.float32).reshape(height, width, 3) for f in range(lo, hi + 1)]
                hosted = host_engine.render(window, r['center'], **headless.engine_controls(controls),
                                            keys=list(range(lo, hi + 1)), host_route=True)
                row['host_gpu_route_vs_plugin'] = compare(hosted, plugin_rgb)
            results.append(row)
    finally:
        if host_engine is not None:
            host_engine.close()
    identical = all(r['headless_vs_plugin']['bit_identical'] for r in results)
    case_report = {'name': name, 'input': case['input'], 'format': summary['input']['format'],
                   'geometry': [width, height], 'source_detail': {k: summary['input'].get(k) for k in
                                                                  ('bit_depth', 'pixel_type', 'dpx_transfer')},
                   'controls': controls, 'targets': summary['targets'], 'shot_range': shot, 'cuts': cuts,
                   'media_range': list(media), 'input_rgb32_sha256': input_hashes,
                   'backend': summary['backend'], 'cli_seconds': cli_seconds, 'plugin_host_seconds': plugin_seconds,
                   'frames': results, 'all_bit_identical': identical,
                   'max_abs': max(r['headless_vs_plugin']['max_abs'] for r in results)}
    if args.host_route:
        case_report['host_gpu_route_bit_identical'] = all(r['host_gpu_route_vs_plugin']['bit_identical'] for r in results)
    report_cases.append(case_report)
    if not args.keep_frames:
        for f in frames_dir.iterdir():
            f.unlink()
        frames_dir.rmdir()
    print(f"{name}: {len(results)} frames, bit-identical={identical}, max|d|={case_report['max_abs']:.3g}", flush=True)
    return identical


def main():
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--plugin', required=True, help='compiled FabiocolorDeflicker.ofx')
    parser.add_argument('--host', required=True, help='fabiocolor_ofx_headless_parity executable')
    parser.add_argument('--engine-library', required=True)
    parser.add_argument('--backend', default='cuda')
    parser.add_argument('--cases', required=True, help='JSON list of {name,input,frames,shot_range?,cuts?,controls?}')
    parser.add_argument('--only', action='append', help='run only these case names')
    parser.add_argument('--work', required=True, help='fresh scratch folder')
    parser.add_argument('--report', required=True)
    parser.add_argument('--host-route', action='store_true', help='also compare the engine host-GPU-buffer route')
    parser.add_argument('--keep-frames', action='store_true')
    args = parser.parse_args()
    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=False)
    cases = json.loads(Path(args.cases).read_text())
    if args.only:
        cases = [c for c in cases if c['name'] in args.only]
    report = {'schema': 'fabiocolor-deflicker-headless-parity/1', 'host': platform.node(), 'platform': platform.platform(),
              'plugin': {'path': str(Path(args.plugin).resolve()), 'sha256': engines.sha256(args.plugin)},
              'parity_host': {'path': str(Path(args.host).resolve()), 'sha256': engines.sha256(args.host)},
              'engine_library': {'path': str(Path(args.engine_library).resolve()), 'sha256': engines.sha256(args.engine_library)},
              'device': engines.cuda_device_name(), 'cases': []}
    ok = True
    try:
        for case in cases:
            ok &= run_case(case, args, work, report['cases'])
    finally:
        report['all_bit_identical'] = ok and bool(report['cases']) and len(report['cases']) == len(cases)
        report['frames_compared'] = sum(len(c['frames']) for c in report['cases'])
        Path(args.report).write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps({'all_bit_identical': report['all_bit_identical'], 'cases': len(report['cases']),
                      'frames': report['frames_compared']}))
    return 0 if report['all_bit_identical'] else 1


if __name__ == '__main__':
    sys.exit(main())
