"""Headless renderer contracts that need no GPU (the engine is faked here;
engine parity with the plugin is tools/headless_parity.py)."""
import json
from pathlib import Path
import re
import struct
from types import SimpleNamespace

import numpy as np
import pytest

from fabiocolor_deflicker import engine_library as engines
from fabiocolor_deflicker import headless, image_sequence as images

ROOT = Path(__file__).resolve().parents[1]


def write_dpx_sequence(folder, frames, width=8, height=6, bits=10, prefix='scan.', padding=7, seed=0):
    folder.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    layout = images.new_dpx_layout(width, height, 3)
    written = {}
    for frame in frames:
        codes = rng.integers(0, (1 << bits), size=(height, width, 3))
        pixels = (codes / ((1 << bits) - 1)).astype(np.float32)
        images.write_dpx(folder / f'{prefix}{frame:0{padding}d}.dpx', pixels, layout, bits)
        written[frame] = pixels
    return written


class FakeEngine:
    """Returns the window mean, so outputs reveal which frames were used."""
    identity = 'fake-engine'

    def __init__(self):
        self.calls = []

    def render(self, frames, center, motion_range, detail, legacy_detail, luma, chroma, motion, keys=None,
               host_route=False):
        self.calls.append((len(frames), center, (motion_range, detail, legacy_detail, luma, chroma, motion), keys))
        return np.mean(np.stack(frames), axis=0).astype(np.float32) + np.float32(0.25)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass


@pytest.fixture
def fake_engine(monkeypatch):
    engine = FakeEngine()
    monkeypatch.setattr(engines, 'open_engine', lambda requested, library: (engine, {
        'requested': requested, 'selected': 'fake', 'library': 'none', 'library_sha256': '0',
        'engine_identity': engine.identity, 'device': None, 'skipped': []}))
    return engine


def run(argv, capsys):
    code = headless.main(argv)
    out = capsys.readouterr().out
    return code, json.loads(out)


@pytest.mark.parametrize('bits', [10, 16])
def test_dpx_round_trip_is_exact_for_code_values(tmp_path, bits):
    written = write_dpx_sequence(tmp_path / 'in', [1], bits=bits)
    pixels, layout = images.read_dpx(tmp_path / 'in' / 'scan.0000001.dpx')
    assert layout.bits == bits and layout.channels == 3 and (layout.width, layout.height) == (8, 6)
    assert np.array_equal(pixels, written[1])


def test_little_endian_and_method_b_dpx_decode(tmp_path):
    width, height = 5, 2
    codes = np.arange(width * height * 3, dtype=np.uint32).reshape(height, width * 3) * 7 % 1024
    header = bytearray(images.new_dpx_layout(width, height, 3).header)
    # Re-encode the header little-endian with 10-bit method B packing.
    le = bytearray(header)
    le[0:4] = b'XPDS'
    for offset, fmt in ((4, 'I'), (768, 'H'), (770, 'H'), (772, 'I'), (776, 'I'), (780, 'I'), (804, 'H'), (806, 'H'),
                        (808, 'I'), (812, 'I')):
        value = struct.unpack_from('>' + fmt, header, offset)[0]
        struct.pack_into('<' + fmt, le, offset, value)
    struct.pack_into('<H', le, 804, 2)
    words = []
    for row in codes:
        padded = list(row) + [0] * (-len(row) % 3)
        for a, b, c in zip(*[iter(padded)] * 3):
            words.append((a << 20) | (b << 10) | c)
    path = tmp_path / 'le.dpx'
    path.write_bytes(bytes(le) + np.array(words, '<u4').tobytes())
    pixels, layout = images.read_dpx(path)
    assert layout.endian == '<' and layout.packing == 2
    assert np.array_equal(np.rint(pixels * 1023).astype(np.uint32).reshape(height, -1), codes)


def test_dpx_output_reports_clipping_and_quantization(tmp_path):
    layout = images.new_dpx_layout(2, 2, 3)
    pixels = np.array([[[-0.1, 0.5, 1.2], [0.0, 1.0, 0.25]], [[0.3, 0.3, 0.3], [0.9, 0.1, 0.6]]], np.float32)
    stats = images.write_dpx(tmp_path / 'x.dpx', pixels, layout, 10)
    assert stats['clipped_low'] == 1 and stats['clipped_high'] == 1
    back, _ = images.read_dpx(tmp_path / 'x.dpx')
    assert back[0, 0, 0] == 0 and back[0, 0, 2] == 1
    assert abs(back[1, 1, 2] - 0.6) <= 0.5 / 1023 + 1e-7


def test_exr_round_trip_keeps_out_of_range_floats(tmp_path):
    pixels = np.array([[[-0.25, 0.5, 1.75, 1.0]]], np.float32)
    images.write_exr(tmp_path / 'f.0001.exr', pixels)
    back, layout = images.read_exr(tmp_path / 'f.0001.exr')
    assert layout.channels == 4 and layout.pixel_type == 'float'
    assert np.array_equal(back, pixels)


def test_exr_thread_pool_respects_existing_configuration(monkeypatch):
    exr = SimpleNamespace(workers=0)
    exr.global_thread_count = lambda: exr.workers
    exr.set_global_thread_count = lambda workers: setattr(exr, 'workers', workers)
    monkeypatch.setattr(images, '_openexr', lambda: exr)
    monkeypatch.setattr(images.os, 'process_cpu_count', lambda: 32, raising=False)
    assert images.configure_exr_threads() == exr.workers == 16
    exr.workers = 6
    assert images.configure_exr_threads() == exr.workers == 6


def test_render_stats_keep_signed_and_extended_float_values():
    source = np.array([[[-0.25, 0.5, 1.75], [0.0, -2.0, 0.5]]], np.float32)
    result = np.array([[[0.0, 0.25, 2.0], [0.5, -3.0, 0.25]]], np.float32)
    stats = headless._stats(source, result)
    delta = result.astype(np.float64) - source
    assert stats['input_mean_rgb'] == [-0.125, -0.75, 1.125]
    assert stats['output_mean_rgb'] == [0.25, -1.375, 1.125]
    assert stats['output_min'] == -3.0 and stats['output_max'] == 2.0
    assert stats['mean_abs_delta'] == np.abs(delta).mean()
    assert stats['max_abs_delta'] == np.abs(delta).max()
    assert stats['rms_delta'] == np.sqrt(np.square(delta).mean())


def test_frame_lists():
    assert headless.parse_frames('5-7,3,6') == [3, 5, 6, 7]
    with pytest.raises(headless.UsageError):
        headless.parse_frames('9-3')


def test_windows_match_the_plugin_rule(tmp_path, capsys):
    write_dpx_sequence(tmp_path / 'in', range(100, 130))
    code, plan = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--frames', '100,104,112,128-129',
                      '--cut', '110', '--dry-run'], capsys)
    assert code == 0 and plan['status'] == 'dry_run'
    windows = {row['frame']: (row['window'], row['center'], row['shot']) for row in plan['plan']}
    assert windows[100] == ([100, 105], 0, [100, 109])     # sequence start
    assert windows[104] == ([100, 109], 4, [100, 109])     # truncated at the cut
    assert windows[112] == ([110, 117], 2, [110, 129])     # starts at the cut
    assert windows[128] == ([123, 129], 5, [110, 129])
    assert windows[129] == ([124, 129], 5, [110, 129])
    assert not (tmp_path / 'out').exists()                  # dry run writes nothing


def test_render_writes_only_targets_with_summary(tmp_path, capsys, fake_engine):
    source = write_dpx_sequence(tmp_path / 'in', range(10, 30))
    code, summary = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--frames', '12-13',
                         '--shot-range', '11-25', '--output-format', 'exr', '--texture-recovery', '50', '--movement', 'fast',
                         '--texture-scale', 'height', '--colour-tolerance', '60', '--quiet'], capsys)
    assert code == 0 and summary['status'] == 'ok' and summary['exit_code'] == 0
    assert sorted(p.name for p in (tmp_path / 'out').iterdir()) == [
        'fabiocolor-deflicker-render.json', 'scan.0000012.exr', 'scan.0000013.exr']
    assert json.loads((tmp_path / 'out' / 'fabiocolor-deflicker-render.json').read_text())['frames'] == summary['frames']
    assert [c[:2] for c in fake_engine.calls] == [(7, 1), (8, 2)]   # windows 11-17 and 11-18 (shot starts at 11)
    assert fake_engine.calls[0][2] == ('large', 0.5, True, 100.0, 60.0, 100.0)
    expected = np.mean(np.stack([source[f] for f in range(11, 18)]), axis=0) + np.float32(0.25)
    out, _ = images.read_exr(tmp_path / 'out' / 'scan.0000012.exr')
    assert np.array_equal(out, expected.astype(np.float32))
    row = summary['frames'][0]
    assert row['window'] == [11, 17] and row['output_sha256'] and row['stats']['max_abs_delta'] > 0
    assert summary['params'] == {'movement': 'fast', 'brightness_tolerance': 100.0, 'colour_tolerance': 60.0,
                                 'motion_tolerance': 100.0, 'texture_recovery': 50.0, 'texture_scale': 'height',
                                 'source_frame_rate': 0.0}
    assert summary['backend']['selected'] == 'fake' and summary['input']['bit_depth'] == 10
    for key in ('read_seconds', 'engine_seconds', 'write_seconds', 'total_seconds'):
        assert summary['timings'][key] >= 0


def test_exr_prefetch_reads_only_required_frames_once(tmp_path, capsys, fake_engine, monkeypatch):
    source = tmp_path / 'in'
    source.mkdir()
    frame_pixels = np.full((2, 3, 3), 0.25, dtype=np.float32)
    for frame in range(1, 25):
        images.write_exr(source / f'scan.{frame:04d}.exr', frame_pixels)

    loaded = []
    read = images.read_frame

    def record_read(path):
        loaded.append(int(path.stem.split('.')[-1]))
        return read(path)

    monkeypatch.setattr(images, 'read_frame', record_read)
    code, result = run(['render', '-i', str(source), '-o', str(tmp_path / 'out'),
                        '--frames', '5-7,14,18', '--cut', '13', '-q'], capsys)
    assert code == 0
    assert sorted(loaded) == list(range(1, 24))
    assert [row['frame'] for row in result['frames']] == [5, 6, 7, 14, 18]
    assert [row['window'] for row in result['frames']] == [[1, 10], [1, 11], [2, 12], [13, 19], [13, 23]]
    assert sum(row['frames_read'] for row in result['frames']) == 23


def test_exr_prefetch_failure_keeps_completed_frames(tmp_path, capsys, fake_engine, monkeypatch):
    source, output = tmp_path / 'in', tmp_path / 'out'
    source.mkdir()
    pixels = np.zeros((2, 3, 3), dtype=np.float32)
    for frame in range(1, 9):
        images.write_exr(source / f'scan.{frame:04d}.exr', pixels)
    read = images.read_frame

    def failed_read(path):
        if path.name == 'scan.0005.exr':
            raise OSError('source read failed')
        return read(path)

    monkeypatch.setattr(images, 'read_frame', failed_read)
    code, result = run(['render', '-i', str(source), '-o', str(output),
                        '--frames', '2,6', '--cut', '5', '-q'], capsys)
    assert code == 1 and result['status'] == 'failed'
    assert result['errors'][0]['message'] == 'OSError: source read failed'
    assert [row['frame'] for row in result['frames']] == [2]
    assert (output / 'scan.0002.exr').is_file()
    assert not (output / 'scan.0006.exr').exists()
    assert not list(output.glob('*.partial-*'))


def test_single_frame_file_input_targets_that_frame(tmp_path, capsys, fake_engine):
    write_dpx_sequence(tmp_path / 'in', range(1, 12))
    code, summary = run(['render', '-i', str(tmp_path / 'in' / 'scan.0000006.dpx'), '-o', str(tmp_path / 'out'), '-q'], capsys)
    assert code == 0 and [r['frame'] for r in summary['frames']] == [6]
    assert summary['frames'][0]['window'] == [1, 11]
    assert (tmp_path / 'out' / 'scan.0000006.dpx').is_file()


def test_refuses_input_folder_existing_outputs_and_gaps(tmp_path, capsys, fake_engine):
    write_dpx_sequence(tmp_path / 'in', [1, 2, 3, 5, 6])
    base = ['render', '-i', str(tmp_path / 'in'), '-q']
    code, summary = run(base + ['-o', str(tmp_path / 'in')], capsys)
    assert code == 2 and 'input folder' in summary['errors'][0]['message']
    code, summary = run(base + ['-o', str(tmp_path / 'in' / 'sub')], capsys)
    assert code == 2 and not (tmp_path / 'in' / 'sub').exists()
    code, summary = run(base + ['-o', str(tmp_path / 'out'), '--frames', '2'], capsys)
    assert code == 2 and 'missing' in summary['errors'][0]['message']        # frame 4 absent inside the window
    code, summary = run(base + ['-o', str(tmp_path / 'out'), '--frames', '2', '--cut', '4'], capsys)
    assert code == 0
    before = (tmp_path / 'out' / 'scan.0000002.dpx').read_bytes()
    code, summary = run(base + ['-o', str(tmp_path / 'out'), '--frames', '2', '--cut', '4'], capsys)
    assert code == 2 and 'never overwritten' in summary['errors'][0]['message']
    assert (tmp_path / 'out' / 'scan.0000002.dpx').read_bytes() == before
    assert not fake_engine.calls[1:]                                         # nothing rendered on refusal


def test_control_ranges_are_enforced(tmp_path):
    with pytest.raises(SystemExit) as exit_info:
        headless.main(['render', '-i', str(tmp_path), '-o', str(tmp_path / 'o'), '--texture-recovery', '101'])
    assert exit_info.value.code == 2


def test_missing_engine_exits_3(tmp_path, capsys, monkeypatch):
    write_dpx_sequence(tmp_path / 'in', range(1, 4))
    monkeypatch.setattr(engines, 'find_library', lambda backend, explicit=None: None)
    code, summary = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '-q'], capsys)
    assert code == 3 and summary['status'] == 'failed' and 'no usable engine' in summary['errors'][0]['message']


def test_controls_match_the_plugin_definition():
    source = (ROOT / 'ofx' / 'src' / 'deflicker.cpp').read_text(encoding='utf-8')
    documented = {c['name']: c for c in headless.controls_document()['controls']}
    for c in documented.values():
        assert f'"{c["name"]}","{c["label"]}",' in source, c['name']
        if c['type'] == 'choice':
            assert '{' + ','.join(f'"{x}"' for x in c['plugin_choices']) + '}' in source
        else:
            assert f'"{c["label"].lower()}",{c["default"]:g}.,{c["min"]:g}.,{c["max"]:g}.,1.)' in source
    # The plugin converts Texture Recovery to the engine's 0-1 range exactly as the CLI does.
    assert 'detail=recovery/100.;' in source
    assert headless.engine_controls({**{c['name']: c['default'] for c in documented.values()}}) == {
        'motion_range': 'small', 'detail': 1.0, 'legacy_detail': False, 'luma': 100.0, 'chroma': 100.0, 'motion': 100.0}
    assert 'int lo=std::max(range[0],t-5),hi=std::min(range[1],t+5)' in source
    assert engines.CONTEXT == 5 and engines.MAX_WINDOW == 11


def test_region_is_the_engines_whole_picture_and_the_rest_keeps_the_source(tmp_path, capsys, fake_engine):
    source = write_dpx_sequence(tmp_path / 'in', range(1, 8), width=12, height=9)
    x, y, w, h = 2, 1, 7, 5
    shapes = []
    render = fake_engine.render
    fake_engine.render = lambda frames, *a, **k: (shapes.append({f.shape for f in frames}), render(frames, *a, **k))[1]
    base = ['render', '-i', str(tmp_path / 'in'), '--frames', '3-4', '-q', '--region', f'{x}, {y},{w},{h}']
    code, summary = run(base + ['-o', str(tmp_path / 'exr'), '--output-format', 'exr'], capsys)
    assert code == 0 and summary['region'] == {'x': x, 'y': y, 'width': w, 'height': h, 'whole_picture': False}
    assert shapes == [{(h, w, 3)}, {(h, w, 3)}]                       # the engine never sees the rest of the frame
    out, _ = images.read_exr(tmp_path / 'exr' / 'scan.0000003.exr')
    inside = np.mean(np.stack([source[f][y:y + h, x:x + w] for f in range(1, 8)]), axis=0).astype(np.float32) + np.float32(0.25)
    assert np.array_equal(out[y:y + h, x:x + w], inside)
    outside = np.ones((9, 12), bool)
    outside[y:y + h, x:x + w] = False
    assert np.array_equal(out[outside], source[3][outside])
    # DPX at the input depth: every code value outside the region is the source's.
    code, summary = run(base + ['-o', str(tmp_path / 'dpx')], capsys)
    assert code == 0
    out, layout = images.read_dpx(tmp_path / 'dpx' / 'scan.0000004.dpx')
    assert layout.bits == 10 and np.array_equal(out[outside], source[4][outside])
    assert not np.array_equal(out[y:y + h, x:x + w], source[4][y:y + h, x:x + w])


def test_region_of_the_whole_picture_renders_what_no_region_renders(tmp_path, capsys, fake_engine):
    write_dpx_sequence(tmp_path / 'in', range(1, 5), width=6, height=4, bits=16)
    base = ['render', '-i', str(tmp_path / 'in'), '--frames', '2', '-q']
    assert run(base + ['-o', str(tmp_path / 'a')], capsys)[0] == 0
    code, summary = run(base + ['-o', str(tmp_path / 'b'), '--region', '0,0,6,4'], capsys)
    assert code == 0 and summary['region']['whole_picture']
    assert (tmp_path / 'a' / 'scan.0000002.dpx').read_bytes()[2048:] == (tmp_path / 'b' / 'scan.0000002.dpx').read_bytes()[2048:]


def test_region_keeps_alpha_of_the_whole_frame(tmp_path, capsys, fake_engine):
    (tmp_path / 'in').mkdir()
    rng = np.random.default_rng(3)
    frames = {n: rng.random((5, 7, 4), dtype=np.float32) for n in (1, 2, 3)}
    for n, pixels in frames.items():
        images.write_exr(tmp_path / 'in' / f'a.{n:04d}.exr', pixels)
    code, _ = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--frames', '2', '-q',
                   '--region', '1,1,3,2'], capsys)
    out, layout = images.read_exr(tmp_path / 'out' / 'a.0002.exr')
    assert code == 0 and layout.channels == 4 and np.array_equal(out[..., 3], frames[2][..., 3])
    assert np.array_equal(out[0], frames[2][0]) and not np.array_equal(out[1:3, 1:4, :3], frames[2][1:3, 1:4, :3])


@pytest.mark.parametrize('region, words', [('6,0,7,5', 'not inside the 12x9 picture'), ('0,5,3,5', 'not inside'),
                                           ('1,2,3', 'X,Y,WIDTH,HEIGHT'), ('a,b,c,d', 'X,Y,WIDTH,HEIGHT'),
                                           ('0,0,0,4', 'at least 1'), ('-1,0,4,4', 'start at 0')])
def test_region_outside_the_picture_or_badly_written_is_refused_before_rendering(tmp_path, capsys, fake_engine, region, words):
    write_dpx_sequence(tmp_path / 'in', range(1, 4), width=12, height=9)
    for extra in ([], ['--dry-run']):
        code, summary = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '-q',
                             f'--region={region}', *extra], capsys)
        assert code == 2 and summary['status'] == 'failed' and words in summary['errors'][0]['message']
    assert not fake_engine.calls and not (tmp_path / 'out').exists()


def test_dry_run_reports_the_region(tmp_path, capsys):
    write_dpx_sequence(tmp_path / 'in', range(1, 4), width=12, height=9)
    code, plan = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--region', '1,2,10,6',
                      '--dry-run'], capsys)
    assert code == 0 and plan['region'] == {'x': 1, 'y': 2, 'width': 10, 'height': 6, 'whole_picture': False}
    code, plan = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--dry-run'], capsys)
    assert code == 0 and plan['region'] is None
