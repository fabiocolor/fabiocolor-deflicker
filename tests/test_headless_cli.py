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


# ----------------------------------------------------------------------------- agent standard

def options_of(parser):
    return {option for action in parser._actions for option in action.option_strings}


def test_every_control_names_its_plugin_parameter():
    source = (ROOT / 'ofx' / 'src' / 'deflicker.cpp').read_text(encoding='utf-8')
    defined = re.findall(r'defineControl\(set,kOfxParamType(?!Group)\w+,"(\w+)"', source)
    document = headless.controls_document()
    # Every parameter the plugin defines is a control here, under the plugin's own id and in its order.
    assert [c['ofx_id'] for c in document['controls']] == defined and len(defined) == 7
    assert all(c['ofx_id'] == c['name'] for c in document['controls'])
    # The plugin has nothing else to mirror: no button, no preset, no view or diagnostic output.
    assert 'kOfxParamTypePushButton' not in source and 'kOfxParamTypeBoolean' not in source
    # The fields of schema /1 are still there.
    assert document['schema'] == 'fabiocolor-deflicker-headless/1' and document['auto_modes'] == []
    for control in document['controls']:
        assert {'name', 'option', 'label', 'type', 'default', 'hint'} <= set(control)


def test_render_options_describe_the_parser():
    parser = headless.build_parser()
    actions = {action.dest: action for action in parser._actions}
    controls = {c['name'] for c in headless.CONTROLS}
    listed = {o['name']: o for o in headless.controls_document()['render_options']}
    for name, option in listed.items():
        action = actions[name]
        assert option['option'] in action.option_strings
        if option['type'] == 'choice' and name != 'backend':
            assert option['choices'] == list(action.choices)
        if name in ('output_format', 'cut'):
            assert option['default'] == action.default
    # Every option that decides what is rendered or written is a control or a render option.
    hidden = {'help', 'summary', 'engine_library', 'quiet', 'io_threads'}
    assert set(actions) - hidden == controls | set(listed)


def test_guide_is_the_same_text_in_both_places_and_names_only_real_options(capsys):
    assert headless.main(['guide']) == 0
    printed = capsys.readouterr().out
    document = headless.controls_document()
    assert printed == '\n'.join(document['guide']) + '\n'
    known = options_of(headless.build_parser()) | options_of(headless.build_measure_parser())
    assert set(re.findall(r'--[a-z][a-z-]+', printed)) <= known
    for control in document['controls']:
        if control['name'] != 'texture_scale':
            assert control['option'] in printed
    for words in ('--texture-scale', '--shot-range', '--cut', '--region', 'fabiocolor-deflicker measure',
                  'never clamped', 'from one frame', 'EXR FLOAT keeps every engine value'):
        assert words in printed, words
    place = ('Where this tool sits. Usual signal path for a film scan: 1. signal adjustment (Faded Balancer, '
             '`faded-balancer`); 2. stabilisation and position (FilmGate Stabilizer, `fgs_cli`, then Fabiocolor '
             'Deflicker, `fabiocolor-deflicker`); 3. damage fixes (Advanced Dirt Removal, `adr`, for single-frame '
             'dust and dirt, then scratches and larger damage); 4. long steps such as diffusion healing last, in '
             'the background. It is the usual order, not a law: each step should receive the best signal the steps '
             'before it can give, a step whose damage the shot does not have is skipped, and a step may start from '
             'an earlier version when a later one cost it something it needs.')
    assert place in document['guide']
    # The defaults the guide names are the controls' defaults.
    defaults = {c['name']: c['default'] for c in document['controls']}
    assert defaults == {'movement': 'slow', 'brightness_tolerance': 100.0, 'colour_tolerance': 100.0,
                        'motion_tolerance': 100.0, 'texture_recovery': 100.0, 'texture_scale': 'resolution',
                        'source_frame_rate': 0.0}
    assert '--movement slow, the three tolerances at 100, --texture-recovery 100, --texture-scale resolution' in printed


def test_guide_and_controls_take_no_arguments(capsys):
    for command in ('guide', 'controls'):
        assert headless.main([command, 'extra']) == 2
        captured = capsys.readouterr()
        assert captured.out == '' and 'takes no arguments' in captured.err


def test_one_version_everywhere(capsys):
    assert headless.main(['--version']) == 0
    version = headless.PLUGIN_VERSION
    assert capsys.readouterr().out == f'fabiocolor-deflicker {version}\n'
    assert f'project(FabiocolorDeflickerOFX VERSION {version} ' in (ROOT / 'ofx' / 'CMakeLists.txt').read_text()
    assert (ROOT / 'CHANGELOG.md').read_text(encoding='utf-8').split('## ')[1].startswith(version + '\n')
    assert f'version-{version}-blue' in (ROOT / 'README.md').read_text(encoding='utf-8')
    assert f'#define MyAppVersion "{version}"' in (ROOT / 'installers' / 'win' / 'FabiocolorDeflicker.iss').read_text()
    assert (ROOT / 'installers' / 'mac' / 'distribution.xml').read_text().count(f'version="{version}"') == 2


def test_the_plugin_refuses_out_of_range_values_as_the_command_line_does(tmp_path, capsys):
    source = (ROOT / 'ofx' / 'src' / 'deflicker.cpp').read_text(encoding='utf-8')
    # The plugin does not clamp: its render stops on a value outside the range.
    assert ('recovery>=0.&&recovery<=100.&&std::isfinite(ly)&&std::isfinite(lc)&&std::isfinite(lm)'
            '&&std::min({ly,lc,lm})>=0&&std::max({ly,lc,lm})<=100,"unsupported parameter values"') in source
    assert 'overrideRate>=0.&&overrideRate<=240.,"invalid source frame rate override"' in source
    for option, value in (('--brightness-tolerance', '100.5'), ('--colour-tolerance', '-0.1'), ('--motion-tolerance', 'nan'),
                          ('--texture-recovery', '-1'), ('--source-frame-rate', '240.1'), ('--movement', 'faster'),
                          ('--texture-scale', 'width')):
        with pytest.raises(SystemExit) as exit_info:
            headless.main(['render', '-i', str(tmp_path), '-o', str(tmp_path / 'o'), option, value])
        assert exit_info.value.code == 2, option
        assert option in capsys.readouterr().err


@pytest.mark.parametrize('extra, words', [
    (['--cut', '40'], '--cut 40 is outside the shot 1-9'),
    (['--shot-range', '3-9', '--cut', '2', '--cut', '5'], '--cut 2 is outside the shot 3-9'),
    (['--dpx-bit-depth', '16', '--output-format', 'exr'], '--dpx-bit-depth applies to DPX output'),
    (['--exr-pixel-type', 'half'], '--exr-pixel-type applies to EXR output'),
    (['--exr-compression', 'piz', '--output-format', 'dpx'], '--exr-compression applies to EXR output'),
    (['--engine-library', 'engine.so'], '--engine-library needs an explicit --backend'),
    (['--region', '0,0,1,4'], 'at least 2 x 2'),
])
def test_contradictions_are_refused_before_rendering(tmp_path, capsys, fake_engine, extra, words):
    write_dpx_sequence(tmp_path / 'in', range(1, 10))
    for more in ([], ['--dry-run']):
        code, summary = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--frames', '4', '-q',
                             *extra, *more], capsys)
        assert code == 2 and summary['status'] == 'failed' and words in summary['errors'][0]['message']
    assert not fake_engine.calls and not (tmp_path / 'out').exists()


def test_a_cut_on_the_first_frame_of_the_shot_is_that_shot(tmp_path, capsys):
    write_dpx_sequence(tmp_path / 'in', range(1, 10))
    code, plan = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--frames', '2', '--cut', '1',
                      '--dry-run'], capsys)
    assert code == 0 and plan['cuts'] == [1] and plan['plan'][0]['window'] == [1, 7]


def test_summary_echoes_every_setting_used(tmp_path, capsys, fake_engine):
    write_dpx_sequence(tmp_path / 'in', range(1, 8))
    base = ['render', '-i', str(tmp_path / 'in'), '--frames', '3', '-q']
    code, summary = run(base + ['-o', str(tmp_path / 'a'), '--shot-range', '2-7', '--cut', '5',
                                '--brightness-tolerance', '40', '--motion-tolerance', '12.5', '--region', '1,1,6,4'], capsys)
    assert code == 0
    assert summary['params'] == {'movement': 'slow', 'brightness_tolerance': 40.0, 'colour_tolerance': 100.0,
                                 'motion_tolerance': 12.5, 'texture_recovery': 100.0, 'texture_scale': 'resolution',
                                 'source_frame_rate': 0.0}
    assert set(summary['params']) == {c['name'] for c in headless.CONTROLS}
    assert summary['engine_controls'] == {'motion_range': 'small', 'detail': 1.0, 'legacy_detail': False, 'luma': 40.0,
                                          'chroma': 100.0, 'motion': 12.5}
    assert summary['shot_range'] == [2, 7] and summary['cuts'] == [5] and summary['targets']['frames'] == '3'
    assert summary['region'] == {'x': 1, 'y': 1, 'width': 6, 'height': 4, 'whole_picture': False}
    # The depth DPX was written at, also when it was not asked for.
    assert summary['output']['format'] == 'dpx' and summary['output']['dpx_bit_depth'] == 10
    assert summary['output']['exr_pixel_type'] is None and summary['output']['exr_compression'] is None
    assert summary['backend']['requested'] == 'auto'
    code, summary = run(base + ['-o', str(tmp_path / 'b'), '--dpx-bit-depth', '16'], capsys)
    assert code == 0 and summary['output']['dpx_bit_depth'] == 16
    assert images.read_dpx(tmp_path / 'b' / 'scan.0000003.dpx')[1].bits == 16
    code, summary = run(base + ['-o', str(tmp_path / 'c'), '--output-format', 'exr', '--exr-compression', 'piz'], capsys)
    assert code == 0 and summary['output'] == {
        'directory': str(tmp_path / 'c'), 'format': 'exr', 'summary': str(tmp_path / 'c' / 'fabiocolor-deflicker-render.json'),
        'exr_pixel_type': 'float', 'exr_compression': 'piz', 'dpx_bit_depth': None}
    code, plan = run(base + ['-o', str(tmp_path / 'd'), '--dry-run'], capsys)
    assert code == 0 and plan['output']['dpx_bit_depth'] == 10 and plan['engine_controls']['motion_range'] == 'small'


# ----------------------------------------------------------------------------- measure

def write_levels(folder, levels, width=20, height=12, border=0, prefix='m.'):
    """Flat float EXR frames at the given levels, numbered from 1; an optional border stays at 0.5."""
    folder.mkdir(parents=True, exist_ok=True)
    for number, level in enumerate(levels, start=1):
        pixels = np.full((height, width, 3), 0.5, np.float32)
        inside = pixels[border:height - border, border:width - border] if border else pixels
        inside[...] = np.asarray(level, np.float32)
        images.write_exr(folder / f'{prefix}{number:04d}.exr', pixels)


def test_measure_reads_flicker_and_not_a_steady_drift(tmp_path, capsys):
    offset = headless.LEVEL_OFFSET
    flicker = [0.5 if n % 2 else 0.51 for n in range(12)]
    write_levels(tmp_path / 'flicker', flicker)
    code, document = run(['measure', '-i', str(tmp_path / 'flicker'), '--per-frame'], capsys)
    assert code == 0 and document['status'] == 'ok' and document['frames_not_measured'] == '1,12'
    step = 100 * (np.log(np.float32(0.51) + offset) - np.log(np.float32(0.5) + offset))   # about 1.9 %
    measurement = document['measurement']
    assert measurement['frames_measured'] == 10 and measurement['frames'] == '2-11'
    for record in ('luma', 'red', 'green', 'blue'):
        assert measurement['frame_to_frame_percent'][record] == pytest.approx(step / np.sqrt(1.5), abs=2e-4)
    assert measurement['frame_to_frame_percent']['red_against_green'] == 0
    assert measurement['per_frame_percent']['columns'] == ['frame', 'luma', 'red', 'green', 'blue']
    assert [row[1] > 0 for row in measurement['per_frame_percent']['rows']] == [n % 2 == 1 for n in range(2, 12)]
    # A level that drifts steadily is not flicker.
    write_levels(tmp_path / 'drift', [(0.3 + offset) * 1.01 ** n - offset for n in range(12)])
    code, document = run(['measure', '-i', str(tmp_path / 'drift')], capsys)
    assert code == 0 and document['measurement']['frame_to_frame_percent']['luma'] < 1e-3
    # A tint that pulses shows in one record against another.
    write_levels(tmp_path / 'tint', [(0.5, 0.5, 0.5) if n % 2 else (0.52, 0.5, 0.5) for n in range(8)])
    code, document = run(['measure', '-i', str(tmp_path / 'tint')], capsys)
    figures = document['measurement']['frame_to_frame_percent']
    assert figures['red'] > 2 and figures['green'] == 0 and figures['red_against_green'] == figures['red']
    assert not list(tmp_path.glob('*/*.json'))                                          # measure writes nothing


def test_measure_keeps_to_the_shot_and_the_region(tmp_path, capsys):
    # Two steady shots at different levels, and a border that never changes.
    write_levels(tmp_path / 'in', [0.3] * 6 + [0.6] * 6, border=3)
    base = ['measure', '-i', str(tmp_path / 'in')]
    code, document = run(base + ['--region', '3,3,14,6'], capsys)
    assert code == 0 and document['measurement']['frame_to_frame_percent']['luma'] > 5       # the cut reads as a change
    code, document = run(base + ['--region', '3,3,14,6', '--cut', '7'], capsys)
    assert code == 0 and document['cuts'] == [7] and document['frames_not_measured'] == '1,6-7,12'
    assert document['measurement']['frame_to_frame_percent']['luma'] == 0
    assert document['region'] == {'x': 3, 'y': 3, 'width': 14, 'height': 6, 'whole_picture': False}
    # A flickering picture inside a steady border: the whole frame reads lower than the picture.
    write_levels(tmp_path / 'b', [0.5 if n % 2 else 0.52 for n in range(8)], width=64, height=36, border=12)
    whole = run(['measure', '-i', str(tmp_path / 'b')], capsys)[1]['measurement']['frame_to_frame_percent']['luma']
    picture = run(['measure', '-i', str(tmp_path / 'b'), '--region', '12,12,40,12'], capsys)[1]
    assert picture['measurement']['frame_to_frame_percent']['luma'] > 2 and whole == 0


def test_measure_compares_a_render_with_its_source(tmp_path, capsys, fake_engine):
    write_levels(tmp_path / 'in', [0.5 if n % 2 else 0.53 for n in range(14)])
    code, _ = run(['render', '-i', str(tmp_path / 'in'), '-o', str(tmp_path / 'out'), '--frames', '4-11', '-q'], capsys)
    assert code == 0
    code, document = run(['measure', '-i', str(tmp_path / 'out'), '--against', str(tmp_path / 'in')], capsys)
    assert code == 0 and document['measurement']['frames'] == document['against_measurement']['frames'] == '5-10'
    before, after = document['change']['frame_to_frame_percent']['luma']
    assert before == document['against_measurement']['frame_to_frame_percent']['luma'] > 3
    assert after == document['measurement']['frame_to_frame_percent']['luma'] < 0.2 * before   # the window mean is steadier
    assert document['against']['directory'] == str(tmp_path / 'in')


@pytest.mark.parametrize('extra, words', [
    (['--frames', '1'], 'nothing to measure'),
    (['--frames', '30'], 'frames not on disk: 30'),
    (['--cut', '99'], '--cut 99 is outside the shot 1-8'),
    (['--region', '0,0,99,4'], 'not inside the 20x12 picture'),
    (['--shot-range', '2-6', '--frames', '7'], 'frames outside --shot-range 2-6: 7'),
])
def test_measure_refuses_what_it_cannot_measure(tmp_path, capsys, extra, words):
    write_levels(tmp_path / 'in', [0.5] * 8)
    code, document = run(['measure', '-i', str(tmp_path / 'in'), *extra], capsys)
    assert code == 2 and document['status'] == 'failed' and words in document['errors'][0]['message']


def test_measure_against_needs_the_same_frames(tmp_path, capsys):
    write_levels(tmp_path / 'render', [0.5] * 8)
    write_levels(tmp_path / 'source', [0.5] * 5)
    code, document = run(['measure', '-i', str(tmp_path / 'render'), '--against', str(tmp_path / 'source')], capsys)
    assert code == 2 and 'has no frames 6-8' in document['errors'][0]['message']
