"""Numbered DPX/EXR image sequences for the headless renderer.

Pixels are read as delivered: DPX code values are normalized to 0..1 by the
maximum code of their bit depth (no transfer, log/lin or primaries
conversion); EXR channels are read as stored (HALF widens exactly to float32).
Rows are returned top-down, RGB(A) interleaved, which is the layout the plugin
packs for its engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import os
import re
import struct
from threading import Lock

import numpy as np

FORMATS = {'.dpx': 'dpx', '.exr': 'exr'}
_NUMBERED = re.compile(r'^(?P<prefix>.*?)(?P<number>\d+)$')
_EXR_THREAD_LOCK = Lock()


@dataclass(frozen=True)
class Sequence:
    directory: Path
    prefix: str
    padding: int
    extension: str          # as written on disk, e.g. '.dpx'
    frames: dict            # frame number -> Path

    @property
    def format(self):
        return FORMATS[self.extension.lower()]

    def name(self, frame, extension=None):
        return f'{self.prefix}{frame:0{self.padding}d}{extension or self.extension}'

    @property
    def pattern(self):
        return f'{self.prefix}{"#" * self.padding}{self.extension}'


def _split(path):
    match = _NUMBERED.match(path.stem)
    if not match or path.suffix.lower() not in FORMATS:
        return None
    return match['prefix'], match['number'], path.suffix


def _collect(directory, prefix, padding, extension):
    frames = {}
    for entry in os.scandir(directory):
        if not entry.is_file():
            continue
        parts = _split(Path(entry.name))
        if not parts:
            continue
        p, number, ext = parts
        # Unpadded numbering (frame.9, frame.10) shares one padding width of 1.
        if p == prefix and ext.lower() == extension.lower() and (len(number) == padding or (padding == 1 and not number.startswith('0'))):
            frame = int(number)
            if frame in frames:
                raise ValueError(f'frame {frame} appears twice: {frames[frame].name} and {entry.name}')
            frames[frame] = Path(directory) / entry.name
    return frames


def discover(spec):
    """Resolves a directory, a single frame file or a NAME.####.EXT / %0Nd
    pattern into a Sequence. Returns (sequence, requested_frame or None)."""
    path = Path(spec).expanduser()
    if path.is_dir():
        groups = {}
        for entry in os.scandir(path):
            if entry.is_file() and (parts := _split(Path(entry.name))):
                prefix, number, ext = parts
                groups.setdefault((prefix, len(number), ext.lower()), []).append(entry.name)
        if not groups:
            raise ValueError(f'no numbered DPX or EXR frames in {path}')
        if len(groups) > 1:
            names = ', '.join(f'{p}{"#" * n}{e} ({len(v)} files)' for (p, n, e), v in sorted(groups.items()))
            raise ValueError(f'{path} holds more than one sequence ({names}); pass a frame file or a NAME.####.EXT pattern')
        (prefix, padding, _), names = next(iter(groups.items()))
        extension = Path(names[0]).suffix
        return Sequence(path.resolve(), prefix, padding, extension, _collect(path, prefix, padding, extension)), None
    hashes = re.search(r'(#+|%0?(\d*)d)(?=\.[^.]+$)', path.name)
    if hashes:
        token = hashes.group(1)
        padding = len(token) if token.startswith('#') else int(hashes.group(2) or 1)
        prefix = path.name[:hashes.start()]
        extension = path.suffix
        if extension.lower() not in FORMATS:
            raise ValueError(f'unsupported image format {extension}; use DPX or EXR')
        directory = path.parent
        if not directory.is_dir():
            raise ValueError(f'input folder {directory} does not exist')
        frames = _collect(directory, prefix, padding, extension)
        if not frames:
            raise ValueError(f'no frames match {spec}')
        return Sequence(directory.resolve(), prefix, padding, extension, frames), None
    if path.is_file():
        parts = _split(path)
        if not parts:
            if path.suffix.lower() not in FORMATS:
                raise ValueError(f'unsupported image format {path.suffix}; use DPX or EXR')
            # A lone unnumbered frame: a one-frame shot numbered 0.
            return Sequence(path.parent.resolve(), path.stem, 0, path.suffix, {0: path.resolve()}), 0
        prefix, number, extension = parts
        sequence = Sequence(path.parent.resolve(), prefix, len(number), extension,
                            _collect(path.parent, prefix, len(number), extension))
        return sequence, int(number)
    raise ValueError(f'input {spec} does not exist')


# ----------------------------------------------------------------------------- DPX

@dataclass
class DpxLayout:
    endian: str
    width: int
    height: int
    channels: int           # 3 (RGB) or 4 (RGBA)
    bits: int
    packing: int
    data_offset: int
    descriptor: int
    transfer: int
    colorimetric: int
    header: bytes = field(repr=False)


def _dpx_layout(raw, path):
    magic = raw[:4]
    if magic == b'SDPX':
        e = '>'
    elif magic == b'XPDS':
        e = '<'
    else:
        raise ValueError(f'{path}: not a DPX file')
    u32 = lambda o: struct.unpack_from(e + 'I', raw, o)[0]
    u16 = lambda o: struct.unpack_from(e + 'H', raw, o)[0]
    offset = u32(4)
    orientation, elements = u16(768), u16(770)
    width, height = u32(772), u32(776)
    sign = u32(780)
    descriptor, transfer, colorimetric, bits = raw[800], raw[801], raw[802], raw[803]
    packing, encoding = u16(804), u16(806)
    element_offset, eol = u32(808), u32(812)
    if elements != 1:
        raise ValueError(f'{path}: DPX with {elements} image elements is not supported (one RGB/RGBA element)')
    if descriptor not in (50, 51):
        raise ValueError(f'{path}: DPX descriptor {descriptor} is not RGB (50) or RGBA (51)')
    if orientation != 0:
        raise ValueError(f'{path}: DPX orientation {orientation} is not left-to-right, top-to-bottom')
    if encoding != 0 or sign != 0:
        raise ValueError(f'{path}: run-length encoded or signed DPX is not supported')
    if eol not in (0, 0xFFFFFFFF):
        raise ValueError(f'{path}: DPX end-of-line padding is not supported')
    if not ((bits == 10 and packing in (1, 2)) or (bits == 16 and packing == 0) or (bits == 12 and packing in (1, 2)) or (bits == 8 and packing == 0)):
        raise ValueError(f'{path}: DPX {bits}-bit packing {packing} is not supported '
                         '(8-bit, 10-bit or 12-bit filled, 16-bit)')
    data_offset = element_offset if element_offset not in (0, 0xFFFFFFFF) else offset
    return DpxLayout(e, width, height, 3 if descriptor == 50 else 4, bits, packing, data_offset,
                     descriptor, transfer, colorimetric, bytes(raw[:data_offset]))


def _dpx_codes(raw, layout):
    w, h, n = layout.width, layout.height, layout.channels
    count = w * n
    e = layout.endian
    if layout.bits == 10:
        words_per_line = (count + 2) // 3
        words = np.frombuffer(raw, dtype=np.dtype(e + 'u4'), count=words_per_line * h, offset=layout.data_offset)
        words = words.reshape(h, words_per_line)
        shift = (22, 12, 2) if layout.packing == 1 else (20, 10, 0)
        codes = np.stack([(words >> s) & 0x3FF for s in shift], axis=-1).reshape(h, words_per_line * 3)[:, :count]
        return codes.astype(np.float32), 1023
    if layout.bits == 12:
        values = np.frombuffer(raw, dtype=np.dtype(e + 'u2'), count=count * h, offset=layout.data_offset).reshape(h, count)
        codes = (values >> 4) if layout.packing == 1 else (values & 0xFFF)
        return codes.astype(np.float32), 4095
    if layout.bits == 16:
        values = np.frombuffer(raw, dtype=np.dtype(e + 'u2'), count=count * h, offset=layout.data_offset).reshape(h, count)
        return values.astype(np.float32), 65535
    values = np.frombuffer(raw, dtype=np.uint8, count=count * h, offset=layout.data_offset).reshape(h, count)
    return values.astype(np.float32), 255


def read_dpx(path):
    raw = Path(path).read_bytes()
    layout = _dpx_layout(raw, path)
    codes, maximum = _dpx_codes(raw, layout)
    # float32(code) / float32(max): the usual host decode of integer DPX to float.
    pixels = (codes / np.float32(maximum)).astype(np.float32).reshape(layout.height, layout.width, layout.channels)
    return pixels, layout


def encode_dpx(pixels, layout, bits):
    """Quantizes to DPX codes (round half to even after clipping to 0..1).
    Returns (image data, clipped_low, clipped_high, max rounding error, max clipping error)."""
    h, w, n = pixels.shape
    maximum = (1 << bits) - 1
    low = int(np.count_nonzero(pixels < 0)); high = int(np.count_nonzero(pixels > 1))
    clipped = np.clip(pixels, 0, 1).astype(np.float64)
    codes = np.rint(clipped * maximum)
    error = float(np.max(np.abs(codes / maximum - clipped))) if pixels.size else 0.0      # rounding only
    clip = float(np.max(np.abs(clipped - pixels))) if pixels.size else 0.0              # clipping only
    codes = codes.astype(np.uint32).reshape(h, w * n)
    e = layout.endian
    if bits == 10:
        count = w * n
        words_per_line = (count + 2) // 3
        padded = np.zeros((h, words_per_line * 3), np.uint32)
        padded[:, :count] = codes
        padded = padded.reshape(h, words_per_line, 3)
        words = (padded[..., 0] << 22) | (padded[..., 1] << 12) | (padded[..., 2] << 2)  # filled, method A
        data = words.astype(np.dtype(e + 'u4')).tobytes()
    elif bits == 16:
        data = codes.astype(np.dtype(e + 'u2')).tobytes()
    else:
        raise ValueError('DPX output supports 10-bit and 16-bit')
    return data, low, high, error, clip


def new_dpx_layout(width, height, channels):
    """A fresh big-endian DPX 2.0 header (for DPX written from EXR input).
    Transfer and colorimetric are 0 (user-defined): EXR declares neither."""
    header = bytearray(b'\xff' * 2048)
    header[0:4] = b'SDPX'
    struct.pack_into('>I', header, 4, 2048)
    header[8:16] = b'V2.0\0\0\0\0'
    struct.pack_into('>IIII', header, 20, 1, 1664, 384, 0)            # ditto key, header sizes, no user data
    for start, end in ((36, 136), (136, 160), (160, 260), (260, 460), (460, 660)):
        header[start:end] = b'\0' * (end - start)
    stamp = datetime_stamp()
    header[136:136 + len(stamp)] = stamp
    creator = b'Fabiocolor Deflicker headless'
    header[160:160 + len(creator)] = creator
    struct.pack_into('>HHII', header, 768, 0, 1, width, height)
    struct.pack_into('>IIfIf', header, 780, 0, 0, 0.0, 1023, 0.0)
    header[800:804] = bytes([50 if channels == 3 else 51, 0, 0, 10])
    struct.pack_into('>HHIII', header, 804, 1, 0, 2048, 0, 0)
    header[820:852] = b'\0' * 32
    return DpxLayout('>', width, height, channels, 10, 1, 2048, header[800], 0, 0, bytes(header))


def datetime_stamp():
    from datetime import datetime
    return datetime.now().strftime('%Y:%m:%d:%H:%M:%S').encode()


def write_dpx(path, pixels, layout, bits, name=None):
    data, low, high, error, clip = encode_dpx(pixels, layout, bits)
    header = bytearray(layout.header)
    e = layout.endian
    struct.pack_into(e + 'I', header, 16, len(header) + len(data))              # total file size
    if name is not None:
        encoded = name.encode('utf-8')[:99]
        header[36:136] = encoded + b'\0' * (100 - len(encoded))                 # image file name
    if bits != layout.bits or (bits == 10 and layout.packing != 1):
        header[803] = bits
        struct.pack_into(e + 'H', header, 804, 1 if bits == 10 else 0)
        struct.pack_into(e + 'I', header, 784, 0)                                 # reference low code
        struct.pack_into(e + 'I', header, 792, (1 << bits) - 1)                   # reference high code
    struct.pack_into(e + 'I', header, 812, 0)                                     # no end-of-line padding
    _atomic_write(path, bytes(header) + data)
    return {'clipped_low': low, 'clipped_high': high, 'max_clip_error': clip, 'max_quantization_error': error}


# ----------------------------------------------------------------------------- EXR

def _openexr():
    try:
        import OpenEXR
    except ImportError as exc:  # pragma: no cover - dependency guard
        raise RuntimeError('EXR support needs the OpenEXR package: uv sync --extra analysis') from exc
    return OpenEXR


def configure_exr_threads():
    """Initialize OpenEXR's shared compression pool before CLI file workers start."""
    exr = _openexr()
    if not hasattr(exr, 'set_global_thread_count'):
        return 0  # OpenEXR before 3.5 has no Python pool configuration.
    with _EXR_THREAD_LOCK:
        workers = exr.global_thread_count()
        if workers == 0:
            available_cpus = getattr(os, 'process_cpu_count', os.cpu_count)() or 1
            if available_cpus > 1:
                workers = min(available_cpus, 16)
                exr.set_global_thread_count(workers)
        return workers


@dataclass
class ExrLayout:
    width: int
    height: int
    channels: int
    pixel_type: str
    header: dict = field(repr=False)


def read_exr(path):
    OpenEXR = _openexr()
    with OpenEXR.File(str(path), separate_channels=True) as file:
        if len(file.parts) != 1:
            raise ValueError(f'{path}: multi-part EXR is not supported')
        channels = file.channels()
        header = dict(file.header())
        missing = [c for c in 'RGB' if c not in channels]
        if missing:
            raise ValueError(f'{path}: EXR needs R, G and B channels (found {sorted(channels)})')
        names = ['R', 'G', 'B'] + (['A'] if 'A' in channels else [])
        types = set()
        planes = []
        for name in names:
            channel = channels[name]
            if channel.xSampling != 1 or channel.ySampling != 1:
                raise ValueError(f'{path}: subsampled EXR channel {name} is not supported')
            if channel.type() == OpenEXR.FLOAT:
                types.add('float')
            elif channel.type() == OpenEXR.HALF:
                types.add('half')
            else:
                raise ValueError(f'{path}: EXR channel {name} is not HALF or FLOAT')
            planes.append(np.asarray(channel.pixels, dtype=np.float32))
        h, w = planes[0].shape
        data_window, display_window = header['dataWindow'], header['displayWindow']
        full = (np.array([0, 0]), np.array([w - 1, h - 1]))
        if not all(np.array_equal(a, b) for a, b in zip(data_window, display_window)) or \
                not all(np.array_equal(a, b) for a, b in zip(data_window, full)):
            raise ValueError(f'{path}: EXR data window must equal the origin-zero display window (no implicit crop)')
        pixels = np.ascontiguousarray(np.stack(planes, axis=-1))
    return pixels, ExrLayout(w, h, len(names), 'float' if 'float' in types else 'half', header)


_EXR_HEADER_SKIP = {'channels', 'dataWindow', 'displayWindow', 'compression', 'type', 'tiles', 'chunkCount',
                    'version', 'name', 'lineOrder'}


def write_exr(path, pixels, pixel_type='float', header=None, compression='zip'):
    OpenEXR = _openexr()
    h, w, n = pixels.shape
    names = 'RGBA'[:n]
    dtype = np.float32 if pixel_type == 'float' else np.float16
    error = 0.0
    planes = {}
    for k, name in enumerate(names):
        plane = np.ascontiguousarray(pixels[..., k])
        if dtype is np.float16:
            stored = plane.astype(np.float16)
            error = max(error, float(np.max(np.abs(stored.astype(np.float64) - plane))) if plane.size else 0.0)
            plane = stored
        planes[name] = plane
    out_header = {k: v for k, v in (header or {}).items() if k not in _EXR_HEADER_SKIP}
    out_header['compression'] = {'none': OpenEXR.NO_COMPRESSION, 'zip': OpenEXR.ZIP_COMPRESSION,
                                 'piz': OpenEXR.PIZ_COMPRESSION}[compression]
    out_header['type'] = OpenEXR.scanlineimage
    tmp = _temporary(path)
    try:
        with OpenEXR.File(out_header, planes) as file:
            file.write(str(tmp))
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    nonfinite_high = int(np.count_nonzero(np.abs(pixels) > 65504)) if dtype is np.float16 else 0
    return {'clipped_low': 0, 'clipped_high': nonfinite_high, 'max_clip_error': 0.0, 'max_quantization_error': error}


# ----------------------------------------------------------------------------- files

def _temporary(path):
    path = Path(path)
    return path.with_name(f'.{path.name}.partial-{os.getpid()}')


def _atomic_write(path, data):
    tmp = _temporary(path)
    try:
        with open(tmp, 'xb') as handle:
            handle.write(data)
        # os.replace would overwrite; publication must never replace a file.
        if Path(path).exists():
            raise FileExistsError(f'{path} already exists')
        os.replace(tmp, path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def read_frame(path):
    """Returns (H,W,3|4 float32 top-down pixels, layout)."""
    kind = FORMATS[Path(path).suffix.lower()]
    return read_dpx(path) if kind == 'dpx' else read_exr(path)
