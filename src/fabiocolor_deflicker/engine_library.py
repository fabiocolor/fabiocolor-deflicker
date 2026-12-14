"""ctypes binding to the OFX plugin's GPU engine (ofx/src/engine).

The plugin compiles the same engine source into its bundle; the build also
produces it as a standalone library with the identical C interface
(fcd_cuda_engine / fcd_opencl_engine on Windows and Linux, fcd_metal_engine on
macOS). The headless renderer loads that library, so it runs the plugin's
kernels, compile options and arithmetic rather than a reimplementation.
"""
from __future__ import annotations

import ctypes
import hashlib
import os
import sys
from pathlib import Path

import numpy as np

MOTION_RANGES = ('small', 'medium', 'large')
MAX_WINDOW = 11          # the plugin's ±5 frames
CONTEXT = 5


class Request(ctypes.Structure):
    _fields_ = [('width', ctypes.c_int32), ('height', ctypes.c_int32), ('count', ctypes.c_int32),
                ('center', ctypes.c_int32), ('motion_range', ctypes.c_int32), ('legacy_detail', ctypes.c_int32),
                ('detail', ctypes.c_double), ('luma', ctypes.c_double), ('chroma', ctypes.c_double),
                ('motion', ctypes.c_double)]


def _names(backend):
    if sys.platform == 'win32':
        return [f'fcd_{backend}_engine.dll']
    if sys.platform == 'darwin':
        return [f'libfcd_{backend}_engine.dylib']
    return [f'libfcd_{backend}_engine.so']


def backends_for_platform():
    return ['metal'] if sys.platform == 'darwin' else ['cuda', 'opencl']


def search_directories():
    """Where engine libraries are looked for, in order."""
    dirs = []
    if os.environ.get('FABIOCOLOR_DEFLICKER_ENGINE_DIR'):
        dirs.append(Path(os.environ['FABIOCOLOR_DEFLICKER_ENGINE_DIR']))
    if getattr(sys, 'frozen', False):
        return [*dirs, Path(sys.executable).resolve().parent / 'engines']
    repo = Path(__file__).resolve().parents[2]
    for build in ('ofx/build', 'build', 'ofx/build-release'):
        for sub in ('Release', '', 'RelWithDebInfo'):
            dirs.append(repo / build / sub)
    return [d for d in dirs]


def find_library(backend, explicit=None):
    if explicit:
        path = Path(explicit).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'engine library {path} does not exist')
        return path.resolve()
    env = os.environ.get(f'FABIOCOLOR_DEFLICKER_{backend.upper()}_ENGINE')
    if env:
        path = Path(env).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f'FABIOCOLOR_DEFLICKER_{backend.upper()}_ENGINE={path} does not exist')
        return path.resolve()
    for directory in search_directories():
        for name in _names(backend):
            if (directory / name).is_file():
                return (directory / name).resolve()
    return None


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


class EngineError(RuntimeError):
    pass


class Engine:
    """One engine instance (the plugin keeps one per instance and frame size)."""

    def __init__(self, backend, library_path):
        self.backend = backend
        self.library_path = Path(library_path)
        if sys.platform == 'win32':
            # The CUDA runtime is linked statically; nvcuda.dll comes from the driver.
            os.add_dll_directory(str(self.library_path.parent))
        self.lib = ctypes.CDLL(str(self.library_path))
        P = ctypes.POINTER
        lib = self.lib
        lib.fcd_engine_create.restype = ctypes.c_void_p
        lib.fcd_engine_create.argtypes = [ctypes.c_char_p, ctypes.c_size_t]
        lib.fcd_engine_destroy.argtypes = [ctypes.c_void_p]
        lib.fcd_engine_identity.restype = ctypes.c_char_p
        lib.fcd_engine_identity.argtypes = [ctypes.c_void_p]
        lib.fcd_engine_render.restype = ctypes.c_int
        lib.fcd_engine_render.argtypes = [ctypes.c_void_p, P(Request), P(P(ctypes.c_float)), P(ctypes.c_uint64),
                                          P(ctypes.c_float), ctypes.c_char_p, ctypes.c_size_t]
        self._host_test = getattr(lib, f'fcd_engine_test_host_{backend}', None)
        if self._host_test is not None:
            self._host_test.restype = ctypes.c_int
            self._host_test.argtypes = [ctypes.c_void_p, P(Request), P(P(ctypes.c_float)), P(ctypes.c_int32),
                                        P(ctypes.c_float), P(ctypes.c_uint32), ctypes.c_char_p, ctypes.c_size_t]
        self._error = ctypes.create_string_buffer(1024)
        self.handle = lib.fcd_engine_create(self._error, len(self._error))
        if not self.handle:
            raise EngineError(f'{backend} engine unavailable: {self._error.value.decode(errors="replace")}')
        self.identity = lib.fcd_engine_identity(self.handle).decode()

    def close(self):
        if getattr(self, 'handle', None):
            self.lib.fcd_engine_destroy(self.handle)
            self.handle = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def render(self, frames, center, motion_range, detail, legacy_detail, luma, chroma, motion, keys=None,
               host_route=False):
        """frames: list of H,W,3 float32 C-contiguous top-down RGB (one shot).
        Returns the centre frame's H,W,3 float32 result."""
        count = len(frames)
        h, w, _ = frames[0].shape
        request = Request(w, h, count, center, MOTION_RANGES.index(motion_range), int(bool(legacy_detail)),
                          float(detail), float(luma), float(chroma), float(motion))
        P = ctypes.POINTER(ctypes.c_float)
        pointers = (P * count)(*[f.ctypes.data_as(P) for f in frames])
        out = np.empty((h, w, 3), np.float32)
        if host_route:
            # The host-GPU-buffer route (hosts that pass CUDA/OpenCL images), for CLI/plugin checks.
            if self._host_test is None:
                raise EngineError(f'{self.backend} library has no host-buffer test entry')
            indices = (ctypes.c_int32 * count)(*(keys or list(range(count))))
            fresh = ctypes.c_uint32()
            status = self._host_test(self.handle, ctypes.byref(request), pointers, indices, out.ctypes.data_as(P),
                                     ctypes.byref(fresh), self._error, len(self._error))
        else:
            k = (ctypes.c_uint64 * count)(*(keys or [0] * count))
            status = self.lib.fcd_engine_render(self.handle, ctypes.byref(request), pointers, k, out.ctypes.data_as(P),
                                                self._error, len(self._error))
        if status != 0:
            raise EngineError(f'{self.backend} engine render failed: {self._error.value.decode(errors="replace")}')
        return out


def cuda_device_name():
    """Name of CUDA device 0 as the driver reports it (None without a driver)."""
    try:
        lib = ctypes.WinDLL('nvcuda.dll') if sys.platform == 'win32' else ctypes.CDLL('libcuda.so.1')
        if lib.cuInit(0) != 0:
            return None
        device = ctypes.c_int()
        if lib.cuDeviceGet(ctypes.byref(device), 0) != 0:
            return None
        name = ctypes.create_string_buffer(256)
        if lib.cuDeviceGetName(name, 256, device) != 0:
            return None
        version = ctypes.c_int()
        lib.cuDriverGetVersion(ctypes.byref(version))
        return f'{name.value.decode()} (CUDA driver API {version.value // 1000}.{version.value % 1000 // 10})'
    except OSError:
        return None


def _device_from_identity(identity):
    """OpenCL identities end in device name, driver version and OpenCL version."""
    parts = (identity or '').split(':')
    return parts[-3] if identity and identity.startswith('fcd-opencl-engine') and len(parts) >= 5 else None


def _nvidia_driver_present():
    try:
        ctypes.WinDLL('nvcuda.dll') if sys.platform == 'win32' else ctypes.CDLL('libcuda.so.1')
        return True
    except OSError:
        return False


def open_engine(requested='auto', explicit_library=None):
    """Mirrors the plugin's CPU-image engine choice: CUDA where usable, else
    OpenCL (Windows/Linux); Metal on macOS. Returns (engine, selection dict)."""
    attempts = []
    if requested == 'auto':
        candidates = backends_for_platform()
    else:
        candidates = [requested]
    if explicit_library and len(candidates) != 1:
        raise EngineError('--engine-library needs an explicit --backend')
    for backend in candidates:
        try:
            path = find_library(backend, explicit_library)
        except FileNotFoundError as exc:
            attempts.append({'backend': backend, 'error': str(exc)})
            continue
        if path is None:
            attempts.append({'backend': backend, 'error': f'no {_names(backend)[0]} found (searched --engine-library, '
                                                          f'FABIOCOLOR_DEFLICKER_{backend.upper()}_ENGINE, FABIOCOLOR_DEFLICKER_ENGINE_DIR, ofx/build)'})
            continue
        if backend == 'cuda' and not _nvidia_driver_present():
            # Loading the engine would fail with a packager message that hides the real cause.
            attempts.append({'backend': backend, 'library': str(path),
                             'error': 'no NVIDIA driver (nvcuda.dll / libcuda.so.1 not found)'})
            continue
        try:
            engine = Engine(backend, path)
        except (OSError, EngineError) as exc:
            error = str(exc)
            if backend == 'opencl' and 'error -1001' in error:
                error += ' (no OpenCL driver is installed for this GPU)'
            attempts.append({'backend': backend, 'library': str(path), 'error': error})
            continue
        selection = {'requested': requested, 'selected': backend, 'library': str(path),
                     'library_sha256': sha256(path), 'engine_identity': engine.identity,
                     'device': cuda_device_name() if backend == 'cuda' else _device_from_identity(engine.identity),
                     'skipped': attempts}
        return engine, selection
    raise EngineError('no usable engine: ' + '; '.join(f"{a['backend']}: {a['error']}" for a in attempts))
