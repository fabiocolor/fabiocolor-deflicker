"""Bundle the headless command, its Python runtime and GPU engine libraries."""

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import OpenEXR


ROOT = Path(__file__).resolve().parents[1]
NAME = 'fabiocolor-deflicker'
LIBRARIES = {
    'Windows': ('fcd_cuda_engine.dll', 'fcd_opencl_engine.dll'),
    'Linux': ('libfcd_cuda_engine.so', 'libfcd_opencl_engine.so'),
    'Darwin': ('libfcd_metal_engine.dylib',),
}
PLATFORMS = {
    ('Windows', 'amd64'): 'windows-x64',
    ('Linux', 'x86_64'): 'linux-x64',
    ('Darwin', 'arm64'): 'macos-arm64',
}

# Runs in the packaged command before anything else is imported. The package carries the C++
# runtime of the computer it was built on. GPU drivers are the computer's own libraries and
# may need a newer one: with the older copy loaded first, an OpenCL driver fails to load and
# the engine reports that no driver is installed. Whichever copy a process loads first serves
# all of it, so on Linux the system's copy is loaded first when it is the newer one.
CXX_RUNTIME = r'''
def prefer_newer_system_cxx_runtime():
    if not sys.platform.startswith('linux'):
        return
    import ctypes
    import os
    import re

    def level(path):
        try:
            with open(path, 'rb') as stream:
                names = re.findall(rb'GLIBCXX_(\d+(?:\.\d+)+)\0', stream.read())
        except OSError:
            return ()
        return max((tuple(map(int, name.split(b'.'))) for name in names), default=())

    own = getattr(sys, '_MEIPASS', '')
    bundled = level(os.path.join(own, 'libstdc++.so.6'))
    if not bundled:
        return
    folders = os.environ.get('LD_LIBRARY_PATH_ORIG', '').split(':') + [
        '/usr/lib/x86_64-linux-gnu', '/lib/x86_64-linux-gnu', '/usr/lib64', '/lib64', '/usr/lib', '/lib']
    for folder in folders:
        if not folder or os.path.realpath(folder) == os.path.realpath(own):
            continue
        if level(os.path.join(folder, 'libstdc++.so.6')) <= bundled:
            continue
        try:
            for name in ('libgcc_s.so.1', 'libstdc++.so.6'):
                if os.path.isfile(os.path.join(folder, name)):
                    ctypes.CDLL(os.path.join(folder, name), mode=ctypes.RTLD_GLOBAL)
            return
        except OSError:
            continue
'''


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def smoke_test(executable, scratch, engines):
    env = {name: value for name, value in os.environ.items()
           if not name.upper().startswith('FABIOCOLOR_DEFLICKER_')}
    for args in (['--version'], ['render', '--help'], ['controls'], ['guide'], ['measure', '--help']):
        subprocess.run([str(executable), *args], cwd=scratch, env=env, check=True,
                       stdout=subprocess.DEVNULL)

    source = scratch / 'scans'
    source.mkdir()
    pixels = np.full((16, 16, 3), 0.4, dtype=np.float32)
    header = {'type': OpenEXR.scanlineimage, 'compression': OpenEXR.ZIP_COMPRESSION}
    with OpenEXR.File(header, {'RGB': pixels}) as file:
        file.write(str(source / 'shot.0001.exr'))
    output = scratch / 'renders'
    result = subprocess.check_output([
        str(executable), 'render', '--input', str(source), '--output', str(output),
        '--output-format', 'exr', '--dry-run',
    ], cwd=scratch, env=env, text=True)
    summary = json.loads(result)
    libraries = set(summary['backend']['libraries'].values())
    if libraries != {str(library.resolve()) for library in engines.iterdir()} or output.exists():
        raise SystemExit('Packaged EXR dry run failed to find a bundled engine or wrote outputs')


def build(version, engine_dirs, output):
    system = platform.system()
    target = PLATFORMS.get((system, platform.machine().lower()))
    if not target:
        raise SystemExit(f'Unsupported package platform {system} {platform.machine()}')
    engines = []
    for name in LIBRARIES[system]:
        candidates = [root / name for root in engine_dirs if (root / name).is_file()]
        if len(candidates) != 1:
            raise SystemExit(f'Expected one engine library {name}, found {len(candidates)}')
        engines.append(candidates[0])

    stem = f'FabiocolorDeflickerCLI-{version}-{target}'
    archive_format = 'zip' if system == 'Windows' else 'gztar'
    suffix = '.zip' if system == 'Windows' else '.tar.gz'
    destination = output / f'{stem}{suffix}'
    if destination.exists():
        raise SystemExit(f'Archive already exists at {destination}')
    output.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='fcd-package-', dir=output) as scratch:
        scratch = Path(scratch)
        launcher = scratch / 'launcher.py'
        launcher.write_text(
            'import sys\n'
            f'{CXX_RUNTIME}\n'
            'prefer_newer_system_cxx_runtime()\n'
            'from fabiocolor_deflicker.headless import main\n'
            f'if sys.argv[1:] == ["--version"]:\n    print("{NAME} {version}")\n'
            'else:\n    sys.exit(main())\n', encoding='utf-8',
        )
        subprocess.run([
            sys.executable, '-m', 'PyInstaller', '--noconfirm', '--noupx', '--onedir',
            '--name', NAME, '--paths', str(ROOT / 'src'), '--distpath', str(scratch),
            '--workpath', str(scratch / 'work'), '--specpath', str(scratch),
            '--copy-metadata', 'numpy', '--copy-metadata', 'OpenEXR',
            str(launcher),
        ], check=True)
        bundle = scratch / stem
        (scratch / NAME).rename(bundle)
        (bundle / 'engines').mkdir()
        for engine in engines:
            shutil.copy2(engine, bundle / 'engines' / engine.name)
        shutil.copy2(ROOT / 'docs' / 'CLI.md', bundle / 'README.md')

        manifest = {
            'version': version,
            'platform': target,
            'source_commit': subprocess.check_output(
                ['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True,
            ).strip(),
            'python': platform.python_version(),
            'dependencies': {package: importlib.metadata.version(package)
                             for package in ('numpy', 'OpenEXR', 'pyinstaller')},
            'engines': {engine.name: digest(bundle / 'engines' / engine.name) for engine in engines},
        }
        (bundle / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n', encoding='utf-8')
        executable = bundle / (f'{NAME}.exe' if system == 'Windows' else NAME)
        smoke_test(executable, scratch, bundle / 'engines')

        archive = Path(shutil.make_archive(str(scratch / stem), archive_format, scratch, stem))
        with destination.open('xb') as target_stream, archive.open('rb') as source_stream:
            shutil.copyfileobj(source_stream, target_stream)
    print(f'{digest(destination)}  {destination.name}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--version', required=True)
    parser.add_argument('--engine-dir', action='append', type=Path, required=True)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if not re.fullmatch(r'\d+\.\d+\.\d+', args.version):
        parser.error('--version must be MAJOR.MINOR.PATCH')
    build(args.version, args.engine_dir, args.output.resolve())
