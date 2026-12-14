"""Build the OFX plugin bundle for this OS from the tagged release commit.

    python tools/build_plugin.py 1.0.0 --output dist
    python tools/build_plugin.py 1.0.0 --output dist --cuda-toolset "C:/CUDA/v12.9"   # Windows

A release builds only committed source at the tag v<version>, whose version must
match ofx/CMakeLists.txt. The build ID compiled into the plugin (and written to
the plugin log at load) is the commit's 12-digit hash.

Output: FabiocolorDeflicker-<version>-<platform>.zip and a matching
.manifest.json with the toolchain and the SHA-256 of every bundle file.
Existing files are never overwritten.
"""
import argparse
import hashlib
import json
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PLATFORMS = {'Windows': ('windows-x64', 'Win64'), 'Darwin': ('macos-arm64', 'MacOS'), 'Linux': ('linux-x64', 'Linux-x86-64')}


def run(*args, **kw):
    result = subprocess.run(args, text=True, capture_output=True, **kw)
    if result.returncode:
        sys.stderr.write(result.stdout[-20000:] + result.stderr[-20000:])
        raise subprocess.CalledProcessError(result.returncode, args)
    return result.stdout.strip()


def sha256(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def check_source(version, allow_untagged):
    declared = re.search(r'project\(FabiocolorDeflickerOFX VERSION (\S+)', (ROOT / 'ofx/CMakeLists.txt').read_text()).group(1)
    if declared != version:
        sys.exit(f'ofx/CMakeLists.txt declares {declared}, not {version}')
    if run('git', '-C', str(ROOT), 'status', '--porcelain', '--untracked-files=no', '--', 'ofx'):
        sys.exit('ofx/ has uncommitted changes; a release builds only committed source')
    head = run('git', '-C', str(ROOT), 'rev-parse', 'HEAD')
    if not allow_untagged:
        try:
            tagged = run('git', '-C', str(ROOT), 'rev-parse', f'v{version}^{{commit}}')
        except subprocess.CalledProcessError:
            sys.exit(f'tag v{version} does not exist')
        if tagged != head:
            sys.exit(f'HEAD is not v{version}')
    return head


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument('version')
    a.add_argument('--output', type=Path, required=True)
    a.add_argument('--cuda-toolset', help='Windows: CUDA toolkit directory for the Visual Studio CUDA toolset')
    a.add_argument('--cmake-arg', action='append', default=[], help='extra CMake configure argument')
    a.add_argument('--allow-untagged', action='store_true', help='test build of a commit that is not the release tag')
    args = a.parse_args()
    system = platform.system()
    if system not in PLATFORMS:
        sys.exit(f'unsupported OS {system}')
    name, arch = PLATFORMS[system]
    commit = check_source(args.version, args.allow_untagged)
    build_id = commit[:12]
    out = args.output.resolve()
    stem = f'FabiocolorDeflicker-{args.version}-{name}'
    archive, manifest_path = out / f'{stem}.zip', out / f'{stem}.manifest.json'
    if archive.exists() or manifest_path.exists():
        sys.exit(f'{archive} exists; releases are never overwritten')
    out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix='fcd-plugin-') as tmp:
        tmp = Path(tmp)
        source, build = tmp / 'src', tmp / 'build'
        source.mkdir()
        tar = tmp / 'source.tar'
        run('git', '-C', str(ROOT), 'archive', '--format=tar', '-o', str(tar), commit, 'ofx')
        shutil.unpack_archive(tar, source)
        configure = ['cmake', '-S', str(source / 'ofx'), '-B', str(build), f'-DFCD_BUILD_ID={build_id}',
                     '-DFCD_BUILD_MOCK_HOST=OFF', *args.cmake_arg]
        if system == 'Windows':
            configure += ['-G', 'Visual Studio 17 2022', '-A', 'x64']
            if args.cuda_toolset:
                configure += ['-T', f'cuda={args.cuda_toolset}']
        else:
            configure += ['-DCMAKE_BUILD_TYPE=Release']
        if system == 'Darwin':
            configure += ['-DCMAKE_OSX_ARCHITECTURES=arm64']
        run(*configure)
        run('cmake', '--build', str(build), '--config', 'Release', '--parallel')
        cache = (build / 'CMakeCache.txt').read_text()
        versions = {}
        for f in (build / 'CMakeFiles').glob('*/CMake*Compiler.cmake'):
            versions.update(re.findall(r'set\((CMAKE_\w+_COMPILER_VERSION) "([^"]+)"\)', f.read_text()))
        bundle = build / 'FabiocolorDeflicker.ofx.bundle'
        binary = bundle / 'Contents' / arch / 'FabiocolorDeflicker.ofx'
        if build_id.encode() not in binary.read_bytes():
            sys.exit(f'build ID {build_id} not found in {binary}')
        files = {p.relative_to(bundle).as_posix(): sha256(p) for p in sorted(bundle.rglob('*')) if p.is_file()}
        with zipfile.ZipFile(tmp / 'bundle.zip', 'w', zipfile.ZIP_DEFLATED) as z:
            for p in sorted(bundle.rglob('*')):
                if p.is_file():
                    z.write(p, Path(bundle.name) / p.relative_to(bundle))
        with archive.open('xb') as target, (tmp / 'bundle.zip').open('rb') as src:
            shutil.copyfileobj(src, target)

    manifest = {'product': 'Fabiocolor Deflicker', 'version': args.version, 'platform': name, 'commit': commit,
                'build_id': build_id, 'created_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                'os': platform.platform(), 'generator': re.search(r'CMAKE_GENERATOR:INTERNAL=(.*)', cache).group(1),
                'compilers': versions, 'binary_sha256': files[f'Contents/{arch}/FabiocolorDeflicker.ofx'],
                'bundle_files': files, 'zip': archive.name, 'zip_sha256': sha256(archive)}
    with manifest_path.open('x') as f:
        f.write(json.dumps(manifest, indent=2) + '\n')
    print(f'{manifest["zip_sha256"]}  {archive.name}')


if __name__ == '__main__':
    main()
