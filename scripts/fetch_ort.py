#!/usr/bin/env python3
"""Prepare the pinned Microsoft ONNX Runtime CPU SDK for Linux."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile

VERSION = '1.26.0'
PACKAGE = f'microsoft.ml.onnxruntime.{VERSION}.nupkg'
URL = f'https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/{VERSION}/{PACKAGE}'
SHA256 = '50cc3772668f04b8373ad65a36793f94699bc4e818f6e691fc68f1578c38ce42'


def verify(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            digest.update(block)
    if digest.hexdigest() != SHA256:
        raise ValueError(f'ONNX Runtime archive checksum mismatch: {path}')


def fetch(cache, root, arch, archive=None):
    cache.mkdir(parents=True, exist_ok=True)
    root.parent.mkdir(parents=True, exist_ok=True)
    if root.exists() or root.is_symlink():
        raise ValueError(f'{root} already exists; reuse it or choose a new --output directory')
    package = archive if archive else cache / PACKAGE
    if not archive and not package.exists():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            download = Path(tmp) / PACKAGE
            with urlopen(URL, timeout=60) as response, download.open('wb') as stream:
                shutil.copyfileobj(response, stream)
            verify(download)
            os.replace(download, package)
    else:
        verify(package)

    with tempfile.TemporaryDirectory(dir=root.parent) as tmp, ZipFile(package) as z:
        stage = Path(tmp) / 'sdk'
        headers = 'build/native/include/'
        for name in z.namelist():
            if name.startswith(headers) and Path(name).suffix == '.h':
                header = Path(name).relative_to(headers)
                if '..' in header.parts:
                    raise ValueError(f'invalid SDK member: {name}')
                dst = stage / 'include' / header
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.write_bytes(z.read(name))
        if not (stage / 'include/onnxruntime_cxx_api.h').is_file():
            raise ValueError('ONNX Runtime C++ header is missing')
        lib = stage / 'lib'
        lib.mkdir()
        with z.open(f'runtimes/linux-{arch}/native/libonnxruntime.so') as src:
            with (lib / 'libonnxruntime.so.1').open('wb') as dst:
                shutil.copyfileobj(src, dst)
        (lib / 'libonnxruntime.so').symlink_to('libonnxruntime.so.1')
        for name in ('LICENSE', 'ThirdPartyNotices.txt'):
            (stage / name).write_bytes(z.read(name))
        os.rename(stage, root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('arch', choices=('x64', 'arm64'))
    parser.add_argument('--archive', type=Path, help='Use a previously downloaded Microsoft .nupkg')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    cache = Path('.local/ort-sdk')
    target = args.output or cache / args.arch
    try:
        fetch(cache, target, args.arch, args.archive)
    except (OSError, KeyError, ValueError, BadZipFile) as error:
        parser.exit(2, f'ONNX Runtime setup failed: {error}\n')
    print(target.resolve())


if __name__ == '__main__':
    main()
