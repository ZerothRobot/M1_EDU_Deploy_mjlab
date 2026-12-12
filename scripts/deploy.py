#!/usr/bin/env python3
"""Package, verify and upload the standalone walking policy."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shlex
import shutil
import struct
import subprocess
import tarfile
import tempfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1]
CONFIG = 'policy.json'
PAIR = 'policy.manifest.json'


def sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text())


def write_json(path: Path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def check_elf(path: Path, processor: str, build: str | None = None, source_fingerprint: str | None = None):
    data = path.read_bytes()
    machine = {'aarch64': 183, 'arm64': 183, 'x86_64': 62, 'amd64': 62}.get(processor.lower())
    if machine is None or len(data) < 64 or data[:6] != b'\x7fELF\x02\x01' or struct.unpack_from('<H', data, 18)[0] != machine:
        raise ValueError(f'incorrect ELF architecture for {processor}: {path}')
    if build and build.encode() + b'\0' not in data:
        raise ValueError(f'plugin does not contain expected build {build}')
    if source_fingerprint and source_fingerprint.encode() + b'\0' not in data:
        raise ValueError(f'binary does not match current source fingerprint: {path}')


LIB = 'lib/libm1_policy.so'
ORT = 'lib/libonnxruntime.so.1'
FILES = {LIB, ORT, 'model/policy.onnx', f'model/{CONFIG}', f'model/{PAIR}',
         'onnxruntime.LICENSE', 'walk-build.json', 'include/m1_policy.h'}
LEGACY_DOCS = {'README.md'}
HOST_ENTRY = '/userdata/M1_Deploy_Host/bin/m1-edu-walk'
POLICY_DIR = Path('/userdata/M1_EDU_WALK_POLICY')
BUNDLE_FORMAT = 'm1-policy-no-readme-v1'
HOST_SAFETY_MODE = 'fall-disable-latch-v2'


def validate_export(policy_path, inputs, actions):
    config = read_json(policy_path)
    origin = policy_path.parent
    model = origin / 'policy.onnx'
    checkpoint = config['checkpoint_sha256']
    if (not re.fullmatch('[0-9a-f]{64}', checkpoint) or config['onnx_model_path'] != model.name
            or config['onnx_model_sha256'] != sha(model) or config['inference_backend'] != 'cpu'
            or (config['obs_dim'], config['action_dim'], config['policy_dt'], config['qdes_substeps']) != (63, 18, .02, 2)):
        raise ValueError('incompatible walking model or model checksum mismatch')
    evidence = read_json(origin / 'export-verification.json')
    if (evidence['schema_version'] != 1 or evidence['checkpoint_sha256'] != checkpoint
            or evidence['onnx_sha256'] != config['onnx_model_sha256']
            or evidence['policy_config_sha256'] != sha(policy_path)
            or evidence['equivalence_samples'] < 1 or not 0 <= evidence['float_max_abs_error'] < 1e-4):
        raise ValueError('checkpoint, profile or ONNX export evidence mismatch')
    expected_inputs, expected_actions = evidence['validation_inputs_sha256'], evidence['validation_actions_sha256']
    actions = actions or origin / 'float_reference.f32'
    inputs = inputs or origin / 'validation_inputs.f32'
    if (sha(inputs) != expected_inputs or sha(actions) != expected_actions or inputs.stat().st_size == 0
            or inputs.stat().st_size % (63 * 4) or inputs.stat().st_size * 18 != actions.stat().st_size * 63):
        raise ValueError('invalid paired validation vectors')
    return config, model


def verify_walk(stage):
    sums = {}
    for line in (stage / 'SHA256SUMS').read_text().splitlines():
        digest, name = line.split('  ', 1)
        if name in sums or name not in FILES | LEGACY_DOCS:
            raise ValueError('unexpected or duplicate file in walk package manifest')
        sums[name] = digest
    if not FILES <= sums.keys():
        raise ValueError('incomplete walk package')
    actual = {p.relative_to(stage).as_posix() for p in stage.rglob('*') if p.is_file() or p.is_symlink()}
    if actual != sums.keys() | {'SHA256SUMS'} or any(p.is_symlink() for p in stage.rglob('*')):
        raise ValueError('unexpected walk package contents')
    for name, digest in sums.items():
        if sha(stage / name) != digest:
            raise ValueError(f'walk package checksum mismatch: {name}')
    info = read_json(stage / 'walk-build.json')
    cfg = read_json(stage / 'model' / CONFIG)
    pair = read_json(stage / 'model' / PAIR)
    check_elf(stage / LIB, info['processor'], info['build'], info['source_fingerprint'])
    check_elf(stage / ORT, info['processor'])
    if (pair['schema_version'] != 1
            or pair['source_fingerprint'] != info['source_fingerprint']
            or pair['build'] != cfg['required_build'] or pair['build'] != info['build']
            or cfg['onnx_model_path'] != 'policy.onnx' or not re.fullmatch('[0-9a-f]{64}', cfg['checkpoint_sha256'])
            or pair['checkpoint_sha256'] != cfg['checkpoint_sha256']
            or pair['policy_config_sha256'] != sums[f'model/{CONFIG}']
            or pair['onnx_model_sha256'] != cfg['onnx_model_sha256']
            or pair['onnx_model_sha256'] != sums['model/policy.onnx']):
        raise ValueError('inconsistent plugin, checkpoint or model manifest')
    return {'build': info['build'], 'policy_source': cfg['policy_source'], 'checkpoint_sha256': pair['checkpoint_sha256'],
            'onnx_sha256': pair['onnx_model_sha256'], 'plugin_sha256': sums[LIB], 'hardware_verified': False}


def package_walk(build, policy_path, output, inputs=None, actions=None):
    info = read_json(build / 'walk-build.json')
    config, model = validate_export(policy_path, inputs, actions)
    archive = Path(str(output) + '.tar.gz')
    if output.exists() or archive.exists():
        raise FileExistsError('choose a new package and archive name')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        root = Path(tmp) / 'bundle'
        (root / 'model').mkdir(parents=True)
        config['required_build'] = info['build']
        write_json(root / 'model' / CONFIG, config)
        write_json(root / 'model' / PAIR, {
            'schema_version': 1, 'build': info['build'], 'source_fingerprint': info['source_fingerprint'],
            'policy_config_sha256': sha(root / 'model' / CONFIG), 'onnx_model_sha256': config['onnx_model_sha256'],
            'checkpoint_sha256': config['checkpoint_sha256']})
        for src, name in [(build / 'libm1_policy.so', LIB), (build / 'libonnxruntime.so.1', ORT),
                          (build / 'onnxruntime.LICENSE', 'onnxruntime.LICENSE'), (model, 'model/policy.onnx'),
                          (SOURCE / 'include/m1_policy.h', 'include/m1_policy.h'),
                          (build / 'walk-build.json', 'walk-build.json')]:
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, target)
        (root / 'SHA256SUMS').write_text(''.join(f'{sha(root/name)}  {name}\n' for name in sorted(FILES)))
        result = verify_walk(root)
        packed = Path(tmp) / 'bundle.tar.gz'
        with tarfile.open(packed, 'w:gz') as stream:
            stream.add(root, arcname=output.name)
        root.rename(output)
        packed.rename(archive)
    return dict(result, directory=str(output), archive=str(archive))

# The staging and destination directories are on the same filesystem.
REMOTE_INSTALL = r"""
set -eu
stage=$1
dest=$3
exec 9>"$(dirname "$dest")/.$(basename "$dest").lock"
flock -n 9 || { echo 'Another policy update is in progress.' >&2; exit 1; }
(
    cd "$stage" &&
    printf '%s  SHA256SUMS\n' "$2" | sha256sum --check --status - &&
    sha256sum --check --strict --quiet SHA256SUMS
) || { echo 'Uploaded policy failed checksum verification.' >&2; exit 1; }
if grep -qF " $dest/" /proc/[0-9]*/maps 2>/dev/null; then
    echo 'Stop the current walking process before replacing its policy.' >&2
    exit 1
fi
if [ -L "$dest" ] || { [ -e "$dest" ] && [ ! -d "$dest" ]; }; then
    echo "Not a regular directory: $dest" >&2
    exit 1
fi
if [ -d "$dest" ]; then
    backup=$(mktemp -d "$dest.before.XXXXXX")/previous
    mv -T -- "$dest" "$backup"
    if ! mv -T -- "$stage" "$dest"; then
        mv -T -- "$backup" "$dest" || echo "Restore the previous package from $backup" >&2
        exit 1
    fi
    printf 'Previous package: %s\n' "$backup"
else
    mv -T -- "$stage" "$dest"
fi
printf 'Installed: %s\n' "$dest"
"""


def upload_walk(package: Path, robot: str):
    if not re.fullmatch(r'(?:[A-Za-z_][A-Za-z0-9_.-]*@)?[A-Za-z0-9][A-Za-z0-9.-]*', robot):
        raise ValueError('use an SSH destination such as root@<IPv4 address or hostname>')
    package = package.resolve()
    result = verify_walk(package)
    if read_json(package / 'walk-build.json')['processor'].lower() not in {'arm64', 'aarch64'}:
        raise ValueError('M1_EDU requires an ARM64 package')
    manifest = sha(package / 'SHA256SUMS')
    ssh = ['ssh', robot]
    has_legacy_docs = (package / 'README.md').is_file()
    preflight = (
        f"test -x {HOST_ENTRY} || "
        "{ echo 'Install the walking host in /userdata/M1_Deploy_Host first.' >&2; exit 1; }; "
        f"{HOST_ENTRY} host-safety-mode 2>/dev/null | grep -Fxq {HOST_SAFETY_MODE} || "
        "{ echo 'Install the current userdata-host-pack.tar.gz with fall-disable before uploading a policy.' >&2; exit 1; }; "
        f"{HOST_ENTRY} policy-dir 2>/dev/null | grep -Fxq {shlex.quote(str(POLICY_DIR))} || "
        "{ echo 'Install the current userdata-host-pack.tar.gz for the dedicated policy directory.' >&2; exit 1; }; "
    )
    if not has_legacy_docs:
        preflight += (
            f"{HOST_ENTRY} bundle-format 2>/dev/null | grep -Fxq {BUNDLE_FORMAT} || "
            "{ echo 'Update the walking host before uploading a package without README.md.' >&2; exit 1; }; "
        )
    stage_prefix = str(POLICY_DIR.with_name(f'.{POLICY_DIR.name}.'))
    stage = subprocess.run(
        ssh + [preflight + 'mktemp -d ' + shlex.quote(stage_prefix + 'XXXXXX')],
        text=True, stdout=subprocess.PIPE, check=True).stdout.strip()
    if not re.fullmatch(re.escape(stage_prefix) + r'[A-Za-z0-9]{6}', stage):
        raise ValueError('unexpected staging path returned by robot')
    files = FILES | (LEGACY_DOCS if has_legacy_docs else set())
    entries = sorted({name.partition('/')[0] for name in files} | {'SHA256SUMS'})
    try:
        subprocess.run(['scp', '-O', '-r', *(str(package / name) for name in entries), f'{robot}:{stage}/'],
                       check=True)
        subprocess.run(ssh + ['bash -s -- ' + shlex.join((stage, manifest, str(POLICY_DIR)))],
                       input=REMOTE_INSTALL, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f'upload failed (exit {exc.returncode}); check robot output and staging path {stage}') from exc
    return dict(result, robot=robot, directory=str(POLICY_DIR))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    package = commands.add_parser('package')
    for option in ('build-dir', 'policy-config', 'output', 'validation-inputs', 'validation-reference'):
        package.add_argument('--' + option, type=Path, required=not option.startswith('validation-'))
    check = commands.add_parser('verify')
    check.add_argument('package_dir', type=Path)
    upload = commands.add_parser('upload', help='install an ARM64 package over SSH')
    upload.add_argument('package_dir', type=Path)
    upload.add_argument('--robot', required=True, help='SSH destination (user@hostname or user@IPv4)')
    args = parser.parse_args()
    try:
        if args.command == 'verify':
            result = verify_walk(args.package_dir)
        elif args.command == 'upload':
            result = upload_walk(args.package_dir, args.robot)
        else:
            result = package_walk(args.build_dir, args.policy_config, args.output,
                                  args.validation_inputs, args.validation_reference)
    except (ValueError, OSError, KeyError, subprocess.CalledProcessError) as exc:
        parser.exit(1, str(exc) + '\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
