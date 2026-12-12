"""Create an offline control plugman configuration from the existing one."""
import argparse
import json
from pathlib import Path
import tempfile


def prepare(source: Path, bundle: Path, destination: Path, *, host_library: Path = None,
            runtime_dir: Path = None):
    config = json.loads(source.read_text())
    if config.get('ros_node_name') != 'control':
        raise ValueError('expected the stock /control plugman')
    plugins = config['plugins']
    names = [plugin['name'] for plugin in plugins]
    if names.count('wbc_ctrl_plugin') != 1 or '_walk_policy' in names:
        raise ValueError('expected one original wbc_ctrl_plugin and no walk plugin')
    if destination.exists():
        raise FileExistsError(destination)
    libdir = Path(config['lib_path'])
    if not libdir.is_absolute():
        raise ValueError('control lib_path must be absolute')
    worker = json.loads((bundle / 'config/walk_pm.json').read_text())['plugins'][0]
    # Resolve links at the target mount points; never write into the SDK.
    policy_dir = bundle.resolve() / 'lib'
    host_library = host_library or policy_dir / 'lib_walk_policy.so'
    runtime_dir = runtime_dir or policy_dir
    destination = destination.absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / 'control'
        libs = root / 'lib'
        libs.mkdir(parents=True)
        for name in names:
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError(f'invalid plugin name: {name}')
            so = f'lib{name}.so'
            (libs / so).symlink_to(libdir / so)
        (libs / 'lib_walk_policy.so').symlink_to(host_library)
        (libs / 'libonnxruntime.so.1').symlink_to(runtime_dir / 'libonnxruntime.so.1')
        worker['biz_config'] = {'role': 'handoff', 'routing': 'm1_control'}
        plugins.insert(0, worker)
        config['lib_path'] = str(destination / 'lib')
        (root / 'control_pm.json').write_text(json.dumps(config, indent=2) + '\n')
        root.rename(destination)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'bundle', 'destination'):
        parser.add_argument(name, type=Path)
    parser.add_argument('--host-library', type=Path)
    parser.add_argument('--runtime-dir', type=Path)
    prepare(**vars(parser.parse_args()))
