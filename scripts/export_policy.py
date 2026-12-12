#!/usr/bin/env python3
"""Export the supported 63→512→256→128→18 ELU actor without a training environment."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile

import numpy as np

SHOULDERS = (12, 15)
LEG_JOINTS = ('hip_yaw', 'hip_roll', 'hip_pitch', 'knee_pitch', 'ankle_pitch', 'ankle_roll')
ARM_JOINTS = ('shoulder_pitch', 'shoulder_roll', 'elbow_roll')
JOINTS = tuple(f'{side}_{part}_{joint}_joint'
               for part, joints in (('leg', LEG_JOINTS), ('arm', ARM_JOINTS))
               for side in ('left', 'right') for joint in joints)
# The standard robot XML before and after the root model-label rename.
STANDARD_XML = {
    'cbb5ef0a97975d1dac56d4ab72d6e19a9e6408bc2e238562475d02132efe1acb',
    'daa9e87215602a75c2a1d92e3ad7c074a87b91c6991825e6402e5c74eace800b',
}


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(65536), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_actor(path):
    import torch
    from torch import nn

    blob = torch.load(path, map_location='cpu', weights_only=True)
    state = blob['actor_state_dict']
    sizes = (63, 512, 256, 128, 18)
    expected_layers = {f'mlp.{i}.{part}' for i in (0, 2, 4, 6) for part in ('weight', 'bias')}
    if {key for key in state if key.startswith('mlp.')} != expected_layers:
        raise ValueError('unsupported actor layers')
    marker = 'distribution.mean_transform.shoulder_mask'
    bounded = marker in state
    if bounded:
        expected = torch.zeros(18, dtype=torch.bool)
        expected[list(SHOULDERS)] = True
        if not torch.equal(state[marker].bool(), expected):
            raise ValueError('unsupported shoulder mask')
    transforms = [key for key in state if key.startswith('distribution.mean_transform.')]
    if any(key != marker for key in transforms):
        raise ValueError('unsupported actor mean transform')

    linear = []
    for i, (n_in, n_out) in enumerate(zip(sizes, sizes[1:])):
        weight, bias = state[f'mlp.{2*i}.weight'], state[f'mlp.{2*i}.bias']
        if tuple(weight.shape) != (n_out, n_in) or tuple(bias.shape) != (n_out,):
            raise ValueError('unsupported actor: expected 63/512/256/128/18 ELU MLP')
        if not torch.isfinite(weight).all() or not torch.isfinite(bias).all():
            raise ValueError('nonfinite actor weights')
        dense = nn.Linear(n_in, n_out)
        with torch.no_grad():
            dense.weight.copy_(weight); dense.bias.copy_(bias)
        linear.append(dense)
        if i < 3:
            linear.append(nn.ELU())
    mean = state['obs_normalizer._mean'].float().reshape(-1).numpy()
    std = state['obs_normalizer._std'].float().reshape(-1).numpy()
    if mean.shape != (63,) or std.shape != (63,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std < 0).any():
        raise ValueError('invalid checkpoint normalizer')

    class Core(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Sequential(*linear)

        def forward(self, value):
            y = self.layers(value)
            if not bounded:
                return y
            return torch.cat((y[:, :12], (2/math.pi)*torch.atan(y[:, 12:13]), y[:, 13:15],
                              (2/math.pi)*torch.atan(y[:, 15:16]), y[:, 16:]), dim=1)

    infos = blob.get('infos') or {}
    # The three training projects use the same actor contract with different key prefixes.
    fields = ('schema_version', 'action_config', 'action_feedback', 'action_feedback_mask',
              'command_limits', 'policy_version', 'robot_plant')
    prefixes = [prefix for prefix in ('microban_', 'm1_', 'm1_edu_')
                if any(prefix + key in infos for key in fields)]
    if len(prefixes) != 1:
        raise ValueError('missing or ambiguous checkpoint deployment metadata')
    prefix = prefixes[0]
    metadata = {key: infos[prefix + key] for key in fields if prefix + key in infos}
    if 'schema_version' in metadata and (type(metadata['schema_version']) is not int or metadata['schema_version'] != 1):
        raise ValueError('unsupported checkpoint metadata schema')
    return Core().eval(), nn.Sequential(*linear).eval(), bounded, mean, std, metadata


def training_profile(path, infos):
    """Read only required fields from the standard training snapshot."""
    import yaml

    class TrainingLoader(yaml.SafeLoader):
        pass

    TrainingLoader.add_constructor('tag:yaml.org,2002:python/tuple',
                                   yaml.SafeLoader.construct_yaml_seq)
    plant = infos.get('robot_plant')
    if (infos.get('schema_version') != 1 or infos.get('policy_version') != 'v343'
            or not isinstance(plant, dict) or plant.get('variant') != 'standard'
            or plant.get('model_xml_sha256') not in STANDARD_XML):
        raise ValueError('unsupported robot plant or training contract; use a matched --profile')

    def mapping(node):
        if not isinstance(node, yaml.MappingNode) or node.tag != 'tag:yaml.org,2002:map':
            raise ValueError('expected a mapping in training configuration')
        entries = {}
        for key, value in node.value:
            if key.tag != 'tag:yaml.org,2002:str' or key.value in entries:
                raise ValueError('invalid or duplicate training configuration key')
            entries[key.value] = value
        return entries

    def number(value):
        return type(value) in (int, float) and math.isfinite(value)

    try:
        root = yaml.compose(path.read_text(), Loader=yaml.SafeLoader)

        def node(dotted):
            selected = root
            for part in dotted.split('.'):
                selected = mapping(selected)[part]
            return selected

        def read(dotted):
            return yaml.load(yaml.serialize(node(dotted)), Loader=TrainingLoader)

        obs = 'observations.actor'
        terms = mapping(node(f'{obs}.terms'))
        if (tuple(terms) != ('base_ang_vel', 'projected_gravity', 'joint_pos',
                             'joint_vel', 'actions', 'command')
                or read(f'{obs}.concatenate_terms') is not True
                or read(f'{obs}.history_length') not in (None, 0)):
            raise ValueError('unsupported actor observation layout')
        for term in terms:
            clip = read(f'{obs}.terms.{term}.clip')
            scale = read(f'{obs}.terms.{term}.scale')
            if (clip != ([-9., 9.] if term == 'joint_vel' else None)
                    or scale not in (None, 1.0)
                    or read(f'{obs}.terms.{term}.history_length') != 0):
                raise ValueError(f'unsupported observation configuration: {term}')

        step = read('sim.mujoco.timestep')
        decimation = read('decimation')
        if not number(step) or type(decimation) is not int or not math.isclose(step * decimation, .02):
            raise ValueError('expected a 50 Hz policy')

        action = 'actions.joint_pos'
        if (tuple(mapping(node('actions'))) != ('joint_pos',)
                or read(f'{action}.entity_name') != 'robot'
                or read(f'{action}.actuator_names') != [r'^(?!head_).*_joint$']
                or read(f'{action}.clip') is not None
                or read(f'{action}.offset') != 0.
                or read(f'{action}.use_default_offset') is not True
                or read('scene.entities.robot.init_state.joint_pos') != {'.*': 0.}):
            raise ValueError('unsupported joint layout or training HOME')
        scales = read(f'{action}.scale')
        if not isinstance(scales, dict) or any(not isinstance(k, str) or not number(v) for k, v in scales.items()):
            raise ValueError('expected finite joint action scales')
        patterns = [(re.compile(k), v) for k, v in scales.items()]
        action_scale = []
        for joint in JOINTS:
            values = [value for pattern, value in patterns if pattern.fullmatch(joint)]
            if len(values) != 1:
                raise ValueError(f'expected one action scale for {joint}')
            action_scale.append(values[0])

        limits = {}
        for command, axis in (('lin_vel_x', 'vx'), ('lin_vel_y', 'vy'), ('ang_vel_z', 'wz')):
            bounds = read(f'commands.twist.ranges.{command}')
            if (not isinstance(bounds, list) or len(bounds) != 2 or not all(map(number, bounds))
                    or bounds[1] < 0 or not math.isclose(bounds[0], -bounds[1])):
                raise ValueError(f'expected symmetric command range for {command}')
            limits[f'max_cmd_{axis}'] = bounds[1]
        saved_limits = infos.get('command_limits')
        if (not isinstance(saved_limits, dict) or limits.keys() != saved_limits.keys()
                or not all(number(saved_limits[k]) and math.isclose(limits[k], saved_limits[k])
                           for k in limits)):
            raise ValueError('command limits do not match checkpoint metadata')
    except (yaml.YAMLError, KeyError, re.error) as error:
        raise ValueError(f'invalid training configuration: {error}') from error

    # Simulator qpos=0 already represents this bent-knee pose in the robot XML.
    home_leg = [0., 0., -.3944, .7889, -.3944, 0.]
    return dict(limits, action_scale=action_scale, default_joint_pos=home_leg * 2 + [0.] * 6,
                obs_dim=63, action_dim=18, action_clip=4., shoulder_pitch_raw_limit=1.,
                policy_dt=.02, walk_cmd_threshold=0., cmd_filter_tau=0., stand_settle_s=.9,
                action_delay_steps=0, tilt_abort_rad=math.pi/4, blend_steps=250,
                imu_ang_vel_sign=[1, 1, 1], imu_ang_vel_tau=0., max_joint_delta_rad=.11,
                qdes_substeps=2, qdes_smooth_taps=1)


def paired_profile(profile, infos, mean, std, checkpoint):
    model_fields = (
        'action_scale', 'default_joint_pos', 'obs_dim', 'action_dim', 'action_clip',
        'shoulder_pitch_raw_limit', 'max_cmd_vx', 'max_cmd_vy', 'max_cmd_wz',
        'max_cmd_accel_vx', 'policy_dt', 'walk_cmd_threshold', 'cmd_filter_tau',
        'stand_settle_s', 'action_delay_steps', 'tilt_abort_rad', 'blend_steps',
        'imu_ang_vel_sign', 'imu_ang_vel_tau', 'max_joint_delta_rad', 'qdes_substeps',
        'qdes_smooth_taps',
    )
    cfg = {key: profile[key] for key in model_fields if key in profile}
    cfg.setdefault('max_cmd_accel_vx', .3)
    if not math.isfinite(cfg['max_cmd_accel_vx']) or cfg['max_cmd_accel_vx'] <= 0:
        raise ValueError('max_cmd_accel_vx must be positive and finite (m/s^2)')
    if 'tilt_abort_rad' in cfg:
        tilt_abort = cfg['tilt_abort_rad']
        if (type(tilt_abort) not in (int, float)
                or not 0 < tilt_abort <= float(np.finfo(np.float32).max)
                or np.float32(tilt_abort) == 0):
            raise ValueError('tilt_abort_rad must be a positive, finite float32 value (rad)')
    for key in ('action_scale', 'default_joint_pos'):
        values = np.asarray(cfg.get(key), dtype=np.float64)
        if values.shape != (18,) or not np.isfinite(values).all():
            raise ValueError(f'{key} must contain 18 training-matched finite values')
    if min(cfg['action_scale']) < 0 or not any(cfg['action_scale'][:12]):
        raise ValueError('nonnegative action scales with active leg joints required')
    if cfg.get('obs_dim') != 63 or cfg.get('action_dim') != 18 or cfg.get('policy_dt') != .02 or cfg.get('qdes_substeps') != 2:
        raise ValueError('require 63 observations, 18 actions, 50 Hz policy and 2 output substeps')
    feedback = infos.get('action_feedback', 'raw')
    if feedback not in ('raw', 'mean2'):
        raise ValueError('unsupported previous-action feedback')
    action = infos.get('action_config')
    required = ('shoulder_action_scale', 'shoulder_full_speed', 'shoulder_stop_rate')
    if not isinstance(action, dict) or any(k not in action for k in required):
        raise ValueError('checkpoint must supply shoulder action metadata; no inferred defaults')
    if any(not math.isfinite(action[k]) or action[k] < 0 for k in required):
        raise ValueError('invalid shoulder metadata')
    cfg['action_scale'] = list(cfg['action_scale'])
    if 'hip_yaw_action_scale' in action:
        scale = action['hip_yaw_action_scale']
        if not math.isfinite(scale) or scale < 0:
            raise ValueError('invalid hip yaw action scale')
        for index in (0, 6):
            cfg['action_scale'][index] = scale
    mask = infos.get('action_feedback_mask')
    if mask is None:
        mask = [k for k in range(18) if mean[42+k] == 0 and std[42+k] == 0]
    if (not isinstance(mask, list) or any(type(k) is not int or not 0 <= k < 18 for k in mask)
            or len(mask) != len(set(mask))):
        raise ValueError('invalid checkpoint action feedback mask')
    cfg['action_feedback_mask'] = mask
    for index in SHOULDERS:
        cfg['action_scale'][index] = action['shoulder_action_scale']
    limit = action.get("hip_phase_arm_deg", 0.)
    if type(limit) not in (int, float) or not 0 <= limit <= 15.:
        raise ValueError("invalid hip phase arm limit")
    cfg["hip_phase_arm_deg"] = limit
    cfg["shoulder_motion_gate"] = action.get("shoulder_motion_gate", False)
    if type(cfg["shoulder_motion_gate"]) is not bool:
        raise ValueError("shoulder_motion_gate must be boolean")
    cfg["shoulder_command_gate"] = action.get("shoulder_command_gate", False)
    if type(cfg["shoulder_command_gate"]) is not bool:
        raise ValueError("shoulder_command_gate must be boolean")
    cfg.update(shoulder_pitch_full_speed=action['shoulder_full_speed'], shoulder_stop_rate=action['shoulder_stop_rate'],
               action_feedback=feedback, obs_normalizer_mean=mean.tolist(), obs_normalizer_std=std.tolist(),
               obs_normalizer_eps=.01, inference_backend='cpu', onnx_model_path='policy.onnx', cpu_intra_op_threads=1,
               checkpoint_sha256=sha(checkpoint), policy_source=Path(checkpoint).name,
               policy_version=infos.get('policy_version', 'unmarked'))
    limits = infos.get('command_limits')
    if limits is not None:
        keys = ('max_cmd_vx', 'max_cmd_vy', 'max_cmd_wz')
        if (not isinstance(limits, dict) or set(limits) != set(keys)
                or any(type(limits[k]) not in (int, float) or not math.isfinite(limits[k]) or limits[k] < 0 for k in keys)
                or limits['max_cmd_vx'] == 0 or limits['max_cmd_wz'] == 0):
            raise ValueError('invalid checkpoint command limits')
        cfg.update(limits)
    return cfg


def export(args):
    import onnx
    from onnx.reference import ReferenceEvaluator
    import torch

    torch.set_num_threads(1)
    if args.output.exists():
        raise ValueError('output exists; select a new directory')
    core, dense, bounded, mean, std, infos = load_actor(args.checkpoint)
    source = args.profile or args.training_config
    profile = json.loads(source.read_text()) if args.profile else training_profile(source, infos)
    cfg = paired_profile(profile, infos, mean, std, args.checkpoint)
    values = None
    if args.observations:
        if not args.observations_space:
            raise ValueError('--observations-space is required with --observations')
        values = np.load(args.observations, allow_pickle=False).astype(np.float32)
        if values.ndim != 2 or values.shape[1] != 63 or len(values) < 1 or not np.isfinite(values).all():
            raise ValueError('observations must be finite float32 [N,63], N>=1')
        if args.observations_space == 'raw':
            values = (values - mean)/(std + .01)
        if not np.isfinite(values).all():
            raise ValueError('normalized observations are nonfinite')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix='.mini-export-') as temp:
        out = Path(temp)
        path = out/'policy.onnx'
        torch.onnx.export(core, torch.zeros(1, 63), str(path), opset_version=11,
                          input_names=['obs_normalized'], output_names=['actions'], dynamo=False)
        model = onnx.load(path); model.ir_version = 7
        onnx.helper.set_model_props(model, {'checkpoint_sha256': cfg['checkpoint_sha256'],
            'normalization': 'external (obs-mean)/(std+0.01)', 'bounded_shoulders': str(bounded)})
        onnx.checker.check_model(model); onnx.save(model, path)
        runtime = ReferenceEvaluator(model)
        probes = np.random.default_rng(args.seed).normal(size=(128, 63)).astype(np.float32)
        errors = []
        with torch.inference_mode():
            for row in probes:
                tensor = torch.from_numpy(row[None])
                original = dense(tensor)
                if bounded:
                    original[:, list(SHOULDERS)] = (2/math.pi)*torch.atan(original[:, list(SHOULDERS)])
                converted = core(tensor).numpy().reshape(1, 18)
                actual = runtime.run(None, {'obs_normalized': row.reshape(1, 63)})[0].reshape(1, 18)
                errors.append(float(max(abs(original.numpy()-converted).max(), abs(original.numpy()-actual).max())))
            validation = values.copy() if values is not None else probes.copy()
            expected = core(torch.from_numpy(validation)).numpy()
        if max(errors) >= 1e-4:
            raise ValueError(f'float export error {max(errors)} exceeds 1e-4')
        validation.astype('<f4').tofile(out/'validation_inputs.f32')
        expected.astype('<f4').tofile(out/'float_reference.f32')
        cfg['onnx_model_sha256'] = sha(path)
        write_json(out/'policy.json', cfg)
        write_json(out/'export-verification.json', {'schema_version': 1, 'checkpoint_sha256': cfg['checkpoint_sha256'],
            'policy_config_sha256': sha(out/'policy.json'),
            'profile_sha256': sha(source), 'profile_source_kind': 'json' if args.profile else 'training_yaml',
            'observations_sha256': sha(args.observations) if args.observations else None,
            'observations_space': args.observations_space, 'onnx_sha256': sha(path), 'bounded_shoulders': bounded,
            'float_max_abs_error': max(errors), 'equivalence_samples': len(probes), 'seed': args.seed,
            'validation_samples': len(validation),
            'validation_inputs_sha256': sha(out/'validation_inputs.f32'),
            'validation_actions_sha256': sha(out/'float_reference.f32')})
        os.rename(out, args.output)
    print(json.dumps({'output': str(args.output), 'checkpoint_sha256': cfg['checkpoint_sha256'], 'float_max_abs_error': max(errors)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    profile = parser.add_mutually_exclusive_group(required=True)
    profile.add_argument('--training-config', type=Path, help='params/env.yaml from the same standard M1_EDU training run')
    profile.add_argument('--profile', type=Path, help='Explicit deployment JSON matched to the checkpoint')
    parser.add_argument('--observations', type=Path, help='Optional representative trajectories: float32 [N,63] .npy')
    parser.add_argument('--observations-space', choices=('raw', 'normalized'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=276)
    args = parser.parse_args()
    try:
        export(args)
    except (ValueError, KeyError, OSError) as error:
        parser.exit(2, f'export failed: {error}\n')


if __name__ == '__main__':
    main()
