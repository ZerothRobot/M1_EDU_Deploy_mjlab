"""Runtime servo PID maintenance for the private walking host."""
from collections import deque
import json
import os
from pathlib import Path
import tempfile
import time

PENDING = Path('/run/m1-edu-walk-kp.pending')
BACKUP = Path('/run/m1-edu-walk-kp.json')
JOINTS = dict(zip((0, 1, 2, 4, 5, 6, *range(8, 20)), (
    'Left shoulder pitch', 'Left shoulder yaw', 'Left elbow',
    'Right shoulder pitch', 'Right shoulder yaw', 'Right elbow',
    'Left hip yaw', 'Left hip roll', 'Left hip pitch', 'Left knee', 'Left ankle pitch', 'Left ankle roll',
    'Right hip yaw', 'Right hip roll', 'Right hip pitch', 'Right knee', 'Right ankle pitch', 'Right ankle roll',
)))
FEEDBACK = '/ControlBipedMotionFeedback_topic'
BASELINE = '/ControlBaselineMotionActive_topic'
PID_WRITE = '/ControlPidControl_topic'
PID_QUERY = '/ControlGetPid_topic'
PID_SAVE = '/ControlSaveMotor_topic'
PID_TOPICS = ('/HardwareMotorP_topic', '/HardwareMotorI_topic', '/HardwareMotorD_topic')
GAINS = ('Kp', 'Ki', 'Kd')


def _require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def _save(path, original):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump({'originals': original}, stream)
            stream.flush()
            os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def _validate(joint, values):
    _require(type(joint) is int and joint in JOINTS, 'Use a hardware ID for one of the 18 walking joints.')
    _require(all(type(v) is int and 0 <= v < 255 for v in values), 'PID gains must be integers from 0 to 254. 255 means invalid.')


def _snapshot(values, joints):
    _require(set(values) == set(joints), 'Incomplete PID readback or backup.')
    result = {joint: tuple(values[joint]) for joint in joints}
    for joint, gains in result.items():
        _require(len(gains) == 3, f'Incomplete P/I/D for joint {joint}.')
        _validate(joint, gains)
    return result


def _read(io, joints):
    return _snapshot(io.read_many(joints), joints)


def _verify(io, expected):
    matches = 0
    for _ in range(4):
        io.disarmed()
        actual = _read(io, expected)
        matches = matches + 1 if actual == expected else 0
        if matches == 2:
            io.disarmed()
            return
    differences = ', '.join(str(j) for j in expected if expected[j] != actual[j])
    raise RuntimeError('PID readback mismatch at joint IDs: ' + differences if differences
                       else 'PID readback did not match twice in a row.')


def _write_verified(io, values, expected):
    io.disarmed()
    if values:
        io.write_many(values)
    _verify(io, expected)


def _restore(io, original):
    io.disarmed()
    current = _read(io, original)
    changes = {j: values for j, values in original.items() if current[j] != values}
    _write_verified(io, changes, original)


def _result(values, *, single=None):
    if single is None:
        return {'pids': values}
    return {'joint': single, 'pid': values[single]}


def adjust(io, operation, joint=None, value=None, *, before=None, pending=PENDING, backup=BACKUP):
    if joint is not None:
        _validate(joint, ())
    joints = tuple(JOINTS) if joint is None else (joint,)
    if operation == 'read':
        return _result(_read(io, joints), single=joint)
    if operation == 'set':
        # Retain the old `kp set ID VALUE` entry.
        patch = value if isinstance(value, tuple) else (value, None, None)
        _require(len(patch) == 3 and value is not None, 'Provide a P/I/D change.')
        _validate(joints[0], (v for v in patch if v is not None))
        _require(not backup.exists() and not pending.exists(), 'Restore the previous PID change before starting another.')
        io.disarmed()
        pending.touch(exist_ok=False)
        try:
            io.disarmed()
            original = _read(io, joints)
            shown = before if joint is None or before is None else {joint: before}
            _require(shown is None or original == shown, 'PID changed since the preview. Read it again before applying.')
            expected = {j: tuple(old if new is None else new for old, new in zip(original[j], patch)) for j in joints}
            changes = {j: gains for j, gains in expected.items() if gains != original[j]}
            if changes:
                _save(backup, original)
        except Exception:
            pending.unlink()
            raise
        if not changes:
            pending.unlink()
            return {**_result(original, single=joint), 'changed': False}
        try:
            _write_verified(io, changes, expected)
        except Exception as error:
            try:
                _restore(io, original)
            except Exception as rollback_error:
                raise RuntimeError(
                    f'{error} Rollback not verified. Walking remains locked. '
                    f'Disable the robot and select Restore. Details: {rollback_error}'
                ) from error
            backup.unlink()
            pending.unlink()
            raise RuntimeError(f'{error} Original PID restored and verified.') from error
        pending.unlink()
        result = {**_result(expected, single=joint), 'changed': True, 'changed_count': len(changes)}
        if joint is not None:
            result['previous'] = original[joint]
        return result

    _require(operation == 'restore', 'Unknown PID operation.')
    _require(backup.exists() or pending.exists(), 'There is no PID change to restore.')
    io.disarmed()
    if not backup.exists():
        # The snapshot is saved atomically before the first write.
        pending.unlink()
        return {'changed': False}
    pending.touch(exist_ok=True)
    record = json.loads(backup.read_text())
    # Accept snapshots from the old one-joint menu after a host upgrade.
    if 'originals' in record:
        original = {int(j): gains for j, gains in record['originals'].items()}
    else:
        original = {record['joint']: record['original']}
    _require(original, 'Empty PID backup. Walking remains locked.')
    original = _snapshot(original, original)
    _restore(io, original)
    backup.unlink()
    pending.unlink()
    return {**_result(original, single=next(iter(original)) if len(original) == 1 else None),
            'restored': True, 'restored_count': len(original)}


class RosJointPid:
    def __init__(self, ros, node):
        from control.msg import PidControl
        from plan.msg import BipedMotionCmd
        from rclpy.qos import DurabilityPolicy, QoSProfile, qos_profile_sensor_data
        from std_msgs.msg import Bool, UInt8, UInt8MultiArray

        self.ros, self.node = ros, node
        self.message, self.query_message = PidControl, UInt8
        self.feedback = deque(maxlen=3)
        self.baseline = False
        self.frames = None
        self.writer = self.save = None
        self.query = node.create_publisher(UInt8, PID_QUERY, 1)
        self.subs = [
            node.create_subscription(BipedMotionCmd, FEEDBACK,
                                     lambda m: self.feedback.append((time.monotonic(), m.control_mode)),
                                     qos_profile_sensor_data),
            node.create_subscription(Bool, BASELINE, lambda m: setattr(self, 'baseline', m.data),
                                     QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)),
        ]
        self.subs.extend(node.create_subscription(UInt8MultiArray, topic,
                                                  lambda m, t=topic: self._receive(t, m.data), 1)
                         for topic in PID_TOPICS)

    def _receive(self, topic, data):
        if self.frames is not None:
            self.frames.setdefault(topic, tuple(data))

    def _wait(self, ready, reason, seconds=4.0):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self.ros.spin_once(self.node, timeout_sec=0.05)
            if ready():
                return
        raise RuntimeError(reason)

    def _publisher(self, topic, name):
        return [p.node_name for p in self.node.get_publishers_info_by_topic(topic)] == [name]

    def _hardware_subscriber(self, topic, publisher):
        return (publisher.get_subscription_count() > 0
                and [s.node_name for s in self.node.get_subscriptions_info_by_topic(topic)] == ['hardware'])

    def _disarmed_now(self):
        now = time.monotonic()
        return (self.baseline and len(self.feedback) == 3 and now - self.feedback[-1][0] <= .45
                and all(mode == 0 and now - stamp <= 1 for stamp, mode in self.feedback)
                and self._publisher(FEEDBACK, 'control') and self._publisher(BASELINE, 'control'))

    def disarmed(self):
        self._wait(self._disarmed_now, 'The robot must be disabled and baseline control must own motion.')

    def _settle(self, seconds, *, guard=False):
        deadline = time.monotonic() + seconds
        while (remaining := deadline - time.monotonic()) > 0:
            self.ros.spin_once(self.node, timeout_sec=min(remaining, .02))
            if guard:
                _require(self._disarmed_now(), 'The robot is no longer disabled or baseline control lost ownership.')

    def read_many(self, joints):
        self._wait(lambda: self._hardware_subscriber(PID_QUERY, self.query)
                   and all(self._publisher(t, 'hardware') for t in PID_TOPICS),
                   'Hardware PID query or feedback endpoints are unavailable.')
        _require(self._publisher(PID_QUERY, self.node.get_name()), 'Close the other PID query client first.')
        self._settle(.05)  # Ignore queued replies between requests. The protocol has no request ID.
        self.frames = {}
        try:
            self.query.publish(self.query_message(data=1))  # Read the runtime group, not a joint ID.
            self._wait(lambda: len(self.frames) == len(PID_TOPICS), 'Timed out waiting for complete P/I/D feedback.')
            _require(self._publisher(PID_QUERY, self.node.get_name()), 'Discarded PID feedback because another client queried.')
            lengths = {len(frame) for frame in self.frames.values()}
            _require(lengths in ({20}, {22}), 'Inconsistent or unsupported PID feedback length.')
            values = {joint: tuple(self.frames[t][joint] for t in PID_TOPICS) for joint in joints}
            missing = [f'{JOINTS[j]} ({j})' for j, gains in values.items() if 255 in gains]
            _require(not missing, 'Invalid PID feedback for ' + ', '.join(missing))
            return values
        finally:
            self.frames = None

    def write_many(self, values):
        if self.writer is None:
            self.writer = self.node.create_publisher(self.message, PID_WRITE, 1)
            self.save = self.node.create_publisher(self.query_message, PID_SAVE, 1)
        self._wait(lambda: self._hardware_subscriber(PID_WRITE, self.writer)
                   and self._hardware_subscriber(PID_SAVE, self.save), 'Hardware PID write or save mode endpoints are unavailable.')
        self.disarmed()
        self.save.publish(self.query_message(data=2))  # Unlock.
        self._settle(.1, guard=True)
        self.save.publish(self.query_message(data=1))  # Disable persistence before changing gains.
        self._settle(.1, guard=True)
        for i, (joint, (kp, ki, kd)) in enumerate(values.items()):
            if i:
                self._settle(.05, guard=True)
            self.writer.publish(self.message(index=joint, kp=kp, ki=ki, kd=kd))
        self._settle(.3, guard=True)


def run(operation, joint=None, value=None, *, before=None):
    import rclpy
    rclpy.init(args=[])
    try:
        node = rclpy.create_node('m1_walk_joint_kp')
        try:
            return adjust(RosJointPid(rclpy, node), operation, joint, value, before=before)
        finally:
            node.destroy_node()
    finally:
        rclpy.try_shutdown()


def menu(command, *, read_only=False, ask=input, show=print):
    def gains(values):
        return '  '.join(f'{name}={value}' for name, value in zip(GAINS, values))

    def table(values, changes=None):
        for joint, current in values.items():
            line = f'{JOINTS[joint]:22}  ID {joint:2}  {gains(current)}'
            show(line if changes is None else line + '  ->  ' + gains(changes[joint]))

    def edit(joint=None):
        result = command('read', joint)
        before = result['pids'] if joint is None else {joint: result['pid']}
        if joint is not None:
            table(before)
        show('Enter new gains. Leave any field blank to keep its current value.')
        fields = [ask(f'{name} > ').strip() for name in GAINS]
        patch = tuple(int(field) if field else None for field in fields)
        _validate(next(iter(before)), (v for v in patch if v is not None))
        proposed = {j: tuple(old if new is None else new for old, new in zip(current, patch))
                    for j, current in before.items()}
        changes = {j: new for j, new in proposed.items() if new != before[j]}
        if not changes:
            show('No changes.')
            return
        show(f'{len(changes)} of {len(before)} joint(s) will change:')
        table({j: before[j] for j in changes}, changes)
        if ask('Disable the robot. Type APPLY to confirm > ').strip().upper() == 'APPLY':
            shown = before if joint is None else before[joint]
            updated = command('set', joint, patch, before=shown)
            show(f"Write verified. Updated {updated['changed_count']} joint(s).")
            if joint is not None:
                table({joint: updated['pid']})

    if read_only:
        table(command('read')['pids'])
        return

    while True:
        try:
            choice = ask('\nServo PID\n'
                         '  1  Read all walking joints\n  2  Edit one joint\n'
                         '  3  Restore last change\n  4  Edit all walking joints\n  0  Exit\n> ').strip()
            if choice in ('', '0'):
                return
            if choice == '1':
                table(command('read')['pids'])
            elif choice == '2':
                joints = tuple(JOINTS)
                for i, joint in enumerate(joints, 1):
                    show(f'{i:2d}  {JOINTS[joint]} (ID {joint})')
                selection = ask('Select a joint number (blank to go back) > ').strip()
                if selection:
                    index = int(selection)
                    _require(1 <= index <= len(joints), 'Invalid joint number.')
                    edit(joints[index-1])
            elif choice == '3':
                if ask('Disable the robot. Restore the last change? [y/N] ').strip().lower() == 'y':
                    result = command('restore')
                    if result.get('restored'):
                        show(f"Restore verified for {result['restored_count']} joint(s).")
                        table(result['pids'] if 'pids' in result else {result['joint']: result['pid']})
                    else:
                        show('No gains had been written.')
            elif choice == '4':
                show('Applies the same entered gains to all 18 walking joints. Blank fields stay unchanged per joint.')
                edit()
            else:
                show('Enter a number from 0 to 4.')
        except (EOFError, KeyboardInterrupt):
            show('\nExited. If a write was interrupted, disable the robot and select Restore.')
            return
        except (RuntimeError, ValueError, OSError) as error:
            show(f'Not completed: {error}')
