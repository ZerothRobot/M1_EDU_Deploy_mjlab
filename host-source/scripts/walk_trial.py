"""Manage a board session for a verified walking bundle in the board ROS environment."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time

BOARD = Path('/userdata')
ABI_BUNDLE = BOARD/'M1_EDU_WALK_POLICY'
ACTIVE = Path('/run/walk_ref14999_shadow25.json')
LOCK = Path('/run/walk_ref14999_shadow25.lock')
STOCK = ['/app/joyin/config/control_pm.json', '/opt/joyin/config/control_pm.json']
BINS = ['/app/joyin/bin/plugman', '/opt/joyin/bin/plugman']
ORT_LIBRARY = 'libonnxruntime.so.1'
REF14999_RUNTIME_SHA = '115ecb838e703d390262b8b4d07d5248e6693c67658d4c98c48f94905ab27af4'
REF14999_THIN = {
    'lib/libm1_policy.so': 'fda5cacfea0f9b4a261135fec5b7f44c17476236c32376bb8913668508e895fb',
    'model/policy.onnx': '36b5703df507f05460da191ca1e93875e91b225ccca3c4db003fceb38de98de3',
    'model/policy.json': '074c761af59793a4da4c07f5186c9a8f390b81596cea52590e44e0e343ecf8c3',
    'model/policy.manifest.json': 'cb85dbb7263f4906e484ed34f60c354e99dbce81152aba8528bb40901474b35e',
}
ABI_FULL_FILES = set(REF14999_THIN) | {f'lib/{ORT_LIBRARY}', 'include/m1_policy.h',
                                     'onnxruntime.LICENSE', 'walk-build.json'}
ABI_BUNDLE_FORMAT = 'm1-policy-no-readme-v1'
HOST_SAFETY_MODE = 'fall-disable-latch-v2'
FALL_DISABLE_HOST_SHA = '477e2c30990704b499ad05193397da380ab8aa664e18442660fdf384a7616eb0'

def require(ok, why):
    if not ok:
        raise RuntimeError(why)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def plugmans(proc=Path('/proc')):
    bins = {Path(b).resolve() for b in BINS}
    for f in proc.glob('[0-9]*/cmdline'):
        try:
            args = list(map(os.fsdecode, f.read_bytes().rstrip(b'\0').split(b'\0')))
            if not args[0]:
                continue
            try:
                exe = Path(os.readlink(f.parent/'exe'))
            except PermissionError:
                if Path(args[0]).name == 'plugman' or (f.parent/'comm').read_text().strip() == 'plugman':
                    raise
                continue
            if exe.name != 'plugman' and Path(args[0]).name != 'plugman' and exe not in bins:
                continue
            cfg = None
            if len(args)>1 and not args[1].startswith('-'):
                cfg = (Path(os.readlink(f.parent/'cwd')) / args[1]).resolve()
            yield int(f.parent.name), exe, cfg, args, exe in bins
        except (FileNotFoundError, ProcessLookupError):
            pass

def pm(configs):
    paths = {Path(cfg).resolve() for cfg in configs}
    return [(pid,[args[0] if args[0] in BINS else str(exe),
                  args[1] if os.path.isabs(args[1]) else str(cfg),*args[2:]]) for pid,exe,cfg,args,known in plugmans()
            if known and cfg in paths]

def control_pids():
    return {pid for pid, _, cfg, _, _ in plugmans() if cfg and cfg.name == 'control_pm.json'}

def describe_stock():
    stock = {Path(p).resolve() for p in STOCK}
    print('试验会话标记:', ACTIVE.exists(), flush=True)
    for pid,exe,cfg,args,known in plugmans():
        kind = '原 control' if known and cfg in stock else '其他'
        print(f'  {kind} PID={pid} exe={exe} argv[1]={args[1:2]} config={cfg}',flush=True)
    log = Path('/userdata/log/watchdog.log')
    if log.is_file():
        with log.open('rb') as f:
            f.seek(max(0,log.stat().st_size-32768))
            for line in [s for s in f.read().splitlines() if b'plugman_control' in s][-4:]:
                print(line.decode(errors='replace'),flush=True)

def process_env(pid):
    pairs = Path(f'/proc/{pid}/environ').read_bytes().split(b'\0')
    return dict(tuple(map(os.fsdecode, s.split(b'=', 1))) for s in pairs if b'=' in s)

def launch(args, env, cwd, log):
    with open(log, 'ab', buffering=0) as f:
        return subprocess.Popen(args, env=env, cwd=cwd, stdin=subprocess.DEVNULL,
                                stdout=f, stderr=f, start_new_session=True)

def stop_one(pid, config):
    matches = lambda: any(p == pid for p, _ in pm([config]))
    if matches():
        os.kill(pid, signal.SIGTERM)
        for _ in range(50):
            if not matches():
                return
            time.sleep(.1)
        require(not matches(), f'进程 {pid} 未退出，保留现场，请检查 {config}')

def probe(mode):
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from std_msgs.msg import Bool
    rclpy.init(args=[])
    n = rclpy.create_node('m1_walk_trial_probe')
    ready = []
    n.create_subscription(Bool, '/walk_policy/available', lambda m: ready.append(m.data), qos_profile_sensor_data)
    disabled = []
    baseline = []
    if mode == 'disabled':
        from plan.msg import BipedMotionCmd
        from rclpy.qos import DurabilityPolicy, QoSProfile
        n.create_subscription(BipedMotionCmd, '/ControlBipedMotionFeedback_topic',
                              lambda m: disabled.append(m.control_mode == 0), qos_profile_sensor_data)
        n.create_subscription(Bool, '/ControlBaselineMotionActive_topic',
                              lambda m: baseline.append(m.data),
                              QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL))
    def pubs(t):
        return sorted(p.node_name for p in n.get_publishers_info_by_topic(t))
    def subs(t):
        return {p.node_name for p in n.get_subscriptions_info_by_topic(t)}
    end = time.monotonic()+15
    detail = {}
    while time.monotonic() < end:
        rclpy.spin_once(n, timeout_sec=.12)
        detail = {'fresh_worker': bool(ready and ready[-1]) and pubs('/walk_policy/available')==['m1_walk_policy'],
                  'worker_rosout': 'm1_walk_policy' in pubs('/rosout')}
        if mode == 'disabled':
            detail = {'disabled_feedback': len(disabled) >= 3 and all(disabled[-3:]),
                      'baseline_active': bool(baseline and baseline[-1]),
                      'control_feedback': pubs('/ControlBipedMotionFeedback_topic') == ['control']}
        elif mode == 'graph':
            for t in ('/ControlMotorAngles_topic', '/ControlEnableMotor_topic'):
                detail[t] = pubs(t)==['control'] and 'hardware' in subs(t)
            detail['baseline_ack_endpoint'] = pubs('/ControlBaselineMotionActive_topic')==['control']
            detail['primary_angles'] = pubs('/walk_policy/primary_angles')==['control']
            detail['primary_torque'] = (pubs('/walk_policy/primary_torque') == ['control']
                                        and subs('/walk_policy/primary_torque') == {'control'})
            detail['candidate'] = pubs('/walk_policy/candidate')==['m1_walk_policy'] and 'control' in subs('/walk_policy/candidate')
        if all(detail.values()):
            print('ROS',detail,flush=True)
            break
    else:
        raise RuntimeError('ROS 接线或 IMU/关节未就绪 '+str(detail))
    n.destroy_node()
    rclpy.shutdown()

def launch_control(s, config, env, log):
    args = [s['argv'][0], str(config), *s['argv'][2:]]
    if 'control_cpu' in s:
        args = ['taskset', '-c', s['control_cpu'], *args]
    return launch(args, env, s['cwd'], log)

def restore(s, *, boot_failure=False):
    run = Path(s['run'])
    cc = run/'control/control_pm.json'
    for cfg in (run/'worker.json', cc):
        if boot_failure and cfg == cc and pm([cc]) and not s.get('keep_policy'):
            run_probe('disabled', probe_environment(s['env']))
        for pid,_ in pm([cfg]):
            stop_one(pid,cfg)
        if cfg.name == 'worker.json':
            time.sleep(.6)  # Allow the live handoff to handle loss of the worker.
    if s.get('keep_policy'):
        if ACTIVE.exists():
            ACTIVE.unlink()
        print('已安装策略没有起来，未改回原厂主控。', flush=True)
        return
    if not pm(STOCK):
        if boot_failure:
            require(not control_pids(), '仍有主控进程，未启动第二份。')
        launch_control(s, s['argv'][1], s['env'], run/'restored-control.log')
        time.sleep(1)
    require(len(pm(STOCK))==1, f'原 control 未恢复，请看 {run}/restored-control.log')
    ACTIVE.unlink()
    print('原 control 已运行。',flush=True)

def start(source, expected_sha, *, abi_host, boot=None):
    bundle = source.resolve()
    require(not ACTIVE.exists(), '已有交接会话，未启动第二份。')
    worker_runtime = None
    # Only the formal firmware layout supports a package without its own Runtime.
    if verify_abi_bundle(bundle, expected_sha, allow_thin=(abi_host/'lib_walk_policy.sha256').is_file()):
        worker_runtime = verify_reference_runtime(abi_host)
    host_library = verify_abi_host(abi_host)
    if boot is None:
        old=pm(STOCK)
        if len(old)!=1:
            describe_stock()
            raise RuntimeError(f'识别到 {len(old)} 个原 control，未切换进程。')
        pid,argv=old[0]
        env=process_env(pid)
        cwd=os.readlink(f'/proc/{pid}/cwd')
    else:
        require(not control_pids(), '已有主控，未启动第二份。')
        argv,env,cwd=boot['argv'],boot['env'],boot['cwd']
    run = Path(tempfile.mkdtemp(prefix=bundle.name+'_', dir=BOARD))
    prepare = [sys.executable, abi_host/'prepare_control.py', argv[1], abi_host, run/'control',
               '--host-library', host_library, '--runtime-dir', abi_host]
    subprocess.run(prepare, check=True)
    libs=run/'control/lib'
    main=libs/'libwbc_ctrl_plugin.so'
    bits=main.read_bytes()
    require(all(t in bits for t in (b'ControlBaselineMotionActive_topic',b'ControlBaselineMotionEnable_topic')),
            '当前板端主线库缺少 Baseline 交接接口。')
    require(all(p.is_file() for p in libs.iterdir()), '试验主线配置的插件库有缺失。')
    worker=json.loads((abi_host/'config/walk_pm.json').read_text())
    worker['lib_path']=str(host_library.parent)
    biz=worker['plugins'][0]['biz_config']
    main_sha = digest(main)
    require(boot is not None or str(main.resolve()) in worker_maps(pid),
            '当前主线进程未加载这份主控库，未改变进程。')
    biz['policy_config_path'] = str(bundle/'model/policy.json')
    biz['policy_abi_library'] = str(bundle/'lib/libm1_policy.so')
    if not Path(biz['core_config_path']).is_file():
        biz['core_config_path']='/userdata/joyin/config/control/miniBotMotionCoreParam.json'
    for k in ('offset_config_path','core_config_path'):
        require(Path(biz[k]).is_file(),biz[k]+' 缺失')
    wc=run/'worker.json'
    wc.write_text(json.dumps(worker))
    cc=run/'control/control_pm.json'
    s=dict(run=str(run),bundle_name=bundle.name,bundle_path=str(bundle),argv=argv,cwd=cwd,env=env,
           abi_host=str(abi_host))
    if boot is not None:
        s['control_cpu'] = boot['control_cpu']
        if boot.get('keep_policy'):
            s['keep_policy'] = True
    if worker_runtime is not None:
        s['worker_runtime'] = str(worker_runtime)
    trialenv=dict(env)
    trialenv['LD_LIBRARY_PATH'] = ':'.join(filter(None, (
        str(worker_runtime.parent) if worker_runtime else '',
        str(bundle/'lib'), env.get('LD_LIBRARY_PATH', ''))))
    check_env = probe_environment(env)
    control_paths = [p for p in (env.get('LD_LIBRARY_PATH'), str(abi_host)) if p]
    controlenv = dict(env, LD_LIBRARY_PATH=':'.join(control_paths))
    if boot is None:
        run_probe('disabled', check_env)
    with open(ACTIVE,'x',opener=lambda p,f:os.open(p,f,0o600)) as f:
        json.dump(s,f)
    try:
        w=launch([argv[0],str(wc)],trialenv,cwd,run/'worker.log')
        for mode in ('worker','graph'):
            run_probe(mode, check_env)
            require(w.poll() is None,'行走进程退出。')
            if mode=='worker':
                if boot is None:
                    run_probe('disabled', check_env)
                maps = worker_maps(w.pid)
                require(str(host_library) in maps and biz['policy_abi_library'] in maps,
                        '行走进程未映射预期的宿主库和 ABI 策略库。')
                if worker_runtime is not None:
                    require_worker_runtime(maps, worker_runtime)
                if boot is None:
                    stop_one(pid,argv[1])
                    require(not pm(STOCK),'原 control 被其他服务重新拉起。')
                else:
                    require(not control_pids(), '发现其他主控，未启动第二份。')
                launch_control(s, cc, controlenv, run/'control.log')
        control = pm([str(cc)])
        require(not pm(STOCK) and len(control)==1,'发现重复或缺失的 control。')
        if boot is not None:
            require(control_pids() == {control[0][0]}, '不是唯一的主控进程。')
        if boot is None:
            run_probe('disabled', check_env)
        main_maps = worker_maps(control[0][0])
        require(str(main.resolve()) in main_maps and digest(main) == main_sha,
                '主线进程未映射原主线库。')
        require(str(host_library) in main_maps, '主线进程未映射预期的交接宿主库。')
        require(not any(path.startswith(str(bundle) + '/') for path in main_maps),
                '主线没有与用户策略包隔离。')
    except BaseException:
        print('启动中止，日志目录',run,flush=True)
        restore(s, boot_failure=boot is not None)
        raise
    model = json.loads(Path(biz['policy_config_path']).read_text())
    print('ABI v1 行走进程 PID', w.pid, '策略库', biz['policy_abi_library'], flush=True)
    print('策略权重', model['policy_source'], 'SHA256', model['checkpoint_sha256'], flush=True)
    print('试验已就绪，主线库',main.resolve(),'SHA256',digest(main),'日志目录',run,flush=True)

def policy_installed():
    host = Path(__file__).resolve().parent
    return ((host/'lib_walk_policy.sha256').is_file() and (ABI_BUNDLE/'SHA256SUMS').is_file()
            and (ABI_BUNDLE/'lib/libm1_policy.so').is_file()
            and (ABI_BUNDLE/'model/policy.json').is_file())


def retire_active_session():
    if not ACTIVE.exists():
        return
    try:
        old = json.loads(ACTIVE.read_text())
        run = Path(old['run'])
    except (OSError, json.JSONDecodeError, KeyError):
        ACTIVE.unlink()
        return
    for cfg in (run/'worker.json', run/'control/control_pm.json'):
        for pid, _ in list(pm([cfg])):
            stop_one(pid, cfg)
    if ACTIVE.exists():
        ACTIVE.unlink()


def boot_abi():
    """Called by the firmware's original control startup slot, under LOCK."""
    if control_pids():
        print('已有主控，不重复启动。', flush=True)
        return
    installed = policy_installed()
    boot = dict(argv=[BINS[0], STOCK[0]], env=dict(os.environ), cwd=os.getcwd(),
                control_cpu='3', keep_policy=installed)
    if ACTIVE.exists():
        retire_active_session()
        print('发现已退出的会话，重新启动已安装策略。' if installed else '发现已退出的会话，本次只启动原主控。',
              flush=True)
    if installed:
        try:
            start(ABI_BUNDLE, digest(ABI_BUNDLE/'SHA256SUMS'),
                  abi_host=Path(__file__).resolve().parent, boot=boot)
        except Exception as exc:
            print(f'行走待机未启动：{exc}', flush=True)
            print('未改回原厂主控。', flush=True)
        return
    require(not control_pids(), '已有主控，未重复启动。')
    log = BOARD/'log/m1_edu_walk_stock.log' if (BOARD/'log').is_dir() else Path('/dev/null')
    control = launch_control(boot, STOCK[0], boot['env'], log)
    print('原主控启动，PID', control.pid, flush=True)


def probe_environment(env):
    check_env = dict(os.environ)
    check_env.update({k:v for k,v in env.items() if k.startswith(('ROS_', 'RMW_', 'FAST', 'CYCLONEDDS'))})
    return check_env


def run_probe(mode, env):
    subprocess.run([sys.executable, __file__, mode], env=env, check=True, timeout=22)


def worker_maps(pid):
    with open(f'/proc/{pid}/maps') as maps:
        rows = (line.split(maxsplit=5) for line in maps)
        return {row[5].strip() for row in rows if len(row) == 6}


def abi_status(s):
    run = Path(s['run'])
    cfg = run/'worker.json'
    workers = pm([cfg])
    control = pm([run/'control/control_pm.json'])
    require(len(workers) == len(control) == 1, '需要一个行走进程和一个主控进程。')
    settings = json.loads(cfg.read_text())
    biz = settings['plugins'][0]['biz_config']
    library = str(ABI_BUNDLE/'lib/libm1_policy.so')
    profile = ABI_BUNDLE/'model/policy.json'
    require(biz.get('policy_abi_library') == library and biz['policy_config_path'] == str(profile),
            '当前会话未使用标准路径下的 ABI 策略。')
    pid = workers[0][0]
    host_library = str((Path(settings['lib_path'])/'lib_walk_policy.so').resolve())
    maps = worker_maps(pid)
    require(host_library in maps and library in maps, '行走进程未映射 ABI 宿主或策略库。')
    if 'worker_runtime' in s:
        require_worker_runtime(maps, Path(s['worker_runtime']))
    pid_main = control[0][0]
    main = (run/'control/lib/libwbc_ctrl_plugin.so').resolve()
    maps = worker_maps(pid_main)
    require(str(main) in maps and not any(path.startswith(str(ABI_BUNDLE) + '/') for path in maps),
            '主线进程映射与部署要求不一致。')
    model = json.loads(profile.read_text())
    print('ABI v1 行走进程 PID', pid, '宿主库', host_library, '策略库', library, flush=True)
    if 'worker_runtime' in s:
        print('行走 ONNX Runtime', s['worker_runtime'], flush=True)
    print('策略权重', model['policy_source'], 'SHA256', model['checkpoint_sha256'], flush=True)
    print('主线 PID', pid_main, 'SHA256', digest(main), flush=True)


def verify_file_manifest(bundle, expected):
    manifest = bundle/'SHA256SUMS'
    paths = [line.split('  ', 1)[1] for line in manifest.read_text().splitlines()]
    require(len(paths) == len(expected) and set(paths) == expected, '部署包清单中的文件不匹配。')
    require(all((bundle/name).is_file() and (bundle/name).resolve() == bundle/name for name in paths),
            '部署包包含缺失文件或符号链接。')
    subprocess.run(['sha256sum','--quiet','-c','SHA256SUMS'], cwd=bundle, check=True)


def verify_abi_host(host):
    common_files = {'libonnxruntime.so.1', 'onnxruntime.LICENSE', 'walk_trial.py',
                    'prepare_control.py', 'config/walk_pm.json', 'supported-mainline.sha256'}
    if (host/'joint_kp.py').exists():
        common_files.add('joint_kp.py')
    library_checksum = host/'lib_walk_policy.sha256'
    if library_checksum.is_file():
        verify_file_manifest(host, common_files | {library_checksum.name})
        library = host.parent/'lib_walk_policy.so'
        require(library.is_file() and not library.is_symlink()
                and digest(library) == library_checksum.read_text().strip(),
                '固件宿主库 SHA256 不匹配。')
    else:
        verify_file_manifest(host, common_files | {'lib_walk_policy.so'})
        library = host/'lib_walk_policy.so'
    return library


def verify_reference_runtime(abi_host):
    runtime = abi_host/ORT_LIBRARY
    require(runtime.is_file(), f'固件 ONNX Runtime 缺失：{runtime}')
    require(not runtime.is_symlink() and digest(runtime) == REF14999_RUNTIME_SHA,
            f'固件 ONNX Runtime 与 14999 瘦包不匹配：{runtime}')
    return runtime.resolve()


def require_worker_runtime(maps, expected):
    runtimes = {p for p in maps if Path(p).name.startswith('libonnxruntime.so')}
    require(runtimes == {str(expected)}, f'行走进程未独占使用预期的固件 ONNX Runtime：{expected}')


def verify_abi_bundle(bundle, expected_sha, *, allow_thin=False):
    require(digest(bundle/'SHA256SUMS') == expected_sha, 'ABI 部署包清单 SHA256 不匹配。')
    names = {line.split('  ', 1)[1] for line in (bundle/'SHA256SUMS').read_text().splitlines()}
    if allow_thin and names == REF14999_THIN.keys():
        verify_file_manifest(bundle, names)
        files = {p.relative_to(bundle).as_posix() for p in bundle.rglob('*') if p.is_file() or p.is_symlink()}
        require(files == names | {'SHA256SUMS'}, '14999 瘦包包含额外文件。')
        require(all(digest(bundle/name) == sha for name, sha in REF14999_THIN.items()),
                '此瘦包不是已验证的原参考 14999。')
        return True
    verify_file_manifest(bundle, ABI_FULL_FILES | (names & {'README.md'}))
    return False


def joint_pid_command(operation, joint=None, value=None, *, before=None):
    from joint_kp import PENDING, run
    host = Path(__file__).resolve().parent
    require(ACTIVE.is_file(), 'Start the walking host first.')
    state = json.loads(ACTIVE.read_text())
    require(state.get('abi_host') == str(host), 'The current walking session was started by a different host.')
    config = Path(state['run'])/'control/control_pm.json'
    controls = pm([config])
    require(len(controls) == 1 and control_pids() == {controls[0][0]}, 'Exactly one baseline control process is required.')
    pid = controls[0][0]
    if operation != 'read':
        try:
            library = verify_abi_host(host)
        except (RuntimeError, ValueError, OSError, subprocess.CalledProcessError) as error:
            raise RuntimeError('Host integrity check failed. Reinstall the host bundle.') from error
        require(str(library) in worker_maps(pid) and os.fsencode(PENDING) + b'\0' in library.read_bytes(),
                'Baseline control has not loaded the host with the PID interlock.')
        fields = Path(f'/proc/{pid}/stat').read_text().rpartition(') ')[2].split()
        age = float(Path('/proc/uptime').read_text().split()[0]) - int(fields[19]) / os.sysconf('SC_CLK_TCK')
        require(age >= 5, 'Baseline control just started. Wait for servo PID initialization before retrying.')
    os.environ.update(probe_environment(state['env']))
    return run(operation, joint, value, before=before)


def pid_menu(*, read_only=False):
    from joint_kp import menu

    def command(*args, **kwargs):
        # Do not hold the deployment lock while waiting for keyboard input.
        with LOCK.open('a') as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as error:
                raise RuntimeError('Another deployment or PID operation is running.') from error
            return joint_pid_command(*args, **kwargs)

    try:
        menu(command, read_only=read_only)
    except (RuntimeError, ValueError, OSError) as error:
        raise SystemExit(f'PID read failed: {error}') from error


def main():
    parser=argparse.ArgumentParser()
    commands=parser.add_subparsers(dest='action',required=True)
    commands.add_parser('install-abi').add_argument('policy_sha256', nargs='?')
    for name in ('restore','worker','graph','status','disabled','abi-status','stop-abi','boot-abi'):
        commands.add_parser(name)
    commands.add_parser('bundle-format')
    commands.add_parser('policy-dir')
    commands.add_parser('host-safety-mode')
    commands.add_parser('pid').add_argument('pid_action', nargs='?', choices=('read',))
    kp_ops = commands.add_parser('kp').add_subparsers(dest='operation', required=True)
    kp_ops.add_parser('read').add_argument('joint', type=int)
    kp_set = kp_ops.add_parser('set')
    kp_set.add_argument('joint', type=int)
    kp_set.add_argument('value', type=int)
    kp_ops.add_parser('restore')
    args=parser.parse_args()
    action=args.action
    if action == 'bundle-format':
        print(ABI_BUNDLE_FORMAT)
    elif action == 'policy-dir':
        print(ABI_BUNDLE)
    elif action == 'host-safety-mode':
        try:
            library = verify_abi_host(Path(__file__).resolve().parent)
            require(digest(library) == FALL_DISABLE_HOST_SHA, 'host is not the fall-disable build')
        except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as error:
            parser.exit(1, f'Host safety mode unavailable: {error}\n')
        print(HOST_SAFETY_MODE)
    elif action=='status':
        describe_stock()
        print('匹配原 control 数量:',len(pm(STOCK)),flush=True)
    elif action in ('worker','graph','disabled'):
        probe(action)
    elif action=='abi-status':
        require(ACTIVE.is_file(), '行走策略尚未启动。')
        abi_status(json.loads(ACTIVE.read_text()))
    elif action=='pid':
        pid_menu(read_only=args.pid_action == 'read')
    else:
        with LOCK.open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if action == 'boot-abi':
                boot_abi()
            elif action == 'install-abi':
                expected = args.policy_sha256 or digest(ABI_BUNDLE/'SHA256SUMS')
                start(ABI_BUNDLE, expected, abi_host=Path(__file__).resolve().parent)
            elif action == 'stop-abi':
                require(ACTIVE.is_file(), '行走策略尚未启动。')
                state = json.loads(ACTIVE.read_text())
                require(state.get('abi_host') == str(Path(__file__).resolve().parent),
                        '当前会话非此固件入口启动。')
                run_probe('disabled', probe_environment(state['env']))
                restore(state)
            elif action == 'kp':
                result = joint_pid_command(args.operation, getattr(args, 'joint', None), getattr(args, 'value', None))
                print(json.dumps(result), flush=True)
            else:
                restore(json.loads(ACTIVE.read_text()))


if __name__ == '__main__':
    main()
