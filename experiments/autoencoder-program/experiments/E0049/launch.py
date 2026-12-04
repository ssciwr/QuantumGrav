"""Launch E0049 stages with per-launch provenance, launch-specific output paths and one cumulative kill deadline. --smoke runs the same pipeline into OUT/smoke-test with E0049_SMOKE=1 (non-evidential).
Stages: preflight (seeds 7 and 17 as parallel processes), score (parallel seeds), analyse (single process)."""
import argparse, hashlib, json, os, pathlib, platform, shutil, signal, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
ARCHIVE = pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0049/attempt-01'
BASE = OUT
SMOKE = False
PYTHON = REPO / '.venv/bin/python'
LIMIT_SECONDS = 4 * 60 * 60 + 50 * 60
PLAN_SHA = 'ae26e39dceb61f9052b7d33eca8cd4e275814bc17fd91918f144e7628abae06d'
E48 = HERE.parent / 'E0048'
LOCKS = [
    HERE/'plan.md', HERE/'run_experiment.py', HERE/'beam.py', HERE/'launch.py', HERE/'seal.py', HERE/'verify_seal.py',
    E48/'plan.md', E48/'run_experiment.py', E48/'launch.py', E48/'seal.py', E48/'verify_seal.py', E48/'result.md',
    HERE.parent/'E0019/run_experiment.py', HERE.parent/'E0004/run_experiment.py', HERE.parent/'E0003/run_experiment.py', HERE.parent/'E0002/run_experiment.py',
    REPO/'experiments/autoencoder-program/baseline/run.py',
    REPO/'analysis/atom_tables/autoencoder/evaluate_decoding.py', REPO/'analysis/atom_tables/autoencoder/test_parent_scorer.py', REPO/'analysis/atom_tables/autoencoder/train.py',
    REPO/'QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py',
    ARCHIVE/'E0048/attempt-01/artifact-manifest.json', ARCHIVE/'E0019/attempt-01/artifact-manifest.json', ARCHIVE/'B0000/attempt-01/artifact-manifest.json',
]

def sha(path):
    h = hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path = pathlib.Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    if SMOKE and isinstance(obj, dict): obj = {'non_evidential': True, **obj}
    data = (json.dumps(obj, indent=2, sort_keys=True) + '\n').encode()
    with path.open('xb') as f: f.write(data); f.flush(); os.fsync(f.fileno())

def ensure_storage():
    OUT.mkdir(parents=True, exist_ok=True)
    root = OUT.resolve(strict=True); vol = pathlib.Path('/Volumes/Causal Set Silo').resolve(strict=True); assert os.path.ismount(vol)
    assert root.is_relative_to(vol) and os.stat(root).st_dev == os.stat(vol).st_dev
    assert os.stat(root).st_dev != os.stat(REPO).st_dev
    probe = root/f'.probe-{os.getpid()}'; payload = os.urandom(4096)
    with probe.open('xb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
    assert probe.read_bytes() == payload; probe.unlink()
    free = os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
    assert free >= 500*1024*1024, free
    return {'volume': str(vol), 'archive_root': str(root), 'device': os.stat(root).st_dev, 'checkout_device': os.stat(REPO).st_dev, 'free_bytes': free, 'run_artifact_cap_bytes': 500*1024*1024}

def clock_start():
    p = BASE/'run_clock.json'
    if not p.exists(): write_json(p, {'wall_start_epoch': time.time(), 'utc_start': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'kill_after_seconds': LIMIT_SECONDS})
    return json.loads(p.read_text())['wall_start_epoch']

def clock_stage_end(stage, stage_start, rc):
    p = BASE/'run_clock.json'; c = json.loads(p.read_text()); now = time.time()
    c.setdefault('stages', []).append({'stage': stage, 'stage_start_epoch': stage_start, 'stage_end_epoch': now, 'stage_seconds': now-stage_start, 'exit_code': rc, 'elapsed_since_clock_start': now-c['wall_start_epoch']})
    c['last_update_epoch'] = now; c['elapsed_since_clock_start'] = now-c['wall_start_epoch']; c['sum_stage_seconds'] = sum(s['stage_seconds'] for s in c['stages'])
    p.unlink(); write_json(p, c)

def env_for():
    cache = BASE/'cache'; tmp = BASE/'tmp'
    for p in (cache/'torch', cache/'xdg', cache/'mpl', cache/'pycache', tmp, BASE/'logs'): p.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update({'TMPDIR': str(tmp), 'TEMP': str(tmp), 'TMP': str(tmp), 'TORCH_HOME': str(cache/'torch'), 'XDG_CACHE_HOME': str(cache/'xdg'), 'MPLCONFIGDIR': str(cache/'mpl'), 'PYTHONPYCACHEPREFIX': str(cache/'pycache'), 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONUNBUFFERED': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1', 'NUMEXPR_NUM_THREADS': '1'})
    if SMOKE: env['E0049_SMOKE'] = '1'
    return env

def metadata(label, mode, seed, cmd, env, start_epoch):
    snapshot = BASE/'launch-records'/label/'source-snapshots'; snapshot.mkdir(parents=True, exist_ok=False)
    sources = [HERE/'run_experiment.py', HERE/'beam.py', HERE/'plan.md', HERE/'launch.py', HERE/'seal.py', HERE/'verify_seal.py']
    for src in sources: shutil.copyfile(src, snapshot/src.name)
    locks = [{'path': str(p), 'size_bytes': p.stat().st_size, 'sha256': sha(p)} for p in LOCKS]
    ver = subprocess.run([str(PYTHON), '-B', '-c', 'import sys,torch,numpy,yaml;print(sys.version);print("torch",torch.__version__);print("numpy",numpy.__version__);print("yaml",yaml.__version__)'], cwd=REPO, env=env, text=True, capture_output=True, check=True).stdout
    freeze = subprocess.run([str(PYTHON), '-B', '-m', 'pip', 'freeze'], cwd=REPO, env=env, text=True, capture_output=True, check=True).stdout
    (BASE/'launch-records'/label/'pip-freeze.txt').write_text(freeze)
    rec = {'experiment_id': 'E0049', 'attempt': 'attempt-01', 'smoke_non_evidential': SMOKE, 'label': label, 'mode': mode, 'seed': seed, 'plan_sha256': PLAN_SHA, 'launch_commit': '186bd1c', 'launch_head_commit': subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True, capture_output=True).stdout.strip(),
           'source_files': [{'path': str(p), 'snapshot': str(snapshot/p.name), 'size_bytes': p.stat().st_size, 'sha256': sha(p)} for p in sources], 'dependency_digests': locks,
           'environment': {'executable': str(PYTHON), 'versions': ver, 'platform': platform.platform(), 'environment': {k: env[k] for k in ('TMPDIR', 'TORCH_HOME', 'XDG_CACHE_HOME', 'MPLCONFIGDIR', 'PYTHONPYCACHEPREFIX', 'PYTHONDONTWRITEBYTECODE', 'PYTHONUNBUFFERED', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')}, 'pip_freeze_sha256': sha(BASE/'launch-records'/label/'pip-freeze.txt')},
           'command_argv': cmd, 'working_directory': str(REPO), 'launcher_executable': sys.executable, 'launcher_argv': sys.argv, 'start_epoch': start_epoch, 'created_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    write_json(BASE/'launch-records'/label/'launch.json', rec)

def command(label, mode, seed, start_epoch, pre='', score=''):
    cmd = [str(PYTHON), '-B', str(HERE/'run_experiment.py'), '--mode', mode, '--main-checkout', str(REPO), '--archive-root', str(ARCHIVE), '--output', str(BASE), '--start-epoch', str(start_epoch), '--pool-workers', '4', '--launch-label', label]
    if mode != 'preflight': cmd += ['--pre-suffix='+pre]
    if mode == 'analyse': cmd += ['--score-suffix='+score]
    if seed is not None: cmd += ['--seed', str(seed)]
    return cmd

def group_suffix(stage, seeds):
    """One shared suffix for every process of a launch group: the first '' or -retry-NN under which none of the group's labels exist yet."""
    n = 1
    while True:
        sfx = '' if n == 1 else f'-retry-{n:02d}'
        names = [(stage if seed is None else f'{stage}-seed-{seed}') + sfx for seed in seeds]
        if not any((BASE/'launch-records'/x).exists() or (BASE/'logs'/f'{x}.log').exists() for x in names): return sfx
        n += 1

def run_group(stage, seeds, start_epoch, remaining, pre='', score=''):
    prepare_started = time.monotonic(); prepared = []; sfx = group_suffix(stage, seeds)
    for seed in seeds:
        label = (stage if seed is None else f'{stage}-seed-{seed}') + sfx; env = env_for(); cmd = command(label, stage, seed, start_epoch, pre, score); metadata(label, stage, seed, cmd, env, start_epoch)
        log = (BASE/'logs'/f'{label}.log').open('wb'); p = subprocess.Popen(cmd, cwd=REPO, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True); prepared.append((label, p, log))
    deadline = time.monotonic() + max(0.1, remaining-(time.monotonic()-prepare_started)); failures = []
    for label, p, log in prepared:
        try: rc = p.wait(timeout=max(0.1, deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            for _, other, _ in prepared:
                if other.poll() is None: os.killpg(other.pid, signal.SIGTERM)
            for _, other, _ in prepared:
                if other.poll() is None:
                    try: other.wait(timeout=30)
                    except subprocess.TimeoutExpired: os.killpg(other.pid, signal.SIGKILL); other.wait()
            rc = 124
        log.close(); write_json(BASE/'launch-records'/label/'exit.json', {'exit_code': rc, 'finished_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), 'elapsed_since_clock_start': time.time()-start_epoch})
        if rc: failures.append((label, rc))
    return 0 if not failures else 1

def ok_labels(prefix):
    out = []
    for d in sorted((BASE/'launch-records').glob(prefix+'*'), key=lambda p: p.stat().st_mtime):
        e = d/'exit.json'
        if e.exists() and json.loads(e.read_text())['exit_code'] == 0: out.append(d.name)
    return out

def suffix_of(label): return label[label.index('-retry'):] if '-retry' in label else ''

def accepted(stage):
    """Suffix of the newest launch whose two seed processes all exited 0 (both seeds must share one suffix)."""
    sets = {}
    for seed in (7, 17):
        for l in ok_labels(f'{stage}-seed-{seed}'): sets.setdefault(suffix_of(l), set()).add(seed)
    good = [s for s, v in sets.items() if v == {7, 17}]; assert good, f'no successful {stage} launch for both seeds'
    return sorted(good)[-1]

def main():
    global BASE, SMOKE
    ap = argparse.ArgumentParser(); ap.add_argument('stage', choices=('preflight', 'score', 'analyse')); ap.add_argument('--smoke', action='store_true'); args = ap.parse_args()
    SMOKE = args.smoke; storage = ensure_storage()
    if SMOKE: BASE = OUT/'smoke-test'; BASE.mkdir(parents=True, exist_ok=True)
    start = clock_start(); write_json(BASE/f'storage-preflight-{args.stage}-{int(time.time())}.json', storage)
    remaining = LIMIT_SECONDS-(time.time()-start)
    if remaining <= 0: raise SystemExit('E0049 4h50m run-stage deadline expired')
    stage_start = time.time()
    if args.stage == 'preflight': rc = run_group('preflight', (7, 17), start, remaining)
    elif args.stage == 'score': rc = run_group('score', (7, 17), start, remaining, pre=accepted('preflight'))
    else: rc = run_group('analyse', (None,), start, remaining, pre=accepted('preflight'), score=accepted('score'))
    clock_stage_end(args.stage, stage_start, rc)
    raise SystemExit(rc)

if __name__ == '__main__': main()
