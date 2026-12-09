"""Launch E0071 phases with per-launch provenance, launch-specific output paths and one cumulative kill deadline. --smoke runs the same pipeline into OUT/smoke-test with E0071_SMOKE=1 (non-evidential)."""
import argparse, hashlib, importlib.metadata, json, os, pathlib, platform, shutil, signal, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
ARCHIVE = pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0071/attempt-01'
BASE = OUT   # run directory of the current stage: OUT, or OUT/smoke-test with --smoke
SMOKE = False
DATA = ARCHIVE / 'data/train-extra-01'
DATA2 = ARCHIVE / 'data/train-extra-02'
DATA3 = ARCHIVE / 'data/train-extra-03'
PYTHON = REPO / '.venv/bin/python'
LIMIT_SECONDS = 11 * 60 * 60 + 50 * 60   # run-stage deadline 11 h 50 min (42,600 s) under the 12 h cap
BASE_COMMIT = '474393aafd67b4d203d2b78ca6cc88faefcdaf7f'
LAUNCH_COMMIT = '474393aafd67b4d203d2b78ca6cc88faefcdaf7f'   # launch commit named by the assignment (the checkout HEAD may be later by a state-only commit; recorded as launch_head_commit)
PLAN_SHA = '51fc83245591c6def55a25cadf00f6ad91e8e2282650700f50b4bb2079571e7a'
LOCKS = [
    HERE/'plan.md', HERE/'run_experiment.py', HERE/'launch.py', HERE/'seal.py', HERE/'verify_seal.py', HERE/'analysis_extra.py',
    HERE/'pipeline.py', HERE/'build_runner.py', HERE/'check_digests.py', HERE.parent/'E0070/plan.md', HERE.parent/'E0070/run_experiment.py', HERE.parent/'E0070/launch.py', HERE.parent/'E0070/seal.py', HERE.parent/'E0070/verify_seal.py', HERE.parent/'E0070/analysis_extra.py', HERE.parent/'E0070/pipeline.py', HERE.parent/'E0070/build_runner.py', HERE.parent/'E0070/check_digests.py', HERE.parent/'E0070/result.md', HERE.parent.parent/'proposals/batch-15.md', HERE.parent.parent/'reviews/batch-14.md', ARCHIVE/'E0070/attempt-01/artifact-manifest.json', ARCHIVE/'E0070/attempt-01/summary.json', ARCHIVE/'E0070/attempt-01/preflight/dual_checks.json', ARCHIVE/'E0070/attempt-01/7/fit/resumable_end_state.pt', ARCHIVE/'E0070/attempt-01/7/fit/ema_validation_curve.json', ARCHIVE/'E0070/attempt-01/7/ema/checkpoint.pt', ARCHIVE/'E0070/attempt-01/7/raw/checkpoint.pt', ARCHIVE/'E0070/attempt-01/7/ema/grid_f1_per_graph_99_thresholds.npy', ARCHIVE/'E0070/attempt-01/7/raw/grid_f1_per_graph_99_thresholds.npy', ARCHIVE/'E0070/attempt-01/17/fit/resumable_end_state.pt', ARCHIVE/'E0070/attempt-01/17/fit/ema_validation_curve.json', ARCHIVE/'E0070/attempt-01/17/ema/checkpoint.pt', ARCHIVE/'E0070/attempt-01/17/raw/checkpoint.pt', ARCHIVE/'E0070/attempt-01/17/ema/grid_f1_per_graph_99_thresholds.npy', ARCHIVE/'E0070/attempt-01/17/raw/grid_f1_per_graph_99_thresholds.npy',
    HERE.parent/'E0066/plan.md', HERE.parent/'E0066/run_experiment.py', HERE.parent/'E0066/launch.py', HERE.parent/'E0066/seal.py', HERE.parent/'E0066/verify_seal.py', HERE.parent/'E0066/analysis_extra.py', HERE.parent/'E0066/result.md', HERE.parent/'E0067/plan.md', HERE.parent/'E0067/run_experiment.py', HERE.parent/'E0067/launch.py', HERE.parent/'E0067/seal.py', HERE.parent/'E0067/verify_seal.py', HERE.parent/'E0067/result.md', ARCHIVE/'E0066/attempt-01/artifact-manifest.json', ARCHIVE/'E0066/attempt-01/7/fit/actual_update_trace.json', ARCHIVE/'E0066/attempt-01/17/fit/actual_update_trace.json', ARCHIVE/'E0066/attempt-01/7/fit/per_pass_orientation.json', ARCHIVE/'E0066/attempt-01/17/fit/per_pass_orientation.json', ARCHIVE/'E0066/attempt-01/summary.json', ARCHIVE/'E0066/attempt-01/7/ema/checkpoint.pt', ARCHIVE/'E0066/attempt-01/17/ema/checkpoint.pt', ARCHIVE/'E0066/attempt-01/7/raw/checkpoint.pt', ARCHIVE/'E0066/attempt-01/17/raw/checkpoint.pt', ARCHIVE/'E0058/attempt-01/artifact-manifest.json',
    HERE.parent/'E0065/plan.md', HERE.parent/'E0065/run_experiment.py', HERE.parent/'E0065/launch.py', HERE.parent/'E0065/seal.py', HERE.parent/'E0065/verify_seal.py', HERE.parent/'E0065/analysis_extra.py', HERE.parent/'E0065/result.md',
    HERE.parent/'E0059/plan.md', HERE.parent/'E0059/run_experiment.py', HERE.parent/'E0059/launch.py', HERE.parent/'E0059/seal.py', HERE.parent/'E0059/verify_seal.py', HERE.parent/'E0059/result.md', HERE.parent.parent/'proposals/batch-14.md',
    ARCHIVE/'E0065/attempt-01/artifact-manifest.json', ARCHIVE/'E0067/attempt-01/artifact-manifest.json', ARCHIVE/'E0068/attempt-01/artifact-manifest.json', HERE.parent/'E0068/plan.md', HERE.parent/'E0068/run_experiment.py', HERE.parent/'E0068/launch.py', HERE.parent/'E0068/seal.py', HERE.parent/'E0068/verify_seal.py', HERE.parent/'E0068/pipeline.py', HERE.parent/'E0068/result.md', ARCHIVE/'E0067/attempt-01/7/fit/actual_update_trace.json', ARCHIVE/'E0067/attempt-01/17/fit/actual_update_trace.json', ARCHIVE/'E0067/attempt-01/7/fit/per_pass_orientation.json', ARCHIVE/'E0067/attempt-01/17/fit/per_pass_orientation.json', ARCHIVE/'E0054/attempt-01/artifact-manifest.json', ARCHIVE/'E0039/attempt-01/artifact-manifest.json', HERE.parent/'E0054/run_experiment.py', HERE.parent/'E0054/plan.md', ARCHIVE/'E0059/attempt-01/artifact-manifest.json', ARCHIVE/'E0065/attempt-01/7/fit/resumable_end_state.pt', ARCHIVE/'E0065/attempt-01/17/fit/resumable_end_state.pt',
    HERE.parent/'E0064/plan.md', HERE.parent/'E0064/run_experiment.py', HERE.parent/'E0064/launch.py', HERE.parent/'E0064/seal.py', HERE.parent/'E0064/verify_seal.py', HERE.parent/'E0064/analysis_extra.py', HERE.parent/'E0064/result.md',
    HERE.parent/'E0063/plan.md', HERE.parent/'E0063/run_experiment.py', HERE.parent/'E0063/launch.py', HERE.parent/'E0063/seal.py', HERE.parent/'E0063/verify_seal.py', HERE.parent/'E0063/analysis_extra.py', HERE.parent/'E0063/result.md',
    HERE.parent/'E0062/plan.md', HERE.parent/'E0062/run_experiment.py', HERE.parent/'E0062/launch.py', HERE.parent/'E0062/seal.py', HERE.parent/'E0062/verify_seal.py', HERE.parent/'E0062/analysis_extra.py', HERE.parent/'E0062/result.md',
    HERE.parent/'E0061/plan.md', HERE.parent/'E0061/run_experiment.py', HERE.parent/'E0061/launch.py', HERE.parent/'E0061/seal.py', HERE.parent/'E0061/verify_seal.py', HERE.parent/'E0061/analysis_extra.py', HERE.parent/'E0061/result.md',
    HERE.parent/'E0058/plan.md', HERE.parent/'E0058/run_experiment.py', HERE.parent/'E0058/launch.py', HERE.parent/'E0058/seal.py', HERE.parent/'E0058/verify_seal.py', HERE.parent/'E0058/result.md',
    HERE.parent/'E0055/plan.md', HERE.parent/'E0055/run_experiment.py', HERE.parent/'E0055/launch.py', HERE.parent/'E0055/seal.py', HERE.parent/'E0055/verify_seal.py', HERE.parent/'E0055/result.md',
    HERE.parent/'E0052/plan.md', HERE.parent/'E0052/run_experiment.py', HERE.parent/'E0052/launch.py', HERE.parent/'E0052/seal.py', HERE.parent/'E0052/verify_seal.py', HERE.parent/'E0052/result.md',
    HERE.parent/'E0051/plan.md', HERE.parent/'E0051/run_experiment.py', HERE.parent/'E0051/launch.py', HERE.parent/'E0051/seal.py', HERE.parent/'E0051/verify_seal.py', HERE.parent/'E0051/result.md',
    HERE.parent/'E0050/plan.md', HERE.parent/'E0050/run_experiment.py', HERE.parent/'E0050/launch.py', HERE.parent/'E0050/seal.py', HERE.parent/'E0050/verify_seal.py', HERE.parent/'E0050/result.md',
    HERE.parent/'E0048/plan.md', HERE.parent/'E0048/run_experiment.py', HERE.parent/'E0048/launch.py', HERE.parent/'E0048/seal.py', HERE.parent/'E0048/verify_seal.py', HERE.parent/'E0048/result.md',
    HERE.parent/'E0047/plan.md', HERE.parent/'E0047/run_experiment.py', HERE.parent/'E0047/launch.py', HERE.parent/'E0047/seal.py', HERE.parent/'E0047/verify_seal.py', HERE.parent/'E0047/result.md',
    HERE.parent/'E0046/plan.md', HERE.parent/'E0046/run_experiment.py', HERE.parent/'E0046/launch.py', HERE.parent/'E0046/seal.py', HERE.parent/'E0046/verify_seal.py',
    HERE.parent/'E0044/plan.md', HERE.parent/'E0044/run_experiment.py', HERE.parent/'E0044/launch.py', HERE.parent/'E0044/seal.py', HERE.parent/'E0044/verify_seal.py', HERE.parent/'E0044/result.md', HERE.parent.parent/'reviews/batch-09.md',
    HERE.parent/'E0045/plan.md', HERE.parent/'E0045/run_experiment.py',
    HERE.parent/'E0042/plan.md', HERE.parent/'E0042/run_experiment.py', HERE.parent/'E0042/launch.py', HERE.parent/'E0042/seal.py', HERE.parent/'E0042/verify_seal.py', HERE.parent/'E0043/plan.md', HERE.parent/'E0043/run_experiment.py', HERE.parent/'E0043/launch.py', HERE.parent/'E0043/seal.py', HERE.parent/'E0043/verify_seal.py',
    HERE.parent/'E0041/plan.md', HERE.parent/'E0041/run_experiment.py', HERE.parent/'E0041/launch.py', HERE.parent/'E0041/seal.py', HERE.parent/'E0041/verify_seal.py', HERE.parent/'E0038/plan.md', HERE.parent/'E0038/run_experiment.py', HERE.parent/'E0038/launch.py', HERE.parent/'E0038/seal.py', HERE.parent/'E0038/verify_seal.py', HERE.parent/'E0039/run_experiment.py', HERE.parent/'E0040/run_experiment.py',
    HERE.parent/'E0037/plan.md', HERE.parent/'E0037/run_experiment.py', HERE.parent/'E0037/launch.py', HERE.parent/'E0037/seal.py', HERE.parent/'E0037/verify_seal.py', HERE.parent/'E0037/pipeline.sh', HERE.parent/'E0037/generate.jl', HERE.parent/'E0037/check_data.py',
    HERE.parent/'E0036/run_experiment.py', HERE.parent/'E0036/launch.py', HERE.parent/'E0036/seal.py', HERE.parent/'E0036/verify_seal.py',
    HERE.parent/'E0033/run_experiment.py', HERE.parent/'E0033/plan.md', HERE.parent/'E0033/generate.jl', HERE.parent/'E0033/check_data.py', HERE.parent/'E0033/pipeline.sh', HERE.parent/'E0033/amendment.md',
    HERE.parent/'E0034/run_experiment.py', HERE.parent/'E0035/run_experiment.py', HERE.parent/'E0035/launch.py', HERE.parent/'E0035/seal.py', HERE.parent/'E0035/verify_seal.py',
    REPO/'experiments/autoencoder-program/baseline/run.py',
    REPO/'experiments/autoencoder-program/experiments/E0019/run_experiment.py',
    REPO/'experiments/autoencoder-program/experiments/E0002/run_experiment.py',
    REPO/'experiments/autoencoder-program/experiments/E0003/run_experiment.py',
    REPO/'experiments/autoencoder-program/experiments/E0004/run_experiment.py',
    REPO/'analysis/atom_tables/autoencoder/evaluate_decoding.py',
    REPO/'analysis/atom_tables/autoencoder/test_parent_scorer.py',
    REPO/'analysis/atom_tables/autoencoder/train.py',
    REPO/'QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py',
    DATA/'artifact-manifest.json', DATA/'links.bin',
    ARCHIVE/'E0033/attempt-01/artifact-manifest.json', ARCHIVE/'E0038/attempt-01/artifact-manifest.json', ARCHIVE/'E0042/attempt-01/artifact-manifest.json', ARCHIVE/'E0044/attempt-01/artifact-manifest.json', ARCHIVE/'E0047/attempt-01/artifact-manifest.json', ARCHIVE/'E0048/attempt-01/artifact-manifest.json', ARCHIVE/'E0050/attempt-01/artifact-manifest.json', ARCHIVE/'E0051/attempt-01/artifact-manifest.json', ARCHIVE/'E0052/attempt-01/artifact-manifest.json', ARCHIVE/'E0055/attempt-01/artifact-manifest.json', ARCHIVE/'E0053/attempt-01/artifact-manifest.json', ARCHIVE/'E0056/attempt-01/artifact-manifest.json', ARCHIVE/'E0057/attempt-01/artifact-manifest.json', ARCHIVE/'E0058/attempt-01/artifact-manifest.json', ARCHIVE/'E0061/attempt-01/artifact-manifest.json', ARCHIVE/'E0062/attempt-01/artifact-manifest.json', ARCHIVE/'E0063/attempt-01/artifact-manifest.json',
    HERE.parent/'E0053/plan.md', HERE.parent/'E0053/run_experiment.py', HERE.parent/'E0053/result.md', HERE.parent/'E0056/plan.md', HERE.parent/'E0056/run_experiment.py', HERE.parent/'E0056/launch.py', HERE.parent/'E0056/seal.py', HERE.parent/'E0056/verify_seal.py', HERE.parent/'E0056/result.md', HERE.parent/'E0057/result.md',
    HERE.parent.parent/'README.md',
]

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path=pathlib.Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    if SMOKE: obj={'non_evidential':True,**obj} if isinstance(obj,dict) else {'non_evidential':True,'rows':obj}
    data=(json.dumps(obj,indent=2,sort_keys=True)+'\n').encode()
    with path.open('wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())

def ensure_storage():
    OUT.mkdir(parents=True,exist_ok=True)
    root=OUT.resolve(strict=True); vol=pathlib.Path('/Volumes/Causal Set Silo').resolve(strict=True); assert os.path.ismount(vol)
    assert root.is_relative_to(vol) and os.stat(root).st_dev==os.stat(vol).st_dev
    assert os.stat(root).st_dev!=os.stat(REPO).st_dev
    probe=root/f'.probe-{os.getpid()}'; payload=os.urandom(4096)
    with probe.open('xb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
    assert probe.read_bytes()==payload   # create, write, fsync, read-back; the probe file is left in place (nothing is deleted under the attempt directory)
    free=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
    assert free>=1024*1024*1024, free
    return {'volume':str(vol),'archive_root':str(root),'device':os.stat(root).st_dev,'checkout_device':os.stat(REPO).st_dev,'free_bytes':free,'run_artifact_cap_bytes':1024*1024*1024}

def clock_start():
    p=BASE/'run_clock.json'
    if not p.exists(): write_json(p,{'wall_start_epoch':time.time(),'utc_start':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'kill_after_seconds':LIMIT_SECONDS})
    return json.loads(p.read_text())['wall_start_epoch']

def clock_stage_end(stage, stage_start, rc):
    p=BASE/'run_clock.json'; c=json.loads(p.read_text()); now=time.time()
    c.setdefault('stages',[]).append({'stage':stage,'stage_start_epoch':stage_start,'stage_end_epoch':now,'stage_seconds':now-stage_start,'exit_code':rc,'elapsed_since_clock_start':now-c['wall_start_epoch']})
    c['last_update_epoch']=now; c['last_update_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now)); c['elapsed_since_clock_start']=now-c['wall_start_epoch']; c['sum_stage_seconds']=sum(s['stage_seconds'] for s in c['stages'])
    write_json(p,c)

def env_for(label):
    cache=BASE/'cache'; tmp=BASE/'tmp'
    for p in (cache/'torch',cache/'xdg',cache/'mpl',cache/'pycache',tmp,BASE/'logs'): p.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update({'TMPDIR':str(tmp),'TEMP':str(tmp),'TMP':str(tmp),'TORCH_HOME':str(cache/'torch'),'XDG_CACHE_HOME':str(cache/'xdg'),'MPLCONFIGDIR':str(cache/'mpl'),'PYTHONPYCACHEPREFIX':str(cache/'pycache'),'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'})
    if SMOKE: env['E0071_SMOKE']='1'
    return env

def metadata(label, mode, seed, cmd, env, start_epoch, pre_suffix=''):
    locks_extra=[DATA2/'artifact-manifest.json',DATA2/'links.bin',DATA3/'artifact-manifest.json',DATA3/'links.bin'] if mode in ('preflight','fit','score') else []
    snapshot=BASE/'launch-records'/label/'source-snapshots'; snapshot.mkdir(parents=True,exist_ok=False)
    sources=[HERE/'run_experiment.py',HERE/'plan.md',HERE/'launch.py',HERE/'seal.py',HERE/'verify_seal.py',HERE/'analysis_extra.py',HERE/'pipeline.py',HERE/'build_runner.py',HERE/'check_digests.py']
    for src in sources: shutil.copyfile(src,snapshot/src.name)
    locks=[]
    for p in LOCKS+locks_extra:
        p=pathlib.Path(p); b=p.read_bytes(); locks.append({'path':str(p),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
    ver=subprocess.run([str(PYTHON),'-B','-c','import sys,torch,numpy,yaml;print(sys.version);print("torch",torch.__version__);print("numpy",numpy.__version__);print("yaml",yaml.__version__)'],cwd=REPO,env=env,text=True,capture_output=True,check=True).stdout
    freeze=subprocess.run([str(PYTHON),'-B','-m','pip','freeze'],cwd=REPO,env=env,text=True,capture_output=True,check=True).stdout
    (BASE/'launch-records'/label/'pip-freeze.txt').write_text(freeze)
    source_files=[{'path':str(p),'snapshot':str(snapshot/p.name),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in sources]
    gate_files=[BASE/f'preflight{pre_suffix}/loaded_state_gate.json',BASE/f'preflight{pre_suffix}/resume_gate.json',BASE/f'preflight{pre_suffix}/full_pool_gate.json',BASE/f'preflight{pre_suffix}/pool_gate.json',BASE/f'preflight{pre_suffix}/dual_checks.json',BASE/f'preflight{pre_suffix}/closure_input_gate.json',*[BASE/f'preflight{pre_suffix}/{s}/optimizer_gate.json' for s in (7,17)]] if mode in ('fit','score') else []
    rec={'experiment_id':'E0071','attempt':'attempt-01','smoke_non_evidential':SMOKE,'label':label,'mode':mode,'seed':seed,'plan_sha256':PLAN_SHA,'base_commit':BASE_COMMIT,'launch_head_commit':subprocess.run(['git','rev-parse','HEAD'],cwd=REPO,text=True,capture_output=True).stdout.strip(),'launch_commit':LAUNCH_COMMIT,'source_files':source_files,'dependency_digests':locks,'prior_gate_digests':[{'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in gate_files],'environment':{'executable':str(PYTHON),'versions':ver,'platform':platform.platform(),'environment':{k:env[k] for k in ('TMPDIR','TEMP','TMP','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','PYTHONPYCACHEPREFIX','PYTHONDONTWRITEBYTECODE','PYTHONUNBUFFERED','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')},'pip_freeze_sha256':sha(BASE/'launch-records'/label/'pip-freeze.txt')},'command_argv':cmd,'working_directory':str(REPO),'launcher_executable':sys.executable,'launcher_argv':sys.argv,'start_epoch':start_epoch,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    write_json(BASE/'launch-records'/label/'launch.json',rec)

def command(label, mode, seed, start_epoch, sufs=None):
    cmd=[str(PYTHON),'-B',str(HERE/'run_experiment.py'),'--mode='+mode,'--main-checkout='+str(REPO),'--archive-root='+str(ARCHIVE),'--output='+str(BASE),'--data-dir='+str(DATA),'--data-dir2='+str(DATA2),'--data2-manifest-sha='+sha(DATA2/'artifact-manifest.json'),'--data-dir3='+str(DATA3),'--data3-manifest-sha='+sha(DATA3/'artifact-manifest.json'),'--start-epoch='+str(start_epoch),'--pool-workers=4','--launch-label='+label]
    if sufs: cmd+=['--pre-suffix='+sufs['pre'],'--fit-suffix-7='+sufs['7'],'--fit-suffix-17='+sufs['17']]
    if seed is not None: cmd+=['--seed='+str(seed)]
    return cmd

def unique_label(label):
    n=1
    while (BASE/'launch-records'/label).exists() or (BASE/'logs'/f'{label}.log').exists():
        n+=1; label=f'{label.rsplit("-retry",1)[0]}-retry-{n:02d}'
    return label

def run_one(label, mode, seed, start_epoch, remaining, sufs=None):
    prepare_started=time.monotonic()
    label=unique_label(label)
    env=env_for(label); cmd=command(label,mode,seed,start_epoch,sufs); metadata(label,mode,seed,cmd,env,start_epoch,(sufs or {}).get('pre',''))
    remaining=max(0.1,remaining-(time.monotonic()-prepare_started))
    log=(BASE/'logs'/f'{label}.log').open('wb')
    proc=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try: rc=proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
        rc=124
    finally: log.close()
    write_json(BASE/'launch-records'/label/'exit.json',{'exit_code':rc,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'elapsed_since_clock_start':time.time()-start_epoch})
    return rc

def run_fit_pair(start_epoch, remaining, sufs):
    prepare_started=time.monotonic()
    prepared=[]
    for seed in (7,17):
        label=unique_label(f'fit-seed-{seed}'); env=env_for(label); cmd=command(label,'fit',seed,start_epoch,sufs); metadata(label,'fit',seed,cmd,env,start_epoch,sufs['pre']); log=(BASE/'logs'/f'{label}.log').open('wb'); p=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); prepared.append((label,p,log))
    deadline=time.monotonic()+max(0.1,remaining-(time.monotonic()-prepare_started)); failures=[]
    for label,p,log in prepared:
        try: rc=p.wait(timeout=max(0.1,deadline-time.monotonic()))
        except subprocess.TimeoutExpired:
            for _,other,_ in prepared:
                if other.poll() is None: os.killpg(other.pid,signal.SIGTERM)
            for _,other,_ in prepared:
                if other.poll() is None:
                    try: other.wait(timeout=30)
                    except subprocess.TimeoutExpired: os.killpg(other.pid,signal.SIGKILL); other.wait()
            rc=124
        log.close(); write_json(BASE/'launch-records'/label/'exit.json',{'exit_code':rc,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'elapsed_since_clock_start':time.time()-start_epoch})
        if rc: failures.append((label,rc))
    return 0 if not failures else 1

def ok_labels(prefix):
    """Labels of earlier launches of this stage that exited 0, oldest first."""
    out=[]
    for d in sorted((BASE/'launch-records').glob(prefix+'*'),key=lambda p:p.stat().st_mtime):
        e=d/'exit.json'
        if e.exists() and json.loads(e.read_text())['exit_code']==0: out.append(d.name)
    return out

def suffix_of(label): return label[label.index('-retry'):] if '-retry' in label else ''

def accepted_preflight():
    labels=[l for l in ok_labels('preflight')]; assert labels,'no successful preflight launch'
    return suffix_of(labels[-1])

def assert_preflight(suf):
    p=BASE/f'preflight{suf}'; g=lambda n:{k:v for k,v in json.loads((p/n).read_text()).items() if k!='non_evidential'}; eq=g('loaded_state_gate.json'); rsg=g('resume_gate.json'); fg=g('full_pool_gate.json'); pg=g('pool_gate.json'); dual=g('dual_checks.json')
    assert set(eq)=={'7','17'} and all(x['passed'] for x in eq.values()) and set(fg)=={'7','17'} and all(x['passed'] for x in fg.values())
    assert all(v['passed'] for k,v in pg.items() if isinstance(v,dict)) and pg['use_pool_for_scoring']
    assert set(rsg)=={'7','17'} and all(x['passed'] for x in rsg.values())
    assert dual['all_passed']
    for seed in (7,17): assert json.loads((p/str(seed)/'cache_prefix_gate.json').read_text())['passed']
    assert g('closure_input_gate.json')['passed']
    for seed in (7,17): assert json.loads((p/str(seed)/'optimizer_gate.json').read_text())['passed']

def accepted_fit(seed):
    labels=ok_labels(f'fit-seed-{seed}'); assert labels,f'no successful fit launch for seed {seed}'
    return suffix_of(labels[-1])

def assert_fits(sufs):
    assert_preflight(sufs['pre'])
    for seed in (7,17):
        s=sufs[str(seed)]
        assert json.loads((BASE/str(seed)/f'fit_done{s}.json').read_text())['seed']==seed
        assert json.loads((BASE/str(seed)/f'fit{s}/identity_checks.json').read_text())['all_passed']

def main():
    global BASE,SMOKE
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=('preflight','fit','score')); ap.add_argument('--smoke',action='store_true'); args=ap.parse_args()
    SMOKE=args.smoke; storage=ensure_storage()
    if SMOKE: BASE=OUT/'smoke-test'; BASE.mkdir(parents=True,exist_ok=True)
    start=clock_start(); write_json(BASE/f'storage-preflight-{args.stage}-{int(time.time())}.json',storage)
    remaining=LIMIT_SECONDS-(time.time()-start)
    if remaining<=0: raise SystemExit('E0071 11h50m run-stage deadline expired')
    stage_start=time.time()
    if args.stage=='fit':
        sufs={'pre':accepted_preflight()}; sufs['7']=''; sufs['17']=''; assert_preflight(sufs['pre']); rc=run_fit_pair(start,remaining,sufs)
    elif args.stage=='score':
        sufs={'pre':accepted_preflight(),'7':accepted_fit(7),'17':accepted_fit(17)}; assert_fits(sufs); rc=run_one(args.stage,args.stage,None,start,remaining,sufs)
    else: rc=run_one(args.stage,args.stage,None,start,remaining)
    clock_stage_end(args.stage,stage_start,rc)
    raise SystemExit(rc)

if __name__=='__main__': main()
