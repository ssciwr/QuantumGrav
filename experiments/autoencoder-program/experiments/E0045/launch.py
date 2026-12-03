"""Launch E0045 phases with per-launch provenance and one cumulative kill deadline."""
import argparse, hashlib, importlib.metadata, json, os, pathlib, platform, shutil, signal, subprocess, sys, time

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parents[3]
ARCHIVE = pathlib.Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0045/attempt-01'
DATA = ARCHIVE / 'data/train-extra-01'
DATA2 = ARCHIVE / 'data/train-extra-02'
PYTHON = REPO / '.venv/bin/python'
LIMIT_SECONDS = 4 * 60 * 60 + 50 * 60
LOCKS = [
    HERE/'plan.md', HERE/'run_experiment.py', HERE/'launch.py', HERE/'seal.py', HERE/'verify_seal.py',
    HERE.parent/'E0044/plan.md', HERE.parent/'E0044/run_experiment.py', HERE.parent/'E0044/launch.py', HERE.parent/'E0044/seal.py', HERE.parent/'E0044/verify_seal.py', HERE.parent/'E0042/plan.md', HERE.parent/'E0042/run_experiment.py', HERE.parent/'E0042/launch.py', HERE.parent/'E0042/seal.py', HERE.parent/'E0042/verify_seal.py', HERE.parent/'E0043/plan.md', HERE.parent/'E0043/run_experiment.py', HERE.parent/'E0043/launch.py', HERE.parent/'E0043/seal.py', HERE.parent/'E0043/verify_seal.py',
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
    ARCHIVE/'E0033/attempt-01/artifact-manifest.json', ARCHIVE/'E0038/attempt-01/artifact-manifest.json', ARCHIVE/'E0042/attempt-01/artifact-manifest.json', ARCHIVE/'E0044/attempt-01/artifact-manifest.json',
]

def sha(path):
    h=hashlib.sha256()
    with pathlib.Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()

def write_json(path, obj):
    path=pathlib.Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(obj,indent=2,sort_keys=True)+'\n').encode()
    with path.open('wb') as f: f.write(data); f.flush(); os.fsync(f.fileno())

def ensure_storage():
    root=OUT.resolve(strict=True); vol=pathlib.Path('/Volumes/Causal Set Silo').resolve(strict=True)
    assert root.is_relative_to(vol) and os.stat(root).st_dev==os.stat(vol).st_dev
    assert os.stat(root).st_dev!=os.stat(REPO).st_dev
    probe=root/f'.probe-{os.getpid()}'; payload=os.urandom(4096)
    with probe.open('xb') as f: f.write(payload); f.flush(); os.fsync(f.fileno())
    assert probe.read_bytes()==payload; probe.unlink()  # create, write, fsync, read-back, remove (own probe file only)
    free=os.statvfs(root).f_bavail*os.statvfs(root).f_frsize
    assert free>=500*1024*1024, free
    return {'volume':str(vol),'archive_root':str(root),'device':os.stat(root).st_dev,'checkout_device':os.stat(REPO).st_dev,'free_bytes':free,'run_artifact_cap_bytes':500*1024*1024}

def clock_start():
    p=OUT/'run_clock.json'
    if not p.exists(): write_json(p,{'wall_start_epoch':time.time(),'utc_start':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'kill_after_seconds':LIMIT_SECONDS})
    return json.loads(p.read_text())['wall_start_epoch']

def clock_stage_end(stage, stage_start, rc):
    p=OUT/'run_clock.json'; c=json.loads(p.read_text()); now=time.time()
    c.setdefault('stages',[]).append({'stage':stage,'stage_start_epoch':stage_start,'stage_end_epoch':now,'stage_seconds':now-stage_start,'exit_code':rc,'elapsed_since_clock_start':now-c['wall_start_epoch']})
    c['last_update_epoch']=now; c['last_update_utc']=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime(now)); c['elapsed_since_clock_start']=now-c['wall_start_epoch']; c['sum_stage_seconds']=sum(s['stage_seconds'] for s in c['stages'])
    write_json(p,c)

def env_for(label):
    cache=OUT/'cache'; tmp=OUT/'tmp'
    for p in (cache/'torch',cache/'xdg',cache/'mpl',cache/'pycache',tmp,OUT/'logs'): p.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy()
    env.update({'TMPDIR':str(tmp),'TEMP':str(tmp),'TMP':str(tmp),'TORCH_HOME':str(cache/'torch'),'XDG_CACHE_HOME':str(cache/'xdg'),'MPLCONFIGDIR':str(cache/'mpl'),'PYTHONPYCACHEPREFIX':str(cache/'pycache'),'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1'})
    return env

def metadata(label, mode, seed, cmd, env, start_epoch):
    locks_extra=[DATA2/'artifact-manifest.json',DATA2/'links.bin'] if mode in ('preflight','fit','score') else []
    snapshot=OUT/'launch-records'/label/'source-snapshots'; snapshot.mkdir(parents=True,exist_ok=False)
    sources=[HERE/'run_experiment.py',HERE/'plan.md',HERE/'launch.py',HERE/'seal.py',HERE/'verify_seal.py']
    for src in sources: shutil.copyfile(src,snapshot/src.name)
    shutil.copyfile(HERE/'run_experiment.py',OUT/'launch-run_experiment.py')
    shutil.copyfile(HERE/'plan.md',OUT/'launch-plan.md')
    locks=[]
    for p in LOCKS+locks_extra:
        p=pathlib.Path(p); b=p.read_bytes(); locks.append({'path':str(p),'size_bytes':len(b),'sha256':hashlib.sha256(b).hexdigest()})
    ver=subprocess.run([str(PYTHON),'-B','-c','import sys,torch,numpy,yaml;print(sys.version);print("torch",torch.__version__);print("numpy",numpy.__version__);print("yaml",yaml.__version__)'],cwd=REPO,env=env,text=True,capture_output=True,check=True).stdout
    freeze=subprocess.run([str(PYTHON),'-B','-m','pip','freeze'],cwd=REPO,env=env,text=True,capture_output=True,check=True).stdout
    (OUT/'launch-records'/label/'pip-freeze.txt').write_text(freeze)
    source_files=[{'path':str(p),'snapshot':str(snapshot/p.name),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in sources]
    gate_files=[OUT/'preflight/equivalence_gate.json',OUT/'preflight/full_pool_gate.json',OUT/'preflight/pool_gate.json',OUT/'preflight/dual_checks.json',*[OUT/f'preflight/{s}/optimizer_gate.json' for s in (7,17)]] if mode in ('fit','score') else []
    rec={'experiment_id':'E0045','attempt':'attempt-01','label':label,'mode':mode,'seed':seed,'plan_sha256':'b210c4cb8cdc13ac1b61a6f9a9e60d0b08e790919a5978bff7dfaff0447c09ea','base_commit':'197d2c6','launch_head_commit':subprocess.run(['git','rev-parse','HEAD'],cwd=REPO,text=True,capture_output=True).stdout.strip(),'source_files':source_files,'dependency_digests':locks,'prior_gate_digests':[{'path':str(p),'size_bytes':p.stat().st_size,'sha256':sha(p)} for p in gate_files],'environment':{'executable':str(PYTHON),'versions':ver,'platform':platform.platform(),'environment':{k:env[k] for k in ('TMPDIR','TEMP','TMP','TORCH_HOME','XDG_CACHE_HOME','MPLCONFIGDIR','PYTHONPYCACHEPREFIX','PYTHONDONTWRITEBYTECODE','PYTHONUNBUFFERED','OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS')},'pip_freeze_sha256':sha(OUT/'launch-records'/label/'pip-freeze.txt')},'command_argv':cmd,'working_directory':str(REPO),'launcher_executable':sys.executable,'launcher_argv':sys.argv,'start_epoch':start_epoch,'created_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
    write_json(OUT/'launch-records'/label/'launch.json',rec)

def command(mode, seed, start_epoch):
    cmd=[str(PYTHON),'-B',str(HERE/'run_experiment.py'),'--mode',mode,'--main-checkout',str(REPO),'--archive-root',str(ARCHIVE),'--output',str(OUT),'--data-dir',str(DATA),'--data-dir2',str(DATA2),'--data2-manifest-sha',sha(DATA2/'artifact-manifest.json'),'--start-epoch',str(start_epoch),'--pool-workers','4']
    if seed is not None: cmd+=['--seed',str(seed)]
    return cmd

def unique_label(label):
    n=1
    while (OUT/'launch-records'/label).exists() or (OUT/'logs'/f'{label}.log').exists():
        n+=1; label=f'{label.rsplit("-retry",1)[0]}-retry-{n:02d}'
    return label

def run_one(label, mode, seed, start_epoch, remaining):
    prepare_started=time.monotonic()
    label=unique_label(label)
    env=env_for(label); cmd=command(mode,seed,start_epoch); metadata(label,mode,seed,cmd,env,start_epoch)
    remaining=max(0.1,remaining-(time.monotonic()-prepare_started))
    log=(OUT/'logs'/f'{label}.log').open('wb')
    proc=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    try: rc=proc.wait(timeout=remaining)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid,signal.SIGTERM)
        try: proc.wait(timeout=30)
        except subprocess.TimeoutExpired: os.killpg(proc.pid,signal.SIGKILL); proc.wait()
        rc=124
    finally: log.close()
    write_json(OUT/'launch-records'/label/'exit.json',{'exit_code':rc,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'elapsed_since_clock_start':time.time()-start_epoch})
    return rc

def run_fit_pair(start_epoch, remaining):
    prepare_started=time.monotonic()
    prepared=[]
    for seed in (7,17):
        label=unique_label(f'fit-seed-{seed}'); env=env_for(label); cmd=command('fit',seed,start_epoch); metadata(label,'fit',seed,cmd,env,start_epoch); log=(OUT/'logs'/f'{label}.log').open('wb'); p=subprocess.Popen(cmd,cwd=REPO,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True); prepared.append((label,p,log))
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
        log.close(); write_json(OUT/'launch-records'/label/'exit.json',{'exit_code':rc,'finished_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'elapsed_since_clock_start':time.time()-start_epoch})
        if rc: failures.append((label,rc))
    return 0 if not failures else 1

def assert_preflight():
    p=OUT/'preflight'; eq=json.loads((p/'equivalence_gate.json').read_text()); fg=json.loads((p/'full_pool_gate.json').read_text()); pg=json.loads((p/'pool_gate.json').read_text()); dual=json.loads((p/'dual_checks.json').read_text())
    assert set(eq)=={'7','17'} and all(x['passed'] for x in eq.values()) and set(fg)=={'7','17'} and all(x['passed'] for x in fg.values())
    assert all(v['passed'] for k,v in pg.items() if isinstance(v,dict)) and pg['use_pool_for_scoring']
    assert dual['all_passed']
    for seed in (7,17): assert json.loads((p/str(seed)/'optimizer_gate.json').read_text())['passed']

def assert_fits():
    assert_preflight()
    for seed in (7,17):
        assert json.loads((OUT/str(seed)/'fit_done.json').read_text())['seed']==seed
        assert json.loads((OUT/str(seed)/'fit/identity_checks.json').read_text())['all_passed']

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=('preflight','fit','score')); args=ap.parse_args()
    storage=ensure_storage(); start=clock_start(); write_json(OUT/f'storage-preflight-{args.stage}-{int(time.time())}.json',storage)
    remaining=LIMIT_SECONDS-(time.time()-start)
    if remaining<=0: raise SystemExit('E0045 4h50m run-stage deadline expired')
    stage_start=time.time()
    if args.stage=='fit': assert_preflight(); rc=run_fit_pair(start,remaining)
    elif args.stage=='score': assert_fits(); rc=run_one(args.stage,args.stage,None,start,remaining)
    else: rc=run_one(args.stage,args.stage,None,start,remaining)
    clock_stage_end(args.stage,stage_start,rc)
    raise SystemExit(rc)

if __name__=='__main__': main()
