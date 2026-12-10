"""E0072 shared base (derived from H0001 attempt-02's h0001_base.py, 8bfbf122...). Loads E0072's runner (built by build_runner.py from H0001 attempt-02's
runner, itself E0071's) as a module and supplies the paths and constants. Every E0072 stage (provenance, preflight, fit, score, analyse) imports this file."""
import argparse, hashlib, importlib.util, json, os, shutil, sys, time, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent                    # experiments/autoencoder-program/experiments/E0072
PROG = HERE.parents[1]                                    # experiments/autoencoder-program
REPO = HERE.parents[3]
E71 = PROG / 'experiments/E0071'
H1 = PROG / 'experiments/H0001/attempt-02'                # H0001's committed sources (read-only base)
ARCHIVE = Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0072/attempt-01'
H1OUT = ARCHIVE / 'H0001/attempt-02'                      # sealed H0001 record (read-only inputs: host grids, T-arm grids and curves, historical shim)
SHIM = H1OUT / 'historical-shim'                          # analysis/ is absent on this host; H0001's shim holds the five historical modules (read-only)
DATA = ARCHIVE / 'data/train-extra-01'; DATA2 = ARCHIVE / 'data/train-extra-02'; DATA3 = ARCHIVE / 'data/train-extra-03'
PY = REPO / 'QuantumGravPy/.venv-intel/bin/python'
PLAN = HERE / 'plan.md'
PLAN_SHA = 'a9e104193d59b9f5db575e1ffe3d08be38c5aca539f50e7bd388a199da0600fe'
LAUNCH_COMMIT = 'ad52308a14847b268a909b23e3e89bf18c66e305'
E71_SRC = {'run_experiment.py': 'a500c7d9', 'pipeline.py': '7c35a69a', 'launch.py': '74764277', 'seal.py': 'd676221e',
           'verify_seal.py': '082bdd11', 'analysis_extra.py': 'd63b80ae', 'build_runner.py': 'cce7d20b', 'check_digests.py': 'e180caed'}
H1_SRC = {'h0001_base.py': '8bfbf122', 'build_runner.py': '50fc9d76', 'run_experiment.py': 'cb0c7210', 'h0001.py': 'de991a97', 'pipeline.py': 'abfc4ad2', 'seal.py': '8b5834e1', 'verify_seal.py': 'e2c01bcd'}
SHIM_SHA = {'analysis/atom_tables/autoencoder/evaluate_decoding.py': 'c89c83463c856b0da936259e5ad24d09a65b6a69d747c0e0ed8d607b82885f1f',
            'analysis/atom_tables/autoencoder/test_parent_scorer.py': '50b967974abb70c6b35072d1f565a62449386cc5172d173d789c8c8c497a08e4',
            'analysis/atom_tables/autoencoder/train.py': 'ffa73e256c91bc68caa829e16e0f47399c276710e6c12f3b28c8078e1014655b',
            'analysis/atom_tables/run.py': 'd296788b462468c96b2fc61f610eb39a39db98714282c88e3ad166bc5a21a152',
            'analysis/birth_position_prefix/evaluate.py': 'b08b10efaf056b955c231271ab0e0ce28462856fd68277b423b2f394d62562ce'}
SOURCES = ('e0072_base.py', 'build_runner.py', 'run_experiment.py', 'e0072.py', 'analysis_extra.py', 'pipeline.py', 'seal.py', 'verify_seal.py')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_inputs():
    """Plan digest, E0071 and H0001 source digests (prefixes as named in the plan), shim digests."""
    assert sha(PLAN) == PLAN_SHA, 'plan digest'
    got = {f: sha(E71 / f) for f in E71_SRC}
    for f, p in E71_SRC.items(): assert got[f].startswith(p), (f, got[f])
    for f, p in H1_SRC.items(): assert sha(H1 / f).startswith(p), (f, sha(H1 / f))
    for rel, d in SHIM_SHA.items(): assert sha(SHIM / rel) == d, rel
    return got


def load_runner(out, label):
    """Import E0072's run_experiment.py. Its setup() asserts that out/launch-records/<label>/source-snapshots/run_experiment.py equals the executed runner, so the snapshot is written here first (copy, never moved)."""
    snap = Path(out) / 'launch-records' / label / 'source-snapshots'; snap.mkdir(parents=True, exist_ok=True)
    tgt = snap / 'run_experiment.py'
    if not tgt.exists(): shutil.copyfile(HERE / 'run_experiment.py', tgt)
    assert sha(tgt) == sha(HERE / 'run_experiment.py')
    spec = importlib.util.spec_from_file_location('e0072_runner', HERE / 'run_experiment.py')
    R = importlib.util.module_from_spec(spec); sys.modules['e0072_runner'] = R; spec.loader.exec_module(R)
    return R


def runner_args(out, label, pool_workers=4):
    return SimpleNamespace(mode='e0072', seed=None, main_checkout=SHIM, archive_root=ARCHIVE, output=Path(out), data_dir=DATA,
                           data_dir2=DATA2, data2_manifest_sha=sha(DATA2 / 'artifact-manifest.json'), data_dir3=DATA3,
                           data3_manifest_sha=sha(DATA3 / 'artifact-manifest.json'), start_epoch=None, pool_workers=pool_workers,
                           launch_label=label, pre_suffix='', fit_suffix_7='', fit_suffix_17='')


def peak_rss_mib():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == 'darwin' else r / 1024   # macOS reports bytes
