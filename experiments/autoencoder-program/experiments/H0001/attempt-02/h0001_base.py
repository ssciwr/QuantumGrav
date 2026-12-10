"""H0001 attempt-02: shared base. Loads E0071's committed runner unchanged (digest asserted) as a module and supplies the
host-bridge paths. Every H0001 stage (S arm, preflight, T-arm fit, score) imports this file.

Why import instead of copy: E0071's runner resolves its own plan, generator and historical records relative to its own
folder (HERE, AUDIT, GEN_PATH), and asserts their digests. Importing it from its committed location keeps every one of
those checks active unchanged. H0001 changes only module constants and adds its own functions on top.
"""
import argparse, hashlib, importlib.util, json, os, shutil, sys, time, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent                    # experiments/H0001/attempt-02
PROG = HERE.parents[2]                                    # experiments/autoencoder-program
REPO = HERE.parents[4]
E71 = PROG / 'experiments/E0071'
ARCHIVE = Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'H0001/attempt-02'
SHIM = OUT / 'historical-shim'                            # analysis/ is absent on this host; the shim holds the five historical modules (digests = B0000 manifest)
DATA = ARCHIVE / 'data/train-extra-01'; DATA2 = ARCHIVE / 'data/train-extra-02'; DATA3 = ARCHIVE / 'data/train-extra-03'
PY = REPO / 'QuantumGravPy/.venv-intel/bin/python'
PLAN = PROG / 'experiments/H0001/plan.md'
PLAN_SHA = '1cbcb79e86be00f06e64b378e9a8c42685add8d434c14b174afb3feae13577b5'
LAUNCH_COMMIT = '324a719'
E71_SRC = {'run_experiment.py': 'a500c7d9', 'pipeline.py': '7c35a69a', 'launch.py': '74764277', 'seal.py': 'd676221e',
           'verify_seal.py': '082bdd11', 'analysis_extra.py': 'd63b80ae', 'build_runner.py': 'cce7d20b', 'check_digests.py': 'e180caed'}
SHIM_SHA = {'analysis/atom_tables/autoencoder/evaluate_decoding.py': 'c89c83463c856b0da936259e5ad24d09a65b6a69d747c0e0ed8d607b82885f1f',
            'analysis/atom_tables/autoencoder/test_parent_scorer.py': '50b967974abb70c6b35072d1f565a62449386cc5172d173d789c8c8c497a08e4',
            'analysis/atom_tables/autoencoder/train.py': 'ffa73e256c91bc68caa829e16e0f47399c276710e6c12f3b28c8078e1014655b',
            'analysis/atom_tables/run.py': 'd296788b462468c96b2fc61f610eb39a39db98714282c88e3ad166bc5a21a152',
            'analysis/birth_position_prefix/evaluate.py': 'b08b10efaf056b955c231271ab0e0ce28462856fd68277b423b2f394d62562ce'}


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_inputs():
    """Plan digest, E0071 source digests (prefixes as named in the plan), shim digests."""
    assert sha(PLAN) == PLAN_SHA, 'plan digest'
    got = {f: sha(E71 / f) for f in E71_SRC}
    for f, p in E71_SRC.items(): assert got[f].startswith(p), (f, got[f])
    for rel, d in SHIM_SHA.items(): assert sha(SHIM / rel) == d, rel
    return got


def load_runner(out, label):
    """Import H0001's run_experiment.py (built from E0071's by build_runner.py). Its setup() asserts that out/launch-records/<label>/source-snapshots/run_experiment.py
    equals the executed runner, so the snapshot is written here first (copy, never moved)."""
    snap = Path(out) / 'launch-records' / label / 'source-snapshots'; snap.mkdir(parents=True, exist_ok=True)
    tgt = snap / 'run_experiment.py'
    if not tgt.exists(): shutil.copyfile(HERE / 'run_experiment.py', tgt)
    assert sha(tgt) == sha(HERE / 'run_experiment.py')
    spec = importlib.util.spec_from_file_location('h0001_runner', HERE / 'run_experiment.py')
    R = importlib.util.module_from_spec(spec); sys.modules['h0001_runner'] = R; spec.loader.exec_module(R)
    return R


def runner_args(out, label, pool_workers=4):
    return SimpleNamespace(mode='h0001', seed=None, main_checkout=SHIM, archive_root=ARCHIVE, output=Path(out), data_dir=DATA,
                           data_dir2=DATA2, data2_manifest_sha=sha(DATA2 / 'artifact-manifest.json'), data_dir3=DATA3,
                           data3_manifest_sha=sha(DATA3 / 'artifact-manifest.json'), start_epoch=None, pool_workers=pool_workers,
                           launch_label=label, pre_suffix='', fit_suffix_7='', fit_suffix_17='')


def peak_rss_mib():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == 'darwin' else r / 1024   # macOS reports bytes
