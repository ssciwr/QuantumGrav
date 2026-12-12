"""E0073 shared base (derived from E0072's e0072_base.py, 5cec1286...). Loads E0073's runner (built by build_runner.py from E0072's runner 74f7b008..., itself H0001 attempt-02's, itself E0071's)
as a module and supplies the paths and constants. Every E0073 stage (provenance, preflight, fit, score, analyse) imports this file."""
import argparse, hashlib, importlib.util, json, os, shutil, sys, time, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent                    # experiments/autoencoder-program/experiments/E0073/attempt-02
PROG = HERE.parents[2]                                    # experiments/autoencoder-program
REPO = HERE.parents[4]
E71 = PROG / 'experiments/E0071'
E72 = PROG / 'experiments/E0072'                          # E0072's committed sources (the base of this record, read-only)
H1 = PROG / 'experiments/H0001/attempt-02'                # H0001's committed sources (read-only base)
ARCHIVE = Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0073/attempt-02'
H1OUT = ARCHIVE / 'H0001/attempt-02'                      # sealed H0001 record (read-only inputs: host grids, T-arm grids and curves, historical shim)
SHIM = H1OUT / 'historical-shim'                          # analysis/ is absent on this host; H0001's shim holds the five historical modules (read-only)
DATA = ARCHIVE / 'data/train-extra-01'; DATA2 = ARCHIVE / 'data/train-extra-02'; DATA3 = ARCHIVE / 'data/train-extra-03'
PY = REPO / 'QuantumGravPy/.venv-intel/bin/python'
PLAN = HERE.parent / 'plan.md'
PLAN_SHA = 'd3adaddda9ca21d175a6e3d31e56a1c62ea839c8bf2054a5db7bc110ffa65a21'
LAUNCH_COMMIT = '53d129d99b01f5b2e7c58d88ba1ed43913925619'
E71_SRC = {'run_experiment.py': 'a500c7d9', 'pipeline.py': '7c35a69a', 'launch.py': '74764277', 'seal.py': 'd676221e',
           'verify_seal.py': '082bdd11', 'analysis_extra.py': 'd63b80ae', 'build_runner.py': 'cce7d20b', 'check_digests.py': 'e180caed'}
E72_SRC = {'e0072_base.py': '5cec12867d38ddf79974ef8d8c41bc2bb5fd15ad839e4ac6cddd035a0eeb2069', 'build_runner.py': '5d615c8313c7c7808ff3d32dc9b454fea0616056f42841419b0d21f0b4ecc17a', 'run_experiment.py': '74f7b008dd6aa9ca28dbcd6960725df9e90072b7b684edbab0f07df9e9c3e76b',
           'e0072.py': '5e2d770363a602142ee623bda00c67d00b7300869fcebeccd9cfbab3dda446d2', 'analysis_extra.py': 'aa747bc7fd05c3a7e40dc7851f2b94a351bfe69df245d59810eb0e423f8cab7c', 'pipeline.py': '0977a9d05c0ea4d5b031242a231861d0f9dbea67f85beb129991f84c4294743a',
           'seal.py': 'ddb522500a0448a09593d894907af1ef82626d7644d1b9ce4203de6a693b32c2', 'verify_seal.py': 'b8f8351db3eac545fa703f5cd89a2a4a24463a7776fc7b42f45e2f5600b9e4d5'}
H1_SRC = {'h0001_base.py': '8bfbf122', 'build_runner.py': '50fc9d76', 'run_experiment.py': 'cb0c7210', 'h0001.py': 'de991a97', 'pipeline.py': 'abfc4ad2', 'seal.py': '8b5834e1', 'verify_seal.py': 'e2c01bcd'}
SHIM_SHA = {'analysis/atom_tables/autoencoder/evaluate_decoding.py': 'c89c83463c856b0da936259e5ad24d09a65b6a69d747c0e0ed8d607b82885f1f',
            'analysis/atom_tables/autoencoder/test_parent_scorer.py': '50b967974abb70c6b35072d1f565a62449386cc5172d173d789c8c8c497a08e4',
            'analysis/atom_tables/autoencoder/train.py': 'ffa73e256c91bc68caa829e16e0f47399c276710e6c12f3b28c8078e1014655b',
            'analysis/atom_tables/run.py': 'd296788b462468c96b2fc61f610eb39a39db98714282c88e3ad166bc5a21a152',
            'analysis/birth_position_prefix/evaluate.py': 'b08b10efaf056b955c231271ab0e0ce28462856fd68277b423b2f394d62562ce'}
SOURCES = ('e0073_base.py', 'build_runner.py', 'run_experiment.py', 'e0073.py', 'analysis_extra.py', 'pipeline.py', 'seal.py', 'verify_seal.py')


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_inputs():
    """Plan digest, E0072 source digests (full, from the plan), E0071 and H0001 source digests (prefixes), shim digests."""
    assert sha(PLAN) == PLAN_SHA, 'plan digest'
    for f, d in E72_SRC.items(): assert sha(E72 / f) == d, ('E0072 base source', f)
    got = {f: sha(E71 / f) for f in E71_SRC}
    for f, p in E71_SRC.items(): assert got[f].startswith(p), (f, got[f])
    for f, p in H1_SRC.items(): assert sha(H1 / f).startswith(p), (f, sha(H1 / f))
    for rel, d in SHIM_SHA.items(): assert sha(SHIM / rel) == d, rel
    return got


def load_runner(out, label):
    """Import E0073's run_experiment.py. Its setup() asserts that out/launch-records/<label>/source-snapshots/run_experiment.py equals the executed runner, so the snapshot is written here first (copy, never moved)."""
    snap = Path(out) / 'launch-records' / label / 'source-snapshots'; snap.mkdir(parents=True, exist_ok=True)
    tgt = snap / 'run_experiment.py'
    if not tgt.exists(): shutil.copyfile(HERE / 'run_experiment.py', tgt)
    assert sha(tgt) == sha(HERE / 'run_experiment.py')
    spec = importlib.util.spec_from_file_location('e0073_runner', HERE / 'run_experiment.py')
    R = importlib.util.module_from_spec(spec); sys.modules['e0073_runner'] = R; spec.loader.exec_module(R)
    return R


def runner_args(out, label, pool_workers=4):
    return SimpleNamespace(mode='e0073', seed=None, main_checkout=SHIM, archive_root=ARCHIVE, output=Path(out), data_dir=DATA,
                           data_dir2=DATA2, data2_manifest_sha=sha(DATA2 / 'artifact-manifest.json'), data_dir3=DATA3,
                           data3_manifest_sha=sha(DATA3 / 'artifact-manifest.json'), start_epoch=None, pool_workers=pool_workers,
                           launch_label=label, pre_suffix='', fit_suffix_7='', fit_suffix_17='')


def peak_rss_mib():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == 'darwin' else r / 1024   # macOS reports bytes
