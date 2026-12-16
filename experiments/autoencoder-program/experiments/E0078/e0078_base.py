"""E0078 shared base (derived from E0077's committed e0077_base.py, fff1a2ee...). Loads E0078's runner (built by build_runner.py from E0077's runner 4a76febd..., itself E0076's, E0075's, E0073 attempt-02's, E0072's, H0001 attempt-02's and E0071's)
as a module and supplies the paths and constants. Every E0078 stage (provenance, preflight, score, analyse) imports this file."""
import argparse, hashlib, importlib.util, json, os, shutil, sys, time, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent                    # experiments/autoencoder-program/experiments/E0078
PROG = HERE.parents[1]                                    # experiments/autoencoder-program
REPO = HERE.parents[3]
E71 = PROG / 'experiments/E0071'
E73 = PROG / 'experiments/E0073/attempt-02'               # E0073's committed attempt-02 sources (the base of this record, read-only)
H1 = PROG / 'experiments/H0001/attempt-02'                # H0001's committed sources (read-only base)
ARCHIVE = Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0078/attempt-01'
H1OUT = ARCHIVE / 'H0001/attempt-02'                      # sealed H0001 record (read-only inputs: host grids and the historical shim)
SHIM = H1OUT / 'historical-shim'                          # analysis/ is absent on this host; H0001's shim holds the five historical modules (read-only)
DATA = ARCHIVE / 'data/train-extra-01'; DATA2 = ARCHIVE / 'data/train-extra-02'; DATA3 = ARCHIVE / 'data/train-extra-03'
PY = REPO / 'QuantumGravPy/.venv-intel/bin/python'
PLAN = HERE / 'plan.md'
PLAN_SHA = '83cb918ac81440d7f35db0e44527f2fb53fa0f9e6dd4523413fc03923e7f7a73'
LAUNCH_COMMIT = '34ca614c013fdb79e1e4cc4109209f4b774c039b'
E77 = PROG / 'experiments/E0077'                          # E0077's committed sources (commit 380c45c; the base of this record, read-only)
E77_SRC = {'e0077_base.py': 'fff1a2ee14be840d2ba72c3fb2e7610f8ac4f20fa9c9db690bce68a775a9c337', 'build_runner.py': '8dc1e2187598adc44bcde1d4aff3cf17c16fa757caa60553f929f50632f972c3', 'run_experiment.py': '4a76febdd0e30cb71821d9fc31e406314e9023bc29381d2a74b0ccdffb268948',
           'e0077.py': '60d74c534f5fc5c4045bd66b0a9c380837c0ae007aacb908a331eba62378483d', 'analysis_extra.py': '83b87bdadedeab43579a7d1c2cdce2a34570be6ccafce914389a35a4aa9f747b', 'pipeline.py': '00652c5ec4a7100e1757b462c5c4eae694086261fcd5a7f58bf1c06f6eaaca7c',
           'seal.py': '6740716d34a9fc5da7b4f8851a9754765847807da0377ffe5c3666774a0757d7', 'verify_seal.py': 'be85524fb0fd9583fd15d0305b191c24b062f0a05af0eaf2303e881122eeccdc'}
E71_SRC = {'run_experiment.py': 'a500c7d9', 'pipeline.py': '7c35a69a', 'launch.py': '74764277', 'seal.py': 'd676221e',
           'verify_seal.py': '082bdd11', 'analysis_extra.py': 'd63b80ae', 'build_runner.py': 'cce7d20b', 'check_digests.py': 'e180caed'}
H1_SRC = {'h0001_base.py': '8bfbf122', 'build_runner.py': '50fc9d76', 'run_experiment.py': 'cb0c7210', 'h0001.py': 'de991a97', 'pipeline.py': 'abfc4ad2', 'seal.py': '8b5834e1', 'verify_seal.py': 'e2c01bcd'}
SHIM_SHA = {'analysis/atom_tables/autoencoder/evaluate_decoding.py': 'c89c83463c856b0da936259e5ad24d09a65b6a69d747c0e0ed8d607b82885f1f',
            'analysis/atom_tables/autoencoder/test_parent_scorer.py': '50b967974abb70c6b35072d1f565a62449386cc5172d173d789c8c8c497a08e4',
            'analysis/atom_tables/autoencoder/train.py': 'ffa73e256c91bc68caa829e16e0f47399c276710e6c12f3b28c8078e1014655b',
            'analysis/atom_tables/run.py': 'd296788b462468c96b2fc61f610eb39a39db98714282c88e3ad166bc5a21a152',
            'analysis/birth_position_prefix/evaluate.py': 'b08b10efaf056b955c231271ab0e0ce28462856fd68277b423b2f394d62562ce'}
SOURCES = ('e0078_base.py', 'build_runner.py', 'run_experiment.py', 'e0078.py', 'analysis_extra.py', 'pipeline.py', 'seal.py', 'verify_seal.py')


def smoke_dir(): return OUT / os.environ.get('E0078_SMOKE_DIR', 'smoke-test')   # the smoke directory (a repaired smoke run uses a new E0078_SMOKE_DIR name)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_inputs():
    """Plan digest, E0077 source digests (full, from the plan), E0071 and H0001 source digests (prefixes), shim digests, and that the runner was built from E0077's by build_runner.py."""
    assert sha(PLAN) == PLAN_SHA, 'plan digest'
    for f, d in E77_SRC.items(): assert sha(E77 / f) == d, ('E0077 base source', f)
    got = {f: sha(E71 / f) for f in E71_SRC}
    for f, p in E71_SRC.items(): assert got[f].startswith(p), (f, got[f])
    for f, p in H1_SRC.items(): assert sha(H1 / f).startswith(p), (f, sha(H1 / f))
    for rel, d in SHIM_SHA.items(): assert sha(SHIM / rel) == d, rel
    return got


def load_runner(out, label):
    """Import E0078's run_experiment.py. Its setup() asserts that out/launch-records/<label>/source-snapshots/run_experiment.py equals the executed runner, so the snapshot is written here first (copy, never moved)."""
    snap = Path(out) / 'launch-records' / label / 'source-snapshots'; snap.mkdir(parents=True, exist_ok=True)
    tgt = snap / 'run_experiment.py'
    if not tgt.exists(): shutil.copyfile(HERE / 'run_experiment.py', tgt)
    assert sha(tgt) == sha(HERE / 'run_experiment.py')
    spec = importlib.util.spec_from_file_location('e0078_runner', HERE / 'run_experiment.py')
    R = importlib.util.module_from_spec(spec); sys.modules['e0078_runner'] = R; spec.loader.exec_module(R)
    return R


def runner_args(out, label, pool_workers=4):
    return SimpleNamespace(mode='e0078', seed=None, main_checkout=SHIM, archive_root=ARCHIVE, output=Path(out), data_dir=DATA,
                           data_dir2=DATA2, data2_manifest_sha=sha(DATA2 / 'artifact-manifest.json'), data_dir3=DATA3,
                           data3_manifest_sha=sha(DATA3 / 'artifact-manifest.json'), start_epoch=None, pool_workers=pool_workers,
                           launch_label=label, pre_suffix='', fit_suffix_7='', fit_suffix_17='')


def peak_rss_mib():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == 'darwin' else r / 1024   # macOS reports bytes
