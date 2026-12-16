"""E0077 shared base (derived from E0076's committed e0076_base.py, 99f492a3...). Loads E0077's runner (built by build_runner.py from E0076's runner 57a1625f..., itself E0075's de39101a..., E0073 attempt-02's 2cbc788f..., E0072's, H0001 attempt-02's and E0071's)
as a module and supplies the paths and constants. Every E0077 stage (provenance, preflight, fit, score, analyse) imports this file."""
import argparse, hashlib, importlib.util, json, os, shutil, sys, time, datetime
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent                    # experiments/autoencoder-program/experiments/E0077
PROG = HERE.parents[1]                                    # experiments/autoencoder-program
REPO = HERE.parents[3]
E71 = PROG / 'experiments/E0071'
E73 = PROG / 'experiments/E0073/attempt-02'               # E0073's committed attempt-02 sources (the base of this record, read-only)
H1 = PROG / 'experiments/H0001/attempt-02'                # H0001's committed sources (read-only base)
ARCHIVE = Path('/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program')
OUT = ARCHIVE / 'E0077/attempt-01'
H1OUT = ARCHIVE / 'H0001/attempt-02'                      # sealed H0001 record (read-only inputs: host grids and the historical shim)
SHIM = H1OUT / 'historical-shim'                          # analysis/ is absent on this host; H0001's shim holds the five historical modules (read-only)
DATA = ARCHIVE / 'data/train-extra-01'; DATA2 = ARCHIVE / 'data/train-extra-02'; DATA3 = ARCHIVE / 'data/train-extra-03'
PY = REPO / 'QuantumGravPy/.venv-intel/bin/python'
PLAN = HERE / 'plan.md'
PLAN_SHA = '526d96041827acdfef7e42730c2e671e833780a634616ecbe42be717f8471bd9'
LAUNCH_COMMIT = '47d64b6a81d00b4b9e3d2c44da2feb5a60116ac5'
E76 = PROG / 'experiments/E0076'                          # E0076's committed sources (the base of this record, read-only); E0076's sealed record is the matched reference
E76_SRC = {'e0076_base.py': '99f492a3d55339c622c8253cc06a1f9d9ab84df9ffbbf06f4185da054f30b70e', 'build_runner.py': 'd1c514ea2eae8f02a4af3c43f2063078d9c8b36e7d4b8ac88027f3d1af14118c', 'run_experiment.py': '57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41',
           'e0076.py': '94fe3395f1935a1e080faeeed32fbf60e511fd6cdafc0ff9487256decaedf058', 'analysis_extra.py': 'ddd8d89e11bcf7bfcb6540c45f20ed9c1461fea0d0b120f7427bf0a4a768a4ef', 'pipeline.py': '2092b537933185fc71b83aaeac2aa55b3f768d1652025eb069c4e06d28410b1a',
           'seal.py': '7f079c2c218df63d7d451e67fcacfaa844b10c441ab1c328a242122e7435e5c6', 'verify_seal.py': 'd09407495e305a1fa0a6d683e829897891b06d629fa022bcc7ff497d9a4af12f'}
E75 = PROG / 'experiments/E0075'                          # E0075's committed sources (the base of this record, read-only)
E75_SRC = {'e0075_base.py': 'ec363b10dd6402a1e064e4a288e311649341a7d7626a796aceb4476773031165', 'build_runner.py': 'f6fd5e15807f0df2eac480955f3762df2cd169ff9d4d0da3a3f9455a5110fefa', 'run_experiment.py': 'de39101a4de90f786bc2e28e73a7eeae6af6600c6ccf13ea9cc31eb043f85abf',
           'e0075.py': '9ffc3fc147850dc4515c477a408ba2c9a0a89a97b8f9a52775e60665a9c96b85', 'analysis_extra.py': 'e91732d92a0b7c15a93c0ba091e481c61ae7a451a409180eaa4c3265bfcc5f2e', 'pipeline.py': 'e7695dc7a86991f75229781d967dcb3ebf8621101c7990665daad92af42e5f1e',
           'seal.py': 'd067e886b86c54915efead71c851a241e58f44997c7448ba3dfb9011668fad55', 'verify_seal.py': '3ee2b31f97ac2478cf31a0a5a59641d5d0f73b4441c64df79a621a9824530c43'}
E71_SRC = {'run_experiment.py': 'a500c7d9', 'pipeline.py': '7c35a69a', 'launch.py': '74764277', 'seal.py': 'd676221e',
           'verify_seal.py': '082bdd11', 'analysis_extra.py': 'd63b80ae', 'build_runner.py': 'cce7d20b', 'check_digests.py': 'e180caed'}
E73_SRC = {'e0073_base.py': 'a98729f8a0d7362e20842614ba4c64e6357469dfe35efb77f95b7b26374fc81d', 'build_runner.py': 'd7ce887461a5a0fdfd128f0f2cb33038e575423a9ce066de8869cc4102db0c9b', 'run_experiment.py': '2cbc788f2b87a4d6df5d65a4019d7e12d5cae203f1c2e5c1dcc454721ae5d3dc',
           'e0073.py': '5394c543a982245416bfb0717e635ca811b5f2676e3b8b770193a1bccdf0194e', 'analysis_extra.py': '5ed5f1847a4f11746fbfc7530a5ae8a5b5eb04d113aa31c2d8a49eef59bd7d56', 'pipeline.py': '93d3776d2337aa9d6991636d15b4721cf9c07df7b60cda61cfc3fd0313bdcf80',
           'seal.py': 'e354cfbdd83b7fc6f675851691d2c95db2c89cc99b9ffc87b69b085b69841c32', 'verify_seal.py': '83b48fee48367cd842f80dde02fefbc4210b1eccdec1e9acb9d6ab08be97f34a'}
H1_SRC = {'h0001_base.py': '8bfbf122', 'build_runner.py': '50fc9d76', 'run_experiment.py': 'cb0c7210', 'h0001.py': 'de991a97', 'pipeline.py': 'abfc4ad2', 'seal.py': '8b5834e1', 'verify_seal.py': 'e2c01bcd'}
SHIM_SHA = {'analysis/atom_tables/autoencoder/evaluate_decoding.py': 'c89c83463c856b0da936259e5ad24d09a65b6a69d747c0e0ed8d607b82885f1f',
            'analysis/atom_tables/autoencoder/test_parent_scorer.py': '50b967974abb70c6b35072d1f565a62449386cc5172d173d789c8c8c497a08e4',
            'analysis/atom_tables/autoencoder/train.py': 'ffa73e256c91bc68caa829e16e0f47399c276710e6c12f3b28c8078e1014655b',
            'analysis/atom_tables/run.py': 'd296788b462468c96b2fc61f610eb39a39db98714282c88e3ad166bc5a21a152',
            'analysis/birth_position_prefix/evaluate.py': 'b08b10efaf056b955c231271ab0e0ce28462856fd68277b423b2f394d62562ce'}
SOURCES = ('e0077_base.py', 'build_runner.py', 'run_experiment.py', 'e0077.py', 'analysis_extra.py', 'pipeline.py', 'seal.py', 'verify_seal.py')


def smoke_dir(): return OUT / os.environ.get('E0077_SMOKE_DIR', 'smoke-test')   # the smoke directory (the forced own-segment smoke uses E0077_SMOKE_DIR=smoke-test-forced-own-segment)


def sha(p):
    h = hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def utc(): return datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')


def check_inputs():
    """Plan digest, E0076, E0075 and E0073 attempt-02 source digests (full, from the plan), E0071 and H0001 source digests (prefixes), shim digests."""
    assert sha(PLAN) == PLAN_SHA, 'plan digest'
    for f, d in E76_SRC.items(): assert sha(E76 / f) == d, ('E0076 base source', f)
    for f, d in E75_SRC.items(): assert sha(E75 / f) == d, ('E0075 base source', f)
    for f, d in E73_SRC.items(): assert sha(E73 / f) == d, ('E0073 base source', f)
    got = {f: sha(E71 / f) for f in E71_SRC}
    for f, p in E71_SRC.items(): assert got[f].startswith(p), (f, got[f])
    for f, p in H1_SRC.items(): assert sha(H1 / f).startswith(p), (f, sha(H1 / f))
    for rel, d in SHIM_SHA.items(): assert sha(SHIM / rel) == d, rel
    return got


def load_runner(out, label):
    """Import E0077's run_experiment.py. Its setup() asserts that out/launch-records/<label>/source-snapshots/run_experiment.py equals the executed runner, so the snapshot is written here first (copy, never moved)."""
    snap = Path(out) / 'launch-records' / label / 'source-snapshots'; snap.mkdir(parents=True, exist_ok=True)
    tgt = snap / 'run_experiment.py'
    if not tgt.exists(): shutil.copyfile(HERE / 'run_experiment.py', tgt)
    assert sha(tgt) == sha(HERE / 'run_experiment.py')
    spec = importlib.util.spec_from_file_location('e0077_runner', HERE / 'run_experiment.py')
    R = importlib.util.module_from_spec(spec); sys.modules['e0077_runner'] = R; spec.loader.exec_module(R)
    return R


def runner_args(out, label, pool_workers=4):
    return SimpleNamespace(mode='e0077', seed=None, main_checkout=SHIM, archive_root=ARCHIVE, output=Path(out), data_dir=DATA,
                           data_dir2=DATA2, data2_manifest_sha=sha(DATA2 / 'artifact-manifest.json'), data_dir3=DATA3,
                           data3_manifest_sha=sha(DATA3 / 'artifact-manifest.json'), start_epoch=None, pool_workers=pool_workers,
                           launch_label=label, pre_suffix='', fit_suffix_7='', fit_suffix_17='')


def peak_rss_mib():
    import resource
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / (1024 * 1024) if sys.platform == 'darwin' else r / 1024   # macOS reports bytes
