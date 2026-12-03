"""Run the frozen C0001 fresh confirmation (see freeze.md and execution-notes.md).

--preflight  no seed draw, no generator, no attempt-01 output: checks every frozen digest,
             strictly loads the four checkpoints and replays both policies on the 64 original
             development graphs, writing to C0001/preflight-01/.
--execute    the one-time run in C0001/attempt-01/.
No fitting, threshold change, calibration or selection happens anywhere in this file.
"""
import argparse, hashlib, json, os, platform, re, shutil, struct, subprocess, sys, time, traceback
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

REPO = Path(__file__).resolve().parents[3]
MAIN = Path("/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav")
ZOO = Path("/Users/fabianwagner/Desktop/git_projects/Causal sets/CausalSetZoology")
VOLUME = Path("/Volumes/Causal Set Silo")
ROOT = VOLUME / "causal_sets/analysis/autoencoder/program"
ATT = ROOT / "C0001/attempt-01"
PRE = ROOT / "C0001/preflight-01"
BASE = ROOT / "B0000/attempt-01"
INC = ROOT / "E0019/attempt-01"
PYTHON = MAIN / ".venv/bin/python"
JULIA = Path("/Users/fabianwagner/.julia/juliaup/julia-1.13.4+0.aarch64.apple.darwin14/"
             "Julia-1.13.app/Contents/Resources/julia/bin/julia")
BRANCH = "autoencoder-audit-fixes"
FREEZE_REF = "c7e13a0"
FREEZE_DIR = "experiments/autoencoder-program/confirmation"
CONF = REPO / FREEZE_DIR
EXPS = REPO / "experiments/autoencoder-program/experiments"

WALL_CAP_S = 1800
OUTPUT_CAP = 500 * 1024 * 1024
MIN_FREE = 2 * 1024 ** 3
EXCLUDE_DIR_OVER = 50 * 1024 * 1024
BOOTSTRAP_SEED, RESAMPLES = 20261202, 10000
ATOMS, COUNT = 64, 256

FROZEN = {  # path relative to REPO (or absolute) -> sha256, from freeze.md
    "baseline/run.py": (REPO / "experiments/autoencoder-program/baseline/run.py",
                        "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"),
    "E0019/run_experiment.py": (EXPS / "E0019/run_experiment.py",
                                "3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5"),
    "decoder": (REPO / "QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py",
                "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf"),
    "generator": (REPO / "experiments/minkowski64-pilot/generate.jl",
                  "473b79a628389447e0a2f08e96fe767ba85db21d494b6895554dd545d7196a75"),
    "zoology_manifest": (ZOO / "Manifest.toml",
                         "79d241589dcab5c79e76f24d52ea2e874dfac6461afcef5808c26ca55e305c3e"),
    "zoology_module": (ZOO / "src/CausalSetZoology.jl",
                       "21f16e7bb965b4d20e32b0d71427448dd72348cba40506e980dffc6204a77e89"),
    "zoology_generator": (ZOO / "src/data_generation/SparseLinksCauset.jl",
                          "86e7e96ae25e1ad3485bee9873667397ced1af4cdb91f3a6bc567320adcedf62"),
    "B0000_artifact_manifest": (BASE / "artifact-manifest.json",
                                "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"),
    "E0019_artifact_manifest": (INC / "artifact-manifest.json",
                                "0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"),
}
POLICIES = {  # (arm, seed) -> (root, relative checkpoint, sha256, cutoff)
    ("B0000", 7): (BASE, "results/7/mlp_residual/checkpoint.pt",
                   "a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5", 0.44),
    ("B0000", 17): (BASE, "results/17/mlp_residual/checkpoint.pt",
                    "336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546", 0.50),
    ("E0019", 7): (INC, "7/candidate/checkpoint.pt",
                   "a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c", 0.60),
    ("E0019", 17): (INC, "17/candidate/checkpoint.pt",
                    "50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a", 0.57),
}
E19_DEV_REF = {7: 0.8562337, 17: 0.8488895}  # 7-digit values recorded in E0019 result.md
REPLAY_TOL = 1e-6


class Fail(Exception):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, obj, sync=True):
    data = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        if sync:
            os.fsync(f.fileno())


def fsync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Checks:
    """Ordered list of named checks; a failed required check raises Fail."""
    def __init__(self, log):
        self.items, self.log = [], log

    def add(self, name, ok, required=True, **detail):
        self.items.append({"name": name, "ok": bool(ok), "required": required, **detail})
        self.log(f"[{'ok' if ok else 'FAIL' if required else 'note'}] {name}"
                 + (f" {detail}" if detail and not ok else ""))
        if required and not ok:
            raise Fail(f"check failed: {name} {detail}")
        return ok


def git(*args, check=True):
    r = subprocess.run(["git", "-C", str(REPO), *args], capture_output=True, text=True)
    if check and r.returncode:
        raise Fail(f"git {' '.join(args)} failed: {r.stderr.strip()}")
    return r


def git_checks(ck, strict):
    head = git("rev-parse", "HEAD").stdout.strip()
    origin = git("rev-parse", f"origin/{BRANCH}").stdout.strip()
    freeze = git("rev-parse", FREEZE_REF).stdout.strip()
    branch = git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip()
    ck.add("git branch", branch == BRANCH, branch=branch)
    ck.add("git freeze commit is ancestor of HEAD",
           git("merge-base", "--is-ancestor", freeze, head, check=False).returncode == 0, freeze=freeze, head=head)
    ck.add("git freeze commit is ancestor of origin",
           git("merge-base", "--is-ancestor", freeze, origin, check=False).returncode == 0, freeze=freeze, origin=origin)
    ck.add("git freeze.md unchanged since freeze commit",
           git("diff", "--quiet", freeze, head, "--", f"{FREEZE_DIR}/freeze.md", check=False).returncode == 0)
    ck.add("git freeze.md clean in worktree",
           git("diff", "--quiet", "HEAD", "--", f"{FREEZE_DIR}/freeze.md", check=False).returncode == 0)
    ck.add("git HEAD equals origin tracking ref", head == origin, required=strict, head=head, origin=origin)
    dirty = git("status", "--porcelain", "--", FREEZE_DIR).stdout.strip().splitlines()
    ck.add("git confirmation directory clean", not dirty, required=strict, dirty=dirty)
    return {"head": head, "origin": origin, "freeze_commit": freeze, "branch": branch, "dirty_confirmation_paths": dirty}


def mount_checks(ck, target, probe_dir):
    """Exact mount, distinct device, capacity, and a kept write/fsync/read-back probe."""
    ck.add("volume is a mount point", os.path.ismount(VOLUME))
    out = subprocess.run(["mount"], capture_output=True, text=True).stdout
    line = next((x for x in out.splitlines() if f" on {VOLUME} (" in x), None)
    ck.add("mount line for exact volume", line is not None, line=line)
    real = Path(os.path.realpath(target))
    ck.add("target resolves onto the volume", real == VOLUME or VOLUME in real.parents, resolved=str(real))
    vol_dev, repo_dev, tgt_dev = os.stat(VOLUME).st_dev, os.stat(REPO).st_dev, os.stat(target).st_dev
    ck.add("target device equals volume device and differs from repository device",
           tgt_dev == vol_dev and tgt_dev != repo_dev, target_dev=tgt_dev, volume_dev=vol_dev, repo_dev=repo_dev)
    free = shutil.disk_usage(target).free
    ck.add("free space at least 2 GiB", free >= MIN_FREE, free_bytes=free)
    n = 1
    while (probe_dir / f"write-probe-{n}.txt").exists():
        n += 1
    probe = probe_dir / f"write-probe-{n}.txt"
    payload = f"C0001 write probe {n} at {time.time_ns()} from {sys.argv[0]}\n".encode() * 64
    with open(probe, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    fsync_dir(probe_dir)
    back = probe.read_bytes()
    ck.add("write/fsync/read-back probe", back == payload, probe=str(probe), bytes=len(payload),
           sha256=hashlib.sha256(payload).hexdigest())
    return {"mount_line": line, "resolved": str(real), "volume_dev": vol_dev, "repo_dev": repo_dev,
            "free_bytes": free, "probe": str(probe)}


def digest_checks(ck):
    """All frozen digests, plus checkpoint size/digest against the B0000/E0019 manifests."""
    out = {}
    for name, (path, want) in FROZEN.items():
        got = sha(path)
        ck.add(f"digest {name}", got == want, path=str(path), sha256=got)
        out[name] = got
    manifests = {"B0000": {x["path"]: x for x in json.loads((BASE / "artifact-manifest.json").read_text())["artifacts"]},
                 "E0019": {x["path"]: x for x in json.loads((INC / "artifact-manifest.json").read_text())["artifacts"]}}
    for (arm, seed), (root, rel, want, cutoff) in POLICIES.items():
        path = root / rel
        item = manifests[arm][rel]
        got = sha(path)
        ck.add(f"checkpoint {arm} seed {seed} digest, size and {arm} manifest entry",
               got == want == item["sha256"] and path.stat().st_size == item["size_bytes"],
               sha256=got, size_bytes=path.stat().st_size, manifest_size=item["size_bytes"], cutoff=cutoff)
        out[f"checkpoint_{arm}_{seed}"] = got
    for seed in (7, 17):
        rel = f"results/{seed}/decoder.yaml"
        item = manifests["B0000"][rel]
        p = BASE / rel
        ck.add(f"decoder yaml seed {seed} matches B0000 manifest", sha(p) == item["sha256"]
               and p.stat().st_size == item["size_bytes"], sha256=sha(p))
    rel = "results/cohort.json"
    ck.add("B0000 cohort.json matches B0000 manifest", sha(BASE / rel) == manifests["B0000"][rel]["sha256"],
           sha256=sha(BASE / rel))
    return out


def load_stack():
    """Import frozen historical code in the order the frozen experiments use; verify its provenance."""
    import importlib.util
    import numpy as np
    import torch
    import yaml
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    path = FROZEN["E0019/run_experiment.py"][0]
    spec = importlib.util.spec_from_file_location("frozen_e19", path)
    e19 = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(e19)
    e4 = e19.load_e0004()
    e3 = e4.load_e0003()
    e2 = e3.load_e0002()
    baseline = e3.load_baseline()
    sys.path.insert(0, str(MAIN / "analysis/atom_tables/autoencoder"))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare
    import QuantumGrav.models.autoregressive_decoder as decoder
    return SimpleNamespace(np=np, torch=torch, yaml=yaml, e19=e19, e4=e4, e3=e3, e2=e2, baseline=baseline,
                           metrics=metrics, pack=pack, rollout=rollout, NonlinearScorer=NonlinearScorer,
                           AtomAutoencoder=AtomAutoencoder, get_loader=get_loader, initialize=initialize,
                           prepare=prepare, decoder=decoder)


def provenance_checks(ck, S):
    """Imported helper and audit sources must match B0000 results/manifest.json digests."""
    archived = json.loads((BASE / "results/manifest.json").read_text())
    out = {}
    for label, root, prefix, key in (("historical", MAIN, "analysis", "historical_source_sha256"),
                                     ("audit", REPO, "QuantumGravPy/src", "audit_source_sha256")):
        loaded = S.baseline.module_digests(root, Path(prefix))
        want = archived[key]
        bad = {k: v for k, v in loaded.items() if want.get(k) != v}
        ck.add(f"imported {label} sources match B0000 manifest", loaded and not bad,
               imported=sorted(loaded), mismatched=bad)
        disk_bad = [k for k, v in want.items() if not (root / k).is_file() or sha(root / k) != v]
        ck.add(f"all archived {label} source files match on disk", not disk_bad, required=False, mismatched=disk_bad)
        ck.add(f"imported {label} set equals archived set", loaded == want, required=False)
        out[label] = loaded
    ck.add("decoder module is the frozen file under the checkout",
           Path(S.decoder.__file__).resolve() == FROZEN["decoder"][0].resolve()
           and sha(S.decoder.__file__) == FROZEN["decoder"][1], module=S.decoder.__file__)
    return out


def build_model(S, arm, seed):
    torch, yaml = S.torch, S.yaml
    cfg = yaml.load((BASE / f"results/{seed}/decoder.yaml").read_text(), Loader=S.get_loader())["decoder"]
    assert cfg["parent_birth_position"] and cfg["parent_step_context"]
    torch.manual_seed(seed)
    base, latent, _ = S.initialize(cfg, seed, ATOMS)
    plain = S.AtomAutoencoder(base, latent, 48, birth_only=False)
    if arm == "B0000":
        model = S.NonlinearScorer(plain)
    else:
        candidate_type = S.e4.birth_gap_scorer(S.NonlinearScorer)
        model = S.e19.install_second_neighbor_residual(S.e19.install_neighbor_residual(candidate_type(plain)))
    root, rel, want, _ = POLICIES[(arm, seed)]
    ck = torch.load(root / rel, weights_only=True, map_location="cpu")
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False)
    return model, {"tensors": len(ck["model"]), "parameters": sum(v.numel() for v in ck["model"].values()),
                   "checkpoint_keys": sorted(k for k in ck if k != "model"), "epoch": ck.get("epoch")}


def load_models(ck, S):
    models, info = {}, {}
    for (arm, seed) in POLICIES:
        models[(arm, seed)], info[f"{arm}_{seed}"] = build_model(S, arm, seed)
        ck.add(f"strict load {arm} seed {seed}", True, **info[f"{arm}_{seed}"])
    return models, info


def dev_references(ck):
    ref = {}
    repo_summary = json.loads((REPO / "experiments/autoencoder-program/baseline/results/summary.json").read_text())
    arch_summary = json.loads((BASE / "results/summary.json").read_text())
    e19_summary = json.loads((INC / "summary.json").read_text())
    for seed in (7, 17):
        b = repo_summary[str(seed)]["mlp_residual"]["f1"]
        ck.add(f"B0000 reference seed {seed} agrees across repo and archive summaries",
               abs(b - arch_summary[str(seed)]["mlp_residual"]["f1"]) == 0.0)
        e = e19_summary["seeds"][str(seed)]["arms"]["candidate"]["conditions"]["matched"]["f1"]
        ck.add(f"E0019 reference seed {seed}: archive full precision agrees with recorded 7 digits",
               abs(e - E19_DEV_REF[seed]) < 1e-7, archive=e, recorded=E19_DEV_REF[seed])
        ref[("B0000", seed)] = b
        ref[("E0019", seed)] = e
    ck.add("mean dev F1 B0000 equals frozen 0.7568212", abs((ref[("B0000", 7)] + ref[("B0000", 17)]) / 2 - 0.7568212) < 5e-8)
    ck.add("mean dev F1 E0019 equals frozen 0.8525616", abs((ref[("E0019", 7)] + ref[("E0019", 17)]) / 2 - 0.8525616) < 5e-8)
    return ref


def load_dev_graphs(ck, S):
    """Original development fold via the frozen baseline/run.py selection; test records are skipped by length."""
    pilot = REPO / "experiments/minkowski64-pilot"
    folds, members = S.baseline.read_pilot(pilot)
    cohort = json.loads((BASE / "results/cohort.json").read_text())
    ck.add("development members equal B0000 cohort.json validation fold (ids, groups, fingerprints)",
           members["validation"] == cohort["validation"] and len(folds["validation"]) == 64)
    ck.add("pilot train members equal B0000 cohort.json train fold", members["train"] == cohort["train"])
    dev = folds["validation"]
    return dev, members["validation"], S.prepare(dev)


def replay(ck, S, models, dev, prepared, ref):
    torch = S.torch
    out = {}
    with torch.no_grad():
        for (arm, seed), model in models.items():
            cutoff = POLICIES[(arm, seed)][3]
            z = model.encode(*prepared[:3])
            ck.add(f"dev codes {arm} seed {seed} are 64x16 float32 finite",
                   tuple(z.shape) == (64, ATOMS, 16) and z.dtype == torch.float32 and bool(torch.isfinite(z).all()))
            pred = S.rollout(model, model.residual(z), cutoff)
            valid = S.baseline.valid_cover(pred)
            score = S.pack(S.metrics(pred.unsqueeze(1), dev))
            diff = abs(score["f1"] - ref[(arm, seed)])
            out[f"{arm}_{seed}"] = {"cutoff": cutoff, "replayed_f1": score["f1"], "reference_f1": ref[(arm, seed)],
                                    "abs_difference": diff, "precision": score["precision"], "recall": score["recall"],
                                    "exact_ordered_matches": score["exact_ordered_matches"],
                                    "valid_covers": int(valid.sum())}
            ck.add(f"replay {arm} seed {seed} reproduces development F1 within {REPLAY_TOL}",
                   diff <= REPLAY_TOL and bool(valid.all()), **out[f"{arm}_{seed}"])
    return out


def julia_check(ck):
    ck.add("explicit Julia binary exists", JULIA.is_file() and os.access(JULIA, os.X_OK), path=str(JULIA))
    r = subprocess.run([str(JULIA), "--version"], capture_output=True, text=True, timeout=60)
    ck.add("Julia reports 1.13.4", r.stdout.strip() == "julia version 1.13.4", output=r.stdout.strip())
    return r.stdout.strip()


def versions(S):
    import numpy
    return {"python": sys.version, "executable": sys.executable, "torch": S.torch.__version__, "numpy": numpy.__version__,
            "PyYAML": S.yaml.__version__, "platform": platform.platform(),
            "torch_threads": S.torch.get_num_threads(), "interop_threads": S.torch.get_num_interop_threads(),
            "deterministic": S.torch.are_deterministic_algorithms_enabled(), "device": "cpu"}


# ----------------------------------------------------------------------------------------------
# Preflight
# ----------------------------------------------------------------------------------------------
def preflight():
    started = time.monotonic()
    PRE.mkdir(parents=False, exist_ok=True)
    logfile = open(PRE / "preflight.log", "a")

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logfile.write(line + "\n")
        logfile.flush()

    ck = Checks(log)
    result = {"mode": "preflight", "command": [sys.executable, "-B", *sys.argv], "status": "failed",
              "no_seed_drawn": True, "generator_run": False, "attempt_directory_untouched": str(ATT)}
    try:
        result["git"] = git_checks(ck, strict=False)
        result["mount"] = mount_checks(ck, PRE, PRE)
        os.environ.update(TMPDIR=str(PRE / "tmp"), XDG_CACHE_HOME=str(PRE / "cache"), TORCH_HOME=str(PRE / "cache/torch"),
                          MPLCONFIGDIR=str(PRE / "cache/mpl"))
        for sub in ("tmp", "cache"):
            (PRE / sub).mkdir(exist_ok=True)
        result["digests"] = digest_checks(ck)
        result["julia_version"] = julia_check(ck)
        S = load_stack()
        result["environment"] = versions(S)
        ck.add("single-thread deterministic CPU", S.torch.get_num_threads() == 1 and S.torch.get_num_interop_threads() == 1
               and S.torch.are_deterministic_algorithms_enabled())
        result["imported_sources"] = provenance_checks(ck, S)
        models, result["models"] = load_models(ck, S)
        ref = dev_references(ck)
        dev, members, prepared = load_dev_graphs(ck, S)
        result["development_fold"] = {"graphs": len(members), "source_groups": [m["source_group"] for m in members],
                                      "ordered_cover_sha256": [m["ordered_cover_sha256"] for m in members],
                                      "pilot_test_payload_accessed": False}
        result["replay"] = replay(ck, S, models, dev, prepared, ref)
        result["status"] = "passed"
    except BaseException as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        log(result["traceback"])
    result["checks"] = ck.items
    result["elapsed_seconds"] = time.monotonic() - started
    dump(PRE / "preflight.json", result)
    log(f"preflight {result['status']}; preflight.json sha256 {sha(PRE / 'preflight.json')}")
    logfile.close()
    return 0 if result["status"] == "passed" else 1


# ----------------------------------------------------------------------------------------------
# Execution
# ----------------------------------------------------------------------------------------------
KNOWN = re.compile(r"^(write-probe-\d+\.txt|source-snapshot|source-snapshot\.json|launch-plan\.json|launch\.json|seed\.json|fresh-cohort\.bin|"
                   r"fresh-cohort\.partial-\d+\.bin|julia\.log|julia-depot|tmp|cache|cohort\.json|covers|summary\.json|"
                   r"per_graph\.json|rescored\.json|failure\.json|failure-\d+\.json|runner\.log|artifact-manifest\.json|"
                   r"artifact-manifest\.seal\.json)$")


def tree_size(path):
    total = 0
    for dirpath, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.lstat(os.path.join(dirpath, name)).st_size
            except FileNotFoundError:
                pass
    return total


class Budget:
    def __init__(self):
        self.t0 = time.monotonic()
        self.phases = {}

    def remaining(self):
        return WALL_CAP_S - (time.monotonic() - self.t0)

    def check(self, stage):
        if self.remaining() <= 0:
            raise Fail(f"30-minute wall-clock cap exceeded at {stage}")

    def phase(self, name, since):
        self.phases[name] = time.monotonic() - since
        self.check(name)


def parse_cohort(path, seed):
    import numpy as np
    raw = Path(path).read_bytes()
    count, n, header_seed = struct.unpack_from("<iii", raw, 0)
    if (count, n, header_seed) != (COUNT, ATOMS, seed):
        raise Fail(f"cohort header {(count, n, header_seed)} != {(COUNT, ATOMS, seed)}")
    pos, covers, fps, packed, edge_counts = 12, np.zeros((COUNT, ATOMS, ATOMS), dtype=bool), [], [], []
    for i in range(count):
        m, = struct.unpack_from("<i", raw, pos)
        pos += 4
        payload = raw[pos:pos + 8 * m]
        if len(payload) != 8 * m:
            raise Fail("truncated payload")
        pos += 8 * m
        edges = sorted(struct.iter_unpack("<ii", payload))
        if len(edges) != m or len(set(edges)) != m or not all(0 <= u < v < ATOMS for u, v in edges):
            raise Fail(f"malformed edges in graph {i + 1}")
        fp = hashlib.sha256(f"{ATOMS}:".encode())
        for u, v in edges:
            covers[i, u, v] = True
            fp.update(f"{u},{v};".encode())
        fps.append(fp.hexdigest())
        packed.append(hashlib.sha256(payload).hexdigest())
        edge_counts.append(m)
    if pos != len(raw):
        raise Fail("trailing bytes in cohort file")
    return covers, fps, packed, edge_counts


def np_valid(cover):
    """Pure-NumPy ordered-cover validity: strictly upper triangular and no edge implied by a longer path."""
    import numpy as np
    out = np.zeros(len(cover), dtype=bool)
    for g, c in enumerate(cover):
        a = c.astype(np.uint8)
        if np.tril(c).any():
            continue
        reach = c.copy()
        for k in range(ATOMS):
            reach |= reach[:, k, None] & reach[None, k, :]
        longer = (a.astype(np.int32) @ reach.astype(np.int32)) > 0
        out[g] = not (c & longer).any()
    return out


def np_score(pred, target):
    """Pure-NumPy per-graph ordered cover-link precision/recall/F1/exact/validity.

    Ratios use float32 division, matching the historical torch scorer (int64 / int64 -> float32)."""
    import numpy as np
    f32 = np.float32
    tp = (pred & target).sum(axis=(1, 2)).astype(np.int64)
    p = pred.sum(axis=(1, 2)).astype(np.int64)
    t = target.sum(axis=(1, 2)).astype(np.int64)
    with np.errstate(divide="ignore", invalid="ignore"):
        precision = np.where(p > 0, tp.astype(f32) / p.astype(f32), (t == 0).astype(f32))
        recall = np.where(t > 0, tp.astype(f32) / t.astype(f32), (p == 0).astype(f32))
        f1 = np.where(p + t > 0, (2 * tp).astype(f32) / (p + t).astype(f32), f32(1.0))
    f1_exact = np.where(p + t > 0, 2 * tp / np.maximum(p + t, 1), 1.0)
    return {"precision": precision.astype(np.float64), "recall": recall.astype(np.float64), "f1": f1.astype(np.float64),
            "f1_float64": f1_exact, "exact": (pred == target).all(axis=(1, 2)), "valid": np_valid(pred)}


def snapshot_files(S):
    files = {"runner": Path(__file__).resolve(), "freeze": CONF / "freeze.md", "execution_notes": CONF / "execution-notes.md",
             "generator": FROZEN["generator"][0], "baseline_run": FROZEN["baseline/run.py"][0],
             "E0019_run_experiment": FROZEN["E0019/run_experiment.py"][0], "decoder": FROZEN["decoder"][0],
             "E0002_run_experiment": EXPS / "E0002/run_experiment.py", "E0003_run_experiment": EXPS / "E0003/run_experiment.py",
             "E0004_run_experiment": EXPS / "E0004/run_experiment.py",
             "zoology_manifest": FROZEN["zoology_manifest"][0], "zoology_module": FROZEN["zoology_module"][0],
             "zoology_generator": FROZEN["zoology_generator"][0]}
    for rel in sorted(S.baseline.module_digests(MAIN, Path("analysis/atom_tables/autoencoder"))):
        files["helper:" + rel] = MAIN / rel
    return files


def write_snapshot(files, git_state, julia_version):
    snap = ATT / "source-snapshot"
    snap.mkdir(exist_ok=True)
    hashes = {}
    for key, path in files.items():
        data = path.read_bytes()
        name = re.sub(r"[^A-Za-z0-9._-]", "_", key)
        dest = snap / (name + ("" if name.endswith(path.suffix) else path.suffix))
        dest.write_bytes(data)
        if dest.read_bytes() != data:
            raise Fail(f"snapshot copy of {path} differs")
        hashes[key] = {"source_path": str(path), "snapshot": str(dest.relative_to(ATT)),
                       "sha256": hashlib.sha256(data).hexdigest(), "size_bytes": len(data)}
    zoo_head = subprocess.run(["git", "-C", str(ZOO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    zoo_dirty = subprocess.run(["git", "-C", str(ZOO), "status", "--porcelain"], capture_output=True, text=True).stdout.splitlines()
    state = {"git": git_state, "sources": hashes, "causalsetzoology_commit": zoo_head,
             "causalsetzoology_status_porcelain": zoo_dirty, "julia_version": julia_version,
             "causalsets_tree_sha1_from_manifest": "f0b4a53149b5f13fa90bf5a03fe2bb5e0cd5e33d"}
    path = ATT / "source-snapshot.json"
    if path.exists():
        old = json.loads(path.read_text())
        if old["sources"] != hashes:
            raise Fail("source snapshot differs from the one recorded before the draw")
    else:
        dump(path, state)
    return state


def launch_environment():
    keep = ("PATH", "HOME", "LANG", "LC_ALL")
    env = {k: v for k, v in os.environ.items() if k in keep}
    env.update(JULIA_DEPOT_PATH=f"{ATT / 'julia-depot'}:/Users/fabianwagner/.julia", JULIA_NUM_THREADS="1",
               TMPDIR=str(ATT / "tmp"), XDG_CACHE_HOME=str(ATT / "cache"), TORCH_HOME=str(ATT / "cache/torch"),
               MPLCONFIGDIR=str(ATT / "cache/mpl"), JULIA_PKG_OFFLINE="true", PYTHONDONTWRITEBYTECODE="1",
               OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    return env


def generation_command(seed):
    return [str(JULIA), "--startup-file=no", "--compiled-modules=existing", "--pkgimages=existing", f"--project={ZOO}",
            str(FROZEN["generator"][0]), str(ATT / "fresh-cohort.bin"), str(COUNT), str(ATOMS), str(seed)]


def generate(budget, seed, env, julia_version):
    data, log = ATT / "fresh-cohort.bin", ATT / "julia.log"
    cmd = generation_command(seed)
    launch = {"command": cmd, "working_directory": str(REPO), "environment": {k: env[k] for k in sorted(env) if k != "PATH"},
              "julia_version": julia_version, "packages": "existing only; no package update (JULIA_PKG_OFFLINE=true)",
              "python_command": [sys.executable, "-B", *sys.argv], "python_executable": sys.executable,
              "rng_source": "Python secrets.randbelow(1999000001)+1000000 (OS entropy)", "wall_clock_cap_s": WALL_CAP_S}
    path = ATT / "launch.json"
    if not path.exists():
        dump(path, launch)
    if data.exists():
        try:
            parse_cohort(data, seed)
            return "reused complete verified fresh-cohort.bin"
        except Exception:
            data.rename(ATT / f"fresh-cohort.partial-{time.time_ns()}.bin")
    timeout = budget.remaining() - 120  # leave time for inference, sealing and read-back
    if timeout <= 0:
        raise Fail("no wall-clock budget left for generation")
    with open(log, "ab") as f:
        r = subprocess.run(cmd, cwd=REPO, env=env, stdout=f, stderr=subprocess.STDOUT, timeout=timeout)
    if r.returncode:
        raise Fail(f"Julia generator exited with {r.returncode}; see julia.log")
    with open(data, "rb") as f:
        os.fsync(f.fileno())
    return "generated"


def seal(ck_log):
    """Manifest of every file in the attempt, then independent read-back of every entry."""
    ATT_FILES = []
    excluded = {}
    skip_dirs = set()
    for top in ("julia-depot", "cache", "tmp"):
        d = ATT / top
        if d.is_dir():
            size = tree_size(d)
            if size > EXCLUDE_DIR_OVER:
                skip_dirs.add(top)
                excluded[top] = {"bytes": size, "files": sum(len(f) for _, _, f in os.walk(d))}
    own = {"artifact-manifest.json", "artifact-manifest.seal.json"}
    for dirpath, dirs, files in os.walk(ATT):
        dirs.sort()
        rel_dir = Path(dirpath).relative_to(ATT)
        if rel_dir == Path(".") :
            dirs[:] = [d for d in dirs if d not in skip_dirs]
        for name in sorted(files):
            rel = rel_dir / name
            if str(rel) in own:
                continue
            p = ATT / rel
            ATT_FILES.append({"path": str(rel), "size_bytes": p.stat().st_size, "sha256": sha(p)})
    manifest = {"experiment_id": "C0001", "attempt": "attempt-01", "archive_directory": str(ATT),
                "exclusion_rule": "Every file under the attempt directory is listed except (1) artifact-manifest.json itself and "
                                  "artifact-manifest.seal.json, and (2) the contents of top-level julia-depot/, cache/ and tmp/ "
                                  f"whenever that directory exceeds {EXCLUDE_DIR_OVER} bytes (recorded under excluded_directories).",
                "excluded_directories": excluded, "artifacts": ATT_FILES}
    dump(ATT / "artifact-manifest.json", manifest)
    manifest_sha = sha(ATT / "artifact-manifest.json")
    # Independent read-back
    reread = json.loads((ATT / "artifact-manifest.json").read_text())
    bad = []
    for item in reread["artifacts"]:
        p = ATT / item["path"]
        if not p.is_file() or p.stat().st_size != item["size_bytes"] or sha(p) != item["sha256"]:
            bad.append(item["path"])
    if bad or sha(ATT / "artifact-manifest.json") != manifest_sha:
        raise Fail(f"seal read-back failed for {bad}")
    seal_record = {"manifest": "artifact-manifest.json", "manifest_sha256": manifest_sha, "listed_files": len(ATT_FILES),
                   "listed_bytes": sum(x["size_bytes"] for x in ATT_FILES), "readback_ok": True,
                   "excluded_directories": excluded}
    dump(ATT / "artifact-manifest.seal.json", seal_record)
    return seal_record


def execute():
    import tempfile
    budget = Budget()
    logbuf = []
    state = {"outputs": False}

    def log(msg):
        line = f"{time.strftime('%H:%M:%S')} {msg}"
        print(line, flush=True)
        logbuf.append(line)
        if state["outputs"]:
            with open(ATT / "runner.log", "a") as f:
                f.write(line + "\n")

    ck = Checks(log)
    stage = "git"
    try:
        t = time.monotonic()
        git_state = git_checks(ck, strict=True)
        ck.add("repository root is the main checkout", REPO == MAIN, repo=str(REPO))
        budget.phase("git_checks", t)

        stage = "mount_and_probe"
        t = time.monotonic()
        ck.add("attempt directory exists", ATT.is_dir(), path=str(ATT))
        entries = sorted(os.listdir(ATT))
        resume = "seed.json" in entries
        if not resume:
            ck.add("attempt-01 holds no files before the draw (only earlier probes allowed)",
                   all(re.fullmatch(r"write-probe-\d+\.txt", e) for e in entries), entries=entries)
        else:
            ck.add("attempt-01 contains only expected names for resume", all(KNOWN.match(e) for e in entries),
                   entries=entries)
            ck.add("no completed inference to rerun", not (ATT / "summary.json").exists() and not (ATT / "covers").exists(),
                   entries=entries)
        mount = mount_checks(ck, ATT, ATT)
        state["outputs"] = True
        os.environ.update(TMPDIR=str(ATT / "tmp"), XDG_CACHE_HOME=str(ATT / "cache"), TORCH_HOME=str(ATT / "cache/torch"),
                          MPLCONFIGDIR=str(ATT / "cache/mpl"))
        for sub in ("tmp", "cache"):
            (ATT / sub).mkdir(exist_ok=True)
        tempfile.tempdir = str(ATT / "tmp")
        for line in logbuf:
            with open(ATT / "runner.log", "a") as f:
                f.write(line + "\n")
        budget.phase("mount_and_probe", t)

        stage = "verification"
        t = time.monotonic()
        digests = digest_checks(ck)
        julia_version = julia_check(ck)
        S = load_stack()
        env_info = versions(S)
        ck.add("single-thread deterministic CPU", env_info["torch_threads"] == 1 and env_info["interop_threads"] == 1
               and env_info["deterministic"])
        provenance_checks(ck, S)
        models, _ = load_models(ck, S)
        ref = dev_references(ck)
        dev, _, dev_prepared = load_dev_graphs(ck, S)
        replay_result = replay(ck, S, models, dev, dev_prepared, ref)
        budget.phase("verification_and_dev_replay", t)

        stage = "snapshot"
        t = time.monotonic()
        env = launch_environment()
        (ATT / "julia-depot").mkdir(exist_ok=True)
        write_snapshot(snapshot_files(S), git_state, julia_version)
        if not (ATT / "launch-plan.json").exists():
            dump(ATT / "launch-plan.json", {"command": generation_command("<SEED>"), "working_directory": str(REPO),
                                            "environment": {k: env[k] for k in sorted(env) if k != "PATH"},
                                            "julia_version": julia_version, "python_command": [sys.executable, "-B", *sys.argv],
                                            "versions": env_info, "note": "SEED is substituted from seed.json after the draw",
                                            "wall_clock_cap_s": WALL_CAP_S, "output_cap_bytes": OUTPUT_CAP})
        budget.phase("snapshot", t)

        stage = "seed"
        t = time.monotonic()
        if resume:
            rec = json.loads((ATT / "seed.json").read_text())
            seed = int(rec["base_seed"])
            log(f"resuming from recorded seed {seed}; no redraw")
        else:
            import secrets
            seed = secrets.randbelow(1999000001) + 1000000
            dump(ATT / "seed.json", {"base_seed": seed, "rng": "Python secrets.randbelow(1999000001)+1000000 (OS entropy)",
                                     "drawn_before_generation": True, "freeze_commit": git_state["freeze_commit"],
                                     "head": git_state["head"], "drawn_at_unix_ns": time.time_ns()})
            fsync_dir(ATT)
            log("seed drawn and fsynced to seed.json")
        budget.phase("seed", t)

        stage = "generation"
        t = time.monotonic()
        how = generate(budget, seed, env, julia_version)
        log(f"generation: {how}")
        size = tree_size(ATT)
        ck.add("generated outputs within 500 MiB after generation", size <= OUTPUT_CAP, bytes=size)
        budget.phase("generation", t)

        stage = "cohort_checks"
        t = time.monotonic()
        np, torch = S.np, S.torch
        covers, fps, packed, edge_counts = parse_cohort(ATT / "fresh-cohort.bin", seed)
        groups = [seed + i + 1 for i in range(COUNT)]
        ids = [f"C0001#{i + 1:03d}" for i in range(COUNT)]
        known = json.loads((BASE / "results/cohort.json").read_text())
        known_groups = {x["source_group"] for v in known.values() for x in v}
        known_fp = {x["ordered_cover_sha256"] for v in known.values() for x in v}
        ck.add("256 unique source groups", len(set(groups)) == COUNT)
        ck.add("256 unique ordered cover fingerprints", len(set(fps)) == COUNT)
        ck.add("source groups disjoint from signed B0000 train+development groups", not set(groups) & known_groups,
               overlap=sorted(set(groups) & known_groups))
        ck.add("ordered fingerprints disjoint from signed B0000 train+development fingerprints", not set(fps) & known_fp,
               overlap=sorted(set(fps) & known_fp))
        target = torch.from_numpy(covers)
        ck.add("all 256 generated ordered covers valid (torch)", bool(S.baseline.valid_cover(target).all()))
        ck.add("all 256 generated ordered covers valid (numpy)", bool(np_valid(covers).all()))
        dump(ATT / "cohort.json", {
            "graph_ids": ids, "source_groups": groups, "ordered_cover_fingerprints": fps, "packed_edge_payload_sha256": packed,
            "edge_counts": edge_counts, "atom_count": ATOMS, "count": COUNT, "base_seed": seed,
            "cohort_file": "fresh-cohort.bin", "cohort_file_sha256": sha(ATT / "fresh-cohort.bin"),
            "cohort_file_size_bytes": (ATT / "fresh-cohort.bin").stat().st_size,
            "generation_order": "indices 1..256; Xoshiro(base_seed+index)",
            "overlap_check_scope": "exact source_group and exact ordered-cover SHA-256 fingerprint against the signed B0000 "
                                   "train (384) and development (64) cohort.json; no unlabeled-isomorphism search",
            "pilot_test_access": "none"})
        budget.phase("cohort_checks", t)

        stage = "inference"
        t_inf = time.monotonic()
        (ATT / "covers").mkdir(exist_ok=True)
        np.save(ATT / "covers/target.npy", covers)
        prepared = S.prepare(target)
        torch_scores, inference_s = {}, {}
        with torch.no_grad():
            for (arm, s), model in models.items():
                t = time.monotonic()
                z = model.encode(*prepared[:3])
                ck.add(f"codes {arm} seed {s} 64x16 float32 finite", tuple(z.shape) == (COUNT, ATOMS, 16)
                       and z.dtype == torch.float32 and bool(torch.isfinite(z).all()))
                cutoff = POLICIES[(arm, s)][3]
                pred = S.rollout(model, model.residual(z), cutoff)
                scores = S.metrics(pred.unsqueeze(1), target)
                inference_s[f"{arm}_{s}"] = time.monotonic() - t
                np.save(ATT / f"covers/{arm}_seed{s}.npy", pred.numpy().astype(bool))
                torch_scores[(arm, s)] = {
                    "pred": pred, "f1": scores["f1"][:, 0].double(), "precision": scores["precision"][:, 0].double(),
                    "recall": scores["recall"][:, 0].double(), "exact": scores["exact"][:, 0],
                    "valid": S.baseline.valid_cover(pred), "packed": S.pack(scores)}
                budget.check(f"inference {arm} {s}")
        budget.phase("inference", t_inf)

        stage = "rescoring"
        t = time.monotonic()
        target_disk = np.load(ATT / "covers/target.npy")
        ck.add("target covers read back from disk equal the generated cohort", np.array_equal(target_disk, covers))
        rescored, rescored_out, max_diff = {}, {}, {}
        for (arm, s), ts in torch_scores.items():
            disk = np.load(ATT / f"covers/{arm}_seed{s}.npy")
            ck.add(f"saved cover {arm} seed {s} is bool 256x64x64 and equals the rollout",
                   disk.dtype == bool and disk.shape == (COUNT, ATOMS, ATOMS) and np.array_equal(disk, ts["pred"].numpy()))
            r = np_score(disk, target_disk)
            rescored[(arm, s)] = r
            diffs = {m: float(np.abs(r[m] - ts[m].numpy()).max()) for m in ("f1", "precision", "recall")}
            same = bool(np.array_equal(r["exact"], ts["exact"].numpy()) and np.array_equal(r["valid"], ts["valid"].numpy()))
            max_diff[f"{arm}_{s}"] = {**diffs, "exact_and_valid_identical": same,
                                      "f1_float64_vs_float32_max_abs": float(np.abs(r["f1_float64"] - r["f1"]).max())}
            ck.add(f"independent NumPy rescoring {arm} seed {s} agrees with torch to 1e-12 per graph",
                   max(diffs.values()) <= 1e-12 and same, **max_diff[f"{arm}_{s}"])
            rescored_out[f"{arm}_{s}"] = {m: r[m].tolist() for m in ("f1", "precision", "recall", "exact", "valid")}
        dump(ATT / "rescored.json", rescored_out)
        budget.phase("rescoring", t)

        stage = "bootstrap"
        t = time.monotonic()
        diffs_by_seed = [(torch_scores[("E0019", s)]["f1"] - torch_scores[("B0000", s)]["f1"]).numpy() for s in (7, 17)]
        paired = S.baseline.bootstrap(diffs_by_seed)
        paired["lower_endpoint_exceeds_zero"] = bool(paired["interval_95"][0] > 0)
        np_diffs = [rescored[("E0019", s)]["f1"] - rescored[("B0000", s)]["f1"] for s in (7, 17)]
        paired_np = S.baseline.bootstrap(np_diffs)
        avg = np.mean(diffs_by_seed, axis=0)
        per_graph = []
        for i in range(COUNT):
            row = {"graph_id": ids[i], "source_group": groups[i], "ordered_cover_sha256": fps[i]}
            for arm in ("B0000", "E0019"):
                row[arm] = {str(s): {"f1": float(torch_scores[(arm, s)]["f1"][i]), "precision": float(torch_scores[(arm, s)]["precision"][i]),
                                     "recall": float(torch_scores[(arm, s)]["recall"][i]),
                                     "exact": bool(torch_scores[(arm, s)]["exact"][i]), "valid": bool(torch_scores[(arm, s)]["valid"][i])}
                            for s in (7, 17)}
                row[f"{arm}_seed_mean_f1"] = float(np.mean([row[arm][str(s)]["f1"] for s in (7, 17)]))
            row["paired_difference_seed_averaged_f1"] = float(avg[i])
            per_graph.append(row)
        ck.add("per_graph rows cover all 256 graphs", len(per_graph) == COUNT)
        dump(ATT / "per_graph.json", per_graph)
        budget.phase("bootstrap", t)

        stage = "summary"
        arms = {}
        for (arm, s), ts in torch_scores.items():
            p = ts["packed"]
            arms.setdefault(arm, {})[str(s)] = {
                "cutoff": POLICIES[(arm, s)][3], "mean_f1": p["f1"], "mean_precision": p["precision"], "mean_recall": p["recall"],
                "exact_ordered_matches": int(ts["exact"].sum()), "valid_covers": int(ts["valid"].sum()),
                "descriptive_births": {k: v for k, v in p.items() if k.startswith("f1_births")},
                "generated_cover_file": f"covers/{arm}_seed{s}.npy", "generated_cover_sha256": sha(ATT / f"covers/{arm}_seed{s}.npy"),
                "inference_seconds": inference_s[f"{arm}_{s}"]}
        overall = {arm: float(np.mean([arms[arm][str(s)]["mean_f1"] for s in (7, 17)])) for arm in arms}
        summary = {"experiment_id": "C0001", "cohort_seed": seed, "git": git_state, "arms": arms,
                   "overall_mean_f1": overall, "paired_E0019_minus_B0000": paired,
                   "paired_E0019_minus_B0000_from_numpy_rescoring": paired_np,
                   "development_replay_before_draw": replay_result,
                   "checks": {c["name"]: c["ok"] for c in ck.items}, "rescoring_max_abs_differences": max_diff,
                   "teacher_forced_nll": "omitted (optional in freeze.md)",
                   "inference_counts": {"B0000": 2, "E0019": 2}, "environment": env_info, "julia_version": julia_version,
                   "mount": mount, "runtime_seconds": {"phases": dict(budget.phases), "inference_each": inference_s,
                                                         "total_until_summary": time.monotonic() - budget.t0}}
        dump(ATT / "summary.json", summary)
        budget.check("summary")

        stage = "seal"
        size = tree_size(ATT)
        ck.add("generated outputs within 500 MiB before sealing", size <= OUTPUT_CAP, bytes=size)
        record = seal(log)
        budget.check("seal")
        log(f"sealed {record['listed_files']} files ({record['listed_bytes']} bytes); total runtime {time.monotonic() - budget.t0:.1f}s")
        log(f"artifact-manifest.json SHA-256 {record['manifest_sha256']}")
        print(json.dumps({"seed": seed, "overall_mean_f1": overall, "paired": paired,
                          "manifest_sha256": record["manifest_sha256"]}, indent=2))
        return 0
    except BaseException as exc:
        log(f"FAILED at stage {stage}: {type(exc).__name__}: {exc}")
        if state["outputs"]:
            n = 1
            while (ATT / f"failure-{n}.json").exists():
                n += 1
            dump(ATT / f"failure-{n}.json", {"stage": stage, "error": f"{type(exc).__name__}: {exc}",
                                              "traceback": traceback.format_exc(), "checks": ck.items,
                                              "phases": budget.phases, "note": "outputs preserved; no inference after a failed cohort check"})
        return 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    sys.exit(preflight() if args.preflight else execute())


if __name__ == "__main__":
    main()
