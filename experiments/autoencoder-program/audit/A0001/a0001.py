"""A0001 one-shot audit of frozen B0000, E0048, E0051, E0055 on 256 fresh graphs (plan.md).
Stages: init | preflight | score | analyse | seal.  (The draw and data checks are gen.sh + check_data.py.)
No fitting, calibration or selection anywhere in this file.
Usage: a0001.py init | preflight | score DATA_MANIFEST_SHA | analyse | seal
"""
import hashlib, importlib.util, json, os, platform, shutil, struct, subprocess, sys, time
from pathlib import Path
from types import SimpleNamespace

sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
MAIN = Path("/Users/fabianwagner/Desktop/git_projects/Causal sets/QuantumGrav")
VOLUME = Path("/Volumes/Causal Set Silo")
ROOT = VOLUME / "causal_sets/analysis/autoencoder/program"
ATT = ROOT / "A0001/attempt-01"
DATA = ROOT / "data/audit-01"
BASE = ROOT / "B0000/attempt-01"
EXPS = REPO / "experiments/autoencoder-program/experiments"
LAUNCH_COMMIT = "706f826f5b2891fc7a67ed4b9c8fb072eb61e7cc"
PLAN_SHA = "7328567b490a67af1c510e5ec6b1c3906a04f31b7df59effcd3c31fe38045c58"
ATOMS, COUNT, SEED0 = 64, 256, 200000
BOOT_SEED, RESAMPLES = 20261202, 10000
TOL = 1e-6
SEEDS = (7, 17)
ARMS = ("B0000", "E0048", "E0051", "E0055")
MANIFESTS = {"B0000": "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036",
             "E0048": "15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6",
             "E0051": "abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab",
             "E0055": "c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827"}
RUNNERS = {"E0048": "4fcb3d238e885729ac0cf0d3aef96bc7b933f328c0e2b8d9c3e03653e672d139",
           "E0051": "1d3f64c9a8e5e8b862e31a5bb3465589c663ebf7daf251ea0d16869bd22c0e7f",
           "E0055": "75a62e7888efc2c2e6487a6fcbe9cc33ea00276978f32fb1048bf9ce50289eb8"}
FROZEN = {"baseline/run.py": (REPO / "experiments/autoencoder-program/baseline/run.py", "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"),
          "E0019/run_experiment.py": (EXPS / "E0019/run_experiment.py", "3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5"),
          "decoder": (REPO / "QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py", "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf")}
# (arm, seed) -> (checkpoint sha256, cutoff)
POLICY = {
    ("B0000", 7): ("a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5", 0.44),
    ("B0000", 17): ("336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546", 0.50),
    ("E0048", 7): ("8eb857946a22c8535932a055f93486eef794190a12824ff046d049e3348f3454", 0.58),
    ("E0048", 17): ("856e25706fd2ad3a330c526fa44a6fa11bcefdfc36851475af1377e876f382d2", 0.55),
    ("E0051", 7): ("decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533", 0.66),
    ("E0051", 17): ("725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714", 0.59),
    ("E0055", 7): ("c95cf65f5d6a38dd38de0ac1951a388fc85e8521c83ed1844619b11f79f0f0fb", 0.54),
    ("E0055", 17): ("5032c4dcba5846e2886f68d7c4d6c04c0d89a1ac7ce2bf57fe4006bf117e235d", 0.64),
}
DEV_MEAN = {"B0000": 0.7568212, "E0048": 0.9225319, "E0051": 0.9312840, "E0055": 0.9448721}
DEV_CONTRAST = {("E0051", "E0048"): 0.008752, ("E0055", "E0051"): 0.013588, ("E0055", "E0048"): 0.022340}


def arm_root(arm): return ROOT / arm / "attempt-01"
def ckpt_rel(arm, seed): return f"results/{seed}/mlp_residual/checkpoint.pt" if arm == "B0000" else f"{seed}/ema/checkpoint.pt"


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def dump(path, obj):
    data = (json.dumps(obj, indent=2, allow_nan=False) + "\n").encode()
    with open(path, "xb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    return hashlib.sha256(data).hexdigest()


def log(msg):
    line = f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line, flush=True)


class Fail(Exception):
    pass


def need(name, ok, **detail):
    log(f"[{'ok' if ok else 'FAIL'}] {name}" + (f" {detail}" if (detail and not ok) else ""))
    if not ok:
        raise Fail(f"{name} {detail}")
    return {"name": name, "ok": True, **detail}


def git(*args, cwd=REPO):
    return subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True, check=True).stdout.strip()


# ---------------------------------------------------------------- init
def stage_init():
    checks = []
    checks.append(need("launch commit is HEAD", git("rev-parse", "HEAD") == LAUNCH_COMMIT, head=git("rev-parse", "HEAD")))
    checks.append(need("branch", git("branch", "--show-current") == "autoencoder-audit-fixes"))
    checks.append(need("plan sha256", sha(HERE / "plan.md") == PLAN_SHA))
    checks.append(need("volume is mount point", os.path.ismount(VOLUME)))
    out = subprocess.run(["mount"], capture_output=True, text=True).stdout
    line = next((x for x in out.splitlines() if f" on {VOLUME} (" in x), None)
    checks.append(need("mount line", line is not None, line=line))
    ATT.parent.mkdir(exist_ok=True)
    ATT.mkdir()
    for d in ("tmp", "logs", "preflight", "scores", "analysis", "launch-records/launch-1/source-snapshots", "data-checks"):
        (ATT / d).mkdir(parents=True)
    real = Path(os.path.realpath(ATT))
    vd, rd, td = os.stat(VOLUME).st_dev, os.stat(REPO).st_dev, os.stat(ATT).st_dev
    free = shutil.disk_usage(ATT).free
    checks.append(need("target on volume, device differs from repo", td == vd and td != rd and VOLUME in real.parents, resolved=str(real), dev=(td, vd, rd)))
    checks.append(need("free space >= 1 GiB", free >= 1 << 30, free_bytes=free))
    probe = ATT / "write-probe-1.txt"
    payload = f"A0001 write probe at {time.time_ns()}\n".encode() * 64
    with open(probe, "wb") as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    checks.append(need("write/read-back probe", probe.read_bytes() == payload, probe=str(probe)))
    snap = ATT / "launch-records/launch-1/source-snapshots"
    files = {}
    for p in (HERE / "a0001.py", HERE / "check_data.py", HERE / "gen.sh", HERE / "generate.jl", HERE / "plan.md",
              EXPS / "E0048/run_experiment.py", EXPS / "E0051/run_experiment.py", EXPS / "E0055/run_experiment.py",
              FROZEN["baseline/run.py"][0], FROZEN["E0019/run_experiment.py"][0], FROZEN["decoder"][0],
              MAIN / "analysis/atom_tables/autoencoder/evaluate_decoding.py", MAIN / "analysis/atom_tables/autoencoder/train.py",
              MAIN / "analysis/atom_tables/autoencoder/test_parent_scorer.py"):
        dst = snap / (p.parent.name + "__" + p.name)
        shutil.copyfile(p, dst)
        assert sha(dst) == sha(p)
        files[str(p)] = {"snapshot": str(dst), "sha256": sha(p)}
    for name, (p, want) in FROZEN.items():
        checks.append(need(f"frozen digest {name}", sha(p) == want))
    for arm, want in RUNNERS.items():
        checks.append(need(f"sealed runner {arm}", sha(EXPS / arm / "run_experiment.py") == want))
    status = subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout
    env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(),
           "cwd": os.getcwd(), "argv": sys.argv, "launch_commit": LAUNCH_COMMIT, "git_status_porcelain": status,
           "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}
    import numpy, scipy, torch, yaml
    env["versions"] = {"numpy": numpy.__version__, "scipy": scipy.__version__, "torch": torch.__version__, "pyyaml": yaml.__version__}
    dump(ATT / "launch-records/launch-1/environment.json", env)
    dump(ATT / "launch-records/launch-1/snapshot-manifest.json", files)
    dump(ATT / "init.json", {"checks": checks, "free_bytes": free, "start_epoch": time.time()})
    log("init done")


# ---------------------------------------------------------------- stack and models
def load_stack():
    import numpy as np, torch, yaml
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)

    def loadmod(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
    e19 = loadmod(FROZEN["E0019/run_experiment.py"][0], "frozen_e19")
    e4 = e19.load_e0004(); e3 = e4.load_e0003(); e3.load_e0002(); baseline = e3.load_baseline()
    sys.path.insert(0, str(MAIN / "analysis/atom_tables/autoencoder"))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare
    import QuantumGrav.models.autoregressive_decoder as decoder
    mods = {a: loadmod(EXPS / a / "run_experiment.py", f"sealed_{a}") for a in RUNNERS}
    return SimpleNamespace(np=np, torch=torch, yaml=yaml, e19=e19, e4=e4, e3=e3, baseline=baseline, metrics=metrics, pack=pack,
                           rollout=rollout, NonlinearScorer=NonlinearScorer, AtomAutoencoder=AtomAutoencoder, get_loader=get_loader,
                           initialize=initialize, prepare=prepare, decoder=decoder, mods=mods)


def build_model(S, arm, seed):
    torch = S.torch
    cfg = S.yaml.load((BASE / f"results/{seed}/decoder.yaml").read_text(), Loader=S.get_loader())["decoder"]
    torch.manual_seed(seed)
    base, latent, _ = S.initialize(cfg, seed, ATOMS)
    plain = S.AtomAutoencoder(base, latent, 48, birth_only=False)
    cand = S.e4.birth_gap_scorer(S.NonlinearScorer)
    e19 = S.e19
    if arm == "B0000":
        model = S.NonlinearScorer(plain)
    elif arm == "E0048":
        m = S.mods["E0048"]
        model = m.install_third_neighbor_residual(e19.install_second_neighbor_residual(e19.install_neighbor_residual(m.install_wide(cand(plain), seed))))
    elif arm == "E0051":
        m = S.mods["E0051"]
        model = m.install_third_neighbor_residual(e19.install_second_neighbor_residual(e19.install_neighbor_residual(m.install_glob(m.install_wide(cand(plain), seed), seed))))
    else:
        m = S.mods["E0055"]
        g = m.install_third_neighbor_residual(e19.install_second_neighbor_residual(e19.install_neighbor_residual(m.install_glob(m.install_wide(cand(plain), seed), seed))))
        model = m.install_branch(g, seed)
    path = arm_root(arm) / ckpt_rel(arm, seed)
    ck = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(ck["model"], strict=True)
    model.eval().requires_grad_(False)
    return model, {"tensors": len(ck["model"]), "parameters": sum(v.numel() for v in ck["model"].values()), "epoch": ck.get("epoch")}


def free_rollout(S, model, prepared, cutoff, chunk=64):
    """Free greedy rollout in chunks of 64 graphs (as in development scoring). Inputs: the observed cover only."""
    torch = S.torch; preds = []
    with torch.no_grad():
        for i in range(0, len(prepared[0]), chunk):
            sl = slice(i, i + chunk)
            z = model.encode(*[p[sl] for p in prepared[:3]])
            assert z.dtype == torch.float32 and tuple(z.shape[1:]) == (ATOMS, 16) and bool(torch.isfinite(z).all())
            preds.append(S.rollout(model, model.residual(z), cutoff))
    return torch.cat(preds)


def per_graph(S, pred, target):
    m = S.metrics(pred.unsqueeze(1), target)
    tp = (pred & target).sum((-1, -2)).long(); npred = pred.sum((-1, -2)).long(); ntrue = target.sum((-1, -2)).long()
    return {"f1": m["f1"][:, 0].double().numpy(), "precision": m["precision"][:, 0].double().numpy(), "recall": m["recall"][:, 0].double().numpy(),
            "exact": m["exact"][:, 0].numpy(), "tp": tp.numpy(), "pred_links": npred.numpy(), "true_links": ntrue.numpy()}


def archived_dev(arm, seed):
    """Archived per-graph development F1 at the locked cutoff (orientation checked by shape)."""
    import numpy as np
    cutoff = POLICY[(arm, seed)][1]; r = arm_root(arm)
    if arm == "B0000":
        rows = json.loads((r / f"results/{seed}/per_graph.json").read_text())
        return np.array([x["mlp_residual"]["f1"] for x in rows], dtype=float), "per_graph.json mlp_residual"
    g = np.load(r / f"{seed}/ema/grid_f1_per_graph_99_thresholds.npy")
    assert g.shape == (99, 64), g.shape   # cutoffs x graphs
    row = g[round(cutoff * 100) - 1]
    rows = json.loads((r / f"{seed}/per_graph.json").read_text())
    pg = np.array([x["ema"]["matched"]["f1"] for x in rows], dtype=float)
    assert np.abs(pg - row).max() <= TOL, ("grid row vs per_graph.json", arm, seed)
    return row, f"grid[{round(cutoff*100)-1}] (99x64, cutoffs x graphs), agrees with per_graph.json ema.matched.f1"


# ---------------------------------------------------------------- preflight
def stage_preflight():
    t0 = time.time(); checks = []; import numpy as np
    for arm, want in MANIFESTS.items():
        p = arm_root(arm) / "artifact-manifest.json"
        checks.append(need(f"{arm} manifest sha256", sha(p) == want))
    items = {a: {x["path"]: x for x in json.loads((arm_root(a) / "artifact-manifest.json").read_text())["artifacts"]} for a in ARMS}
    for (arm, seed), (want, cutoff) in POLICY.items():
        rel = ckpt_rel(arm, seed); p = arm_root(arm) / rel; it = items[arm][rel]
        got = sha(p)
        checks.append(need(f"checkpoint {arm} seed {seed}", got == want == it["sha256"] and p.stat().st_size == it["size_bytes"], sha256=got))
    for seed in SEEDS:
        rel = f"results/{seed}/decoder.yaml"
        checks.append(need(f"decoder yaml {seed}", sha(BASE / rel) == items["B0000"][rel]["sha256"]))
    for name, (p, want) in FROZEN.items():
        checks.append(need(f"frozen {name}", sha(p) == want))
    S = load_stack()
    checks.append(need("decoder module is the frozen file", Path(S.decoder.__file__).resolve() == FROZEN["decoder"][0].resolve()))
    folds, members = S.baseline.read_pilot(REPO / "experiments/minkowski64-pilot")   # train and validation payloads only; the test fold is never read
    cohort = json.loads((BASE / "results/cohort.json").read_text())
    checks.append(need("development members equal B0000 cohort.json validation", members["validation"] == cohort["validation"] and len(folds["validation"]) == 64))
    dev = folds["validation"]; prepared = S.prepare(dev)
    checks.append(need("development target is the observed cover", bool(S.torch.equal(prepared[-2], dev))))
    out = {}; dev_rows = {}
    for (arm, seed), (want, cutoff) in POLICY.items():
        model, info = build_model(S, arm, seed)
        checks.append(need(f"strict load {arm} {seed}", True, **info))
        pred = free_rollout(S, model, prepared, cutoff)
        valid = S.baseline.valid_cover(pred)
        pg = per_graph(S, pred, dev)
        ref, how = archived_dev(arm, seed)
        diff = float(np.abs(pg["f1"] - ref).max())
        out[f"{arm}_{seed}"] = {"cutoff": cutoff, "replayed_mean_f1": float(pg["f1"].mean()), "archived_mean_f1": float(ref.mean()),
                                "max_abs_per_graph_diff": diff, "valid_covers": int(valid.sum()), "archive_source": how}
        dev_rows[f"{arm}_{seed}"] = {"archived_f1": ref.tolist(), "replayed_f1": pg["f1"].tolist()}
        checks.append(need(f"dev replay {arm} {seed} per-graph within {TOL}", diff <= TOL and bool(valid.all()), **out[f"{arm}_{seed}"]))
    for arm in ARMS:
        m = (out[f"{arm}_7"]["archived_mean_f1"] + out[f"{arm}_17"]["archived_mean_f1"]) / 2
        checks.append(need(f"archived dev mean {arm} equals plan {DEV_MEAN[arm]}", abs(m - DEV_MEAN[arm]) < 5e-8, mean=m))
    d = {a: np.mean([np.array(dev_rows[f"{a}_{s}"]["archived_f1"]) for s in SEEDS], axis=0) for a in ARMS}
    for (a, b), want in DEV_CONTRAST.items():
        got = float((d[a] - d[b]).mean())
        checks.append(need(f"development contrast {a}-{b} equals plan {want}", abs(got - want) < 5e-7, value=got))
    dump(ATT / "preflight/dev_per_graph.json", dev_rows)
    h = dump(ATT / "preflight/preflight.json", {"checks": checks, "replay": out, "seconds": time.time() - t0, "all_passed": True})
    log(f"PREFLIGHT PASSED {h}")


# ---------------------------------------------------------------- data
def parse_cohort(path):
    import numpy as np
    raw = Path(path).read_bytes()
    count, n, seed = struct.unpack_from("<iii", raw, 0)
    if (count, n, seed) != (COUNT, ATOMS, SEED0):
        raise Fail(f"header {(count, n, seed)}")
    pos = 12; covers = np.zeros((COUNT, ATOMS, ATOMS), dtype=bool); fps = []; ec = []
    for i in range(count):
        m, = struct.unpack_from("<i", raw, pos); pos += 4
        payload = raw[pos:pos + 8 * m]; pos += 8 * m
        edges = sorted(struct.iter_unpack("<ii", payload))
        assert len(edges) == m == len(set(edges)) and all(0 <= u < v < ATOMS for u, v in edges)
        h = hashlib.sha256(f"{ATOMS}:".encode())
        for u, v in edges:
            covers[i, u, v] = True; h.update(f"{u},{v};".encode())
        fps.append(h.hexdigest()); ec.append(m)
    assert pos == len(raw)
    return covers, fps, ec


# ---------------------------------------------------------------- score (once)
def stage_score(data_manifest_sha):
    import numpy as np, csv
    t0 = time.time(); checks = []
    checks.append(need("preflight passed", json.loads((ATT / "preflight/preflight.json").read_text())["all_passed"]))
    dm = DATA / "artifact-manifest.json"
    checks.append(need("data manifest sha256", sha(dm) == data_manifest_sha))
    man = json.loads(dm.read_text())
    for x in man["artifacts"]:
        checks.append(need(f"data artifact {x['path']}", (DATA / x["path"]).stat().st_size == x["size_bytes"] and sha(DATA / x["path"]) == x["sha256"]))
    covers, fps, ec = parse_cohort(DATA / "links.bin")
    checks.append(need("fingerprints equal manifest", fps == [g["ordered_cover_sha256"] for g in man["graphs"]] and ec == [g["edge_count"] for g in man["graphs"]]))
    seeds = [g["seed"] for g in man["graphs"]]
    checks.append(need("generator seeds 200001..200256", seeds == [SEED0 + k for k in range(1, COUNT + 1)]))
    S = load_stack(); torch = S.torch
    target = torch.from_numpy(covers)
    checks.append(need("all audit covers valid ordered covers", bool(S.baseline.valid_cover(target).all())))
    prepared = S.prepare(target)
    donor = torch.arange(COUNT).roll(1)
    rows = []; summary = {}; packs = {}; timing = {}
    for (arm, seed), (want, cutoff) in POLICY.items():
        model, info = build_model(S, arm, seed)
        t1 = time.time()
        pred = free_rollout(S, model, prepared, cutoff)
        valid = S.baseline.valid_cover(pred)
        timing[f"{arm}_{seed}"] = time.time() - t1
        checks.append(need(f"rollout covers valid {arm} {seed}", bool(valid.all()), valid=int(valid.sum())))
        pg = per_graph(S, pred, target)
        for k in range(COUNT):
            rows.append({"arm": arm, "seed": seed, "graph_index": k + 1, "generator_seed": seeds[k], "cutoff": cutoff,
                         "f1": float(pg["f1"][k]), "precision": float(pg["precision"][k]), "recall": float(pg["recall"][k]),
                         "pred_links": int(pg["pred_links"][k]), "true_links": int(pg["true_links"][k]), "tp": int(pg["tp"][k]),
                         "missed": int(pg["true_links"][k] - pg["tp"][k]), "false_links": int(pg["pred_links"][k] - pg["tp"][k]),
                         "exact": bool(pg["exact"][k]), "valid_cover": bool(valid[k])})
        summary[f"{arm}_{seed}"] = {"mean_f1": float(pg["f1"].mean()), "mean_precision": float(pg["precision"].mean()), "mean_recall": float(pg["recall"].mean()),
                                    "exact_matches": int(pg["exact"].sum()), "valid": int(valid.sum())}
        packs[f"{arm}_{seed}"] = np.packbits(pred.numpy().reshape(COUNT, -1), axis=1)
        if arm == "E0055":   # shuffled-code control: same rollout from codes of graph i, scored against graph donor[i]'s target
            sh = per_graph(S, pred, target[donor])
            m = float(pg["f1"].mean()); s_ = float(sh["f1"].mean())
            summary[f"{arm}_{seed}"]["shuffled_mean_f1"] = s_
            summary[f"{arm}_{seed}"]["matched_minus_shuffled"] = m - s_
            for k in range(COUNT):
                rows.append({"arm": "E0055_shuffled", "seed": seed, "graph_index": k + 1, "generator_seed": seeds[k], "cutoff": cutoff,
                             "f1": float(sh["f1"][k]), "precision": float(sh["precision"][k]), "recall": float(sh["recall"][k]),
                             "pred_links": int(sh["pred_links"][k]), "true_links": int(sh["true_links"][k]), "tp": int(sh["tp"][k]),
                             "missed": int(sh["true_links"][k] - sh["tp"][k]), "false_links": int(sh["pred_links"][k] - sh["tp"][k]),
                             "exact": bool(sh["exact"][k]), "valid_cover": True})
        log(f"{arm} seed {seed} cutoff {cutoff}: mean F1 {summary[f'{arm}_{seed}']['mean_f1']:.6f}")
    # control: matched minus shuffled large and positive
    for s in SEEDS:
        checks.append(need(f"shuffle control E0055 seed {s}: matched minus shuffled > 0.3", summary[f"E0055_{s}"]["matched_minus_shuffled"] > 0.3, value=summary[f"E0055_{s}"]["matched_minus_shuffled"]))
    fields = list(rows[0])
    with open(ATT / "scores/per_graph_rows.csv", "x", newline="") as f:
        w = csv.DictWriter(f, fields); w.writeheader(); w.writerows(rows); f.flush(); os.fsync(f.fileno())
    np.savez_compressed(ATT / "scores/rollout_covers_packed.npz", **packs)
    dump(ATT / "scores/score_summary.json", {"checks": checks, "summary": summary, "rollout_seconds": timing, "total_seconds": time.time() - t0,
                                             "data_manifest_sha256": data_manifest_sha, "donor": "arange(256).roll(1)", "chunk": 64})
    log("SCORED ONCE")


# ---------------------------------------------------------------- analyse
def stage_analyse():
    import numpy as np, csv
    rows = list(csv.DictReader(open(ATT / "scores/per_graph_rows.csv")))
    f1 = {}; mi = {}; fl = {}
    for r in rows:
        key = (r["arm"], int(r["seed"]))
        f1.setdefault(key, np.zeros(COUNT))[int(r["graph_index"]) - 1] = float(r["f1"])
        mi.setdefault(key, np.zeros(COUNT))[int(r["graph_index"]) - 1] = float(r["missed"])
        fl.setdefault(key, np.zeros(COUNT))[int(r["graph_index"]) - 1] = float(r["false_links"])
    dev_rows = json.loads((ATT / "preflight/dev_per_graph.json").read_text())
    dev = {k: np.array(v["archived_f1"]) for k, v in dev_rows.items()}
    rng = np.random.default_rng(BOOT_SEED)
    idx = np.stack([rng.integers(0, COUNT, COUNT) for _ in range(RESAMPLES)])   # 10,000 x 256

    def ci(v):
        b = v[idx].mean(axis=1)
        return {"mean": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    rng_d = np.random.default_rng(BOOT_SEED)
    idx_d = np.stack([rng_d.integers(0, 64, 64) for _ in range(RESAMPLES)])

    def ci_d(v):
        b = v[idx_d].mean(axis=1)
        return {"mean": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    res = {"bootstrap": {"resamples": RESAMPLES, "rng": f"numpy default_rng({BOOT_SEED}), integers(0,256,256) per resample", "interval": "95% percentile"}}
    sm = {a: np.mean([f1[(a, s)] for s in SEEDS], axis=0) for a in ARMS}
    dm = {a: np.mean([dev[f"{a}_{s}"] for s in SEEDS], axis=0) for a in ARMS}
    models = {}
    for a in ARMS:
        e = {"seed_means": {str(s): ci(f1[(a, s)]) for s in SEEDS}, "overall": ci(sm[a]),
             "dev_seed_means": {str(s): float(dev[f"{a}_{s}"].mean()) for s in SEEDS}, "dev_overall": float(dm[a].mean()), "dev_overall_interval_64_graphs": ci_d(dm[a])}
        e["audit_minus_dev_overall"] = {"diff": e["overall"]["mean"] - e["dev_overall"], "lo": e["overall"]["lo"] - e["dev_overall"], "hi": e["overall"]["hi"] - e["dev_overall"]}
        e["audit_minus_dev_by_seed"] = {str(s): e["seed_means"][str(s)]["mean"] - e["dev_seed_means"][str(s)] for s in SEEDS}
        e["per_graph_f1_seedmean"] = {"min": float(sm[a].min()), "q05": float(np.quantile(sm[a], .05)), "median": float(np.median(sm[a])), "q95": float(np.quantile(sm[a], .95)), "max": float(sm[a].max())}
        e["per_graph_f1_dev_seedmean_range"] = {"min": float(dm[a].min()), "max": float(dm[a].max())}
        e["mean_missed_links_per_graph"] = {str(s): float(mi[(a, s)].mean()) for s in SEEDS}; e["mean_false_links_per_graph"] = {str(s): float(fl[(a, s)].mean()) for s in SEEDS}
        e["total_missed"] = {str(s): int(mi[(a, s)].sum()) for s in SEEDS}; e["total_false"] = {str(s): int(fl[(a, s)].sum()) for s in SEEDS}
        models[a] = e
    res["models"] = models
    con = {}
    for a, b in (("E0048", "B0000"), ("E0051", "E0048"), ("E0055", "E0051"), ("E0055", "E0048")):
        d = sm[a] - sm[b]; c = ci(d)
        c["seed_deltas"] = {str(s): float((f1[(a, s)] - f1[(b, s)]).mean()) for s in SEEDS}
        c["development"] = float((dm[a] - dm[b]).mean()); c["development_interval_64_graphs"] = ci_d(dm[a] - dm[b])
        c["development_seed_deltas"] = {str(s): float((dev[f"{a}_{s}"] - dev[f"{b}_{s}"]).mean()) for s in SEEDS}
        c["audit_minus_development"] = c["mean"] - c["development"]
        con[f"{a}-{b}"] = c
    res["contrasts"] = con
    shuf = {}
    for s in SEEDS:
        m_, s_ = f1[("E0055", s)], f1[("E0055_shuffled", s)]
        shuf[str(s)] = {"matched": ci(m_), "shuffled": ci(s_), "matched_minus_shuffled": ci(m_ - s_)}
    mm = np.mean([f1[("E0055", s)] - f1[("E0055_shuffled", s)] for s in SEEDS], axis=0)
    shuf["overall_matched_minus_shuffled"] = ci(mm)
    res["shuffle_control"] = shuf
    h = dump(ATT / "analysis/analysis.json", res)
    log(f"ANALYSED {h}")
    print(json.dumps(res, indent=1))


# ---------------------------------------------------------------- seal
def stage_seal():
    arts = []
    for p in sorted(ATT.rglob("*")):
        if p.is_file() and p.name != "artifact-manifest.json" and "tmp" not in p.relative_to(ATT).parts[:1] and p.name != ".DS_Store":
            arts.append({"path": str(p.relative_to(ATT)), "size_bytes": p.stat().st_size, "sha256": sha(p)})
    man = {"experiment_id": "A0001", "attempt": "attempt-01", "archive_directory": str(ATT), "plan_sha256": PLAN_SHA, "launch_commit": LAUNCH_COMMIT,
           "data_manifest_sha256": sha(DATA / "artifact-manifest.json"), "data_directory": str(DATA),
           "artifact_bytes": sum(a["size_bytes"] for a in arts), "artifacts": arts, "sealed_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
    b = (json.dumps(man, indent=2, allow_nan=False) + "\n").encode(); out = ATT / "artifact-manifest.json"
    with open(out, "xb") as f:
        f.write(b); f.flush(); os.fsync(f.fileno())
    back = json.loads(out.read_bytes())
    assert out.read_bytes() == b and all(sha(ATT / x["path"]) == x["sha256"] and (ATT / x["path"]).stat().st_size == x["size_bytes"] for x in back["artifacts"])
    print("SEALED", out, hashlib.sha256(b).hexdigest(), "bytes", man["artifact_bytes"])


if __name__ == "__main__":
    st = sys.argv[1]
    {"init": stage_init, "preflight": stage_preflight, "analyse": stage_analyse, "seal": stage_seal}.get(st, lambda: stage_score(sys.argv[2]))()
