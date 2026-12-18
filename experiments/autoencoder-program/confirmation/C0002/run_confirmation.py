"""C0002 frozen fresh confirmation runner (freeze.md, SHA-256 a9992b62..., freeze commit c271029).

Modes (exactly one):
  --preflight --preflight-label L   no draw: every frozen digest, strict loads of the ten policy-seed pairs, the replay gate on the 64 development graphs
                (per graph within 1e-6 of the archived references), the storage probe and the memory projection. Writes C0002/L/ (refuses an existing L).
  --smoke-draw --smoke-label M --smoke-seed B --preflight-label L   non-evidential full-path exercise on 8 graphs, base seed B (300,000-399,999, outside every
                reserved range), into C0002/M/ and data/c0002-M/. Bound to the passing preflight L of this exact code. Never reuse these graphs.
  --execute --go-ahead --preflight-label L   the real run into C0002/attempt-01/ and data/confirmation-02/ (256 graphs). Resumes from the recorded seed; never
                redraws. Requires preflight L to have passed with the recorded run_confirmation.py and gen.sh SHA-256 equal to the files executed.
  --dev-scratch DIR --dev-run [--dev-inject POINT[:raise|crash]]   development tests of this file only, in a scratch directory (refused with --execute):
                the execute pipeline on 8 graphs with a seed drawn from 300,200-300,299. Preflight L is read (read-only) from the archive.
No fitting, weight change, cutoff calibration or selection happens anywhere in this file. Policies score only at their locked cutoffs.
"""
import argparse, csv, hashlib, importlib.util, json, os, platform, resource, secrets, shutil, struct, subprocess, sys, threading, time, traceback
import psutil                                             # imported at start-up: a missing module must not silently kill the guard thread
from pathlib import Path
from types import SimpleNamespace

if not __debug__:
    sys.exit("refusing to run under python -O: the gates rely on assert statements")
sys.dont_write_bytecode = True
for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

HERE = Path(__file__).resolve().parent                    # confirmation/C0002
REPO = HERE.parents[3]
PROG = REPO / "experiments/autoencoder-program"
EXPS = PROG / "experiments"
PILOT = REPO / "experiments/minkowski64-pilot"
VOLUME = Path("/Volumes/Causal Set Silo")
ROOT = VOLUME / "causal_sets/analysis/autoencoder/program"
C2 = ROOT / "C0002"
REAL_C2 = ROOT / "C0002"                                  # preflight records are always read from the archive, also under --dev-scratch (read-only)
DATAROOT = ROOT / "data"
DEV = False                                                # --dev-scratch (development testing of this file only; refused with --execute)
INJECT = None                                              # --dev-inject (point, mode); only with --dev-scratch
SHIM = ROOT / "H0001/attempt-02/historical-shim"         # analysis/ is absent on this host; H0001's shim holds the historical modules (read-only)
FREEZE = HERE / "freeze.md"
FREEZE_SHA = "a9992b626fd7265a52629b7e36e63205c663aeb6a1ff8b96a32bb1844eb73b09"
FREEZE_COMMIT = "c2710293e28b4d172f74ec3d2b82ddac75138d53"
FREEZE_REL = "experiments/autoencoder-program/confirmation/C0002/freeze.md"
BRANCH = "autoencoder-audit-fixes"
ATOMS = 64
BOOT_SEED, RESAMPLES = 20261202, 10000
TOL = 1e-6
SEEDS = (7, 17)
CAP_GIB, PROJ_GIB = 56, 48
CHUNK = 64
CONTROL_MIN = 0.3                                          # shuffled-control threshold ("large and positive"); the coordinator ratified 0.3. A failed flag is an anomaly to report, never a stop or a rerun
WALL_CAP_S, OUTPUT_CAP = 2 * 3600, 1 << 30
GEN_SHA = "d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3"
GEN_PATH = EXPS / "E0039/generate.jl"
GEN_SH = HERE / "gen.sh"
CS_COMMIT = "67c21ae2f462326e6a27aa8470f06c466da59cbe"
CS_CLONE = Path("/Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/CausalSets.jl")
JULIA = Path("/Users/fabian/.julia/juliaup/julia-1.13.2+0.x64.apple.darwin14/Julia-1.13.app/Contents/Resources/julia/bin/julia")   # the pinned 1.13.2 binary gen.sh uses
JULIA_VERSION = "julia version 1.13.2"
SRC_KEYS = {str(p.relative_to(REPO)): p for p in (HERE / "run_confirmation.py", HERE / "gen.sh")}

FROZEN = {"baseline/run.py": (PROG / "baseline/run.py", "441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a"),
          "E0019/run_experiment.py": (EXPS / "E0019/run_experiment.py", "3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5"),
          "decoder": (REPO / "QuantumGravPy/src/QuantumGrav/models/autoregressive_decoder.py", "6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf"),
          "E0039/generate.jl": (GEN_PATH, GEN_SHA)}
SHIM_SHA = {"analysis/atom_tables/autoencoder/evaluate_decoding.py": "c89c83463c856b0da936259e5ad24d09a65b6a69d747c0e0ed8d607b82885f1f",
            "analysis/atom_tables/autoencoder/test_parent_scorer.py": "50b967974abb70c6b35072d1f565a62449386cc5172d173d789c8c8c497a08e4",
            "analysis/atom_tables/autoencoder/train.py": "ffa73e256c91bc68caa829e16e0f47399c276710e6c12f3b28c8078e1014655b",
            "analysis/atom_tables/run.py": "d296788b462468c96b2fc61f610eb39a39db98714282c88e3ad166bc5a21a152",
            "analysis/birth_position_prefix/evaluate.py": "b08b10efaf056b955c231271ab0e0ce28462856fd68277b423b2f394d62562ce"}
H1_MANIFEST = "1bfb0d3a56d77bb43d07947213d57e22d17b79022451a2864c8af5824adb5810"
DATA_MANIFESTS = {"train-extra-01": "b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e", "train-extra-02": "4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d",
                  "train-extra-03": "0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725", "train-extra-04": "fcd3e730e310b950cd7c61ed15e342e91c6b0199df5f81093fa75b5aadbe1856",
                  "train-extra-05": "8bc58cec7092f876cea56f4b0bc927bd8c36086f162f76502a60c22993164466", "audit-01": "b8b332b52691b8a3da2e0a5c2134a8dd3269f1a1e1efa00e091556504ff882b7"}

# name -> (role, record dir under ROOT, manifest sha, committed sealed runner, runner sha, checkpoint rel template, reference kind)
POL = {
    "E0073": ("final candidate", "E0073/attempt-02", "f40072db38f8e6088143c69d7bd9ce11fea1706d117e176f862cecafa05f2de7", EXPS / "E0073/attempt-02/run_experiment.py",
              "2cbc788f2b87a4d6df5d65a4019d7e12d5cae203f1c2e5c1dcc454721ae5d3dc", "{s}/fit/segment_best_ema.pt", "grid"),
    "B0000": ("initial reference", "B0000/attempt-01", "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036", None, None, "results/{s}/mlp_residual/checkpoint.pt", "rows"),
    "E0066": ("comparator", "E0066/attempt-01", "019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f", EXPS / "E0066/run_experiment.py",
              "e69e240c9880cdbe916ebb9377f4df79db86f62293e1b079d6768c411eff5c3c", "{s}/ema/checkpoint.pt", "h0001"),
    "E0058": ("comparator", "E0058/attempt-01", "e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94", EXPS / "E0058/run_experiment.py",
              "7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a", "{s}/ema/checkpoint.pt", "rows"),
    "E0080": ("comparator", "E0080/attempt-01", "5a28996fd95d6884fbfa7bed86ae61bf91f743b09f796f2f3cf585411098687b", EXPS / "E0080/run_experiment.py",
              "aa8bec03c716c3d9b6f9c168eb6f2a6959c501ed86d8253ed3da0fb24bebda0a", "{s}/fit/segment_best_ema.pt", "grid"),
}
ARMS = tuple(POL)
# (name, seed) -> (checkpoint sha256, look or None, cutoff, exact development F1 or None)
PAIR = {
    ("E0073", 7): ("49ad3382db6cf61439ee8415a0548a0aa23c279e967cf76afc92ca8b5ab5f323", 4312, 0.62, 0.9615831710398197),
    ("E0073", 17): ("1ff967454b73459644b7a2fc1ee219279fe8511394dcdf4467789ffa6acbcaa7", 4288, 0.60, 0.9624798679724336),
    ("B0000", 7): ("a237244e34761f6c4e958fed4818fc3ec6c5f6ac0b3c48d0b6de28cb76451fc5", None, 0.44, None),
    ("B0000", 17): ("336a1dd6007301beb612d12d618b995cac7a54303087695db59de0d05213a546", None, 0.50, None),
    ("E0066", 7): ("a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed", 2817, 0.61, 0.9557088660076261),
    ("E0066", 17): ("d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe", 2837, 0.59, 0.9574747271835804),
    ("E0058", 7): ("512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b", 1439, 0.52, 0.9501421209424734),
    ("E0058", 17): ("2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0", 1376, 0.58, 0.9505489272996783),
    ("E0080", 7): ("62af53ad7f2fa9615b64cb088a841cc90a0135030384237a35d223bc895bd72d", 6929, 0.59, 0.9635673025622964),
    ("E0080", 17): ("f207f5ca4d320e001ff331895c46a294f1d659193616990475d5bb72c230a562", 7156, 0.47, 0.9636045414954424),
}
DEV_MEAN = {"E0073": 0.9620315, "B0000": 0.7568212, "E0066": 0.9565918, "E0058": 0.9503455, "E0080": 0.9635859}
DEV_CONTRAST_QUOTED = {("E0073", "E0066"): 0.005440, ("E0066", "E0058"): 0.006246, ("E0080", "E0073"): 0.001554}


class Fail(Exception):
    pass


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest()


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def utc():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def atomic(path, data):
    """Write path via path.tmp + fsync + rename (a previous incomplete .tmp is overwritten; finished files are never replaced: xb semantics)."""
    path = Path(path)
    if path.exists():
        raise Fail(f"refusing to overwrite {path}")
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(data); f.flush(); os.fsync(f.fileno())
    os.rename(tmp, path)


def dump(path, obj):
    data = (json.dumps(obj, indent=2, allow_nan=False, default=lambda x: x.item() if hasattr(x, "item") else str(x)) + "\n").encode()
    atomic(path, data)
    return hashlib.sha256(data).hexdigest()


def jload(p):
    return json.loads(Path(p).read_text())


def git(*args):
    return subprocess.run(["git", *args], cwd=REPO, capture_output=True, text=True, check=True).stdout.strip()


class Checks:
    """Gate log. A failed gate raises Fail immediately (no gate is ever relaxed)."""
    def __init__(self):
        self.rows = []

    def need(self, name, ok, **detail):
        ok = bool(ok)
        log(f"[{'ok' if ok else 'FAIL'}] {name}" + (f" {detail}" if (detail and not ok) else ""))
        self.rows.append({"name": name, "ok": ok, **detail})
        if not ok:
            raise Fail(f"{name} {detail}")
        return ok


# ------------------------------------------------------------------ memory guard (56 GiB in-run cap) and failure seal
class Tee:
    """Duplicates a stream into the launch's runner.log; close_file() stops the copy (the log is closed before it is sealed)."""
    def __init__(self, stream, f):
        self.stream, self.f = stream, f

    def write(self, s):
        self.stream.write(s)
        if self.f:
            self.f.write(s); self.f.flush()
        return len(s)

    def flush(self):
        self.stream.flush()
        if self.f:
            self.f.flush()

    def isatty(self):
        return False


def start_tee(path):
    f = open(path, "x", buffering=1)
    sys.stdout, sys.stderr = Tee(sys.__stdout__, f), Tee(sys.__stderr__, f)
    return f


def stop_tee(f):
    sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__
    if f is not None and not f.closed:
        f.flush(); os.fsync(f.fileno()); f.close()


def inject(point):
    """Development fault injection (--dev-scratch only): crash simulates a kill (no seal), raise an ordinary failure."""
    if INJECT and INJECT[0] == point:
        log(f"DEV INJECT {point} ({INJECT[1]})")
        if INJECT[1] == "crash":
            os._exit(75)
        raise Fail(f"injected failure at {point}")


def fsync_dir(d):
    fd = os.open(d, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Guard(threading.Thread):
    def __init__(self, att, on_fail, deadline_s=None):
        super().__init__(daemon=True)
        self.att, self.on_fail, self.t0, self.deadline_s = Path(att), on_fail, time.time(), deadline_s
        self.peak_tree_rss = 0; self.stop_flag = False

    @staticmethod
    def tree_rss():
        p = psutil.Process(); total = 0
        for q in [p, *p.children(recursive=True)]:
            try:
                total += q.memory_info().rss
            except Exception:
                pass
        return total

    def run(self):
        while not self.stop_flag:
            rss = self.tree_rss(); self.peak_tree_rss = max(self.peak_tree_rss, rss)
            if rss > CAP_GIB * 2 ** 30:
                self.on_fail(f"process-tree RSS {rss / 2 ** 30:.1f} GiB exceeded the {CAP_GIB} GiB cap"); return
            if self.deadline_s and time.time() - self.t0 > self.deadline_s:
                self.on_fail(f"wall-clock cap {self.deadline_s} s exceeded"); return
            time.sleep(1.0)


def kill_children():
    for q in psutil.Process().children(recursive=True):
        try:
            q.kill()
        except Exception:
            pass


def seal_dir(att, meta, name="artifact-manifest.json"):
    att = Path(att); arts = []
    for p in sorted(att.rglob("*")):
        rel = p.relative_to(att)
        if p.is_file() and p.name not in (name, ".DS_Store") and not p.name.endswith(".tmp") and rel.parts[0] != "tmp":
            arts.append({"path": str(rel), "size_bytes": p.stat().st_size, "sha256": sha(p)})
    man = {**meta, "archive_directory": str(att), "artifact_bytes": sum(a["size_bytes"] for a in arts), "artifacts": arts, "sealed_utc": utc()}
    b = (json.dumps(man, indent=2, allow_nan=False) + "\n").encode()
    atomic(att / name, b)
    back = json.loads((att / name).read_bytes())
    assert (att / name).read_bytes() == b and all(sha(att / x["path"]) == x["sha256"] and (att / x["path"]).stat().st_size == x["size_bytes"] for x in back["artifacts"])
    return hashlib.sha256(b).hexdigest(), man["artifact_bytes"]


def fail_and_seal(att, reason, meta, n, ck, tee_file=None):
    """Terminate the run; record the launch's failure (with the gate log) and seal the attempt directory as failed-manifest-launch-<n>.json.
    Never writes artifact-manifest.json, never deletes anything."""
    kill_children()
    att = Path(att); ldir = att / "launch-records" / f"launch-{n}"
    log(f"FAILED: {reason}")
    stop_tee(tee_file)
    try:
        ldir.mkdir(parents=True, exist_ok=True)
        if not (ldir / "FAILED.json").exists():
            dump(ldir / "FAILED.json", {"reason": reason, "utc": utc(), "launch": n, "gate_log": ck.rows if ck else None})
        name = f"failed-manifest-launch-{n}.json"
        if not (att / name).exists():
            seal_dir(att, {**meta, "status": "failed", "failure": reason, "launch": n}, name=name)
    except Exception:
        traceback.print_exc()


def preflight_fail(out, reason):
    kill_children()
    try:
        if not (Path(out) / "FAILED.json").exists():
            dump(Path(out) / "FAILED.json", {"reason": reason, "utc": utc()})
    except Exception:
        traceback.print_exc()
    log(f"PREFLIGHT FAILED: {reason}")


# ------------------------------------------------------------------ storage and git gates
def storage_checks(ck, target):
    target = Path(target); target.mkdir(parents=True, exist_ok=True)
    if DEV:
        return {"dev_scratch": True}
    ck.need("volume is a mount point", os.path.ismount(VOLUME))
    line = next((x for x in subprocess.run(["mount"], capture_output=True, text=True).stdout.splitlines() if f" on {VOLUME} (" in x), None)
    ck.need("mount line present", line is not None, line=line)
    real = Path(os.path.realpath(target)); vd, rd, td = os.stat(VOLUME).st_dev, os.stat(REPO).st_dev, os.stat(target).st_dev
    ck.need("target on the volume, device differs from the repository's", td == vd and td != rd and VOLUME in real.parents, resolved=str(real), dev=[td, vd, rd])
    free = shutil.disk_usage(target).free
    ck.need("free space >= 1 GiB", free >= 1 << 30, free_bytes=free)
    probe = target / f"write-probe-{time.time_ns()}.txt"; payload = f"C0002 write probe at {time.time_ns()}\n".encode() * 64
    with open(probe, "xb") as f:
        f.write(payload); f.flush(); os.fsync(f.fileno())
    ck.need("write/fsync/read-back probe", probe.read_bytes() == payload, probe=str(probe))
    return {"mount_line": line, "resolved": str(real), "free_bytes": free, "devices": {"target": td, "volume": vd, "repo": rd}}


def git_checks(ck, require_clean_sources):
    ck.need("python is the intel venv", ".venv-intel" in sys.executable, exe=sys.executable)
    ck.need("branch", git("branch", "--show-current") == BRANCH)
    ck.need("freeze commit exists and is an ancestor of HEAD", subprocess.run(["git", "merge-base", "--is-ancestor", FREEZE_COMMIT, "HEAD"], cwd=REPO).returncode == 0)
    ck.need("freeze.md sha256", sha(FREEZE) == FREEZE_SHA)
    ck.need("freeze.md unchanged since the freeze commit", git("diff", FREEZE_COMMIT, "HEAD", "--", FREEZE_REL) == "" and git("status", "--porcelain", "--", FREEZE_REL) == "")
    head = git("rev-parse", "HEAD")
    if require_clean_sources:
        rels = [str(Path(p).relative_to(REPO)) for p in (HERE / "run_confirmation.py", GEN_SH)]
        tracked = subprocess.run(["git", "ls-files", "--error-unmatch", *rels], cwd=REPO, capture_output=True).returncode == 0
        ck.need("runner and gen.sh are committed and unmodified at the launch commit", tracked and git("status", "--porcelain", "--", *rels) == "", head=head)
    return head


def man_items(rec_dir, expect):
    mp = ROOT / rec_dir / "artifact-manifest.json"
    assert sha(mp) == expect, (rec_dir, "manifest digest")
    m = jload(mp)
    return m, {x["path"]: x for x in m["artifacts"]}


def frozen_digest_checks(ck):
    """Manifests, ten checkpoints, runners, historical sources, generator, data manifests. Returns the manifest item tables."""
    items = {}
    for name, (role, rec, msha, runner, rsha, ckrel, ref) in POL.items():
        ck.need(f"{name} manifest sha256", sha(ROOT / rec / "artifact-manifest.json") == msha)
        m, items[name] = man_items(rec, msha)
        if runner is not None:
            snaps = {x["sha256"] for p, x in items[name].items() if p.endswith("run_experiment.py") and "source" in p}
            ck.need(f"{name} committed sealed runner equals the manifest's launch snapshots", sha(runner) == rsha and snaps == {rsha}, sha256=sha(runner), snapshots=sorted(snaps))
    for (name, seed), (want, look, cut, f1) in PAIR.items():
        rec = POL[name][1]; rel = POL[name][5].format(s=seed); p = ROOT / rec / rel; it = items[name].get(rel)
        ck.need(f"checkpoint {name} seed {seed}", it is not None and sha(p) == want == it["sha256"] and p.stat().st_size == it["size_bytes"], path=str(p))
    for seed in SEEDS:
        rel = f"results/{seed}/decoder.yaml"; ck.need(f"B0000 decoder yaml seed {seed}", sha(ROOT / "B0000/attempt-01" / rel) == items["B0000"][rel]["sha256"])
    for k, (p, want) in FROZEN.items():
        ck.need(f"frozen source {k}", sha(p) == want)
    for rel, want in SHIM_SHA.items():
        ck.need(f"historical shim {rel}", sha(SHIM / rel) == want)
    ck.need("H0001 manifest sha256", sha(ROOT / "H0001/attempt-02/artifact-manifest.json") == H1_MANIFEST)
    for name, want in DATA_MANIFESTS.items():
        d = ROOT / "data" / name; ck.need(f"data manifest {name} sha256", sha(d / "artifact-manifest.json") == want)
        for x in jload(d / "artifact-manifest.json")["artifacts"]:
            ck.need(f"data artifact {name}/{x['path']}", (d / x["path"]).stat().st_size == x["size_bytes"] and sha(d / x["path"]) == x["sha256"])
    return items


def julia_checks(ck):
    out = subprocess.run([str(JULIA), "--version"], capture_output=True, text=True)
    ck.need("pinned julia binary runs and is 1.13.2", out.returncode == 0 and out.stdout.strip() == JULIA_VERSION, out=out.stdout)
    ck.need("CausalSets.jl clone stays on main and holds the frozen commit", subprocess.run(["git", "-C", str(CS_CLONE), "branch", "--show-current"], capture_output=True, text=True).stdout.strip() == "main"
            and subprocess.run(["git", "-C", str(CS_CLONE), "cat-file", "-t", CS_COMMIT], capture_output=True, text=True).stdout.strip() == "commit")
    ck.need("gen.sh present", GEN_SH.exists())
    return {"julia_version": out.stdout.strip(), "gen_sh_sha256": sha(GEN_SH)}


# ------------------------------------------------------------------ stack, models, scoring
def loadmod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m); return m


def load_stack(ck):
    import numpy as np, torch, yaml
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    e19 = loadmod(FROZEN["E0019/run_experiment.py"][0], "frozen_e19")
    e4 = e19.load_e0004(); e3 = e4.load_e0003(); e3.load_e0002(); baseline = e3.load_baseline()
    sys.path.insert(0, str(SHIM / "analysis/atom_tables/autoencoder"))
    from evaluate_decoding import metrics, rollout
    from test_parent_scorer import NonlinearScorer
    from train import AtomAutoencoder, get_loader, initialize, prepare
    import QuantumGrav.models.autoregressive_decoder as decoder
    ck.need("decoder module is the frozen file", Path(decoder.__file__).resolve() == FROZEN["decoder"][0].resolve())
    mods = {n: loadmod(p[3], f"sealed_{n}") for n, p in POL.items() if p[3] is not None}
    return SimpleNamespace(np=np, torch=torch, yaml=yaml, e19=e19, e4=e4, baseline=baseline, metrics=metrics, rollout=rollout, NonlinearScorer=NonlinearScorer,
                           AtomAutoencoder=AtomAutoencoder, get_loader=get_loader, initialize=initialize, prepare=prepare, mods=mods)


def build_model(S, name, seed):
    """Each policy is built with its own sealed runner's construction (createB / createB58 closures re-expressed with the runner's module-level installers)."""
    torch = S.torch
    cfg = S.yaml.load((ROOT / f"B0000/attempt-01/results/{seed}/decoder.yaml").read_text(), Loader=S.get_loader())["decoder"]
    torch.manual_seed(seed)
    base, latent, _ = S.initialize(cfg, seed, ATOMS)
    cand = S.e4.birth_gap_scorer(S.NonlinearScorer); e19 = S.e19
    bare = lambda: cand(S.AtomAutoencoder(base, latent, 48, birth_only=False))
    if name == "B0000":
        model = S.NonlinearScorer(S.AtomAutoencoder(base, latent, 48, birth_only=False))      # baseline/run.py's mlp_residual arm (as A0001)
    else:
        M = S.mods[name]
        gg = lambda: M.install_third_local(e19.install_second_neighbor_residual(e19.install_neighbor_residual(M.install_glob(M.install_wide(bare(), seed), seed))))
        gg2 = lambda: M.install_third_local(e19.install_second_neighbor_residual(e19.install_neighbor_residual(M.install_glob2(M.install_glob(M.install_wide(bare(), seed), seed), seed))))
        model = M.install_branch(gg(), seed) if name == "E0058" else M.install_branch2(M.install_branch(gg2(), seed), seed)
    want, look, cut, f1 = PAIR[(name, seed)]
    path = ROOT / POL[name][1] / POL[name][5].format(s=seed)
    ckpt = torch.load(path, weights_only=True, map_location="cpu")
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval().requires_grad_(False)
    if look is not None:
        assert ckpt.get("epoch") == look, (name, seed, ckpt.get("epoch"), look)
    return model, {"tensors": len(ckpt["model"]), "parameters": sum(v.numel() for v in ckpt["model"].values()), "epoch": ckpt.get("epoch")}


def encode_all(S, model, prep):
    torch = S.torch; zs = []
    with torch.no_grad():
        for i in range(0, len(prep[0]), CHUNK):
            z = model.encode(*[p[i:i + CHUNK] for p in prep[:3]])
            assert z.dtype == torch.float32 and tuple(z.shape[1:]) == (ATOMS, 16) and bool(torch.isfinite(z).all())
            zs.append(z)
    return torch.cat(zs)


def rollout_codes(S, model, z, cutoff):
    """Free greedy rollout (newest-first, strict probability > cutoff, generated history only) from the codes alone."""
    out = []
    with S.torch.no_grad():
        for i in range(0, len(z), CHUNK):
            out.append(S.rollout(model, model.residual(z[i:i + CHUNK]), cutoff))
    return S.torch.cat(out)


def per_graph(S, pred, target):
    m = S.metrics(pred.unsqueeze(1), target)
    tp = (pred & target).sum((-1, -2)).long()
    return {"f1": m["f1"][:, 0].double().numpy(), "precision": m["precision"][:, 0].double().numpy(), "recall": m["recall"][:, 0].double().numpy(), "exact": m["exact"][:, 0].numpy(),
            "tp": tp.numpy(), "pred_links": pred.sum((-1, -2)).long().numpy(), "true_links": target.sum((-1, -2)).long().numpy()}


def col(c):
    return int(round(c * 100)) - 1


def archived_dev(name, seed, items, np):
    """Archived per-graph development F1 at the locked cutoff, from the reference the freeze names for each policy (digest-verified against its sealed manifest)."""
    cut = PAIR[(name, seed)][2]; rec = POL[name][1]

    def grid(path, rel, manifest_items):
        it = manifest_items[rel]; assert sha(path) == it["sha256"] and path.stat().st_size == it["size_bytes"], rel
        g = np.load(path); assert g.shape in ((99, 64), (64, 99)), g.shape
        g = g if g.shape == (99, 64) else g.T
        return g[col(cut)].astype(float)
    if name == "B0000":
        rel = f"results/{seed}/per_graph.json"; assert sha(ROOT / rec / rel) == items["B0000"][rel]["sha256"]
        return np.array([x["mlp_residual"]["f1"] for x in jload(ROOT / rec / rel)], dtype=float), f"{rec}/{rel} mlp_residual.f1"
    if name == "E0058":
        rel = f"{seed}/per_graph.json"; assert sha(ROOT / rec / rel) == items[name][rel]["sha256"]
        rows = np.array([x["ema"]["matched"]["f1"] for x in jload(ROOT / rec / rel)], dtype=float)
        g = grid(ROOT / rec / f"{seed}/ema/grid_f1_per_graph_99_thresholds.npy", f"{seed}/ema/grid_f1_per_graph_99_thresholds.npy", items[name])
        assert np.abs(rows - g).max() <= TOL, "E0058 rows vs grid"
        return rows, f"{rec}/{rel} ema.matched.f1 (agrees with the sealed grid column)"
    if name == "E0066":
        _, h1 = man_items("H0001/attempt-02", H1_MANIFEST); rel = f"sarm/E0066_ema_{seed}_host_grid.npy"
        return grid(ROOT / "H0001/attempt-02" / rel, rel, h1), f"H0001/attempt-02/{rel} column {col(cut)}"
    rel = f"{seed}/ema/grid_f1_per_graph_99_thresholds.npy"                       # E0073 attempt-02 / E0080: the record's own sealed grid, cutoff column
    return grid(ROOT / rec / rel, rel, items[name]), f"{rec}/{rel} column {col(cut)}"


# ------------------------------------------------------------------ preflight
def preflight(label):
    out = C2 / label; t0 = time.time(); ck = Checks()
    if out.exists():
        sys.exit(f"refusing: preflight label folder {out} already exists (use a new --preflight-label; nothing is written)")
    out.mkdir(parents=True)
    guard = Guard(out, lambda r: (preflight_fail(out, r), os._exit(70)))
    guard.start()
    try:
        head = git_checks(ck, False)
        store = storage_checks(ck, out)
        items = frozen_digest_checks(ck)
        jl = julia_checks(ck)
        S = load_stack(ck); np, torch = S.np, S.torch
        folds, members = S.baseline.read_pilot(PILOT)                      # train and validation payloads only; the test fold is never read
        cohort = jload(ROOT / "B0000/attempt-01/results/cohort.json")
        ck.need("development members equal B0000 cohort.json validation", members["validation"] == cohort["validation"] and len(folds["validation"]) == 64)
        dev = folds["validation"]; prep = S.prepare(dev)
        ck.need("development target is the observed cover", bool(torch.equal(prep[-2], dev)))
        rep = {}; rows = {}; secs = {}; rss_after = {}
        for (name, seed), (want, look, cut, f1x) in PAIR.items():
            t1 = time.time(); model, info = build_model(S, name, seed)
            ck.need(f"strict load {name} seed {seed}", True, **info)
            z = encode_all(S, model, prep); pred = rollout_codes(S, model, z, cut); secs[f"{name}_{seed}"] = time.time() - t1
            valid = S.baseline.valid_cover(pred); pg = per_graph(S, pred, dev)
            ref, how = archived_dev(name, seed, items, np)
            diff = float(np.abs(pg["f1"] - ref).max())
            rep[f"{name}_{seed}"] = {"policy": name, "seed": seed, "cutoff": cut, "look": look, "replayed_mean": float(pg["f1"].mean()), "reference_mean": float(ref.mean()), "max_abs_per_graph_diff": diff,
                                     "reference": how, "valid_covers": int(valid.sum()), "freeze_exact_dev_f1": f1x, "seconds": secs[f"{name}_{seed}"]}
            rows[f"{name}_{seed}"] = {"reference_f1": ref.tolist(), "replayed_f1": pg["f1"].tolist()}
            ck.need(f"replay {name} seed {seed}: every graph within {TOL} of the archived reference", diff <= TOL, **rep[f"{name}_{seed}"])
            if f1x is not None:
                ck.need(f"{name} seed {seed}: archived and replayed mean equal the freeze's exact development F1", abs(float(ref.mean()) - f1x) <= 1e-12 and abs(float(pg["f1"].mean()) - f1x) <= TOL,
                        archived=float(ref.mean()), replayed=float(pg["f1"].mean()), freeze=f1x)
            del model, z, pred
        for name in ARMS:
            m = (rep[f"{name}_7"]["reference_mean"] + rep[f"{name}_17"]["reference_mean"]) / 2
            ck.need(f"{name} development mean equals the freeze's {DEV_MEAN[name]}", abs(m - DEV_MEAN[name]) < 5e-8, mean=m)
        dsm = {n: np.mean([np.array(rows[f"{n}_{s}"]["reference_f1"]) for s in SEEDS], axis=0) for n in ARMS}
        quoted = {f"{a}-{b}": {"value": float((dsm[a] - dsm[b]).mean()), "freeze_quoted": q} for (a, b), q in DEV_CONTRAST_QUOTED.items()}
        peak_mib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        proj = len(PAIR) * peak_mib / 1024
        ck.need(f"projected parallel peak (10 x process peak {peak_mib:.0f} MiB) <= {PROJ_GIB} GiB", proj <= PROJ_GIB, projected_gib=proj)
        mem = {"process_peak_rss_mib": peak_mib, "tree_peak_rss_mib_sampled": guard.peak_tree_rss / 2 ** 20, "projected_parallel_scoring_peak_gib": proj, "cap_gib": CAP_GIB, "projection_limit_gib": PROJ_GIB,
               "note": "scoring is sequential in this runner; the projection assumes all ten pairs in parallel, each at the whole process peak"}
        env = {"python": sys.version, "executable": sys.executable, "platform": platform.platform(), "machine": platform.machine(), "argv": sys.argv, "head": head,
               "git_status_porcelain": subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout,
               "versions": {"numpy": np.__version__, "torch": torch.__version__, "yaml": S.yaml.__version__}, "threads": torch.get_num_threads()}
        sources = {str(p.relative_to(REPO)): sha(p) for p in (HERE / "run_confirmation.py", GEN_SH, FREEZE, GEN_PATH)}
        ck.need("source digests recorded for run_confirmation.py and gen.sh", all(k in sources for k in SRC_KEYS))
        res = {"all_passed": True, "checks": ck.rows, "replay": rep, "development_contrasts_informational": quoted, "memory": mem, "storage": store, "julia": jl, "environment": env,
               "source_sha256": sources, "seconds": time.time() - t0, "projected_scoring_seconds_256_graphs": 4 * sum(secs.values()), "non_evidential": True}
        dump(out / "dev_per_graph.json", rows)
        h = dump(out / "preflight.json", res)
        log(f"PREFLIGHT PASSED preflight.json sha256 {h}; peak RSS {peak_mib:.0f} MiB; {time.time() - t0:.0f} s")
        return res
    except BaseException as e:
        if not (out / "FAILED.json").exists():
            dump(out / "FAILED.json", {"error": repr(e), "traceback": traceback.format_exc(), "checks": ck.rows, "utc": utc()})
        raise
    finally:
        guard.stop_flag = True


# ------------------------------------------------------------------ data
def parse_links(path, count=None, seed0=None):
    raw = Path(path).read_bytes(); c, n, sd = struct.unpack_from("<iii", raw, 0); pos = 12; graphs = []; presorted = True
    if count is not None and (c, n, sd) != (count, ATOMS, seed0):
        raise Fail(f"header {(c, n, sd)}")
    for _ in range(c):
        k, = struct.unpack_from("<i", raw, pos); pos += 4
        e = list(struct.iter_unpack("<ii", raw[pos:pos + 8 * k])); pos += 8 * k
        assert len(set(e)) == k and all(0 <= u < v < ATOMS for u, v in e)
        presorted &= (e == sorted(e)); graphs.append(sorted(e))
    assert pos == len(raw)
    return (c, n, sd), graphs, raw, presorted


def fingerprint(edges):
    return hashlib.sha256((f"{ATOMS}:" + "".join(f"{p},{c};" for p, c in edges)).encode()).hexdigest()


def dual(edges):
    return sorted((ATOMS - 1 - v, ATOMS - 1 - u) for u, v in edges)


def gstats(edges):
    import numpy as np
    indeg = np.zeros(ATOMS, int); outdeg = np.zeros(ATOMS, int); chain = np.ones(ATOMS, int)
    for u, v in edges:
        outdeg[u] += 1; indeg[v] += 1
    for u, v in sorted(edges, key=lambda x: x[1]):
        chain[v] = max(chain[v], chain[u] + 1)
    return len(edges), int(indeg.max()), int(outdeg.max()), int(chain.max())


def np_valid(A):
    """Independent numpy validity: strictly upper triangular and no edge implied by a longer path."""
    import numpy as np
    if np.tril(A).any():
        return False
    R = A.copy()
    for k in range(ATOMS):
        R |= R[:, k:k + 1] & R[k:k + 1, :]
    longer = (A.astype(np.int32) @ R.astype(np.int32)) > 0
    return not (A & longer).any()


def data_checks(cfg, S, ck, strict_ks):
    """Freeze checks 1-4 on the new cohort. Returns the results dict; raises Fail on any failure (KS only if strict_ks)."""
    import numpy as np
    from scipy.stats import ks_2samp
    att, data, count, seed0 = cfg["att"], cfg["data"], cfg["count"], cfg["seed0"]; info = jload(att / "gen-info.json")
    hdr, graphs, raw, presorted = parse_links(data / "links.bin", count, seed0)
    cover = S.torch.zeros(count, ATOMS, ATOMS, dtype=S.torch.bool)
    for i, e in enumerate(graphs):
        for u, v in e:
            cover[i, u, v] = True
    valid = S.baseline.valid_cover(cover); res = {"checks": {}}
    c2 = {"header": list(hdr), "parsed_graph_count": len(graphs), "all_64_atoms": hdr[1] == ATOMS, "edge_lists_sorted_in_file": presorted, "valid_ordered_cover_graphs": int(valid.sum()),
          "independent_numpy_valid": int(sum(np_valid(cover[i].numpy()) for i in range(count)))}
    c2["passed"] = bool(valid.all()) and c2["independent_numpy_valid"] == count and len(graphs) == count
    res["checks"]["2_validity"] = c2
    t1 = (att / "data-checks/threads1_first64.bin").read_bytes(); n1 = struct.unpack_from("<iii", t1, 0); m = min(64, count)
    c1 = {"single_thread_header": list(n1), "samples_compared": m, "bytes_compared": len(t1) - 12, "single_thread_sha256": hashlib.sha256(t1).hexdigest(), "threaded_threads": info["threads"]}
    # the first m graphs of the threaded file are the first m graphs of the single-thread file, byte for byte
    _, g1, _, _ = parse_links(att / "data-checks/threads1_first64.bin")
    c1["passed"] = n1 == (m, ATOMS, seed0) and g1 == graphs[:m] and t1[12:] == raw[12:12 + len(t1) - 12]
    res["checks"]["1_thread_invariance"] = c1
    fp = [fingerprint(e) for e in graphs]; fpd = [fingerprint(dual(e)) for e in graphs]
    folds, co = S.baseline.read_pilot(PILOT)                                  # train and validation payloads only
    tr = [sorted((int(u), int(v)) for u, v in g.nonzero().tolist()) for g in folds["train"]]; dv = [sorted((int(u), int(v)) for u, v in g.nonzero().tolist()) for g in folds["validation"]]
    ftr = [fingerprint(e) for e in tr]; fdv = [fingerprint(e) for e in dv]
    assert ftr == [r["ordered_cover_sha256"] for r in co["train"]] and fdv == [r["ordered_cover_sha256"] for r in co["validation"]]
    split = jload(PILOT / "split.json"); assert sha(PILOT / "split.json") == S.baseline.SPLIT_SHA
    p512 = [s["ordered_cover_sha256"] for s in split["samples"].values()]; assert len(p512) == 512        # fingerprints recorded in the split file only
    srcs = {"pilot_train_384": (ftr, [fingerprint(dual(e)) for e in tr]), "pilot_validation_64": (fdv, [fingerprint(dual(e)) for e in dv]), "pilot_all_512_split_file": (p512, None)}
    for name, want in DATA_MANIFESTS.items():
        d = ROOT / "data" / name; man = jload(d / "artifact-manifest.json"); _, g, _, _ = parse_links(d / "links.bin"); f = [fingerprint(e) for e in g]
        assert sha(d / "artifact-manifest.json") == want and f == [x["ordered_cover_sha256"] for x in man["graphs"]]
        srcs[name] = (f, [fingerprint(dual(e)) for e in g])
    new, newd = set(fp), set(fpd); sd = [i for i in range(count) if fp[i] == fpd[i]]
    c3 = {"cohort_duplicates_ordered": count - len(new), "cohort_duplicates_dual_excluding_self_dual": sum(1 for i in range(count) if fp[i] in newd and i not in set(sd)), "self_dual_count": len(sd),
          "self_dual_indices_1based": [i + 1 for i in sd], "pilot_test_payload_read": False, "per_source": {}}
    for name, (f, fd) in srcs.items():
        P = set(f); PD = set(fd) if fd is not None else None
        r = {"graphs": len(f), "new_equals_source": len(new & P), "new_dual_equals_source": len(newd & P)}
        if PD is not None:
            r["new_equals_source_dual"] = len(new & PD)
        c3["per_source"][name] = r
    c3["passed"] = c3["cohort_duplicates_ordered"] == 0 and c3["cohort_duplicates_dual_excluding_self_dual"] == 0 and all(v == 0 for r in c3["per_source"].values() for k, v in r.items() if k != "graphs")
    res["checks"]["3_overlap"] = c3
    Sn = np.array([gstats(e) for e in graphs]); St = np.array([gstats(e) for e in tr]); c4 = {"method": "scipy.stats.ks_2samp two-sided vs the 384 pilot training graphs", "n_new": count, "tests": {}}
    for j, nm in enumerate(("cover_links", "max_in_degree", "max_out_degree", "longest_chain_atoms")):
        r = ks_2samp(Sn[:, j], St[:, j]); c4["tests"][nm] = {"ks_statistic": float(r.statistic), "p_value": float(r.pvalue), "new_mean": float(Sn[:, j].mean()), "pilot_train_mean": float(St[:, j].mean())}
    c4["passed"] = all(t["p_value"] >= 0.001 for t in c4["tests"].values()); c4["stops_run"] = bool(strict_ks)
    res["checks"]["4_distribution"] = c4
    res["checks_1_to_3_passed"] = all(res["checks"][k]["passed"] for k in ("1_thread_invariance", "2_validity", "3_overlap")); res["check_4_passed"] = c4["passed"]
    res["all_checks_1_to_4_passed"] = res["checks_1_to_3_passed"] and c4["passed"]
    dump(att / "data-checks/data_checks.json", res)
    ck.need("data checks 1-3 (thread invariance, validity, overlap)", res["checks_1_to_3_passed"], **{k: v["passed"] for k, v in res["checks"].items()})
    if strict_ks:
        ck.need("data check 4 (KS p >= 0.001 on all four statistics)", c4["passed"], tests=c4["tests"])
    else:
        log(f"KS (reported, not a stop in smoke): " + ", ".join(f"{k} p={v['p_value']:.4g}" for k, v in c4["tests"].items()))
    return res, graphs, fp


def seal_data(cfg, res, graphs, fp):
    data, count, seed0, att = cfg["data"], cfg["count"], cfg["seed0"], cfg["att"]; info = jload(att / "gen-info.json")
    arts = [{"path": p, "size_bytes": (data / p).stat().st_size, "sha256": sha(data / p)} for p in ("links.bin", "generation.log")]
    man = {"experiment_id": f"C0002-data-{cfg['data'].name}", "non_evidential": cfg["smoke"], "directory": str(data), "generator": "experiments/E0039/generate.jl", "generator_sha256": GEN_SHA, "freeze_commit": FREEZE_COMMIT,
           "freeze_sha256": FREEZE_SHA, "causalsets_commit": info["causalsets_commit"], "julia_version": info["julia_version"], "command": info["command"], "threads": info["threads"], "count": count, "atoms": ATOMS,
           "base_seed": seed0, "seed_rule": f"sample k (1..{count}) uses Xoshiro({seed0} + k)", "format": "little-endian Int32: count, atoms, base seed, then per graph edge count and zero-based (source, destination) pairs",
           "data_checks_summary": {k: {kk: vv for kk, vv in v.items() if kk != "tests"} for k, v in res["checks"].items() if k != "4_distribution"} | {"4_distribution": {t: x["p_value"] for t, x in res["checks"]["4_distribution"]["tests"].items()}},
           "graphs": [{"index": i + 1, "seed": seed0 + i + 1, "ordered_cover_sha256": fp[i], "edge_count": len(graphs[i])} for i in range(count)], "artifacts": arts}
    out = data / "artifact-manifest.json"; b = (json.dumps(man, indent=2, allow_nan=False) + "\n").encode()
    atomic(out, b)
    assert out.read_bytes() == b and all(sha(data / x["path"]) == x["sha256"] for x in json.loads(b)["artifacts"])
    return hashlib.sha256(b).hexdigest()


def stage_generate(cfg, ck):
    att, data = cfg["att"], cfg["data"]
    if (att / "stages/generate.done").exists():
        return
    if data.exists():                       # an interrupted generation: preserve it (rename, never delete) and regenerate from the recorded seed
        stamp = time.strftime("%Y%m%dT%H%M%S"); data.rename(data.with_name(f"{data.name}-incomplete-{stamp}"))
        pres = att / f"incomplete-generation-{stamp}"; pres.mkdir()
        for nme in ("data-checks", "gen-info.json", "gen-command.txt", "gen-time.txt", "julia-version.txt", "gen-threads.txt"):
            if (att / nme).exists():
                (att / nme).rename(pres / nme)
    (att / "logs").mkdir(exist_ok=True)
    t0 = time.time()
    with open(att / "logs/gen.log", "ab") as lf:
        r = subprocess.run(["bash", str(GEN_SH), str(att), str(data), str(cfg["count"]), str(cfg["seed0"])], stdout=lf, stderr=subprocess.STDOUT)
    ck.need("generator wrapper exited 0", r.returncode == 0, log=str(att / "logs/gen.log"))
    cfg["gen_seconds"] = time.time() - t0
    (att / "stages").mkdir(exist_ok=True); atomic(att / "stages/generate.done", json.dumps({"seconds": cfg["gen_seconds"], "utc": utc()}).encode())


def gen_rss_mib(att):
    t = (Path(att) / "gen-time.txt")
    if not t.exists():
        return None
    for line in t.read_text().splitlines():
        if "maximum resident set size" in line:
            return int(line.split()[0]) / 2 ** 20
    return None


# ------------------------------------------------------------------ scoring, rescore, analysis, report
def stage_score(cfg, S, ck, graphs, fp):
    import numpy as np
    att, count, seed0 = cfg["att"], cfg["count"], cfg["seed0"]
    if (att / "stages/score.done").exists():
        return
    if (att / "stages/score.started").exists():
        raise Fail("partial scoring from an earlier launch (stages/score.started without score.done): re-running inference needs the coordinator's approval; stopping and not re-scoring")
    (att / "scores").mkdir(exist_ok=True); torch = S.torch
    target = torch.zeros(count, ATOMS, ATOMS, dtype=torch.bool)
    for i, e in enumerate(graphs):
        for u, v in e:
            target[i, u, v] = True
    prep = S.prepare(target); ck.need("cohort target is the observed cover", bool(torch.equal(prep[-2], target)))
    atomic(att / "stages/score.started", json.dumps({"utc": utc()}).encode()); inject("after-score-started")        # marker before the first inference
    gseeds = [seed0 + k + 1 for k in range(count)]; donor = torch.arange(count).roll(1)
    rows = []; summary = {}; packs = {}; secs = {}
    def add(arm, seed, cut, pg, valid):
        for k in range(count):
            rows.append({"arm": arm, "seed": seed, "graph_index": k + 1, "generator_seed": gseeds[k], "cutoff": cut, "f1": float(pg["f1"][k]), "precision": float(pg["precision"][k]), "recall": float(pg["recall"][k]),
                         "exact": bool(pg["exact"][k]), "valid_cover": bool(valid[k]), "pred_links": int(pg["pred_links"][k]), "true_links": int(pg["true_links"][k]), "tp": int(pg["tp"][k]),
                         "missed": int(pg["true_links"][k] - pg["tp"][k]), "false_links": int(pg["pred_links"][k] - pg["tp"][k])})
    for (name, seed), (want, look, cut, _) in PAIR.items():                  # each policy and seed is scored once
        t1 = time.time(); model, info = build_model(S, name, seed)
        z = encode_all(S, model, prep); pred = rollout_codes(S, model, z, cut); valid = S.baseline.valid_cover(pred).numpy(); pg = per_graph(S, pred, target)
        secs[f"{name}_{seed}"] = time.time() - t1; add(name, seed, cut, pg, valid); packs[f"{name}_{seed}"] = np.packbits(pred.numpy().reshape(count, -1), axis=1)
        summary[f"{name}_{seed}"] = {"cutoff": cut, "mean_f1": float(pg["f1"].mean()), "mean_precision": float(pg["precision"].mean()), "mean_recall": float(pg["recall"].mean()), "exact_matches": int(pg["exact"].sum()),
                                     "valid_covers": int(valid.sum()), "seconds": secs[f"{name}_{seed}"]}
        if name == "E0073":                                                   # control: codes cyclically shifted by one graph, scored against the recipient's own cover
            zs = z[donor]; pred_s = rollout_codes(S, model, zs, cut); valid_s = S.baseline.valid_cover(pred_s).numpy(); sh = per_graph(S, pred_s, target)
            add("E0073_shuffled", seed, cut, sh, valid_s); packs[f"E0073_shuffled_{seed}"] = np.packbits(pred_s.numpy().reshape(count, -1), axis=1)
            summary[f"{name}_{seed}"].update({"shuffled_mean_f1": float(sh["f1"].mean()), "matched_minus_shuffled": float(pg["f1"].mean() - sh["f1"].mean()), "control_large_and_positive": bool(pg["f1"].mean() - sh["f1"].mean() > CONTROL_MIN)})
        log(f"{name} seed {seed} cutoff {cut}: mean F1 {summary[f'{name}_{seed}']['mean_f1']:.6f} ({secs[f'{name}_{seed}']:.1f} s)")
        del model, z, pred
    import io
    buf = io.StringIO(); w = csv.DictWriter(buf, list(rows[0])); w.writeheader(); w.writerows(rows); atomic(att / "scores/per_graph_rows.csv", buf.getvalue().encode())
    bio = io.BytesIO(); np.savez_compressed(bio, **packs); atomic(att / "scores/rollout_covers_packed.npz", bio.getvalue())
    dump(att / "scores/score_summary.json", {"summary": summary, "seconds_per_pair": secs, "donor": f"arange({count}).roll(1)", "chunk": CHUNK, "control_threshold": CONTROL_MIN, "non_evidential": cfg["smoke"]})
    atomic(att / "stages/score.done", b"{}")


def stage_rescore(cfg, ck):
    """Independent rescore from the archived cover tensors and an independent parse of links.bin (pure numpy, no torch metrics)."""
    import numpy as np
    att, count, seed0 = cfg["att"], cfg["count"], cfg["seed0"]
    if (att / "stages/rescore.done").exists():
        return
    _, graphs, _, _ = parse_links(cfg["data"] / "links.bin", count, seed0)
    tgt = np.zeros((count, ATOMS, ATOMS), dtype=bool)
    for i, e in enumerate(graphs):
        for u, v in e:
            tgt[i, u, v] = True
    packs = np.load(att / "scores/rollout_covers_packed.npz"); rows = list(csv.DictReader(open(att / "scores/per_graph_rows.csv"))); worst = 0.0; bad = 0
    for r in rows:
        key = f"{r['arm']}_{r['seed']}"; k = int(r["graph_index"]) - 1
        pred = np.unpackbits(packs[key][k])[:ATOMS * ATOMS].reshape(ATOMS, ATOMS).astype(bool); t = tgt[k]
        tp = int((pred & t).sum()); p = int(pred.sum()); n = int(t.sum())
        prec = tp / p if p > 0 else float(n == 0); rec = tp / n if n > 0 else float(p == 0); f1 = 2 * tp / (p + n) if p + n > 0 else 1.0
        d = max(abs(f1 - float(r["f1"])), abs(prec - float(r["precision"])), abs(rec - float(r["recall"]))); worst = max(worst, d)
        same = (tp == int(r["tp"]) and p == int(r["pred_links"]) and n == int(r["true_links"]) and bool((pred == t).all()) == (r["exact"] == "True") and np_valid(pred) == (r["valid_cover"] == "True"))
        bad += (not same)
    ck.need("independent rescore: counts, exact and validity identical, F1/precision/recall within 1e-6", bad == 0 and worst <= TOL, rows=len(rows), mismatching_rows=bad, max_abs_metric_diff=worst)
    dump(att / "scores/rescore.json", {"rows_rescored": len(rows), "mismatching_rows": bad, "max_abs_metric_diff": worst, "method": "numpy from packed rollout covers and an independent parse of links.bin"})
    atomic(att / "stages/rescore.done", b"{}")


def stage_analyse(cfg):
    import numpy as np
    att, count = cfg["att"], cfg["count"]
    if (att / "analysis/analysis.json").exists():
        return
    (att / "analysis").mkdir(exist_ok=True)
    pre = jload(cfg["pre_path"]); dev_seed = {(v["policy"], v["seed"]): v["reference_mean"] for v in pre["replay"].values()}
    f1, mi, fl, ex, va, pl, tl = ({} for _ in range(7))
    for r in csv.DictReader(open(att / "scores/per_graph_rows.csv")):
        key = (r["arm"], int(r["seed"])); i = int(r["graph_index"]) - 1
        for d, name, fn in ((f1, "f1", float), (mi, "missed", float), (fl, "false_links", float), (ex, "exact", lambda x: x == "True"), (va, "valid_cover", lambda x: x == "True"), (pl, "pred_links", float), (tl, "true_links", float)):
            d.setdefault(key, np.zeros(count))[i] = fn(r[name])
    rng = np.random.default_rng(BOOT_SEED); idx = np.stack([rng.integers(0, count, count) for _ in range(RESAMPLES)])

    def ci(v):
        b = v[idx].mean(axis=1)
        return {"mean": float(v.mean()), "lo": float(np.percentile(b, 2.5)), "hi": float(np.percentile(b, 97.5))}
    sm = {a: np.mean([f1[(a, s)] for s in SEEDS], axis=0) for a in ARMS}; res = {"non_evidential": cfg["smoke"], "bootstrap": {"resamples": RESAMPLES, "rng": f"numpy default_rng({BOOT_SEED}); integers(0,{count},{count}) per resample (one index matrix shared by every paired contrast)", "interval": "95% percentile", "graphs": count}}
    res["policies"] = {a: {"role": POL[a][0], "seed_means": {str(s): ci(f1[(a, s)]) for s in SEEDS}, "overall": ci(sm[a]), "development_seed_means": {str(s): dev_seed[(a, s)] for s in SEEDS}, "development_mean": DEV_MEAN[a],
                           "cohort_minus_development": float(sm[a].mean() - DEV_MEAN[a]), "exact_matches": {str(s): int(ex[(a, s)].sum()) for s in SEEDS}, "valid_covers": {str(s): int(va[(a, s)].sum()) for s in SEEDS},
                           "total_missed_links": {str(s): int(mi[(a, s)].sum()) for s in SEEDS}, "total_false_links": {str(s): int(fl[(a, s)].sum()) for s in SEEDS},
                           "total_predicted_links": {str(s): int(pl[(a, s)].sum()) for s in SEEDS}, "total_true_links": int(tl[(a, 7)].sum())} for a in ARMS}

    def contrast(a, b):
        c = ci(sm[a] - sm[b]); c["seed_deltas"] = {str(s): float((f1[(a, s)] - f1[(b, s)]).mean()) for s in SEEDS}; c["both_seeds_positive"] = all(v > 0 for v in c["seed_deltas"].values())
        c["lower_endpoint_exceeds_zero"] = c["lo"] > 0; c["development"] = DEV_MEAN[a] - DEV_MEAN[b]; c["development_seed_deltas"] = {str(s): dev_seed[(a, s)] - dev_seed[(b, s)] for s in SEEDS}
        c["cohort_minus_development"] = c["mean"] - c["development"]; c["graphs_favouring_first"] = int(((sm[a] - sm[b]) > 0).sum()); c["graphs_favouring_second"] = int(((sm[a] - sm[b]) < 0).sum()); return c
    res["primary_E0073_minus_B0000"] = contrast("E0073", "B0000")
    res["descriptive_contrasts"] = {f"{a}-{b}": {**contrast(a, b), "development_quoted_in_freeze": DEV_CONTRAST_QUOTED[(a, b)]} for a, b in DEV_CONTRAST_QUOTED}
    ctrl = {}
    for s in SEEDS:
        m_, s_ = f1[("E0073", s)], f1[("E0073_shuffled", s)]; ctrl[str(s)] = {"matched": ci(m_), "shuffled": ci(s_), "matched_minus_shuffled": ci(m_ - s_), "large_and_positive_gt_%s" % CONTROL_MIN: bool((m_ - s_).mean() > CONTROL_MIN)}
    res["shuffled_control_E0073"] = ctrl
    res["runtime_seconds"] = jload(att / "scores/score_summary.json")["seconds_per_pair"]
    dump(att / "analysis/analysis.json", res)


def stage_report(cfg, meta):
    att = cfg["att"]
    if (att / "report.md").exists():
        return
    A = jload(att / "analysis/analysis.json"); D = jload(att / "data-checks/data_checks.json"); sc = jload(att / "scores/score_summary.json"); P = A["policies"]; L = []
    f = lambda c: f"{c['mean']:.6f} [{c['lo']:.6f}, {c['hi']:.6f}]"
    L += [f"# C0002 {'SMOKE (non-evidential) ' if cfg['smoke'] else ''}confirmation report", "", f"- Cohort: {cfg['count']} graphs of {ATOMS} atoms, base seed {cfg['seed0']} (seeds {cfg['seed0'] + 1}-{cfg['seed0'] + cfg['count']}), data `{cfg['data']}`.",
          f"- Freeze commit `{FREEZE_COMMIT}`, freeze.md SHA-256 `{FREEZE_SHA}`; launch commit `{meta['launch_commit']}`.", f"- Bootstrap: {A['bootstrap']['rng']}, {RESAMPLES} resamples, 95% percentile.", "",
          "## Data checks", "", f"- 1 thread invariance: {D['checks']['1_thread_invariance']['passed']}; 2 validity: {D['checks']['2_validity']['passed']}; 3 overlap: {D['checks']['3_overlap']['passed']}; 4 KS: {D['checks']['4_distribution']['passed']}.",
          "- KS p-values: " + ", ".join(f"{k} {v['p_value']:.4g}" for k, v in D["checks"]["4_distribution"]["tests"].items()),
          f"- Self-dual graphs in the cohort: {D['checks']['3_overlap']['self_dual_count']}; duplicates in the cohort: {D['checks']['3_overlap']['cohort_duplicates_ordered']}.", "", "## Absolute levels (seed-averaged per graph)", "",
          "| Policy | Cohort F1 [95% CI] | Development mean | Cohort minus development | Seed 7 | Seed 17 | Exact (7/17) | Valid covers (7/17) | Missed / false links (7) |", "| --- | --- | ---: | ---: | ---: | ---: | --- | --- | --- |"]
    for a in ARMS:
        p = P[a]; L.append(f"| {a} ({p['role']}) | {f(p['overall'])} | {p['development_mean']:.7f} | {p['cohort_minus_development']:+.6f} | {p['seed_means']['7']['mean']:.6f} | {p['seed_means']['17']['mean']:.6f} | {p['exact_matches']['7']}/{p['exact_matches']['17']} | {p['valid_covers']['7']}/{p['valid_covers']['17']} | {p['total_missed_links']['7']} / {p['total_false_links']['7']} |")
    pr = A["primary_E0073_minus_B0000"]
    L += ["", "## Primary: E0073 EMA minus B0000", "", f"- Mean paired difference {f(pr)}; lower endpoint exceeds zero: {pr['lower_endpoint_exceeds_zero']}; seed deltas {pr['seed_deltas']}; development difference {pr['development']:+.6f}.", "", "## Descriptive contrasts", "",
          "| Contrast | Cohort [95% CI] | Seed deltas | Development (quoted) | Cohort minus development | Graphs favouring first / second |", "| --- | --- | --- | ---: | ---: | --- |"]
    for k, c in A["descriptive_contrasts"].items():
        L.append(f"| {k} | {f(c)} | {c['seed_deltas']} | {c['development']:+.6f} ({c['development_quoted_in_freeze']:+.6f}) | {c['cohort_minus_development']:+.6f} | {c['graphs_favouring_first']} / {c['graphs_favouring_second']} |")
    L += ["", "## Shuffled-code control (E0073 EMA, codes shifted by one graph)", ""]
    for s, c in A["shuffled_control_E0073"].items():
        L.append(f"- Seed {s}: matched {c['matched']['mean']:.6f}, shuffled {c['shuffled']['mean']:.6f}, matched minus shuffled {f(c['matched_minus_shuffled'])}.")
    L += ["", "## Runtime", "", "- Seconds per policy-seed pair (encode, rollout, metrics; 256-graph chunks of 64): " + ", ".join(f"{k} {v:.1f}" for k, v in sc["seconds_per_pair"].items()) + ".", f"- Generation seconds: {meta.get('gen_seconds')}."]
    if cfg["smoke"]:
        L += ["", "Smoke run: non-evidential, 8 graphs, never reused."]
    atomic(att / "report.md", ("\n".join(L) + "\n").encode())


# ------------------------------------------------------------------ cohort pipeline shared by smoke and execute
def snapshot(att, n, S_extra=()):
    snap = att / f"launch-records/launch-{n}/source-snapshots"; snap.mkdir(parents=True, exist_ok=True); files = {}
    for p in (HERE / "run_confirmation.py", GEN_SH, FREEZE, GEN_PATH, *S_extra):
        dst = snap / (p.parent.name + "__" + p.name)
        if not dst.exists():
            shutil.copyfile(p, dst)
        files[str(p)] = {"snapshot": str(dst), "sha256": sha(p)}
    return files


def bind_preflight(ck, label):
    """B2: the run is bound to a passing preflight of exactly these run_confirmation.py and gen.sh."""
    path = REAL_C2 / label / "preflight.json"
    ck.need(f"preflight {label} exists", path.is_file(), path=str(path))
    pre = jload(path)
    ck.need(f"preflight {label} passed all gates", pre["all_passed"] is True)
    for k, p in SRC_KEYS.items():
        ck.need(f"preflight {label} recorded SHA-256 of {Path(k).name} equals the file being run", pre["source_sha256"].get(k) == sha(p), recorded=pre["source_sha256"].get(k), actual=sha(p))
    return path, sha(path)


def draw_guard_and_seed(cfg, ck, head):
    """B3: draw once. Refuse (stop and report) if any artefact of an earlier draw or generation exists while seed.json does not."""
    att, data = cfg["att"], cfg["data"]; seed_file = att / "seed.json"
    if not seed_file.exists():
        found = [att / "seed.json.tmp", att / "stages/generate.done", att / "gen-info.json", att / "gen-command.txt", att / "logs/gen.log", data, *DATAROOT.glob(data.name + "*")]
        found = sorted({str(x) for x in found if x.exists()})
        ck.need("no prior draw or generation artefacts exist (seed.json is absent: ask the user, never redraw silently)", not found, found=found)
        lo, hi = cfg["draw_range"]
        base = secrets.randbelow(hi - lo + 1) + lo
        dump(seed_file, {"base_seed": base, "rule": "secrets.randbelow(1999000001) + 1000000" if lo == 1000000 else f"secrets.randbelow({hi - lo + 1}) + {lo} (development scratch)", "drawn_utc": utc(), "freeze_commit": FREEZE_COMMIT, "launch_commit": head})
        fsync_dir(att)
    cfg["seed0"] = jload(seed_file)["base_seed"]
    inject("after-seed")
    ck.need("recorded seed is in its permitted range", cfg["draw_range"][0] <= cfg["seed0"] <= cfg["draw_range"][1], seed=cfg["seed0"])


def cohort_pipeline(cfg):
    att = cfg["att"]; ck = Checks(); t0 = time.time(); phase = "start"
    head = git_checks(ck, cfg["execute"])
    if not DEV:
        ck.need("volume is a mount point (before any output)", os.path.ismount(VOLUME))
    att.mkdir(parents=True, exist_ok=True); lr = att / "launch-records"; lr.mkdir(exist_ok=True)
    n = 1 + len(list(lr.glob("launch-*"))); ldir = lr / f"launch-{n}"; ldir.mkdir()
    tee_file = start_tee(ldir / "runner.log"); log(f"launch {n} of {att}; argv {sys.argv}")
    meta = {"experiment_id": cfg["exp_id"], "attempt": att.name, "launch": n, "non_evidential": cfg["smoke"], "freeze_commit": FREEZE_COMMIT, "freeze_sha256": FREEZE_SHA, "launch_commit": head,
            "base_seed": cfg["seed0"], "count": cfg["count"], "data_directory": str(cfg["data"]), "runner_sha256": sha(HERE / "run_confirmation.py"), "gen_sh_sha256": sha(GEN_SH), "preflight_label": cfg["pre_label"]}
    guard = Guard(att, lambda r: (fail_and_seal(att, r, meta, n, ck, tee_file), os._exit(70)), deadline_s=WALL_CAP_S)
    guard.start()
    try:
        store = storage_checks(ck, att)
        pre_path, pre_sha = bind_preflight(ck, cfg["pre_label"]); cfg["pre_path"] = pre_path; meta["preflight_sha256"] = pre_sha
        items = frozen_digest_checks(ck)
        files = snapshot(att, n)
        import numpy, torch
        dump(ldir / "environment.json", {"launch": n, "python": sys.version, "executable": sys.executable, "platform": platform.platform(), "argv": sys.argv, "head": head, "numpy": numpy.__version__, "torch": torch.__version__,
                                         "git_status_porcelain": subprocess.run(["git", "status", "--porcelain"], cwd=REPO, capture_output=True, text=True).stdout, "snapshots": files, "storage": store,
                                         "preflight_label": cfg["pre_label"], "preflight_sha256": pre_sha})
        if cfg["draw_range"]:
            draw_guard_and_seed(cfg, ck, head); meta["base_seed"] = cfg["seed0"]
        phase = "generate"
        stage_generate(cfg, ck); meta["gen_seconds"] = jload(att / "stages/generate.done")["seconds"]; inject("after-generate")
        S = load_stack(ck)
        phase = "data_checks"
        if not (att / "data-checks/data_checks.json").exists():
            res, graphs, fp = data_checks(cfg, S, ck, strict_ks=cfg["execute"] or cfg.get("strict_ks", False))
        else:
            res = jload(att / "data-checks/data_checks.json"); _, graphs, _, _ = parse_links(cfg["data"] / "links.bin", cfg["count"], cfg["seed0"]); fp = [fingerprint(e) for e in graphs]
            ck.need("recorded data checks passed", res["checks_1_to_3_passed"] and (res["check_4_passed"] or not cfg["execute"]))
        phase = "after_data_checks"
        if not (cfg["data"] / "artifact-manifest.json").exists():
            meta["data_manifest_sha256"] = seal_data(cfg, res, graphs, fp)
        else:
            meta["data_manifest_sha256"] = sha(cfg["data"] / "artifact-manifest.json")
            man = jload(cfg["data"] / "artifact-manifest.json"); ck.need("sealed data manifest reads back", all(sha(cfg["data"] / x["path"]) == x["sha256"] for x in man["artifacts"]) and [g["ordered_cover_sha256"] for g in man["graphs"]] == fp)
        stage_score(cfg, S, ck, graphs, fp)
        stage_rescore(cfg, ck)
        stage_analyse(cfg)
        meta["gen_peak_rss_mib"] = gen_rss_mib(att); meta["guard_peak_tree_rss_mib"] = guard.peak_tree_rss / 2 ** 20; meta["process_peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
        meta["total_seconds_this_launch"] = time.time() - t0
        stage_report(cfg, meta)
        dump(ldir / "checks.json", {"checks": ck.rows, "meta": meta})
        # final seal: refuse if already sealed; output cap checked before sealing; the runner log is closed first so the seal covers its final bytes
        if (att / "artifact-manifest.json").exists():
            raise Fail("attempt already sealed (artifact-manifest.json exists): refusing to seal again")
        total = sum(p.stat().st_size for d in (att, cfg["data"]) for p in d.rglob("*") if p.is_file() and not p.name.endswith(".tmp"))
        ck.need("outputs within the 1 GiB cap (before sealing)", total <= OUTPUT_CAP, bytes=total)
        meta["failed_launch_manifests"] = sorted(x.name for x in att.glob("failed-manifest-launch-*.json")); meta["launches"] = n
        meta["launch_commits"] = {d.name: jload(d / "environment.json")["head"] for d in sorted(lr.glob("launch-*")) if (d / "environment.json").exists()}
        log("sealing the attempt directory"); stop_tee(tee_file); tee_file = None
        h, nbytes = seal_dir(att, {**meta, "status": "complete"}); log(f"SEALED {att / 'artifact-manifest.json'} {h} bytes {nbytes}")
        return meta
    except BaseException as e:
        reason = repr(e) + "\n" + traceback.format_exc()
        if phase == "data_checks" and (cfg["data"] / "links.bin").exists() and isinstance(e, Fail):
            try:                                              # a failed data check still seals the data folder (as failed, never as the success manifest)
                seal_dir(cfg["data"], {"experiment_id": f"C0002-data-{cfg['data'].name}", "status": "failed", "failure": repr(e), "freeze_commit": FREEZE_COMMIT, "base_seed": cfg["seed0"]}, name="failed-data-check-manifest.json")
            except Exception:
                traceback.print_exc()
        fail_and_seal(att, reason, meta, n, ck, tee_file)
        raise
    finally:
        guard.stop_flag = True
        stop_tee(tee_file)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--preflight", action="store_true"); g.add_argument("--smoke-draw", action="store_true"); g.add_argument("--execute", action="store_true"); g.add_argument("--dev-run", action="store_true")
    ap.add_argument("--go-ahead", action="store_true", help="required with --execute: the user's go-ahead for the real draw")
    ap.add_argument("--preflight-label", required=True, help="the preflight folder under C0002/ (created by --preflight; read and bound to by the other modes)")
    ap.add_argument("--smoke-label", default=None); ap.add_argument("--smoke-seed", type=int, default=None)
    ap.add_argument("--dev-scratch", default=None, help="development testing only: redirect outputs to this local directory and skip the volume gates (refused with --execute)")
    ap.add_argument("--dev-inject", default=None, help="development testing only: POINT[:raise|crash], POINT in after-seed, after-generate, after-score-started")
    ap.add_argument("--dev-count", type=int, default=8)
    a = ap.parse_args()
    global C2, DATAROOT, DEV, INJECT
    if a.execute and (a.dev_scratch or a.dev_inject or a.dev_run):
        sys.exit("--dev-scratch / --dev-inject / --dev-run are refused with --execute")
    if (a.dev_inject or a.dev_run) and not a.dev_scratch:
        sys.exit("--dev-inject and --dev-run need --dev-scratch")
    if a.dev_run and not a.dev_scratch:
        sys.exit("--dev-run needs --dev-scratch")
    if a.dev_scratch:
        C2 = Path(a.dev_scratch) / "C0002"; DATAROOT = Path(a.dev_scratch) / "data"; DEV = True; C2.mkdir(parents=True, exist_ok=True); DATAROOT.mkdir(parents=True, exist_ok=True)
        if a.dev_inject:
            pt, _, mode = a.dev_inject.partition(":"); INJECT = (pt, mode or "crash")
            assert pt in ("after-seed", "after-generate", "after-score-started") and INJECT[1] in ("crash", "raise")
    if a.preflight:
        preflight(a.preflight_label)
    elif a.smoke_draw:
        if not a.smoke_label or a.smoke_seed is None or not (300000 <= a.smoke_seed <= 399999):
            sys.exit("--smoke-draw needs --smoke-label and --smoke-seed in 300000-399999")
        cohort_pipeline({"att": C2 / a.smoke_label, "data": DATAROOT / f"c0002-{a.smoke_label}", "count": 8, "seed0": a.smoke_seed, "smoke": True, "execute": False, "draw_range": None,
                         "pre_label": a.preflight_label, "exp_id": f"C0002-{a.smoke_label}"})
    elif a.dev_run:
        cohort_pipeline({"att": C2 / "dev-attempt", "data": DATAROOT / "dev-confirmation-02", "count": a.dev_count, "seed0": None, "smoke": True, "execute": False, "draw_range": (300200, 300299),
                         "pre_label": a.preflight_label, "exp_id": "C0002-dev-scratch"})
    else:
        if not a.go_ahead:
            sys.exit("--execute needs --go-ahead (the user's go-ahead for the real draw)")
        cohort_pipeline({"att": C2 / "attempt-01", "data": DATAROOT / "confirmation-02", "count": 256, "seed0": None, "smoke": False, "execute": True, "draw_range": (1000000, 2000000000),
                         "pre_label": a.preflight_label, "exp_id": "C0002"})


if __name__ == "__main__":
    main()
