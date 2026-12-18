"""Scratch-only tests of run_confirmation.py's resume, inference guard, failure seal and B3 draw guard (no archive writes; seeds 300,200-300,299).
Usage: python -B tests/scratch_resume_tests.py SCRATCH_DIR   (the directory must not exist)"""
import hashlib, json, subprocess, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent.parent; RUN = HERE / "run_confirmation.py"; PY = sys.executable
base = Path(sys.argv[1]); assert not base.exists(); base.mkdir(parents=True)


def sh(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def run(d, *extra, expect=None):
    r = subprocess.run([PY, "-B", str(RUN), "--dev-run", "--dev-scratch", str(d), "--preflight-label", "preflight-02", *extra], capture_output=True, text=True)
    if expect is not None:
        assert r.returncode == expect, (r.returncode, r.stdout[-1500:], r.stderr[-1500:])
    return r


def att(d):
    return Path(d) / "C0002/dev-attempt"


def seedof(d):
    return json.loads((att(d) / "seed.json").read_text())["base_seed"]


def results(name, ok, **kw):
    print(("PASS " if ok else "FAIL ") + name, kw, flush=True)
    assert ok, name


# T1 resume after seed and after generation
d = base / "t1"
run(d, "--dev-inject", "after-seed:crash", expect=75); s1 = seedof(d); sj = sh(att(d) / "seed.json")
results("T1a crash after seed: seed recorded, no data yet", 300200 <= s1 <= 300299 and not (d / "data/dev-confirmation-02").exists(), seed=s1)
run(d, "--dev-inject", "after-generate:crash", expect=75)
links = d / "data/dev-confirmation-02/links.bin"; lh = sh(links)
results("T1b resume 1: same seed, no redraw, cohort generated from it", seedof(d) == s1 and sh(att(d) / "seed.json") == sj and links.exists() and json.loads(links.read_bytes()[:0] or "{}") == {} and
        __import__("struct").unpack("<iii", links.read_bytes()[:12]) == (8, 64, s1), links_sha=lh[:16])
r = run(d, expect=0)
results("T1c resume 2 completes: same seed, same cohort bytes, no redraw, no incomplete-generation folder, complete seal",
        seedof(d) == s1 and sh(att(d) / "seed.json") == sj and sh(links) == lh and not list((d / "data").glob("dev-confirmation-02-incomplete*")) and not list(att(d).glob("incomplete-generation*"))
        and json.loads((att(d) / "artifact-manifest.json").read_text())["status"] == "complete" and sorted(p.name for p in (att(d) / "launch-records").iterdir()) == ["launch-1", "launch-2", "launch-3"]
        and not list(att(d).glob("failed-manifest-*")), seed=s1)
r = run(d)
results("T1d the sealed run is not sealed again (raises, original artifact-manifest.json untouched)", r.returncode != 0 and "attempt already sealed" in (r.stdout + r.stderr) and json.loads((att(d) / "artifact-manifest.json").read_text())["launches"] == 3)

# T2 inference guard
d = base / "t2"
run(d, "--dev-inject", "after-score-started:crash", expect=75)
results("T2a score.started present, score.done absent", (att(d) / "stages/score.started").exists() and not (att(d) / "stages/score.done").exists())
r = run(d)
msg = "re-running inference needs the coordinator's approval"
results("T2b resume stops and asks (no silent re-inference)", r.returncode != 0 and msg in (r.stdout + r.stderr) and not (att(d) / "scores/per_graph_rows.csv").exists() and not (att(d) / "artifact-manifest.json").exists()
        and (att(d) / "failed-manifest-launch-2.json").exists())
r = run(d)
results("T2c a further resume still refuses", r.returncode != 0 and msg in (r.stdout + r.stderr) and (att(d) / "failed-manifest-launch-3.json").exists() and not (att(d) / "stages/score.done").exists())

# T3 failure seal, later success not blocked or faked
d = base / "t3"
run(d, "--dev-inject", "after-generate:raise", expect=1)
fm = att(d) / "failed-manifest-launch-1.json"; fj = json.loads(fm.read_text()); frec = json.loads((att(d) / "launch-records/launch-1/FAILED.json").read_text())
results("T3a failure writes failed-manifest-launch-1.json, never artifact-manifest.json; record has the gate log", fm.exists() and fj["status"] == "failed" and not (att(d) / "artifact-manifest.json").exists() and len(frec["gate_log"]) > 10
        and (att(d) / "launch-records/launch-1/runner.log").exists() and any(a["path"].endswith("runner.log") for a in fj["artifacts"]), gates=len(frec["gate_log"]))
s = seedof(d); run(d, expect=0)
am = json.loads((att(d) / "artifact-manifest.json").read_text())
results("T3b resume seals complete artifact-manifest.json listing the failed launch; same seed", am["status"] == "complete" and am["failed_launch_manifests"] == ["failed-manifest-launch-1.json"] and seedof(d) == s and am["launches"] == 2
        and any(a["path"] == "failed-manifest-launch-1.json" for a in am["artifacts"]) and sh(fm) == [a for a in am["artifacts"] if a["path"] == fm.name][0]["sha256"])

# T4 B3 guard
d = base / "t4"
run(d, "--dev-inject", "after-generate:crash", expect=75); (att(d) / "seed.json").unlink(); lh = sh(d / "data/dev-confirmation-02/links.bin")
r = run(d)
results("T4a seed.json removed, generation outputs left: runner refuses to draw", r.returncode != 0 and "ask the user, never redraw silently" in (r.stdout + r.stderr) and not (att(d) / "seed.json").exists()
        and sh(d / "data/dev-confirmation-02/links.bin") == lh and not list((d / "data").glob("*incomplete*")))
for name in ("seed.json.tmp", "stages/generate.done", "gen-info.json", "gen-command.txt", "logs/gen.log"):   # each artefact alone also blocks the draw
    dd = base / ("t4_" + name.replace("/", "_").replace(".", "_")); (att(dd) / Path(name).parent).mkdir(parents=True); (att(dd) / name).write_text("x")
    r = run(dd)
    results(f"T4b only {name} present, no seed.json: refuses to draw", r.returncode != 0 and "ask the user" in (r.stdout + r.stderr) and not (att(dd) / "seed.json").exists() and not (dd / "data/dev-confirmation-02").exists())
dd = base / "t4_data"; (dd / "data/dev-confirmation-02-incomplete-x").mkdir(parents=True); r = run(dd)
results("T4c only a stray data/dev-confirmation-02* folder present: refuses to draw", r.returncode != 0 and "ask the user" in (r.stdout + r.stderr) and not (att(dd) / "seed.json").exists())

# T5 scratch flags refused with --execute
for extra in (["--dev-scratch", str(base / "x")], ["--dev-inject", "after-seed:crash"], ["--dev-run"]):
    r = subprocess.run([PY, "-B", str(RUN), "--execute", "--go-ahead", "--preflight-label", "preflight-02", *extra], capture_output=True, text=True)
    results(f"T5 --execute refuses {extra[0]}", r.returncode != 0 and ("refused with --execute" in (r.stdout + r.stderr) or "not allowed with argument" in r.stderr) and not (base / "x").exists())
print("ALL PASSED")
