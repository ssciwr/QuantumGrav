"""Probe (non-evidential): does E0071's setup() and seed_ctx() run on this host? Times them and records peak RSS."""
import json, sys, time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h0001_base as B

out = B.OUT / 'probe-setup'; out.mkdir(parents=True, exist_ok=True)
seed = int(sys.argv[1]) if len(sys.argv) > 1 else 7
rec = {'started_utc': B.utc(), 'seed': seed, 'e0071_sources': B.check_inputs()}
R = B.load_runner(out, 'probe')
t = time.time(); S = R.setup(B.runner_args(out, 'probe')); rec['setup_seconds'] = time.time() - t; rec['rss_after_setup_mib'] = B.peak_rss_mib()
print('setup ok', round(rec['setup_seconds'], 1), 's', flush=True)
t = time.time(); C = R.seed_ctx(S, seed, True); rec['seed_ctx_seconds'] = time.time() - t; rec['rss_after_seed_ctx_mib'] = B.peak_rss_mib()
rec["replay"] = C.pre["locked_reference_replay"]; rec["xhost"] = R.XHOST; rec['cache_seconds'] = C.cache_seconds; rec['finished_utc'] = B.utc()
(out / f'probe-{seed}.json').write_text(json.dumps(rec, indent=1, default=str) + '\n')
print('seed_ctx ok', round(rec['seed_ctx_seconds'], 1), 's; peak RSS', round(rec['rss_after_seed_ctx_mib']), 'MiB', flush=True)
print(json.dumps({k: v for k, v in rec['replay'].items()}, default=str)[:3000])
