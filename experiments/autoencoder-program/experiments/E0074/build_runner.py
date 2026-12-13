"""Provenance helper (not part of the run): builds E0074's run_experiment.py from E0073 attempt-02's committed runner (2cbc788f..., digest asserted), which is E0072's with the schedule hook replaced
by a constant-rate switch, itself H0001 attempt-02's (cb0c7210...) and E0071's (a500c7d9...). Every replacement is exact-once (asserted).

Changes, and why (the plan's step-1 list):
- HERE keeps pointing at E0071's folder (E0074's sources sit directly under experiments/E0074/, so the experiments folder is parents[1]); every inherited relative path and digest check is unchanged.
- The constant-rate switch LR_NEW (E0073's 0.0005) is removed entirely: the loaded group lr is asserted to be 0.001 and never set; no schedule exists.
- The training pool is E0068's 6,144 rows: fit_pool asserts N == NTRAIN (6,144, 192 batches of 32 per pass) and the view's N is NTRAIN. Pool rows 6,144-12,287 (train-extra-03) remain loaded and cached ONLY for the
  descriptive training-subset NLL on its first 64 rows; no batch index can reach them (fit_pool draws randperm(6144); the post-fit gate asserts max index < 6144).
- E0068's resumable end state has 15 keys (no 'stream', no 'training_new'): the resume branch reads them with defaults; states saved in this record carry stream 'E0074'.
- The E0070-specific stream, loaded-state, resume and full-pool functions, and the unused main(), are removed; E0074's stage script (e0074.py) implements its own gates against an independent regeneration.
- setup() additionally records E0068's sealed dual-check comparison for pool rows 0-6,143.
- EXPERIMENT_ID is E0074.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib, re
H = pathlib.Path(__file__).resolve().parent; H73 = H.parent / 'E0073/attempt-02'
SRC_SHA = '2cbc788f2b87a4d6df5d65a4019d7e12d5cae203f1c2e5c1dcc454721ae5d3dc'
src = (H73 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


def RX(pattern, new, flags=re.S):
    global t
    t, c = re.subn(pattern, lambda m: new, t, flags=flags); assert c == 1, (c, pattern[:120])


R(t.splitlines()[0] + '\n', '"""E0074 runner: E0073 attempt-02\'s runner (2cbc788f..., itself E0072\'s, H0001 attempt-02\'s cb0c7210... and E0071\'s a500c7d9...) with the constant-rate switch removed, the training pool restricted to E0068\'s 6,144 rows, and E0068\'s resumable end state as the loaded state. Built by build_runner.py."""\n')
R('EXPERIMENT_ID="E0073"', 'EXPERIMENT_ID="E0074"')
R("HERE=SELF.parents[2]/'E0071'", "HERE=SELF.parents[1]/'E0071'")
R("LR_NEW=None   # E0073: constant rate set ONCE on the single group after the lr-0.001 load assertion, when resuming E0070's end state (None = inherited 0.001)",
  "NTRAIN=6144; E68_TOTAL=552960; E68_LOOKS=2881; E68_PASSES=2880   # E0074: training pool = E0068's 6,144 rows (192 batches of 32 per pass); the loaded state is E0068's end state (update 552,960, 2,880 passes); the rate stays the loaded 0.001")
R("os.environ.get('E0071_SMOKE')", "os.environ.get('E0074_SMOKE')")
R("STREAM_SEED0=20261215; ", "")
R("PB=384   # PB: batches per pass in this record's second half (12,288 / 32); E0065's passes have 192", "PB=192   # E0074: batches per pass (6,144 / 32)")
R("E70_TOTAL=552960; E70_LOOKS=2881; E70_PASSES=2160; E70_STREAM_PASSES=720   #", "#   (E0074: E0070's loaded-state constants removed; E68_TOTAL, E68_LOOKS, E68_PASSES are defined at the top)")
R("SNAP_UPDATES=(E70_TOTAL+384,E70_TOTAL+576)", "SNAP_UPDATES=(E68_TOTAL+192,)")
R("TOTAL_UPDATES=E70_TOTAL+SEG_UPDATES", "TOTAL_UPDATES=E68_TOTAL+SEG_UPDATES")
# ---- fit_pool
R("total_updates%every==0 and N==NPOOL", "total_updates%every==0 and N==NTRAIN")
R("assert resume['stream'] in ('E0070','E0071') and len(resume['training'])==0 and resume['updates']>=E70_TOTAL",
  "assert resume.get('stream','E0068') in ('E0068','E0074') and len(resume['training'])==0 and resume['updates']>=E68_TOTAL")
R("training_new=list(resume['training_new'])", "training_new=list(resume.get('training_new',[]))")
RX(r"_exp_lr=LR0 if \(LR_NEW is None or resume\['updates'\]==E70_TOTAL\) else LR_NEW[^\n]*\n", "_exp_lr=LR0   # E0074: the loaded group lr is asserted to be 0.001 below and never set\n")
RX(r"        if LR_NEW is not None and resume\['updates'\]==E70_TOTAL:[^\n]*\n            assert len\(optimizer\.param_groups\)==1\n            for g_ in optimizer\.param_groups: g_\['lr'\]=LR_NEW\n", "")
R("'stream':'E0071','updates':len(trace)", "'stream':'E0074','updates':len(trace)")
# ---- seed_ctx view
R("C.view=SimpleNamespace(N=NPOOL,train=tr", "C.view=SimpleNamespace(N=NTRAIN,train=tr")
# ---- setup: E0068's sealed dual-check comparison for pool rows 0-6,143 (recorded here, gated in the preflight)
R("    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))\n",
  "    e68d=read(S.r68/'preflight/dual_checks.json'); verify(S.r68/'preflight/dual_checks.json'); S.dual_checks['pool_rows_0_6143_vs_E0068_sealed_dual_checks']={'data_manifest_sha256_equals_E0068_sealed':S.data_manifest_sha==e68d['data_manifest_sha256'],'labelling_equals_E0068_sealed':S.dual_checks['labelling']==e68d['labelling'],"
  "'check1_equals_E0068_sealed_except_graph_count':{k:v for k,v in S.dual_checks['check1_valid_duals'].items() if k!='dual_graph_count'}=={k:v for k,v in e68d['check1_valid_duals'].items() if k!='dual_graph_count'},'check2_equals_E0068_sealed':S.dual_checks['check2_double_dual']==e68d['check2_double_dual'],"
  "'check3_counts_equal_E0068_sealed':all(S.dual_checks['check3_no_collisions'][k]==e68d['check3_no_collisions'][k] for k in ('self_dual_pool_count','self_dual_new_count','self_dual_train_extra_02_count','self_dual_pilot_count','dual_equals_other_pool_fingerprint_count','dual_equals_development_fingerprint_count','duplicate_pool_fingerprints','duplicate_dual_fingerprints','pool_development_overlap')),"
  "'E0068_dual_graph_count':e68d['check1_valid_duals']['dual_graph_count'],'pool_rows_0_6143_fingerprint_list_sha256':S.pool65_fp_sha256}\n"
  "    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))\n")
# ---- remove the E0070-specific stream / loaded-state / resume / full-pool functions (E0074's stage script implements its own gates) and the unused main()
i0 = t.index("def e70_ref(S,seed):"); i1 = t.index("def cache_prefix_gate(S,C):")
removed = re.findall(r"^def (\w+)\(", t[i0:i1], re.M); assert removed == ['e70_ref', 'regen_stream', 'end_state_load', 'loaded_state_gate', 'resume_gate', 'full_pool_gate'], removed
t = t[:i0] + t[i1:]
j0 = t.index("def main():"); assert t.rstrip().endswith("if __name__=='__main__': main()")
t = t[:j0].rstrip() + "\n"
for gone in ('E70_TOTAL', 'E70_LOOKS', 'E70_PASSES', 'E70_STREAM_PASSES', 'e70_ref', 'regen_stream', 'end_state_load', 'loaded_state_gate', 'resume_gate(', 'full_pool_gate(', 'LR_NEW', 'STREAM_SEED0', 'E0071_SMOKE'):
    assert gone not in t, gone
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest(), 'removed functions', removed)
