"""Provenance helper (not part of the run): builds E0069/run_experiment.py from E0068/run_experiment.py (sha 66e7f3be...). E0065's fresh-fit construction (run_fit with resume=None, E0065's model, 31 tensors, clip 1,000, EMA 0.99) is already inside E0068's runner (used by its gates); the changes are: fresh start instead of loading E0065's end state, the rate schedule (0.004 on updates 1-69,120, then 0.002, set on the single param group right after update 69,120), the extra resumable states, the stream gates over all 552,960 updates (E0065, E0066, E0059), the start-identity, rate-switch and straddling resume gates, the half-budget selections and the descriptive contrasts. The piece files (gates, preflight, fit, score) were written by the E0069 worker and are folded into the output below."""
import pathlib, re, sys
H=pathlib.Path(__file__).resolve().parent; X=H.parent
PIECES=pathlib.Path(sys.argv[1])
old=(X/'E0068/run_experiment.py').read_text()
def P(n): return (PIECES/n).read_text()
def rep(text,a,b,count=1):
    assert text.count(a)==count,(text.count(a),a[:120]); return text.replace(a,b)
L=old.split('\n')   # 0-based; abs line n is L[n-1]
head='\n'.join(L[:1081])           # lines 1..1081 (up to e65 trace helpers, before end_state_load)
mid='\n'.join(L[1165:1321])        # lines 1166..1321: full_pool_gate .. seg_states_equal
main_a='\n'.join(L[1321:1348])     # lines 1322..1348: def main .. optimizer_gate write
score_old='\n'.join(L[1484:])      # lines 1485..end
# ---------------- head edits ----------------
i=head.index('"""E0068'); j=head.index('import argparse')
head=head[:i]+'"""E0069: E0065\'s recipe (31 tensors, Adam, clip max_norm 1,000, EMA 0.99 from look 0) as a FRESH run of 552,960 updates (looks 0-2,880, every 192 updates) with a RATE WARM START: Adam rate 0.004 for updates 1-69,120 and 0.002 from update 69,121 (set on the single param group right after update 69,120; moments and step counts carry over). Same 6,144-graph pool and per-seed permutation stream as E0065 (updates 1-276,480), E0066 (276,481-552,960) and E0059 (all). Control and matched reference: E0066 EMA (locked); raw secondary: E0066 raw (locked). Selection runs over all 2,881 looks of this record; descriptive half-budget selections over looks 0-1,440.\nBuilt from E0068/run_experiment.py (sha 66e7f3be...) by build_runner.py; model, generators and fresh fit loop are E0065\'s (as embedded in E0068\'s gates)."""\n'+head[j:]
head=rep(head,'EXPERIMENT_ID="E0068"; PLAN_SHA="ebadf28869672d6cdbc872f0b402d3c3c098571768b094d092d07864729d40c0"','EXPERIMENT_ID="E0069"; PLAN_SHA="9aa7d1e7b3599dbcabde23d1f82b54dbe70f17c06edddc847e9452eec5ca29cf"')
head=rep(head,'LR0=1e-3; LR_LOAD=2e-3;','LR0=4e-3; LR_LOW=2e-3; SWITCH=69120; LR_LOAD=2e-3;')
a_=head.index("SMOKE=bool(os.environ.get('E0068_SMOKE'))"); b_=head.index("LOCKED_ARMS=('E0066_raw','E0066_ema')")+len("LOCKED_ARMS=('E0066_raw','E0066_ema')")
NEWCONST='''SMOKE=bool(os.environ.get('E0069_SMOKE'))
E64_MANIFEST='975e746ab50ed0482e8f2559fd2dba8730fa8f3f8ebbac1ded072af2f117250c'; E64_EMA_REF={7:(.60,0.9457656433805823),17:(.65,0.9499668879434466)}; E64_EMA_EP={7:1385,17:1397}   # E0064's sealed EMA selections (descriptive contrast only); verified against its sealed summary
E65_LOOK0_RAW_HASH={7:'88cedc56108cc1797e9daaa7ef9a49c21604b4805f0565800e29b2ee0de49dae',17:'817639777ce413b3e087269f78ea3f1b0b9730160cec4ed78fac4a52f81a14e3'}; E65_LOOK0_NLL={7:96.37401580810547,17:105.31871032714844}
E65_TRACE_SHA={7:'82a0c9034691a226cbc96e011b89f8ca8d9662ff2143a878acc24de8092366e0',17:'d3fbd81d0bab35d14c4d6684428478be621808c9167ba2a3333cc6855f2e33f3'}; E65_PPO_SHA='891b4a084c55d8b3dba1168c36ee6bbdaabd60ec538fea21d7d92f763aeedecd'
E59_TRACE_SHA={7:'0465ce98b9d8454ebdd39f1cb62018cbb68171d7080478a19fd4a23eb52da55f',17:'a19ec93eb97e9afd0927149d2a5d927d471f84729f463949fb41e4abac93a3e8'}; E59_PPO_SHA='ce17d195d1e8bf82cb5bb47d8f9ce3db42404e218dfb1c7db4013e8da3be658e'
BLOCKS=((300,360),(660,720),(1320,1440),(2040,2160),(2760,2880)); SLOPE_WINDOWS=(2400,2640); MATCH_LOOKS=(360,720,1440,2160,2880)
TOTAL_UPDATES=552960; SNAP_UPDATES=(69120,276480,414720,483840)
if SMOKE:   # non-evidential end-to-end smoke test: a fresh run of 768 updates (looks 0-4) with the rate switch after update 384, resumable states at 384 and 576
    TOTAL_UPDATES=768; SWITCH=384; SNAP_UPDATES=(384,576); CURVE_STEP=2; BLOCKS=((0,1),(1,2),(2,3)); SLOPE_WINDOWS=(1,2); SUB_EVERY=2; MATCH_LOOKS=(1,2,3,4)
NLOOK=TOTAL_UPDATES//EVERY+1; HALF_LOOKS=(NLOOK-1)//2   # 2,881 looks, half budget = looks 0-1,440 (smoke: 5 looks, half = 0-2)
ARMS=('E0066_raw','E0066_ema','raw','ema','raw_half','ema_half'); HALF_ARMS=('raw_half','ema_half')
LOCKED_ARMS=('E0066_raw','E0066_ema')'''
head=head[:a_]+NEWCONST+head[b_:]
head=rep(head,"def adam_factory_ctl(params):","def adam_factory_low(params): return torch.optim.Adam(params,lr=LR_LOW,betas=(.9,.999),eps=1e-8,weight_decay=0)   # the 0.002 comparison copy of the first-update ratio gate and the E0065 look-1 reproduction check\ndef schedule_lr(update,switch=None):\n    \"\"\"E0069 rate schedule: 0.004 for updates 1..switch, 0.002 from update switch+1 (switch defaults to the module's SWITCH, 69,120; smoke: 384).\"\"\"\n    switch=SWITCH if switch is None else switch\n    return LR0 if update<=switch else LR_LOW\ndef make_schedule(switch): return lambda u: schedule_lr(u,switch)\ndef apply_rate(optimizer,lr):\n    for g_ in optimizer.param_groups: g_['lr']=lr   # the single param group only; Adam moments and step counts are not touched\ndef adam_factory_ctl(params):")
# fit_pool: pass the optimizer to after_step
head=rep(head,"if after_step is not None: after_step(len(trace)+1)","if after_step is not None: after_step(len(trace)+1,optimizer)")
# run_fit
head=rep(head,"snap=None,resume_lr=LR0):","snap=None,resume_lr=None,switch_at=SWITCH):")
head=rep(head,"    seed=C.seed; wide=hasattr(cand,'second_wide');","    sched=make_schedule(switch_at) if switch_at else None   # None: constant rate of the optimizer factory (comparison runs of the gates)\n    seed=C.seed; wide=hasattr(cand,'second_wide');")
head=rep(head,"    st={'best':float('inf'),","    st={'hbest':float('inf'),'hbest_state':None,'hbest_epoch':None,'hrbest':float('inf'),'hrbest_state':None,'hrbest_epoch':None,'best':float('inf'),")
head=rep(head,"    def bstep(opt,n):\n","    def bstep(opt,n):\n        if sched is not None: assert all(g_['lr']==sched(n) for g_ in opt.param_groups),('rate in force differs from the schedule',n,[g_['lr'] for g_ in opt.param_groups],sched(n))\n")
head=rep(head,"    def astep(n):\n","    def astep(n,opt=None):\n        if sched is not None and n==switch_at: apply_rate(opt,sched(n+1))   # the lr in force for the next update is stored in every state saved from here on\n")
head=rep(head,"        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()\n","        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()\n        if epoch<=HALF_LOOKS and rv<st['hrbest']: st['hrbest']=rv; st['hrbest_epoch']=epoch; st['hrbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}   # descriptive half-budget selections (looks 0..HALF_LOOKS)\n        if epoch<=HALF_LOOKS and value<st['hbest']: st['hbest']=value; st['hbest_epoch']=epoch; st['hbest_state']=ema.state()\n")
# setup: E0064 registration, stream digests
head=rep(head,"    assert sha(HERE.parent/'E0058/run_experiment.py')==E58_RUNNER_SHA;","    S.r64=root/'E0064/attempt-01'; reg(S.r64,S.r64/'artifact-manifest.json',E64_MANIFEST,'E0064'); verify(S.r64/'summary.json'); e64_all=read(S.r64/'summary.json'); assert e64_all['all_checks_passed'] is True and e64_all['experiment_id']=='E0064'; S.e64sum=e64_all\n    for s_ in SEEDS:   # E0064 is consumed only for the descriptive contrast\n        row=e64_all['seeds'][str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(E64_EMA_REF[s_][0],E64_EMA_EP[s_]) and abs(row['validation_free_f1']-E64_EMA_REF[s_][1])<=1e-12,('E0064_ema',s_)\n        verify(S.r64/f'{s_}/ema/checkpoint.pt'); assert load_grid(S.r64/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r64/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy')\n    for s_ in SEEDS:   # archived stream files of E0065 and E0059 (plan digests), listed in their manifests; E0066's per-pass file too\n        for r_,tsha,psha in ((S.r65,E65_TRACE_SHA[s_],E65_PPO_SHA),(S.r59,E59_TRACE_SHA[s_],E59_PPO_SHA)):\n            verify(r_/f'{s_}/fit/actual_update_trace.json'); verify(r_/f'{s_}/fit/per_pass_orientation.json'); assert sha(r_/f'{s_}/fit/actual_update_trace.json')==tsha and sha(r_/f'{s_}/fit/per_pass_orientation.json')==psha,('stream file digests',r_,s_)\n        verify(S.r66/f'{s_}/fit/per_pass_orientation.json')\n    assert sha(HERE.parent/'E0058/run_experiment.py')==E58_RUNNER_SHA;")
head=rep(head,"# E0068's only scientific change: the loaded state restores 0.002; the segment runs at 0.001","# optional rate override for a resumed segment (unused in E0069: resumed states carry the lr in force for the next update)")
head=rep(head,"(rate 0.001), equivalence gate only","(its own rate), equivalence gate only")
# ---------------- preflight ----------------
main_a=rep(main_a,"lg={}; fg={}; pg={}; rgt={}; bench=None","lg={}; fg={}; pg={}; rgt={}; rsw={}; bench=None")
pre_new=P('p_preflight.txt')
# ---------------- assemble ----------------
score_i=score_old.index("        for arm in ARMS:\n            model=models[arm]; d=adir[arm]")
score_j=score_old.index("        sel_table[seed]=")
score_p2=score_old[score_i:score_j]
score_tail_i=score_old.index("    summary['pre_clip_gradient_norm_summary_by_seed']")
score_tail=score_old[score_tail_i:]
score_tail=rep(score_tail," and cgate['passed'] and summary['truncation_gate_passed'])"," and cgate['passed'] and all(v['passed'] for v in rswg.values()))")
score_tail=rep(score_tail,"; every archive was oriented by shape on loading and the locked and truncation arms were compared with their archives in the (99,64) internal layout (equal exactly)","; every archive was oriented by shape on loading and the locked arms were compared with their archives in the (99,64) internal layout (equal exactly)")
score_tail=rep(score_tail,"for m in ('E0068','E0068_at_E0066_cutoff','E0066')","for m in ('E0069','E0069_at_E0066_cutoff','E0066')")
score_tail=rep(score_tail,"summary['diagnostics_pooled']['gap_E0068_at_selected_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0068']['prefix']['gap_per_graph'],","summary['diagnostics_pooled']['gap_E0069_at_selected_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0069']['prefix']['gap_per_graph'],")
score_tail=rep(score_tail,"summary['diagnostics_pooled']['gap_E0068_at_E0066_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0068_at_E0066_cutoff']['prefix']['gap_per_graph'],","summary['diagnostics_pooled']['gap_E0069_at_E0066_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0069_at_E0066_cutoff']['prefix']['gap_per_graph'],")
# tail contains 'seg' remnants? check later by grep
new='\n'.join([head,P('p_gates.txt').rstrip('\n'),'',mid,'',main_a,pre_new.rstrip('\n'),P('p_fit.txt').rstrip('\n'),P('p_score_head.txt').rstrip('\n'),score_p2.rstrip('\n'),P('p_score_mid.txt').rstrip('\n'),score_tail])
new=new.replace('E0068','E0069').replace("embedded in E0069's gates","embedded in E0068's gates").replace('Built from E0069/run_experiment.py (sha 66e7f3be','Built from E0068/run_experiment.py (sha 66e7f3be')
(H/'run_experiment.py').write_text(new)
print('written',len(new.split('\n')),'lines')
