"""Provenance helper (not part of the run): builds E0079's run_experiment.py from E0076's committed runner (57a1625f..., digest asserted), which is E0075's (de39101a...) without the schedule hook and with the dense-state hook.
Every replacement is exact-once (asserted).

Changes, and why (the plan's "Changes" list):
- Fresh stream: fit_pool discards a loaded stream (E0073's end state, stream label 'E0071': generator, permutation, position, seen, next-batch indices) and starts the per-seed generator manual_seed(20261216 + seed) at a pass boundary
  (the global pass counter 2,880 and everything else of the loaded state are restored exactly: raw and EMA parameters, ema_pending, ema_updates, the Adam state with its loaded lr 0.0005 (asserted, never set), the global RNG state, looks_done).
  A state saved by this record (stream label 'E0079') is restored completely, including its stream.
- The pool is 24,576 rows: rows 0-12,287 are E0076's pool unchanged (every inherited 12,288-row check runs on them as before), rows 12,288-18,431 train-extra-04 and rows 18,432-24,575 train-extra-05, each loaded after its
  manifest (digest asserted), its artifacts, its seeds and fingerprints are checked; duals, closure and collision checks are repeated on the whole pool. NPOOL=24,576, PB=768 batches per pass.
- Training loss is split three ways per look (original rows 0-6,143, train-extra-03 rows 6,144-12,287, new rows 12,288-24,575) and the training-subset NLL gains the first 64 train-extra-04 rows (pool rows 12,288-12,351).
- full_pool_gate: adapted to the 24,576 pool and the fresh stream (global passes 2,881 and 2,882 = fresh stream passes 1 and 2, 1,536 updates). cache_prefix_gate: rows 0-12,287 and 0-6,143 against independent builds.
- EXPERIMENT_ID is E0079; E76_* constants are renamed E79_*.
Usage: build_runner.py   (writes run_experiment.py next to it)."""
import hashlib, pathlib
H = pathlib.Path(__file__).resolve().parent; H76 = H.parent / 'E0076'
SRC_SHA = '57a1625f450303c8b6a63a291d10c44f507884b41659a23b7905459def8e8b41'
src = (H76 / 'run_experiment.py').read_bytes(); assert hashlib.sha256(src).hexdigest() == SRC_SHA
t = src.decode()


def R(old, new, n=1):
    global t
    c = t.count(old); assert c == n, (c, n, old[:160]); t = t.replace(old, new)


def between(start, end, new):
    """Replace the text from `start` (inclusive) to `end` (exclusive), both unique."""
    global t
    assert t.count(start) == 1 and t.count(end) == 1, (start[:80], end[:80]); i0 = t.index(start); i1 = t.index(end); assert i0 < i1; t = t[:i0] + new + t[i1:]


# ---------------- header, ids, constants
R(t.splitlines()[0] + '\n', '"""E0079 runner: E0076\'s runner (57a1625f..., itself E0075\'s de39101a..., E0073 attempt-02\'s 2cbc788f..., E0072\'s, H0001 attempt-02\'s and E0071\'s) with the fresh per-seed stream (the loaded stream is discarded), the 24,576-row pool, the three-way training-loss split, the train-extra-04 subset NLL and the adapted full-pool and cache-prefix gates (see build_runner.py). Built by build_runner.py."""\n')
R('EXPERIMENT_ID="E0076"', 'EXPERIMENT_ID="E0079"')
R("E76_START=829440; E76_LR0=0.0005; E76_STREAM_PASSES=1440   # E0076: the loaded state is E0073's resumable end state at update 829,440 (stream pass 1,440), whose group lr is exactly 0.0005; no code writes the rate",
  "E79_START=829440; E79_LR0=0.0005; E79_START_PASS=2880   # E0079: the loaded state is E0073's resumable end state at update 829,440 (global pass 2,880), whose group lr is exactly 0.0005; no code writes the rate; its stream is discarded")
R("DENSE_HOOK=None   # E0076:", "DENSE_HOOK=None   # E0079:")
R("STREAM_SEED0=20261215; NNEW3=6144; SEED03=105760; NPOOL65=6144; PB=384   # PB: batches per pass in this record's second half (12,288 / 32); E0065's passes have 192",
  "STREAM_SEED0=20261216; NNEW3=6144; SEED03=105760; NPOOL65=6144; PB=768; NNEW4=6144; NNEW5=6144; SEED04=111904; SEED05=118048; CS_COMMIT='67c21ae2f462326e6a27aa8470f06c466da59cbe'   # PB: batches per pass in this record (24,576 / 32); E0065's passes have 192, E0070-E0076's 384; the fresh stream is manual_seed(20261216 + seed)")
R("NPOOL=12288;", "NPOOL12=12288; NPOOL=24576;")
t = t.replace('E76_', 'E79_')
R("        _exp_lr=E79_LR0   # E0076:", "        _exp_lr=E79_LR0   # E0079:")

# ---------------- fit_pool: fresh stream, three-way split
R("    order=torch.Generator(device='cpu').manual_seed(seed)\n", "    order=torch.Generator(device='cpu').manual_seed(STREAM_SEED0+seed)   # E0079: the fresh per-seed stream; a loaded E0073 stream is discarded in the resume branch below (a state saved by this record restores its own)\n")
between("        if training:\n            ta=np.array(training,dtype=np.float64)", "        if log_every and (L0+len(rows))%log_every==1:",
        "        if training:\n            ta=np.array(training,dtype=np.float64); tn=np.array(training_new,dtype=bool); tn2=np.array(training_new2,dtype=bool); assert len(ta)==len(tn)==len(tn2); m0=~tn; m1=tn&~tn2; m2=tn2\n"
        "            split_rows.append({'look':L0+len(rows)-1,'train_loss_original_rows_0_6143':float(ta[m0].mean()) if m0.any() else None,'train_loss_train_extra_03_rows_6144_12287':float(ta[m1].mean()) if m1.any() else None,'train_loss_new_rows_12288_24575':float(ta[m2].mean()) if m2.any() else None,'presentations_original':int(m0.sum()),'presentations_train_extra_03':int(m1.sum()),'presentations_new':int(m2.sum())})\n")
R("    pass_idx=0; perm=None; pos=0; seen=[]; training=[]; training_new=[]\n", "    pass_idx=0; perm=None; pos=0; seen=[]; training=[]; training_new=[]; training_new2=[]\n")
between("    def loop_state():\n", "    restore_checks=None\n",
        "    def loop_state():\n"
        "        if perm is None: g_=torch.Generator(device='cpu'); g_.set_state(order.get_state()); nxt=torch.randperm(N,generator=g_)[:e0002.BATCH].tolist()   # fresh stream before its first pass: peek without advancing\n"
        "        elif pos<per_pass: nxt=perm[pos*e0002.BATCH:(pos+1)*e0002.BATCH].tolist()\n"
        "        else: g_=torch.Generator(device='cpu'); g_.set_state(order.get_state()); nxt=torch.randperm(N,generator=g_)[:e0002.BATCH].tolist()   # peek at the next pass without advancing the stream\n"
        "        return {'order_state':order.get_state().clone(),'pass_idx':pass_idx,'perm':(perm.clone() if perm is not None else torch.zeros(0,dtype=torch.int64)),'pos':pos,'seen':list(seen),'training':list(training),'training_new':list(training_new),'stream':'E0079','updates':len(trace),'looks_done':L0+len(rows),'next_batch_indices':nxt}\n")
between("    if resume:   # E0070's sealed end state", "    else: look([])\n",
        "    if resume:   # E0079: E0073's resumable end state (stream label 'E0071': generator, permutation, position, seen and next-batch indices are DISCARDED, the fresh per-seed stream starts at a pass boundary; every other field is restored exactly) or this record's own resumable state (stream label 'E0079': restored completely)\n"
        "        assert resume['stream'] in ('E0071','E0079') and len(resume['training'])==0 and resume['updates']>=E70_TOTAL\n"
        "        optimizer.load_state_dict(resume['adam'])\n"
        "        _exp_lr=E79_LR0   # E0079: the loaded 829,440 state and every state saved inside this constant-rate segment carry 0.0005 (asserted below, never set)\n"
        "        assert len(optimizer.param_groups)==1 and all(g_['lr']==_exp_lr for g_ in optimizer.param_groups)   # asserted, never set at load\n"
        "        torch.set_rng_state(resume['global_rng_state'].clone()); pass_idx=resume['pass_idx']; training=list(resume['training']); training_new=list(resume['training_new'])\n"
        "        if resume['stream']=='E0079':\n"
        "            order.set_state(resume['order_state']); perm=resume['perm'].clone(); pos=resume['pos']; seen=list(resume['seen'])\n"
        "            restore_checks={'adam_one_group_lr_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==_exp_lr,'global_rng_state_equal_loaded_bitwise':bool(torch.equal(torch.get_rng_state(),resume['global_rng_state'])),'stream_generator_state_equal_loaded':bool(torch.equal(order.get_state(),resume['order_state'])),'permutation_equal_loaded':bool(torch.equal(perm,resume['perm'])),'position_equal_loaded':pos==resume['pos'],'pass_counter_equal_loaded':pass_idx==resume['pass_idx'],'seen_equal_loaded':seen==list(resume['seen']),'next_batch_indices_equal_loaded':loop_state()['next_batch_indices']==resume['next_batch_indices']}\n"
        "        else:\n"
        "            assert resume['pass_idx']==E79_START_PASS and resume['updates']==E79_START   # E0073's end state: the loaded stream fields are never read below\n"
        "            perm=None; pos=0; seen=[]; fresh_=torch.Generator(device='cpu').manual_seed(STREAM_SEED0+seed)\n"
        "            restore_checks={'adam_one_group_lr_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==_exp_lr,'global_rng_state_equal_loaded_bitwise':bool(torch.equal(torch.get_rng_state(),resume['global_rng_state'])),'stream_generator_state_equals_fresh_manual_seed_20261216_plus_seed':bool(torch.equal(order.get_state(),fresh_.get_state())),'stream_generator_state_differs_from_loaded':not bool(torch.equal(order.get_state(),resume['order_state'])),'fresh_stream_starts_at_a_pass_boundary_without_permutation_position_or_seen':perm is None and pos==0 and seen==[],'pass_counter_equal_loaded_2880':pass_idx==resume['pass_idx']==E79_START_PASS,'training_lists_empty':len(training)==0 and len(training_new)==0}\n")
R("training.extend(loss.detach().tolist()); training_new.extend((indices>=NPOOL65).tolist()); seen.extend(indices.tolist())", "training.extend(loss.detach().tolist()); training_new.extend((indices>=NPOOL65).tolist()); training_new2.extend((indices>=NPOOL12).tolist()); seen.extend(indices.tolist())")
R("if len(trace)%every==0: look(training); training=[]; training_new=[]\n", "if len(trace)%every==0: look(training); training=[]; training_new=[]; training_new2=[]\n")

# ---------------- setup: the 12,288-row checks keep their meaning; the pool is then extended
R("assert pool_cover.shape==(NPOOL,ATOMS,ATOMS)", "assert pool_cover.shape==(NPOOL12,ATOMS,ATOMS)")
R("selfdual=[i for i in range(NPOOL) if fp_du[i]==fp_pool[i]]", "selfdual=[i for i in range(NPOOL12) if fp_du[i]==fp_pool[i]]")
R("for i in range(NPOOL) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool", "for i in range(NPOOL12) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool")
R("'duplicate_pool_fingerprints':NPOOL-len(set_pool),'duplicate_dual_fingerprints':NPOOL-len(set(fp_du))", "'duplicate_pool_fingerprints':NPOOL12-len(set_pool),'duplicate_dual_fingerprints':NPOOL12-len(set(fp_du))")
EXT = r'''    # ---------------- E0079: the pool is extended to 24,576 rows. Rows 0-12,287 are E0076's pool (every check above ran on them unchanged); rows 12,288-18,431 are train-extra-04, rows 18,432-24,575 train-extra-05 ----------------
    pool12_cover,du12_cover=pool_cover,du_cover; S.train12,S.train_d12=S.train,S.train_d; S.pool12_fp_list_sha256=hashlib.sha256(''.join(fp_pool).encode()).hexdigest()
    def load_new(dirp,expected_manifest,passed_sha,seed0,count_expected):
        dd_=Path(dirp).resolve(strict=True); dm_=dd_/'artifact-manifest.json'; man_=read(dm_); dg_=sha(dm_); assert dg_==expected_manifest==passed_sha,(dirp,dg_)
        for x in man_['artifacts']: assert (dd_/x['path']).stat().st_size==x['size_bytes'] and sha(dd_/x['path'])==x['sha256'],x
        assert man_['generator_sha256']==GEN_SHA and man_['count']==count_expected and man_['base_seed']==seed0 and man_['atoms']==ATOMS and man_['causalsets_commit']==CS_COMMIT and man_['causalsets_branch']=='sparse_links_causets',dirp
        c_,n_,s_,edges_=read_links(dd_/'links.bin'); assert (c_,n_,s_)==(count_expected,ATOMS,seed0)
        fps_=[fingerprint(e) for e in edges_]
        assert [g['ordered_cover_sha256'] for g in man_['graphs']]==fps_ and [g['edge_count'] for g in man_['graphs']]==[len(e) for e in edges_] and [g['seed'] for g in man_['graphs']]==[seed0+k for k in range(1,count_expected+1)]
        cov_=tensor_from_edges(edges_); assert bool(baseline.valid_cover(cov_).all())
        return dg_,man_,edges_,fps_,cov_
    S.data4_manifest_sha,man4,new4_edges,fp_new4,new4_cover=load_new(a.data_dir4,DATA04_MANIFEST,a.data4_manifest_sha,SEED04,NNEW4)
    S.data5_manifest_sha,man5,new5_edges,fp_new5,new5_cover=load_new(a.data_dir5,DATA05_MANIFEST,a.data5_manifest_sha,SEED05,NNEW5)
    S.new4_cover,S.new5_cover=new4_cover,new5_cover
    nd_edges=[dual_edges(e) for e in new4_edges+new5_edges]
    pool_edges=pool_edges+new4_edges+new5_edges; fp_pool=fp_pool+fp_new4+fp_new5; pool_cover=torch.cat([pool12_cover,new4_cover,new5_cover]); assert pool_cover.shape==(NPOOL,ATOMS,ATOMS)
    du_edges=du_edges+nd_edges; fp_du=fp_du+[fingerprint(e) for e in nd_edges]; du_cover=tensor_from_edges(du_edges)
    c1x={'edge_counts_unchanged':all(len(x)==len(y) for x,y in zip(pool_edges,du_edges)),'every_source_below_destination':all(u<v for e in du_edges for u,v in e) and all(u<v for e in pool_edges for u,v in e),'all_valid_ordered_cover_reductions':bool(baseline.valid_cover(du_cover).all()),
         'edge_lists_have_no_duplicates':all(len(set(e))==len(e) for e in du_edges),'tensor_flip_agrees_with_edge_level_dual':bool(torch.equal(du_cover,pool_cover.flip(-1).flip(-2).transpose(-1,-2))),'dual_graph_count':len(du_edges),'dual_rows_equal_E0076_pool_duals_for_rows_0_12287':bool(torch.equal(du_cover[:NPOOL12],du12_cover))}
    c2x={'double_dual_edge_lists_equal_original':all(dual_edges(d)==e for d,e in zip(du_edges,pool_edges)),'double_dual_tensor_equal_original':bool(torch.equal(tensor_from_edges([dual_edges(d) for d in du_edges]),pool_cover))}
    set_pool=set(fp_pool); selfdual=[i for i in range(NPOOL) if fp_du[i]==fp_pool[i]]
    c3x={'self_dual_pool_count':len(selfdual),'self_dual_train_extra_04_count':sum(1 for i in selfdual if NPOOL12<=i<NPOOL12+NNEW4),'self_dual_train_extra_05_count':sum(1 for i in selfdual if i>=NPOOL12+NNEW4),'self_dual_rows_0_12287_count':sum(1 for i in selfdual if i<NPOOL12),'self_dual_pool_indices':selfdual,
         'dual_equals_other_pool_fingerprint_count':sum(1 for i in range(NPOOL) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool),'dual_equals_development_fingerprint_count':sum(1 for f in fp_du if f in set_dv),'duplicate_pool_fingerprints':NPOOL-len(set_pool),'duplicate_dual_fingerprints':NPOOL-len(set(fp_du)),'pool_development_overlap':len(set_pool&set_dv)}
    dual_ok_x=all(v for k,v in {**c1x,**c2x}.items() if isinstance(v,bool)) and all(c3x[k]==0 for k in ('dual_equals_other_pool_fingerprint_count','dual_equals_development_fingerprint_count','duplicate_pool_fingerprints','duplicate_dual_fingerprints','pool_development_overlap'))
    S.dual_checks['extended_pool_24576']={'check1_valid_duals':c1x,'check2_double_dual':c2x,'check3_no_collisions':c3x,'data4_manifest_sha256':S.data4_manifest_sha,'data5_manifest_sha256':S.data5_manifest_sha,'pool_rows_0_12287_fingerprint_list_sha256':S.pool12_fp_list_sha256,'pool_rows_0_24575_fingerprint_list_sha256':hashlib.sha256(''.join(fp_pool).encode()).hexdigest(),
        'rows_12288_18431_equal_train_extra_04_generated_covers':bool(torch.equal(pool_cover[NPOOL12:NPOOL12+NNEW4],new4_cover)),'rows_18432_24575_equal_train_extra_05_generated_covers':bool(torch.equal(pool_cover[NPOOL12+NNEW4:],new5_cover)),'rows_0_12287_equal_E0076_pool':bool(torch.equal(pool_cover[:NPOOL12],pool12_cover)),'all_passed':dual_ok_x}
    S.dual_ok=S.dual_ok and dual_ok_x and S.dual_checks['extended_pool_24576']['rows_12288_18431_equal_train_extra_04_generated_covers'] and S.dual_checks['extended_pool_24576']['rows_18432_24575_equal_train_extra_05_generated_covers'] and S.dual_checks['extended_pool_24576']['rows_0_12287_equal_E0076_pool']
    S.selfdual_count=len(selfdual); S.pool_cover,S.du_cover=pool_cover,du_cover
    if not S.dual_ok:
        baseline.write(out/'dual_checks_FAILED.json',S.dual_checks); raise SystemExit('EXTENDED DUAL CHECKS FAILED')
    S.train=prepare(pool_cover); S.train_d=prepare(du_cover)
    S.dual_checks['prepare_first_12288_rows_equal_E0076_pool_preparation_original_and_dual']=all(torch.equal(x[:NPOOL12],y) for x,y in zip(S.train,S.train12)) and all(torch.equal(x[:NPOOL12],y) for x,y in zip(S.train_d,S.train_d12)); assert S.dual_checks['prepare_first_12288_rows_equal_E0076_pool_preparation_original_and_dual']
    del S.train12,S.train_d12
'''
R("    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))\n", EXT + "    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))\n")
R("DATA01_MANIFEST=", "DATA04_MANIFEST='fcd3e730e310b950cd7c61ed15e342e91c6b0199df5f81093fa75b5aadbe1856'; DATA05_MANIFEST='8bc58cec7092f876cea56f4b0bc927bd8c36086f162f76502a60c22993164466'; DATA01_MANIFEST=")

# ---------------- seed_ctx / run_fit: training-subset NLL on the first 64 train-extra-04 rows
R("        C.sub_nll_new=sub_nll_new\n", "        C.sub_nll_new=sub_nll_new\n"
  "        def sub_nll_new4(model):\n"
  "            \"\"\"Descriptive: the first 64 train-extra-04 rows (pool rows 12,288-12,351), original orientation, same link_nll and frozen-reference cache. Never used for selection.\"\"\"\n"
  "            sub=tuple(p[NPOOL12:NPOOL12+SUB_ROWS] for p in S.train)\n"
  "            with torch.no_grad(): return S.link_nll(model,(encode(model,sub),*S.collate(C.view.cache[NPOOL12:NPOOL12+SUB_ROWS],list(range(SUB_ROWS)))[1:]))\n"
  "        C.sub_nll_new4=sub_nll_new4\n")
R("'sub_new_raw':[],'sub_new_ema':[],", "'sub_new_raw':[],'sub_new_ema':[],'sub_new4_raw':[],'sub_new4_ema':[],")
R("st['sub_new_ema'].append(float(ema.evaluate(lambda: C.sub_nll_new(model)).mean()));", "st['sub_new_ema'].append(float(ema.evaluate(lambda: C.sub_nll_new(model)).mean())); st['sub_new4_raw'].append(float(C.sub_nll_new4(model).mean())); st['sub_new4_ema'].append(float(ema.evaluate(lambda: C.sub_nll_new4(model)).mean()));")

# ---------------- regen_stream docstring
R("a fresh torch.Generator seeded 20261215+seed, randperm(12288) per pass, each cut into 384 batches of 32;", "a fresh torch.Generator seeded 20261216+seed, randperm(24576) per pass, each cut into 768 batches of 32;")

# ---------------- gates
NEW_GATE = r'''def full_pool_gate(S,C,es):
    """24,576-row pool, 1,536 updates resumed from E0073's end state (update 829,440; global passes 2,881 and 2,882 = passes 1 and 2 of the fresh stream manual_seed(20261216 + seed), the loaded stream discarded): stream against an independently regenerated randperm(24576) (passes 1 and 2), orientation, restore checks, pool rows (including train-extra-04 and -05), duals (every row of the pool, and a dual-presented batch of new rows through the training path), constant lr 0.0005."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; GU=2*PB; U0=int(es['updates']); assert U0==E79_START
    R=run_fit(S,C,view,U0+GU,zero,optimizer_factory=adam_factory,track_updates=True,every=EVERY,resume=es)
    reg,perms,_s0,_p0,_fin=regen_stream(C.seed,2); seg=np.array(R.trace[U0:],dtype=np.int64)
    perm_ok=all(torch.equal(p.sort().values,torch.arange(NPOOL)) for p in perms); flat=[i for b in R.trace[U0:] for i in b]
    pass1=sorted(flat[:PB*BATCH])==list(range(NPOOL)); pass2=sorted(flat[PB*BATCH:])==list(range(NPOOL)); new_rows_used=sorted(set(flat)&set(range(NPOOL12,NPOOL)))
    flat_flags=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)
    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)
    duals_all_rows=bool(torch.equal(view.train_d[3],flip(view.train[3])))
    new_rows_loaded=bool(torch.equal(view.train[3][NPOOL12+NNEW4:],S.new5_cover)) and bool(torch.equal(view.train[3][NPOOL12:NPOOL12+NNEW4],S.new4_cover)) and bool(torch.equal(view.train[3][NPOOL65:NPOOL12],S.new3_cover)) and bool(torch.equal(view.train[3][NPOOL33:NPOOL65],S.new2_cover)) and bool(torch.equal(view.train[3][:NPOOL33],S.pool_cover[:NPOOL33])) and bool(torch.equal(view.train[3][:NPOOL65],S.pool_cover[:NPOOL65])) and view.N==NPOOL and len(view.cache)==NPOOL and len(view.cache_d)==NPOOL and len(view.neg)==NPOOL and len(view.neg_d)==NPOOL
    m=C.new_candidate(); m.train(); m.requires_grad_(False)
    for n_,p_ in m.named_parameters():
        if n_.startswith(S.trainable): p_.requires_grad_(True)
    C.rev=zero; idx=torch.cat([torch.arange(NPOOL12,NPOOL12+16),torch.arange(NPOOL-16,NPOOL)]); C.flag_log=[]
    loss=C.train_batch(view,m,idx,True); dual_batch_ok=bool(torch.isfinite(loss).all()) and bool(C.flag_log[-1].all())
    chk={'stream_generator_seed_is_20261216_plus_seed':STREAM_SEED0+C.seed==20261216+C.seed,'updates_829441_to_830208_equal_regenerated_fresh_pass_1':bool(np.array_equal(seg[:PB],reg[:PB])),'updates_830209_to_830976_equal_regenerated_fresh_pass_2':bool(np.array_equal(seg[PB:2*PB],reg[PB:2*PB])),
         'first_update_batch_equals_first_32_of_fresh_pass_1':seg[0].tolist()==perms[0][:BATCH].tolist(),'every_regenerated_pass_is_a_permutation_of_0_24575':bool(perm_ok),'pass_2881_covers_all_24576_rows_once':pass1,'pass_2882_covers_all_24576_rows_once':pass2,
         'pass_2881_is_original_orientation':bool((~R.flags[:PB]).all()),'pass_2882_is_dual_orientation':bool(R.flags[PB:2*PB].all()),'orientation_log_is_O_x768_then_D_x768':flat_flags=='O'*PB+'D'*PB,'new_rows_used_in_1536_updates':len(new_rows_used),
         'restore_checks_all_true':all(R.result['restore_checks'].values()),'restore_checks':R.result['restore_checks'],
         'new_rows_loaded_equal_generated_covers_and_E0076_pool_prefix_unchanged':new_rows_loaded,'dual_tensor_equals_flipped_transposed_original_all_24576_rows':duals_all_rows,'dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite':dual_batch_ok,'batch_trace_len':len(R.trace),
         'learning_rate_constant_0.0005':all(x==[E79_LR0] for x in R.lrlog.lrs) and E79_LR0==0.0005 and len(R.lrlog.lrs)==GU and R.lrlog.types=={torch.optim.Adam} and R.lrlog.groups=={1},
         'adam_steps_829440_plus_1536':sorted({int(v['step']) for v in R.st['end_state']['adam']['state'].values()})==[U0+GU]}
    req=tuple(k for k in chk if k not in ('restore_checks','new_rows_used_in_1536_updates','batch_trace_len'))
    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req) and len(new_rows_used)>0 and len(R.trace)==U0+GU,'raw_nll_looks_4321_to_4328':R.st['rcurve'],'seconds':R.result['seconds']}

def cache_prefix_gate(S,C):
    """Rows 0-12,287 and rows 0-6,143 of the 24,576-row cache (original and dual orientation) equal caches built over those rows alone (independent builds)."""
    ref=C.reference; v=C.view; r={}
    eq=lambda a,b: all(all(torch.equal(x,y) for x,y in zip(ra,rb)) for ra,rb in zip(a,b))
    for n_,tag_ in ((NPOOL12,'12288'),(NPOOL65,'6144')):
        tr=tuple(p[:n_] for p in S.train); trd=tuple(p[:n_] for p in S.train_d)
        c1=S.cache_likelihood(ref,tr,S.encode(ref,tr),32); c2=S.cache_likelihood(ref,trd,S.encode(ref,trd),32)
        r[f'cache_rows_0_{n_-1}_equal_independent_{tag_}_build']=eq(v.cache[:n_],c1) and len(c1)==n_; r[f'dual_cache_rows_0_{n_-1}_equal_independent_{tag_}_build']=eq(v.cache_d[:n_],c2) and len(c2)==n_; del c1,c2
    r['passed']=all(r.values()); return r

'''
between("def full_pool_gate(S,C,es):", "def pool_gate_and_bench(S,C,workers,bench):", NEW_GATE)
assert 'E76_' not in t and 'LR_SCHED' not in t
(H / 'run_experiment.py').write_text(t)
print('wrote', H / 'run_experiment.py', hashlib.sha256(t.encode()).hexdigest())
