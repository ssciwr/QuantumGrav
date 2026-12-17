"""E0079 data checks (adapted from E0039/check_data.py, fabdbd7c...; extra argv[5] = train-extra-04 | train-extra-05; E0039 data checks 1-5 on the generated training graphs, then seal the data directory (data/train-extra-03) with its own artifact-manifest.json.
Usage: check_data.py DATA_DIR ATTEMPT_DIR GEN_INFO_JSON MAIN_CHECKOUT
Exit status is non-zero if any of checks 1-4 fails (check 5 is descriptive).
Copied from E0037/check_data.py; changed for the 6,144-graph draw with base seed 105760 and the disjointness check against the pool (384 pilot train + train-extra-01 + train-extra-02) and its duals."""
import hashlib, importlib.util, json, os, struct, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import ks_2samp

ATOMS=64; COUNT=6144
NAME=sys.argv[5]; SEED0={'train-extra-04':111904,'train-extra-05':118048}[NAME]; OTHER={'train-extra-04':'train-extra-05','train-extra-05':'train-extra-04'}[NAME]
PROGRAM='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/'
EXTRA03=PROGRAM+'data/train-extra-03'; EXTRA03_MANIFEST='0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'; EXTRA03_SEEDS=(105761,111904)
EXTRA01='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-01'; EXTRA01_MANIFEST='b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e'; EXTRA01_SEEDS=(100001,102688)
EXTRA02='/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/data/train-extra-02'; EXTRA02_MANIFEST='4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d'; EXTRA02_SEEDS=(102689,105760)
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def parse(path):
    b=Path(path).read_bytes(); count,n,seed=struct.unpack_from('<iii',b,0); off=12; graphs=[]; presorted=True
    for _ in range(count):
        k,=struct.unpack_from('<i',b,off); off+=4; e=list(struct.iter_unpack('<ii',b[off:off+8*k])); off+=8*k; presorted&=(e==sorted(e)); graphs.append(sorted(e))
    assert off==len(b); return (count,n,seed),graphs,b,presorted
def fingerprint(edges):
    h=hashlib.sha256(f"{ATOMS}:".encode())
    for p,c in edges: h.update(f"{p},{c};".encode())
    return h.hexdigest()
def dual(edges): return sorted((ATOMS-1-v,ATOMS-1-u) for u,v in edges)
def stats(edges):
    indeg=np.zeros(ATOMS,int); outdeg=np.zeros(ATOMS,int); chain=np.ones(ATOMS,int)
    for u,v in edges: outdeg[u]+=1; indeg[v]+=1
    for u,v in sorted(edges,key=lambda x:x[1]): chain[v]=max(chain[v],chain[u]+1)   # sorted by destination: all of u's predecessors are final (u<v)
    return len(edges),int(indeg.max()),int(outdeg.max()),int(chain.max())
def summ(x):
    x=np.asarray(x,float); return {'mean':float(x.mean()),'std':float(x.std()),'min':float(x.min()),'q05':float(np.quantile(x,.05)),'q25':float(np.quantile(x,.25)),'median':float(np.median(x)),'q75':float(np.quantile(x,.75)),'q95':float(np.quantile(x,.95)),'max':float(x.max())}

def main():
    data,att,info,main_co=map(Path,sys.argv[1:5]); info=json.loads(info.read_text()); audit=Path(__file__).resolve().parents[4]
    base=load(audit/'experiments/autoencoder-program/baseline/run.py','b0'); assert sha(audit/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    res={'checks':{}}; ok=True
    hdr,graphs,raw,presorted=parse(data/'links.bin')
    # 2. validity / parse
    cover=torch.zeros(len(graphs),ATOMS,ATOMS,dtype=torch.bool)
    for i,e in enumerate(graphs):
        assert len(set(e))==len(e) and all(0<=u<v<ATOMS for u,v in e)
        for u,v in e: cover[i,u,v]=True
    valid=base.valid_cover(cover)
    c2={'header':list(hdr),'parsed_graph_count':len(graphs),'all_64_atoms':hdr[1]==ATOMS,'base_seed_in_header':hdr[2],'edge_lists_sorted_in_file':presorted,'valid_ordered_cover_graphs':int(valid.sum()),'all_edges_source_below_destination':True,
        'generator_assertions':'Julia generator @assert on every sample (time order, source<destination, sorted neighbours are covers, reachability agrees with CausalSets order); it exited successfully'}
    c2['passed']=hdr==(COUNT,ATOMS,SEED0) and len(graphs)==COUNT and bool(valid.all()); res['checks']['2_validity']=c2; ok&=c2['passed']
    # 1. thread invariance
    t1=(att/'data-checks/threads1_first64.bin').read_bytes(); n1=struct.unpack_from('<iii',t1,0)
    c1={'single_thread_file_header':list(n1),'bytes_compared':len(t1)-12,'single_thread_sha256':hashlib.sha256(t1).hexdigest(),'threaded_threads':info['threads']}
    c1['passed']=n1==(64,ATOMS,SEED0) and t1[12:]==raw[12:12+len(t1)-12]; res['checks']['1_thread_invariance']=c1; ok&=c1['passed']
    # 3. disjointness
    fp=[fingerprint(e) for e in graphs]; fpd=[fingerprint(dual(e)) for e in graphs]
    folds,co=base.read_pilot(audit/'experiments/minkowski64-pilot')
    tr=[sorted((int(u),int(v)) for u,v in g.nonzero().tolist()) for g in folds['train']]; dv=[sorted((int(u),int(v)) for u,v in g.nonzero().tolist()) for g in folds['validation']]
    fptr=[fingerprint(e) for e in tr]; fpdv=[fingerprint(e) for e in dv]; fptrd=[fingerprint(dual(e)) for e in tr]
    assert fptr==[r['ordered_cover_sha256'] for r in co['train']] and fpdv==[r['ordered_cover_sha256'] for r in co['validation']]
    ex=Path(EXTRA01); assert sha(ex/'artifact-manifest.json')==EXTRA01_MANIFEST; exm=json.loads((ex/'artifact-manifest.json').read_text())
    for x in exm['artifacts']: assert (ex/x['path']).stat().st_size==x['size_bytes'] and sha(ex/x['path'])==x['sha256'],x
    _,g01,_,_=parse(ex/'links.bin'); assert [fingerprint(e) for e in g01]==[g['ordered_cover_sha256'] for g in exm['graphs']]
    fp01=[fingerprint(e) for e in g01]; fp01d=[fingerprint(dual(e)) for e in g01]
    ex2=Path(EXTRA02); assert sha(ex2/'artifact-manifest.json')==EXTRA02_MANIFEST; exm2=json.loads((ex2/'artifact-manifest.json').read_text())
    for x in exm2['artifacts']: assert (ex2/x['path']).stat().st_size==x['size_bytes'] and sha(ex2/x['path'])==x['sha256'],x
    _,g02,_,_=parse(ex2/'links.bin'); assert [fingerprint(e) for e in g02]==[g['ordered_cover_sha256'] for g in exm2['graphs']]
    fp02=[fingerprint(e) for e in g02]; fp02d=[fingerprint(dual(e)) for e in g02]
    ex3=Path(EXTRA03); assert sha(ex3/'artifact-manifest.json')==EXTRA03_MANIFEST; exm3=json.loads((ex3/'artifact-manifest.json').read_text())
    for x in exm3['artifacts']: assert (ex3/x['path']).stat().st_size==x['size_bytes'] and sha(ex3/x['path'])==x['sha256'],x
    _,g03,_,_=parse(ex3/'links.bin'); assert [fingerprint(e) for e in g03]==[g['ordered_cover_sha256'] for g in exm3['graphs']]
    fp03=[fingerprint(e) for e in g03]; fp03d=[fingerprint(dual(e)) for e in g03]
    oth=Path(PROGRAM+'data/'+OTHER); _,gO,_,_=parse(oth/'links.bin'); fpO=[fingerprint(e) for e in gO]; fpOd=[fingerprint(dual(e)) for e in gO]
    E33=set(fptr)|set(fp01)|set(fp02)|set(fp03); E33D=set(fptrd)|set(fp01d)|set(fp02d)|set(fp03d)   # pilot train + train-extra-01/02/03 and their duals
    OT=set(fpO); OTD=set(fpOd)
    new,newd,P,V,PD=set(fp),set(fpd),set(fptr),set(fpdv),set(fptrd); selfdual=[i for i in range(COUNT) if fp[i]==fpd[i]]; sd=set(selfdual)
    c3={'duplicate_new_fingerprints':COUNT-len(new),'new_equals_pool':len(new&E33),'new_equals_pool_dual':len(new&E33D),'new_dual_equals_pool':len(newd&E33),'new_equals_development':len(new&V),'new_dual_equals_development':len(newd&V),
        'new_equals_other_new_dual_excluding_self_dual':sum(1 for i in range(COUNT) if fp[i] in newd and i not in sd),'new_equals_pilot_train':len(new&P),'new_equals_pilot_train_dual':len(new&PD),'new_dual_equals_pilot_train':len(newd&P),
        'pool_size_pilot_train_plus_extra_01_02_03':len(E33),'pool_duplicates':len(fptr)+len(fp01)+len(fp02)+len(fp03)-len(E33),'new_equals_other_new_set':len(new&OT),'new_equals_other_new_set_dual':len(new&OTD),'new_dual_equals_other_new_set':len(newd&OT),'other_new_set':OTHER,'self_dual_new_count':len(selfdual),'self_dual_new_indices_1based':[i+1 for i in selfdual],'pilot_test_fold_read':False}
    c3['passed']=all(c3[k]==0 for k in c3 if k not in ('self_dual_new_count','self_dual_new_indices_1based','pilot_test_fold_read','pool_size_pilot_train_plus_extra_01_02_03','pool_duplicates','other_new_set')); res['checks']['3_disjointness']=c3; ok&=c3['passed']
    # 4. distribution
    S_new=np.array([stats(e) for e in graphs]); S_tr=np.array([stats(e) for e in tr]); c4={'method':'scipy.stats.ks_2samp (two-sided, method=auto)','n_new':COUNT,'n_pilot_train':len(tr),'chain_length_counted_in_atoms':True,'tests':{}}
    for j,name in enumerate(('cover_links','max_in_degree','max_out_degree','longest_chain_atoms')):
        r=ks_2samp(S_new[:,j],S_tr[:,j]); c4['tests'][name]={'ks_statistic':float(r.statistic),'p_value':float(r.pvalue),'new':summ(S_new[:,j]),'pilot_train':summ(S_tr[:,j])}
    c4['passed']=all(t['p_value']>=0.001 for t in c4['tests'].values()); res['checks']['4_distribution']=c4; ok&=c4['passed']
    # 5. seed range (descriptive)
    seeds=[SEED0+k for k in range(1,COUNT+1)]
    c5={'descriptive_only':True,'train_extra_03_seed_range':list(EXTRA03_SEEDS),'overlaps_train_extra_03':not (seeds[-1]<EXTRA03_SEEDS[0] or seeds[0]>EXTRA03_SEEDS[1]),'overlaps_A0001_200001_200256':not (seeds[-1]<200001 or seeds[0]>200256),'overlaps_pilot_64001_64512':not (seeds[-1]<64001 or seeds[0]>64512),'seed_range':[seeds[0],seeds[-1]],'train_extra_01_seed_range':list(EXTRA01_SEEDS),'overlaps_train_extra_01':not (seeds[-1]<EXTRA01_SEEDS[0] or seeds[0]>EXTRA01_SEEDS[1]),'train_extra_02_seed_range':list(EXTRA02_SEEDS),'overlaps_train_extra_02':not (seeds[-1]<EXTRA02_SEEDS[0] or seeds[0]>EXTRA02_SEEDS[1]),'below_confirmation_range_1000000':seeds[-1]<1000000,'header_base_seed':hdr[2]}
    res['checks']['5_seed_range']=c5
    res['all_checks_1_to_4_passed']=bool(ok); (att/'data-checks').mkdir(exist_ok=True); (att/'data-checks/data_checks.json').write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
    print(json.dumps(res,indent=2))
    if not ok: print('DATA CHECKS FAILED'); sys.exit(1)
    # seal the data directory
    arts=[{'path':p,'size_bytes':(data/p).stat().st_size,'sha256':sha(data/p)} for p in ('links.bin','generation.log')]
    man={'experiment_id':'E0079-data','dataset':NAME,'directory':str(data),'generator':'experiments/autoencoder-program/experiments/E0079/generate.jl (byte-identical copy of E0039/generate.jl)','generator_sha256':info['generator_sha256'],'plan_sha256':info['plan_sha256'],'causalsets_path':info['causalsets_path'],'causalsets_commit':info['causalsets_commit'],'causalsets_branch':info['causalsets_branch'],
         'causalsets_git_status_porcelain':info['causalsets_status'],'julia_version':info['julia_version'],'command':info['command'],'threads':info['threads'],'count':COUNT,'atoms':ATOMS,'base_seed':SEED0,'seed_rule':f'sample k (1..6144) uses Xoshiro({SEED0} + k)',
         'format':'little-endian Int32: count, atoms, base seed, then per graph edge count and zero-based (source, destination) pairs in generator order',
         'data_checks_summary':{k:({kk:vv for kk,vv in v.items() if kk!='tests'} if k!='4_distribution' else {t:{'ks_statistic':x['ks_statistic'],'p_value':x['p_value']} for t,x in v['tests'].items()}) for k,v in res['checks'].items()},
         'graphs':[{'index':i+1,'seed':SEED0+i+1,'ordered_cover_sha256':fp[i],'edge_count':len(graphs[i])} for i in range(COUNT)],'artifacts':arts}
    out=data/'artifact-manifest.json'; b=(json.dumps(man,indent=2,allow_nan=False)+'\n').encode()
    with out.open('xb') as f: f.write(b); f.flush(); os.fsync(f.fileno())
    assert out.read_bytes()==b and all(sha(data/x['path'])==x['sha256'] for x in json.loads(b)['artifacts'])
    print('SEALED',out,hashlib.sha256(b).hexdigest())
if __name__=='__main__': main()
