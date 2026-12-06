"""E0065: the closing combination on E0058's recipe (E0055's recipe at a constant Adam rate 0.002): THREE changes together, each built as in its own record: (E0061) a second parallel pair-scorer branch (branch2_in nn.Linear(48,32) from its own generator seeded 20261213+seed, branch2_out bias-free (1,32) zero at start); (E0062) a second parallel global causal-order block (first_glob2 nn.Linear(21,48) from its own generator seeded 20261214+seed, second_glob2 bias-free (16,144) zero at start, built like E0051's first_glob/second_glob); (E0063) the gradient clip max_norm 1,000 instead of 10 (clip_grad_norm_, same call, same place, same parameter list, now all 31 tensors). The control is E0058's locked EMA and raw states (built in memory with E0058's sealed runner, clip 10 for the in-memory control only).
Copied from E0062/run_experiment.py (sha 8e4542ed...) and E0061/run_experiment.py (sha d98e8963...), which are copied from E0058/run_experiment.py (sha 7fda825d...), with E0063's clip handling (sha 17d0ce8f...): install_glob2 (E0062) and install_branch2 (E0061) are both installed, 31 tensors in the single Adam group, fit_pool and run_fit take the clip max_norm as an argument (candidate S_CLIP=1000, in-memory E0058 control CLIP_CTL=10), control = E0058 (in-memory reference built with E0058's own sealed installers, E0058 archive for the stream, hashes and NLL), gradient-norm and clip logging and the numerical-failure writer kept, ablations (zero branch2_out, branch_out, second_glob2, second_glob), the descriptive free-F1 curve only at E0058's archived curve cutoffs (0.54, 0.64), E0065 labels. Standing additions kept (training-subset NLL, resumable end state, resume-equality gate)."""
import argparse, copy, csv, glob, hashlib, importlib.util, inspect, json, math, multiprocessing, os, struct, sys, time, types
import torch.nn.functional as F
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
RUNNER="run_experiment.py"
EXPERIMENT_ID="E0065"; PLAN_SHA="59b40c5976e7befe0ed621a024629b8f70266e4167f959b3614f1f39fa24916b"; GEN_SHA="d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3"
E38_MANIFEST="41087cd49e7971887091361d630d969bcf324698b1233f156efe906b0a800498"; E38_RAW_CK={7:"cc626e307a2046b5a5165a49963796374ce3163faad56181e2abf4ebe60edbe8",17:"7a5114a576fd5035e81806671963d6515a38f11cb4cc3dd50d37c3e06cef1481"}; E38_RAW_EP={7:1428,17:1383}; E38_RAW_REF={7:(.60,.9002167508006096),17:(.55,.9055872308090329)}; LOCK_CUT={7:.52,17:.58}; LOCK_CUT2={7:.54,17:.64}; CURVE_STEP=6; THIRD="second.neighbor_residual_third"; DATA02_MANIFEST="4a63f7e48ba5661487865906ab1f8864803542d6c9070d57952d3cca13d25e2d"; E38_TOTAL=34560; E42_MANIFEST="d170d026aa7be0179da0da0da722723c759d6bdd9dc7a64a8434cee436fec169"; E42_RAW_EP={7:1280,17:1409}; E42_RAW_CUT={7:.59,17:.58}
E44_MANIFEST="34a4902067a48ab6aa35805037032ec615f5b8b8dffda0ee338fed1c8e8548f0"; E44_RAW_CK={7:"7ab11eceed6b0b07d826b562903988259d5603243d79375b03e80456903d730d",17:"8a9465e814f18489b3158fbaaec45c0dca7a3c5a853718ecfbc15d66642515bc"}; E44_RAW_EP={7:1342,17:1406}; E44_RAW_REF={7:(.55,.9089860245585442),17:(.55,.9124308479949832)}; E44_TOTAL=69120; REF_EVERY=48; EQ_EVERY=192; EQ_UPDATES=192; EQK_UPDATES=48; S_CLIP=1000; CLIP_CTL=10; SLOPE_FIRST=960; E47_TOTAL=69120; E48_TOTAL=138240; WIDE_SEED0=20261205; WIDE_IN=15; WIDE_OUT=48; WIDE_FIRST=('first_wide.weight','first_wide.bias'); WIDE_SECOND='second_wide.weight'; WIDE_NAMES=WIDE_FIRST+(WIDE_SECOND,); WIDE2_SEED0=20261206; WIDE2_FIRST=('first_wide2.weight','first_wide2.bias'); WIDE2_SECOND='second_wide2.weight'; WIDE2_NAMES=WIDE2_FIRST+(WIDE2_SECOND,); GLOB_SEED0=20261207; GLOB_IN=21; GLOB_OUT=48; GLOB_FIRST=('first_glob.weight','first_glob.bias'); GLOB_SECOND='second_glob.weight'; GLOB_NAMES=GLOB_FIRST+(GLOB_SECOND,); ALLNEW=WIDE_NAMES+GLOB_NAMES
E48_MANIFEST="15500f54b5ee7f21c743e7ff919269c6dd24cfbda48d9bb2a02d5e108ae0d8b6"; E48_RAW_CK={7:"ba0b929bb3e4ddcce091023e0dcb9114c39bf554243b9ab1aa4abee69935c6dd",17:"bf2633fccdc20ecbbbc2aae5d54390914c5bb5cc42b139445985aab03cef6f1b"}; E48_RAW_EP={7:1370,17:1320}; E48_RAW_REF={7:(.64,.9214946776628494),17:(.66,.9181928876787424)}
E47_MANIFEST="7809b71cbc88d35360687e98a9c8586e2157af3724ae73b5da9e708ffd1aab77"; E47_RAW_CK={7:"5436216975ab7f3f43bb9c5d6ae3c92b63b32e1b9c1832100a632baff38b8913",17:"99b1b65f1e815ef7307ea04e1856855f35ea41cef89609d283494423ea864c77"}; E47_RAW_EP={7:1379,17:1431}; E47_RAW_REF={7:(.51,.9138895338401198),17:(.54,.9144094921648502)}
E33_MANIFEST="bbc30da0edaedb972099207386fc856adea4c47dc5ca82e1739cba9516678c98"
E48_EMA_CK={7:"8eb857946a22c8535932a055f93486eef794190a12824ff046d049e3348f3454",17:"856e25706fd2ad3a330c526fa44a6fa11bcefdfc36851475af1377e876f382d2"}; E48_EMA_EP={7:1427,17:1415}; E48_EMA_REF={7:(.58,.9243926052004099),17:(.55,.9206711621955037)}
E50_MANIFEST="dda9805ae56ee79f5815894387d2b28200d5e8db05515006c8cd5ee18944afce"; E50_EMA_CK={7:"5e5f1ed5959a38c91b780192e375d859c7fb2a67c175155381f6f919aeb71e25",17:"35d9559e4a26f482062c6df82aaa3d20dcb3fac4f0de23cea663479188acd093"}; E50_EMA_EP={7:1440,17:1440}; E50_EMA_REF={7:(.59,.9249039739370346),17:(.59,.9206088418141007)}
DIAG_SEED=20261209; RIDGE=1e-3; ATOM_NORM=63
E51_MANIFEST="abc7f0e9b69ac9f159b55cc75793c65c8f513d17b8e8a651905ae2e52d6df3ab"; E51_TOTAL=138240
E51_RAW_CK={7:"27cad0df0f2eb408f5e27382f53d7090c5d23b7d192f826c5afef50743ac8eae",17:"6fa4ea3dfc6ec8f78f452cf3b3e3ca7060a00a205bd259b15d07511f0819bedd"}; E51_EMA_CK={7:"decfb8277b096028c3d624b6ac267181a38b3da255eb773cbbbb30147ca50533",17:"725a1ae8bc9b24fd0cd3a8d64fa4f300d1a8b602ff35978451021324bc894714"}
E51_RAW_EP={7:1426,17:1288}; E51_EMA_EP={7:1419,17:1417}; E51_RAW_REF={7:(.64,.9299469515681267),17:(.48,.9261217890307307)}; E51_EMA_REF={7:(.66,.9325243532657623),17:(.59,.930043650791049)}
BRANCH_SEED0=20261208; BRANCH_HID=32; BRANCH_NAMES=('branch_in.weight','branch_in.bias','branch_out')
GLOB2_SEED0=20261214; GLOB2_FIRST=('first_glob2.weight','first_glob2.bias'); GLOB2_SECOND='second_glob2.weight'; GLOB2_NAMES=GLOB2_FIRST+(GLOB2_SECOND,); ALLNEW=ALLNEW+GLOB2_NAMES; BRANCH2_SEED0=20261213; BRANCH2_NAMES=('branch2_in.weight','branch2_in.bias','branch2_out'); NPARAMS=31
E58_MANIFEST='e1a71f2d3fca22787b4a22c00dbedb37a470cee55d2a0b253a9fda0397c1ea94'; E58_RUNNER_SHA='7fda825dc87c72089daad0765402c6d5677cbd59d122b8a9a3ed466f8f269e8a'; E58_TOTAL=276480
E58_EMA_CK={7:'512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b',17:'2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0'}; E58_RAW_CK={7:'26a2b337055e58591ce20ff4e9a5a43040b8c75a82f4ff609a324d356a038fd9',17:'10f0cf699a54d8eb8bee4fd14ce67843cb303c7df57699c3023ce7f9c27da2cc'}
E58_EMA_EP={7:1439,17:1376}; E58_RAW_EP={7:1360,17:1305}; E58_EMA_REF={7:(.52,0.9501421209424734),17:(.58,0.9505489272996783)}; E58_RAW_REF={7:(.54,0.9465534621849656),17:(.54,0.9464770881459117)}
E52_MANIFEST="c0d26019bd69b3665da9905049b9ad2c64f33d087c0756375c5f9bca83bb4423"; E52_TOTAL=138240; E52_EVERY=96; PREFIX_UPDATES=138240; TRUNC_MAX=720; E52_RUNNER_SHA="47af6a335b679515dd8eb55c936a40bd1e2f53443f06537310bb20499d2e9745"
E52_EMA_CK={7:"e3c14bf1fdb5a4a6dfcf65ab53e28984de98ba3805a8f649dad3b691db95d1d3",17:"1014206726e2842cdb1f36c632f87717d8bbd91274a60eaaa3e8fa4fdc68c780"}; E52_EMA_EP={7:1438,17:1434}; E52_EMA_REF={7:(.58,0.9344873866066337),17:(.62,0.9342453144490719)}
E55_MANIFEST="c188ffecf0f2e8e7f2f5cf3f27be5a5280e041b50e762b9c54adc2ed2aa8e827"; E55_TOTAL=276480; E55_RUNNER_SHA="75a62e7888efc2c2e6487a6fcbe9cc33ea00276978f32fb1048bf9ce50289eb8"
E55_EMA_CK={7:"c95cf65f5d6a38dd38de0ac1951a388fc85e8521c83ed1844619b11f79f0f0fb",17:"5032c4dcba5846e2886f68d7c4d6c04c0d89a1ac7ce2bf57fe4006bf117e235d"}; E55_RAW_CK={7:"558c22d43ce54697078ec355d20833c4cdb7b9ad3589d763301d9c9173131c55",17:"2e6e2adc3cc55ac6bf83fe64efee91b60b826512d44871d7680fbfa0244ff2a6"}
E55_EMA_EP={7:1435,17:1434}; E55_RAW_EP={7:1420,17:1371}; E55_EMA_REF={7:(.54,0.943568198941648),17:(.64,0.9461759431287646)}; E55_RAW_REF={7:(.66,0.94169363938272),17:(.52,0.9443436656147242)}
E53_MANIFEST="2bf7c47385b6a99ec37ad0504c2a6807fe74103adbaac52a6b4c37bc064ba6ed"; E56_MANIFEST="af2b6e2fce80fb0f2f7991ccc9573e0bc18716f49fd301972054f10c79515961"; E57_MANIFEST="d229c61718024f66c5a0d63aae6a26dc2199e3076944f15baffc370d211ab4c2"
E61_MANIFEST="6492c7dffcd18fc41d34174600de5da1266e9e7f1804e1d68650e47b059f1e4f"; E62_MANIFEST="59351f3f4cd7269f3c4a81699b787f4021e572098761bb4955777b8d2f6c17f7"; E63_MANIFEST="3b6ab297d4a339ee4a54c85615a13492a7f563fc211e7f6085bd6b2ec34bedfb"
E61_CUT={7:.65,17:.61}; E62_CUT={7:.60,17:.58}; E63_CUT={7:.65,17:.59}   # the single-factor records' sealed EMA cutoffs (plan); verified against each record's sealed summary
SUB_EVERY=12; SUB_ROWS=64; BOOT_SEED=20261202
E33_RUNNER="d42c31b74d0e658e0f6ecb48f431944758e365e00b56c11d4400f5c5ddd9a562"
E33_RAW_CK={7:"a5907a2f59541461b86f3252ca1383f9a81cd8f365f4cb17fb6164429b1c800b",17:"ad76361a56d6951d404f4d9cd24cd8e49149bb6aeceee130fbff6bb5f98ff2d0"}
E33_RAW_EP={7:1425,17:1434}; E33_RAW_REF={7:(.60,.8941283617168665),17:(.56,.8956108475103974)}
GEN_PATH=HERE.parent/'E0033'/'generate.jl'
E19_MANIFEST="0eb78058d0ec61c38605ef242ce42f0dc1abcdb71f839055bb95d4cbf71a06f4"
E23_MANIFEST="1e0d79926a3308b0efefd56ed386f9adf15706486f9daeceb1af26d209cc69b6"
E32_MANIFEST={7:"2568e1215805384c0bb4011d5efc4919292cac4cd6cb8e4e3866f52ab8021ad0",17:"149cf763253fb057de9cadffac998eeb9ef52100d845a38cda69384c643d244b"}
E32_ATT={7:"attempt-01",17:"attempt-02"}
E32_RAW_CK={7:"0e773bc43c8e629d46104165f18f8a991b9ad50f2030b104ef777b1e59930bdf",17:"2d3a67bccb24639e86e7d5e2dee27ce8c1df717c90a024bab505d52791d98848"}
E32_RAW_EP={7:1402,17:1415}; E32_RAW_REF={7:(.55,.8850148404017091),17:(.56,.8809924004599452)}
EPOCHS32=1440; TOTAL_UPDATES=276480; LR0=2e-3; LR_CTL=2e-3; ATOMS=64; EVERY=192; EVERY_GATE=24; BATCH=32; NPOOL33=3072; NPOOL=6144; NPILOT=384; NNEW=2688; NNEW2=3072; SEED02=102688; PASS_BATCHES=192; PASSES=1440; DATA01_MANIFEST="b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e"
SEEDS=(7,17)
REF23={7:(.56,.8632742138579488),17:(.56,.8544828649610281)}
CK23={7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}
EP23={7:60,17:59}
DECAY=.99
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
COEF=.25
PERM_SEED=20261204
BLOCKS=((300,360),(660,720),(1320,1440)); SLOPE_WINDOWS=(960,1200)
SMOKE=bool(os.environ.get('E0065_SMOKE'))
if SMOKE:   # non-evidential end-to-end smoke test: 768 updates (4 passes, original/dual/original/dual), looks every 192 (5 looks)
    TOTAL_UPDATES=768; CURVE_STEP=2; PASSES=4; BLOCKS=((0,1),(1,2),(3,4)); SLOPE_WINDOWS=(2,3); SUB_EVERY=2
NLOOK=TOTAL_UPDATES//EVERY+1
ARMS=('E0058_raw','E0058_ema','raw','ema')
LOCKED_ARMS=('E0058_raw','E0058_ema')
def state_hash(sd): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(sd.items()))).hexdigest()
def state_hash_shared(sd): return state_hash({k:v for k,v in sd.items() if not k.startswith(('first_glob2.','second_glob2.','branch2_'))})   # the 25 tensors E0058 also has: equals E0058's archived raw_state_sha256_by_epoch at look 0
def install_third_local(model):
    """E0044's third pass (COMPARATORS, the E0055 control and the ablation): z + F.linear(cat(incoming@z, outgoing@z), neighbor_residual_third), z = two-pass encoder output."""
    model.second.register_parameter("neighbor_residual_third", torch.nn.Parameter(torch.zeros((16, 32))))
    original = model.encode
    def encode_with_third_neighbor_residual(self, features, incoming, outgoing):
        z = original(features, incoming, outgoing)
        messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
        return z + F.linear(messages, self.second.neighbor_residual_third)
    model.encode = types.MethodType(encode_with_third_neighbor_residual, model)
    return model

def wide_init(seed,seed0=WIDE_SEED0):
    """Independent draw of the widening's first layer: default nn.Linear law (uniform +-1/sqrt(fan_in)), dedicated generator, weight then bias, no global RNG draws."""
    g=torch.Generator(device='cpu').manual_seed(seed0+seed); b=1/math.sqrt(WIDE_IN)
    w=torch.empty(WIDE_OUT,WIDE_IN).uniform_(-b,b,generator=g); bias=torch.empty(WIDE_OUT).uniform_(-b,b,generator=g)
    return w,bias

def install_wide(model,seed):
    """Function-preserving widening on the bare encoder: z0 + F.linear(cat(h2,incoming@h2,outgoing@h2), second_wide), h2=tanh(first_wide(cat(features,incoming@features,outgoing@features))); second_wide is zero at start. Installed BEFORE the neighbor-residual passes."""
    fw=torch.nn.utils.skip_init(torch.nn.Linear,WIDE_IN,WIDE_OUT); sw=torch.nn.utils.skip_init(torch.nn.Linear,3*WIDE_OUT,16,bias=False)   # skip_init: no global RNG draw
    w,b=wide_init(seed)
    with torch.no_grad(): fw.weight.copy_(w); fw.bias.copy_(b); sw.weight.zero_()
    model.add_module('first_wide',fw); model.add_module('second_wide',sw)
    original=model.encode
    def encode_wide(self,features,incoming,outgoing):
        z0=original(features,incoming,outgoing)
        x=torch.cat((features,incoming@features,outgoing@features),dim=-1)
        h2=self.first_wide(x).tanh(); H2=torch.cat((h2,incoming@h2,outgoing@h2),dim=-1)
        return z0+F.linear(H2,self.second_wide.weight)
    model.encode=types.MethodType(encode_wide,model)
    return model

def install_wide2(model,seed):
    """COMPARATOR ONLY: rebuilds the E0050 architecture (second local block) so that the sealed E0050 EMA states can be loaded and replayed. Never used for the E0051 candidate. Names first_wide2/second_wide2 are the E0050 checkpoint keys."""
    return _install_wide2_impl(model,seed)

def _install_wide2_impl(model,seed):
    """Second function-preserving widening block, installed on top of install_wide's encode: base output = z0 + F.linear(H2,second_wide) + F.linear(H3,second_wide2), h3=tanh(first_wide2(x)), H3=cat(h3,incoming@h3,outgoing@h3); second_wide2 (bias-free 16x144) is zero at start; first_wide2 nn.Linear(15,48) from its own generator seeded 20261206+seed (weight then bias), built with skip_init so the global RNG is untouched."""
    fw=torch.nn.utils.skip_init(torch.nn.Linear,WIDE_IN,WIDE_OUT); sw=torch.nn.utils.skip_init(torch.nn.Linear,3*WIDE_OUT,16,bias=False)
    w,b=wide_init(seed,WIDE2_SEED0)
    with torch.no_grad(): fw.weight.copy_(w); fw.bias.copy_(b); sw.weight.zero_()
    model.add_module('first_wide2',fw); model.add_module('second_wide2',sw)
    original=model.encode
    def encode_wide2(self,features,incoming,outgoing):
        z=original(features,incoming,outgoing)
        x=torch.cat((features,incoming@features,outgoing@features),dim=-1)
        h3=self.first_wide2(x).tanh(); H3=torch.cat((h3,incoming@h3,outgoing@h3),dim=-1)
        return z+F.linear(H3,self.second_wide2.weight)
    model.encode=types.MethodType(encode_wide2,model)
    return model

def glob_init(seed,seed0=GLOB_SEED0):
    """Independent draw of the global block's first layer: nn.Linear(21,48) default law (uniform +-1/sqrt(21)), dedicated generator seeded 20261207+seed, weight then bias, no global RNG draws."""
    g=torch.Generator(device='cpu').manual_seed(seed0+seed); b=1/math.sqrt(GLOB_IN)
    w=torch.empty(GLOB_OUT,GLOB_IN).uniform_(-b,b,generator=g); bias=torch.empty(GLOB_OUT).uniform_(-b,b,generator=g)
    return w,bias

def closure(edges):
    """Transitive closure of a Boolean (B,64,64) strictly-upper-triangular cover: C[i,j] means i precedes j. Six boolean squarings cover every path length up to 64 >= 63."""
    r=edges.float()
    for _ in range(6): r=((r+r@r)>0).float()
    return r>0

def closure_reference(cover):
    """Independent Warshall closure used only by the closure gate."""
    R=cover.clone()
    for k in range(ATOMS): R|=R[:,:,k,None]&R[:,None,k,:]
    return R

def global_x(features,Cb):
    """x_g=cat(g,Pbar@g,Fbar@g), g=cat(five features,|past|/63,|future|/63); Cb Boolean closure (C[i,j]: i precedes j). |past|=C.sum over the first axis, |future|=C.sum over the second; Pbar=C^T row-normalised by max(1,row sum) (mean over the causal past), Fbar=C row-normalised likewise (mean over the causal future)."""
    C=Cb.float(); past=C.sum(-2)/63; future=C.sum(-1)/63
    g=torch.cat((features,past.unsqueeze(-1),future.unsqueeze(-1)),dim=-1)
    P=C.transpose(-1,-2); P=P/P.sum(-1,keepdim=True).clamp_min(1); Fm=C/C.sum(-1,keepdim=True).clamp_min(1)
    return torch.cat((g,P@g,Fm@g),dim=-1)

def global_inputs(features,outgoing):
    """The children matrix is edges/outdegree.clamp_min(1), nonzero exactly on cover edges, so the closure is a deterministic function of the encoder's own input; no target information is used."""
    with torch.no_grad(): Cb=closure(outgoing>0)
    return global_x(features,Cb)

def install_glob(model,seed):
    """Global causal-order block on the bare encoder: z + F.linear(cat(h,incoming@h,outgoing@h), second_glob), h=tanh(first_glob(x_g)); second_glob (bias-free 16x144) is zero at start; first_glob nn.Linear(21,48) from its own generator via skip_init (global RNG untouched). Installed on top of install_wide's encode, BEFORE the neighbor-residual passes."""
    fw=torch.nn.utils.skip_init(torch.nn.Linear,GLOB_IN,GLOB_OUT); sw=torch.nn.utils.skip_init(torch.nn.Linear,3*GLOB_OUT,16,bias=False)
    w,b=glob_init(seed)
    with torch.no_grad(): fw.weight.copy_(w); fw.bias.copy_(b); sw.weight.zero_()
    model.add_module('first_glob',fw); model.add_module('second_glob',sw)
    original=model.encode
    def encode_glob(self,features,incoming,outgoing):
        z=original(features,incoming,outgoing)
        xg=global_inputs(features,outgoing)
        hg=self.first_glob(xg).tanh(); Hg=torch.cat((hg,incoming@hg,outgoing@hg),dim=-1)
        return z+F.linear(Hg,self.second_glob.weight)
    model.encode=types.MethodType(encode_glob,model)
    return model

def branch_init(seed,d):
    """Independent draw of the pair-scorer branch's first layer: nn.Linear(d,32) default law (uniform +-1/sqrt(d)), dedicated generator seeded 20261208+seed, weight then bias, no global RNG draws."""
    g=torch.Generator(device='cpu').manual_seed(BRANCH_SEED0+seed); b=1/math.sqrt(d)
    w=torch.empty(BRANCH_HID,d).uniform_(-b,b,generator=g); bias=torch.empty(BRANCH_HID).uniform_(-b,b,generator=g)
    return w,bias

def install_branch(model,seed):
    """Parallel pair-scorer branch. x = the tensor the existing scorer MLP's first linear layer receives, cat(child,parent,child*parent) (width d read from model.mlp[0].in_features); b=F.linear(tanh(branch_in(x)),branch_out) with branch_out (1,32) bias-free and zero at start; b is added to the existing scorer's output (including its birth-gap term, which is unchanged), wherever pair_scores is called (training link_nll, validation, residual for the free rollout and F1 curve)."""
    d=model.mlp[0].in_features
    bi=torch.nn.utils.skip_init(torch.nn.Linear,d,BRANCH_HID); w,b=branch_init(seed,d)
    with torch.no_grad(): bi.weight.copy_(w); bi.bias.copy_(b)
    model.add_module('branch_in',bi); model.register_parameter('branch_out',torch.nn.Parameter(torch.zeros(1,BRANCH_HID)))
    original=model.pair_scores
    def pair_scores_branch(self,codes,batch,parent,child):
        base=original(codes,batch,parent,child)
        parent_code,child_code=codes[batch,parent],codes[batch,child]
        x=torch.cat((child_code,parent_code,child_code*parent_code),dim=-1); assert x.shape[-1]==d
        return base+F.linear(self.branch_in(x).tanh(),self.branch_out).squeeze(-1)
    model.pair_scores=types.MethodType(pair_scores_branch,model)
    return model



def install_glob2(model,seed):
    """Second parallel global causal-order block, built exactly like install_glob with its own names and generator (seeded 20261214+seed, weight then bias, skip_init so the global RNG is untouched). Input: the same x_g=cat(g,Pbar@g,Fbar@g) that first_glob receives (width 21, asserted). Base output: z0 + F.linear(H2,second_wide) + F.linear(H_g,second_glob) + F.linear(H_g2,second_glob2), in that order; second_glob2 (bias-free 16x144) is zero at start so the start function is bitwise E0058's. Installed on the bare encoder after install_glob and BEFORE the neighbor-residual passes."""
    fw=torch.nn.utils.skip_init(torch.nn.Linear,GLOB_IN,GLOB_OUT); sw=torch.nn.utils.skip_init(torch.nn.Linear,3*GLOB_OUT,16,bias=False)
    w,b=glob_init(seed,GLOB2_SEED0)
    with torch.no_grad(): fw.weight.copy_(w); fw.bias.copy_(b); sw.weight.zero_()
    model.add_module('first_glob2',fw); model.add_module('second_glob2',sw)
    original=model.encode
    def encode_glob2(self,features,incoming,outgoing):
        z=original(features,incoming,outgoing)
        xg=global_inputs(features,outgoing); assert xg.shape[-1]==self.first_glob.in_features==self.first_glob2.in_features==GLOB_IN==21
        hg=self.first_glob2(xg).tanh(); Hg=torch.cat((hg,incoming@hg,outgoing@hg),dim=-1)
        return z+F.linear(Hg,self.second_glob2.weight)
    model.encode=types.MethodType(encode_glob2,model)
    return model

def branch2_init(seed,d):
    """Independent draw of the second pair-scorer branch's first layer: nn.Linear(d,32) default law (uniform +-1/sqrt(d)), dedicated generator seeded 20261213+seed, weight then bias, no global RNG draws."""
    g=torch.Generator(device='cpu').manual_seed(BRANCH2_SEED0+seed); b=1/math.sqrt(d)
    w=torch.empty(BRANCH_HID,d).uniform_(-b,b,generator=g); bias=torch.empty(BRANCH_HID).uniform_(-b,b,generator=g)
    return w,bias

def install_branch2(model,seed):
    """Second parallel pair-scorer branch, built exactly like install_branch with its own names and generator. s=(base+F.linear(tanh(branch_in(x)),branch_out))+F.linear(tanh(branch2_in(x)),branch2_out), in that order; base is the existing scorer (with its birth-gap term), the first branch is already installed in pair_scores; the added term is an exact zero at start, so the start function is bitwise E0058's."""
    d=model.mlp[0].in_features; assert d==48
    bi=torch.nn.utils.skip_init(torch.nn.Linear,d,BRANCH_HID); w,b=branch2_init(seed,d)
    with torch.no_grad(): bi.weight.copy_(w); bi.bias.copy_(b)
    model.add_module('branch2_in',bi); model.register_parameter('branch2_out',torch.nn.Parameter(torch.zeros(1,BRANCH_HID)))
    original=model.pair_scores
    def pair_scores_branch2(self,codes,batch,parent,child):
        base=original(codes,batch,parent,child)
        parent_code,child_code=codes[batch,parent],codes[batch,child]
        x=torch.cat((child_code,parent_code,child_code*parent_code),dim=-1); assert x.shape[-1]==d
        return base+F.linear(self.branch2_in(x).tanh(),self.branch2_out).squeeze(-1)
    model.pair_scores=types.MethodType(pair_scores_branch2,model)
    return model

def load_grid(path):
    """Archived per-graph threshold grid in the internal (99 cutoffs, 64 graphs) layout, oriented by shape: E0055's are (99,64), E0056-E0060's (64,99)."""
    g=np.load(path)
    if g.shape==(99,64): return g
    assert g.shape==(64,99),g.shape
    return np.ascontiguousarray(g.T)

def adam_factory(params): return torch.optim.Adam(params,lr=LR0,betas=(.9,.999),eps=1e-8,weight_decay=0)
def adam_factory_ctl(params): return torch.optim.Adam(params,lr=LR_CTL,betas=(.9,.999),eps=1e-8,weight_decay=0)   # E0055 rebuilt in memory (rate 0.001), equivalence gate only

def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p): return json.loads(Path(p).read_text())
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); return mod

class LRLog:
    """Records optimizer type, group count, rate and decay on every step (observation only)."""
    def __init__(self): self.lrs=[]; self.wds=[]; self.types=set(); self.groups=set(); self.handle=None
    def hook(self,optimizer,args,kwargs):
        self.types.add(type(optimizer)); self.groups.add(len(optimizer.param_groups)); self.lrs.append([g['lr'] for g in optimizer.param_groups]); self.wds.append([g['weight_decay'] for g in optimizer.param_groups])
    def __enter__(self): self.handle=_regpre(self.hook); return self
    def __exit__(self,*e): self.handle.remove()

class EMA:
    """Exponential moving average of trainable params; lazy update (applied before next use), no RNG."""
    def __init__(self,model,names): self.model=model; self.names=names; self.ema=None; self.pending=False; self.updates=0
    def params(self): d=dict(self.model.named_parameters()); return {n:d[n] for n in self.names}
    def start(self): self.ema={n:p.detach().clone() for n,p in self.params().items()}
    def sync(self):
        if self.pending:
            with torch.no_grad():
                for n,p in self.params().items(): self.ema[n].mul_(DECAY).add_(p.detach(),alpha=1-DECAY)
            self.pending=False; self.updates+=1
    def evaluate(self,fn):
        ps=self.params(); raw={n:p.detach().clone() for n,p in ps.items()}
        with torch.no_grad():
            for n,p in ps.items(): p.copy_(self.ema[n])
        try: return fn()
        finally:
            with torch.no_grad():
                for n,p in ps.items(): p.copy_(raw[n])
    def state(self):
        st={k:v.detach().clone() for k,v in self.model.state_dict().items()}
        for n,v in self.ema.items(): st[n]=v.clone()
        return st

def edge_lists(cover): return [sorted((int(u),int(v)) for u,v in g.nonzero().tolist()) for g in cover]
def dual_edges(edges): return sorted((ATOMS-1-v,ATOMS-1-u) for u,v in edges)
def fingerprint(edges):
    h=hashlib.sha256(f"{ATOMS}:".encode())
    for p,c in edges: h.update(f"{p},{c};".encode())
    return h.hexdigest()
def tensor_from_edges(lists):
    out=torch.zeros(len(lists),ATOMS,ATOMS,dtype=torch.bool)
    for i,e in enumerate(lists):
        for u,v in e: out[i,u,v]=True
    return out
def read_links(path):
    """Parse the generator's little-endian Int32 binary into sorted per-graph edge lists."""
    b=Path(path).read_bytes(); count,n,seed=struct.unpack_from('<iii',b,0); off=12; graphs=[]
    for _ in range(count):
        k,=struct.unpack_from('<i',b,off); off+=4; graphs.append(sorted(struct.iter_unpack('<ii',b[off:off+8*k]))); off+=8*k
    assert off==len(b) and n==ATOMS
    return count,n,seed,graphs

def crossfit(G,perm):
    A,B=perm[:32],perm[32:]
    ia=int(np.argmax(G[:,A].mean(axis=1))); ib=int(np.argmax(G[:,B].mean(axis=1)))
    cf=np.empty(64); cf[B]=G[ia,B]; cf[A]=G[ib,A]
    return cf,ia,ib
def loo(G):
    out=np.empty(64); sel=[]
    for i in range(64):
        keep=np.arange(64)!=i; k=int(np.argmax(G[:,keep].mean(axis=1))); out[i]=G[k,i]; sel.append(k)
    return out,sel

# ---------------- process pool for threshold grids ----------------
_POOL={}
def _grid_job(pc):
    torch.set_num_threads(1)
    with torch.no_grad():
        return pc,_POOL['metrics'](_POOL['rollout'](_POOL['model'],_POOL['res'],pc/100).unsqueeze(1),_POOL['target'])['f1'][:,0].double().numpy()
def grid_seq(S,model,res,target):
    Gm=np.empty((99,64))
    with torch.no_grad():
        for pc in range(1,100): Gm[pc-1]=S.metrics(S.rollout(model,res,pc/100).unsqueeze(1),target)['f1'][:,0].double().numpy()
    return Gm
def grid_pool(S,model,res,target,workers):
    _POOL.update(model=model,res=res,target=target,metrics=S.metrics,rollout=S.rollout)
    with multiprocessing.get_context('fork').Pool(workers) as p: rows=p.map(_grid_job,range(1,100),chunksize=1)
    Gm=np.empty((99,64))
    for pc,v in rows: Gm[pc-1]=v
    return Gm
def grid_stacked(S,model,res,target,device='cpu'):
    """All 99 thresholds as one stacked 6,336-row batch (benchmark only)."""
    th=torch.arange(1,100,dtype=torch.float32)/100
    resS=res.repeat(99,1,1); acc=th.repeat_interleave(64).view(-1,1,1).expand(-1,ATOMS,ATOMS).contiguous()
    m=model
    if device!='cpu': m=model.to(device); resS=resS.to(device); acc=acc.to(device)
    with torch.no_grad(): pred=S.rollout(m,resS,acc)
    pred=pred.cpu(); out=S.metrics(pred.unsqueeze(1),target.repeat(99,1,1))['f1'][:,0].double().numpy().reshape(99,64)
    if device!='cpu': model.to('cpu')
    return out

# ---------------- training loop over a pool (copies e0002.fit's update semantics) ----------------
def fit_pool(S,model,seed,N,total_updates,every,train_fn,val_fn,internal=None,source_state=None,log_every=120,optimizer_factory=None,before_step=None,boundary_check=None,after_step=None,at_end=None,resume=None,clip=None):
    e0002=S.e0002; trainable=e0002.HEAD+e0002.ENCODER
    model.requires_grad_(False); params=[]
    for name,value in model.named_parameters():
        if name.startswith(trainable): params.append(value.requires_grad_(True))
    assert optimizer_factory is not None   # no default rate in the training path
    assert clip is not None and clip in (S_CLIP,CLIP_CTL)   # no default clip in the training path: the candidate is 1,000, the in-memory E0058 control 10
    optimizer=optimizer_factory(params)
    order=torch.Generator(device='cpu').manual_seed(seed)
    assert N%e0002.BATCH==0 and total_updates%every==0
    per_pass=N//e0002.BATCH
    U0=resume['updates'] if resume else 0; L0=resume['looks_done'] if resume else 0   # updates and looks already done before a resumed segment
    trace=[None]*U0; sources=['M']*U0; rows=[]; clipnorms=[]; best=float('inf'); best_state=None; best_look=None
    egm=dict.fromkeys(e0002.ENCODER,0.0); started=time.perf_counter()
    def look(training):
        nonlocal best,best_state,best_look
        model.eval()
        with torch.no_grad(): value=val_fn(model,L0+len(rows)).mean().item()
        assert value<float('inf')
        if value<best: best=value; best_look=L0+len(rows); best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        rows.append((L0+len(rows),float(np.mean(training)) if training else '',value))
        if log_every and (L0+len(rows))%log_every==1: print(f"Seed {seed} look {L0+len(rows)-1} (update {len(trace)}): {value:.6f}",flush=True)
        if boundary_check is not None: boundary_check(L0+len(rows)-1,optimizer,params,model,trace,sources)
    pass_idx=0; perm=None; pos=0; seen=[]; training=[]
    if resume:
        optimizer.load_state_dict(resume['adam']); order.set_state(resume['order_state']); pass_idx=resume['pass_idx']; perm=resume['perm'].clone(); pos=resume['pos']; seen=list(resume['seen']); training=list(resume['training'])
    else: look([])
    try:
        while len(trace)<total_updates:
            if perm is None or pos>=per_pass: pass_idx+=1; perm=torch.randperm(N,generator=order); pos=0; seen=[]
            dual=pass_idx%2==0
            indices=perm[pos*e0002.BATCH:(pos+1)*e0002.BATCH]; pos+=1
            if True:
                model.train(); optimizer.zero_grad(set_to_none=True)
                loss=train_fn(model,indices,dual); loss.mean().backward()
                for name,parameter in model.named_parameters():
                    if name.startswith(e0002.ENCODER) and parameter.grad is not None:
                        block=name.split('.')[0]+'.'; egm[block]=max(egm[block],parameter.grad.abs().max().item())
                clipnorms.append(float(torch.nn.utils.clip_grad_norm_(params,clip,error_if_nonfinite=True)))
                if before_step is not None: before_step(optimizer,len(trace)+1)
                optimizer.step()
                if after_step is not None: after_step(len(trace)+1)
                trace.append(indices.tolist()); sources.append('M'); training.extend(loss.detach().tolist()); seen.extend(indices.tolist())
                if len(trace)%every==0: look(training); training=[]
                if pos==per_pass: assert sorted(seen)==list(range(N))  # every full pass visits each pool graph exactly once
    except BaseException as exc:   # numerical failure or any error inside the fit: preserve what exists, then re-raise (no retry here)
        if internal is not None:
            internal.mkdir(parents=True,exist_ok=True); finite=[bool(np.isfinite(x)) for x in clipnorms[-3:]]
            (internal/'fit_failure.json').write_text(json.dumps({'exception':repr(exc),'updates_completed':len(trace),'looks_completed':L0+len(rows),'last_pre_clip_norms':clipnorms[-5:],'last_pre_clip_norms_finite':finite,'last_look_values':[r[2] for r in rows[-5:]],'nonfinite_parameter_tensors':[n for n,v in model.state_dict().items() if v.is_floating_point() and not bool(torch.isfinite(v).all())],'pre_clip_grad_norms_all':clipnorms},indent=2)+'\n')
        raise
    if at_end is not None:
        if pos<per_pass: nxt=perm[pos*e0002.BATCH:(pos+1)*e0002.BATCH].tolist()
        else: g_=torch.Generator(device='cpu'); g_.set_state(order.get_state()); nxt=torch.randperm(N,generator=g_)[:e0002.BATCH].tolist()   # peek at the next pass without advancing the stream
        at_end(optimizer,params,model,{'order_state':order.get_state().clone(),'pass_idx':pass_idx,'perm':perm.clone(),'pos':pos,'seen':list(seen),'training':list(training),'updates':len(trace),'looks_done':L0+len(rows),'next_batch_indices':nxt})
    changes=None; enc_ok=None; frozen_mismatch=None
    if source_state is not None:
        state=model.state_dict()
        frozen_mismatch=[name for name,value in state.items() if not name.startswith(trainable) and not torch.equal(value,source_state[name])]   # recorded, not asserted, so the fit outputs are saved first
        changes={block:max((state[n]-source_state[n]).abs().max().item() for n in state if n.startswith(block)) for block in e0002.ENCODER if any(n.startswith(block) for n in state)}   # blocks absent from the model (the widening in the E0044 control) are skipped
        enc_ok=bool(all(v>0 for v in changes.values()) and all(v>0 for k,v in egm.items() if k in changes))   # recorded, not asserted, so the fit outputs are saved first
    if internal is not None:
        internal.mkdir(parents=True,exist_ok=True)
        torch.save({'model':best_state,'epoch':best_look,'validation_nll':best},internal/'checkpoint.pt')
        with (internal/'learning_curve.csv').open('w') as f:
            w=csv.writer(f); w.writerow(['look','mean_train_nll_during_updates','mean_validation_nll']); w.writerows(rows)
        (internal/'README.txt').write_text('fit_pool internal outputs: checkpoint.pt holds the RAW weights at the look with the lowest EMA development NLL (the value returned by the validation callback); learning_curve.csv has one row per look (every 192 updates): mean per-graph training loss during the updates of the look and the callback (EMA) development NLL. Not a raw-selected fit output.\n')
    return {'optimizer_steps':len(trace),'passes_started':pass_idx,'looks':len(rows),'ema_selected_internal_look':best_look,'ema_selected_internal_nll':best,'encoder_param_changes':changes,'encoder_changes_positive':enc_ok,'decoder_frozen_mismatch':frozen_mismatch,'looks_count_ok':L0+len(rows)==total_updates//every+1,'encoder_grad_max':egm,'clip_max_norm_used':clip,'seconds':time.perf_counter()-started,'pre_clip_grad_norms':clipnorms},trace,sources,rows

def setup(a):
    S=SimpleNamespace(); S.a=a
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True); S.out=out; S.root=root
    assert sha(HERE/RUNNER)==sha(out/'launch-records'/a.launch_label/'source-snapshots'/RUNNER); S.runner_sha=sha(HERE/RUNNER)  # this launch's snapshot equals the executed runner
    assert sha(HERE/'plan.md')==PLAN_SHA and sha(GEN_PATH)==GEN_SHA
    e19=HERE.parent/'E0019/run_experiment.py'; assert sha(e19)=='3df74f63e079b17e3e0043c18b47e1c69c17d6c16ee974a676f61f6fdc061ab5'
    ref=load(e19,'e0019_reference'); S.ref=ref
    e0004=ref.load_e0004(); e0003=e0004.load_e0003(); e0002=e0003.load_e0002(); S.e0004,S.e0003,S.e0002=e0004,e0003,e0002
    e0002.HEAD=tuple(e0002.HEAD)+('branch_in.','branch_out','branch2_in.','branch2_out'); e0002.ENCODER=e0002.ENCODER+('first_wide.','second_wide.','first_glob.','second_glob.','first_glob2.','second_glob2.')   # the widening's and both global blocks' tensors are encoder parameters: trainable, in the single Adam group, in the encoder-change and gradient-max bookkeeping
    S.digest,S.encode=e0003.digest,e0003.encode
    bases={}
    def reg(base,manifest,expected,eid):
        assert S.digest(manifest)==expected; m=read(manifest); assert m['experiment_id']==eid; bases[base]={x['path']:x for x in m['artifacts']}; return m
    def verify(path):
        path=Path(path)
        for base,files in bases.items():
            if path.is_relative_to(base):
                item=files[str(path.relative_to(base))]; assert path.stat().st_size==item['size_bytes'] and S.digest(path)==item['sha256'],path; return item['sha256']
        raise AssertionError(('no manifest covers',path))
    S.verify=verify
    S.r38=root/'E0038/attempt-01'; S.r33=root/'E0033/attempt-01'; S.r19=root/'E0019/attempt-01'; S.r23=root/'E0023/attempt-01'; S.r32={s:root/'E0032'/E32_ATT[s] for s in SEEDS}
    reg(S.r38,S.r38/'artifact-manifest.json',E38_MANIFEST,'E0038')
    reg(S.r33,S.r33/'artifact-manifest.json',E33_MANIFEST,'E0033')
    assert sha(S.r33/'launch-run_experiment.py')==E33_RUNNER
    verify(S.r33/'summary.json')
    e33_summary=read(S.r33/'summary.json')['seeds']
    S.e33={}
    for s in SEEDS:
        assert verify(S.r33/f'{s}/raw/checkpoint.pt')==E33_RAW_CK[s]
        for rel in (f'{s}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s}/fit/actual_update_trace.json',f'{s}/fit/batch_source_log.json',f'{s}/fit/ema_validation_curve.json',f'{s}/per_graph.json',f'{s}/fit/ema_selected_internal/learning_curve.csv'):
            verify(S.r33/rel)
        row=e33_summary[str(s)]['arms']['raw']
        assert row['checkpoint_epoch']==E33_RAW_EP[s] and row['threshold']==E33_RAW_REF[s][0] and abs(row['validation_free_f1']-E33_RAW_REF[s][1])<=1e-12
        S.e33[s]=row
    e38_summary=read(S.r38/'summary.json')['seeds']; verify(S.r38/'summary.json'); S.e38={}
    for s in SEEDS:
        assert verify(S.r38/f'{s}/raw/checkpoint.pt')==E38_RAW_CK[s]
        for rel in (f'{s}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s}/fit/actual_update_trace.json',f'{s}/fit/ema_validation_curve.json',f'{s}/fit/batch_source_log.json',f'{s}/per_graph.json'): verify(S.r38/rel)
        row=e38_summary[str(s)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(E38_RAW_REF[s][0],E38_RAW_EP[s]) and abs(row['validation_free_f1']-E38_RAW_REF[s][1])<=1e-12; S.e38[s]=row
    S.r42=root/'E0042/attempt-01'; reg(S.r42,S.r42/'artifact-manifest.json',E42_MANIFEST,'E0042'); verify(S.r42/'summary.json'); e42_summary=read(S.r42/'summary.json')['seeds']; S.e42={}; S.e42_ck_sha={}
    for s_ in SEEDS:
        S.e42_ck_sha[s_]=verify(S.r42/f'{s_}/raw/checkpoint.pt')
        for rel in (f'{s_}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/batch_source_log.json',f'{s_}/per_graph.json'): verify(S.r42/rel)
        row=e42_summary[str(s_)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(E42_RAW_CUT[s_],E42_RAW_EP[s_]); S.e42[s_]=row
    S.r44=root/'E0044/attempt-01'; reg(S.r44,S.r44/'artifact-manifest.json',E44_MANIFEST,'E0044'); verify(S.r44/'summary.json'); e44_summary=read(S.r44/'summary.json')['seeds']; S.e44={}
    for s_ in SEEDS:
        assert verify(S.r44/f'{s_}/raw/checkpoint.pt')==E44_RAW_CK[s_]
        for rel in (f'{s_}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/batch_source_log.json',f'{s_}/per_graph.json',f'{s_}/fit/free_f1_curve.json'): verify(S.r44/rel)
        row=e44_summary[str(s_)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(E44_RAW_REF[s_][0],E44_RAW_EP[s_]) and abs(row['validation_free_f1']-E44_RAW_REF[s_][1])<=1e-12; S.e44[s_]=row
    S.r47=root/'E0047/attempt-01'; reg(S.r47,S.r47/'artifact-manifest.json',E47_MANIFEST,'E0047'); verify(S.r47/'summary.json'); e47_summary=read(S.r47/'summary.json')['seeds']; S.e47={}; S.e47_ck_sha={}
    S.r48=root/'E0048/attempt-01'; reg(S.r48,S.r48/'artifact-manifest.json',E48_MANIFEST,'E0048'); verify(S.r48/'summary.json'); e48_summary=read(S.r48/'summary.json')['seeds']; S.e48={}; S.e48_ck_sha={}
    for s_ in SEEDS:
        S.e47_ck_sha[s_]=verify(S.r47/f'{s_}/raw/checkpoint.pt'); assert S.e47_ck_sha[s_]==E47_RAW_CK[s_]
        S.e48_ck_sha[s_]=verify(S.r48/f'{s_}/raw/checkpoint.pt'); assert S.e48_ck_sha[s_]==E48_RAW_CK[s_]
        for rel in (f'{s_}/raw/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/batch_source_log.json',f'{s_}/per_graph.json',f'{s_}/fit/free_f1_curve.json'):
            verify(S.r47/rel); verify(S.r48/rel)
        for nm_,sm_,REFX,EPX,store in (('E0047',e47_summary,E47_RAW_REF,E47_RAW_EP,S.e47),('E0048',e48_summary,E48_RAW_REF,E48_RAW_EP,S.e48)):
            row=sm_[str(s_)]['arms']['raw']; assert (row['threshold'],row['checkpoint_epoch'])==(REFX[s_][0],EPX[s_]) and abs(row['validation_free_f1']-REFX[s_][1])<=1e-12,(nm_,s_); store[s_]=row
    S.r50=root/'E0050/attempt-01'; reg(S.r50,S.r50/'artifact-manifest.json',E50_MANIFEST,'E0050'); verify(S.r50/'summary.json'); e50_summary=read(S.r50/'summary.json')['seeds']; S.e50ema={}; S.e48ema={}; S.e50_ck_sha={}; S.e48e_ck_sha={}
    for s_ in SEEDS:
        S.e48e_ck_sha[s_]=verify(S.r48/f'{s_}/ema/checkpoint.pt'); assert S.e48e_ck_sha[s_]==E48_EMA_CK[s_]
        S.e50_ck_sha[s_]=verify(S.r50/f'{s_}/ema/checkpoint.pt'); assert S.e50_ck_sha[s_]==E50_EMA_CK[s_]
        for rel in (f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/ema_selected_internal/learning_curve.csv'): verify(S.r48/rel)
        for rel in (f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy',f'{s_}/per_graph.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/actual_update_trace.json'): verify(S.r50/rel)
        row=e48_summary[str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(E48_EMA_REF[s_][0],E48_EMA_EP[s_]) and abs(row['validation_free_f1']-E48_EMA_REF[s_][1])<=1e-12,('E0048_ema',s_); S.e48ema[s_]=row
        row=e50_summary[str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(E50_EMA_REF[s_][0],E50_EMA_EP[s_]) and abs(row['validation_free_f1']-E50_EMA_REF[s_][1])<=1e-12,('E0050_ema',s_); S.e50ema[s_]=row
    assert abs(np.mean([E48_EMA_REF[s][1] for s in SEEDS])-0.9225319)<5e-8
    S.r51=root/'E0051/attempt-01'; reg(S.r51,S.r51/'artifact-manifest.json',E51_MANIFEST,'E0051'); verify(S.r51/'summary.json'); e51_summary=read(S.r51/'summary.json')['seeds']; S.e51={}; S.e51_ck_sha={}
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E51_RAW_CK,E51_RAW_EP,E51_RAW_REF),('ema',E51_EMA_CK,E51_EMA_EP,E51_EMA_REF)):
            S.e51_ck_sha[(s_,kd_)]=verify(S.r51/f'{s_}/{kd_}/checkpoint.pt'); assert S.e51_ck_sha[(s_,kd_)]==CK_[s_],('E0051 checkpoint',s_,kd_)
            verify(S.r51/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e51_summary[str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,('E0051',kd_,s_); S.e51[(s_,kd_)]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json'): verify(S.r51/rel)
    assert abs(np.mean([E51_EMA_REF[s][1] for s in SEEDS])-0.9312840)<5e-8
    S.r52=root/'E0052/attempt-01'; reg(S.r52,S.r52/'artifact-manifest.json',E52_MANIFEST,'E0052'); verify(S.r52/'summary.json'); e52_summary=read(S.r52/'summary.json')['seeds']; S.e52={}; S.e52_ck_sha={}
    for s_ in SEEDS:
        S.e52_ck_sha[s_]=verify(S.r52/f'{s_}/ema/checkpoint.pt'); assert S.e52_ck_sha[s_]==E52_EMA_CK[s_],('E0052 checkpoint',s_)
        verify(S.r52/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy')
        row=e52_summary[str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(E52_EMA_REF[s_][0],E52_EMA_EP[s_]) and abs(row['validation_free_f1']-E52_EMA_REF[s_][1])<=1e-12,('E0052',s_); S.e52[s_]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv'): verify(S.r52/rel)
    assert abs(np.mean([E52_EMA_REF[s][1] for s in SEEDS])-0.9343663)<1e-7
    S.r55=root/'E0055/attempt-01'; reg(S.r55,S.r55/'artifact-manifest.json',E55_MANIFEST,'E0055'); verify(S.r55/'summary.json'); e55_summary=read(S.r55/'summary.json')['seeds']; S.e55={}; S.e55_ck_sha={}
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E55_RAW_CK,E55_RAW_EP,E55_RAW_REF),('ema',E55_EMA_CK,E55_EMA_EP,E55_EMA_REF)):
            S.e55_ck_sha[(s_,kd_)]=verify(S.r55/f'{s_}/{kd_}/checkpoint.pt'); assert S.e55_ck_sha[(s_,kd_)]==CK_[s_],('E0055 checkpoint',s_,kd_)
            verify(S.r55/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e55_summary[str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,('E0055',kd_,s_); S.e55[(s_,kd_)]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json',f'{s_}/fit/wide_norm_trajectory.json'): verify(S.r55/rel)
    assert abs(np.mean([E55_EMA_REF[s][1] for s in SEEDS])-0.9448721)<1e-7 and abs(np.mean([E55_RAW_REF[s][1] for s in SEEDS])-0.9430187)<1e-7
    S.r53=root/'E0053/attempt-01'; reg(S.r53,S.r53/'artifact-manifest.json',E53_MANIFEST,'E0053'); verify(S.r53/'summary.json'); S.e53sum=read(S.r53/'summary.json')
    S.r56=root/'E0056/attempt-01'; reg(S.r56,S.r56/'artifact-manifest.json',E56_MANIFEST,'E0056'); S.r57=root/'E0057/attempt-01'; reg(S.r57,S.r57/'artifact-manifest.json',E57_MANIFEST,'E0057')
    for s_ in SEEDS: verify(S.r56/f'{s_}/fit/training_subset_nll.json'); verify(S.r57/f'{s_}/fit/training_subset_nll.json')
    S.r61=root/'E0061/attempt-01'; reg(S.r61,S.r61/'artifact-manifest.json',E61_MANIFEST,'E0061'); verify(S.r61/'summary.json'); S.r62=root/'E0062/attempt-01'; reg(S.r62,S.r62/'artifact-manifest.json',E62_MANIFEST,'E0062'); verify(S.r62/'summary.json'); S.r63=root/'E0063/attempt-01'; reg(S.r63,S.r63/'artifact-manifest.json',E63_MANIFEST,'E0063'); verify(S.r63/'summary.json')
    for s_ in SEEDS:
        for r_ in (S.r61,S.r62,S.r63):
            for rel in (f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/training_subset_nll.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/pre_clip_grad_norms.json'): verify(r_/rel)
        verify(S.r61/f'{s_}/fit/free_f1_curve_at_E0058_recorded_cutoffs.json')
    S.r58=root/'E0058/attempt-01'; reg(S.r58,S.r58/'artifact-manifest.json',E58_MANIFEST,'E0058'); verify(S.r58/'summary.json'); e58_all=read(S.r58/'summary.json'); assert e58_all['all_checks_passed'] is True and e58_all['experiment_id']=='E0058'; e58_summary=e58_all['seeds']; S.e58={}; S.e58_ck_sha={}; S.e58sum=e58_all
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E58_RAW_CK,E58_RAW_EP,E58_RAW_REF),('ema',E58_EMA_CK,E58_EMA_EP,E58_EMA_REF)):
            S.e58_ck_sha[(s_,kd_)]=verify(S.r58/f'{s_}/{kd_}/checkpoint.pt'); assert S.e58_ck_sha[(s_,kd_)]==CK_[s_],('E0058 checkpoint',s_,kd_)
            assert load_grid(S.r58/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r58/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e58_summary[str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,('E0058',kd_,s_); S.e58[(s_,kd_)]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json',f'{s_}/fit/wide_norm_trajectory.json',f'{s_}/fit/training_subset_nll.json',f'{s_}/fit/resumable_end_state.pt'): verify(S.r58/rel)
    assert abs(np.mean([E58_EMA_REF[s][1] for s in SEEDS])-0.9503455)<5e-8 and abs(np.mean([E58_RAW_REF[s][1] for s in SEEDS])-0.9465153)<5e-8
    assert sha(HERE.parent/'E0058/run_experiment.py')==E58_RUNNER_SHA; S.e58mod=load(HERE.parent/'E0058/run_experiment.py','e0058_reference')   # E0058's own sealed runner, the independent reference implementation for the start-identity gate and the in-memory control
    assert sha(HERE.parent/'E0055/run_experiment.py')==E55_RUNNER_SHA; S.e55mod=load(HERE.parent/'E0055/run_experiment.py','e0055_reference')   # E0055's own sealed runner, the independent reference implementation for the start-identity gate
    assert sha(HERE.parent/'E0052/run_experiment.py')==E52_RUNNER_SHA; S.e52mod=load(HERE.parent/'E0052/run_experiment.py','e0052_reference')   # E0052's own runner, used as the independent reference implementation for the start-identity gate
    reg(S.r19,S.r19/'artifact-manifest.json',E19_MANIFEST,'E0019'); reg(S.r23,S.r23/'artifact-manifest.json',E23_MANIFEST,'E0023')
    S.m32={}
    for s in SEEDS:
        if S.r32[s] not in bases: S.m32[s]=reg(S.r32[s],S.r32[s]/'artifact-manifest.json',E32_MANIFEST[s],'E0032'); assert S.m32[s]['attempt']==E32_ATT[s]
    for s in SEEDS:
        assert verify(S.r19/f'{s}/candidate/checkpoint.pt')==CK19[s]; assert verify(S.r23/f'{s}/candidate/checkpoint.pt')==CK23[s]
        assert verify(S.r32[s]/f'{s}/raw/checkpoint.pt')==E32_RAW_CK[s]; verify(S.r32[s]/f'{s}/ema/checkpoint.pt')
        for rel in ('per_graph.json','raw/grid_f1_per_graph_99_thresholds.npy','fit/actual_update_trace.json','fit/batch_source_log.json','fit/ema_validation_curve.json','fit/ema_selected_internal/learning_curve.csv'): verify(S.r32[s]/f'{s}/{rel}')
    verify(S.r23/'summary.json'); supp=read(S.r23/'summary.json')
    S.e32sum={}
    for s in SEEDS:
        verify(S.r32[s]/'summary.json'); d=read(S.r32[s]/'summary.json')['seeds'][str(s)]; S.e32sum[s]=d
        assert d['arms']['raw']['checkpoint_epoch']==E32_RAW_EP[s] and d['arms']['raw']['threshold']==E32_RAW_REF[s][0] and abs(d['arms']['raw']['validation_free_f1']-E32_RAW_REF[s][1])<=1e-12
        sc=supp['seeds'][str(s)]['arms']['candidate']; assert sc['checkpoint_epoch']==EP23[s] and sc['threshold']==REF23[s][0] and abs(sc['validation_free_f1']-REF23[s][1])<=1e-12
    S.e32_ema_ref={s:(S.e32sum[s]['arms']['ema']['threshold'],S.e32sum[s]['arms']['ema']['validation_free_f1'],S.e32sum[s]['arms']['ema']['checkpoint_epoch']) for s in SEEDS}
    b=root/'B0000/attempt-01'; bm=b/'artifact-manifest.json'; assert S.digest(bm)=='542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036'
    reg(b,bm,'542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036','B0000')
    S.results=b/'results'; cohort=read(S.results/'cohort.json'); verify(S.results/'cohort.json'); prov=read(S.results/'manifest.json'); verify(S.results/'manifest.json'); S.cohort=cohort
    hist=a.main_checkout/'analysis/atom_tables/autoencoder'; sys.path.insert(0,str(hist))
    from evaluate_decoding import metrics,pack,rollout
    from test_parent_scorer import NonlinearScorer,cache_likelihood,collate,link_nll,select_threshold
    from train import AtomAutoencoder,get_loader,initialize,prepare,verify_nll
    import yaml
    import QuantumGrav.models.autoregressive_decoder as decoder
    S.metrics,S.pack,S.rollout,S.cache_likelihood,S.collate,S.link_nll,S.select_threshold=metrics,pack,rollout,cache_likelihood,collate,link_nll,select_threshold
    S.AtomAutoencoder,S.get_loader,S.initialize,S.prepare,S.verify_nll,S.yaml=AtomAutoencoder,get_loader,initialize,prepare,verify_nll,yaml
    baseline=e0003.load_baseline(); S.baseline=baseline
    if SMOKE:
        _w=baseline.write
        def _smoke_write(path,contents):
            _w(path,({'non_evidential':True,**contents} if isinstance(contents,dict) else {'non_evidential':True,'rows':contents}))
        baseline.write=_smoke_write
        import test_parent_scorer as _tps; _tw=_tps.write_json
        def _smoke_tps_write(path,contents): _tw(path,({'non_evidential':True,**contents} if isinstance(contents,dict) else {'non_evidential':True,'rows':contents}))
        _tps.write_json=_smoke_tps_write
    assert baseline.SPLIT_SHA=='6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5'
    assert sha(AUDIT/'experiments/autoencoder-program/baseline/run.py')=='441ad04bfb6b9162b64876d52d3039d38bdbc703e5493f478f63fb914b614e2a'
    assert S.digest(Path(decoder.__file__))==baseline.DECODER_SHA=='6a7163ac8a67addab4b3be40f216f6402eb65a4dfb4fd8f7f0603b6be4f10abf'
    assert baseline.module_digests(a.main_checkout,Path('analysis'))==prov['historical_source_sha256']
    folds,co=baseline.read_pilot(AUDIT/'experiments/minkowski64-pilot'); assert co==cohort   # train and validation payloads only; the test fold is never read
    raw_train_cover,raw_dev_cover=folds['train'],folds['validation']; assert len(raw_train_cover)==NPILOT and len(raw_dev_cover)==64
    # ---------------- new training data ----------------
    dd=a.data_dir.resolve(strict=True); dm=dd/'artifact-manifest.json'; man=read(dm); S.data_manifest_sha=sha(dm); assert S.data_manifest_sha==DATA01_MANIFEST
    for x in man['artifacts']: assert (dd/x['path']).stat().st_size==x['size_bytes'] and sha(dd/x['path'])==x['sha256'],x
    assert man['generator_sha256']==GEN_SHA and man['count']==NNEW and man['base_seed']==100000
    count,n,seed0,new_edges=read_links(dd/'links.bin'); assert (count,n,seed0)==(NNEW,ATOMS,100000)
    d2=a.data_dir2.resolve(strict=True); dm2=d2/'artifact-manifest.json'; man2=read(dm2); S.data2_manifest_sha=sha(dm2); assert S.data2_manifest_sha==a.data2_manifest_sha
    for x in man2['artifacts']: assert (d2/x['path']).stat().st_size==x['size_bytes'] and sha(d2/x['path'])==x['sha256'],x
    assert S.data2_manifest_sha==DATA02_MANIFEST and man2['generator_sha256']==GEN_SHA and man2['count']==NNEW2 and man2['base_seed']==SEED02 and man2['atoms']==ATOMS
    count2,n2,seed2,new2_edges=read_links(d2/'links.bin'); assert (count2,n2,seed2)==(NNEW2,ATOMS,SEED02)
    tr_edges=edge_lists(raw_train_cover); dv_edges=edge_lists(raw_dev_cover)
    fp_tr=[fingerprint(e) for e in tr_edges]; fp_dv=[fingerprint(e) for e in dv_edges]; fp_new=[fingerprint(e) for e in new_edges]
    assert fp_tr==[r['ordered_cover_sha256'] for r in cohort['train']] and fp_dv==[r['ordered_cover_sha256'] for r in cohort['validation']]
    assert [g['ordered_cover_sha256'] for g in man['graphs']]==fp_new and [g['edge_count'] for g in man['graphs']]==[len(e) for e in new_edges] and [g['seed'] for g in man['graphs']]==[100000+k for k in range(1,NNEW+1)]
    fp_new2=[fingerprint(e) for e in new2_edges]
    assert [g['ordered_cover_sha256'] for g in man2['graphs']]==fp_new2 and [g['edge_count'] for g in man2['graphs']]==[len(e) for e in new2_edges] and [g['seed'] for g in man2['graphs']]==[SEED02+k for k in range(1,NNEW2+1)]
    new_cover=tensor_from_edges(new_edges); assert bool(baseline.valid_cover(new_cover).all())
    new2_cover=tensor_from_edges(new2_edges); assert bool(baseline.valid_cover(new2_cover).all()); S.new2_cover=new2_cover
    pool_edges=tr_edges+new_edges+new2_edges; fp_pool=fp_tr+fp_new+fp_new2
    pool_cover=torch.cat([raw_train_cover,new_cover,new2_cover]); assert pool_cover.shape==(NPOOL,ATOMS,ATOMS)
    du_edges=[dual_edges(e) for e in pool_edges]; du_cover=tensor_from_edges(du_edges); fp_du=[fingerprint(e) for e in du_edges]
    c1={'edge_counts_unchanged':all(len(x)==len(y) for x,y in zip(pool_edges,du_edges)),'every_source_below_destination':all(u<v for e in du_edges for u,v in e) and all(u<v for e in pool_edges for u,v in e),
        'all_valid_ordered_cover_reductions':bool(baseline.valid_cover(du_cover).all()),'edge_lists_have_no_duplicates':all(len(set(e))==len(e) for e in du_edges),
        'tensor_flip_agrees_with_edge_level_dual':bool(torch.equal(du_cover,pool_cover.flip(-1).flip(-2).transpose(-1,-2))),'dual_graph_count':len(du_edges)}
    c2={'double_dual_edge_lists_equal_original':all(dual_edges(d)==e for d,e in zip(du_edges,pool_edges)),'double_dual_tensor_equal_original':bool(torch.equal(tensor_from_edges([dual_edges(d) for d in du_edges]),pool_cover))}
    set_pool=set(fp_pool); set_dv=set(fp_dv); selfdual=[i for i in range(NPOOL) if fp_du[i]==fp_pool[i]]
    c3={'self_dual_pool_count':len(selfdual),'self_dual_new_count':sum(1 for i in selfdual if i>=NPILOT),'self_dual_train_extra_02_count':sum(1 for i in selfdual if i>=NPOOL33),'self_dual_pilot_count':sum(1 for i in selfdual if i<NPILOT),'self_dual_pool_indices':selfdual,
        'dual_equals_other_pool_fingerprint_count':sum(1 for i in range(NPOOL) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool),'dual_equals_development_fingerprint_count':sum(1 for f in fp_du if f in set_dv),
        'duplicate_pool_fingerprints':NPOOL-len(set_pool),'duplicate_dual_fingerprints':NPOOL-len(set(fp_du)),'pool_development_overlap':len(set_pool&set_dv)}
    dual_ok=all(v for k,v in {**c1,**c2}.items() if isinstance(v,bool)) and all(c3[k]==0 for k in ('dual_equals_other_pool_fingerprint_count','dual_equals_development_fingerprint_count','duplicate_pool_fingerprints','duplicate_dual_fingerprints','pool_development_overlap'))
    S.dual_checks={'labelling':{'generator_sha256':GEN_SHA,'generator_asserts_time_order_on_every_cover':'@assert atoms[source][1] < atoms[destination][1]' in GEN_PATH.read_text(),'all_pool_covers_have_source_below_destination':bool(all((g.triu(diagonal=1)==g).all() for g in (pool_cover,raw_dev_cover)))},
                   'check1_valid_duals':c1,'check2_double_dual':c2,'check3_no_collisions':c3,'data_manifest_sha256':S.data_manifest_sha,'all_passed':dual_ok}
    S.dual_ok=dual_ok and S.dual_checks['labelling']['generator_asserts_time_order_on_every_cover'] and S.dual_checks['labelling']['all_pool_covers_have_source_below_destination']
    S.selfdual_count=len(selfdual)
    S.pool_cover,S.du_cover,S.raw_train_cover,S.raw_dev_cover=pool_cover,du_cover,raw_train_cover,raw_dev_cover
    if not S.dual_ok:
        baseline.write(out/'dual_checks_FAILED.json',S.dual_checks); raise SystemExit('DUAL CHECKS FAILED')
    S.dev=prepare(raw_dev_cover); S.train=prepare(pool_cover); S.train_d=prepare(du_cover); S.target=S.dev[-2]
    t384=prepare(raw_train_cover); assert all(torch.equal(x[:NPILOT],y) for x,y in zip(S.train,t384))
    t3072=prepare(pool_cover[:NPOOL33]); S.dual_checks['prepare_first_3072_rows_equal_E0033_style_preparation']=all(torch.equal(x[:NPOOL33],y) for x,y in zip(S.train,t3072))   # pool rows 0..383 equal the 384-graph preparation exactly
    assert torch.equal(S.train_d[3],du_cover) and all(x.data_ptr()!=y.data_ptr() for x,y in zip(S.train,S.train_d))
    S.ordered,S.omitted=e0003.omitted_pairs(*S.train[-2:]); assert int(S.omitted.sum())>0
    S.ordered_d,S.omitted_d=e0003.omitted_pairs(*S.train_d[-2:]); assert int(S.omitted_d.sum())>0
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    assert (e0002.EPOCHS,e0002.BATCH,e0002.LEARNING_RATE)==(60,32,.001) and e0002.CLIP==CLIP_CTL==10 and e0002.ENCODER==('first.','second.','first_wide.','second_wide.','first_glob.','second_glob.','first_glob2.','second_glob2.')
    S.trainable=e0002.HEAD+e0002.ENCODER; S.candidate_type=e0004.birth_gap_scorer(NonlinearScorer)
    donor=torch.arange(64).roll(1); S.donor=donor; S.altered=S.target[donor]; assert not torch.equal(S.target,S.altered)
    return S

def sub_view(v,n):
    t=lambda x: tuple(p[:n] for p in x)
    return SimpleNamespace(N=n,train=t(v.train),train_d=t(v.train_d),cache=v.cache[:n],cache_d=v.cache_d[:n],neg=v.neg[:n],neg_d=v.neg_d[:n])

def seed_ctx(S,seed,caches):
    """Per-seed models, replay of locked references, frozen-tensor checks, epoch-zero diagnostics; optionally the training caches over the whole pool."""
    C=SimpleNamespace(seed=seed); e0003=S.e0003; encode=S.encode; trainable=S.trainable; dev=S.dev; target=S.target; baseline=S.baseline
    config=S.results/str(seed)/'decoder.yaml'; S.verify(config); parsed=S.yaml.load(config.read_text(),Loader=S.get_loader())['decoder']
    torch.manual_seed(seed); base,latent,_=S.initialize(parsed,seed,baseline.ATOMS)
    def create(): return S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False))))
    def create3(): return install_third_local(create())   # E0044's model
    def createW(): return install_third_local(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(install_wide(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False)),seed))))   # widening on the bare encoder, then the three neighbor-residual passes
    def createG(): return install_third_local(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(install_glob(install_wide(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False)),seed),seed))))   # E0048's widening, then the global block, both on the bare encoder, then the three neighbor-residual passes
    def createE50(): return install_third_local(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(install_wide2(install_wide(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False)),seed),seed))))   # COMPARATOR ONLY: the E0050 architecture
    def createB55(): return install_branch(createG(),seed)   # E0055's model (local third pass), the control
    def createGG(): return install_third_local(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(install_glob(install_wide(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False)),seed),seed))))   # E0051's widening and global block, then the three passes with the cover-neighbor third pass (E0055's)
    def createB58(): return install_branch(createGG(),seed)   # E0058's model (E0055's model; rate differs only in the optimizer): the E0065 control
    def createGG2(): return install_third_local(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(install_glob2(install_glob(install_wide(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False)),seed),seed),seed))))   # E0051's widening and global block, then the SECOND global block, all on the bare encoder, then the three passes
    def createB(): return install_branch2(install_branch(createGG2(),seed),seed)   # E0065 candidate: E0058's model plus the second global block and the second pair-scorer branch
    C.createB55=createB55; C.createB58=createB58; C.createB=createB; C.create=create; C.create3=create3; C.createW=createW; C.createG=createG; C.createE50=createE50
    reference=create(); ck19=torch.load(S.r19/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); reference.load_state_dict(ck19['model'],strict=True); reference.eval(); C.reference=reference
    frozen_ref={k:v.detach().clone() for k,v in reference.state_dict().items() if not k.startswith(trainable)}; assert frozen_ref
    D_IN=reference.mlp[0].in_features   # width of the tensor the scorer MLP first linear layer receives (read from the code)
    def frozen_equal(st,label_):
        nt={k:v for k,v in st.items() if not k.startswith(trainable+('first_wide2.','second_wide2.'))}   # the comparator-only E0050 keys are excluded; the decoder and every other frozen tensor must equal E0019's
        assert set(nt)==set(frozen_ref),label_; assert all(torch.equal(nt[k],frozen_ref[k]) for k in frozen_ref),label_; return len(frozen_ref)
    C.frozen_equal=frozen_equal; frozen_log={}; C.frozen_log=frozen_log
    ck20=torch.load(S.r23/f'{seed}/candidate/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck20['epoch']==EP23[seed]; C.ck20=ck20
    control=create(); control.load_state_dict({k:v.clone() for k,v in ck20['model'].items()},strict=True); control.eval()
    r32=S.r32[seed]
    ck32r=torch.load(r32/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck32r['epoch']==E32_RAW_EP[seed]
    ck32e=torch.load(r32/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck32e['epoch']==S.e32_ema_ref[seed][2]
    ctl32r=create(); ctl32r.load_state_dict({k:v.clone() for k,v in ck32r['model'].items()},strict=True); ctl32r.eval()
    ctl32e=create(); ctl32e.load_state_dict({k:v.clone() for k,v in ck32e['model'].items()},strict=True); ctl32e.eval()
    C.ctl32r,C.ctl32e,C.ck32r,C.ck32e=ctl32r,ctl32e,ck32r,ck32e
    ck33r=torch.load(S.r33/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck33r['epoch']==E33_RAW_EP[seed] and sha(S.r33/f'{seed}/raw/checkpoint.pt')==E33_RAW_CK[seed]
    ctl33r=create(); ctl33r.load_state_dict({k:v.clone() for k,v in ck33r['model'].items()},strict=True); ctl33r.eval()
    C.ctl33r,C.ck33r=ctl33r,ck33r
    ck38r=torch.load(S.r38/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck38r['epoch']==E38_RAW_EP[seed] and sha(S.r38/f'{seed}/raw/checkpoint.pt')==E38_RAW_CK[seed]
    ctl38r=create(); ctl38r.load_state_dict({k:v.clone() for k,v in ck38r['model'].items()},strict=True); ctl38r.eval()
    C.ctl38r,C.ck38r=ctl38r,ck38r
    ck42r=torch.load(S.r42/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck42r['epoch']==E42_RAW_EP[seed] and sha(S.r42/f'{seed}/raw/checkpoint.pt')==S.e42_ck_sha[seed]
    ctl42r=install_third_local(create()); ctl42r.load_state_dict({k:v.clone() for k,v in ck42r['model'].items()},strict=True); ctl42r.eval()
    C.ctl42r,C.ck42r=ctl42r,ck42r
    ck44r=torch.load(S.r44/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck44r['epoch']==E44_RAW_EP[seed] and sha(S.r44/f'{seed}/raw/checkpoint.pt')==E44_RAW_CK[seed]
    ctl44r=install_third_local(create()); ctl44r.load_state_dict({k:v.clone() for k,v in ck44r['model'].items()},strict=True); ctl44r.eval()
    C.ctl44r,C.ck44r=ctl44r,ck44r
    ck47r=torch.load(S.r47/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck47r['epoch']==E47_RAW_EP[seed] and sha(S.r47/f'{seed}/raw/checkpoint.pt')==E47_RAW_CK[seed]
    ctl47r=createW(); ctl47r.load_state_dict({k:v.clone() for k,v in ck47r['model'].items()},strict=True); ctl47r.eval()
    C.ctl47r,C.ck47r=ctl47r,ck47r
    ck48r=torch.load(S.r48/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck48r['epoch']==E48_RAW_EP[seed] and sha(S.r48/f'{seed}/raw/checkpoint.pt')==E48_RAW_CK[seed]
    ctl48r=createW(); ctl48r.load_state_dict({k:v.clone() for k,v in ck48r['model'].items()},strict=True); ctl48r.eval()
    C.ctl48r,C.ck48r=ctl48r,ck48r
    ck48e=torch.load(S.r48/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck48e['epoch']==E48_EMA_EP[seed] and sha(S.r48/f'{seed}/ema/checkpoint.pt')==E48_EMA_CK[seed]
    ctl48e=createW(); ctl48e.load_state_dict({k:v.clone() for k,v in ck48e['model'].items()},strict=True); ctl48e.eval()
    C.ctl48e,C.ck48e=ctl48e,ck48e
    ck50e=torch.load(S.r50/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck50e['epoch']==E50_EMA_EP[seed] and sha(S.r50/f'{seed}/ema/checkpoint.pt')==E50_EMA_CK[seed]
    ctl50e=createE50(); ctl50e.load_state_dict({k:v.clone() for k,v in ck50e['model'].items()},strict=True); ctl50e.eval()
    C.ctl50e,C.ck50e=ctl50e,ck50e
    ck51r=torch.load(S.r51/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck51r['epoch']==E51_RAW_EP[seed] and sha(S.r51/f'{seed}/raw/checkpoint.pt')==E51_RAW_CK[seed]
    ctl51r=createG(); ctl51r.load_state_dict({k:v.clone() for k,v in ck51r['model'].items()},strict=True); ctl51r.eval()
    ck51e=torch.load(S.r51/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck51e['epoch']==E51_EMA_EP[seed] and sha(S.r51/f'{seed}/ema/checkpoint.pt')==E51_EMA_CK[seed]
    ctl51e=createG(); ctl51e.load_state_dict({k:v.clone() for k,v in ck51e['model'].items()},strict=True); ctl51e.eval()
    C.ctl51r,C.ck51r,C.ctl51e,C.ck51e=ctl51r,ck51r,ctl51e,ck51e
    ck52e=torch.load(S.r52/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck52e['epoch']==E52_EMA_EP[seed] and sha(S.r52/f'{seed}/ema/checkpoint.pt')==E52_EMA_CK[seed]
    ctl52e=createB55(); ctl52e.load_state_dict({k:v.clone() for k,v in ck52e['model'].items()},strict=True); ctl52e.eval()
    C.ctl52e,C.ck52e=ctl52e,ck52e
    ck55r=torch.load(S.r55/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck55r['epoch']==E55_RAW_EP[seed] and sha(S.r55/f'{seed}/raw/checkpoint.pt')==E55_RAW_CK[seed]
    ctl55r=createB55(); ctl55r.load_state_dict({k:v.clone() for k,v in ck55r['model'].items()},strict=True); ctl55r.eval()
    ck55e=torch.load(S.r55/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck55e['epoch']==E55_EMA_EP[seed] and sha(S.r55/f'{seed}/ema/checkpoint.pt')==E55_EMA_CK[seed]
    ctl55e=createB55(); ctl55e.load_state_dict({k:v.clone() for k,v in ck55e['model'].items()},strict=True); ctl55e.eval()
    C.ctl55r,C.ck55r,C.ctl55e,C.ck55e=ctl55r,ck55r,ctl55e,ck55e
    ck58r=torch.load(S.r58/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck58r['epoch']==E58_RAW_EP[seed] and sha(S.r58/f'{seed}/raw/checkpoint.pt')==E58_RAW_CK[seed]
    ctl58r=createB58(); ctl58r.load_state_dict({k:v.clone() for k,v in ck58r['model'].items()},strict=True); ctl58r.eval()
    ck58e=torch.load(S.r58/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck58e['epoch']==E58_EMA_EP[seed] and sha(S.r58/f'{seed}/ema/checkpoint.pt')==E58_EMA_CK[seed]
    ctl58e=createB58(); ctl58e.load_state_dict({k:v.clone() for k,v in ck58e['model'].items()},strict=True); ctl58e.eval()
    C.ctl58r,C.ck58r,C.ctl58e,C.ck58e=ctl58r,ck58r,ctl58e,ck58e
    src2={k:v.detach().clone() for k,v in ck20['model'].items()}; src44=dict(src2); src44[THIRD]=torch.zeros(16,32); C.src44=src44; C.src2=src2
    wfw,wfb=wide_init(seed); src48=dict(src44); src48['first_wide.weight']=wfw; src48['first_wide.bias']=wfb; src48[WIDE_SECOND]=torch.zeros(16,3*WIDE_OUT); C.src48=src48; wgw,wgb=glob_init(seed); src=dict(src48); src['first_glob.weight']=wgw; src['first_glob.bias']=wgb; src[GLOB_SECOND]=torch.zeros(16,3*GLOB_OUT); C.src51=src
    bw,bb=branch_init(seed,D_IN); srcB=dict(src); srcB['branch_in.weight']=bw; srcB['branch_in.bias']=bb; srcB['branch_out']=torch.zeros(1,BRANCH_HID); C.srcB=srcB; src51=src; src=srcB
    gw2,gb2=glob_init(seed,GLOB2_SEED0); bw2,bb2=branch2_init(seed,D_IN); srcC=dict(srcB); srcC['first_glob2.weight']=gw2; srcC['first_glob2.bias']=gb2; srcC[GLOB2_SECOND]=torch.zeros(16,3*GLOB_OUT); srcC['branch2_in.weight']=bw2; srcC['branch2_in.bias']=bb2; srcC['branch2_out']=torch.zeros(1,BRANCH_HID); C.src=srcC; src=srcC   # src is now the E0065 start state (E0058's plus the second global block); src51 is E0051's
    def new_candidate():
        m=createB(); m.load_state_dict({k:v.clone() for k,v in srcC.items()},strict=True); m.eval(); return m
    def new_control51():
        m=createG(); m.load_state_dict({k:v.clone() for k,v in src51.items()},strict=True); m.eval(); return m   # E0051 rebuilt in memory
    def new_control():
        m=createB58(); m.load_state_dict({k:v.clone() for k,v in srcB.items()},strict=True); m.eval(); return m   # E0058 rebuilt in memory (its own start state)
    C.new_candidate=new_candidate; C.new_control=new_control; C.new_control51=new_control51
    # global RNG state after model construction equals E0051's (the widening, global and branch blocks draw only from their own generators); fresh blocks equal the independent draws before any state load
    rng0=torch.get_rng_state(); m_a=createG(); rng_a=torch.get_rng_state(); torch.set_rng_state(rng0); fresh=createB(); rng_b=torch.get_rng_state(); torch.set_rng_state(rng0)   # global RNG state after construction equals E0051's (both blocks draw only from their own generators)
    e58=S.e58mod
    def createB58ref(): return e58.install_branch(e58.install_third_local(S.ref.install_second_neighbor_residual(S.ref.install_neighbor_residual(e58.install_glob(e58.install_wide(S.candidate_type(S.AtomAutoencoder(base,latent,48,birth_only=False)),seed),seed)))),seed)   # E0058's model built with E0058's own sealed installers
    ref55=createB58ref(); rng_55=torch.get_rng_state(); torch.set_rng_state(rng0)
    wide_flags={'global_rng_state_after_construction_equals_E0051':bool(torch.equal(rng_a,rng_b)),'fresh_first_wide_weight_equals_generator_draw':bool(torch.equal(fresh.first_wide.weight.detach(),wfw)),'fresh_first_wide_bias_equals_generator_draw':bool(torch.equal(fresh.first_wide.bias.detach(),wfb)),'fresh_second_wide_all_zero':not bool(fresh.second_wide.weight.any()),'first_wide_shape':list(fresh.first_wide.weight.shape),'second_wide_shape':list(fresh.second_wide.weight.shape),
        'fresh_first_glob_weight_equals_generator_draw':bool(torch.equal(fresh.first_glob.weight.detach(),wgw)),'fresh_first_glob_bias_equals_generator_draw':bool(torch.equal(fresh.first_glob.bias.detach(),wgb)),'fresh_second_glob_all_zero':not bool(fresh.second_glob.weight.any()),'first_glob_shape':list(fresh.first_glob.weight.shape),'second_glob_shape':list(fresh.second_glob.weight.shape),'second_glob_has_no_bias':fresh.second_glob.bias is None,'first_glob_generator_seed':GLOB_SEED0+seed,'first_glob_in_features_note':'nn.Linear(21,48): x_g=cat(g,Pbar@g,Fbar@g) with g the 7-wide cat(five features,|past|/63,|future|/63)'}
    _ps=inspect.getsource(S.candidate_type.pair_scores)
    wide_flags.update({'fresh_branch_in_weight_equals_generator_draw':bool(torch.equal(fresh.branch_in.weight.detach(),bw)),'fresh_branch_in_bias_equals_generator_draw':bool(torch.equal(fresh.branch_in.bias.detach(),bb)),'fresh_branch_out_all_zero':not bool(fresh.branch_out.any()),'branch_in_shape':list(fresh.branch_in.weight.shape),'branch_in_bias_shape':list(fresh.branch_in.bias.shape),'branch_out_shape':list(fresh.branch_out.shape),'branch_input_width_d':D_IN,'branch_generator_seed':BRANCH_SEED0+seed,'branch_new_value_count':int(fresh.branch_in.weight.numel()+fresh.branch_in.bias.numel()+fresh.branch_out.numel()),'branch_new_value_count_equals_32d_plus_64':int(fresh.branch_in.weight.numel()+fresh.branch_in.bias.numel()+fresh.branch_out.numel())==32*D_IN+64,'scorer_first_linear_input_is_child_parent_product_cat':('self.mlp[0](features)' in _ps and 'torch.cat((child_code, parent_code, child_code * parent_code)' in _ps),'scorer_birth_gap_added_to_first_layer_preactivation_not_to_its_input':('preactivation + gap' in _ps),'scorer_pair_scores_source_sha256':hashlib.sha256(_ps.encode()).hexdigest()})
    assert wide_flags['fresh_branch_in_weight_equals_generator_draw'] and wide_flags['fresh_branch_in_bias_equals_generator_draw'] and wide_flags['fresh_branch_out_all_zero'] and wide_flags['branch_in_shape']==[BRANCH_HID,D_IN] and wide_flags['branch_out_shape']==[1,BRANCH_HID] and wide_flags['branch_new_value_count_equals_32d_plus_64'] and wide_flags['scorer_first_linear_input_is_child_parent_product_cat'] and wide_flags['scorer_birth_gap_added_to_first_layer_preactivation_not_to_its_input'] and D_IN==48,wide_flags
    assert wide_flags['global_rng_state_after_construction_equals_E0051'] and wide_flags['fresh_first_wide_weight_equals_generator_draw'] and wide_flags['fresh_first_wide_bias_equals_generator_draw'] and wide_flags['fresh_second_wide_all_zero'] and wide_flags['fresh_first_glob_weight_equals_generator_draw'] and wide_flags['fresh_first_glob_bias_equals_generator_draw'] and wide_flags['fresh_second_glob_all_zero'] and wide_flags['second_glob_has_no_bias']
    wide_flags.update({'fresh_first_glob2_weight_equals_generator_draw':bool(torch.equal(fresh.first_glob2.weight.detach(),gw2)),'fresh_first_glob2_bias_equals_generator_draw':bool(torch.equal(fresh.first_glob2.bias.detach(),gb2)),'fresh_second_glob2_all_zero':not bool(fresh.second_glob2.weight.any()),'first_glob2_shape':list(fresh.first_glob2.weight.shape),'first_glob2_bias_shape':list(fresh.first_glob2.bias.shape),'second_glob2_shape':list(fresh.second_glob2.weight.shape),'second_glob2_has_no_bias':fresh.second_glob2.bias is None,'glob2_input_width':int(fresh.first_glob2.in_features),'glob_input_width':int(fresh.first_glob.in_features),'first_glob2_generator_seed':GLOB2_SEED0+seed,'glob2_new_value_count':int(fresh.first_glob2.weight.numel()+fresh.first_glob2.bias.numel()+fresh.second_glob2.weight.numel()),'first_glob2_draw_differs_from_first_glob_draw':not bool(torch.equal(gw2,wgw))})
    assert wide_flags['fresh_first_glob2_weight_equals_generator_draw'] and wide_flags['fresh_first_glob2_bias_equals_generator_draw'] and wide_flags['fresh_second_glob2_all_zero'] and wide_flags['first_glob2_shape']==[48,21] and wide_flags['first_glob2_bias_shape']==[48] and wide_flags['second_glob2_shape']==[16,144] and wide_flags['second_glob2_has_no_bias'] and wide_flags['glob2_input_width']==wide_flags['glob_input_width']==21 and wide_flags['glob2_new_value_count']==3360==21*48+48+16*144 and wide_flags['first_glob2_draw_differs_from_first_glob_draw'],wide_flags
    wide_flags.update({'fresh_branch2_in_weight_equals_generator_draw':bool(torch.equal(fresh.branch2_in.weight.detach(),bw2)),'fresh_branch2_in_bias_equals_generator_draw':bool(torch.equal(fresh.branch2_in.bias.detach(),bb2)),'fresh_branch2_out_all_zero':not bool(fresh.branch2_out.any()),'branch2_in_shape':list(fresh.branch2_in.weight.shape),'branch2_in_bias_shape':list(fresh.branch2_in.bias.shape),'branch2_out_shape':list(fresh.branch2_out.shape),'branch2_input_width_d':D_IN,'branch2_generator_seed':BRANCH2_SEED0+seed,'branch2_new_value_count':int(fresh.branch2_in.weight.numel()+fresh.branch2_in.bias.numel()+fresh.branch2_out.numel()),'branch2_in_equals_branch_in_draw':bool(torch.equal(bw2,bw)),'branch2_new_value_count_equals_32d_plus_64':int(fresh.branch2_in.weight.numel()+fresh.branch2_in.bias.numel()+fresh.branch2_out.numel())==32*D_IN+64})
    assert wide_flags['fresh_branch2_in_weight_equals_generator_draw'] and wide_flags['fresh_branch2_in_bias_equals_generator_draw'] and wide_flags['fresh_branch2_out_all_zero'] and wide_flags['branch2_in_shape']==[BRANCH_HID,48] and wide_flags['branch2_out_shape']==[1,BRANCH_HID] and wide_flags['branch2_new_value_count']==1600 and wide_flags['branch2_new_value_count_equals_32d_plus_64'] and not wide_flags['branch2_in_equals_branch_in_draw'],wide_flags
    assert not torch.equal(wfw,wgw) and wide_flags['first_glob_shape']==[48,21] and wide_flags['second_glob_shape']==[16,144]
    del m_a,fresh
    candidate=new_candidate(); start51=new_control51(); C.wide_flags=wide_flags
    r55c=read(S.r58/f'{seed}/fit/ema_validation_curve.json')   # E0058's archived curve (variable names ref55/r55c/s52 hold E0058 here)
    ref55.load_state_dict({k:v.clone() for k,v in srcB.items()},strict=True); ref55.eval()
    with torch.no_grad(): e_c=encode(candidate,dev); e_r=encode(ref55,dev); res_c=candidate.residual(e_c); res_r=ref55.residual(e_r)
    s52={'global_rng_state_after_construction_equals_E0058':bool(torch.equal(rng_b,rng_55)),
         'model_state_after_construction_equals_E0058_reference_bitwise':bool(set(ref55.state_dict())|{'first_glob2.weight','first_glob2.bias','second_glob2.weight','branch2_in.weight','branch2_in.bias','branch2_out'}==set(candidate.state_dict()) and len(ref55.state_dict())+6==len(candidate.state_dict()) and all(torch.equal(ref55.state_dict()[k],candidate.state_dict()[k]) for k in ref55.state_dict())),   # the 25 shared tensors (and the frozen decoder) bitwise
         'first_glob2_equals_own_generator_draw_and_second_glob2_zero':bool(torch.equal(candidate.first_glob2.weight.detach(),gw2) and torch.equal(candidate.first_glob2.bias.detach(),gb2) and not bool(candidate.second_glob2.weight.any())),
         'branch2_in_equals_own_generator_draw_and_branch2_out_zero':bool(torch.equal(candidate.branch2_in.weight.detach(),bw2) and torch.equal(candidate.branch2_in.bias.detach(),bb2) and not bool(candidate.branch2_out.any())),
         'model_state_sha256_equals_E0058_archived_raw_hash_look0':state_hash_shared(candidate.state_dict())==r55c['raw_state_sha256_by_epoch'][0],
         'dev_encoder_output_equals_E0058_reference_bitwise':bool(torch.equal(e_c,e_r)) and e_c.dtype==e_r.dtype,
         'dev_residual_matrix_equals_E0058_reference_bitwise':bool(torch.equal(res_c,res_r)) and res_c.dtype==res_r.dtype}
    wide_flags['start_identity_E0058']=s52
    assert set(candidate.state_dict())==set(src)
    flags_init=all(torch.equal(candidate.state_dict()[k],src[k]) for k in src); assert flags_init
    names51=[n for n,_ in start51.named_parameters() if n.startswith(S.trainable)]
    for label_,st in (('E0023_start',ck20['model']),('E0032_raw',ck32r['model']),('E0032_ema',ck32e['model']),('candidate_initial',candidate.state_dict())): frozen_log[label_]=frozen_equal(st,label_)
    devbatch=S.collate(S.cache_likelihood(reference,dev,encode(reference,dev),32),list(range(64))); C.devbatch=devbatch
    def validation(model,_joint=True): return S.link_nll(model,(encode(model,dev),*devbatch[1:]))
    def original_vec(model): return model.nll(model.residual(encode(model,dev)),target,dev[-1])
    C.validation,C.original_vec=validation,original_vec
    if caches:
        t=time.perf_counter(); tr,trd=S.train,S.train_d
        cache=S.cache_likelihood(reference,tr,encode(reference,tr),32); allcache=S.cache_likelihood(reference,(*tr[:-1],S.ordered),encode(reference,tr),32)
        cache_d=S.cache_likelihood(reference,trd,encode(reference,trd),32); allcache_d=S.cache_likelihood(reference,(*trd[:-1],S.ordered_d),encode(reference,trd),32)
        def negatives(allc,om):
            neg=[]
            for g,row in enumerate(allc):
                codes,parents,children,logits,targets=row; keep=om[g,parents,children]; assert not targets[keep].any(); neg.append((codes,parents[keep],children[keep],logits[keep],targets[keep]))
            return neg
        C.view=SimpleNamespace(N=NPOOL,train=tr,train_d=trd,cache=cache,cache_d=cache_d,neg=negatives(allcache,S.omitted),neg_d=negatives(allcache_d,S.omitted_d)); C.cache_seconds=time.perf_counter()-t
        # cache for the 384 pilot graphs equals the cache built over only those 384 (first 12 batches are identical): spot check of one graph
        assert all(torch.equal(x,y) for x,y in zip(C.view.cache[0],S.cache_likelihood(reference,tuple(p[:32] for p in tr),encode(reference,tuple(p[:32] for p in tr)),32)[0]))
    if caches:
        def sub_nll(model):
            """Descriptive training-subset NLL: the first 64 training-pool rows in row order and original orientation, same link_nll and same frozen-reference cache as development validation. Never used for selection."""
            sub=tuple(p[:SUB_ROWS] for p in S.train)
            with torch.no_grad(): return S.link_nll(model,(encode(model,sub),*S.collate(C.view.cache[:SUB_ROWS],list(range(SUB_ROWS)))[1:]))
        C.sub_nll=sub_nll
    C.rev=torch.zeros(NPOOL,dtype=torch.bool); C.flag_log=[]
    def train_batch(view,model,indices,dual_pass):
        """Mixed-orientation batch (inherited from E0036): row i is dual iff (pass is dual-pass) XOR (row in C.rev). E0037 always uses an empty C.rev, i.e. E0033's whole-pass orientation."""
        n=len(indices); mask=torch.full((n,),bool(dual_pass))^C.rev[indices]
        def pick(o,d): return torch.where(mask.view(-1,*([1]*(o.dim()-1))),d,o)
        orig=view.train[3][indices]; dual_cov=view.train_d[3][indices]; flipped=orig.flip(-1).flip(-2).transpose(-1,-2)
        assert torch.equal(dual_cov[mask],flipped[mask]) and torch.equal(pick(orig,dual_cov)[~mask],orig[~mask])
        parts=[pick(view.train[k][indices],view.train_d[k][indices]) for k in range(3)]
        codes=model.encode(*parts); assert codes.shape==(n,64,16) and codes.dtype==torch.float32 and codes.requires_grad
        ids=indices.tolist(); flags=mask.tolist(); C.flag_log.append(mask.numpy().copy())
        pos=S.link_nll(model,(codes,*S.collate([view.cache_d[i] if f else view.cache[i] for i,f in zip(ids,flags)],list(range(n)))[1:]))
        ns=S.collate([view.neg_d[i] if f else view.neg[i] for i,f in zip(ids,flags)],list(range(n))); assert not ns[-1].any()
        return pos+COEF*S.link_nll(model,(codes,*ns[1:]))
    C.train_batch=train_batch
    # --- preflight checks (epoch-zero diagnostics) ---
    codes20=encode(candidate,dev); assert codes20.shape==(64,64,16) and codes20.dtype==torch.float32
    v20=validation(candidate); torch.testing.assert_close(v20,original_vec(candidate),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v20.mean(),torch.tensor(ck20['validation_nll']),rtol=1.3e-6,atol=1e-5)
    s52['look0_raw_nll_equals_E0058_archived_exact']=bool(v20.mean().item()==r55c['raw_validation_nll_by_epoch'][0]); s52['look0_ema_nll_equals_E0058_archived_exact']=bool(v20.mean().item()==r55c['validation_nll_by_epoch'][0]); s52['validation_vector_look0_equals_E0058_reference_bitwise']=bool(torch.equal(validation(ref55),v20))
    s52['all']=all(v for k,v in s52.items()); wide_flags['start_identity_E0058_all']=s52['all']; assert s52['all'],s52
    v19=validation(reference); torch.testing.assert_close(v19,original_vec(reference),rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(v19.mean(),torch.tensor(ck19['validation_nll']),rtol=1.3e-6,atol=1e-5)
    names=[n for n,_ in candidate.named_parameters() if n.startswith(trainable)]; assert names; C.names=names; C.names_ctl=[n for n in names if not n.startswith(('first_glob2.','second_glob2.','branch2_'))]
    assert len(names51)==22 and set(names)==set(names51)|set(BRANCH_NAMES)|set(GLOB2_NAMES)|set(BRANCH2_NAMES) and len(names)==NPARAMS==31 and len(C.names_ctl)==25
    probe=EMA(candidate,names); probe.start(); before={k:v.clone() for k,v in candidate.state_dict().items()}
    cand0=probe.evaluate(lambda: validation(candidate)); flags={}
    flags['swap_restore']=all(torch.equal(candidate.state_dict()[k],before[k]) for k in before); flags['ema0_state']=all(torch.equal(probe.state()[k],src[k]) for k in src); assert flags['swap_restore'] and flags['ema0_state']
    flags['ema0_vec']=torch.equal(cand0,v20); assert flags['ema0_vec']; torch.testing.assert_close(cand0,original_vec(candidate),rtol=1.3e-6,atol=1e-5)
    probe.ema[names[0]].view(-1)[0].add_(.01); moved=probe.evaluate(lambda: validation(candidate)); assert not torch.equal(moved,v20); assert all(torch.equal(candidate.state_dict()[k],before[k]) for k in before)
    del probe
    # --- third-pass specific start-identity checks ---
    third_flags={}
    assert THIRD in names and candidate.second.neighbor_residual_third.shape==(16,32) and not candidate.second.neighbor_residual_third.any()
    with torch.no_grad(): e3=encode(candidate,dev); e2=encode(control,dev)
    third_flags['encoder_output_dev_bitwise_equal_two_pass']=bool(torch.equal(e3,e2)) and e3.dtype==e2.dtype; assert third_flags['encoder_output_dev_bitwise_equal_two_pass']
    # EMA-side perturbation of the new parameter changes the evaluated vector, and the swap restores exactly
    probe3=EMA(candidate,names); probe3.start(); probe3.ema[THIRD].view(-1)[0].add_(.05); moved3=probe3.evaluate(lambda: validation(candidate)); third_flags['ema_perturbed_third_changes_validation']=not torch.equal(moved3,v20); assert third_flags['ema_perturbed_third_changes_validation'] and all(torch.equal(candidate.state_dict()[k],before[k]) for k in before); del probe3
    # start-identity checks against E0051's rebuilt start
    with torch.no_grad(): e51s=encode(start51,dev); r_c=candidate.residual(e3); r_s=start51.residual(e51s)
    wide_flags['encoder_output_dev_bitwise_equal_E0051_start_after_three_passes']=bool(torch.equal(e3,e51s)) and e3.dtype==e51s.dtype; wide_flags['validation_vector_look0_bitwise_equal_E0051_start']=bool(torch.equal(validation(candidate),validation(start51))); wide_flags['dev_residual_matrix_bitwise_equal_E0051_start']=bool(torch.equal(r_c,r_s)) and r_c.dtype==r_s.dtype
    assert wide_flags['encoder_output_dev_bitwise_equal_E0051_start_after_three_passes'] and wide_flags['validation_vector_look0_bitwise_equal_E0051_start'] and wide_flags['dev_residual_matrix_bitwise_equal_E0051_start']
    # perturb-and-restore on every trainable parameter (including first_wide.weight, first_wide.bias, second_wide.weight): cached and uncached validation agree while perturbed; restore exact
    original={k:v.detach().clone() for k,v in candidate.state_dict().items()}; stale=cand0.clone(); stale_codes=encode(candidate,dev).detach().clone(); pert={}; pdict=dict(candidate.named_parameters())
    for nm in names:
        with torch.no_grad(): pdict[nm].view(-1)[0].add_(.01)
        pv=validation(candidate); pu=original_vec(candidate); torch.testing.assert_close(pv,pu,rtol=1.3e-6,atol=1e-5)
        changed=not torch.equal(pv,stale); cch=not torch.equal(encode(candidate,dev),stale_codes); expect=not nm.startswith(('first_wide.','first_glob.','first_glob2.','branch_in.','branch2_in.'))   # first_wide and first_glob are inert while second_wide and second_glob are zero
        assert changed==expect,(nm,changed,expect)
        if nm.startswith(('first.','second.')) or nm in ALLNEW and expect: assert cch,nm
        pert[nm]={'cached_vs_uncached_max_abs':(pv-pu).abs().max().item(),'validation_changes':changed,'codes_change':cch,'expected_validation_change':expect}
        candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items()),nm; pert[nm]['restored_exactly']=True
    with torch.no_grad(): pdict[WIDE_SECOND].view(-1)[0].add_(.01)
    vA=validation(candidate)
    with torch.no_grad(): pdict['first_wide.weight'].view(-1)[0].add_(.01)
    vB=validation(candidate); uB=original_vec(candidate); torch.testing.assert_close(vB,uB,rtol=1.3e-6,atol=1e-5); wide_flags['first_wide_active_once_second_wide_nonzero']=not torch.equal(vA,vB); assert wide_flags['first_wide_active_once_second_wide_nonzero']
    wide_flags['perturb_second_wide_and_first_wide_cached_vs_uncached_max_abs']=(vB-uB).abs().max().item()
    candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
    with torch.no_grad(): pdict[GLOB_SECOND].view(-1)[0].add_(.01)
    vA2=validation(candidate)
    with torch.no_grad(): pdict['first_glob.weight'].view(-1)[0].add_(.01)
    vB2=validation(candidate); uB2=original_vec(candidate); torch.testing.assert_close(vB2,uB2,rtol=1.3e-6,atol=1e-5); wide_flags['first_glob_active_once_second_glob_nonzero']=not torch.equal(vA2,vB2); assert wide_flags['first_glob_active_once_second_glob_nonzero']
    wide_flags['perturb_second_glob_and_first_glob_cached_vs_uncached_max_abs']=(vB2-uB2).abs().max().item()
    candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
    with torch.no_grad(): pdict['branch_out'].view(-1)[0].add_(.01)
    vA3=validation(candidate)
    with torch.no_grad(): pdict['branch_in.weight'].view(-1)[0].add_(.01)
    vB3=validation(candidate); uB3=original_vec(candidate); torch.testing.assert_close(vB3,uB3,rtol=1.3e-6,atol=1e-5); wide_flags['branch_in_active_once_branch_out_nonzero']=not torch.equal(vA3,vB3); assert wide_flags['branch_in_active_once_branch_out_nonzero']
    wide_flags['perturb_branch_out_and_branch_in_cached_vs_uncached_max_abs']=(vB3-uB3).abs().max().item()
    candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
    with torch.no_grad(): pdict[GLOB2_SECOND].view(-1)[0].add_(.01)
    vA4=validation(candidate)
    with torch.no_grad(): pdict['first_glob2.weight'].view(-1)[0].add_(.01)
    vB4=validation(candidate); uB4=original_vec(candidate); torch.testing.assert_close(vB4,uB4,rtol=1.3e-6,atol=1e-5); wide_flags['first_glob2_active_once_second_glob2_nonzero']=not torch.equal(vA4,vB4); assert wide_flags['first_glob2_active_once_second_glob2_nonzero']
    wide_flags['perturb_second_glob2_and_first_glob2_cached_vs_uncached_max_abs']=(vB4-uB4).abs().max().item()
    with torch.no_grad(): pdict['branch2_out'].view(-1)[0].add_(.01)
    vA5=validation(candidate)
    with torch.no_grad(): pdict['branch2_in.weight'].view(-1)[0].add_(.01)
    vB5=validation(candidate); uB5=original_vec(candidate); torch.testing.assert_close(vB5,uB5,rtol=1.3e-6,atol=1e-5); wide_flags['branch2_in_active_once_branch2_out_nonzero']=not torch.equal(vA5,vB5); assert wide_flags['branch2_in_active_once_branch2_out_nonzero']
    wide_flags['perturb_branch2_out_and_branch2_in_cached_vs_uncached_max_abs']=(vB5-uB5).abs().max().item()
    candidate.load_state_dict(original,strict=True); assert all(torch.equal(candidate.state_dict()[k],v) for k,v in original.items())
    wide_flags['perturb_all_parameters']=pert
    flags['perturbed_cached_vs_uncached_max_abs']=max(x['cached_vs_uncached_max_abs'] for x in pert.values()); flags['codes_differ']=pert['first.weight']['codes_change']; flags['val_differs']=pert['first.weight']['validation_changes']; flags['restored']=all(x['restored_exactly'] for x in pert.values())
    third_flags['third_perturbed_cached_vs_uncached_max_abs']=pert[THIRD]['cached_vs_uncached_max_abs']; third_flags['third_perturbed_codes_differ']=pert[THIRD]['codes_change']; third_flags['third_perturbed_val_differs']=pert[THIRD]['validation_changes']; third_flags['third_restored']=True
    replay={}
    for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0032_raw',ctl32r,E32_RAW_REF[seed]),('E0032_ema',ctl32e,S.e32_ema_ref[seed][:2]),('E0033_raw',ctl33r,E33_RAW_REF[seed]),('E0038_raw',ctl38r,(S.e38[seed]['threshold'],S.e38[seed]['validation_free_f1'])),('E0042_raw',ctl42r,(S.e42[seed]['threshold'],S.e42[seed]['validation_free_f1'])),('E0044_raw',ctl44r,(S.e44[seed]['threshold'],S.e44[seed]['validation_free_f1'])),('E0047_raw',ctl47r,E47_RAW_REF[seed]),('E0048_raw',ctl48r,E48_RAW_REF[seed]),('E0048_ema',ctl48e,E48_EMA_REF[seed]),('E0050_ema',ctl50e,E50_EMA_REF[seed]),('E0051_raw',ctl51r,E51_RAW_REF[seed]),('E0051_ema',ctl51e,E51_EMA_REF[seed]),('E0052_ema',ctl52e,E52_EMA_REF[seed]),('E0055_raw',ctl55r,E55_RAW_REF[seed]),('E0055_ema',ctl55e,E55_EMA_REF[seed]),('E0058_raw',ctl58r,E58_RAW_REF[seed]),('E0058_ema',ctl58e,E58_EMA_REF[seed])):
        with torch.no_grad(): pred=S.rollout(model,model.residual(encode(model,dev)),q)
        got=S.pack(S.metrics(pred.unsqueeze(1),target))['f1']; assert abs(got-f)<=1e-6,(name,got,f); replay[name]={'threshold':q,'f1':got,'locked_f1':f,'abs_error':abs(got-f)}
    with torch.no_grad(): p38=S.rollout(ctl38r,ctl38r.residual(encode(ctl38r,dev)),S.e38[seed]['threshold'])
    f38=S.metrics(p38.unsqueeze(1),target)['f1'][:,0].double().numpy(); r38rows=read(S.r38/f'{seed}/per_graph.json'); st38=np.array([r['raw']['matched']['f1'] for r in r38rows]); assert np.abs(f38-st38).max()<=1e-6
    replay['E0038_raw_per_graph_rows_max_abs_diff']=float(np.abs(f38-st38).max())
    with torch.no_grad(): p42=S.rollout(ctl42r,ctl42r.residual(encode(ctl42r,dev)),S.e42[seed]['threshold'])
    f42=S.metrics(p42.unsqueeze(1),target)['f1'][:,0].double().numpy(); r42rows=read(S.r42/f'{seed}/per_graph.json'); st42=np.array([r['raw']['matched']['f1'] for r in r42rows]); assert np.abs(f42-st42).max()<=1e-6
    replay['E0042_raw_per_graph_rows_max_abs_diff']=float(np.abs(f42-st42).max())
    with torch.no_grad(): p44=S.rollout(ctl44r,ctl44r.residual(encode(ctl44r,dev)),S.e44[seed]['threshold'])
    f44=S.metrics(p44.unsqueeze(1),target)['f1'][:,0].double().numpy(); r44rows=read(S.r44/f'{seed}/per_graph.json'); st44=np.array([r['raw']['matched']['f1'] for r in r44rows]); assert np.abs(f44-st44).max()<=1e-6
    replay['E0044_raw_per_graph_rows_max_abs_diff']=float(np.abs(f44-st44).max())
    for nm_,mdl_,rt_,thr_,kd_ in (('E0047',ctl47r,S.r47,E47_RAW_REF[seed][0],'raw'),('E0048',ctl48r,S.r48,E48_RAW_REF[seed][0],'raw'),('E0048_ema',ctl48e,S.r48,E48_EMA_REF[seed][0],'ema'),('E0050_ema',ctl50e,S.r50,E50_EMA_REF[seed][0],'ema'),('E0051',ctl51r,S.r51,E51_RAW_REF[seed][0],'raw'),('E0051_ema',ctl51e,S.r51,E51_EMA_REF[seed][0],'ema'),('E0052_ema',ctl52e,S.r52,E52_EMA_REF[seed][0],'ema'),('E0055_raw',ctl55r,S.r55,E55_RAW_REF[seed][0],'raw'),('E0055_ema',ctl55e,S.r55,E55_EMA_REF[seed][0],'ema'),('E0058',ctl58r,S.r58,E58_RAW_REF[seed][0],'raw'),('E0058_ema',ctl58e,S.r58,E58_EMA_REF[seed][0],'ema')):
        with torch.no_grad(): pp_=S.rollout(mdl_,mdl_.residual(encode(mdl_,dev)),thr_)
        ff_=S.metrics(pp_.unsqueeze(1),target)['f1'][:,0].double().numpy(); rr_=read(rt_/f'{seed}/per_graph.json'); ss_=np.array([r[kd_]['matched']['f1'] for r in rr_]); assert np.abs(ff_-ss_).max()<=1e-6
        replay[nm_+('_raw' if kd_=='raw' else '')+'_per_graph_rows_max_abs_diff']=float(np.abs(ff_-ss_).max())
    C.pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'E0032_raw_checkpoint_sha256':E32_RAW_CK[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),
           'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],
           'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'perturbed_cached_vs_uncached_validation_max_abs_error':flags['perturbed_cached_vs_uncached_max_abs'],'state_restored_exactly':flags['restored'],'third_pass_checks':third_flags,'widening_checks':wide_flags,'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,
           'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'E0032_ema_locked':{'threshold':S.e32_ema_ref[seed][0],'f1':S.e32_ema_ref[seed][1],'epoch':S.e32_ema_ref[seed][2]}}
    if caches: C.pre['cache_build_seconds']=C.cache_seconds
    return C

def run_fit(S,C,view,total_updates,rev,internal=None,log_every=0,optimizer_factory=None,track_updates=False,at_end=None,every=EVERY,curve_cut=None,control=False,boundary_check=None,resume=None,sub=False,curve_cut2=None):
    """control=True rebuilds E0058's model (its own start state, 25 tensors) in memory and runs the same loop. resume=a saved resumable end state: the segment continues from it (raw, EMA, Adam, stream generator and position). sub=True records the training-subset NLL at every SUB_EVERY-th look."""
    C.rev=rev; C.flag_log=[]; upd_hashes=[]
    cand=C.new_control() if control else C.new_candidate(); names=C.names_ctl if control else C.names
    if resume: cand.load_state_dict({k:v.clone() for k,v in resume['raw'].items()},strict=True)
    ema=EMA(cand,names)
    if resume: ema.ema={k:v.clone() for k,v in resume['ema'].items()}; ema.pending=bool(resume['ema_pending']); ema.updates=int(resume['ema_updates'])
    L0=resume['looks_done'] if resume else 0
    seed=C.seed; wide=hasattr(cand,'second_wide'); glob=hasattr(cand,'second_glob'); branch=hasattr(cand,'branch_out'); glob2=hasattr(cand,'second_glob2'); branch2=hasattr(cand,'branch2_out')
    st={'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'third_norm':[],'third_norm_ema':[],'wide_norm':[],'wide_norm_ema':[],'first_wide_norm':[],'first_wide_norm_ema':[],'glob_norm':[],'glob_norm_ema':[],'first_glob_norm':[],'first_glob_norm_ema':[],'raw_hash2':[],'third_grad_first':None,'third_norm_u24':None,'wide_grad_u1':None,'wide_grad_u2':None,'wide_norm_u24':None,'glob_grad_u1':None,'glob_grad_u2':None,'glob_norm_u24':None,'state_u1':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None,'f1_looks':[],'f1_raw':[],'f1_ema':[],'branch_out_norm':[],'branch_out_norm_ema':[],'branch_in_norm':[],'branch_in_norm_ema':[],'branch_grad_u1':None,'branch_grad_u2':None,'branch_out_norm_u24':None,'raw_hash_shared':[],'glob2_norm':[],'glob2_norm_ema':[],'first_glob2_norm':[],'first_glob2_norm_ema':[],'glob2_grad_u1':None,'glob2_grad_u2':None,'glob2_norm_u24':None,'branch2_out_norm':[],'branch2_out_norm_ema':[],'branch2_in_norm':[],'branch2_in_norm_ema':[],'branch2_grad_u1':None,'branch2_grad_u2':None,'branch2_out_norm_u24':None,'f1_raw2':[],'f1_ema2':[],'grad_u1_all':None,'sub_looks':[],'sub_raw':[],'sub_ema':[],'end_state':None,'t_val':0.0,'t_f1':0.0,'t_sub':0.0}
    scorer=C.createB().eval() if curve_cut is not None else None   # separate model copy: the descriptive F1 curve never touches the training model
    def f1_of(state,cut=None):
        cut=curve_cut if cut is None else cut; t0_=time.perf_counter(); scorer.load_state_dict(state,strict=True)
        with torch.no_grad(): pred=S.rollout(scorer,scorer.residual(S.encode(scorer,S.dev)),cut)
        r_=S.pack(S.metrics(pred.unsqueeze(1),S.target))['f1']; st['t_f1']+=time.perf_counter()-t0_; return r_
    def raw_hash(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(cand.state_dict().items()))).hexdigest()
    def raw_hash_shared(): return state_hash_shared(cand.state_dict())
    def raw_hash2(): return hashlib.sha256(b''.join(v.detach().contiguous().numpy().tobytes() for k,v in sorted(cand.state_dict().items()) if k!=THIRD)).hexdigest()
    def gstats(g): return {'finite':bool(torch.isfinite(g).all()),'nonzero':bool((g!=0).any()),'exactly_zero':bool((g==0).all()),'norm':float(g.norm()),'max_abs':float(g.abs().max())}
    def bstep(opt,n):
        if n==1: st['grad_u1_all']={k:p.grad.detach().clone() for k,p in cand.named_parameters() if k in names}   # post-clip, rate-independent
        if n==1:
            g=cand.second.neighbor_residual_third.grad; assert g is not None
            st['third_grad_first']={**gstats(g),'param_all_zero_before_step':not bool(cand.second.neighbor_residual_third.any())}
        if wide and n in (1,2):
            gs={'second_wide':cand.second_wide.weight.grad,'first_wide_weight':cand.first_wide.weight.grad,'first_wide_bias':cand.first_wide.bias.grad}; assert all(v is not None for v in gs.values())
            st['wide_grad_u%d'%n]={k:gstats(v) for k,v in gs.items()}   # grads here are after the shared clip (a positive scalar), so zero/nonzero status is unchanged
        if glob and n in (1,2):
            gs={'second_glob':cand.second_glob.weight.grad,'first_glob_weight':cand.first_glob.weight.grad,'first_glob_bias':cand.first_glob.bias.grad}; assert all(v is not None for v in gs.values())
            st['glob_grad_u%d'%n]={k:gstats(v) for k,v in gs.items()}
        if branch and n in (1,2):
            gs={'branch_out':cand.branch_out.grad,'branch_in_weight':cand.branch_in.weight.grad,'branch_in_bias':cand.branch_in.bias.grad}; assert all(v is not None for v in gs.values())
            st['branch_grad_u%d'%n]={k:gstats(v) for k,v in gs.items()}
        if glob2 and n in (1,2):
            gs={'second_glob2':cand.second_glob2.weight.grad,'first_glob2_weight':cand.first_glob2.weight.grad,'first_glob2_bias':cand.first_glob2.bias.grad}; assert all(v is not None for v in gs.values())
            st['glob2_grad_u%d'%n]={k:gstats(v) for k,v in gs.items()}
        if branch2 and n in (1,2):
            gs={'branch2_out':cand.branch2_out.grad,'branch2_in_weight':cand.branch2_in.weight.grad,'branch2_in_bias':cand.branch2_in.bias.grad}; assert all(v is not None for v in gs.values())
            st['branch2_grad_u%d'%n]={k:gstats(v) for k,v in gs.items()}
    def astep(n):
        if n==1: st['state_u1']={k:v.detach().clone() for k,v in cand.state_dict().items()}
        if n==24:
            st['third_norm_u24']=float(cand.second.neighbor_residual_third.norm())
            if wide: st['wide_norm_u24']=float(cand.second_wide.weight.norm())
            if glob: st['glob_norm_u24']=float(cand.second_glob.weight.norm())
            if branch: st['branch_out_norm_u24']=float(cand.branch_out.norm())
            if glob2: st['glob2_norm_u24']=float(cand.second_glob2.weight.norm())
            if branch2: st['branch2_out_norm_u24']=float(cand.branch2_out.norm())
        if track_updates: upd_hashes.append(raw_hash2())
    def train_ema(model,indices,dual):
        ema.sync(); loss=C.train_batch(view,model,indices,dual); ema.pending=True; return loss
    def val_ema(model,look):
        t0_=time.perf_counter(); r_=val_ema_inner(model,look); st['t_val']+=time.perf_counter()-t0_; return r_
    def val_ema_inner(model,look):
        if ema.ema is None: ema.start()
        ema.sync(); epoch=look; assert look==L0+len(st['curve'])
        st['raw_hash'].append(raw_hash()); st['raw_hash_shared'].append(raw_hash_shared()); st['raw_hash2'].append(raw_hash2()); st['third_norm'].append(float(model.second.neighbor_residual_third.norm()))
        if wide: st['wide_norm'].append(float(model.second_wide.weight.norm())); st['first_wide_norm'].append(float(torch.cat([model.first_wide.weight.flatten(),model.first_wide.bias]).norm()))
        if glob: st['glob_norm'].append(float(model.second_glob.weight.norm())); st['first_glob_norm'].append(float(torch.cat([model.first_glob.weight.flatten(),model.first_glob.bias]).norm()))
        if branch: st['branch_out_norm'].append(float(model.branch_out.norm())); st['branch_in_norm'].append(float(torch.cat([model.branch_in.weight.flatten(),model.branch_in.bias]).norm()))
        if glob2: st['glob2_norm'].append(float(model.second_glob2.weight.norm())); st['first_glob2_norm'].append(float(torch.cat([model.first_glob2.weight.flatten(),model.first_glob2.bias]).norm()))
        if branch2: st['branch2_out_norm'].append(float(model.branch2_out.norm())); st['branch2_in_norm'].append(float(torch.cat([model.branch2_in.weight.flatten(),model.branch2_in.bias]).norm()))
        rvec=C.validation(model); rv=rvec.mean().item(); st['rcurve'].append(rv)
        if rv<st['rbest']: st['rbest']=rv; st['rbest_epoch']=epoch; st['rbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        if epoch==0: st['epoch0_state']={k:v.detach().clone() for k,v in model.state_dict().items()}
        vec=ema.evaluate(lambda: C.validation(model)); value=vec.mean().item(); st['curve'].append(value); st['third_norm_ema'].append(float(ema.ema[THIRD].norm()))
        if wide: st['wide_norm_ema'].append(float(ema.ema[WIDE_SECOND].norm())); st['first_wide_norm_ema'].append(float(torch.cat([ema.ema['first_wide.weight'].flatten(),ema.ema['first_wide.bias']]).norm()))
        if glob: st['glob_norm_ema'].append(float(ema.ema[GLOB_SECOND].norm())); st['first_glob_norm_ema'].append(float(torch.cat([ema.ema['first_glob.weight'].flatten(),ema.ema['first_glob.bias']]).norm()))
        if branch: st['branch_out_norm_ema'].append(float(ema.ema['branch_out'].norm())); st['branch_in_norm_ema'].append(float(torch.cat([ema.ema['branch_in.weight'].flatten(),ema.ema['branch_in.bias']]).norm()))
        if glob2: st['glob2_norm_ema'].append(float(ema.ema[GLOB2_SECOND].norm())); st['first_glob2_norm_ema'].append(float(torch.cat([ema.ema['first_glob2.weight'].flatten(),ema.ema['first_glob2.bias']]).norm()))
        if branch2: st['branch2_out_norm_ema'].append(float(ema.ema['branch2_out'].norm())); st['branch2_in_norm_ema'].append(float(torch.cat([ema.ema['branch2_in.weight'].flatten(),ema.ema['branch2_in.bias']]).norm()))
        if value<st['best']: st['best']=value; st['best_epoch']=epoch; st['best_state']=ema.state()
        if sub and epoch%SUB_EVERY==0:
            t0_=time.perf_counter(); st['sub_looks'].append(epoch); st['sub_raw'].append(float(C.sub_nll(model).mean())); st['sub_ema'].append(float(ema.evaluate(lambda: C.sub_nll(model)).mean())); st['t_sub']+=time.perf_counter()-t0_
        if epoch==0: assert torch.equal(rvec,vec)
        if scorer is not None and epoch%CURVE_STEP==0:
            st['f1_looks'].append(epoch); st['f1_raw'].append(f1_of(model.state_dict())); st['f1_ema'].append(f1_of(ema.state()))
            if curve_cut2 is not None: st['f1_raw2'].append(f1_of(model.state_dict(),curve_cut2)); st['f1_ema2'].append(f1_of(ema.state(),curve_cut2))
        return vec
    lrlog=LRLog()
    def at_end_w(opt,params,model,loop):
        ema.sync()   # a no-op after a look boundary; otherwise applies the pending lazy update so the saved EMA is current
        st['end_state']={'raw':{k:v.detach().clone() for k,v in model.state_dict().items()},'ema':{k:v.detach().clone() for k,v in ema.ema.items()},'ema_pending':bool(ema.pending),'ema_updates':int(ema.updates),'adam':copy.deepcopy(opt.state_dict()),**loop,'global_rng_state':torch.get_rng_state().clone()}
        if at_end is not None: at_end(opt,params,model)
    with lrlog: result,trace,sources,rows=fit_pool(S,cand,seed,view.N,total_updates,every,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in cand.state_dict().items()},log_every=log_every,optimizer_factory=optimizer_factory,before_step=bstep,after_step=astep,at_end=at_end_w,boundary_check=boundary_check,resume=resume,clip=(CLIP_CTL if control else S_CLIP))
    flags=np.stack(C.flag_log); flags_shape_ok=flags.shape==(total_updates-(resume['updates'] if resume else 0),BATCH)
    return SimpleNamespace(flags_shape_ok=flags_shape_ok,cand=cand,ema=ema,st=st,lrlog=lrlog,result=result,trace=trace,sources=sources,rows=rows,flags=flags,update_hashes=upd_hashes)

def e32_refs(S,seed):
    r=S.r32[seed]/str(seed); cv=read(r/'fit/ema_validation_curve.json')
    return {'trace':read(r/'fit/actual_update_trace.json')['batches'],'sources':read(r/'fit/batch_source_log.json')['sources_by_update'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'cv':cv}

def e33_ref(S,seed):
    base=S.r33/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch']}
    assert len(ref['trace'])==TOTAL_UPDATES and len(ref['sources'])==TOTAL_UPDATES
    return ref

def rule_flags(trace):
    """Independent numpy implementation of the plan's orientation rule: True = dual. Whole passes: even 1-based passes are dual. trace is the 17,280-update batch list (192 batches per pass)."""
    out=np.zeros((len(trace),BATCH),dtype=bool)
    for u in range(len(trace)): out[u]=((u//PASS_BATCHES+1)%2==0)
    return out

def e38_ref(S,seed):
    base=S.r38/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E38_TOTAL and len(ref['sources'])==E38_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441
    return ref

def e42_ref(S,seed):
    base=S.r42/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E38_TOTAL and len(ref['sources'])==E38_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e44_ref(S,seed):
    base=S.r44/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E44_TOTAL and len(ref['sources'])==E44_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e47_ref(S,seed):
    base=S.r47/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E47_TOTAL and len(ref['sources'])==E47_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e48_ref(S,seed):
    base=S.r48/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E48_TOTAL and len(ref['sources'])==E48_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e51_ref(S,seed):
    base=S.r51/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update']}
    assert len(ref['trace'])==E51_TOTAL and len(ref['sources'])==E51_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e52_ref(S,seed):
    base=S.r52/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update'],'cv':cv}
    assert len(ref['trace'])==E52_TOTAL and len(ref['sources'])==E52_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e55_ref(S,seed):
    base=S.r55/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update'],'cv':cv}
    assert len(ref['trace'])==E55_TOTAL and len(ref['sources'])==E55_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def e58_ref(S,seed):
    base=S.r58/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'trace':read(base/'fit/actual_update_trace.json')['batches'],'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'sources':read(base/'fit/batch_source_log.json')['sources_by_update'],'cv':cv}
    assert len(ref['trace'])==E58_TOTAL and len(ref['sources'])==E58_TOTAL and len(ref['rnll'])==1441 and len(ref['hashes'])==1441 and len(ref['enll'])==1441
    return ref

def clip_coef(norm,mx=None):
    mx=S_CLIP if mx is None else mx; return min(1.0,float(mx)/(norm+1e-6))

def update1_gradients(S,C):
    """Update 1 on the first batch of the seed's stream (pass 1, original orientation): the 25 shared tensors' PRE-clip gradients of E0065 must equal E0058's rebuilt in memory bitwise (second_glob2 starts at zero, so the added block contributes an exact zero to the codes); second_glob2's gradient is finite and nonzero, first_glob2's weight and bias gradients are exactly zero. Reports the pre-clip norms and clip coefficients of both."""
    view=C.view; C.rev=torch.zeros(NPOOL,dtype=torch.bool)
    idx=torch.randperm(NPOOL,generator=torch.Generator(device='cpu').manual_seed(C.seed))[:BATCH]; out={}
    for label,mk,mx in (('E0065',C.new_candidate,S_CLIP),('E0058',C.new_control,CLIP_CTL)):
        m=mk(); m.train(); m.requires_grad_(False); ps=[]
        for n_,p_ in m.named_parameters():
            if n_.startswith(S.trainable): p_.requires_grad_(True); ps.append((n_,p_))
        C.flag_log=[]; loss=C.train_batch(view,m,idx,False); loss.mean().backward()
        g={n_:p_.grad.detach().clone() for n_,p_ in ps}
        norm=float(torch.nn.utils.clip_grad_norm_([p_ for _,p_ in ps],mx,error_if_nonfinite=True))
        out[label]={'grads':g,'norm':norm,'coef':clip_coef(norm,mx),'loss':loss.detach().clone()}
    a,b=out['E0065']['grads'],out['E0058']['grads']; assert len(a)==NPARAMS and len(b)==25 and set(a)-set(b)==set(GLOB2_NAMES)|set(BRANCH2_NAMES) and set(b)<=set(a)
    g2o,g2w,g2b=a[GLOB2_SECOND],a['first_glob2.weight'],a['first_glob2.bias']
    k2o,k2w,k2b=a['branch2_out'],a['branch2_in.weight'],a['branch2_in.bias']
    res={'first_batch_indices_equal_E0058_archived_first_batch':idx.tolist()==e58_ref(S,C.seed)['trace'][0],'loss_vector_bitwise_equal':bool(torch.equal(out['E0065']['loss'],out['E0058']['loss'])),'all_25_shared_pre_clip_gradients_bitwise_equal_E0058_rebuilt':bool(all(torch.equal(a[n],b[n]) for n in b)),
         'tensors_with_unequal_gradient':[n for n in b if not torch.equal(a[n],b[n])],'third_gradient_nonzero':bool(a[THIRD].any()),'third_gradient_finite':bool(torch.isfinite(a[THIRD]).all()),'third_gradient_norm':float(a[THIRD].norm()),
         'second_glob2_gradient_finite':bool(torch.isfinite(g2o).all()),'second_glob2_gradient_nonzero':bool(g2o.any()),'second_glob2_gradient_norm':float(g2o.norm()),'first_glob2_weight_gradient_exactly_zero':bool((g2w==0).all()),'first_glob2_bias_gradient_exactly_zero':bool((g2b==0).all()),
         'branch2_out_gradient_finite':bool(torch.isfinite(k2o).all()),'branch2_out_gradient_nonzero':bool(k2o.any()),'branch2_out_gradient_norm':float(k2o.norm()),'branch2_in_weight_gradient_exactly_zero':bool((k2w==0).all()),'branch2_in_bias_gradient_exactly_zero':bool((k2b==0).all()),
         'E0065_pre_clip_norm':out['E0065']['norm'],'E0065_clip_max_norm':float(S_CLIP),'E0065_clip_coefficient':out['E0065']['coef'],'E0058_pre_clip_norm':out['E0058']['norm'],'E0058_clip_max_norm':float(CLIP_CTL),'E0058_clip_coefficient':out['E0058']['coef'],'clip_max_norm':float(S_CLIP)}
    res['passed']=bool(res['first_batch_indices_equal_E0058_archived_first_batch'] and res['loss_vector_bitwise_equal'] and res['all_25_shared_pre_clip_gradients_bitwise_equal_E0058_rebuilt'] and res['third_gradient_nonzero'] and res['third_gradient_finite'] and res['second_glob2_gradient_finite'] and res['second_glob2_gradient_nonzero'] and res['first_glob2_weight_gradient_exactly_zero'] and res['first_glob2_bias_gradient_exactly_zero'] and res['branch2_out_gradient_finite'] and res['branch2_out_gradient_nonzero'] and res['branch2_in_weight_gradient_exactly_zero'] and res['branch2_in_bias_gradient_exactly_zero'] and np.isfinite(out['E0065']['norm']) and np.isfinite(out['E0058']['norm']))
    return res

def equivalence_gate(S,C):
    """Start identity and first-192-update identity against E0058's archive (full 6,144 pool, 192 updates, looks 0 and 1), with E0058 rebuilt in memory for 192 updates: the rebuilt control must reproduce E0058's archived look 1 bitwise, and the candidate must start identical but diverge by look 1 (second_glob2's and branch2_out's gradients from update 1)."""
    r58=e58_ref(S,C.seed); view=C.view; zero=torch.zeros(NPOOL,dtype=torch.bool); u1=update1_gradients(S,C)
    N=run_fit(S,C,view,EQ_UPDATES,zero,optimizer_factory=adam_factory,track_updates=True,every=EQ_EVERY)   # E0065, 192 updates: looks 0 and 1
    K=run_fit(S,C,view,EQ_UPDATES,zero,optimizer_factory=adam_factory_ctl,track_updates=True,every=EQ_EVERY,control=True)   # E0058 rebuilt in memory at its own rate 0.002, 192 updates
    used=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in N.flags); usedK=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in K.flags)
    pcN=N.result['pre_clip_grad_norms']; pcK=K.result['pre_clip_grad_norms']; g1=N.st['wide_grad_u1']; g2=N.st['wide_grad_u2']; h1=N.st['glob_grad_u1']; h2=N.st['glob_grad_u2']; b1=N.st['branch_grad_u1']; b2=N.st['branch_grad_u2']; c1=N.st['glob2_grad_u1']; c2=N.st['glob2_grad_u2']; d1=N.st['branch2_grad_u1']; d2=N.st['branch2_grad_u2']
    with torch.no_grad():
        cN=C.new_candidate(); cK=C.new_control(); enc_new=S.encode(cN,S.dev); enc_58=S.encode(cK,S.dev); res_new=cN.residual(enc_new); res_58=cK.residual(enc_58)
    names=C.names; shared=C.names_ctl
    start0=N.st['epoch0_state']; assert set(shared)<=set(names) and len(shared)==25 and all(torch.equal(start0[n_],K.st['epoch0_state'][n_]) for n_ in shared)
    gN,gK=N.st['grad_u1_all'],K.st['grad_u1_all']   # post-clip (the clip coefficients differ, so these need not be equal; the pre-clip equality is in update1_gradient_check)
    grad_equal_postclip={n_:bool(torch.equal(gN[n_],gK[n_])) for n_ in shared}
    equal_after_u1={n_:bool(torch.equal(N.st['state_u1'][n_],K.st['state_u1'][n_])) for n_ in shared}; stepped={n_:bool((K.st['state_u1'][n_]!=start0[n_]).any()) for n_ in shared}
    stepped_new={n_:bool((N.st['state_u1'][n_]!=start0[n_]).any()) for n_ in GLOB2_NAMES+BRANCH2_NAMES}
    step_norm_N={n_:float((N.st['state_u1'][n_]-start0[n_]).norm()) for n_ in shared}; step_norm_K={n_:float((K.st['state_u1'][n_]-start0[n_]).norm()) for n_ in shared}
    step_ratio={n_:(step_norm_N[n_]/step_norm_K[n_] if step_norm_K[n_]>0 else None) for n_ in shared}; max_abs_param_diff_u1=max(float((N.st['state_u1'][n_]-K.st['state_u1'][n_]).abs().max()) for n_ in shared)   # update-1 step-norm ratio E0065/E0058 per tensor (declared expectation: close to 1) and the maximum absolute parameter difference after update 1
    ratios_defined=[v for v in step_ratio.values() if v is not None]; step_ratio_summary={'tensors_with_nonzero_E0058_step':len(ratios_defined),'min':min(ratios_defined) if ratios_defined else None,'max':max(ratios_defined) if ratios_defined else None}
    nchk={'pool_rows':view.N,'start_identity_vs_E0058_all_bitwise':bool(C.wide_flags['start_identity_E0058_all']),'update1_all_25_shared_pre_clip_gradients_bitwise_equal_E0058_rebuilt':u1['all_25_shared_pre_clip_gradients_bitwise_equal_E0058_rebuilt'],'update1_third_gradient_nonzero':bool(u1['third_gradient_nonzero']),'update1_gradient_check_passed':u1['passed'],
         'batch_trace_192_updates_equal_E0058':N.trace==r58['trace'][:EQ_UPDATES],'orientation_from_actual_dual_flags_192_updates_equal_E0058':used==r58['sources'][:EQ_UPDATES],
         'dev_raw_nll_look0_equal_E0058_exact':N.st['rcurve'][0]==r58['rnll'][0],'dev_ema_nll_look0_equal_E0058_exact':N.st['curve'][0]==r58['enll'][0],'raw_state_hash_shared25_look0_equal_E0058':N.st['raw_hash_shared'][0]==r58['hashes'][0],
         'dev_encoder_output_equal_E0058_start_bitwise':bool(torch.equal(enc_new,enc_58)) and enc_new.dtype==enc_58.dtype,'dev_residual_matrix_r_equal_E0058_start_bitwise':bool(torch.equal(res_new,res_58)) and res_new.dtype==res_58.dtype,
         'E0058_rebuilt_batch_trace_192_equal_archive':K.trace==r58['trace'][:EQ_UPDATES],'E0058_rebuilt_orientation_192_equal_archive':usedK==r58['sources'][:EQ_UPDATES],
         'E0058_rebuilt_raw_state_hash_look1_equals_archive':K.st['raw_hash'][1]==r58['hashes'][1],'E0058_rebuilt_raw_nll_look1_equals_archive':K.st['rcurve'][1]==r58['rnll'][1],'E0058_rebuilt_ema_nll_look1_equals_archive':K.st['curve'][1]==r58['enll'][1],
         'E0058_rebuilt_update1_pre_clip_norm_equals_archive_update1':pcK[0]==read(S.r58/f'{C.seed}/fit/pre_clip_grad_norms.json')['update1_pre_clip_norm'],
         'candidate_raw_state_diverges_from_E0058_by_look1':N.st['raw_hash_shared'][1]!=r58['hashes'][1],'candidate_raw_nll_look1_differs_from_E0058':N.st['rcurve'][1]!=r58['rnll'][1],
         'optimizer_one_group_31_tensors':len(names)==NPARAMS==31,'flags_shape_ok':N.flags_shape_ok,'candidate_orientation_original_pass_1':used=='O'*EQ_UPDATES,
         'dev_encoder_output_after_three_passes_bitwise_equal_E0051_start':C.wide_flags['encoder_output_dev_bitwise_equal_E0051_start_after_three_passes'],'validation_vector_look0_bitwise_equal_E0051_start':C.wide_flags['validation_vector_look0_bitwise_equal_E0051_start'],'dev_residual_matrix_bitwise_equal_E0051_start_preflight':C.wide_flags['dev_residual_matrix_bitwise_equal_E0051_start'],'global_rng_state_after_construction_equals_E0051':C.wide_flags['global_rng_state_after_construction_equals_E0051'],
         'global_rng_state_after_construction_equals_E0058':C.wide_flags['start_identity_E0058']['global_rng_state_after_construction_equals_E0058'],
         'first_wide_matches_generator_draw':C.wide_flags['fresh_first_wide_weight_equals_generator_draw'] and C.wide_flags['fresh_first_wide_bias_equals_generator_draw'],'second_wide_zero_at_start':C.wide_flags['fresh_second_wide_all_zero'],
         'first_glob_matches_own_generator_draw':C.wide_flags['fresh_first_glob_weight_equals_generator_draw'] and C.wide_flags['fresh_first_glob_bias_equals_generator_draw'],'second_glob_zero_at_start':C.wide_flags['fresh_second_glob_all_zero'],
         'branch_in_matches_own_generator_draw':C.wide_flags['fresh_branch_in_weight_equals_generator_draw'] and C.wide_flags['fresh_branch_in_bias_equals_generator_draw'],'branch_out_all_zero_at_start':C.wide_flags['fresh_branch_out_all_zero'],
         'first_glob2_matches_own_generator_draw':C.wide_flags['fresh_first_glob2_weight_equals_generator_draw'] and C.wide_flags['fresh_first_glob2_bias_equals_generator_draw'],'second_glob2_zero_at_start':C.wide_flags['fresh_second_glob2_all_zero'],
         'branch2_in_matches_own_generator_draw':C.wide_flags['fresh_branch2_in_weight_equals_generator_draw'] and C.wide_flags['fresh_branch2_in_bias_equals_generator_draw'],'branch2_out_all_zero_at_start':C.wide_flags['fresh_branch2_out_all_zero'],
         'update1_second_wide_gradient_finite_nonzero':bool(g1 and g1['second_wide']['finite'] and g1['second_wide']['nonzero']),'update1_first_wide_gradient_exactly_zero':bool(g1 and g1['first_wide_weight']['exactly_zero'] and g1['first_wide_bias']['exactly_zero'] and g1['first_wide_weight']['finite'] and g1['first_wide_bias']['finite']),
         'update2_first_wide_gradient_finite_nonzero':bool(g2 and g2['first_wide_weight']['finite'] and g2['first_wide_weight']['nonzero'] and g2['first_wide_bias']['nonzero']),
         'update1_second_glob_gradient_finite_nonzero':bool(h1 and h1['second_glob']['finite'] and h1['second_glob']['nonzero']),'update1_first_glob_gradient_exactly_zero':bool(h1 and h1['first_glob_weight']['exactly_zero'] and h1['first_glob_bias']['exactly_zero'] and h1['first_glob_weight']['finite'] and h1['first_glob_bias']['finite']),
         'update2_first_glob_gradient_finite_nonzero':bool(h2 and h2['first_glob_weight']['finite'] and h2['first_glob_weight']['nonzero'] and h2['first_glob_bias']['nonzero']),
         'update1_branch_out_gradient_finite_nonzero':bool(b1 and b1['branch_out']['finite'] and b1['branch_out']['nonzero']),'update1_branch_in_weight_and_bias_gradients_finite':bool(b1 and b1['branch_in_weight']['finite'] and b1['branch_in_bias']['finite']),
         'update2_branch_in_gradient_finite_nonzero':bool(b2 and b2['branch_in_weight']['finite'] and b2['branch_in_weight']['nonzero'] and b2['branch_in_bias']['nonzero']),
         'update1_second_glob2_gradient_finite_nonzero':bool(c1 and c1['second_glob2']['finite'] and c1['second_glob2']['nonzero']),'update1_first_glob2_weight_and_bias_gradients_exactly_zero':bool(c1 and c1['first_glob2_weight']['exactly_zero'] and c1['first_glob2_bias']['exactly_zero'] and c1['first_glob2_weight']['finite'] and c1['first_glob2_bias']['finite']),
         'update2_first_glob2_gradient_finite_nonzero':bool(c2 and c2['first_glob2_weight']['finite'] and c2['first_glob2_weight']['nonzero'] and c2['first_glob2_bias']['nonzero']),'update1_second_glob2_stepped':stepped_new[GLOB2_SECOND],'update1_first_glob2_did_not_step':not stepped_new['first_glob2.weight'] and not stepped_new['first_glob2.bias'],
         'update1_branch2_out_gradient_finite_nonzero':bool(d1 and d1['branch2_out']['finite'] and d1['branch2_out']['nonzero']),'update1_branch2_in_weight_and_bias_gradients_exactly_zero':bool(d1 and d1['branch2_in_weight']['exactly_zero'] and d1['branch2_in_bias']['exactly_zero'] and d1['branch2_in_weight']['finite'] and d1['branch2_in_bias']['finite']),
         'update2_branch2_in_gradient_finite_nonzero':bool(d2 and d2['branch2_in_weight']['finite'] and d2['branch2_in_weight']['nonzero'] and d2['branch2_in_bias']['nonzero']),'update1_branch2_out_stepped':stepped_new['branch2_out'],'update1_branch2_in_did_not_step':not stepped_new['branch2_in.weight'] and not stepped_new['branch2_in.bias'],
         'third_first_batch_gradient_finite_nonzero_and_param_zero':bool(N.st['third_grad_first'] and N.st['third_grad_first']['finite'] and N.st['third_grad_first']['nonzero'] and N.st['third_grad_first']['param_all_zero_before_step']),
         'looks_count_is_2':N.result['looks']==2,'update1_clip_norm_finite':bool(np.isfinite(pcN[0])) and bool(np.isfinite(pcK[0])),
         'learning_rate_constant_0.002':all(x==[LR0] for x in N.lrlog.lrs) and len(N.lrlog.lrs)==EQ_UPDATES and N.lrlog.types=={torch.optim.Adam} and N.lrlog.groups=={1},
         'control_learning_rate_constant_0.002':all(x==[LR_CTL] for x in K.lrlog.lrs) and len(K.lrlog.lrs)==EQ_UPDATES and K.lrlog.types=={torch.optim.Adam} and K.lrlog.groups=={1},
         'candidate_trainable_tensor_count_31':len(names)==NPARAMS,'clip_max_norm_candidate_1000_control_10':S_CLIP==1000 and CLIP_CTL==10 and N.result['clip_max_norm_used']==1000 and K.result['clip_max_norm_used']==10}
    required=[k for k in nchk if k!='pool_rows']
    clip={'candidate_pre_clip_norm_update1':pcN[0],'candidate_clip_coefficient_update1':clip_coef(pcN[0]),'E0058_rebuilt_pre_clip_norm_update1':pcK[0],'E0058_rebuilt_clip_coefficient_update1':clip_coef(pcK[0],CLIP_CTL),'candidate_clip_max_norm':float(S_CLIP),'E0058_clip_max_norm':float(CLIP_CTL),'candidate_pre_clip_norms_first_48':pcN[:EQK_UPDATES],'E0058_rebuilt_pre_clip_norms_first_48':pcK[:EQK_UPDATES],'candidate_updates_clipped_of_first_192':int(sum(1 for x in pcN if x>S_CLIP)),'E0058_rebuilt_updates_clipped_of_first_192':int(sum(1 for x in pcK if x>CLIP_CTL))}
    return {'seed':C.seed,'interpretation':'full 6,144 pool, per-seed randperm(6144), 192 updates, validation at updates 0 and 192; reference E0058 archive (start identity, look-0 NLL and shared-25 hash, first 192 updates of the batch trace and orientation) and E0058 rebuilt in memory (192 updates must reproduce its archived look 1 bitwise); second_glob2 is zero at start so the start function is identical, and its gradient (update 1) makes E0065 diverge afterwards','update1_gradient_check':{k:v for k,v in u1.items()},'update1_gradients':{'wide':g1,'glob':h1,'branch':b1,'glob2':c1,'branch2':d1,'third':N.st['third_grad_first']},'update1_post_clip_gradient_bitwise_equal_by_shared_tensor':grad_equal_postclip,'tensors_equal_to_E0058_rebuilt_after_update_1':[n_ for n_ in shared if equal_after_u1[n_]],'tensors_not_equal_to_E0058_rebuilt_after_update_1':[n_ for n_ in shared if not equal_after_u1[n_]],'update1_stepped_tensors_E0058':[n_ for n_,v in stepped.items() if v],'update1_stepped_new_tensors_E0065':stepped_new,'update1_step_norm_by_tensor_E0065':step_norm_N,'update1_step_norm_by_tensor_E0058_rebuilt':step_norm_K,'update1_step_norm_ratio_E0065_over_E0058_by_tensor':step_ratio,'update1_step_norm_ratio_summary':step_ratio_summary,'update1_max_abs_parameter_difference_after_update_1':max_abs_param_diff_u1,'update2_gradients':{'wide':g2,'glob':h2,'branch':b2,'glob2':c2,'branch2':d2},'update1_and_clip':clip,'raw_nll_looks_0_1_candidate':N.st['rcurve'],'raw_nll_look_1_E0058_archived':r58['rnll'][1],'ema_nll_looks_0_1_candidate':N.st['curve'],'ema_nll_look_1_E0058_archived':r58['enll'][1],'checks':nchk,'passed':all(nchk[k] for k in required),'optimizer_steps':N.result['optimizer_steps'],'looks':N.result['looks'],'seconds':N.result['seconds'],'seconds_E0058_rebuilt':K.result['seconds']}

def resume_gate(S,C,odir):
    """Resume-equality gate: 192 updates continuously against 96 updates, resumable state saved to disk and reloaded (weights_only), 96 more updates. The raw state, EMA state, Adam state and next-batch indices must be bitwise equal to the continuous run."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view
    A=run_fit(S,C,view,192,zero,optimizer_factory=adam_factory,every=192)
    B1=run_fit(S,C,view,96,zero,optimizer_factory=adam_factory,every=96)
    path=odir/'resume_gate_state_96.pt'; torch.save(B1.st['end_state'],path); reloaded=torch.load(path,weights_only=True,map_location='cpu')
    B2=run_fit(S,C,view,192,zero,optimizer_factory=adam_factory,every=96,resume=reloaded)
    a,b=A.st['end_state'],B2.st['end_state']
    def teq(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
    def adam_eq(x,y):
        sx,sy=x['state'],y['state']
        return set(sx)==set(sy) and all(set(sx[k])==set(sy[k]) and all(torch.equal(sx[k][n],sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups']==y['param_groups']
    chk={'raw_state_bitwise_equal':teq(a['raw'],b['raw']),'ema_state_bitwise_equal':teq(a['ema'],b['ema']),'ema_pending_and_update_count_equal':(a['ema_pending'],a['ema_updates'])==(b['ema_pending'],b['ema_updates']),'adam_state_bitwise_equal':adam_eq(a['adam'],b['adam']),
         'adam_step_counts_equal_192':sorted({int(v['step']) for v in a['adam']['state'].values()})==[192]==sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'next_batch_indices_equal':a['next_batch_indices']==b['next_batch_indices'],'stream_generator_state_equal':bool(torch.equal(a['order_state'],b['order_state'])),'pass_position_equal':(a['pass_idx'],a['pos'],a['updates'])==(b['pass_idx'],b['pos'],b['updates']) and b['looks_done']==a['looks_done']+1,'current_pass_permutation_equal':bool(torch.equal(a['perm'],b['perm'])),
         'second_half_batches_equal':A.trace[96:192]==B2.trace[96:192],'second_half_orientation_equal':bool(np.array_equal(A.flags[96:192],B2.flags)),'final_look_ema_nll_equal':A.st['curve'][-1]==B2.st['curve'][-1],'final_look_raw_nll_equal':A.st['rcurve'][-1]==B2.st['rcurve'][-1],
         'saved_state_reloaded_with_weights_only':True,'segment_one_updates_96_and_second_segment_updates_96':B1.result['optimizer_steps']==96 and B2.result['optimizer_steps']==192 and len(B2.flags)==96}
    chk['passed']=all(chk.values()); chk['seed']=C.seed; chk['next_batch_indices']=a['next_batch_indices'][:8]; chk['global_rng_state_equal_informational']=bool(torch.equal(a['global_rng_state'],b['global_rng_state'])); chk['state_file']=path.name
    path.unlink()   # the 96-update interim state is a gate scratch file, not an artifact
    return chk

def full_pool_gate(S,C):
    """Full 6,144-row pool, 24 updates: pass structure, new rows, duals (every row of the pool, and a dual-presented batch through the training path)."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view
    R=run_fit(S,C,view,24,zero,optimizer_factory=adam_factory,track_updates=True,every=EVERY_GATE)
    gen=torch.Generator(device='cpu').manual_seed(C.seed); perms=[torch.randperm(NPOOL,generator=gen) for _ in range(PASSES)]
    r55=e58_ref(S,C.seed); npre=PASSES; ext=[b.tolist() for p in perms[:npre] for b in p.split(BATCH)]
    stream_ok=bool(len(perms)==PASSES and len(ext)==npre*PASS_BATCHES and ext==r55['trace'][:npre*PASS_BATCHES])
    full=torch.arange(NPOOL)
    perm_ok=all(torch.equal(p.sort().values,full) for p in perms); flat=[i for b in R.trace for i in b]
    first_pass_prefix=flat==perms[0][:24*BATCH].tolist(); new_rows_used=sorted(set(flat)&set(range(NPOOL33,NPOOL)))
    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)
    duals_all_rows=bool(torch.equal(view.train_d[3],flip(view.train[3])))
    new_rows_loaded=bool(torch.equal(view.train[3][NPOOL33:],S.new2_cover)) and bool(torch.equal(view.train[3][:NPOOL33],S.pool_cover[:NPOOL33])) and view.N==NPOOL and len(view.cache)==NPOOL and len(view.cache_d)==NPOOL and len(view.neg)==NPOOL and len(view.neg_d)==NPOOL
    # one dual-presented batch drawn from the new rows through the training path (asserts dual == flipped original inside train_batch)
    m=C.new_candidate(); m.train(); m.requires_grad_(False)
    for n_,p_ in m.named_parameters():
        if n_.startswith(S.trainable): p_.requires_grad_(True)
    C.rev=zero; idx=torch.cat([torch.arange(NPOOL33,NPOOL33+16),torch.arange(NPOOL-16,NPOOL)]); C.flag_log=[]
    loss=C.train_batch(view,m,idx,True); dual_batch_ok=bool(torch.isfinite(loss).all()) and bool(C.flag_log[-1].all())
    chk={'stream_yields_1440_passes_and_all_equal_E0058_archived_trace':stream_ok,'passes_generated':len(perms),'passes_compared_with_E0058':npre,'per_seed_randperm_6144_each_of_1440_passes_is_a_permutation_of_0_6143':bool(perm_ok),'first_24_batches_are_prefix_of_pass_1_permutation':first_pass_prefix,'new_rows_used_in_24_updates':len(new_rows_used),'new_rows_loaded_equal_generated_covers_and_E0033_prefix_unchanged':new_rows_loaded,
         'dual_tensor_equals_flipped_transposed_original_all_6144_rows':duals_all_rows,'dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite':dual_batch_ok,'batch_trace_len':len(R.trace),'all_original_in_pass_1':bool((~R.flags).all()),
         'learning_rate_constant':all(x==[LR0] for x in R.lrlog.lrs) and len(R.lrlog.lrs)==24 and R.lrlog.types=={torch.optim.Adam} and R.lrlog.groups=={1}}
    req=('stream_yields_1440_passes_and_all_equal_E0058_archived_trace','per_seed_randperm_6144_each_of_1440_passes_is_a_permutation_of_0_6143','first_24_batches_are_prefix_of_pass_1_permutation','new_rows_loaded_equal_generated_covers_and_E0033_prefix_unchanged','dual_tensor_equals_flipped_transposed_original_all_6144_rows','dual_presented_batch_of_new_rows_passes_training_path_and_loss_finite','all_original_in_pass_1','learning_rate_constant')
    return {'seed':C.seed,'checks':chk,'passed':all(chk[k] for k in req) and len(new_rows_used)>0 and len(R.trace)==24,'raw_nll_looks_0_1_2':R.st['rcurve'],'seconds':R.result['seconds']}

def pool_gate_and_bench(S,C,workers,bench):
    """Replay of the E0058 raw and EMA 99-threshold grids against their archives (process pool first, sequential fallback). bench is unused (kept for the call signature)."""
    target=S.target; info={'seed':C.seed,'workers':workers}; gp={}; arch={}; models={'E0058_raw':(C.ctl58r,S.r58,'raw'),'E0058_ema':(C.ctl58e,S.r58,'ema')}
    for nm,(model,root,kd) in models.items():
        with torch.no_grad(): res=model.residual(S.encode(model,S.dev))
        arch[nm]=load_grid(root/f'{C.seed}/{kd}/grid_f1_per_graph_99_thresholds.npy'); assert arch[nm].shape==(99,64)
        t=time.perf_counter(); gp[nm]=grid_pool(S,model,res,target,workers); info[f'{nm}_pool_seconds']=time.perf_counter()-t
        info[f'{nm}_pool_equals_archived_exactly']=bool(np.array_equal(gp[nm],arch[nm])); info[f'{nm}_pool_max_abs_diff_vs_archived']=float(np.abs(gp[nm]-arch[nm]).max())
    info['use_pool']=all(info[f'{nm}_pool_equals_archived_exactly'] for nm in models)
    if not info['use_pool']:
        ok=True
        for nm,(model,root,kd) in models.items():
            with torch.no_grad(): res=model.residual(S.encode(model,S.dev))
            t=time.perf_counter(); gs=grid_seq(S,model,res,target); info[f'{nm}_sequential_seconds']=time.perf_counter()-t
            info[f'{nm}_sequential_equals_archived_exactly']=bool(np.array_equal(gs,arch[nm])); info[f'{nm}_sequential_max_abs_diff_vs_archived']=float(np.abs(gs-arch[nm]).max()); ok=ok and info[f'{nm}_sequential_equals_archived_exactly']
        info['sequential_ok']=ok
    info['passed']=info['use_pool'] or info.get('sequential_ok',False)
    return info,None

def closure_input_gate(S):
    """Closure gate and input gate over every pool graph, every development graph and every dual: the closure used by the encoder (from the children matrix) equals an independent Warshall closure of the cover; the transitive reduction of C equals the input cover; C is strictly upper-triangular in atom order; the dual's closure equals the flipped-transposed closure of the original; x_g computed in the encoder equals x_g computed from the cover alone. Records summary statistics of |past| and |future|."""
    def reduction(Cb): return Cb&~((Cb.float()@Cb.float())>0)
    def stats(v):
        v=v.reshape(-1).double().numpy(); q=np.percentile(v,[25,50,75])
        return {'count':int(v.size),'min':float(v.min()),'q25':float(q[0]),'median':float(q[1]),'q75':float(q[2]),'max':float(v.max()),'mean':float(v.mean()),'std':float(v.std())}
    out={'sets':{},'passed':True}
    sets={'pool_originals':(S.train,S.pool_cover),'pool_duals':(S.train_d,S.du_cover),'development_originals':(S.dev,S.raw_dev_cover)}
    closures={}
    for name,(prep,cover) in sets.items():
        feats,_,children=prep[0],prep[1],prep[2]; assert torch.equal(prep[3],cover)
        n=len(cover); ok_closure=ok_reduction=ok_upper=ok_x=True; pasts=[]; futs=[]; Cs=[]
        for a in range(0,n,512):
            cv=cover[a:a+512]; Cb=closure(children[a:a+512]>0); Cr=closure_reference(cv)
            ok_closure&=bool(torch.equal(Cb,Cr)); ok_reduction&=bool(torch.equal(reduction(Cb),cv)); ok_upper&=not bool(Cb.tril().any())
            ok_x&=bool(torch.equal(global_inputs(feats[a:a+512],children[a:a+512]),global_x(feats[a:a+512],Cr)))
            Cf=Cb.float(); pasts.append(Cf.sum(-2)); futs.append(Cf.sum(-1)); Cs.append(Cb)
        closures[name]=torch.cat(Cs); out['sets'][name]={'graphs':n,'closure_equals_independent_warshall':ok_closure,'transitive_reduction_equals_input_cover':ok_reduction,'strictly_upper_triangular':ok_upper,'x_g_equals_x_g_from_cover_closure':ok_x,'past_count_stats':stats(torch.cat(pasts)),'future_count_stats':stats(torch.cat(futs))}
        out['passed']&=ok_closure and ok_reduction and ok_upper and ok_x
    flip=lambda x: x.flip(-1).flip(-2).transpose(-1,-2)
    out['dual_closure_equals_flipped_transposed_original_closure']=bool(torch.equal(closures['pool_duals'],flip(closures['pool_originals'])))
    out['past_of_dual_equals_future_of_original_pool']=bool(torch.equal(closures['pool_duals'].float().sum(-2),closures['pool_originals'].float().sum(-1).flip(-1)))
    out['passed']=bool(out['passed'] and out['dual_closure_equals_flipped_transposed_original_closure'] and out['past_of_dual_equals_future_of_original_pool'])
    out['features_use_input_cover_only']='the closure is recovered from the children matrix (edges/outdegree.clamp_min(1)); no decoder, target or rollout quantity enters'
    return out

def trace_free(model,residual,cut):
    """Copy of evaluate_decoding.rollout (free) that also records, for each (graph,parent i,child t), the decision margin s=l+r-logit(cut), the proposal, and whether the candidate was blocked when examined; returns the final ancestors matrix."""
    B=len(residual); states=[model.latent.expand(B,-1)]
    generated=torch.zeros_like(residual,dtype=torch.bool); ancestors=torch.zeros_like(generated)
    margin=torch.zeros_like(residual); proposed=torch.zeros_like(generated); blockedat=torch.zeros_like(generated)
    lg=math.log(cut/(1-cut))
    for t in range(1,ATOMS):
        previous=torch.stack(states,dim=1)
        logits=model.base.parent_logit_mlp(model.parent_inputs(previous,t)).squeeze(-1)
        score=logits+residual[:,:t,t]; proposals=score.sigmoid()>cut
        blocked=torch.zeros_like(proposals); parents=generated[:,:t,t]
        for i in range(t-1,-1,-1):
            blockedat[:,i,t]=blocked[:,i]
            accept=proposals[:,i]&~blocked[:,i]; parents[:,i]=accept
            blocked|=accept.unsqueeze(-1)&ancestors[:,i,:t]
        margin[:,:t,t]=score-lg; proposed[:,:t,t]=proposals
        if t<ATOMS-1:
            ancestors[:,t,:t]=blocked|parents
            states.append(model.next_state(parents,previous))
    return generated,ancestors,margin,proposed,blockedat

def qstats(v):
    v=np.asarray(v,dtype=np.float64)
    if v.size==0: return {'count':0,'mean':None,'q25':None,'median':None,'q75':None}
    q=np.percentile(v,[25,50,75]); return {'count':int(v.size),'mean':float(v.mean()),'q25':float(q[0]),'median':float(q[1]),'q75':float(q[2])}

def diagnostics(S,model,cut,seed,odir):
    """Descriptive diagnostics at the given cutoff (never used for selection), E0051's definitions: true-prefix against free-rollout F1, and the free-rollout error taxonomy with decision margins."""
    dev,target=S.dev,S.target
    with torch.no_grad(): codes=S.encode(model,dev); res=model.residual(codes)
    # 2. true-prefix (teacher-forced) vs free-rollout cover-link F1
    with torch.no_grad(): free=S.rollout(model,res,cut); tp=S.rollout(model,res,cut,target)
    ff=S.metrics(free.unsqueeze(1),target)['f1'][:,0].double().numpy(); ft=S.metrics(tp.unsqueeze(1),target)['f1'][:,0].double().numpy()
    prefix={'cutoff':cut,'free_f1_mean':float(ff.mean()),'true_prefix_f1_mean':float(ft.mean()),'gap_true_prefix_minus_free_mean':float((ft-ff).mean()),'gap_per_graph':(ft-ff).tolist(),'free_f1_per_graph':ff.tolist(),'true_prefix_f1_per_graph':ft.tolist(),'note':'true-prefix F1 stays outside the free rollout and outside selection'}
    # 3. error taxonomy of the free rollout
    with torch.no_grad(): gen,anc,margin,prop,blk=trace_free(model,res,cut)
    assert torch.equal(gen,free)
    tri=torch.ones(ATOMS,ATOMS,dtype=torch.bool).triu(1).expand(64,-1,-1)
    cover=target; comparable=closure_reference(target)
    anc_t=anc  # final ancestors rows, row i holds the ancestors of i in the predicted prefix
    missed=cover&~gen; tp_=cover&gen; falsep=gen&~cover; spacelike=falsep&~comparable; comp_nc=falsep&comparable&~cover; correct_rej=tri&~cover&~gen
    blocks_true=torch.zeros_like(gen); 
    gi=falsep.nonzero()
    for g,i,t in gi.tolist():
        a=anc_t[g,i,:t]&cover[g,:t,t]&~gen[g,:t,t]
        if bool(a.any()): blocks_true[g,i,t]=True
    missed_blocked=missed&blk; missed_unproposed=missed&~blk&~prop
    m=margin.abs()
    cats={'missed_cover_links':missed,'missed_because_blocked':missed_blocked,'missed_because_not_proposed':missed&~prop&~blk,'false_proposals_spacelike':spacelike,'false_proposals_comparable_non_cover':comp_nc,'false_proposals_that_blocked_a_true_parent':blocks_true,'correct_accepted_cover_links':tp_,'correct_rejections_of_non_cover_pairs':correct_rej}
    tax={k:qstats(m[v].numpy()) for k,v in cats.items()}
    tax['margin_definition']='|s|=|l+r-logit(cut)| at the candidate decision (l decoder logit, r residual); wrong decision classes first three/four rows, correct classes last two'
    tax['counts']={'cover_links':int(cover.sum()),'predicted_links':int(gen.sum()),'false_proposals_total':int(falsep.sum()),'false_proposals_spacelike_and_blocked_true_parent':int((spacelike&blocks_true).sum()),'candidate_pairs_i_lt_t':int(tri.sum())}
    odir.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(odir/'taxonomy_margins.npz',**{k:m[v].numpy() for k,v in cats.items()})
    return {'prefix':prefix,'taxonomy':tax}, {k:m[v].numpy() for k,v in cats.items()}


def suffix_of(label): return label[label.index('-retry'):] if '-retry' in label else ''

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--mode',required=True,choices=('preflight','fit','score')); ap.add_argument('--seed',type=int,default=None)
    ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--data-dir',required=True,type=Path); ap.add_argument('--data-dir2',required=True,type=Path); ap.add_argument('--data2-manifest-sha',required=True)
    ap.add_argument('--start-epoch',type=float,default=None); ap.add_argument('--pool-workers',type=int,default=4)
    ap.add_argument('--launch-label',required=True); ap.add_argument('--pre-suffix',default=''); ap.add_argument('--fit-suffix-7',default=''); ap.add_argument('--fit-suffix-17',default=''); a=ap.parse_args()
    T0=a.start_epoch if a.start_epoch is not None else time.time()
    def elapsed(): return time.time()-T0
    S=setup(a); out=S.out; baseline=S.baseline; encode=S.encode
    own=suffix_of(a.launch_label)   # '' for a first launch, '-retry-NN' for a retry: every launch writes only into its own suffixed paths
    pre_suf=own if a.mode=='preflight' else a.pre_suffix
    pdir=out/('preflight'+pre_suf); fit_suf={7:a.fit_suffix_7,17:a.fit_suffix_17}
    if a.mode=='preflight':
        pdir.mkdir(parents=True,exist_ok=False); baseline.write(pdir/'dual_checks.json',S.dual_checks)
        perm=np.random.default_rng(PERM_SEED).permutation(64); baseline.write(out/('split'+own+'.json'),{'rng_seed':PERM_SEED,'permutation':perm.tolist(),'half_A':perm[:32].tolist(),'half_B':perm[32:].tolist()})
        cg=closure_input_gate(S); baseline.write(pdir/'closure_input_gate.json',cg); print('closure/input gate',cg['passed'],flush=True)
        if not cg['passed']: raise SystemExit('CLOSURE/INPUT GATE FAILED '+json.dumps(cg))
        eq={}; fg={}; pg={}; rgt={}; bench=None
        for seed in SEEDS:
            (pdir/str(seed)).mkdir(exist_ok=True); t=time.perf_counter(); C=seed_ctx(S,seed,True); baseline.write(pdir/str(seed)/'preflight.json',C.pre); print('seed',seed,'preflight checks passed; caches',round(C.cache_seconds,1),'s',flush=True)
            candidate=C.new_candidate(); names=[n for n,_ in candidate.named_parameters() if n.startswith(S.trainable)]; params=[p for n,p in candidate.named_parameters() if n.startswith(S.trainable)]
            assert names==C.names and set(names) and all(torch.equal(candidate.state_dict()[k],C.src[k]) for k in C.src)
            probe_opt=adam_factory(params); e38names=[n for n,_ in C.reference.named_parameters() if n.startswith(S.trainable)]
            opt_gate={'candidate_start_exact':True,'trainable_parameter_names':names,'one_group':len(probe_opt.param_groups)==1,'all_and_only_trainable_parameters':len(probe_opt.param_groups[0]['params'])==len(params) and all(a is b for a,b in zip(probe_opt.param_groups[0]['params'],params)),'e0038_trainable_names':e38names,'contains_every_E0044_trainable_plus_nine_wide_glob_glob2_plus_three_branch_plus_three_branch2':set(names)==set(e38names)|{THIRD}|set(ALLNEW)|set(BRANCH_NAMES)|set(BRANCH2_NAMES) and len(names)==len(e38names)+1+len(ALLNEW)+len(BRANCH_NAMES)+len(BRANCH2_NAMES)==NPARAMS==31,'trainable_tensors_31_in_group_of_31':len(names)==31 and len(probe_opt.param_groups[0]['params'])==31,'clip_max_norm_candidate':S_CLIP,'clip_max_norm_control_in_memory':CLIP_CTL,'clip_max_norm_is_1000':S_CLIP==1000,'clip_norm_type':2.0,'clip_applied_to_the_same_parameter_list_as_the_optimizer_group':True,'second_glob2_shape_16x144_all_zero_no_bias':tuple(candidate.second_glob2.weight.shape)==(16,144) and not bool(candidate.second_glob2.weight.any()) and candidate.second_glob2.bias is None,'first_glob2_shapes_48x21_48':[tuple(candidate.first_glob2.weight.shape),tuple(candidate.first_glob2.bias.shape)]==[(48,21),(48,)],'glob2_input_width_equals_first_glob_and_is_21':candidate.first_glob2.in_features==candidate.first_glob.in_features==21,'first_glob2_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.first_glob2.weight,candidate.first_glob2.bias),glob_init(seed,GLOB2_SEED0))),'first_glob2_generator_seed':GLOB2_SEED0+seed,'glob2_new_value_count':int(candidate.first_glob2.weight.numel()+candidate.first_glob2.bias.numel()+candidate.second_glob2.weight.numel()),'glob2_new_value_count_is_3360':int(candidate.first_glob2.weight.numel()+candidate.first_glob2.bias.numel()+candidate.second_glob2.weight.numel())==3360,'glob2_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.first_glob2.weight,candidate.first_glob2.bias,candidate.second_glob2.weight)),'branch2_in_shapes_32xd_32':[tuple(candidate.branch2_in.weight.shape),tuple(candidate.branch2_in.bias.shape)]==[(BRANCH_HID,48),(BRANCH_HID,)] and candidate.mlp[0].in_features==48,'branch2_out_shape_1x32_all_zero':tuple(candidate.branch2_out.shape)==(1,BRANCH_HID) and not bool(candidate.branch2_out.any()),'branch2_in_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.branch2_in.weight,candidate.branch2_in.bias),branch2_init(seed,48))),'branch2_generator_seed':BRANCH2_SEED0+seed,'branch2_new_value_count_is_1600':int(candidate.branch2_in.weight.numel()+candidate.branch2_in.bias.numel()+candidate.branch2_out.numel())==1600,'branch2_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.branch2_in.weight,candidate.branch2_in.bias,candidate.branch2_out)),'trainable_tensor_count':len(names),'second_wide_shape_16x144_all_zero':tuple(candidate.second_wide.weight.shape)==(16,144) and not bool(candidate.second_wide.weight.any()),'first_wide_shapes_48x15_48':[tuple(candidate.first_wide.weight.shape),tuple(candidate.first_wide.bias.shape)]==[(48,15),(48,)],'first_wide_equals_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.first_wide.weight,candidate.first_wide.bias),wide_init(seed))),
                'second_glob_shape_16x144_all_zero':tuple(candidate.second_glob.weight.shape)==(16,144) and not bool(candidate.second_glob.weight.any()) and candidate.second_glob.bias is None,'first_glob_shapes_48x21_48':[tuple(candidate.first_glob.weight.shape),tuple(candidate.first_glob.bias.shape)]==[(48,21),(48,)],'first_glob_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.first_glob.weight,candidate.first_glob.bias),glob_init(seed))),'first_glob_generator_seed':GLOB_SEED0+seed,'new_value_count':int(candidate.first_glob.weight.numel()+candidate.first_glob.bias.numel()+candidate.second_glob.weight.numel()),'new_value_count_is_3360':int(candidate.first_glob.weight.numel()+candidate.first_glob.bias.numel()+candidate.second_glob.weight.numel())==3360,'branch_in_shapes_32xd_32':[tuple(candidate.branch_in.weight.shape),tuple(candidate.branch_in.bias.shape)]==[(BRANCH_HID,candidate.mlp[0].in_features),(BRANCH_HID,)],'branch_input_width_d':candidate.mlp[0].in_features,'branch_out_shape_1x32_all_zero':tuple(candidate.branch_out.shape)==(1,BRANCH_HID) and not bool(candidate.branch_out.any()),'branch_in_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.branch_in.weight,candidate.branch_in.bias),branch_init(seed,candidate.mlp[0].in_features))),'branch_generator_seed':BRANCH_SEED0+seed,'branch_new_value_count':int(candidate.branch_in.weight.numel()+candidate.branch_in.bias.numel()+candidate.branch_out.numel()),'branch_new_value_count_is_32d_plus_64':int(candidate.branch_in.weight.numel()+candidate.branch_in.bias.numel()+candidate.branch_out.numel())==32*candidate.mlp[0].in_features+64,'branch_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.branch_in.weight,candidate.branch_in.bias,candidate.branch_out)),
                'wide_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.first_wide.weight,candidate.first_wide.bias,candidate.second_wide.weight,candidate.first_glob.weight,candidate.first_glob.bias,candidate.second_glob.weight)),'third_shape_16x32_all_zero':tuple(candidate.second.neighbor_residual_third.shape)==(16,32) and not bool(candidate.second.neighbor_residual_third.any()),'third_parameter_count':int(candidate.second.neighbor_residual_third.numel()),'third_in_single_group':any(p is candidate.second.neighbor_residual_third for p in probe_opt.param_groups[0]['params']),'optimizer':type(probe_opt).__name__,'lr':probe_opt.param_groups[0]['lr'],'weight_decay':probe_opt.param_groups[0]['weight_decay'],'betas':list(probe_opt.param_groups[0]['betas']),'eps':probe_opt.param_groups[0]['eps']}
            opt_gate['passed']=all(opt_gate[k] for k in ('candidate_start_exact','one_group','all_and_only_trainable_parameters','contains_every_E0044_trainable_plus_nine_wide_glob_glob2_plus_three_branch_plus_three_branch2','trainable_tensors_31_in_group_of_31','clip_max_norm_is_1000','second_glob2_shape_16x144_all_zero_no_bias','first_glob2_shapes_48x21_48','glob2_input_width_equals_first_glob_and_is_21','first_glob2_equals_own_generator_draw','glob2_new_value_count_is_3360','glob2_tensors_in_single_group','branch2_in_shapes_32xd_32','branch2_out_shape_1x32_all_zero','branch2_in_equals_own_generator_draw','branch2_new_value_count_is_1600','branch2_tensors_in_single_group','branch_in_shapes_32xd_32','branch_out_shape_1x32_all_zero','branch_in_equals_own_generator_draw','branch_new_value_count_is_32d_plus_64','branch_tensors_in_single_group','second_wide_shape_16x144_all_zero','first_wide_shapes_48x15_48','first_wide_equals_generator_draw','second_glob_shape_16x144_all_zero','first_glob_shapes_48x21_48','first_glob_equals_own_generator_draw','new_value_count_is_3360','wide_tensors_in_single_group','third_shape_16x32_all_zero','third_in_single_group')) and opt_gate['lr']==LR0 and opt_gate['weight_decay']==0 and opt_gate['optimizer']=='Adam' and opt_gate['betas']==[.9,.999] and opt_gate['eps']==1e-8
            baseline.write(pdir/str(seed)/'optimizer_gate.json',opt_gate); assert opt_gate['passed'],opt_gate
            eq[seed]=equivalence_gate(S,C); baseline.write(pdir/'equivalence_gate.json',{str(k):v for k,v in eq.items()}); print('E0058 start-identity gate seed',seed,eq[seed]['passed'],flush=True)
            if not eq[seed]['passed']: raise SystemExit('E0058 START IDENTITY GATE FAILED '+json.dumps(eq[seed]))
            proj=eq[seed]['seconds']/EQ_UPDATES*TOTAL_UPDATES; proj_c=eq[seed]['seconds_E0058_rebuilt']/EQ_UPDATES*TOTAL_UPDATES
            baseline.write(pdir/str(seed)/'time_projection.json',{'candidate_seconds_192_updates_incl_2_looks':eq[seed]['seconds'],'E0058_rebuilt_seconds_192_updates_incl_2_looks':eq[seed]['seconds_E0058_rebuilt'],'projected_fit_seconds_per_seed_linear':proj,'projected_E0058_rebuilt_seconds_per_seed_linear':proj_c,'plan_expectation_seconds_per_seed':15300,'plan_stop_threshold_seconds':42600,'exceeds_threshold':bool(proj>42600),'note':'single-process preflight timing; the real fit runs the two seeds as parallel processes'})
            print('time projection seed',seed,round(proj),'s per seed',flush=True)
            if proj>42600: raise SystemExit('TIME PROJECTION EXCEEDS 42,600 s: '+str(proj))
            rgt[seed]=resume_gate(S,C,pdir/str(seed)); baseline.write(pdir/'resume_gate.json',{str(k):v for k,v in rgt.items()}); print('resume-equality gate seed',seed,rgt[seed]['passed'],flush=True)
            if not rgt[seed]['passed']: raise SystemExit('RESUME EQUALITY GATE FAILED '+json.dumps(rgt[seed]))
            fg[seed]=full_pool_gate(S,C); baseline.write(pdir/'full_pool_gate.json',{str(k):v for k,v in fg.items()}); print('full-pool gate seed',seed,fg[seed]['passed'],flush=True)
            if not fg[seed]['passed']: raise SystemExit('FULL POOL GATE FAILED '+json.dumps(fg[seed]))
            pg[seed],b=pool_gate_and_bench(S,C,a.pool_workers,bench=False)
            if b is not None: bench=b
            baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}); print('pool gate seed',seed,pg[seed],flush=True)
            if bench is not None: baseline.write(pdir/'timing_benchmark.json',bench)
        baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}|{'use_pool_for_scoring':all(v['use_pool'] for v in pg.values())})
        print('preflight done',round(elapsed(),1),flush=True); return
    if a.mode=='fit':
        seed=a.seed; sfx=own; assert seed in SEEDS and json.loads((pdir/'equivalence_gate.json').read_text())[str(seed)]['passed']
        for d in ('raw','ema','fit'): (out/str(seed)/(d+sfx)).mkdir(parents=True,exist_ok=False)
        (out/str(seed)/('README'+sfx+'.txt')).write_text('E0065 attempt, this launch only. fit/ema_selected_internal/ holds the raw weights at the EMA-selected look and the learning curve, written by fit_pool; it is not a raw-selected fit output.\nfit/batch_source_log.json records for each of the 276,480 updates whether the batch read original (O) or dual (D) tensors.\nfit/free_f1_curve.json is the descriptive free-rollout F1 curve (every 6th look, raw and EMA) at the cutoffs of E0058 own archived curve (0.54 seed 7, 0.64 seed 17), never used for selection.\nfit/training_subset_nll.json holds the descriptive training-subset NLL (first 64 training-pool rows, original orientation) of the raw and EMA states every 12th look and at the selected looks; never used for selection.\nfit/resumable_end_state.pt holds the raw and EMA tensors, Adam moments and step counts, the stream generator state and position, the look index and the next-batch indices at the end of the fit.\nfit/wide_norm_trajectory.json holds the Frobenius norms of second_wide, second_glob, first_wide, first_glob, second_glob2, first_glob2, branch2_out, branch2_in (weight and bias), branch_in, branch_out and second.neighbor_residual_third at every look (raw and EMA).\nfit/pre_clip_grad_norms.json holds the pre-clip global gradient norm of every update (clip max_norm 1,000); fit/pre_clip_grad_norm_per_look.json holds per look the median and maximum, the count above 1e4 and the clip-active fraction (updates with norm above 1,000).\nLooks are 192 updates apart (1,441 looks over 276,480 updates).\n')
        C=seed_ctx(S,seed,True); baseline.write(out/str(seed)/('preflight'+sfx+'.json'),C.pre); fitdir=out/str(seed)/('fit'+sfx); internal=fitdir/'ema_selected_internal'
        zero=torch.zeros(NPOOL,dtype=torch.bool); assert json.loads((pdir/'full_pool_gate.json').read_text())[str(seed)]['passed']
        assert json.loads((pdir/'closure_input_gate.json').read_text())['passed']
        step_info={}
        def at_end(opt,params,model):
            nm=[n for n,_ in model.named_parameters() if n.startswith(S.trainable)]
            steps={n:(int(opt.state[p]['step'].item()) if p in opt.state else 0) for n,p in zip(nm,params)}
            step_info.update({'parameter_count':len(steps),'parameter_names_match_count':len(nm)==len(params),'steps_by_parameter':steps,'all_equal_total':all(v==TOTAL_UPDATES for v in steps.values()),'param_group_count':len(opt.param_groups),'weight_decay':[g['weight_decay'] for g in opt.param_groups],'final_lr':[g['lr'] for g in opt.param_groups],'optimizer':type(opt).__name__})
        r55=e58_ref(S,seed)
        t=time.perf_counter(); R=run_fit(S,C,C.view,TOTAL_UPDATES,zero,internal,log_every=60,optimizer_factory=adam_factory,at_end=at_end,every=EVERY,curve_cut=LOCK_CUT2[seed],sub=True); fit_seconds=time.perf_counter()-t
        st,lrlog,result,trace,sources,ema=R.st,R.lrlog,R.result,R.trace,R.sources,R.ema; rc=st['rcurve']; clipn=result.pop('pre_clip_grad_norms')
        # ---- write every fit output before any post-fit assertion ----
        rawdir=out/str(seed)/('raw'+sfx); emadir=out/str(seed)/('ema'+sfx)
        baseline.write(fitdir/'adam_final_step_counts.json',step_info)
        baseline.write(fitdir/'per_update_optimizer.json',{'optimizer':'torch.optim.Adam','count':len(lrlog.lrs),'group_count':1,'weight_decay_zero_all_updates':all(x==[0] for x in lrlog.wds),'constant_learning_rate':LR0,'distinct_learning_rates':sorted({x[0] for x in lrlog.lrs})})
        baseline.write(fitdir/'free_f1_curve.json',{'descriptive_only':True,'never_used_for_selection':True,'cutoff':LOCK_CUT2[seed],'cutoff_source':'plan: free F1 every 6th look at the cutoffs of E0058 own archived free_f1_curve.json (0.54 seed 7, 0.64 seed 17), so slopes compare like for like','look_step':CURVE_STEP,'update_per_look':EVERY,'looks':st['f1_looks'],'raw_mean_dev_free_f1':st['f1_raw'],'ema_mean_dev_free_f1':st['f1_ema']})
        pass   # the single descriptive curve is free_f1_curve.json (E0058's archived curve cutoffs)
        baseline.write(fitdir/'wide_norm_trajectory.json',{'norm':'Frobenius','look_count':len(st['wide_norm']),'update_per_look':EVERY,'second_wide_raw_norm_by_look':st['wide_norm'],'second_wide_ema_norm_by_look':st['wide_norm_ema'],'first_wide_raw_norm_by_look':st['first_wide_norm'],'first_wide_ema_norm_by_look':st['first_wide_norm_ema'],'second_glob_raw_norm_by_look':st['glob_norm'],'second_glob_ema_norm_by_look':st['glob_norm_ema'],'first_glob_raw_norm_by_look':st['first_glob_norm'],'first_glob_ema_norm_by_look':st['first_glob_norm_ema'],'branch_out_raw_norm_by_look':st['branch_out_norm'],'branch_out_ema_norm_by_look':st['branch_out_norm_ema'],'branch_in_raw_norm_by_look':st['branch_in_norm'],'branch_in_ema_norm_by_look':st['branch_in_norm_ema'],'branch_out_norm_at_update_24':st['branch_out_norm_u24'],'second_glob2_raw_norm_by_look':st['glob2_norm'],'second_glob2_ema_norm_by_look':st['glob2_norm_ema'],'first_glob2_raw_norm_by_look':st['first_glob2_norm'],'first_glob2_ema_norm_by_look':st['first_glob2_norm_ema'],'second_glob2_norm_at_update_24':st['glob2_norm_u24'],'update1_gradients_glob2':st['glob2_grad_u1'],'update2_gradients_glob2':st['glob2_grad_u2'],'branch2_out_raw_norm_by_look':st['branch2_out_norm'],'branch2_out_ema_norm_by_look':st['branch2_out_norm_ema'],'branch2_in_raw_norm_by_look':st['branch2_in_norm'],'branch2_in_ema_norm_by_look':st['branch2_in_norm_ema'],'branch2_out_norm_at_update_24':st['branch2_out_norm_u24'],'update1_gradients_branch2':st['branch2_grad_u1'],'update2_gradients_branch2':st['branch2_grad_u2'],'update1_gradients_branch':st['branch_grad_u1'],'update2_gradients_branch':st['branch_grad_u2'],'third_raw_norm_by_look':st['third_norm'],'third_ema_norm_by_look':st['third_norm_ema'],'second_wide_norm_at_update_24':st['wide_norm_u24'],'second_glob_norm_at_update_24':st['glob_norm_u24'],'third_norm_at_update_24':st['third_norm_u24'],'update1_gradients_wide':st['wide_grad_u1'],'update2_gradients_wide':st['wide_grad_u2'],'update1_gradients_glob':st['glob_grad_u1'],'update2_gradients_glob':st['glob_grad_u2'],'update1_gradient_third':st['third_grad_first']})
        baseline.write(fitdir/'pre_clip_grad_norms.json',{'clip_max_norm':S_CLIP,'update1_pre_clip_norm':clipn[0],'update1_clip_coefficient':clip_coef(clipn[0]),'updates_clipped':int(sum(1 for x in clipn if x>S_CLIP)),'updates_norm_above_10':int(sum(1 for x in clipn if x>10)),'max':max(clipn),'norms_by_update':clipn})
        cn_=np.array(clipn,dtype=np.float64); lk_=[]
        for k_ in range(1,len(cn_)//EVERY+1):
            x_=cn_[(k_-1)*EVERY:k_*EVERY]; cf_=np.minimum(1.0,float(S_CLIP)/(x_+1e-6)); lk_.append({'look':k_,'median_pre_clip_norm':float(np.median(x_)),'max_pre_clip_norm':float(x_.max()),'count_above_1e4':int((x_>1e4).sum()),'updates_clip_active_norm_above_1000':int((x_>S_CLIP).sum()),'clip_active_fraction':float((x_>S_CLIP).mean()),'updates_norm_above_10':int((x_>10).sum()),'median_clip_coefficient':float(np.median(cf_)),'min_clip_coefficient':float(cf_.min())})
        baseline.write(fitdir/'pre_clip_grad_norm_per_look.json',{'clip_max_norm':S_CLIP,'updates_per_look':EVERY,'looks':lk_,'overall':{'median_pre_clip_norm':float(np.median(cn_)),'max_pre_clip_norm':float(cn_.max()),'count_above_1e4':int((cn_>1e4).sum()),'updates_clip_active_norm_above_1000':int((cn_>S_CLIP).sum()),'clip_active_fraction':float((cn_>S_CLIP).mean()),'updates_norm_above_10':int((cn_>10).sum()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(cn_,[1,50,90,99,99.9,100])],'updates':int(len(cn_)),'all_finite':bool(np.isfinite(cn_).all())}})
        np.save(fitdir/'row_dual_flags.npy',R.flags)
        rule=rule_flags(trace); cnt=np.zeros(NPOOL,dtype=np.int64); dl=np.zeros(NPOOL,dtype=np.int64)
        for u,b in enumerate(trace): cnt[b]+=1; dl[np.array(b)[R.flags[u]]]+=1
        flags_rule_equal=bool(np.array_equal(R.flags,rule)); per_graph_exposure=bool((cnt==PASSES).all() and (dl==PASSES//2).all() and ((cnt-dl)==PASSES//2).all())
        src_str=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)
        passes=[sorted(i for b in trace[p*PASS_BATCHES:(p+1)*PASS_BATCHES] for i in b) for p in range(PASSES)]
        orient=['dual' if (p+1)%2==0 else 'original' for p in range(PASSES)]
        baseline.write(fitdir/'per_pass_orientation.json',{'passes':PASSES,'batches_per_pass':PASS_BATCHES,'orientation_by_pass_1based':orient,'every_pass_is_a_permutation_of_0_6143':all(x==list(range(NPOOL)) for x in passes),'presentations_per_graph':PASSES,'dual_presentations_per_graph':PASSES//2})
        baseline.write(fitdir/'batch_source_log.json',{'updates':TOTAL_UPDATES,'legend':'whole passes in one orientation; per-row dual flags are in row_dual_flags.npy (updates x 32 bool, True = dual), aligned with actual_update_trace.json','sources_by_update':src_str})
        torch.save({'model':st['rbest_state'],'epoch':st['rbest_epoch'],'validation_nll':st['rbest']},rawdir/'checkpoint.pt'); torch.save({'model':st['best_state'],'epoch':st['best_epoch'],'validation_nll':st['best']},emadir/'checkpoint.pt')
        torch.save(st['end_state'],fitdir/'resumable_end_state.pt')
        # descriptive training-subset NLL at the selected looks (the selected states are frozen copies; recomputed in a fresh model)
        selsub={}
        for nm_,stt_,lk_ in (('raw',st['rbest_state'],st['rbest_epoch']),('ema',st['best_state'],st['best_epoch'])):
            mm_=C.createB().eval(); mm_.load_state_dict(stt_,strict=True); v_=float(C.sub_nll(mm_).mean()); selsub[nm_]={'look':lk_,'training_subset_nll':v_,'development_nll':(st['rbest'] if nm_=='raw' else st['best'])}
            if lk_ in st['sub_looks']: selsub[nm_]['equals_value_recorded_at_that_look']=(v_==(st['sub_raw'] if nm_=='raw' else st['sub_ema'])[st['sub_looks'].index(lk_)])
        baseline.write(fitdir/'training_subset_nll.json',{'descriptive_only':True,'never_used_for_selection':True,'rows':'first 64 rows of the 6,144-graph training pool, row order, original orientation, same link NLL and frozen-reference cache as development validation','look_step':SUB_EVERY,'looks':st['sub_looks'],'raw_training_subset_nll_by_look':st['sub_raw'],'ema_training_subset_nll_by_look':st['sub_ema'],'selected_looks':selsub,'seconds_in_training_subset_evals':st['t_sub']})
        baseline.write(fitdir/'timing.json',{'fit_seconds_wall':fit_seconds,'seconds_in_validation_callbacks_incl_f1_curve':st['t_val'],'seconds_in_free_f1_curve_evals':st['t_f1'],'seconds_in_training_subset_evals':st['t_sub'],'cache_build_seconds':C.cache_seconds,'updates':TOTAL_UPDATES,'looks':NLOOK})
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':st['curve'],'selected_epoch':st['best_epoch'],'selected_validation_nll':st['best'],'raw_validation_nll_by_epoch':rc,'raw_selected_epoch':st['rbest_epoch'],'raw_selected_validation_nll':st['rbest'],'raw_state_sha256_by_epoch':st['raw_hash'],'raw_state_sha256_shared25_by_epoch':st['raw_hash_shared'],'note':'epoch = look = 192 updates; raw_state_sha256_by_epoch covers the full 31-tensor state dict; raw_state_sha256_shared25_by_epoch excludes the six new tensors (first_glob2.weight, first_glob2.bias, second_glob2.weight, branch2_in.weight, branch2_in.bias, branch2_out) and is comparable with E0058 archived hashes at look 0'})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':TOTAL_UPDATES,'batches':trace})
        def st_equal(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
        diag={}; diag_ok=True
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            try:
                ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.createB().eval(); mm.load_state_dict(ld['model'],strict=True)
                C.frozen_log[nm+'_selected']=C.frozen_equal(ld['model'],nm+'_selected')
                vv=C.validation(mm); ov=C.original_vec(mm); diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
                torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5); diag[nm]['passed']=True
            except Exception as e: diag.setdefault(nm,{}); diag[nm]['passed']=False; diag[nm]['error']=repr(e); diag_ok=False
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':TOTAL_UPDATES,'ema_selected_epoch':st['best_epoch'],'raw_selected_epoch':st['rbest_epoch'],'frozen_tensor_checks':C.frozen_log,'cache_build_seconds':C.cache_seconds,'adam_final_step_counts':step_info,'elapsed_at_end':elapsed()})
        y3=st['glob2_grad_u1']; y4=st['glob2_grad_u2']; w1=st['wide_grad_u1']; w2=st['wide_grad_u2']; x1=st['glob_grad_u1']; x2=st['glob_grad_u2']; y1=st['branch_grad_u1']; y2=st['branch_grad_u2']; z3=st['branch2_grad_u1']; z4=st['branch2_grad_u2']
        ident={'fit_result_steps_and_ema_updates_and_lengths':result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(sources)==TOTAL_UPDATES,
               'selected_epochs_are_earliest_minima':st['rbest_epoch']==min(range(NLOOK),key=lambda i:(rc[i],i)) and st['best_epoch']==min(range(NLOOK),key=lambda i:(st['curve'][i],i)),
               'lr_log_one_adam_group_constant_rate_zero_decay':lrlog.types=={torch.optim.Adam} and lrlog.groups=={1} and len(lrlog.lrs)==TOTAL_UPDATES and all(x==[LR0] for x in lrlog.lrs) and all(x==[0] for x in lrlog.wds),
               'trace_total_updates':len(trace)==TOTAL_UPDATES,'full_batch_trace_equals_E0058_archived_trace':trace==r55['trace'][:TOTAL_UPDATES],'orientation_log_equals_E0058_archived':src_str==r55['sources'][:TOTAL_UPDATES],
               'look0_raw_and_ema_nll_equal_E0058_archived':rc[0]==r55['rnll'][0] and st['curve'][0]==r55['enll'][0],'look0_raw_state_hash_shared25_equals_E0058_archived':st['raw_hash_shared'][0]==r55['hashes'][0],'update1_second_glob2_gradient_finite_nonzero':bool(y3['second_glob2']['finite'] and y3['second_glob2']['nonzero']),'update1_first_glob2_gradients_exactly_zero':bool(y3['first_glob2_weight']['exactly_zero'] and y3['first_glob2_bias']['exactly_zero']),'update2_first_glob2_gradient_nonzero':bool(y4['first_glob2_weight']['nonzero'] and y4['first_glob2_weight']['finite'] and y4['first_glob2_bias']['nonzero']),'update1_branch2_out_gradient_finite_nonzero':bool(z3['branch2_out']['finite'] and z3['branch2_out']['nonzero']),'update1_branch2_in_gradients_exactly_zero':bool(z3['branch2_in_weight']['exactly_zero'] and z3['branch2_in_bias']['exactly_zero']),'update2_branch2_in_gradient_nonzero':bool(z4['branch2_in_weight']['nonzero'] and z4['branch2_in_weight']['finite'] and z4['branch2_in_bias']['nonzero']),'raw_state_hashes_shared25_1441':len(st['raw_hash_shared'])==NLOOK,
               'training_subset_nll_every_12th_look':st['sub_looks']==list(range(0,NLOOK,SUB_EVERY)) and len(st['sub_raw'])==len(st['sub_ema'])==len(st['sub_looks']),'resumable_end_state_saved_and_complete':bool(st['end_state']) and st['end_state']['updates']==TOTAL_UPDATES and st['end_state']['looks_done']==NLOOK and len(st['end_state']['next_batch_indices'])==BATCH,
               'row_flags_equal_independent_rule':flags_rule_equal,'flags_shape_ok':R.flags_shape_ok,'every_graph_presented_total_passes_half_dual':per_graph_exposure,'sources_follow_pass_orientation':src_str==''.join(('D' if ((u//PASS_BATCHES)+1)%2==0 else 'O') for u in range(TOTAL_UPDATES)),'every_pass_visits_each_pool_graph_once':all(x==list(range(NPOOL)) for x in passes),'passes_count':len(passes)==PASSES,'epoch0_raw_state_equals_start_state':st_equal(st['epoch0_state'],C.src),
               'third_first_batch_gradient_finite_nonzero':bool(st['third_grad_first']['finite'] and st['third_grad_first']['nonzero']),
               'update1_second_wide_gradient_finite_nonzero':bool(w1['second_wide']['finite'] and w1['second_wide']['nonzero']),'update1_first_wide_gradient_exactly_zero':bool(w1['first_wide_weight']['exactly_zero'] and w1['first_wide_bias']['exactly_zero']),'update2_first_wide_gradient_nonzero':bool(w2['first_wide_weight']['nonzero'] and w2['first_wide_weight']['finite']),
               'update1_second_glob_gradient_finite_nonzero':bool(x1['second_glob']['finite'] and x1['second_glob']['nonzero']),'update1_first_glob_gradient_exactly_zero':bool(x1['first_glob_weight']['exactly_zero'] and x1['first_glob_bias']['exactly_zero']),'update2_first_glob_gradient_nonzero':bool(x2['first_glob_weight']['nonzero'] and x2['first_glob_weight']['finite']),'update1_branch_out_gradient_finite_nonzero':bool(y1['branch_out']['finite'] and y1['branch_out']['nonzero']),'update1_branch_in_gradients_exactly_zero':bool(y1['branch_in_weight']['exactly_zero'] and y1['branch_in_bias']['exactly_zero']),'update2_branch_in_gradient_nonzero':bool(y2['branch_in_weight']['nonzero'] and y2['branch_in_weight']['finite'] and y2['branch_in_bias']['nonzero']),
               'adam_final_state_one_group_zero_decay_constant_rate':step_info['param_group_count']==1 and step_info['weight_decay']==[0] and step_info['final_lr']==[LR0] and step_info['optimizer']=='Adam',
               'adam_final_step_counts_all_total_31_tensors':step_info['all_equal_total'] and step_info['parameter_count']==NPARAMS==31 and set(step_info['steps_by_parameter'])==set(C.names) and all(step_info['steps_by_parameter'].get(n)==TOTAL_UPDATES for n in ALLNEW+BRANCH_NAMES+BRANCH2_NAMES+(THIRD,)),
               'decoder_bitwise_frozen':result['decoder_frozen_mismatch']==[],'fit_pool_looks_count_ok':bool(result['looks_count_ok']),
               'looks_1441':len(rc)==NLOOK and len(st['curve'])==NLOOK,'raw_state_hashes_1441':len(st['raw_hash'])==NLOOK,'wide_norm_trajectory_1441':len(st['wide_norm'])==NLOOK and len(st['glob_norm'])==NLOOK and len(st['first_wide_norm'])==NLOOK and len(st['first_glob_norm'])==NLOOK and len(st['third_norm'])==NLOOK and len(st['branch_out_norm'])==NLOOK and len(st['branch_in_norm'])==NLOOK and len(st['branch_out_norm_ema'])==NLOOK and len(st['branch_in_norm_ema'])==NLOOK and len(st['glob2_norm'])==NLOOK and len(st['first_glob2_norm'])==NLOOK and len(st['glob2_norm_ema'])==NLOOK and len(st['first_glob2_norm_ema'])==NLOOK and len(st['branch2_out_norm'])==NLOOK and len(st['branch2_in_norm'])==NLOOK and len(st['branch2_out_norm_ema'])==NLOOK and len(st['branch2_in_norm_ema'])==NLOOK,'pre_clip_norms_one_per_update':len(clipn)==TOTAL_UPDATES,'free_f1_curve_points_every_6th_look':st['f1_looks']==list(range(0,NLOOK,CURVE_STEP)) and len(st['f1_raw'])==len(st['f1_ema'])==len(range(0,NLOOK,CURVE_STEP)),
               'encoder_changed_and_gradients_seen':bool(result.get('encoder_changes_positive')),'selected_checkpoint_callback_checks':diag_ok,'clip_max_norm_1000_on_every_update_per_fit_result':result['clip_max_norm_used']==1000==S_CLIP,'pre_clip_norms_all_finite':bool(np.isfinite(np.array(clipn,dtype=np.float64)).all()),'optimizer_updates':len(lrlog.lrs)}
        ident['all_passed']=all(v for k,v in ident.items() if k!='optimizer_updates'); baseline.write(fitdir/'identity_checks.json',ident)
        if not ident['all_passed']: raise SystemExit('E0065 IDENTITY CHECKS FAILED '+json.dumps(ident))
        baseline.write(out/str(seed)/('fit_done'+sfx+'.json'),{'seed':seed,'launch_label':a.launch_label,'fit_seconds':fit_seconds,'raw_epoch':st['rbest_epoch'],'ema_epoch':st['best_epoch']}); print('fit done seed',seed,round(fit_seconds,1),flush=True); return
    # ---------------- score ----------------
    ssuf=('-score'+own) if own else ''
    summary_path=out/('summary'+ssuf+'.json'); assert not summary_path.exists()
    rg=lambda n:{k:v for k,v in read(pdir/n).items() if k!='non_evidential'}   # gate files: drop the smoke-only marker key
    fpg=rg('full_pool_gate.json'); assert all(v['passed'] for v in fpg.values())
    cgate=rg('closure_input_gate.json'); assert cgate['passed']
    gate=rg('pool_gate.json'); use_pool=bool(gate['use_pool_for_scoring']); eqg=rg('equivalence_gate.json'); assert all(v['passed'] for v in eqg.values())
    rsg=rg('resume_gate.json'); assert all(v['passed'] for v in rsg.values())
    perm=np.random.default_rng(PERM_SEED).permutation(64)
    summary={'experiment_id':EXPERIMENT_ID,'launch_label':a.launch_label,'fit_suffixes':{str(s):fit_suf[s] for s in SEEDS},'preflight_suffix':pre_suf,'E0044_manifest_sha256':E44_MANIFEST,'E0047_manifest_sha256':E47_MANIFEST,'E0048_manifest_sha256':E48_MANIFEST,'E0050_manifest_sha256':E50_MANIFEST,'E0051_manifest_sha256':E51_MANIFEST,'E0052_manifest_sha256':E52_MANIFEST,'E0058_manifest_sha256':E58_MANIFEST,'E0058_raw_checkpoint_sha256':E58_RAW_CK,'E0058_ema_checkpoint_sha256':E58_EMA_CK,'E0042_manifest_sha256':E42_MANIFEST,'data2_manifest_sha256':S.data2_manifest_sha,'runner_sha256':S.runner_sha,'plan_sha256':PLAN_SHA,'generate_jl_sha256':GEN_SHA,'data_manifest_sha256':S.data_manifest_sha,'E0033_manifest_sha256':E33_MANIFEST,'E0038_manifest_sha256':E38_MANIFEST,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'closure_input_gate':cgate,'equivalence_gate_E0058_start_identity':eqg,'resume_equality_gate':rsg,'full_pool_gate':fpg,'pool_gate':gate,'grid_method':'process_pool' if use_pool else 'sequential',
             'primary_rule':'EMA-primary amendment: candidate EMA state at its earliest EMA development-NLL minimum over all 1,441 looks, cutoff calibrated on 0.01-0.99 (ties toward the lowest) vs E0058 EMA (seed 7 look 1439 cutoff 0.52; seed 17 look 1376 cutoff 0.58, locked); raw minus E0058 raw (seed 7 look 1360 cutoff 0.54; seed 17 look 1305 cutoff 0.54, locked) is the registered secondary',
             'treatment':'E0058 recipe (E0038 pool, stream and orientation rule, first widening block, global causal-order block, pair-scorer branch, cover-neighbor third pass, constant Adam rate 0.002, 276,480 updates, 1,441 looks 192 updates apart, EMA 0.99) with THREE changes (the closing combination of E0061, E0062 and E0063): the gradient clip max_norm is 1,000 instead of 10 (clip_grad_norm_, norm type 2, same parameter list); a second parallel pair-scorer branch (branch2_in nn.Linear(48,32) from its own generator seeded 20261213+seed, branch2_out bias-free (1,32) zero at start); and a second parallel global causal-order block (first_glob2 nn.Linear(21,48) from its own generator seeded 20261214+seed, second_glob2 bias-free (16,144) zero at start; same x_g input as first_glob; base output z0+second_wide+second_glob+second_glob2), 31 tensors in one Adam group at a constant 0.002, zero weight decay','E0055_manifest_sha256':E55_MANIFEST,'E0058_runner_sha256':E58_RUNNER_SHA,'clip_max_norm':S_CLIP,'E0058_clip_max_norm':CLIP_CTL,'seeds':{}}
    G={}; F={}; grid_agrees={}; blocks={}; curves={}; ablations={}; abl_detail={}; clipsum={}; norms={}; diag_by_seed={}; tax_arrays={'E0065':{},'E0058':{}}; sel_table={}
    dnames=('primary_ema_minus_E0058_ema','raw_minus_E0058_raw','ema_minus_raw','raw_matched_minus_shuffled')
    deltas={n:[] for n in dnames}
    def f1slope(looks,vals,first,upd,last=None):
        """OLS slope of the descriptive free-F1 curve against update count over first <= look <= last, per 10,000 updates (None if fewer than 2 points)."""
        sel=[(l,v) for l,v in zip(looks,vals) if l>=first and (last is None or l<=last)]
        if len(sel)<2: return None,len(sel)
        xs=np.array([l*upd for l,_ in sel],dtype=np.float64); ys=np.array([v for _,v in sel],dtype=np.float64)
        return float(np.polyfit(xs,ys,1)[0]*10000),int(len(xs))
    def tcurve(p):
        res=[]
        with open(p) as fh:
            for r in csv.DictReader(fh): res.append(float(r['mean_train_nll_during_updates']) if r['mean_train_nll_during_updates']!='' else float('nan'))
        return res
    for seed in SEEDS:
        fs=fit_suf[seed]; C=seed_ctx(S,seed,False); dev,target=S.dev,S.target; fitdir=out/str(seed)/('fit'+fs)
        ckdir={nm:out/str(seed)/(nm+fs) for nm in ('raw','ema')}
        adir={arm:out/str(seed)/(arm+ssuf) for arm in ARMS}
        pgp=out/str(seed)/('per_graph'+ssuf+'.json'); assert not pgp.exists()
        for arm in ARMS:
            adir[arm].mkdir(parents=True,exist_ok=True); assert not (adir[arm]/'grid_f1_per_graph_99_thresholds.npy').exists() and not (adir[arm]/'selected-validation-callback.json').exists()
        assert read(out/str(seed)/('fit_done'+fs+'.json'))['seed']==seed; ident=read(fitdir/'identity_checks.json'); assert ident['all_passed']
        models={'E0058_raw':C.ctl58r,'E0058_ema':C.ctl58e}; loaded={}
        for nm in ('raw','ema'):
            ld=torch.load(ckdir[nm]/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.createB().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        epochs={'E0058_raw':C.ck58r['epoch'],'E0058_ema':C.ck58e['epoch'],'raw':loaded['raw']['epoch'],'ema':loaded['ema']['epoch']}
        scalars={'E0058_raw':C.ck58r['validation_nll'],'E0058_ema':C.ck58e['validation_nll'],'raw':loaded['raw']['validation_nll'],'ema':loaded['ema']['validation_nll']}
        locked={'E0058_raw':E58_RAW_REF[seed],'E0058_ema':E58_EMA_REF[seed]}; archroot={'E0058_raw':(S.r58,'raw'),'E0058_ema':(S.r58,'ema')}
        archrows={k_:read(v_[0]/f'{seed}/per_graph.json') for k_,v_ in archroot.items()}
        for k_,v_ in archrows.items(): assert [r['sample_id'] for r in v_]==[r['sample_id'] for r in S.cohort['validation']],k_
        rows=[{'sample_id':r['sample_id'],'donor_id':S.cohort['validation'][(i-1)%64]['sample_id']} for i,r in enumerate(S.cohort['validation'])]; summaries={}
        for arm in ARMS:
            model=models[arm]; d=adir[arm]; codes=encode(model,dev); assert codes.shape==(64,64,16) and codes.dtype==torch.float32
            C.frozen_equal(model.state_dict(),arm+'_scored')
            val=C.validation(model); ov=C.original_vec(model); torch.testing.assert_close(val,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(val.mean(),torch.tensor(scalars[arm]),rtol=1.3e-6,atol=1e-5)
            baseline.write(d/'selected-validation-callback.json',{'callback_vector_shape':list(val.shape),'vector_max_abs_error':(val-ov).abs().max().item(),'callback_mean':val.mean().item(),'saved_checkpoint_scalar':scalars[arm],'rtol':1.3e-6,'atol':1e-5,'passed':True})
            with torch.no_grad(): residual0=model.residual(encode(model,dev))
            t=time.perf_counter(); Gm=grid_pool(S,model,residual0,target,a.pool_workers) if use_pool else grid_seq(S,model,residual0,target); gsec=time.perf_counter()-t
            assert Gm.shape==(99,64)   # internal layout cutoffs x graphs (the archive convention); the saved file is the transpose, graphs x cutoffs (64,99), as the E0065 assignment requires
            np.save(d/'grid_f1_per_graph_99_thresholds.npy',np.ascontiguousarray(Gm.T)); G[(seed,arm)]=Gm
            extra={}
            if arm in LOCKED_ARMS:
                arch_=load_grid(archroot[arm][0]/f'{seed}/{archroot[arm][1]}/grid_f1_per_graph_99_thresholds.npy'); extra['grid_equals_archived_exactly']=bool(np.array_equal(Gm,arch_)); extra['grid_max_abs_diff_vs_archived']=float(np.abs(Gm-arch_).max()); assert extra['grid_equals_archived_exactly'],arm
            if arm in locked: selected={'threshold':locked[arm][0],'validation_free_f1':locked[arm][1]}
            else:
                (d/'calibration').mkdir(exist_ok=True); selected=S.select_threshold(model,codes,target,d/'calibration')
                kg=int(np.argmax(Gm.mean(axis=1))); assert abs(Gm[round(selected['threshold']*100)-1].mean()-selected['validation_free_f1'])<=1e-12,(arm,seed,selected,kg); grid_agrees[(seed,arm)]=round(selected['threshold']*100)==kg+1
            info={'checkpoint_epoch':epochs[arm],**selected,'grid_seconds':gsec,**extra,'conditions':{}}
            for cond,cc in (('matched',codes),('shuffled',codes[S.donor])):
                residual=model.residual(cc)
                with torch.no_grad(): pred=S.rollout(model,residual,selected['threshold'])
                m=S.metrics(pred.unsqueeze(1),target); valid=baseline.valid_cover(pred); assert valid.all()
                torch.save(pred,d/f'{cond}_cover.pt')
                with torch.no_grad(): regenerated=S.rollout(model,model.residual(cc),selected['threshold'])
                m_alt=S.metrics(pred.unsqueeze(1),S.altered); assert torch.equal(pred,regenerated) and not torch.equal(m['f1'],m_alt['f1'])
                if cond=='matched':
                    assert abs(S.pack(m)['f1']-selected['validation_free_f1'])<=1e-6
                    assert np.array_equal(m['f1'][:,0].double().numpy(),Gm[round(selected['threshold']*100)-1])
                nll=model.nll(residual,dev[-2],dev[-1])
                if cond=='matched': torch.testing.assert_close(nll,val,rtol=1.3e-6,atol=1e-5)
                info['conditions'][cond]={**S.pack(m),'mean_teacher_forced_link_nll':nll.double().mean().item(),'valid_ordered_covers':int(valid.sum()),'target_substitution_rescore_changes_f1':True,'altered_target_f1':S.pack(m_alt)['f1']}
                for i,row in enumerate(rows): row.setdefault(arm,{})[cond]={**{k:v[i,0].item() for k,v in m.items()},'eligible_teacher_forced_link_nll':nll[i].item(),'valid_ordered_cover':valid[i].item()}
            if arm in LOCKED_ARMS:
                pg_=np.array([rows[i][arm]['matched']['f1'] for i in range(64)]); stored=np.array([r[archroot[arm][1]]['matched']['f1'] for r in archrows[arm]])
                info['per_graph_max_abs_diff_vs_archived_rows']=float(np.abs(pg_-stored).max()); assert info['per_graph_max_abs_diff_vs_archived_rows']<=1e-6,arm
            S.verify_nll(model,dev); S.verify_nll(model,tuple(p[:NPILOT] for p in S.train))
            def infer():
                with torch.no_grad(): return S.rollout(model,model.residual(encode(model,dev)),selected['threshold'])
            infer(); tm=[]
            for _ in range(5):
                t0=time.perf_counter(); infer(); tm.append(time.perf_counter()-t0)
            info['warm_64_graph_seconds']=tm; info['median_warm_64_graph_seconds']=sorted(tm)[2]
            summaries[arm]=info
        for arm_ in ('raw','ema'):   # descriptive ablations at each selected state and its selected cutoff: zero second_glob2, second_glob, branch2_out and branch_out separately (each then restored exactly)
            mdl=models[arm_]; thr=summaries[arm_]['threshold']; with_f1=np.array([rows[i][arm_]['matched']['f1'] for i in range(64)])
            for pname in ('second_glob2.weight','second_glob.weight','branch2_out','branch_out'):
                prm=dict(mdl.named_parameters())[pname]; sd_before={k:v.detach().clone() for k,v in mdl.state_dict().items()}; norm_before=float(prm.detach().norm())
                with torch.no_grad(): prm.zero_()
                with torch.no_grad(): pred_=S.rollout(mdl,mdl.residual(encode(mdl,dev)),thr)
                ab_=S.metrics(pred_.unsqueeze(1),target)['f1'][:,0].double().numpy()
                with torch.no_grad(): prm.copy_(sd_before[pname])
                restored_=all(torch.equal(mdl.state_dict()[k],v) for k,v in sd_before.items()); assert restored_,(seed,arm_,pname)
                with torch.no_grad(): pred2_=S.rollout(mdl,mdl.residual(encode(mdl,dev)),thr)
                re_=S.metrics(pred2_.unsqueeze(1),target)['f1'][:,0].double().numpy(); assert np.abs(re_-with_f1).max()<=1e-6,(seed,arm_,pname)
                ablations[(seed,arm_,pname)]=ab_-with_f1; abl_detail[f'{seed}/{arm_}/{pname}']={'cutoff':thr,'look':epochs[arm_],'tensor_norm_before_zeroing':norm_before,'with_branch_mean_f1':float(with_f1.mean()),'ablated_mean_f1':float(ab_.mean()),'ablated_minus_with_mean':float((ab_-with_f1).mean()),'graphs_ablated_better':int((ab_>with_f1).sum()),'graphs_ablated_worse':int((ab_<with_f1).sum()),'restored_exactly':restored_,'rescore_after_restore_max_abs_diff':float(np.abs(re_-with_f1).max())}
        sel_table[seed]={arm:{'look':epochs[arm],'cutoff':summaries[arm]['threshold'],'f1':summaries[arm]['validation_free_f1']} for arm in ('ema','raw','E0058_ema','E0058_raw')}
        for name,(x,y) in {'primary_ema_minus_E0058_ema':('ema','E0058_ema'),'raw_minus_E0058_raw':('raw','E0058_raw'),'ema_minus_raw':('ema','raw')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}
        baseline.write(pgp,rows)
        # descriptive diagnostics (E0051's definitions) on the selected E0065 EMA state at its own cutoff, with E0058's frozen EMA state at its locked cutoff as the reference
        dg56,arrs56=diagnostics(S,models['ema'],summaries['ema']['threshold'],seed,out/str(seed)/('diagnostics_E0065_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0065_ema'+ssuf)/'diagnostics_E0065_ema.json',dg56)
        dg55,arrs55=diagnostics(S,C.ctl58e,E58_EMA_REF[seed][0],seed,out/str(seed)/('diagnostics_E0058_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0058_ema'+ssuf)/'diagnostics_E0058_ema.json',dg55)
        diag_by_seed[seed]={'E0065':dg56,'E0058':dg55}
        for k_,v_ in arrs56.items(): tax_arrays['E0065'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrs55.items(): tax_arrays['E0058'].setdefault(k_,[]).append(v_)
        # NLL block medians and minima: both runs have looks 192 updates apart, so look k is the same update count
        cvC=read(fitdir/'ema_validation_curve.json'); cv55=read(S.r58/f'{seed}/fit/ema_validation_curve.json'); sub=read(fitdir/'training_subset_nll.json')
        tC=tcurve(fitdir/'ema_selected_internal/learning_curve.csv'); t55=tcurve(S.r58/f'{seed}/fit/ema_selected_internal/learning_curve.csv')
        def med(c,a_,b_): return float(np.median(c[a_:b_+1]))
        def nmed(c,a_,b_): return float(np.nanmedian(np.array(c[a_:b_+1],dtype=np.float64)))
        def smed(vals,a_,b_):
            v=[x for l,x in zip(sub['looks'],vals) if a_<=l<=b_]; return float(np.median(v)) if v else None
        rC,eC=cvC['raw_validation_nll_by_epoch'],cvC['validation_nll_by_epoch']; r55c,e55c=cv55['raw_validation_nll_by_epoch'],cv55['validation_nll_by_epoch']
        blocks[seed]={f'{a_}-{b_}':{'looks':[a_,b_],'update_range':[a_*EVERY,b_*EVERY],'E0065_raw_dev_nll_median':med(rC,a_,b_),'E0065_ema_dev_nll_median':med(eC,a_,b_),'E0058_raw_dev_nll_median':med(r55c,a_,b_),'E0058_ema_dev_nll_median':med(e55c,a_,b_),'E0065_train_loss_median':nmed(tC,a_,b_),'E0058_train_loss_median':nmed(t55,a_,b_),'E0065_training_subset_nll_raw_median':smed(sub['raw_training_subset_nll_by_look'],a_,b_),'E0065_training_subset_nll_ema_median':smed(sub['ema_training_subset_nll_by_look'],a_,b_),'training_subset_looks_in_block':[l for l in sub['looks'] if a_<=l<=b_]} for a_,b_ in BLOCKS}
        blocks[seed]['minimum']={'E0065_raw_dev_nll_min':min(rC),'E0065_raw_min_look':int(np.argmin(rC)),'E0065_ema_dev_nll_min':min(eC),'E0065_ema_min_look':int(np.argmin(eC)),'E0058_raw_dev_nll_min':min(r55c),'E0058_raw_min_look':int(np.argmin(r55c)),'E0058_ema_dev_nll_min':min(e55c),'E0058_ema_min_look':int(np.argmin(e55c)),'E0065_raw_dev_nll_at_final_look':rC[-1],'E0065_ema_dev_nll_at_final_look':eC[-1]}
        blocks[seed]['training_subset_nll_at_selected_looks']=sub['selected_looks']
        refblk={}
        for nm_,rt_ in (('E0061',S.r61),('E0062',S.r62),('E0063',S.r63)):
            cvR=read(rt_/f'{seed}/fit/ema_validation_curve.json'); tR=tcurve(rt_/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); sR=read(rt_/f'{seed}/fit/training_subset_nll.json'); rR,eR=cvR['raw_validation_nll_by_epoch'],cvR['validation_nll_by_epoch']
            def smedR(kd_,a_,b_,sR=sR):
                v_=[x for l,x in zip(sR['looks'],sR[kd_+'_training_subset_nll_by_look']) if a_<=l<=b_]; return float(np.median(v_)) if v_ else None
            bl={f'{a_}-{b_}':{'raw_dev_nll_median':med(rR,a_,b_),'ema_dev_nll_median':med(eR,a_,b_),'train_loss_median':nmed(tR,a_,b_),'training_subset_nll_raw_median':smedR('raw',a_,b_),'training_subset_nll_ema_median':smedR('ema',a_,b_)} for a_,b_ in BLOCKS}
            bl['minimum']={'raw_dev_nll_min':min(rR),'raw_min_look':int(np.argmin(rR)),'ema_dev_nll_min':min(eR),'ema_min_look':int(np.argmin(eR))}
            refblk[nm_]=bl
        blocks[seed]['reference_records_E0061_E0062_E0063']=refblk
        sub58=read(S.r58/f'{seed}/fit/training_subset_nll.json')
        for a_,b_ in BLOCKS:
            for kd_ in ('raw','ema'):
                v_=[x for l,x in zip(sub58['looks'],sub58[kd_+'_training_subset_nll_by_look']) if a_<=l<=b_]; blocks[seed][f'{a_}-{b_}'][f'E0058_training_subset_nll_{kd_}_median_reference']=float(np.median(v_)) if v_ else None
        blocks[seed]['E0058_training_subset_nll_at_selected_looks']=sub58['selected_looks']
        blocks[seed]['note']='inclusive look indices (192 updates apart for both runs); raw callback on the original 64 development graphs; training loss is the mean per-graph training loss during the 192 updates of each look (look 0 has none); training-subset NLL is the first 64 training-pool rows in original orientation, recorded every 12th look, descriptive only'
        cs_=read(fitdir/'pre_clip_grad_norm_per_look.json'); clipblocks={}
        for a_,b_ in BLOCKS:
            ls_=[r_ for r_ in cs_['looks'] if a_<=r_['look']<=b_]
            clipblocks[f'{a_}-{b_}']={'looks':[a_,b_],'median_of_per_look_median_pre_clip_norm':float(np.median([r_['median_pre_clip_norm'] for r_ in ls_])) if ls_ else None,'max_pre_clip_norm':max([r_['max_pre_clip_norm'] for r_ in ls_]) if ls_ else None,'count_above_1e4':sum(r_['count_above_1e4'] for r_ in ls_),'updates_clip_active_norm_above_1000':sum(r_['updates_clip_active_norm_above_1000'] for r_ in ls_),'clip_active_fraction':sum(r_['updates_clip_active_norm_above_1000'] for r_ in ls_)/(EVERY*len(ls_)) if ls_ else None,'median_clip_coefficient':float(np.median([r_['median_clip_coefficient'] for r_ in ls_])) if ls_ else None}
        clipsum[seed]={'overall':cs_['overall'],'by_block':clipblocks,'E0058_overall_for_reference':None}
        e55clip=read(S.r58/f'{seed}/fit/pre_clip_grad_norms.json'); e55n=np.array(e55clip['norms_by_update'],dtype=np.float64); clipsum[seed]['E0058_overall_for_reference']={'median_pre_clip_norm':float(np.median(e55n)),'max_pre_clip_norm':float(e55n.max()),'count_above_1e4':int((e55n>1e4).sum()),'updates_norm_above_10':int((e55n>10).sum()),'updates_clip_active_if_clip_were_1000_norm_above_1000':int((e55n>S_CLIP).sum()),'clip_active_fraction_at_clip_10':float((e55n>10).mean()),'clip_active_fraction_if_clip_were_1000':float((e55n>S_CLIP).mean()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(e55n,[1,50,90,99,99.9,100])]}
        clipsum[seed]['reference_records_overall']={}
        for nm_,rt_ in (('E0061',S.r61),('E0062',S.r62),('E0063',S.r63)):
            nR=np.array(read(rt_/f'{seed}/fit/pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64)
            clipsum[seed]['reference_records_overall'][nm_]={'median_pre_clip_norm':float(np.median(nR)),'max_pre_clip_norm':float(nR.max()),'count_above_1e4':int((nR>1e4).sum()),'updates_norm_above_1000':int((nR>S_CLIP).sum()),'clip_active_fraction_if_clip_were_1000':float((nR>S_CLIP).mean()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(nR,[1,50,90,99,99.9,100])]}
        for nm_,rt_ in (('E0056',S.r56),('E0057',S.r57)):
            sr_=read(rt_/f'{seed}/fit/training_subset_nll.json')
            for a_,b_ in BLOCKS:
                for kd_ in ('raw','ema'):
                    v_=[x for l,x in zip(sr_['looks'],sr_[kd_+'_training_subset_nll_by_look']) if a_<=l<=b_]; blocks[seed][f'{a_}-{b_}'][f'{nm_}_training_subset_nll_{kd_}_median_reference']=float(np.median(v_)) if v_ else None
        tn=read(fitdir/'wide_norm_trajectory.json'); tn55=read(S.r58/f'{seed}/fit/wide_norm_trajectory.json'); pl_=(TOTAL_UPDATES//EVERY)//2
        def trj(nr,ne):
            nr=np.array(nr); ne=np.array(ne)
            return {'raw_norm_at_look_0':float(nr[0]),'raw_norm_at_look_1':float(nr[1]),'raw_norm_at_look_720_update_138240':float(nr[pl_]),'raw_norm_max':float(nr.max()),'raw_norm_max_look':int(nr.argmax()),'raw_norm_at_raw_selected_look':float(nr[loaded['raw']['epoch']]),'raw_norm_final':float(nr[-1]),'ema_norm_at_ema_selected_look':float(ne[loaded['ema']['epoch']]),'ema_norm_final':float(ne[-1]),'raw_norm_every_12_looks':[float(x) for x in nr[::12]],'monotone_nondecreasing_fraction':float(np.mean(np.diff(nr)>=0))}
        norms[seed]={'E0065':{'third_pass':trj(tn['third_raw_norm_by_look'],tn['third_ema_norm_by_look']),'branch_out':trj(tn['branch_out_raw_norm_by_look'],tn['branch_out_ema_norm_by_look']),'second_glob2':trj(tn['second_glob2_raw_norm_by_look'],tn['second_glob2_ema_norm_by_look']),'branch_in':trj(tn['branch_in_raw_norm_by_look'],tn['branch_in_ema_norm_by_look']),'first_glob2':trj(tn['first_glob2_raw_norm_by_look'],tn['first_glob2_ema_norm_by_look']),'branch2_out':trj(tn['branch2_out_raw_norm_by_look'],tn['branch2_out_ema_norm_by_look']),'branch2_in':trj(tn['branch2_in_raw_norm_by_look'],tn['branch2_in_ema_norm_by_look']),'first_glob':trj(tn['first_glob_raw_norm_by_look'],tn['first_glob_ema_norm_by_look']),'second_glob':trj(tn['second_glob_raw_norm_by_look'],tn['second_glob_ema_norm_by_look']),'second_wide':trj(tn['second_wide_raw_norm_by_look'],tn['second_wide_ema_norm_by_look'])},
                     'E0058':{'third_pass':trj(tn55['third_raw_norm_by_look'],tn55['third_ema_norm_by_look']),'branch_out':trj(tn55['branch_out_raw_norm_by_look'],tn55['branch_out_ema_norm_by_look']),'branch_in':trj(tn55['branch_in_raw_norm_by_look'],tn55['branch_in_ema_norm_by_look']),'first_glob':trj(tn55['first_glob_raw_norm_by_look'],tn55['first_glob_ema_norm_by_look']),'second_glob':trj(tn55['second_glob_raw_norm_by_look'],tn55['second_glob_ema_norm_by_look']),'second_wide':trj(tn55['second_wide_raw_norm_by_look'],tn55['second_wide_ema_norm_by_look'])},
                     'third_norm_at_update_24':tn['third_norm_at_update_24'],'branch_out_norm_at_update_24':tn['branch_out_norm_at_update_24'],'second_glob2_norm_at_update_24':tn['second_glob2_norm_at_update_24'],'branch2_out_norm_at_update_24':tn['branch2_out_norm_at_update_24']}
        fc=read(fitdir/'free_f1_curve.json'); f55c=read(S.r58/f'{seed}/fit/free_f1_curve.json'); fc2=fc; assert fc['cutoff']==f55c['cutoff']==LOCK_CUT2[seed] and (SMOKE or fc['looks']==f55c['looks']); curves[seed]={}
        for stname,key in (('raw','raw_mean_dev_free_f1'),('ema','ema_mean_dev_free_f1')):
            v=fc[key]; k=int(np.argmax(v)); sl={}
            for w_ in SLOPE_WINDOWS: sl[f'looks_{w_}_{NLOOK-1}']=dict(zip(('slope_per_10000_updates','points'),f1slope(fc['looks'],v,w_,EVERY)))
            sl2={f'looks_{w_}_{NLOOK-1}':dict(zip(('slope_per_10000_updates','points'),f1slope(fc2['looks'],fc2[key],w_,EVERY))) for w_ in SLOPE_WINDOWS}
            sl55={f'looks_{w_}_{NLOOK-1}':f1slope(f55c['looks'],f55c[key],w_,EVERY)[0] for w_ in SLOPE_WINDOWS}
            curves[seed][stname]={'cutoff':fc['cutoff'],'max_f1':v[k],'look_of_max':fc['looks'][k],'f1_at_last_look':v[-1],'f1_at_look_0':v[0],'points':len(v),'slopes':sl,'E0058_own_curve_slopes_descriptive':sl55,'slopes_at_E0058_recorded_cutoffs':{'cutoff':fc2['cutoff'],'slopes':sl2,'E0065_minus_E0058_slope_same_cutoffs':{k_:(None if sl55[k_] is None or sl2[k_]['slope_per_10000_updates'] is None else sl2[k_]['slope_per_10000_updates']-sl55[k_]) for k_ in sl55},'max_f1':max(fc2[key]),'f1_at_last_look':fc2[key][-1]},'E0058_curve_cutoff_note':'both curves are recorded at E0058 own archived curve cutoffs (0.54 seed 7, 0.64 seed 17), so slopes compare like for like; slopes_at_E0058_recorded_cutoffs duplicates the primary slopes','E0058_curve_cutoff':f55c['cutoff'],'E0058_own_curve_max_f1':max(f55c[key])}
        refslopes={}
        for nm_,rt_,fn_ in (('E0061',S.r61,'free_f1_curve_at_E0058_recorded_cutoffs.json'),('E0062',S.r62,'free_f1_curve.json'),('E0063',S.r63,'free_f1_curve.json')):
            fR=read(rt_/f'{seed}/fit/{fn_}'); refslopes[nm_]={'curve_file':fn_,'cutoff':fR['cutoff'],'raw':{f'looks_{w_}_{NLOOK-1}':f1slope(fR['looks'],fR['raw_mean_dev_free_f1'],w_,EVERY)[0] for w_ in SLOPE_WINDOWS},'ema':{f'looks_{w_}_{NLOOK-1}':f1slope(fR['looks'],fR['ema_mean_dev_free_f1'],w_,EVERY)[0] for w_ in SLOPE_WINDOWS}}
        curves[seed]['reference_records_slopes_descriptive']=refslopes
        fe=read(fitdir/'fit_evidence_before_scoring.json')
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates':TOTAL_UPDATES,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'fit_timing':read(fitdir/'timing.json'),'raw_curve_argmin_epoch':cvC['raw_selected_epoch'],'ema_curve_argmin_epoch':cvC['selected_epoch'],'fit_seconds':fe['fit_seconds'],'cache_build_seconds':fe['cache_build_seconds'],
                                     'identity_checks':ident,'frozen_tensor_checks':C.frozen_log,'nll_blocks':blocks[seed],'free_f1_curve_summary':curves[seed],'norm_summary':norms[seed],'candidate_raw_dev_nll_min':cvC['raw_selected_validation_nll'],'candidate_raw_dev_nll_at_final_look':rC[-1],'candidate_ema_dev_nll_min':cvC['selected_validation_nll'],'preflight':C.pre['locked_reference_replay'],'diagnostics':diag_by_seed[seed],'resumable_end_state_file':'fit'+fs+'/resumable_end_state.pt'}
        baseline.write(summary_path,summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['primary_ema_minus_E0058_ema']
    # descriptive (never used for selection or promotion): additivity and combined-minus-single, at each record's own sealed selected EMA cutoff
    refF={}; e58v={s_:np.array(G[(s_,'E0058_ema')][round(E58_EMA_REF[s_][0]*100)-1],dtype=np.float64) for s_ in SEEDS}; cand_={s_:np.array(F[s_]['ema'],dtype=np.float64) for s_ in SEEDS}
    for nm_,rt_,cut_ in (('E0061',S.r61,E61_CUT),('E0062',S.r62,E62_CUT),('E0063',S.r63,E63_CUT)):
        refF[nm_]={}; smR=read(rt_/'summary.json')['seeds']
        for s_ in SEEDS:
            rowR=smR[str(s_)]['arms']['ema']; assert abs(rowR['threshold']-cut_[s_])<1e-12,(nm_,s_,rowR['threshold'])
            vR=np.array(load_grid(rt_/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy')[round(cut_[s_]*100)-1],dtype=np.float64); assert vR.shape==(64,) and abs(float(vR.mean())-rowR['validation_free_f1'])<=1e-9,(nm_,s_)
            refF[nm_][s_]=vR
    add_={s_:cand_[s_]-(refF['E0061'][s_]+refF['E0062'][s_]+refF['E0063'][s_]-2*e58v[s_]) for s_ in SEEDS}
    summary['descriptive_additivity']={'definition':'combined - (E0061 + E0062 + E0063 - 2 x E0058), per graph, EMA at each record\'s own selected cutoff; graph-paired seed mean; bootstrap over graphs','cutoffs':{'E0061':E61_CUT,'E0062':E62_CUT,'E0063':E63_CUT,'E0065':{str(s_):sel_table[s_]['ema']['cutoff'] for s_ in SEEDS},'E0058':{str(s_):E58_EMA_REF[s_][0] for s_ in SEEDS}},
        'contrast':baseline.bootstrap([add_[s_] for s_ in SEEDS]),'graphs_combined_above_additive_prediction':int((np.mean([add_[s_] for s_ in SEEDS],axis=0)>0).sum()),
        'single_factor_primary_vs_E0058':{nm_:baseline.bootstrap([refF[nm_][s_]-e58v[s_] for s_ in SEEDS]) for nm_ in refF},
        'sum_of_single_factor_mean_deltas':float(sum(np.mean([ (refF[nm_][s_]-e58v[s_]).mean() for s_ in SEEDS]) for nm_ in refF)),'combined_mean_delta':q['mean_delta'],'plan_sum_of_single_factor_primaries':0.004782}
    summary['descriptive_combined_minus_single']={nm_:{'contrast':baseline.bootstrap([cand_[s_]-refF[nm_][s_] for s_ in SEEDS]),'graphs_combined_better_graph_paired':int((np.mean([cand_[s_]-refF[nm_][s_] for s_ in SEEDS],axis=0)>0).sum()),'per_seed_graphs_combined_better':{str(s_):int((cand_[s_]>refF[nm_][s_]).sum()) for s_ in SEEDS}} for nm_ in refF}
    summary['reference_E0058']={'note':'E0058 locked EMA and raw states (control); values from its sealed summary and archive','manifest_sha256':E58_MANIFEST,'runner_sha256':E58_RUNNER_SHA,'ema_checkpoint_sha256':E58_EMA_CK,'raw_checkpoint_sha256':E58_RAW_CK,'ema_refs':{str(k):list(v) for k,v in E58_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E58_RAW_REF.items()},'E0065_primary_ema_minus_E0058_ema':q,'E0065_raw_minus_E0058_raw':summary['paired']['raw_minus_E0058_raw'],'E0065_ema_minus_raw':summary['paired']['ema_minus_raw'],'E0058_own_ema_minus_raw':S.e58sum['paired']['ema_minus_raw']}
    summary['pre_clip_gradient_norm_summary_by_seed']={str(s):clipsum[s] for s in SEEDS}; summary['ablation_details']=abl_detail; summary['E0061_manifest_sha256']=E61_MANIFEST; summary['E0062_manifest_sha256']=E62_MANIFEST; summary['E0063_manifest_sha256']=E63_MANIFEST; summary['E0053_manifest_sha256']=E53_MANIFEST; summary['E0056_manifest_sha256']=E56_MANIFEST; summary['E0057_manifest_sha256']=E57_MANIFEST
    summary['selection_table']={str(s):sel_table[s] for s in SEEDS}
    summary['grid_layout']='each grid_f1_per_graph_99_thresholds.npy is saved as (64 graphs, 99 cutoffs), column j = cutoff (j+1)/100; this is the transpose of the (99,64) layout of the archived E0058 grids, which are also (64,99) (the locked arms were compared to the archive in the archive layout before transposing and are equal exactly)'
    summary['ablation_per_graph_f1_change_ablated_minus_with']={f'{k[0]}/{k[1]}/{k[2]}':{'mean':float(v.mean()),'min':float(v.min()),'max':float(v.max())} for k,v in ablations.items()}
    desc={'split_rng_seed':PERM_SEED,'note':'threshold-only; descriptive, never a decision input; computed from the 99-threshold per-graph grids of the fixed selected states. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    def lockedrow(s_,arm_): return G[(s_,arm_)][round(locked_all[arm_][s_][0]*100)-1]
    locked_all={'E0058_ema':E58_EMA_REF,'E0058_raw':E58_RAW_REF}
    for kind,fn in (('cross_fitted',lambda g: crossfit(g,perm)[0]),('leave_one_out',lambda g: loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in ARMS}
        desc[kind]={'control_recalibrated':{**{f'{arm}_mean_f1':float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in ARMS},'primary_ema_minus_E0058_ema':baseline.bootstrap([per['ema'][s]-per['E0058_ema'][s] for s in SEEDS]),'raw_minus_E0058_raw':baseline.bootstrap([per['raw'][s]-per['E0058_raw'][s] for s in SEEDS]),'ema_minus_raw':baseline.bootstrap([per['ema'][s]-per['raw'][s] for s in SEEDS])},
                    'control_locked':{'E0058_ema_locked_mean_f1':float(np.mean([lockedrow(s,'E0058_ema').mean() for s in SEEDS])),'E0058_raw_locked_mean_f1':float(np.mean([lockedrow(s,'E0058_raw').mean() for s in SEEDS])),'ema_mean_f1':float(np.mean([per['ema'][s].mean() for s in SEEDS])),'raw_mean_f1':float(np.mean([per['raw'][s].mean() for s in SEEDS])),'primary_ema_minus_E0058_ema':baseline.bootstrap([per['ema'][s]-lockedrow(s,'E0058_ema') for s in SEEDS]),'raw_minus_E0058_raw':baseline.bootstrap([per['raw'][s]-lockedrow(s,'E0058_raw') for s in SEEDS])}}
    summary['descriptive_selection_corrected']=desc; summary['nll_blocks_by_seed']={str(s):blocks[s] for s in SEEDS}; summary['free_f1_curve_summary_by_seed']={str(s):curves[s] for s in SEEDS}; summary['norm_summary_by_seed']={str(s):norms[s] for s in SEEDS}
    summary['diagnostics_pooled']={m:{'true_prefix_minus_free_paired_gap':baseline.bootstrap([diag_by_seed[s][m]['prefix']['gap_per_graph'] for s in SEEDS]),'taxonomy_margin_pooled_over_seeds':{k_:qstats(np.concatenate(v_)) for k_,v_ in tax_arrays[m].items()}} for m in ('E0065','E0058')}
    summary['diagnostics_pooled']['gap_E0065_minus_E0058']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0065']['prefix']['gap_per_graph'],diag_by_seed[s]['E0058']['prefix']['gap_per_graph'])] for s in SEEDS])
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=bool(all(summary['seeds'][str(s)]['identity_checks']['all_passed'] for s in SEEDS) and all(v['passed'] for v in eqg.values()) and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in fpg.values()) and all(v['passed'] for k,v in gate.items() if isinstance(v,dict)) and all(read(pdir/str(s)/'optimizer_gate.json')['passed'] for s in SEEDS) and summary['dual_checks_all_passed'] and summary['labelling_confirmed'] and cgate['passed'])
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(summary_path,summary); print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
