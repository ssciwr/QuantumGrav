"""E0069: E0065's recipe (31 tensors, Adam, clip max_norm 1,000, EMA 0.99 from look 0) as a FRESH run of 552,960 updates (looks 0-2,880, every 192 updates) with a RATE WARM START: Adam rate 0.004 for updates 1-69,120 and 0.002 from update 69,121 (set on the single param group right after update 69,120; moments and step counts carry over). Same 6,144-graph pool and per-seed permutation stream as E0065 (updates 1-276,480), E0066 (276,481-552,960) and E0059 (all). Control and matched reference: E0066 EMA (locked); raw secondary: E0066 raw (locked). Selection runs over all 2,881 looks of this record; descriptive half-budget selections over looks 0-1,440.
Built from E0068/run_experiment.py (sha 66e7f3be...) by build_runner.py; model, generators and fresh fit loop are E0065's (as embedded in E0068's gates)."""
import argparse, copy, csv, glob, hashlib, importlib.util, inspect, json, math, multiprocessing, os, shutil, struct, sys, time, types
import torch.nn.functional as F
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

HERE=Path(__file__).resolve().parent
AUDIT=HERE.parents[3]
RUNNER="run_experiment.py"
EXPERIMENT_ID="E0069"; PLAN_SHA="9aa7d1e7b3599dbcabde23d1f82b54dbe70f17c06edddc847e9452eec5ca29cf"; GEN_SHA="d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3"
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
E65_MANIFEST='7174330a4fdfb4e83622addd607d38c93bd0024615e327b316b805e48dc4f75b'; E59_MANIFEST='152e13d3aab9838cd1965f9ea9a8c124e9033360a7f6ac51e3a7c8025cf61b96'
E65_END_SHA={7:'7fc51535b5bc719c9be714e34e8ef45045f6a49f43cd9640f113d4b9488f623e',17:'bcd91b7fbcd005622a82b3ef8ee92c1032919cd56e89632c30acd916004b1886'}
E65_RAW_CK={7:'a0b4c9c3eaa160b7cc2592d146593dd3c3a10b101f3595eff87a4ac4ff235c63',17:'9192a7b341162f0331a3181072adca683d2490d86136339ba149a1a01f1cd838'}; E65_EMA_CK={7:'b8dae9c459382951df37dbcbd98643cd55b11c7ed6239d90b8ab1433cceef223',17:'7fcb48160efc272143cc4bff3c29cecea407c83882a3d85f648c5bccf49f4437'}
E65_RAW_EP={7:1323,17:1414}; E65_EMA_EP={7:1365,17:1436}; E65_RAW_REF={7:(.54,0.9509862987324595),17:(.57,0.9480814253911376)}; E65_EMA_REF={7:(.61,0.9545267969369888),17:(.60,0.9532803604379296)}
E59_EMA_EP={7:2867,17:2873}; E59_EMA_REF={7:(.55,0.9530120650306344),17:(.59,0.9538718666881323)}; E59_TOTAL=552960; E59_SUF='-score-retry-02'
E65_LOOK1440_RAW_HASH_PREFIX={7:'c33870dd',17:'94cb3716'}; E65_LOOKS=1441; SNAP_FRACTIONS=(0.75,0.875)
E66_MANIFEST='019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f'
E66_EMA_CK={7:'a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed',17:'d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe'}; E66_RAW_CK={7:'c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a',17:'c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df'}
E66_EMA_EP={7:2817,17:2837}; E66_RAW_EP={7:2697,17:2877}; E66_EMA_REF={7:(.61,0.9557088660076261),17:(.59,0.9574747271835804)}; E66_RAW_REF={7:(.54,0.9511707602068782),17:(.57,0.9545125095173717)}
E66_TOTAL=552960; E66_FIT_SECONDS=15014.282284167013
E66_TRACE_SHA={7:'0e34396b2a7baa273997994d4d2a559c76e62969ebc45067d1d0b76c99437664',17:'cbfe3b55d048f7fbedfd47d91d3d543897b497fd5f01186a5301085c120ec225'}; E66_PPO_SHA='c0f0c657f5d1f758658a9697e079be25eb3e5256e2eb2370c2819c6b87dc2e02'; E66_RAW_MEAN=0.95284163; E66_EMA_MEAN=0.9565918; RATIO_TOL=1e-5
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
EPOCHS32=1440; E65_TOTAL=276480; LR0=4e-3; LR_LOW=2e-3; SWITCH=69120; LR_LOAD=2e-3; LR_CTL=2e-3; ATOMS=64; EVERY=192; EVERY_GATE=24; BATCH=32; NPOOL33=3072; NPOOL=6144; NPILOT=384; NNEW=2688; NNEW2=3072; SEED02=102688; PASS_BATCHES=192; PASSES=1440; DATA01_MANIFEST="b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e"
SEEDS=(7,17)
REF23={7:(.56,.8632742138579488),17:(.56,.8544828649610281)}
CK23={7:"c78b4d24666529b8cdb9eb1f199e428495a2d81ed9cac18d0e685ce00fce9aee",17:"cff49f0478445fc46e90e7760af67b20ec60d018ab2bdeae8d33040f5eac64f9"}
EP23={7:60,17:59}
DECAY=.99
REF19={7:(.60,.8562337234616280),17:(.57,.8488894598558545)}
CK19={7:"a4fca219ffe42119997d3482191171d15e8fb2691520ed9531e6be70f4ea509c",17:"50c8fab4c429f469a2d04e8c6c683c4a63b8696bf81c8c7c84c450a01cd7416a"}
COEF=.25
PERM_SEED=20261204
BLOCKS=((1320,1440),(2040,2160),(2760,2880)); SLOPE_WINDOWS=(2400,2640)
SMOKE=bool(os.environ.get('E0069_SMOKE'))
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
LOCKED_ARMS=('E0066_raw','E0066_ema')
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
def adam_factory_low(params): return torch.optim.Adam(params,lr=LR_LOW,betas=(.9,.999),eps=1e-8,weight_decay=0)   # the 0.002 comparison copy of the first-update ratio gate and the E0065 look-1 reproduction check
def schedule_lr(update,switch=None):
    """E0069 rate schedule: 0.004 for updates 1..switch, 0.002 from update switch+1 (switch defaults to the module's SWITCH, 69,120; smoke: 384)."""
    switch=SWITCH if switch is None else switch
    return LR0 if update<=switch else LR_LOW
def make_schedule(switch): return lambda u: schedule_lr(u,switch)
def apply_rate(optimizer,lr):
    for g_ in optimizer.param_groups: g_['lr']=lr   # the single param group only; Adam moments and step counts are not touched
def adam_factory_ctl(params): return torch.optim.Adam(params,lr=LR_CTL,betas=(.9,.999),eps=1e-8,weight_decay=0)   # E0055 rebuilt in memory (its own rate), equivalence gate only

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
def fit_pool(S,model,seed,N,total_updates,every,train_fn,val_fn,internal=None,source_state=None,log_every=120,optimizer_factory=None,before_step=None,boundary_check=None,after_step=None,at_end=None,resume=None,clip=None,snap=None,resume_lr=None):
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
    def loop_state():
        if pos<per_pass: nxt=perm[pos*e0002.BATCH:(pos+1)*e0002.BATCH].tolist()
        else: g_=torch.Generator(device='cpu'); g_.set_state(order.get_state()); nxt=torch.randperm(N,generator=g_)[:e0002.BATCH].tolist()   # peek at the next pass without advancing the stream
        return {'order_state':order.get_state().clone(),'pass_idx':pass_idx,'perm':perm.clone(),'pos':pos,'seen':list(seen),'training':list(training),'updates':len(trace),'looks_done':L0+len(rows),'next_batch_indices':nxt}
    if resume:
        optimizer.load_state_dict(resume['adam'])
        if resume_lr is not None:
            for g_ in optimizer.param_groups: g_['lr']=resume_lr   # optional rate override for a resumed segment (unused in E0069: resumed states carry the lr in force for the next update)
        order.set_state(resume['order_state']); pass_idx=resume['pass_idx']; perm=resume['perm'].clone(); pos=resume['pos']; seen=list(resume['seen']); training=list(resume['training'])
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
                if after_step is not None: after_step(len(trace)+1,optimizer)
                trace.append(indices.tolist()); sources.append('M'); training.extend(loss.detach().tolist()); seen.extend(indices.tolist())
                if len(trace)%every==0: look(training); training=[]
                if pos==per_pass: assert sorted(seen)==list(range(N))  # every full pass visits each pool graph exactly once
                if snap is not None and len(trace) in snap: snap[len(trace)](optimizer,params,model,loop_state())   # resumable snapshot at a look/pass boundary, after the look and the pass check
    except BaseException as exc:   # numerical failure or any error inside the fit: preserve what exists, then re-raise (no retry here)
        if internal is not None:
            internal.mkdir(parents=True,exist_ok=True); finite=[bool(np.isfinite(x)) for x in clipnorms[-3:]]
            (internal/'fit_failure.json').write_text(json.dumps({'exception':repr(exc),'updates_completed':len(trace),'looks_completed':L0+len(rows),'last_pre_clip_norms':clipnorms[-5:],'last_pre_clip_norms_finite':finite,'last_look_values':[r[2] for r in rows[-5:]],'nonfinite_parameter_tensors':[n for n,v in model.state_dict().items() if v.is_floating_point() and not bool(torch.isfinite(v).all())],'pre_clip_grad_norms_all':clipnorms},indent=2)+'\n')
        raise
    if at_end is not None: at_end(optimizer,params,model,loop_state())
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
    S.r65=root/'E0065/attempt-01'; reg(S.r65,S.r65/'artifact-manifest.json',E65_MANIFEST,'E0065'); verify(S.r65/'summary.json'); e65_all=read(S.r65/'summary.json'); assert e65_all['all_checks_passed'] is True and e65_all['experiment_id']=='E0065'; S.e65sum=e65_all; S.e65={}; S.e65_ck_sha={}; S.e65_end_sha={}
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E65_RAW_CK,E65_RAW_EP,E65_RAW_REF),('ema',E65_EMA_CK,E65_EMA_EP,E65_EMA_REF)):
            S.e65_ck_sha[(s_,kd_)]=verify(S.r65/f'{s_}/{kd_}/checkpoint.pt'); assert S.e65_ck_sha[(s_,kd_)]==CK_[s_],('E0065 checkpoint',s_,kd_)
            assert load_grid(S.r65/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r65/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e65_all['seeds'][str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,('E0065',kd_,s_); S.e65[(s_,kd_)]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/row_dual_flags.npy',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json',f'{s_}/fit/pre_clip_grad_norm_per_look.json',f'{s_}/fit/wide_norm_trajectory.json',f'{s_}/fit/training_subset_nll.json'): verify(S.r65/rel)
        S.e65_end_sha[s_]=verify(S.r65/f'{s_}/fit/resumable_end_state.pt'); assert S.e65_end_sha[s_]==E65_END_SHA[s_],('E0065 end state',s_)
    assert abs(np.mean([E65_EMA_REF[s][1] for s in SEEDS])-0.9539036)<5e-8 and abs(np.mean([E65_RAW_REF[s][1] for s in SEEDS])-0.9495339)<5e-8
    S.r59=root/'E0059/attempt-01'; reg(S.r59,S.r59/'artifact-manifest.json',E59_MANIFEST,'E0059'); verify(S.r59/'summary-score-retry-02.json'); e59_all=read(S.r59/'summary-score-retry-02.json'); assert e59_all['all_checks_passed'] is True and e59_all['experiment_id']=='E0059'; S.e59sum=e59_all; S.e59={}; S.e59_ck_sha={}
    for s_ in SEEDS:
        S.e59_ck_sha[(s_,'ema')]=verify(S.r59/f'{s_}/ema/checkpoint.pt'); verify(S.r59/f'{s_}/raw/checkpoint.pt')
        for kd_ in ('raw','ema'): assert load_grid(S.r59/f'{s_}/{kd_}{E59_SUF}/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r59/f'{s_}/{kd_}{E59_SUF}/grid_f1_per_graph_99_thresholds.npy')   # E0059's accepted scoring is score-retry-02 (its first score launch failed after writing seed 7's grids only)
        row=e59_all['seeds'][str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(E59_EMA_REF[s_][0],E59_EMA_EP[s_]) and abs(row['validation_free_f1']-E59_EMA_REF[s_][1])<=1e-12,('E0059_ema',s_); S.e59[s_]=row
        for rel in (f'{s_}/per_graph{E59_SUF}.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json',f'{s_}/fit/pre_clip_grad_norm_per_look.json',f'{s_}/fit/wide_norm_trajectory.json',f'{s_}/fit/training_subset_nll.json'): verify(S.r59/rel)
    assert abs(np.mean([E59_EMA_REF[s][1] for s in SEEDS])-0.9534420)<5e-8
    S.r66=root/'E0066/attempt-01'; reg(S.r66,S.r66/'artifact-manifest.json',E66_MANIFEST,'E0066'); verify(S.r66/'summary.json'); e66_all=read(S.r66/'summary.json'); assert e66_all['all_checks_passed'] is True and e66_all['experiment_id']=='E0066'; S.e66sum=e66_all; S.e66={}; S.e66_ck_sha={}
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E66_RAW_CK,E66_RAW_EP,E66_RAW_REF),('ema',E66_EMA_CK,E66_EMA_EP,E66_EMA_REF)):
            S.e66_ck_sha[(s_,kd_)]=verify(S.r66/f'{s_}/{kd_}/checkpoint.pt'); assert S.e66_ck_sha[(s_,kd_)]==CK_[s_],('E0066 checkpoint',s_,kd_)   # the four control checkpoints equal both the plan's digests and E0066's manifest entries
            assert load_grid(S.r66/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r66/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e66_all['seeds'][str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and row['validation_free_f1']==REF_[s_][1],('E0066 per-seed value exactly',kd_,s_); S.e66[(s_,kd_)]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/free_f1_curve_at_E0058_cutoffs.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json',f'{s_}/fit/pre_clip_grad_norm_per_look.json',f'{s_}/fit/wide_norm_trajectory.json',f'{s_}/fit/training_subset_nll.json',f'{s_}/fit/resumable_end_state.pt'): verify(S.r66/rel)
    assert abs(np.mean([E66_EMA_REF[s][1] for s in SEEDS])-E66_EMA_MEAN)<5e-8 and abs(np.mean([E66_RAW_REF[s][1] for s in SEEDS])-E66_RAW_MEAN)<1e-7   # the plan's 0.9528417 is the mean 0.95284163495 rounded up in the 7th decimal; per-seed values are locked exactly
    for s_ in SEEDS:   # plan digests of E0066's archived stream files (the control stream for the E0069 stream gates)
        assert sha(S.r66/f'{s_}/fit/actual_update_trace.json')==E66_TRACE_SHA[s_] and sha(S.r66/f'{s_}/fit/per_pass_orientation.json')==E66_PPO_SHA,('E0066 stream file digests',s_)
    S.r64=root/'E0064/attempt-01'; reg(S.r64,S.r64/'artifact-manifest.json',E64_MANIFEST,'E0064'); verify(S.r64/'summary.json'); e64_all=read(S.r64/'summary.json'); assert e64_all['all_checks_passed'] is True and e64_all['experiment_id']=='E0064'; S.e64sum=e64_all
    for s_ in SEEDS:   # E0064 is consumed only for the descriptive contrast
        row=e64_all['seeds'][str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(E64_EMA_REF[s_][0],E64_EMA_EP[s_]) and abs(row['validation_free_f1']-E64_EMA_REF[s_][1])<=1e-12,('E0064_ema',s_)
        verify(S.r64/f'{s_}/ema/checkpoint.pt'); assert load_grid(S.r64/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r64/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy')
    for s_ in SEEDS:   # archived stream files of E0065 and E0059 (plan digests), listed in their manifests; E0066's per-pass file too
        for r_,tsha,psha in ((S.r65,E65_TRACE_SHA[s_],E65_PPO_SHA),(S.r59,E59_TRACE_SHA[s_],E59_PPO_SHA)):
            verify(r_/f'{s_}/fit/actual_update_trace.json'); verify(r_/f'{s_}/fit/per_pass_orientation.json'); assert sha(r_/f'{s_}/fit/actual_update_trace.json')==tsha and sha(r_/f'{s_}/fit/per_pass_orientation.json')==psha,('stream file digests',r_,s_)
        verify(S.r66/f'{s_}/fit/per_pass_orientation.json')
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
    ck65r=torch.load(S.r65/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck65r['epoch']==E65_RAW_EP[seed] and sha(S.r65/f'{seed}/raw/checkpoint.pt')==E65_RAW_CK[seed]
    ctl65r=createB(); ctl65r.load_state_dict({k:v.clone() for k,v in ck65r['model'].items()},strict=True); ctl65r.eval()
    ck65e=torch.load(S.r65/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck65e['epoch']==E65_EMA_EP[seed] and sha(S.r65/f'{seed}/ema/checkpoint.pt')==E65_EMA_CK[seed]
    ctl65e=createB(); ctl65e.load_state_dict({k:v.clone() for k,v in ck65e['model'].items()},strict=True); ctl65e.eval()
    C.ctl65r,C.ck65r,C.ctl65e,C.ck65e=ctl65r,ck65r,ctl65e,ck65e
    ck66r=torch.load(S.r66/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck66r['epoch']==E66_RAW_EP[seed] and sha(S.r66/f'{seed}/raw/checkpoint.pt')==E66_RAW_CK[seed]
    ctl66r=createB(); ctl66r.load_state_dict({k:v.clone() for k,v in ck66r['model'].items()},strict=True); ctl66r.eval()
    ck66e=torch.load(S.r66/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck66e['epoch']==E66_EMA_EP[seed] and sha(S.r66/f'{seed}/ema/checkpoint.pt')==E66_EMA_CK[seed]
    ctl66e=createB(); ctl66e.load_state_dict({k:v.clone() for k,v in ck66e['model'].items()},strict=True); ctl66e.eval()
    C.ctl66r,C.ck66r,C.ctl66e,C.ck66e=ctl66r,ck66r,ctl66e,ck66e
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
    for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0032_raw',ctl32r,E32_RAW_REF[seed]),('E0032_ema',ctl32e,S.e32_ema_ref[seed][:2]),('E0033_raw',ctl33r,E33_RAW_REF[seed]),('E0038_raw',ctl38r,(S.e38[seed]['threshold'],S.e38[seed]['validation_free_f1'])),('E0042_raw',ctl42r,(S.e42[seed]['threshold'],S.e42[seed]['validation_free_f1'])),('E0044_raw',ctl44r,(S.e44[seed]['threshold'],S.e44[seed]['validation_free_f1'])),('E0047_raw',ctl47r,E47_RAW_REF[seed]),('E0048_raw',ctl48r,E48_RAW_REF[seed]),('E0048_ema',ctl48e,E48_EMA_REF[seed]),('E0050_ema',ctl50e,E50_EMA_REF[seed]),('E0051_raw',ctl51r,E51_RAW_REF[seed]),('E0051_ema',ctl51e,E51_EMA_REF[seed]),('E0052_ema',ctl52e,E52_EMA_REF[seed]),('E0055_raw',ctl55r,E55_RAW_REF[seed]),('E0055_ema',ctl55e,E55_EMA_REF[seed]),('E0058_raw',ctl58r,E58_RAW_REF[seed]),('E0058_ema',ctl58e,E58_EMA_REF[seed]),('E0065_raw',ctl65r,E65_RAW_REF[seed]),('E0065_ema',ctl65e,E65_EMA_REF[seed]),('E0066_raw',ctl66r,E66_RAW_REF[seed]),('E0066_ema',ctl66e,E66_EMA_REF[seed])):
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
    for nm_,mdl_,rt_,thr_,kd_ in (('E0047',ctl47r,S.r47,E47_RAW_REF[seed][0],'raw'),('E0048',ctl48r,S.r48,E48_RAW_REF[seed][0],'raw'),('E0048_ema',ctl48e,S.r48,E48_EMA_REF[seed][0],'ema'),('E0050_ema',ctl50e,S.r50,E50_EMA_REF[seed][0],'ema'),('E0051',ctl51r,S.r51,E51_RAW_REF[seed][0],'raw'),('E0051_ema',ctl51e,S.r51,E51_EMA_REF[seed][0],'ema'),('E0052_ema',ctl52e,S.r52,E52_EMA_REF[seed][0],'ema'),('E0055_raw',ctl55r,S.r55,E55_RAW_REF[seed][0],'raw'),('E0055_ema',ctl55e,S.r55,E55_EMA_REF[seed][0],'ema'),('E0058',ctl58r,S.r58,E58_RAW_REF[seed][0],'raw'),('E0058_ema',ctl58e,S.r58,E58_EMA_REF[seed][0],'ema'),('E0065',ctl65r,S.r65,E65_RAW_REF[seed][0],'raw'),('E0065_ema',ctl65e,S.r65,E65_EMA_REF[seed][0],'ema'),('E0066',ctl66r,S.r66,E66_RAW_REF[seed][0],'raw'),('E0066_ema',ctl66e,S.r66,E66_EMA_REF[seed][0],'ema')):
        with torch.no_grad(): pp_=S.rollout(mdl_,mdl_.residual(encode(mdl_,dev)),thr_)
        ff_=S.metrics(pp_.unsqueeze(1),target)['f1'][:,0].double().numpy(); rr_=read(rt_/f'{seed}/per_graph.json'); ss_=np.array([r[kd_]['matched']['f1'] for r in rr_]); assert np.abs(ff_-ss_).max()<=1e-6
        replay[nm_+('_raw' if kd_=='raw' else '')+'_per_graph_rows_max_abs_diff']=float(np.abs(ff_-ss_).max())
    C.pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'E0032_raw_checkpoint_sha256':E32_RAW_CK[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),
           'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],
           'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'perturbed_cached_vs_uncached_validation_max_abs_error':flags['perturbed_cached_vs_uncached_max_abs'],'state_restored_exactly':flags['restored'],'third_pass_checks':third_flags,'widening_checks':wide_flags,'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,
           'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'E0032_ema_locked':{'threshold':S.e32_ema_ref[seed][0],'f1':S.e32_ema_ref[seed][1],'epoch':S.e32_ema_ref[seed][2]}}
    if caches: C.pre['cache_build_seconds']=C.cache_seconds
    return C

def run_fit(S,C,view,total_updates,rev,internal=None,log_every=0,optimizer_factory=None,track_updates=False,at_end=None,every=EVERY,curve_cut=None,control=False,boundary_check=None,resume=None,sub=False,curve_cut2=None,snap=None,resume_lr=None,switch_at=SWITCH):
    """control=True rebuilds E0058's model (its own start state, 25 tensors) in memory and runs the same loop. resume=a saved resumable end state: the segment continues from it (raw, EMA, Adam, stream generator and position). sub=True records the training-subset NLL at every SUB_EVERY-th look."""
    C.rev=rev; C.flag_log=[]; upd_hashes=[]
    if resume: resume=copy.deepcopy(resume)   # torch's Optimizer.load_state_dict aliases same-dtype state tensors: never let a run mutate the caller's saved state
    cand=C.new_control() if control else C.new_candidate(); names=C.names_ctl if control else C.names
    if resume: cand.load_state_dict({k:v.clone() for k,v in resume['raw'].items()},strict=True)
    ema=EMA(cand,names)
    if resume: ema.ema={k:v.clone() for k,v in resume['ema'].items()}; ema.pending=bool(resume['ema_pending']); ema.updates=int(resume['ema_updates'])
    L0=resume['looks_done'] if resume else 0
    sched=make_schedule(switch_at) if switch_at else None   # None: constant rate of the optimizer factory (comparison runs of the gates)
    seed=C.seed; wide=hasattr(cand,'second_wide'); glob=hasattr(cand,'second_glob'); branch=hasattr(cand,'branch_out'); glob2=hasattr(cand,'second_glob2'); branch2=hasattr(cand,'branch2_out')
    st={'hbest':float('inf'),'hbest_state':None,'hbest_epoch':None,'hrbest':float('inf'),'hrbest_state':None,'hrbest_epoch':None,'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'third_norm':[],'third_norm_ema':[],'wide_norm':[],'wide_norm_ema':[],'first_wide_norm':[],'first_wide_norm_ema':[],'glob_norm':[],'glob_norm_ema':[],'first_glob_norm':[],'first_glob_norm_ema':[],'raw_hash2':[],'third_grad_first':None,'third_norm_u24':None,'wide_grad_u1':None,'wide_grad_u2':None,'wide_norm_u24':None,'glob_grad_u1':None,'glob_grad_u2':None,'glob_norm_u24':None,'state_u1':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None,'f1_looks':[],'f1_raw':[],'f1_ema':[],'branch_out_norm':[],'branch_out_norm_ema':[],'branch_in_norm':[],'branch_in_norm_ema':[],'branch_grad_u1':None,'branch_grad_u2':None,'branch_out_norm_u24':None,'raw_hash_shared':[],'glob2_norm':[],'glob2_norm_ema':[],'first_glob2_norm':[],'first_glob2_norm_ema':[],'glob2_grad_u1':None,'glob2_grad_u2':None,'glob2_norm_u24':None,'branch2_out_norm':[],'branch2_out_norm_ema':[],'branch2_in_norm':[],'branch2_in_norm_ema':[],'branch2_grad_u1':None,'branch2_grad_u2':None,'branch2_out_norm_u24':None,'f1_raw2':[],'f1_ema2':[],'grad_u1_all':None,'sub_looks':[],'sub_raw':[],'sub_ema':[],'end_state':None,'t_val':0.0,'t_f1':0.0,'t_sub':0.0}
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
        if sched is not None: assert all(g_['lr']==sched(n) for g_ in opt.param_groups),('rate in force differs from the schedule',n,[g_['lr'] for g_ in opt.param_groups],sched(n))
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
    def astep(n,opt=None):
        if sched is not None and n==switch_at: apply_rate(opt,sched(n+1))   # the lr in force for the next update is stored in every state saved from here on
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
        if epoch<=HALF_LOOKS and rv<st['hrbest']: st['hrbest']=rv; st['hrbest_epoch']=epoch; st['hrbest_state']={k:v.detach().clone() for k,v in model.state_dict().items()}   # descriptive half-budget selections (looks 0..HALF_LOOKS)
        if epoch<=HALF_LOOKS and value<st['hbest']: st['hbest']=value; st['hbest_epoch']=epoch; st['hbest_state']=ema.state()
        if sub and epoch%SUB_EVERY==0:
            t0_=time.perf_counter(); st['sub_looks'].append(epoch); st['sub_raw'].append(float(C.sub_nll(model).mean())); st['sub_ema'].append(float(ema.evaluate(lambda: C.sub_nll(model)).mean())); st['t_sub']+=time.perf_counter()-t0_
        if epoch==0: assert torch.equal(rvec,vec)
        if scorer is not None and epoch%CURVE_STEP==0:
            st['f1_looks'].append(epoch); st['f1_raw'].append(f1_of(model.state_dict())); st['f1_ema'].append(f1_of(ema.state()))
            if curve_cut2 is not None: st['f1_raw2'].append(f1_of(model.state_dict(),curve_cut2)); st['f1_ema2'].append(f1_of(ema.state(),curve_cut2))
        return vec
    lrlog=LRLog()
    def make_state(opt,model,loop):
        ema.sync()   # a no-op after a look boundary; otherwise applies the pending lazy update so the saved EMA is current
        return {'raw':{k:v.detach().clone() for k,v in model.state_dict().items()},'ema':{k:v.detach().clone() for k,v in ema.ema.items()},'ema_pending':bool(ema.pending),'ema_updates':int(ema.updates),'adam':copy.deepcopy(opt.state_dict()),**loop,'global_rng_state':torch.get_rng_state().clone()}
    def at_end_w(opt,params,model,loop):
        st['end_state']=make_state(opt,model,loop)
        if at_end is not None: at_end(opt,params,model)
    snap_w={u_:(lambda opt,params,model,loop,u_=u_: snap[u_](make_state(opt,model,loop))) for u_ in (snap or {})}
    with lrlog: result,trace,sources,rows=fit_pool(S,cand,seed,view.N,total_updates,every,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in cand.state_dict().items()},log_every=log_every,optimizer_factory=optimizer_factory,before_step=bstep,after_step=astep,at_end=at_end_w,boundary_check=boundary_check,resume=resume,clip=(CLIP_CTL if control else S_CLIP),snap=snap_w or None,resume_lr=resume_lr)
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

def e65_ref(S,seed):
    """E0065's sealed curves (looks 0-1,440), verified against its manifest."""
    base=S.r65/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'cv':cv}
    assert len(ref['rnll'])==E65_LOOKS and len(ref['hashes'])==E65_LOOKS and len(ref['enll'])==E65_LOOKS
    return ref

def e66_trace_segment(S,seed,lo,hi):
    """E0066's archived batch trace for updates lo+1..hi (global update numbers, lo>=E65_TOTAL) as an int array plus its orientation string (E0066's files cover updates 276,481-552,960 only)."""
    base=S.r66/str(seed)/'fit'; t=read(base/'actual_update_trace.json'); assert t['first_update']==E65_TOTAL+1 and t['optimizer_steps_in_segment']==E66_TOTAL-E65_TOTAL
    arr=np.array(t['batches'][lo-E65_TOTAL:hi-E65_TOTAL],dtype=np.int64); del t
    sl=read(base/'batch_source_log.json'); assert sl['first_update']==E65_TOTAL+1; return arr,sl['sources_by_update'][lo-E65_TOTAL:hi-E65_TOTAL]
def e59_trace_segment(S,seed,lo,hi):
    """E0059's archived batch trace for updates lo+1..hi (0-based slice [lo:hi]) as an int array, plus its orientation string for the same updates. Parses the whole archived file and keeps only the slice."""
    base=S.r59/str(seed)/'fit'
    tr=read(base/'actual_update_trace.json')['batches']; assert len(tr)==E59_TOTAL
    arr=np.array(tr[lo:hi],dtype=np.int64); del tr
    src=read(base/'batch_source_log.json')['sources_by_update']; assert len(src)==E59_TOTAL
    return arr,src[lo:hi]

def e65_trace_segment(S,seed,lo,hi):
    """E0065's archived batch trace for updates lo+1..hi (0-based slice [lo:hi]) as an int array, plus its orientation string for the same updates (E0065's files cover updates 1-276,480)."""
    base=S.r65/str(seed)/'fit'
    tr=read(base/'actual_update_trace.json')['batches']; assert len(tr)==E65_TOTAL
    arr=np.array(tr[lo:hi],dtype=np.int64); del tr
    src=read(base/'batch_source_log.json')['sources_by_update']; assert len(src)==E65_TOTAL
    return arr,src[lo:hi]

def start_identity_gate(S,C):
    """Start-identity gate: the freshly built model's look-0 raw state hashes to E0065's archived look-0 raw hash and its look-0 EMA and raw development NLL equal E0065's bitwise; the global RNG state is recorded (E0065's end state differs from E0066's, so training consumes global RNG and no start-state comparison is possible; the look-1 reproduction in the ratio gate is the substantive check); frozen tensors."""
    seed=C.seed; r65=e65_ref(S,seed); names=C.names
    model=C.new_candidate(); model.eval()
    raw_hash=state_hash(model.state_dict())
    rawvec=C.validation(model); ema=EMA(model,names); ema.start(); emavec=ema.evaluate(lambda: C.validation(model))
    rng_now=torch.get_rng_state().clone()
    es65=torch.load(S.r65/f'{seed}/fit/resumable_end_state.pt',weights_only=True,map_location='cpu'); assert sha(S.r65/f'{seed}/fit/resumable_end_state.pt')==E65_END_SHA[seed]
    chk={'raw_state_sha256':raw_hash,'raw_state_sha256_equals_E0065_archived_look_0':raw_hash==r65['hashes'][0],'raw_state_sha256_equals_plan_constant':raw_hash==E65_LOOK0_RAW_HASH[seed],
         'raw_nll':rawvec.mean().item(),'ema_nll':emavec.mean().item(),'E0065_look_0_raw_nll':r65['rnll'][0],'E0065_look_0_ema_nll':r65['enll'][0],
         'raw_nll_equals_E0065_look_0_bitwise':rawvec.mean().item()==r65['rnll'][0],'ema_nll_equals_E0065_look_0_bitwise':emavec.mean().item()==r65['enll'][0],'raw_and_ema_nll_equal_plan_constant':rawvec.mean().item()==E65_LOOK0_NLL[seed]==emavec.mean().item(),
         'informational_global_rng_state_equals_E0065_end_state_global_rng_state_not_a_valid_test_because_training_consumes_global_rng':str(bool(torch.equal(rng_now,es65['global_rng_state']))),
         'decoder_and_frozen_tensors_equal_E0019_start':bool(C.frozen_equal(model.state_dict(),'E0069_start')),'candidate_has_31_trainable_tensors':len(names)==NPARAMS==31,
         'start_state_equals_C_src_exactly':all(torch.equal(model.state_dict()[k],v) for k,v in C.src.items())}
    chk['passed']=bool(all(v for k,v in chk.items() if isinstance(v,bool))); chk['seed']=seed
    return chk

def first_update_ratio_gate(S,C):
    """First-update ratio gate: from the fresh state take update 1 twice on its scheduled batch, once at 0.004 (the E0069 setting) and once, on a separate copy, at 0.002 (E0065's rate). The Adam moments and step counts after the step must be bitwise equal; for every trainable tensor the parameter change at 0.004 must be 2.0 times the change at 0.002 within relative 1e-5 plus the rounding of the add (one float32 ulp of the parameter, E0069's tolerance). Also records (informational) whether the 0.002 run reproduces E0065's archived look-1 state (E0065's archive holds no update-1 state)."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view
    R1=run_fit(S,C,view,1,zero,optimizer_factory=adam_factory,every=1,switch_at=None)
    R2=run_fit(S,C,view,1,zero,optimizer_factory=adam_factory_low,every=1,switch_at=None)
    e1,e2=R1.st['end_state'],R2.st['end_state']; ad1,ad2=e1['adam'],e2['adam']; start=R1.st['epoch0_state']
    mom_eq=set(ad1['state'])==set(ad2['state']) and len(ad1['state'])==NPARAMS and all(set(ad1['state'][k])==set(ad2['state'][k]) and all(torch.equal(ad1['state'][k][n],ad2['state'][k][n]) for n in ad1['state'][k]) for k in ad1['state'])
    steps1=sorted({int(v['step']) for v in ad1['state'].values()}); steps2=sorted({int(v['step']) for v in ad2['state'].values()})
    per={}; worst_l2=0.0; worst_ratio=0.0; all_ok=True
    for n in C.names:
        p0=start[n].double(); p1=e1['raw'][n].double(); p2=e2['raw'][n].double(); d1=p1-p0; d2=p2-p0
        dev=(d1-2.0*d2).abs(); bound=RATIO_TOL*d1.abs()+2.0**-23*torch.maximum(p0.abs(),torch.maximum(p1.abs(),p2.abs()))
        l2=float(torch.linalg.norm(d1-2.0*d2)/torch.linalg.norm(d1)) if float(torch.linalg.norm(d1))>0 else 0.0
        r=float((dev/bound.clamp_min(1e-300)).max()); ok=bool((dev<=bound).all())
        per[n]={'relative_l2_deviation':l2,'max_deviation_over_bound':r,'within_bound':ok,'max_abs_change_at_0.004':float(d1.abs().max()),'elements_with_nonzero_change':int((d1!=0).sum().item()),'numel':int(d1.numel())}; worst_l2=max(worst_l2,l2); worst_ratio=max(worst_ratio,r); all_ok&=ok
    pg1,pg2=ad1['param_groups'],ad2['param_groups']
    # informational: does the 0.002 path from the fresh start reproduce E0065's archived look-1 (update 192) state bitwise?
    r65=e65_ref(S,C.seed); R3=run_fit(S,C,view,EVERY,zero,optimizer_factory=adam_factory_low,every=EVERY,switch_at=None)
    repro={'raw_state_sha256_at_update_192_equals_E0065_look_1':R3.st['raw_hash'][1]==r65['hashes'][1],'raw_nll_equals_E0065_look_1':R3.st['rcurve'][1]==r65['rnll'][1],'ema_nll_equals_E0065_look_1':R3.st['curve'][1]==r65['enll'][1],'batches_equal_E0065_trace_updates_1_192':bool(np.array_equal(np.array(R3.trace,dtype=np.int64),e65_trace_segment(S,C.seed,0,EVERY)[0]))}
    chk={'adam_moments_and_step_counts_bitwise_equal_between_the_two_rates':bool(mom_eq),'adam_step_counts_1_both':steps1==[1]==steps2,
         'lr_log_0.004_and_0.002':R1.lrlog.lrs==[[LR0]] and R2.lrlog.lrs==[[LR_LOW]],'optimizer_one_group_31_tensors_lr_0.004_zero_decay_betas_eps_unchanged':len(pg1)==1 and len(pg1[0]['params'])==31 and pg1[0]['lr']==LR0 and pg1[0]['weight_decay']==0 and tuple(pg1[0]['betas'])==(.9,.999) and pg1[0]['eps']==1e-8,
         'comparison_copy_group_lr_0.002':len(pg2)==1 and pg2[0]['lr']==LR_LOW,'clip_max_norm_1000_both':R1.result['clip_max_norm_used']==1000==R2.result['clip_max_norm_used'],
         'same_scheduled_batch_equal_E0065_trace_update_1':R1.trace[-1]==R2.trace[-1]==e65_trace_segment(S,C.seed,0,1)[0][0].tolist(),'pre_clip_grad_norm_bitwise_equal':R1.result['pre_clip_grad_norms']==R2.result['pre_clip_grad_norms'],
         'E0065_look_1_raw_hash_and_nll_reproduced_at_0.002':bool(repro['raw_state_sha256_at_update_192_equals_E0065_look_1'] and repro['raw_nll_equals_E0065_look_1'] and repro['ema_nll_equals_E0065_look_1'] and repro['batches_equal_E0065_trace_updates_1_192']),
         'parameter_change_ratio_2.0_within_1e-5_plus_add_rounding_all_tensors':bool(all_ok),'frozen_tensors_unchanged':all(torch.equal(e1['raw'][k],start[k]) for k in start if k not in C.names)}
    chk['passed']=all(chk.values()); chk['seed']=C.seed; chk['max_relative_l2_deviation_over_tensors']=worst_l2; chk['max_deviation_over_bound_over_tensors']=worst_ratio; chk['tolerance_relative']=RATIO_TOL
    chk['E0065_state_after_update_1_check']={'performed':False,'reason':'E0065 archives no update-1 state and its runner cannot be rebuilt in memory without its own setup and launch snapshot; instead the 0.002 path was compared with E0065 archived look-1 (update 192) raw hash and NLL (informational, below)'}
    chk['E0065_look_1_reproduction_at_0.002_informational']=repro; chk['per_tensor']=per
    return chk

def rate_switch_gate(S,C):
    """Rate-switch gate: (1) the schedule function returns 0.004 for update 69,120 and 0.002 for update 69,121 (tested at the real boundary); (2) in a short in-memory run the optimizer lr after the switch is exactly 0.002 and the switch leaves the Adam moments, step counts and parameters untouched (compared with an otherwise identical run without the switch); (3) the per-update lr log is 0.004 up to the switch and 0.002 after."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; sw=4
    Ra=run_fit(S,C,view,sw,zero,optimizer_factory=adam_factory,every=sw,switch_at=sw)   # switch applied right after update 4
    Rb=run_fit(S,C,view,sw,zero,optimizer_factory=adam_factory,every=sw,switch_at=None)  # same 4 updates, no switch
    Rc=run_fit(S,C,view,2*sw,zero,optimizer_factory=adam_factory,every=sw,switch_at=sw)
    ea,eb,ec=Ra.st['end_state'],Rb.st['end_state'],Rc.st['end_state']
    def adam_state_eq(x,y):
        sx,sy=x['state'],y['state']; return set(sx)==set(sy) and all(set(sx[k])==set(sy[k]) and all(torch.equal(sx[k][n],sy[k][n]) for n in sx[k]) for k in sx)
    chk={'schedule_update_69120_is_0.004':schedule_lr(69120,69120)==4e-3,'schedule_update_69121_is_0.002':schedule_lr(69121,69120)==2e-3,'schedule_update_1_is_0.004_and_last_is_0.002':schedule_lr(1,69120)==4e-3 and schedule_lr(552960,69120)==2e-3,
         'module_constants_real_boundary_69120_and_rates':(LR0,LR_LOW)==(4e-3,2e-3) and (SWITCH==69120 or SMOKE),
         'lr_after_switch_exactly_0.002_in_saved_state':sorted({g['lr'] for g in ea['adam']['param_groups']})==[2e-3],'lr_without_switch_stays_0.004':sorted({g['lr'] for g in eb['adam']['param_groups']})==[4e-3],
         'switch_leaves_adam_moments_and_step_counts_untouched':adam_state_eq(ea['adam'],eb['adam']) and sorted({int(v['step']) for v in ea['adam']['state'].values()})==[sw],
         'switch_leaves_parameters_and_ema_untouched':all(torch.equal(ea['raw'][k],eb['raw'][k]) for k in ea['raw']) and all(torch.equal(ea['ema'][k],eb['ema'][k]) for k in ea['ema']),
         'lr_log_0.004_before_and_0.002_after':Rc.lrlog.lrs==[[4e-3]]*sw+[[2e-3]]*sw and Ra.lrlog.lrs==[[4e-3]]*sw,'one_group_zero_decay':Rc.lrlog.groups=={1} and all(x==[0] for x in Rc.lrlog.wds),
         'lr_in_force_for_next_update_stored_in_state_at_switch':ea['adam']['param_groups'][0]['lr']==schedule_lr(sw+1,sw),'step_counts_after_8_updates':sorted({int(v['step']) for v in ec['adam']['state'].values()})==[2*sw]}
    chk['passed']=all(chk.values()); chk['seed']=C.seed
    return chk

def resume_gate(S,C,odir):
    """Resume-equality gate from the fresh start, straddling a rate switch: 192 continuous updates (switch after update 96) against 96 updates, resumable state saved to disk and reloaded (weights_only), 96 more. Raw, EMA, Adam state including lr, stream generator state, permutation, position and next-batch indices must be bitwise equal. The batch trace and orientation of the 192 updates must also equal E0065's and E0059's archives. Also records whether training consumes the global RNG."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view; SW=96
    rng_before=torch.get_rng_state().clone()
    A=run_fit(S,C,view,192,zero,optimizer_factory=adam_factory,every=192,switch_at=SW)
    rng_after=torch.get_rng_state().clone()
    B1=run_fit(S,C,view,96,zero,optimizer_factory=adam_factory,every=96,switch_at=SW)
    path=odir/'resume_gate_state_96.pt'; torch.save(B1.st['end_state'],path); reloaded=torch.load(path,weights_only=True,map_location='cpu')
    B2=run_fit(S,C,view,192,zero,optimizer_factory=adam_factory,every=96,resume=reloaded,switch_at=SW)
    a,b=A.st['end_state'],B2.st['end_state']
    def teq(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
    def adam_eq(x,y):
        sx,sy=x['state'],y['state']
        return set(sx)==set(sy) and all(set(sx[k])==set(sy[k]) and all(torch.equal(sx[k][n],sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups']==y['param_groups']
    t59,s59=e59_trace_segment(S,C.seed,0,192); t65,s65=e65_trace_segment(S,C.seed,0,192)
    atr=np.array(A.trace,dtype=np.int64); srcA=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags)
    chk={'raw_state_bitwise_equal':teq(a['raw'],b['raw']),'ema_state_bitwise_equal':teq(a['ema'],b['ema']),'ema_pending_and_update_count_equal':(a['ema_pending'],a['ema_updates'])==(b['ema_pending'],b['ema_updates']),'adam_state_bitwise_equal_including_lr':adam_eq(a['adam'],b['adam']),
         'adam_step_counts_equal_192':sorted({int(v['step']) for v in a['adam']['state'].values()})==[192]==sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'next_batch_indices_equal':a['next_batch_indices']==b['next_batch_indices'],'stream_generator_state_equal':bool(torch.equal(a['order_state'],b['order_state'])),'pass_position_equal':(a['pass_idx'],a['pos'],a['updates'])==(b['pass_idx'],b['pos'],b['updates']) and b['looks_done']==a['looks_done']+1,'current_pass_permutation_equal':bool(torch.equal(a['perm'],b['perm'])),
         'second_half_batches_equal':A.trace[96:192]==B2.trace[96:192],'second_half_orientation_equal':bool(np.array_equal(A.flags[96:192],B2.flags)),'final_look_ema_nll_equal':A.st['curve'][-1]==B2.st['curve'][-1],'final_look_raw_nll_equal':A.st['rcurve'][-1]==B2.st['rcurve'][-1],
         'saved_state_reloaded_with_weights_only':True,'segment_one_updates_96_and_second_segment_updates_96':B1.result['optimizer_steps']==96 and B2.result['optimizer_steps']==192 and len(B2.flags)==96,
         'stream_updates_1_to_192_equal_E0059_archived_trace':bool(np.array_equal(atr,t59)),'orientation_updates_1_to_192_equal_E0059_archived_log':srcA==s59 and srcA=='O'*192,'stream_updates_1_to_192_equal_E0065_archived_trace':bool(np.array_equal(atr,t65)),'orientation_updates_1_to_192_equal_E0065_archived_log':srcA==s65,
         'lr_0.004_for_updates_1_to_96_and_0.002_for_97_to_192_continuous':A.lrlog.lrs==[[LR0]]*96+[[LR_LOW]]*96,'lr_resumed_segments_0.004_then_0.002':B1.lrlog.lrs==[[LR0]]*96 and B2.lrlog.lrs==[[LR_LOW]]*96,'lr_stored_in_both_final_states_0.002':sorted({g['lr'] for g in a['adam']['param_groups']})==[LR_LOW]==sorted({g['lr'] for g in b['adam']['param_groups']}),
         'saved_state_at_switch_stores_lr_in_force_for_next_update_0.002':reloaded['adam']['param_groups'][0]['lr']==LR_LOW,
         'informational_training_consumes_global_rng_in_192_updates':str(not bool(torch.equal(rng_before,rng_after))),
         'looks_labelled_1_in_continuous_run':a['looks_done']==2}
    chk['passed']=all(chk.values()); chk['seed']=C.seed; chk['next_batch_indices']=a['next_batch_indices'][:8]; chk['global_rng_state_equal_informational']=bool(torch.equal(a['global_rng_state'],b['global_rng_state'])); chk['state_file']=path.name
    chk['continuous_192_update_seconds_incl_one_look']=A.result['seconds']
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
    """Replay of the E0066 and E0065 raw and EMA 99-threshold grids against their archives (process pool first, sequential fallback). bench is unused (kept for the call signature)."""
    target=S.target; info={'seed':C.seed,'workers':workers}; gp={}; arch={}; models={'E0066_raw':(C.ctl66r,S.r66,'raw'),'E0066_ema':(C.ctl66e,S.r66,'ema'),'E0065_raw':(C.ctl65r,S.r65,'raw'),'E0065_ema':(C.ctl65e,S.r65,'ema')}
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

def tcurve(p):
    res=[]
    with open(p) as fh:
        for r in csv.DictReader(fh): res.append(float(r['mean_train_nll_during_updates']) if r['mean_train_nll_during_updates']!='' else float('nan'))
    return res

def f1slope(looks,vals,first,upd,last=None):
    """OLS slope of the descriptive free-F1 curve against update count over first <= look <= last, per 10,000 updates (None if fewer than 2 points)."""
    sel=[(l,v) for l,v in zip(looks,vals) if l>=first and (last is None or l<=last)]
    if len(sel)<2: return None,len(sel)
    xs=np.array([l*upd for l,_ in sel],dtype=np.float64); ys=np.array([v for _,v in sel],dtype=np.float64)
    return float(np.polyfit(xs,ys,1)[0]*10000),int(len(xs))

def jnum(x):
    """JSON-safe float (None for NaN)."""
    x=float(x); return None if x!=x else x

def med(c,a_,b_):
    v=[x for x in c[a_:b_+1] if x==x]
    return float(np.median(v)) if (b_<len(c) and v) else None

def smed(looks,vals,a_,b_):
    v=[x for l,x in zip(looks,vals) if a_<=l<=b_]
    return float(np.median(v)) if v else None

def seg_states_equal(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)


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
        lg={}; fg={}; pg={}; rgt={}; rsw={}; bench=None
        for seed in SEEDS:
            (pdir/str(seed)).mkdir(exist_ok=True); C=seed_ctx(S,seed,True); baseline.write(pdir/str(seed)/'preflight.json',C.pre); print('seed',seed,'preflight checks passed; caches',round(C.cache_seconds,1),'s',flush=True)
            candidate=C.new_candidate(); names=[n for n,_ in candidate.named_parameters() if n.startswith(S.trainable)]; params=[p for n,p in candidate.named_parameters() if n.startswith(S.trainable)]
            assert names==C.names and set(names) and all(torch.equal(candidate.state_dict()[k],C.src[k]) for k in C.src)
            probe_opt=adam_factory(params); e38names=[n for n,_ in C.reference.named_parameters() if n.startswith(S.trainable)]
            opt_gate={'candidate_start_exact':True,'trainable_parameter_names':names,'one_group':len(probe_opt.param_groups)==1,'all_and_only_trainable_parameters':len(probe_opt.param_groups[0]['params'])==len(params) and all(a is b for a,b in zip(probe_opt.param_groups[0]['params'],params)),'e0038_trainable_names':e38names,'contains_every_E0044_trainable_plus_nine_wide_glob_glob2_plus_three_branch_plus_three_branch2':set(names)==set(e38names)|{THIRD}|set(ALLNEW)|set(BRANCH_NAMES)|set(BRANCH2_NAMES) and len(names)==len(e38names)+1+len(ALLNEW)+len(BRANCH_NAMES)+len(BRANCH2_NAMES)==NPARAMS==31,'trainable_tensors_31_in_group_of_31':len(names)==31 and len(probe_opt.param_groups[0]['params'])==31,'clip_max_norm_candidate':S_CLIP,'clip_max_norm_control_in_memory':CLIP_CTL,'clip_max_norm_is_1000':S_CLIP==1000,'clip_norm_type':2.0,'clip_applied_to_the_same_parameter_list_as_the_optimizer_group':True,'second_glob2_shape_16x144_all_zero_no_bias':tuple(candidate.second_glob2.weight.shape)==(16,144) and not bool(candidate.second_glob2.weight.any()) and candidate.second_glob2.bias is None,'first_glob2_shapes_48x21_48':[tuple(candidate.first_glob2.weight.shape),tuple(candidate.first_glob2.bias.shape)]==[(48,21),(48,)],'glob2_input_width_equals_first_glob_and_is_21':candidate.first_glob2.in_features==candidate.first_glob.in_features==21,'first_glob2_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.first_glob2.weight,candidate.first_glob2.bias),glob_init(seed,GLOB2_SEED0))),'first_glob2_generator_seed':GLOB2_SEED0+seed,'glob2_new_value_count':int(candidate.first_glob2.weight.numel()+candidate.first_glob2.bias.numel()+candidate.second_glob2.weight.numel()),'glob2_new_value_count_is_3360':int(candidate.first_glob2.weight.numel()+candidate.first_glob2.bias.numel()+candidate.second_glob2.weight.numel())==3360,'glob2_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.first_glob2.weight,candidate.first_glob2.bias,candidate.second_glob2.weight)),'branch2_in_shapes_32xd_32':[tuple(candidate.branch2_in.weight.shape),tuple(candidate.branch2_in.bias.shape)]==[(BRANCH_HID,48),(BRANCH_HID,)] and candidate.mlp[0].in_features==48,'branch2_out_shape_1x32_all_zero':tuple(candidate.branch2_out.shape)==(1,BRANCH_HID) and not bool(candidate.branch2_out.any()),'branch2_in_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.branch2_in.weight,candidate.branch2_in.bias),branch2_init(seed,48))),'branch2_generator_seed':BRANCH2_SEED0+seed,'branch2_new_value_count_is_1600':int(candidate.branch2_in.weight.numel()+candidate.branch2_in.bias.numel()+candidate.branch2_out.numel())==1600,'branch2_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.branch2_in.weight,candidate.branch2_in.bias,candidate.branch2_out)),'trainable_tensor_count':len(names),'second_wide_shape_16x144_all_zero':tuple(candidate.second_wide.weight.shape)==(16,144) and not bool(candidate.second_wide.weight.any()),'first_wide_shapes_48x15_48':[tuple(candidate.first_wide.weight.shape),tuple(candidate.first_wide.bias.shape)]==[(48,15),(48,)],'first_wide_equals_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.first_wide.weight,candidate.first_wide.bias),wide_init(seed))),
                'second_glob_shape_16x144_all_zero':tuple(candidate.second_glob.weight.shape)==(16,144) and not bool(candidate.second_glob.weight.any()) and candidate.second_glob.bias is None,'first_glob_shapes_48x21_48':[tuple(candidate.first_glob.weight.shape),tuple(candidate.first_glob.bias.shape)]==[(48,21),(48,)],'first_glob_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.first_glob.weight,candidate.first_glob.bias),glob_init(seed))),'first_glob_generator_seed':GLOB_SEED0+seed,'new_value_count':int(candidate.first_glob.weight.numel()+candidate.first_glob.bias.numel()+candidate.second_glob.weight.numel()),'new_value_count_is_3360':int(candidate.first_glob.weight.numel()+candidate.first_glob.bias.numel()+candidate.second_glob.weight.numel())==3360,'branch_in_shapes_32xd_32':[tuple(candidate.branch_in.weight.shape),tuple(candidate.branch_in.bias.shape)]==[(BRANCH_HID,candidate.mlp[0].in_features),(BRANCH_HID,)],'branch_input_width_d':candidate.mlp[0].in_features,'branch_out_shape_1x32_all_zero':tuple(candidate.branch_out.shape)==(1,BRANCH_HID) and not bool(candidate.branch_out.any()),'branch_in_equals_own_generator_draw':all(torch.equal(a_.detach(),b_) for a_,b_ in zip((candidate.branch_in.weight,candidate.branch_in.bias),branch_init(seed,candidate.mlp[0].in_features))),'branch_generator_seed':BRANCH_SEED0+seed,'branch_new_value_count':int(candidate.branch_in.weight.numel()+candidate.branch_in.bias.numel()+candidate.branch_out.numel()),'branch_new_value_count_is_32d_plus_64':int(candidate.branch_in.weight.numel()+candidate.branch_in.bias.numel()+candidate.branch_out.numel())==32*candidate.mlp[0].in_features+64,'branch_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.branch_in.weight,candidate.branch_in.bias,candidate.branch_out)),
                'wide_tensors_in_single_group':all(any(p_ is q_ for q_ in probe_opt.param_groups[0]['params']) for p_ in (candidate.first_wide.weight,candidate.first_wide.bias,candidate.second_wide.weight,candidate.first_glob.weight,candidate.first_glob.bias,candidate.second_glob.weight)),'third_shape_16x32_all_zero':tuple(candidate.second.neighbor_residual_third.shape)==(16,32) and not bool(candidate.second.neighbor_residual_third.any()),'third_parameter_count':int(candidate.second.neighbor_residual_third.numel()),'third_in_single_group':any(p is candidate.second.neighbor_residual_third for p in probe_opt.param_groups[0]['params']),'optimizer':type(probe_opt).__name__,'lr':probe_opt.param_groups[0]['lr'],'weight_decay':probe_opt.param_groups[0]['weight_decay'],'betas':list(probe_opt.param_groups[0]['betas']),'eps':probe_opt.param_groups[0]['eps']}
            opt_gate['passed']=all(opt_gate[k] for k in ('candidate_start_exact','one_group','all_and_only_trainable_parameters','contains_every_E0044_trainable_plus_nine_wide_glob_glob2_plus_three_branch_plus_three_branch2','trainable_tensors_31_in_group_of_31','clip_max_norm_is_1000','second_glob2_shape_16x144_all_zero_no_bias','first_glob2_shapes_48x21_48','glob2_input_width_equals_first_glob_and_is_21','first_glob2_equals_own_generator_draw','glob2_new_value_count_is_3360','glob2_tensors_in_single_group','branch2_in_shapes_32xd_32','branch2_out_shape_1x32_all_zero','branch2_in_equals_own_generator_draw','branch2_new_value_count_is_1600','branch2_tensors_in_single_group','branch_in_shapes_32xd_32','branch_out_shape_1x32_all_zero','branch_in_equals_own_generator_draw','branch_new_value_count_is_32d_plus_64','branch_tensors_in_single_group','second_wide_shape_16x144_all_zero','first_wide_shapes_48x15_48','first_wide_equals_generator_draw','second_glob_shape_16x144_all_zero','first_glob_shapes_48x21_48','first_glob_equals_own_generator_draw','new_value_count_is_3360','wide_tensors_in_single_group','third_shape_16x32_all_zero','third_in_single_group')) and opt_gate['lr']==LR0 and opt_gate['weight_decay']==0 and opt_gate['optimizer']=='Adam' and opt_gate['betas']==[.9,.999] and opt_gate['eps']==1e-8
            baseline.write(pdir/str(seed)/'optimizer_gate.json',opt_gate); assert opt_gate['passed'],opt_gate
            lg[seed]=start_identity_gate(S,C); print('start-identity gate seed',seed,lg[seed]['passed'],flush=True)
            if not lg[seed]['passed']: baseline.write(pdir/'start_identity_gate.json',{str(k):v for k,v in lg.items()}); raise SystemExit('START IDENTITY GATE FAILED '+json.dumps({k:v for k,v in lg[seed].items() if v is False or k=='passed'}))
            frg=first_update_ratio_gate(S,C); baseline.write(pdir/str(seed)/'first_update_ratio_gate.json',frg); print('first-update ratio gate seed',seed,frg['passed'],'max rel L2 dev',frg['max_relative_l2_deviation_over_tensors'],'max dev/bound',frg['max_deviation_over_bound_over_tensors'],'E0065 look-1 reproduction (informational)',frg['E0065_look_1_reproduction_at_0.002_informational'],flush=True)
            if not frg['passed']: raise SystemExit('FIRST UPDATE RATIO GATE FAILED '+json.dumps({k:v for k,v in frg.items() if k not in ('per_tensor',) and (v is False or k=='passed')}))
            rsw[seed]=rate_switch_gate(S,C); baseline.write(pdir/'rate_switch_gate.json',{str(k):v for k,v in rsw.items()}); print('rate-switch gate seed',seed,rsw[seed]['passed'],flush=True)
            if not rsw[seed]['passed']: raise SystemExit('RATE SWITCH GATE FAILED '+json.dumps({k:v for k,v in rsw[seed].items() if v is False or k=='passed'}))
            rgt[seed]=resume_gate(S,C,pdir/str(seed)); baseline.write(pdir/'resume_gate.json',{str(k):v for k,v in rgt.items()}); print('resume-equality gate (from the fresh start, straddling the rate switch, incl. E0059 and E0065 streams) seed',seed,rgt[seed]['passed'],flush=True)
            if not rgt[seed]['passed']: raise SystemExit('RESUME EQUALITY / STREAM GATE FAILED '+json.dumps({k:v for k,v in rgt[seed].items() if v is False or k=='passed'}))
            baseline.write(pdir/'start_identity_gate.json',{str(k):v for k,v in lg.items()})
            if not lg[seed]['passed']: raise SystemExit('START IDENTITY GATE (RNG) FAILED')
            sec=rgt[seed]['continuous_192_update_seconds_incl_one_look']; proj=sec/192*552960; smoke_t=None; comp=None
            try: smoke_t=read(out/'smoke-test'/str(seed)/'fit'/'timing.json'); sm_f1=read(out/'smoke-test'/str(seed)/'fit'/'free_f1_curve.json'); sm_sub=read(out/'smoke-test'/str(seed)/'fit'/'training_subset_nll.json')
            except Exception: smoke_t=None
            proj_smoke_naive=(smoke_t['fit_seconds_wall']/smoke_t['updates']*552960) if smoke_t else None   # E0069's formula: scales the whole smoke fit (incl. its look, F1-curve and training-subset overhead per update) linearly; it overstates the real run, whose looks, F1 evaluations and subset evaluations are far rarer per update
            if smoke_t:   # component-wise projection from the same smoke fit: per-update training time x real updates + per-look validation x real looks + per-evaluation F1 and subset costs x the real numbers of evaluations (2,881 looks; F1 every 6th look = 481; subset every 12th look = 241)
                n_look=smoke_t['looks']; train_s=smoke_t['fit_seconds_wall']-smoke_t['seconds_in_validation_callbacks_incl_f1_curves']; core_s=smoke_t['seconds_in_validation_callbacks_incl_f1_curves']-smoke_t['seconds_in_free_f1_curve_evals']-smoke_t['seconds_in_training_subset_evals']
                comp={'train_seconds_per_update':train_s/smoke_t['updates'],'validation_core_seconds_per_look':core_s/n_look,'f1_seconds_per_curve_look':smoke_t['seconds_in_free_f1_curve_evals']/len(sm_f1['looks']),'subset_seconds_per_subset_look':smoke_t['seconds_in_training_subset_evals']/len(sm_sub['looks']),'real_updates':552960,'real_looks':2881,'real_f1_looks':len(range(0,2881,6)),'real_subset_looks':len(range(0,2881,12))}
                comp['projected_fit_seconds']=comp['train_seconds_per_update']*552960+comp['validation_core_seconds_per_look']*2881+comp['f1_seconds_per_curve_look']*comp['real_f1_looks']+comp['subset_seconds_per_subset_look']*comp['real_subset_looks']
            proj_smoke=comp['projected_fit_seconds'] if comp else None
            proj_used=max(proj,proj_smoke or 0.0); proj12=1.2*proj_used
            baseline.write(pdir/str(seed)/'time_projection.json',{'preflight_192_updates_incl_one_look_seconds':sec,'projected_fit_seconds_per_seed_from_preflight':proj,'smoke_naive_fit_seconds_per_update_times_552960_E0069_formula':proj_smoke_naive,'smoke_component_projection':comp,'smoke_component_projection_seconds':proj_smoke,'projection_used_max_of_preflight_and_smoke_component':proj_used,'projection_times_1.2':proj12,'naive_smoke_projection_times_1.2':(1.2*proj_smoke_naive) if proj_smoke_naive else None,'E0065_fit_seconds_per_seed_for_276480_updates':14757,'E0066_fit_seconds_per_seed_for_276480_updates':E66_FIT_SECONDS,'plan_expectation_seconds_per_seed':'about 29,500-31,700 s for 552,960 updates (x1.2: 35,400-38,100 s)','plan_stop_threshold_seconds':42600,'exceeds_threshold':bool(proj12>42600),'note':'single-process preflight timing; the real fit runs the two seeds as parallel processes and adds two free-F1 curves and the training-subset NLL'})
            print('time projection seed',seed,round(proj),'s per seed; x1.2 =',round(proj12),flush=True)
            if proj12>42600: raise SystemExit('TIME PROJECTION x1.2 EXCEEDS 42,600 s: '+str(proj12))
            fg[seed]=full_pool_gate(S,C); baseline.write(pdir/'full_pool_gate.json',{str(k):v for k,v in fg.items()}); print('full-pool gate seed',seed,fg[seed]['passed'],flush=True)
            if not fg[seed]['passed']: raise SystemExit('FULL POOL GATE FAILED '+json.dumps(fg[seed]))
            pg[seed],b=pool_gate_and_bench(S,C,a.pool_workers,bench=False)
            if b is not None: bench=b
            baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}); print('pool gate seed',seed,pg[seed],flush=True)
            if bench is not None: baseline.write(pdir/'timing_benchmark.json',bench)
        baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}|{'use_pool_for_scoring':all(v['use_pool'] for v in pg.values())})
        print('preflight done',round(elapsed(),1),flush=True); return
    if a.mode=='fit':
        seed=a.seed; sfx=own; assert seed in SEEDS
        for g_ in ('start_identity_gate.json','rate_switch_gate.json','resume_gate.json','full_pool_gate.json'): assert {k:v for k,v in json.loads((pdir/g_).read_text()).items() if k!='non_evidential'}[str(seed)]['passed'],g_
        assert json.loads((pdir/'closure_input_gate.json').read_text())['passed']
        for d in ('raw','ema','raw_half','ema_half','fit'): (out/str(seed)/(d+sfx)).mkdir(parents=True,exist_ok=False)
        (out/str(seed)/('README'+sfx+'.txt')).write_text('E0069 attempt (rate warm start: Adam 0.004 for updates 1-69,120, then 0.002), this launch only. A FRESH run of E0065 recipe (31 tensors, clip max_norm 1,000, EMA 0.99 from look 0) for 552,960 updates, looks 0-2,880 every 192 updates, on E0065 and E0066 per-seed stream (batches and orientations equal E0065 archived trace for updates 1-276,480, E0066 archived trace for 276,481-552,960 and E0059 for all). At the end of update 69,120 the single param group rate is set to 0.002 (moments and step counts carry over).\nraw/ and ema/ hold the earliest raw / EMA development-NLL minima over all 2,881 looks; raw_half/ and ema_half/ the earliest minima over looks 0-1,440 (descriptive half-budget selections).\nfit/ema_selected_internal/ holds the raw weights at the EMA-selected look and the learning curve (all looks); it is not a raw-selected fit output.\nfit/actual_update_trace.json (same format as E0059 file) and fit/batch_source_log.json cover updates 1-552,960; fit/row_dual_flags.npy has one row per update.\nfit/free_f1_curve.json is the descriptive free-rollout F1 curve (every 6th look, raw and EMA) at 0.54 (seed 7) / 0.64 (seed 17); fit/free_f1_curve_at_E0058_cutoffs.json is at 0.52 / 0.58. Never used for selection.\nfit/training_subset_nll.json holds the descriptive training-subset NLL (first 64 pool rows, original orientation) every 12th look and at the selected looks.\nfit/resumable_state_69120.pt, _276480.pt, _414720.pt, _483840.pt and resumable_end_state.pt hold the raw and EMA tensors, Adam moments and step counts and the lr in force for the next update (0.002), the stream generator state and position, the look index and the next-batch indices after updates 69,120 (end of the warm phase), 276,480 (50%), 414,720 (75%), 483,840 (87.5%) and 552,960.\nfit/wide_norm_trajectory.json holds the Frobenius norms of the added tensors at every look (first_look 0).\nfit/pre_clip_grad_norms.json holds the pre-clip global gradient norm of every update (clip max_norm 1,000); fit/pre_clip_grad_norm_per_look.json holds per look the median, maximum, count above 1e4 and clip-active fraction.\n')
        C=seed_ctx(S,seed,True); baseline.write(out/str(seed)/('preflight'+sfx+'.json'),C.pre); fitdir=out/str(seed)/('fit'+sfx); internal=fitdir/'ema_selected_internal'
        zero=torch.zeros(NPOOL,dtype=torch.bool); r65=e65_ref(S,seed)
        cand_start=C.new_candidate(); start_hash=state_hash(cand_start.state_dict()); assert start_hash==r65['hashes'][0]==E65_LOOK0_RAW_HASH[seed],(start_hash,)   # start identity at fit time (look 0 is also asserted equal to E0065 inside the identity checks below)
        rng_start=torch.get_rng_state().clone(); es65_rng=torch.load(S.r65/f'{seed}/fit/resumable_end_state.pt',weights_only=True,map_location='cpu')['global_rng_state']; rng_equal_E65=bool(torch.equal(rng_start,es65_rng)); del cand_start
        step_info={}
        def at_end(opt,params,model):
            nm=[n for n,_ in model.named_parameters() if n.startswith(S.trainable)]
            steps={n:(int(opt.state[p]['step'].item()) if p in opt.state else 0) for n,p in zip(nm,params)}
            step_info.update({'parameter_count':len(steps),'parameter_names_match_count':len(nm)==len(params),'steps_by_parameter':steps,'all_equal_total':all(v==TOTAL_UPDATES for v in steps.values()),'param_group_count':len(opt.param_groups),'weight_decay':[g['weight_decay'] for g in opt.param_groups],'final_lr':[g['lr'] for g in opt.param_groups],'optimizer':type(opt).__name__})
        snap_paths={}
        def make_snap(u_):
            def f(state):
                p_=fitdir/f'resumable_state_{u_}.pt'; fitdir.mkdir(parents=True,exist_ok=True); torch.save(state,p_); snap_paths[u_]=p_
            return f
        snap={u_:make_snap(u_) for u_ in SNAP_UPDATES}
        t=time.perf_counter(); R=run_fit(S,C,C.view,TOTAL_UPDATES,zero,internal,log_every=60,optimizer_factory=adam_factory,at_end=at_end,every=EVERY,curve_cut=LOCK_CUT2[seed],curve_cut2=LOCK_CUT[seed],sub=True,snap=snap); fit_seconds=time.perf_counter()-t
        st,lrlog,result,trace,sources,ema=R.st,R.lrlog,R.result,R.trace,R.sources,R.ema; rc=st['rcurve']; clipn=result.pop('pre_clip_grad_norms')
        # ---- write every fit output before any post-fit assertion ----
        rawdir=out/str(seed)/('raw'+sfx); emadir=out/str(seed)/('ema'+sfx); rawhdir=out/str(seed)/('raw_half'+sfx); emahdir=out/str(seed)/('ema_half'+sfx)
        lrs0=[x[0] for x in lrlog.lrs]
        baseline.write(fitdir/'adam_final_step_counts.json',step_info)
        baseline.write(fitdir/'per_update_optimizer.json',{'optimizer':'torch.optim.Adam','count':len(lrlog.lrs),'group_count':1,'weight_decay_zero_all_updates':all(x==[0] for x in lrlog.wds),'schedule':'lr 0.004 for updates 1-SWITCH, 0.002 from update SWITCH+1; set on the single param group right after update SWITCH (moments and step counts carry over)','switch_update':SWITCH,'distinct_learning_rates':sorted(set(lrs0)),'updates_at_lr_0.004':int(sum(1 for x in lrs0 if x==LR0)),'updates_at_lr_0.002':int(sum(1 for x in lrs0 if x==LR_LOW)),'lr_0.004_exactly_updates_1_to_switch':all(x==LR0 for x in lrs0[:SWITCH]),'lr_0.002_exactly_after_switch':all(x==LR_LOW for x in lrs0[SWITCH:]),'first_update':1})
        baseline.write(fitdir/'free_f1_curve.json',{'descriptive_only':True,'never_used_for_selection':True,'cutoff':LOCK_CUT2[seed],'cutoff_source':'E0055 EMA cutoffs (0.54 seed 7, 0.64 seed 17) at which E0058, E0065 and E0066 sealed free_f1_curve.json were recorded; looks 0-2,880','look_step':CURVE_STEP,'update_per_look':EVERY,'looks':st['f1_looks'],'raw_mean_dev_free_f1':st['f1_raw'],'ema_mean_dev_free_f1':st['f1_ema']})
        baseline.write(fitdir/'free_f1_curve_at_E0058_cutoffs.json',{'descriptive_only':True,'never_used_for_selection':True,'cutoff':LOCK_CUT[seed],'cutoff_source':'E0058 EMA cutoffs (0.52 seed 7, 0.58 seed 17) at which E0059 and E0066 sealed curves were recorded; looks 0-2,880','look_step':CURVE_STEP,'update_per_look':EVERY,'looks':st['f1_looks'],'raw_mean_dev_free_f1':st['f1_raw2'],'ema_mean_dev_free_f1':st['f1_ema2']})
        baseline.write(fitdir/'wide_norm_trajectory.json',{'norm':'Frobenius','first_look':0,'look_count':len(st['wide_norm']),'update_per_look':EVERY,'second_wide_raw_norm_by_look':st['wide_norm'],'second_wide_ema_norm_by_look':st['wide_norm_ema'],'first_wide_raw_norm_by_look':st['first_wide_norm'],'first_wide_ema_norm_by_look':st['first_wide_norm_ema'],'second_glob_raw_norm_by_look':st['glob_norm'],'second_glob_ema_norm_by_look':st['glob_norm_ema'],'first_glob_raw_norm_by_look':st['first_glob_norm'],'first_glob_ema_norm_by_look':st['first_glob_norm_ema'],'branch_out_raw_norm_by_look':st['branch_out_norm'],'branch_out_ema_norm_by_look':st['branch_out_norm_ema'],'branch_in_raw_norm_by_look':st['branch_in_norm'],'branch_in_ema_norm_by_look':st['branch_in_norm_ema'],'second_glob2_raw_norm_by_look':st['glob2_norm'],'second_glob2_ema_norm_by_look':st['glob2_norm_ema'],'first_glob2_raw_norm_by_look':st['first_glob2_norm'],'first_glob2_ema_norm_by_look':st['first_glob2_norm_ema'],'branch2_out_raw_norm_by_look':st['branch2_out_norm'],'branch2_out_ema_norm_by_look':st['branch2_out_norm_ema'],'branch2_in_raw_norm_by_look':st['branch2_in_norm'],'branch2_in_ema_norm_by_look':st['branch2_in_norm_ema'],'third_raw_norm_by_look':st['third_norm'],'third_ema_norm_by_look':st['third_norm_ema']})
        cn_=np.array(clipn,dtype=np.float64)
        baseline.write(fitdir/'pre_clip_grad_norms.json',{'clip_max_norm':S_CLIP,'first_update':1,'updates_clipped':int(sum(1 for x in clipn if x>S_CLIP)),'updates_norm_above_10':int(sum(1 for x in clipn if x>10)),'max':max(clipn),'norms_by_update':clipn})
        lk_=[]
        for k_ in range(1,len(cn_)//EVERY+1):
            x_=cn_[(k_-1)*EVERY:k_*EVERY]; cf_=np.minimum(1.0,float(S_CLIP)/(x_+1e-6)); lk_.append({'look':k_,'median_pre_clip_norm':float(np.median(x_)),'max_pre_clip_norm':float(x_.max()),'count_above_1e4':int((x_>1e4).sum()),'updates_clip_active_norm_above_1000':int((x_>S_CLIP).sum()),'clip_active_fraction':float((x_>S_CLIP).mean()),'updates_norm_above_10':int((x_>10).sum()),'median_clip_coefficient':float(np.median(cf_)),'min_clip_coefficient':float(cf_.min())})
        baseline.write(fitdir/'pre_clip_grad_norm_per_look.json',{'clip_max_norm':S_CLIP,'updates_per_look':EVERY,'first_look':1,'looks':lk_,'overall':{'median_pre_clip_norm':float(np.median(cn_)),'max_pre_clip_norm':float(cn_.max()),'count_above_1e4':int((cn_>1e4).sum()),'updates_clip_active_norm_above_1000':int((cn_>S_CLIP).sum()),'clip_active_fraction':float((cn_>S_CLIP).mean()),'updates_norm_above_10':int((cn_>10).sum()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(cn_,[1,50,90,99,99.9,100])],'updates':int(len(cn_)),'all_finite':bool(np.isfinite(cn_).all())}})
        np.save(fitdir/'row_dual_flags.npy',R.flags)
        # independent orientation rule: updates are numbered from 1; whole passes of 192 updates; even 1-based passes are dual
        rule=np.zeros((len(trace),BATCH),dtype=bool)
        for u in range(len(trace)): rule[u]=(((u//PASS_BATCHES)+1)%2==0)
        cnt=np.zeros(NPOOL,dtype=np.int64); dl=np.zeros(NPOOL,dtype=np.int64)
        for u,b in enumerate(trace): cnt[b]+=1; dl[np.array(b)[R.flags[u]]]+=1
        flags_rule_equal=bool(np.array_equal(R.flags,rule))
        PASS_ALL=TOTAL_UPDATES//PASS_BATCHES
        per_graph_exposure=bool((cnt==PASS_ALL).all() and (dl==PASS_ALL//2).all() and ((cnt-dl)==PASS_ALL//2).all())
        src_str=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)
        passes=[sorted(i for b in trace[p*PASS_BATCHES:(p+1)*PASS_BATCHES] for i in b) for p in range(PASS_ALL)]
        ppo={'passes':PASS_ALL,'batches_per_pass':PASS_BATCHES,'orientation_by_pass_1based':['dual' if (p+1)%2==0 else 'original' for p in range(PASS_ALL)],'every_pass_is_a_permutation_of_0_6143':all(x==list(range(NPOOL)) for x in passes),'presentations_per_graph':int(PASS_ALL),'dual_presentations_per_graph':int(PASS_ALL//2)}
        baseline.write(fitdir/'per_pass_orientation.json',ppo)
        baseline.write(fitdir/'batch_source_log.json',{'updates':TOTAL_UPDATES,'legend':'whole passes in one orientation; per-row dual flags are in row_dual_flags.npy (updates x 32 bool, True = dual), aligned with actual_update_trace.json','sources_by_update':src_str})
        baseline.write(fitdir/'actual_update_trace.json',{'optimizer_steps':TOTAL_UPDATES,'batches':trace})
        torch.save(st['end_state'],fitdir/'resumable_end_state.pt')
        # ---- selections over all looks (this record's own curves) and over looks 0..HALF_LOOKS (descriptive) ----
        rnll_all=list(rc); enll_all=list(st['curve']); hash_all=list(st['raw_hash'])
        assert len(rnll_all)==NLOOK and len(enll_all)==NLOOK
        sel_raw=min(range(NLOOK),key=lambda i:(rnll_all[i],i)); sel_ema=min(range(NLOOK),key=lambda i:(enll_all[i],i))
        sel_raw_h=min(range(HALF_LOOKS+1),key=lambda i:(rnll_all[i],i)); sel_ema_h=min(range(HALF_LOOKS+1),key=lambda i:(enll_all[i],i)); sel_info={}
        for nm_,sel_,seg_state_,seg_look_,seg_val_,dst_,curve_ in (('raw',sel_raw,st['rbest_state'],st['rbest_epoch'],st['rbest'],rawdir,rnll_all),('ema',sel_ema,st['best_state'],st['best_epoch'],st['best'],emadir,enll_all),('raw_half',sel_raw_h,st['hrbest_state'],st['hrbest_epoch'],st['hrbest'],rawhdir,rnll_all),('ema_half',sel_ema_h,st['hbest_state'],st['hbest_epoch'],st['hbest'],emahdir,enll_all)):
            assert seg_look_==sel_ and seg_val_==curve_[sel_],(nm_,seg_look_,sel_)
            torch.save({'model':seg_state_,'epoch':seg_look_,'validation_nll':seg_val_},dst_/'checkpoint.pt'); sel_info[nm_]={'look':sel_,'source':'E0069 state at the earliest development-NLL minimum over looks '+('0-%d'%HALF_LOOKS if nm_.endswith('half') else '0-%d'%(NLOOK-1)),'development_nll':seg_val_}
        baseline.write(fitdir/'selections.json',{'looks_total':NLOOK,'half_looks':HALF_LOOKS,'rule':'earliest minimum of the development NLL over all looks (primary and registered raw secondary); over looks 0..HALF_LOOKS for the descriptive half-budget selections','selections':sel_info})
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'validation_nll_by_epoch':enll_all,'selected_epoch':sel_ema,'selected_validation_nll':enll_all[sel_ema],'raw_validation_nll_by_epoch':rnll_all,'raw_selected_epoch':sel_raw,'raw_selected_validation_nll':rnll_all[sel_raw],'half_selected_epoch':sel_ema_h,'half_selected_validation_nll':enll_all[sel_ema_h],'half_raw_selected_epoch':sel_raw_h,'half_raw_selected_validation_nll':rnll_all[sel_raw_h],'raw_state_sha256_by_epoch':hash_all,'note':'epoch = look = 192 updates; raw_state_sha256_by_epoch covers the full 31-tensor state dict'})
        # descriptive training-subset NLL at the selected looks (recomputed in a fresh model)
        selsub={}
        for nm_,pth_ in (('raw',rawdir),('ema',emadir),('raw_half',rawhdir),('ema_half',emahdir)):
            ld_=torch.load(pth_/'checkpoint.pt',weights_only=True,map_location='cpu'); mm_=C.createB().eval(); mm_.load_state_dict(ld_['model'],strict=True); v_=float(C.sub_nll(mm_).mean())
            selsub[nm_]={'look':ld_['epoch'],'training_subset_nll':v_,'development_nll':ld_['validation_nll']}
        baseline.write(fitdir/'training_subset_nll.json',{'descriptive_only':True,'never_used_for_selection':True,'rows':'first 64 rows of the 6,144-graph training pool, row order, original orientation, same link NLL and frozen-reference cache as development validation','look_step':SUB_EVERY,'first_look':0,'looks':st['sub_looks'],'raw_training_subset_nll_by_look':st['sub_raw'],'ema_training_subset_nll_by_look':st['sub_ema'],'selected_looks':selsub,'seconds_in_training_subset_evals':st['t_sub']})
        baseline.write(fitdir/'timing.json',{'fit_seconds_wall':fit_seconds,'seconds_in_validation_callbacks_incl_f1_curves':st['t_val'],'seconds_in_free_f1_curve_evals':st['t_f1'],'seconds_in_training_subset_evals':st['t_sub'],'cache_build_seconds':C.cache_seconds,'updates':TOTAL_UPDATES,'looks':NLOOK})
        diag={}; diag_ok=True
        for nm,pth in (('raw',rawdir),('ema',emadir),('raw_half',rawhdir),('ema_half',emahdir)):
            try:
                ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.createB().eval(); mm.load_state_dict(ld['model'],strict=True)
                C.frozen_log[nm+'_selected']=C.frozen_equal(ld['model'],nm+'_selected')
                vv=C.validation(mm); ov=C.original_vec(mm); diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
                torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5); diag[nm]['passed']=True
            except Exception as e: diag.setdefault(nm,{}); diag[nm]['passed']=False; diag[nm]['error']=repr(e); diag_ok=False
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':TOTAL_UPDATES,'ema_selected_epoch':sel_ema,'raw_selected_epoch':sel_raw,'half_ema_selected_epoch':sel_ema_h,'half_raw_selected_epoch':sel_raw_h,'frozen_tensor_checks':C.frozen_log,'cache_build_seconds':C.cache_seconds,'adam_final_step_counts':step_info,'global_rng_state_at_first_update_equals_E0065_end_state_global_rng':rng_equal_E65,'start_raw_state_sha256':start_hash,'elapsed_at_end':elapsed()})
        # ---- post-fit checks ----
        e59t,e59s=e59_trace_segment(S,seed,0,TOTAL_UPDATES); n65=min(TOTAL_UPDATES,E65_TOTAL); e65t,e65s=e65_trace_segment(S,seed,0,n65)
        tr_arr=np.array(trace,dtype=np.int64)
        if TOTAL_UPDATES>E65_TOTAL: e66t,e66s=e66_trace_segment(S,seed,E65_TOTAL,TOTAL_UPDATES); eq66=bool(np.array_equal(tr_arr[E65_TOTAL:],e66t)); eq66s=src_str[E65_TOTAL:]==e66s; ppo66=read(S.r66/str(seed)/'fit/per_pass_orientation.json')['orientation_by_pass_1based']; eq66p=ppo['orientation_by_pass_1based'][E65_TOTAL//PASS_BATCHES:]==ppo66
        else: eq66=eq66s=eq66p=True   # smoke: the run ends inside E0065's range
        ppo65=read(S.r65/str(seed)/'fit/per_pass_orientation.json')['orientation_by_pass_1based']; ppo59=read(S.r59/str(seed)/'fit/per_pass_orientation.json')
        snap_ok={}
        for u_ in SNAP_UPDATES:
            try:
                ss_=torch.load(fitdir/f'resumable_state_{u_}.pt',weights_only=True,map_location='cpu'); snap_ok[str(u_)]=bool(int(ss_['updates'])==u_ and sorted({int(v['step']) for v in ss_['adam']['state'].values()})==[u_] and len(ss_['adam']['state'])==NPARAMS and int(ss_['looks_done'])==u_//EVERY+1 and int(ss_['ema_updates'])==u_ and len(ss_['next_batch_indices'])==BATCH and [g['lr'] for g in ss_['adam']['param_groups']]==[LR_LOW] and ss_['next_batch_indices']==(e59t[u_].tolist() if u_<TOTAL_UPDATES else ss_['next_batch_indices']))
            except Exception as e: snap_ok[str(u_)]=False
        es_end=st['end_state']; frozen_end=bool(C.frozen_equal(es_end['raw'],'end_state_raw'))
        ident={'fit_result_steps_and_ema_updates_and_lengths':result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(sources)==TOTAL_UPDATES,
               'start_state_raw_hash_equals_E0065_archived_look_0_and_plan':start_hash==r65['hashes'][0]==E65_LOOK0_RAW_HASH[seed],'look_0_raw_hash_in_run_equals_E0065_archived_look_0':hash_all[0]==r65['hashes'][0],'look_0_raw_and_ema_nll_equal_E0065_bitwise':rnll_all[0]==r65['rnll'][0] and enll_all[0]==r65['enll'][0] and rnll_all[0]==E65_LOOK0_NLL[seed],'selected_epochs_are_earliest_minima_over_all_looks':sel_raw==min(range(NLOOK),key=lambda i:(rnll_all[i],i)) and sel_ema==min(range(NLOOK),key=lambda i:(enll_all[i],i)) and st['rbest_epoch']==sel_raw and st['best_epoch']==sel_ema,
               'half_selected_epochs_are_earliest_minima_over_looks_0_to_half':sel_raw_h==min(range(HALF_LOOKS+1),key=lambda i:(rnll_all[i],i)) and sel_ema_h==min(range(HALF_LOOKS+1),key=lambda i:(enll_all[i],i)),
               'lr_log_one_adam_group_0.004_updates_1_to_switch_0.002_after_zero_decay':lrlog.types=={torch.optim.Adam} and lrlog.groups=={1} and len(lrlog.lrs)==TOTAL_UPDATES and all(x==[LR0] for x in lrlog.lrs[:SWITCH]) and all(x==[LR_LOW] for x in lrlog.lrs[SWITCH:]) and all(x==[0] for x in lrlog.wds),
               'trace_total_updates':len(trace)==TOTAL_UPDATES and all(x is not None for x in trace),
               'stream_updates_1_to_276480_equal_E0065_archived_trace':bool(np.array_equal(tr_arr[:n65],e65t)),'orientation_log_updates_1_to_276480_equal_E0065_archived':src_str[:n65]==e65s,'per_pass_orientation_first_1440_passes_equal_E0065_archived':ppo['orientation_by_pass_1based'][:n65//PASS_BATCHES]==ppo65[:n65//PASS_BATCHES],
               'stream_updates_276481_to_552960_equal_E0066_archived_trace':eq66,'orientation_log_updates_276481_to_552960_equal_E0066_archived':eq66s,'per_pass_orientation_second_half_equal_E0066_archived':eq66p,
               'stream_updates_1_to_552960_equal_E0059_archived_trace':bool(np.array_equal(tr_arr,e59t)),'orientation_log_equal_E0059_archived':src_str==e59s,'per_pass_orientation_equals_E0059_archived_file_content':(ppo==ppo59) if not SMOKE else (ppo['orientation_by_pass_1based']==ppo59['orientation_by_pass_1based'][:PASS_ALL]),
               'own_trace_file_sha256_equals_E0059_archived_informational':sha(fitdir/'actual_update_trace.json')==E59_TRACE_SHA[seed],'own_per_pass_orientation_file_sha256_equals_E0059_archived_informational':sha(fitdir/'per_pass_orientation.json')==E59_PPO_SHA,
               'segment_looks_count':len(rc)==NLOOK and len(st['curve'])==NLOOK and len(st['raw_hash'])==NLOOK,
               'training_subset_nll_every_12th_look':st['sub_looks']==[l for l in range(NLOOK) if l%SUB_EVERY==0] and len(st['sub_raw'])==len(st['sub_ema'])==len(st['sub_looks']),
               'resumable_end_state_saved_and_complete':bool(st['end_state']) and st['end_state']['updates']==TOTAL_UPDATES and st['end_state']['looks_done']==NLOOK and len(st['end_state']['next_batch_indices'])==BATCH and frozen_end and [g['lr'] for g in st['end_state']['adam']['param_groups']]==[LR_LOW],
               'resumable_states_at_the_four_checkpoints_saved_complete_with_lr_0.002':bool(snap_ok) and len(snap_ok)==len(SNAP_UPDATES) and all(snap_ok.values()),
               'row_flags_equal_independent_rule':flags_rule_equal,'flags_shape_ok':R.flags_shape_ok,'every_graph_presented_total_passes_half_dual':per_graph_exposure,'sources_follow_pass_orientation':src_str==''.join(('D' if ((u//PASS_BATCHES)+1)%2==0 else 'O') for u in range(TOTAL_UPDATES)),'every_pass_visits_each_pool_graph_once':ppo['every_pass_is_a_permutation_of_0_6143'],'passes_count':len(passes)==PASS_ALL,
               'adam_final_state_one_group_zero_decay_final_rate_0.002':step_info['param_group_count']==1 and step_info['weight_decay']==[0] and step_info['final_lr']==[LR_LOW] and step_info['optimizer']=='Adam',
               'adam_final_step_counts_all_total_31_tensors':step_info['all_equal_total'] and step_info['parameter_count']==NPARAMS==31 and set(step_info['steps_by_parameter'])==set(C.names) and all(step_info['steps_by_parameter'].get(n)==TOTAL_UPDATES for n in ALLNEW+BRANCH_NAMES+BRANCH2_NAMES+(THIRD,)),
               'decoder_bitwise_frozen':result['decoder_frozen_mismatch']==[],'fit_pool_looks_count_ok':bool(result['looks_count_ok']),
               'wide_norm_trajectory_all_looks':all(len(st[k_])==NLOOK for k_ in ('wide_norm','glob_norm','first_wide_norm','first_glob_norm','third_norm','branch_out_norm','branch_in_norm','branch_out_norm_ema','branch_in_norm_ema','glob2_norm','first_glob2_norm','glob2_norm_ema','first_glob2_norm_ema','branch2_out_norm','branch2_in_norm','branch2_out_norm_ema','branch2_in_norm_ema')),'pre_clip_norms_one_per_update':len(clipn)==TOTAL_UPDATES,
               'free_f1_curve_points_every_6th_look':st['f1_looks']==[l for l in range(NLOOK) if l%CURVE_STEP==0] and len(st['f1_raw'])==len(st['f1_ema'])==len(st['f1_raw2'])==len(st['f1_ema2'])==len(st['f1_looks']),
               'encoder_changed_and_gradients_seen':bool(result.get('encoder_changes_positive')),'selected_checkpoint_callback_checks':diag_ok,'clip_max_norm_1000_on_every_update_per_fit_result':result['clip_max_norm_used']==1000==S_CLIP,'pre_clip_norms_all_finite':bool(np.isfinite(np.array(clipn,dtype=np.float64)).all()),'optimizer_updates':len(lrlog.lrs)}
        informational=('own_trace_file_sha256_equals_E0059_archived_informational','own_per_pass_orientation_file_sha256_equals_E0059_archived_informational','optimizer_updates')
        ident['all_passed']=all(v for k,v in ident.items() if k not in informational); baseline.write(fitdir/'identity_checks.json',ident)
        if not ident['all_passed']: raise SystemExit('E0069 IDENTITY CHECKS FAILED '+json.dumps({k:v for k,v in ident.items() if v is False}))
        baseline.write(out/str(seed)/('fit_done'+sfx+'.json'),{'seed':seed,'launch_label':a.launch_label,'fit_seconds':fit_seconds,'raw_epoch':sel_raw,'ema_epoch':sel_ema,'raw_half_epoch':sel_raw_h,'ema_half_epoch':sel_ema_h}); print('fit done seed',seed,round(fit_seconds,1),flush=True); return
    # ---------------- score ----------------
    ssuf=('-score'+own) if own else ''
    summary_path=out/('summary'+ssuf+'.json'); assert not summary_path.exists()
    rg=lambda n:{k:v for k,v in read(pdir/n).items() if k!='non_evidential'}   # gate files: drop the smoke-only marker key
    lgate=rg('start_identity_gate.json'); assert all(v['passed'] for v in lgate.values())
    rswg=rg('rate_switch_gate.json'); assert all(v['passed'] for v in rswg.values())
    fpg=rg('full_pool_gate.json'); assert all(v['passed'] for v in fpg.values())
    cgate=rg('closure_input_gate.json'); assert cgate['passed']
    gate=rg('pool_gate.json'); use_pool=bool(gate['use_pool_for_scoring'])
    rsg=rg('resume_gate.json'); assert all(v['passed'] for v in rsg.values())
    frg={str(s_):{k:v for k,v in read(pdir/str(s_)/'first_update_ratio_gate.json').items() if k!='non_evidential'} for s_ in SEEDS}; assert all(v['passed'] for v in frg.values())
    perm=np.random.default_rng(PERM_SEED).permutation(64)
    manifests={'E0033':E33_MANIFEST,'E0038':E38_MANIFEST,'E0042':E42_MANIFEST,'E0044':E44_MANIFEST,'E0047':E47_MANIFEST,'E0048':E48_MANIFEST,'E0050':E50_MANIFEST,'E0051':E51_MANIFEST,'E0052':E52_MANIFEST,'E0053':E53_MANIFEST,'E0055':E55_MANIFEST,'E0056':E56_MANIFEST,'E0057':E57_MANIFEST,'E0058':E58_MANIFEST,'E0066':E66_MANIFEST,'E0059':E59_MANIFEST,'E0061':E61_MANIFEST,'E0062':E62_MANIFEST,'E0063':E63_MANIFEST,'E0064':E64_MANIFEST,'E0065':E65_MANIFEST}
    summary={'experiment_id':EXPERIMENT_ID,'launch_label':a.launch_label,'fit_suffixes':{str(s):fit_suf[s] for s in SEEDS},'preflight_suffix':pre_suf,**{k+'_manifest_sha256':v for k,v in manifests.items()},'E0066_raw_checkpoint_sha256':E66_RAW_CK,'E0066_ema_checkpoint_sha256':E66_EMA_CK,'E0066_raw_selected_looks':E66_RAW_EP,'E0066_ema_selected_looks':E66_EMA_EP,'E0066_raw_cutoffs':{str(k):v[0] for k,v in E66_RAW_REF.items()},'E0066_ema_cutoffs':{str(k):v[0] for k,v in E66_EMA_REF.items()},'E0065_raw_checkpoint_sha256':E65_RAW_CK,'E0065_ema_checkpoint_sha256':E65_EMA_CK,'E0065_end_state_sha256':E65_END_SHA,'data2_manifest_sha256':S.data2_manifest_sha,'runner_sha256':S.runner_sha,'plan_sha256':PLAN_SHA,'generate_jl_sha256':GEN_SHA,'data_manifest_sha256':S.data_manifest_sha,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'closure_input_gate':cgate,'start_identity_gate':lgate,'rate_switch_gate':rswg,'resume_equality_gate_from_fresh_start_straddling_the_switch_and_E0065_E0059_streams':rsg,'first_update_ratio_gate':frg,'full_pool_gate':fpg,'pool_gate':gate,'grid_method':'process_pool' if use_pool else 'sequential',
             'primary_rule':'EMA-primary amendment: candidate EMA state at its earliest EMA development-NLL minimum over all 2,881 looks (this record, fresh run), cutoff calibrated on 0.01-0.99 (ties toward the lowest) vs E0066 EMA (seed 7 look 2817 cutoff 0.61; seed 17 look 2837 cutoff 0.59, locked); raw minus E0066 raw (seed 7 look 2697 cutoff 0.54; seed 17 look 2877 cutoff 0.57, locked) is the registered secondary',
             'treatment':'E0065 recipe (31 tensors in one Adam group, zero weight decay, EMA 0.99 from look 0, clip max_norm 1,000) run FRESH for 552,960 updates (looks 0-2,880) with Adam rate 0.004 for updates 1-69,120 and 0.002 from update 69,121 (set on the single param group right after update 69,120; moments and step counts carry over), on the stream of E0065 (updates 1-276,480) and E0066 (276,481-552,960); the control and matched reference E0066 (E0065 continued by E0066) is one continuous constant-0.002 run of the same recipe on the same stream, budget and looks','clip_max_norm':S_CLIP,'E0066_clip_max_norm':S_CLIP,'seeds':{}}
    G={}; F={}; grid_agrees={}; blocks={}; curves={}; ablations={}; abl_detail={}; clipsum={}; norms={}; diag_by_seed={}; tax_arrays={'E0069':{},'E0069_at_E0066_cutoff':{},'E0066':{}}; sel_table={}; half_info={}; gaps={}; refv={'E0065':{},'E0065_raw':{},'E0064':{},'E0066':{}}
    dnames=('primary_ema_minus_E0066_ema','raw_minus_E0066_raw','ema_minus_raw','raw_matched_minus_shuffled')
    deltas={n:[] for n in dnames}
    for seed in SEEDS:
        fs=fit_suf[seed]; C=seed_ctx(S,seed,False); dev,target=S.dev,S.target; fitdir=out/str(seed)/('fit'+fs)
        ckpath={'raw':out/str(seed)/('raw'+fs)/'checkpoint.pt','ema':out/str(seed)/('ema'+fs)/'checkpoint.pt','raw_half':out/str(seed)/('raw_half'+fs)/'checkpoint.pt','ema_half':out/str(seed)/('ema_half'+fs)/'checkpoint.pt'}
        adir={arm:out/str(seed)/(arm+ssuf) for arm in ARMS}
        pgp=out/str(seed)/('per_graph'+ssuf+'.json'); assert not pgp.exists()
        for arm in ARMS:
            adir[arm].mkdir(parents=True,exist_ok=True); assert not (adir[arm]/'grid_f1_per_graph_99_thresholds.npy').exists() and not (adir[arm]/'selected-validation-callback.json').exists()
        assert read(out/str(seed)/('fit_done'+fs+'.json'))['seed']==seed; ident=read(fitdir/'identity_checks.json'); assert ident['all_passed']
        selj=read(fitdir/'selections.json')['selections']; cvC=read(fitdir/'ema_validation_curve.json'); r65=e65_ref(S,seed)
        rC,eC=cvC['raw_validation_nll_by_epoch'],cvC['validation_nll_by_epoch']; assert len(rC)==len(eC)==NLOOK and rC[0]==r65['rnll'][0] and eC[0]==r65['enll'][0]
        models={'E0066_raw':C.ctl66r,'E0066_ema':C.ctl66e}; loaded={}
        for nm in ('raw','ema')+HALF_ARMS:
            ld=torch.load(ckpath[nm],weights_only=True,map_location='cpu'); mm=C.createB().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        # independent re-derivation of the selections from the sealed curves (the fit stage's selections.json must agree)
        assert loaded['raw']['epoch']==min(range(NLOOK),key=lambda i:(rC[i],i))==selj['raw']['look'] and loaded['ema']['epoch']==min(range(NLOOK),key=lambda i:(eC[i],i))==selj['ema']['look']
        assert loaded['raw_half']['epoch']==min(range(HALF_LOOKS+1),key=lambda i:(rC[i],i))==selj['raw_half']['look'] and loaded['ema_half']['epoch']==min(range(HALF_LOOKS+1),key=lambda i:(eC[i],i))==selj['ema_half']['look']
        epochs={'E0066_raw':C.ck66r['epoch'],'E0066_ema':C.ck66e['epoch'],**{nm:loaded[nm]['epoch'] for nm in ('raw','ema')+HALF_ARMS}}
        scalars={'E0066_raw':C.ck66r['validation_nll'],'E0066_ema':C.ck66e['validation_nll'],**{nm:loaded[nm]['validation_nll'] for nm in ('raw','ema')+HALF_ARMS}}
        locked={'E0066_raw':E66_RAW_REF[seed],'E0066_ema':E66_EMA_REF[seed]}; archroot={'E0066_raw':(S.r66,'raw'),'E0066_ema':(S.r66,'ema')}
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
        sel_table[seed]={arm:{'look':epochs[arm],'cutoff':summaries[arm]['threshold'],'f1':summaries[arm]['validation_free_f1'],'checkpoint_sha256':(sha(ckpath[arm]) if arm in ckpath else (E66_RAW_CK if arm=='E0066_raw' else E66_EMA_CK)[seed])} for arm in ('ema','raw','ema_half','raw_half','E0066_ema','E0066_raw')}
        for name,(x,y) in {'primary_ema_minus_E0066_ema':('ema','E0066_ema'),'raw_minus_E0066_raw':('raw','E0066_raw'),'ema_minus_raw':('ema','raw')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}
        baseline.write(pgp,rows)
        # reference per-graph vectors at each record's own selected cutoff (sealed grids, verified against their manifests and sealed summaries)
        for nm_,rt_,REF_,kd_ in (('E0065',S.r65,E65_EMA_REF,'ema'),('E0065_raw',S.r65,E65_RAW_REF,'raw'),('E0064',S.r64,E64_EMA_REF,'ema')):
            vR=np.array(load_grid(rt_/f'{seed}/{kd_}/grid_f1_per_graph_99_thresholds.npy')[round(REF_[seed][0]*100)-1],dtype=np.float64); assert vR.shape==(64,) and abs(float(vR.mean())-REF_[seed][1])<=1e-9,(nm_,seed)
            refv[nm_][seed]=vR
        refv['E0066'][seed]=np.array(G[(seed,'E0066_ema')][round(E66_EMA_REF[seed][0]*100)-1],dtype=np.float64)
        # half-budget selections (descriptive, never used for selection or promotion): this record's own selection over looks 0-HALF_LOOKS against E0065's sealed selections (the warm start at 276,480 updates)
        hb={}
        for kd_ in ('raw','ema'):
            ha=kd_+'_half'; REF_=E65_RAW_REF if kd_=='raw' else E65_EMA_REF; EP_=E65_RAW_EP if kd_=='raw' else E65_EMA_EP; CK_=E65_RAW_CK if kd_=='raw' else E65_EMA_CK
            hb[kd_]={'look':epochs[ha],'cutoff':summaries[ha]['threshold'],'f1':summaries[ha]['validation_free_f1'],'checkpoint_sha256':sha(ckpath[ha]),'full_range_look':epochs[kd_],'half_selected_look_equals_full_range_look':epochs[ha]==epochs[kd_],'half_state_is_full_range_state':sha(ckpath[ha])==sha(ckpath[kd_]),
                     'E0065_look':EP_[seed],'E0065_cutoff':REF_[seed][0],'E0065_f1':REF_[seed][1],'E0065_checkpoint_sha256':CK_[seed],'half_minus_E0065_f1_mean':summaries[ha]['validation_free_f1']-REF_[seed][1]}
        half_info[seed]=hb; baseline.write(out/str(seed)/('half_budget'+ssuf+'.json'),hb)
        # descriptive diagnostics (E0051's definitions) on the selected E0069 EMA state at its own cutoff and at E0066's cutoff, with E0066's frozen EMA state at its locked cutoff as the reference
        dgA,arrsA=diagnostics(S,models['ema'],summaries['ema']['threshold'],seed,out/str(seed)/('diagnostics_E0069_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0069_ema'+ssuf)/'diagnostics_E0069_ema.json',dgA)
        dgB,arrsB=diagnostics(S,models['ema'],E66_EMA_REF[seed][0],seed,out/str(seed)/('diagnostics_E0069_ema_at_E0066_cutoff'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0069_ema_at_E0066_cutoff'+ssuf)/'diagnostics_E0069_ema_at_E0066_cutoff.json',dgB)
        dgC,arrsC=diagnostics(S,C.ctl66e,E66_EMA_REF[seed][0],seed,out/str(seed)/('diagnostics_E0066_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0066_ema'+ssuf)/'diagnostics_E0066_ema.json',dgC)
        diag_by_seed[seed]={'E0069':dgA,'E0069_at_E0066_cutoff':dgB,'E0066':dgC}
        for k_,v_ in arrsA.items(): tax_arrays['E0069'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrsB.items(): tax_arrays['E0069_at_E0066_cutoff'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrsC.items(): tax_arrays['E0066'].setdefault(k_,[]).append(v_)
        # NLL, training loss and training-subset NLL blocks (looks are 192 updates apart in every record). The matched reference is E0066's stitched curve (E0065 sealed looks 0-1,440, then E0066's looks 1,441-2,880); E0065's curves are used for looks <= 1,440
        cv66=read(S.r66/f'{seed}/fit/ema_validation_curve.json')
        r66c,e66c=cv66['raw_validation_nll_by_epoch'],cv66['validation_nll_by_epoch']; r65c,e65c=r65['rnll'],r65['enll']; assert len(r66c)==len(e66c)==E66_TOTAL//EVERY+1 and r66c[:E65_LOOKS]==r65c and e66c[:E65_LOOKS]==e65c
        t69=tcurve(fitdir/'ema_selected_internal/learning_curve.csv'); assert len(t69)==NLOOK; t65=tcurve(S.r65/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); t66=t65+tcurve(S.r66/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); assert len(t66)==E66_TOTAL//EVERY+1
        sub69=read(fitdir/'training_subset_nll.json'); sub65=read(S.r65/f'{seed}/fit/training_subset_nll.json'); sub66=read(S.r66/f'{seed}/fit/training_subset_nll.json')
        sl66=sub65['looks']+sub66['looks']; sr66=sub65['raw_training_subset_nll_by_look']+sub66['raw_training_subset_nll_by_look']; se66=sub65['ema_training_subset_nll_by_look']+sub66['ema_training_subset_nll_by_look']
        blocks[seed]={}
        for a_,b_ in BLOCKS:
            blocks[seed][f'{a_}-{b_}']={'looks':[a_,b_],'update_range':[a_*EVERY,b_*EVERY],
                'E0069_raw_dev_nll_median':med(rC,a_,b_),'E0069_ema_dev_nll_median':med(eC,a_,b_),'reference_E0065_to_look_1440_then_E0066_raw_dev_nll_median':med(r66c,a_,b_),'reference_E0065_to_look_1440_then_E0066_ema_dev_nll_median':med(e66c,a_,b_),
                'E0069_train_loss_median':med(t69,a_,b_),'reference_train_loss_median':med(t66,a_,b_),
                'E0069_training_subset_nll_raw_median':smed(sub69['looks'],sub69['raw_training_subset_nll_by_look'],a_,b_),'E0069_training_subset_nll_ema_median':smed(sub69['looks'],sub69['ema_training_subset_nll_by_look'],a_,b_),'reference_training_subset_nll_raw_median':smed(sl66,sr66,a_,b_),'reference_training_subset_nll_ema_median':smed(sl66,se66,a_,b_),'training_subset_looks_in_block':[l for l in sub69['looks'] if a_<=l<=b_]}
        blocks[seed]['minimum']={'E0069_raw_dev_nll_min':min(rC),'E0069_raw_min_look':int(np.argmin(rC)),'E0069_ema_dev_nll_min':min(eC),'E0069_ema_min_look':int(np.argmin(eC)),'E0066_raw_dev_nll_min':min(r66c),'E0066_raw_min_look':int(np.argmin(r66c)),'E0066_ema_dev_nll_min':min(e66c),'E0066_ema_min_look':int(np.argmin(e66c)),'E0065_raw_dev_nll_min':min(r65c),'E0065_raw_min_look':int(np.argmin(r65c)),'E0065_ema_dev_nll_min':min(e65c),'E0065_ema_min_look':int(np.argmin(e65c)),'E0069_raw_dev_nll_at_final_look':rC[-1],'E0069_ema_dev_nll_at_final_look':eC[-1],'E0066_raw_dev_nll_at_final_look':r66c[-1],'E0066_ema_dev_nll_at_final_look':e66c[-1],'E0069_raw_min_over_looks_0_to_half':min(rC[:HALF_LOOKS+1]),'E0069_ema_min_over_looks_0_to_half':min(eC[:HALF_LOOKS+1])}
        blocks[seed]['selected_looks_training_subset_nll']=sub69['selected_looks']; blocks[seed]['E0066_training_subset_nll_at_selected_looks']=sub66['selected_looks']
        blocks[seed]['note']='inclusive look indices (192 updates apart in every record); raw callback on the original 64 development graphs; training loss is the mean per-graph training loss during the 192 updates of each look (look 0 has none); training-subset NLL is the first 64 pool rows in original orientation, recorded every 12th look, descriptive only; null where a record has no data in the block. The reference is E0065 for looks <= 1,440 and E0066 after'
        pl69=read(fitdir/'pre_clip_grad_norm_per_look.json'); pl65=read(S.r65/f'{seed}/fit/pre_clip_grad_norm_per_look.json'); pl66=read(S.r66/f'{seed}/fit/pre_clip_grad_norm_per_look.json')
        lookrows=pl69['looks']; refrows=pl65['looks']+pl66['looks']; WL=SWITCH//EVERY
        n69=np.array(read(fitdir/'pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64); n65=np.array(read(S.r65/f'{seed}/fit/pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64); n66=np.array(read(S.r66/f'{seed}/fit/pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64); nref=np.concatenate([n65,n66])
        def lookagg(rs_):
            return {'looks':len(rs_),'median_of_per_look_median_pre_clip_norm':float(np.median([r_['median_pre_clip_norm'] for r_ in rs_])) if rs_ else None,'max_pre_clip_norm':max([r_['max_pre_clip_norm'] for r_ in rs_]) if rs_ else None,'count_above_1e4':sum(r_['count_above_1e4'] for r_ in rs_),'updates_clip_active_norm_above_1000':sum(r_['updates_clip_active_norm_above_1000'] for r_ in rs_),'clip_active_fraction':sum(r_['updates_clip_active_norm_above_1000'] for r_ in rs_)/(EVERY*len(rs_)) if rs_ else None,'median_clip_coefficient':float(np.median([r_['median_clip_coefficient'] for r_ in rs_])) if rs_ else None}
        clipblocks={f'{a_}-{b_}':{'looks':[a_,b_],**lookagg([r_ for r_ in lookrows if a_<=r_['look']<=b_]),'reference_same_looks':lookagg([r_ for r_ in refrows if a_<=r_['look']<=b_])} for a_,b_ in BLOCKS}
        def nstats(x): return {'median_pre_clip_norm':float(np.median(x)),'max_pre_clip_norm':float(x.max()),'count_above_1e4':int((x>1e4).sum()),'updates_norm_above_1000':int((x>S_CLIP).sum()),'clip_active_fraction_at_1000':float((x>S_CLIP).mean()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(x,[1,50,90,99,99.9,100])],'updates':int(len(x)),'all_finite':bool(np.isfinite(x).all())}
        clipsum[seed]={'whole_run_552960_updates':nstats(n69),'warm_phase_updates_1_to_switch_rate_0.004':nstats(n69[:SWITCH]),'after_switch_rate_0.002':nstats(n69[SWITCH:]),'warm_phase_by_look_1_to_switch':lookagg([r_ for r_ in lookrows if r_['look']<=WL]),'after_switch_by_look':lookagg([r_ for r_ in lookrows if r_['look']>WL]),
                       'E0066_matched_reference_E0065_then_E0066_whole_run':nstats(nref),'reference_warm_phase_same_updates':nstats(nref[:SWITCH]),'reference_after_same_updates':nstats(nref[SWITCH:]),'reference_warm_phase_by_look':lookagg([r_ for r_ in refrows if r_['look']<=WL]),'reference_after_by_look':lookagg([r_ for r_ in refrows if r_['look']>WL]),'by_block':clipblocks}
        tn69=read(fitdir/'wide_norm_trajectory.json'); tn66=read(S.r66/f'{seed}/fit/wide_norm_trajectory.json')
        def trj(nr,ne):
            nr=np.array(nr); ne=np.array(ne)
            return {'raw_norm_at_look_0':float(nr[0]),'raw_norm_at_look_360_end_of_warm_phase':float(nr[min(WL,len(nr)-1)]),'raw_norm_at_look_1440':float(nr[min(1440,len(nr)-1)]),'raw_norm_max':float(nr.max()),'raw_norm_max_look':int(nr.argmax()),'raw_norm_at_raw_selected_look':float(nr[loaded['raw']['epoch']]),'ema_norm_at_ema_selected_look':float(ne[loaded['ema']['epoch']]),'raw_norm_final':float(nr[-1]),'ema_norm_final':float(ne[-1]),'raw_norm_every_12_looks':[float(x) for x in nr[::12]],'ema_norm_every_12_looks':[float(x) for x in ne[::12]],'monotone_nondecreasing_fraction':float(np.mean(np.diff(nr)>=0))}
        NK={'branch_out':('branch_out_raw_norm_by_look','branch_out_ema_norm_by_look'),'branch2_out':('branch2_out_raw_norm_by_look','branch2_out_ema_norm_by_look'),'branch_in':('branch_in_raw_norm_by_look','branch_in_ema_norm_by_look'),'branch2_in':('branch2_in_raw_norm_by_look','branch2_in_ema_norm_by_look'),'first_glob':('first_glob_raw_norm_by_look','first_glob_ema_norm_by_look'),'second_glob':('second_glob_raw_norm_by_look','second_glob_ema_norm_by_look'),'first_glob2':('first_glob2_raw_norm_by_look','first_glob2_ema_norm_by_look'),'second_glob2':('second_glob2_raw_norm_by_look','second_glob2_ema_norm_by_look'),'second_wide':('second_wide_raw_norm_by_look','second_wide_ema_norm_by_look'),'third_pass':('third_raw_norm_by_look','third_ema_norm_by_look')}
        norms[seed]={'E0069':{k_:trj(tn69[kr_],tn69[ke_]) for k_,(kr_,ke_) in NK.items()},
                     'E0066_final_raw_and_ema_norms_for_reference':{k_:{'raw_norm_final':float(tn66[kr_][-1]),'ema_norm_final':float(tn66[ke_][-1])} for k_,(kr_,ke_) in NK.items()}}
        fcA=read(fitdir/'free_f1_curve.json'); fcB=read(fitdir/'free_f1_curve_at_E0058_cutoffs.json'); fc65=read(S.r65/f'{seed}/fit/free_f1_curve.json'); fc66A=read(S.r66/f'{seed}/fit/free_f1_curve.json'); fc66B=read(S.r66/f'{seed}/fit/free_f1_curve_at_E0058_cutoffs.json')
        assert fcA['cutoff']==fc65['cutoff']==fc66A['cutoff']==LOCK_CUT2[seed] and fcB['cutoff']==fc66B['cutoff']==LOCK_CUT[seed]
        curves[seed]={}
        for stname,key in (('raw','raw_mean_dev_free_f1'),('ema','ema_mean_dev_free_f1')):
            def slopes(fc_,windows): return {f'looks_{w_}_{NLOOK-1}':dict(zip(('slope_per_10000_updates','points'),f1slope(fc_['looks'],fc_[key],w_,EVERY))) for w_ in windows}
            kmaxA=int(np.argmax(fcA[key])); kmaxB=int(np.argmax(fcB[key]))
            curves[seed][stname]={'at_cutoff_0.52_0.58':{'cutoff':fcB['cutoff'],'E0069_slopes':slopes(fcB,SLOPE_WINDOWS),'E0066_slopes_same_cutoff':slopes(fc66B,SLOPE_WINDOWS),'E0069_max_f1':fcB[key][kmaxB],'E0069_look_of_max':fcB['looks'][kmaxB],'E0069_f1_at_last_look':fcB[key][-1],'E0066_max_f1_over_looks_1441_on':max(fc66B[key]),'E0066_f1_at_last_look':fc66B[key][-1],'E0069_points':len(fcB[key])},
                                  'at_cutoff_0.54_0.64':{'cutoff':fcA['cutoff'],'E0069_slopes':slopes(fcA,SLOPE_WINDOWS),'E0066_slopes_same_cutoff':slopes(fc66A,SLOPE_WINDOWS),'E0069_max_f1':fcA[key][kmaxA],'E0069_look_of_max':fcA['looks'][kmaxA],'E0069_f1_at_last_look':fcA[key][-1],'E0066_f1_at_last_look':fc66A[key][-1],'E0065_f1_at_look_1440':fc65[key][-1],'E0069_points':len(fcA[key])}}
        # curve gap at matched looks: E0069 minus the matched reference (E0065 for looks <= 1,440, E0066 after), EMA and raw development NLL and fixed-cutoff free F1
        def at_(fc_,key_,look_): return fc_[key_][fc_['looks'].index(look_)] if look_ in fc_['looks'] else None
        gaps[seed]={}
        for L_ in MATCH_LOOKS:
            rec={'look':L_,'update':L_*EVERY}
            for kd_,cv_,cr_ in (('raw',rC,r66c),('ema',eC,e66c)): rec[f'{kd_}_dev_nll_E0069']=cv_[L_]; rec[f'{kd_}_dev_nll_reference']=cr_[L_]; rec[f'{kd_}_dev_nll_gap_E0069_minus_reference']=cv_[L_]-cr_[L_]
            for cn_,fown_,frefs_ in (('A_0.54_0.64',fcA,(fc65,fc66A)),('B_0.52_0.58',fcB,(fc66B,))):
                for kd_,key_ in (('raw','raw_mean_dev_free_f1'),('ema','ema_mean_dev_free_f1')):
                    own_=at_(fown_,key_,L_); ref_=None
                    for fr_ in frefs_:
                        ref_=at_(fr_,key_,L_)
                        if ref_ is not None: break
                    rec[f'free_f1_{cn_}_{kd_}_E0069']=own_; rec[f'free_f1_{cn_}_{kd_}_reference']=ref_; rec[f'free_f1_{cn_}_{kd_}_gap_E0069_minus_reference']=(own_-ref_) if (own_ is not None and ref_ is not None) else None
            gaps[seed][str(L_)]=rec
        fe=read(fitdir/'fit_evidence_before_scoring.json')
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates_this_record':TOTAL_UPDATES,'total_updates':TOTAL_UPDATES,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'half_raw_selected_epoch':loaded['raw_half']['epoch'],'half_ema_selected_epoch':loaded['ema_half']['epoch'],'selections':selj,'fit_timing':read(fitdir/'timing.json'),'raw_curve_argmin_epoch':cvC['raw_selected_epoch'],'ema_curve_argmin_epoch':cvC['selected_epoch'],'fit_seconds':fe['fit_seconds'],
                                     'identity_checks':ident,'frozen_tensor_checks':C.frozen_log,'half_budget':hb,'nll_blocks':blocks[seed],'free_f1_curve_summary':curves[seed],'curve_gap_at_matched_looks':gaps[seed],'norm_summary':norms[seed],'candidate_raw_dev_nll_min':cvC['raw_selected_validation_nll'],'candidate_raw_dev_nll_at_final_look':rC[-1],'candidate_ema_dev_nll_min':cvC['selected_validation_nll'],'preflight':C.pre['locked_reference_replay'],'diagnostics':diag_by_seed[seed],'resumable_state_files':['fit'+fs+'/resumable_state_%d.pt'%u_ for u_ in SNAP_UPDATES]+['fit'+fs+'/resumable_end_state.pt'],
                                     'resumable_state_sha256':{('resumable_state_%d.pt'%u_):sha(fitdir/('resumable_state_%d.pt'%u_)) for u_ in SNAP_UPDATES}|{'resumable_end_state.pt':sha(fitdir/'resumable_end_state.pt')},'global_rng_state_at_first_update_equals_E0065':fe['global_rng_state_at_first_update_equals_E0065_end_state_global_rng']}
        baseline.write(summary_path,summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['primary_ema_minus_E0066_ema']
    # graph counts for the primary and the raw secondary
    def graph_counts(vs):
        arr=np.array(vs,dtype=np.float64); pm=arr.mean(axis=0)
        return {'per_seed_graphs_favouring_candidate':{str(s_):int((arr[i]>0).sum()) for i,s_ in enumerate(SEEDS)},'per_seed_graphs_favouring_control':{str(s_):int((arr[i]<0).sum()) for i,s_ in enumerate(SEEDS)},'per_seed_graphs_tied':{str(s_):int((arr[i]==0).sum()) for i,s_ in enumerate(SEEDS)},'graph_paired_graphs_favouring_candidate':int((pm>0).sum()),'graph_paired_graphs_favouring_control':int((pm<0).sum()),'graph_paired_graphs_tied':int((pm==0).sum()),'graphs':int(len(pm))}
    summary['graph_counts']={n:graph_counts(v) for n,v in deltas.items()}
    # descriptive (never used for selection or promotion), EMA and raw at each record's own selected cutoff, graph-paired, default_rng(20261202)
    def desc_contrast(vs,definition):
        b=baseline.bootstrap(vs); res='resolved' if (b['interval_95'][0]>0 or b['interval_95'][1]<0) else 'unresolved'
        return {'definition':definition,'contrast':b,'interval_excludes_zero':res=='resolved','called':res,**graph_counts(vs)}
    e69={s_:np.array(F[s_]['ema'],dtype=np.float64) for s_ in SEEDS}
    summary['descriptive_E0069_half_budget_ema_minus_E0065_ema']=desc_contrast([np.array(F[s_]['ema_half'],dtype=np.float64)-refv['E0065'][s_] for s_ in SEEDS],'E0069 EMA at its earliest EMA development-NLL minimum over looks 0-1,440 (own selection and cutoff) minus E0065 EMA at its sealed selection (looks 1,365 and 1,436, cutoffs 0.61 and 0.60): the warm start at 276,480 updates')
    summary['descriptive_E0069_half_budget_raw_minus_E0065_raw']=desc_contrast([np.array(F[s_]['raw_half'],dtype=np.float64)-refv['E0065_raw'][s_] for s_ in SEEDS],'E0069 raw at its earliest raw development-NLL minimum over looks 0-1,440 minus E0065 raw at its sealed selection (looks 1,323 and 1,414, cutoffs 0.54 and 0.57)')
    summary['descriptive_E0069_half_budget_by_seed']={str(s_):half_info[s_] for s_ in SEEDS}
    summary['descriptive_E0069_ema_minus_E0064_ema']=desc_contrast([e69[s_]-refv['E0064'][s_] for s_ in SEEDS],'E0069 EMA at its selected look and cutoff minus E0064 EMA at its sealed selection (seed 7 look 1,385 cutoff 0.60; seed 17 look 1,397 cutoff 0.65); context only: E0064 is on E0058 recipe at 276,480 updates')
    summary['descriptive_E0069_ema_minus_E0064_ema']['E0064_ema_f1_by_seed']={str(s_):float(refv['E0064'][s_].mean()) for s_ in SEEDS}
    summary['descriptive_E0069_ema_minus_own_raw']={**summary['paired']['ema_minus_raw'],'E0066_own_ema_minus_raw_reference':S.e66sum['paired']['ema_minus_raw'],'note':'against E0066 +0.003750'}
    summary['descriptive_E0069_curve_gap_at_matched_looks_by_seed']={str(s_):gaps[s_] for s_ in SEEDS}
    summary['reference_E0066']={'note':'E0066 locked EMA and raw states (control and matched reference); values from its sealed summary and archive','manifest_sha256':E66_MANIFEST,'ema_checkpoint_sha256':E66_EMA_CK,'raw_checkpoint_sha256':E66_RAW_CK,'ema_refs':{str(k):list(v) for k,v in E66_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E66_RAW_REF.items()},'E0069_primary_ema_minus_E0066_ema':q,'E0069_raw_minus_E0066_raw':summary['paired']['raw_minus_E0066_raw'],'E0069_ema_minus_raw':summary['paired']['ema_minus_raw'],'E0066_own_ema_minus_raw':S.e66sum['paired']['ema_minus_raw']}
    summary['reference_E0065']={'manifest_sha256':E65_MANIFEST,'ema_refs':{str(k):list(v) for k,v in E65_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E65_RAW_REF.items()},'ema_checkpoint_sha256':E65_EMA_CK,'raw_checkpoint_sha256':E65_RAW_CK}
    summary['reference_E0064']={'manifest_sha256':E64_MANIFEST,'ema_refs':{str(k):list(v) for k,v in E64_EMA_REF.items()}}
    summary['pre_clip_gradient_norm_summary_by_seed']={str(s):clipsum[s] for s in SEEDS}; summary['ablation_details']=abl_detail
    summary['selection_table']={str(s):sel_table[s] for s in SEEDS}
    summary['grid_layout']='each grid_f1_per_graph_99_thresholds.npy is saved as (64 graphs, 99 cutoffs), column j = cutoff (j+1)/100; E0056 onward archives (E0066, E0065) are also (64,99) and E0055 (99,64); every archive was oriented by shape on loading and the locked arms were compared with their archives in the (99,64) internal layout (equal exactly)'
    summary['ablation_per_graph_f1_change_ablated_minus_with']={f'{k[0]}/{k[1]}/{k[2]}':{'mean':float(v.mean()),'min':float(v.min()),'max':float(v.max())} for k,v in ablations.items()}
    desc={'split_rng_seed':PERM_SEED,'note':'threshold-only; descriptive, never a decision input; computed from the 99-threshold per-graph grids of the fixed selected states. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    def lockedrow(s_,arm_): return G[(s_,arm_)][round(locked_all[arm_][s_][0]*100)-1]
    locked_all={'E0066_ema':E66_EMA_REF,'E0066_raw':E66_RAW_REF}; CF_ARMS=('E0066_raw','E0066_ema','raw','ema')
    for kind,fn in (('cross_fitted',lambda g: crossfit(g,perm)[0]),('leave_one_out',lambda g: loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in CF_ARMS}
        desc[kind]={'control_recalibrated':{**{f'{arm}_mean_f1':float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in CF_ARMS},'primary_ema_minus_E0066_ema':baseline.bootstrap([per['ema'][s]-per['E0066_ema'][s] for s in SEEDS]),'raw_minus_E0066_raw':baseline.bootstrap([per['raw'][s]-per['E0066_raw'][s] for s in SEEDS]),'ema_minus_raw':baseline.bootstrap([per['ema'][s]-per['raw'][s] for s in SEEDS])},
                    'control_locked':{'E0066_ema_locked_mean_f1':float(np.mean([lockedrow(s,'E0066_ema').mean() for s in SEEDS])),'E0066_raw_locked_mean_f1':float(np.mean([lockedrow(s,'E0066_raw').mean() for s in SEEDS])),'ema_mean_f1':float(np.mean([per['ema'][s].mean() for s in SEEDS])),'raw_mean_f1':float(np.mean([per['raw'][s].mean() for s in SEEDS])),'primary_ema_minus_E0066_ema':baseline.bootstrap([per['ema'][s]-lockedrow(s,'E0066_ema') for s in SEEDS]),'raw_minus_E0066_raw':baseline.bootstrap([per['raw'][s]-lockedrow(s,'E0066_raw') for s in SEEDS])}}
    summary['descriptive_selection_corrected']=desc; summary['nll_blocks_by_seed']={str(s):blocks[s] for s in SEEDS}; summary['free_f1_curve_summary_by_seed']={str(s):curves[s] for s in SEEDS}; summary['norm_summary_by_seed']={str(s):norms[s] for s in SEEDS}
    summary['diagnostics_pooled']={m:{'true_prefix_minus_free_paired_gap':baseline.bootstrap([diag_by_seed[s][m]['prefix']['gap_per_graph'] for s in SEEDS]),'taxonomy_margin_pooled_over_seeds':{k_:qstats(np.concatenate(v_)) for k_,v_ in tax_arrays[m].items()}} for m in ('E0069','E0069_at_E0066_cutoff','E0066')}
    summary['diagnostics_pooled']['gap_E0069_at_selected_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0069']['prefix']['gap_per_graph'],diag_by_seed[s]['E0066']['prefix']['gap_per_graph'])] for s in SEEDS])
    summary['diagnostics_pooled']['gap_E0069_at_E0066_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0069_at_E0066_cutoff']['prefix']['gap_per_graph'],diag_by_seed[s]['E0066']['prefix']['gap_per_graph'])] for s in SEEDS])
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=bool(all(summary['seeds'][str(s)]['identity_checks']['all_passed'] for s in SEEDS) and all(v['passed'] for v in lgate.values()) and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in frg.values()) and all(v['passed'] for v in fpg.values()) and all(v['passed'] for k,v in gate.items() if isinstance(v,dict)) and all(read(pdir/str(s)/'optimizer_gate.json')['passed'] for s in SEEDS) and summary['dual_checks_all_passed'] and summary['labelling_confirmed'] and cgate['passed'] and all(v['passed'] for v in rswg.values()))
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(summary_path,summary); print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
