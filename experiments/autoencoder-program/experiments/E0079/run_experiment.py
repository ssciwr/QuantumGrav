"""E0079 runner: E0076's runner (57a1625f..., itself E0075's de39101a..., E0073 attempt-02's 2cbc788f..., E0072's, H0001 attempt-02's and E0071's) with the fresh per-seed stream (the loaded stream is discarded), the 24,576-row pool, the three-way training-loss split, the train-extra-04 subset NLL and the adapted full-pool and cache-prefix gates (see build_runner.py). Built by build_runner.py."""
"""H0001 attempt-02 runner: E0071/run_experiment.py with cross-host float equalities recorded instead of asserted (see build_runner.py). Built by build_runner.py."""
"""E0071: the rate-0.001 lineage continued. E0070's sealed end state (update 552,960, look 2,880: 12,288-graph pool, Adam 0.001) is resumed with EVERYTHING it holds restored (raw and EMA parameters, Adam moments, step counts and lr 0.001, global RNG state, stream generator, permutation, position, pass counter) and updates 552,961-829,440 (looks 2,881-4,320, stream passes 721-1,440, global passes 2,161-2,880) are run unchanged: same recipe (31 tensors, Adam betas (0.9, 0.999), eps 1e-8, zero decay, clip max_norm 1,000, EMA 0.99), same pool, same stream, same rate. Control: E0066 EMA (locked); raw secondary: E0066 raw (locked); matched reference: E0070 (descriptive). Selection runs over all 4,321 looks (E0070 sealed curves for looks 0-2,880, this record for 2,881-4,320).
Built by build_runner.py from E0070/run_experiment.py (sha abb720ef...)."""
import argparse, copy, csv, glob, hashlib, importlib.util, inspect, json, math, multiprocessing, os, shutil, struct, sys, time, types
import torch.nn.functional as F
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.optim.optimizer import register_optimizer_step_pre_hook as _regpre

SELF=Path(__file__).resolve(); HERE=SELF.parents[1]/'E0071'   # H0001: E0071's folder, so inherited relative paths and their digest checks are unchanged
E79_START=829440; E79_LR0=0.0005; E79_START_PASS=2880   # E0079: the loaded state is E0073's resumable end state at update 829,440 (global pass 2,880), whose group lr is exactly 0.0005; no code writes the rate; its stream is discarded
DENSE_HOOK=None   # E0079: callable (look, raw_state, ema_state, validation_nll) invoked at every look after the EMA evaluation (dense state archive)
XHOST={}   # H0001: cross-host comparisons against arm64-archived values, recorded not asserted
AUDIT=HERE.parents[3]
RUNNER="run_experiment.py"
EXPERIMENT_ID="E0079"; PLAN_SHA="51fc83245591c6def55a25cadf00f6ad91e8e2282650700f50b4bb2079571e7a"; GEN_SHA="d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3"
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
E66_MANIFEST='019d7015ad76b7ab8472199ef6ede5f1b1c5bfd2d5243211c4e526f3632fa65f'; E54_MANIFEST='d9ce367545e73d90015f9ffa2d20ce5a356ff4067872ada85cc9a97f06223257'; E39_MANIFEST='15176a67cc3030c36963c101546ec2ee94a6b7330eedea32ee84063d1fa111db'; DATA03_MANIFEST='0c1b6da92e845ea0ce508722d2a2a2c63da8703b431ac7f02d77ba0e670ef725'
E66_EMA_CK={7:'a14b38b6e368ddf962b71c6a827c3975d87c63ab8d1227d8dfe9ae1654e923ed',17:'d49f7eaa233e7ac844fb0a0453e9b1cd059c4dc8cc405a531e0da02adc876bfe'}; E66_RAW_CK={7:'c19c9542c95e50b5e90acbe87797d888b0a47a86d06d15da58822428a2bcb91a',17:'c5a3bb10904882aa5301b7e8e0604413156badf8a9ab7cb9d1053e47910c92df'}
E66_EMA_EP={7:2817,17:2837}; E66_RAW_EP={7:2697,17:2877}; E66_EMA_REF={7:(.61,0.9557088660076261),17:(.59,0.9574747271835804)}; E66_RAW_REF={7:(.54,0.9511707602068782),17:(.57,0.9545125095173717)}
E66_TOTAL=552960; E66_FIT_SECONDS=15014.282284167013
E70_MANIFEST='1a414a8f5b4aa4861c752d9a38237951fd83164dcd22243eefbe8bc98bbaa5b2'; E70_TOTAL=552960; E70_LOOKS=2881; E70_PASSES=2160; E70_STREAM_PASSES=720   # E0070's sealed record: 552,960 updates, looks 0-2,880 (curves include E0065's looks 0-1,440), 2,160 global passes of which 720 are stream passes of the 12,288-graph pool
UPD_E65=276480; UPD_E70=276480   # updates in E0065's first half and in E0070's segment
E70_END_SHA={7:'6c76f5ea42f3eddefc829dd9eeb3fcfddadb24ec2c0391883d99418cfb6c5ff3',17:'a506d69c260be96b5239f43197bbefd636270b4e9c23b4238593f584ad4da73e'}
E70_RAW_HASH2880={7:'1f4491d7e34431c2ea1266d809c38368ea5a7f3a6dc0693f2f7cf69059c11bd1',17:'6f3e907344a7ebc013bb958e46c6763d4b95a3c8261833c7e2efc230ad50c8d3'}
E70_NLL2880={7:(27.927650451660156,31.33966636657715),17:(27.678232192993164,29.703018188476562)}   # (EMA, raw) development NLL at look 2,880, float32 values at full precision (plan)
E70_EMA_CK={7:'23e7ff2e0fb84577cec640e939fb0afae377fbe414692da10cdd199f1ed80d1d',17:'802f8c5d07fee603e7494046a6ea58d45fb805b8354cad234e8148d13b143aed'}; E70_RAW_CK={7:'8be0d48895293f8f727433b7e1606071d9d65ffcba822205c52d6fa7cce747f4',17:'96d5e776c476a04a80dd490d116a522a6b2db3a6231eabf35e88fb5b887394e2'}
E70_EMA_EP={7:2851,17:2864}; E70_RAW_EP={7:2848,17:2792}
E70_EMA_REF={7:(.52,0.9590984946116805),17:(.65,0.9593289168551564)}; E70_RAW_REF={7:(.59,0.9569851886481047),17:(.59,0.9559844937175512)}
E70_EMA_MINUS_RAW=0.002729; E66_EMA_MINUS_RAW=0.003750   # plan reference values for the EMA-minus-own-raw contrast
E70_REVIEW_END={'ema_nll_slope_looks_2640_2880':{7:-0.73,17:-0.69},'looks_between_ema_nll_minimum_and_end':{7:29,17:16},'ema_f1_slope_per_10000_cutoffs_0.54_0.64':{7:0.00019,17:0.00020},'ema_f1_slope_per_10000_cutoffs_0.52_0.58':{7:0.00009,17:-0.00001}}   # batch-14 review values, quoted in the plan
E67_MANIFEST='4757bc3d0c2e57c8c6407694fc1105c7d431b10a90feb976f7f2d545ffaf78f5'; E68_MANIFEST='2674df0f5c26497f30d5fade000a525631e895e4b157ee15a450e0cbc6be505b'
E67_EMA_EP={7:2795,17:2566}; E67_EMA_REF={7:(.58,0.9575854493305087),17:(.64,0.9576630871742964)}; E67_EMA_CK_PREFIX={7:'84598bbd',17:'75b88662'}
E68_EMA_EP={7:2777,17:2842}; E68_EMA_REF={7:(.65,0.958536327816546),17:(.63,0.9597413558512926)}; E68_EMA_CK_PREFIX={7:'ff3416c9',17:'f4994bf8'}
STREAM_SEED0=20261216; NNEW3=6144; SEED03=105760; NPOOL65=6144; PB=768; NNEW4=6144; NNEW5=6144; SEED04=111904; SEED05=118048; CS_COMMIT='67c21ae2f462326e6a27aa8470f06c466da59cbe'   # PB: batches per pass in this record (24,576 / 32); E0065's passes have 192, E0070-E0076's 384; the fresh stream is manual_seed(20261216 + seed)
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
EPOCHS32=1440; E65_TOTAL=276480; LR0=1e-3; ATOMS=64; EVERY=192; EVERY_GATE=24; BATCH=32; NPOOL33=3072; NPOOL12=12288; NPOOL=24576; NPILOT=384; NNEW=2688; NNEW2=3072; SEED02=102688; PASS_BATCHES=192; PASSES=1440; DATA04_MANIFEST='fcd3e730e310b950cd7c61ed15e342e91c6b0199df5f81093fa75b5aadbe1856'; DATA05_MANIFEST='8bc58cec7092f876cea56f4b0bc927bd8c36086f162f76502a60c22993164466'; DATA01_MANIFEST="b4598dd45995b151081a00228f8211b520582b668cf52ee984d7201f4c14fa1e"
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
SMOKE=bool(os.environ.get('E0071_SMOKE'))
SEG_UPDATES=276480; SNAP_UPDATES=(622080,725760,760320)
END_WIN=4080; E70_WIN=2640; BLOCKS=((2760,2880),(3480,3600),(4200,4320))   # end-of-budget window (looks 4,080-4,320), E0070's window (looks 2,640-2,880), NLL block medians
if SMOKE:   # non-evidential end-to-end smoke test: load E0070's end state and run 768 updates (looks 2,881-2,884, stream passes 721-722), snapshots at +384 and +576
    SEG_UPDATES=768; CURVE_STEP=2; BLOCKS=((2760,2880),(2881,2882),(2883,2884)); END_WIN=2882; SUB_EVERY=2; SNAP_UPDATES=(E70_TOTAL+384,E70_TOTAL+576)
TOTAL_UPDATES=E70_TOTAL+SEG_UPDATES   # 829,440 (smoke: 553,728)
NLOOK=TOTAL_UPDATES//EVERY+1; NSEG=SEG_UPDATES//EVERY   # 4,321 looks (smoke 2,885); NSEG looks are new
ARMS=('E0066_raw','E0066_ema','raw','ema','raw_trunc','ema_trunc'); TRUNC_ARMS=('raw_trunc','ema_trunc')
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
def fit_pool(S,model,seed,N,total_updates,every,train_fn,val_fn,internal=None,source_state=None,log_every=120,optimizer_factory=None,before_step=None,boundary_check=None,after_step=None,at_end=None,resume=None,clip=None,snap=None):
    e0002=S.e0002; trainable=e0002.HEAD+e0002.ENCODER
    model.requires_grad_(False); params=[]
    for name,value in model.named_parameters():
        if name.startswith(trainable): params.append(value.requires_grad_(True))
    assert optimizer_factory is not None   # no default rate in the training path
    assert clip==S_CLIP   # no default clip in the training path: 1,000
    optimizer=optimizer_factory(params)
    order=torch.Generator(device='cpu').manual_seed(STREAM_SEED0+seed)   # E0079: the fresh per-seed stream; a loaded E0073 stream is discarded in the resume branch below (a state saved by this record restores its own)
    assert N%e0002.BATCH==0 and total_updates%every==0 and N==NPOOL
    per_pass=N//e0002.BATCH
    U0=resume['updates'] if resume else 0; L0=resume['looks_done'] if resume else 0   # updates and looks already done before a resumed segment
    trace=[None]*U0; sources=['M']*U0; rows=[]; clipnorms=[]; best=float('inf'); best_state=None; best_look=None; split_rows=[]
    egm=dict.fromkeys(e0002.ENCODER,0.0); started=time.perf_counter()
    def look(training):
        nonlocal best,best_state,best_look
        model.eval()
        with torch.no_grad(): value=val_fn(model,L0+len(rows)).mean().item()
        assert value<float('inf')
        if value<best: best=value; best_look=L0+len(rows); best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
        rows.append((L0+len(rows),float(np.mean(training)) if training else '',value))
        if training:
            ta=np.array(training,dtype=np.float64); tn=np.array(training_new,dtype=bool); tn2=np.array(training_new2,dtype=bool); assert len(ta)==len(tn)==len(tn2); m0=~tn; m1=tn&~tn2; m2=tn2
            split_rows.append({'look':L0+len(rows)-1,'train_loss_original_rows_0_6143':float(ta[m0].mean()) if m0.any() else None,'train_loss_train_extra_03_rows_6144_12287':float(ta[m1].mean()) if m1.any() else None,'train_loss_new_rows_12288_24575':float(ta[m2].mean()) if m2.any() else None,'presentations_original':int(m0.sum()),'presentations_train_extra_03':int(m1.sum()),'presentations_new':int(m2.sum())})
        if log_every and (L0+len(rows))%log_every==1: print(f"Seed {seed} look {L0+len(rows)-1} (update {len(trace)}): {value:.6f}",flush=True)
        if boundary_check is not None: boundary_check(L0+len(rows)-1,optimizer,params,model,trace,sources)
    pass_idx=0; perm=None; pos=0; seen=[]; training=[]; training_new=[]; training_new2=[]
    def loop_state():
        if perm is None: g_=torch.Generator(device='cpu'); g_.set_state(order.get_state()); nxt=torch.randperm(N,generator=g_)[:e0002.BATCH].tolist()   # fresh stream before its first pass: peek without advancing
        elif pos<per_pass: nxt=perm[pos*e0002.BATCH:(pos+1)*e0002.BATCH].tolist()
        else: g_=torch.Generator(device='cpu'); g_.set_state(order.get_state()); nxt=torch.randperm(N,generator=g_)[:e0002.BATCH].tolist()   # peek at the next pass without advancing the stream
        return {'order_state':order.get_state().clone(),'pass_idx':pass_idx,'perm':(perm.clone() if perm is not None else torch.zeros(0,dtype=torch.int64)),'pos':pos,'seen':list(seen),'training':list(training),'training_new':list(training_new),'stream':'E0079','updates':len(trace),'looks_done':L0+len(rows),'next_batch_indices':nxt}
    restore_checks=None
    if resume:   # E0079: E0073's resumable end state (stream label 'E0071': generator, permutation, position, seen and next-batch indices are DISCARDED, the fresh per-seed stream starts at a pass boundary; every other field is restored exactly) or this record's own resumable state (stream label 'E0079': restored completely)
        assert resume['stream'] in ('E0071','E0079') and len(resume['training'])==0 and resume['updates']>=E70_TOTAL
        optimizer.load_state_dict(resume['adam'])
        _exp_lr=E79_LR0   # E0079: the loaded 829,440 state and every state saved inside this constant-rate segment carry 0.0005 (asserted below, never set)
        assert len(optimizer.param_groups)==1 and all(g_['lr']==_exp_lr for g_ in optimizer.param_groups)   # asserted, never set at load
        torch.set_rng_state(resume['global_rng_state'].clone()); pass_idx=resume['pass_idx']; training=list(resume['training']); training_new=list(resume['training_new'])
        if resume['stream']=='E0079':
            order.set_state(resume['order_state']); perm=resume['perm'].clone(); pos=resume['pos']; seen=list(resume['seen'])
            restore_checks={'adam_one_group_lr_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==_exp_lr,'global_rng_state_equal_loaded_bitwise':bool(torch.equal(torch.get_rng_state(),resume['global_rng_state'])),'stream_generator_state_equal_loaded':bool(torch.equal(order.get_state(),resume['order_state'])),'permutation_equal_loaded':bool(torch.equal(perm,resume['perm'])),'position_equal_loaded':pos==resume['pos'],'pass_counter_equal_loaded':pass_idx==resume['pass_idx'],'seen_equal_loaded':seen==list(resume['seen']),'next_batch_indices_equal_loaded':loop_state()['next_batch_indices']==resume['next_batch_indices']}
        else:
            assert resume['pass_idx']==E79_START_PASS and resume['updates']==E79_START   # E0073's end state: the loaded stream fields are never read below
            perm=None; pos=0; seen=[]; fresh_=torch.Generator(device='cpu').manual_seed(STREAM_SEED0+seed)
            restore_checks={'adam_one_group_lr_as_loaded':len(optimizer.param_groups)==1 and optimizer.param_groups[0]['lr']==_exp_lr,'global_rng_state_equal_loaded_bitwise':bool(torch.equal(torch.get_rng_state(),resume['global_rng_state'])),'stream_generator_state_equals_fresh_manual_seed_20261216_plus_seed':bool(torch.equal(order.get_state(),fresh_.get_state())),'stream_generator_state_differs_from_loaded':not bool(torch.equal(order.get_state(),resume['order_state'])),'fresh_stream_starts_at_a_pass_boundary_without_permutation_position_or_seen':perm is None and pos==0 and seen==[],'pass_counter_equal_loaded_2880':pass_idx==resume['pass_idx']==E79_START_PASS,'training_lists_empty':len(training)==0 and len(training_new)==0}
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
                trace.append(indices.tolist()); sources.append('M'); training.extend(loss.detach().tolist()); training_new.extend((indices>=NPOOL65).tolist()); training_new2.extend((indices>=NPOOL12).tolist()); seen.extend(indices.tolist())
                if len(trace)%every==0: look(training); training=[]; training_new=[]; training_new2=[]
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
    return {'optimizer_steps':len(trace),'passes_started':pass_idx,'looks':len(rows),'ema_selected_internal_look':best_look,'ema_selected_internal_nll':best,'encoder_param_changes':changes,'encoder_changes_positive':enc_ok,'decoder_frozen_mismatch':frozen_mismatch,'looks_count_ok':L0+len(rows)==total_updates//every+1,'encoder_grad_max':egm,'clip_max_norm_used':clip,'seconds':time.perf_counter()-started,'pre_clip_grad_norms':clipnorms,'train_loss_split_rows':split_rows,'restore_checks':restore_checks},trace,sources,rows

def setup(a):
    S=SimpleNamespace(); S.a=a
    out=a.output.resolve(strict=True); root=a.archive_root.resolve(strict=True); S.out=out; S.root=root
    assert sha(SELF)==sha(out/'launch-records'/a.launch_label/'source-snapshots'/RUNNER); S.runner_sha=sha(SELF)  # this launch's snapshot equals the executed runner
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
            row=e66_all['seeds'][str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,('E0066',kd_,s_); S.e66[(s_,kd_)]=row
        for rel in (f'{s_}/per_graph.json',f'{s_}/fit/actual_update_trace.json',f'{s_}/fit/batch_source_log.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/free_f1_curve.json',f'{s_}/fit/free_f1_curve_at_E0058_cutoffs.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/pre_clip_grad_norms.json',f'{s_}/fit/pre_clip_grad_norm_per_look.json',f'{s_}/fit/wide_norm_trajectory.json',f'{s_}/fit/training_subset_nll.json',f'{s_}/fit/resumable_end_state.pt'): verify(S.r66/rel)
    assert abs(np.mean([E66_EMA_REF[s][1] for s in SEEDS])-0.9565918)<5e-8 and abs(np.mean([E66_RAW_REF[s][1] for s in SEEDS])-0.9528417)<1e-7   # the plan's 0.9528417 is the mean 0.95284163495 rounded up in the 7th decimal; per-seed values are locked exactly
    S.r67=root/'E0067/attempt-01'; reg(S.r67,S.r67/'artifact-manifest.json',E67_MANIFEST,'E0067'); verify(S.r67/'summary.json'); e67_all=read(S.r67/'summary.json'); assert e67_all['all_checks_passed'] is True and e67_all['experiment_id']=='E0067'; S.e67sum=e67_all
    S.r68=root/'E0068/attempt-01'; reg(S.r68,S.r68/'artifact-manifest.json',E68_MANIFEST,'E0068'); verify(S.r68/'summary.json'); e68_all=read(S.r68/'summary.json'); assert e68_all['all_checks_passed'] is True and e68_all['experiment_id']=='E0068'; S.e68sum=e68_all
    S.e67_ck_sha={}; S.e68_ck_sha={}
    for s_ in SEEDS:
        for rid_,rt_,sm_,CKP_,REF_,EP_,ckd_ in (('E0067',S.r67,e67_all,E67_EMA_CK_PREFIX,E67_EMA_REF,E67_EMA_EP,S.e67_ck_sha),('E0068',S.r68,e68_all,E68_EMA_CK_PREFIX,E68_EMA_REF,E68_EMA_EP,S.e68_ck_sha)):
            ckd_[s_]=verify(rt_/f'{s_}/ema/checkpoint.pt'); assert ckd_[s_].startswith(CKP_[s_]),(rid_,'EMA checkpoint',s_)
            assert load_grid(rt_/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(rt_/f'{s_}/ema/grid_f1_per_graph_99_thresholds.npy')
            row=sm_['seeds'][str(s_)]['arms']['ema']; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-12,(rid_,'ema',s_)
            for rel in (f'{s_}/per_graph.json',f'{s_}/fit/ema_validation_curve.json',f'{s_}/fit/ema_selected_internal/learning_curve.csv',f'{s_}/fit/training_subset_nll.json'): verify(rt_/rel)
    assert abs(np.mean([E67_EMA_REF[s][1] for s in SEEDS])-0.9576243)<1e-6 and abs(np.mean([E68_EMA_REF[s][1] for s in SEEDS])-0.9591389)<1e-6
    S.r70=root/'E0070/attempt-01'; reg(S.r70,S.r70/'artifact-manifest.json',E70_MANIFEST,'E0070'); verify(S.r70/'summary.json'); e70_all=read(S.r70/'summary.json'); assert e70_all['all_checks_passed'] is True and e70_all['experiment_id']=='E0070'; S.e70sum=e70_all; S.e70={}; S.e70_ck_sha={}; S.e70_end_sha={}
    for s_ in SEEDS:
        for kd_,CK_,EP_,REF_ in (('raw',E70_RAW_CK,E70_RAW_EP,E70_RAW_REF),('ema',E70_EMA_CK,E70_EMA_EP,E70_EMA_REF)):
            S.e70_ck_sha[(s_,kd_)]=verify(S.r70/f'{s_}/{kd_}/checkpoint.pt'); assert S.e70_ck_sha[(s_,kd_)]==CK_[s_],('E0070 checkpoint',s_,kd_)
            assert load_grid(S.r70/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy').shape==(99,64); verify(S.r70/f'{s_}/{kd_}/grid_f1_per_graph_99_thresholds.npy')
            row=e70_all['seeds'][str(s_)]['arms'][kd_]; assert (row['threshold'],row['checkpoint_epoch'])==(REF_[s_][0],EP_[s_]) and abs(row['validation_free_f1']-REF_[s_][1])<=1e-15,('E0070',kd_,s_); S.e70[(s_,kd_)]=row
            st_=e70_all['selection_table'][str(s_)][kd_]; assert (st_['look'],st_['cutoff'],st_['checkpoint_sha256'])==(EP_[s_],REF_[s_][0],CK_[s_]) and abs(st_['f1']-REF_[s_][1])<=1e-15,('E0070 selection_table',s_,kd_)
        for rel in ('per_graph.json','fit/actual_update_trace.json','fit/row_dual_flags.npy','fit/ema_validation_curve.json','fit/free_f1_curve.json','fit/free_f1_curve_at_E0058_cutoffs.json','fit/ema_selected_internal/learning_curve.csv','fit/pre_clip_grad_norms.json','fit/pre_clip_grad_norm_per_look.json','fit/wide_norm_trajectory.json','fit/training_subset_nll.json','fit/train_loss_split.json'): verify(S.r70/f'{s_}/{rel}')
        S.e70_end_sha[s_]=verify(S.r70/f'{s_}/fit/resumable_end_state.pt'); assert S.e70_end_sha[s_]==E70_END_SHA[s_],('E0070 end state',s_)
    verify(S.r70/'preflight/dual_checks.json'); S.e70dual=read(S.r70/'preflight/dual_checks.json')
    assert abs(np.mean([E70_EMA_REF[s][1] for s in SEEDS])-0.9592137)<1e-7 and abs(np.mean([E70_RAW_REF[s][1] for s in SEEDS])-0.9564848)<1e-7
    S.r54=root/'E0054/attempt-01'; assert S.digest(S.r54/'artifact-manifest.json')==E54_MANIFEST; S.r39=root/'E0039/attempt-01'; assert S.digest(S.r39/'artifact-manifest.json')==E39_MANIFEST   # locked inputs named by the plan (train-extra-03 loading follows E0054's runner)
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
    d3=a.data_dir3.resolve(strict=True); dm3=d3/'artifact-manifest.json'; man3=read(dm3); S.data3_manifest_sha=sha(dm3); assert S.data3_manifest_sha==a.data3_manifest_sha==DATA03_MANIFEST
    for x in man3['artifacts']: assert (d3/x['path']).stat().st_size==x['size_bytes'] and sha(d3/x['path'])==x['sha256'],x
    assert man3['generator_sha256']==GEN_SHA and man3['count']==NNEW3 and man3['base_seed']==SEED03 and man3['atoms']==ATOMS
    count3,n3,seed3,new3_edges=read_links(d3/'links.bin'); assert (count3,n3,seed3)==(NNEW3,ATOMS,SEED03)
    tr_edges=edge_lists(raw_train_cover); dv_edges=edge_lists(raw_dev_cover)
    fp_tr=[fingerprint(e) for e in tr_edges]; fp_dv=[fingerprint(e) for e in dv_edges]; fp_new=[fingerprint(e) for e in new_edges]
    assert fp_tr==[r['ordered_cover_sha256'] for r in cohort['train']] and fp_dv==[r['ordered_cover_sha256'] for r in cohort['validation']]
    assert [g['ordered_cover_sha256'] for g in man['graphs']]==fp_new and [g['edge_count'] for g in man['graphs']]==[len(e) for e in new_edges] and [g['seed'] for g in man['graphs']]==[100000+k for k in range(1,NNEW+1)]
    fp_new2=[fingerprint(e) for e in new2_edges]
    assert [g['ordered_cover_sha256'] for g in man2['graphs']]==fp_new2 and [g['edge_count'] for g in man2['graphs']]==[len(e) for e in new2_edges] and [g['seed'] for g in man2['graphs']]==[SEED02+k for k in range(1,NNEW2+1)]
    new_cover=tensor_from_edges(new_edges); assert bool(baseline.valid_cover(new_cover).all())
    new2_cover=tensor_from_edges(new2_edges); assert bool(baseline.valid_cover(new2_cover).all()); S.new2_cover=new2_cover
    fp_new3=[fingerprint(e) for e in new3_edges]
    assert [g['ordered_cover_sha256'] for g in man3['graphs']]==fp_new3 and [g['edge_count'] for g in man3['graphs']]==[len(e) for e in new3_edges] and [g['seed'] for g in man3['graphs']]==[SEED03+k for k in range(1,NNEW3+1)]
    new3_cover=tensor_from_edges(new3_edges); assert bool(baseline.valid_cover(new3_cover).all()); S.new3_cover=new3_cover
    pool_edges=tr_edges+new_edges+new2_edges+new3_edges; fp_pool=fp_tr+fp_new+fp_new2+fp_new3   # rows 0-6,143: E0065's pool in its row order (pilot 384, train-extra-01, train-extra-02); rows 6,144-12,287: train-extra-03 in E0054's order
    pool_cover=torch.cat([raw_train_cover,new_cover,new2_cover,new3_cover]); assert pool_cover.shape==(NPOOL12,ATOMS,ATOMS); S.pool65_fp_sha256=hashlib.sha256(''.join(fp_tr+fp_new+fp_new2).encode()).hexdigest()
    du_edges=[dual_edges(e) for e in pool_edges]; du_cover=tensor_from_edges(du_edges); fp_du=[fingerprint(e) for e in du_edges]
    c1={'edge_counts_unchanged':all(len(x)==len(y) for x,y in zip(pool_edges,du_edges)),'every_source_below_destination':all(u<v for e in du_edges for u,v in e) and all(u<v for e in pool_edges for u,v in e),
        'all_valid_ordered_cover_reductions':bool(baseline.valid_cover(du_cover).all()),'edge_lists_have_no_duplicates':all(len(set(e))==len(e) for e in du_edges),
        'tensor_flip_agrees_with_edge_level_dual':bool(torch.equal(du_cover,pool_cover.flip(-1).flip(-2).transpose(-1,-2))),'dual_graph_count':len(du_edges)}
    c2={'double_dual_edge_lists_equal_original':all(dual_edges(d)==e for d,e in zip(du_edges,pool_edges)),'double_dual_tensor_equal_original':bool(torch.equal(tensor_from_edges([dual_edges(d) for d in du_edges]),pool_cover))}
    set_pool=set(fp_pool); set_dv=set(fp_dv); selfdual=[i for i in range(NPOOL12) if fp_du[i]==fp_pool[i]]
    c3={'self_dual_pool_count':len(selfdual),'self_dual_new_count':sum(1 for i in selfdual if i>=NPILOT),'self_dual_train_extra_02_count':sum(1 for i in selfdual if NPOOL33<=i<NPOOL65),'self_dual_train_extra_03_count':sum(1 for i in selfdual if i>=NPOOL65),'self_dual_pilot_count':sum(1 for i in selfdual if i<NPILOT),'self_dual_pool_indices':selfdual,
        'dual_equals_other_pool_fingerprint_count':sum(1 for i in range(NPOOL12) if fp_du[i]!=fp_pool[i] and fp_du[i] in set_pool),'dual_equals_development_fingerprint_count':sum(1 for f in fp_du if f in set_dv),
        'duplicate_pool_fingerprints':NPOOL12-len(set_pool),'duplicate_dual_fingerprints':NPOOL12-len(set(fp_du)),'pool_development_overlap':len(set_pool&set_dv)}
    dual_ok=all(v for k,v in {**c1,**c2}.items() if isinstance(v,bool)) and all(c3[k]==0 for k in ('dual_equals_other_pool_fingerprint_count','dual_equals_development_fingerprint_count','duplicate_pool_fingerprints','duplicate_dual_fingerprints','pool_development_overlap'))
    S.dual_checks={'labelling':{'generator_sha256':GEN_SHA,'generator_asserts_time_order_on_every_cover':'@assert atoms[source][1] < atoms[destination][1]' in GEN_PATH.read_text(),'all_pool_covers_have_source_below_destination':bool(all((g.triu(diagonal=1)==g).all() for g in (pool_cover,raw_dev_cover)))},
                   'check1_valid_duals':c1,'check2_double_dual':c2,'check3_no_collisions':c3,'data_manifest_sha256':S.data_manifest_sha,'data3_manifest_sha256':S.data3_manifest_sha,'all_passed':dual_ok}
    S.dual_ok=dual_ok and S.dual_checks['labelling']['generator_asserts_time_order_on_every_cover'] and S.dual_checks['labelling']['all_pool_covers_have_source_below_destination']
    S.selfdual_count=len(selfdual)
    S.pool_cover,S.du_cover,S.raw_train_cover,S.raw_dev_cover=pool_cover,du_cover,raw_train_cover,raw_dev_cover
    if not S.dual_ok:
        baseline.write(out/'dual_checks_FAILED.json',S.dual_checks); raise SystemExit('DUAL CHECKS FAILED')
    S.dev=prepare(raw_dev_cover); S.train=prepare(pool_cover); S.train_d=prepare(du_cover); S.target=S.dev[-2]
    t384=prepare(raw_train_cover); assert all(torch.equal(x[:NPILOT],y) for x,y in zip(S.train,t384))
    t6144=prepare(pool_cover[:NPOOL65]); S.dual_checks['prepare_first_6144_rows_equal_E0065_pool_preparation']=all(torch.equal(x[:NPOOL65],y) for x,y in zip(S.train,t6144)); S.dual_checks['pool_rows_0_6143_cover_equal_E0065_loading_path']=bool(torch.equal(pool_cover[:NPOOL65],torch.cat([raw_train_cover,new_cover,new2_cover]))); S.dual_checks['pool_rows_6144_12287_equal_train_extra_03_generated_covers']=bool(torch.equal(pool_cover[NPOOL65:],new3_cover)); S.dual_checks['pool_rows_0_6143_fingerprint_list_sha256']=S.pool65_fp_sha256; del t6144; assert S.dual_checks['prepare_first_6144_rows_equal_E0065_pool_preparation'] and S.dual_checks['pool_rows_0_6143_cover_equal_E0065_loading_path'] and S.dual_checks['pool_rows_6144_12287_equal_train_extra_03_generated_covers']
    t3072=prepare(pool_cover[:NPOOL33]); S.dual_checks['prepare_first_3072_rows_equal_E0033_style_preparation']=all(torch.equal(x[:NPOOL33],y) for x,y in zip(S.train,t3072))   # pool rows 0..383 equal the 384-graph preparation exactly
    e70d=S.e70dual; S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']={'pool_rows_0_6143_fingerprint_list_sha256_equals_E0070_sealed':S.dual_checks['pool_rows_0_6143_fingerprint_list_sha256']==e70d['pool_rows_0_6143_fingerprint_list_sha256'],'train_extra_03_manifest_sha256_equals_E0070_sealed':S.data3_manifest_sha==e70d['data3_manifest_sha256'],'dual_check_results_equal_E0070_sealed':all(S.dual_checks[k_]==e70d[k_] for k_ in ('check1_valid_duals','check2_double_dual','check3_no_collisions')),'pool_rows_0_12287_fingerprint_list_sha256':hashlib.sha256(''.join(fp_pool).encode()).hexdigest()}
    assert S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']['pool_rows_0_6143_fingerprint_list_sha256_equals_E0070_sealed'] and S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']['train_extra_03_manifest_sha256_equals_E0070_sealed'] and S.dual_checks['pool_rows_equal_E0070_loaded_pool_by_the_same_loader']['dual_check_results_equal_E0070_sealed']
    # ---------------- E0079: the pool is extended to 24,576 rows. Rows 0-12,287 are E0076's pool (every check above ran on them unchanged); rows 12,288-18,431 are train-extra-04, rows 18,432-24,575 train-extra-05 ----------------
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
    ck70r=torch.load(S.r70/f'{seed}/raw/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck70r['epoch']==E70_RAW_EP[seed] and sha(S.r70/f'{seed}/raw/checkpoint.pt')==E70_RAW_CK[seed]
    ctl70r=createB(); ctl70r.load_state_dict({k:v.clone() for k,v in ck70r['model'].items()},strict=True); ctl70r.eval()
    ck70e=torch.load(S.r70/f'{seed}/ema/checkpoint.pt',weights_only=True,map_location='cpu'); assert ck70e['epoch']==E70_EMA_EP[seed] and sha(S.r70/f'{seed}/ema/checkpoint.pt')==E70_EMA_CK[seed]
    ctl70e=createB(); ctl70e.load_state_dict({k:v.clone() for k,v in ck70e['model'].items()},strict=True); ctl70e.eval()
    C.ctl70r,C.ck70r,C.ctl70e,C.ck70e=ctl70r,ck70r,ctl70e,ck70e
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
    def pool_rows_nll(model,start,n=SUB_ROWS):
        """Per-graph development-style link NLL on pool rows start..start+n-1 (original orientation), same link_nll and frozen-reference cache construction as development validation (the cache rows are independent of the chunking: see cache_prefix_gate). Descriptive."""
        sub=tuple(p[start:start+n] for p in S.train); cch=S.cache_likelihood(reference,sub,encode(reference,sub),32)
        with torch.no_grad(): return S.link_nll(model,(encode(model,sub),*S.collate(cch,list(range(n)))[1:]))
    C.pool_rows_nll=pool_rows_nll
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
        def sub_nll_new(model):
            """Descriptive: the first 64 train-extra-03 rows (pool rows 6,144-6,207), original orientation, same link_nll and frozen-reference cache. Never used for selection."""
            sub=tuple(p[NPOOL65:NPOOL65+SUB_ROWS] for p in S.train)
            with torch.no_grad(): return S.link_nll(model,(encode(model,sub),*S.collate(C.view.cache[NPOOL65:NPOOL65+SUB_ROWS],list(range(SUB_ROWS)))[1:]))
        C.sub_nll_new=sub_nll_new
        def sub_nll_new4(model):
            """Descriptive: the first 64 train-extra-04 rows (pool rows 12,288-12,351), original orientation, same link_nll and frozen-reference cache. Never used for selection."""
            sub=tuple(p[NPOOL12:NPOOL12+SUB_ROWS] for p in S.train)
            with torch.no_grad(): return S.link_nll(model,(encode(model,sub),*S.collate(C.view.cache[NPOOL12:NPOOL12+SUB_ROWS],list(range(SUB_ROWS)))[1:]))
        C.sub_nll_new4=sub_nll_new4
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
    _xk=('model_state_sha256_equals_E0058_archived_raw_hash_look0','look0_raw_nll_equals_E0058_archived_exact','look0_ema_nll_equals_E0058_archived_exact')
    XHOST.setdefault(seed,{})['E0058_start_identity_archive_keys']={k:s52[k] for k in _xk}; XHOST[seed]['E0058_look0_nll_host_minus_archived']=v20.mean().item()-r55c['raw_validation_nll_by_epoch'][0]
    s52['all']=all(v for k,v in s52.items() if k not in _xk); wide_flags['start_identity_E0058_all']=s52['all']; assert s52['all'],s52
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
    for name,model,(q,f) in (('E0019',reference,REF19[seed]),('E0023',control,REF23[seed]),('E0032_raw',ctl32r,E32_RAW_REF[seed]),('E0032_ema',ctl32e,S.e32_ema_ref[seed][:2]),('E0033_raw',ctl33r,E33_RAW_REF[seed]),('E0038_raw',ctl38r,(S.e38[seed]['threshold'],S.e38[seed]['validation_free_f1'])),('E0042_raw',ctl42r,(S.e42[seed]['threshold'],S.e42[seed]['validation_free_f1'])),('E0044_raw',ctl44r,(S.e44[seed]['threshold'],S.e44[seed]['validation_free_f1'])),('E0047_raw',ctl47r,E47_RAW_REF[seed]),('E0048_raw',ctl48r,E48_RAW_REF[seed]),('E0048_ema',ctl48e,E48_EMA_REF[seed]),('E0050_ema',ctl50e,E50_EMA_REF[seed]),('E0051_raw',ctl51r,E51_RAW_REF[seed]),('E0051_ema',ctl51e,E51_EMA_REF[seed]),('E0052_ema',ctl52e,E52_EMA_REF[seed]),('E0055_raw',ctl55r,E55_RAW_REF[seed]),('E0055_ema',ctl55e,E55_EMA_REF[seed]),('E0058_raw',ctl58r,E58_RAW_REF[seed]),('E0058_ema',ctl58e,E58_EMA_REF[seed]),('E0065_raw',ctl65r,E65_RAW_REF[seed]),('E0065_ema',ctl65e,E65_EMA_REF[seed]),('E0070_raw',ctl70r,E70_RAW_REF[seed]),('E0070_ema',ctl70e,E70_EMA_REF[seed]),('E0066_raw',ctl66r,E66_RAW_REF[seed]),('E0066_ema',ctl66e,E66_EMA_REF[seed])):
        with torch.no_grad(): pred=S.rollout(model,model.residual(encode(model,dev)),q)
        got=S.pack(S.metrics(pred.unsqueeze(1),target))['f1']; replay[name]={'threshold':q,'f1':got,'locked_f1':f,'abs_error':abs(got-f)}
    with torch.no_grad(): p38=S.rollout(ctl38r,ctl38r.residual(encode(ctl38r,dev)),S.e38[seed]['threshold'])
    f38=S.metrics(p38.unsqueeze(1),target)['f1'][:,0].double().numpy(); r38rows=read(S.r38/f'{seed}/per_graph.json'); st38=np.array([r['raw']['matched']['f1'] for r in r38rows])
    replay['E0038_raw_per_graph_rows_max_abs_diff']=float(np.abs(f38-st38).max())
    with torch.no_grad(): p42=S.rollout(ctl42r,ctl42r.residual(encode(ctl42r,dev)),S.e42[seed]['threshold'])
    f42=S.metrics(p42.unsqueeze(1),target)['f1'][:,0].double().numpy(); r42rows=read(S.r42/f'{seed}/per_graph.json'); st42=np.array([r['raw']['matched']['f1'] for r in r42rows])
    replay['E0042_raw_per_graph_rows_max_abs_diff']=float(np.abs(f42-st42).max())
    with torch.no_grad(): p44=S.rollout(ctl44r,ctl44r.residual(encode(ctl44r,dev)),S.e44[seed]['threshold'])
    f44=S.metrics(p44.unsqueeze(1),target)['f1'][:,0].double().numpy(); r44rows=read(S.r44/f'{seed}/per_graph.json'); st44=np.array([r['raw']['matched']['f1'] for r in r44rows])
    replay['E0044_raw_per_graph_rows_max_abs_diff']=float(np.abs(f44-st44).max())
    for nm_,mdl_,rt_,thr_,kd_ in (('E0047',ctl47r,S.r47,E47_RAW_REF[seed][0],'raw'),('E0048',ctl48r,S.r48,E48_RAW_REF[seed][0],'raw'),('E0048_ema',ctl48e,S.r48,E48_EMA_REF[seed][0],'ema'),('E0050_ema',ctl50e,S.r50,E50_EMA_REF[seed][0],'ema'),('E0051',ctl51r,S.r51,E51_RAW_REF[seed][0],'raw'),('E0051_ema',ctl51e,S.r51,E51_EMA_REF[seed][0],'ema'),('E0052_ema',ctl52e,S.r52,E52_EMA_REF[seed][0],'ema'),('E0055_raw',ctl55r,S.r55,E55_RAW_REF[seed][0],'raw'),('E0055_ema',ctl55e,S.r55,E55_EMA_REF[seed][0],'ema'),('E0058',ctl58r,S.r58,E58_RAW_REF[seed][0],'raw'),('E0058_ema',ctl58e,S.r58,E58_EMA_REF[seed][0],'ema'),('E0065',ctl65r,S.r65,E65_RAW_REF[seed][0],'raw'),('E0065_ema',ctl65e,S.r65,E65_EMA_REF[seed][0],'ema'),('E0070',ctl70r,S.r70,E70_RAW_REF[seed][0],'raw'),('E0070_ema',ctl70e,S.r70,E70_EMA_REF[seed][0],'ema'),('E0066',ctl66r,S.r66,E66_RAW_REF[seed][0],'raw'),('E0066_ema',ctl66e,S.r66,E66_EMA_REF[seed][0],'ema')):
        with torch.no_grad(): pp_=S.rollout(mdl_,mdl_.residual(encode(mdl_,dev)),thr_)
        ff_=S.metrics(pp_.unsqueeze(1),target)['f1'][:,0].double().numpy(); rr_=read(rt_/f'{seed}/per_graph.json'); ss_=np.array([r[kd_]['matched']['f1'] for r in rr_])
        replay[nm_+('_raw' if kd_=='raw' else '')+'_per_graph_rows_max_abs_diff']=float(np.abs(ff_-ss_).max())
    XHOST.setdefault(seed,{})['locked_reference_replay_within_1e-6']={k_:(v_['abs_error']<=1e-6 if isinstance(v_,dict) else v_<=1e-6) for k_,v_ in replay.items()}
    C.pre={'E0023_start_epoch':ck20['epoch'],'E0019_epoch':ck19['epoch'],'E0023_start_checkpoint_sha256':CK23[seed],'E0019_checkpoint_sha256':CK19[seed],'E0032_raw_checkpoint_sha256':E32_RAW_CK[seed],'epoch_zero_callback_max_abs_error_vs_E0023_start_state':(v20-original_vec(candidate)).abs().max().item(),
           'epoch_zero_callback_mean':v20.mean().item(),'saved_E0023_start_scalar':ck20['validation_nll'],'ema_epoch_zero_equals_start_state_exactly':flags['ema0_state'],'ema_epoch_zero_vector_equals_raw_exactly':flags['ema0_vec'],'ema_swap_restores_exactly':flags['swap_restore'],
           'candidate_initial_state_exact':flags_init,'perturbed_codes_differ':flags['codes_differ'],'perturbed_validation_differs':flags['val_differs'],'perturbed_cached_vs_uncached_validation_max_abs_error':flags['perturbed_cached_vs_uncached_max_abs'],'state_restored_exactly':flags['restored'],'third_pass_checks':third_flags,'widening_checks':wide_flags,'locked_reference_replay':replay,'frozen_tensor_count_checked':frozen_log,
           'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'E0032_ema_locked':{'threshold':S.e32_ema_ref[seed][0],'f1':S.e32_ema_ref[seed][1],'epoch':S.e32_ema_ref[seed][2]}}
    if caches: C.pre['cache_build_seconds']=C.cache_seconds
    return C

def run_fit(S,C,view,total_updates,rev,internal=None,log_every=0,optimizer_factory=None,track_updates=False,at_end=None,every=EVERY,curve_cut=None,control=False,boundary_check=None,resume=None,sub=False,curve_cut2=None,snap=None):
    """control=True rebuilds E0058's model (its own start state, 25 tensors) in memory and runs the same loop. resume=a saved resumable end state: the segment continues from it (raw, EMA, Adam, stream generator and position). sub=True records the training-subset NLL at every SUB_EVERY-th look."""
    C.rev=rev; C.flag_log=[]; upd_hashes=[]
    if resume: resume=copy.deepcopy(resume)   # torch's Optimizer.load_state_dict aliases same-dtype state tensors: never let a run mutate the caller's saved state
    cand=C.new_control() if control else C.new_candidate(); names=C.names_ctl if control else C.names
    if resume: cand.load_state_dict({k:v.clone() for k,v in resume['raw'].items()},strict=True)
    ema=EMA(cand,names)
    if resume: ema.ema={k:v.clone() for k,v in resume['ema'].items()}; ema.pending=bool(resume['ema_pending']); ema.updates=int(resume['ema_updates'])
    L0=resume['looks_done'] if resume else 0
    seed=C.seed; wide=hasattr(cand,'second_wide'); glob=hasattr(cand,'second_glob'); branch=hasattr(cand,'branch_out'); glob2=hasattr(cand,'second_glob2'); branch2=hasattr(cand,'branch2_out')
    st={'best':float('inf'),'best_state':None,'best_epoch':None,'rbest':float('inf'),'rbest_state':None,'rbest_epoch':None,'third_norm':[],'third_norm_ema':[],'wide_norm':[],'wide_norm_ema':[],'first_wide_norm':[],'first_wide_norm_ema':[],'glob_norm':[],'glob_norm_ema':[],'first_glob_norm':[],'first_glob_norm_ema':[],'raw_hash2':[],'third_grad_first':None,'third_norm_u24':None,'wide_grad_u1':None,'wide_grad_u2':None,'wide_norm_u24':None,'glob_grad_u1':None,'glob_grad_u2':None,'glob_norm_u24':None,'state_u1':None,'curve':[],'rcurve':[],'raw_hash':[],'epoch0_state':None,'f1_looks':[],'f1_raw':[],'f1_ema':[],'branch_out_norm':[],'branch_out_norm_ema':[],'branch_in_norm':[],'branch_in_norm_ema':[],'branch_grad_u1':None,'branch_grad_u2':None,'branch_out_norm_u24':None,'raw_hash_shared':[],'glob2_norm':[],'glob2_norm_ema':[],'first_glob2_norm':[],'first_glob2_norm_ema':[],'glob2_grad_u1':None,'glob2_grad_u2':None,'glob2_norm_u24':None,'branch2_out_norm':[],'branch2_out_norm_ema':[],'branch2_in_norm':[],'branch2_in_norm_ema':[],'branch2_grad_u1':None,'branch2_grad_u2':None,'branch2_out_norm_u24':None,'f1_raw2':[],'f1_ema2':[],'grad_u1_all':None,'sub_looks':[],'sub_raw':[],'sub_ema':[],'sub_new_raw':[],'sub_new_ema':[],'sub_new4_raw':[],'sub_new4_ema':[],'end_state':None,'dist_mean_abs':[],'dist_l2':[],'t_val':0.0,'t_f1':0.0,'t_sub':0.0}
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
        if DENSE_HOOK is not None: DENSE_HOOK(epoch,{k:v.detach().clone() for k,v in model.state_dict().items()},ema.state(),value)
        with torch.no_grad():   # per-look raw-to-EMA parameter distance over all trainable tensors (descriptive): mean absolute element difference and global L2 norm
            ds_=0.0; d2_=0.0; ne_=0
            for n_,p_ in model.named_parameters():
                if n_ in ema.ema: dd_=p_.detach().double()-ema.ema[n_].double(); ds_+=float(dd_.abs().sum()); d2_+=float((dd_**2).sum()); ne_+=dd_.numel()
            st['dist_mean_abs'].append(ds_/ne_); st['dist_l2'].append(d2_**0.5)
        if sub and epoch%SUB_EVERY==0:
            t0_=time.perf_counter(); st['sub_looks'].append(epoch); st['sub_raw'].append(float(C.sub_nll(model).mean())); st['sub_ema'].append(float(ema.evaluate(lambda: C.sub_nll(model)).mean())); st['sub_new_raw'].append(float(C.sub_nll_new(model).mean())); st['sub_new_ema'].append(float(ema.evaluate(lambda: C.sub_nll_new(model)).mean())); st['sub_new4_raw'].append(float(C.sub_nll_new4(model).mean())); st['sub_new4_ema'].append(float(ema.evaluate(lambda: C.sub_nll_new4(model)).mean())); st['t_sub']+=time.perf_counter()-t0_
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
    with lrlog: result,trace,sources,rows=fit_pool(S,cand,seed,view.N,total_updates,every,train_ema,val_ema,internal,{k:v.detach().clone() for k,v in cand.state_dict().items()},log_every=log_every,optimizer_factory=optimizer_factory,before_step=bstep,after_step=astep,at_end=at_end_w,boundary_check=boundary_check,resume=resume,clip=S_CLIP,snap=snap_w or None)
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

def e70_ref(S,seed):
    """E0070's sealed curves (looks 0-2,880; looks 0-1,440 are E0065's, verified in E0070), verified against its manifest."""
    base=S.r70/str(seed); cv=read(base/'fit/ema_validation_curve.json')
    ref={'hashes':cv['raw_state_sha256_by_epoch'],'rnll':cv['raw_validation_nll_by_epoch'],'enll':cv['validation_nll_by_epoch'],'cv':cv}
    assert len(ref['rnll'])==E70_LOOKS and len(ref['hashes'])==E70_LOOKS and len(ref['enll'])==E70_LOOKS
    assert min(range(E70_LOOKS),key=lambda i:(ref['enll'][i],i))==E70_EMA_EP[seed]==cv['selected_epoch'] and min(range(E70_LOOKS),key=lambda i:(ref['rnll'][i],i))==E70_RAW_EP[seed]==cv['raw_selected_epoch']
    return ref

def regen_stream(seed,passes,skip=0):
    """Independent regeneration of the stream: a fresh torch.Generator seeded 20261216+seed, randperm(24576) per pass, each cut into 768 batches of 32; `skip` passes are advanced first. Returns (batches of passes skip+1..passes as an int64 array, those passes' permutations, generator state after the skipped passes, the permutation of pass `skip` or None, generator state after all passes)."""
    g=torch.Generator(device='cpu').manual_seed(STREAM_SEED0+seed); last=None
    for _ in range(skip): last=torch.randperm(NPOOL,generator=g)
    st_skip=g.get_state().clone(); perms=[torch.randperm(NPOOL,generator=g) for _ in range(passes-skip)]
    return np.array([b.tolist() for p in perms for b in p.split(BATCH)],dtype=np.int64),perms,st_skip,last,g.get_state().clone()

def end_state_load(S,seed):
    path=S.r70/f'{seed}/fit/resumable_end_state.pt'; assert sha(path)==E70_END_SHA[seed]==S.e70_end_sha[seed]
    return torch.load(path,weights_only=True,map_location='cpu')

def loaded_state_gate(S,C,es):
    """Loaded-state gate: E0070's sealed end state, loaded for this seed, is the look-2,880 state of E0070's own record, carries lr 0.001, and carries the stream state of 720 independently regenerated passes. Every boolean is a gating key."""
    seed=C.seed; r70=e70_ref(S,seed); names=C.names
    keys_ok=set(es)=={'raw','ema','ema_pending','ema_updates','adam','order_state','pass_idx','perm','pos','seen','training','training_new','stream','updates','looks_done','next_batch_indices','global_rng_state'}
    raw_hash=state_hash(es['raw']); ad=es['adam']; pg=ad['param_groups']; steps=sorted({int(v['step']) for v in ad['state'].values()})
    model=C.new_candidate(); model.load_state_dict({k:v.clone() for k,v in es['raw'].items()},strict=True); model.eval()
    ema=EMA(model,names); ema.ema={k:v.clone() for k,v in es['ema'].items()}; ema.pending=bool(es['ema_pending']); ema.updates=int(es['ema_updates'])
    raw_state_before={k:v.detach().clone() for k,v in model.state_dict().items()}
    rawvec=C.validation(model); ema.sync(); emavec=ema.evaluate(lambda: C.validation(model)); restored=all(torch.equal(model.state_dict()[k],v) for k,v in raw_state_before.items())
    frozen=bool(C.frozen_equal(es['raw'],'E0070_end_state_raw'))
    ema_state_hash=state_hash(ema.state()); nxt=es['next_batch_indices']
    reg,perms,st720,perm720,_fin=regen_stream(seed,E70_STREAM_PASSES+1,skip=E70_STREAM_PASSES); p721=perms[0]
    g=torch.Generator(device='cpu'); g.set_state(es['order_state']); nextperm=torch.randperm(NPOOL,generator=g)
    chk={'keys_exactly_the_17_registered_keys':keys_ok,'end_state_file_sha256':S.e70_end_sha[seed],'end_state_file_sha256_equals_plan_and_E0070_manifest':S.e70_end_sha[seed]==E70_END_SHA[seed],
         'raw_state_sha256':raw_hash,'raw_state_sha256_equals_E0070_sealed_look_2880':raw_hash==r70['hashes'][E70_LOOKS-1],'raw_state_sha256_equals_plan_constant':raw_hash==E70_RAW_HASH2880[seed],'raw_state_has_31_trainable_tensors':all(n in es['raw'] for n in names) and len(names)==NPARAMS==31,
         'ema_state_sha256':ema_state_hash,'ema_tensor_hash':state_hash(es['ema']),
         'update_counter_552960':int(es['updates'])==E70_TOTAL,'looks_done_2881_looks_0_to_2880':int(es['looks_done'])==E70_LOOKS,'last_look_index_2880':int(es['looks_done'])-1==2880,'ema_updates_552960':int(es['ema_updates'])==E70_TOTAL,'pass_idx_2160':int(es['pass_idx'])==E70_PASSES,'pos_384_end_of_pass':int(es['pos'])==PB,
         'training_lists_empty_at_look_boundary':len(es['training'])==0 and len(es['training_new'])==0,'seen_is_full_pass':sorted(es['seen'])==list(range(NPOOL)),'stream_label_is_E0070':es['stream']=='E0070','ema_pending_false_at_look_boundary':es['ema_pending'] is False,
         'adam_step_counts':steps,'adam_all_31_tensors_552960_steps':steps==[E70_TOTAL] and len(ad['state'])==NPARAMS==31,'adam_one_group_31_params_lr_0.001_zero_decay_betas_eps':len(pg)==1 and len(pg[0]['params'])==31 and pg[0]['lr']==LR0 and pg[0]['weight_decay']==0 and tuple(pg[0]['betas'])==(0.9,0.999) and pg[0]['eps']==1e-8,
         'raw_nll_equals_plan_look_2880_bitwise':rawvec.mean().item()==E70_NLL2880[seed][1],'raw_nll_equals_E0070_curve_look_2880_bitwise':rawvec.mean().item()==r70['rnll'][E70_LOOKS-1],'raw_nll':rawvec.mean().item(),
         'ema_nll_equals_plan_look_2880_bitwise':emavec.mean().item()==E70_NLL2880[seed][0],'ema_nll_equals_E0070_curve_look_2880_bitwise':emavec.mean().item()==r70['enll'][E70_LOOKS-1],'ema_nll':emavec.mean().item(),
         'swap_restore_exact':restored,'decoder_and_frozen_tensors_equal_E0019_start':frozen,
         'loaded_order_state_equals_state_of_independent_generator_after_720_passes':bool(torch.equal(es['order_state'],st720)),'loaded_perm_equals_regenerated_pass_720':bool(torch.equal(es['perm'],perm720)),'loaded_perm_is_permutation_of_12288_pool':bool(torch.equal(es['perm'].sort().values,torch.arange(NPOOL))),
         'loaded_next_batch_indices_equal_first_32_of_regenerated_pass_721':nxt==p721[:BATCH].tolist() and nxt==reg[0].tolist(),'loaded_generator_next_permutation_equals_regenerated_pass_721':bool(torch.equal(nextperm,p721)),
         'loaded_pass_idx_2160_even_so_global_pass_2161_is_original_orientation_and_2162_dual':int(es['pass_idx'])%2==0 and ((int(es['pass_idx'])+1)%2==1) and ((int(es['pass_idx'])+2)%2==0),'global_rng_state_present_and_nonempty':bool(es['global_rng_state'].numel()>0)}
    req=[k for k,v in chk.items() if isinstance(v,bool)]   # every boolean is gating
    chk['passed']=bool(all(chk[k] for k in req)); chk['seed']=seed
    return chk

def resume_gate(S,C,odir,es):
    """Resume-equality gate from the loaded state: 192 continuous updates (updates 552,961-553,152) against 96 updates, resumable state saved under the attempt's preflight directory and reloaded (weights_only), 96 more. Raw, EMA, Adam (including lr), stream generator state, permutation, position, next-batch indices and the global RNG state must be bitwise equal (all gating). The batch trace of the 192 updates must also equal the independently regenerated stream pass 721 prefix and be original orientation."""
    zero=torch.zeros(NPOOL,dtype=torch.bool); view=C.view
    A=run_fit(S,C,view,E70_TOTAL+192,zero,optimizer_factory=adam_factory,every=192,resume=es)
    B1=run_fit(S,C,view,E70_TOTAL+96,zero,optimizer_factory=adam_factory,every=96,resume=es)
    odir=Path(odir); odir.mkdir(parents=True,exist_ok=True); path=odir/'resume_gate_state_96.pt'; assert not path.exists(); torch.save(B1.st['end_state'],path); reloaded=torch.load(path,weights_only=True,map_location='cpu')   # kept (never deleted), under E0071/attempt-01/preflight*/
    B2=run_fit(S,C,view,E70_TOTAL+192,zero,optimizer_factory=adam_factory,every=96,resume=reloaded)
    a,b=A.st['end_state'],B2.st['end_state']
    def teq(x,y): return set(x)==set(y) and all(torch.equal(x[k],y[k]) for k in x)
    def adam_eq(x,y):
        sx,sy=x['state'],y['state']
        return set(sx)==set(sy) and all(set(sx[k])==set(sy[k]) and all(torch.equal(sx[k][n],sy[k][n]) for n in sx[k]) for k in sx) and x['param_groups']==y['param_groups']
    t721=regen_stream(C.seed,E70_STREAM_PASSES+1,skip=E70_STREAM_PASSES)[0][:192]; s721='O'*192
    atr=np.array(A.trace[E70_TOTAL:],dtype=np.int64); srcA=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in A.flags)
    chk={'raw_state_bitwise_equal':teq(a['raw'],b['raw']),'ema_state_bitwise_equal':teq(a['ema'],b['ema']),'ema_pending_and_update_count_equal':(a['ema_pending'],a['ema_updates'])==(b['ema_pending'],b['ema_updates']),'adam_state_bitwise_equal':adam_eq(a['adam'],b['adam']),'adam_lr_equal_and_0.001':a['adam']['param_groups'][0]['lr']==b['adam']['param_groups'][0]['lr']==LR0,
         'adam_step_counts_equal_553152':sorted({int(v['step']) for v in a['adam']['state'].values()})==[E70_TOTAL+192]==sorted({int(v['step']) for v in b['adam']['state'].values()}),
         'next_batch_indices_equal':a['next_batch_indices']==b['next_batch_indices'],'stream_generator_state_equal':bool(torch.equal(a['order_state'],b['order_state'])),'global_rng_state_equal_bitwise':bool(torch.equal(a['global_rng_state'],b['global_rng_state'])),'pass_position_equal':(a['pass_idx'],a['pos'],a['updates'])==(b['pass_idx'],b['pos'],b['updates']) and b['looks_done']==a['looks_done']+1,'current_pass_permutation_equal':bool(torch.equal(a['perm'],b['perm'])),
         'second_half_batches_equal':A.trace[E70_TOTAL+96:E70_TOTAL+192]==B2.trace[E70_TOTAL+96:E70_TOTAL+192],'second_half_orientation_equal':bool(np.array_equal(A.flags[96:192],B2.flags)),'final_look_ema_nll_equal':A.st['curve'][-1]==B2.st['curve'][-1],'final_look_raw_nll_equal':A.st['rcurve'][-1]==B2.st['rcurve'][-1],
         'saved_state_reloaded_with_weights_only':True,'segment_one_updates_96_and_second_segment_updates_96':B1.result['optimizer_steps']==E70_TOTAL+96 and B2.result['optimizer_steps']==E70_TOTAL+192 and len(B2.flags)==96,
         'stream_updates_552961_to_553152_equal_independently_regenerated_pass_721_prefix':bool(np.array_equal(atr,t721)),'orientation_updates_552961_to_553152_all_original_pass_2161':srcA==s721,
         'lr_log_0.001_on_all_updates_continuous_and_resumed':all(x==[LR0] for x in A.lrlog.lrs) and all(x==[LR0] for x in B1.lrlog.lrs) and all(x==[LR0] for x in B2.lrlog.lrs),
         'restore_checks_all_true_continuous_and_both_resumes':all(A.result['restore_checks'].values()) and all(B1.result['restore_checks'].values()) and all(B2.result['restore_checks'].values()),
         'looks_labelled_2881_in_continuous_run':a['looks_done']==E70_LOOKS+1}
    chk['passed']=all(v for v in chk.values() if isinstance(v,bool)); chk['seed']=C.seed; chk['next_batch_indices']=a['next_batch_indices'][:8]; chk['state_file']=str(path)
    chk['continuous_192_update_seconds_incl_one_look']=A.result['seconds']; chk['restore_checks_continuous']=A.result['restore_checks']
    return chk

def full_pool_gate(S,C,es):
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

def pool_gate_and_bench(S,C,workers,bench):
    """Replay of the E0066, E0065 and E0070 raw and EMA 99-threshold grids against their archives (process pool first, sequential fallback). bench is unused (kept for the call signature)."""
    target=S.target; info={'seed':C.seed,'workers':workers}; gp={}; arch={}; models={'E0066_raw':(C.ctl66r,S.r66,'raw'),'E0066_ema':(C.ctl66e,S.r66,'ema'),'E0065_raw':(C.ctl65r,S.r65,'raw'),'E0065_ema':(C.ctl65e,S.r65,'ema'),'E0070_raw':(C.ctl70r,S.r70,'raw'),'E0070_ema':(C.ctl70e,S.r70,'ema')}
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
    ap.add_argument('--main-checkout',required=True,type=Path); ap.add_argument('--archive-root',required=True,type=Path); ap.add_argument('--output',required=True,type=Path); ap.add_argument('--data-dir',required=True,type=Path); ap.add_argument('--data-dir2',required=True,type=Path); ap.add_argument('--data2-manifest-sha',required=True); ap.add_argument('--data-dir3',required=True,type=Path); ap.add_argument('--data3-manifest-sha',required=True)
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
        lg={}; fg={}; pg={}; rgt={}; bench=None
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
            es=end_state_load(S,seed)
            cpg=cache_prefix_gate(S,C); baseline.write(pdir/str(seed)/'cache_prefix_gate.json',cpg); print('cache prefix gate seed',seed,cpg['passed'],flush=True)
            if not cpg['passed']: raise SystemExit('CACHE PREFIX GATE FAILED '+json.dumps(cpg))
            lg[seed]=loaded_state_gate(S,C,es); baseline.write(pdir/'loaded_state_gate.json',{str(k):v for k,v in lg.items()}); print('loaded-state gate seed',seed,lg[seed]['passed'],flush=True)
            if not lg[seed]['passed']: raise SystemExit('LOADED STATE GATE FAILED '+json.dumps({k:v for k,v in lg[seed].items() if v is False or k=='passed'}))
            rgt[seed]=resume_gate(S,C,pdir/str(seed),es); baseline.write(pdir/'resume_gate.json',{str(k):v for k,v in rgt.items()}); print('resume-equality gate (from the loaded state, new stream) seed',seed,rgt[seed]['passed'],flush=True)
            if not rgt[seed]['passed']: raise SystemExit('RESUME EQUALITY / STREAM GATE FAILED '+json.dumps({k:v for k,v in rgt[seed].items() if v is False or k=='passed'}))
            sec=rgt[seed]['continuous_192_update_seconds_incl_one_look']; proj=sec/192*276480; smoke_t=None
            try: smoke_t=read(out/'smoke-test'/str(seed)/'fit'/'timing.json')
            except Exception: pass
            proj_smoke=(smoke_t['fit_seconds_wall']/(smoke_t['updates']-E70_TOTAL)*276480) if smoke_t else None
            proj_used=max(proj,proj_smoke or 0.0); proj12=1.2*proj_used
            baseline.write(pdir/str(seed)/'time_projection.json',{'preflight_192_updates_incl_one_look_seconds':sec,'projected_fit_seconds_per_seed_from_preflight':proj,'smoke_fit_seconds_per_update_times_276480':proj_smoke,'projection_used_max_of_the_two':proj_used,'projection_times_1.2':proj12,'E0070_fit_seconds_both_seeds_for_276480_updates':15932.372482061386,'plan_expectation_seconds_per_seed':'about 4.4-4.6 hours (15,900-16,600 s)','plan_stop_threshold_seconds':42600,'exceeds_threshold':bool(proj12>42600),'note':'single-process preflight timing; the real fit runs the two seeds as parallel processes and adds two free-F1 curves and the training-subset NLL'})
            print('time projection seed',seed,round(proj),'s per seed; x1.2 =',round(proj12),flush=True)
            if proj12>42600: raise SystemExit('TIME PROJECTION x1.2 EXCEEDS 42,600 s: '+str(proj12))
            fg[seed]=full_pool_gate(S,C,es); baseline.write(pdir/'full_pool_gate.json',{str(k):v for k,v in fg.items()}); print('full-pool/stream gate seed',seed,fg[seed]['passed'],flush=True)
            if not fg[seed]['passed']: raise SystemExit('FULL POOL GATE FAILED '+json.dumps(fg[seed]))
            pg[seed],b=pool_gate_and_bench(S,C,a.pool_workers,bench=False)
            if b is not None: bench=b
            baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}); print('pool gate seed',seed,pg[seed],flush=True)
            if bench is not None: baseline.write(pdir/'timing_benchmark.json',bench)
        baseline.write(pdir/'pool_gate.json',{str(k):v for k,v in pg.items()}|{'use_pool_for_scoring':all(v['use_pool'] for v in pg.values())})
        print('preflight done',round(elapsed(),1),flush=True); return
    if a.mode=='fit':
        seed=a.seed; sfx=own; assert seed in SEEDS
        for g_ in ('loaded_state_gate.json','resume_gate.json','full_pool_gate.json'): assert {k:v for k,v in json.loads((pdir/g_).read_text()).items() if k!='non_evidential'}[str(seed)]['passed'],g_
        assert json.loads((pdir/'closure_input_gate.json').read_text())['passed']
        for d in ('raw','ema','fit'): (out/str(seed)/(d+sfx)).mkdir(parents=True,exist_ok=False)
        (out/str(seed)/('README'+sfx+'.txt')).write_text('E0071 attempt, this launch only. The fit resumes E0070 sealed end state (update 552,960, look 2,880; raw, EMA, Adam including lr 0.001, the global RNG state, the stream generator, the permutation, the position and the pass counter all restored; nothing discarded, reseeded or set) and runs updates 552,961-829,440 (looks 2,881-4,320, stream passes 721-1,440, global passes 2,161-2,880) of E0065 recipe at the constant rate 0.001 on the 12,288-graph pool (E0065 rows 0-6,143 plus train-extra-03 rows 6,144-12,287), stream torch.Generator seeded 20261215+seed, randperm(12288) per pass, 384 batches of 32, duals on even global passes.\nraw/ and ema/ hold the earliest raw / EMA development-NLL minima over all 4,321 looks (E0070 sealed curves for looks 0-2,880, this record for looks 2,881-4,320); if the minimum lies in looks 0-2,880 the checkpoint is a byte copy of E0070 selected state.\nfit/ema_selected_internal/ holds the raw weights at the EMA-selected look WITHIN THIS SEGMENT and the learning curve of looks 2,881-4,320 written by fit_pool; it is not a raw-selected fit output.\nfit/actual_update_trace.json and fit/batch_source_log.json cover updates 552,961-829,440 only (first_update recorded); fit/row_dual_flags.npy has one row per update of the segment.\nfit/free_f1_curve.json is the descriptive free-rollout F1 curve (every 6th look, raw and EMA) at 0.54 (seed 7) / 0.64 (seed 17); fit/free_f1_curve_at_E0058_cutoffs.json is at 0.52 / 0.58. Never used for selection.\nfit/training_subset_nll.json holds the descriptive training-subset NLL (first 64 pool rows, and first 64 train-extra-03 rows = pool rows 6,144-6,207; original orientation) every 12th look of this segment and at the selected looks.\nfit/train_loss_split.json holds the mean training loss per look split by original rows (0-6,143) and new rows (6,144-12,287).\nfit/raw_ema_distance.json holds per look the mean absolute element difference and the global L2 distance between the raw and EMA trainable parameters.\nfit/resumable_state_622080.pt, resumable_state_725760.pt, resumable_state_760320.pt and resumable_end_state.pt hold the raw and EMA tensors, Adam moments and step counts, the stream generator state and position, the look index and the next-batch indices after updates 622,080, 725,760, 760,320 and 829,440.\nfit/wide_norm_trajectory.json holds the Frobenius norms of the added tensors at every look of this segment (first_look recorded).\nfit/pre_clip_grad_norms.json holds the pre-clip global gradient norm of every update of the segment (clip max_norm 1,000); fit/pre_clip_grad_norm_per_look.json holds per look the median, maximum, count above 1e4 and clip-active fraction.\n')
        C=seed_ctx(S,seed,True); baseline.write(out/str(seed)/('preflight'+sfx+'.json'),C.pre); fitdir=out/str(seed)/('fit'+sfx); internal=fitdir/'ema_selected_internal'
        zero=torch.zeros(NPOOL,dtype=torch.bool); es=end_state_load(S,seed)
        r70=e70_ref(S,seed); assert state_hash(es['raw'])==r70['hashes'][E70_LOOKS-1]==E70_RAW_HASH2880[seed] and int(es['updates'])==E70_TOTAL and int(es['looks_done'])==E70_LOOKS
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
        t=time.perf_counter(); R=run_fit(S,C,C.view,TOTAL_UPDATES,zero,internal,log_every=60,optimizer_factory=adam_factory,at_end=at_end,every=EVERY,curve_cut=LOCK_CUT2[seed],curve_cut2=LOCK_CUT[seed],sub=True,resume=es,snap=snap); fit_seconds=time.perf_counter()-t
        st,lrlog,result,trace,sources,ema=R.st,R.lrlog,R.result,R.trace,R.sources,R.ema; rc=st['rcurve']; clipn=result.pop('pre_clip_grad_norms'); split_rows=result.pop('train_loss_split_rows')
        seg_trace=trace[E70_TOTAL:]
        # ---- write every fit output before any post-fit assertion ----
        rawdir=out/str(seed)/('raw'+sfx); emadir=out/str(seed)/('ema'+sfx)
        baseline.write(fitdir/'adam_final_step_counts.json',step_info)
        baseline.write(fitdir/'per_update_optimizer.json',{'optimizer':'torch.optim.Adam','count':len(lrlog.lrs),'group_count':1,'weight_decay_zero_all_updates':all(x==[0] for x in lrlog.wds),'constant_learning_rate':LR0,'distinct_learning_rates':sorted({x[0] for x in lrlog.lrs}),'first_update':E70_TOTAL+1})
        baseline.write(fitdir/'free_f1_curve.json',{'descriptive_only':True,'never_used_for_selection':True,'cutoff':LOCK_CUT2[seed],'cutoff_source':'E0055 EMA cutoffs (0.54 seed 7, 0.64 seed 17) at which E0058 and E0065 sealed free_f1_curve.json were recorded; looks of this segment only (first look 2,881)','look_step':CURVE_STEP,'update_per_look':EVERY,'looks':st['f1_looks'],'raw_mean_dev_free_f1':st['f1_raw'],'ema_mean_dev_free_f1':st['f1_ema']})
        baseline.write(fitdir/'free_f1_curve_at_E0058_cutoffs.json',{'descriptive_only':True,'never_used_for_selection':True,'cutoff':LOCK_CUT[seed],'cutoff_source':'E0058 EMA cutoffs (0.52 seed 7, 0.58 seed 17) at which E0059 sealed free_f1_curve.json was recorded; looks of this segment only (first look 2,881)','look_step':CURVE_STEP,'update_per_look':EVERY,'looks':st['f1_looks'],'raw_mean_dev_free_f1':st['f1_raw2'],'ema_mean_dev_free_f1':st['f1_ema2']})
        baseline.write(fitdir/'wide_norm_trajectory.json',{'norm':'Frobenius','first_look':E70_LOOKS,'look_count':len(st['wide_norm']),'update_per_look':EVERY,'second_wide_raw_norm_by_look':st['wide_norm'],'second_wide_ema_norm_by_look':st['wide_norm_ema'],'first_wide_raw_norm_by_look':st['first_wide_norm'],'first_wide_ema_norm_by_look':st['first_wide_norm_ema'],'second_glob_raw_norm_by_look':st['glob_norm'],'second_glob_ema_norm_by_look':st['glob_norm_ema'],'first_glob_raw_norm_by_look':st['first_glob_norm'],'first_glob_ema_norm_by_look':st['first_glob_norm_ema'],'branch_out_raw_norm_by_look':st['branch_out_norm'],'branch_out_ema_norm_by_look':st['branch_out_norm_ema'],'branch_in_raw_norm_by_look':st['branch_in_norm'],'branch_in_ema_norm_by_look':st['branch_in_norm_ema'],'second_glob2_raw_norm_by_look':st['glob2_norm'],'second_glob2_ema_norm_by_look':st['glob2_norm_ema'],'first_glob2_raw_norm_by_look':st['first_glob2_norm'],'first_glob2_ema_norm_by_look':st['first_glob2_norm_ema'],'branch2_out_raw_norm_by_look':st['branch2_out_norm'],'branch2_out_ema_norm_by_look':st['branch2_out_norm_ema'],'branch2_in_raw_norm_by_look':st['branch2_in_norm'],'branch2_in_ema_norm_by_look':st['branch2_in_norm_ema'],'third_raw_norm_by_look':st['third_norm'],'third_ema_norm_by_look':st['third_norm_ema']})
        cn_=np.array(clipn,dtype=np.float64)
        baseline.write(fitdir/'pre_clip_grad_norms.json',{'clip_max_norm':S_CLIP,'first_update':E70_TOTAL+1,'updates_clipped':int(sum(1 for x in clipn if x>S_CLIP)),'updates_norm_above_10':int(sum(1 for x in clipn if x>10)),'max':max(clipn),'norms_by_update':clipn})
        lk_=[]
        for k_ in range(1,len(cn_)//EVERY+1):
            x_=cn_[(k_-1)*EVERY:k_*EVERY]; cf_=np.minimum(1.0,float(S_CLIP)/(x_+1e-6)); lk_.append({'look':E70_LOOKS-1+k_,'median_pre_clip_norm':float(np.median(x_)),'max_pre_clip_norm':float(x_.max()),'count_above_1e4':int((x_>1e4).sum()),'updates_clip_active_norm_above_1000':int((x_>S_CLIP).sum()),'clip_active_fraction':float((x_>S_CLIP).mean()),'updates_norm_above_10':int((x_>10).sum()),'median_clip_coefficient':float(np.median(cf_)),'min_clip_coefficient':float(cf_.min())})
        baseline.write(fitdir/'pre_clip_grad_norm_per_look.json',{'clip_max_norm':S_CLIP,'updates_per_look':EVERY,'first_look':E70_LOOKS,'looks':lk_,'overall':{'median_pre_clip_norm':float(np.median(cn_)),'max_pre_clip_norm':float(cn_.max()),'count_above_1e4':int((cn_>1e4).sum()),'updates_clip_active_norm_above_1000':int((cn_>S_CLIP).sum()),'clip_active_fraction':float((cn_>S_CLIP).mean()),'updates_norm_above_10':int((cn_>10).sum()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(cn_,[1,50,90,99,99.9,100])],'updates':int(len(cn_)),'all_finite':bool(np.isfinite(cn_).all())}})
        np.save(fitdir/'row_dual_flags.npy',R.flags)
        # independent orientation rule for the segment: global pass = 2,161 + u//384 (u = 0-based update in the segment); even global passes are dual
        rule=np.zeros((len(seg_trace),BATCH),dtype=bool)
        for u in range(len(seg_trace)): rule[u]=((E70_PASSES+(u//PB)+1)%2==0)
        cnt=np.zeros(NPOOL,dtype=np.int64); dl=np.zeros(NPOOL,dtype=np.int64)
        for u,b in enumerate(seg_trace): cnt[b]+=1; dl[np.array(b)[R.flags[u]]]+=1
        flags_rule_equal=bool(np.array_equal(R.flags,rule))
        def exposure(rt_,n_):
            S.verify(rt_/'fit/actual_update_trace.json'); S.verify(rt_/'fit/row_dual_flags.npy'); tt_=read(rt_/'fit/actual_update_trace.json')['batches']; ff_=np.load(rt_/'fit/row_dual_flags.npy'); assert len(tt_)==n_ and ff_.shape==(n_,BATCH)
            c_=np.zeros(NPOOL,dtype=np.int64); d_=np.zeros(NPOOL,dtype=np.int64)
            for u_,b_ in enumerate(tt_): c_[b_]+=1; d_[np.array(b_)[ff_[u_]]]+=1
            return c_,d_
        cnt65,dl65=exposure(S.r65/str(seed),UPD_E65); cnt70,dl70=exposure(S.r70/str(seed),UPD_E70)   # E0065's 1,440 passes (rows 0-6,143) and E0070's 720 passes (all rows)
        PASS_SEG=SEG_UPDATES//PB; PASS_FIRST=E70_PASSES
        per_graph_exposure=bool((cnt==PASS_SEG).all() and (dl==PASS_SEG//2).all() and ((cnt-dl)==PASS_SEG//2).all() and (cnt70==E70_STREAM_PASSES).all() and (dl70==E70_STREAM_PASSES//2).all() and (cnt65[:NPOOL65]+cnt70[:NPOOL65]+cnt[:NPOOL65]==1440+E70_STREAM_PASSES+PASS_SEG).all() and (dl65[:NPOOL65]+dl70[:NPOOL65]+dl[:NPOOL65]==(1440+E70_STREAM_PASSES+PASS_SEG)//2).all() and (cnt70[NPOOL65:]+cnt[NPOOL65:]==E70_STREAM_PASSES+PASS_SEG).all() and (dl70[NPOOL65:]+dl[NPOOL65:]==(E70_STREAM_PASSES+PASS_SEG)//2).all() and (cnt65[NPOOL65:]==0).all())   # segment: 720 presentations per graph, 360 per orientation; whole run: original rows 1,440+720+720 = 2,880 (1,440 per orientation), train-extra-03 rows 720+720 = 1,440 (720 per orientation)
        src_str=''.join('D' if f.all() else ('O' if not f.any() else 'M') for f in R.flags)
        passes=[sorted(i for b in seg_trace[p*PB:(p+1)*PB] for i in b) for p in range(PASS_SEG)]
        regtrace,_perms,_st_skip,_perm_skip,_st_final=regen_stream(seed,E70_STREAM_PASSES+PASS_SEG,skip=E70_STREAM_PASSES)
        baseline.write(fitdir/'per_pass_orientation.json',{'first_global_pass_1based':PASS_FIRST+1,'passes_in_segment':PASS_SEG,'batches_per_pass':PB,'orientation_by_global_pass_1based':['dual' if (PASS_FIRST+p+1)%2==0 else 'original' for p in range(PASS_SEG)],'every_pass_is_a_permutation_of_0_12287':all(x==list(range(NPOOL)) for x in passes),'segment_presentations_per_graph':int(PASS_SEG),'segment_dual_presentations_per_graph':int(PASS_SEG//2),'original_rows_0_6143_total_presentations':int(1440+E70_STREAM_PASSES+PASS_SEG),'original_rows_0_6143_total_dual_presentations':int((1440+E70_STREAM_PASSES+PASS_SEG)//2),'new_rows_6144_12287_total_presentations':int(E70_STREAM_PASSES+PASS_SEG),'new_rows_total_dual_presentations':int((E70_STREAM_PASSES+PASS_SEG)//2),'stream_seed':'20261215+seed = %d'%(STREAM_SEED0+seed),'stream_passes_in_segment':'721-%d'%(E70_STREAM_PASSES+PASS_SEG)})
        baseline.write(fitdir/'batch_source_log.json',{'first_update':E70_TOTAL+1,'updates':SEG_UPDATES,'legend':'updates 552,961-829,440; whole passes in one orientation; per-row dual flags are in row_dual_flags.npy (segment updates x 32 bool, True = dual), aligned with actual_update_trace.json','sources_by_update':src_str})
        baseline.write(fitdir/'train_loss_split.json',{'descriptive_only':True,'definition':'mean per-graph training loss of the presentations during the 192 updates of each look, split by pool row: original rows 0-6,143 (E0065 pool) and new rows 6,144-12,287 (train-extra-03)','first_look':E70_LOOKS,'rows':split_rows})
        baseline.write(fitdir/'actual_update_trace.json',{'first_update':E70_TOTAL+1,'optimizer_steps_in_segment':SEG_UPDATES,'batches':seg_trace})
        torch.save(st['end_state'],fitdir/'resumable_end_state.pt')
        # ---- selection over all looks: E0070's sealed curves for looks 0-2,880, this record's for looks 2,881-4,320 ----
        rnll_all=list(r70['rnll'])+list(rc); enll_all=list(r70['enll'])+list(st['curve']); hash_all=list(r70['hashes'])+list(st['raw_hash'])
        assert len(rnll_all)==NLOOK and len(enll_all)==NLOOK
        sel_raw=min(range(NLOOK),key=lambda i:(rnll_all[i],i)); sel_ema=min(range(NLOOK),key=lambda i:(enll_all[i],i)); sel_info={}
        for nm_,sel_,src_ck_,seg_state_,seg_look_,seg_val_,dst_,e70ep_ in (('raw',sel_raw,S.r70/f'{seed}/raw/checkpoint.pt',st['rbest_state'],st['rbest_epoch'],st['rbest'],rawdir,E70_RAW_EP[seed]),('ema',sel_ema,S.r70/f'{seed}/ema/checkpoint.pt',st['best_state'],st['best_epoch'],st['best'],emadir,E70_EMA_EP[seed])):
            if sel_<E70_LOOKS:
                assert sel_==e70ep_,(nm_,sel_,e70ep_); shutil.copyfile(src_ck_,dst_/'checkpoint.pt'); sel_info[nm_]={'look':sel_,'source':'E0070 sealed selected state (byte copy of E0070 checkpoint.pt)','development_nll':(rnll_all if nm_=='raw' else enll_all)[sel_],'segment_best_look':seg_look_,'segment_best_nll':seg_val_}
            else:
                assert seg_look_==sel_ and (seg_val_==(rnll_all if nm_=='raw' else enll_all)[sel_]),(nm_,seg_look_,sel_)
                torch.save({'model':seg_state_,'epoch':seg_look_,'validation_nll':seg_val_},dst_/'checkpoint.pt'); sel_info[nm_]={'look':sel_,'source':'E0071 segment state (looks 2,881-4,320)','development_nll':seg_val_,'segment_best_look':seg_look_,'segment_best_nll':seg_val_}
            sel_info[nm_]['E0070_selected_look']=e70ep_; sel_info[nm_]['E0070_min_over_looks_0_2880']=(r70['rnll'] if nm_=='raw' else r70['enll'])[e70ep_]
        baseline.write(fitdir/'selections.json',{'looks_total':NLOOK,'e0070_looks':E70_LOOKS,'segment_looks':NSEG,'rule':'earliest minimum of the development NLL over all looks; E0070 sealed curve for looks 0-2,880 (looks 0-1,440 are E0065 sealed), this record for looks 2,881-4,320; a segment minimum must be strictly lower than E0070 minimum to be selected','selections':sel_info})
        baseline.write(fitdir/'ema_validation_curve.json',{'decay':DECAY,'ema_updates':ema.updates,'looks_0_to_2880':'copied from E0070 sealed fit/ema_validation_curve.json (verified against its manifest)','segment_first_look':E70_LOOKS,'validation_nll_by_epoch':enll_all,'selected_epoch':sel_ema,'selected_validation_nll':enll_all[sel_ema],'raw_validation_nll_by_epoch':rnll_all,'raw_selected_epoch':sel_raw,'raw_selected_validation_nll':rnll_all[sel_raw],'raw_state_sha256_by_epoch':hash_all,'segment_validation_nll_by_epoch':st['curve'],'segment_raw_validation_nll_by_epoch':rc,'note':'epoch = look = 192 updates; raw_state_sha256_by_epoch covers the full 31-tensor state dict (looks 0-2,880 from E0070)'})
        baseline.write(fitdir/'raw_ema_distance.json',{'descriptive_only':True,'first_look':E70_LOOKS,'definition':'per look, over all trainable tensors: mean absolute element difference between the raw and EMA parameters, and the global L2 norm of the difference','mean_abs_element_difference_by_look':st['dist_mean_abs'],'global_l2_distance_by_look':st['dist_l2']})
        # descriptive training-subset NLL at the selected looks (recomputed in a fresh model)
        selsub={}
        for nm_ in ('raw','ema'):
            ld_=torch.load((rawdir if nm_=='raw' else emadir)/'checkpoint.pt',weights_only=True,map_location='cpu'); mm_=C.createB().eval(); mm_.load_state_dict(ld_['model'],strict=True); v_=float(C.sub_nll(mm_).mean())
            selsub[nm_]={'look':ld_['epoch'],'training_subset_nll':v_,'training_subset_nll_train_extra_03_rows_6144_6207':float(C.sub_nll_new(mm_).mean()),'development_nll':ld_['validation_nll']}
        baseline.write(fitdir/'training_subset_nll.json',{'descriptive_only':True,'never_used_for_selection':True,'rows':'first 64 rows of the training pool (pool rows 0-63), row order, original orientation, same link NLL and frozen-reference cache as development validation; the train_extra_03 series is the same on pool rows 6,144-6,207','look_step':SUB_EVERY,'first_look':E70_LOOKS,'looks':st['sub_looks'],'raw_training_subset_nll_by_look':st['sub_raw'],'ema_training_subset_nll_by_look':st['sub_ema'],'raw_training_subset_nll_train_extra_03_by_look':st['sub_new_raw'],'ema_training_subset_nll_train_extra_03_by_look':st['sub_new_ema'],'selected_looks':selsub,'seconds_in_training_subset_evals':st['t_sub']})
        baseline.write(fitdir/'timing.json',{'fit_seconds_wall':fit_seconds,'seconds_in_validation_callbacks_incl_f1_curves':st['t_val'],'seconds_in_free_f1_curve_evals':st['t_f1'],'seconds_in_training_subset_evals':st['t_sub'],'cache_build_seconds':C.cache_seconds,'updates':TOTAL_UPDATES,'updates_in_segment':SEG_UPDATES,'looks_in_segment':NSEG})
        diag={}; diag_ok=True
        for nm,pth in (('raw',rawdir),('ema',emadir)):
            try:
                ld=torch.load(pth/'checkpoint.pt',weights_only=True,map_location='cpu'); mm=C.createB().eval(); mm.load_state_dict(ld['model'],strict=True)
                C.frozen_log[nm+'_selected']=C.frozen_equal(ld['model'],nm+'_selected')
                vv=C.validation(mm); ov=C.original_vec(mm); diag[nm]={'epoch':ld['epoch'],'vector_max_abs_error':(vv-ov).abs().max().item(),'callback_mean':vv.mean().item(),'checkpoint_scalar':ld['validation_nll'],'checkpoint_sha256':sha(pth/'checkpoint.pt')}
                torch.testing.assert_close(vv,ov,rtol=1.3e-6,atol=1e-5); torch.testing.assert_close(vv.mean(),torch.tensor(ld['validation_nll']),rtol=1.3e-6,atol=1e-5); diag[nm]['passed']=True
            except Exception as e: diag.setdefault(nm,{}); diag[nm]['passed']=False; diag[nm]['error']=repr(e); diag_ok=False
        baseline.write(fitdir/'fit_evidence_before_scoring.json',{'fit_result':result,'selected_diagnostics':diag,'fit_seconds':fit_seconds,'optimizer_steps':TOTAL_UPDATES,'ema_selected_epoch':sel_ema,'raw_selected_epoch':sel_raw,'frozen_tensor_checks':C.frozen_log,'cache_build_seconds':C.cache_seconds,'adam_final_step_counts':step_info,'elapsed_at_end':elapsed()})
        # ---- post-fit checks ----
        snap_ok={}
        for u_ in SNAP_UPDATES:
            try:
                ss_=torch.load(fitdir/f'resumable_state_{u_}.pt',weights_only=True,map_location='cpu'); snap_ok[str(u_)]=bool(int(ss_['updates'])==u_ and sorted({int(v['step']) for v in ss_['adam']['state'].values()})==[u_] and len(ss_['adam']['state'])==NPARAMS and int(ss_['looks_done'])==u_//EVERY+1 and int(ss_['ema_updates'])==u_ and len(ss_['next_batch_indices'])==BATCH)
            except Exception as e: snap_ok[str(u_)]=False
        es_end=st['end_state']; frozen_end=bool(C.frozen_equal(es_end['raw'],'end_state_raw'))
        ident={'fit_result_steps_and_ema_updates_and_lengths':result['optimizer_steps']==TOTAL_UPDATES and ema.updates==TOTAL_UPDATES and len(sources)==TOTAL_UPDATES,
               'segment_started_from_loaded_state_E0070_end_state_sha256':sha(S.r70/f'{seed}/fit/resumable_end_state.pt')==E70_END_SHA[seed],'first_segment_batch_equals_loaded_next_batch_indices':seg_trace[0]==es['next_batch_indices'],'restore_checks_all_true_after_loading':all(result['restore_checks'].values()),'raw_ema_distance_one_per_look':len(st['dist_mean_abs'])==len(st['dist_l2'])==NSEG,
               'segment_selected_epochs_are_earliest_segment_minima':st['rbest_epoch']==E70_LOOKS+min(range(NSEG),key=lambda i:(rc[i],i)) and st['best_epoch']==E70_LOOKS+min(range(NSEG),key=lambda i:(st['curve'][i],i)),
               'selected_epochs_are_earliest_minima_over_all_looks':sel_raw==min(range(NLOOK),key=lambda i:(rnll_all[i],i)) and sel_ema==min(range(NLOOK),key=lambda i:(enll_all[i],i)),
               'lr_log_one_adam_group_constant_rate_0.001_on_all_updates_zero_decay':lrlog.types=={torch.optim.Adam} and lrlog.groups=={1} and len(lrlog.lrs)==SEG_UPDATES and all(x==[LR0] for x in lrlog.lrs) and all(x==[0] for x in lrlog.wds),
               'trace_total_updates':len(trace)==TOTAL_UPDATES and len(seg_trace)==SEG_UPDATES and all(x is None for x in trace[:E70_TOTAL]),
               'segment_batch_trace_equals_independently_regenerated_stream_passes_721_to_1440':bool(np.array_equal(np.array(seg_trace,dtype=np.int64),regtrace)) and len(seg_trace)==PASS_SEG*PB and (SMOKE or PASS_SEG==720),'segment_end_stream_generator_state_equals_regenerated_after_all_passes':bool(torch.equal(st['end_state']['order_state'],_st_final)),'segment_end_permutation_equals_last_regenerated_pass':bool(torch.equal(st['end_state']['perm'],_perms[-1])),'segment_end_pass_counter_and_position':st['end_state']['pass_idx']==E70_PASSES+PASS_SEG and st['end_state']['pos']==PB,'segment_orientation_log_follows_global_pass_parity_pass_2161_original':src_str==''.join(('D' if (PASS_FIRST+(u//PB)+1)%2==0 else 'O') for u in range(SEG_UPDATES)) and src_str[:PB]=='O'*PB and src_str[PB:2*PB]=='D'*PB,'duals_exactly_on_even_global_passes_2162_to_2880':bool(flags_rule_equal) and read(fitdir/'per_pass_orientation.json')['orientation_by_global_pass_1based']==['dual' if (PASS_FIRST+p+1)%2==0 else 'original' for p in range(PASS_SEG)],'train_loss_split_rows_one_per_look':len(split_rows)==NSEG and all(r_['presentations_original']+r_['presentations_new']==EVERY*BATCH for r_ in split_rows),
               'segment_looks_count':len(rc)==NSEG and len(st['curve'])==NSEG and len(st['raw_hash'])==NSEG,
               'training_subset_nll_every_12th_look':st['sub_looks']==[l for l in range(E70_LOOKS,NLOOK) if l%SUB_EVERY==0] and len(st['sub_raw'])==len(st['sub_ema'])==len(st['sub_looks'])==len(st['sub_new_raw'])==len(st['sub_new_ema']),
               'resumable_end_state_saved_and_complete':bool(st['end_state']) and st['end_state']['updates']==TOTAL_UPDATES and st['end_state']['looks_done']==NLOOK and len(st['end_state']['next_batch_indices'])==BATCH and frozen_end,
               'resumable_states_at_75_and_87.5_percent_saved_and_complete':bool(snap_ok) and all(snap_ok.values()),
               'row_flags_equal_independent_rule':flags_rule_equal,'flags_shape_ok':R.flags_shape_ok,'every_graph_presentation_counts_720_segment_360_per_orientation_2880_total_original_rows_1440_total_train_extra_03_rows':per_graph_exposure,'every_pass_visits_each_of_12288_pool_graphs_once':all(x==list(range(NPOOL)) for x in passes),'passes_count_720':len(passes)==PASS_SEG==720 or SMOKE,
               'adam_final_state_one_group_zero_decay_constant_rate':step_info['param_group_count']==1 and step_info['weight_decay']==[0] and step_info['final_lr']==[LR0] and step_info['optimizer']=='Adam',
               'adam_final_step_counts_all_total_31_tensors':step_info['all_equal_total'] and step_info['parameter_count']==NPARAMS==31 and set(step_info['steps_by_parameter'])==set(C.names) and all(step_info['steps_by_parameter'].get(n)==TOTAL_UPDATES for n in ALLNEW+BRANCH_NAMES+BRANCH2_NAMES+(THIRD,)),
               'decoder_bitwise_frozen':result['decoder_frozen_mismatch']==[],'fit_pool_looks_count_ok':bool(result['looks_count_ok']),
               'wide_norm_trajectory_segment_looks':all(len(st[k_])==NSEG for k_ in ('wide_norm','glob_norm','first_wide_norm','first_glob_norm','third_norm','branch_out_norm','branch_in_norm','branch_out_norm_ema','branch_in_norm_ema','glob2_norm','first_glob2_norm','glob2_norm_ema','first_glob2_norm_ema','branch2_out_norm','branch2_in_norm','branch2_out_norm_ema','branch2_in_norm_ema')),'pre_clip_norms_one_per_update':len(clipn)==SEG_UPDATES,
               'free_f1_curve_points_every_6th_look':st['f1_looks']==[l for l in range(E70_LOOKS,NLOOK) if l%CURVE_STEP==0] and len(st['f1_raw'])==len(st['f1_ema'])==len(st['f1_raw2'])==len(st['f1_ema2'])==len(st['f1_looks']),
               'encoder_changed_and_gradients_seen':bool(result.get('encoder_changes_positive')),'selected_checkpoint_callback_checks':diag_ok,'clip_max_norm_1000_on_every_update_per_fit_result':result['clip_max_norm_used']==1000==S_CLIP,'pre_clip_norms_all_finite':bool(np.isfinite(np.array(clipn,dtype=np.float64)).all()),'optimizer_updates':len(lrlog.lrs)}
        ident['all_passed']=all(v for k,v in ident.items() if k!='optimizer_updates'); baseline.write(fitdir/'identity_checks.json',ident)
        if not ident['all_passed']: raise SystemExit('E0071 IDENTITY CHECKS FAILED '+json.dumps({k:v for k,v in ident.items() if v is False}))
        baseline.write(out/str(seed)/('fit_done'+sfx+'.json'),{'seed':seed,'launch_label':a.launch_label,'fit_seconds':fit_seconds,'raw_epoch':sel_raw,'ema_epoch':sel_ema}); print('fit done seed',seed,round(fit_seconds,1),flush=True); return
    # ---------------- score ----------------
    ssuf=('-score'+own) if own else ''
    summary_path=out/('summary'+ssuf+'.json'); assert not summary_path.exists()
    rg=lambda n:{k:v for k,v in read(pdir/n).items() if k!='non_evidential'}   # gate files: drop the smoke-only marker key
    lgate=rg('loaded_state_gate.json'); assert all(v['passed'] for v in lgate.values())
    fpg=rg('full_pool_gate.json'); assert all(v['passed'] for v in fpg.values())
    cgate=rg('closure_input_gate.json'); assert cgate['passed']
    gate=rg('pool_gate.json'); use_pool=bool(gate['use_pool_for_scoring'])
    rsg=rg('resume_gate.json'); assert all(v['passed'] for v in rsg.values())
    perm=np.random.default_rng(PERM_SEED).permutation(64)
    manifests={'E0033':E33_MANIFEST,'E0038':E38_MANIFEST,'E0042':E42_MANIFEST,'E0044':E44_MANIFEST,'E0047':E47_MANIFEST,'E0048':E48_MANIFEST,'E0050':E50_MANIFEST,'E0051':E51_MANIFEST,'E0052':E52_MANIFEST,'E0053':E53_MANIFEST,'E0055':E55_MANIFEST,'E0056':E56_MANIFEST,'E0057':E57_MANIFEST,'E0058':E58_MANIFEST,'E0066':E66_MANIFEST,'E0054':E54_MANIFEST,'E0039':E39_MANIFEST,'E0059':E59_MANIFEST,'E0061':E61_MANIFEST,'E0062':E62_MANIFEST,'E0063':E63_MANIFEST,'E0065':E65_MANIFEST,'E0067':E67_MANIFEST,'E0068':E68_MANIFEST,'E0070':E70_MANIFEST}
    summary={'experiment_id':EXPERIMENT_ID,'launch_label':a.launch_label,'fit_suffixes':{str(s):fit_suf[s] for s in SEEDS},'preflight_suffix':pre_suf,**{k+'_manifest_sha256':v for k,v in manifests.items()},'E0066_raw_checkpoint_sha256':E66_RAW_CK,'E0066_ema_checkpoint_sha256':E66_EMA_CK,'E0066_raw_selected_looks':E66_RAW_EP,'E0066_ema_selected_looks':E66_EMA_EP,'E0066_raw_cutoffs':{str(k):v[0] for k,v in E66_RAW_REF.items()},'E0066_ema_cutoffs':{str(k):v[0] for k,v in E66_EMA_REF.items()},'E0065_raw_checkpoint_sha256':E65_RAW_CK,'E0065_ema_checkpoint_sha256':E65_EMA_CK,'E0065_end_state_sha256':E65_END_SHA,'E0070_raw_checkpoint_sha256':E70_RAW_CK,'E0070_ema_checkpoint_sha256':E70_EMA_CK,'E0070_end_state_sha256':E70_END_SHA,'E0070_raw_selected_looks':E70_RAW_EP,'E0070_ema_selected_looks':E70_EMA_EP,'data2_manifest_sha256':S.data2_manifest_sha,'data3_manifest_sha256':S.data3_manifest_sha,'runner_sha256':S.runner_sha,'plan_sha256':PLAN_SHA,'generate_jl_sha256':GEN_SHA,'data_manifest_sha256':S.data_manifest_sha,'labelling_confirmed':True,'dual_checks_all_passed':True,'self_dual_count':S.selfdual_count,'closure_input_gate':cgate,'loaded_state_gate':lgate,'resume_equality_gate_from_loaded_state_and_new_stream':rsg,'full_pool_gate':fpg,'pool_gate':gate,'grid_method':'process_pool' if use_pool else 'sequential',
             'primary_rule':'EMA-primary amendment: candidate EMA state at its earliest EMA development-NLL minimum over all 4,321 looks (E0065 sealed looks 0-1,440, E0070 sealed looks 1,441-2,880, this record looks 2,881-4,320), cutoff calibrated on 0.01-0.99 (ties toward the lowest) vs E0066 EMA (seed 7 look 2817 cutoff 0.61; seed 17 look 2837 cutoff 0.59, locked); raw minus E0066 raw (seed 7 look 2697 cutoff 0.54; seed 17 look 2877 cutoff 0.57, locked) is the registered secondary; if a selection lies in looks 0-2,880 the candidate is E0070 sealed selected state',
             'treatment':'E0065 recipe (31 tensors in one Adam group, zero weight decay, EMA 0.99, clip max_norm 1,000), E0070 lineage continued: E0070 sealed end state (update 552,960, look 2,880; Adam rate 0.001; 12,288-graph pool, stream torch.Generator seeded 20261215+seed) is loaded with everything restored (raw, EMA, Adam including lr, global RNG state, stream generator, permutation, position, pass counter) and updates 552,961-829,440 (looks 2,881-4,320, stream passes 721-1,440, global passes 2,161-2,880, duals on even global passes) are run at the constant rate 0.001; the control E0066 EMA (locked) and the matched reference E0070 (552,960 updates) differ only in budget/lineage',
             'clip_max_norm':S_CLIP,'E0066_clip_max_norm':S_CLIP,'seeds':{}}
    G={}; F={}; grid_agrees={}; blocks={}; endbs={}; pgns={}; curves={}; ablations={}; abl_detail={}; clipsum={}; norms={}; diag_by_seed={}; tax_arrays={'E0071':{},'E0071_at_E0066_cutoff':{},'E0066':{}}; sel_table={}; trunc_gates={}; refv={'E0065':{},'E0066':{},'E0070':{}}
    dnames=('primary_ema_minus_E0066_ema','raw_minus_E0066_raw','ema_minus_raw','raw_matched_minus_shuffled')
    deltas={n:[] for n in dnames}
    for seed in SEEDS:
        fs=fit_suf[seed]; C=seed_ctx(S,seed,False); dev,target=S.dev,S.target; fitdir=out/str(seed)/('fit'+fs)
        ckpath={'raw':out/str(seed)/('raw'+fs)/'checkpoint.pt','ema':out/str(seed)/('ema'+fs)/'checkpoint.pt','raw_trunc':S.r70/f'{seed}/raw/checkpoint.pt','ema_trunc':S.r70/f'{seed}/ema/checkpoint.pt'}
        S.verify(ckpath['raw_trunc']); S.verify(ckpath['ema_trunc'])   # E0070's sealed selected checkpoints (truncation arm targets)
        adir={arm:out/str(seed)/(arm+ssuf) for arm in ARMS}
        pgp=out/str(seed)/('per_graph'+ssuf+'.json'); assert not pgp.exists()
        for arm in ARMS:
            adir[arm].mkdir(parents=True,exist_ok=True); assert not (adir[arm]/'grid_f1_per_graph_99_thresholds.npy').exists() and not (adir[arm]/'selected-validation-callback.json').exists()
        assert read(out/str(seed)/('fit_done'+fs+'.json'))['seed']==seed; ident=read(fitdir/'identity_checks.json'); assert ident['all_passed']
        selj=read(fitdir/'selections.json')['selections']; cvC=read(fitdir/'ema_validation_curve.json'); r70=e70_ref(S,seed)
        rC,eC=cvC['raw_validation_nll_by_epoch'],cvC['validation_nll_by_epoch']; assert len(rC)==len(eC)==NLOOK and rC[:E70_LOOKS]==r70['rnll'] and eC[:E70_LOOKS]==r70['enll']
        models={'E0066_raw':C.ctl66r,'E0066_ema':C.ctl66e}; loaded={}
        for nm in ('raw','ema')+TRUNC_ARMS:
            ld=torch.load(ckpath[nm],weights_only=True,map_location='cpu'); mm=C.createB().eval(); mm.load_state_dict(ld['model'],strict=True); models[nm]=mm; loaded[nm]=ld
        # independent re-derivation of the selections from the sealed curves (the fit stage's selections.json must agree)
        assert loaded['raw']['epoch']==min(range(NLOOK),key=lambda i:(rC[i],i))==selj['raw']['look'] and loaded['ema']['epoch']==min(range(NLOOK),key=lambda i:(eC[i],i))==selj['ema']['look']
        epochs={'E0066_raw':C.ck66r['epoch'],'E0066_ema':C.ck66e['epoch'],'raw':loaded['raw']['epoch'],'ema':loaded['ema']['epoch'],'raw_trunc':loaded['raw_trunc']['epoch'],'ema_trunc':loaded['ema_trunc']['epoch']}
        scalars={'E0066_raw':C.ck66r['validation_nll'],'E0066_ema':C.ck66e['validation_nll'],'raw':loaded['raw']['validation_nll'],'ema':loaded['ema']['validation_nll'],'raw_trunc':loaded['raw_trunc']['validation_nll'],'ema_trunc':loaded['ema_trunc']['validation_nll']}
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
        sel_table[seed]={arm:{'look':epochs[arm],'cutoff':summaries[arm]['threshold'],'f1':summaries[arm]['validation_free_f1'],'checkpoint_sha256':(sha(ckpath[arm]) if arm in ckpath else (E66_RAW_CK if arm=='E0066_raw' else E66_EMA_CK)[seed])} for arm in ('ema','raw','ema_trunc','raw_trunc','E0066_ema','E0066_raw')}
        for name,(x,y) in {'primary_ema_minus_E0066_ema':('ema','E0066_ema'),'raw_minus_E0066_raw':('raw','E0066_raw'),'ema_minus_raw':('ema','raw')}.items():
            deltas[name].append([rows[i][x]['matched']['f1']-rows[i][y]['matched']['f1'] for i in range(64)])
        deltas['raw_matched_minus_shuffled'].append([rows[i]['raw']['matched']['f1']-rows[i]['raw']['shuffled']['f1'] for i in range(64)])
        F[seed]={arm:np.array([rows[i][arm]['matched']['f1'] for i in range(64)]) for arm in ARMS}
        baseline.write(pgp,rows)
        # reference per-graph vectors at each record's own selected cutoff (sealed grids, verified against their manifests and sealed summaries)
        for nm_,rt_,REF_,sf_ in (('E0065',S.r65,E65_EMA_REF,''),('E0070',S.r70,E70_EMA_REF,'')):
            vR=np.array(load_grid(rt_/f'{seed}/ema{sf_}/grid_f1_per_graph_99_thresholds.npy')[round(REF_[seed][0]*100)-1],dtype=np.float64); assert vR.shape==(64,) and abs(float(vR.mean())-REF_[seed][1])<=1e-9,(nm_,seed)
            refv[nm_][seed]=vR
        refv['E0066'][seed]=np.array(G[(seed,'E0066_ema')][round(E66_EMA_REF[seed][0]*100)-1],dtype=np.float64)
        # truncation arm (validity gate): selection restricted to looks 0-2,880 must reproduce E0070's sealed selections, checkpoints and grids
        tg={}
        for kd_ in ('raw','ema'):
            ta=kd_+'_trunc'; REF_=E70_RAW_REF if kd_=='raw' else E70_EMA_REF; EP_=E70_RAW_EP if kd_=='raw' else E70_EMA_EP; CK_=E70_RAW_CK if kd_=='raw' else E70_EMA_CK; cur_=r70['rnll'] if kd_=='raw' else r70['enll']
            arch_g=load_grid(S.r70/f'{seed}/{kd_}/grid_f1_per_graph_99_thresholds.npy'); f1a=np.array([rows[i][ta]['matched']['f1'] for i in range(64)]); f1b=np.array([r[kd_]['matched']['f1'] for r in read(S.r70/f'{seed}/per_graph.json')])
            g_={'look':loaded[ta]['epoch'],'E0070_look':EP_[seed],'look_equal':loaded[ta]['epoch']==EP_[seed],'earliest_minimum_of_E0070_sealed_curve_over_looks_0_2880':int(min(range(E70_LOOKS),key=lambda i:(cur_[i],i))),'curve_minimum_equals_E0070_look':int(min(range(E70_LOOKS),key=lambda i:(cur_[i],i)))==EP_[seed],
                'cutoff':summaries[ta]['threshold'],'E0070_cutoff':REF_[seed][0],'cutoff_equal':summaries[ta]['threshold']==REF_[seed][0],'checkpoint_sha256':sha(ckpath[ta]),'E0070_checkpoint_sha256':CK_[seed],'checkpoint_digest_equal':sha(ckpath[ta])==CK_[seed],
                'grid_equal_exact':bool(np.array_equal(G[(seed,ta)],arch_g)),'grid_max_abs_diff':float(np.abs(G[(seed,ta)]-arch_g).max()),'f1':summaries[ta]['validation_free_f1'],'E0070_f1':REF_[seed][1],'f1_abs_diff':abs(summaries[ta]['validation_free_f1']-REF_[seed][1]),'per_graph_f1_equal_exact':bool(np.array_equal(f1a,f1b)),
                'full_range_selection_equals_truncated_selection':bool(epochs[kd_]==epochs[ta]),'full_range_selected_state_is_E0070_state':bool(sha(ckpath[kd_])==CK_[seed])}
            g_['passed']=bool(g_['look_equal'] and g_['curve_minimum_equals_E0070_look'] and g_['cutoff_equal'] and g_['checkpoint_digest_equal'] and g_['grid_equal_exact'] and g_['f1_abs_diff']<=1e-12 and g_['per_graph_f1_equal_exact'])
            tg[kd_]=g_
        tg['passed']=bool(tg['raw']['passed'] and tg['ema']['passed']); trunc_gates[seed]=tg; baseline.write(out/str(seed)/('truncation_gate'+ssuf+'.json'),tg)
        # descriptive diagnostics (E0051's definitions) on the selected E0071 EMA state at its own cutoff and at E0066's cutoff, with E0066's frozen EMA state at its locked cutoff as the reference
        dgA,arrsA=diagnostics(S,models['ema'],summaries['ema']['threshold'],seed,out/str(seed)/('diagnostics_E0071_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0071_ema'+ssuf)/'diagnostics_E0071_ema.json',dgA)
        dgB,arrsB=diagnostics(S,models['ema'],E66_EMA_REF[seed][0],seed,out/str(seed)/('diagnostics_E0071_ema_at_E0066_cutoff'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0071_ema_at_E0066_cutoff'+ssuf)/'diagnostics_E0071_ema_at_E0066_cutoff.json',dgB)
        dgC,arrsC=diagnostics(S,C.ctl66e,E66_EMA_REF[seed][0],seed,out/str(seed)/('diagnostics_E0066_ema'+ssuf)); baseline.write(out/str(seed)/('diagnostics_E0066_ema'+ssuf)/'diagnostics_E0066_ema.json',dgC)
        diag_by_seed[seed]={'E0071':dgA,'E0071_at_E0066_cutoff':dgB,'E0066':dgC}
        for k_,v_ in arrsA.items(): tax_arrays['E0071'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrsB.items(): tax_arrays['E0071_at_E0066_cutoff'].setdefault(k_,[]).append(v_)
        for k_,v_ in arrsC.items(): tax_arrays['E0066'].setdefault(k_,[]).append(v_)
        # descriptive curves, stitched: E0065's sealed looks 0-1,440, E0070's sealed looks 1,441-2,880, this record's looks 2,881-4,320 (looks are 192 updates apart throughout)
        sub65=read(S.r65/f'{seed}/fit/training_subset_nll.json'); sub70=read(S.r70/f'{seed}/fit/training_subset_nll.json'); sub71=read(fitdir/'training_subset_nll.json'); tls=read(fitdir/'train_loss_split.json')['rows']; tls70=read(S.r70/f'{seed}/fit/train_loss_split.json')['rows']
        t65=tcurve(S.r65/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); t70=t65+tcurve(S.r70/f'{seed}/fit/ema_selected_internal/learning_curve.csv'); t71=t70+tcurve(fitdir/'ema_selected_internal/learning_curve.csv'); assert len(t70)==E70_LOOKS and len(t71)==NLOOK
        r70c,e70c=r70['rnll'],r70['enll']
        sl70=sub65['looks']+sub70['looks']; sr70=sub65['raw_training_subset_nll_by_look']+sub70['raw_training_subset_nll_by_look']; se70=sub65['ema_training_subset_nll_by_look']+sub70['ema_training_subset_nll_by_look']
        sl71=sl70+sub71['looks']; sr71=sr70+sub71['raw_training_subset_nll_by_look']; se71=se70+sub71['ema_training_subset_nll_by_look']
        slN=sub70['looks']+sub71['looks']; srN=sub70['raw_training_subset_nll_train_extra_03_by_look']+sub71['raw_training_subset_nll_train_extra_03_by_look']; seN=sub70['ema_training_subset_nll_train_extra_03_by_look']+sub71['ema_training_subset_nll_train_extra_03_by_look']
        def splitmed(rows_,key,a_,b_):
            v=[r_[key] for r_ in rows_ if a_<=r_['look']<=b_ and r_[key] is not None]; return float(np.median(v)) if v else None
        tls_all=tls70+tls
        blocks[seed]={}
        for a_,b_ in BLOCKS:
            blocks[seed][f'{a_}-{b_}']={'looks':[a_,b_],'update_range':[a_*EVERY,b_*EVERY],
                'E0071_raw_dev_nll_median':med(rC,a_,b_),'E0071_ema_dev_nll_median':med(eC,a_,b_),'E0071_train_loss_median':med(t71,a_,b_),'E0071_train_loss_original_rows_median':splitmed(tls_all,'train_loss_original_rows_0_6143',a_,b_),'E0071_train_loss_new_rows_median':splitmed(tls_all,'train_loss_new_rows_6144_12287',a_,b_),
                'E0071_training_subset_nll_raw_median':smed(sl71,sr71,a_,b_),'E0071_training_subset_nll_ema_median':smed(sl71,se71,a_,b_),'E0071_training_subset_nll_train_extra_03_raw_median':smed(slN,srN,a_,b_),'E0071_training_subset_nll_train_extra_03_ema_median':smed(slN,seN,a_,b_),'training_subset_looks_in_block':[l for l in sl71 if a_<=l<=b_]}
        blocks[seed]['E0070_block_2760-2880_from_E0070_own_sealed_files']={'looks':[2760,2880],'E0070_raw_dev_nll_median':med(r70c,2760,2880),'E0070_ema_dev_nll_median':med(e70c,2760,2880),'E0070_train_loss_median':med(t70,2760,2880),'E0070_train_loss_original_rows_median':splitmed(tls70,'train_loss_original_rows_0_6143',2760,2880),'E0070_train_loss_new_rows_median':splitmed(tls70,'train_loss_new_rows_6144_12287',2760,2880),'E0070_training_subset_nll_raw_median':smed(sl70,sr70,2760,2880),'E0070_training_subset_nll_ema_median':smed(sl70,se70,2760,2880),'E0070_training_subset_nll_train_extra_03_raw_median':smed(sub70['looks'],sub70['raw_training_subset_nll_train_extra_03_by_look'],2760,2880),'E0070_training_subset_nll_train_extra_03_ema_median':smed(sub70['looks'],sub70['ema_training_subset_nll_train_extra_03_by_look'],2760,2880)}
        blocks[seed]['minimum']={'E0071_raw_dev_nll_min':min(rC),'E0071_raw_min_look':int(np.argmin(rC)),'E0071_ema_dev_nll_min':min(eC),'E0071_ema_min_look':int(np.argmin(eC)),'E0070_raw_dev_nll_min':min(r70c),'E0070_raw_min_look':int(np.argmin(r70c)),'E0070_ema_dev_nll_min':min(e70c),'E0070_ema_min_look':int(np.argmin(e70c)),'E0071_raw_dev_nll_at_final_look':rC[-1],'E0071_ema_dev_nll_at_final_look':eC[-1],'E0070_raw_dev_nll_at_final_look':r70c[-1],'E0070_ema_dev_nll_at_final_look':e70c[-1],'segment_only_E0071_raw_min':min(rC[E70_LOOKS:]),'segment_only_E0071_raw_min_look':E70_LOOKS+int(np.argmin(rC[E70_LOOKS:])),'segment_only_E0071_ema_min':min(eC[E70_LOOKS:]),'segment_only_E0071_ema_min_look':E70_LOOKS+int(np.argmin(eC[E70_LOOKS:]))}
        blocks[seed]['selected_looks_training_subset_nll']=sub71['selected_looks']; blocks[seed]['E0070_training_subset_nll_at_E0070_selected_looks']=sub70['selected_looks']
        blocks[seed]['note']='inclusive look indices (192 updates apart); raw callback on the original 64 development graphs; training loss is the mean per-graph training loss during the 192 updates of each look (look 0 has none), looks 0-1,440 from E0065 sealed learning curve, looks 1,441-2,880 from E0070, looks 2,881-4,320 from this record; the original/new-row split exists for looks 1,441-4,320 only; training-subset NLL is the first 64 pool rows (and, separately, the first 64 train-extra-03 rows) in original orientation, recorded every 12th look, descriptive only; presentation counts: pilot rows 2,160 at E0070 end, 2,880 at E0071 end; train-extra-03 rows 720 at E0070 end, 1,440 at E0071 end; null where a record has no data in the block'
        # end-of-budget dynamics (descriptive): least-squares slopes against update count
        def nll_slope(c,first,last):
            xs=np.array([l*EVERY for l in range(first,last+1)],dtype=np.float64); ys=np.array(c[first:last+1],dtype=np.float64); return float(np.polyfit(xs,ys,1)[0]*1e5)
        endbs[seed]={'window_looks':[END_WIN,NLOOK-1],'E0070_window_looks':[E70_WIN,E70_LOOKS-1],'units':{'nll':'nats per 100,000 updates (least-squares slope of the development NLL against update count)','f1':'F1 per 10,000 updates (least-squares slope of the fixed-cutoff free F1 curve, looks every 6th)'},
                     'E0071_ema_nll_slope':nll_slope(eC,END_WIN,NLOOK-1),'E0071_raw_nll_slope':nll_slope(rC,END_WIN,NLOOK-1),'E0070_ema_nll_slope':nll_slope(e70c,E70_WIN,E70_LOOKS-1),'E0070_raw_nll_slope':nll_slope(r70c,E70_WIN,E70_LOOKS-1),
                     'E0071_ema_nll_minimum_look':int(np.argmin(eC)),'E0071_looks_between_ema_nll_minimum_and_end':int(NLOOK-1-np.argmin(eC)),'E0070_ema_nll_minimum_look':int(np.argmin(e70c)),'E0070_looks_between_ema_nll_minimum_and_end':int(E70_LOOKS-1-np.argmin(e70c)),
                     'batch14_review_reference_for_E0070':{k_:v_[seed] for k_,v_ in E70_REVIEW_END.items()}}
        pl70=read(S.r70/f'{seed}/fit/pre_clip_grad_norm_per_look.json'); pl71=read(fitdir/'pre_clip_grad_norm_per_look.json'); lookrows=pl70['looks']+pl71['looks']
        n70=np.array(read(S.r70/f'{seed}/fit/pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64); n71=np.array(read(fitdir/'pre_clip_grad_norms.json')['norms_by_update'],dtype=np.float64)
        clipblocks={}
        for a_,b_ in BLOCKS:
            ls_=[r_ for r_ in lookrows if a_<=r_['look']<=b_]
            clipblocks[f'{a_}-{b_}']={'looks':[a_,b_],'median_of_per_look_median_pre_clip_norm':float(np.median([r_['median_pre_clip_norm'] for r_ in ls_])) if ls_ else None,'max_pre_clip_norm':max([r_['max_pre_clip_norm'] for r_ in ls_]) if ls_ else None,'count_above_1e4':sum(r_['count_above_1e4'] for r_ in ls_),'updates_clip_active_norm_above_1000':sum(r_['updates_clip_active_norm_above_1000'] for r_ in ls_),'clip_active_fraction':sum(r_['updates_clip_active_norm_above_1000'] for r_ in ls_)/(EVERY*len(ls_)) if ls_ else None,'median_clip_coefficient':float(np.median([r_['median_clip_coefficient'] for r_ in ls_])) if ls_ else None}
        def nstats(x): return {'median_pre_clip_norm':float(np.median(x)),'max_pre_clip_norm':float(x.max()),'count_above_1e4':int((x>1e4).sum()),'updates_norm_above_1000':int((x>S_CLIP).sum()),'clip_active_fraction_at_1000':float((x>S_CLIP).mean()),'percentiles_1_50_90_99_99.9_100':[float(v) for v in np.percentile(x,[1,50,90,99,99.9,100])],'updates':int(len(x)),'all_finite':bool(np.isfinite(x).all())}
        clipsum[seed]={'segment_updates_552961_to_829440':nstats(n71),'E0070_segment_updates_276481_to_552960':nstats(n70),'by_block':clipblocks}
        tn65=read(S.r65/f'{seed}/fit/wide_norm_trajectory.json'); tn70=read(S.r70/f'{seed}/fit/wide_norm_trajectory.json'); tn71=read(fitdir/'wide_norm_trajectory.json')
        def stitch(key): return list(tn65[key])+list(tn70[key])+list(tn71[key])
        def trj(nr,ne):
            nr=np.array(nr); ne=np.array(ne)
            return {'raw_norm_at_look_0':float(nr[0]),'raw_norm_at_look_1440_E0065_end':float(nr[E65_LOOKS-1]),'raw_norm_at_look_2880_E0070_end':float(nr[E70_LOOKS-1]),'raw_norm_max':float(nr.max()),'raw_norm_max_look':int(nr.argmax()),'raw_norm_at_raw_selected_look':float(nr[loaded['raw']['epoch']]),'ema_norm_at_ema_selected_look':float(ne[loaded['ema']['epoch']]),'raw_norm_final':float(nr[-1]),'ema_norm_final':float(ne[-1]),'raw_norm_every_12_looks':[float(x) for x in nr[::12]],'ema_norm_every_12_looks':[float(x) for x in ne[::12]],'monotone_nondecreasing_fraction':float(np.mean(np.diff(nr)>=0))}
        NK={'branch_out':('branch_out_raw_norm_by_look','branch_out_ema_norm_by_look'),'branch2_out':('branch2_out_raw_norm_by_look','branch2_out_ema_norm_by_look'),'branch_in':('branch_in_raw_norm_by_look','branch_in_ema_norm_by_look'),'branch2_in':('branch2_in_raw_norm_by_look','branch2_in_ema_norm_by_look'),'first_glob':('first_glob_raw_norm_by_look','first_glob_ema_norm_by_look'),'second_glob':('second_glob_raw_norm_by_look','second_glob_ema_norm_by_look'),'first_glob2':('first_glob2_raw_norm_by_look','first_glob2_ema_norm_by_look'),'second_glob2':('second_glob2_raw_norm_by_look','second_glob2_ema_norm_by_look'),'second_wide':('second_wide_raw_norm_by_look','second_wide_ema_norm_by_look'),'third_pass':('third_raw_norm_by_look','third_ema_norm_by_look')}
        norms[seed]={'E0071':{k_:trj(stitch(kr_),stitch(ke_)) for k_,(kr_,ke_) in NK.items()}}
        rdist=read(fitdir/'raw_ema_distance.json'); norms[seed]['raw_to_EMA_parameter_distance']={'definition':rdist['definition'],'mean_abs_every_12_looks_from_2881':rdist['mean_abs_element_difference_by_look'][::12],'global_l2_every_12_looks_from_2881':rdist['global_l2_distance_by_look'][::12],'mean_abs_at_last_look':rdist['mean_abs_element_difference_by_look'][-1],'global_l2_at_last_look':rdist['global_l2_distance_by_look'][-1]}
        fcA=read(fitdir/'free_f1_curve.json'); fcB=read(fitdir/'free_f1_curve_at_E0058_cutoffs.json'); fc65=read(S.r65/f'{seed}/fit/free_f1_curve.json'); fc70A=read(S.r70/f'{seed}/fit/free_f1_curve.json'); fc70B=read(S.r70/f'{seed}/fit/free_f1_curve_at_E0058_cutoffs.json')
        assert fcA['cutoff']==fc65['cutoff']==fc70A['cutoff']==LOCK_CUT2[seed] and fcB['cutoff']==fc70B['cutoff']==LOCK_CUT[seed]
        curves[seed]={}
        for stname,key in (('raw','raw_mean_dev_free_f1'),('ema','ema_mean_dev_free_f1')):
            stA=list(fc65[key])+list(fc70A[key])+list(fcA[key]); lkA=list(fc65['looks'])+list(fc70A['looks'])+list(fcA['looks']); kmax=int(np.argmax(stA))
            def sl_(fc_,first,last=None): return dict(zip(('slope_per_10000_updates','points'),f1slope(fc_['looks'],fc_[key],first,EVERY,last)))
            curves[seed][stname]={'at_cutoff_0.52_0.58':{'cutoff':fcB['cutoff'],'E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1):sl_(fcB,END_WIN),'E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1):sl_(fc70B,E70_WIN,E70_LOOKS-1),'E0071_max_f1_segment':max(fcB[key]),'E0071_look_of_max':fcB['looks'][int(np.argmax(fcB[key]))],'E0071_f1_at_last_look':fcB[key][-1],'E0070_f1_at_last_look':fc70B[key][-1],'E0071_points':len(fcB[key])},
                                  'at_cutoff_0.54_0.64':{'cutoff':fcA['cutoff'],'E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1):sl_(fcA,END_WIN),'E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1):sl_(fc70A,E70_WIN,E70_LOOKS-1),'stitched_E0065_E0070_E0071_max_f1':stA[kmax],'stitched_look_of_max':lkA[kmax],'E0071_f1_at_last_look':fcA[key][-1],'E0070_f1_at_last_look':fc70A[key][-1],'E0065_f1_at_look_1440':fc65[key][-1],'stitched_points':len(stA)}}
        endbs[seed]['ema_f1_slopes_per_10000_updates_E0071_end_of_budget']={'cutoffs_0.54_0.64':curves[seed]['ema']['at_cutoff_0.54_0.64']['E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1)],'cutoffs_0.52_0.58':curves[seed]['ema']['at_cutoff_0.52_0.58']['E0071_slope_end_of_budget_looks_%d_%d'%(END_WIN,NLOOK-1)]}
        endbs[seed]['ema_f1_slopes_per_10000_updates_E0070_looks_2640_2880']={'cutoffs_0.54_0.64':curves[seed]['ema']['at_cutoff_0.54_0.64']['E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1)],'cutoffs_0.52_0.58':curves[seed]['ema']['at_cutoff_0.52_0.58']['E0070_slope_looks_%d_%d'%(E70_WIN,E70_LOOKS-1)]}
        # per-graph development NLL and NLL per cover link (batch-14 finding 4) at E0065's end state and at this record's selected states
        es65_=torch.load(S.r65/f'{seed}/fit/resumable_end_state.pt',weights_only=True,map_location='cpu'); assert sha(S.r65/f'{seed}/fit/resumable_end_state.pt')==E65_END_SHA[seed]==S.e65_end_sha[seed]
        def state_model(st_):
            mm_=C.createB().eval(); mm_.load_state_dict({k_:v_.clone() for k_,v_ in st_.items()},strict=True); return mm_
        def passes_pilot(u_): return u_//192 if u_<=E65_TOTAL else E65_TOTAL//192+(u_-E65_TOTAL)//PB
        def passes_te03(u_): return 0 if u_<=E65_TOTAL else (u_-E65_TOTAL)//PB
        cov_={'pilot_rows_0_63':S.pool_cover[:SUB_ROWS],'train_extra_03_rows_6144_6207':S.pool_cover[NPOOL65:NPOOL65+SUB_ROWS],'development_64':S.raw_dev_cover}
        st_models={'E0065_end_raw':(state_model(es65_['raw']),E65_TOTAL),'E0065_end_ema':(state_model({**es65_['raw'],**es65_['ema']}),E65_TOTAL),'E0071_selected_raw':(models['raw'],192*loaded['raw']['epoch']),'E0071_selected_ema':(models['ema'],192*loaded['ema']['epoch'])}
        pgn={}
        for nm_,(mm_,u_) in st_models.items():
            with torch.no_grad(): vv_={'pilot_rows_0_63':C.pool_rows_nll(mm_,0),'train_extra_03_rows_6144_6207':C.pool_rows_nll(mm_,NPOOL65),'development_64':C.validation(mm_)}
            ent={'update':u_,'look':u_//192,'full_passes_completed_pilot_rows':passes_pilot(u_),'full_passes_completed_train_extra_03_rows':passes_te03(u_),'note_presentations':'each full pass presents every pool row once (orientation alternates by global pass parity); a partial pass in progress at a mid-pass look is not counted; development graphs are never trained on','sets':{}}
            for k_,v_ in vv_.items():
                nl_=v_.detach().double().numpy(); lk_=cov_[k_].flatten(1).sum(1).double().numpy(); assert nl_.shape==(64,) and lk_.shape==(64,) and (lk_>0).all()
                ent['sets'][k_]={'nll_per_graph':nl_.tolist(),'cover_links_per_graph':lk_.tolist(),'nll_per_cover_link_per_graph':(nl_/lk_).tolist(),'nll_mean':float(nl_.mean()),'nll_median':float(np.median(nl_)),'nll_per_cover_link_mean':float((nl_/lk_).mean()),'nll_per_cover_link_median':float(np.median(nl_/lk_)),'total_nll_over_total_links':float(nl_.sum()/lk_.sum()),'mean_cover_links':float(lk_.mean())}
            pgn[nm_]=ent
        baseline.write(out/str(seed)/('per_graph_nll'+ssuf+'.json'),pgn)
        pgns[seed]={nm_:{'update':e_['update'],'look':e_['look'],'full_passes_completed_pilot_rows':e_['full_passes_completed_pilot_rows'],'full_passes_completed_train_extra_03_rows':e_['full_passes_completed_train_extra_03_rows'],**{k_:{kk_:vv_ for kk_,vv_ in s_.items() if kk_ in ('nll_mean','nll_median','nll_per_cover_link_mean','nll_per_cover_link_median','total_nll_over_total_links','mean_cover_links')} for k_,s_ in e_['sets'].items()}} for nm_,e_ in pgn.items()}
        del es65_
        fe=read(fitdir/'fit_evidence_before_scoring.json')
        summary['seeds'][str(seed)]={'arms':summaries,'executed_updates_this_record':SEG_UPDATES,'total_updates_including_E0065_first_half':TOTAL_UPDATES,'raw_selected_epoch':loaded['raw']['epoch'],'ema_selected_epoch':loaded['ema']['epoch'],'selections':selj,'fit_timing':read(fitdir/'timing.json'),'raw_curve_argmin_epoch':cvC['raw_selected_epoch'],'ema_curve_argmin_epoch':cvC['selected_epoch'],'fit_seconds':fe['fit_seconds'],
                                     'identity_checks':ident,'frozen_tensor_checks':C.frozen_log,'truncation_gate':tg,'nll_blocks':blocks[seed],'free_f1_curve_summary':curves[seed],'norm_summary':norms[seed],'end_of_budget_dynamics':endbs[seed],'per_graph_nll_summary':pgns[seed],'candidate_raw_dev_nll_min':cvC['raw_selected_validation_nll'],'candidate_raw_dev_nll_at_final_look':rC[-1],'candidate_ema_dev_nll_min':cvC['selected_validation_nll'],'preflight':C.pre['locked_reference_replay'],'diagnostics':diag_by_seed[seed],'resumable_state_files':['fit'+fs+'/resumable_state_%d.pt'%u_ for u_ in SNAP_UPDATES]+['fit'+fs+'/resumable_end_state.pt']}
        baseline.write(summary_path,summary)
    summary['paired']={n:baseline.bootstrap(v) for n,v in deltas.items()}; q=summary['paired']['primary_ema_minus_E0066_ema']
    summary['truncation_gate']={str(s):trunc_gates[s] for s in SEEDS}; summary['truncation_gate_passed']=bool(all(trunc_gates[s]['passed'] for s in SEEDS))
    # graph counts for the primary and the raw secondary
    def graph_counts(vs):
        arr=np.array(vs,dtype=np.float64); pm=arr.mean(axis=0)
        return {'per_seed_graphs_favouring_candidate':{str(s_):int((arr[i]>0).sum()) for i,s_ in enumerate(SEEDS)},'per_seed_graphs_favouring_control':{str(s_):int((arr[i]<0).sum()) for i,s_ in enumerate(SEEDS)},'per_seed_graphs_tied':{str(s_):int((arr[i]==0).sum()) for i,s_ in enumerate(SEEDS)},'graph_paired_graphs_favouring_candidate':int((pm>0).sum()),'graph_paired_graphs_favouring_control':int((pm<0).sum()),'graph_paired_graphs_tied':int((pm==0).sum()),'graphs':int(len(pm))}
    summary['graph_counts']={n:graph_counts(v) for n,v in deltas.items()}
    # descriptive (never used for selection or promotion): E0071-E0070 (matched reference), E0071-E0065 and the common-cutoff primary; EMA at each record's own selected state and cutoff, graph-paired, default_rng(20261202)
    e71={s_:np.array(F[s_]['ema'],dtype=np.float64) for s_ in SEEDS}; e65={s_:refv['E0065'][s_] for s_ in SEEDS}; e70={s_:refv['E0070'][s_] for s_ in SEEDS}; e66r={s_:refv['E0066'][s_] for s_ in SEEDS}
    def desc_contrast(name,vs,definition):
        b=baseline.bootstrap(vs); res='resolved' if (b['interval_95'][0]>0 or b['interval_95'][1]<0) else 'unresolved'
        return {'definition':definition,'contrast':b,'interval_excludes_zero':res=='resolved','called':res,**graph_counts(vs)}
    d70=[e71[s_]-e70[s_] for s_ in SEEDS]
    summary['descriptive_E0071_minus_E0070']=desc_contrast('E0071-E0070',d70,'Matched reference (the budget step at rate 0.001): EMA at each record\'s own selected look and cutoff (E0070 seed 7 look 2,851 cutoff 0.52, seed 17 look 2,864 cutoff 0.65). Identically zero if this record\'s selected EMA state is E0070\'s')
    summary['descriptive_E0071_minus_E0070']['identically_zero']=bool(all(bool(np.all(x==0)) for x in d70)); summary['descriptive_E0071_minus_E0070']['candidate_EMA_state_is_E0070_selected_EMA_state_by_seed']={str(s_):bool(sel_table[s_]['ema']['checkpoint_sha256']==E70_EMA_CK[s_]) for s_ in SEEDS}; summary['descriptive_E0071_minus_E0070']['E0070_ema_f1_by_seed']={str(s_):float(e70[s_].mean()) for s_ in SEEDS}
    summary['descriptive_E0071_minus_E0065']=desc_contrast('E0071-E0065',[e71[s_]-e65[s_] for s_ in SEEDS],'Two second halves at rate 0.001 against none: EMA at each record\'s own selected look and cutoff (E0065 seed 7 look 1,365 cutoff 0.61, seed 17 look 1,436 cutoff 0.60)')
    summary['descriptive_E0071_minus_E0065']['E0065_ema_f1_by_seed']={str(s_):float(e65[s_].mean()) for s_ in SEEDS}; summary['descriptive_E0071_minus_E0065']['E0070_minus_E0065_reference_mean']=float(np.mean([(e70[s_]-e65[s_]).mean() for s_ in SEEDS]))
    cc_={s_:np.array(G[(s_,'ema')][round(E66_EMA_REF[s_][0]*100)-1],dtype=np.float64) for s_ in SEEDS}
    summary['descriptive_common_cutoff_primary']=desc_contrast('E0071_ema_at_E0066_cutoffs-E0066_ema',[cc_[s_]-e66r[s_] for s_ in SEEDS],'The selected E0071 EMA state scored at E0066\'s locked EMA cutoffs (0.61 seed 7, 0.59 seed 17) minus E0066 EMA at the same cutoffs; not the primary')
    summary['descriptive_common_cutoff_primary']['cutoffs']={str(s_):E66_EMA_REF[s_][0] for s_ in SEEDS}; summary['descriptive_common_cutoff_primary']['E0071_ema_f1_at_E0066_cutoff_by_seed']={str(s_):float(cc_[s_].mean()) for s_ in SEEDS}
    summary['descriptive_ema_minus_own_raw']={'E0071':summary['paired']['ema_minus_raw'],'E0070_reference_mean_delta':E70_EMA_MINUS_RAW,'E0066_reference_mean_delta':E66_EMA_MINUS_RAW,'note':'reference values from the plan'}
    summary['end_of_budget_dynamics_by_seed']={str(s_):endbs[s_] for s_ in SEEDS}; summary['per_graph_nll_summary_by_seed']={str(s_):pgns[s_] for s_ in SEEDS}
    summary['reference_E0070']={'manifest_sha256':E70_MANIFEST,'end_state_sha256':E70_END_SHA,'ema_refs':{str(k):list(v) for k,v in E70_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E70_RAW_REF.items()},'ema_checkpoint_sha256':E70_EMA_CK,'raw_checkpoint_sha256':E70_RAW_CK,'ema_selected_looks':E70_EMA_EP,'raw_selected_looks':E70_RAW_EP,'ema_f1_mean':float(np.mean([e70[s_].mean() for s_ in SEEDS]))}
    summary['reference_E0066']={'note':'E0066 locked EMA and raw states (control); values from its sealed summary and archive','manifest_sha256':E66_MANIFEST,'ema_checkpoint_sha256':E66_EMA_CK,'raw_checkpoint_sha256':E66_RAW_CK,'ema_refs':{str(k):list(v) for k,v in E66_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E66_RAW_REF.items()},'E0071_primary_ema_minus_E0066_ema':q,'E0071_raw_minus_E0066_raw':summary['paired']['raw_minus_E0066_raw'],'E0071_ema_minus_raw':summary['paired']['ema_minus_raw'],'E0066_own_ema_minus_raw':S.e66sum['paired']['ema_minus_raw']}
    summary['reference_E0065']={'manifest_sha256':E65_MANIFEST,'ema_refs':{str(k):list(v) for k,v in E65_EMA_REF.items()},'raw_refs':{str(k):list(v) for k,v in E65_RAW_REF.items()},'ema_checkpoint_sha256':E65_EMA_CK,'raw_checkpoint_sha256':E65_RAW_CK}
    summary['pre_clip_gradient_norm_summary_by_seed']={str(s):clipsum[s] for s in SEEDS}; summary['ablation_details']=abl_detail
    summary['selection_table']={str(s):sel_table[s] for s in SEEDS}
    summary['grid_layout']='each grid_f1_per_graph_99_thresholds.npy is saved as (64 graphs, 99 cutoffs), column j = cutoff (j+1)/100; E0056 onward archives (E0066, E0065) are also (64,99) and E0055 (99,64); every archive was oriented by shape on loading and the locked and truncation arms were compared with their archives in the (99,64) internal layout (equal exactly)'
    summary['ablation_per_graph_f1_change_ablated_minus_with']={f'{k[0]}/{k[1]}/{k[2]}':{'mean':float(v.mean()),'min':float(v.min()),'max':float(v.max())} for k,v in ablations.items()}
    desc={'split_rng_seed':PERM_SEED,'note':'threshold-only; descriptive, never a decision input; computed from the 99-threshold per-graph grids of the fixed selected states. control_recalibrated re-calibrates the control cutoff inside each split; control_locked keeps the control at its locked cutoff.'}
    def lockedrow(s_,arm_): return G[(s_,arm_)][round(locked_all[arm_][s_][0]*100)-1]
    locked_all={'E0066_ema':E66_EMA_REF,'E0066_raw':E66_RAW_REF}; CF_ARMS=('E0066_raw','E0066_ema','raw','ema')
    for kind,fn in (('cross_fitted',lambda g: crossfit(g,perm)[0]),('leave_one_out',lambda g: loo(g)[0])):
        per={arm:{s:fn(G[(s,arm)]) for s in SEEDS} for arm in CF_ARMS}
        desc[kind]={'control_recalibrated':{**{f'{arm}_mean_f1':float(np.mean([per[arm][s].mean() for s in SEEDS])) for arm in CF_ARMS},'primary_ema_minus_E0066_ema':baseline.bootstrap([per['ema'][s]-per['E0066_ema'][s] for s in SEEDS]),'raw_minus_E0066_raw':baseline.bootstrap([per['raw'][s]-per['E0066_raw'][s] for s in SEEDS]),'ema_minus_raw':baseline.bootstrap([per['ema'][s]-per['raw'][s] for s in SEEDS])},
                    'control_locked':{'E0066_ema_locked_mean_f1':float(np.mean([lockedrow(s,'E0066_ema').mean() for s in SEEDS])),'E0066_raw_locked_mean_f1':float(np.mean([lockedrow(s,'E0066_raw').mean() for s in SEEDS])),'ema_mean_f1':float(np.mean([per['ema'][s].mean() for s in SEEDS])),'raw_mean_f1':float(np.mean([per['raw'][s].mean() for s in SEEDS])),'primary_ema_minus_E0066_ema':baseline.bootstrap([per['ema'][s]-lockedrow(s,'E0066_ema') for s in SEEDS]),'raw_minus_E0066_raw':baseline.bootstrap([per['raw'][s]-lockedrow(s,'E0066_raw') for s in SEEDS])}}
    summary['descriptive_selection_corrected']=desc; summary['nll_blocks_by_seed']={str(s):blocks[s] for s in SEEDS}; summary['free_f1_curve_summary_by_seed']={str(s):curves[s] for s in SEEDS}; summary['norm_summary_by_seed']={str(s):norms[s] for s in SEEDS}
    summary['diagnostics_pooled']={m:{'true_prefix_minus_free_paired_gap':baseline.bootstrap([diag_by_seed[s][m]['prefix']['gap_per_graph'] for s in SEEDS]),'taxonomy_margin_pooled_over_seeds':{k_:qstats(np.concatenate(v_)) for k_,v_ in tax_arrays[m].items()}} for m in ('E0071','E0071_at_E0066_cutoff','E0066')}
    summary['diagnostics_pooled']['gap_E0071_at_selected_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0071']['prefix']['gap_per_graph'],diag_by_seed[s]['E0066']['prefix']['gap_per_graph'])] for s in SEEDS])
    summary['diagnostics_pooled']['gap_E0071_at_E0066_cutoff_minus_E0066']=baseline.bootstrap([[x-y for x,y in zip(diag_by_seed[s]['E0071_at_E0066_cutoff']['prefix']['gap_per_graph'],diag_by_seed[s]['E0066']['prefix']['gap_per_graph'])] for s in SEEDS])
    summary['grid_argmax_threshold_agrees_with_calibration']={f'{k[0]}/{k[1]}':v for k,v in grid_agrees.items()}
    summary['all_checks_passed']=bool(all(summary['seeds'][str(s)]['identity_checks']['all_passed'] for s in SEEDS) and all(v['passed'] for v in lgate.values()) and all(v['passed'] for v in rsg.values()) and all(v['passed'] for v in fpg.values()) and all(v['passed'] for k,v in gate.items() if isinstance(v,dict)) and all(read(pdir/str(s)/'optimizer_gate.json')['passed'] for s in SEEDS) and summary['dual_checks_all_passed'] and summary['labelling_confirmed'] and cgate['passed'] and summary['truncation_gate_passed'])
    summary['qualifies']=bool(summary['all_checks_passed'] and q['mean_delta']>=.005 and min(q['seed_deltas'].values())>0 and q['interval_95'][0]>0)
    summary['total_seconds']=elapsed(); baseline.write(summary_path,summary); print('done',round(elapsed(),1),flush=True)

if __name__=='__main__': main()
