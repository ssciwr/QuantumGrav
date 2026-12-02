# Independent review of E0011–E0015

A fresh GPT-6.2 Sol reviewer at xhigh inspected the published code, launch snapshots and archives read-only. All five records clear review. E0011 remains incumbent at 0.8319997 development F1. The consecutive valid non-improvement count is four. Fresh confirmation remains pending.

| Record | Publication | Verdict | Paired development comparison and 95% interval |
| --- | --- | --- | --- |
| E0011 | `e4974d3` | Valid promotion from continuing the unchanged recipe | +0.0091437 [0.0069650, 0.0112337] vs E0009 |
| E0012 | `715e00d` | Valid regression at matched planned and executed update budgets. Effective counts corrected below | −0.0177413 [−0.0214788, −0.0139850] vs E0011 |
| E0013 | `7df250a` | Valid non-improvement. Soft F1 showed no attributable gain | +0.0026057 [0.0006227, 0.0046256] vs E0011 |
| E0014 | `36ccdad` | Valid non-improvement using the corrected reference audit | +0.0028806 [0.0008855, 0.0049713] vs E0011 |
| E0015 | `d552ec5` | Valid non-improvement. The weighting effect remains unresolved | +0.0032237 [0.0010747, 0.0054533] vs E0011 |

E0011 used the same encoder wrapper, loss, validation callback and cache checks as E0009. The start tensors and replayed incumbent covers matched exactly. Both fits executed 720 updates with the archived order. Their selected states retained 720 and 624 updates. At the common cutoff 0.53, the gains were 0.0073206 and 0.0089433. Seed 7 also favored E0011 at every common cutoff from 0.48 through 0.53.

E0012 supports the specific neighbor residual over the specific node-local residual with the same added parameter count. Neighbor aggregation led after both blocks and at every common cutoff between the two policy optima in each seed. The node-local branch still had the same original neighborhood-aware lower layers. Both paths executed 720 updates per seed per block. The archive's `selected_effective_updates_since_E0006` field includes updates already in E0006, and the E0011 control's `update_count` covers its final block only. The cumulative selected counts from the locked E0006 starting point are:

| Comparison | Local, seeds 7 / 17 | Neighbor, seeds 7 / 17 |
| --- | ---: | ---: |
| One block | 720 / 612 | 720 / 708 |
| Two blocks | 1,236 / 1,296 | 1,440 / 1,332 |

All 68 E0012 attempt-01 files matched their snapshots. The authorized repair ran the 2,880 registered attempt-02 updates plus the 720 in the original failed block. The original, preserved and replacement seed-7 block-1 checkpoint bytes match at SHA-256 `fea6a412d7c7444138fda6499e8dbc6d078a031bd2e15a1a649072e1014a8fe4`. Its curve matches at `8c67d6bcd11190f1ac3c326a873cf9b3568e1952938afc884f515ef11c8ce4d0`. All four executed attempt-02 traces match the registered orders. The seal is preserved.

E0013–E0015 share the exact archived E0013 standard-rate continuation, which gained 0.0042290 [0.0018789, 0.0066606] over E0011. Against that control the deltas were −0.0016233 [−0.0035028, 0.0003517] for soft F1, −0.0013483 [−0.0031276, 0.0004357] for the lower rate, and −0.0010052 [−0.0032768, 0.0013268] for learned neighbor weights. The E0014 corrected audit read the E0011 candidate arm and replaced the superseded reference comparison. Its fitter's loaded source state was tensor-identical to the separately checked clone. The E0015 real-code perturbation, likelihood checks and nonzero gradients support the weighting implementation. Its synthetic direct-mean example exercised nearly equal neighbor weights because of the fixture. Future weighted-mean fixtures should include explicitly unequal logits. E0011 and E0015 label their registration revision `base_commit`; the preregistered plans and Git ancestry establish the science bases.

The reviewer verified 241 sealed batch and supplemental files, launch bytes, historical helper and config digests, 14 fitted selections/orders and every reported paired interval. Independent positioned reads confirmed the order, hashes and source groups of all 384 training and 64 development graphs. All 448 directed graph fingerprints were distinct. The reviewer rescored 2,816 saved batch covers at the edge level and verified each as a valid ordered reduction. Free rollout receives only code-derived scores, known size, cutoff, fixed weights and generated history. The cache's old codes are replaced by current encoder output for fitting and development selection. Matched intervals condition on the two model seeds and reused development cohort. Donor rotation makes shuffled intervals descriptive.

No empirical rerun is required. Next, continue once from the sealed E0013 standard-rate control with the same recipe. Measure the incremental gain against those checkpoints and apply the promotion rule against E0011.
