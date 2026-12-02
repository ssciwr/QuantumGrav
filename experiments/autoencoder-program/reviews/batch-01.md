# Independent review of E0001–E0005

A fresh GPT-6.2 Sol reviewer at xhigh inspected the published sources and external artifacts read-only. The review cleared all five experiment records. E0004 remains the incumbent at 0.7973998 development F1. The consecutive valid non-improvement count is one. There are no blocking findings or required reruns.

| Record | Publication commit | Verdict | Paired development comparison and 95% interval |
| --- | --- | --- | --- |
| B0000 | `a6b5480` | Initial reference retained at 0.7568212 | Nonlinear vs dot product +0.0580534 [0.0528397, 0.0634930] |
| E0001 | `61541c1` | Valid regression. Precision declined in both seeds | Score order vs B0000 −0.0141496 [−0.0190741, −0.0096874] |
| E0002 | `f310e0c` | Valid promotion. Both equal-update comparisons favor joint refinement | Joint vs B0000 +0.0215853 [0.0176787, 0.0254698] |
| E0003 | `60c42da` | Valid promotion. The training penalty's contribution remains uncertain | Candidate vs E0002 +0.0123626 [0.0093354, 0.0153444] |
| E0004 | `e915026` | Valid promotion. The birth-gap feature's contribution remains uncertain | Candidate vs E0003 +0.0066308 [0.0040816, 0.0091745] |
| E0005 | `fd7ba0b` | Valid regression. The cap lost recall and at each common cutoff between the two policy optima | Capped vs E0004 −0.0354531 [−0.0394129, −0.0316045] |

Joint refinement in E0002 gained 0.0204798 over frozen-encoder continuation (95% interval [0.0168619, 0.0240393]). Seed gains were 0.0198090 and 0.0211506, and the gain persisted at every common cutoff between the two selected cutoffs for each seed. Both arms used identical initial weights, optimizer settings and 720 minibatches, with the same frozen decoder and global latent. The archived tensors verify updates in both joint encoder layers and unchanged control encoder weights. The practical intervention includes scorer co-adaptation and global gradient clipping over the corresponding trainable parameters.

The cumulative E0004 gain over locked B0000 was 0.0405786 (paired development interval [0.0355044, 0.0455858]). Seed gains were 0.0394128 and 0.0417444. This comparison combines further fitting with changes to the loss and scorer. The direct equal-update deltas were 0.0009095 [−0.0018194, 0.0036389] for E0003 and 0.0003825 [−0.0016199, 0.0024111] for E0004, with opposite seed directions in each case. The repeatedly used development cohort supports promotion decisions. Fresh confirmation remains pending.

The reviewer verified six archive manifest digests, all 167 artifacts, published sources, historical helper digests, checkpoint links and configurations. Independent positioned reads recovered the 384 training and 64 development IDs, order, payload hashes, ordered covers and unique source seeds. All 448 directed Weisfeiler–Lehman fingerprints were distinct in the audited cohorts. Excluded records contributed only the headers needed to skip their payloads. The whole-file binary digest is inherited from generator provenance. The reviewer independently identified the 318,210 omitted training nonedges.

Free decoding receives the frozen 64 × 16 float32 code through derived scores, the announced size, and generated state. The encoder observes the full cover and computes declared degree, depth, birth and neighboring features. Teacher-forced states, eligibility and caches are confined to fitting and diagnostics. E0005's score and cap use the same donor code. Archived target-swap checks passed. The 4 KiB code supports structured reconstruction. Bit-rate compression remains unmeasured.

Independent edge-level rescoring verified all 3,328 archived E0001–E0005 predictions and cover validity. Successive incumbent replays matched bit for bit. The reviewer checked all 24 threshold selections, all 16 fitted checkpoint selections, six paired minibatch logs, and the paired percentile intervals. The saved code and logs support intermediate training checks and the E0005 readout's development MAE. The B0000 dot-product rows and sweep support its aggregate, while the archive lacks covers for independent edge-level rescoring. Shuffled-code intervals are descriptive because the donor rotation links recipients. Matched intervals condition on the two model seeds and selected fits.

The next plan will be committed before execution so Git records the registration order. Continue the E0004 recipe unchanged for 60 epochs against its locked checkpoint. A follow-up equal-update counterfactual can continue the E0003 standard-loss control without a gap feature to compare with E0004. Prepare a hash-verified restoration path for the decoder patch and authorized pilot data before the confirmation freeze.
