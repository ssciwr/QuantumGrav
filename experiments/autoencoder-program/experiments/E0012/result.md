# E0012 parameter-matched node-local encoder residual

The node-local path reached 0.8142585 mean development F1 after two blocks. The difference from locked neighbor-encoder E0011 was −0.0177413 (paired 95% interval [−0.0214788, −0.0139850]). Both seeds favored E0011. E0011 remains incumbent, and the consecutive valid non-improvement count advances to one pending independent review.

| Seed | Local block 1 F1 | E0009 F1 | Local block 2 F1 | E0011 F1 | Block 2 epoch / threshold |
| --- | ---: | ---: | ---: | ---: | --- |
| 7 | 0.8128077 | 0.8258448 | 0.8184277 | 0.8351888 | 43 / 0.51 |
| 17 | 0.8077939 | 0.8198674 | 0.8100893 | 0.8288107 | 57 / 0.53 |

The one-block difference from E0009 was −0.0125553 (95% interval [−0.0155478, −0.0095977]). At both matched planned budgets, the neighbor pass outperformed the registered equal-parameter node-local residual. The experiments compare these specific residual functions with the same starting model, loss, seeds, minibatch order and checkpoint rule. Both arms used the same representation size.

Attempt 01 stopped after seed 7 block 1 completed 720 updates. The fitter's final change diagnostic expected the new parameter in the starting-state snapshot and failed before saving its actual trace. The [repair authorization](repair.md) at `70f4a5f` allowed one replacement fit from the same start. The replacement reproduced the selected tensors, checkpoint digest, epoch, validation NLL and learning-curve bytes exactly. All 68 preserved attempt-01 files matched their snapshots. Attempt 02 executed 720 updates in each of four blocks. The total including the failed attempt was 3,600 updates. All four saved traces matched the registered order. Strict reload, likelihood and free rollout checks passed.

The [plan](plan.md) was pushed at `04f972e` before execution. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0012/attempt-02/` contains 54 artifacts, including scope, launch bytes, commands, actual traces, candidate and locked-reference comparisons, and per-graph rows. Its `artifact-manifest.json` digest is `9d3ed00f4cd006d9a7b4f94ddafab9f567c7699a539c7b84f6ffca9a26636ac2`. Local block-2 checkpoint digests are `0cc7821ce353e49043d9a277a6b3ec2e6734050ce96bd47d329d60f9b5fac6ff` and `b38f0e3873b8c7971cb3d8e91d86d4ef4d6e01c0939e9cec2065cf4a07ab8e38` for seeds 7 and 17.

The [independent review](../../reviews/batch-03.md) corrects the archived effective-update field. The selected local versus neighbor counts since E0006 were 720/612 versus 720/708 after one block and 1,236/1,296 versus 1,440/1,332 after two blocks, in seed order 7/17. All arms ran the same planned updates per block.
