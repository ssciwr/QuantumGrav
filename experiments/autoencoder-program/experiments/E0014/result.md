# E0014 lower learning rate for incumbent continuation

Halving Adam's learning rate yielded mean development F1 of 0.8348804. The gain over E0011 was 0.0028806 (paired 95% interval [0.000886, 0.004971]). Both seeds improved, but the gain fell below the registered 0.005 bar. E0011 remains incumbent, and the consecutive valid non-improvement count advances to three pending independent review.

| Seed | E0011 F1 | Standard-rate control F1 | Lower-rate F1 | Selected epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8351888 | 0.8390453 | 0.8376510 | 57 / 0.56 |
| 17 | 0.8288107 | 0.8334121 | 0.8321098 | 56 / 0.54 |

The lower rate trailed the equal-update standard rate by 0.0013483 (95% interval [−0.003128, 0.000436]). The standard rate gained 0.0042290 over E0011 (95% interval [0.001879, 0.006661]). Both low-rate fits ran 720 updates at Adam 0.0005. The initial weights and minibatch order matched the archived E0013 control. Epoch-zero and selected checkpoints passed per-graph and mean likelihood checks. Strict reload, fixed-code target substitution and cover validity passed. Selected candidate NLL was 112.6223 and 118.5168. Fits took 14.65 and 14.08 seconds.

The [plan](plan.md) was pushed at `6da6fde` before execution. The verified fit archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0014/attempt-01/` contains 40 listed artifacts. Manifest SHA-256 `42936263a69126bf9b05fc19d98c5bbb715366b85d70992cc073bb6d42082e12`. The two candidate checkpoint digests are `19b33789c80ff8decfad59cf375d30f6db9ecd99cfe5ff26c12c0f5b07d7ad94` and `ce2d099250131ea1b339e6416a820b0c6db128d617f232eb0aedf191a2bdcff2`.

The first supplemental reference check read E0011's archived E0009 control folder and is superseded. The corrected `reference-audit-02/` supplement independently rescored the prescribed E0011 candidate and E0013 control folders, verified shared starting weights and exact trace alignment, and reproduced the table and paired intervals. Its manifest SHA-256 is `b473c741788eae021219704662bfbeb273ca221ba971d7afd1e98876dccce826`. Both supplemental checks used saved tensors with zero fitting or cutoff selection. The original fit seal is unchanged.
