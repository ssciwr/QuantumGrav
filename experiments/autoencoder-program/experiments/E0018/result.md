# E0018 transitive-order supervision for atom codes

The candidate with reachability supervision achieved mean development F1 of 0.8497639. The gain over E0017 was 0.0046734 (paired 95% interval [0.002248, 0.007130]). Both seeds improved, but the mean fell below 0.005. E0017 remains incumbent under the registered comparison. The consecutive valid non-improvement count advances to one pending independent review.

| Seed | E0017 F1 | Continued control F1 | Candidate F1 | Candidate epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8469708 | 0.8543964 | 0.8535037 | 51 / 0.56 |
| 17 | 0.8432102 | 0.8462764 | 0.8460241 | 56 / 0.52 |

Candidate minus continued control was −0.0005725 (95% interval [−0.0020661, 0.0008833]). Standard continuation gained 0.0052460 over E0017 (95% interval [0.0027694, 0.0078416]). This was the prespecified attribution control. The evidence leaves the auxiliary head's benefit unresolved.

All four fits completed exactly 720 updates. The worker checked transitive closure and orientation, gradient propagation, initial shared state and scores, live versus stale validation codes and the head's isolation from free rollout. Both reach projections received nonzero gradients and changed. All selected covers were valid ordered reductions, with zero exact matches. No test or confirmation payloads were accessed.

The [plan](plan.md) was pushed at `f922fd7`. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0018/attempt-01/` contains 59 listed artifacts. Manifest SHA-256 `cab973d51941c8f805ae0a0cfb5e4a1fe5e9fb76a069087a4fd450c3f53852e5`. Control checkpoint digests are `cac4be3c3cd1bb1f2e88aeb08122e24a2d03865b06a2d2855065b5a89c91e635` (seed 7, epoch 51) and `d7973403f41170c5f67c3a5de97c73bf29c9955de694e2d42470ac40f3e8ba39` (seed 17, epoch 56), both at cutoff 0.56. Exact launch source, commands, traces and per-graph rows are archived. Total launch runtime was 103.7 seconds.
