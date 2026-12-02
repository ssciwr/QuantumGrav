# E0015 learned neighbor weights in the residual encoder pass

Learned neighbor weighting reached mean development F1 of 0.8352235. The gain over E0011 was 0.0032237 (paired 95% interval [0.0010747, 0.0054533]). Both seeds improved, but the mean fell below 0.005. E0011 remains incumbent, and the consecutive valid non-improvement count advances to four. The third batch is due for independent review.

| Seed | E0011 F1 | Standard continuation F1 | Weighted-neighbor F1 | Selected epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8351888 | 0.8390453 | 0.8361100 | 60 / 0.57 |
| 17 | 0.8288107 | 0.8334121 | 0.8343369 | 56 / 0.56 |

Candidate minus E0013 continuation was −0.0010052 (95% interval [−0.0032768, 0.0013268]), with opposite directions across seeds. E0013 control gained 0.0042290 over E0011 (95% interval [0.0018789, 0.0066606]). The weighting mechanism's benefit remains unresolved. Candidate matched-minus-shuffled F1 was 0.7077729 (95% interval [0.6975659, 0.7178761]).

Each seed performed one 720-update fit. The learned weighting vector and existing projection both received nonzero gradients and changed. Synthetic direct weighted means, empty rows and exact zero-weight recovery passed. Epoch-zero likelihood and live-code checks passed. The signed reference checkpoints and covers, the update order, cohort, reconstruction metrics and cover validity were independently checked by the worker.

Two pre-fit fixture errors stopped attempts 01 and 02 at zero optimizer updates. The worker preserved and reverified both attempts. The [plan](plan.md) was pushed at `25fd8bd` before execution. The verified archive `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0015/attempt-03/` contains 44 artifacts including exact source snapshots, traces, timing and paired reference audit. Its manifest SHA-256 is `3b0cd7eadcbc3369c16c8b6be81005a16f2ee876a98d41b4eec26e4b79001a30`. Candidate checkpoint digests are `ff0f8b516d8eb68d5a04efaad7bc7c7858415a5c5c31de4f223ea6d8f70bbc30` and `9437c3f905d34f3fd7631716c157ff9e07dc60cd6de9ba4f81c12b4d97021a02`.
