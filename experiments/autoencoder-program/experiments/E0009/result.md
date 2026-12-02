# E0009 one additional cover-message pass in the encoder

The residual message pass raised mean development F1 to 0.8228561. Its gain over E0006 was 0.0185215 (paired 95% bootstrap interval [0.0150964, 0.0219324]). Both seeds improved. E0009 becomes incumbent under the registered rule, pending independent review. The consecutive valid non-improvement count resets to zero.

| Seed | E0006 F1 | Equal-budget continuation F1 | Candidate F1 | Candidate epoch / threshold |
| --- | ---: | ---: | ---: | --- |
| 7 | 0.8078082 | 0.8116549 | 0.8258448 | 60 / 0.53 |
| 17 | 0.8008609 | 0.8068649 | 0.8198674 | 59 / 0.53 |

The candidate gained 0.0135962 over equal-budget continuation (95% interval [0.0106219, 0.0165441]). The continuation gained 0.0049253 over E0006 (95% interval [0.0023132, 0.0075144]), and its two checkpoint digests exactly match the E0008 standard true-prefix controls. Both candidate weight matrices received nonzero gradients and updated. Both fitted arms executed the same 720 updates per seed. The pre-fit encoder perturbations distinguished live from stale validation codes in each fitted arm. Selected-checkpoint checks, free target substitution, strict reload, and ordered cover validity passed.

The launch stopped once before fitting because the decoder hash used the wrong checkout path. The file paths were corrected and the setup error was preserved. Scoring then stopped after both seed-7 fits because an assertion compared a per-graph vector with a scalar mean. The worker corrected the check and reused both seed-7 checkpoints and actual update traces. A scoring resume stopped at an existing directory and preserved its partial output. A subsequent resume scored the saved weights and fitted only the missing seed-17 arms. Seed-7 fit durations were lost when the initial scoring process stopped, so the two fields are null. The archived resume command's display redirection says `resume.log`; the actual log is `resume-02.log`. Launch and resume digests are both retained.

The verified archive at `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/E0009/attempt-01/` contains 56 listed artifacts. Its `artifact-manifest.json` digest is `fa56388c061b0353fe12c695be7a0af85bcb6ad3fc3071c20a4f4fae5fcb42ef`. The promoted checkpoints at `7/candidate/checkpoint.pt` and `17/candidate/checkpoint.pt` have digests `9cbfb1d489011fbfd9ebf398c17acbf2d73ae6b57dd3a0e445b69ab7cb27c563` and `5058031fa169e4522623a92203665dbc4724c028a97a791fa3d41299a72a8f20`. Exact commands and evidence are in the archive. [The registered plan](plan.md) was pushed before fitting as `3219c66`.
