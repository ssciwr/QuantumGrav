# Held-out cover-link reconstruction

The four cover-link features gave the linear decoder a small graph-specific
signal beyond minimal-atom count. With this head, using the matched latent
raised free cover-link F1 by 0.00343 on average and lowered teacher-forced link
NLL by 0.730 per graph. Both differences favored the matched latent at every
training seed. The F1 effect ranged from 0.00042 to 0.00507, and the feature arm's
absolute matched F1 averaged slightly below the constant-input linear arm.

The step-context MLP gave no demonstrated gain in graph-specific
reconstruction. With constant input its mean F1 rose by 0.00057 under both
latent assignments, driven by seed 7. That seed showed a better decoder under
either latent assignment, with no demonstrated gain in graph-specific
reconstruction. With cover features, switching to the MLP raised shuffled F1
at all three seeds while lowering mean matched F1 by 0.00039. The matched-latent
benefit seen with the linear head nearly disappeared. The decoder change
combines a nonlinear head and step context, so their individual effects cannot
be estimated from this comparison.

## Means over seeds 7, 17 and 29

Each paired row uses the same 63 test graphs and one fixed shuffle among
graphs with equal minimal-atom count. The single test graph with one minimal
atom has no partner. Free cover-link F1 is the mean over three rollouts per
graph. The NLL change is the mean paired difference in total link NLL per
graph under teacher forcing, computed as shuffled minus matched. Positive
values favor the matched latent. The last column also includes the singleton
in the matched evaluation.

| Encoder input | Decoder | Matched F1 | Shuffled F1 | Density F1 | Matched − shuffled F1 | Shuffled − matched NLL | Matched F1, all 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| Constant | Linear | 0.10666 | 0.10666 | 0.10379 | 0.00000 | 0.00000 | 0.10681 |
| Cover features | Linear | 0.10585 | 0.10241 | 0.10379 | +0.00343 | +0.72988 | 0.10595 |
| Constant | Step-context MLP | 0.10724 | 0.10724 | 0.10379 | 0.00000 | 0.00000 | 0.10719 |
| Cover features | Step-context MLP | 0.10546 | 0.10535 | 0.10379 | +0.00011 | +0.02357 | 0.10546 |

The density baseline scored 0.10357 on all 64 graphs. It used the training-fitted
acceptance probability of 0.15175 and the same transitive-reduction constraint.
All four models had mean matched F1 close to that baseline. The three seeds
share the same held-out graphs and latent donor assignment, so the results
measure sensitivity to training seed under this split and shuffle.

## Per-seed scores on the 63 paired graphs

| Variant | Seed | Selected epoch | Matched F1 | Shuffled F1 | Matched − shuffled F1 | Shuffled − matched NLL | Selected validation NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| constant-linear | 7 | 11 | 0.10756 | 0.10756 | 0.00000 | 0.00000 | 503.27 |
| constant-linear | 17 | 10 | 0.10778 | 0.10778 | 0.00000 | 0.00000 | 503.33 |
| constant-linear | 29 | 12 | 0.10466 | 0.10466 | 0.00000 | 0.00000 | 503.46 |
| cover-linear | 7 | 11 | 0.10310 | 0.10268 | +0.00042 | +1.15344 | 502.86 |
| cover-linear | 17 | 10 | 0.10748 | 0.10266 | +0.00481 | +0.71205 | 502.99 |
| cover-linear | 29 | 6 | 0.10696 | 0.10189 | +0.00507 | +0.32414 | 503.37 |
| constant-step-mlp | 7 | 12 | 0.11025 | 0.11025 | 0.00000 | 0.00000 | 500.70 |
| constant-step-mlp | 17 | 11 | 0.10768 | 0.10768 | 0.00000 | 0.00000 | 504.80 |
| constant-step-mlp | 29 | 7 | 0.10378 | 0.10378 | 0.00000 | 0.00000 | 505.53 |
| cover-step-mlp | 7 | 11 | 0.10426 | 0.10426 | 0.00000 | −0.00002 | 505.15 |
| cover-step-mlp | 17 | 11 | 0.10691 | 0.10660 | +0.00032 | +0.07073 | 502.70 |
| cover-step-mlp | 29 | 6 | 0.10520 | 0.10520 | 0.00000 | +0.00001 | 505.20 |

The original pilot files retained their pre-run SHA-256 checksums. All 12
selections matched the lowest recorded validation NLL, and every selected
checkpoint loaded and produced valid covers. The focused reconstruction,
decoder and linear-layer suites had 125 passes and two skips. The additional
autoencoder suite had 22 passes and two skips. Its distributed Gloo test
could not bind a socket in the sandbox.
