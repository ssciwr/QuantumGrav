# E0060 EMA horizon 0.999, read from E0059's fit

## Question and control

Every record since E0051 selects an EMA state with decay 0.99, an averaging horizon of about 100 updates, at looks 192 updates apart. EMA minus own raw has been +0.002 to +0.004. Seed 7 of the incumbent, E0058, has its EMA-NLL minimum at look 1,439 of 1,440, and every update was clipped. A longer horizon may average out more iterate noise.

Does an EMA with decay 0.999, instead of 0.99, improve free ordered cover-link F1 on the incumbent's fit? This is E0060 of the [re-ranked batch 12](../../proposals/batch-11-12.md), registered before E0059 launches as that proposal requires.

**Control.** E0058's EMA states, the incumbent.

**The single factor.** The tracker's decay. The 0.999 tracker runs inside [E0059's](../E0059/plan.md) fit. Over looks 0–1,440, that fit must replay E0058 bitwise, so this record's tracker reads exactly E0058's raw iterates. The 0.999 tracker is built and updated with exactly the 0.99 tracker's code, including its initialization and its `pending` handling, with only `DECAY` changed to 0.999. It only reads parameters: it consumes no random numbers and never feeds back into training.

## Validity rule

As registered in the proposal, E0060 is a valid single-factor record only if E0059's looks 0–1,440 replay E0058 bitwise: E0059's prefix gate. Q is empty after E0058's promotion, so the condition is expected to hold. If the prefix gate fails, E0060 is void here and runs separately as a bitwise replay of E0058 with the second tracker; stop and report.

## Primary rule

- **Candidate.** The 0.999 tracker at its earliest 0.999-EMA development-NLL minimum over looks 0–1,440. Its cutoff is calibrated on 0.01–0.99, ties toward the lowest.
- **Control.** E0058 EMA, locked:

  | Seed | Checkpoint SHA-256 | Look | Cutoff | F1 |
  | --- | --- | ---: | ---: | ---: |
  | 7 | `512b18fcfb839a07d636dfed1cc43c5fd8f8f8521851e0be3d301124787d939b` | 1439 | 0.52 | 0.9501421 |
  | 17 | `2d8ff0ef8d9aaf8f1173e87af380868fef960845b178d06e0a4904d141d10ba0` | 1376 | 0.58 | 0.9505489 |

  The mean is 0.9503455.
- **No raw secondary.** The raw iterates are E0058's, so a raw contrast would be identically zero. Report instead the 0.999 tracker minus E0058 raw (locked: seed 7 look 1360 cutoff 0.54 `26a2b337…`, seed 17 look 1305 cutoff 0.54 `10f0cf69…`).
- **Descriptive only:** the 0.999 tracker at its earliest minimum over all 2,881 looks of E0059, against E0059's 0.99 primary state.

## Execution

E0059's worker runs the fit and writes the 0.999 tracker's outputs into E0059's attempt. This record then has its own attempt, `E0060/attempt-01/`, for scoring, analysis and the seal. It verifies and records E0059's manifest digest and reads the 0.999 states from there. New source for this record goes under `experiments/E0060/`.

- **From the fit (in E0059's attempt):**
  - the 0.999 development NLL at every look;
  - the 0.999 state at its earliest minimum over looks 0–1,440, and over 0–2,880;
  - the training-subset NLL of the 0.999 tracker every 12th look;
  - the 0.999 tensors in the resumable end state.
- **Gates.**
  - E0059's prefix gate, as above.
  - Callback equivalence for the saved 0.999 states.
  - Replay of E0058 EMA at its locked cutoffs, with grids equal to the archive. E0058's grids are 64 × 99.
  - Cover validity, target substitution and cyclic shuffle.
- **Analysis.**
  - **Primary.** 0.999 minus E0058 EMA: graph-paired seed means, 10,000 bootstrap resamples with `default_rng(20261202)`, and seed deltas.
  - **Threshold diagnostics.** Split-half (`default_rng(20261204)`) and leave-one-out, under both conventions.
  - **Curves.** The 0.999 and 0.99 NLL curves side by side, with medians over looks 300–360, 660–720 and 1,320–1,440.
  - **Diagnostics.** The free versus true-prefix gap and the taxonomy on the selected 0.999 states.
- **Seal and report** as in E0058's plan, including `launch_commit` and checkpoint digests.

## Counting

Record E0059 first, then E0060.

The rule is the ordinary one against E0058 EMA: a gain of at least 0.005, both seeds favoring the candidate, and a positive lower bound.
- **If E0059 was not promoted,** a qualifying E0060 becomes the incumbent and resets the count to zero.
- **If E0059 was promoted,** a qualifying E0060 also resets the count to zero, but E0059 stays the incumbent. The 0.999 horizon is then carried to batch 13 as a factor to apply to E0059.
- **Any other valid completion** raises the count by one.

E0060 closes batch 12. The batch-12 review follows before any further experiment.
