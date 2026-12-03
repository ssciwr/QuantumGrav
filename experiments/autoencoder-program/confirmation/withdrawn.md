# C0001 withdrawn without execution

On 2026-12-03 the user resumed the research loop after E0020. The developmental stop recorded in [freeze.md](freeze.md) was a misunderstanding. The C0001 freeze (commit `c7e13a0`) is withdrawn without being executed. [freeze.md](freeze.md) and [execution-notes.md](execution-notes.md) stay unchanged as history.

No C0001 seed was drawn and no confirmation graph was generated. `C0001/attempt-01/` on the external archive was verified empty (`ls -A`) after the runner worker was stopped. No confirmation evidence exists. The end-of-campaign confirmation will be C0002, with a new freeze for the incumbent at that time.

## Unreviewed draft runner

[run_confirmation.py](run_confirmation.py) (SHA-256 `2d98a5c6fd639901f20a5ee42fc17e619fd96f00c0b553b24947faa663f80723`) is the state left by the stopped Claude Sonnet 5.5 worker. It is an **unreviewed draft** for the final confirmation. No independent audit has checked it and its `--execute` path has never run. C0002 must re-target it to its own freeze, complete it against the gaps listed for C0001, and audit it before any draw. Deviations 1 to 4 in execution-notes.md apply again.

Before it was stopped, the worker ran the no-draw `--preflight` mode, which only reads the development fold. It wrote to `/Volumes/Causal Set Silo/causal_sets/analysis/autoencoder/program/C0001/preflight-01/` (`preflight.json` SHA-256 `8820e7fef1c487215a4d0840ea85c12060ee921eb2845bf0e3aa2861e6f82dad`). Every frozen digest and the four strict checkpoint loads passed. Fixed-threshold free rollouts on the 64 development graphs reproduced the recorded per-seed F1 exactly: B0000 0.7600284 and 0.7536141, E0019 0.8562337 and 0.8488895 for seeds 7 and 17. This was a correctness check on the inference path with no fitting, calibration or selection. It is not development or confirmation evidence and its result is unreviewed.
