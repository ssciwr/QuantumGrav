"""Writes gen-info.json for a generated E0079 data directory (input to check_data.py). Usage: mk_gen_info.py DATA_GEN_DIR"""
import json, os, sys
d = sys.argv[1]; j = os.path.expanduser('~/.cache/quantumgrav-e0079-julia')
json.dump({"generator_sha256": "d7776277183d710a8424b2cf12f2a5ebb41456b70246cdb3f84064590a5e8db3", "plan_sha256": "8a9383a0aaaa8adb37a8d51397f7b0d88df98e76e923ca49ea36b7a0355b5c99",
 "causalsets_path": j + "/CausalSets.jl-67c21ae (read-only git archive export of /Users/fabian/Desktop/Local Calculations/git_projects/Causal Sets/CausalSets.jl; the named worktree path does not exist on this host)",
 "causalsets_commit": "67c21ae2f462326e6a27aa8470f06c466da59cbe", "causalsets_tree": "803a38246018b0ad3114c8a6491940e60b1e9a23", "causalsets_archive_tar_sha256": "abbd0e2b8c1b02588dff8f04a2be21126ccae15413f4fca479faba0d414177dd",
 "causalsets_branch": "sparse_links_causets", "causalsets_status": "", "julia_version": open(d + "/julia-version.txt").read().strip(), "command": open(d + "/gen-command.txt").read().strip(), "threads": 6},
 open(d + "/gen-info.json", "w"), indent=2)
