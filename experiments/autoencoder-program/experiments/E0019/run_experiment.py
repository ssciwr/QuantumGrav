"""E0019: continue the standard E0018 two-residual control for one block."""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import platform
import sys
import time
from pathlib import Path
from statistics import median
import types
import torch.nn.functional as F
import torch
import yaml

HERE = Path(__file__).resolve().parent
AUDIT = HERE.parents[3]
E0004 = HERE.parent / "E0004/run_experiment.py"
E0016 = HERE.parent / "E0016/run_experiment.py"
E0016_SHA = "34eed62db63301f0273df0990efc6f8fad64732a8ab921ff42ddfe9894569308"
E0018_MANIFEST_SHA = "cab973d51941c8f805ae0a0cfb5e4a1fe5e9fb76a069087a4fd450c3f53852e5"
E0017_MANIFEST_SHA = "f1d59a394d71702bba4330f9240896cfaf72192d442e961d53c9dcb01becee31"
E0018_START = {7: "cac4be3c3cd1bb1f2e88aeb08122e24a2d03865b06a2d2855065b5a89c91e635",
               17: "d7973403f41170c5f67c3a5de97c73bf29c9955de694e2d42470ac40f3e8ba39"}
E0017_REFERENCE = {7: "a6dd5e779070919d173c5b0e4a9f0650727c64dea60e64ed9201bc2e68473102",
                   17: "423fecfdab8440d4a6df371aba483277f49ffff7122811b59ea92de99746904e"}
E17_REPLAY = {7: (0.59, 0.8469707779586315), 17: (0.56, 0.8432101774960756)}
E18_REPLAY = {7: (0.56, 0.8543964400887489), 17: (0.56, 0.8462764229625463)}
E0004_SHA = "92412970b036e952477536427799ee6d360390f210662ab51da75ba55976215e"
COEFFICIENT = 0.25


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    import json
    return json.loads(Path(path).read_text())


def load_e0004():
    assert digest(E0004) == E0004_SHA
    spec = importlib.util.spec_from_file_location("e0004_runner", E0004)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def install_neighbor_residual(model):
    model.second.register_parameter("neighbor_residual", torch.nn.Parameter(torch.zeros((16, 32))))
    original = model.encode
    def encode_with_neighbor_residual(self, features, incoming, outgoing):
        z = original(features, incoming, outgoing)
        messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
        return z + F.linear(messages, self.second.neighbor_residual)
    model.encode = types.MethodType(encode_with_neighbor_residual, model)
    return model


def install_second_neighbor_residual(model):
    model.second.register_parameter("neighbor_residual_second", torch.nn.Parameter(torch.zeros((16, 32))))
    original = model.encode
    def encode_with_second_neighbor_residual(self, features, incoming, outgoing):
        z = original(features, incoming, outgoing)
        messages = torch.cat((incoming @ z, outgoing @ z), dim=-1)
        return z + F.linear(messages, self.second.neighbor_residual_second)
    model.encode = types.MethodType(encode_with_second_neighbor_residual, model)
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main-checkout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--archive-root", type=Path)
    parser.add_argument("--preflight-only", action="store_true")
    args = parser.parse_args()
    output = args.output.resolve(strict=True)
    archive_root = args.archive_root.resolve(strict=True) if args.archive_root else output.parents[1]
    e17_root = archive_root / "E0017/attempt-01"
    e18_root = archive_root / "E0018/attempt-01"
    e17_manifest_path = e17_root / "artifact-manifest.json"
    e18_manifest_path = e18_root / "artifact-manifest.json"
    assert hashlib.sha256(E0016.read_bytes()).hexdigest() == E0016_SHA
    assert digest(e17_manifest_path) == E0017_MANIFEST_SHA
    assert digest(e18_manifest_path) == E0018_MANIFEST_SHA
    e17_manifest, e18_manifest = read(e17_manifest_path), read(e18_manifest_path)
    assert e17_manifest["experiment_id"] == "E0017" and e18_manifest["experiment_id"] == "E0018"
    e17_files = {x["path"]: x for x in e17_manifest["artifacts"]}
    e18_files = {x["path"]: x for x in e18_manifest["artifacts"]}
    def verify(path, root, files):
        item = files[str(path.relative_to(root))]
        assert path.stat().st_size == item["size_bytes"] and digest(path) == item["sha256"]
        return item["sha256"]

    b0000 = archive_root / "B0000/attempt-01"
    archive_manifest = b0000 / "artifact-manifest.json"
    assert digest(archive_manifest) == "542ab36f524cd1fb6c9e522b903159f08bf0e2a17653dee626ea502f4cc7d036"
    e0004 = load_e0004()
    e0003 = e0004.load_e0003()
    e0002 = e0003.load_e0002()
    encode = e0003.encode
    assert (e0002.EPOCHS, e0002.BATCH, e0002.LEARNING_RATE, e0002.CLIP) == (60, 32, 0.001, 10)
    historical = args.main_checkout / "analysis/atom_tables/autoencoder"
    sys.path.insert(0, str(historical))
    from evaluate_decoding import metrics, pack, rollout
    from test_parent_scorer import NonlinearScorer, cache_likelihood, collate, link_nll, select_threshold
    from train import AtomAutoencoder, get_loader, initialize, prepare, verify_nll
    import QuantumGrav.models.autoregressive_decoder as decoder
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.use_deterministic_algorithms(True)
    baseline = e0003.load_baseline()
    assert baseline.SPLIT_SHA == "6086f256266f92282f5d50e0fd09082d5052a8f0f15f2cd5f88d84bac9e64cc5"
    assert digest(Path(decoder.__file__)) == baseline.DECODER_SHA
    assert (baseline.BOOTSTRAP_SEED, baseline.RESAMPLES) == (20261202, 10000)
    archive_results = b0000 / "results"
    cohort_sha = verify(archive_results / "cohort.json", b0000,
                        {x["path"]: x for x in read(archive_manifest)["artifacts"]})
    archived_provenance = read(archive_results / "manifest.json")
    historical_source = baseline.module_digests(args.main_checkout, Path("analysis"))
    assert historical_source == archived_provenance["historical_source_sha256"]
    pilot = AUDIT / "experiments/minkowski64-pilot"
    folds, cohort = baseline.read_pilot(pilot)
    assert cohort == read(archive_results / "cohort.json")
    prepared = {fold: prepare(cover) for fold, cover in folds.items()}
    train, dev = prepared["train"], prepared["validation"]
    assert len(train[0]) == 384 and len(dev[0]) == 64
    assert digest(HERE / "plan.md") == "7871fb87da5052b5e18091d7fc01a7a51b0fedec8174dda6291472e3ca68d9bc"
    baseline.write(output / "cohort.json", cohort)
    # The ordered training negative cache is restricted to training; development supplies selection only.
    ordered, omitted = e0003.omitted_pairs(*train[-2:])
    assert int(omitted.sum()) > 0
    dev_target = dev[-2]
    recipients = torch.arange(len(dev_target)); donors = recipients.roll(1)
    assert (donors != recipients).all() and len(donors.unique()) == len(recipients)
    altered = dev_target[donors]
    assert not torch.equal(dev_target, altered)

    settings = {
        "epochs": 60, "batch_size": 32, "learning_rate": 0.001, "gradient_clip_norm": 10,
        "optimizer": "fresh Adam", "trainable": ["first", "second", "second.neighbor_residual",
        "second.neighbor_residual_second", "query", "key", "mlp"],
        "omitted_negative_coefficient": 0.25,
        "candidate_architecture": "E0017 birth_gap_scorer with both residual passes; no auxiliary head",
        "checkpoint_rule": "earliest minimum original eligible development NLL including epoch 0",
        "threshold_rule": "highest development mean F1, lowest exact tie, grid .01 to .99",
        "device": "cpu", "threads": 1, "interop_threads": 1, "deterministic": True,
        "code_shape_per_graph": [64, 16], "code_dtype": "float32",
    }
    provenance = {
        "experiment": "E0019", "plan_commit": "f4c0f00674b104d65be7fc009be1d5046d84442a",
        "plan_sha256": digest(HERE / "plan.md"), "E0016_harness_sha256": E0016_SHA,
        "E0017_manifest_sha256": E0017_MANIFEST_SHA, "E0018_manifest_sha256": E0018_MANIFEST_SHA,
        "python": sys.version, "python_executable": sys.executable, "platform": platform.platform(),
        "packages": {name: importlib.metadata.version(name) for name in
                     ("torch", "torch-geometric", "numpy", "PyYAML", "zarr", "jsonschema")},
        "B0000_manifest_sha256": digest(archive_manifest), "B0000_cohort_sha256": cohort_sha,
        "split_sha256": baseline.SPLIT_SHA, "historical_source_sha256": historical_source,
        "audit_decoder_sha256": digest(Path(decoder.__file__)), "settings": settings,
        "inputs": {},
        "information_boundary": {"fit": "384 original train only", "selection_and_scores": "64 original development only",
        "test_or_confirmation": False, "free_rollout": "fixed code, announced N, fixed weights, generated prefix"},
        "experiment_source_sha256": {name: digest(HERE / name) for name in
                                      ("plan.md", "run_experiment.py", "run_attempt.sh", "seal.py")},
    }
    baseline.write(output / "provenance.json", provenance)

    contrasts = {
        "candidate_minus_E0017": (("candidate", "matched"), ("E0017", "matched")),
        "candidate_minus_E0018_control": (("candidate", "matched"), ("E0018_control", "matched")),
        "E0018_control_minus_E0017": (("E0018_control", "matched"), ("E0017", "matched")),
        "candidate_matched_minus_shuffled": (("candidate", "matched"), ("candidate", "shuffled")),
    }
    differences = {name: [] for name in contrasts}
    summary = {"experiment_id": "E0019", "seeds": {}}
    start_clock = time.perf_counter()
    candidate_type = e0004.birth_gap_scorer(NonlinearScorer)
    e17_provenance = read(e17_root / "provenance.json")
    e18_provenance = read(e18_root / "provenance.json")
    bfiles = {x["path"]: x for x in read(archive_manifest)["artifacts"]}
    def verify_b(path): return verify(path, b0000, bfiles)

    for seed in (7, 17):
        seed_dir = output / str(seed); seed_dir.mkdir(exist_ok=True)
        e17_path = e17_root / f"{seed}/candidate/checkpoint.pt"
        start_path = e18_root / f"{seed}/control/checkpoint.pt"
        assert verify(e17_path, e17_root, e17_files) == E0017_REFERENCE[seed]
        assert verify(start_path, e18_root, e18_files) == E0018_START[seed]
        config = archive_results / str(seed) / "decoder.yaml"
        config_sha = verify_b(config)
        reference17 = e17_provenance["inputs"][str(seed)]
        reference18 = e18_provenance["inputs"][str(seed)]
        frozen_reference = Path(reference17["frozen_reference"])
        assert verify_b(frozen_reference) == reference17["frozen_reference_sha256"]
        assert reference17["decoder_yaml_sha256"] == config_sha == reference18["decoder_yaml_sha256"]
        parsed = yaml.load(config.read_text(), Loader=get_loader())["decoder"]
        assert parsed["parent_birth_position"] and parsed["parent_step_context"]
        torch.manual_seed(seed)
        base, latent, _ = initialize(parsed, seed, baseline.ATOMS)
        def create_model():
            model = candidate_type(AtomAutoencoder(base, latent, 48, birth_only=False))
            return install_second_neighbor_residual(install_neighbor_residual(model))
        model17, model18, candidate = create_model(), create_model(), create_model()
        ck17 = torch.load(e17_path, weights_only=True, map_location="cpu")
        ck18 = torch.load(start_path, weights_only=True, map_location="cpu")
        state17, start_state = ck17["model"], ck18["model"]
        model17.load_state_dict(state17, strict=True)
        model18.load_state_dict(start_state, strict=True)
        candidate.load_state_dict({k: v.detach().clone() for k, v in start_state.items()}, strict=True)
        source_state = {k: v.detach().clone() for k, v in candidate.state_dict().items()}
        assert set(source_state) == set(start_state) and all(torch.equal(source_state[k], start_state[k]) for k in start_state)
        frozen_state = torch.load(frozen_reference, weights_only=True, map_location="cpu")["model"]
        for name, value in state17.items():
            if not name.startswith(e0002.HEAD + e0002.ENCODER): assert torch.equal(value, frozen_state[name]), name
        for name, value in start_state.items():
            if not name.startswith(e0002.HEAD + e0002.ENCODER): assert torch.equal(value, frozen_state[name]), name
        model17.eval().requires_grad_(False); model18.eval(); candidate.eval()
        codes17 = {fold: encode(model17, data) for fold, data in prepared.items()}
        cache = {fold: cache_likelihood(model17, data, codes17[fold], 32) for fold, data in prepared.items()}
        all_cache = cache_likelihood(model17, (*train[:-1], ordered), codes17["train"], 32)
        omitted_cache = []
        for graph, row in enumerate(all_cache):
            codes, parents, children, logits, targets = row
            keep = omitted[graph, parents, children]
            assert keep.sum() == omitted[graph].sum() and not targets[keep].any()
            omitted_cache.append((codes, parents[keep], children[keep], logits[keep], targets[keep]))
        validation_batch = collate(cache["validation"], list(range(64)))

        def train_batch(current, indices, _joint):
            codes = current.encode(*(part[indices] for part in train[:3]))
            assert codes.shape == (len(indices), 64, 16) and codes.dtype == torch.float32 and codes.requires_grad
            ids = indices.tolist()
            loss = link_nll(current, (codes, *collate(cache["train"], ids)[1:]))
            negatives = collate(omitted_cache, ids)
            assert not negatives[-1].any()
            return loss + COEFFICIENT * link_nll(current, (codes, *negatives[1:]))

        def validation_loss(current, _joint):
            codes = encode(current, dev)
            return link_nll(current, (codes, *validation_batch[1:]))

        @torch.no_grad()
        def verify_cached(current):
            errors = {}; vectors = {}
            for name, data, mask, entries in (("train_eligible", train, train[-1], cache["train"]),
                                               ("dev_eligible", dev, dev[-1], cache["validation"]),
                                               ("train_all_pairs", (*train[:-1], ordered), ordered, all_cache),
                                               ("train_omitted_negatives", (*train[:-1], omitted), omitted, omitted_cache)):
                batches = torch.arange(len(data[0])).split(32) if data is train or name.startswith("train") else (torch.arange(64),)
                losses=[]; maxerr=0.0
                for ids in batches:
                    codes = encode(current, tuple(v[ids] for v in data))
                    cached = collate(entries, ids.tolist())
                    got = link_nll(current, (codes, *cached[1:]))
                    original = current.nll(current.residual(codes), data[-2][ids], mask[ids])
                    torch.testing.assert_close(got, original)
                    maxerr=max(maxerr,(got-original).abs().max().item()); losses.append(got)
                errors[name]=maxerr; vectors[name]=torch.cat(losses)
            return errors, vectors

        with torch.no_grad():
            orig_vector = model18.nll(model18.residual(encode(model18, dev)), dev[-2], dev[-1])
            callback = validation_loss(model18, True)
            torch.testing.assert_close(callback, orig_vector, rtol=1.3e-6, atol=1e-5)
            torch.testing.assert_close(callback.mean(), torch.tensor(ck18["validation_nll"]), rtol=1.3e-6, atol=1e-5)
            before = {k: v.detach().clone() for k,v in candidate.state_dict().items()}
            stale_codes = encode(candidate, dev).detach().clone()
            stale_nll = link_nll(candidate, (stale_codes, *validation_batch[1:]))
            candidate.first.weight[0,0].add_(0.01)
            current_codes = encode(candidate, dev)
            perturbed = validation_loss(candidate, True)
            assert not torch.equal(current_codes, stale_codes) and not torch.equal(perturbed, stale_nll)
            candidate.load_state_dict(before, strict=True)
            assert all(torch.equal(candidate.state_dict()[k],v) for k,v in before.items())
            epoch0_callback = validation_loss(candidate, True)
            torch.testing.assert_close(epoch0_callback, model18.nll(model18.residual(encode(model18,dev)),dev[-2],dev[-1]), rtol=1.3e-6, atol=1e-5)
            preflight = {"epoch_zero_callback_shape": list(epoch0_callback.shape),
                         "epoch_zero_original_vector_max_abs": (epoch0_callback-model18.nll(model18.residual(encode(model18,dev)),dev[-2],dev[-1])).abs().max().item(),
                         "epoch_zero_callback_mean": epoch0_callback.mean().item(),
                         "saved_checkpoint_scalar": ck18["validation_nll"],
                         "epoch_zero_mean_abs_error": abs(epoch0_callback.mean().item()-ck18["validation_nll"]),
                         "perturbed_encoder_codes_differ_from_stale": True,
                         "perturbed_callback_differs_from_stale": True,
                         "exact_full_source_state_clone": True,
                         "reference_threshold_replays": {}}
            for arm, ref_model, replay in (("E0017", model17, E17_REPLAY[seed]),
                                           ("E0018_control", model18, E18_REPLAY[seed])):
                codes=encode(ref_model,dev); residual=ref_model.residual(codes)
                pred=rollout(ref_model,residual,replay[0]); f1=pack(metrics(pred.unsqueeze(1),dev_target))["f1"]
                assert abs(f1-replay[1]) <= 1e-6
                preflight["reference_threshold_replays"][arm] = {"threshold": replay[0],"f1":f1}
            baseline.write(seed_dir/"validation-preflight.json",preflight)
            torch.save({"model":source_state,"epoch":ck18["epoch"],"validation_nll":ck18["validation_nll"]}, seed_dir/"source_snapshot.pt")
        if args.preflight_only:
            print(f"Seed {seed} epoch-zero and stale/current diagnostics passed",flush=True)
            continue

        start_state = {k:v.detach().clone() for k,v in candidate.state_dict().items()}
        fit_dir=seed_dir/"candidate"; fit_dir.mkdir(exist_ok=True)
        result, trace = e0002.fit(candidate,"joint",seed,train_batch,validation_loss,fit_dir,start_state)
        assert result["optimizer_steps"] == 720
        trace_record={"optimizer_steps":len(trace),"batches":trace,
                      "parameter_gradient_max":result["encoder_gradient_max"],
                      "parameter_final_change_max":result["encoder_final_change_max"],
                      "parameter_selected_change_max":result["encoder_selected_change_max"]}
        baseline.write(fit_dir/"actual_update_trace.json",trace_record)
        ref_trace_path=e18_root/f"{seed}/control/actual_update_trace.json"
        verify(ref_trace_path,e18_root,e18_files)
        ref_trace=read(ref_trace_path)["batches"]
        assert trace == ref_trace
        baseline.write(seed_dir/"executed_update_order.json",{"candidate":trace,"matches_E0018_control":True})
        baseline.write(seed_dir/"fit_evidence_before_scoring.json",{
            "fit_result":result,"fit_trace_sha256":digest(fit_dir/"actual_update_trace.json"),
            "checkpoint_sha256":digest(fit_dir/"checkpoint.pt"),"optimizer_steps":720,
            "scoring_started_after_trace_timing_checkpoint_persisted":True})

        result_refs={"E0017":{"epoch":ck17["epoch"],"fit_seconds":0.0,"optimizer_steps":0,
                             "validation_nll":ck17["validation_nll"],"checkpoint":str(e17_path),"checkpoint_sha256":digest(e17_path)},
                     "E0018_control":{"epoch":ck18["epoch"],"fit_seconds":0.0,"optimizer_steps":0,
                                      "validation_nll":ck18["validation_nll"],"checkpoint":str(start_path),"checkpoint_sha256":digest(start_path)},
                     "candidate":result}
        models={"E0017":model17,"E0018_control":model18,"candidate":candidate}
        locked={"E0017":E17_REPLAY[seed],"E0018_control":E18_REPLAY[seed]}
        rows=[{"sample_id":r["sample_id"],"donor_id":cohort["validation"][donors[i]]["sample_id"]} for i,r in enumerate(cohort["validation"])]
        seed_summary={"arms":{},"checks":{"source_full_clone_exact":True,"two_residual_model":True,
            "update_order_matches_E0018_standard_control":True,"development_vector_callback_checked":True,
            "perturbation_detects_stale_codes":True,"original_train_and_dev_only":True}}
        for arm,current in models.items():
            current.eval().requires_grad_(False)
            check,nlls=verify_cached(current)
            verify_nll(current,train); verify_nll(current,dev)
            codes=encode(current,dev)
            assert codes.shape == (64,64,16) and codes.dtype == torch.float32
            directory=seed_dir/arm; directory.mkdir(exist_ok=True)
            if arm in locked:
                threshold,locked_f1=locked[arm]
                selected={"threshold":threshold,"validation_free_f1":locked_f1}
            else:
                selected=select_threshold(current,codes,dev_target,directory)
                selected_state=torch.load(fit_dir/"checkpoint.pt",weights_only=True,map_location="cpu")
                cb=validation_loss(current,True)
                ref=current.nll(current.residual(codes),dev[-2],dev[-1])
                torch.testing.assert_close(cb,ref,rtol=1.3e-6,atol=1e-5)
                torch.testing.assert_close(cb.mean(),torch.tensor(selected_state["validation_nll"]),rtol=1.3e-6,atol=1e-5)
                baseline.write(seed_dir/"candidate-selected-validation-callback.json",{
                    "callback_shape":list(cb.shape),"vector_max_abs_error":(cb-ref).abs().max().item(),
                    "checkpoint_mean_nll":selected_state["validation_nll"],"callback_mean_nll":cb.mean().item(),
                    "rtol":1.3e-6,"atol":1e-5})
                assert abs(nlls["dev_eligible"].mean().item()-selected_state["validation_nll"]) <= 1e-5
                reloaded=create_model().eval().requires_grad_(False)
                reloaded.load_state_dict(selected_state["model"],strict=True)
                reloaded_codes=encode(reloaded,dev)
                assert torch.equal(reloaded_codes,codes)
            threshold=selected["threshold"]
            arm_result={**result_refs[arm],**selected,"cached_vs_original_nll_max_abs":check,
                        "historical_sequential_nll_verified":True,"conditions":{}}
            for condition,condition_codes in (("matched",codes),("shuffled",codes[donors])):
                residual=current.residual(condition_codes)
                pred=rollout(current,residual,threshold)
                if arm == "candidate":
                    reloaded_input=reloaded_codes if condition == "matched" else reloaded_codes[donors]
                    assert torch.equal(pred,rollout(reloaded,reloaded.residual(reloaded_input),threshold))
                rescored=metrics(pred.unsqueeze(1),dev_target)
                rescored_altered=metrics(pred.unsqueeze(1),altered)
                assert not torch.equal(rescored["f1"],rescored_altered["f1"])
                valid=baseline.valid_cover(pred); assert valid.all()
                nll=current.nll(residual,*dev[-2:])
                if condition=="matched":
                    torch.testing.assert_close(nll,nlls["dev_eligible"])
                    assert abs(pack(rescored)["f1"]-selected["validation_free_f1"]) <= 1e-6
                torch.save(pred,directory/f"{condition}_cover.pt")
                arm_result["conditions"][condition]={**pack(rescored),"mean_teacher_forced_link_nll":nll.double().mean().item(),
                    "valid_ordered_covers":int(valid.sum()),"target_perturbation_predictions_exact":True}
                for i,row in enumerate(rows):
                    row.setdefault(arm,{})[condition]={**{k:v[i,0].item() for k,v in rescored.items()},
                        "teacher_forced_link_nll":nll[i].item(),"valid_ordered_cover":valid[i].item()}
            def infer(): return rollout(current,current.residual(encode(current,dev)),threshold)
            infer(); timings=[]
            for _ in range(5):
                tick=time.perf_counter(); infer(); timings.append(time.perf_counter()-tick)
            arm_result["warmed_inference_seconds"]=timings
            arm_result["median_warmed_inference_seconds"]=median(timings)
            seed_summary["arms"][arm]=arm_result
            print(f"Seed {seed} {arm} cutoff {threshold:.2f} matched F1 {arm_result['conditions']['matched']['f1']:.10f}",flush=True)
        for name,((a,ac),(b,bc)) in contrasts.items():
            differences[name].append([row[a][ac]["f1"]-row[b][bc]["f1"] for row in rows])
        baseline.write(seed_dir/"per_graph.json",rows)
        summary["seeds"][str(seed)]=seed_summary
        baseline.write(output/"summary.json",summary)
    if args.preflight_only: return
    summary["paired"]={name:baseline.bootstrap(values) for name,values in differences.items()}
    primary=summary["paired"]["candidate_minus_E0017"]
    summary["qualifies"]=(primary["mean_delta"]>=0.005 and min(primary["seed_deltas"].values())>0 and primary["interval_95"][0]>0)
    summary["evaluation_and_fitting_seconds"]=time.perf_counter()-start_clock
    baseline.write(output/"summary.json",summary)


if __name__ == "__main__":
    main()
