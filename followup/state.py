"""Offline inputs, setup checks and the identity of a new follow-up run."""

import tomllib
from pathlib import Path

from contract_experiment import CONDITIONS
from contract_experiment.runtime import load_tokenizer, render, token_count
from contract_experiment.settings import ROOT, code_hashes, environment, load_config, validate_models
from contract_experiment.storage import digest, file_hash, read_json, write_csv, write_json
from memory_support.attention import policy_spec
from scripts.restore_contexts import EXCLUSIONS, NATURAL, RESTORED, RESULTS
from .protocol import BUDGET_ARMS, choose_documents, q8_assignment, ranking_messages

RUNS = ROOT / "runs"
CHECKS = RUNS / "paired_checks"
DEV = ROOT / "prepared/dev.json"
TEST = RESTORED / "dataset.json"
LOCK = ROOT / "model_lock.json"
REVISIONS = {"compressor": "a09a35458c702b33eeacc393d103063234e8bc28",
             "judge": "b968826d9c46dd6066d109eabc6255188de91218"}


def records(paths):
    if not paths:
        return {}
    hashes = {item["path"]: item["sha256"] for item in read_json(RESULTS / "manifest.json")["files"]}
    selected = {}
    for path in paths:
        name = path.relative_to(RESULTS.parent).as_posix()
        if file_hash(path) != hashes[name]:
            raise ValueError(f"Published input changed: {name}")
        selected[name] = hashes[name]
    return selected


def settings():
    config = load_config(ROOT / "config.toml")
    lock = read_json(LOCK)
    validate_models(lock, config)
    if {k: v["revision"] for k, v in lock["models"].items()} != REVISIONS:
        raise ValueError("Use the same pinned Qwen revisions as Main.")
    if not config["runtime"]["local_files_only"] or config["runtime"]["attention"] != "sdpa":
        raise ValueError("Follow-up uses the offline SDPA memory policy.")
    return config, lock


def budget_policy(config, percent=None, tolerance=None):
    with (ROOT / "followup.toml").open("rb") as handle:
        policy = tomllib.load(handle)
    fixed = {"budget_strategy": "paired_min", "selection_order": "importance",
             "output_order": "original", "preserve_whole_units": True,
             "allow_regeneration": False, "seed": config["seed"]}
    rates = {"budget_ratio", "length_tolerance", "max_failure_rate", "min_match_rate"}
    if set(policy) != set(fixed) | rates | {"normalize_unit_ids"}:
        raise ValueError("Check the fields in followup.toml.")
    for key, value in fixed.items():
        if type(policy[key]) is not type(value) or policy[key] != value:
            raise ValueError(f"{key} must be {value} for this protocol.")
    if type(policy["normalize_unit_ids"]) is not bool:
        raise ValueError("normalize_unit_ids must be true or false.")
    if percent is not None:
        policy["budget_ratio"] = percent / 100
    if tolerance is not None:
        policy["length_tolerance"] = tolerance / 100
    for name in rates:
        x = policy[name]
        if type(x) not in (int, float) or not 0 <= x <= 1:
            raise ValueError(f"Expected a fraction for {name}.")
    for name in ("budget_ratio", "length_tolerance"):
        value = policy[name]
        if value != round(value, 2) or value >= 1 or (name == "budget_ratio" and value <= 0):
            raise ValueError(f"{name} must be expressed in whole percentage points below 100%.")
    return policy


def dataset(dev):
    if dev and not DEV.exists():
        prepared = read_json(ROOT / "prepared/dataset.json")
        docs = [d for d in prepared["documents"] if d["split"] == "dev"]
        candidate = {"hypotheses": prepared["hypotheses"], "documents": sorted(docs, key=lambda d: d["id"])}
        if len(docs) != 61 or len(candidate["hypotheses"]) != 17:
            raise ValueError("Expected the full official Dev split.")
        write_json(DEV, candidate)
    if not dev:
        if not TEST.is_file():
            raise FileNotFoundError("Restore the reviewed Test input with python scripts/restore_contexts.py")
        if file_hash(TEST) != read_json(EXCLUSIONS)["prepared_test_sha256"]:
            raise ValueError("Restored Test input changed. Check data/exclusions.json.")
    data = read_json(DEV if dev else TEST)
    keys = {d["key"] for d in data["documents"]}
    split = "dev" if dev else "test"
    if (len(data["hypotheses"]) != 17 or len(keys) != len(data["documents"])
            or len(keys) != (61 if dev else 119) or any(d["split"] != split for d in data["documents"])):
        raise ValueError(f"Unexpected {split} split.")
    for doc in data["documents"]:
        if set(doc["annotations"]) != set(data["hypotheses"]) or not doc["units"]:
            raise ValueError(doc["key"])
        if any(u["text"] != doc["text"][u["start"]:u["end"]] for u in doc["units"]):
            raise ValueError(f"Source offsets changed: {doc['key']}")
    return data


def cache_check(lock):
    """Read only the index and the safetensors headers, never instantiate the weights."""
    from huggingface_hub import try_to_load_from_cache
    from safetensors import safe_open

    summary = {}
    for role, model in lock["models"].items():
        def cached(name):
            path = try_to_load_from_cache(model["repo_id"], name, revision=model["revision"])
            if not isinstance(path, str) or not Path(path).is_file():
                raise FileNotFoundError(f"Missing {role} cache file: {name}")
            return path

        cached("config.json")
        index = read_json(cached("model.safetensors.index.json"))["weight_map"]
        files = set(index.values())
        for name in files:
            with safe_open(cached(name), framework="numpy") as handle:
                if set(handle.keys()) != {k for k, v in index.items() if v == name}:
                    raise ValueError(f"Inconsistent shard: {name}")
        summary[role] = {"revision": model["revision"], "shards": len(files), "tensors": len(index)}
    return summary


def check():
    import torch
    from bitsandbytes.cextension import lib

    config, lock = settings()
    if not (torch.cuda.is_available() and torch.cuda.is_bf16_supported() and lib.compiled_with_cuda):
        raise RuntimeError("Check the local CUDA, BF16 and bitsandbytes installation.")
    info = environment()
    reference = ROOT / "prepared/reference_environment.json"
    if reference.exists():
        ref = read_json(reference)
        info["differences_from_main"] = [k for k in ref if ref[k] != info.get(k)]
        if ref["packages"] != info["packages"]:
            raise ValueError("The eight pinned package versions differ from Main.")
    info.update(gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda, models=cache_check(lock),
                budget_policy=budget_policy(config),
                model_inference=False, policy=policy_spec()["id"])
    print(f"CUDA {info['cuda']} / {info['gpu']} / BF16 + NF4 backend / {info['policy']}")
    judge = load_tokenizer(config, lock, "judge")
    compressor = load_tokenizer(config, lock, "compressor")
    dev, test = dataset(True), dataset(False)
    if list(dev["hypotheses"].items()) != list(test["hypotheses"].items()):
        raise ValueError("Dev/Test hypotheses differ.")
    keys = [d["key"] for d in test["documents"]]
    if q8_assignment(keys, test["hypotheses"], 42) != read_json(RESULTS / "analysis1/assignment.json"):
        raise ValueError("Cannot reproduce the seed-42 assignment.")
    lengths = []
    for data in (dev, test):
        for doc in data["documents"]:
            # Q17 priority is the longest template. Rank instructions never mention a budget.
            prompt = ranking_messages("q17__extractive_priority", doc["units"], data["hypotheses"])
            size = token_count(judge, doc["text"])
            prompt_size = token_count(compressor, render(compressor, prompt))
            if prompt_size + config["generation"]["compressor_max_new_tokens"] > config["runtime"]["context_limit"]:
                raise ValueError(f"Too long for the configured context: {doc['key']}")
            lengths.append({"document": doc["key"], "original_tokens": size, "units": len(doc["units"]),
                            "q17_priority_input": prompt_size, "budget_30": size * 30 // 100,
                            "budget_20": size * 20 // 100})
    info.update(dev=61, test=119, max_compressor_input=max(r["q17_priority_input"] for r in lengths),
                longest_document=max(lengths, key=lambda r: r["original_tokens"]),
                seed_42_assignment_reproduced=True)
    write_csv(CHECKS / "input_lengths.csv", lengths, list(lengths[0]))
    write_json(CHECKS / "check.json", info)
    print(f"Dev 61 / Test 119 / max Q17 input {info['max_compressor_input']} tokens. No generation.")
    print(CHECKS)


def code_identity():
    files = [ROOT / "run_followup.py", ROOT / "scripts/restore_contexts.py", EXCLUSIONS]
    for subdir in ("followup", "question_support", "question_subset"):
        files.extend(sorted((ROOT / subdir).glob("*.py")))
    return {**code_hashes(), **policy_spec()["sources"],
            **{p.relative_to(ROOT).as_posix(): file_hash(p) for p in files}}


def plan(args):
    dev, q8 = args.command == "dev", args.command == "q8"
    config, lock = settings()
    data = dataset(dev)
    count = 119 if q8 else args.documents
    policy = None if q8 else budget_policy(config, args.percent, args.tolerance)
    percent = None if q8 else round(100 * policy["budget_ratio"])
    tolerance = None if q8 else round(100 * policy["length_tolerance"])
    sizes = {}
    if dev and count != len(data["documents"]):
        tokenizer = load_tokenizer(config, lock, "judge")
        sizes = {doc["key"]: token_count(tokenizer, doc["text"]) for doc in data["documents"]}
    docs = choose_documents(data["documents"], sizes, count, dev)
    keys = [d["key"] for d in docs]
    assignment = None
    if q8:
        assignment = q8_assignment(keys, data["hypotheses"], args.seed)
        arms = CONDITIONS[1:2] if args.naive_only else CONDITIONS[1:]
        name = f"q8_seed{args.seed}" + ("_naive" if args.naive_only else "")
    else:
        arms = BUDGET_ARMS
        name = f"paired_{args.command}_{percent}pct_{count}docs_tol{tolerance}"
    refs = [RESULTS / NATURAL[a] / "predictions.jsonl" for a in ("q0", "q17")] if q8 else []
    conditions = list(arms) if q8 or dev else ["original", *arms]
    frozen = {
        "mode": args.command, "document_keys": keys, "conditions": conditions,
        "compression_arms": list(arms), "policy": policy,
        "compressions": count * len(arms), "judgments": 0 if dev else count * len(conditions) * 17,
        "budget_percent": percent, "tolerance_percent_of_budget": tolerance,
        "assignment_digest": digest(assignment), "config": config, "models": lock,
        "data_sha256": file_hash(DEV if dev else TEST), "references": records(refs),
        "environment": environment(), "memory": policy_spec(), "code": code_identity(),
    }
    if not q8:
        frozen["prompts"] = {arm: ranking_messages(arm, [{"id": 1, "text": "{source unit}"}],
                                                    data["hypotheses"]) for arm in arms}
        frozen["original_source"] = "fresh" if not dev else "not_evaluated"
    return RUNS / name, frozen, {"documents": docs, "hypotheses": data["hypotheses"]}, assignment


def freeze(run, frozen, assignment):
    path = run / "manifest.json"
    if path.exists():
        before = read_json(path)
        changed = [k for k in set(before) | set(frozen) if before.get(k) != frozen.get(k)]
        if changed:
            raise ValueError(f"Cannot mix runs. Changed: {sorted(changed)}. Keep the original folder.")
        if assignment is not None and assignment != read_json(run / "assignment.json"):
            raise ValueError("Assignment was modified.")
    else:
        if any((run / name).exists() for name in ("contexts.jsonl", "predictions.jsonl", "selections.jsonl")):
            raise ValueError("Unidentified prior output in run folder.")
        if assignment is not None:
            write_json(run / "assignment.json", assignment)
        write_json(path, frozen)
