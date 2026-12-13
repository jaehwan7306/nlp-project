"""Local CLI. Each GPU stage runs separately and can resume its journal."""

import argparse
import subprocess
import sys
import time
import traceback
from pathlib import Path

from contract_experiment import LABELS
from contract_experiment.experiment import failed_prediction, model_details
from contract_experiment.prompts import judge_messages, parse_label
from contract_experiment.runtime import LocalModel, load_tokenizer, token_count
from contract_experiment.storage import (
    append_jsonl, digest, file_hash, read_json, read_jsonl, run_lock, unique_index, write_json,
)
from memory_support.attention import memory_model
from .analysis import KEY, budget_results, lengths, q8_effects, resource, save
from .protocol import (
    EXTRACTIVE, make_subset_context, measure_selection, messages, original_context, pack_pair,
)
from .state import check, freeze, plan


def journal(run, name, fields, expected, repair):
    path = run / f"{name}.jsonl"
    stamp = run / f"{name}.complete.json"
    if stamp.exists() and read_json(stamp)["sha256"] != file_hash(path):
        raise ValueError(f"Completed {name} changed on disk.")
    rows = unique_index(read_jsonl(path, repair=repair), fields)
    if not rows.keys() <= expected:
        raise ValueError(f"Unknown keys in {path.name}.")
    if stamp.exists() and expected != rows.keys():
        raise ValueError(f"Incomplete sealed {path.name}.")
    return rows


def seal(run, name, rows, expected):
    if rows.keys() != expected:
        raise ValueError(f"Incomplete {name} ({len(rows)}/{len(expected)}). Resume that step first.")
    stamp = run / f"{name}.complete.json"
    if not stamp.exists():
        write_json(stamp, {"rows": len(rows), "sha256": file_hash(run / f"{name}.jsonl")})


def append_context(run, contexts, row):
    key = (row["document"], row["condition"])
    if key in contexts:
        # A crash may leave only the first member of a newly packed pair on disk.
        if any(contexts[key][k] != row[k] for k in (
                "text", "ranked_ids", "selected_ids", "candidate_tokens", "context_tokens",
                "pair_target_tokens", "budget_tokens", "source_ranges", "status")):
            raise ValueError(f"Paired context changed while resuming: {key}")
        return
    append_jsonl(run / "contexts.jsonl", row)
    contexts[key] = row


def prepare_originals(run, spec, data, contexts):
    missing = [doc for doc in data["documents"] if (doc["key"], "original") not in contexts]
    if not missing:
        return
    counter = load_tokenizer(spec["config"], spec["models"], "judge")
    for doc in missing:
        n = token_count(counter, doc["text"])
        if n <= 0:
            raise ValueError(f"Empty document: {doc['key']}")
        append_context(run, contexts, original_context(doc, n))


def compress(run, spec, data, assignment, contexts):
    paired = assignment is None
    arms = spec["compression_arms"]
    expected = {(d["key"], a) for d in data["documents"] for a in arms}
    selections = journal(run, "selections", KEY[:2], expected, True) if paired else contexts
    if paired and not (contexts.keys() & expected) <= selections.keys():
        raise ValueError("Missing raw selections for previously packed contexts.")
    if expected <= contexts.keys():
        if paired:
            seal(run, "selections", selections, expected)
        return
    config, lock = spec["config"], spec["models"]
    counter = load_tokenizer(config, lock, "judge")
    model = None
    try:
        for doc in data["documents"]:
            key = doc["key"]
            n = token_count(counter, doc["text"])
            for arm in arms:
                if (key, arm) in selections:
                    continue
                if model is None:
                    cls = memory_model(LocalModel, spec["memory"], stamp_runtime=True)
                    model = cls(config, lock, "compressor")
                    model_details(run, model)
                print(f"[compress {len(selections)+1}/{spec['compressions']}] {key} {arm}", flush=True)
                start = time.perf_counter()
                generated = model.generate(messages(arm, doc, data["hypotheses"], assignment))
                if not paired:
                    row = make_subset_context(arm, doc, generated["text"], counter, n)
                    row.update(generation=generated, compression_seconds=time.perf_counter() - start)
                    append_context(run, contexts, row)
                    print(f"  {row['status']} tokens={row['context_tokens']} error={row['error']}", flush=True)
                    continue
                row = measure_selection(doc, arm, generated["text"], counter, spec["policy"]["normalize_unit_ids"])
                row.update(generation=generated, selection_seconds=time.perf_counter() - start)
                # Flush each model response before generating the next one, even on failure.
                append_jsonl(run / "selections.jsonl", row)
                selections[key, arm] = row
                print(f"  {row['status']} candidates={len(row['ranked_ids'])} "
                      f"tokens={row['candidate_tokens']} normalized={row['normalized_count']} "
                      f"error={row['error']}", flush=True)
            if not paired:
                continue
            for method in EXTRACTIVE:
                if all((key, q + "__" + method) in contexts for q in ("q0", "q17")):
                    continue
                left, right = pack_pair(doc, method, selections, counter, n, spec["budget_percent"])
                for row in (left, right):
                    append_context(run, contexts, row)
                print(f"  [pair] {key} {method} cap={left['cap_tokens']} target={left['pair_target_tokens']} "
                      f"Q0={left['context_tokens']} Q17={right['context_tokens']} "
                      f"reason={left['unavailable_reason']}", flush=True)
        if paired:
            seal(run, "selections", selections, expected)
    finally:
        if model is not None:
            model.close()


def judge(run, spec, data, contexts, predictions, original_only=False):
    model = None
    try:
        for arm in (["original"] if original_only else spec["conditions"]):
            for doc in data["documents"]:
                ctx = contexts[doc["key"], arm]
                for hid, hypothesis in data["hypotheses"].items():
                    key = (doc["key"], arm, hid)
                    if key in predictions:
                        continue
                    print(f"[judge {len(predictions)+1}/{spec['judgments']}] {' '.join(key)}", flush=True)
                    if ctx["status"] != "ok":
                        row = failed_prediction(doc, arm, hid)
                    else:
                        if model is None:
                            cls = memory_model(LocalModel, spec["memory"], stamp_runtime=True)
                            model = cls(spec["config"], spec["models"], "judge")
                            model_details(run, model)
                        start = time.perf_counter()
                        generated = model.generate(judge_messages(ctx["text"], hypothesis))
                        label = parse_label(generated["text"])
                        row = {"document": doc["key"], "condition": arm, "hypothesis": hid,
                               "gold": doc["annotations"][hid]["choice"], "prediction": label,
                               "status": "ok" if label else "parse_failed", "generation": generated,
                               "judgment_seconds": time.perf_counter() - start}
                    append_jsonl(run / "predictions.jsonl", row)
                    predictions[key] = row
    finally:
        if model is not None:
            model.close()


def validate(spec, data, contexts, predictions):
    docs = {doc["key"]: doc for doc in data["documents"]}
    for (doc, arm, hid), r in predictions.items():
        failed = contexts[doc, arm]["status"] == "compression_failed"
        invalid = r["prediction"] is None
        status = "compression_failed" if failed else "parse_failed" if invalid else "ok"
        if (r["status"] != status or (failed and not invalid)
                or (not invalid and r["prediction"] not in LABELS)
                or r["gold"] != docs[doc]["annotations"][hid]["choice"]):
            raise ValueError(f"Inconsistent result: {doc} {arm} {hid}")
    if len(predictions) != spec["judgments"]:
        raise ValueError("Incomplete judgments.")


def stage(args):
    run, spec, data, assignment = plan(args)
    arms, keys = spec["conditions"], spec["document_keys"]
    print(f"{run}\n{len(keys)} documents / {spec['compressions']} compressions / "
          f"{spec['judgments']} judgment records", flush=True)
    if spec["policy"]:
        print(f"Paired Q0/Q17 / cap {spec['budget_percent']}% / tolerance "
              f"{spec['tolerance_percent_of_budget']}% of paired target / Original: {spec['original_source']}")
    if args.step == "plan":
        print(f"Plan only. First document: {keys[0]}. Last: {keys[-1]}.")
        return
    run.mkdir(parents=True, exist_ok=True)
    with run_lock(run):
        freeze(run, spec, assignment)
        ckeys = {(d, a) for d in keys for a in arms}
        pkeys = {(d, a, h) for d, a in ckeys for h in data["hypotheses"]}
        contexts = journal(run, "contexts", KEY[:2], ckeys, args.step in ("compress", "original"))
        if "original" in arms and args.step in ("compress", "original"):
            prepare_originals(run, spec, data, contexts)
        if args.step == "original":
            predictions = journal(run, "predictions", KEY, pkeys, True)
            judge(run, spec, data, contexts, predictions, original_only=True)
            if any((d, "original", h) not in predictions for d in keys for h in data["hypotheses"]):
                raise ValueError("Incomplete new Original baseline.")
            print(f"Original complete. {len(keys) * 17} judgments from this run.")
            return
        if args.step == "compress":
            compress(run, spec, data, assignment, contexts)
        seal(run, "contexts", contexts, ckeys)
        if assignment is None and args.step != "compress":
            expected = {(d, a) for d in keys for a in spec["compression_arms"]}
            selections = journal(run, "selections", KEY[:2], expected, False)
            seal(run, "selections", selections, expected)
        out = run / "results"
        if args.step in ("compress", "diagnose"):
            if not assignment:
                lengths(out, contexts, spec, data)
            print(f"Compression complete. {out if not assignment else run}")
            return
        predictions = journal(run, "predictions", KEY, pkeys, args.step == "judge")
        if args.step == "judge":
            judge(run, spec, data, contexts, predictions)
        seal(run, "predictions", predictions, pkeys)
        validate(spec, data, contexts, predictions)
        if args.step == "analyze":
            if assignment:
                rows = list(predictions.values())
                q8_effects(out, rows, assignment, arms, spec["config"]["analysis"])
                save(out / "metrics.csv", [
                    resource(a, [contexts[d, a] for d in keys], [r for r in rows if r["condition"] == a])
                    for a in arms])
            else:
                pairs = lengths(out, contexts, spec)
                budget_results(out, spec, data, contexts, predictions, pairs)
            write_json(out / "analysis.json", {"identity": digest(spec), "bootstrap": spec["config"]["analysis"],
                       "conditions": arms, "judgments": len(predictions), "policy": spec["policy"],
                       "original_source": spec.get("original_source"), "documents": len(keys),
                       "cluster": "document", "ci": "paired percentile 95%", "units": "fractions, seconds, tokens",
                       "failed_predictions": "incorrect", "invalid_lengths": "excluded",
                       "gepr": "complete source span containment, valid contexts with annotated evidence only"})
            print(f"Results: {out}")


def parser():
    cli = argparse.ArgumentParser(description="Offline ContractNLI follow-up. Default GPU stages resume automatically.")
    cli.add_argument("--debug", action="store_true")
    commands = cli.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="inspect CUDA, cached shards, input sizes and Q8 assignment, no inference")
    existing = commands.add_parser("existing", help="summarize saved results and optionally prepare a blind review")
    group = existing.add_mutually_exclusive_group()
    group.add_argument("--generated", type=Path, help="private summary archive, validated against the index")
    group.add_argument("--runs", type=Path, help="private folder containing the three original runs")
    for name in ("dev", "test", "q8"):
        sub = commands.add_parser(name)
        options = ["plan", "compress"]
        if name != "q8":
            options.append("diagnose")
        if name == "test":
            options.append("original")
        if name != "dev":
            options += ["judge", "analyze", "all"]
        sub.add_argument("--step", choices=options, default="compress" if name == "dev" else "all")
        if name == "q8":
            sub.add_argument("--seed", type=int, required=True, help="assignment seed only, e.g. 43 or 44")
            sub.add_argument("--naive-only", action="store_true")
        else:
            sub.add_argument("--percent", type=int, help="override the common ceiling in followup.toml (1..99)")
            sub.add_argument("--tolerance", type=int, help="override tolerance in %% of the paired target (0..99)")
            sub.add_argument("--documents", type=int, default=3 if name == "dev" else 119)
    return cli


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cli = parser()
    args = cli.parse_args(argv)
    if sys.version_info[:2] != (3, 11):
        cli.error("Use the project Python 3.11 virtual environment.")
    if args.command in ("dev", "test") and (
            (args.percent is not None and not 1 <= args.percent <= 99)
            or (args.tolerance is not None and not 0 <= args.tolerance < 100)):
        cli.error("Budget must be 1..99, tolerance 0..99.")
    if args.command == "q8" and args.seed == 42:
        cli.error("Use existing for the completed seed 42. Pick a new assignment seed for q8.")
    try:
        if args.command == "check":
            check()
        elif args.command == "existing":
            from .existing import prepare
            prepare(args.generated, args.runs)
        elif args.step == "all":
            # Separate Python processes free CUDA allocations before loading the other model.
            phases = ["compress", "judge", "analyze"]
            if args.command == "test":
                phases.insert(0, "original")
            for name in phases:
                child = subprocess.run([sys.executable, str(Path(__file__).resolve().parent.parent / "run_followup.py"),
                                        *argv, "--step", name])
                if child.returncode:
                    return child.returncode
        else:
            stage(args)
    except KeyboardInterrupt:
        print("Stopped. Repeat the same command to resume.", file=sys.stderr)
        return 130
    except Exception as exc:
        if args.debug:
            traceback.print_exc()
        else:
            print(f"ERROR: {exc}\nUse --debug before the command for a traceback.", file=sys.stderr)
        return 1
    return 0
