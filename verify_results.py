"""Verify published results on CPU. Use --full after restoring the official Test split."""

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from contract_experiment import CONDITIONS
from contract_experiment.prompts import select_units
from contract_experiment.storage import digest, file_hash, read_csv, read_json, read_jsonl, unique_index
from followup.analysis import KEY, budget_results, resource, save
from followup.existing import historical
from followup.protocol import EXTRACTIVE, length_match
from followup.runner import validate
from followup.state import dataset
from scripts.restore_contexts import FOLDERS, NATURAL, restore_all

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
A4 = RESULTS / "analysis4"


def check(ok, label):
    if not ok:
        raise ValueError(f"Verification failed: {label}")


def generation_checks():
    rows = []
    for arm, name in NATURAL.items():
        contexts = read_jsonl(RESULTS / name / "context_index.jsonl")
        for method in CONDITIONS[1:3]:
            sample = [r for r in contexts if r["condition"] == method and r["status"] == "ok"]
            rows.append({
                "arm": arm, "condition": method, "valid_documents": len(sample),
                "cap_reached": sum(r["generation"]["cap_reached"] for r in sample),
                "repeated_20_word_window": sum(r["repeated_20_word_window"] for r in sample),
            })
    return rows


def check_tables(out, published, names):
    for name in names:
        check(file_hash(out / name) == file_hash(published / name), name)


def check_budget(out, data):
    spec = read_json(A4 / "manifest.json")
    check(digest(spec) == read_json(A4 / "analysis.json")["identity"], "run identity")
    docs = {doc["key"]: doc for doc in data["documents"]}
    check(list(docs) == spec["document_keys"] and len(docs) == 119, "documents and order")
    length_rows = unique_index(read_csv(A4 / "lengths.csv"), KEY[:2])
    contexts = unique_index(read_jsonl(A4 / "context_index.jsonl"), KEY[:2])
    predictions = unique_index(read_jsonl(A4 / "predictions.jsonl"), KEY)
    keys = {(d, a) for d in docs for a in spec["conditions"]}
    check(contexts.keys() == keys, "context keys")
    check(length_rows.keys() == {(d, a) for d, a in keys if a != "original"}, "compression keys")
    check(predictions.keys() == {(d, a, h) for d, a in keys for h in data["hypotheses"]}, "prediction keys")
    for (d, arm), ctx in contexts.items():
        doc = docs[d]
        if arm == "original":
            text = doc["text"]
        else:
            row = length_rows[d, arm]
            for field in ("original_tokens", "context_tokens", "budget_tokens", "cap_tokens", "pair_target_tokens"):
                recorded = int(row[field]) if row[field] else None
                check(ctx[field] == recorded, (d, arm, field))
            ctx["candidate_tokens"] = int(row["candidate_tokens"]) if row["candidate_tokens"] else None
            check(ctx["status"] == row["status"], (d, arm, "status"))
            kept = ctx["kept_by_importance"]
            check(len(set(kept)) == len(kept) == int(row["units_selected"]), (d, arm, "unit count"))
            if ctx["status"] == "ok":
                restored = select_units(json.dumps(kept), doc["units"])
                check(all(ctx[k] == restored[k] for k in ("source_ranges", "selected_ids")), (d, arm, "units"))
                text = restored["text"]
            else:
                text = None
        actual = hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None
        check(actual == ctx["context_sha256"], (d, arm, "context hash"))
    for d in docs:
        cap = contexts[d, "original"]["context_tokens"] * spec["budget_percent"] // 100
        for method in CONDITIONS[3:]:
            sides = [contexts[d, q + "__" + method] for q in ("q0", "q17")]
            sizes = [ctx["candidate_tokens"] for ctx in sides]
            target = min(cap, *sizes) if all(sizes) else None
            for ctx in sides:
                check(ctx["cap_tokens"] == cap and ctx["pair_target_tokens"] == target
                      and ctx["budget_tokens"] == (target or cap), (d, method, "budget"))
    validate(spec, data, contexts, predictions)
    main = {(r["document"], r["hypothesis"]): r["prediction"]
            for r in read_jsonl(RESULTS / "main/q0/predictions.jsonl") if r["condition"] == "original"}
    check(main == {(d, h): r["prediction"] for (d, a, h), r in predictions.items()
                   if a == "original"}, "fresh versus Main baseline")
    pairs = []
    diagnostics = read_json(A4 / "diagnostics.json")
    for method in EXTRACTIVE:
        for d in docs:
            left, right = (contexts[d, q + "__" + method] for q in ("q0", "q17"))
            result = length_match(left, right, spec["tolerance_percent_of_budget"])
            pairs.append({"document": d, "method": method, **result})
        matched = sum(p["matched"] for p in pairs if p["method"] == method)
        check(matched == diagnostics["methods"][method]["matched"], (method, "matched"))
    save(out / "length_pairs.csv", pairs)
    budget_results(out, spec, data, contexts, predictions, pairs)
    check_tables(out, A4, ["length_pairs.csv", "metrics.csv", "question_effects.csv",
                           "predictions.csv", "evidence_errors.csv"])
    print("Analysis 4: 476 length records, 595 context hashes, 10,115 judgments and 5 tables verified.")


def check_scores():
    natural = read_csv(RESULTS / "main/comparison/natural_metrics.csv")
    reference, baseline = {}, {}
    for arm, folder in FOLDERS.items():
        directory = RESULTS / folder
        records = read_jsonl(directory / "predictions.jsonl")
        contexts = read_jsonl(directory / "context_index.jsonl")
        index = unique_index(contexts, KEY[:2])
        items = unique_index(records, KEY)
        check(len(index) == 595 and len(items) == 10115, (arm, "record count"))
        check(all(not ({"text", "raw_text", "raw_token_ids"} & set(c))
                  and not ({"text", "raw_text", "raw_token_ids"} & set(c.get("generation") or {}))
                  for c in contexts), (arm, "text-free index"))
        if not reference:
            reference = {(d, h): r["gold"] for (d, c, h), r in items.items() if c == "original"}
            baseline = {(d, h): r["prediction"] for (d, c, h), r in items.items() if c == "original"}
        methods = read_json(A4 / "manifest.json")["conditions"] if arm == "analysis4" else CONDITIONS
        check(items.keys() == {(d, c, h) for d, h in reference for c in methods}, (arm, "paired items"))
        for (d, c, h), r in items.items():
            check(reference[d, h] == r["gold"], (arm, d, c, h, "gold"))
            check((index[d, c]["status"] == "compression_failed") == (r["status"] == "compression_failed"),
                  (arm, d, c, "failure"))
            if c == "original":
                check(r["prediction"] == baseline[d, h], (arm, d, h, "Original"))
        metrics = (read_csv(A4 / "metrics.csv") if arm == "analysis4"
                   else [r for r in natural if r["arm"] == arm])
        for expected in metrics:
            name = expected["condition"]
            values = resource(name, [r for r in contexts if r["condition"] == name],
                              [r for r in records if r["condition"] == name])
            for field in ("questions", "accuracy", "macro_f1", "mean_tokens", "mean_retention",
                          "failed_documents", "failed_questions", "parse_failed"):
                check(math.isclose(values[field], float(expected[field])), (arm, name, field))
    print("Q0, Q8, Q17 and Analysis 4: 40,460 saved judgment rows, scores, lengths and failures verified.")


def check_position():
    folder = RESULTS / "analysis2"
    inputs = read_csv(folder / "paired_document_counts.csv")
    rng = random.Random(42)
    samples = np.array([rng.choices(range(119), k=119) for _ in range(10000)])
    for r in read_csv(folder / "order_effects.csv"):
        name = r["comparison"]
        rows = [x for x in inputs if x["comparison"] == name]
        check(len(rows) == len({x["document"] for x in rows}) == 119, name)
        n, before, after = [np.array([int(x[k]) for x in rows])
                            for k in ("questions", "correct_natural", "correct_front")]
        check((n.sum(), before.sum(), after.sum()) == tuple(int(r[k]) for k in
              ("questions", "correct_natural", "correct_front")), (name, "counts"))
        diffs = 100 * (after - before)[samples].sum(axis=1) / n[samples].sum(axis=1)
        check(np.allclose(np.quantile(diffs, [.025, .975]),
                          [float(r[f"accuracy_change_ci_{side}_pp"]) for side in ("low", "high")]),
              (name, "document bootstrap"))
    print("Analysis 2: front-order counts and document bootstrap intervals verified.")


def check_evidence(out):
    numbers = {(r["arm"].upper(), r["condition"], r["level"]): r for r in read_csv(out / "evidence_errors.csv")}
    for file, fields in (("preservation_errors.csv", {"n": "items", "errors": "errors"}),
                         ("original_correct_flips.csv", {"original_correct_n": "original_correct",
                                                        "correct_to_wrong": "correct_to_wrong"})):
        saved = read_csv(RESULTS / "analysis3" / file)
        check(len(saved) == len(numbers) == 18, file)
        for r in saved:
            actual = numbers[r["arm"], r["condition"], r["preservation_level"]]
            check(all(r[k] == actual[v] for k, v in fields.items()), file)
    print("Analysis 3: all 18 preservation and 18 Original-correct error groups verified.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="also validate restored Test data, extractive text and evidence")
    args = parser.parse_args()
    snapshot = read_json(RESULTS / "manifest.json")
    reviewed = snapshot["reviewed_test"]
    check(file_hash(ROOT / reviewed["exclusions"]) == reviewed["exclusions_sha256"], "exclusion decisions")
    report = snapshot["final_report"]
    check(file_hash(ROOT / report["path"]) == report["sha256"], "final report")
    for row in snapshot["files"]:
        check(file_hash(ROOT / row["path"]) == row["sha256"], row["path"])
    print(f'Published files verified: {len(snapshot["files"])}')
    check_scores()
    check_position()
    with TemporaryDirectory() as folder:
        out = Path(folder)
        save(out / "natural/generation_checks.csv", generation_checks())
        check_tables(out / "natural", RESULTS / "main/comparison", ["generation_checks.csv"])
        print("Generation flag totals verified from the published indices.")
        if not args.full:
            print("For evidence and text verification: restore official inputs, then use --full.")
            return
        data = dataset(False)
        _, counts = restore_all(data)
        check((counts["extractive"], counts["empty"], counts["failed"]) == (1186, 12, 4), "restoration")
        print("Verified 1,186 extractive texts (including 12 empty) and 4 failures.")
        check_budget(out / "budget", data)
        historical(out / "natural", read_json(A4 / "manifest.json")["config"])
        check_evidence(out / "natural")
        for file in ("main/comparison/natural_metrics.csv", "analysis1/difference_of_changes.csv",
                     "analysis2/front_metrics.csv"):
            check_tables(out / "natural", (RESULTS / file).parent, [Path(file).name])
    print("Natural metrics, Q8 contrasts and the front-order table verified.")


if __name__ == "__main__":
    main()
