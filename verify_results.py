"""Verify published tables from saved records, without models, downloads or run folders."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from contract_experiment import CONDITIONS
from contract_experiment.prompts import select_units
from contract_experiment.storage import digest, file_hash, read_csv, read_json, read_jsonl, unique_index
from followup.analysis import KEY, budget_results, save
from followup.existing import historical
from followup.protocol import EXTRACTIVE, length_match
from followup.runner import validate

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
A4 = RESULTS / "analysis4"


def check(ok, label):
    if not ok:
        raise ValueError(f"Verification failed: {label}")


def repeated_window(text, width=20):
    """A screening flag only. Legal boilerplate can legitimately repeat."""
    words = text.split()
    first = {}
    for start in range(len(words) - width + 1):
        window = tuple(words[start:start + width])
        if start - first.setdefault(window, start) >= width:
            return True
    return False


def generation_checks():
    rows = []
    for arm, name in (("q0", "main"), ("q8", "questions8"), ("q17", "questions17")):
        contexts = read_jsonl(RESULTS / name / "contexts.jsonl")
        for method in CONDITIONS[1:3]:
            sample = [r for r in contexts if r["condition"] == method and r["status"] == "ok"]
            rows.append({
                "arm": arm, "condition": method, "valid_documents": len(sample),
                "cap_reached": sum(r["generation"]["cap_reached"] for r in sample),
                "repeated_20_word_window": sum(repeated_window(r["text"]) for r in sample),
            })
    return rows


def check_tables(out, published, names):
    for name in names:
        check(file_hash(out / name) == file_hash(published / name), name)


def check_budget(out):
    spec = read_json(A4 / "manifest.json")
    check(digest(spec) == read_json(A4 / "analysis.json")["identity"], "run identity")
    check(file_hash(RESULTS / "dataset.json") == spec["data_sha256"], "test input")
    data = read_json(RESULTS / "dataset.json")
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
            for r in read_jsonl(RESULTS / "main/predictions.jsonl") if r["condition"] == "original"}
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


def main():
    snapshot = read_json(RESULTS / "manifest.json")
    for row in snapshot["files"]:
        check(file_hash(ROOT / row["path"]) == row["sha256"], row["path"])
    print(f'Published files verified: {len(snapshot["files"])}')
    with TemporaryDirectory() as folder:
        out = Path(folder)
        check_budget(out / "budget")
        historical(out / "natural", read_json(A4 / "manifest.json")["config"])
        save(out / "natural/generation_checks.csv", generation_checks())
        for file in ("analysis/natural_metrics.csv", "analysis/generation_checks.csv",
                     "questions8/difference_of_changes.csv", "position/front_metrics.csv"):
            check_tables(out / "natural", (RESULTS / file).parent, [Path(file).name])
    print("Natural metrics, Q8 contrasts, front-order table and generation flags verified.")


if __name__ == "__main__":
    main()
