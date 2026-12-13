"""Restore reviewed ContractNLI inputs and the exact extractive texts without model calls."""
import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, ""):
    sys.path.insert(0, str(ROOT))

from contract_experiment import CONDITIONS
from contract_experiment.data import load_official
from contract_experiment.prompts import select_units
from contract_experiment.storage import file_hash, read_json, read_jsonl, unique_index, write_json

RESULTS = ROOT / "results"
RESTORED = ROOT / "private" / "restored"
EXCLUSIONS = ROOT / "data" / "exclusions.json"
NATURAL = {"q0": "main/q0", "q8": "analysis1", "q17": "main/q17"}
FOLDERS = {**NATURAL, "analysis4": "analysis4"}
RUN_NAMES = {"q0": "test_memory_safe", "q8": "questions8", "q17": "questions17"}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def text_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest() if text is not None else None


def repeated_window(text, width=20):
    """Flag repeated disjoint passages. This is not a semantic error label."""
    words, first = text.split(), {}
    for start in range(len(words) - width + 1):
        window = tuple(words[start:start + width])
        if start - first.setdefault(window, start) >= width:
            return True
    return False


def reviewed_test(folder):
    spec = read_json(EXCLUSIONS)
    require(file_hash(folder / "test.json") == spec["source_sha256"], "Official test.json SHA-256 mismatch")
    source = load_official(folder)
    excluded = set(spec["excluded_ids"])
    test = [d for d in source["documents"] if d["split"] == "test"]
    require(excluded <= {d["id"] for d in test}, "Unknown Test exclusions")
    docs = sorted((d for d in test if d["id"] not in excluded), key=lambda d: d["id"])
    data = {"hypotheses": source["hypotheses"], "documents": docs}
    require(len(docs) == spec["documents"] and len(data["hypotheses"]) == spec["hypotheses_per_document"],
            "Reviewed split dimensions changed")
    encoded = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    require(text_hash(encoded) == spec["prepared_test_sha256"] ==
            read_json(RESULTS / "analysis4/manifest.json")["data_sha256"], "Reviewed Test SHA-256 mismatch")
    return data


def load_generated(archive=None, runs=None):
    """Read an explicit private input. Never infer generated text from token IDs."""
    if archive is None and runs is None:
        return {}
    if archive is not None:
        require(archive.is_file(), f"Missing private summaries: {archive}")
        rows = read_jsonl(archive)
    else:
        rows = []
        for arm, name in RUN_NAMES.items():
            path = runs / name / "contexts.jsonl"
            require(path.is_file(), f"Missing local run: {path}")
            rows.extend(dict(row, arm=arm) for row in read_jsonl(path)
                        if row["condition"] in CONDITIONS[1:3])
    lookup = unique_index(rows, ("arm", "document", "condition"))
    return {key: row["text"] for key, row in lookup.items()}


def restore_row(row, doc, arm, generated):
    """Do not turn a failed compression or an unavailable private text into an empty choice."""
    method = row["condition"]
    key = (arm, doc["key"], method)
    require(row["status"] in ("ok", "compression_failed"), f"Invalid status: {key}")
    if row["status"] == "compression_failed":
        require(not row.get("selected_ids") and row["context_sha256"] is None
                and row["context_tokens"] is None, f"Invalid failure record: {key}")
        return None
    if method == "original":
        text = doc["text"]
    elif method in CONDITIONS[1:3]:
        if not generated:
            return None
        text = generated[key]
        require(isinstance(text, str) and repeated_window(text) == row["repeated_20_word_window"],
                f"Generated output flag mismatch: {key}")
    else:
        selected = select_units(json.dumps(row["selected_ids"]), doc["units"])
        require(selected["status"] == "ok" and selected["selected_ids"] == row["selected_ids"]
                and selected["source_ranges"] == row["source_ranges"], f"ID/order/range mismatch: {key}")
        text = selected["text"]
    require(text_hash(text) == row["context_sha256"], f"Text SHA-256 mismatch: {key}")
    return text


def restore_all(data, generated=None):
    docs = {d["key"]: d for d in data["documents"]}
    generated = generated or {}
    if generated:
        expected = {(a, d, c) for a in NATURAL for d in docs for c in CONDITIONS[1:3]}
        require(generated.keys() == expected, "Expected all 714 unique generated summaries")
    results, counts = {}, Counter()
    for arm, folder in FOLDERS.items():
        rows = read_jsonl(RESULTS / folder / "context_index.jsonl")
        keys = unique_index(rows, ("document", "condition"))
        methods = CONDITIONS if arm in NATURAL else read_json(RESULTS / folder / "manifest.json")["conditions"]
        require(keys.keys() == {(d, c) for d in docs for c in methods}, f"Incomplete index: {arm}")
        for row in rows:
            text = restore_row(row, docs[row["document"]], arm, generated)
            row.update(text=text, text_available=text is not None)
            if row["status"] != "ok":
                counts["failed"] += 1
            elif row["condition"] in CONDITIONS[1:3]:
                counts["generated" if text is not None else "private_omitted"] += 1
            elif row["condition"] != "original":
                counts["extractive"] += 1
                counts["empty"] += text == ""
        results[arm] = rows
    return results, counts


def save_local(data, results):
    """Only write derived, ignored files. Preserve pre-existing private text on public-only restores."""
    target = RESTORED / "dataset.json"
    if target.exists():
        require(file_hash(target) == read_json(EXCLUSIONS)["prepared_test_sha256"],
                f"Different existing file: {target}")
    else:
        write_json(target, data)
    for arm, rows in results.items():
        path = RESTORED / arm / "contexts.jsonl"
        if path.exists():
            previous = read_jsonl(path)
            if rows == previous:
                continue
            public = lambda items: [{k: v for k, v in r.items() if k not in ("text", "text_available")}
                                    for r in items]
            require(public(previous) == public(rows), f"Unexpected existing context index: {path}")
            for old in previous:
                require(old["text"] is None or text_hash(old["text"]) == old["context_sha256"],
                        f"Changed local text: {path}")
            if any(r["text_available"] and r["condition"] in CONDITIONS[1:3] for r in previous):
                print(f"Keeping local generated texts: {path}")
                continue
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_suffix(".jsonl.tmp")
        with temp.open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
        temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, help="folder with official train/dev/test JSON files")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--runs", type=Path, help="private directory with all three original runs")
    group.add_argument("--generated", type=Path, help="private JSONL with arm/document/condition/text")
    args = parser.parse_args()
    folder = args.data or (ROOT / "data/raw" if (ROOT / "data/raw/test.json").exists() else ROOT / "data")
    if not (folder / "test.json").is_file():
        parser.error("First run: python run_experiment.py fetch-data --dest data/raw")
    try:
        data = reviewed_test(folder)
        generated = load_generated(args.generated, args.runs)
        require(not (args.generated or args.runs) or generated, "Private input contains no summaries")
        results, counts = restore_all(data, generated)
        save_local(data, results)
    except (ValueError, KeyError, OSError) as exc:
        parser.error(str(exc))
    print(f"Verified {len(data['documents'])} Test documents, {len(data['hypotheses'])} hypotheses.")
    print(f"Verified records: {dict(counts)}. Empty selections are included in extractive.")
    print(f"Local files: {RESTORED}")


if __name__ == "__main__":
    main()
