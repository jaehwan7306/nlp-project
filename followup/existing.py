"""CPU-only follow-up on the frozen outputs, including a blind quality-review packet."""

import random
from collections import defaultdict
from html import escape

from contract_experiment import CONDITIONS
from contract_experiment.storage import file_hash, read_csv, read_json, read_jsonl, run_lock, write_json
from scripts.restore_contexts import load_generated, restore_all
from .analysis import avg, evidence, q8_effects, resource, save
from .state import NATURAL, RESULTS, RUNS, TEST, dataset, records

REVIEW_FIELDS = ("hallucination", "repetition", "truncation", "omission", "distortion")


def review_packet(folder, docs, summaries):
    rng = random.Random(42)
    chosen = rng.sample(sorted(docs), 30)
    cases = [(key, q, method) for key in chosen for q in ("q0", "q8", "q17") for method in CONDITIONS[1:3]]
    rng.shuffle(cases)
    review, mapping, page = [], [], [
        '<!doctype html><html lang="ko"><meta charset="utf-8"><title>생성 요약 검토</title>',
        '<style>body{max-width:1480px;margin:auto;padding:20px;font:16px/1.65 sans-serif;color:#152832}'
        'section{border-top:2px solid #176865}h2{position:sticky;top:0;background:#edf5f2;padding:10px}'
        'article{display:grid;grid-template-columns:1fr 1fr;gap:22px}pre{font:inherit;white-space:pre-wrap;'
        'overflow-wrap:anywhere;min-width:0;margin:0}a{color:#125653}</style><body>',
        '<h1>생성 요약 검토</h1><p>왼쪽 원문과 오른쪽 요약을 읽고 같은 번호의 review.csv 행에 기록한다. '
        '조건과 Gold는 표시하지 않는다.</p>',
    ]
    for i, (key, q, method) in enumerate(cases, 1):
        code = f"R{i:03d}"
        src = summaries[key, q, method]
        if src["status"] != "ok":
            raise ValueError(f"Unavailable review text: {key} {q} {method}")
        review.append({"case_id": code, **dict.fromkeys(REVIEW_FIELDS, ""), "notes": ""})
        mapping.append({"case_id": code, "document": key, "arm": q, "condition": method,
                        "cap_reached": src["generation"]["cap_reached"]})
        nxt = f"#R{i+1:03d}" if i < len(cases) else "#"
        page.append(f'<section id="{code}"><h2>{code} · 원문 / 요약　<a href="{nxt}">다음</a></h2>'
                    f'<article><pre>{escape(docs[key]["text"])}</pre><pre>{escape(src["text"])}</pre>'
                    '</article></section>')
    path = folder / "review.csv"
    if not path.exists():
        save(path, review)
    # Never replace the user's labels on a repeat invocation.
    rated = read_csv(path)
    if sorted(r["case_id"] for r in rated) != [r["case_id"] for r in review]:
        raise ValueError("Review IDs changed. Keep one row per case.")
    by_id = {r["case_id"]: r for r in rated}
    counts = defaultdict(list)
    for m in mapping:
        row = by_id[m["case_id"]]
        if any(row[field] not in ("", "0", "1") for field in REVIEW_FIELDS):
            raise ValueError(f"Use blank, 0 or 1 for {row['case_id']}.")
        counts[m["arm"], m["condition"]].append(row)
    summary = []
    for (q, method), group in sorted(counts.items()):
        done = [r for r in group if all(r[k] for k in REVIEW_FIELDS)]
        summary.append({"arm": q, "condition": method, "sample": len(group), "reviewed": len(done),
                        **{k: sum(int(r[k]) for r in done) if done else None for k in REVIEW_FIELDS}})
    save(folder / "review_summary.csv", summary)
    save(folder / "key.csv", mapping)
    (folder / "read.html").write_text("\n".join(page) + "</body></html>", encoding="utf-8")


def historical(out, config, generated=None):
    data = dataset(False)
    docs = {d["key"]: d for d in data["documents"]}
    summaries, table, errors = {}, [], []
    position = RESULTS / "analysis2"
    assignment = RESULTS / "analysis1/assignment.json"
    used = [RESULTS / f / name for f in NATURAL.values() for name in ("context_index.jsonl", "predictions.jsonl")]
    used += [assignment, position / "union_resources.csv", position / "union_metrics.csv"]
    inputs = records(used)
    inputs["private/restored/dataset.json"] = file_hash(TEST)
    restored, _ = restore_all(data, generated)
    for q, folder in NATURAL.items():
        contexts = restored[q]
        rows = read_jsonl(RESULTS / folder / "predictions.jsonl")
        if q == "q0":
            original = {(r["document"], r["hypothesis"]): r["prediction"] == r["gold"]
                        for r in rows if r["condition"] == "original"}
        if q == "q8":
            q8_effects(out, rows, read_json(assignment), CONDITIONS[1:], config["analysis"])
        for method in CONDITIONS if q == "q0" else CONDITIONS[1:]:
            ctxs = [c for c in contexts if c["condition"] == method]
            selected = [r for r in rows if r["condition"] == method]
            idx = {c["document"]: c for c in ctxs}
            if len(ctxs) != len(docs) or set(idx) != set(docs) or len(selected) != len(docs) * 17:
                raise ValueError(f"Incomplete records for {folder}/{method}")
            line = resource(method, ctxs, selected)
            line.update(arm=q, gepr=None, evidence_n=None)
            if method.startswith("extractive"):
                by_level = defaultdict(list)
                valid = []
                for r in selected:
                    d, h = r["document"], r["hypothesis"]
                    if idx[d]["status"] != "ok":
                        continue
                    value = evidence(docs[d], h, idx[d]["source_ranges"])
                    if value is None:
                        continue
                    valid.append(value)
                    level = "Full" if value == 1 else "None" if value == 0 else "Partial"
                    by_level[level].append((original[d, h], r["gold"] != r["prediction"]))
                line.update(gepr=avg(valid), evidence_n=len(valid))
                for level, items in by_level.items():
                    errors.append({"arm": q, "condition": method, "level": level, "items": len(items),
                                   "errors": sum(w for _, w in items), "original_correct": sum(a for a, _ in items),
                                   "correct_to_wrong": sum(a and w for a, w in items)})
            elif method.startswith("generative"):
                summaries.update({(d, q, method): c for d, c in idx.items()})
            table.append(line)
    save(out / "natural_metrics.csv", table)
    save(out / "evidence_errors.csv", errors)
    # Keep the front-loaded RTX 4070 results separate from the natural RTX 5070 runs.
    front = []
    stats = {r["condition"]: r for r in read_csv(position / "union_metrics.csv")}
    for r in read_csv(position / "union_resources.csv"):
        m = stats[r["condition"]]
        total = float(r["compression_seconds"]) + float(r["judgment_seconds"])
        invalid, failed, n = int(m["invalid_predictions"]), int(m["compression_failures"]), int(m["questions"])
        front.append({**r, "questions": n, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"],
                      "total_seconds": total, "failed_questions": failed,
                      "parse_failed": invalid - failed, "invalid_rate": invalid / n})
    save(out / "front_metrics.csv", front)
    if generated:
        review_packet(out / "review", docs, summaries)
    write_json(out / "sources.json", {"inputs": inputs, "bootstrap": config["analysis"],
               "units": "fractions, seconds, Qwen3 tokens", "model_inference": False,
               "manual_review": "seed 42, 30 documents in six arms. No automatic labels." if generated else None})


def prepare(archive=None, runs=None):
    out = RUNS / "followup_existing"
    out.mkdir(exist_ok=True, parents=True)
    generated = load_generated(archive, runs)
    if (archive or runs) and not generated:
        raise ValueError("No summaries in the private input.")
    with run_lock(out):
        historical(out, read_json(RESULTS / "analysis4/manifest.json")["config"], generated)
    print(f"Recomputed tables: {out}\nNo model inference.")
    if generated:
        print(f"Blind review: {out / 'review/read.html'}")
    else:
        print("Manual review skipped. Supply --runs or --generated to include private summaries.")
