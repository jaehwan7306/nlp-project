"""Paired statistics on already-completed judgments. Only Test uses Gold."""

from collections import defaultdict
from statistics import mean

import numpy as np

from contract_experiment.metrics import confusion_counts, scores
from contract_experiment.storage import read_jsonl, unique_index, write_csv, write_json
from question_subset.comparison import bootstrap_weights, effect, pair_predictions
from .protocol import EXTRACTIVE, length_match
from .state import RESULTS

KEY = ("document", "condition", "hypothesis")


def save(path, rows):
    if rows:
        write_csv(path, rows, list(rows[0]))


def avg(values):
    values = [v for v in values if v is not None]
    return mean(values) if values else None


def review_order(out, contexts, data):
    """Expose a short Dev sample of the priority lists without annotations or accuracy."""
    docs = data["documents"]
    sample = {0, len(docs) // 2, len(docs) - 1}
    lines = ["# Dev 선택 순서 점검", "",
             "첫 5개 후보를 반환 순서로 표시한다. 번호 오름차순 비율만으로 중요도 평가 여부를 확정할 수 없다.",
             "유지는 최종 판단 문맥에 포함한 단위이고, 제외는 토큰 상한에 걸린 단위다.", ""]
    for i in sorted(sample):
        doc = docs[i]
        lookup = {unit["id"]: unit["text"] for unit in doc["units"]}
        for method in EXTRACTIVE:
            for q in ("q0", "q17"):
                r = contexts[doc["key"], q + "__" + method]
                lines.extend([f"## {doc['key']} · {method} · {q.upper()}", "",
                              f"후보 순서 {r['ranked_ids']}", "", f"최종 원문 순서 {r['selected_ids']}", ""])
                if not r["ranked_ids"]:
                    lines += [r["error"] or "빈 목록", ""]
                for uid in r["ranked_ids"][:5]:
                    note = "유지" if uid in r["selected_ids"] else "제외"
                    lines.extend([f"**{uid} · {note}**", "", "    " + lookup[uid].replace("\n", "\n    "), ""])
    (out / "ranking_review.md").write_text("\n".join(lines), encoding="utf-8")


def lengths(out, contexts, spec, data=None):
    rows, pairs, summary = [], [], {}
    keys, policy = spec["document_keys"], spec["policy"]
    tolerance = spec["tolerance_percent_of_budget"]
    for (doc, arm), ctx in contexts.items():
        if arm == "original":
            continue
        n, b = ctx["context_tokens"], ctx["budget_tokens"]
        if n is not None and not 0 <= n <= b <= ctx["cap_tokens"]:
            raise ValueError("Budget overshoot.")
        rows.append({k: ctx[k] for k in ("document", "condition", "original_tokens",
                    "cap_tokens", "candidate_tokens", "pair_target_tokens", "budget_tokens", "context_tokens",
                    "retention", "status", "error", "normalized_count", "duplicate_ids", "ascending_ids",
                    "empty_selection", "no_unit_fits", "unavailable_reason")} | {
                    "fill": n / b if n is not None and b else None,
                    "candidate_units": len(ctx["ranked_ids"]), "units_selected": len(ctx["selected_ids"]),
                    "cap_reached": ctx["generation"]["cap_reached"], "stop_reason": ctx["generation"]["stop_reason"]})
    for method in EXTRACTIVE:
        for doc in keys:
            result = length_match(contexts[doc, "q0__" + method], contexts[doc, "q17__" + method], tolerance)
            pairs.append({"document": doc, "method": method, **result})
        subset = [p for p in pairs if p["method"] == method]
        matched = sum(p["matched"] for p in subset)
        summary[method] = {"documents": len(keys), "matched": matched, "matched_rate": matched / len(keys),
                           "unavailable": sum(p["pair_target_tokens"] is None for p in subset),
                           "mean_absolute_gap_tokens": avg(p["gap_tokens"] for p in subset),
                           "meets_match_threshold": matched / len(keys) >= policy["min_match_rate"]}
    save(out / "lengths.csv", rows)
    save(out / "length_pairs.csv", pairs)
    if spec["mode"] == "dev" and data is not None:
        review_order(out, contexts, data)
    by_arm = {}
    for arm in spec["compression_arms"]:
        part = [r for r in rows if r["condition"] == arm]
        ordered = [r["ascending_ids"] for r in part if r["ascending_ids"] is not None]
        failures = sum(r["status"] == "compression_failed" for r in part)
        by_arm[arm] = {"records": len(part), "failures": failures, "failure_rate": failures / len(part),
                       "ascending": sum(ordered), "order_evaluable": len(ordered), "ascending_rate": avg(ordered),
                       "mean_tokens": avg(r["context_tokens"] for r in part),
                       "mean_retention": avg(r["retention"] for r in part),
                       "normalized_records": sum(r["normalized_count"] > 0 for r in part),
                       "empty": sum(r["empty_selection"] for r in part),
                       "no_unit_fits": sum(r["no_unit_fits"] for r in part)}
    failed = sum(r["status"] != "ok" for r in rows)
    info = {"accuracy_computed": False, "compression_records": len(rows),
            "failed": failed, "failure_rate": failed / len(rows),
            "cap_reached": sum(r["cap_reached"] for r in rows),
            "empty_valid": sum(r["context_tokens"] == 0 for r in rows),
            "duplicates": sum(r["duplicate_ids"] for r in rows),
            "normalized_records": sum(r["normalized_count"] > 0 for r in rows),
            "over_budget": 0, "thresholds": policy, "conditions": by_arm, "methods": summary,
            "numeric_checks_passed": failed / len(rows) <= policy["max_failure_rate"]
            and all(m["meets_match_threshold"] for m in summary.values())}
    write_json(out / "diagnostics.json", info)
    print(f"Failed: {failed}/{len(rows)} | normalized: {info['normalized_records']} | "
          f"empty: {info['empty_valid']} | numeric checks: {info['numeric_checks_passed']}")
    for method, metric in summary.items():
        print(f"  {method} matched: {metric['matched']}/{len(keys)} ({metric['matched_rate']:.1%})")
    for arm, stats in by_arm.items():
        print(f"  {arm} ascending IDs: {stats['ascending']}/{stats['order_evaluable']} | "
              f"failed: {stats['failures']}/{stats['records']}")
    if spec["mode"] == "dev":
        print("Review results/ranking_review.md before Test. No accuracy computed.")
    return pairs


def evidence(doc, hid, ranges):
    """Item-wise fraction of complete Gold spans in the union of source coordinates."""
    spans = doc["annotations"][hid]["spans"]
    if not spans or ranges is None:
        return None
    merged = []
    for a, b in sorted(ranges):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    found = 0
    for index in spans:
        start, end = doc["spans"][index]
        found += any(a <= start and end <= b for a, b in merged)
    return found / len(spans)


def resource(arm, contexts, rows):
    valid = [r for r in contexts if r["status"] == "ok"]
    score = scores(confusion_counts(rows))
    comp = sum(r["compression_seconds"] for r in contexts)
    judge = sum(r["judgment_seconds"] for r in rows)
    failed = sum(r["status"] == "compression_failed" for r in rows)
    parse = sum(r["status"] == "parse_failed" for r in rows)
    return {"condition": arm, "documents": len(contexts), "questions": len(rows),
            "accuracy": score["accuracy"], "macro_f1": score["macro_f1"],
            "mean_tokens": avg(r["context_tokens"] for r in valid),
            "mean_retention": avg(r["retention"] for r in valid), "valid_lengths": len(valid),
            "compression_seconds": comp, "judgment_seconds": judge, "total_seconds": comp + judge,
            "failed_documents": len(contexts) - len(valid), "failed_questions": failed,
            "parse_failed": parse, "parse_failed_rate": parse / len(rows),
            "invalid_rate": (failed + parse) / len(rows)}


def ci(samples):
    return np.quantile(samples, [.025, .975]).tolist()


def bootstrap_scores(matrix):
    # Input: one row of 3x4 confusion counts per draw, with Invalid in column 4.
    counts = matrix.reshape(-1, 3, 4)
    tp = np.diagonal(counts, axis1=1, axis2=2)
    denom = counts.sum(axis=2) + counts.sum(axis=1)[:, :3]
    f1 = 2 * tp / np.maximum(denom, 1)
    return {"accuracy": tp.sum(axis=1) / matrix.sum(axis=1), "macro_f1": f1.mean(axis=1)}


def paired_effect(method, scope, keys, samples, groups):
    result = {"method": method, "scope": scope, "documents": len(keys), "questions": len(keys) * 17}
    observed, draws = {}, {}
    for q in ("q0", "q17"):
        matrix = np.array([confusion_counts(groups[q, d]) for d in keys])
        observed[q] = scores(matrix.sum(axis=0).tolist())
        draws[q] = bootstrap_scores(samples @ matrix)
        result["mean_tokens_" + q] = avg(groups[q, d][0]["context_tokens"] for d in keys)
    for name in ("accuracy", "macro_f1"):
        result[name + "_q0"] = observed["q0"][name]
        result[name + "_q17"] = observed["q17"][name]
        result[name + "_delta"] = observed["q17"][name] - observed["q0"][name]
        low, high = ci(draws["q17"][name] - draws["q0"][name])
        result[name + "_delta_ci_low"], result[name + "_delta_ci_high"] = low, high
    # Use the exact same successful evidence-bearing items in both arms.
    items = [(a["gepr"], b["gepr"]) for d in keys
             for a, b in zip(groups["q0", d], groups["q17", d], strict=True)
             if a["gepr"] is not None and b["gepr"] is not None]
    result.update(paired_evidence_n=len(items), paired_gepr_q0=avg(a for a, b in items),
                  paired_gepr_q17=avg(b for a, b in items), paired_gepr_delta=avg(b - a for a, b in items))
    return result


def error_counts(arm, rows):
    output = []
    for level in ("Full", "Partial", "None"):
        subset = [r for r in rows if r["level"] == level]
        originally_correct = [r for r in subset if r["original_correct"]]
        wrong = sum(not r["correct"] for r in subset)
        flips = sum(not r["correct"] for r in originally_correct)
        output.append({"condition": arm, "level": level, "items": len(subset), "errors": wrong,
                       "error_rate": wrong / len(subset) if subset else None,
                       "original_correct": len(originally_correct), "correct_to_wrong": flips,
                       "flip_rate": flips / len(originally_correct) if originally_correct else None})
    return output


def budget_results(out, frozen, data, contexts, predictions, pairs):
    keys = frozen["document_keys"]
    config = frozen["config"]["analysis"]
    comparisons, metrics, details, errors = [], [], [], []
    baseline = [predictions[d, "original", hid] for d in keys for hid in data["hypotheses"]]
    original = resource("original", [contexts[d, "original"] for d in keys], baseline)
    original.update(mean_budget=None, mean_fill=None, evidence_items=None, gepr=None, full_rate=None,
                    none_rate=None, original_accuracy=original["accuracy"], original_correct_to_wrong_rate=None)
    metrics.append(original)
    detail_fields = (*KEY, "gold", "prediction", "status", "judgment_seconds")
    for r in baseline:
        correct = r["prediction"] == r["gold"]
        details.append({k: r[k] for k in detail_fields} | {
            "original_prediction": r["prediction"], "original_correct": correct, "correct": correct,
            "context_tokens": contexts[r["document"], "original"]["context_tokens"],
            "gepr": None, "level": "", "matched": None})
    for method in EXTRACTIVE:
        groups = defaultdict(list)
        matched = [p["document"] for p in pairs if p["method"] == method and p["matched"]]
        for q in ("q0", "q17"):
            arm = q + "__" + method
            rows, ctxs = [], []
            for doc in data["documents"]:
                d = doc["key"]
                ctx = contexts[d, arm]
                ctxs.append(ctx)
                for hid in data["hypotheses"]:
                    row = predictions[d, arm, hid]
                    base = predictions[d, "original", hid]
                    if row["gold"] != base["gold"]:
                        raise ValueError(f"Original gold mismatch: {d} {hid}")
                    e = evidence(doc, hid, ctx["source_ranges"]) if ctx["status"] == "ok" else None
                    level = "" if e is None else "Full" if e == 1 else "None" if e == 0 else "Partial"
                    item = {k: row[k] for k in detail_fields}
                    item.update(original_prediction=base["prediction"], original_correct=base["gold"] == base["prediction"],
                                correct=row["gold"] == row["prediction"], context_tokens=ctx["context_tokens"],
                                gepr=e, level=level, matched=d in matched)
                    groups[q, d].append(item)
                    rows.append(item)
            details.extend(rows)
            counts = error_counts(arm, rows)
            errors.extend(counts)
            ev = [r for r in rows if r["gepr"] is not None]
            correct = [r for r in rows if r["original_correct"]]
            metrics.append({**resource(arm, ctxs, rows), "mean_budget": avg(r["budget_tokens"] for r in ctxs),
                            "mean_fill": avg(r["context_tokens"] / r["budget_tokens"] for r in ctxs
                                             if r["budget_tokens"] and r["context_tokens"] is not None),
                            "evidence_items": len(ev), "gepr": avg(r["gepr"] for r in ev),
                            "full_rate": avg(r["level"] == "Full" for r in ev),
                            "none_rate": avg(r["level"] == "None" for r in ev),
                            "original_accuracy": len(correct) / len(rows),
                            "original_correct_to_wrong_rate": avg(not r["correct"] for r in correct)})
        for scope, docs in (("all", keys), ("matched", matched)):
            if not docs:
                continue
            weights = bootstrap_weights(docs, config["bootstrap_repetitions"], config["bootstrap_seed"])
            comparisons.append(paired_effect(method, scope, docs, weights, groups))
    if len(details) != frozen["judgments"]:
        raise ValueError("Missing prediction rows in final results.")
    save(out / "metrics.csv", metrics)
    save(out / "question_effects.csv", comparisons)
    save(out / "evidence_errors.csv", errors)
    save(out / "predictions.csv", details)


def q8_effects(out, rows, assignment, methods, config):
    """Compute D with a shared document draw for shown and omitted changes."""
    sources = {}
    for arm, folder in (("q0", "main"), ("q17", "questions17")):
        sources[arm] = [r for r in read_jsonl(RESULTS / folder / "predictions.jsonl") if r["condition"] in methods]
    sources["q8"] = [r for r in rows if r["condition"] in methods]
    pairs = pair_predictions(sources, assignment["by_document"])
    keys = sorted(assignment["by_document"])
    weights = bootstrap_weights(keys, config["bootstrap_repetitions"], config["bootstrap_seed"])
    effects, differences = [], []
    for method in methods:
        selected = [r for r in pairs if r["condition"] == method]
        changes, draws = {}, {}
        for group, shown in (("all", None), ("shown", True), ("omitted", False)):
            subset = [r for r in selected if shown is None or r["shown_in_q8"] == shown]
            counts = defaultdict(list)
            for row in subset:
                counts[row["document"]].append(row)
            if any(len(counts[d]) != {None: 17, True: 8, False: 9}[shown] for d in keys):
                raise ValueError("Invalid exposure group.")
            stats = effect(subset)
            for ref in ("q0", "q17"):
                diff = [mean(int(r["prediction_q8"] == r["gold"]) - int(r["prediction_" + ref] == r["gold"])
                             for r in counts[d]) for d in keys]
                samples = weights @ np.asarray(diff) / len(keys)
                label = "accuracy_q8_minus_" + ref
                stats[label + "_ci_low"], stats[label + "_ci_high"] = ci(samples)
                if ref == "q0":
                    changes[group], draws[group] = stats[label], samples
            effects.append({"seed": assignment["seed"], "condition": method, "group": group, **stats})
        low, high = ci(draws["shown"] - draws["omitted"])
        differences.append({"seed": assignment["seed"], "condition": method, "shown_delta": changes["shown"],
                            "omitted_delta": changes["omitted"], "difference": changes["shown"] - changes["omitted"],
                            "ci_low": low, "ci_high": high})
    save(out / "subset_effects.csv", effects)
    save(out / "difference_of_changes.csv", differences)
    save(out / "paired_predictions.csv", pairs)
