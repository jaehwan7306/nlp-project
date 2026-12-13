"""Prompt and length policy for the extractive comparison, plus independent Q8 draws."""

import json
import random
import re
import time
from collections import Counter

from contract_experiment import CONDITIONS
from contract_experiment.prompts import (
    COMMON_SYSTEM, PRIORITY, numbered_source, select_units,
)
from contract_experiment.runtime import token_count
from question_subset.assignment import compression_messages as subset_messages
from question_support.prompts import hypothesis_block


RANK = (
    "Create a faithful extractive condensed version of the supplied contract by selecting "
    "source units, considering information throughout the contract.\n\n"
    "Return only a JSON array of integer unit IDs, such as [8, 3, 12, 5].\n\n"
    "List the selected unit IDs in descending order of importance, with the most "
    "important unit first.\n\n"
    "Do not rewrite the units or provide commentary.\n\n"
    "Return [] if you select no units."
)
EXTRACTIVE = CONDITIONS[3:]
BUDGET_ARMS = tuple(f"{q}__{method}" for method in EXTRACTIVE for q in ("q0", "q17"))


def ranking_messages(arm, units, hypotheses):
    if arm not in BUDGET_ARMS:
        raise ValueError(f"Unknown budget condition: {arm}")
    instruction = RANK + ("\n" + PRIORITY if arm.endswith("_priority") else "")
    if arm.startswith("q17__"):
        instruction += "\n\n" + hypothesis_block(hypotheses)
    return [
        {"role": "system", "content": COMMON_SYSTEM},
        {"role": "user", "content":
            instruction + "\n\n<contract>\n" + numbered_source(units) + "\n</contract>"},
    ]


def messages(arm, doc, hypotheses, assignment):
    if assignment is None:
        return ranking_messages(arm, doc["units"], hypotheses)
    return subset_messages(arm, doc["units"], hypotheses, assignment["by_document"][doc["key"]])


def parse_selection(raw, units, normalize=True):
    """Accept a complete JSON list. Never guess IDs from prose or broken JSON."""
    value = raw.strip()
    fence = re.fullmatch(r"\x60{3}(?:json)?\s*([\s\S]*?)\s*\x60{3}", value, re.IGNORECASE)
    failed = {"status": "compression_failed", "error": "invalid_unit_ids",
              "ranked_ids": [], "normalized_ids": [], "normalized_count": 0,
              "duplicate_ids": False, "ascending_ids": None}
    try:
        ids = json.loads(fence.group(1) if fence else value)
    except (ValueError, RecursionError):
        return {**failed, "error": "invalid_json"}
    if not isinstance(ids, list):
        return failed
    valid = {unit["id"] for unit in units}
    # Exact lookups also reject bools, floats, leading zeroes, signs and embedded prose.
    aliases = {alias: uid for uid in valid for alias in (str(uid), f"[{uid}]")} if normalize else {}
    normalized = []
    conversions = 0
    for uid in ids:
        if type(uid) is str and uid in aliases:
            uid = aliases[uid]
            conversions += 1
        if type(uid) is not int or uid not in valid:
            return failed
        normalized.append(uid)
    ordered = list(dict.fromkeys(normalized))
    return {"status": "ok", "error": None, "ranked_ids": ordered, "normalized_ids": normalized,
            "normalized_count": conversions, "duplicate_ids": len(normalized) != len(ordered),
            "ascending_ids": ordered == sorted(ordered) if len(ordered) >= 2 else None}


def measure_selection(doc, arm, raw, tokenizer, normalize=True):
    """Measure the full selection in source order before capping either member."""
    record = parse_selection(raw, doc["units"], normalize)
    length = None
    if record["status"] == "ok":
        full = select_units(json.dumps(record["ranked_ids"]), doc["units"])
        length = token_count(tokenizer, full["text"])
    return {"document": doc["key"], "condition": arm, "candidate_tokens": length, **record}


def pack(selection, units, tokenizer, budget):
    """Choose whole units by first occurrence in the priority list, then restore source order."""
    if selection["status"] != "ok":
        return {"text": None, "selected_ids": [], "source_ranges": [], "context_tokens": None,
                "no_unit_fits": False, "empty_selection": False, "kept_by_importance": []}
    ranked = selection["ranked_ids"]
    by_id = {u["id"]: u for u in units}
    if selection["candidate_tokens"] <= budget:
        kept = ranked.copy()
    else:
        kept = []
        for uid in ranked:
            trial = sorted((by_id[i] for i in [*kept, uid]), key=lambda u: u["start"])
            size = token_count(tokenizer, "\n\n".join(u["text"] for u in trial))
            if size <= budget:
                kept.append(uid)
                if size == budget:
                    break
    restored = select_units(json.dumps(kept), units)
    n = token_count(tokenizer, restored["text"])
    if n > budget:
        raise ValueError("Final judge context exceeds the token budget.")
    return {"text": restored["text"], "selected_ids": restored["selected_ids"],
            "source_ranges": restored["source_ranges"], "context_tokens": n,
            "empty_selection": not ranked, "no_unit_fits": bool(ranked) and not kept,
            "kept_by_importance": kept}


def pack_pair(doc, method, selections, tokenizer, original_tokens, percent):
    """Compute one target per document AND method, prior to any trimming."""
    if method not in EXTRACTIVE or original_tokens <= 0:
        raise ValueError("Expected an extractive pair and a nonempty source.")
    sides = [selections[doc["key"], q + "__" + method] for q in ("q0", "q17")]
    cap = original_tokens * percent // 100
    sizes = [s["candidate_tokens"] for s in sides]
    if None in sizes:
        reason = "compression_failed"
    elif 0 in sizes:
        reason = "empty_selection"
    elif cap == 0:
        reason = "zero_cap"
    else:
        reason = None
    # If one side is unavailable the valid side still gets its own ordinary cap.
    target = min(cap, *sizes) if reason is None else None
    limit = cap if target is None else target
    result = []
    for selection in sides:
        start = time.perf_counter()
        fitted = pack(selection, doc["units"], tokenizer, limit)
        packing_seconds = time.perf_counter() - start
        n = fitted["context_tokens"]
        result.append({**selection, **fitted, "original_tokens": original_tokens,
                       "packing_seconds": packing_seconds,
                       "compression_seconds": selection.get("selection_seconds", 0.0) + packing_seconds,
                       "cap_tokens": cap, "pair_target_tokens": target, "budget_tokens": limit,
                       "unavailable_reason": reason, "retention": n / original_tokens if n is not None else None})
    return result


def original_context(doc, n):
    return {"document": doc["key"], "condition": "original", "status": "ok", "error": None,
            "text": doc["text"], "selected_ids": None, "source_ranges": None,
            "original_tokens": n, "context_tokens": n, "retention": 1.0,
            "generation": None, "compression_seconds": 0.0}


def make_subset_context(arm, doc, raw, tokenizer, original_tokens):
    """Natural-length Q8 retains its own unchanged selection/parser policy."""
    if arm in EXTRACTIVE:
        selected = select_units(raw, doc["units"])
    elif arm in CONDITIONS[1:3]:
        selected = {"status": "ok", "error": None, "text": raw,
                    "selected_ids": None, "source_ranges": None, "empty_output": not raw,
                    "full_source_copy": raw.strip() == doc["text"].strip()}
    else:
        raise ValueError(arm)
    n = token_count(tokenizer, selected["text"]) if selected["status"] == "ok" else None
    return {"document": doc["key"], "condition": arm, **selected,
            "original_tokens": original_tokens, "context_tokens": n,
            "retention": n / original_tokens if n is not None else None}


def q8_assignment(keys, hypotheses, seed):
    """Parameterize only the assignment RNG. Preserve the frozen seed-42 module."""
    docs, ids = sorted(keys), list(hypotheses)
    if not docs or len(docs) != len(set(docs)) or len(ids) != 17:
        raise ValueError("Q8 needs unique documents and 17 hypotheses.")
    rng = random.Random(seed)
    rng.shuffle(docs)
    selected = {}
    for start in range(0, len(docs), 17):
        cycle = rng.sample(ids, 17) * 2
        for offset, key in enumerate(docs[start:start + 17]):
            first = (offset * 8) % 17
            shown = set(cycle[first:first + 8])
            selected[key] = [hid for hid in ids if hid in shown]
    counts = Counter(hid for shown in selected.values() for hid in shown)
    return {"seed": seed, "algorithm": "shuffled_document_blocks_and_hypothesis_cycles_v1",
            "hypothesis_order": ids, "shown_per_document": 8,
            "by_document": dict(sorted(selected.items())),
            "exposure_counts": {h: {"shown": counts[h], "omitted": len(docs) - counts[h]} for h in ids}}


def choose_documents(docs, sizes, count, dev):
    if not 1 <= count <= len(docs):
        raise ValueError(f"Select 1 to {len(docs)} documents.")
    if count == len(docs):
        return docs
    if dev:
        ordered = sorted(docs, key=lambda d: (sizes[d["key"]], d["key"]))
        if count == 1:
            return ordered[-1:]
        return [ordered[round(i * (len(docs) - 1) / (count - 1))] for i in range(count)]
    order = list(range(len(docs)))
    random.Random(42).shuffle(order)
    return [docs[i] for i in sorted(order[:count])]


def length_match(left, right, tolerance):
    for key in ("document", "original_tokens", "cap_tokens", "pair_target_tokens",
                "budget_tokens", "unavailable_reason"):
        if left[key] != right[key]:
            raise ValueError(f"Pair mismatch: {key}")
    target = left["pair_target_tokens"]
    a, b = left["context_tokens"], right["context_tokens"]
    reason = left["unavailable_reason"]
    gap = abs(a - b) if a is not None and b is not None else None
    if reason is None:
        if target is None or target <= 0 or gap is None or max(a, b) > target:
            raise ValueError("Invalid paired target or context length.")
        if not min(a, b):
            reason = "no_unit_fits"
        elif min(a, b) * 100 < (100 - tolerance) * target or gap * 100 > tolerance * target:
            reason = "outside_tolerance"
    return {"original_tokens": left["original_tokens"], "cap_tokens": left["cap_tokens"],
            "candidate_q0": left["candidate_tokens"], "candidate_q17": right["candidate_tokens"],
            "pair_target_tokens": target, "tokens_q0": a, "tokens_q17": b,
            "gap_tokens": gap, "gap_over_target": gap / target if target and gap is not None else None,
            "matched": reason is None, "reason": reason}
