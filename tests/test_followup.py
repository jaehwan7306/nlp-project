"""No GPU, weights or real inference. Exercise the new CLI on a synthetic contract."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from contract_experiment.storage import read_csv, read_json, read_jsonl
from followup import runner
from followup.state import budget_policy
from followup.analysis import evidence
from followup.protocol import (
    BUDGET_ARMS, length_match, measure_selection, pack, pack_pair, parse_selection,
    q8_assignment, ranking_messages,
)
from question_subset.assignment import balanced_assignment


class Characters:
    def encode(self, text, add_special_tokens=False):
        return list(text)


def fixture():
    text = "aa\n\n12345678\n\nbc"
    hypotheses = {f"h{i}": f"CLAIM{i}" for i in range(17)}
    doc = {"text": text, "key": "test:example", "annotations": {
        h: {"choice": "Entailment", "spans": [0]} for h in hypotheses},
        "spans": [[0, 2]], "units": [
            {"id": i, "start": a, "end": b, "text": text[a:b]}
            for i, a, b in [(1, 0, 2), (2, 4, 12), (3, 14, 16)]]}
    return {"documents": [doc], "hypotheses": hypotheses}


class FakeModel:
    calls = []

    def __init__(self, config, lock, role):
        self.role = role
        self.details = {"role": role, "load_seconds": 0.0}

    def generate(self, messages):
        self.calls.append(self.role)
        prompt = messages[1]["content"]
        text = "Entailment" if self.role == "judge" else "[3,2,1]"
        if self.role == "compressor" and "CLAIM0" in prompt and "prioritize obligations" in prompt:
            text = "invalid"
        return {"text": text, "cap_reached": False, "stop_reason": "eos"}

    def close(self):
        pass


class FollowupTests(unittest.TestCase):
    def pair(self, left, right, percent=38):
        doc = fixture()["documents"][0]
        sel = {(doc["key"], arm): measure_selection(doc, arm, text, Characters())
               for arm, text in zip(BUDGET_ARMS[:2], (left, right))}
        return pack_pair(doc, "extractive_general", sel, Characters(), len(doc["text"]), percent)

    def test_rank_packing_skips_oversize_then_restores_order(self):
        doc = fixture()["documents"][0]
        units = doc["units"]
        def fitted(raw, limit):
            selection = measure_selection(doc, BUDGET_ARMS[0], raw, Characters())
            return {**selection, **pack(selection, units, Characters(), limit)}
        ctx = fitted("[3, 2, 3, 1]", 6)
        self.assertEqual(ctx["ranked_ids"], [3, 2, 1])
        self.assertEqual(ctx["kept_by_importance"], [3, 1])
        self.assertTrue(ctx["duplicate_ids"])
        self.assertEqual(ctx["text"], "aa\n\nbc")
        self.assertEqual(ctx["selected_ids"], [1, 3])
        self.assertEqual(ctx["source_ranges"], [[0, 2], [14, 16]])
        self.assertEqual(fitted("[3,2,1]", 5)["text"], "bc")
        self.assertTrue(fitted("[2]", 5)["no_unit_fits"])
        for raw in ("[false]", "[0]", "[4]", "[1.0]", "[1", "note [3]", '["ID 3"]', '["[4]"]', "[[1]]"):
            self.assertEqual(fitted(raw, 6)["status"], "compression_failed")

    def test_id_normalization_is_lossless_and_ordered(self):
        units = fixture()["documents"][0]["units"]
        value = parse_selection('["[3]", "2", 3, 1]', units)
        self.assertEqual(value["normalized_ids"], [3, 2, 3, 1])
        self.assertEqual(value["ranked_ids"], [3, 2, 1])
        self.assertEqual(value["normalized_count"], 2)
        self.assertTrue(value["duplicate_ids"])
        self.assertFalse(value["ascending_ids"])
        self.assertTrue(parse_selection('```json\n["1", "[3]"]\n```', units)["ascending_ids"])
        self.assertIsNone(parse_selection("[]", units)["ascending_ids"])
        self.assertEqual(parse_selection('["1"]', units, False)["error"], "invalid_unit_ids")

    def test_pair_uses_shorter_selection_or_common_cap(self):
        left, right = self.pair("[3,2,1]", "[1]")
        self.assertEqual([left["candidate_tokens"], right["candidate_tokens"]], [16, 2])
        self.assertEqual(left["cap_tokens"], 6)
        self.assertEqual(left["pair_target_tokens"], 2)
        self.assertEqual(left["selected_ids"], [3])
        self.assertTrue(length_match(left, right, 5)["matched"])
        left, right = self.pair("[1,3,2]", "[3,2,1]")
        self.assertEqual(left["pair_target_tokens"], 6)
        self.assertTrue(length_match(left, right, 5)["matched"])
        left, right = self.pair("[2]", "[1]")
        self.assertEqual(length_match(left, right, 5)["reason"], "no_unit_fits")

    def test_invalid_or_empty_partner_never_forces_zero(self):
        for raw, err, size in [("[]", "empty_selection", 0), ("[8]", "compression_failed", None)]:
            left, right = self.pair(raw, "[3,1]")
            self.assertIsNone(left["pair_target_tokens"])
            self.assertEqual(left["context_tokens"], size)
            self.assertEqual(right["context_tokens"], 6)
            self.assertEqual(length_match(left, right, 5)["reason"], err)
            self.assertFalse(length_match(left, right, 5)["matched"])

    def test_budget_and_gold_never_in_rank_prompt(self):
        data = fixture()
        prompts = [ranking_messages(a, data["documents"][0]["units"], data["hypotheses"])[1]["content"]
                   for a in BUDGET_ARMS]
        for i, prompt in enumerate(prompts):
            self.assertEqual(prompt.count("CLAIM"), 17 if i % 2 else 0)
            self.assertEqual("prioritize obligations" in prompt, i >= 2)
            self.assertNotIn("Entailment", prompt)
            self.assertNotIn("%", prompt)
            self.assertNotIn("every unit", prompt)
            self.assertIn("selected unit IDs in descending order", prompt)

    def test_pair_and_evidence_boundaries(self):
        def ctx(n):
            return {"document": "a", "cap_tokens": 100, "budget_tokens": 100, "original_tokens": 334,
                    "pair_target_tokens": 100, "candidate_tokens": 110, "context_tokens": n,
                    "unavailable_reason": None}
        self.assertTrue(length_match(ctx(100), ctx(95), 5)["matched"])
        self.assertFalse(length_match(ctx(94), ctx(94), 5)["matched"])
        with self.assertRaises(ValueError):
            length_match(ctx(103), ctx(98), 5)
        doc = fixture()["documents"][0]
        self.assertEqual(evidence(doc, "h1", [[0, 1], [1, 2]]), 1)
        self.assertEqual(evidence(doc, "h1", [[0, 1], [2, 3]]), 0)
        doc["annotations"]["h1"]["spans"] = []
        self.assertIsNone(evidence(doc, "h1", [[0, 2]]))

    def test_repeat_does_not_change_frozen_assignment(self):
        keys, ids = [f"d{i}" for i in range(119)], fixture()["hypotheses"]
        self.assertEqual(q8_assignment(keys, ids, 42), balanced_assignment(keys, ids))
        for seed in (43, 44):
            assignment = q8_assignment(keys, ids, seed)
            self.assertTrue(all(v == {"shown": 56, "omitted": 63} for v in assignment["exposure_counts"].values()))
            self.assertNotEqual(assignment["by_document"], balanced_assignment(keys, ids)["by_document"])

    def spec(self, mode="test"):
        return {"mode": mode, "conditions": (["original"] if mode == "test" else []) + list(BUDGET_ARMS),
                "compression_arms": list(BUDGET_ARMS), "document_keys": ["test:example"],
                "config": {"analysis": {"bootstrap_repetitions": 10, "bootstrap_seed": 42}},
                "models": {}, "memory": {}, "budget_percent": 38, "tolerance_percent_of_budget": 5,
                "policy": budget_policy({"seed": 42}, 38, 5),
                "original_source": "fresh" if mode == "test" else "not_evaluated",
                "compressions": 4, "judgments": 85 if mode == "test" else 0}

    def test_dev_interruption_before_second_member(self):
        class StopOnce(FakeModel):
            stopped = False

            def generate(self, messages):
                if len(self.calls) == 1 and not self.stopped:
                    StopOnce.stopped = True
                    raise KeyboardInterrupt
                return super().generate(messages)

        with tempfile.TemporaryDirectory() as tmp:
            run = Path(tmp)
            spec = self.spec("dev")
            FakeModel.calls.clear()
            with (patch("followup.runner.plan", return_value=(run, spec, fixture(), None)),
                  patch("followup.runner.load_tokenizer", return_value=Characters()),
                  patch("followup.runner.memory_model", return_value=StopOnce), patch("builtins.print")):
                self.assertEqual(runner.main(["dev"]), 130)
                self.assertEqual(len(read_jsonl(run / "selections.jsonl")), 1)
                self.assertEqual(runner.main(["dev"]), 0)
                self.assertEqual(runner.main(["dev", "--step", "diagnose"]), 0)
            self.assertEqual(FakeModel.calls, ["compressor"] * 4)
            self.assertFalse((run / "predictions.jsonl").exists())
            self.assertTrue((run / "results/ranking_review.md").exists())
            report = read_json(run / "results/diagnostics.json")
            self.assertEqual(report["failed"], 1)
            self.assertFalse(report["numeric_checks_passed"])
            self.assertEqual(len(read_csv(run / "results/length_pairs.csv")), 2)

    def test_restart_and_failure_denominators(self):
        with tempfile.TemporaryDirectory() as tmp:
            run, data = Path(tmp), fixture()
            spec = self.spec()
            FakeModel.calls.clear()
            with (patch("followup.runner.plan", return_value=(run, spec, data, None)),
                  patch("followup.runner.load_tokenizer", return_value=Characters()),
                  patch("followup.runner.memory_model", return_value=FakeModel),
                  patch("followup.analysis.RESULTS", run / "no_historical_outputs_here"), patch("builtins.print")):
                def step(name):
                    runner.stage(runner.parser().parse_args(["test", "--step", name]))
                step("original")
                step("original")
                self.assertEqual(FakeModel.calls.count("judge"), 17)
                step("compress")
                step("compress")
                step("judge")
                step("judge")
                step("analyze")
                self.assertEqual(FakeModel.calls.count("compressor"), 4)
                self.assertEqual(FakeModel.calls.count("judge"), 68)
                self.assertEqual(len(read_jsonl(run / "predictions.jsonl")), 85)
                self.assertEqual(len(read_csv(run / "results/predictions.csv")), 85)
                self.assertEqual(len(read_csv(run / "results/lengths.csv")), 4)
                rates = read_csv(run / "results/metrics.csv")
                self.assertEqual(len(rates), 5)
                self.assertEqual(rates[0]["condition"], "original")
                self.assertEqual(float(rates[4]["invalid_rate"]), 1)
                self.assertEqual(float(rates[4]["accuracy"]), 0)
                rows = read_csv(run / "results/question_effects.csv")
                self.assertEqual(len(rows), 3)
                self.assertEqual(float(rows[-1]["accuracy_delta"]), -1)
                spec["budget_percent"] = 40
                with self.assertRaisesRegex(ValueError, "Cannot mix"):
                    step("compress")

    def test_default_test_uses_fresh_original_before_compression(self):
        with patch("followup.runner.subprocess.run") as call:
            call.return_value.returncode = 0
            self.assertEqual(runner.main(["test"]), 0)
            self.assertEqual([args.args[0][-1] for args in call.call_args_list],
                             ["original", "compress", "judge", "analyze"])
