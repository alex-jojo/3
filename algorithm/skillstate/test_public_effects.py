"""Regression tests for projection, bucket grouping and channel-aware replay."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

from .bucket_skills import build_tasks
from .effect_buckets import for_family, group, observed_effect
from .l2_refinement import assess_record, prepare, scoped_policy_schema, validate_policy, verify
from .public_steps import extract_steps
from .state_diff import diff
from jsonschema import Draft7Validator


def record(row):
    return {"source": row, "condition": row["condition"], "record_id": row["action_id"],
            "effect": observed_effect(row)}


def assess(row, prediction):
    rule = {"id": "r1", "result": {"fixed": prediction}}
    return assess_record(record(row), [rule], {"r1": {"applies": "yes", "reason": "Applicable"}}, {"r1": set()})


def project(family, iid, events):
    return list(extract_steps(family, iid, "case", events))


class PublicEffectsTests(unittest.TestCase):
    def test_complete_partial_null_and_escaped_paths(self):
        old = {"a/b": None, "x": {"old": False}, "~": 0}
        new = {"a/b": False, "x": {"new": None}, "~": 0}
        full = diff(old, new, before_complete=True, after_complete=True)
        partial = diff(old, new)
        self.assertEqual([(e["path"], e["op"]) for e in full], [
            ("/a~1b", "changed"), ("/x/new", "added"), ("/x/old", "removed"), ("/~0", "unchanged")])
        self.assertEqual([e["op"] for e in partial], ["changed", "missing_before", "missing_after", "unchanged"])
        self.assertEqual(diff({"temperature": 20}, {"temperature": 21})[0]["after"], 21)

    def test_set_and_sequence_order_and_duplicates(self):
        old, new = {"items": ["a", "b", "a"]}, {"items": ["b", "a"]}
        self.assertEqual(diff(old, new, types={"/items": "set"}), [{"path": "/items", "op": "unchanged"}])
        self.assertEqual([e["op"] for e in diff(old, new)], ["changed", "changed", "removed"])
        self.assertEqual(diff(["A"], [], types={"": "set"}), [{"path": "", "op": "removed", "before": "A"}])

    def test_missing_inventory_and_reward(self):
        row, = project("multi_select", "GB01", {"initial": {"box": ["A"]},
            "step/1": {"action": {"tool": "pack"}, "observation": {"reward": 1}}})
        self.assertEqual(row["state_diff"], [{"path": "/box", "op": "missing_after", "before": ["A"]}])
        result = assess(row, {"feedback": {"kind": "feedback", "value": {"reward": 1}}})
        self.assertEqual(result["verdict"], "support")
        self.assertEqual(result["channels"], {"state": "unknown", "observations": "unknown", "feedback": "support"})

    def test_read_then_change_and_terminal_timing(self):
        def receipt(items):
            return {"observation": {"available_outputs": items}}
        rows = project("dependency", "W01", {"initial": {}, "step/1": {"action": {"name": "inspect"},
            "observation": receipt(["A"])}, "step/2": {"action": {"name": "process"},
            "observation": receipt([])}, "terminal": {"task_success": True}})
        self.assertFalse(rows[0]["state_diff"])
        self.assertEqual(rows[0]["observations"]["available_outputs"], ["A"])
        self.assertFalse(rows[0]["feedback"])
        self.assertEqual(rows[1]["state_diff"], [{"path": "/available_outputs", "op": "removed", "before": "A"}])
        self.assertEqual(rows[1]["feedback"]["terminal.terminal"], {"task_success": True})

    def test_bucket_key_excludes_unchanged_values_and_preserves_members(self):
        rows = []
        for i, before in enumerate(("00", "01")):
            rows.extend(extract_steps("state_prediction", "P01", str(i), {
                "step/1": {"action": {"button": "A"}, "before": {"colors": before},
                           "after": {"colors": "1" + before[1]}}}))
        tasks = build_tasks(group(rows), "P01")
        self.assertEqual(len(tasks), 1)
        self.assertEqual(len(tasks[0]["evidence"]), 2)
        self.assertEqual(tasks[0]["effect"]["state"]["changes"][0]["path"], "/colors/0")

    def test_duplicate_instance_names_are_scoped(self):
        rows = [project(f, "R01", {"step/1": {"action": {"name": "run"}, "reward": 0}})[0]
                for f in ("dependency", "state_prediction")]
        data = group(rows)
        self.assertEqual(set(data["instances"]), {"dependency/R01", "state_prediction/R01"})
        for family in ("dependency", "state_prediction"):
            self.assertEqual(len(build_tasks(for_family(data, family), "R01")), 1)
        with self.assertRaisesRegex(ValueError, "Duplicate step"):
            group(rows + rows[:1])

    def test_visible_and_unobserved_channels_scored_independently(self):
        row, = project("multi_select", "GB01", {"initial": {"box": [], "calls_left": 2},
            "step/1": {"action": {"tool": "pack"}, "observation": {"box": ["A"], "reward": 1}}})
        prediction = observed_effect(row)
        prediction["state"]["changes"].append({"path": "/calls_left", "op": "changed", "before": 2, "after": 1})
        prediction["feedback"]["value"] = {"reward": 0}
        verdict = assess(row, prediction)
        self.assertEqual(verdict["channels"]["state"], "support")
        self.assertEqual(verdict["channels"]["feedback"], "conflict")
        self.assertEqual(verdict["verdict"], "conflict")

    def test_synthesis_entry_point_consumes_public_buckets(self):
        from .synthesize_skills import run_instance
        rows = project("state_prediction", "R01", {
            "step/1": {"key": "K1", "before": ["AB"], "after": ["AB", "BD"]}})
        data = group(rows)
        rule = {"id": "r", "when": "AB is present", "event": {"key": "K1"},
                "result": {"fixed": observed_effect(rows[0])}, "supporting_buckets": ["R01-001"],
                "contrast_buckets": [], "overrides": []}
        class Model:
            settings = SimpleNamespace(extraction_tokens=2048)
            def generate(self, messages, budget, metadata, **options):
                phase = metadata["phase"]
                if phase == "bucket_skill":
                    value = {"draft": "One observed transition.", "condition_ids": []}
                elif phase == "propose":
                    value = {"rules": [rule], "unresolved": []}
                else:
                    value = {"r1": {"applies": "yes", "reason": "AB is present."}}
                return SimpleNamespace(skill=lambda: json.dumps(value))
        with TemporaryDirectory() as folder:
            root = Path(folder)
            buckets = root / "buckets.json"
            buckets.write_text(json.dumps(data), encoding="utf-8")
            args = SimpleNamespace(buckets=buckets, output=root, l1_root=None, workers=1, gpu=0,
                                   max_reflections=0)
            inputs = SimpleNamespace(family="state_prediction", pyramid_context="Public rail task")
            run_instance(inputs, "R01", args, lambda path: Model())
            output = root / "L2" / "state_prediction" / "R01"
            self.assertTrue((output / "SKILL.md").is_file())
            report = json.loads((output / "round-0/verification.json").read_bytes())
            self.assertEqual(report["channel_counts"]["state"]["support"], 1)

    def test_label_replay_from_v3_buckets_hides_submitted_label(self):
        rows = project("boolean", "MX01", {"input": {"text": "example"}, "submitted": "labelA",
                                            "feedback": {"correct": True}})
        data = group(rows)
        tasks = build_tasks(data, "MX01")
        cards, _, records = prepare([{"bucket": tasks[0], "skill": "Evidence"}], data, "MX01")
        policy = {"rules": [{"id": "r", "when": "Observed input", "result": {"choose": "labelA"},
                   "event": {"submitted": "*"}, "supporting_buckets": [tasks[0]["id"]],
                   "contrast_buckets": [], "overrides": []}], "unresolved": []}
        Draft7Validator(scoped_policy_schema(cards)).validate(policy)
        validate_policy(policy, cards)
        test = self
        class Judge:
            settings = SimpleNamespace(extraction_tokens=128)
            def generate(self, messages, *args, **kwargs):
                payload = json.loads(messages[-1]["content"].rsplit("\n\n", 1)[1])
                test.assertNotIn("event", payload)
                test.assertNotIn("labelA", json.dumps(payload))
                return SimpleNamespace(skill=lambda: '{"r1":{"applies":"yes","reason":"matches"}}')
        with TemporaryDirectory() as folder:
            report = verify("", policy, records, lambda path: Judge(), Path(folder), "MX01", 1)
        self.assertEqual(report["counts"]["support"], 1)
        self.assertEqual(report["channel_counts"]["state"]["unknown"], 1)
