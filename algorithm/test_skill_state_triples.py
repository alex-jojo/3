"""Offline regressions for trajectory grouping, citations, and the triples CLI."""
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from skill_experiments import bool_skills, family_skills
from skill_experiments.model import Generation, Settings
from .skill_state_triples import timeline, validate


def field(text, *refs):
    return {"text": text, "refs": list(refs)}


class TripleTests(unittest.TestCase):
    def test_grouped_board_clicks_and_terminal_check(self):
        trace = timeline({
            "step/1": {"before": {"colors": "000000000"}, "button": "G", "after": {"colors": "000000110"}},
            "step/2": {"before": {"colors": "000000110"}, "button": "H", "after": {"colors": "000000110"}},
            "end_action": {"name": "automatic_goal_check"}, "terminal_reward": 1,
        }, instance="P01")
        result = "step/1 [G 0->1, H 0->1]. step/2 [no color changes]."
        clicks = {"condition": field("All cells were zero.", "step/1#before"),
                  "event": field("Clicked G then H.", "step/1", "step/2"),
                  "outcome": field(result, "step/1#after", "step/2#after")}
        check = {"condition": field("G and H were on.", "step/2#after"),
                 "event": field("The environment checked the goal.", "end_action"),
                 "outcome": field("Reward was one.", "terminal_reward")}
        reply = {"triples": [clicks, check]}
        self.assertEqual(validate(reply, trace), [clicks, check])
        for name, bad in [
            ("condition", field("H was on.", "step/1#after")),
            ("event", field("Clicked twice.", "step/2", "step/1")),
            ("outcome", field(result, "terminal_reward")),
            ("outcome", field(result.replace(", H 0->1", ""), "step/1#after", "step/2#after")),
        ]:
            with self.subTest(name=name, bad=bad), self.assertRaises(ValueError):
                validate({"triples": [{**clicks, name: bad}, check]}, trace)
        with self.assertRaisesRegex(ValueError, "final action"):
            validate({"triples": [clicks]}, trace)
        with self.assertRaisesRegex(ValueError, "terminal result"):
            validate({"triples": [clicks, {**check, "outcome": field("Unknown")}]}, trace)

    def test_cli_extracts_only_requested_public_work_order(self):
        triple = {"condition": field("The work order specifies a required output.", "initial"),
                  "event": field("Inspect the work order and perform the operation.", "step/1", "step/2"),
                  "outcome": field("The operation produced an output.", "step/2#observation")}
        finish = {"condition": field("An output was available.", "step/2#observation"),
                  "event": field("Inspect and finish the work order.", "step/3", "step/4"),
                  "outcome": field("The work order succeeded.", "terminal")}
        model = Mock(settings=Settings(), counter=lambda _: 100)
        replies = [{"triples": [triple]}, {"triples": [triple, finish]}]
        model.generate.side_effect = [Generation({}, json.dumps(r), "", True, "stop") for r in replies]
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "result"
            argv = ["family_skills", "dependency", "W01", "extract", "--method", "skill_state_triples",
                    "--case", "R01", "--out", str(out), "--config", "fixture.json"]
            with (patch.object(sys, "argv", argv),
                  patch.object(bool_skills, "extraction_runtime", return_value=({"endpoints": {}}, None, None, None)),
                  patch("skill_experiments.model.RecordedModel", return_value=model)):
                family_skills.main()
            evidence, = (out / "evidence").iterdir()
            self.assertEqual(evidence.name, "R01.json")
            record = json.loads(evidence.read_bytes())
            self.assertEqual(record["triples"], [triple, finish])
            self.assertTrue(record["events"]["terminal"]["task_success"])
            self.assertEqual(json.loads((out / "summary.json").read_bytes())["cases"], {"R01": 2})
            calls = model.generate.call_args_list
            self.assertEqual([c.args[2]["phase"] for c in calls], ["extract_triples/1", "extract_triples/2"])
            self.assertIn("final action", json.loads(calls[1].args[0][-1]["content"])["validation_feedback"])
