import json
import tempfile
import unittest
from pathlib import Path

from .bucket_skills import bucket_messages, recover_selection
from .l1_support import checked_record, selection_format


class L1RecoveryTests(unittest.TestCase):
    def setUp(self):
        self.bucket = {"id": "B1", "event": {"tool": "inspect"}, "effect": {},
                       "evidence": [{"condition": {"a": 0, "b": 1, "c": v}} for v in (2, 3)]}
        self.system = {"role": "system", "content": "Public task"}
        self.metadata = {"phase": "bucket_skill", "bucket": "B1"}

    def test_only_supported_ids_are_deduplicated_in_original_order(self):
        def check(ids):
            return checked_record(self.bucket, json.dumps({"draft": "Observed.", "condition_ids": ids}))

        result = check(["f2v1", "f1v1", "f2v1"])
        self.assertEqual(result["condition_ids"], ["f2v1", "f1v1"])
        for invalid in ("f3v1", "nonexistent", {}):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                check(["f2v1", "f2v1", invalid])

    def test_resume_uses_only_complete_matching_responses(self):
        fmt = selection_format(self.bucket)
        messages = bucket_messages(self.system, self.bucket)
        compact = bucket_messages(self.system, self.bucket, common_only=True)
        payload = json.loads(compact[-1]["content"].rsplit("\n\n", 1)[1])
        self.assertEqual(payload["evidence"], self.bucket["evidence"])
        self.assertEqual([f["field"] for f in payload["condition_statistics"]["fields"]], ["a", "b"])
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)

            def save_attempt(n, finish, prompt):
                call = folder / f"attempt-{n}/calls/000001"
                call.mkdir(parents=True)
                files = {"CALL_STATE.json": {"status": "response_saved", "metadata": self.metadata,
                                             "finish_reason": finish, "thinking_closed": True},
                         "request.json": {"model": "test", "messages": prompt, "response_format": fmt},
                         "final.txt": {"draft": "Observed.", "condition_ids": ["f2v1", "f2v1"]}}
                for name, value in files.items():
                    (call / name).write_text(json.dumps(value), encoding="utf-8")

            def recover():
                return recover_selection(folder, self.bucket, self.system, "test", self.metadata, fmt)

            save_attempt(2, "length", messages)
            save_attempt(3, "stop", [])
            self.assertEqual(recover(), (None, True))
            save_attempt(1, "stop", messages)
            result, _ = recover()
            self.assertEqual(result["attempt"], "attempt-1")
            self.assertEqual(result["condition_ids"], ["f2v1"])
            save_attempt(4, "stop", compact)
            result, _ = recover()
            self.assertEqual(result["attempt"], "attempt-4")
            self.assertTrue(result["common_only"])
