"""End-to-end CLI smoke tests."""

from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path

from retrain_pipeline.cli import main

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestCLI(unittest.TestCase):
    def test_end_to_end_run_status_and_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            registry_path = root / "registry.json"
            raw_path = REPO_ROOT / "examples" / "raw_feedback.jsonl"
            eval_path = REPO_ROOT / "examples" / "golden_eval.jsonl"
            config_path = REPO_ROOT / "examples" / "train_config.json"

            # First end-to-end run promotes v1.
            buf1 = io.StringIO()
            with contextlib.redirect_stdout(buf1):
                code1 = main(
                    [
                        "run",
                        "--raw",
                        str(raw_path),
                        "--eval-set",
                        str(eval_path),
                        "--config",
                        str(config_path),
                        "--workdir",
                        str(root / "work1"),
                        "--registry",
                        str(registry_path),
                        "--version",
                        "v1",
                        "--backend",
                        "mock",
                        "--auto-promote",
                    ]
                )
            self.assertEqual(code1, 0)
            out1 = json.loads(buf1.getvalue())
            self.assertTrue(out1["promoted"])
            self.assertEqual(out1["active_version"], "v1")

            # Second end-to-end run promotes v2.
            buf2 = io.StringIO()
            with contextlib.redirect_stdout(buf2):
                code2 = main(
                    [
                        "run",
                        "--raw",
                        str(raw_path),
                        "--eval-set",
                        str(eval_path),
                        "--config",
                        str(config_path),
                        "--workdir",
                        str(root / "work2"),
                        "--registry",
                        str(registry_path),
                        "--version",
                        "v2",
                        "--backend",
                        "mock",
                        "--auto-promote",
                    ]
                )
            self.assertEqual(code2, 0)
            out2 = json.loads(buf2.getvalue())
            self.assertEqual(out2["active_version"], "v2")

            # Roll back from v2 to v1 via CLI.
            buf3 = io.StringIO()
            with contextlib.redirect_stdout(buf3):
                code3 = main(["rollback", "--registry", str(registry_path)])
            self.assertEqual(code3, 0)
            self.assertEqual(json.loads(buf3.getvalue())["version"], "v1")


if __name__ == "__main__":
    unittest.main()
