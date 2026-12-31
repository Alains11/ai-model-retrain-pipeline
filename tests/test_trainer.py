"""Tests for training configuration, MockTrainer, and dry-run HF wrapper."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from retrain_pipeline.trainer import TrainingConfig, create_trainer, render_ollama_export


class TestTrainer(unittest.TestCase):
    def test_config_validation_rejects_bad_backend(self) -> None:
        cfg = TrainingConfig(backend="unknown")
        with self.assertRaises(ValueError):
            cfg.validate()

    def test_mock_trainer_is_deterministic_and_writes_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_file = root / "train.jsonl"
            eval_file = root / "eval.jsonl"
            train_file.write_text(
                '{"prompt": "hi", "completion": "hello"}\n',
                encoding="utf-8",
            )
            eval_file.write_text(
                '{"id": "e1", "prompt": "hi", "expected": "hello"}\n',
                encoding="utf-8",
            )
            cfg = TrainingConfig(backend="mock", num_epochs=2, lora_r=8)
            trainer = create_trainer(cfg)

            res1 = trainer.train(train_file, root / "run1", version="v1", eval_set_path=eval_file)
            res2 = trainer.train(train_file, root / "run2", version="v1", eval_set_path=eval_file)

            self.assertEqual(res1.metrics["train_loss"], res2.metrics["train_loss"])
            self.assertTrue(Path(res1.adapter_path, "adapter_config.json").is_file())
            self.assertTrue(Path(res1.predictions_path).is_file())
            self.assertTrue(Path(res1.ollama_modelfile_path).is_file())
            self.assertTrue(Path(res1.ollama_script_path).is_file())

    def test_hf_trainer_dry_run_stages_script_and_spec(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train_file = root / "train.jsonl"
            train_file.write_text(
                '{"prompt": "hi", "completion": "hello"}\n',
                encoding="utf-8",
            )
            cfg = TrainingConfig(backend="trl_peft", lora_r=16)
            trainer = create_trainer(cfg)
            result = trainer.train(train_file, root / "hf_out", version="v2", dry_run=True)

            self.assertTrue(result.dry_run)
            spec = json.loads((root / "hf_out" / "train_spec.json").read_text(encoding="utf-8"))
            self.assertEqual(spec["config"]["lora_r"], 16)
            script = (root / "hf_out" / "run_train.py").read_text(encoding="utf-8")
            self.assertIn("SFTTrainer", script)

    def test_ollama_export_renderer(self) -> None:
        modelfile, script = render_ollama_export("custom:v1", "/tmp/merged", quant_type="Q4_K_M")
        self.assertIn("FROM ./model-q4_k_m.gguf", modelfile)
        self.assertIn("ollama create", script)


if __name__ == "__main__":
    unittest.main()
