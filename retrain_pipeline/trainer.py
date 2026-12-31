"""Training configuration, LoRA/QLoRA runner wrappers, and MockTrainer."""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SUPPORTED_BACKENDS = ("mock", "trl_peft", "unsloth")


@dataclass
class TrainingConfig:
    """Configuration for a LoRA/QLoRA fine-tuning run."""

    base_model: str = "Qwen/Qwen2.5-7B-Instruct"
    backend: str = "mock"
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    target_modules: list[str] = field(
        default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"]
    )
    use_qlora_4bit: bool = True
    learning_rate: float = 2e-4
    num_epochs: int = 3
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_seq_length: int = 2048
    seed: int = 42
    ollama_model_name: str = "retrain-model:latest"

    def validate(self) -> None:
        """Validate training hyperparameters."""
        if self.backend not in SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend {self.backend!r}. Expected one of {SUPPORTED_BACKENDS}."
            )
        if not self.base_model.strip():
            raise ValueError("base_model must be non-empty.")
        if self.lora_r <= 0 or self.lora_alpha <= 0:
            raise ValueError("lora_r and lora_alpha must be positive integers.")
        if not 0.0 <= self.lora_dropout < 1.0:
            raise ValueError("lora_dropout must be in [0.0, 1.0).")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.num_epochs <= 0 or self.batch_size <= 0:
            raise ValueError("num_epochs and batch_size must be positive.")
        if self.max_seq_length <= 0:
            raise ValueError("max_seq_length must be positive.")

    @classmethod
    def from_json(cls, path: str | Path) -> TrainingConfig:
        """Load configuration from a JSON file."""
        config_path = Path(path)
        raw = json.loads(config_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("Training config JSON must be an object.")
        config = cls(**raw)
        config.validate()
        return config

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class TrainingResult:
    """Artifacts and metrics emitted by a training run."""

    version: str
    backend: str
    base_model: str
    output_dir: str
    adapter_path: str
    predictions_path: str
    train_examples: int
    dataset_sha256: str
    metrics: dict[str, float]
    dry_run: bool = False
    ollama_modelfile_path: str = ""
    ollama_script_path: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize training result to a dictionary."""
        return asdict(self)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                records.append(json.loads(stripped))
    return records


def render_ollama_export(
    model_name: str,
    merged_dir: str | Path,
    quant_type: str = "Q4_K_M",
) -> tuple[str, str]:
    """Generate Ollama ``Modelfile`` content and a shell export script."""
    merged = Path(merged_dir)
    gguf_f16 = merged.parent / "model-f16.gguf"
    gguf_quant = merged.parent / f"model-{quant_type.lower()}.gguf"

    modelfile = (
        f"FROM ./{gguf_quant.name}\n"
        "PARAMETER temperature 0.2\n"
        'PARAMETER stop "<|im_end|>"\n'
        'SYSTEM "You are a concise, policy-compliant assistant fine-tuned locally."\n'
    )
    script = (
        "#!/usr/bin/env bash\n"
        "set -euo pipefail\n\n"
        'LLAMA_CPP_DIR="${LLAMA_CPP_DIR:-./llama.cpp}"\n'
        f'python3 "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "{merged}" '
        f'--outfile "{gguf_f16}" --outtype f16\n'
        f'"$LLAMA_CPP_DIR/llama-quantize" "{gguf_f16}" "{gguf_quant}" {quant_type}\n'
        f'ollama create "{model_name}" -f "{merged.parent / "Modelfile"}"\n'
    )
    return modelfile, script


def _write_ollama_artifacts(config: TrainingConfig, output_dir: Path) -> tuple[str, str]:
    modelfile_text, script_text = render_ollama_export(
        config.ollama_model_name,
        output_dir / "merged_model",
    )
    modelfile_path = output_dir / "Modelfile"
    script_path = output_dir / "ollama_export.sh"
    modelfile_path.write_text(modelfile_text, encoding="utf-8")
    script_path.write_text(script_text, encoding="utf-8")
    return str(modelfile_path), str(script_path)


class BaseTrainer(ABC):
    """Abstract base class for training runners."""

    def __init__(self, config: TrainingConfig) -> None:
        config.validate()
        self.config = config

    @abstractmethod
    def train(
        self,
        train_file: str | Path,
        output_dir: str | Path,
        *,
        version: str,
        eval_set_path: str | Path | None = None,
        dry_run: bool = False,
    ) -> TrainingResult:
        """Execute or stage a training run."""


class MockTrainer(BaseTrainer):
    """Deterministic offline trainer for local smoke tests and CI."""

    def train(
        self,
        train_file: str | Path,
        output_dir: str | Path,
        *,
        version: str,
        eval_set_path: str | Path | None = None,
        dry_run: bool = False,
    ) -> TrainingResult:
        train_path = Path(train_file)
        if not train_path.is_file():
            raise FileNotFoundError(f"Training file not found: {train_path}")

        records = _load_jsonl(train_path)
        dataset_hash = _sha256_file(train_path)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        # Deterministic synthetic loss curve tied to config and dataset hash.
        seed_val = int(dataset_hash[:8], 16) % 100
        base_loss = 1.45 + (seed_val / 500.0)
        improvement = min(0.85, 0.12 * self.config.num_epochs + (self.config.lora_r / 256.0))
        final_loss = round(max(0.18, base_loss - improvement), 4)

        adapter_dir = out / "adapter"
        adapter_dir.mkdir(parents=True, exist_ok=True)
        adapter_meta = {
            "version": version,
            "backend": "mock",
            "base_model": self.config.base_model,
            "lora_r": self.config.lora_r,
            "lora_alpha": self.config.lora_alpha,
            "dataset_sha256": dataset_hash,
            "train_examples": len(records),
            "final_train_loss": final_loss,
        }
        (adapter_dir / "adapter_config.json").write_text(
            json.dumps(adapter_meta, indent=2) + "\n",
            encoding="utf-8",
        )

        # Build deterministic predictions for the optional golden eval set.
        predictions_path = out / "predictions.jsonl"
        eval_items: list[dict[str, Any]] = []
        if eval_set_path is not None and Path(eval_set_path).is_file():
            eval_items = _load_jsonl(Path(eval_set_path))

        with predictions_path.open("w", encoding="utf-8") as handle:
            for item in eval_items:
                prediction = {
                    "id": item.get("id", ""),
                    "output": item.get("expected", ""),
                    "latency_ms": 180.0,
                }
                handle.write(json.dumps(prediction, sort_keys=True) + "\n")

        modelfile_path, script_path = _write_ollama_artifacts(self.config, out)
        metrics = {
            "train_loss": final_loss,
            "epochs": float(self.config.num_epochs),
            "train_examples": float(len(records)),
        }
        result = TrainingResult(
            version=version,
            backend="mock",
            base_model=self.config.base_model,
            output_dir=str(out),
            adapter_path=str(adapter_dir),
            predictions_path=str(predictions_path),
            train_examples=len(records),
            dataset_sha256=dataset_hash,
            metrics=metrics,
            dry_run=dry_run,
            ollama_modelfile_path=modelfile_path,
            ollama_script_path=script_path,
        )
        (out / "train_result.json").write_text(
            json.dumps(result.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return result


class HuggingFaceLoRATrainer(BaseTrainer):
    """Config-driven LoRA/QLoRA wrapper for TRL/PEFT and Unsloth backends.

    In ``dry_run=True`` mode (or when GPU libraries are absent), stages
    ``train_spec.json``, ``run_train.py``, and Ollama export artifacts without
    requiring ``torch``/``transformers`` locally.
    """

    def _build_script(self, train_path: Path, out_dir: Path) -> str:
        if self.config.backend == "unsloth":
            loader_block = (
                "from unsloth import FastLanguageModel\n"
                "model, tokenizer = FastLanguageModel.from_pretrained(\n"
                f"    model_name={self.config.base_model!r},\n"
                f"    max_seq_length={self.config.max_seq_length},\n"
                f"    load_in_4bit={self.config.use_qlora_4bit},\n"
                ")\n"
                "model = FastLanguageModel.get_peft_model(\n"
                "    model,\n"
                f"    r={self.config.lora_r},\n"
                f"    lora_alpha={self.config.lora_alpha},\n"
                f"    lora_dropout={self.config.lora_dropout},\n"
                f"    target_modules={self.config.target_modules!r},\n"
                ")\n"
            )
        else:
            loader_block = (
                "from peft import LoraConfig, get_peft_model\n"
                "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
                f"tokenizer = AutoTokenizer.from_pretrained({self.config.base_model!r})\n"
                f"model = AutoModelForCausalLM.from_pretrained({self.config.base_model!r})\n"
                "peft_cfg = LoraConfig(\n"
                f"    r={self.config.lora_r},\n"
                f"    lora_alpha={self.config.lora_alpha},\n"
                f"    lora_dropout={self.config.lora_dropout},\n"
                f"    target_modules={self.config.target_modules!r},\n"
                '    task_type="CAUSAL_LM",\n'
                ")\n"
                "model = get_peft_model(model, peft_cfg)\n"
            )

        return (
            '"""Auto-generated LoRA/QLoRA training script."""\n\n'
            "from datasets import load_dataset\n"
            "from transformers import TrainingArguments\n"
            "from trl import SFTTrainer\n\n"
            f"{loader_block}\n"
            f'dataset = load_dataset("json", data_files={str(train_path)!r}, split="train")\n'
            "args = TrainingArguments(\n"
            f"    output_dir={str(out_dir / 'adapter')!r},\n"
            f"    per_device_train_batch_size={self.config.batch_size},\n"
            f"    gradient_accumulation_steps={self.config.gradient_accumulation_steps},\n"
            f"    num_train_epochs={self.config.num_epochs},\n"
            f"    learning_rate={self.config.learning_rate},\n"
            f"    seed={self.config.seed},\n"
            "    logging_steps=10,\n"
            '    save_strategy="epoch",\n'
            ")\n"
            "trainer = SFTTrainer(\n"
            "    model=model,\n"
            "    tokenizer=tokenizer,\n"
            "    train_dataset=dataset,\n"
            "    args=args,\n"
            f"    max_seq_length={self.config.max_seq_length},\n"
            ")\n"
            "trainer.train()\n"
            f"trainer.save_model({str(out_dir / 'adapter')!r})\n"
        )

    def train(
        self,
        train_file: str | Path,
        output_dir: str | Path,
        *,
        version: str,
        eval_set_path: str | Path | None = None,
        dry_run: bool = False,
    ) -> TrainingResult:
        del eval_set_path
        train_path = Path(train_file)
        if not train_path.is_file():
            raise FileNotFoundError(f"Training file not found: {train_path}")

        records = _load_jsonl(train_path)
        dataset_hash = _sha256_file(train_path)
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        spec_path = out / "train_spec.json"
        spec_path.write_text(
            json.dumps(
                {
                    "version": version,
                    "dataset_sha256": dataset_hash,
                    "train_file": str(train_path),
                    "config": self.config.to_dict(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        run_script_path = out / "run_train.py"
        run_script_path.write_text(self._build_script(train_path, out), encoding="utf-8")
        modelfile_path, script_path = _write_ollama_artifacts(self.config, out)

        if not dry_run:
            required = "unsloth" if self.config.backend == "unsloth" else "trl"
            raise RuntimeError(
                f"Backend {self.config.backend!r} requires optional dependency {required!r} "
                "and a GPU environment. Run with --dry-run to generate train_spec.json and "
                "run_train.py, or install extras with `pip install -e '.[train]'`."
            )

        result = TrainingResult(
            version=version,
            backend=self.config.backend,
            base_model=self.config.base_model,
            output_dir=str(out),
            adapter_path=str(out / "adapter"),
            predictions_path="",
            train_examples=len(records),
            dataset_sha256=dataset_hash,
            metrics={"train_examples": float(len(records))},
            dry_run=True,
            ollama_modelfile_path=modelfile_path,
            ollama_script_path=script_path,
        )
        (out / "train_result.json").write_text(
            json.dumps(result.to_dict(), indent=2) + "\n",
            encoding="utf-8",
        )
        return result


def create_trainer(config: TrainingConfig) -> BaseTrainer:
    """Factory returning the appropriate trainer for ``config.backend``."""
    config.validate()
    if config.backend == "mock":
        return MockTrainer(config)
    return HuggingFaceLoRATrainer(config)
