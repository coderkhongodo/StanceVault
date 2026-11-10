"""Exercise every revision configuration offline using a tiny random BERT.

These outputs are software checks, never manuscript performance evidence.
The smoke uses two synthetic target fixtures with all three stance classes.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from bird_stance.utils.config import load_config  # noqa: E402
from explore.train import run_one  # noqa: E402


def tiny_backbone(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "a", "is",
                  "not", "target", "favor", "against", "none"]
    (path / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True)
    tokenizer.save_pretrained(path)
    torch.manual_seed(12)
    model = BertModel(BertConfig(
        vocab_size=len(vocabulary), hidden_size=24, num_hidden_layers=2,
        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64,
    ))
    model.save_pretrained(path)


def tiny_data(path: Path) -> None:
    # discover_tasks requires all ten slots, although smoke learns only two.
    for task in range(1, 11):
        directory = path / "s1" / "x" / f"target_{task}"
        directory.mkdir(parents=True, exist_ok=True)
        for split in ("train", "dev", "test"):
            rows = [dict(target=f"target {task}", text=f"the target is {label.lower()} {i}",
                         label=label) for i in range(2) for label in ("FAVOR", "AGAINST", "NONE")]
            (directory / f"{split}.json").write_text(json.dumps(rows), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Only specified experiment IDs")
    args = parser.parse_args()
    torch.set_num_threads(1)
    manifest = json.loads((ROOT / "explore/manifest.json").read_text(encoding="utf-8"))
    entries = manifest["experiments"]
    if args.only:
        unknown = set(args.only) - {entry["id"] for entry in entries}
        if unknown:
            raise SystemExit(f"Unknown IDs: {sorted(unknown)}")
        entries = [entry for entry in entries if entry["id"] in args.only]
    out = ROOT / "explore/outputs/smoke"
    tiny_backbone(out / "tiny-bert")
    tiny_data(out / "data")
    results = []
    for entry in entries:
        config = load_config(ROOT / entry["config"])
        config["run"].update(output_root="explore/outputs/smoke/runs", device="cpu",
                             overwrite=True, name="smoke_" + entry["id"])
        config["data"].update(root=str(out / "data"), corpus="x", sequence="s1", max_length=24)
        config["model"].update(backbone=str(out / "tiny-bert"), lora_rank=2,
                               lora_alpha=4.0, contrastive_projection_size=8)
        config["training"].update(batch_size=3, max_epochs=1, max_train_batches=2,
                                  num_workers=0, amp=False)
        config["evaluation"]["max_eval_batches"] = 2
        config["replay"]["samples_per_task"] = 3
        config["explore"].update(smoke=True, max_tasks=2, ewc_fisher_samples=3)
        started = time.perf_counter()
        try:
            result = run_one(config)
            assert result["status"] == "complete" and result["smoke"]
            assert len(result["matrix"]) == 2
            assert result["architecture"]["lora"] == entry["features"]["lora"]
            assert result["architecture"]["replay"] == entry["features"]["replay"]
            assert (result["memory"]["size"] > 0) == entry["features"]["replay"]
            assert result["summary"]["final_pooled_macro_f1_pct"] >= 0
            results.append(dict(experiment=entry["id"], state="passed",
                                seconds=time.perf_counter() - started))
        except Exception as exc:
            results.append(dict(experiment=entry["id"], state="failed", error=repr(exc)))
    payload = dict(purpose="OFFLINE SOFTWARE VALIDATION ONLY; random tiny BERT, synthetic fixtures",
                   all_passed=all(row["state"] == "passed" for row in results), runs=results)
    (out / "validation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    if not payload["all_passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
