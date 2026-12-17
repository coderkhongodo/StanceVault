"""Offline software check of every explore_10.12 configuration with a tiny random BERT.

    python3 explore_10.12/smoke.py                       # all configured experiments, CPU, ~minutes
    python3 explore_10.12/smoke.py --only anchor_current_amp olora_nomemory

Outputs go to explore_10.12/outputs/smoke (``smoke: true`` in every metrics.json, for
software validation). These are software checks, never paper evidence.
Synthetic fixtures: ConDoc-like (8 targets) and ConTwitter-like (10 targets) streams with
identical s1/s2/s3 copies, so custom orders (rNN, mx2d, md2x) resolve as on real data.
Limitation: roberta_* experiments are exercised with the tiny BERT backbone; RoBERTa
tokenisation (no token_type_ids) is only covered by a real run.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sv1012.paths import OUTPUTS, ROOT, bootstrap  # noqa: E402

bootstrap()

import torch  # noqa: E402
from transformers import BertConfig, BertModel, BertTokenizerFast  # noqa: E402

from bird_stance.utils.config import load_config  # noqa: E402
from run import load_run_manifest  # noqa: E402
from train import run_one  # noqa: E402

TASKS = {"doc": 8, "x": 10}
LABELS = ("FAVOR", "AGAINST", "NONE")


def tiny_backbone(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)
    vocabulary = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "the", "a", "is", "not", "target",
                  "favor", "against", "none", "doc", "x"] + [str(i) for i in range(12)]
    (path / "vocab.txt").write_text("\n".join(vocabulary), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(path / "vocab.txt"), do_lower_case=True).save_pretrained(path)
    torch.manual_seed(12)
    BertModel(BertConfig(vocab_size=len(vocabulary), hidden_size=24, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=32, max_position_embeddings=64)).save_pretrained(path)


def tiny_data(path: Path) -> None:
    for sequence in ("s1", "s2", "s3"):
        for corpus, count in TASKS.items():
            for task in range(1, count + 1):
                directory = path / sequence / corpus / f"target_{task}"
                directory.mkdir(parents=True, exist_ok=True)
                for split, repeats in (("train", 4), ("dev", 2), ("test", 2)):
                    rows = [dict(target=f"{corpus} target {task}", text=f"the target is {label.lower()} {i} {split}",
                                 label=label) for i in range(repeats) for label in LABELS]
                    (directory / f"{split}.json").write_text(json.dumps(rows), encoding="utf-8")


def tiny_orders(path: Path) -> None:
    doc = [["doc", f"doc target {i}"] for i in range(1, TASKS["doc"] + 1)]
    x = [["x", f"x target {i}"] for i in range(1, TASKS["x"] + 1)]
    orders = {f"r{i:02d}": {"doc": doc[::-1] if i % 2 else doc[1:] + doc[:1],
                            "x": x[::-1] if i % 2 else x[1:] + x[:1]} for i in range(1, 9)}
    orders["mx2d"] = {"mix": x + doc}
    orders["md2x"] = {"mix": doc + x}
    path.write_text(json.dumps({"description": "smoke fixture", "seed": 0, "orders": orders}), encoding="utf-8")


def configure(entry: dict, out: Path) -> dict:
    config = load_config(ROOT / entry["config"])
    corpus, order = entry["cells"]["corpora"][0], entry["cells"]["orders"][0]
    config["run"].update(output_root=str(out / "runs"), device="cpu", overwrite=True, name="smoke_" + entry["id"])
    config["data"].update(root=str(out / "data"), corpus=corpus, sequence=order, max_length=24)
    if config["data"].get("orders_file"):
        config["data"]["orders_file"] = str(out / "orders.json")
    config["model"].update(backbone=str(out / "tiny-bert"), lora_rank=2, lora_alpha=4.0, contrastive_projection_size=8)
    config["training"].update(batch_size=3, max_epochs=1, max_train_batches=2, num_workers=0, amp=False)
    config["evaluation"]["max_eval_batches"] = 2
    config["replay"]["samples_per_task"] = 3
    if config["replay"].get("global_capacity"):
        config["replay"]["global_capacity"] = 6
    config["explore"].update(smoke=True, max_tasks=2, ewc_fisher_samples=3)
    return config


def check(entry: dict, result: dict, run_dir: Path) -> None:
    assert result["status"] == "complete" and result["smoke"], "run not complete"
    assert len(result["matrix"]) == 2, "expected two targets"
    assert result["summary"]["final_pooled_macro_f1_pct"] >= 0
    assert "dev_summary" in result, "dev-seen evaluation missing"
    assert (run_dir / "final_logits_test.csv").is_file(), "test logits missing"
    assert (run_dir / "final_logits_dev.csv").is_file(), "dev logits missing"
    assert isinstance(result.get("logit_statistics"), list), "logit statistics missing"
    assert result.get("target_swap_probe"), "target-swap probe missing"
    overrides = entry["overrides"]
    if "explore.label_noise_rate" in overrides:
        assert result.get("label_noise"), "label-noise report missing"
    if overrides.get("explore.olora"):
        assert result.get("olora"), "O-LoRA report missing"
    if overrides.get("explore.features.lora") is False:
        assert not result["architecture"]["lora"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="+", help="experiment IDs from the launch manifest")
    args = parser.parse_args()
    torch.set_num_threads(1)
    entries = load_run_manifest()["experiments"]
    if args.only:
        unknown = set(args.only) - {entry["id"] for entry in entries}
        if unknown:
            raise SystemExit(f"Unknown IDs: {sorted(unknown)}")
        entries = [entry for entry in entries if entry["id"] in args.only]
    out = OUTPUTS / "smoke"
    tiny_backbone(out / "tiny-bert")
    tiny_data(out / "data")
    tiny_orders(out / "orders.json")
    results = []
    for entry in entries:
        started = time.perf_counter()
        try:
            config = configure(entry, out)
            result = run_one(config, allow_cpu=True)
            run_dir = (out / "runs" / f"smoke_{entry['id']}__{config['data']['corpus']}__"
                       f"{config['data']['sequence']}__seed{config['seed']}")
            check(entry, result, run_dir)
            results.append(dict(experiment=entry["id"], state="passed", seconds=time.perf_counter() - started))
        except Exception as error:  # report every failure, then exit non-zero
            results.append(dict(experiment=entry["id"], state="failed", error=repr(error),
                                traceback=traceback.format_exc(limit=6)))
        print(f"[{results[-1]['state']}] {entry['id']}", flush=True)
    payload = dict(purpose="OFFLINE SOFTWARE VALIDATION ONLY; random tiny BERT, synthetic fixtures",
                   all_passed=all(row["state"] == "passed" for row in results), runs=results)
    (out / "validation.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    failed = [row for row in results if row["state"] != "passed"]
    print(f"{len(results) - len(failed)}/{len(results)} passed; details in {out / 'validation.json'}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
