"""R3.18: end-to-end deployment costs that the training logs do not cover.

    python3 explore_10.12/tools/latency_benchmark.py                   # GPU if available
    python3 explore_10.12/tools/latency_benchmark.py --device cpu --repeats 20
    python3 explore_10.12/tools/latency_benchmark.py --backbone prajjwal1/bert-tiny --smoke

Measures, with the repository's own TRACEStanceModel (no training, random head):
  * inference latency (ms/batch and examples/s) for: full fine-tuned model (stage 3),
    LoRA with unmerged adapters (stage 7 as trained), and LoRA merged into the frozen
    weights (W <- W + scale * B A), for batch sizes x sequence lengths;
  * merge exactness (max |logit difference| merged vs unmerged, eval mode);
  * serialized sizes: full state_dict, LoRA adapters + fusion + head only (what a
    StanceVault deployment must ship per update), and a B x T replay memory
    (input ids, masks, label, three fp32 checkpoint logits) at the archived budgets;
  * time to torch.save / torch.load that memory.
Output: explore_10.12/reports/latency_benchmark.json (+ .md). Needs torch + transformers.
"""
from __future__ import annotations

import argparse
import copy
import io
import json
import statistics
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from sv1012.paths import REPORTS, bootstrap  # noqa: E402

bootstrap()


def build(config_stage: int, backbone: str, max_length: int):
    from bird_stance.models.trace import TRACEStanceModel
    config = {"model": {"family": "trace", "stage": config_stage, "backbone": backbone, "num_labels": 3,
                        "dropout": 0.1, "lora_rank": 8, "lora_alpha": 16.0, "lora_dropout": 0.05,
                        "lora_last_n_layers": None, "lora_targets": ["query", "value"],
                        "contrastive_projection_size": 128, "class_balance_beta": 0.999},
              "data": {"max_length": max_length}}
    return TRACEStanceModel(config)


def merge_lora(model):
    """Return a copy whose LoRALinear modules are folded into plain nn.Linear layers."""
    import torch
    import torch.nn as nn
    from bird_stance.models.lora import LoRALinear
    merged = copy.deepcopy(model)
    for name, module in list(merged.named_modules()):
        for child_name, child in list(module.named_children()):
            if isinstance(child, LoRALinear):
                linear = nn.Linear(child.base.in_features, child.base.out_features, bias=child.base.bias is not None)
                with torch.no_grad():
                    delta = (child.lora_b.weight @ child.lora_a.weight) * child.scaling
                    linear.weight.copy_(child.base.weight + delta)
                    if child.base.bias is not None:
                        linear.bias.copy_(child.base.bias)
                setattr(module, child_name, linear.to(child.base.weight.device, child.base.weight.dtype))
    return merged


def fake_batch(batch_size: int, length: int, device, vocab: int = 30000):
    import torch
    generator = torch.Generator().manual_seed(12)
    input_ids = torch.randint(1000, vocab, (batch_size, length), generator=generator)
    split = max(2, length // 8)  # [CLS] target [SEP] text [SEP]
    token_type_ids = torch.zeros_like(input_ids)
    token_type_ids[:, split:] = 1
    target_mask = torch.zeros_like(input_ids)
    target_mask[:, 1:split - 1] = 1
    text_mask = torch.zeros_like(input_ids)
    text_mask[:, split:length - 1] = 1
    batch = {"input_ids": input_ids, "attention_mask": torch.ones_like(input_ids), "token_type_ids": token_type_ids,
             "target_mask": target_mask, "text_mask": text_mask}
    return {key: value.to(device) for key, value in batch.items()}


def time_forward(model, batch, repeats: int, warmup: int, device, amp: bool) -> list[float]:
    import torch
    timings = []
    model.eval()
    with torch.inference_mode():
        for index in range(warmup + repeats):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            started = time.perf_counter()
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                model(batch)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            if index >= warmup:
                timings.append(1000 * (time.perf_counter() - started))
    return timings


def state_bytes(state: dict) -> int:
    import torch
    buffer = io.BytesIO()
    torch.save(state, buffer)
    return buffer.getbuffer().nbytes


def adapter_state(model) -> dict:
    keep = ("lora_a", "lora_b", "target_fusion", "classifier", "contrastive_projector", "class_weights")
    return {k: v for k, v in model.state_dict().items() if any(part in k for part in keep)}


def memory_payload(records: int, length: int):
    import torch
    return {"input_ids": torch.randint(0, 30000, (records, length)), "attention_mask": torch.ones(records, length, dtype=torch.long),
            "token_type_ids": torch.zeros(records, length, dtype=torch.long),
            "target_mask": torch.zeros(records, length, dtype=torch.long), "text_mask": torch.zeros(records, length, dtype=torch.long),
            "labels": torch.randint(0, 3, (records,)), "logits": torch.randn(records, 3), "task": torch.zeros(records, dtype=torch.long)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--backbone", default="bert-base-uncased")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32, 64])
    parser.add_argument("--lengths", type=int, nargs="+", default=[128, 256])
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--no-amp", action="store_true", help="fp32 inference (default: bf16 autocast on CUDA)")
    parser.add_argument("--smoke", action="store_true", help="tiny sizes for a quick functional check")
    parser.add_argument("--out", default=str(REPORTS))
    args = parser.parse_args()
    import torch
    if args.smoke:
        args.batch_sizes, args.lengths, args.repeats, args.warmup = [2], [32], 2, 1
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else ("cpu" if args.device == "auto" else args.device))
    amp = device.type == "cuda" and not args.no_amp
    full = build(3, args.backbone, max(args.lengths)).to(device)
    lora = build(7, args.backbone, max(args.lengths)).to(device)
    with torch.no_grad():  # non-zero adapters so merging is a real test
        for name, parameter in lora.named_parameters():
            if "lora_b" in name:
                parameter.normal_(0, 0.02)
    merged = merge_lora(lora).to(device)
    check = fake_batch(4, min(args.lengths), device)
    lora.eval(); merged.eval()
    with torch.inference_mode():
        merge_error = (lora(check)["logits"] - merged(check)["logits"]).abs().max().item()
    latency = []
    for length in args.lengths:
        for batch_size in args.batch_sizes:
            batch = fake_batch(batch_size, length, device)
            for label, model in (("full_finetune_stage3", full), ("lora_unmerged_stage7", lora), ("lora_merged_stage7", merged)):
                timings = time_forward(model, batch, args.repeats, args.warmup, device, amp)
                median = statistics.median(timings)
                latency.append({"model": label, "batch_size": batch_size, "length": length,
                                "median_ms": median, "p90_ms": sorted(timings)[int(0.9 * (len(timings) - 1))],
                                "examples_per_s": 1000 * batch_size / median})
    sizes = {"full_state_dict_mb": state_bytes(full.state_dict()) / 2**20,
             "lora_model_state_dict_mb": state_bytes(lora.state_dict()) / 2**20,
             "lora_update_payload_mb": state_bytes(adapter_state(lora)) / 2**20,
             "trainable_parameters_full": sum(p.numel() for p in full.parameters() if p.requires_grad),
             "trainable_parameters_lora": sum(p.numel() for p in lora.parameters() if p.requires_grad)}
    memory = []
    for budget, targets in ((64, 8), (64, 10), (256, 8), (256, 10)):
        payload = memory_payload(budget * targets, max(args.lengths))
        buffer = io.BytesIO()
        started = time.perf_counter(); torch.save(payload, buffer); save_ms = 1000 * (time.perf_counter() - started)
        buffer.seek(0)
        started = time.perf_counter(); torch.load(buffer); load_ms = 1000 * (time.perf_counter() - started)
        memory.append({"records_per_target": budget, "targets": targets, "records": budget * targets,
                       "serialized_mb": buffer.getbuffer().nbytes / 2**20, "save_ms": save_ms, "load_ms": load_ms})
    result = {"backbone": args.backbone, "device": str(device), "amp_bf16": amp, "torch": torch.__version__,
              "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "merge_max_abs_logit_diff": merge_error, "latency": latency, "sizes": sizes, "replay_memory": memory,
              "smoke": args.smoke}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    name = "latency_benchmark_smoke" if args.smoke else "latency_benchmark"
    (out / f"{name}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    lines = [f"# R3.18 — chi phí suy luận ({result['device']}, {result['gpu'] or 'CPU'}, bf16={amp})", "",
             f"merge exactness: max |Δlogit| = {merge_error:.2e}", "",
             "| model | batch | length | median ms | p90 ms | ex/s |", "|---|---|---|---|---|---|"]
    lines += [f"| {r['model']} | {r['batch_size']} | {r['length']} | {r['median_ms']:.2f} | {r['p90_ms']:.2f} | "
              f"{r['examples_per_s']:.1f} |" for r in latency]
    lines += ["", "| size | value |", "|---|---|"] + [f"| {k} | {v:,.2f} |" if isinstance(v, float) else f"| {k} | {v:,} |"
                                                    for k, v in sizes.items()]
    lines += ["", "| B | targets | records | MB | save ms | load ms |", "|---|---|---|---|---|---|"]
    lines += [f"| {m['records_per_target']} | {m['targets']} | {m['records']} | {m['serialized_mb']:.2f} | "
              f"{m['save_ms']:.1f} | {m['load_ms']:.1f} |" for m in memory]
    (out / f"{name}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {out}/{name}.md")


if __name__ == "__main__":
    main()
