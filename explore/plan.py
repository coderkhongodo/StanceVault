"""Generate frozen, reviewable supplemental experiment configurations.

Run from the repository root: python -m explore.plan
No training or downloads occur here. All paths in generated configs are relative
to the repository, not to the caller's current directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
HERE = ROOT / "explore"
SEEDS = [12, 13, 14]
ORDERS = ["s1", "s2", "s3"]
CORPORA = ["doc", "x"]


def features(**overrides: bool) -> dict:
    return {**dict(fusion=True, class_balance=True, lora=True, replay=True,
                   anchoring=True, contrastive=False), **overrides}


def design() -> list[dict]:
    """Each row is a genuine intervention, not an alias for the stage ladder."""
    rows: list[dict] = []

    def add(name, tier, question, reviewers, flags=None, **settings):
        rows.append(dict(id=name, tier=tier, question=question, reviewers=reviewers,
                         features=flags or features(), settings=settings))

    add("seqft", "core", "Controlled sequential baseline", ["R2.1", "R2.3"],
        features(fusion=False, class_balance=False, lora=False, replay=False,
                 anchoring=False))
    add("fusion_nomemory", "core", "Best no-memory reference on ConTwitter in existing runs",
        ["R2.2"], features(class_balance=False, lora=False, replay=False, anchoring=False))
    add("fullft_nomemory", "core", "Stage 3 full fine-tuning reference", ["R2.2"],
        features(lora=False, replay=False, anchoring=False))
    add("lora_nomemory", "core", "Stage 4 reference; change of recipe is explicit", ["R2.2"],
        features(replay=False, anchoring=False))
    add("lora_er", "core", "Stage 5 label replay reference", ["R2.1", "R3"],
        features(anchoring=False))
    add("lora_anchor", "core", "Stage 6 historical checkpoint MSE reference", ["R2.5", "R3"])
    add("stancevault", "core", "Paper Stage 7, with controller disabled", ["R2.1", "R3"],
        features(contrastive=True))
    add("seqft_er_balanced", "core", "Plain ER on BERT SeqFT at 64 records per target",
        ["R2.1a"], features(fusion=False, class_balance=False, lora=False, anchoring=False))
    add("derpp_reservoir", "core", "Trajectory DER++ with two independent replay draws",
        ["R2.1b", "R3"], features(fusion=False, class_balance=False, lora=False),
        **{"replay.selection": "reservoir", "replay.logit_source": "trajectory"})
    add("seqft_contrastive_replay", "core", "CE + supervised contrastive ER; linear head",
        ["R2.1c"], features(fusion=False, class_balance=False, lora=False,
                            anchoring=False, contrastive=True))
    add("fullft_er", "core", "Stage 3 plus replay without LoRA", ["R2.1d", "R2.2"],
        features(lora=False, anchoring=False))
    add("fullft_anchor", "core", "Stage 3 plus replay and anchoring", ["R2.2"],
        features(lora=False))
    add("fullft_supcon", "core", "Entire fusion replay model without LoRA", ["R2.1d"],
        features(lora=False, contrastive=True))
    add("lora_anchor_only", "core", "Factorial: historical MSE without replay CE", ["R3"],
        **{"replay.classification_weight": 0.0})
    add("lora_supcon_no_anchor", "core", "Remove anchoring with SupCon held constant", ["R3"],
        features(anchoring=False, contrastive=True))
    add("ewc_seqft", "extended", "Online diagonal empirical-Fisher EWC on the SeqFT path", ["R3"],
        features(fusion=False, class_balance=False, lora=False, replay=False, anchoring=False),
        **{"explore.ewc_lambda": 1000.0, "explore.ewc_fisher_samples": 128})
    add("contrastive_ncm", "extended", "SCR-inspired ER+SupCon with memory-based NCM inference",
        ["R2.1c", "R3"], features(fusion=False, class_balance=False, lora=False,
                                    anchoring=False, contrastive=True),
        **{"explore.inference": "ncm"})

    for budget in (16, 32, 128, 256):
        add(f"budget_{budget}", "sensitivity", "Buffer response curve; B=64 is stancevault",
            ["R1.1", "R2.6", "R3"], features(contrastive=True),
            **{"replay.samples_per_task": budget})
    for ratio in (0.25, 0.5):
        add(f"ratio_{str(ratio).replace('.', 'p')}", "sensitivity",
            "Reduce repeated exposure to the same early-target records", ["R2.6"],
            features(contrastive=True), **{"replay.batch_ratio": ratio})
    add("random_selection", "sensitivity", "Balanced versus uniform per-target quota",
        ["R2.6"], features(contrastive=True), **{"replay.selection": "random"})
    for weight in (0.1, 0.25, 1.0, 2.0):
        add(f"kd_{str(weight).replace('.', 'p')}", "mechanism",
            "Anchoring strength; zero=lora_er, 0.5=lora_anchor", ["R2.5", "R3"],
            **{"replay.distillation_weight": weight})
    add("er_ce_1p5", "mechanism", "Raised hard-label loss control (not gradient matched)",
        ["R2.5a"], features(anchoring=False), **{"replay.classification_weight": 1.5})
    add("er_label_smoothing", "mechanism", "Replay CE smoothing without historical outputs",
        ["R2.5b"], features(anchoring=False), **{"replay.label_smoothing": 0.1})
    for temperature in (2.0, 4.0):
        add(f"anchor_kl_t{int(temperature)}", "mechanism", "KL(past || present) times T squared",
            ["R2.5c"], **{"replay.distillation_type": "kl", "replay.temperature": temperature})
    add("anchor_current", "mechanism", "Detached current-model reference; stochastic consistency control",
        ["R2.5d"], **{"replay.logit_source": "current"})
    add("seqft_checkpoint_random", "mechanism", "Quota checkpoint logits at fixed SeqFT architecture",
        ["R2.1b", "R2.5"], features(fusion=False, class_balance=False, lora=False),
        **{"replay.selection": "random"})
    add("seqft_trajectory_quota", "mechanism", "Isolate trajectory versus checkpoint with same random quota",
        ["R2.1b", "R2.5"], features(fusion=False, class_balance=False, lora=False),
        **{"replay.selection": "random", "replay.logit_source": "trajectory"})
    add("lora_trajectory_quota", "mechanism", "Historical snapshot timing with balanced quota unchanged",
        ["R2.1b", "R2.5"], **{"replay.logit_source": "trajectory"})
    # Vary one ingredient while holding the other fixed, separating LoRA from LR.
    add("fullft_lr_1e4", "mechanism", "Full FT at LoRA learning rate, no memory", ["R2.2", "R2.7"],
        features(lora=False, replay=False, anchoring=False), **{"training.learning_rate": 1e-4})
    add("lora_lr_2e5", "mechanism", "LoRA at full-FT learning rate, no memory", ["R2.2", "R2.7"],
        features(replay=False, anchoring=False), **{"training.learning_rate": 2e-5})

    add("seqft_epochs22", "compute", "22 versus 15 epochs: approximate 1.47x epochs, measure time",
        ["R2.3"], features(fusion=False, class_balance=False, lora=False, replay=False,
                          anchoring=False), **{"training.max_epochs": 22})
    add("seqft_current_repeat", "compute", "Extra current-data forward pass instead of historical replay",
        ["R2.3"], features(fusion=False, class_balance=False, lora=False, replay=False,
                          anchoring=False), **{"training.current_repeat": 2})

    for fraction in (0.1, 0.25):
        for method, flags in (("seqft", features(fusion=False, class_balance=False, lora=False,
                                               replay=False, anchoring=False)),
                              ("fullft_er", features(lora=False, anchoring=False)),
                              ("stancevault", features(contrastive=True))):
            add(f"fewshot_{str(fraction).replace('.', 'p')}_{method}", "robustness",
                "Stratified nested reduced training data; original dev/test untouched", ["R3"],
                flags, **{"explore.train_fraction": fraction})
    return rows


def set_dotted(config: dict, key: str, value) -> None:
    cursor = config
    keys = key.split(".")
    for part in keys[:-1]:
        cursor = cursor.setdefault(part, {})
    cursor[keys[-1]] = value


def make_config(row: dict) -> dict:
    config = dict(
        _base_="../../configs/base.yaml",
        run=dict(name="revision_" + row["id"], output_root="explore/outputs/runs"),
        # The isolated model reads explicit features. The original stage is only
        # configuration compatibility, not a claim of cumulative equivalence.
        model=dict(stage=7),
        seed=12,
        training=dict(learning_rate=1e-4 if row["features"]["lora"] else 2e-5),
        replay=dict(selection="balanced", logit_source="checkpoint", distillation_type="mse",
                    temperature=1.0, label_smoothing=0.0),
        explore=dict(method=row["id"], features=deepcopy(row["features"]),
                     train_fraction=1.0, evaluate_unseen=True, target_probe=True),
    )
    for key, value in row["settings"].items():
        set_dotted(config, key, value)
    return config


def generate() -> dict:
    config_dir = HERE / "configs"
    config_dir.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in design():
        payload = yaml.safe_dump(make_config(row), sort_keys=False)
        path = config_dir / (row["id"] + ".yaml")
        path.write_bytes(payload.encode("utf-8"))
        entries.append({**row, "config": path.relative_to(ROOT).as_posix(),
                        "sha256": hashlib.sha256(payload.encode()).hexdigest()})
    manifest = dict(schema_version=1, paper_final_stage=7, seeds=SEEDS, orders=ORDERS,
                    corpora=CORPORA, trials_per_variant=18, experiments=entries,
                    selection_policy="Predeclared interventions; dev only. Test is reporting only.",
                    reservoir_budget="Fixed cap B*K (512/640 at B=64); unlike quotas, may fill early.",
                    warning="Primary and supplementary study cohorts are analyzed separately.")
    (HERE / "manifest.json").write_bytes(
        (json.dumps(manifest, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    return manifest


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    manifest = generate()
    counts = {}
    for row in manifest["experiments"]:
        counts[row["tier"]] = counts.get(row["tier"], 0) + 1
    print(json.dumps(dict(variants=len(manifest["experiments"]), tiers=counts,
                         full_runs=len(manifest["experiments"]) * 18), indent=2))


if __name__ == "__main__":
    main()
