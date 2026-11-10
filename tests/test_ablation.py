from bird_stance.cli.ablation import ablation_rows


def _record(experiment: str, sequence: str, seed: int, f1: float, forgetting: float) -> dict:
    return {
        "experiment": experiment,
        "protocol": "paper_target_aware",
        "corpus": "x",
        "sequence": sequence,
        "seed": seed,
        "summary": {
            "final_pooled_macro_f1_pct": f1,
            "average_forgetting_pct": forgetting,
        },
    }


def test_ablation_is_sequence_balanced_and_paired() -> None:
    records = []
    for sequence, values in {"s1": [40.0, 60.0], "s2": [70.0], "s3": [90.0]}.items():
        for seed, value in enumerate(values):
            records.append(_record("trace_s1_seqft", sequence, seed, value, 10.0))
            records.append(_record("trace_s2_target_fusion", sequence, seed, value + 2.0, 9.0))

    rows = ablation_rows(records)
    stage1, stage2 = rows
    assert stage1["macro_f1_sequence_balanced"] == 70.0
    assert stage1["complete_3_sequence_design"] is True
    assert stage2["delta_previous_macro_f1"] == 2.0
    assert stage2["paired_delta_macro_f1"] == 2.0
    assert stage2["paired_delta_macro_f1_std"] == 0.0
    assert stage2["paired_delta_forgetting"] == -1.0
    assert stage2["paired_runs"] == 4
