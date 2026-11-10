"""Protect primary metric, missingness and provenance in new-run collection."""
import csv
import json
from pathlib import Path

import pytest

from explore.collect import collect, load_runs, paired_tables


def manifest() -> dict:
    return dict(corpora=["doc"], orders=["s1", "s2", "s3"], seeds=[12], target_counts={"doc": 2},
                experiments=[dict(id=method, tier="core", features={}, settings={})
                             for method in ("seqft", "seqft_er_balanced")])


def write_run(root: Path, method: str, order: str, f1: float, *, smoke=False, recipe="same") -> Path:
    directory = root / f"{method}_{order}"
    directory.mkdir(parents=True)
    payload = dict(
        method=method, protocol="paper_target_aware", status="complete", smoke=smoke,
        corpus="doc", sequence=order, seed=12, method_config_sha256=recipe,
        config_sha256=method + order, matrix=[[0.70, None], [0.60, 0.80]],
        summary=dict(final_pooled_macro_f1_pct=f1, final_pooled_accuracy_pct=75,
                     final_mean_target_macro_f1_pct=70, average_forgetting_pct=10,
                     backward_transfer_pct=-10,
                     final_pooled_per_class_f1_pct={"FAVOR": f1, "AGAINST": f1, "NONE": f1}),
        memory=dict(size=0 if method == "seqft" else 128, payload_bytes=0 if method == "seqft" else 100),
        efficiency=dict(training_wall_time_minutes=2, training_update_seconds=90,
                        peak_gpu_memory_allocated_gb=4),
    )
    path = directory / "metrics.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_primary_is_final_pooled_f1_and_pairing_uses_exact_matching_cells(tmp_path):
    write_run(tmp_path, "seqft", "s1", 30)
    write_run(tmp_path, "seqft", "s2", 50)
    write_run(tmp_path, "seqft_er_balanced", "s1", 35)
    # Deliberately unpaired high score must not inflate the paired gain.
    write_run(tmp_path, "seqft_er_balanced", "s3", 90)
    runs, _, _ = load_runs([tmp_path], manifest())
    assert runs[0]["macro_f1"] == 30  # mean-target F1 is 70 and must not replace it.
    _, summary, coverage = paired_tables(runs, manifest())
    f1 = next(row for row in summary if row["metric"] == "macro_f1")
    assert f1["cell_mean"] == 5
    assert f1["cell_n"] == 1
    assert f1["cell_ci_low"] is None
    assert f1["status"] == "partial_grid"
    assert coverage[0]["before_only"] == coverage[0]["after_only"] == 1


def test_smoke_and_legacy_are_excluded_without_inventing_scores(tmp_path):
    write_run(tmp_path, "seqft", "s1", 99, smoke=True)
    legacy = tmp_path / "legacy"
    legacy.mkdir()
    (legacy / "metrics.json").write_text('{"experiment": "trace_s1_seqft"}', encoding="utf-8")
    runs, excluded, _ = load_runs([tmp_path], manifest())
    assert not runs
    assert {row["reason"] for row in excluded} == {"smoke", "legacy_or_missing_revision_method"}


def test_config_mixing_and_duplicate_cells_are_rejected(tmp_path):
    write_run(tmp_path, "seqft", "s1", 30, recipe="a")
    write_run(tmp_path, "seqft", "s2", 40, recipe="b")
    with pytest.raises(ValueError, match="Mixed method configuration"):
        load_runs([tmp_path], manifest())
    extra = tmp_path / "copy"
    extra.mkdir()
    source = tmp_path / "seqft_s1/metrics.json"
    (extra / "metrics.json").write_bytes(source.read_bytes())
    with pytest.raises(ValueError, match="Duplicate new-run cell"):
        load_runs([tmp_path], manifest())


def test_empty_collection_has_explicit_pending_coverage_and_header_only_scores(tmp_path):
    source = tmp_path / "manifest.json"
    source.write_text(json.dumps(manifest()), encoding="utf-8")
    out = tmp_path / "out"
    audit = collect([tmp_path / "not_yet_run"], source, out)
    assert audit["completed_runs"] == 0
    assert audit["expected_runs"] == audit["pending_runs"] == 6
    with (out / "runs.csv").open(encoding="utf-8") as handle:
        assert list(csv.DictReader(handle)) == []
    with (out / "coverage.csv").open(encoding="utf-8") as handle:
        assert {row["status"] for row in csv.DictReader(handle)} == {"pending"}
    assert "No new model scores are available yet" in (out / "REPORT.md").read_text(encoding="utf-8")


def test_scientific_source_mixing_rejected_but_reporting_edits_do_not_split_cohort(tmp_path):
    first = write_run(tmp_path, "seqft", "s1", 30)
    second = write_run(tmp_path, "seqft", "s2", 40)
    for path, report_hash in ((first, "old-report"), (second, "new-report")):
        (path.parent / "provenance.json").write_text(json.dumps(dict(source_hashes={
            "explore/engine.py": "same-engine", "explore/collect.py": report_hash,
            "explore/tests/test_collect.py": report_hash,
        })), encoding="utf-8")
    assert len(load_runs([tmp_path], manifest())[0]) == 2
    (second.parent / "provenance.json").write_text(json.dumps(dict(source_hashes={
        "explore/engine.py": "changed-engine",
    })), encoding="utf-8")
    with pytest.raises(ValueError, match="Mixed training source"):
        load_runs([tmp_path], manifest())


def test_inconsistent_metric_units_or_class_f1s_cannot_silently_enter_summary(tmp_path):
    path = write_run(tmp_path, "seqft", "s1", 30)
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["summary"]["final_pooled_per_class_f1_pct"]["NONE"] = 60
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="inconsistent with three class F1s"):
        load_runs([tmp_path], manifest())
