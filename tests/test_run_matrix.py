import importlib.util
from pathlib import Path


RUNNER_PATH = Path(__file__).resolve().parents[1] / "scripts" / "run_matrix.py"
SPEC = importlib.util.spec_from_file_location("run_matrix", RUNNER_PATH)
assert SPEC is not None and SPEC.loader is not None
RUN_MATRIX = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUN_MATRIX)
result_path = RUN_MATRIX.result_path


def test_result_path_matches_training_run_id(tmp_path: Path) -> None:
    config = {"run": {"name": "trace_s7_contrastive_replay", "output_root": "outputs"}}
    path = result_path(tmp_path, config, "x", "s2", 22)
    assert path == tmp_path / "outputs" / "trace_s7_contrastive_replay__x__s2__seed22" / "metrics.json"


def test_result_path_preserves_absolute_output_root(tmp_path: Path) -> None:
    output_root = tmp_path / "shared-results"
    config = {"run": {"name": "trace_s1_seqft", "output_root": str(output_root)}}
    path = result_path(Path("/unused"), config, "doc", "s1", 12)
    assert path == output_root / "trace_s1_seqft__doc__s1__seed12" / "metrics.json"
