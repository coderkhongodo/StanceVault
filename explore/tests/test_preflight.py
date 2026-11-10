import hashlib
from copy import deepcopy

from explore.preflight import verify_frozen_data


def test_line_endings_require_exact_alternate_hash_and_same_metadata(tmp_path):
    raw = b'[{"text":"a"}]\n'
    path = tmp_path / "sample.json"
    path.write_bytes(raw)
    actual = {"sequences": {"s1": {"doc": [{"splits": {
        "train": {"path": "sample.json", "rows": 1,
                  "sha256": hashlib.sha256(raw).hexdigest()}
    }}]}}}
    expected = deepcopy(actual)
    expected["sequences"]["s1"]["doc"][0]["splits"]["train"]["sha256"] = (
        hashlib.sha256(raw.replace(b"\n", b"\r\n")).hexdigest())
    report = verify_frozen_data(actual, expected, tmp_path)
    assert not report["frozen_manifest_matches"]
    assert report["frozen_manifest_matches_allowing_proven_line_endings"]
    assert len(report["newline_only_differences"]) == 1
    expected["sequences"]["s1"]["doc"][0]["splits"]["train"]["rows"] = 2
    assert not verify_frozen_data(actual, expected, tmp_path)[
        "frozen_manifest_matches_allowing_proven_line_endings"]


def test_real_content_change_is_rejected(tmp_path):
    (tmp_path / "sample.json").write_bytes(b'[{"text":"changed"}]\n')
    actual = {"sequences": {"s1": {"doc": [{"splits": {
        "train": {"path": "sample.json", "sha256": "changed"}
    }}]}}}
    expected = deepcopy(actual)
    expected["sequences"]["s1"]["doc"][0]["splits"]["train"]["sha256"] = "original"
    report = verify_frozen_data(actual, expected, tmp_path)
    assert not report["frozen_manifest_matches_allowing_proven_line_endings"]
    assert report["unexplained_hash_differences"] == ["sample.json"]
