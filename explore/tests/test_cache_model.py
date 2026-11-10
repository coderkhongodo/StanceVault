import tarfile

import pytest

from explore.cache_model import REQUIRED_FILES, pack_snapshot


def test_portable_cache_has_full_files_and_exact_main_reference(tmp_path):
    commit = "a" * 40
    snapshot = tmp_path / "snapshots" / commit
    snapshot.mkdir(parents=True)
    for name in REQUIRED_FILES:
        (snapshot / name).write_bytes(b"fixture")
    archive = tmp_path / "bert-cache.tar.gz"
    checksum = pack_snapshot(snapshot, archive)
    with tarfile.open(archive) as content:
        reference = content.extractfile("models--bert-base-uncased/refs/main").read()
        assert reference == commit.encode()
        assert len(content.getmembers()) == len(REQUIRED_FILES) + 1
        assert all(member.isfile() for member in content.getmembers())
        options = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
        content.extractall(tmp_path / "restored-cache", **options)
    from huggingface_hub import try_to_load_from_cache
    for name in REQUIRED_FILES:
        restored = try_to_load_from_cache(
            "bert-base-uncased", name, cache_dir=tmp_path / "restored-cache",
        )
        assert restored is not None
        assert (tmp_path / "restored-cache" / "models--bert-base-uncased" /
                "snapshots" / commit / name).read_bytes() == b"fixture"
    assert (tmp_path / "bert-cache.tar.gz.sha256").read_text().split()[0] == checksum
    assert b"\r" not in (tmp_path / "bert-cache.tar.gz.sha256").read_bytes()


def test_missing_weights_do_not_produce_a_ready_archive(tmp_path):
    snapshot = tmp_path / ("b" * 40)
    snapshot.mkdir()
    archive = tmp_path / "bert-cache.tar.gz"
    with pytest.raises(ValueError, match="Incomplete BERT snapshot"):
        pack_snapshot(snapshot, archive)
    assert not archive.exists()
