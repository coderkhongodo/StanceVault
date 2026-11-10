"""Download BERT on a connected machine and pack a portable offline Hub cache."""
from __future__ import annotations

import argparse
import hashlib
import io
import os
import re
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_ID = "bert-base-uncased"
REPO_CACHE = "models--bert-base-uncased"
REQUIRED_FILES = (
    "config.json", "tokenizer_config.json", "tokenizer.json", "vocab.txt", "model.safetensors",
)


def pack_snapshot(snapshot: Path, archive: Path) -> str:
    """Materialize snapshot symlinks so the archive needs no cache blob directory."""
    commit = snapshot.name
    if not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a Hub snapshot directory named by its full commit SHA")
    missing = [name for name in REQUIRED_FILES
               if not (snapshot / name).is_file() or (snapshot / name).stat().st_size == 0]
    if missing:
        raise ValueError(f"Incomplete BERT snapshot: {missing}")
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.resolve().is_relative_to(snapshot.resolve()):
        raise ValueError("The archive must be outside the snapshot being packed")
    temporary = archive.with_name(archive.name + ".partial")
    with tarfile.open(temporary, "w:gz", dereference=True) as output:
        names = list(REQUIRED_FILES)
        if (snapshot / "special_tokens_map.json").is_file():
            names.append("special_tokens_map.json")
        for name in names:
            output.add(snapshot / name, arcname=f"{REPO_CACHE}/snapshots/{commit}/{name}")
        # Hub cache refs are read literally, so the SHA must have no newline.
        reference = commit.encode("ascii")
        info = tarfile.TarInfo(f"{REPO_CACHE}/refs/main")
        info.size, info.mode = len(reference), 0o644
        output.addfile(info, io.BytesIO(reference))
    temporary.replace(archive)
    digest = hashlib.sha256()
    with archive.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    checksum = digest.hexdigest()
    archive.with_name(archive.name + ".sha256").write_bytes(
        f"{checksum}  {archive.name}\n".encode("ascii"),
    )
    return checksum


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "explore/outputs/download-cache")
    parser.add_argument("--archive", type=Path, default=ROOT / "explore/outputs/bert-cache.tar.gz")
    args = parser.parse_args()
    os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "120")
    os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "600")
    from huggingface_hub import snapshot_download

    snapshot = snapshot_download(
        repo_id=MODEL_ID, cache_dir=str(args.cache_dir),
        allow_patterns=[*REQUIRED_FILES, "special_tokens_map.json"],
        max_workers=1, etag_timeout=120,
    )
    checksum = pack_snapshot(Path(snapshot), args.archive)
    print(f"Archive ready: {args.archive.resolve()}")
    print(f"SHA256: {checksum}")
    print("Extract into HF_HUB_CACHE on Vast; keep model.backbone=bert-base-uncased.")


if __name__ == "__main__":
    main()
