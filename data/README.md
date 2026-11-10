# ConStance inputs

The ConStance files used by this project are included under `data/constance/`. They preserve the three target orders and training, development, and test partitions used in the experiments.

From the repository root:

```bash
python scripts/verify_data.py
```

The verification script checks the bundled files against the frozen manifest without requiring PyTorch. It does not modify the data. The included layout is:

```text
data/constance/
  s1/                       # s2 and s3 follow the same structure
    doc/
      target_1/
        train.json
        dev.json
        test.json
      ... target_8/
    x/
      target_1/
        train.json
        dev.json
        test.json
      ... target_10/
```

Each file is a JSON array of records containing `target`, `text` (or `tweet`), and `label` (or `stance`). The fixed label mapping is `FAVOR=0`, `AGAINST=1`, `NONE=2`.

| Corpus | Targets | Train | Development | Test |
|---|---:|---:|---:|---:|
| ConDoc (`doc`) | 8 | 18,341 | 2,042 | 5,109 |
| ConTwitter (`x`) | 10 | 7,939 | 1,290 | 1,774 |

`manifest.json` records split paths, target identities, row counts, class counts, hashes, and overlap metadata. `orders.json` provides a compact target-order definition. The verifier accepts exact original hashes or a proven change between LF and CRLF line endings while requiring matching JSON content and metadata. It never removes examples or changes the released partitions.

The processed files do not establish a natural chronological stream; the three orders are benchmark target permutations.
