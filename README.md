# StanceVault

Repository: [coderkhongodo/StanceVault](https://github.com/coderkhongodo/StanceVault).

Code, configurations, and numerical artifacts for **StanceVault: Relational Replay and Historical Decision Anchoring for Continual Stance Detection**.

StanceVault learns target-conditioned stance detection sequentially with a shared BERT predictor. It retains a fixed quota of training records per target and matches the historical logits recorded at the development-selected checkpoint. The complete method is Stage 7: target-query fusion, class weighting, shared LoRA, relational replay, historical decision anchoring, and supervised contrastive learning.

This release covers the experiments reported in the revised manuscript: the seven-stage primary study and the supplementary comparisons, sensitivity studies, and diagnostics. Primary and supplementary results are separate cohorts and are analyzed separately.

## Checkpoints and code license

- [Original checkpoints and training records](https://huggingface.co/PhaaNe/BIRD_checkpoint) for the seven reported stages.
- The StanceVault source code is released under the [MIT License](LICENSE).

## Contents

```text
src/bird_stance/          Primary models, training, data loading, and metrics
configs/                 Primary recipe and seven stage configurations
explore/                 Supplementary trainer, 46 configurations, and analyses
data/                    ConStance splits, frozen manifest, and target orders
results/primary/         Primary numerical snapshots (126 runs)
results/supplementary/   Supplementary numerical artifacts (828 runs)
scripts/                 Data verification and reproduction entry points
tests/                   Software verification
```

Manuscript files, document sources, model checkpoints, model caches, and experiments outside the manuscript are not bundled. Run identifiers are consistent with the archived numerical results.

## Recompute the reported analyses

The archived numerical artifacts support recomputing the reported statistics without training a model or downloading BERT. Run all commands from this repository's root.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-analysis.txt

python scripts/reproduce.py check
python scripts/reproduce.py all
```

Generated analyses and table data are written to `reproduced/`. `check` verifies file checksums and the complete 126/828-cell designs. `all` also verifies recomputed primary statistics and supplementary means against the archived values. Tables 1–11 are exported as numerical JSON panels; manuscript source is not needed. Individual steps are available:

```bash
python scripts/reproduce.py primary-analysis
python scripts/reproduce.py supplementary-analysis
python scripts/reproduce.py diagnostics
python scripts/reproduce.py tables
```

The primary artifacts contain the completed order–seed cells and continual-learning matrices. Supplementary artifacts additionally retain per-run numerical diagnostics and configuration/provenance records. These support numerical verification; pretrained weights and trained checkpoints must be obtained or generated separately. Machine-specific paths in archived resolved configurations are normalized to repository-relative paths; historical fingerprints retain their original meaning. See [results/ARCHIVE.json](results/ARCHIVE.json) for the artifact and normalization conventions.

## Verify the included ConStance data

The benchmark files used by this project are included in `data/constance/`, with the three target orders and train/development/test partitions preserved.

```bash
python scripts/verify_data.py
```

This command verifies the bundled files against `data/manifest.json` without requiring PyTorch. The data layout is:

```text
data/constance/{s1,s2,s3}/{doc,x}/target_N/{train,dev,test}.json
```

`doc` is ConDoc (8 targets); `x` is ConTwitter (10 targets). Labels are fixed as `FAVOR=0`, `AGAINST=1`, and `NONE=2`. The frozen manifest and `data/orders.json` define the evaluation inputs. See [data/README.md](data/README.md).

## Install the training environment

The released software supports Python 3.10–3.12. The recorded supplementary runs used Python 3.12, PyTorch 2.6.0 with CUDA 12.4, Transformers 4.56.0, and an NVIDIA RTX 4090. The paper recipe uses bfloat16 mixed precision and batch size 64; use a CUDA GPU with bfloat16 support. Full-backbone comparison runs require more GPU memory than the shared-LoRA path.

After activating the virtual environment above:

```bash
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
python -m pip install -r requirements.txt
python -m pip install --no-deps -e .
export TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/.cache/huggingface"
python -m explore.preflight
```

The first training run downloads `bert-base-uncased` from Hugging Face. A CUDA 12.4 Docker environment is also supplied:

```bash
docker build -t stancevault .
docker run --gpus all --rm -it -v "$PWD:/workspace/StanceVault" stancevault
```

## Run the primary study

```bash
# Preview the seven-stage matrix.
python scripts/run_primary.py

# Train 7 stages × 2 corpora × 3 orders × 3 seeds = 126 runs.
python scripts/run_primary.py --execute --skip-completed
```

For one cell:

```bash
python -m bird_stance.cli.train \
  --config configs/stages/stage7_contrastive_replay.yaml \
  --set data.corpus=x data.sequence=s1 seed=12
```

The primary recipe uses seeds `12, 13, 14`, orders `s1, s2, s3`, maximum input length 256, and at most 15 epochs per target. Full-backbone stages use learning rate `2e-5`; shared-LoRA stages use `1e-4`. The primary default budget is 64 records per target. All stages share the same released partitions. The best current-target development Macro-F1 checkpoint is restored before memory writing; test performance is used for reporting, not configuration or checkpoint selection.

The [original checkpoint archive](https://huggingface.co/PhaaNe/BIRD_checkpoint) contains the resolved configuration, runtime environment, log, metrics and selected target checkpoints for each of the 126 reported runs (Stages 1–7). These runs used GeForce RTX 3090 GPUs, Python 3.12.14, PyTorch 2.6.0 with CUDA 12.4 and Transformers 4.56.0. The resolved settings match the released stage recipes after substituting paths, corpus, order and seed.

The authors fixed hyperparameters before the original runs. They used 2e-5 for Stage 3 and 1e-4 for Stage 4 without tuning the rates independently. Development macro-F1 selected the checkpoint within each run. Test scores did not guide configuration selection. The later no-memory comparison varied both learning rates separately from the original study.

Training writes new artifacts under `outputs/`. The primary numerical records remain in `results/primary/`. The controlled reruns used RTX 4090 GPUs and a separate evaluation implementation. Compare stage increments within each study. Matching configuration and seed across platforms does not guarantee identical training trajectories.

## Run the supplementary study

The frozen supplementary manifest contains 46 configurations, each with 18 corpus–order–seed cells. It includes independent baselines, component controls, full-backbone paths, anchoring controls, memory/replay sensitivity, optimization-budget controls, and reduced-data experiments. The manifest and YAML files specify each intervention.

```bash
# Preview all 828 cells.
python -m explore.run --tier all

# Run all reported supplementary configurations.
python -m explore.run --tier all --execute --skip-completed

# Or run one configuration and one cell.
python -m explore.run --only stancevault \
  --corpora x --orders s1 --seeds 12 --execute --skip-completed
```

New supplementary runs are written under `explore/outputs/runs/`, separately from the archived `results/supplementary/runs/`. To aggregate new runs:

```bash
python -m explore.collect
```

Runner overrides require a separate `--tag`; a completed cell is protected from accidental replacement. `--skip-completed` skips finished runs, while an incomplete cell restarts from the beginning. Multiple workers must use disjoint cells; `--shards` and `--shard-index` partition the matrix. Use `python -m explore.run --help` for the complete interface.

## Interpret the metrics

Macro-F1 is computed from pooled test predictions, rather than averaging target-level F1 values. Forgetting averages, over earlier targets, the difference between each target's best score from acquisition through the penultimate step and its final score. The last target is excluded, and negative values are retained.

Primary tables report the sample SD of three seed means after averaging orders within each seed. Supplementary tables report SD across the nine order–seed cells. Paired effects match the same order and seed; confidence intervals and adjusted tests follow the comparison families stated in the manuscript. The archive replay preserves the original planned Holm families through a sorted p-value ledger; distributing only reported configurations does not silently reduce the multiplicity correction. New training results receive their own analysis from `explore.collect`. The crossed cells share three seeds and three orders and do not represent nine independently sampled target streams. Copied external benchmark scores are contextual comparisons, not paired runs in this implementation.

## Verify the software

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests explore/tests -q
python -m explore.smoke
```

The smoke test uses a tiny local BERT model and synthetic data; its scores are software checks and are excluded from scientific results. The included tests use synthetic fixtures.
