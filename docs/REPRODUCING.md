# Reproducing Manuscript Runs

Use the dedicated `reproduce` branch for manuscript reproduction:

```bash
git switch reproduce
```

If the branch is not present locally:

```bash
git fetch origin
git switch -c reproduce origin/reproduce
```

Development branches may include usability, GUI, documentation, or experimental
feature changes. Use them for day-to-day work, but do not treat them as the
canonical manuscript reproduction state unless the manuscript or release notes
explicitly say so.

## Benchmark Data Boundary

The manuscript benchmark uses tracked test splits:

```text
data/split/A549_test.tsv
data/split/MCF7_test.tsv
data/split/PC3_test.tsv
```

Prepare benchmark metadata before generating reproduction scripts:

```bash
CONFIG=configs/data/lincs_benchmark.yaml SEARCH_POOL=benchmark scripts/process_data.sh
```

This mode uses `data/split/{CELL}_train.tsv` and `{CELL}_test.tsv` directly.
Train/test membership is determined only by those files. See
[DATA_CONTRACT.md](DATA_CONTRACT.md) for the reproducible data boundary.

## Generate Local Scripts

Generate chunked scripts for the standard setting:

```bash
python scripts/generate_reproduction_scripts.py \
  --cell A549 \
  --split test \
  --chunks 16 \
  --out-dir jobscript
```

Generate chunked scripts for the target-blind setting:

```bash
python scripts/generate_reproduction_scripts.py \
  --cell A549 \
  --split test \
  --chunks 16 \
  --out-dir jobscript \
  --prefix a549_test_target_blind \
  --log-name reproduce_a549_test_target_blind \
  --exclude-target-genes
```

Run one generated chunk:

```bash
bash jobscript/a549_test_reproduce_0.sh
```

Repeat generation for `A549`, `MCF7`, and `PC3`.

## Generate Slurm Scripts

Generate scripts with scheduler headers and submit them from the repository
root:

```bash
python scripts/generate_reproduction_scripts.py \
  --cell A549 \
  --split test \
  --chunks 16 \
  --scheduler slurm \
  --partition 16core \
  --out-dir jobscript

sbatch jobscript/a549_test_reproduce_0.sh
```

The generator does not set an SBATCH memory option by default. Keep that behavior
unless your cluster policy explicitly requires otherwise.

## Default Manuscript Settings

The generator defaults match the manuscript MoAgent setting:

```text
RUN_MODE=full
LLM_PROVIDER=openai
MODEL=gpt-4.1
MAX_REPLANS=3
MAX_EXPANSION_ITERATIONS=2
BindingDB oracle evidence enabled
KG evidence enabled
DTI evidence enabled
Structure evidence disabled
```

Use these flags only for intentional ablations or smoke checks:

```bash
--run-mode precompute
--disable-kg
--disable-dti
--no-bindingdb-oracle
--disable-expansion
```

## Experimental Paths Not Used By Default

Boltz and DESeq2-based GSEA connectivity are experimental paths. Do not enable
them for canonical manuscript reproduction unless you are explicitly running a
new ablation:

```bash
DTI_PROVIDER=boltz
EXPRESSION_FORMAT=deseq
EXPRESSION_SEARCH_METHOD=gsea
```

Full reproduction requires many LLM calls and should be launched only when the
required API budget and compute allocation are available.

## Evaluation

After logs are complete, evaluate them with [EVALUATION.md](EVALUATION.md).
