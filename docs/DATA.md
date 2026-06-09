# Data Setup

MoAgent separates tracked, lightweight reference files from large external data.
Only the small files needed to define the benchmark and reference networks are
tracked in git.

## Tracked Data

These files are included in the repository:

```text
data/split/
  A549_train.tsv
  A549_test.tsv
  MCF7_train.tsv
  MCF7_test.tsv
  PC3_train.tsv
  PC3_test.tsv

data/kg/
  collectri_grn.csv
  progeny_network.csv
  hallmark_network.csv

data/chembl/
  chembl_target.tsv

data/uniprot/
  gene_symbol_to_uniprot_name.tsv

data/drug_target.json
```

The split files define the train/test membership used only for manuscript
benchmark and reproduction runs. Normal runtime preparation can build a search
pool directly from `instinfo_beta.txt` without requiring split files. The
reference tables are cached resources for pathway activity,
transcription-factor activity, and drug-target annotation.

## Data Inventory

| Path | Tracked | Role |
| --- | --- | --- |
| `data/split/A549_train.tsv` | yes | A549 training sample IDs. The pipeline uses the `sample_id` column directly. |
| `data/split/A549_test.tsv` | yes | A549 test sample IDs. Train/test membership is defined only by the split files. |
| `data/split/MCF7_train.tsv` | yes | Optional MCF7 training split. Process with `CELL=MCF7` or `CELLS=...`. |
| `data/split/MCF7_test.tsv` | yes | Optional MCF7 test split. |
| `data/split/PC3_train.tsv` | yes | Optional PC3 training split. Process with `CELL=PC3` or `CELLS=...`. |
| `data/split/PC3_test.tsv` | yes | Optional PC3 test split. |
| `data/kg/collectri_grn.csv` | yes | CollecTRI transcription-factor regulatory network used for TF activity evidence. |
| `data/kg/progeny_network.csv` | yes | PROGENy pathway response network used for pathway activity evidence. |
| `data/kg/hallmark_network.csv` | yes | Hallmark gene-set network used for pathway or gene-set evidence. |
| `data/chembl/chembl_target.tsv` | yes | Cached ChEMBL target mapping used when annotating candidate drug targets. |
| `data/uniprot/gene_symbol_to_uniprot_name.tsv` | yes | Cached UniProt mapping from gene symbols to UniProt names. |
| `data/drug_target.json` | yes | Drug-target reference map consumed by the MoAgent target evidence tools. |
| `data/clue.io/instinfo_beta.txt` | no | CLUE/LINCS sample metadata. Runtime preprocessing filters this file by cell line, perturbation type, failure status, and optional time/dose filters. Benchmark preprocessing additionally applies split membership. |
| `data/clue.io/compoundinfo_beta.txt` | no | CLUE/LINCS compound metadata. Used to map perturbation IDs to canonical SMILES. |
| `data/clue.io/compoundinfo_beta_canonical.txt` | no | Optional precomputed canonical-SMILES table. Reused when present; missing cached SMILES values are repaired from `compoundinfo_beta.txt` when possible. |
| `data/clue.io/geneinfo_beta.txt` | no | CLUE/LINCS gene metadata used by expression lookup and gene ID handling. |
| `data/clue.io/level4_beta_trt_cp_n1805898x12328.gctx` | no | Compound perturbation Level 4 expression matrix used for compound signature evidence. |
| `data/clue.io/level4_beta_trt_xpr_n420583x12328.gctx` | no | Over-expression Level 4 expression matrix used for XPR perturbation evidence. |
| `data/clue.io/level4_beta_trt_sh_n453175x12328.gctx` | no | shRNA Level 4 expression matrix used for knockdown perturbation evidence. |
| `data/processed/lincs_level4_runtime/` | no | Default runtime preprocessing output directory. Contains search-pool metadata, manifest, and checksums. |
| `data/processed/lincs_level4_benchmark/` | no | Benchmark preprocessing output directory when using `configs/data/lincs_benchmark.yaml`. |
| `data/clue.io/processed/` | no | Runtime metadata copy used by default CLI/script paths. |
| `data/signor/raw/all_data_31_07_25.tsv` | no | Raw SIGNOR interaction export used to build the optional Neo4j KG. |
| `data/signor/processed/nodes.csv` | no | Neo4j import nodes generated from SIGNOR. |
| `data/signor/processed/edges.csv` | no | Neo4j import edges generated from SIGNOR. |

## External LINCS / CLUE Inputs

Download the LINCS/CLUE metadata and Level 4 matrices from the
[CLUE data dashboard](https://clue.io/releases/data-dashboard) or your
institution's approved mirror, then place them under `data/clue.io/`:

```text
data/clue.io/
  instinfo_beta.txt
  compoundinfo_beta.txt
  geneinfo_beta.txt
  level4_beta_trt_cp_n1805898x12328.gctx
  level4_beta_trt_xpr_n420583x12328.gctx
  level4_beta_trt_sh_n453175x12328.gctx
```

`compoundinfo_beta_canonical.txt` is optional. If present, MoAgent reuses it.
If absent, the preprocessing step canonicalizes `compoundinfo_beta.txt` with
RDKit and writes the canonicalized file to the processed output directory.

The GCTX files are large and should not be committed. Local symlinks are fine as
long as the filenames above resolve inside `data/clue.io/`.

## External Expression Inputs

External-query mode accepts user-provided expression files outside the tracked
data inventory. In external mode, these expression files are intended to be
paired with an explicitly supplied query SMILES. LINCS sample runs resolve
canonical SMILES from CLUE compound metadata. LINCS-like signatures can be
supplied as long-form `gene_symbol,z_score`, GCT-like
`Name/Description/<sample>` tables, or one-row wide matrices. DESeq2-style
RNA-seq result tables are supported with `EXPRESSION_FORMAT=deseq` when they
include a gene column plus `log2FoldChange` and preferably `stat`, `pvalue`, and
`padj`.

These external inputs still run against the local CLUE/LINCS Level 4 reference
matrices prepared above. They replace the query signature, not the runtime
reference space.

The DESeq2/GSEA path is experimental. It exists so external RNA-seq
differential-expression tables can be used in the same workflow, but DESeq
statistics are not directly comparable to LINCS Level 4 z-scores. Treat the
ranked GSEA-style connectivity output as a compatibility/search heuristic and
inspect results before drawing biological conclusions.

DESeq inputs are handled as ranked differential-expression results. MoAgent uses
the `log2FoldChange` vector for pathway and TF activity, uses
`padj <= DESEQ_ALPHA` and `abs(log2FoldChange) >= DESEQ_LFC_THRESHOLD` for DEG
extraction, and uses ranked up/down gene sets for GSEA-style LINCS connectivity
search rather than direct cosine similarity against Level 4 z-scores. This
applies to compound signature search and external-query XPR evidence. The GSEA
query sets use up to `EXPRESSION_GSEA_TOP_K` genes per direction and default to
`log2FoldChange` ranking unless `DESEQ_SCORE_COLUMN` is set.

If direct S3 downloads are appropriate for your environment, the LINCS2020 files
used by this pipeline can be fetched with:

```bash
mkdir -p data/clue.io

wget -P data/clue.io \
  https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/instinfo_beta.txt \
  https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/compoundinfo_beta.txt \
  https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/geneinfo_beta.txt

wget -P data/clue.io \
  https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_cp_n1805898x12328.gctx \
  https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_xpr_n420583x12328.gctx \
  https://s3.amazonaws.com/macchiato.clue.io/builds/LINCS2020/level4/level4_beta_trt_sh_n453175x12328.gctx
```

Approximate sizes are 644 MB for `instinfo_beta.txt`, 89 GB for the compound
Level 4 GCTX, 17 GB for the over-expression GCTX, and 22 GB for the shRNA GCTX.
Use shared storage or symlinks where appropriate.

## Preprocess Runtime Metadata

Run:

```bash
scripts/process_data.sh
```

By default this prepares the A549 runtime search pool from
`configs/data/lincs_runtime.yaml`. The runtime pool does not require
`data/split/*.tsv`. To process a specific cell line:

```bash
CELL=A549 scripts/process_data.sh
```

To intentionally process multiple configured cell lines, pass an explicit list:

```bash
CELLS="A549 MCF7 PC3" scripts/process_data.sh
```

The default runtime pool is `SEARCH_POOL=filtered`, using the configured filters
in `configs/data/lincs_runtime.yaml`:

```text
cell line + trt_cp + no failure_mode + 24 h + 10 uM + canonical SMILES
```

Override time and dose filters from the shell. Multiple values can be separated
by spaces or commas:

```bash
PERT_TIME="6 24" PERT_DOSE="1,10" scripts/process_data.sh
PERT_TIME="6 24" PERT_TIME_UNIT=h PERT_DOSE="0.1 1 10" PERT_DOSE_UNIT=uM scripts/process_data.sh
```

Use every usable compound perturbation for the cell line by selecting the full
runtime pool:

```bash
SEARCH_POOL=all scripts/process_data.sh
# SEARCH_POOL=full is accepted as an alias.
```

Use the manuscript benchmark splits only when reproducing the benchmark:

```bash
CONFIG=configs/data/lincs_benchmark.yaml SEARCH_POOL=benchmark scripts/process_data.sh
```

The command writes versioned processed files to:

```text
data/processed/lincs_level4_runtime/
```

It also copies runtime metadata to:

```text
data/clue.io/processed/
```

The runtime copy keeps the default MoAgent CLI paths short and stable. Disable
that copy with:

```bash
NO_RUNTIME_COPY=1 scripts/process_data.sh
```

Validate expected inputs and outputs:

```bash
COMMAND=validate scripts/process_data.sh
```

Print the generated manifest:

```bash
COMMAND=manifest scripts/process_data.sh
```

## Search Pool Modes

MoAgent supports three preprocessing modes:

- `filtered`: default runtime mode. Uses all compound perturbations that pass
  cell line, failure, time, dose, unit, and SMILES filters.
- `all`: runtime mode with no time or dose restriction. It still filters by cell
  line, `trt_cp`, failure status, and canonical SMILES.
- `benchmark`: manuscript reproduction mode. Uses
  `data/split/{CELL}_train.tsv` and `{CELL}_test.tsv` directly. Each file must
  contain a `sample_id` column, and train/test membership is determined only by
  these files. Time and dose metadata filters are ignored in this mode.

The runtime modes keep compound perturbations that satisfy:

- `cell_iname` equals the requested cell line
- `pert_type == "trt_cp"`
- `failure_mode` is empty
- configured time/dose filters when `SEARCH_POOL=filtered`
- the compound has a canonical SMILES entry

The benchmark mode applies the same basic cell/type/failure/SMILES filters and
then restricts compound perturbations to the selected split files; time and dose
filters are not applied. If a cached canonical-SMILES table has blank entries,
the preprocessing step tries to recover them from raw `compoundinfo_beta.txt`
before applying split membership. If a split sample still lacks recoverable
SMILES metadata, the pipeline reports those sample IDs explicitly.

Knockdown (`trt_xpr`) and shRNA (`trt_sh`) metadata are filtered by cell line,
non-empty `cmap_name`, and empty `failure_mode`; they are shared by the train and
test runtime metadata.

## Manifest And Checksums

`manifest.json` records:

- config path and hash
- base directory
- input file paths, sizes, and SHA256 checksums
- output file paths, sizes, and SHA256 checksums
- per-cell row counts
- filter settings
- git commit when available

`checksums.sha256` is written next to the manifest.

## Optional SIGNOR Data For Neo4j

Neo4j KG evidence is built from SIGNOR interaction data. The raw SIGNOR download
is not tracked. Place it at:

```text
data/signor/raw/all_data_31_07_25.tsv
```

Then generate processed node and edge CSVs:

```bash
python scripts/prepare_signor_kg.py \
  --raw data/signor/raw/all_data_31_07_25.tsv \
  --out-dir data/signor/processed
```

Continue with [NEO4J.md](NEO4J.md) to import the processed CSVs.

## Data Attribution

MoAgent depends on external scientific resources. When redistributing outputs or
publishing results, cite and follow the terms for the relevant resources,
including LINCS/CLUE, SIGNOR, CollecTRI, PROGENy, MSigDB/Hallmark, ChEMBL, and
UniProt.
