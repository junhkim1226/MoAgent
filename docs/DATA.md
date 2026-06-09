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

The split files define the train/test membership used by MoAgent. The reference
tables are cached resources for pathway activity, transcription-factor activity,
and drug-target annotation.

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
| `data/clue.io/instinfo_beta.txt` | no | CLUE/LINCS sample metadata. Preprocessing filters this file by cell line, perturbation type, failure status, and split membership. |
| `data/clue.io/compoundinfo_beta.txt` | no | CLUE/LINCS compound metadata. Used to map perturbation IDs to canonical SMILES. |
| `data/clue.io/compoundinfo_beta_canonical.txt` | no | Optional precomputed canonical-SMILES table. Reused when present; otherwise generated from `compoundinfo_beta.txt`. |
| `data/clue.io/geneinfo_beta.txt` | no | CLUE/LINCS gene metadata used by expression lookup and gene ID handling. |
| `data/clue.io/level4_beta_trt_cp_n1805898x12328.gctx` | no | Compound perturbation Level 4 expression matrix used for compound signature evidence. |
| `data/clue.io/level4_beta_trt_xpr_n420583x12328.gctx` | no | Over-expression Level 4 expression matrix used for XPR perturbation evidence. |
| `data/clue.io/level4_beta_trt_sh_n453175x12328.gctx` | no | shRNA Level 4 expression matrix used for knockdown perturbation evidence. |
| `data/processed/lincs_level4_v1/` | no | Versioned preprocessing output directory. Contains metadata, manifest, and checksums. |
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

By default this prepares the configured A549 split from
`configs/data/lincs_level4.yaml`. To process a specific cell line:

```bash
CELL=A549 scripts/process_data.sh
```

To intentionally process multiple configured split files, pass an explicit list:

```bash
CELLS="A549 MCF7 PC3" scripts/process_data.sh
```

The command writes versioned processed files to:

```text
data/processed/lincs_level4_v1/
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

## How Splits Are Applied

MoAgent uses `data/split/{CELL}_train.tsv` and `{CELL}_test.tsv` directly. Each
file must contain a `sample_id` column. Train/test membership is determined only
by these files.

The current preprocessing keeps compound perturbations that satisfy:

- `cell_iname` equals the requested cell line
- `pert_type == "trt_cp"`
- `failure_mode` is empty
- `sample_id` appears in the selected split file
- the compound has a canonical SMILES entry

It does not apply perturbation-time or perturbation-dose restrictions unless you
add them in `configs/data/lincs_level4.yaml`.

Knockdown (`trt_xpr`) and shRNA (`trt_sh`) metadata are filtered by cell line,
non-empty `cmap_name`, and empty `failure_mode`; they are shared by the train and
test runtime metadata.

## Manifest And Checksums

`data/processed/lincs_level4_v1/manifest.json` records:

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
