# External Query Mode

External-query mode runs MoAgent on a user-provided compound rather than a LINCS
`sample_id`. Provide a query identifier and SMILES string, then pair it with an
expression signature file when transcriptomic evidence is available. In LINCS
sample runs, the SMILES is resolved from CLUE compound metadata; in external
runs, provide it explicitly.

External queries still use the local CLUE/LINCS Level 4 matrices and processed
metadata as the perturbational reference space. The external expression file is
the query response, not a replacement for the LINCS reference.

## Minimal Example

```bash
QUERY_ID=afatinib_example \
SMILES='CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1' \
EXPRESSION_FILE=examples/external_query/afatinib_a549_expression.csv \
RUN_MODE=precompute \
scripts/run_external_signature.sh
```

Disable heavier evidence streams for a quick parser/evidence smoke check:

```bash
QUERY_ID=afatinib_example \
SMILES='CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1' \
EXPRESSION_FILE=examples/external_query/afatinib_a549_expression.csv \
RUN_MODE=precompute \
NO_STRUCTURE=1 \
NO_EXPRESSION=1 \
NO_PATHWAY=1 \
NO_TF=1 \
NO_KG=1 \
NO_DTI=1 \
NO_XPR=1 \
NO_EXPANSION=1 \
scripts/run_external_signature.sh
```

The equivalent direct CLI is:

```bash
moagent \
  --query-id afatinib_example \
  --smiles 'CN(C)CC=CC(=O)Nc1cc2c(Nc3ccc(F)c(Cl)c3)ncnc2cc1OC1CCOC1' \
  --expression-file examples/external_query/afatinib_a549_expression.csv \
  --cell_id A549 \
  --precompute-only \
  --no-structure \
  --no-expression \
  --no-pathway \
  --no-tf \
  --no-kg \
  --no-dti \
  --no-xpr \
  --no-expansion \
  --logging
```

The repository includes this example expression signature at
`examples/external_query/afatinib_a549_expression.csv`. It was exported from the
LINCS A549 afatinib sample `ERAM001_A549_24H_X2_B21:N18`; source metadata is in
`examples/external_query/afatinib_a549_metadata.json`.

## LINCS-Like Expression Formats

Long format:

```csv
gene_symbol,z_score
EGFR,1.25
MAPK1,-0.82
```

Wide one-row matrix:

```text
sample_id    EGFR    MAPK1
query        1.25    -0.82
```

GCT-like files with `Name`, `Description`, and one sample/value column are also
accepted. Use `--expression-gene-column` and `--expression-value-column` when a
file has non-standard column names or multiple sample columns. Expression values
should be signed perturbation statistics such as z-scores or log fold changes.

If only `--smiles` is supplied, MoAgent can use structure and DTI evidence, but
expression, pathway, TF, DEG, and XPR evidence are skipped. For target
deconvolution driven by transcriptomics, pair the SMILES with a LINCS-like
signature or a DESeq2-style differential-expression table.

## DESeq2-Style RNA-Seq Inputs

DESeq2-style result tables are accepted with `EXPRESSION_FORMAT=deseq` when they
include a gene column plus `log2FoldChange` and preferably `stat`, `pvalue`, and
`padj`:

```csv
gene,log2FoldChange,stat,pvalue,padj
EGFR,2.31,7.45,9.1e-14,1.8e-10
MYC,-1.63,-5.26,1.4e-07,3.9e-05
```

```bash
QUERY_ID=my_rnaseq_query \
SMILES='...' \
EXPRESSION_FILE=results/deseq2_table.csv \
EXPRESSION_FORMAT=deseq \
EXPRESSION_SEARCH_METHOD=gsea \
DESEQ_ALPHA=0.05 \
DESEQ_LFC_THRESHOLD=1.0 \
scripts/run_external_deseq.sh
```

This path is experimental. DESeq statistics are not on the same scale as LINCS
Level 4 z-scores, so MoAgent uses a ranked GSEA-style connectivity score rather
than direct cosine similarity. Pathway and TF activity use the
`log2FoldChange` vector by default. DEG extraction uses
`padj <= DESEQ_ALPHA` and `abs(log2FoldChange) >= DESEQ_LFC_THRESHOLD`.

GSEA-specific controls:

```bash
EXPRESSION_SEARCH_METHOD=gsea
EXPRESSION_SEARCH_DIRECTION=reverse
EXPRESSION_GSEA_TOP_K=100
DESEQ_SCORE_COLUMN=stat
```

The same GSEA routing is used for external-query XPR evidence when the input
format is DESeq. Interpret the results as a compatibility/search heuristic and
inspect outputs before treating them as biological conclusions.

## Smoke Tests

Regenerate an external expression CSV from a local GCTX sample and run a
lightweight smoke test:

```bash
MOAGENT_VENV=tmp/public-release-venv scripts/smoke_external_query_from_gctx.sh
```

By default, the script disables heavier evidence computations and verifies that
the generated query can be loaded and used for DEG extraction. Set
`FULL_EVIDENCE=1` to also run structure, expression-similarity, pathway, and TF
evidence on the generated input.

Smoke-test DESeq input parsing and DEG extraction:

```bash
scripts/smoke_external_query_deseq.sh
```

This uses `examples/external_query/afatinib_a549_pseudo_deseq.csv`, a
DESeq2-like table generated from the tracked LINCS z-score signature. By
default it avoids the large GCTX expression scan; set `FULL_EVIDENCE=1` only
when you intentionally want to exercise GSEA expression search too.

Regenerate the pseudo-DESeq file:

```bash
python scripts/make_pseudo_deseq_from_zscore.py \
  examples/external_query/afatinib_a549_expression.csv \
  examples/external_query/afatinib_a549_pseudo_deseq.csv
```

The conversion uses `stat = z_score`, pseudo
`log2FoldChange = z_score`, `lfcSE = 1`, a scaled two-sided normal p-value, and
BH-adjusted `padj`. It is not a substitute for running DESeq2 on RNA-seq count
data.

## Bounded Full DESeq Workflow

Preview the command first:

```bash
DRY_RUN=1 scripts/run_external_deseq_full.sh
```

Run the bounded full workflow:

```bash
scripts/run_external_deseq_full.sh
```

For real input:

```bash
QUERY_ID=my_rnaseq_query \
SMILES='...' \
EXPRESSION_FILE=results/deseq2_table.csv \
scripts/run_external_deseq_full.sh
```

The script defaults to `RUN_MODE=full`, `EXPRESSION_FORMAT=deseq`,
`EXPRESSION_SEARCH_METHOD=auto`, and one refinement/expansion iteration. It
requires the selected LLM provider credentials, for example `OPENAI_API_KEY` for
the default OpenAI provider.
