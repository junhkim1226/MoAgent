# MoAgent

**Target deconvolution from perturbational transcriptomics via hypothesis-driven multi-agent reasoning**

Jun Hyeong Kim, Jisu Seo, Seokhyun Moon, Joongwon Lee, Taein Kim, Sang-Gyu Kim,
and Woo Youn Kim.

Given a compound structure and the transcriptional response it induces,
MoAgent asks: **which target proteins best explain this perturbation, and what
evidence supports them?**

MoAgent is a multi-agent framework for mechanism-of-action (MoA) elucidation
and target deconvolution from perturbational transcriptomics. It starts from a
compound perturbation, represented by a SMILES string and a perturbed
gene-expression response, then gathers mechanistic evidence, proposes and checks
target hypotheses, revises unsupported claims, and returns ranked target genes
with evidence-linked reasoning traces.

MoAgent is organized around a simple flow:

- **Query:** compound SMILES plus a perturbed transcriptomic response.
- **Reference:** LINCS L1000 Level 4 as the required runtime reference space,
  with external signed signatures and DESeq2-style bulk RNA-seq query tables
  supported.
- **Reasoning:** multi-agent hypothesis generation, evidence gathering,
  verification, replanning, and target expansion.
- **Result:** ranked target genes, MoA narrative, final evidence report, and
  full CSV/JSON/Markdown reasoning artifacts.

## What MoAgent Does

MoAgent turns compound-induced transcriptomic responses into evidence-backed
target deconvolution hypotheses. It is built for transcriptomic target
deconvolution, not just LINCS sample lookup.

The core query is a compound SMILES paired with a gene-expression response: a
LINCS L1000 Level 4 signature, a user-provided signed expression profile, or a
DESeq2-style bulk RNA-seq differential-expression table. In LINCS workflows, the
`sample_id` resolves both the Level 4 signature and canonical SMILES from CLUE
metadata. In external workflows, provide the SMILES explicitly. Current MoAgent
runs still require local CLUE/LINCS Level 4 data as the perturbational reference
space for matching and evidence lookup, but the query itself does not have to be
a LINCS `sample_id`.

Given a compound SMILES and expression response, MoAgent can:

- Search perturbational reference signatures for transcriptional analogs.
- Infer DEG, pathway, and transcription-factor activity evidence from the query
  response.
- Combine KG connectivity, DTI evidence, and XPR knockdown checks to test target
  hypotheses.
- Replan or expand unsupported hypotheses instead of stopping at a single
  nearest-neighbor match.
- Produce ranked target genes, a MoA narrative, a final evidence report, and the
  evidence tables/prompts behind the result.

## GUI At A Glance

MoAgent includes a local workbench for users who want to configure runs without
editing shell commands:

```bash
scripts/start_gui.sh
```

![MoAgent Workbench showing ranked targets, final report preview, and job history](docs/assets/moagent-gui-demo.png)

The interface is organized around one active run:

```text
Status bar: branch, Python, API keys, data readiness

Run Output: live log, structured run summary, artifact list, file preview
Jobs:       previous/current jobs, stop button, report/trajectory downloads

Data Preparation: cell line, search pool, LINCS metadata filters, validation
Run Setup:        LINCS vs external input, evidence toggles, DTI provider,
                  LLM/model settings, run parameters, paths and services
```

Use **Dry run** to inspect the exact command before launching a job. Completed
GUI runs show top ranked targets, report previews, downloadable Markdown
reports, and the full trajectory archive.

## Outputs

With logging enabled, each run writes a query-specific directory under
`log/<RUN_NAME>/` or the `LOG_DIR` you set:

```text
run.log                         Chronological execution log
prompts/*.txt                   Prompt/response trace for LLM-backed steps
P1_perception_*.csv/json        Structure, expression, pathway, TF, DEG evidence
P2_planning_*.json              Initial and refined hypothesis plans
P3_insilico_*.json              KG, DTI, and XPR verification results
P4_expansion_*.json             Optional target-expansion checks
P5_report_ranked_targets.md     CSV-formatted ranked target table
P5_report_moa_narrative.md      Short mechanism-of-action narrative
P5_report_final_report.md       Evidence-linked final report
```

The GUI reads these same artifacts, previews CSV/JSON/Markdown outputs, and can
download either report-only bundles or the full trajectory.

## Quick Start

Use Python 3.11:

```bash
git clone <PUBLIC_REPO_URL>
cd MoAgent

conda create -n moagent python=3.11 -y
conda activate moagent
python -m pip install -e .

cp .env.example .env
```

MoAgent uses LINCS L1000 Level 4 as its default perturbational reference space.
Place the required CLUE/LINCS files under `data/clue.io/`, then build runtime
metadata:

```bash
scripts/process_data.sh
```

Run a lightweight evidence-gathering check without LLM inference:

```bash
scripts/run_lincs_query.sh
```

Choose a scenario-specific wrapper for other query types:

```bash
scripts/run_lincs_query.sh        # LINCS sample_id; SMILES resolved from CLUE metadata
scripts/run_external_signature.sh # SMILES + LINCS-like signed expression table
scripts/run_external_deseq.sh     # SMILES + DESeq2-style bulk RNA-seq table
scripts/run_smiles_dti.sh         # SMILES-only structure/DTI-oriented check
```

Run a full example after adding the required provider key to `.env` or the
shell:

```bash
RUN_MODE=full OPENAI_API_KEY=... scripts/run_lincs_query.sh
```

For a slower but more guided local workflow:

```bash
scripts/start_gui.sh
```

See [docs/QUICKSTART.md](docs/QUICKSTART.md) for the complete first-run path.

The manuscript evaluates MoAgent on 270 kinase-inhibitor perturbation profiles
across A549, MCF7, and PC3 under two settings:

- **Standard:** direct target annotations from retrieved reference compounds are
  available to the workflow.
- **Target-blind:** explicit drug-target links are withheld to emulate de novo
  target deconvolution.

## Documentation

| Start here | Use this when you need |
| --- | --- |
| [docs/README.md](docs/README.md) | The full documentation map. |
| [docs/QUICKSTART.md](docs/QUICKSTART.md) | A minimal install, data prep, and smoke run. |
| [docs/INSTALL.md](docs/INSTALL.md) | Environment variables and install checks. |
| [docs/DATA.md](docs/DATA.md) | CLUE/LINCS files, tracked data, external expression inputs, and preprocessing. |
| [docs/RUNNING.md](docs/RUNNING.md) | CLI wrappers, GUI usage, run modes, and evidence toggles. |
| [docs/EXTERNAL_QUERY.md](docs/EXTERNAL_QUERY.md) | Running MoAgent on a user-provided compound or expression table. |
| [docs/DTI_PROVIDERS.md](docs/DTI_PROVIDERS.md) | BindingDB, DeepDTAGen, and Boltz DTI provider setup. |
| [docs/NEO4J.md](docs/NEO4J.md) | Optional SIGNOR-derived Neo4j knowledge graph setup. |
| [docs/REPRODUCING.md](docs/REPRODUCING.md) | Manuscript reproduction scripts and branch guidance. |
| [docs/EVALUATION.md](docs/EVALUATION.md) | Evaluating completed reproduction logs. |

Optional Boltz structural prediction notes are kept in
[docs/BOLTZ.md](docs/BOLTZ.md).

## Reproduction Note

For manuscript reproduction, use the dedicated `reproduce` branch and follow
[docs/REPRODUCING.md](docs/REPRODUCING.md):

```bash
git switch reproduce
```

The active development branches may include usability, GUI, documentation, or
experimental feature changes that are useful for day-to-day work but should not
be treated as the canonical manuscript reproduction state.

## Experimental Components

Two components are currently experimental and should be enabled deliberately:

- **Boltz DTI provider:** structure-based protein-ligand prediction can be
  computationally heavy, may download model assets on first use, and should be
  run on an appropriate compute node with bounded `BOLTZ_MAX_TARGETS`.
- **DESeq2-based GSEA connectivity:** external RNA-seq differential-expression
  tables are routed through a ranked GSEA-style LINCS/XPR search because DESeq
  statistics are not directly comparable to LINCS Level 4 z-scores. Treat this
  path as an experimental compatibility mode and inspect outputs carefully.

These paths are documented in [docs/DTI_PROVIDERS.md](docs/DTI_PROVIDERS.md)
and [docs/EXTERNAL_QUERY.md](docs/EXTERNAL_QUERY.md).

## Repository Layout

```text
src/moagent/          Python package and command-line entry points
configs/data/         Data preparation configuration
data/split/           Tracked train/test benchmark splits
data/kg/              Tracked pathway and TF reference networks
data/chembl/          Tracked ChEMBL target mapping cache
data/uniprot/         Tracked UniProt mapping cache
docs/                 User and reproduction documentation
scripts/              Reproducible helper scripts
tests/fixtures/       Tiny fixture for smoke tests
examples/             External-query example inputs
external/             Ignored external code, weights, services, and assets
```

## Citation

If you use this code, please cite the manuscript:

```bibtex
@misc{kim2026moagent,
  title = {Target deconvolution from perturbational transcriptomics via hypothesis-driven multi-agent reasoning},
  author = {Kim, Jun Hyeong and Seo, Jisu and Moon, Seokhyun and Lee, Joongwon and Kim, Taein and Kim, Sang-Gyu and Kim, Woo Youn},
  year = {2026},
  note = {Manuscript submitted}
}
```

Please also cite the underlying data resources listed in
[docs/DATA.md](docs/DATA.md).

## License

MoAgent is released under the MIT License. See [LICENSE](LICENSE).
