# Documentation Map

This directory keeps operational details out of the top-level README. Start with
the smallest document that matches the task at hand.

| Document | Purpose |
| --- | --- |
| [QUICKSTART.md](QUICKSTART.md) | Minimal environment setup, CLUE/LINCS placement, metadata preparation, and smoke run. |
| [INSTALL.md](INSTALL.md) | Core Python install, environment variables, and lightweight checks. |
| [DATA.md](DATA.md) | Tracked data, external CLUE/LINCS inputs, external expression formats, preprocessing, and attribution. |
| [DATA_CONTRACT.md](DATA_CONTRACT.md) | Reproducible data boundary, search-pool policy, generated outputs, and manifest fields. |
| [RUNNING.md](RUNNING.md) | CLI wrappers, GUI workflow, run modes, search-pool choices, logs, and evidence toggles. |
| [EXTERNAL_QUERY.md](EXTERNAL_QUERY.md) | User-provided compound, SMILES, LINCS-like signatures, and DESeq2-style inputs. |
| [DTI_PROVIDERS.md](DTI_PROVIDERS.md) | BindingDB, DeepDTAGen, and experimental Boltz provider setup. |
| [NEO4J.md](NEO4J.md) | Optional SIGNOR-derived Neo4j knowledge graph. |
| [REPRODUCING.md](REPRODUCING.md) | Manuscript reproduction branch, benchmark metadata, generated scripts, and Slurm/local execution. |
| [EVALUATION.md](EVALUATION.md) | Evaluating completed reproduction logs. |
| [BOLTZ.md](BOLTZ.md) | Lower-level Boltz toolkit usage and troubleshooting. |

## Stability Notes

- Use the `reproduce` branch for manuscript reproduction.
- The Boltz DTI provider is experimental and can be compute-heavy.
- DESeq2-based GSEA connectivity for external RNA-seq inputs is experimental
  and should be interpreted as a compatibility/search mode rather than a direct
  replacement for LINCS Level 4 z-score similarity.
- Full benchmark reproduction launches many LLM calls. Confirm API budget and
  compute allocation before running it.
