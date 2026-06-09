# Boltz Toolkit Documentation

Boltz support in MoAgent is experimental. It can download model assets and run
structure prediction, so use it deliberately, keep `BOLTZ_MAX_TARGETS` bounded,
and run it on an appropriate compute node rather than a shared login node.

A streamlined Python toolkit for protein-ligand complex structure prediction
using the Boltz CLI and direct UniProt sequence fetching.

## Overview

The MinimalBoltzToolkit provides an efficient interface for:
- Predicting protein-ligand complex structures from gene names and SMILES
- Batch processing multiple drug-target pairs
- Automatic protein sequence retrieval from UniProt
- Comprehensive result summarization with affinity predictions

## Installation

### Prerequisites

1. **Install Boltz in a separate `uv` environment**:
```bash
uv venv external/boltz/.venv --python 3.11
source external/boltz/.venv/bin/activate
uv pip install -U pip

# GPU/CUDA environment
uv pip install "boltz[cuda]"

# CPU-only environment
# uv pip install boltz
```

2. **Confirm the CLI is available**:
```bash
boltz --help
```

3. **Expose the Boltz executable when running MoAgent**:
```bash
export PATH="$PWD/external/boltz/.venv/bin:$PATH"
```

The core MoAgent environment already includes the Python dependencies used by
`src/moagent/boltz_toolkit.py`. Boltz itself is kept separate because it can
install a larger PyTorch/CUDA stack and download model weights on first use.

## Quick Start

### As a MoAgent DTI Provider

MoAgent can call Boltz as the selected DTI provider. Only one DTI provider is
used per run, so use separate runs to compare Boltz with `deepdta` or
`bindingdb`.

```bash
DTI_PROVIDER=boltz \
BOLTZ_MAX_TARGETS=3 \
scripts/run_lincs_query.sh
```

Boltz is substantially heavier than BindingDB and DeepDTAGen. The wrapper uses
CPU-oriented lightweight defaults unless overridden:

```bash
DTI_PROVIDER=boltz \
BOLTZ_DEVICE=cuda \
BOLTZ_MAX_TARGETS=5 \
BOLTZ_RECYCLING_STEPS=3 \
BOLTZ_DIFFUSION_SAMPLES=1 \
BOLTZ_SAMPLING_STEPS=50 \
scripts/run_lincs_query.sh
```

Run a small DHFR-methotrexate smoke test before launching a full MoAgent run:

```bash
BOLTZ_DEVICE=cuda scripts/smoke_boltz.sh
```

Use `BOLTZ_DEVICE=cpu` if the environment was installed without CUDA support.

### Single Prediction

Predict a single protein-ligand complex:

```bash
# Basic usage with gene name and SMILES
python src/moagent/boltz_toolkit.py \
  --gene EGFR \
  --smiles "CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5"

# With custom parameters
python src/moagent/boltz_toolkit.py \
  --gene BRAF \
  --smiles "CC1=C(C=C(C=C1)F)NC(=O)NC2=CC=C(C=C2)Cl" \
  --output results/BRAF \
  --recycling-steps 1 \
  --diffusion-samples 1 \
  --sampling-steps 20 \
  --no-msa \
  --device cuda
```

### Batch Processing with protein_dict.json

Process multiple drug-target pairs from a structured JSON file:

```bash
# Process all targets
python src/moagent/boltz_toolkit.py --protein-dict protein_dict.json --output output_dir

# Process only true targets
python src/moagent/boltz_toolkit.py \
    --protein-dict protein_dict.json \
    --filter-targets true \
    --output results/true_targets

# Process with optimized settings for speed
python src/moagent/boltz_toolkit.py \
    --protein-dict protein_dict.json \
    --no-msa \
    --no-potentials \
    --recycling-steps 1 \
    --diffusion-samples 3
```

## Python API Usage

### Basic Usage

```python
from boltz_toolkit import MinimalBoltzToolkit

# Initialize toolkit
toolkit = MinimalBoltzToolkit(
    device="cuda",
    recycling_steps=3,
    diffusion_samples=5,
    use_msa_server=True,
    use_potentials=True
)

# Single prediction
result = toolkit.predict_from_gene(
    gene_name="EGFR",
    ligand_smiles="CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5",
    output_dir="results/EGFR-erlotinib"
)

if result.get("pipeline_complete"):
    print(f"Prediction successful!")
    print(f"Generated {len(result['structures'])} structures")
    print(f"Output: {result['output_dir']}")
else:
    print(f"Prediction failed: {result.get('error')}")
```

### Batch Processing

```python
# Process from protein_dict.json
results = toolkit.predict_from_protein_dict(
    protein_dict_path="protein_dict.json",
    output_base_dir="batch_results",
    filter_targets="all",  # "all", "true", or "explored"
    save_summary=True
)

# Process custom gene-drug pairs
gene_drug_pairs = [
    {"gene_name": "EGFR", "smiles": "...", "drug_name": "erlotinib"},
    {"gene_name": "BRAF", "smiles": "...", "drug_name": "vemurafenib"},
    {"gene_name": "ALK", "smiles": "...", "drug_name": "crizotinib"}
]

results = toolkit.batch_predict_genes(
    gene_drug_pairs=gene_drug_pairs,
    output_base_dir="custom_batch",
    save_summary=True
)
```

### Result Summarization

```python
# Summarize results from output directory
summary = MinimalBoltzToolkit.summarize_results(
    results_dir="output_dir",
    output_file="summary.json"
)

# Access summary data
for drug, targets in summary.items():
    print(f"\nDrug: {drug}")
    for gene, predictions in targets.items():
        print(f"  Target: {gene}")
        for pred in predictions:
            print(f"    Structure: {pred['predicted_structure']}")
            print(f"    Affinity: {pred.get('affinity', 'N/A')}")
            print(f"    Confidence: {pred.get('confidence', {})}")
```

## Configuration Parameters

### Core Parameters

| Parameter | Default | Description |
|-----------|---------|-------------|
| `device` | `"cuda"` | Computing device (`"cuda"`, `"cuda:0"`, `"cuda:1"`, `"cpu"`) |
| `recycling_steps` | `3` | Number of recycling steps for structure refinement |
| `diffusion_samples` | `5` | Number of structure samples to generate |
| `sampling_steps` | `200` | Number of diffusion sampling steps |
| `use_msa_server` | `True` | Use MSA server for sequence alignment |
| `use_potentials` | `True` | Use FK steering for better physical plausibility |
| `prediction_timeout` | `1800` | Timeout in seconds (30 minutes default) |

### Performance Optimization

**For faster predictions (lower quality)**:
```python
toolkit = MinimalBoltzToolkit(
    recycling_steps=1,
    diffusion_samples=3,
    sampling_steps=100,
    use_msa_server=False,
    use_potentials=False
)
```

**For higher quality predictions**:
```python
toolkit = MinimalBoltzToolkit(
    recycling_steps=5,
    diffusion_samples=10,
    sampling_steps=300,
    use_msa_server=True,
    use_potentials=True
)
```

## Input File Formats

### protein_dict.json Structure

```json
{
  "CC1=C2C=C3C(=CC2=NN1)C(=O)N(C(=O)N3C)C4=CC=CC(=C4)C": {
    "name": "drug_name",
    "true_target": ["GENE1", "GENE2"],
    "explored_targets": ["GENE3", "GENE4"]
  }
}
```

### Custom Gene-Drug Pairs

```python
pairs = [
    {
        "gene_name": "EGFR",           # Required: gene symbol
        "smiles": "CC1=C...",          # Required: SMILES string
        "drug_name": "erlotinib"       # Optional: compound name
    }
]
```

## Output Structure

### Directory Organization

```
output_dir/
├── GENE1-drug1/
│   ├── input.yaml                    # Boltz input configuration
│   └── boltz_results_input/
│       └── predictions/
│           └── input/
│               ├── input_model_0.cif  # Predicted structures
│               ├── input_model_1.cif
│               ├── confidence_input_model_0.json
│               ├── confidence_input_model_1.json
│               └── affinity_input.json
├── GENE2-drug2/
│   └── ...
├── boltz_summary.csv                 # CSV summary of all predictions
└── boltz_summary.json                # JSON summary with full details
```

### Output Files

1. **Structure Files** (`*.cif`): Predicted complex structures in mmCIF format
2. **Confidence Metrics** (`confidence_*.json`): Per-structure confidence scores
3. **Affinity Predictions** (`affinity_*.json`): Predicted binding affinity values
4. **Summary Files**:
   - `boltz_summary.csv`: Tabular summary of all predictions
   - `boltz_summary.json`: Hierarchical JSON with complete results

### Summary JSON Format

```json
{
  "drug_name": {
    "GENE1": [
      {
        "predicted_structure": "path/to/structure.cif",
        "affinity": -8.5,
        "confidence": {
          "plddt": 85.2,
          "ipae": 0.92
        }
      }
    ]
  }
}
```

## Common Use Cases

### 1. Virtual Screening

Screen a compound against multiple targets:

```python
compound_smiles = "CC1=C(C=C(C=C1)NC(=O)..."
targets = ["EGFR", "ERBB2", "BRAF", "KIT", "MET"]

results = []
for target in targets:
    result = toolkit.predict_from_gene(
        gene_name=target,
        ligand_smiles=compound_smiles,
        output_dir=f"screening/{target}"
    )
    results.append(result)
```

### 2. Drug Repurposing Study

Analyze known drugs against new targets:

```python
# Load drug database
with open("protein_dict.json") as f:
    drugs = json.load(f)

# Predict all drug-target combinations
toolkit.predict_from_protein_dict(
    protein_dict_path="protein_dict.json",
    filter_targets="all",
    output_base_dir="repurposing_study"
)
```

### 3. Lead Optimization

Compare multiple compound variants:

```python
base_target = "CDK2"
compounds = [
    {"smiles": "...", "name": "lead_compound"},
    {"smiles": "...", "name": "variant_1"},
    {"smiles": "...", "name": "variant_2"}
]

for compound in compounds:
    toolkit.predict_from_gene(
        gene_name=base_target,
        ligand_smiles=compound["smiles"],
        output_dir=f"optimization/{compound['name']}"
    )

# Summarize and compare
summary = toolkit.summarize_results("optimization")
```

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**:
   - Reduce `diffusion_samples` (e.g., to 3)
   - Reduce `sampling_steps` (e.g., to 100)
   - Use CPU mode: `--device cpu`

2. **Timeout Errors**:
   - Increase timeout: `prediction_timeout=3600`
   - Disable MSA server: `use_msa_server=False`
   - Reduce quality settings

3. **UniProt Connection Failed**:
   - Check internet connection
   - Verify gene name is correct
   - Try with organism_id if non-human

4. **No Structures Generated**:
   - Check SMILES validity
   - Verify protein sequence was fetched
   - Review error logs in output directory

### Performance Tips

- **GPU Selection**: Use specific GPU with `--device cuda:0` or `cuda:1`
- **Batch Processing**: Process multiple predictions in parallel using separate processes
- **Caching**: Boltz caches MSA data; reuse `boltz_cache_dir` for repeated proteins
- **MSA Server**: Disable with `--no-msa` for faster but potentially less accurate predictions

## Advanced Features

### Custom Protein Sequences

If you have a specific protein sequence instead of a gene name:

```python
# Direct sequence input (requires modifying the toolkit)
yaml_path = toolkit._generate_boltz_yaml(
    protein_sequence="MKVLWAALLVTFLAGCQAKVEQAV...",
    ligand_smiles="CC1=C...",
    output_path=Path("custom.yaml")
)

result = toolkit._run_boltz_prediction(
    yaml_path=yaml_path,
    output_dir=Path("custom_output")
)
```

### Multi-Chain Complexes

For proteins with multiple chains or multiple ligands, modify the YAML generation:

```python
yaml_data = {
    "sequences": [
        {"protein": {"id": "A", "sequence": seq_chain_a}},
        {"protein": {"id": "B", "sequence": seq_chain_b}},
        {"ligand": {"id": "L1", "smiles": smiles_1}},
        {"ligand": {"id": "L2", "smiles": smiles_2}}
    ],
    "properties": [
        {"affinity": {"binder": "L1"}},
        {"affinity": {"binder": "L2"}}
    ]
}
```

## Citation

If you use this toolkit in your research, cite the upstream Boltz work according
to the current instructions in the
[Boltz repository](https://github.com/jwohlwend/boltz). If you use MoAgent with
LINCS/CLUE data, cite the relevant LINCS/CLUE resources listed in
[DATA.md](DATA.md).

## Support

For issues or questions:
- Check the troubleshooting section above
- Review Boltz documentation: https://github.com/jwohlwend/boltz
- File issues with error logs and system information
