# PocketToolkit Documentation

## Overview

PocketToolkit is a comprehensive Python toolkit for identifying and analyzing druggable binding pockets in protein structures. It integrates data from multiple sources (UniProt, PDB, DrugBank) to provide a complete workflow for pocket identification and druggability assessment. The toolkit features a powerful pipeline method that combines pocket discovery, structure downloading, and binding site analysis in a parallelized workflow.

## Table of Contents

1. [Installation](#installation)
2. [Quick Start](#quick-start)
3. [Pipeline Method](#pipeline-method)
4. [Core Features](#core-features)
5. [API Reference](#api-reference)
6. [Usage Examples](#usage-examples)
7. [Configuration](#configuration)
8. [Data Sources](#data-sources)
9. [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

```bash
# Required packages
pip install pandas biopython requests

# Optional but recommended for full functionality
pip install rdkit-pypi  # For molecule conversions and Lipinski calculations

# For DrugBank integration (optional)
export DRUGBANK_API_KEY="your_api_key_here"
```

### Basic Setup

```python
from pocket_toolkit import PocketToolkit

# Initialize with default settings
toolkit = PocketToolkit()

# Initialize with custom configuration
toolkit = PocketToolkit(
    base_dir="./data",
    drugbank_api_key="your_key",
    enable_tiers=True,
    mw_range=(150, 500),
    lipinski_strict=False,
    logger=custom_logger
)
```

## Quick Start

### Complete Pipeline - Recommended Approach

```python
import logging
from pocket_toolkit import PocketToolkit

# Setup logging
logging.basicConfig(level=logging.INFO)

# Initialize toolkit with filtering tier
toolkit = PocketToolkit(filter_tier=1)  # Use tier 1 filtering

# Run complete pipeline - finds pockets, downloads structures, analyzes binding sites
pockets_df, results = toolkit.pipeline(
    gene_name="EGFR",
    organism_id="9606",  # Human
    max_structures=10,
    output_dir="./pocket_results",
    download=True,      # Download structures
    analyze=True,       # Analyze binding pockets
    max_workers=4       # Parallel processing
)

print(f"Found {len(pockets_df)} pockets")
if not pockets_df.empty:
    print(pockets_df[['pdb_id', 'ligand_name', 'num_binding_residues', 'pocket_volume']])
```

### Individual Methods

```python
# Find pockets only (no download/analysis)
pockets_df = toolkit.find_pockets(
    gene_name="EGFR",
    organism_id="9606",
    max_structures=10
)

# Download structures separately
files = toolkit.download_structures(
    pdb_id="2ITY",
    ligand_name="IRE",
    output_dir="./structures",
    extract_pocket=True
)

# Analyze binding pocket
pocket_info = toolkit.analyze_pocket(
    pdb_id="2ITY",
    ligand_name="IRE",
    distance_cutoff=5.0
)
```

## Pipeline Method

The `pipeline()` method is the primary interface for comprehensive pocket analysis. It orchestrates the entire workflow with parallel processing for efficiency.

### Pipeline Architecture

```python
def pipeline(
    gene_name: str,
    organism_id: str = "9606",
    max_structures: int | None = None,
    pdb_ids: list[str] | None = None,
    output_dir: str = "pocket_results",
    download: bool = True,
    analyze: bool = False,
    max_workers: int = 4,
    **kwargs
) -> tuple[pd.DataFrame, dict]
```

### Pipeline Workflow

1. **Pocket Discovery Phase**
   - Maps gene name to UniProt ID
   - Retrieves associated PDB structures
   - Identifies non-polymeric ligands
   - Applies tiered filtering based on drug-likeness

2. **Parallel Processing Phase**
   - Uses joblib with loky backend for robust multiprocessing
   - Each pocket processed independently in parallel
   - Handles failures gracefully without stopping the pipeline

3. **Structure Download (Optional)**
   - Downloads raw PDB files
   - Extracts protein chains (removes waters, ligands)
   - Extracts ligands with proper bond order assignment
   - Converts ligands to SDF format using SMILES templates

4. **Pocket Analysis (Optional)**
   - Identifies binding residues within distance cutoff
   - Calculates pocket center coordinates
   - Estimates pocket volume
   - Determines docking box dimensions

### Pipeline Features

- **Parallel Processing**: Uses joblib for efficient multi-worker processing
- **Fault Tolerance**: Individual failures don't stop the entire pipeline
- **Progress Tracking**: Real-time logging of processing status
- **Result Aggregation**: Combines all results into structured DataFrames
- **File Management**: Organized directory structure for outputs

### Pipeline Output

Returns a tuple of:
1. **pockets_df**: DataFrame with enriched pocket information
   - Original pocket data from find_pockets()
   - File paths if download=True
   - Analysis metrics if analyze=True
   
2. **results**: Dictionary with detailed processing results
   - Success/failure status for each pocket
   - File paths for downloaded structures
   - Pocket analysis metrics
   - Error messages for failed operations

### Example Pipeline Usage

```python
# Full pipeline with all features
toolkit = PocketToolkit(filter_tier=2)  # Tier 2: Heavy atoms + Lipinski

pockets_df, results = toolkit.pipeline(
    gene_name="CDK2",
    max_structures=20,
    output_dir="./cdk2_pockets",
    download=True,
    analyze=True,
    max_workers=8,
    extract_pocket=True,     # Additional kwargs
    distance_cutoff=6.0      # Custom distance for pocket analysis
)

# Process results
successful = sum(1 for r in results.values() if r['status'] == 'success')
print(f"Successfully processed {successful}/{len(results)} pockets")

# Access downloaded files
for idx, row in pockets_df.iterrows():
    if 'protein_path' in row:
        print(f"Protein: {row['protein_path']}")
        print(f"Ligand: {row['ligand_path']}")
        print(f"Binding residues: {row['num_binding_residues']}")
```

## Core Features

### 1. Pocket Identification

The toolkit identifies druggable pockets using a multi-step process:

1. **Gene to Structure Mapping**: Converts gene names to PDB structures via UniProt
2. **Ligand Detection**: Identifies non-polymeric ligands in structures
3. **Druggability Assessment**: Evaluates ligands using tiered filtering

```python
# Complete pocket identification workflow
df = toolkit.find_pockets(
    gene_name="BRAF",
    organism_id="9606",
    max_structures=20,
    pdb_ids=None  # Or provide specific PDB IDs
)

# Results include:
# - PDB ID and ligand information
# - Molecular properties (MW, SMILES, heavy atoms)
# - Lipinski properties (logP, H-bond donors/acceptors)
# - Structural alerts (PAINS, BRENK, NIH)
# - Pass/fail status for each filter tier
```

### 2. Tiered Filtering System

The toolkit uses a progressive tiered filtering system for drug-likeness:

- **Tier 0**: No filtering - all ligands included
- **Tier 1**: Heavy atom count filter (5 < atoms < 50)
- **Tier 2**: Tier 1 + Lipinski Rule of Five compliance
- **Tier 3**: Tier 2 + Structural alerts (PAINS, BRENK, NIH filters)

```python
# Configure filtering tier
toolkit = PocketToolkit(
    filter_tier=2,  # Use tier 2 filtering
    mw_range=(200, 600),  # Custom molecular weight range (for tier 2+)
    lipinski_strict=False  # Allow 3/4 Lipinski rules (default)
)
```

#### Tier Details

**Tier 1 - Heavy Atom Filter:**
- Excludes very small molecules (≤5 heavy atoms)
- Excludes very large molecules (≥50 heavy atoms)
- Fastest filtering, minimal computational overhead

**Tier 2 - Lipinski Compliance:**
- Molecular weight ≤ 500 Da
- LogP ≤ 5
- H-bond donors ≤ 5
- H-bond acceptors ≤ 10
- Default: Pass if 3/4 rules satisfied

**Tier 3 - Structural Alerts:**
- PAINS (Pan-Assay Interference Compounds)
- BRENK (Unwanted substructures)
- NIH (Problematic functional groups)
- Most stringent filtering

### 3. Structure Processing

Download and process PDB structures with automatic extraction:

```python
# Download with full processing
files = toolkit.download_structures(
    pdb_id="3POZ",
    ligand_name="03P",
    output_dir="./output",
    extract_pocket=True  # Extract protein and ligand separately
)

# Files generated:
# - {pdb_id}.pdb: Original structure
# - protein.pdb: Extracted protein chains
# - ligand_{chain}.sdf: Ligand molecules in SDF format
```

### 4. Pocket Analysis

Analyze binding sites with detailed metrics:

```python
pocket_info = toolkit.analyze_pocket(
    pdb_id="1M17",
    ligand_name="AQ4",
    distance_cutoff=5.0  # Ångströms
)

# Analysis results include:
# - binding_residues: List of residues within cutoff
# - num_binding_residues: Count of binding residues
# - center: Geometric center of ligand (x, y, z)
# - estimated_volume: Pocket volume estimate
# - box_size: Bounding box dimensions
```

## API Reference

### PocketToolkit Class

#### Initialization Parameters

```python
PocketToolkit(
    base_dir: str = ".",
    filter_tier: int = 1,
    mw_range: Tuple[float, float] | None = None,
    lipinski_strict: bool = False,
    logger: logging.Logger | None = None
)
```

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| base_dir | str | "." | Base directory for data files |
| filter_tier | int | 1 | Filtering tier (0=none, 1=heavy atoms, 2=+Lipinski, 3=+alerts) |
| mw_range | tuple | (150, 500) | Molecular weight range for tier 2+ |
| lipinski_strict | bool | False | Require all 4 Lipinski rules (tier 2+) |
| logger | Logger | None | Custom logger instance |

#### Public Methods

##### pipeline()

```python
pipeline(
    gene_name: str,
    organism_id: str = "9606",
    max_structures: int | None = None,
    pdb_ids: list[str] | None = None,
    output_dir: str = "pocket_results",
    download: bool = True,
    analyze: bool = False,
    max_workers: int = 4,
    **kwargs
) -> tuple[pd.DataFrame, dict]
```

Run complete pocket identification pipeline with parallel processing.

**Parameters:**
- gene_name: Gene symbol
- organism_id: NCBI taxonomy ID (default: 9606 for human)
- max_structures: Maximum number of structures to process
- pdb_ids: Specific PDB IDs to use (overrides gene search)
- output_dir: Base output directory for downloaded structures
- download: Whether to download structures
- analyze: Whether to analyze pockets
- max_workers: Number of parallel workers (uses joblib)
- **kwargs: Additional arguments (extract_pocket, distance_cutoff)

**Returns**: Tuple of (pockets_df, results_dict)

##### find_pockets()

```python
find_pockets(
    gene_name: str,
    organism_id: str = "9606",
    max_structures: int | None = None,
    pdb_ids: list[str] | None = None
) -> pd.DataFrame
```

Find druggable pockets for a gene.

**Returns**: DataFrame with columns (varies by tier):
- gene_name: Gene symbol
- pdb_id: PDB structure ID
- ligand_name: Ligand identifier
- ligand_smiles: SMILES string
- heavy_atoms: Number of heavy atoms (tier 1+)
- molecular_weight: MW in Daltons (tier 2+)
- logp: LogP value (tier 2+)
- h_bond_donors: H-bond donor count (tier 2+)
- h_bond_acceptors: H-bond acceptor count (tier 2+)
- structural_alerts: List of triggered alerts (tier 3)
- passes_filters: Boolean filter pass status

##### download_structures()

```python
download_structures(
    pdb_id: str,
    ligand_name: str,
    output_dir: str,
    extract_pocket: bool = True,
    ligand_smiles: str = None
) -> dict[str, Path]
```

Download and process PDB structure with ligand.

**Parameters:**
- pdb_id: PDB ID
- ligand_name: Ligand name/ID
- output_dir: Output directory
- extract_pocket: Whether to extract protein and ligand separately
- ligand_smiles: SMILES for proper bond order assignment

**Returns**: Dictionary with paths:
- 'raw_pdb': Original PDB file
- 'protein': Extracted protein chains
- 'ligand_{chain}': Ligand files in SDF format

##### analyze_pocket()

```python
analyze_pocket(
    pdb_id: str,
    ligand_name: str,
    distance_cutoff: float = 5.0
) -> dict[str, Any]
```

Analyze binding pocket around ligand.

**Returns**: Dictionary with:
- binding_residues: List of residues within cutoff
- num_binding_residues: Count of binding residues
- center: Geometric center (x, y, z)
- estimated_volume: Pocket volume estimate
- box_size: Bounding box dimensions

## Usage Examples

### Example 1: Drug Target Discovery Pipeline

```python
import logging
from pocket_toolkit import PocketToolkit

# Setup with tier 2 filtering (Lipinski compliance)
logging.basicConfig(level=logging.INFO)
toolkit = PocketToolkit(filter_tier=2)

# Use pipeline for complete workflow
gene = "CDK2"
pockets_df, results = toolkit.pipeline(
    gene_name=gene,
    max_structures=50,
    output_dir=f"./targets/{gene}",
    download=True,
    analyze=True,
    max_workers=8
)

# Analyze results
if not pockets_df.empty:
    print(f"\n=== Results for {gene} ===")
    print(f"Total pockets found: {len(pockets_df)}")
    
    # Group by molecular weight
    mw_bins = [0, 300, 400, 500, 600]
    pockets_df['mw_bin'] = pd.cut(pockets_df['molecular_weight'], mw_bins)
    print("\nMolecular weight distribution:")
    print(pockets_df['mw_bin'].value_counts())
    
    # Top pockets by binding residues
    top_pockets = pockets_df.nlargest(5, 'num_binding_residues')
    print("\nTop 5 pockets by binding site size:")
    for _, row in top_pockets.iterrows():
        print(f"  {row['pdb_id']}-{row['ligand_name']}: "
              f"{row['num_binding_residues']} residues, "
              f"volume={row['pocket_volume']:.1f} Ų")
```

### Example 2: Virtual Screening Preparation

```python
# Prepare structures for virtual screening
def prepare_for_docking(gene_name, output_base="./docking"):
    toolkit = PocketToolkit()
    
    # Find pockets
    pockets = toolkit.find_pockets(gene_name, max_structures=20)
    
    # Group by PDB ID to find best ligand per structure
    best_pockets = (pockets
        .sort_values(['pdb_id', 'tier', 'molecular_weight'])
        .groupby('pdb_id')
        .first()
        .reset_index()
    )
    
    prepared_structures = []
    for _, row in best_pockets.iterrows():
        pdb_id = row['pdb_id']
        ligand = row['ligand_name']
        
        # Download and process
        output_dir = f"{output_base}/{gene_name}/{pdb_id}"
        files = toolkit.download_structures(pdb_id, ligand, output_dir)
        
        # Get pocket info for docking box
        pocket = toolkit.analyze_pocket(pdb_id, ligand)
        
        prepared_structures.append({
            'pdb_id': pdb_id,
            'protein_file': files.get('protein'),
            'reference_ligand': files.get('ligand_A'),
            'box_center': pocket['center'],
            'box_size': pocket['box_size']
        })
    
    return prepared_structures

# Use for docking
structures = prepare_for_docking("EGFR")
for s in structures:
    print(f"PDB {s['pdb_id']}:")
    print(f"  Protein: {s['protein_file']}")
    print(f"  Box center: {s['box_center']}")
    print(f"  Box size: {s['box_size']}")
```

### Example 3: Comparative Pocket Analysis

```python
import pandas as pd

def compare_pockets(gene_list):
    """Compare druggability across multiple genes."""
    toolkit = PocketToolkit()
    
    all_results = []
    for gene in gene_list:
        pockets = toolkit.find_pockets(gene, max_structures=10)
        if not pockets.empty:
            pockets['gene'] = gene
            all_results.append(pockets)
    
    # Combine results
    combined = pd.concat(all_results, ignore_index=True)
    
    # Analysis
    summary = combined.groupby('gene').agg({
        'pdb_id': 'count',
        'tier': lambda x: (x == 1).sum(),
        'molecular_weight': 'mean'
    }).rename(columns={
        'pdb_id': 'total_pockets',
        'tier': 'tier1_count',
        'molecular_weight': 'avg_mw'
    })
    
    return summary

# Compare kinases
kinases = ['CDK2', 'EGFR', 'BRAF', 'JAK2']
comparison = compare_pockets(kinases)
print(comparison)
```

### Example 4: Batch Processing with Error Handling

```python
def batch_process_genes(gene_file, output_dir="./results"):
    """Process multiple genes from a file."""
    toolkit = PocketToolkit()
    
    # Read gene list
    with open(gene_file) as f:
        genes = [line.strip() for line in f if line.strip()]
    
    results = []
    failed = []
    
    for gene in genes:
        try:
            print(f"Processing {gene}...")
            
            # Find pockets with timeout
            pockets = toolkit.find_pockets(
                gene, 
                max_structures=5,
                organism_id="9606"
            )
            
            if not pockets.empty:
                # Save results
                output_file = f"{output_dir}/{gene}_pockets.csv"
                pockets.to_csv(output_file, index=False)
                results.append((gene, len(pockets)))
            else:
                failed.append((gene, "No pockets found"))
                
        except Exception as e:
            failed.append((gene, str(e)))
            print(f"  Failed: {e}")
    
    # Summary
    print(f"\nProcessed {len(results)} genes successfully")
    print(f"Failed: {len(failed)} genes")
    
    return results, failed
```

## Configuration

### Environment Variables

```bash

# Logging configuration
export POCKET_TOOLKIT_LOG_LEVEL="INFO"  # DEBUG, INFO, WARNING, ERROR
```

### Custom Configuration

```python
import logging
from pocket_toolkit import PocketToolkit

# Custom logger setup
logger = logging.getLogger("pocket_analysis")
logger.setLevel(logging.DEBUG)
handler = logging.FileHandler("pocket_analysis.log")
formatter = logging.Formatter(
    '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
handler.setFormatter(formatter)
logger.addHandler(handler)

# Initialize with custom settings
toolkit = PocketToolkit(
    base_dir="./pocket_data",
    filter_tier=2,            # Use tier 2 filtering
    mw_range=(200, 600),      # Broader MW range for tier 2+
    lipinski_strict=False,    # Allow 3/4 Lipinski rules
    logger=logger
)
```

### Filtering Configuration

```python
# No filtering (get all ligands)
toolkit = PocketToolkit(filter_tier=0)

# Heavy atom filter only (fastest)
toolkit = PocketToolkit(filter_tier=1)

# Add Lipinski compliance
toolkit = PocketToolkit(filter_tier=2, lipinski_strict=False)

# Most stringent (includes structural alerts)
toolkit = PocketToolkit(filter_tier=3)

# Custom molecular weight range (tier 2+ only)
toolkit = PocketToolkit(filter_tier=2, mw_range=(100, 1000))
```

## Data Sources

### UniProt
- **Purpose**: Gene to protein mapping
- **Endpoint**: https://rest.uniprot.org
- **Data Retrieved**: 
  - Canonical UniProt IDs
  - Associated PDB structures

### RCSB PDB
- **Purpose**: Structure and ligand data
- **Endpoints**: 
  - GraphQL: https://data.rcsb.org/graphql
  - Downloads: https://files.rcsb.org/download
- **Data Retrieved**:
  - PDB structures
  - Non-polymeric ligands
  - Ligand properties (MW, SMILES)
  - Chemical descriptors for filtering

## Crystallization Artifacts

The toolkit automatically filters out common crystallization artifacts:

```python
CRYSTALLIZATION_ARTIFACTS = {
    "SO4", "GOL", "EDO", "PO4", "HOH", "TRS", "MES", "CIT", 
    "ACT", "BME", "DMS", "PEG", "PGE", "PG4", "P6G", "ZN", 
    "MG", "CA", "CL", "NA", "K", "MN", "FE", "CU", "CD", 
    "IOD", "NAG", "1PE", "2PE"
}
```

## Drug-likeness Filtering

### Lipinski's Rule of Five (Tier 2)

- **Molecular Weight**: ≤ 500 Da
- **LogP**: ≤ 5
- **H-bond Donors**: ≤ 5
- **H-bond Acceptors**: ≤ 10

Default: Pass if 3/4 rules satisfied (configurable with `lipinski_strict`)

### Heavy Atom Filter (Tier 1)

- **Minimum**: > 5 heavy atoms (excludes very small molecules)
- **Maximum**: < 50 heavy atoms (excludes very large molecules)

### Structural Alerts (Tier 3)

- **PAINS**: Pan-Assay Interference Compounds
- **BRENK**: Unwanted chemical substructures
- **NIH**: Problematic functional groups

## Troubleshooting

### Common Issues

#### 1. No PDB structures found

```python
# Check if gene name is correct
# Try with different organism ID
pockets = toolkit.find_pockets("TP53", organism_id="9606")

# Or provide PDB IDs directly
pockets = toolkit.find_pockets(
    "TP53",
    pdb_ids=["1TUP", "2XWR", "3D06"]
)
```

#### 2. API timeout errors

```python
# Reduce batch size
toolkit = PocketToolkit()
pockets = toolkit.find_pockets("EGFR", max_structures=5)
```

#### 3. RDKit not available

```bash
# Install RDKit
pip install rdkit-pypi

# Or use conda
conda install -c conda-forge rdkit
```

#### 4. Memory issues with large datasets

```python
# Reduce parallel workers
toolkit.pipeline(gene_name="EGFR", max_workers=2)

# Process in smaller batches
toolkit.pipeline(gene_name="EGFR", max_structures=5)
```

### Debug Mode

```python
import logging

# Enable debug logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

toolkit = PocketToolkit()
# Now all API calls and processing steps will be logged
```

### Network Issues

```python
# The toolkit includes automatic retry logic:
RETRY_CONFIG = {
    "total": 3,
    "connect": 3,
    "read": 3,
    "backoff_factor": 1,
    "status_forcelist": [408, 429, 500, 502, 503, 504]
}
```

## Performance Optimization

### Pipeline Parallelization

The pipeline method includes built-in parallelization using joblib:

```python
# Optimize worker count based on system resources
import os
num_cores = os.cpu_count()

# Use 75% of available cores
toolkit.pipeline(
    gene_name="EGFR",
    max_workers=int(num_cores * 0.75),
    max_structures=100
)
```

### Batch Processing Multiple Genes

```python
# Process multiple genes with pipeline
genes = ["EGFR", "BRAF", "KRAS", "PIK3CA"]
all_results = {}

for gene in genes:
    pockets_df, results = toolkit.pipeline(
        gene_name=gene,
        max_structures=10,
        download=True,
        analyze=True,
        max_workers=4
    )
    all_results[gene] = (pockets_df, results)
    
    # Save intermediate results
    pockets_df.to_csv(f"{gene}_pockets.csv", index=False)
```

### Caching

```python
import pickle
from pathlib import Path

def cached_find_pockets(gene, cache_dir="./cache"):
    cache_path = Path(cache_dir) / f"{gene}_pockets.pkl"
    
    # Check cache
    if cache_path.exists():
        with open(cache_path, 'rb') as f:
            return pickle.load(f)
    
    # Compute and cache
    toolkit = PocketToolkit()
    pockets = toolkit.find_pockets(gene)
    
    cache_path.parent.mkdir(exist_ok=True)
    with open(cache_path, 'wb') as f:
        pickle.dump(pockets, f)
    
    return pockets
```

## Integration with Drug Discovery Pipelines

### Export for Molecular Docking

```python
def export_for_autodock(pdb_id, ligand_name, output_dir):
    """Prepare files for AutoDock Vina."""
    toolkit = PocketToolkit()
    
    # Download structures
    files = toolkit.download_structures(
        pdb_id, ligand_name, output_dir
    )
    
    # Get pocket info
    pocket = toolkit.analyze_pocket(pdb_id, ligand_name)
    
    # Create config file
    config = f"""
    receptor = {files['protein']}
    ligand = ligands.pdbqt
    
    center_x = {pocket['center'][0]:.3f}
    center_y = {pocket['center'][1]:.3f}
    center_z = {pocket['center'][2]:.3f}
    
    size_x = {pocket['box_size'][0]:.1f}
    size_y = {pocket['box_size'][1]:.1f}
    size_z = {pocket['box_size'][2]:.1f}
    
    exhaustiveness = 8
    """
    
    config_file = Path(output_dir) / "vina_config.txt"
    config_file.write_text(config)
    
    return config_file
```

### Integration with PyMOL

```python
def generate_pymol_script(pdb_id, ligand_name, output_file):
    """Generate PyMOL visualization script."""
    toolkit = PocketToolkit()
    
    # Get pocket info
    pocket = toolkit.analyze_pocket(pdb_id, ligand_name)
    
    script = f"""
    # Load structure
    fetch {pdb_id}
    
    # Select ligand
    select ligand, resn {ligand_name}
    
    # Select binding site
    select pocket, byres all within 5 of ligand
    
    # Styling
    hide everything
    show cartoon, polymer
    show sticks, ligand
    show lines, pocket
    
    # Colors
    color green, polymer
    color yellow, ligand
    color cyan, pocket
    
    # Center on ligand
    center ligand
    zoom ligand, 10
    
    # Save session
    save {pdb_id}_pocket.pse
    """
    
    with open(output_file, 'w') as f:
        f.write(script)
    
    return output_file
```

## Testing

### Command Line Testing

```bash
# Basic test with pipeline
python pocket_toolkit.py --gene EGFR --max-structures 3 --download --analyze

# Test with different filtering tiers
python pocket_toolkit.py --gene BRAF --tier 0  # No filtering
python pocket_toolkit.py --gene BRAF --tier 1  # Heavy atoms only
python pocket_toolkit.py --gene BRAF --tier 2  # + Lipinski
python pocket_toolkit.py --gene BRAF --tier 3  # + Structural alerts

# Custom parameters with parallel processing
python pocket_toolkit.py \
    --gene CDK2 \
    --organism 9606 \
    --max-structures 10 \
    --output-dir ./test_results \
    --download \
    --analyze \
    --workers 8 \
    --tier 2
```

### Unit Testing

```python
import unittest
from pocket_toolkit import PocketToolkit

class TestPocketToolkit(unittest.TestCase):
    def setUp(self):
        self.toolkit = PocketToolkit(filter_tier=1)
    
    def test_pipeline(self):
        # Test complete pipeline
        pockets_df, results = self.toolkit.pipeline(
            gene_name="EGFR",
            max_structures=2,
            download=True,
            analyze=False,
            max_workers=2
        )
        self.assertFalse(pockets_df.empty)
        self.assertIn('pdb_id', pockets_df.columns)
        self.assertTrue(len(results) > 0)
    
    def test_filtering_tiers(self):
        # Test different filtering tiers
        toolkit_t0 = PocketToolkit(filter_tier=0)
        toolkit_t1 = PocketToolkit(filter_tier=1)
        toolkit_t2 = PocketToolkit(filter_tier=2)
        
        # Tier 0 should return most results
        pockets_t0 = toolkit_t0.find_pockets("EGFR", max_structures=5)
        pockets_t1 = toolkit_t1.find_pockets("EGFR", max_structures=5)
        pockets_t2 = toolkit_t2.find_pockets("EGFR", max_structures=5)
        
        # Generally: len(t0) >= len(t1) >= len(t2)
        self.assertGreaterEqual(len(pockets_t0), len(pockets_t1))
        self.assertGreaterEqual(len(pockets_t1), len(pockets_t2))
    
    def test_analyze_pocket(self):
        # Test pocket analysis
        pocket = self.toolkit.analyze_pocket("2ITY", "IRE")
        self.assertIn('binding_residues', pocket)
        self.assertGreater(pocket['num_binding_residues'], 0)

if __name__ == '__main__':
    unittest.main()
```

## Citations

If you use PocketToolkit in your research, please cite:

- UniProt: The UniProt Consortium (2023) Nucleic Acids Res. 51:D523-D531
- RCSB PDB: Berman et al. (2000) Nucleic Acids Res. 28:235-242
- RDKit: Open-source cheminformatics software (https://www.rdkit.org)

## License

This toolkit is provided for research and educational purposes. Please ensure compliance with the terms of service for UniProt, RCSB PDB, and DrugBank when using their APIs.

## Support

For issues, questions, or contributions, please refer to the project repository or contact the maintainers.