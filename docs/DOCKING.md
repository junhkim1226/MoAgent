# DockingToolkit Documentation

A unified Python toolkit for GPU-accelerated molecular docking using ETFlow for conformer generation and UniMol-Dock2 for protein-ligand docking.

## Table of Contents
- [Installation](#installation)
- [Quick Start](#quick-start)
- [Core Features](#core-features)
- [API Reference](#api-reference)
- [Usage Examples](#usage-examples)
- [Performance Tips](#performance-tips)
- [Troubleshooting](#troubleshooting)

## Installation

### Prerequisites

1. **CUDA-enabled GPU** (recommended for optimal performance)
   - CUDA 11.3+ 
   - Compatible NVIDIA GPU with 8GB+ VRAM

2. **Required Python packages**:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
pip install rdkit numpy pandas pyyaml lmdb
```

3. **Initialize Git Submodules** (UniMol is included as a submodule):
```bash
# After cloning this repository, initialize the UniMol submodule
git submodule update --init --recursive
```

This will automatically fetch the UniMol-Dock2 code from the official repository into `external/Uni-Mol/`.

4. **ETFlow** (optional, for GPU conformer generation):
```bash
git clone https://github.com/shenoynikhil/ETFlow.git
cd ETFlow
pip install -e .
```

### Model Checkpoints

Download the required model checkpoints:

1. **ETFlow models** (automatic download on first use)
   - Models: `drugs-o3`, `drugs-so3`, `qm9-o3`, `qm9-so3`
   - Cached to: `~/cache/etflow/` by default

2. **UniMol-Dock2 checkpoint**:
```bash
# Download the UniMol docking checkpoint
wget https://github.com/dptech-corp/Uni-Mol/releases/download/v0.2/unimol_docking_v2_240517.pt
```

## Quick Start

```python
from docking_toolkit import DockingToolkit

# Initialize the toolkit
toolkit = DockingToolkit(
    base_dir='.',
    device='cuda',  # or 'cpu'
    etflow_model='drugs-o3',
    unimol_checkpoint='path/to/unimol_docking_v2_240517.pt'
)

# Simple docking example
result = toolkit.dock_single(
    protein_file='protein.pdb',
    ligand_input='CC(=O)Oc1ccccc1C(=O)O',  # Aspirin SMILES
    output_dir='./docking_results',
    num_conformers=10,
    n_poses=10
)

print(f"Best docking score: {result['best_score']}")
print(f"Output file: {result['output_sdf']}")
```

## Core Features

### 1. Conformer Generation

Generate 3D conformations using GPU-accelerated diffusion models (ETFlow) or RDKit fallback.

```python
# Generate conformers for a single molecule
conformers = toolkit.generate_conformers(
    smiles='CC(C)CC1=CC=C(C=C1)C(C)C(=O)O',  # Ibuprofen
    num_conformers=20,
    seed=42,
    n_timesteps=50,  # ETFlow diffusion steps
    sampler_type='ode',  # or 'sde'
    energy_minimize=True,
    energy_minimize_method='UFF',  # or 'MMFF'
    output_sdf='conformers.sdf'  # Optional: save to file
)

# Batch conformer generation
smiles_list = ['CCO', 'CC(=O)O', 'CC(C)O']
conformers_batch = toolkit.generate_conformers(
    smiles=smiles_list,
    num_conformers=10
)
```

### 2. Docking Grid Preparation

Define the search space for molecular docking.

```python
# Method 1: Manual center and size
grid = toolkit.prepare_docking_grid(
    center=[10.5, -2.3, 15.8],  # x, y, z coordinates
    size=[20.0, 20.0, 20.0],    # box dimensions
    output_path='grid.json'
)

# Method 2: From reference ligand
grid = toolkit.prepare_docking_grid(
    reference_ligand='reference_ligand.sdf',
    padding=5.0,  # Å padding around ligand
    output_path='grid.json'
)

# Method 3: Automatic estimation
grid = toolkit.prepare_docking_grid(
    reference_ligand='crystal_ligand.pdb',
    size=None,  # Auto-calculate from ligand
    padding=6.0
)
```

### 3. Single Docking

Dock a single ligand to a protein target.

```python
# From SMILES string
result = toolkit.dock_single(
    protein_file='receptor.pdb',
    ligand_input='C1=CC=C(C=C1)C(=O)O',  # Benzoic acid
    output_dir='./results',
    num_conformers=15,
    n_poses=20,
    center=[10.0, 10.0, 10.0],
    size=[25.0, 25.0, 25.0],
    steric_clash_fix=True,
    energy_minimize=True
)

# From SDF file
result = toolkit.dock_single(
    protein_file='receptor.pdb',
    ligand_input='ligand.sdf',
    output_dir='./results',
    reference_ligand='crystal_ligand.sdf',  # Use for grid
    conf_size=10  # Use top 10 conformers for docking
)

# Access results
print(f"Best score: {result['best_score']}")
print(f"Number of poses: {result['n_poses']}")
print(f"All scores: {result['scores']}")
print(f"Output SDF: {result['output_sdf']}")
print(f"Method used: {result['method']}")
```

### 4. Batch Docking

Process multiple ligands and/or proteins efficiently.

```python
# One-to-many: One protein, multiple ligands
results = toolkit.dock_batch(
    protein_files='target.pdb',
    ligand_inputs=['SMILES1', 'SMILES2', 'ligand3.sdf'],
    output_dir='./batch_results',
    mode='one2many',
    num_conformers=10,
    n_poses=5
)

# One-to-one: Multiple protein-ligand pairs
results = toolkit.dock_batch(
    protein_files=['protein1.pdb', 'protein2.pdb', 'protein3.pdb'],
    ligand_inputs=['ligand1.sdf', 'SMILES2', 'ligand3.mol2'],
    output_dir='./batch_results',
    mode='one2one',
    num_conformers=10
)

# Auto-detect mode
results = toolkit.dock_batch(
    protein_files=proteins,  # List or single file
    ligand_inputs=ligands,
    output_dir='./results',
    mode='auto'  # Automatically determines one2many or one2one
)
```

### 5. Score Extraction and Analysis

Extract and organize docking scores for analysis.

```python
# Extract scores from results
scores_df = toolkit.extract_binding_scores(results)

# DataFrame columns:
# - index: Result index
# - best_score: Best docking score
# - n_poses: Number of poses generated
# - method: Docking method used
# - output_file: Path to output SDF
# - pose_0, pose_1, ...: Individual pose scores

# Sort by best score
top_hits = scores_df.nsmallest(10, 'best_score')
print(top_hits[['index', 'best_score', 'output_file']])

# Export to CSV
scores_df.to_csv('docking_scores.csv', index=False)
```

## API Reference

### DockingToolkit Class

#### Initialization

```python
DockingToolkit(
    base_dir: str,
    device: str = 'cuda',
    etflow_model: str = 'drugs-o3',
    etflow_checkpoint: Optional[str] = None,
    etflow_cache: Optional[str] = None,
    unimol_checkpoint: Optional[str] = None,
    batch_size: int = 4,
    num_workers: int = 8,
    cleanup_temp: bool = True,
    log_level: str = 'INFO'
)
```

**Parameters:**
- `base_dir`: Base directory for data and models
- `device`: Computing device ('cuda' or 'cpu')
- `etflow_model`: ETFlow model variant
  - Options: 'drugs-o3', 'drugs-so3', 'qm9-o3', 'qm9-so3'
- `etflow_checkpoint`: Path to custom ETFlow checkpoint
- `etflow_cache`: Cache directory for ETFlow models
- `unimol_checkpoint`: Path to UniMol-Dock2 checkpoint
- `batch_size`: Batch size for GPU operations
- `num_workers`: Number of parallel workers
- `cleanup_temp`: Auto-cleanup temporary files
- `log_level`: Logging verbosity ('DEBUG', 'INFO', 'WARNING', 'ERROR')

#### Methods

##### generate_conformers()
```python
generate_conformers(
    smiles: Union[str, List[str]],
    num_conformers: int = 10,
    seed: int = 42,
    n_timesteps: int = 50,
    sampler_type: str = 'ode',
    energy_minimize: bool = False,
    energy_minimize_method: str = 'UFF',
    output_sdf: Optional[str] = None
) -> Dict[str, np.ndarray]
```

##### prepare_docking_grid()
```python
prepare_docking_grid(
    center: Optional[List[float]] = None,
    size: Optional[List[float]] = None,
    reference_ligand: Optional[str] = None,
    padding: float = 5.0,
    output_path: Optional[str] = None
) -> Dict[str, float]
```

##### dock_single()
```python
dock_single(
    protein_file: str,
    ligand_input: Union[str, Path],
    output_dir: str,
    num_conformers: int = 10,
    n_poses: int = 10,
    center: Optional[List[float]] = None,
    size: Optional[List[float]] = None,
    reference_ligand: Optional[str] = None,
    steric_clash_fix: bool = True,
    energy_minimize: bool = False,
    conf_size: Optional[int] = None
) -> Dict[str, Any]
```

##### dock_batch()
```python
dock_batch(
    protein_files: Union[str, List[str]],
    ligand_inputs: List[Union[str, Path]],
    output_dir: str,
    mode: str = 'auto',
    **kwargs
) -> List[Dict[str, Any]]
```

##### extract_binding_scores()
```python
extract_binding_scores(
    docking_results: Union[Dict, List[Dict]]
) -> pd.DataFrame
```

## Usage Examples

### Example 1: Virtual Screening Pipeline

```python
import pandas as pd
from docking_toolkit import DockingToolkit

# Initialize toolkit
toolkit = DockingToolkit(
    base_dir='.',
    device='cuda',
    unimol_checkpoint='models/unimol_docking_v2.pt'
)

# Load compound library
compounds_df = pd.read_csv('compound_library.csv')
smiles_list = compounds_df['SMILES'].tolist()

# Define protein target and grid
protein = 'targets/EGFR_kinase.pdb'
grid = toolkit.prepare_docking_grid(
    reference_ligand='targets/EGFR_crystal_ligand.sdf',
    padding=5.0
)

# Batch docking
results = toolkit.dock_batch(
    protein_files=protein,
    ligand_inputs=smiles_list[:100],  # First 100 compounds
    output_dir='./screening_results',
    mode='one2many',
    num_conformers=10,
    n_poses=5,
    center=[grid['center_x'], grid['center_y'], grid['center_z']],
    size=[grid['size_x'], grid['size_y'], grid['size_z']]
)

# Analyze results
scores_df = toolkit.extract_binding_scores(results)
top_hits = scores_df.nsmallest(20, 'best_score')

# Save top hits
top_hits.to_csv('top_hits.csv', index=False)
print(f"Top hit: Score = {top_hits.iloc[0]['best_score']}")
```

### Example 2: Lead Optimization with Multiple Conformations

```python
# Generate multiple conformations for lead compound
lead_smiles = 'CC1=C(C=C(C=C1)NC(=O)C2=CC=C(C=C2)CN3CCN(CC3)C)NC4=NC=CC(=N4)C5=CN=CC=C5'

# Generate diverse conformers
conformers = toolkit.generate_conformers(
    smiles=lead_smiles,
    num_conformers=50,  # Generate many conformers
    n_timesteps=100,    # More diffusion steps for diversity
    sampler_type='sde', # Stochastic for more diversity
    energy_minimize=True,
    output_sdf='lead_conformers.sdf'
)

# Dock with all conformers
result = toolkit.dock_single(
    protein_file='target.pdb',
    ligand_input='lead_conformers.sdf',
    output_dir='./lead_optimization',
    n_poses=20,  # Generate multiple poses
    conf_size=50,  # Use all 50 conformers
    steric_clash_fix=True
)

# Analyze pose diversity
scores = result['scores']
pose_scores = [v for k, v in scores.items() if k.startswith('pose_')]
print(f"Score range: {min(pose_scores):.2f} to {max(pose_scores):.2f}")
print(f"Score std dev: {np.std(pose_scores):.2f}")
```

### Example 3: Cross-Docking Study

```python
# Multiple protein conformations
protein_conformations = [
    'conf1_apo.pdb',
    'conf2_holo.pdb', 
    'conf3_md_snapshot.pdb'
]

# Test ligand
test_ligand = 'CCOc1ccc(cc1)NC(=O)c2ccc(cc2)N'

# Cross-dock to all conformations
results = []
for protein in protein_conformations:
    result = toolkit.dock_single(
        protein_file=protein,
        ligand_input=test_ligand,
        output_dir=f'./cross_docking/{Path(protein).stem}',
        num_conformers=20,
        n_poses=10,
        reference_ligand='reference.sdf'
    )
    results.append({
        'protein': protein,
        'best_score': result['best_score'],
        'output': result['output_sdf']
    })

# Compare scores across conformations
cross_dock_df = pd.DataFrame(results)
print(cross_dock_df.sort_values('best_score'))
```

### Example 4: Fragment-Based Drug Discovery

```python
# Fragment library
fragments = [
    'c1ccccc1',      # Benzene
    'c1ccncc1',      # Pyridine
    'c1ccc(O)cc1',   # Phenol
    'CC(=O)NC',      # N-methylacetamide
    'c1cn[nH]c1',    # Imidazole
]

# Define smaller box for fragments
fragment_grid = toolkit.prepare_docking_grid(
    center=[15.0, 20.0, 10.0],
    size=[15.0, 15.0, 15.0]  # Smaller box for fragments
)

# Dock fragments
fragment_results = toolkit.dock_batch(
    protein_files='target.pdb',
    ligand_inputs=fragments,
    output_dir='./fragment_screening',
    num_conformers=5,  # Fewer conformers for small molecules
    n_poses=20,  # More poses to explore binding modes
    center=[fragment_grid['center_x'], fragment_grid['center_y'], fragment_grid['center_z']],
    size=[fragment_grid['size_x'], fragment_grid['size_y'], fragment_grid['size_z']]
)

# Identify fragment hits
scores_df = toolkit.extract_binding_scores(fragment_results)
fragment_hits = scores_df[scores_df['best_score'] < -4.0]  # Threshold for fragments
print(f"Fragment hits: {len(fragment_hits)}/{len(fragments)}")
```

## Performance Tips

### GPU Optimization

1. **Batch Processing**: Process multiple ligands together for better GPU utilization
```python
# Good: Batch processing
results = toolkit.dock_batch(protein, ligands, output_dir)

# Less efficient: Sequential processing
results = []
for ligand in ligands:
    result = toolkit.dock_single(protein, ligand, output_dir)
    results.append(result)
```

2. **Optimal Batch Size**: Adjust based on GPU memory
```python
# For GPUs with different memory sizes
toolkit = DockingToolkit(
    base_dir='.',
    batch_size=8,  # RTX 3090 (24GB)
    # batch_size=4,  # RTX 3070 (8GB)
    # batch_size=2,  # GTX 1660 (6GB)
)
```

3. **Conformer Generation Settings**:
```python
# Faster generation with fewer timesteps
conformers = toolkit.generate_conformers(
    smiles=smiles,
    n_timesteps=30,  # Faster but less accurate
    sampler_type='ode'  # Deterministic and faster
)

# Higher quality with more timesteps
conformers = toolkit.generate_conformers(
    smiles=smiles,
    n_timesteps=100,  # Slower but more accurate
    sampler_type='sde'  # Stochastic, more diverse
)
```

### Memory Management

1. **Cleanup Temporary Files**:
```python
toolkit = DockingToolkit(
    base_dir='.',
    cleanup_temp=True  # Automatically cleanup temp files
)
```

2. **Process in Chunks for Large Libraries**:
```python
def process_library_in_chunks(smiles_list, chunk_size=100):
    all_results = []
    for i in range(0, len(smiles_list), chunk_size):
        chunk = smiles_list[i:i+chunk_size]
        results = toolkit.dock_batch(
            protein_files='target.pdb',
            ligand_inputs=chunk,
            output_dir=f'./results/chunk_{i//chunk_size}'
        )
        all_results.extend(results)
        
        # Optional: Clear GPU cache
        if toolkit.device == 'cuda':
            torch.cuda.empty_cache()
    
    return all_results
```

### CPU Fallback

The toolkit automatically falls back to CPU when GPU is unavailable:

```python
# Automatic fallback
toolkit = DockingToolkit(
    base_dir='.',
    device='cuda'  # Will use CPU if CUDA unavailable
)

# Force CPU usage
toolkit = DockingToolkit(
    base_dir='.',
    device='cpu'
)
```

## Troubleshooting

### Common Issues and Solutions

#### 1. CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solutions**:
- Reduce batch size:
  ```python
  toolkit = DockingToolkit(base_dir='.', batch_size=2)
  ```
- Reduce number of conformers:
  ```python
  result = toolkit.dock_single(..., num_conformers=5)
  ```
- Clear GPU cache:
  ```python
  import torch
  torch.cuda.empty_cache()
  ```

#### 2. ETFlow Not Found

**Warning**: `ETFlow not available. Will use RDKit fallback for conformer generation.`

**Solution**:
```bash
# Install ETFlow
git clone https://github.com/shenoynikhil/ETFlow.git
cd ETFlow
pip install -e .
```

#### 3. UniMol Not Found

**Warning**: `UniMol not available. GPU docking will not be available.`

**Solution**:
```bash
# Initialize the git submodule if not already done
git submodule update --init --recursive

# Install required dependencies
pip install lmdb

# Download checkpoint
wget https://github.com/dptech-corp/Uni-Mol/releases/download/v0.2/unimol_docking_v2_240517.pt
```

The UniMol code is included as a git submodule in `external/Uni-Mol/`. If the directory is empty, run the submodule initialization command above.

#### 4. Invalid Protein File

**Error**: `ValueError: Invalid protein file`

**Solutions**:
- Ensure PDB file is properly formatted
- Remove non-standard residues:
  ```python
  from rdkit import Chem
  from rdkit.Chem import AllChem
  
  # Clean PDB file
  mol = Chem.MolFromPDBFile('protein.pdb')
  # Remove waters and ions
  mol = Chem.RemoveHs(mol)
  Chem.MolToPDBFile(mol, 'protein_clean.pdb')
  ```

#### 5. No Scores in Output

**Warning**: `No scores found in output.sdf`

**Solutions**:
- Check if docking completed successfully
- Verify UniMol checkpoint is loaded:
  ```python
  toolkit = DockingToolkit(
      base_dir='.',
      unimol_checkpoint='path/to/checkpoint.pt'
  )
  ```
- Check output SDF file manually for molecules

### Debug Mode

Enable detailed logging for troubleshooting:

```python
import logging

# Set up detailed logging
logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

# Initialize with debug logging
toolkit = DockingToolkit(
    base_dir='.',
    log_level='DEBUG'
)
```

### Getting Help

For issues not covered here:

1. Check the log files for detailed error messages
2. Verify all dependencies are correctly installed
3. Test with example data to isolate the issue
4. Check GPU compatibility and CUDA version
5. Ensure sufficient disk space for temporary files

## Advanced Configuration

### Custom ETFlow Models

Train and use custom ETFlow models:

```python
# Use custom checkpoint
toolkit = DockingToolkit(
    base_dir='.',
    etflow_checkpoint='path/to/custom_model.pt',
    etflow_model='drugs-o3'  # Base architecture
)
```

### Custom UniMol Settings

Modify UniMol-specific parameters:

```python
# Advanced docking with custom settings
result = toolkit.dock_single(
    protein_file='protein.pdb',
    ligand_input='ligand.sdf',
    output_dir='./results',
    conf_size=20,  # Number of conformers for docking
    steric_clash_fix=True,  # Fix steric clashes
    energy_minimize=True,  # Minimize before docking
    energy_minimize_method='MMFF'  # Force field
)
```

### Integration with MoA Toolkit

Use with the MoA prediction system:

```python
from toolkit_v2 import MoAToolkit
from docking_toolkit import DockingToolkit

# Initialize both toolkits
moa_toolkit = MoAToolkit(base_dir='.')
docking_toolkit = DockingToolkit(base_dir='.')

# Get compound from MoA analysis
compound_info = moa_toolkit.get_compound_info('BRD-K12345678')
smiles = compound_info['canonical_smiles']

# Dock compound to predicted targets
result = docking_toolkit.dock_single(
    protein_file='predicted_target.pdb',
    ligand_input=smiles,
    output_dir='./moa_docking'
)
```

## Citation

If you use this toolkit in your research, please cite:

```bibtex
@article{etflow2024,
  title={ETFlow: Accelerating Molecular Conformer Generation with Equivariant Flow Matching},
  author={...},
  year={2024}
}

@article{unimol2024,
  title={Uni-Mol: A Universal 3D Molecular Representation Learning Framework},
  author={...},
  year={2024}
}
```

## License

This toolkit is provided for research purposes. Please check the licenses of ETFlow and UniMol-Dock2 for commercial use.