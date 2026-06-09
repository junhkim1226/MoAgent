"""
Data Processing - Filter and preprocess LINCS L1000 instance metadata.

This module provides functionality for:
- Filtering compound perturbation (trt_cp) data for specific cell lines
- Filtering knockdown perturbation (trt_xpr) data for specific cell lines
- Canonicalizing SMILES strings using RDKit
"""

import os
import argparse

import pandas as pd
from rdkit import Chem


# =============================================================================
# Constants
# =============================================================================

# Standard filtering parameters for compound perturbations
# DEFAULT_PERT_TIMES = [24]  # hours
# DEFAULT_PERT_DOSE = [10]  # uM
DEFAULT_PERT_TIMES = None
DEFAULT_PERT_DOSE = None
DEFAULT_PERT_TIME_UNITS = ['h']
DEFAULT_PERT_DOSE_UNITS = ['uM']

# Output columns for filtered data
CP_OUTPUT_COLUMNS = [
    'sample_id', 'pert_id', 'cmap_name', 'pert_type', 'cell_iname',
    'pert_dose', 'pert_dose_unit', 'pert_time', 'pert_time_unit', 'smiles'
]

XPR_OUTPUT_COLUMNS = [
    'sample_id', 'pert_id', 'cmap_name', 'pert_type', 'cell_iname',
    'pert_dose', 'pert_dose_unit', 'pert_time', 'pert_time_unit'
]


# =============================================================================
# Filtering Functions
# =============================================================================

def filter_instinfo_for_cp(
    instinfo_df: pd.DataFrame,
    cell_id: str = 'A549',
    pert_times: list = DEFAULT_PERT_TIMES,
    pert_dose: list = DEFAULT_PERT_DOSE,
    pert_time_units: list = DEFAULT_PERT_TIME_UNITS,
    pert_dose_units: list = DEFAULT_PERT_DOSE_UNITS,
    require_no_failure: bool = True,
) -> pd.DataFrame:
    """Filter instance info for compound perturbations.
    
    Selects samples matching:
    - Specified cell line
    - Standard perturbation times (6h or 24h)
    - Standard dose (10 uM)
    - No failure mode
    - Compound perturbation type (trt_cp)
    
    Args:
        instinfo_df: Raw instance info DataFrame.
        cell_id: Cell line identifier (e.g., 'A549').
        pert_times: List of perturbation times.
        pert_dose: List of perturbation doses.
        pert_time_units: Optional perturbation time units to keep.
        pert_dose_units: Optional perturbation dose units to keep.
    
    Returns:
        Filtered DataFrame with compound perturbation samples.
    """
    print(f"Filtering compound perturbation data for {cell_id}...")
    
    mask = (
        (instinfo_df['cell_iname'] == cell_id) &
        (instinfo_df['pert_type'] == 'trt_cp')
    )

    if require_no_failure:
        mask = mask & (instinfo_df['failure_mode'].isna())

    if pert_times is not None:
        print(f"  Perturbation times: {pert_times}")
        mask = mask & (instinfo_df['pert_time'].isin(pert_times))
        if pert_time_units is not None:
            print(f"  Perturbation time units: {pert_time_units}")
            mask = mask & (instinfo_df['pert_time_unit'].isin(pert_time_units))

    if pert_dose is not None:
        print(f"  Perturbation doses: {pert_dose}")
        mask = mask & (instinfo_df['pert_dose'].isin(pert_dose))
        if pert_dose_units is not None:
            print(f"  Perturbation dose units: {pert_dose_units}")
            mask = mask & (instinfo_df['pert_dose_unit'].isin(pert_dose_units))
    
    filtered_df = instinfo_df[mask].copy()
    print(f"  {len(instinfo_df)} -> {len(filtered_df)} samples")
    
    return filtered_df


def filter_instinfo_for_xpr(
    instinfo_df: pd.DataFrame,
    cell_id: str = 'A549',
    require_no_failure: bool = True,
) -> pd.DataFrame:
    """Filter instance info for knockdown perturbations.
    
    Selects samples matching:
    - Specified cell line
    - No failure mode
    - Valid cmap_name (gene symbol)
    - Knockdown perturbation type (trt_xpr)
    
    Args:
        instinfo_df: Raw instance info DataFrame.
        cell_id: Cell line identifier (e.g., 'A549').
    
    Returns:
        Filtered DataFrame with knockdown perturbation samples.
    """
    print(f"Filtering knockdown perturbation data for {cell_id}...")
    
    mask = (
        (instinfo_df['cell_iname'] == cell_id) &
        (~instinfo_df['cmap_name'].isna()) &
        (instinfo_df['pert_type'] == 'trt_xpr')
    )

    if require_no_failure:
        mask = mask & (instinfo_df['failure_mode'].isna())
    
    filtered_df = instinfo_df[mask].copy()
    print(f"  {len(instinfo_df)} -> {len(filtered_df)} samples")
    
    return filtered_df


def filter_instinfo_for_sh(
    instinfo_df: pd.DataFrame,
    cell_id: str = 'A549',
    require_no_failure: bool = True,
) -> pd.DataFrame:
    """Filter instance info for shRNA perturbations.
    
    Selects samples matching:
    - Specified cell line
    - No failure mode
    - Valid cmap_name (gene symbol)
    - shRNA perturbation type (trt_sh)
    
    Args:
        instinfo_df: Raw instance info DataFrame.
        cell_id: Cell line identifier (e.g., 'A549').
    
    Returns:
        Filtered DataFrame with shRNA perturbation samples.
    """
    print(f"Filtering shRNA perturbation data for {cell_id}...")
    
    mask = (
        (instinfo_df['cell_iname'] == cell_id) &
        (~instinfo_df['cmap_name'].isna()) &
        (instinfo_df['pert_type'] == 'trt_sh')
    )

    if require_no_failure:
        mask = mask & (instinfo_df['failure_mode'].isna())
    
    filtered_df = instinfo_df[mask].copy()
    print(f"  {len(instinfo_df)} -> {len(filtered_df)} samples")
    
    return filtered_df



def canonicalize_smiles(smiles: str) -> str:
    """Convert SMILES to canonical form using RDKit.
    
    Args:
        smiles: Input SMILES string.
    
    Returns:
        Canonical SMILES string, or None if invalid.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is not None:
            return Chem.MolToSmiles(mol, canonical=True)
    except Exception:
        pass
    return None


def load_compound_info(base_dir: str) -> pd.DataFrame:
    """Load and canonicalize compound info data.
    
    Args:
        base_dir: Base directory containing compound info files.
    
    Returns:
        DataFrame with compound info including canonical SMILES.
    """
    canonical_file = os.path.join(base_dir, 'compoundinfo_beta_canonical.txt')
    raw_file = os.path.join(base_dir, 'compoundinfo_beta.txt')
    
    if os.path.exists(canonical_file):
        print(f"Loading compound data from {canonical_file}...")
        return pd.read_csv(canonical_file, sep='\t', low_memory=False)
    
    print(f"Processing compound data and saving to {canonical_file}...")
    compound_df = pd.read_csv(raw_file, sep='\t', low_memory=False)
    compound_df['canonical_smiles'] = compound_df['canonical_smiles'].apply(canonicalize_smiles)
    compound_df.to_csv(canonical_file, sep='\t', index=False)
    
    return compound_df


def load_instance_info(inst_file: str) -> pd.DataFrame:
    """Load instance info with relevant columns only.
    
    Args:
        inst_file: Path to instance info file.
    
    Returns:
        DataFrame with instance metadata.
    """
    columns = [
        'sample_id', 'pert_id', 'cmap_name', 'pert_type', 'cell_iname',
        'pert_dose', 'pert_dose_unit', 'pert_time', 'pert_time_unit', 'failure_mode'
    ]
    
    print(f"Loading instance info from {inst_file}...")
    return pd.read_csv(inst_file, sep='\t', low_memory=False, usecols=columns)


# =============================================================================
# Main
# =============================================================================

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="Filter LINCS L1000 data for a specific cell line."
    )
    parser.add_argument(
        '--cell_id', type=str, default='A549',
        help='Cell line ID to filter for (default: A549)'
    )
    parser.add_argument(
        '--train_sample_id_path', type=str, default=None,
        help='Path to train sample ID TSV file (with sample_id column)'
    )
    parser.add_argument(
        '--test_sample_id_path', type=str, default=None,
        help='Path to test sample ID TSV file (with sample_id column)'
    )
    parser.add_argument(
        '--base_dir', type=str,
        default=os.environ.get('MOAGENT_CLUE_DIR', 'data/clue.io'),
        help='Base directory for LINCS data files'
    )
    args = parser.parse_args()
    
    # Define paths
    inst_file = os.path.join(args.base_dir, 'instinfo_beta.txt')
    processed_dir = os.path.join(args.base_dir, 'processed')
    os.makedirs(processed_dir, exist_ok=True)
    
    # Load compound info and build pert_id -> SMILES mapping
    compound_df = load_compound_info(args.base_dir)
    pert_id_to_smiles = compound_df.set_index('pert_id')['canonical_smiles'].to_dict()
    print(f"  Loaded {len(pert_id_to_smiles)} compound mappings")
    
    # Load instance info
    instinfo = load_instance_info(inst_file)
    print(f"  Loaded {len(instinfo)} instances")
    
    # Filter compound perturbation data for cell line
    print("\n--- Processing Compound Perturbations ---")
    cp_df = filter_instinfo_for_cp(instinfo, cell_id=args.cell_id)
    cp_df['smiles'] = cp_df['pert_id'].map(pert_id_to_smiles)
    cp_df = cp_df.dropna(subset=['smiles']).reset_index(drop=True)
    print(f"  {len(cp_df)} total compound perturbation samples for {args.cell_id}")
    
    # Process TRAIN data
    if args.train_sample_id_path is not None:
        print(f"\n--- Processing TRAIN Data ---")
        print(f"  Loading train sample IDs from: {args.train_sample_id_path}")
        train_sample_df = pd.read_csv(args.train_sample_id_path, sep='\t')
        train_sample_set = set(train_sample_df['sample_id'].tolist())
        
        train_cp_df = cp_df[cp_df['sample_id'].isin(train_sample_set)].reset_index(drop=True)
        print(f"  {len(train_cp_df)} train samples matched")
        
        # Save train inst info
        train_output_path = os.path.join(processed_dir, f'{args.cell_id.lower()}_cp_instinfo_train.txt')
        train_cp_df.to_csv(train_output_path, sep='\t', index=False, columns=CP_OUTPUT_COLUMNS)
        print(f"  Saved to {train_output_path}")
        
        # Save train sample IDs
        train_sample_path = os.path.join(processed_dir, f'{args.cell_id.lower()}_train_sample_id.txt')
        train_cp_df[['sample_id']].to_csv(train_sample_path, sep='\t', index=False)
        print(f"  Saved train sample IDs to {train_sample_path}")
    
    # Process TEST data
    if args.test_sample_id_path is not None:
        print(f"\n--- Processing TEST Data ---")
        print(f"  Loading test sample IDs from: {args.test_sample_id_path}")
        test_sample_df = pd.read_csv(args.test_sample_id_path, sep='\t')
        test_sample_set = set(test_sample_df['sample_id'].tolist())
        
        test_cp_df = cp_df[cp_df['sample_id'].isin(test_sample_set)].reset_index(drop=True)
        print(f"  {len(test_cp_df)} test samples matched")
        
        # Save test inst info
        test_output_path = os.path.join(processed_dir, f'{args.cell_id.lower()}_cp_instinfo_test.txt')
        test_cp_df.to_csv(test_output_path, sep='\t', index=False, columns=CP_OUTPUT_COLUMNS)
        print(f"  Saved to {test_output_path}")
        
        # Save test sample IDs
        test_sample_path = os.path.join(processed_dir, f'{args.cell_id.lower()}_test_sample_id.txt')
        test_cp_df[['sample_id']].to_csv(test_sample_path, sep='\t', index=False)
        print(f"  Saved test sample IDs to {test_sample_path}")
    
    # Process knockdown perturbation data (no train/test split for XPR)
    print("\n--- Processing Knockdown Perturbations ---")
    xpr_output_path = os.path.join(processed_dir, f'{args.cell_id.lower()}_xpr_instinfo.txt')
    
    xpr_df = filter_instinfo_for_xpr(instinfo, cell_id=args.cell_id)
    
    print(f"  {len(xpr_df)} knockdown perturbation samples")
    print(f"  Saving to {xpr_output_path}")
    xpr_df.to_csv(xpr_output_path, sep='\t', index=False, columns=XPR_OUTPUT_COLUMNS)
    
    # Process shRNA perturbation data (no train/test split for shRNA)
    print("\n--- Processing shRNA Perturbations ---")
    sh_output_path = os.path.join(processed_dir, f'{args.cell_id.lower()}_sh_instinfo.txt')
    
    sh_df = filter_instinfo_for_sh(instinfo, cell_id=args.cell_id)
    
    print(f"  {len(sh_df)} shRNA perturbation samples")
    print(f"  Saving to {sh_output_path}")
    sh_df.to_csv(sh_output_path, sep='\t', index=False, columns=XPR_OUTPUT_COLUMNS)
    
    print("\n--- Processing Complete ---")
    if args.train_sample_id_path:
        print(f"  Train compound samples: {len(train_cp_df)}")
    if args.test_sample_id_path:
        print(f"  Test compound samples: {len(test_cp_df)}")
    print(f"  Knockdown samples: {len(xpr_df)}")
