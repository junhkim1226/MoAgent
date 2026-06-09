"""
BindingDB Toolkit - Query binding affinity data from BindingDB.

This module provides functionality for:
- Querying BindingDB for compound-target binding affinity
- Converting affinity values to pIC50 format (compatible with DTI model interface)
- Returning predictions in the same format as DTIExternalRunner
"""

import math
import os
import re
import json
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote

import requests
import pandas as pd

# try:
#     from chembl_webresource_client.new_client import new_client
# except ImportError:
#     print("WARNING: chembl_webresource_client not installed. ChEMBL queries will not work.")
#     new_client = None
new_client = None


# =============================================================================
# Constants
# =============================================================================

# Maximum length for sanitized filenames
MAX_FILENAME_LENGTH = 120

# Characters invalid in filenames (Windows-compatible)
INVALID_FILENAME_CHARS = r'<>:"/\\|?*\x00-\x1F'

# Default pIC50 value for targets with no binding data (weak/no binding)
DEFAULT_PIC50 = 5.0


# =============================================================================
# BindingDB Toolkit
# =============================================================================

class BindingDBToolkit:
    """Toolkit for querying compound-target binding affinity data from BindingDB.
    
    Provides a predict() interface compatible with DTIExternalRunner, returning
    pIC50 values for compound-target pairs.
    
    Attributes:
        base_dir: Base directory for data files.
        uniprot_name_to_gene: Mapping from UniProt names to gene symbols.
        chembl_id_to_gene: Mapping from ChEMBL IDs to gene symbols.
        chembl_id_to_name: Mapping from ChEMBL IDs to target names.
    """
    
    def __init__(
        self,
        base_dir: str,
        chembl_target_path: str = 'data/chembl/chembl_target.tsv',
        gene_symbol_to_uniprot_path: str = 'data/uniprot/gene_symbol_to_uniprot_name.tsv',
    ):
        """Initialize BindingDBToolkit.
        
        Args:
            base_dir: Base directory for data files.
            chembl_target_path: Path to ChEMBL target mapping file.
            gene_symbol_to_uniprot_path: Path to gene symbol to UniProt mapping file.
        """
        self.base_dir = base_dir
        self.chembl_target_path = chembl_target_path
        self.gene_symbol_to_uniprot_path = gene_symbol_to_uniprot_path
        
        # Load mappings
        self.uniprot_name_to_gene = self._load_uniprot_mapping()
        self.chembl_id_to_gene, self.chembl_id_to_name = self._load_chembl_mapping()

    # =========================================================================
    # DTI-compatible Interface
    # =========================================================================

    def predict(
        self,
        smiles: str,
        targets: List[str],
        compound_name: Optional[str] = None,
        true_targets: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        output_tag: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, Any]]]:
        """Query BindingDB and return predictions in DTIExternalRunner format.
        
        This method provides an interface compatible with DTIExternalRunner.predict(),
        allowing BindingDB to be used as an oracle for DTI model comparison.
        
        Args:
            smiles: SMILES string of the compound.
            targets: List of target gene symbols to query.
            compound_name: Optional compound name (for logging).
            true_targets: Optional list of true targets (not used, for interface compatibility).
            output_dir: Optional output directory (for saving results).
            output_tag: Optional output tag (for naming result files).
        
        Returns:
            Tuple of (predictions, payload):
            - predictions: Dict mapping target -> pIC50 value
            - payload: Full result dict for logging (DTI-compatible format)
        """
        if not smiles or not targets:
            return None, None
        
        unique_targets = [t for t in dict.fromkeys(targets) if t]
        
        # Query BindingDB for raw affinity data
        bindingdb_results = self.query_bindingdb_by_smiles(
            smiles=smiles,
            target_protein_list=unique_targets,
            cutoff=1.0
        )
        
        # Convert to pIC50 predictions
        predictions = {}
        for target in unique_targets:
            df = bindingdb_results.get(target)
            predictions[target] = self._aggregate_to_pic50(df)
        
        # Build DTI-compatible payload
        payload = {
            "predictions": {
                smiles: {
                    "name": compound_name or "query",
                    "true_target": true_targets or [],
                    "explored_targets": predictions,
                }
            },
            "source": "bindingdb",
        }
        
        # Save to file if output_dir specified
        if output_dir and output_tag:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, f"bindingdb_predictions_{output_tag}.json")
            try:
                with open(output_path, 'w') as f:
                    json.dump(payload, f, indent=2)
            except OSError as e:
                print(f"  WARNING: Failed to save predictions: {e}")
        
        return predictions, payload

    def _convert_nm_to_pic50(self, affinity_nm: float) -> float:
        """Convert affinity in nM to pIC50.
        
        pIC50 = -log10(affinity_M) = -log10(affinity_nM * 1e-9) = 9 - log10(affinity_nM)
        
        Args:
            affinity_nm: Affinity value in nM.
        
        Returns:
            pIC50 value.
        """
        if affinity_nm <= 0:
            return DEFAULT_PIC50
        return 9.0 - math.log10(affinity_nm)

    def _aggregate_to_pic50(self, df: Optional[Any]) -> float:
        """Aggregate affinity DataFrame to single pIC50 value.
        
        Uses minimum affinity (strongest binding) -> maximum pIC50.
        If no data available, returns DEFAULT_PIC50 (5.0).
        
        Args:
            df: DataFrame with affinity_value_nM column, or None/empty.
        
        Returns:
            Single pIC50 value (float).
        """
        if df is None or (hasattr(df, 'empty') and df.empty):
            return DEFAULT_PIC50
        
        # Parse numeric affinity values
        affinities = []
        for val in df['affinity_value_nM']:
            try:
                # Handle string values like "100 nM" or numeric
                if isinstance(val, str):
                    val = val.replace('nM', '').replace('>', '').replace('<', '').strip()
                numeric_val = float(val)
                if numeric_val > 0:
                    affinities.append(numeric_val)
            except (ValueError, TypeError):
                continue
        
        if not affinities:
            return DEFAULT_PIC50
        
        # Minimum affinity = strongest binding = maximum pIC50
        min_affinity = min(affinities)
        return self._convert_nm_to_pic50(min_affinity)

    # =========================================================================
    # Data Loading Methods
    # =========================================================================

    def _load_uniprot_mapping(self) -> Optional[Dict[str, str]]:
        """Load UniProt name to gene symbol mapping.
        
        Returns:
            Dictionary mapping UniProt names to gene symbols, or None if not found.
        """
        print("Loading UniProt name to gene symbol mapping...")
        path = os.path.join(self.base_dir, self.gene_symbol_to_uniprot_path)
        
        if not os.path.exists(path):
            print(f"  WARNING: UniProt mapping file not found at {path}")
            return None
        
        df = pd.read_csv(path, sep='\t', usecols=['gene_symbol', 'uniprot_name'])
        df['gene_symbol'] = df['gene_symbol'].astype(str)
        mapping = df.set_index('uniprot_name')['gene_symbol'].to_dict()
        
        print(f"  Loaded {len(mapping)} UniProt to gene symbol mappings")
        return mapping

    def _load_chembl_mapping(self) -> tuple[Dict[str, str], Dict[str, str]]:
        """Load ChEMBL target to gene symbol mapping.
        
        Returns:
            Tuple of (chembl_id_to_gene, chembl_id_to_name) dictionaries.
        """
        print("Loading ChEMBL target mapping...")
        chembl_path = os.path.join(self.base_dir, self.chembl_target_path)
        uniprot_path = os.path.join(self.base_dir, self.gene_symbol_to_uniprot_path)
        
        chembl_df = pd.read_csv(chembl_path, sep='\t')
        
        # Build name to gene symbol lookup (case-insensitive)
        uniprot_df = pd.read_csv(
            uniprot_path, sep='\t', usecols=['gene_symbol', 'uniprot_name']
        )
        name_to_gene = uniprot_df.set_index(
            uniprot_df['uniprot_name'].str.lower()
        )['gene_symbol'].to_dict()
        
        # Map ChEMBL target names to gene symbols
        chembl_df['Gene Symbol'] = chembl_df['Name'].apply(
            lambda x: name_to_gene.get(x.lower()) if pd.notna(x) else None
        )
        chembl_df = chembl_df.dropna(subset=['Gene Symbol'])
        
        id_to_gene = chembl_df.set_index('ChEMBL ID')['Gene Symbol'].to_dict()
        id_to_name = chembl_df.set_index('ChEMBL ID')['Name'].to_dict()
        
        print(f"  Loaded {len(id_to_gene)} ChEMBL target mappings")
        return id_to_gene, id_to_name

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _sanitize_filename(self, name: str, max_length: int = MAX_FILENAME_LENGTH) -> str:
        """Sanitize string for use as filename.
        
        Args:
            name: String to sanitize.
            max_length: Maximum length for the result.
        
        Returns:
            Sanitized filename-safe string.
        """
        name = re.sub(r"\s+", "_", str(name))
        name = re.sub(f"[{INVALID_FILENAME_CHARS}]", "_", name)
        name = name.rstrip(" .")
        return name[:max_length] if len(name) > max_length else name

    def _get_cache_path(self, cache_type: str, smiles: str, extension: str) -> str:
        """Get cache file path for a given SMILES.
        
        Args:
            cache_type: Cache subdirectory name ('chembl' or 'bindingdb').
            smiles: SMILES string to create cache key from.
            extension: File extension (e.g., 'csv', 'json').
        
        Returns:
            Full path to cache file.
        """
        cache_dir = os.path.join(self.base_dir, 'cache', cache_type)
        os.makedirs(cache_dir, exist_ok=True)
        safe_smiles = self._sanitize_filename(smiles)
        return os.path.join(cache_dir, f"{safe_smiles}.{extension}")

    # =========================================================================
    # Query Methods
    # =========================================================================

    def query_binding_affinity_by_smiles(
        self, smiles: str, target_protein_list: List[str], cutoff: float = 1.0
    ) -> Dict[str, pd.DataFrame]:
        """Query binding affinity from both ChEMBL and BindingDB.
        
        Args:
            smiles: SMILES string of the compound.
            target_protein_list: List of target protein gene symbols.
            cutoff: Tanimoto similarity cutoff for BindingDB query.
        
        Returns:
            Dictionary mapping target proteins to DataFrames with affinity data.
        """
        chembl_results = self.query_chembl_by_smiles(smiles, target_protein_list, cutoff)
        bindingdb_results = self.query_bindingdb_by_smiles(smiles, target_protein_list, cutoff)
        
        combined_results = {}
        for target in target_protein_list:
            chembl_df = chembl_results.get(target, pd.DataFrame())
            bindingdb_df = bindingdb_results.get(target, pd.DataFrame())
            
            if chembl_df.empty and bindingdb_df.empty:
                combined_results[target] = pd.DataFrame()
                continue
            
            # Merge and deduplicate
            combined = pd.concat([chembl_df, bindingdb_df], ignore_index=True)
            combined = combined.drop_duplicates(
                subset=['gene_symbol', 'affinity_value_nM'], keep='first'
            )
            
            if not combined.empty:
                combined_results[target] = combined
        
        return combined_results

    def query_chembl_by_smiles(
        self, smiles: str, target_protein_list: List[str], cutoff: float = 1.0
    ) -> Dict[str, pd.DataFrame]:
        """Query ChEMBL database for binding affinity data.
        
        Args:
            smiles: SMILES string of the compound.
            target_protein_list: List of target protein gene symbols.
            cutoff: Not used for ChEMBL (included for API consistency).
        
        Returns:
            Dictionary mapping target proteins to DataFrames with affinity data.
        """
        if new_client is None:
            print("ERROR: ChEMBL client not available")
            return {}
        
        try:
            cache_path = self._get_cache_path('chembl', smiles, 'csv')
            
            # Load from cache or fetch from API
            if os.path.exists(cache_path):
                print(f"Loading cached ChEMBL data for SMILES: {smiles[:30]}...")
                df = pd.read_csv(cache_path)
            else:
                df = self._fetch_chembl_data(smiles, cache_path)
                if df is None:
                    return {}
            
            # Process results for each target
            return self._process_chembl_results(df, target_protein_list)
        
        except Exception as e:
            print(f"ERROR: ChEMBL query failed: {e}")
            return {}

    def _fetch_chembl_data(self, smiles: str, cache_path: str) -> Optional[pd.DataFrame]:
        """Fetch affinity data from ChEMBL API.
        
        Args:
            smiles: SMILES string of the compound.
            cache_path: Path to save cached results.
        
        Returns:
            DataFrame with activity data, or None if not found.
        """
        print(f"Fetching ChEMBL data for SMILES: {smiles[:30]}...")
        
        # Search for molecule by SMILES
        molecule = new_client.molecule
        molecule_search = molecule.filter(smiles=smiles)
        
        if not molecule_search:
            print(f"No molecule found for SMILES: {smiles[:30]}...")
            return None
        
        molecule_id = molecule_search[0]['molecule_chembl_id']
        print(f"  SMILES -> Molecule ID: {molecule_id}")
        
        # Fetch activity data
        activity = new_client.activity
        activity_results = activity.filter(
            molecule_chembl_id=molecule_id,
            pchembl_value__isnull=False  # Only valid activity data
        )
        
        if not activity_results:
            print("  No activity data found")
            return None
        
        df = pd.DataFrame(activity_results)
        
        # Select relevant columns
        columns = [
            'molecule_chembl_id', 'target_chembl_id', 'target_organism',
            'assay_description', 'standard_type', 'standard_relation',
            'standard_value', 'standard_units', 'pchembl_value'
        ]
        df = df[[c for c in columns if c in df.columns]]
        
        # Add gene symbol and name mappings
        df['gene_symbol'] = df['target_chembl_id'].map(self.chembl_id_to_gene)
        df['name'] = df['target_chembl_id'].map(self.chembl_id_to_name)
        df['source'] = 'chembl'
        
        # Cache results
        try:
            df.to_csv(cache_path, index=False)
        except OSError as e:
            print(f"  WARNING: Failed to cache ChEMBL data: {e}")
        
        return df

    def _process_chembl_results(
        self, df: pd.DataFrame, target_protein_list: List[str]
    ) -> Dict[str, pd.DataFrame]:
        """Process ChEMBL results for specific target proteins.
        
        Args:
            df: Raw ChEMBL activity DataFrame.
            target_protein_list: List of target protein gene symbols.
        
        Returns:
            Dictionary mapping target proteins to processed DataFrames.
        """
        results = {}
        
        for target in target_protein_list:
            print(f"  Processing target: {target}")
            target_df = df[df['gene_symbol'] == target]
            
            if target_df.empty:
                print(f"    No data found for {target}")
                results[target] = pd.DataFrame()
                continue
            
            records = []
            for _, row in target_df.iterrows():
                # Validate units
                if row['standard_units'] != 'nM':
                    raise ValueError(
                        f"Unsupported units '{row['standard_units']}' for {target}. Only 'nM' supported."
                    )
                
                # Format affinity value
                affinity = row['standard_value']
                if row['standard_relation'] != '=':
                    affinity = f"{row['standard_value']} {row['standard_units']}"
                
                records.append({
                    'affinity_value_nM': affinity,
                    'measurement_type': row['standard_type'],
                    'uniprot_name': row['name'],
                    'gene_symbol': row['gene_symbol'],
                    'species': row['target_organism'],
                })
            
            if records:
                result_df = pd.DataFrame(records)
                result_df = result_df.sort_values('affinity_value_nM').reset_index(drop=True)
                print(f"    Found {len(result_df)} records")
                results[target] = result_df
            else:
                results[target] = pd.DataFrame()
        
        return results

    def query_bindingdb_by_smiles(
        self, smiles: str, target_protein_list: List[str], cutoff: float = 1.0
    ) -> Dict[str, pd.DataFrame]:
        """Query BindingDB for binding affinity data.
        
        Args:
            smiles: SMILES string of the compound.
            target_protein_list: List of target protein gene symbols.
            cutoff: Tanimoto similarity cutoff (0-1).
        
        Returns:
            Dictionary mapping target proteins to DataFrames with affinity data.
        """
        if not smiles or not target_protein_list:
            print("ERROR: SMILES or target protein list is empty")
            return {}
        
        print(f"--- Querying BindingDB for SMILES: {smiles[:30]}... ---")
        
        try:
            cache_path = self._get_cache_path('bindingdb', smiles, 'json')
            
            # Load from cache or fetch from API
            if os.path.exists(cache_path):
                print(f"  Loading cached BindingDB data")
                with open(cache_path, 'r') as f:
                    json_data = json.load(f)
                if json_data.get("getTargetByCompoundResponse", {}).get("bdb.affinities", []) == []:
                    print("Empty bindingdb data. Fetching from API")
                    json_data = self._fetch_bindingdb_data(smiles, cutoff, cache_path)
                    if json_data is None:
                        return {}
            else:
                json_data = self._fetch_bindingdb_data(smiles, cutoff, cache_path)
                if json_data is None:
                    return {}
            
            # Extract affinity data
            affinities = json_data.get('getTargetByCompoundResponse', {})
            affinities = affinities.get('bdb.affinities', [])
            
            # Process results for each target
            return self._process_bindingdb_results(affinities, target_protein_list)
        
        except requests.exceptions.RequestException as e:
            print(f"ERROR: BindingDB request failed: {e}")
            return {}
        except Exception as e:
            print(f"ERROR: BindingDB query failed: {e}")
            return {}

    def _fetch_bindingdb_data(
        self, smiles: str, cutoff: float, cache_path: str
    ) -> Optional[dict]:
        """Fetch affinity data from BindingDB API.
        
        Args:
            smiles: SMILES string of the compound.
            cutoff: Tanimoto similarity cutoff.
            cache_path: Path to save cached results.
        
        Returns:
            JSON response data, or None on error.
        """
        print(f"  Fetching BindingDB data...")

        if smiles == 'COC1CC2CCC(C)C(O)(O2)C(=O)C(=O)N2CCCCC2C(=O)OC(C(C)CC2CCC(OCCO)C(OC)C2)CC(=O)C(C)C=C(C)C(O)C(OC)C(=O)C(C)CC(C)C=CC=CC=C1C':
            print(f'DEBUG] Current drug is everolimus. Due to API issue, we convert smiles into valid one')
            smiles = '[H][C@@]12CC[C@@H](C)[C@@](O)(O1)C(=O)C(=O)N1CCCC[C@@]1([H])C(=O)O[C@@]([H])(CC(=O)[C@H](C)\C=C(C)\[C@@H](O)[C@@H](OC)C(=O)[C@H](C)C[C@H](C)\C=C\C=C\C=C(C)\[C@H](C2)OC)[C@H](C)C[C@@H]1CC[C@@H](OCCO)[C@@H](C1)OC'
        elif smiles == 'Clc1cccc(Cl)c1N=C1NCCN1':
            print(f'DEBUG] Current drug is clonidine. Due to API issue, we convert smiles into valid one')
            smiles = 'Clc1cccc(Cl)c1NC1=NCCN1'
        elif smiles == 'CCCc1nc(C(C)(C)O)c(C(=O)O)n1Cc1ccc(-c2ccccc2-c2nn[nH]n2)cc1':
            print(f'DEBUG] Current drug is olmesartan. Due to API issue, we convert smiles into valid one')
            smiles = 'CCCc1nc(c(C(O)=O)n1Cc1ccc(cc1)-c1ccccc1-c1nnn[nH]1)C(C)(C)O'
        
        encoded_smiles = quote(smiles, safe='')
        url = (
            f"https://www.bindingdb.org/rest/getTargetByCompound"
            f"?smiles={encoded_smiles}&cutoff={cutoff}&response=application/json"
        )

        print(f"DEBUG] {url}")
        
        response = requests.get(url, timeout=180)
        response.raise_for_status()
        
        try:
            json_data = response.json()
        except ValueError:
            json_data = json.loads(response.text)
        
        # Cache results
        try:
            with open(cache_path, 'w') as f:
                json.dump(json_data, f, indent=2)
        except OSError as e:
            print(f"  WARNING: Failed to cache BindingDB data: {e}")
        
        return json_data

    def _process_bindingdb_results(
        self, affinities: List[dict], target_protein_list: List[str]
    ) -> Dict[str, pd.DataFrame]:
        """Process BindingDB results for specific target proteins.
        
        Args:
            affinities: List of affinity records from BindingDB.
            target_protein_list: List of target protein gene symbols.
        
        Returns:
            Dictionary mapping target proteins to processed DataFrames.
        """
        results = {}
        
        for target in target_protein_list:
            print(f"  Processing target: {target}")
            
            records = []
            for item in affinities:
                uniprot_name = item.get('bdb.target', '')
                gene_symbol = self.uniprot_name_to_gene.get(uniprot_name, '')
                
                if gene_symbol != target:
                    continue
                
                records.append({
                    'affinity_value_nM': item.get('bdb.affinity', ''),
                    'measurement_type': item.get('bdb.affinity_type', ''),
                    'uniprot_name': uniprot_name,
                    'gene_symbol': gene_symbol,
                    'species': item.get('bdb.species', ''),
                    'source': 'bindingdb',
                })
            
            if records:
                result_df = pd.DataFrame(records)
                result_df = result_df[result_df['species'] == 'Human']
                result_df = result_df.sort_values('affinity_value_nM').reset_index(drop=True)
                print(f"    Found {len(result_df)} records")
                results[target] = result_df
            else:
                print(f"    No data found for {target}")
                results[target] = pd.DataFrame()
        
        return results


# =============================================================================
# Main (Testing)
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Test script for BindingDBToolkit")
    parser.add_argument(
        "--base_dir", type=str,
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Base directory for data files"
    )
    parser.add_argument(
        "--smiles", type=str,
        default='COc1cc2ncnc(Nc3ccc(F)c(Cl)c3)c2cc1OCCCN1CCOCC1',
        help="SMILES string to query"
    )
    parser.add_argument(
        "--targets", type=str, nargs='+',
        default=["EGFR"],
        help="Target protein gene symbols"
    )
    parser.add_argument(
        "--test-predict", action="store_true",
        help="Test the DTI-compatible predict() method"
    )
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("Testing BindingDBToolkit")
    print("=" * 60 + "\n")
    
    # Initialize toolkit
    toolkit = BindingDBToolkit(args.base_dir)
    
    print(f"Base directory: {args.base_dir}")
    print(f"SMILES: {args.smiles[:50]}...")
    print(f"Target proteins: {args.targets}")
    
    # Test BindingDB query
    print("\n--- Testing BindingDB Query ---")
    try:
        bindingdb_results = toolkit.query_bindingdb_by_smiles(
            smiles=args.smiles,
            target_protein_list=args.targets,
            cutoff=1.0
        )
        
        for target, df in bindingdb_results.items():
            print(f"\n{target}:")
            if df.empty:
                print("  No results found")
            else:
                print(df.head().to_string())
    except Exception as e:
        print(f"BindingDB query failed: {e}")
    
    # Test DTI-compatible predict() method
    if args.test_predict:
        print("\n--- Testing DTI-compatible predict() ---")
        try:
            predictions, payload = toolkit.predict(
                smiles=args.smiles,
                targets=args.targets,
                compound_name="test_compound",
            )
            
            print("\nPredictions (pIC50):")
            if predictions:
                for target, pic50 in predictions.items():
                    print(f"  {target}: {pic50:.3f}")
            else:
                print("  No predictions")
            
            print("\nPayload structure:")
            print(f"  Keys: {list(payload.keys()) if payload else 'None'}")
        except Exception as e:
            print(f"predict() test failed: {e}")
    
    # Test ChEMBL query
    # print("\n--- Testing ChEMBL Query ---")
    # print(new_client)
    # if new_client is not None:
    #     try:
    #         chembl_results = toolkit.query_chembl_by_smiles(
    #             smiles=args.smiles,
    #             target_protein_list=args.targets,
    #             cutoff=1.0
    #         )
    #         
    #         for target, df in chembl_results.items():
    #             print(f"\n{target}:")
    #             if df.empty:
    #                 print("  No results found")
    #             else:
    #                 print(df.head().to_string())
    #     except Exception as e:
    #         print(f"ChEMBL query failed: {e}")
    # else:
    #     print("ChEMBL client not available. Skipping.")
    
    # Test combined query
    # print("\n--- Testing Combined Query ---")
    # try:
    #     combined_results = toolkit.query_binding_affinity_by_smiles(
    #         smiles=args.smiles,
    #         target_protein_list=args.targets,
    #         cutoff=1.0
    #     )
    #     
    #     for target, df in combined_results.items():
    #         print(f"\n{target}:")
    #         if df.empty:
    #             print("  No results found")
    #         else:
    #             print(df.to_string())
    # except Exception as e:
    #     print(f"Combined query failed: {e}")
    
    print("\n--- Test Complete ---")
