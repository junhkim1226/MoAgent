"""
LINCS Toolkit - A toolkit for analyzing LINCS L1000 gene expression data.

This module provides functionality for:
- Similarity search (compound and knockdown signatures)
- Structure-based compound similarity
- Transcription factor activity prediction
- Pathway and hallmark activity prediction
"""

import os
import json
import warnings
from typing import Tuple, Dict, Optional, List, Any, Callable
from collections import defaultdict

import numpy as np
import pandas as pd
from cmapPy.pandasGEXpress.parse import parse
from sklearn.metrics.pairwise import cosine_similarity
from scipy.stats import pearsonr, spearmanr
import decoupler as dc

from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem
from rdkit import RDLogger

# Suppress RDKit and cmapPy warnings
RDLogger.DisableLog('rdApp.*')
warnings.filterwarnings(
    "ignore", category=FutureWarning, module="cmapPy.pandasGEXpress.parse_gctx"
)


# =============================================================================
# Similarity Functions
# =============================================================================

def cosine_similarity_func(vector1: np.ndarray, vectors2: np.ndarray) -> np.ndarray:
    """Compute cosine similarity between a query vector and multiple target vectors.
    
    Args:
        vector1: Query vector (1D array).
        vectors2: Target vectors (2D array, shape: [n_samples, n_features]).
    
    Returns:
        Array of cosine similarity scores.
    """
    return cosine_similarity(vector1.reshape(1, -1), vectors2)[0]


def pearson_similarity_func(vector1: np.ndarray, vectors2: np.ndarray) -> np.ndarray:
    """Compute Pearson correlation between a query vector and multiple target vectors.
    
    Args:
        vector1: Query vector (1D array).
        vectors2: Target vectors (2D array, shape: [n_samples, n_features]).
    
    Returns:
        Array of Pearson correlation coefficients.
    """
    return np.array([pearsonr(vector1, v)[0] for v in vectors2])


def spearman_similarity_func(vector1: np.ndarray, vectors2: np.ndarray) -> np.ndarray:
    """Compute Spearman correlation between a query vector and multiple target vectors.
    
    Args:
        vector1: Query vector (1D array).
        vectors2: Target vectors (2D array, shape: [n_samples, n_features]).
    
    Returns:
        Array of Spearman correlation coefficients.
    """
    return np.array([spearmanr(vector1, v)[0] for v in vectors2])


# Available similarity methods
SIMILARITY_FUNCTIONS: Dict[str, Callable] = {
    'cosine': cosine_similarity_func,
    'pearson': pearson_similarity_func,
}


def get_similarity_function(method: str = 'cosine') -> Callable:
    """Get similarity function by name.
    
    Args:
        method: Similarity method name ('cosine' or 'pearson').
    
    Returns:
        Similarity function.
    
    Raises:
        ValueError: If method is not supported.
    """
    if method not in SIMILARITY_FUNCTIONS:
        raise ValueError(
            f"Unknown similarity method: {method}. "
            f"Available: {list(SIMILARITY_FUNCTIONS.keys())}"
        )
    return SIMILARITY_FUNCTIONS[method]


# =============================================================================
# LINCS Toolkit
# =============================================================================

class LINCSToolkit:
    """Toolkit for LINCS L1000 data analysis.
    
    Provides methods for similarity search, structure-based compound search,
    and various bioinformatics activity predictions (TF, pathway, hallmark).
    
    Attributes:
        base_dir: Base directory for all data files.
        cell_id: Cell line identifier (e.g., 'A549').
        gene_mask_type: Gene filtering type ('landmark', 'best_inferred', 'inferred').
        train_sample_id_list: List of training sample IDs.
        morgan_fingerprint_cache: Precomputed Morgan fingerprints for compounds.
    """
    
    def __init__(
        self,
        base_dir: str,
        cell_id: str = 'A549',
        gene_mask_type: str = 'best_inferred',
        gctx_dir: str = 'data/clue.io',
        kg_dir: str = 'data/kg',
        gene_regulatory_network: str = 'collectri',
        train_sample_id_path: str = 'data/clue.io/processed/a549_train_sample_id.txt',
        test_sample_id_path: Optional[str] = None,
        drug_target_path: str = 'data/drug_target.json',
    ):
        """Initialize LINCSToolkit.
        
        Args:
            base_dir: Base directory for data files.
            cell_id: Cell line ID.
            gene_mask_type: Gene filtering type.
            gctx_dir: Directory containing GCTX files.
            kg_dir: Directory containing knowledge graph files.
            gene_regulatory_network: Network to use ('collectri' or 'dorothea').
            train_sample_id_path: Path to training sample IDs file.
            test_sample_id_path: Path to test sample IDs file (optional).
            drug_target_path: Path to drug-target mapping JSON.
        """
        self.base_dir = base_dir
        self.cell_id = cell_id
        self.gctx_dir = gctx_dir
        self.kg_dir = kg_dir
        self.gene_mask_type = gene_mask_type
        self.drug_target_path = drug_target_path
        
        # Configure GCTX file paths (Level 4 data)
        # Support both absolute and relative paths for gctx_dir
        if os.path.isabs(gctx_dir):
            gctx_base = gctx_dir
        else:
            gctx_base = os.path.join(base_dir, gctx_dir)
        
        self.gctx_files = {
            'trt_cp': os.path.join(
                gctx_base, 'level4_beta_trt_cp_n1805898x12328.gctx'
            ),
            'trt_xpr': os.path.join(
                gctx_base, 'level4_beta_trt_xpr_n420583x12328.gctx'
            ),
            'trt_sh': os.path.join(
                gctx_base, 'level4_beta_trt_sh_n453175x12328.gctx'
            ),
        }
        
        print("=" * 60)
        print("Initializing LINCSToolkit...")
        print("=" * 60)
        
        # Load core data
        self.gene_info = self._load_gene_info()
        self.train_cpd_inst_info, self.xpr_inst_info, self.sh_inst_info = self._load_instance_info('train')
        
        # Load test inst info if path provided
        self.test_cpd_inst_info = None
        if test_sample_id_path is not None:
            self.test_cpd_inst_info, _, _ = self._load_instance_info('test')
            print(f"  Loaded {len(self.test_cpd_inst_info)} test samples")
        
        # Keep backward compatibility: cpd_inst_info = train + test combined
        if self.test_cpd_inst_info is not None:
            self.cpd_inst_info = pd.concat([self.train_cpd_inst_info, self.test_cpd_inst_info])
        else:
            self.cpd_inst_info = self.train_cpd_inst_info
        
        # Load training sample IDs
        self.train_sample_id_list = self._load_train_sample_ids(train_sample_id_path)
        self.train_xpr_inst_info = self.xpr_inst_info  # No train/test split for XPR
        self.train_sh_inst_info = self.sh_inst_info  # No train/test split for shRNA
        
        # Build gene-to-sample mapping for knockdown data
        self.gene_to_xpr_sample_id = self._build_gene_sample_mapping(self.train_xpr_inst_info)
        self.gene_to_sh_sample_id = self._build_gene_sample_mapping(self.train_sh_inst_info)
        
        # Build fingerprint cache for compound similarity
        self.morgan_fingerprint_cache = self._build_fingerprint_cache()
        
        # Load compound and target mappings
        self.smiles_to_compound_name = (
            self.cpd_inst_info.set_index('smiles')['cmap_name'].to_dict()
        )
        self.smiles_to_target_genes = self._load_drug_target_mapping()
        
        # Load biological networks
        self.gene_regulatory_network = self._load_gene_regulatory_network(
            gene_regulatory_network
        )
        self.progeny_network = self._load_progeny_network()
        self.hallmark_network = self._load_hallmark_network()
        
        print("=" * 60)
        print("LINCSToolkit initialization complete!")
        print(f"  - Train samples: {len(self.train_sample_id_list)}")
        if self.test_cpd_inst_info is not None:
            print(f"  - Test samples: {len(self.test_cpd_inst_info)}")
        print(f"  - Fingerprints cached: {len(self.morgan_fingerprint_cache)}")
        print("=" * 60)

    # =========================================================================
    # Data Loading Methods
    # =========================================================================

    def _load_gene_info(self) -> Optional[pd.DataFrame]:
        """Load gene annotation data.
        
        Returns:
            DataFrame with gene info indexed by gene_id, or None if not found.
        """
        path = os.path.join(self.base_dir, self.gctx_dir, 'geneinfo_beta.txt')
        
        if not os.path.exists(path):
            print(f"  WARNING: Gene info not found at {path}")
            return None
        
        print(f"  Loading gene info from: {path}")
        df = pd.read_csv(
            path, sep='\t', engine='python',
            usecols=['gene_id', 'gene_symbol', 'gene_title', 'feature_space']
        )
        df['gene_id'] = df['gene_id'].astype(str)
        return df.set_index('gene_id')

    def _load_instance_info(self, split: str = 'train') -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """Load compound and knockdown instance metadata.
        
        Args:
            split: Data split to load ('train' or 'test').
        
        Returns:
            Tuple of (cpd_inst_df, xpr_inst_df, sh_inst_df) DataFrames indexed by sample_id.
        """
        print(f"  Loading {split} instance metadata for cell line: {self.cell_id}")
        
        cell_lower = self.cell_id.lower()
        cpd_path = os.path.join(
            self.base_dir, self.gctx_dir, 'processed', f'{cell_lower}_cp_instinfo_{split}.txt'
        )
        xpr_path = os.path.join(
            self.base_dir, self.gctx_dir, 'processed', f'{cell_lower}_xpr_instinfo.txt'
        )
        sh_path = os.path.join(
            self.base_dir, self.gctx_dir, 'processed', f'{cell_lower}_sh_instinfo.txt'
        )
        
        cpd_df = pd.read_csv(cpd_path, sep='\t', engine='python')
        cpd_df.set_index('sample_id', inplace=True)
        print(f"    Loaded {len(cpd_df)} compound samples from {cpd_path}")
        
        # XPR and shRNA are shared (no train/test split)
        xpr_df = None
        sh_df = None
        if split == 'train':
            if os.path.exists(xpr_path):
                xpr_df = pd.read_csv(xpr_path, sep='\t', engine='python')
                xpr_df.set_index('sample_id', inplace=True)
                print(f"    Loaded {len(xpr_df)} knockdown samples")
            
            if os.path.exists(sh_path):
                sh_df = pd.read_csv(sh_path, sep='\t', engine='python')
                sh_df.set_index('sample_id', inplace=True)
                print(f"    Loaded {len(sh_df)} shRNA samples")
        
        return cpd_df, xpr_df, sh_df

    def _load_train_sample_ids(self, path: str) -> List[str]:
        """Load training sample IDs from file.
        
        Args:
            path: Relative path to training sample ID file.
        
        Returns:
            List of sample IDs.
        
        Raises:
            FileNotFoundError: If file does not exist.
        """
        full_path = os.path.join(self.base_dir, path)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Train sample ID file not found at {full_path}")
        
        print(f"  Loading train sample IDs from: {full_path}")
        df = pd.read_csv(full_path, sep='\t')
        sample_ids = df['sample_id'].tolist()
        print(f"    Loaded {len(sample_ids)} train sample IDs")
        return sample_ids

    def _build_gene_sample_mapping(self, inst_df: pd.DataFrame) -> Dict[str, List[str]]:
        """Build mapping from gene name to knockdown sample IDs.
        
        Returns:
            Dictionary mapping gene names to list of sample IDs.
        """
        mapping = defaultdict(list)
        for cmap_name, sample_id in zip(
            inst_df['cmap_name'],
            inst_df.index
        ):
            mapping[cmap_name].append(sample_id)
        return mapping

    def _build_fingerprint_cache(self) -> Dict[str, Any]:
        """Build Morgan fingerprint cache for training compounds.
        
        Returns:
            Dictionary mapping SMILES to fingerprint objects.
        """
        print("  Building Morgan fingerprint cache for training compounds...")
        cache = {}
        
        for smiles in self.train_cpd_inst_info['smiles'].unique():
            try:
                mol = Chem.MolFromSmiles(smiles)
                if mol:
                    cache[smiles] = AllChem.GetMorganFingerprintAsBitVect(
                        mol, radius=2, nBits=2048
                    )
            except Exception:
                pass  # Skip invalid SMILES
        
        print(f"    Cached {len(cache)} fingerprints")
        return cache

    def _load_drug_target_mapping(self) -> Dict[str, List[str]]:
        """Load drug-target mapping from JSON file.
        
        Returns:
            Dictionary mapping SMILES to list of target genes.
        
        Raises:
            ValueError: If file does not exist.
        """
        path = os.path.join(self.base_dir, self.drug_target_path)
        
        if not os.path.exists(path):
            raise ValueError(f"Drug target file not found at {path}")
        
        with open(path, 'r') as f:
            return json.load(f)

    def _load_gene_regulatory_network(self, network_name: str) -> pd.DataFrame:
        """Load gene regulatory network data.
        
        Args:
            network_name: Network type ('collectri' or 'dorothea').
        
        Returns:
            DataFrame with network edges.
        """
        print(f"  Loading gene regulatory network: {network_name}...")
        cache_path = os.path.join(self.base_dir, self.kg_dir, f'{network_name}_grn.csv')
        
        if os.path.exists(cache_path):
            return pd.read_csv(cache_path)
        
        # Download and cache network
        if network_name == 'collectri':
            grn = dc.op.collectri(organism="human")
        elif network_name == 'dorothea':
            grn = dc.op.dorothea(organism="human")
        else:
            raise ValueError(f"Unknown network: {network_name}")
        
        grn.to_csv(cache_path, index=False)
        return grn

    def _load_progeny_network(self) -> pd.DataFrame:
        """Load PROGENy pathway network.
        
        Returns:
            DataFrame with pathway-gene associations.
        """
        print("  Loading PROGENy network...")
        cache_path = os.path.join(self.base_dir, self.kg_dir, 'progeny_network.csv')
        
        if os.path.exists(cache_path):
            return pd.read_csv(cache_path)
        
        progeny = dc.op.progeny(organism="human")
        progeny.to_csv(cache_path, index=False)
        return progeny

    def _load_hallmark_network(self) -> pd.DataFrame:
        """Load MSigDB Hallmark gene sets.
        
        Returns:
            DataFrame with hallmark-gene associations.
        """
        print("  Loading Hallmark network...")
        cache_path = os.path.join(self.base_dir, self.kg_dir, 'hallmark_network.csv')
        
        if os.path.exists(cache_path):
            return pd.read_csv(cache_path)
        
        hallmark = dc.op.hallmark(organism="human")
        hallmark.to_csv(cache_path, index=False)
        return hallmark

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _get_expression_vector(
        self, sample_id: str, perturbation_type: str
    ) -> pd.DataFrame:
        """Load gene expression vector for a sample.
        
        Args:
            sample_id: Sample identifier.
            perturbation_type: Perturbation type ('trt_cp', 'trt_xpr', 'trt_sh').
        
        Returns:
            DataFrame with expression values (1 row, genes as columns).
        
        Raises:
            ValueError: If perturbation type is not configured.
        """
        if perturbation_type not in self.gctx_files:
            raise ValueError(
                f"GCTX file not configured for perturbation type '{perturbation_type}'"
            )
        
        gctx_path = self.gctx_files[perturbation_type]
        return parse(gctx_path, cid=[sample_id]).data_df.T

    def _apply_gene_mask(self, data_df: pd.DataFrame) -> pd.DataFrame:
        """Filter genes based on feature space.
        
        Args:
            data_df: DataFrame with genes as columns.
        
        Returns:
            Filtered DataFrame containing only selected genes.
        
        Raises:
            ValueError: If gene mask type is invalid or gene_info not loaded.
        """
        if self.gene_info is None:
            raise ValueError("Gene info not loaded")
        
        # Select genes based on mask type
        if self.gene_mask_type == 'landmark':
            mask = self.gene_info['feature_space'] == 'landmark'
        elif self.gene_mask_type == 'best_inferred':
            mask = self.gene_info['feature_space'].isin(['landmark', 'best inferred'])
        elif self.gene_mask_type == 'inferred':
            mask = pd.Series(True, index=self.gene_info.index)
        else:
            raise ValueError(f"Unknown gene mask type: {self.gene_mask_type}")
        
        genes_to_keep = self.gene_info[mask].index
        existing_genes = [g for g in genes_to_keep if g in data_df.columns]
        return data_df[existing_genes]

    def _convert_gene_ids_to_symbols(self, data_df: pd.DataFrame) -> pd.DataFrame:
        """Convert gene IDs to gene symbols in column names.
        
        Args:
            data_df: DataFrame with gene IDs as columns.
        
        Returns:
            DataFrame with gene symbols as columns.
        """
        id_to_symbol = self.gene_info['gene_symbol'].to_dict()
        new_columns = [id_to_symbol.get(str(col)) for col in data_df.columns]
        result = data_df.copy()
        result.columns = new_columns
        return result

    def _run_activity_model(
        self, data_df: pd.DataFrame, network: pd.DataFrame, model: str
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """Run decoupler activity inference model.
        
        Args:
            data_df: Expression data with gene symbols as columns.
            network: Network DataFrame with source-target associations.
            model: Model type ('ulm', 'gsea', 'mlm', 'viper', 'zscore').
        
        Returns:
            Tuple of (activities, p-values adjusted) DataFrames.
        
        Raises:
            ValueError: If model type is not supported.
        """
        model_functions = {
            'ulm': dc.mt.ulm,
            'gsea': dc.mt.gsea,
            'mlm': dc.mt.mlm,
            'viper': dc.mt.viper,
            'zscore': dc.mt.zscore,
        }
        
        if model not in model_functions:
            raise ValueError(f"Invalid model: {model}. Available: {list(model_functions)}")
        
        return model_functions[model](data=data_df, net=network)

    # =========================================================================
    # Search Methods
    # =========================================================================

    def find_similar_compounds_by_structure(
        self, sample_id: str, top_n: int = 20
    ) -> pd.DataFrame:
        """Find structurally similar compounds using Tanimoto similarity.
        
        Args:
            sample_id: Query compound sample ID.
            top_n: Number of top results to return.
        
        Returns:
            DataFrame with columns: compound_name, smiles, target_genes, tanimoto_similarity.
        
        Raises:
            ValueError: If SMILES not found or no similar compounds found.
        """
        print(f"--- Structure Similarity Search for sample_id: {sample_id} ---")
        
        query_smiles = self.cpd_inst_info.loc[sample_id]['smiles']
        if pd.isna(query_smiles):
            raise ValueError(f"Could not find SMILES for sample_id '{sample_id}'")
        
        # Get or compute query fingerprint
        query_fp = self.morgan_fingerprint_cache.get(query_smiles)
        if query_fp is None:
            mol = Chem.MolFromSmiles(query_smiles)
            if mol is None:
                raise ValueError(f"Invalid SMILES: '{query_smiles}'")
            query_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
        
        # Calculate similarity to all cached compounds
        results = []
        for target_smiles, target_fp in self.morgan_fingerprint_cache.items():
            if target_smiles == query_smiles:
                continue
            
            similarity = DataStructs.TanimotoSimilarity(query_fp, target_fp)
            if similarity == 1.0:
                continue  # Skip identical compounds
            
            compound_name = self.smiles_to_compound_name.get(target_smiles)
            target_genes = self.smiles_to_target_genes.get(target_smiles)
            
            if compound_name is not None:
                results.append({
                    'compound_name': compound_name,
                    'smiles': target_smiles,
                    'target_genes': target_genes,
                    'tanimoto_similarity': similarity,
                })
        
        if not results:
            raise ValueError("No similar compounds found.")
        
        # Format and filter results
        df = pd.DataFrame(results)
        df = df.sort_values('tanimoto_similarity', ascending=False)
        df = df[df['target_genes'].notna()]
        df = df.head(top_n).reset_index(drop=True)
        
        print(f"Found {len(df)} similar compounds")
        return df

    def find_similar_compounds_by_signature(
        self,
        sample_id: str,
        similarity_method: str = 'cosine',
        chunk_size: int = 1000,
        max_signatures: Optional[int] = None,
    ) -> pd.DataFrame:
        """Find compounds with similar gene expression signatures.
        
        Args:
            sample_id: Query compound sample ID.
            similarity_method: Similarity metric ('cosine' or 'pearson').
            chunk_size: Batch size for processing.
            max_signatures: Maximum number of signatures to compare.
        
        Returns:
            DataFrame with similarity scores and compound metadata.
        
        Raises:
            ValueError: If input vector not found or no similar signatures found.
        """
        print(f"--- Compound Signature Similarity Search for sample_id: {sample_id} ---")
        print(f"    Similarity method: {similarity_method}")
        
        # Load and process query vector
        query_vector = self._get_expression_vector(sample_id, 'trt_cp')
        query_vector = self._apply_gene_mask(query_vector)
        
        if query_vector.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        similarity_func = get_similarity_function(similarity_method)
        
        # Optionally sample from training set
        if max_signatures and max_signatures < len(self.train_cpd_inst_info):
            print(f"    Sampling {max_signatures} from {len(self.train_cpd_inst_info)} total")
            inst_df = self.train_cpd_inst_info.sample(n=max_signatures, random_state=42)
        else:
            inst_df = self.train_cpd_inst_info.copy()
        
        # Process in chunks
        all_results = []
        gctx_path = self.gctx_files['trt_cp']
        all_sample_ids = inst_df.index.tolist()
        num_chunks = int(np.ceil(len(all_sample_ids) / chunk_size))
        
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = (chunk_idx + 1) * chunk_size
            chunk_ids = all_sample_ids[start:end]
            
            if not chunk_ids:
                continue
            
            print(f"    Processing chunk {chunk_idx + 1}/{num_chunks} ({len(chunk_ids)} samples)")
            
            try:
                chunk_vectors = parse(gctx_path, cid=chunk_ids).data_df.T
            except Exception as e:
                print(f"    WARNING: Failed to load chunk: {e}")
                continue
            
            chunk_ids = chunk_vectors.index.tolist()
            chunk_vectors = self._apply_gene_mask(chunk_vectors)
            
            if chunk_vectors.empty:
                continue
            
            # Compute similarity on shared genes
            shared_genes = query_vector.columns.intersection(chunk_vectors.columns)
            if len(shared_genes) == 0:
                continue
            
            query_values = query_vector[shared_genes].values[0]
            chunk_values = chunk_vectors[shared_genes].values
            scores = similarity_func(query_values, chunk_values)
            
            # Collect results
            chunk_result = inst_df.loc[chunk_ids].copy()
            chunk_result['similarity'] = scores
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)
        
        if not all_results:
            raise ValueError("No similar signatures found")
        
        # Merge and finalize results
        results = pd.concat(all_results, ignore_index=True)
        
        # Remove query sample if present
        if sample_id in results['sample_id'].values:
            print(f"  WARNING: Removing query sample {sample_id} from results")
            results = results[results['sample_id'] != sample_id]
        
        results = results.sort_values('similarity', ascending=False)
        
        # Drop duplicate compounds (keep highest similarity per cmap_name)
        before_dedup = len(results)
        results = results.drop_duplicates(subset='cmap_name', keep='first')
        print(f"    Removed {before_dedup - len(results)} duplicate compounds (by cmap_name)")
        
        results['target_genes'] = results['smiles'].apply(
            lambda x: self.smiles_to_target_genes.get(x) if pd.notna(x) else None
        )
        results = results[results['target_genes'].notna()]
        
        print(f"Found {len(results)} similar compound signatures")
        return results.reset_index(drop=True)

    def find_similar_knockdown_signatures(
        self,
        sample_id: str,
        similarity_method: str = 'cosine',
        chunk_size: int = 1000,
        target_genes: Optional[List[str]] = None,
        max_signatures: Optional[int] = None,
    ) -> pd.DataFrame:
        """Find knockdown signatures similar to a compound signature.
        
        Args:
            sample_id: Query compound sample ID.
            similarity_method: Similarity metric ('cosine' or 'pearson').
            chunk_size: Batch size for processing.
            target_genes: Optional list of genes to restrict search to.
            max_signatures: Maximum number of signatures to compare.
        
        Returns:
            DataFrame with similarity scores and knockdown metadata.
        
        Raises:
            ValueError: If input vector not found or no similar signatures found.
        """
        print(f"--- Knockdown Signature Similarity Search for sample_id: {sample_id} ---")
        print(f"    Similarity method: {similarity_method}")
        
        # Load and process query vector
        query_vector = self._get_expression_vector(sample_id, 'trt_cp')
        query_vector = self._apply_gene_mask(query_vector)
        
        if query_vector.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        similarity_func = get_similarity_function(similarity_method)
        
        # Filter to target genes if specified
        if target_genes:
            target_sample_ids = []
            for gene in target_genes:
                gene_samples = self.gene_to_xpr_sample_id.get(gene, [])
                target_sample_ids.extend(gene_samples)
            
            target_sample_ids = sorted(set(target_sample_ids))
            
            if not target_sample_ids:
                raise ValueError(f"No knockdown samples found for genes: {target_genes}")
            
            inst_df = self.train_xpr_inst_info.loc[target_sample_ids].copy()
        else:
            inst_df = self.train_xpr_inst_info.copy()
        
        # Optionally sample
        if max_signatures and max_signatures < len(inst_df):
            print(f"    Sampling {max_signatures} from {len(inst_df)} total")
            inst_df = inst_df.sample(n=max_signatures, random_state=42)
        
        # Process in chunks
        all_results = []
        gctx_path = self.gctx_files['trt_xpr']
        all_sample_ids = inst_df.index.tolist()
        num_chunks = int(np.ceil(len(all_sample_ids) / chunk_size))
        
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = (chunk_idx + 1) * chunk_size
            chunk_ids = all_sample_ids[start:end]
            
            if not chunk_ids:
                continue
            
            print(f"    Processing chunk {chunk_idx + 1}/{num_chunks} ({len(chunk_ids)} samples)")
            
            try:
                chunk_vectors = parse(gctx_path, cid=chunk_ids).data_df.T
            except Exception as e:
                print(f"    WARNING: Failed to load chunk: {e}")
                continue
            
            chunk_ids = chunk_vectors.index.tolist()
            chunk_vectors = self._apply_gene_mask(chunk_vectors)
            
            if chunk_vectors.empty:
                continue
            
            # Compute similarity on shared genes
            shared_genes = query_vector.columns.intersection(chunk_vectors.columns)
            if len(shared_genes) == 0:
                continue
            
            query_values = query_vector[shared_genes].values[0]
            chunk_values = chunk_vectors[shared_genes].values
            scores = similarity_func(query_values, chunk_values)
            
            # Collect results
            chunk_result = inst_df.loc[chunk_ids].copy()
            chunk_result['similarity'] = scores
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)
        
        if not all_results:
            raise ValueError("No similar knockdown signatures found")
        
        # Merge and sort by absolute similarity (negative = opposite effect)
        results = pd.concat(all_results, ignore_index=True)
        results['absolute_similarity'] = np.abs(results['similarity'])
        results = results.sort_values('absolute_similarity', ascending=False)
        
        print(f"Found {len(results)} similar knockdown signatures")
        return results.reset_index(drop=True)


    def find_similar_shrna_signatures(
        self,
        sample_id: str,
        similarity_method: str = 'cosine',
        chunk_size: int = 1000,
        target_genes: Optional[List[str]] = None,
        max_signatures: Optional[int] = None,
    ) -> pd.DataFrame:
        """Find shRNA signatures similar to a compound signature.
        
        Args:
            sample_id: Query compound sample ID.
            similarity_method: Similarity metric ('cosine' or 'pearson').
            chunk_size: Batch size for processing.
            target_genes: Optional list of genes to restrict search to.
            max_signatures: Maximum number of signatures to compare.
        
        Returns:
            DataFrame with similarity scores and shRNA metadata.
        
        Raises:
            ValueError: If input vector not found or no similar signatures found.
        """
        print(f"--- shRNA Signature Similarity Search for sample_id: {sample_id} ---")
        print(f"    Similarity method: {similarity_method}")
        
        # Load and process query vector
        query_vector = self._get_expression_vector(sample_id, 'trt_cp')
        query_vector = self._apply_gene_mask(query_vector)
        
        if query_vector.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        similarity_func = get_similarity_function(similarity_method)
        
        # Filter to target genes if specified
        if target_genes:
            target_sample_ids = []
            for gene in target_genes:
                gene_samples = self.gene_to_sh_sample_id.get(gene, [])
                target_sample_ids.extend(gene_samples)
            
            target_sample_ids = sorted(set(target_sample_ids))
            
            if not target_sample_ids:
                raise ValueError(f"No shRNA samples found for genes: {target_genes}")
            
            inst_df = self.train_sh_inst_info.loc[target_sample_ids].copy()
        else:
            inst_df = self.train_sh_inst_info.copy()
        
        # Optionally sample
        if max_signatures and max_signatures < len(inst_df):
            print(f"    Sampling {max_signatures} from {len(inst_df)} total")
            inst_df = inst_df.sample(n=max_signatures, random_state=42)
        
        # Process in chunks
        all_results = []
        gctx_path = self.gctx_files['trt_sh']
        all_sample_ids = inst_df.index.tolist()
        num_chunks = int(np.ceil(len(all_sample_ids) / chunk_size))
        
        for chunk_idx in range(num_chunks):
            start = chunk_idx * chunk_size
            end = (chunk_idx + 1) * chunk_size
            chunk_ids = all_sample_ids[start:end]
            
            if not chunk_ids:
                continue
            
            print(f"    Processing chunk {chunk_idx + 1}/{num_chunks} ({len(chunk_ids)} samples)")
            
            try:
                chunk_vectors = parse(gctx_path, cid=chunk_ids).data_df.T
            except Exception as e:
                print(f"    WARNING: Failed to load chunk: {e}")
                continue
            
            chunk_ids = chunk_vectors.index.tolist()
            chunk_vectors = self._apply_gene_mask(chunk_vectors)
            
            if chunk_vectors.empty:
                continue
            
            # Compute similarity on shared genes
            shared_genes = query_vector.columns.intersection(chunk_vectors.columns)
            if len(shared_genes) == 0:
                continue
            
            query_values = query_vector[shared_genes].values[0]
            chunk_values = chunk_vectors[shared_genes].values
            scores = similarity_func(query_values, chunk_values)
            
            # Collect results
            chunk_result = inst_df.loc[chunk_ids].copy()
            chunk_result['similarity'] = scores
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)
        
        if not all_results:
            raise ValueError("No similar shRNA signatures found")
        
        # Merge and sort by absolute similarity (negative = opposite effect)
        results = pd.concat(all_results, ignore_index=True)
        results['absolute_similarity'] = np.abs(results['similarity'])
        results = results.sort_values('absolute_similarity', ascending=False)
        
        print(f"Found {len(results)} similar shRNA signatures")
        return results.reset_index(drop=True)

    # =========================================================================
    # Bioinformatics Analysis Methods
    # =========================================================================

    def predict_transcription_factor_activity(
        self, sample_id: str, model: str = 'ulm', topk: int = 10
    ) -> pd.DataFrame:
        """Predict transcription factor activities from gene expression.
        
        Args:
            sample_id: Sample identifier.
            model: Activity inference model ('ulm', 'gsea', 'mlm', 'viper', 'zscore').
            topk: Number of top TFs to return.
        
        Returns:
            DataFrame with predicted TF activities sorted by absolute activity.
        
        Raises:
            ValueError: If input vector not found or empty.
        """
        print(f"--- Transcription Factor Activity Prediction for sample_id: {sample_id} ---")
        print(f"    Model: {model}, Top-K: {topk}")
        
        # Load and process expression data
        expr = self._get_expression_vector(sample_id, 'trt_cp')
        expr = self._apply_gene_mask(expr)
        
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        # Convert gene IDs to symbols for network matching
        expr = self._convert_gene_ids_to_symbols(expr)
        
        # Run activity inference
        acts, padj = self._run_activity_model(expr, self.gene_regulatory_network, model)
        
        # Filter significant results (p < 0.05)
        significant_mask = (padj.T < 0.05).iloc[:, 0]
        acts = acts.loc[:, significant_mask]
        
        # Get top TFs by absolute activity
        top_tfs = acts.iloc[0].abs().nlargest(topk).index.tolist()
        acts.index = ['Predicted Transcription Factor Activities']
        
        result = acts.loc[:, top_tfs].T
        result = result.sort_values('Predicted Transcription Factor Activities', ascending=False)
        
        return result

    def predict_pathway_activity(
        self, sample_id: str, model: str = 'ulm'
    ) -> pd.DataFrame:
        """Predict pathway activities using PROGENy.
        
        Args:
            sample_id: Sample identifier.
            model: Activity inference model ('ulm', 'gsea', 'mlm', 'viper', 'zscore').
        
        Returns:
            DataFrame with predicted pathway activities sorted by activity.
        
        Raises:
            ValueError: If input vector not found or empty.
        """
        print(f"--- Pathway Activity Prediction for sample_id: {sample_id} ---")
        print(f"    Model: {model}")
        
        # Load and process expression data
        expr = self._get_expression_vector(sample_id, 'trt_cp')
        expr = self._apply_gene_mask(expr)
        
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        # Convert gene IDs to symbols
        expr = self._convert_gene_ids_to_symbols(expr)
        
        print(f"  Running pathway activity prediction with {model} model...")
        
        # Run activity inference
        acts, padj = self._run_activity_model(expr, self.progeny_network, model)
        
        # Filter significant results
        significant_mask = (padj.T < 0.05).iloc[:, 0]
        acts = acts.loc[:, significant_mask]
        
        acts.index = ['Predicted Pathway Activities']
        result = acts.T.sort_values('Predicted Pathway Activities', ascending=False)
        
        return result

    def predict_hallmark_activity(
        self, sample_id: str, model: str = 'ulm'
    ) -> pd.DataFrame:
        """Predict hallmark gene set activities.
        
        Args:
            sample_id: Sample identifier.
            model: Activity inference model ('ulm', 'gsea', 'mlm', 'viper', 'zscore').
        
        Returns:
            DataFrame with predicted hallmark activities sorted by activity.
        
        Raises:
            ValueError: If input vector not found or empty.
        """
        print(f"--- Hallmark Activity Prediction for sample_id: {sample_id} ---")
        print(f"    Model: {model}")
        
        # Load and process expression data
        expr = self._get_expression_vector(sample_id, 'trt_cp')
        expr = self._apply_gene_mask(expr)
        
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        # Convert gene IDs to symbols
        expr = self._convert_gene_ids_to_symbols(expr)
        
        print(f"  Running hallmark activity prediction with {model} model...")
        
        # Run activity inference
        acts, padj = self._run_activity_model(expr, self.hallmark_network, model)
        
        # Filter significant results
        significant_mask = (padj.T < 0.05).iloc[:, 0]
        acts = acts.loc[:, significant_mask]
        
        acts.index = ['Predicted Hallmark Activities']
        result = acts.T.sort_values('Predicted Hallmark Activities', ascending=False)
        
        return result

    def get_deg_genes(
        self, sample_id: str, top_k: int = 50
    ) -> pd.DataFrame:
        """Extract differentially expressed genes (top up/down regulated).
        
        Args:
            sample_id: Sample identifier.
            top_k: Number of top genes to return for each direction (up and down).
        
        Returns:
            DataFrame with columns: gene_symbol, expression_value, direction ('UP' or 'DOWN').
        
        Raises:
            ValueError: If input vector not found or empty.
        """
        print(f"--- DEG Extraction for sample_id: {sample_id} ---")
        print(f"    Top-K: {top_k} (each direction)")
        
        # Load and process expression data
        expr = self._get_expression_vector(sample_id, 'trt_cp')
        expr = self._apply_gene_mask(expr)
        
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        
        # Convert gene IDs to symbols
        expr = self._convert_gene_ids_to_symbols(expr)
        
        # Get expression values as Series
        expr_values = expr.iloc[0]
        
        # Remove NaN values
        expr_values = expr_values.dropna()
        
        # Sort by expression value
        sorted_expr = expr_values.sort_values(ascending=False)
        
        # Get top up-regulated genes
        up_genes = sorted_expr.head(top_k)
        up_df = pd.DataFrame({
            'gene_symbol': up_genes.index,
            'expression_value': up_genes.values,
            'direction': 'UP'
        })
        
        # Get top down-regulated genes
        down_genes = sorted_expr.tail(top_k)
        down_df = pd.DataFrame({
            'gene_symbol': down_genes.index,
            'expression_value': down_genes.values,
            'direction': 'DOWN'
        })
        
        # Combine results
        result = pd.concat([up_df, down_df], ignore_index=True)
        
        print(f"    Found {len(up_df)} up-regulated and {len(down_df)} down-regulated genes")
        
        return result


# =============================================================================
# Main (Testing)
# =============================================================================

if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description="Test script for LINCSToolkit")
    parser.add_argument(
        "--base_dir", type=str,
        default=os.path.dirname(os.path.abspath(__file__)),
        help="Base directory for data files"
    )
    parser.add_argument(
        "--cell_id", type=str, default="A549",
        help="Cell line ID"
    )
    args = parser.parse_args()
    
    print("\n" + "=" * 60)
    print("Testing LINCSToolkit")
    print("=" * 60 + "\n")
    
    # Initialize toolkit
    toolkit = LINCSToolkit(args.base_dir, cell_id=args.cell_id)
    
    print("\n--- Initialization Summary ---")
    print(f"Train samples loaded: {len(toolkit.train_sample_id_list)}")
    print(f"Fingerprints cached: {len(toolkit.morgan_fingerprint_cache)}")
    
    print("\n--- Available Similarity Methods ---")
    print(f"{list(SIMILARITY_FUNCTIONS.keys())}")

    # Test sample IDs
    sample_id = 'REP.A018_A549_24H_X3.A2_B32:H13'
    
    # Test structure similarity
    similar_by_structure = toolkit.find_similar_compounds_by_structure(sample_id)
    print("\n--- Similar Compounds by Structure ---")
    print(similar_by_structure)
    
    # Collect target genes from structure-similar compounds
    target_genes_from_structure = []
    for targets in similar_by_structure.head(50)['target_genes']:
        target_genes_from_structure.extend(targets)
    
    # Test knockdown similarity with structure-derived targets
    knockdown_results = toolkit.find_similar_knockdown_signatures(
        sample_id, target_genes=target_genes_from_structure
    )
    
    records = []
    for gene in target_genes_from_structure:
        row = knockdown_results[knockdown_results['cmap_name'] == gene]
        if len(row) > 0:
            records.append({
                'target_gene': gene,
                'similarity': row['similarity'].values[0],
                'sample_id': row['sample_id'].values[0],
            })
    
    df = pd.DataFrame(records).sort_values('similarity', ascending=False)
    print('\n--- Knockdown Signatures (structure-based targets) ---')
    print(df.head(25))
    print(df.tail(25))
    
    # Test signature similarity
    similar_by_signature = toolkit.find_similar_compounds_by_signature(sample_id)
    print('\n--- Similar Compounds by Signature ---')
    print(similar_by_signature.head(50))
    
    # Collect target genes from signature-similar compounds
    target_genes_from_signature = []
    for targets in similar_by_signature.head(50)['target_genes']:
        target_genes_from_signature.extend(targets)
    
    # Test knockdown similarity with signature-derived targets
    knockdown_results = toolkit.find_similar_knockdown_signatures(
        sample_id, target_genes=target_genes_from_signature
    )
    
    records = []
    for gene in target_genes_from_signature:
        row = knockdown_results[knockdown_results['cmap_name'] == gene]
        if len(row) > 0:
            records.append({
                'target_gene': gene,
                'similarity': row['similarity'].values[0],
                'sample_id': row['sample_id'].values[0],
            })
    
    df = pd.DataFrame(records).sort_values('similarity', ascending=False)
    print('\n--- Knockdown Signatures (signature-based targets) ---')
    print(df.head(25))
    print(df.tail(25))
    
    # Test full knockdown search
    all_knockdown = toolkit.find_similar_knockdown_signatures(sample_id, max_signatures=1000)
    print('\n--- All Knockdown Signatures ---')
    print(all_knockdown.head(25))
    print(all_knockdown.tail(25))
    all_knockdown.to_csv('./cache/temp_similar_knockdown_signatures.csv', index=False)
    
    # Test activity predictions
    print("\n--- Transcription Factor Activity Prediction ---")
    tf_activity = toolkit.predict_transcription_factor_activity(sample_id, model='ulm')
    print(tf_activity)
    
    print("\n--- Pathway Activity Prediction ---")
    pathway_activity = toolkit.predict_pathway_activity(sample_id, model='ulm')
    print(pathway_activity)
    
    print("\n--- Hallmark Activity Prediction ---")
    hallmark_activity = toolkit.predict_hallmark_activity(sample_id, model='ulm')
    print(hallmark_activity)
    
    print("\n--- Test Complete ---")