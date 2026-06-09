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
from pathlib import Path
from typing import Tuple, Dict, Optional, List, Any, Callable, Set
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
        train_sample_id_path: Optional[str] = 'data/clue.io/processed/a549_search_sample_id.txt',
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
            train_sample_id_path: Path to search-pool sample IDs file.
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
        self.symbol_to_gene_id = self._build_symbol_to_gene_id()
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

    def _build_symbol_to_gene_id(self) -> Dict[str, str]:
        """Build a case-insensitive gene symbol to LINCS gene ID map."""
        if self.gene_info is None:
            return {}
        return {
            str(symbol).upper(): str(gene_id)
            for gene_id, symbol in self.gene_info["gene_symbol"].items()
            if pd.notna(symbol)
        }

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

    def _load_train_sample_ids(self, path: Optional[str]) -> List[str]:
        """Load search-pool sample IDs from file.
        
        Args:
            path: Relative or absolute path to search-pool sample ID file. If
                omitted, use all loaded compound perturbation rows.
        
        Returns:
            List of sample IDs.
        
        Raises:
            FileNotFoundError: If file does not exist.
        """
        if not path:
            sample_ids = self.train_cpd_inst_info.index.astype(str).tolist()
            print(f"  Using all loaded compound samples as search pool: {len(sample_ids)}")
            return sample_ids

        full_path = path if os.path.isabs(path) else os.path.join(self.base_dir, path)
        
        if not os.path.exists(full_path):
            raise FileNotFoundError(f"Search pool sample ID file not found at {full_path}")
        
        print(f"  Loading search pool sample IDs from: {full_path}")
        df = pd.read_csv(full_path, sep='\t')
        sample_ids = df['sample_id'].tolist()
        print(f"    Loaded {len(sample_ids)} search pool sample IDs")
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

    def load_expression_file(
        self,
        path: str,
        query_id: str = "external_query",
        gene_column: Optional[str] = None,
        value_column: Optional[str] = None,
        expression_format: str = "auto",
        deseq_alpha: float = 0.05,
        deseq_lfc_threshold: float = 1.0,
        deseq_score_column: Optional[str] = None,
    ) -> pd.DataFrame:
        """Load an external expression signature into MoAgent's internal format.

        Supported formats:
        - long CSV/TSV: gene_symbol,z_score
        - GCT-like table: Name,Description,<sample column>
        - one-row wide matrix: GENE1,GENE2,...
        - DESeq2 result table: gene,log2FoldChange,stat,pvalue,padj

        Gene identifiers may be LINCS gene IDs or gene symbols. Values should be
        perturbation-level scores such as z-scores, log fold changes, or another
        signed differential-expression statistic. DESeq2 inputs are converted to
        a ranked statistic vector and keep fold-change/FDR metadata for DEG and
        GSEA-style connectivity search.
        """
        file_path = Path(path).expanduser()
        if not file_path.exists():
            raise FileNotFoundError(f"Expression file not found: {file_path}")

        with file_path.open() as handle:
            first_line = handle.readline()

        if first_line.startswith("#") or file_path.name.lower().endswith((".gct", ".gct.txt")):
            skiprows = 2 if first_line.startswith("#") else 0
            df = pd.read_csv(file_path, sep="\t", skiprows=skiprows)
        else:
            df = pd.read_csv(file_path, sep=None, engine="python")

        df.columns = [str(col).strip() for col in df.columns]
        normalized_format = self._detect_expression_format(df, expression_format)

        deseq_table = None
        score_column_used = value_column
        if normalized_format == "deseq":
            expression, deseq_table, score_column_used = self._parse_deseq_table(
                df,
                gene_column=gene_column,
                score_column=deseq_score_column or value_column,
                alpha=deseq_alpha,
                lfc_threshold=deseq_lfc_threshold,
            )
        else:
            expression = self._parse_expression_table(
                df,
                gene_column=gene_column,
                value_column=value_column,
            )

        expression = expression.dropna()
        if expression.empty:
            raise ValueError(f"No numeric expression values found in {file_path}")

        normalized = self._expression_series_to_gene_ids(expression)
        if normalized.empty:
            raise ValueError(
                "No genes from the expression file could be mapped to geneinfo_beta.txt"
            )

        result = pd.DataFrame([normalized], index=[query_id])
        result.index.name = "sample_id"
        result.attrs["expression_format"] = normalized_format
        result.attrs["expression_source_file"] = str(file_path)
        result.attrs["expression_score_column"] = (
            "log2FoldChange" if normalized_format == "deseq" else score_column_used
        )
        if deseq_table is not None:
            result.attrs["deseq_table"] = deseq_table
            result.attrs["deseq_alpha"] = float(deseq_alpha)
            result.attrs["deseq_lfc_threshold"] = float(deseq_lfc_threshold)
            result.attrs["deseq_rank_score_column"] = score_column_used
        print(
            f"  Loaded external expression signature with {result.shape[1]} mapped genes "
            f"from {file_path} (format={normalized_format})"
        )
        return result

    def _detect_expression_format(self, df: pd.DataFrame, requested: str) -> str:
        """Resolve an expression input format request."""
        fmt = (requested or "auto").strip().lower()
        if fmt not in {"auto", "zscore", "deseq"}:
            raise ValueError("expression_format must be one of: auto, zscore, deseq")
        if fmt != "auto":
            return fmt

        normalized_columns = {str(col).strip().lower() for col in df.columns}
        has_lfc = bool({"log2foldchange", "log2fc", "avg_log2fc", "avg_logfc"} & normalized_columns)
        has_deseq_stat = bool({"stat", "statistic", "wald_stat", "pvalue", "padj"} & normalized_columns)
        if has_lfc and has_deseq_stat:
            return "deseq"
        return "zscore"

    def _find_column(self, df: pd.DataFrame, candidates: List[str]) -> Optional[str]:
        """Find a column using exact or case-insensitive candidate names."""
        lower_to_original = {str(col).strip().lower(): col for col in df.columns}
        for candidate in candidates:
            if not candidate:
                continue
            if candidate in df.columns:
                return candidate
            normalized = str(candidate).strip().lower()
            if normalized in lower_to_original:
                return lower_to_original[normalized]
        return None

    def _infer_gene_column(
        self, df: pd.DataFrame, gene_column: Optional[str] = None
    ) -> Optional[str]:
        """Infer the gene identifier column for long expression tables."""
        candidates = [
            gene_column,
            "gene_symbol",
            "gene symbol",
            "gene_name",
            "gene names",
            "external_gene_name",
            "gene",
            "Gene",
            "symbol",
            "Symbol",
            "genes",
            "gene_id",
            "geneid",
            "GeneID",
            "entrez_id",
            "entrez gene id",
            "ENTREZID",
            "id",
            "ID",
            "Name",
            "NAME",
            "Unnamed: 0",
        ]
        gene_col = self._find_column(df, [col for col in candidates if col])
        if gene_col:
            return gene_col

        if df.shape[1] >= 2:
            first_col = df.columns[0]
            numeric_fraction = pd.to_numeric(df[first_col], errors="coerce").notna().mean()
            if numeric_fraction < 0.5:
                return first_col
        return None

    def _parse_deseq_table(
        self,
        df: pd.DataFrame,
        gene_column: Optional[str] = None,
        score_column: Optional[str] = None,
        alpha: float = 0.05,
        lfc_threshold: float = 1.0,
    ) -> Tuple[pd.Series, pd.DataFrame, str]:
        """Parse a DESeq2-style result table.

        The returned expression vector uses log2FoldChange for downstream
        activity models such as TF/pathway inference. The DESeq table attrs keep
        a separate rank_score for DEG-set and GSEA connectivity ranking.
        """
        if df.empty:
            raise ValueError("Expression file is empty")

        gene_col = self._infer_gene_column(df, gene_column)
        if not gene_col:
            raise ValueError(
                "Could not infer the gene column in the DESeq table. "
                "Pass --expression-gene-column."
            )

        lfc_col = self._find_column(
            df,
            ["log2FoldChange", "log2fc", "logFC", "avg_log2FC", "avg_logFC"],
        )
        if not lfc_col:
            raise ValueError(
                "DESeq input requires a log2FoldChange/log2FC column for DEG direction."
            )

        stat_col = self._find_column(df, ["stat", "statistic", "wald_stat", "score"])
        pvalue_col = self._find_column(df, ["pvalue", "p_value", "p.val", "P.Value"])
        padj_col = self._find_column(
            df,
            ["padj", "p_adj", "adj_pval", "adj.P.Val", "qvalue", "FDR"],
        )

        lfc = pd.to_numeric(df[lfc_col], errors="coerce")
        pvalue = pd.to_numeric(df[pvalue_col], errors="coerce") if pvalue_col else None
        padj = pd.to_numeric(df[padj_col], errors="coerce") if padj_col else None

        score_column_used = None
        if score_column:
            resolved_score_column = self._find_column(df, [score_column])
            if resolved_score_column is None:
                raise ValueError(f"DESeq score column not found: {score_column}")
            score = pd.to_numeric(df[resolved_score_column], errors="coerce")
            score_column_used = resolved_score_column
        else:
            score = lfc
            score_column_used = lfc_col

        genes = df[gene_col].astype(str).str.strip()
        table = pd.DataFrame({
            "gene": genes,
            "log2FoldChange": lfc,
            "rank_score": pd.to_numeric(score, errors="coerce"),
        })
        if stat_col:
            table["stat"] = pd.to_numeric(df[stat_col], errors="coerce")
        if pvalue_col:
            table["pvalue"] = pvalue
        if padj_col:
            table["padj"] = padj

        significance_values = table["padj"] if "padj" in table.columns else table.get("pvalue")
        if significance_values is not None:
            sig_mask = significance_values <= float(alpha)
        else:
            sig_mask = pd.Series(True, index=table.index)
        up_mask = table["log2FoldChange"] >= float(lfc_threshold)
        down_mask = table["log2FoldChange"] <= -float(lfc_threshold)
        table["is_significant"] = sig_mask & (up_mask | down_mask)
        table["direction"] = np.select(
            [table["is_significant"] & up_mask, table["is_significant"] & down_mask],
            ["UP", "DOWN"],
            default="NS",
        )

        table["rank_score"] = table["rank_score"].fillna(table["log2FoldChange"])
        table = table[(table["gene"] != "") & table["log2FoldChange"].notna()].copy()
        expression = pd.Series(table["log2FoldChange"].values, index=table["gene"].values)
        return expression, table.reset_index(drop=True), str(score_column_used)

    def _parse_expression_table(
        self,
        df: pd.DataFrame,
        gene_column: Optional[str] = None,
        value_column: Optional[str] = None,
    ) -> pd.Series:
        """Parse common long, GCT-like, and one-row-wide expression tables."""
        if df.empty:
            raise ValueError("Expression file is empty")

        gene_candidates = [
            gene_column,
            "gene_symbol",
            "gene symbol",
            "gene_name",
            "gene names",
            "external_gene_name",
            "gene",
            "Gene",
            "symbol",
            "Symbol",
            "genes",
            "gene_id",
            "geneid",
            "GeneID",
            "entrez_id",
            "entrez gene id",
            "ENTREZID",
            "id",
            "ID",
            "Name",
            "NAME",
        ]
        value_candidates = [
            value_column,
            "z_score",
            "zscore",
            "z",
            "score",
            "value",
            "expression",
            "expr",
            "logfc",
            "log2fc",
            "log2FoldChange",
            "avg_log2FC",
            "avg_logFC",
            "stat",
            "statistic",
            "t_stat",
            "t",
        ]
        gene_candidates = [col for col in gene_candidates if col]
        value_candidates = [col for col in value_candidates if col]

        gene_col = next((col for col in gene_candidates if col in df.columns), None)
        value_col = next((col for col in value_candidates if col in df.columns), None)

        if gene_col and value_column and value_column in df.columns:
            value_col = value_column

        if len(df) == 1 and not (gene_col and value_col):
            metadata_cols = {
                "sample_id",
                "pert_id",
                "cmap_name",
                "compound",
                "drug",
                "smiles",
                "cell",
                "cell_id",
                "id",
            }
            row = df.iloc[0]
            values = {}
            for col, value in row.items():
                if str(col).strip().lower() in metadata_cols:
                    continue
                numeric_value = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
                if pd.notna(numeric_value):
                    values[str(col).strip()] = numeric_value
            return pd.Series(values)

        if gene_col and not value_col:
            ignored = {gene_col, "Description", "description", "desc"}
            numeric_cols = [
                col for col in df.columns
                if col not in ignored and pd.to_numeric(df[col], errors="coerce").notna().any()
            ]
            if value_column and value_column not in df.columns:
                raise ValueError(f"Expression value column not found: {value_column}")
            if len(numeric_cols) == 1:
                value_col = numeric_cols[0]
            elif len(numeric_cols) > 1:
                raise ValueError(
                    "Expression file has multiple numeric sample/value columns. "
                    "Pass --expression-value-column to choose one."
                )

        if gene_col and value_col:
            values = pd.to_numeric(df[value_col], errors="coerce")
            genes = df[gene_col].astype(str).str.strip()
            return pd.Series(values.values, index=genes.values)

        if df.shape[1] == 2:
            genes = df.iloc[:, 0].astype(str).str.strip()
            values = pd.to_numeric(df.iloc[:, 1], errors="coerce")
            return pd.Series(values.values, index=genes.values)

        raise ValueError(
            "Could not infer expression format. Use a long table with gene_symbol "
            "and z_score columns, a GCT-like Name/sample table, or a one-row wide matrix."
        )

    def _expression_series_to_gene_ids(self, expression: pd.Series) -> pd.Series:
        """Map gene symbols or LINCS gene IDs to LINCS gene IDs."""
        values: Dict[str, List[float]] = defaultdict(list)
        for raw_gene, raw_value in expression.items():
            gene = str(raw_gene).strip()
            if not gene:
                continue
            value = pd.to_numeric(pd.Series([raw_value]), errors="coerce").iloc[0]
            if pd.isna(value):
                continue
            gene_id = self._identifier_to_gene_id(gene)
            if gene_id:
                values[str(gene_id)].append(float(value))

        averaged = {
            gene_id: float(np.mean(gene_values))
            for gene_id, gene_values in values.items()
        }
        return pd.Series(averaged, dtype=float)

    def _identifier_to_gene_id(self, raw_gene: Any) -> Optional[str]:
        """Map a raw gene symbol or LINCS gene ID to a LINCS gene ID."""
        if self.gene_info is None:
            return None

        gene = str(raw_gene).strip()
        if not gene or gene.lower() == "nan":
            return None
        if gene in self.gene_info.index:
            return gene

        numeric_gene = pd.to_numeric(pd.Series([gene]), errors="coerce").iloc[0]
        if pd.notna(numeric_gene) and float(numeric_gene).is_integer():
            numeric_gene_id = str(int(numeric_gene))
            if numeric_gene_id in self.gene_info.index:
                return numeric_gene_id

        return self.symbol_to_gene_id.get(gene.upper())

    def _identifier_to_gene_symbol(self, raw_gene: Any) -> str:
        """Map a raw gene identifier to a display gene symbol when possible."""
        gene_id = self._identifier_to_gene_id(raw_gene)
        if gene_id and gene_id in self.gene_info.index:
            symbol = self.gene_info.loc[gene_id, "gene_symbol"]
            if pd.notna(symbol):
                return str(symbol)
        return str(raw_gene).strip()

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

    def find_similar_compounds_by_structure_smiles(
        self, smiles: str, top_n: int = 20
    ) -> pd.DataFrame:
        """Find structurally similar compounds for an external SMILES query."""
        print("--- Structure Similarity Search for external SMILES query ---")
        if not smiles:
            raise ValueError("SMILES is required for structure similarity")

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES: '{smiles}'")
        query_fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)

        results = []
        for target_smiles, target_fp in self.morgan_fingerprint_cache.items():
            similarity = DataStructs.TanimotoSimilarity(query_fp, target_fp)
            if target_smiles == smiles or similarity == 1.0:
                continue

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

    def find_similar_compounds_by_signature_vector(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        similarity_method: str = 'cosine',
        chunk_size: int = 1000,
        max_signatures: Optional[int] = None,
    ) -> pd.DataFrame:
        """Find compounds with signatures similar to an external expression vector."""
        print(f"--- Compound Signature Similarity Search for query: {query_name} ---")
        print(f"    Similarity method: {similarity_method}")

        query_vector = self._apply_gene_mask(query_vector)
        if query_vector.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )

        similarity_func = get_similarity_function(similarity_method)

        if max_signatures and max_signatures < len(self.train_cpd_inst_info):
            print(f"    Sampling {max_signatures} from {len(self.train_cpd_inst_info)} total")
            inst_df = self.train_cpd_inst_info.sample(n=max_signatures, random_state=42)
        else:
            inst_df = self.train_cpd_inst_info.copy()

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

            shared_genes = query_vector.columns.intersection(chunk_vectors.columns)
            if len(shared_genes) == 0:
                continue

            query_values = query_vector[shared_genes].values[0]
            chunk_values = chunk_vectors[shared_genes].values
            scores = similarity_func(query_values, chunk_values)

            chunk_result = inst_df.loc[chunk_ids].copy()
            chunk_result['similarity'] = scores
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)

        if not all_results:
            raise ValueError("No similar signatures found")

        results = pd.concat(all_results, ignore_index=True)
        results = results.sort_values('similarity', ascending=False)

        before_dedup = len(results)
        results = results.drop_duplicates(subset='cmap_name', keep='first')
        print(f"    Removed {before_dedup - len(results)} duplicate compounds (by cmap_name)")

        results['target_genes'] = results['smiles'].apply(
            lambda x: self.smiles_to_target_genes.get(x) if pd.notna(x) else None
        )
        results = results[results['target_genes'].notna()]

        print(f"Found {len(results)} similar compound signatures")
        return results.reset_index(drop=True)

    def _gene_ids_from_deseq_rows(self, rows: pd.DataFrame) -> Set[str]:
        """Map DESeq rows to LINCS gene IDs."""
        gene_ids = {
            gene_id
            for gene_id in (self._identifier_to_gene_id(gene) for gene in rows["gene"])
            if gene_id
        }
        return set(gene_ids)

    def _query_gene_sets_for_gsea(
        self,
        query_vector: pd.DataFrame,
        top_k: int = 100,
    ) -> Tuple[Set[str], Set[str], str]:
        """Build up/down query gene sets for LINCS connectivity scoring."""
        attrs = getattr(query_vector, "attrs", {})
        if attrs.get("expression_format") == "deseq" and attrs.get("deseq_table") is not None:
            deseq_table = attrs["deseq_table"].copy()
            alpha = float(attrs.get("deseq_alpha", 0.05))
            lfc_threshold = float(attrs.get("deseq_lfc_threshold", 1.0))

            p_col = "padj" if "padj" in deseq_table.columns else None
            if p_col is None and "pvalue" in deseq_table.columns:
                p_col = "pvalue"
            if p_col:
                sig_mask = deseq_table[p_col] <= alpha
            else:
                sig_mask = pd.Series(True, index=deseq_table.index)

            up_rows = deseq_table[
                sig_mask & (deseq_table["log2FoldChange"] >= lfc_threshold)
            ].sort_values("rank_score", ascending=False)
            down_rows = deseq_table[
                sig_mask & (deseq_table["log2FoldChange"] <= -lfc_threshold)
            ].sort_values("rank_score", ascending=True)

            source = "deseq_deg"
            if up_rows.empty and down_rows.empty:
                ranked = deseq_table.dropna(subset=["rank_score"]).sort_values(
                    "rank_score", ascending=False
                )
                fallback_k = min(top_k, max(1, len(ranked) // 2))
                up_rows = ranked.head(fallback_k)
                down_rows = ranked.tail(fallback_k)
                source = "deseq_rank_fallback"
            else:
                up_rows = up_rows.head(top_k)
                down_rows = down_rows.head(top_k)

            return (
                self._gene_ids_from_deseq_rows(up_rows),
                self._gene_ids_from_deseq_rows(down_rows),
                source,
            )

        expr = self._apply_gene_mask(query_vector)
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )
        ranked = expr.iloc[0].dropna().sort_values(ascending=False)
        ranked_top_k = min(top_k, max(1, len(ranked) // 2))
        return (
            set(str(gene_id) for gene_id in ranked.head(ranked_top_k).index),
            set(str(gene_id) for gene_id in ranked.tail(ranked_top_k).index),
            "ranked_vector",
        )

    @staticmethod
    def _enrichment_score(ranked_gene_ids: np.ndarray, gene_set: Set[str]) -> float:
        """Compute a signed unweighted GSEA enrichment score."""
        if not gene_set or len(ranked_gene_ids) == 0:
            return 0.0

        hits = np.fromiter(
            (str(gene_id) in gene_set for gene_id in ranked_gene_ids),
            dtype=bool,
            count=len(ranked_gene_ids),
        )
        n_hits = int(hits.sum())
        n_miss = len(hits) - n_hits
        if n_hits == 0 or n_miss == 0:
            return 0.0

        running = np.cumsum(np.where(hits, 1.0 / n_hits, -1.0 / n_miss))
        max_es = float(running.max())
        min_es = float(running.min())
        return max_es if abs(max_es) >= abs(min_es) else min_es

    def _gsea_signature_score(
        self,
        signature_values: pd.Series,
        up_gene_ids: Set[str],
        down_gene_ids: Set[str],
    ) -> Dict[str, float]:
        """Score a LINCS signature against query up/down gene sets."""
        signature_values = signature_values.dropna()
        if signature_values.empty:
            return {
                "connectivity_score": 0.0,
                "gsea_es_up": 0.0,
                "gsea_es_down": 0.0,
            }

        order = np.argsort(-signature_values.to_numpy(dtype=float))
        ranked_gene_ids = signature_values.index.astype(str).to_numpy()[order]
        es_up = self._enrichment_score(ranked_gene_ids, up_gene_ids)
        es_down = self._enrichment_score(ranked_gene_ids, down_gene_ids)
        if up_gene_ids and down_gene_ids:
            connectivity = (es_up - es_down) / 2.0
        elif up_gene_ids:
            connectivity = es_up
        else:
            connectivity = -es_down
        return {
            "connectivity_score": float(connectivity),
            "gsea_es_up": float(es_up),
            "gsea_es_down": float(es_down),
        }

    def find_similar_compounds_by_signature_gsea(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        direction: str = "same",
        chunk_size: int = 1000,
        max_signatures: Optional[int] = None,
        top_k: int = 100,
    ) -> pd.DataFrame:
        """Find compounds using ranked up/down gene-set connectivity.

        This is intended for external DEG-style inputs, especially DESeq2 result
        tables, where raw values are not directly comparable to LINCS Level 4
        z-scores. The score is positive when LINCS signatures place query-up
        genes near the positive end and query-down genes near the negative end.
        """
        direction = (direction or "same").strip().lower()
        if direction not in {"same", "reverse", "both"}:
            raise ValueError("GSEA direction must be one of: same, reverse, both")

        print(f"--- Compound Signature GSEA Connectivity Search for query: {query_name} ---")
        print(f"    Direction: {direction}")

        up_gene_ids, down_gene_ids, gene_set_source = self._query_gene_sets_for_gsea(
            query_vector, top_k=top_k
        )
        if not up_gene_ids and not down_gene_ids:
            raise ValueError("No query up/down gene sets could be mapped to LINCS gene IDs")

        print(
            f"    Query gene sets: {len(up_gene_ids)} UP / {len(down_gene_ids)} DOWN "
            f"({gene_set_source})"
        )

        if max_signatures and max_signatures < len(self.train_cpd_inst_info):
            print(f"    Sampling {max_signatures} from {len(self.train_cpd_inst_info)} total")
            inst_df = self.train_cpd_inst_info.sample(n=max_signatures, random_state=42)
        else:
            inst_df = self.train_cpd_inst_info.copy()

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

            records = []
            for sample_id, signature in chunk_vectors.iterrows():
                score_info = self._gsea_signature_score(signature, up_gene_ids, down_gene_ids)
                connectivity = score_info["connectivity_score"]
                if direction == "reverse":
                    similarity = -connectivity
                elif direction == "both":
                    similarity = abs(connectivity)
                else:
                    similarity = connectivity
                records.append({
                    "sample_id": sample_id,
                    "similarity": float(similarity),
                    **score_info,
                })

            if not records:
                continue
            score_df = pd.DataFrame(records).set_index("sample_id")
            chunk_result = inst_df.loc[score_df.index].copy()
            for col in score_df.columns:
                chunk_result[col] = score_df[col].values
            chunk_result["expression_similarity_method"] = "gsea"
            chunk_result["query_gene_set_source"] = gene_set_source
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)

        if not all_results:
            raise ValueError("No similar signatures found")

        results = pd.concat(all_results, ignore_index=True)
        results = results.sort_values('similarity', ascending=False)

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

    def find_similar_knockdown_signatures_by_vector(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        similarity_method: str = 'cosine',
        chunk_size: int = 1000,
        target_genes: Optional[List[str]] = None,
        max_signatures: Optional[int] = None,
    ) -> pd.DataFrame:
        """Find knockdown signatures similar to an external expression vector."""
        print(f"--- Knockdown Signature Similarity Search for query: {query_name} ---")
        print(f"    Similarity method: {similarity_method}")

        query_vector = self._apply_gene_mask(query_vector)
        if query_vector.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )

        similarity_func = get_similarity_function(similarity_method)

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

        if max_signatures and max_signatures < len(inst_df):
            print(f"    Sampling {max_signatures} from {len(inst_df)} total")
            inst_df = inst_df.sample(n=max_signatures, random_state=42)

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

            shared_genes = query_vector.columns.intersection(chunk_vectors.columns)
            if len(shared_genes) == 0:
                continue

            query_values = query_vector[shared_genes].values[0]
            chunk_values = chunk_vectors[shared_genes].values
            scores = similarity_func(query_values, chunk_values)

            chunk_result = inst_df.loc[chunk_ids].copy()
            chunk_result['similarity'] = scores
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)

        if not all_results:
            raise ValueError("No similar knockdown signatures found")

        results = pd.concat(all_results, ignore_index=True)
        results['absolute_similarity'] = np.abs(results['similarity'])
        results = results.sort_values('absolute_similarity', ascending=False)

        print(f"Found {len(results)} similar knockdown signatures")
        return results.reset_index(drop=True)

    def find_similar_knockdown_signatures_by_gsea(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        direction: str = "same",
        chunk_size: int = 1000,
        target_genes: Optional[List[str]] = None,
        max_signatures: Optional[int] = None,
        top_k: int = 100,
    ) -> pd.DataFrame:
        """Find XPR signatures using ranked up/down gene-set connectivity."""
        direction = (direction or "same").strip().lower()
        if direction not in {"same", "reverse", "both"}:
            raise ValueError("GSEA direction must be one of: same, reverse, both")

        print(f"--- Knockdown Signature GSEA Connectivity Search for query: {query_name} ---")
        print(f"    Direction: {direction}")

        up_gene_ids, down_gene_ids, gene_set_source = self._query_gene_sets_for_gsea(
            query_vector, top_k=top_k
        )
        if not up_gene_ids and not down_gene_ids:
            raise ValueError("No query up/down gene sets could be mapped to LINCS gene IDs")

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

        if max_signatures and max_signatures < len(inst_df):
            print(f"    Sampling {max_signatures} from {len(inst_df)} total")
            inst_df = inst_df.sample(n=max_signatures, random_state=42)

        print(
            f"    Query gene sets: {len(up_gene_ids)} UP / {len(down_gene_ids)} DOWN "
            f"({gene_set_source})"
        )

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

            records = []
            for sample_id, signature in chunk_vectors.iterrows():
                score_info = self._gsea_signature_score(signature, up_gene_ids, down_gene_ids)
                connectivity = score_info["connectivity_score"]
                if direction == "reverse":
                    similarity = -connectivity
                elif direction == "both":
                    similarity = abs(connectivity)
                else:
                    similarity = connectivity
                records.append({
                    "sample_id": sample_id,
                    "similarity": float(similarity),
                    **score_info,
                })

            if not records:
                continue
            score_df = pd.DataFrame(records).set_index("sample_id")
            chunk_result = inst_df.loc[score_df.index].copy()
            for col in score_df.columns:
                chunk_result[col] = score_df[col].values
            chunk_result["expression_similarity_method"] = "gsea"
            chunk_result["query_gene_set_source"] = gene_set_source
            chunk_result = chunk_result.reset_index()
            all_results.append(chunk_result)

        if not all_results:
            raise ValueError("No similar knockdown signatures found")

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

    def predict_transcription_factor_activity_from_vector(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        model: str = 'ulm',
        topk: int = 10,
    ) -> pd.DataFrame:
        """Predict transcription factor activities from an external expression vector."""
        print(f"--- Transcription Factor Activity Prediction for query: {query_name} ---")
        print(f"    Model: {model}, Top-K: {topk}")

        expr = self._apply_gene_mask(query_vector)
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )

        expr = self._convert_gene_ids_to_symbols(expr)
        acts, padj = self._run_activity_model(expr, self.gene_regulatory_network, model)

        significant_mask = (padj.T < 0.05).iloc[:, 0]
        acts = acts.loc[:, significant_mask]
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

    def predict_pathway_activity_from_vector(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        model: str = 'ulm',
    ) -> pd.DataFrame:
        """Predict pathway activities from an external expression vector."""
        print(f"--- Pathway Activity Prediction for query: {query_name} ---")
        print(f"    Model: {model}")

        expr = self._apply_gene_mask(query_vector)
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )

        expr = self._convert_gene_ids_to_symbols(expr)
        print(f"  Running pathway activity prediction with {model} model...")

        acts, padj = self._run_activity_model(expr, self.progeny_network, model)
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

    def get_deg_genes_from_vector(
        self,
        query_vector: pd.DataFrame,
        query_name: str = "external_query",
        top_k: int = 50,
    ) -> pd.DataFrame:
        """Extract top up/down genes from an external expression vector."""
        print(f"--- DEG Extraction for query: {query_name} ---")
        print(f"    Top-K: {top_k} (each direction)")

        attrs = getattr(query_vector, "attrs", {})
        if attrs.get("expression_format") == "deseq" and attrs.get("deseq_table") is not None:
            deseq_table = attrs["deseq_table"].copy()
            alpha = float(attrs.get("deseq_alpha", 0.05))
            lfc_threshold = float(attrs.get("deseq_lfc_threshold", 1.0))

            p_col = "padj" if "padj" in deseq_table.columns else None
            if p_col is None and "pvalue" in deseq_table.columns:
                p_col = "pvalue"
            if p_col:
                sig_mask = deseq_table[p_col] <= alpha
            else:
                sig_mask = pd.Series(True, index=deseq_table.index)

            up_rows = deseq_table[
                sig_mask & (deseq_table["log2FoldChange"] >= lfc_threshold)
            ].sort_values("rank_score", ascending=False).head(top_k)
            down_rows = deseq_table[
                sig_mask & (deseq_table["log2FoldChange"] <= -lfc_threshold)
            ].sort_values("rank_score", ascending=True).head(top_k)

            if up_rows.empty and down_rows.empty:
                print(
                    "    No DESeq genes passed padj/log2FC thresholds; "
                    "falling back to ranked top/bottom genes."
                )
                ranked = deseq_table.dropna(subset=["rank_score"]).sort_values(
                    "rank_score", ascending=False
                )
                fallback_k = min(top_k, max(1, len(ranked) // 2))
                up_rows = ranked.head(fallback_k)
                down_rows = ranked.tail(fallback_k)

            def format_rows(rows: pd.DataFrame, direction: str) -> pd.DataFrame:
                formatted = rows.copy()
                formatted["gene_symbol"] = formatted["gene"].apply(
                    self._identifier_to_gene_symbol
                )
                formatted["expression_value"] = formatted["rank_score"]
                formatted["direction"] = direction
                output_cols = [
                    "gene_symbol",
                    "expression_value",
                    "direction",
                    "log2FoldChange",
                ]
                for optional_col in ["stat", "pvalue", "padj"]:
                    if optional_col in formatted.columns:
                        output_cols.append(optional_col)
                return formatted[output_cols]

            up_df = format_rows(up_rows, "UP")
            down_df = format_rows(down_rows, "DOWN")
            result = pd.concat([up_df, down_df], ignore_index=True)
            print(
                f"    Found {len(up_df)} up-regulated and {len(down_df)} "
                "down-regulated DESeq genes"
            )
            return result

        expr = self._apply_gene_mask(query_vector)
        if expr.empty:
            raise ValueError(
                f"Input vector empty after applying '{self.gene_mask_type}' gene mask"
            )

        expr = self._convert_gene_ids_to_symbols(expr)
        expr_values = expr.iloc[0].dropna()
        sorted_expr = expr_values.sort_values(ascending=False)

        up_genes = sorted_expr.head(top_k)
        up_df = pd.DataFrame({
            'gene_symbol': up_genes.index,
            'expression_value': up_genes.values,
            'direction': 'UP'
        })

        down_genes = sorted_expr.tail(top_k)
        down_df = pd.DataFrame({
            'gene_symbol': down_genes.index,
            'expression_value': down_genes.values,
            'direction': 'DOWN'
        })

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
