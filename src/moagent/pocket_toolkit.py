"""A toolkit for pocket identification and druggability analysis using PDB, UniProt data."""

import logging
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from Bio.PDB import PDBIO, PDBParser, Select
from joblib import Parallel, delayed
from rdkit import RDLogger
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

# Suppress Bio warnings
logging.getLogger("Bio").setLevel(logging.ERROR)
RDLogger.DisableLog("rdApp.*")
random.seed(42)


# ============================================================================
# Constants and Configuration
# ============================================================================

# Crystallization artifacts to filter out
CRYSTALLIZATION_ARTIFACTS = {
    "SO4",
    "GOL",
    "EDO",
    "PO4",
    "HOH",
    "TRS",
    "MES",
    "CIT",
    "ACT",
    "BME",
    "DMS",
    "PEG",
    "PGE",
    "PG4",
    "P6G",
    "ZN",
    "MG",
    "CA",
    "CL",
    "NA",
    "K",
    "MN",
    "FE",
    "CU",
    "CD",
    "IOD",
    "NAG",
    "1PE",
    "2PE",
}

# API endpoints
API_ENDPOINTS = {
    "uniprot": "https://rest.uniprot.org",
    "rcsb_graphql": "https://data.rcsb.org/graphql",
    "rcsb_download": "https://files.rcsb.org/download",
}

# Request configuration
REQUEST_TIMEOUTS = {"default": 60, "download": 120}
BATCH_SIZES = {"pdb_query": 100, "ligand_query": 100}
RETRY_CONFIG = {
    "total": 3,
    "connect": 3,
    "read": 3,
    "backoff_factor": 1,
    "status_forcelist": [408, 429, 500, 502, 503, 504],
    "allowed_methods": ["HEAD", "GET", "POST", "PUT", "DELETE", "OPTIONS", "TRACE"],
}

# Molecular filtering thresholds
MOLECULAR_WEIGHT_RANGE = {"min": 150, "max": 500}
LIPINSKI_RULES = {
    "molecular_weight": 500,
    "logp": 5,
    "h_bond_donors": 5,
    "h_bond_acceptors": 10,
    "min_rules_to_pass": 3,
}

# Heavy atom count limits
HEAVY_ATOM_LIMITS = {"min": 5, "max": 50}

# Pocket analysis defaults
POCKET_DEFAULTS = {
    "box_size": [20.0, 20.0, 20.0],
    "distance_cutoff": 5.0,
}


# ============================================================================
# Data Types
# ============================================================================


@dataclass
class Protein:
    """Protein structure representation."""

    pdb_path: Path
    pdb_id: str | None = None
    uniprot_id: str | None = None
    gene_name: str | None = None
    organism_id: str | None = None

    def __post_init__(self):
        if isinstance(self.pdb_path, str):
            self.pdb_path = Path(self.pdb_path)


@dataclass
class Ligand:
    """Ligand structure representation."""

    file_path: Path | None = None
    smiles: str | None = None
    name: str | None = None
    properties: dict[str, Any] = field(default_factory=dict)
    tier: int | None = None

    def __post_init__(self):
        if self.file_path and isinstance(self.file_path, str):
            self.file_path = Path(self.file_path)


@dataclass
class PocketInfo:
    """Binding pocket information."""

    pdb_id: str
    ligand_name: str
    volume: float | None = None
    druggability_score: float | None = None
    binding_residues: list[str] | None = None
    center: tuple[float, float, float] | None = None
    box_size: tuple[float, float, float] | None = None


# ============================================================================
# Custom Exceptions
# ============================================================================


class PocketToolkitError(Exception):
    """Base exception for PocketToolkit."""

    pass


class APIError(PocketToolkitError):
    """API request error."""

    pass


# ============================================================================
# Helper Classes for PDB Processing
# ============================================================================


class PolymerSelect(Select):
    """Selects only polymeric residues (standard amino acids/nucleotides)."""

    def accept_residue(self, residue):
        return residue.id[0] == " "

    def accept_atom(self, atom):
        return atom.get_altloc() == "A" or atom.get_altloc() == " "


class LigandInChainSelect(Select):
    """Selects all residues of a given name within a specific chain."""

    def __init__(self, chain_id: str, ligand_id: str):
        self.chain_id = chain_id
        self.ligand_id = ligand_id

    def accept_chain(self, chain):
        return chain.id == self.chain_id

    def accept_residue(self, residue):
        return residue.get_resname() == self.ligand_id

    def accept_atom(self, atom):
        return atom.get_altloc() == "A" or atom.get_altloc() == " "


# ============================================================================
# PocketToolkit Main Class
# ============================================================================


class PocketToolkit:
    """A toolkit for pocket identification and druggability analysis."""

    def __init__(
        self,
        base_dir: str = ".",
        filter_tier: int = 1,
        mw_range: tuple[float, float] | None = None,
        lipinski_strict: bool = False,
        logger: logging.Logger | None = None,
    ):
        """Initialize the PocketToolkit.

        Args:
            base_dir: Base directory for data files
            filter_tier: Filtering level (0=no filter, 1=heavy atoms only, 2=+Lipinski, 3=+structural alerts)
            mw_range: Molecular weight range (min, max)
            lipinski_strict: Require all Lipinski rules (not just 3/4)
            logger: Logger instance
        """
        self.base_dir = Path(base_dir)
        self.filter_tier = filter_tier
        self.mw_range = mw_range or (
            MOLECULAR_WEIGHT_RANGE["min"],
            MOLECULAR_WEIGHT_RANGE["max"],
        )
        self.lipinski_strict = lipinski_strict
        self.logger = logger or logging.getLogger(__name__)

        # Initialize HTTP session with retry logic
        self.session = self._setup_http_session()

        # Initialize PDB parser and IO
        self.pdb_parser = PDBParser(QUIET=True)
        self.pdb_io = PDBIO()

    def _setup_http_session(self) -> requests.Session:
        """Setup HTTP session with retry configuration."""
        session = requests.Session()
        retry = Retry(
            total=RETRY_CONFIG["total"],
            connect=RETRY_CONFIG["connect"],
            read=RETRY_CONFIG["read"],
            backoff_factor=RETRY_CONFIG["backoff_factor"],
            status_forcelist=RETRY_CONFIG["status_forcelist"],
            allowed_methods=RETRY_CONFIG["allowed_methods"],
        )
        adapter = HTTPAdapter(max_retries=retry)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        return session

    # ========================================================================
    # Public Methods
    # ========================================================================

    def _process_single_pocket(
        self,
        pocket_key: str,
        pdb_id: str,
        ligand_name: str,
        ligand_smiles: str,
        idx: int,
        gene_name: str,
        output_dir: str,
        download: bool,
        analyze: bool,
        **kwargs,
    ) -> dict:
        """Process a single pocket.

        Args:
            pocket_key: Unique pocket identifier
            pdb_id: PDB ID
            ligand_name: Ligand name
            ligand_smiles: Ligand SMILES string
            idx: DataFrame index
            gene_name: Gene name
            output_dir: Output directory
            download: Whether to download structures
            analyze: Whether to analyze pocket
            **kwargs: Additional arguments

        Returns:
            Result dictionary
        """
        result = {"index": idx, "pocket_key": pocket_key}

        try:
            # Download structures if requested
            if download:
                pocket_output_dir = Path(output_dir) / gene_name / pocket_key
                extract_pocket = kwargs.get("extract_pocket", True)

                files = self.download_structures(
                    pdb_id,
                    ligand_name,
                    str(pocket_output_dir),
                    extract_pocket=extract_pocket,
                    ligand_smiles=ligand_smiles,  # Pass SMILES directly
                )
                result["files"] = files
                self.logger.info(f"Downloaded {pocket_key}: {list(files.keys())}")

            # Analyze pocket if requested
            if analyze:
                distance_cutoff = kwargs.get("distance_cutoff", 5.0)
                analysis = self.analyze_pocket(
                    pdb_id, ligand_name, distance_cutoff=distance_cutoff
                )
                result["analysis"] = analysis
                self.logger.info(
                    f"Analyzed {pocket_key}: {analysis.get('num_binding_residues', 0)} binding residues"
                )

            result["status"] = "success"

        except Exception as e:
            self.logger.error(f"Failed to process {pocket_key}: {e}")
            result["status"] = "failed"
            result["error"] = str(e)

        return result

    def pipeline(
        self,
        gene_name: str,
        organism_id: str = "9606",
        max_structures: int | None = None,
        pdb_ids: list[str] | None = None,
        output_dir: str = "pocket_results",
        download: bool = True,
        analyze: bool = False,
        max_workers: int = 4,
        **kwargs,
    ) -> tuple[pd.DataFrame, dict]:
        """Run complete pocket identification pipeline with multiprocessing.

        Args:
            gene_name: Gene symbol
            organism_id: NCBI taxonomy ID (default: 9606 for human)
            max_structures: Maximum number of structures to process
            pdb_ids: Specific PDB IDs to use (overrides gene search)
            output_dir: Base output directory for downloaded structures
            download: Whether to download structures
            analyze: Whether to analyze pockets
            max_workers: Number of parallel workers for processing
            **kwargs: Additional arguments passed to download_structures and analyze_pocket

        Returns:
            Tuple of (pockets_df, results_dict) where:
            - pockets_df: DataFrame with pocket information
            - results_dict: Dictionary with download paths and analysis results
        """
        self.logger.info(f"--- Running pipeline for {gene_name} ---")

        # Step 1: Find pockets
        pockets_df = self.find_pockets(
            gene_name,
            organism_id=organism_id,
            max_structures=max_structures,
            pdb_ids=pdb_ids,
        )

        if pockets_df.empty:
            self.logger.warning(f"No pockets found for {gene_name}")
            return pockets_df, {}

        results = {}

        if not download and not analyze:
            return pockets_df, results

        # Step 2: Process pockets in parallel using joblib
        self.logger.info(
            f"Processing {len(pockets_df)} pockets with {max_workers} workers"
        )

        # Process all pockets using joblib with loky backend
        pocket_results = Parallel(n_jobs=max_workers, backend="loky", verbose=1)(
            delayed(self._process_single_pocket)(
                f"{row['pdb_id']}-{row['ligand_name']}",  # pocket_key
                row["pdb_id"],
                row["ligand_name"],
                row.get("ligand_smiles", None),  # Pass SMILES from find_pockets
                idx,
                gene_name,
                output_dir,
                download,
                analyze,
                **kwargs,
            )
            for idx, row in pockets_df.iterrows()
        )

        # Collect results and update DataFrame
        successful_indices = []
        for result in pocket_results:
            pocket_key = result["pocket_key"]
            idx = result["index"]
            results[pocket_key] = result

            # Only process successful results
            if result["status"] == "success":
                successful_indices.append(idx)

                # Add file paths to DataFrame if download was performed
                if download and "files" in result:
                    files = result["files"]
                    # Add protein path
                    if "protein" in files:
                        pockets_df.loc[idx, "protein_path"] = str(files["protein"])

                    # Add ligand path (use first ligand file found)
                    ligand_keys = [k for k in files.keys() if k.startswith("ligand_")]
                    if ligand_keys:
                        # Use the first ligand file (usually ligand_A or similar)
                        pockets_df.loc[idx, "ligand_path"] = str(files[ligand_keys[0]])

                # Update DataFrame with analysis results if available
                if analyze and "analysis" in result:
                    analysis = result["analysis"]
                    pockets_df.loc[idx, "num_binding_residues"] = analysis.get(
                        "num_binding_residues", 0
                    )
                    pockets_df.loc[idx, "pocket_volume"] = analysis.get(
                        "estimated_volume", 0
                    )

        # Filter DataFrame to only include successful entries
        pockets_df = pockets_df.loc[successful_indices].reset_index(drop=True)

        # Summary statistics
        successful = len(successful_indices)
        failed = len(pocket_results) - successful

        self.logger.info(
            f"Pipeline complete: {successful} successful, {failed} failed out of {len(pocket_results)} pockets"
        )

        return pockets_df, results

    def find_pockets(
        self,
        gene_name: str,
        organism_id: str = "9606",
        max_structures: int | None = None,
        pdb_ids: list[str] | None = None,
    ) -> pd.DataFrame:
        """Find druggable pockets for a gene.

        Args:
            gene_name: Gene symbol
            organism_id: NCBI taxonomy ID (default: 9606 for human)
            max_structures: Maximum number of structures to process
            pdb_ids: Specific PDB IDs to use (overrides gene search)

        Returns:
            DataFrame with pocket information
        """
        self.logger.info(f"--- Finding pockets for {gene_name} ---")

        # Get PDB structures
        if not pdb_ids:
            pdb_ids = self._get_pdb_ids_for_gene(gene_name, organism_id)
            if not pdb_ids:
                self.logger.warning(f"No PDB structures found for {gene_name}")
                return pd.DataFrame()
        self.logger.info(f"Using provided PDB IDs: {pdb_ids}")

        if max_structures is not None:
            random.shuffle(pdb_ids)  # Shuffle to randomize selection
            pdb_ids = pdb_ids[:max_structures]

        self.logger.info(f"Processing {len(pdb_ids)} PDB structures")

        # Get ligands for all structures
        ligand_map = self._get_ligands_for_pdbs(pdb_ids)

        self.logger.info(
            f"Found ligands for {sum(1 for v in ligand_map.values() if v)} out of {len(pdb_ids)} structures"
        )

        # Process and filter ligands
        results = []
        filtered_count = 0
        for pdb_id, ligands in ligand_map.items():
            if not ligands:
                continue
            # Add to results
            for ligand in ligands:
                # Check if ligand passes drug-likeness filters
                passes_filters = ligand.properties.get("passes_filters", False)

                # Skip ligands that don't pass filters if filtering is enabled (tier > 0)
                if self.filter_tier > 0 and not passes_filters:
                    filtered_count += 1
                    filter_details = ligand.properties.get("filter_details", {})
                    reasons = filter_details.get("reasons_failed", [])
                    self.logger.debug(
                        f"Ligand {ligand.name} from {pdb_id} failed filters: {'; '.join(reasons)}"
                    )
                    continue

                result = {
                    "gene_name": gene_name,
                    "pdb_id": pdb_id,
                    "ligand_name": ligand.name,
                    "ligand_smiles": ligand.properties.get("smiles", ligand.smiles),
                    "molecular_weight": ligand.properties.get("molecular_weight", 0),
                    "heavy_atoms": ligand.properties.get("heavy_atoms", 0),
                    "logp": ligand.properties.get("logp", 0),
                    "h_bond_donors": ligand.properties.get("h_bond_donors", 0),
                    "h_bond_acceptors": ligand.properties.get("h_bond_acceptors", 0),
                    "passes_filters": passes_filters,
                    "drugbank_id": ligand.properties.get("drugbank_id"),
                    "structural_alerts": ligand.properties.get("structural_alerts", []),
                }
                results.append(result)

        if filtered_count > 0:
            tier_desc = {
                1: "heavy atom count",
                2: "heavy atom count + Lipinski",
                3: "heavy atom count + Lipinski + structural alerts",
            }
            self.logger.info(
                f"Filtered out {filtered_count} ligands that failed tier {self.filter_tier} criteria ({tier_desc.get(self.filter_tier, 'custom')})"
            )

        if not results:
            self.logger.warning(f"No druggable pockets found for {gene_name}")
            return pd.DataFrame()

        df = pd.DataFrame(results)
        if self.filter_tier < 2:
            # If tier < 2, we only keep heavy atom count
            df = df[
                ["gene_name", "pdb_id", "ligand_name", "ligand_smiles", "heavy_atoms"]
            ]
        elif self.filter_tier < 3:
            # If tier < 3, we keep heavy atoms and Lipinski properties
            df = df[
                [
                    "gene_name",
                    "pdb_id",
                    "ligand_name",
                    "ligand_smiles",
                    "heavy_atoms",
                    "molecular_weight",
                    "logp",
                    "h_bond_donors",
                    "h_bond_acceptors",
                ]
            ]
        return df.reset_index(drop=True)

    def download_structures(
        self,
        pdb_id: str,
        ligand_name: str,
        output_dir: str,
        extract_pocket: bool = True,
        ligand_smiles: str = None,
    ) -> dict[str, Path]:
        """Download and process PDB structure with ligand.

        Args:
            pdb_id: PDB ID
            ligand_name: Ligand name/ID
            output_dir: Output directory
            extract_pocket: Whether to extract protein and ligand separately
            ligand_smiles: SMILES string of the ligand (optional, passed from find_pockets)

        Returns:
            Dictionary with paths to generated files
        """
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        files = {}

        # Download raw PDB
        raw_pdb_path = output_path / f"{pdb_id}.pdb"
        files["raw_pdb"] = self._download_pdb(pdb_id, raw_pdb_path)

        if extract_pocket:
            # Extract protein
            protein_path = output_path / "protein.pdb"
            try:
                files["protein"] = self._extract_protein(raw_pdb_path, protein_path)
            except Exception as e:
                self.logger.warning(f"Could not extract protein: {e}")

            # Use provided SMILES or log if not available
            if ligand_smiles:
                self.logger.info(f"Using SMILES for {ligand_name}: {ligand_smiles}")
            else:
                self.logger.info(f"No SMILES provided for {ligand_name}")

            # Extract ligand
            ligand = Ligand(name=ligand_name, smiles=ligand_smiles)
            ligand_files = self._extract_ligand(raw_pdb_path, ligand, output_path)

            # Convert ligand PDB files to SDF with proper bond orders
            for key, path in list(ligand_files.items()):
                if path.suffix == ".pdb":
                    sdf_path = path.with_suffix(".sdf")
                    if self._convert_pdb_to_sdf(path, sdf_path, ligand_smiles):
                        ligand_files[key] = sdf_path
                        path.unlink()  # Remove temp PDB file

            files.update(ligand_files)

        return files

    def analyze_pocket(
        self, pdb_id: str, ligand_name: str, distance_cutoff: float = 5.0
    ) -> dict[str, Any]:
        """Analyze binding pocket around a ligand.

        Args:
            pdb_id: PDB ID
            ligand_name: Ligand name/ID
            distance_cutoff: Distance cutoff for binding residues

        Returns:
            Dictionary with pocket analysis results
        """
        # Download structure if needed
        temp_dir = Path(f"/tmp/pocket_analysis_{pdb_id}")
        temp_dir.mkdir(parents=True, exist_ok=True)

        pdb_path = temp_dir / f"{pdb_id}.pdb"
        if not pdb_path.exists():
            self._download_pdb(pdb_id, pdb_path)

        # Analyze pocket
        pocket_info = self._analyze_binding_site(pdb_path, ligand_name, distance_cutoff)

        # Clean up temp files
        import shutil

        shutil.rmtree(temp_dir, ignore_errors=True)

        return pocket_info

    # ========================================================================
    # UniProt API Methods
    # ========================================================================

    def _get_pdb_ids_for_gene(
        self, gene_name: str, organism_id: str = "9606"
    ) -> list[str]:
        """Get PDB IDs for a gene name."""
        uniprot_id = self._get_canonical_uniprot_id(gene_name, organism_id)
        if not uniprot_id:
            return []

        pdb_ids = self._get_pdb_ids_from_uniprot(uniprot_id)
        self.logger.info(f"Found {len(pdb_ids)} PDB IDs for {gene_name}")
        return pdb_ids

    def _get_canonical_uniprot_id(
        self, gene_name: str, organism_id: str = "9606"
    ) -> str | None:
        """Get canonical UniProt ID for a gene."""
        query = (
            f'(gene:"{gene_name}") AND (organism_id:{organism_id}) AND (reviewed:true)'
        )
        params = {"query": query, "fields": "id", "format": "json", "size": 1}

        try:
            response = self._api_request(
                "GET", f"{API_ENDPOINTS['uniprot']}/uniprotkb/search", params=params
            )
            data = response.json()

            results = data.get("results", [])
            if results:
                uniprot_id = results[0].get("primaryAccession")
                self.logger.info(f"Found UniProt ID {uniprot_id} for {gene_name}")
                return uniprot_id

            self.logger.warning(f"No reviewed UniProt entry found for {gene_name}")
            return None

        except APIError as e:
            self.logger.error(f"Failed to query UniProt: {e}")
            return None

    def _get_pdb_ids_from_uniprot(self, uniprot_id: str) -> list[str]:
        """Get PDB IDs associated with UniProt ID."""
        query = f"(accession:{uniprot_id})"
        params = {"query": query, "fields": "xref_pdb", "format": "tsv", "size": 500}

        try:
            response = self._api_request(
                "GET", f"{API_ENDPOINTS['uniprot']}/uniprotkb/search", params=params
            )
            data = response.text.strip()

            if not data or "PDB" not in data.split("\n")[0]:
                return []

            lines = data.split("\n")
            if len(lines) < 2:
                return []

            # Parse PDB IDs from TSV
            pdb_ids_str = lines[1].split("\t")[-1]
            pdb_ids = [
                pdb_id.strip() for pdb_id in pdb_ids_str.split(";") if pdb_id.strip()
            ]

            return sorted(list(set(pdb_ids)))

        except APIError as e:
            self.logger.error(f"Failed to get PDB IDs from UniProt: {e}")
            return []

    # ========================================================================
    # RCSB PDB API Methods
    # ========================================================================

    def _get_ligands_for_pdbs(self, pdb_ids: list[str]) -> dict[str, list[Ligand]]:
        """Get non-polymeric ligand IDs for multiple PDB structures."""
        pdb_to_ligands = {pdb_id: [] for pdb_id in pdb_ids}
        chunk_size = BATCH_SIZES["pdb_query"]

        self.logger.debug(f"Querying ligands for PDB IDs: {pdb_ids[:5]}...")

        # Process in chunks
        # chunk-based tqdm update
        for i in range(0, len(pdb_ids), chunk_size):
            chunk = pdb_ids[i : i + chunk_size]

            query = """query($pdb_ids: [String!]!) {
    entries(entry_ids: $pdb_ids) {
        rcsb_id
        nonpolymer_entities {
            nonpolymer_comp {
                rcsb_id
            }
        }
    }
}"""

            variables = {"pdb_ids": chunk}

            try:
                response = self._api_request(
                    "POST",
                    API_ENDPOINTS["rcsb_graphql"],
                    json_data={"query": query, "variables": variables},
                )
                data = response.json()

                if not data.get("data"):
                    self.logger.warning(
                        f"No data returned for PDB chunk: {chunk[:3]}..."
                    )
                    if data.get("errors"):
                        self.logger.error(f"GraphQL errors: {data['errors']}")
                    continue

                for entry in data["data"].get("entries", []):
                    if not entry or not entry.get("nonpolymer_entities"):
                        continue

                    pdb_id = entry["rcsb_id"]
                    ligand_ids = [
                        entity["nonpolymer_comp"]["rcsb_id"]
                        for entity in entry["nonpolymer_entities"]
                        if entity
                        and entity.get("nonpolymer_comp")
                        and entity["nonpolymer_comp"].get("rcsb_id")
                        not in CRYSTALLIZATION_ARTIFACTS
                    ]

                    # Get ligand properties
                    if ligand_ids:
                        ligand_props = self._get_ligand_properties(ligand_ids)
                        for lig_id in ligand_ids:
                            props = ligand_props.get(lig_id, {})
                            if props:
                                smiles = props.get(
                                    "smiles", "CCO"
                                )  # Default to ethanol
                                ligand = Ligand(
                                    name=lig_id, smiles=smiles, properties=props
                                )
                                pdb_to_ligands[pdb_id].append(ligand)

            except APIError:
                self.logger.error(
                    f"Failed to query ligands for chunk starting at {chunk[0]}"
                )
                continue

        return pdb_to_ligands

    def _get_ligand_properties(
        self, ligand_ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        """Get properties for multiple ligands."""
        ligand_properties = {}
        chunk_size = BATCH_SIZES["ligand_query"]

        # Process in chunks
        for i in range(0, len(ligand_ids), chunk_size):
            chunk = ligand_ids[i : i + chunk_size]

            query = """query($comp_ids: [String!]!) {
    chem_comps(comp_ids: $comp_ids) {
        rcsb_id
        pdbx_chem_comp_descriptor {
            descriptor
            type
        }
        rcsb_chem_comp_target {
            reference_database_name
            reference_database_accession_code
        }
    }
}"""

            variables = {"comp_ids": chunk}

            try:
                response = self._api_request(
                    "POST",
                    API_ENDPOINTS["rcsb_graphql"],
                    json_data={"query": query, "variables": variables},
                )
                data = response.json()

                if not data.get("data"):
                    self.logger.warning(
                        f"No data returned for PDB chunk: {chunk[:3]}..."
                    )
                    if data.get("errors"):
                        self.logger.error(f"GraphQL errors: {data['errors']}")
                    continue

                for comp in data["data"].get("chem_comps", []):
                    if comp:
                        ligand_id = comp["rcsb_id"]

                        # Parse properties
                        props = {
                            "ligand_id": ligand_id,
                        }

                        # Get SMILES
                        smiles = None
                        for descriptor in comp.get("pdbx_chem_comp_descriptor", []):
                            if descriptor and descriptor.get("type") == "SMILES":
                                smiles = descriptor.get("descriptor")
                                props["smiles"] = smiles
                                break

                        # Apply drug-likeness filters if SMILES is available
                        if smiles:
                            filter_result = self._apply_drug_likeness_filters(smiles)
                            props["passes_filters"] = filter_result.get("pass", False)
                            props["filter_details"] = filter_result
                            # Add molecular properties from filter results
                            if "properties" in filter_result:
                                props.update(filter_result["properties"])

                        ligand_properties[ligand_id] = props

            except APIError:
                self.logger.error(
                    f"Failed to query properties for chunk starting at {chunk[0]}"
                )
                continue

        return ligand_properties

    # ========================================================================
    # PDB Download and Processing Methods
    # ========================================================================

    def _download_pdb(self, pdb_id: str, output_path: Path) -> Path:
        """Download PDB file from RCSB."""
        url = f"{API_ENDPOINTS['rcsb_download']}/{pdb_id}.pdb"

        try:
            response = requests.get(url, timeout=REQUEST_TIMEOUTS["download"])
            response.raise_for_status()
            output_path.write_bytes(response.content)
            self.logger.info(f"Downloaded PDB {pdb_id} to {output_path}")
            return output_path
        except requests.RequestException as e:
            raise APIError(f"Failed to download PDB {pdb_id}: {e}")

    def _extract_protein(self, pdb_path: Path, output_path: Path) -> Path:
        """Extract protein (polymer) chains from PDB file."""
        try:
            structure = self.pdb_parser.get_structure("protein", str(pdb_path))
            self.pdb_io.set_structure(structure)
            self.pdb_io.save(str(output_path), select=PolymerSelect())

            if output_path.exists() and output_path.stat().st_size > 0:
                self.logger.info(f"Extracted protein to {output_path}")
                return output_path
            else:
                raise APIError("Failed to extract protein - empty file")

        except Exception as e:
            raise APIError(f"Failed to parse/extract protein from PDB: {e}")

    def _extract_ligand(
        self, pdb_path: Path, ligand: Ligand, output_dir: Path
    ) -> dict[str, Path]:
        """Extract ligand molecules from PDB file."""
        try:
            structure = self.pdb_parser.get_structure("complex", str(pdb_path))
        except Exception as e:
            raise APIError(f"Failed to parse PDB file: {e}")

        # Find chains containing the ligand
        chains_with_ligand = self._find_ligand_chains(structure, ligand.name)

        ligand_files = {}
        self.pdb_io.set_structure(structure)

        if not chains_with_ligand:
            self.logger.warning(f"No chains found containing ligand {ligand.name}")
            return ligand_files

        for chain_id in chains_with_ligand:
            output_path = output_dir / f"ligand_{chain_id}.pdb"
            try:
                self.pdb_io.save(
                    str(output_path), select=LigandInChainSelect(chain_id, ligand.name)
                )

                if output_path.exists() and output_path.stat().st_size > 0:
                    ligand_files[f"ligand_{chain_id}"] = output_path
                    self.logger.info(
                        f"Extracted ligand {ligand.name} from chain {chain_id}"
                    )
                else:
                    self.logger.warning(
                        f"Ligand extraction resulted in empty file for chain {chain_id}"
                    )
            except Exception as e:
                self.logger.warning(
                    f"Failed to extract ligand from chain {chain_id}: {e}"
                )

        if not ligand_files:
            self.logger.warning(
                f"No ligand files successfully extracted for {ligand.name}"
            )

        return ligand_files

    def _find_ligand_chains(self, structure, ligand_name: str) -> set:
        """Find chains containing the specified ligand."""
        chains = set()
        for chain in structure.get_chains():
            for residue in chain.get_residues():
                if residue.get_resname() == ligand_name:
                    chains.add(chain.id)
                    break
        return chains

    # ========================================================================
    # Molecule Conversion Methods
    # ========================================================================

    def _convert_pdb_to_sdf(
        self, pdb_path: Path, sdf_path: Path, smiles: str = None
    ) -> bool:
        """Convert PDB file to SDF format using RDKit with proper bond order assignment.

        Args:
            pdb_path: Path to input PDB file
            sdf_path: Path to output SDF file
            smiles: SMILES string of the ligand for bond order assignment (optional)

        Returns:
            True if conversion successful, False otherwise
        """
        # Validate input
        if not pdb_path.exists() or pdb_path.stat().st_size == 0:
            self.logger.error(f"Invalid PDB file: {pdb_path}")
            return False

        try:
            from rdkit import Chem
            from rdkit.Chem import AllChem

            # Read PDB file
            pdb_mol = Chem.MolFromPDBFile(str(pdb_path), removeHs=False)
            if not pdb_mol:
                self.logger.error(f"Failed to read molecule from {pdb_path}")
                return False

            # Handle multiple fragments
            frags = Chem.GetMolFrags(pdb_mol, asMols=True)
            if not frags:
                self.logger.error(f"No valid fragments found in {pdb_path}")
                return False

            # Write to SDF
            writer = Chem.SDWriter(str(sdf_path))

            for frag in frags:
                mol_to_write = frag

                # If SMILES is provided, use it to assign proper bond orders
                if smiles:
                    try:
                        # Create template molecule from SMILES with correct bond orders
                        template = Chem.MolFromSmiles(smiles)
                        if template:
                            # Try to assign bond orders from template
                            mol_with_bonds = AllChem.AssignBondOrdersFromTemplate(
                                template, frag
                            )
                            mol_to_write = mol_with_bonds
                            self.logger.info(
                                "Successfully assigned bond orders using SMILES template"
                            )
                    except Exception as e:
                        self.logger.warning(
                            f"Could not assign bond orders from SMILES: {e}"
                        )
                        # Continue with original fragment if bond order assignment fails

                writer.write(mol_to_write)

            writer.close()

            # Validate output
            if sdf_path.exists() and sdf_path.stat().st_size > 0:
                self.logger.info(f"Successfully converted {pdb_path} to {sdf_path}")
                return True
            else:
                self.logger.error(f"Output SDF file is invalid or empty: {sdf_path}")
                return False

        except ImportError:
            self.logger.error("RDKit not available for PDB to SDF conversion")
            return False
        except Exception as e:
            self.logger.error(f"Failed to convert PDB to SDF: {e}")
            return False

    def _apply_drug_likeness_filters(
        self, smiles: str, tier: int | None = None
    ) -> dict[str, Any]:
        """Apply tiered drug-likeness filters based on filter_tier setting.

        Args:
            smiles: SMILES string of the molecule
            tier: Override tier level (uses self.filter_tier if None)

        Returns:
            Dictionary with filter results and properties
        """
        if tier is None:
            tier = self.filter_tier

        # Tier 0: No filtering
        if tier == 0:
            return {"pass": True, "tier": 0, "reasons_failed": []}

        try:
            from rdkit import Chem
            from rdkit.Chem import Descriptors, Lipinski

            if not smiles:
                return {"pass": False, "reason": "No SMILES available"}

            mol = Chem.MolFromSmiles(smiles)
            if not mol:
                return {"pass": False, "reason": "Invalid SMILES"}

            reasons_failed = []
            properties = {}

            # Tier 1: Heavy atom count filter only (>5 and <50)
            heavy_atoms = mol.GetNumHeavyAtoms()
            heavy_atoms_pass = (
                HEAVY_ATOM_LIMITS["min"] < heavy_atoms < HEAVY_ATOM_LIMITS["max"]
            )
            properties["heavy_atoms"] = heavy_atoms

            if not heavy_atoms_pass:
                reasons_failed.append(f"Heavy atoms out of range: {heavy_atoms}")

            # For tier 1, we stop here
            if tier == 1:
                return {
                    "pass": heavy_atoms_pass,
                    "tier": 1,
                    "heavy_atoms_pass": heavy_atoms_pass,
                    "reasons_failed": reasons_failed,
                    "properties": properties,
                }

            # Tier 2: Add Lipinski Rule of Five
            mw = Descriptors.MolWt(mol)
            logp = Descriptors.MolLogP(mol)
            hbd = Lipinski.NumHDonors(mol)
            hba = Lipinski.NumHAcceptors(mol)

            properties.update(
                {
                    "molecular_weight": mw,
                    "logp": logp,
                    "h_bond_donors": hbd,
                    "h_bond_acceptors": hba,
                }
            )

            lipinski_violations = 0
            if mw > LIPINSKI_RULES["molecular_weight"]:
                lipinski_violations += 1
            if logp > LIPINSKI_RULES["logp"]:
                lipinski_violations += 1
            if hbd > LIPINSKI_RULES["h_bond_donors"]:
                lipinski_violations += 1
            if hba > LIPINSKI_RULES["h_bond_acceptors"]:
                lipinski_violations += 1

            lipinski_pass = lipinski_violations <= (
                4 - LIPINSKI_RULES["min_rules_to_pass"]
            )
            properties["lipinski_violations"] = lipinski_violations

            if not lipinski_pass:
                reasons_failed.append(f"Lipinski violations: {lipinski_violations}")

            # For tier 2, we stop here
            if tier == 2:
                overall_pass = heavy_atoms_pass and lipinski_pass
                return {
                    "pass": overall_pass,
                    "tier": 2,
                    "heavy_atoms_pass": heavy_atoms_pass,
                    "lipinski_pass": lipinski_pass,
                    "reasons_failed": reasons_failed,
                    "properties": properties,
                }

            # Tier 3: Add structural alerts filtering (PAINS, BRENK, NIH)
            from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams

            structural_alerts_pass = True
            alerts_found = []

            # Check PAINS filters
            params_pains = FilterCatalogParams()
            params_pains.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_A)
            params_pains.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_B)
            params_pains.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS_C)
            catalog_pains = FilterCatalog(params_pains)
            if catalog_pains.HasMatch(mol):
                structural_alerts_pass = False
                alerts_found.append("PAINS")

            # Check BRENK filters (unwanted substructures)
            params_brenk = FilterCatalogParams()
            params_brenk.AddCatalog(FilterCatalogParams.FilterCatalogs.BRENK)
            catalog_brenk = FilterCatalog(params_brenk)
            if catalog_brenk.HasMatch(mol):
                structural_alerts_pass = False
                alerts_found.append("BRENK")

            # Check NIH filters
            params_nih = FilterCatalogParams()
            params_nih.AddCatalog(FilterCatalogParams.FilterCatalogs.NIH)
            catalog_nih = FilterCatalog(params_nih)
            if catalog_nih.HasMatch(mol):
                structural_alerts_pass = False
                alerts_found.append("NIH")

            properties["structural_alerts"] = alerts_found

            if not structural_alerts_pass:
                reasons_failed.append(f"Structural alerts: {', '.join(alerts_found)}")

            # Overall pass for tier 3: all criteria must pass
            overall_pass = heavy_atoms_pass and lipinski_pass and structural_alerts_pass

            return {
                "pass": overall_pass,
                "tier": 3,
                "heavy_atoms_pass": heavy_atoms_pass,
                "lipinski_pass": lipinski_pass,
                "structural_alerts_pass": structural_alerts_pass,
                "reasons_failed": reasons_failed,
                "properties": properties,
            }

        except ImportError as e:
            self.logger.warning(f"Required library not available: {e}")
            return {"pass": False, "reason": "Dependencies not available"}
        except Exception as e:
            self.logger.error(f"Error in drug-likeness filtering: {e}")
            return {"pass": False, "reason": str(e)}

    # ========================================================================
    # Pocket Analysis Methods
    # ========================================================================

    def _analyze_binding_site(
        self, pdb_path: Path, ligand_name: str, distance_cutoff: float = 5.0
    ) -> dict[str, Any]:
        """Analyze binding site around a ligand."""
        try:
            structure = self.pdb_parser.get_structure("complex", str(pdb_path))
        except Exception as e:
            self.logger.error(f"Failed to parse PDB file: {e}")
            return {}

        # Find ligand atoms
        ligand_atoms = []
        for chain in structure.get_chains():
            for residue in chain.get_residues():
                if residue.get_resname() == ligand_name:
                    ligand_atoms.extend(list(residue.get_atoms()))

        if not ligand_atoms:
            self.logger.warning(f"Ligand {ligand_name} not found in structure")
            return {}

        # Find binding residues
        binding_residues = set()
        for chain in structure.get_chains():
            for residue in chain.get_residues():
                if residue.id[0] != " ":  # Skip heterogens
                    continue

                # Check distance to ligand
                for atom in residue.get_atoms():
                    for lig_atom in ligand_atoms:
                        distance = atom - lig_atom
                        if distance <= distance_cutoff:
                            res_name = residue.get_resname()
                            res_num = residue.id[1]
                            chain_id = chain.id
                            binding_residues.add(f"{res_name}{res_num}:{chain_id}")
                            break

        # Calculate ligand center
        ligand_coords = [atom.get_coord() for atom in ligand_atoms]
        center = tuple(
            sum(coord[i] for coord in ligand_coords) / len(ligand_coords)
            for i in range(3)
        )

        # Estimate pocket volume (simplified)
        max_distances = []
        for i in range(3):
            coords = [coord[i] for coord in ligand_coords]
            max_distances.append(max(coords) - min(coords) + 2 * distance_cutoff)

        volume = max_distances[0] * max_distances[1] * max_distances[2]

        return {
            "binding_residues": sorted(list(binding_residues)),
            "num_binding_residues": len(binding_residues),
            "center": center,
            "estimated_volume": volume,
            "box_size": tuple(max_distances),
        }

    # ========================================================================
    # HTTP Request Helper
    # ========================================================================

    def _api_request(
        self,
        method: str,
        url: str,
        params: dict | None = None,
        json_data: dict | None = None,
        headers: dict | None = None,
        timeout: int | None = None,
    ) -> requests.Response:
        """Make HTTP request with error handling."""
        timeout = timeout or REQUEST_TIMEOUTS["default"]

        try:
            response = self.session.request(
                method=method,
                url=url,
                params=params,
                json=json_data,
                headers=headers,
                timeout=timeout,
            )
            response.raise_for_status()
            return response
        except requests.exceptions.Timeout:
            self.logger.warning(f"Request timeout for {url}, retrying...")
            raise APIError(f"Request timeout for {url}")
        except requests.exceptions.ConnectionError as e:
            self.logger.error(f"Connection error for {url}: {e}")
            raise APIError(
                f"Connection error: Unable to reach {url}. Please check your network connection."
            )
        except requests.exceptions.RequestException as e:
            self.logger.error(f"API request failed for {url}: {e}")
            raise APIError(f"API request failed: {e}")


# ============================================================================
# Main Block for Testing
# ============================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Test script for PocketToolkit.")
    parser.add_argument("--gene", type=str, default="EGFR", help="Gene name to test")
    parser.add_argument("--organism", type=str, default="9606", help="Organism ID")
    parser.add_argument("--max-structures", type=int, help="Max structures to process")
    parser.add_argument(
        "--output-dir", type=str, default="pocket_results", help="Output directory"
    )
    parser.add_argument(
        "--download", action="store_true", default=True, help="Download structures"
    )
    parser.add_argument(
        "--analyze", action="store_true", help="Analyze binding pockets"
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Number of parallel workers"
    )
    parser.add_argument(
        "--max-workers", type=int, default=4, help="Max workers for parallel processing"
    )
    parser.add_argument(
        "--results-file",
        type=str,
        default="pocket_results.json",
        help="File to save results",
    )
    parser.add_argument("--tier", type=int, default=1, help="Filtering tier (0-3)")
    args = parser.parse_args()

    # Setup logging
    logging.basicConfig(level=logging.INFO)

    # Initialize toolkit with specified filtering tier
    toolkit = PocketToolkit(filter_tier=args.tier)

    print(f"\n--- Running Pipeline for {args.gene} ---")
    print(
        f"Options: download={args.download}, analyze={args.analyze}, workers={args.workers}"
    )
    print(f"Filter tier: {args.tier}")

    # Run complete pipeline
    pockets_df, results = toolkit.pipeline(
        args.gene,
        organism_id=args.organism,
        max_structures=args.max_structures,
        output_dir=args.output_dir,
        download=args.download,
        analyze=args.analyze,
        max_workers=args.workers,
        extract_pocket=True,  # Additional argument passed via kwargs
        distance_cutoff=5.0,  # Additional argument for analyze_pocket
    )
    pockets_df.to_json(args.results_file, orient="records", index=False, indent=2)

    # Display results
    if not pockets_df.empty:
        print("\n--- Pipeline Results ---")
        print(f"Found {len(pockets_df)} pockets")
        print("\nPockets DataFrame:")
        print(pockets_df.to_string())

        if results:
            # Count successful/failed operations
            successful = sum(
                1 for r in results.values() if r.get("status") == "success"
            )
            failed = sum(1 for r in results.values() if r.get("status") == "failed")

            print("\n--- Processing Summary ---")
            print(f"Successful: {successful}")
            print(f"Failed: {failed}")

            # Show details for first few results
            print("\n--- Sample Results (first 3) ---")
            for i, (key, result) in enumerate(list(results.items())[:3]):
                print(f"\nPocket: {key}")
                print(f"  Status: {result.get('status')}")
                if "files" in result:
                    print(f"  Files: {list(result['files'].keys())}")
                if "analysis" in result:
                    analysis = result["analysis"]
                    print(
                        f"  Binding residues: {analysis.get('num_binding_residues', 0)}"
                    )
                    print(f"  Pocket volume: {analysis.get('estimated_volume', 0):.2f}")
                if "error" in result:
                    print(f"  Error: {result['error']}")
    else:
        print("\nNo pockets found for the specified gene.")

    print("\n--- Pipeline Complete ---")
