"""
Unified Docking Toolkit for GPU-accelerated molecular docking.

This module provides a high-level interface for molecular docking using
ETFlow for conformer generation and UniMol-Dock2 for docking.
"""

import json
import logging
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

# Suppress RDKit warnings
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem

RDLogger.DisableLog("rdApp.*")


class DockingToolkit:
    """A unified toolkit for GPU-accelerated molecular docking using ETFlow and UniMol-Dock2."""

    def __init__(
        self,
        base_dir: str,
        device: str = "cuda",
        etflow_model: str = "drugs-o3",
        etflow_checkpoint: str | None = None,
        etflow_cache: str | None = None,
        unimol_checkpoint: str | None = None,
        batch_size: int = 4,
        num_workers: int = 8,
        cleanup_temp: bool = True,
        log_level: str = "INFO",
    ):
        """Initialize the DockingToolkit.

        Args:
            base_dir: Base directory for data and models
            device: Device to use ('cuda' or 'cpu')
            etflow_model: ETFlow model name (drugs-o3, drugs-so3, etc.)
            etflow_checkpoint: Path to custom ETFlow checkpoint
            etflow_cache: Cache directory for ETFlow models
            unimol_checkpoint: Path to UniMol checkpoint
            batch_size: Batch size for GPU operations
            num_workers: Number of workers for data processing
            cleanup_temp: Whether to cleanup temporary files
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.base_dir = Path(base_dir)
        self.device = device if torch.cuda.is_available() else "cpu"

        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(getattr(logging, log_level))

        # Add console handler if none exists
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(getattr(logging, log_level))
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # ETFlow configuration
        self.etflow_model = etflow_model
        self.etflow_checkpoint = etflow_checkpoint or self._find_etflow_checkpoint()
        self.etflow_cache = etflow_cache or self.base_dir / "cache" / "etflow"

        # UniMol configuration
        self.unimol_checkpoint = unimol_checkpoint or self._find_unimol_checkpoint()

        # Processing configuration
        self.batch_size = batch_size
        self.num_workers = num_workers
        self.cleanup_temp = cleanup_temp

        # Component initialization flags
        self._etflow_initialized = False
        self._unimol_initialized = False
        self._conformer_generator = None
        self._docker = None

        # Check GPU availability
        if self.device in ["cuda", "gpu"] and not torch.cuda.is_available():
            self.logger.warning("CUDA not available, falling back to CPU")
            self.device = "cpu"

        self.logger.info(f"DockingToolkit initialized with device: {self.device}")

    def _find_etflow_checkpoint(self) -> str | None:
        """Find ETFlow checkpoint in external/weights directory."""
        weights_dir = self.base_dir / "external" / "weights" / "ETFlow"
        if weights_dir.exists():
            return str(weights_dir / f"{self.etflow_model}.ckpt")

        # If not found, raise an error
        raise FileNotFoundError(
            f"UniMol-Dock2 weights not found in {weights_dir}. "
            "Please download the weights and place them in external/weights/UniMol-Dock2/"
        )

    def _find_unimol_checkpoint(self) -> str | None:
        """Find UniMol checkpoint in external/weights directory."""
        weights_dir = self.base_dir / "external" / "weights" / "UniMol-Dock2"
        if weights_dir.exists():
            # Look for .pt files
            pt_files = list(weights_dir.glob("*.pt"))
            if pt_files:
                self.logger.info(f"Found UniMol checkpoint at: {pt_files[0]}")
                return str(pt_files[0])

        # If not found, raise an error
        raise FileNotFoundError(
            f"UniMol-Dock2 weights not found in {weights_dir}. "
            "Please download the weights and place them in external/weights/UniMol-Dock2/"
        )

    def _initialize_etflow(self):
        """Lazily initialize ETFlow conformer generator."""
        if self._etflow_initialized:
            return

        self.logger.info("Initializing ETFlow conformer generator...")

        try:
            from etflow import BaseFlow
            from etflow.commons.featurization import get_mol_from_smiles

            # Store imports for later use
            self._etflow_imports = {
                "BaseFlow": BaseFlow,
                "get_mol_from_smiles": get_mol_from_smiles,
            }

            # Initialize model
            if self.etflow_checkpoint and Path(self.etflow_checkpoint).exists():
                # Use parent directory of checkpoint for BaseFlow.from_default
                checkpoint_path = Path(self.etflow_checkpoint)
                parent_dir = checkpoint_path.parent

                # Load model using from_default with parent directory
                self._conformer_generator = BaseFlow.from_default(
                    model=self.etflow_model,
                    device=self.device,
                    cache=str(parent_dir),
                )

                # Load the specific checkpoint weights
                checkpoint = torch.load(
                    self.etflow_checkpoint, map_location=self.device
                )
                if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
                    self._conformer_generator.load_state_dict(checkpoint["state_dict"])
                else:
                    self._conformer_generator.load_state_dict(checkpoint)
            else:
                # Fallback to default model if no checkpoint specified
                self._conformer_generator = BaseFlow.from_default(
                    model=self.etflow_model,
                    device=self.device,
                    cache=str(self.etflow_cache),
                )

            self._conformer_generator.to(self.device)
            self._conformer_generator.eval()
            self._etflow_initialized = True

            self.logger.info("ETFlow initialized successfully")

        except ImportError as e:
            self.logger.warning(
                f"ETFlow not available: {e}. Will use RDKit fallback for conformer generation."
            )
            self._etflow_initialized = False

    def _initialize_unimol(self):
        """Lazily initialize UniMol docker."""
        if self._unimol_initialized:
            return

        self.logger.info("Initializing UniMol-Dock2...")

        try:
            # Try to import UniMol from submodule
            unimol_path = (
                self.base_dir
                / "external"
                / "Uni-Mol"
                / "unimol_docking_v2"
                / "interface"
            )
            if unimol_path.exists():
                sys.path.insert(0, str(unimol_path))

            from predictor import UnimolPredictor

            self._docking_engine = UnimolPredictor(
                model_dir=self.unimol_checkpoint,
                mode="batch_one2many",  # Use batch mode for efficiency
                nthreads=self.num_workers,
                use_current_ligand_conf=True,
                steric_clash_fix=True,
            )
            self._unimol_initialized = True

            self.logger.info("UniMol-Dock2 initialized successfully")

        except ImportError as e:
            self.logger.warning(
                f"UniMol not available: {e}. GPU docking will not be available."
            )
            self._unimol_initialized = False

    def generate_conformers(
        self,
        smiles: str | list[str],
        num_conformers: int = 10,
        seed: int = 42,
        n_timesteps: int = 50,
        sampler_type: str = "ode",
        energy_minimize: bool = False,
        energy_minimize_method: str = "UFF",
    ) -> dict[str, Chem.Mol]:
        """Generate conformers for given SMILES using GPU acceleration.

        Args:
            smiles: SMILES string or list of SMILES
            num_conformers: Number of conformers to generate per molecule
            seed: Random seed for reproducibility
            n_timesteps: Number of diffusion timesteps (ETFlow)
            sampler_type: Sampling method ('ode' or 'sde')
            energy_minimize: Whether to minimize conformer energy
            energy_minimize_method: Force field to use ('UFF' or 'MMFF')

        Returns:
            Dictionary mapping SMILES to conformer coordinates
        """
        if isinstance(smiles, str):
            smiles = [smiles]

        self.logger.info(
            f"Generating {num_conformers} conformers for {len(smiles)} molecules"
        )

        # Try ETFlow first
        self._initialize_etflow()

        if self._etflow_initialized and self._conformer_generator:
            return self._generate_conformers_etflow(
                smiles,
                num_conformers,
                seed,
                n_timesteps,
                sampler_type,
                energy_minimize,
                energy_minimize_method,
            )
        else:
            return self._generate_conformers_rdkit(
                smiles,
                num_conformers,
                seed,
                energy_minimize,
                energy_minimize_method,
            )

    def _generate_conformers_etflow(
        self,
        smiles: list[str],
        num_conformers: int,
        seed: int,
        n_timesteps: int,
        sampler_type: str,
        energy_minimize: bool = False,
        energy_minimize_method: str = "UFF",
    ) -> dict[str, Chem.Mol]:
        """Generate conformers using ETFlow with character-based batching."""
        conformers = {}

        # Process each batch
        try:
            # Generate conformers for the entire batch at once
            conformers = self._conformer_generator.predict(
                smiles,
                num_samples=num_conformers,
                max_batch_size=num_conformers,
                n_timesteps=n_timesteps,
                seed=seed,
                device=self.device,
                sampler_type=sampler_type,
                as_mol=True,
            )

            for smi, mol in conformers.items():
                new_mol = Chem.Mol(mol)
                new_mol.RemoveAllConformers()
                for _, conf in enumerate(mol.GetConformers()):
                    new_mol.AddConformer(conf, assignId=True)
                conformers[smi] = new_mol

            if energy_minimize:
                for smi, mol in conformers.items():
                    self._optimize_conformers(mol, method=energy_minimize_method)

        except Exception as e:
            self.logger.error(
                f"Failed to generate conformers for smiles {batch_idx + 1}: {e}"
            )
            # Mark all SMILES in failed batch as None
            for smi in smiles:
                conformers[smi] = None

        return conformers

    def _generate_conformers_rdkit(
        self,
        smiles: list[str],
        num_conformers: int,
        seed: int,
        energy_minimize: bool,
        energy_minimize_method: str,
    ) -> dict[str, Chem.Mol]:
        """Generate conformers using RDKit as fallback."""
        self.logger.info("Using RDKit for conformer generation (fallback)")
        conformers = {}

        for smi in smiles:
            try:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    raise ValueError(f"Invalid SMILES: {smi}")

                mol = Chem.AddHs(mol)

                # Generate conformers
                confIds = AllChem.EmbedMultipleConfs(
                    mol,
                    numConfs=num_conformers,
                    randomSeed=seed,
                    useRandomCoords=True,
                    maxAttempts=100,
                )

                # Optimize if requested
                if energy_minimize:
                    self._optimize_conformers(mol, method=energy_minimize_method)

                conformers[smi] = mol

            except Exception as e:
                self.logger.error(f"Failed to generate conformers for {smi}: {e}")
                conformers[smi] = None

        return conformers

    def _optimize_conformers(self, mol: Chem.Mol, method: str = "UFF"):
        """Optimize conformers using specified force field."""
        if method.upper() == "UFF":
            for confId in range(mol.GetNumConformers()):
                AllChem.UFFOptimizeMolecule(mol, confId=confId)
        elif method.upper() == "MMFF":
            for confId in range(mol.GetNumConformers()):
                AllChem.MMFFOptimizeMolecule(mol, confId=confId)
        else:
            raise ValueError(f"Unsupported energy minimization method: {method}")

    def _save_conformers_to_sdf(
        self,
        smi2mols: dict[str, Chem.Mol],
        output_path: str | Path,
    ) -> list[str]:
        """Save conformers to SDF file."""
        result_paths = []
        for mol_idx, (smi, mol) in enumerate(smi2mols.items()):
            if mol is None:
                self.logger.warning(f"Skipping invalid SMILES: {smi}")
                continue

            output_path = Path(output_path)
            for conf_idx in range(mol.GetNumConformers()):
                file_name = str(output_path / f"mol_{mol_idx}_conf_{conf_idx}.sdf")
                mol.SetProp("SMILES", smi)
                writer = Chem.SDWriter(file_name)
                writer.write(mol, confId=conf_idx)
                writer.close()
                result_paths.append(file_name)

        self.logger.info(f"Saved {len(result_paths)} conformers to SDF files")
        return result_paths

    def prepare_docking_grid(
        self,
        center: list[float] | None = None,
        size: list[float] | None = None,
        reference_ligand: str | None = None,
        padding: float = 5.0,
        output_path: str | None = None,
    ) -> dict[str, float]:
        """Prepare docking grid configuration.

        Args:
            center: Center coordinates [x, y, z]
            size: Box size [x, y, z]
            reference_ligand: Path to reference ligand for automatic box generation
            padding: Padding around reference ligand
            output_path: Optional path to save grid configuration

        Returns:
            Dictionary with grid configuration
        """
        if reference_ligand and Path(reference_ligand).exists():
            center = self._extract_ligand_center(reference_ligand)
            if size is None:
                size = self._estimate_box_size(reference_ligand, padding)
        elif center is None:
            raise ValueError(
                "Either center coordinates or reference_ligand must be provided"
            )

        if size is None:
            size = [20.0, 20.0, 20.0]

        grid_config = {
            "center_x": center[0],
            "center_y": center[1],
            "center_z": center[2],
            "size_x": size[0],
            "size_y": size[1],
            "size_z": size[2],
        }

        if output_path:
            with open(output_path, "w") as f:
                json.dump(grid_config, f, indent=2)
            self.logger.info(f"Saved docking grid to {output_path}")

        return grid_config

    def _extract_ligand_center(
        self, ligand_file: str, use_com: bool = True
    ) -> list[float]:
        """Extract center coordinates from reference ligand."""
        ligand_path = Path(ligand_file)
        ext = ligand_path.suffix.lower()

        mol = None
        if ext in [".sdf", ".mol"]:
            supp = Chem.SDMolSupplier(str(ligand_path))
            mol = next(iter(supp), None)
        elif ext == ".mol2":
            mol = Chem.MolFromMol2File(str(ligand_path))
        elif ext == ".pdb":
            mol = Chem.MolFromPDBFile(str(ligand_path))
        else:
            raise ValueError(f"Unsupported file format: {ext}")

        if mol is None:
            raise ValueError(f"Failed to load molecule from {ligand_file}")

        conf = mol.GetConformer()
        coords = conf.GetPositions()

        if use_com:
            masses = np.array([atom.GetMass() for atom in mol.GetAtoms()])
            center = np.average(coords, axis=0, weights=masses)
        else:
            center = np.mean(coords, axis=0)

        return center.tolist()

    def _estimate_box_size(self, ligand_file: str, padding: float) -> list[float]:
        """Estimate box size from ligand dimensions."""
        ligand_path = Path(ligand_file)
        ext = ligand_path.suffix.lower()

        mol = None
        if ext in [".sdf", ".mol"]:
            supp = Chem.SDMolSupplier(str(ligand_path))
            mol = next(iter(supp), None)
        else:
            mol = Chem.MolFromMol2File(str(ligand_path)) if ext == ".mol2" else None

        if mol is None:
            return [25.0, 25.0, 25.0]  # Default size

        conf = mol.GetConformer()
        coords = conf.GetPositions()

        min_coords = np.min(coords, axis=0)
        max_coords = np.max(coords, axis=0)
        dimensions = max_coords - min_coords

        size = (np.abs(dimensions) + 2 * padding).tolist()
        return size

    def dock_batch_one2many(
        self,
        protein_file: str,
        ligand_sdfs: list[str],
        output_dir: str | Path,
        center: list[float] | None = None,
        size: list[float] | None = None,
        reference_ligand: str | None = None,
        steric_clash_fix: bool = True,
    ) -> list[dict[str, Any]]:
        """Perform batch docking of multiple ligands to a single protein using batch_one2many mode.

        This function can either generate conformers on-the-fly or use pre-generated conformers
        for efficiency when docking the same ligands to multiple targets.

        Args:
            protein_file: Path to protein PDB file
            ligand_sdfs: List of Path to ligand SDF files
            output_dir: Output directory for results
            num_conformers: Number of conformers to generate per ligand
            center: Docking box center [x, y, z]
            size: Docking box size [x, y, z]
            reference_ligand: Reference ligand for box definition
            steric_clash_fix: Apply UniMol's built-in steric clash fixing

        Returns:
            List of dictionaries with docking results for each ligand
        """
        self.logger.info(
            f"Starting batch docking: {protein_file} with {len(ligand_sdfs)} ligands"
        )

        # Ensure output directory exists
        if isinstance(output_dir, str):
            output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create temporary directory
        temp_dir = tempfile.mkdtemp(prefix="dock_batch_")
        self.logger.info(f"Temporary directory created: {temp_dir}")

        try:
            # Prepare docking grid
            grid_config = self.prepare_docking_grid(
                center=center, size=size, reference_ligand=reference_ligand
            )
            grid_file = Path(temp_dir) / "grid.json"
            with open(grid_file, "w") as f:
                json.dump(grid_config, f)

            # Save grid configs for each ligand (UniMol expects one per ligand)
            grid_files = [grid_file for _ in range(len(ligand_sdfs))]
            ligand_names = [Path(ligand_sdf).stem for ligand_sdf in ligand_sdfs]

            # Initialize UniMol if available
            self._initialize_unimol()

            # For batch_one2many, UniMol expects lists of inputs
            lmdb_name = self._docking_engine.preprocess(
                input_protein=protein_file,
                input_ligand=ligand_sdfs,
                input_docking_grid=grid_files,
                output_ligand_name="batch",
                output_ligand_dir=str(output_dir),
            )

            pkt_data_path = str(
                self.base_dir
                / "external/Uni-Mol/unimol_docking_v2/example_data/dict_pkt.txt"
            )
            mol_data_path = str(
                self.base_dir
                / "external/Uni-Mol/unimol_docking_v2/example_data/dict_mol.txt"
            )
            script_path = str(
                self.base_dir / "external/Uni-Mol/unimol_docking_v2/unimol/infer.py"
            )
            user_dir = str(self.base_dir / "external/Uni-Mol/unimol_docking_v2/unimol")

            shutil.copy2(pkt_data_path, str(output_dir))
            shutil.copy2(mol_data_path, str(output_dir))
            cmd = [
                "python",
                script_path,
                f"--user-dir {user_dir} {str(output_dir.resolve())}",
                f"--valid-subset {lmdb_name}",
                f"--results-path {str(output_dir.resolve())}",
                f"--num-workers {self.num_workers}",
                "--ddp-backend=c10d",
                "--batch-size 20",
                "--task docking_pose_v2",
                "--loss docking_pose_v2",
                "--arch docking_pose_v2",
                f"--conf-size {str(self._docking_engine.conf_size)}",
                "--dist-threshold 8.0",
                "--recycling 4",
                f"--path {self._docking_engine.model_dir}",
                "--fp16",
                "--fp16-init-scale 4",
                "--fp16-scale-window 256",
                "--log-interval 50",
                "--log-format simple",
                "--required-batch-size-multiple 1",
            ]
            subprocess.run(" ".join(cmd), shell=True)
            pkl_file = output_dir / f"{lmdb_name}.pkl"
            lmdb_file = output_dir / f"{lmdb_name}.lmdb"

            output_sdfs = self._docking_engine.postprocess(
                str(pkl_file),
                str(lmdb_file),
                [f"docked_{Path(ligand_sdf).stem}" for ligand_sdf in ligand_sdfs],
                str(output_dir),
                ligand_sdfs,
                protein_file,
            )

            # Process results
            results = []
            if not isinstance(output_sdfs, list):
                output_sdfs = [output_sdfs]

            for i, (ligand_input, output_sdf) in enumerate(
                zip(ligand_sdfs, output_sdfs)
            ):
                ligand_name = ligand_names[i]

                # Extract scores
                scores = self._extract_scores_from_sdf(output_sdf) if output_sdf else {}

                result = {
                    "ligand_input": ligand_input,
                    "ligand_name": ligand_name,
                    "output_sdf": output_sdf,
                    "scores": scores,
                    "n_poses": len(scores) - 1 if "best_score" in scores else 0,
                    "best_score": scores.get("best_score", None),
                    "method": "unimol-dock2-batch",
                    "clash_fix_method": "unimol-6tsr" if steric_clash_fix else None,
                }
                results.append(result)

                self.logger.info(
                    f"  Ligand {i + 1}/{len(ligand_sdfs)}: {ligand_name} - "
                    f"Best score: {result['best_score']}"
                )

            return results

        except Exception as e:
            import traceback

            self.logger.error(f"Batch docking failed: {e}")
            self.logger.error(traceback.format_exc())
            return []

        finally:
            # Cleanup temporary directory
            if self.cleanup_temp and Path(temp_dir).exists():
                shutil.rmtree(temp_dir)

    def _extract_scores_from_sdf(self, sdf: str) -> dict[str, float]:
        """Extract docking scores from SDF file."""
        scores = {}

        try:
            supplier = Chem.SDMolSupplier(str(sdf))
            for i, mol in enumerate(supplier):
                if mol is None:
                    continue

                # Try different score property names
                score = None
                for prop_name in ["docking_score", "affinity", "energy", "score"]:
                    if mol.HasProp(prop_name):
                        score = float(mol.GetProp(prop_name))
                        break

                if score is not None:
                    scores[f"pose_{i}"] = score

            if scores:
                scores["best_score"] = min(scores.values())
            else:
                self.logger.warning(f"No scores found in {sdf}")
                scores["best_score"] = 0.0

        except Exception as e:
            self.logger.error(f"Failed to extract scores from {sdf}: {e}")
            scores["best_score"] = 0.0

        return scores

    def extract_binding_scores(
        self, docking_results: dict | list[dict]
    ) -> pd.DataFrame:
        """Extract and organize binding scores from docking results.

        Args:
            docking_results: Single result or list of docking results

        Returns:
            DataFrame with organized scores
        """
        if isinstance(docking_results, dict):
            docking_results = [docking_results]

        data = []
        for i, result in enumerate(docking_results):
            if "error" in result:
                continue

            scores = result.get("scores", {})
            best_score = scores.get("best_score", None)

            # Extract all pose scores
            pose_scores = {k: v for k, v in scores.items() if k.startswith("pose_")}

            data.append(
                {
                    "index": i,
                    "best_score": best_score,
                    "n_poses": result.get("n_poses", 0),
                    "method": result.get("method", "unknown"),
                    "output_file": result.get("output_sdf", None),
                    **pose_scores,
                }
            )

        df = pd.DataFrame(data)
        if not df.empty:
            df = df.sort_values("best_score")

        return df

    def _clear_cache(self):
        torch.cuda.empty_cache()

    def pipeline_from_json(
        self,
        json_file: str | Path,
        ligand_smiles_list: list[str],
        output_base_dir: str | Path = "docking_results",
        num_conformers: int = 10,
        save_summary: bool = True,
        energy_minimize: bool = False,
    ) -> list[dict[str, Any]]:
        """Run batch docking pipeline using batch_one2many for multiple ligands against proteins.

        Optimized to generate conformers once and reuse them across all protein targets.

        Args:
            json_file: Path to JSON file with pocket results
            ligand_smiles_list: List of SMILES strings to dock
            output_base_dir: Base directory for all output
            num_conformers: Number of conformers to generate
            save_summary: Save summary CSV file
            energy_minimize: Whether to minimize conformer energy

        Returns:
            List of docking results for all protein-ligand combinations
        """
        # Load pocket results
        with open(json_file) as f:
            pocket_data = json.load(f)

        output_base = Path(output_base_dir)
        output_base.mkdir(parents=True, exist_ok=True)

        all_results = []
        summary_data = []

        # Step 1: Pre-generate conformers for all ligands ONCE
        self.logger.info(
            f"Pre-generating conformers for {len(ligand_smiles_list)} ligands..."
        )
        self.logger.info(
            f"This will save time by reusing conformers across {len(pocket_data)} protein targets"
        )

        # Generate all conformers in batch
        all_conformers = self.generate_conformers(
            ligand_smiles_list,
            num_conformers=num_conformers,
            energy_minimize=energy_minimize,
        )
        self.logger.info(f"Generated conformers for {len(all_conformers)} ligands")
        self._clear_cache()

        # Create a persistent temp directory for conformers and save them
        conformer_dir = output_base / "conformers"
        conformer_dir.mkdir(parents=True, exist_ok=True)
        conformer_paths: list[str] = self._save_conformers_to_sdf(
            all_conformers, output_path=conformer_dir
        )

        # Step 2: Process each pocket entry using batch_one2many with pre-generated conformers
        for i, pocket in enumerate(pocket_data):
            gene_name = pocket["gene_name"]
            pdb_id = pocket["pdb_id"]
            reference_ligand_name = pocket["ligand_name"]
            protein_file = pocket["protein_path"]
            reference_ligand_file = pocket["ligand_path"]

            self.logger.info(
                f"\nProcessing pocket {i + 1}/{len(pocket_data)}: {gene_name} ({pdb_id}-{reference_ligand_name})"
            )

            # Check if files exist
            if not Path(protein_file).exists():
                self.logger.error(f"Protein file not found: {protein_file}")
                continue
            if not Path(reference_ligand_file).exists():
                self.logger.error(
                    f"Reference ligand file not found: {reference_ligand_file}"
                )
                continue

            # Create output directory for this pocket
            pocket_output_dir = (
                output_base / gene_name / f"{pdb_id}-{reference_ligand_name}"
            )
            pocket_output_dir.mkdir(parents=True, exist_ok=True)

            self.logger.info(
                f"  Running batch_one2many docking for {len(ligand_smiles_list)} ligands "
                f"(using pre-generated conformers)..."
            )

            try:
                # Use batch_one2many with pre-generated conformers
                batch_results = self.dock_batch_one2many(
                    protein_file=protein_file,
                    ligand_sdfs=conformer_paths,
                    output_dir=pocket_output_dir,
                    reference_ligand=reference_ligand_file,
                    steric_clash_fix=True,  # Use UniMol's built-in clash fixing
                )

                # Process batch results
                for j, result in enumerate(batch_results):
                    ligand_id = f"ligand_{j + 1}"
                    smiles = ligand_smiles_list[j]

                    # Add metadata
                    result.update(
                        {
                            "gene_name": gene_name,
                            "pdb_id": pdb_id,
                            "reference_ligand_name": reference_ligand_name,
                            "reference_ligand_file": reference_ligand_file,
                            "protein_file": protein_file,
                            "ligand_smiles": smiles,
                            "ligand_id": ligand_id,
                            "pocket_index": i,
                            "ligand_index": j,
                            "pipeline_complete": "error" not in result,
                        }
                    )

                    all_results.append(result)

                    # Prepare summary data
                    if result.get("pipeline_complete"):
                        summary_data.append(
                            {
                                "gene_name": gene_name,
                                "pdb_id": pdb_id,
                                "reference_ligand": reference_ligand_name,
                                "ligand_id": ligand_id,
                                "ligand_smiles": smiles,
                                "best_score": result.get("best_score"),
                                "num_poses": result.get("n_poses"),
                                "protein_file": protein_file,
                                "reference_ligand_file": reference_ligand_file,
                                "docked_sdf": result.get("output_sdf"),
                                "method": result.get("method", "unimol-dock2-batch"),
                            }
                        )

            except Exception as e:
                self.logger.error(
                    f"Failed batch docking for {gene_name} ({pdb_id}): {e}"
                )
                # Add error entries for all ligands in this batch
                for j, smiles in enumerate(ligand_smiles_list):
                    all_results.append(
                        {
                            "gene_name": gene_name,
                            "pdb_id": pdb_id,
                            "reference_ligand_name": reference_ligand_name,
                            "ligand_smiles": smiles,
                            "ligand_id": f"ligand_{j + 1}",
                            "error": str(e),
                            "pocket_index": i,
                            "ligand_index": j,
                            "pipeline_complete": False,
                        }
                    )

        # Save summary if requested
        if save_summary and summary_data:
            # Save detailed results as JSON
            results_file = output_base / "docking_results.json"
            with open(results_file, "w") as f:
                json.dump(all_results, f, indent=2, default=str)
            self.logger.info(f"Saved detailed results to {results_file}")

        self.logger.info(
            f"\nCompleted docking for {len(ligand_smiles_list)} ligands against {len(pocket_data)} pockets"
        )
        self.logger.info(
            f"Total successful dockings: {len(summary_data)}/{len(ligand_smiles_list) * len(pocket_data)}"
        )

        return all_results


if __name__ == "__main__":
    # Test the toolkit
    import argparse

    parser = argparse.ArgumentParser(
        description="DockingToolkit - Molecular Docking Pipeline"
    )
    # Batch docking from JSON mode
    parser.add_argument(
        "--json",
        type=str,
        default="pocket_results.json",
        help="Path to pocket results JSON file",
    )
    parser.add_argument(
        "--ligands", type=str, nargs="+", required=True, help="SMILES strings to dock"
    )
    parser.add_argument(
        "--ligands-file", type=str, help="File containing SMILES strings (one per line)"
    )
    parser.add_argument(
        "--output", type=str, default="./docking_results", help="Output directory"
    )
    parser.add_argument(
        "--device", type=str, default="cuda", help="Device to use"
    )
    parser.add_argument(
        "--conformers", type=int, default=10, help="Number of conformers"
    )
    parser.add_argument(
        "--minimize",
        action="store_true",
        help="Whether to minimize conformer energy using UFF",
    )

    args = parser.parse_args()

    # Initialize toolkit
    toolkit = DockingToolkit(
        base_dir=os.path.dirname(os.path.abspath(__file__)), device=args.device
    )

    # Batch docking mode using JSON
    print("Running batch docking from JSON file...")
    print(f"JSON file: {args.json}")

    # Collect ligands from arguments or file
    ligand_smiles_list = []

    if args.ligands_file:
        print(f"Reading ligands from file: {args.ligands_file}")
        with open(args.ligands_file) as f:
            ligand_smiles_list = [line.strip() for line in f if line.strip()]
    else:
        ligand_smiles_list = args.ligands

    print(f"Number of ligands to dock: {len(ligand_smiles_list)}")
    print(
        "Sample ligands:",
        ligand_smiles_list[:3]
        if len(ligand_smiles_list) > 3
        else ligand_smiles_list,
    )

    # Run batch docking
    results = toolkit.pipeline_from_json(
        json_file=args.json,
        ligand_smiles_list=ligand_smiles_list,
        output_base_dir=args.output,
        num_conformers=args.conformers,
        save_summary=True,
        energy_minimize=args.minimize,
    )
