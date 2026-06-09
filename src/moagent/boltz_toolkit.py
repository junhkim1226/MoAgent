"""
Minimal Boltz Toolkit for structure prediction of protein-ligand complexes.

This module provides a streamlined interface for protein-ligand complex prediction
using Boltz-1 for structure modeling and direct UniProt sequence fetching.
"""

import json
import logging
import shutil
import subprocess
from pathlib import Path
from typing import Any
import yaml
import pandas as pd


class MinimalBoltzToolkit:
    """A minimal toolkit for protein-ligand complex prediction using Boltz-1."""

    def __init__(
        self,
        base_dir: str = ".",
        device: str = "cuda",
        boltz_cache_dir: str | None = None,
        recycling_steps: int = 3,
        diffusion_samples: int = 5,
        sampling_steps: int = 200,
        use_msa_server: bool = True,
        use_potentials: bool = True,
        prediction_timeout: int = 1800,
        log_level: str = "INFO",
    ):
        """Initialize the MinimalBoltzToolkit.

        Args:
            base_dir: Base directory for data and models
            device: Device to use ('cuda', 'cuda:0', 'cuda:1', or 'cpu')
            boltz_cache_dir: Cache directory for Boltz models
            recycling_steps: Number of recycling steps for refinement (default: 3)
            diffusion_samples: Number of structure samples to generate
            sampling_steps: Number of diffusion sampling steps (default: 200)
            use_msa_server: Whether to use MSA server for sequence alignment
            use_potentials: Whether to use inference-time potentials (FK steering) for better physical plausibility
            prediction_timeout: Timeout for predictions in seconds
            log_level: Logging level (DEBUG, INFO, WARNING, ERROR)
        """
        self.base_dir = Path(base_dir)
        self.device = (
            device if device in ["cpu"] or device.startswith("cuda") else "cuda"
        )

        # Setup logging
        self.logger = logging.getLogger(__name__)
        self.logger.setLevel(getattr(logging, log_level))

        if not self.logger.handlers:
            handler = logging.StreamHandler()
            handler.setLevel(getattr(logging, log_level))
            formatter = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)

        # Boltz configuration
        self.boltz_cache_dir = boltz_cache_dir or self.base_dir / "cache" / "boltz"
        self.recycling_steps = recycling_steps
        self.diffusion_samples = diffusion_samples
        self.sampling_steps = sampling_steps
        self.use_msa_server = use_msa_server
        self.use_potentials = use_potentials
        self.prediction_timeout = prediction_timeout

        # Optional parser for downstream structure validation. Keep this lazy so
        # selecting the Boltz provider does not require Biopython in the core env.
        try:
            from Bio.PDB import PDBParser

            self.pdb_parser = PDBParser(QUIET=True)
        except ImportError:
            self.pdb_parser = None

        self.logger.info(f"MinimalBoltzToolkit initialized with device: {self.device}")

    def _get_uniprot_id_direct(
        self, gene_name: str, organism_id: str = "9606"
    ) -> str | None:
        """Resolve a UniProt accession through the UniProt REST API."""
        import requests

        search_url = "https://rest.uniprot.org/uniprotkb/search"
        queries = [
            f"(gene_exact:{gene_name}) AND (organism_id:{organism_id}) AND (reviewed:true)",
            f"(gene:{gene_name}) AND (organism_id:{organism_id}) AND (reviewed:true)",
        ]
        for query in queries:
            response = requests.get(
                search_url,
                params={
                    "query": query,
                    "fields": "accession",
                    "format": "json",
                    "size": 1,
                },
                timeout=30,
            )
            response.raise_for_status()
            results = response.json().get("results", [])
            if results:
                accession = results[0].get("primaryAccession")
                if accession:
                    return accession
        return None

    def fetch_protein_sequence(
        self, gene_name: str, organism_id: str = "9606"
    ) -> str | None:
        """Fetch protein FASTA sequence from UniProt.

        Args:
            gene_name: Gene symbol (e.g., 'EGFR')
            organism_id: NCBI taxonomy ID (default: 9606 for human)

        Returns:
            Protein sequence string or None if not found
        """
        try:
            uniprot_id = self._get_uniprot_id_direct(gene_name, organism_id)
            if not uniprot_id:
                self.logger.error(f"No UniProt ID found for {gene_name}")
                return None

            # Fetch protein sequence from UniProt
            import requests

            url = f"https://rest.uniprot.org/uniprotkb/{uniprot_id}.fasta"
            response = requests.get(url, timeout=30)
            response.raise_for_status()

            # Parse FASTA
            lines = response.text.strip().split("\n")
            sequence = "".join(lines[1:])  # Skip header line

            self.logger.info(
                f"Fetched sequence for {gene_name} ({uniprot_id}): {len(sequence)} residues"
            )
            return sequence

        except Exception as e:
            self.logger.error(f"Failed to fetch sequence for {gene_name}: {e}")
            return None

    def _generate_boltz_yaml(
        self,
        protein_sequence: str,
        ligand_smiles: str,
        output_path: Path,
        chain_id: str = "A",
        ligand_chain_id: str = "B",
    ) -> Path:
        """Generate Boltz YAML input file for protein-ligand complex.

        Args:
            protein_sequence: Protein amino acid sequence
            ligand_smiles: SMILES string for the ligand
            output_path: Path to save YAML file
            chain_id: Chain ID for protein
            ligand_chain_id: Chain ID for ligand

        Returns:
            Path to generated YAML file
        """
        yaml_data = {
            "sequences": [
                {"protein": {"id": chain_id, "sequence": protein_sequence}},
                {"ligand": {"id": ligand_chain_id, "smiles": ligand_smiles}},
            ],
            "properties": [{"affinity": {"binder": ligand_chain_id}}],
        }

        # Write YAML file
        with open(output_path, "w") as f:
            yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

        self.logger.debug(f"Generated Boltz YAML at {output_path}")
        return output_path

    def _run_boltz_prediction(
        self, yaml_path: Path, output_dir: Path
    ) -> dict[str, Any]:
        """Run Boltz prediction via subprocess.

        Args:
            yaml_path: Path to input YAML file
            output_dir: Output directory for results

        Returns:
            Dictionary with prediction results
        """
        output_dir.mkdir(parents=True, exist_ok=True)

        # Construct Boltz command
        cmd = [
            "boltz",
            "predict",
            str(yaml_path),
            "--out_dir",
            str(output_dir),
            "--recycling_steps",
            str(self.recycling_steps),
            "--diffusion_samples",
            str(self.diffusion_samples),
            "--sampling_steps",
            str(self.sampling_steps),
        ]

        # Add optional flags
        if self.use_msa_server:
            cmd.append("--use_msa_server")

        if self.use_potentials:
            cmd.append("--use_potentials")

        if self.boltz_cache_dir:
            cmd.extend(["--cache", str(self.boltz_cache_dir)])

        # Add device selection
        if self.device.startswith("cuda"):
            cmd.extend(["--accelerator", "gpu"])
            if ":" in self.device:
                device_num = self.device.split(":")[1]
                cmd.extend(["--devices", device_num])
        elif self.device == "cpu":
            cmd.extend(["--accelerator", "cpu"])

        self.logger.info(f"Running Boltz command: {' '.join(cmd)}")

        try:
            # Run Boltz prediction
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=self.prediction_timeout,
            )

            if result.returncode != 0:
                self.logger.error(f"Boltz prediction failed: {result.stderr}")
                return {"error": f"Process failed with code {result.returncode}"}

            # Parse output files
            return self._parse_boltz_output(output_dir)

        except subprocess.TimeoutExpired:
            self.logger.error(
                f"Boltz prediction timed out after {self.prediction_timeout} seconds"
            )
            return {"error": "timeout"}
        except Exception as e:
            self.logger.error(f"Unexpected error running Boltz: {e}")
            return {"error": str(e)}

    def _parse_boltz_output(self, output_dir: Path) -> dict[str, Any]:
        """Parse Boltz output files.

        Args:
            output_dir: Directory containing Boltz output

        Returns:
            Dictionary with parsed results
        """
        results = {
            "structures": [],
            "confidence_metrics": {},
            "output_dir": str(output_dir),
        }

        # Look for output PDB files
        pdb_files = list(output_dir.glob("*.pdb"))
        for pdb_file in pdb_files:
            results["structures"].append(str(pdb_file))

        # Look for confidence/metrics JSON files
        json_files = list(output_dir.glob("*.json"))
        for json_file in json_files:
            try:
                with open(json_file) as f:
                    data = json.load(f)
                    if "confidence" in str(json_file).lower():
                        results["confidence_metrics"] = data
                    elif "affinity" in data:
                        results["affinity_prediction"] = data
            except Exception as e:
                self.logger.warning(f"Failed to parse JSON file {json_file}: {e}")

        self.logger.info(f"Found {len(results['structures'])} predicted structures")
        return results

    def predict_from_gene(
        self,
        gene_name: str,
        ligand_smiles: str,
        output_dir: str,
        organism_id: str = "9606",
    ) -> dict[str, Any]:
        """Predict protein-ligand complex structure from gene name and SMILES.

        Args:
            gene_name: Gene symbol (e.g., 'EGFR')
            ligand_smiles: SMILES string for the ligand
            output_dir: Output directory for results
            organism_id: NCBI taxonomy ID (default: 9606 for human)

        Returns:
            Dictionary with prediction results
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Fetch protein sequence
        self.logger.info(f"Fetching sequence for {gene_name}")
        protein_sequence = self.fetch_protein_sequence(gene_name, organism_id)

        if not protein_sequence:
            return {"error": f"Failed to fetch sequence for {gene_name}"}

        # Generate YAML input
        yaml_path = output_dir / "input.yaml"
        self._generate_boltz_yaml(
            protein_sequence=protein_sequence,
            ligand_smiles=ligand_smiles,
            output_path=yaml_path,
        )

        # Run Boltz prediction
        results = self._run_boltz_prediction(
            yaml_path=yaml_path,
            output_dir=output_dir,
        )

        # Add metadata to results
        results["gene_name"] = gene_name
        results["ligand_smiles"] = ligand_smiles
        results["protein_sequence_length"] = len(protein_sequence)

        return results

    def predict_from_protein_dict(
        self,
        protein_dict_path: str,
        output_base_dir: str = "./output_dir",
        save_summary: bool = True,
        filter_targets: str = "all",  # "all", "true", or "explored"
    ) -> list[dict[str, Any]]:
        """Run predictions from protein_dict.json file.

        Args:
            protein_dict_path: Path to protein_dict.json
            output_base_dir: Base directory for output (default: ./output_dir)
            save_summary: Save summary CSV file
            filter_targets: Which targets to predict ("all", "true", or "explored")

        Returns:
            List of prediction results
        """
        # Load protein dictionary
        with open(protein_dict_path) as f:
            protein_dict = json.load(f)

        output_base = Path(output_base_dir)
        output_base.mkdir(parents=True, exist_ok=True)

        all_results = []
        summary_data = []
        total_predictions = 0

        # Process each drug
        for smiles, drug_info in protein_dict.items():
            drug_name = drug_info["name"]

            # Determine which targets to use
            targets = []
            if filter_targets in ["all", "true"]:
                targets.extend(drug_info.get("true_target", []))
            if filter_targets in ["all", "explored"]:
                explored = drug_info.get("explored_targets", [])
                # Add explored targets not already in true targets
                for target in explored:
                    if target not in targets:
                        targets.append(target)

            # Process each target
            for gene_name in targets:
                total_predictions += 1

                self.logger.info(
                    f"\nProcessing {total_predictions}: {gene_name}-{drug_name}"
                )

                # Create output directory with GENE-DRUG format
                prediction_output_dir = output_base / f"{gene_name}-{drug_name}"

                try:
                    # Run prediction
                    result = self.predict_from_gene(
                        gene_name=gene_name,
                        ligand_smiles=smiles,
                        output_dir=prediction_output_dir,
                    )

                    # Add metadata
                    result["drug_name"] = drug_name
                    result["is_true_target"] = gene_name in drug_info.get(
                        "true_target", []
                    )
                    result["pipeline_complete"] = "error" not in result

                    all_results.append(result)

                    # Prepare summary data
                    if result.get("pipeline_complete"):
                        summary_entry = {
                            "gene_name": gene_name,
                            "drug_name": drug_name,
                            "smiles": smiles,
                            "is_true_target": result["is_true_target"],
                            "num_structures": len(result.get("structures", [])),
                            "output_dir": str(prediction_output_dir),
                            "method": "boltz-1",
                        }

                        if "confidence_metrics" in result:
                            summary_entry["confidence"] = result["confidence_metrics"]

                        summary_data.append(summary_entry)

                except Exception as e:
                    self.logger.error(
                        f"Failed prediction for {gene_name}-{drug_name}: {e}"
                    )
                    all_results.append(
                        {
                            "gene_name": gene_name,
                            "drug_name": drug_name,
                            "smiles": smiles,
                            "is_true_target": gene_name
                            in drug_info.get("true_target", []),
                            "error": str(e),
                            "pipeline_complete": False,
                        }
                    )

        # Save summary if requested
        if save_summary and summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_file = output_base / "boltz_summary.csv"
            summary_df.to_csv(summary_file, index=False)
            self.logger.info(f"Saved summary to {summary_file}")

        self.logger.info(
            f"\nCompleted predictions: {len(summary_data)}/{total_predictions} successful"
        )

        # Generate final summary JSON using summarize_results
        self.logger.info("\nGenerating final summary of all results...")
        final_summary = self.summarize_results(
            results_dir=output_base, output_file=output_base / "boltz_summary.json"
        )
        self.logger.info(f"Final summary saved to {output_base / 'boltz_summary.json'}")

        return all_results

    @staticmethod
    def summarize_results(
        results_dir: str | Path, output_file: str | None = None
    ) -> dict[str, dict[str, list[dict[str, Any]]]]:
        """Summarize affinity and structure prediction results from output directory.

        Args:
            results_dir: Directory containing prediction results (with GENE-DRUG subdirs)
            output_file: Optional path to save JSON summary

        Returns:
            Dictionary with format: {drug: {GENE: [{affinity, predicted_structure}, ...]}}
        """
        results_dir = Path(results_dir)
        summary = {}

        # Find all prediction directories (GENE-DRUG format)
        prediction_dirs = [d for d in results_dir.iterdir() if d.is_dir()]

        for pred_dir in prediction_dirs:
            # Parse GENE-DRUG directory name
            dir_name = pred_dir.name
            if "-" not in dir_name:
                continue

            # Split by last hyphen to handle drug names with hyphens
            parts = dir_name.rsplit("-", 1)
            if len(parts) != 2:
                continue

            gene_name, drug_name = parts

            # Initialize drug entry if not exists
            if drug_name not in summary:
                summary[drug_name] = {}

            # Initialize gene list if not exists
            if gene_name not in summary[drug_name]:
                summary[drug_name][gene_name] = []

            pred_dir = pred_dir / "boltz_results_input/predictions/input/"

            # Look for structure and affinity data
            structures = list(pred_dir.glob("input_model_*.cif"))
            structures = sorted(structures, key=lambda x: int(x.stem.split("_")[-1]))

            # Check for JSON files with affinity/confidence data
            affinity_data = None
            affinity_file = pred_dir / "affinity_input.json"
            if not affinity_file.exists():
                continue
            with open(affinity_file) as f:
                data = json.load(f)
                affinity_data = data.get("affinity_pred_value")

            # Create entry for each predicted structure
            if structures:
                for struct_file in structures:
                    entry = {
                        "predicted_structure": str(struct_file),
                        "affinity": affinity_data,
                    }

                    idx = struct_file.stem.split("_")[-1]
                    confidence_file = pred_dir / f"confidence_input_model_{idx}.json"
                    with open(confidence_file) as f:
                        confidence_data = json.load(f)
                        entry["confidence"] = confidence_data

                    summary[drug_name][gene_name].append(entry)
            else:
                # No structures found, still record attempt
                summary[drug_name][gene_name].append(
                    {
                        "predicted_structure": None,
                        "affinity": None,
                        "confidence": None,
                        "error": "No structures generated",
                    }
                )

        # Save to file if requested
        if output_file:
            with open(output_file, "w") as f:
                json.dump(summary, f, indent=2)

        return summary

    def batch_predict_genes(
        self,
        gene_drug_pairs: list[dict[str, str]],
        output_base_dir: str = "boltz_results",
        save_summary: bool = True,
    ) -> list[dict[str, Any]]:
        """Run batch predictions for multiple gene-drug pairs.

        Args:
            gene_drug_pairs: List of dicts with 'gene_name' and 'smiles' keys
            output_base_dir: Base directory for all output
            save_summary: Save summary CSV file

        Returns:
            List of prediction results
        """
        output_base = Path(output_base_dir)
        output_base.mkdir(parents=True, exist_ok=True)

        all_results = []
        summary_data = []

        for i, pair in enumerate(gene_drug_pairs, 1):
            gene_name = pair["gene_name"]
            smiles = pair["smiles"]
            drug_name = pair.get("drug_name", f"compound_{i}")

            self.logger.info(
                f"\nProcessing {i}/{len(gene_drug_pairs)}: {gene_name} with {drug_name}"
            )

            # Create output directory
            prediction_output_dir = output_base / gene_name / drug_name

            try:
                # Run prediction
                result = self.predict_from_gene(
                    gene_name=gene_name,
                    ligand_smiles=smiles,
                    output_dir=prediction_output_dir,
                )

                # Add metadata
                result["drug_name"] = drug_name
                result["pair_index"] = i - 1
                result["pipeline_complete"] = "error" not in result

                all_results.append(result)

                # Prepare summary data
                if result.get("pipeline_complete"):
                    summary_entry = {
                        "gene_name": gene_name,
                        "drug_name": drug_name,
                        "smiles": smiles,
                        "num_structures": len(result.get("structures", [])),
                        "output_dir": str(prediction_output_dir),
                        "method": "boltz-1",
                    }

                    if "confidence_metrics" in result:
                        summary_entry["confidence"] = result["confidence_metrics"]

                    summary_data.append(summary_entry)

            except Exception as e:
                self.logger.error(
                    f"Failed prediction for {gene_name} with {drug_name}: {e}"
                )
                all_results.append(
                    {
                        "gene_name": gene_name,
                        "drug_name": drug_name,
                        "smiles": smiles,
                        "error": str(e),
                        "pair_index": i - 1,
                        "pipeline_complete": False,
                    }
                )

        # Save summary if requested
        if save_summary and summary_data:
            summary_df = pd.DataFrame(summary_data)
            summary_file = output_base / "boltz_summary.csv"
            summary_df.to_csv(summary_file, index=False)
            self.logger.info(f"Saved summary to {summary_file}")

        self.logger.info(
            f"\nCompleted predictions: {len(summary_data)}/{len(gene_drug_pairs)} successful"
        )

        # Generate final summary JSON using summarize_results
        self.logger.info("\nGenerating final summary of all results...")
        final_summary = self.summarize_results(
            results_dir=output_base, output_file=output_base / "boltz_summary.json"
        )
        self.logger.info(f"Final summary saved to {output_base / 'boltz_summary.json'}")

        return all_results


class BoltzExternalRunner:
    """MoAgent-compatible runner for optional Boltz protein-ligand predictions.

    Boltz is much heavier than BindingDB or DeepDTAGen, so this runner is only
    constructed when the user explicitly selects the ``boltz`` DTI provider.
    It exposes the same predict() shape as the other DTI providers but records
    Boltz affinity values separately because they are not guaranteed to be on the
    same pIC50 scale as BindingDB/DeepDTAGen.
    """

    def __init__(
        self,
        base_dir: str,
        device: str = "cpu",
        cache_dir: str | None = None,
        recycling_steps: int = 3,
        diffusion_samples: int = 1,
        sampling_steps: int = 50,
        use_msa_server: bool = False,
        use_potentials: bool = True,
        prediction_timeout: int = 1800,
        max_targets: int = 3,
    ):
        self.base_dir = Path(base_dir)
        self.device = device
        self.cache_dir = cache_dir
        self.recycling_steps = recycling_steps
        self.diffusion_samples = diffusion_samples
        self.sampling_steps = sampling_steps
        self.use_msa_server = use_msa_server
        self.use_potentials = use_potentials
        self.prediction_timeout = prediction_timeout
        self.max_targets = max_targets

    def is_available(self) -> bool:
        return shutil.which("boltz") is not None

    def predict(
        self,
        smiles: str,
        targets: list[str],
        compound_name: str | None = None,
        true_targets: list[str] | None = None,
        output_dir: str | None = None,
        output_tag: str | None = None,
    ) -> tuple[dict[str, float] | None, dict[str, Any] | None]:
        if not smiles or not targets:
            return None, None

        unique_targets = [target for target in dict.fromkeys(targets) if target]
        selected_targets = unique_targets
        skipped_targets: list[str] = []
        if self.max_targets and self.max_targets > 0:
            selected_targets = unique_targets[: self.max_targets]
            skipped_targets = unique_targets[self.max_targets :]

        payload: dict[str, Any] = {
            "source": "boltz",
            "scores_are_pic50": False,
            "name": compound_name or "query",
            "smiles": smiles,
            "true_target": true_targets or [],
            "selected_targets": selected_targets,
            "skipped_targets": skipped_targets,
            "predictions": {smiles: {"explored_targets": {}}},
            "results": {},
        }

        if not self.is_available():
            payload["status"] = "unavailable"
            payload["error"] = "boltz executable not found on PATH"
            return None, payload

        if not selected_targets:
            payload["status"] = "skipped"
            payload["error"] = "no targets selected for Boltz prediction"
            return None, payload

        output_base = Path(output_dir) if output_dir else self.base_dir / "cache" / "boltz_runs"
        if output_tag:
            output_base = output_base / f"boltz_{output_tag}"
        output_base.mkdir(parents=True, exist_ok=True)

        toolkit = MinimalBoltzToolkit(
            base_dir=str(self.base_dir),
            device=self.device,
            boltz_cache_dir=self.cache_dir,
            recycling_steps=self.recycling_steps,
            diffusion_samples=self.diffusion_samples,
            sampling_steps=self.sampling_steps,
            use_msa_server=self.use_msa_server,
            use_potentials=self.use_potentials,
            prediction_timeout=self.prediction_timeout,
        )

        predictions: dict[str, float] = {}
        for target in selected_targets:
            target_output_dir = output_base / target
            try:
                result = toolkit.predict_from_gene(
                    gene_name=target,
                    ligand_smiles=smiles,
                    output_dir=str(target_output_dir),
                )
                payload["results"][target] = result
                affinity = self._extract_affinity_value(result)
                if affinity is not None:
                    predictions[target] = affinity
            except Exception as exc:
                payload["results"][target] = {"error": str(exc)}

        payload["predictions"][smiles]["explored_targets"] = predictions
        payload["status"] = "ok" if predictions else "no_numeric_affinity"
        return (predictions or None), payload

    @staticmethod
    def _extract_affinity_value(result: dict[str, Any]) -> float | None:
        candidates: list[Any] = []
        for key in (
            "affinity",
            "affinity_pred_value",
            "predicted_affinity",
            "binding_affinity",
        ):
            if key in result:
                candidates.append(result[key])

        affinity_prediction = result.get("affinity_prediction")
        if isinstance(affinity_prediction, dict):
            for key in (
                "affinity",
                "affinity_pred_value",
                "predicted_affinity",
                "binding_affinity",
            ):
                if key in affinity_prediction:
                    candidates.append(affinity_prediction[key])

        for value in candidates:
            if isinstance(value, dict):
                for nested in value.values():
                    try:
                        return float(nested)
                    except (TypeError, ValueError):
                        continue
            try:
                return float(value)
            except (TypeError, ValueError):
                continue
        return None


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Minimal BoltzToolkit - Direct gene-to-structure prediction"
    )

    # Mode selection
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--protein-dict",
        type=str,
        help="Path to protein_dict.json file for batch processing",
    )
    mode_group.add_argument(
        "--gene",
        type=str,
        help="Gene name for single prediction (e.g., 'EGFR')",
    )

    # Single mode arguments
    parser.add_argument(
        "--smiles",
        type=str,
        help="SMILES string of the ligand (required for single mode)",
    )

    # Batch mode arguments
    parser.add_argument(
        "--filter-targets",
        type=str,
        choices=["all", "true", "explored"],
        default="all",
        help="Which targets to predict from protein_dict (default: all)",
    )

    # Common arguments
    parser.add_argument(
        "--output",
        type=str,
        default="./output_dir",
        help="Output directory (default: ./output_dir)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda or cpu)",
    )
    parser.add_argument(
        "--recycling-steps",
        type=int,
        default=3,
        help="Number of recycling steps (default: 3)",
    )
    parser.add_argument(
        "--sampling-steps",
        type=int,
        default=200,
        help="Number of sampling steps (default: 200)",
    )
    parser.add_argument(
        "--diffusion-samples",
        type=int,
        default=5,
        help="Number of diffusion samples (default: 5)",
    )
    parser.add_argument(
        "--no-msa",
        action="store_true",
        help="Disable MSA server for faster predictions",
    )
    parser.add_argument(
        "--no-potentials",
        action="store_true",
        help="Disable inference-time potentials (FK steering) for faster but less physically accurate predictions",
    )

    args = parser.parse_args()

    # Initialize toolkit with specified parameters
    toolkit = MinimalBoltzToolkit(
        device=args.device,
        use_msa_server=not args.no_msa,
        use_potentials=not args.no_potentials,
        recycling_steps=args.recycling_steps,
        sampling_steps=args.sampling_steps,
        diffusion_samples=args.diffusion_samples,
    )

    if args.protein_dict:
        # Batch mode with protein_dict.json
        print(f"Processing protein dictionary: {args.protein_dict}")
        print(f"Filter targets: {args.filter_targets}")
        print(f"Output directory: {args.output}")
        print(f"Recycling steps: {args.recycling_steps}")
        print(f"Sampling steps: {args.sampling_steps}")
        print(f"Inference potentials (FK steering): {not args.no_potentials}")
        print()

        results = toolkit.predict_from_protein_dict(
            protein_dict_path=args.protein_dict,
            output_base_dir=args.output,
            filter_targets=args.filter_targets,
            save_summary=True,
        )

        successful = sum(1 for r in results if r.get("pipeline_complete"))
        print(f"\nCompleted: {successful}/{len(results)} predictions successful")

        # Generate final summary
        print("\nGenerating final summary...")
        summary = toolkit.summarize_results(
            results_dir=args.output,
            output_file=Path(args.output) / "boltz_summary.json",
        )
        print(f"Summary saved to {Path(args.output) / 'boltz_summary.json'}")

    elif args.gene:
        # Single prediction mode
        if not args.smiles:
            parser.error("--smiles is required when using --gene")

        print(f"Predicting structure for {args.gene} with ligand")
        print(f"SMILES: {args.smiles}")
        print(f"Recycling steps: {args.recycling_steps}")
        print(f"Sampling steps: {args.sampling_steps}")
        print(f"Inference potentials (FK steering): {not args.no_potentials}")

        # Run prediction
        results = toolkit.predict_from_gene(
            gene_name=args.gene,
            ligand_smiles=args.smiles,
            output_dir=f"{args.output}/{args.gene}-compound",
        )

        if results.get("pipeline_complete"):
            print("\nPrediction successful!")
            print(f"Structures saved to: {results['output_dir']}")
            print(f"Number of structures: {len(results.get('structures', []))}")
        else:
            print(f"\nPrediction failed: {results.get('error', 'Unknown error')}")

    else:
        parser.error("Either --protein-dict or --gene must be specified")
