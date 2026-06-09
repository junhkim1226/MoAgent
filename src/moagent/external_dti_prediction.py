import os
import json
import sys
import shutil
import argparse
import random
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from collections import Counter
import concurrent.futures
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

from .dti_toolkit import DTIExternalRunner
from .paths import package_dir, project_root

CODE_DIR = package_dir()
BASE_DIR = project_root()

def resolve_dti_python(cli_value: Optional[str] = None) -> Optional[str]:
    """Resolve the path to the Python interpreter for DeepDTAGen."""
    env_python = os.environ.get("DEEPDTAGEN_PYTHON")
    if cli_value:
        candidate = cli_value
    elif env_python:
        candidate = env_python
    else:
        structured_path = BASE_DIR / "external" / "codes" / "DeepDTAGen" / ".venv" / "bin" / "python"
        if not structured_path.exists():
            return sys.executable # Fallback to current interpreter if structured path doesn't exist
        candidate = str(structured_path)

    candidate = os.path.expanduser(candidate)
    if os.path.isabs(candidate):
        return candidate
    resolved = shutil.which(candidate)
    return resolved or candidate

def predict_dti(smiles: str, targets: List[str], runner: DTIExternalRunner) -> Dict[str, float]:
    """
    Predict DTI affinities for a given SMILES and a list of targets.
    """
    if not smiles or not targets:
        return {}
    
    try:
        predictions, _ = runner.predict(
            smiles=smiles,
            targets=targets,
            compound_name="external_query"
        )
        return predictions if predictions else {}
    except Exception as e:
        print(f"Error during DTI prediction for {smiles}: {e}", file=sys.stderr)
        return {}



def main():
    parser = argparse.ArgumentParser(description="External DTI Prediction and Analysis")
    parser.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Device to run DTI model on")
    parser.add_argument("--num_compounds", type=int, default=10, help="Number of compounds to process")

    parser.add_argument("--max_workers", type=int, default=4, help="Maximum number of parallel workers")
    args = parser.parse_args()

    # 1. Setup DTI Runner
    python_path = resolve_dti_python()
    if not python_path:
        print("Error: Could not resolve Python path for DeepDTAGen.")
        return
        
    script_path = str(CODE_DIR / "dti_toolkit.py")
    
    print(f"Using Python: {python_path}")
    print(f"Using Device: {args.device}")
    
    runner = DTIExternalRunner(
        base_dir=str(BASE_DIR),
        python_path=python_path,
        script_path=script_path,
        model_name="bindingdb",
        device=args.device,
        verbose=False
    )
    
    # 2. Load drug_target.json
    json_path = BASE_DIR / "data" / "drug_target_example.json"
    if not json_path.exists():
        print(f"Error: {json_path} not found.")
        return

    with open(json_path, "r") as f:
        drug_target_data = json.load(f)
    
    # Limit compounds for processing
    compounds_to_process = list(drug_target_data.keys())[:args.num_compounds]
    subset_data = {s: drug_target_data[s] for s in compounds_to_process}
    
    print(f"Processing {len(subset_data)} compounds (limit: {args.num_compounds})")
    
    # 4. Run predictions
    all_results = []
    
    def process_compound(smiles):
        compound_data = subset_data[smiles]
        pos_targets = compound_data.get('positive', [])
        neg_targets = compound_data.get('negative', [])
        
        print(f"Predicting for SMILES: {smiles[:30]}... (Pos: {len(pos_targets)}, Neg: {len(neg_targets)})")
        
        results = []
        # Predict Positive
        pos_preds = predict_dti(smiles, pos_targets, runner)
        for target, affinity in pos_preds.items():
            results.append({
                "smiles": smiles,
                "target": target,
                "affinity": affinity,
                "label": "Positive (MoA)"
            })
            
        # Predict Negative
        neg_preds = predict_dti(smiles, neg_targets, runner)
        for target, affinity in neg_preds.items():
            results.append({
                "smiles": smiles,
                "target": target,
                "affinity": affinity,
                "label": "Negative"
            })
        return results

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        future_to_smiles = {executor.submit(process_compound, smiles): smiles for smiles in compounds_to_process}
        for future in concurrent.futures.as_completed(future_to_smiles):
            try:
                all_results.extend(future.result())
            except Exception as exc:
                smiles = future_to_smiles[future]
                print(f"SMILES {smiles[:30]} generated an exception: {exc}")
            
    if not all_results:
        print("No predictions were generated.")
        return
    
    df = pd.DataFrame(all_results)
    print("\nPrediction Summary Statistics by Label:")
    print(df.groupby("label")["affinity"].describe())
    
    # 5. Visualize distribution comparison
    plt.figure(figsize=(12, 7))
    sns.histplot(data=df, x="affinity", hue="label", kde=True, element="step", palette="viridis")
    plt.title(f"Comparison of Predicted DTI Affinities: MoA vs Non-MoA")
    plt.xlabel("Predicted Affinity")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.3)
    
    output_plot = BASE_DIR / "dti_distribution.png"
    plt.savefig(output_plot)
    print(f"\nComparison plot saved to {output_plot}")

    # 6. Visualize normalized distribution (Drug-wise Z-score)
    # Calculate Z-score for each drug to normalize baseline differences
    df['normalized_affinity'] = df.groupby('smiles')['affinity'].transform(lambda x: (x - x.mean()) / (x.std() + 1e-8))
    
    plt.figure(figsize=(12, 7))
    sns.histplot(data=df, x="normalized_affinity", hue="label", kde=True, element="step", palette="viridis")
    plt.title("Comparison of Normalized DTI Affinities (Z-score per Drug): MoA vs Non-MoA")
    plt.xlabel("Normalized Affinity (Z-score)")
    plt.ylabel("Frequency")
    plt.grid(axis='y', alpha=0.3)
    
    output_plot_norm = BASE_DIR / "dti_distribution_normalized.png"
    plt.savefig(output_plot_norm)
    print(f"Normalized comparison plot saved to {output_plot_norm}")
    
    # Save results to JSON for reference
    output_json = BASE_DIR / "dti_predictions.json"
    with open(output_json, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"Full results saved to {output_json}")

if __name__ == "__main__":
    main()
