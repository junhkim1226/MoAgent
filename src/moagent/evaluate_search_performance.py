
import os
import json
import pandas as pd
import numpy as np
from tqdm import tqdm
from sklearn.metrics import roc_auc_score, average_precision_score
from typing import List, Dict, Any, Tuple

from .lincs_toolkit import LINCSToolkit

# =============================================================================
# Constants
# =============================================================================

BASE_DIR = os.environ.get(
    "MOAGENT_BASE_DIR",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")),
)
DATA_DIR = os.path.join(BASE_DIR, 'data')
SPLIT_DIR = os.path.join(DATA_DIR, 'split')
LOG_DIR = os.path.join(BASE_DIR, 'log')
POS_NEG_FILE = os.path.join(LOG_DIR, '260122_pos_neg.json')

CELL_LINES = ['A549', 'MCF7', 'PC3']
# CELL_LINES = ['A549'] # For testing

# =============================================================================
# Metrics Functions
# =============================================================================

def calculate_metrics(
    ranked_genes: List[str],
    positive_genes: List[str],
    negative_genes: List[str]
) -> Dict[str, float]:
    """Calculate ranking metrics for a single query."""
    
    # Filter ranked genes to only those in positive or negative sets for AUROC
    # But for MRR/Hit@k, we usually consider the rank in the full list of candidates
    # However, here we might only care about the relative ranking of pos vs neg?
    # Standard IR metrics use the full ranked list.
    
    # 1. MRR (Mean Reciprocal Rank) of the first positive
    # Find rank of first positive gene
    first_pos_rank = float('inf')
    for rank, gene in enumerate(ranked_genes, 1):
        if gene in positive_genes:
            first_pos_rank = rank
            break
            
    mrr = 1.0 / first_pos_rank if first_pos_rank != float('inf') else 0.0
    
    # 2. Hit@K
    hit_10 = 1.0 if first_pos_rank <= 10 else 0.0
    hit_50 = 1.0 if first_pos_rank <= 50 else 0.0
    hit_100 = 1.0 if first_pos_rank <= 100 else 0.0
    
    # 3. AUROC
    # Construct y_true and y_score for genes present in ranked_genes
    # We assign score = -rank (higher rank index = lower score)
    y_true = []
    y_score = []
    
    # We only evaluate on genes that are in the ranked list AND (in pos or neg set)
    # Or should we consider all pos/neg genes?
    # If a positive gene is NOT in the ranked list, it's a miss (rank = infinity).
    # For AUROC, we usually need a fixed set of candidates.
    # Here, the ranked list IS the set of candidates returned by the search.
    
    found_pos = 0
    for i, gene in enumerate(ranked_genes):
        score = -i # Higher is better
        if gene in positive_genes:
            y_true.append(1)
            y_score.append(score)
            found_pos += 1
        elif gene in negative_genes:
            y_true.append(0)
            y_score.append(score)
            
    # If we have both classes, calculate AUROC
    if len(set(y_true)) > 1:
        auroc = roc_auc_score(y_true, y_score)
    else:
        auroc = np.nan
        
    # 4. AUPRC
    if len(set(y_true)) > 1:
        auprc = average_precision_score(y_true, y_score)
    else:
        auprc = np.nan

    # 5. Recall@K
    # Count positives in top K
    pos_in_top_10 = sum(1 for g in ranked_genes[:10] if g in positive_genes)
    pos_in_top_50 = sum(1 for g in ranked_genes[:50] if g in positive_genes)
    pos_in_top_100 = sum(1 for g in ranked_genes[:100] if g in positive_genes)
    
    total_pos = len(positive_genes)
    recall_10 = pos_in_top_10 / total_pos if total_pos > 0 else 0.0
    recall_50 = pos_in_top_50 / total_pos if total_pos > 0 else 0.0
    recall_100 = pos_in_top_100 / total_pos if total_pos > 0 else 0.0

    return {
        'mrr': mrr,
        'hit_10': hit_10,
        'hit_50': hit_50,
        'hit_100': hit_100,
        'auroc': auroc,
        'auprc': auprc,
        'recall_10': recall_10,
        'recall_50': recall_50,
        'recall_100': recall_100,
        'found_pos_count': found_pos,
        'total_pos_count': len(positive_genes)
    }

# =============================================================================
# Main Evaluation
# =============================================================================

def main(debug=False):
    print("Loading Ground Truth Data...")
    with open(POS_NEG_FILE, 'r') as f:
        pos_neg_data = json.load(f)
    
    # Create a mapping from SMILES to pos/neg genes
    # The JSON keys are SMILES
    smiles_to_ground_truth = pos_neg_data
    
    all_results = []
    
    for cell_id in CELL_LINES:
        print(f"\n{'='*60}")
        print(f"Evaluating Cell Line: {cell_id}")
        print(f"{'='*60}")
        
        # Initialize Toolkit for this cell line
        try:
            # Construct paths relative to BASE_DIR
            train_sample_path = f'data/clue.io/processed/{cell_id.lower()}_train_sample_id.txt'
            
            toolkit = LINCSToolkit(
                base_dir=BASE_DIR,
                cell_id=cell_id,
                train_sample_id_path=train_sample_path
            )
        except Exception as e:
            print(f"Skipping {cell_id}: Failed to initialize toolkit ({e})")
            continue
            
        # Load Test Data
        tsv_path = os.path.join(SPLIT_DIR, f'{cell_id}_test.tsv')
        if not os.path.exists(tsv_path):
            print(f"Skipping {cell_id}: Test file not found at {tsv_path}")
            continue
            
        test_df = pd.read_csv(tsv_path, sep='\t')
        
        if debug:
            print("DEBUG MODE: Processing only first 5 samples")
            test_df = test_df.head(3)
            
        print(f"Loaded {len(test_df)} test samples.")
        
        # Evaluate each sample
        for idx, row in tqdm(test_df.iterrows(), total=len(test_df), desc=f"Eval {cell_id}"):
            sample_id = row['sample_id']
            smiles = row['smiles']
            drug_name = row['perturbagen_name']
            
            if smiles not in smiles_to_ground_truth:
                # Try canonicalizing or checking if key exists
                # For now, skip if not exact match
                continue
                
            ground_truth = smiles_to_ground_truth[smiles]
            positive_genes = set(ground_truth.get('positive', []))
            negative_genes = set(ground_truth.get('negative', []))
            
            if not positive_genes:
                continue

            # Combine genes for targeted search
            target_genes_list = list(positive_genes.union(negative_genes))

            # -----------------------------------------------------------------
            # 1. Evaluate CRISPR (trt_xpr)
            # -----------------------------------------------------------------
            try:
                xpr_results = toolkit.find_similar_knockdown_signatures(
                    sample_id=sample_id,
                    similarity_method='cosine',
                    target_genes=target_genes_list,
                    max_signatures=None # Search all
                )
                # Deduplicate by 'cmap_name' (keep first/highest similarity)
                xpr_results = xpr_results.drop_duplicates(subset='cmap_name', keep='first')
                
                # Ranked genes are the 'cmap_name' column
                xpr_ranked_genes = xpr_results['cmap_name'].tolist()
                
                xpr_metrics = calculate_metrics(xpr_ranked_genes, list(positive_genes), list(negative_genes))
                xpr_metrics['perturbation'] = 'CRISPR'
                
                debug_file = f"debug/debug_xpr_{sample_id}.csv"
                xpr_results.to_csv(debug_file, index=False)
                print(f"  [DEBUG] Saved CRISPR results to {debug_file}")

            except Exception as e:
                # print(f"Error in CRISPR search for {sample_id}: {e}")
                xpr_metrics = {k: np.nan for k in ['mrr', 'hit_10', 'hit_50', 'hit_100', 'auroc', 'auprc', 'recall_10', 'recall_50', 'recall_100']}
                xpr_metrics['perturbation'] = 'CRISPR'

            # -----------------------------------------------------------------
            # 2. Evaluate shRNA (trt_sh)
            # -----------------------------------------------------------------
            try:
                sh_results = toolkit.find_similar_shrna_signatures(
                    sample_id=sample_id,
                    similarity_method='cosine',
                    target_genes=target_genes_list,
                    max_signatures=None # Search all
                )
                
                # Deduplicate by 'cmap_name' (keep first/highest similarity)
                sh_results = sh_results.drop_duplicates(subset='cmap_name', keep='first')
                
                # Ranked genes are the 'cmap_name' column
                sh_ranked_genes = sh_results['cmap_name'].tolist()
                
                sh_metrics = calculate_metrics(sh_ranked_genes, list(positive_genes), list(negative_genes))
                sh_metrics['perturbation'] = 'shRNA'
                
                debug_file = f"debug/debug_sh_{sample_id}.csv"
                sh_results.to_csv(debug_file, index=False)
                print(f"  [DEBUG] Saved shRNA results to {debug_file}")

            except Exception as e:
                # print(f"Error in shRNA search for {sample_id}: {e}")
                sh_metrics = {k: np.nan for k in ['mrr', 'hit_10', 'hit_50', 'hit_100', 'auroc', 'auprc', 'recall_10', 'recall_50', 'recall_100']}
                sh_metrics['perturbation'] = 'shRNA'
            
            # Store results
            base_info = {
                'cell_id': cell_id,
                'drug_name': drug_name,
                'sample_id': sample_id,
                'smiles': smiles
            }
            
            all_results.append({**base_info, **xpr_metrics})
            all_results.append({**base_info, **sh_metrics})
            
    # =========================================================================
    # Summary
    # =========================================================================
    
    if not all_results:
        print("No results generated.")
        return

    results_df = pd.DataFrame(all_results)
    
    # Save detailed results
    output_path = os.path.join(BASE_DIR, 'evaluation_results_full.csv')
    results_df.to_csv(output_path, index=False)
    print(f"\nDetailed results saved to {output_path}")
    
    # Group by Cell Line and Perturbation
    summary = results_df.groupby(['cell_id', 'perturbation'])[['mrr', 'hit_10', 'hit_50', 'auroc', 'auprc', 'recall_10', 'recall_50']].mean()
    
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    print(summary)
    
    # Save summary
    summary.to_csv(os.path.join(BASE_DIR, 'evaluation_summary.csv'))

if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='Evaluate search performance')
    parser.add_argument('--debug', action='store_true', help='Run in debug mode (process only first 5 samples)')
    args = parser.parse_args()
    
    main(debug=args.debug)
