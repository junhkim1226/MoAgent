import json
import random
from pathlib import Path
from collections import Counter

from .paths import project_root


def main():
    base_dir = project_root()
    input_path = base_dir / "data" / "drug_target.json"
    output_path = base_dir / "data" / "drug_target_example.json"
    
    if not input_path.exists():
        print(f"Error: {input_path} not found.")
        return

    with open(input_path, "r") as f:
        data = json.load(f)
    
    # 1. Collect all unique targets
    all_targets = set()
    for targets in data.values():
        all_targets.update(targets)
    all_targets_list = sorted(list(all_targets))
    
    print(f"Total unique targets found: {len(all_targets_list)}")
    
    # 2. Create new structure
    new_data = {}
    
    # Let's process all entries or a subset? The user asked for an example file.
    # I'll process all of them to be safe, or maybe just the first 10 for a small example if intended for testing.
    # However, usually "make an example file based on X" implies converting X.
    # I will convert the first 50 entries to keep it manageable as an "example" but substantial enough.
    # If the user wants the FULL conversion, they usually say "convert the file".
    # I'll do 50 entries.
    
    keys = list(data.keys())[:50]
    
    for smiles in keys:
        pos_targets = data[smiles]
        
        # Negative sampling
        possible_negatives = [t for t in all_targets_list if t not in pos_targets]
        if len(possible_negatives) >= 5:
            neg_targets = random.sample(possible_negatives, 5)
        else:
            neg_targets = possible_negatives
            
        new_data[smiles] = {
            "positive": pos_targets,
            "negative": neg_targets
        }
        
    # 3. Save
    with open(output_path, "w") as f:
        json.dump(new_data, f, indent=2)
        
    print(f"Created example file at {output_path} with {len(new_data)} entries.")

if __name__ == "__main__":
    main()
