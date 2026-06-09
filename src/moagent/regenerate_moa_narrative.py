"""
Regenerate MoA Narrative from existing log files.

This script reads the ranked targets from a previous MoAgent run and regenerates
the MoA narrative using the DrugBank-style prompt (same as naive_llm.py).

Usage:
    python regenerate_moa_narrative.py --log_dir <path_to_log_directory>
    python regenerate_moa_narrative.py --log_dir <parent_dir> --batch
"""

import argparse
import os
import json
import re
import csv
from pathlib import Path
from typing import Dict, List, Optional, Any
from glob import glob

from termcolor import colored

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from .bizrouter_llm import BizRouterLLM


# =============================================================================
# Utility Functions
# =============================================================================


def parse_json_response(response) -> Optional[Dict]:
    """Parse JSON from LLM response."""
    content = response.content if hasattr(response, "content") else str(response)
    match = re.search(r"```(?:json)?\s*([\s\S]*?)```", content)
    json_str = match.group(1).strip() if match else content.strip()

    try:
        return json.loads(json_str)
    except json.JSONDecodeError:
        print(colored(f"Warning: Failed to parse JSON", "yellow"))
        return None


def format_json(data: Any) -> str:
    """Format data as JSON code block."""
    if data is None:
        return "null"
    return json.dumps(data, indent=2, ensure_ascii=False)


def load_json_file(path: str) -> Optional[Dict]:
    """Load JSON file safely."""
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception as e:
        print(colored(f"  Warning: Failed to load {path}: {e}", "yellow"))
        return None


def load_ranked_targets_from_md(path: str) -> List[Dict]:
    """Load ranked targets from P5_report_ranked_targets.md (CSV format)."""
    if not os.path.exists(path):
        return []
    
    try:
        targets = []
        with open(path, "r") as f:
            reader = csv.DictReader(f)
            for row in reader:
                targets.append({
                    "rank": int(row.get("rank", 0)),
                    "gene_symbol": row.get("gene_symbol", ""),
                    "source": row.get("source", ""),
                    "rationale": row.get("rationale", "")
                })
        return targets
    except Exception as e:
        print(colored(f"  Warning: Failed to load {path}: {e}", "yellow"))
        return []


# =============================================================================
# Refined MoA Narrative Prompt (Same as naive_llm.py)
# =============================================================================


def generate_refined_moa_narrative_prompt(
    ranked_targets: List[Dict],
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate prompt for refined MoA narrative (same style as naive_llm.py).
    
    This prompt produces DrugBank-style narratives:
    - No specific evidence score mentions in narrative
    - Pure mechanism description
    - Assertive scientific tone
    """
    
    # Format ranked targets
    targets_str = format_json(ranked_targets)
    
    return f"""You are a drug discovery scientist writing a professional Mechanism of Action (MoA) narrative.

## Experimental Context
- **Drug Type**: {drug_type or 'Unknown'}
- **Cell Line**: {cell_id or 'Unknown'}
- **Dosage**: {dosage or 'Unknown'}
- **Exposure Time**: {time or 'Unknown'}

## Ranked Target Proteins
```json
{targets_str}
```

## Task
Based on the ranked target proteins and their rationales, write a DrugBank-style MoA narrative.

## DrugBank MoA Style Guidelines
1. **Concise but Informative**: 4-6 sentences
2. **Start with Primary Target**: "[Compound] acts by inhibiting/activating [primary target]..."
3. **Pure Mechanism Description**: Describe the biological mechanism directly. **Do NOT cite specific evidence sources** (e.g., "supported by structure", "score: 0.8") in the narrative.
4. **Biological Consequence**: "This leads to [downstream effect]..."
5. **Secondary Targets**: Mention related targets as "polypharmacological activity" if relevant.
6. **Tone**: Use assertive scientific tone (e.g., "acts as", "inhibits") rather than speculative language.

### Example (DrugBank style)
"This compound acts primarily as an inhibitor of PIK3CA (PI3K catalytic subunit alpha). By blocking PI3K signaling, it prevents activation of the AKT/mTOR pathway critical for cell proliferation. The compound also exhibits polypharmacological activity against related kinases MTOR and AKT1, suggesting broad modulation of the PI3K/AKT/mTOR axis. This multi-target inhibition results in significant anti-proliferative effects in cancer cells dependent on constitutive PI3K signaling."

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "moa_narrative": "Your DrugBank-style narrative here (4-6 sentences, NO numeric evidence)",
  "primary_target": "GENE",
  "secondary_targets": ["GENE1", "GENE2"],
  "mechanism_type": "inhibitor | activator | modulator | unknown",
  "affected_pathways": ["pathway1", "pathway2"],
  "confidence_level": "high | medium | low"
}}
```
"""


# =============================================================================
# Main Regeneration Function
# =============================================================================


def regenerate_narrative(log_dir: str, llm, verbose: bool = True) -> Optional[Dict]:
    """Regenerate MoA narrative from existing log files."""
    
    if verbose:
        print(colored(f"\n{'='*60}", "cyan"))
        print(colored(f"Regenerating MoA Narrative", "cyan"))
        print(colored(f"Log Directory: {log_dir}", "cyan"))
        print(colored(f"{'='*60}\n", "cyan"))
    
    # Load ranked targets from P5_report_ranked_targets.md
    ranked_targets_path = os.path.join(log_dir, "P5_report_ranked_targets.md")
    ranked_targets = load_ranked_targets_from_md(ranked_targets_path)
    
    if not ranked_targets:
        print(colored(f"  Error: No ranked targets found in {ranked_targets_path}", "red"))
        return None
    
    if verbose:
        print(colored(f"  Loaded {len(ranked_targets)} ranked targets", "green"))
        for t in ranked_targets[:5]:
            print(colored(f"    {t['rank']}. {t['gene_symbol']} ({t['source']})", "cyan"))
        if len(ranked_targets) > 5:
            print(colored(f"    ... and {len(ranked_targets) - 5} more", "cyan"))
    
    # Load experimental context
    exp_ctx_path = os.path.join(log_dir, "P1_perception_experimental_context.json")
    exp_ctx = load_json_file(exp_ctx_path)
    drug_type = exp_ctx.get("drug_type") if exp_ctx else None
    cell_id = exp_ctx.get("cell_id") if exp_ctx else None
    dosage = exp_ctx.get("dosage") if exp_ctx else None
    time = exp_ctx.get("time") if exp_ctx else None
    
    if verbose:
        print(colored(f"  Drug Type: {drug_type or 'Unknown'}", "cyan"))
        print(colored(f"  Cell Line: {cell_id or 'Unknown'}", "cyan"))
    
    # Generate prompt
    if verbose:
        print(colored("\n=== Generating Refined MoA Narrative ===", "cyan"))
    
    prompt = generate_refined_moa_narrative_prompt(
        ranked_targets=ranked_targets,
        drug_type=drug_type,
        cell_id=cell_id,
        dosage=dosage,
        time=time,
    )
    
    # Invoke LLM
    if verbose:
        print(colored("  Invoking LLM...", "green"))
    
    response = llm.invoke(prompt)
    result = parse_json_response(response)
    
    if result is None:
        print(colored("  Error: Failed to parse LLM response", "red"))
        response_content = response.content if hasattr(response, "content") else str(response)
        debug_path = os.path.join(log_dir, "Refined_P5_debug_response.txt")
        with open(debug_path, "w") as f:
            f.write(response_content)
        print(colored(f"  Debug output saved to: {debug_path}", "yellow"))
        return None
    
    # Save results
    narrative_path = os.path.join(log_dir, "Refined_P5_report_moa_narrative.md")
    with open(narrative_path, "w") as f:
        f.write(result.get("moa_narrative", ""))
    
    full_json_path = os.path.join(log_dir, "Refined_P5_report_moa_narrative_full.json")
    with open(full_json_path, "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    
    # Save prompt for reference
    prompt_path = os.path.join(log_dir, "prompts", "refined_moa_narrative.txt")
    os.makedirs(os.path.dirname(prompt_path), exist_ok=True)
    with open(prompt_path, "w") as f:
        f.write("=== PROMPT ===\n\n")
        f.write(prompt)
        f.write("\n\n=== RESPONSE ===\n\n")
        response_content = response.content if hasattr(response, "content") else str(response)
        f.write(response_content)
    
    if verbose:
        print(colored(f"\n=== Results Saved ===", "green"))
        print(colored(f"  Narrative: {narrative_path}", "cyan"))
        print(colored(f"  Full JSON: {full_json_path}", "cyan"))
        
        print(colored(f"\n{'='*60}", "cyan"))
        print(colored("Refined MoA Narrative:", "cyan"))
        print(colored(f"{'='*60}", "cyan"))
        print(result.get("moa_narrative", "No narrative generated."))
    
    return result


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    parser = argparse.ArgumentParser(
        description="Regenerate MoA Narrative from existing log files"
    )
    
    parser.add_argument(
        "--log_dir",
        required=True,
        help="Path to log directory containing P5_report_ranked_targets.md"
    )
    
    parser.add_argument(
        "--llm_provider",
        default="bizrouter",
        choices=["openai", "google", "bizrouter"],
        help="LLM provider (default: bizrouter)"
    )
    parser.add_argument(
        "--model",
        default="openai/gpt-4.1-mini",
        help="Model name (default: gpt-4o)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="LLM temperature (default: 0.0)"
    )
    parser.add_argument(
        "--bizrouter_api_key",
        type=str,
        default=None,
        help="BizRouter API key (can also use BIZROUTER_API_KEY env var)"
    )
    
    parser.add_argument(
        "--batch",
        action="store_true",
        help="Process all subdirectories in log_dir"
    )
    
    args = parser.parse_args()
    
    # Initialize LLM
    if args.llm_provider == "openai":
        llm = ChatOpenAI(model=args.model, temperature=args.temperature)
    elif args.llm_provider == "google":
        llm = ChatGoogleGenerativeAI(model=args.model, temperature=args.temperature)
    elif args.llm_provider == "bizrouter":
        api_key = args.bizrouter_api_key or os.environ.get("BIZROUTER_API_KEY")
        llm = BizRouterLLM(model=args.model, temperature=args.temperature, api_key=api_key)
    else:
        raise ValueError(f"Unknown LLM provider: {args.llm_provider}")
    
    if args.batch:
        subdirs = [
            os.path.join(args.log_dir, d)
            for d in os.listdir(args.log_dir)
            if os.path.isdir(os.path.join(args.log_dir, d))
        ]
        
        print(colored(f"Batch processing {len(subdirs)} directories...", "cyan"))
        
        success_count = 0
        for subdir in subdirs:
            if os.path.exists(os.path.join(subdir, "P5_report_ranked_targets.md")):
                result = regenerate_narrative(subdir, llm, verbose=False)
                if result:
                    success_count += 1
                    print(colored(f"  [OK] {os.path.basename(subdir)}", "green"))
                else:
                    print(colored(f"  [FAIL] {os.path.basename(subdir)}", "red"))
            else:
                print(colored(f"  [SKIP] {os.path.basename(subdir)}", "yellow"))
        
        print(colored(f"\nProcessed {success_count}/{len(subdirs)} directories", "cyan"))
    else:
        regenerate_narrative(args.log_dir, llm)


if __name__ == "__main__":
    main()
