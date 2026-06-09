"""
Naive LLM - Single GPT-based MoA Prediction (No Multi-Agent).

This module provides a simplified approach that uses a single GPT call
to predict drug targets and generate MoA narrative, bypassing the
multi-agent workflow of MoAgent.

Output format matches MoAgent's final output:
- Ranked targets CSV format
- DrugBank-style MoA narrative
"""

import argparse
import os
import json
import re
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Any

import pandas as pd
from termcolor import colored

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI

# Local toolkit imports
from .lincs_toolkit import LINCSToolkit
from .bizrouter_llm import BizRouterLLM
from .paths import project_root


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class NaiveLLMConfig:
    """Configuration for Naive LLM prediction."""
    
    # Evidence toggles
    use_structure_evidence: bool = True
    use_expression_evidence: bool = True
    use_pathway_evidence: bool = True
    use_deg_evidence: bool = True
    
    # Experimental context
    drug_type: Optional[str] = None
    deg_top_k: int = 50
    
    # Workflow settings
    max_results: int = 20
    temperature: float = 0.0
    exclude_genes: Optional[List[str]] = None
    
    # Logging
    logging_enabled: bool = False
    log_dir: str = "log"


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


def format_dataframe(
    df: pd.DataFrame,
    max_rows: int = 20,
    columns: Optional[List[str]] = None,
    index: bool = True
) -> str:
    """Format DataFrame for LLM prompt with controlled size."""
    if df is None or df.empty:
        return "No data available."
    
    subset = df.head(max_rows)
    if columns:
        subset = subset[[c for c in columns if c in subset.columns]]
    
    return subset.to_string(index=index)


def format_json(data: Any, title: Optional[str] = None) -> str:
    """Format data as JSON code block for prompt."""
    if data is None:
        text = "null"
    else:
        text = json.dumps(data, indent=2, ensure_ascii=False)
    
    if title:
        return f"**{title}:**\n```json\n{text}\n```"
    return f"```json\n{text}\n```"


# =============================================================================
# Naive LLM Prompt
# =============================================================================


def generate_naive_prediction_prompt(
    structure_df: Optional[pd.DataFrame],
    expression_df: Optional[pd.DataFrame],
    pathway_df: Optional[pd.DataFrame],
    deg_df: Optional[pd.DataFrame],
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate a single comprehensive prompt for naive LLM prediction.
    
    This prompt asks the LLM to directly predict ranked targets and
    generate MoA narrative in a single pass, without multi-agent workflow.
    """
    
    # Format evidence sections
    evidence_sections = []
    
    # Structure evidence
    if structure_df is not None and not structure_df.empty:
        struct_str = format_dataframe(
            structure_df.head(20),
            columns=['compound_name', 'tanimoto_similarity', 'target_genes']
        )
        evidence_sections.append(f"""### Structurally Similar Compounds (Tanimoto Similarity)
```
{struct_str}
```""")
    
    # Expression evidence
    if expression_df is not None and not expression_df.empty:
        expr_str = format_dataframe(
            expression_df.head(20),
            columns=['cmap_name', 'similarity', 'target_genes']
        )
        evidence_sections.append(f"""### Expression-Similar Compounds (Gene Expression Signatures)
```
{expr_str}
```""")
    
    # Pathway evidence
    if pathway_df is not None and not pathway_df.empty:
        pathway_str = format_dataframe(pathway_df.head(30), index=True)
        evidence_sections.append(f"""### Predicted Pathway Activities (PROGENy Scores)
```
{pathway_str}
```""")
    
    # DEG evidence
    if deg_df is not None and not deg_df.empty:
        up_genes = deg_df[deg_df['direction'] == 'UP']['gene_symbol'].tolist()
        down_genes = deg_df[deg_df['direction'] == 'DOWN']['gene_symbol'].tolist()
        up_str = ", ".join(up_genes[:30]) if up_genes else "None"
        down_str = ", ".join(down_genes[:30]) if down_genes else "None"
        evidence_sections.append(f"""### Differentially Expressed Genes
**UP-regulated (Top 30):** {up_str}

**DOWN-regulated (Top 30):** {down_str}""")
    
    evidence_text = "\n\n".join(evidence_sections) if evidence_sections else "No evidence available."
    
    # Experimental context
    exp_context = f"""## Experimental Context
- **Drug Type**: {drug_type or 'Unknown'}
- **Cell Line**: {cell_id or 'Unknown'}
- **Dosage**: {dosage or 'Unknown'}
- **Exposure Time**: {time or 'Unknown'}"""
    
    return f"""You are a drug discovery scientist predicting the Mechanism of Action (MoA) for a query compound.

{exp_context}

## Input Evidence
{evidence_text}

## Task
Analyze ALL available evidence and predict:
1. **Ranked list of target proteins** (most likely direct drug targets, max 50)
2. **DrugBank-style MoA narrative** (4-6 sentences describing mechanism)

## Analysis Guidelines

### Evidence Interpretation
1. **Structure Similarity**: Higher Tanimoto (>0.7) = strong target-sharing evidence
2. **Expression Similarity**: Higher score (>0.4) = phenotypic mimicry evidence
3. **Pathway Activity**: Negative scores = inhibition, Positive = activation
4. **DEG Patterns**: Use gene expression changes to infer affected pathways

### Target Prioritization
1. **Cross-modal consensus**: Targets supported by multiple evidence types rank highest
2. **Drug Type relevance**: Prioritize targets consistent with therapeutic class
3. **Inference from Evidences**: You may propose novel targets NOT explicitly listed in the evidence if strongly supported by:
   - Pathway logic (e.g., upstream regulators/kinases of observed DEGs or pathway activities)
   - Known pharmacological relationships (e.g., co-targeted proteins in the same signaling cascade)
   - Drug class knowledge (e.g., typical targets for the given therapeutic class)
   - Mark such inferred targets with evidence_types: ["inferred"] and explain the rationale clearly
4. **Druggable targets only**: Kinases, GPCRs, RTKs, Ion channels, Proteases, Nuclear receptors

### HUGO Gene Symbol Requirement
- All targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, KDR not VEGFR2, MTOR not mTOR).

### Confidence Scoring (0.0 - 1.0)
- **0.8-1.0**: Strong cross-modal consensus, high similarity scores
- **0.5-0.7**: Moderate evidence, 1-2 supporting evidence types
- **0.0-0.4**: Weak or single-source evidence

### DrugBank MoA Narrative - Required Flow (4 Steps)

**1. Primary Interaction**: Identify the drug as a specific class of inhibitor/modulator and name its most critical protein targets.
   - Example: "This compound acts as a potent multi-targeted receptor tyrosine kinase (RTK) inhibitor, targeting MAP2K1 and MAP2K2..."

**2. Polypharmacological Profile**: Describe the breadth of its target profile. List the key related receptors/kinases it affects.
   - Example: "It demonstrates broad polypharmacological activity against EGFR, BRAF, and related MAPK pathway kinases..."

**3. Pathway Modulation**: Explain the specific signaling axes disrupted by these interactions.
   - Example: "By antagonizing these kinases, it effectively blocks the RAS/RAF/MEK/ERK signaling cascade..."

**4. Phenotypic Outcome**: Conclude with the final therapeutic/cellular result.
   - Example: "This systematic inhibition results in the suppression of tumor cell proliferation and survival signaling."

### Additional MoA Guidelines
- **Concise**: 4-6 sentences total, following the 4-step flow
- **No Experimental Context**: Do NOT mention cell lines, dosage, or exposure time
- **No Evidence Scores**: Do NOT cite specific evidence sources in the narrative
- **Assertive Tone**: Use "acts as", "inhibits", "blocks" rather than speculative language

### Example (DrugBank style with 4-step flow)
"This compound acts as a potent multi-targeted receptor tyrosine kinase inhibitor, primarily targeting PDGFRB and KIT. It demonstrates broad polypharmacological activity against VEGFR2, FLT3, and CSF1R, indicating a wide kinase inhibition spectrum. By antagonizing these receptors, it effectively blocks signaling cascades involved in angiogenesis, tumor cell proliferation, and stromal support. This systematic inhibition results in the suppression of tumor growth, neovascularization, and metastatic progression."

## Output Format
Return ONLY a valid JSON object with the following structure:

```json
{{
  "ranked_targets": [
    {{
      "rank": 1,
      "gene_symbol": "HUGO_SYMBOL",
      "confidence": 0.95,
      "evidence_types": ["structure", "expression", "pathway"],
      "rationale": "High structural similarity (0.85) to known inhibitors. Expression profile matches. Pathway strongly suppressed."
    }},
    {{
      "rank": 2,
      "gene_symbol": "HUGO_SYMBOL2",
      "confidence": 0.75,
      "evidence_types": ["structure", "expression"],
      "rationale": "Moderate structural similarity. Target present in multiple similar compounds."
    }}
  ],
  "total_targets": 10,
  "moa_narrative": "Your DrugBank-style narrative following the 4-step flow (Primary Interaction → Polypharmacological Profile → Pathway Modulation → Phenotypic Outcome)",
  "target_genes": ["GENE1", "GENE2", "GENE3"],
  "mechanism_type": "inhibitor | activator | modulator | unknown",
  "affected_pathways": ["pathway1", "pathway2"],
  "confidence_level": "high | medium | low"
}}
```
"""


# =============================================================================
# NaiveLLM Class
# =============================================================================


class NaiveLLM:
    """Single GPT-based MoA prediction without multi-agent workflow."""
    
    def __init__(
        self,
        llm,
        lincs_toolkit: LINCSToolkit,
        config: NaiveLLMConfig,
    ):
        self.llm = llm
        self.lincs_toolkit = lincs_toolkit
        self.config = config
        self.log_path = None
        
        if config.logging_enabled:
            self.log_path = config.log_dir
    
    def _filter_excluded_genes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out excluded genes from similarity DataFrame."""
        if self.config.exclude_genes is None or len(self.config.exclude_genes) == 0:
            return df
        
        if df is None or df.empty or 'target_genes' not in df.columns:
            return df
        
        exclude_set = set(self.config.exclude_genes)
        
        def filter_genes(genes_list):
            try:
                if isinstance(genes_list, list):
                    filtered = [g for g in genes_list if g not in exclude_set]
                    return filtered
                return genes_list
            except:
                return genes_list
        
        df = df.copy()
        df['target_genes'] = df['target_genes'].apply(filter_genes)
        df = df[df['target_genes'].apply(lambda x: len(x)) > 0]
        
        print(colored(f"    (Filtered {len(exclude_set)} genes, kept {len(df)} compounds)", "yellow"))
        
        return df
    
    def gather_evidence(self, sample_id: str) -> Dict[str, Any]:
        """Gather all evidence for the query compound."""
        print(colored("=== Gathering Evidence ===", "cyan"))
        
        # Check for cached files in standard MoAgent log location
        safe_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', sample_id)[:80]
        cache_dir = os.path.join(self.config.log_dir, safe_id)
        
        if self.config.logging_enabled and os.path.exists(cache_dir):
            cache_files = {
                "experimental_context": "P1_perception_experimental_context.json",
                "structure_similarity": "P1_perception_structure_similarity.csv",
                "expression_similarity": "P1_perception_expression_similarity.csv",
                "pathway_activity": "P1_perception_pathway_activity.csv",
                "tf_activity": "P1_perception_tf_activity.csv",
                "deg_genes": "P1_perception_deg_genes.csv",
            }
            
            # Check if experimental_context exists (key indicator of cached run)
            exp_ctx_path = os.path.join(cache_dir, cache_files["experimental_context"])
            if os.path.exists(exp_ctx_path):
                print(colored("  [CACHE] Found cached evidence files, loading...", "yellow"))
                
                # Load experimental context
                with open(exp_ctx_path, "r") as f:
                    experimental_context = json.load(f)
                print(colored(f"    Loaded: {cache_files['experimental_context']}", "cyan"))
                
                # Load smiles from inst_info
                inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
                smiles = inst_row.get("smiles")
                
                # Load structure similarity
                struct_df = None
                struct_path = os.path.join(cache_dir, cache_files["structure_similarity"])
                if os.path.exists(struct_path):
                    struct_df = pd.read_csv(struct_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['structure_similarity']} ({len(struct_df)} rows)", "cyan"))
                
                # Load expression similarity
                expr_df = None
                expr_path = os.path.join(cache_dir, cache_files["expression_similarity"])
                if os.path.exists(expr_path):
                    expr_df = pd.read_csv(expr_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['expression_similarity']} ({len(expr_df)} rows)", "cyan"))
                
                # Load pathway activity
                pathway_df = None
                pathway_path = os.path.join(cache_dir, cache_files["pathway_activity"])
                if os.path.exists(pathway_path):
                    pathway_df = pd.read_csv(pathway_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['pathway_activity']} ({len(pathway_df)} rows)", "cyan"))
                
                # Load DEG genes
                deg_df = None
                deg_path = os.path.join(cache_dir, cache_files["deg_genes"])
                if os.path.exists(deg_path):
                    deg_df = pd.read_csv(deg_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['deg_genes']} ({len(deg_df)} rows)", "cyan"))
                
                print(colored("  [CACHE] All cached data loaded successfully", "green"))
                return {
                    "smiles": smiles,
                    "experimental_context": experimental_context,
                    "structure_df": struct_df,
                    "expression_df": expr_df,
                    "pathway_df": pathway_df,
                    "deg_df": deg_df,
                }

        # Get sample info
        inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
        smiles = inst_row.get("smiles")
        
        # Experimental context
        experimental_context = {
            "drug_type": self.config.drug_type,
            "cell_id": inst_row.get("cell_iname"),
            "dosage": f"{inst_row.get('pert_dose', 'N/A')} {inst_row.get('pert_dose_unit', '')}".strip(),
            "time": f"{inst_row.get('pert_time', 'N/A')} {inst_row.get('pert_time_unit', '')}".strip(),
        }
        print(colored(f"  Experimental Context: {experimental_context}", "cyan"))
        
        result = {
            "smiles": smiles,
            "experimental_context": experimental_context,
            "structure_df": None,
            "expression_df": None,
            "pathway_df": None,
            "deg_df": None,
        }
        
        # 1. Structural similarity
        if self.config.use_structure_evidence:
            print(colored("  - Finding structurally similar compounds...", "green"))
            try:
                struct_df = self.lincs_toolkit.find_similar_compounds_by_structure(
                    sample_id, top_n=100
                )
                if struct_df is not None:
                    struct_df = self._filter_excluded_genes(struct_df)
                    struct_df = struct_df.head(n=self.config.max_results)
                result["structure_df"] = struct_df
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        # 2. Expression similarity
        if self.config.use_expression_evidence:
            print(colored("  - Finding expression-similar compounds...", "green"))
            try:
                expr_df = self.lincs_toolkit.find_similar_compounds_by_signature(
                    sample_id, max_signatures=None
                )
                if expr_df is not None:
                    expr_df = expr_df.head(n=100)
                    expr_df = self._filter_excluded_genes(expr_df)
                    expr_df = expr_df.head(n=self.config.max_results)
                result["expression_df"] = expr_df
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        # 3. Pathway activity
        if self.config.use_pathway_evidence:
            print(colored("  - Predicting pathway activities...", "green"))
            try:
                pathway_df = self.lincs_toolkit.predict_pathway_activity(sample_id)
                result["pathway_df"] = pathway_df
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        # 4. DEG extraction
        if self.config.use_deg_evidence:
            print(colored("  - Extracting differentially expressed genes...", "green"))
            try:
                deg_df = self.lincs_toolkit.get_deg_genes(
                    sample_id, top_k=self.config.deg_top_k
                )
                result["deg_df"] = deg_df
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        return result
    
    def predict(self, sample_id: str) -> Dict[str, Any]:
        """Run naive LLM prediction for a sample.
        
        Returns:
            Dict with 'ranked_targets' (list) and 'moa_narrative' (str)
        """
        print(colored(f"\n{'='*60}", "cyan"))
        print(colored(f"Naive LLM Prediction for: {sample_id}", "cyan"))
        print(colored(f"{'='*60}\n", "cyan"))
        
        # Gather evidence
        evidence = self.gather_evidence(sample_id)
        exp_ctx = evidence["experimental_context"]
        
        # Generate prompt
        print(colored("\n=== Generating Prediction ===", "cyan"))
        prompt = generate_naive_prediction_prompt(
            structure_df=evidence["structure_df"],
            expression_df=evidence["expression_df"],
            pathway_df=evidence["pathway_df"],
            deg_df=evidence["deg_df"],
            drug_type=exp_ctx.get("drug_type"),
            cell_id=exp_ctx.get("cell_id"),
            dosage=exp_ctx.get("dosage"),
            time=exp_ctx.get("time"),
        )
        
        # Call LLM
        print(colored("  - Invoking LLM...", "green"))
        response = self.llm.invoke(prompt)
        response_content = response.content if hasattr(response, "content") else str(response)
        result = parse_json_response(response)
        
        if result is None:
            print(colored("  Error: Failed to parse LLM response", "red"))
            return {
                "ranked_targets": [],
                "moa_narrative": "Failed to generate prediction.",
                "error": "JSON parsing failed"
            }
        
        # Log if enabled
        # Log if enabled
        if self.config.logging_enabled:
            safe_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', sample_id)[:80]
            log_dir = os.path.join(self.config.log_dir, safe_id)
            prompts_dir = os.path.join(log_dir, "prompts")
            os.makedirs(prompts_dir, exist_ok=True)
            
            # Save prompt and response
            with open(os.path.join(prompts_dir, "001_naive_prediction.txt"), "w") as f:
                f.write("=== PROMPT ===\n\n")
                f.write(prompt)
                f.write("\n\n=== RESPONSE ===\n\n")
                f.write(response_content)
            
            # Save result
            with open(os.path.join(log_dir, "result.json"), "w") as f:
                json.dump(result, f, indent=2, ensure_ascii=False)
            
            print(colored(f"  [LOG] Saved to: {log_dir}", "cyan"))
        
        print(colored("\n=== Prediction Complete ===", "green"))
        print(colored(f"  Total targets: {result.get('total_targets', len(result.get('ranked_targets', [])))}", "cyan"))
        print(colored(f"  Target genes: {', '.join(result.get('target_genes', [])[:5])}", "cyan"))
        print(colored(f"  Confidence: {result.get('confidence_level', 'Unknown')}", "cyan"))
        
        return result
    
    def format_ranked_targets_csv(self, result: Dict[str, Any]) -> str:
        """Format ranked targets as CSV string (matching MoAgent output)."""
        targets = result.get("ranked_targets", [])
        if not targets:
            return "rank,gene_symbol,confidence,evidence_types,rationale\n"
        
        # Limit to top 50
        targets = targets[:50]
        
        lines = ["rank,gene_symbol,confidence,evidence_types,rationale"]
        for t in targets:
            evidence = "|".join(t.get("evidence_types", []))
            rationale = t.get("rationale", "").replace('"', "'").replace(",", ";")
            lines.append(f'{t.get("rank", 0)},{t.get("gene_symbol", "")},{t.get("confidence", 0)},"{evidence}","{rationale}"')
        
        return "\n".join(lines)


# =============================================================================
# Main Entry Point
# =============================================================================


def main():
    parser = argparse.ArgumentParser(description="Naive LLM MoA Prediction")
    
    # Required arguments
    parser.add_argument("--sample_id", required=True, help="Sample ID to analyze")
    parser.add_argument("--cell_id", required=True, help="Cell line ID")
    
    # Data paths
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Project data/work directory. Defaults to MOAGENT_BASE_DIR or the repository root.",
    )
    parser.add_argument("--data_dir", default="data", help="Data directory")
    parser.add_argument(
        "--train_sample_id_path",
        type=str,
        default="data/clue.io/processed/a549_search_sample_id.txt",
        help="Path to search-pool sample ID file (relative to base_dir)",
    )
    parser.add_argument(
        "--test_sample_id_path",
        type=str,
        default=None,
        help="Path to test sample ID file (relative to base_dir, optional)",
    )
    parser.add_argument(
        "--gctx_dir",
        type=str,
        default="data/clue.io",
        help="Directory containing GCTX files (relative or absolute path)",
    )
    
    # LLM settings
    parser.add_argument("--llm_provider", default="openai", 
                       choices=["openai", "google", "bizrouter"],
                       help="LLM provider")
    parser.add_argument("--model", default="gpt-4o", help="Model name")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--bizrouter_api_key",
        type=str,
        default=None,
        help="BizRouter API key (can also use BIZROUTER_API_KEY env var)"
    )
    
    # Evidence toggles
    parser.add_argument("--drug_type", help="Drug therapeutic class")
    parser.add_argument("--no-structure", action="store_true", help="Disable structure evidence")
    parser.add_argument("--no-expression", action="store_true", help="Disable expression evidence")
    parser.add_argument("--no-pathway", action="store_true", help="Disable pathway evidence")
    parser.add_argument("--no-deg", action="store_true", help="Disable DEG evidence")
    
    # Settings
    parser.add_argument("--max_results", type=int, default=20, help="Max results for similarity search")
    parser.add_argument(
        "--exclude-genes",
        type=str,
        nargs="+",
        default=None,
        help="List of genes to exclude from similarity search results",
    )
    
    # Output
    parser.add_argument("--log_dir", default="log", help="Log directory")
    parser.add_argument("--logging", action="store_true", help="Enable logging")
    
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
    
    # Initialize toolkit
    BASE_DIR = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    lincs_toolkit = LINCSToolkit(
        str(BASE_DIR),
        cell_id=args.cell_id,
        gctx_dir=args.gctx_dir,
        train_sample_id_path=args.train_sample_id_path,
        test_sample_id_path=args.test_sample_id_path,
    )
    
    # Config
    config = NaiveLLMConfig(
        use_structure_evidence=not args.no_structure,
        use_expression_evidence=not args.no_expression,
        use_pathway_evidence=not args.no_pathway,
        use_deg_evidence=not args.no_deg,
        drug_type=args.drug_type,
        max_results=args.max_results,
        exclude_genes=args.exclude_genes,
        temperature=args.temperature,
        logging_enabled=args.logging,
        log_dir=args.log_dir,
    )
    
    # Run prediction
    naive_llm = NaiveLLM(llm, lincs_toolkit, config)
    result = naive_llm.predict(args.sample_id)
    
    # Save outputs
    if args.logging:
        safe_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', args.sample_id)[:80]
        output_dir = os.path.join(args.log_dir, safe_id)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save ranked targets CSV
        csv_output = naive_llm.format_ranked_targets_csv(result)
        csv_path = os.path.join(output_dir, "ranked_targets.csv")
        with open(csv_path, "w") as f:
            f.write(csv_output)
        print(colored(f"\nSaved ranked targets: {csv_path}", "green"))
        
        # Save MoA narrative
        narrative_path = os.path.join(output_dir, "moa_narrative.txt")
        with open(narrative_path, "w") as f:
            f.write(result.get("moa_narrative", ""))
        print(colored(f"Saved MoA narrative: {narrative_path}", "green"))
        
        # Save full result JSON
        json_path = os.path.join(output_dir, "result.json")
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(colored(f"Saved full result: {json_path}", "green"))
    
    # Print summary
    print(colored(f"\n{'='*60}", "cyan"))
    print(colored("MoA Narrative:", "cyan"))
    print(colored(f"{'='*60}", "cyan"))
    print(result.get("moa_narrative", "No narrative generated."))


if __name__ == "__main__":
    main()
