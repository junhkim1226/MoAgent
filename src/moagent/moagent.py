"""
MoAgent - Modular Multi-Agent System for Drug Mechanism of Action Prediction.

This module implements a LangGraph-based workflow that mirrors the scientific
discovery process: perception, hypothesis generation, verification, and expansion.

Components can be toggled on/off for ablation studies.
"""

import argparse
import os
import json
import re
import shutil
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from typing import TypedDict, List, Optional, Dict, Any
from enum import Enum

import pandas as pd
from termcolor import colored

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.graph import StateGraph, END

# Local toolkit imports
from .lincs_toolkit import LINCSToolkit
from .bindingdb_toolkit import BindingDBToolkit
from .kg_toolkit import KGToolkit
from .dti_toolkit import DTIExternalRunner
from .bizrouter_llm import BizRouterLLM
from .paths import package_dir, project_root

# Prompt imports (ALL prompts in prompts.py)
from .prompts import (
    generate_structure_summary_prompt,
    generate_expression_summary_prompt,
    generate_pathway_summary_prompt,
    generate_deg_summary_prompt,  # DEG Agent (260119_PROMPT.md)
    generate_tf_activity_summary_prompt,
    generate_integrated_summary_prompt,
    generate_verification_plan_prompt,
    # Multi-agent refinement prompts
    generate_reflection_prompt,
    # Multi-agent in-silico verification prompts
    generate_kg_analysis_prompt,
    generate_dti_analysis_prompt,
    generate_xpr_analysis_prompt,
    generate_evaluator_prompt,
    # Expansion prompts
    generate_target_expansion_prompt,
    generate_expansion_evaluator_prompt,
    # Report prompts
    generate_ranked_targets_prompt,
    generate_moa_narrative_prompt,
    generate_comprehensive_final_report_prompt,  # NEW: comprehensive final report
    generate_json_evaluation_prompt,
    generate_failure_analysis_prompt,
)


# =============================================================================
# Enums and Types
# =============================================================================


class RefinementStrategy(str, Enum):
    """Available hypothesis refinement strategies."""

    NONE = "none"
    REFLECTION = "reflection"


DTI_PROVIDER_ALIASES = {
    "bindingdb": "bindingdb",
    "bindingdb_oracle": "bindingdb",
    "oracle": "bindingdb",
    "deepdta": "deepdta",
    "deepdtagen": "deepdta",
    "dti": "deepdta",
    "boltz": "boltz",
    "boltz1": "boltz",
    "boltz-1": "boltz",
}

PIC50_COMPATIBLE_DTI_PROVIDERS = {"bindingdb", "deepdta"}


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class MoAgentConfig:
    """Configuration for MoAgent with component toggles."""

    # Component toggles for ablation studies
    enable_abstraction: bool = True  # L1: Summarization
    enable_integrator: bool = True  # Multi-source integration
    enable_in_silico_verification: bool = True  # L3: KG/DTI/XPR

    enable_target_expansion: bool = True  # L5: Expansion

    # Evidence type toggles for Gather Evidence phase
    use_structure_evidence: bool = True  # Structural similarity
    use_expression_evidence: bool = True  # Expression signature similarity
    use_pathway_evidence: bool = True  # Pathway activity prediction
    use_tf_evidence: bool = True  # TF activity prediction
    use_deg_evidence: bool = True  # DEG analysis

    # Experimental context (from 260119_PROMPT.md)
    drug_type: Optional[str] = None  # Drug therapeutic/chemical class
    deg_top_k: int = 50  # Number of top DEGs to use (each direction)

    # In-silico verification evidence toggles
    use_kg_evidence: bool = True  # Knowledge Graph connectivity
    use_dti_evidence: bool = True  # DTI model predictions
    use_xpr_evidence: bool = True  # XPR knockdown signatures
    use_bindingdb_oracle: bool = False  # Legacy alias for DTI providers=["bindingdb"]
    dti_provider: str = "deepdta"

    # Hypothesis refinement strategy
    refinement_strategy: RefinementStrategy = RefinementStrategy.REFLECTION

    # Workflow settings
    max_replans: int = 3
    max_expansion_iterations: int = 3  # Maximum target expansion iterations
    max_compound_results: int = 20
    max_targets_per_theme: int = 5
    max_themes: int = 5
    temperature: float = 0.0
    exclude_genes: Optional[List[str]] = None  # Genes to exclude from similarity search results

    # Logging
    logging_enabled: bool = False
    log_dir: str = "log"


# =============================================================================
# Graph State
# =============================================================================


class MoAgentState(TypedDict):
    """State for MoAgent LangGraph workflow."""

    # Input
    sample_id: str
    cell_id: str
    smiles: Optional[str]
    is_external_query: bool
    expression_file: Optional[str]
    expression_gene_column: Optional[str]
    expression_value_column: Optional[str]
    expression_format: str
    expression_search_method: str
    expression_search_direction: str
    expression_gsea_top_k: int
    deseq_alpha: float
    deseq_lfc_threshold: float
    deseq_score_column: Optional[str]
    query_expression_df: Optional[pd.DataFrame]

    # Experimental context (from 260119_PROMPT.md)
    experimental_context: Optional[Dict]  # {drug_type, cell_id, dosage, time}

    # Phase 1: Evidence (DataFrames)
    similar_compounds_structure_df: Optional[pd.DataFrame]
    similar_compounds_signature_df: Optional[pd.DataFrame]
    pathway_activity_df: Optional[pd.DataFrame]
    tf_activity_df: Optional[pd.DataFrame]
    deg_df: Optional[pd.DataFrame]  # DEG data (up/down genes)

    # Phase 1: Summaries
    structure_summary: Optional[Dict]
    expression_summary: Optional[Dict]
    pathway_summary: Optional[Dict]
    deg_summary: Optional[Dict]  # DEG Agent result
    integrated_summary: Optional[Dict]

    # Phase 2: Planning (ranked hypotheses format)
    verification_plan: Optional[Dict]  # {"hypotheses": [...ranked...]}
    plan_history: List[Dict]

    # Phase 3: Multi-Agent In-Silico Verification
    kg_raw_data: Optional[Any]  # Raw KG data from gather step
    dti_raw_predictions: Optional[Dict[str, float]]  # Raw DTI predictions
    dti_provider_predictions: Optional[Dict[str, Dict[str, float]]]
    dti_provider_payloads: Optional[Dict[str, Any]]
    xpr_raw_data: Optional[Dict[str, Any]]  # Raw XPR data
    insilico_targets: List[str]  # All targets being evaluated
    kg_analysis: Optional[Dict]  # KG Analyzer Agent result
    dti_analysis: Optional[Dict]  # DTI Analyzer Agent result
    xpr_analysis: Optional[Dict]  # XPR Analyzer Agent result
    evaluator_decision: Optional[Dict]  # Evaluator Agent decision
    evaluator_replan_reason: Optional[str]  # Reason for replan from evaluator (for hypothesis refinement)
    refined_plan: Optional[Dict]  # After in-silico refinement


    # Target tracking (with evidence type)
    supported_targets: Dict[
        str, Dict
    ]  # {target: {evidence_type, rationale, confidence}}
    unsupported_targets: Dict[
        str, Dict
    ]  # {target: {source, rationale, dti_score, iteration}}

    # Phase 4: Expansion
    expansion_targets: List[Dict]
    expansion_iteration: int  # Current expansion iteration
    previously_explored_targets: List[str]  # All targets explored so far
    expansion_kg_raw_data: Optional[Any]  # Raw KG data for expansion targets
    expansion_dti_raw_data: Optional[Dict[str, float]]  # Raw DTI predictions for expansion targets
    expansion_dti_provider_predictions: Optional[Dict[str, Dict[str, float]]]
    expansion_dti_provider_payloads: Optional[Dict[str, Any]]
    expansion_xpr_raw_data: Optional[Dict[str, Any]]  # Raw XPR data for expansion targets
    expansion_kg_analysis: Optional[Dict]  # KG analysis for expansion targets
    expansion_dti_analysis: Optional[Dict]  # DTI analysis for expansion targets
    expansion_xpr_analysis: Optional[Dict]  # XPR analysis for expansion targets
    expansion_evaluator_decision: Optional[Dict]  # Expansion evaluator decision
    should_continue_expansion: bool  # Whether to continue expansion

    # Control flow
    replan_count: int
    should_replan: bool
    workflow_complete: bool

    # Output
    ranked_targets_csv: Optional[str]  # CSV formatted ranked targets
    moa_narrative: Optional[str]  # DrugBank-style narrative
    final_report: Optional[str]
    evaluation_json: Optional[Dict]
    failure_report: Optional[str]


# =============================================================================
# Logger
# =============================================================================


class RunLogger:
    """Enhanced logger for MoAgent runs with phase tracking."""

    INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')

    # Phase constants for consistent naming
    PHASE_PERCEPTION = "P1_perception"
    PHASE_PLANNING = "P2_planning"
    PHASE_INSILICO = "P3_insilico"

    PHASE_EXPANSION = "P4_expansion"
    PHASE_REPORT = "P5_report"

    def __init__(self, sample_id: str, log_dir: str = "log", enabled: bool = False):
        self.enabled = enabled
        self.log_path = None
        self.log_dir = None
        self.current_phase = ""
        self.prompt_count = 0

        if enabled:
            safe_id = self.INVALID_CHARS.sub("_", sample_id)[:80]
            self.log_path = os.path.join(log_dir, safe_id)
            self.log_dir = self.log_path
            os.makedirs(self.log_path, exist_ok=True)

            # Create prompts subdirectory
            os.makedirs(os.path.join(self.log_path, "prompts"), exist_ok=True)

            with open(os.path.join(self.log_path, "run.log"), "w") as f:
                f.write(f"{'=' * 60}\n")
                f.write("MoAgent Run Log\n")
                f.write(f"{'=' * 60}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write(f"Sample ID: {sample_id}\n")
                f.write(f"{'=' * 60}\n\n")

    def set_phase(self, phase: str):
        """Set current phase for logging context."""
        self.current_phase = phase
        self.log_section(f"PHASE: {phase}")

    def log_section(self, title: str):
        """Log a section header to run.log."""
        if not self.enabled or not self.log_path:
            return
        with open(os.path.join(self.log_path, "run.log"), "a") as f:
            f.write(f"\n{'=' * 60}\n")
            f.write(f"{title}\n")
            f.write(f"{'=' * 60}\n")
            f.write(f"[{datetime.now().strftime('%H:%M:%S')}]\n\n")

    def log(self, title: str, content: Any):
        """Log content to run.log with phase context."""
        if not self.enabled or not self.log_path:
            return
        with open(os.path.join(self.log_path, "run.log"), "a") as f:
            phase_prefix = f"[{self.current_phase}] " if self.current_phase else ""
            f.write(f"\n--- {phase_prefix}{title} ---\n")
            f.write(f"{content}\n")

    def log_prompt(self, node_name: str, prompt: str, response: Optional[str] = None):
        """Log LLM prompt and response to dedicated files and run.log."""
        if not self.enabled or not self.log_path:
            return

        self.prompt_count += 1
        phase_prefix = self.current_phase if self.current_phase else "misc"
        filename = f"{self.prompt_count:03d}_{phase_prefix}_{node_name}"
        safe_filename = self.INVALID_CHARS.sub("_", filename)[:60]

        # Save prompt to file
        prompt_path = os.path.join(self.log_path, "prompts", f"{safe_filename}.txt")
        with open(prompt_path, "w") as f:
            f.write(f"{'=' * 60}\n")
            f.write(f"Node: {node_name}\n")
            f.write(f"Phase: {self.current_phase}\n")
            f.write(f"Timestamp: {datetime.now().isoformat()}\n")
            f.write(f"{'=' * 60}\n\n")
            f.write("=== PROMPT ===\n\n")
            f.write(prompt)
            if response:
                f.write("\n\n=== RESPONSE ===\n\n")
                f.write(response)

        # Log reference in run.log
        with open(os.path.join(self.log_path, "run.log"), "a") as f:
            f.write(f"\n[PROMPT #{self.prompt_count}] {node_name}\n")
            f.write(f"  -> Saved to: prompts/{safe_filename}.txt\n")
            if response:
                # Log first 200 chars of response as preview
                preview = response[:200].replace("\n", " ")
                f.write(f"  -> Response preview: {preview}...\n")

    def log_df(self, title: str, df: pd.DataFrame):
        """Log DataFrame with phase prefix."""
        if not self.enabled or not self.log_path or df is None:
            return
        phase_prefix = f"{self.current_phase}_" if self.current_phase else ""
        safe_title = self.INVALID_CHARS.sub("_", title.lower())[:40]
        filename = f"{phase_prefix}{safe_title}.csv"
        df.to_csv(os.path.join(self.log_path, filename))
        print(colored(f"  [LOG] Saved: {filename}", "cyan"))

        # Log reference
        with open(os.path.join(self.log_path, "run.log"), "a") as f:
            f.write(f"\n[DATA] Saved DataFrame: {filename} ({len(df)} rows)\n")

    def log_json(self, title: str, data: Dict):
        """Log JSON with phase prefix."""
        if not self.enabled or not self.log_path or data is None:
            return
        phase_prefix = f"{self.current_phase}_" if self.current_phase else ""
        safe_title = self.INVALID_CHARS.sub("_", title.lower())[:40]
        filename = f"{phase_prefix}{safe_title}.json"
        with open(os.path.join(self.log_path, filename), "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(colored(f"  [LOG] Saved: {filename}", "cyan"))

        # Log reference
        with open(os.path.join(self.log_path, "run.log"), "a") as f:
            f.write(f"\n[DATA] Saved JSON: {filename}\n")

    def log_text(self, title: str, text: str):
        """Log text file with phase prefix."""
        if not self.enabled or not self.log_path:
            return
        phase_prefix = f"{self.current_phase}_" if self.current_phase else ""
        safe_title = self.INVALID_CHARS.sub("_", title.lower())[:40]
        filename = f"{phase_prefix}{safe_title}.md"
        with open(os.path.join(self.log_path, filename), "w") as f:
            f.write(text)


# =============================================================================
# LLM Utilities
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


def resolve_dti_python(cli_value: Optional[str], base_dir: Path) -> Optional[str]:
    env_python = os.environ.get("DEEPDTAGEN_PYTHON")
    if cli_value:
        candidate = cli_value
    elif env_python:
        candidate = env_python
    else:
        structured_path = base_dir / "external" / "codes" / "DeepDTAGen" / ".venv" / "bin" / "python"
        if not structured_path.exists():
            return
        candidate = str(structured_path)

    candidate = os.path.expanduser(candidate)
    if os.path.isabs(candidate):
        return candidate
    resolved = shutil.which(candidate)
    return resolved or candidate


def parse_dti_provider(
    raw_value: Optional[str],
    use_bindingdb_oracle: bool = False,
) -> str:
    """Parse a single DTI provider with backward compatibility."""
    if raw_value:
        raw_parts = [part for part in re.split(r"[,\s]+", raw_value.strip()) if part]
    elif use_bindingdb_oracle:
        raw_parts = ["bindingdb"]
    else:
        raw_parts = ["deepdta"]

    if len(raw_parts) != 1:
        raise ValueError(
            "Choose exactly one DTI provider per run. "
            "Run the same query multiple times to compare providers."
        )

    invalid: List[str] = []
    for part in raw_parts:
        provider = DTI_PROVIDER_ALIASES.get(part.lower())
        if provider is None:
            invalid.append(part)
        else:
            parsed_provider = provider

    if invalid:
        valid = ", ".join(sorted(set(DTI_PROVIDER_ALIASES.values())))
        raise ValueError(f"Unknown DTI provider(s): {', '.join(invalid)}. Valid: {valid}")
    return parsed_provider


def invoke_llm(
    prompt: str, llm, logger: Optional[RunLogger] = None, node_name: str = "llm_call"
) -> Optional[Dict]:
    """Invoke LLM and parse JSON response, with optional prompt logging."""
    response = llm.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)

    # Log prompt and response if logger provided
    if logger:
        logger.log_prompt(node_name, prompt, content)

    return parse_json_response(response)


def invoke_llm_text(
    prompt: str, llm, logger: Optional[RunLogger] = None, node_name: str = "llm_call"
) -> str:
    """Invoke LLM and return raw text, with optional prompt logging."""
    response = llm.invoke(prompt)
    content = response.content if hasattr(response, "content") else str(response)

    # Log prompt and response if logger provided
    if logger:
        logger.log_prompt(node_name, prompt, content)

    return content


# =============================================================================
# MoAgent
# =============================================================================


class MoAgent:
    """Multi-agent system for MoA prediction.

    Workflow:
    1. Deep Perception: Evidence gathering and summarization
    2. Strategy & Synthesis: Ranked hypothesis plan creation and refinement
    3. In-Silico Verification: Agent-based hypothesis refinement
    4. Wet-Lab Emulation: DB query verification
    5. Discovery Extension: Target expansion with full verification
    """

    def __init__(
        self,
        llm,
        lincs_toolkit: LINCSToolkit,
        bindingdb_toolkit: BindingDBToolkit,
        kg_toolkit: Optional[KGToolkit],
        config: MoAgentConfig,
        logger: RunLogger,
        dti_runner: Optional[DTIExternalRunner] = None,
        boltz_runner: Optional[Any] = None,
    ):
        self.llm = llm
        self.lincs_toolkit = lincs_toolkit
        self.bindingdb_toolkit = bindingdb_toolkit
        self.kg_toolkit = kg_toolkit
        self.config = config
        self.logger = logger
        self.dti_runner = dti_runner
        self.boltz_runner = boltz_runner

    # =========================================================================
    # Phase 1: Deep Perception
    # =========================================================================

    def _filter_excluded_genes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out excluded genes from similarity DataFrame.
        
        Removes specified genes from target_genes column and drops rows
        where target_genes becomes empty after filtering.
        
        Args:
            df: DataFrame with 'target_genes' column (list-format string, e.g., "['GENE1', 'GENE2']")
            
        Returns:
            Filtered DataFrame
        """
        if self.config.exclude_genes is None or len(self.config.exclude_genes) == 0:
            return df
        
        if df is None or df.empty or 'target_genes' not in df.columns:
            return df
        
        exclude_set = set(self.config.exclude_genes)

        
        # def filter_genes(genes_str):
        #     if pd.isna(genes_str) or genes_str == '':
        #         return '[]'
        #     # Parse list-format string: "['GENE1', 'GENE2']"
        #     try:
        #         import ast
        #         genes = ast.literal_eval(str(genes_str))
        #         if isinstance(genes, list):
        #             filtered = [g for g in genes if g not in exclude_set]
        #             return str(filtered)
        #         return genes_str
        #     except:
        #         return genes_str
        
        def filter_genes(genes_list):
            try:
                if isinstance(genes_list, list):
                    filtered = [g for g in genes_list if g not in exclude_set]
                    return filtered
                return genes_list
            except:
                return genes_list
        
        # Apply filter to target_genes column
        df = df.copy()
        df['target_genes'] = df['target_genes'].apply(filter_genes)
        
        # Remove rows where target_genes is now empty list
        df = df[df['target_genes'].apply(lambda x: len(x)) > 0]
        
        print(colored(f"    (Filtered {len(exclude_set)} genes, kept {len(df)} compounds)", "yellow"))
        
        return df

    def _aggregate_dti_predictions(
        self,
        provider_predictions: Dict[str, Dict[str, float]],
    ) -> Optional[Dict[str, float]]:
        """Build pIC50-compatible consensus scores from provider predictions."""
        if not provider_predictions:
            return None

        all_targets = sorted({
            target
            for predictions in provider_predictions.values()
            for target in predictions
        })
        consensus: Dict[str, float] = {}
        for target in all_targets:
            pic50_scores = [
                float(scores[target])
                for provider, scores in provider_predictions.items()
                if provider in PIC50_COMPATIBLE_DTI_PROVIDERS and target in scores
            ]
            if pic50_scores:
                consensus[target] = pic50_scores[0]

        # If the user explicitly runs only Boltz, still return its numeric
        # affinity values so the analyzer can see something, but the prompt
        # labels those values as non-pIC50 evidence.
        if not consensus and "boltz" in provider_predictions:
            return provider_predictions["boltz"]
        return consensus or None

    def _collect_dti_evidence(
        self,
        smiles: Optional[str],
        targets: List[str],
        compound_name: Optional[str],
        output_tag: str,
    ) -> tuple[
        Optional[Dict[str, float]],
        Optional[Dict[str, Dict[str, float]]],
        Optional[Dict[str, Any]],
    ]:
        """Collect DTI evidence from the selected provider."""
        if not smiles or not targets:
            print(colored("  - [SKIPPED] DTI (missing SMILES or targets)", "yellow"))
            return None, None, None

        provider_predictions: Dict[str, Dict[str, float]] = {}
        provider_payloads: Dict[str, Any] = {}
        unique_targets = [target for target in dict.fromkeys(targets) if target]
        output_dir = self.logger.log_path if self.logger.log_path else None

        provider = self.config.dti_provider
        try:
            if provider == "bindingdb":
                print(colored("  - Collecting BindingDB oracle predictions...", "blue"))
                predictions, payload = self.bindingdb_toolkit.predict(
                    smiles=smiles,
                    targets=unique_targets,
                    compound_name=compound_name,
                    output_dir=output_dir,
                    output_tag=output_tag,
                )
            elif provider == "deepdta":
                if self.dti_runner is None:
                    print(colored("  - [SKIPPED] DeepDTAGen DTI (not configured)", "yellow"))
                    return None, None, None
                print(colored("  - Collecting DeepDTAGen DTI predictions...", "blue"))
                predictions, payload = self.dti_runner.predict(
                    smiles=smiles,
                    targets=unique_targets,
                    compound_name=compound_name,
                    output_dir=output_dir,
                    output_tag=output_tag,
                )
            elif provider == "boltz":
                if self.boltz_runner is None:
                    print(colored("  - [SKIPPED] Boltz DTI (not configured)", "yellow"))
                    return None, None, None
                print(colored("  - Collecting Boltz protein-ligand predictions...", "blue"))
                predictions, payload = self.boltz_runner.predict(
                    smiles=smiles,
                    targets=unique_targets,
                    compound_name=compound_name,
                    output_dir=output_dir,
                    output_tag=output_tag,
                )
            else:
                print(colored(f"  - [SKIPPED] Unknown DTI provider: {provider}", "yellow"))
                return None, None, None
        except Exception as e:
            print(colored(f"    Warning: {provider} DTI failed: {e}", "yellow"))
            return None, None, None

        if payload:
            provider_payloads[provider] = payload
            self.logger.log_json(f"{provider}_predictions_{output_tag}", payload)
        if predictions:
            provider_predictions[provider] = {
                target: float(score)
                for target, score in predictions.items()
                if score is not None
            }

        if provider_predictions:
            self.logger.log_json(
                f"dti_provider_predictions_{output_tag}",
                provider_predictions,
            )

        consensus = self._aggregate_dti_predictions(provider_predictions)
        if consensus:
            self.logger.log_json(
                f"dti_consensus_predictions_{output_tag}",
                {
                    "strategy": "selected provider score",
                    "pic50_compatible_providers": sorted(PIC50_COMPATIBLE_DTI_PROVIDERS),
                    "provider": self.config.dti_provider,
                    "predictions": consensus,
                },
            )

        return consensus, provider_predictions or None, provider_payloads or None

    def gather_evidence(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Gather all evidence for the query compound.

        Evidence gathering can be controlled via config toggles.
        Also extracts experimental context (drug_type, cell_id, dosage, time).
        
        If cache files exist in the log directory, they will be loaded instead of re-processing.
        """
        self.logger.set_phase(RunLogger.PHASE_PERCEPTION)
        print(colored("=== Phase 1: Gathering Evidence ===", "cyan"))
        sample_id = state["sample_id"]
        is_external_query = state.get("is_external_query", False)
        query_expression_df = None

        # Check for cached files
        cache_loaded = False
        if (
            not is_external_query
            and self.logger.log_path
            and os.path.exists(self.logger.log_path)
        ):
            cache_files = {
                "experimental_context": f"{RunLogger.PHASE_PERCEPTION}_experimental_context.json",
                "structure_similarity": f"{RunLogger.PHASE_PERCEPTION}_structure_similarity.csv",
                "expression_similarity": f"{RunLogger.PHASE_PERCEPTION}_expression_similarity.csv",
                "pathway_activity": f"{RunLogger.PHASE_PERCEPTION}_pathway_activity.csv",
                "tf_activity": f"{RunLogger.PHASE_PERCEPTION}_tf_activity.csv",
                "deg_genes": f"{RunLogger.PHASE_PERCEPTION}_deg_genes.csv",
            }
            
            # Check if experimental_context exists (key indicator of cached run)
            exp_ctx_path = os.path.join(self.logger.log_path, cache_files["experimental_context"])
            if os.path.exists(exp_ctx_path):
                print(colored("  [CACHE] Found cached evidence files, loading...", "yellow"))
                cache_loaded = True
                
                # Load experimental context
                with open(exp_ctx_path, "r") as f:
                    experimental_context = json.load(f)
                print(colored(f"    Loaded: {cache_files['experimental_context']}", "cyan"))
                
                # Load smiles from inst_info
                smiles = state.get("smiles")
                if not smiles:
                    inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
                    smiles = inst_row.get("smiles")
                
                # Load structure similarity
                struct_df = None
                struct_path = os.path.join(self.logger.log_path, cache_files["structure_similarity"])
                if os.path.exists(struct_path):
                    struct_df = pd.read_csv(struct_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['structure_similarity']} ({len(struct_df)} rows)", "cyan"))
                
                # Load expression similarity
                expr_df = None
                expr_path = os.path.join(self.logger.log_path, cache_files["expression_similarity"])
                if os.path.exists(expr_path):
                    expr_df = pd.read_csv(expr_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['expression_similarity']} ({len(expr_df)} rows)", "cyan"))
                
                # Load pathway activity
                pathway_df = None
                pathway_path = os.path.join(self.logger.log_path, cache_files["pathway_activity"])
                if os.path.exists(pathway_path):
                    pathway_df = pd.read_csv(pathway_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['pathway_activity']} ({len(pathway_df)} rows)", "cyan"))
                
                # Load TF activity
                tf_df = None
                tf_path = os.path.join(self.logger.log_path, cache_files["tf_activity"])
                if os.path.exists(tf_path):
                    tf_df = pd.read_csv(tf_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['tf_activity']} ({len(tf_df)} rows)", "cyan"))
                
                # Load DEG genes
                deg_df = None
                deg_path = os.path.join(self.logger.log_path, cache_files["deg_genes"])
                if os.path.exists(deg_path):
                    deg_df = pd.read_csv(deg_path, index_col=0)
                    print(colored(f"    Loaded: {cache_files['deg_genes']} ({len(deg_df)} rows)", "cyan"))
                
                print(colored("  [CACHE] All cached data loaded successfully", "green"))
                return {
                    "smiles": smiles,
                    "experimental_context": experimental_context,
                    "similar_compounds_structure_df": struct_df,
                    "similar_compounds_signature_df": expr_df,
                    "pathway_activity_df": pathway_df,
                    "tf_activity_df": tf_df,
                    "deg_df": deg_df,
                    "query_expression_df": None,
                }

        # No cache found, process normally
        if is_external_query:
            smiles = state.get("smiles")
            expression_file = state.get("expression_file")
            requested_expression_search_method = state.get("expression_search_method") or "auto"
            if expression_file:
                query_expression_df = self.lincs_toolkit.load_expression_file(
                    expression_file,
                    query_id=sample_id,
                    gene_column=state.get("expression_gene_column"),
                    value_column=state.get("expression_value_column"),
                    expression_format=state.get("expression_format", "auto"),
                    deseq_alpha=state.get("deseq_alpha", 0.05),
                    deseq_lfc_threshold=state.get("deseq_lfc_threshold", 1.0),
                    deseq_score_column=state.get("deseq_score_column"),
                )
                self.logger.log_df("query_expression", query_expression_df)

            resolved_expression_search_method = requested_expression_search_method
            if (
                resolved_expression_search_method == "auto"
                and query_expression_df is not None
            ):
                resolved_expression_search_method = (
                    "gsea"
                    if query_expression_df.attrs.get("expression_format") == "deseq"
                    else "cosine"
                )

            experimental_context = {
                "input_mode": "external",
                "query_id": sample_id,
                "drug_type": self.config.drug_type,
                "cell_id": state.get("cell_id"),
                "dosage": "N/A",
                "time": "N/A",
                "smiles_provided": bool(smiles),
                "expression_file": expression_file,
                "expression_format": (
                    query_expression_df.attrs.get("expression_format")
                    if query_expression_df is not None
                    else state.get("expression_format", "auto")
                ),
                "expression_search_method": resolved_expression_search_method,
            }
        else:
            # Get sample info from inst_info
            inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
            smiles = state.get("smiles") or inst_row.get("smiles")

            # Extract experimental context (260119_PROMPT.md)
            experimental_context = {
                "input_mode": "lincs_sample",
                "drug_type": self.config.drug_type,  # From argument
                "cell_id": inst_row.get("cell_iname", state.get("cell_id")),
                "dosage": f"{inst_row.get('pert_dose', 'N/A')} {inst_row.get('pert_dose_unit', '')}".strip(),
                "time": f"{inst_row.get('pert_time', 'N/A')} {inst_row.get('pert_time_unit', '')}".strip(),
            }
        print(colored(f"  Experimental Context: {experimental_context}", "cyan"))
        self.logger.log_json("experimental_context", experimental_context)

        # 1. Structural similarity
        struct_df = None
        if self.config.use_structure_evidence:
            print(colored("  - Finding structurally similar compounds...", "green"))
            try:
                if is_external_query:
                    if smiles:
                        struct_df = self.lincs_toolkit.find_similar_compounds_by_structure_smiles(
                            smiles, top_n=100
                        )
                    else:
                        print(colored("    [SKIPPED] No SMILES provided for structure search", "yellow"))
                else:
                    struct_df = self.lincs_toolkit.find_similar_compounds_by_structure(
                        sample_id, top_n=100
                    )
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))

            if struct_df is not None:
                # Filter out excluded genes from target_genes
                struct_df = self._filter_excluded_genes(struct_df)
                struct_df = struct_df.head(n=self.config.max_compound_results)
            self.logger.log_df("structure_similarity", struct_df)
        else:
            print(colored("  - [SKIPPED] Structural similarity (disabled)", "yellow"))

        # 2. Expression similarity
        expr_df = None
        if self.config.use_expression_evidence:
            print(colored("  - Finding expression-similar compounds...", "green"))
            try:
                if is_external_query:
                    if query_expression_df is not None:
                        search_method = resolved_expression_search_method.lower()

                        if search_method == "gsea":
                            expr_df = self.lincs_toolkit.find_similar_compounds_by_signature_gsea(
                                query_expression_df,
                                query_name=sample_id,
                                direction=state.get("expression_search_direction", "same"),
                                top_k=state.get("expression_gsea_top_k", 100),
                                max_signatures=None,
                            )
                        else:
                            expr_df = self.lincs_toolkit.find_similar_compounds_by_signature_vector(
                                query_expression_df,
                                query_name=sample_id,
                                similarity_method=search_method,
                                max_signatures=None,
                            )
                        expr_df = expr_df.head(n=100)
                    else:
                        print(colored("    [SKIPPED] No expression file provided", "yellow"))
                else:
                    expr_df = self.lincs_toolkit.find_similar_compounds_by_signature(
                        sample_id, max_signatures=None
                    )
                    expr_df = expr_df.head(n=100)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
            if expr_df is not None:
                # Filter out excluded genes from target_genes
                expr_df = self._filter_excluded_genes(expr_df)
                expr_df = expr_df.head(n=self.config.max_compound_results)
            self.logger.log_df("expression_similarity", expr_df)
        else:
            print(colored("  - [SKIPPED] Expression similarity (disabled)", "yellow"))

        # 3. Pathway activity
        pathway_df = None
        if self.config.use_pathway_evidence:
            print(colored("  - Predicting pathway activities...", "green"))
            try:
                if is_external_query:
                    if query_expression_df is not None:
                        pathway_df = self.lincs_toolkit.predict_pathway_activity_from_vector(
                            query_expression_df,
                            query_name=sample_id,
                        )
                    else:
                        print(colored("    [SKIPPED] No expression file provided", "yellow"))
                else:
                    pathway_df = self.lincs_toolkit.predict_pathway_activity(sample_id)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
            self.logger.log_df("pathway_activity", pathway_df)
        else:
            print(colored("  - [SKIPPED] Pathway activity (disabled)", "yellow"))

        # 4. TF activity
        tf_df = None
        if self.config.use_tf_evidence:
            print(colored("  - Predicting TF activities...", "green"))
            try:
                if is_external_query:
                    if query_expression_df is not None:
                        tf_df = self.lincs_toolkit.predict_transcription_factor_activity_from_vector(
                            query_expression_df,
                            query_name=sample_id,
                            topk=30,
                        )
                    else:
                        print(colored("    [SKIPPED] No expression file provided", "yellow"))
                else:
                    tf_df = self.lincs_toolkit.predict_transcription_factor_activity(
                        sample_id, topk=30
                    )
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
            self.logger.log_df("tf_activity", tf_df)
        else:
            print(colored("  - [SKIPPED] TF activity (disabled)", "yellow"))

        # 5. DEG extraction (260119_PROMPT.md - DEG Agent)
        deg_df = None
        if self.config.use_deg_evidence:
            print(colored("  - Extracting differentially expressed genes...", "green"))
            try:
                if is_external_query:
                    if query_expression_df is not None:
                        deg_df = self.lincs_toolkit.get_deg_genes_from_vector(
                            query_expression_df,
                            query_name=sample_id,
                            top_k=self.config.deg_top_k,
                        )
                    else:
                        print(colored("    [SKIPPED] No expression file provided", "yellow"))
                else:
                    deg_df = self.lincs_toolkit.get_deg_genes(
                        sample_id, top_k=self.config.deg_top_k
                    )
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
            self.logger.log_df("deg_genes", deg_df)
        else:
            print(colored("  - [SKIPPED] DEG extraction (disabled)", "yellow"))
        
        return {
            "smiles": smiles,
            "experimental_context": experimental_context,
            "similar_compounds_structure_df": struct_df,
            "similar_compounds_signature_df": expr_df,
            "pathway_activity_df": pathway_df,
            "tf_activity_df": tf_df,
            "deg_df": deg_df,
            "query_expression_df": query_expression_df,
        }

    def summarize_evidence(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Summarize evidence into biological themes.
        
        Uses 4 independent Evidence Agents (260119_PROMPT.md):
        1. Structure Similarity Agent
        2. Expression Similarity Agent
        3. Pathway Activity Agent
        4. DEG Analysis Agent
        """
        print(colored("=== Phase 1: Summarizing Evidence ===", "cyan"))

        summaries = {}

        if not self.config.enable_abstraction:
            print(colored("  [ABLATION L1] Skipping LLM summarization", "yellow"))
            # Still need to proceed - create minimal placeholders
            return summaries

        # Get experimental context for prompts
        exp_ctx = state.get("experimental_context", {})

        # 1. Structure Similarity Agent
        if state.get("similar_compounds_structure_df") is not None:
            print(colored("  - [Structure Similarity Agent] Summarizing...", "green"))
            prompt = generate_structure_summary_prompt(
                state["similar_compounds_structure_df"],
                drug_type=exp_ctx.get("drug_type"),
                cell_id=exp_ctx.get("cell_id"),
                dosage=exp_ctx.get("dosage"),
                time=exp_ctx.get("time"),
            )
            summaries["structure_summary"] = invoke_llm(
                prompt, self.llm, self.logger, "structure_summary"
            )
            self.logger.log_json(
                "structure_summary", summaries.get("structure_summary")
            )

        # 2. Expression Similarity Agent
        if state.get("similar_compounds_signature_df") is not None:
            print(colored("  - [Expression Similarity Agent] Summarizing...", "green"))
            prompt = generate_expression_summary_prompt(
                state["similar_compounds_signature_df"],
                drug_type=exp_ctx.get("drug_type"),
                cell_id=exp_ctx.get("cell_id"),
                dosage=exp_ctx.get("dosage"),
                time=exp_ctx.get("time"),
            )
            summaries["expression_summary"] = invoke_llm(
                prompt, self.llm, self.logger, "expression_summary"
            )
            self.logger.log_json(
                "expression_summary", summaries.get("expression_summary")
            )

        # 3. Pathway Activity Agent
        if state.get("pathway_activity_df") is not None:
            print(colored("  - [Pathway Activity Agent] Summarizing...", "green"))
            prompt = generate_pathway_summary_prompt(
                state["pathway_activity_df"],
                drug_type=exp_ctx.get("drug_type"),
                cell_id=exp_ctx.get("cell_id"),
                dosage=exp_ctx.get("dosage"),
                time=exp_ctx.get("time"),
            )
            summaries["pathway_summary"] = invoke_llm(
                prompt, self.llm, self.logger, "pathway_summary"
            )
            self.logger.log_json("pathway_summary", summaries.get("pathway_summary"))

        # 4. DEG Analysis Agent
        if state.get("deg_df") is not None:
            print(colored("  - [DEG Analysis Agent] Summarizing...", "green"))
            prompt = generate_deg_summary_prompt(
                state["deg_df"],
                drug_type=exp_ctx.get("drug_type"),
                cell_id=exp_ctx.get("cell_id"),
                dosage=exp_ctx.get("dosage"),
                time=exp_ctx.get("time"),
            )
            summaries["deg_summary"] = invoke_llm(
                prompt, self.llm, self.logger, "deg_summary"
            )
            self.logger.log_json("deg_summary", summaries.get("deg_summary"))

        return summaries

    def integrate_evidence(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Integrate evidence from multiple sources.
        
        NOTE: Currently SKIPPED as per 260119_PROMPT.md - integration will be removed.
        """
        print(colored("=== Phase 1: Integrating Evidence ===", "cyan"))
        
        # SKIP: Integration is disabled per 260119_PROMPT.md
        print(colored("  [SKIPPED] Integration disabled (260119_PROMPT.md)", "yellow"))
        return {}

    # =========================================================================
    # Phase 2: Strategy & Synthesis (with Ranked Hypotheses)
    # =========================================================================

    def create_verification_plan(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Create ranked verification plan.

        Also handles replanning by avoiding previously_explored_targets.
        """
        self.logger.set_phase(RunLogger.PHASE_PLANNING)
        print(colored("=== Phase 2: Creating Verification Plan ===", "cyan"))

        replan_count = state.get("replan_count", 0)
        previously_explored = state.get("previously_explored_targets", [])
        refined_plan = state.get("refined_plan")  # Get refined_plan for replan context

        if replan_count > 0 and previously_explored:
            print(
                colored(
                    f"  [Replan #{replan_count}] Avoiding {len(previously_explored)} previously explored targets",
                    "yellow",
                )
            )

        # Get experimental context for hypothesis synthesis
        exp_ctx = state.get("experimental_context") or {}
        
        prompt = generate_verification_plan_prompt(
            integrated_summary=state.get("integrated_summary"),
            structure_summary=state.get("structure_summary"),
            expression_summary=state.get("expression_summary"),
            pathway_summary=state.get("pathway_summary"),
            deg_summary=state.get("deg_summary"),
            drug_type=exp_ctx.get("drug_type"),
            cell_id=exp_ctx.get("cell_id"),
            dosage=exp_ctx.get("dosage"),
            time=exp_ctx.get("time"),
            failed_targets=previously_explored if previously_explored else None,
            failed_hypothesis=refined_plan if replan_count > 0 else None,  # Pass refined_plan on replan
            evaluator_replan_reason=state.get("evaluator_replan_reason") if replan_count > 0 else None,  # Pass evaluator feedback
        )

        plan = invoke_llm(prompt, self.llm, self.logger, f"create_plan_{replan_count}")

        if plan is None:
            raise ValueError("Plan generation failed")

        self.logger.log_json(f"verification_plan_{replan_count}", plan)

        plan_history = state.get("plan_history", [])
        plan_history.append(plan)

        return {
            "verification_plan": plan,
            "plan_history": plan_history,
            "should_replan": False,
        }

    def refine_reflection(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Single expert reflection on the plan."""
        replan_count = state.get("replan_count", 0)
        print(colored(f"=== Phase 2: Refining Plan (Reflection) (iter {replan_count}) ===", "cyan"))

        current_plan = state.get("verification_plan", {})
        previously_explored = state.get("previously_explored_targets", [])
        
        # Get experimental context for reflection
        exp_ctx = state.get("experimental_context") or {}

        print(colored("  [Expert] Reviewing entire plan...", "green"))
        prompt = generate_reflection_prompt(
            current_plan,
            drug_type=exp_ctx.get("drug_type"),
            cell_id=exp_ctx.get("cell_id"),
            dosage=exp_ctx.get("dosage"),
            time=exp_ctx.get("time"),
            failed_targets=previously_explored if previously_explored else None,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"refine_reflection_{replan_count}")

        if result and "proposals" in result:
            self.logger.log_json(f"refined_plan_reflection_{replan_count}", result)
            plan_history = state.get("plan_history", [])
            plan_history.append(result)
            return {"verification_plan": result, "plan_history": plan_history}

        raise ValueError("TEST")

        return {}
    


    # =========================================================================
    # Phase 3: In-Silico Verification (Multi-Agent System)
    # =========================================================================

    def _collect_all_targets(self, plan: Dict) -> List[str]:
        """Helper to collect all targets from verification plan.
        
        Format: proposals[].candidate_targets (list of strings)
        """
        all_targets = []
        for proposal in plan.get("proposals", []):
            targets = proposal.get("candidate_targets", [])
            if isinstance(targets, list):
                all_targets.extend(targets)
        return [t for t in all_targets if t]

    def gather_in_silico_data(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Gather raw in-silico evidence data (KG, DTI, XPR).
        
        This is a data collection step, not analysis.
        In-silico iteration is tracked by replan_count (can be 0, 1, 2, ...).
        """
        self.logger.set_phase(RunLogger.PHASE_INSILICO)
        iteration = state.get("replan_count", 0)  # In-silico uses replan_count
        print(colored(f"=== Phase 3: Gathering In-Silico Evidence (in_silico_iter_{iteration}) ===", "cyan"))

        if not self.config.enable_in_silico_verification:
            print(colored("  [ABLATION L3] Skipping in-silico verification", "yellow"))
            return {
                "refined_plan": state.get("verification_plan"),
                "workflow_complete": True,
            }

        plan = state.get("verification_plan", {})
        all_targets = self._collect_all_targets(plan)
        smiles = state.get("smiles", "")
        tf_df = state.get("tf_activity_df")
        sample_id = state.get("sample_id")
        query_expression_df = state.get("query_expression_df")
        is_external_query = state.get("is_external_query", False)

        print(colored(f"  Evaluating {len(all_targets)} targets", "green"))

        kg_data = None
        dti_predictions = None
        dti_provider_predictions = None
        dti_provider_payloads = None
        xpr_data = None

        # KG connectivity
        if self.config.use_kg_evidence:
            if tf_df is not None and not tf_df.empty and all_targets:
                print(colored("  - Collecting KG connectivity...", "blue"))
                top_tfs = tf_df.head(20).index.tolist()
                try:
                    kg_data = self.kg_toolkit.get_all_shortest_paths_between_target_tf_abstract(
                        all_targets, top_tfs
                    )
                    if kg_data:
                        self.logger.log_json(f"kg_raw_data_in_silico_iter_{iteration}", kg_data)
                except Exception as e:
                    print(colored(f"    Warning: KG check failed: {e}", "yellow"))
            else:
                print(colored("  - [SKIPPED] KG (TF data not available)", "yellow"))
        else:
            print(colored("  - [SKIPPED] KG (disabled)", "yellow"))

        # DTI predictions
        if self.config.use_dti_evidence:
            dti_predictions, dti_provider_predictions, dti_provider_payloads = (
                self._collect_dti_evidence(
                    smiles=smiles,
                    targets=all_targets,
                    compound_name=sample_id,
                    output_tag=f"in_silico_iter_{iteration}",
                )
            )
        else:
            print(colored("  - [SKIPPED] DTI (disabled)", "yellow"))

        # XPR knockdown signatures
        if self.config.use_xpr_evidence:
            has_xpr_query = (
                query_expression_df is not None if is_external_query else bool(sample_id)
            )
            if all_targets and has_xpr_query:
                print(colored("  - Collecting XPR signatures...", "blue"))
                try:
                    if is_external_query and query_expression_df is not None:
                        xpr_method = (state.get("expression_search_method") or "auto").lower()
                        if xpr_method == "auto":
                            xpr_method = (
                                "gsea"
                                if query_expression_df.attrs.get("expression_format") == "deseq"
                                else "cosine"
                            )
                        if xpr_method == "gsea":
                            xpr_df = self.lincs_toolkit.find_similar_knockdown_signatures_by_gsea(
                                query_expression_df,
                                query_name=sample_id,
                                direction=state.get("expression_search_direction", "same"),
                                target_genes=all_targets,
                                top_k=state.get("expression_gsea_top_k", 100),
                                max_signatures=5000,
                            )
                        else:
                            xpr_df = self.lincs_toolkit.find_similar_knockdown_signatures_by_vector(
                                query_expression_df,
                                query_name=sample_id,
                                similarity_method=xpr_method,
                                target_genes=all_targets,
                                max_signatures=5000,
                            )
                    else:
                        xpr_df = self.lincs_toolkit.find_similar_knockdown_signatures(
                            sample_id=sample_id,
                            target_genes=all_targets,
                            max_signatures=5000,
                        )
                    xpr_data = {}
                    for target in all_targets:
                        target_rows = xpr_df[xpr_df["cmap_name"] == target]
                        if not target_rows.empty:
                            xpr_data[target] = {
                                "top_similarity": float(target_rows["similarity"].max()),
                                "avg_similarity": float(target_rows["similarity"].mean()),
                                "n_signatures": len(target_rows),
                            }
                        else:
                            xpr_data[target] = None

                    # Add rank information
                    targets_with_sim = [(t, d["top_similarity"]) for t, d in xpr_data.items() if d]
                    targets_sorted = sorted(targets_with_sim, key=lambda x: x[1], reverse=True)
                    for rank, (target, _) in enumerate(targets_sorted, 1):
                        xpr_data[target]["rank"] = rank
                        xpr_data[target]["total_targets_with_data"] = len(targets_sorted)
                    
                    self.logger.log_json(f"xpr_raw_data_in_silico_iter_{iteration}", xpr_data)
                    print(colored(f"    Found XPR data for {len(targets_sorted)} targets", "green"))
                except Exception as e:
                    print(colored(f"    Warning: XPR failed: {e}", "yellow"))
            elif is_external_query:
                print(colored("  - [SKIPPED] XPR (external expression file not provided)", "yellow"))
        else:
            print(colored("  - [SKIPPED] XPR (disabled)", "yellow"))

        # Store raw data in state for analyzer agents
        return {
            "kg_raw_data": kg_data,
            "dti_raw_predictions": dti_predictions,
            "dti_provider_predictions": dti_provider_predictions,
            "dti_provider_payloads": dti_provider_payloads,
            "xpr_raw_data": xpr_data,
            "insilico_targets": all_targets,
        }

    def analyze_kg(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: KG Analyzer Agent - analyze KG connectivity."""
        iteration = state.get("replan_count", 0)
        print(colored(f"  [KG Analyzer Agent] Analyzing KG connectivity (iter {iteration})...", "blue"))

        all_targets = state.get("insilico_targets", [])
        kg_data = state.get("kg_raw_data")
        tf_df = state.get("tf_activity_df")

        if not self.config.use_kg_evidence or not kg_data:
            print(colored("    -> No KG data to analyze", "yellow"))
            return {"kg_analysis": None}

        prompt = generate_kg_analysis_prompt(
            targets=all_targets,
            kg_data=kg_data,
            tf_activity_df=tf_df,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"kg_analyzer_iter_{iteration}")
        self.logger.log_json(f"kg_analysis_iter_{iteration}", result)

        return {"kg_analysis": result}

    def analyze_dti(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: DTI Analyzer Agent - analyze DTI predictions."""
        iteration = state.get("replan_count", 0)
        print(colored(f"  [DTI Analyzer Agent] Analyzing DTI predictions (iter {iteration})...", "blue"))

        all_targets = state.get("insilico_targets", [])
        dti_predictions = state.get("dti_raw_predictions")
        dti_provider_predictions = state.get("dti_provider_predictions")
        smiles = state.get("smiles")

        if not self.config.use_dti_evidence or not (dti_predictions or dti_provider_predictions):
            print(colored("    -> No DTI data to analyze", "yellow"))
            return {"dti_analysis": None}

        prompt = generate_dti_analysis_prompt(
            targets=all_targets,
            dti_predictions=dti_predictions,
            provider_predictions=dti_provider_predictions,
            provider=self.config.dti_provider,
            smiles=smiles,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"dti_analyzer_iter_{iteration}")
        self.logger.log_json(f"dti_analysis_iter_{iteration}", result)

        return {"dti_analysis": result}

    def analyze_xpr(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: XPR Analyzer Agent - analyze XPR knockdown signatures."""
        iteration = state.get("replan_count", 0)
        print(colored(f"  [XPR Analyzer Agent] Analyzing XPR signatures (iter {iteration})...", "blue"))

        all_targets = state.get("insilico_targets", [])
        xpr_data = state.get("xpr_raw_data")
        sample_id = state.get("sample_id")

        if not self.config.use_xpr_evidence or not xpr_data:
            print(colored("    -> No XPR data to analyze", "yellow"))
            return {"xpr_analysis": None}

        prompt = generate_xpr_analysis_prompt(
            targets=all_targets,
            xpr_data=xpr_data,
            sample_id=sample_id,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"xpr_analyzer_iter_{iteration}")
        self.logger.log_json(f"xpr_analysis_iter_{iteration}", result)

        return {"xpr_analysis": result}

    def evaluate_in_silico(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Evaluator Agent - synthesize analyses and decide on replan.
        
        Replan criteria:
        - All targets have LOW confidence AND very weak in-silico evidence
        - Replan means: re-run planning with new direction, NOT remove targets
        
        ZERO REMOVAL RULE: All explored targets are kept regardless of replan decision.
        """
        iteration = state.get("replan_count", 0)
        print(colored(f"  [Evaluator Agent] Synthesizing analyses (iter {iteration})...", "blue"))

        all_targets = state.get("insilico_targets", [])
        kg_analysis = state.get("kg_analysis")
        dti_analysis = state.get("dti_analysis")
        xpr_analysis = state.get("xpr_analysis")
        plan = state.get("verification_plan", {})

        prompt = generate_evaluator_prompt(
            targets=all_targets,
            kg_analysis=kg_analysis,
            dti_analysis=dti_analysis,
            xpr_analysis=xpr_analysis,
            current_plan=plan,
            current_iteration=iteration,
            max_iterations=self.config.max_replans,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"evaluator_iter_{iteration}")
        self.logger.log_json(f"evaluator_decision_iter_{iteration}", result)

        if result:
            should_replan = result.get("should_replan", False)
            replan_reason = result.get("replan_reason")

            # Extract refined plan (proposals format)
            refined_plan = {
                "proposals": result.get("proposals", plan.get("proposals", [])),
                "in_silico_filtered": True,
            }

            # Populate supported_targets and unsupported_targets from evaluator decision
            # New format: candidate_targets is list of {rank, target, is_supported, confidence, rationale}
            supported = state.get("supported_targets", {})
            unsupported = state.get("unsupported_targets", {})
            
            for proposal in result.get("proposals", []):
                for target_obj in proposal.get("candidate_targets", []):
                    if isinstance(target_obj, dict):
                        target = target_obj.get("target")
                        is_supported = target_obj.get("is_supported", False)
                        if target:
                            if is_supported:
                                supported[target] = {
                                    "evidence_type": "in_silico",
                                    "confidence": target_obj.get("confidence", 0.5),
                                    "rationale": target_obj.get("rationale", "In-silico support"),
                                }
                            else:
                                # Track unsupported targets with detailed info for report
                                unsupported[target] = {
                                    "source": "in_silico",
                                    "iteration": iteration,
                                    "rationale": target_obj.get("rationale", "Insufficient evidence"),
                                    "confidence": target_obj.get("confidence", 0.0),
                                    "mechanism_class": proposal.get("mechanism_class", "unknown"),
                                }
                    elif isinstance(target_obj, str):
                        # Fallback for string format
                        if target_obj not in supported:
                            supported[target_obj] = {
                                "evidence_type": "in_silico",
                                "confidence": proposal.get("confidence", 0.5),
                                "rationale": proposal.get("rationale", "In-silico support"),
                            }

            # ALWAYS add all evaluated targets to previously_explored
            # This fixes the issue where targets were only added on replan
            previously_explored = list(state.get("previously_explored_targets", []))
            for target in all_targets:
                if target not in previously_explored:
                    previously_explored.append(target)

            # Handle replan decision
            if should_replan:
                replan_count = state.get("replan_count", 0)
                if replan_count < self.config.max_replans:
                    print(colored("  -> Evaluator suggests REPLAN (exploring new directions)", "yellow"))
                    print(colored(f"     Replan reason: {replan_reason or 'N/A'}", "yellow"))
                    print(colored(f"     Tracked {len(all_targets)} targets to previously_explored", "yellow"))
                    
                    return {
                        "evaluator_decision": result,
                        "refined_plan": refined_plan,
                        "previously_explored_targets": previously_explored,
                        "unsupported_targets": unsupported,
                        "evaluator_replan_reason": replan_reason,  # Store for verification plan
                        # NOT adding to supported_targets - evidence was weak
                        "should_replan": True,
                        "replan_count": replan_count + 1,
                    }
                else:
                    print(colored("  -> Max replans reached, proceeding with current targets", "yellow"))

            return {
                "evaluator_decision": result,
                "refined_plan": refined_plan,
                "supported_targets": supported,
                "unsupported_targets": unsupported,
                "previously_explored_targets": previously_explored,
                "should_replan": False,
            }

        return {"refined_plan": plan}



    # =========================================================================
    # Phase 4: Target Expansion (Iterative In-Silico Verification)
    # =========================================================================

    def create_expansion_plan(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Create target expansion plan based on evaluated hypotheses."""
        self.logger.set_phase(RunLogger.PHASE_EXPANSION)
        
        expansion_iteration = state.get("expansion_iteration", 0)
        print(colored(f"=== Phase 4: Creating Expansion Plan (Iteration {expansion_iteration + 1}) ===", "cyan"))

        if not self.config.enable_target_expansion:
            print(colored("  [ABLATION L5] Skipping expansion", "yellow"))
            return {"expansion_targets": [], "should_continue_expansion": False}

        refined_plan = state.get("refined_plan", {})
        supported_targets = state.get("supported_targets", {})
        
        if not refined_plan and not supported_targets:
            print(colored("  No refined plan or supported targets to expand from", "yellow"))
            return {"expansion_targets": [], "should_continue_expansion": False}

        # Collect previously explored targets
        previously_explored = list(state.get("previously_explored_targets", []))
        
        # Add all targets from refined_plan to previously explored
        # Support both proposals format (new) and hypotheses format (fallback)
        for proposal in refined_plan.get("proposals", []):
            for t in proposal.get("candidate_targets", []):
                if isinstance(t, dict):
                    target = t.get("target")
                else:
                    target = t
                if target and target not in previously_explored:
                    previously_explored.append(target)

        # Also add targets from supported_targets (includes expansion results)
        for target in supported_targets.keys():
            if target not in previously_explored:
                previously_explored.append(target)

        print(colored(f"  Previously explored: {len(previously_explored)} targets", "green"))

        prompt = generate_target_expansion_prompt(
            refined_plan=refined_plan,
            previously_explored_targets=previously_explored,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"expansion_plan_{expansion_iteration}")
        self.logger.log_json(f"expansion_plan_{expansion_iteration}", result)

        expansion_targets = []
        if result:
            for item in result.get("expansion_targets", []):
                target = item.get("target")
                if target and target not in previously_explored:
                    expansion_targets.append(item)
                    # Add to previously explored for next iteration
                    previously_explored.append(target)

        print(colored(f"  New expansion targets: {len(expansion_targets)}", "green"))

        return {
            "expansion_targets": expansion_targets,
            "previously_explored_targets": previously_explored,
            "expansion_iteration": expansion_iteration + 1,
        }

    def gather_expansion_in_silico_data(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Gather in-silico evidence for expansion targets (KG, DTI, XPR).
        
        Expansion iterations start from 1 (already incremented in create_expansion_plan).
        """
        iteration = state.get("expansion_iteration", 1)  # Expansion uses expansion_iteration
        print(colored(f"=== Phase 4: Gathering Expansion In-Silico Evidence (expansion_iter_{iteration}) ===", "cyan"))

        expansion_targets = state.get("expansion_targets", [])
        if not expansion_targets:
            print(colored("  No expansion targets to verify", "yellow"))
            return {
                "expansion_kg_analysis": None,
                "expansion_dti_analysis": None,
                "expansion_xpr_analysis": None,
            }

        # Extract target gene symbols
        target_genes = [t.get("target") for t in expansion_targets if t.get("target")]
        smiles = state.get("smiles", "")
        tf_df = state.get("tf_activity_df")
        sample_id = state.get("sample_id")
        query_expression_df = state.get("query_expression_df")
        is_external_query = state.get("is_external_query", False)

        print(colored(f"  Evaluating {len(target_genes)} expansion targets", "green"))

        kg_data = None
        dti_predictions = None
        dti_provider_predictions = None
        dti_provider_payloads = None
        xpr_data = None

        # KG connectivity for expansion targets
        if self.config.use_kg_evidence:
            if tf_df is not None and not tf_df.empty and target_genes:
                print(colored("  - Collecting KG connectivity for expansion...", "blue"))
                top_tfs = tf_df.head(20).index.tolist()
                try:
                    kg_data = self.kg_toolkit.get_all_shortest_paths_between_target_tf_abstract(
                        target_genes, top_tfs
                    )
                    if kg_data:
                        self.logger.log_json(f"kg_raw_data_expansion_iter_{iteration}", kg_data)
                except Exception as e:
                    print(colored(f"    Warning: KG check failed: {e}", "yellow"))

        # DTI predictions for expansion targets
        if self.config.use_dti_evidence:
            dti_predictions, dti_provider_predictions, dti_provider_payloads = (
                self._collect_dti_evidence(
                    smiles=smiles,
                    targets=target_genes,
                    compound_name=sample_id,
                    output_tag=f"expansion_iter_{iteration}",
                )
            )
        else:
            print(colored("  - [SKIPPED] DTI (disabled)", "yellow"))

        # XPR knockdown signatures for expansion targets
        if self.config.use_xpr_evidence:
            has_xpr_query = (
                query_expression_df is not None if is_external_query else bool(sample_id)
            )
            if target_genes and has_xpr_query:
                print(colored("  - Collecting XPR signatures for expansion...", "blue"))
                try:
                    if is_external_query and query_expression_df is not None:
                        xpr_method = (state.get("expression_search_method") or "auto").lower()
                        if xpr_method == "auto":
                            xpr_method = (
                                "gsea"
                                if query_expression_df.attrs.get("expression_format") == "deseq"
                                else "cosine"
                            )
                        if xpr_method == "gsea":
                            xpr_df = self.lincs_toolkit.find_similar_knockdown_signatures_by_gsea(
                                query_expression_df,
                                query_name=sample_id,
                                direction=state.get("expression_search_direction", "same"),
                                target_genes=target_genes,
                                top_k=state.get("expression_gsea_top_k", 100),
                                max_signatures=5000,
                            )
                        else:
                            xpr_df = self.lincs_toolkit.find_similar_knockdown_signatures_by_vector(
                                query_expression_df,
                                query_name=sample_id,
                                similarity_method=xpr_method,
                                target_genes=target_genes,
                                max_signatures=5000,
                            )
                    else:
                        xpr_df = self.lincs_toolkit.find_similar_knockdown_signatures(
                            sample_id=sample_id,
                            target_genes=target_genes,
                            max_signatures=5000,
                        )
                    xpr_data = {}
                    for target in target_genes:
                        target_rows = xpr_df[xpr_df["cmap_name"] == target]
                        if not target_rows.empty:
                            xpr_data[target] = {
                                "top_similarity": float(target_rows["similarity"].max()),
                                "avg_similarity": float(target_rows["similarity"].mean()),
                                "n_signatures": len(target_rows),
                            }
                        else:
                            xpr_data[target] = None

                    # Add rank information
                    targets_with_sim = [(t, d["top_similarity"]) for t, d in xpr_data.items() if d]
                    targets_sorted = sorted(targets_with_sim, key=lambda x: x[1], reverse=True)
                    for rank, (target, _) in enumerate(targets_sorted, 1):
                        xpr_data[target]["rank"] = rank
                        xpr_data[target]["total_targets_with_data"] = len(targets_sorted)

                    self.logger.log_json(f"xpr_raw_data_expansion_iter_{iteration}", xpr_data)
                except Exception as e:
                    print(colored(f"    Warning: XPR failed: {e}", "yellow"))
            elif is_external_query:
                print(colored("  - [SKIPPED] XPR (external expression file not provided)", "yellow"))

        return {
            "expansion_kg_raw_data": kg_data,
            "expansion_dti_raw_data": dti_predictions,
            "expansion_dti_provider_predictions": dti_provider_predictions,
            "expansion_dti_provider_payloads": dti_provider_payloads,
            "expansion_xpr_raw_data": xpr_data,
        }

    def analyze_expansion_kg(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: KG Analyzer Agent for expansion targets."""
        iteration = state.get("expansion_iteration", 1)
        dti_predictions = state.get("expansion_dti_raw_data")
        
        print(colored(f"  [KG Analyzer] Analyzing expansion target KG connectivity (iter {iteration})...", "blue"))

        expansion_targets = state.get("expansion_targets", [])
        target_genes = [t.get("target") for t in expansion_targets if t.get("target")]
        kg_data = state.get("expansion_kg_raw_data")
        tf_df = state.get("tf_activity_df")

        if not self.config.use_kg_evidence or not kg_data:
            print(colored("    -> No KG data for expansion targets", "yellow"))
            return {"expansion_kg_analysis": None}

        prompt = generate_kg_analysis_prompt(
            targets=target_genes,
            kg_data=kg_data,
            tf_activity_df=tf_df,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"expansion_kg_analyzer_iter_{iteration}")
        self.logger.log_json(f"expansion_kg_analysis_iter_{iteration}", result)

        return {"expansion_kg_analysis": result}

    def analyze_expansion_dti(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: DTI Analyzer Agent for expansion targets."""
        iteration = state.get("expansion_iteration", 1)
        print(colored(f"  [DTI Analyzer] Analyzing expansion target DTI predictions (iter {iteration})...", "blue"))

        expansion_targets = state.get("expansion_targets", [])
        target_genes = [t.get("target") for t in expansion_targets if t.get("target")]
        dti_predictions = state.get("expansion_dti_raw_data")
        dti_provider_predictions = state.get("expansion_dti_provider_predictions")
        smiles = state.get("smiles")

        if not self.config.use_dti_evidence or not (dti_predictions or dti_provider_predictions):
            print(colored("    -> No DTI data for expansion targets", "yellow"))
            return {"expansion_dti_analysis": None}

        prompt = generate_dti_analysis_prompt(
            targets=target_genes,
            dti_predictions=dti_predictions,
            provider_predictions=dti_provider_predictions,
            provider=self.config.dti_provider,
            smiles=smiles,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"expansion_dti_analyzer_iter_{iteration}")
        self.logger.log_json(f"expansion_dti_analysis_iter_{iteration}", result)

        return {"expansion_dti_analysis": result}

    def analyze_expansion_xpr(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: XPR Analyzer Agent for expansion targets."""
        iteration = state.get("expansion_iteration", 1)
        print(colored(f"  [XPR Analyzer] Analyzing expansion target XPR signatures (iter {iteration})...", "blue"))

        expansion_targets = state.get("expansion_targets", [])
        target_genes = [t.get("target") for t in expansion_targets if t.get("target")]
        xpr_data = state.get("expansion_xpr_raw_data")
        sample_id = state.get("sample_id")

        if not self.config.use_xpr_evidence or not xpr_data:
            print(colored("    -> No XPR data for expansion targets", "yellow"))
            return {"expansion_xpr_analysis": None}

        prompt = generate_xpr_analysis_prompt(
            targets=target_genes,
            xpr_data=xpr_data,
            sample_id=sample_id,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"expansion_xpr_analyzer_iter_{iteration}")
        self.logger.log_json(f"expansion_xpr_analysis_iter_{iteration}", result)

        return {"expansion_xpr_analysis": result}

    def evaluate_expansion(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Expansion Evaluator Agent - decide continue/stop and update supported targets."""
        print(colored("  [Expansion Evaluator] Synthesizing expansion analyses...", "blue"))

        expansion_targets = state.get("expansion_targets", [])
        target_genes = [t.get("target") for t in expansion_targets if t.get("target")]
        
        kg_analysis = state.get("expansion_kg_analysis")
        dti_analysis = state.get("expansion_dti_analysis")
        xpr_analysis = state.get("expansion_xpr_analysis")
        
        expansion_iteration = state.get("expansion_iteration", 1)
        max_iterations = self.config.max_expansion_iterations
        previously_explored = state.get("previously_explored_targets", [])

        prompt = generate_expansion_evaluator_prompt(
            expansion_targets=target_genes,
            kg_analysis=kg_analysis,
            dti_analysis=dti_analysis,
            xpr_analysis=xpr_analysis,
            current_iteration=expansion_iteration,
            max_iterations=max_iterations,
            previously_explored_targets=previously_explored,
        )
        result = invoke_llm(prompt, self.llm, self.logger, f"expansion_evaluator_{expansion_iteration}")
        self.logger.log_json(f"expansion_evaluator_{expansion_iteration}", result)

        # Default values
        should_continue = False
        supported = state.get("supported_targets", {})
        unsupported = state.get("unsupported_targets", {})
        previously_explored = list(state.get("previously_explored_targets", []))

        if result:
            should_continue = result.get("should_continue_expansion", False)
            
            # Check iteration limit
            if expansion_iteration >= max_iterations:
                should_continue = False
                print(colored(f"  -> Max expansion iterations ({max_iterations}) reached", "yellow"))

            # Add ONLY supported expansion targets to supported_targets
            # New format: supported_expansion_targets vs unsupported_expansion_targets
            for exp_target in result.get("supported_expansion_targets", []):
                target = exp_target.get("target")
                is_supported = exp_target.get("is_supported", True)  # default true for this list
                if target and is_supported:
                    if target not in supported:
                        supported[target] = {
                            "evidence_type": "in_silico_expansion",
                            "confidence": exp_target.get("confidence", 0.5),
                            "rank": exp_target.get("rank"),
                            "rationale": f"[EXPANSION iter {expansion_iteration}] {exp_target.get('rationale', 'Expansion target')}",
                        }
                        print(colored(f"    + Added supported expansion target: {target}", "green"))
                    
                    # Add to previously_explored for next iteration
                    if target not in previously_explored:
                        previously_explored.append(target)

            # Track unsupported expansion targets with detailed info for report
            for exp_target in result.get("unsupported_expansion_targets", []):
                target = exp_target.get("target")
                if target:
                    if target not in previously_explored:
                        previously_explored.append(target)
                    # Store unsupported target info for Final Report
                    unsupported[target] = {
                        "source": "expansion",
                        "iteration": expansion_iteration,
                        "rationale": exp_target.get("rationale", "Insufficient evidence in expansion"),
                        "confidence": exp_target.get("confidence", 0.0),
                    }
                    print(colored(f"    - Unsupported expansion target: {target}", "yellow"))

            if should_continue:
                print(colored(f"  -> Continue expansion (iteration {expansion_iteration + 1})", "yellow"))
            else:
                print(colored("  -> Expansion complete", "green"))

        return {
            "expansion_evaluator_decision": result,
            "should_continue_expansion": should_continue,
            "supported_targets": supported,
            "unsupported_targets": unsupported,
            "previously_explored_targets": previously_explored,
        }

    # =========================================================================
    # Final Report (Ranked CSV + MoA Narrative)
    # =========================================================================

    def generate_final_report(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Generate final MoA report with ranked targets CSV, narrative, and comprehensive report."""
        self.logger.set_phase(RunLogger.PHASE_REPORT)
        print(colored("=== Generating Final Report ===", "cyan"))

        supported = state.get("supported_targets", {})
        unsupported = state.get("unsupported_targets", {})
        refined_plan = state.get("refined_plan", {})
        
        self.logger.log_json("supported_targets", supported)
        self.logger.log_json("unsupported_targets", unsupported)
        
        # Separate expansion targets from original targets
        expansion_targets = {
            k: v for k, v in supported.items() 
            if v.get("evidence_type") == "in_silico_expansion"
        }
        original_count = sum(1 for t in supported.values() if t.get("evidence_type") == "in_silico")
        expansion_count = len(expansion_targets)
        
        print(colored(f"  Original targets: {original_count}, Expansion targets: {expansion_count}", "green"))
        print(colored(f"  Unsupported targets: {len(unsupported)}", "yellow"))
        
        # Collect initial evidence for reports
        initial_evidence = {
            "structure_summary": state.get("structure_summary"),
            "expression_summary": state.get("expression_summary"),
            "pathway_summary": state.get("pathway_summary"),
            "deg_summary": state.get("deg_summary"),
        }
        
        if not supported:
            # Generate failure report with enhanced inputs
            # Use plan_history to show all hypothesis attempts (reflection/replan iterations)
            plan_history = state.get("plan_history", [])
            prompt = generate_failure_analysis_prompt(
                initial_evidence=initial_evidence,
                plan_history=plan_history,
                unsupported_targets=unsupported,
            )
            report = invoke_llm_text(prompt, self.llm, self.logger, "failure_analysis")
            self.logger.log_text("failure_report", report)
            return {"failure_report": report}

        # Step 1: Generate ranked targets (refined_plan + expansion_targets)
        print(colored("  - Generating ranked targets CSV...", "green"))
        ranked_prompt = generate_ranked_targets_prompt(
            refined_plan=refined_plan,
            expansion_targets=expansion_targets,
        )
        ranked_result = invoke_llm(ranked_prompt, self.llm, self.logger, "ranked_targets")
        
        # Convert to CSV string
        ranked_csv = "rank,gene_symbol,source,rationale\n"
        if ranked_result and "ranked_targets" in ranked_result:
            for item in ranked_result["ranked_targets"]:
                rank = item.get("rank", "")
                gene = item.get("gene_symbol", "")
                source = item.get("source", "original")
                rationale = item.get("rationale", "").replace('"', "'").replace("\n", " ")
                ranked_csv += f'{rank},"{gene}","{source}","{rationale}"\n'
        
        self.logger.log_text("ranked_targets", ranked_csv)
        
        # Step 2: Generate MoA narrative (DrugBank-style, no evidence scores)
        print(colored("  - Generating MoA narrative (DrugBank-style)...", "green"))
        ranked_targets_list = ranked_result.get("ranked_targets", []) if ranked_result else []
        exp_ctx = state.get("experimental_context", {})
        
        moa_prompt = generate_moa_narrative_prompt(
            ranked_targets=ranked_targets_list,
            drug_type=exp_ctx.get("drug_type"),
            cell_id=exp_ctx.get("cell_id"),
            dosage=exp_ctx.get("dosage"),
            time=exp_ctx.get("time"),
        )
        moa_result = invoke_llm(moa_prompt, self.llm, self.logger, "moa_narrative")
        
        moa_narrative = ""
        if moa_result:
            moa_narrative = moa_result.get("moa_narrative", "")
            self.logger.log_json("moa_narrative_full", moa_result)
        
        self.logger.log_text("moa_narrative", moa_narrative)
        
        # Step 3: Generate comprehensive Final Report with evidence
        print(colored("  - Generating comprehensive Final Report...", "green"))
        final_report_prompt = generate_comprehensive_final_report_prompt(
            ranked_targets=ranked_targets_list,
            moa_narrative=moa_narrative,
            unsupported_targets=unsupported,
            initial_evidence=initial_evidence,
            refined_plan=refined_plan,
            experimental_context=exp_ctx,
        )
        final_report = invoke_llm_text(final_report_prompt, self.llm, self.logger, "final_report")
        self.logger.log_text("final_report", final_report)

        return {
            "ranked_targets_csv": ranked_csv,
            "moa_narrative": moa_narrative,
            "final_report": final_report,
        }

    def evaluate_report(self, state: MoAgentState) -> Dict[str, Any]:
        """Node: Convert report to structured JSON."""
        print(colored("=== Evaluating Report ===", "cyan"))

        report = state.get("final_report", "")
        if not report:
            return {}

        prompt = generate_json_evaluation_prompt(report)
        result = invoke_llm(prompt, self.llm, self.logger, "evaluation")
        self.logger.log_json("evaluation", result)

        return {"evaluation_json": result}


# =============================================================================
# Workflow Builder
# =============================================================================


def build_workflow(agent: MoAgent, config: MoAgentConfig) -> StateGraph:
    """Build LangGraph workflow for MoAgent with multi-agent in-silico verification."""
    workflow = StateGraph(MoAgentState)

    # Add nodes
    workflow.add_node("gather_evidence", agent.gather_evidence)
    workflow.add_node("summarize_evidence", agent.summarize_evidence)
    workflow.add_node("integrate_evidence", agent.integrate_evidence)
    workflow.add_node("create_plan", agent.create_verification_plan)
    
    # Refinement nodes
    workflow.add_node("refine_reflection", agent.refine_reflection)
    
    # Multi-agent in-silico verification nodes
    workflow.add_node("gather_in_silico_data", agent.gather_in_silico_data)
    workflow.add_node("analyze_kg", agent.analyze_kg)
    workflow.add_node("analyze_dti", agent.analyze_dti)
    workflow.add_node("analyze_xpr", agent.analyze_xpr)
    workflow.add_node("evaluate_in_silico", agent.evaluate_in_silico)
    
    # Expansion nodes (mirroring in-silico verification)
    workflow.add_node("expand_plan", agent.create_expansion_plan)
    workflow.add_node("gather_expansion_data", agent.gather_expansion_in_silico_data)
    workflow.add_node("analyze_expansion_kg", agent.analyze_expansion_kg)
    workflow.add_node("analyze_expansion_dti", agent.analyze_expansion_dti)
    workflow.add_node("analyze_expansion_xpr", agent.analyze_expansion_xpr)
    workflow.add_node("evaluate_expansion", agent.evaluate_expansion)
    
    # Report nodes
    workflow.add_node("report", agent.generate_final_report)
    # workflow.add_node("evaluate", agent.evaluate_report)

    # Entry
    workflow.set_entry_point("gather_evidence")

    # Phase 1 chain
    workflow.add_edge("gather_evidence", "summarize_evidence")

    def should_integrate(state):
        return "integrate_evidence" if config.enable_integrator else "create_plan"

    workflow.add_conditional_edges(
        "summarize_evidence",
        should_integrate,
        {"integrate_evidence": "integrate_evidence", "create_plan": "create_plan"},
    )
    workflow.add_edge("integrate_evidence", "create_plan")

    # Phase 2: Plan -> Route to specific refinement strategy
    def route_refinement(state):
        if config.refinement_strategy == RefinementStrategy.NONE:
            return "gather_in_silico_data"
        elif config.refinement_strategy == RefinementStrategy.REFLECTION:
            return "refine_reflection"
        return "gather_in_silico_data"

    workflow.add_conditional_edges(
        "create_plan",
        route_refinement,
        {
            "gather_in_silico_data": "gather_in_silico_data",
            "refine_reflection": "refine_reflection",
        },
    )

    # All refinement nodes lead to in-silico data gathering
    workflow.add_edge("refine_reflection", "gather_in_silico_data")

    # Phase 3: Multi-agent in-silico verification pipeline
    workflow.add_edge("gather_in_silico_data", "analyze_kg")
    workflow.add_edge("analyze_kg", "analyze_dti")
    workflow.add_edge("analyze_dti", "analyze_xpr")
    workflow.add_edge("analyze_xpr", "evaluate_in_silico")

    # After evaluator: replan, expand, or report
    def after_evaluator(state):
        if (
            state.get("should_replan")
            and state.get("replan_count", 0) < config.max_replans
        ):
            return "create_plan"  # Replan
        if config.enable_target_expansion and state.get("supported_targets"):
            return "expand_plan"
        return "report"

    workflow.add_conditional_edges(
        "evaluate_in_silico",
        after_evaluator,
        {
            "create_plan": "create_plan",
            "expand_plan": "expand_plan",
            "report": "report",
        },
    )

    # Phase 4: Iterative expansion verification pipeline
    # expand_plan -> gather_expansion_data -> analyze_kg -> analyze_dti -> analyze_xpr -> evaluate_expansion
    def should_run_expansion_verification(state):
        expansion_targets = state.get("expansion_targets", [])
        if expansion_targets:
            return "gather_expansion_data"
        return "report"  # No expansion targets, go to report

    workflow.add_conditional_edges(
        "expand_plan",
        should_run_expansion_verification,
        {
            "gather_expansion_data": "gather_expansion_data",
            "report": "report",
        },
    )

    workflow.add_edge("gather_expansion_data", "analyze_expansion_kg")
    workflow.add_edge("analyze_expansion_kg", "analyze_expansion_dti")
    workflow.add_edge("analyze_expansion_dti", "analyze_expansion_xpr")
    workflow.add_edge("analyze_expansion_xpr", "evaluate_expansion")

    # After expansion evaluator: continue expansion or report
    def after_expansion_evaluator(state):
        if (
            state.get("should_continue_expansion")
            and state.get("expansion_iteration", 0) < config.max_expansion_iterations
        ):
            return "expand_plan"  # Continue expansion
        return "report"

    workflow.add_conditional_edges(
        "evaluate_expansion",
        after_expansion_evaluator,
        {
            "expand_plan": "expand_plan",
            "report": "report",
        },
    )

    # Final
    # workflow.add_edge("report", "evaluate")
    # workflow.add_edge("evaluate", END)
    workflow.add_edge("report", END)

    return workflow


# =============================================================================
# Main
# =============================================================================


def main():
    """Main entry point."""
    parser = argparse.ArgumentParser(
        description="MoAgent - Modular MoA Prediction",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Query input
    parser.add_argument(
        "--sample_id",
        type=str,
        default=None,
        help="LINCS sample ID to analyze. Optional when using --query-id.",
    )
    parser.add_argument(
        "--query-id",
        type=str,
        default=None,
        help="External query identifier used for logging and reports.",
    )
    parser.add_argument(
        "--smiles",
        type=str,
        default=None,
        help="External query compound SMILES. Overrides LINCS metadata SMILES when provided.",
    )
    parser.add_argument(
        "--expression-file",
        type=str,
        default=None,
        help=(
            "External expression signature file paired with --smiles. Supports long CSV/TSV "
            "(gene_symbol,z_score), GCT-like Name/sample tables, and one-row wide matrices."
        ),
    )
    parser.add_argument(
        "--expression-gene-column",
        type=str,
        default=None,
        help="Gene column name for external expression files when it cannot be inferred.",
    )
    parser.add_argument(
        "--expression-value-column",
        type=str,
        default=None,
        help="Expression value/sample column for external expression files when it cannot be inferred.",
    )
    parser.add_argument(
        "--expression-format",
        type=str,
        default="auto",
        choices=["auto", "zscore", "deseq"],
        help=(
            "External expression input format. 'auto' detects DESeq2 result tables "
            "from log2FoldChange/stat/padj columns."
        ),
    )
    parser.add_argument(
        "--expression-search-method",
        type=str,
        default="auto",
        choices=["auto", "cosine", "pearson", "gsea"],
        help=(
            "Expression similarity method for external inputs. 'auto' uses cosine "
            "for z-score-like signatures and GSEA connectivity for DESeq inputs."
        ),
    )
    parser.add_argument(
        "--expression-search-direction",
        type=str,
        default="same",
        choices=["same", "reverse", "both"],
        help="For GSEA expression search, rank same-direction, reverse, or absolute connectivity.",
    )
    parser.add_argument(
        "--expression-gsea-top-k",
        type=int,
        default=100,
        help="Number of up/down query genes to use per direction for GSEA connectivity.",
    )
    parser.add_argument(
        "--deseq-alpha",
        type=float,
        default=0.05,
        help="Adjusted p-value/FDR cutoff for DESeq DEG gene sets.",
    )
    parser.add_argument(
        "--deseq-lfc-threshold",
        type=float,
        default=1.0,
        help="Absolute log2 fold-change cutoff for DESeq DEG gene sets.",
    )
    parser.add_argument(
        "--deseq-score-column",
        type=str,
        default=None,
        help="Optional DESeq ranking score column. Defaults to stat, then signed -log10(FDR), then log2FoldChange.",
    )
    
    # LLM
    parser.add_argument(
        "--llm_provider",
        type=str,
        default="openai",
        choices=["openai", "google", "bizrouter"],
        help="LLM provider to use (default: openai)"
    )
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--bizrouter_api_key",
        type=str,
        default=None,
        help="BizRouter API key (can also use BIZROUTER_API_KEY env var)"
    )

    # Data
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Project data/work directory. Defaults to MOAGENT_BASE_DIR or the repository root.",
    )
    parser.add_argument("--cell_id", type=str, default="A549")
    parser.add_argument("--max_results", type=int, default=20)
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
    
    # Experimental context (260119_PROMPT.md)
    parser.add_argument(
        "--drug_type",
        type=str,
        default=None,
        help="Drug therapeutic/chemical class (e.g., 'Anti-cancer', 'Protein Kinase Inhibitor')",
    )
    parser.add_argument(
        "--deg_top_k",
        type=int,
        default=50,
        help="Number of top DEGs to use for each direction (up/down)",
    )

    # Ablation toggles
    parser.add_argument(
        "--no-abstraction", action="store_true", help="[L1] Skip summarization"
    )
    parser.add_argument("--no-integrator", action="store_true", help="Skip integration")
    parser.add_argument(
        "--no-in-silico", action="store_true", help="[L3] Skip in-silico"
    )
    parser.add_argument(
        "--no-expansion", action="store_true", help="[L5] Skip expansion"
    )

    # Evidence type toggles
    parser.add_argument(
        "--no-structure",
        action="store_true",
        help="Disable structural similarity evidence",
    )
    parser.add_argument(
        "--no-expression",
        action="store_true",
        help="Disable expression similarity evidence",
    )
    parser.add_argument(
        "--no-pathway", action="store_true", help="Disable pathway activity evidence"
    )
    parser.add_argument(
        "--no-tf", action="store_true", help="Disable TF activity evidence"
    )

    # In-silico verification evidence toggles
    parser.add_argument(
        "--no-kg", action="store_true", help="Disable KG connectivity evidence"
    )
    parser.add_argument(
        "--no-dti", action="store_true", help="Disable DTI model predictions"
    )
    parser.add_argument(
        "--no-xpr", action="store_true", help="Disable XPR knockdown signatures"
    )

    # DTI model configuration
    parser.add_argument(
        "--dti-provider",
        type=str,
        default=None,
        choices=["deepdta", "deepdtagen", "bindingdb", "boltz"],
        help=(
            "Single DTI provider to use for this run: deepdta, bindingdb, or boltz. "
            "Use separate runs to compare providers."
        ),
    )
    parser.add_argument(
        "--dti_model",
        type=str,
        default="bindingdb",
        choices=["bindingdb", "davis", "kiba"],
        help="DeepDTAGen model variant (default: bindingdb)",
    )
    parser.add_argument(
        "--dti_device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
        help="Device for DTI model inference (default: cpu)",
    )
    parser.add_argument(
        "--dti_python",
        type=str,
        default=None,
        help="Path to DeepDTAGen environment python executable",
    )
    parser.add_argument(
        "--dti_assets_dir",
        type=str,
        default=None,
        help="Directory for DeepDTAGen model assets (weights/tokenizers)",
    )
    parser.add_argument(
        "--dti_verbose",
        action="store_true",
        help="Enable verbose output for DTI subprocess",
    )
    parser.add_argument("--boltz-device", type=str, default="cpu")
    parser.add_argument("--boltz-cache-dir", type=str, default=None)
    parser.add_argument("--boltz-timeout", type=int, default=1800)
    parser.add_argument("--boltz-recycling-steps", type=int, default=3)
    parser.add_argument("--boltz-diffusion-samples", type=int, default=1)
    parser.add_argument("--boltz-sampling-steps", type=int, default=50)
    parser.add_argument(
        "--boltz-max-targets",
        type=int,
        default=3,
        help="Maximum targets to run through Boltz in one MoAgent run; 0 means no cap.",
    )
    parser.add_argument("--boltz-use-msa-server", action="store_true")
    parser.add_argument("--boltz-no-potentials", action="store_true")
    parser.add_argument(
        "--use-bindingdb-oracle",
        action="store_true",
        help="Use BindingDB API as oracle instead of DTI model (for benchmarking)",
    )

    # Refinement
    parser.add_argument(
        "--refinement",
        type=str,
        default="reflection",
        choices=["none", "reflection"],
    )

    # Workflow
    parser.add_argument("--max_replans", type=int, default=3)
    parser.add_argument(
        "--max-expansion-iterations",
        type=int,
        default=1,
        help="Maximum number of target expansion iterations (default: 1)",
    )

    # Logging
    parser.add_argument("--logging", action="store_true")
    parser.add_argument("--log_dir", type=str, default="log")
    parser.add_argument(
        "--precompute-only",
        action="store_true",
        help="Only gather and save evidence data (no LLM inference). Useful for precomputing evidence.",
    )
    
    # Gene filtering
    parser.add_argument(
        "--exclude-genes",
        type=str,
        nargs="+",
        default=None,
        help="List of genes to exclude from similarity search results (e.g., --exclude-genes EGFR BRAF MTOR)",
    )

    # Neo4j
    parser.add_argument("--neo4j_url", type=str, default="bolt://localhost:7687")
    parser.add_argument("--neo4j_user", type=str, default="neo4j")
    parser.add_argument("--neo4j_password", type=str, default=None)

    args = parser.parse_args()
    is_external_query = bool(args.query_id or args.expression_file)
    run_id = args.query_id or args.sample_id
    if not run_id:
        parser.error("Provide --sample_id for LINCS mode or --query-id for external query mode.")
    if is_external_query and not args.smiles:
        parser.error("External query mode requires --smiles. Add --expression-file when transcriptomic evidence is available.")
    try:
        dti_provider = parse_dti_provider(
            args.dti_provider,
            use_bindingdb_oracle=getattr(args, 'use_bindingdb_oracle', False),
        )
    except ValueError as exc:
        parser.error(str(exc))

    config = MoAgentConfig(
        enable_abstraction=not args.no_abstraction,
        enable_integrator=not args.no_integrator,
        enable_in_silico_verification=not args.no_in_silico,
        enable_target_expansion=not args.no_expansion,
        use_structure_evidence=not args.no_structure,
        use_expression_evidence=not args.no_expression,
        use_pathway_evidence=not args.no_pathway,
        use_tf_evidence=not args.no_tf,
        use_kg_evidence=not args.no_kg,
        use_dti_evidence=not args.no_dti,
        use_xpr_evidence=not args.no_xpr,
        use_bindingdb_oracle=getattr(args, 'use_bindingdb_oracle', False),
        dti_provider=dti_provider,
        refinement_strategy=RefinementStrategy(args.refinement),
        max_replans=args.max_replans,
        max_expansion_iterations=getattr(args, 'max_expansion_iterations', 3),
        max_compound_results=args.max_results,
        temperature=args.temperature,
        exclude_genes=getattr(args, 'exclude_genes', None),
        drug_type=args.drug_type,
        deg_top_k=args.deg_top_k,
        logging_enabled=args.logging,
        log_dir=args.log_dir,
    )

    # LLM
    if args.llm_provider == "openai":
        llm = ChatOpenAI(model_name=args.model, temperature=args.temperature)
    elif args.llm_provider == "google":
        llm = ChatGoogleGenerativeAI(model=args.model, temperature=args.temperature)
    elif args.llm_provider == "bizrouter":
        api_key = args.bizrouter_api_key or os.environ.get("BIZROUTER_API_KEY")
        llm = BizRouterLLM(
            model=args.model,
            temperature=args.temperature,
            api_key=api_key
        )
    else:
        raise ValueError(f"Unknown LLM provider: {args.llm_provider}")

    print(f"LLM Provider: {args.llm_provider}/{args.model}")
    print(f"Refinement: {config.refinement_strategy.value}")
    print(f"DTI provider: {config.dti_provider}")

    # Toolkits
    CODE_DIR = package_dir()
    BASE_DIR = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    print("Loading toolkits...")

    lincs_toolkit = LINCSToolkit(
        str(BASE_DIR),
        cell_id=args.cell_id,
        gctx_dir=args.gctx_dir,
        train_sample_id_path=args.train_sample_id_path,
        test_sample_id_path=args.test_sample_id_path,
    )
    bindingdb_toolkit = BindingDBToolkit(str(BASE_DIR))

    kg_toolkit = None
    if config.use_kg_evidence:
        neo4j_password = os.environ.get("NEO4J_PASSWORD", args.neo4j_password)
        kg_toolkit = KGToolkit(
            str(BASE_DIR), args.neo4j_url, args.neo4j_user, neo4j_password
        )
    else:
        print("KG evidence disabled; skipping Neo4j connection.")

    # DTI runners (optional - only if DTI evidence is enabled)
    dti_runner = None
    boltz_runner = None
    if config.use_dti_evidence and config.dti_provider == "deepdta":
        dti_python = resolve_dti_python(args.dti_python, BASE_DIR)
        dti_script = CODE_DIR / "dti_toolkit.py"
        deepdtagen_dir = BASE_DIR / "external" / "codes" / "DeepDTAGen"
        dti_assets_dir = args.dti_assets_dir
        if dti_assets_dir is None:
            # 1. New structured weights path
            candidate = BASE_DIR / "external" / "weights" / "DeepDTAGen"
            if (candidate / "models").is_dir():
                dti_assets_dir = str(candidate)
            else:
                # 2. Legacy fallback
                candidate = BASE_DIR / "dependencies" / "deepdtagen"
                if (candidate / "models").is_dir():
                    dti_assets_dir = str(candidate)
                else:
                    candidate = BASE_DIR / "external" / "DeepDTAGen"
                    if (candidate / "models").is_dir() or (candidate / "data").is_dir():
                        dti_assets_dir = str(candidate)
        if not dti_python or not os.path.exists(dti_python):
            print(
                colored(
                    "  Warning: DTI python not found. DTI predictions disabled.",
                    "yellow",
                )
            )
        elif not deepdtagen_dir.is_dir():
            print(
                colored(
                    "  Warning: DeepDTAGen submodule not initialized. "
                    "DTI predictions disabled.",
                    "yellow",
                )
            )
        elif not dti_script.exists():
            print(
                colored(
                    "  Warning: DTI runner script missing. DTI predictions disabled.",
                    "yellow",
                )
            )
        else:
            dti_runner = DTIExternalRunner(
                base_dir=str(BASE_DIR),
                python_path=dti_python,
                script_path=str(dti_script),
                model_name=args.dti_model,
                device=args.dti_device,
                assets_dir=dti_assets_dir,
                verbose=args.dti_verbose,
            )
    elif config.use_dti_evidence and config.dti_provider == "bindingdb":
        print("Using BindingDB as the selected DTI provider.")
    elif config.use_dti_evidence and config.dti_provider == "boltz":
        try:
            from .boltz_toolkit import BoltzExternalRunner

            boltz_runner = BoltzExternalRunner(
                base_dir=str(BASE_DIR),
                device=args.boltz_device,
                cache_dir=args.boltz_cache_dir,
                recycling_steps=args.boltz_recycling_steps,
                diffusion_samples=args.boltz_diffusion_samples,
                sampling_steps=args.boltz_sampling_steps,
                use_msa_server=args.boltz_use_msa_server,
                use_potentials=not args.boltz_no_potentials,
                prediction_timeout=args.boltz_timeout,
                max_targets=args.boltz_max_targets,
            )
            if not boltz_runner.is_available():
                print(colored("  Warning: boltz executable not found. Boltz DTI disabled.", "yellow"))
                boltz_runner = None
        except Exception as e:
            print(colored(f"  Warning: Boltz runner could not be initialized: {e}", "yellow"))

    logger = RunLogger(run_id, args.log_dir, args.logging)

    agent = MoAgent(
        llm=llm,
        lincs_toolkit=lincs_toolkit,
        bindingdb_toolkit=bindingdb_toolkit,
        kg_toolkit=kg_toolkit,
        config=config,
        logger=logger,
        dti_runner=dti_runner,
        boltz_runner=boltz_runner,
    )

    workflow = build_workflow(agent, config)
    app = workflow.compile()

    # Save visualization
    try:
        # from langchain_core.runnables.graph import MermaidDrawMethod
        # img = app.get_graph().draw_mermaid_png(draw_method=MermaidDrawMethod.PYPPETEER)
        img = app.get_graph().draw_mermaid_png()
        with open("workflow.png", "wb") as f:
            f.write(img)
        print("Saved workflow visualization")
    except Exception as e:
        print(f"Could not save visualization: {e}")

    # Initial state
    initial_state = {
        "sample_id": run_id,
        "cell_id": args.cell_id,
        "smiles": args.smiles,
        "is_external_query": is_external_query,
        "expression_file": args.expression_file,
        "expression_gene_column": args.expression_gene_column,
        "expression_value_column": args.expression_value_column,
        "expression_format": args.expression_format,
        "expression_search_method": args.expression_search_method,
        "expression_search_direction": args.expression_search_direction,
        "expression_gsea_top_k": args.expression_gsea_top_k,
        "deseq_alpha": args.deseq_alpha,
        "deseq_lfc_threshold": args.deseq_lfc_threshold,
        "deseq_score_column": args.deseq_score_column,
        "query_expression_df": None,
        # Experimental context (260119_PROMPT.md)
        "experimental_context": None,
        # Phase 1: Evidence
        "similar_compounds_structure_df": None,
        "similar_compounds_signature_df": None,
        "pathway_activity_df": None,
        "tf_activity_df": None,
        "deg_df": None,  # DEG Agent (260119_PROMPT.md)
        # Phase 1: Summaries
        "structure_summary": None,
        "expression_summary": None,
        "pathway_summary": None,
        "deg_summary": None,  # DEG Agent (260119_PROMPT.md)
        "integrated_summary": None,
        # Phase 2: Planning
        "verification_plan": None,
        "plan_history": [],
        # Phase 3: Multi-agent in-silico verification
        "kg_raw_data": None,
        "dti_raw_predictions": None,
        "dti_provider_predictions": None,
        "dti_provider_payloads": None,
        "xpr_raw_data": None,
        "insilico_targets": [],
        "kg_analysis": None,
        "dti_analysis": None,
        "xpr_analysis": None,
        "evaluator_decision": None,
        "refined_plan": None,
        "verification_history": [],
        # Targets
        "supported_targets": {},
        "unsupported_targets": {},
        # Phase 4: Expansion
        "expansion_targets": [],
        "expansion_iteration": 0,
        "previously_explored_targets": [],
        "expansion_kg_raw_data": None,
        "expansion_dti_raw_data": None,
        "expansion_dti_provider_predictions": None,
        "expansion_dti_provider_payloads": None,
        "expansion_xpr_raw_data": None,
        "expansion_kg_analysis": None,
        "expansion_dti_analysis": None,
        "expansion_xpr_analysis": None,
        "expansion_evaluator_decision": None,
        "should_continue_expansion": False,
        # Control flow
        "replan_count": 0,
        "should_replan": False,
        "workflow_complete": False,
        # Outputs
        "ranked_targets_csv": None,
        "moa_narrative": None,
        "final_report": None,
        "evaluation_json": None,
        "failure_report": None,
    }

    print(f"\n{'=' * 60}")
    print(f"Running MoAgent: {run_id}")
    print(f"{'=' * 60}\n")

    # Precompute-only mode: gather evidence and save, then exit
    if getattr(args, 'precompute_only', False):
        print(colored("=== PRECOMPUTE-ONLY MODE ===", "yellow"))
        print("Gathering evidence data without LLM inference...")
        
        # Run perception and evidence gathering
        initial_state["sample_id"] = run_id
        initial_state["cell_id"] = args.cell_id
        
        # Gather evidence (includes perception of context and SMILES)
        evidence_result = agent.gather_evidence(initial_state)
        initial_state.update(evidence_result)
        
        print(colored("\n=== Evidence Data Saved ===", "green"))
        print(f"Log directory: {logger.log_dir}")
        print("Precompute complete. Exiting without LLM inference.")
        return

    final_state = app.invoke(initial_state, {"recursion_limit": 5000})

    # Output
    print(f"\n{'=' * 60}")
    print("RESULTS")
    print(f"{'=' * 60}\n")

    # Display ranked targets CSV
    if final_state.get("ranked_targets_csv"):
        print(colored("=== Ranked Target Proteins (CSV) ===", "magenta"))
        print(final_state["ranked_targets_csv"])

    # Display MoA narrative
    if final_state.get("moa_narrative"):
        print(colored("\n=== Mechanism of Action ===", "magenta"))
        print(final_state["moa_narrative"])

    if final_state.get("evaluation_json"):
        print(colored("\n=== Evaluation ===", "magenta"))
        print(json.dumps(final_state["evaluation_json"], indent=2))

    if final_state.get("failure_report"):
        print(colored("\n=== Failure Analysis ===", "red"))
        print(final_state["failure_report"])

    print(colored("\n=== Supported Targets ===", "green"))
    for target, info in final_state.get("supported_targets", {}).items():
        etype = info.get("evidence_type", "unknown")
        conf = info.get("confidence", "?")
        print(f"  [{etype.upper()}] {target} ({conf})")

    print(colored("\n=== Unsupported Targets ===", "yellow"))
    for target, info in list(final_state.get("unsupported_targets", {}).items())[:10]:
        source = info.get("source", "unknown")
        rationale = info.get("rationale", "No rationale")[:80]
        print(f"  [{source.upper()}] {target}: {rationale}...")


if __name__ == "__main__":
    main()
