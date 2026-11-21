"""
React Agent - Single ReAct Agent for Drug Mechanism of Action Prediction.

This module implements a ReAct (Reasoning + Acting) agent that uses the same
tools as MoAgent but operates as a single agent instead of multi-agent workflow.

Designed for comparison with MoAgent to evaluate multi-agent vs single-agent approaches.

Output format matches naive_llm.py and MoAgent's final output:
- Ranked targets JSON with confidence scores
- DrugBank-style MoA narrative
"""

import argparse
import os
import json
import re
import shutil
from pathlib import Path
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, List, Optional, Any

import pandas as pd
from termcolor import colored

from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.agents import AgentExecutor, create_react_agent
from langchain_classic.prompts import PromptTemplate

# from langchain.agents.agent import AgentExecutor
# from langchain.agents import create_react_agent
# from langchain_core.prompts import PromptTemplate

# Local imports
from .lincs_toolkit import LINCSToolkit
from .bindingdb_toolkit import BindingDBToolkit
from .kg_toolkit import KGToolkit
from .dti_toolkit import DTIExternalRunner
from .bizrouter_llm import (
    BizRouterLLM,
    normalize_bizrouter_base_url,
    normalize_bizrouter_model,
)
from .react_toolkit import ReactToolkit
from .paths import package_dir, project_root


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class ReactAgentConfig:
    """Configuration for React Agent."""
    
    # Evidence toggles
    use_structure_evidence: bool = True
    use_expression_evidence: bool = True
    use_pathway_evidence: bool = True
    use_tf_evidence: bool = True
    use_deg_evidence: bool = True
    
    # In-silico verification toggles
    use_kg_evidence: bool = True
    use_dti_evidence: bool = True
    use_bindingdb_evidence: bool = True
    use_xpr_evidence: bool = True
    use_bindingdb_oracle: bool = False  # Use BindingDB as DTI oracle (replaces DTI model)
    
    # Experimental context
    drug_type: Optional[str] = None
    deg_top_k: int = 50
    
    # Workflow settings
    max_results: int = 20
    temperature: float = 0.0
    exclude_genes: Optional[List[str]] = None
    max_iterations: int = 20  # Max ReAct iterations
    
    # Logging
    logging_enabled: bool = False
    log_dir: str = "log"


# =============================================================================
# Logger
# =============================================================================


class RunLogger:
    """Logger for React Agent runs."""
    
    INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
    PHASE_REACT = "P1_react"
    
    def __init__(self, sample_id: str, log_dir: str = "log", enabled: bool = False):
        self.enabled = enabled
        self.log_path = None
        self.prompt_count = 0
        
        if enabled:
            safe_id = self.INVALID_CHARS.sub("_", sample_id)[:80]
            self.log_path = os.path.join(log_dir, safe_id)
            os.makedirs(self.log_path, exist_ok=True)
            os.makedirs(os.path.join(self.log_path, "prompts"), exist_ok=True)
            
            with open(os.path.join(self.log_path, "run.log"), "w") as f:
                f.write(f"{'=' * 60}\n")
                f.write("React Agent Run Log\n")
                f.write(f"{'=' * 60}\n")
                f.write(f"Timestamp: {datetime.now().isoformat()}\n")
                f.write(f"Sample ID: {sample_id}\n")
                f.write(f"{'=' * 60}\n\n")
    
    def log(self, title: str, content: Any):
        """Log content to run.log."""
        if not self.enabled or not self.log_path:
            return
        with open(os.path.join(self.log_path, "run.log"), "a") as f:
            f.write(f"\n--- {title} ---\n")
            if isinstance(content, dict):
                f.write(json.dumps(content, indent=2, ensure_ascii=False))
            else:
                f.write(str(content))
            f.write("\n")
    
    def log_prompt(self, name: str, prompt: str, response: Optional[str] = None):
        """Log prompt and response."""
        if not self.enabled or not self.log_path:
            return
        
        self.prompt_count += 1
        safe_name = self.INVALID_CHARS.sub("_", name)[:40]
        filename = f"{self.prompt_count:03d}_{safe_name}.txt"
        
        with open(os.path.join(self.log_path, "prompts", filename), "w") as f:
            f.write("=== PROMPT ===\n\n")
            f.write(prompt)
            if response:
                f.write("\n\n=== RESPONSE ===\n\n")
                f.write(response)
    
    def log_json(self, title: str, data: Dict):
        """Log JSON data to file."""
        if not self.enabled or not self.log_path or data is None:
            return
        
        safe_title = self.INVALID_CHARS.sub("_", title.lower())[:40]
        filename = f"{self.PHASE_REACT}_{safe_title}.json"
        
        with open(os.path.join(self.log_path, filename), "w") as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(colored(f"  [LOG] Saved: {filename}", "cyan"))
    
    def log_df(self, title: str, df: pd.DataFrame):
        """Log DataFrame to CSV."""
        if not self.enabled or not self.log_path or df is None:
            return
        
        safe_title = self.INVALID_CHARS.sub("_", title.lower())[:40]
        filename = f"{self.PHASE_REACT}_{safe_title}.csv"
        
        df.to_csv(os.path.join(self.log_path, filename))
        print(colored(f"  [LOG] Saved: {filename}", "cyan"))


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
        print(colored("Warning: Failed to parse JSON", "yellow"))
        return None


def resolve_dti_python(cli_value: Optional[str], base_dir: Path) -> Optional[str]:
    """Resolve path to DTI environment python executable."""
    env_python = os.environ.get("DEEPDTAGEN_PYTHON")
    if cli_value:
        candidate = cli_value
    elif env_python:
        candidate = env_python
    else:
        structured_path = base_dir / "external" / "codes" / "DeepDTAGen" / ".venv" / "bin" / "python"
        if not structured_path.exists():
            return None
        candidate = str(structured_path)
    
    candidate = os.path.expanduser(candidate)
    if os.path.isabs(candidate):
        return candidate
    resolved = shutil.which(candidate)
    return resolved or candidate


def format_dataframe(df: pd.DataFrame, max_rows: int = 20, columns: Optional[List[str]] = None) -> str:
    """Format DataFrame for display."""
    if df is None or df.empty:
        return "No data available."
    
    subset = df.head(max_rows)
    if columns:
        subset = subset[[c for c in columns if c in subset.columns]]
    
    return subset.to_string(index=True)


# =============================================================================
# React Agent Prompt
# =============================================================================


def format_evidence_for_prompt(
    structure_df: Optional[pd.DataFrame],
    expression_df: Optional[pd.DataFrame],
    pathway_df: Optional[pd.DataFrame],
    tf_df: Optional[pd.DataFrame],
    deg_df: Optional[pd.DataFrame],
) -> str:
    """Format gathered evidence as text for prompt input (same as naive_llm)."""
    evidence_sections = []
    
    # Structure evidence
    if structure_df is not None and not structure_df.empty:
        struct_df = structure_df.head(20).copy()
        if 'target_genes' in struct_df.columns:
            struct_df['target_genes'] = struct_df['target_genes'].apply(
                lambda x: ', '.join(x[:5]) + ('...' if len(x) > 5 else '') if isinstance(x, list) else str(x)
            )
        struct_str = struct_df[['compound_name', 'tanimoto_similarity', 'target_genes']].to_string(index=False)
        evidence_sections.append(f"""### Structurally Similar Compounds (Tanimoto Similarity)
```
{struct_str}
```""")
    
    # Expression evidence
    if expression_df is not None and not expression_df.empty:
        expr_df = expression_df.head(20).copy()
        if 'target_genes' in expr_df.columns:
            expr_df['target_genes'] = expr_df['target_genes'].apply(
                lambda x: ', '.join(x[:5]) + ('...' if len(x) > 5 else '') if isinstance(x, list) else str(x)
            )
        cols = ['cmap_name', 'similarity', 'target_genes'] if 'cmap_name' in expr_df.columns else ['compound_name', 'similarity', 'target_genes']
        cols = [c for c in cols if c in expr_df.columns]
        expr_str = expr_df[cols].to_string(index=False)
        evidence_sections.append(f"""### Expression-Similar Compounds (Gene Expression Signatures)
```
{expr_str}
```""")
    
    # Pathway evidence
    if pathway_df is not None and not pathway_df.empty:
        pathway_str = pathway_df.head(30).to_string()
        evidence_sections.append(f"""### Predicted Pathway Activities (PROGENy Scores)
```
{pathway_str}
```""")
    
    # TF evidence
    if tf_df is not None and not tf_df.empty:
        tf_str = tf_df.head(20).to_string()
        evidence_sections.append(f"""### Predicted Transcription Factor Activities
```
{tf_str}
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
    
    return "\n\n".join(evidence_sections) if evidence_sections else "No evidence available."


def generate_react_system_prompt(
    sample_id: str,
    evidence_text: str,
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
    use_bindingdb_oracle: bool = False,
) -> str:
    """Generate system prompt for ReAct agent with evidence as input."""
    
    exp_context = f"""## Experimental Context
- **Sample ID**: {sample_id}
- **Drug Type**: {drug_type or 'Unknown'}
- **Cell Line**: {cell_id or 'Unknown'}
- **Dosage**: {dosage or 'Unknown'}
- **Exposure Time**: {time or 'Unknown'}"""
    
    # Dynamic tool descriptions
    tools_desc = []
    
    if not use_bindingdb_oracle:
        tools_desc.append("""- `query_binding_affinity`: Predict binding affinity using BindingDB-based model for target proteins
  - Input: Comma-separated gene symbols (e.g., "EGFR, BRAF, MAP2K1")
  - Use this to verify direct physical binding (predicted or experimental) between the compound and targets""")
    
    tools_desc.append("""- `predict_dti_affinity`: Predict binding affinity using in-silico DTI model
  - Input: Comma-separated gene symbols (e.g., "EGFR, BRAF")
  - Use to computationally predict drug-target interactions""")
    
    tools_desc.append("""- `analyze_kg_connections`: Find signaling paths from targets to transcription factors in knowledge graph
  - Input: ONE string containing both arguments - `target_genes="BRAF, EGFR", tf_genes="MYC, JUN"`
  - IMPORTANT: You must provide both target_genes and tf_genes in the single input string
  - Use to verify that a target can explain observed TF activity changes""")
    
    tools_desc.append("""- `find_crispr_knockdown_signatures`: Compare LINCS XPR signatures with the compound using signed cosine similarity
  - Input: Comma-separated gene symbols (e.g., "EGFR, BRAF")
  - Higher positive similarity supports expression agreement; negative values indicate opposite effects. Treat missing data as unknown.""")
    
    tools_section = "\n\n".join(tools_desc)
    
    return f"""You are a drug discovery scientist predicting the Mechanism of Action (MoA) for a query compound.

{exp_context}

## Input Evidence
{evidence_text}

## Your Task
Based on the evidence above:
1. **Analyze Evidence**: Identify candidate target proteins from the evidence
2. **Formulate Hypotheses**: Propose likely target proteins based on cross-modal consensus
3. **Verify Hypotheses**: Use the available TOOLS to verify and rank your hypotheses
4. **Final Prediction**: Provide ranked targets (max 50) and MoA narrative

## Available Verification Tools
You have access to the following tools to verify your hypotheses:

{tools_section}

## Strategy
1. First, analyze the input evidence to identify candidate targets (those appearing in multiple evidence types)
2. Formulate hypotheses about the most likely primary targets
3. Use verification tools to confirm or refute your hypotheses
4. Prioritize verified targets in your final ranking

## Evidence Interpretation Guidelines
- **Structure Similarity**: Tanimoto > 0.7 = strong evidence for shared targets
- **Expression Similarity**: Score > 0.4 = phenotypic mimicry
- **Pathway Activity**: |score| > 2 = significant pathway modulation
- **Binding Affinity**: pIC50 > 7 = strong binding, 6-7 = moderate, < 6 = weak

## Target Prioritization
1. **Verification status**: Verified targets (binding/KG evidence) rank highest.
2. **Ranking Criteria (Strict)**:
   - **Primary**: DTI score (Higher pIC50 = higher rank)
   - **Secondary**: LINCS XPR similarity (Higher signed top cosine = higher priority among scored candidates. Ranks are local to each tool call.)
   - **Tertiary**: KG Paths (More paths = higher rank)
3. **Cross-modal consensus**: Targets supported by multiple input evidence types
4. **Drug Type relevance**: Prioritize targets consistent with therapeutic class
5. **Inference from Evidences**: You may propose novel targets NOT explicitly listed in the evidence if strongly supported by:
   - Pathway logic (e.g., upstream regulators/kinases of observed DEGs or pathway activities)
   - Known pharmacological relationships (e.g., co-targeted proteins in the same signaling cascade)
   - Drug class knowledge (e.g., typical targets for the given therapeutic class)
   - Mark such inferred targets with evidence_types: ["inferred"] and explain the rationale clearly
6. **Druggable targets**: Kinases, GPCRs, RTKs, Ion channels, Proteases, Nuclear receptors
7. **HUGO symbols only**: Use official gene symbols (ERBB2 not HER2, MAP2K1 not MEK1)

## DrugBank MoA Narrative - Required Flow (4 Steps)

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

## Final Output Format
After verification, provide your final answer as a JSON object:

```json
{{{{
  "ranked_targets": [
    {{{{
      "rank": 1,
      "gene_symbol": "HUGO_SYMBOL",
      "confidence": 0.95,
      "evidence_types": ["structure", "expression", "binding"],
      "rationale": "Why this target is likely"
    }}}}
  ],
  "total_targets": 10,
  "moa_narrative": "Your DrugBank-style narrative following the 4-step flow (Primary Interaction → Polypharmacological Profile → Pathway Modulation → Phenotypic Outcome)",
  "target_genes": ["GENE1", "GENE2"],
  "mechanism_type": "inhibitor | activator | modulator",
  "affected_pathways": ["pathway1", "pathway2"],
  "confidence_level": "high | medium | low"
}}}}
```

Use your verification tools wisely to build confidence in your predictions.
"""





# =============================================================================
# React Agent Class
# =============================================================================


class ReactAgent:
    """ReAct Agent for MoA prediction using MoAgent's tools."""
    
    def __init__(
        self,
        llm,
        lincs_toolkit: LINCSToolkit,
        bindingdb_toolkit: Optional[BindingDBToolkit],
        kg_toolkit: Optional[KGToolkit],
        dti_runner: Optional[DTIExternalRunner],
        config: ReactAgentConfig,
        logger: RunLogger,
    ):
        self.llm = llm
        self.lincs_toolkit = lincs_toolkit
        self.config = config
        self.logger = logger
        
        # Create toolkit wrapper
        self.react_toolkit = ReactToolkit(
            lincs_toolkit=lincs_toolkit,
            bindingdb_toolkit=bindingdb_toolkit,
            kg_toolkit=kg_toolkit,
            dti_runner=dti_runner,
            max_results=config.max_results,
            exclude_genes=config.exclude_genes,
            use_bindingdb_oracle=config.use_bindingdb_oracle,
        )
    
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
                    return [g for g in genes_list if g not in exclude_set]
                return genes_list
            except:
                return genes_list
        
        df = df.copy()
        df['target_genes'] = df['target_genes'].apply(filter_genes)
        df = df[df['target_genes'].apply(lambda x: isinstance(x, list) and len(x) > 0)]
        
        return df
    
    def gather_evidence(self, sample_id: str) -> Dict[str, Any]:
        """Gather evidence (same as naive_llm for input consistency).
        
        Checks for cached files from MoAgent first.
        """
        print(colored("=== Gathering Evidence ===", "cyan"))
        
        # Check for cached files
        safe_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', sample_id)[:80]
        cache_dir = os.path.join(self.config.log_dir, safe_id)
        
        cache_files = {
            "experimental_context": "P1_perception_experimental_context.json",
            "structure_similarity": "P1_perception_structure_similarity.csv",
            "expression_similarity": "P1_perception_expression_similarity.csv",
            "pathway_activity": "P1_perception_pathway_activity.csv",
            "tf_activity": "P1_perception_tf_activity.csv",
            "deg_genes": "P1_perception_deg_genes.csv",
        }
        
        exp_ctx_path = os.path.join(cache_dir, cache_files["experimental_context"])
        
        if self.config.logging_enabled and os.path.exists(exp_ctx_path):
            print(colored("  [CACHE] Found cached evidence files, loading...", "yellow"))
            
            # Load experimental context
            with open(exp_ctx_path, "r") as f:
                experimental_context = json.load(f)
            print(colored(f"    Loaded: {cache_files['experimental_context']}", "cyan"))
            
            # Load SMILES
            inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
            smiles = inst_row.get("smiles")
            
            # Load cached DataFrames
            result = {
                "smiles": smiles,
                "experimental_context": experimental_context,
                "structure_df": None,
                "expression_df": None,
                "pathway_df": None,
                "tf_df": None,
                "deg_df": None,
            }
            
            for key, filename in cache_files.items():
                if key == "experimental_context":
                    continue
                path = os.path.join(cache_dir, filename)
                if os.path.exists(path):
                    df = pd.read_csv(path, index_col=0)
                    result_key = key.replace("_similarity", "_df").replace("_activity", "_df").replace("_genes", "_df")
                    result[result_key] = df
                    print(colored(f"    Loaded: {filename} ({len(df)} rows)", "cyan"))
            
            print(colored("  [CACHE] All cached data loaded successfully", "green"))
            return result
        
        # No cache, gather fresh evidence
        inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
        smiles = inst_row.get("smiles")
        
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
            "tf_df": None,
            "deg_df": None,
        }
        
        # Gather evidence
        if self.config.use_structure_evidence:
            print(colored("  - Finding structurally similar compounds...", "green"))
            try:
                df = self.lincs_toolkit.find_similar_compounds_by_structure(sample_id, top_n=100)
                if df is not None:
                    df = self._filter_excluded_genes(df)
                    df = df.head(n=self.config.max_results)
                result["structure_df"] = df
                self.logger.log_df("structure_similarity", df)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        if self.config.use_expression_evidence:
            print(colored("  - Finding expression-similar compounds...", "green"))
            try:
                df = self.lincs_toolkit.find_similar_compounds_by_signature(sample_id, max_signatures=None)
                if df is not None:
                    df = df.head(n=100)
                    df = self._filter_excluded_genes(df)
                    df = df.head(n=self.config.max_results)
                result["expression_df"] = df
                self.logger.log_df("expression_similarity", df)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        if self.config.use_pathway_evidence:
            print(colored("  - Predicting pathway activities...", "green"))
            try:
                df = self.lincs_toolkit.predict_pathway_activity(sample_id)
                result["pathway_df"] = df
                self.logger.log_df("pathway_activity", df)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        if self.config.use_tf_evidence:
            print(colored("  - Predicting TF activities...", "green"))
            try:
                df = self.lincs_toolkit.predict_transcription_factor_activity(sample_id, topk=30)
                result["tf_df"] = df
                self.logger.log_df("tf_activity", df)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        if self.config.use_deg_evidence:
            print(colored("  - Extracting DEGs...", "green"))
            try:
                df = self.lincs_toolkit.get_deg_genes(sample_id, top_k=self.config.deg_top_k)
                result["deg_df"] = df
                self.logger.log_df("deg_genes", df)
            except Exception as e:
                print(colored(f"  Warning: {e}", "yellow"))
        
        # Save experimental context
        self.logger.log_json("experimental_context", experimental_context)
        
        return result
    
    def predict(self, sample_id: str) -> Dict[str, Any]:
        """Run ReAct agent prediction for a sample.
        
        Returns:
            Dict with 'ranked_targets' and 'moa_narrative'
        """
        print(colored(f"\n{'=' * 60}", "cyan"))
        print(colored(f"React Agent Prediction for: {sample_id}", "cyan"))
        print(colored(f"{'=' * 60}\n", "cyan"))
        
        # Gather evidence first (same as naive_llm)
        evidence = self.gather_evidence(sample_id)
        exp_ctx = evidence["experimental_context"]
        
        # Set sample context for tools
        self.react_toolkit.set_sample_context(sample_id, evidence["smiles"])
        
        # Format evidence for prompt (same as naive_llm)
        evidence_text = format_evidence_for_prompt(
            structure_df=evidence.get("structure_df"),
            expression_df=evidence.get("expression_df"),
            pathway_df=evidence.get("pathway_df"),
            tf_df=evidence.get("tf_df"),
            deg_df=evidence.get("deg_df"),
        )
        
        # Get VERIFICATION tools only (not evidence gathering tools)
        tools = self.react_toolkit.get_verification_tools()
        print(colored(f"\n=== Available Verification Tools ({len(tools)}) ===", "cyan"))
        for tool in tools:
            print(f"  - {tool.name}")
        
        # Create agent
        print(colored("\n=== Running ReAct Agent ===", "cyan"))
        
        # Define ReAct prompt template directly (instead of hub.pull)
        react_template = """Answer the following questions as best you can. You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""
        
        prompt = PromptTemplate.from_template(react_template)
        
        agent = create_react_agent(self.llm, tools, prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            handle_parsing_errors="Could not parse your output. Please follow the format instructions.",
            return_intermediate_steps=True,
            max_iterations=self.config.max_iterations,
        )
        
        # Generate input prompt with evidence included
        input_prompt = generate_react_system_prompt(
            sample_id=sample_id,
            evidence_text=evidence_text,
            drug_type=exp_ctx.get("drug_type"),
            cell_id=exp_ctx.get("cell_id"),
            dosage=exp_ctx.get("dosage"),
            time=exp_ctx.get("time"),
            use_bindingdb_oracle=self.config.use_bindingdb_oracle,
        )
        
        self.logger.log_prompt("react_input", input_prompt)
        
        # Run agent
        try:
            result = agent_executor.invoke({"input": input_prompt})
        except Exception as e:
            print(colored(f"Agent execution error: {e}", "red"))
            return {
                "ranked_targets": [],
                "moa_narrative": "Failed to generate prediction.",
                "error": str(e)
            }
        
        # Log intermediate steps
        if 'intermediate_steps' in result:
            self.logger.log("Agent Steps", "")
            for i, (action, observation) in enumerate(result['intermediate_steps']):
                self.logger.log(f"Step {i+1}: {action.tool}", f"Input: {action.tool_input}\nOutput: {str(observation)[:500]}")
        
        # Parse final output
        final_output = result.get('output', '')
        self.logger.log_prompt("react_output", "", final_output)
        
        # Try to parse JSON from output
        parsed = parse_json_response(type('obj', (object,), {'content': final_output})())
        
        if parsed:
            self.logger.log_json("result", parsed)
            print(colored("\n=== Prediction Complete ===", "green"))
            print(colored(f"  Total targets: {parsed.get('total_targets', len(parsed.get('ranked_targets', [])))}", "cyan"))
            return parsed
        else:
            # Return raw output if parsing fails
            return {
                "ranked_targets": [],
                "moa_narrative": final_output,
                "raw_output": final_output,
            }
    
    def format_ranked_targets_csv(self, result: Dict[str, Any]) -> str:
        """Format ranked targets as CSV string."""
        targets = result.get("ranked_targets", [])
        if not targets:
            return "rank,gene_symbol,confidence,evidence_types,rationale\n"
        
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
    parser = argparse.ArgumentParser(description="React Agent for MoA Prediction")
    
    # Required arguments (compatible with moagent.py)
    parser.add_argument("--sample_id", required=True, help="Sample ID to analyze")
    parser.add_argument("--cell_id", type=str, default="A549", help="Cell line ID")
    
    # LLM settings
    parser.add_argument(
        "--llm_provider",
        type=str,
        default="openai",
        choices=["openai", "google", "bizrouter"],
        help="LLM provider"
    )
    parser.add_argument("--model", type=str, default="gpt-4o-mini")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--bizrouter_api_key",
        type=str,
        default=None,
        help="BizRouter API key"
    )
    
    # Data paths
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Project data/work directory. Defaults to MOAGENT_BASE_DIR or the repository root.",
    )
    parser.add_argument(
        "--train_sample_id_path",
        type=str,
        default="data/clue.io/processed/a549_search_sample_id.txt",
    )
    parser.add_argument(
        "--test_sample_id_path",
        type=str,
        default=None,
    )
    parser.add_argument(
        "--gctx_dir",
        type=str,
        default="data/clue.io",
    )
    
    # Experimental context
    parser.add_argument("--drug_type", type=str, default=None)
    parser.add_argument("--deg_top_k", type=int, default=50)
    
    # Evidence toggles
    parser.add_argument("--no-structure", action="store_true")
    parser.add_argument("--no-expression", action="store_true")
    parser.add_argument("--no-pathway", action="store_true")
    parser.add_argument("--no-tf", action="store_true")
    parser.add_argument("--no-deg", action="store_true")
    
    # In-silico verification toggles
    parser.add_argument("--no-kg", action="store_true")
    parser.add_argument("--no-dti", action="store_true")
    parser.add_argument("--no-bindingdb", action="store_true")
    parser.add_argument("--no-xpr", action="store_true")
    
    # DTI settings
    parser.add_argument("--dti_model", type=str, default="bindingdb", choices=["bindingdb", "davis", "kiba"])
    parser.add_argument("--dti_device", type=str, default="cpu", choices=["cpu", "cuda"])
    parser.add_argument("--dti_python", type=str, default=None)
    parser.add_argument("--dti_assets_dir", type=str, default=None)
    parser.add_argument("--dti_verbose", action="store_true")
    parser.add_argument(
        "--use-bindingdb-oracle",
        action="store_true",
        help="Use BindingDB as oracle instead of DTI model (for benchmarking)",
    )
    
    # Settings
    parser.add_argument("--max_results", type=int, default=20)
    parser.add_argument("--max_iterations", type=int, default=40)
    parser.add_argument(
        "--exclude-genes",
        type=str,
        nargs="+",
        default=None,
    )
    
    # Neo4j
    parser.add_argument("--neo4j_url", type=str, default="bolt://localhost:7687")
    parser.add_argument("--neo4j_user", type=str, default="neo4j")
    parser.add_argument("--neo4j_password", type=str, default=None)
    
    # Logging
    parser.add_argument("--logging", action="store_true")
    parser.add_argument("--log_dir", type=str, default="log")
    
    args = parser.parse_args()
    
    # Initialize LLM
    if args.llm_provider == "openai":
        llm = ChatOpenAI(model=args.model, temperature=args.temperature)
    elif args.llm_provider == "google":
        llm = ChatGoogleGenerativeAI(model=args.model, temperature=args.temperature)
    elif args.llm_provider == "bizrouter":
        api_key = args.bizrouter_api_key or os.environ.get("BIZROUTER_API_KEY")
        # llm = BizRouterLLM(model=args.model, temperature=args.temperature, api_key=api_key)
        llm = ChatOpenAI(
            model=normalize_bizrouter_model(args.model),
            api_key=api_key,
            base_url=normalize_bizrouter_base_url(),
            temperature=args.temperature,
        )
    else:
        raise ValueError(f"Unknown LLM provider: {args.llm_provider}")
    
    print(f"LLM Provider: {args.llm_provider}/{args.model}")
    
    # Initialize toolkits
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
    
    bindingdb_toolkit = None
    if not args.no_bindingdb:
        bindingdb_toolkit = BindingDBToolkit(str(BASE_DIR))
    
    kg_toolkit = None
    if not args.no_kg:
        neo4j_password = os.environ.get("NEO4J_PASSWORD", args.neo4j_password)
        kg_toolkit = KGToolkit(str(BASE_DIR), args.neo4j_url, args.neo4j_user, neo4j_password)
    
    dti_runner = None
    if not args.no_dti:
        dti_python = resolve_dti_python(args.dti_python, BASE_DIR)
        dti_script = CODE_DIR / "dti_toolkit.py"
        deepdtagen_dir = BASE_DIR / "external" / "codes" / "DeepDTAGen"
        dti_assets_dir = args.dti_assets_dir
        if dti_assets_dir is None:
            candidate = BASE_DIR / "external" / "weights" / "DeepDTAGen"
            if (candidate / "models").is_dir():
                dti_assets_dir = str(candidate)
        
        if dti_python and os.path.exists(dti_python) and deepdtagen_dir.is_dir() and dti_script.exists():
            dti_runner = DTIExternalRunner(
                base_dir=str(BASE_DIR),
                python_path=dti_python,
                script_path=str(dti_script),
                model_name=args.dti_model,
                device=args.dti_device,
                assets_dir=dti_assets_dir,
                verbose=args.dti_verbose,
            )
        else:
            print(colored("  Warning: DTI runner not available.", "yellow"))
    
    # If using BindingDB oracle, disable DTI runner
    use_bindingdb_oracle = getattr(args, 'use_bindingdb_oracle', False)
    if use_bindingdb_oracle:
        print(colored("  Using BindingDB as oracle (DTI model disabled)", "yellow"))
        dti_runner = None
    
    # Config
    config = ReactAgentConfig(
        use_structure_evidence=not args.no_structure,
        use_expression_evidence=not args.no_expression,
        use_pathway_evidence=not args.no_pathway,
        use_tf_evidence=not args.no_tf,
        use_deg_evidence=not args.no_deg,
        use_kg_evidence=not args.no_kg,
        use_dti_evidence=not args.no_dti and not use_bindingdb_oracle,
        use_bindingdb_evidence=not args.no_bindingdb,
        use_xpr_evidence=not args.no_xpr,
        use_bindingdb_oracle=use_bindingdb_oracle,
        drug_type=args.drug_type,
        deg_top_k=args.deg_top_k,
        max_results=args.max_results,
        max_iterations=args.max_iterations,
        exclude_genes=args.exclude_genes,
        temperature=args.temperature,
        logging_enabled=args.logging,
        log_dir=args.log_dir,
    )
    
    logger = RunLogger(args.sample_id, args.log_dir, args.logging)
    
    # Create and run agent
    agent = ReactAgent(
        llm=llm,
        lincs_toolkit=lincs_toolkit,
        bindingdb_toolkit=bindingdb_toolkit,
        kg_toolkit=kg_toolkit,
        dti_runner=dti_runner,
        config=config,
        logger=logger,
    )
    
    result = agent.predict(args.sample_id)
    
    # Save outputs
    if args.logging:
        safe_id = re.sub(r'[<>:"/\\|?*\x00-\x1f]', '_', args.sample_id)[:80]
        output_dir = os.path.join(args.log_dir, safe_id)
        os.makedirs(output_dir, exist_ok=True)
        
        # Save ranked targets CSV
        csv_output = agent.format_ranked_targets_csv(result)
        csv_path = os.path.join(output_dir, "ranked_targets.csv")
        with open(csv_path, "w") as f:
            f.write(csv_output)
        print(colored(f"\nSaved ranked targets: {csv_path}", "green"))
        
        # Save MoA narrative
        narrative_path = os.path.join(output_dir, "moa_narrative.txt")
        with open(narrative_path, "w") as f:
            f.write(result.get("moa_narrative", ""))
        print(colored(f"Saved MoA narrative: {narrative_path}", "green"))
        
        # Save full result
        json_path = os.path.join(output_dir, "result.json")
        with open(json_path, "w") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print(colored(f"Saved full result: {json_path}", "green"))
    
    # Print summary
    print(colored(f"\n{'=' * 60}", "cyan"))
    print(colored("MoA Narrative:", "cyan"))
    print(colored(f"{'=' * 60}", "cyan"))
    print(result.get("moa_narrative", "No narrative generated."))


if __name__ == "__main__":
    main()
