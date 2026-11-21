"""
React Toolkit - Tool wrappers for ReAct Agent.

This module wraps MoAgent's toolkits (lincs_toolkit, bindingdb_toolkit, kg_toolkit, dti_toolkit)
into LangChain tools for use with a ReAct agent.

Tools are divided into two categories:
1. Evidence Gathering: Structure/Expression similarity, Pathway/TF activity, DEG
2. In-Silico Verification: Knowledge Graph paths, DTI predictions, BindingDB queries
"""

import os
import json
from typing import List, Dict, Any, Optional
import numpy as np
import pandas as pd

from langchain_classic.tools import Tool
from pydantic import BaseModel, Field

from .lincs_toolkit import LINCSToolkit
from .bindingdb_toolkit import BindingDBToolkit
from .kg_toolkit import KGToolkit
from .dti_toolkit import DTIExternalRunner


class ReactToolkit:
    """
    A toolkit that wraps MoAgent's tools for a ReAct agent.
    
    Provides tools for:
    - Evidence gathering (structure, expression, pathway, DEG)
    - In-silico verification (KG, DTI, BindingDB)
    """

    def __init__(
        self,
        lincs_toolkit: LINCSToolkit,
        bindingdb_toolkit: Optional[BindingDBToolkit] = None,
        kg_toolkit: Optional[KGToolkit] = None,
        dti_runner: Optional[DTIExternalRunner] = None,
        max_results: int = 20,
        exclude_genes: Optional[List[str]] = None,
        use_bindingdb_oracle: bool = False,
    ):
        """Initialize ReactToolkit.
        
        Args:
            lincs_toolkit: LINCSToolkit instance for evidence gathering.
            bindingdb_toolkit: BindingDBToolkit instance for binding affinity queries.
            kg_toolkit: KGToolkit instance for knowledge graph queries.
            dti_runner: DTIExternalRunner instance for DTI predictions.
            max_results: Maximum number of results to return.
            exclude_genes: List of genes to exclude from similarity search.
            use_bindingdb_oracle: If True, use BindingDB as oracle for DTI predictions.
        """
        self.lincs_toolkit = lincs_toolkit
        self.bindingdb_toolkit = bindingdb_toolkit
        self.kg_toolkit = kg_toolkit
        self.dti_runner = dti_runner
        self.max_results = max_results
        self.exclude_genes = set(exclude_genes) if exclude_genes else set()
        self.use_bindingdb_oracle = use_bindingdb_oracle
        
        # Store current sample context
        self._current_sample_id: Optional[str] = None
        self._current_smiles: Optional[str] = None
        
    def set_sample_context(self, sample_id: str, smiles: Optional[str] = None):
        """Set current sample context for tools that need sample info.
        
        Args:
            sample_id: Sample ID being analyzed.
            smiles: SMILES string of the compound (optional, will be looked up if not provided).
        """
        self._current_sample_id = sample_id
        if smiles:
            self._current_smiles = smiles
        else:
            # Look up SMILES from inst_info
            try:
                inst_row = self.lincs_toolkit.cpd_inst_info.loc[sample_id]
                self._current_smiles = inst_row.get("smiles")
            except:
                self._current_smiles = None
    
    def _filter_excluded_genes(self, df: pd.DataFrame) -> pd.DataFrame:
        """Filter out excluded genes from similarity DataFrame."""
        if not self.exclude_genes or df is None or df.empty:
            return df
        
        if 'target_genes' not in df.columns:
            return df
        
        def filter_genes(genes_list):
            try:
                if isinstance(genes_list, list):
                    return [g for g in genes_list if g not in self.exclude_genes]
                return genes_list
            except:
                return genes_list
        
        df = df.copy()
        df['target_genes'] = df['target_genes'].apply(filter_genes)
        df = df[df['target_genes'].apply(lambda x: isinstance(x, list) and len(x) > 0)]
        
        return df

    # =========================================================================
    # Evidence Gathering Tools
    # =========================================================================

    def find_similar_compounds_by_structure(self, sample_id: str) -> str:
        """
        Finds compounds structurally similar to the query compound using Tanimoto similarity.
        
        This tool identifies compounds with similar chemical structures, which often share
        target proteins. Higher Tanimoto scores (>0.7) indicate strong structural similarity
        and likely shared mechanisms of action.
        
        Input: Sample ID (e.g., "ASG002_A549_24H_X2_B34_F13")
        Output: Markdown table with compound names, similarity scores, and known target genes.
        
        Use this FIRST to identify potential targets based on chemical structure.
        """
        sample_id = sample_id.strip().replace('"', '').replace("'", '')
        try:
            df = self.lincs_toolkit.find_similar_compounds_by_structure(sample_id, top_n=100)
            if df is None or df.empty:
                return "No structurally similar compounds found."
            
            df = self._filter_excluded_genes(df)
            df = df.head(self.max_results)
            
            # Format for readability
            if 'target_genes' in df.columns:
                df['target_genes'] = df['target_genes'].apply(
                    lambda x: ', '.join(x[:5]) + ('...' if len(x) > 5 else '') if isinstance(x, list) else str(x)
                )
            
            return df[['compound_name', 'tanimoto_similarity', 'target_genes']].to_markdown(index=False)
        except Exception as e:
            return f"Error: {str(e)}"

    def find_similar_compounds_by_expression(self, sample_id: str) -> str:
        """
        Finds compounds with similar gene expression signatures (phenotypic mimicry).
        
        This tool identifies compounds that produce similar cellular effects,
        even if their structures are different. Higher similarity scores (>0.4)
        suggest shared biological mechanisms.
        
        Input: Sample ID (e.g., "ASG002_A549_24H_X2_B34_F13")
        Output: Markdown table with compound names, similarity scores, and known target genes.
        
        Use this to find phenotypically similar compounds regardless of structure.
        """
        sample_id = sample_id.strip().replace('"', '').replace("'", '')
        try:
            df = self.lincs_toolkit.find_similar_compounds_by_signature(sample_id, max_signatures=None)
            if df is None or df.empty:
                return "No expression-similar compounds found."
            
            df = df.head(100)
            df = self._filter_excluded_genes(df)
            df = df.head(self.max_results)
            
            # Format for readability
            if 'target_genes' in df.columns:
                df['target_genes'] = df['target_genes'].apply(
                    lambda x: ', '.join(x[:5]) + ('...' if len(x) > 5 else '') if isinstance(x, list) else str(x)
                )
            
            return df[['cmap_name', 'similarity', 'target_genes']].to_markdown(index=False)
        except Exception as e:
            return f"Error: {str(e)}"

    def predict_pathway_activity(self, sample_id: str) -> str:
        """
        Predicts pathway activities based on gene expression signature (PROGENy method).
        
        This tool reveals which biological pathways are activated or inhibited by the compound.
        Positive scores indicate pathway activation, negative scores indicate inhibition.
        Strong scores (|score| > 2) are more significant.
        
        Input: Sample ID (e.g., "ASG002_A549_24H_X2_B34_F13")
        Output: Markdown table of pathways and their activity scores.
        
        Key pathways: EGFR, MAPK, PI3K, TNFa, TGFb, Hypoxia, VEGF, JAK-STAT, etc.
        """
        sample_id = sample_id.strip().replace('"', '').replace("'", '')
        try:
            df = self.lincs_toolkit.predict_pathway_activity(sample_id)
            if df is None or df.empty:
                return "Could not predict pathway activity."
            return df.to_markdown()
        except Exception as e:
            return f"Error: {str(e)}"

    def predict_tf_activity(self, sample_id: str) -> str:
        """
        Predicts transcription factor (TF) activities based on gene expression.
        
        This tool reveals which transcription factors are activated or inhibited,
        helping to understand the regulatory cascades affected by the compound.
        High absolute scores indicate strong TF activity changes.
        
        Input: Sample ID (e.g., "ASG002_A549_24H_X2_B34_F13")
        Output: Markdown table of transcription factors and their activity scores.
        
        Use this to understand downstream regulatory effects.
        """
        sample_id = sample_id.strip().replace('"', '').replace("'", '')
        try:
            df = self.lincs_toolkit.predict_transcription_factor_activity(sample_id, topk=30)
            if df is None or df.empty:
                return "Could not predict TF activity."
            return df.to_markdown()
        except Exception as e:
            return f"Error: {str(e)}"

    def get_deg_genes(self, sample_id: str) -> str:
        """
        Extracts differentially expressed genes (DEGs) from the signature.
        
        Returns the top up-regulated and down-regulated genes, which can indicate:
        - Drug targets (if down-regulated after inhibitor treatment)
        - Downstream effects and pathway involvement
        - Compensatory responses
        
        Input: Sample ID (e.g., "ASG002_A549_24H_X2_B34_F13")
        Output: Lists of top up-regulated and down-regulated genes.
        """
        sample_id = sample_id.strip().replace('"', '').replace("'", '')
        try:
            df = self.lincs_toolkit.get_deg_genes(sample_id, top_k=30)
            if df is None or df.empty:
                return "No DEG data available."
            
            up_genes = df[df['direction'] == 'UP']['gene_symbol'].tolist()
            down_genes = df[df['direction'] == 'DOWN']['gene_symbol'].tolist()
            
            return f"""**UP-regulated genes ({len(up_genes)}):** {', '.join(up_genes)}

**DOWN-regulated genes ({len(down_genes)}):** {', '.join(down_genes)}"""
        except Exception as e:
            return f"Error: {str(e)}"

    # =========================================================================
    # In-Silico Verification Tools
    # =========================================================================

    def query_binding_affinity(self, target_genes: str) -> str:
        """
        Predicts binding affinity using BindingDB-based model for target proteins.
        
        This tool uses a model trained on BindingDB to predict binding affinities.
        Finding binding data strongly supports a target hypothesis.
        Affinity values are reported in nM (lower = stronger binding).
        
        Input: Comma-separated list of gene symbols (e.g., "EGFR, BRAF, MAP2K1")
        Output: Predicted binding affinity data for each target.
        
        Use this to VERIFY hypothesized targets with experimental/predicted data.
        """
        if not self.bindingdb_toolkit:
            return "BindingDB toolkit not available."
        if not self._current_smiles:
            return "No SMILES available for current compound. Cannot query binding affinity."
        
        # Parse target list
        targets = [t.strip().upper() for t in target_genes.replace('[', '').replace(']', '').replace("'", '').replace('"', '').split(',')]
        targets = [t for t in targets if t]
        
        if not targets:
            return "No valid target genes provided."
        
        try:
            # Use BindingDB toolkit to predict/query
            # Note: The toolkit uses a model trained on BindingDB data to predict affinity if exact match not found
            results = self.bindingdb_toolkit.query_binding_affinity_by_smiles(
                self._current_smiles, targets, cutoff=1.0
            )
            
            if not results:
                return "No binding affinity predictions found for any targets."
            
            output = []
            for target, df in results.items():
                output.append(f"### {target}")
                if df is None or df.empty:
                    output.append("No binding prediction found.\n")
                else:
                    output.append(df.head(5).to_markdown(index=False) + "\n")
            
            print(output)
            
            return "\n".join(output)
        except Exception as e:
            return f"Error: {str(e)}"

    def predict_dti_affinity(self, target_genes: str) -> str:
        """
        Predicts drug-target binding affinity using the DeepDTAGen model.
        
        This tool uses a deep learning model to predict binding affinity (pIC50)
        between the compound and target proteins. Higher pIC50 values indicate
        stronger predicted binding.
        
        Input: Comma-separated list of gene symbols (e.g., "EGFR, BRAF, MAP2K1")
        Output: Predicted pIC50 values for each target.
        
        pIC50 interpretation:
        - > 7.0: Strong binding (< 100 nM)
        - 6.0-7.0: Moderate binding (100 nM - 1 μM)
        - < 6.0: Weak binding (> 1 μM)
        
        Use this when BindingDB has no experimental data.
        """
        if not self._current_smiles:
            return "No SMILES available for current compound. Cannot predict DTI."
        
        # Parse target list
        targets = [t.strip().upper() for t in target_genes.replace('[', '').replace(']', '').replace("'", '').replace('"', '').split(',')]
        targets = [t for t in targets if t]
        
        if not targets:
            return "No valid target genes provided."
            
        # ORACLE MODE: Use BindingDB as oracle
        if self.use_bindingdb_oracle:
            if not self.bindingdb_toolkit:
                return "BindingDB toolkit not available for oracle mode."
            
            try:
                # Use BindingDB toolkit's predict method which returns pIC50
                predictions, _ = self.bindingdb_toolkit.predict(
                    smiles=self._current_smiles,
                    targets=targets
                )
                
                if not predictions:
                    return "BindingDB oracle returned no predictions."
                
                output = ["| Target | Predicted pIC50 | Interpretation |",
                          "|--------|-----------------|----------------|"]
                for target, pic50 in sorted(predictions.items(), key=lambda x: -x[1]):
                    if pic50 > 7.0:
                        interp = "Strong binding"
                    elif pic50 > 6.0:
                        interp = "Moderate binding"
                    else:
                        interp = "Weak binding"
                    output.append(f"| {target} | {pic50:.2f} | {interp} |")
                
                return "\n".join(output)
            except Exception as e:
                return f"Error in BindingDB oracle: {str(e)}"
        
        # NORMAL MODE: Use DTI runner
        if not self.dti_runner:
            return "DTI prediction model not available."
        
        try:
            predictions = self.dti_runner.predict(self._current_smiles, targets)
            
            if not predictions:
                return "DTI prediction failed."
            
            output = ["| Target | Predicted pIC50 | Interpretation |",
                      "|--------|-----------------|----------------|"]
            for target, pic50 in sorted(predictions.items(), key=lambda x: -x[1]):
                if pic50 > 7.0:
                    interp = "Strong binding"
                elif pic50 > 6.0:
                    interp = "Moderate binding"
                else:
                    interp = "Weak binding"
                output.append(f"| {target} | {pic50:.2f} | {interp} |")
            
            return "\n".join(output)
        except Exception as e:
            return f"Error: {str(e)}"

    def analyze_kg_connections(self, args: str) -> str:
        """
        Analyzes connections between potential targets and transcription factors in knowledge graph.
        
        This tool finds signaling pathways connecting drug targets to observed TF activities.
        Finding paths supports the mechanistic hypothesis that the target explains TF changes.
        
        Input: A single string containing both target_genes and tf_genes.
        Formats accepted:
        - JSON: {"target_genes": "EGFR, BRAF", "tf_genes": "MYC, JUN"}
        - Key-Value: target_genes="EGFR, BRAF", tf_genes="MYC, JUN"
        
        Output: Path analysis showing how targets connect to TFs through signaling.
        
        Use this to verify that a target can explain observed TF activity changes.
        """
        if not self.kg_toolkit:
            return "Knowledge Graph toolkit not available."
        
        # Parse arguments manually
        args = args.strip()
        print(f"[DEBUG] analyze_kg_connections raw args: '{args}'")
        
        target_genes_str = ""
        tf_genes_str = ""
        
        # Try parsing as JSON first
        try:
            import json
            data = json.loads(args)
            if isinstance(data, dict):
                target_genes_str = data.get("target_genes", "")
                tf_genes_str = data.get("tf_genes", "")
        except:
            pass
            
        # If JSON parsing failed or didn't yield results, try regex/string parsing
        if not target_genes_str or not tf_genes_str:
            import re
            # Look for target_genes="..." or target_genes='...'
            # Improved regex to be more robust, handling optional closing quotes
            t_match = re.search(r'target_genes\s*[:=]\s*["\'](.*?)(?:["\']|$)', args, re.IGNORECASE)
            if not t_match:
                # Try without quotes if simple string
                 t_match = re.search(r'target_genes\s*[:=]\s*([A-Za-z0-9_,\s]+)(?:,|$)', args, re.IGNORECASE)

            # Look for tf_genes="..." or tf_genes='...'
            tf_match = re.search(r'tf_genes\s*[:=]\s*["\'](.*?)(?:["\']|$)', args, re.IGNORECASE)
            if not tf_match:
                 tf_match = re.search(r'tf_genes\s*[:=]\s*([A-Za-z0-9_,\s]+)(?:,|$)', args, re.IGNORECASE)
                
            if t_match:
                target_genes_str = t_match.group(1)
            if tf_match:
                tf_genes_str = tf_match.group(1)
                
        # If still empty, check if the input is just a comma-separated list (fallback, though ambiguous)
        # But since we need TWO lists, we can't easily guess. 
        # We will return a helpful error message if parsing fails.
        
        if not target_genes_str or not tf_genes_str:
            return (
                f"Error: Could not parse input. Received: '{args}'\n"
                "Please provide both 'target_genes' and 'tf_genes'.\n"
                "Format: target_genes=\"GENE1, GENE2\", tf_genes=\"TF1, TF2\""
            )
        
        # Parse lists
        targets = [t.strip().upper() for t in target_genes_str.split(',')]
        tfs = [t.strip().upper() for t in tf_genes_str.split(',')]
        
        targets = [t for t in targets if t]
        tfs = [t for t in tfs if t]
        
        if not targets or not tfs:
            return "Please provide both target genes and TF genes."
        
        try:
            results = self.kg_toolkit.get_all_shortest_paths_between_target_tf_abstract(targets, tfs)
            
            if not results:
                return "No paths found between targets and TFs in the knowledge graph."
            
            return json.dumps(results, indent=2)
        except Exception as e:
            return f"Error: {str(e)}"

    def find_crispr_knockdown_signatures(self, target_genes: str) -> str:
        """Compare LINCS XPR expression signatures with the query compound.

        Input: Comma-separated list of gene symbols (e.g., "EGFR, BRAF, MAP2K1")
        Output: Highest and mean signed cosine similarity, number of scored
        signatures, and rank among scored genes in this call. Positive values
        indicate expression agreement and negative values indicate opposite
        effects. Missing or unusable data do not receive a score or rank.
        """
        if not self._current_sample_id:
            return "No sample context set. Cannot compare signatures."

        symbols = (symbol.strip().upper() for symbol in target_genes.translate(
            str.maketrans('', '', "[]'\""),
        ).split(','))
        targets = list(dict.fromkeys(symbol for symbol in symbols if symbol))
        if not targets:
            return "No valid target genes provided."

        mapping = self.lincs_toolkit.gene_to_xpr_sample_id
        available = [target for target in targets if mapping.get(target)]
        if not available:
            return "\n".join(f"**{target}**: No LINCS XPR data available." for target in targets)

        try:
            scores = self.lincs_toolkit.find_similar_knockdown_signatures(
                sample_id=self._current_sample_id,
                similarity_method='cosine',
                target_genes=available,
                max_signatures=5000,
            )
        except Exception as exc:
            return f"LINCS XPR comparison failed: {exc}"

        scores = scores.loc[np.isfinite(scores['similarity'])]
        summary = scores.groupby('cmap_name')['similarity'].agg(
            top_similarity='max', mean_similarity='mean', scored_signatures='size',
        )
        summary['rank'] = summary['top_similarity'].rank(method='min', ascending=False).astype(int)

        output = []
        for target in targets:
            if not mapping.get(target):
                output.append(f"**{target}**: No LINCS XPR data available.")
            elif target not in summary.index:
                output.append(f"**{target}**: No LINCS XPR signature was scored in this call.")
            else:
                result = summary.loc[target]
                output.append(
                    f"**{target}**: rank {int(result['rank'])}/{len(summary)}, "
                    f"top cosine {result['top_similarity']:+.4f}, "
                    f"mean cosine {result['mean_similarity']:+.4f}, "
                    f"{int(result['scored_signatures'])} scored signatures."
                )
        return "\n".join(output)

    # =========================================================================
    # Tool Generation
    # =========================================================================

    def get_all_tools(self, include_verification: bool = True) -> List[Tool]:
        """Get all available tools as LangChain Tool objects.
        
        Args:
            include_verification: Whether to include in-silico verification tools.
            
        Returns:
            List of Tool objects for ReAct agent.
        """
        
        class SampleIdInput(BaseModel):
            sample_id: str = Field(description="The sample ID to analyze (e.g., 'ASG002_A549_24H_X2_B34_F13')")
        
        class TargetGenesInput(BaseModel):
            target_genes: str = Field(description="Comma-separated list of gene symbols (e.g., 'EGFR, BRAF, MAP2K1')")
        
        class KGAnalysisInput(BaseModel):
            args: str = Field(description="Input string containing target_genes and tf_genes (e.g., target_genes=\"EGFR, BRAF\", tf_genes=\"MYC, JUN\")")
        
        # Evidence gathering tools
        tools = [
            Tool.from_function(
                func=self.find_similar_compounds_by_structure,
                name="find_similar_compounds_by_structure",
                description=self.find_similar_compounds_by_structure.__doc__,
                args_schema=SampleIdInput
            ),
            Tool.from_function(
                func=self.find_similar_compounds_by_expression,
                name="find_similar_compounds_by_expression",
                description=self.find_similar_compounds_by_expression.__doc__,
                args_schema=SampleIdInput
            ),
            Tool.from_function(
                func=self.predict_pathway_activity,
                name="predict_pathway_activity",
                description=self.predict_pathway_activity.__doc__,
                args_schema=SampleIdInput
            ),
            Tool.from_function(
                func=self.predict_tf_activity,
                name="predict_tf_activity",
                description=self.predict_tf_activity.__doc__,
                args_schema=SampleIdInput
            ),
            Tool.from_function(
                func=self.get_deg_genes,
                name="get_deg_genes",
                description=self.get_deg_genes.__doc__,
                args_schema=SampleIdInput
            ),
        ]
        
        # In-silico verification tools (optional)
        if include_verification:
            if self.bindingdb_toolkit and not self.use_bindingdb_oracle:
                tools.append(Tool.from_function(
                    func=self.query_binding_affinity,
                    name="query_binding_affinity",
                    description=self.query_binding_affinity.__doc__,
                    args_schema=TargetGenesInput
                ))
            
            if self.dti_runner or self.use_bindingdb_oracle:
                tools.append(Tool.from_function(
                    func=self.predict_dti_affinity,
                    name="predict_dti_affinity",
                    description=self.predict_dti_affinity.__doc__,
                    args_schema=TargetGenesInput
                ))
            
            if self.kg_toolkit:
                tools.append(Tool.from_function(
                    func=self.analyze_kg_connections,
                    name="analyze_kg_connections",
                    description=self.analyze_kg_connections.__doc__,
                    args_schema=KGAnalysisInput
                ))
            
            tools.append(Tool.from_function(
                func=self.find_crispr_knockdown_signatures,
                name="find_crispr_knockdown_signatures",
                description=self.find_crispr_knockdown_signatures.__doc__,
                args_schema=TargetGenesInput
            ))
        
        return tools

    def get_verification_tools(self) -> List[Tool]:
        """Get only verification tools (not evidence gathering tools).
        
        This is used when evidence is provided as input prompt rather than
        gathered via tools.
        
        Returns:
            List of verification Tool objects for ReAct agent.
        """
        
        class TargetGenesInput(BaseModel):
            target_genes: str = Field(description="Comma-separated list of gene symbols (e.g., 'EGFR, BRAF, MAP2K1')")
        
        class KGAnalysisInput(BaseModel):
            args: str = Field(description="Input string containing target_genes and tf_genes (e.g., target_genes=\"EGFR, BRAF\", tf_genes=\"MYC, JUN\")")
        
        tools = []
        
        # BindingDB query tool
        # If using oracle, we hide the direct BindingDB query tool to force use of predict_dti_affinity (which acts as oracle)
        if self.bindingdb_toolkit and not self.use_bindingdb_oracle:
            tools.append(Tool.from_function(
                func=self.query_binding_affinity,
                name="query_binding_affinity",
                description=self.query_binding_affinity.__doc__,
                args_schema=TargetGenesInput
            ))
        
        # DTI prediction tool
        if self.dti_runner or self.use_bindingdb_oracle:
            tools.append(Tool.from_function(
                func=self.predict_dti_affinity,
                name="predict_dti_affinity",
                description=self.predict_dti_affinity.__doc__,
                args_schema=TargetGenesInput
            ))
        
        # Knowledge Graph analysis tool
        if self.kg_toolkit:
            tools.append(Tool.from_function(
                func=self.analyze_kg_connections,
                name="analyze_kg_connections",
                description=self.analyze_kg_connections.__doc__,
                args_schema=KGAnalysisInput
            ))
        
        # XPR knockdown signatures tool
        tools.append(Tool.from_function(
            func=self.find_crispr_knockdown_signatures,
            name="find_crispr_knockdown_signatures",
            description=self.find_crispr_knockdown_signatures.__doc__,
            args_schema=TargetGenesInput
        ))
        
        return tools
