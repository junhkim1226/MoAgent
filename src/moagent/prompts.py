"""
Prompts for MoAgent - Modular MoA Prediction Agent.

This module provides prompt generators with:
- Structured JSON output for reliable parsing
- Optimized DataFrame formatting for LLM context
- Biological reasoning capabilities
- Clear ranked hypothesis format
"""

import json
from typing import Dict, List, Any, Optional
import pandas as pd


# =============================================================================
# Utility Functions
# =============================================================================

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
    
    # return subset.to_string(index=index, max_colwidth=60)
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


def format_list_as_markdown(items: List[str]) -> str:
    """Format list as markdown bullet points."""
    if not items:
        return "None"
    return "\n".join(f"- {item}" for item in items)


# =============================================================================
# Schema Definitions for Ranked Hypotheses
# =============================================================================

RANKED_HYPOTHESIS_SCHEMA = """{
  "hypotheses": [
    {
      "rank": 1,
      "theme": "biological pathway/process name",
      "confidence": "high | medium | low",
      "rationale": "why this theme is ranked here",
      "targets": [
        {
          "rank": 1,
          "target": "HUGO gene symbol",
          "confidence": "high | medium | low",
          "rationale": "why this target is ranked here within the theme"
        }
      ]
    }
  ]
}"""

TARGET_ASSESSMENT_SCHEMA = """{
  "target_name": "HUGO gene symbol",
  "is_supported": true | false,
  "confidence": "high | medium | low",
  "evidence_type": "in_silico | wet_lab",
  "evidence_source": "kg_path | dti_model | xpr_signature | binding_affinity_db",
  "rationale": "detailed explanation"
}"""


# =============================================================================
# Phase 1: Deep Perception Prompts
# =============================================================================

def generate_structure_summary_prompt(
    similar_compounds_df: pd.DataFrame,
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate prompt for Structure Similarity Agent.
    
    Note: For structure-based analysis, only drug_type is relevant.
    Cell line, dosage, and time do not affect chemical structure similarity.
    """
    df_str = format_dataframe(
        similar_compounds_df, 
        max_rows=20,
        columns=['compound_name', 'tanimoto_similarity', 'target_genes']
    )
    
    # For structure analysis, only Drug Type is relevant
    exp_context = f"""## Experimental Context
- **Drug Type**: {drug_type or 'Unknown'} - Use this to prioritize pathway interpretation consistent with the therapeutic class.

Note: Chemical structure similarity is independent of cell line, dosage, or exposure time."""
    
    return f"""You are the Structure Similarity Agent (The Chemist).

{exp_context}

## Task
Analyze structural analogs to infer which **signaling pathways** the compound may affect, based on known targets of structurally similar drugs.

## Input Data
**Structurally Similar Compounds (by Tanimoto similarity):**
```
{df_str}
```

## Analysis Guidelines
1. **Group by Affected Pathway**: Identify the **signaling pathway** affected (e.g., "Inhibition of MAPK Signaling", "Activation of PI3K/AKT Pathway").
2. **Create multiple proposals**: You may create as many pathway proposals as needed. Do not limit the number of proposals.
3. **Evidence Strength Ranking**: Rank proposals by evidence strength:
   - Higher Tanimoto similarity (>0.7) = stronger evidence
   - More supporting drugs = stronger evidence
4. **High Similarity (>0.7)**: Strong target-sharing evidence → High confidence.
5. **Low Similarity (<0.4)**: Weak evidence → Low confidence, but still include.
6. **Cross-Category Analysis**: Include pathways from drugs outside Drug Type if they explain potential off-target effects.
7. **Limit citations per proposal**: For each proposal, cite up to 3 representative drugs as supporting_evidence. You don't need to list every drug.

## IMPORTANT: Candidate Targets and Supporting Evidence
- **candidate_targets**: MUST be targets that appear in the input evidence data (target_genes column)
- **supporting_evidence**: Representative drugs that have these targets (you don't need to cite every drug - just key examples)
- Do NOT infer or expand targets beyond what is in the evidence. Only use targets directly observed in similar compounds.

## Uncategorized Drug-Type Targets (MANDATORY - Last Proposal)
- After all pathway-based proposals, add a FINAL proposal titled "Uncategorized {drug_type or 'Unknown'} Targets"
- This captures any targets related to "{drug_type or 'Unknown'}" that don't fit into the pathway-based proposals above
- Include targets directly observed in similar drugs that weren't grouped into a clear pathway
- This ensures zero target loss for drug-type related signals

## HUGO Gene Symbol Requirement
- All candidate_targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, or parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, KDR not VEGFR2).

## Rationale Guidelines
- Cite specific drugs and their similarity scores as evidence
- Mention which targets are shared between query and similar drugs
- Reference Drug Type consistency if applicable

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Structure_Similarity_Agent",
  "global_confidence": 0.0,
  "proposals": [
    {{
      "rank": 1,
      "affected_pathway": "e.g., Inhibition of MAPK Signaling",
      "candidate_targets": ["MAP2K1", "MAP2K2", "BRAF"],
      "supporting_evidence": [
        {{"drug": "Trametinib", "sim": 0.88, "targets": ["MAP2K1", "MAP2K2"]}}
      ],
      "confidence": 0.95,
      "rationale": "High structural similarity (0.88) to Trametinib, a known MEK inhibitor."
    }},
    {{
      "rank": -1,
      "affected_pathway": "Uncategorized {drug_type or 'Unknown'} Targets",
      "candidate_targets": ["TARGET1", "TARGET2"],
      "supporting_evidence": [
        {{"drug": "Drug Name", "sim": 0.65, "targets": ["TARGET1"]}}
      ],
      "confidence": 0.50,
      "rationale": "Targets observed in similar {drug_type or 'Unknown'} drugs but not fitting specific pathway categories."
    }}
  ]
}}
```
"""


def generate_expression_summary_prompt(
    similar_signatures_df: pd.DataFrame,
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate prompt for Expression Similarity Agent."""
    df_str = format_dataframe(
        similar_signatures_df,
        max_rows=20,
        columns=['cmap_name', 'similarity', 'target_genes']
    )
    
    # Build experimental context with probabilistic language
    exp_context = f"""## Experimental Context
- **Drug Type**: {drug_type or 'Unknown'} - Prioritize pathways consistent with this therapeutic class.
- **Cell Line**: {cell_id or 'Unknown'} - Expression patterns may vary by cell type.
- **Dosage**: {dosage or 'Unknown'} - Low doses tend to show target-specific effects; high doses may include secondary/off-target effects.
- **Time**: {time or 'Unknown'} - Short exposures may reflect acute responses; longer exposures may include adaptive changes.

**Note**: Use these as guidance, not strict rules. Cite actual evidence for confidence."""
    
    return f"""You are the Expression Similarity Agent (The Phenotyper).

{exp_context}

## Task
Analyze gene expression signatures to identify which **signaling pathways** are affected, based on phenotypic mimicry with known compounds.

## Input Data
**Compounds with Similar Gene Expression Signatures:**
```
{df_str}
```

## Analysis Guidelines
1. **Group by Affected Pathway**: Identify signaling pathways affected (e.g., "Inhibition of MAPK Signaling", "Suppression of Cell Cycle Progression").
2. **Create multiple proposals**: You may create as many pathway proposals as needed. Do not limit the number of proposals.
3. **Evidence Strength Ranking**: Rank by evidence strength:
   - Higher connectivity score (>0.4) = stronger evidence
   - Multiple drugs with same targets = stronger evidence
4. **Strong Mimicry (>0.4)**: High confidence.
5. **Weak Signal (<0.2)**: Low confidence, but include if consistent pattern.
6. **Cite Evidence**: Each proposal must reference specific drugs and their scores.
7. **Limit citations per proposal**: For each proposal, cite up to 3 representative drugs as supporting_evidence. You don't need to list every drug.

## IMPORTANT: Candidate Targets and Supporting Evidence
- **candidate_targets**: MUST be targets that appear in the input evidence data (target_genes column)
- **supporting_evidence**: Representative drugs that have these targets (you don't need to cite every drug - just key examples)
- Do NOT infer or expand targets beyond what is in the evidence. Only use targets directly observed in similar compounds.

## Uncategorized Drug-Type Targets (MANDATORY - Last Proposal)
- After all pathway-based proposals, add a FINAL proposal titled "Uncategorized {drug_type or 'Unknown'} Targets"
- This captures any targets related to "{drug_type or 'Unknown'}" that don't fit into the pathway-based proposals above
- Include targets directly observed in similar drugs that weren't grouped into a clear pathway
- This ensures zero target loss for drug-type related signals

## HUGO Gene Symbol Requirement
- All candidate_targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, or parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, KDR not VEGFR2, MTOR not mTOR).

## Rationale Guidelines
- Cite specific drugs and their similarity scores
- Mention which targets are shared
- Explain biological interpretation

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Expression_Similarity_Agent",
  "global_confidence": 0.0,
  "proposals": [
    {{
      "rank": 1,
      "affected_pathway": "e.g., Inhibition of MAPK Signaling",
      "candidate_targets": ["MAP2K1", "MAP2K2"],
      "supporting_evidence": [
        {{"drug": "Trametinib", "sim": 0.52, "targets": ["MAP2K1"]}}
      ],
      "confidence": 0.90,
      "rationale": "Expression signature matches Trametinib (score: 0.52), a MEK inhibitor."
    }},
    {{
      "rank": -1,
      "affected_pathway": "Uncategorized {drug_type or 'Unknown'} Targets",
      "candidate_targets": ["TARGET1", "TARGET2"],
      "supporting_evidence": [
        {{"drug": "Drug Name", "sim": 0.35, "targets": ["TARGET1"]}}
      ],
      "confidence": 0.50,
      "rationale": "Targets observed in similar {drug_type or 'Unknown'} drugs but not fitting specific pathway categories."
    }}
  ]
}}
```
"""


def generate_pathway_summary_prompt(
    pathway_activity_df: pd.DataFrame,
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate prompt for Pathway Activity Agent."""
    df_str = format_dataframe(pathway_activity_df, max_rows=30, index=True)
    
    # Build experimental context with probabilistic language
    exp_context = f"""## Experimental Context
- **Drug Type**: {drug_type or 'Unknown'} - Prioritize pathways related to this therapeutic class.
- **Cell Line**: {cell_id or 'Unknown'} - Pathway activation patterns may be cell-type specific.
- **Dosage**: {dosage or 'Unknown'} - Low doses may show primary target effects; high doses may include secondary pathway modulation.
- **Time**: {time or 'Unknown'} - Short exposures may reflect immediate signaling; longer exposures may include feedback and adaptation.

**Note**: Use these as interpretive context, not definitive rules."""
    
    return f"""You are the Pathway Activity Agent (The Systems Biologist).

{exp_context}

## Task
Analyze PROGENy pathway activity scores to identify which signaling pathways are affected and infer upstream drivers.

## Input Data
**Predicted Pathway Activities (PROGENy scores):**
```
{df_str}
```

## Analysis Guidelines
1. **Group by Affected Pathway**: Identify modulated pathways (e.g., "Inhibition of MAPK Signaling", "Suppression of PI3K/AKT Signaling").
2. **Activity Interpretation**: Positive score = activation; Negative score = inhibition.
3. **Evidence Strength**: |score| > 10 = moderate; |score| > 20 = strong.
4. **Infer Upstream Targets**: For suppressed pathways, propose upstream kinases/receptors as candidate targets. Candidate target should be related to {drug_type}.
5. **Rank by Pathway Activity Magnitude**: Stronger activity changes = higher rank.
6. **Druggable targets only**: Candidate targets should be known to be druggable. e.g. Kinases, GPCRs, RTKs, Ion channels, Proteases, Nuclear receptors

## HUGO Gene Symbol Requirement
- All candidate_targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, or parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, KDR not VEGFR2, MTOR not mTOR).

## Rationale Guidelines
- Cite specific pathway scores as evidence
- Explain which upstream targets could cause the observed pathway changes
- Reference Drug Type consistency if applicable

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Pathway_Activity_Agent",
  "global_confidence": 0.0,
  "proposals": [
    {{
      "rank": 1,
      "affected_pathway": "e.g., Inhibition of MAPK Signaling",
      "pathway_scores": {{"MAPK": -15.2, "EGFR": -8.5}},
      "candidate_targets": ["MAP2K1", "MAP2K2", "BRAF"],
      "confidence": 0.88,
      "rationale": "MAPK pathway strongly suppressed (score: -15.2). This suggests upstream inhibition of RAF/MEK/ERK cascade. Consistent with Drug Type: {drug_type or 'Unknown'}."
    }}
  ]
}}
```
"""


def generate_deg_summary_prompt(
    deg_df: pd.DataFrame,
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate prompt for DEG Analysis Agent."""
    # Separate UP and DOWN genes
    up_genes = deg_df[deg_df['direction'] == 'UP']['gene_symbol'].tolist()
    down_genes = deg_df[deg_df['direction'] == 'DOWN']['gene_symbol'].tolist()
    
    up_str = ", ".join(up_genes[:30]) if up_genes else "None"
    down_str = ", ".join(down_genes[:30]) if down_genes else "None"
    
    # Build experimental context with probabilistic language
    exp_context = f"""## Experimental Context
- **Drug Type**: {drug_type or 'Unknown'} - Prioritize gene signatures consistent with this therapeutic class.
- **Cell Line**: {cell_id or 'Unknown'} - Basal expression levels may differ by cell type.
- **Dosage**: {dosage or 'Unknown'} - Low doses may reflect primary target effects; high doses may include stress/toxicity responses.
- **Time**: {time or 'Unknown'} - Short exposures may show immediate response genes; longer exposures may include secondary and adaptive changes.

**Note**: Interpret DEGs in context of these factors, citing specific gene evidence."""
    
    return f"""You are the DEG Analysis Agent (The Biomarker Expert).

{exp_context}

## Task
Analyze differentially expressed genes to identify which **signaling pathways** are affected and infer drug mechanism.

## Input Data
**UP-regulated Genes (Top 30):**
{up_str}

**DOWN-regulated Genes (Top 30):**
{down_str}

## Analysis Guidelines
1. **Group by Affected Pathway**: Identify pathways suggested by DEG patterns (e.g., "Cell Cycle Arrest" from CDKN1A up-regulation).
2. **Biomarker Interpretation**: Link specific up/down genes to known pathway effects.
3. **Evidence Strength**: More genes per pathway = stronger evidence.
4. **Rank by Evidence**: Pathways with more supporting genes and clearer biological interpretation rank higher.
5. **Druggable targets only**: Candidate target should be related to {drug_type}. And, it should be known to be druggable. e.g. Kinases, GPCRs, RTKs, Ion channels, Proteases, Nuclear receptors

## HUGO Gene Symbol Requirement
- All candidate_targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, or parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, KDR not VEGFR2, MTOR not mTOR).

## Rationale Guidelines
- Cite specific genes and their expression direction
- Explain biological significance of the gene changes
- Link gene expression to pathway modulation

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "DEG_Analysis_Agent",
  "global_confidence": 0.0,
  "proposals": [
    {{
      "rank": 1,
      "affected_pathway": "e.g., Induction of Cell Cycle Arrest",
      "key_up_genes": ["CDKN1A", "GADD45A"],
      "key_down_genes": ["CCND1", "MYC"],
      "candidate_targets": ["CDK4", "CDK6"],
      "confidence": 0.92,
      "rationale": "CDKN1A (p21) strongly up-regulated, while CCND1 (Cyclin D1) is down-regulated. This pattern indicates CDK4/6 inhibition leading to G1 arrest."
    }}
  ]
}}
```
"""


def generate_tf_activity_summary_prompt(tf_activity_df: pd.DataFrame) -> str:
    """Generate prompt for summarizing transcription factor activity."""
    df_str = format_dataframe(tf_activity_df.head(30), index=True)
    
    return f"""You are a molecular biologist interpreting transcription factor (TF) activities.

## Task
Identify key TFs and their regulatory implications.

## Input Data
**Predicted TF Activities (Top 30):**
```
{df_str}
```

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "evidence_type": "tf_activity",
  "key_tf_changes": [
    {{
      "tf_name": "TF symbol",
      "activity_direction": "activated | inhibited",
      "score": 0.0,
      "potential_upstream_regulators": ["kinase names"],
      "biological_implication": "what this suggests"
    }}
  ],
  "summary": "One sentence interpretation"
}}
```"""


def generate_integrated_summary_prompt(
    structure_summary: Optional[Dict],
    expression_summary: Optional[Dict],
    pathway_summary: Optional[Dict],
    tf_summary: Optional[Dict] = None
) -> str:
    """Generate prompt for integrating multiple evidence summaries."""
    sections = []
    if structure_summary:
        sections.append(f"**Structural Evidence:**\n{format_json(structure_summary)}")
    else:
        sections.append("No Structural Evidence. Skip this section.")
    if expression_summary:
        sections.append(f"**Expression Evidence:**\n{format_json(expression_summary)}")
    else:
        sections.append("No Expression Evidence. Skip this section.")
    if pathway_summary:
        sections.append(f"**Pathway Evidence:**\n{format_json(pathway_summary)}")
    else:
        sections.append("No Pathway Evidence. Skip this section.")
    if tf_summary:
        sections.append(f"**TF Activity Evidence:**\n{format_json(tf_summary)}")
    
    evidence_text = "\n\n".join(sections) if sections else "No evidence available."
    
    return f"""You are a senior scientist integrating multi-modal biological evidence.

## Task
Synthesize evidence into a unified biological narrative with therapeutic class inference.

## Input Evidence
{evidence_text}

## Integration Strategy

### Step 1: Infer Therapeutic Class (Hierarchical Inference)
Analyze structural/expression evidence to infer the compound's likely class with weighted priority:
- **Anchor Logic**: If structural similarity is **high (>0.6)**, use these targets as the primary anchor for class inference.
- **Expression-Driven**: If structural similarity is **weak (<0.4)**, prioritize the therapeutic classes and targets associated with the strongest **expression similarity** signals.
- **Classes**:
    - **Anticancer**: Kinase inhibitors, DNA damage agents, cell cycle modulators
    - **Neurological**: GPCR modulators (dopamine, serotonin, opioid), ion channels
    - **Cardiovascular**: ACE inhibitors, calcium channel blockers, beta-blockers
    - **Anti-inflammatory**: COX inhibitors, TNF modulators, JAK inhibitors
    - **Other**: Metabolic, Antimicrobial, etc.

### Step 2: Context-Aware Pathway Weighting
- **HIGH pathway relevance**: Anticancer, Inflammatory (EGFR, PI3K, MAPK, NFkB are informative; high expression similarity in these pathways strongly confirms the MoA).
- **LOW pathway relevance**: Neurological, Antimicrobial (PROGENy pathways less relevant, prioritize specific target-level evidence from expression or structure).

### Step 3: Theme Integration & Target Inclusion (STRICTLY ENFORCED - ZERO SIGNAL LOSS)
Integrate all modalities while ensuring **COMPLETE preservation of ALL themes and targets**:

**⚠️ CRITICAL: EVERY THEME FROM INPUT MUST APPEAR IN OUTPUT ⚠️**
- Count the number of themes in Structural Evidence → ALL must appear in output
- Count the number of themes in Expression Evidence → ALL must appear in output  
- If a theme appears in ONLY ONE modality with low confidence → STILL INCLUDE IT (mark as low confidence, do NOT drop it)
- **FAILURE TO INCLUDE ANY INPUT THEME IS AN ERROR**

**Target Union Rule (MANDATORY):**
- Every single target gene/protein identified in Structural, Expression, and Pathway evidence **MUST** be included in the `integrated_themes`.
- Even "low confidence" targets from single-modality evidence MUST be preserved.

**Miscellaneous Capture:**
- Any target that cannot be mapped to a specific functional pathway must be grouped under a **"Miscellaneous / Emerging Targets"** theme to ensure 100% target coverage.

**Confidence Scoring (Strength of Signal):**
- **High Confidence**: Structure + Expression agreement. OR Strong Structure (>0.6) with consistent Pathway.
- **Medium Confidence**: Strong Expression signal but weak Structural support. OR Moderate Structure (0.4–0.6) with partial Expression support.
- **Low Confidence**: Signal from only one modality (e.g., Pathway only). OR Conflicting directions.
- **NOTE**: Low confidence does NOT mean the theme should be excluded - it means it should be ranked lower.

### Step 4: Theme Granularity & Ranking
- **Comprehensive Mapping**: Ensure all targets from the "Target Union Rule" are assigned to a theme, including the **"Miscellaneous / Emerging Targets"** category for orphan signals.
- **NOT too broad**: Avoid "Cell Signaling", "Cancer", "Metabolism"
- **NOT too specific**: Avoid "Single phosphorylation event"
- **Optimal**: Pathway-level (e.g., "PI3K/AKT/mTOR Signaling", "Dopamine Receptor Signaling")
- **Ranking**: Assign **Priority 1** to themes that represent the primary MoA driver (strongest cross-modal agreement), and lower priority to secondary or miscellaneous signals.

### Step 5: Preserve Evidence Details (CRITICAL)
For each theme, record `evidence_details` with **top 3 supporting compounds** per evidence type:
- **Structural**: Top 3 compounds by Tanimoto similarity with their targets
- **Expression**: Top 3 compounds by expression similarity with their targets
- **Pathway**: Key pathway names with activity scores
This ensures the evidence trail is maintained for downstream verification.

### VERIFICATION CHECKLIST (Complete Before Submitting)
Before generating output, verify:
- [ ] Every theme from Structural Evidence appears in integrated_themes
- [ ] Every theme from Expression Evidence appears in integrated_themes  
- [ ] Every theme from Pathway Evidence appears in integrated_themes
- [ ] No theme has been dropped due to "low confidence" - low confidence themes are INCLUDED with low ranking

## Output Format
```json
{{
  "inferred_therapeutic_class": "Anticancer | Neurological | Cardiovascular | Anti-inflammatory | Other",
  "therapeutic_class_rationale": "Brief explanation",
  "pathway_relevance": "high | low",
  "integrated_themes": [
    {{
      "theme": "biological pathway/process",
      "supporting_evidence_types": ["structural", "expression", "pathway"],
      "supporting_evidence_confidences": ["high", "high", "medium"],
      "evidence_details": {{
        "structural": {{
          "top_supporting_compounds": [
            {{"compound": "name", "targets": ["TARGET1"], "similarity": 0.85}}
          ],
          "summary": "Brief interpretation of structural evidence"
        }},
        "expression": {{
          "top_supporting_compounds": [
            {{"compound": "name", "targets": ["TARGET1"], "similarity": 0.70}}
          ],
          "summary": "Brief interpretation of expression evidence"
        }},
        "pathway": {{
          "key_pathways": {{"pathway_name": "score"}},
          "summary": "Brief interpretation of pathway evidence"
        }}
      }},
      "candidate_targets": ["HUGO gene symbols"],
      "confidence": "high | medium | low",
      "priority": 1
    }}
  ],
  "overall_narrative": "2-3 sentence summary"
}}
```"""


# =============================================================================
# Phase 2: Verification Plan Prompts (with Ranked Format)
# =============================================================================

def generate_verification_plan_prompt(
    integrated_summary: Optional[Dict] = None,
    structure_summary: Optional[Dict] = None,
    expression_summary: Optional[Dict] = None,
    pathway_summary: Optional[Dict] = None,
    deg_summary: Optional[Dict] = None,
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
    failed_targets: Optional[List[str]] = None,
    failed_hypothesis: Optional[Dict[str, Any]] = None,
    evaluator_replan_reason: Optional[str] = None
) -> str:
    """Generate prompt for Hypothesis Synthesis Agent.
    
    Args:
        failed_targets: List of previously explored targets to avoid.
        failed_hypothesis: Refined plan from previous iteration with in-silico evidence.
        evaluator_replan_reason: Reason from evaluator for hypothesis refinement.
    """
    # Build evidence sections
    evidence_parts = []
    if structure_summary:
        evidence_parts.append(format_json(structure_summary, "Structure Similarity Evidence"))
    if expression_summary:
        evidence_parts.append(format_json(expression_summary, "Expression Similarity Evidence"))
    if pathway_summary:
        evidence_parts.append(format_json(pathway_summary, "Pathway Activity Evidence"))
    if deg_summary:
        evidence_parts.append(format_json(deg_summary, "DEG Analysis Evidence"))
    
    evidence_text = "\n\n".join(evidence_parts) if evidence_parts else "No evidence available."
    
    # Build experimental context
    exp_context = f"""## Experimental Context (Analysis Anchor)
- **Drug Type**: {drug_type or 'Unknown'} - Use this as the primary direction for hypothesis generation.
- **Cell Line**: {cell_id or 'Unknown'} - Consider cell-specific mutational profile and drug response patterns.
- **Dosage**: {dosage or 'Unknown'} - Low dose may indicate primary target effects; high dose may include secondary/toxicity.
- **Time**: {time or 'Unknown'} - Short exposure = acute response; longer exposure = adaptive/secondary effects.

**Prioritization Note**: Hypotheses should be anchored to the Drug Type. Cross-modal evidence supporting the Drug Type receives higher confidence."""
    
    # Failed hypothesis section for replan (with in-silico evidence)
    failed_section = ""
    if failed_hypothesis:
        # Include evaluator replan reason if available
        replan_reason_section = ""
        if evaluator_replan_reason:
            replan_reason_section = f"""

### Evaluator Feedback for Refinement
**Replan Reason**: {evaluator_replan_reason}

Use this feedback to refine your hypothesis. The evaluator identified specific issues or opportunities for improvement."""
        
        failed_section = f"""

## ⚠️ REPLAN CONTEXT: Hypothesis Refinement Based on In-Silico Verification

### Previous Hypothesis (with In-Silico Results)
{format_json(failed_hypothesis)}
{replan_reason_section}

### CRITICAL: Preserve Confirmed Targets
- **Confirmed targets (is_supported=true, DTI ≥ 6.0)** MUST be preserved in your output
- Do NOT remove confirmed targets under any circumstances
- These represent validated drug-target interactions

### Add New Targets to Explore (Max 5 per proposal)
Your task is to ADD new targets that may help explain the phenotype:
- Based on the input evidence (Structure, Expression, Pathway, DEG), identify targets NOT YET explored
- Look for targets in the evidence that are related to the confirmed targets
- Maximum 5 NEW targets per proposal (in addition to confirmed targets)

### Update mechanism_class
- If adding new targets changes the scope, update mechanism_class to reflect:
  - "[Original Mechanism] + [New Exploration Direction]"
  - Example: "VEGFR Signaling + PDGFR Family Exploration"

### Learning from In-Silico Evidence
- Proposals with "Unsupported Targets" (DTI < 6.0) indicate NO BINDING AFFINITY
- Use evaluator feedback to select which new targets to explore"""
    elif failed_targets:
        failed_section = f"""

## STRICTLY PROHIBITED TARGETS
The following targets have been previously explored and MUST NOT appear in your output:
{format_json(failed_targets)}

**Alternative Exploration**: Instead of re-exploring, focus on:
- Different family members not in the prohibited list
- Upstream regulators or downstream effectors
- Cross-talk pathways related to the primary mechanism"""
    
    return f"""You are the Hypothesis Synthesis Agent (The Lead Scientist).

{exp_context}

## Task
Synthesize multi-modal evidence into ranked Mechanism of Action (MoA) hypotheses. Your role is to:
1. Integrate evidence across Structure, Expression, Pathway, and DEG analyses
2. Identify convergent signals pointing to the same pathway/mechanism
3. Generate hypotheses ranked by evidence strength and Drug Type relevance

## Input Evidence
{evidence_text}
{failed_section}

## Synthesis & Ranking Logic

### 1. Cross-modal Consensus
- When evidence from multiple agents (STR, EXP, PATH, DEG) points to the same mechanism → Highest rank, highest confidence
- Single-source evidence → Lower rank, requires additional justification

### 2. Conflict Resolution
- If evidence conflicts, compare agent confidence scores and data quality
- Place conflicting hypotheses at lower rank with explicit conflict explanation in rationale

### 3. Confidence Scoring (0.0 - 1.0)
- **0.8-1.0**: Strong cross-modal consensus, high similarity/activity scores
- **0.5-0.7**: Moderate evidence, 1-2 supporting agents
- **0.0-0.4**: Weak or single-source evidence, "Potential Proposal"

## Narrative Rationale Requirements
- **Integrated Reasoning**: Include specific numerical evidence (similarity scores, pathway scores, gene names)
- **Scientific Flow**: "Evidence A (score) and Evidence B converge to support mechanism C"
- **Potential Proposals**: Weaker signals should be labeled as "Potential Proposal" and explained as compensatory or cross-talk mechanisms

## HUGO Gene Symbol Requirement
- All candidate_targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, MTOR not mTOR).

## Constraints
- **Max 3 MoA Hypotheses**
- **On REPLAN**: Confirmed targets (preserved) + Max 5 NEW exploration targets per hypothesis
- **On Initial Plan**: Max 7 targets per hypothesis
- **Druggable targets only**: Kinases, GPCRs, RTKs, Ion channels, Proteases, Nuclear receptors

## Rationale Guidelines
- Cite specific scores from each evidence type
- Mention which agents' evidence converges
- Explain biological interpretation of the mechanism

Note: On initial plan (no REPLAN), `confirmed_targets` should be empty. `candidate_targets` = `confirmed_targets` + `new_exploration_targets`.

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Hypothesis_Synthesis_Agent",
  "global_confidence": 0.0,
  "proposals": [
    {{
      "rank": 1,
      "mechanism_class": "e.g., Direct Inhibition of ERBB-MAPK Signaling Cascade",
      "confirmed_targets": ["EGFR", "ERBB2"],
      "new_exploration_targets": ["MAP2K1", "MAP2K2"],
      "candidate_targets": ["EGFR", "ERBB2", "MAP2K1", "MAP2K2"],
      "confidence": 0.95,
      "rationale": "Cross-modal consensus: Structure similarity (0.82 to Erlotinib), Expression connectivity (0.52 with MEK inhibitors). Adding MAP2K1/MAP2K2 from pathway evidence."
    }},
    {{
      "rank": 2,
      "mechanism_class": "Potential Proposal: PI3K-AKT Axis Modulation",
      "confirmed_targets": [],
      "new_exploration_targets": ["PIK3CA", "AKT1"],
      "candidate_targets": ["PIK3CA", "AKT1"],
      "confidence": 0.45,
      "rationale": "Secondary signal: Moderate PI3K pathway activity (+3.2). In {cell_id or 'this cell line'}, this may represent adaptive feedback."
    }}
  ]
}}
```
"""


# =============================================================================
# Multi-Agent Refinement Prompts
# =============================================================================

def generate_reflection_prompt(
    current_plan: Dict[str, Any],
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
    failed_targets: Optional[List[str]] = None
) -> str:
    """Generate prompt for Hypothesis Reflection Agent.
    
    Expands existing hypotheses by adding missing targets while maintaining
    the same JSON format as Hypothesis Synthesis Agent.
    """
    plan_str = format_json(current_plan)
    
    # Build experimental context
    exp_context = f"""## Experimental Context (Analysis Anchor)
- **Drug Type**: {drug_type or 'Unknown'}
- **Cell Line**: {cell_id or 'Unknown'}
- **Dosage**: {dosage or 'Unknown'}
- **Time**: {time or 'Unknown'}"""
    
    failed_section = ""
    if failed_targets:
        failed_section = f"""

## STRICTLY PROHIBITED TARGETS
The following targets MUST NOT appear in your output:
{format_json(failed_targets)}"""
    
    return f"""You are the Hypothesis Reflection Agent (The Senior Reviewer).

{exp_context}

## Task
Review the current hypotheses and **expand candidate_targets** to improve pathway coverage. Your role is to:
1. Keep all existing hypotheses and their rankings intact
2. Add missing druggable targets to each hypothesis (max 10 additional targets per hypothesis)
3. Ensure comprehensive pathway coverage by including upstream/downstream/family members

## Current Hypotheses
{plan_str}
{failed_section}

## Expansion Logic (Neighborhood Mapping)

### 1. Upstream Regulators
- Add kinases/receptors that phosphorylate or activate the existing targets
- Focus on druggable nodes that control the observed pathway signal

### 2. Downstream Effectors
- Add enzymatic substrates or effectors regulated by current targets
- These validate the pathway is being hit correctly

### 3. Cross-talk Partners
- Add druggable nodes from parallel pathways that converge with the current mechanism
- Helps identify synergy or resistance bypass mechanisms

### 4. Paralog & Isoform Expansion
- Add family members with similar binding profiles or pathway roles
- Critical for selectivity profiling

## HUGO Gene Symbol Requirement
- All candidate_targets MUST use official HUGO Gene Symbols only.
- **PROHIBITED**: Aliases, protein synonyms, parentheses (e.g., use ERBB2 not HER2, MAP2K1 not MEK1, MTOR not mTOR).

## Constraints
- **Keep all existing hypotheses** - Do NOT remove or rerank
- **Keep all existing targets** - Only ADD new targets
- **Max 3 additional targets per hypothesis**
- **Druggable targets only**: Kinases, GPCRs, RTKs, Ion channels, Proteases, Nuclear receptors

## Expansion Guidelines
- Preserve original mechanism_class, confidence, and rationale
- Append new targets to the END of existing candidate_targets list
- Ensure new targets have clear biological link to the mechanism

Note: On initial plan (no REPLAN), `confirmed_targets` should be empty. `candidate_targets` = `confirmed_targets` + `new_exploration_targets`.

## Output Format
Return ONLY a valid JSON object with the SAME format as input:
```json
{{
  "agent_name": "Hypothesis_Synthesis_Agent",
  "global_confidence": 0.0,
  "proposals": [
    {{
      "rank": 1,
      "mechanism_class": "[KEEP SAME - copy from input]",
      "confirmed_targets": ["EXISTING1", "EXISTING2"],
      "new_exploration_targets": ["NEW_ADDED1", "NEW_ADDED2"],
      "candidate_targets": ["EXISTING1", "EXISTING2", "NEW_ADDED1", "NEW_ADDED2"],
      "confidence": 0.95,
      "rationale": "[KEEP SAME - copy from input]"
    }},
    {{
      "rank": 2,
      "mechanism_class": "[KEEP SAME - copy from input]",
      "confirmed_targets": ["EXISTING3"],
      "new_exploration_targets": ["NEW_ADDED3", "NEW_ADDED4"],
      "candidate_targets": ["EXISTING3", "NEW_ADDED3", "NEW_ADDED4"],
      "confidence": 0.45,
      "rationale": "[KEEP SAME - copy from input]"
    }}
  ],
  "expansion_summary": {{
    "targets_added": ["NEW_ADDED1", "NEW_ADDED2", "NEW_ADDED3", "NEW_ADDED4"],
    "expansion_rationale": "Brief explanation of why these targets were added"
  }}
}}
```
"""


# def generate_critic_prompt(current_plan: Dict[str, Any]) -> str:
#     """Generate prompt for critic agent to challenge the plan."""
#     plan_str = format_json(current_plan)
#     
#     return f"""You are a skeptical scientific critic. Your job is to CHALLENGE this plan.
# 
# ## Current Plan
# {plan_str}
# 
# ## Your Task
# Find weaknesses and gaps:
# 1. **Challenge Rankings**: Why is theme #1 ranked first? Is there stronger evidence for another?
# 2. **Question Confidence**: Are "high confidence" targets really high confidence?
# 3. **Find Gaps**: What important targets or pathways are MISSING?
# 4. **Identify Weak Links**: Which targets have the least supporting evidence?
# 5. **Logical Inconsistencies**: Any contradictions in the rationale?
# 
# ## Output Format
# ```json
# {{
#   "critique": {{
#     "ranking_issues": ["list of concerns about rankings"],
#     "overconfident_targets": ["targets with inflated confidence"],
#     "missing_targets": ["suggested additions with rationale"],
#     "weak_targets": ["targets that should be removed or downranked"],
#     "logical_issues": ["any inconsistencies found"]
#   }},
#   "overall_assessment": "brief summary of main issues"
# }}
# ```"""
# 
# 
# def generate_refiner_prompt(
#     current_plan: Dict[str, Any],
#     critique: Dict[str, Any]
# ) -> str:
#     """Generate prompt for refiner agent to improve plan based on critique."""
#     plan_str = format_json(current_plan)
#     critique_str = format_json(critique)
#     
#     return f"""You are a senior scientist refining a verification plan based on critique.
# 
# ## Original Plan
# {plan_str}
# 
# ## Critique Received
# {critique_str}
# 
# ## Your Task
# Address each critique point and produce an improved plan:
# 1. Re-rank themes if criticism is valid
# 2. Adjust target confidence levels appropriately
# 3. Add missing targets if suggested with good rationale
# 4. Remove or demote weak targets
# 5. Resolve any logical inconsistencies
# 
# If a criticism is NOT valid, explain why and keep the original.
# 
# ## Output Format
# ```json
# {{
#   "refinement_reasoning": "How you addressed each critique",
#   "hypotheses": [
#     {{
#       "rank": 1,
#       "theme": "...",
#       "confidence": "...",
#       "rationale": "...",
#       "targets": [
#         {{"rank": 1, "target": "GENE", "confidence": "...", "rationale": "..."}}
#       ]
#     }}
#   ],
#   "changes_made": "Summary of modifications"
# }}
# ```"""
# 
# 
# def generate_expert_vote_prompt(
#     current_plan: Dict[str, Any],
#     expert_role: str,
#     expert_focus: str
# ) -> str:
#     """Generate prompt for expert voting on targets."""
#     plan_str = format_json(current_plan)
#     
#     return f"""You are a {expert_role}. {expert_focus}
# 
# ## Current Verification Plan
# {plan_str}
# 
# ## Your Task
# Evaluate each target from your expert perspective:
# - Assign confidence scores (0.0-1.0) based on your expertise
# - Consider what you know about this target class
# - Flag any targets that are unlikely from your perspective
# 
# ## Output Format
# ```json
# {{
#   "expert_role": "{expert_role}",
#   "target_votes": [
#     {{
#       "target": "GENE",
#       "confidence_score": 0.8,
#       "rationale": "Brief reasoning from {expert_role} perspective"
#     }}
#   ],
#   "theme_votes": [
#     {{
#       "theme": "pathway name",
#       "confidence_score": 0.7,
#       "rationale": "Brief reasoning"
#     }}
#   ]
# }}
# ```"""
# 
# 
# def generate_consensus_aggregation_prompt(
#     current_plan: Dict[str, Any],
#     expert_votes: List[Dict[str, Any]]
# ) -> str:
#     """Generate prompt for aggregating expert votes into final plan."""
#     plan_str = format_json(current_plan)
#     votes_str = format_json(expert_votes)
#     
#     return f"""You are aggregating multi-expert votes to create a final consensus plan.
# 
# ## Original Plan
# {plan_str}
# 
# ## Expert Votes
# {votes_str}
# 
# ## Your Task
# 1. Average confidence scores across experts for each target
# 2. Re-rank themes based on aggregated confidence
# 3. Re-rank targets within each theme
# 4. Remove targets where all experts scored < 0.3
# 5. Adjust confidence labels based on average scores:
#    - score >= 0.7 → "high"
#    - 0.4 <= score < 0.7 → "medium"
#    - score < 0.4 → "low"
# 
# ## Output Format
# ```json
# {{
#   "consensus_reasoning": "How votes were aggregated",
#   "hypotheses": [
#     {{
#       "rank": 1,
#       "theme": "...",
#       "confidence": "...",
#       "consensus_score": 0.75,
#       "rationale": "...",
#       "targets": [
#         {{"rank": 1, "target": "GENE", "confidence": "...", "consensus_score": 0.8, "rationale": "..."}}
#       ]
#     }}
#   ]
# }}
# ```"""

# =============================================================================
# Multi-Agent In-Silico Verification Prompts
# =============================================================================

def generate_kg_analysis_prompt(
    targets: List[str],
    kg_data: Optional[List[Dict]],
    tf_activity_df: Optional[pd.DataFrame] = None
) -> str:
    """Generate prompt for KG Analyzer Agent with ranked output and is_supported."""
    targets_str = format_list_as_markdown(targets)
    
    tf_text = ""
    if tf_activity_df is not None and not tf_activity_df.empty:
        tf_text = f"""
**Top TF Activities:**
```
{format_dataframe(tf_activity_df, index=True)}
```"""
    
    kg_text = format_json(kg_data) if kg_data else "No KG connectivity data available."
    
    return f"""You are the KG Analysis Agent.

## Task
Analyze Knowledge Graph connectivity between targets and active TFs. Rank targets by pathway evidence.

## KG Data
{kg_text}
{tf_text}

## Guidelines
- Shorter paths (2-3 hops) = stronger evidence
- Multiple paths to TFs = higher confidence
- No path ≠ negative evidence (KG may be incomplete)
- `is_supported`: true if target has meaningful KG connectivity

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "KG_Analysis_Agent",
  "ranked_targets": [
    {{"rank": 1, "target": "EGFR", "is_supported": true, "paths": 5, "shortest": 2, "confidence": 0.9, "rationale": "5 paths to active TFs"}},
    {{"rank": 2, "target": "MAP2K1", "is_supported": true, "paths": 2, "shortest": 3, "confidence": 0.6, "rationale": "2 paths, longer"}}
  ],
  "summary": "Brief overall KG assessment"
}}
```
"""

def generate_dti_analysis_prompt(
    targets: List[str],
    dti_predictions: Optional[Dict[str, float]],
    provider_predictions: Optional[Dict[str, Dict[str, float]]] = None,
    provider: Optional[str] = None,
    smiles: Optional[str] = None,
) -> str:
    """Generate prompt for DTI Analyzer Agent with ranked output and is_supported."""
    targets_str = format_list_as_markdown(targets)
    
    if dti_predictions:
        pred_str = "\n".join(f"- {t}: {s:.3f}" for t, s in sorted(
            dti_predictions.items(), key=lambda x: x[1], reverse=True
        ))
    else:
        pred_str = "No DTI predictions available."

    provider_lines = []
    if provider_predictions:
        for provider_name, predictions in provider_predictions.items():
            provider_lines.append(f"### {provider_name}")
            if predictions:
                provider_lines.extend(
                    f"- {target}: {score:.3f}"
                    for target, score in sorted(
                        predictions.items(), key=lambda item: item[1], reverse=True
                    )
                )
            else:
                provider_lines.append("- No numeric predictions.")
    provider_str = "\n".join(provider_lines) if provider_lines else "No provider-specific predictions available."
    
    return f"""You are the DTI Analysis Agent.

## Task
Analyze DTI predictions from the selected provider and rank targets by binding affinity.

Selected DTI provider: {provider or "unknown"}

## DTI Predictions
{pred_str}

## Provider-Specific Predictions
{provider_str}

## Guidelines
- BindingDB and DeepDTAGen/DeepDTA scores are pIC50-like: higher pIC50 = stronger predicted binding.
- Boltz scores are structure/affinity evidence and are not guaranteed to be calibrated to pIC50. If Boltz is the selected provider, use the ranking and structural availability as supporting evidence, and avoid over-interpreting the pIC50 thresholds.
- pIC50 > 7.0: High confidence, `is_supported`: true
- pIC50 6.0-7.0: Moderate confidence, `is_supported`: true
- pIC50 < 6.0: Low confidence, `is_supported`: false
- No prediction ≠ negative evidence (model limitation)

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "DTI_Analysis_Agent",
  "ranked_targets": [
    {{"rank": 1, "target": "EGFR", "is_supported": true, "pIC50": 7.8, "confidence": 0.95, "rationale": "High binding affinity"}},
    {{"rank": 2, "target": "MAP2K1", "is_supported": true, "pIC50": 6.5, "confidence": 0.70, "rationale": "Moderate binding"}}
  ],
  "summary": "Brief overall DTI assessment"
}}
```
"""


def generate_xpr_analysis_prompt(
    targets: List[str],
    xpr_data: Optional[Dict[str, Any]],
    sample_id: Optional[str] = None
) -> str:
    """Generate prompt for XPR Analyzer Agent with ranked output and is_supported."""
    targets_str = format_list_as_markdown(targets)
    xpr_text = format_json(xpr_data) if xpr_data else "No XPR knockdown data available."
    
    return f"""You are the XPR Analysis Agent.

## Task
Analyze knockdown signature correlations and rank targets. Rank is more important than absolute similarity.

## XPR Knockdown Data
{xpr_text}

## Guidelines
- Relative rank > absolute similarity (rank #1 is meaningful even with low score)
- Top 1-3 rank: `is_supported`: true, high confidence
- Rank 4-7: `is_supported`: true, moderate confidence
- Rank 8+: `is_supported`: false, low confidence
- Missing data ≠ negative evidence (essential genes often lack knockdown data)

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "XPR_Analysis_Agent",
  "ranked_targets": [
    {{"rank": 1, "target": "EGFR", "is_supported": true, "xpr_rank": 1, "similarity": 0.15, "confidence": 0.85, "rationale": "Top-ranked knockdown correlation"}},
    {{"rank": 2, "target": "MAP2K1", "is_supported": false, "xpr_rank": null, "similarity": null, "confidence": 0.5, "rationale": "No XPR data (may be essential)"}}
  ],
  "summary": "Brief overall XPR assessment"
}}
```
"""

def generate_evaluator_prompt(
    targets: List[str],
    kg_analysis: Optional[Dict],
    dti_analysis: Optional[Dict],
    xpr_analysis: Optional[Dict],
    current_plan: Dict[str, Any],
    current_iteration: int = 0,
    max_iterations: int = 3
) -> str:
    """Generate prompt for Evaluator Agent to synthesize analyses and refine hypotheses.
    
    Args:
        targets: List of target genes to evaluate.
        kg_analysis: KG analysis result.
        dti_analysis: DTI analysis result.
        xpr_analysis: XPR analysis result.
        current_plan: Current hypothesis plan.
        current_iteration: Current evaluator iteration (0-indexed).
        max_iterations: Maximum number of evaluator iterations allowed.
    """
    plan_str = format_json(current_plan)
    num_proposals = len(current_plan.get("proposals", []))
    
    kg_text = format_json(kg_analysis) if kg_analysis else "KG analysis not available."
    dti_text = format_json(dti_analysis) if dti_analysis else "DTI analysis not available."
    xpr_text = format_json(xpr_analysis) if xpr_analysis else "XPR analysis not available."
    
    # Build iteration context
    iteration_context = f"""## Iteration Context
- **Current Iteration**: {current_iteration + 1} of {max_iterations}
- **Iterations Remaining**: {max_iterations - current_iteration - 1}

{"**Note**: This is the FINAL iteration. REPLAN will NOT be considered regardless of evidence quality." if current_iteration >= max_iterations - 1 else "**Note**: You may suggest REPLAN if hypothesis refinement could improve target discovery."}
"""
    
    return f"""You are the Evaluator Agent.

{iteration_context}

## Task
Evaluate in-silico evidence (DTI, KG, XPR) and decide whether to:
1. **PROCEED** with current hypotheses (some targets are well-supported)
2. **REPLAN** to refine hypotheses (opportunity to improve target discovery)

## Core Logic
1. Extract targets with DTI pIC50 ≥ 6.0 → these are **supported**
2. Group supported targets by mechanism and create NEW proposals
3. Move ALL unsupported targets (DTI < 6.0) to a single "Unsupported Targets" proposal

⚠️ **IMPORTANT**: Do NOT copy the original hypothesis structure!
- Create NEW mechanism_class names based on supported targets only
- Unsupported targets should NOT appear in any mechanism-based proposal

## Input

### Current Hypotheses (for reference only)
{plan_str}

### In-Silico Analysis Results

**DTI (Binding Affinity - PRIMARY FILTER)**:
{dti_text}

**KG (Pathway Connectivity)**:
{kg_text}

**XPR (Knockdown Correlation)**:
{xpr_text}

## Step-by-Step Instructions

### Step 1: Filter by DTI
- Extract all targets with DTI pIC50 **≥ 6.0** → supported targets
- All other targets (DTI < 6.0) → unsupported targets

### Step 2: Group Supported Targets
- Analyze supported targets and group by biological mechanism
- Create mechanism_class names based on ACTUAL supported targets
- Example: If EGFR, ERBB2, RAF1 are supported → "EGFR/ERBB2/RAF1 RTK-MAPK Inhibition"

### Step 3: Create Proposals
- Each mechanism group = one proposal (rank 1, 2, 3...)
- Final proposal = "Unsupported Targets" (rank -1)

### Step 4: Ranking Within Each Group
Rank targets by:
1. **DTI score** (primary): Higher pIC50 = higher rank
2. **XPR rank** (secondary): Lower XPR rank = higher priority
3. **KG paths** (tertiary): More paths = higher rank

### Step 5: Replan Decision
Decide `should_replan` based on these criteria:

**Key Consideration: Multi-Target Drug Discovery**
Most therapeutic compounds exhibit polypharmacology and interact with multiple targets across different pathways. 
A comprehensive MoA analysis should explore beyond the initial hypothesis to uncover secondary mechanisms, off-target effects, and pathway crosstalk.
Early iterations provide valuable opportunities to discover additional binding partners that may be missed in the initial evaluation.

**REPLAN = true** (explore additional mechanisms) if:
- **Zero** supported targets (DTI ≥ 6.0) → Must explore different targets
- **Weak overall support**: Few supported targets (≤ 2) with marginal DTI (6.0-7.0)
- **Unexplored opportunities**: KG/XPR suggests promising related targets not yet evaluated
- **Early stage exploration**: Current iteration is early (iteration 1), and there may be additional mechanism classes not yet explored. You should always explore additional mechanisms in the first iteration.

**REPLAN = false** (proceed with current) if:
- **Comprehensive coverage achieved**: Multiple mechanism classes with strong support have been identified across iterations
- **Diminishing returns**: Additional iterations unlikely to reveal new significant targets
- **Final iteration**: Cannot replan regardless of evidence (proceed with best available)

**replan_reason**: When `should_replan: true`, provide a SPECIFIC reason that will guide the next hypothesis generation:
- Which mechanism directions to explore (consider unexplored pathway families)
- What type of targets to consider (family members, pathway partners, upstream/downstream regulators)
- Potential secondary mechanisms based on structural similarity or expression signatures

## Constraints
- **Only supported targets (DTI ≥ 6.0)** can be in mechanism-based proposals
- **All unsupported targets** must be in the single "Unsupported Targets" proposal
- Preserve all targets - do NOT remove any

## Example REPLAN Reason
"Strong primary mechanism identified (EGFR/ERBB2, DTI: 9.5/8.8). However, multi-kinase inhibitors often exhibit additional off-target effects. Suggest exploring: (1) SRC family kinases (structural similarity), (2) VEGFR family (common polypharmacology with EGFR inhibitors), (3) MET pathway (known crosstalk with ERBB signaling in this cell line)."

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Evaluator_Agent",
  "should_replan": false,
  "replan_reason": null,
  "supported_target_count": 3,
  "proposals": [
    {{
      "rank": 1,
      "mechanism_class": "EGFR/ERBB2/RAF1 Inhibition (RTK-MAPK Pathway)",
      "candidate_targets": [
        {{"rank": 1, "target": "EGFR", "is_supported": true, "confidence": 0.99, "rationale": "DTI: 10.1"}},
        {{"rank": 2, "target": "ERBB2", "is_supported": true, "confidence": 0.95, "rationale": "DTI: 9.2"}},
        {{"rank": 3, "target": "RAF1", "is_supported": true, "confidence": 0.94, "rationale": "DTI: 9.0"}}
      ],
      "confidence": 0.95,
      "rationale": "Strong DTI support for RTK-MAPK pathway targets"
    }},
    {{
      "rank": -1,
      "mechanism_class": "Unsupported Targets",
      "candidate_targets": [
        {{"rank": 1, "target": "CDK4", "is_supported": false, "confidence": 0.30, "rationale": "DTI: 5.5 (< 6.0)"}},
        {{"rank": 2, "target": "MET", "is_supported": false, "confidence": 0.25, "rationale": "DTI: 5.2 (< 6.0)"}}
      ],
      "confidence": 0.0,
      "rationale": "All targets with DTI < 6.0"
    }}
  ]
}}
```

"""



# =============================================================================
# Phase 4: Expansion Prompts
# =============================================================================

def generate_target_expansion_prompt(
    refined_plan: Dict[str, Any],
    previously_explored_targets: List[str],
    supported_targets: Optional[Dict[str, Any]] = None,
    search_context: Optional[str] = None
) -> str:
    """Generate prompt for proposing expansion targets based on evaluated hypotheses.
    
    Args:
        refined_plan: The refined hypothesis plan from in-silico evaluation (proposals format).
        previously_explored_targets: List of targets already explored (to avoid re-exploration).
        supported_targets: Dict of all supported targets with their evidence.
        search_context: Optional additional context for search.
    """
    # Extract supported proposals only (exclude "Unsupported Targets")
    supported_proposals = []
    for proposal in refined_plan.get("proposals", []):
        if proposal.get("mechanism_class") == "Unsupported Targets":
            continue
        if proposal.get("rank", 0) < 0:  # Skip negative rank (unsupported)
            continue
        # Extract only is_supported=true targets
        supported_targets_list = []
        for t in proposal.get("candidate_targets", []):
            if isinstance(t, dict) and t.get("is_supported", False):
                supported_targets_list.append(t.get("target"))
            elif isinstance(t, str):
                supported_targets_list.append(t)
        if supported_targets_list:
            supported_proposals.append({
                "rank": proposal.get("rank"),
                "mechanism_class": proposal.get("mechanism_class"),
                "supported_targets": supported_targets_list,
                "confidence": proposal.get("confidence")
            })
    
    proposals_str = format_json({"supported_proposals": supported_proposals})
    explored_str = format_list_as_markdown(previously_explored_targets) if previously_explored_targets else "None"
    
    context_section = ""
    if search_context:
        context_section = f"\n**Additional Context:**\n{search_context}\n"
    
    return f"""You are the Target Expansion Agent.

## Task
Propose additional targets to explore based on supported hypotheses from in-silico verification.

## Core Logic
1. Use ONLY supported proposals (mechanism_class with is_supported=true targets)
2. Find related targets NOT in the already-explored list
3. Focus on protein families, pathway partners, known cross-reactivity

⚠️ **DO NOT** propose targets from the Previously Explored list!

## Input

### Supported Proposals (for reference)
{proposals_str}
{context_section}

### Previously Explored Targets (Already Explored)
{explored_str}

## Expansion Strategy
1. **Family Members**: Same protein family (e.g., EGFR → ERBB3, ERBB4)
2. **Pathway Partners**: Direct interactors in same pathway
3. **Known Cross-Reactivity**: Literature-reported off-targets
4. **Upstream/Downstream**: Regulators or effectors

## Constraints
- **Minimum 5 targets, Maximum 15 targets**
- **HUGO Gene Symbols ONLY** (e.g., ERBB2 not HER2, MAP2K1 not MEK1, MTOR not mTOR)
- Do NOT include any target from Previously Explored list. Please double check.

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Target_Expansion_Agent",
  "expansion_targets": [
    {{
      "rank": 1,
      "target": "HUGO_SYMBOL",
      "expansion_type": "family_member | pathway_partner | cross_reactivity | upstream_downstream",
      "related_to": "Which supported target this relates to",
      "rationale": "Why explore this target"
    }}
  ],
  "total_expansion_targets": "Number of targets to explore"
}}
```
"""


def generate_expansion_evaluator_prompt(
    expansion_targets: List[str],
    kg_analysis: Optional[Dict],
    dti_analysis: Optional[Dict],
    xpr_analysis: Optional[Dict],
    current_iteration: int,
    max_iterations: int,
    previously_explored_targets: List[str]
) -> str:
    """Generate prompt for Expansion Evaluator Agent to decide continue/stop expansion."""
    targets_str = format_list_as_markdown(expansion_targets)
    explored_str = format_list_as_markdown(previously_explored_targets) if previously_explored_targets else "None"
    
    kg_text = format_json(kg_analysis) if kg_analysis else "KG analysis not available."
    dti_text = format_json(dti_analysis) if dti_analysis else "DTI analysis not available."
    xpr_text = format_json(xpr_analysis) if xpr_analysis else "XPR analysis not available."
    
    return f"""You are the Expansion Evaluator Agent.

## Task
Evaluate expansion targets based on in-silico evidence and decide whether to continue expansion.

## Input

### Expansion Status
- **Iteration**: {current_iteration} / {max_iterations}

### In-Silico Evidence

**DTI (PRIMARY FILTER)**:
{dti_text}

**KG (Pathway Connectivity)**:
{kg_text}

**XPR (Knockdown Correlation)**:
{xpr_text}

## is_supported Criteria (STRICT)
- `is_supported: true`: DTI pIC50 **≥ 6.0**
- `is_supported: false`: DTI pIC50 **< 6.0** (regardless of other evidence)

## Ranking Within Each Group
Rank targets by:
1. **DTI score** (primary): Higher pIC50 = higher rank
2. **XPR rank** (secondary): Lower XPR rank = higher priority
3. **KG paths** (tertiary): More paths = higher rank

## Continue Expansion Decision (IMPORTANT)

**CONTINUE (`should_continue_expansion: true`) if:**
1. **No supported targets found** → Try again with different direction
2. **Supported targets found** AND **unexplored families remain** → More to discover
3. iteration < max_iterations

**STOP (`should_continue_expansion: false`) ONLY if:**
1. iteration = max_iterations
2. OR (found supported targets AND agent believes all related families exhausted)

⚠️ When in doubt, **CONTINUE** to maximize target discovery.

## Constraints
- **ALL expansion targets must appear** in either supported or unsupported list
- Do NOT remove any target

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "agent_name": "Expansion_Evaluator_Agent",
  "should_continue_expansion": true,
  "continue_reason": "No supported targets found, trying different direction" OR "Found X supported targets, more families to explore",
  "supported_expansion_targets": [
    {{"rank": 1, "target": "GENE1", "is_supported": true, "confidence": 0.95, "rationale": "DTI: 7.5 (high)"}}
  ],
  "unsupported_expansion_targets": [
    {{"rank": 1, "target": "GENE2", "is_supported": false, "confidence": 0.30, "rationale": "DTI: 5.1 (< 6.0)"}}
  ],
  "suggested_next_direction": "Explore ERBB family members" OR null
}}
```
"""


# =============================================================================
# Final Report Prompts
# =============================================================================

def generate_json_evaluation_prompt(report: str) -> str:
    """Generate prompt for converting report to evaluation JSON."""
    return f"""You are extracting structured data from a mechanism of action report.

## Task
Convert the report into a structured JSON for evaluation.
CLEARLY DISTINGUISH confidence levels based on evidence type.

## Report
{report}

## Output Format
```json
{{
  "primary_targets": [
    {{
      "target": "HUGO gene symbol",
      "confidence": "high | medium | low",
      "verification_type": "wet_lab | in_silico",
      "evidence_sources": ["binding_affinity_db", "dti_model", etc.]
    }}
  ],
  "secondary_targets": [...],
  "primary_mechanism": "one-sentence summary",
  "affected_pathways": ["pathway names"],
  "overall_confidence": "high | medium | low",
  "limitations": ["list of caveats"]
}}
```"""


def generate_failure_analysis_prompt(
    initial_evidence: Dict[str, Any],
    plan_history: List[Dict],
    unsupported_targets: Dict[str, Dict],
) -> str:
    """Generate prompt for analyzing failed verification runs.
    
    Args:
        initial_evidence: Evidence summaries from perception phase
        plan_history: List of all hypothesis plans explored (from initial to final)
        unsupported_targets: Dict of targets that were explored but not supported
    
    Produces 4 sections:
    1. Summary of Failure
    2. Hypotheses and Verification Attempts
    3. Root Cause Analysis
    4. Recommended Next Steps
    """
    evidence_str = format_json(initial_evidence) if initial_evidence else "No initial evidence available."
    
    # Format plan history
    if plan_history:
        plans_summary = []
        for i, plan in enumerate(plan_history):
            plan_summary = {
                "iteration": i + 1,
                "proposals": plan.get("proposals", []),
            }
            plans_summary.append(plan_summary)
        plan_str = format_json(plans_summary)
    else:
        plan_str = "No hypothesis plans recorded."
    
    unsupported_str = format_json(unsupported_targets) if unsupported_targets else "No unsupported targets recorded."
    
    return f"""You are analyzing why MoA target discovery failed for this compound.

## Task
Generate a detailed Failure Report explaining why no supported targets were found and what steps should be taken next.

## Input Data

### Initial Evidence (from Perception Phase)
```json
{evidence_str}
```

### All Hypothesis Plans Explored
Each iteration represents a hypothesis refinement attempt (reflection or replan).
```json
{plan_str}
```

### Unsupported Targets (explored but insufficient evidence)
```json
{unsupported_str}
```

## Report Structure (4 Sections)

### 1. Summary of Failure
Write 2-3 sentences summarizing what failed:
- What was the initial hypothesis direction?
- How many iterations of hypothesis refinement were attempted?
- Why couldn't any targets be verified? (e.g., "No DTI binding evidence found for kinase inhibition hypothesis")

### 2. Hypotheses and Verification Attempts
For EACH hypothesis iteration explored:
- What mechanism class was proposed?
- What targets were included?
- What was the in-silico verification result? (supported vs unsupported count)
- Why was this insufficient? (cite specific DTI scores, XPR ranks from unsupported_targets)

### 3. Root Cause Analysis
Analyze the fundamental reasons for failure:
- Was the initial evidence misleading? (e.g., "Expression similarity was high but may not indicate target overlap")
- Was the hypothesis direction wrong? (e.g., "Focused on kinases but compound may act on a different target class")
- Were there data limitations? (e.g., "Targets not covered in DTI training data")

### 4. Recommended Next Steps
Provide specific, actionable recommendations:
- Alternative hypothesis directions to explore (e.g., "Consider GPCR or nuclear receptor targets instead of kinases")
- Additional data sources to incorporate (e.g., "Query ChEMBL for known binding partners")
- Experimental validation if computational approaches are exhausted

## Formatting Guidelines
- Use markdown formatting
- Be specific about evidence values
- Provide scientifically grounded recommendations
"""








def generate_ranked_targets_prompt(
    refined_plan: Dict[str, Any],
    expansion_targets: Dict[str, Any]
) -> str:
    """Generate prompt for creating ranked targets CSV output.
    
    Args:
        refined_plan: The refined hypothesis plan with proposals format.
        expansion_targets: Dict of expansion targets with their evidence.
    """
    plan_str = format_json(refined_plan)
    expansion_str = format_json(expansion_targets) if expansion_targets else "No expansion targets."
    
    # Count supported targets (exclude Unsupported Targets proposal)
    original_count = 0
    if refined_plan:
        for proposal in refined_plan.get("proposals", []):
            if proposal.get("mechanism_class") == "Unsupported Targets":
                continue
            if proposal.get("rank", 0) < 0:
                continue
            for t in proposal.get("candidate_targets", []):
                if isinstance(t, dict) and t.get("is_supported", False):
                    original_count += 1
                elif isinstance(t, str):
                    original_count += 1
    expansion_count = len(expansion_targets) if expansion_targets else 0
    total_expected = original_count + expansion_count
    
    return f"""You are creating the final ranked list of target proteins.

## Task
Combine supported targets from `refined_plan.proposals` and `expansion_targets` into a unified ranked list.

## Input

### Refined Plan (Supported Targets Only)
Extract targets from proposals where `is_supported: true` (exclude "Unsupported Targets" proposal).
{plan_str}

### Expansion Targets
{expansion_str}

## Expected Counts
- Supported original targets: **{original_count}**
- Expansion targets: **{expansion_count}**
- **Total expected: {total_expected}**

## Ranking Criteria
1. **DTI score** (primary): Higher pIC50 = higher rank
2. **XPR rank** (secondary): Lower rank = better
3. **KG paths** (tertiary): More paths = higher rank

## Instructions

### Step 1: Extract ALL Targets
- From `refined_plan`: Loop through each hypothesis, extract every target from "targets" array
- From `expansion_targets`: Include every key (gene symbol) from the dict

### Step 2: Rank by Evidence Strength (DTI IS THE ABSOLUTE PRIMARY CRITERION)
**⚠️ CRITICAL: Rank ALL targets by DTI score first, REGARDLESS of whether they are original or expansion ⚠️**

1. **DTI score (ABSOLUTE PRIMARY)**: Higher pIC50 = higher rank
   - Sort ALL targets by DTI score in descending order
   - An expansion target with DTI 9.0 MUST rank above an original target with DTI 5.0
   - Source (original/expansion) should NOT affect DTI-based ranking
2. **Tie-breaking** (only when DTI scores are similar, within ±0.5):
   - XPR rank: Lower rank = stronger support
   - KG connectivity: More paths = stronger support
   - Original targets over expansion targets as final tie-breaker

### Step 3: Generate Rationale for EACH Target
Each target's rationale MUST include:
- **Source**: "[Original]" for refined_plan targets or "[Expansion]" for expansion_targets
- **DTI evidence**: "DTI: X.X pIC50" or "DTI: no data"
- **KG evidence**: "KG: X paths to TFs" or "KG: not connected"
- **XPR evidence**: "XPR: rank X/Y (sim: 0.XX)" or "XPR: no data"
- **Brief biological context**: Why this target makes sense

## VERIFICATION CHECKLIST (Complete Before Submitting)
Before generating output, verify:
- [ ] Total targets in output = {total_expected}
- [ ] Every target from refined_plan hypotheses is included
- [ ] Every target from expansion_targets is included
- [ ] No duplicate targets (each appears exactly once)

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "ranked_targets": [
    {{
      "rank": 1,
      "gene_symbol": "PIK3CA",
      "source": "original",
      "rationale": "[Original] DTI: 7.8 pIC50 (high), KG: 5 paths to active TFs, XPR: rank 2/15 (sim: 0.18). Primary PI3K catalytic subunit with strong binding evidence."
    }},
    {{
      "rank": 2,
      "gene_symbol": "MTOR",
      "source": "expansion",
      "rationale": "[Expansion] DTI: 7.2 pIC50 (high), KG: 3 paths, XPR: no data (essential gene). Downstream effector of PI3K signaling."
    }}
  ],
  "total_targets": {total_expected},
  "evidence_summary": {{
    "original_targets": {original_count},
    "expansion_targets": {expansion_count},
  }}
}}
```"""


def generate_moa_narrative_prompt(
    ranked_targets: List[Dict],
    drug_type: Optional[str] = None,
    cell_id: Optional[str] = None,
    dosage: Optional[str] = None,
    time: Optional[str] = None,
) -> str:
    """Generate prompt for refined MoA narrative (DrugBank-style).
    
    This prompt produces DrugBank-style narratives:
    - No specific evidence score mentions in narrative
    - No cell line or experimental context mentions
    - Pure mechanism description
    - Assertive scientific tone
    """
    targets_str = format_json(ranked_targets)
    
    return f"""You are a drug discovery scientist writing a professional Mechanism of Action (MoA) narrative.

## Ranked Target Proteins
```json
{targets_str}
```

## Task
Based on the ranked target proteins and their rationales, write a DrugBank-style MoA narrative following the required structure.

## Required Narrative Flow (4 Steps)

### 1. Primary Interaction
Identify the drug as a specific class of inhibitor/modulator and name its most critical protein targets.
- Example: "This compound acts as a potent multi-targeted receptor tyrosine kinase (RTK) inhibitor, targeting MAP2K1 and MAP2K2..."

### 2. Polypharmacological Profile
Describe the breadth of its target profile. List the key related receptors/kinases it affects to show its multi-target nature.
- Example: "It demonstrates broad polypharmacological activity against EGFR, BRAF, and related MAPK pathway kinases..."

### 3. Pathway Modulation
Explain the specific signaling axes disrupted by these interactions.
- Example: "By antagonizing these kinases, it effectively blocks the RAS/RAF/MEK/ERK signaling cascade and downstream transcriptional programs..."

### 4. Phenotypic Outcome
Conclude with the final therapeutic/cellular result.
- Example: "This systematic inhibition results in the suppression of tumor cell proliferation, survival signaling, and metastatic progression."

## Additional Guidelines
- **Concise**: 4-6 sentences total, following the 4-step flow
- **No Experimental Context**: Do NOT mention cell lines (e.g., "in A549 cells"), dosage, or exposure time
- **No Evidence Scores**: Do NOT cite specific evidence sources (e.g., "supported by structure", "DTI 7.1 pIC50")
- **Assertive Tone**: Use "acts as", "inhibits", "blocks" rather than speculative language

### Example (DrugBank style with 4-step flow)
"This compound acts as a potent multi-targeted receptor tyrosine kinase inhibitor, primarily targeting PDGFRB and KIT. It demonstrates broad polypharmacological activity against VEGFR2, FLT3, and CSF1R, indicating a wide kinase inhibition spectrum. By antagonizing these receptors, it effectively blocks signaling cascades involved in angiogenesis, tumor cell proliferation, and stromal support. This systematic inhibition results in the suppression of tumor growth, neovascularization, and metastatic progression."

## Output Format
Return ONLY a valid JSON object:
```json
{{
  "moa_narrative": "Your DrugBank-style narrative here (4-6 sentences following the 4-step flow)",
  "target_genes": ["GENE1", "GENE2", "GENE3"],
  "mechanism_type": "inhibitor | activator | modulator | unknown",
  "affected_pathways": ["pathway1", "pathway2"],
  "confidence_level": "high | medium | low"
}}
```
"""



def generate_comprehensive_final_report_prompt(
    ranked_targets: List[Dict],
    moa_narrative: str,
    unsupported_targets: Dict[str, Dict],
    initial_evidence: Dict[str, Any],
    refined_plan: Dict[str, Any],
    experimental_context: Optional[Dict[str, str]] = None,
) -> str:
    """Generate prompt for comprehensive Final Report with evidence and explainability.
    
    This report provides 5 sections:
    1. Executive Summary
    2. Final Ranked Targets
    3. Detailed MoA Explanation (integrating ALL evidence types)
    4. Evidence Convergence & Conflict Analysis
    5. Limitations and Future Work
    """
    # Format targets - just the essential fields
    simplified_targets = []
    for t in ranked_targets:
        simplified_targets.append({
            "rank": t.get("rank"),
            "target": t.get("gene_symbol"),
            "source": t.get("source"),
            "rationale": t.get("rationale", ""),
        })
    targets_str = format_json(simplified_targets)
    
    unsupported_str = format_json(unsupported_targets) if unsupported_targets else "None"
    evidence_str = format_json(initial_evidence)
    plan_str = format_json(refined_plan)
    
    # Experimental context
    exp_ctx = experimental_context or {}
    drug_type = exp_ctx.get("drug_type", "Unknown")
    cell_id = exp_ctx.get("cell_id", "Unknown")
    dosage = exp_ctx.get("dosage", "Unknown")
    time = exp_ctx.get("time", "Unknown")
    
    return f"""You are a senior drug discovery scientist generating a comprehensive MoA analysis report.

## Task
Create a detailed Final Report that explains WHY these targets were selected, integrating ALL types of evidence for explainability.

## Experimental Context
- **Drug Type**: {drug_type}
- **Cell Line**: {cell_id}
- **Dosage**: {dosage}
- **Exposure Time**: {time}

## Input Data

### MoA Narrative (DrugBank-style)
{moa_narrative}

### Final Ranked Targets
{targets_str}

### Initial Evidence (Perception Phase)
This includes expression similarity with known drugs, pathway activity scores, and DEG analysis. Use this to explain the mechanism.
{evidence_str}

### Refined Hypothesis Plan (after In-Silico Verification)
{plan_str}

### Unsupported Targets
{unsupported_str}

## Report Structure (5 Sections)

### 1. Executive Summary
Write 2-3 sentences:
- Main mechanism and target(s)
- Number of targets identified and overall confidence
- Cell line and experimental context relevance

### 2. Final Ranked Targets
Present a **simple table**:
| Rank | Target | Key Evidence | Confidence |
- **Key Evidence**: DTI pIC50, XPR rank, KG paths, and other evidences from initial evidences.
- **Confidence**: high/medium/low

### 3. Detailed MoA Explanation
Explain the mechanism of action in a unified narrative, organized by mechanism class or pathway (not by "primary" vs "secondary"):

- **For each mechanism class**: Describe targets, biological role, and supporting evidence
- **Integrate Initial Evidence**:
  - Which similar drugs support this mechanism? (cite drug name and similarity)
  - How does pathway activity explain this? (cite pathway scores like MAPK: 4.09 or p53: -6.50)
  - How do DEG patterns support this? (cite key up/down genes)
- **Add In-Silico Evidence**: DTI, KG, XPR from verification phase
- **Biological Logic**: Explain from drug binding → signaling effect → transcriptional consequence

### 4. Evidence Convergence & Conflict Analysis
- How do different evidence sources converge?
  - Expression similarity (similar drugs) → specific targets
  - Pathway activity → affected pathways
  - DEG analysis → transcriptional consequences
  - DTI/KG/XPR → binding verification
- Any conflicts between evidence sources? How resolved?

### 5. Limitations and Future Work
- Evidence type limitations (cell-line specific, DTI model coverage, etc.)
- Recommended experimental validation
- Additional targets/pathways to explore

## Formatting Guidelines
- Use markdown formatting (headers, tables, bullet points)
- **Convert all JSON to human-readable format** (tables, lists)
- Cite specific values (e.g., "DTI: 7.1 pIC50", "MAPK pathway: +4.09", "similar to NVP-BEZ235 (sim: 0.26)")
- Write in clear scientific prose
"""
