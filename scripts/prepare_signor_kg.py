#!/usr/bin/env python
"""Prepare SIGNOR raw TSV files for Neo4j import.

This is the script form of the SIGNOR notebook workflow. It
converts a downloaded SIGNOR interaction TSV into Neo4j-friendly node and edge
CSV files.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


EFFECT_MAPPING = {
    "up-regulates": "UPREGULATE",
    "up-regulates activity": "UPREGULATE",
    "up-regulates quantity": "UPREGULATE",
    "up-regulates quantity by stabilization": "UPREGULATE",
    "up-regulates quantity by expression": "UPREGULATE",
    "down-regulates": "DOWNREGULATE",
    "down-regulates activity": "DOWNREGULATE",
    "down-regulates quantity": "DOWNREGULATE",
    "down-regulates quantity by destabilization": "DOWNREGULATE",
    "down-regulates quantity by repression": "DOWNREGULATE",
    "form complex": "FORMCOMPLEX",
    "unknown": "UNKNOWN",
}

NODE_COLUMNS = {
    "ENTITYA": "name",
    "TYPEA": "type",
    "IDA": "id",
    "DATABASEA": "database",
}

TARGET_NODE_COLUMNS = {
    "ENTITYB": "name",
    "TYPEB": "type",
    "IDB": "id",
    "DATABASEB": "database",
}

EDGE_COLUMNS = [
    "IDA",
    "IDB",
    "EFFECT",
    "MECHANISM",
    "TAX_ID",
    "CELL_DATA",
    "TISSUE_DATA",
    "MODULATOR_COMPLEX",
    "TARGET_COMPLEX",
    "MODIFICATIONA",
    "MODASEQ",
    "MODIFICATIONB",
    "MODBSEQ",
    "PMID",
    "DIRECT",
    "NOTES",
    "SENTENCE",
    "SCORE",
    "SIGNOR_ID",
]

EDGE_RENAME = {
    "IDA": ":START_ID",
    "IDB": ":END_ID",
    "EFFECT": "effect",
    "MECHANISM": "mechanism",
    "TAX_ID": "tax_id:int",
    "CELL_DATA": "cell_data:string[]",
    "TISSUE_DATA": "tissue_data:string[]",
    "MODULATOR_COMPLEX": "modulator_complex:string[]",
    "TARGET_COMPLEX": "target_complex:string[]",
    "MODIFICATIONA": "modification_source:string[]",
    "MODASEQ": "modseq_source:string[]",
    "MODIFICATIONB": "modification_target:string[]",
    "MODBSEQ": "modseq_target:string[]",
    "PMID": "pmid:string[]",
    "DIRECT": "direct",
    "NOTES": "notes",
    "SENTENCE": "sentence",
    "SCORE": "score:float",
    "SIGNOR_ID": "signor_id",
}

AGGREGATED_EDGE_COLUMNS = {
    "effect": "effect:string[]",
    "mechanism": "mechanism:string[]",
    "cell_data:string[]": "cell_data:string[]",
    "tissue_data:string[]": "tissue_data:string[]",
    "modulator_complex:string[]": "modulator_complex:string[]",
    "target_complex:string[]": "target_complex:string[]",
    "modification_source:string[]": "modification_source:string[]",
    "modseq_source:string[]": "modseq_source:string[]",
    "modification_target:string[]": "modification_target:string[]",
    "modseq_target:string[]": "modseq_target:string[]",
    "pmid:string[]": "pmid:string[]",
    "notes": "notes:string[]",
    "sentence": "sentence:string[]",
    "signor_id": "signor_id:string[]",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        default="data/signor/raw/all_data_31_07_25.tsv",
        help="Downloaded SIGNOR TSV path.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/signor/processed",
        help="Output directory for nodes.csv and edges.csv.",
    )
    parser.add_argument(
        "--tax-id",
        type=int,
        default=9606,
        help="Taxonomy ID to keep. Use -1 to disable taxonomy filtering.",
    )
    return parser.parse_args()


def join_unique(series: pd.Series) -> str:
    values = [str(value) for value in series.dropna().unique() if str(value) != ""]
    return ";".join(values)


def build_nodes(df: pd.DataFrame) -> pd.DataFrame:
    source_nodes = df[list(NODE_COLUMNS)].rename(columns=NODE_COLUMNS)
    target_nodes = df[list(TARGET_NODE_COLUMNS)].rename(columns=TARGET_NODE_COLUMNS)
    nodes = pd.concat([source_nodes, target_nodes]).drop_duplicates().reset_index(drop=True)
    nodes = nodes.dropna(subset=["id", "name"])
    return nodes.rename(
        columns={
            "id": "identifier:ID",
            "type": ":LABEL",
        }
    )[["name", ":LABEL", "identifier:ID", "database"]]


def build_edges(df: pd.DataFrame, nodes: pd.DataFrame, tax_id: int) -> pd.DataFrame:
    edges = df[EDGE_COLUMNS].rename(columns=EDGE_RENAME)
    if tax_id != -1:
        edges = edges[edges["tax_id:int"] == tax_id].reset_index(drop=True)

    edges[":TYPE"] = edges["effect"].map(EFFECT_MAPPING).fillna("UNKNOWN")
    edges["tax_id:int"] = edges["tax_id:int"].astype(int)
    # Match the notebook behavior. SIGNOR DIRECT values are strings
    # such as YES/NO/UNK; pandas astype(bool) treats non-empty strings as True.
    edges["direct"] = edges["direct"].astype(bool)

    node_ids = set(nodes["identifier:ID"])
    is_in_nodes = edges[":START_ID"].isin(node_ids) & edges[":END_ID"].isin(node_ids)
    edges = edges[is_in_nodes].reset_index(drop=True)

    group_columns = [":START_ID", ":END_ID", "tax_id:int", "direct", "score:float", ":TYPE"]
    aggregated = (
        edges.groupby(group_columns, dropna=False)
        .agg({column: join_unique for column in AGGREGATED_EDGE_COLUMNS})
        .reset_index()
    )
    return aggregated.rename(columns=AGGREGATED_EDGE_COLUMNS)


def main() -> int:
    args = parse_args()
    raw_path = Path(args.raw).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()

    if not raw_path.exists():
        raise FileNotFoundError(f"SIGNOR raw TSV not found: {raw_path}")

    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(raw_path, sep="\t")
    print(f"Loaded {len(df)} SIGNOR rows: {raw_path}")

    df = df.dropna(subset=["SCORE"])
    print(f"Kept {len(df)} rows after dropping missing SCORE")

    nodes = build_nodes(df)
    edges = build_edges(df, nodes, args.tax_id)

    nodes_path = out_dir / "nodes.csv"
    edges_path = out_dir / "edges.csv"
    nodes.to_csv(nodes_path, index=False)
    edges.to_csv(edges_path, index=False)

    print(f"Wrote {len(nodes)} nodes: {nodes_path}")
    print(f"Wrote {len(edges)} edges: {edges_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
