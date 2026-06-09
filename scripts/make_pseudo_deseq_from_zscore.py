#!/usr/bin/env python3
"""Create a DESeq2-like table from a signed z-score expression signature.

This is a compatibility helper for MoAgent external-query workflows. The output
is not a true RNA-seq DESeq2 result; it stores the z-score as both `stat` and a
pseudo `log2FoldChange`, then derives scaled two-sided normal p-values and
BH-adjusted p-values from the z-score.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd


def bh_adjust(pvalues: pd.Series) -> pd.Series:
    """Benjamini-Hochberg adjusted p-values."""
    p = pd.to_numeric(pvalues, errors="coerce")
    adjusted = pd.Series(np.nan, index=p.index, dtype=float)
    valid = p.dropna()
    if valid.empty:
        return adjusted

    ordered = valid.sort_values()
    n = len(ordered)
    ranks = np.arange(1, n + 1, dtype=float)
    raw = ordered.to_numpy(dtype=float) * n / ranks
    monotonic = np.minimum.accumulate(raw[::-1])[::-1]
    adjusted.loc[ordered.index] = np.clip(monotonic, 0.0, 1.0)
    return adjusted


def infer_column(df: pd.DataFrame, explicit: str | None, candidates: list[str]) -> str:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Column not found: {explicit}")
        return explicit

    lower_to_original = {str(col).strip().lower(): col for col in df.columns}
    for candidate in candidates:
        if candidate in df.columns:
            return candidate
        normalized = candidate.lower()
        if normalized in lower_to_original:
            return lower_to_original[normalized]
    raise ValueError(f"Could not infer column. Tried: {', '.join(candidates)}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Convert gene_symbol,z_score signatures to pseudo-DESeq tables."
    )
    parser.add_argument("input", type=Path, help="Input z-score CSV/TSV.")
    parser.add_argument("output", type=Path, help="Output pseudo-DESeq CSV.")
    parser.add_argument("--gene-column", default=None)
    parser.add_argument("--z-column", default=None)
    parser.add_argument(
        "--lfc-scale",
        type=float,
        default=1.0,
        help="Divide z-scores by this value to create pseudo log2FoldChange.",
    )
    parser.add_argument(
        "--pvalue-z-scale",
        type=float,
        default=4.0,
        help=(
            "Multiply abs(z_score) by this value before deriving pseudo p-values. "
            "Larger values make pseudo p-values smaller."
        ),
    )
    args = parser.parse_args()

    if args.lfc_scale == 0:
        raise ValueError("--lfc-scale must be non-zero")
    if args.pvalue_z_scale <= 0:
        raise ValueError("--pvalue-z-scale must be positive")

    df = pd.read_csv(args.input, sep=None, engine="python")
    df.columns = [str(col).strip() for col in df.columns]

    gene_col = infer_column(
        df,
        args.gene_column,
        ["gene_symbol", "gene", "symbol", "gene_id", "Name"],
    )
    z_col = infer_column(
        df,
        args.z_column,
        ["z_score", "zscore", "z", "score", "value", "stat"],
    )

    z = pd.to_numeric(df[z_col], errors="coerce")
    genes = df[gene_col].astype(str).str.strip()
    result = pd.DataFrame({
        "gene": genes,
        "baseMean": np.nan,
        "log2FoldChange": z / args.lfc_scale,
        "lfcSE": 1.0 / abs(args.lfc_scale),
        "stat": z,
    })
    min_positive = np.nextafter(0.0, 1.0)
    result["pvalue"] = z.abs().apply(
        lambda value: max(
            math.erfc((value * args.pvalue_z_scale) / math.sqrt(2.0)),
            min_positive,
        )
        if pd.notna(value)
        else np.nan
    )
    result["padj"] = bh_adjust(result["pvalue"])
    result = result[(result["gene"] != "") & result["stat"].notna()].copy()

    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(f"Wrote {len(result)} pseudo-DESeq rows to {args.output}")


if __name__ == "__main__":
    main()
