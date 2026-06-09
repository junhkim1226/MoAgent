from __future__ import annotations

import argparse
import ast
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Sequence

import pandas as pd

from moagent.paths import project_root


INVALID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
DEFAULT_K_VALUES = [1, 5, 10, 20, 50]


@dataclass(frozen=True)
class RunSpec:
    scenario: str
    log_dir: Path


def safe_sample_id(sample_id: str) -> str:
    return INVALID_CHARS.sub("_", sample_id)[:80]


def normalize_gene(value: object) -> str:
    return str(value).strip().upper()


def split_gene_list(value: object) -> List[str]:
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        return [normalize_gene(item) for item in value if str(item).strip()]
    if pd.isna(value):
        return []
    text = str(value).strip()
    if text in {"", "[]", "nan", "NaN", "None", "null"}:
        return []
    if text.startswith("[") and text.endswith("]"):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, (list, tuple, set)):
                return [normalize_gene(item) for item in parsed if str(item).strip()]
        except (SyntaxError, ValueError):
            pass
    return [
        normalize_gene(part)
        for part in re.split(r"[|,;\s]+", text)
        if part and part not in {"[]", "nan", "NaN"}
    ]


def deduplicate(values: Iterable[str]) -> List[str]:
    seen = set()
    result = []
    for value in values:
        gene = normalize_gene(value)
        if gene and gene not in seen:
            seen.add(gene)
            result.append(gene)
    return result


def calculate_hit_at_k(
    true_targets: Sequence[str], ranked_targets: Sequence[str], k: int
) -> int:
    top_k = set(ranked_targets[:k])
    return int(any(target in top_k for target in true_targets))


def calculate_recall_at_k(
    true_targets: Sequence[str], ranked_targets: Sequence[str], k: int
) -> float:
    if not true_targets:
        return 0.0
    top_k = set(ranked_targets[:k])
    return sum(target in top_k for target in true_targets) / len(true_targets)


def calculate_mrr(true_targets: Sequence[str], ranked_targets: Sequence[str]) -> float:
    target_set = set(true_targets)
    for idx, gene in enumerate(ranked_targets, start=1):
        if gene in target_set:
            return 1.0 / idx
    return 0.0


def calculate_metrics(
    true_targets: Sequence[str],
    ranked_targets: Sequence[str],
    k_values: Sequence[int],
) -> dict[str, float]:
    true_targets = deduplicate(true_targets)
    ranked_targets = deduplicate(ranked_targets)
    metrics: dict[str, float] = {"mrr": calculate_mrr(true_targets, ranked_targets)}
    for k in k_values:
        metrics[f"hit_at_{k}"] = calculate_hit_at_k(true_targets, ranked_targets, k)
        metrics[f"recall_at_{k}"] = calculate_recall_at_k(true_targets, ranked_targets, k)
    return metrics


def zero_metrics(k_values: Sequence[int]) -> dict[str, float]:
    metrics: dict[str, float] = {"mrr": 0.0}
    for k in k_values:
        metrics[f"hit_at_{k}"] = 0.0
        metrics[f"recall_at_{k}"] = 0.0
    return metrics


def parse_run_spec(value: str, base_dir: Path) -> RunSpec:
    if "=" not in value:
        raise argparse.ArgumentTypeError(
            "--run must be formatted as scenario=log_dir, "
            "e.g. standard=log/reproduce_a549_test/a549"
        )
    scenario, raw_path = value.split("=", 1)
    scenario = scenario.strip()
    if not scenario:
        raise argparse.ArgumentTypeError("Run scenario name cannot be empty")
    path = Path(raw_path).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return RunSpec(scenario=scenario, log_dir=path)


def read_ranked_targets(rank_file: Path) -> List[str]:
    df = pd.read_csv(rank_file)
    if "gene_symbol" not in df.columns:
        raise ValueError(f"Rank file must contain gene_symbol column: {rank_file}")
    return deduplicate(df["gene_symbol"].dropna().tolist())


def read_expression_targets(
    expression_file: Path,
    *,
    top_n: int,
    seed: int,
) -> List[str]:
    df = pd.read_csv(expression_file).head(top_n)
    if "target_genes" not in df.columns:
        raise ValueError(f"Expression file must contain target_genes column: {expression_file}")

    rng = random.Random(seed)
    ranked_targets: List[str] = []
    for raw_value in df["target_genes"].tolist():
        genes = split_gene_list(raw_value)
        rng.shuffle(genes)
        ranked_targets.extend(genes)
    return deduplicate(ranked_targets)


def find_rank_file(sample_dir: Path) -> Path | None:
    for name in ("P5_report_ranked_targets.md", "ranked_targets.csv"):
        path = sample_dir / name
        if path.exists():
            return path
    return None


def make_record(
    *,
    scenario: str,
    method: str,
    cell_line: str,
    row: pd.Series,
    sample_dir: Path,
    status: str,
    true_targets: Sequence[str],
    ranked_targets: Sequence[str],
    k_values: Sequence[int],
    source_file: Path | None,
) -> dict[str, object]:
    metrics = (
        calculate_metrics(true_targets, ranked_targets, k_values)
        if status == "ok"
        else zero_metrics(k_values)
    )
    return {
        "scenario": scenario,
        "method": method,
        "cell_line": cell_line,
        "drug_name": row.get("perturbagen_name", ""),
        "sample_id": row["sample_id"],
        "sample_dir": str(sample_dir),
        "source_file": str(source_file) if source_file else "",
        "status": status,
        "true_targets": "|".join(deduplicate(true_targets)),
        "predicted_targets": "|".join(deduplicate(ranked_targets)),
        **metrics,
    }


def evaluate_run(
    *,
    run: RunSpec,
    split_df: pd.DataFrame,
    cell_line: str,
    k_values: Sequence[int],
    include_expression: bool,
    expression_top_n: int,
    expression_seed: int,
) -> List[dict[str, object]]:
    records: List[dict[str, object]] = []

    for _, row in split_df.iterrows():
        sample_id = str(row["sample_id"])
        sample_dir = run.log_dir / safe_sample_id(sample_id)
        true_targets = split_gene_list(row.get("target_genes"))

        if include_expression:
            expression_file = sample_dir / "P1_perception_expression_similarity.csv"
            if expression_file.exists():
                try:
                    expression_targets = read_expression_targets(
                        expression_file,
                        top_n=expression_top_n,
                        seed=expression_seed,
                    )
                    expression_status = "ok"
                except Exception:
                    expression_targets = []
                    expression_status = "parse_error"
            else:
                expression_targets = []
                expression_status = "missing_expression"
            records.append(
                make_record(
                    scenario=run.scenario,
                    method="expression",
                    cell_line=cell_line,
                    row=row,
                    sample_dir=sample_dir,
                    status=expression_status,
                    true_targets=true_targets,
                    ranked_targets=expression_targets,
                    k_values=k_values,
                    source_file=expression_file if expression_file.exists() else None,
                )
            )

        failure_file = sample_dir / "P5_report_failure_report.md"
        rank_file = find_rank_file(sample_dir)
        if failure_file.exists():
            status = "failure_report"
            ranked_targets = []
            source_file = failure_file
        elif rank_file is None:
            status = "missing_rank_file"
            ranked_targets = []
            source_file = None
        else:
            try:
                ranked_targets = read_ranked_targets(rank_file)
                status = "ok"
                source_file = rank_file
            except Exception:
                status = "parse_error"
                ranked_targets = []
                source_file = rank_file

        records.append(
            make_record(
                scenario=run.scenario,
                method="MoAgent",
                cell_line=cell_line,
                row=row,
                sample_dir=sample_dir,
                status=status,
                true_targets=true_targets,
                ranked_targets=ranked_targets,
                k_values=k_values,
                source_file=source_file,
            )
        )

    return records


def build_long_metrics(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        column
        for column in per_sample_df.columns
        if column == "mrr" or re.match(r"(hit|recall)_at_\d+$", column)
    ]
    id_cols = [
        "scenario",
        "method",
        "cell_line",
        "drug_name",
        "sample_id",
        "status",
    ]
    long_df = per_sample_df.melt(
        id_vars=id_cols,
        value_vars=metric_cols,
        var_name="metric",
        value_name="score",
    )
    extracted = long_df["metric"].str.extract(r"(?P<metric_type>hit|recall)_at_(?P<k>\d+)")
    long_df["metric_type"] = extracted["metric_type"].fillna(long_df["metric"])
    long_df["k"] = pd.to_numeric(extracted["k"], errors="coerce").astype("Int64")
    long_df["metric_type"] = long_df["metric_type"].replace(
        {"hit": "Hit Rate", "recall": "Recall", "mrr": "MRR"}
    )
    return long_df


def build_summary(per_sample_df: pd.DataFrame) -> pd.DataFrame:
    metric_cols = [
        column
        for column in per_sample_df.columns
        if column == "mrr" or re.match(r"(hit|recall)_at_\d+$", column)
    ]
    grouped = per_sample_df.groupby(["scenario", "method"], dropna=False)
    summary = grouped[metric_cols].mean().reset_index()
    counts = grouped["status"].agg(
        n_samples="count",
        n_ok=lambda values: int((values == "ok").sum()),
        n_missing=lambda values: int((values.astype(str).str.startswith("missing")).sum()),
        n_failed=lambda values: int((values == "failure_report").sum()),
        n_parse_error=lambda values: int((values == "parse_error").sum()),
    )
    return summary.merge(counts.reset_index(), on=["scenario", "method"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Evaluate MoAgent reproduction logs against split-file target genes."
    )
    parser.add_argument("--base-dir", default=None, help="Repository/data base directory.")
    parser.add_argument("--cell", default="A549", help="Cell line to evaluate.")
    parser.add_argument(
        "--split",
        default=None,
        help="Split TSV path. Defaults to data/split/{CELL}_test.tsv.",
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help=(
            "Scenario and log directory in scenario=path form. Can be repeated, "
            "e.g. --run standard=log/reproduce_a549_test/a549 "
            "--run target_blind=log/reproduce_a549_test_target_blind/a549."
        ),
    )
    parser.add_argument("--out-dir", default="results/evaluation")
    parser.add_argument("--k", type=int, nargs="+", default=DEFAULT_K_VALUES)
    parser.add_argument("--limit", type=int, help="Evaluate only the first N split rows.")
    parser.add_argument(
        "--expression-top-n",
        type=int,
        default=20,
        help="Number of expression-similarity rows to use for the expression baseline.",
    )
    parser.add_argument("--expression-seed", type=int, default=42)
    parser.add_argument(
        "--no-expression",
        action="store_true",
        help="Do not evaluate expression-similarity baseline files.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    base_dir = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    cell_line = args.cell.upper()
    split_path = (
        Path(args.split).expanduser()
        if args.split
        else base_dir / "data" / "split" / f"{cell_line}_test.tsv"
    )
    if not split_path.is_absolute():
        split_path = base_dir / split_path
    out_dir = Path(args.out_dir).expanduser()
    if not out_dir.is_absolute():
        out_dir = base_dir / out_dir

    if not split_path.exists():
        raise FileNotFoundError(f"Split TSV not found: {split_path}")

    if any(k < 1 for k in args.k):
        raise ValueError("--k values must be positive integers")
    if args.limit is not None and args.limit < 1:
        raise ValueError("--limit must be a positive integer")

    run_specs = [parse_run_spec(value, base_dir) for value in args.run]
    if not run_specs:
        default_log_dir = (
            base_dir / "log" / f"reproduce_{cell_line.lower()}_test" / cell_line.lower()
        )
        run_specs = [RunSpec(scenario="standard", log_dir=default_log_dir)]

    split_df = pd.read_csv(split_path, sep="\t")
    if "sample_id" not in split_df.columns:
        raise ValueError(f"Split TSV must contain sample_id column: {split_path}")
    if "target_genes" not in split_df.columns:
        raise ValueError(f"Split TSV must contain target_genes column: {split_path}")
    if args.limit is not None:
        split_df = split_df.head(args.limit)

    records: List[dict[str, object]] = []
    for run in run_specs:
        records.extend(
            evaluate_run(
                run=run,
                split_df=split_df,
                cell_line=cell_line,
                k_values=args.k,
                include_expression=not args.no_expression,
                expression_top_n=args.expression_top_n,
                expression_seed=args.expression_seed,
            )
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    per_sample_df = pd.DataFrame(records)
    summary_df = build_summary(per_sample_df)
    long_df = build_long_metrics(per_sample_df)

    per_sample_path = out_dir / f"{cell_line.lower()}_per_sample_metrics.csv"
    summary_path = out_dir / f"{cell_line.lower()}_summary_metrics.csv"
    long_path = out_dir / f"{cell_line.lower()}_long_metrics.csv"
    per_sample_df.to_csv(per_sample_path, index=False)
    summary_df.to_csv(summary_path, index=False)
    long_df.to_csv(long_path, index=False)

    print(f"Split: {split_path}")
    for run in run_specs:
        print(f"Run: {run.scenario} -> {run.log_dir}")
    print(f"Wrote per-sample metrics: {per_sample_path}")
    print(f"Wrote summary metrics: {summary_path}")
    print(f"Wrote long metrics: {long_path}")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
