#!/usr/bin/env python
"""Generate reproducible MoAgent run scripts from split TSV files."""

from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
from pathlib import Path
from typing import Iterable, List, Sequence


DEFAULT_DRUG_TYPE = "Protein Kinase Inhibitor"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cell", default="A549", help="Cell line to run.")
    parser.add_argument(
        "--split",
        choices=("train", "test"),
        default="test",
        help="Split file suffix to read when --split-file is not supplied.",
    )
    parser.add_argument(
        "--split-file",
        help="Explicit split TSV path. Defaults to data/split/{CELL}_{split}.tsv.",
    )
    parser.add_argument(
        "--out-dir",
        default="jobscript",
        help="Directory where generated shell scripts are written.",
    )
    parser.add_argument(
        "--prefix",
        help="Output script prefix. Defaults to {cell_lower}_{split}_reproduce.",
    )
    parser.add_argument(
        "--chunks",
        type=int,
        default=3,
        help="Number of shell scripts to generate.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="Optional maximum number of split rows to include.",
    )
    parser.add_argument(
        "--run-mode",
        choices=("precompute", "full"),
        default="full",
        help="MoAgent RUN_MODE passed to scripts/run_moagent.sh.",
    )
    parser.add_argument("--llm-provider", default="openai")
    parser.add_argument("--model", default="gpt-4.1")
    parser.add_argument("--temperature", default="0.0")
    parser.add_argument("--drug-type", default=DEFAULT_DRUG_TYPE)
    parser.add_argument(
        "--max-replans",
        type=int,
        default=3,
        help="Maximum hypothesis replan iterations.",
    )
    parser.add_argument(
        "--max-expansion-iterations",
        type=int,
        default=2,
        help="Maximum target expansion iterations.",
    )
    parser.add_argument(
        "--refinement",
        choices=("none", "reflection"),
        default="reflection",
        help="Hypothesis refinement strategy.",
    )
    bindingdb_group = parser.add_mutually_exclusive_group()
    bindingdb_group.add_argument(
        "--use-bindingdb-oracle",
        dest="use_bindingdb_oracle",
        action="store_true",
        default=True,
        help="Use BindingDB oracle evidence. This matches the original full inference scripts.",
    )
    bindingdb_group.add_argument(
        "--no-bindingdb-oracle",
        dest="use_bindingdb_oracle",
        action="store_false",
        help="Use the configured external DTI model instead of the BindingDB oracle.",
    )
    parser.add_argument(
        "--log-name",
        help="Log namespace under log/. Defaults to reproduce_{cell_lower}_{split}.",
    )
    parser.add_argument(
        "--gctx-dir",
        default="data/clue.io",
        help="GCTX directory passed to MoAgent.",
    )
    parser.add_argument(
        "--exclude-target-genes",
        action="store_true",
        help=(
            "Target-blind setting: set EXCLUDE_GENES from the split file "
            "target_genes column."
        ),
    )
    parser.add_argument(
        "--scheduler",
        choices=("local", "slurm"),
        default="local",
        help="Generate plain bash scripts or Slurm sbatch scripts.",
    )
    parser.add_argument("--partition", help="Slurm partition.")
    parser.add_argument("--nodelist", help="Optional Slurm nodelist.")
    parser.add_argument("--time", default="1000:00:00", help="Slurm wall time.")
    parser.add_argument("--cpus-per-task", type=int, default=1)
    kg_group = parser.add_mutually_exclusive_group()
    kg_group.add_argument(
        "--enable-kg",
        dest="kg_enabled",
        action="store_true",
        default=True,
        help="Enable Neo4j KG evidence. This is the default.",
    )
    kg_group.add_argument(
        "--disable-kg",
        dest="kg_enabled",
        action="store_false",
        help="Disable Neo4j KG evidence.",
    )
    dti_group = parser.add_mutually_exclusive_group()
    dti_group.add_argument(
        "--enable-dti",
        dest="dti_enabled",
        action="store_true",
        default=True,
        help="Enable external DTI evidence. This is the default.",
    )
    dti_group.add_argument(
        "--disable-dti",
        dest="dti_enabled",
        action="store_false",
        help="Disable external DTI evidence.",
    )
    parser.add_argument(
        "--enable-structure",
        action="store_true",
        help="Enable structural similarity evidence. Disabled by default.",
    )
    parser.add_argument("--disable-expansion", action="store_true")
    parser.add_argument("--disable-expression", action="store_true")
    parser.add_argument("--disable-pathway", action="store_true")
    parser.add_argument("--disable-tf", action="store_true")
    parser.add_argument("--disable-xpr", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned scripts without writing files.",
    )
    return parser.parse_args()


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def shell_quote(value: str | int) -> str:
    return shlex.quote(str(value))


def shell_env(assignments: Sequence[tuple[str, str | int]]) -> str:
    return " ".join(f"{name}={shell_quote(value)}" for name, value in assignments)


def split_target_genes(value: str | None) -> List[str]:
    if value is None:
        return []
    cleaned = value.strip()
    if cleaned in {"", "[]", "nan", "NaN", "None", "null"}:
        return []
    parts = re.split(r"[|,;\s]+", cleaned)
    return [part for part in parts if part and part not in {"[]", "nan"}]


def read_split(path: Path, limit: int | None = None) -> List[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    with path.open(newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        if not reader.fieldnames or "sample_id" not in reader.fieldnames:
            raise ValueError(f"Split file must contain a sample_id column: {path}")
        rows = [row for row in reader]
    if limit is not None:
        rows = rows[:limit]
    return rows


def chunk_rows(rows: Sequence[dict[str, str]], chunks: int) -> List[List[dict[str, str]]]:
    if chunks < 1:
        raise ValueError("--chunks must be >= 1")
    result: List[List[dict[str, str]]] = [[] for _ in range(chunks)]
    for idx, row in enumerate(rows):
        result[idx % chunks].append(row)
    return result


def script_preamble(args: argparse.Namespace, script_name: str) -> List[str]:
    lines = ["#!/usr/bin/env bash"]
    if args.scheduler == "slurm":
        lines.extend(
            [
                f"#SBATCH -J {script_name}",
                "#SBATCH --nodes=1",
                f"#SBATCH --cpus-per-task={args.cpus_per_task}",
                f"#SBATCH -o slurm_log/{script_name}.out",
                f"#SBATCH -e slurm_log/{script_name}.err",
                f"#SBATCH --time={args.time}",
            ]
        )
        if args.partition:
            lines.append(f"#SBATCH -p {args.partition}")
        if args.nodelist:
            lines.append(f"#SBATCH --nodelist={args.nodelist}")
    lines.extend(
        [
            "set -euo pipefail",
            "",
            'SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"',
            'if [[ -z "${MOAGENT_REPO_ROOT:-}" ]]; then',
            '  if [[ -f "${SCRIPT_DIR}/../scripts/run_moagent.sh" ]]; then',
            '    MOAGENT_REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"',
            "  else",
            '    MOAGENT_REPO_ROOT="$(pwd)"',
            "  fi",
            "fi",
            'cd "${MOAGENT_REPO_ROOT}"',
            "",
            'if [[ ! -x "${MOAGENT_REPO_ROOT}/scripts/run_moagent.sh" ]]; then',
            '  echo "Cannot find scripts/run_moagent.sh under ${MOAGENT_REPO_ROOT}" >&2',
            "  exit 1",
            "fi",
            "",
        ]
    )
    return lines


def sample_command(
    *,
    args: argparse.Namespace,
    row: dict[str, str],
    cell: str,
    log_dir: str,
) -> str:
    cell_lower = cell.lower()
    exclude_genes = ""
    if args.exclude_target_genes:
        exclude_genes = " ".join(split_target_genes(row.get("target_genes")))

    assignments: List[tuple[str, str | int]] = [
        ("SAMPLE_ID", row["sample_id"]),
        ("CELL_ID", cell),
        ("RUN_MODE", args.run_mode),
        ("LLM_PROVIDER", args.llm_provider),
        ("MODEL", args.model),
        ("TEMPERATURE", args.temperature),
        ("DRUG_TYPE", args.drug_type),
        ("MAX_REPLANS", args.max_replans),
        ("MAX_EXPANSION_ITERATIONS", args.max_expansion_iterations),
        ("REFINEMENT", args.refinement),
        ("USE_BINDINGDB_ORACLE", "1" if args.use_bindingdb_oracle else "0"),
        ("SEARCH_POOL", "benchmark"),
        ("GCTX_DIR", args.gctx_dir),
        ("TRAIN_SAMPLE_ID_PATH", f"data/clue.io/processed/{cell_lower}_train_sample_id.txt"),
        ("TEST_SAMPLE_ID_PATH", f"data/clue.io/processed/{cell_lower}_test_sample_id.txt"),
        ("LOG_DIR", log_dir),
        ("LOGGING", "1"),
        ("EXCLUDE_GENES", exclude_genes),
        ("NO_STRUCTURE", "0" if args.enable_structure else "1"),
        ("NO_EXPANSION", "1" if args.disable_expansion else "0"),
        ("NO_KG", "0" if args.kg_enabled else "1"),
        ("NO_DTI", "0" if args.dti_enabled else "1"),
        ("NO_EXPRESSION", "1" if args.disable_expression else "0"),
        ("NO_PATHWAY", "1" if args.disable_pathway else "0"),
        ("NO_TF", "1" if args.disable_tf else "0"),
        ("NO_XPR", "1" if args.disable_xpr else "0"),
    ]
    return f'{shell_env(assignments)} "${{MOAGENT_REPO_ROOT}}/scripts/run_moagent.sh"'


def clean_comment(value: str | None) -> str:
    if not value:
        return "sample"
    return value.replace("\n", " ").replace("\r", " ").strip() or "sample"


def render_script(
    *,
    args: argparse.Namespace,
    script_name: str,
    rows: Sequence[dict[str, str]],
    cell: str,
    log_name: str,
) -> str:
    cell_lower = cell.lower()
    lines = script_preamble(args, script_name)
    lines.append(f'echo "Running {len(rows)} MoAgent samples for {cell}."')
    lines.append("")
    for row in rows:
        sample_id = row["sample_id"]
        perturbagen = clean_comment(row.get("perturbagen_name"))
        log_dir = f"log/{log_name}/{cell_lower}"
        lines.append(f"# {perturbagen}: {sample_id}")
        lines.append(
            sample_command(args=args, row=row, cell=cell, log_dir=log_dir)
        )
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def write_scripts(
    *,
    args: argparse.Namespace,
    rows_by_chunk: Sequence[Sequence[dict[str, str]]],
    out_dir: Path,
    prefix: str,
    log_name: str,
) -> List[Path]:
    written = []
    if args.scheduler == "slurm" and not args.dry_run:
        (repo_root() / "slurm_log").mkdir(exist_ok=True)
    if not args.dry_run:
        out_dir.mkdir(parents=True, exist_ok=True)

    for idx, rows in enumerate(rows_by_chunk):
        script_name = f"{prefix}_{idx}"
        script_path = out_dir / f"{script_name}.sh"
        content = render_script(
            args=args,
            script_name=script_name,
            rows=rows,
            cell=args.cell,
            log_name=log_name,
        )
        if args.dry_run:
            print(f"Would write {script_path} with {len(rows)} samples")
            continue
        script_path.write_text(content)
        os.chmod(script_path, 0o755)
        written.append(script_path)
    return written


def main() -> int:
    args = parse_args()
    root = repo_root()
    cell = args.cell.upper()
    cell_lower = cell.lower()
    split_file = (
        Path(args.split_file)
        if args.split_file
        else root / "data" / "split" / f"{cell}_{args.split}.tsv"
    )
    if not split_file.is_absolute():
        split_file = root / split_file

    prefix = args.prefix or f"{cell_lower}_{args.split}_reproduce"
    log_name = args.log_name or f"reproduce_{cell_lower}_{args.split}"
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = root / out_dir

    rows = read_split(split_file, args.limit)
    rows_by_chunk = chunk_rows(rows, args.chunks)
    written = write_scripts(
        args=args,
        rows_by_chunk=rows_by_chunk,
        out_dir=out_dir,
        prefix=prefix,
        log_name=log_name,
    )

    print(f"Split file: {split_file}")
    print(f"Rows: {len(rows)}")
    print(f"Chunks: {args.chunks}")
    if args.dry_run:
        return 0

    print("Generated scripts:")
    for path in written:
        rel = path.relative_to(root) if path.is_relative_to(root) else path
        print(f"  {rel}")
    if args.scheduler == "slurm":
        print("Submit from the repository root with:")
        print(f"  sbatch {out_dir.relative_to(root) if out_dir.is_relative_to(root) else out_dir}/{prefix}_0.sh")
    else:
        print("Run from the repository root with:")
        print(f"  bash {out_dir.relative_to(root) if out_dir.is_relative_to(root) else out_dir}/{prefix}_0.sh")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
