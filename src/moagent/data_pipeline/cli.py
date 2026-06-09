from __future__ import annotations

import argparse

from .pipeline import prepare_dataset, print_manifest, validate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MoAgent reproducible data pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--config",
            default="configs/data/lincs_runtime.yaml",
            help="Data pipeline config path",
        )
        subparser.add_argument(
            "--base_dir",
            default=None,
            help="Project/data root. Defaults to MOAGENT_BASE_DIR or the current checkout.",
        )
        subparser.add_argument(
            "--cell",
            action="append",
            help="Cell line to process. Can be repeated. Defaults to config cell_lines.",
        )
        subparser.add_argument(
            "--search-pool",
            choices=["filtered", "all", "full", "benchmark"],
            help=(
                "Search pool mode. filtered/all do not require split files; "
                "benchmark uses data/split train/test files."
            ),
        )
        subparser.add_argument(
            "--pert-time",
            dest="pert_times",
            action="append",
            help=(
                "Perturbation time value(s) for filtered search pools. "
                "Repeat or pass comma/space-separated values."
            ),
        )
        subparser.add_argument(
            "--pert-dose",
            dest="pert_dose",
            action="append",
            help=(
                "Perturbation dose value(s) for filtered search pools. "
                "Repeat or pass comma/space-separated values."
            ),
        )
        subparser.add_argument(
            "--pert-time-unit",
            dest="pert_time_units",
            action="append",
            help="Perturbation time unit(s), for example h.",
        )
        subparser.add_argument(
            "--pert-dose-unit",
            dest="pert_dose_units",
            action="append",
            help="Perturbation dose unit(s), for example uM.",
        )
        failure_group = subparser.add_mutually_exclusive_group()
        failure_group.add_argument(
            "--require-no-failure",
            action="store_true",
            help="Keep only rows with empty failure_mode.",
        )
        failure_group.add_argument(
            "--allow-failures",
            action="store_true",
            help="Allow rows with non-empty failure_mode.",
        )

    prepare = subparsers.add_parser("prepare", help="Build processed metadata files")
    add_common(prepare)
    prepare.add_argument(
        "--no-runtime-copy",
        action="store_true",
        help="Do not copy outputs to data/clue.io/processed for runtime defaults.",
    )
    prepare.add_argument("--dry-run", action="store_true", help="Print resolved paths without processing")
    prepare.set_defaults(func=prepare_dataset)

    validate = subparsers.add_parser("validate", help="Check expected input and output files")
    add_common(validate)
    validate.set_defaults(func=validate_dataset)

    manifest = subparsers.add_parser("manifest", help="Print the generated manifest")
    add_common(manifest)
    manifest.set_defaults(func=print_manifest)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    result = args.func(args)
    return result if isinstance(result, int) else 0


if __name__ == "__main__":
    raise SystemExit(main())
