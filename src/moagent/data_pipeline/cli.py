from __future__ import annotations

import argparse

from .pipeline import prepare_dataset, print_manifest, validate_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="MoAgent reproducible data pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "--config",
            default="configs/data/lincs_level4.yaml",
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
