from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import shutil
import subprocess
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import pandas as pd

from moagent.data_processing import (
    CP_OUTPUT_COLUMNS,
    XPR_OUTPUT_COLUMNS,
    canonicalize_smiles,
    filter_instinfo_for_cp,
    filter_instinfo_for_sh,
    filter_instinfo_for_xpr,
    load_instance_info,
)
from moagent.paths import project_root


DEFAULT_GCTX_FILES = [
    "level4_beta_trt_cp_n1805898x12328.gctx",
    "level4_beta_trt_xpr_n420583x12328.gctx",
    "level4_beta_trt_sh_n453175x12328.gctx",
]


@dataclass(frozen=True)
class PreparedCell:
    cell: str
    stats: Dict[str, Any]
    outputs: Dict[str, str]


def load_config(path: str | Path) -> Dict[str, Any]:
    path = Path(path)
    with path.open("r") as f:
        if path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as exc:
                raise RuntimeError("PyYAML is required to read YAML configs") from exc
            data = yaml.safe_load(f)
        else:
            data = json.load(f)
    if not isinstance(data, dict):
        raise ValueError(f"Config must be a mapping: {path}")
    return data


def resolve_path(base_dir: Path, path_value: str | Path) -> Path:
    path = Path(path_value).expanduser()
    if path.is_absolute():
        return path
    return base_dir / path


def sha256_file(path: str | Path) -> str:
    hasher = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def config_hash(config: Dict[str, Any]) -> str:
    payload = json.dumps(config, sort_keys=True, ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def git_commit(base_dir: Path) -> Optional[str]:
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=base_dir,
            check=True,
            capture_output=True,
            text=True,
            timeout=5,
        )
        return result.stdout.strip()
    except Exception:
        return None


def _coerce_scalar(value: str) -> Any:
    stripped = value.strip()
    if not stripped:
        return stripped
    try:
        numeric = float(stripped)
    except ValueError:
        return stripped
    if numeric.is_integer():
        return int(numeric)
    return numeric


def _coerce_optional_list(value: Any) -> Optional[List[Any]]:
    if value is None or value == "":
        return None
    if isinstance(value, str) and value.strip().lower() in {"none", "null", "all"}:
        return None
    if isinstance(value, list):
        values: List[Any] = []
        for item in value:
            parsed = _coerce_optional_list(item)
            if parsed is not None:
                values.extend(parsed)
        return values or None
    if isinstance(value, tuple):
        return _coerce_optional_list(list(value))
    if isinstance(value, str):
        parts = [part for part in re.split(r"[,\s]+", value.strip()) if part]
        return [_coerce_scalar(part) for part in parts] or None
    return [value]


def _normalize_search_pool_mode(value: Any) -> str:
    mode = str(value or "filtered").strip().lower()
    aliases = {
        "full": "all",
        "runtime": "filtered",
        "split": "benchmark",
        "reproduce": "benchmark",
        "reproduction": "benchmark",
    }
    mode = aliases.get(mode, mode)
    if mode not in {"filtered", "all", "benchmark"}:
        raise ValueError(
            "search_pool.mode must be one of: filtered, all, benchmark "
            f"(got: {value})"
        )
    return mode


def _apply_cli_overrides(config: Dict[str, Any], args: argparse.Namespace) -> Dict[str, Any]:
    config = copy.deepcopy(config)
    search_pool = config.setdefault("search_pool", {})
    filters = config.setdefault("filters", {})

    if getattr(args, "search_pool", None):
        search_pool["mode"] = _normalize_search_pool_mode(args.search_pool)
    elif "mode" in search_pool:
        search_pool["mode"] = _normalize_search_pool_mode(search_pool.get("mode"))
    elif config.get("splits"):
        search_pool["mode"] = "benchmark"
    else:
        search_pool["mode"] = "filtered"

    if getattr(args, "pert_times", None) is not None:
        filters["pert_times"] = _coerce_optional_list(args.pert_times)
    if getattr(args, "pert_dose", None) is not None:
        filters["pert_dose"] = _coerce_optional_list(args.pert_dose)
    if getattr(args, "pert_time_units", None) is not None:
        filters["pert_time_units"] = _coerce_optional_list(args.pert_time_units)
    if getattr(args, "pert_dose_units", None) is not None:
        filters["pert_dose_units"] = _coerce_optional_list(args.pert_dose_units)
    if getattr(args, "allow_failures", False):
        filters["require_no_failure"] = False
    if getattr(args, "require_no_failure", False):
        filters["require_no_failure"] = True

    if search_pool.get("mode") in {"all", "benchmark"}:
        filters["pert_times"] = None
        filters["pert_time_units"] = None
        filters["pert_dose"] = None
        filters["pert_dose_units"] = None
    else:
        if filters.get("pert_times") is not None and filters.get("pert_time_units") is None:
            filters["pert_time_units"] = ["h"]
        if filters.get("pert_dose") is not None and filters.get("pert_dose_units") is None:
            filters["pert_dose_units"] = ["uM"]

    return config


def _read_split_sample_ids(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Split file not found: {path}")
    df = pd.read_csv(path, sep="\t")
    if "sample_id" not in df.columns:
        raise ValueError(f"Split file must contain a sample_id column: {path}")
    sample_ids = df["sample_id"].dropna().astype(str).tolist()
    if len(sample_ids) != len(set(sample_ids)):
        duplicated = df["sample_id"][df["sample_id"].duplicated()].head(5).tolist()
        raise ValueError(f"Duplicate sample_id values in {path}: {duplicated}")
    return sample_ids


def _missing_smiles_mask(series: pd.Series) -> pd.Series:
    text = series.astype("string").str.strip()
    return (
        series.isna()
        | text.isna()
        | text.eq("")
        | text.str.lower().isin({"nan", "none", "null"})
    ).fillna(True)


def _canonicalize_smiles_quiet(value: Any) -> Optional[str]:
    if pd.isna(value):
        return None
    value = str(value).strip()
    if not value or value.lower() in {"nan", "none", "null"}:
        return None
    rd_base = None
    try:
        from rdkit import rdBase

        rd_base = rdBase
        rd_base.DisableLog("rdApp.error")
    except Exception:
        rd_base = None
    try:
        return canonicalize_smiles(value)
    finally:
        if rd_base is not None:
            rd_base.EnableLog("rdApp.error")


def _repair_missing_canonical_smiles(compound_df: pd.DataFrame, raw_file: Path) -> int:
    if "canonical_smiles" not in compound_df.columns or not raw_file.exists():
        return 0

    missing_mask = _missing_smiles_mask(compound_df["canonical_smiles"])
    if not bool(missing_mask.any()):
        return 0

    raw_df = pd.read_csv(raw_file, sep="\t", low_memory=False)
    if "canonical_smiles" not in raw_df.columns:
        return 0

    repaired = pd.Series(index=compound_df.index, dtype=object)
    same_rows = (
        len(raw_df) == len(compound_df)
        and "pert_id" in raw_df.columns
        and "pert_id" in compound_df.columns
        and raw_df["pert_id"].astype("string").reset_index(drop=True).equals(
            compound_df["pert_id"].astype("string").reset_index(drop=True)
        )
    )

    if same_rows:
        candidate_index = compound_df.index[missing_mask]
        repaired.loc[candidate_index] = raw_df.loc[
            candidate_index, "canonical_smiles"
        ].apply(_canonicalize_smiles_quiet)
    elif "pert_id" in raw_df.columns and "pert_id" in compound_df.columns:
        raw_smiles_by_pert_id: Dict[str, str] = {}
        for pert_id, smiles in raw_df[["pert_id", "canonical_smiles"]].itertuples(
            index=False
        ):
            if pd.isna(pert_id):
                continue
            pert_id = str(pert_id)
            if pert_id in raw_smiles_by_pert_id:
                continue
            canonical = _canonicalize_smiles_quiet(smiles)
            if canonical:
                raw_smiles_by_pert_id[pert_id] = canonical
        repaired.loc[missing_mask] = compound_df.loc[
            missing_mask, "pert_id"
        ].astype(str).map(raw_smiles_by_pert_id)

    fill_mask = repaired.notna() & ~_missing_smiles_mask(repaired)
    fill_index = fill_mask[fill_mask].index
    if len(fill_index) == 0:
        return 0
    compound_df.loc[fill_index, "canonical_smiles"] = repaired.loc[fill_index]
    return len(fill_index)


def _load_compound_info(raw_clue_dir: Path, processed_dir: Path) -> pd.DataFrame:
    canonical_file = raw_clue_dir / "compoundinfo_beta_canonical.txt"
    raw_file = raw_clue_dir / "compoundinfo_beta.txt"
    if canonical_file.exists():
        compound_df = pd.read_csv(canonical_file, sep="\t", low_memory=False)
        repaired = _repair_missing_canonical_smiles(compound_df, raw_file)
        if repaired:
            print(
                "  Repaired "
                f"{repaired} missing canonical SMILES entries from {raw_file.name}"
            )
    else:
        if not raw_file.exists():
            raise FileNotFoundError(f"Missing compound info file: {raw_file}")
        compound_df = pd.read_csv(raw_file, sep="\t", low_memory=False)
        compound_df = compound_df.copy()
        compound_df["canonical_smiles"] = compound_df["canonical_smiles"].apply(
            canonicalize_smiles
        )

    if "pert_id" not in compound_df.columns:
        raise ValueError(f"compound info must contain pert_id: {raw_clue_dir}")
    if "canonical_smiles" not in compound_df.columns:
        raise ValueError(
            f"compound info must contain canonical_smiles: {raw_clue_dir}"
        )
    compound_df.loc[
        _missing_smiles_mask(compound_df["canonical_smiles"]), "canonical_smiles"
    ] = pd.NA

    processed_dir.mkdir(parents=True, exist_ok=True)
    compound_df.to_csv(
        processed_dir / "compoundinfo_beta_canonical.txt", sep="\t", index=False
    )
    return compound_df


def _copy_to_runtime_dir(outputs: Dict[str, Path], runtime_processed_dir: Path) -> Dict[str, str]:
    runtime_processed_dir.mkdir(parents=True, exist_ok=True)
    runtime_outputs = {}
    for name, output_path in outputs.items():
        if output_path.name == "compoundinfo_beta_canonical.txt":
            continue
        destination = runtime_processed_dir / output_path.name
        shutil.copy2(output_path, destination)
        runtime_outputs[f"runtime_{name}"] = str(destination)
    return runtime_outputs


def prepare_cell(
    *,
    cell: str,
    base_dir: Path,
    config: Dict[str, Any],
    processed_dir: Path,
    runtime_processed_dir: Optional[Path],
    compound_df: pd.DataFrame,
    instinfo: pd.DataFrame,
) -> PreparedCell:
    cell_lower = cell.lower()
    raw_cfg = config.get("raw", {})
    split_cfg = config.get("splits", {})
    filter_cfg = config.get("filters", {})
    search_pool_cfg = config.get("search_pool", {})
    search_pool_mode = _normalize_search_pool_mode(search_pool_cfg.get("mode"))

    pert_times = _coerce_optional_list(filter_cfg.get("pert_times"))
    pert_dose = _coerce_optional_list(filter_cfg.get("pert_dose"))
    pert_time_units = _coerce_optional_list(filter_cfg.get("pert_time_units"))
    pert_dose_units = _coerce_optional_list(filter_cfg.get("pert_dose_units"))
    if pert_times is not None and pert_time_units is None:
        pert_time_units = ["h"]
    if pert_dose is not None and pert_dose_units is None:
        pert_dose_units = ["uM"]
    if search_pool_mode in {"all", "benchmark"}:
        pert_times = None
        pert_dose = None
        pert_time_units = None
        pert_dose_units = None
    require_no_failure = bool(filter_cfg.get("require_no_failure", True))

    compound_smiles_df = (
        compound_df.dropna(subset=["pert_id", "canonical_smiles"])
        .drop_duplicates(subset=["pert_id"], keep="first")
    )
    pert_id_to_smiles = compound_smiles_df.set_index("pert_id")[
        "canonical_smiles"
    ].to_dict()
    cp_df_with_smiles = filter_instinfo_for_cp(
        instinfo,
        cell_id=cell,
        pert_times=pert_times,
        pert_dose=pert_dose,
        pert_time_units=pert_time_units,
        pert_dose_units=pert_dose_units,
        require_no_failure=require_no_failure,
    )
    cp_df_with_smiles["smiles"] = cp_df_with_smiles["pert_id"].map(pert_id_to_smiles)
    missing_cp_smiles_mask = _missing_smiles_mask(cp_df_with_smiles["smiles"])
    cp_ids_missing_smiles = set(
        cp_df_with_smiles.loc[missing_cp_smiles_mask, "sample_id"].astype(str)
    )
    cp_df = cp_df_with_smiles.loc[~missing_cp_smiles_mask].reset_index(drop=True)

    train_ids: List[str]
    test_ids: List[str]
    if search_pool_mode == "benchmark":
        split_dir = resolve_path(base_dir, raw_cfg.get("split_dir", "data/split"))
        train_template = split_cfg.get("train_template", "{cell}_train.tsv")
        test_template = split_cfg.get("test_template", "{cell}_test.tsv")

        train_split_path = split_dir / train_template.format(cell=cell, cell_lower=cell_lower)
        test_split_path = split_dir / test_template.format(cell=cell, cell_lower=cell_lower)
        train_ids = _read_split_sample_ids(train_split_path)
        test_ids = _read_split_sample_ids(test_split_path)

        overlap = sorted(set(train_ids) & set(test_ids))
        if overlap:
            raise ValueError(f"{cell}: train/test split overlap detected: {overlap[:5]}")

        train_cp_df = cp_df[cp_df["sample_id"].isin(set(train_ids))].reset_index(drop=True)
        test_cp_df = cp_df[cp_df["sample_id"].isin(set(test_ids))].reset_index(drop=True)

        missing_train_ids = sorted(set(train_ids) - set(train_cp_df["sample_id"]))
        missing_test_ids = sorted(set(test_ids) - set(test_cp_df["sample_id"]))
        if missing_train_ids:
            missing_smiles_ids = sorted(
                set(missing_train_ids) & cp_ids_missing_smiles
            )
            detail = (
                f"; missing canonical SMILES: {missing_smiles_ids[:5]}"
                if missing_smiles_ids
                else ""
            )
            raise ValueError(
                f"{cell}: train split samples not found after filtering: "
                f"{missing_train_ids[:5]}{detail}"
            )
        if missing_test_ids:
            missing_smiles_ids = sorted(set(missing_test_ids) & cp_ids_missing_smiles)
            detail = (
                f"; missing canonical SMILES: {missing_smiles_ids[:5]}"
                if missing_smiles_ids
                else ""
            )
            raise ValueError(
                f"{cell}: test split samples not found after filtering: "
                f"{missing_test_ids[:5]}{detail}"
            )
    else:
        train_cp_df = cp_df.copy()
        test_cp_df = cp_df.iloc[0:0].copy()
        train_ids = train_cp_df["sample_id"].astype(str).tolist()
        test_ids = []

    xpr_df = filter_instinfo_for_xpr(
        instinfo, cell_id=cell, require_no_failure=require_no_failure
    )
    sh_df = filter_instinfo_for_sh(
        instinfo, cell_id=cell, require_no_failure=require_no_failure
    )

    processed_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "cp_search": processed_dir / f"{cell_lower}_cp_instinfo_search.txt",
        "cp_train": processed_dir / f"{cell_lower}_cp_instinfo_train.txt",
        "cp_test": processed_dir / f"{cell_lower}_cp_instinfo_test.txt",
        "search_sample_ids": processed_dir / f"{cell_lower}_search_sample_id.txt",
        "train_sample_ids": processed_dir / f"{cell_lower}_train_sample_id.txt",
        "test_sample_ids": processed_dir / f"{cell_lower}_test_sample_id.txt",
        "xpr": processed_dir / f"{cell_lower}_xpr_instinfo.txt",
        "sh": processed_dir / f"{cell_lower}_sh_instinfo.txt",
    }

    train_cp_df.to_csv(outputs["cp_search"], sep="\t", index=False, columns=CP_OUTPUT_COLUMNS)
    train_cp_df.to_csv(outputs["cp_train"], sep="\t", index=False, columns=CP_OUTPUT_COLUMNS)
    test_cp_df.to_csv(outputs["cp_test"], sep="\t", index=False, columns=CP_OUTPUT_COLUMNS)
    train_cp_df[["sample_id"]].to_csv(outputs["search_sample_ids"], sep="\t", index=False)
    train_cp_df[["sample_id"]].to_csv(outputs["train_sample_ids"], sep="\t", index=False)
    test_cp_df[["sample_id"]].to_csv(outputs["test_sample_ids"], sep="\t", index=False)
    xpr_df.to_csv(outputs["xpr"], sep="\t", index=False, columns=XPR_OUTPUT_COLUMNS)
    sh_df.to_csv(outputs["sh"], sep="\t", index=False, columns=XPR_OUTPUT_COLUMNS)

    output_paths: Dict[str, str] = {name: str(path) for name, path in outputs.items()}
    if runtime_processed_dir is not None:
        output_paths.update(_copy_to_runtime_dir(outputs, runtime_processed_dir))

    stats = {
        "cell": cell,
        "search_pool_mode": search_pool_mode,
        "search_pool_rows": len(train_cp_df),
        "train_split_rows": len(train_ids) if search_pool_mode == "benchmark" else None,
        "test_split_rows": len(test_ids) if search_pool_mode == "benchmark" else None,
        "compound_rows_after_filtering": len(cp_df),
        "compound_rows_missing_smiles": len(cp_ids_missing_smiles),
        "train_compound_rows": len(train_cp_df),
        "test_compound_rows": len(test_cp_df),
        "xpr_rows": len(xpr_df),
        "sh_rows": len(sh_df),
        "pert_times": pert_times,
        "pert_dose": pert_dose,
        "pert_time_units": pert_time_units,
        "pert_dose_units": pert_dose_units,
        "require_no_failure": require_no_failure,
    }
    return PreparedCell(cell=cell, stats=stats, outputs=output_paths)


def _collect_input_paths(base_dir: Path, config: Dict[str, Any], cells: Iterable[str]) -> Dict[str, str]:
    raw_cfg = config.get("raw", {})
    split_cfg = config.get("splits", {})
    ref_cfg = config.get("references", {})
    search_pool_mode = _normalize_search_pool_mode(
        config.get("search_pool", {}).get("mode")
    )
    clue_dir = resolve_path(base_dir, raw_cfg.get("clue_dir", "data/clue.io"))
    split_dir = resolve_path(base_dir, raw_cfg.get("split_dir", "data/split"))
    kg_dir = resolve_path(base_dir, ref_cfg.get("kg_dir", "data/kg"))

    inputs = {
        "instinfo": str(clue_dir / "instinfo_beta.txt"),
        "compoundinfo": str(clue_dir / "compoundinfo_beta.txt"),
        "geneinfo": str(clue_dir / "geneinfo_beta.txt"),
        "drug_target": str(resolve_path(base_dir, ref_cfg.get("drug_target_path", "data/drug_target.json"))),
        "collectri": str(kg_dir / "collectri_grn.csv"),
        "progeny": str(kg_dir / "progeny_network.csv"),
        "hallmark": str(kg_dir / "hallmark_network.csv"),
    }

    if search_pool_mode == "benchmark":
        train_template = split_cfg.get("train_template", "{cell}_train.tsv")
        test_template = split_cfg.get("test_template", "{cell}_test.tsv")
        for cell in cells:
            cell_lower = cell.lower()
            inputs[f"{cell}_train_split"] = str(
                split_dir / train_template.format(cell=cell, cell_lower=cell_lower)
            )
            inputs[f"{cell}_test_split"] = str(
                split_dir / test_template.format(cell=cell, cell_lower=cell_lower)
            )
    return inputs


def build_manifest(
    *,
    base_dir: Path,
    config_path: Path,
    config: Dict[str, Any],
    cells: List[str],
    prepared: List[PreparedCell],
    processed_dir: Path,
) -> Dict[str, Any]:
    input_paths = _collect_input_paths(base_dir, config, cells)
    output_paths: Dict[str, str] = {
        f"{cell.cell}:{name}": path
        for cell in prepared
        for name, path in cell.outputs.items()
    }
    canonical_path = processed_dir / "compoundinfo_beta_canonical.txt"
    if canonical_path.exists():
        output_paths["compoundinfo_canonical"] = str(canonical_path)

    def describe(paths: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
        described = {}
        for name, value in paths.items():
            path = Path(value)
            described[name] = {
                "path": str(path),
                "exists": path.exists(),
                "sha256": sha256_file(path) if path.is_file() else None,
                "bytes": path.stat().st_size if path.is_file() else None,
            }
        return described

    return {
        "version": config.get("version"),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "base_dir": str(base_dir),
        "config_path": str(config_path),
        "config_hash": config_hash(config),
        "git_commit": git_commit(base_dir),
        "cells": cells,
        "filters": config.get("filters", {}),
        "inputs": describe(input_paths),
        "outputs": describe(output_paths),
        "stats": {cell.cell: cell.stats for cell in prepared},
    }


def write_checksums(manifest: Dict[str, Any], output_path: Path) -> None:
    lines = []
    for section in ("inputs", "outputs"):
        for item in manifest.get(section, {}).values():
            if item.get("sha256"):
                lines.append(f"{item['sha256']}  {item['path']}")
    output_path.write_text("\n".join(lines) + ("\n" if lines else ""))


def prepare_dataset(args: argparse.Namespace) -> Dict[str, Any]:
    base_dir = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    config_path = Path(args.config).expanduser().resolve()
    config = _apply_cli_overrides(load_config(config_path), args)
    cells = args.cell or list(config.get("cell_lines", []))
    if not cells:
        raise ValueError("No cell lines specified in config or --cell")

    raw_cfg = config.get("raw", {})
    out_cfg = config.get("output", {})
    clue_dir = resolve_path(base_dir, raw_cfg.get("clue_dir", "data/clue.io"))
    processed_dir = resolve_path(base_dir, out_cfg.get("processed_dir", "data/processed/lincs_level4_runtime"))
    runtime_processed_dir = None
    if out_cfg.get("write_runtime_copy", True) and not args.no_runtime_copy:
        runtime_processed_dir = resolve_path(
            base_dir, out_cfg.get("runtime_processed_dir", "data/clue.io/processed")
        )

    if args.dry_run:
        print(f"Config: {config_path}")
        print(f"Base dir: {base_dir}")
        print(f"CLUE dir: {clue_dir}")
        print(f"Processed dir: {processed_dir}")
        print(f"Runtime processed dir: {runtime_processed_dir}")
        print(f"Cells: {', '.join(cells)}")
        print(f"Search pool: {config.get('search_pool', {}).get('mode')}")
        print(f"Filters: {config.get('filters', {})}")
        return {}

    inst_file = clue_dir / "instinfo_beta.txt"
    if not inst_file.exists():
        raise FileNotFoundError(f"Missing instance info file: {inst_file}")

    compound_df = _load_compound_info(clue_dir, processed_dir)
    instinfo = load_instance_info(str(inst_file))

    prepared = [
        prepare_cell(
            cell=cell,
            base_dir=base_dir,
            config=config,
            processed_dir=processed_dir,
            runtime_processed_dir=runtime_processed_dir,
            compound_df=compound_df,
            instinfo=instinfo,
        )
        for cell in cells
    ]

    manifest = build_manifest(
        base_dir=base_dir,
        config_path=config_path,
        config=config,
        cells=cells,
        prepared=prepared,
        processed_dir=processed_dir,
    )
    manifest_path = processed_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    write_checksums(manifest, processed_dir / "checksums.sha256")

    print(f"Wrote manifest: {manifest_path}")
    for cell in prepared:
        print(f"{cell.cell}: {cell.stats}")
    return manifest


def validate_dataset(args: argparse.Namespace) -> int:
    base_dir = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    config_path = Path(args.config).expanduser().resolve()
    config = _apply_cli_overrides(load_config(config_path), args)
    cells = args.cell or list(config.get("cell_lines", []))
    inputs = _collect_input_paths(base_dir, config, cells)
    out_cfg = config.get("output", {})
    processed_dir = resolve_path(base_dir, out_cfg.get("processed_dir", "data/processed/lincs_level4_runtime"))

    missing = []
    for name, path_value in inputs.items():
        path = Path(path_value)
        if not path.exists():
            missing.append((name, path))

    expected_outputs = [processed_dir / "manifest.json", processed_dir / "checksums.sha256"]
    for cell in cells:
        cell_lower = cell.lower()
        expected_outputs.extend(
            [
                processed_dir / f"{cell_lower}_cp_instinfo_train.txt",
                processed_dir / f"{cell_lower}_cp_instinfo_test.txt",
                processed_dir / f"{cell_lower}_cp_instinfo_search.txt",
                processed_dir / f"{cell_lower}_search_sample_id.txt",
                processed_dir / f"{cell_lower}_train_sample_id.txt",
                processed_dir / f"{cell_lower}_test_sample_id.txt",
                processed_dir / f"{cell_lower}_xpr_instinfo.txt",
                processed_dir / f"{cell_lower}_sh_instinfo.txt",
            ]
        )

    missing_outputs = [path for path in expected_outputs if not path.exists()]
    if missing:
        print("Missing inputs:")
        for name, path in missing:
            print(f"  {name}: {path}")
    if missing_outputs:
        print("Missing outputs:")
        for path in missing_outputs:
            print(f"  {path}")

    if missing or missing_outputs:
        return 1

    print("Data inputs and processed outputs are present.")
    return 0


def print_manifest(args: argparse.Namespace) -> None:
    base_dir = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    config = load_config(args.config)
    processed_dir = resolve_path(
        base_dir,
        config.get("output", {}).get("processed_dir", "data/processed/lincs_level4_runtime"),
    )
    manifest_path = processed_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    print(manifest_path.read_text())
