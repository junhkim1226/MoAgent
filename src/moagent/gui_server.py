from __future__ import annotations

import argparse
import csv
import io
import json
import mimetypes
import os
import re
import signal
import subprocess
import sys
import threading
import time
import uuid
import zipfile
from dataclasses import dataclass, field
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from importlib import resources

from .paths import project_root


SERVER_VERSION = "MoAgentGUI/0.1"
MAX_REQUEST_BYTES = 10 * 1024 * 1024
LOG_TAIL_CHARS = 80_000
SUMMARY_TEXT_CHARS = 12_000
DEFAULT_CELL_ORDER = ["A549", "MCF7", "PC3"]
ARCHIVE_SUFFIXES = {".json", ".csv", ".txt", ".md", ".log"}
MAX_ARCHIVE_FILES = 1_000
MAX_ARCHIVE_BYTES = 100 * 1024 * 1024


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def safe_slug(value: str, default: str = "run") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())[:80]
    return cleaned or default


def parse_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw_line in path.read_text(errors="ignore").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key:
            values[key] = value
    return values


@dataclass
class Job:
    id: str
    kind: str
    title: str
    command: list[str]
    env_preview: dict[str, str]
    cwd: str
    status: str = "queued"
    created_at: str = field(default_factory=utc_now)
    started_at: str | None = None
    finished_at: str | None = None
    returncode: int | None = None
    log: str = ""
    log_dir: str | None = None
    process: subprocess.Popen[str] | None = field(default=None, repr=False)
    error: str | None = None

    def to_dict(self, include_log: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "kind": self.kind,
            "title": self.title,
            "command": self.command,
            "env": self.env_preview,
            "cwd": self.cwd,
            "status": self.status,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "returncode": self.returncode,
            "log_dir": self.log_dir,
            "error": self.error,
        }
        if include_log:
            payload["log"] = self.log[-LOG_TAIL_CHARS:]
            payload["artifacts"] = list_artifacts(Path(self.log_dir)) if self.log_dir else []
            payload["summary"] = build_job_summary(self)
        return payload


JOBS: dict[str, Job] = {}
JOBS_LOCK = threading.Lock()


def append_log(job: Job, text: str) -> None:
    with JOBS_LOCK:
        job.log += text
        if len(job.log) > LOG_TAIL_CHARS * 2:
            job.log = job.log[-LOG_TAIL_CHARS:]


def list_artifacts(log_dir: Path) -> list[dict[str, Any]]:
    if not log_dir.exists() or not log_dir.is_dir():
        return []
    artifacts: list[dict[str, Any]] = []
    allowed = {".json", ".csv", ".txt", ".md", ".log"}
    for path in sorted(log_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in allowed:
            continue
        try:
            stat = path.stat()
            artifacts.append(
                {
                    "path": str(path),
                    "name": path.name,
                    "relative": str(path.relative_to(log_dir)),
                    "bytes": stat.st_size,
                    "mtime": datetime.fromtimestamp(stat.st_mtime).isoformat(timespec="seconds"),
                }
            )
        except OSError:
            continue
    artifacts.sort(key=lambda item: item["mtime"], reverse=True)
    return artifacts[:200]


def read_text_preview(path: Path, limit: int = SUMMARY_TEXT_CHARS) -> str:
    try:
        text = path.read_text(errors="replace")
    except OSError:
        return ""
    if len(text) <= limit:
        return text
    return f"{text[:limit].rstrip()}\n\n[truncated]"


def find_report_file(log_dir: Path, filename: str) -> Path | None:
    if not log_dir.exists() or not log_dir.is_dir():
        return None
    matches = [path for path in log_dir.rglob(filename) if path.is_file()]
    if not matches:
        return None
    return max(matches, key=lambda path: path.stat().st_mtime)


def parse_ranked_targets(path: Path, limit: int = 10) -> list[dict[str, str]]:
    try:
        rows = csv.DictReader(path.read_text(errors="replace").splitlines())
    except OSError:
        return []
    targets: list[dict[str, str]] = []
    for row in rows:
        gene = (row.get("gene_symbol") or row.get("target") or row.get("gene") or "").strip()
        if not gene:
            continue
        targets.append(
            {
                "rank": (row.get("rank") or str(len(targets) + 1)).strip(),
                "gene_symbol": gene,
                "source": (row.get("source") or "").strip(),
                "rationale": (row.get("rationale") or "").strip(),
            }
        )
        if len(targets) >= limit:
            break
    return targets


def last_log_lines(log: str, limit: int = 8) -> str:
    lines = [line.strip() for line in log.splitlines() if line.strip()]
    return "\n".join(lines[-limit:])


def build_job_summary(job: Job) -> dict[str, Any]:
    summary: dict[str, Any] = {
        "available": False,
        "kind": job.kind,
        "status": job.status,
        "headline": "Waiting for results",
        "message": "The job has not produced a readable summary yet.",
        "targets": [],
        "narrative": "",
        "final_report": "",
        "files": {},
    }
    if job.status in {"queued", "running", "stopping"}:
        summary["headline"] = "Run in progress"
        summary["message"] = "The summary will appear here when MoAgent writes final artifacts."
        return summary

    if job.status == "failed":
        summary["available"] = True
        summary["headline"] = "Job failed"
        summary["message"] = last_log_lines(job.log) or job.error or "The job exited with an error."
        return summary

    if job.kind == "data":
        summary["available"] = True
        summary["headline"] = "Data preparation completed"
        summary["message"] = "Processed metadata files were generated or validated for the selected cell line and search pool."
        if job.log_dir:
            summary["files"]["processed_dir"] = job.log_dir
        return summary

    if job.kind != "moagent" or not job.log_dir:
        return summary

    log_dir = Path(job.log_dir)
    ranked_path = find_report_file(log_dir, "P5_report_ranked_targets.md")
    narrative_path = find_report_file(log_dir, "P5_report_moa_narrative.md")
    final_path = find_report_file(log_dir, "P5_report_final_report.md")

    targets = parse_ranked_targets(ranked_path) if ranked_path else []
    if ranked_path:
        summary["files"]["ranked_targets"] = str(ranked_path)
    if narrative_path:
        summary["files"]["moa_narrative"] = str(narrative_path)
        summary["narrative"] = read_text_preview(narrative_path, 50_000)
    if final_path:
        summary["files"]["final_report"] = str(final_path)
        summary["final_report"] = read_text_preview(final_path, 50_000)

    if targets or narrative_path or final_path:
        summary["available"] = True
        summary["headline"] = "MoAgent run completed"
        summary["targets"] = targets
        if targets:
            top = ", ".join(target["gene_symbol"] for target in targets[:5])
            summary["message"] = f"Top ranked targets: {top}."
        else:
            summary["message"] = "Final report artifacts were found, but no ranked target table was parsed."
        return summary

    artifacts = list_artifacts(log_dir)
    summary["available"] = True
    summary["headline"] = "MoAgent run completed"
    summary["message"] = (
        f"{len(artifacts)} artifact(s) were generated, but final P5 report files were not found in this log directory."
    )
    return summary


def prioritize_cell_lines(cell_lines: set[str]) -> list[str]:
    by_upper = {cell.upper(): cell for cell in cell_lines if cell}
    ordered: list[str] = []
    seen: set[str] = set()
    for preferred in DEFAULT_CELL_ORDER:
        value = by_upper.get(preferred, preferred)
        ordered.append(value)
        seen.add(value.upper())
    for cell in sorted(cell_lines, key=lambda item: item.upper()):
        key = cell.upper()
        if key not in seen:
            ordered.append(cell)
            seen.add(key)
    return ordered


def fallback_cell_lines(base_dir: Path) -> list[str]:
    cells: set[str] = set()
    split_dir = base_dir / "data" / "split"
    if split_dir.exists():
        for path in split_dir.glob("*.tsv"):
            match = re.match(r"([A-Za-z0-9_-]+)_(train|test)\.tsv$", path.name)
            if match:
                cells.add(match.group(1))
    processed_dir = base_dir / "data" / "clue.io" / "processed"
    if processed_dir.exists():
        for path in processed_dir.glob("*_sample_id.txt"):
            cells.add(path.name.split("_", 1)[0].upper())
    return prioritize_cell_lines(cells)


def cell_line_cache_paths(base_dir: Path, repo_root: Path) -> list[Path]:
    return [
        base_dir / "data" / "clue.io" / "gui_cell_lines_cache.json",
        repo_root / "tmp" / "gui_cell_lines_cache.json",
    ]


def read_cell_line_cache(cache_path: Path, signature: dict[str, Any]) -> list[str] | None:
    try:
        cached = json.loads(cache_path.read_text())
    except Exception:
        return None
    if cached.get("signature") != signature or not isinstance(cached.get("cell_lines"), list):
        return None
    return [str(cell) for cell in cached["cell_lines"]]


def write_cell_line_caches(cache_paths: list[Path], signature: dict[str, Any], cell_lines: list[str]) -> None:
    payload = json.dumps({"signature": signature, "cell_lines": cell_lines}, indent=2)
    for cache_path in cache_paths:
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(payload)
        except OSError:
            continue


def detect_cell_lines(base_dir: Path, repo_root: Path) -> list[str]:
    instinfo = base_dir / "data" / "clue.io" / "instinfo_beta.txt"
    cache_paths = cell_line_cache_paths(base_dir, repo_root)
    if not instinfo.exists():
        return fallback_cell_lines(base_dir)

    try:
        stat = instinfo.stat()
        signature = {"source": str(instinfo), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
        for cache_path in cache_paths:
            cached_cell_lines = read_cell_line_cache(cache_path, signature)
            if cached_cell_lines is not None:
                write_cell_line_caches(cache_paths, signature, cached_cell_lines)
                return cached_cell_lines
    except Exception:
        signature = None

    cells: set[str] = set()
    try:
        with instinfo.open(newline="", errors="replace") as handle:
            reader = csv.reader(handle, delimiter="\t")
            header = next(reader, [])
            cell_index = header.index("cell_iname")
            for row in reader:
                if len(row) > cell_index:
                    cell = row[cell_index].strip()
                    if cell:
                        cells.add(cell)
    except Exception:
        return fallback_cell_lines(base_dir)

    ordered = prioritize_cell_lines(cells)
    if signature is not None:
        write_cell_line_caches(cache_paths, signature, ordered)
    return ordered


def run_job(job: Job, env: dict[str, str]) -> None:
    with JOBS_LOCK:
        job.status = "running"
        job.started_at = utc_now()
    append_log(job, f"$ {' '.join(job.command)}\n\n")
    try:
        process = subprocess.Popen(
            job.command,
            cwd=job.cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        with JOBS_LOCK:
            job.process = process
        assert process.stdout is not None
        for line in process.stdout:
            append_log(job, line)
        returncode = process.wait()
        with JOBS_LOCK:
            job.returncode = returncode
            job.status = "completed" if returncode == 0 else "failed"
            job.finished_at = utc_now()
            job.process = None
    except Exception as exc:
        with JOBS_LOCK:
            job.status = "failed"
            job.error = str(exc)
            job.finished_at = utc_now()
            job.process = None
        append_log(job, f"\n[gui] {exc}\n")


def start_job(job: Job, env: dict[str, str]) -> Job:
    with JOBS_LOCK:
        JOBS[job.id] = job
    thread = threading.Thread(target=run_job, args=(job, env), daemon=True)
    thread.start()
    return job


def base_env(repo_root: Path) -> dict[str, str]:
    env = os.environ.copy()
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONDONTWRITEBYTECODE", "1")
    env.setdefault("MOAGENT_BASE_DIR", str(repo_root))
    env["PYTHONPATH"] = f"{repo_root / 'src'}:{env.get('PYTHONPATH', '')}"
    return env


def bool_to_no(value: Any) -> str:
    return "0" if bool(value) else "1"


def has_value(payload: dict[str, Any], key: str) -> bool:
    return key in payload and payload[key] not in (None, "")


def payload_value(payload: dict[str, Any], key: str, default: Any) -> Any:
    return payload[key] if has_value(payload, key) else default


def normalize_search_pool(value: str | None) -> str:
    value = (value or "filtered").strip().lower()
    if value in {"full", "all"}:
        return "all"
    if value in {"benchmark", "split", "reproduce", "reproduction"}:
        return "benchmark"
    return "filtered"


def has_runtime_data(candidate: Path) -> bool:
    return (
        candidate.exists()
        and (candidate / "data" / "clue.io" / "geneinfo_beta.txt").exists()
        and (candidate / "data" / "drug_target.json").exists()
        and (candidate / "data" / "kg" / "collectri_grn.csv").exists()
        and (candidate / "data" / "chembl" / "chembl_target.tsv").exists()
    )


def detect_data_base_dir(repo_root: Path) -> Path:
    candidates = [
        repo_root,
        Path(str(repo_root).removesuffix("-gui")),
        repo_root.parent / "MoAgent",
        repo_root.parent / "MoA_Prediction",
    ]
    for candidate in candidates:
        resolved = candidate.expanduser().resolve()
        if has_runtime_data(resolved):
            return resolved
    return repo_root


def resolve_base_dir(repo_root: Path, payload: dict[str, Any] | None = None) -> Path:
    payload = payload or {}
    explicit = payload.get("base_dir") or os.environ.get("BASE_DIR")
    if explicit:
        return Path(str(explicit)).expanduser().resolve()
    return detect_data_base_dir(repo_root)


def detect_default_paths(repo_root: Path, payload: dict[str, Any] | None = None) -> dict[str, str]:
    base_dir = resolve_base_dir(repo_root, payload)
    deepdtagen_python = base_dir / "external" / "codes" / "DeepDTAGen" / ".venv" / "bin" / "python"
    dti_assets_dir = base_dir / "external" / "assets" / "DeepDTAGen"
    boltz_bin = base_dir / "external" / "boltz" / ".venv" / "bin" / "boltz"
    return {
        "base_dir": str(base_dir),
        "deepdtagen_python": str(deepdtagen_python) if deepdtagen_python.exists() else "",
        "dti_assets_dir": str(dti_assets_dir) if dti_assets_dir.exists() else "",
        "boltz_bin": str(boltz_bin) if boltz_bin.exists() else "",
        "neo4j_url": os.environ.get("NEO4J_URL", "bolt://localhost:7687"),
        "neo4j_user": os.environ.get("NEO4J_USER", "neo4j"),
    }


def build_run_env(repo_root: Path, payload: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], str]:
    env = base_env(repo_root)
    defaults = detect_default_paths(repo_root, payload)
    base_dir = defaults["base_dir"]
    run_id = safe_slug(
        payload.get("query_id")
        or payload.get("sample_id")
        or payload.get("run_name")
        or f"gui_{int(time.time())}",
        "gui_run",
    )
    run_mode = payload.get("run_mode") or "full"
    cell = payload.get("cell_id") or "A549"
    log_root = payload.get("log_dir") or str(repo_root / "log" / "gui" / run_id)

    values = {
        "BASE_DIR": base_dir,
        "CELL_ID": cell,
        "RUN_MODE": run_mode,
        "SEARCH_POOL": normalize_search_pool(payload.get("search_pool")),
        "RUN_NAME": payload.get("run_name") or f"gui_{run_id}",
        "LOG_DIR": log_root,
        "LOGGING": "1",
        "LLM_PROVIDER": payload.get("llm_provider") or "openai",
        "MODEL": payload.get("model") or "gpt-4.1",
        "TEMPERATURE": str(payload.get("temperature", "0.0")),
        "DRUG_TYPE": payload.get("drug_type") or "Protein Kinase Inhibitor",
        "EXCLUDE_GENES": payload.get("exclude_genes") or "",
        "DTI_PROVIDER": payload.get("dti_provider") or "",
        "GCTX_DIR": payload.get("gctx_dir") or "data/clue.io",
        "EXPRESSION_FORMAT": payload.get("expression_format") or "auto",
        "EXPRESSION_SEARCH_METHOD": payload.get("expression_search_method") or "auto",
        "EXPRESSION_SEARCH_DIRECTION": payload.get("expression_search_direction") or "same",
        "EXPRESSION_GSEA_TOP_K": str(payload_value(payload, "expression_gsea_top_k", "100")),
        "DESEQ_ALPHA": str(payload_value(payload, "deseq_alpha", "0.05")),
        "DESEQ_LFC_THRESHOLD": str(payload_value(payload, "deseq_lfc_threshold", "1.0")),
        "NO_STRUCTURE": bool_to_no(payload.get("use_structure", False)),
        "NO_EXPRESSION": bool_to_no(payload.get("use_expression", True)),
        "NO_PATHWAY": bool_to_no(payload.get("use_pathway", True)),
        "NO_TF": bool_to_no(payload.get("use_tf", True)),
        "NO_KG": bool_to_no(payload.get("use_kg", False)),
        "NO_DTI": bool_to_no(payload.get("use_dti", True)),
        "NO_XPR": bool_to_no(payload.get("use_xpr", True)),
        "NO_EXPANSION": bool_to_no(payload.get("use_expansion", True)),
        "BOLTZ_DEVICE": payload.get("boltz_device") or "cpu",
        "BOLTZ_MAX_TARGETS": str(payload.get("boltz_max_targets") or "3"),
        "BOLTZ_RECYCLING_STEPS": str(payload.get("boltz_recycling_steps") or "1"),
        "BOLTZ_DIFFUSION_SAMPLES": str(payload.get("boltz_diffusion_samples") or "1"),
        "BOLTZ_SAMPLING_STEPS": str(payload.get("boltz_sampling_steps") or "20"),
    }
    if payload.get("dry_run"):
        values["DRY_RUN"] = "1"
    if payload.get("query_id"):
        values["QUERY_ID"] = payload["query_id"]
    if payload.get("sample_id"):
        values["SAMPLE_ID"] = payload["sample_id"]
    if payload.get("smiles"):
        values["SMILES"] = payload["smiles"]
    if payload.get("expression_file"):
        values["EXPRESSION_FILE"] = payload["expression_file"]
    if payload.get("expression_gene_column"):
        values["EXPRESSION_GENE_COLUMN"] = payload["expression_gene_column"]
    if payload.get("expression_value_column"):
        values["EXPRESSION_VALUE_COLUMN"] = payload["expression_value_column"]
    if payload.get("deseq_score_column"):
        values["DESEQ_SCORE_COLUMN"] = payload["deseq_score_column"]
    if has_value(payload, "max_replans"):
        values["MAX_REPLANS"] = str(payload["max_replans"])
    if has_value(payload, "max_expansion_iterations"):
        values["MAX_EXPANSION_ITERATIONS"] = str(payload["max_expansion_iterations"])
    deepdtagen_python = payload.get("deepdtagen_python") or defaults["deepdtagen_python"]
    dti_assets_dir = payload.get("dti_assets_dir") or defaults["dti_assets_dir"]
    if deepdtagen_python:
        values["DEEPDTAGEN_PYTHON"] = deepdtagen_python
    if dti_assets_dir:
        values["DTI_ASSETS_DIR"] = dti_assets_dir
    if payload.get("neo4j_url"):
        values["NEO4J_URL"] = payload["neo4j_url"]
    if payload.get("neo4j_user"):
        values["NEO4J_USER"] = payload["neo4j_user"]

    env.update({key: str(value) for key, value in values.items() if value is not None})
    preview = {key: values[key] for key in sorted(values)}
    return env, preview, log_root


def select_run_script(payload: dict[str, Any]) -> str:
    """Choose the scenario wrapper that matches the GUI input mode."""
    if payload.get("query_id"):
        expression_file = str(payload.get("expression_file") or "").strip()
        expression_format = str(payload.get("expression_format") or "auto").strip().lower()
        if expression_file:
            if expression_format == "deseq":
                return "scripts/run_external_deseq.sh"
            return "scripts/run_external_signature.sh"
        return "scripts/run_smiles_dti.sh"
    return "scripts/run_lincs_query.sh"


def build_prepare_env(repo_root: Path, payload: dict[str, Any]) -> tuple[dict[str, str], dict[str, str], str]:
    env = base_env(repo_root)
    base_dir = str(resolve_base_dir(repo_root, payload))
    search_pool = normalize_search_pool(payload.get("search_pool"))
    uses_metadata_filters = search_pool == "filtered"
    config = payload.get("config")
    if not config:
        config = "configs/data/lincs_benchmark.yaml" if search_pool == "benchmark" else "configs/data/lincs_runtime.yaml"
    values = {
        "BASE_DIR": base_dir,
        "CONFIG": config,
        "COMMAND": "prepare",
        "SEARCH_POOL": search_pool,
        "CELL": payload.get("cell_id") or "A549",
        "PERT_TIME": payload.get("pert_time") if uses_metadata_filters else "",
        "PERT_DOSE": payload.get("pert_dose") if uses_metadata_filters else "",
        "PERT_TIME_UNIT": payload.get("pert_time_unit") if uses_metadata_filters else "",
        "PERT_DOSE_UNIT": payload.get("pert_dose_unit") if uses_metadata_filters else "",
        "VALIDATE_AFTER": "1" if payload.get("validate_after", True) else "0",
        "PRINT_MANIFEST": "1" if payload.get("print_manifest") else "0",
    }
    if payload.get("dry_run"):
        values["DRY_RUN"] = "1"
    env.update({key: str(value) for key, value in values.items() if value is not None})
    preview = {key: values[key] for key in sorted(values)}
    return env, preview, str(Path(base_dir) / "data" / "processed")


class GuiServer:
    def __init__(self, repo_root: Path):
        self.repo_root = repo_root.resolve()
        self.upload_dir = self.repo_root / "tmp" / "gui_uploads"
        self.upload_dir.mkdir(parents=True, exist_ok=True)

    def status(self) -> dict[str, Any]:
        dotenv = parse_dotenv(self.repo_root / ".env")
        keys = ["OPENAI_API_KEY", "GOOGLE_API_KEY", "BIZROUTER_API_KEY", "NEO4J_PASSWORD"]
        env_status = {
            key: bool(os.environ.get(key) or dotenv.get(key))
            for key in keys
        }
        base_dir = resolve_base_dir(self.repo_root)
        defaults = detect_default_paths(self.repo_root)
        processed = base_dir / "data" / "clue.io" / "processed"
        data_files = {
            "geneinfo": (base_dir / "data" / "clue.io" / "geneinfo_beta.txt").exists(),
            "compound_gctx": (base_dir / "data" / "clue.io" / "level4_beta_trt_cp_n1805898x12328.gctx").exists(),
            "xpr_gctx": (base_dir / "data" / "clue.io" / "level4_beta_trt_xpr_n420583x12328.gctx").exists(),
            "sh_gctx": (base_dir / "data" / "clue.io" / "level4_beta_trt_sh_n453175x12328.gctx").exists(),
        }
        cell_lines = detect_cell_lines(base_dir, self.repo_root)
        cells: dict[str, dict[str, bool]] = {}
        for cell in cell_lines:
            lower = cell.lower()
            cells[cell] = {
                "search": (processed / f"{lower}_search_sample_id.txt").exists(),
                "train": (processed / f"{lower}_train_sample_id.txt").exists(),
                "test": (processed / f"{lower}_test_sample_id.txt").exists(),
            }
        try:
            branch = subprocess.run(
                ["git", "branch", "--show-current"],
                cwd=self.repo_root,
                capture_output=True,
                text=True,
                timeout=5,
            ).stdout.strip()
        except Exception:
            branch = ""
        return {
            "repo_root": str(self.repo_root),
            "data_base_dir": str(base_dir),
            "branch": branch,
            "python": sys.executable,
            "moagent_venv": os.environ.get("MOAGENT_VENV", ""),
            "env": env_status,
            "data": data_files,
            "cell_lines": cell_lines,
            "cells": cells,
            "defaults": defaults,
            "jobs": [job.to_dict(False) for job in sorted(JOBS.values(), key=lambda item: item.created_at, reverse=True)[:12]],
        }

    def upload_expression(self, payload: dict[str, Any]) -> dict[str, Any]:
        filename = safe_slug(payload.get("filename") or "expression.csv", "expression.csv")
        content = payload.get("content") or ""
        if not isinstance(content, str):
            raise ValueError("content must be text")
        suffix = Path(filename).suffix or ".csv"
        output = self.upload_dir / f"{safe_slug(Path(filename).stem)}_{int(time.time())}{suffix}"
        output.write_text(content)
        return {"path": str(output), "bytes": output.stat().st_size}

    def create_run(self, payload: dict[str, Any]) -> dict[str, Any]:
        env, preview, log_root = build_run_env(self.repo_root, payload)
        script = select_run_script(payload)
        job_id = uuid.uuid4().hex[:12]
        title = payload.get("query_id") or payload.get("sample_id") or "MoAgent run"
        job = Job(
            id=job_id,
            kind="moagent",
            title=str(title),
            command=["bash", script],
            env_preview=preview,
            cwd=str(self.repo_root),
            log_dir=log_root,
        )
        return start_job(job, env).to_dict(include_log=True)

    def prepare_data(self, payload: dict[str, Any]) -> dict[str, Any]:
        env, preview, log_root = build_prepare_env(self.repo_root, payload)
        job_id = uuid.uuid4().hex[:12]
        is_dry_run = bool(payload.get("dry_run"))
        title_prefix = "Dry run: " if is_dry_run else ""
        title = f"{title_prefix}Prepare {preview.get('CELL', 'A549')} {preview.get('SEARCH_POOL', 'filtered')}"
        job = Job(
            id=job_id,
            kind="data",
            title=title,
            command=["bash", "scripts/process_data.sh"],
            env_preview=preview,
            cwd=str(self.repo_root),
            log_dir=None if is_dry_run else log_root,
        )
        return start_job(job, env).to_dict(include_log=True)

    def stop_job(self, job_id: str) -> dict[str, Any]:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                raise KeyError("job not found")
            process = job.process
            if not process or job.status != "running":
                return job.to_dict(include_log=True)
            job.status = "stopping"
        try:
            process.send_signal(signal.SIGTERM)
        except OSError:
            pass
        return job.to_dict(include_log=True)

    def get_job(self, job_id: str) -> dict[str, Any]:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                raise KeyError("job not found")
            return job.to_dict(include_log=True)

    def list_jobs(self) -> dict[str, Any]:
        with JOBS_LOCK:
            jobs = sorted(JOBS.values(), key=lambda item: item.created_at, reverse=True)
            return {"jobs": [job.to_dict(False) for job in jobs]}

    def allowed_artifact_roots(self) -> list[Path]:
        roots = [
            self.upload_dir,
            (self.repo_root / "log").resolve(),
            (self.repo_root / "results").resolve(),
        ]
        with JOBS_LOCK:
            for job in JOBS.values():
                if job.log_dir:
                    roots.append(Path(job.log_dir).expanduser().resolve())
        unique_roots: list[Path] = []
        for root in roots:
            if root not in unique_roots:
                unique_roots.append(root)
        return unique_roots

    def resolve_allowed_artifact_path(self, raw_path: str) -> Path:
        path = Path(unquote(raw_path)).resolve()
        for root in self.allowed_artifact_roots():
            try:
                path.relative_to(root)
                if not path.is_file():
                    raise FileNotFoundError(str(path))
                return path
            except ValueError:
                continue
        raise PermissionError("artifact must be inside an active MoAgent artifact root")

    def read_artifact(self, raw_path: str) -> dict[str, Any]:
        path = self.resolve_allowed_artifact_path(raw_path)
        if path.stat().st_size > 2 * 1024 * 1024:
            return {"path": str(path), "truncated": True, "content": path.read_text(errors="replace")[:2 * 1024 * 1024]}
        return {"path": str(path), "truncated": False, "content": path.read_text(errors="replace")}

    def download_artifact(self, raw_path: str) -> tuple[str, str, bytes]:
        path = self.resolve_allowed_artifact_path(raw_path)
        if path.stat().st_size > MAX_ARCHIVE_BYTES:
            raise ValueError("selected artifact is too large to download through the GUI")
        content_type = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return safe_slug(path.name, "artifact"), content_type, path.read_bytes()

    def download_job_archive(self, job_id: str, scope: str = "markdown") -> tuple[str, bytes]:
        with JOBS_LOCK:
            job = JOBS.get(job_id)
            if not job:
                raise KeyError("job not found")
            log_dir_value = job.log_dir
            title = job.title
            status = job.status
        if not log_dir_value:
            raise FileNotFoundError("selected job has no log directory")

        log_dir = Path(log_dir_value).expanduser().resolve()
        if not log_dir.exists() or not log_dir.is_dir():
            raise FileNotFoundError("selected job log directory does not exist")

        normalized_scope = (scope or "markdown").strip().lower()
        if normalized_scope in {"trajectory", "trajectories", "traj", "all"}:
            suffixes = ARCHIVE_SUFFIXES
            label = "trajectory"
            title_line = "MoAgent GUI Trajectory Export"
        else:
            suffixes = {".md"}
            label = "markdown"
            title_line = "MoAgent GUI Markdown Export"

        files = sorted(
            (path for path in log_dir.rglob("*") if path.is_file() and path.suffix.lower() in suffixes),
            key=lambda path: path.stat().st_mtime,
            reverse=True,
        )
        if not files:
            raise FileNotFoundError(f"no {label} artifacts found for this job")

        buffer = io.BytesIO()
        total_bytes = 0
        archived_files: list[Path] = []
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            manifest_lines = [
                title_line,
                f"Job ID: {job_id}",
                f"Title: {title}",
                f"Status: {status}",
                f"Log directory: {log_dir}",
                f"Scope: {label}",
                "",
                "Files:",
            ]
            for path in files[:MAX_ARCHIVE_FILES]:
                size = path.stat().st_size
                if total_bytes + size > MAX_ARCHIVE_BYTES:
                    manifest_lines.append("- [stopped] archive size limit reached")
                    break
                total_bytes += size
                archived_files.append(path)
                relative = path.relative_to(log_dir)
                manifest_lines.append(f"- {relative}")
                archive.write(path, arcname=str(relative))
            archive.writestr("manifest.txt", "\n".join(manifest_lines) + "\n")

        if not archived_files:
            raise FileNotFoundError(f"no {label} artifacts could be archived")

        filename = f"moagent_{safe_slug(title or job_id, job_id)}_{job_id}_{label}.zip"
        return filename, buffer.getvalue()


class RequestHandler(BaseHTTPRequestHandler):
    server_version = SERVER_VERSION

    @property
    def app(self) -> GuiServer:
        return self.server.app  # type: ignore[attr-defined]

    def log_message(self, format: str, *args: Any) -> None:
        sys.stderr.write("[%s] %s\n" % (self.log_date_time_string(), format % args))

    def send_json(self, payload: Any, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_text(self, text: str, content_type: str = "text/plain; charset=utf-8", status: int = 200) -> None:
        body = text.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def send_bytes(self, body: bytes, filename: str, content_type: str = "application/zip") -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
        self.end_headers()
        self.wfile.write(body)

    def read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0"))
        if length > MAX_REQUEST_BYTES:
            raise ValueError("request body too large")
        raw = self.rfile.read(length) if length else b"{}"
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            if path == "/":
                self.serve_static("index.html")
            elif path.startswith("/static/"):
                self.serve_static(path.removeprefix("/static/"))
            elif path == "/api/status":
                self.send_json(self.app.status())
            elif path == "/api/jobs":
                self.send_json(self.app.list_jobs())
            elif path.startswith("/api/jobs/") and path.endswith("/download"):
                job_id = path.split("/")[-2]
                query = parse_qs(parsed.query)
                filename, body = self.app.download_job_archive(job_id, query.get("scope", ["markdown"])[0])
                self.send_bytes(body, filename)
            elif path.startswith("/api/jobs/"):
                job_id = path.split("/")[-1]
                self.send_json(self.app.get_job(job_id))
            elif path == "/api/artifact":
                query = parse_qs(parsed.query)
                self.send_json(self.app.read_artifact(query.get("path", [""])[0]))
            elif path == "/api/artifact/download":
                query = parse_qs(parsed.query)
                filename, content_type, body = self.app.download_artifact(query.get("path", [""])[0])
                self.send_bytes(body, filename, content_type)
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self.send_json({"error": str(exc)}, status=404)
        except FileNotFoundError as exc:
            self.send_json({"error": str(exc)}, status=404)
        except PermissionError as exc:
            self.send_json({"error": str(exc)}, status=403)
        except ValueError as exc:
            self.send_json({"error": str(exc)}, status=400)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=500)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            payload = self.read_json()
            if path == "/api/runs":
                self.send_json(self.app.create_run(payload), status=201)
            elif path == "/api/data/prepare":
                self.send_json(self.app.prepare_data(payload), status=201)
            elif path == "/api/uploads/expression":
                self.send_json(self.app.upload_expression(payload), status=201)
            elif path.startswith("/api/jobs/") and path.endswith("/stop"):
                job_id = path.split("/")[-2]
                self.send_json(self.app.stop_job(job_id))
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        except KeyError as exc:
            self.send_json({"error": str(exc)}, status=404)
        except Exception as exc:
            self.send_json({"error": str(exc)}, status=500)

    def serve_static(self, name: str) -> None:
        if name not in {"index.html", "styles.css", "app.js"}:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        package_files = resources.files("moagent").joinpath("gui_static")
        data = package_files.joinpath(name).read_bytes()
        content_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


class MoAgentGuiHTTPServer(ThreadingHTTPServer):
    app: GuiServer


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Start the local MoAgent GUI")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--base-dir", default=None)
    args = parser.parse_args(argv)

    repo_root = Path(args.base_dir).expanduser().resolve() if args.base_dir else project_root()
    server = MoAgentGuiHTTPServer((args.host, args.port), RequestHandler)
    server.app = GuiServer(repo_root)
    print(f"MoAgent GUI running at http://{args.host}:{args.port}")
    print(f"Repo root: {repo_root}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping MoAgent GUI")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
