"""
DTI Toolkit - Drug-Target Interaction prediction using DeepDTAGen.

This module provides binding affinity prediction between small molecule drugs
(SMILES) and protein targets (gene symbols) using the DeepDTAGen model.

This version integrates both the inference logic (running in Python 3.8)
and the external runner (imported in Python 3.11).
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import pickle
import subprocess
import sys
import tempfile
import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# Environment-specific dependencies are loaded lazily so CLI help and the main
# agent can import this module without initializing the optional ML stack.
torch = None
aiohttp = None
Data = None
DataLoader = None

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))


def _default_base_dir() -> str:
    env_value = os.environ.get("MOAGENT_BASE_DIR")
    if env_value:
        return os.path.abspath(os.path.expanduser(env_value))
    src_dir = os.path.dirname(PACKAGE_DIR)
    if os.path.basename(src_dir) == "src":
        return os.path.dirname(src_dir)
    return os.getcwd()


BASE_DIR = _default_base_dir()
DEEPDTAGEN_DIR = os.path.join(BASE_DIR, "external", "codes", "DeepDTAGen")
DEMO_REQUIRED_DIR = os.path.join(DEEPDTAGEN_DIR, "DEMO", "required_files_for_demo")

_demo_utils = None
_model_aff = None


def _ensure_aiohttp():
    global aiohttp
    if aiohttp is None:
        import aiohttp as _aiohttp

        aiohttp = _aiohttp
    return aiohttp


def _ensure_torch_geometric():
    global torch, Data, DataLoader
    if torch is None:
        import torch as _torch

        torch = _torch
    if Data is None or DataLoader is None:
        from torch_geometric.data import Data as _Data
        from torch_geometric.loader import DataLoader as _DataLoader

        Data = _Data
        DataLoader = _DataLoader
    return torch, Data, DataLoader


def _ensure_deepdtagen_paths() -> None:
    if os.path.isdir(DEEPDTAGEN_DIR) and DEEPDTAGEN_DIR not in sys.path:
        sys.path.insert(0, DEEPDTAGEN_DIR)
    if os.path.isdir(DEMO_REQUIRED_DIR) and DEMO_REQUIRED_DIR not in sys.path:
        sys.path.insert(0, DEMO_REQUIRED_DIR)


def _resolve_deepdtagen_assets_dir(base_dir: str, assets_dir: Optional[str]) -> str:
    if assets_dir:
        return assets_dir
    env_dir = os.environ.get("DEEPDTAGEN_ASSETS_DIR")
    if env_dir:
        return env_dir
    # Default to external/assets/DeepDTAGen
    return os.path.join(base_dir, "external", "assets", "DeepDTAGen")


def _lazy_import_demo_utils():
    global _demo_utils
    if _demo_utils is None:
        _ensure_deepdtagen_paths()
        try:
            _demo_utils = importlib.import_module("demo_utils")
        except Exception as exc:
            raise ImportError("Failed to import DeepDTAGen DEMO utilities") from exc
    return _demo_utils


def _lazy_import_model_aff():
    global _model_aff
    if _model_aff is None:
        _ensure_deepdtagen_paths()
        try:
            _model_aff = importlib.import_module("model_aff")
        except Exception as exc:
            raise ImportError("Failed to import DeepDTAGen DEMO model") from exc
    return _model_aff


# =============================================================================
# External Runner (Used by Main Agent)
# =============================================================================


@dataclass
class DTIExternalRunner:
    """Subprocess runner for DTI predictions in an isolated environment."""

    base_dir: str
    python_path: str
    script_path: str
    model_name: str = "bindingdb"
    device: str = "cpu"
    assets_dir: Optional[str] = None
    cache_dir: str = "/tmp"
    verbose: bool = False
    timeout: int = 600

    def predict(
        self,
        smiles: str,
        targets: List[str],
        compound_name: Optional[str] = None,
        true_targets: Optional[List[str]] = None,
        output_dir: Optional[str] = None,
        output_tag: Optional[str] = None,
    ) -> Tuple[Optional[Dict[str, float]], Optional[Dict[str, Any]]]:
        if not smiles or not targets:
            return None, None

        unique_targets = [t for t in dict.fromkeys(targets) if t]
        payload = {
            smiles: {
                "name": compound_name or "query",
                "true_target": true_targets or [],
                "explored_targets": unique_targets,
            }
        }

        cache_dir = self.cache_dir or os.path.join(self.base_dir, "cache")
        os.makedirs(cache_dir, exist_ok=True)
        input_fd, input_path = tempfile.mkstemp(
            prefix="dti_input_", suffix=".json", dir=cache_dir
        )
        try:
            with os.fdopen(input_fd, "w") as f:
                json.dump(payload, f, indent=2)

            output_path = None
            if output_dir and output_tag:
                os.makedirs(output_dir, exist_ok=True)
                output_path = os.path.join(
                    output_dir, f"dti_predictions_{output_tag}.json"
                )

            cmd = [
                self.python_path,
                self.script_path,
                "--base_dir",
                self.base_dir,
                "--input_json",
                input_path,
                "--model",
                self.model_name,
                "--device",
                self.device,
            ]
            if self.assets_dir:
                cmd.extend(["--assets_dir", self.assets_dir])
            if output_path:
                cmd.extend(["--output_json", output_path])
            if self.verbose:
                cmd.append("--verbose")

            env = os.environ.copy()
            env["PYTHONDONTWRITEBYTECODE"] = "1"
            if not self.verbose:
                env["PYTHONWARNINGS"] = "ignore"

            result = subprocess.run(
                cmd,
                cwd=self.base_dir,
                capture_output=True,
                text=True,
                timeout=self.timeout,
                env=env,
            )
        finally:
            try:
                os.remove(input_path)
            except OSError:
                pass

        if result.returncode != 0:
            stderr = (result.stderr or "").strip()
            stdout = (result.stdout or "").strip()
            detail = stderr or stdout or "Unknown error"
            raise RuntimeError(f"DTI subprocess failed: {detail}")

        if self.verbose and result.stderr:
            print(result.stderr, file=sys.stderr)

        stdout = (result.stdout or "").strip()
        if not stdout:
            return None, None

        try:
            # Try to find the JSON object in case of polluted stdout
            start_idx = stdout.find('{')
            end_idx = stdout.rfind('}')
            if start_idx != -1 and end_idx != -1:
                json_str = stdout[start_idx : end_idx + 1]
                response = json.loads(json_str)
            else:
                response = json.loads(stdout)
        except json.JSONDecodeError as exc:
            raise ValueError(
                f"DTI subprocess returned invalid JSON: {exc}\nStdout: {stdout}"
            ) from exc

        predictions = _extract_predictions_from_payload(response, smiles)
        return predictions, response


def _extract_predictions_from_payload(
    response: Dict[str, Any], smiles: str
) -> Optional[Dict[str, float]]:
    """Helper to extract predictions from the subprocess JSON response."""
    predictions = response.get("predictions")
    if not isinstance(predictions, dict):
        return None

    entry = predictions.get(smiles)
    if not isinstance(entry, dict):
        return None

    targets = entry.get("explored_targets")
    if not isinstance(targets, dict):
        return None

    return {t: float(v) for t, v in targets.items() if v is not None}


# =============================================================================
# Input Data Classes
# =============================================================================


@dataclass
class DTIPair:
    """A single drug-target pair for prediction."""

    smiles: str
    target: str
    compound_name: Optional[str] = None
    true_targets: Optional[List[str]] = None


@dataclass
class DTIPredictionInput:
    """Input container for DTI predictions with flexible factory methods."""

    pairs: List[DTIPair]

    @classmethod
    def from_smiles_targets(
        cls,
        smiles: str,
        targets: List[str],
        name: Optional[str] = None,
        true_targets: Optional[List[str]] = None,
    ) -> "DTIPredictionInput":
        unique_targets = list(dict.fromkeys(targets))
        pairs = [
            DTIPair(
                smiles=smiles,
                target=t,
                compound_name=name,
                true_targets=true_targets,
            )
            for t in unique_targets
        ]
        return cls(pairs=pairs)

    @classmethod
    def from_protein_dict(
        cls,
        protein_dict: Dict[str, Dict[str, Any]],
    ) -> "DTIPredictionInput":
        pairs: List[DTIPair] = []
        for smiles, info in protein_dict.items():
            compound_name = info.get("name")
            true_targets = info.get("true_target") or info.get("true_targets")
            explored_targets = info.get("explored_targets", [])
            for target in explored_targets:
                pairs.append(
                    DTIPair(
                        smiles=smiles,
                        target=target,
                        compound_name=compound_name,
                        true_targets=true_targets,
                    )
                )
        return cls(pairs=pairs)

    @classmethod
    def from_json_file(cls, path: str) -> "DTIPredictionInput":
        with open(path, "r") as f:
            protein_dict = json.load(f)
        return cls.from_protein_dict(protein_dict)

    def __len__(self) -> int:
        return len(self.pairs)

    def get_unique_targets(self) -> List[str]:
        return list(dict.fromkeys(p.target for p in self.pairs))

    def get_unique_smiles(self) -> List[str]:
        return list(dict.fromkeys(p.smiles for p in self.pairs))


# =============================================================================
# Result Data Classes
# =============================================================================


@dataclass
class PairPredictionResult:
    """Prediction result for a single drug-target pair."""

    smiles: str
    target: str
    affinity: Optional[float] = None
    error: Optional[str] = None
    compound_name: Optional[str] = None
    true_targets: Optional[List[str]] = None

    @property
    def success(self) -> bool:
        return self.affinity is not None


@dataclass
class BatchPredictionResult:
    """Result of batch prediction over multiple compound-target pairs."""

    results: List[PairPredictionResult] = field(default_factory=list)

    @property
    def total_pairs(self) -> int:
        return len(self.results)

    @property
    def successful_predictions(self) -> int:
        return sum(1 for r in self.results if r.success)

    @property
    def failed_predictions(self) -> int:
        return sum(1 for r in self.results if not r.success)

    @property
    def success_rate(self) -> float:
        if self.total_pairs == 0:
            return 0.0
        return self.successful_predictions / self.total_pairs

    def get_predictions_dict(self, smiles: Optional[str] = None) -> Dict[str, float]:
        results_to_use = self.results
        if smiles is not None:
            results_to_use = [r for r in self.results if r.smiles == smiles]
        return {
            r.target: float(r.affinity)
            for r in results_to_use
            if r.success and r.affinity is not None
        }

    def get_errors_dict(self, smiles: Optional[str] = None) -> Dict[str, str]:
        results_to_use = self.results
        if smiles is not None:
            results_to_use = [r for r in self.results if r.smiles == smiles]
        return {
            r.target: str(r.error)
            for r in results_to_use
            if not r.success and r.error is not None
        }

    def get_failure_reasons(self) -> Dict[str, int]:
        reasons: Dict[str, int] = {}
        for r in self.results:
            if not r.success and r.error:
                reasons[r.error] = reasons.get(r.error, 0) + 1
        return reasons

    def to_dict(self) -> Dict[str, Any]:
        by_smiles: Dict[str, Dict[str, Any]] = {}
        for r in self.results:
            if r.smiles not in by_smiles:
                by_smiles[r.smiles] = {
                    "name": r.compound_name or "unknown",
                    "true_target": r.true_targets or [],
                    "explored_targets": {},
                }
            by_smiles[r.smiles]["explored_targets"][r.target] = r.affinity

        return {
            "predictions": by_smiles,
            "summary": {
                "total_pairs": self.total_pairs,
                "successful_predictions": self.successful_predictions,
                "failed_predictions": self.failed_predictions,
                "success_rate": f"{self.success_rate * 100:.1f}%",
                "failure_reasons": self.get_failure_reasons(),
            },
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent, ensure_ascii=False)


# =============================================================================
# Async UniProt API Client
# =============================================================================


class AsyncUniProtClient:
    """Async client for fetching protein sequences from UniProt API."""

    UNIPROT_API_URL = "https://rest.uniprot.org/uniprotkb/search"

    def __init__(
        self,
        cache_path: Optional[str] = None,
        timeout: int = 30,
        max_concurrent: int = 10,
    ):
        self.cache_path = cache_path
        self.timeout = timeout
        self.max_concurrent = max_concurrent
        self._cache: Dict[str, Optional[str]] = {}
        self._load_cache()

    def _load_cache(self):
        if self.cache_path and os.path.exists(self.cache_path):
            try:
                with open(self.cache_path, "r") as f:
                    self._cache = json.load(f)
            except (json.JSONDecodeError, IOError):
                self._cache = {}

    def _save_cache(self):
        if self.cache_path:
            os.makedirs(os.path.dirname(self.cache_path) or ".", exist_ok=True)
            try:
                with open(self.cache_path, "w") as f:
                    json.dump(self._cache, f, indent=2, ensure_ascii=False)
            except IOError:
                pass

    async def _fetch_single(
        self, session, gene_symbol: str
    ) -> Tuple[str, Optional[str]]:
        symbol = gene_symbol.upper()
        if symbol in self._cache:
            return gene_symbol, self._cache[symbol]

        params = {
            "query": f"gene_exact:{symbol} AND reviewed:true",
            "format": "json",
            "fields": "sequence",
            "size": 1,
        }

        try:
            async with session.get(self.UNIPROT_API_URL, params=params) as response:
                if response.status != 200:
                    self._cache[symbol] = None
                    return gene_symbol, None

                data = await response.json()
                results = data.get("results", [])
                if not results:
                    self._cache[symbol] = None
                    return gene_symbol, None

                sequence = (
                    results[0].get("sequence", {}).get("value") if results else None
                )
                self._cache[symbol] = sequence
                return gene_symbol, sequence
        except Exception:
            return gene_symbol, None

    async def fetch_sequences(
        self, gene_symbols: List[str]
    ) -> Dict[str, Optional[str]]:
        results: Dict[str, Optional[str]] = {}
        to_fetch = []

        for gene in gene_symbols:
            key = gene.upper()
            if key in self._cache:
                results[gene] = self._cache[key]
            else:
                to_fetch.append(gene)

        if not to_fetch:
            return {g: results.get(g, self._cache.get(g.upper())) for g in gene_symbols}

        aiohttp_mod = _ensure_aiohttp()

        timeout = aiohttp_mod.ClientTimeout(total=self.timeout)
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async with aiohttp_mod.ClientSession(timeout=timeout) as session:

            async def fetch_with_semaphore(gene: str):
                async with semaphore:
                    return await self._fetch_single(session, gene)

            tasks = [fetch_with_semaphore(g) for g in to_fetch]
            fetched = await asyncio.gather(*tasks)

            for gene, seq in fetched:
                results[gene] = seq

        self._save_cache()
        return {g: results.get(g, self._cache.get(g.upper())) for g in gene_symbols}

    def fetch_sequences_sync(self, gene_symbols: List[str]) -> Dict[str, Optional[str]]:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None

        if loop and loop.is_running():
            import concurrent.futures

            with concurrent.futures.ThreadPoolExecutor() as executor:
                future = executor.submit(
                    lambda: asyncio.run(self.fetch_sequences(gene_symbols))
                )
                return future.result()
        return asyncio.run(self.fetch_sequences(gene_symbols))


# =============================================================================
# DeepDTAGen Toolkit
# =============================================================================


class DeepDTAGenToolkit:
    """Drug-Target Interaction prediction using DeepDTAGen."""

    AVAILABLE_MODELS = ["bindingdb", "davis", "kiba"]

    def __init__(
        self,
        base_dir: str,
        model_name: str = "bindingdb",
        device: str = "cpu",
        assets_dir: Optional[str] = None,
        sequence_cache_path: Optional[str] = None,
    ):
        self.base_dir = base_dir
        self.model_name = model_name
        self.device_name = device

        self.deepdtagen_dir = os.path.join(base_dir, "external", "codes", "DeepDTAGen")
        global DEEPDTAGEN_DIR, DEMO_REQUIRED_DIR
        DEEPDTAGEN_DIR = self.deepdtagen_dir
        DEMO_REQUIRED_DIR = os.path.join(DEEPDTAGEN_DIR, "DEMO", "required_files_for_demo")
        self.assets_dir = _resolve_deepdtagen_assets_dir(base_dir, assets_dir)
        self.model_path = os.path.join(
            self.assets_dir, "models", f"deepdtagen_model_{model_name}.pth"
        )
        tokenizer_dir = os.path.join(self.assets_dir, "tokenizers")
        tokenizer_path = os.path.join(tokenizer_dir, f"{model_name}_tokenizer.pkl")
        if not os.path.exists(tokenizer_path):
            tokenizer_dir = os.path.join(self.assets_dir, "data")
            tokenizer_path = os.path.join(tokenizer_dir, f"{model_name}_tokenizer.pkl")
        self.tokenizer_path = tokenizer_path

        if sequence_cache_path is None:
            cache_dir = os.path.join(base_dir, "cache")
            sequence_cache_path = os.path.join(cache_dir, "uniprot_sequences.json")
        self.sequence_cache_path = sequence_cache_path

        self._model = None
        self._tokenizer = None
        self._device = None
        self._uniprot_client = None

        if not os.path.exists(self.model_path):
            warnings.warn(
                f"DeepDTAGen model not found at {self.model_path}. "
                "DTI predictions will not be available."
            )

    @property
    def uniprot_client(self) -> AsyncUniProtClient:
        if self._uniprot_client is None:
            self._uniprot_client = AsyncUniProtClient(
                cache_path=self.sequence_cache_path,
                max_concurrent=10,
            )
        return self._uniprot_client

    def _load_model(self):
        if self._model is not None:
            return

        _ensure_torch_geometric()

        _ensure_deepdtagen_paths()

        if self.device_name == "cuda" and torch.cuda.is_available():
            self._device = torch.device("cuda")
        else:
            self._device = torch.device("cpu")

        if not os.path.exists(self.tokenizer_path):
            raise FileNotFoundError(f"Tokenizer not found: {self.tokenizer_path}")

        with open(self.tokenizer_path, "rb") as f:
            self._tokenizer = pickle.load(f)

        model_aff = _lazy_import_model_aff()
        self._model = model_aff.DeepDTAGen(self._tokenizer)
        self._model.load_state_dict(
            torch.load(self.model_path, map_location=self._device), strict=True
        )
        self._model.to(self._device)
        self._model.eval()

    def is_available(self) -> bool:
        return os.path.exists(self.model_path) and os.path.exists(self.tokenizer_path)

    def predict(
        self,
        input: DTIPredictionInput,
        batch_size: int = 64,
        num_workers: int = 0,
        verbose: bool = False,
        progress_label: Optional[str] = None,
        progress_every_batches: int = 0,
    ) -> BatchPredictionResult:
        if not self.is_available():
            return BatchPredictionResult(
                results=[
                    PairPredictionResult(
                        smiles=p.smiles,
                        target=p.target,
                        error="DTI model not available",
                        compound_name=p.compound_name,
                        true_targets=p.true_targets,
                    )
                    for p in input.pairs
                ]
            )

        if len(input) == 0:
            return BatchPredictionResult(results=[])

        try:
            self._load_model()
        except Exception as e:
            return BatchPredictionResult(
                results=[
                    PairPredictionResult(
                        smiles=p.smiles,
                        target=p.target,
                        error=f"Model loading failed: {str(e)}",
                        compound_name=p.compound_name,
                        true_targets=p.true_targets,
                    )
                    for p in input.pairs
                ]
            )

        _ensure_torch_geometric()

        demo_utils = _lazy_import_demo_utils()

        if verbose:
            print(
                f"Fetching sequences for {len(input.get_unique_targets())} unique targets...",
                file=sys.stderr
            )

        unique_targets = input.get_unique_targets()
        sequences = self.uniprot_client.fetch_sequences_sync(unique_targets)

        if verbose:
            found = sum(1 for s in sequences.values() if s is not None)
            print(f"  Found sequences for {found}/{len(unique_targets)} targets", file=sys.stderr)

        results: List[Optional[PairPredictionResult]] = [None] * len(input.pairs)
        data_list = []
        data_indices: List[int] = []
        smiles_graph_cache: Dict[str, Tuple] = {}

        for idx, pair in enumerate(input.pairs):
            seq = sequences.get(pair.target)
            if seq is None:
                results[idx] = PairPredictionResult(
                    smiles=pair.smiles,
                    target=pair.target,
                    error="Protein sequence not found in UniProt",
                    compound_name=pair.compound_name,
                    true_targets=pair.true_targets,
                )
                continue

            try:
                if pair.smiles in smiles_graph_cache:
                    c_size, features, edge_index, edge_feats = smiles_graph_cache[
                        pair.smiles
                    ]
                else:
                    c_size, features, edge_index, edge_feats = (
                        demo_utils.smile_to_graph(pair.smiles)
                    )
                    smiles_graph_cache[pair.smiles] = (
                        c_size,
                        features,
                        edge_index,
                        edge_feats,
                    )
            except Exception as exc:
                results[idx] = PairPredictionResult(
                    smiles=pair.smiles,
                    target=pair.target,
                    error=f"Invalid SMILES: {exc}",
                    compound_name=pair.compound_name,
                    true_targets=pair.true_targets,
                )
                continue

            try:
                target_encoding = demo_utils.seq_cat(seq)
            except Exception as exc:
                results[idx] = PairPredictionResult(
                    smiles=pair.smiles,
                    target=pair.target,
                    error=f"Protein encoding failed: {exc}",
                    compound_name=pair.compound_name,
                    true_targets=pair.true_targets,
                )
                continue

            edge_index_tensor = (
                torch.tensor(edge_index, dtype=torch.long).t().contiguous()
            )
            if edge_index_tensor.numel() == 0:
                edge_index_tensor = torch.zeros((2, 0), dtype=torch.long)

            # Use as_tensor to avoid warnings and unnecessary copies
            edge_attr_tensor = torch.as_tensor(edge_feats, dtype=torch.float)
            if edge_attr_tensor.numel() == 0:
                edge_attr_tensor = torch.zeros((0, 5), dtype=torch.float)

            data = Data(
                x=torch.as_tensor(features, dtype=torch.float),
                edge_index=edge_index_tensor,
                edge_attr=edge_attr_tensor,
                y=torch.tensor([0.0], dtype=torch.float),
            )
            target_tensor = torch.as_tensor(target_encoding, dtype=torch.long)
            if target_tensor.ndim == 1:
                target_tensor = target_tensor.unsqueeze(0)
            data.target = target_tensor
            data.__setitem__("c_size", torch.tensor([c_size], dtype=torch.long))

            data_list.append(data)
            data_indices.append(idx)

        if not data_list:
            return BatchPredictionResult(results=[r for r in results if r is not None])

        if verbose:
            prepared = sum(1 for r in results if r is None)
            print(f"  Prepared {prepared} pairs for inference", file=sys.stderr)

        dataloader = DataLoader(
            data_list,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )

        if self._model is None:
            raise RuntimeError("Model not loaded")

        pred_offset = 0
        total_batches = (len(data_list) + batch_size - 1) // batch_size
        progress_started = time.monotonic()
        with torch.no_grad():
            for batch_index, batch in enumerate(dataloader, start=1):
                batch = batch.to(self._device)
                preds = self._model(batch)
                preds = preds.cpu().numpy().flatten()

                for pred in preds:
                    result_idx = data_indices[pred_offset]
                    pair = input.pairs[result_idx]
                    results[result_idx] = PairPredictionResult(
                        smiles=pair.smiles,
                        target=pair.target,
                        affinity=float(pred),
                        compound_name=pair.compound_name,
                        true_targets=pair.true_targets,
                    )
                    pred_offset += 1

                if progress_label and progress_every_batches > 0:
                    if batch_index % progress_every_batches == 0 or batch_index == total_batches:
                        elapsed = time.monotonic() - progress_started
                        rate = pred_offset / elapsed if elapsed > 0 else 0.0
                        remaining = len(data_list) - pred_offset
                        eta = remaining / rate if rate > 0 else 0.0
                        percent = 100.0 * pred_offset / float(len(data_list))
                        print(
                            f"{progress_label}: inference batch "
                            f"{batch_index}/{total_batches}, pairs "
                            f"{pred_offset}/{len(data_list)} ({percent:.1f}%), "
                            f"elapsed={elapsed:.1f}s, eta={eta:.1f}s",
                            flush=True,
                        )

        for idx, existing in enumerate(results):
            if existing is None:
                pair = input.pairs[idx]
                results[idx] = PairPredictionResult(
                    smiles=pair.smiles,
                    target=pair.target,
                    error="Prediction mapping failed",
                    compound_name=pair.compound_name,
                    true_targets=pair.true_targets,
                )

        if verbose:
            success_count = sum(1 for r in results if r and r.success)
            print(f"Completed: {success_count}/{len(results)} successful predictions", file=sys.stderr)

        return BatchPredictionResult(results=[r for r in results if r is not None])


# =============================================================================
# CLI
# =============================================================================


def _build_cli_payload(result: BatchPredictionResult) -> Dict[str, Any]:
    predictions: Dict[str, Dict[str, Any]] = {}
    errors: Dict[str, Dict[str, str]] = {}

    for r in result.results:
        if r.success:
            entry = predictions.setdefault(
                r.smiles,
                {
                    "name": r.compound_name or "unknown",
                    "true_target": r.true_targets or [],
                    "explored_targets": {},
                },
            )
            entry["explored_targets"][r.target] = float(r.affinity)
        else:
            errors.setdefault(r.smiles, {})[r.target] = r.error or "unknown"

    return {
        "predictions": predictions,
        "errors": errors,
        "summary": {
            "total_pairs": result.total_pairs,
            "successful_predictions": result.successful_predictions,
            "failed_predictions": result.failed_predictions,
            "success_rate": f"{result.success_rate * 100:.1f}%",
            "failure_reasons": result.get_failure_reasons(),
        },
    }


def _run_cli() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Run DeepDTAGen DTI predictions.")
    parser.add_argument(
        "--base_dir",
        type=str,
        default=None,
        help="Project data/work directory. Defaults to MOAGENT_BASE_DIR or the current checkout.",
    )
    parser.add_argument("--input_json", required=True, help="Path to protein_dict JSON")
    parser.add_argument(
        "--model",
        type=str,
        default="bindingdb",
        choices=DeepDTAGenToolkit.AVAILABLE_MODELS,
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        choices=["cpu", "cuda"],
    )
    parser.add_argument("--assets_dir", type=str, default=None)
    parser.add_argument("--sequence_cache", type=str, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--output_json", type=str, default=None)
    args = parser.parse_args()

    # Suppress common warnings to avoid polluting stdout
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=FutureWarning)

    if not args.verbose:
        warnings.filterwarnings("ignore")

    base_dir = os.path.abspath(os.path.expanduser(args.base_dir)) if args.base_dir else BASE_DIR
    toolkit = DeepDTAGenToolkit(
        base_dir=base_dir,
        model_name=args.model,
        device=args.device,
        assets_dir=args.assets_dir,
        sequence_cache_path=args.sequence_cache,
    )
    inputs = DTIPredictionInput.from_json_file(args.input_json)

    if args.verbose:
        result = toolkit.predict(
            inputs,
            batch_size=args.batch_size,
            verbose=True,
        )
    else:
        import contextlib
        import io

        with contextlib.redirect_stdout(io.StringIO()):
            result = toolkit.predict(
                inputs,
                batch_size=args.batch_size,
                verbose=False,
            )

    payload = _build_cli_payload(result)

    if args.output_json:
        with open(args.output_json, "w") as f:
            json.dump(payload, f, indent=2, ensure_ascii=False)

    print(json.dumps(payload, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(_run_cli())
