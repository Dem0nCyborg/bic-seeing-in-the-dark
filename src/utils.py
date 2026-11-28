"""Shared helpers: seeding, config loading, run directories, CSV writing, git info.

Plan references: §2.2 (seeds and determinism), §3.2 (identifiers), §3.5 (run dirs).
"""
from __future__ import annotations

import copy
import csv
import math
import os
import platform
import random
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_DIR = REPO_ROOT / "configs"
RUNS_DIR = REPO_ROOT / "runs"
RESULTS_DIR = REPO_ROOT / "results"

# Allowed identifiers (plan §3.2)
DATASETS = ("mnist", "fmnist", "cifar10g")
PIPELINES = tuple(f"P{i}" for i in range(1, 9))
NORM_MODES = ("fixed", "global", "local")
ENCODINGS = ("rate", "latency", "none")
MODELS = ("snn", "cnn")
SIGMA_READ = (0, 1)


# --------------------------------------------------------------------------- seeding
def set_seed(seed: int) -> None:
    """Seed Python, NumPy, PyTorch and CUDA; disable cuDNN autotuning (plan §2.2)."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


# --------------------------------------------------------------------------- configs
def load_yaml(path: str | os.PathLike) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def deep_merge(base: Mapping, override: Mapping) -> dict:
    """Recursively merge ``override`` into a copy of ``base`` (override wins)."""
    out = copy.deepcopy(dict(base))
    for key, value in override.items():
        if key in out and isinstance(out[key], Mapping) and isinstance(value, Mapping):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(
    dataset: str,
    pipeline: str,
    overrides: Mapping | None = None,
    config_dir: str | os.PathLike | None = None,
) -> dict:
    """Merge base.yaml + datasets/{dataset}.yaml + pipelines/{pipeline}.yaml (+ overrides).

    The retina parameters are attached under the ``retina`` key. When the track is
    ``compressed`` the dataset's ``max_epochs_compressed`` (if any) replaces ``max_epochs``.
    """
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}; allowed: {DATASETS}")
    if pipeline not in PIPELINES:
        raise ValueError(f"unknown pipeline {pipeline!r}; allowed: {PIPELINES}")
    cdir = Path(config_dir) if config_dir is not None else CONFIG_DIR

    cfg = load_yaml(cdir / "base.yaml")
    cfg = deep_merge(cfg, load_yaml(cdir / "datasets" / f"{dataset}.yaml"))
    cfg = deep_merge(cfg, load_yaml(cdir / "pipelines" / f"{pipeline}.yaml"))
    cfg["retina"] = load_yaml(cdir / "retina.yaml")
    if overrides:
        cfg = deep_merge(cfg, overrides)

    training = cfg.setdefault("training", {})
    if cfg.get("track") == "compressed" and "max_epochs_compressed" in training:
        training["max_epochs"] = training["max_epochs_compressed"]
    training.pop("max_epochs_compressed", None)
    return cfg


def save_yaml(data: Mapping, path: str | os.PathLike) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(_yaml_safe(data), f, sort_keys=False)


def _yaml_safe(obj: Any) -> Any:
    """Convert numpy scalars / tuples / Paths so yaml.safe_dump accepts them."""
    if isinstance(obj, Mapping):
        return {str(k): _yaml_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_yaml_safe(v) for v in obj]
    if isinstance(obj, np.generic):
        return obj.item()
    if isinstance(obj, Path):
        return str(obj)
    return obj


# --------------------------------------------------------------------------- run dirs
def make_run_id(
    dataset: str, pipeline: str, seed: int, T: int | None = None, protocol_b: bool = False
) -> str:
    """``{dataset}_{pipeline}_s{seed}``; stretch: ``_T{T}_`` or ``B`` suffix (plan §3.2)."""
    if dataset not in DATASETS:
        raise ValueError(f"unknown dataset {dataset!r}")
    if pipeline not in PIPELINES:
        raise ValueError(f"unknown pipeline {pipeline!r}")
    if T is not None and protocol_b:
        raise ValueError("T sweep and Protocol B run ids are not combined")
    if T is not None:
        return f"{dataset}_{pipeline}_T{int(T)}_s{int(seed)}"
    if protocol_b:
        return f"{dataset}_{pipeline}B_s{int(seed)}"
    return f"{dataset}_{pipeline}_s{int(seed)}"


def make_run_dir(run_id: str, root: str | os.PathLike | None = None) -> Path:
    path = (Path(root) if root is not None else RUNS_DIR) / run_id
    path.mkdir(parents=True, exist_ok=True)
    return path


# --------------------------------------------------------------------------- CSV
def write_csv(
    path: str | os.PathLike,
    rows: Iterable[Mapping[str, Any]],
    columns: Sequence[str],
    append: bool = False,
) -> None:
    """Write rows with an exact column order. Missing keys become empty cells;
    unknown keys raise, so schema drift is caught early. ``None`` and NaN become ''."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not (append and path.exists() and path.stat().st_size > 0)
    with open(path, "a" if append else "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if write_header:
            writer.writerow(columns)
        for row in rows:
            extra = set(row) - set(columns)
            if extra:
                raise KeyError(f"columns not in schema: {sorted(extra)}")
            writer.writerow([_csv_cell(row.get(c)) for c in columns])


def _csv_cell(v: Any) -> Any:
    if v is None:
        return ""
    if isinstance(v, float) and math.isnan(v):
        return ""
    if isinstance(v, np.generic):
        return v.item()
    return v


# --------------------------------------------------------------------------- git / env
def git_hash(short: bool = False) -> str:
    """Current commit hash, with ``-dirty`` if there are uncommitted changes; 'unknown' outside git.

    If the ``git`` program cannot run (e.g. on some cluster compute nodes), the hash is read
    directly from ``.git`` (HEAD, refs, packed-refs) and ``-nodirtycheck`` is appended, because
    uncommitted changes cannot be detected without git."""
    try:
        args = ["git", "rev-parse", "--short" if short else "--verify", "HEAD"]
        h = subprocess.run(args, cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=REPO_ROOT, capture_output=True, text=True, check=True,
        ).stdout.strip()
        return f"{h}-dirty" if dirty else h
    except (OSError, subprocess.CalledProcessError):
        h = git_hash_from_files()
        if h is None:
            return "unknown"
        return f"{h[:7] if short else h}-nodirtycheck"


def git_hash_from_files(repo: str | os.PathLike | None = None) -> str | None:
    """Commit hash of HEAD read from the .git directory without running git (None if not found)."""
    gdir = Path(repo) if repo is not None else REPO_ROOT
    gdir = gdir / ".git"
    try:
        if gdir.is_file():  # worktree / submodule: "gitdir: <path>"
            gdir = (gdir.parent / gdir.read_text().split(":", 1)[1].strip()).resolve()
        head = (gdir / "HEAD").read_text().strip()
        if not head.startswith("ref:"):
            return head if len(head) == 40 else None
        ref = head.split(":", 1)[1].strip()
        ref_file = gdir / ref
        if ref_file.exists():
            return ref_file.read_text().strip()
        packed = gdir / "packed-refs"
        if packed.exists():
            for line in packed.read_text().splitlines():
                parts = line.strip().split(" ")
                if len(parts) == 2 and parts[1] == ref:
                    return parts[0]
    except OSError:
        return None
    return None


def env_versions() -> dict[str, str]:
    """Versions of the pinned packages, for config.yaml and check_env.py."""
    from importlib import metadata

    out = {"python": platform.python_version(), "platform": platform.platform()}
    for pkg in ("torch", "torchvision", "snntorch", "numpy", "scipy", "pandas",
                "matplotlib", "seaborn", "pyyaml", "pytest"):
        try:
            out[pkg] = metadata.version(pkg)
        except metadata.PackageNotFoundError:
            out[pkg] = "not installed"
    return out


def python_ok() -> bool:
    return sys.version_info[:2] >= (3, 12)
