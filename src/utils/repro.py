"""Reproducibility, hardware telemetry, and structured logging utilities."""

from __future__ import annotations

import datetime
import json
import os
import platform
import random
import sys
from pathlib import Path
from typing import Any, Dict, Union

import numpy as np
import torch


def ensure_dir(path: Union[str, Path]) -> Path:
    """Create directory (and parents) if it does not exist."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def set_seed(seed: int, deterministic_cudnn: bool = False) -> None:
    """Set Python, NumPy, and PyTorch random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic_cudnn:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    else:
        torch.backends.cudnn.benchmark = True


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Select CUDA if available and requested, otherwise CPU."""
    if prefer_cuda and torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")
        return torch.device("cuda")
    return torch.device("cpu")


def get_env_snapshot() -> Dict[str, Any]:
    """Collect software versions and hardware metadata required by the assignment."""
    info: Dict[str, Any] = {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "cpu_count": os.cpu_count(),
        "torch_version": torch.__version__,
        "numpy_version": np.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version() if torch.cuda.is_available() else None,
        "gpu_name": None,
        "gpu_vram_gb": None,
        "gpu_capability": None,
    }
    try:
        import scipy
        import torchvision

        info["torchvision_version"] = torchvision.__version__
        info["scipy_version"] = scipy.__version__
    except ImportError:
        pass

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info["gpu_name"] = props.name
        info["gpu_vram_gb"] = round(props.total_memory / (1024**3), 2)
        info["gpu_capability"] = f"{props.major}.{props.minor}"
    return info


def save_json(data: Any, path: Union[str, Path]) -> None:
    """Write JSON atomically with UTF-8 encoding."""
    p = Path(path)
    ensure_dir(p.parent)
    tmp = p.with_suffix(p.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    tmp.replace(p)


def load_json(path: Union[str, Path]) -> Any:
    """Read a JSON file."""
    with Path(path).open("r", encoding="utf-8") as f:
        return json.load(f)


def append_jsonl(record: Dict[str, Any], path: Union[str, Path]) -> None:
    """Append a single JSON object as one line to a JSONL log file."""
    p = Path(path)
    ensure_dir(p.parent)
    with p.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
