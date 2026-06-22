from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def _merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = deepcopy(base)
    for key, value in override.items():
        if key == "include":
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def load_config(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    with path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}
    include = cfg.get("include")
    if include:
        base = load_config(path.parent / include)
        cfg = _merge(base, cfg)
    cfg["_config_path"] = str(path)
    return cfg


def write_resolved_config(cfg: dict[str, Any], path: str | Path) -> None:
    cleaned = {k: v for k, v in cfg.items() if not k.startswith("_")}
    with Path(path).open("w", encoding="utf-8") as f:
        yaml.safe_dump(cleaned, f, sort_keys=False)
