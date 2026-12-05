"""Hardware-agnostic configuration loader with env-var path expansion."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_PATTERN = re.compile(r"\$\{([^}:]+)(?::-([^}]*))?\}")


def _expand_env_value(value: Any) -> Any:
    """Recursively expand `${VAR:-default}` patterns in strings, lists, and dicts."""
    if isinstance(value, str):
        def _replace(match: re.Match[str]) -> str:
            var_name = match.group(1)
            default_val = match.group(2) if match.group(2) is not None else ""
            return os.environ.get(var_name, default_val)

        return _ENV_PATTERN.sub(_replace, value)
    if isinstance(value, dict):
        return {k: _expand_env_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_expand_env_value(v) for v in value]
    return value


def resolve_path(path_str: str | Path, base_dir: Path = REPO_ROOT) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    path = Path(path_str).expanduser()
    return path if path.is_absolute() else (base_dir / path)


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, val in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(val, dict):
            merged[key] = _deep_merge(merged[key], val)
        else:
            merged[key] = val
    return merged


def load_config(
    config_path: str | Path = "configs/base.yaml",
    profile: str | None = None,
) -> dict[str, Any]:
    """Load YAML config (merged on top of base.yaml if another file is passed)
    and attach the selected hardware profile under `cfg["hardware"]`."""
    base_path = resolve_path("configs/base.yaml")
    with base_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    target_path = resolve_path(config_path)
    if target_path != base_path:
        with target_path.open("r", encoding="utf-8") as f:
            override = yaml.safe_load(f) or {}
        cfg = _deep_merge(cfg, override)

    cfg = _expand_env_value(cfg)

    profiles = cfg.get("hardware_profiles", {})
    selected_profile = profile or os.environ.get("HOI_HW_PROFILE") or cfg.get("default_profile", "local_3070")
    if selected_profile not in profiles:
        available = ", ".join(sorted(profiles.keys()))
        raise ValueError(f"Unknown hardware profile '{selected_profile}'. Available: {available}")

    cfg["selected_profile"] = selected_profile
    cfg["hardware"] = dict(profiles[selected_profile])

    # Resolve top-level project paths cleanly as Path objects (string-serializable helper available)
    paths = cfg.get("paths", {})
    dexycb_dir = resolve_path(paths.get("dexycb_dir", "dataset/dexycb"))
    cfg["resolved_paths"] = {
        "repo_root": REPO_ROOT,
        "dexycb_dir": dexycb_dir,
        "subject_dir": dexycb_dir / paths.get("subject_subdir", "20200709-subject-01"),
        "calibration_dir": dexycb_dir / paths.get("calibration_subdir", "calibration"),
        "models_dir": dexycb_dir / paths.get("models_subdir", "models"),
        "mano_dir": resolve_path(paths.get("mano_dir", "dataset/mano")),
        "hamer_ckpt_dir": resolve_path(paths.get("hamer_ckpt_dir", "checkpoints/hamer")),
        "splits_dir": resolve_path(paths.get("splits_dir", "configs/splits")),
        "output_dir": resolve_path(paths.get("output_dir", "checkpoints")),
    }
    return cfg
