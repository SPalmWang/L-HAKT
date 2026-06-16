import argparse
import copy
import os
import random
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch
import yaml


class ConfigError(ValueError):
    pass


def load_yaml(path: str | os.PathLike) -> Dict[str, Any]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ConfigError(f"YAML root must be a mapping: {path}")
    return data


def deep_update(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_update(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(path: str | os.PathLike) -> Dict[str, Any]:
    cfg = load_yaml(path)
    dataset_cfg = cfg.get("dataset_config")
    if dataset_cfg:
        base = load_yaml(dataset_cfg)
        cfg = deep_update(base, {k: v for k, v in cfg.items() if k != "dataset_config"})
    cfg = apply_open_source_defaults(cfg)
    validate_config(cfg)
    return cfg


def apply_open_source_defaults(cfg: Dict[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(cfg)
    if "training" not in out:
        return out
    defaults = {
        "enforce_paper_components": True,
        "use_hgru_output": True,
        "use_hgru_context": True,
        "graph_relation_aware": True,
        "use_history_features": True,
        "history_feature_mode": "enhanced",
        "precompute_history_features": True,
        "use_aux_gru": True,
        "use_concept_attention": True,
        "use_rasch_residual": True,
        "rasch_scale_init": 1.0,
        "init_rasch_difficulty_from_stats": True,
        "use_lightweight_skill_state": True,
        "precompute_skill_state_features": True,
        "use_target_history_attention": True,
        "use_source_embedding": True,
        "use_dynamic_skill_state": True,
        "use_dynamic_rasch_logit": True,
        "dynamic_rasch_scale": 2.0,
        "dynamic_logit_mode": "residual",
        "dynamic_use_graph_question": True,
        "dynamic_init_difficulty_from_stats": False,
        "use_start_token_input": True,
        "prior_scale_init": 0.3,
        "concept_prior_scale_init": 0.1,
        "use_synthetic_quality_weight": True,
        "quality_beta": 0.5,
        "quality_min_weight": 0.25,
        "quality_max_weight": 2.0,
        "quality_smoothing": 1.0,
        "random_train_crop": True,
        "random_crop_min_len": 50,
        "random_crop_prob": 0.5,
        "alpha_rank": 0.01,
        "rank_margin": 0.0,
        "rank_max_pairs": 4096,
        "grad_clip": 15.0,
    }
    out["training"] = deep_update(defaults, out["training"])
    return out


def validate_config(cfg: Dict[str, Any]) -> None:
    if "dataset" not in cfg:
        raise ConfigError("Missing required section: dataset")
    dataset = cfg["dataset"]
    for key in ("name", "raw_dir", "processed_dir"):
        if key not in dataset:
            raise ConfigError(f"Missing dataset.{key}")
    if "training" in cfg:
        required = ("seed", "batch_size", "epochs", "lr", "embed_dim", "hidden_dim", "device")
        for key in required:
            if key not in cfg["training"]:
                raise ConfigError(f"Missing training.{key}")


def ensure_dir(path: str | os.PathLike) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def dump_yaml(data: Dict[str, Any], path: str | os.PathLike) -> None:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def parse_config_arg(description: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="Path to YAML config.")
    return parser.parse_args()
