"""YAML config + command-line overrides:  --set train.lr=1e-4 model.depth=12 method.sampler=euler"""
from __future__ import annotations

import copy
import re
from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    return apply_overrides(cfg, overrides or [])


_NUMBER = re.compile(r"[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?")


def parse_value(raw: str):
    """YAML value, except that '1e-4'-style numbers (strings to YAML 1.1 without a '.') become floats."""
    value = yaml.safe_load(raw)
    if isinstance(value, str) and _NUMBER.fullmatch(value.strip()):
        return float(value)
    return value


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"--set expects key=value: {item}")
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        if leaf not in node:
            print(f"[config] warning: adding new key '{key}' (check for typos)")
        node[leaf] = parse_value(raw)
    return cfg


def dump_config(cfg: dict, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
