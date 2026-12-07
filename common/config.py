"""YAML 설정 + 명령줄 덮어쓰기:  --set train.lr=1e-4 model.depth=12 method.sampler=euler"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml


def load_config(path: str | Path, overrides: list[str] | None = None) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    return apply_overrides(cfg, overrides or [])


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    cfg = copy.deepcopy(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"--set 형식은 key=value 입니다: {item}")
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        if leaf not in node:
            print(f"[config] 경고: 새 키 '{key}' 를 추가합니다 (오타가 아닌지 확인하세요)")
        node[leaf] = yaml.safe_load(raw)
    return cfg


def dump_config(cfg: dict, path: str | Path) -> None:
    Path(path).write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
