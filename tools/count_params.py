"""Check a config's model parameter count and NFE before training.

    python tools/count_params.py configs/vae.yaml configs/diffusion.yaml configs/flow.yaml
    python tools/count_params.py configs/flow.yaml --set model.depth=11
"""
import argparse

import _bootstrap  # noqa: F401

from common.budget import NFE_CAPS, PARAM_CAPS, count_params
from common.config import load_config
from methods import build_method
from models import build_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("configs", nargs="+")
    ap.add_argument("--set", nargs="*", default=[])
    args = ap.parse_args()
    for path in args.configs:
        cfg = load_config(path, args.set)
        kind = cfg["kind"]
        n = count_params(build_model(cfg["model"]))
        nfe = build_method(kind, cfg["method"]).nfe
        ok = n <= PARAM_CAPS[kind] and nfe <= NFE_CAPS[kind]
        print(f"{path:28s} {kind:9s} params {n / 1e6:7.2f}M / {PARAM_CAPS[kind] / 1e6:.0f}M   "
              f"NFE {nfe:2d} / {NFE_CAPS[kind]:2d}   {'OK' if ok else '*** OVER BUDGET ***'}")


if __name__ == "__main__":
    main()
