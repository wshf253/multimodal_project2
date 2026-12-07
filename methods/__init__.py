from .diffusion import DiffusionMethod
from .flow import FlowMethod
from .vae import VAEMethod

METHODS = {"vae": VAEMethod, "diffusion": DiffusionMethod, "flow": FlowMethod}


def build_method(kind: str, cfg: dict):
    return METHODS[kind](**cfg)
