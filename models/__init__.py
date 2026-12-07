from .dit import DiT
from .unet import UNet
from .vae import LatentVAE

MODELS = {"vae": LatentVAE, "unet": UNet, "dit": DiT}


def build_model(cfg: dict):
    cfg = dict(cfg)
    name = cfg.pop("name")
    return MODELS[name](**cfg)
