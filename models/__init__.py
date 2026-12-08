from .dit import DiT
from .hvae import HierarchicalLatentVAE
from .tdvae import TopDownLatentVAE
from .unet import UNet
from .vae import LatentVAE

MODELS = {"vae": LatentVAE, "hvae": HierarchicalLatentVAE, "tdvae": TopDownLatentVAE, "unet": UNet, "dit": DiT}


def build_model(cfg: dict):
    cfg = dict(cfg)
    name = cfg.pop("name")
    return MODELS[name](**cfg)
