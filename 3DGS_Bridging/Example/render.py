"""Rendu avec gsplat (nécessite un GPU NVIDIA)."""
import torch
from gsplat import rasterization

from .scene import HAUTEUR, LARGEUR


def rendre(g, viewmat, K, device="cuda"):
    t = {k: torch.from_numpy(v).to(device) for k, v in g.items()}
    sortie, alpha, _ = rasterization(
        t["means"], t["quats"], t["scales"], t["opacities"], t["colors"],
        torch.from_numpy(viewmat)[None].to(device),
        torch.from_numpy(K)[None].to(device),
        LARGEUR, HAUTEUR, render_mode="RGB+ED",
    )
    rgb = sortie[0, ..., :3].clamp(0, 1).cpu().numpy()
    profondeur = sortie[0, ..., 3].cpu().numpy()
    return rgb, profondeur, alpha[0, ..., 0].cpu().numpy()
