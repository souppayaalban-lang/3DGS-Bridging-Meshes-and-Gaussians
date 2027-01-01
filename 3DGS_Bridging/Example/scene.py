"""Scène de test : 10 Gaussiennes placées à la main et une caméra OpenCV.

Convention (celle de gsplat) : X à droite, Y en bas, Z vers l'avant.
"""
import numpy as np

LARGEUR, HAUTEUR, FOCALE = 640, 480, 500.0


def scene_test():
    # (x, y, z), (r, g, b)
    points = [
        ((-1.2, -0.7, 0), (1, 0, 0)),  # rouge, en haut à gauche
        ((-0.4, -0.7, 0), (0, 1, 0)),
        ((0.4, -0.7, 0), (0, 0, 1)),
        ((1.2, -0.7, 0), (1, 1, 0)),
        ((-0.8, 0.0, 0), (1, 0, 1)),
        ((0.0, 0.0, 0), (1, 1, 1)),
        ((0.8, 0.0, 0), (0, 1, 1)),
        ((-0.8, 0.7, 0), (1, 0.5, 0)),
        ((0.0, 0.7, 0), (0.5, 0, 1)),
        ((0.8, 0.7, 0), (0.5, 0.5, 0.5)),  # gris, en bas à droite
    ]
    n = len(points)
    means = np.array([p for p, _ in points], np.float32)
    colors = np.array([c for _, c in points], np.float32)
    quats = np.tile(np.array([1, 0, 0, 0], np.float32), (n, 1))  # (w, x, y, z)
    scales = np.tile(np.array([0.12, 0.08, 0.02], np.float32), (n, 1))  # linéaires
    opacities = np.full(n, 0.95, np.float32)
    return dict(means=means, quats=quats, scales=scales,
                opacities=opacities, colors=colors)


def camera():
    viewmat = np.eye(4, dtype=np.float32)  # monde -> caméra
    viewmat[2, 3] = 4.0  # la scène est à 4 unités devant la caméra
    K = np.array([[FOCALE, 0, LARGEUR / 2],
                  [0, FOCALE, HAUTEUR / 2],
                  [0, 0, 1]], np.float32)
    return viewmat, K


def projeter(points, viewmat, K):
    """Points monde (N, 3) -> pixels (N, 2)."""
    cam = points @ viewmat[:3, :3].T + viewmat[:3, 3]
    uvw = cam @ K.T
    return uvw[:, :2] / uvw[:, 2:3]
