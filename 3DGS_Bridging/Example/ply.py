"""Écriture d'un .ply au format 3DGS courant (log-échelles, logit-opacités)."""
import numpy as np

SH_C0 = 0.28209479177387814


def sauver_ply(chemin, g):
    n = len(g["means"])
    noms = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2",
            "opacity", "scale_0", "scale_1", "scale_2",
            "rot_0", "rot_1", "rot_2", "rot_3"]
    o = np.clip(g["opacities"], 1e-6, 1 - 1e-6)
    data = np.concatenate([
        g["means"], np.zeros((n, 3)), (g["colors"] - 0.5) / SH_C0,
        np.log(o / (1 - o))[:, None], np.log(g["scales"]), g["quats"],
    ], axis=1).astype("<f4")
    entete = ["ply", "format binary_little_endian 1.0", f"element vertex {n}"]
    entete += [f"property float {nom}" for nom in noms] + ["end_header", ""]
    with open(chemin, "wb") as f:
        f.write("\n".join(entete).encode("ascii"))
        f.write(data.tobytes())
