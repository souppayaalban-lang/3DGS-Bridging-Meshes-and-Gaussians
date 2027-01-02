"""Usage : python verifier_donnees.py chemin/vers/Export/MonObjet"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

d = Path(sys.argv[1])
for nom in ("cameras.json", "mesh_unity.obj", "mesh.mtl", "texture.png"):
    assert (d / nom).is_file(), f"Fichier manquant : {nom}"
data = json.loads((d / "cameras.json").read_text())
frames = data["frames"]
assert len(frames) >= 100, f"Seulement {len(frames)} vues"

for f in frames:
    img = np.array(Image.open(d / f["file"]))
    assert img.shape == (data["height"], data["width"], 4), f"{f['file']} : format {img.shape}"
    alpha = img[..., 3]
    assert (alpha > 0).any(), f"{f['file']} : image vide"
    bords = np.concatenate([alpha[0], alpha[-1], alpha[:, 0], alpha[:, -1]])
    assert bords.max() == 0, f"{f['file']} : objet coupé ou fond non transparent"
    R = np.array(f["c2w"]).reshape(4, 4)[:3, :3]
    assert np.allclose(R.T @ R, np.eye(3), atol=1e-3), f"{f['file']} : pose invalide"

n_test = sum(f["split"] == "test" for f in frames)
print(f"OK : {len(frames)} vues, dont {n_test} réservées à l'évaluation")
