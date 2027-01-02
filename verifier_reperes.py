import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw

# Matrice de conversion unique : Unity (LH, Y up) <-> OpenCV (RH, Y down)
FLIP_Y = np.diag([1.0, -1.0, 1.0, 1.0])


def unity_to_opencv(c2w_unity: np.ndarray | None = None,
                    points_unity: np.ndarray | None = None):
    """
    Fonction unique de conversion Unity -> OpenCV (convention gsplat).
    - c2w_unity : matrice 4x4 camera->monde Unity -> retourne (c2w_cv, w2c_cv)
    - points_unity : tableau (N, 3) de sommets Unity -> retourne points_cv (N, 3)
    """
    result = {}
    if c2w_unity is not None:
        c2w_cv = FLIP_Y @ c2w_unity @ FLIP_Y
        w2c_cv = np.linalg.inv(c2w_cv)
        result["c2w"] = c2w_cv
        result["w2c"] = w2c_cv
    if points_unity is not None:
        pts_cv = points_unity.copy()
        pts_cv[:, 1] *= -1.0
        result["points"] = pts_cv
    return result


def charger_sommets_obj(chemin_obj: Path) -> np.ndarray:
    sommets = []
    with open(chemin_obj, "r", encoding="utf-8") as f:
        for ligne in f:
            if ligne.startswith("v "):
                _, x, y, z = ligne.split()[:4]
                sommets.append([float(x), float(y), float(z)])
    return np.array(sommets, dtype=np.float64)


def projeter_points(pts_monde_cv: np.ndarray, w2c_cv: np.ndarray, K: np.ndarray):
    """Projette des points 3D monde OpenCV dans le plan image via w2c et K."""
    N = pts_monde_cv.shape[0]
    pts_h = np.hstack([pts_monde_cv, np.ones((N, 1))])  # (N, 4)
    pts_cam = (w2c_cv @ pts_h.T).T[:, :3]               # (N, 3)

    # Ne garder que les points devant la camera (Z > 0 en OpenCV)
    devant = pts_cam[:, 2] > 1e-4
    pts_cam = pts_cam[devant]

    uvw = (K @ pts_cam.T).T
    u = uvw[:, 0] / uvw[:, 2]
    v = uvw[:, 1] / uvw[:, 2]
    return u, v


def main():
    if len(sys.argv) < 2:
        print("Usage : python valider_reperes.py <dossier_export>")
        sys.exit(1)

    dossier = Path(sys.argv[1]).resolve()
    data = json.loads((dossier / "cameras.json").read_text(encoding="utf-8"))
    pts_unity = charger_sommets_obj(dossier / "mesh_unity.obj")

    # Echantillonnage si le mesh est tres dense (max 5000 points pour la lisibilite)
    if len(pts_unity) > 5000:
        idx = np.linspace(0, len(pts_unity) - 1, 5000, dtype=int)
        pts_unity = pts_unity[idx]

    pts_cv = unity_to_opencv(points_unity=pts_unity)["points"]

    K = np.array([
        [data["fx"], 0.0,        data["cx"]],
        [0.0,        data["fy"], data["cy"]],
        [0.0,        0.0,        1.0],
    ], dtype=np.float64)

    sortie = dossier / "validation_reperes"
    sortie.mkdir(exist_ok=True)

    # Verifier les vues de test (ou 10 vues reparties)
    frames_test = [f for f in data["frames"] if f.get("split") == "test"]
    if not frames_test:
        frames_test = data["frames"][::max(1, len(data["frames"]) // 10)]

    W, H = data["width"], data["height"]
    for frame in frames_test[:10]:
        c2w_unity = np.array(frame["c2w"], dtype=np.float64).reshape(4, 4)
        w2c_cv = unity_to_opencv(c2w_unity=c2w_unity)["w2c"]

        u, v = projeter_points(pts_cv, w2c_cv, K)

        img = Image.open(dossier / frame["file"]).convert("RGBA")
        # Fond gris sombre pour bien voir l'objet si l'image est transparente
        fond = Image.new("RGBA", img.size, (40, 40, 40, 255))
        fond.alpha_composite(img)
        draw = ImageDraw.Draw(fond)

        dedans = 0
        for x, y in zip(u, v):
            if 0 <= x < W and 0 <= y < H:
                draw.ellipse((x - 1, y - 1, x + 1, y + 1), fill=(255, 50, 50, 220))
                dedans += 1

        nom_out = Path(frame["file"]).name
        fond.save(sortie / nom_out)
        print(f"{nom_out} : {dedans}/{len(u)} sommets projetes dans l'image")

    print(f"\nImages generees dans : {sortie}")


if __name__ == "__main__":
    main()