import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image


# Convention commune: Unity LH Y-up -> OpenCV RH Y-down.
FLIP_Y = np.array([1.0, -1.0, 1.0], dtype=np.float64)
SH_C0 = 0.28209479177387814


def resolve_obj_index(index: int, count: int) -> int:
    """Resolve an OBJ vertex or UV index, including negative relative indices."""
    resolved = index - 1 if index > 0 else count + index
    if resolved < 0 or resolved >= count:
        raise ValueError(f"OBJ index {index} is outside the valid range [1, {count}]")
    return resolved


def charger_obj(chemin_obj: Path):
    """Lit les sommets (v), UVs (vt) et faces triangulees (f v/vt)."""
    verts = []
    uvs = []
    raw_faces_v = []
    raw_faces_vt = []

    with open(chemin_obj, "r", encoding="utf-8") as obj:
        for line in obj:
            parts = line.split()
            if not parts:
                continue
            if parts[0] == "v" and len(parts) >= 4:
                verts.append((float(parts[1]), float(parts[2]), float(parts[3])))
            elif parts[0] == "vt" and len(parts) >= 3:
                uvs.append((float(parts[1]), float(parts[2])))
            elif parts[0] == "f" and len(parts) >= 4:
                face_v = []
                face_vt = []
                valid_uv_face = True
                for token in parts[1:]:
                    fields = token.split("/")
                    face_v.append(int(fields[0]))
                    if len(fields) > 1 and fields[1]:
                        face_vt.append(int(fields[1]))
                    else:
                        valid_uv_face = False
                raw_faces_v.append(face_v)
                raw_faces_vt.append(face_vt if valid_uv_face else None)

    verts_array = np.asarray(verts, dtype=np.float64)
    if verts_array.size == 0:
        raise ValueError("Le fichier OBJ ne contient aucun sommet")

    verts_array = verts_array * FLIP_Y
    if uvs:
        uvs_array = np.asarray(uvs, dtype=np.float64)
    else:
        uvs_array = np.zeros((1, 2), dtype=np.float64)

    faces_v = []
    faces_vt = []
    has_uv = bool(uvs)

    for face_v, face_vt in zip(raw_faces_v, raw_faces_vt):
        resolved_v = [resolve_obj_index(index, len(verts)) for index in face_v]
        if has_uv and face_vt is not None:
            resolved_vt = [resolve_obj_index(index, len(uvs)) for index in face_vt]
        else:
            resolved_vt = [0] * len(resolved_v)

        if len(resolved_v) < 3:
            continue
        for i in range(1, len(resolved_v) - 1):
            faces_v.append((resolved_v[0], resolved_v[i], resolved_v[i + 1]))
            faces_vt.append((resolved_vt[0], resolved_vt[i], resolved_vt[i + 1]))

    if not faces_v:
        raise ValueError("Le fichier OBJ ne contient aucune face valide")

    return (
        verts_array,
        uvs_array,
        np.asarray(faces_v, dtype=np.int64),
        np.asarray(faces_vt, dtype=np.int64),
    )


def barycentriques_grille(niveau: int) -> np.ndarray:
    """Genere les barycentriques interieurs d'une grille triangulaire."""
    if niveau < 1:
        raise ValueError("niveau must be >= 1")
    coords = []
    for i in range(niveau):
        for j in range(niveau - i):
            b1 = (i + 1.0 / 3.0) / niveau
            b2 = (j + 1.0 / 3.0) / niveau
            b0 = 1.0 - b1 - b2
            if b0 > 0:
                coords.append((b0, b1, b2))
    return np.asarray(coords, dtype=np.float64)


def lire_couleurs_texture(
    img_rgb: np.ndarray,
    uvs: np.ndarray,
) -> np.ndarray:
    """Samplage vectorise de couleurs RGB depuis des UV en [0, 1]."""
    h, w, _ = img_rgb.shape
    wrapped = np.mod(uvs, 1.0)
    px = np.clip((wrapped[:, 0] * (w - 1)).astype(np.int32), 0, w - 1)
    py = np.clip(((1.0 - wrapped[:, 1]) * (h - 1)).astype(np.int32), 0, h - 1)
    return img_rgb[py, px]


def quaternion_batch_from_rotation_matrices(rotations: np.ndarray) -> np.ndarray:
    """Convertit (N, 3, 3) en quaternions (N, 4) au format [w, x, y, z]."""
    n = rotations.shape[0]
    if n == 0:
        return np.empty((0, 4), dtype=np.float64)

    matrices = rotations
    trace = matrices[:, 0, 0] + matrices[:, 1, 1] + matrices[:, 2, 2]
    quats = np.empty((n, 4), dtype=np.float64)

    mask = trace > 0
    if np.any(mask):
        s = np.sqrt(trace[mask] + 1.0) * 2.0
        quats[mask, 0] = 0.25 * s
        quats[mask, 1] = (matrices[mask, 2, 1] - matrices[mask, 1, 2]) / s
        quats[mask, 2] = (matrices[mask, 0, 2] - matrices[mask, 2, 0]) / s
        quats[mask, 3] = (matrices[mask, 1, 0] - matrices[mask, 0, 1]) / s

    mask_x = (~mask) & (matrices[:, 0, 0] > matrices[:, 1, 1]) & (matrices[:, 0, 0] > matrices[:, 2, 2])
    if np.any(mask_x):
        r = matrices[mask_x]
        s = np.sqrt(1.0 + r[:, 0, 0] - r[:, 1, 1] - r[:, 2, 2]) * 2.0
        quats[mask_x, 0] = (r[:, 2, 1] - r[:, 1, 2]) / s
        quats[mask_x, 1] = 0.25 * s
        quats[mask_x, 2] = (r[:, 0, 1] + r[:, 1, 0]) / s
        quats[mask_x, 3] = (r[:, 0, 2] + r[:, 2, 0]) / s

    mask_y = (~mask) & (~mask_x) & (matrices[:, 1, 1] > matrices[:, 2, 2])
    if np.any(mask_y):
        r = matrices[mask_y]
        s = np.sqrt(1.0 + r[:, 1, 1] - r[:, 0, 0] - r[:, 2, 2]) * 2.0
        quats[mask_y, 0] = (r[:, 0, 2] - r[:, 2, 0]) / s
        quats[mask_y, 1] = (r[:, 0, 1] + r[:, 1, 0]) / s
        quats[mask_y, 2] = 0.25 * s
        quats[mask_y, 3] = (r[:, 1, 2] + r[:, 2, 1]) / s

    mask_z = (~mask) & (~mask_x) & (~mask_y)
    if np.any(mask_z):
        r = matrices[mask_z]
        s = np.sqrt(1.0 + r[:, 2, 2] - r[:, 0, 0] - r[:, 1, 1]) * 2.0
        quats[mask_z, 0] = (r[:, 1, 0] - r[:, 0, 1]) / s
        quats[mask_z, 1] = (r[:, 0, 2] + r[:, 2, 0]) / s
        quats[mask_z, 2] = (r[:, 1, 2] + r[:, 2, 1]) / s
        quats[mask_z, 3] = 0.25 * s

    norms = np.linalg.norm(quats, axis=1)
    return quats / np.maximum(norms[:, None], 1e-12)


def choose_triangle_levels(
    areas: np.ndarray,
    target_gaussians: int,
    max_level: int,
) -> np.ndarray:
    """Find an area scale that approaches the requested Gaussian budget."""
    if target_gaussians < 1:
        raise ValueError("target_gaussians must be >= 1")

    counts_by_level = np.asarray(
        [niveau * (niveau + 1) // 2 for niveau in range(1, max_level + 1)],
        dtype=np.int64,
    )
    high = max(float(np.max(areas)), 1e-12)
    low = high * 1e-12

    best_levels = np.ones(len(areas), dtype=np.int32)
    best_count = len(areas)

    for _ in range(42):
        reference = (low + high) * 0.5
        levels = np.clip(
            np.rint(np.sqrt(areas / reference)).astype(np.int32),
            1,
            max_level,
        )
        counts = counts_by_level[levels - 1].sum()

        if counts <= target_gaussians:
            best_levels = levels
            best_count = counts
            low = reference
        else:
            high = reference

    if best_count == 0:
        best_levels = np.ones(len(areas), dtype=np.int32)
    return best_levels


def exporter_ply_3dgs(chemin_ply: Path, xyz, rgb, scales, quats, opacities):
    """Exporte un fichier .ply compatible 3DGS / gsplat / viewers standards."""
    f_dc = (rgb - 0.5) / SH_C0
    log_scales = np.log(np.clip(scales, 1e-6, None))
    op = np.clip(opacities, 1e-4, 1.0 - 1e-4)
    logit_op = np.log(op / (1.0 - op))

    n = xyz.shape[0]
    dtype = [
        ("x", "f4"), ("y", "f4"), ("z", "f4"),
        ("nx", "f4"), ("ny", "f4"), ("nz", "f4"),
        ("f_dc_0", "f4"), ("f_dc_1", "f4"), ("f_dc_2", "f4"),
        ("opacity", "f4"),
        ("scale_0", "f4"), ("scale_1", "f4"), ("scale_2", "f4"),
        ("rot_0", "f4"), ("rot_1", "f4"), ("rot_2", "f4"), ("rot_3", "f4"),
    ]
    data = np.empty(n, dtype=dtype)
    data["x"], data["y"], data["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    data["nx"], data["ny"], data["nz"] = 0.0, 0.0, 0.0
    data["f_dc_0"], data["f_dc_1"], data["f_dc_2"] = f_dc[:, 0], f_dc[:, 1], f_dc[:, 2]
    data["opacity"] = logit_op
    data["scale_0"], data["scale_1"], data["scale_2"] = log_scales[:, 0], log_scales[:, 1], log_scales[:, 2]
    data["rot_0"], data["rot_1"], data["rot_2"], data["rot_3"] = quats[:, 0], quats[:, 1], quats[:, 2], quats[:, 3]

    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {n}\n"
        + "".join(f"property float {name}\n" for name, _ in dtype)
        + "end_header\n"
    )
    with open(chemin_ply, "wb") as ply:
        ply.write(header.encode("ascii"))
        data.tofile(ply)


def main():
    parser = argparse.ArgumentParser(
        description="Convertit un mesh OBJ Unity en Gaussiennes 3DGS/GaMeS."
    )
    parser.add_argument("dossier_export", type=Path)
    parser.add_argument("facteur_epaisseur", nargs="?", type=float, default=0.05)
    parser.add_argument("--target-gaussians", type=int, default=500_000)
    parser.add_argument("--max-level", type=int, default=12)
    args = parser.parse_args()

    if args.facteur_epaisseur <= 0:
        parser.error("facteur_epaisseur must be > 0")
    if args.target_gaussians < 1:
        parser.error("--target-gaussians must be >= 1")
    if args.max_level < 1:
        parser.error("--max-level must be >= 1")

    dossier = args.dossier_export.resolve()
    verts, uvs, faces_v, faces_vt = charger_obj(dossier / "mesh_unity.obj")
    img_rgb = np.asarray(Image.open(dossier / "texture.png").convert("RGB"), dtype=np.float32) / 255.0

    p0 = verts[faces_v[:, 0]]
    p1 = verts[faces_v[:, 1]]
    p2 = verts[faces_v[:, 2]]
    edge1 = p1 - p0
    edge2 = p2 - p0
    normals_raw = np.cross(edge1, edge2)
    double_areas = np.linalg.norm(normals_raw, axis=1)
    valid = double_areas > 1e-10

    p0 = p0[valid]
    p1 = p1[valid]
    p2 = p2[valid]
    faces_v = faces_v[valid]
    faces_vt = faces_vt[valid]
    double_areas = double_areas[valid]
    normals_raw = normals_raw[valid]
    areas = 0.5 * double_areas

    levels = choose_triangle_levels(areas, args.target_gaussians, args.max_level)
    level_counts = np.asarray(
        [niveau * (niveau + 1) // 2 for niveau in range(1, args.max_level + 1)],
        dtype=np.int64,
    )
    counts_per_face = level_counts[levels - 1]
    total = int(counts_per_face.sum())

    xyz = np.empty((total, 3), dtype=np.float32)
    rgb = np.empty((total, 3), dtype=np.float32)
    scales = np.empty((total, 3), dtype=np.float32)
    quats = np.empty((total, 4), dtype=np.float32)
    face_idx_list = np.empty(total, dtype=np.int64)
    bary_list = np.empty((total, 3), dtype=np.float32)

    valid_face_indices = np.flatnonzero(valid)
    write_offset = 0

    for niveau in np.unique(levels):
        face_positions = np.flatnonzero(levels == niveau)
        if face_positions.size == 0:
            continue

        barys = barycentriques_grille(int(niveau))
        cell_count = barys.shape[0]
        batch_size = face_positions.size
        batch_slice = slice(write_offset, write_offset + batch_size * cell_count)

        fp0 = p0[face_positions]
        fp1 = p1[face_positions]
        fp2 = p2[face_positions]
        fuv0 = uvs[faces_vt[face_positions, 0]]
        fuv1 = uvs[faces_vt[face_positions, 1]]
        fuv2 = uvs[faces_vt[face_positions, 2]]

        positions = (
            fp0[:, None, :] * barys[None, :, 0, None]
            + fp1[:, None, :] * barys[None, :, 1, None]
            + fp2[:, None, :] * barys[None, :, 2, None]
        ).reshape(-1, 3)

        uv_values = (
            fuv0[:, None, :] * barys[None, :, 0, None]
            + fuv1[:, None, :] * barys[None, :, 1, None]
            + fuv2[:, None, :] * barys[None, :, 2, None]
        ).reshape(-1, 2)

        edge1_batch = fp1 - fp0
        edge2_batch = fp2 - fp0
        normals = np.cross(edge1_batch, edge2_batch)
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)

        tangents = edge1_batch / np.maximum(
            np.linalg.norm(edge1_batch, axis=1, keepdims=True),
            1e-12,
        )
        tangents2 = np.cross(normals, tangents)
        rotations = np.stack((tangents, tangents2, normals), axis=2)
        rotations_quats = quaternion_batch_from_rotation_matrices(rotations)

        batch_areas = areas[face_positions]
        radii = (np.sqrt(batch_areas / cell_count) * 0.65).astype(np.float32)
        batch_scales = np.column_stack(
            (
                radii,
                radii,
                radii * np.float32(args.facteur_epaisseur),
            )
        )

        xyz[batch_slice] = positions
        rgb[batch_slice] = lire_couleurs_texture(img_rgb, uv_values)
        scales[batch_slice] = np.repeat(batch_scales, cell_count, axis=0)
        quats[batch_slice] = np.repeat(rotations_quats, cell_count, axis=0).astype(np.float32)
        face_idx_list[batch_slice] = np.repeat(valid_face_indices[face_positions], cell_count)
        bary_list[batch_slice] = np.tile(barys, (batch_size, 1))

        write_offset += batch_size * cell_count

    opacities = np.full(total, 0.95, dtype=np.float32)
    normal_offsets = np.zeros(total, dtype=np.float32)

    chemin_liaison = dossier / "liaison_games.npz"
    np.savez_compressed(
        chemin_liaison,
        face_idx=face_idx_list,
        barycentric=bary_list,
        normal_offset=normal_offsets,
        scales=scales,
        quats=quats,
        rgb=rgb,
    )

    chemin_ply = dossier / "gaussiennes_initiales.ply"
    exporter_ply_3dgs(chemin_ply, xyz, rgb, scales, quats, opacities)

    print(f"{total} Gaussiennes generees depuis {len(faces_v)} triangles valides.")
    print(f"PLY     : {chemin_ply}")
    print(f"Liaison : {chemin_liaison}")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
