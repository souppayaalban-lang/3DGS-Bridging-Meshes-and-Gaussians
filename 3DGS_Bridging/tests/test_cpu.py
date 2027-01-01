"""Tests sans GPU : à lancer aussi sur la machine AMD."""
import os, sys, tempfile
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from passerelle.scene import scene_test, camera, projeter, LARGEUR, HAUTEUR
from passerelle.ply import sauver_ply

g = scene_test()
uv = projeter(g["means"], *camera())
assert ((uv >= 0) & (uv < [LARGEUR, HAUTEUR])).all()
assert uv[0, 0] < LARGEUR / 2 and uv[0, 1] < HAUTEUR / 2  # rouge en haut à gauche
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "t.ply")
    sauver_ply(p, g)
    brut = open(p, "rb").read()
    assert len(brut.split(b"end_header\n", 1)[1]) == 10 * 17 * 4
print("Tests CPU : OK")
