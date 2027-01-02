# Mesh vers Gaussiennes 3DGS / GaMeS

Ce dépôt contient un convertisseur qui initialise des Gaussiennes 3D à partir
d'un mesh OBJ et de sa texture. Il génère un PLY compatible avec les outils
3DGS courants ainsi qu'un fichier NPZ contenant les correspondances face et
coordonnées barycentriques.

## Prérequis

- Python 3
- NumPy
- Pillow

Installation des dépendances :

```powershell
python -m pip install numpy pillow
```

## Fichiers d'entrée

Placez ces deux fichiers dans le dossier d'export :

- `mesh_unity.obj` — mesh avec sommets, coordonnées UV et faces.
- `texture.png` — texture utilisée par le mesh.

Les faces polygonales sont triangulées en éventail. Le convertisseur gère les
indices OBJ négatifs. Les sommets sont convertis de la convention Unity vers
la convention OpenCV en inversant l'axe Y.

## Utilisation

```powershell
python ms_to_gs.py "C:\chemin\vers\export" [facteur_epaisseur] `
  --target-gaussians 500000 --max-level 12
```

Exemple minimal :

```powershell
python ms_to_gs.py "C:\chemin\vers\export"
```

Options :

- `facteur_epaisseur` (défaut : `0.05`) — épaisseur des Gaussiennes selon la
  normale du triangle.
- `--target-gaussians` (défaut : `500000`) — budget visé pour le nombre de
  Gaussiennes.
- `--max-level` (défaut : `12`) — niveau maximal de subdivision par triangle.

Le nombre produit est une cible approximative : il dépend du nombre de triangles
valides et des subdivisions entières possibles. Chaque triangle valide reçoit
au moins une Gaussienne.

## Exporter depuis Unity

Le composant [`CaptureDataset.cs`](./CaptureDataset.cs) capture les vues et
exporte le mesh. Dans Unity :

1. Ajoutez `CaptureDataset.cs` au projet Unity et attendez la fin de la
   compilation.
2. Placez le composant sur la caméra qui servira à capturer les vues.
3. Dans l'Inspector, glissez l'objet à exporter dans le champ **Cible**.
   L'objet doit contenir au moins un `Renderer` (`MeshRenderer` ou
   `SkinnedMeshRenderer`).
4. Réglez au besoin `Nombre Vues` (défaut : `150`), `Resolution` (défaut :
   `800`, images carrées) et `Marge` (défaut : `1.15`).
5. Lancez **Play**. À la fin, le chemin de l'export est affiché dans la
   Console Unity.

L'export est créé dans `Export/<nom de l'objet>/` à la racine du projet Unity.
Il contient `mesh_unity.obj`, `mesh.mtl`, `texture.png`, `cameras.json` et le
sous-dossier `images/`. Les vues suivent une distribution en spirale autour de
l'objet ; une vue sur huit est réservée au test.

**Attention :** à chaque lancement, le composant supprime puis recrée le dossier
d'export correspondant au nom de la cible. Sauvegardez ailleurs tout export à
conserver avant de relancer Play.

Le mesh doit avoir des UV cohérents avec sa texture. Si plusieurs matériaux
utilisent des textures différentes, le composant n'exporte que la première et
affiche un avertissement ; vérifiez le résultat avant de continuer. Les
positions du mesh sont exportées en coordonnées monde Unity.

Pour vérifier le dataset complet (au moins 100 vues, images RGBA et poses
caméra), lancez depuis ce dépôt :

```powershell
python verifier_donnees_unity.py "C:\chemin\vers\ProjetUnity\Export\NomObjet"
```

Le convertisseur `ms_to_gs.py` utilise seulement `mesh_unity.obj` et
`texture.png`. Les images et `cameras.json` servent au dataset de vues et à la
validation des repères, pas à la génération initiale du PLY.

## Fichiers générés

- `gaussiennes_initiales.ply` — Gaussiennes initiales pour un visualiseur ou un
  pipeline 3DGS compatible.
- `liaison_games.npz` — correspondances face, coordonnées barycentriques,
  décalage normal, échelles, rotations et couleurs.

Le fichier NPZ fournit une liaison utile pour une représentation hybride, mais
ne contient pas à lui seul une boucle d'entraînement ou de déformation GaMeS.

## Vérification

```powershell
python -m py_compile ms_to_gs.py
```
