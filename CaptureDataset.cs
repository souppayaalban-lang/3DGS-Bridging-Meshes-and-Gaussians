using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using System.Text;
using UnityEngine;

// A placer sur la camera. Glisser l'objet dans "cible", puis lancer Play.
// Tout est exporte en coordonnees Unity (main gauche, Y en haut) :
// la conversion se fera en Python a l'etape 2.
[RequireComponent(typeof(Camera))]
public class CaptureDataset : MonoBehaviour
{
    public GameObject cible;
    public int nombreVues = 150;
    public int resolution = 800;
    public float marge = 1.15f;

    [Serializable] class Vue { public string file; public string split; public float[] c2w; }
    [Serializable]
    class Dataset
    {
        public int width, height;
        public float fx, fy, cx, cy;
        public List<Vue> frames = new List<Vue>();
    }

    void Start()
    {
        string dossier = Path.Combine(Application.dataPath, "..", "Export", cible.name);
        if (Directory.Exists(dossier)) Directory.Delete(dossier, true);
        Directory.CreateDirectory(Path.Combine(dossier, "images"));
        ExporterMesh(dossier);
        Capturer(dossier);
        Debug.Log("Export termine : " + Path.GetFullPath(dossier));
    }

    void Capturer(string dossier)
    {
        var cam = GetComponent<Camera>();
        var rends = cible.GetComponentsInChildren<Renderer>();
        Bounds b = rends[0].bounds;
        foreach (var r in rends) b.Encapsulate(r.bounds);

        float rayon = b.extents.magnitude;
        float demiFov = cam.fieldOfView * Mathf.Deg2Rad / 2f;
        float distance = marge * rayon / Mathf.Sin(demiFov);

        cam.clearFlags = CameraClearFlags.SolidColor;
        cam.backgroundColor = new Color(0, 0, 0, 0);
        cam.orthographic = false;
        cam.allowHDR = false;
        cam.aspect = 1f;
        cam.nearClipPlane = Mathf.Max(0.01f, distance - 2 * rayon);
        cam.farClipPlane = distance + 2 * rayon;

        var rt = new RenderTexture(resolution, resolution, 24,
            RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        rt.antiAliasing = 1;
        var image = new Texture2D(resolution, resolution, TextureFormat.RGBA32, false);

        var data = new Dataset();
        data.width = data.height = resolution;
        data.fx = data.fy = (resolution / 2f) / Mathf.Tan(demiFov);
        data.cx = data.cy = resolution / 2f;

        for (int i = 0; i < nombreVues; i++)
        {
            // Spirale de Fibonacci : points repartis sur la sphere
            float y = 1f - 2f * (i + 0.5f) / nombreVues;
            float r = Mathf.Sqrt(1f - y * y);
            float a = i * Mathf.PI * (3f - Mathf.Sqrt(5f));
            var direction = new Vector3(r * Mathf.Cos(a), y, r * Mathf.Sin(a));

            transform.position = b.center + distance * direction;
            transform.LookAt(b.center);

            cam.targetTexture = rt;
            cam.Render();
            RenderTexture.active = rt;
            image.ReadPixels(new Rect(0, 0, resolution, resolution), 0, 0);
            image.Apply();

            string nom = "images/" + i.ToString("D4") + ".png";
            File.WriteAllBytes(Path.Combine(dossier, nom), image.EncodeToPNG());

            Matrix4x4 m = transform.localToWorldMatrix;
            var c2w = new float[16];
            for (int l = 0; l < 4; l++)
                for (int c = 0; c < 4; c++) c2w[4 * l + c] = m[l, c];
            data.frames.Add(new Vue { file = nom, split = i % 8 == 0 ? "test" : "train", c2w = c2w });
        }

        cam.targetTexture = null;
        RenderTexture.active = null;
        rt.Release();
        File.WriteAllText(Path.Combine(dossier, "cameras.json"), JsonUtility.ToJson(data, true));
    }

    Texture TrouverTexture(Material mat)
    {
        if (mat == null) return null;
        if (mat.mainTexture != null) return mat.mainTexture;

        string[] proprietes = { "baseColorTexture", "_BaseMap", "_MainTex", "_BaseColorMap" };
        foreach (string prop in proprietes)
        {
            if (mat.HasProperty(prop))
            {
                Texture t = mat.GetTexture(prop);
                if (t != null) return t;
            }
        }

        foreach (string prop in mat.GetTexturePropertyNames())
        {
            Texture t = mat.GetTexture(prop);
            if (t != null)
            {
                Debug.Log("Texture trouvee via propriete : " + prop + " (materiau: " + mat.name + ")");
                return t;
            }
        }
        return null;
    }

    void ExporterMesh(string dossier)
    {
        var ci = CultureInfo.InvariantCulture;
        var obj = new StringBuilder("mtllib mesh.mtl\nusemtl materiau\n");
        int base_ = 1;
        Texture texture = null;

        // Parcourt TOUS les Renderers (MeshRenderer ET SkinnedMeshRenderer)
        foreach (var rend in cible.GetComponentsInChildren<Renderer>())
        {
            Mesh mesh = null;
            bool meshTemporaire = false;

            if (rend is SkinnedMeshRenderer smr)
            {
                mesh = new Mesh();
                smr.BakeMesh(mesh);
                meshTemporaire = true;
            }
            else if (rend.TryGetComponent<MeshFilter>(out var mf))
            {
                mesh = mf.sharedMesh;
            }

            if (mesh == null) continue;

            foreach (var mat in rend.sharedMaterials)
            {
                Texture t = TrouverTexture(mat);
                if (t == null) continue;
                if (texture == null) texture = t;
                else if (t != texture)
                    Debug.LogWarning("Plusieurs textures : seule la premiere est exportee.");
            }

            Vector3[] v = mesh.vertices;
            Vector2[] uv = mesh.uv;
            foreach (var p in v)
            {
                Vector3 w = rend.transform.TransformPoint(p);
                obj.AppendLine(string.Format(ci, "v {0} {1} {2}", w.x, w.y, w.z));
            }
            for (int i = 0; i < v.Length; i++)
            {
                Vector2 t = i < uv.Length ? uv[i] : Vector2.zero;
                obj.AppendLine(string.Format(ci, "vt {0} {1}", t.x, t.y));
            }
            int[] tri = mesh.triangles;
            for (int i = 0; i < tri.Length; i += 3)
            {
                int a = tri[i] + base_, b = tri[i + 1] + base_, c = tri[i + 2] + base_;
                obj.AppendLine($"f {a}/{a} {b}/{b} {c}/{c}");
            }
            base_ += v.Length;

            if (meshTemporaire) Destroy(mesh);
        }

        File.WriteAllText(Path.Combine(dossier, "mesh_unity.obj"), obj.ToString());
        File.WriteAllText(Path.Combine(dossier, "mesh.mtl"), "newmtl materiau\nmap_Kd texture.png\n");

        if (texture == null)
        {
            Debug.LogWarning("Aucune texture trouvee sur les materiaux. Generation d'un texture.png uni.");
            var uni = new Texture2D(4, 4, TextureFormat.RGBA32, false);
            Color couleur = Color.white;
            var premierRend = cible.GetComponentInChildren<Renderer>();
            if (premierRend != null && premierRend.sharedMaterial != null)
            {
                var m = premierRend.sharedMaterial;
                if (m.HasProperty("baseColorFactor")) couleur = m.GetColor("baseColorFactor");
                else if (m.HasProperty("_BaseColor")) couleur = m.GetColor("_BaseColor");
                else if (m.HasProperty("_Color")) couleur = m.GetColor("_Color");
            }
            var pixels = new Color[16];
            for (int i = 0; i < pixels.Length; i++) pixels[i] = couleur;
            uni.SetPixels(pixels);
            uni.Apply();
            File.WriteAllBytes(Path.Combine(dossier, "texture.png"), uni.EncodeToPNG());
            return;
        }

        // Copie via le GPU : fonctionne meme si la texture n'est pas "Read/Write"
        var rt = RenderTexture.GetTemporary(texture.width, texture.height, 0,
            RenderTextureFormat.ARGB32, RenderTextureReadWrite.sRGB);
        Graphics.Blit(texture, rt);
        RenderTexture.active = rt;
        var copie = new Texture2D(texture.width, texture.height, TextureFormat.RGBA32, false);
        copie.ReadPixels(new Rect(0, 0, texture.width, texture.height), 0, 0);
        copie.Apply();
        File.WriteAllBytes(Path.Combine(dossier, "texture.png"), copie.EncodeToPNG());
        RenderTexture.active = null;
        RenderTexture.ReleaseTemporary(rt);
    }
}