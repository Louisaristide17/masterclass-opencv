"""
╔══════════════════════════════════════════════════════╗
║  ÉTAPE 2 — Entraînement du modèle                    ║
║  Lance ce script après avoir collecté les visages    ║
╚══════════════════════════════════════════════════════╝

Usage :
    python 02_entrainer_modele.py

Il lit les images dans 'dataset/', assigne un ID
à chaque personne, entraîne un modèle LBPH et
sauvegarde 'modele.yml' + 'labels.json'.
"""

import cv2
import os
import json
import numpy as np

# ── Configuration ──────────────────────────────────────
DATASET_DIR  = "dataset"
MODELE_PATH  = "modele.yml"
LABELS_PATH  = "labels.json"

# ── Vérification du dataset ────────────────────────────
if not os.path.exists(DATASET_DIR):
    raise FileNotFoundError(f"❌ Dossier '{DATASET_DIR}' introuvable.\n"
                            "   Lancez d'abord : python 01_collecter_visages.py")

personnes = sorted([
    d for d in os.listdir(DATASET_DIR)
    if os.path.isdir(os.path.join(DATASET_DIR, d))
])

if not personnes:
    raise ValueError(f"❌ Aucune personne trouvée dans '{DATASET_DIR}/'.")

print(f"\n📂 Personnes détectées : {personnes}\n")

# ── Chargement des images et des labels ───────────────
visages  = []   # images en niveaux de gris
ids      = []   # identifiant numérique par personne
id_map   = {}   # { nom: id_numérique }

for idx, nom in enumerate(personnes):
    id_map[nom] = idx
    dossier = os.path.join(DATASET_DIR, nom)

    for fichier in sorted(os.listdir(dossier)):
        if not fichier.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        chemin = os.path.join(dossier, fichier)
        img = cv2.imread(chemin, cv2.IMREAD_GRAYSCALE)

        if img is None:
            print(f"  ⚠️  Impossible de lire {chemin}, ignoré.")
            continue

        img = cv2.resize(img, (200, 200))
        visages.append(img)
        ids.append(idx)

    print(f"  ✔  {nom} (ID {idx}) — {len(os.listdir(dossier))} image(s)")

if len(visages) == 0:
    raise ValueError("❌ Aucune image valide trouvée pour l'entraînement.")

print(f"\n🧠 Entraînement sur {len(visages)} image(s)...")

# ── Entraînement LBPH ──────────────────────────────────
# LBPH (Local Binary Patterns Histograms) :
#  - Robuste aux variations d'éclairage
#  - Rapide, pas besoin de GPU
#  - Fonctionne bien avec peu de données
recognizer = cv2.face.LBPHFaceRecognizer_create(
    radius=1,       # rayon du cercle LBP
    neighbors=8,    # nombre de points voisins
    grid_x=8,       # grille horizontale
    grid_y=8        # grille verticale
)
recognizer.train(visages, np.array(ids))

# ── Sauvegarde ─────────────────────────────────────────
recognizer.save(MODELE_PATH)

# Sauvegarde inverse : { "0": "Alice", "1": "Bob" }
labels_inverse = {str(v): k for k, v in id_map.items()}
with open(LABELS_PATH, "w", encoding="utf-8") as f:
    json.dump(labels_inverse, f, ensure_ascii=False, indent=2)

print(f"\n✅ Modèle sauvegardé → '{MODELE_PATH}'")
print(f"✅ Labels sauvegardés → '{LABELS_PATH}'")
print(f"\n📋 Récapitulatif :")
for nom, idx in id_map.items():
    print(f"   ID {idx} → {nom}")
print(f"\n   ➡  Lancez maintenant : python act3.py\n")
