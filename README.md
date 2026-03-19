# 🎯 Système de Reconnaissance Faciale — OpenCV LBPH

Système complet en 3 étapes pour enregistrer, entraîner et reconnaître des visages en temps réel.

---

## 📦 Installation

```bash
pip install -r requirements.txt
```

> ⚠️ `opencv-contrib-python` est requis (pas seulement `opencv-python`) pour le module `cv2.face`.

---

## 🚀 Utilisation

### Étape 1 — Collecter les visages

```bash
python 01_collecter_visages.py
```

- Saisir votre nom
- Le script capture **50 photos** de votre visage via la webcam
- Les images sont sauvegardées dans `dataset/<votre_nom>/`
- Répétez pour chaque personne à enregistrer

### Étape 2 — Entraîner le modèle

```bash
python 02_entrainer_modele.py
```

- Lit toutes les images dans `dataset/`
- Entraîne un modèle **LBPH** (Local Binary Patterns Histograms)
- Génère `modele.yml` et `labels.json`

### Étape 3 — Reconnaissance en temps réel

```bash
python 03_reconnaissance.py
```

- Démarre la webcam
- Détecte et identifie les visages en direct
- Affiche le nom + la fiabilité de reconnaissance

**Commandes :**
| Touche | Action              |
|--------|---------------------|
| `Q`    | Quitter             |
| `S`    | Sauvegarder capture |

---

## 🗂️ Structure des fichiers

```
face_recognition/
│
├── 01_collecter_visages.py   # Capture webcam → dataset/
├── 02_entrainer_modele.py    # Dataset → modele.yml
├── 03_reconnaissance.py      # Reconnaissance temps réel
├── requirements.txt
│
├── dataset/                  # Créé automatiquement
│   ├── Alice/
│   │   ├── 001.jpg
│   │   └── ...
│   └── Bob/
│
├── modele.yml                # Modèle LBPH entraîné
├── labels.json               # Mapping ID → Nom
└── captures/                 # Screenshots (touche S)
```

---

## ⚙️ Paramètres ajustables

| Fichier                    | Paramètre          | Défaut | Description                            |
|----------------------------|--------------------|--------|----------------------------------------|
| `01_collecter_visages.py`  | `NB_PHOTOS`        | 50     | Photos capturées par personne          |
| `03_reconnaissance.py`     | `SEUIL_CONFIANCE`  | 70     | ↓ = plus strict, ↑ = plus permissif   |

---

## 🧠 Algorithme : LBPH

**Local Binary Patterns Histograms** — algorithme de reconnaissance faciale classique :
- Découpe le visage en cellules locales
- Encode chaque pixel par rapport à ses voisins (pattern binaire)
- Construit un histogramme de ces patterns
- Compare les histogrammes à ceux de la base d'entraînement

**Avantages :** rapide, fonctionne sans GPU, peu de données nécessaires  
**Limite :** moins précis que le deep learning sur des bases très larges
