"""
╔══════════════════════════════════════════════════════╗
║  ÉTAPE 3 — Reconnaissance en temps réel              ║
║  Lance ce script pour démarrer la reconnaissance     ║
╚══════════════════════════════════════════════════════╝

Usage :
    python 03_reconnaissance.py

Commandes pendant l'exécution :
    Q  → Quitter
    S  → Sauvegarder une capture d'écran
"""

import cv2
import json
import os
from datetime import datetime

# ── Configuration ──────────────────────────────────────
MODELE_PATH     = "modele.yml"
LABELS_PATH     = "labels.json"
CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
SEUIL_CONFIANCE = 70       # En dessous → reconnu | Au dessus → inconnu
CAPTURES_DIR    = "captures"

# ── Couleurs BGR ───────────────────────────────────────
VERT    = (50,  220, 100)
ROUGE   = (60,  60,  220)
BLANC   = (240, 240, 240)
GRIS    = (130, 130, 130)
NOIR    = (10,  10,  10)
CYAN    = (220, 210, 50)

# ── Vérifications ──────────────────────────────────────
for chemin, nom in [(MODELE_PATH, "modèle"), (LABELS_PATH, "labels")]:
    if not os.path.exists(chemin):
        raise FileNotFoundError(
            f"❌ Fichier '{chemin}' introuvable.\n"
            f"   Lancez d'abord : python 02_entrainer_modele.py"
        )

os.makedirs(CAPTURES_DIR, exist_ok=True)

# ── Chargement ─────────────────────────────────────────
recognizer = cv2.face.LBPHFaceRecognizer_create()
recognizer.read(MODELE_PATH)

with open(LABELS_PATH, "r", encoding="utf-8") as f:
    labels = json.load(f)   # { "0": "Alice", "1": "Bob" }

detecteur = cv2.CascadeClassifier(CASCADE_PATH)
if detecteur.empty():
    raise IOError("❌ Impossible de charger Haar Cascade.")

# ── Webcam ─────────────────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("❌ Impossible d'accéder à la webcam.")

# Optionnel : améliorer la résolution
cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("\n🎥 Reconnaissance en cours...")
print("   Q → Quitter  |  S → Capture\n")

# ── Fonction utilitaire : rectangle arrondi ────────────
def dessiner_cadre(frame, x, y, w, h, couleur, epaisseur=2, rayon=12):
    """Dessine un rectangle avec coins arrondis."""
    # Coins
    taille = rayon
    cv2.line(frame, (x + taille, y), (x + w - taille, y), couleur, epaisseur)
    cv2.line(frame, (x + taille, y+h), (x + w - taille, y+h), couleur, epaisseur)
    cv2.line(frame, (x, y + taille), (x, y + h - taille), couleur, epaisseur)
    cv2.line(frame, (x+w, y + taille), (x+w, y + h - taille), couleur, epaisseur)
    cv2.ellipse(frame, (x + taille, y + taille), (taille, taille), 180, 0, 90, couleur, epaisseur)
    cv2.ellipse(frame, (x + w - taille, y + taille), (taille, taille), 270, 0, 90, couleur, epaisseur)
    cv2.ellipse(frame, (x + taille, y + h - taille), (taille, taille), 90, 0, 90, couleur, epaisseur)
    cv2.ellipse(frame, (x + w - taille, y + h - taille), (taille, taille), 0, 0, 90, couleur, epaisseur)


def dessiner_label(frame, texte, x, y, couleur_bg, couleur_texte=BLANC):
    """Dessine un label avec fond coloré semi-transparent."""
    (tw, th), baseline = cv2.getTextSize(texte, cv2.FONT_HERSHEY_DUPLEX, 0.65, 1)
    pad = 6
    overlay = frame.copy()
    cv2.rectangle(overlay,
                  (x, y - th - pad * 2),
                  (x + tw + pad * 2, y + baseline),
                  couleur_bg, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
    cv2.putText(frame, texte,
                (x + pad, y - pad),
                cv2.FONT_HERSHEY_DUPLEX, 0.65, couleur_texte, 1, cv2.LINE_AA)


# ── Boucle principale ──────────────────────────────────
nb_captures = 0

while True:
    ret, frame = cap.read()
    if not ret:
        print("⚠️  Erreur de lecture webcam.")
        break

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    gris = cv2.equalizeHist(gris)   # améliore contraste

    visages = detecteur.detectMultiScale(
        gris,
        scaleFactor=1.2,
        minNeighbors=6,
        minSize=(80, 80),
        flags=cv2.CASCADE_SCALE_IMAGE
    )

    for (x, y, w, h) in visages:
        roi = gris[y:y+h, x:x+w]
        roi = cv2.resize(roi, (200, 200))

        id_pred, confiance = recognizer.predict(roi)

        # Confiance LBPH : plus bas = plus fiable
        reconnu = confiance < SEUIL_CONFIANCE
        nom     = labels.get(str(id_pred), "?") if reconnu else "Inconnu"
        fiab    = max(0, int(100 - confiance))

        couleur = VERT if reconnu else ROUGE

        # Cadre arrondi
        dessiner_cadre(frame, x, y, w, h, couleur, epaisseur=2)

        # Label principal (nom)
        texte_nom = f"{'✓' if reconnu else '✗'}  {nom}"
        dessiner_label(frame, texte_nom, x, y - 2, couleur)

        # Label fiabilité (en dessous du visage)
        barre_texte = f"Fiabilité : {fiab}%"
        cv2.putText(frame, barre_texte,
                    (x, y + h + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, couleur, 1, cv2.LINE_AA)

        # Barre de fiabilité
        barre_w = int((fiab / 100) * w)
        cv2.rectangle(frame, (x, y+h+26), (x+w, y+h+34), GRIS, -1)
        cv2.rectangle(frame, (x, y+h+26), (x+barre_w, y+h+34), couleur, -1)

    # ── HUD ────────────────────────────────────────────
    h_frame, w_frame = frame.shape[:2]

    # Bandeau bas
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h_frame - 45), (w_frame, h_frame), NOIR, -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    heure = datetime.now().strftime("%H:%M:%S")
    nb_visages = len(visages)
    personnes_connues = list(labels.values())

    info_gauche = f"  {heure}   |   Visages : {nb_visages}   |   Base : {len(personnes_connues)} personne(s)"
    info_droite = "Q : quitter   S : capture  "

    cv2.putText(frame, info_gauche,
                (10, h_frame - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1, cv2.LINE_AA)
    cv2.putText(frame, info_droite,
                (w_frame - 220, h_frame - 14),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, GRIS, 1, cv2.LINE_AA)

    # Titre
    cv2.putText(frame, "RECONNAISSANCE FACIALE — OpenCV LBPH",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 1, cv2.LINE_AA)

    cv2.imshow("Reconnaissance Faciale — OpenCV", frame)

    touche = cv2.waitKey(1) & 0xFF

    if touche == ord('q'):
        print("\n👋 Fermeture.")
        break

    elif touche == ord('s'):
        nb_captures += 1
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        chemin_capture = os.path.join(CAPTURES_DIR, f"capture_{ts}.jpg")
        cv2.imwrite(chemin_capture, frame)
        print(f"📸 Capture sauvegardée → {chemin_capture}")

cap.release()
cv2.destroyAllWindows()
print("✅ Terminé.\n")
