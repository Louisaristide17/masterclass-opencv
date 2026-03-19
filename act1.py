"""
╔══════════════════════════════════════════════════════╗
║  ÉTAPE 1 — Collecte des visages                      ║
║  Lance ce script pour enregistrer un nouveau visage  ║
╚══════════════════════════════════════════════════════╝

Usage :
    python 01_collecter_visages.py

Il te demandera ton nom, puis capturera 50 photos
de ton visage via la webcam.
"""

import cv2
import os

# ── Configuration ──────────────────────────────────────
NB_PHOTOS       = 50       # Nombre de photos à capturer par personne
DATASET_DIR     = "dataset" # Dossier où stocker les visages
CASCADE_PATH    = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ── Initialisation ─────────────────────────────────────
os.makedirs(DATASET_DIR, exist_ok=True)
detecteur = cv2.CascadeClassifier(CASCADE_PATH)

if detecteur.empty():
    raise IOError("❌ Impossible de charger le classificateur Haar Cascade.")

# ── Saisie du nom ──────────────────────────────────────
nom = input("👤 Entrez votre nom (sans espaces) : ").strip().replace(" ", "_")
if not nom:
    raise ValueError("Le nom ne peut pas être vide.")

dossier_personne = os.path.join(DATASET_DIR, nom)
os.makedirs(dossier_personne, exist_ok=True)

# ── Démarrage webcam ───────────────────────────────────
cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise IOError("❌ Impossible d'accéder à la webcam.")

print(f"\n📸 Collecte de {NB_PHOTOS} photos pour '{nom}'...")
print("   Regardez la caméra — la capture démarre automatiquement.\n")

compte = 0

while compte < NB_PHOTOS:
    ret, frame = cap.read()
    if not ret:
        print("⚠️  Erreur de lecture webcam.")
        break

    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    visages = detecteur.detectMultiScale(
        gris,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(80, 80)
    )

    for (x, y, w, h) in visages:
        compte += 1

        # Sauvegarde du visage rogné
        visage_img = gris[y:y+h, x:x+w]
        visage_img = cv2.resize(visage_img, (200, 200))
        chemin = os.path.join(dossier_personne, f"{compte:03d}.jpg")
        cv2.imwrite(chemin, visage_img)

        # Affichage du rectangle
        couleur = (0, 255, 100)
        cv2.rectangle(frame, (x, y), (x+w, y+h), couleur, 2)

        # Barre de progression visuelle
        progression = int((compte / NB_PHOTOS) * (w))
        cv2.rectangle(frame, (x, y+h+8), (x+progression, y+h+22), couleur, -1)
        cv2.rectangle(frame, (x, y+h+8), (x+w, y+h+22), couleur, 1)

        label = f"{nom}  [{compte}/{NB_PHOTOS}]"
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, couleur, 2)

    # Instruction à l'écran
    cv2.putText(frame, "Appuyez sur Q pour quitter",
                (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    cv2.imshow("Collecte de visages — OpenCV", frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        print("⛔  Collecte interrompue par l'utilisateur.")
        break

cap.release()
cv2.destroyAllWindows()

print(f"\n✅ {compte} photo(s) sauvegardée(s) dans '{dossier_personne}/'")
print("   ➡  Lancez maintenant : python act2.py\n")
