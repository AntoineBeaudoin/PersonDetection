#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Système de détection de personnes déclenché par capteur PIR (Arduino Uno R3 via USB/Serial)
Modèle : MobileNet SSD (COCO) via OpenCV DNN
Fonctionnalités :
  - Écoute non-bloquante du port série Arduino (message "MOTION_DETECTED")
  - Fenêtre d'analyse automatique lors d'un mouvement pour compter le nombre de personnes passées
  - Anti-rebond / Cooldown logiciel pour ignorer les déclenchements multiples simultanés
  - Enregistrement automatique dans resultats/resultats_essais.csv + capture image
  - Envoi automatique en HTTP POST vers l'API fictive (api_client.py)
  - Conserve aussi le mode de déclenchement manuel ([ESPACE]) et les réglages de protocole ([S], [D])
"""

import os
import csv
import glob
import time
from datetime import datetime
import cv2

# Importation sécurisée de pyserial (installé via sudo apt install python3-serial)
try:
    import serial
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False

from api_client import build_detection_payload, send_detection_to_api, DEFAULT_API_URL

# Chemins des fichiers du modèle OpenCV DNN
MODEL_PB = os.path.join("models", "frozen_inference_graph.pb")
CONFIG_PBTXT = os.path.join("models", "ssd_mobilenet_v2_coco.pbtxt")

CSV_PATH = os.path.join("resultats", "resultats_essais.csv")
CAPTURES_DIR = os.path.join("resultats", "captures")

CONFIDENCE_THRESHOLD = 0.50  # Seuil de confiance minimum (50%)
CAMERA_INDEX = 0             # 0 pour la première caméra USB (/dev/video0)

# Configuration Arduino & Fenêtre d'analyse après mouvement PIR
SERIAL_BAUDRATE = 9600
SCAN_DURATION_SEC = 5.0      # Durée d'observation caméra après un déclenchement PIR (en secondes)
COOLDOWN_SEC = 6.0           # Délai de sécurité après une analyse avant d'accepter un nouveau signal PIR

# Paramètres du protocole d'essai (conservés du code initial, modifiables au clavier)
DISTANCES = ["Auto", "2m", "4m", "6m"]
SUJETS = ["Auto (PIR)", "Personne", "Velo", "Voiture", "Objet deplace", "Ecureuil / Animal"]

# Liste officielle des 90 IDs COCO utilisés par MobileNet SSD TensorFlow
COCO_LABELS = {
    1: "person", 2: "bicycle", 3: "car", 4: "motorcycle", 5: "airplane",
    6: "bus", 7: "train", 8: "truck", 9: "boat", 10: "traffic light",
    11: "fire hydrant", 13: "stop sign", 14: "parking meter", 15: "bench",
    16: "bird", 17: "cat", 18: "dog", 19: "horse", 20: "sheep",
    21: "cow", 22: "elephant", 23: "bear", 24: "zebra", 25: "giraffe",
    27: "backpack", 28: "umbrella", 31: "handbag", 32: "tie", 33: "suitcase",
    34: "frisbee", 35: "skis", 36: "snowboard", 37: "sports ball", 38: "kite",
    39: "baseball bat", 40: "baseball glove", 41: "skateboard", 42: "surfboard",
    43: "tennis racket", 44: "bottle", 46: "wine glass", 47: "cup", 48: "fork",
    49: "knife", 50: "spoon", 51: "bowl", 52: "banana", 53: "apple",
    54: "sandwich", 55: "orange", 56: "broccoli", 57: "carrot", 58: "hot dog",
    59: "pizza", 60: "donut", 61: "cake", 62: "chair", 63: "couch",
    64: "potted plant", 65: "bed", 67: "dining table", 70: "toilet", 72: "tv",
    73: "laptop", 74: "mouse", 75: "remote", 76: "keyboard", 77: "cell phone",
    78: "microwave", 79: "oven", 80: "toaster", 81: "sink", 82: "refrigerator",
    84: "book", 85: "clock", 86: "vase", 87: "scissors", 88: "teddy bear",
    89: "hair drier", 90: "toothbrush"
}

CSV_HEADERS = [
    "Essai_ID",
    "Horodatage",
    "Source_Declenchement",
    "Sujet_Reel_Teste",
    "Distance_Configuree",
    "Personne_Detectee (Oui/Non)",
    "Nombre_Personnes_Detectees",
    "Classes_Detectees",
    "Score_Max",
    "Distinction_Correcte",
    "Statut_API",
    "ID_Enregistrement_API",
    "Fichier_Capture"
]


def init_csv(csv_path):
    """Initialise le fichier CSV des résultats s'il n'existe pas."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    os.makedirs(CAPTURES_DIR, exist_ok=True)
    if not os.path.exists(csv_path):
        with open(csv_path, mode="w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_HEADERS)


def count_existing_trials(csv_path):
    """Compte le nombre d'essais déjà enregistrés."""
    if not os.path.exists(csv_path):
        return 0
    with open(csv_path, mode="r", encoding="utf-8") as f:
        return max(0, sum(1 for _ in f) - 1)


def detect_arduino_port():
    """
    Détecte automatiquement le port série de l'Arduino Uno R3
    sur Linux/Raspberry Pi (/dev/ttyACM* ou /dev/ttyUSB*) ou Windows (COM*).
    """
    env_port = os.environ.get("ARDUINO_PORT")
    if env_port:
        return env_port

    candidates = sorted(glob.glob("/dev/ttyACM*") + glob.glob("/dev/ttyUSB*"))
    if candidates:
        return candidates[0]

    # Support Windows pour tests éventuels sur PC
    for i in range(3, 15):
        com_port = f"COM{i}"
        try:
            s = serial.Serial(com_port, SERIAL_BAUDRATE, timeout=0.1)
            s.close()
            return com_port
        except Exception:
            pass
    return None


def connect_arduino():
    """Ouvre la connexion série avec l'Arduino Uno R3 en gérant les erreurs."""
    if not SERIAL_AVAILABLE:
        print("[AVERTISSEMENT] Module 'pyserial' non installé (sudo apt install python3-serial).")
        print("                Fonctionnement en mode manuel / simulation clavier ([M] ou [ESPACE]).")
        return None

    port = detect_arduino_port()
    if not port:
        print("[INFO] Aucun Arduino détecté sur les ports USB (/dev/ttyACM* ou /dev/ttyUSB*).")
        print("       Vous pouvez simuler un signal PIR avec la touche [M] ou brancher l'Arduino.")
        return None

    try:
        ser = serial.Serial(port, SERIAL_BAUDRATE, timeout=0.05)
        time.sleep(2.0)  # Attente du reset automatique de l'Arduino à l'ouverture du port
        ser.reset_input_buffer()
        print(f"[OK] Arduino Uno R3 connecté sur {port} ({SERIAL_BAUDRATE} bauds).")
        return ser
    except Exception as e:
        print(f"[ERREUR SERIE] Impossible d'ouvrir {port} : {e}")
        return None


def run_inference(net, frame):
    """
    Exécute MobileNet SSD sur une frame et dessine les boîtes englobantes.
    Retourne : (frame_annotee, current_detections, person_count)
    """
    frame_h, frame_w, _ = frame.shape
    blob = cv2.dnn.blobFromImage(frame, size=(300, 300), swapRB=True, crop=False)
    net.setInput(blob)
    detections = net.forward()

    current_detections = []
    person_count = 0

    for i in range(detections.shape[2]):
        score = float(detections[0, 0, i, 2])
        if score >= CONFIDENCE_THRESHOLD:
            class_id = int(detections[0, 0, i, 1])
            label_name = COCO_LABELS.get(class_id, f"objet_{class_id}")
            current_detections.append((label_name, score))

            if label_name == "person":
                person_count += 1

            # Coordonnées de la boîte englobante
            xmin = int(max(1, detections[0, 0, i, 3] * frame_w))
            ymin = int(max(1, detections[0, 0, i, 4] * frame_h))
            xmax = int(min(frame_w, detections[0, 0, i, 5] * frame_w))
            ymax = int(min(frame_h, detections[0, 0, i, 6] * frame_h))

            # Couleur : Vert pour 'person', Orange pour les autres objets
            color = (0, 255, 0) if label_name == "person" else (0, 165, 255)
            cv2.rectangle(frame, (xmin, ymin), (xmax, ymax), color, 2)

            caption = f"{label_name}: {int(score * 100)}%"
            cv2.putText(frame, caption, (xmin, max(20, ymin - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    return frame, current_detections, person_count


def record_and_send_event(
    trial_count,
    trigger_source,
    sujet_actuel,
    distance_actuelle,
    best_frame,
    detections_list,
    max_person_count
):
    """
    Enregistre l'événement de détection dans le fichier CSV, sauvegarde la photo,
    et envoie les données en HTTP POST à l'API fictive.
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    iso_ts = datetime.now().isoformat(timespec="seconds")
    file_ts = datetime.now().strftime("%Y%m%d_%H%M%S")

    safe_sujet = sujet_actuel.replace(" ", "_").replace("/", "-").replace("(", "").replace(")", "")
    capture_filename = f"essai_{trial_count:02d}_{trigger_source}_{safe_sujet}_{file_ts}.jpg"
    capture_path = os.path.join(CAPTURES_DIR, capture_filename)

    if best_frame is not None:
        cv2.imwrite(capture_path, best_frame)

    person_detected = max_person_count > 0

    if detections_list:
        classes_str = "; ".join([f"{lbl} ({int(sc*100)}%)" for lbl, sc in detections_list])
        max_score = round(max(sc for _, sc in detections_list), 2)
    else:
        classes_str = "Aucune detection"
        max_score = 0.00

    # Évaluation de la distinction Personne vs Autre objet
    if sujet_actuel in ("Personne", "Auto (PIR)"):
        distinction_ok = "OUI (Personne)" if person_detected else "OUI (Mouvement sans personne)"
        if sujet_actuel == "Personne" and not person_detected:
            distinction_ok = "NON (Faux Negatif)"
    else:
        distinction_ok = "OUI" if not person_detected else "NON (Faux Positif Personne)"

    # 1. Préparation et envoi à l'API fictive (HTTP POST)
    detected_objects_payload = [
        {"class": lbl, "confidence": round(sc, 2)} for lbl, sc in detections_list
    ]
    payload = build_detection_payload(
        event_id=trial_count,
        timestamp=iso_ts,
        trigger_source=trigger_source,
        persons_count=max_person_count,
        person_detected=person_detected,
        detected_objects=detected_objects_payload,
        max_confidence=max_score,
        capture_filename=capture_filename,
        distance_label=distance_actuelle,
        subject_label=sujet_actuel
    )

    print(f"\n[API] Envoi HTTP POST vers {DEFAULT_API_URL} ...")
    api_ok, status_code, record_id, api_msg = send_detection_to_api(payload)
    print(f"[API] Résultat : {api_msg}")

    # 2. Enregistrement dans le fichier CSV
    with open(CSV_PATH, mode="a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            trial_count,
            now_str,
            trigger_source,
            sujet_actuel,
            distance_actuelle,
            "Oui" if person_detected else "Non",
            max_person_count,
            classes_str,
            f"{max_score:.2f}",
            distinction_ok,
            "OK" if api_ok else f"ERREUR ({status_code})",
            record_id,
            capture_filename
        ])

    summary = (
        f"Essai #{trial_count} ({trigger_source}) | "
        f"Personnes: {max_person_count} | API ID: {record_id}"
    )
    print(f"[CSV] Enregistré dans {CSV_PATH} -> {summary}")
    return summary


def main():
    if not os.path.exists(MODEL_PB) or not os.path.exists(CONFIG_PBTXT):
        print(f"[ERREUR] Modèle introuvable dans {MODEL_PB}.")
        print("Veuillez d'abord exécuter : ./setup_rpi.sh")
        return

    init_csv(CSV_PATH)
    trial_count = count_existing_trials(CSV_PATH)

    print("Chargement du modèle MobileNet SSD dans OpenCV DNN...")
    net = cv2.dnn.readNetFromTensorflow(MODEL_PB, CONFIG_PBTXT)

    # Connexion série à l'Arduino Uno R3 (capteur PIR HC-SR501)
    ser = connect_arduino()
    last_reconnect_attempt = time.time()

    # Ouverture de la caméra USB
    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    if not cap.isOpened():
        print(f"[ERREUR] Impossible d'ouvrir la caméra USB (index {CAMERA_INDEX}).")
        print("Vérifiez qu'elle est bien branchée avec : ls /dev/video*")
        return

    idx_distance = 0
    idx_sujet = 0
    last_save_msg = ""
    last_save_time = 0

    # Machine à états pour gérer les déclenchements PIR et éviter les exécutions simultanées
    # États possibles : "IDLE" (attente mouvement), "SCANNING" (analyse caméra en cours), "COOLDOWN"
    state = "IDLE"
    scan_start_time = 0.0
    cooldown_end_time = 0.0
    active_trigger_source = "PIR_ARDUINO"

    # Variables accumulées pendant la fenêtre d'analyse (SCAN_DURATION_SEC)
    scan_max_persons = 0
    scan_best_score = -1.0
    scan_best_frame = None
    scan_best_detections = []

    print("\n=== Système prêt : Détection PIR Arduino + MobileNet SSD + Mock API ===")
    print("Touches de contrôle dans la fenêtre vidéo :")
    print("  [Auto]          : Déclenchement automatique dès que le capteur PIR détecte un mouvement")
    print("  [M]             : Simuler un déclenchement de mouvement PIR (test sans bouger)")
    print("  [ESPACE] ou [E] : Enregistrer immédiatement l'image actuelle (CSV + API)")
    print("  [D]             : Changer la distance (Auto -> 2m -> 4m -> 6m)")
    print("  [S]             : Changer le sujet testé (Auto (PIR), Personne, Vélo, Voiture, etc.)")
    print("  [Q] ou [ESC]    : Quitter")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERREUR] Perte du flux vidéo USB.")
            break

        now = time.time()
        frame_h, frame_w, _ = frame.shape

        # 1. Lecture non-bloquante du port série Arduino
        pir_triggered = False
        if ser is not None:
            try:
                while ser.in_waiting > 0:
                    line = ser.readline().decode("utf-8", errors="ignore").strip()
                    if line == "MOTION_DETECTED":
                        if state == "IDLE":
                            print("\n[PIR ARDUINO] Mouvement détecté ! Démarrage de l'analyse vidéo...")
                            pir_triggered = True
                            active_trigger_source = "PIR_ARDUINO"
                        else:
                            print(f"[PIR ARDUINO] Signal ignoré (système déjà en état {state}).")
                    elif line:
                        print(f"[SERIE ARDUINO] {line}")
            except Exception as e:
                print(f"[ERREUR SERIE] Connexion Arduino perdue ({e}). Tentative de reconnexion...")
                try:
                    ser.close()
                except Exception:
                    pass
                ser = None
                last_reconnect_attempt = now
        else:
            # Tentative de reconnexion périodique toutes les 10 secondes si l'Arduino est branché en cours de route
            if SERIAL_AVAILABLE and (now - last_reconnect_attempt > 10.0):
                last_reconnect_attempt = now
                port = detect_arduino_port()
                if port:
                    ser = connect_arduino()

        # 2. Gestion de la fin du Cooldown
        if state == "COOLDOWN" and now >= cooldown_end_time:
            state = "IDLE"
            if ser is not None:
                try:
                    ser.reset_input_buffer()  # Vide les éventuels signaux PIR accumulés pendant le cooldown
                except Exception:
                    pass

        # 3. Démarrage d'une fenêtre d'analyse si déclenché par le PIR
        if pir_triggered and state == "IDLE":
            state = "SCANNING"
            scan_start_time = now
            scan_max_persons = 0
            scan_best_score = -1.0
            scan_best_frame = None
            scan_best_detections = []

        # 4. Inférence MobileNet SSD sur la frame courante
        frame, current_detections, person_count = run_inference(net, frame)

        # 5. Mise à jour des statistiques pendant la fenêtre SCANNING
        if state == "SCANNING":
            elapsed = now - scan_start_time
            remaining = max(0.0, SCAN_DURATION_SEC - elapsed)

            current_max_conf = max((sc for _, sc in current_detections), default=0.0)

            # On conserve la frame ayant détecté le plus grand nombre de personnes
            # (ou le meilleur score de confiance à nombre de personnes égal)
            if (person_count > scan_max_persons) or (
                person_count == scan_max_persons and current_max_conf > scan_best_score
            ):
                scan_max_persons = person_count
                scan_best_score = current_max_conf
                scan_best_frame = frame.copy()
                scan_best_detections = list(current_detections)

            # Fin de la fenêtre d'analyse -> Enregistrement CSV + Envoi API automatique
            if elapsed >= SCAN_DURATION_SEC:
                trial_count += 1
                sujet_actuel = SUJETS[idx_sujet]
                distance_actuelle = DISTANCES[idx_distance]

                last_save_msg = record_and_send_event(
                    trial_count=trial_count,
                    trigger_source=active_trigger_source,
                    sujet_actuel=sujet_actuel,
                    distance_actuelle=distance_actuelle,
                    best_frame=scan_best_frame if scan_best_frame is not None else frame,
                    detections_list=scan_best_detections,
                    max_person_count=scan_max_persons
                )
                last_save_time = time.time()
                state = "COOLDOWN"
                cooldown_end_time = time.time() + COOLDOWN_SEC

        # 6. Affichage du bandeau d'état (UI)
        cv2.rectangle(frame, (0, 0), (frame_w, 85), (30, 30, 30), -1)
        sujet_actuel = SUJETS[idx_sujet]
        distance_actuelle = DISTANCES[idx_distance]
        arduino_status = "Connecte" if ser is not None else "Non connecte (Touche [M])"

        if state == "IDLE":
            state_str = "ATTENTE MOUVEMENT PIR"
            state_color = (200, 200, 200)
        elif state == "SCANNING":
            rem = max(0.0, SCAN_DURATION_SEC - (now - scan_start_time))
            state_str = f"ANALYSE PIR EN COURS ({rem:.1f}s) - Max personnes: {scan_max_persons}"
            state_color = (0, 255, 255)
        else:
            rem_cd = max(0.0, cooldown_end_time - now)
            state_str = f"ANTI-REBOND / COOLDOWN ({rem_cd:.1f}s)"
            state_color = (0, 165, 255)

        info_line1 = f"Etat: {state_str} | Personnes image: {person_count}"
        info_line2 = f"Arduino: {arduino_status} | Essais: {trial_count} | [S] {sujet_actuel} | [D] {distance_actuelle}"
        info_line3 = "[M] Simuler PIR | [ESPACE] Enregistrer direct | [Q] Quitter"

        cv2.putText(frame, info_line1, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, state_color, 2)
        cv2.putText(frame, info_line2, (10, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 255), 1)
        cv2.putText(frame, info_line3, (10, 74), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1)

        if time.time() - last_save_time < 4.0:
            cv2.putText(frame, last_save_msg, (10, frame_h - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2)

        cv2.imshow("Detection PIR Arduino + MobileNet SSD + API", frame)

        # 7. Gestion des touches clavier
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("d"), ord("D")):
            idx_distance = (idx_distance + 1) % len(DISTANCES)
        elif key in (ord("s"), ord("S")):
            idx_sujet = (idx_sujet + 1) % len(SUJETS)
        elif key in (ord("m"), ord("M")):
            # Simulation manuelle d'un déclenchement PIR (lance la fenêtre d'analyse de 5s)
            if state == "IDLE":
                print("\n[SIMULATION PIR] Déclenchement d'une fenêtre d'analyse de 5 secondes...")
                state = "SCANNING"
                active_trigger_source = "PIR_SIMULE"
                scan_start_time = time.time()
                scan_max_persons = person_count
                scan_best_score = max((sc for _, sc in current_detections), default=0.0)
                scan_best_frame = frame.copy()
                scan_best_detections = list(current_detections)
            else:
                print(f"[INFO] Impossible de lancer une analyse : système en état {state}.")
        elif key in (ord(" "), ord("e"), ord("E")):
            # Enregistrement instantané sur la frame courante
            trial_count += 1
            last_save_msg = record_and_send_event(
                trial_count=trial_count,
                trigger_source="MANUEL_CLAVIER",
                sujet_actuel=sujet_actuel,
                distance_actuelle=distance_actuelle,
                best_frame=frame,
                detections_list=current_detections,
                max_person_count=person_count
            )
            last_save_time = time.time()

    if ser is not None:
        try:
            ser.close()
        except Exception:
            pass
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
