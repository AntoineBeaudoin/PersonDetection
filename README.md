# Système de Détection de Personnes : Arduino Uno R3 (PIR HC-SR501) + Raspberry Pi + Mock API

Ce projet intègre un capteur de mouvement infrarouge **HC-SR501 (PIR)** connecté à un **Arduino Uno R3**, qui déclenche automatiquement la détection et le comptage de personnes par **MobileNet SSD (OpenCV DNN)** sur le Raspberry Pi, enregistre les résultats dans un fichier **CSV** et les transmet par requête **HTTP POST** à une **API fictive (Mock API)**.

---

## 1. Architecture du système

```
[Capteur HC-SR501 PIR]
         │ (Signal numérique Pin D2)
         ▼
[Arduino Uno R3] ──(Anti-rebond matériel 8s)──► Envoie "MOTION_DETECTED\n"
         │ (USB / Série 9600 bauds : /dev/ttyACM0)
         ▼
[Raspberry Pi : detect_trials.py]
   ├── 1. Passe de l'état IDLE à SCANNING (fenêtre d'observation de 5 secondes)
   ├── 2. Analyse le flux de la caméra USB avec MobileNet SSD v2 (OpenCV DNN)
   ├── 3. Compte automatiquement le nombre de personnes détectées et garde la meilleure capture
   ├── 4. Envoie un HTTP POST JSON vers l'API fictive (api_client.py -> JSONPlaceholder)
   ├── 5. Enregistre l'événement complet (dont le nombre de personnes et l'ID API) dans resultats_essais.csv
   └── 6. Passe en état COOLDOWN (6 secondes) pour éviter les déclenchements multiples
```

---

## 2. Branchement du capteur HC-SR501 sur l'Arduino Uno R3

| Broche HC-SR501 (PIR) | Broche Arduino Uno R3 | Description |
| :--- | :--- | :--- |
| **VCC** | **5V** | Alimentation du capteur |
| **OUT** | **Pin 2 (D2)** | Signal numérique (HIGH = mouvement détecté) |
| **GND** | **GND** | Masse commune |

1. Ouvrez le fichier `arduino/pir_trigger/pir_trigger.ino` dans l'**Arduino IDE**.
2. Téléversez-le sur votre **Arduino Uno R3**.
3. Branchez l'Arduino Uno R3 sur l'un des ports USB du Raspberry Pi.

---

## 3. Installation et lancement sur le Raspberry Pi

Dans le dossier du projet sur votre Raspberry Pi :

```bash
chmod +x setup_rpi.sh
./setup_rpi.sh
```
*(Ce script installe `python3-opencv`, `python3-serial`, configure les droits USB `dialout` et télécharge le modèle MobileNet SSD sans utiliser `pip`).*

Lancez ensuite le système :

```bash
python3 detect_trials.py
```

---

## 4. Structure des données envoyées à l'API fictive (`api_client.py`)

À chaque détection, le module `api_client.py` envoie une requête **HTTP POST** vers `https://jsonplaceholder.typicode.com/posts` (qui simule la création d'un enregistrement en base de données et renvoie `HTTP 201 Created` avec un `id`) :

```json
{
  "event_id": 1,
  "timestamp": "2026-11-18T16:00:12",
  "device_id": "rpi-usb-cam-01",
  "trigger_source": "PIR_ARDUINO",
  "person_detected": true,
  "persons_count": 2,
  "max_confidence": 0.87,
  "detected_classes": [
    {"class": "person", "confidence": 0.87},
    {"class": "person", "confidence": 0.74},
    {"class": "backpack", "confidence": 0.61}
  ],
  "capture_filename": "essai_01_PIR_ARDUINO_Auto_PIR_20261118_160012.jpg",
  "metadata": {
    "model": "MobileNet_SSD_v2_COCO",
    "distance_configured": "Auto",
    "subject_configured": "Auto (PIR)"
  }
}
```

Pour brancher votre véritable API plus tard, il vous suffira de modifier la constante `DEFAULT_API_URL` dans `api_client.py`.
