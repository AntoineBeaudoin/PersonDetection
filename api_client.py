#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Module de communication avec l'API distante (Mock API).
Utilise uniquement la bibliothèque standard Python (urllib.request, json)
pour éviter toute dépendance pip externe sur Raspberry Pi OS.
"""

import json
import urllib.request
import urllib.error

# URL de l'API fictive (Mock API REST standard qui simule la création d'un enregistrement en BDD
# et retourne un code HTTP 201 Created avec un ID généré).
# Pour passer à l'API finale plus tard, il suffit de modifier cette constante.
DEFAULT_API_URL = "https://jsonplaceholder.typicode.com/posts"
API_TIMEOUT_SECONDS = 5


def build_detection_payload(
    event_id,
    timestamp,
    trigger_source,
    persons_count,
    person_detected,
    detected_objects,
    max_confidence,
    capture_filename,
    distance_label="Auto",
    subject_label="Auto (PIR)"
):
    """
    Prépare une structure de données JSON cohérente prête à être enregistrée en base de données.
    """
    return {
        "event_id": event_id,
        "timestamp": timestamp,
        "device_id": "rpi-usb-cam-01",
        "trigger_source": trigger_source,
        "person_detected": bool(person_detected),
        "persons_count": int(persons_count),
        "max_confidence": float(max_confidence),
        "detected_classes": detected_objects,
        "capture_filename": capture_filename,
        "metadata": {
            "model": "MobileNet_SSD_v2_COCO",
            "distance_configured": distance_label,
            "subject_configured": subject_label
        }
    }


def send_detection_to_api(payload, api_url=DEFAULT_API_URL):
    """
    Envoie les données de détection par requête HTTP POST à l'API fictive.
    Retourne un tuple : (succes: bool, status_code: int, record_id: str, message: str)
    """
    try:
        data_bytes = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            api_url,
            data=data_bytes,
            headers={
                "Content-Type": "application/json; charset=UTF-8",
                "Accept": "application/json",
                "User-Agent": "RaspberryPi-PersonDetector/1.0"
            },
            method="POST"
        )

        with urllib.request.urlopen(req, timeout=API_TIMEOUT_SECONDS) as response:
            status_code = response.getcode()
            resp_body = response.read().decode("utf-8", errors="replace")
            try:
                resp_json = json.loads(resp_body)
                record_id = str(resp_json.get("id", "N/A"))
            except json.JSONDecodeError:
                record_id = "N/A"

            return (
                True,
                status_code,
                record_id,
                f"HTTP {status_code} (Enregistrement BDD simulé ID={record_id})"
            )

    except urllib.error.HTTPError as e:
        return (False, e.code, "ERR", f"Erreur HTTP {e.code}: {e.reason}")
    except urllib.error.URLError as e:
        return (False, 0, "OFFLINE", f"Erreur réseau / API injoignable: {e.reason}")
    except Exception as e:
        return (False, 0, "ERR", f"Erreur inattendue API: {str(e)}")
