#!/bin/bash
# Script d'installation pour Raspberry Pi (caméra USB + Arduino Série + MobileNet SSD via OpenCV DNN)
set -e

echo "=== 1. Installation des paquets système (OpenCV + PySerial + Outils vidéo USB) ==="
sudo apt update
sudo apt install -y python3-opencv python3-numpy python3-serial v4l-utils wget tar

echo "=== 2. Configuration des droits d'accès au port série USB (Arduino) ==="
# Ajoute l'utilisateur courant au groupe dialout pour lire /dev/ttyACM0 ou /dev/ttyUSB0 sans sudo
sudo usermod -a -G dialout "$USER" || true

echo "=== 3. Téléchargement du modèle MobileNet SSD v2 (COCO) pour OpenCV ==="
mkdir -p models
cd models

if [ ! -f "frozen_inference_graph.pb" ]; then
    echo "Téléchargement des poids du modèle MobileNet SSD..."
    wget -O ssd_mobilenet_v2_coco.tar.gz "http://download.tensorflow.org/models/object_detection/ssd_mobilenet_v2_coco_2018_03_29.tar.gz"
    tar -xzf ssd_mobilenet_v2_coco.tar.gz --strip-components=1 ssd_mobilenet_v2_coco_2018_03_29/frozen_inference_graph.pb
    rm ssd_mobilenet_v2_coco.tar.gz
fi

if [ ! -f "ssd_mobilenet_v2_coco.pbtxt" ]; then
    echo "Téléchargement de la configuration du graphe..."
    wget -O ssd_mobilenet_v2_coco.pbtxt "https://raw.githubusercontent.com/opencv/opencv_extra/master/testdata/dnn/ssd_mobilenet_v2_coco_2018_03_29.pbtxt"
fi

cd ..
mkdir -p resultats/captures

echo ""
echo "=== 4. Vérification des périphériques (Caméra USB et Arduino) ==="
v4l2-ctl --list-devices || true
ls -l /dev/ttyACM* /dev/ttyUSB* 2>/dev/null || echo "Aucun Arduino détecté sur /dev/ttyACM* ou /dev/ttyUSB* pour l'instant."

echo ""
echo "Installation terminée avec succès ! Lancez le système avec :"
echo "python3 detect_trials.py"
