/*
 * Système de détection de mouvement HC-SR501 PIR - Arduino Uno R3
 * Transmet un événement série "MOTION_DETECTED" via USB lorsqu'un mouvement est détecté.
 */

const int PIR_PIN = 2;       // Broche numérique connectée à la sortie OUT du capteur HC-SR501
const int LED_PIN = 13;      // LED intégrée sur l'Arduino Uno R3 pour retour visuel

// Gestion anti-rebond / anti-spam côté matériel
const unsigned long COOLDOWN_MS = 8000; // Délai minimum (8 s) entre deux déclenchements
unsigned long lastTriggerTime = 0;
int pirState = LOW;          // État précédent du capteur

void setup() {
  pinMode(PIR_PIN, INPUT);
  pinMode(LED_PIN, OUTPUT);
  digitalWrite(LED_PIN, LOW);

  // Initialisation de la communication série USB à 9600 bauds
  Serial.begin(9600);
  while (!Serial) {
    ; // Attente du port série
  }

  // Note : Le capteur HC-SR501 nécessite environ 30 secondes au démarrage pour se stabiliser,
  // mais on envoie un message READY pour informer le script Python.
  Serial.println("ARDUINO_PIR_READY");
}

void loop() {
  int val = digitalRead(PIR_PIN);
  unsigned long currentTime = millis();

  if (val == HIGH) {
    digitalWrite(LED_PIN, HIGH); // Allume la LED tant que le signal PIR est haut

    // On déclenche uniquement sur un front montant ET si le délai de cooldown est écoulé
    if (pirState == LOW) {
      pirState = HIGH;
      if (lastTriggerTime == 0 || (currentTime - lastTriggerTime >= COOLDOWN_MS)) {
        lastTriggerTime = currentTime;
        Serial.println("MOTION_DETECTED");
      }
    }
  } else {
    digitalWrite(LED_PIN, LOW);
    if (pirState == HIGH) {
      pirState = LOW;
      Serial.println("MOTION_ENDED");
    }
  }

  delay(50); // Petite pause de lecture (50 ms)
}
