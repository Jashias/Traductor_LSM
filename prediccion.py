import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import time

# Función para guardar el texto reconocido en un archivo
def guardar_texto(texto, nombre_archivo="texto_reconocido.txt"):
    with open(nombre_archivo, 'w', encoding='utf-8') as f:
        f.write(texto)

# Cargar modelos y encoders con manejo de errores
try:
    modelo_estatico = tf.keras.models.load_model('modelo_estatico_lsm_mejorado.h5')
    with open('encoder_estatico.pkl', 'rb') as f:
        encoder_estatico = pickle.load(f)

    modelo_dinamico = tf.keras.models.load_model('modelo_lsm_dinamico_mejorado.h5')
    with open('encoder_dinamico.pkl', 'rb') as f:
        encoder_dinamico = pickle.load(f)
except Exception as e:
    print(f"Error cargando modelos o encoders: {e}")
    exit(1)

# Inicializar MediaPipe
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(static_image_mode=False,
                       max_num_hands=1,
                       min_detection_confidence=0.7,
                       min_tracking_confidence=0.7)
mp_draw = mp.solutions.drawing_utils
SECUENCIA_FRAMES = 30
# Cámara
cap = cv2.VideoCapture(0)
cap.set(3, 640)
cap.set(4, 480)

# Variables
secuencia = []
texto_actual = ""
ultima_letra_dinamica = ""
ultima_letra_estatica = ""
tiempo_ultima_letra = time.time()

def normalizar_individual(frame):
    frame = np.array(frame)
    return (frame - np.mean(frame)) / (np.std(frame) + 1e-6)

def normalizar_secuencia(secuencia):
    sec = np.array(secuencia)
    media = np.mean(sec, axis=0)
    std = np.std(sec, axis=0) + 1e-6
    return (sec - media) / std

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    h, w, _ = frame.shape
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(frame_rgb)

    letra_estatica = "?"
    letra_dinamica = "?"

    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS)

            puntos_frame = []
            for lm in hand_landmarks.landmark:
                puntos_frame.extend([lm.x, lm.y, lm.z])

            # Modelo Estático
            puntos_norm = normalizar_individual(puntos_frame).reshape(1, -1)
            pred_estatico = modelo_estatico.predict(puntos_norm, verbose=0)
            confianza_estatica = np.max(pred_estatico)
            clase_estatica = np.argmax(pred_estatico)

            if confianza_estatica > 0.8:
                letra_estatica = encoder_estatico.inverse_transform([clase_estatica])[0]

            # Modelo Dinámico
            secuencia.append(puntos_frame)
            if len(secuencia) == SECUENCIA_FRAMES:
                sec_norm = normalizar_secuencia(secuencia).reshape(1, SECUENCIA_FRAMES, 63)
                pred_dinamico = modelo_dinamico.predict(sec_norm, verbose=0)
                confianza_dinamica = np.max(pred_dinamico)
                clase_dinamica = np.argmax(pred_dinamico)
                if confianza_dinamica > 0.8:
                    letra_dinamica = encoder_dinamico.inverse_transform([clase_dinamica])[0]

                    if letra_dinamica != ultima_letra_dinamica or time.time() - tiempo_ultima_letra > 1.5:
                        texto_actual += letra_dinamica
                        ultima_letra_dinamica = letra_dinamica
                        tiempo_ultima_letra = time.time()

                secuencia = []

        if letra_dinamica == "?" and letra_estatica != "?":
            if letra_estatica != ultima_letra_estatica or time.time() - tiempo_ultima_letra > 1.5:
                texto_actual += letra_estatica
                ultima_letra_estatica = letra_estatica
                tiempo_ultima_letra = time.time()

    else:
        letra_estatica = "?"
        letra_dinamica = "?"
        secuencia = []
        cv2.putText(frame, "Mano no detectada", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    letra_mostrar = letra_dinamica if letra_dinamica != "?" else letra_estatica
    cv2.putText(frame, letra_mostrar, (int(w / 2 - 30), 100),
                cv2.FONT_HERSHEY_SIMPLEX, 3, (0, 0, 255), 6)

    # Fondo semitransparente para texto completo
    overlay = frame.copy()
    cv2.rectangle(overlay, (5, h - 50), (w - 5, h - 5), (0, 0, 0), -1)
    alpha = 0.6
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    # Texto completo en blanco
    cv2.putText(frame, f"Texto: {texto_actual}", (10, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)

    cv2.imshow("Traductor LSM Dinamico y Estatico", frame)

    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        guardar_texto(texto_actual)
        break
    elif key == ord('b') and len(texto_actual) > 0:
        texto_actual = texto_actual[:-1]
    elif key == ord('c'):
        texto_actual = ""
    elif key == ord('r'):
        secuencia = []
        print("Secuencia dinámica reiniciada")

cap.release()
cv2.destroyAllWindows()
