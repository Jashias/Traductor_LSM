# Importación de librerías necesarias
import cv2  # Librería para captura y procesamiento de video/imágenes
import mediapipe as mp  # Librería de Google para visión artificial (detección de manos)
import numpy as np  # Librería para manejo de arreglos y matrices
import os  # Para manejo del sistema de archivos
import time  # Para generar timestamps únicos

# Configuración del directorio donde se guardarán los datos
BASE_DIR = r'C:\Users\jashi\OneDrive\Escritorio\PROYECTO DE RECIDENCIAS\DATASET_DINEMICO\validation'

# Crea la carpeta base si no existe
os.makedirs(BASE_DIR, exist_ok=True)  

# Número de frames que se capturarán por secuencia
SECUENCIA_FRAMES = 30  

# Inicializar el módulo de manos de MediaPipe
mp_hands = mp.solutions.hands  # Acceso al modelo de detección de manos
hands = mp_hands.Hands(
    static_image_mode=False,  # Modo dinámico (procesa video, no imágenes fijas)
    max_num_hands=1,  # Detecta solo una mano
    min_detection_confidence=0.7,  # Confianza mínima para detección inicial
    min_tracking_confidence=0.7  # Confianza mínima para el seguimiento continuo
)
mp_draw = mp.solutions.drawing_utils  # Herramientas para dibujar puntos y conexiones

# Iniciar la cámara
cap = cv2.VideoCapture(0)  # Usa la cámara por defecto
cap.set(3, 640)  # Establece ancho de captura a 640 píxeles
cap.set(4, 480)  # Establece alto de captura a 480 píxeles

# Instrucciones para el usuario
print("Presiona una tecla (a-z, ñ, j, z, etc.) para iniciar la grabación de la secuencia.")
print("Presiona ESC para salir.")

# Variables de control
modo_captura = False  # Indica si se está grabando una secuencia
letra_actual = ""  # Letra que se está grabando
secuencia = []  # Lista para almacenar los puntos de cada frame
frames_guardados = []  # Lista para guardar imágenes de cada frame

# Bucle principal de captura
while True:
    ret, frame = cap.read()  # Captura un frame
    if not ret:
        break  # Si no se puede capturar, salir del bucle

    frame = cv2.flip(frame, 1)  # Voltea horizontalmente (efecto espejo)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convierte a RGB para MediaPipe
    results = hands.process(frame_rgb)  # Procesa el frame y detecta la mano

    key = cv2.waitKey(1) & 0xFF  # Espera entrada del teclado
    if key == 27:  # Tecla ESC para salir
        break

    # Si no está capturando y se presiona una letra dinamica
    if not modo_captura and (97 <= key <= 122 or key == 241):
        letra_actual = chr(key).upper()  # Convierte a mayúscula
        print(f"Iniciando captura de secuencia para: {letra_actual}")
        modo_captura = True  # Activa modo de captura
        secuencia = []  # Reinicia lista de puntos
        frames_guardados = []  # Reinicia lista de imágenes

    # Si hay una mano detectada
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            h, w, _ = frame.shape  # Obtiene dimensiones de la imagen

            # Dibuja las conexiones entre puntos
            for connection in mp_hands.HAND_CONNECTIONS:
                start_idx, end_idx = connection
                x1 = int(hand_landmarks.landmark[start_idx].x * w)
                y1 = int(hand_landmarks.landmark[start_idx].y * h)
                x2 = int(hand_landmarks.landmark[end_idx].x * w)
                y2 = int(hand_landmarks.landmark[end_idx].y * h)
                cv2.line(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

            # Dibuja los puntos claves
            for idx, lm in enumerate(hand_landmarks.landmark):
                cx = int(lm.x * w)
                cy = int(lm.y * h)
                cv2.circle(frame, (cx, cy), 6, (255, 0, 0), cv2.FILLED)
                cv2.putText(frame, str(idx), (cx - 10, cy - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

            # Si está en modo de captura, guardar puntos y frame
            if modo_captura:
                puntos = []  # Lista para un solo frame
                for lm in hand_landmarks.landmark:
                    puntos.extend([lm.x, lm.y, lm.z])  # Guarda coordenadas x, y, z
                secuencia.append(puntos)  # Añade al conjunto de la secuencia
                frames_guardados.append(frame.copy())  # Guarda imagen del frame actual

                # Mensaje en pantalla de grabación
                cv2.putText(frame, f"Grabando: {len(secuencia)}/{SECUENCIA_FRAMES}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

                # Si ya se capturaron todos los frames
                if len(secuencia) >= SECUENCIA_FRAMES:
                    timestamp = int(time.time())  # Marca de tiempo única
                    carpeta = os.path.join(BASE_DIR, letra_actual, f"{letra_actual}_{timestamp}")
                    os.makedirs(carpeta, exist_ok=True)  # Crea carpeta para la secuencia

                    # Guardar puntos como archivo .npy
                    npy_path = os.path.join(carpeta, "puntos.npy")
                    np.save(npy_path, np.array(secuencia))
                    print(f"Secuencia guardada: {npy_path}")

                    # Guardar imagen final como resumen visual
                    resumen_path = os.path.join(carpeta, "resumen.jpg")
                    cv2.imwrite(resumen_path, frames_guardados[-1])
                    print(f"Imagen resumen guardada: {resumen_path}")

                    # Guardar todos los frames como imágenes individuales
                    for idx, img in enumerate(frames_guardados):
                        frame_path = os.path.join(carpeta, f"frame_{idx}.jpg")
                        cv2.imwrite(frame_path, img)

                    print(f"Se guardaron {SECUENCIA_FRAMES} imágenes en {carpeta}")

                    # Reiniciar variables para capturar otra letra
                    modo_captura = False
                    secuencia = []
                    frames_guardados = []
                    letra_actual = ""
    elif modo_captura:
        # Si no se detecta mano mientras se está grabando
        cv2.putText(frame, "Mano no detectada", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

    # Mostrar frame en pantalla
    cv2.imshow("Captura de Gestos - LSM", frame)

# Liberar cámara y cerrar ventanas al finalizar
cap.release()
cv2.destroyAllWindows()
