#FRAME LETAS ESTATICAS
import cv2  # Importa OpenCV para el manejo de imágenes y cámara
import mediapipe as mp  # Importa MediaPipe para el procesamiento de manos
import os  # Módulo para manejar directorios
import pandas as pd  # Librería para manejar datos y archivos CSV
import time  # Para pausas temporales en la captura

# RUTA PARA GUARDAR IMAGENES
BASE_DIR = r'C:\Users\jashi\OneDrive\Escritorio\PROYECTO DE RECIDENCIAS\DATASET_ESTATICO\validation'  
NUM_CAPTURAS = 500  # Número máximo de capturas (imágenes y CSV) por letra

# CREA LA CARPETA EN CASO DE QUE NO EXISTA
os.makedirs(BASE_DIR, exist_ok=True) 

# Inicializar MediaPipe Hands
mp_hands = mp.solutions.hands  # Accede al módulo de manos de MediaPipe
hands = mp_hands.Hands(static_image_mode=False, max_num_hands=1, 
                       min_detection_confidence=0.7, min_tracking_confidence=0.7) # Configura el detector de manos
mp_draw = mp.solutions.drawing_utils  # dibujar las conexiones de la mano

# INICIA CAMARA
cap = cv2.VideoCapture(0)  # Inicia la cámara (índice 0 por defecto)
cap.set(3, 640)  # Establece el ancho del video a 640 píxeles
cap.set(4, 480)  # Establece el alto del video a 480 píxeles

# VARIABLES DE CONTROL
modo_captura = False  # Indica si estamos en modo de captura
letra_actual = ""  # Letra actual que se está capturando
contador = 0  # Contador de capturas realizadas

# Instrucción de uso para el usuario
print("Presiona una tecla (a-z, ñ) para capturar gestos. Presiona ESC para salir.")  

# FUNCION PARA GUARDAR LOS PUNTOS EN ARCHIVO CSV
def guardar_csv(letra, puntos, index):
    carpeta = os.path.join(BASE_DIR, letra)  # Crea ruta de carpeta para la letra
    os.makedirs(carpeta, exist_ok=True)  # Crea la carpeta si no existe
    archivo = os.path.join(carpeta, f"{letra}_{index}.csv")  # Ruta del archivo CSV
    df = pd.DataFrame([puntos])  # Convierte los puntos en un DataFrame
    df.to_csv(archivo, index=False, header=False)  # Guarda como CSV sin encabezados ni índice
    print(f" Guardado CSV: {archivo}")  # Confirmación por consola

# FUNCION PARA GUARDAR LAS IMAGENES DE LA CAMARA
def guardar_imagen_completa(frame, letra, index):
    carpeta = os.path.join(BASE_DIR, letra)  # Ruta de la carpeta para la letra
    os.makedirs(carpeta, exist_ok=True)  # Crea la carpeta si no existe
    archivo = os.path.join(carpeta, f"{letra}_{index}.jpg")  # Ruta del archivo de imagen
    cv2.imwrite(archivo, frame)  # Guarda la imagen capturada
    print(f" Guardado Imagen: {archivo}")  # Confirmación por consola

# BUCLE PRINCIPAL DE CAPTURA
while True:
    ret, frame = cap.read()  # Lee un frame de la cámara
    if not ret:
        break  # Si no se pudo leer, se sale del bucle

    frame = cv2.flip(frame, 1)  # Invierte horizontalmente la imagen (modo espejo)
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)  # Convierte de BGR a RGB
    resultados = hands.process(frame_rgb)  # Procesa la imagen para detectar manos

# Espera una tecla, y toma solo los 8 bits menos significativos
    key = cv2.waitKey(1) & 0xFF  
    if key == 27:  # Tecla ESC para salir
        break

    # SI DETECTA UNA MANO
    if resultados.multi_hand_landmarks:
        for hand_landmarks in resultados.multi_hand_landmarks:

            # DIBUJA LOS PUNTOS
            color = (0, 255, 0) if modo_captura else (255, 0, 0)  # Verde si se está capturando, azul si no
            mp_draw.draw_landmarks(frame, hand_landmarks, mp_hands.HAND_CONNECTIONS,
                                   mp_draw.DrawingSpec(color=color, thickness=2, circle_radius=3),
                                   mp_draw.DrawingSpec(color=color, thickness=2))  # Dibuja la mano con conexiones

            for idx, landmark in enumerate(hand_landmarks.landmark):
                x = int(landmark.x * frame.shape[1])  # Coordenada X (escalada a pixeles)
                y = int(landmark.y * frame.shape[0])  # Coordenada Y (escalada a pixeles)
                cv2.putText(frame, str(idx), (x-10, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0,0,255), 1)  # Muestra el número del punto en rojo

            # CAPTURA DE DATOS
            if modo_captura and contador < NUM_CAPTURAS:
                puntos = []
                for punto in hand_landmarks.landmark:
                    puntos.extend([punto.x, punto.y, punto.z])  # Guarda las coordenadas x, y, z
                puntos.append(letra_actual)  # Añade la letra como etiqueta

                guardar_csv(letra_actual, puntos, contador)  # Guarda los puntos en CSV
                guardar_imagen_completa(frame, letra_actual, contador)  # Guarda la imagen

                cv2.putText(frame, f"{letra_actual} - {contador}/{NUM_CAPTURAS}",
                            (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)  # Muestra el progreso en pantalla

                contador += 1  # Aumenta el contador
                time.sleep(0.03)  # Pequeña pausa para evitar capturas duplicadas

            if contador >= NUM_CAPTURAS:
                print(f" Capturas completas para {letra_actual}")  # Mensaje de finalización
                modo_captura = False  # Detiene el modo de captura
                letra_actual = ""  # Reinicia la letra actual
                contador = 0  # Reinicia el contador

    else:
        if modo_captura:
            print(" Mano no detectada, intenta mostrarla más claramente.")  # Mensaje si no se detecta la mano

    # INICIAR CAPTURA AL PRESIONAR UNA LETRA
    if not modo_captura and (97 <= key <= 122 or key == 241):  # Letras a-z y ñ (ASCII)
        letra_actual = chr(key).upper()  # Convierte a mayúscula
        print(f" Iniciando captura para: {letra_actual}")  # Muestra qué letra se está capturando

        carpeta = os.path.join(BASE_DIR, letra_actual)  # Ruta para esa letra
        os.makedirs(carpeta, exist_ok=True)  # Crea carpeta si no existe
        # Detecta cuántas imágenes ya existen
        archivos_existentes = [f for f in os.listdir(carpeta) if f.endswith('.jpg')]  # Cuenta los archivos .jpg
        contador = len(archivos_existentes)  # Comienza desde donde se quedó
        if contador >= NUM_CAPTURAS:
            print(f" Ya hay {contador} imágenes en la carpeta {letra_actual}. No se capturarán más.")  # No se captura si ya hay suficientes
            modo_captura = False
            letra_actual = ""
        else:
            modo_captura = True  # Activa modo de captura

    cv2.imshow("Captura de Gestos - LSM", frame)  # Muestra la ventana de cámara

cap.release()  # Libera la cámara
cv2.destroyAllWindows()  # Cierra las ventanas abiertas de OpenCV
