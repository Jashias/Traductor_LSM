# MODELO ENTRENAMIENTO PARA LETRAS ESTÁTICAS DE LSM MEJORADO
import pandas as pd  # Para leer archivos CSV con los puntos de la mano
import numpy as np  # Para operaciones numéricas
import os  # Para manejar rutas de archivos
import tensorflow as tf  # Para crear y entrenar la red neuronal
import pickle  # Para guardar el codificador de etiquetas
from sklearn.preprocessing import LabelEncoder  # Para convertir letras a números
from tensorflow.keras.utils import to_categorical  # Para convertir etiquetas a codificación one-hot
from tensorflow.keras import regularizers  # Para usar regularización L2 en las capas del modelo

# Rutas del dataset (cambia según tu estructura)
TRAIN_DIR = r'C:\Users\jashi\OneDrive\Escritorio\PROYECTO DE RECIDENCIAS\DATASET_ESTATICO\train'
VALIDATION_DIR = r'C:\Users\jashi\OneDrive\Escritorio\PROYECTO DE RECIDENCIAS\DATASET_ESTATICO\validation'

# Función para cargar los datos de cada letra desde archivos CSV
def cargar_datos(directorio):
    X = []  # Lista para almacenar los puntos de la mano
    y = []  # Lista para almacenar las etiquetas (letras)
    for letra in os.listdir(directorio):  # Recorre cada carpeta (una por letra)
        carpeta_letra = os.path.join(directorio, letra)
        if os.path.isdir(carpeta_letra):  # Verifica que sea una carpeta válida
            for archivo in os.listdir(carpeta_letra):  # Recorre los archivos CSV
                if archivo.endswith('.csv'):
                    datos = pd.read_csv(os.path.join(carpeta_letra, archivo), header=None)
                    valores = datos.values.flatten()  # Convierte el CSV a un vector plano
                    puntos = valores[:-1].astype(np.float32)  # Extrae los puntos (x, y, z)
                    etiqueta = str(valores[-1])  # Extrae la letra como etiqueta
                    X.append(puntos)
                    y.append(etiqueta)
    return np.array(X), np.array(y)  # Retorna los datos y etiquetas como arrays de NumPy

# Cargar datos de entrenamiento y validación
X_train, y_train = cargar_datos(TRAIN_DIR)
X_val, y_val = cargar_datos(VALIDATION_DIR)

# Mostrar la cantidad de datos cargados
print(f"Datos cargados -> Entrenamiento: {X_train.shape}, Validación: {X_val.shape}")

# Función para normalizar los datos individualmente
def normalizar_individual(X):
    return np.array([(x - np.mean(x)) / np.std(x) for x in X])

# Aplicar la normalización a los conjuntos de datos
X_train = normalizar_individual(X_train)
X_val = normalizar_individual(X_val)

# Codificar etiquetas de letras a números
encoder = LabelEncoder()
y_train_encoded = encoder.fit_transform(y_train)  # Ajusta y transforma etiquetas de entrenamiento
y_val_encoded = encoder.transform(y_val)  # Transforma etiquetas de validación

# Convertir etiquetas codificadas a formato one-hot
y_train_cat = to_categorical(y_train_encoded)
y_val_cat = to_categorical(y_val_encoded)

# Función para agregar ruido gaussiano a los datos (data augmentation)
def augmentar_ruido(X, ruido=0.01):
    ruido_gauss = np.random.normal(0, ruido, X.shape)  # Crea ruido con distribución normal
    return X + ruido_gauss  # Suma el ruido a los datos originales

# Aplicar aumento de datos
X_train_aug = augmentar_ruido(X_train)  # Datos con ruido
X_train_final = np.concatenate([X_train, X_train_aug], axis=0)  # Combina originales + aumentados
y_train_final = np.concatenate([y_train_cat, y_train_cat], axis=0)  # Duplica etiquetas

# Crear el modelo neuronal con regularización L2 y Dropout para evitar sobreajuste
model = tf.keras.Sequential([
    tf.keras.layers.Input(shape=(63,)),  # 21 puntos * 3 coordenadas (x, y, z)
    tf.keras.layers.Dense(256, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    tf.keras.layers.Dropout(0.4),  # Desactiva el 40% de las neuronas para prevenir sobreentrenamiento
    tf.keras.layers.Dense(128, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    tf.keras.layers.Dropout(0.3),
    tf.keras.layers.Dense(64, activation='relu', kernel_regularizer=regularizers.l2(0.001)),
    tf.keras.layers.Dense(len(encoder.classes_), activation='softmax')  # Una neurona por clase (letra)
])

# Compilar el modelo con optimizador Adam y función de pérdida adecuada para clasificación multiclase
optimizer = tf.keras.optimizers.Adam(learning_rate=1e-4)
model.compile(optimizer=optimizer, loss='categorical_crossentropy', metrics=['accuracy'])

# Callbacks para detener el entrenamiento si no mejora y reducir el learning rate si se estanca
early_stopping = tf.keras.callbacks.EarlyStopping(monitor='val_loss', patience=200, restore_best_weights=True)
reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=20, verbose=1)

# Entrenar el modelo
history = model.fit(
    X_train_final, y_train_final,
    epochs=1000,  # Número máximo de épocas
    batch_size=16,  # Tamaño del lote
    validation_data=(X_val, y_val_cat),  # Datos de validación
    callbacks=[early_stopping, reduce_lr]  # Aplicar callbacks
)

# Guardar el modelo entrenado
model.save('modelo_estatico_lsm_mejorado.h5')
# Guardar el codificador de etiquetas (para decodificar en predicción)
with open('encoder_estatico.pkl', 'wb') as f:
    pickle.dump(encoder, f)

# Confirmación de guardado
print("Modelo y codificador guardados correctamente.")
