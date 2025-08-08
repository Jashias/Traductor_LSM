# ENTRENAMIENTO MODELO DINÁMICO CNN+LSTM CON DATOS DESDE CARPETAS
import os
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import TimeDistributed, Conv2D, MaxPooling2D, Flatten, LSTM, Dense, Dropout
from tensorflow.keras.regularizers import l2
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
import pickle

#Ruta base del dataset
TRAIN_PATH = r"C:\Users\jashi\OneDrive\Escritorio\PROYECTO DE RECIDENCIAS\DATASET_DINEMICO\train"
VALID_PATH = r"C:\Users\jashi\OneDrive\Escritorio\PROYECTO DE RECIDENCIAS\DATASET_DINEMICO\validation"

#Función para cargar secuencias desde las carpetas
def cargar_datos(path_base):
    X, y = [], []
    for letra in os.listdir(path_base):
        letra_path = os.path.join(path_base, letra)
        if not os.path.isdir(letra_path):
            continue
        for carpeta_seq in os.listdir(letra_path):
            puntos_path = os.path.join(letra_path, carpeta_seq, 'puntos.npy')
            if os.path.exists(puntos_path):
                puntos = np.load(puntos_path)
                if puntos.shape == (30, 63):  # (frames, 21 puntos * 3 coordenadas)
                    X.append(puntos)
                    y.append(letra)
    return np.array(X), np.array(y)

#Cargar los datos
X_train, y_train = cargar_datos(TRAIN_PATH)
X_val, y_val = cargar_datos(VALID_PATH)

#Codificar etiquetas
encoder = LabelEncoder()
y_train_encoded = encoder.fit_transform(y_train)
y_val_encoded = encoder.transform(y_val)

#Convertir a categórico
y_train_cat = tf.keras.utils.to_categorical(y_train_encoded)
y_val_cat = tf.keras.utils.to_categorical(y_val_encoded)

#Definir el modelo CNN + LSTM
modelo = Sequential([
    TimeDistributed(Dense(64, activation='relu'), input_shape=(30, 63)),
    LSTM(128, return_sequences=True, dropout=0.3, recurrent_dropout=0.2),
    LSTM(64, dropout=0.3),
    Dense(64, activation='relu', kernel_regularizer=l2(0.001)),
    Dropout(0.3),
    Dense(len(encoder.classes_), activation='softmax')
])

modelo.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])

#Configuracion Callbacks
early_stop = EarlyStopping(monitor='val_loss', patience=200, restore_best_weights=True)
reduce_lr = ReduceLROnPlateau(monitor='val_loss', factor=0.3, patience=20, min_lr=1e-6)

#Entrenamiento
modelo.fit(X_train, y_train_cat,
           validation_data=(X_val, y_val_cat),
           epochs=1000,
           batch_size=32,
           callbacks=[early_stop, reduce_lr])

#Guardar modelo y encoder
modelo.save('modelo_lsm_dinamico_mejorado.h5')
with open('encoder_dinamico.pkl', 'wb') as f:
    pickle.dump(encoder, f)
