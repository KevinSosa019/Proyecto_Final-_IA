# Importa módulos necesarios
import os 
import numpy as np
from red_neuronal import NeuralNetwork      # Importa la clase de la red neuronal personalizada
from utils import cargar_imagen             # Función que convierte una imagen en un vector numérico
import pickle                               # Para guardar/cargar modelos con persistencia

# Función para cargar el dataset desde carpetas locales
def cargar_dataset():
    X = []  # Lista de características (imágenes convertidas a vectores)
    Y = []  # Lista de etiquetas (1 si es Kevin, 0 si es otra persona)

    # Carga imágenes de la carpeta "kevin" con etiqueta [1]
    for img in os.listdir("dataset/kevin"):
        X.append(cargar_imagen(f"dataset/kevin/{img}"))
        Y.append([1])

    # Carga imágenes de la carpeta "otros" con etiqueta [0]
    for img in os.listdir("dataset/otros"):
        X.append(cargar_imagen(f"dataset/otros/{img}"))
        Y.append([0])

    # Convierte las listas en arreglos de NumPy para su procesamiento
    return np.array(X), np.array(Y)

# Función para entrenar el modelo con early stopping
def entrenar_modelo(nn, X, Y, epochs=1000):
    print("🧠 Entrenando modelo...")
    mejor_loss = float('inf')     # Guarda la menor pérdida de validación encontrada
    paciencia = 20                # Número de épocas sin mejora antes de detener el entrenamiento
    contador = 0                  # Contador para early stopping

    # Mezcla aleatoriamente los datos
    idx = np.random.permutation(len(X))
    split = int(0.8 * len(X))     # 80% para entrenamiento, 20% para validación
    train_idx, val_idx = idx[:split], idx[split:]
    
    X_train, X_val = X[train_idx], X[val_idx]
    Y_train, Y_val = Y[train_idx], Y[val_idx]

    # Ciclo de entrenamiento
    for epoch in range(epochs):
        loss = 0

        # Entrenamiento por mini-batches de 32 imágenes
        for i in range(0, len(X_train), 32):
            batch_x = X_train[i:i+32]
            batch_y = Y_train[i:i+32]
            loss += nn.backward(batch_x, batch_y, learning_rate=0.01)  # Actualiza pesos

        # Evaluación con los datos de validación
        val_pred = nn.forward(X_val)
        val_loss = np.mean((val_pred - Y_val) ** 2)

        # Muestra cada 50 épocas la pérdida y precisión en validación
        if epoch % 50 == 0:
            accuracy = np.mean((val_pred > 0.5) == Y_val)
            print(f"Época {epoch}")
            print(f"Loss: {loss/len(X_train):.4f}")
            print(f"Precisión validación: {accuracy*100:.2f}%")

        # Verifica si hay mejora en la validación
        if val_loss < mejor_loss:
            mejor_loss = val_loss
            contador = 0
            nn.guardar_modelo()  # Guarda el mejor modelo hasta ahora
        else:
            contador += 1
            if contador >= paciencia:
                print("Entrenamiento detenido - No hay mejora")
                break

# -------------------
# Inicializa red neuronal con arquitectura definida
# -------------------
nn = NeuralNetwork(input_size=700*600, hidden_sizes=[256, 128, 64])

# -------------------
# Carga modelo entrenado o entrena uno nuevo
# -------------------
if os.path.exists("modelo.pkl"):
    print("🔄 Modelo entrenado encontrado. Cargando...")
    respuesta = input("¿Desea reentrenar el modelo? (s/n): ")

    if respuesta.lower() == 's':
        os.remove("modelo.pkl")          # Elimina el modelo anterior
        X, Y = cargar_dataset()          # Carga las imágenes
        entrenar_modelo(nn, X, Y, epochs=2000)  # Reentrena el modelo
        print("✅ Modelo reentrenado y guardado como modelo.pkl")
    else:
        nn.cargar_modelo()               # Carga el modelo desde disco
else:
    X, Y = cargar_dataset()
    entrenar_modelo(nn, X, Y, epochs=2000)
    print("✅ Modelo entrenado y guardado como modelo.pkl")

# ---------------------------
# Bucle para probar imágenes desde ruta ingresada
# ---------------------------
while True:
    # Pide la ruta de imagen al usuario
    ruta = input("\nRuta de imagen a probar (o escribe 'salir' para terminar): ").strip()

    if ruta.lower() == "salir":
        print("👋 Programa finalizado.")
        break

    # Verifica si el archivo existe
    if not os.path.exists(ruta):
        print("⚠️ Ruta no válida. Asegúrate de que la imagen exista.")
        continue

    try:
        test_img = cargar_imagen(ruta)       # Carga y preprocesa la imagen
        resultado = nn.forward(test_img)     # Pasa la imagen por la red neuronal

        print(f"\nValor de salida (ReLU): {resultado[0]:.4f}")  # Muestra valor de activación final

        # Clasifica según el umbral de 0.5
        if resultado > 0.5:
            print("✅ Es Kevin")
        else:
            print("❌ No es Kevin")
    except Exception as e:
        print(f"⚠️ Ocurrió un error al procesar la imagen: {e}")
