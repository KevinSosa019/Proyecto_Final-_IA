import numpy as np
import pickle

class NeuralNetwork:
    def __init__(self, input_size, hidden_sizes, output_size=1):
        """
        Inicializa una red neuronal con arquitectura personalizada.

        input_size: número de entradas
        hidden_sizes: lista con el número de neuronas por capa oculta
        output_size: número de salidas (por defecto 1)
        """
        self.input_size = input_size
        self.hidden_sizes = hidden_sizes
        self.output_size = output_size
        
        # Inicialización de pesos y sesgos usando el método Xavier/Glorot
        self.weights = []
        self.biases = []
        layer_sizes = [input_size] + hidden_sizes + [output_size]
        for i in range(len(layer_sizes) - 1):
            std = np.sqrt(2.0 / (layer_sizes[i] + layer_sizes[i+1]))
            self.weights.append(np.random.randn(layer_sizes[i], layer_sizes[i+1]) * std)
            self.biases.append(np.zeros(layer_sizes[i+1]))

    def sigmoid(self, x):
        # Función de activación sigmoide (protegida contra overflow)
        return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
    
    def sigmoid_derivative(self, x):
        # Derivada de la sigmoide
        sx = self.sigmoid(x)
        return sx * (1 - sx)

    def forward(self, x):
        """
        Propagación hacia adelante de la red neuronal.
        Devuelve la salida final (después de activaciones).
        """
        self.activations = [x]
        self.zs = []
        
        # Propagación por capas ocultas con ReLU
        for i in range(len(self.weights) - 1):
            z = np.dot(self.activations[-1], self.weights[i]) + self.biases[i]
            self.zs.append(z)
            self.activations.append(np.maximum(0, z))  # Activación ReLU
            
        # Capa de salida con activación sigmoide
        z = np.dot(self.activations[-1], self.weights[-1]) + self.biases[-1]
        self.zs.append(z)
        self.activations.append(self.sigmoid(z))
        
        return self.activations[-1]

    def backward(self, x, y, learning_rate=0.01):
        """
        Propagación hacia atrás (entrenamiento) usando retropropagación.
        Ajusta los pesos y devuelve el error promedio absoluto.
        """
        m = x.shape[0]  # Tamaño del mini-lote
        output = self.forward(x)
        
        # Error en la capa de salida
        error = output - y
        delta = error * self.sigmoid_derivative(self.zs[-1])  # Derivada de la sigmoide
        
        # Propagación del error hacia atrás
        deltas = [delta]
        for i in reversed(range(len(self.hidden_sizes))):
            delta = np.dot(deltas[0], self.weights[i+1].T)
            delta *= (self.activations[i+1] > 0)  # Derivada de ReLU
            deltas.insert(0, delta)
        
        # Regularización L2 para evitar overfitting
        lambda_reg = 0.01
        for i in range(len(self.weights)):
            grad_w = np.dot(self.activations[i].T, deltas[i]) / m
            grad_w += (lambda_reg * self.weights[i])  # Regularización L2
            grad_b = np.mean(deltas[i], axis=0)

            # Actualización de pesos y sesgos
            self.weights[i] -= learning_rate * grad_w
            self.biases[i] -= learning_rate * grad_b
        
        return np.mean(np.abs(error))  # Retorna el error promedio absoluto

    def guardar_modelo(self, ruta="modelo.pkl"):
        """
        Guarda los parámetros del modelo (pesos y sesgos) en un archivo.
        """
        modelo = {
            'input_size': self.input_size,
            'hidden_sizes': self.hidden_sizes,
            'output_size': self.output_size,
            'weights': self.weights,
            'biases': self.biases
        }
        with open(ruta, 'wb') as f:
            pickle.dump(modelo, f)

    def cargar_modelo(self, ruta="modelo.pkl"):
        """
        Carga los parámetros del modelo desde un archivo.
        """
        with open(ruta, 'rb') as f:
            modelo = pickle.load(f)
        
        self.input_size = modelo['input_size']
        self.hidden_sizes = modelo['hidden_sizes']
        self.output_size = modelo['output_size']
        self.weights = modelo['weights']
        self.biases = modelo['biases']
