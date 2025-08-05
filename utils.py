from PIL import Image  # Librería para trabajar con imágenes
import numpy as np     # Librería para manejar arreglos numéricos

# Función que carga y prepara una imagen para evaluarla con la red neuronal
def cargar_imagen(ruta, size=(700, 600)):
    # Abre la imagen desde la ruta dada y la convierte a escala de grises ('L')
    img = Image.open(ruta).convert('L')  
    
    # Redimensiona la imagen al tamaño especificado (700x600 píxeles)
    img = img.resize(size)
    
    # Convierte la imagen a un arreglo de numpy unidimensional (flattened)
    # y normaliza los valores de los píxeles entre 0 y 1
    return np.array(img).flatten() / 255.0

# Función que evalúa si una imagen es Kevin o no usando la red neuronal entrenada
def evaluar_modelo(nn, ruta):
    try:
        # Carga y procesa la imagen desde la ruta
        img = cargar_imagen(ruta)
        
        # Pasa la imagen por la red neuronal y obtiene el valor de salida
        # El reshape es necesario para adaptar la imagen al formato de entrada de la red
        resultado = nn.forward(img.reshape(1, -1))[0]
        
        # Imprime los resultados de forma amigable para el usuario
        print("\nResultados:")
        print(f"Confianza: {resultado:.4f}")
        print(f"Predicción: {'✅ Es Kevin' if resultado > 0.5 else '❌ No es Kevin'}")
        print(f"Certeza: {max(resultado, 1-resultado)*100:.2f}%")  # Muestra el nivel de certeza más alto
        
        # Devuelve True si es Kevin, False si no lo es
        return resultado > 0.5
    except Exception as e:
        # En caso de error (por ejemplo, si la ruta es inválida o no es una imagen), muestra el error
        print(f"Error al procesar imagen: {e}")
        return None
