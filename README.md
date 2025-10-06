# 🚀 Análisis de Sentimientos - Amazon Fine Food Reviews

Proyecto de ciencia de datos para análisis de sentimientos usando redes neuronales con el dataset de Amazon Fine Food Reviews de Kaggle.

## 📋 Descripción del Proyecto

Este proyecto implementa un sistema completo de análisis de sentimientos utilizando técnicas de procesamiento de lenguaje natural (NLP) y redes neuronales profundas. El objetivo es clasificar automáticamente las reseñas de productos alimenticios de Amazon en diferentes categorías de sentimiento.

## 🎯 Objetivos

- Implementar modelos de redes neuronales para análisis de sentimientos
- Explorar y visualizar patrones en el dataset de reseñas
- Comparar diferentes arquitecturas de deep learning (LSTM, GRU, Transformers)
- Crear pipelines reproducibles de procesamiento de datos
- Desarrollar métricas de evaluación comprehensivas

## 🛠️ Tecnologías Utilizadas

- **Python 3.8+**: Lenguaje principal
- **TensorFlow/Keras**: Redes neuronales y deep learning
- **Pandas & NumPy**: Manipulación de datos
- **NLTK/spaCy**: Procesamiento de lenguaje natural
- **Matplotlib/Seaborn**: Visualización de datos
- **Jupyter Notebooks**: Análisis interactivo
- **Kaggle API**: Descarga de datasets

## 📁 Estructura del Proyecto

```
PROYECTO AMAZON REDNEURONAL/
├── .github/
│   └── copilot-instructions.md      # Instrucciones para Copilot
├── config/
│   └── config.py                    # Configuración del proyecto
├── data/
│   ├── raw/                         # Datos originales de Kaggle
│   └── processed/                   # Datos procesados
├── models/                          # Modelos entrenados
├── notebooks/
│   └── 01_analisis_sentimientos_amazon.ipynb  # Notebook principal
├── src/
│   ├── data/
│   │   └── download_data.py         # Script de descarga de datos
│   ├── models/                      # Módulos de modelos
│   └── visualization/               # Herramientas de visualización
├── .env.example                     # Ejemplo de variables de entorno
├── .gitignore                       # Archivos a ignorar por Git
├── requirements.txt                 # Dependencias del proyecto
└── README.md                        # Este archivo
```

## 🚀 Inicio Rápido

### 1. Configuración del Entorno

```bash
# Clonar el repositorio
git clone https://github.com/efrenbohorquez/redes-neuronales-sentimientos-.git
cd "redes-neuronales-sentimientos-"

# Crear entorno virtual (recomendado)
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# Instalar dependencias
pip install -r requirements.txt
```

### 2. Configuración de Kaggle API

Para acceder al dataset de Amazon Fine Food Reviews:

1. **Crear cuenta en Kaggle**: [kaggle.com](https://www.kaggle.com)

2. **Obtener API Token**:
   - Ve a tu perfil → Account → API
   - Haz clic en "Create New API Token"
   - Descarga el archivo `kaggle.json`

3. **Configurar credenciales**:
   ```bash
   # Windows
   mkdir %USERPROFILE%\.kaggle
   copy kaggle.json %USERPROFILE%\.kaggle\
   
   # Linux/Mac
   mkdir ~/.kaggle
   cp kaggle.json ~/.kaggle/
   chmod 600 ~/.kaggle/kaggle.json
   ```

4. **O usar variables de entorno**:
   ```bash
   # Copiar archivo de ejemplo
   cp .env.example .env
   
   # Editar .env con tus credenciales
   KAGGLE_USERNAME=tu_usuario
   KAGGLE_KEY=tu_clave_api
   ```

### 3. Descargar y Explorar Datos

```python
# Ejecutar en Python o Jupyter
from src.data.download_data import KaggleDataDownloader

downloader = KaggleDataDownloader()
if downloader.setup_kaggle_credentials():
    downloader.download_dataset()
    df = downloader.load_data()
```

### 4. Ejecutar Análisis

Abre el notebook principal:
```bash
jupyter notebook notebooks/01_analisis_sentimientos_amazon.ipynb
```

## 📊 Dataset

**Amazon Fine Food Reviews** contiene:
- **568,454 reseñas** de productos alimenticios
- **Período**: Octubre 1999 - Octubre 2012
- **Columnas principales**:
  - `Text`: Texto completo de la reseña
  - `Summary`: Resumen de la reseña
  - `Score`: Puntuación (1-5 estrellas)
  - `UserId`: ID del usuario
  - `ProductId`: ID del producto

## 🧠 Modelos Implementados

### 1. Modelos Base
- **Bag of Words + Logistic Regression**
- **TF-IDF + SVM**

### 2. Redes Neuronales
- **LSTM (Long Short-Term Memory)**
- **GRU (Gated Recurrent Unit)**
- **Bidirectional LSTM**

### 3. Modelos Avanzados
- **CNN-LSTM Híbrido**
- **Attention Mechanisms**
- **Pre-trained Embeddings** (Word2Vec, GloVe)

## 📈 Métricas de Evaluación

- **Accuracy**: Precisión general del modelo
- **Precision/Recall**: Por clase de sentimiento
- **F1-Score**: Balance precision-recall
- **Matriz de Confusión**: Errores de clasificación
- **Curvas ROC**: Rendimiento binario/multiclase

## 🔄 Pipeline de Procesamiento

1. **Descarga de datos** desde Kaggle API
2. **Exploración** y análisis descriptivo
3. **Limpieza** de texto (stopwords, puntuación, etc.)
4. **Tokenización** y vectorización
5. **División** train/validation/test
6. **Entrenamiento** de modelos
7. **Evaluación** y comparación
8. **Visualización** de resultados

## 🎯 Clasificación de Sentimientos

| Puntuación | Sentimiento | Descripción |
|------------|-------------|-------------|
| 1-2 ⭐     | Negativo    | Reseñas desfavorables |
| 3 ⭐⭐⭐      | Neutral     | Opiniones mixtas |
| 4-5 ⭐     | Positivo    | Reseñas favorables |

## 🔧 Configuración Avanzada

### Variables de Entorno (.env)
```bash
# Kaggle API
KAGGLE_USERNAME=tu_usuario
KAGGLE_KEY=tu_clave

# Modelo
MAX_FEATURES=10000
MAX_SEQUENCE_LENGTH=100
EMBEDDING_DIM=100
BATCH_SIZE=32
EPOCHS=10

# MLflow (opcional)
MLFLOW_TRACKING_URI=./mlruns
```

### Hiperparámetros del Modelo
Edita `config/config.py` para ajustar:
- Tamaño de vocabulario
- Longitud de secuencias
- Dimensiones de embeddings
- Arquitectura de red neuronal

## 📝 Uso del Notebook

El notebook principal incluye:

1. **Configuración inicial** y carga de librerías
2. **Descarga automática** del dataset
3. **Exploración visual** de los datos
4. **Preprocesamiento** de texto
5. **Entrenamiento** de modelos
6. **Evaluación** y comparación
7. **Visualización** de resultados

## 🤝 Contribución

1. Fork del proyecto
2. Crear rama feature (`git checkout -b feature/nueva-caracteristica`)
3. Commit cambios (`git commit -am 'Agregar nueva característica'`)
4. Push a la rama (`git push origin feature/nueva-caracteristica`)
5. Crear Pull Request

## 📄 Licencia

Este proyecto está bajo la Licencia MIT - ver el archivo [LICENSE](LICENSE) para más detalles.

## 🙋‍♂️ Soporte

Si tienes preguntas o problemas:

1. **Revisa la documentación** en este README
2. **Consulta los issues** del repositorio
3. **Crea un nuevo issue** con detalles del problema

## 🎓 Referencias

- [Amazon Fine Food Reviews Dataset](https://www.kaggle.com/snap/amazon-fine-food-reviews)
- [TensorFlow Documentation](https://tensorflow.org)
- [Keras Guides](https://keras.io/guides/)
- [NLTK Book](https://www.nltk.org/book/)

---

**¡Feliz análisis de sentimientos! 🎉**