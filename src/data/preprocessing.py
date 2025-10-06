"""
Módulo de preprocesamiento de texto para análisis de sentimientos
Incluye limpieza, tokenización y diferentes tipos de vectorización
"""

import numpy as np
import pandas as pd
import re
import string
from typing import List, Tuple, Dict, Any
import pickle

# NLP libraries
import nltk
from nltk.corpus import stopwords
from nltk.tokenize import word_tokenize
from nltk.stem import PorterStemmer, WordNetLemmatizer

# Scikit-learn
from sklearn.feature_extraction.text import TfidfVectorizer, CountVectorizer
from sklearn.model_selection import train_test_split

# TensorFlow/Keras
import tensorflow as tf
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.utils import to_categorical

# Configuración
from config.config import Config

# Descargar recursos de NLTK (ejecutar solo una vez)
try:
    nltk.data.find('tokenizers/punkt')
    nltk.data.find('corpora/stopwords')
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('wordnet', quiet=True)
    nltk.download('omw-1.4', quiet=True)

class TextPreprocessor:
    """Clase para preprocesamiento completo de texto"""
    
    def __init__(self, max_features=10000, max_length=100, language='english'):
        self.max_features = max_features
        self.max_length = max_length
        self.language = language
        
        # Inicializar herramientas de NLP
        self.stop_words = set(stopwords.words(language))
        self.stemmer = PorterStemmer()
        self.lemmatizer = WordNetLemmatizer()
        
        # Tokenizer para secuencias
        self.tokenizer = None
        self.tfidf_vectorizer = None
        self.count_vectorizer = None
        
    def clean_text(self, text: str) -> str:
        """Limpieza básica de texto"""
        if pd.isna(text):
            return ""
        
        # Convertir a minúsculas
        text = text.lower()
        
        # Eliminar HTML tags
        text = re.sub(r'<.*?>', '', text)
        
        # Eliminar URLs
        text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)
        
        # Eliminar menciones y hashtags
        text = re.sub(r'@\w+|#\w+', '', text)
        
        # Eliminar números (opcional, se puede mantener si son relevantes)
        text = re.sub(r'\d+', '', text)
        
        # Eliminar puntuación y caracteres especiales
        text = re.sub(r'[^\w\s]', ' ', text)
        
        # Eliminar espacios múltiples
        text = re.sub(r'\s+', ' ', text).strip()
        
        return text
    
    def tokenize_text(self, text: str, remove_stopwords=True, 
                     apply_stemming=False, apply_lemmatization=True) -> List[str]:
        """Tokenización y procesamiento de texto"""
        # Tokenizar
        tokens = word_tokenize(text)
        
        # Filtrar tokens muy cortos
        tokens = [token for token in tokens if len(token) > 2]
        
        # Remover stopwords
        if remove_stopwords:
            tokens = [token for token in tokens if token not in self.stop_words]
        
        # Aplicar stemming
        if apply_stemming:
            tokens = [self.stemmer.stem(token) for token in tokens]
        
        # Aplicar lemmatización
        if apply_lemmatization:
            tokens = [self.lemmatizer.lemmatize(token) for token in tokens]
        
        return tokens
    
    def preprocess_texts(self, texts: List[str], **kwargs) -> List[str]:
        """Preprocesar lista de textos"""
        processed_texts = []
        
        for text in texts:
            # Limpiar texto
            clean_text = self.clean_text(text)
            
            # Tokenizar y procesar
            tokens = self.tokenize_text(clean_text, **kwargs)
            
            # Unir tokens de vuelta en texto
            processed_text = ' '.join(tokens)
            processed_texts.append(processed_text)
        
        return processed_texts

class TextVectorizer:
    """Clase para diferentes tipos de vectorización"""
    
    def __init__(self, max_features=10000, max_length=100):
        self.max_features = max_features
        self.max_length = max_length
        
        # Diferentes vectorizadores
        self.tokenizer = Tokenizer(num_words=max_features, oov_token='<OOV>')
        self.tfidf_vectorizer = TfidfVectorizer(max_features=max_features, stop_words='english')
        self.count_vectorizer = CountVectorizer(max_features=max_features, stop_words='english')
        
    def create_sequences(self, texts: List[str], fit=True) -> np.ndarray:
        """
        Crear secuencias de índices con padding
        Ideal para redes neuronales recurrentes (LSTM, GRU)
        """
        if fit:
            self.tokenizer.fit_on_texts(texts)
        
        # Convertir textos a secuencias de índices
        sequences = self.tokenizer.texts_to_sequences(texts)
        
        # Aplicar padding para igualar longitudes
        padded_sequences = pad_sequences(
            sequences, 
            maxlen=self.max_length, 
            padding='post', 
            truncating='post'
        )
        
        return padded_sequences
    
    def create_one_hot(self, texts: List[str], fit=True) -> np.ndarray:
        """
        Vectorización One-Hot
        Vector binario indicando presencia de palabras
        """
        if fit:
            self.count_vectorizer.fit(texts)
        
        # Crear matriz one-hot
        one_hot_matrix = self.count_vectorizer.transform(texts).toarray()
        
        # Convertir a binario (0 o 1)
        one_hot_matrix = (one_hot_matrix > 0).astype(int)
        
        return one_hot_matrix
    
    def create_tfidf(self, texts: List[str], fit=True) -> np.ndarray:
        """
        Vectorización TF-IDF
        Pondera la importancia de cada palabra
        """
        if fit:
            self.tfidf_vectorizer.fit(texts)
        
        # Crear matriz TF-IDF
        tfidf_matrix = self.tfidf_vectorizer.transform(texts).toarray()
        
        return tfidf_matrix
    
    def create_embeddings_matrix(self, embedding_path=None, embedding_dim=100):
        """
        Crear matriz de embeddings preentrenados
        Para usar con capas Embedding de Keras
        """
        if embedding_path is None:
            # Crear embeddings aleatorios como ejemplo
            vocab_size = min(len(self.tokenizer.word_index) + 1, self.max_features)
            embedding_matrix = np.random.normal(size=(vocab_size, embedding_dim))
            return embedding_matrix
        
        # TODO: Implementar carga de embeddings preentrenados (Word2Vec, GloVe)
        # embeddings_index = load_embeddings(embedding_path)
        # embedding_matrix = create_embedding_matrix(embeddings_index, self.tokenizer.word_index)
        
        pass
    
    def get_vocab_size(self) -> int:
        """Obtener tamaño del vocabulario"""
        return min(len(self.tokenizer.word_index) + 1, self.max_features)

class SentimentDataProcessor:
    """Clase principal para procesamiento de datos de sentimientos"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        
        self.preprocessor = TextPreprocessor(
            max_features=self.config.MAX_FEATURES,
            max_length=self.config.MAX_SEQUENCE_LENGTH
        )
        
        self.vectorizer = TextVectorizer(
            max_features=self.config.MAX_FEATURES,
            max_length=self.config.MAX_SEQUENCE_LENGTH
        )
        
    def create_sentiment_labels(self, scores: np.ndarray, binary=True) -> np.ndarray:
        """
        Crear etiquetas de sentimiento a partir de puntuaciones
        """
        if binary:
            # Clasificación binaria: positivo (4-5) vs negativo (1-2)
            # Excluir neutral (3) para simplificar
            labels = []
            for score in scores:
                if score >= 4:
                    labels.append(1)  # Positivo
                elif score <= 2:
                    labels.append(0)  # Negativo
                else:
                    labels.append(-1)  # Neutral (excluir)
            
            return np.array(labels)
        else:
            # Clasificación multiclase: 1-5 estrellas
            # Convertir a índices 0-4
            return scores - 1
    
    def prepare_data(self, df: pd.DataFrame, text_column='Text', 
                    score_column='Score', vectorization_type='sequences',
                    binary_classification=True) -> Tuple[np.ndarray, np.ndarray]:
        """
        Preparar datos completos para entrenamiento
        
        Args:
            df: DataFrame con los datos
            text_column: Nombre de la columna de texto
            score_column: Nombre de la columna de puntuación
            vectorization_type: 'sequences', 'one_hot', 'tfidf'
            binary_classification: True para binario, False para multiclase
        
        Returns:
            X: Características vectorizadas
            y: Etiquetas procesadas
        """
        print("🔄 Iniciando preprocesamiento de datos...")
        
        # Limpiar datos nulos
        df_clean = df.dropna(subset=[text_column, score_column]).copy()
        
        # Crear etiquetas de sentimiento
        labels = self.create_sentiment_labels(
            df_clean[score_column].values, 
            binary=binary_classification
        )
        
        # Filtrar datos neutros en clasificación binaria
        if binary_classification:
            mask = labels != -1
            df_clean = df_clean[mask]
            labels = labels[mask]
        
        print(f"📊 Datos después de limpieza: {len(df_clean)} muestras")
        
        # Preprocesar textos
        texts = df_clean[text_column].tolist()
        processed_texts = self.preprocessor.preprocess_texts(texts)
        
        print(f"✅ Textos preprocesados")
        
        # Vectorizar según el tipo especificado
        if vectorization_type == 'sequences':
            X = self.vectorizer.create_sequences(processed_texts, fit=True)
            print(f"🔢 Secuencias creadas: shape {X.shape}")
            
        elif vectorization_type == 'one_hot':
            X = self.vectorizer.create_one_hot(processed_texts, fit=True)
            print(f"🔢 One-Hot creado: shape {X.shape}")
            
        elif vectorization_type == 'tfidf':
            X = self.vectorizer.create_tfidf(processed_texts, fit=True)
            print(f"🔢 TF-IDF creado: shape {X.shape}")
            
        else:
            raise ValueError(f"Tipo de vectorización no válido: {vectorization_type}")
        
        # Convertir etiquetas a float32 para compatibilidad con TensorFlow
        y = labels.astype(np.float32)
        
        if not binary_classification:
            # Para clasificación multiclase, usar codificación categórica
            y = to_categorical(y, num_classes=5)
        
        print(f"🎯 Etiquetas preparadas: shape {y.shape}")
        
        return X, y
    
    def train_validation_split(self, X: np.ndarray, y: np.ndarray, 
                              validation_size=0.2, random_state=42) -> Tuple:
        """Dividir datos en entrenamiento y validación"""
        return train_test_split(
            X, y, 
            test_size=validation_size, 
            random_state=random_state,
            stratify=y if len(y.shape) == 1 else np.argmax(y, axis=1)
        )
    
    def save_vectorizer(self, filepath: str, vectorization_type='sequences'):
        """Guardar vectorizador entrenado"""
        if vectorization_type == 'sequences':
            with open(filepath, 'wb') as f:
                pickle.dump(self.vectorizer.tokenizer, f)
        elif vectorization_type == 'tfidf':
            with open(filepath, 'wb') as f:
                pickle.dump(self.vectorizer.tfidf_vectorizer, f)
        elif vectorization_type == 'one_hot':
            with open(filepath, 'wb') as f:
                pickle.dump(self.vectorizer.count_vectorizer, f)
    
    def load_vectorizer(self, filepath: str, vectorization_type='sequences'):
        """Cargar vectorizador guardado"""
        with open(filepath, 'rb') as f:
            if vectorization_type == 'sequences':
                self.vectorizer.tokenizer = pickle.load(f)
            elif vectorization_type == 'tfidf':
                self.vectorizer.tfidf_vectorizer = pickle.load(f)
            elif vectorization_type == 'one_hot':
                self.vectorizer.count_vectorizer = pickle.load(f)

def demonstrate_vectorizations(texts: List[str], max_samples=3):
    """Función de demostración de diferentes vectorizaciones"""
    print("📚 Demostración de diferentes tipos de vectorización\n")
    
    vectorizer = TextVectorizer(max_features=1000, max_length=10)
    
    # Secuencias con padding
    sequences = vectorizer.create_sequences(texts[:max_samples])
    print("🔢 Secuencias con padding:")
    print(f"Shape: {sequences.shape}")
    print(f"Ejemplo: {sequences[0]}")
    print()
    
    # One-Hot
    one_hot = vectorizer.create_one_hot(texts[:max_samples])
    print("🔥 One-Hot Encoding:")
    print(f"Shape: {one_hot.shape}")
    print(f"Suma por muestra (palabras únicas): {np.sum(one_hot, axis=1)}")
    print()
    
    # TF-IDF
    tfidf = vectorizer.create_tfidf(texts[:max_samples])
    print("📊 TF-IDF:")
    print(f"Shape: {tfidf.shape}")
    print(f"Suma por muestra: {np.sum(tfidf, axis=1)}")
    print()

if __name__ == "__main__":
    # Ejemplo de uso
    sample_texts = [
        "This product is amazing! I love it so much.",
        "Terrible quality, would not recommend to anyone.",
        "Average product, nothing special but decent value."
    ]
    
    demonstrate_vectorizations(sample_texts)