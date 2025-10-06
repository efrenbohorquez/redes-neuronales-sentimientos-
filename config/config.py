"""
Módulo de configuración para el proyecto de análisis de sentimientos
"""

import os
from pathlib import Path
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

class Config:
    """Configuración principal del proyecto"""
    
    # Rutas del proyecto
    BASE_DIR = Path(__file__).parent.parent
    DATA_DIR = BASE_DIR / "data"
    RAW_DATA_DIR = DATA_DIR / "raw"
    PROCESSED_DATA_DIR = DATA_DIR / "processed"
    MODELS_DIR = BASE_DIR / "models"
    
    # Crear directorios si no existen
    for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR]:
        dir_path.mkdir(parents=True, exist_ok=True)
    
    # Configuración de Kaggle
    KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME")
    KAGGLE_KEY = os.getenv("KAGGLE_KEY")
    DATASET_NAME = "snap/amazon-fine-food-reviews"
    
    # Configuración del modelo
    MAX_FEATURES = int(os.getenv("MAX_FEATURES", 10000))
    MAX_SEQUENCE_LENGTH = int(os.getenv("MAX_SEQUENCE_LENGTH", 100))
    EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", 100))
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", 32))
    EPOCHS = int(os.getenv("EPOCHS", 10))
    
    # Configuración de preprocesamiento
    TEST_SIZE = 0.2
    VALIDATION_SIZE = 0.1
    RANDOM_STATE = 42
    
    # Configuración de MLflow
    MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "./mlruns")
    
    @classmethod
    def get_data_file_path(cls, filename):
        """Obtener ruta completa de archivo de datos"""
        return cls.RAW_DATA_DIR / filename
    
    @classmethod
    def get_processed_file_path(cls, filename):
        """Obtener ruta completa de archivo procesado"""
        return cls.PROCESSED_DATA_DIR / filename
    
    @classmethod
    def get_model_path(cls, filename):
        """Obtener ruta completa de modelo"""
        return cls.MODELS_DIR / filename