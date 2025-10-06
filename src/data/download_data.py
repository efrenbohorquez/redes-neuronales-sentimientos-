"""
Script para descargar y configurar datos de Amazon Fine Food Reviews desde Kaggle
"""

import os
import zipfile
import pandas as pd
from pathlib import Path
import kaggle
from dotenv import load_dotenv

# Cargar variables de entorno
load_dotenv()

class KaggleDataDownloader:
    """Clase para manejar la descarga de datos desde Kaggle"""
    
    def __init__(self, dataset_name="snap/amazon-fine-food-reviews"):
        self.dataset_name = dataset_name
        self.data_dir = Path("data/raw")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
    def setup_kaggle_credentials(self):
        """Configurar credenciales de Kaggle"""
        kaggle_dir = Path.home() / ".kaggle"
        kaggle_dir.mkdir(exist_ok=True)
        
        # Verificar si existen las credenciales
        kaggle_json = kaggle_dir / "kaggle.json"
        if not kaggle_json.exists():
            print("⚠️  Necesitas configurar tus credenciales de Kaggle.")
            print("1. Ve a https://www.kaggle.com/account")
            print("2. Haz clic en 'Create New API Token'")
            print("3. Guarda el archivo kaggle.json en:", kaggle_dir)
            print("4. O configura las variables KAGGLE_USERNAME y KAGGLE_KEY en .env")
            return False
        return True
        
    def download_dataset(self):
        """Descargar dataset de Kaggle"""
        try:
            print(f"📥 Descargando dataset: {self.dataset_name}")
            kaggle.api.dataset_download_files(
                self.dataset_name, 
                path=self.data_dir, 
                unzip=True
            )
            print("✅ Dataset descargado exitosamente")
            return True
        except Exception as e:
            print(f"❌ Error al descargar dataset: {e}")
            return False
            
    def load_data(self):
        """Cargar y explorar el dataset"""
        csv_file = self.data_dir / "Reviews.csv"
        if csv_file.exists():
            print("📊 Cargando dataset...")
            df = pd.read_csv(csv_file)
            print(f"Dataset cargado: {df.shape[0]} filas, {df.shape[1]} columnas")
            print("\nPrimeras 5 filas:")
            print(df.head())
            print("\nInformación del dataset:")
            print(df.info())
            return df
        else:
            print("❌ Archivo Reviews.csv no encontrado")
            return None

def main():
    """Función principal"""
    print("🚀 Configurando datos de Amazon Fine Food Reviews")
    
    downloader = KaggleDataDownloader()
    
    # Configurar credenciales
    if not downloader.setup_kaggle_credentials():
        return
    
    # Descargar dataset
    if downloader.download_dataset():
        # Cargar y explorar datos
        df = downloader.load_data()
        
        if df is not None:
            print("\n🎯 Dataset listo para análisis de sentimientos!")
            print("Columnas principales para el análisis:")
            print("- 'Text': Texto de las reseñas")
            print("- 'Score': Puntuación (1-5 estrellas)")
            print("- 'Summary': Resumen de la reseña")

if __name__ == "__main__":
    main()