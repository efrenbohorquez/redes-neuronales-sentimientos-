"""
Módulo para entrenamiento y visualización de modelos
Incluye división de datos, entrenamiento y gráficas de métricas
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, Dict, Any, List
import tensorflow as tf
from tensorflow import keras
from sklearn.model_selection import train_test_split
import time
from datetime import datetime
import os

class TrainingPipeline:
    """Pipeline completo para entrenamiento de modelos"""
    
    def __init__(self, config=None):
        self.config = config
        self.history = None
        self.training_time = 0
        self.model = None
        
    def split_data(self, X: np.ndarray, y: np.ndarray, 
                   test_size=0.2, val_size=0.1, random_state=42) -> Tuple:
        """
        Dividir datos en conjuntos de entrenamiento, validación y prueba
        
        Args:
            X: Características
            y: Etiquetas
            test_size: Proporción para conjunto de prueba
            val_size: Proporción para conjunto de validación (del total)
            random_state: Semilla para reproducibilidad
        
        Returns:
            X_train, X_val, X_test, y_train, y_val, y_test
        """
        print("🔄 Dividiendo datos en conjuntos de entrenamiento, validación y prueba...")
        
        # Estratificación para balancear clases
        stratify = y if len(y.shape) == 1 else np.argmax(y, axis=1)
        
        # Primera división: separar conjunto de prueba
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=random_state,
            stratify=stratify
        )
        
        # Segunda división: separar entrenamiento de validación
        val_size_adjusted = val_size / (1 - test_size)  # Ajustar proporción
        stratify_temp = y_temp if len(y_temp.shape) == 1 else np.argmax(y_temp, axis=1)
        
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp,
            test_size=val_size_adjusted,
            random_state=random_state,
            stratify=stratify_temp
        )
        
        print(f"📊 División completada:")
        print(f"   Entrenamiento: {X_train.shape[0]} muestras ({X_train.shape[0]/X.shape[0]*100:.1f}%)")
        print(f"   Validación: {X_val.shape[0]} muestras ({X_val.shape[0]/X.shape[0]*100:.1f}%)")
        print(f"   Prueba: {X_test.shape[0]} muestras ({X_test.shape[0]/X.shape[0]*100:.1f}%)")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def train_model(self, model: keras.Model, X_train: np.ndarray, y_train: np.ndarray,
                   X_val: np.ndarray, y_val: np.ndarray, epochs=10, batch_size=32,
                   callbacks=None, verbose=1) -> keras.callbacks.History:
        """
        Entrenar modelo con datos de entrenamiento y validación
        """
        print(f"🚀 Iniciando entrenamiento del modelo...")
        print(f"   Épocas: {epochs}")
        print(f"   Batch size: {batch_size}")
        print(f"   Muestras de entrenamiento: {X_train.shape[0]}")
        print(f"   Muestras de validación: {X_val.shape[0]}")
        
        # Registrar tiempo de inicio
        start_time = time.time()
        
        # Entrenar modelo
        history = model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=verbose,
            shuffle=True
        )
        
        # Calcular tiempo de entrenamiento
        self.training_time = time.time() - start_time
        
        print(f"✅ Entrenamiento completado en {self.training_time:.2f} segundos")
        
        # Guardar historia y modelo
        self.history = history
        self.model = model
        
        return history
    
    def plot_training_history(self, history: keras.callbacks.History = None, 
                             save_path=None, show_plot=True):
        """
        Graficar métricas de entrenamiento y validación
        """
        if history is None:
            history = self.history
        
        if history is None:
            print("❌ No hay historial de entrenamiento disponible")
            return
        
        # Configurar el plot
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Métricas de Entrenamiento y Validación', fontsize=16, fontweight='bold')
        
        # Métricas disponibles
        metrics = list(history.history.keys())
        train_metrics = [m for m in metrics if not m.startswith('val_')]
        
        # Plot 1: Pérdida (Loss)
        if 'loss' in train_metrics:
            axes[0, 0].plot(history.history['loss'], label='Entrenamiento', linewidth=2)
            if 'val_loss' in history.history:
                axes[0, 0].plot(history.history['val_loss'], label='Validación', linewidth=2)
            axes[0, 0].set_title('Pérdida del Modelo')
            axes[0, 0].set_xlabel('Época')
            axes[0, 0].set_ylabel('Pérdida')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)
        
        # Plot 2: Precisión (Accuracy)
        if 'accuracy' in train_metrics:
            axes[0, 1].plot(history.history['accuracy'], label='Entrenamiento', linewidth=2)
            if 'val_accuracy' in history.history:
                axes[0, 1].plot(history.history['val_accuracy'], label='Validación', linewidth=2)
            axes[0, 1].set_title('Precisión del Modelo')
            axes[0, 1].set_xlabel('Época')
            axes[0, 1].set_ylabel('Precisión')
            axes[0, 1].legend()
            axes[0, 1].grid(True, alpha=0.3)
        
        # Plot 3: Precision (si está disponible)
        if 'precision' in train_metrics:
            axes[1, 0].plot(history.history['precision'], label='Entrenamiento', linewidth=2)
            if 'val_precision' in history.history:
                axes[1, 0].plot(history.history['val_precision'], label='Validación', linewidth=2)
            axes[1, 0].set_title('Precision')
            axes[1, 0].set_xlabel('Época')
            axes[1, 0].set_ylabel('Precision')
            axes[1, 0].legend()
            axes[1, 0].grid(True, alpha=0.3)
        
        # Plot 4: Recall (si está disponible)
        if 'recall' in train_metrics:
            axes[1, 1].plot(history.history['recall'], label='Entrenamiento', linewidth=2)
            if 'val_recall' in history.history:
                axes[1, 1].plot(history.history['val_recall'], label='Validación', linewidth=2)
            axes[1, 1].set_title('Recall')
            axes[1, 1].set_xlabel('Época')
            axes[1, 1].set_ylabel('Recall')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        # Guardar gráfico si se especifica
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Gráfico guardado en: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def plot_learning_curves(self, history: keras.callbacks.History = None,
                           save_path=None, show_plot=True):
        """
        Crear gráfico de curvas de aprendizaje más detallado
        """
        if history is None:
            history = self.history
        
        if history is None:
            print("❌ No hay historial de entrenamiento disponible")
            return
        
        # Crear figura con subplots
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Gráfico de pérdida
        epochs = range(1, len(history.history['loss']) + 1)
        
        ax1.plot(epochs, history.history['loss'], 'bo-', label='Pérdida de entrenamiento', linewidth=2)
        if 'val_loss' in history.history:
            ax1.plot(epochs, history.history['val_loss'], 'ro-', label='Pérdida de validación', linewidth=2)
        
        ax1.set_title('Pérdida del Modelo', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Épocas')
        ax1.set_ylabel('Pérdida')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        # Encontrar mejor época
        if 'val_loss' in history.history:
            best_epoch = np.argmin(history.history['val_loss']) + 1
            best_loss = min(history.history['val_loss'])
            ax1.axvline(x=best_epoch, color='green', linestyle='--', alpha=0.7)
            ax1.text(best_epoch, best_loss, f'Mejor época: {best_epoch}', 
                    verticalalignment='bottom', fontweight='bold')
        
        # Gráfico de precisión
        if 'accuracy' in history.history:
            ax2.plot(epochs, history.history['accuracy'], 'bo-', label='Precisión de entrenamiento', linewidth=2)
            if 'val_accuracy' in history.history:
                ax2.plot(epochs, history.history['val_accuracy'], 'ro-', label='Precisión de validación', linewidth=2)
            
            ax2.set_title('Precisión del Modelo', fontsize=14, fontweight='bold')
            ax2.set_xlabel('Épocas')
            ax2.set_ylabel('Precisión')
            ax2.legend()
            ax2.grid(True, alpha=0.3)
            
            # Encontrar mejor precisión
            if 'val_accuracy' in history.history:
                best_acc_epoch = np.argmax(history.history['val_accuracy']) + 1
                best_accuracy = max(history.history['val_accuracy'])
                ax2.axvline(x=best_acc_epoch, color='green', linestyle='--', alpha=0.7)
                ax2.text(best_acc_epoch, best_accuracy, f'Mejor época: {best_acc_epoch}', 
                        verticalalignment='bottom', fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Curvas de aprendizaje guardadas en: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def print_training_summary(self, history: keras.callbacks.History = None):
        """
        Imprimir resumen detallado del entrenamiento
        """
        if history is None:
            history = self.history
        
        if history is None:
            print("❌ No hay historial de entrenamiento disponible")
            return
        
        print("\n" + "="*60)
        print("📊 RESUMEN DEL ENTRENAMIENTO")
        print("="*60)
        
        # Información general
        total_epochs = len(history.history['loss'])
        print(f"🕐 Tiempo total de entrenamiento: {self.training_time:.2f} segundos")
        print(f"📈 Épocas completadas: {total_epochs}")
        print(f"⏱️  Tiempo promedio por época: {self.training_time/total_epochs:.2f} segundos")
        
        # Métricas finales
        print("\n📋 Métricas finales:")
        for metric, values in history.history.items():
            if not metric.startswith('val_'):
                final_value = values[-1]
                print(f"   {metric.capitalize()}: {final_value:.4f}")
        
        # Métricas de validación finales
        print("\n🔍 Métricas de validación finales:")
        for metric, values in history.history.items():
            if metric.startswith('val_'):
                final_value = values[-1]
                metric_name = metric.replace('val_', '').capitalize()
                print(f"   {metric_name}: {final_value:.4f}")
        
        # Mejores métricas
        print("\n🏆 Mejores métricas durante el entrenamiento:")
        
        if 'val_loss' in history.history:
            best_loss_epoch = np.argmin(history.history['val_loss']) + 1
            best_loss = min(history.history['val_loss'])
            print(f"   Mejor pérdida de validación: {best_loss:.4f} (época {best_loss_epoch})")
        
        if 'val_accuracy' in history.history:
            best_acc_epoch = np.argmax(history.history['val_accuracy']) + 1
            best_accuracy = max(history.history['val_accuracy'])
            print(f"   Mejor precisión de validación: {best_accuracy:.4f} (época {best_acc_epoch})")
        
        # Detectar overfitting
        if 'val_loss' in history.history and len(history.history['loss']) > 5:
            train_loss_trend = np.mean(history.history['loss'][-3:]) - np.mean(history.history['loss'][:3])
            val_loss_trend = np.mean(history.history['val_loss'][-3:]) - np.mean(history.history['val_loss'][:3])
            
            print(f"\n🔬 Análisis de tendencias:")
            if val_loss_trend > 0 and train_loss_trend < 0:
                print("   ⚠️  Posible overfitting detectado")
                print("   💡 Considera usar regularización o early stopping")
            elif train_loss_trend > 0:
                print("   📈 El modelo aún está aprendiendo")
                print("   💡 Considera entrenar por más épocas")
            else:
                print("   ✅ Entrenamiento estable")
        
        print("="*60)
    
    def save_training_results(self, save_dir: str, model_name: str = "modelo"):
        """
        Guardar resultados completos del entrenamiento
        """
        if self.model is None or self.history is None:
            print("❌ No hay modelo o historial para guardar")
            return
        
        # Crear directorio si no existe
        os.makedirs(save_dir, exist_ok=True)
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base_name = f"{model_name}_{timestamp}"
        
        # Guardar modelo
        model_path = os.path.join(save_dir, f"{base_name}.h5")
        self.model.save(model_path)
        print(f"💾 Modelo guardado en: {model_path}")
        
        # Guardar historial
        history_path = os.path.join(save_dir, f"{base_name}_history.pkl")
        pd.DataFrame(self.history.history).to_pickle(history_path)
        print(f"📊 Historial guardado en: {history_path}")
        
        # Guardar gráficos
        plots_path = os.path.join(save_dir, f"{base_name}_training_plots.png")
        self.plot_training_history(save_path=plots_path, show_plot=False)
        
        learning_curves_path = os.path.join(save_dir, f"{base_name}_learning_curves.png")
        self.plot_learning_curves(save_path=learning_curves_path, show_plot=False)
        
        # Guardar resumen como texto
        summary_path = os.path.join(save_dir, f"{base_name}_summary.txt")
        with open(summary_path, 'w', encoding='utf-8') as f:
            f.write(f"Resumen de Entrenamiento - {model_name}\n")
            f.write(f"Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("="*50 + "\n\n")
            
            f.write(f"Tiempo total: {self.training_time:.2f} segundos\n")
            f.write(f"Épocas: {len(self.history.history['loss'])}\n\n")
            
            f.write("Métricas finales:\n")
            for metric, values in self.history.history.items():
                f.write(f"  {metric}: {values[-1]:.4f}\n")
        
        print(f"📄 Resumen guardado en: {summary_path}")
        print(f"✅ Todos los resultados guardados en: {save_dir}")

class ExperimentTracker:
    """Clase para seguimiento de múltiples experimentos"""
    
    def __init__(self):
        self.experiments = []
    
    def add_experiment(self, name: str, model_type: str, params: dict, 
                      history: keras.callbacks.History, training_time: float):
        """Agregar experimento al tracker"""
        experiment = {
            'name': name,
            'model_type': model_type,
            'params': params,
            'history': history,
            'training_time': training_time,
            'timestamp': datetime.now()
        }
        self.experiments.append(experiment)
    
    def compare_experiments(self, metric='val_accuracy'):
        """Comparar experimentos por métrica específica"""
        if not self.experiments:
            print("❌ No hay experimentos para comparar")
            return
        
        print(f"\n📊 Comparación de experimentos por {metric}:")
        print("="*80)
        
        results = []
        for exp in self.experiments:
            if metric in exp['history'].history:
                best_value = max(exp['history'].history[metric]) if 'accuracy' in metric else min(exp['history'].history[metric])
                results.append({
                    'name': exp['name'],
                    'model_type': exp['model_type'],
                    'best_value': best_value,
                    'training_time': exp['training_time']
                })
        
        # Ordenar por mejor métrica
        results.sort(key=lambda x: x['best_value'], reverse='accuracy' in metric)
        
        for i, result in enumerate(results, 1):
            print(f"{i}. {result['name']} ({result['model_type']})")
            print(f"   {metric}: {result['best_value']:.4f}")
            print(f"   Tiempo: {result['training_time']:.2f}s")
            print()

if __name__ == "__main__":
    # Ejemplo de uso
    print("🚀 Pipeline de entrenamiento listo para usar")
    print("Importa esta clase en tu notebook para entrenar modelos")