"""
Módulo para evaluación de modelos y predicciones
Incluye métricas detalladas, matrices de confusión y análisis de resultados
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Tuple, List, Dict, Any
import tensorflow as tf
from tensorflow import keras
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, average_precision_score
)
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    """Clase para evaluación completa de modelos"""
    
    def __init__(self, model: keras.Model = None):
        self.model = model
        self.predictions = None
        self.true_labels = None
        self.prediction_probs = None
        
    def evaluate_model(self, X_test: np.ndarray, y_test: np.ndarray, 
                      verbose=1) -> Dict[str, float]:
        """
        Evaluar modelo en conjunto de prueba
        """
        if self.model is None:
            raise ValueError("❌ No se ha cargado ningún modelo")
        
        print("🔍 Evaluando modelo en conjunto de prueba...")
        
        # Evaluar con métricas de Keras
        test_results = self.model.evaluate(X_test, y_test, verbose=verbose)
        
        # Crear diccionario de resultados
        metric_names = self.model.metrics_names
        results = dict(zip(metric_names, test_results))
        
        print(f"✅ Evaluación completada")
        
        # Mostrar resultados
        print("\n📊 Resultados en conjunto de prueba:")
        for metric, value in results.items():
            print(f"   {metric.capitalize()}: {value:.4f}")
        
        return results
    
    def make_predictions(self, X_test: np.ndarray, y_test: np.ndarray = None,
                        threshold=0.5) -> Tuple[np.ndarray, np.ndarray]:
        """
        Realizar predicciones y calcular probabilidades
        """
        if self.model is None:
            raise ValueError("❌ No se ha cargado ningún modelo")
        
        print("🎯 Realizando predicciones...")
        
        # Obtener probabilidades
        prediction_probs = self.model.predict(X_test, verbose=0)
        
        # Convertir probabilidades a predicciones binarias/multiclase
        if len(prediction_probs.shape) == 1 or prediction_probs.shape[1] == 1:
            # Clasificación binaria
            predictions = (prediction_probs.flatten() > threshold).astype(int)
        else:
            # Clasificación multiclase
            predictions = np.argmax(prediction_probs, axis=1)
        
        # Guardar para análisis posterior
        self.predictions = predictions
        self.true_labels = y_test
        self.prediction_probs = prediction_probs
        
        print(f"✅ Predicciones completadas: {len(predictions)} muestras")
        
        return predictions, prediction_probs
    
    def calculate_detailed_metrics(self, y_true: np.ndarray, y_pred: np.ndarray,
                                 binary_classification=True) -> Dict[str, Any]:
        """
        Calcular métricas detalladas de clasificación
        """
        print("📈 Calculando métricas detalladas...")
        
        metrics = {}
        
        if binary_classification:
            # Métricas para clasificación binaria
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision'] = precision_score(y_true, y_pred, average='binary')
            metrics['recall'] = recall_score(y_true, y_pred, average='binary')
            metrics['f1_score'] = f1_score(y_true, y_pred, average='binary')
            
            # Métricas específicas por clase
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            metrics['true_negatives'] = tn
            metrics['false_positives'] = fp
            metrics['false_negatives'] = fn
            metrics['true_positives'] = tp
            
            # Métricas adicionales
            metrics['specificity'] = tn / (tn + fp) if (tn + fp) > 0 else 0
            metrics['sensitivity'] = tp / (tp + fn) if (tp + fn) > 0 else 0
            metrics['ppv'] = tp / (tp + fp) if (tp + fp) > 0 else 0  # Positive Predictive Value
            metrics['npv'] = tn / (tn + fn) if (tn + fn) > 0 else 0  # Negative Predictive Value
            
        else:
            # Métricas para clasificación multiclase
            metrics['accuracy'] = accuracy_score(y_true, y_pred)
            metrics['precision_macro'] = precision_score(y_true, y_pred, average='macro')
            metrics['precision_micro'] = precision_score(y_true, y_pred, average='micro')
            metrics['precision_weighted'] = precision_score(y_true, y_pred, average='weighted')
            
            metrics['recall_macro'] = recall_score(y_true, y_pred, average='macro')
            metrics['recall_micro'] = recall_score(y_true, y_pred, average='micro')
            metrics['recall_weighted'] = recall_score(y_true, y_pred, average='weighted')
            
            metrics['f1_macro'] = f1_score(y_true, y_pred, average='macro')
            metrics['f1_micro'] = f1_score(y_true, y_pred, average='micro')
            metrics['f1_weighted'] = f1_score(y_true, y_pred, average='weighted')
        
        return metrics
    
    def plot_confusion_matrix(self, y_true: np.ndarray, y_pred: np.ndarray,
                            class_names=None, normalize=False, 
                            save_path=None, show_plot=True):
        """
        Crear matriz de confusión visualizada
        """
        # Calcular matriz de confusión
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            title = 'Matriz de Confusión Normalizada'
            fmt = '.2f'
        else:
            title = 'Matriz de Confusión'
            fmt = 'd'
        
        # Crear gráfico
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt=fmt, cmap='Blues', 
                   xticklabels=class_names, yticklabels=class_names)
        
        plt.title(title, fontsize=14, fontweight='bold')
        plt.xlabel('Predicción', fontsize=12)
        plt.ylabel('Real', fontsize=12)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Matriz de confusión guardada en: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
    
    def plot_roc_curve(self, y_true: np.ndarray, y_probs: np.ndarray,
                      save_path=None, show_plot=True):
        """
        Crear curva ROC para clasificación binaria
        """
        if len(y_probs.shape) > 1 and y_probs.shape[1] > 1:
            # Para clasificación multiclase, usar probabilidad de clase positiva
            y_probs = y_probs[:, 1]
        elif len(y_probs.shape) > 1:
            y_probs = y_probs.flatten()
        
        # Calcular curva ROC
        fpr, tpr, thresholds = roc_curve(y_true, y_probs)
        roc_auc = auc(fpr, tpr)
        
        # Crear gráfico
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'Curva ROC (AUC = {roc_auc:.2f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Tasa de Falsos Positivos')
        plt.ylabel('Tasa de Verdaderos Positivos')
        plt.title('Curva ROC', fontsize=14, fontweight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Curva ROC guardada en: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return roc_auc
    
    def plot_precision_recall_curve(self, y_true: np.ndarray, y_probs: np.ndarray,
                                   save_path=None, show_plot=True):
        """
        Crear curva Precision-Recall
        """
        if len(y_probs.shape) > 1 and y_probs.shape[1] > 1:
            y_probs = y_probs[:, 1]
        elif len(y_probs.shape) > 1:
            y_probs = y_probs.flatten()
        
        # Calcular curva Precision-Recall
        precision, recall, thresholds = precision_recall_curve(y_true, y_probs)
        ap_score = average_precision_score(y_true, y_probs)
        
        # Crear gráfico
        plt.figure(figsize=(8, 6))
        plt.plot(recall, precision, color='blue', lw=2,
                label=f'Precision-Recall (AP = {ap_score:.2f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title('Curva Precision-Recall', fontsize=14, fontweight='bold')
        plt.legend(loc="lower left")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Curva Precision-Recall guardada en: {save_path}")
        
        if show_plot:
            plt.show()
        else:
            plt.close()
        
        return ap_score
    
    def generate_classification_report(self, y_true: np.ndarray, y_pred: np.ndarray,
                                     class_names=None, save_path=None):
        """
        Generar reporte detallado de clasificación
        """
        report = classification_report(y_true, y_pred, target_names=class_names,
                                     output_dict=True)
        
        print("\n📋 Reporte de Clasificación:")
        print("="*60)
        print(classification_report(y_true, y_pred, target_names=class_names))
        
        if save_path:
            with open(save_path, 'w') as f:
                f.write("REPORTE DE CLASIFICACIÓN\n")
                f.write("="*50 + "\n")
                f.write(classification_report(y_true, y_pred, target_names=class_names))
            print(f"📄 Reporte guardado en: {save_path}")
        
        return report
    
    def analyze_predictions(self, X_test: np.ndarray, y_test: np.ndarray, 
                          text_samples=None, sample_size=10):
        """
        Analizar predicciones con ejemplos específicos
        """
        if self.predictions is None or self.prediction_probs is None:
            print("❌ Primero ejecuta make_predictions()")
            return
        
        print(f"\n🔍 Análisis de predicciones (mostrando {sample_size} ejemplos):")
        print("="*80)
        
        # Obtener índices aleatorios
        indices = np.random.choice(len(y_test), size=min(sample_size, len(y_test)), 
                                 replace=False)
        
        for i, idx in enumerate(indices, 1):
            true_label = y_test[idx]
            pred_label = self.predictions[idx]
            pred_prob = self.prediction_probs[idx]
            
            if len(pred_prob.shape) > 0 and len(pred_prob) > 1:
                confidence = np.max(pred_prob)
            else:
                confidence = pred_prob if pred_label == 1 else 1 - pred_prob
            
            status = "✅" if true_label == pred_label else "❌"
            
            print(f"{i}. {status} Real: {true_label} | Predicción: {pred_label} | Confianza: {confidence:.3f}")
            
            if text_samples is not None and idx < len(text_samples):
                sample_text = text_samples[idx][:100] + "..." if len(text_samples[idx]) > 100 else text_samples[idx]
                print(f"   Texto: {sample_text}")
            
            print()
    
    def create_evaluation_summary(self, y_true: np.ndarray, y_pred: np.ndarray,
                                y_probs: np.ndarray = None, binary_classification=True) -> Dict:
        """
        Crear resumen completo de evaluación
        """
        print("\n📊 RESUMEN COMPLETO DE EVALUACIÓN")
        print("="*60)
        
        summary = {}
        
        # Métricas básicas
        metrics = self.calculate_detailed_metrics(y_true, y_pred, binary_classification)
        summary['metrics'] = metrics
        
        print("🎯 Métricas principales:")
        print(f"   Accuracy: {metrics['accuracy']:.4f}")
        if binary_classification:
            print(f"   Precision: {metrics['precision']:.4f}")
            print(f"   Recall: {metrics['recall']:.4f}")
            print(f"   F1-Score: {metrics['f1_score']:.4f}")
        else:
            print(f"   Precision (weighted): {metrics['precision_weighted']:.4f}")
            print(f"   Recall (weighted): {metrics['recall_weighted']:.4f}")
            print(f"   F1-Score (weighted): {metrics['f1_weighted']:.4f}")
        
        # Análisis de la matriz de confusión
        cm = confusion_matrix(y_true, y_pred)
        summary['confusion_matrix'] = cm
        
        print(f"\n🔍 Análisis de errores:")
        if binary_classification:
            tn, fp, fn, tp = cm.ravel()
            total = tn + fp + fn + tp
            print(f"   Verdaderos Negativos: {tn} ({tn/total*100:.1f}%)")
            print(f"   Falsos Positivos: {fp} ({fp/total*100:.1f}%)")
            print(f"   Falsos Negativos: {fn} ({fn/total*100:.1f}%)")
            print(f"   Verdaderos Positivos: {tp} ({tp/total*100:.1f}%)")
        
        # Métricas ROC/AUC si hay probabilidades
        if y_probs is not None and binary_classification:
            roc_auc = auc(*roc_curve(y_true, y_probs.flatten() if len(y_probs.shape) > 1 else y_probs)[:2])
            ap_score = average_precision_score(y_true, y_probs.flatten() if len(y_probs.shape) > 1 else y_probs)
            
            summary['roc_auc'] = roc_auc
            summary['average_precision'] = ap_score
            
            print(f"\n📈 Métricas de probabilidad:")
            print(f"   ROC AUC: {roc_auc:.4f}")
            print(f"   Average Precision: {ap_score:.4f}")
        
        print("="*60)
        
        return summary

class PredictionAnalyzer:
    """Clase para análisis avanzado de predicciones"""
    
    def __init__(self, model: keras.Model, vectorizer=None):
        self.model = model
        self.vectorizer = vectorizer
    
    def predict_single_text(self, text: str, preprocess_func=None) -> Dict:
        """
        Predecir sentimiento de un texto individual
        """
        if self.vectorizer is None:
            raise ValueError("❌ Se necesita un vectorizador para procesar texto")
        
        # Preprocesar texto si se proporciona función
        if preprocess_func:
            processed_text = preprocess_func([text])
        else:
            processed_text = [text]
        
        # Vectorizar texto
        if hasattr(self.vectorizer, 'texts_to_sequences'):
            # Para tokenizer de Keras
            from tensorflow.keras.preprocessing.sequence import pad_sequences
            sequence = self.vectorizer.texts_to_sequences(processed_text)
            X = pad_sequences(sequence, maxlen=100)  # Ajustar según configuración
        else:
            # Para vectorizadores de sklearn
            X = self.vectorizer.transform(processed_text)
        
        # Realizar predicción
        prob = self.model.predict(X, verbose=0)
        pred = (prob > 0.5).astype(int) if len(prob.shape) == 1 or prob.shape[1] == 1 else np.argmax(prob, axis=1)
        
        result = {
            'text': text,
            'prediction': pred[0],
            'probability': prob[0],
            'confidence': float(np.max(prob)) if len(prob.shape) > 1 else float(prob[0] if pred[0] == 1 else 1 - prob[0])
        }
        
        return result
    
    def batch_predict_with_analysis(self, texts: List[str], true_labels=None,
                                  preprocess_func=None) -> pd.DataFrame:
        """
        Predecir lote de textos con análisis detallado
        """
        results = []
        
        for i, text in enumerate(texts):
            result = self.predict_single_text(text, preprocess_func)
            result['index'] = i
            
            if true_labels is not None:
                result['true_label'] = true_labels[i]
                result['correct'] = result['prediction'] == result['true_label']
            
            results.append(result)
        
        return pd.DataFrame(results)

def demonstrate_evaluation():
    """Función de demostración del módulo de evaluación"""
    print("🔍 Módulo de evaluación listo para usar")
    print("Características principales:")
    print("- Métricas detalladas de clasificación")
    print("- Matrices de confusión visualizadas")
    print("- Curvas ROC y Precision-Recall")
    print("- Análisis de predicciones individuales")
    print("- Reportes completos de evaluación")

if __name__ == "__main__":
    demonstrate_evaluation()