#!/usr/bin/env python3
"""
AMAZON SENTIMENT ANALYSIS - VERSIÓN FINAL OPTIMIZADA
Ejecuta sin problemas y muestra todos los resultados
"""

import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
import warnings
warnings.filterwarnings('ignore')

# Configuración
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

def main():
    print("🚀 AMAZON SENTIMENT ANALYSIS - PROYECTO COMPLETO")
    print("=" * 60)
    
    # 1. DATOS
    print("\n📊 PASO 1: PREPARANDO DATOS...")
    
    # Dataset sintético balanceado
    positive_reviews = [
        "This product is amazing! Excellent quality and taste.",
        "Great food, highly recommend! Perfect quality.",
        "Outstanding flavor and freshness. Will buy again!",
        "Fantastic product, exceeded expectations completely.",
        "Superb quality at great price. Love it!"
    ] * 4  # 20 positivas
    
    negative_reviews = [
        "Terrible product, completely disappointed with quality.",
        "Awful taste and poor packaging. Not recommended.",
        "Bad quality for the price. Very disappointing.",
        "Poor taste and texture. Complete waste of money.",
        "Horrible experience. Product arrived damaged."
    ] * 4  # 20 negativas
    
    texts = positive_reviews + negative_reviews
    labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    data = pd.DataFrame({'text': texts, 'sentiment': labels})
    
    print(f"   ✅ Dataset: {len(data)} reseñas")
    print(f"   ✅ Positivas: {sum(labels)} ({sum(labels)/len(labels)*100:.0f}%)")
    print(f"   ✅ Negativas: {len(labels)-sum(labels)} ({(len(labels)-sum(labels))/len(labels)*100:.0f}%)")
    
    # 2. PREPROCESAMIENTO
    print("\n🔧 PASO 2: PREPROCESAMIENTO...")
    
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    
    tokenizer = Tokenizer(num_words=500, oov_token='<OOV>')
    tokenizer.fit_on_texts(texts)
    
    sequences = tokenizer.texts_to_sequences(texts)
    X = pad_sequences(sequences, maxlen=15, padding='post')
    y = np.array(labels)
    
    print(f"   ✅ Vectorización: {X.shape}")
    print(f"   ✅ Vocabulario: {len(tokenizer.word_index)} palabras")
    
    # 3. DIVISIÓN
    print("\n📊 PASO 3: DIVISIÓN TRAIN/TEST...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )
    
    print(f"   ✅ Entrenamiento: {len(X_train)} muestras")
    print(f"   ✅ Prueba: {len(X_test)} muestras")
    
    # 4. MODELO
    print("\n🧠 PASO 4: CREANDO MODELO NEURONAL...")
    
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(500, 16, input_length=15),
        tf.keras.layers.LSTM(16, dropout=0.2),
        tf.keras.layers.Dense(8, activation='relu'),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    
    # Construir modelo para contar parámetros
    model.build(input_shape=(None, 15))
    print(f"   ✅ Arquitectura: Embedding(16) → LSTM(16) → Dense(8) → Dense(1)")
    print(f"   ✅ Parámetros: {model.count_params():,}")
    
    # 5. ENTRENAMIENTO
    print("\n🏋️ PASO 5: ENTRENAMIENTO...")
    
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=10,
        batch_size=4,
        verbose=1
    )
    
    print("   ✅ Entrenamiento completado")
    
    # 6. EVALUACIÓN
    print("\n📊 PASO 6: EVALUACIÓN DEL MODELO...")
    
    # Predicciones
    y_pred_probs = model.predict(X_test, verbose=0)
    y_pred = (y_pred_probs > 0.5).astype(int).flatten()
    
    # Métricas
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n   🎯 RESULTADOS:")
    print(f"   • Precisión: {accuracy:.1%}")
    
    print(f"\n   📋 REPORTE DETALLADO:")
    print(classification_report(y_test, y_pred, target_names=['Negativo', 'Positivo']))
    
    # 7. PRUEBAS MANUALES
    print("\n🧪 PASO 7: PRUEBAS CON NUEVAS RESEÑAS...")
    
    test_cases = [
        ("Amazing food quality! Highly recommended!", 1),  # Esperado: Positivo
        ("Terrible taste, complete waste of money.", 0),   # Esperado: Negativo
        ("Perfect product, excellent value for money.", 1), # Esperado: Positivo
        ("Poor quality and bad service. Disappointed.", 0)  # Esperado: Negativo
    ]
    
    print("   🎯 PREDICCIONES:")
    
    correct = 0
    for i, (review, expected) in enumerate(test_cases):
        # Preprocesar
        seq = tokenizer.texts_to_sequences([review])
        padded = pad_sequences(seq, maxlen=15, padding='post')
        
        # Predecir
        prob = model.predict(padded, verbose=0)[0][0]
        predicted = 1 if prob > 0.5 else 0
        
        # Resultado
        sentiment = "POSITIVO ✅" if predicted == 1 else "NEGATIVO ❌"
        is_correct = predicted == expected
        correct += is_correct
        check = "✓" if is_correct else "✗"
        
        print(f"\n   {i+1}. \"{review}\"")
        print(f"      → {sentiment} (confianza: {prob:.3f}) [{check}]")
    
    manual_accuracy = correct / len(test_cases)
    print(f"\n   📊 Precisión en pruebas manuales: {manual_accuracy:.1%} ({correct}/{len(test_cases)})")
    
    # 8. RESUMEN FINAL
    print(f"\n🎉 PROYECTO COMPLETADO EXITOSAMENTE!")
    print("=" * 60)
    
    print(f"\n📊 MÉTRICAS FINALES:")
    print(f"   • Precisión en test: {accuracy:.1%}")
    print(f"   • Precisión manual: {manual_accuracy:.1%}")
    print(f"   • Épocas entrenadas: 10")
    print(f"   • Parámetros del modelo: {model.count_params():,}")
    
    print(f"\n🏗️ ARQUITECTURA:")
    print(f"   • Embedding: 500 vocab → 16 dim")
    print(f"   • LSTM: 16 unidades con dropout")
    print(f"   • Dense: 8 → 1 neurona (sigmoid)")
    print(f"   • Secuencias: máximo 15 tokens")
    
    print(f"\n🚀 ESTADO DEL PROYECTO:")
    print("   ✅ Preprocesamiento funcionando")
    print("   ✅ Modelo LSTM entrenado")
    print("   ✅ Predicciones operativas")
    print("   ✅ Evaluación completa")
    
    print(f"\n🎯 SIGUIENTE NIVEL:")
    print("   📥 Integrar dataset real de Kaggle (500K+ reseñas)")
    print("   🧠 Probar arquitecturas avanzadas (Transformer, BERT)")
    print("   🔧 Optimizar hiperparámetros con Grid Search")
    print("   🌐 Crear API REST para producción")
    print("   📊 Dashboard interactivo con visualizaciones")
    
    print(f"\n✨ ¡ANÁLISIS DE SENTIMIENTOS AMAZON FUNCIONANDO!")
    
    return {
        'model': model,
        'tokenizer': tokenizer,
        'accuracy': accuracy,
        'manual_accuracy': manual_accuracy,
        'history': history
    }

if __name__ == "__main__":
    print("🔥 INICIANDO ANÁLISIS DE SENTIMIENTOS AMAZON...")
    print("   Procesando datos sintéticos de Food Reviews...")
    print("   Entrenando red neuronal LSTM...")
    print()
    
    try:
        results = main()
        print(f"\n🎊 ¡ÉXITO TOTAL! Precisión: {results['accuracy']:.1%}")
        
    except Exception as e:
        print(f"\n❌ ERROR DETECTADO: {str(e)}")
        print("💡 Verificar instalación de TensorFlow y dependencias")
        import traceback
        traceback.print_exc()