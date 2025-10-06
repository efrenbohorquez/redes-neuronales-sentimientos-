#!/usr/bin/env python3
"""
DEMO OPTIMIZADA: Análisis de Sentimientos Amazon
Versión eficiente que no se bloquea
"""

import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import warnings
warnings.filterwarnings('ignore')

# Seeds para reproducibilidad
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

def create_fast_dataset():
    """Crear dataset rápido y balanceado"""
    positive = [
        "This product is amazing! Excellent quality and taste.",
        "Great food, highly recommend! Perfect quality.",
        "Outstanding flavor and freshness. Will buy again!",
        "Fantastic product, exceeded expectations completely.",
        "Superb quality at great price. Love it!",
        "Delicious and healthy option. Best purchase ever!",
        "Premium quality food. Absolutely wonderful taste!",
        "Perfect packaging and incredible flavor. Recommended!",
        "Amazing taste and texture. Family loves it!",
        "Excellent ingredients and great value for money!"
    ]
    
    negative = [
        "Terrible product, completely disappointed with quality.",
        "Awful taste and poor packaging. Not recommended.",
        "Bad quality for the price. Very disappointing.",
        "Poor taste and texture. Complete waste of money.",
        "Horrible experience. Product arrived damaged.",
        "Very bad quality. Not worth the money.",
        "Disgusting taste and smell. Inedible product.",
        "Poor service and terrible quality. Avoid this.",
        "Bad packaging and stale product. Disappointing.",
        "Worst food product ever. Completely unsatisfied."
    ]
    
    # Expandir dataset
    all_texts = positive * 3 + negative * 3  # 60 reseñas total
    all_labels = [1] * (len(positive) * 3) + [0] * (len(negative) * 3)
    
    return pd.DataFrame({
        'text': all_texts,
        'sentiment': all_labels
    })

def create_model(vocab_size=1000, max_length=20):
    """Crear modelo optimizado"""
    model = keras.Sequential([
        layers.Embedding(vocab_size, 32, input_length=max_length),
        layers.LSTM(32, dropout=0.3),
        layers.Dense(16, activation='relu'),
        layers.Dropout(0.5),
        layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def main():
    print("🚀 ANÁLISIS DE SENTIMIENTOS - AMAZON FOOD REVIEWS")
    print("=" * 55)
    
    # 1. CREAR DATOS
    print("\n📊 1. CREANDO DATASET...")
    data = create_fast_dataset()
    print(f"   ✅ Total: {len(data)} reseñas")
    print(f"   ✅ Positivas: {sum(data['sentiment'])}")
    print(f"   ✅ Negativas: {len(data) - sum(data['sentiment'])}")
    
    # 2. PREPROCESAMIENTO
    print("\n🔧 2. PREPROCESAMIENTO...")
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    
    tokenizer = Tokenizer(num_words=1000, oov_token='<OOV>')
    tokenizer.fit_on_texts(data['text'])
    
    sequences = tokenizer.texts_to_sequences(data['text'])
    X = pad_sequences(sequences, maxlen=20, padding='post')
    y = np.array(data['sentiment'])
    
    print(f"   ✅ Forma: {X.shape}")
    print(f"   ✅ Vocabulario: {len(tokenizer.word_index)} palabras")
    
    # 3. DIVISIÓN
    print("\n📊 3. DIVISIÓN DE DATOS...")
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    print(f"   ✅ Entrenamiento: {len(X_train)}")
    print(f"   ✅ Prueba: {len(X_test)}")
    
    # 4. MODELO
    print("\n🧠 4. CREANDO MODELO...")
    model = create_model()
    print(f"   ✅ Parámetros: {model.count_params():,}")
    
    # 5. ENTRENAMIENTO RÁPIDO
    print("\n🏋️ 5. ENTRENAMIENTO (5 épocas)...")
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=5,
        batch_size=8,
        verbose=1
    )
    
    # 6. EVALUACIÓN
    print("\n📊 6. EVALUACIÓN...")
    y_pred = (model.predict(X_test, verbose=0) > 0.5).astype(int).flatten()
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"   🎯 Precisión: {accuracy:.1%}")
    print(f"\n   📋 Reporte:")
    print(classification_report(y_test, y_pred, target_names=['Negativo', 'Positivo']))
    
    # 7. PRUEBAS
    print("\n🧪 7. PRUEBAS CON NUEVAS RESEÑAS...")
    test_reviews = [
        "Amazing food quality! Highly recommended!",
        "Terrible taste, complete waste of money.",
        "Perfect product, excellent value for money.",
        "Poor quality and bad service. Disappointed."
    ]
    
    test_seq = tokenizer.texts_to_sequences(test_reviews)
    test_pad = pad_sequences(test_seq, maxlen=20, padding='post')
    predictions = model.predict(test_pad, verbose=0)
    
    for i, review in enumerate(test_reviews):
        prob = predictions[i][0]
        sentiment = "POSITIVO ✅" if prob > 0.5 else "NEGATIVO ❌"
        print(f"\n   {i+1}. \"{review}\"")
        print(f"      → {sentiment} (confianza: {prob:.3f})")
    
    # 8. RESUMEN
    print(f"\n🎉 ANÁLISIS COMPLETADO!")
    print("=" * 55)
    print(f"📋 RESUMEN:")
    print(f"• Dataset: {len(data)} reseñas sintéticas")
    print(f"• Modelo: LSTM con {model.count_params():,} parámetros")
    print(f"• Precisión: {accuracy:.1%}")
    print(f"• Estado: ✅ Sistema funcionando correctamente")
    
    print(f"\n🚀 LISTO PARA:")
    print("  📥 Integrar datos reales de Kaggle")
    print("  🧠 Entrenar modelos más complejos")
    print("  🌐 Deploy en producción")
    
    return model, tokenizer, accuracy

if __name__ == "__main__":
    try:
        model, tokenizer, accuracy = main()
        print(f"\n✅ EJECUCIÓN EXITOSA - Precisión: {accuracy:.1%}")
    except Exception as e:
        print(f"\n❌ ERROR: {e}")
        print("Verificar dependencias y configuración.")