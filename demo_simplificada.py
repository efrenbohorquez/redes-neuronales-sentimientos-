#!/usr/bin/env python3
"""
Demostración simplificada del análisis de sentimientos
Usando métodos básicos confirmados
"""

import sys
import os
import numpy as np
import pandas as pd
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import tensorflow as tf

# Configurar seeds
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# Importar módulos básicos
from src.data.preprocessing import TextPreprocessor, TextVectorizer

def main():
    print('🚀 DEMOSTRACIÓN SIMPLIFICADA: ANÁLISIS DE SENTIMIENTOS')
    print('=' * 60)
    
    # 1. CREAR DATOS SINTÉTICOS
    print('\n📊 1. DATOS SINTÉTICOS...')
    
    positive_reviews = [
        "This product is absolutely amazing! Best quality food.",
        "Excellent taste and great value. Highly recommended!",
        "Perfect quality, fast delivery. Very happy!",
        "Outstanding flavor and freshness. Will buy again!",
        "Great product, exceeded expectations. Five stars!",
        "Delicious and healthy option. Love this brand!",
        "Premium quality at reasonable price. Fantastic!",
        "Best food product online. Superb quality!",
        "Amazing taste and texture. Perfect for family.",
        "Excellent ingredients and packaging. Top quality!"
    ]
    
    negative_reviews = [
        "Terrible product, completely disappointed.",
        "Awful taste and poor packaging. Not recommended.",
        "Bad quality for the price. Very disappointed.",
        "Poor taste and texture. Waste of money.",
        "Horrible experience. Product damaged and tasteless.",
        "Very bad quality. Not worth the money at all.",
        "Disgusting taste and smell. Completely inedible.",
        "Poor service and terrible product quality.",
        "Bad packaging and stale product. Avoid this.",
        "Worst food product ever. Completely unsatisfied."
    ]
    
    # Crear dataset
    all_reviews = positive_reviews + negative_reviews
    all_labels = [1] * len(positive_reviews) + [0] * len(negative_reviews)
    
    data = pd.DataFrame({
        'Text': all_reviews,
        'Sentiment': all_labels
    })
    
    print(f'   ✅ Dataset: {len(data)} reseñas')
    print(f'   ✅ Positivas: {sum(data["Sentiment"] == 1)}')
    print(f'   ✅ Negativas: {sum(data["Sentiment"] == 0)}')
    
    # 2. PREPROCESAMIENTO
    print('\n🔧 2. PREPROCESAMIENTO...')
    
    preprocessor = TextPreprocessor()
    processed_texts = preprocessor.preprocess_texts(data['Text'].tolist())
    
    print('   ✅ Preprocesamiento completado')
    print(f'   📝 Ejemplo:')
    print(f'   Original: {data["Text"].iloc[0]}')
    print(f'   Procesado: {processed_texts[0]}')
    
    # 3. VECTORIZACIÓN
    print('\n🔤 3. VECTORIZACIÓN...')
    
    vectorizer = TextVectorizer(max_features=1000, max_length=50)
    X = vectorizer.create_sequences(processed_texts, fit=True)
    y = np.array(all_labels)
    
    print(f'   ✅ Vectorización: {X.shape}')
    
    # 4. DIVISIÓN DE DATOS
    print('\n📊 4. DIVISIÓN DE DATOS...')
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )
    
    print(f'   ✅ Entrenamiento: {X_train.shape[0]}')
    print(f'   ✅ Prueba: {X_test.shape[0]}')
    
    # 5. MODELO SIMPLE
    print('\n🧠 5. CREANDO MODELO...')
    
    model = tf.keras.Sequential([
        tf.keras.layers.Embedding(input_dim=1000, output_dim=32, input_length=50),
        tf.keras.layers.LSTM(32, dropout=0.3),
        tf.keras.layers.Dense(16, activation='relu'),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # Construir el modelo con una forma de entrada
    model.build(input_shape=(None, 50))
    print(f'   ✅ Modelo creado: {model.count_params():,} parámetros')
    
    # 6. ENTRENAMIENTO
    print('\n🏋️ 6. ENTRENANDO...')
    
    history = model.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=10,
        batch_size=8,
        verbose=1
    )
    
    # 7. EVALUACIÓN
    print('\n📊 7. EVALUACIÓN...')
    
    y_pred_prob = model.predict(X_test, verbose=0)
    y_pred = (y_pred_prob > 0.5).astype(int).flatten()
    
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f'\n   🎯 Resultados:')
    print(f'   • Precisión: {accuracy:.4f}')
    
    print('\n   📋 Reporte detallado:')
    print(classification_report(y_test, y_pred, target_names=['Negativo', 'Positivo']))
    
    # 8. MATRIZ DE CONFUSIÓN
    cm = confusion_matrix(y_test, y_pred)
    print(f'\n   📊 Matriz de Confusión:')
    print(f'   {cm}')
    
    # 9. PRUEBA CON NUEVAS RESEÑAS
    print('\n🧪 8. PRUEBA CON NUEVAS RESEÑAS...')
    
    test_reviews = [
        "This food is absolutely delicious and fresh!",
        "Terrible quality, would not recommend.",
        "Great product, excellent taste and quality.",
        "Poor packaging and bad flavor."
    ]
    
    # Preprocesar nuevas reseñas
    test_processed = preprocessor.preprocess_texts(test_reviews)
    
    # Vectorizar usando el vectorizador ya entrenado
    test_vectorized = vectorizer.create_sequences(test_processed, fit=False)
    
    # Predicciones
    predictions = model.predict(test_vectorized, verbose=0)
    
    print('\n   🎯 Predicciones:')
    for i, review in enumerate(test_reviews):
        prob = predictions[i][0]
        sentiment = "Positivo" if prob > 0.5 else "Negativo"
        
        print(f'\n   {i+1}. "{review}"')
        print(f'      Predicción: {sentiment} (confianza: {prob:.3f})')
    
    print('\n🎉 DEMOSTRACIÓN COMPLETADA!')
    print('=' * 60)
    print(f'\n📋 RESUMEN:')
    print(f'• Dataset: {len(data)} reseñas sintéticas')
    print(f'• Modelo: LSTM con {model.count_params():,} parámetros')
    print(f'• Precisión: {accuracy:.1%}')
    print('\n🚀 Sistema listo para datos reales de Kaggle!')

if __name__ == "__main__":
    main()