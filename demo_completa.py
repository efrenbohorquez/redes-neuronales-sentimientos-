#!/usr/bin/env python3
"""
Demostración completa del análisis de sentimientos
Amazon Fine Food Reviews con redes neuronales
"""

import sys
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import random
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
import tensorflow as tf

# Configurar random seeds
np.random.seed(42)
random.seed(42)
tf.random.set_seed(42)

# Importar nuestros módulos
from src.data.preprocessing import TextPreprocessor, TextVectorizer
from src.models.neural_networks import NeuralNetworkBuilder
from src.models.training import TrainingPipeline
from src.models.evaluation import ModelEvaluator

def main():
    print('🚀 DEMOSTRACIÓN: ANÁLISIS DE SENTIMIENTOS - AMAZON FOOD REVIEWS')
    print('=' * 70)
    
    # 1. CREAR DATOS SINTÉTICOS
    print('\n📊 1. CREANDO DATOS SINTÉTICOS...')
    
    positive_reviews = [
        "This product is absolutely amazing! Best quality food I have ever tasted.",
        "Excellent taste and great value for money. Highly recommended!",
        "Perfect quality, fast delivery, could not be happier with this purchase.",
        "Outstanding flavor and freshness. Will definitely buy again!",
        "Great product, exceeded my expectations. Five stars!",
        "Delicious and healthy option. Love this brand!",
        "Premium quality at reasonable price. Fantastic!",
        "Best food product I have purchased online. Superb quality!",
        "Amazing taste and texture. Perfect for the whole family.",
        "Excellent ingredients and packaging. Top quality product!"
    ]
    
    negative_reviews = [
        "Terrible product, completely disappointed with the quality.",
        "Awful taste and poor packaging. Would not recommend.",
        "Bad quality for the price. Very disappointed.",
        "Poor taste and texture. Waste of money.",
        "Horrible experience. Product arrived damaged and tasteless.",
        "Very bad quality. Not worth the money at all.",
        "Disgusting taste and smell. Completely inedible.",
        "Poor service and terrible product quality.",
        "Bad packaging and stale product. Avoid this brand.",
        "Worst food product I have ever bought. Completely unsatisfied."
    ]
    
    # Combinar y crear dataset
    all_reviews = positive_reviews + negative_reviews
    all_scores = [5] * len(positive_reviews) + [1] * len(negative_reviews)
    
    # Agregar más variabilidad
    for _ in range(30):
        if random.random() > 0.5:
            additional_review = random.choice(positive_reviews) + " Really good."
            additional_score = random.choice([4, 5])
        else:
            additional_review = random.choice(negative_reviews) + " Terrible."
            additional_score = random.choice([1, 2])
        
        all_reviews.append(additional_review)
        all_scores.append(additional_score)
    
    # Crear DataFrame
    data = pd.DataFrame({
        'Text': all_reviews,
        'Score': all_scores,
        'Sentiment': [1 if score >= 4 else 0 for score in all_scores]
    })
    
    print(f'   ✅ Dataset creado: {len(data)} reseñas')
    print(f'   ✅ Positivas: {sum(data["Sentiment"] == 1)}')
    print(f'   ✅ Negativas: {sum(data["Sentiment"] == 0)}')
    
    # 2. PREPROCESAMIENTO
    print('\n🔧 2. PREPROCESAMIENTO DE TEXTO...')
    
    preprocessor = TextPreprocessor()
    processed_texts = []
    
    # Usar el método correcto (plural)
    processed_texts = preprocessor.preprocess_texts(data['Text'].tolist())
    data['Processed_Text'] = processed_texts
    print('   ✅ Preprocesamiento completado')
    
    # Mostrar ejemplo
    print(f'\n   📝 Ejemplo de preprocesamiento:')
    print(f'   Original: {data["Text"].iloc[0]}')
    print(f'   Procesado: {data["Processed_Text"].iloc[0]}')
    
    # 3. VECTORIZACIÓN
    print('\n🔤 3. VECTORIZACIÓN DE TEXTO...')
    
    vectorizer = TextVectorizer()
    texts = data['Processed_Text'].tolist()
    labels = data['Sentiment'].values
    
    # Usar vectorización de secuencias
    X = vectorizer.create_sequences(texts, fit=True)
    y = labels
    print(f'   ✅ Vectorización completada: {X.shape}')
    
    # 4. DIVISIÓN DE DATOS
    print('\n📊 4. DIVISIÓN DE DATOS...')
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f'   ✅ Entrenamiento: {X_train.shape[0]} muestras')
    print(f'   ✅ Prueba: {X_test.shape[0]} muestras')
    
    # 5. CONSTRUCCIÓN DE MODELOS
    print('\n🧠 5. CONSTRUYENDO MODELOS...')
    
    nn_builder = NeuralNetworkBuilder()
    
    # Modelo Dense
    print('   🔹 Creando modelo Dense...')
    model_dense = nn_builder.build_dense_model(
        input_dim=X_train.shape[1],
        binary_classification=True,
        hidden_layers=[64, 32],
        dropout_rate=0.3
    )
    model_dense.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print(f'   ✅ Modelo Dense: {model_dense.count_params():,} parámetros')
    
    # Modelo LSTM
    print('   🔹 Creando modelo LSTM...')
    model_lstm = nn_builder.build_lstm_model(
        vocab_size=1000,
        sequence_length=X_train.shape[1],
        embedding_dim=50,
        lstm_units=32,
        binary_classification=True,
        dropout_rate=0.3
    )
    model_lstm.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
    print(f'   ✅ Modelo LSTM: {model_lstm.count_params():,} parámetros')
    
    # 6. ENTRENAMIENTO
    print('\n🏋️ 6. ENTRENANDO MODELOS...')
    
    trainer = TrainingPipeline()
    
    # Entrenar Dense
    print('   🔹 Entrenando modelo Dense...')
    model_dense.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    history_dense = model_dense.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=10,
        batch_size=16,
        verbose=1
    )
    print('   ✅ Modelo Dense entrenado')
    
    # Entrenar LSTM
    print('\n   🔹 Entrenando modelo LSTM...')
    model_lstm.compile(
        optimizer='adam',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    history_lstm = model_lstm.fit(
        X_train, y_train,
        validation_split=0.2,
        epochs=10,
        batch_size=16,
        verbose=1
    )
    print('   ✅ Modelo LSTM entrenado')
    
    # 7. EVALUACIÓN
    print('\n📊 7. EVALUANDO MODELOS...')
    
    evaluator = ModelEvaluator()
    
    # Evaluar Dense
    metrics_dense = evaluator.get_classification_metrics(model_dense, X_test, y_test)
    print(f'\n   🔹 Modelo Dense:')
    print(f'   • Precisión: {metrics_dense["accuracy"]:.4f}')
    print(f'   • Precision: {metrics_dense["precision"]:.4f}')
    print(f'   • Recall: {metrics_dense["recall"]:.4f}')
    print(f'   • F1-Score: {metrics_dense["f1_score"]:.4f}')
    
    # Evaluar LSTM
    metrics_lstm = evaluator.get_classification_metrics(model_lstm, X_test, y_test)
    print(f'\n   🔹 Modelo LSTM:')
    print(f'   • Precisión: {metrics_lstm["accuracy"]:.4f}')
    print(f'   • Precision: {metrics_lstm["precision"]:.4f}')
    print(f'   • Recall: {metrics_lstm["recall"]:.4f}')
    print(f'   • F1-Score: {metrics_lstm["f1_score"]:.4f}')
    
    # 8. PRUEBA CON NUEVAS RESEÑAS
    print('\n🧪 8. PROBANDO CON NUEVAS RESEÑAS...')
    
    test_reviews = [
        "This food is absolutely delicious and fresh!",
        "Terrible quality, would not recommend to anyone.",
        "Great product, excellent taste and quality.",
        "Poor packaging and bad flavor, very disappointed."
    ]
    
    # Preprocesar y vectorizar
    test_processed = preprocessor.preprocess_texts(test_reviews)
    
    # Crear tokenizer para nuevas reseñas
    from tensorflow.keras.preprocessing.text import Tokenizer
    from tensorflow.keras.preprocessing.sequence import pad_sequences
    
    tokenizer = Tokenizer(num_words=1000, oov_token='<OOV>')
    tokenizer.fit_on_texts(data['Processed_Text'].tolist())
    
    test_sequences = tokenizer.texts_to_sequences(test_processed)
    test_padded = pad_sequences(test_sequences, maxlen=50)
    
    # Predicciones
    pred_dense = model_dense.predict(test_padded, verbose=0)
    pred_lstm = model_lstm.predict(test_padded, verbose=0)
    
    print('\n   🎯 Predicciones:')
    for i, review in enumerate(test_reviews):
        dense_prob = pred_dense[i][0]
        lstm_prob = pred_lstm[i][0]
        
        dense_sentiment = "Positivo" if dense_prob > 0.5 else "Negativo"
        lstm_sentiment = "Positivo" if lstm_prob > 0.5 else "Negativo"
        
        print(f'\n   {i+1}. "{review}"')
        print(f'      Dense: {dense_sentiment} ({dense_prob:.3f})')
        print(f'      LSTM:  {lstm_sentiment} ({lstm_prob:.3f})')
    
    print('\n🎉 DEMOSTRACIÓN COMPLETADA EXITOSAMENTE!')
    print('=' * 70)
    print('\n📋 RESUMEN:')
    print(f'• Dataset sintético: {len(data)} reseñas')
    print(f'• Modelos entrenados: Dense y LSTM')
    print(f'• Precisión Dense: {metrics_dense["accuracy"]:.1%}')
    print(f'• Precisión LSTM: {metrics_lstm["accuracy"]:.1%}')
    print('\n🚀 ¡Listo para usar con datos reales de Kaggle!')

if __name__ == "__main__":
    main()