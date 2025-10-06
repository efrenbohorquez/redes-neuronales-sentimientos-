#!/usr/bin/env python3
"""
Script de prueba para el proyecto de análisis de sentimientos
"""

import sys
import os
import warnings
warnings.filterwarnings('ignore')

print("🔄 Iniciando pruebas del proyecto de análisis de sentimientos...")
print(f"🐍 Python: {sys.version.split()[0]}")

# Agregar path del proyecto
sys.path.append('.')

try:
    # 1. Probar configuración
    print("\n1️⃣ Probando configuración...")
    from config.config import Config
    config = Config()
    print(f"✅ Configuración cargada - Max features: {config.MAX_FEATURES}")
    
    # 2. Probar importaciones básicas
    print("\n2️⃣ Probando módulos básicos...")
    import pandas as pd
    import numpy as np
    print("✅ Pandas y NumPy importados correctamente")
    
    # 3. Probar TensorFlow
    print("\n3️⃣ Probando TensorFlow...")
    import tensorflow as tf
    from tensorflow import keras
    print(f"✅ TensorFlow {tf.__version__} importado correctamente")
    
    # 4. Probar módulos del proyecto
    print("\n4️⃣ Probando módulos del proyecto...")
    from src.data.preprocessing import TextPreprocessor, TextVectorizer
    from src.models.neural_networks import NeuralNetworkBuilder
    print("✅ Módulos de preprocesamiento importados")
    print("✅ Módulo de redes neuronales importado")
    
    # 5. Probar preprocesamiento
    print("\n5️⃣ Probando preprocesamiento...")
    preprocessor = TextPreprocessor()
    
    test_texts = [
        "This product is amazing! I love it!",
        "Terrible quality, waste of money.",
        "It's okay, nothing special but works fine."
    ]
    
    cleaned_texts = preprocessor.preprocess_texts(test_texts)
    print(f"✅ Preprocesamiento exitoso - {len(cleaned_texts)} textos procesados")
    
    # 6. Probar vectorización
    print("\n6️⃣ Probando vectorización...")
    vectorizer = TextVectorizer(max_features=config.MAX_FEATURES, max_length=config.MAX_SEQUENCE_LENGTH)
    
    # TF-IDF
    X_tfidf = vectorizer.create_tfidf(cleaned_texts)
    print(f"✅ TF-IDF creado - Shape: {X_tfidf.shape}")
    
    # One-Hot
    X_onehot = vectorizer.create_one_hot(cleaned_texts)
    print(f"✅ One-Hot creado - Shape: {X_onehot.shape}")
    
    # Sequences
    X_seq = vectorizer.create_sequences(cleaned_texts)
    print(f"✅ Sequences creadas - Shape: {X_seq.shape}")
    
    # 7. Probar construcción de modelo
    print("\n7️⃣ Probando construcción de modelo...")
    builder = NeuralNetworkBuilder()
    
    # Modelo denso para TF-IDF
    model_dense = builder.build_dense_model(
        input_dim=X_tfidf.shape[1],
        hidden_layers=[64, 32],
        dropout_rate=0.3,
        binary_classification=True
    )
    print(f"✅ Modelo denso creado - {model_dense.count_params()} parámetros")
    
    # Modelo LSTM para secuencias
    model_lstm = builder.build_lstm_model(
        vocab_size=config.MAX_FEATURES,
        sequence_length=config.MAX_SEQUENCE_LENGTH,
        embedding_dim=100,
        lstm_units=64,
        dropout_rate=0.3
    )
    model_lstm.build(input_shape=(None, config.MAX_SEQUENCE_LENGTH))
    print(f"✅ Modelo LSTM creado - {model_lstm.count_params()} parámetros")
    
    # 8. Probar datos sintéticos
    print("\n8️⃣ Probando con datos sintéticos...")
    
    # Crear datos sintéticos más grandes
    np.random.seed(42)
    synthetic_texts = [
        f"Great product, love it!" if i % 2 == 0 else f"Bad quality, disappointed."
        for i in range(600)
    ]
    synthetic_labels = np.array([1 if i % 2 == 0 else 0 for i in range(600)])
    
    print(f"📊 Datos sintéticos: {len(synthetic_texts)} textos, {len(synthetic_labels)} etiquetas")
    
    # Preprocesar datos sintéticos
    synthetic_cleaned = preprocessor.preprocess_texts(synthetic_texts)
    # Crear nuevo vectorizer para datos sintéticos 
    vectorizer_synthetic = TextVectorizer(max_features=config.MAX_FEATURES, max_length=config.MAX_SEQUENCE_LENGTH)
    X_synthetic = vectorizer_synthetic.create_tfidf(synthetic_cleaned)
    print(f"✅ Datos sintéticos procesados - X shape: {X_synthetic.shape}")
    
    # 9. Probar entrenamiento rápido
    print("\n9️⃣ Probando entrenamiento rápido...")
    
    # Crear un nuevo modelo para los datos sintéticos
    model_synthetic = builder.build_dense_model(
        input_dim=X_synthetic.shape[1],
        hidden_layers=[32, 16],
        dropout_rate=0.3,
        binary_classification=True
    )
    
    # Compilar modelo
    model_synthetic.compile(
        optimizer='rmsprop',
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    
    # División simple de datos
    split_idx = int(0.8 * len(X_synthetic))
    X_train, X_test = X_synthetic[:split_idx], X_synthetic[split_idx:]
    y_train, y_test = synthetic_labels[:split_idx], synthetic_labels[split_idx:]
    
    print(f"📊 División: Train {X_train.shape}, Test {X_test.shape}")
    
    # Entrenamiento rápido (pocas épocas)
    history = model_synthetic.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=3,
        batch_size=32,
        verbose=1
    )
    print(f"✅ Entrenamiento completado - Loss final: {history.history['loss'][-1]:.4f}")
    
    # 10. Probar predicción
    print("\n🔟 Probando predicción...")
    sample_predictions = model_synthetic.predict(X_test[:5])
    print(f"✅ Predicciones generadas - Shape: {sample_predictions.shape}")
    print(f"📊 Primeras 5 predicciones: {sample_predictions.flatten()[:5]}")
    
    # 11. Probar evaluación
    print("\n1️⃣1️⃣ Probando evaluación...")
    from src.models.evaluation import ModelEvaluator
    evaluator = ModelEvaluator()
    
    # Generar predicciones para evaluación
    y_pred = model_synthetic.predict(X_test)
    y_pred_binary = (y_pred > 0.5).astype(int).flatten()
    
    metrics = evaluator.calculate_detailed_metrics(y_test, y_pred_binary)
    print(f"✅ Métricas calculadas:")
    print(f"   📈 Accuracy: {metrics['accuracy']:.4f}")
    print(f"   📈 Precision: {metrics['precision']:.4f}")
    print(f"   📈 Recall: {metrics['recall']:.4f}")
    print(f"   📈 F1-Score: {metrics['f1_score']:.4f}")
    
    print("\n🎉 ¡TODAS LAS PRUEBAS EXITOSAS!")
    print("✅ El proyecto está funcionando correctamente")
    print("🚀 Listo para ejecutar el notebook completo")
    
except Exception as e:
    print(f"\n❌ Error en las pruebas: {e}")
    print(f"\n📝 Detalle del error:")
    import traceback
    traceback.print_exc()
    
    print(f"\n💡 Posibles soluciones:")
    print("1. Verificar que todas las dependencias estén instaladas")
    print("2. Ejecutar: pip install -r requirements.txt")
    print("3. Verificar que Python >= 3.8")
    print("4. Verificar estructura de carpetas del proyecto")
    
    sys.exit(1)