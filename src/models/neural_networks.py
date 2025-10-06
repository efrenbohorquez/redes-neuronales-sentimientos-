"""
Módulo para construcción y compilación de redes neuronales
Incluye diferentes arquitecturas para análisis de sentimientos
"""

import numpy as np
from typing import Tuple, Dict, Any, List
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, losses, metrics
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from config.config import Config

class NeuralNetworkBuilder:
    """Clase para construir diferentes arquitecturas de redes neuronales"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        
    def build_dense_model(self, input_dim: int, binary_classification=True, 
                         hidden_layers=[128, 64], dropout_rate=0.5) -> keras.Model:
        """
        Crear modelo secuencial con capas densas
        Ideal para vectorización TF-IDF y One-Hot
        """
        model = models.Sequential()
        
        # Capa de entrada
        model.add(layers.Dense(
            hidden_layers[0], 
            activation='relu', 
            input_shape=(input_dim,),
            name='dense_input'
        ))
        model.add(layers.Dropout(dropout_rate, name='dropout_input'))
        
        # Capas ocultas
        for i, units in enumerate(hidden_layers[1:], 1):
            model.add(layers.Dense(
                units, 
                activation='relu', 
                name=f'dense_hidden_{i}'
            ))
            model.add(layers.Dropout(dropout_rate, name=f'dropout_hidden_{i}'))
        
        # Capa de salida
        if binary_classification:
            model.add(layers.Dense(1, activation='sigmoid', name='output'))
        else:
            model.add(layers.Dense(5, activation='softmax', name='output'))  # 5 clases para 1-5 estrellas
        
        return model
    
    def build_embedding_model(self, vocab_size: int, sequence_length: int,
                             embedding_dim=100, binary_classification=True,
                             hidden_layers=[128, 64], dropout_rate=0.5) -> keras.Model:
        """
        Crear modelo con capa de embedding
        Ideal para secuencias de índices
        """
        model = models.Sequential()
        
        # Capa de embedding
        model.add(layers.Embedding(
            vocab_size, 
            embedding_dim, 
            input_length=sequence_length,
            name='embedding'
        ))
        
        # Capa de pooling global para reducir dimensionalidad
        model.add(layers.GlobalAveragePooling1D(name='global_pooling'))
        
        # Capas densas
        for i, units in enumerate(hidden_layers):
            model.add(layers.Dense(
                units, 
                activation='relu', 
                name=f'dense_{i}'
            ))
            model.add(layers.Dropout(dropout_rate, name=f'dropout_{i}'))
        
        # Capa de salida
        if binary_classification:
            model.add(layers.Dense(1, activation='sigmoid', name='output'))
        else:
            model.add(layers.Dense(5, activation='softmax', name='output'))
        
        return model
    
    def build_lstm_model(self, vocab_size: int, sequence_length: int,
                        embedding_dim=100, lstm_units=64, binary_classification=True,
                        dropout_rate=0.5) -> keras.Model:
        """
        Crear modelo LSTM para secuencias de texto
        """
        model = models.Sequential()
        
        # Capa de embedding
        model.add(layers.Embedding(
            vocab_size, 
            embedding_dim, 
            input_length=sequence_length,
            name='embedding'
        ))
        
        # Capa LSTM
        model.add(layers.LSTM(
            lstm_units, 
            dropout=dropout_rate, 
            recurrent_dropout=dropout_rate,
            name='lstm'
        ))
        
        # Capa densa intermedia
        model.add(layers.Dense(32, activation='relu', name='dense_hidden'))
        model.add(layers.Dropout(dropout_rate, name='dropout_hidden'))
        
        # Capa de salida
        if binary_classification:
            model.add(layers.Dense(1, activation='sigmoid', name='output'))
        else:
            model.add(layers.Dense(5, activation='softmax', name='output'))
        
        return model
    
    def build_gru_model(self, vocab_size: int, sequence_length: int,
                       embedding_dim=100, gru_units=64, binary_classification=True,
                       dropout_rate=0.5) -> keras.Model:
        """
        Crear modelo GRU (alternativa más eficiente a LSTM)
        """
        model = models.Sequential()
        
        # Capa de embedding
        model.add(layers.Embedding(
            vocab_size, 
            embedding_dim, 
            input_length=sequence_length,
            name='embedding'
        ))
        
        # Capa GRU
        model.add(layers.GRU(
            gru_units, 
            dropout=dropout_rate, 
            recurrent_dropout=dropout_rate,
            name='gru'
        ))
        
        # Capa densa intermedia
        model.add(layers.Dense(32, activation='relu', name='dense_hidden'))
        model.add(layers.Dropout(dropout_rate, name='dropout_hidden'))
        
        # Capa de salida
        if binary_classification:
            model.add(layers.Dense(1, activation='sigmoid', name='output'))
        else:
            model.add(layers.Dense(5, activation='softmax', name='output'))
        
        return model
    
    def build_bidirectional_lstm_model(self, vocab_size: int, sequence_length: int,
                                      embedding_dim=100, lstm_units=64, 
                                      binary_classification=True, dropout_rate=0.5) -> keras.Model:
        """
        Crear modelo LSTM bidireccional
        Procesa secuencias en ambas direcciones para mejor contexto
        """
        model = models.Sequential()
        
        # Capa de embedding
        model.add(layers.Embedding(
            vocab_size, 
            embedding_dim, 
            input_length=sequence_length,
            name='embedding'
        ))
        
        # Capa LSTM bidireccional
        model.add(layers.Bidirectional(
            layers.LSTM(
                lstm_units, 
                dropout=dropout_rate, 
                recurrent_dropout=dropout_rate
            ),
            name='bidirectional_lstm'
        ))
        
        # Capas densas
        model.add(layers.Dense(64, activation='relu', name='dense_hidden_1'))
        model.add(layers.Dropout(dropout_rate, name='dropout_1'))
        model.add(layers.Dense(32, activation='relu', name='dense_hidden_2'))
        model.add(layers.Dropout(dropout_rate, name='dropout_2'))
        
        # Capa de salida
        if binary_classification:
            model.add(layers.Dense(1, activation='sigmoid', name='output'))
        else:
            model.add(layers.Dense(5, activation='softmax', name='output'))
        
        return model
    
    def build_cnn_lstm_hybrid(self, vocab_size: int, sequence_length: int,
                             embedding_dim=100, cnn_filters=128, kernel_size=3,
                             lstm_units=64, binary_classification=True,
                             dropout_rate=0.5) -> keras.Model:
        """
        Crear modelo híbrido CNN-LSTM
        CNN extrae características locales, LSTM captura dependencias secuenciales
        """
        model = models.Sequential()
        
        # Capa de embedding
        model.add(layers.Embedding(
            vocab_size, 
            embedding_dim, 
            input_length=sequence_length,
            name='embedding'
        ))
        
        # Capas convolucionales
        model.add(layers.Conv1D(
            cnn_filters, 
            kernel_size, 
            activation='relu',
            name='conv1d'
        ))
        model.add(layers.MaxPooling1D(pool_size=2, name='maxpool'))
        model.add(layers.Dropout(dropout_rate, name='dropout_cnn'))
        
        # Capa LSTM
        model.add(layers.LSTM(
            lstm_units, 
            dropout=dropout_rate, 
            recurrent_dropout=dropout_rate,
            name='lstm'
        ))
        
        # Capas densas finales
        model.add(layers.Dense(32, activation='relu', name='dense_hidden'))
        model.add(layers.Dropout(dropout_rate, name='dropout_final'))
        
        # Capa de salida
        if binary_classification:
            model.add(layers.Dense(1, activation='sigmoid', name='output'))
        else:
            model.add(layers.Dense(5, activation='softmax', name='output'))
        
        return model

class ModelCompiler:
    """Clase para compilar modelos con diferentes configuraciones"""
    
    @staticmethod
    def compile_binary_model(model: keras.Model, learning_rate=0.001, 
                           optimizer_name='rmsprop') -> keras.Model:
        """
        Compilar modelo para clasificación binaria
        """
        # Seleccionar optimizador
        if optimizer_name.lower() == 'rmsprop':
            optimizer = optimizers.RMSprop(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'adam':
            optimizer = optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'sgd':
            optimizer = optimizers.SGD(learning_rate=learning_rate)
        else:
            optimizer = optimizers.RMSprop(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='binary_crossentropy',
            metrics=['accuracy', 'precision', 'recall']
        )
        
        return model
    
    @staticmethod
    def compile_multiclass_model(model: keras.Model, learning_rate=0.001,
                               optimizer_name='rmsprop') -> keras.Model:
        """
        Compilar modelo para clasificación multiclase
        """
        # Seleccionar optimizador
        if optimizer_name.lower() == 'rmsprop':
            optimizer = optimizers.RMSprop(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'adam':
            optimizer = optimizers.Adam(learning_rate=learning_rate)
        elif optimizer_name.lower() == 'sgd':
            optimizer = optimizers.SGD(learning_rate=learning_rate)
        else:
            optimizer = optimizers.RMSprop(learning_rate=learning_rate)
        
        model.compile(
            optimizer=optimizer,
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_2_accuracy']
        )
        
        return model

class CallbackManager:
    """Clase para gestionar callbacks durante el entrenamiento"""
    
    @staticmethod
    def get_default_callbacks(model_path: str, monitor='val_loss', 
                            patience=5, min_delta=0.001) -> List[keras.callbacks.Callback]:
        """
        Obtener callbacks por defecto para entrenamiento
        """
        callbacks = [
            # Early stopping para evitar overfitting
            EarlyStopping(
                monitor=monitor,
                patience=patience,
                min_delta=min_delta,
                restore_best_weights=True,
                verbose=1
            ),
            
            # Reducir learning rate cuando el loss se estanque
            ReduceLROnPlateau(
                monitor=monitor,
                factor=0.5,
                patience=patience//2,
                min_lr=1e-7,
                verbose=1
            ),
            
            # Guardar el mejor modelo
            ModelCheckpoint(
                filepath=model_path,
                monitor=monitor,
                save_best_only=True,
                save_weights_only=False,
                verbose=1
            )
        ]
        
        return callbacks

class ModelFactory:
    """Factory para crear modelos configurados según el tipo de datos"""
    
    def __init__(self, config=None):
        self.config = config or Config()
        self.builder = NeuralNetworkBuilder(config)
        
    def create_model(self, model_type: str, input_params: Dict[str, Any], 
                    binary_classification=True, compile_model=True) -> keras.Model:
        """
        Crear modelo según el tipo especificado
        
        Args:
            model_type: 'dense', 'embedding', 'lstm', 'gru', 'bidirectional_lstm', 'cnn_lstm'
            input_params: Parámetros específicos del modelo
            binary_classification: True para binario, False para multiclase
            compile_model: Si compilar automáticamente el modelo
        """
        
        if model_type == 'dense':
            model = self.builder.build_dense_model(
                input_dim=input_params['input_dim'],
                binary_classification=binary_classification,
                hidden_layers=input_params.get('hidden_layers', [128, 64]),
                dropout_rate=input_params.get('dropout_rate', 0.5)
            )
            
        elif model_type == 'embedding':
            model = self.builder.build_embedding_model(
                vocab_size=input_params['vocab_size'],
                sequence_length=input_params['sequence_length'],
                embedding_dim=input_params.get('embedding_dim', 100),
                binary_classification=binary_classification,
                hidden_layers=input_params.get('hidden_layers', [128, 64]),
                dropout_rate=input_params.get('dropout_rate', 0.5)
            )
            
        elif model_type == 'lstm':
            model = self.builder.build_lstm_model(
                vocab_size=input_params['vocab_size'],
                sequence_length=input_params['sequence_length'],
                embedding_dim=input_params.get('embedding_dim', 100),
                lstm_units=input_params.get('lstm_units', 64),
                binary_classification=binary_classification,
                dropout_rate=input_params.get('dropout_rate', 0.5)
            )
            
        elif model_type == 'gru':
            model = self.builder.build_gru_model(
                vocab_size=input_params['vocab_size'],
                sequence_length=input_params['sequence_length'],
                embedding_dim=input_params.get('embedding_dim', 100),
                gru_units=input_params.get('gru_units', 64),
                binary_classification=binary_classification,
                dropout_rate=input_params.get('dropout_rate', 0.5)
            )
            
        elif model_type == 'bidirectional_lstm':
            model = self.builder.build_bidirectional_lstm_model(
                vocab_size=input_params['vocab_size'],
                sequence_length=input_params['sequence_length'],
                embedding_dim=input_params.get('embedding_dim', 100),
                lstm_units=input_params.get('lstm_units', 64),
                binary_classification=binary_classification,
                dropout_rate=input_params.get('dropout_rate', 0.5)
            )
            
        elif model_type == 'cnn_lstm':
            model = self.builder.build_cnn_lstm_hybrid(
                vocab_size=input_params['vocab_size'],
                sequence_length=input_params['sequence_length'],
                embedding_dim=input_params.get('embedding_dim', 100),
                cnn_filters=input_params.get('cnn_filters', 128),
                kernel_size=input_params.get('kernel_size', 3),
                lstm_units=input_params.get('lstm_units', 64),
                binary_classification=binary_classification,
                dropout_rate=input_params.get('dropout_rate', 0.5)
            )
            
        else:
            raise ValueError(f"Tipo de modelo no reconocido: {model_type}")
        
        # Compilar modelo si se solicita
        if compile_model:
            if binary_classification:
                model = ModelCompiler.compile_binary_model(
                    model, 
                    learning_rate=input_params.get('learning_rate', 0.001),
                    optimizer_name=input_params.get('optimizer', 'rmsprop')
                )
            else:
                model = ModelCompiler.compile_multiclass_model(
                    model,
                    learning_rate=input_params.get('learning_rate', 0.001),
                    optimizer_name=input_params.get('optimizer', 'rmsprop')
                )
        
        return model
    
    def print_model_summary(self, model: keras.Model, model_name: str = "Modelo"):
        """Imprimir resumen del modelo"""
        print(f"\n📋 Resumen del {model_name}:")
        print("=" * 50)
        model.summary()
        
        # Contar parámetros
        total_params = model.count_params()
        trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
        non_trainable_params = total_params - trainable_params
        
        print(f"\n📊 Estadísticas del modelo:")
        print(f"Parámetros totales: {total_params:,}")
        print(f"Parámetros entrenables: {trainable_params:,}")
        print(f"Parámetros no entrenables: {non_trainable_params:,}")
        print("=" * 50)

if __name__ == "__main__":
    # Ejemplo de uso
    config = Config()
    factory = ModelFactory(config)
    
    # Crear modelo LSTM
    lstm_params = {
        'vocab_size': 10000,
        'sequence_length': 100,
        'embedding_dim': 100,
        'lstm_units': 64,
        'learning_rate': 0.001,
        'optimizer': 'rmsprop'
    }
    
    model = factory.create_model('lstm', lstm_params, binary_classification=True)
    factory.print_model_summary(model, "LSTM para Análisis de Sentimientos")