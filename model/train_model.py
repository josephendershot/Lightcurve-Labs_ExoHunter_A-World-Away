#!/usr/bin/env python3
"""
Script de entrenamiento de modelos para ExoHunter.

Este script entrena dos modelos:
1. RandomForest baseline con características extraídas
2. CNN 1D en TensorFlow/Keras para clasificación directa

Salidas:
- model/exohunter_model.h5: Modelo CNN entrenado
- model/baseline.pkl: Modelo RandomForest
- model/metrics.json: Métricas de evaluación
- model/plots/: Gráficos de entrenamiento
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import json
import os
import argparse
from pathlib import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
import sys

# Añadir utils al path
sys.path.append('../' if os.path.exists('../utils') else '.')
from utils.preprocess import extract_features, normalize_flux, detrend_flux, resample_to_length

# Configurar seeds para reproducibilidad
np.random.seed(42)
tf.random.set_seed(42)

def load_and_preprocess_data(data_path, target_length=500, quick_mode=False):
    """
    Carga y preprocesa el dataset de curvas de luz.
    
    Args:
        data_path: Ruta al archivo CSV con datos
        target_length: Longitud objetivo para las curvas
        quick_mode: Si usar un subconjunto pequeño para pruebas rápidas
    
    Returns:
        X_cnn: Datos para CNN (shape: [N, length, 1])
        X_rf: Características para RandomForest (shape: [N, n_features])
        y: Etiquetas (0: sin tránsito, 1: con tránsito)
        feature_names: Nombres de las características para RF
    """
    print(f"Cargando datos desde: {data_path}")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"No se encuentra el archivo: {data_path}")
    
    df = pd.read_csv(data_path)
    
    if quick_mode:
        # Usar muestreo estratificado para modo rápido (50 de cada clase)
        class_0_curves = df[df['label'] == 0]['curve_id'].unique()[:50]
        class_1_curves = df[df['label'] == 1]['curve_id'].unique()[:50]
        selected_curves = np.concatenate([class_0_curves, class_1_curves])
        df = df[df['curve_id'].isin(selected_curves)]
        print(f"Modo rápido: usando {len(selected_curves)} curvas (50 de cada clase)")
    
    print(f"Dataset cargado: {len(df)} filas, {df['curve_id'].nunique()} curvas")
    
    # Procesar cada curva individualmente
    X_cnn_list = []
    X_rf_list = []
    y_list = []
    
    curve_ids = df['curve_id'].unique()
    
    for i, curve_id in enumerate(curve_ids):
        if i % 50 == 0:
            print(f"Procesando curva {i+1}/{len(curve_ids)}")
        
        # Obtener datos de la curva
        curve_data = df[df['curve_id'] == curve_id].sort_values('time')
        time = curve_data['time'].values
        flux = curve_data['flux'].values
        label = curve_data['label'].iloc[0]
        
        try:
            # Preprocesamiento
            flux_norm = normalize_flux(flux)
            flux_detrended = detrend_flux(time, flux_norm)
            time_resampled, flux_resampled = resample_to_length(time, flux_detrended, target_length)
            
            # Datos para CNN (agregar dimensión de características)
            X_cnn_list.append(flux_resampled.reshape(-1, 1))
            
            # Características para RandomForest
            features = extract_features(time_resampled, flux_resampled)
            X_rf_list.append(list(features.values()))
            
            # Etiqueta
            y_list.append(label)
            
        except Exception as e:
            print(f"Error procesando curva {curve_id}: {e}")
            continue
    
    # Convertir a arrays numpy
    X_cnn = np.array(X_cnn_list)
    X_rf = np.array(X_rf_list)
    y = np.array(y_list)
    
    # Nombres de características para RF
    sample_features = extract_features(np.linspace(0, 1, 10), np.ones(10))
    feature_names = list(sample_features.keys())
    
    print(f"Preprocesamiento completado:")
    print(f"  X_cnn shape: {X_cnn.shape}")
    print(f"  X_rf shape: {X_rf.shape}")
    print(f"  y shape: {y.shape}")
    print(f"  Balance de clases: {np.bincount(y)}")
    
    return X_cnn, X_rf, y, feature_names

def build_cnn_model(input_shape):
    """
    Construye el modelo CNN 1D para clasificación de tránsitos.
    
    Arquitectura ligera optimizada para Replit:
    - Conv1D + MaxPooling (x2)
    - Dense layers con dropout
    - Salida sigmoid para clasificación binaria
    """
    model = Sequential([
        Conv1D(filters=16, kernel_size=5, activation='relu', input_shape=input_shape),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=32, kernel_size=5, activation='relu'),
        MaxPooling1D(pool_size=2),
        Conv1D(filters=64, kernel_size=3, activation='relu'),
        MaxPooling1D(pool_size=2),
        Flatten(),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(32, activation='relu'),
        Dropout(0.2),
        Dense(1, activation='sigmoid')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='binary_crossentropy',
        metrics=['accuracy', 'AUC']
    )
    
    return model

def train_models(X_cnn, X_rf, y, feature_names, quick_mode=False):
    """
    Entrena ambos modelos: CNN y RandomForest.
    
    Args:
        X_cnn: Datos para CNN
        X_rf: Características para RandomForest
        y: Etiquetas
        feature_names: Nombres de características
        quick_mode: Entrenamiento rápido para demos
    
    Returns:
        results: Diccionario con modelos y métricas
    """
    print("\n=== Iniciando Entrenamiento de Modelos ===")
    
    # División train/test
    test_size = 0.2
    random_state = 42
    
    # División para CNN
    X_cnn_train, X_cnn_test, y_train, y_test = train_test_split(
        X_cnn, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    # División para RF (usar los mismos índices)
    X_rf_train, X_rf_test, _, _ = train_test_split(
        X_rf, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    print(f"Conjuntos creados:")
    print(f"  Train: {len(X_cnn_train)} muestras")
    print(f"  Test: {len(X_cnn_test)} muestras")
    
    results = {}
    
    # ===============================
    # 1. ENTRENAR MODELO BASELINE (RandomForest)
    # ===============================
    print("\n--- Entrenando RandomForest Baseline ---")
    
    # Configurar hiperparámetros
    rf_params = {
        'n_estimators': 50 if quick_mode else 100,
        'max_depth': 10,
        'min_samples_split': 5,
        'min_samples_leaf': 2,
        'random_state': 42,
        'n_jobs': -1
    }
    
    rf_model = RandomForestClassifier(**rf_params)
    rf_model.fit(X_rf_train, y_train)
    
    # Predicciones RF
    rf_pred = rf_model.predict(X_rf_test)
    rf_pred_proba_full = rf_model.predict_proba(X_rf_test)
    
    # Manejar caso donde solo una clase está presente
    if rf_pred_proba_full.shape[1] == 1:
        # Solo una clase vista durante entrenamiento
        rf_pred_proba = rf_pred_proba_full[:, 0]
        if rf_model.classes_[0] == 0:
            rf_pred_proba = 1 - rf_pred_proba  # Invertir para clase positiva
    else:
        rf_pred_proba = rf_pred_proba_full[:, 1]
    
    # Métricas RF
    try:
        rf_auc = roc_auc_score(y_test, rf_pred_proba)
    except ValueError:
        rf_auc = 0.5  # Default si no se puede calcular
    rf_accuracy = np.mean(rf_pred == y_test)
    
    print(f"RandomForest - AUC: {rf_auc:.4f}, Accuracy: {rf_accuracy:.4f}")
    
    # Importancia de características
    feature_importance = list(zip(feature_names, rf_model.feature_importances_))
    feature_importance.sort(key=lambda x: x[1], reverse=True)
    
    print("Top 5 características más importantes:")
    for name, importance in feature_importance[:5]:
        print(f"  {name}: {importance:.4f}")
    
    results['rf_model'] = rf_model
    results['rf_metrics'] = {
        'auc': rf_auc,
        'accuracy': rf_accuracy,
        'feature_importance': feature_importance
    }
    
    # ===============================
    # 2. ENTRENAR MODELO CNN
    # ===============================
    print("\n--- Entrenando CNN 1D ---")
    
    # Crear modelo
    input_shape = (X_cnn.shape[1], X_cnn.shape[2])
    cnn_model = build_cnn_model(input_shape)
    
    print(f"Arquitectura CNN:")
    cnn_model.summary()
    
    # Configurar callbacks
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10 if not quick_mode else 3,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            'model/exohunter_model_temp.h5',
            monitor='val_auc',
            mode='max',
            save_best_only=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5 if not quick_mode else 2,
            min_lr=1e-6,
            verbose=1
        )
    ]
    
    # Configurar entrenamiento
    epochs = 10 if quick_mode else 50
    batch_size = 32
    validation_split = 0.2
    
    print(f"Configuración de entrenamiento:")
    print(f"  Epochs: {epochs}")
    print(f"  Batch size: {batch_size}")
    print(f"  Validation split: {validation_split}")
    
    # Entrenar modelo
    history = cnn_model.fit(
        X_cnn_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
        verbose=1
    )
    
    # Cargar mejor modelo
    if os.path.exists('model/exohunter_model_temp.h5'):
        cnn_model = tf.keras.models.load_model('model/exohunter_model_temp.h5')
    
    # Predicciones CNN
    cnn_pred_proba = cnn_model.predict(X_cnn_test).flatten()
    cnn_pred = (cnn_pred_proba > 0.5).astype(int)
    
    # Métricas CNN
    cnn_auc = roc_auc_score(y_test, cnn_pred_proba)
    cnn_accuracy = np.mean(cnn_pred == y_test)
    
    print(f"CNN - AUC: {cnn_auc:.4f}, Accuracy: {cnn_accuracy:.4f}")
    
    results['cnn_model'] = cnn_model
    results['cnn_metrics'] = {
        'auc': cnn_auc,
        'accuracy': cnn_accuracy,
        'history': history.history
    }
    results['test_data'] = {
        'y_test': y_test,
        'rf_pred_proba': rf_pred_proba,
        'cnn_pred_proba': cnn_pred_proba
    }
    
    return results

def save_models_and_metrics(results, output_dir='model'):
    """
    Guarda los modelos entrenados y las métricas.
    """
    print(f"\n--- Guardando Modelos y Métricas ---")
    
    Path(output_dir).mkdir(exist_ok=True)
    Path(f"{output_dir}/plots").mkdir(exist_ok=True)
    
    # Guardar RandomForest
    rf_path = f"{output_dir}/baseline.pkl"
    joblib.dump(results['rf_model'], rf_path)
    print(f"RandomForest guardado: {rf_path}")
    
    # Guardar CNN
    cnn_path = f"{output_dir}/exohunter_model.h5"
    results['cnn_model'].save(cnn_path)
    print(f"CNN guardado: {cnn_path}")
    
    # Limpiar archivo temporal
    temp_path = 'model/exohunter_model_temp.h5'
    if os.path.exists(temp_path):
        os.remove(temp_path)
    
    # Preparar métricas para guardar
    metrics = {
        'randomforest': {
            'auc': float(results['rf_metrics']['auc']),
            'accuracy': float(results['rf_metrics']['accuracy']),
            'feature_importance': results['rf_metrics']['feature_importance']
        },
        'cnn': {
            'auc': float(results['cnn_metrics']['auc']),
            'accuracy': float(results['cnn_metrics']['accuracy'])
        },
        'training_config': {
            'target_length': 500,
            'test_size': 0.2,
            'random_state': 42
        }
    }
    
    # Guardar métricas
    metrics_path = f"{output_dir}/metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"Métricas guardadas: {metrics_path}")
    
    # Crear gráficos
    create_training_plots(results, output_dir)

def create_training_plots(results, output_dir):
    """
    Crea y guarda gráficos de entrenamiento y evaluación.
    """
    print("Creando gráficos...")
    
    plt.style.use('dark_background')
    
    # 1. Gráfico de entrenamiento CNN
    history = results['cnn_metrics']['history']
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('ExoHunter - Entrenamiento CNN', fontsize=16, color='white')
    
    # Loss
    axes[0,0].plot(history['loss'], label='Train', color='#FF6B6B', linewidth=2)
    axes[0,0].plot(history['val_loss'], label='Validation', color='#4ECDC4', linewidth=2)
    axes[0,0].set_title('Loss', color='white')
    axes[0,0].set_xlabel('Epoch')
    axes[0,0].set_ylabel('Binary Crossentropy')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[0,1].plot(history['accuracy'], label='Train', color='#FF6B6B', linewidth=2)
    axes[0,1].plot(history['val_accuracy'], label='Validation', color='#4ECDC4', linewidth=2)
    axes[0,1].set_title('Accuracy', color='white')
    axes[0,1].set_xlabel('Epoch')
    axes[0,1].set_ylabel('Accuracy')
    axes[0,1].legend()
    axes[0,1].grid(True, alpha=0.3)
    
    # AUC
    if 'auc' in history:
        axes[1,0].plot(history['auc'], label='Train', color='#FF6B6B', linewidth=2)
        axes[1,0].plot(history['val_auc'], label='Validation', color='#4ECDC4', linewidth=2)
        axes[1,0].set_title('AUC', color='white')
        axes[1,0].set_xlabel('Epoch')
        axes[1,0].set_ylabel('AUC')
        axes[1,0].legend()
        axes[1,0].grid(True, alpha=0.3)
    
    # ROC Curves
    test_data = results['test_data']
    
    # ROC RandomForest
    rf_fpr, rf_tpr, _ = roc_curve(test_data['y_test'], test_data['rf_pred_proba'])
    rf_auc = results['rf_metrics']['auc']
    
    # ROC CNN
    cnn_fpr, cnn_tpr, _ = roc_curve(test_data['y_test'], test_data['cnn_pred_proba'])
    cnn_auc = results['cnn_metrics']['auc']
    
    axes[1,1].plot(rf_fpr, rf_tpr, label=f'RandomForest (AUC = {rf_auc:.3f})', 
                   color='#E74C3C', linewidth=2)
    axes[1,1].plot(cnn_fpr, cnn_tpr, label=f'CNN (AUC = {cnn_auc:.3f})', 
                   color='#3498DB', linewidth=2)
    axes[1,1].plot([0, 1], [0, 1], 'k--', alpha=0.5)
    axes[1,1].set_title('ROC Curves', color='white')
    axes[1,1].set_xlabel('False Positive Rate')
    axes[1,1].set_ylabel('True Positive Rate')
    axes[1,1].legend()
    axes[1,1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/plots/training_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Feature Importance (RandomForest)
    feature_importance = results['rf_metrics']['feature_importance']
    features, importances = zip(*feature_importance[:10])  # Top 10
    
    plt.figure(figsize=(12, 8))
    plt.barh(range(len(features)), importances, color='#9B59B6')
    plt.yticks(range(len(features)), features)
    plt.xlabel('Importancia')
    plt.title('Top 10 Características - RandomForest', color='white', fontsize=14)
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(f'{output_dir}/plots/feature_importance.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"Gráficos guardados en: {output_dir}/plots/")

def main():
    parser = argparse.ArgumentParser(description='Entrenador de modelos ExoHunter')
    parser.add_argument('--data_path', type=str, default='data/synthetic_train.csv',
                       help='Ruta al dataset de entrenamiento')
    parser.add_argument('--quick', action='store_true',
                       help='Modo rápido para demos (pocas épocas, menos datos)')
    parser.add_argument('--target_length', type=int, default=500,
                       help='Longitud objetivo para las curvas')
    parser.add_argument('--output_dir', type=str, default='model',
                       help='Directorio de salida para modelos')
    
    args = parser.parse_args()
    
    print("=== ExoHunter - Entrenador de Modelos ===")
    print(f"Configuración:")
    print(f"  Dataset: {args.data_path}")
    print(f"  Modo rápido: {args.quick}")
    print(f"  Longitud objetivo: {args.target_length}")
    print(f"  Directorio salida: {args.output_dir}")
    print()
    
    try:
        # Crear directorio de salida
        Path(args.output_dir).mkdir(exist_ok=True)
        
        # Verificar que existen los datos
        if not os.path.exists(args.data_path):
            print(f"⚠️  No se encuentra {args.data_path}")
            print("Ejecutando generador de datos sintéticos...")
            os.system(f"python data/generate_synthetic.py --n_samples {'200' if args.quick else '1000'}")
        
        # Cargar y preprocesar datos
        X_cnn, X_rf, y, feature_names = load_and_preprocess_data(
            args.data_path, 
            target_length=args.target_length,
            quick_mode=args.quick
        )
        
        # Entrenar modelos
        results = train_models(X_cnn, X_rf, y, feature_names, quick_mode=args.quick)
        
        # Guardar resultados
        save_models_and_metrics(results, args.output_dir)
        
        print("\n=== Entrenamiento Completado ===")
        print(f"Modelos guardados en: {args.output_dir}/")
        print(f"RandomForest AUC: {results['rf_metrics']['auc']:.4f}")
        print(f"CNN AUC: {results['cnn_metrics']['auc']:.4f}")
        
    except Exception as e:
        print(f"❌ Error durante el entrenamiento: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
