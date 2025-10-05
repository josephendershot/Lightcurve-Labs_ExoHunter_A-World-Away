#!/usr/bin/env python3
"""
Script de entrenamiento de modelos multiclase para ExoHunter.
Entrena modelos para clasificar en 3 categorías usando datos reales de Kepler:
- CONFIRMED (0): Exoplanetas confirmados
- CANDIDATE (1): Candidatos a exoplanetas
- FALSE POSITIVE (2): Falsos positivos

Salidas:
- model/exohunter_model.h5: Modelo CNN entrenado
- model/baseline.pkl: Modelo RandomForest
- model/metrics.json: Métricas de evaluación
- model/label_encoder.pkl: Mapeo de etiquetas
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
from sklearn.metrics import classification_report, confusion_matrix
import joblib
import tensorflow as tf
from tensorflow.keras.models import Sequential  # type: ignore
from tensorflow.keras.layers import Conv1D, MaxPooling1D, Flatten, Dense, Dropout, BatchNormalization  # type: ignore
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint, ReduceLROnPlateau  # type: ignore
from tensorflow.keras.optimizers import Adam  # type: ignore
from tensorflow.keras.utils import to_categorical  # type: ignore
import sys

sys.path.append('../' if os.path.exists('../utils') else '.')

np.random.seed(42)
tf.random.set_seed(42)

def load_nasa_koi_data(csv_path, use_synthetic_curves=True):
    """
    Carga datos reales de Kepler KOIs y crea características.
    
    Args:
        csv_path: Ruta al CSV con KOIs procesados
        use_synthetic_curves: Si usar características en lugar de curvas sintéticas
    
    Returns:
        X_rf: Características para RandomForest
        y: Etiquetas (0=confirmed, 1=candidate, 2=false_positive)
        feature_names: Nombres de características
    """
    print(f"📂 Cargando datos de Kepler desde: {csv_path}")
    
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"No se encuentra {csv_path}")
    
    df = pd.read_csv(csv_path)
    
    print(f"✅ Cargados {len(df)} KOIs")
    print(f"\n📊 Distribución de clases:")
    print(df['label'].value_counts())
    
    # Características para modelo
    feature_cols = [
        'koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 
        'koi_model_snr', 'koi_score'
    ]
    
    # Rellenar NaN con medianas
    for col in feature_cols:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    
    X_rf = df[feature_cols].values
    y = df['label'].values
    
    # Limpiar filas con NaN restantes
    valid_rows = ~np.isnan(X_rf).any(axis=1)
    X_rf = X_rf[valid_rows]
    y = y[valid_rows]
    
    print(f"\n✨ Dataset limpio:")
    print(f"  Muestras: {len(X_rf)}")
    print(f"  Características: {len(feature_cols)}")
    print(f"  Balance: {np.bincount(y.astype(int))}")
    
    return X_rf, y, feature_cols

def generate_synthetic_light_curves(X_rf, y, n_points=500):
    """
    Genera curvas de luz sintéticas basadas en características de KOIs.
    Esto permite entrenar la CNN sin descargar curvas reales (muy pesadas).
    """
    print("\n🌟 Generando curvas de luz sintéticas...")
    
    X_cnn = []
    
    for i in range(len(X_rf)):
        # Extraer parámetros
        period = X_rf[i, 0]
        duration = X_rf[i, 1]
        depth = X_rf[i, 2]
        snr = X_rf[i, 4]
        
        # Crear serie temporal
        time = np.linspace(0, max(period * 3, 30), n_points)
        flux = np.ones(n_points)
        
        # Agregar ruido basado en SNR
        noise_level = max(0.001, depth / max(snr, 1))
        flux += np.random.normal(0, noise_level, n_points)
        
        # Agregar tránsitos para exoplanetas confirmados y candidatos
        if y[i] in [0, 1]:  # confirmed o candidate
            n_transits = int(time[-1] / period) + 1
            for j in range(n_transits):
                transit_center = j * period
                transit_mask = np.abs(time - transit_center) < duration / 2
                flux[transit_mask] -= depth / 1e6  # Profundidad normalizada
        
        # Normalizar
        flux = flux / np.median(flux)
        
        X_cnn.append(flux.reshape(-1, 1))
    
    X_cnn = np.array(X_cnn)
    print(f"✅ Generadas {len(X_cnn)} curvas sintéticas")
    
    return X_cnn

def build_cnn_multiclass(input_shape, n_classes=3):
    """
    Construye modelo CNN para clasificación en 3 clases.
    """
    model = Sequential([
        Conv1D(filters=16, kernel_size=5, activation='relu', input_shape=input_shape),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        
        Conv1D(filters=32, kernel_size=5, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        
        Conv1D(filters=64, kernel_size=3, activation='relu'),
        BatchNormalization(),
        MaxPooling1D(pool_size=2),
        
        Flatten(),
        Dense(128, activation='relu'),
        Dropout(0.4),
        Dense(64, activation='relu'),
        Dropout(0.3),
        Dense(n_classes, activation='softmax')
    ])
    
    model.compile(
        optimizer=Adam(learning_rate=0.001),
        loss='categorical_crossentropy',
        metrics=['accuracy']
    )
    
    return model

def train_models(X_cnn, X_rf, y, feature_names, quick_mode=False):
    """
    Entrena modelos CNN y RandomForest para 3 clases.
    """
    print("\n=== Entrenamiento de Modelos Multiclase ===")
    
    # División train/test estratificada
    X_cnn_train, X_cnn_test, y_train, y_test = train_test_split(
        X_cnn, y, test_size=0.2, random_state=42, stratify=y
    )
    
    X_rf_train, X_rf_test, _, _ = train_test_split(
        X_rf, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Train: {len(X_cnn_train)} | Test: {len(X_cnn_test)}")
    
    results = {}
    
    # ===== RANDOM FOREST =====
    print("\n--- Entrenando RandomForest ---")
    
    rf_model = RandomForestClassifier(
        n_estimators=100 if not quick_mode else 50,
        max_depth=15,
        min_samples_split=5,
        min_samples_leaf=2,
        random_state=42,
        n_jobs=-1,
        class_weight='balanced'
    )
    
    rf_model.fit(X_rf_train, y_train)
    rf_pred = rf_model.predict(X_rf_test)
    rf_accuracy = np.mean(rf_pred == y_test)
    
    print(f"RandomForest Accuracy: {rf_accuracy:.4f}")
    print("\nReporte de clasificación (RF):")
    print(classification_report(y_test, rf_pred, 
                                target_names=['Confirmed', 'Candidate', 'False Positive']))
    
    # Importancia de características
    feature_importance = list(zip(feature_names, rf_model.feature_importances_))
    feature_importance.sort(key=lambda x: float(x[1]), reverse=True)
    
    print("\nTop características:")
    for name, importance in feature_importance:
        print(f"  {name:20s}: {importance:.4f}")
    
    results['rf_model'] = rf_model
    results['rf_metrics'] = {
        'accuracy': float(rf_accuracy),
        'feature_importance': feature_importance,
        'confusion_matrix': confusion_matrix(y_test, rf_pred).tolist()
    }
    
    # ===== CNN =====
    print("\n--- Entrenando CNN ---")
    
    # Convertir etiquetas a one-hot
    y_train_cat = to_categorical(y_train, num_classes=3)
    y_test_cat = to_categorical(y_test, num_classes=3)
    
    input_shape = (X_cnn.shape[1], X_cnn.shape[2])
    cnn_model = build_cnn_multiclass(input_shape, n_classes=3)
    
    print(f"Arquitectura CNN multiclase:")
    cnn_model.summary()
    
    callbacks = [
        EarlyStopping(
            monitor='val_loss',
            patience=10 if not quick_mode else 3,
            restore_best_weights=True,
            verbose=1
        ),
        ModelCheckpoint(
            'model/exohunter_model_temp.h5',
            monitor='val_accuracy',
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
    
    epochs = 15 if quick_mode else 50
    
    history = cnn_model.fit(
        X_cnn_train, y_train_cat,
        epochs=epochs,
        batch_size=32,
        validation_split=0.2,
        callbacks=callbacks,
        verbose=1
    )
    
    # Cargar mejor modelo
    if os.path.exists('model/exohunter_model_temp.h5'):
        cnn_model = tf.keras.models.load_model('model/exohunter_model_temp.h5')  # type: ignore
    
    # Predicciones
    cnn_pred_proba = cnn_model.predict(X_cnn_test)
    cnn_pred = np.argmax(cnn_pred_proba, axis=1)
    cnn_accuracy = np.mean(cnn_pred == y_test)
    
    print(f"\nCNN Accuracy: {cnn_accuracy:.4f}")
    print("\nReporte de clasificación (CNN):")
    print(classification_report(y_test, cnn_pred,
                                target_names=['Confirmed', 'Candidate', 'False Positive']))
    
    results['cnn_model'] = cnn_model
    results['cnn_metrics'] = {
        'accuracy': float(cnn_accuracy),
        'history': history.history,
        'confusion_matrix': confusion_matrix(y_test, cnn_pred).tolist()
    }
    results['test_data'] = {
        'y_test': y_test,
        'rf_pred': rf_pred,
        'cnn_pred': cnn_pred
    }
    
    return results

def save_models_and_metrics(results, output_dir='model'):
    """
    Guarda modelos y métricas.
    """
    print(f"\n--- Guardando Modelos ---")
    
    Path(output_dir).mkdir(exist_ok=True)
    Path(f"{output_dir}/plots").mkdir(exist_ok=True)
    
    # Guardar RandomForest
    rf_path = f"{output_dir}/baseline.pkl"
    joblib.dump(results['rf_model'], rf_path)
    print(f"✅ RandomForest: {rf_path}")
    
    # Guardar CNN
    cnn_path = f"{output_dir}/exohunter_model.h5"
    results['cnn_model'].save(cnn_path)
    print(f"✅ CNN: {cnn_path}")
    
    # Limpiar temporal
    if os.path.exists('model/exohunter_model_temp.h5'):
        os.remove('model/exohunter_model_temp.h5')
    
    # Guardar mapeo de etiquetas
    label_map = {
        0: 'confirmed',
        1: 'candidate',
        2: 'false_positive'
    }
    label_path = f"{output_dir}/label_map.json"
    with open(label_path, 'w') as f:
        json.dump(label_map, f, indent=2)
    print(f"✅ Label map: {label_path}")
    
    # Métricas
    metrics = {
        'model_type': 'multiclass',
        'n_classes': 3,
        'classes': ['confirmed', 'candidate', 'false_positive'],
        'randomforest': {
            'accuracy': results['rf_metrics']['accuracy'],
            'confusion_matrix': results['rf_metrics']['confusion_matrix'],
            'feature_importance': results['rf_metrics']['feature_importance']
        },
        'cnn': {
            'accuracy': results['cnn_metrics']['accuracy'],
            'confusion_matrix': results['cnn_metrics']['confusion_matrix']
        }
    }
    
    metrics_path = f"{output_dir}/metrics.json"
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    print(f"✅ Métricas: {metrics_path}")
    
    # Crear gráficos
    create_plots(results, output_dir)

def create_plots(results, output_dir):
    """
    Crea gráficos de evaluación.
    """
    print("\n🎨 Creando gráficos...")
    
    plt.style.use('dark_background')
    
    # 1. Matrices de confusión
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    class_names = ['Confirmed', 'Candidate', 'False Pos.']
    
    # RF confusion matrix
    cm_rf = np.array(results['rf_metrics']['confusion_matrix'])
    im1 = axes[0].imshow(cm_rf, cmap='Blues')
    axes[0].set_title('RandomForest', color='white', fontsize=14)
    axes[0].set_xticks(range(3))
    axes[0].set_yticks(range(3))
    axes[0].set_xticklabels(class_names)
    axes[0].set_yticklabels(class_names)
    axes[0].set_xlabel('Predicción')
    axes[0].set_ylabel('Real')
    
    for i in range(3):
        for j in range(3):
            axes[0].text(j, i, str(cm_rf[i, j]), ha='center', va='center', 
                        color='white' if cm_rf[i, j] < cm_rf.max() / 2 else 'black')
    
    # CNN confusion matrix
    cm_cnn = np.array(results['cnn_metrics']['confusion_matrix'])
    im2 = axes[1].imshow(cm_cnn, cmap='Greens')
    axes[1].set_title('CNN', color='white', fontsize=14)
    axes[1].set_xticks(range(3))
    axes[1].set_yticks(range(3))
    axes[1].set_xticklabels(class_names)
    axes[1].set_yticklabels(class_names)
    axes[1].set_xlabel('Predicción')
    axes[1].set_ylabel('Real')
    
    for i in range(3):
        for j in range(3):
            axes[1].text(j, i, str(cm_cnn[i, j]), ha='center', va='center',
                        color='white' if cm_cnn[i, j] < cm_cnn.max() / 2 else 'black')
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/plots/confusion_matrices.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 2. Historial de entrenamiento CNN
    history = results['cnn_metrics']['history']
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Loss
    axes[0].plot(history['loss'], label='Train', color='#FF6B6B', linewidth=2)
    axes[0].plot(history['val_loss'], label='Validation', color='#4ECDC4', linewidth=2)
    axes[0].set_title('Loss', color='white', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Categorical Crossentropy')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy
    axes[1].plot(history['accuracy'], label='Train', color='#FF6B6B', linewidth=2)
    axes[1].plot(history['val_accuracy'], label='Validation', color='#4ECDC4', linewidth=2)
    axes[1].set_title('Accuracy', color='white', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Accuracy')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(f'{output_dir}/plots/training_history.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Gráficos guardados en: {output_dir}/plots/")

def main():
    parser = argparse.ArgumentParser(description='Entrenador multiclase ExoHunter')
    parser.add_argument('--data_path', type=str, 
                       default='data/nasa_kepler/kepler_kois_processed.csv',
                       help='Ruta al CSV de KOIs procesados')
    parser.add_argument('--quick', action='store_true',
                       help='Modo rápido para pruebas')
    parser.add_argument('--output_dir', type=str, default='model',
                       help='Directorio de salida')
    
    args = parser.parse_args()
    
    print("=== ExoHunter - Entrenador Multiclase ===")
    print(f"Dataset: {args.data_path}")
    print(f"Modo rápido: {args.quick}")
    print()
    
    try:
        # Cargar datos de KOIs
        X_rf, y, feature_names = load_nasa_koi_data(args.data_path)
        
        # Generar curvas sintéticas para CNN
        X_cnn = generate_synthetic_light_curves(X_rf, y, n_points=500)
        
        # Entrenar modelos
        results = train_models(X_cnn, X_rf, y, feature_names, quick_mode=args.quick)
        
        # Guardar
        save_models_and_metrics(results, args.output_dir)
        
        print("\n✅ Entrenamiento completado")
        print(f"RandomForest Accuracy: {results['rf_metrics']['accuracy']:.4f}")
        print(f"CNN Accuracy: {results['cnn_metrics']['accuracy']:.4f}")
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
