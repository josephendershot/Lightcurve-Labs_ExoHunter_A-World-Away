"""
Script para descargar datos de series temporales de Kepler desde Kaggle
Descarga curvas de luz preprocesadas listas para modelos CNN
Dataset: Kepler Labelled Time Series Data

Estructura:
- LABEL: 2 = exoplaneta confirmado, 1 = sin exoplaneta
- FLUX.1 a FLUX.3197: valores de flujo de la curva de luz

Desafío: Desequilibrio de clases (37 exoplanetas vs 5050 sin exoplanetas)
"""

import requests
import pandas as pd
import os
from pathlib import Path
import numpy as np

def download_time_series():
    """
    Descarga archivos exoTrain.csv y exoTest.csv desde Google Storage
    Fuente: https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data
    Mirror: Google Cloud Storage
    """
    print("📡 Descargando datos de series temporales de Kepler...")
    
    base_url = "https://storage.googleapis.com/exoplanet-ml-dev-data/kepler-labelled-time-series-data"
    files = {
        'train': 'exoTrain.csv',
        'test': 'exoTest.csv'
    }
    
    output_dir = Path(__file__).parent / "time_series"
    output_dir.mkdir(exist_ok=True)
    
    datasets = {}
    
    for split, filename in files.items():
        print(f"\n📥 Descargando {filename}...")
        url = f"{base_url}/{filename}"
        
        try:
            response = requests.get(url, timeout=180)
            response.raise_for_status()
            
            csv_path = output_dir / filename
            with open(csv_path, 'w') as f:
                f.write(response.text)
            
            df = pd.read_csv(csv_path)
            datasets[split] = df
            
            print(f"✅ Descargado {filename}: {df.shape[0]} muestras, {df.shape[1]} columnas")
            
            # Analizar distribución de clases
            label_counts = df['LABEL'].value_counts()
            print(f"\n📊 Distribución de clases en {split}:")
            for label, count in label_counts.items():
                label_name = "Exoplaneta" if label == 2 else "Sin exoplaneta"
                pct = 100 * count / len(df)
                print(f"  {label_name} (LABEL={label}): {count} ({pct:.1f}%)")
            
            # Calcular ratio de desequilibrio
            if len(label_counts) == 2:
                ratio = label_counts.max() / label_counts.min()
                print(f"  ⚠️  Ratio de desequilibrio: {ratio:.1f}:1")
            
        except Exception as e:
            print(f"❌ Error descargando {filename}: {e}")
            return None
    
    return datasets

def preprocess_time_series(datasets):
    """
    Preprocesa datos de series temporales
    - Normaliza valores de flujo
    - Crea etiquetas binarias (0/1)
    - Calcula estadísticas
    """
    print("\n🔧 Preprocesando datos de series temporales...")
    
    output_dir = Path(__file__).parent / "time_series"
    processed = {}
    
    for split, df in datasets.items():
        print(f"\n📊 Procesando {split}...")
        
        # Separar etiquetas y flujos
        labels = df['LABEL'].values
        flux_cols = [col for col in df.columns if col.startswith('FLUX')]
        flux_data = df[flux_cols].values
        
        print(f"  - Etiquetas: {labels.shape}")
        print(f"  - Flujos: {flux_data.shape}")
        
        # Convertir etiquetas: 2 (exoplaneta) -> 1, 1 (sin exoplaneta) -> 0
        binary_labels = (labels == 2).astype(int)
        
        # Normalizar flujos (por fila) con manejo de std=0 y epsilon
        flux_normalized = np.zeros_like(flux_data, dtype=np.float32)
        epsilon = 1e-8  # Pequeño valor para evitar división por cero
        for i in range(len(flux_data)):
            row = flux_data[i]
            median = np.median(row)
            std = np.std(row)
            if std > epsilon:
                flux_normalized[i] = (row - median) / std
            else:
                # Curva casi plana - normalizar solo restando mediana
                flux_normalized[i] = (row - median) / (std + epsilon)
        
        # Crear DataFrame procesado
        df_processed = pd.DataFrame(flux_normalized, columns=flux_cols)
        df_processed.insert(0, 'LABEL', binary_labels)
        df_processed.insert(1, 'LABEL_ORIGINAL', labels)
        
        # Guardar
        output_path = output_dir / f"exo{split.capitalize()}_processed.csv"
        df_processed.to_csv(output_path, index=False)
        print(f"  ✅ Guardado en: {output_path}")
        
        processed[split] = df_processed
        
        # Estadísticas de normalización
        print(f"  📈 Estadísticas de flujo normalizado:")
        print(f"    Media: {flux_normalized.mean():.3f}")
        print(f"    Std: {flux_normalized.std():.3f}")
        print(f"    Min: {flux_normalized.min():.3f}")
        print(f"    Max: {flux_normalized.max():.3f}")
    
    return processed

def analyze_class_imbalance(datasets):
    """
    Analiza el desequilibrio de clases y sugiere técnicas de balanceo
    """
    print("\n" + "="*60)
    print("⚖️  ANÁLISIS DE DESEQUILIBRIO DE CLASES")
    print("="*60)
    
    for split, df in datasets.items():
        print(f"\n{split.upper()} SET:")
        
        counts = df['LABEL'].value_counts()
        total = len(df)
        
        exo = counts.get(2, 0)
        no_exo = counts.get(1, 0)
        
        print(f"  Exoplanetas: {exo} ({100*exo/total:.1f}%)")
        print(f"  Sin exoplanetas: {no_exo} ({100*no_exo/total:.1f}%)")
        
        if exo > 0 and no_exo > 0:
            # Calcular ratio mayoría:minoría (siempre > 1)
            if no_exo >= exo:
                ratio = no_exo / exo
                print(f"  Ratio de desequilibrio (sin_exo:exo): {ratio:.1f}:1")
            else:
                ratio = exo / no_exo
                print(f"  Ratio de desequilibrio (exo:sin_exo): {ratio:.1f}:1")
            
            print(f"\n  💡 Técnicas recomendadas para balancear:")
            print(f"    - SMOTE (sobremuestreo sintético)")
            print(f"    - Submuestreo aleatorio de clase mayoritaria")
            print(f"    - Pesos de clase en función de pérdida:")
            class_weight_0 = total / (2 * no_exo)
            class_weight_1 = total / (2 * exo)
            print(f"      class_weight={{0: {class_weight_0:.2f}, 1: {class_weight_1:.2f}}}")

if __name__ == "__main__":
    # Descargar datos
    datasets = download_time_series()
    
    if datasets:
        # Preprocesar
        processed = preprocess_time_series(datasets)
        
        # Analizar desequilibrio
        analyze_class_imbalance(datasets)
        
        print("\n" + "="*60)
        print("✅ DESCARGA COMPLETADA")
        print("="*60)
        print(f"\nArchivos generados:")
        print(f"  - data/time_series/exoTrain.csv (original)")
        print(f"  - data/time_series/exoTest.csv (original)")
        print(f"  - data/time_series/exoTrain_processed.csv (normalizado)")
        print(f"  - data/time_series/exoTest_processed.csv (normalizado)")
        
        print(f"\n💡 Próximos pasos:")
        print(f"  1. Entrenar modelo CNN con datos normalizados")
        print(f"  2. Aplicar técnicas de balanceo de clases")
        print(f"  3. Evaluar con métricas apropiadas para datos desbalanceados")
        print(f"     (F1-score, AUC-ROC, matriz de confusión)")
