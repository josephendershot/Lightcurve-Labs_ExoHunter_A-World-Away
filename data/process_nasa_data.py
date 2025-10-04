"""
Procesa datos descargados de NASA Kepler para entrenamiento
Crea dataset balanceado con 3 categorías
"""

import pandas as pd
import numpy as np
from pathlib import Path

def process_kepler_data():
    """Procesa KOIs descargados y crea dataset limpio"""
    
    input_path = Path(__file__).parent / "nasa_kepler" / "kepler_kois_raw.csv"
    
    if not input_path.exists():
        print(f"❌ No se encontró {input_path}")
        return None
    
    print(f"📂 Cargando datos desde {input_path}...")
    df = pd.read_csv(input_path)
    
    print(f"✅ Cargados {len(df)} registros")
    print(f"\n📊 Columnas disponibles:")
    print(df.columns.tolist())
    
    # Mostrar distribución original
    print(f"\n📈 Distribución de clases original:")
    print(df['koi_disposition'].value_counts())
    
    # Mapear a 3 categorías
    label_map = {
        'CONFIRMED': 0,        # Exoplaneta confirmado
        'CANDIDATE': 1,         # Candidato a exoplaneta  
        'FALSE POSITIVE': 2     # Falso positivo
    }
    
    df['label'] = df['koi_disposition'].map(label_map)
    df['label_name'] = df['koi_disposition'].str.lower().str.replace(' ', '_')
    
    # Remover filas sin etiqueta
    df = df.dropna(subset=['label'])
    
    print(f"\n✨ Dataset procesado: {len(df)} objetos")
    print(f"\n📊 Distribución final:")
    for label, name in enumerate(['CONFIRMED', 'CANDIDATE', 'FALSE POSITIVE']):
        count = (df['label'] == label).sum()
        pct = 100 * count / len(df)
        print(f"  {name:15s}: {count:4d} ({pct:5.1f}%)")
    
    # Rellenar NaN con medianas
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if col != 'label':
            df[col].fillna(df[col].median(), inplace=True)
    
    # Guardar dataset procesado
    output_path = Path(__file__).parent / "nasa_kepler" / "kepler_kois_processed.csv"
    df.to_csv(output_path, index=False)
    print(f"\n💾 Dataset guardado en: {output_path}")
    
    # Crear versión compacta solo con features importantes
    essential_cols = [
        'kepoi_name', 'koi_disposition', 'label', 'label_name',
        'koi_period', 'koi_duration', 'koi_depth', 'koi_prad', 
        'koi_model_snr', 'koi_score'
    ]
    
    df_compact = df[essential_cols].copy()
    compact_path = Path(__file__).parent / "nasa_kepler" / "kepler_kois_compact.csv"
    df_compact.to_csv(compact_path, index=False)
    print(f"💾 Dataset compacto guardado en: {compact_path}")
    
    return df

if __name__ == "__main__":
    df = process_kepler_data()
    
    if df is not None:
        print("\n" + "="*60)
        print("📋 RESUMEN DEL DATASET")
        print("="*60)
        print(f"Total objetos: {len(df)}")
        print(f"Características: {df.shape[1]}")
        print(f"\nPrimeras filas:")
        print(df[['kepoi_name', 'label_name', 'koi_period', 'koi_depth', 'koi_prad']].head(10))
        
        print(f"\n📊 Estadísticas:")
        print(df[['koi_period', 'koi_duration', 'koi_depth', 'koi_model_snr']].describe())
