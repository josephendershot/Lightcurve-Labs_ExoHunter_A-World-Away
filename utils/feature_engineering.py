"""
Ingeniería de características para datos tabulares KOI
Extrae y procesa las 11 características clave documentadas en la guía NASA

Características documentadas (Tabla 2):
1. koi_period - Período orbital (días)
2. koi_depth - Profundidad del tránsito (ppm)
3. koi_duration - Duración del tránsito (horas)
4. koi_prad - Radio planetario (radios terrestres)
5. koi_teq - Temperatura de equilibrio (Kelvin)
6. koi_insol - Flujo de insolación (unidades solares terrestres)
7. koi_fpflag_nt - Bandera "No es un Tránsito"
8. koi_fpflag_ss - Bandera "Secundario Estelar" (binaria eclipsante)
9. koi_fpflag_co - Bandera "Contaminación por Centroide"
10. koi_fpflag_ec - Bandera "Contaminación Ephemeris"
11. koi_score - Puntuación de disposición (0-1)
"""

import pandas as pd
import numpy as np
from typing import Tuple, List, Optional, Dict
from pathlib import Path

class KOIFeatureExtractor:
    """Extractor de características para datos KOI"""
    
    # Características esenciales documentadas
    ESSENTIAL_FEATURES = [
        'koi_period',      # Período orbital
        'koi_depth',       # Profundidad del tránsito
        'koi_duration',    # Duración del tránsito
        'koi_prad',        # Radio planetario
        'koi_teq',         # Temperatura de equilibrio
        'koi_insol',       # Flujo de insolación
        'koi_fpflag_nt',   # Bandera: No es un tránsito
        'koi_fpflag_ss',   # Bandera: Secundario estelar
        'koi_fpflag_co',   # Bandera: Contaminación centroide
        'koi_fpflag_ec',   # Bandera: Contaminación ephemeris
        'koi_score'        # Score de confianza
    ]
    
    # Nombres descriptivos de banderas FP
    FPFLAG_DESCRIPTIONS = {
        'koi_fpflag_nt': 'No es un Tránsito - La curva de luz no es consistente con un planeta en tránsito',
        'koi_fpflag_ss': 'Secundario Estelar - Indica binaria eclipsante (evento secundario significativo)',
        'koi_fpflag_co': 'Contaminación Centroide - Señal proviene de estrella cercana, no del objetivo',
        'koi_fpflag_ec': 'Contaminación Ephemeris - Coincide con efemérides de binaria eclipsante conocida'
    }
    
    def __init__(self):
        self.feature_stats = {}
    
    def extract_features(
        self,
        df: pd.DataFrame,
        include_optional: bool = True
    ) -> pd.DataFrame:
        """
        Extrae características esenciales de un DataFrame de KOIs
        
        Args:
            df: DataFrame con datos KOI (raw o de NASA TAP)
            include_optional: Si True, incluye características opcionales adicionales
        
        Returns:
            DataFrame con solo las características esenciales
        """
        print(f"📊 Extrayendo características esenciales...")
        
        # Verificar que columnas existen
        available_features = [f for f in self.ESSENTIAL_FEATURES if f in df.columns]
        missing_features = [f for f in self.ESSENTIAL_FEATURES if f not in df.columns]
        
        if missing_features:
            print(f"⚠️  Características faltantes: {missing_features}")
            print(f"✅ Características disponibles: {len(available_features)}/{len(self.ESSENTIAL_FEATURES)}")
        else:
            print(f"✅ Todas las características esenciales presentes")
        
        # Extraer solo características disponibles
        df_features = df[available_features].copy()
        
        # Añadir características opcionales si se solicita
        if include_optional:
            optional_features = ['koi_model_snr', 'koi_time0bk', 'koi_impact']
            for feat in optional_features:
                if feat in df.columns:
                    df_features[feat] = df[feat]
        
        return df_features
    
    def clean_features(
        self,
        df: pd.DataFrame,
        strategy: str = 'median',
        drop_threshold: float = 0.5
    ) -> pd.DataFrame:
        """
        Limpia características: manejo de NaN y valores atípicos
        
        Args:
            df: DataFrame con características
            strategy: Estrategia para NaN ('median', 'mean', 'drop', 'zero')
            drop_threshold: Si una columna tiene más de este % de NaN, se elimina
        
        Returns:
            DataFrame limpio
        """
        print(f"\n🧹 Limpiando características...")
        print(f"  Estrategia para NaN: {strategy}")
        
        df_clean = df.copy()
        
        # Identificar columnas con muchos NaN
        nan_percentages = df_clean.isnull().sum() / len(df_clean)
        cols_to_drop = nan_percentages[nan_percentages > drop_threshold].index.tolist()
        
        if cols_to_drop:
            print(f"  ⚠️  Eliminando columnas con >{drop_threshold*100}% NaN: {cols_to_drop}")
            df_clean = df_clean.drop(columns=cols_to_drop)
        
        # Manejar NaN restantes
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        
        for col in numeric_cols:
            nan_count = df_clean[col].isnull().sum()
            if nan_count > 0:
                if strategy == 'median':
                    fill_value = df_clean[col].median()
                    df_clean[col].fillna(fill_value, inplace=True)
                elif strategy == 'mean':
                    fill_value = df_clean[col].mean()
                    df_clean[col].fillna(fill_value, inplace=True)
                elif strategy == 'zero':
                    df_clean[col].fillna(0, inplace=True)
                elif strategy == 'drop':
                    df_clean = df_clean.dropna(subset=[col])
                
                if strategy != 'drop':
                    print(f"    - {col}: {nan_count} NaN rellenados con {strategy}")
        
        print(f"  ✅ Dataset limpio: {len(df_clean)} filas, {df_clean.shape[1]} columnas")
        return df_clean
    
    def encode_target(
        self,
        df: pd.DataFrame,
        target_column: str = 'koi_disposition',
        encoding: str = 'binary'
    ) -> Tuple[pd.DataFrame, Dict]:
        """
        Codifica variable objetivo (disposition) para ML
        
        Args:
            df: DataFrame con columna de disposición
            target_column: Nombre de la columna objetivo
            encoding: Tipo de codificación:
                - 'binary': CONFIRMED+CANDIDATE=1, FALSE_POSITIVE=0
                - 'multiclass': 0=CONFIRMED, 1=CANDIDATE, 2=FALSE_POSITIVE
        
        Returns:
            (df con columna 'target', label_map)
        """
        print(f"\n🎯 Codificando variable objetivo...")
        
        if target_column not in df.columns:
            raise ValueError(f"Columna {target_column} no encontrada")
        
        df_encoded = df.copy()
        
        if encoding == 'binary':
            # Documentado: CONFIRMED + CANDIDATE = clase positiva (planeta)
            df_encoded['target'] = df_encoded[target_column].apply(
                lambda x: 1 if x in ['CONFIRMED', 'CANDIDATE'] else 0
            )
            label_map = {0: 'No Planeta', 1: 'Planeta'}
            print(f"  Codificación binaria: CONFIRMED+CANDIDATE=1, FALSE_POSITIVE=0")
            
        elif encoding == 'multiclass':
            label_map = {
                'CONFIRMED': 0,
                'CANDIDATE': 1,
                'FALSE POSITIVE': 2
            }
            df_encoded['target'] = df_encoded[target_column].map(label_map)
            label_map = {0: 'CONFIRMED', 1: 'CANDIDATE', 2: 'FALSE_POSITIVE'}
            print(f"  Codificación multiclase: 0=CONFIRMED, 1=CANDIDATE, 2=FALSE_POSITIVE")
        
        else:
            raise ValueError(f"Encoding '{encoding}' no soportado")
        
        # Mostrar distribución
        print(f"\n  📊 Distribución de clases:")
        for label_val, label_name in label_map.items():
            count = (df_encoded['target'] == label_val).sum()
            pct = 100 * count / len(df_encoded)
            print(f"    {label_name}: {count} ({pct:.1f}%)")
        
        return df_encoded, label_map
    
    def analyze_fpflags(self, df: pd.DataFrame) -> Dict:
        """
        Analiza banderas de falsos positivos
        
        Returns:
            Diccionario con estadísticas de cada bandera
        """
        print(f"\n🚩 Analizando banderas de falsos positivos...")
        
        fpflags = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
        available_flags = [f for f in fpflags if f in df.columns]
        
        stats = {}
        
        for flag in available_flags:
            flagged = (df[flag] == 1).sum()
            total = len(df)
            pct = 100 * flagged / total
            
            stats[flag] = {
                'count': flagged,
                'percentage': pct,
                'description': self.FPFLAG_DESCRIPTIONS.get(flag, '')
            }
            
            print(f"\n  {flag}:")
            print(f"    Objetos marcados: {flagged}/{total} ({pct:.1f}%)")
            print(f"    Significado: {stats[flag]['description']}")
        
        # Analizar combinaciones de banderas
        if len(available_flags) >= 2:
            print(f"\n  📈 Objetos con múltiples banderas:")
            any_flag = df[available_flags].sum(axis=1) > 0
            multiple_flags = df[available_flags].sum(axis=1) > 1
            
            print(f"    Con al menos 1 bandera: {any_flag.sum()} ({100*any_flag.sum()/total:.1f}%)")
            print(f"    Con 2+ banderas: {multiple_flags.sum()} ({100*multiple_flags.sum()/total:.1f}%)")
        
        return stats
    
    def compare_dispositions(
        self,
        df: pd.DataFrame,
        expert_col: str = 'koi_disposition',
        pipeline_col: str = 'koi_pdisposition'
    ) -> pd.DataFrame:
        """
        Compara disposición de expertos vs disposición del pipeline
        
        Documentación: koi_disposition es la clasificación final de expertos,
        mientras que koi_pdisposition es la clasificación automática del pipeline.
        
        Args:
            df: DataFrame con ambas columnas de disposición
            expert_col: Columna con clasificación de expertos
            pipeline_col: Columna con clasificación del pipeline
        
        Returns:
            DataFrame con análisis de concordancia
        """
        print(f"\n🔍 Comparando clasificación Experto vs Pipeline...")
        
        if expert_col not in df.columns or pipeline_col not in df.columns:
            print(f"  ⚠️  Columnas necesarias no disponibles")
            return pd.DataFrame()
        
        # Filtrar solo filas con ambas disposiciones
        df_comparison = df[[expert_col, pipeline_col]].dropna()
        
        # Calcular concordancia
        agreement = (df_comparison[expert_col] == df_comparison[pipeline_col]).sum()
        total = len(df_comparison)
        pct_agreement = 100 * agreement / total
        
        print(f"\n  📊 Concordancia global:")
        print(f"    Acuerdo: {agreement}/{total} ({pct_agreement:.1f}%)")
        print(f"    Desacuerdo: {total - agreement} ({100 - pct_agreement:.1f}%)")
        
        # Matriz de confusión
        print(f"\n  📋 Matriz de confusión:")
        confusion = pd.crosstab(
            df_comparison[expert_col],
            df_comparison[pipeline_col],
            rownames=['Experto'],
            colnames=['Pipeline'],
            margins=True
        )
        print(confusion)
        
        # Identificar discrepancias más comunes
        df_comparison['agrees'] = df_comparison[expert_col] == df_comparison[pipeline_col]
        
        return df_comparison
    
    def prepare_for_training(
        self,
        csv_path: str,
        encoding: str = 'multiclass',
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Dict:
        """
        Pipeline completo: carga → limpia → codifica → divide
        
        Args:
            csv_path: Ruta al archivo CSV con datos KOI
            encoding: 'binary' o 'multiclass'
            test_size: Proporción para test set
            random_state: Semilla aleatoria
        
        Returns:
            Dict con X_train, X_test, y_train, y_test, feature_names, label_map
        """
        from sklearn.model_selection import train_test_split
        
        print(f"="*60)
        print(f"🚀 PIPELINE DE PREPARACIÓN DE DATOS")
        print(f"="*60)
        
        # 1. Cargar datos
        print(f"\n1️⃣  Cargando datos desde {csv_path}...")
        df = pd.read_csv(csv_path)
        print(f"  Cargados {len(df)} objetos")
        
        # 2. Extraer características
        print(f"\n2️⃣  Extrayendo características...")
        df_features = self.extract_features(df)
        
        # 3. Limpiar datos
        print(f"\n3️⃣  Limpiando datos...")
        df_clean = self.clean_features(df_features, strategy='median')
        
        # 4. Codificar objetivo
        print(f"\n4️⃣  Codificando objetivo...")
        if 'koi_disposition' in df.columns:
            df_clean['koi_disposition'] = df['koi_disposition']
            df_encoded, label_map = self.encode_target(df_clean, encoding=encoding)
        else:
            raise ValueError("Columna koi_disposition no encontrada")
        
        # 5. Separar X e y
        print(f"\n5️⃣  Preparando datasets...")
        feature_cols = [c for c in df_encoded.columns if c not in ['koi_disposition', 'target']]
        X = df_encoded[feature_cols].values
        y = df_encoded['target'].values
        
        print(f"  Características (X): {X.shape}")
        print(f"  Etiquetas (y): {y.shape}")
        
        # 6. División train/test
        print(f"\n6️⃣  Dividiendo en train/test ({100*(1-test_size):.0f}%/{100*test_size:.0f}%)...")
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=y  # Mantener proporción de clases
        )
        
        print(f"  Train: {X_train.shape[0]} muestras")
        print(f"  Test: {X_test.shape[0]} muestras")
        
        # 7. Analizar banderas FP
        self.analyze_fpflags(df_encoded)
        
        # 8. Comparar disposiciones si está disponible
        if 'koi_pdisposition' in df.columns:
            df_encoded['koi_pdisposition'] = df['koi_pdisposition']
            self.compare_dispositions(df_encoded)
        
        print(f"\n" + "="*60)
        print(f"✅ PIPELINE COMPLETADO")
        print(f"="*60)
        
        return {
            'X_train': X_train,
            'X_test': X_test,
            'y_train': y_train,
            'y_test': y_test,
            'feature_names': feature_cols,
            'label_map': label_map,
            'df_processed': df_encoded
        }


if __name__ == "__main__":
    # Demo del feature extractor
    print("="*60)
    print("🔬 DEMO: Feature Engineering para KOIs")
    print("="*60)
    
    # Buscar archivo de datos
    data_dir = Path(__file__).parent.parent / "data" / "nasa_kepler"
    
    possible_files = [
        data_dir / "kepler_kois_processed.csv",
        data_dir / "kepler_kois_raw.csv",
        data_dir / "kepler_kois_labeled.csv"
    ]
    
    csv_path = None
    for f in possible_files:
        if f.exists():
            csv_path = str(f)
            break
    
    if csv_path:
        extractor = KOIFeatureExtractor()
        
        # Ejecutar pipeline completo
        data = extractor.prepare_for_training(
            csv_path,
            encoding='multiclass',
            test_size=0.2
        )
        
        print(f"\n💾 Datos listos para entrenamiento:")
        print(f"  Características: {data['feature_names']}")
        print(f"  Etiquetas: {data['label_map']}")
        
    else:
        print(f"\n⚠️  No se encontraron archivos de datos en {data_dir}")
        print(f"  Ejecuta primero: python data/download_nasa_data.py")
