"""
Script para descargar datos reales de Kepler desde NASA Exoplanet Archive
Descarga KOIs (Kepler Objects of Interest) con etiquetas de 3 categorías:
- CONFIRMED: Exoplanetas confirmados
- CANDIDATE: Candidatos a exoplanetas
- FALSE POSITIVE: Falsos positivos
"""

import requests
import pandas as pd
import os
from pathlib import Path

def download_kaggle_mirror():
    """
    Descarga CSV de KOI desde NASA TAP (datos en vivo más confiables que mirrors estáticos)
    Nota: Los mirrors de Kaggle en GitHub pueden estar desactualizados o incorrectos.
    Se recomienda usar NASA TAP directamente para datos verificados.
    """
    print("📡 Descargando datos de Kepler desde NASA Exoplanet Archive (TAP)...")
    print("  (Nota: Usando TAP en vez de mirror por confiabilidad)")
    
    try:
        # Usar TAP directamente - más confiable que mirrors
        df = download_kepler_kois()
        
        if df is not None:
            output_dir = Path(__file__).parent / "nasa_kepler"
            output_dir.mkdir(exist_ok=True)
            
            csv_path = output_dir / "kepler_kois_tap.csv"
            df.to_csv(csv_path, index=False)
            
            print(f"✅ Descargados {len(df)} KOIs desde NASA TAP")
            print(f"📊 Columnas disponibles: {len(df.columns)}")
            
            return df, csv_path
        else:
            print(f"❌ Error descargando desde NASA TAP")
            return None, None
        
    except Exception as e:
        print(f"❌ Error: {e}")
        return None, None

def download_kepler_kois():
    """
    Descarga tabla de KOIs desde NASA Exoplanet Archive
    Incluye TODAS las características clave mencionadas en la documentación:
    - Características físicas: period, depth, duration, prad, teq, insol
    - Banderas de falsos positivos: fpflag_nt, fpflag_ss, fpflag_co, fpflag_ec
    - Disposiciones: koi_disposition (experto) y koi_pdisposition (pipeline)
    """
    print("📡 Descargando datos de Kepler desde NASA Exoplanet Archive...")
    
    # Query TAP con TODAS las características documentadas + adicionales necesarias
    query = """
    SELECT 
        kepoi_name,
        kepid,
        koi_disposition,
        koi_pdisposition,
        koi_score,
        koi_period,
        koi_time0bk,
        koi_impact,
        koi_duration,
        koi_depth,
        koi_prad,
        koi_teq,
        koi_insol,
        koi_model_snr,
        koi_steff,
        koi_slogg,
        koi_srad,
        koi_fpflag_nt,
        koi_fpflag_ss,
        koi_fpflag_co,
        koi_fpflag_ec,
        koi_quarters,
        ra,
        dec
    FROM cumulative
    WHERE koi_disposition IS NOT NULL AND kepid IS NOT NULL
    """
    
    url = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    params = {
        'query': query,
        'format': 'csv'
    }
    
    try:
        response = requests.get(url, params=params, timeout=60)
        response.raise_for_status()
        
        # Guardar CSV
        output_dir = Path(__file__).parent / "nasa_kepler"
        output_dir.mkdir(exist_ok=True)
        
        csv_path = output_dir / "kepler_kois_labeled.csv"
        with open(csv_path, 'w') as f:
            f.write(response.text)
        
        # Cargar y procesar
        df = pd.read_csv(csv_path)
        
        print(f"✅ Descargados {len(df)} KOIs")
        print(f"\n📊 Distribución de clases:")
        print(df['koi_disposition'].value_counts())
        
        # Mapear a 3 categorías limpias
        df['label'] = df['koi_disposition'].map({
            'CONFIRMED': 'confirmed',
            'CANDIDATE': 'candidate',
            'FALSE POSITIVE': 'false_positive'
        })
        
        # Remover filas sin clasificación
        df = df.dropna(subset=['label'])
        
        print(f"\n✨ Dataset limpio: {len(df)} objetos")
        print(df['label'].value_counts())
        
        # Validar características clave documentadas + adicionales requeridas por pipelines
        required_features = [
            'koi_period', 'koi_depth', 'koi_duration', 'koi_prad',
            'koi_teq', 'koi_insol', 'koi_score',
            'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec',
            'koi_model_snr', 'koi_time0bk', 'koi_impact'  # Requeridas por pipelines
        ]
        
        missing_features = [f for f in required_features if f not in df.columns]
        if missing_features:
            print(f"⚠️  Características faltantes: {missing_features}")
        else:
            print(f"✅ Todas las características requeridas están presentes ({len(required_features)} features)")
        
        # Guardar versión procesada
        processed_path = output_dir / "kepler_kois_processed.csv"
        df.to_csv(processed_path, index=False)
        print(f"\n💾 Guardado en: {processed_path}")
        
        # Análisis de comparación disposition vs pdisposition
        if 'koi_pdisposition' in df.columns:
            print(f"\n📊 Análisis disposition vs pdisposition:")
            comparison = pd.crosstab(
                df['koi_disposition'], 
                df['koi_pdisposition'], 
                rownames=['Expert'], 
                colnames=['Pipeline']
            )
            print(comparison)
        
        return df
        
    except Exception as e:
        print(f"❌ Error descargando datos: {e}")
        return None

def download_light_curves_sample(df, n_samples=100):
    """
    Descarga muestra de curvas de luz reales usando astroquery
    (Requiere instalar astroquery y lightkurve)
    """
    print(f"\n🌟 Descargando {n_samples} curvas de luz de ejemplo...")
    
    try:
        from astroquery.mast import Observations
        import lightkurve as lk
        
        output_dir = Path(__file__).parent / "nasa_kepler" / "light_curves"
        output_dir.mkdir(exist_ok=True, parents=True)
        
        # Tomar muestra balanceada
        sample = df.groupby('label').head(n_samples // 3)
        
        downloaded = 0
        for idx, row in sample.iterrows():
            kep_id = row['kepoi_name'].replace('K', 'KIC ')
            
            try:
                # Buscar curva de luz
                search_result = lk.search_lightcurve(kep_id, mission='Kepler')
                
                if len(search_result) > 0:
                    lc = search_result[0].download()
                    
                    # Guardar como CSV
                    lc_df = lc.to_pandas()
                    filename = f"{row['kepoi_name']}_{row['label']}.csv"
                    lc_df.to_csv(output_dir / filename, index=False)
                    
                    downloaded += 1
                    if downloaded % 10 == 0:
                        print(f"  Descargadas {downloaded} curvas...")
                        
            except Exception as e:
                continue
        
        print(f"✅ Descargadas {downloaded} curvas de luz reales")
        
    except ImportError:
        print("⚠️  Para descargar curvas de luz, instala: pip install astroquery lightkurve")
    except Exception as e:
        print(f"❌ Error descargando curvas: {e}")

if __name__ == "__main__":
    import sys
    
    print("="*60)
    print("🌌 DESCARGA DE DATOS DE KEPLER")
    print("="*60)
    print("\nOpciones disponibles:")
    print("  1. NASA Exoplanet Archive (TAP) - Datos en vivo, actualizados")
    print("  2. Kaggle Mirror (GitHub) - Estático, rápido, sin API keys")
    print("="*60)
    
    # Permitir selección por argumento de línea de comandos
    source = sys.argv[1] if len(sys.argv) > 1 else "nasa"
    
    if source == "kaggle":
        df, csv_path = download_kaggle_mirror()
        if df is not None:
            # Procesar igual que NASA
            df['label'] = df['koi_disposition'].map({
                'CONFIRMED': 'confirmed',
                'CANDIDATE': 'candidate',
                'FALSE POSITIVE': 'false_positive'
            })
            df = df.dropna(subset=['label'])
            
            output_dir = Path(__file__).parent / "nasa_kepler"
            processed_path = output_dir / "kepler_kois_processed_kaggle.csv"
            df.to_csv(processed_path, index=False)
            print(f"💾 Procesado y guardado en: {processed_path}")
    else:
        df = download_kepler_kois()
    
    if df is not None:
        print("\n" + "="*60)
        print("📈 ESTADÍSTICAS DEL DATASET")
        print("="*60)
        print(f"Total objetos: {len(df)}")
        print(f"\nCaracterísticas disponibles: {df.shape[1]}")
        print(f"\nPrimeras filas:")
        display_cols = ['kepoi_name', 'label', 'koi_period', 'koi_depth', 'koi_prad']
        available_cols = [c for c in display_cols if c in df.columns]
        print(df[available_cols].head())
        
        # Estadísticas de banderas de falsos positivos
        fpflags = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
        available_flags = [f for f in fpflags if f in df.columns]
        if available_flags:
            print(f"\n📊 Banderas de Falsos Positivos:")
            for flag in available_flags:
                flagged = (df[flag] == 1).sum()
                pct = 100 * flagged / len(df)
                print(f"  {flag}: {flagged} objetos ({pct:.1f}%)")
        
        # Opcional: descarga muestra de curvas de luz reales
        # download_light_curves_sample(df, n_samples=30)
