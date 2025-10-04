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

def download_kepler_kois():
    """
    Descarga tabla de KOIs desde NASA Exoplanet Archive
    Retorna DataFrame con características y etiquetas
    """
    print("📡 Descargando datos de Kepler desde NASA Exoplanet Archive...")
    
    # Query TAP para obtener KOIs con disposición y características clave
    query = """
    SELECT 
        kepoi_name,
        kepid,
        koi_disposition,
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
        
        # Guardar versión procesada
        processed_path = output_dir / "kepler_kois_processed.csv"
        df.to_csv(processed_path, index=False)
        print(f"\n💾 Guardado en: {processed_path}")
        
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
    # Descargar tabla de KOIs
    df = download_kepler_kois()
    
    if df is not None:
        print("\n" + "="*60)
        print("📈 ESTADÍSTICAS DEL DATASET")
        print("="*60)
        print(f"Total objetos: {len(df)}")
        print(f"\nCaracterísticas disponibles: {df.shape[1]}")
        print(f"\nPrimeras filas:")
        print(df[['kepoi_name', 'label', 'koi_period', 'koi_depth', 'koi_prad']].head())
        
        # Opcional: descarga muestra de curvas de luz reales
        # download_light_curves_sample(df, n_samples=30)
