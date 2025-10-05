#!/usr/bin/env python3
"""
Script para descargar datos de TOI (TESS Objects of Interest)
desde NASA Exoplanet Archive usando TAP

TOI: Candidatos a exoplanetas detectados por la misión TESS
Actualizado aproximadamente 2 veces al día desde ExoFOP-TESS
"""

import requests
import pandas as pd
import os
from pathlib import Path


class TOIDownloader:
    """Cliente para descargar datos de TESS Objects of Interest"""
    
    TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    
    # Se descargarán todas las columnas disponibles
    
    def __init__(self, output_dir: str = "tess_toi"):
        self.output_dir = Path(__file__).parent / output_dir
        self.output_dir.mkdir(exist_ok=True)
    
    def download_all_tois(self, format: str = 'csv') -> pd.DataFrame:
        """
        Descarga TODOS los TOIs desde NASA Exoplanet Archive
        
        Args:
            format: Formato de salida ('csv', 'json', 'votable')
        
        Returns:
            DataFrame con todos los TOIs
        """
        print("📡 Descargando datos de TOI desde NASA Exoplanet Archive...")
        
        # Query TAP para obtener todos los TOIs
        query = "SELECT * FROM toi"
        
        params = {
            'query': query,
            'format': format
        }
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=120)
            response.raise_for_status()
            
            # Guardar respuesta
            output_path = self.output_dir / f"toi_all.{format}"
            with open(output_path, 'w') as f:
                f.write(response.text)
            
            # Cargar como DataFrame
            if format == 'csv':
                from io import StringIO
                df = pd.read_csv(StringIO(response.text))
            elif format == 'json':
                from io import StringIO
                df = pd.read_json(StringIO(response.text))
            else:
                raise ValueError(f"Formato {format} no soportado para DataFrame")
            
            print(f"✅ Descargados {len(df)} TOIs")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error descargando TOIs: {e}")
            return pd.DataFrame()
    
    def download_confirmed_planets(self) -> pd.DataFrame:
        """Descarga solo planetas confirmados (tfopwg_disp = 'CP')"""
        print("\n🌟 Descargando TOIs confirmados...")
        
        query = "SELECT * FROM toi WHERE tfopwg_disp = 'CP'"
        
        params = {'query': query, 'format': 'csv'}
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=60)
            response.raise_for_status()
            
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
            
            output_path = self.output_dir / "toi_confirmed.csv"
            df.to_csv(output_path, index=False)
            
            print(f"✅ Planetas confirmados: {len(df)}")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return pd.DataFrame()
    
    def download_candidates(self) -> pd.DataFrame:
        """Descarga solo candidatos (tfopwg_disp = 'PC')"""
        print("\n🔍 Descargando candidatos TOI...")
        
        query = "SELECT * FROM toi WHERE tfopwg_disp = 'PC'"
        
        params = {'query': query, 'format': 'csv'}
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=60)
            response.raise_for_status()
            
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
            
            output_path = self.output_dir / "toi_candidates.csv"
            df.to_csv(output_path, index=False)
            
            print(f"✅ Candidatos: {len(df)}")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return pd.DataFrame()
    
    def get_statistics(self, df: pd.DataFrame):
        """Muestra estadísticas de los TOIs descargados"""
        if df.empty:
            print("⚠️ No hay datos para mostrar estadísticas")
            return
        
        print("\n" + "="*60)
        print("📊 ESTADÍSTICAS DE TOI")
        print("="*60)
        
        print(f"\nTotal de TOIs: {len(df)}")
        
        if 'tfopwg_disp' in df.columns:
            print(f"\n📈 Distribución por disposición:")
            disp_counts = df['tfopwg_disp'].value_counts()
            for disp, count in disp_counts.items():
                pct = 100 * count / len(df)
                disp_name = {
                    'CP': 'Confirmed Planet',
                    'PC': 'Planet Candidate',
                    'FP': 'False Positive',
                    'APC': 'Ambiguous Planet Candidate'
                }.get(disp, disp)
                print(f"  - {disp_name} ({disp}): {count} ({pct:.1f}%)")
        
        # Estadísticas de parámetros
        if 'pl_rade' in df.columns:
            valid_radii = df['pl_rade'].dropna()
            if len(valid_radii) > 0:
                print(f"\n🪐 Radio planetario:")
                print(f"  - Mínimo: {valid_radii.min():.2f} R⊕")
                print(f"  - Máximo: {valid_radii.max():.2f} R⊕")
                print(f"  - Mediana: {valid_radii.median():.2f} R⊕")
        
        if 'pl_orbper' in df.columns:
            valid_periods = df['pl_orbper'].dropna()
            if len(valid_periods) > 0:
                print(f"\n🔄 Periodo orbital:")
                print(f"  - Mínimo: {valid_periods.min():.2f} días")
                print(f"  - Máximo: {valid_periods.max():.2f} días")
                print(f"  - Mediana: {valid_periods.median():.2f} días")
        
        if 'st_tmag' in df.columns:
            valid_tmag = df['st_tmag'].dropna()
            if len(valid_tmag) > 0:
                print(f"\n⭐ TESS Magnitude (brillo):")
                print(f"  - Más brillante: {valid_tmag.min():.2f}")
                print(f"  - Más débil: {valid_tmag.max():.2f}")
                print(f"  - Mediana: {valid_tmag.median():.2f}")


def main():
    print("="*60)
    print("🛰️  DESCARGA DE DATOS TOI (TESS)")
    print("="*60)
    
    downloader = TOIDownloader()
    
    # 1. Descargar todos los TOIs
    df_all = downloader.download_all_tois()
    
    if not df_all.empty:
        # 2. Descargar confirmados
        df_confirmed = downloader.download_confirmed_planets()
        
        # 3. Descargar candidatos
        df_candidates = downloader.download_candidates()
        
        # 4. Mostrar estadísticas
        downloader.get_statistics(df_all)
        
        print("\n" + "="*60)
        print("✅ DESCARGA COMPLETADA")
        print("="*60)
        print(f"\nArchivos guardados en: {downloader.output_dir}/")
        print("  - toi_all.csv (todos)")
        print("  - toi_confirmed.csv (confirmados)")
        print("  - toi_candidates.csv (candidatos)")
    else:
        print("\n❌ No se pudieron descargar los datos")


if __name__ == "__main__":
    main()
