#!/usr/bin/env python3
"""
Script para descargar datos de K2 Planets and Candidates
desde NASA Exoplanet Archive usando TAP

K2: Misión extendida de Kepler (2014-2018)
Incluye planetas confirmados y candidatos de 19 campañas (C0-C19)
"""

import requests
import pandas as pd
import os
from pathlib import Path


class K2Downloader:
    """Cliente para descargar datos de K2 Planets and Candidates"""
    
    TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    
    # Se descargarán todas las columnas disponibles
    
    def __init__(self, output_dir: str = "k2_data"):
        self.output_dir = Path(__file__).parent / output_dir
        self.output_dir.mkdir(exist_ok=True)
    
    def download_all_k2(self, format: str = 'csv') -> pd.DataFrame:
        """
        Descarga TODOS los planetas y candidatos de K2
        
        Args:
            format: Formato de salida ('csv', 'json')
        
        Returns:
            DataFrame con todos los datos de K2
        """
        print("📡 Descargando datos de K2 desde NASA Exoplanet Archive...")
        
        # Query TAP para obtener todos los K2
        query = "SELECT * FROM k2pandc"
        
        params = {
            'query': query,
            'format': format
        }
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=120)
            response.raise_for_status()
            
            # Guardar respuesta
            output_path = self.output_dir / f"k2_all.{format}"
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
                raise ValueError(f"Formato {format} no soportado")
            
            print(f"✅ Descargados {len(df)} objetos K2")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error descargando K2: {e}")
            return pd.DataFrame()
    
    def download_confirmed_planets(self) -> pd.DataFrame:
        """Descarga solo planetas confirmados (con pl_letter no nulo)"""
        print("\n🌟 Descargando planetas K2 confirmados...")
        
        query = "SELECT * FROM k2pandc WHERE pl_letter IS NOT NULL"
        
        params = {'query': query, 'format': 'csv'}
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=60)
            response.raise_for_status()
            
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
            
            output_path = self.output_dir / "k2_confirmed.csv"
            df.to_csv(output_path, index=False)
            
            print(f"✅ Planetas confirmados: {len(df)}")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return pd.DataFrame()
    
    def download_candidates(self) -> pd.DataFrame:
        """Descarga solo candidatos (con pl_letter nulo)"""
        print("\n🔍 Descargando candidatos K2...")
        
        query = "SELECT * FROM k2pandc WHERE pl_letter IS NULL"
        
        params = {'query': query, 'format': 'csv'}
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=60)
            response.raise_for_status()
            
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
            
            output_path = self.output_dir / "k2_candidates.csv"
            df.to_csv(output_path, index=False)
            
            print(f"✅ Candidatos: {len(df)}")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return pd.DataFrame()
    
    def download_by_campaign(self, campaign_number: int) -> pd.DataFrame:
        """
        Descarga datos de una campaña específica de K2
        
        Args:
            campaign_number: Número de campaña (0-19)
        """
        print(f"\n📅 Descargando datos de K2 Campaña {campaign_number}...")
        
        query = f"SELECT * FROM k2pandc WHERE k2_campaigns_num = {campaign_number}"
        
        params = {'query': query, 'format': 'csv'}
        
        try:
            response = requests.get(self.TAP_URL, params=params, timeout=60)
            response.raise_for_status()
            
            from io import StringIO
            df = pd.read_csv(StringIO(response.text))
            
            output_path = self.output_dir / f"k2_campaign_{campaign_number:02d}.csv"
            df.to_csv(output_path, index=False)
            
            print(f"✅ Campaña {campaign_number}: {len(df)} objetos")
            print(f"💾 Guardado en: {output_path}")
            
            return df
            
        except Exception as e:
            print(f"❌ Error: {e}")
            return pd.DataFrame()
    
    def get_statistics(self, df: pd.DataFrame):
        """Muestra estadísticas de los datos de K2"""
        if df.empty:
            print("⚠️ No hay datos para mostrar estadísticas")
            return
        
        print("\n" + "="*60)
        print("📊 ESTADÍSTICAS DE K2")
        print("="*60)
        
        print(f"\nTotal de objetos K2: {len(df)}")
        
        # Confirmados vs Candidatos
        if 'pl_letter' in df.columns:
            confirmed = df['pl_letter'].notna().sum()
            candidates = df['pl_letter'].isna().sum()
            print(f"\n📈 Estado:")
            print(f"  - Confirmados: {confirmed} ({100*confirmed/len(df):.1f}%)")
            print(f"  - Candidatos: {candidates} ({100*candidates/len(df):.1f}%)")
        
        # Distribución por campaña
        if 'k2_campaign' in df.columns:
            print(f"\n📅 Distribución por campaña:")
            campaign_counts = df['k2_campaign'].value_counts().sort_index()
            for campaign, count in campaign_counts.head(10).items():
                print(f"  - C{int(campaign):02d}: {count} objetos")
            if len(campaign_counts) > 10:
                print(f"  - ... ({len(campaign_counts)-10} campañas más)")
        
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


def main():
    print("="*60)
    print("🛰️  DESCARGA DE DATOS K2")
    print("="*60)
    
    downloader = K2Downloader()
    
    # 1. Descargar todos los datos de K2
    df_all = downloader.download_all_k2()
    
    if not df_all.empty:
        # 2. Descargar confirmados
        df_confirmed = downloader.download_confirmed_planets()
        
        # 3. Descargar candidatos
        df_candidates = downloader.download_candidates()
        
        # 4. Ejemplo: Descargar una campaña específica (Campaña 5)
        df_c5 = downloader.download_by_campaign(5)
        
        # 5. Mostrar estadísticas
        downloader.get_statistics(df_all)
        
        print("\n" + "="*60)
        print("✅ DESCARGA COMPLETADA")
        print("="*60)
        print(f"\nArchivos guardados en: {downloader.output_dir}/")
        print("  - k2_all.csv (todos)")
        print("  - k2_confirmed.csv (confirmados)")
        print("  - k2_candidates.csv (candidatos)")
        print("  - k2_campaign_05.csv (ejemplo de campaña)")
    else:
        print("\n❌ No se pudieron descargar los datos")


if __name__ == "__main__":
    main()
