#!/usr/bin/env python3
"""
Script para descargar light curves reales de Kepler usando Lightkurve.
Descarga curvas de luz para KOIs conocidos del dataset procesado.
"""

import lightkurve as lk
import pandas as pd
import numpy as np
from pathlib import Path
import argparse
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_kepler_lightcurves(
    koi_file='data/nasa_kepler/kepler_kois_processed.csv',
    output_dir='data/kepler_lightcurves',
    max_downloads=100,
    sectors=None,
    quality_bitmask='default'
):
    """
    Descarga light curves reales de Kepler para KOIs.
    
    Args:
        koi_file: Archivo CSV con KOIs procesados
        output_dir: Directorio de salida para las curvas
        max_downloads: Número máximo de curvas a descargar
        sectors: Lista de sectores específicos (None = todos)
        quality_bitmask: Máscara de calidad para filtrar datos
    
    Returns:
        dict: Estadísticas de descarga
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Cargar KOIs
    logger.info(f"Cargando KOIs desde {koi_file}")
    df = pd.read_csv(koi_file)
    
    # Filtrar por etiqueta para tener balance
    confirmed = df[df['label'] == 'confirmed'].head(max_downloads // 3)
    candidates = df[df['label'] == 'candidate'].head(max_downloads // 3)
    false_pos = df[df['label'] == 'false_positive'].head(max_downloads // 3)
    
    targets = pd.concat([confirmed, candidates, false_pos])
    logger.info(f"Descargando {len(targets)} light curves:")
    logger.info(f"  - Confirmed: {len(confirmed)}")
    logger.info(f"  - Candidates: {len(candidates)}")
    logger.info(f"  - False Positives: {len(false_pos)}")
    
    stats = {
        'total': 0,
        'success': 0,
        'failed': 0,
        'no_data': 0,
        'by_label': {'confirmed': 0, 'candidate': 0, 'false_positive': 0}
    }
    
    for idx, row in tqdm(targets.iterrows(), total=len(targets), desc="Descargando"):
        kepoi_name = row['kepoi_name']
        kepid = row['kepid']
        label = row['label']
        label_name = label  # Use label directly
        
        try:
            # Buscar light curves disponibles usando KIC ID
            kic_name = f"KIC {int(kepid)}"
            search_result = lk.search_lightcurve(
                kic_name,
                mission='Kepler',
                author='Kepler'
            )
            
            if len(search_result) == 0:
                logger.warning(f"No se encontraron datos para {kepoi_name}")
                stats['no_data'] += 1
                continue
            
            # Descargar la primera curva disponible
            lc_collection = search_result.download_all(quality_bitmask=quality_bitmask)
            
            if lc_collection is None or len(lc_collection) == 0:
                logger.warning(f"No se pudo descargar {kepoi_name}")
                stats['no_data'] += 1
                continue
            
            # Stitch (unir) todos los quarters
            lc = lc_collection.stitch()
            
            # Guardar como CSV
            output_file = output_path / f"{kepoi_name.replace(' ', '_')}_{label_name}.csv"
            
            # Extraer datos
            time = lc.time.value
            flux = lc.flux.value
            flux_err = lc.flux_err.value if hasattr(lc, 'flux_err') else np.zeros_like(flux)
            
            # Crear DataFrame
            df_lc = pd.DataFrame({
                'time': time,
                'flux': flux,
                'flux_err': flux_err
            })
            
            # Eliminar NaN
            df_lc = df_lc.dropna()
            
            if len(df_lc) < 100:
                logger.warning(f"Muy pocos puntos para {kepoi_name}: {len(df_lc)}")
                stats['failed'] += 1
                continue
            
            df_lc.to_csv(output_file, index=False)
            
            stats['success'] += 1
            stats['by_label'][label] += 1
            stats['total'] += 1
            
            logger.info(f"✓ {kepoi_name} ({label_name}): {len(df_lc)} puntos → {output_file.name}")
            
        except Exception as e:
            logger.error(f"Error descargando {kepoi_name}: {e}")
            stats['failed'] += 1
            stats['total'] += 1
    
    # Resumen
    logger.info("\n" + "="*50)
    logger.info("RESUMEN DE DESCARGA")
    logger.info("="*50)
    logger.info(f"Total intentados: {stats['total']}")
    logger.info(f"Exitosos: {stats['success']}")
    logger.info(f"Fallidos: {stats['failed']}")
    logger.info(f"Sin datos: {stats['no_data']}")
    logger.info(f"\nPor etiqueta:")
    logger.info(f"  Confirmed: {stats['by_label']['confirmed']}")
    logger.info(f"  Candidates: {stats['by_label']['candidate']}")
    logger.info(f"  False Positives: {stats['by_label']['false_positive']}")
    logger.info("="*50)
    
    return stats

def main():
    parser = argparse.ArgumentParser(
        description='Descargar light curves reales de Kepler'
    )
    parser.add_argument(
        '--koi-file',
        default='data/nasa_kepler/kepler_kois_processed.csv',
        help='Archivo CSV con KOIs'
    )
    parser.add_argument(
        '--output-dir',
        default='data/kepler_lightcurves',
        help='Directorio de salida'
    )
    parser.add_argument(
        '--max-downloads',
        type=int,
        default=100,
        help='Número máximo de curvas a descargar'
    )
    
    args = parser.parse_args()
    
    stats = download_kepler_lightcurves(
        koi_file=args.koi_file,
        output_dir=args.output_dir,
        max_downloads=args.max_downloads
    )
    
    return stats

if __name__ == '__main__':
    main()
