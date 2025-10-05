"""
Utilidades de preprocesamiento avanzado usando Lightkurve.
Incluye BLS para detección de tránsitos y métodos profesionales de limpieza.
"""

import numpy as np
import lightkurve as lk
from astropy import units as u
from typing import Tuple, List, Optional, Dict
import logging

logger = logging.getLogger(__name__)

def create_lightkurve_object(time: np.ndarray, flux: np.ndarray) -> lk.LightCurve:
    """
    Crea un objeto LightCurve de Lightkurve desde arrays numpy.
    
    Args:
        time: Array de tiempos (días)
        flux: Array de flujos (normalizados)
    
    Returns:
        LightCurve object
    """
    return lk.LightCurve(time=time, flux=flux)

def advanced_preprocess(
    time: np.ndarray,
    flux: np.ndarray,
    window_length: int = 101,
    sigma_clip: float = 5.0,
    return_trend: bool = False
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Preprocesamiento avanzado usando Lightkurve.
    
    Aplica:
    - Flatten (detrending con Savitzky-Golay)
    - Remove outliers (sigma clipping)
    - Normalización
    
    Args:
        time: Array de tiempos
        flux: Array de flujos
        window_length: Ventana para flatten (debe ser impar)
        sigma_clip: Sigma para outlier removal
        return_trend: Si True, retorna también la tendencia removida
    
    Returns:
        (time_clean, flux_clean, [trend])
    """
    try:
        # Crear LightCurve object
        lc = lk.LightCurve(time=time, flux=flux)
        
        # Remove NaN
        lc = lc.remove_nans()
        
        # Remove outliers
        lc_clean = lc.remove_outliers(sigma=sigma_clip)
        
        # Flatten (detrend)
        if window_length % 2 == 0:
            window_length += 1  # Debe ser impar
        
        lc_flat, trend = lc_clean.flatten(
            window_length=window_length,
            return_trend=True
        )
        
        # Normalizar
        lc_norm = lc_flat.normalize()
        
        if return_trend:
            return lc_norm.time.value, lc_norm.flux.value, trend.flux.value
        else:
            return lc_norm.time.value, lc_norm.flux.value, None
            
    except Exception as e:
        logger.error(f"Error en advanced_preprocess: {e}")
        # Fallback a preprocesamiento básico
        valid_mask = np.isfinite(time) & np.isfinite(flux)
        return time[valid_mask], flux[valid_mask], None

def detect_transits_bls(
    time: np.ndarray,
    flux: np.ndarray,
    period_min: float = 0.5,
    period_max: float = 20.0,
    duration_min: float = 0.05,
    duration_max: float = 0.3,
    objective: str = 'snr'
) -> Dict:
    """
    Detecta tránsitos usando Box Least Squares (BLS) de astropy.
    
    Args:
        time: Array de tiempos (días)
        flux: Array de flujos (normalizados)
        period_min: Periodo mínimo a buscar (días)
        period_max: Periodo máximo a buscar (días)
        duration_min: Duración mínima de tránsito (días)
        duration_max: Duración máxima de tránsito (días)
        objective: Métrica a optimizar ('snr' o 'likelihood')
    
    Returns:
        dict con resultados BLS:
            - period: Periodo detectado (días)
            - t0: Tiempo del primer tránsito
            - duration: Duración del tránsito (días)
            - depth: Profundidad del tránsito
            - snr: Signal-to-Noise Ratio
            - transit_times: Lista de tiempos de tránsitos predichos
    """
    try:
        from astropy.timeseries import BoxLeastSquares
        
        # Crear modelo BLS directamente con astropy (más bajo nivel, más control)
        bls = BoxLeastSquares(time * u.day, flux)
        
        # Buscar periodos con unidades explícitas
        periods = np.linspace(period_min, period_max, 3000) * u.day
        durations = np.linspace(duration_min, duration_max, 10) * u.day
        
        # Ejecutar BLS
        results_bls = bls.power(periods, durations, objective=objective)
        
        # Extraer mejor periodo (convertir unidades a valores planos)
        best_idx = np.argmax(results_bls.power)
        period = float(results_bls.period[best_idx].to_value(u.day))
        duration = float(results_bls.duration[best_idx].to_value(u.day))
        t0 = float(results_bls.transit_time[best_idx].to_value(u.day))
        depth = float(results_bls.depth[best_idx]) if hasattr(results_bls.depth[best_idx], 'value') else float(results_bls.depth[best_idx])
        power_values = results_bls.power.value if hasattr(results_bls.power, 'value') else results_bls.power
        power = float(power_values[best_idx])
        
        # Calcular SNR con valores planos
        median_power = float(np.median(power_values))
        snr = power / median_power if median_power > 0 else 0.0
        
        # Predecir ventanas de tránsito
        n_transits = int((time.max() - t0) / period) + 1
        transit_times = [t0 + i * period for i in range(n_transits) if (t0 + i * period) <= time.max() and (t0 + i * period) >= time.min()]
        
        results = {
            'period': period,
            't0': t0,
            'duration': duration,
            'depth': depth,
            'power': power,
            'snr': snr,
            'transit_times': transit_times,
            'periodogram': results_bls
        }
        
        logger.info(f"BLS detectó: Periodo={period:.4f} días, Duración={duration:.4f} días, SNR={snr:.2f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Error en detect_transits_bls: {e}")
        import traceback
        traceback.print_exc()
        return {
            'period': None,
            't0': None,
            'duration': None,
            'depth': None,
            'power': 0.0,
            'snr': 0.0,
            'transit_times': [],
            'periodogram': None
        }

def fold_lightcurve(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pliega (fold) una curva de luz según un periodo.
    
    Args:
        time: Array de tiempos
        flux: Array de flujos
        period: Periodo orbital (días)
        t0: Tiempo de referencia (primer tránsito)
    
    Returns:
        (phase, flux_folded): Fase [-0.5, 0.5] y flujo
    """
    try:
        lc = lk.LightCurve(time=time, flux=flux)
        lc_folded = lc.fold(period=period * u.day, epoch_time=t0)
        
        return lc_folded.phase.value, lc_folded.flux.value
        
    except Exception as e:
        logger.error(f"Error en fold_lightcurve: {e}")
        # Fallback manual
        phase = ((time - t0) % period) / period - 0.5
        return phase, flux

def estimate_transit_depth(time: np.ndarray, flux: np.ndarray, transit_times: List[float], duration: float) -> float:
    """
    Estima la profundidad promedio de los tránsitos.
    
    Args:
        time: Array de tiempos
        flux: Array de flujos
        transit_times: Lista de tiempos de tránsitos
        duration: Duración del tránsito (días)
    
    Returns:
        Profundidad promedio (en fracción)
    """
    depths = []
    
    for t_transit in transit_times:
        # Ventana del tránsito
        mask = (time >= t_transit - duration/2) & (time <= t_transit + duration/2)
        
        if np.sum(mask) < 3:
            continue
        
        # Baseline (fuera del tránsito)
        baseline_mask = (time >= t_transit - 2*duration) & (time <= t_transit - duration/2) | \
                        (time >= t_transit + duration/2) & (time <= t_transit + 2*duration)
        
        if np.sum(baseline_mask) < 5:
            continue
        
        baseline = np.median(flux[baseline_mask])
        in_transit = np.median(flux[mask])
        
        depth = baseline - in_transit
        if depth > 0:
            depths.append(depth)
    
    return np.median(depths) if depths else 0.0


def download_kepler_lightcurve(
    target_name: str,
    mission: str = 'Kepler',
    download_all: bool = True,
    max_downloads: int = 20
) -> Optional[lk.LightCurveCollection]:
    """
    Descarga curvas de luz de MAST para un objetivo específico
    
    Args:
        target_name: Nombre del objetivo (ej: 'Kepler-8b', 'K00072.01', 'KIC 6922244')
        mission: Misión ('Kepler', 'K2', 'TESS')
        download_all: Si True, descarga todas las observaciones; si False, solo la primera
        max_downloads: Límite máximo de archivos a descargar (previene descargas masivas)
    
    Returns:
        LightCurveCollection con las observaciones descargadas
    
    Ejemplo:
        >>> lc_collection = download_kepler_lightcurve('Kepler-8b', mission='Kepler')
        >>> if lc_collection:
        ...     print(f"Descargadas {len(lc_collection)} observaciones")
    """
    try:
        import lightkurve as lk
        
        logger.info(f"Buscando datos de {target_name} en misión {mission}...")
        
        # Buscar curvas de luz disponibles
        search_result = lk.search_lightcurve(target_name, mission=mission)
        
        if len(search_result) == 0:
            logger.warning(f"No se encontraron datos para {target_name}")
            return None
        
        logger.info(f"Encontradas {len(search_result)} observaciones")
        
        # Limitar descargas para prevenir operaciones masivas
        if len(search_result) > max_downloads:
            logger.warning(f"Limitando descarga a {max_downloads} de {len(search_result)} observaciones")
            search_result = search_result[:max_downloads]
        
        # Descargar
        if download_all and len(search_result) > 1:
            downloaded = search_result.download_all()
        else:
            downloaded = search_result[0].download()
        
        # Convertir a LightCurveCollection si es necesario
        if isinstance(downloaded, lk.LightCurve):
            lc_collection = lk.LightCurveCollection([downloaded])
        elif isinstance(downloaded, lk.LightCurveCollection):
            lc_collection = downloaded
        else:
            logger.error(f"Tipo inesperado retornado: {type(downloaded)}")
            return None
        
        logger.info(f"Descargadas {len(lc_collection)} curvas de luz")
        return lc_collection
        
    except ImportError:
        logger.error("Lightkurve no instalado. Ejecuta: pip install lightkurve")
        return None
    except Exception as e:
        logger.error(f"Error descargando curva de luz: {e}")
        return None


def process_lightcurve_collection(
    lc_collection: lk.LightCurveCollection,
    flatten_window: int = 101,
    sigma_clip: float = 5.0
) -> Optional[lk.LightCurve]:
    """
    Procesa una colección de curvas de luz usando el pipeline completo de Lightkurve
    
    Pipeline: stitch (combinar) → flatten (detrend) → remove_outliers
    
    Args:
        lc_collection: Colección de curvas de luz (ej: de diferentes trimestres de Kepler)
        flatten_window: Ventana para flatten (debe ser impar)
        sigma_clip: Sigma para outlier removal
    
    Returns:
        LightCurve procesada y combinada
    
    Ejemplo:
        >>> lc_collection = download_kepler_lightcurve('Kepler-10b')
        >>> lc_processed = process_lightcurve_collection(lc_collection)
        >>> time, flux = lc_processed.time.value, lc_processed.flux.value
    """
    try:
        import lightkurve as lk
        
        # Validar tipo de entrada
        if not isinstance(lc_collection, lk.LightCurveCollection):
            logger.error(f"Se esperaba LightCurveCollection, recibido: {type(lc_collection)}")
            return None
        
        if len(lc_collection) == 0:
            logger.error("Colección vacía")
            return None
        
        # 1. Stitch: Combinar todas las curvas de luz (solo si hay más de una)
        if len(lc_collection) > 1:
            logger.info(f"Combinando {len(lc_collection)} curvas de luz (stitch)...")
            lc_stitched = lc_collection.stitch()
        else:
            logger.info("Una sola curva de luz, saltando stitch...")
            lc_stitched = lc_collection[0]
        
        # 2. Flatten: Remover tendencias de baja frecuencia
        logger.info(f"Removiendo tendencias (flatten, window={flatten_window})...")
        if flatten_window % 2 == 0:
            flatten_window += 1
        
        # Verificar que hay suficientes puntos para flatten
        if len(lc_stitched.time) < flatten_window:
            logger.warning(f"Muy pocos puntos ({len(lc_stitched.time)}) para window={flatten_window}, ajustando...")
            flatten_window = max(3, len(lc_stitched.time) // 2)
            if flatten_window % 2 == 0:
                flatten_window += 1
        
        lc_flat = lc_stitched.flatten(window_length=flatten_window)
        
        # 3. Remove outliers: Eliminar valores atípicos
        logger.info(f"Removiendo outliers (sigma={sigma_clip})...")
        lc_clean = lc_flat.remove_outliers(sigma=sigma_clip)
        
        logger.info(f"Curva de luz procesada: {len(lc_clean.time)} puntos")
        return lc_clean
        
    except ImportError:
        logger.error("Lightkurve no instalado")
        return None
    except Exception as e:
        logger.error(f"Error procesando colección de curvas de luz: {e}")
        import traceback
        traceback.print_exc()
        return None


def apply_advanced_correctors(
    lc: lk.LightCurve,
    corrector_type: str = 'sff'
) -> Optional[lk.LightCurve]:
    """
    Aplica correctores avanzados de Lightkurve para remover artefactos instrumentales
    
    Args:
        lc: Curva de luz o TargetPixelFile
        corrector_type: Tipo de corrector ('sff', 'pld', 'cbv')
            - 'sff': Self-Flat-Fielding (rápido, bueno para datos Kepler)
            - 'pld': Pixel Level Decorrelation (más sofisticado, para K2/TESS)
            - 'cbv': Cotrending Basis Vectors (usa vectores de misión)
    
    Returns:
        Curva de luz corregida
    
    Nota: Requiere TargetPixelFile para SFF y PLD. Para CBV, Lightkurve
          descarga los vectores automáticamente si están disponibles.
    """
    try:
        if corrector_type == 'sff':
            from lightkurve.correctors import SFFCorrector
            logger.info("Aplicando SFF corrector...")
            corrector = SFFCorrector(lc)
            lc_corrected = corrector.correct()
            
        elif corrector_type == 'pld':
            from lightkurve.correctors import PLDCorrector
            logger.info("Aplicando PLD corrector...")
            corrector = PLDCorrector(lc)
            lc_corrected = corrector.correct()
            
        elif corrector_type == 'cbv':
            from lightkurve.correctors import CBVCorrector
            logger.info("Aplicando CBV corrector...")
            corrector = CBVCorrector(lc)
            lc_corrected = corrector.correct()
            
        else:
            logger.warning(f"Corrector desconocido: {corrector_type}")
            return lc
        
        logger.info("Corrección aplicada exitosamente")
        return lc_corrected
        
    except Exception as e:
        logger.error(f"Error aplicando corrector {corrector_type}: {e}")
        logger.info("Retornando curva de luz sin corrección")
        return lc


def fold_and_bin_for_cnn(
    time: np.ndarray,
    flux: np.ndarray,
    period: float,
    t0: float,
    n_bins: int = 201
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Pliega y binnea una curva de luz para entrada a CNN
    
    Pipeline para Deep Learning:
    1. Phase-folding con período conocido
    2. Binning a tamaño fijo (ej: 201 puntos)
    3. Normalización de profundidad (0 a 1)
    
    Args:
        time: Array de tiempos
        flux: Array de flujos
        period: Período orbital (días)
        t0: Tiempo de referencia
        n_bins: Número de bins (tamaño fijo de salida)
    
    Returns:
        (phase_binned, flux_binned): Arrays de tamaño fijo listos para CNN
    
    Ejemplo:
        >>> # Para un dataset de series temporales
        >>> phase, flux_cnn = fold_and_bin_for_cnn(time, flux, period=3.5, t0=0, n_bins=201)
        >>> # flux_cnn tiene exactamente 201 valores, listo para input CNN
    """
    try:
        # 1. Phase-folding
        lc = lk.LightCurve(time=time, flux=flux)
        lc_folded = lc.fold(period=period * u.day, epoch_time=t0)
        
        # 2. Binning a tamaño fijo
        lc_binned = lc_folded.bin(bins=n_bins)
        
        # 3. Normalizar profundidad (escalar a [0, 1])
        phase_binned = lc_binned.phase.value
        flux_binned = lc_binned.flux.value
        
        # Normalización: baseline=1, tránsito=0
        flux_min = np.min(flux_binned)
        flux_max = np.max(flux_binned)
        if flux_max - flux_min > 0:
            flux_normalized = (flux_binned - flux_min) / (flux_max - flux_min)
        else:
            flux_normalized = flux_binned
        
        logger.info(f"Curva de luz plegada y binneada: {len(phase_binned)} puntos")
        return phase_binned, flux_normalized
        
    except Exception as e:
        logger.error(f"Error en fold_and_bin_for_cnn: {e}")
        # Fallback simple
        phase = ((time - t0) % period) / period
        sort_idx = np.argsort(phase)
        phase_sorted = phase[sort_idx]
        flux_sorted = flux[sort_idx]
        
        # Binning manual
        bin_edges = np.linspace(0, 1, n_bins + 1)
        flux_binned = np.zeros(n_bins)
        phase_binned = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        for i in range(n_bins):
            mask = (phase_sorted >= bin_edges[i]) & (phase_sorted < bin_edges[i+1])
            if np.sum(mask) > 0:
                flux_binned[i] = np.median(flux_sorted[mask])
            else:
                flux_binned[i] = 1.0  # Baseline
        
        return phase_binned, flux_binned


def complete_pipeline_from_target(
    target_name: str,
    mission: str = 'Kepler',
    apply_bls: bool = True,
    n_bins_cnn: int = 201,
    max_downloads: int = 10
) -> Dict:
    """
    Pipeline completo: descarga → procesa → detecta tránsitos → prepara para CNN
    
    Este es el flujo de trabajo end-to-end documentado en la guía.
    
    Args:
        target_name: Nombre del objetivo (ej: 'K00072.01', 'Kepler-10b')
        mission: Misión ('Kepler', 'K2', 'TESS')
        apply_bls: Si True, ejecuta detección de tránsitos con BLS
        n_bins_cnn: Número de bins para salida CNN
    
    Returns:
        dict con:
            - lc_processed: Curva de luz procesada
            - time: Array de tiempos
            - flux: Array de flujos procesados
            - bls_results: Resultados de detección BLS (si apply_bls=True)
            - phase_binned: Fase binneada para CNN (si apply_bls=True)
            - flux_cnn: Flujo binneado para CNN (si apply_bls=True)
    
    Ejemplo:
        >>> results = complete_pipeline_from_target('Kepler-10b')
        >>> if results['bls_results']['period']:
        ...     print(f"Período detectado: {results['bls_results']['period']:.3f} días")
        ...     # Usar results['flux_cnn'] como input para modelo CNN
    """
    results = {
        'lc_processed': None,
        'time': None,
        'flux': None,
        'bls_results': None,
        'phase_binned': None,
        'flux_cnn': None
    }
    
    try:
        # 1. Descargar datos de MAST (con límite para prevenir descargas masivas)
        logger.info(f"Iniciando pipeline completo para {target_name}...")
        lc_collection = download_kepler_lightcurve(
            target_name, 
            mission=mission, 
            max_downloads=max_downloads
        )
        
        if lc_collection is None or len(lc_collection) == 0:
            logger.error("No se pudieron descargar datos")
            return results
        
        # 2. Procesar colección
        lc_processed = process_lightcurve_collection(lc_collection)
        
        if lc_processed is None:
            logger.error("Error en procesamiento")
            return results
        
        results['lc_processed'] = lc_processed
        results['time'] = lc_processed.time.value
        results['flux'] = lc_processed.flux.value
        
        # 3. Detección de tránsitos con BLS
        if apply_bls:
            bls_results = detect_transits_bls(
                results['time'],
                results['flux']
            )
            results['bls_results'] = bls_results
            
            # 4. Si se detectó período, preparar datos para CNN
            if bls_results['period'] is not None:
                phase_binned, flux_cnn = fold_and_bin_for_cnn(
                    results['time'],
                    results['flux'],
                    period=bls_results['period'],
                    t0=bls_results['t0'],
                    n_bins=n_bins_cnn
                )
                results['phase_binned'] = phase_binned
                results['flux_cnn'] = flux_cnn
        
        logger.info("Pipeline completo ejecutado exitosamente")
        return results
        
    except Exception as e:
        logger.error(f"Error en pipeline completo: {e}")
        import traceback
        traceback.print_exc()
        return results
