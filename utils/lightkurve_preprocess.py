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
