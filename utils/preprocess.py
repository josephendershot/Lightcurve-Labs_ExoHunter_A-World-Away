"""
Utilidades de preprocesamiento para curvas de luz de exoplanetas.

Este módulo contiene funciones reutilizables para cargar, normalizar, detrending
y analizar curvas de luz astronómicas.

Funciones principales:
- load_csv: Cargar curvas desde archivos CSV
- normalize_flux: Normalización de flujo fotométrico  
- detrend_flux: Eliminación de tendencias instrumentales
- resample_to_length: Resampling a longitud fija
- estimate_period_autocorrelation: Estimación de periodos orbitales
"""

import numpy as np
import pandas as pd
from scipy import signal
from scipy.interpolate import interp1d
from scipy.ndimage import median_filter
import warnings

def load_csv(path):
    """
    Carga una curva de luz desde archivo CSV.
    
    Formato esperado: columnas 'time' y 'flux'
    
    Args:
        path (str): Ruta al archivo CSV
        
    Returns:
        time (np.array): Vector de tiempos
        flux (np.array): Vector de flujos
        
    Raises:
        ValueError: Si el archivo no tiene las columnas requeridas
        
    Ejemplo:
        >>> time, flux = load_csv('data/ejemplo.csv')
        >>> print(f"Curva cargada: {len(time)} puntos")
    """
    try:
        df = pd.read_csv(path)
        
        # Verificar columnas requeridas
        required_cols = ['time', 'flux']
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            raise ValueError(f"Columnas faltantes: {missing_cols}. Se requieren: {required_cols}")
        
        # Eliminar valores NaN
        df = df.dropna(subset=['time', 'flux'])
        
        if len(df) == 0:
            raise ValueError("No hay datos válidos después de eliminar NaN")
        
        # Ordenar por tiempo
        df = df.sort_values('time')
        
        return df['time'].values, df['flux'].values
        
    except Exception as e:
        raise ValueError(f"Error al cargar {path}: {str(e)}")

def normalize_flux(flux, method='median'):
    """
    Normaliza el flujo fotométrico.
    
    Args:
        flux (np.array): Vector de flujos
        method (str): Método de normalización ('median', 'mean', 'robust')
        
    Returns:
        flux_normalized (np.array): Flujo normalizado
        
    Ejemplo:
        >>> flux_norm = normalize_flux(flux, method='median')
        >>> print(f"Flujo normalizado: media={np.mean(flux_norm):.3f}")
    """
    flux = np.array(flux, dtype=float)
    
    # Eliminar outliers extremos antes de normalizar
    q1, q3 = np.percentile(flux, [25, 75])
    iqr = q3 - q1
    lower_bound = q1 - 3 * iqr
    upper_bound = q3 + 3 * iqr
    
    # Crear máscara para valores válidos
    valid_mask = (flux >= lower_bound) & (flux <= upper_bound)
    
    if np.sum(valid_mask) < len(flux) * 0.5:
        warnings.warn("Más del 50% de los datos son outliers. Usando normalización robusta.")
        method = 'robust'
    
    # Aplicar normalización según método
    if method == 'median':
        norm_factor = np.median(flux[valid_mask])
    elif method == 'mean':
        norm_factor = np.mean(flux[valid_mask])
    elif method == 'robust':
        # Usar normalización robusta basada en percentiles (evita outliers extremos)
        # Usa el rango intercuartil en lugar de solo la mediana para mayor robustez
        q1, q2, q3 = np.percentile(flux[valid_mask], [25, 50, 75])
        iqr = q3 - q1
        # Normalizar usando mediana con corrección por IQR (más robusto que mediana sola)
        norm_factor = q2 + 0.5 * iqr if iqr > 0 else q2
    else:
        raise ValueError(f"Método desconocido: {method}. Opciones: 'median', 'mean', 'robust'")
    
    if norm_factor == 0:
        warnings.warn("Factor de normalización es cero. Usando 1.0")
        norm_factor = 1.0
    
    return flux / norm_factor

def detrend_flux(time, flux, method='rolling_median', window_fraction=0.1):
    """
    Elimina tendencias instrumentales de la curva de luz.
    
    Args:
        time (np.array): Vector de tiempos
        flux (np.array): Vector de flujos
        method (str): Método de detrending ('rolling_median', 'polynomial', 'savgol')
        window_fraction (float): Fracción de la longitud total para la ventana
        
    Returns:
        flux_detrended (np.array): Flujo sin tendencias
        
    Ejemplo:
        >>> flux_clean = detrend_flux(time, flux, method='rolling_median')
        >>> print(f"Tendencia eliminada. Std antes: {np.std(flux):.4f}, después: {np.std(flux_clean):.4f}")
    """
    time = np.array(time, dtype=float)
    flux = np.array(flux, dtype=float)
    
    if len(time) != len(flux):
        raise ValueError("time y flux deben tener la misma longitud")
    
    if len(flux) < 10:
        warnings.warn("Muy pocos puntos para detrending efectivo")
        return flux
    
    # Calcular tamaño de ventana
    window_size = max(5, int(len(flux) * window_fraction))
    if window_size % 2 == 0:
        window_size += 1  # Asegurar ventana impar
    
    if method == 'rolling_median':
        # Usar filtro de mediana para eliminar tendencias
        trend = median_filter(flux, size=window_size)
        
        # Para los bordes, usar la mediana local
        half_window = window_size // 2
        trend[:half_window] = np.median(flux[:window_size])
        trend[-half_window:] = np.median(flux[-window_size:])
        
        flux_detrended = flux / trend
        
    elif method == 'polynomial':
        # Ajustar polinomio de grado 2
        try:
            coeffs = np.polyfit(time, flux, 2)
            trend = np.polyval(coeffs, time)
            flux_detrended = flux / trend
        except np.linalg.LinAlgError:
            warnings.warn("Error en ajuste polinomial. Usando método rolling_median")
            return detrend_flux(time, flux, method='rolling_median', window_fraction=window_fraction)
            
    elif method == 'savgol':
        # Filtro Savitzky-Golay
        try:
            trend = signal.savgol_filter(flux, window_size, polyorder=2)
            flux_detrended = flux / trend
        except ValueError:
            warnings.warn("Error en filtro Savgol. Usando método rolling_median")
            return detrend_flux(time, flux, method='rolling_median', window_fraction=window_fraction)
    
    else:
        raise ValueError(f"Método desconocido: {method}. Opciones: 'rolling_median', 'polynomial', 'savgol'")
    
    # Verificar que el resultado sea válido
    if np.any(~np.isfinite(flux_detrended)):
        warnings.warn("Valores no finitos después de detrending. Limpiando...")
        flux_detrended = np.nan_to_num(flux_detrended, nan=1.0, posinf=1.0, neginf=1.0)
    
    return flux_detrended

def resample_to_length(time, flux, target_length, method='linear'):
    """
    Resamplea la curva de luz a una longitud fija.
    
    Args:
        time (np.array): Vector de tiempos original
        flux (np.array): Vector de flujos original
        target_length (int): Longitud objetivo
        method (str): Método de interpolación ('linear', 'cubic', 'nearest')
        
    Returns:
        time_resampled (np.array): Tiempos resampled
        flux_resampled (np.array): Flujos resampled
        
    Ejemplo:
        >>> time_new, flux_new = resample_to_length(time, flux, 1000)
        >>> print(f"Resampled de {len(time)} a {len(time_new)} puntos")
    """
    time = np.array(time, dtype=float)
    flux = np.array(flux, dtype=float)
    
    if len(time) != len(flux):
        raise ValueError("time y flux deben tener la misma longitud")
    
    if target_length <= 0:
        raise ValueError("target_length debe ser positivo")
    
    if len(time) < 2:
        raise ValueError("Se necesitan al menos 2 puntos para resamplear")
    
    # Si ya tiene la longitud correcta, no hacer nada
    if len(time) == target_length:
        return time, flux
    
    # Crear grid temporal uniforme
    time_min, time_max = time.min(), time.max()
    time_resampled = np.linspace(time_min, time_max, target_length)
    
    # Interpolar flujo
    try:
        if method in ['linear', 'cubic', 'nearest']:
            interp_func = interp1d(time, flux, kind=method, bounds_error=False, fill_value=(flux[0], flux[-1]))  # type: ignore
            flux_resampled = interp_func(time_resampled)
        else:
            raise ValueError(f"Método de interpolación desconocido: {method}")
            
    except ValueError as e:
        warnings.warn(f"Error en interpolación {method}: {e}. Usando interpolación linear")
        interp_func = interp1d(time, flux, kind='linear', bounds_error=False, fill_value=(flux[0], flux[-1]))  # type: ignore
        flux_resampled = interp_func(time_resampled)
    
    # Verificar resultado
    if np.any(~np.isfinite(flux_resampled)):
        warnings.warn("Valores no finitos después de resampling. Limpiando...")
        flux_median = float(np.nanmedian(flux))
        flux_max = float(np.nanmax(flux))
        flux_min = float(np.nanmin(flux))
        flux_resampled = np.nan_to_num(flux_resampled, nan=flux_median, 
                                     posinf=flux_max, neginf=flux_min)
    
    return time_resampled, flux_resampled

def estimate_period_autocorrelation(time, flux, min_period=0.5, max_period=None):
    """
    Estima el periodo orbital usando autocorrelación.
    
    Args:
        time (np.array): Vector de tiempos
        flux (np.array): Vector de flujos (preferiblemente detrended)
        min_period (float): Periodo mínimo a considerar (días)
        max_period (float): Periodo máximo a considerar (días)
        
    Returns:
        period (float or None): Periodo estimado en días, None si no se detecta
        
    Ejemplo:
        >>> period = estimate_period_autocorrelation(time, flux_detrended)
        >>> if period:
        ...     print(f"Periodo detectado: {period:.2f} días")
        ... else:
        ...     print("No se detectó periodicidad significativa")
    """
    time = np.array(time, dtype=float)
    flux = np.array(flux, dtype=float)
    
    if len(time) < 20:
        warnings.warn("Muy pocos puntos para análisis de autocorrelación")
        return None
    
    # Determinar periodo máximo si no se especifica
    if max_period is None:
        time_span = time.max() - time.min()
        max_period = time_span / 3  # Al menos 3 periodos completos
    
    try:
        # Interpolar a grid regular (necesario para autocorrelación)
        time_span = time.max() - time.min()
        dt_median = np.median(np.diff(time))
        n_points = int(time_span / dt_median)
        n_points = min(n_points, len(time) * 2)  # Limitar tamaño
        
        time_regular = np.linspace(time.min(), time.max(), n_points)
        flux_regular = np.interp(time_regular, time, flux)
        
        # Calcular autocorrelación
        autocorr = signal.correlate(flux_regular, flux_regular, mode='full')
        autocorr = autocorr[autocorr.size // 2:]
        
        # Vector de lags en días
        dt = time_regular[1] - time_regular[0]
        lags = np.arange(len(autocorr)) * dt
        
        # Buscar picos significativos en el rango de periodos válido
        period_mask = (lags >= min_period) & (lags <= max_period)
        if not np.any(period_mask):
            return None
        
        autocorr_search = autocorr[period_mask]
        lags_search = lags[period_mask]
        
        # Encontrar picos locales
        peaks, properties = signal.find_peaks(autocorr_search, height=0, prominence=0.01)
        
        if len(peaks) == 0:
            return None
        
        # Seleccionar el pico más prominente
        prominences = properties['prominences']
        best_peak_idx = peaks[np.argmax(prominences)]
        estimated_period = lags_search[best_peak_idx]
        
        # Validar que el pico sea significativo
        peak_height = autocorr_search[best_peak_idx]
        autocorr_std = np.std(autocorr_search)
        
        if peak_height < 3 * autocorr_std:
            return None  # Pico no es significativo
        
        return estimated_period
        
    except Exception as e:
        warnings.warn(f"Error en estimación de periodo: {e}")
        return None

def extract_features(time, flux):
    """
    Extrae características estadísticas de una curva de luz para modelos ML.
    
    Args:
        time (np.array): Vector de tiempos
        flux (np.array): Vector de flujos
        
    Returns:
        features (dict): Diccionario con características extraídas
        
    Ejemplo:
        >>> features = extract_features(time, flux_detrended)
        >>> print(f"SNR estimado: {features['snr']:.2f}")
    """
    flux = np.array(flux, dtype=float)
    
    features = {}
    
    # Estadísticas básicas
    features['mean'] = np.mean(flux)
    features['std'] = np.std(flux)
    features['min'] = np.min(flux)
    features['max'] = np.max(flux)
    features['range'] = features['max'] - features['min']
    features['median'] = np.median(flux)
    
    # Percentiles
    features['q25'] = np.percentile(flux, 25)
    features['q75'] = np.percentile(flux, 75)
    features['iqr'] = features['q75'] - features['q25']
    
    # Medidas de forma
    features['skewness'] = float(pd.Series(flux).skew())
    features['kurtosis'] = float(pd.Series(flux).kurtosis())
    
    # Estimación de profundidad de tránsito
    depth_estimate = features['median'] - features['min']
    features['depth_estimate'] = depth_estimate
    
    # Estimación de SNR (signal-to-noise ratio)
    if features['std'] > 0:
        features['snr'] = depth_estimate / features['std']
    else:
        features['snr'] = 0
    
    # Periodo estimado
    period = estimate_period_autocorrelation(time, flux)
    features['period_estimate'] = period if period else 0
    
    return features

# Tests básicos en docstrings
def _test_functions():
    """
    Tests básicos para verificar funcionalidad.
    
    Estos tests se pueden ejecutar con: python -m doctest utils/preprocess.py -v
    """
    # Test data sintético
    time = np.linspace(0, 10, 100)
    flux = 1.0 + 0.01 * np.sin(2 * np.pi * time / 3) + 0.005 * np.random.randn(100)
    
    # Test normalización
    flux_norm = normalize_flux(flux)
    assert np.abs(np.median(flux_norm) - 1.0) < 0.1, "Error en normalización"
    
    # Test resampling
    time_new, flux_new = resample_to_length(time, flux, 50)
    assert len(time_new) == 50, "Error en resampling"
    
    # Test extracción de características
    features = extract_features(time, flux_norm)
    assert 'snr' in features, "Error en extracción de características"
    
    print("Todos los tests básicos pasaron ✓")

if __name__ == "__main__":
    _test_functions()
