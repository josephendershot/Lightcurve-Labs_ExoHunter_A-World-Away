"""
Tests unitarios para el módulo de preprocesamiento de ExoHunter.

Este archivo contiene pruebas automatizadas para verificar el correcto
funcionamiento de las utilidades de preprocesamiento de curvas de luz.

Ejecutar tests:
    python -m pytest tests/test_preprocess.py -v
    python -m pytest tests/test_preprocess.py::test_load_csv -v
"""

import pytest
import numpy as np
import pandas as pd
import tempfile
import os
import sys
from pathlib import Path

# Añadir directorio padre al path para importar módulos
sys.path.insert(0, str(Path(__file__).parent.parent))

try:
    from utils.preprocess import (
        load_csv,
        normalize_flux,
        detrend_flux,
        resample_to_length,
        estimate_period_autocorrelation,
        extract_features
    )
except ImportError as e:
    print(f"Error importando módulos: {e}")
    print("Asegúrate de que el directorio 'utils' esté disponible")
    sys.exit(1)

class TestLoadCSV:
    """Tests para la función load_csv."""
    
    def test_load_csv_valid_file(self):
        """Test carga exitosa de archivo CSV válido."""
        # Crear archivo temporal con datos válidos
        test_data = pd.DataFrame({
            'time': [0.0, 1.0, 2.0, 3.0, 4.0],
            'flux': [1.0, 0.99, 1.01, 0.98, 1.02]
        })
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            test_data.to_csv(f.name, index=False)
            temp_path = f.name
        
        try:
            time, flux = load_csv(temp_path)
            
            # Verificar tipos y dimensiones
            assert isinstance(time, np.ndarray)
            assert isinstance(flux, np.ndarray)
            assert len(time) == len(flux) == 5
            
            # Verificar valores
            np.testing.assert_array_almost_equal(time, [0.0, 1.0, 2.0, 3.0, 4.0])
            np.testing.assert_array_almost_equal(flux, [1.0, 0.99, 1.01, 0.98, 1.02])
            
        finally:
            os.unlink(temp_path)
    
    def test_load_csv_missing_columns(self):
        """Test error cuando faltan columnas requeridas."""
        test_data = pd.DataFrame({
            'tiempo': [0.0, 1.0, 2.0],  # Nombre incorrecto
            'flujo': [1.0, 0.99, 1.01]  # Nombre incorrecto
        })
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            test_data.to_csv(f.name, index=False)
            temp_path = f.name
        
        try:
            with pytest.raises(ValueError, match="Columnas faltantes"):
                load_csv(temp_path)
        finally:
            os.unlink(temp_path)
    
    def test_load_csv_with_nans(self):
        """Test manejo de valores NaN."""
        test_data = pd.DataFrame({
            'time': [0.0, 1.0, np.nan, 3.0, 4.0],
            'flux': [1.0, np.nan, 1.01, 0.98, 1.02]
        })
        
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            test_data.to_csv(f.name, index=False)
            temp_path = f.name
        
        try:
            time, flux = load_csv(temp_path)
            
            # Debe eliminar filas con NaN
            assert len(time) == len(flux) == 2  # Solo filas 0 y 3 son válidas
            np.testing.assert_array_almost_equal(time, [0.0, 3.0])
            np.testing.assert_array_almost_equal(flux, [1.0, 0.98])
            
        finally:
            os.unlink(temp_path)
    
    def test_load_csv_nonexistent_file(self):
        """Test error cuando el archivo no existe."""
        with pytest.raises(ValueError, match="Error al cargar"):
            load_csv("archivo_inexistente.csv")


class TestNormalizeFlux:
    """Tests para la función normalize_flux."""
    
    def test_normalize_flux_median(self):
        """Test normalización usando mediana."""
        flux = np.array([2.0, 4.0, 6.0, 8.0, 10.0])  # Mediana = 6.0
        
        normalized = normalize_flux(flux, method='median')
        
        expected = flux / 6.0
        np.testing.assert_array_almost_equal(normalized, expected)
    
    def test_normalize_flux_mean(self):
        """Test normalización usando media."""
        flux = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # Media = 3.0
        
        normalized = normalize_flux(flux, method='mean')
        
        expected = flux / 3.0
        np.testing.assert_array_almost_equal(normalized, expected)
    
    def test_normalize_flux_robust(self):
        """Test normalización robusta con outliers."""
        flux = np.array([1.0, 2.0, 3.0, 100.0])  # 100 es outlier
        
        normalized = normalize_flux(flux, method='robust')
        
        # Debe usar percentil 50 como normalizador
        assert normalized.shape == flux.shape
        assert np.all(np.isfinite(normalized))
    
    def test_normalize_flux_zero_factor(self):
        """Test manejo de factor de normalización cero."""
        flux = np.zeros(5)
        
        with pytest.warns(UserWarning):
            normalized = normalize_flux(flux)
        
        # Debe retornar flux sin cambios cuando norm_factor = 0
        np.testing.assert_array_almost_equal(normalized, flux)
    
    def test_normalize_flux_invalid_method(self):
        """Test error con método inválido."""
        flux = np.array([1.0, 2.0, 3.0])
        
        with pytest.raises(ValueError, match="Método desconocido"):
            normalize_flux(flux, method='invalid')


class TestDetrendFlux:
    """Tests para la función detrend_flux."""
    
    def test_detrend_flux_basic(self):
        """Test básico de detrending."""
        time = np.linspace(0, 10, 100)
        # Crear señal con tendencia lineal
        flux = 1.0 + 0.01 * time + 0.001 * np.random.randn(100)
        
        detrended = detrend_flux(time, flux, method='rolling_median')
        
        # El detrending debe reducir la tendencia
        assert detrended.shape == flux.shape
        assert np.all(np.isfinite(detrended))
        assert np.abs(np.mean(detrended) - 1.0) < 0.1  # Centrado cerca de 1
    
    def test_detrend_flux_different_lengths(self):
        """Test error cuando time y flux tienen diferentes longitudes."""
        time = np.array([0, 1, 2])
        flux = np.array([1.0, 2.0])  # Longitud diferente
        
        with pytest.raises(ValueError, match="misma longitud"):
            detrend_flux(time, flux)
    
    def test_detrend_flux_short_data(self):
        """Test warning con pocos puntos de datos."""
        time = np.array([0, 1])
        flux = np.array([1.0, 1.1])
        
        with pytest.warns(UserWarning):
            result = detrend_flux(time, flux)
            np.testing.assert_array_almost_equal(result, flux)
    
    def test_detrend_flux_polynomial_method(self):
        """Test método polinomial."""
        time = np.linspace(0, 5, 50)
        flux = 1.0 + 0.1 * time + 0.01 * time**2
        
        detrended = detrend_flux(time, flux, method='polynomial')
        
        assert detrended.shape == flux.shape
        assert np.all(np.isfinite(detrended))
    
    def test_detrend_flux_invalid_method(self):
        """Test error con método inválido."""
        time = np.array([0, 1, 2])
        flux = np.array([1.0, 2.0, 3.0])
        
        with pytest.raises(ValueError, match="Método desconocido"):
            detrend_flux(time, flux, method='invalid_method')


class TestResampleToLength:
    """Tests para la función resample_to_length."""
    
    def test_resample_to_length_basic(self):
        """Test básico de resampling."""
        time = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        flux = np.array([1.0, 1.1, 0.9, 1.2, 0.8])
        target_length = 10
        
        time_resampled, flux_resampled = resample_to_length(time, flux, target_length)
        
        assert len(time_resampled) == len(flux_resampled) == target_length
        assert time_resampled[0] == time[0]  # Primer punto conservado
        assert time_resampled[-1] == time[-1]  # Último punto conservado
        assert np.all(np.isfinite(flux_resampled))
    
    def test_resample_same_length(self):
        """Test cuando ya tiene la longitud correcta."""
        time = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
        flux = np.array([1.0, 1.1, 0.9, 1.2, 0.8])
        target_length = 5
        
        time_resampled, flux_resampled = resample_to_length(time, flux, target_length)
        
        # Debe retornar arrays originales
        np.testing.assert_array_equal(time_resampled, time)
        np.testing.assert_array_equal(flux_resampled, flux)
    
    def test_resample_different_lengths_error(self):
        """Test error cuando time y flux tienen diferentes longitudes."""
        time = np.array([0, 1, 2])
        flux = np.array([1.0, 2.0])
        
        with pytest.raises(ValueError, match="misma longitud"):
            resample_to_length(time, flux, 10)
    
    def test_resample_invalid_target_length(self):
        """Test error con target_length inválido."""
        time = np.array([0, 1, 2])
        flux = np.array([1.0, 2.0, 3.0])
        
        with pytest.raises(ValueError, match="debe ser positivo"):
            resample_to_length(time, flux, 0)
        
        with pytest.raises(ValueError, match="debe ser positivo"):
            resample_to_length(time, flux, -5)
    
    def test_resample_few_points_error(self):
        """Test error con muy pocos puntos."""
        time = np.array([0])
        flux = np.array([1.0])
        
        with pytest.raises(ValueError, match="al menos 2 puntos"):
            resample_to_length(time, flux, 10)


class TestEstimatePeriod:
    """Tests para estimate_period_autocorrelation."""
    
    def test_estimate_period_simple_signal(self):
        """Test detección de periodo en señal sintética."""
        # Crear señal periódica simple
        time = np.linspace(0, 20, 1000)  # 20 días, 1000 puntos
        true_period = 2.5
        flux = 1.0 + 0.05 * np.sin(2 * np.pi * time / true_period)
        flux += 0.01 * np.random.randn(len(time))  # Ruido pequeño
        
        estimated_period = estimate_period_autocorrelation(time, flux)
        
        # Debe detectar el periodo aproximado
        assert estimated_period is not None
        assert abs(estimated_period - true_period) < 0.5  # Tolerancia 0.5 días
    
    def test_estimate_period_no_signal(self):
        """Test con señal sin periodicidad."""
        time = np.linspace(0, 10, 100)
        flux = 1.0 + 0.1 * np.random.randn(100)  # Solo ruido
        
        estimated_period = estimate_period_autocorrelation(time, flux)
        
        # No debe detectar periodo significativo
        assert estimated_period is None
    
    def test_estimate_period_few_points(self):
        """Test warning con pocos puntos."""
        time = np.array([0, 1, 2])
        flux = np.array([1.0, 1.1, 0.9])
        
        with pytest.warns(UserWarning):
            result = estimate_period_autocorrelation(time, flux)
            assert result is None
    
    def test_estimate_period_custom_range(self):
        """Test con rango de periodos personalizado."""
        time = np.linspace(0, 50, 2000)
        true_period = 10.0
        flux = 1.0 + 0.1 * np.sin(2 * np.pi * time / true_period)
        
        # Buscar solo en rango que incluye el periodo real
        estimated_period = estimate_period_autocorrelation(
            time, flux, min_period=5.0, max_period=15.0
        )
        
        assert estimated_period is not None
        assert 8.0 <= estimated_period <= 12.0  # Rango de tolerancia


class TestExtractFeatures:
    """Tests para extract_features."""
    
    def test_extract_features_basic(self):
        """Test extracción básica de características."""
        time = np.linspace(0, 10, 100)
        flux = 1.0 + 0.05 * np.sin(2 * np.pi * time / 3.0) + 0.01 * np.random.randn(100)
        
        features = extract_features(time, flux)
        
        # Verificar que todas las características esperadas están presentes
        expected_keys = [
            'mean', 'std', 'min', 'max', 'range', 'median',
            'q25', 'q75', 'iqr', 'skewness', 'kurtosis',
            'depth_estimate', 'snr', 'period_estimate'
        ]
        
        for key in expected_keys:
            assert key in features, f"Característica faltante: {key}"
            assert np.isfinite(features[key]), f"Valor no finito en {key}: {features[key]}"
    
    def test_extract_features_types(self):
        """Test tipos de datos de las características."""
        time = np.linspace(0, 5, 50)
        flux = np.ones(50) + 0.01 * np.random.randn(50)
        
        features = extract_features(time, flux)
        
        # Verificar tipos
        for key, value in features.items():
            if key == 'period_estimate' and value == 0:
                continue  # Periodo puede ser 0 si no se detecta
            assert isinstance(value, (int, float, np.integer, np.floating)), \
                f"Tipo incorrecto para {key}: {type(value)}"
    
    def test_extract_features_zero_std(self):
        """Test manejo de std=0 en cálculo de SNR."""
        time = np.array([0, 1, 2, 3, 4])
        flux = np.array([1.0, 1.0, 1.0, 1.0, 1.0])  # Sin variación
        
        features = extract_features(time, flux)
        
        assert features['std'] == 0.0
        assert features['snr'] == 0.0  # SNR debe ser 0 cuando std=0


class TestIntegration:
    """Tests de integración para el pipeline completo."""
    
    def test_full_preprocessing_pipeline(self):
        """Test del pipeline completo de preprocesamiento."""
        # Crear curva sintética con tránsito
        time = np.linspace(0, 15, 500)
        flux = np.ones_like(time)
        
        # Añadir tránsitos
        for transit_start in [2, 7, 12]:
            transit_mask = (time >= transit_start) & (time <= transit_start + 0.1)
            flux[transit_mask] = 0.98
        
        # Añadir tendencia y ruido
        flux = flux * (1 + 0.001 * time) + 0.002 * np.random.randn(len(time))
        
        # Aplicar pipeline completo
        flux_normalized = normalize_flux(flux)
        flux_detrended = detrend_flux(time, flux_normalized)
        time_resampled, flux_resampled = resample_to_length(time, flux_detrended, 300)
        features = extract_features(time_resampled, flux_resampled)
        period = estimate_period_autocorrelation(time_resampled, flux_resampled)
        
        # Verificar resultados
        assert len(time_resampled) == len(flux_resampled) == 300
        assert np.all(np.isfinite(flux_resampled))
        assert 'snr' in features
        assert features['snr'] > 0  # Debe detectar alguna señal
        
        # El periodo debería estar cerca de 5 días (diferencia entre tránsitos)
        if period is not None:
            assert 3 <= period <= 7
    
    def test_error_recovery(self):
        """Test recuperación ante errores en el pipeline."""
        # Datos problemáticos
        time = np.array([0, 1, np.inf, 3, 4])
        flux = np.array([1.0, np.nan, 1.1, 0.9, 1.2])
        
        # El pipeline debe manejar estos problemas gracefully
        try:
            flux_normalized = normalize_flux(flux[np.isfinite(flux)])
            # Continuar con datos válidos...
            assert len(flux_normalized) > 0
        except Exception as e:
            pytest.fail(f"Pipeline no manejó errores correctamente: {e}")


if __name__ == "__main__":
    # Ejecutar tests si se llama directamente
    pytest.main([__file__, "-v"])
