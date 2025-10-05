"""
FastAPI backend para ExoHunter - Detección de tránsitos de exoplanetas.

Este módulo proporciona una API REST para predecir tránsitos de exoplanetas
a partir de curvas de luz. Acepta datos en formato CSV o JSON.

Endpoints:
- GET /health: Verificación de estado del servicio
- POST /predict: Predicción de tránsitos desde curvas de luz
"""

from fastapi import FastAPI, File, UploadFile, HTTPException, Body, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, validator
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
import tensorflow as tf
import joblib
import io
import os
import logging
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Importar utilidades de preprocesamiento
import sys
sys.path.append('../' if os.path.exists('../utils') else '.')
from utils.preprocess import (
    normalize_flux, detrend_flux, resample_to_length, 
    estimate_period_autocorrelation, extract_features
)
from utils.lightkurve_preprocess import (
    advanced_preprocess, detect_transits_bls, fold_lightcurve,
    estimate_transit_depth
)

# Configurar logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Crear aplicación FastAPI
app = FastAPI(
    title="ExoHunter API",
    description="API para detección de tránsitos de exoplanetas usando IA",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Configurar CORS para permitir requests desde frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # En producción, especificar dominios
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Variables globales para modelos
cnn_model = None
rf_model = None
model_loaded = False
rf_feature_importance = {}
label_map = {0: 'confirmed', 1: 'candidate', 2: 'false_positive'}
class_names_es = {
    'confirmed': 'Confirmado',
    'candidate': 'Candidato',
    'false_positive': 'Falso Positivo'
}

# Modelos Pydantic para validación de datos
class LightCurveData(BaseModel):
    """Modelo para datos de curva de luz en formato JSON."""
    time: List[float]
    flux: List[float]
    
    @validator('time', 'flux')
    def validate_arrays(cls, v):
        if len(v) < 10:
            raise ValueError("Se requieren al menos 10 puntos de datos")
        return v
    
    @validator('flux')
    def validate_matching_lengths(cls, v, values):
        if 'time' in values and len(v) != len(values['time']):
            raise ValueError("time y flux deben tener la misma longitud")
        return v

class TransitWindow(BaseModel):
    """Modelo para ventana de tránsito detectada."""
    start_time: float
    end_time: float
    depth: float

class PredictionResponse(BaseModel):
    """Modelo para respuesta de predicción."""
    prediction_label: str  # 'confirmed', 'candidate', o 'false_positive'
    prediction_class: str  # Nombre legible de la clase
    confidence: float  # 0-1
    class_probabilities: Dict[str, float]  # Probabilidades para cada clase
    suggested_period_days: Optional[float]
    transit_windows: List[TransitWindow]
    metrics: Dict[str, float]  # snr, depth, duration, etc.
    feature_importance: Dict[str, float]  # Importancia de cada feature del modelo
    feature_values: Dict[str, float]  # Valores reales de los features para esta predicción
    explanation: str  # Explicación en español de por qué el modelo hizo esta predicción

def load_models():
    """
    Carga los modelos entrenados al iniciar la aplicación.
    """
    global cnn_model, rf_model, model_loaded, label_map, rf_feature_importance
    
    try:
        # Rutas de los modelos (relativas a raíz del proyecto)
        base_dir = Path(__file__).parent.parent
        cnn_path = base_dir / "model" / "exohunter_model.h5"
        rf_path = base_dir / "model" / "baseline.pkl"
        label_map_path = base_dir / "model" / "label_map.json"
        metrics_path = base_dir / "model" / "metrics.json"
        
        # Cargar mapeo de etiquetas si existe
        if label_map_path.exists():
            import json
            with open(label_map_path, 'r') as f:
                loaded_map = json.load(f)
                # Convertir keys de string a int
                label_map = {int(k): v for k, v in loaded_map.items()}
                logger.info(f"Label map cargado: {label_map}")
        
        # Cargar feature importance desde metrics.json
        if metrics_path.exists():
            import json
            with open(metrics_path, 'r') as f:
                metrics_data = json.load(f)
                if 'randomforest' in metrics_data and 'feature_importance' in metrics_data['randomforest']:
                    # Convertir lista de [nombre, valor] a diccionario
                    rf_feature_importance = {
                        feature_name: float(importance) 
                        for feature_name, importance in metrics_data['randomforest']['feature_importance']
                    }
                    logger.info(f"Feature importance cargado: {rf_feature_importance}")
        
        # Intentar cargar CNN
        if cnn_path.exists():
            cnn_model = tf.keras.models.load_model(str(cnn_path))  # type: ignore
            logger.info(f"Modelo CNN cargado desde: {cnn_path}")
        else:
            logger.warning(f"No se encuentra modelo CNN en: {cnn_path}")
        
        # Intentar cargar RandomForest
        if rf_path.exists():
            rf_model = joblib.load(str(rf_path))
            logger.info(f"Modelo RandomForest cargado desde: {rf_path}")
        else:
            logger.warning(f"No se encuentra modelo RF en: {rf_path}")
        
        # Verificar que al menos uno se cargó
        if cnn_model is not None or rf_model is not None:
            model_loaded = True
            logger.info("✅ Modelos cargados exitosamente")
        else:
            logger.error("❌ No se pudo cargar ningún modelo")
            
    except Exception as e:
        logger.error(f"Error cargando modelos: {e}")
        model_loaded = False

def extract_koi_features(time, flux):
    """
    Extrae las 6 características que espera el modelo RandomForest.
    Estas son aproximaciones basadas en la curva de luz, simulando
    las características de los KOIs de Kepler.
    
    Returns:
        array: [koi_period, koi_duration, koi_depth, koi_prad, koi_model_snr, koi_score]
    """
    # Estimaciones basadas en la curva de luz
    time_span = time.max() - time.min()
    
    # koi_period: estimar periodo orbital
    period_estimate = estimate_period_autocorrelation(time, flux)
    koi_period = period_estimate if period_estimate else time_span / 3
    
    # koi_duration: estimar duración del tránsito (fracción del periodo)
    koi_duration = koi_period * 0.05  # ~5% del periodo (típico)
    
    # koi_depth: profundidad del tránsito en ppm
    flux_median = np.median(flux)
    flux_min = np.min(flux)
    depth_fraction = (flux_median - flux_min) / flux_median if flux_median != 0 else 0
    koi_depth = depth_fraction * 1e6  # Convertir a ppm
    
    # koi_prad: radio del planeta (estimación basada en profundidad)
    # Profundidad ≈ (Rp/Rs)^2, asumimos Rs ≈ 1 solar
    koi_prad = np.sqrt(depth_fraction) * 109  # Convertir a radios terrestres
    
    # koi_model_snr: Signal-to-Noise Ratio
    flux_std = np.std(flux)
    koi_model_snr = (flux_median - flux_min) / flux_std if flux_std > 0 else 0
    
    # koi_score: score de confianza (basado en SNR y profundidad)
    koi_score = min(1.0, koi_model_snr / 10)  # Normalizar a 0-1
    
    return np.array([koi_period, koi_duration, koi_depth, koi_prad, koi_model_snr, koi_score])

def preprocess_light_curve(time, flux, target_length=500):
    """
    Preprocesa una curva de luz para predicción.
    
    Args:
        time: Array de tiempos
        flux: Array de flujos
        target_length: Longitud objetivo para resampling
        
    Returns:
        tuple: (curva_para_cnn, características_para_rf, info_adicional)
    """
    try:
        # Convertir a numpy arrays
        time = np.array(time, dtype=float)
        flux = np.array(flux, dtype=float)
        
        # Validaciones básicas
        if len(time) != len(flux):
            raise ValueError("time y flux deben tener la misma longitud")
        
        if len(time) < 10:
            raise ValueError("Se requieren al menos 10 puntos de datos")
        
        # Eliminar NaN y inf
        valid_mask = np.isfinite(time) & np.isfinite(flux)
        if not np.any(valid_mask):
            raise ValueError("No hay datos válidos después de filtrar NaN/inf")
        
        time = time[valid_mask]
        flux = flux[valid_mask]
        
        # Ordenar por tiempo
        sort_idx = np.argsort(time)
        time = time[sort_idx]
        flux = flux[sort_idx]
        
        # Preprocesamiento con Lightkurve (avanzado)
        logger.info("Aplicando preprocesamiento avanzado con Lightkurve...")
        try:
            time_clean, flux_clean, trend = advanced_preprocess(
                time, flux,
                window_length=min(101, len(time) // 5 if len(time) > 500 else 51),
                sigma_clip=5.0,
                return_trend=True
            )
            logger.info(f"Lightkurve preprocessing: {len(time)} → {len(time_clean)} puntos")
        except Exception as e:
            logger.warning(f"Lightkurve preprocessing falló, usando fallback: {e}")
            # Fallback al preprocessing básico
            flux_normalized = normalize_flux(flux)
            time_clean, flux_clean = time, detrend_flux(time, flux_normalized)
            trend = None
        
        # Detección de tránsitos con BLS
        logger.info("Ejecutando detección BLS...")
        bls_results = detect_transits_bls(
            time_clean, flux_clean,
            period_min=0.5,
            period_max=min(20.0, (time_clean.max() - time_clean.min()) / 2),
            duration_min=0.05,
            duration_max=0.3
        )
        logger.info(f"BLS detectó: Periodo={bls_results.get('period')} días, SNR={bls_results.get('snr')}")
        
        # Resample para CNN
        time_resampled, flux_resampled = resample_to_length(
            time_clean, flux_clean, target_length
        )
        
        # Preparar datos para CNN
        cnn_data = flux_resampled.reshape(1, target_length, 1)
        
        # Extraer 6 características para RandomForest
        # Ahora usa datos mejorados de BLS cuando estén disponibles
        rf_features = extract_koi_features(time_resampled, flux_resampled)
        
        # Override con resultados BLS si están disponibles
        if bls_results['period'] is not None:
            rf_features[0] = bls_results['period']  # koi_period
        if bls_results['duration'] is not None:
            rf_features[1] = bls_results['duration']  # koi_duration
        if bls_results['depth'] is not None:
            rf_features[2] = bls_results['depth'] * 1e6  # koi_depth (convert to ppm)
        if bls_results['snr'] is not None:
            rf_features[4] = bls_results['snr']  # koi_model_snr
            
        rf_data = rf_features.reshape(1, -1)
        
        # Características detalladas para información
        detailed_features = extract_features(time_resampled, flux_resampled)
        
        # Información adicional con datos BLS
        info = {
            'original_length': len(time),
            'processed_length': len(time_clean),
            'resampled_length': len(time_resampled),
            'time_span_days': float(time_clean.max() - time_clean.min()),
            'flux_std': float(np.std(flux_clean)),
            'features': detailed_features,
            'koi_features': {
                'koi_period': float(rf_features[0]),
                'koi_duration': float(rf_features[1]),
                'koi_depth': float(rf_features[2]),
                'koi_prad': float(rf_features[3]),
                'koi_model_snr': float(rf_features[4]),
                'koi_score': float(rf_features[5])
            },
            'bls_results': {
                'period': float(bls_results['period']) if bls_results['period'] else None,
                't0': float(bls_results['t0']) if bls_results['t0'] else None,
                'duration': float(bls_results['duration']) if bls_results['duration'] else None,
                'depth': float(bls_results['depth']) if bls_results['depth'] else None,
                'snr': float(bls_results['snr']) if bls_results['snr'] else None,
                'power': float(bls_results['power']) if bls_results['power'] else None,
                'transit_times': bls_results.get('transit_times', [])
            }
        }
        
        return cnn_data, rf_data, info
        
    except Exception as e:
        logger.error(f"Error en preprocesamiento: {e}")
        raise HTTPException(status_code=400, detail=f"Error en preprocesamiento: {str(e)}")

def detect_transit_windows(time, flux, threshold=0.01):
    """
    Detecta ventanas de tránsito en la curva de luz.
    
    Args:
        time: Array de tiempos
        flux: Array de flujos (preferiblemente procesados)
        threshold: Umbral para detectar tránsitos (fracción del flujo)
        
    Returns:
        List[TransitWindow]: Lista de ventanas de tránsito detectadas
    """
    try:
        # Calcular media y desviación estándar
        flux_median = np.median(flux)
        flux_std = np.std(flux)
        
        # Detectar puntos significativamente por debajo de la mediana
        transit_threshold = flux_median - max(float(threshold), float(2 * flux_std))
        in_transit = flux < transit_threshold
        
        if not np.any(in_transit):
            return []
        
        # Encontrar segmentos continuos de tránsito
        transit_windows = []
        in_transit_padded = np.concatenate(([False], in_transit, [False]))
        
        # Detectar inicio y fin de tránsitos
        transit_starts = np.where(np.diff(in_transit_padded.astype(int)) == 1)[0]
        transit_ends = np.where(np.diff(in_transit_padded.astype(int)) == -1)[0]
        
        for start_idx, end_idx in zip(transit_starts, transit_ends):
            if end_idx <= start_idx:
                continue
                
            # Calcular métricas del tránsito
            transit_flux = flux[start_idx:end_idx]
            depth = float(flux_median - np.min(transit_flux))
            
            # Solo incluir tránsitos significativos
            if depth > threshold and (end_idx - start_idx) >= 2:
                window = TransitWindow(
                    start_time=float(time[start_idx]),
                    end_time=float(time[end_idx-1]),
                    depth=depth
                )
                transit_windows.append(window)
        
        return transit_windows
        
    except Exception as e:
        logger.warning(f"Error detectando ventanas de tránsito: {e}")
        return []

def generate_explanation(prediction_label: str, feature_values: dict, confidence: float) -> str:
    """
    Genera una explicación en español de por qué el modelo hizo una predicción específica.
    
    Args:
        prediction_label: Etiqueta de la clase predicha ('confirmed', 'candidate', 'false_positive')
        feature_values: Diccionario con los valores de los features
        confidence: Confianza de la predicción (0-1)
        
    Returns:
        str: Explicación en español
    """
    try:
        # Extraer valores de features clave
        koi_score = feature_values.get('koi_score', 0)
        koi_model_snr = feature_values.get('koi_model_snr', 0)
        koi_depth = feature_values.get('koi_depth', 0)
        koi_prad = feature_values.get('koi_prad', 0)
        koi_period = feature_values.get('koi_period', 0)
        
        # Categorizar valores para generar explicación
        snr_desc = "muy bajo" if koi_model_snr < 5 else "bajo" if koi_model_snr < 10 else "moderado" if koi_model_snr < 20 else "alto" if koi_model_snr < 30 else "muy alto"
        score_desc = "muy bajo" if koi_score < 0.2 else "bajo" if koi_score < 0.4 else "moderado" if koi_score < 0.6 else "alto" if koi_score < 0.8 else "muy alto"
        depth_desc = "mínima" if koi_depth < 100 else "baja" if koi_depth < 500 else "moderada" if koi_depth < 1000 else "significativa" if koi_depth < 5000 else "muy profunda"
        conf_desc = "baja" if confidence < 0.5 else "moderada" if confidence < 0.7 else "alta" if confidence < 0.85 else "muy alta"
        
        # Generar explicación basada en la clase predicha
        if prediction_label == 'confirmed':
            explanation = f"Este objeto se clasifica como CONFIRMADO porque presenta indicadores muy positivos: "
            explanation += f"un SNR {snr_desc} ({koi_model_snr:.1f}), "
            explanation += f"un koi_score {score_desc} ({koi_score:.2f}), "
            explanation += f"y una profundidad de tránsito {depth_desc} ({koi_depth:.0f} ppm). "
            
            if koi_prad > 0:
                explanation += f"El radio planetario estimado es de {koi_prad:.1f} radios terrestres. "
            
            explanation += f"Estos valores indican una alta probabilidad de ser un exoplaneta genuino. "
            explanation += f"Confianza del modelo: {confidence*100:.0f}% ({conf_desc})."
            
        elif prediction_label == 'candidate':
            explanation = f"Este objeto se clasifica como CANDIDATO porque presenta señales mixtas: "
            explanation += f"un SNR {snr_desc} ({koi_model_snr:.1f}) "
            explanation += f"y un koi_score {score_desc} ({koi_score:.2f}). "
            
            if koi_depth > 500:
                explanation += f"Aunque la profundidad de tránsito es {depth_desc} ({koi_depth:.0f} ppm), "
            else:
                explanation += f"La profundidad de tránsito es {depth_desc} ({koi_depth:.0f} ppm), "
            
            if confidence < 0.6:
                explanation += "existen factores que generan incertidumbre en la clasificación. "
            else:
                explanation += "se requiere confirmación adicional con más datos o métodos independientes. "
            
            if koi_period > 0:
                explanation += f"El periodo orbital estimado es de {koi_period:.2f} días. "
            
            explanation += f"Confianza del modelo: {confidence*100:.0f}% ({conf_desc})."
            
        else:  # false_positive
            explanation = f"Este objeto se clasifica como FALSO POSITIVO porque los indicadores no favorecen un exoplaneta: "
            
            if koi_model_snr < 10:
                explanation += f"SNR {snr_desc} ({koi_model_snr:.1f}) indica baja calidad de señal, "
            if koi_score < 0.4:
                explanation += f"koi_score {score_desc} ({koi_score:.2f}) sugiere poca confiabilidad, "
            if koi_depth < 500:
                explanation += f"profundidad de tránsito {depth_desc} ({koi_depth:.0f} ppm) es insuficiente. "
            
            explanation += "Es probable que la señal detectada sea ruido instrumental, variabilidad estelar, "
            explanation += "o un eclipse binario en lugar de un tránsito planetario genuino. "
            explanation += f"Confianza del modelo: {confidence*100:.0f}% ({conf_desc})."
        
        return explanation
        
    except Exception as e:
        logger.warning(f"Error generando explicación: {e}")
        return f"Clasificación: {prediction_label.upper()}. Confianza: {confidence*100:.0f}%."

# Eventos de ciclo de vida
@app.on_event("startup")
async def startup_event():
    """Cargar modelos al iniciar la aplicación."""
    logger.info("🚀 Iniciando ExoHunter API")
    load_models()

@app.on_event("shutdown")
async def shutdown_event():
    """Limpiar recursos al cerrar la aplicación."""
    logger.info("🔄 Cerrando ExoHunter API")

# Endpoints
@app.get("/health")
async def health_check():
    """
    Endpoint de verificación de estado del servicio.
    
    Returns:
        dict: Estado del servicio y modelos cargados
    """
    return {
        "status": "ok",
        "service": "ExoHunter API",
        "version": "1.0.0",
        "models_loaded": model_loaded,
        "available_models": {
            "cnn": cnn_model is not None,
            "randomforest": rf_model is not None
        }
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_transit(request: Request):
    """
    Predice la presencia de tránsitos de exoplanetas en una curva de luz.
    
    Acepta datos de dos formas:
    1. Archivo CSV con columnas 'time' y 'flux' (multipart/form-data)
    2. JSON con arrays 'time' y 'flux' (application/json)
    
    Returns:
        PredictionResponse: Predicción y métricas del tránsito
    """
    if not model_loaded:
        raise HTTPException(
            status_code=503, 
            detail="Modelos no disponibles. Verifique que estén entrenados."
        )
    
    content_type = request.headers.get("content-type", "")
    logger.info(f"POST /predict - Content-Type: {content_type}")
    
    time_array = None
    flux_array = None
    
    try:
        # Procesar según content-type
        if "multipart/form-data" in content_type:
            # Procesar archivo CSV
            form = await request.form()
            file = form.get("file")
            
            if not file:
                raise HTTPException(
                    status_code=400, 
                    detail="No se proporcionó archivo en el form-data"
                )
            
            # Validar que file no sea string y tenga filename
            if isinstance(file, str) or not hasattr(file, 'filename'):
                raise HTTPException(
                    status_code=400, 
                    detail="Archivo inválido en el form-data"
                )
            
            if not file.filename or not file.filename.endswith('.csv'):
                raise HTTPException(
                    status_code=400, 
                    detail="Solo se aceptan archivos CSV"
                )
            
            # Leer contenido del archivo
            content = await file.read()
            
            try:
                df = pd.read_csv(io.StringIO(content.decode('utf-8')))
            except Exception as e:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Error leyendo CSV: {str(e)}"
                )
            
            # Validar columnas
            required_cols = ['time', 'flux']
            missing_cols = [col for col in required_cols if col not in df.columns]
            if missing_cols:
                raise HTTPException(
                    status_code=400, 
                    detail=f"Columnas faltantes en CSV: {missing_cols}"
                )
            
            time_array = df['time'].values
            flux_array = df['flux'].values
            logger.info(f"CSV procesado: {len(time_array)} puntos")
            
        elif "application/json" in content_type:
            # Procesar JSON
            json_data = await request.json()
            
            if 'time' not in json_data or 'flux' not in json_data:
                raise HTTPException(
                    status_code=400, 
                    detail="JSON debe contener 'time' y 'flux'"
                )
            
            time_array = np.array(json_data['time'])
            flux_array = np.array(json_data['flux'])
            logger.info(f"JSON procesado: {len(time_array)} puntos")
            
        else:
            raise HTTPException(
                status_code=400, 
                detail="Content-Type no soportado. Use multipart/form-data o application/json"
            )
        
        # Validar datos
        if len(time_array) < 10 or len(flux_array) < 10:
            raise HTTPException(
                status_code=400, 
                detail="Se requieren al menos 10 puntos de datos"
            )
        
        if len(time_array) != len(flux_array):
            raise HTTPException(
                status_code=400, 
                detail="time y flux deben tener la misma longitud"
            )
        
        # Preprocesar datos
        cnn_data, rf_data, info = preprocess_light_curve(time_array, flux_array)
        
        # Realizar predicción con RandomForest (modelo multiclase)
        if rf_model is None:
            raise HTTPException(
                status_code=503,
                detail="Modelo no disponible. Por favor entrene el modelo primero."
            )
        
        try:
            # Predicción multiclase (3 clases: confirmed, candidate, false_positive)
            rf_proba = rf_model.predict_proba(rf_data)[0]  # Array de 3 probabilidades
            predicted_class = int(rf_model.predict(rf_data)[0])  # 0, 1, o 2
            
            # Obtener etiqueta de la clase predicha
            prediction_label = label_map.get(predicted_class, 'unknown')
            prediction_class_name = class_names_es.get(prediction_label, prediction_label.capitalize())
            
            # Confianza = probabilidad de la clase predicha
            final_confidence = float(rf_proba[predicted_class])
            
            # Crear diccionario de probabilidades por clase
            class_probabilities = {
                class_names_es['confirmed']: float(rf_proba[0]),
                class_names_es['candidate']: float(rf_proba[1]),
                class_names_es['false_positive']: float(rf_proba[2])
            }
            
            logger.info(f"Predicción: {prediction_label} (confianza: {final_confidence:.3f})")
            logger.info(f"Probabilidades: {class_probabilities}")
            
        except Exception as e:
            logger.error(f"Error en predicción: {e}")
            raise HTTPException(
                status_code=500,
                detail=f"Error generando predicción: {str(e)}"
            )
        
        # Usar resultados BLS para periodo
        bls_data = info.get('bls_results', {})
        suggested_period = None
        if prediction_label in ['confirmed', 'candidate']:
            # Priorizar periodo BLS
            if bls_data.get('period'):
                suggested_period = float(bls_data['period'])
                logger.info(f"Usando periodo BLS: {suggested_period:.4f} días")
            else:
                # Fallback a autocorrelación
                estimated_period = estimate_period_autocorrelation(time_array, flux_array)
                if estimated_period is not None:
                    suggested_period = float(estimated_period)
                    logger.info(f"Usando periodo de autocorrelación: {suggested_period:.4f} días")
        
        # Usar tránsitos detectados por BLS
        transit_windows = []
        if prediction_label in ['confirmed', 'candidate'] and bls_data.get('transit_times'):
            # Construir ventanas desde tiempos BLS
            transit_times = bls_data['transit_times']
            duration = bls_data.get('duration', 0.1)  # días
            depth = bls_data.get('depth', 0.01)
            
            for t_transit in transit_times:
                window = TransitWindow(
                    start_time=float(t_transit - duration/2),
                    end_time=float(t_transit + duration/2),
                    depth=float(depth)
                )
                transit_windows.append(window)
            
            logger.info(f"BLS detectó {len(transit_windows)} ventanas de tránsito")
        elif prediction_label in ['confirmed', 'candidate']:
            # Fallback a detección heurística si BLS no encontró nada
            flux_norm = normalize_flux(flux_array)
            transit_windows = detect_transit_windows(time_array, flux_norm)
            logger.info(f"Detección heurística encontró {len(transit_windows)} ventanas")
        
        # Métricas combinadas (BLS + features generales)
        features = info['features']
        metrics = {
            "snr": float(bls_data.get('snr', features.get('snr', 0))),  # Priorizar BLS SNR
            "depth": float(bls_data.get('depth', features.get('depth_estimate', 0))),  # Priorizar BLS depth
            "duration_hours": float(bls_data.get('duration', 0) * 24) if bls_data.get('duration') else 0,
            "flux_std": float(features.get('std', 0)),
            "time_span_days": info['time_span_days'],
            "bls_power": float(bls_data.get('power', 0))  # Nueva métrica de BLS
        }
        
        # Capturar los valores de las 6 características KOI
        koi_features = info['koi_features']
        feature_values = {
            'koi_period': float(koi_features['koi_period']),
            'koi_duration': float(koi_features['koi_duration']),
            'koi_depth': float(koi_features['koi_depth']),
            'koi_prad': float(koi_features['koi_prad']),
            'koi_model_snr': float(koi_features['koi_model_snr']),
            'koi_score': float(koi_features['koi_score'])
        }
        
        # Generar explicación inteligente
        explanation = generate_explanation(prediction_label, feature_values, final_confidence)
        
        # Crear respuesta
        response = PredictionResponse(
            prediction_label=prediction_label,
            prediction_class=prediction_class_name,
            confidence=float(final_confidence),
            class_probabilities=class_probabilities,
            suggested_period_days=suggested_period,
            transit_windows=transit_windows,
            metrics=metrics,
            feature_importance=rf_feature_importance,
            feature_values=feature_values,
            explanation=explanation
        )
        
        logger.info(f"Predicción exitosa: {prediction_class_name} (confianza: {final_confidence:.3f})")
        return response
        
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error inesperado en predicción: {e}")
        raise HTTPException(
            status_code=500, 
            detail=f"Error interno del servidor: {str(e)}"
        )

# Endpoint adicional para información sobre modelos
@app.get("/models/info")
async def models_info():
    """
    Proporciona información sobre los modelos cargados.
    
    Returns:
        dict: Información detallada de los modelos
    """
    info = {
        "models_loaded": model_loaded,
        "cnn_model": None,
        "rf_model": None
    }
    
    if cnn_model is not None:
        info["cnn_model"] = {
            "type": "CNN 1D",
            "input_shape": cnn_model.input_shape,
            "trainable_params": cnn_model.count_params(),
            "layers": len(cnn_model.layers)
        }
    
    if rf_model is not None:
        info["rf_model"] = {
            "type": "Random Forest",
            "n_estimators": rf_model.n_estimators,
            "max_depth": rf_model.max_depth,
            "n_features": rf_model.n_features_in_ if hasattr(rf_model, 'n_features_in_') else "unknown"
        }
    
    return info

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
