# 🔌 Documentación de la API de ExoHunter

## 📋 Tabla de Contenidos

- [Descripción General](#-descripción-general)
- [Inicio Rápido](#-inicio-rápido)
- [Autenticación](#-autenticación)
- [Endpoints](#-endpoints)
  - [GET /health](#get-health)
  - [GET /models/info](#get-modelsinfo)
  - [POST /predict](#post-predict)
- [Modelos de Datos](#-modelos-de-datos)
- [Códigos de Estado HTTP](#-códigos-de-estado-http)
- [Ejemplos de Uso](#-ejemplos-de-uso)
- [Manejo de Errores](#️-manejo-de-errores)
- [Mejores Prácticas](#-mejores-prácticas)
- [Límites y Cuotas](#-límites-y-cuotas)

---

## 🌟 Descripción General

La **API de ExoHunter** es un servicio REST construido con FastAPI que proporciona capacidades de detección de tránsitos de exoplanetas mediante Inteligencia Artificial. Acepta curvas de luz astronómicas en múltiples formatos y retorna predicciones detalladas con métricas científicas.

### Características Principales

- ✅ **Predicción en tiempo real** con modelos de IA pre-entrenados
- ✅ **Múltiples formatos de entrada**: JSON y CSV
- ✅ **Análisis astronómico avanzado**: BLS, detección de tránsitos, curvas plegadas
- ✅ **Documentación interactiva**: Swagger UI y ReDoc
- ✅ **CORS habilitado** para integración con frontends
- ✅ **Validación automática** de datos con Pydantic

### URL Base

```
http://localhost:8000
```

Para producción, reemplaza con tu dominio:
```
https://tu-dominio.com/api
```

### Versión de la API

**Versión actual:** `1.0.0`

---

## 🚀 Inicio Rápido

### Verificar Estado del Servicio

```bash
curl http://localhost:8000/health
```

**Respuesta:**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "version": "1.0.0"
}
```

### Hacer una Predicción Simple

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "time": [0.0, 0.02, 0.04, 0.06, 0.08],
    "flux": [1.0, 0.998, 0.995, 0.998, 1.0]
  }'
```

---

## 🔐 Autenticación

**Versión actual:** La API es de acceso público y **no requiere autenticación**.

> **Nota para producción:** Se recomienda implementar autenticación mediante API Keys o JWT para entornos de producción.

---

## 📡 Endpoints

### GET /health

**Descripción:** Verifica el estado de salud del servicio y si los modelos están cargados.

**URL:** `/health`

**Método:** `GET`

**Parámetros:** Ninguno

**Respuesta exitosa (200):**
```json
{
  "status": "healthy",
  "models_loaded": true,
  "models": {
    "cnn": true,
    "random_forest": true
  },
  "version": "1.0.0",
  "uptime_seconds": 3600
}
```

**Ejemplo:**
```bash
curl http://localhost:8000/health
```

---

### GET /models/info

**Descripción:** Obtiene información detallada sobre los modelos cargados.

**URL:** `/models/info`

**Método:** `GET`

**Parámetros:** Ninguno

**Respuesta exitosa (200):**
```json
{
  "random_forest": {
    "loaded": true,
    "accuracy": 0.837,
    "features": [
      "koi_period",
      "koi_duration",
      "koi_depth",
      "koi_prad",
      "koi_model_snr",
      "koi_score"
    ],
    "classes": ["confirmed", "candidate", "false_positive"]
  },
  "cnn": {
    "loaded": true,
    "architecture": "Conv1D",
    "input_shape": [3000, 1]
  }
}
```

**Ejemplo:**
```bash
curl http://localhost:8000/models/info
```

---

### POST /predict

**Descripción:** Predice la presencia de tránsitos de exoplanetas en una curva de luz.

**URL:** `/predict`

**Método:** `POST`

**Content-Type:** 
- `application/json` - Para datos JSON
- `multipart/form-data` - Para archivos CSV

---

#### Opción 1: Entrada JSON

**Body (JSON):**
```json
{
  "time": [0.0, 0.02, 0.04, 0.06, ...],
  "flux": [1.0, 0.998, 0.995, 0.998, ...]
}
```

**Parámetros del Body:**

| Campo | Tipo | Requerido | Descripción |
|-------|------|-----------|-------------|
| `time` | `array[float]` | ✅ Sí | Array de tiempos en días (BKJD para Kepler, BTJD para TESS) |
| `flux` | `array[float]` | ✅ Sí | Array de flujos normalizados (valores cercanos a 1.0) |

**Restricciones:**
- Ambos arrays deben tener la **misma longitud**
- Mínimo **10 puntos de datos** requeridos
- Se recomienda **1000+ puntos** para mejores resultados
- Los valores de `flux` deben estar **normalizados** (cerca de 1.0)

**Ejemplo de Request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "time": [0.0, 0.02, 0.04, 0.06, 0.08, 0.10],
    "flux": [1.0002, 0.9998, 0.9995, 0.9992, 0.9995, 1.0001]
  }'
```

---

#### Opción 2: Subida de Archivo CSV

**Body (form-data):**
```
file: archivo.csv
```

**Formato del CSV:**
```csv
time,flux
0.0,1.0002
0.02,0.9998
0.04,0.9995
0.06,0.9992
...
```

**Requerimientos del CSV:**
- Debe contener columnas `time` y `flux`
- Primera fila debe ser el header
- Valores separados por comas
- Extensión `.csv`

**Ejemplo de Request:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: multipart/form-data" \
  -F "file=@curva_luz.csv"
```

---

#### Respuesta Exitosa (200)

```json
{
  "prediction_label": "confirmed",
  "prediction_class": "Confirmado",
  "confidence": 0.89,
  "class_probabilities": {
    "confirmed": 0.89,
    "candidate": 0.08,
    "false_positive": 0.03
  },
  "suggested_period_days": 3.45,
  "transit_windows": [
    {
      "start_time": 10.5,
      "end_time": 11.2,
      "depth": 0.003
    },
    {
      "start_time": 13.95,
      "end_time": 14.65,
      "depth": 0.0028
    }
  ],
  "metrics": {
    "snr": 12.5,
    "transit_depth_ppm": 3000,
    "transit_duration_hours": 2.8,
    "estimated_radius_earth": 1.2,
    "num_transits_detected": 2
  },
  "feature_importance": {
    "koi_period": 0.28,
    "koi_depth": 0.24,
    "koi_model_snr": 0.22,
    "koi_duration": 0.15,
    "koi_prad": 0.07,
    "koi_score": 0.04
  },
  "feature_values": {
    "koi_period": 3.45,
    "koi_depth": 3000,
    "koi_duration": 2.8,
    "koi_prad": 1.2,
    "koi_model_snr": 12.5,
    "koi_score": 0.85
  },
  "explanation": "El modelo predice CONFIRMADO con alta confianza (89%) debido a: periodo orbital corto (3.45 días), alta SNR (12.5), profundidad de tránsito significativa (3000 ppm) y múltiples tránsitos detectados. Características consistentes con un exoplaneta tipo super-Tierra."
}
```

**Descripción de Campos de Respuesta:**

| Campo | Tipo | Descripción |
|-------|------|-------------|
| `prediction_label` | `string` | Etiqueta de predicción: `confirmed`, `candidate`, o `false_positive` |
| `prediction_class` | `string` | Nombre legible en español: `Confirmado`, `Candidato`, o `Falso Positivo` |
| `confidence` | `float` | Confianza de la predicción (0-1) |
| `class_probabilities` | `object` | Probabilidades para cada clase |
| `suggested_period_days` | `float` | Periodo orbital detectado en días (null si no se detecta) |
| `transit_windows` | `array` | Lista de ventanas de tránsito detectadas |
| `metrics` | `object` | Métricas astronómicas calculadas |
| `feature_importance` | `object` | Importancia de cada característica del modelo (0-1) |
| `feature_values` | `object` | Valores reales de las características extraídas |
| `explanation` | `string` | Explicación en español del razonamiento del modelo |

---

## 📊 Modelos de Datos

### LightCurveData (Input)

```typescript
{
  time: number[],  // Array de tiempos en días
  flux: number[]   // Array de flujos normalizados
}
```

**Validaciones:**
- `time` y `flux` deben tener al menos 10 elementos
- Ambos arrays deben tener la misma longitud

---

### TransitWindow

```typescript
{
  start_time: number,  // Tiempo de inicio del tránsito (días)
  end_time: number,    // Tiempo de fin del tránsito (días)
  depth: number        // Profundidad del tránsito (fracción)
}
```

---

### PredictionResponse (Output)

```typescript
{
  prediction_label: "confirmed" | "candidate" | "false_positive",
  prediction_class: "Confirmado" | "Candidato" | "Falso Positivo",
  confidence: number,  // 0.0 - 1.0
  class_probabilities: {
    confirmed: number,
    candidate: number,
    false_positive: number
  },
  suggested_period_days: number | null,
  transit_windows: TransitWindow[],
  metrics: {
    snr?: number,
    transit_depth_ppm?: number,
    transit_duration_hours?: number,
    estimated_radius_earth?: number,
    num_transits_detected?: number
  },
  feature_importance: {
    [feature_name: string]: number  // 0.0 - 1.0
  },
  feature_values: {
    [feature_name: string]: number
  },
  explanation: string
}
```

---

## 🔢 Códigos de Estado HTTP

| Código | Descripción | Cuándo Ocurre |
|--------|-------------|---------------|
| `200` | **OK** | Predicción exitosa |
| `400` | **Bad Request** | Datos de entrada inválidos |
| `422` | **Unprocessable Entity** | Error de validación de Pydantic |
| `500` | **Internal Server Error** | Error en el servidor o modelo |
| `503` | **Service Unavailable** | Modelos no cargados |

---

## 💻 Ejemplos de Uso

### Python con requests

```python
import requests
import numpy as np

# Generar curva de luz de ejemplo
time = np.linspace(0, 30, 1000)
flux = np.ones_like(time)

# Añadir tránsito sintético
transit_mask = ((time % 3.5) < 0.1)
flux[transit_mask] *= 0.997

# Hacer predicción
response = requests.post(
    "http://localhost:8000/predict",
    json={
        "time": time.tolist(),
        "flux": flux.tolist()
    }
)

result = response.json()
print(f"Predicción: {result['prediction_class']}")
print(f"Confianza: {result['confidence']:.2%}")
print(f"Periodo: {result['suggested_period_days']:.2f} días")
```

---

### JavaScript/Node.js con fetch

```javascript
const fetch = require('node-fetch');

async function predictTransit(time, flux) {
  const response = await fetch('http://localhost:8000/predict', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json'
    },
    body: JSON.stringify({ time, flux })
  });
  
  if (!response.ok) {
    throw new Error(`HTTP error ${response.status}`);
  }
  
  return await response.json();
}

// Uso
const time = [0.0, 0.02, 0.04, 0.06, 0.08];
const flux = [1.0, 0.998, 0.995, 0.998, 1.0];

predictTransit(time, flux)
  .then(result => {
    console.log('Predicción:', result.prediction_class);
    console.log('Confianza:', (result.confidence * 100).toFixed(2) + '%');
  })
  .catch(error => console.error('Error:', error));
```

---

### Python con archivo CSV

```python
import requests

# Subir archivo CSV
with open('curva_luz.csv', 'rb') as f:
    files = {'file': f}
    response = requests.post(
        'http://localhost:8000/predict',
        files=files
    )

result = response.json()

# Mostrar resultados
print(f"🌌 Predicción: {result['prediction_class']}")
print(f"🎯 Confianza: {result['confidence']:.2%}")

if result['suggested_period_days']:
    print(f"🔄 Periodo: {result['suggested_period_days']:.2f} días")

# Mostrar tránsitos detectados
print(f"\n🔍 Tránsitos detectados: {len(result['transit_windows'])}")
for i, transit in enumerate(result['transit_windows'], 1):
    print(f"  Tránsito {i}:")
    print(f"    Inicio: {transit['start_time']:.2f} días")
    print(f"    Fin: {transit['end_time']:.2f} días")
    print(f"    Profundidad: {transit['depth']*100:.3f}%")
```

---

### cURL con archivo CSV

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: multipart/form-data" \
  -F "file=@curva_luz.csv" \
  | jq '.'
```

---

### R

```r
library(httr)
library(jsonlite)

# Preparar datos
data <- list(
  time = c(0.0, 0.02, 0.04, 0.06, 0.08),
  flux = c(1.0, 0.998, 0.995, 0.998, 1.0)
)

# Hacer request
response <- POST(
  "http://localhost:8000/predict",
  body = data,
  encode = "json"
)

# Procesar respuesta
result <- content(response, "parsed")

cat("Predicción:", result$prediction_class, "\n")
cat("Confianza:", sprintf("%.1f%%", result$confidence * 100), "\n")
```

---

## ⚠️ Manejo de Errores

### Error 400: Datos Inválidos

**Causa:** Los datos de entrada no cumplen con los requisitos.

**Ejemplo de Respuesta:**
```json
{
  "detail": "time y flux deben tener la misma longitud"
}
```

**Soluciones:**
- Verificar que `time` y `flux` tengan el mismo número de elementos
- Asegurar que ambos arrays tengan al menos 10 puntos
- Verificar que los valores sean numéricos válidos

---

### Error 422: Validación Fallida

**Causa:** Los datos no pasan la validación de Pydantic.

**Ejemplo de Respuesta:**
```json
{
  "detail": [
    {
      "loc": ["body", "time"],
      "msg": "Se requieren al menos 10 puntos de datos",
      "type": "value_error"
    }
  ]
}
```

**Soluciones:**
- Revisar el formato de los datos
- Asegurar que los tipos de datos sean correctos
- Verificar restricciones de longitud mínima

---

### Error 500: Error Interno

**Causa:** Error en el procesamiento o predicción.

**Ejemplo de Respuesta:**
```json
{
  "detail": "Error en preprocesamiento: división por cero"
}
```

**Soluciones:**
- Verificar que los datos no contengan valores NaN o infinitos
- Asegurar que el flujo tenga variación (no todos valores iguales)
- Contactar soporte si el error persiste

---

### Error 503: Modelos No Disponibles

**Causa:** Los modelos de IA no están cargados.

**Ejemplo de Respuesta:**
```json
{
  "detail": "Modelos no disponibles. Verifique que estén entrenados."
}
```

**Soluciones:**
- Entrenar los modelos: `python model/train_model.py`
- Verificar que existan los archivos `model/baseline.pkl` y `model/exohunter_model.h5`
- Reiniciar el servidor API

---

## 💡 Mejores Prácticas

### 1. Normalización de Flujo

Los flujos deben estar normalizados cerca de 1.0:

```python
# Normalizar flujo
flux_normalized = flux / np.median(flux)
```

### 2. Remuestreo para Datos Largos

Para curvas muy largas (>10,000 puntos), considera remuestrear:

```python
from scipy.interpolate import interp1d

# Remuestrear a 3000 puntos
f = interp1d(time, flux, kind='linear')
time_new = np.linspace(time.min(), time.max(), 3000)
flux_new = f(time_new)
```

### 3. Manejo de Gaps

Rellena o elimina gaps en los datos antes de enviar:

```python
# Eliminar NaNs
mask = ~(np.isnan(time) | np.isnan(flux))
time_clean = time[mask]
flux_clean = flux[mask]
```

### 4. Validación Previa

Valida los datos localmente antes de enviar:

```python
assert len(time) == len(flux), "Longitudes no coinciden"
assert len(time) >= 10, "Mínimo 10 puntos requeridos"
assert np.isfinite(time).all(), "time contiene valores inválidos"
assert np.isfinite(flux).all(), "flux contiene valores inválidos"
```

### 5. Batch Processing

Para múltiples curvas, procesa en lote:

```python
import concurrent.futures

def predict_single(time, flux):
    response = requests.post(
        "http://localhost:8000/predict",
        json={"time": time.tolist(), "flux": flux.tolist()}
    )
    return response.json()

# Procesar múltiples curvas en paralelo
with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
    futures = [
        executor.submit(predict_single, t, f)
        for t, f in zip(times_list, fluxes_list)
    ]
    results = [f.result() for f in futures]
```

---

## 📏 Límites y Cuotas

### Límites Técnicos

| Recurso | Límite | Descripción |
|---------|--------|-------------|
| **Tamaño máximo de request** | 100 MB | Tamaño total del body |
| **Puntos de datos máximos** | 50,000 | Longitud de arrays time/flux |
| **Puntos de datos mínimos** | 10 | Requerido para predicción |
| **Timeout de request** | 30 segundos | Tiempo máximo de procesamiento |
| **Archivo CSV máximo** | 50 MB | Tamaño de archivo subido |

### Límites Recomendados

Para mejor rendimiento:

- **1,000 - 5,000 puntos**: Óptimo para predicción rápida
- **< 1 segundo**: Tiempo de respuesta típico
- **< 100 requests/segundo**: Para uso en producción sin throttling

### Sin Límites de Tasa (Rate Limiting)

**Versión actual:** No hay límites de tasa implementados.

> **Nota:** Para despliegues en producción, se recomienda implementar rate limiting mediante nginx, API Gateway, o middleware de FastAPI.

---

## 🔗 Recursos Adicionales

### Documentación Interactiva

Una vez que el servidor esté corriendo, accede a:

- **Swagger UI**: [http://localhost:8000/docs](http://localhost:8000/docs)
  - Interfaz interactiva para probar endpoints
  - Documentación generada automáticamente
  - Permite ejecutar requests desde el navegador

- **ReDoc**: [http://localhost:8000/redoc](http://localhost:8000/redoc)
  - Documentación alternativa con mejor diseño
  - Más fácil de leer y navegar
  - Ideal para referencia rápida

### OpenAPI Schema

Obtén el schema OpenAPI completo en JSON:

```bash
curl http://localhost:8000/openapi.json
```

Esto te permite:
- Generar clientes en cualquier lenguaje
- Importar en Postman/Insomnia
- Validar contratos de API

---

## 📞 Soporte

Si encuentras problemas o tienes preguntas:

1. **Revisa los logs del servidor:**
   ```bash
   # Los logs muestran información detallada de errores
   cd api && uvicorn main:app --host 0.0.0.0 --port 8000
   ```

2. **Verifica el estado del servicio:**
   ```bash
   curl http://localhost:8000/health
   ```

3. **Consulta la documentación interactiva:**
   - [http://localhost:8000/docs](http://localhost:8000/docs)

4. **Abre un Issue en GitHub** con:
   - Descripción del problema
   - Request completo que causa el error
   - Respuesta de error recibida
   - Logs del servidor

---

## 🔄 Changelog de la API

### v1.0.0 (2025-10-05)

**Lanzamiento Inicial:**
- ✅ Endpoint `/predict` con soporte JSON y CSV
- ✅ Endpoint `/health` para monitoreo
- ✅ Endpoint `/models/info` para información de modelos
- ✅ Integración de modelos RandomForest y CNN
- ✅ Detección de tránsitos con algoritmo BLS
- ✅ Análisis de características con Lightkurve
- ✅ Explicaciones en español de predicciones
- ✅ Documentación Swagger y ReDoc

---

<div align="center">

**¿Preguntas? ¿Sugerencias?** Abre un issue en GitHub

**Desarrollado con ❤️ para NASA Space Apps Challenge 2025**

[⬆ Volver arriba](#-documentación-de-la-api-de-exohunter)

</div>
