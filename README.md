# 🌌 ExoHunter - Sistema de Detección de Exoplanetas con IA

<div align="center">

![ExoHunter](https://img.shields.io/badge/ExoHunter-v1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.11+-green)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.x-orange)
![NASA](https://img.shields.io/badge/NASA-Space%20Apps%202025-red)

**Detecta exoplanetas en tránsito usando Inteligencia Artificial**

[Características](#-características-principales) •
[Instalación](#-instalación) •
[Uso](#-guía-de-uso) •
[Documentación](#-documentación) •
[API](#-api)

</div>

---

## 📋 Tabla de Contenidos

- [Descripción General](#-descripción-general)
- [Características Principales](#-características-principales)
- [Tecnologías Utilizadas](#️-tecnologías-utilizadas)
- [Arquitectura del Sistema](#️-arquitectura-del-sistema)
- [Instalación](#-instalación)
- [Guía de Uso](#-guía-de-uso)
- [Modelos de IA](#-modelos-de-ia)
- [Fuentes de Datos](#-fuentes-de-datos)
- [API](#-api)
- [Estructura del Proyecto](#-estructura-del-proyecto)
- [Contribuir](#-contribuir)

---

## 🌟 Descripción General

**ExoHunter** es una aplicación web científica desarrollada para el **NASA Space Apps Challenge 2025**, diseñada para detectar tránsitos de exoplanetas en curvas de luz astronómicas mediante Inteligencia Artificial. El sistema integra dos modelos de aprendizaje automático (CNN 1D y RandomForest) con una interfaz de visualización interactiva para facilitar el descubrimiento de exoplanetas.

### ¿Qué hace ExoHunter?

ExoHunter analiza **curvas de luz** - gráficos que muestran cómo cambia el brillo de una estrella con el tiempo. Cuando un planeta pasa frente a su estrella (un evento llamado "tránsito"), el brillo disminuye ligeramente. ExoHunter detecta estos patrones automáticamente usando inteligencia artificial entrenada con **datos reales** de las misiones Kepler y TESS de la NASA.

---

## ✨ Características Principales

### 🤖 Verificador de Exoplanetas con IA
- **Clasificación automática** de curvas de luz en 3 categorías:
  - ✅ **Confirmado**: Exoplaneta detectado con alta confianza
  - 🟡 **Candidato**: Posible exoplaneta que requiere más datos
  - ❌ **Falso Positivo**: No es un exoplaneta (binaria eclipsante, ruido, etc.)
- **Detección de periodo orbital** usando algoritmo BLS (Box Least Squares)
- **Probabilidades por clase** con visualización interactiva
- **Análisis de características físicas** (radio, periodo, profundidad de tránsito)

### 🔬 Análisis Avanzado de Curvas de Luz
- **Visualización interactiva** con Plotly
- **Detección automática de ventanas de tránsito**
- **Curvas plegadas por fase** para análisis periódico
- **Gráficos de importancia de características** del modelo
- **Exportación de resultados** en JSON y PDF

### 🌍 Búsqueda de Exoplanetas NASA
- **Búsqueda por parámetros físicos**:
  - Periodo orbital (días)
  - Radio planetario (radios terrestres)
  - Distancia del sistema (parsecs)
  - Temperatura de equilibrio (Kelvin)
- **Visualización de mapas estelares** interactivos 2D con coordenadas RA/DEC
- **Exploración de exoplanetas destacados** con datos reales de la NASA
- **Tablas detalladas** con todas las características planetarias

### 📊 Gestión de Datos Multi-fuente
Acceso a múltiples fuentes de datos astronómicos:

| Fuente | Tipo | Actualización | Uso Principal |
|--------|------|---------------|---------------|
| **Kepler KOIs** | Tabular | Estática | 9,564 objetos |
| **TESS TOIs** | Tabular | En vivo | 7,703 objetos |
| **K2 Planets** | Tabular | Estática | 4,004 objetos |
| **MAST (Lightkurve)** | Curvas de luz | En vivo | Análisis avanzado |

**Total: 21,271 objetos astronómicos disponibles**

---

## 🛠️ Tecnologías Utilizadas

### Machine Learning & Ciencia de Datos
- **TensorFlow 2.x** - Red neuronal convolucional (CNN 1D)
- **scikit-learn** - RandomForest y utilidades ML
- **NumPy** - Operaciones numéricas de alto rendimiento
- **Pandas** - Manipulación y análisis de datos
- **Scipy** - Procesamiento de señales
- **Astropy** - Utilidades astronómicas (algoritmo BLS)

### Web Framework
- **Streamlit** - Frontend interactivo
- **FastAPI** - Backend API de alto rendimiento
- **Uvicorn** - Servidor ASGI
- **Plotly** - Visualizaciones interactivas

### Datos Astronómicos
- **Lightkurve** - Análisis de curvas de luz estándar NASA
- **NASA TAP** - Consultas ADQL en vivo
- **NASA Exoplanet Archive** - Datos confirmados de exoplanetas

---

## 🏗️ Arquitectura del Sistema

```
┌─────────────────────────────────────────────────────┐
│                   FRONTEND                          │
│              (Streamlit Web App)                    │
│                                                     │
│  ┌───────────────┐  ┌────────────────────────┐   │
│  │ Verificador IA │  │ Análisis Curva de Luz │   │
│  └───────────────┘  └────────────────────────┘   │
│  ┌───────────────┐  ┌────────────────────────┐   │
│  │ Búsqueda NASA │  │  Gestión de Datos      │   │
│  └───────────────┘  └────────────────────────┘   │
└─────────────────────────────────────────────────────┘
                        │
                        │ HTTP/JSON
                        ▼
┌─────────────────────────────────────────────────────┐
│                 BACKEND API                         │
│                 (FastAPI)                           │
│                                                     │
│  ┌─────────────────────────────────────────────┐  │
│  │  POST /predict                              │  │
│  │  - Acepta CSV/JSON con curvas de luz       │  │
│  │  - Retorna predicción + métricas           │  │
│  └─────────────────────────────────────────────┘  │
│                                                     │
│  ┌─────────────────────────────────────────────┐  │
│  │  Modelos de IA (cargados en memoria)       │  │
│  │  - RandomForest (primario, 83.7% accuracy) │  │
│  │  - CNN 1D (experimental)                    │  │
│  └─────────────────────────────────────────────┘  │
└─────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────┐
│             FUENTES DE DATOS                        │
│                                                     │
│  • NASA Exoplanet Archive (9,564 KOIs)            │
│  • TESS TOI Table (7,703 objetos)                 │
│  • K2 Planets & Candidates (4,004 objetos)        │
│  • MAST Archive (via Lightkurve)                  │
└─────────────────────────────────────────────────────┘
```

---

## 📥 Instalación

### Opción 1: Demo Automática (Recomendado)

```bash
# Clona el repositorio
git clone https://github.com/tu-usuario/exohunter.git
cd exohunter

# Ejecuta el script de demo automático
bash run_demo.sh

# Para demo rápida (menos datos, más rápido)
bash run_demo.sh --quick
```

Esto hará automáticamente:
- ✅ Instalar todas las dependencias
- ✅ Generar datos sintéticos de entrenamiento
- ✅ Entrenar los modelos de IA
- ✅ Iniciar el backend y frontend
- ✅ Abrir la aplicación en tu navegador

### Opción 2: Instalación Manual

```bash
# 1. Instalar dependencias
pip install -r requirements.txt

# 2. Descargar datos reales de NASA (opcional)
python data/download_all_sources.py

# 3. Generar datos sintéticos y entrenar modelos
python data/generate_synthetic.py
python model/train_model.py

# 4. Iniciar backend
cd api && uvicorn main:app --host 0.0.0.0 --port 8000 &

# 5. Iniciar frontend
cd webapp && streamlit run app.py --server.port 5000
```

### Opción 3: En Replit

1. **Fork** este proyecto en Replit
2. Haz clic en **Run**
3. ¡Todo se configura automáticamente!

---

## 🚀 Guía de Uso

### Inicio Rápido

La aplicación tiene 4 pestañas principales:

#### 1️⃣ **Verificador de Exoplanetas (IA)**

El modo más rápido para analizar curvas de luz.

**Pasos:**
1. Selecciona **"Subir archivo"**
2. Carga un archivo CSV con columnas `time,flux`
3. (Opcional) Ingresa periodo orbital si lo conoces
4. Haz clic en **"🚀 Clasificar"**
5. ¡Ve los resultados instantáneamente!

**Formato CSV requerido:**
```csv
time,flux
0.0,1.0002
0.02,0.9998
0.04,0.9995
...
```

**Resultado:**
- ✅ Clasificación (Confirmado/Candidato/Falso Positivo)
- 📊 Probabilidades por clase
- 🎯 Confianza de la predicción
- 📈 Visualización de la curva de luz
- 🔍 Periodo orbital detectado (si aplica)

#### 2️⃣ **Analizar Curva de Luz**

Análisis completo con visualizaciones detalladas.

**Modos de entrada:**
- **📁 Subir archivo CSV**: Carga tus propios datos
- **📊 Datos de demostración**: Usa curvas de ejemplo (Kepler-62e, Kepler-22b, etc.)
- **✏️ Entrada manual**: Ingresa datos manualmente

**Análisis incluye:**
- Curva de luz con tránsitos marcados
- Curva plegada por fase
- Importancia de características
- Detección de ventanas de tránsito
- Exportación de resultados (JSON/PDF)

#### 3️⃣ **Buscar Exoplanetas NASA**

Explora la base de datos NASA de exoplanetas confirmados.

**Búsqueda por Especificaciones:**
1. Ajusta filtros:
   - **Periodo Orbital**: 1-365 días
   - **Radio del Planeta**: 0.5-2.0 R⊕ (zona habitable)
   - **Distancia**: 10-100 parsecs
2. Haz clic en **"🔍 Buscar"**
3. Explora resultados en:
   - **Mapa Estelar** interactivo 2D
   - **Tabla detallada** con todos los parámetros

**Explorar Top Exoplanetas:**
- Ve exoplanetas destacados preseleccionados
- Sistema solar en miniatura para cada uno
- Datos completos de órbita y características

#### 4️⃣ **Gestión de Datos**

Descarga y explora diferentes fuentes de datos.

**Fuentes disponibles:**
- **Kepler KOIs**: 9,564 objetos de la misión Kepler
- **TESS TOIs**: 7,703 objetos de la misión TESS
- **K2 Planets**: 4,004 objetos de la misión K2
- **MAST (Lightkurve)**: Curvas de luz reales en vivo

**Usar los datos:**
```bash
# Descargar todas las fuentes
cd data
python download_all_sources.py
```

---

## 🧠 Modelos de IA

### RandomForest (Modelo Principal) ⭐

**Rendimiento:**
```
Accuracy: 83.7%
Precision: 0.86
Recall: 0.81
F1-Score: 0.83
```

**Características de Entrada:**
1. `koi_period` - Periodo orbital (días)
2. `koi_duration` - Duración del tránsito (horas)
3. `koi_depth` - Profundidad del tránsito (ppm)
4. `koi_prad` - Radio del planeta (radios terrestres)
5. `koi_model_snr` - Relación señal/ruido
6. `koi_score` - Score de confianza (0-1)

**Ventajas:**
- ✅ Entrenado con 9,564 KOIs reales de NASA
- ✅ Muy rápido (< 10ms por predicción)
- ✅ Interpretable (muestra importancia de features)
- ✅ Robusto ante datos ruidosos

### CNN 1D (Modelo Experimental) 🧪

**Arquitectura:**
- 3 capas convolucionales (64, 128, 256 filtros)
- MaxPooling + Dropout
- Capa densa final con softmax

**Uso:**
- Análisis de patrones visuales en curvas
- Demostración de Deep Learning
- Complementario al RandomForest

---

## 📊 Fuentes de Datos

### Datos Integrados

| Fuente | Total | Confirmados | Candidatos | Script |
|--------|-------|-------------|------------|--------|
| **Kepler KOIs** | 9,564 | 2,746 | 1,979 | `download_nasa_data.py` |
| **TESS TOIs** | 7,703 | 684 | 4,679 | `download_toi_data.py` |
| **K2 Planets** | 4,004 | 2,322 | 1,682 | `download_k2_data.py` |
| **TOTAL** | **21,271** | **5,752** | **8,340** | `download_all_sources.py` |

### Descargar Todos los Datos

```bash
cd data
python download_all_sources.py
```

**Documentación completa:** `data/DATA_SOURCES.md`

---

## 🔌 API

### Endpoint Principal

**POST `/predict`**

Predice la presencia de tránsitos de exoplanetas.

**Entrada (JSON):**
```json
{
  "time": [0.0, 0.02, 0.04, ...],
  "flux": [1.0, 0.998, 0.996, ...]
}
```

**Respuesta:**
```json
{
  "prediction": "confirmed",
  "confidence": 0.89,
  "probabilities": {
    "confirmed": 0.89,
    "candidate": 0.08,
    "false_positive": 0.03
  },
  "transit_windows": [
    {
      "start_time": 10.5,
      "end_time": 11.2,
      "depth": 0.003
    }
  ],
  "bls_period": 3.45
}
```

### Otros Endpoints

- `GET /health` - Estado del servidor
- `GET /models/info` - Info de modelos cargados
- `GET /docs` - Documentación Swagger
- `GET /redoc` - Documentación ReDoc

**Ejemplo con Python:**
```python
import requests

data = {
    "time": [0.0, 0.1, 0.2, ...],
    "flux": [1.0, 0.998, 0.995, ...]
}

response = requests.post(
    "http://localhost:8000/predict",
    json=data
)

result = response.json()
print(f"Predicción: {result['prediction']}")
print(f"Confianza: {result['confidence']:.2%}")
```

---

## 📁 Estructura del Proyecto

```
exohunter/
├── api/                          # Backend FastAPI
│   └── main.py                   # API principal
├── webapp/                       # Frontend Streamlit
│   └── app.py                    # Aplicación web
├── utils/                        # Utilidades
│   ├── preprocess.py             # Preprocesamiento
│   ├── lightkurve_preprocess.py  # Lightkurve utils
│   ├── nasa_tap_client.py        # Cliente NASA TAP
│   └── nasa_exoplanet.py         # Búsqueda exoplanetas
├── model/                        # Modelos IA
│   ├── train_model.py            # Entrenamiento
│   ├── exohunter_model.h5        # CNN
│   ├── baseline.pkl              # RandomForest
│   └── metrics.json              # Métricas
├── data/                         # Datos y scripts
│   ├── download_all_sources.py   # Descarga todas las fuentes
│   ├── download_nasa_data.py     # Kepler KOIs
│   ├── download_toi_data.py      # TESS TOIs
│   ├── download_k2_data.py       # K2 planets
│   ├── nasa_kepler/              # Datos Kepler (9,564)
│   ├── tess_toi/                 # Datos TESS (7,703)
│   ├── k2_data/                  # Datos K2 (4,004)
│   └── DATA_SOURCES.md           # Documentación
├── requirements.txt              # Dependencias
├── run_demo.sh                   # Demo automática
└── README.md                     # Este archivo
```

---

## 🤝 Contribuir

¡Las contribuciones son bienvenidas!

### Reportar Bugs

Abre un **Issue** en GitHub con:
- Descripción del bug
- Pasos para reproducir
- Comportamiento esperado vs. actual

### Proponer Features

Abre un **Issue** con etiqueta `enhancement`

### Pull Requests

1. Fork el repositorio
2. Crea una rama: `git checkout -b feature/nueva-caracteristica`
3. Commit: `git commit -m 'Agregar feature'`
4. Push: `git push origin feature/nueva-caracteristica`
5. Abre un Pull Request

---

## 📚 Documentación

- **[DATA_SOURCES.md](data/DATA_SOURCES.md)** - Documentación completa de fuentes de datos
- **[API_DOCS.md](API_DOCS.md)** - Documentación completa de la API REST
- **[API Interactiva](http://localhost:8000/docs)** - Documentación Swagger/ReDoc en vivo
- **[replit.md](replit.md)** - Configuración y arquitectura técnica

---

## 🙏 Agradecimientos

- **NASA** por proporcionar datos abiertos de exoplanetas
- **Misiones Kepler, K2 y TESS** por los descubrimientos
- **Comunidad open-source** por las herramientas increíbles
- **Space Apps Challenge** por inspirar innovación

---

## 📚 Referencias

- [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
- [Lightkurve Documentation](https://docs.lightkurve.org/)
- [Kepler Mission](https://www.nasa.gov/mission_pages/kepler/main/index.html)
- [TESS Mission](https://tess.mit.edu/)
- [Box Least Squares Algorithm](https://docs.astropy.org/en/stable/timeseries/bls.html)

---

<div align="center">

**⭐ Si te gusta este proyecto, danos una estrella en GitHub ⭐**

**Desarrollado con ❤️ para NASA Space Apps Challenge 2025**

[⬆ Volver arriba](#-exohunter---sistema-de-detección-de-exoplanetas-con-ia)

</div>
