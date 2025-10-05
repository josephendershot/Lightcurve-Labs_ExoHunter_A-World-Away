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
-  [¿Qué hace ExoHunter?](#-que-hace-exohunter)
- [Objetivos](#-objetivos)
- [¿Qué desarrolló?](#-que-desarrollo)
- [¿Cómo aborda el desafío?](#-como-abordo-el-desafio)
- [¿Por qué es importante?](#-por-que-es-importante)
- [Usuarios y Historias](#-usuario-historia)
- [¿Qué hace exactamente?](#-que-hace-exactamente)
- [¿Cómo funciona?](#-como-funciona)
- [¿Qué beneficios tiene?](#-que-beneficios-tiene)
- [¿Qué herramientas, lenguajes de codificación, hardware o software utilizaste?](#-herramientas)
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
- [Entregables](#-Entregables)
- [Uso de Herramientas de Inteligencia Artificial](#-uso-de-herramientas-de-inteligencia-artificial)
  

---

## 🌟 Descripción General

**ExoHunter** es una aplicación web científica desarrollada para el **NASA Space Apps Challenge 2025**, diseñada para detectar tránsitos de exoplanetas en curvas de luz astronómicas mediante Inteligencia Artificial. El sistema integra dos modelos de aprendizaje automático (CNN 1D y RandomForest) con una interfaz de visualización interactiva para facilitar el descubrimiento de exoplanetas.

### ¿Qué hace ExoHunter?

ExoHunter analiza **curvas de luz** - gráficos que muestran cómo cambia el brillo de una estrella con el tiempo. Cuando un planeta pasa frente a su estrella (un evento llamado "tránsito"), el brillo disminuye ligeramente. ExoHunter detecta estos patrones automáticamente usando inteligencia artificial entrenada con **datos reales** de las misiones Kepler y TESS de la NASA.

## 🎯 Objetivos

- **Automatización:** detectar exoplanetas sin intervención manual.  
- **Interpretabilidad:** mostrar cómo el modelo identifica candidatos con métricas y visualizaciones.  
- **Educación:** aprender sobre métodos de detección y parámetros de exoplanetas.

### **¿Qué desarrolló?**

Desarrollamos una plataforma web interactiva y completa que consta de tres componentes principales:

* **🤖 Verificador de Exoplanetas con IA:** El núcleo de ExoHunter. Es una herramienta que permite a los usuarios subir datos de curvas de luz y obtener una clasificación instantánea (Confirmado, Candidato o Falso Positivo) mediante dos modelos de Machine Learning: un `RandomForest` de alta velocidad y una `Red Neuronal Convolucional (CNN 1D)` para análisis de patrones.
* **🔬 Herramienta de Análisis Avanzado:** Un visualizador interactivo que permite explorar en detalle las curvas de luz, aplicar el algoritmo BLS para detectar períodos orbitales, generar curvas plegadas por fase y analizar las características del tránsito.
* **🌍 Explorador de la Base de Datos de la NASA:** Una interfaz para buscar y filtrar exoplanetas confirmados y candidatos directamente desde el Archivo de Exoplanetas de la NASA, permitiendo la exploración de descubrimientos existentes.

Todo esto está construido sobre una arquitectura moderna con un frontend en `Streamlit` y un backend de alto rendimiento con `FastAPI`.

### **¿Cómo aborda el desafío?**

El desafío "A World Away" pide soluciones innovadoras para identificar exoplanetas en los datos de la NASA. ExoHunter aborda esto de la siguiente manera:

1.  **Automatización:** Reemplazamos el lento y laborioso proceso de inspección visual de curvas de luz con una clasificación por IA que tarda milisegundos. Esto permite analizar miles de estrellas en el tiempo que a un humano le tomaría analizar unas pocas.
2.  **Precisión:** Entrenamos nuestros modelos utilizando el vasto catálogo de datos abiertos de la NASA (específicamente los Kepler Objects of Interest - KOIs). Esto permite que la IA aprenda de miles de ejemplos reales de tránsitos y falsos positivos, aumentando la probabilidad de encontrar señales débiles y correctas.
3.  **Accesibilidad:** Al empaquetar algoritmos complejos en una interfaz web simple e intuitiva, eliminamos la barrera técnica. Ya no se necesita ser un experto en programación o astrofísica para participar en el análisis de datos; cualquier persona con curiosidad puede contribuir.

### **¿Por qué es importante?**

La importancia de ExoHunter radica en su capacidad para **acelerar y democratizar el descubrimiento científico**.

* **Para la Ciencia:** Ofrece a los investigadores una herramienta poderosa para filtrar rápidamente los candidatos más prometedores de enormes conjuntos de datos, optimizando el uso de tiempo y recursos para observaciones de seguimiento.
* **Para la Educación:** Sirve como un recurso educativo interactivo, permitiendo a los estudiantes experimentar con datos astronómicos reales y comprender de manera práctica cómo se descubren nuevos mundos.
* **Para el Público:** Fomenta la **ciencia ciudadana**, empoderando a astrónomos aficionados y al público en general para que participen activamente en la búsqueda de exoplanetas, potencialmente contribuyendo a descubrimientos significativos.

## 👤 Usuarios y Historias

**Perfiles:**

1. Investigador amateur: para filtrar y probar modelos con datos reales.  
2. Educador / estudiante: explorar datasets y visualizar detección de exoplanetas.  
3. Público general curioso: interactuar con gráficos y predicciones sin conocimientos de ML.

**Historias MVP:**

- Como usuario, quiero **cargar un dataset** y **ver curvas de luz**.  
- Como usuario, quiero **visualizar predicciones** del modelo en nuevos datos.  
- Como educador, quiero **explicaciones de métricas y parámetros** para enseñar sobre detección de exoplanetas.

---

### ## ¿Qué hace exactamente?

**ExoHunter** es una plataforma web diseñada para ser un "cazador de planetas" inteligente. En concreto, toma datos brutos que miden el brillo de una estrella a lo largo del tiempo (conocidos como "curvas de luz") y los analiza para **detectar la diminuta y periódica sombra que un planeta crea al pasar frente a su estrella**.

El sistema clasifica automáticamente cada curva de luz en una de tres categorías:
* ✅ **Confirmado:** La señal es muy fuerte y consistente con un tránsito planetario.
* 🟡 **Candidato:** Hay una señal interesante, pero podría requerir más datos o análisis.
* ❌ **Falso Positivo:** La señal fue causada por otro evento, como ruido del sensor o un sistema de estrellas binarias.

En esencia, automatiza el primer y más tedioso paso del proceso de descubrimiento de exoplanetas.

---

### ## ¿Cómo funciona?

El funcionamiento combina una interfaz de usuario sencilla con un potente motor de Inteligencia Artificial en el backend.

1.  **Entrada de Datos:** El usuario accede a nuestra aplicación web (construida con Streamlit) y sube un archivo (CSV o JSON) que contiene los datos de tiempo y flujo (brillo) de una estrella.
2.  **Comunicación API:** El frontend envía estos datos a nuestro backend, una API de alto rendimiento (construida con FastAPI).
3.  **Preprocesamiento:** El backend limpia y normaliza los datos para prepararlos para el análisis. Luego, utiliza algoritmos como el **Box Least Squares (BLS)** para encontrar el período más probable de cualquier señal repetitiva.
4.  **Predicción con IA:** Los datos procesados se entregan a nuestros dos modelos de Machine Learning:
    * Un modelo **RandomForest** que analiza características estadísticas (duración, profundidad, etc.).
    * Una **Red Neuronal Convolucional (CNN)** que analiza la forma visual de la curva de luz.
5.  **Resultado Final:** Los modelos emiten una predicción con un porcentaje de confianza. El backend empaqueta este resultado y lo envía de vuelta al frontend, donde se le presenta al usuario con visualizaciones interactivas de la curva de luz y el tránsito detectado.

Nuestros modelos fueron entrenados con miles de ejemplos del **catálogo de datos abiertos de la NASA**, específicamente de las misiones Kepler y TESS.



[Image of a simplified web application architecture diagram]


---

### ## ¿Qué beneficios tiene?

Los beneficios de ExoHunter se centran en tres áreas clave:

* **🚀 Velocidad y Eficiencia:** Automatiza una tarea que tradicionalmente requiere horas de análisis humano por cada estrella. Nuestra plataforma puede evaluar una curva de luz en menos de un segundo, permitiendo el análisis a una escala masiva.
* **🌍 Accesibilidad:** Simplifica un proceso científico complejo en una herramienta fácil de usar. Esto **democratiza el descubrimiento**, permitiendo que estudiantes, educadores y astrónomos aficionados (científicos ciudadanos) participen en la caza de exoplanetas sin necesidad de conocimientos técnicos avanzados.
* **🎯 Precisión Mejorada:** Al combinar dos tipos diferentes de modelos de IA, el sistema puede capturar una gama más amplia de señales y patrones, reduciendo la probabilidad de pasar por alto un descubrimiento potencial o clasificar incorrectamente el ruido.

---

### ## ¿Qué esperas lograr?

Nuestro objetivo principal es **acelerar el ritmo del descubrimiento de exoplanetas**. Esperamos que ExoHunter evolucione de un proyecto de hackathon a una plataforma viva y robusta que sirva a tres propósitos:

1.  **Ser una herramienta útil para la comunidad científica**, ayudando a los investigadores a filtrar rápidamente los datos de misiones actuales y futuras.
2.  **Convertirse en un recurso educativo** para inspirar a la próxima generación de científicos y exploradores espaciales.
3.  **Crear una comunidad de ciencia ciudadana**, donde cualquier persona pueda contribuir a la búsqueda de nuevos mundos, haciendo de la exploración espacial un esfuerzo más colaborativo.

---

### ## ¿Qué herramientas, lenguajes de codificación, hardware o software utilizaste?

El proyecto fue desarrollado enteramente con software de código abierto. No se requirió ningún hardware especializado.

* **Lenguaje de Programación:** Python (3.9+)
* **Machine Learning y Ciencia de Datos:**
    * **TensorFlow:** Para construir y entrenar nuestro modelo de Red Neuronal Convolucional (CNN 1D).
    * **Scikit-learn:** Para nuestro modelo principal RandomForest y para utilidades de preprocesamiento.
    * **Pandas & NumPy:** Para la manipulación y el análisis de datos numéricos.
    * **Astropy & Lightkurve:** Librerías especializadas en astronomía para manejar datos de curvas de luz y ejecutar algoritmos como el BLS.
* **Desarrollo Web (Backend & Frontend):**
    * **FastAPI:** Para construir nuestra API REST, por su increíble velocidad y facilidad de uso.
    * **Streamlit:** Para crear el frontend interactivo de la aplicación web de forma rápida.
    * **Uvicorn:** Como el servidor ASGI que ejecuta nuestra API.
* **Visualización de Datos:**
    * **Plotly:** Para generar los gráficos interactivos y dinámicos de las curvas de luz.
* **Fuentes de Datos:**
    * **NASA Exoplanet Archive, TESS TOI Catalog, MAST:** Para obtener los datos de entrenamiento y para la funcionalidad de búsqueda en la aplicación.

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
## 🚀 Entregables

Repo GitHub público con README y ejemplos de uso.

Modelos entrenados guardados (.h5 / pickle).

Capturas de pantalla / PNG de curvas y resultados.

PDF resumen de flujo de trabajo y métricas.

Video demo de 2–3 min.

---

## 🤝 Contribución

Ana Zubieta – ciencia de datos, preprocesamiento, entrenamiento de modelos y métricas.
Christophe Hanin – UI Streamlit, visualización, export, contenido educativo.
Juntos – pruebas finales, documentación, video demo, repo público.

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

## 🤖 Uso de Herramientas de Inteligencia Artificial

### ¿Utilizaste herramientas y software de inteligencia artificial para preparar tu proyecto?

**Sí.** Este proyecto utilizó herramientas de inteligencia artificial de las siguientes maneras:

#### 🤖 Asistencia en Desarrollo con Replit Agent

El desarrollo de ExoHunter fue asistido por **Replit Agent**, una herramienta de IA que ayudó en las siguientes áreas:

1. **Código y Arquitectura:**
   - **Generación de código base**: Replit Agent asistió en la creación de la estructura del proyecto, configuración de FastAPI, y componentes de Streamlit
   - **Debugging y optimización**: Ayudó a identificar y corregir errores en el código
   - **Integración de APIs**: Facilitó la conexión con NASA Exoplanet Archive TAP y MAST
   - **Reconocimiento**: Todo el código incluye comentarios en español indicando la funcionalidad. Los commits de git registran las contribuciones asistidas por IA

2. **Documentación:**
   - **Generación de documentación técnica**: README.md, API_DOCS.md, replit.md y DATA_SOURCES.md fueron creados con asistencia de IA
   - **Traducción al español**: Toda la interfaz y documentación fue traducida y validada con IA
   - **Reconocimiento**: Los archivos de documentación incluyen metadatos que reconocen el uso de IA generativa en su creación

3. **Datos y Análisis:**
   - **Scripts de descarga**: Los scripts para obtener datos de NASA fueron desarrollados con asistencia de IA
   - **Preprocesamiento**: Funciones de normalización, detrending y análisis BLS fueron optimizadas con IA
   - **Reconocimiento**: Los scripts incluyen comentarios que documentan el uso de herramientas de IA

#### 🧠 Modelos de Machine Learning del Proyecto

El proyecto **ExoHunter** en sí mismo es una aplicación de IA que utiliza:

- **RandomForest** (scikit-learn): Modelo entrenado con 9,564 KOIs reales de NASA
- **CNN 1D** (TensorFlow): Red neuronal convolucional para análisis de patrones en curvas de luz

Estos modelos fueron entrenados con **datos reales** de las misiones Kepler, TESS y K2 de la NASA (no son contenido generado por IA).


#### 🔍 Transparencia Total

Este proyecto fue desarrollado con **transparencia total** sobre el uso de IA:

- Todo el código asistido por IA está claramente documentado
- Los datos científicos son 100% reales de fuentes oficiales de la NASA
- La documentación reconoce explícitamente el uso de herramientas de IA generativa
- El repositorio git mantiene un historial completo de todas las contribuciones

**Herramienta principal utilizada:** Replit Agent (Claude AI) para asistencia en desarrollo, debugging y documentación.

---

<div align="center">

**⭐ Si te gusta este proyecto, danos una estrella en GitHub ⭐**

**Desarrollado con ❤️ para NASA Space Apps Challenge 2025**

[⬆ Volver arriba](#-exohunter---sistema-de-detección-de-exoplanetas-con-ia)

</div>
