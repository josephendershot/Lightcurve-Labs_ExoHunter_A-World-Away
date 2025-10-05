# ExoHunter - Sistema de Detección de Exoplanetas con IA

## Visión General

ExoHunter es una aplicación web científica desarrollada para el **NASA Space Apps Challenge 2025**, diseñada para detectar tránsitos de exoplanetas en curvas de luz astronómicas mediante Inteligencia Artificial. Integra dos modelos de aprendizaje automático (CNN 1D y RandomForest) con una interfaz de visualización interactiva para facilitar el descubrimiento de exoplanetas.

### Objetivos del Proyecto

- ✅ **Democratizar el acceso** a herramientas de detección de exoplanetas
- ✅ **Usar datos reales** de NASA (Kepler, TESS, K2) - **Sin datos simulados ni mocks**
- ✅ **Proporcionar análisis científico** con métricas astronómicas precisas
- ✅ **Facilitar la exploración** de 21,271 objetos de exoplanetas confirmados y candidatos

### Capacidades Principales

El sistema ofrece **4 funcionalidades principales**:
1.  **🤖 Verificador de Exoplanetas con IA**: Clasificación automática de curvas de luz en Confirmado/Candidato/Falso Positivo
2.  **🔬 Análisis de Curvas de Luz**: Visualizaciones avanzadas con detección de tránsitos, curvas plegadas y métricas
3.  **🌍 Búsqueda de Exoplanetas NASA**: Exploración de base de datos con mapas estelares interactivos 2D
4.  **📊 Gestión de Datos Multi-fuente**: Acceso a múltiples datasets astronómicos (Kepler KOI, TESS TOI, K2)

## Preferencias del Usuario

### Estilo de Comunicación

- **Lenguaje simple y cotidiano**: Explicaciones claras sin jerga técnica excesiva
- **Tono directo y claro**: Comunicación eficiente y concisa

### Código y Documentación

- **Comentarios en español**: Todo el código debe tener comentarios en español
- **Tono claro y directo**: Con toques de humor inteligente cuando sea apropiado
- **Poesía en UI**: Bienvenida en descripciones de interfaz, pero evitar en secciones críticas de código
- **Interfaz completamente en español**: Todos los textos visibles para el usuario deben estar en español

### Datos

- **Solo datos reales de NASA**: Prohibido usar datos simulados, mocks o placeholders en rutas de producción
- **NASA TAP como fuente primaria**: Usar la API moderna de NASA (nph-nstedAPI está deprecado desde Nov 2023)
- **Autenticidad**: Priorizar datos auténticos > web search > conocimiento interno

## Arquitectura del Sistema

ExoHunter emplea una arquitectura de microservicios, optimizada para despliegue en Replit, separando las responsabilidades de frontend y backend.

### Arquitectura de Frontend

-   **Framework**: Streamlit, elegido por su prototipado rápido, integración nativa con bibliotecas científicas (NumPy, Pandas, Plotly) y gestión de estado incorporada.
-   **Patrones de diseño**: Interfaz de pestañas para diferentes flujos de trabajo (Verificador IA, Análisis de Curvas de Luz, Búsqueda NASA, Gestión de Datos), sidebar para filtros y gestión de estado de sesión con `st.session_state`.
-   **Bibliotecas de visualización**: Plotly para gráficos interactivos de series temporales y curvas plegadas por fase, JavaScript personalizado para animaciones inmersivas y mapas estelares 2D con coordenadas RA/DEC.
-   **Archivo principal**: `webapp/app.py`.

### Arquitectura de Backend

-   **Framework**: FastAPI, seleccionado por su alto rendimiento asíncrono, documentación OpenAPI automática, validación de datos con Pydantic y soporte nativo para async/await.
-   **Servicio de modelos**: Carga lazy y cacheo en memoria de modelos de ML para requests de predicción concurrentes eficientes.
-   **Endpoints principales**:
    -   `POST /predict`: Acepta datos de curvas de luz (CSV o JSON) y retorna predicciones de tránsitos con scores de confianza y análisis astronómico completo.
    -   `GET /health`: Estado del servicio y modelos.
    -   `GET /models/info`: Información detallada de modelos.
-   **Archivo principal**: `api/main.py`.

### Arquitectura de Machine Learning

-   **Sistema de clasificación**: Clasificación multiclase en CONFIRMED (Confirmado), CANDIDATE (Candidato) y FALSE POSITIVE (Falso Positivo).
-   **Modelo 1: RandomForest**:
    -   **Performance**: 83.7% Accuracy, 0.86 Precision, 0.81 Recall, 0.83 F1-Score.
    -   **Datos de entrenamiento**: 9,564 KOIs reales (Kepler Objects of Interest) del NASA Exoplanet Archive.
    -   **Características**: `koi_period`, `koi_duration`, `koi_depth`, `koi_prad`, `koi_model_snr`, `koi_score`.
    -   **Ventajas**: Altamente interpretable, rápido, robusto ante datos ruidosos, sin normalización compleja.
-   **Modelo 2: CNN 1D (Experimental)**:
    -   **Arquitectura**: Múltiples capas Conv1D y MaxPooling1D con activaciones ReLU y salida Softmax.
    -   **Propósito**: Demuestra un enfoque Deep Learning para análisis de patrones en curvas, complementario a RandomForest.
    -   **Limitación**: Actualmente depende de datos sintéticos para entrenamiento, afectando el rendimiento en producción.
-   **Pipeline de entrenamiento**: Usa `model/train_model.py` para cargar datos reales de Kepler, preprocesar (normalización, detrending, remuestreo), entrenar ambos modelos y exportar artefactos.
-   **Utilidades de preprocesamiento**: `utils/preprocess.py` para funciones básicas (normalizar, detrend, remuestrear) y `utils/lightkurve_preprocess.py` para análisis avanzado (detección BLS de tránsitos, plegado de curvas).

### Sistema de Generación de Datos

-   **Script**: `data/generate_synthetic.py`
-   **Propósito**: Generar curvas de luz sintéticas para entrenamiento inicial y balanceo de datasets cuando hay escasez de datos reales.
-   **Nota**: Los datos sintéticos *no* se usan en producción, solo para entrenamiento.

### Arquitectura de Despliegue

-   Optimizado para Replit con enfoque de microservicios: Backend FastAPI en puerto 8000 y frontend Streamlit en puerto 5000.
-   El script `run_demo.sh` automatiza la instalación de dependencias, generación de datos, entrenamiento de modelos e inicio de servicios.

## Dependencias Externas

### Bibliotecas Científicas Core

-   **numpy**: Operaciones numéricas de alto rendimiento.
-   **pandas**: Manipulación y análisis de datos tabulares.
-   **scipy**: Procesamiento de señales, filtros, estadística.
-   **astropy**: Utilidades astronómicas, algoritmo BLS.

### Stack de Machine Learning

-   **tensorflow**: Framework de deep learning para CNN 1D.
-   **scikit-learn**: RandomForest, métricas, preprocesamiento.
-   **joblib**: Serialización eficiente de modelos.

### Stack de Framework Web

-   **fastapi**: Framework backend API.
-   **uvicorn**: Servidor ASGI de alto rendimiento.
-   **streamlit**: Framework frontend interactivo.
-   **python-multipart**: Soporte para subida de archivos.
-   **pydantic**: Validación de datos y schemas.

### Visualización e Integración HTTP

-   **plotly**: Gráficos interactivos.
-   **lightkurve**: Análisis de curvas de luz estándar NASA, BLS.
-   **requests**: Cliente HTTP para APIs externas.

### Fuentes de Datos

-   **NASA Exoplanet Archive TAP**: Consultas ADQL para datos tabulares (fuente primaria).
-   **MAST Archive (via Lightkurve)**: Curvas de luz completas de Kepler y TESS.
-   **Kepler KOIs**: 9,564 KOIs procesados de `nasa_kepler/kepler_kois_processed.csv`.
-   **TESS TOIs**: 7,703 TOIs de `tess_toi/toi_all.csv`.
-   **K2 Planets**: 4,004 planetas K2 de `k2_data/k2_planets.csv`.