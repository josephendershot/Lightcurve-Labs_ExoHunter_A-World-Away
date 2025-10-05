# ExoHunter - Exoplanet Detection System

## Overview
ExoHunter is a scientific web application for the NASA Space Apps Challenge 2025, designed to detect exoplanet transits in astronomical light curves using artificial intelligence. It integrates dual machine learning models (CNN 1D and RandomForest) with an interactive visualization interface to facilitate exoplanet discovery. The system offers four main functionalities: an AI-powered Exoplanet Checker, Light Curve Analysis with immersive visualizations, a search tool for confirmed NASA exoplanets with stellar map visualizations, and a Multi-source Data Management interface for various astronomical datasets. The project aims to democratize access to exoplanet research and is built for rapid deployment on Replit.

## User Preferences
Preferred communication style: Simple, everyday language.

Code and UI comments should be in Spanish with a clear, direct tone and intelligent humor. Poetic touches are welcome in UI descriptions but should be avoided in critical code sections.

## System Architecture

### Frontend Architecture
The frontend is built with **Streamlit** for rapid prototyping and scientific visualization, leveraging its built-in state management and Python data science library integration. Key design patterns include a tabbed interface for different workflows (Exoplanet Checker AI, Análisis, Búsqueda NASA, Gestión de Datos), sidebar navigation, and session state management. Visualizations are powered by **Plotly** for interactive time-series and phase-folded light curves, and custom JavaScript for immersive "travel to exoplanet" animations. It also features interactive 2D stellar maps with RA/DEC coordinates for exoplanet visualization and comprehensive data tables.

### Backend Architecture
The backend uses **FastAPI** for high-performance, asynchronous API endpoints with automatic OpenAPI documentation. It handles model serving by lazy-loading and caching ML models in-memory for efficient, concurrent prediction requests. The core endpoint is `POST /predict`, which accepts light curve data (CSV or JSON) and returns transit predictions with confidence scores.

### Machine Learning Architecture
The system employs a **multiclass classification system** (CONFIRMED, CANDIDATE, FALSE POSITIVE):
1.  **RandomForest Primary Model (scikit-learn)**: The production model, trained on 9,564 real Kepler Objects of Interest (KOIs) from the NASA Exoplanet Archive, achieves 83.7% accuracy. It uses 6 KOI-specific features (period, duration, depth, prad, model_snr, score) and is highly interpretable and fast.
2.  **CNN 1D Model (TensorFlow/Keras)**: An experimental model for demonstrating a deep learning approach, with lower performance due to reliance on synthetic data for training.

The **training pipeline** (`model/train_model.py`) loads real Kepler data, applies preprocessing (normalization, detrending, resampling), trains both models, and exports artifacts and metrics. **Preprocessing utilities** (`utils/preprocess.py`) handle flux normalization, detrending, resampling, period estimation, and feature extraction.

### Data Generation System
A **synthetic data pipeline** (`data/generate_synthetic.py`) generates realistic light curves with configurable parameters (transit depth, duration, noise, gaps, trends) to produce balanced datasets for training and ensure reproducible research.

### Testing Framework
**Unit testing** is implemented using `pytest` for preprocessing functions, covering edge cases and ensuring scientific accuracy.

### Deployment Architecture
Optimized for Replit, supporting both monolithic (Streamlit-only) and microservices (FastAPI backend + Streamlit frontend) deployment options. A `run_demo.sh` script automates setup, data generation, and model training.

## External Dependencies

### Core Scientific Libraries
-   **numpy**: Numerical operations.
-   **pandas**: Data manipulation.
-   **scipy**: Signal processing.
-   **astropy**: Astronomical utilities (e.g., BLS algorithm).

### Machine Learning Stack
-   **tensorflow**: Deep learning for CNN.
-   **scikit-learn**: RandomForest and ML utilities.
-   **joblib**: Model serialization.

### Web Framework Stack
-   **fastapi**: Backend API framework.
-   **uvicorn**: ASGI server.
-   **streamlit**: Frontend UI framework.
-   **python-multipart**: File upload support.
-   **pydantic**: Data validation.

### Visualization & Export
-   **plotly**: Interactive charting.
-   **matplotlib**: Static plotting.

### HTTP & Integration
-   **requests**: HTTP client.
-   **Lightkurve**: For NASA-standard light curve analysis and BLS transit detection.

### Data Sources
-   NASA Exoplanet Archive API
-   Kaggle datasets
-   MAST portal (via Lightkurve)
-   NASA TAP (Table Access Protocol) for ADQL queries