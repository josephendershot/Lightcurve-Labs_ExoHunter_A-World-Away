# ExoHunter - Exoplanet Detection System

## Overview

ExoHunter is a scientific web application developed for NASA Space Apps Challenge 2025 that uses artificial intelligence to detect exoplanet transits in astronomical light curves. The system combines dual machine learning models (CNN 1D and RandomForest) with an interactive visualization interface to democratize exoplanet discovery.

The application features three main modes:
1. **Análisis de Curvas de Luz**: Upload light curve data (CSV/JSON format) and process it through AI models to detect transit patterns with immersive visualizations including a virtual "journey to the exoplanet" experience.
2. **Búsqueda de Exoplanetas NASA**: Search real confirmed exoplanets from NASA Exoplanet Archive by specifications (period, radius, distance) with interactive 2D stellar map visualizations.
3. **Visualización 3D**: Explore the universe of exoplanets in an interactive 3D environment powered by Three.js, featuring animated orbits, real astronomical coordinates, and full 360° navigation.

Built for rapid deployment on Replit with automated demo scripts and synthetic data generation capabilities.

**Recent Updates (Oct 2025)**:
- **MAJOR: Dual CSV format support - Catálogos NASA + Curvas de Luz** (Oct 5, 2025)
  - Implemented automatic detection of CSV file type based on column names
  - **Catálogos NASA**: Process NASA Exoplanet Archive catalog files (KOI, PS formats)
    - Handles comment lines starting with # (standard NASA format)
    - Auto-detects via columns: kepid, koi_disposition, pl_name, hostname, koi_period, etc.
    - Interactive catalog explorer with filters (disposition, orbital period)
    - Display metrics: total records, columns, confirmed count
    - Data table with key columns and CSV export functionality
    - Tested with 9,564 KOIs and 38,952 confirmed exoplanets
  - **Curvas de Luz**: Original light curve analysis preserved
    - Auto-detects via time/flux columns
    - Full AI analysis pipeline intact (upload → plot → predict → results)
    - No regressions - tested with synthetic data (482 points, 64.5% confidence)
  - Architecture: Separated UI flows with st.stop() to prevent cross-contamination
  - Evidence: 3 successful e2e tests validating both formats
- **MAJOR: Integrated professional-grade Lightkurve & BLS transit detection**
  - Installed Lightkurve package (40 dependencies) for NASA-standard light curve analysis
  - Downloaded 9 real Kepler light curves (64K-190K data points each) from confirmed/candidate/false positive KOIs
  - Implemented advanced preprocessing: Savitzky-Golay detrending, sigma clipping, outlier removal
  - Integrated Box Least Squares (BLS) algorithm from astropy.timeseries for automatic transit period detection
  - API now returns BLS-detected periods (e.g., 18.98 days), durations, depths, SNR, and transit windows
  - RandomForest features enhanced with BLS results for improved classification accuracy
  - End-to-end pipeline: Lightkurve preprocessing → BLS detection → RF classification → interpretable results
- **MAJOR: Migrated from synthetic data to real NASA Kepler data (9,564 KOIs)**
  - Downloaded complete Kepler Objects of Interest dataset from NASA Exoplanet Archive
  - Dataset distribution: 2,746 confirmed (28.7%), 1,979 candidates (20.7%), 4,839 false positives (50.6%)
  - Created automated download and preprocessing pipeline (`data/download_nasa_data.py`, `data/process_nasa_data.py`)
- **MAJOR: Implemented 3-category classification system**
  - Changed from binary (planet/no-planet) to multiclass (CONFIRMED/CANDIDATE/FALSE POSITIVE)
  - RandomForest model achieves 83.7% accuracy on real Kepler data
  - API updated to return 3 classification labels with per-class probabilities
  - Frontend redesigned with color-coded badges (green=confirmed, orange=candidate, red=false positive)
  - Probability visualization showing confidence distribution across all 3 classes
- Integrated Node.js/Express server with Three.js for immersive 3D exoplanet visualization
  - Separate microservice architecture for 3D rendering (port 3000)
  - Real-time animated orbits showing planetary motion
  - Interactive search and selection of individual planets and stellar systems
  - Astronomical coordinate mapping (RA/DEC to 3D space)
  - Full orbit control with zoom, rotation, and camera tracking
- Fixed critical API endpoint bug where JSON payloads from frontend were not parsed correctly
- Integrated NASA Exoplanet Archive API for real exoplanet data queries
- Implemented text-based search interface for filtering exoplanets by specifications
- Added interactive stellar map (sky map) showing exoplanet positions using RA/DEC coordinates

## User Preferences

Preferred communication style: Simple, everyday language.

Code and UI comments should be in Spanish with a clear, direct tone and intelligent humor. Poetic touches are welcome in UI descriptions but should be avoided in critical code sections.

## System Architecture

### Frontend Architecture
**Technology**: Streamlit  
**Rationale**: Chosen for rapid prototyping and scientific visualization. Streamlit provides built-in state management and easy integration with Python data science libraries, making it ideal for a hackathon environment where development speed is critical.

**Key Design Patterns**:
- Tabbed interface: Three main tabs for different workflows (Análisis, Búsqueda NASA, Visualización 3D)
- Sidebar navigation for configuration and input mode selection
- Session state management for user data persistence
- Real-time data visualization using Plotly.js for interactive astronomical charts
- Custom JavaScript integration via `static_map.js` for immersive "travel to exoplanet" animations
- Iframe embedding for Three.js 3D visualization with cross-service communication

**Visualization Layer**:
- Plotly for interactive time-series light curves
- Automatic transit window detection and marking
- Phase-folded diagrams for period analysis
- Multi-subplot layouts for comparative analysis
- Interactive 3D orbital system visualization (star, planet, orbit) with rotation and zoom capabilities

**NASA Integration Tab**:
- Text-based search interface for filtering exoplanets by:
  - Orbital period range (days)
  - Planet radius range (Earth radii)
  - System distance range (parsecs)
- Display modes:
  - "Por Especificaciones": Custom filters with table results
  - "Explorar Top Exoplanetas": Curated lists sorted by discovery date, distance, or size
- Real-time queries to NASA Exoplanet Archive TAP service
- Interactive stellar map (sky map) visualization:
  - 2D map showing exoplanet positions using astronomical coordinates (RA/DEC)
  - Marker size scaled by planet radius
  - Color-coded by system distance (parsecs)
  - Interactive tooltips with detailed information on hover
  - Zoom and pan functionality for exploration
  - Updates dynamically with each search query
- Graceful error handling for network timeouts and API failures

### Backend Architecture
**Technology**: FastAPI  
**Rationale**: Provides high-performance async API endpoints with automatic OpenAPI documentation. FastAPI's native Pydantic integration ensures data validation for scientific accuracy. The async nature allows handling multiple prediction requests efficiently.

**Core Endpoints**:
- `GET /health`: Service health check for monitoring
- `POST /predict`: Accepts multipart/form-data (CSV files) or JSON payloads containing light curve data, returns transit predictions with confidence scores

**Model Serving**:
- Lazy loading of ML models on startup (`exohunter_model.h5` for CNN, `baseline.pkl` for RandomForest)
- In-memory model caching to avoid repeated disk I/O
- Concurrent prediction support via async handlers

### Machine Learning Architecture
**Multiclass Classification System** (3 categories: CONFIRMED, CANDIDATE, FALSE POSITIVE):

1. **RandomForest Primary Model** (scikit-learn) ⭐ **Production Model**
   - **Dataset**: 9,564 real Kepler Objects of Interest (KOIs) from NASA Exoplanet Archive
   - **Input**: 6 KOI-specific features (koi_period, koi_duration, koi_depth, koi_prad, koi_model_snr, koi_score)
   - **Performance**: 83.7% accuracy on multiclass classification (test set: 1,913 samples)
   - **Confusion Matrix** (test set):
     - Confirmed: 478 correct, 71 misclassified
     - Candidate: 261 correct, 135 misclassified  
     - False Positive: 863 correct, 105 misclassified
   - **Top Features**: koi_score (36%), koi_model_snr (23%), koi_prad (13%)
   - **Advantages**: High accuracy on real data, interpretable, fast inference, balanced class weights
   
2. **CNN 1D Model** (TensorFlow/Keras) - Experimental
   - Input shape: `[batch, sequence_length, 1]`
   - Architecture: Conv1D + BatchNorm layers → MaxPooling → Dense layers with Dropout → Softmax(3)
   - Performance: 50.6% accuracy (baseline random would be ~33%)
   - **Note**: Low performance due to synthetic light curve generation; requires real TESS/Kepler light curve downloads (several GB) for proper training
   - Purpose: Demonstration of end-to-end deep learning approach

**Training Pipeline** (`model/train_model.py`):
- Loads synthetic or real light curve data from CSV
- Applies preprocessing: normalization, detrending, resampling to fixed length (default 500 points)
- Trains both models with train/validation split
- Exports trained models and performance metrics to `model/metrics.json`
- Generates diagnostic plots (ROC curves, confusion matrices) saved to `model/plots/`

**Preprocessing Utilities** (`utils/preprocess.py`):
- `normalize_flux()`: Median normalization to handle stellar variability
- `detrend_flux()`: Removes instrumental trends using rolling median filters
- `resample_to_length()`: Interpolates curves to fixed length for CNN input
- `estimate_period_autocorrelation()`: Detects periodic signals using autocorrelation analysis
- `extract_features()`: Computes statistical features for RandomForest

### Data Generation System
**Synthetic Data Pipeline** (`data/generate_synthetic.py`):
- Generates realistic light curves with configurable parameters:
  - Transit depth, duration, period
  - Gaussian noise levels
  - Random data gaps (simulating observation windows)
  - Instrumental trends and outliers
- Produces balanced datasets (with/without transits) for training
- CLI interface for batch generation with argument parsing
- Outputs labeled CSV files ready for model training

**Design Rationale**: Since real exoplanet data requires specialized access, synthetic generation allows rapid prototyping and ensures reproducible training datasets. The generator mimics real-world conditions (noise, gaps, trends) to improve model robustness.

### Testing Framework
**Unit Testing** (`tests/test_preprocess.py`):
- pytest-based test suite for preprocessing functions
- Tests cover edge cases: empty arrays, missing columns, invalid inputs
- Ensures scientific accuracy of normalization and detrending algorithms
- Temporary file creation for CSV loading tests to avoid test pollution

### Deployment Architecture
**Replit Optimization**:
- Monolithic option: Streamlit-only app for fastest deployment (combines frontend + backend)
- Microservices option: Separate FastAPI backend with Streamlit frontend (production-ready)
- `run_demo.sh` script automates environment setup, data generation, and model training
- `--quick` flag for rapid demo with reduced dataset size and training epochs

**File Structure**:
```
├── api/          # FastAPI backend
├── data/         # Synthetic data generation
├── model/        # Model training and artifacts
├── notebooks/    # Jupyter analysis notebooks
├── tests/        # Unit tests
├── utils/        # Shared preprocessing utilities
├── webapp/       # Streamlit frontend
└── pitch/        # Presentation materials
```

## External Dependencies

### Core Scientific Libraries
- **numpy** (1.x): Array operations and numerical computing
- **pandas**: DataFrame management for time-series data
- **scipy**: Signal processing (detrending, interpolation, autocorrelation)
- **astropy**: Astronomical utilities (potentially for coordinate systems, though not heavily used in MVP)

### Machine Learning Stack
- **tensorflow** (2.x): Deep learning framework for CNN 1D model
- **scikit-learn**: RandomForest classifier and evaluation metrics
- **joblib**: Model serialization (`.pkl` format for RandomForest)

### Web Framework Stack
- **fastapi**: Async REST API framework
- **uvicorn**: ASGI server for FastAPI deployment
- **streamlit**: Interactive web UI framework
- **python-multipart**: File upload support for FastAPI
- **pydantic**: Data validation and settings management

### Visualization & Export
- **plotly**: Interactive JavaScript-based charts (time-series, phase plots)
- **matplotlib**: Static plot generation for reports
- **reportlab**: PDF generation for scientific reports

### HTTP & Integration
- **requests**: HTTP client for frontend-to-backend communication (if separated deployment)

### Development Tools
- **pytest**: Testing framework (implied by test structure)

### Data Sources
**Note**: The current implementation uses synthetic data generation. Future integrations could include:
- NASA Exoplanet Archive API (real light curves)
- TESS/Kepler mission data via MAST portal
- Lightkurve library for official mission data access

### Database Considerations
No persistent database is used in the MVP. All data flows through:
- CSV files for training data
- In-memory processing during predictions
- JSON exports for results

**Future Enhancement**: If scaling beyond MVP, consider:
- PostgreSQL/Drizzle for storing analysis history, user sessions
- TimescaleDB for time-series optimization
- Redis for caching frequent predictions