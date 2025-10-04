# NASA Kepler KOIs Dataset

## Origen de los Datos

Datos descargados desde **NASA Exoplanet Archive** el 4 de octubre de 2025.

**Fuente**: https://exoplanetarchive.ipac.caltech.edu/  
**Tabla**: `cumulative` (Kepler Objects of Interest)  
**Método**: TAP API con query SQL

## Estadísticas del Dataset

- **Total de objetos**: 9,564 KOIs
- **Distribución de clases**:
  - CONFIRMED (confirmados): 2,746 (28.7%)
  - CANDIDATE (candidatos): 1,979 (20.7%)
  - FALSE POSITIVE (falsos positivos): 4,839 (50.6%)

## Archivos

### `kepler_kois_raw.csv`
Datos originales descargados directamente de NASA Exoplanet Archive.

**Columnas**:
- `kepoi_name`: Identificador único del KOI
- `koi_disposition`: Clasificación (CONFIRMED, CANDIDATE, FALSE POSITIVE)
- `koi_score`: Score de confianza automatizado (0-1)
- `koi_period`: Periodo orbital (días)
- `koi_duration`: Duración del tránsito (horas)
- `koi_depth`: Profundidad del tránsito (ppm)
- `koi_prad`: Radio del planeta (radios terrestres)
- `koi_model_snr`: Signal-to-Noise Ratio

### `kepler_kois_processed.csv`
Dataset procesado con NaN rellenados y etiquetas numéricas:
- `label`: 0 = confirmed, 1 = candidate, 2 = false_positive
- `label_name`: Nombre de la etiqueta en minúsculas

### `kepler_kois_compact.csv`
Versión reducida con solo las columnas esenciales para el modelo.

## Uso

Para descargar datos actualizados:

```bash
cd data
python download_nasa_data.py
```

Para procesar datos descargados:

```bash
cd data
python process_nasa_data.py
```

## Referencias

- NASA Exoplanet Archive: https://exoplanetarchive.ipac.caltech.edu/
- Kepler Mission: https://www.nasa.gov/mission_pages/kepler/main/index.html
- TAP Service Documentation: https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html
