# 📚 Fuentes de Datos de ExoHunter

Este documento lista todas las fuentes de datos utilizadas en el proyecto ExoHunter.

## 🛰️ Fuentes de Datos NASA (Implementadas)

### 1. Kepler KOIs (Kepler Objects of Interest)
- **URL Interactiva**: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=cumulative
- **API TAP**: `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
- **Tabla**: `koi` (cumulative)
- **Script**: `download_nasa_data.py`
- **Datos descargados**: 9,564 KOIs
  - Confirmados: 2,746 (28.7%)
  - Candidatos: 1,979 (20.7%)
  - Falsos positivos: 4,839 (50.6%)
- **Características**: Periodo orbital, radio planetario, profundidad de tránsito, temperatura, insolación, SNR, score, flags de FP

### 2. TESS TOIs (TESS Objects of Interest)
- **URL Interactiva**: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=TOI
- **API TAP**: `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
- **Tabla**: `toi`
- **Script**: `download_toi_data.py`
- **Datos descargados**: 7,703 TOIs
  - Confirmados (CP): 684 (8.9%)
  - Candidatos (PC): 4,679 (60.7%)
  - Falsos positivos (FP): 1,197 (15.5%)
  - Otros: 2,343 (30.4%)
- **Actualización**: ~2 veces al día desde ExoFOP-TESS
- **Características**: ID TOI, TESS magnitude, periodo orbital, radio, masa, temperatura, coordenadas

### 3. K2 Planets and Candidates
- **URL Interactiva**: https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=k2pandc
- **API TAP**: `https://exoplanetarchive.ipac.caltech.edu/TAP/sync`
- **Tabla**: `k2pandc`
- **Script**: `download_k2_data.py`
- **Datos descargados**: 4,004 objetos K2
  - Confirmados: 2,322 (58.0%)
  - Candidatos: 1,682 (42.0%)
- **Campañas**: 19 campañas (C0-C19) de 2014-2018
- **Características**: ID EPIC, nombre del planeta, campaña K2, letra del planeta, parámetros orbitales

---

## 📖 Referencias Académicas

### 1. Deep Learning for Exoplanet Detection
- **Journal**: Monthly Notices of the Royal Astronomical Society (MNRAS)
- **URL**: https://academic.oup.com/mnras/article/513/4/5505/6472249
- **Tema**: Aplicación de deep learning para detección de exoplanetas
- **Relevancia**: Métodos de ML similares a los usados en ExoHunter

### 2. Machine Learning in Exoplanet Research
- **Journal**: MDPI Electronics
- **URL**: https://www.mdpi.com/2079-9292/13/19/3950
- **Tema**: Revisión de técnicas de ML en investigación de exoplanetas
- **Relevancia**: Estado del arte en detección automática de exoplanetas

---

## 🇨🇦 Canadian Space Agency (CSA) - Recursos Documentados

### 1. NEOSSat (Near-Earth Object Surveillance Satellite)
- **URL**: https://www.asc-csa.gc.ca/eng/satellites/neossat/
- **Descripción**: Satélite canadiense para vigilancia de objetos cercanos a la Tierra
- **Lanzamiento**: 2013
- **Relevancia**: Detección de asteroides y seguimiento de satélites

### 2. James Webb Space Telescope (JWST) - Contribución Canadiense
- **URL**: https://www.asc-csa.gc.ca/eng/satellites/jwst/about.asp
- **Contribución CSA**: 
  - Fine Guidance Sensor (FGS)
  - Near-Infrared Imager and Slitless Spectrograph (NIRISS)
- **Relevancia**: Caracterización de atmósferas de exoplanetas
- **Lanzamiento**: 2021

### 3. CSA Open Data Portal
- **URL**: https://donnees-data.asc-csa.gc.ca/en/dataset/9ae3e718-8b6d-40b7-8aa4-858f00e84b30
- **Descripción**: Portal de datos abiertos de la Agencia Espacial Canadiense
- **Contenido**: Datasets científicos, imágenes satelitales, datos de misiones
- **Nota**: Verificar disponibilidad de datasets específicos de exoplanetas

---

## 📊 Resumen de Datos Implementados

| Fuente | Total | Confirmados | Candidatos | Falsos Positivos |
|--------|-------|-------------|------------|------------------|
| **Kepler KOIs** | 9,564 | 2,746 | 1,979 | 4,839 |
| **TESS TOIs** | 7,703 | 684 | 4,679 | 1,197 |
| **K2 Planets** | 4,004 | 2,322 | 1,682 | - |
| **TOTAL** | **21,271** | **5,752** | **8,340** | **6,036** |

---

## 🔧 Cómo Usar

### Descargar todas las fuentes
```bash
cd data
python download_all_sources.py
```

### Descargar fuentes individuales
```bash
# Solo Kepler
python download_nasa_data.py

# Solo TESS
python download_toi_data.py

# Solo K2
python download_k2_data.py
```

---

## 📝 Notas Técnicas

1. **API NASA TAP**: Todos los scripts usan el servicio TAP (Table Access Protocol) moderno
2. **Formato**: Datos descargados en CSV para fácil procesamiento
3. **Actualización**: Los scripts pueden ejecutarse periódicamente para obtener datos actualizados
4. **Almacenamiento**:
   - `data/nasa_kepler/` - Datos de Kepler
   - `data/tess_toi/` - Datos de TESS
   - `data/k2_data/` - Datos de K2

---

## 🔗 Enlaces Útiles

- **NASA Exoplanet Archive**: https://exoplanetarchive.ipac.caltech.edu/
- **TAP Documentation**: https://exoplanetarchive.ipac.caltech.edu/docs/TAP/usingTAP.html
- **ExoFOP-TESS**: https://exofop.ipac.caltech.edu/tess/
- **K2 Mission**: https://exoplanetarchive.ipac.caltech.edu/docs/K2Mission.html

---

**Última actualización**: Octubre 5, 2025
