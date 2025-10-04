"""
Integración con NASA Exoplanet Archive API.

Este módulo proporciona funciones para consultar datos reales de exoplanetas
confirmados desde el NASA Exoplanet Archive.
"""

import requests
import pandas as pd
import numpy as np
from typing import Dict, List, Optional
import logging

logger = logging.getLogger(__name__)

# Base URL del NASA Exoplanet Archive
NASA_EXOPLANET_API = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"

def query_exoplanets(
    min_period: Optional[float] = None,
    max_period: Optional[float] = None,
    min_radius: Optional[float] = None,
    max_radius: Optional[float] = None,
    min_distance: Optional[float] = None,
    max_distance: Optional[float] = None,
    limit: int = 100
) -> pd.DataFrame:
    """
    Consulta exoplanetas confirmados desde NASA Exoplanet Archive.
    
    Args:
        min_period: Periodo orbital mínimo en días
        max_period: Periodo orbital máximo en días
        min_radius: Radio mínimo en radios terrestres
        max_radius: Radio máximo en radios terrestres
        min_distance: Distancia mínima en parsecs
        max_distance: Distancia máxima en parsecs
        limit: Número máximo de resultados
    
    Returns:
        DataFrame con exoplanetas que cumplen los criterios
    """
    try:
        # Construir query ADQL
        query_parts = [
            "SELECT TOP",
            str(limit),
            "pl_name, hostname, pl_orbper, pl_rade, pl_masse, sy_dist,",
            "pl_eqt, disc_year, discoverymethod, ra, dec",
            "FROM ps",
            "WHERE default_flag = 1"  # Solo planetas confirmados por defecto
        ]
        
        # Agregar filtros
        if min_period is not None:
            query_parts.append(f"AND pl_orbper >= {min_period}")
        if max_period is not None:
            query_parts.append(f"AND pl_orbper <= {max_period}")
        if min_radius is not None:
            query_parts.append(f"AND pl_rade >= {min_radius}")
        if max_radius is not None:
            query_parts.append(f"AND pl_rade <= {max_radius}")
        if min_distance is not None:
            query_parts.append(f"AND sy_dist >= {min_distance}")
        if max_distance is not None:
            query_parts.append(f"AND sy_dist <= {max_distance}")
        
        query_parts.append("ORDER BY disc_year DESC")
        
        query = " ".join(query_parts)
        
        # Ejecutar query
        params = {
            "query": query,
            "format": "json"
        }
        
        response = requests.get(NASA_EXOPLANET_API, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if not data:
            logger.warning("No se encontraron exoplanetas con los criterios especificados")
            return pd.DataFrame()
        
        df = pd.DataFrame(data)
        logger.info(f"Se encontraron {len(df)} exoplanetas")
        
        return df
        
    except requests.exceptions.RequestException as e:
        logger.error(f"Error consultando NASA Exoplanet Archive: {e}")
        return pd.DataFrame()
    except Exception as e:
        logger.error(f"Error procesando datos de NASA: {e}")
        return pd.DataFrame()

def get_exoplanet_details(planet_name: str) -> Optional[Dict]:
    """
    Obtiene detalles de un exoplaneta específico por nombre.
    
    Args:
        planet_name: Nombre del exoplaneta
    
    Returns:
        Diccionario con detalles del exoplaneta o None si no se encuentra
    """
    try:
        query = f"""
        SELECT *
        FROM ps
        WHERE pl_name = '{planet_name}' AND default_flag = 1
        """
        
        params = {
            "query": query,
            "format": "json"
        }
        
        response = requests.get(NASA_EXOPLANET_API, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if data and len(data) > 0:
            return data[0]
        else:
            logger.warning(f"No se encontró el exoplaneta: {planet_name}")
            return None
            
    except Exception as e:
        logger.error(f"Error obteniendo detalles de {planet_name}: {e}")
        return None

def get_top_exoplanets(n: int = 10, sort_by: str = "discovery_date") -> pd.DataFrame:
    """
    Obtiene los N exoplanetas más relevantes.
    
    Args:
        n: Número de exoplanetas a retornar
        sort_by: Criterio de ordenamiento ('discovery_date', 'distance', 'radius')
    
    Returns:
        DataFrame con los exoplanetas seleccionados
    """
    try:
        sort_column = {
            "discovery_date": "disc_year DESC",
            "distance": "sy_dist ASC",
            "radius": "pl_rade DESC"
        }.get(sort_by, "disc_year DESC")
        
        query = f"""
        SELECT TOP {n}
        pl_name, hostname, pl_orbper, pl_rade, pl_masse, sy_dist,
        pl_eqt, disc_year, discoverymethod, st_rad, st_mass, st_teff, ra, dec
        FROM ps
        WHERE default_flag = 1 AND pl_rade IS NOT NULL AND pl_orbper IS NOT NULL
        ORDER BY {sort_column}
        """
        
        params = {
            "query": query,
            "format": "json"
        }
        
        response = requests.get(NASA_EXOPLANET_API, params=params, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        if data:
            return pd.DataFrame(data)
        else:
            return pd.DataFrame()
            
    except Exception as e:
        logger.error(f"Error obteniendo top exoplanetas: {e}")
        return pd.DataFrame()

def format_exoplanet_info(exoplanet_data: Dict) -> str:
    """
    Formatea la información de un exoplaneta para mostrar al usuario.
    
    Args:
        exoplanet_data: Diccionario con datos del exoplaneta
    
    Returns:
        String formateado con la información
    """
    info = f"""
    🌍 **{exoplanet_data.get('pl_name', 'Desconocido')}**
    
    **Sistema Estelar:** {exoplanet_data.get('hostname', 'N/A')}
    **Periodo Orbital:** {exoplanet_data.get('pl_orbper', 'N/A')} días
    **Radio:** {exoplanet_data.get('pl_rade', 'N/A')} R⊕
    **Masa:** {exoplanet_data.get('pl_masse', 'N/A')} M⊕
    **Distancia:** {exoplanet_data.get('sy_dist', 'N/A')} parsecs
    **Temp. Equilibrio:** {exoplanet_data.get('pl_eqt', 'N/A')} K
    **Año Descubrimiento:** {exoplanet_data.get('disc_year', 'N/A')}
    **Método:** {exoplanet_data.get('discoverymethod', 'N/A')}
    """
    
    return info.strip()

def create_sky_map(df: pd.DataFrame, title: str = "Mapa Estelar de Exoplanetas"):
    """
    Crea un mapa estelar interactivo con la posición de exoplanetas.
    
    Args:
        df: DataFrame con columnas ra, dec, pl_name, y otros datos
        title: Título del mapa
    
    Returns:
        Figura de Plotly con el mapa estelar
    """
    import plotly.graph_objects as go
    import numpy as np
    
    if df.empty or 'ra' not in df.columns or 'dec' not in df.columns:
        return None
    
    # Filtrar filas con coordenadas válidas
    df_valid = df.dropna(subset=['ra', 'dec']).copy()
    
    if df_valid.empty:
        return None
    
    # Preparar datos para hover
    hover_text = []
    for _, row in df_valid.iterrows():
        text = f"<b>{row.get('pl_name', 'N/A')}</b><br>"
        text += f"Estrella: {row.get('hostname', 'N/A')}<br>"
        text += f"RA: {row.get('ra', 0):.2f}°<br>"
        text += f"DEC: {row.get('dec', 0):.2f}°<br>"
        text += f"Distancia: {row.get('sy_dist', 0):.1f} pc<br>"
        text += f"Radio: {row.get('pl_rade', 0):.2f} R⊕<br>"
        text += f"Periodo: {row.get('pl_orbper', 0):.2f} días"
        hover_text.append(text)
    
    # Determinar tamaño de marcadores basado en radio del planeta
    sizes = []
    for _, row in df_valid.iterrows():
        radius = row.get('pl_rade')
        if radius is not None and not (isinstance(radius, float) and np.isnan(radius)):
            size = max(5, min(float(radius) * 3, 20))  # Escalar entre 5 y 20
        else:
            size = 8
        sizes.append(size)
    
    # Determinar color basado en distancia
    distances = df_valid['sy_dist'].fillna(100)
    
    # Crear figura
    fig = go.Figure()
    
    # Agregar scatter de exoplanetas
    fig.add_trace(go.Scatter(
        x=df_valid['ra'],
        y=df_valid['dec'],
        mode='markers',
        marker=dict(
            size=sizes,
            color=distances,
            colorscale='Viridis',
            showscale=True,
            colorbar=dict(
                title="Distancia (pc)",
                x=1.02
            ),
            line=dict(color='white', width=0.5)
        ),
        text=hover_text,
        hovertemplate='%{text}<extra></extra>',
        name='Exoplanetas'
    ))
    
    # Configurar layout
    fig.update_layout(
        title=dict(
            text=title,
            x=0.5,
            xanchor='center'
        ),
        xaxis=dict(
            title='Ascensión Recta (RA) [grados]',
            range=[360, 0],  # Invertir para convención astronómica
            showgrid=True,
            gridcolor='rgba(128,128,128,0.2)',
            zeroline=False
        ),
        yaxis=dict(
            title='Declinación (DEC) [grados]',
            range=[-90, 90],
            showgrid=True,
            gridcolor='rgba(128,128,128,0.2)',
            zeroline=True,
            zerolinecolor='rgba(255,255,255,0.3)'
        ),
        plot_bgcolor='#0a0a1a',
        paper_bgcolor='#0a0a1a',
        font=dict(color='white'),
        hovermode='closest',
        height=600
    )
    
    return fig
