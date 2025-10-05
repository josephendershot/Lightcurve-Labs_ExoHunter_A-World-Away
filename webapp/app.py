"""
ExoHunter - Aplicación Web Principal
====================================

Interfaz interactiva para detección de tránsitos de exoplanetas usando IA.
Permite subir curvas de luz, analizarlas y "viajar" virtualmente a los exoplanetas detectados.

Características principales:
- Subida de archivos CSV o entrada manual de datos
- Análisis con modelos CNN y RandomForest
- Visualización interactiva con Plotly
- Detección y marcado de tránsitos
- "Viaje" virtual al exoplaneta con animación
- Exportación de reportes PDF
"""

import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import requests
import json
import io
import os
import sys
from pathlib import Path
import base64
from datetime import datetime
import time

# Configurar página
st.set_page_config(
    page_title="ExoHunter - Detectar Exoplanetas",
    page_icon="🌌",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Añadir utils al path
if os.path.exists('../utils'):
    sys.path.append('../')
else:
    sys.path.append('.')

try:
    from utils.preprocess import load_csv, normalize_flux, detrend_flux, resample_to_length
except ImportError:
    st.error("⚠️ No se pudieron importar las utilidades de preprocesamiento. Verifique que el directorio 'utils' esté disponible.")

# URL de la API (ajustar según configuración)
API_BASE_URL = "http://localhost:8000"

# CSS personalizado para estilo científico
st.markdown("""
<style>
    .main-header {
        text-align: center;
        color: #FF6B6B;
        font-size: 3rem;
        font-weight: bold;
        margin-bottom: 1rem;
    }
    .subtitle {
        text-align: center;
        color: #4ECDC4;
        font-size: 1.2rem;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: linear-gradient(45deg, #1e1e1e, #2d2d2d);
        padding: 1rem;
        border-radius: 10px;
        border-left: 4px solid #FF6B6B;
        margin: 0.5rem 0;
    }
    .result-confirmed {
        background: linear-gradient(45deg, #00C851, #00FF70);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
        font-size: 1.3rem;
        box-shadow: 0 4px 15px rgba(0, 200, 81, 0.4);
    }
    .result-candidate {
        background: linear-gradient(45deg, #FFB347, #FFCC80);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
        font-size: 1.3rem;
        box-shadow: 0 4px 15px rgba(255, 179, 71, 0.4);
    }
    .result-false-positive {
        background: linear-gradient(45deg, #FF5252, #FF8080);
        color: white;
        padding: 1.5rem;
        border-radius: 15px;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
        font-size: 1.3rem;
        box-shadow: 0 4px 15px rgba(255, 82, 82, 0.4);
    }
    .transit-detected {
        background: linear-gradient(45deg, #FF6B6B, #FF8E8E);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
    }
    .no-transit {
        background: linear-gradient(45deg, #4ECDC4, #6ED4D8);
        color: white;
        padding: 1rem;
        border-radius: 10px;
        text-align: center;
        font-weight: bold;
        margin: 1rem 0;
    }
    .exoplanet-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        padding: 2rem;
        border-radius: 15px;
        text-align: center;
        margin: 1rem 0;
    }
    .journey-animation {
        text-align: center;
        font-size: 2rem;
        color: #FFD700;
        animation: pulse 2s infinite;
    }
    @keyframes pulse {
        0% { opacity: 1; }
        50% { opacity: 0.5; }
        100% { opacity: 1; }
    }
</style>
""", unsafe_allow_html=True)

def check_api_status():
    """Verifica si la API está disponible."""
    try:
        response = requests.get(f"{API_BASE_URL}/health", timeout=5)
        return response.status_code == 200
    except:
        return False

def predict_transit(file_data=None, json_data=None):
    """
    Envía datos a la API para predicción.
    
    Args:
        file_data: Contenido de archivo CSV
        json_data: Datos en formato JSON
    
    Returns:
        dict: Respuesta de la API o None si hay error
    """
    try:
        if file_data is not None:
            files = {"file": ("lightcurve.csv", file_data, "text/csv")}
            response = requests.post(f"{API_BASE_URL}/predict", files=files, timeout=30)
        elif json_data is not None:
            headers = {"Content-Type": "application/json"}
            # Enviar datos directamente (FastAPI Body espera el objeto directo)
            response = requests.post(f"{API_BASE_URL}/predict", json=json_data, headers=headers, timeout=30)
        else:
            return None
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"Error en la API: {response.status_code} - {response.text}")
            return None
    
    except requests.exceptions.RequestException as e:
        st.error(f"Error de conexión con la API: {str(e)}")
        return None

def create_lightcurve_plot(time, flux, transit_windows=None, title="Curva de Luz"):
    """
    Crea un gráfico interactivo de la curva de luz.
    """
    fig = go.Figure()
    
    # Curva principal
    fig.add_trace(go.Scatter(
        x=time,
        y=flux,
        mode='lines+markers',
        name='Flujo Observado',
        line=dict(color='#4ECDC4', width=2),
        marker=dict(size=3, opacity=0.7),
        hovertemplate='<b>Tiempo:</b> %{x:.3f} días<br><b>Flujo:</b> %{y:.6f}<extra></extra>'
    ))
    
    # Marcar ventanas de tránsito si existen
    if transit_windows:
        for i, window in enumerate(transit_windows):
            # Encontrar puntos en la ventana de tránsito
            mask = (time >= window['start_time']) & (time <= window['end_time'])
            if np.any(mask):
                fig.add_trace(go.Scatter(
                    x=time[mask],
                    y=flux[mask],
                    mode='markers',
                    name=f'Tránsito {i+1}',
                    marker=dict(color='#FF6B6B', size=6, symbol='diamond'),
                    hovertemplate=f'<b>Tránsito {i+1}</b><br>Profundidad: {window["depth"]:.4f}<extra></extra>'
                ))
                
                # Añadir rectángulo de fondo
                fig.add_vrect(
                    x0=window['start_time'],
                    x1=window['end_time'],
                    fillcolor="rgba(255, 107, 107, 0.2)",
                    layer="below",
                    line_width=0,
                )
    
    fig.update_layout(
        title={
            'text': title,
            'x': 0.5,
            'font': {'size': 18, 'color': 'white'}
        },
        xaxis_title="Tiempo (días)",
        yaxis_title="Flujo Normalizado",
        height=500,
        showlegend=True,
        hovermode='x unified',
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig

def create_phase_folded_plot(time, flux, period):
    """
    Crea un gráfico de curva de luz plegada por fase.
    """
    if period is None or period <= 0:
        return None
    
    # Calcular fase
    phase = ((time - time[0]) % period) / period
    
    # Centrar la fase en el tránsito (alrededor de 0.0)
    phase[phase > 0.5] -= 1.0
    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=phase,
        y=flux,
        mode='markers',
        name='Datos Plegados',
        marker=dict(color='#9B59B6', size=4, opacity=0.6),
        hovertemplate='<b>Fase:</b> %{x:.3f}<br><b>Flujo:</b> %{y:.6f}<extra></extra>'
    ))
    
    # Añadir curva suavizada
    try:
        from scipy import stats
        phase_bins = np.linspace(-0.5, 0.5, 50)
        binned_flux, bin_edges, _ = stats.binned_statistic(phase, flux, statistic='median', bins=phase_bins.tolist())
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        valid_bins = ~np.isnan(binned_flux)
        fig.add_trace(go.Scatter(
            x=bin_centers[valid_bins],
            y=binned_flux[valid_bins],
            mode='lines',
            name='Curva Suavizada',
            line=dict(color='#FF6B6B', width=3),
        ))
    except:
        pass
    
    fig.update_layout(
        title={
            'text': f'Curva Plegada por Fase (P = {period:.3f} días)',
            'x': 0.5,
            'font': {'size': 16, 'color': 'white'}
        },
        xaxis_title="Fase Orbital",
        yaxis_title="Flujo Normalizado",
        height=400,
        showlegend=True,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
    )
    
    return fig

def create_feature_importance_plot(feature_importance, feature_values=None):
    """
    Crea un gráfico de barras horizontales con la importancia de características.
    
    Args:
        feature_importance: dict con nombres de features y sus valores de importancia (0-1)
        feature_values: dict opcional con los valores actuales de cada feature
    
    Returns:
        Plotly figure con gráfico de barras horizontal
    """
    # Mapeo de nombres técnicos a nombres en español
    feature_names_spanish = {
        'koi_score': 'Score de Confianza',
        'koi_model_snr': 'Señal/Ruido (SNR)',
        'koi_prad': 'Radio Planetario',
        'koi_period': 'Periodo Orbital',
        'koi_depth': 'Profundidad de Tránsito',
        'koi_duration': 'Duración de Tránsito'
    }
    
    # Convertir a listas ordenadas por importancia
    features = []
    importances = []
    colors = []
    
    # Ordenar por importancia (mayor a menor)
    sorted_features = sorted(feature_importance.items(), key=lambda x: x[1], reverse=True)
    
    for feature, importance in sorted_features:
        spanish_name = feature_names_spanish.get(feature, feature)
        features.append(spanish_name)
        importance_pct = importance * 100
        importances.append(importance_pct)
        
        # Asignar color según nivel de importancia
        if importance_pct >= 25:
            colors.append('#00C851')  # Verde alto
        elif importance_pct >= 15:
            colors.append('#FFB347')  # Amarillo/naranja medio
        else:
            colors.append('#FF5252')  # Rojo bajo
    
    # Crear figura
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=features,
        x=importances,
        orientation='h',
        marker=dict(
            color=colors,
            line=dict(color='rgba(255,255,255,0.3)', width=1)
        ),
        text=[f'{imp:.1f}%' for imp in importances],
        textposition='outside',
        hovertemplate='<b>%{y}</b><br>Importancia: %{x:.2f}%<extra></extra>'
    ))
    
    fig.update_layout(
        title={
            'text': 'Importancia de Características en el Modelo',
            'x': 0.5,
            'font': {'size': 16, 'color': 'white'}
        },
        xaxis_title="Importancia (%)",
        yaxis_title="",
        height=400,
        showlegend=False,
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(range=[0, max(importances) * 1.15]),
        margin=dict(l=200)
    )
    
    return fig

def load_demo_data():
    """
    Carga datos de demostración disponibles.
    """
    demo_data = {}
    demo_dir = Path("data/synthetic_demo")
    
    if demo_dir.exists():
        for csv_file in demo_dir.glob("*.csv"):
            try:
                df = pd.read_csv(csv_file)
                if 'time' in df.columns and 'flux' in df.columns:
                    name = csv_file.stem.replace('_', ' ').title()
                    demo_data[name] = {
                        'time': df['time'].values,
                        'flux': df['flux'].values,
                        'description': f"Curva sintética: {name}"
                    }
            except:
                continue
    
    # Añadir algunos ejemplos hardcoded si no hay archivos
    if not demo_data:
        # Crear ejemplo simple con tránsito
        time = np.linspace(0, 10, 500)
        flux = np.ones_like(time)
        # Añadir tránsito sintético
        transit_mask = ((time % 3) < 0.1) & ((time % 3) > 0.05)
        flux[transit_mask] = 0.98
        # Añadir ruido
        flux += np.random.normal(0, 0.002, len(flux))
        
        demo_data["Ejemplo Con Tránsito"] = {
            'time': time,
            'flux': flux,
            'description': "Curva sintética con tránsito cada 3 días"
        }
        
        # Crear ejemplo sin tránsito
        time2 = np.linspace(0, 10, 500)
        flux2 = np.ones_like(time2) + np.random.normal(0, 0.002, len(time2))
        
        demo_data["Ejemplo Sin Tránsito"] = {
            'time': time2,
            'flux': flux2,
            'description': "Curva sintética sin tránsitos"
        }
    
    return demo_data

def simulate_exoplanet_journey(planet_data):
    """
    Simula un viaje inmersivo al exoplaneta detectado con animación avanzada.
    """
    journey_container = st.container()
    
    with journey_container:
        # Animación de inicio
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 15px; text-align: center; 
                    margin-bottom: 2rem; animation: pulse 2s infinite;'>
            <h1 style='color: white; margin: 0;'>🚀 Iniciando Viaje Interestelar</h1>
            <p style='color: #f0f0f0; margin-top: 0.5rem;'>Preparando secuencia de salto espacial...</p>
        </div>
        """, unsafe_allow_html=True)
        
        # Calcular datos astronómicos realistas con manejo robusto de valores None
        period_value = planet_data.get('period') or '3.5'
        try:
            period_days = float(period_value)
        except (ValueError, TypeError):
            period_days = 3.5
        
        depth_value = planet_data.get('depth')
        if depth_value is None or depth_value <= 0:
            depth_value = 0.01
        depth_pct = depth_value * 100
        
        snr_value = planet_data.get('snr')
        if snr_value is None:
            snr_value = 5.0
        
        confidence_value = planet_data.get('confidence')
        if confidence_value is None:
            confidence_value = 0.75
        
        # Estimar distancia (típicamente 100-3000 años luz para candidatos TESS/Kepler)
        estimated_distance_ly = np.random.uniform(150, 2500)
        estimated_distance_km = estimated_distance_ly * 9.461e12
        
        # Estimar radio del planeta basado en profundidad de tránsito
        # depth ≈ (R_p/R_*)^2
        relative_radius = np.sqrt(depth_value)
        estimated_radius_earth = relative_radius * 100  # Estrella tipo solar
        
        # Clasificar tipo de planeta
        if estimated_radius_earth < 1.5:
            planet_type = "🪨 Super-Tierra Rocosa"
        elif estimated_radius_earth < 4:
            planet_type = "🌊 Mini-Neptuno"
        elif estimated_radius_earth < 10:
            planet_type = "⛽ Gigante Gaseoso"
        else:
            planet_type = "🌟 Júpiter Caliente"
        
        # Estimar zona habitable
        habitable = "zona templada" if 200 < period_days < 500 else "zona caliente" if period_days < 200 else "zona fría"
        
        # Simular progreso del viaje con pasos más dramáticos
        progress_bar = st.progress(0)
        status_text = st.empty()
        detail_text = st.empty()
        
        journey_steps = [
            ("🔧 Preparando sistemas de navegación...", "Calibrando telescopios y sensores"),
            ("🛸 Despegando de órbita terrestre...", f"Dirección: {estimated_distance_ly:.1f} años luz"),
            ("⚡ Activando motor de antimateria...", "Velocidad: 0.95c (95% velocidad luz)"),
            ("🌌 Atravesando el espacio interestelar...", f"Distancia recorrida: {estimated_distance_ly/4:.1f} años luz"),
            ("🔭 Sistema estelar detectado en sensores...", "Confirmando coordenadas celestes"),
            ("🎯 Desacelerando para órbita de observación...", f"Periodo orbital detectado: {period_days:.2f} días"),
            ("🛰️ Entrando en órbita estable...", "Iniciando escaneo atmosférico"),
            ("🌍 ¡Contacto visual confirmado!", "Recopilando datos científicos")
        ]
        
        for i, (step, detail) in enumerate(journey_steps):
            status_text.markdown(f"### {step}")
            detail_text.markdown(f"*{detail}*")
            progress_bar.progress((i + 1) / len(journey_steps))
            time.sleep(0.7)
        
        # Efecto de llegada
        st.balloons()
        time.sleep(0.5)
        
        # Tarjeta detallada del exoplaneta
        st.markdown(f"""
        <div style='background: linear-gradient(to bottom, #1a1a2e, #16213e); 
                    border: 2px solid #0f3460; border-radius: 20px; 
                    padding: 2.5rem; margin-top: 2rem; box-shadow: 0 10px 40px rgba(0,0,0,0.5);'>
            
            <div style='text-align: center; margin-bottom: 2rem;'>
                <h1 style='color: #00d4ff; font-size: 2.5rem; margin-bottom: 0.5rem;'>
                    ✨ EXOPLANETA CANDIDATO CONFIRMADO
                </h1>
                <h2 style='color: #a8dadc; font-size: 1.5rem;'>
                    ExoHunter-{int(time.time() % 10000):04d}
                </h2>
            </div>
            
            <div style='display: grid; grid-template-columns: 1fr 1fr; gap: 1.5rem; margin: 2rem 0;'>
                <div style='background: rgba(0,212,255,0.1); padding: 1rem; border-radius: 10px;'>
                    <h3 style='color: #00d4ff; margin-top: 0;'>📊 Datos Orbitales</h3>
                    <p style='color: #e0e0e0;'><strong>Periodo:</strong> {period_days:.2f} días terrestres</p>
                    <p style='color: #e0e0e0;'><strong>Profundidad:</strong> {depth_pct:.3f}%</p>
                    <p style='color: #e0e0e0;'><strong>SNR:</strong> {snr_value:.1f}</p>
                    <p style='color: #e0e0e0;'><strong>Confianza:</strong> {confidence_value:.1%}</p>
                </div>
                
                <div style='background: rgba(168,218,220,0.1); padding: 1rem; border-radius: 10px;'>
                    <h3 style='color: #a8dadc; margin-top: 0;'>🌍 Características Físicas</h3>
                    <p style='color: #e0e0e0;'><strong>Tipo:</strong> {planet_type}</p>
                    <p style='color: #e0e0e0;'><strong>Radio estimado:</strong> {estimated_radius_earth:.2f} R⊕</p>
                    <p style='color: #e0e0e0;'><strong>Distancia:</strong> ~{estimated_distance_ly:.0f} años luz</p>
                    <p style='color: #e0e0e0;'><strong>Ubicación:</strong> {habitable}</p>
                </div>
            </div>
            
            <div style='background: rgba(255,193,7,0.1); padding: 1.5rem; 
                        border-left: 4px solid #ffc107; border-radius: 10px; margin-top: 2rem;'>
                <h3 style='color: #ffc107; margin-top: 0;'>🔬 Análisis Científico</h3>
                <p style='color: #e0e0e0; line-height: 1.6;'>
                Este candidato exoplanetario fue detectado mediante el método de tránsito, 
                observando la disminución periódica del brillo estelar cuando el planeta 
                pasa frente a su estrella anfitriona. Las características orbitales y 
                físicas sugieren un {planet_type.lower()} en {habitable}. 
                {'Este mundo podría albergar condiciones interesantes para estudio futuro.' if 200 < period_days < 500 else 'Las condiciones extremas hacen de este un objetivo fascinante para investigación.'}
                </p>
            </div>
            
            <div style='text-align: center; margin-top: 2rem; padding-top: 1.5rem; 
                        border-top: 1px solid rgba(255,255,255,0.1);'>
                <p style='color: #888; font-style: italic;'>
                    Coordenadas registradas en base de datos ExoHunter • 
                    Tiempo de viaje a velocidad luz: {estimated_distance_ly:.0f} años
                </p>
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Comparación con planetas conocidos
        st.markdown("### 📐 Comparación con Planetas Conocidos")
        col1, col2, col3, col4 = st.columns(4)
        
        planets_ref = [
            ("🌍 Tierra", 1.0, "blue"),
            ("🔴 Marte", 0.53, "red"),
            ("🪐 Júpiter", 11.2, "orange"),
            (f"✨ {planet_type.split()[1] if len(planet_type.split()) > 1 else 'Candidato'}", estimated_radius_earth, "purple")
        ]
        
        for col, (name, radius, color) in zip([col1, col2, col3, col4], planets_ref):
            with col:
                circle_size = min(100, max(30, radius * 8))
                st.markdown(f"""
                <div style='text-align: center;'>
                    <div style='width: {circle_size}px; height: {circle_size}px; 
                                background: {color}; border-radius: 50%; 
                                margin: 0 auto; box-shadow: 0 0 20px {color};'></div>
                    <p style='margin-top: 0.5rem; font-size: 0.9rem;'>{name}</p>
                    <p style='color: #888; font-size: 0.8rem;'>{radius:.2f} R⊕</p>
                </div>
                """, unsafe_allow_html=True)

def generate_pdf_report(prediction_data, lightcurve_data):
    """
    Genera un reporte PDF de los resultados (simulado).
    En una implementación real, usaría ReportLab.
    """
    try:
        from reportlab.pdfgen import canvas
        from reportlab.lib.pagesizes import letter
        import io
        
        buffer = io.BytesIO()
        c = canvas.Canvas(buffer, pagesize=letter)
        width, height = letter
        
        # Título
        c.setFont("Helvetica-Bold", 20)
        c.drawString(50, height - 50, "ExoHunter - Reporte de Análisis")
        
        # Fecha
        c.setFont("Helvetica", 12)
        c.drawString(50, height - 80, f"Fecha de análisis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        
        # Resultados
        y_pos = height - 120
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_pos, "Resultados del Análisis:")
        
        y_pos -= 30
        c.setFont("Helvetica", 12)
        result_text = f"Predicción: {prediction_data.get('prediction_label', 'N/A')}"
        c.drawString(50, y_pos, result_text)
        
        y_pos -= 20
        confidence_text = f"Confianza: {prediction_data.get('confidence', 0):.1%}"
        c.drawString(50, y_pos, confidence_text)
        
        if prediction_data.get('suggested_period_days'):
            y_pos -= 20
            period_text = f"Periodo sugerido: {prediction_data['suggested_period_days']:.3f} días"
            c.drawString(50, y_pos, period_text)
        
        # Métricas
        y_pos -= 40
        c.setFont("Helvetica-Bold", 14)
        c.drawString(50, y_pos, "Métricas de la Curva:")
        
        metrics = prediction_data.get('metrics', {})
        for key, value in metrics.items():
            y_pos -= 20
            if y_pos < 50:  # Nueva página si es necesario
                c.showPage()
                y_pos = height - 50
            c.setFont("Helvetica", 12)
            c.drawString(50, y_pos, f"{key}: {value}")
        
        c.save()
        buffer.seek(0)
        return buffer.getvalue()
        
    except ImportError:
        # Si ReportLab no está disponible, crear reporte de texto simple
        report_text = f"""
ExoHunter - Reporte de Análisis
Fecha: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

RESULTADOS:
- Predicción: {prediction_data.get('prediction_label', 'N/A')}
- Confianza: {prediction_data.get('confidence', 0):.1%}
- Periodo sugerido: {prediction_data.get('suggested_period_days', 'N/A')} días

MÉTRICAS:
"""
        for key, value in prediction_data.get('metrics', {}).items():
            report_text += f"- {key}: {value}\n"
        
        return report_text.encode('utf-8')

def main():
    """Función principal de la aplicación."""
    
    # Header principal
    st.markdown('<div class="main-header">🌌 ExoHunter</div>', unsafe_allow_html=True)
    st.markdown('<div class="subtitle">Detecta exoplanetas en tránsito usando IA • Space Apps Challenge 2025</div>', unsafe_allow_html=True)
    
    # Verificar estado de la API
    api_status = check_api_status()
    
    if not api_status:
        st.warning("⚠️ La API de análisis no está disponible. Inicia el backend con: `python api/main.py`")
    
    # Tabs para diferentes modos
    tab_ai, tab1, tab2, tab3, tab_interpretar, tab_datos, tab_docs = st.tabs([
        "🤖 Exoplanet Checker (AI)", 
        "🔬 Analizar Curva de Luz", 
        "🌍 Buscar Exoplanetas NASA", 
        "🚀 Visualización 3D",
        "📚 Cómo Interpretar",
        "📊 Datos de Ejemplo",
        "📖 Documentación NASA"
    ])
    
    # Tab AI: NASA Space Apps Challenge - Exoplanet Checker
    with tab_ai:
        # Context banner
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; 
                    border-radius: 15px; 
                    margin-bottom: 2rem;
                    box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);">
            <h2 style="color: white; margin: 0;">🌟 Exoplanet AI Classifier</h2>
            <p style="color: #e0e0e0; margin-top: 1rem; font-size: 1.1rem;">
            We analyze stellar light curves to look for tiny dips in brightness—"transit trails"—that reveal exoplanets. 
            Using open NASA data (Kepler/TESS) and our AI model, this tool classifies a target as <strong>Confirmed</strong> 
            or <strong>Not confirmed</strong> and shows class probabilities to guide follow-up.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col_input, col_preview = st.columns([1, 1])
        
        with col_input:
            st.subheader("📁 Upload & Input")
            
            # File upload
            upload_type = st.radio(
                "Input method:",
                ["Upload file", "KOI/TOI identifier"],
                horizontal=True
            )
            
            time_data_ai = None
            flux_data_ai = None
            
            if upload_type == "Upload file":
                uploaded_file_ai = st.file_uploader(
                    "Select light curve file",
                    type=['csv', 'npz'],
                    help="CSV: requires 'time,flux' header. NPZ: must contain 'time' and 'flux' arrays",
                    key="ai_uploader"
                )
                
                if uploaded_file_ai is not None:
                    file_size_mb = uploaded_file_ai.size / (1024 * 1024)
                    
                    # Validate file size (25 MB limit)
                    if file_size_mb > 25:
                        st.error(f"❌ File too large: {file_size_mb:.1f} MB. Maximum: 25 MB")
                    else:
                        try:
                            if uploaded_file_ai.name.endswith('.csv'):
                                # Read CSV
                                df_ai = pd.read_csv(uploaded_file_ai, comment='#')
                                
                                # Validate columns
                                if 'time' not in df_ai.columns or 'flux' not in df_ai.columns:
                                    st.error(f"❌ CSV must have 'time' and 'flux' columns. Found: {', '.join(df_ai.columns)}")
                                else:
                                    # Convert to numeric
                                    df_ai['time'] = pd.to_numeric(df_ai['time'], errors='coerce')
                                    df_ai['flux'] = pd.to_numeric(df_ai['flux'], errors='coerce')
                                    df_ai = df_ai.dropna(subset=['time', 'flux'])
                                    
                                    if len(df_ai) < 10:
                                        st.error(f"❌ Insufficient valid data points: {len(df_ai)}. Minimum: 10")
                                    else:
                                        time_data_ai = df_ai['time'].values
                                        flux_data_ai = df_ai['flux'].values
                                        st.success(f"✅ CSV loaded: {len(time_data_ai)} data points")
                                        
                            elif uploaded_file_ai.name.endswith('.npz'):
                                # Read NPZ
                                npz_data = np.load(uploaded_file_ai)
                                
                                if 'time' not in npz_data or 'flux' not in npz_data:
                                    st.error(f"❌ NPZ must contain 'time' and 'flux' arrays. Found: {', '.join(npz_data.files)}")
                                else:
                                    time_data_ai = npz_data['time']
                                    flux_data_ai = npz_data['flux']
                                    
                                    if len(time_data_ai) < 10 or len(flux_data_ai) < 10:
                                        st.error(f"❌ Insufficient data points. Minimum: 10")
                                    else:
                                        st.success(f"✅ NPZ loaded: {len(time_data_ai)} data points")
                                        
                        except Exception as e:
                            st.error(f"❌ Error reading file: {str(e)}")
            
            else:  # KOI/TOI identifier
                st.info("ℹ️ KOI/TOI fetching is not yet implemented. Please use file upload.")
                koi_input = st.text_input(
                    "Enter KOI/TOI identifier",
                    placeholder="e.g., K00001.01, TOI-700",
                    disabled=True
                )
            
            st.markdown("---")
            
            # Optional inputs
            st.markdown("**Optional parameters**")
            
            col_period, col_auto = st.columns([3, 1])
            with col_period:
                orbital_period = st.number_input(
                    "Orbital period (days)",
                    min_value=0.0,
                    value=0.0,
                    step=0.1,
                    help="Leave 0 to auto-estimate"
                )
            with col_auto:
                st.markdown("<br>", unsafe_allow_html=True)
                auto_estimate = st.checkbox("Auto-estimate", value=True if orbital_period == 0.0 else False)
            
            with st.expander("⚙️ Physical features (optional)", expanded=False):
                pl_trandurh = st.number_input("Transit duration (hours)", min_value=0.0, value=0.0, step=0.1)
                pl_trandep = st.number_input("Transit depth (ppm)", min_value=0.0, value=0.0, step=1.0)
                pl_rade = st.number_input("Planet radius (Earth radii)", min_value=0.0, value=0.0, step=0.1)
            
            st.markdown("---")
            
            # Classify button
            if st.button("🚀 Classify", type="primary", use_container_width=True):
                if time_data_ai is None or flux_data_ai is None:
                    st.error("❌ Please upload a light curve file first")
                else:
                    with st.spinner("🔬 Analyzing with AI models..."):
                        try:
                            # Normalize flux by median (client-side)
                            flux_array = np.asarray(flux_data_ai, dtype=float)
                            flux_median = np.median(flux_array)
                            flux_normalized = flux_array / flux_median
                            
                            # Prepare payload
                            payload = {
                                "time": time_data_ai.tolist(),
                                "flux": flux_normalized.tolist()
                            }
                            
                            # Add period if provided
                            if orbital_period > 0 and not auto_estimate:
                                payload["period"] = float(orbital_period)
                            elif auto_estimate:
                                payload["estimate_period"] = True
                            
                            # Add physical features if provided
                            if pl_trandurh > 0:
                                payload["pl_trandurh"] = float(pl_trandurh)
                            if pl_trandep > 0:
                                payload["pl_trandep"] = float(pl_trandep)
                            if pl_rade > 0:
                                payload["pl_rade"] = float(pl_rade)
                            
                            # Call /predict API
                            response = requests.post(
                                f"{API_BASE_URL}/predict",
                                json=payload,
                                timeout=30
                            )
                            
                            if response.status_code == 200:
                                result = response.json()
                                
                                # Store result in session state for preview column
                                st.session_state['ai_result'] = result
                                st.session_state['ai_time'] = time_data_ai
                                st.session_state['ai_flux'] = flux_normalized
                                
                                st.success("✅ Classification complete!")
                                st.rerun()
                            else:
                                st.error(f"❌ API error: {response.status_code} - {response.text}")
                                
                        except requests.exceptions.Timeout:
                            st.error("❌ Request timeout. The API took too long to respond.")
                        except requests.exceptions.ConnectionError:
                            st.error("❌ Cannot connect to API. Make sure it's running at http://localhost:8000")
                        except Exception as e:
                            st.error(f"❌ Error: {str(e)}")
        
        with col_preview:
            st.subheader("📊 Preview & Results")
            
            # Show light curve preview if data is loaded
            if time_data_ai is not None and flux_data_ai is not None:
                # Normalize for preview
                flux_array = np.asarray(flux_data_ai, dtype=float)
                flux_median = np.median(flux_array)
                flux_preview = flux_array / flux_median
                
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    x=time_data_ai,
                    y=flux_preview,
                    mode='lines',
                    name='Normalized Flux',
                    line=dict(color='#4ECDC4', width=1)
                ))
                fig.update_layout(
                    title="Light Curve Preview",
                    xaxis_title="Time (days)",
                    yaxis_title="Normalized Flux",
                    height=300,
                    template="plotly_dark",
                    margin=dict(l=40, r=40, t=40, b=40)
                )
                st.plotly_chart(fig, use_container_width=True)
            
            # Show results if available
            if 'ai_result' in st.session_state:
                result = st.session_state['ai_result']
                
                st.markdown("### 🎯 Classification Result")
                
                # Get prediction
                prediction = result.get('prediction', '').upper()
                confidence = result.get('confidence', 0) * 100
                probabilities = result.get('probabilities', {})
                
                # Determine if confirmed or not
                is_confirmed = prediction == 'CONFIRMED'
                
                # Display main result
                if is_confirmed:
                    st.markdown(f"""
                    <div class="result-confirmed">
                        ✅ CONFIRMED EXOPLANET
                        <div style="font-size: 1rem; margin-top: 0.5rem; opacity: 0.9;">
                            Confidence: {confidence:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    status_label = "CANDIDATE" if prediction == 'CANDIDATE' else "FALSE POSITIVE"
                    css_class = "result-candidate" if prediction == 'CANDIDATE' else "result-false-positive"
                    st.markdown(f"""
                    <div class="{css_class}">
                        ⚠️ NOT CONFIRMED ({status_label})
                        <div style="font-size: 1rem; margin-top: 0.5rem; opacity: 0.9;">
                            Confidence: {confidence:.1f}%
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                
                # Display per-class probabilities
                st.markdown("### 📊 Per-Class Probabilities")
                
                prob_confirmed = probabilities.get('confirmed', 0) * 100
                prob_candidate = probabilities.get('candidate', 0) * 100
                prob_false_positive = probabilities.get('false_positive', 0) * 100
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Confirmed", f"{prob_confirmed:.1f}%", 
                             delta="Primary" if prediction == 'CONFIRMED' else None)
                with col2:
                    st.metric("Candidate", f"{prob_candidate:.1f}%",
                             delta="Primary" if prediction == 'CANDIDATE' else None)
                with col3:
                    st.metric("False Positive", f"{prob_false_positive:.1f}%",
                             delta="Primary" if prediction == 'FALSE_POSITIVE' else None)
                
                # Probability chart
                fig_prob = go.Figure(data=[
                    go.Bar(
                        x=['Confirmed', 'Candidate', 'False Positive'],
                        y=[prob_confirmed, prob_candidate, prob_false_positive],
                        marker_color=['#00C851', '#FFB347', '#FF5252'],
                        text=[f"{prob_confirmed:.1f}%", f"{prob_candidate:.1f}%", f"{prob_false_positive:.1f}%"],
                        textposition='auto',
                    )
                ])
                fig_prob.update_layout(
                    title="Probability Distribution",
                    yaxis_title="Probability (%)",
                    height=300,
                    template="plotly_dark",
                    showlegend=False,
                    margin=dict(l=40, r=40, t=40, b=40)
                )
                st.plotly_chart(fig_prob, use_container_width=True)
                
                # Additional info if available
                if 'bls_period' in result and result['bls_period']:
                    st.info(f"🔍 **Detected orbital period:** {result['bls_period']:.3f} days (BLS algorithm)")
    
    # Tab 1: Análisis de curva de luz (funcionalidad original)
    with tab1:
        # Sidebar para configuración
        with st.sidebar:
            st.header("⚙️ Configuración")
            
            # Selector de modo de entrada
            input_mode = st.selectbox(
                "Método de entrada:",
                ["📁 Subir archivo CSV", "📊 Datos de demostración", "✏️ Entrada manual"]
            )
            
            st.markdown("---")
        
        # Parámetros avanzados
        with st.expander("Parámetros Avanzados"):
            search_period_min = st.number_input("Periodo mínimo (días)", value=0.5, min_value=0.1, max_value=100.0)
            search_period_max = st.number_input("Periodo máximo (días)", value=50.0, min_value=1.0, max_value=1000.0)
            detection_threshold = st.slider("Umbral de detección", 0.1, 0.9, 0.5, 0.1)
        
        st.markdown("---")
        
        # Información del sistema
        st.markdown("### 🔧 Estado del Sistema")
        if api_status:
            st.success("✅ API conectada")
        else:
            st.error("❌ API desconectada")
        
    
    # Contenido principal
    time_data = None
    flux_data = None
    data_description = ""
    
    # Procesamiento según modo de entrada seleccionado
    if input_mode == "📁 Subir archivo CSV":
        st.header("📁 Subir Archivo CSV")
        st.markdown("""
        Sube uno de estos tipos de archivo:
        - **Curva de luz**: columnas `time` y `flux` para análisis de tránsitos
        - **Catálogo NASA**: archivos del NASA Exoplanet Archive (formato automático)
        """)
        
        uploaded_file = st.file_uploader(
            "Seleccionar archivo",
            type=['csv'],
            help="Acepta curvas de luz (time,flux) o catálogos NASA con comentarios #"
        )
        
        if uploaded_file is not None:
            try:
                # Primero, intentar leer con pandas ignorando comentarios #
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, comment='#', on_bad_lines='skip')
                
                # Detectar tipo de archivo
                is_nasa_catalog = False
                is_light_curve = False
                
                # Verificar si es un catálogo NASA (buscar columnas típicas)
                nasa_columns = ['kepid', 'koi_disposition', 'pl_name', 'hostname', 'koi_period', 'koi_prad', 'pl_orbper', 'pl_rade']
                if any(col in df.columns for col in nasa_columns):
                    is_nasa_catalog = True
                    st.success(f"✅ **Catálogo NASA detectado** - {len(df)} registros encontrados")
                elif 'time' in df.columns and 'flux' in df.columns:
                    is_light_curve = True
                    st.success(f"✅ **Curva de luz detectada** - {len(df)} puntos de datos")
                
                # ==== PROCESAMIENTO DE CATÁLOGO NASA ====
                if is_nasa_catalog:
                    st.markdown("---")
                    st.subheader("📊 Explorador de Catálogo NASA")
                    
                    # Mostrar información del catálogo
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.metric("Total de registros", len(df))
                    with col2:
                        st.metric("Columnas disponibles", len(df.columns))
                    with col3:
                        # Detectar disposición si existe
                        if 'koi_disposition' in df.columns:
                            confirmed = len(df[df['koi_disposition'] == 'CONFIRMED'])
                            st.metric("Confirmados", confirmed)
                        elif 'pl_name' in df.columns:
                            st.metric("Exoplanetas", len(df[df['pl_name'].notna()]))
                    
                    # Vista previa de columnas
                    with st.expander("📋 Ver columnas disponibles", expanded=False):
                        cols_info = pd.DataFrame({
                            'Columna': df.columns,
                            'Tipo': df.dtypes.values,
                            'Valores no-nulos': [df[col].notna().sum() for col in df.columns]
                        })
                        st.dataframe(cols_info, use_container_width=True)
                    
                    # Filtros dinámicos
                    st.markdown("### 🔍 Filtros")
                    
                    filter_col1, filter_col2 = st.columns(2)
                    
                    df_filtered: pd.DataFrame = df.copy()
                    
                    # Filtro por disposición (si existe)
                    if 'koi_disposition' in df.columns:
                        with filter_col1:
                            dispositions = df['koi_disposition'].dropna().unique().tolist()
                            selected_disp = st.multiselect(
                                "Disposición",
                                options=dispositions,
                                default=dispositions
                            )
                            if selected_disp:
                                df_filtered = pd.DataFrame(df_filtered[df_filtered['koi_disposition'].isin(selected_disp)])
                    
                    # Filtro por período orbital (si existe)
                    period_col = None
                    for col in ['koi_period', 'pl_orbper']:
                        if col in df.columns:
                            period_col = col
                            break
                    
                    if period_col:
                        with filter_col2:
                            period_series = pd.Series(df_filtered[period_col]).dropna()
                            if len(period_series) > 0:
                                period_min = float(period_series.min())
                                period_max = float(period_series.max())
                                selected_period = st.slider(
                                    f"Período orbital [{period_col}] (días)",
                                    min_value=period_min,
                                    max_value=period_max,
                                    value=(period_min, period_max)
                                )
                                df_filtered = pd.DataFrame(df_filtered[
                                    (df_filtered[period_col] >= selected_period[0]) &
                                    (df_filtered[period_col] <= selected_period[1])
                                ])
                    
                    st.info(f"📌 Mostrando {len(df_filtered)} de {len(df)} registros")
                    
                    # Tabla de datos filtrados
                    st.markdown("### 📋 Datos")
                    
                    # Seleccionar columnas clave para mostrar
                    display_cols = []
                    for col in ['pl_name', 'hostname', 'kepler_name', 'kepoi_name', 'koi_disposition', 
                                'koi_period', 'pl_orbper', 'koi_prad', 'pl_rade', 'koi_teq', 'pl_eqt',
                                'disc_year', 'discoverymethod', 'koi_kepmag']:
                        if col in df_filtered.columns:
                            display_cols.append(col)
                    
                    # Asegurar que df_filtered es un DataFrame
                    df_display = pd.DataFrame(df_filtered)
                    
                    if display_cols:
                        st.dataframe(
                            df_display[display_cols].head(100),
                            use_container_width=True
                        )
                        if len(df_display) > 100:
                            st.warning(f"⚠️ Mostrando solo las primeras 100 filas de {len(df_display)}")
                    else:
                        st.dataframe(df_display.head(100), use_container_width=True)
                    
                    # Opción de descarga
                    st.markdown("### 💾 Exportar")
                    csv_export = df_display.to_csv(index=False)
                    st.download_button(
                        label="⬇️ Descargar datos filtrados (CSV)",
                        data=csv_export,
                        file_name=f"nasa_catalog_filtered_{len(df_filtered)}_records.csv",
                        mime="text/csv"
                    )
                    
                    # Detener el flujo aquí para catálogos NASA
                    st.stop()
                
                # ==== PROCESAMIENTO DE CURVA DE LUZ ====
                if is_light_curve or not is_nasa_catalog:
                    # Ya tenemos df cargado, solo procesamos como curva de luz
                    if 'time' not in df.columns or 'flux' not in df.columns:
                        st.error(f"""❌ El archivo no contiene columnas 'time' y 'flux'
                        
📋 **Columnas encontradas:** {', '.join(df.columns[:10])}

💡 **Tip:** Para análisis de curvas de luz, necesitas un archivo CSV con columnas `time` y `flux`.""")
                    else:
                        # Mostrar vista previa
                        st.info(f"📋 Filas encontradas en el archivo: **{len(df)}**")
                        
                        with st.expander("👀 Ver vista previa de los datos leídos", expanded=False):
                            st.dataframe(df.head(10), use_container_width=True)
                        
                        # Convertir a numérico y eliminar filas con valores inválidos
                        df['time'] = pd.to_numeric(df['time'], errors='coerce')
                        df['flux'] = pd.to_numeric(df['flux'], errors='coerce')
                        df_clean = df.dropna(subset=['time', 'flux'])
                        
                        if len(df_clean) < 10:
                            skipped = len(df) - len(df_clean)
                            st.error(f"""❌ **Se requieren al menos 10 puntos de datos válidos**
                            
**Estado de tu archivo:**
- 📊 Filas totales leídas: {len(df)}
- ✅ Filas con datos válidos (numéricos): {len(df_clean)}
- ❌ Filas descartadas (datos inválidos): {skipped}

**Problema:** Después de limpiar valores no numéricos, solo quedan **{len(df_clean)} puntos válidos**. Necesitamos al menos **10 puntos**.

**Posibles causas:**
1. El archivo tiene texto o caracteres especiales en las columnas de datos
2. Hay muchas filas vacías o con valores faltantes
3. El archivo es muy corto (menos de 10 filas de datos reales)

**Formato esperado del CSV:**
```
time,flux
0.0,1.002
0.1,0.998
0.2,1.001
... (al menos 10 filas)
```

💡 **Tip:** Revisa la vista previa arriba para ver qué se leyó del archivo.""")
                        else:
                            time_data = df_clean['time'].values.astype(float)
                            flux_data = df_clean['flux'].values.astype(float)
                            data_description = f"Archivo subido: {uploaded_file.name}"
                            
                            skipped = len(df) - len(df_clean)
                            if skipped > 0:
                                st.warning(f"⚠️ Se omitieron {skipped} líneas con datos inválidos")
                            
                            st.success(f"✅ Archivo cargado: {len(time_data)} puntos de datos válidos")
                    
            except Exception as e:
                st.error(f"❌ Error leyendo archivo: {str(e)}")
    
    elif input_mode == "📊 Datos de demostración":
        st.header("📊 Curvas de Demostración")
        st.markdown("Selecciona una curva de luz de ejemplo para análisis")
        
        demo_data = load_demo_data()
        
        if demo_data:
            selected_demo = st.selectbox(
                "Seleccionar ejemplo:",
                list(demo_data.keys())
            )
            
            if selected_demo:
                demo = demo_data[selected_demo]
                time_data = demo['time']
                flux_data = demo['flux']
                data_description = demo['description']
                st.info(f"📈 {data_description}")
        else:
            st.warning("⚠️ No hay datos de demostración disponibles. Genera algunos con: `python data/generate_synthetic.py`")
    
    elif input_mode == "✏️ Entrada manual":
        st.header("✏️ Entrada Manual de Datos")
        st.markdown("Ingresa los datos de tiempo y flujo manualmente o especifica parámetros del exoplaneta")
        
        manual_mode = st.radio(
            "Modo de entrada manual:",
            ["Pegar arrays de datos", "Especificar parámetros del exoplaneta"]
        )
        
        if manual_mode == "Pegar arrays de datos":
            col1, col2 = st.columns(2)
            
            with col1:
                time_input = st.text_area(
                    "Vector de tiempo (separado por comas)",
                    placeholder="0.0, 0.1, 0.2, 0.3, ...",
                    height=150
                )
            
            with col2:
                flux_input = st.text_area(
                    "Vector de flujo (separado por comas)",
                    placeholder="1.0, 0.998, 1.002, 0.985, ...",
                    height=150
                )
            
            if time_input and flux_input:
                try:
                    time_data = np.array([float(x.strip()) for x in time_input.split(',') if x.strip()])
                    flux_data = np.array([float(x.strip()) for x in flux_input.split(',') if x.strip()])
                    
                    if len(time_data) != len(flux_data):
                        st.error("❌ Los vectores de tiempo y flujo deben tener la misma longitud")
                    elif len(time_data) < 10:
                        st.error("❌ Se requieren al menos 10 puntos de datos")
                    else:
                        data_description = f"Datos manuales: {len(time_data)} puntos"
                        st.success(f"✅ Datos cargados: {len(time_data)} puntos")
                        
                except ValueError:
                    st.error("❌ Error en el formato de los datos. Usa números separados por comas.")
        
        else:  # Especificar parámetros del exoplaneta
            st.markdown("**Especifica las características del exoplaneta que buscas:**")
            
            col1, col2 = st.columns(2)
            with col1:
                target_period = st.number_input("Periodo orbital esperado (días)", value=3.5, min_value=0.5, max_value=100.0)
                target_depth = st.slider("Profundidad del tránsito esperada (%)", 0.1, 5.0, 1.0, 0.1)
            
            with col2:
                noise_level = st.slider("Nivel de ruido esperado", 0.001, 0.01, 0.002, 0.001)
                duration_hours = st.number_input("Duración del tránsito (horas)", value=3.0, min_value=0.5, max_value=12.0)
            
            if st.button("🎯 Generar Curva Objetivo"):
                # Generar curva sintética con parámetros especificados
                time_span = target_period * 5  # 5 periodos
                time_data = np.linspace(0, time_span, 1000)
                flux_data = np.ones_like(time_data)
                
                # Añadir tránsitos
                duration_days = duration_hours / 24
                for i in range(5):  # 5 tránsitos
                    transit_start = i * target_period
                    transit_end = transit_start + duration_days
                    transit_mask = (time_data >= transit_start) & (time_data <= transit_end)
                    flux_data[transit_mask] = 1.0 - (target_depth / 100)
                
                # Añadir ruido
                flux_data += np.random.normal(0, noise_level, len(flux_data))
                
                data_description = f"Curva objetivo: P={target_period}d, profundidad={target_depth}%"
                st.success("✅ Curva objetivo generada")
    
    # Mostrar preview de datos si están disponibles
    if time_data is not None and flux_data is not None:
        st.markdown("---")
        st.header("👁️ Preview de los Datos")
        
        # Gráfico de preview
        preview_fig = create_lightcurve_plot(time_data, flux_data, title=f"Preview: {data_description}")
        st.plotly_chart(preview_fig, use_container_width=True)
        
        # Estadísticas básicas
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Puntos de Datos", f"{len(time_data):,}")
        with col2:
            st.metric("⏱️ Duración", f"{time_data.max() - time_data.min():.1f} días")
        with col3:
            st.metric("📈 Flujo Promedio", f"{np.mean(flux_data):.6f}")
        with col4:
            st.metric("📉 Desviación Est.", f"{np.std(flux_data):.6f}")
        
        # Botón de análisis
        st.markdown("---")
        
        col1, col2, col3 = st.columns([2, 1, 2])
        with col2:
            analyze_button = st.button("🔍 **Analizar Curva**", type="primary")
        
        if analyze_button and api_status:
            with st.spinner("🤖 Analizando curva de luz con IA..."):
                
                # Preparar datos para la API
                json_data = {
                    "time": time_data.tolist(),
                    "flux": flux_data.tolist()
                }
                
                # Llamar a la API
                prediction = predict_transit(json_data=json_data)
                
                if prediction:
                    st.markdown("---")
                    st.header("🎯 Resultados del Análisis")
                    
                    # Mostrar resultado principal con 3 categorías
                    label = prediction.get('prediction_label', 'unknown')
                    class_name = prediction.get('prediction_class', 'Desconocido')
                    confidence = prediction.get('confidence', 0)
                    
                    # Seleccionar estilo según clasificación
                    if label == 'confirmed':
                        icon = "✅"
                        message = "EXOPLANETA CONFIRMADO"
                        css_class = "result-confirmed"
                    elif label == 'candidate':
                        icon = "🔍"
                        message = "CANDIDATO A EXOPLANETA"
                        css_class = "result-candidate"
                    else:  # false_positive
                        icon = "❌"
                        message = "FALSO POSITIVO"
                        css_class = "result-false-positive"
                    
                    st.markdown(f"""
                    <div class="{css_class}">
                        {icon} {message}
                        <br>Confianza: {confidence:.1%}
                    </div>
                    """, unsafe_allow_html=True)
                    
                    # Mostrar probabilidades de cada clase
                    if 'class_probabilities' in prediction:
                        st.markdown("#### 📊 Probabilidades por Categoría")
                        probs = prediction['class_probabilities']
                        
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            conf_prob = probs.get('Confirmado', 0)
                            st.metric("✅ Confirmado", f"{conf_prob:.1%}", 
                                     delta=f"{conf_prob-0.33:.1%}" if conf_prob > 0.33 else None,
                                     delta_color="normal")
                        with col2:
                            cand_prob = probs.get('Candidato', 0)
                            st.metric("🔍 Candidato", f"{cand_prob:.1%}",
                                     delta=f"{cand_prob-0.33:.1%}" if cand_prob > 0.33 else None,
                                     delta_color="normal")
                        with col3:
                            fp_prob = probs.get('Falso Positivo', 0)
                            st.metric("❌ Falso Positivo", f"{fp_prob:.1%}",
                                     delta=f"{fp_prob-0.33:.1%}" if fp_prob > 0.33 else None,
                                     delta_color="inverse")
                    
                    # Sección de Interpretabilidad del Modelo
                    if 'feature_importance' in prediction or 'explanation' in prediction:
                        st.markdown("---")
                        with st.expander("🔍 ¿Por qué esta clasificación? (Interpretabilidad del Modelo)", expanded=True):
                            
                            # Explicación textual del modelo
                            if 'explanation' in prediction and prediction['explanation']:
                                st.info(f"**💡 Explicación del Modelo:**\n\n{prediction['explanation']}")
                            
                            # Gráfica de Feature Importance
                            if 'feature_importance' in prediction and prediction['feature_importance']:
                                st.markdown("#### 📊 Importancia de Características")
                                
                                feature_importance_fig = create_feature_importance_plot(
                                    prediction['feature_importance'],
                                    prediction.get('feature_values')
                                )
                                st.plotly_chart(feature_importance_fig, use_container_width=True)
                                
                                st.caption("💡 **Cómo interpretar:** Las barras muestran qué tan importante fue cada característica para la decisión del modelo. Características en verde tuvieron mayor peso en la clasificación.")
                            
                            # Tabla de Valores de Features
                            if 'feature_values' in prediction and prediction['feature_values']:
                                st.markdown("#### 📋 Valores Detectados de Características")
                                
                                # Mapeo de nombres y unidades
                                feature_info = {
                                    'koi_score': ('Score de Confianza', '', lambda x: f"{x:.3f}"),
                                    'koi_model_snr': ('Señal/Ruido (SNR)', '', lambda x: f"{x:.2f}"),
                                    'koi_prad': ('Radio Planetario', 'R⊕', lambda x: f"{x:.2f}"),
                                    'koi_period': ('Periodo Orbital', 'días', lambda x: f"{x:.2f}"),
                                    'koi_depth': ('Profundidad de Tránsito', 'ppm', lambda x: f"{x:.1f}"),
                                    'koi_duration': ('Duración de Tránsito', 'horas', lambda x: f"{x:.2f}")
                                }
                                
                                # Crear datos de tabla
                                table_data = []
                                feature_importance = prediction.get('feature_importance', {})
                                
                                for feature_key, value in prediction['feature_values'].items():
                                    if feature_key in feature_info:
                                        name, unit, formatter = feature_info[feature_key]
                                        formatted_value = formatter(value)
                                        if unit:
                                            formatted_value += f" {unit}"
                                        
                                        importance = feature_importance.get(feature_key, 0) * 100
                                        
                                        table_data.append({
                                            'Característica': name,
                                            'Valor Detectado': formatted_value,
                                            'Importancia': f"{importance:.1f}%"
                                        })
                                
                                # Ordenar por importancia
                                table_data.sort(key=lambda x: float(x['Importancia'].rstrip('%')), reverse=True)
                                
                                # Mostrar tabla
                                df_features = pd.DataFrame(table_data)
                                st.dataframe(df_features, use_container_width=True, hide_index=True)
                                
                                st.caption("💡 **Nota:** Estos valores fueron extraídos de la curva de luz y utilizados por el modelo para hacer la predicción.")
                    
                    # Métricas detalladas
                    col1, col2, col3, col4 = st.columns(4)
                    metrics = prediction.get('metrics', {})
                    
                    with col1:
                        st.metric("🔊 SNR", f"{metrics.get('snr', 0):.1f}")
                    with col2:
                        st.metric("📉 Profundidad", f"{metrics.get('depth', 0):.1%}")
                    with col3:
                        duration = metrics.get('duration_hours', 0)
                        st.metric("⏰ Duración", f"{duration:.1f}h" if duration > 0 else "N/A")
                    with col4:
                        period = prediction.get('suggested_period_days')
                        st.metric("🔄 Periodo", f"{period:.2f}d" if period else "N/A")
                    
                    # Gráficos de análisis
                    st.subheader("📊 Análisis Detallado")
                    
                    # Gráfico principal con tránsitos marcados
                    main_fig = create_lightcurve_plot(
                        time_data, 
                        flux_data, 
                        transit_windows=prediction.get('transit_windows', []),
                        title="Curva de Luz con Tránsitos Detectados"
                    )
                    st.plotly_chart(main_fig, use_container_width=True)
                    
                    # Curva plegada por fase si hay periodo detectado
                    if prediction.get('suggested_period_days'):
                        phase_fig = create_phase_folded_plot(
                            time_data, 
                            flux_data, 
                            prediction['suggested_period_days']
                        )
                        if phase_fig:
                            st.plotly_chart(phase_fig, use_container_width=True)
                    
                    # Botón de "Ir al Exoplaneta" solo para confirmed y candidate
                    if label in ['confirmed', 'candidate']:
                        st.markdown("---")
                        
                        col1, col2, col3 = st.columns([1, 2, 1])
                        with col2:
                            if st.button("🚀 **Ir al Exoplaneta**", type="primary"):
                                planet_data = {
                                    'period': f"{prediction.get('suggested_period_days', 0):.2f}",
                                    'depth': metrics.get('depth', 0),
                                    'snr': metrics.get('snr', 0),
                                    'confidence': prediction.get('confidence', 0)
                                }
                                simulate_exoplanet_journey(planet_data)
                    
                    # Sección de exportación
                    st.markdown("---")
                    st.subheader("📄 Exportar Resultados")
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        # Exportar como JSON
                        json_results = json.dumps(prediction, indent=2)
                        st.download_button(
                            label="📥 Descargar JSON",
                            data=json_results,
                            file_name=f"exohunter_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json"
                        )
                    
                    with col2:
                        # Exportar como PDF
                        try:
                            pdf_data = generate_pdf_report(prediction, {'time': time_data, 'flux': flux_data})
                            st.download_button(
                                label="📄 Descargar Reporte PDF",
                                data=pdf_data,
                                file_name=f"exohunter_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                mime="application/pdf"
                            )
                        except Exception as e:
                            st.warning("⚠️ Reporte PDF no disponible. Descarga el JSON como alternativa.")
                
                else:
                    st.error("❌ Error al analizar los datos. Verifique la conexión con la API.")
        
        elif analyze_button and not api_status:
            st.error("❌ No se puede analizar: la API no está disponible.")
    
    # Tab 2: Buscar exoplanetas en NASA Archive
    with tab2:
        st.header("🔍 Buscar Exoplanetas en Archivo NASA")
        st.markdown("Busca exoplanetas confirmados por especificaciones o explora datos reales")
        
        # Modo de búsqueda
        search_mode = st.radio(
            "Modo de búsqueda:",
            ["🎯 Por Especificaciones", "🌟 Explorar Top Exoplanetas"],
            horizontal=True
        )
        
        if search_mode == "🎯 Por Especificaciones":
            st.subheader("Especifica parámetros de búsqueda")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.markdown("**Periodo Orbital**")
                use_period = st.checkbox("Filtrar por periodo", value=True)
                if use_period:
                    period_min = st.number_input("Mínimo (días)", value=1.0, min_value=0.1, step=1.0)
                    period_max = st.number_input("Máximo (días)", value=365.0, min_value=1.0, step=10.0)
                else:
                    period_min = period_max = None
                
                st.markdown("**Radio del Planeta**")
                use_radius = st.checkbox("Filtrar por radio", value=False)
                if use_radius:
                    radius_min = st.number_input("Mínimo (R⊕)", value=0.5, min_value=0.1, step=0.1)
                    radius_max = st.number_input("Máximo (R⊕)", value=2.0, min_value=0.5, step=0.5)
                else:
                    radius_min = radius_max = None
            
            with col2:
                st.markdown("**Distancia del Sistema**")
                use_distance = st.checkbox("Filtrar por distancia", value=False)
                if use_distance:
                    dist_min = st.number_input("Mínimo (parsecs)", value=10.0, min_value=1.0, step=10.0)
                    dist_max = st.number_input("Máximo (parsecs)", value=100.0, min_value=10.0, step=10.0)
                else:
                    dist_min = dist_max = None
                
                st.markdown("**Resultados**")
                result_limit = st.slider("Máximo de resultados", 5, 100, 20, 5)
            
            if st.button("🔍 Buscar Exoplanetas", type="primary"):
                with st.spinner("Consultando NASA Exoplanet Archive..."):
                    from utils.nasa_exoplanet import query_exoplanets
                    
                    try:
                        df_results = query_exoplanets(
                            min_period=period_min if use_period else None,
                            max_period=period_max if use_period else None,
                            min_radius=radius_min if use_radius else None,
                            max_radius=radius_max if use_radius else None,
                            min_distance=dist_min if use_distance else None,
                            max_distance=dist_max if use_distance else None,
                            limit=result_limit
                        )
                        
                        if not df_results.empty:
                            st.success(f"✅ Se encontraron {len(df_results)} exoplanetas")
                            
                            # Mapa Estelar Interactivo
                            st.markdown("---")
                            st.subheader("🗺️ Mapa Estelar Interactivo")
                            st.markdown("Visualiza la posición de los exoplanetas en el cielo")
                            
                            from utils.nasa_exoplanet import create_sky_map
                            sky_map = create_sky_map(df_results, title=f"Posición de {len(df_results)} Exoplanetas")
                            
                            if sky_map:
                                st.plotly_chart(sky_map, use_container_width=True)
                                st.caption("💡 **Cómo leer el mapa:** Cada punto representa un exoplaneta. El tamaño indica el radio del planeta, el color muestra la distancia del sistema. Pasa el mouse sobre cada punto para ver detalles.")
                            else:
                                st.info("ℹ️ No hay suficientes datos de coordenadas para generar el mapa estelar")
                            
                            # Mostrar resultados en tabla
                            st.markdown("---")
                            st.subheader("📊 Tabla de Resultados")
                            
                            # Seleccionar columnas relevantes para mostrar
                            display_cols = ['pl_name', 'hostname', 'pl_orbper', 'pl_rade', 'sy_dist', 'disc_year']
                            available_cols = [col for col in display_cols if col in df_results.columns]
                            
                            if available_cols:
                                df_display = df_results[available_cols].copy()
                                # Renombrar columnas manualmente para evitar problemas de tipos
                                new_column_names = []
                                for col in df_display.columns:
                                    if col == 'pl_name':
                                        new_column_names.append('Planeta')
                                    elif col == 'hostname':
                                        new_column_names.append('Estrella')
                                    elif col == 'pl_orbper':
                                        new_column_names.append('Periodo (días)')
                                    elif col == 'pl_rade':
                                        new_column_names.append('Radio (R⊕)')
                                    elif col == 'sy_dist':
                                        new_column_names.append('Distancia (pc)')
                                    elif col == 'disc_year':
                                        new_column_names.append('Año Desc.')
                                    else:
                                        new_column_names.append(str(col))
                                df_display.columns = new_column_names
                                st.dataframe(
                                    df_display,
                                    use_container_width=True
                                )
                                
                                # Selector para ver detalles
                                st.markdown("---")
                                selected_planet = st.selectbox(
                                    "Ver detalles de:",
                                    df_results['pl_name'].tolist() if 'pl_name' in df_results.columns else []
                                )
                                
                                if selected_planet:
                                    planet_data = df_results[df_results['pl_name'] == selected_planet].iloc[0].to_dict()
                                    
                                    col1, col2, col3 = st.columns(3)
                                    
                                    with col1:
                                        st.metric("Periodo Orbital", f"{planet_data.get('pl_orbper', 'N/A'):.2f} días" if planet_data.get('pl_orbper') else "N/A")
                                        st.metric("Radio", f"{planet_data.get('pl_rade', 'N/A'):.2f} R⊕" if planet_data.get('pl_rade') else "N/A")
                                    
                                    with col2:
                                        st.metric("Masa", f"{planet_data.get('pl_masse', 'N/A'):.2f} M⊕" if planet_data.get('pl_masse') else "N/A")
                                        st.metric("Distancia", f"{planet_data.get('sy_dist', 'N/A'):.1f} pc" if planet_data.get('sy_dist') else "N/A")
                                    
                                    with col3:
                                        st.metric("Temp. Equilibrio", f"{planet_data.get('pl_eqt', 'N/A'):.0f} K" if planet_data.get('pl_eqt') else "N/A")
                                        st.metric("Año Descubrimiento", int(planet_data.get('disc_year', 0)) if planet_data.get('disc_year') else "N/A")
                                    
                                    st.info(f"**Método de descubrimiento:** {planet_data.get('discoverymethod', 'N/A')}")
                                    
                                    # Mapa 3D interactivo del sistema
                                    st.markdown("---")
                                    st.subheader("🌌 Visualización 3D del Sistema")
                                    
                                    # Parámetros orbitales
                                    period = planet_data.get('pl_orbper', 10)  # días
                                    radius_planet = planet_data.get('pl_rade', 1.0)  # radios terrestres
                                    
                                    # Crear órbita (circular simplificada)
                                    theta = np.linspace(0, 2*np.pi, 100)
                                    orbit_radius = 5  # AU simplificado para visualización
                                    orbit_x = orbit_radius * np.cos(theta)
                                    orbit_y = orbit_radius * np.sin(theta)
                                    orbit_z = np.zeros_like(theta)
                                    
                                    # Posición del planeta (en un punto de la órbita)
                                    planet_angle = np.pi / 4
                                    planet_x = orbit_radius * np.cos(planet_angle)
                                    planet_y = orbit_radius * np.sin(planet_angle)
                                    planet_z = 0
                                    
                                    # Crear figura 3D
                                    fig = go.Figure()
                                    
                                    # Estrella anfitriona (en el centro)
                                    fig.add_trace(go.Scatter3d(
                                        x=[0], y=[0], z=[0],
                                        mode='markers',
                                        marker=dict(size=20, color='yellow', symbol='circle'),
                                        name=f'⭐ {planet_data.get("hostname", "Estrella")}',
                                        hovertext=f'Estrella anfitriona'
                                    ))
                                    
                                    # Órbita
                                    fig.add_trace(go.Scatter3d(
                                        x=orbit_x, y=orbit_y, z=orbit_z,
                                        mode='lines',
                                        line=dict(color='cyan', width=2, dash='dash'),
                                        name='Órbita',
                                        hoverinfo='skip'
                                    ))
                                    
                                    # Planeta
                                    planet_size = max(10, min(radius_planet * 5, 30))  # Escalar para visualización
                                    fig.add_trace(go.Scatter3d(
                                        x=[planet_x], y=[planet_y], z=[planet_z],
                                        mode='markers',
                                        marker=dict(size=planet_size, color='blue', symbol='circle'),
                                        name=f'🌍 {selected_planet}',
                                        hovertext=f'Radio: {radius_planet:.2f} R⊕<br>Periodo: {period:.2f} días'
                                    ))
                                    
                                    # Configuración del layout
                                    fig.update_layout(
                                        title=f"Sistema {planet_data.get('hostname', 'Estelar')}",
                                        scene=dict(
                                            xaxis=dict(title='X (AU)', showgrid=True, gridcolor='gray'),
                                            yaxis=dict(title='Y (AU)', showgrid=True, gridcolor='gray'),
                                            zaxis=dict(title='Z (AU)', showgrid=True, gridcolor='gray'),
                                            bgcolor='#0a0a0a',
                                            camera=dict(
                                                eye=dict(x=1.5, y=1.5, z=1.2)
                                            )
                                        ),
                                        paper_bgcolor='#0a0a0a',
                                        plot_bgcolor='#0a0a0a',
                                        font=dict(color='white'),
                                        showlegend=True,
                                        height=600
                                    )
                                    
                                    st.plotly_chart(fig, use_container_width=True)
                                    
                                    st.caption("💡 Rotación interactiva: arrastra con el mouse. Zoom: scroll o doble click")
                        else:
                            st.warning("⚠️ No se encontraron exoplanetas con los criterios especificados")
                    
                    except Exception as e:
                        st.error(f"❌ Error consultando NASA Exoplanet Archive: {str(e)}")
                        st.info("Verifica tu conexión a internet o intenta con otros parámetros")
        
        else:  # Explorar Top Exoplanetas
            st.subheader("🌟 Explorar Exoplanetas Destacados")
            
            sort_option = st.selectbox(
                "Ordenar por:",
                ["Más recientes", "Más cercanos", "Más grandes"]
            )
            
            sort_map = {
                "Más recientes": "discovery_date",
                "Más cercanos": "distance",
                "Más grandes": "radius"
            }
            
            n_results = st.slider("Número de resultados", 5, 50, 10, 5)
            
            if st.button("🚀 Cargar Exoplanetas", type="primary"):
                with st.spinner("Consultando NASA Exoplanet Archive..."):
                    from utils.nasa_exoplanet import get_top_exoplanets
                    
                    try:
                        df_top = get_top_exoplanets(n=n_results, sort_by=sort_map[sort_option])
                        
                        if not df_top.empty:
                            st.success(f"✅ Cargados {len(df_top)} exoplanetas destacados")
                            
                            # Mapa Estelar Interactivo
                            st.markdown("---")
                            st.subheader("🗺️ Mapa Estelar Interactivo")
                            
                            from utils.nasa_exoplanet import create_sky_map
                            sky_map = create_sky_map(df_top, title=f"{len(df_top)} Exoplanetas Destacados")
                            
                            if sky_map:
                                st.plotly_chart(sky_map, use_container_width=True)
                                st.caption("💡 Pasa el mouse sobre cada punto para ver información detallada del exoplaneta")
                            
                            # Mostrar como cards
                            st.markdown("---")
                            st.subheader("📋 Lista Detallada")
                            for idx, row in df_top.iterrows():
                                with st.expander(f"🌍 {row.get('pl_name', 'Desconocido')} ({row.get('hostname', 'N/A')})"):
                                    col1, col2, col3 = st.columns(3)
                                    
                                    with col1:
                                        st.metric("Periodo", f"{row.get('pl_orbper', 'N/A'):.2f} días" if row.get('pl_orbper') else "N/A")
                                        st.metric("Radio", f"{row.get('pl_rade', 'N/A'):.2f} R⊕" if row.get('pl_rade') else "N/A")
                                    
                                    with col2:
                                        st.metric("Distancia", f"{row.get('sy_dist', 'N/A'):.1f} pc" if row.get('sy_dist') else "N/A")
                                        disc_year = row.get('disc_year', 0)
                                        st.metric("Descubrimiento", int(disc_year) if disc_year and not pd.isna(disc_year) else "N/A")
                                    
                                    with col3:
                                        st.metric("Método", row.get('discoverymethod', 'N/A'))
                                        if row.get('pl_eqt'):
                                            st.metric("Temp.", f"{row.get('pl_eqt', 0):.0f} K")
                        else:
                            st.warning("⚠️ No se pudieron cargar exoplanetas")
                    
                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")
    
    # Tab 3: Visualización 3D con Three.js
    with tab3:
        st.header("🚀 Visualización 3D de Exoplanetas")
        st.markdown("Explora el universo de exoplanetas en un entorno 3D interactivo con órbitas animadas")
        
        st.info("💡 La visualización 3D se carga desde el servidor Node.js. Usa el mouse para rotar, zoom y explorar.")
        
        # Verificar si el servidor Node.js está disponible
        node_server_url = "http://localhost:3000"
        try:
            response = requests.get(f"{node_server_url}/api/exoplanets", timeout=10)
            server_available = response.status_code == 200
        except:
            server_available = False
        
        if server_available:
            st.success("✅ Servidor 3D conectado")
            
            # Iframe con la visualización 3D
            iframe_html = f"""
            <iframe 
                src="{node_server_url}" 
                width="100%" 
                height="800" 
                style="border: 2px solid #4ECDC4; border-radius: 10px;"
                allowfullscreen>
            </iframe>
            """
            components.html(iframe_html, height=820, scrolling=False)
            
            st.markdown("---")
            st.markdown("""
            ### 🎮 Controles
            - **Mouse izquierdo + arrastrar**: Rotar vista
            - **Scroll**: Zoom in/out
            - **Búsqueda**: Escribe el nombre de un exoplaneta o estrella
            - **Click**: Selecciona un planeta o sistema estelar
            
            ### 🌌 Características
            - **Órbitas animadas**: Los planetas se mueven en sus órbitas
            - **Sistemas estelares**: Cada estrella tiene sus planetas orbitando
            - **Coordenadas astronómicas**: Posiciones basadas en RA/DEC reales
            - **Información detallada**: Click en un planeta para ver sus datos
            """)
        else:
            st.warning("⚠️ El servidor de visualización 3D no está disponible")
            st.markdown("""
            Para iniciar la visualización 3D, asegúrate de que el servidor Node.js esté corriendo:
            
            ```bash
            node server.js
            ```
            
            El servidor debe estar escuchando en el puerto 3000.
            """)
    
    # Tab: Cómo Interpretar Curvas de Luz
    with tab_interpretar:
        st.header("📚 Cómo Interpretar Curvas de Luz de Exoplanetas")
        
        st.markdown("""
        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
                    padding: 2rem; border-radius: 15px; margin-bottom: 2rem;'>
            <h2 style='color: white; margin: 0;'>🔭 Guía Oficial NASA: Método de Tránsito</h2>
            <p style='color: #e0e0e0; margin-top: 1rem;'>
            Aprende a interpretar curvas de luz como lo hacen los científicos de la NASA
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            ### 🌟 ¿Qué es una Curva de Luz?
            
            Una **curva de luz** muestra el brillo de una estrella a lo largo del tiempo. Cuando un planeta 
            pasa frente a su estrella (un "tránsito"), bloquea una pequeña fracción de la luz estelar, 
            creando una caída característica en el brillo.
            
            #### Características Clave del Tránsito:
            
            1. **Ingreso (t₁ → t₂)**: El planeta comienza a bloquear la luz
            2. **Tránsito Completo (t₂ → t₃)**: El planeta cubre parte del disco estelar
            3. **Egreso (t₃ → t₄)**: El planeta sale del disco estelar
            4. **Duración del Tránsito**: Tiempo total de t₁ a t₄
            5. **Profundidad del Tránsito**: Cantidad de luz bloqueada (Δflujo/flujo)
            """)
            
            st.info("""
            💡 **Ejemplo Real:** 
            - HD 209458: caída de brillo del 1.7%
            - Planeta tamaño Tierra alrededor de estrella tipo Sol: solo 0.008% (80 ppm)
            """)
        
        with col2:
            st.markdown("""
            ### 📊 ¿Qué Podemos Aprender?
            
            #### 1. Radio del Planeta
            ```
            Profundidad = (R_planeta / R_estrella)²
            Por lo tanto:
            R_planeta = R_estrella × √(profundidad)
            ```
            
            #### 2. Periodo Orbital
            - Tiempo entre tránsitos sucesivos
            - Periodos cortos = órbitas cercanas = tránsitos frecuentes
            
            #### 3. Inclinación Orbital
            - Forma del tránsito (en U vs en V) indica qué tan centrado pasa el planeta
            - El oscurecimiento del limbo crea ingresos/egresos curvos
            
            #### 4. Tiempo del Tránsito Medio (Tc)
            - Temporización precisa usada para estudios de **Variación de Tiempo de Tránsito (TTV)**
            - Puede detectar planetas adicionales mediante perturbaciones gravitacionales
            """)
        
        st.markdown("---")
        st.markdown("### 🎯 Niveles de Confianza en la Detección")
        
        conf_col1, conf_col2, conf_col3 = st.columns(3)
        with conf_col1:
            st.markdown("""
            <div style='background: linear-gradient(45deg, #00C851, #00FF70); 
                        padding: 1.5rem; border-radius: 10px; text-align: center;'>
                <h3 style='color: white; margin: 0;'>✅ Alta Confianza</h3>
                <p style='color: white; margin-top: 0.5rem;'>>80%</p>
                <p style='color: #f0f0f0; font-size: 0.9rem;'>Detección muy probable<br>Candidato fuerte</p>
            </div>
            """, unsafe_allow_html=True)
        
        with conf_col2:
            st.markdown("""
            <div style='background: linear-gradient(45deg, #FFB347, #FFCC80); 
                        padding: 1.5rem; border-radius: 10px; text-align: center;'>
                <h3 style='color: white; margin: 0;'>🔍 Confianza Media</h3>
                <p style='color: white; margin-top: 0.5rem;'>50-80%</p>
                <p style='color: #f0f0f0; font-size: 0.9rem;'>Detección posible<br>Requiere más datos</p>
            </div>
            """, unsafe_allow_html=True)
        
        with conf_col3:
            st.markdown("""
            <div style='background: linear-gradient(45deg, #FF5252, #FF8080); 
                        padding: 1.5rem; border-radius: 10px; text-align: center;'>
                <h3 style='color: white; margin: 0;'>❌ Baja Confianza</h3>
                <p style='color: white; margin-top: 0.5rem;'><50%</p>
                <p style='color: #f0f0f0; font-size: 0.9rem;'>Señal débil o ausente<br>No concluyente</p>
            </div>
            """, unsafe_allow_html=True)
        
        st.markdown("---")
        st.markdown("### 🔬 Métricas Científicas Clave")
        
        metrics_data = {
            "Métrica": ["SNR (Signal-to-Noise Ratio)", "Profundidad del Tránsito", "Periodo Orbital", "Duración del Tránsito"],
            "Significado": [
                "Relación señal-ruido. Valores >5 indican detección confiable",
                "Fracción de luz bloqueada durante el tránsito (relacionada al tamaño del planeta)",
                "Tiempo entre tránsitos (duración del 'año' del exoplaneta)",
                "Tiempo que toma el tránsito (relacionado al tamaño de la estrella y órbita)"
            ],
            "Valores Típicos": [
                ">5 para detección confiable",
                "0.008% - 1.7% para planetas",
                "1-365+ días terrestres",
                "2-12 horas"
            ]
        }
        
        st.dataframe(pd.DataFrame(metrics_data), use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🔗 Recursos Oficiales de la NASA")
        
        st.markdown("""
        - 🌐 [**NASA Exoplanet Archive - Transit Resources**](https://exoplanetarchive.ipac.caltech.edu/docs/transit.html)
        - 🔭 [**¿Qué es un Tránsito? - NASA Science**](https://science.nasa.gov/exoplanets/whats-a-transit/)
        - 📊 [**Método de Detección por Tránsito - NASA**](https://science.nasa.gov/resource/exoplanet-detection-transit-method/)
        - 🎓 [**Tutorial de Curvas de Luz de Tránsito**](https://avanderburg.github.io/tutorial/tutorial.html)
        - 🛰️ [**Exoplanet Watch - Participa en la Ciencia**](https://exoplanets.nasa.gov/exoplanet-watch/)
        """)
    
    # Tab: Datos de Ejemplo
    with tab_datos:
        st.header("📊 Datos de Ejemplo - NASA Kepler & TESS")
        
        st.markdown("""
        <div style='background: linear-gradient(135deg, #1e3c72 0%, #2a5298 100%); 
                    padding: 2rem; border-radius: 15px; margin-bottom: 2rem;'>
            <h2 style='color: white; margin: 0;'>🛰️ Descarga Datos Reales de Misiones NASA</h2>
            <p style='color: #e0e0e0; margin-top: 1rem;'>
            Accede a curvas de luz reales de las misiones Kepler, K2 y TESS
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🌌 Fuentes de Datos Oficiales")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("""
            #### 🔭 MAST Archive (Recomendado)
            
            **Archivo Principal de Datos Espaciales**
            - **Portal principal:** [archive.stsci.edu/kepler](https://archive.stsci.edu/missions-and-data/kepler)
            - Archivos FITS de curvas de luz y archivos de píxeles objetivo
            - Scripts de descarga masiva disponibles
            - **Nota:** Las curvas de luz completas de Kepler ocupan ~3 TB
            
            #### 📦 NASA Exoplanet Archive
            - [**Descarga Masiva**](https://exoplanetarchive.ipac.caltech.edu/bulk_data_download/)
            - Scripts wget para recuperar curvas de luz
            - Archivos FITS originales y formato ASCII IPAC
            - Más de **2.9 millones de curvas de luz**
            """)
            
            st.info("""
            💡 **Misiones Incluidas:**
            - **Kepler** (2009-2019): 3,000+ planetas confirmados
            - **TESS** (2018-presente): Estudio de todo el cielo
            - **K2** (2014-2018): Extensión de Kepler
            """)
        
        with col2:
            st.markdown("""
            #### 🐍 Usando Python - Lightkurve
            
            **Método más fácil para descargar datos:**
            
            ```python
            import lightkurve as lk
            
            # Buscar curvas de luz
            search = lk.search_lightcurve(
                'Kepler-8', 
                mission='Kepler'
            )
            
            # Descargar un trimestre
            lc = search[0].download()
            
            # O descargar todos y unir
            lc = search.download_all().stitch()
            
            # Graficar
            lc.plot()
            ```
            
            **Documentación:**
            - [Lightkurve Docs](https://lightkurve.github.io/lightkurve/)
            - [Tutorial MAST](https://spacetelescope.github.io/mast_notebooks/)
            """)
        
        st.markdown("---")
        st.markdown("### 📁 Estructura de Archivos FITS")
        
        st.markdown("""
        Los archivos de curvas de luz de Kepler contienen 3 HDUs (Unidades de Datos de Encabezado):
        
        1. **HDU 0 (PRIMARY)**: Metadatos de la observación
        2. **HDU 1 (LIGHTCURVE)**: Tabla binaria con:
           - `TIME` - Marcas de tiempo (BJD - 2454833.0)
           - `SAP_FLUX` - Flujo de fotometría de apertura simple
           - `PDCSAP_FLUX` - Flujo con sistemáticas eliminadas (recomendado)
           - `SAP_FLUX_ERR` - Incertidumbres del flujo
           - Banderas de calidad, posiciones de centroide, etc.
        3. **HDU 2 (APERTURE)**: Imagen mostrando máscara de píxeles
        """)
        
        st.code("""
# Leer archivos FITS directamente
from astropy.io import fits

with fits.open('kplr011446443-2009131110544_slc.fits') as hdulist:
    # Ver estructura
    hdulist.info()
    
    # Extraer datos de curva de luz
    lightcurve = hdulist[1].data
    time = lightcurve['TIME']
    flux = lightcurve['PDCSAP_FLUX']  # Pre-procesado (recomendado)
        """, language="python")
        
        st.markdown("---")
        st.markdown("### 🎯 Objetivos de Ejemplo para Probar")
        
        example_targets = pd.DataFrame({
            "Objetivo": ["KIC 11446443 (TRES-2)", "Kepler-8", "KIC 2157356", "KIC 8197761"],
            "Tipo": ["Júpiter Caliente", "Planeta con tránsito", "Estrella rotante", "Sistema planetario"],
            "Características": [
                "Tránsito profundo, ideal para principiantes",
                "Múltiples tránsitos claros",
                "Manchas estelares visibles",
                "Planeta con ruido estelar"
            ],
            "KIC ID": ["11446443", "6922244", "2157356", "8197761"]
        })
        
        st.dataframe(example_targets, use_container_width=True)
        
        st.markdown("---")
        st.markdown("### 🔗 Enlaces de Descarga Directa")
        
        st.markdown("""
        - 📥 [**MAST Kepler Light Curves**](https://archive.stsci.edu/kepler/publiclightcurves.html)
        - 🌐 [**Kepler Data Products Overview**](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_Data_Products_Overview.html)
        - 🛠️ [**Interactive Time Series Viewer**](https://exoplanetarchive.ipac.caltech.edu/docs/ICETSVhelp.html) - Visor en navegador
        - 📚 [**Tutorial: Usar Datos de Kepler**](https://spacetelescope.github.io/mast_notebooks/notebooks/Kepler/plotting_lightcurves/plotting_lightcurves.html)
        - 🐍 [**Lightkurve Tutorials**](https://spacetelescope.github.io/mast_notebooks/) - Notebooks paso a paso
        """)
        
        st.success("""
        💡 **Tip:** Comienza con los tutoriales de Lightkurve para aprender a descargar, 
        graficar y analizar datos de forma interactiva usando Python.
        """)
    
    # Tab: Documentación NASA
    with tab_docs:
        st.header("📖 Documentación y Recursos NASA")
        
        st.markdown("""
        <div style='background: linear-gradient(135deg, #fc4a1a 0%, #f7b733 100%); 
                    padding: 2rem; border-radius: 15px; margin-bottom: 2rem;'>
            <h2 style='color: white; margin: 0;'>📚 Recursos Oficiales y Documentación</h2>
            <p style='color: #f0f0f0; margin-top: 1rem;'>
            Enlaces verificados a documentación oficial de NASA y herramientas científicas
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        st.markdown("### 🌐 Portales Principales de NASA")
        
        portal_col1, portal_col2 = st.columns(2)
        
        with portal_col1:
            st.markdown("""
            #### 🔭 NASA Exoplanet Archive
            
            **El repositorio central de datos de exoplanetas**
            
            - 🌍 [**Portal Principal**](https://exoplanetarchive.ipac.caltech.edu/)
            - 📊 [**Planetary Systems Table**](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=PSCompPars)
            - 🔍 [**Transit Resources**](https://exoplanetarchive.ipac.caltech.edu/docs/transit.html)
            - 📈 [**Periodogram Service**](https://exoplanetarchive.ipac.caltech.edu/applications/Periodogram/) - BLS, Lomb-Scargle
            - 💾 [**Bulk Data Download**](https://exoplanetarchive.ipac.caltech.edu/bulk_data_download/)
            
            **Algoritmos disponibles:**
            - Box-fitting Least Squares (BLS) - optimizado para tránsitos
            - Lomb-Scargle - para datos espaciados irregularmente
            - Plavchan algorithm
            """)
        
        with portal_col2:
            st.markdown("""
            #### 🛰️ MAST Archive (Space Telescopes)
            
            **Archivo de telescopios espaciales**
            
            - 🌌 [**Kepler Mission**](https://archive.stsci.edu/missions-and-data/kepler)
            - 🔭 [**TESS Mission**](https://archive.stsci.edu/missions-and-data/tess)
            - 📚 [**Kepler Archive Manual**](https://archive.stsci.edu/kepler/manuals/archive_manual.pdf)
            - 🎓 [**MAST Notebooks**](https://spacetelescope.github.io/mast_notebooks/) - Tutoriales interactivos
            
            **Datos disponibles:**
            - Light curves (curvas de luz)
            - Target Pixel Files (archivos de píxeles)
            - Data Validation Reports
            - Full Frame Images (TESS)
            """)
        
        st.markdown("---")
        st.markdown("### 🛠️ Herramientas de Análisis")
        
        tool_col1, tool_col2 = st.columns(2)
        
        with tool_col1:
            st.markdown("""
            #### 🐍 EXOTIC - Exoplanet Transit Interpretation Code
            
            **Herramienta oficial de NASA Exoplanet Watch**
            
            - 🔗 [**Documentación EXOTIC**](https://exoplanets.nasa.gov/exoplanet-watch/how-to-contribute/how-to-analyze-your-data/)
            - 💻 **Google Colab** (sin instalación) - módulos estándar y avanzados
            - 📥 **Instalación local** (Windows/Mac/Linux)
            
            **Funcionalidades:**
            - Convierte imágenes FITS → curvas de luz
            - Calibración de datos (flats, darks, biases)
            - Optimización de fotometría de apertura
            - Ajusta modelo de curva de luz a observaciones
            - Calcula profundidad y tiempo medio de tránsito
            """)
        
        with tool_col2:
            st.markdown("""
            #### ☕ AstroImageJ (AIJ)
            
            **Software Java gratuito para fotometría diferencial**
            
            - 🌐 [**AstroImageJ Website**](https://www.astro.louisville.edu/software/astroimagej/)
            - ✨ Diseñado para curvas de luz ultra-precisas de exoplanetas
            - 🖥️ Multiplataforma (todos los OS)
            - 📊 Precisión comparable a resultados profesionales
            
            **Parámetros extraídos:**
            - `Rp/R*` (relación de radios planeta-estrella)
            - Inclinación orbital `i`
            - Duración de tránsito `t14`
            - Tiempo medio de tránsito `tc`
            - Incertidumbres vía simulación MCMC
            """)
        
        st.markdown("---")
        st.markdown("### 📚 Bibliotecas Python para Análisis")
        
        st.code("""
# Lightkurve - Análisis de curvas de luz Kepler/TESS
pip install lightkurve

# Astroquery - Consultas a archivos astronómicos
pip install astroquery

# Exoplanet - Modelado de tránsitos
pip install exoplanet

# PyTransit - Modelos de tránsito rápidos
pip install pytransit

# Batman - Another transit modeling package
pip install batman-package
        """, language="bash")
        
        st.markdown("---")
        st.markdown("### 🎓 Tutoriales y Aprendizaje")
        
        st.markdown("""
        #### Recursos Educativos Oficiales:
        
        - 🌟 [**NASA Exoplanet Exploration**](https://exoplanets.nasa.gov/) - Portal educativo principal
        - 🔬 [**Exoplanet Watch**](https://exoplanets.nasa.gov/exoplanet-watch/) - Proyecto de ciencia ciudadana
        - 📺 [**EXOTIC Video Tutorials**](https://exoplanets.nasa.gov/exoplanet-watch/how-to-contribute/how-to-analyze-your-data/) - Playlist para principiantes
        - 📖 [**Transit Light Curve Tutorial**](https://avanderburg.github.io/tutorial/tutorial.html) - Tutorial completo
        - 🎬 [**PBS LearningMedia - Analyzing Light Curves**](https://www.pbslearningmedia.org/resource/buac18-912-sci-ess-transitexoplanets-il/)
        
        #### Bases de Datos para Comparación:
        
        - 📊 [**AAVSO Exoplanet Database**](https://www.aavso.org/exoplanet-database) - Sube tus observaciones
        - 🌍 [**Exoplanet Transit Database (ETD)**](http://var2.astro.cz/ETD/) - Predicciones y datos de comunidad
        - 📈 [**Open Exoplanet Catalogue**](http://www.openexoplanetcatalogue.com/) - Catálogo abierto
        """)
        
        st.markdown("---")
        st.markdown("### 📄 Documentación del Proyecto ExoHunter")
        
        st.markdown("""
        - 📖 [**README.md del Proyecto**](README.md) - Información general del proyecto
        - 🔧 [**Instalación y Configuración**](README.md#instalación) - Guía de setup
        - 🧪 [**Datos Sintéticos**](data/synthetic_demo/) - Datos de demostración generados
        - 🤖 [**Modelos de IA**](model/) - CNN y RandomForest para detección
        - 🧪 [**Tests**](tests/) - Suite de pruebas del sistema
        """)
        
        st.success("""
        💡 **Comenzar Ahora:** Visita [NASA Exoplanet Watch](https://exoplanets.nasa.gov/exoplanet-watch/) 
        para participar en investigación real de exoplanetas usando los mismos métodos que los científicos profesionales.
        """)
        
        st.markdown("---")
        st.markdown("""
        <div style='background: rgba(102, 126, 234, 0.1); padding: 1.5rem; 
                    border-left: 4px solid #667eea; border-radius: 5px;'>
            <h4 style='color: #667eea; margin-top: 0;'>🚀 Misiones Futuras</h4>
            <ul>
                <li><strong>Roman Space Telescope (2027):</strong> Descubrirá 100,000+ planetas en tránsito</li>
                <li><strong>James Webb Space Telescope:</strong> Caracterización atmosférica detallada</li>
                <li><strong>PLATO (2026):</strong> Búsqueda de planetas terrestres en zona habitable</li>
                <li><strong>ARIEL (2029):</strong> Espectroscopía de atmósferas de exoplanetas</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    
    # Sección de interpretación
    st.markdown("---")
    with st.expander("❓ Cómo Interpretar los Resultados", expanded=False):
        st.markdown("""
        ### 🔍 Interpretación de Métricas
        
        **Predicción:**
        - 🌍 **Exoplaneta Detectado**: La IA identificó señales consistentes con tránsitos planetarios
        - 🌌 **Sin Tránsitos**: No se detectaron patrones de tránsito significativos
        
        **Métricas Clave:**
        - **SNR (Signal-to-Noise Ratio)**: Relación señal-ruido. Valores >5 indican detección confiable
        - **Profundidad**: Fracción de luz bloqueada durante el tránsito (relacionada al tamaño del planeta)
        - **Periodo**: Tiempo entre tránsitos (duración del "año" del exoplaneta)
        - **Duración**: Tiempo que toma el tránsito (relacionado al tamaño de la estrella y órbita)
        
        **Ventanas de Tránsito:**
        - Regiones temporales donde se detectaron dips significativos en el flujo
        - Marcadas en rojo en el gráfico principal
        
        ### 🎯 Niveles de Confianza
        - **>80%**: Detección muy probable, candidato fuerte
        - **50-80%**: Detección posible, requiere más datos
        - **<50%**: Señal débil o ausente
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        🌌 <strong>ExoHunter</strong> • Desarrollado para NASA Space Apps Challenge 2025<br>
        Detección inteligente de exoplanetas usando Deep Learning y análisis de curvas de luz<br>
        <em>Explorando mundos más allá de nuestro sistema solar</em> ✨
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
