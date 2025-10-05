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
st.set_page_config(page_title="ExoHunter - Detectar Exoplanetas",
                   page_icon="🌌",
                   layout="wide",
                   initial_sidebar_state="expanded")

# Añadir utils al path
if os.path.exists('../utils'):
    sys.path.append('../')
else:
    sys.path.append('.')

try:
    from utils.preprocess import load_csv, normalize_flux, detrend_flux, resample_to_length
except ImportError:
    st.error(
        "⚠️ No se pudieron importar las utilidades de preprocesamiento. Verifique que el directorio 'utils' esté disponible."
    )

# URL de la API (configurable para producción y Replit)
API_BASE_URL = os.getenv('API_URL', 'http://localhost:8000')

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
""",
            unsafe_allow_html=True)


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
            response = requests.post(f"{API_BASE_URL}/predict",
                                     files=files,
                                     timeout=30)
        elif json_data is not None:
            headers = {"Content-Type": "application/json"}
            # Enviar datos directamente (FastAPI Body espera el objeto directo)
            response = requests.post(f"{API_BASE_URL}/predict",
                                     json=json_data,
                                     headers=headers,
                                     timeout=30)
        else:
            return None

        if response.status_code == 200:
            return response.json()
        else:
            st.error(
                f"Error en la API: {response.status_code} - {response.text}")
            return None

    except requests.exceptions.RequestException as e:
        st.error(f"Error de conexión con la API: {str(e)}")
        return None


def create_lightcurve_plot(time,
                           flux,
                           transit_windows=None,
                           title="Curva de Luz"):
    """
    Crea un gráfico interactivo de la curva de luz.
    """
    fig = go.Figure()

    # Curva principal
    fig.add_trace(
        go.Scatter(
            x=time,
            y=flux,
            mode='lines+markers',
            name='Flujo Observado',
            line=dict(color='#4ECDC4', width=2),
            marker=dict(size=3, opacity=0.7),
            hovertemplate=
            '<b>Tiempo:</b> %{x:.3f} días<br><b>Flujo:</b> %{y:.6f}<extra></extra>'
        ))

    # Marcar ventanas de tránsito si existen
    if transit_windows:
        for i, window in enumerate(transit_windows):
            # Encontrar puntos en la ventana de tránsito
            mask = (time >= window['start_time']) & (time
                                                     <= window['end_time'])
            if np.any(mask):
                fig.add_trace(
                    go.Scatter(
                        x=time[mask],
                        y=flux[mask],
                        mode='markers',
                        name=f'Tránsito {i+1}',
                        marker=dict(color='#FF6B6B', size=6, symbol='diamond'),
                        hovertemplate=
                        f'<b>Tránsito {i+1}</b><br>Profundidad: {window["depth"]:.4f}<extra></extra>'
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
            'font': {
                'size': 18,
                'color': 'white'
            }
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

    fig.add_trace(
        go.Scatter(
            x=phase,
            y=flux,
            mode='markers',
            name='Datos Plegados',
            marker=dict(color='#9B59B6', size=4, opacity=0.6),
            hovertemplate=
            '<b>Fase:</b> %{x:.3f}<br><b>Flujo:</b> %{y:.6f}<extra></extra>'))

    # Añadir curva suavizada
    try:
        from scipy import stats
        phase_bins = np.linspace(-0.5, 0.5, 50)
        binned_flux, bin_edges, _ = stats.binned_statistic(
            phase, flux, statistic='median', bins=phase_bins.tolist())
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        valid_bins = ~np.isnan(binned_flux)
        fig.add_trace(
            go.Scatter(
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
            'font': {
                'size': 16,
                'color': 'white'
            }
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
    sorted_features = sorted(feature_importance.items(),
                             key=lambda x: x[1],
                             reverse=True)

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

    fig.add_trace(
        go.Bar(
            y=features,
            x=importances,
            orientation='h',
            marker=dict(color=colors,
                        line=dict(color='rgba(255,255,255,0.3)', width=1)),
            text=[f'{imp:.1f}%' for imp in importances],
            textposition='outside',
            hovertemplate='<b>%{y}</b><br>Importancia: %{x:.2f}%<extra></extra>'
        ))

    fig.update_layout(title={
        'text': 'Importancia de Características en el Modelo',
        'x': 0.5,
        'font': {
            'size': 16,
            'color': 'white'
        }
    },
                      xaxis_title="Importancia (%)",
                      yaxis_title="",
                      height=400,
                      showlegend=False,
                      plot_bgcolor='rgba(0,0,0,0)',
                      paper_bgcolor='rgba(0,0,0,0)',
                      xaxis=dict(range=[0, max(importances) * 1.15]),
                      margin=dict(l=200))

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
        """,
                    unsafe_allow_html=True)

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
            ("🔧 Preparando sistemas de navegación...",
             "Calibrando telescopios y sensores"),
            ("🛸 Despegando de órbita terrestre...",
             f"Dirección: {estimated_distance_ly:.1f} años luz"),
            ("⚡ Activando motor de antimateria...",
             "Velocidad: 0.95c (95% velocidad luz)"),
            ("🌌 Atravesando el espacio interestelar...",
             f"Distancia recorrida: {estimated_distance_ly/4:.1f} años luz"),
            ("🔭 Sistema estelar detectado en sensores...",
             "Confirmando coordenadas celestes"),
            ("🎯 Desacelerando para órbita de observación...",
             f"Periodo orbital detectado: {period_days:.2f} días"),
            ("🛰️ Entrando en órbita estable...",
             "Iniciando escaneo atmosférico"),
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
        """,
                    unsafe_allow_html=True)

        # Comparación con planetas conocidos
        st.markdown("### 📐 Comparación con Planetas Conocidos")
        col1, col2, col3, col4 = st.columns(4)

        planets_ref = [
            ("🌍 Tierra", 1.0, "blue"), ("🔴 Marte", 0.53, "red"),
            ("🪐 Júpiter", 11.2, "orange"),
            (f"✨ {planet_type.split()[1] if len(planet_type.split()) > 1 else 'Candidato'}",
             estimated_radius_earth, "purple")
        ]

        for col, (name, radius, color) in zip([col1, col2, col3, col4],
                                              planets_ref):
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
                """,
                            unsafe_allow_html=True)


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
        c.drawString(
            50, height - 80,
            f"Fecha de análisis: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
        )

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

    # Header principal con logo
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.image("attached_assets/logospace_1759645194866.png", width=120, caption="Logo ExoHunter")
    
    st.markdown('<div class="main-header">🌌 ExoHunter</div>',
                unsafe_allow_html=True)
    st.markdown(
        '<div class="subtitle">Detecta exoplanetas en tránsito usando IA • Space Apps Challenge 2025</div>',
        unsafe_allow_html=True)

    # Verificar estado de la API
    api_status = check_api_status()

    if not api_status:
        st.warning(
            "⚠️ La API de análisis no está disponible. Inicia el backend con: `python api/main.py`"
        )

    # Tabs para diferentes modos
    tab_ai, tab1, tab2, tab3, tab_data = st.tabs([
        "🤖 Exoplanet Checker (AI)", "🔬 Analizar Curva de Luz",
        "🌍 Buscar Exoplanetas NASA", "🚀 Visualización 3D",
        "📊 Gestión de Datos"
    ])

    # Tab AI: NASA Space Apps Challenge - Exoplanet Checker
    with tab_ai:
        # Context banner
        st.markdown("""
        <div style="background: linear-gradient(135deg, rgb(255, 75, 75) 0%, #c7365f 100%); 
padding: 2rem; 
border-radius: 15px; 
margin-bottom: 2rem;
box-shadow: 0 4px 15px rgba(255, 75, 75, 0.3);">
            <h2 style="color: white; margin: 0;">🌟 Exoplanet AI Classifier</h2>
            <p style="color: #e0e0e0; margin-top: 1rem; font-size: 1.1rem;">
            We analyze stellar light curves to look for tiny dips in brightness—"transit trails"—that reveal exoplanets. 
            Using open NASA data (Kepler/TESS) and our AI model, this tool classifies a target as <strong>Confirmed</strong> 
            or <strong>Not confirmed</strong> and shows class probabilities to guide follow-up.
            </p>
        </div>
        """,
                    unsafe_allow_html=True)

        col_input, col_preview = st.columns([1, 1])

        with col_input:
            st.subheader("📁 Upload & Input")

            # File upload
            upload_type = st.radio("Input method:",
                                   ["Upload file", "KOI/TOI identifier"],
                                   horizontal=True)

            time_data_ai = None
            flux_data_ai = None

            if upload_type == "Upload file":
                uploaded_file_ai = st.file_uploader(
                    "Select light curve file",
                    type=['csv', 'npz'],
                    help=
                    "CSV: requires 'time,flux' header. NPZ: must contain 'time' and 'flux' arrays",
                    key="ai_uploader")

                if uploaded_file_ai is not None:
                    file_size_mb = uploaded_file_ai.size / (1024 * 1024)

                    # Validate file size (25 MB limit)
                    if file_size_mb > 25:
                        st.error(
                            f"❌ File too large: {file_size_mb:.1f} MB. Maximum: 25 MB"
                        )
                    else:
                        try:
                            if uploaded_file_ai.name.endswith('.csv'):
                                # Read CSV
                                df_ai = pd.read_csv(uploaded_file_ai,
                                                    comment='#')

                                # Validate columns
                                if 'time' not in df_ai.columns or 'flux' not in df_ai.columns:
                                    st.error(
                                        f"❌ CSV must have 'time' and 'flux' columns. Found: {', '.join(df_ai.columns)}"
                                    )
                                else:
                                    # Convert to numeric
                                    df_ai['time'] = pd.to_numeric(
                                        df_ai['time'], errors='coerce')
                                    df_ai['flux'] = pd.to_numeric(
                                        df_ai['flux'], errors='coerce')
                                    df_ai = df_ai.dropna(
                                        subset=['time', 'flux'])

                                    if len(df_ai) < 10:
                                        st.error(
                                            f"❌ Insufficient valid data points: {len(df_ai)}. Minimum: 10"
                                        )
                                    else:
                                        time_data_ai = df_ai['time'].values
                                        flux_data_ai = df_ai['flux'].values
                                        st.success(
                                            f"✅ CSV loaded: {len(time_data_ai)} data points"
                                        )

                            elif uploaded_file_ai.name.endswith('.npz'):
                                # Read NPZ
                                npz_data = np.load(uploaded_file_ai)

                                if 'time' not in npz_data or 'flux' not in npz_data:
                                    st.error(
                                        f"❌ NPZ must contain 'time' and 'flux' arrays. Found: {', '.join(npz_data.files)}"
                                    )
                                else:
                                    time_data_ai = npz_data['time']
                                    flux_data_ai = npz_data['flux']

                                    if len(time_data_ai) < 10 or len(
                                            flux_data_ai) < 10:
                                        st.error(
                                            f"❌ Insufficient data points. Minimum: 10"
                                        )
                                    else:
                                        st.success(
                                            f"✅ NPZ loaded: {len(time_data_ai)} data points"
                                        )

                        except Exception as e:
                            st.error(f"❌ Error reading file: {str(e)}")

            else:  # KOI/TOI identifier
                st.info(
                    "ℹ️ KOI/TOI fetching is not yet implemented. Please use file upload."
                )
                koi_input = st.text_input(
                    "Enter KOI/TOI identifier",
                    placeholder="e.g., K00001.01, TOI-700",
                    disabled=True)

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
                    help="Leave 0 to auto-estimate")
            with col_auto:
                st.markdown("<br>", unsafe_allow_html=True)
                auto_estimate = st.checkbox(
                    "Auto-estimate",
                    value=True if orbital_period == 0.0 else False)

            with st.expander("⚙️ Physical features (optional)",
                             expanded=False):
                pl_trandurh = st.number_input("Transit duration (hours)",
                                              min_value=0.0,
                                              value=0.0,
                                              step=0.1)
                pl_trandep = st.number_input("Transit depth (ppm)",
                                             min_value=0.0,
                                             value=0.0,
                                             step=1.0)
                pl_rade = st.number_input("Planet radius (Earth radii)",
                                          min_value=0.0,
                                          value=0.0,
                                          step=0.1)

            st.markdown("---")

            # Classify button
            if st.button("🚀 Classify",
                         type="primary",
                         use_container_width=True):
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
                            response = requests.post(f"{API_BASE_URL}/predict",
                                                     json=payload,
                                                     timeout=30)

                            if response.status_code == 200:
                                result = response.json()

                                # Store result in session state for preview column
                                st.session_state['ai_result'] = result
                                st.session_state['ai_time'] = time_data_ai
                                st.session_state['ai_flux'] = flux_normalized

                                st.success("✅ Classification complete!")
                                st.rerun()
                            else:
                                st.error(
                                    f"❌ API error: {response.status_code} - {response.text}"
                                )

                        except requests.exceptions.Timeout:
                            st.error(
                                "❌ Request timeout. The API took too long to respond."
                            )
                        except requests.exceptions.ConnectionError:
                            st.error(
                                "❌ Cannot connect to API. Make sure it's running at http://localhost:8000"
                            )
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
                fig.add_trace(
                    go.Scatter(x=time_data_ai,
                               y=flux_preview,
                               mode='lines',
                               name='Normalized Flux',
                               line=dict(color='#4ECDC4', width=1)))
                fig.update_layout(title="Light Curve Preview",
                                  xaxis_title="Time (days)",
                                  yaxis_title="Normalized Flux",
                                  height=300,
                                  template="plotly_dark",
                                  margin=dict(l=40, r=40, t=40, b=40))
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
                    """,
                                unsafe_allow_html=True)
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
                    """,
                                unsafe_allow_html=True)

                # Display per-class probabilities
                st.markdown("### 📊 Per-Class Probabilities")

                prob_confirmed = probabilities.get('confirmed', 0) * 100
                prob_candidate = probabilities.get('candidate', 0) * 100
                prob_false_positive = probabilities.get('false_positive',
                                                        0) * 100

                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Confirmed",
                        f"{prob_confirmed:.1f}%",
                        delta="Primary" if prediction == 'CONFIRMED' else None)
                with col2:
                    st.metric(
                        "Candidate",
                        f"{prob_candidate:.1f}%",
                        delta="Primary" if prediction == 'CANDIDATE' else None)
                with col3:
                    st.metric("False Positive",
                              f"{prob_false_positive:.1f}%",
                              delta="Primary"
                              if prediction == 'FALSE_POSITIVE' else None)

                # Probability chart
                fig_prob = go.Figure(data=[
                    go.Bar(
                        x=['Confirmed', 'Candidate', 'False Positive'],
                        y=[
                            prob_confirmed, prob_candidate, prob_false_positive
                        ],
                        marker_color=['#00C851', '#FFB347', '#FF5252'],
                        text=[
                            f"{prob_confirmed:.1f}%", f"{prob_candidate:.1f}%",
                            f"{prob_false_positive:.1f}%"
                        ],
                        textposition='auto',
                    )
                ])
                fig_prob.update_layout(title="Probability Distribution",
                                       yaxis_title="Probability (%)",
                                       height=300,
                                       template="plotly_dark",
                                       showlegend=False,
                                       margin=dict(l=40, r=40, t=40, b=40))
                st.plotly_chart(fig_prob, use_container_width=True)

                # Additional info if available
                if 'bls_period' in result and result['bls_period']:
                    st.info(
                        f"🔍 **Detected orbital period:** {result['bls_period']:.3f} days (BLS algorithm)"
                    )

    # Tab 1: Análisis de curva de luz (funcionalidad original)
    with tab1:
        # Sidebar para configuración
        with st.sidebar:
            # Logo de la plataforma
            st.image("attached_assets/logospace_1759645194866.png", width=150, caption="Logo ExoHunter")
            st.markdown("---")
            
            st.header("⚙️ Configuración")

            # Selector de modo de entrada
            input_mode = st.selectbox("Método de entrada:", [
                "📁 Subir archivo CSV", "📊 Datos de demostración",
                "✏️ Entrada manual"
            ])

            st.markdown("---")

            # Información del sistema
            st.markdown("### 🔧 Estado del Sistema")
            if api_status:
                st.success("✅ API conectada")
            else:
                st.error("❌ API desconectada")

            # Useful Links Section - Enlaces Útiles
            st.markdown("### 📚 Enlaces Útiles")

            # Selector de página de recursos
            resource_page = st.selectbox(
                "Selecciona un recurso para más información:", [
                    "🏠 Inicio - Información General", "🔍 ¿Qué son KOI/TOI?",
                    "🌐 NASA Exoplanet Archive", "📄 Formatos de Archivo",
                    "📊 Datos de Ejemplo", "🚀 Guía de Uso Completa",
                    "📖 Tutoriales y Recursos Externos",
                    "🔬 Entender las Curvas de Luz",
                    "🎯 Interpretar Resultados de IA"
                ],
                key="resource_selector")

            # Mostrar la página seleccionada
            st.markdown("---")

            if resource_page == "🏠 Inicio - Información General":
                st.markdown("""
                ### 🌌 Bienvenido a ExoHunter
                
                **ExoHunter** es una herramienta de inteligencia artificial diseñada para detectar exoplanetas 
                mediante el análisis de curvas de luz estelares. Utiliza modelos de Deep Learning entrenados 
                con datos de las misiones Kepler y TESS de la NASA.
                
                #### 📋 Recursos Disponibles:
                
                **Para empezar:**
                - **¿Qué son KOI/TOI?** - Aprende sobre los catálogos de candidatos a exoplanetas
                - **Guía de Uso Completa** - Tutorial paso a paso para usar ExoHunter
                
                **Datos y formatos:**
                - **NASA Exoplanet Archive** - Cómo descargar datos oficiales de la NASA
                - **Formatos de Archivo** - Requisitos para CSV y NPZ
                - **Datos de Ejemplo** - Curvas de luz listas para probar
                
                **Análisis avanzado:**
                - **Entender las Curvas de Luz** - Fundamentos de fotometría estelar
                - **Interpretar Resultados de IA** - Cómo leer las métricas y predicciones
                - **Tutoriales y Recursos Externos** - Enlaces a documentación científica
                
                #### 🎯 Inicio Rápido:
                1. Selecciona "Datos de Ejemplo" arriba para ver curvas de luz disponibles
                2. Descarga un archivo de ejemplo
                3. Súbelo usando "Upload file"
                4. Haz clic en "🚀 Classify"
                
                ¡Comienza tu búsqueda de exoplanetas! 🪐✨
                """)

            elif resource_page == "🔍 ¿Qué son KOI/TOI?":
                st.markdown("""
                ### 🔍 Identificadores KOI y TOI
                
                **KOI (Kepler Objects of Interest)** y **TOI (TESS Objects of Interest)** son catálogos de candidatos 
                a exoplanetas detectados por las misiones espaciales Kepler y TESS de la NASA.
                
                #### 📋 ¿Qué significan estos identificadores?
                
                **KOI - Kepler Objects of Interest:**
                - Candidatos detectados por la misión Kepler (2009-2018)
                - Formato: `K` + número de 5 dígitos + `.` + número de 2 dígitos
                - Ejemplo: `K00752.01` corresponde al primer planeta del sistema 752
                - Más de 10,000 KOIs catalogados
                
                **TOI - TESS Objects of Interest:**
                - Candidatos detectados por la misión TESS (2018-presente)
                - Formato: `TOI-` + número + letra opcional
                - Ejemplo: `TOI-700 d` es el cuarto planeta del sistema 700
                - Catálogo actualizado semanalmente
                
                #### ⭐ Ejemplos famosos:
                
                - **K00752.01 (Kepler-186f):** Primer exoplaneta del tamaño de la Tierra en zona habitable
                - **K00755.01 (Kepler-22b):** Primer planeta confirmado de Kepler en zona habitable
                - **TOI-700 d:** Exoplaneta del tamaño de la Tierra descubierto por TESS en 2020
                - **K00001.01:** El primer candidato catalogado por Kepler
                
                #### 🔎 ¿Cómo encontrar identificadores?
                
                1. **Visita el NASA Exoplanet Archive:**
                   - URL: [https://exoplanetarchive.ipac.caltech.edu/](https://exoplanetarchive.ipac.caltech.edu/)
                
                2. **Navega a las tablas de datos:**
                   - "Confirmed Planets" para exoplanetas verificados
                   - "KOI Table" para candidatos de Kepler
                   - "TOI and CTOIs" para candidatos de TESS
                
                3. **Busca por características:**
                   - Nombre del planeta o estrella anfitriona
                   - Rango de tamaños, periodos o temperaturas
                   - Zona habitable, tipo espectral, etc.
                
                4. **Identifica el código:**
                   - Aparece en columna "KOI Name" o "TOI" 
                   - También disponible: RA/Dec, magnitud, estado de confirmación
                
                #### 📊 Estadísticas actuales:
                
                - **Kepler:** Monitoreó ~150,000 estrellas durante 9 años
                - **TESS:** Monitorea ~200,000 estrellas, misión en curso
                - **KOIs totales:** ~10,000 candidatos
                - **TOIs totales:** ~7,000+ candidatos (creciendo)
                - **Exoplanetas confirmados:** ~5,500 (de todas las misiones)
                
                #### 💡 Nota sobre estados de confirmación:
                
                - **Candidate:** Señal de tránsito detectada, pendiente de verificación
                - **Confirmed:** Planeta confirmado por observaciones adicionales
                - **False Positive:** Señal causada por otro fenómeno (binarias, ruido)
                """)

            elif resource_page == "🌐 NASA Exoplanet Archive":
                st.markdown("""
                ### 🌐 NASA Exoplanet Archive
                
                El **NASA Exoplanet Archive** es la fuente oficial y centralizada de datos de exoplanetas confirmados 
                y candidatos. Es mantenido por el Instituto de Tecnología de California (Caltech) en colaboración con la NASA.
                
                #### 🔗 Acceso al portal:
                
                **URL principal:** [https://exoplanetarchive.ipac.caltech.edu/](https://exoplanetarchive.ipac.caltech.edu/)
                
                #### 📥 Pasos para descargar curvas de luz:
                
                **1. Selecciona el tipo de misión:**
                
                - **Kepler:** 
                  - Misión original (2009-2013)
                  - Misión extendida K2 (2014-2018)
                  - Mejor para exoplanetas pequeños y periodos largos
                  
                - **TESS:** 
                  - Misión actual (2018-presente)
                  - Cubre todo el cielo
                  - Ideal para planetas cercanos y brillantes
                
                **2. Accede a las curvas de luz:**
                
                **Opción A - Desde el Archive:**
                - Ve a "Data" → "Light Curves"
                - Busca por KOI/TOI o coordenadas celestes (RA/Dec)
                - Filtra por calidad, cadencia temporal, trimestre
                
                **Opción B - MAST Archive (para Kepler/TESS):**
                - URL: [https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html](https://mast.stsci.edu/portal/Mashup/Clients/Mast/Portal.html)
                - Más opciones de descarga bulk
                - Incluye datos calibrados y sin calibrar
                
                #### 📊 Formatos de descarga disponibles:
                
                **FITS (Flexible Image Transport System):**
                - Formato estándar astronómico
                - Contiene metadata completa
                - Requiere `astropy` o similar para leer
                - Mejor para análisis científico avanzado
                
                **CSV (Comma-Separated Values):**
                - Formato tabular simple
                - Compatible con Excel, Python pandas
                - Ideal para ExoHunter
                - Fácil de editar y procesar
                
                **ASCII (texto plano):**
                - Columnas separadas por espacios o tabs
                - Ligero y universal
                - Puede requerir conversión a CSV
                
                #### 📚 Datasets recomendados:
                
                **Para principiantes:**
                - **DR25 KOI Table:** Catálogo final de Kepler (~10,000 objetos)
                - **TOI Catalog:** Candidatos de TESS (actualizado semanalmente)
                - **Confirmed Planets:** Solo exoplanetas verificados (~5,500)
                
                **Para investigación avanzada:**
                - **Stellar Parameters:** Propiedades de las estrellas anfitrionas
                - **Composite Planet Data:** Parámetros combinados de múltiples fuentes
                - **Mission Timeseries:** Series temporales completas de fotometría
                
                #### 🔧 Herramientas útiles del Archive:
                
                - **TAP Service:** Consultas SQL a la base de datos
                - **API REST:** Acceso programático desde Python/R
                - **ExoFOP:** Seguimiento de planetas en proceso de confirmación
                - **Periodogram Service:** Detección automática de periodos
                
                #### 💡 Consejos para descargar:
                
                1. **Registra una cuenta** (gratis) para descargas más rápidas
                2. **Verifica la calidad** de los datos (flags de calidad disponibles)
                3. **Descarga metadatos** junto con las curvas de luz
                4. **Usa filtros temporales** para reducir tamaño de archivos
                5. **Consulta la documentación** de cada dataset antes de usar
                
                #### 🌟 Alternativas y recursos adicionales:
                
                - **Lightkurve:** Librería Python para trabajar con Kepler/TESS
                - **ExoFOP-TESS:** Portal de seguimiento de TOIs
                - **Exoplanet.eu:** Base de datos europea de exoplanetas
                """)

            elif resource_page == "📄 Formatos de Archivo":
                st.markdown("""
                ### 📄 Formatos de Archivo Soportados
                
                ExoHunter acepta curvas de luz en dos formatos principales: **CSV** (recomendado) y **NPZ** (NumPy).
                
                #### ✅ CSV (Comma-Separated Values) - Recomendado
                
                **Formato requerido:**
                ```csv
                time,flux
                0.0,1.0023
                0.02,0.9987
                0.04,1.0012
                0.06,0.9995
                ...
                ```
                
                **Requisitos obligatorios:**
                
                ✔️ **Columnas:** Debe contener exactamente `time` y `flux` (nombres en minúsculas)
                
                ✔️ **Separador:** Coma (`,`) - no usar punto y coma (`;`) o tabuladores
                
                ✔️ **Encabezado:** Primera fila debe ser `time,flux`
                
                ✔️ **Datos numéricos:** Solo valores numéricos válidos (float o int)
                
                ✔️ **Sin valores nulos:** No se permiten `NaN`, `NULL`, `NA` o celdas vacías
                
                ✔️ **Cantidad mínima:** Al menos 10 puntos de datos (recomendado: 100+)
                
                ✔️ **Tamaño máximo:** 25 MB por archivo
                
                **Unidades recomendadas:**
                - **Time:** Días desde inicio de observación (BJD, HJD, o relativo)
                - **Flux:** Normalizado (mediana ≈ 1.0) o sin normalizar (lo haremos nosotros)
                
                **Ejemplo avanzado con comentarios:**
                ```csv
                # Kepler-62e light curve
                # KOI: K00752.01
                # Source: NASA Exoplanet Archive
                time,flux
                120.5,1.0012
                120.52,0.9988
                120.54,1.0005
                ```
                *Nota: Las líneas que comienzan con `#` son ignoradas automáticamente*
                
                #### 📦 NPZ (NumPy Archive)
                
                **Formato binario comprimido de NumPy, ideal para datasets grandes.**
                
                **Cómo crear un archivo NPZ:**
                ```python
                import numpy as np
                
                # Tus datos
                time = np.array([0.0, 0.02, 0.04, ...])
                flux = np.array([1.002, 0.998, 1.001, ...])
                
                # Guardar en NPZ
                np.savez('mi_curva_luz.npz', 
                     time=time, 
                     flux=flux)
                ```
                
                **Cómo leer un archivo NPZ:**
                ```python
                import numpy as np
                
                # Cargar
                data = np.load('mi_curva_luz.npz')
                time = data['time']
                flux = data['flux']
                
                print(f"Puntos: {len(time)}")
                print(f"Rango tiempo: {time[0]:.2f} - {time[-1]:.2f} días")
                ```
                
                **Requisitos NPZ:**
                
                ✔️ **Arrays requeridos:** `time` y `flux` (nombres exactos)
                
                ✔️ **Tipos de datos:** `float32` o `float64` (no enteros)
                
                ✔️ **Dimensiones:** Arrays 1D (vectores)
                
                ✔️ **Longitud:** Mínimo 10 elementos por array
                
                ✔️ **Coherencia:** `time` y `flux` deben tener la misma longitud
                
                #### 🔧 Consejos de formato y calidad:
                
                **Preparación de datos:**
                
                1. **Tiempo continuo:** Asegúrate que el tiempo sea monotónicamente creciente
                2. **Sin duplicados:** Elimina puntos con el mismo timestamp
                3. **Limpieza de outliers:** Remueve valores extremos >5σ (opcional, lo hacemos nosotros)
                4. **Normalización:** Si el flujo promedio no está cerca de 1.0, normalízalo dividiendo por la mediana
                
                **Detección de problemas comunes:**
                
                ❌ **Error: "CSV must have time and flux columns"**
                - Revisa que los nombres sean exactamente `time` y `flux`
                - Verifica que no haya espacios extra: `time,flux` (no `time , flux`)
                
                ❌ **Error: "File too large"**
                - Reduce la cadencia temporal (e.g., 1 punto cada 30 min en vez de 1 min)
                - Divide en múltiples archivos si es muy largo
                
                ❌ **Error: "Invalid numeric values"**
                - Busca y elimina filas con texto o celdas vacías
                - Reemplaza NaN con interpolación o elimina esas filas
                
                #### 📐 Ejemplo de preprocesamiento en Python:
                
                ```python
                import pandas as pd
                import numpy as np
                
                # Leer datos crudos
                df = pd.read_csv('raw_data.csv')
                
                # Renombrar columnas si es necesario
                df.columns = ['time', 'flux']
                
                # Eliminar NaN
                df = df.dropna()
                
                # Normalizar por mediana
                df['flux'] = df['flux'] / df['flux'].median()
                
                # Eliminar outliers (>5 sigma)
                sigma = df['flux'].std()
                mean = df['flux'].mean()
                df = df[np.abs(df['flux'] - mean) < 5*sigma]
                
                # Guardar limpio
                df.to_csv('clean_lightcurve.csv', index=False)
                ```
                
                #### ✨ Formato ideal para ExoHunter:
                
                - **Cadencia:** 30 minutos (Kepler long cadence) o similar
                - **Duración:** Al menos 10-30 días de observación
                - **Cobertura:** Mínimo 3-5 tránsitos completos para detección confiable
                - **SNR:** Signal-to-Noise Ratio > 5 (preferible > 10)
                """)

            elif resource_page == "📊 Datos de Ejemplo":
                st.markdown("""
                ### 📊 Datos de Ejemplo Disponibles
                
                ExoHunter incluye datasets de demostración listos para usar. Estos archivos te permiten probar 
                la aplicación sin necesidad de descargar datos de la NASA.
                
                #### 🧪 1. Curvas Sintéticas (`data/synthetic_demo/`)
                
                **Con tránsitos planetarios:**
                
                - **Archivos:** `transit_000.csv` a `transit_014.csv` (15 archivos)
                - **Descripción:** Señales artificiales generadas con tránsitos planetarios simulados
                - **Características:**
                  - Profundidades de tránsito: 0.5% a 3.0% (típico de exoplanetas)
                  - Periodos orbitales: 1 a 30 días
                  - SNR (Signal-to-Noise Ratio): 5 a 20
                  - Ruido instrumental realista añadido
                
                **Casos de uso:**
                - `transit_005.csv` - Tránsito fuerte (SNR alto, fácil detección)
                - `transit_012.csv` - Tránsito débil (señal sutil, caso difícil)
                - `transit_001.csv` - Periodo corto (planeta cercano a estrella)
                
                **Sin tránsitos (controles negativos):**
                
                - **Archivos:** `no_transit_010.csv` a `no_transit_029.csv` (20 archivos)
                - **Descripción:** Curvas de luz estelares sin planetas detectables
                - **Contienen:**
                  - Solo ruido instrumental
                  - Variabilidad estelar natural
                  - Útiles para validar tasa de falsos positivos del modelo
                
                #### 🛰️ 2. Curvas Reales de Kepler (`data/kepler_lightcurves/`)
                
                **Exoplanetas confirmados:**
                
                - **K00752.01 (Kepler-62e):**
                  - Supertiera en zona habitable
                  - Periodo: 122.4 días
                  - Radio: 1.61 R⊕
                  - Ideal para demostrar detección en zona habitable
                
                - **K00755.01 (Kepler-22b):**
                  - Primer planeta de Kepler en zona habitable
                  - Periodo: 289.9 días
                  - Radio: 2.4 R⊕
                  - Ejemplo de mini-Neptuno templado
                
                - **K00752.02 (Kepler-62f):**
                  - Segundo planeta en zona habitable del sistema
                  - Periodo: 267.3 días
                  - Candidato a mundo oceánico
                
                **Casos especiales:**
                
                - **K00114.01 (Falso positivo):**
                  - Binaria eclipsante confundida con planeta
                  - Ejemplo de señal que el modelo debe rechazar
                  - Profundidad de eclipse: ~30% (demasiado grande para planeta)
                
                - **K00753.01 (Candidato sin confirmar):**
                  - KOI con señal de tránsito pero sin confirmación
                  - SNR marginal
                  - Útil para evaluar límites de detección
                
                - **K00777.01, K00780.02 (Otros candidatos):**
                  - Varios estados de confirmación
                  - Diferentes características orbitales
                
                #### 📋 3. Catálogos NASA (`data/nasa_kepler/`)
                
                **Tablas de KOIs:**
                
                - **`kepler_kois_labeled.csv`:**
                  - Más de 10,000 KOIs con etiquetas de clasificación
                  - Columnas: koi_id, koi_disposition, koi_score, koi_period, etc.
                  - Ideal para entrenamiento de modelos propios
                
                - **`kepler_kois_processed.csv`:**
                  - Datos preprocesados y normalizados
                  - Features extraídas listas para ML
                  - Incluye: SNR, profundidad, duración de tránsito
                
                - **`kepler_kois_compact.csv`:**
                  - Versión reducida con solo features esenciales
                  - Más rápido para cargar y explorar
                
                #### 📥 Cómo usar los datos de ejemplo:
                
                **Método 1 - Descarga directa:**
                1. Navega a la carpeta correspondiente en el repositorio
                2. Haz clic en el archivo `.csv` deseado
                3. Click en "Raw" o "Download"
                4. Guarda el archivo en tu computadora
                5. Súbelo usando el botón "Upload file" en ExoHunter
                6. Click en "🚀 Classify" para analizar
                
                **Método 2 - Desde terminal (si tienes acceso al repo):**
                ```bash
                # Copiar archivo de ejemplo
                cp data/synthetic_demo/transit_005.csv ~/Downloads/
                
                # O usar directamente en Python
                import pandas as pd
                df = pd.read_csv('data/synthetic_demo/transit_005.csv')
                ```
                
                #### 🎯 Casos de prueba recomendados:
                
                **Para principiantes:**
                1. **Tránsito obvio:** `transit_005.csv` → Debería detectar "Confirmed" con alta confianza
                2. **Sin tránsito:** `no_transit_015.csv` → Debería detectar "False Positive" o "No Transit"
                3. **Planeta real:** `K00752.01_confirmed.csv` → "Confirmed" (Kepler-62e)
                
                **Para casos intermedios:**
                1. **Tránsito débil:** `transit_012.csv` → Desafío para el modelo
                2. **Binaria:** `K00114.01_false_positive.csv` → Debe rechazar
                3. **Candidato dudoso:** `K00753.01_candidate.csv` → "Candidate" con confianza media
                
                **Para validación avanzada:**
                1. Compare predicciones de ExoHunter con etiquetas reales en `kepler_kois_labeled.csv`
                2. Pruebe archivos con diferentes SNRs para encontrar límite de detección
                3. Analice curvas de múltiples planetas en un mismo sistema (K00752.01, K00752.02)
                
                #### 📊 Estadísticas de los datasets:
                
                - **Curvas sintéticas:** 35 archivos (15 con tránsito, 20 sin tránsito)
                - **Curvas reales:** 8 archivos de Kepler (4 confirmados, 4 candidatos/FP)
                - **Catálogos:** 10,000+ KOIs con metadatos completos
                - **Tamaño total:** ~50 MB (fácil de descargar)
                
                #### 💡 Tip: Interpretación esperada
                
                Si el modelo funciona correctamente:
                - ✅ Archivos `transit_*.csv` → "Confirmed" o "Candidate" (>70% confianza)
                - ✅ Archivos `no_transit_*.csv` → "False Positive" (>70% confianza)
                - ✅ `K00752.01` (Kepler-62e) → "Confirmed" (>85% confianza)
                - ✅ `K00114.01` (binaria) → "False Positive" (>80% confianza)
                """)

            elif resource_page == "🚀 Guía de Uso Completa":
                st.markdown("""
                ### 🚀 Guía de Uso Completa de ExoHunter
                
                Esta guía te lleva paso a paso desde la obtención de datos hasta la interpretación de resultados.
                
                #### 📋 Paso 1: Preparar Datos
                
                **Opción A - Usar datos de ejemplo:**
                - Navega a la sección "📊 Datos de Ejemplo" arriba
                - Descarga un archivo de prueba (e.g., `transit_005.csv`)
                - Guárdalo en tu computadora
                
                **Opción B - Obtener datos de la NASA:**
                1. Ve al [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
                2. Busca un KOI/TOI de interés
                3. Descarga la curva de luz en formato CSV
                4. Verifica que tenga columnas `time` y `flux`
                
                **Opción C - Usar tus propios datos:**
                - Asegúrate de tener formato CSV con `time,flux`
                - Normaliza el flujo (mediana ≈ 1.0)
                - Verifica que no haya valores NaN o nulos
                
                #### 📁 Paso 2: Cargar Datos en ExoHunter
                
                1. **Selecciona método de entrada:**
                   - "Upload file" → Para archivos CSV/NPZ
                   - "KOI/TOI identifier" → *Próximamente disponible*
                
                2. **Sube tu archivo:**
                   - Click en "Browse files"
                   - Selecciona tu archivo `.csv` o `.npz`
                   - Espera mensaje "✅ CSV loaded successfully"
                
                3. **Verifica la vista previa:**
                   - Revisa el gráfico en panel derecho
                   - Asegúrate que los datos se vean correctos
                   - Si hay problemas, revisa el formato del archivo
                
                #### ⚙️ Paso 3: Configurar Parámetros (Opcional)
                
                **Parámetros básicos:**
                
                - **Periodo orbital (días):**
                  - Si conoces el periodo, ingrésalo aquí
                  - Mejora la precisión de detección
                  - Deja en 0 para estimación automática
                
                - **Auto-estimate:**
                  - ✅ Marcado: El modelo estima el periodo automáticamente
                  - ❌ Desmarcado: Usa el periodo que ingresaste
                
                **Características físicas avanzadas** (expandir "⚙️ Physical features"):
                
                - **Transit duration (horas):** Duración del tránsito si se conoce
                - **Transit depth (ppm):** Profundidad del tránsito en partes por millón
                - **Planet radius (R⊕):** Radio del planeta en radios terrestres
                
                *Nota: Estos parámetros son opcionales. El modelo funciona bien sin ellos.*
                
                #### 🚀 Paso 4: Ejecutar Clasificación
                
                1. **Click en botón "🚀 Classify"**
                2. **Espera el análisis** (10-30 segundos):
                   - Preprocesamiento de datos
                   - Extracción de features
                   - Predicción con modelo CNN
                   - Validación con RandomForest
                   - Cálculo de métricas
                
                3. **Observa la barra de progreso:**
                   - "🔬 Analyzing with AI models..."
                   - Indicador de procesamiento
                
                #### 📊 Paso 5: Interpretar Resultados
                
                **Panel de resultados muestra:**
                
                **A) Predicción principal:**
                - 🟢 **Confirmed:** Exoplaneta confirmado (alta confianza)
                - 🟡 **Candidate:** Candidato a exoplaneta (confianza media)
                - 🔴 **False Positive:** Señal espuria, no es planeta
                
                **B) Confianza del modelo:**
                - 90-100%: Muy alta confianza
                - 70-90%: Alta confianza
                - 50-70%: Confianza moderada
                - <50%: Baja confianza (resultado incierto)
                
                **C) Métricas de detección:**
                - **SNR (Signal-to-Noise Ratio):** Relación señal/ruido
                  - >10: Excelente detección
                  - 7-10: Buena detección
                  - <7: Detección marginal
                
                - **Period (días):** Periodo orbital estimado
                - **Depth (%):** Profundidad del tránsito
                - **Duration (horas):** Duración del tránsito
                
                **D) Visualizaciones:**
                - **Curva de luz:** Con tránsitos marcados en rojo
                - **Curva plegada:** Datos apilados por fase orbital
                - **Importancia de features:** Qué características influyeron más
                
                #### ✅ Paso 6: Validar y Exportar
                
                **Validación de resultados:**
                1. Revisa si los tránsitos marcados son reales
                2. Verifica que el periodo sea físicamente razonable (>0.5 días)
                3. Compara profundidad con tamaño esperado de planeta
                4. Si hay duda, consulta la sección "🎯 Interpretar Resultados de IA"
                
                **Exportar reporte** *(próximamente)*:
                - Click en "📄 Generate PDF Report"
                - Descarga reporte con todos los análisis
                - Incluye gráficos, métricas y conclusiones
                
                #### 🎯 Consejos Pro para Mejores Resultados
                
                **Optimiza tus datos:**
                - ✅ Usa datos de alta cadencia (1-30 min entre puntos)
                - ✅ Incluye al menos 10-30 días de observación
                - ✅ Asegúrate de capturar 3+ tránsitos completos
                - ✅ Normaliza por mediana antes de subir
                
                **Interpreta con cuidado:**
                - ⚠️ SNR < 7: Señal débil, posible falso positivo
                - ⚠️ Profundidad > 10%: Probablemente no es un planeta (binaria)
                - ⚠️ Periodo < 0.5 días: Poco probable, revisa datos
                - ⚠️ Solo 1-2 tránsitos: Insuficiente para confirmar
                
                **Solución de problemas:**
                
                ❌ **"No se detecta tránsito":**
                1. Verifica formato del archivo (time, flux)
                2. Revisa que los datos estén normalizados
                3. Intenta con un archivo de ejemplo primero
                4. Consulta sección "📄 Formatos de Archivo"
                
                ❌ **"Confianza muy baja (<50%)":**
                1. Puede ser una señal ambigua
                2. Revisa el SNR (si es <5, señal muy débil)
                3. Compara con curvas de ejemplo
                4. Considera descargar más datos (más días de observación)
                
                ❌ **"Error de conexión con API":**
                1. Verifica que el backend esté corriendo
                2. Inicia API con: `python api/main.py`
                3. Espera mensaje "✅ Modelos cargados exitosamente"
                
                #### 🌟 Flujo de Trabajo Recomendado
                
                **Para principiantes:**
                1. Usa `transit_005.csv` (tránsito claro)
                2. No agregues parámetros opcionales
                3. Click "🚀 Classify"
                4. Espera resultado "Confirmed" con >80% confianza
                
                **Para usuarios intermedios:**
                1. Descarga KOI real de la NASA
                2. Ingresa periodo conocido (si lo tienes)
                3. Analiza con ExoHunter
                4. Compara resultado con disposición oficial del KOI
                
                **Para investigación avanzada:**
                1. Usa `kepler_kois_labeled.csv` (1000+ objetos)
                2. Itera sobre múltiples KOIs
                3. Compara predicciones con labels reales
                4. Calcula precisión, recall, F1-score del modelo
                
                #### 📚 Próximos Pasos
                
                Después de dominar el uso básico:
                - Lee "🔬 Entender las Curvas de Luz" para fundamentos de fotometría
                - Consulta "🎯 Interpretar Resultados de IA" para análisis profundo
                - Explora "📖 Tutoriales y Recursos Externos" para literatura científica
                """)

            elif resource_page == "📖 Tutoriales y Recursos Externos":
                st.markdown("""
                ### 📖 Tutoriales y Recursos Externos
                
                Aquí encontrarás enlaces a tutoriales, documentación científica y recursos educativos 
                para profundizar en la detección de exoplanetas y el uso de datos astronómicos.
                
                #### 🎓 Tutoriales Oficiales de NASA
                
                **Kepler & K2:**
                - [Kepler/K2 Data Analysis Handbook](https://archive.stsci.edu/kepler/manuals/KSCI-19081-003-Data_Processing_Handbook.pdf)
                  - Guía oficial de procesamiento de datos
                  - Explicación de pipeline de calibración
                  - Métodos de detrending y normalización
                
                - [Lightkurve Tutorials](https://docs.lightkurve.org/tutorials/)
                  - Librería Python para Kepler/TESS
                  - Tutoriales interactivos con Jupyter
                  - Desde básico hasta análisis avanzado
                
                **TESS:**
                - [TESS Science Support Center](https://heasarc.gsfc.nasa.gov/docs/tess/)
                  - Documentación oficial de TESS
                  - Guías de uso de datos
                  - Herramientas y software recomendado
                
                - [TESS Data Analysis Tutorials](https://outerspace.stsci.edu/display/TESS/TESS+Archive+Manual)
                  - Cómo acceder y usar datos de TESS
                  - Procesamiento de curvas de luz
                  - Detección de tránsitos
                
                #### 📚 Documentación Científica
                
                **Artículos fundamentales:**
                
                - [Borucki et al. 2010 - Kepler Mission Design](https://ui.adsabs.harvard.edu/abs/2010Sci...327..977B)
                  - Paper original de la misión Kepler
                  - Fundamentos del método de tránsitos
                
                - [Ricker et al. 2015 - TESS Mission](https://ui.adsabs.harvard.edu/abs/2015JATIS...1a4003R)
                  - Diseño y objetivos de TESS
                  - Estrategia de observación all-sky
                
                - [Burke et al. 2014 - Kepler Planet Detection](https://ui.adsabs.harvard.edu/abs/2014ApJS..210...19B)
                  - Métodos de detección de planetas
                  - Pipeline de procesamiento
                  - Validación de candidatos
                
                **Catálogos y bases de datos:**
                
                - [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/)
                  - Repositorio oficial de exoplanetas
                  - KOI y TOI tables
                  - Curvas de luz y parámetros estelares
                
                - [Exoplanet.eu](http://exoplanet.eu/)
                  - Base de datos europea
                  - Catálogo interactivo
                  - Herramientas de visualización
                
                - [Open Exoplanet Catalogue](http://www.openexoplanetcatalogue.com/)
                  - Repositorio open source
                  - Formato XML descargable
                  - Actualizado por la comunidad
                
                #### 🔬 Herramientas y Software
                
                **Librerías Python:**
                
                - **Lightkurve** ([lightkurve.org](https://docs.lightkurve.org/))
                  ```python
                  pip install lightkurve
                  # Descargar curva de luz:
                  import lightkurve as lk
                  lc = lk.search_lightcurve('Kepler-10').download()
                  ```
                
                - **Astropy** ([astropy.org](https://www.astropy.org/))
                  - Operaciones astronómicas fundamentales
                  - Manejo de formatos FITS
                  - Coordenadas, tiempos, unidades
                
                - **PyTransit** ([github.com/hpparvi/PyTransit](https://github.com/hpparvi/PyTransit))
                  - Modelado de tránsitos planetarios
                  - Ajuste de parámetros orbitales
                  - Rápido y optimizado
                
                - **ExoTEP** ([github.com/pearsonkyle/Exo-TES](https://github.com/pearsonkyle/Exo-TES))
                  - Transit and Eclipse Plotter
                  - Visualización interactiva
                  - Simulación de tránsitos
                
                **Plataformas de análisis:**
                
                - **Exoplanet Watch** ([exoplanets.nasa.gov/exoplanet-watch](https://exoplanets.nasa.gov/exoplanet-watch/))
                  - Ciencia ciudadana
                  - Análisis colaborativo de tránsitos
                  - Herramientas web para principiantes
                
                - **EXOTIC** (EXOplanet Transit Interpretation Code)
                  - [github.com/rzellem/EXOTIC](https://github.com/rzellem/EXOTIC)
                  - Análisis de tránsitos desde telescopios terrestres
                  - Pipeline completo y fácil de usar
                
                #### 🎥 Videos y Cursos
                
                **Cursos online:**
                
                - [Coursera: Exoplanets](https://www.coursera.org/learn/exoplanets)
                  - Curso completo de exoplanetas
                  - Métodos de detección
                  - Caracterización de atmósferas
                
                - [edX: Astro 101 - Black Holes, Exoplanets, Galaxies](https://www.edx.org/)
                  - Introducción a astrofísica moderna
                  - Sección dedicada a exoplanetas
                
                **Canales de YouTube:**
                
                - [NASA Goddard](https://www.youtube.com/user/NASAexplorer)
                  - Videos oficiales de misiones
                  - Explicaciones de descubrimientos
                
                - [Cool Worlds Lab](https://www.youtube.com/c/CoolWorldsLab)
                  - Profesor David Kipping (Columbia)
                  - Explicaciones profundas de detección de exoplanetas
                
                #### 📊 Datasets Públicos
                
                **Para Machine Learning:**
                
                - **Kepler DR25 (Data Release 25):**
                  - ~10,000 KOIs etiquetados
                  - [exoplanetarchive.ipac.caltech.edu](https://exoplanetarchive.ipac.caltech.edu/cgi-bin/TblView/nph-tblView?app=ExoTbls&config=q1_q17_dr25_koi)
                  - CSV descargable
                
                - **TESS TOI Catalog:**
                  - Actualizado semanalmente
                  - ~7,000+ candidatos
                  - [tess.mit.edu/toi-releases](https://tess.mit.edu/toi-releases/)
                
                - **Kaggle Exoplanet Datasets:**
                  - [kaggle.com/datasets - "exoplanet"](https://www.kaggle.com/search?q=exoplanet+in%3Adatasets)
                  - Datasets preprocesados para ML
                  - Notebooks con ejemplos de análisis
                
                #### 🏆 Competencias y Challenges
                
                - **NASA Space Apps Challenge**
                  - Hackathon anual global
                  - Desafíos de exoplanetas y datos espaciales
                  - [spaceappschallenge.org](https://www.spaceappschallenge.org/)
                
                - **Kaggle Competitions**
                  - "Exoplanet Hunting in Deep Space"
                  - Competencias de clasificación con premios
                
                #### 📱 Apps y Herramientas Interactivas
                
                - **Eyes on Exoplanets** (NASA)
                  - [eyes.nasa.gov/apps/exo](https://eyes.jpl.nasa.gov/apps/exo/)
                  - Visualización 3D de exoplanetas confirmados
                  - "Viajar" virtualmente a sistemas planetarios
                
                - **Exoplanet Travel Bureau**
                  - [exoplanets.nasa.gov/alien-worlds/exoplanet-travel-bureau](https://exoplanets.nasa.gov/alien-worlds/exoplanet-travel-bureau/)
                  - Posters retro de exoplanetas
                  - Información detallada de cada mundo
                
                #### 📖 Libros Recomendados
                
                - **"Exoplanets" by Sara Seager** (2010)
                  - Libro técnico exhaustivo
                  - Métodos de detección y caracterización
                
                - **"Five Billion Years of Solitude" by Lee Billings** (2013)
                  - Historia de la búsqueda de exoplanetas
                  - Perspectiva narrativa y humana
                
                - **"The Exoplanet Handbook" by Michael Perryman** (2018)
                  - Manual completo actualizado
                  - Desde observación hasta astrobiología
                
                #### 🌐 Comunidades y Foros
                
                - **Exoplanet Talk** (Zooniverse)
                  - [zooniverse.org/projects/ianc2/exoplanet-explorers](https://www.zooniverse.org/)
                  - Ciencia ciudadana colaborativa
                
                - **r/Exoplanets** (Reddit)
                  - Comunidad activa
                  - Noticias y discusiones
                
                - **TESS Science Community** (Google Groups)
                  - Foro técnico para usuarios de TESS
                  - Preguntas y respuestas de expertos
                """)

            elif resource_page == "🔬 Entender las Curvas de Luz":
                st.markdown("""
                ### 🔬 Entender las Curvas de Luz
                
                Una **curva de luz** es un gráfico del brillo de una estrella a lo largo del tiempo. 
                Es la herramienta fundamental para detectar exoplanetas mediante el método de tránsitos.
                
                #### 📈 ¿Qué es una Curva de Luz?
                
                **Definición:**
                Una curva de luz registra la **intensidad de luz** (flujo) de una estrella en función del **tiempo**.
                
                **Ejes del gráfico:**
                - **Eje X (horizontal):** Tiempo, usualmente en días (BJD, HJD, o tiempo relativo)
                - **Eje Y (vertical):** Flujo de luz, normalizado (típicamente alrededor de 1.0)
                
                **Ejemplo típico:**
                ```
                Flujo
                1.02 |     •  •     •  •     •
                1.01 |  •           •     •     •
                1.00 | •  •  •  •  •  •  •  •  •  •
                0.99 |        •••               •••
                0.98 |        •••               •••
                 +---------------------------
                     0   2   4   6   8   10  (días)
                ```
                
                En este ejemplo, los "valles" en ~2 y ~8 días indican posibles tránsitos planetarios.
                
                #### 🌟 ¿Cómo se Genera una Curva de Luz?
                
                **1. Observación telescópica:**
                - Telescopios espaciales (Kepler, TESS) apuntan a una estrella
                - CCD (detector de imagen) captura fotones
                - Mediciones repetidas cada 1-30 minutos (cadencia)
                
                **2. Fotometría:**
                - Se cuenta el número de fotones recibidos en cada exposición
                - Se convierte a "flujo" (energía por unidad de tiempo)
                - Se registra marca de tiempo precisa (BJD: Barycentric Julian Date)
                
                **3. Procesamiento:**
                - Se eliminan efectos instrumentales (ganancia del detector, píxeles malos)
                - Se corrigen efectos de movimiento (jitter, deriva)
                - Se normaliza por el brillo promedio de la estrella
                
                #### 🪐 El Método de Tránsitos
                
                **Principio básico:**
                Cuando un planeta pasa frente a su estrella (desde nuestro punto de vista), 
                bloquea una pequeña fracción de la luz → el brillo disminuye temporalmente.
                
                **Características de un tránsito:**
                
                1. **Periodicidad:** Se repite cada vez que el planeta completa una órbita
                   - Periodo orbital = tiempo entre tránsitos
                   - Ej: Júpiter orbita el Sol en 12 años → tránsitos cada 12 años
                
                2. **Profundidad del tránsito:**
                   - Fracción de luz bloqueada
                   - Depende del tamaño relativo planeta/estrella
                   - Fórmula: depth ≈ (R_planeta / R_estrella)²
                   - Ej: Tierra/Sol → (6,371 / 696,000)² ≈ 0.008% (84 ppm)
                
                3. **Duración del tránsito:**
                   - Tiempo que tarda el planeta en cruzar el disco estelar
                   - Depende de velocidad orbital y tamaño de la estrella
                   - Típico: 1-6 horas para planetas cercanos, hasta 16 horas para lejanos
                
                4. **Forma del tránsito:**
                   - Ingreso: Brillo baja gradualmente (planeta entra al disco)
                   - Fondo plano: Brillo mínimo constante (planeta completamente frente a estrella)
                   - Egreso: Brillo sube gradualmente (planeta sale del disco)
                
                #### 📊 Tipos de Señales en Curvas de Luz
                
                **A) Tránsito planetario** ✅
                - Caída periódica del brillo (0.01% - 3%)
                - Duración: horas
                - Forma: U o V simétrica
                - Se repite con periodo constante
                
                **B) Eclipse binario** ⚠️
                - Similar a tránsito pero MÁS PROFUNDO (>5%)
                - Dos eclipses por periodo (primario y secundario)
                - Señal causada por dos estrellas orbitándose
                - Falso positivo común
                
                **C) Variabilidad estelar** 🌟
                - Manchas estelares rotando
                - Pulsaciones de la estrella
                - Cambios NO periódicos o con periodo irregular
                - Ruido, no tránsito
                
                **D) Ruido instrumental** 📡
                - Fluctuaciones aleatorias del detector
                - Cambios de temperatura del satélite
                - Deriva de fondo cósmico
                - Se elimina en preprocesamiento
                
                #### 🔍 Parámetros Clave de las Curvas de Luz
                
                **1. SNR (Signal-to-Noise Ratio) - Relación Señal/Ruido:**
                - Mide qué tan clara es la señal del tránsito vs. el ruido
                - **Fórmula:** SNR = Profundidad / σ_ruido
                - **Interpretación:**
                  - SNR > 10: Detección muy confiable
                  - SNR 7-10: Detección buena
                  - SNR 5-7: Detección marginal
                  - SNR < 5: Probablemente ruido, no tránsito real
                
                **2. Profundidad (Depth):**
                - Fracción de luz bloqueada durante el tránsito
                - **Unidades:** Porcentaje (%) o partes por millón (ppm)
                - **Ejemplos:**
                  - Júpiter/Sol: ~1% (10,000 ppm)
                  - Tierra/Sol: 0.008% (84 ppm)
                  - Supertiera: 0.02-0.1% (200-1000 ppm)
                
                **3. Periodo (Period):**
                - Tiempo entre tránsitos sucesivos
                - **Unidades:** Días
                - **Rango típico:** 0.5 días (Júpiter caliente) a 300+ días (zona habitable)
                
                **4. Duración (Duration):**
                - Tiempo del tránsito completo (ingreso a egreso)
                - **Unidades:** Horas
                - **Depende de:** Tamaño de estrella, velocidad orbital, geometría
                
                **5. Época (Epoch):**
                - Momento del primer tránsito observado
                - Usado para predecir tránsitos futuros
                
                #### 🧮 Física del Tránsito: Ecuaciones Clave
                
                **Profundidad del tránsito:**
                ```
                δ = (R_p / R_*)²
                
                Donde:
                - δ = profundidad (fracción)
                - R_p = radio del planeta
                - R_* = radio de la estrella
                ```
                
                **Duración del tránsito:**
                ```
                T_dur ≈ (P/π) × (R_*/a) × √(1 - b²)
                
                Donde:
                - P = periodo orbital
                - R_* = radio estelar
                - a = semieje mayor de la órbita
                - b = parámetro de impacto (0 = central, 1 = rasante)
                ```
                
                **Relación periodo-distancia (3ª Ley de Kepler):**
                ```
                a³ / P² = G(M_* + M_p) / 4π²
                
                Para M_p << M_*:
                a ≈ ∛[(G M_* P²) / (4π²)]
                
                Donde:
                - a = distancia planeta-estrella
                - P = periodo
                - M_* = masa de la estrella
                - G = constante gravitacional
                ```
                
                #### 📐 Geometría del Tránsito
                
                **Probabilidad de tránsito observable:**
                ```
                P_tránsito ≈ R_* / a
                
                Para estrella tipo solar y planeta en zona habitable:
                P_tránsito ≈ 0.5%
                
                ¡Solo 1 de cada 200 planetas es observable por tránsito!
                ```
                
                **Parámetro de impacto (b):**
                - b = 0: Tránsito central (máxima duración)
                - b = 0.5: Tránsito intermedio
                - b = 1: Tránsito rasante (mínima duración)
                - b > 1: No hay tránsito
                
                #### 🔬 Técnicas de Análisis
                
                **1. Normalización:**
                - Dividir todos los valores de flujo por la mediana
                - Resultado: curva centrada en 1.0
                - Facilita comparación entre estrellas de diferente brillo
                
                **2. Detrending (eliminación de tendencias):**
                - Remover variaciones lentas (temperatura, deriva)
                - Métodos: ajuste polinomial, mediana móvil, Gaussian Processes
                
                **3. Detección de outliers:**
                - Eliminar puntos >5σ del promedio
                - Causados por rayos cósmicos, errores de lectura
                
                **4. Fold (plegado por fase):**
                - Apilar todos los tránsitos alineados por fase
                - Mejora SNR sumando múltiples tránsitos
                - Revela forma promedio del tránsito
                
                **5. Periodograma:**
                - Buscar periodicidades en los datos
                - Métodos: BLS (Box Least Squares), Lomb-Scargle
                - Identifica el periodo orbital más probable
                
                #### 🎯 Cómo ExoHunter Procesa las Curvas
                
                **Pipeline de ExoHunter:**
                
                1. **Carga de datos:** Lee CSV/NPZ con time y flux
                2. **Normalización:** Divide flux por mediana
                3. **Detrending:** Elimina tendencias de largo plazo
                4. **Detección de periodo:** BLS automático (si no se provee)
                5. **Extracción de features:**
                   - SNR, profundidad, duración
                   - KOI score, características espectrales
                6. **Clasificación AI:**
                   - CNN: Analiza forma completa de curva
                   - RandomForest: Valida con features numéricas
                7. **Post-procesamiento:**
                   - Marca ventanas de tránsito
                   - Genera curva plegada
                   - Calcula confianza final
                
                #### 📚 Términos Clave
                
                - **BJD (Barycentric Julian Date):** Tiempo corregido al baricentro del Sistema Solar
                - **Cadencia:** Frecuencia de mediciones (e.g., Kepler: 30 min, TESS: 2 min)
                - **Quarters:** Divisiones temporales de Kepler (Q0-Q17, ~3 meses cada uno)
                - **Sectors:** Divisiones temporales de TESS (~27 días cada uno)
                - **Aperture:** Región de píxeles sumados para medir flujo de estrella
                - **SAP flux:** Simple Aperture Photometry - flujo sin corregir
                - **PDCSAP flux:** Pre-search Data Conditioning SAP - flujo corregido (recomendado)
                
                #### 💡 Consejos para Interpretar Curvas
                
                **Señales de tránsito genuino:**
                ✅ Caída periódica con periodo constante
                ✅ Profundidad < 5% (típico de planetas)
                ✅ Forma simétrica (U o V)
                ✅ Múltiples tránsitos observados (≥3)
                ✅ SNR > 7
                
                **Señales sospechosas (posibles falsos positivos):**
                ⚠️ Profundidad > 10% (probablemente binaria)
                ⚠️ Forma irregular o asimétrica
                ⚠️ Periodo variable o no constante
                ⚠️ Solo 1-2 eventos observados
                ⚠️ SNR < 5
                
                **Próximo paso:** Lee "🎯 Interpretar Resultados de IA" para entender cómo el modelo toma decisiones.
                """)

            elif resource_page == "🎯 Interpretar Resultados de IA":
                st.markdown("""
                ### 🎯 Interpretar Resultados de IA
                
                ExoHunter utiliza dos modelos de inteligencia artificial complementarios para clasificar exoplanetas.
                Esta guía te ayuda a entender qué significan los resultados y cómo interpretarlos correctamente.
                
                #### 🤖 Arquitectura del Sistema de IA
                
                **Modelo 1: Red Neuronal Convolucional (CNN)**
                - **Input:** Serie temporal completa de la curva de luz (3000 puntos)
                - **Arquitectura:** 3 capas convolucionales + 2 capas densas
                - **Función:** Detecta patrones visuales en la forma de la curva
                - **Output:** Probabilidades para cada clase [confirmed, candidate, false_positive]
                
                **Modelo 2: Random Forest**
                - **Input:** 6 features numéricas extraídas (KOI score, SNR, periodo, radio, profundidad, duración)
                - **Arquitectura:** 100 árboles de decisión
                - **Función:** Validación basada en características físicas
                - **Output:** Predicción de clase con feature importance
                
                **Combinación (Ensemble):**
                - Se promedian las probabilidades de ambos modelos
                - La predicción final es la clase con mayor probabilidad combinada
                - La confianza es el porcentaje de la clase predicha
                
                #### 📊 Entender las Predicciones
                
                **Clase 1: 🟢 Confirmed (Confirmado)**
                
                **Significado:**
                - El modelo tiene alta confianza de que es un exoplaneta real
                - Señal de tránsito clara y consistente con planeta
                - Características físicas dentro de rangos esperados
                
                **Criterios típicos:**
                - SNR > 10
                - Profundidad: 0.01% - 3%
                - Periodo: >0.5 días
                - Múltiples tránsitos detectados
                - KOI score > 0.7 (si disponible)
                
                **Interpretación por confianza:**
                - **90-100%:** Muy alta confianza → Casi seguro que es planeta
                - **80-90%:** Alta confianza → Muy probable que sea planeta
                - **70-80%:** Confianza moderada-alta → Candidato fuerte
                
                **Acción recomendada:**
                - ✅ Aceptar como exoplaneta candidato
                - ✅ Recomendar para observaciones de seguimiento
                - ✅ Incluir en publicaciones/análisis
                
                **Clase 2: 🟡 Candidate (Candidato)**
                
                **Significado:**
                - Señal de tránsito presente pero con incertidumbres
                - Podría ser planeta pero requiere más validación
                - Características ambiguas o SNR moderado
                
                **Criterios típicos:**
                - SNR: 5-10 (límite de detección)
                - Señal periódica pero ruidosa
                - Pocos tránsitos observados (2-3)
                - KOI score: 0.4-0.7
                
                **Interpretación por confianza:**
                - **70-90%:** Candidato fuerte → Prioridad para validación
                - **50-70%:** Candidato moderado → Requiere más datos
                - **<50%:** Candidato débil → Alto riesgo de falso positivo
                
                **Acción recomendada:**
                - ⚠️ Marcar como candidato (no confirmado)
                - ⚠️ Solicitar más datos o trimestres adicionales
                - ⚠️ Aplicar tests de validación adicionales
                - ⚠️ Buscar espectroscopía de velocidad radial
                
                **Clase 3: 🔴 False Positive (Falso Positivo)**
                
                **Significado:**
                - La señal NO es causada por un exoplaneta
                - Puede ser binaria eclipsante, ruido, o artefacto instrumental
                
                **Causas comunes:**
                - **Binaria eclipsante:** Dos estrellas orbitándose (profundidad >5%)
                - **Contaminación de fondo:** Estrella cercana contribuye señal
                - **Variabilidad estelar:** Manchas, pulsaciones
                - **Ruido instrumental:** Artefactos del detector
                
                **Criterios típicos:**
                - Profundidad > 10% (demasiado grande para planeta)
                - Forma irregular (no tipo U/V)
                - Periodo variable
                - SNR bajo con forma extraña
                - Eclipse secundario presente (indica binaria)
                
                **Interpretación por confianza:**
                - **90-100%:** Muy seguro que NO es planeta
                - **70-90%:** Probable falso positivo
                - **50-70%:** Posible falso positivo (revisar manualmente)
                
                **Acción recomendada:**
                - ❌ Descartar como exoplaneta
                - ❌ Investigar causa (binaria, contaminación)
                - ❌ Eliminar de catálogos de candidatos
                
                #### 📈 Interpretar Métricas Clave
                
                **1. Confianza (Confidence):**
                
                La confianza indica qué tan seguro está el modelo de su predicción.
                
                **Fórmula:** Confidence = max(P_confirmed, P_candidate, P_false_positive)
                
                **Rangos:**
                - **>90%:** Predicción muy confiable
                - **70-90%:** Predicción confiable
                - **50-70%:** Predicción incierta (zona gris)
                - **<50%:** Modelo inseguro (requiere revisión humana)
                
                **Ejemplo:**
                ```
                Probabilidades:
                - Confirmed: 0.82 (82%)
                - Candidate: 0.12 (12%)
                - False Positive: 0.06 (6%)
                
                → Predicción: Confirmed
                → Confianza: 82%
                ```
                
                **2. SNR (Signal-to-Noise Ratio):**
                
                Mide la calidad de la señal de tránsito vs. ruido.
                
                **Interpretación:**
                - **>15:** Excelente - Detección inequívoca
                - **10-15:** Muy buena - Alta confianza
                - **7-10:** Buena - Detección confiable
                - **5-7:** Marginal - Requiere validación
                - **<5:** Mala - Probablemente ruido
                
                **Impacto en clasificación:**
                - SNR alto → modelo tiende a "Confirmed"
                - SNR bajo → modelo tiende a "Candidate" o "False Positive"
                
                **3. Profundidad del Tránsito (Depth):**
                
                Fracción de luz bloqueada por el planeta.
                
                **Rangos esperados:**
                - **0.01-0.1%:** Planetas tipo Tierra/SuperTierra
                - **0.1-1%:** Neptunos, Jupiteres
                - **1-3%:** Jupiteres muy grandes
                - **>5%:** Sospechoso - probablemente binaria eclipsante
                - **>10%:** Casi seguro falso positivo (binaria)
                
                **Uso en clasificación:**
                - Profundidad física → modelo valida tamaño del planeta
                - Profundidad extrema → indicador de falso positivo
                
                **4. Periodo Orbital (Period):**
                
                Tiempo entre tránsitos sucesivos.
                
                **Rangos físicos:**
                - **<0.5 días:** Muy raro - planetas ultra-calientes
                - **0.5-10 días:** Común - Jupiteres calientes, planetas cercanos
                - **10-100 días:** Común - Planetas templados
                - **100-400 días:** Zona habitable (estrellas tipo solar)
                - **>400 días:** Difícil de detectar (pocos tránsitos)
                
                **5. KOI Score (si disponible):**
                
                Score asignado por pipeline de Kepler (0-1).
                
                **Interpretación:**
                - **>0.9:** Muy alta probabilidad de planeta
                - **0.7-0.9:** Alta probabilidad
                - **0.5-0.7:** Probabilidad moderada
                - **<0.5:** Baja probabilidad (probablemente FP)
                
                #### 🔍 Feature Importance (Importancia de Características)
                
                ExoHunter muestra qué features influyeron más en la decisión.
                
                **Features principales:**
                
                1. **koi_score (35-40%):** Score de confianza de Kepler/TESS
                   - Si está alto, influye fuertemente hacia "Confirmed"
                
                2. **koi_model_snr (20-25%):** Signal-to-Noise Ratio
                   - SNR alto → "Confirmed", SNR bajo → "False Positive"
                
                3. **koi_prad (10-15%):** Radio del planeta
                   - Valida si el tamaño es consistente con planeta
                
                4. **koi_period (10-15%):** Periodo orbital
                   - Periodos raros pueden bajar confianza
                
                5. **koi_depth (8-10%):** Profundidad de tránsito
                   - Profundidad extrema → "False Positive"
                
                6. **koi_duration (5-8%):** Duración del tránsito
                   - Duración consistente con órbita → aumenta confianza
                
                **Cómo leer el gráfico:**
                - Barras verdes (>25%): Features críticas en la decisión
                - Barras naranjas (15-25%): Features importantes
                - Barras rojas (<15%): Features secundarias
                
                #### ⚠️ Casos Límite y Ambiguos
                
                **Caso 1: Confianza baja (<50%)**
                
                **Causas:**
                - Señal muy débil (SNR < 5)
                - Características contradictorias
                - Pocos tránsitos observados
                - Datos de baja calidad
                
                **Acción:**
                - Revisar curva de luz manualmente
                - Buscar más datos (más trimestres)
                - Aplicar análisis espectroscópico
                - No confiar ciegamente en el modelo
                
                **Caso 2: "Confirmed" con SNR bajo (<7)**
                
                **Interpretación:**
                - Modelo detecta patrón de tránsito
                - Pero señal es débil (ruidosa)
                - Mayor riesgo de falso positivo
                
                **Acción:**
                - Re-clasificar como "Candidate"
                - Solicitar observaciones adicionales
                - Verificar con otros métodos (velocidad radial)
                
                **Caso 3: "False Positive" con profundidad normal (<3%)**
                
                **Posibles razones:**
                - Periodo irregular (no constante)
                - Forma de tránsito extraña
                - Contaminación de estrella cercana
                - Modelo detectó algo anómalo no visible a ojo
                
                **Acción:**
                - Revisar visualmente la curva de luz
                - Verificar periodo (debe ser constante)
                - Buscar eclipse secundario (indica binaria)
                
                #### 🎯 Mejores Prácticas de Interpretación
                
                **1. No confiar solo en la etiqueta:**
                - ✅ Revisar también la confianza
                - ✅ Verificar métricas (SNR, profundidad, periodo)
                - ✅ Mirar la curva de luz visualmente
                
                **2. Usar múltiples indicadores:**
                - ✅ Confianza >80% + SNR >10 → muy confiable
                - ✅ Confianza 50-80% → revisar features
                - ✅ Profundidad >5% → sospechoso sin importar confianza
                
                **3. Validación cruzada:**
                - ✅ Comparar con catálogos oficiales (si es KOI/TOI conocido)
                - ✅ Verificar con otros modelos (Robovetter de Kepler)
                - ✅ Buscar literatura publicada sobre el objeto
                
                **4. Contexto astrofísico:**
                - ✅ Periodo en zona habitable → requiere SNR más alto
                - ✅ Radio < 1.5 R⊕ → difícil de detectar, mayor incertidumbre
                - ✅ Estrella pequeña (enana M) → tránsitos más profundos
                
                #### 🧠 Limitaciones del Modelo
                
                **Qué hace bien el modelo:**
                ✅ Detectar tránsitos periódicos claros (SNR >7)
                ✅ Distinguir planetas de binarias (>90% precisión)
                ✅ Clasificar KOIs de Kepler (entrenado en DR25)
                ✅ Generalizar a TESS (arquitectura similar)
                
                **Limitaciones conocidas:**
                ❌ SNR <5: Tasa de falsos positivos aumenta >30%
                ❌ Pocos tránsitos (1-2): Puede confundir con ruido
                ❌ Datos no-Kepler/TESS: Puede tener menor precisión
                ❌ Sistemas complejos: Tránsitos múltiples pueden confundir
                
                **Cuándo desconfiar del modelo:**
                - ⚠️ Confianza <60%
                - ⚠️ SNR <5
                - ⚠️ Solo 1-2 tránsitos observados
                - ⚠️ Datos de fuente desconocida
                - ⚠️ Características físicas extremas
                
                #### 📝 Reporte de Resultados
                
                **Al reportar un exoplaneta candidato:**
                
                **Incluir:**
                1. Predicción del modelo (Confirmed/Candidate/FP)
                2. Confianza (%)
                3. Métricas clave (SNR, periodo, profundidad)
                4. Número de tránsitos observados
                5. Fuente de datos (Kepler Q1-Q17, TESS Sector X)
                6. Feature importance (qué influyó en decisión)
                
                **Ejemplo de reporte:**
                ```
                Objetivo: KOI-752.01 (Kepler-62e)
                Predicción: CONFIRMED
                Confianza: 94.2%
                
                Métricas:
                - SNR: 12.8
                - Periodo: 122.38 días
                - Profundidad: 0.041%
                - Duración: 5.2 horas
                - Radio estimado: 1.61 R⊕
                
                Features importantes:
                - koi_score: 0.969 (38% importancia)
                - SNR: 12.8 (24% importancia)
                
                Observaciones: 4 tránsitos detectados en Q1-Q17
                Conclusión: Candidato muy fuerte, consistente con
                        súper-Tierra en zona habitable
                ```
                
                #### 🚀 Siguientes Pasos Después de Clasificación
                
                **Si es "Confirmed" (>80% confianza):**
                1. ✅ Comparar con catálogo oficial NASA
                2. ✅ Buscar observaciones de velocidad radial
                3. ✅ Calcular características físicas (masa, densidad)
                4. ✅ Evaluar habitabilidad (si está en zona templada)
                
                **Si es "Candidate" (50-80% confianza):**
                1. ⚠️ Descargar más datos (trimestres adicionales)
                2. ⚠️ Aplicar tests estadísticos (odd-even, secondary eclipse)
                3. ⚠️ Re-analizar con parámetros ajustados
                4. ⚠️ Solicitar tiempo de telescopio para seguimiento
                
                **Si es "False Positive" (>70% confianza):**
                1. ❌ Descartar como exoplaneta
                2. 🔍 Investigar causa (binaria, contaminación)
                3. 🔍 Verificar con imágenes de alta resolución
                4. 🔍 Si era KOI conocido, reportar disposición incorrecta
                
                ---
                
                **Recursos adicionales:**
                - Para entender la física detrás de las métricas, lee "🔬 Entender las Curvas de Luz"
                - Para mejorar tus datos de entrada, consulta "📄 Formatos de Archivo"
                - Para casos prácticos paso a paso, ve a "🚀 Guía de Uso Completa"
                """)

                st.markdown("---")

                st.markdown("- [Documentación](README.md)")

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
            help=
            "Acepta curvas de luz (time,flux) o catálogos NASA con comentarios #"
        )

        if uploaded_file is not None:
            try:
                # Primero, intentar leer con pandas ignorando comentarios #
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file,
                                 comment='#',
                                 on_bad_lines='skip')

                # Detectar tipo de archivo
                is_nasa_catalog = False
                is_light_curve = False

                # Verificar si es un catálogo NASA (buscar columnas típicas)
                nasa_columns = [
                    'kepid', 'koi_disposition', 'pl_name', 'hostname',
                    'koi_period', 'koi_prad', 'pl_orbper', 'pl_rade'
                ]
                if any(col in df.columns for col in nasa_columns):
                    is_nasa_catalog = True
                    st.success(
                        f"✅ **Catálogo NASA detectado** - {len(df)} registros encontrados"
                    )
                elif 'time' in df.columns and 'flux' in df.columns:
                    is_light_curve = True
                    st.success(
                        f"✅ **Curva de luz detectada** - {len(df)} puntos de datos"
                    )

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
                            confirmed = len(
                                df[df['koi_disposition'] == 'CONFIRMED'])
                            st.metric("Confirmados", confirmed)
                        elif 'pl_name' in df.columns:
                            st.metric("Exoplanetas",
                                      len(df[df['pl_name'].notna()]))

                    # Vista previa de columnas
                    with st.expander("📋 Ver columnas disponibles",
                                     expanded=False):
                        cols_info = pd.DataFrame({
                            'Columna':
                            df.columns,
                            'Tipo':
                            df.dtypes.values,
                            'Valores no-nulos':
                            [df[col].notna().sum() for col in df.columns]
                        })
                        st.dataframe(cols_info, use_container_width=True)

                    # Filtros dinámicos
                    st.markdown("### 🔍 Filtros")

                    filter_col1, filter_col2 = st.columns(2)

                    df_filtered: pd.DataFrame = df.copy()

                    # Filtro por disposición (si existe)
                    if 'koi_disposition' in df.columns:
                        with filter_col1:
                            dispositions = df['koi_disposition'].dropna(
                            ).unique().tolist()
                            selected_disp = st.multiselect(
                                "Disposición",
                                options=dispositions,
                                default=dispositions)
                            if selected_disp:
                                df_filtered = pd.DataFrame(
                                    df_filtered[df_filtered['koi_disposition'].
                                                isin(selected_disp)])

                    # Filtro por período orbital (si existe)
                    period_col = None
                    for col in ['koi_period', 'pl_orbper']:
                        if col in df.columns:
                            period_col = col
                            break

                    if period_col:
                        with filter_col2:
                            period_series = pd.Series(
                                df_filtered[period_col]).dropna()
                            if len(period_series) > 0:
                                period_min = float(period_series.min())
                                period_max = float(period_series.max())
                                selected_period = st.slider(
                                    f"Período orbital [{period_col}] (días)",
                                    min_value=period_min,
                                    max_value=period_max,
                                    value=(period_min, period_max))
                                df_filtered = pd.DataFrame(
                                    df_filtered[(df_filtered[period_col] >=
                                                 selected_period[0])
                                                & (df_filtered[period_col] <=
                                                   selected_period[1])])

                    st.info(
                        f"📌 Mostrando {len(df_filtered)} de {len(df)} registros"
                    )

                    # Tabla de datos filtrados
                    st.markdown("### 📋 Datos")

                    # Seleccionar columnas clave para mostrar
                    display_cols = []
                    for col in [
                            'pl_name', 'hostname', 'kepler_name', 'kepoi_name',
                            'koi_disposition', 'koi_period', 'pl_orbper',
                            'koi_prad', 'pl_rade', 'koi_teq', 'pl_eqt',
                            'disc_year', 'discoverymethod', 'koi_kepmag'
                    ]:
                        if col in df_filtered.columns:
                            display_cols.append(col)

                    # Asegurar que df_filtered es un DataFrame
                    df_display = pd.DataFrame(df_filtered)

                    if display_cols:
                        st.dataframe(df_display[display_cols].head(100),
                                     use_container_width=True)
                        if len(df_display) > 100:
                            st.warning(
                                f"⚠️ Mostrando solo las primeras 100 filas de {len(df_display)}"
                            )
                    else:
                        st.dataframe(df_display.head(100),
                                     use_container_width=True)

                    # Opción de descarga
                    st.markdown("### 💾 Exportar")
                    csv_export = df_display.to_csv(index=False)
                    st.download_button(
                        label="⬇️ Descargar datos filtrados (CSV)",
                        data=csv_export,
                        file_name=
                        f"nasa_catalog_filtered_{len(df_filtered)}_records.csv",
                        mime="text/csv")

                    # Detener el flujo aquí para catálogos NASA
                    st.stop()

                # ==== PROCESAMIENTO DE CURVA DE LUZ ====
                if is_light_curve or not is_nasa_catalog:
                    # Ya tenemos df cargado, solo procesamos como curva de luz
                    if 'time' not in df.columns or 'flux' not in df.columns:
                        st.error(
                            f"""❌ El archivo no contiene columnas 'time' y 'flux'
                        
📋 **Columnas encontradas:** {', '.join(df.columns[:10])}

💡 **Tip:** Para análisis de curvas de luz, necesitas un archivo CSV con columnas `time` y `flux`."""
                        )
                    else:
                        # Mostrar vista previa
                        st.info(
                            f"📋 Filas encontradas en el archivo: **{len(df)}**"
                        )

                        with st.expander(
                                "👀 Ver vista previa de los datos leídos",
                                expanded=False):
                            st.dataframe(df.head(10), use_container_width=True)

                        # Convertir a numérico y eliminar filas con valores inválidos
                        df['time'] = pd.to_numeric(df['time'], errors='coerce')
                        df['flux'] = pd.to_numeric(df['flux'], errors='coerce')
                        df_clean = df.dropna(subset=['time', 'flux'])

                        if len(df_clean) < 10:
                            skipped = len(df) - len(df_clean)
                            st.error(
                                f"""❌ **Se requieren al menos 10 puntos de datos válidos**
                            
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
                                st.warning(
                                    f"⚠️ Se omitieron {skipped} líneas con datos inválidos"
                                )

                            st.success(
                                f"✅ Archivo cargado: {len(time_data)} puntos de datos válidos"
                            )

            except Exception as e:
                st.error(f"❌ Error leyendo archivo: {str(e)}")

    elif input_mode == "📊 Datos de demostración":
        st.header("📊 Curvas de Demostración")
        st.markdown("Selecciona una curva de luz de ejemplo para análisis")

        demo_data = load_demo_data()

        if demo_data:
            selected_demo = st.selectbox("Seleccionar ejemplo:",
                                         list(demo_data.keys()))

            if selected_demo:
                demo = demo_data[selected_demo]
                time_data = demo['time']
                flux_data = demo['flux']
                data_description = demo['description']
                st.info(f"📈 {data_description}")
        else:
            st.warning(
                "⚠️ No hay datos de demostración disponibles. Genera algunos con: `python data/generate_synthetic.py`"
            )

    elif input_mode == "✏️ Entrada manual":
        st.header("✏️ Entrada Manual de Datos")
        st.markdown(
            "Ingresa los datos de tiempo y flujo manualmente o especifica parámetros del exoplaneta"
        )

        manual_mode = st.radio(
            "Modo de entrada manual:",
            ["Pegar arrays de datos", "Especificar parámetros del exoplaneta"])

        if manual_mode == "Pegar arrays de datos":
            col1, col2 = st.columns(2)

            with col1:
                time_input = st.text_area(
                    "Vector de tiempo (separado por comas)",
                    placeholder="0.0, 0.1, 0.2, 0.3, ...",
                    height=150)

            with col2:
                flux_input = st.text_area(
                    "Vector de flujo (separado por comas)",
                    placeholder="1.0, 0.998, 1.002, 0.985, ...",
                    height=150)

            if time_input and flux_input:
                try:
                    time_data = np.array([
                        float(x.strip()) for x in time_input.split(',')
                        if x.strip()
                    ])
                    flux_data = np.array([
                        float(x.strip()) for x in flux_input.split(',')
                        if x.strip()
                    ])

                    if len(time_data) != len(flux_data):
                        st.error(
                            "❌ Los vectores de tiempo y flujo deben tener la misma longitud"
                        )
                    elif len(time_data) < 10:
                        st.error("❌ Se requieren al menos 10 puntos de datos")
                    else:
                        data_description = f"Datos manuales: {len(time_data)} puntos"
                        st.success(
                            f"✅ Datos cargados: {len(time_data)} puntos")

                except ValueError:
                    st.error(
                        "❌ Error en el formato de los datos. Usa números separados por comas."
                    )

        else:  # Especificar parámetros del exoplaneta
            st.markdown(
                "**Especifica las características del exoplaneta que buscas:**"
            )

            col1, col2 = st.columns(2)
            with col1:
                target_period = st.number_input(
                    "Periodo orbital esperado (días)",
                    value=3.5,
                    min_value=0.5,
                    max_value=100.0)
                target_depth = st.slider(
                    "Profundidad del tránsito esperada (%)", 0.1, 5.0, 1.0,
                    0.1)

            with col2:
                noise_level = st.slider("Nivel de ruido esperado", 0.001, 0.01,
                                        0.002, 0.001)
                duration_hours = st.number_input(
                    "Duración del tránsito (horas)",
                    value=3.0,
                    min_value=0.5,
                    max_value=12.0)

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
                    transit_mask = (time_data >= transit_start) & (
                        time_data <= transit_end)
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
        preview_fig = create_lightcurve_plot(
            time_data, flux_data, title=f"Preview: {data_description}")
        st.plotly_chart(preview_fig, use_container_width=True)

        # Estadísticas básicas
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("📊 Puntos de Datos", f"{len(time_data):,}")
        with col2:
            st.metric("⏱️ Duración",
                      f"{time_data.max() - time_data.min():.1f} días")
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
                    class_name = prediction.get('prediction_class',
                                                'Desconocido')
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
                    """,
                                unsafe_allow_html=True)

                    # Mostrar probabilidades de cada clase
                    if 'class_probabilities' in prediction:
                        st.markdown("#### 📊 Probabilidades por Categoría")
                        probs = prediction['class_probabilities']

                        col1, col2, col3 = st.columns(3)
                        with col1:
                            conf_prob = probs.get('Confirmado', 0)
                            st.metric("✅ Confirmado",
                                      f"{conf_prob:.1%}",
                                      delta=f"{conf_prob-0.33:.1%}"
                                      if conf_prob > 0.33 else None,
                                      delta_color="normal")
                        with col2:
                            cand_prob = probs.get('Candidato', 0)
                            st.metric("🔍 Candidato",
                                      f"{cand_prob:.1%}",
                                      delta=f"{cand_prob-0.33:.1%}"
                                      if cand_prob > 0.33 else None,
                                      delta_color="normal")
                        with col3:
                            fp_prob = probs.get('Falso Positivo', 0)
                            st.metric("❌ Falso Positivo",
                                      f"{fp_prob:.1%}",
                                      delta=f"{fp_prob-0.33:.1%}"
                                      if fp_prob > 0.33 else None,
                                      delta_color="inverse")

                    # Sección de Interpretabilidad del Modelo
                    if 'feature_importance' in prediction or 'explanation' in prediction:
                        st.markdown("---")
                        with st.expander(
                                "🔍 ¿Por qué esta clasificación? (Interpretabilidad del Modelo)",
                                expanded=True):

                            # Explicación textual del modelo
                            if 'explanation' in prediction and prediction[
                                    'explanation']:
                                st.info(
                                    f"**💡 Explicación del Modelo:**\n\n{prediction['explanation']}"
                                )

                            # Gráfica de Feature Importance
                            if 'feature_importance' in prediction and prediction[
                                    'feature_importance']:
                                st.markdown(
                                    "#### 📊 Importancia de Características")

                                feature_importance_fig = create_feature_importance_plot(
                                    prediction['feature_importance'],
                                    prediction.get('feature_values'))
                                st.plotly_chart(feature_importance_fig,
                                                use_container_width=True)

                                st.caption(
                                    "💡 **Cómo interpretar:** Las barras muestran qué tan importante fue cada característica para la decisión del modelo. Características en verde tuvieron mayor peso en la clasificación."
                                )

                            # Tabla de Valores de Features
                            if 'feature_values' in prediction and prediction[
                                    'feature_values']:
                                st.markdown(
                                    "#### 📋 Valores Detectados de Características"
                                )

                                # Mapeo de nombres y unidades
                                feature_info = {
                                    'koi_score': ('Score de Confianza', '',
                                                  lambda x: f"{x:.3f}"),
                                    'koi_model_snr': ('Señal/Ruido (SNR)', '',
                                                      lambda x: f"{x:.2f}"),
                                    'koi_prad': ('Radio Planetario', 'R⊕',
                                                 lambda x: f"{x:.2f}"),
                                    'koi_period': ('Periodo Orbital', 'días',
                                                   lambda x: f"{x:.2f}"),
                                    'koi_depth': ('Profundidad de Tránsito',
                                                  'ppm', lambda x: f"{x:.1f}"),
                                    'koi_duration':
                                    ('Duración de Tránsito', 'horas',
                                     lambda x: f"{x:.2f}")
                                }

                                # Crear datos de tabla
                                table_data = []
                                feature_importance = prediction.get(
                                    'feature_importance', {})

                                for feature_key, value in prediction[
                                        'feature_values'].items():
                                    if feature_key in feature_info:
                                        name, unit, formatter = feature_info[
                                            feature_key]
                                        formatted_value = formatter(value)
                                        if unit:
                                            formatted_value += f" {unit}"

                                        importance = feature_importance.get(
                                            feature_key, 0) * 100

                                        table_data.append({
                                            'Característica':
                                            name,
                                            'Valor Detectado':
                                            formatted_value,
                                            'Importancia':
                                            f"{importance:.1f}%"
                                        })

                                # Ordenar por importancia
                                table_data.sort(key=lambda x: float(x[
                                    'Importancia'].rstrip('%')),
                                                reverse=True)

                                # Mostrar tabla
                                df_features = pd.DataFrame(table_data)
                                st.dataframe(df_features,
                                             use_container_width=True,
                                             hide_index=True)

                                st.caption(
                                    "💡 **Nota:** Estos valores fueron extraídos de la curva de luz y utilizados por el modelo para hacer la predicción."
                                )

                    # Métricas detalladas
                    col1, col2, col3, col4 = st.columns(4)
                    metrics = prediction.get('metrics', {})

                    with col1:
                        st.metric("🔊 SNR", f"{metrics.get('snr', 0):.1f}")
                    with col2:
                        st.metric("📉 Profundidad",
                                  f"{metrics.get('depth', 0):.1%}")
                    with col3:
                        duration = metrics.get('duration_hours', 0)
                        st.metric(
                            "⏰ Duración",
                            f"{duration:.1f}h" if duration > 0 else "N/A")
                    with col4:
                        period = prediction.get('suggested_period_days')
                        st.metric("🔄 Periodo",
                                  f"{period:.2f}d" if period else "N/A")

                    # Gráficos de análisis
                    st.subheader("📊 Análisis Detallado")

                    # Gráfico principal con tránsitos marcados
                    main_fig = create_lightcurve_plot(
                        time_data,
                        flux_data,
                        transit_windows=prediction.get('transit_windows', []),
                        title="Curva de Luz con Tránsitos Detectados")
                    st.plotly_chart(main_fig, use_container_width=True)

                    # Curva plegada por fase si hay periodo detectado
                    if prediction.get('suggested_period_days'):
                        phase_fig = create_phase_folded_plot(
                            time_data, flux_data,
                            prediction['suggested_period_days'])
                        if phase_fig:
                            st.plotly_chart(phase_fig,
                                            use_container_width=True)

                    # Botón de "Ir al Exoplaneta" solo para confirmed y candidate
                    if label in ['confirmed', 'candidate']:
                        st.markdown("---")

                        col1, col2, col3 = st.columns([1, 2, 1])
                        with col2:
                            if st.button("🚀 **Ir al Exoplaneta**",
                                         type="primary"):
                                planet_data = {
                                    'period':
                                    f"{prediction.get('suggested_period_days', 0):.2f}",
                                    'depth': metrics.get('depth', 0),
                                    'snr': metrics.get('snr', 0),
                                    'confidence':
                                    prediction.get('confidence', 0)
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
                            file_name=
                            f"exohunter_results_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                            mime="application/json")

                    with col2:
                        # Exportar como PDF
                        try:
                            pdf_data = generate_pdf_report(
                                prediction, {
                                    'time': time_data,
                                    'flux': flux_data
                                })
                            st.download_button(
                                label="📄 Descargar Reporte PDF",
                                data=pdf_data,
                                file_name=
                                f"exohunter_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                                mime="application/pdf")
                        except Exception as e:
                            st.warning(
                                "⚠️ Reporte PDF no disponible. Descarga el JSON como alternativa."
                            )

                else:
                    st.error(
                        "❌ Error al analizar los datos. Verifique la conexión con la API."
                    )

        elif analyze_button and not api_status:
            st.error("❌ No se puede analizar: la API no está disponible.")

    # Tab 2: Buscar exoplanetas en NASA Archive
    with tab2:
        st.header("🔍 Buscar Exoplanetas en Archivo NASA")
        st.markdown(
            "Busca exoplanetas confirmados por especificaciones o explora datos reales"
        )

        # Modo de búsqueda
        search_mode = st.radio(
            "Modo de búsqueda:",
            ["🎯 Por Especificaciones", "🌟 Explorar Top Exoplanetas"],
            horizontal=True)

        if search_mode == "🎯 Por Especificaciones":
            st.subheader("Especifica parámetros de búsqueda")

            col1, col2 = st.columns(2)

            with col1:
                st.markdown("**Periodo Orbital**")
                use_period = st.checkbox("Filtrar por periodo", value=True)
                if use_period:
                    period_min = st.number_input("Mínimo (días)",
                                                 value=1.0,
                                                 min_value=0.1,
                                                 step=1.0)
                    period_max = st.number_input("Máximo (días)",
                                                 value=365.0,
                                                 min_value=1.0,
                                                 step=10.0)
                else:
                    period_min = period_max = None

                st.markdown("**Radio del Planeta**")
                use_radius = st.checkbox("Filtrar por radio", value=False)
                if use_radius:
                    radius_min = st.number_input("Mínimo (R⊕)",
                                                 value=0.5,
                                                 min_value=0.1,
                                                 step=0.1)
                    radius_max = st.number_input("Máximo (R⊕)",
                                                 value=2.0,
                                                 min_value=0.5,
                                                 step=0.5)
                else:
                    radius_min = radius_max = None

            with col2:
                st.markdown("**Distancia del Sistema**")
                use_distance = st.checkbox("Filtrar por distancia",
                                           value=False)
                if use_distance:
                    dist_min = st.number_input("Mínimo (parsecs)",
                                               value=10.0,
                                               min_value=1.0,
                                               step=10.0)
                    dist_max = st.number_input("Máximo (parsecs)",
                                               value=100.0,
                                               min_value=10.0,
                                               step=10.0)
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
                            limit=result_limit)

                        if not df_results.empty:
                            st.success(
                                f"✅ Se encontraron {len(df_results)} exoplanetas"
                            )

                            # Mapa Estelar Interactivo
                            st.markdown("---")
                            st.subheader("🗺️ Mapa Estelar Interactivo")
                            st.markdown(
                                "Visualiza la posición de los exoplanetas en el cielo"
                            )

                            from utils.nasa_exoplanet import create_sky_map
                            sky_map = create_sky_map(
                                df_results,
                                title=
                                f"Posición de {len(df_results)} Exoplanetas")

                            if sky_map:
                                st.plotly_chart(sky_map,
                                                use_container_width=True)
                                st.caption(
                                    "💡 **Cómo leer el mapa:** Cada punto representa un exoplaneta. El tamaño indica el radio del planeta, el color muestra la distancia del sistema. Pasa el mouse sobre cada punto para ver detalles."
                                )
                            else:
                                st.info(
                                    "ℹ️ No hay suficientes datos de coordenadas para generar el mapa estelar"
                                )

                            # Mostrar resultados en tabla
                            st.markdown("---")
                            st.subheader("📊 Tabla de Resultados")

                            # Seleccionar columnas relevantes para mostrar
                            display_cols = [
                                'pl_name', 'hostname', 'pl_orbper', 'pl_rade',
                                'sy_dist', 'disc_year'
                            ]
                            available_cols = [
                                col for col in display_cols
                                if col in df_results.columns
                            ]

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
                                        new_column_names.append(
                                            'Periodo (días)')
                                    elif col == 'pl_rade':
                                        new_column_names.append('Radio (R⊕)')
                                    elif col == 'sy_dist':
                                        new_column_names.append(
                                            'Distancia (pc)')
                                    elif col == 'disc_year':
                                        new_column_names.append('Año Desc.')
                                    else:
                                        new_column_names.append(str(col))
                                df_display.columns = new_column_names
                                st.dataframe(df_display,
                                             use_container_width=True)

                                # Selector para ver detalles
                                st.markdown("---")
                                selected_planet = st.selectbox(
                                    "Ver detalles de:",
                                    df_results['pl_name'].tolist()
                                    if 'pl_name' in df_results.columns else [])

                                if selected_planet:
                                    planet_data = df_results[
                                        df_results['pl_name'] ==
                                        selected_planet].iloc[0].to_dict()

                                    col1, col2, col3 = st.columns(3)

                                    with col1:
                                        st.metric(
                                            "Periodo Orbital",
                                            f"{planet_data.get('pl_orbper', 'N/A'):.2f} días"
                                            if planet_data.get('pl_orbper')
                                            else "N/A")
                                        st.metric(
                                            "Radio",
                                            f"{planet_data.get('pl_rade', 'N/A'):.2f} R⊕"
                                            if planet_data.get('pl_rade') else
                                            "N/A")

                                    with col2:
                                        st.metric(
                                            "Masa",
                                            f"{planet_data.get('pl_masse', 'N/A'):.2f} M⊕"
                                            if planet_data.get('pl_masse') else
                                            "N/A")
                                        st.metric(
                                            "Distancia",
                                            f"{planet_data.get('sy_dist', 'N/A'):.1f} pc"
                                            if planet_data.get('sy_dist') else
                                            "N/A")

                                    with col3:
                                        st.metric(
                                            "Temp. Equilibrio",
                                            f"{planet_data.get('pl_eqt', 'N/A'):.0f} K"
                                            if planet_data.get('pl_eqt') else
                                            "N/A")
                                        st.metric(
                                            "Año Descubrimiento",
                                            int(planet_data.get(
                                                'disc_year', 0))
                                            if planet_data.get('disc_year')
                                            else "N/A")

                                    st.info(
                                        f"**Método de descubrimiento:** {planet_data.get('discoverymethod', 'N/A')}"
                                    )

                                    # Mapa 3D interactivo del sistema
                                    st.markdown("---")
                                    st.subheader(
                                        "🌌 Visualización 3D del Sistema")

                                    # Parámetros orbitales
                                    period = planet_data.get('pl_orbper',
                                                             10)  # días
                                    radius_planet = planet_data.get(
                                        'pl_rade', 1.0)  # radios terrestres

                                    # Crear órbita (circular simplificada)
                                    theta = np.linspace(0, 2 * np.pi, 100)
                                    orbit_radius = 5  # AU simplificado para visualización
                                    orbit_x = orbit_radius * np.cos(theta)
                                    orbit_y = orbit_radius * np.sin(theta)
                                    orbit_z = np.zeros_like(theta)

                                    # Posición del planeta (en un punto de la órbita)
                                    planet_angle = np.pi / 4
                                    planet_x = orbit_radius * np.cos(
                                        planet_angle)
                                    planet_y = orbit_radius * np.sin(
                                        planet_angle)
                                    planet_z = 0

                                    # Crear figura 3D
                                    fig = go.Figure()

                                    # Estrella anfitriona (en el centro)
                                    fig.add_trace(
                                        go.Scatter3d(
                                            x=[0],
                                            y=[0],
                                            z=[0],
                                            mode='markers',
                                            marker=dict(size=20,
                                                        color='yellow',
                                                        symbol='circle'),
                                            name=
                                            f'⭐ {planet_data.get("hostname", "Estrella")}',
                                            hovertext=f'Estrella anfitriona'))

                                    # Órbita
                                    fig.add_trace(
                                        go.Scatter3d(x=orbit_x,
                                                     y=orbit_y,
                                                     z=orbit_z,
                                                     mode='lines',
                                                     line=dict(color='cyan',
                                                               width=2,
                                                               dash='dash'),
                                                     name='Órbita',
                                                     hoverinfo='skip'))

                                    # Planeta
                                    planet_size = max(
                                        10,
                                        min(radius_planet * 5,
                                            30))  # Escalar para visualización
                                    fig.add_trace(
                                        go.Scatter3d(
                                            x=[planet_x],
                                            y=[planet_y],
                                            z=[planet_z],
                                            mode='markers',
                                            marker=dict(size=planet_size,
                                                        color='blue',
                                                        symbol='circle'),
                                            name=f'🌍 {selected_planet}',
                                            hovertext=
                                            f'Radio: {radius_planet:.2f} R⊕<br>Periodo: {period:.2f} días'
                                        ))

                                    # Configuración del layout
                                    fig.update_layout(
                                        title=
                                        f"Sistema {planet_data.get('hostname', 'Estelar')}",
                                        scene=dict(
                                            xaxis=dict(title='X (AU)',
                                                       showgrid=True,
                                                       gridcolor='gray'),
                                            yaxis=dict(title='Y (AU)',
                                                       showgrid=True,
                                                       gridcolor='gray'),
                                            zaxis=dict(title='Z (AU)',
                                                       showgrid=True,
                                                       gridcolor='gray'),
                                            bgcolor='#0a0a0a',
                                            camera=dict(eye=dict(
                                                x=1.5, y=1.5, z=1.2))),
                                        paper_bgcolor='#0a0a0a',
                                        plot_bgcolor='#0a0a0a',
                                        font=dict(color='white'),
                                        showlegend=True,
                                        height=600)

                                    st.plotly_chart(fig,
                                                    use_container_width=True)

                                    st.caption(
                                        "💡 Rotación interactiva: arrastra con el mouse. Zoom: scroll o doble click"
                                    )
                        else:
                            st.warning(
                                "⚠️ No se encontraron exoplanetas con los criterios especificados"
                            )

                    except Exception as e:
                        st.error(
                            f"❌ Error consultando NASA Exoplanet Archive: {str(e)}"
                        )
                        st.info(
                            "Verifica tu conexión a internet o intenta con otros parámetros"
                        )

        else:  # Explorar Top Exoplanetas
            st.subheader("🌟 Explorar Exoplanetas Destacados")

            sort_option = st.selectbox(
                "Ordenar por:",
                ["Más recientes", "Más cercanos", "Más grandes"])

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
                        df_top = get_top_exoplanets(
                            n=n_results, sort_by=sort_map[sort_option])

                        if not df_top.empty:
                            st.success(
                                f"✅ Cargados {len(df_top)} exoplanetas destacados"
                            )

                            # Mapa Estelar Interactivo
                            st.markdown("---")
                            st.subheader("🗺️ Mapa Estelar Interactivo")

                            from utils.nasa_exoplanet import create_sky_map
                            sky_map = create_sky_map(
                                df_top,
                                title=f"{len(df_top)} Exoplanetas Destacados")

                            if sky_map:
                                st.plotly_chart(sky_map,
                                                use_container_width=True)
                                st.caption(
                                    "💡 Pasa el mouse sobre cada punto para ver información detallada del exoplaneta"
                                )

                            # Mostrar como cards
                            st.markdown("---")
                            st.subheader("📋 Lista Detallada")
                            for idx, row in df_top.iterrows():
                                with st.expander(
                                        f"🌍 {row.get('pl_name', 'Desconocido')} ({row.get('hostname', 'N/A')})"
                                ):
                                    col1, col2, col3 = st.columns(3)

                                    with col1:
                                        st.metric(
                                            "Periodo",
                                            f"{row.get('pl_orbper', 'N/A'):.2f} días"
                                            if row.get('pl_orbper') else "N/A")
                                        st.metric(
                                            "Radio",
                                            f"{row.get('pl_rade', 'N/A'):.2f} R⊕"
                                            if row.get('pl_rade') else "N/A")

                                    with col2:
                                        st.metric(
                                            "Distancia",
                                            f"{row.get('sy_dist', 'N/A'):.1f} pc"
                                            if row.get('sy_dist') else "N/A")
                                        disc_year = row.get('disc_year', 0)
                                        st.metric(
                                            "Descubrimiento",
                                            int(disc_year) if disc_year
                                            and not pd.isna(disc_year) else
                                            "N/A")

                                    with col3:
                                        st.metric(
                                            "Método",
                                            row.get('discoverymethod', 'N/A'))
                                        if row.get('pl_eqt'):
                                            st.metric(
                                                "Temp.",
                                                f"{row.get('pl_eqt', 0):.0f} K"
                                            )
                        else:
                            st.warning("⚠️ No se pudieron cargar exoplanetas")

                    except Exception as e:
                        st.error(f"❌ Error: {str(e)}")

    # Tab 3: Visualización 3D con Three.js
    with tab3:
        st.header("🚀 Visualización 3D de Exoplanetas")
        st.markdown(
            "Explora el universo de exoplanetas en un entorno 3D interactivo con órbitas animadas"
        )

        st.info(
            "💡 La visualización 3D se carga desde el servidor Node.js. Usa el mouse para rotar, zoom y explorar."
        )

        # Verificar si el servidor Node.js está disponible
        node_server_url = "http://localhost:3000"
        try:
            response = requests.get(f"{node_server_url}/api/exoplanets",
                                    timeout=10)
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

    # Tab Gestión de Datos
    with tab_data:
        st.markdown("""
        <div style="background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); 
padding: 2rem; 
border-radius: 15px; 
margin-bottom: 2rem;
box-shadow: 0 4px 15px rgba(102, 126, 234, 0.3);">
            <h2 style="color: white; margin: 0;">📊 Gestión de Fuentes de Datos</h2>
            <p style="color: #e0e0e0; margin-top: 1rem; font-size: 1.1rem;">
            Explora y descarga datos de exoplanetas desde diferentes fuentes: datasets de Kaggle para prototipado rápido,
            consultas en vivo a NASA Exoplanet Archive, o curvas de luz reales desde MAST usando Lightkurve.
            </p>
        </div>
        """, unsafe_allow_html=True)
        
        # Selector de fuente de datos
        st.subheader("🔍 Seleccionar Fuente de Datos")
        
        data_source = st.selectbox(
            "Elige la fuente de datos:",
            [
                "Kaggle KOI (Datos Tabulares)",
                "Kaggle Time Series (Curvas de Luz)",
                "NASA TAP (Consulta en Vivo)",
                "MAST via Lightkurve (Curvas de Luz Reales)"
            ],
            help="Cada fuente tiene diferentes características y casos de uso"
        )
        
        # Tabla comparativa de fuentes
        st.markdown("### 📋 Comparación de Fuentes de Datos")
        
        comparison_data = {
            "Fuente": [
                "Kaggle KOI CSV",
                "Kaggle Time Series",
                "NASA TAP",
                "MAST (Lightkurve)"
            ],
            "Tipo": [
                "Tabular (Características)",
                "Series Temporales",
                "Tabular (Características)",
                "Series Temporales (Raw)"
            ],
            "Facilidad": ["⭐⭐⭐", "⭐⭐⭐", "⭐⭐", "⭐"],
            "Actualización": ["Estática", "Estática", "En vivo", "En vivo"],
            "Caso de Uso": [
                "Prototipado ML rápido",
                "Intro a CNNs",
                "Investigación actualizada",
                "Deep Learning avanzado"
            ]
        }
        
        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True, hide_index=True)
        
        st.markdown("---")
        
        # Contenido específico por fuente
        if data_source == "Kaggle KOI (Datos Tabulares)":
            st.markdown("### 🎯 Kaggle KOI - Datos Tabulares")
            st.markdown("""
            **Descripción:** Tabla acumulativa de Objetos de Interés de Kepler (KOI) en formato CSV.
            Ideal para modelos de ML clásicos (Random Forest, Gradient Boosting, SVM).
            
            **Características incluidas:**
            - `koi_disposition`: Etiqueta objetivo (CONFIRMED, CANDIDATE, FALSE POSITIVE)
            - `koi_period`: Período orbital (días)
            - `koi_depth`: Profundidad del tránsito (ppm)
            - `koi_prad`: Radio planetario (radios terrestres)
            - `koi_fpflag_*`: Banderas de falsos positivos
            - Y muchas más...
            
            **Fuente:** [Kaggle - Kepler Exoplanet Search Results](https://www.kaggle.com/datasets/nasa/kepler-exoplanet-search-results)
            """)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                if st.button("📥 Descargar Datos KOI desde Kaggle Mirror", type="primary"):
                    with st.spinner("Descargando datos..."):
                        try:
                            import sys
                            sys.path.append('.')
                            from data.download_nasa_data import download_kaggle_mirror
                            
                            df, csv_path = download_kaggle_mirror()
                            
                            if df is not None:
                                st.success(f"✅ Descargados {len(df)} KOIs")
                                st.info(f"📁 Guardado en: {csv_path}")
                                
                                # Mostrar estadísticas
                                st.markdown("#### 📊 Estadísticas del Dataset")
                                
                                col_stat1, col_stat2, col_stat3 = st.columns(3)
                                
                                with col_stat1:
                                    st.metric("Total Objetos", f"{len(df):,}")
                                
                                with col_stat2:
                                    st.metric("Columnas", df.shape[1])
                                
                                with col_stat3:
                                    if 'koi_disposition' in df.columns:
                                        confirmed = (df['koi_disposition'] == 'CONFIRMED').sum()
                                        st.metric("Confirmados", f"{confirmed:,}")
                                
                                # Distribución de clases
                                if 'koi_disposition' in df.columns:
                                    st.markdown("#### 📈 Distribución de Clases")
                                    disposition_counts = df['koi_disposition'].value_counts()
                                    
                                    fig = px.pie(
                                        values=disposition_counts.values,
                                        names=disposition_counts.index,
                                        title="Distribución de Disposiciones",
                                        color_discrete_sequence=['#00C851', '#FFB347', '#FF5252']
                                    )
                                    st.plotly_chart(fig, use_container_width=True)
                                
                                # Mostrar primeras filas
                                st.markdown("#### 🔍 Primeras 10 Filas")
                                display_cols = ['kepoi_name', 'koi_disposition', 'koi_period', 
                                              'koi_depth', 'koi_prad', 'koi_score']
                                available_display_cols = [c for c in display_cols if c in df.columns]
                                st.dataframe(df[available_display_cols].head(10), use_container_width=True)
                        
                        except Exception as e:
                            st.error(f"Error al descargar datos: {str(e)}")
            
            with col2:
                st.info("""
                **💡 Ventajas:**
                - Descarga rápida
                - Sin API keys
                - Características pre-calculadas
                - Ideal para empezar
                """)
        
        elif data_source == "Kaggle Time Series (Curvas de Luz)":
            st.markdown("### 📈 Kaggle Time Series - Curvas de Luz Preprocesadas")
            st.markdown("""
            **Descripción:** Curvas de luz de Kepler preprocesadas y etiquetadas. 
            Cada fila contiene 3,197 valores de flujo (FLUX.1 a FLUX.3197) más una etiqueta (2=exoplaneta, 1=sin exoplaneta).
            
            **Características:**
            - `LABEL`: 2 = exoplaneta confirmado, 1 = sin exoplaneta
            - `FLUX.1` - `FLUX.3197`: Valores de flujo normalizados
            
            **Desafío:** Desequilibrio severo de clases (37 exoplanetas vs 5,050 sin exoplanetas)
            
            **Fuente:** [Kaggle - Kepler Labelled Time Series](https://www.kaggle.com/datasets/keplersmachines/kepler-labelled-time-series-data)
            """)
            
            if st.button("📥 Descargar Series Temporales desde Google Storage", type="primary"):
                with st.spinner("Descargando datos (puede tomar varios minutos)..."):
                    try:
                        import sys
                        sys.path.append('.')
                        from data.download_time_series import download_time_series, analyze_class_imbalance
                        
                        datasets = download_time_series()
                        
                        if datasets:
                            st.success("✅ Datos descargados exitosamente")
                            
                            # Mostrar estadísticas
                            for split, df in datasets.items():
                                st.markdown(f"#### 📊 {split.upper()} SET")
                                
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    st.metric("Muestras", f"{len(df):,}")
                                
                                with col2:
                                    exo_count = (df['LABEL'] == 2).sum()
                                    st.metric("Exoplanetas", exo_count)
                                
                                with col3:
                                    no_exo_count = (df['LABEL'] == 1).sum()
                                    st.metric("Sin Exoplanetas", no_exo_count)
                                
                                # Ratio de desequilibrio
                                if exo_count > 0:
                                    ratio = no_exo_count / exo_count
                                    st.warning(f"⚠️ Ratio de desequilibrio: 1:{ratio:.1f}")
                                    
                                    st.info("""
                                    **💡 Técnicas recomendadas para balancear:**
                                    - SMOTE (sobremuestreo sintético)
                                    - Submuestreo aleatorio
                                    - Pesos de clase en función de pérdida
                                    """)
                    
                    except Exception as e:
                        st.error(f"Error al descargar datos: {str(e)}")
        
        elif data_source == "NASA TAP (Consulta en Vivo)":
            st.markdown("### 🔴 NASA TAP - Consultas en Vivo al Exoplanet Archive")
            st.markdown("""
            **Descripción:** Protocolo de Acceso a Tablas (TAP) para consultas ADQL al NASA Exoplanet Archive.
            Obtén datos actualizados directamente desde la fuente autoritativa.
            
            **Método:** TAP es el estándar moderno recomendado (la antigua API nph-nstedAPI fue descontinuada en nov. 2023)
            
            **Lenguaje:** ADQL (similar a SQL) para consultas flexibles
            """)
            
            # Tipos de consulta
            query_type = st.radio(
                "Tipo de consulta:",
                ["Consulta Simple", "Consulta Personalizada"],
                horizontal=True
            )
            
            if query_type == "Consulta Simple":
                st.markdown("#### Filtros de Búsqueda")
                
                col1, col2 = st.columns(2)
                
                with col1:
                    disposition_filter = st.selectbox(
                        "Disposición:",
                        ["Todas", "CONFIRMED", "CANDIDATE", "FALSE POSITIVE"]
                    )
                    
                    period_range = st.slider(
                        "Rango de Período Orbital (días):",
                        0.0, 1000.0, (0.0, 1000.0)
                    )
                
                with col2:
                    radius_range = st.slider(
                        "Rango de Radio Planetario (R⊕):",
                        0.0, 30.0, (0.0, 30.0)
                    )
                
                if st.button("🔍 Ejecutar Consulta TAP", type="primary"):
                    with st.spinner("Consultando NASA Exoplanet Archive..."):
                        try:
                            import sys
                            sys.path.append('.')
                            from utils.nasa_tap_client import NASATAPClient
                            
                            client = NASATAPClient()
                            
                            # Construir filtros
                            disp = None if disposition_filter == "Todas" else disposition_filter
                            min_period = period_range[0] if period_range[0] > 0 else None
                            max_period = period_range[1] if period_range[1] < 1000 else None
                            min_radius = radius_range[0] if radius_range[0] > 0 else None
                            max_radius = radius_range[1] if radius_range[1] < 30 else None
                            
                            df = client.query_kois(
                                disposition=disp,
                                min_period=min_period,
                                max_period=max_period,
                                min_radius=min_radius,
                                max_radius=max_radius
                            )
                            
                            if df is not None and len(df) > 0:
                                st.success(f"✅ Recuperados {len(df)} objetos")
                                
                                # Métricas
                                col1, col2, col3 = st.columns(3)
                                
                                with col1:
                                    st.metric("Total Resultados", f"{len(df):,}")
                                
                                with col2:
                                    avg_period = df['koi_period'].median()
                                    st.metric("Período Mediano", f"{avg_period:.2f} días")
                                
                                with col3:
                                    avg_radius = df['koi_prad'].median()
                                    st.metric("Radio Mediano", f"{avg_radius:.2f} R⊕")
                                
                                # Tabla de resultados
                                st.markdown("#### 📋 Resultados")
                                display_cols = ['kepoi_name', 'koi_disposition', 'koi_period', 
                                              'koi_prad', 'koi_score']
                                available_cols = [c for c in display_cols if c in df.columns]
                                st.dataframe(df[available_cols].head(50), use_container_width=True)
                                
                                # Opción de descarga
                                csv = df.to_csv(index=False)
                                st.download_button(
                                    "💾 Descargar Resultados (CSV)",
                                    data=csv,
                                    file_name="nasa_tap_results.csv",
                                    mime="text/csv"
                                )
                            else:
                                st.warning("No se encontraron resultados con esos filtros")
                        
                        except Exception as e:
                            st.error(f"Error en consulta TAP: {str(e)}")
            
            else:  # Consulta Personalizada
                st.markdown("#### ✍️ Editor de Consultas ADQL")
                
                example_queries = {
                    "Todos los KOIs": "SELECT * FROM cumulative WHERE koi_disposition IS NOT NULL",
                    "Júpiteres Calientes": "SELECT * FROM cumulative WHERE koi_disposition = 'CONFIRMED' AND koi_period < 10 AND koi_prad > 8",
                    "Zona Habitable": "SELECT * FROM cumulative WHERE koi_teq BETWEEN 200 AND 350",
                    "Alta Confianza": "SELECT * FROM cumulative WHERE koi_score > 0.9"
                }
                
                selected_example = st.selectbox("Ejemplos:", list(example_queries.keys()))
                
                custom_query = st.text_area(
                    "Consulta ADQL:",
                    value=example_queries[selected_example],
                    height=150,
                    help="Usa sintaxis similar a SQL. Tabla principal: 'cumulative'"
                )
                
                if st.button("▶️ Ejecutar Consulta", type="primary"):
                    with st.spinner("Ejecutando consulta..."):
                        try:
                            import sys
                            sys.path.append('.')
                            from utils.nasa_tap_client import NASATAPClient
                            
                            client = NASATAPClient()
                            df = client.custom_query(custom_query)
                            
                            if df is not None:
                                st.success(f"✅ Recuperados {len(df)} registros")
                                st.dataframe(df.head(100), use_container_width=True)
                                
                                # Descarga
                                csv = df.to_csv(index=False)
                                st.download_button(
                                    "💾 Descargar Resultados",
                                    data=csv,
                                    file_name="custom_query_results.csv",
                                    mime="text/csv"
                                )
                        except Exception as e:
                            st.error(f"Error: {str(e)}")
        
        else:  # MAST via Lightkurve
            st.markdown("### 🌟 MAST via Lightkurve - Curvas de Luz Reales de Kepler/TESS")
            st.markdown("""
            **Descripción:** Descarga curvas de luz directamente desde el archivo MAST usando la biblioteca Lightkurve.
            Accede a datos brutos de misiones Kepler, K2 y TESS.
            
            **Capacidades:**
            - Búsqueda y descarga de objetivos específicos
            - Procesamiento completo: stitch → flatten → remove_outliers
            - Detección automática de tránsitos con BLS
            - Phase-folding y binning para CNN
            
            **Biblioteca:** [Lightkurve](https://docs.lightkurve.org/) - Herramienta estándar NASA
            """)
            
            col1, col2 = st.columns([2, 1])
            
            with col1:
                target_input = st.text_input(
                    "Nombre del Objetivo:",
                    placeholder="Ej: Kepler-10b, K00072.01, KIC 6922244",
                    help="Nombre del objetivo, KOI ID, o KIC número"
                )
                
                mission_select = st.selectbox(
                    "Misión:",
                    ["Kepler", "K2", "TESS"]
                )
            
            with col2:
                st.info("""
                **Ejemplos:**
                - Kepler-10b
                - K00072.01
                - KIC 6922244
                - TOI 1234
                """)
            
            if st.button("🔭 Descargar y Procesar Curva de Luz", type="primary", disabled=not target_input):
                with st.spinner(f"Descargando datos de {target_input} desde MAST..."):
                    try:
                        import sys
                        sys.path.append('.')
                        from utils.lightkurve_preprocess import complete_pipeline_from_target
                        
                        results = complete_pipeline_from_target(
                            target_name=target_input,
                            mission=mission_select,
                            apply_bls=True,
                            n_bins_cnn=201
                        )
                        
                        if results['time'] is not None:
                            st.success(f"✅ Datos procesados para {target_input}")
                            
                            # Métricas
                            col1, col2, col3 = st.columns(3)
                            
                            with col1:
                                st.metric("Puntos de Datos", f"{len(results['time']):,}")
                            
                            with col2:
                                if results['bls_results'] and results['bls_results']['period']:
                                    st.metric("Período BLS", f"{results['bls_results']['period']:.3f} días")
                                else:
                                    st.metric("Período BLS", "No detectado")
                            
                            with col3:
                                if results['bls_results'] and results['bls_results']['snr']:
                                    st.metric("SNR BLS", f"{results['bls_results']['snr']:.2f}")
                                else:
                                    st.metric("SNR BLS", "N/A")
                            
                            # Gráfico de curva de luz
                            st.markdown("#### 📈 Curva de Luz Procesada")
                            fig = create_lightcurve_plot(
                                results['time'],
                                results['flux'],
                                title=f"Curva de Luz - {target_input}"
                            )
                            st.plotly_chart(fig, use_container_width=True)
                            
                            # Si se detectó período, mostrar curva plegada
                            if results['bls_results'] and results['bls_results']['period']:
                                st.markdown("#### 🔄 Curva de Luz Plegada por Fase")
                                phase_fig = create_phase_folded_plot(
                                    results['time'],
                                    results['flux'],
                                    results['bls_results']['period']
                                )
                                if phase_fig:
                                    st.plotly_chart(phase_fig, use_container_width=True)
                                
                                # Datos listos para CNN
                                if results['flux_cnn'] is not None:
                                    st.success(f"✅ Vector de {len(results['flux_cnn'])} puntos listo para CNN")
                                    
                                    st.info("""
                                    **💡 Datos preparados para Deep Learning:**
                                    - Phase-folding aplicado
                                    - Binned a 201 puntos (tamaño fijo)
                                    - Normalizado (0-1)
                                    - Listo para input CNN
                                    """)
                        else:
                            st.error(f"No se encontraron datos para {target_input}")
                    
                    except Exception as e:
                        st.error(f"Error: {str(e)}")
                        import traceback
                        st.code(traceback.format_exc())

    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        🌌 <strong>ExoHunter</strong> • Desarrollado para NASA Space Apps Challenge 2025<br>
        Detección inteligente de exoplanetas usando Deep Learning y análisis de curvas de luz<br>
        <em>Explorando mundos más allá de nuestro sistema solar</em> ✨
    </div>
    """,
                unsafe_allow_html=True)


if __name__ == "__main__":
    main()
