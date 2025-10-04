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
        binned_flux = stats.binned_statistic(phase, flux, statistic='median', bins=phase_bins)[0]
        bin_centers = (phase_bins[:-1] + phase_bins[1:]) / 2
        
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
    Simula un viaje al exoplaneta detectado con animación.
    """
    journey_container = st.container()
    
    with journey_container:
        st.markdown('<div class="journey-animation">🚀 Iniciando viaje interestelar...</div>', unsafe_allow_html=True)
        
        # Simular progreso del viaje
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        journey_steps = [
            "Preparando nave espacial...",
            "Despegando de la Tierra...",
            "Activando propulsión interestelar...",
            "Navegando através del espacio...",
            "Detectando el sistema exoplanetario...",
            "Aproximándose al exoplaneta...",
            "¡Llegada exitosa! 🌍"
        ]
        
        for i, step in enumerate(journey_steps):
            status_text.text(step)
            progress_bar.progress((i + 1) / len(journey_steps))
            time.sleep(0.8)  # Pausa para efecto dramático
        
        # Mostrar información del exoplaneta
        st.balloons()
        
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.markdown(f"""
            <div class="exoplanet-card">
                <h2>🌌 ¡Exoplaneta Detectado!</h2>
                <h3>Candidato ExoHunter-{int(time.time() % 10000)}</h3>
                <p><strong>Periodo Orbital:</strong> {planet_data.get('period', 'Desconocido')} días</p>
                <p><strong>Profundidad de Tránsito:</strong> {planet_data.get('depth', 0):.1%}</p>
                <p><strong>Señal-Ruido:</strong> {planet_data.get('snr', 0):.1f}</p>
                <p><strong>Confianza de Detección:</strong> {planet_data.get('confidence', 0):.1%}</p>
                <br>
                <p>Este candidato exoplanetario muestra características consistentes con un mundo en tránsito frente a su estrella anfitriona. Las observaciones sugieren un objeto planetario con las propiedades físicas indicadas arriba.</p>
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
        
        # Enlaces útiles
        st.markdown("### 📚 Enlaces Útiles")
        st.markdown("- [¿Cómo interpretar?](#interpretacion)")
        st.markdown("- [Datos de ejemplo](data/synthetic_demo/)")
        st.markdown("- [Documentación](README.md)")
    
    # Contenido principal
    time_data = None
    flux_data = None
    data_description = ""
    
    # Procesamiento según modo de entrada seleccionado
    if input_mode == "📁 Subir archivo CSV":
        st.header("📁 Subir Curva de Luz")
        st.markdown("Sube un archivo CSV con columnas **'time'** y **'flux'**")
        
        uploaded_file = st.file_uploader(
            "Seleccionar archivo",
            type=['csv'],
            help="El archivo debe tener columnas 'time' (días) y 'flux' (normalizado)"
        )
        
        if uploaded_file is not None:
            try:
                df = pd.read_csv(uploaded_file)
                
                # Validar columnas
                if 'time' not in df.columns or 'flux' not in df.columns:
                    st.error("❌ El archivo debe contener columnas 'time' y 'flux'")
                else:
                    time_data = df['time'].dropna().values
                    flux_data = df['flux'].dropna().values
                    data_description = f"Archivo subido: {uploaded_file.name}"
                    st.success(f"✅ Archivo cargado: {len(time_data)} puntos de datos")
                    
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
                    
                    # Mostrar resultado principal
                    if prediction['prediction_label'] == 'planet':
                        st.markdown(f"""
                        <div class="transit-detected">
                            🌍 ¡EXOPLANETA DETECTADO!
                            <br>Confianza: {prediction['confidence']:.1%}
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="no-transit">
                            🌌 No se detectaron tránsitos
                            <br>Confianza: {(1-prediction['confidence']):.1%}
                        </div>
                        """, unsafe_allow_html=True)
                    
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
                    
                    # Botón de "Ir al Exoplaneta" si se detectó tránsito
                    if prediction['prediction_label'] == 'planet':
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
