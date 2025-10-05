/**
 * ExoHunter - Animaciones de Mapa Estelar
 * ========================================
 * 
 * Archivo JavaScript para crear animaciones de "viaje" al exoplaneta
 * detectado. Se puede integrar con Streamlit usando components.html().
 * 
 * Características:
 * - Animación de zoom y pan hacia coordenadas del exoplaneta
 * - Efectos visuales de viaje interestelar
 * - Marcadores interactivos de sistemas planetarios
 * - Compatibilidad con Plotly.js para gráficos astronómicos
 */

// Configuración global
const ExoHunterMap = {
    // Configuración de la animación
    animation: {
        duration: 3000,  // 3 segundos
        easing: 'ease-in-out',
        frames: 60
    },
    
    // Base de datos simulada de exoplanetas
    exoplanets: [
        {
            id: 'kepler-442b',
            name: 'Kepler-442b',
            ra: 294.24,      // Ascensión recta
            dec: 41.91,      // Declinación
            distance: 1206,   // Años luz
            period: 112.3,    // Días
            radius: 1.34,     // Radios terrestres
            type: 'Super-Earth',
            habitable: true
        },
        {
            id: 'trappist-1e',
            name: 'TRAPPIST-1e',
            ra: 346.62,
            dec: -5.04,
            distance: 40.7,
            period: 6.1,
            radius: 0.92,
            type: 'Earth-size',
            habitable: true
        },
        {
            id: 'proxima-b',
            name: 'Proxima Centauri b',
            ra: 217.43,
            dec: -62.68,
            distance: 4.24,
            period: 11.2,
            radius: 1.17,
            type: 'Earth-size',
            habitable: true
        }
    ],
    
    // Estado actual
    currentTarget: null,
    isAnimating: false
};

/**
 * Inicializa el mapa estelar usando Plotly
 * @param {string} containerId - ID del contenedor HTML
 */
function initializeStarMap(containerId = 'star-map') {
    const container = document.getElementById(containerId);
    if (!container) {
        console.error('Container no encontrado:', containerId);
        return;
    }
    
    // Datos para el mapa estelar (constelaciones principales)
    const starData = generateStarField(1000);
    const exoplanetData = prepareExoplanetData();
    
    // Configuración del gráfico Plotly
    const data = [
        {
            x: starData.x,
            y: starData.y,
            mode: 'markers',
            type: 'scatter',
            name: 'Estrellas',
            marker: {
                size: starData.size,
                color: starData.color,
                opacity: 0.8,
                symbol: 'star'
            },
            hovertemplate: '<b>Estrella</b><br>' +
                          'RA: %{x:.2f}°<br>' +
                          'Dec: %{y:.2f}°<br>' +
                          '<extra></extra>'
        },
        {
            x: exoplanetData.x,
            y: exoplanetData.y,
            mode: 'markers+text',
            type: 'scatter',
            name: 'Exoplanetas',
            marker: {
                size: 15,
                color: '#FF6B6B',
                symbol: 'circle',
                line: {
                    color: '#FFD700',
                    width: 2
                }
            },
            text: exoplanetData.names,
            textposition: 'top center',
            textfont: {
                color: '#FFD700',
                size: 10
            },
            hovertemplate: '<b>%{text}</b><br>' +
                          'Distancia: %{customdata.distance} años luz<br>' +
                          'Periodo: %{customdata.period} días<br>' +
                          'Tipo: %{customdata.type}<br>' +
                          '<extra></extra>',
            customdata: exoplanetData.info
        }
    ];
    
    const layout = {
        title: {
            text: '🌌 Mapa Estelar Interactivo',
            font: { size: 18, color: 'white' }
        },
        xaxis: {
            title: 'Ascensión Recta (°)',
            gridcolor: 'rgba(255,255,255,0.1)',
            zerolinecolor: 'rgba(255,255,255,0.1)',
            color: 'white'
        },
        yaxis: {
            title: 'Declinación (°)',
            gridcolor: 'rgba(255,255,255,0.1)',
            zerolinecolor: 'rgba(255,255,255,0.1)',
            color: 'white'
        },
        plot_bgcolor: 'rgba(0,0,0,0.9)',
        paper_bgcolor: 'rgba(0,0,0,0)',
        font: { color: 'white' },
        showlegend: true,
        hovermode: 'closest'
    };
    
    const config = {
        responsive: true,
        displayModeBar: true,
        modeBarButtonsToRemove: ['lasso2d', 'select2d'],
        displaylogo: false
    };
    
    Plotly.newPlot(containerId, data, layout, config);
    
    // Añadir event listener para clicks en exoplanetas
    container.on('plotly_click', function(data) {
        if (data.points[0].curveNumber === 1) {  // Exoplaneta clickeado
            const planetIndex = data.points[0].pointIndex;
            const planet = ExoHunterMap.exoplanets[planetIndex];
            flyToPlanet(containerId, planet);
        }
    });
}

/**
 * Genera un campo estelar aleatorio para el fondo
 * @param {number} numStars - Número de estrellas a generar
 * @returns {Object} Datos de las estrellas
 */
function generateStarField(numStars = 1000) {
    const stars = {
        x: [],
        y: [],
        size: [],
        color: []
    };
    
    // Colores estelares típicos
    const starColors = ['#FFFFFF', '#FFF8DC', '#FFE4B5', '#FFA500', '#FF6347', '#4169E1'];
    
    for (let i = 0; i < numStars; i++) {
        // Distribución uniforme en coordenadas celestiales
        stars.x.push(Math.random() * 360);  // RA: 0-360°
        stars.y.push((Math.random() - 0.5) * 180);  // Dec: -90° a +90°
        
        // Tamaño basado en magnitud aparente (distribución exponencial)
        const magnitude = -Math.log(Math.random()) * 2 + 6;
        stars.size.push(Math.max(1, 10 - magnitude));
        
        // Color estelar aleatorio
        stars.color.push(starColors[Math.floor(Math.random() * starColors.length)]);
    }
    
    return stars;
}

/**
 * Prepara datos de exoplanetas para visualización
 * @returns {Object} Datos formateados para Plotly
 */
function prepareExoplanetData() {
    const data = {
        x: [],
        y: [],
        names: [],
        info: []
    };
    
    ExoHunterMap.exoplanets.forEach(planet => {
        data.x.push(planet.ra);
        data.y.push(planet.dec);
        data.names.push(planet.name);
        data.info.push({
            distance: planet.distance,
            period: planet.period,
            type: planet.type,
            radius: planet.radius,
            habitable: planet.habitable
        });
    });
    
    return data;
}

/**
 * Anima el "viaje" hacia un exoplaneta específico
 * @param {string} containerId - ID del contenedor del mapa
 * @param {Object} planet - Datos del exoplaneta objetivo
 */
function flyToPlanet(containerId, planet) {
    if (ExoHunterMap.isAnimating) {
        console.log('Animación en progreso...');
        return;
    }
    
    ExoHunterMap.isAnimating = true;
    ExoHunterMap.currentTarget = planet;
    
    console.log(`🚀 Iniciando viaje a ${planet.name}...`);
    
    // Actualizar layout con animación suave hacia el planeta
    const newLayout = {
        'xaxis.range': [planet.ra - 5, planet.ra + 5],
        'yaxis.range': [planet.dec - 5, planet.dec + 5],
        title: `🎯 Viajando a ${planet.name}`
    };
    
    // Animación de zoom
    Plotly.animate(containerId, {
        layout: newLayout
    }, {
        transition: {
            duration: ExoHunterMap.animation.duration,
            easing: 'cubic-in-out'
        },
        frame: {
            duration: ExoHunterMap.animation.duration,
            redraw: true
        }
    });
    
    // Efectos adicionales durante el viaje
    setTimeout(() => {
        showPlanetDetails(planet);
        ExoHunterMap.isAnimating = false;
    }, ExoHunterMap.animation.duration);
    
    // Efecto de partículas (opcional)
    if (typeof createWarpEffect === 'function') {
        createWarpEffect(containerId);
    }
}

/**
 * Muestra detalles del exoplaneta en un modal o panel
 * @param {Object} planet - Datos del exoplaneta
 */
function showPlanetDetails(planet) {
    // Crear ventana modal con información del planeta
    const modal = document.createElement('div');
    modal.className = 'exoplanet-modal';
    modal.innerHTML = `
        <div class="modal-content">
            <div class="modal-header">
                <h2>🌍 ${planet.name}</h2>
                <span class="close">&times;</span>
            </div>
            <div class="modal-body">
                <div class="planet-info">
                    <p><strong>🛸 Distancia:</strong> ${planet.distance} años luz</p>
                    <p><strong>🔄 Periodo Orbital:</strong> ${planet.period} días</p>
                    <p><strong>📏 Radio:</strong> ${planet.radius} radios terrestres</p>
                    <p><strong>🏷️ Tipo:</strong> ${planet.type}</p>
                    <p><strong>🌱 Zona Habitable:</strong> ${planet.habitable ? 'Sí' : 'No'}</p>
                </div>
                <div class="coordinates">
                    <h4>📍 Coordenadas Celestiales</h4>
                    <p>RA: ${planet.ra}°</p>
                    <p>Dec: ${planet.dec}°</p>
                </div>
                <div class="travel-info">
                    <h4>🚀 Información de Viaje</h4>
                    <p>Con tecnología actual: ${(planet.distance * 1000000).toLocaleString()} años</p>
                    <p>A velocidad de la luz: ${planet.distance} años</p>
                    <p>Con propulsión teórica (10% c): ${(planet.distance * 10).toFixed(1)} años</p>
                </div>
            </div>
            <div class="modal-footer">
                <button onclick="closeModal()" class="btn-secondary">Cerrar</button>
                <button onclick="exploreMore('${planet.id}')" class="btn-primary">Explorar Más</button>
            </div>
        </div>
    `;
    
    document.body.appendChild(modal);
    
    // Mostrar modal con animación
    setTimeout(() => modal.classList.add('show'), 10);
    
    // Event listener para cerrar
    modal.querySelector('.close').onclick = closeModal;
    modal.onclick = function(e) {
        if (e.target === modal) closeModal();
    };
}

/**
 * Cierra el modal de detalles del planeta
 */
function closeModal() {
    const modal = document.querySelector('.exoplanet-modal');
    if (modal) {
        modal.classList.add('closing');
        setTimeout(() => modal.remove(), 300);
    }
}

/**
 * Función para explorar más sobre un exoplaneta
 * @param {string} planetId - ID del exoplaneta
 */
function exploreMore(planetId) {
    console.log(`Explorando más sobre: ${planetId}`);
    // Aquí se podría abrir enlaces a bases de datos astronómicas
    // o mostrar información adicional
    closeModal();
}

/**
 * Efecto visual de "warp" durante el viaje
 * @param {string} containerId - ID del contenedor
 */
function createWarpEffect(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    
    // Crear overlay para efecto de partículas
    const overlay = document.createElement('div');
    overlay.className = 'warp-effect';
    overlay.style.cssText = `
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        pointer-events: none;
        background: radial-gradient(circle, transparent 20%, rgba(255,255,255,0.1) 100%);
        animation: warp-animation 3s ease-in-out;
        z-index: 1000;
    `;
    
    container.style.position = 'relative';
    container.appendChild(overlay);
    
    // Remover overlay después de la animación
    setTimeout(() => {
        if (overlay.parentNode) {
            overlay.parentNode.removeChild(overlay);
        }
    }, 3000);
}

/**
 * Mapea parámetros de detección a un exoplaneta candidato
 * @param {Object} detectionParams - Parámetros detectados por la IA
 * @returns {Object} Exoplaneta candidato generado
 */
function mapToCandidate(detectionParams) {
    const {
        period = 3.5,
        depth = 0.01,
        snr = 10,
        confidence = 0.8
    } = detectionParams;
    
    // Generar coordenadas aleatorias pero consistentes
    const seed = period * 1000 + depth * 10000;
    const ra = ((seed * 137.5) % 360);  // Número áureo para distribución uniforme
    const dec = ((seed * 83.7) % 180) - 90;
    
    // Estimar propiedades del planeta basado en parámetros
    const radius = Math.sqrt(depth) * 11;  // Radio estimado en radios terrestres
    const distance = Math.random() * 1000 + 50;  // Distancia simulada
    
    // Generar nombre único
    const candidateId = `ExoHunter-${Math.floor(seed % 10000)}`;
    
    return {
        id: candidateId,
        name: candidateId,
        ra: ra,
        dec: dec,
        distance: distance,
        period: period,
        radius: radius,
        depth: depth,
        snr: snr,
        confidence: confidence,
        type: radius < 1.5 ? 'Earth-size' : radius < 4 ? 'Super-Earth' : 'Mini-Neptune',
        habitable: (radius < 2 && period > 200 && period < 500)
    };
}

/**
 * Función principal para integrar con Streamlit
 * @param {Object} params - Parámetros de configuración
 */
function initializeExoHunterMap(params = {}) {
    const {
        containerId = 'exohunter-map',
        detectionData = null,
        showControls = true
    } = params;
    
    console.log('🌌 Inicializando ExoHunter Map...');
    
    // Inicializar mapa base
    initializeStarMap(containerId);
    
    // Si hay datos de detección, agregar candidato y viajar a él
    if (detectionData && detectionData.prediction_label === 'planet') {
        const candidate = mapToCandidate({
            period: detectionData.suggested_period_days,
            depth: detectionData.metrics.depth,
            snr: detectionData.metrics.snr,
            confidence: detectionData.confidence
        });
        
        // Agregar candidato a la base de datos
        ExoHunterMap.exoplanets.push(candidate);
        
        // Viajar automáticamente al candidato después de un delay
        setTimeout(() => {
            flyToPlanet(containerId, candidate);
        }, 2000);
    }
    
    console.log('✅ ExoHunter Map inicializado');
}

// CSS para los modales y efectos (inyectar en el documento)
const styles = `
    .exoplanet-modal {
        display: block;
        position: fixed;
        z-index: 10000;
        left: 0;
        top: 0;
        width: 100%;
        height: 100%;
        background-color: rgba(0,0,0,0.8);
        opacity: 0;
        transition: opacity 0.3s ease;
    }
    
    .exoplanet-modal.show {
        opacity: 1;
    }
    
    .exoplanet-modal.closing {
        opacity: 0;
    }
    
    .modal-content {
        background: linear-gradient(135deg, #1a1a2e, #16213e);
        margin: 5% auto;
        padding: 0;
        border-radius: 15px;
        width: 80%;
        max-width: 600px;
        color: white;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        animation: modalSlideIn 0.3s ease;
    }
    
    @keyframes modalSlideIn {
        from { transform: translateY(-50px); opacity: 0; }
        to { transform: translateY(0); opacity: 1; }
    }
    
    .modal-header {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        padding: 20px;
        border-radius: 15px 15px 0 0;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    
    .modal-header h2 {
        margin: 0;
        color: white;
    }
    
    .close {
        color: white;
        float: right;
        font-size: 28px;
        font-weight: bold;
        cursor: pointer;
    }
    
    .close:hover {
        opacity: 0.7;
    }
    
    .modal-body {
        padding: 20px;
    }
    
    .planet-info, .coordinates, .travel-info {
        margin-bottom: 20px;
        padding: 15px;
        background: rgba(255,255,255,0.05);
        border-radius: 8px;
        border-left: 4px solid #FF6B6B;
    }
    
    .modal-footer {
        padding: 20px;
        text-align: right;
        border-top: 1px solid rgba(255,255,255,0.1);
    }
    
    .btn-primary, .btn-secondary {
        padding: 10px 20px;
        border: none;
        border-radius: 5px;
        cursor: pointer;
        margin-left: 10px;
        font-weight: bold;
    }
    
    .btn-primary {
        background: linear-gradient(45deg, #FF6B6B, #4ECDC4);
        color: white;
    }
    
    .btn-secondary {
        background: rgba(255,255,255,0.1);
        color: white;
    }
    
    .btn-primary:hover, .btn-secondary:hover {
        opacity: 0.8;
    }
    
    @keyframes warp-animation {
        0% { 
            opacity: 0; 
            transform: scale(1); 
        }
        50% { 
            opacity: 1; 
            transform: scale(1.05); 
        }
        100% { 
            opacity: 0; 
            transform: scale(1); 
        }
    }
`;

// Inyectar CSS si no existe
if (!document.getElementById('exohunter-styles')) {
    const styleSheet = document.createElement('style');
    styleSheet.id = 'exohunter-styles';
    styleSheet.textContent = styles;
    document.head.appendChild(styleSheet);
}

// Exportar funciones para uso con Streamlit
if (typeof window !== 'undefined') {
    window.ExoHunterMap = ExoHunterMap;
    window.initializeExoHunterMap = initializeExoHunterMap;
    window.flyToPlanet = flyToPlanet;
    window.mapToCandidate = mapToCandidate;
}

// Para uso con módulos ES6
export {
    ExoHunterMap,
    initializeExoHunterMap,
    flyToPlanet,
    mapToCandidate,
    initializeStarMap
};
