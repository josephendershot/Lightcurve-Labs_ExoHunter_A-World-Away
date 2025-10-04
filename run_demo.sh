#!/bin/bash

# ExoHunter - Script de Demo Rápida
# =================================
# 
# Este script configura y ejecuta una demostración completa de ExoHunter
# incluyendo generación de datos, entrenamiento de modelos y lanzamiento
# de la aplicación web.
#
# Uso: ./run_demo.sh [--quick] [--skip-training] [--port PORT]

set -e  # Salir si hay errores

# Colores para output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
PURPLE='\033[0;35m'
CYAN='\033[0;36m'
NC='\033[0m' # No Color

# Configuración por defecto
QUICK_MODE=false
SKIP_TRAINING=false
API_PORT=8000
WEB_PORT=5000
PYTHON_CMD="python3"

# Función para imprimir mensajes con colores
print_message() {
    local color=$1
    local message=$2
    echo -e "${color}${message}${NC}"
}

# Función para mostrar el banner
show_banner() {
    print_message $CYAN "
╔══════════════════════════════════════════════════════════════╗
║                                                              ║
║    🌌 ExoHunter - Demo Rápida                               ║
║    Detección de Exoplanetas con IA                          ║
║    NASA Space Apps Challenge 2025                           ║
║                                                              ║
╚══════════════════════════════════════════════════════════════╝
"
}

# Función para mostrar ayuda
show_help() {
    echo "Uso: $0 [opciones]"
    echo ""
    echo "Opciones:"
    echo "  --quick          Modo rápido (menos datos, pocas épocas)"
    echo "  --skip-training  Saltar entrenamiento de modelos"
    echo "  --api-port PORT  Puerto para la API (default: 8000)"
    echo "  --web-port PORT  Puerto para la web (default: 5000)"
    echo "  --help          Mostrar esta ayuda"
    echo ""
    echo "Ejemplos:"
    echo "  $0                    # Demo completa"
    echo "  $0 --quick           # Demo rápida"
    echo "  $0 --skip-training   # Solo lanzar aplicación"
}

# Parsear argumentos
while [[ $# -gt 0 ]]; do
    case $1 in
        --quick)
            QUICK_MODE=true
            shift
            ;;
        --skip-training)
            SKIP_TRAINING=true
            shift
            ;;
        --api-port)
            API_PORT="$2"
            shift 2
            ;;
        --web-port)
            WEB_PORT="$2"
            shift 2
            ;;
        --help)
            show_help
            exit 0
            ;;
        *)
            print_message $RED "Argumento desconocido: $1"
            show_help
            exit 1
            ;;
    esac
done

# Mostrar banner
show_banner

# Verificar que Python está disponible
if ! command -v $PYTHON_CMD &> /dev/null; then
    if command -v python &> /dev/null; then
        PYTHON_CMD="python"
    else
        print_message $RED "❌ Python no está instalado o no está en el PATH"
        exit 1
    fi
fi

print_message $GREEN "✅ Usando Python: $($PYTHON_CMD --version)"

# Función para verificar si un puerto está en uso
check_port() {
    local port=$1
    if lsof -Pi :$port -sTCP:LISTEN -t >/dev/null 2>&1; then
        return 0  # Puerto en uso
    else
        return 1  # Puerto libre
    fi
}

# Función para matar procesos en puertos específicos
kill_port_process() {
    local port=$1
    if check_port $port; then
        print_message $YELLOW "⚠️  Puerto $port en uso. Terminando procesos..."
        pkill -f ":$port" 2>/dev/null || true
        sleep 2
    fi
}

# Crear entorno virtual si no existe
if [ ! -d "venv" ]; then
    print_message $BLUE "🔧 Creando entorno virtual..."
    $PYTHON_CMD -m venv venv
fi

# Activar entorno virtual
print_message $BLUE "🔧 Activando entorno virtual..."
source venv/bin/activate

# Verificar e instalar dependencias
if [ ! -f "requirements.txt" ]; then
    print_message $RED "❌ Archivo requirements.txt no encontrado"
    exit 1
fi

print_message $BLUE "📦 Instalando dependencias..."
pip install -r requirements.txt

# Crear directorios necesarios
print_message $BLUE "📁 Creando estructura de directorios..."
mkdir -p data/synthetic_demo
mkdir -p model/plots
mkdir -p logs

# Función para generar datos sintéticos
generate_data() {
    print_message $BLUE "🧪 Generando datos sintéticos..."
    
    local n_samples=1000
    local demo_samples=50
    
    if [ "$QUICK_MODE" = true ]; then
        n_samples=200
        demo_samples=20
        print_message $YELLOW "⚡ Modo rápido: generando $n_samples muestras"
    fi
    
    if [ ! -f "data/synthetic_train.csv" ] || [ "$QUICK_MODE" = true ]; then
        $PYTHON_CMD data/generate_synthetic.py \
            --n_samples $n_samples \
            --demo_samples $demo_samples \
            --length 500 \
            --noise_level 0.002
        
        if [ $? -eq 0 ]; then
            print_message $GREEN "✅ Datos generados correctamente"
        else
            print_message $RED "❌ Error generando datos"
            exit 1
        fi
    else
        print_message $YELLOW "⚠️  Datos ya existen, saltando generación"
    fi
}

# Función para entrenar modelos
train_models() {
    print_message $BLUE "🤖 Entrenando modelos de IA..."
    
    local quick_flag=""
    if [ "$QUICK_MODE" = true ]; then
        quick_flag="--quick"
        print_message $YELLOW "⚡ Modo rápido de entrenamiento"
    fi
    
    $PYTHON_CMD model/train_model.py $quick_flag
    
    if [ $? -eq 0 ]; then
        print_message $GREEN "✅ Modelos entrenados correctamente"
        
        # Mostrar resumen de métricas si existe
        if [ -f "model/metrics.json" ]; then
            print_message $CYAN "📊 Métricas de entrenamiento:"
            $PYTHON_CMD -c "
import json
with open('model/metrics.json', 'r') as f:
    metrics = json.load(f)
    print(f'  RandomForest AUC: {metrics[\"randomforest\"][\"auc\"]:.4f}')
    print(f'  CNN AUC: {metrics[\"cnn\"][\"auc\"]:.4f}')
"
        fi
    else
        print_message $RED "❌ Error entrenando modelos"
        exit 1
    fi
}

# Función para iniciar la API
start_api() {
    print_message $BLUE "🚀 Iniciando API backend..."
    
    # Matar procesos previos en el puerto
    kill_port_process $API_PORT
    
    # Verificar que los modelos existen
    if [ ! -f "model/exohunter_model.h5" ] && [ ! -f "model/baseline.pkl" ]; then
        print_message $RED "❌ No se encontraron modelos entrenados"
        print_message $YELLOW "💡 Ejecuta el entrenamiento primero o usa --skip-training"
        exit 1
    fi
    
    # Iniciar API en background
    nohup $PYTHON_CMD -m uvicorn api.main:app --host 0.0.0.0 --port $API_PORT --reload > logs/api.log 2>&1 &
    API_PID=$!
    
    # Esperar a que la API esté lista
    print_message $YELLOW "⏳ Esperando que la API esté lista..."
    for i in {1..30}; do
        if curl -s "http://localhost:$API_PORT/health" > /dev/null 2>&1; then
            print_message $GREEN "✅ API lista en puerto $API_PORT"
            break
        fi
        sleep 1
    done
    
    if ! curl -s "http://localhost:$API_PORT/health" > /dev/null 2>&1; then
        print_message $RED "❌ API no responde. Revisa logs/api.log"
        exit 1
    fi
}

# Función para iniciar la aplicación web
start_webapp() {
    print_message $BLUE "🌐 Iniciando aplicación web..."
    
    # Matar procesos previos en el puerto
    kill_port_process $WEB_PORT
    
    # Verificar que la API está corriendo
    if ! curl -s "http://localhost:$API_PORT/health" > /dev/null 2>&1; then
        print_message $RED "❌ API no está disponible"
        exit 1
    fi
    
    # Cambiar al directorio webapp
    cd webapp
    
    # Iniciar Streamlit
    nohup streamlit run app.py --server.port $WEB_PORT --server.address 0.0.0.0 > ../logs/webapp.log 2>&1 &
    WEBAPP_PID=$!
    
    cd ..
    
    # Esperar a que la webapp esté lista
    print_message $YELLOW "⏳ Esperando que la webapp esté lista..."
    for i in {1..20}; do
        if curl -s "http://localhost:$WEB_PORT" > /dev/null 2>&1; then
            print_message $GREEN "✅ Webapp lista en puerto $WEB_PORT"
            break
        fi
        sleep 2
    done
}

# Función para mostrar URLs y información final
show_final_info() {
    print_message $GREEN "
🎉 ¡ExoHunter Demo Iniciado Exitosamente!

📡 Servicios disponibles:
   API Backend:     http://localhost:$API_PORT
   Documentación:   http://localhost:$API_PORT/docs
   Aplicación Web:  http://localhost:$WEB_PORT

📁 Archivos importantes:
   Logs API:        logs/api.log
   Logs Webapp:     logs/webapp.log
   Modelos:         model/
   Datos:           data/

🔧 PIDs de procesos:
   API: $API_PID
   Webapp: $WEBAPP_PID

Para detener los servicios:
   kill $API_PID $WEBAPP_PID

o usa Ctrl+C en esta terminal
"

    print_message $CYAN "
🚀 Cómo usar ExoHunter:
1. Abre http://localhost:$WEB_PORT en tu navegador
2. Sube un archivo CSV con columnas 'time' y 'flux'
3. O selecciona un dataset de demostración
4. Haz clic en 'Analizar Curva' para detectar exoplanetas
5. Si se detecta un tránsito, usa 'Ir al Exoplaneta' para la experiencia inmersiva

📊 Datos de prueba disponibles:
   - data/synthetic_demo/*.csv (curvas individuales)
   - data/synthetic_train.csv (dataset completo)
"
}

# Función para manejo de señales (Ctrl+C)
cleanup() {
    print_message $YELLOW "\n🛑 Deteniendo servicios..."
    
    if [ ! -z "$API_PID" ]; then
        kill $API_PID 2>/dev/null || true
    fi
    
    if [ ! -z "$WEBAPP_PID" ]; then
        kill $WEBAPP_PID 2>/dev/null || true
    fi
    
    # Matar cualquier proceso restante en los puertos
    kill_port_process $API_PORT
    kill_port_process $WEB_PORT
    
    print_message $GREEN "✅ Servicios detenidos. ¡Hasta luego!"
    exit 0
}

# Configurar manejo de señales
trap cleanup SIGINT SIGTERM

# Ejecución principal
main() {
    print_message $PURPLE "🚀 Iniciando configuración de ExoHunter..."
    
    # 1. Generar datos sintéticos
    generate_data
    
    # 2. Entrenar modelos (si no se salta)
    if [ "$SKIP_TRAINING" = false ]; then
        train_models
    else
        print_message $YELLOW "⏩ Saltando entrenamiento de modelos"
        
        # Verificar que existan modelos
        if [ ! -f "model/exohunter_model.h5" ] && [ ! -f "model/baseline.pkl" ]; then
            print_message $RED "❌ No hay modelos existentes y se saltó el entrenamiento"
            print_message $YELLOW "💡 Ejecuta sin --skip-training primero"
            exit 1
        fi
    fi
    
    # 3. Iniciar servicios
    start_api
    start_webapp
    
    # 4. Mostrar información final
    show_final_info
    
    # 5. Mantener script corriendo
    print_message $BLUE "⏳ Demo ejecutándose... Presiona Ctrl+C para detener"
    
    # Monitorear procesos
    while true; do
        sleep 10
        
        # Verificar que los procesos siguen corriendo
        if ! kill -0 $API_PID 2>/dev/null; then
            print_message $RED "❌ Proceso API terminó inesperadamente"
            cleanup
        fi
        
        if ! kill -0 $WEBAPP_PID 2>/dev/null; then
            print_message $RED "❌ Proceso Webapp terminó inesperadamente"
            cleanup
        fi
    done
}

# Verificar que el script tiene permisos de ejecución
if [ ! -x "$0" ]; then
    print_message $YELLOW "⚠️  Dando permisos de ejecución al script..."
    chmod +x "$0"
fi

# Ejecutar función principal
main
