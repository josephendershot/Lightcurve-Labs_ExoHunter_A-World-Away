#!/usr/bin/env python3
"""
Improved deployment script for ExoHunter
Prioritizes API startup on port 8000 for Autoscale health checks,
then optionally starts Streamlit frontend
"""
import subprocess
import time
import sys
import requests
import os
import signal

api_process = None
streamlit_process = None

def signal_handler(signum, frame):
    """Handle shutdown signals gracefully"""
    print("\n🛑 Recibida señal de terminación...")
    cleanup()
    sys.exit(0)

def cleanup():
    """Terminate all running processes"""
    global api_process, streamlit_process
    if api_process and api_process.poll() is None:
        print("🛑 Deteniendo API...")
        api_process.terminate()
        api_process.wait()
    if streamlit_process and streamlit_process.poll() is None:
        print("🛑 Deteniendo Streamlit...")
        streamlit_process.terminate()
        streamlit_process.wait()

def check_api_health(max_attempts=15, initial_wait=False):
    """Verifica que la API esté funcionando"""
    if initial_wait:
        print("⏳ Esperando arranque inicial de la API (5 segundos)...")
        time.sleep(5)
    
    print("🔍 Verificando estado de la API...")
    for i in range(max_attempts):
        try:
            response = requests.get('http://localhost:8000/health', timeout=5)
            if response.status_code == 200:
                health_data = response.json()
                print(f"✅ API lista: {health_data.get('service', 'ExoHunter API')}")
                return True
            else:
                print(f"⚠️ API respondió con status {response.status_code}")
        except requests.exceptions.ConnectionError:
            if i < 3 or i % 5 == 0:
                print(f"⏳ Conectando a API... intento {i+1}/{max_attempts}")
        except requests.exceptions.Timeout:
            print(f"⏳ Timeout en API... intento {i+1}/{max_attempts}")
        except Exception as e:
            print(f"⚠️ Error: {type(e).__name__}")
        time.sleep(2)
    return False

def start_api():
    """Inicia el backend API"""
    global api_process
    print("📡 Iniciando backend API en puerto 8000...")
    
    api_process = subprocess.Popen(
        ['uvicorn', 'api.main:app', '--host', '0.0.0.0', '--port', '8000', '--log-level', 'info'],
        stdout=sys.stdout if os.getenv('DEBUG') else subprocess.PIPE,
        stderr=sys.stderr if os.getenv('DEBUG') else subprocess.STDOUT,
    )
    return api_process

def start_streamlit():
    """Inicia el frontend Streamlit"""
    global streamlit_process
    print("🌐 Iniciando frontend Streamlit en puerto 5000...")
    
    streamlit_process = subprocess.Popen(
        ['streamlit', 'run', 'webapp/app.py',
         '--server.port', '5000',
         '--server.address', '0.0.0.0',
         '--server.headless', 'true'],
        stdout=sys.stdout if os.getenv('DEBUG') else subprocess.PIPE,
        stderr=sys.stderr if os.getenv('DEBUG') else subprocess.STDOUT,
    )
    return streamlit_process

def main():
    # Configurar manejadores de señales
    signal.signal(signal.SIGTERM, signal_handler)
    signal.signal(signal.SIGINT, signal_handler)
    
    print("🚀 Iniciando ExoHunter - Deployment Mejorado")
    print("=" * 60)
    print("📋 Configuración:")
    print("   - API Backend: puerto 8000 (prioritario para Autoscale)")
    print("   - Frontend: puerto 5000 (opcional)")
    print("   - Health check: máximo 30 segundos")
    print("=" * 60)
    print()
    
    # Iniciar API en segundo plano
    start_api()
    
    # Verificar que la API esté funcionando (crucial para Autoscale)
    if not check_api_health(max_attempts=15, initial_wait=True):
        print("\n❌ ERROR: La API no respondió a tiempo")
        print("📋 La API debe estar lista en puerto 8000 para pasar el health check de Autoscale")
        cleanup()
        sys.exit(1)
    
    print("\n✅ API verificada y lista para recibir tráfico en puerto 8000")
    print("=" * 60)
    
    # Determinar si iniciar Streamlit
    skip_streamlit = os.getenv('SKIP_STREAMLIT', '').lower() in ('true', '1', 'yes')
    
    if skip_streamlit:
        print("📋 Modo API-only (SKIP_STREAMLIT=true)")
        print("🔗 Documentación API: http://localhost:8000/docs")
        print("\n⏳ API ejecutándose. Presiona Ctrl+C para detener.")
        try:
            # Mantener el proceso principal vivo
            if api_process:
                api_process.wait()
        except KeyboardInterrupt:
            pass
    else:
        print("🌐 Iniciando Streamlit frontend...")
        start_streamlit()
        print("\n✅ Ambos servicios iniciados:")
        print("   📡 API: http://localhost:8000")
        print("   🌐 Web: http://localhost:5000")
        print("\n⏳ Servicios ejecutándose. Presiona Ctrl+C para detener.")
        
        try:
            # Esperar a que Streamlit termine (proceso principal)
            if streamlit_process:
                streamlit_process.wait()
        except KeyboardInterrupt:
            pass
    
    print("\n🛑 Deteniendo servicios...")
    cleanup()
    print("✅ Servicios detenidos correctamente")

if __name__ == '__main__':
    main()
