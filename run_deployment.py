#!/usr/bin/env python3
"""
Script de deployment para ExoHunter
Inicia tanto el backend API como el frontend Streamlit
"""
import subprocess
import time
import sys
import requests
import os

def check_api_health(max_attempts=30):
    """Verifica que la API esté funcionando con timeout extendido"""
    print("🔍 Verificando estado de la API...")
    for i in range(max_attempts):
        try:
            response = requests.get('http://localhost:8000/health', timeout=5)
            if response.status_code == 200:
                health_data = response.json()
                print(f"✅ API lista y funcionando: {health_data}")
                return True
            else:
                print(f"⚠️ API respondió con status {response.status_code}")
        except requests.exceptions.ConnectionError as e:
            if i < 5:
                print(f"⏳ Esperando API... intento {i+1}/{max_attempts} (conectando...)")
            elif i % 5 == 0:
                print(f"⏳ Aún esperando API... intento {i+1}/{max_attempts}")
        except requests.exceptions.Timeout:
            print(f"⏳ Timeout esperando API... intento {i+1}/{max_attempts}")
        except Exception as e:
            print(f"⚠️ Error verificando API: {type(e).__name__}: {str(e)}")
        time.sleep(2)
    print("❌ API no respondió después de", max_attempts * 2, "segundos")
    return False

def main():
    print("🚀 Iniciando ExoHunter en modo deployment...")
    print("📋 Configuración:")
    print("   - API Backend: puerto 8000")
    print("   - Frontend: puerto 5000")
    print("   - Timeout de health check: 60 segundos\n")
    
    # Iniciar backend API en segundo plano
    print("📡 Iniciando backend API en puerto 8000...")
    api_process = subprocess.Popen(
        ['uvicorn', 'api.main:app', '--host', '0.0.0.0', '--port', '8000', '--log-level', 'info'],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        universal_newlines=True,
        bufsize=1
    )
    
    # Esperar inicial más largo para que la API cargue modelos
    print("⏳ Esperando a que la API cargue modelos (10 segundos)...")
    time.sleep(10)
    
    # Verificar health con timeout extendido
    if not check_api_health(max_attempts=30):
        print("\n❌ Error: La API no respondió a tiempo")
        print("📋 Mostrando logs de la API:")
        try:
            # Intentar leer logs de la API
            if api_process.poll() is None:
                api_process.terminate()
            stdout, _ = api_process.communicate(timeout=5)
            if stdout:
                print(stdout)
        except:
            pass
        sys.exit(1)
    
    print("\n✅ API verificada y lista para recibir tráfico")
    print("🌐 Iniciando frontend Streamlit en puerto 5000...\n")
    
    # Iniciar frontend Streamlit
    try:
        subprocess.run([
            'streamlit', 'run', 'webapp/app.py',
            '--server.port', '5000',
            '--server.address', '0.0.0.0',
            '--server.headless', 'true'
        ])
    except KeyboardInterrupt:
        print("\n🛑 Deteniendo servicios...")
    finally:
        if api_process.poll() is None:
            api_process.terminate()
            api_process.wait()
        print("✅ Servicios detenidos")

if __name__ == '__main__':
    main()
