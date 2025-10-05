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

def check_api_health(max_attempts=15):
    """Verifica que la API esté funcionando"""
    print("🔍 Verificando estado de la API...")
    for i in range(max_attempts):
        try:
            response = requests.get('http://localhost:8000/health', timeout=2)
            if response.status_code == 200:
                print("✅ API lista y funcionando")
                return True
        except:
            pass
        print(f"⏳ Esperando API... intento {i+1}/{max_attempts}")
        time.sleep(2)
    return False

def main():
    print("🚀 Iniciando ExoHunter en modo deployment...")
    
    # Iniciar backend API en segundo plano
    print("📡 Iniciando backend API en puerto 8000...")
    api_process = subprocess.Popen(
        ['uvicorn', 'api.main:app', '--host', '0.0.0.0', '--port', '8000'],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE
    )
    
    # Esperar a que la API esté lista
    time.sleep(5)
    
    if not check_api_health():
        print("❌ Error: La API no respondió a tiempo")
        api_process.terminate()
        sys.exit(1)
    
    # Iniciar frontend Streamlit
    print("🌐 Iniciando frontend Streamlit en puerto 5000...")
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
        api_process.terminate()
        api_process.wait()
        print("✅ Servicios detenidos")

if __name__ == '__main__':
    main()
