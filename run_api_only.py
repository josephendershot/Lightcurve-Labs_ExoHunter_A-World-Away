#!/usr/bin/env python3
"""
Simplified deployment script for ExoHunter - API only
Starts only the FastAPI backend on port 8000 for Autoscale compatibility
"""
import subprocess
import sys

def main():
    print("🚀 Iniciando ExoHunter API Backend...")
    print("📋 Configuración:")
    print("   - API Backend: puerto 8000")
    print("   - Documentación: http://localhost:8000/docs")
    print("   - Health check: http://localhost:8000/health\n")
    
    try:
        # Iniciar API directamente (no en segundo plano)
        # Esto permite que Autoscale detecte el puerto 8000 inmediatamente
        subprocess.run([
            'uvicorn', 
            'api.main:app', 
            '--host', '0.0.0.0', 
            '--port', '8000',
            '--log-level', 'info'
        ])
    except KeyboardInterrupt:
        print("\n🛑 Deteniendo API...")
    finally:
        print("✅ Servicio detenido")

if __name__ == '__main__':
    main()
