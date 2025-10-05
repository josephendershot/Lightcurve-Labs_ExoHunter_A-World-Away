#!/usr/bin/env python3
"""
Launcher que inicia el backend y luego ejecuta la app principal
"""
import subprocess
import time
import sys
import os

# Iniciar backend en segundo plano
print("📡 Iniciando backend API...")
api_process = subprocess.Popen(
    ['uvicorn', 'api.main:app', '--host', '0.0.0.0', '--port', '8000'],
    stdout=subprocess.PIPE, stderr=subprocess.PIPE
)

# Esperar 5 segundos
time.sleep(5)

# Ahora importar y ejecutar la app principal
import app
