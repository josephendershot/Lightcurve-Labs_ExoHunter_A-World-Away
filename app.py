"""
Punto de entrada simplificado para deployment
Redirige al archivo principal en webapp/app.py
"""
import sys
import os

# Agregar webapp al path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'webapp'))

# Importar y ejecutar la app principal
if __name__ == '__main__':
    import subprocess
    # Iniciar backend en segundo plano
    subprocess.Popen(['uvicorn', 'api.main:app', '--host', '0.0.0.0', '--port', '8000'])
    # Iniciar frontend
    subprocess.run(['streamlit', 'run', 'webapp/app.py', '--server.port', '5000', '--server.address', '0.0.0.0'])
