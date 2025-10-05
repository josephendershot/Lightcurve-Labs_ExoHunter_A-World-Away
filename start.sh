#!/bin/bash
# Script de inicio para deployment de ExoHunter

# Iniciar API backend en segundo plano
cd api && uvicorn main:app --host 0.0.0.0 --port 8000 &

# Esperar a que la API esté lista
sleep 5

# Iniciar frontend Streamlit
cd ..
streamlit run webapp/app.py --server.port 5000 --server.address 0.0.0.0
