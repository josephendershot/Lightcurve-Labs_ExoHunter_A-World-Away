#!/bin/bash
# Script de inicio para deployment de ExoHunter

echo "🚀 Iniciando ExoHunter..."

# Iniciar API backend en segundo plano
echo "📡 Iniciando backend API en puerto 8000..."
cd api
uvicorn main:app --host 0.0.0.0 --port 8000 &
API_PID=$!
cd ..

# Esperar a que la API esté lista
echo "⏳ Esperando a que la API esté lista..."
sleep 8

# Verificar que la API está respondiendo
echo "🔍 Verificando estado de la API..."
for i in {1..10}; do
    if curl -s http://localhost:8000/health > /dev/null 2>&1; then
        echo "✅ API lista y funcionando"
        break
    fi
    echo "⏳ Esperando API... intento $i/10"
    sleep 2
done

# Iniciar frontend Streamlit
echo "🌐 Iniciando frontend Streamlit en puerto 5000..."
streamlit run webapp/app.py --server.port 5000 --server.address 0.0.0.0

# Si Streamlit termina, matar el proceso del backend
kill $API_PID 2>/dev/null
