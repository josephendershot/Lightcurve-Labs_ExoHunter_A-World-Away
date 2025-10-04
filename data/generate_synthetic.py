#!/usr/bin/env python3
"""
Script para generar curvas de luz sintéticas con y sin tránsitos de exoplanetas.

Parámetros configurables:
- n_samples: número total de curvas a generar
- length: longitud de cada curva (puntos de datos)
- noise_level: nivel de ruido gaussiano (sigma como fracción del flujo)
- min_depth: profundidad mínima del tránsito (fracción del flujo)
- max_depth: profundidad máxima del tránsito (fracción del flujo)
- periods: lista de periodos posibles para los tránsitos (días)

El script genera variaciones realistas incluyendo:
- Ruido gaussiano
- Gaps aleatorios en los datos
- Outliers ocasionales
- Tendencias instrumentales simuladas
"""

import numpy as np
import pandas as pd
import argparse
import os
from pathlib import Path
import random

def generate_transit_signal(time, period, depth, duration, epoch):
    """
    Genera una señal de tránsito simple usando una función de caja suavizada.
    
    Args:
        time: array de tiempos
        period: periodo orbital en días
        depth: profundidad del tránsito (0-1)
        duration: duración del tránsito en días
        epoch: tiempo del primer tránsito
    
    Returns:
        signal: array con la señal de tránsito
    """
    # Calcular fase orbital
    phase = ((time - epoch) % period) / period
    phase[phase > 0.5] -= 1.0
    
    # Crear señal de tránsito (caja suavizada)
    half_duration = duration / (2 * period)
    signal = np.ones_like(time)
    
    # Aplicar tránsito donde la fase está dentro de la duración
    in_transit = np.abs(phase) < half_duration
    signal[in_transit] = 1.0 - depth
    
    # Suavizar los bordes del tránsito
    edge_width = half_duration * 0.1
    edges = (np.abs(phase) >= half_duration - edge_width) & (np.abs(phase) <= half_duration + edge_width)
    if np.any(edges):
        edge_factor = 0.5 * (1 + np.cos(np.pi * (np.abs(phase[edges]) - half_duration + edge_width) / edge_width))
        signal[edges] = 1.0 - depth * edge_factor
    
    return signal

def add_instrumental_trend(time, flux):
    """
    Añade una tendencia instrumental simulada (deriva térmica, etc.)
    """
    # Tendencia polinomial de bajo orden
    coeffs = np.random.normal(0, 0.001, 3)
    time_norm = (time - time.mean()) / time.std()
    trend = coeffs[0] + coeffs[1] * time_norm + coeffs[2] * time_norm**2
    return flux * (1 + trend)

def add_gaps_and_outliers(time, flux, gap_prob=0.05, outlier_prob=0.01):
    """
    Añade gaps aleatorios y outliers a los datos para simular condiciones reales.
    """
    # Añadir gaps
    gap_mask = np.random.random(len(time)) > gap_prob
    
    # Añadir outliers
    outlier_mask = np.random.random(len(time)) < outlier_prob
    flux_copy = flux.copy()
    flux_copy[outlier_mask] *= np.random.normal(1.0, 0.1, np.sum(outlier_mask))
    
    return time[gap_mask], flux_copy[gap_mask]

def generate_single_curve(length, has_transit=True, noise_level=0.001, 
                         min_depth=0.005, max_depth=0.02, periods=[2.0, 3.5, 5.2, 8.1]):
    """
    Genera una única curva de luz sintética.
    
    Args:
        length: número de puntos de datos
        has_transit: si incluir tránsito o no
        noise_level: nivel de ruido gaussiano
        min_depth: profundidad mínima del tránsito
        max_depth: profundidad máxima del tránsito
        periods: lista de periodos posibles
    
    Returns:
        time, flux, label: arrays de tiempo, flujo y etiqueta
    """
    # Generar vector de tiempo (simulando observaciones cada 30 minutos durante varios días)
    total_days = length * 0.0208  # ~30 minutos por punto
    time = np.linspace(0, total_days, length)
    
    # Inicializar flujo base normalizado a 1.0
    flux = np.ones(length)
    
    # Añadir tránsito si corresponde
    if has_transit:
        period = np.random.choice(periods)
        depth = np.random.uniform(min_depth, max_depth)
        duration = np.random.uniform(0.05, 0.15)  # 1-4 horas típicamente
        epoch = np.random.uniform(0, period)
        
        transit_signal = generate_transit_signal(time, period, depth, duration, epoch)
        flux *= transit_signal
    
    # Añadir tendencia instrumental
    flux = add_instrumental_trend(time, flux)
    
    # Añadir ruido gaussiano
    noise = np.random.normal(0, noise_level, length)
    flux += noise
    
    # Añadir gaps y outliers ocasionales
    time, flux = add_gaps_and_outliers(time, flux)
    
    return time, flux, int(has_transit)

def generate_dataset(n_samples=1000, length=1000, noise_level=0.001,
                    min_depth=0.005, max_depth=0.02, 
                    periods=[2.0, 3.5, 5.2, 8.1, 12.3, 18.7]):
    """
    Genera un dataset completo de curvas de luz sintéticas.
    """
    data_list = []
    
    # Generar mitad con tránsitos, mitad sin tránsitos
    n_transits = n_samples // 2
    n_no_transits = n_samples - n_transits
    
    print(f"Generando {n_transits} curvas con tránsito...")
    for i in range(n_transits):
        if i % 100 == 0:
            print(f"  Progreso: {i}/{n_transits}")
        
        time, flux, label = generate_single_curve(
            length=length, has_transit=True, noise_level=noise_level,
            min_depth=min_depth, max_depth=max_depth, periods=periods
        )
        
        # Crear DataFrame para esta curva
        curve_data = pd.DataFrame({
            'curve_id': i,
            'time': time,
            'flux': flux,
            'label': label
        })
        data_list.append(curve_data)
    
    print(f"Generando {n_no_transits} curvas sin tránsito...")
    for i in range(n_no_transits):
        if i % 100 == 0:
            print(f"  Progreso: {i}/{n_no_transits}")
        
        time, flux, label = generate_single_curve(
            length=length, has_transit=False, noise_level=noise_level,
            min_depth=min_depth, max_depth=max_depth, periods=periods
        )
        
        # Crear DataFrame para esta curva
        curve_data = pd.DataFrame({
            'curve_id': i + n_transits,
            'time': time,
            'flux': flux,
            'label': label
        })
        data_list.append(curve_data)
    
    # Combinar todo en un DataFrame
    full_dataset = pd.concat(data_list, ignore_index=True)
    return full_dataset

def main():
    parser = argparse.ArgumentParser(description='Generador de curvas de luz sintéticas')
    parser.add_argument('--n_samples', type=int, default=1000, 
                       help='Número total de curvas a generar')
    parser.add_argument('--length', type=int, default=1000,
                       help='Longitud de cada curva (puntos de datos)')
    parser.add_argument('--noise_level', type=float, default=0.001,
                       help='Nivel de ruido gaussiano')
    parser.add_argument('--min_depth', type=float, default=0.005,
                       help='Profundidad mínima del tránsito')
    parser.add_argument('--max_depth', type=float, default=0.02,
                       help='Profundidad máxima del tránsito')
    parser.add_argument('--output_dir', type=str, default='./data',
                       help='Directorio de salida')
    parser.add_argument('--demo_samples', type=int, default=50,
                       help='Número de muestras para dataset demo')
    
    args = parser.parse_args()
    
    # Crear directorios
    Path(args.output_dir).mkdir(exist_ok=True)
    Path(f"{args.output_dir}/synthetic_demo").mkdir(exist_ok=True)
    
    # Periodos típicos de exoplanetas (en días)
    periods = [2.0, 3.5, 5.2, 8.1, 12.3, 18.7, 25.4, 35.8]
    
    print("=== ExoHunter - Generador de Datos Sintéticos ===")
    print(f"Configuración:")
    print(f"  Muestras: {args.n_samples}")
    print(f"  Longitud: {args.length}")
    print(f"  Ruido: {args.noise_level}")
    print(f"  Profundidad tránsito: {args.min_depth} - {args.max_depth}")
    print()
    
    # Generar dataset principal
    print("Generando dataset principal...")
    dataset = generate_dataset(
        n_samples=args.n_samples,
        length=args.length,
        noise_level=args.noise_level,
        min_depth=args.min_depth,
        max_depth=args.max_depth,
        periods=periods
    )
    
    # Guardar dataset principal
    output_path = f"{args.output_dir}/synthetic_train.csv"
    dataset.to_csv(output_path, index=False)
    print(f"Dataset principal guardado en: {output_path}")
    
    # Generar algunos ejemplos individuales para demo
    print(f"\nGenerando {args.demo_samples} ejemplos individuales para demo...")
    for i in range(args.demo_samples):
        has_transit = i < args.demo_samples // 2
        time, flux, label = generate_single_curve(
            length=args.length,
            has_transit=has_transit,
            noise_level=args.noise_level,
            min_depth=args.min_depth,
            max_depth=args.max_depth,
            periods=periods
        )
        
        demo_df = pd.DataFrame({
            'time': time,
            'flux': flux
        })
        
        prefix = "transit" if has_transit else "no_transit"
        demo_path = f"{args.output_dir}/synthetic_demo/{prefix}_{i:03d}.csv"
        demo_df.to_csv(demo_path, index=False)
    
    print(f"Ejemplos demo guardados en: {args.output_dir}/synthetic_demo/")
    print("\n=== Generación completada ===")
    print(f"Dataset principal: {len(dataset)} filas")
    print(f"Ejemplos demo: {args.demo_samples} archivos")

if __name__ == "__main__":
    main()
