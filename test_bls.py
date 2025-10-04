"""
Script de prueba para entender el BLS de Lightkurve
"""
import numpy as np
import lightkurve as lk
import astropy.units as u

# Cargar una curva de luz real
import pandas as pd

df = pd.read_csv('data/kepler_lightcurves/K00752.01_confirmed.csv')
time = df['time'].values[:1000]  # Solo primeros 1000 puntos para rapidez
flux = df['flux'].values[:1000]

print(f"Datos cargados: {len(time)} puntos")

# Crear LightCurve
lc = lk.LightCurve(time=time, flux=flux)
lc = lc.remove_nans().normalize()

print("LightCurve creado y normalizado")

# Crear periodogram BLS
try:
    periodogram = lc.to_periodogram(
        method='bls',
        period=np.linspace(0.5, 10.0, 1000),
        duration=np.linspace(0.05, 0.3, 10) * u.day
    )
    print("Periodogram BLS creado exitosamente")
    
    # Inspeccionar el periodogram
    print(f"\nTipo de periodogram: {type(periodogram)}")
    print(f"Tipo de periodogram.power: {type(periodogram.power)}")
    print(f"Tipo de periodogram.period: {type(periodogram.period)}")
    
    # Encontrar el máximo
    best_idx = np.argmax(periodogram.power)
    print(f"\nÍndice del mejor periodo: {best_idx}")
    
    # Intentar extraer valores
    print("\nIntentando extraer valores:")
    try:
        period_value = periodogram.period[best_idx]
        print(f"  periodogram.period[{best_idx}] = {period_value} (tipo: {type(period_value)})")
        print(f"  Tiene .value? {hasattr(period_value, 'value')}")
        if hasattr(period_value, 'value'):
            print(f"  .value = {period_value.value} (tipo: {type(period_value.value)})")
            print(f"  .value es escalar? {np.isscalar(period_value.value)}")
    except Exception as e:
        print(f"  Error al acceder a period: {e}")
    
    try:
        power_value = periodogram.power[best_idx]
        print(f"\n  periodogram.power[{best_idx}] = {power_value} (tipo: {type(power_value)})")
        print(f"  Tiene .value? {hasattr(power_value, 'value')}")
        if hasattr(power_value, 'value'):
            print(f"  .value = {power_value.value} (tipo: {type(power_value.value)})")
    except Exception as e:
        print(f"  Error al acceder a power: {e}")
        
except Exception as e:
    print(f"Error creando periodogram: {e}")
    import traceback
    traceback.print_exc()
