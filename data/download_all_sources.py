#!/usr/bin/env python3
"""
Script integrador para descargar TODAS las fuentes de datos de exoplanetas

Fuentes integradas:
1. Kepler KOIs (NASA TAP)
2. TESS TOIs (NASA TAP)
3. K2 Planets & Candidates (NASA TAP)

Referencias adicionales documentadas:
- https://academic.oup.com/mnras/article/513/4/5505/6472249 (Artículo MNRAS)
- https://www.mdpi.com/2079-9292/13/19/3950 (Artículo MDPI Electronics)
- Canadian Space Agency datasets (NEOSSat, JWST)
"""

import subprocess
import sys
from pathlib import Path


def run_script(script_name: str, description: str):
    """Ejecuta un script de descarga"""
    print("\n" + "="*70)
    print(f"📥 {description}")
    print("="*70)
    
    script_path = Path(__file__).parent / script_name
    
    if not script_path.exists():
        print(f"❌ Script no encontrado: {script_path}")
        return False
    
    try:
        result = subprocess.run(
            [sys.executable, str(script_path)],
            capture_output=True,
            text=True,
            timeout=300
        )
        
        if result.returncode == 0:
            print(result.stdout)
            print(f"✅ {description} completado")
            return True
        else:
            print(f"❌ Error ejecutando {script_name}:")
            print(result.stderr)
            return False
            
    except subprocess.TimeoutExpired:
        print(f"⏱️ Timeout ejecutando {script_name}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def main():
    print("="*70)
    print("🌌 DESCARGA COMPLETA DE DATOS DE EXOPLANETAS")
    print("="*70)
    print("\nFuentes de datos NASA:")
    print("  1. Kepler KOIs - Objetos de Interés de Kepler")
    print("  2. TESS TOIs - Objetos de Interés de TESS")
    print("  3. K2 Planets & Candidates - Misión K2 extendida")
    print("\n" + "="*70)
    
    # Contadores
    success_count = 0
    total_count = 3
    
    # 1. Descargar datos de Kepler
    if run_script("download_nasa_data.py", "Kepler KOIs"):
        success_count += 1
    
    # 2. Descargar datos de TESS
    if run_script("download_toi_data.py", "TESS TOIs"):
        success_count += 1
    
    # 3. Descargar datos de K2
    if run_script("download_k2_data.py", "K2 Planets & Candidates"):
        success_count += 1
    
    # Resumen final
    print("\n" + "="*70)
    print("📊 RESUMEN DE DESCARGA")
    print("="*70)
    print(f"\n✅ Completados: {success_count}/{total_count}")
    
    if success_count == total_count:
        print("\n🎉 ¡TODAS LAS FUENTES DESCARGADAS EXITOSAMENTE!")
    else:
        print(f"\n⚠️ Algunas descargas fallaron: {total_count - success_count}")
    
    # Mostrar estructura de archivos
    print("\n📂 Estructura de datos:")
    print("\ndata/")
    print("├── nasa_kepler/")
    print("│   ├── kepler_kois_labeled.csv (9,564 KOIs)")
    print("│   ├── kepler_kois_processed.csv")
    print("│   └── kepler_kois_compact.csv")
    print("├── tess_toi/")
    print("│   ├── toi_all.csv (7,703 TOIs)")
    print("│   ├── toi_confirmed.csv (684 confirmados)")
    print("│   └── toi_candidates.csv (4,679 candidatos)")
    print("└── k2_data/")
    print("    ├── k2_all.csv (4,004 objetos)")
    print("    ├── k2_confirmed.csv (2,322 confirmados)")
    print("    └── k2_candidates.csv (1,682 candidatos)")
    
    print("\n" + "="*70)
    print("📚 REFERENCIAS ADICIONALES")
    print("="*70)
    print("\n📖 Artículos académicos:")
    print("  - MNRAS: https://academic.oup.com/mnras/article/513/4/5505/6472249")
    print("    'Deep learning for exoplanet detection'")
    print("\n  - MDPI Electronics: https://www.mdpi.com/2079-9292/13/19/3950")
    print("    'Machine Learning in Exoplanet Research'")
    
    print("\n🇨🇦 Canadian Space Agency:")
    print("  - NEOSSat: https://www.asc-csa.gc.ca/eng/satellites/neossat/")
    print("    (Near-Earth Object Surveillance Satellite)")
    print("\n  - JWST: https://www.asc-csa.gc.ca/eng/satellites/jwst/about.asp")
    print("    (James Webb Space Telescope - Canadian contribution)")
    print("\n  - Dataset: https://donnees-data.asc-csa.gc.ca/en/dataset/")
    print("             9ae3e718-8b6d-40b7-8aa4-858f00e84b30")
    
    print("\n" + "="*70)
    
    return success_count == total_count


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
