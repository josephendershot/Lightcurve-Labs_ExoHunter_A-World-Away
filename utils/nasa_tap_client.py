"""
Cliente TAP (Table Access Protocol) para NASA Exoplanet Archive
Permite consultas ADQL en vivo para obtener datos actualizados

TAP es el estándar moderno recomendado por NASA (la antigua API nph-nstedAPI
fue descontinuada en noviembre de 2023).

Ejemplos de uso:
    # Obtener todos los KOIs confirmados
    client = NASATAPClient()
    df = client.query_kois(disposition='CONFIRMED')
    
    # Consulta personalizada
    df = client.custom_query("SELECT * FROM cumulative WHERE koi_period < 10")
"""

import requests
import pandas as pd
import io
from typing import Optional, Dict, List
from urllib.parse import urlencode

class NASATAPClient:
    """Cliente para consultas TAP al NASA Exoplanet Archive"""
    
    TAP_URL = "https://exoplanetarchive.ipac.caltech.edu/TAP/sync"
    
    # Características documentadas como más importantes
    ESSENTIAL_FEATURES = [
        'kepoi_name', 'kepid',
        'koi_disposition', 'koi_pdisposition', 'koi_score',
        'koi_period', 'koi_duration', 'koi_depth', 'koi_prad',
        'koi_teq', 'koi_insol', 'koi_model_snr',
        'koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec'
    ]
    
    def __init__(self, timeout: int = 60):
        """
        Inicializa cliente TAP
        
        Args:
            timeout: Timeout en segundos para las peticiones HTTP
        """
        self.timeout = timeout
    
    def custom_query(self, 
                     adql_query: str, 
                     output_format: str = 'csv') -> Optional[pd.DataFrame]:
        """
        Ejecuta una consulta ADQL personalizada
        
        Args:
            adql_query: Consulta en lenguaje ADQL (similar a SQL)
            output_format: Formato de salida ('csv', 'json', 'votable')
        
        Returns:
            DataFrame con los resultados o None si falla
        
        Ejemplo:
            >>> client = NASATAPClient()
            >>> query = "SELECT * FROM cumulative WHERE koi_period < 1"
            >>> df = client.custom_query(query)
        """
        params = {
            'query': adql_query,
            'format': output_format
        }
        
        full_url = f"{self.TAP_URL}?{urlencode(params)}"
        
        try:
            print(f"🔍 Ejecutando consulta TAP...")
            response = requests.get(self.TAP_URL, params=params, timeout=self.timeout)
            response.raise_for_status()
            
            if output_format == 'csv':
                df = pd.read_csv(io.StringIO(response.text))
            elif output_format == 'json':
                df = pd.read_json(io.StringIO(response.text))
            else:
                raise ValueError(f"Formato no soportado: {output_format}")
            
            print(f"✅ Recuperados {len(df)} registros")
            return df
            
        except requests.exceptions.RequestException as e:
            print(f"❌ Error en petición HTTP: {e}")
            return None
        except Exception as e:
            print(f"❌ Error procesando respuesta: {e}")
            return None
    
    def query_kois(self,
                   disposition: Optional[str] = None,
                   min_period: Optional[float] = None,
                   max_period: Optional[float] = None,
                   min_radius: Optional[float] = None,
                   max_radius: Optional[float] = None,
                   include_all_columns: bool = False) -> Optional[pd.DataFrame]:
        """
        Consulta tabla KOI con filtros comunes
        
        Args:
            disposition: Filtrar por disposición ('CONFIRMED', 'CANDIDATE', 'FALSE POSITIVE')
            min_period: Período orbital mínimo en días
            max_period: Período orbital máximo en días
            min_radius: Radio planetario mínimo en radios terrestres
            max_radius: Radio planetario máximo en radios terrestres
            include_all_columns: Si True, obtiene todas las columnas; si False, solo las esenciales
        
        Returns:
            DataFrame con los KOIs filtrados
        
        Ejemplo:
            >>> client = NASATAPClient()
            >>> # Júpiteres calientes confirmados (período < 10 días, radio > 8 radios terrestres)
            >>> df = client.query_kois(
            ...     disposition='CONFIRMED',
            ...     max_period=10,
            ...     min_radius=8
            ... )
        """
        # Construir SELECT
        if include_all_columns:
            select_clause = "SELECT *"
        else:
            columns = ', '.join(self.ESSENTIAL_FEATURES)
            select_clause = f"SELECT {columns}"
        
        # Construir WHERE
        where_clauses = ["koi_disposition IS NOT NULL"]
        
        if disposition:
            where_clauses.append(f"koi_disposition = '{disposition}'")
        
        if min_period is not None:
            where_clauses.append(f"koi_period >= {min_period}")
        
        if max_period is not None:
            where_clauses.append(f"koi_period <= {max_period}")
        
        if min_radius is not None:
            where_clauses.append(f"koi_prad >= {min_radius}")
        
        if max_radius is not None:
            where_clauses.append(f"koi_prad <= {max_radius}")
        
        where_clause = " AND ".join(where_clauses)
        
        # Consulta completa
        query = f"{select_clause} FROM cumulative WHERE {where_clause}"
        
        print(f"📊 Filtros aplicados:")
        if disposition:
            print(f"  - Disposición: {disposition}")
        if min_period or max_period:
            print(f"  - Período: {min_period or 'cualquiera'} - {max_period or 'cualquiera'} días")
        if min_radius or max_radius:
            print(f"  - Radio: {min_radius or 'cualquiera'} - {max_radius or 'cualquiera'} R⊕")
        
        return self.custom_query(query)
    
    def get_all_kois(self, include_all_columns: bool = False) -> Optional[pd.DataFrame]:
        """
        Obtiene tabla completa de KOIs actualizada
        
        Args:
            include_all_columns: Si True, obtiene todas las columnas
        
        Returns:
            DataFrame con todos los KOIs
        """
        print("📡 Descargando tabla completa de KOIs desde NASA...")
        return self.query_kois(include_all_columns=include_all_columns)
    
    def compare_dispositions(self) -> Optional[pd.DataFrame]:
        """
        Obtiene datos para comparar koi_disposition (experto) vs koi_pdisposition (pipeline)
        
        Returns:
            DataFrame con ambas disposiciones para análisis
        """
        query = """
        SELECT 
            kepoi_name,
            koi_disposition,
            koi_pdisposition,
            koi_score,
            koi_fpflag_nt,
            koi_fpflag_ss,
            koi_fpflag_co,
            koi_fpflag_ec
        FROM cumulative
        WHERE koi_disposition IS NOT NULL 
          AND koi_pdisposition IS NOT NULL
        """
        
        print("🔍 Obteniendo datos para comparación disposition vs pdisposition...")
        df = self.custom_query(query)
        
        if df is not None:
            # Analizar concordancia
            agreement = (df['koi_disposition'] == df['koi_pdisposition']).sum()
            total = len(df)
            pct = 100 * agreement / total
            
            print(f"\n📊 Análisis de concordancia:")
            print(f"  - Acuerdo total: {agreement}/{total} ({pct:.1f}%)")
            print(f"  - Desacuerdos: {total - agreement} ({100-pct:.1f}%)")
            
            # Matriz de confusión
            print(f"\n📋 Matriz de confusión (Expert vs Pipeline):")
            confusion = pd.crosstab(
                df['koi_disposition'], 
                df['koi_pdisposition'],
                rownames=['Expert'], 
                colnames=['Pipeline'],
                margins=True
            )
            print(confusion)
        
        return df
    
    def get_statistics(self) -> Dict:
        """
        Obtiene estadísticas actualizadas del catálogo KOI
        
        Returns:
            Diccionario con estadísticas clave
        """
        df = self.get_all_kois()
        
        if df is None:
            return {}
        
        stats = {
            'total': len(df),
            'confirmed': (df['koi_disposition'] == 'CONFIRMED').sum(),
            'candidate': (df['koi_disposition'] == 'CANDIDATE').sum(),
            'false_positive': (df['koi_disposition'] == 'FALSE POSITIVE').sum()
        }
        
        # Añadir estadísticas de banderas FP
        fpflags = ['koi_fpflag_nt', 'koi_fpflag_ss', 'koi_fpflag_co', 'koi_fpflag_ec']
        for flag in fpflags:
            if flag in df.columns:
                stats[f'{flag}_count'] = (df[flag] == 1).sum()
        
        return stats


def print_example_queries():
    """Muestra ejemplos de consultas útiles"""
    print("\n" + "="*60)
    print("💡 EJEMPLOS DE CONSULTAS TAP")
    print("="*60)
    
    examples = [
        {
            'name': 'Júpiteres calientes confirmados',
            'query': "SELECT * FROM cumulative WHERE koi_disposition = 'CONFIRMED' AND koi_period < 10 AND koi_prad > 8"
        },
        {
            'name': 'Planetas en zona habitable',
            'query': "SELECT * FROM cumulative WHERE koi_teq BETWEEN 200 AND 350"
        },
        {
            'name': 'Candidatos con alta confianza',
            'query': "SELECT * FROM cumulative WHERE koi_disposition = 'CANDIDATE' AND koi_score > 0.9"
        },
        {
            'name': 'Falsos positivos por eclipse binario',
            'query': "SELECT * FROM cumulative WHERE koi_fpflag_ss = 1"
        }
    ]
    
    for i, ex in enumerate(examples, 1):
        print(f"\n{i}. {ex['name']}:")
        print(f"   {ex['query']}")


if __name__ == "__main__":
    # Demo del cliente TAP
    client = NASATAPClient()
    
    print("="*60)
    print("🚀 DEMO: Cliente TAP NASA Exoplanet Archive")
    print("="*60)
    
    # 1. Estadísticas generales
    print("\n1️⃣  Obteniendo estadísticas del catálogo...")
    stats = client.get_statistics()
    if stats:
        print(f"\n📊 Estadísticas actualizadas:")
        print(f"  Total KOIs: {stats['total']}")
        print(f"  Confirmados: {stats['confirmed']} ({100*stats['confirmed']/stats['total']:.1f}%)")
        print(f"  Candidatos: {stats['candidate']} ({100*stats['candidate']/stats['total']:.1f}%)")
        print(f"  Falsos positivos: {stats['false_positive']} ({100*stats['false_positive']/stats['total']:.1f}%)")
    
    # 2. Consulta filtrada
    print("\n2️⃣  Buscando planetas similares a la Tierra...")
    earth_like = client.query_kois(
        disposition='CONFIRMED',
        min_radius=0.5,
        max_radius=2.0,
        min_period=200,
        max_period=500
    )
    if earth_like is not None:
        print(f"  Encontrados {len(earth_like)} planetas")
        if len(earth_like) > 0:
            print(f"\n  Primeros 5:")
            print(earth_like[['kepoi_name', 'koi_period', 'koi_prad', 'koi_teq']].head())
    
    # 3. Comparación de disposiciones
    print("\n3️⃣  Comparando clasificaciones experto vs pipeline...")
    comparison = client.compare_dispositions()
    
    # 4. Ejemplos de consultas
    print_example_queries()
    
    print("\n" + "="*60)
    print("✅ Demo completada")
    print("="*60)
