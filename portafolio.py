import numpy as np
from typing import Dict, Tuple, List

# --- CONFIGURACIÓN Y CONSTANTES ---
# Se extraen las configuraciones globales para evitar "números mágicos"
NUM_SIMULACIONES = 50000
DIAS_COMERCIALES_ANO = 252

def simular_portafolios(
    retornos_esperados: np.ndarray, 
    matriz_covarianza: np.ndarray, 
    tasa_libre_riesgo: float = 0.02
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Ejecuta una simulación de Monte Carlo para generar combinaciones aleatorias
    de pesos de activos y evaluar su rendimiento financiero.

    Args:
        retornos_esperados: Rendimiento promedio anualizado de cada activo.
        matriz_covarianza: Matriz de covarianza anualizada de los activos.
        tasa_libre_riesgo: Rendimiento de un activo sin riesgo (ej. bonos del tesoro).

    Returns:
        Una tupla con tres arreglos de NumPy:
        - matriz_resultados: Retorno, volatilidad y Ratio de Sharpe por simulación.
        - registro_pesos: Arreglo bidimensional con los pesos asignados a cada activo.
    """
    num_activos = len(retornos_esperados)
    
    # Pre-asignación de memoria para optimizar el rendimiento del algoritmo
    matriz_resultados = np.zeros((3, NUM_SIMULACIONES))
    registro_pesos = np.zeros((NUM_SIMULACIONES, num_activos))

    for i in range(NUM_SIMULACIONES):
        # 1. Generar pesos aleatorios y normalizarlos para que sumen 1.0 (100%)
        pesos = np.random.random(num_activos)
        pesos /= np.sum(pesos)
        registro_pesos[i] = pesos

        # 2. Calcular el retorno esperado del portafolio
        retorno_portafolio = np.sum(retornos_esperados * pesos)
        
        # 3. Calcular la volatilidad (riesgo) usando multiplicación matricial
        varianza_portafolio = np.dot(pesos.T, np.dot(matriz_covarianza, pesos))
        volatilidad_portafolio = np.sqrt(varianza_portafolio)

        # 4. Calcular el Ratio de Sharpe (Métrica de eficiencia rendimiento/riesgo)
        ratio_sharpe = (retorno_portafolio - tasa_libre_riesgo) / volatilidad_portafolio

        # Almacenar métricas
        matriz_resultados[0, i] = retorno_portafolio
        matriz_resultados[1, i] = volatilidad_portafolio
        matriz_resultados[2, i] = ratio_sharpe

    return matriz_resultados, registro_pesos


def obtener_portafolios_optimos(
    matriz_resultados: np.ndarray, 
    registro_pesos: np.ndarray
) -> Dict[str, Dict[str, any]]:
    """
    Analiza los resultados simulados para extraer los dos portafolios clave:
    el de Máximo Ratio de Sharpe y el de Mínima Volatilidad.
    """
    # Identificar índices clave mediante funciones vectorizadas de NumPy
    indice_max_sharpe = np.argmax(matriz_resultados[2])
    indice_min_volatilidad = np.argmin(matriz_resultados[1])

    # Extraer métricas óptimas
    portafolios_optimos = {
        "max_sharpe": {
            "retorno": matriz_resultados[0, indice_max_sharpe],
            "volatilidad": matriz_resultados[1, indice_max_sharpe],
            "sharpe_ratio": matriz_resultados[2, indice_max_sharpe],
            "pesos": registro_pesos[indice_max_sharpe]
        },
        "min_volatilidad": {
            "retorno": matriz_resultados[0, indice_min_volatilidad],
            "volatilidad": matriz_resultados[1, indice_min_volatilidad],
            "sharpe_ratio": matriz_resultados[2, indice_min_volatilidad],
            "pesos": registro_pesos[indice_min_volatilidad]
        }
    }
    
    return portafolios_optimos


# --- Bloque de Ejecución (Punto de entrada limpio) ---
if __name__ == "__main__":
    # Datos simulados de entrada (Ej: Acciones de Apple, Microsoft, Google y Amazon)
    activos = ["AAPL", "MSFT", "GOOG", "AMZN"]
    
    # Retornos diarios promedio hipotéticos estructurados en un vector
    retornos_diarios = np.array([0.0008, 0.0011, 0.0006, 0.0009])
    retornos_anuales = retornos_diarios * DIAS_COMERCIALES_ANO

    # Matriz de covarianza diaria sintética (relación de movimiento entre activos)
    cov_diaria = np.array([
        [0.00025, 0.00015, 0.00010, 0.00012],
        [0.00015, 0.00030, 0.00013, 0.00014],
        [0.00010, 0.00013, 0.00022, 0.00011],
        [0.00012, 0.00014, 0.00011, 0.00035]
    ])
    cov_anual = cov_diaria * DIAS_COMERCIALES_ANO

    # Ejecución del algoritmo principal
    resultados, pesos_simulados = simular_portafolios(retornos_anuales, cov_anual)
    portafolios = obtener_portafolios_optimos(resultados, pesos_simulados)

    # Impresión ordenada de resultados formatados
    for estrategia, datos in portafolios.items():
        print(f"\n=== PORTAFOLIO {estrategia.upper().replace('_', ' ')} ===")
        print(f"Retorno Anual Esperado: {datos['retorno']:.2%}")
        print(f"Volatilidad (Riesgo):   {datos['volatilidad']:.2%}")
        print(f"Ratio de Sharpe:        {datos['sharpe_ratio']:.4f}")
        print("Distribución de Activos óptima:")
        for activo, peso in zip(activos, datos["pesos"]):
            print(f"  - {activo}: {peso:.2%}")
