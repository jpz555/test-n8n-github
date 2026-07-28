import numpy as np
from typing import Dict, Tuple

# --- CONFIGURACIÓN GLOBALES ---
NUM_SIMULACIONES = 50000
DIAS_COMERCIALES_ANO = 252

class OptimizadorPortafolio:
    """
    Clase encargada de calcular la optimización de portafolios de inversión
    utilizando operaciones matriciales vectorizadas de alto rendimiento.
    """
    def __init__(self, activos: list, retornos_anuales: np.ndarray, cov_anual: np.ndarray):
        self.activos = activos
        self.retornos_anuales = retornos_anuales
        self.cov_anual = cov_anual

    def simular_monte_carlo(self, tasa_libre_riesgo: float = 0.02) -> Dict[str, Dict[str, any]]:
        """
        Genera miles de portafolios en milisegundos mediante operaciones matriciales puras.
        Elimina por completo el uso de bucles 'for'.
        """
        num_activos = len(self.activos)
        
        # 1. Generar matriz de pesos (NUM_SIMULACIONES x num_activos) de un solo golpe
        pesos aleatorios = np.random.random((NUM_SIMULACIONES, num_activos))
        # Normalizar cada fila para que sume 1.0 (conservando la estructura bidimensional)
        pesos = pesos aleatorios / np.sum(pesos aleatorios, axis=1, keepdims=True)

        # 2. Retornos vectorizados: Multiplicación matricial (Dot Product)
        # Resultado: Array unidimensional con el retorno de cada simulación
        retornos_portafolios = np.dot(pesos, self.retornos_anuales)

        # 3. Volatilidad vectorizada: Varianzas individuales por portafolio
        # Se calcula la operación matemática (pesos * cov) para todas las filas en paralelo
        varianzas_portafolios = np.einsum('ij,jk,ik->i', pesos, self.cov_anual, pesos)
        volatilidades_portafolios = np.sqrt(varianzas_portafolios)

        # 4. Ratio de Sharpe vectorizado
        ratios_sharpe = (retornos_portafolios - tasa_libre_riesgo) / volatilidades_portafolios

        # 5. Extracción de índices óptimos
        indice_max_sharpe = np.argmax(ratios_sharpe)
        indice_min_volatilidad = np.argmin(volatilidades_portafolios)

        return {
            "max_sharpe": {
                "retorno": retornos_portafolios[indice_max_sharpe],
                "volatilidad": volatilidades_portafolios[indice_max_sharpe],
                "sharpe_ratio": ratios_sharpe[indice_max_sharpe],
                "pesos": pesos[indice_max_sharpe]
            },
            "min_volatilidad": {
                "retorno": retornos_portafolios[indice_min_volatilidad],
                "volatilidad": volatilidades_portafolios[indice_min_volatilidad],
                "sharpe_ratio": ratios_sharpe[indice_min_volatilidad],
                "pesos": pesos[indice_min_volatilidad]
            }
        }


# --- PUNTO DE ENTRADA ---
if __name__ == "__main__":
    lista_activos = ["AAPL", "MSFT", "GOOG", "AMZN"]
    
    # Datos sintéticos anualizados
    retornos = np.array([0.0008, 0.0011, 0.0006, 0.0009]) * DIAS_COMERCIALES_ANO
    covarianza = np.array([
        [0.00025, 0.00015, 0.00010, 0.00012],
        [0.00015, 0.00030, 0.00013, 0.00014],
        [0.00010, 0.00013, 0.00022, 0.00011],
        [0.00012, 0.00014, 0.00011, 0.00035]
    ]) * DIAS_COMERCIALES_ANO

    # Instanciación y ejecución del objeto optimizador
    optimizador = OptimizadorPortafolio(lista_activos, retornos, covarianza)
    portafolios_optimos = optimizador.simular_monte_carlo()

    # Despliegue de resultados estructurados
    for estrategia, datos in portafolios_optimos.items():
        print(f"\n=== PORTAFOLIO {estrategia.upper().replace('_', ' ')} ===")
        print(f"Retorno Anual Esperado: {datos['retorno']:.2%}")
        print(f"Volatilidad (Riesgo):   {datos['volatilidad']:.2%}")
        print(f"Ratio de Sharpe:        {datos['sharpe_ratio']:.4f}")
        print("Distribución de Activos óptima:")
        for activo, peso in zip(lista_activos, datos["pesos"]):
            print(f"  - {activo}: {peso:.2%}")

