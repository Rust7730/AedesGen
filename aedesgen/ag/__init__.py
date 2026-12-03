"""Actividad 5: algoritmo genético, 3 líneas base, validación de robustez y sensibilidad."""

from aedesgen.ag.algoritmo import (
    ParametrosAG,
    PlanEvaluado,
    RegistroGeneracion,
    ResultadoAG,
    calles_fumigadas,
    cruza_blx_alpha,
    ejecutar_ag,
    firma_rutas,
    inicializar_poblacion,
    mutacion_gaussiana,
    recortar_a_rango,
    seleccion_torneo,
    seleccionar_top_diverso,
    similitud_jaccard,
)
from aedesgen.ag.escenarios import (
    AnalisisEscenario,
    OpcionFlota,
    analizar_escenario,
    decodificar_plan,
    explorar_flota,
)
from aedesgen.ag.lineas_base import (
    ResultadoLineaBase,
    evaluar_linea_base_aleatoria,
    evaluar_linea_base_barrido,
    evaluar_linea_base_orilla_rio,
)
from aedesgen.ag.validacion import (
    ResultadoRobustez,
    ResultadoSensibilidad,
    ejecutar_analisis_sensibilidad,
    ejecutar_validacion_robustez,
)

__all__ = [
    "AnalisisEscenario",
    "OpcionFlota",
    "analizar_escenario",
    "decodificar_plan",
    "explorar_flota",
    "ParametrosAG",
    "PlanEvaluado",
    "RegistroGeneracion",
    "ResultadoAG",
    "ResultadoLineaBase",
    "ResultadoRobustez",
    "ResultadoSensibilidad",
    "calles_fumigadas",
    "cruza_blx_alpha",
    "ejecutar_ag",
    "ejecutar_analisis_sensibilidad",
    "ejecutar_validacion_robustez",
    "firma_rutas",
    "evaluar_linea_base_aleatoria",
    "evaluar_linea_base_barrido",
    "evaluar_linea_base_orilla_rio",
    "inicializar_poblacion",
    "mutacion_gaussiana",
    "recortar_a_rango",
    "seleccion_torneo",
    "seleccionar_top_diverso",
    "similitud_jaccard",
]
