"""Actividad 1: carga de datos geoespaciales, grafo vial, rejilla y mapa de riesgo."""

from aedesgen.datos.colonia import (
    COLONIA_PILOTO_DEFAULT,
    EscenarioCiudad,
    construir_colonia_prueba_sintetica,
    construir_colonia_urbana_1km,
    construir_escenario_desde_capas,
    descargar_colonia_osm,
)
from aedesgen.datos.grafo import preparar_grafo, rasterizar_arista, rasterizar_aristas
from aedesgen.datos.io_escenarios import (
    actualizar_riesgo_escenario,
    aplicar_csv_a_escenario,
    cargar_escenario_desde_archivo,
    cargar_grafo_archivo,
    cargar_rios_geojson,
    exportar_riesgo_csv,
)
from aedesgen.datos.rejilla import RejillaEspacial
from aedesgen.datos.riesgo import (
    MapaRiesgo,
    ParametrosRiesgo,
    calcular_capa_agua,
    calcular_capa_criaderos,
    calcular_capa_poblacion,
    calcular_capa_rio,
    calcular_mapa_riesgo,
    normalizar_pesos,
)

__all__ = [
    "COLONIA_PILOTO_DEFAULT",
    "EscenarioCiudad",
    "MapaRiesgo",
    "ParametrosRiesgo",
    "RejillaEspacial",
    "actualizar_riesgo_escenario",
    "aplicar_csv_a_escenario",
    "calcular_capa_agua",
    "calcular_capa_criaderos",
    "calcular_capa_poblacion",
    "calcular_capa_rio",
    "calcular_mapa_riesgo",
    "cargar_escenario_desde_archivo",
    "cargar_grafo_archivo",
    "cargar_rios_geojson",
    "construir_colonia_prueba_sintetica",
    "construir_colonia_urbana_1km",
    "construir_escenario_desde_capas",
    "descargar_colonia_osm",
    "exportar_riesgo_csv",
    "normalizar_pesos",
    "preparar_grafo",
    "rasterizar_arista",
    "rasterizar_aristas",
]
