"""Prueba de generalidad en segunda ciudad y validación externa con casos u ovitrampas (§14, §17)."""

from __future__ import annotations

from dataclasses import dataclass

import geopandas as gpd
import networkx as nx
import numpy as np
from shapely.geometry import LineString, box

from aedesgen.datos.colonia import EscenarioCiudad, construir_escenario_desde_capas
from aedesgen.datos.rejilla import RejillaEspacial
from aedesgen.datos.riesgo import ParametrosRiesgo


@dataclass(frozen=True)
class ResultadoValidacionExterna:
    """Correlación espacial entre el mapa de riesgo R_c y casos u ovitrampas reales (§14)."""

    n_zonas: int
    spearman_rho: float
    pearson_r: float
    riesgo_medio_por_zona: list[float]
    observado_por_zona: list[float]


def construir_segunda_ciudad_sintetica(
    dx: float = 25.0,
    params_riesgo: ParametrosRiesgo | None = None,
) -> EscenarioCiudad:
    """Construye una segunda ciudad con geometría vial e hidrografía distinta y sin criaderos (§17).

    Demuestra la generalidad del pipeline y la renormalización automática de pesos (w4 = 0).
    """
    G = nx.MultiDiGraph()
    # Retícula asimétrica de 4x6 esquinas con espaciado variable (80 m x 120 m)
    xs = [0.0, 120.0, 240.0, 360.0, 480.0, 600.0]
    ys = [0.0, 80.0, 160.0, 240.0]
    for iy, y in enumerate(ys):
        for ix, x in enumerate(xs):
            G.add_node(iy * len(xs) + ix, x=x, y=y)

    def add_edge(u: int, v: int) -> None:
        nu, nv = G.nodes[u], G.nodes[v]
        geom = LineString([(nu["x"], nu["y"]), (nv["x"], nv["y"])])
        G.add_edge(u, v, length=geom.length, geometry=geom)

    for iy in range(len(ys)):
        for ix in range(len(xs) - 1):
            u, v = iy * len(xs) + ix, iy * len(xs) + (ix + 1)
            add_edge(u, v)
            add_edge(v, u)

    for ix in range(len(xs)):
        for iy in range(len(ys) - 1):
            u, v = iy * len(xs) + ix, (iy + 1) * len(xs) + ix
            add_edge(u, v)
            add_edge(v, u)

    # Río diagonal serpenteante y dos cuerpos de agua, SIN capa de criaderos
    rios = [LineString([(0.0, 40.0), (300.0, 120.0), (600.0, 220.0)])]
    cuerpos_agua = [box(460.0, 10.0, 560.0, 70.0)]
    manzanas = gpd.GeoDataFrame(
        {
            "poblacion": [200, 450, 310, 150],
            "geometry": [
                box(10.0, 90.0, 110.0, 230.0),
                box(250.0, 90.0, 350.0, 230.0),
                box(370.0, 10.0, 450.0, 150.0),
                box(490.0, 90.0, 590.0, 230.0),
            ],
        },
        crs="EPSG:32614",
    )

    return construir_escenario_desde_capas(
        nombre="Segunda ciudad sintética (sin criaderos)",
        grafo=G,
        rios=rios,
        cuerpos_agua=cuerpos_agua,
        manzanas=manzanas,
        criaderos=None,
        dx=dx,
        params_riesgo=params_riesgo,
        conservar_cfc=True,
        crs="EPSG:32614",
    )


def _rangos_promedio(valores: np.ndarray) -> np.ndarray:
    orden = np.argsort(valores)
    rangos = np.empty_like(valores, dtype=float)
    i = 0
    n = len(valores)
    while i < n:
        j = i
        while j + 1 < n and valores[orden[j + 1]] == valores[orden[i]]:
            j += 1
        rango_medio = 0.5 * (i + j) + 1.0
        rangos[orden[i : j + 1]] = rango_medio
        i = j + 1
    return rangos


def _pearson(a: np.ndarray, b: np.ndarray) -> float:
    da = a - np.mean(a)
    db = b - np.mean(b)
    denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
    if denom <= 0.0:
        return 0.0
    return float(np.sum(da * db) / denom)


def comparar_riesgo_con_datos_reales(
    rejilla: RejillaEspacial,
    R: np.ndarray,
    observaciones: gpd.GeoDataFrame,
    col_valor: str = "casos",
) -> ResultadoValidacionExterna:
    """Compara el mapa de riesgo R_c contra casos u ovitrampas reales por colonia (§14)."""
    if len(observaciones) < 2:
        raise ValueError("Se requieren al menos 2 colonias/zonas para calcular correlación.")
    if col_valor not in observaciones.columns:
        raise ValueError(f"La columna '{col_valor}' no existe en el GeoDataFrame de observaciones.")

    riesgos_medios: list[float] = []
    observados: list[float] = []

    for _, fila in observaciones.iterrows():
        geom = fila.geometry
        if geom is None or geom.is_empty:
            continue
        celdas_r: list[float] = []
        for r in range(rejilla.ny):
            for c in range(rejilla.nx):
                if geom.intersects(rejilla.poligono_celda(r, c)):
                    celdas_r.append(float(R[r, c]))
        if celdas_r:
            riesgos_medios.append(float(np.mean(celdas_r)))
            observados.append(float(fila[col_valor]))

    if len(riesgos_medios) < 2:
        raise ValueError("Menos de 2 zonas intersectan la rejilla del mapa de riesgo.")

    arr_r = np.asarray(riesgos_medios, dtype=float)
    arr_obs = np.asarray(observados, dtype=float)
    pearson_r = _pearson(arr_r, arr_obs)
    spearman_rho = _pearson(_rangos_promedio(arr_r), _rangos_promedio(arr_obs))

    return ResultadoValidacionExterna(
        n_zonas=len(riesgos_medios),
        spearman_rho=spearman_rho,
        pearson_r=pearson_r,
        riesgo_medio_por_zona=riesgos_medios,
        observado_por_zona=observados,
    )
