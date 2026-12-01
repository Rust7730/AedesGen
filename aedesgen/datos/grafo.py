"""Grafo dirigido de calles G = (V, A) y rasterización de aristas sobre la rejilla (§5)."""

from __future__ import annotations

import math
from typing import Any

import networkx as nx
from shapely.geometry import LineString

from aedesgen.datos.rejilla import RejillaEspacial


def _geometria_arista(G: nx.MultiDiGraph, u: Any, v: Any, data: dict[str, Any]) -> LineString:
    geom = data.get("geometry")
    if isinstance(geom, LineString) and not geom.is_empty:
        return geom
    nu, nv = G.nodes[u], G.nodes[v]
    return LineString([(float(nu["x"]), float(nu["y"])), (float(nv["x"]), float(nv["y"]))])


def preparar_grafo(
    G: nx.MultiDiGraph,
    conservar_cfc: bool = True,
    umbral_cfc: float = 0.5,
) -> nx.MultiDiGraph:
    """Normaliza atributos de longitud (m y km) y opcionalmente conserva la CFC más grande.

    Parameters
    ----------
    G : nx.MultiDiGraph
        Grafo dirigido en coordenadas métricas proyectadas (nodos con atributos ``x``, ``y``).
    conservar_cfc : bool
        Si es True, conserva la componente fuertemente conexa (CFC) más grande cuando
        contiene al menos ``umbral_cfc`` de los nodos (minimizando callejones sin salida
        artificiales del recorte).
    umbral_cfc : float
        Fracción mínima de nodos para considerar representativa la CFC más grande.
    """
    if G.number_of_nodes() == 0:
        raise ValueError("El grafo de calles no puede estar vacío.")

    H = G.copy()
    if conservar_cfc and H.number_of_nodes() > 1:
        sccs = list(nx.strongly_connected_components(H))
        mayor = max(sccs, key=len)
        if len(mayor) >= umbral_cfc * H.number_of_nodes():
            H = H.subgraph(mayor).copy()

    for u, v, k, data in H.edges(keys=True, data=True):
        geom = _geometria_arista(H, u, v, data)
        data["geometry"] = geom
        longitud_m = float(data.get("length", geom.length))
        if longitud_m <= 0.0:
            longitud_m = float(geom.length)
        data["length"] = longitud_m
        data["length_km"] = longitud_m / 1000.0

    return H


def rasterizar_arista(
    geom: LineString,
    rejilla: RejillaEspacial,
) -> list[tuple[int, int, float]]:
    """Proyecta una arista sobre la rejilla y devuelve ``[(fila, col, longitud_m), ...]``."""
    if geom.is_empty or geom.length == 0.0:
        return []

    g_xmin, g_ymin, g_xmax, g_ymax = geom.bounds
    c0 = max(0, int(math.floor((g_xmin - rejilla.xmin) / rejilla.dx)))
    c1 = min(rejilla.nx - 1, int(math.floor((g_xmax - rejilla.xmin) / rejilla.dx)))
    r0 = max(0, int(math.floor((rejilla.ymax - g_ymax) / rejilla.dx)))
    r1 = min(rejilla.ny - 1, int(math.floor((rejilla.ymax - g_ymin) / rejilla.dx)))

    celdas: list[tuple[int, int, float]] = []
    for r in range(r0, r1 + 1):
        for c in range(c0, c1 + 1):
            inter = geom.intersection(rejilla.poligono_celda(r, c))
            if not inter.is_empty and inter.length > 0.0:
                celdas.append((r, c, float(inter.length)))

    # Ajuste suave si la arista corre exactamente sobre el borde compartido entre dos celdas:
    # evita doble conteo normalizando la suma de longitudes a la longitud real del segmento.
    suma = sum(lon for _, _, lon in celdas)
    if suma > 0.0 and abs(suma - geom.length) > 1e-6:
        escala = float(geom.length) / suma
        celdas = [(r, c, lon * escala) for r, c, lon in celdas]

    return celdas


def rasterizar_aristas(
    G: nx.MultiDiGraph,
    rejilla: RejillaEspacial,
) -> dict[tuple[Any, Any, int], list[tuple[int, int, float]]]:
    """Precalcula la tabla ``(u, v, key) -> [(fila, col, longitud_m), ...]`` para todo el grafo."""
    tabla: dict[tuple[Any, Any, int], list[tuple[int, int, float]]] = {}
    for u, v, k, data in G.edges(keys=True, data=True):
        geom = _geometria_arista(G, u, v, data)
        tabla[(u, v, k)] = rasterizar_arista(geom, rejilla)
    return tabla
