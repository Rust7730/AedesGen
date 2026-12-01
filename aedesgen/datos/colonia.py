"""Carga de colonia de prueba (OSMnx o escenario sintético) y ensamblado de Actividad 1 (§17)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

import geopandas as gpd
import networkx as nx
from shapely.geometry import LineString, Point, Polygon, box
from shapely.geometry.base import BaseGeometry

from aedesgen.datos.grafo import preparar_grafo, rasterizar_aristas
from aedesgen.datos.rejilla import RejillaEspacial
from aedesgen.datos.riesgo import MapaRiesgo, ParametrosRiesgo, calcular_mapa_riesgo

# Colonia piloto por defecto: zona del Río Sabinal, Tuxtla Gutiérrez, Chiapas
COLONIA_PILOTO_DEFAULT = {
    "nombre": "Río Sabinal · Tuxtla Gutiérrez (piloto)",
    "centro_lat_lon": (16.7565, -93.1292),
    "radio_m": 600,
}


@dataclass
class EscenarioCiudad:
    """Contenedor completo generado por la Actividad 1 para alimentar el simulador y el AG."""

    nombre: str
    grafo: nx.MultiDiGraph
    rejilla: RejillaEspacial
    aristas_celdas: dict[tuple[Any, Any, int], list[tuple[int, int, float]]]
    mapa_riesgo: MapaRiesgo
    crs: str | None = None


def construir_escenario_desde_capas(
    nombre: str,
    grafo: nx.MultiDiGraph,
    rios: Iterable[BaseGeometry] | None,
    cuerpos_agua: Iterable[BaseGeometry] | None,
    manzanas: gpd.GeoDataFrame | None,
    criaderos: Iterable[BaseGeometry] | None = None,
    dx: float = 25.0,
    params_riesgo: ParametrosRiesgo | None = None,
    conservar_cfc: bool = True,
    crs: str | None = None,
) -> EscenarioCiudad:
    """Ensambla grafo preparado, rejilla, tabla de rasterización y mapa de riesgo."""
    G = preparar_grafo(grafo, conservar_cfc=conservar_cfc)
    xs = [float(data["x"]) for _, data in G.nodes(data=True)]
    ys = [float(data["y"]) for _, data in G.nodes(data=True)]
    margen = dx
    rejilla = RejillaEspacial.desde_limites(
        xmin=min(xs) - margen,
        ymin=min(ys) - margen,
        xmax=max(xs) + margen,
        ymax=max(ys) + margen,
        dx=dx,
        crs=crs,
    )
    aristas_celdas = rasterizar_aristas(G, rejilla)
    mapa_riesgo = calcular_mapa_riesgo(
        rejilla=rejilla,
        rios=rios,
        cuerpos_agua=cuerpos_agua,
        manzanas=manzanas,
        criaderos=criaderos,
        params=params_riesgo,
    )
    return EscenarioCiudad(
        nombre=nombre,
        grafo=G,
        rejilla=rejilla,
        aristas_celdas=aristas_celdas,
        mapa_riesgo=mapa_riesgo,
        crs=crs,
    )


def construir_colonia_prueba_sintetica(
    dx: float = 25.0,
    params_riesgo: ParametrosRiesgo | None = None,
    incluir_criaderos: bool = True,
) -> EscenarioCiudad:
    """Genera una colonia piloto sintética determinista (offline) en coordenadas métricas.

    Incluye:
    - Retícula vial dirigida de 5x5 esquinas (espaciado 100 m) con doble sentido y puentes sobre río.
    - Un río horizontal en y = 250 m (las celdas de río no tienen calles paralelas sobre el agua,
      solo puentes verticales en x = 100 m y x = 300 m).
    - Un cuerpo de agua en la esquina noroeste.
    - Manzanas urbanas con población heterogénea.
    - Criaderos opcionales (llantera y panteón).
    """
    G = nx.MultiDiGraph()
    coords = [0.0, 100.0, 200.0, 300.0, 400.0]
    for iy, y in enumerate(coords):
        for ix, x in enumerate(coords):
            nid = iy * 5 + ix
            G.add_node(nid, x=x, y=y)

    def add_edge(u: int, v: int) -> None:
        nu, nv = G.nodes[u], G.nodes[v]
        geom = LineString([(nu["x"], nu["y"]), (nv["x"], nv["y"])])
        G.add_edge(u, v, length=geom.length, geometry=geom)

    # Calles horizontales (todas las filas)
    for iy in range(5):
        for ix in range(4):
            u = iy * 5 + ix
            v = iy * 5 + (ix + 1)
            add_edge(u, v)
            add_edge(v, u)

    # Calles verticales: entre fila 2 (y=200) y fila 3 (y=300) pasa el río (y=250),
    # así que solo hay puentes en ix=1 (x=100) e ix=3 (x=300).
    for ix in range(5):
        for iy in range(4):
            if iy == 2 and ix not in (1, 3):
                continue
            u = iy * 5 + ix
            v = (iy + 1) * 5 + ix
            add_edge(u, v)
            add_edge(v, u)

    rios = [LineString([(-25.0, 250.0), (425.0, 250.0)])]
    cuerpos_agua = [box(10.0, 320.0, 80.0, 390.0)]
    manzanas = gpd.GeoDataFrame(
        {
            "poblacion": [120, 340, 280, 90, 410],
            "geometry": [
                box(10.0, 10.0, 90.0, 90.0),
                box(110.0, 110.0, 190.0, 190.0),
                box(210.0, 110.0, 290.0, 190.0),
                box(310.0, 310.0, 390.0, 390.0),
                box(110.0, 310.0, 290.0, 390.0),
            ],
        },
        crs="EPSG:32615",
    )
    criaderos = [Point(250.0, 150.0), Point(350.0, 50.0)] if incluir_criaderos else None

    return construir_escenario_desde_capas(
        nombre="Colonia piloto sintética",
        grafo=G,
        rios=rios,
        cuerpos_agua=cuerpos_agua,
        manzanas=manzanas,
        criaderos=criaderos,
        dx=dx,
        params_riesgo=params_riesgo,
        conservar_cfc=True,
        crs="EPSG:32615",
    )


def descargar_colonia_osm(
    centro_lat_lon: tuple[float, float] = COLONIA_PILOTO_DEFAULT["centro_lat_lon"],
    radio_m: int = COLONIA_PILOTO_DEFAULT["radio_m"],
    nombre: str = COLONIA_PILOTO_DEFAULT["nombre"],
    dx: float = 25.0,
    params_riesgo: ParametrosRiesgo | None = None,
    manzanas: gpd.GeoDataFrame | None = None,
) -> EscenarioCiudad:
    """Descarga red vial e hidrografía real desde OpenStreetMap con OSMnx y construye el escenario."""
    import osmnx as ox

    G_ll = ox.graph_from_point(centro_lat_lon, dist=radio_m, network_type="drive", simplify=True)
    G_utm = ox.project_graph(G_ll)
    crs = str(G_utm.graph.get("crs"))

    def _descargar_geoms(tags: dict[str, Any]) -> list[BaseGeometry]:
        try:
            gdf = ox.features_from_point(centro_lat_lon, tags=tags, dist=radio_m)
        except Exception:
            return []
        if gdf is None or len(gdf) == 0:
            return []
        gdf_proj = gdf.to_crs(crs)
        return [g for g in gdf_proj.geometry if g is not None and not g.is_empty]

    rios = _descargar_geoms({"waterway": ["river", "stream", "canal"]})
    cuerpos_agua = _descargar_geoms({"natural": "water"})
    criaderos = _descargar_geoms(
        {"landuse": ["cemetery", "landfill"], "shop": "tyres", "amenity": "grave_yard"}
    )

    if manzanas is not None and len(manzanas) > 0 and manzanas.crs is not None:
        manzanas = manzanas.to_crs(crs)

    return construir_escenario_desde_capas(
        nombre=nombre,
        grafo=G_utm,
        rios=rios,
        cuerpos_agua=cuerpos_agua,
        manzanas=manzanas,
        criaderos=criaderos or None,
        dx=dx,
        params_riesgo=params_riesgo,
        conservar_cfc=True,
        crs=crs,
    )
