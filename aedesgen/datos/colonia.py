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


def construir_colonia_urbana_1km(
    dx: float = 25.0,
    params_riesgo: ParametrosRiesgo | None = None,
    incluir_criaderos: bool = True,
) -> EscenarioCiudad:
    """Escenario urbano de 1.2 × 1.2 km (1.44 km²) con 3 focos de riesgo separados.

    Diseñado para evidenciar la competencia real entre objetivos y la ventaja del AG
    frente a búsqueda aleatoria con el mismo número de evaluaciones:
    - Retícula vial dirigida de 13×13 esquinas cada 100 m (169 nodos, > 30 km de vialidad).
    - Foco 1 (Noroeste): tramo ribereño (x ∈ [0, 500], y = 950) con puentes y manzanas densas.
    - Foco 2 (Sureste): cuerpo de agua + manzanas pobladas (x ∈ [780, 1120], y ∈ [100, 420]).
    - Foco 3 (Suroeste): criaderos + manzanas pobladas (x ∈ [100, 460], y ∈ [100, 300]).
    - Amplias zonas de bajo riesgo en el centro y noreste donde el barrido o rutas aleatorias
      desperdician químico (D alto) y presupuesto (K alto).
    """
    G = nx.MultiDiGraph()
    coords = [float(i * 100) for i in range(13)]  # 0..1200 m
    for iy, y in enumerate(coords):
        for ix, x in enumerate(coords):
            G.add_node(iy * 13 + ix, x=x, y=y)

    def add_edge(u: int, v: int) -> None:
        nu, nv = G.nodes[u], G.nodes[v]
        geom = LineString([(nu["x"], nu["y"]), (nv["x"], nv["y"])])
        G.add_edge(u, v, length=geom.length, geometry=geom)

    for iy in range(13):
        for ix in range(12):
            u, v = iy * 13 + ix, iy * 13 + (ix + 1)
            add_edge(u, v)
            add_edge(v, u)

    for ix in range(13):
        for iy in range(12):
            # Cauce en y=950 m (x=0..500 m): puentes solo en x=100 m y x=400 m
            if iy == 9 and ix in (0, 2, 3, 5):
                continue
            u, v = iy * 13 + ix, (iy + 1) * 13 + ix
            add_edge(u, v)
            add_edge(v, u)

    rios = [LineString([(0.0, 950.0), (500.0, 950.0)])]
    cuerpos_agua = [box(900.0, 120.0, 1120.0, 280.0)]
    manzanas = gpd.GeoDataFrame(
        {
            "poblacion": [480, 420, 500, 460, 390, 440],
            "geometry": [
                box(100.0, 1000.0, 300.0, 1180.0),  # Foco 1 (NO)
                box(200.0, 800.0, 400.0, 920.0),    # Foco 1 (NO)
                box(820.0, 280.0, 1080.0, 420.0),   # Foco 2 (SE)
                box(780.0, 100.0, 900.0, 280.0),    # Foco 2 (SE)
                box(100.0, 100.0, 320.0, 300.0),    # Foco 3 (SO)
                box(320.0, 120.0, 460.0, 280.0),    # Foco 3 (SO)
            ],
        },
        crs="EPSG:32615",
    )
    criaderos = (
        [Point(180.0, 200.0), Point(380.0, 180.0), Point(960.0, 340.0)]
        if incluir_criaderos
        else None
    )
    p_riesgo = params_riesgo or ParametrosRiesgo(ell=120.0, pesos=(0.4, 0.2, 0.3, 0.1))

    return construir_escenario_desde_capas(
        nombre="Colonia urbana 1.2×1.2 km (3 focos separados)",
        grafo=G,
        rios=rios,
        cuerpos_agua=cuerpos_agua,
        manzanas=manzanas,
        criaderos=criaderos,
        dx=dx,
        params_riesgo=p_riesgo,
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
