"""Carga de calles reales (GraphML / GeoJSON) y mapas de riesgo / focos desde CSV (§3, §5, §16)."""

from __future__ import annotations

import csv
from dataclasses import replace
from pathlib import Path
from typing import Any

import geopandas as gpd
import networkx as nx
import numpy as np
from shapely.geometry import LineString, MultiLineString, Point
from shapely.geometry.base import BaseGeometry

from aedesgen.datos.colonia import EscenarioCiudad, construir_escenario_desde_capas
from aedesgen.datos.grafo import preparar_grafo, rasterizar_aristas
from aedesgen.datos.rejilla import RejillaEspacial
from aedesgen.datos.riesgo import (
    MapaRiesgo,
    ParametrosRiesgo,
    calcular_capa_rio,
)


def _es_crs_geografico(crs_obj: Any) -> bool:
    if crs_obj is None:
        return False
    try:
        from pyproj import CRS

        return CRS.from_user_input(crs_obj).is_geographic
    except Exception:
        s = str(crs_obj).upper()
        return "4326" in s or "WGS84" in s or "CRS84" in s


def cargar_grafo_archivo(ruta: Path) -> tuple[nx.MultiDiGraph, str | None]:
    """Carga un grafo vial real desde un archivo ``.graphml`` o ``.geojson`` / ``.json``.

    Si las coordenadas vienen en grados geográficos (EPSG:4326), proyecta automáticamente
    a UTM métrico para trabajar en metros.
    """
    path = Path(ruta)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de calles: {path}")

    sufijo = path.suffix.lower()
    if sufijo == ".graphml":
        import osmnx as ox

        G = ox.load_graphml(path)
        crs = G.graph.get("crs")
        if _es_crs_geografico(crs):
            G = ox.project_graph(G)
            crs = G.graph.get("crs")
        return preparar_grafo(G, conservar_cfc=True), (str(crs) if crs else None)

    if sufijo in (".geojson", ".json"):
        gdf = gpd.read_file(path)
        if len(gdf) == 0:
            raise ValueError("El archivo GeoJSON no contiene geometrías.")
        if gdf.crs is not None and _es_crs_geografico(gdf.crs):
            gdf = gdf.to_crs(gdf.estimate_utm_crs())
        crs = str(gdf.crs) if gdf.crs is not None else None

        G = nx.MultiDiGraph(crs=crs)
        coord_a_id: dict[tuple[float, float], int] = {}

        def _nodo(pt: tuple[float, float]) -> int:
            clave = (round(float(pt[0]), 2), round(float(pt[1]), 2))
            if clave not in coord_a_id:
                nid = len(coord_a_id)
                coord_a_id[clave] = nid
                G.add_node(nid, x=clave[0], y=clave[1])
            return coord_a_id[clave]

        for _, fila in gdf.iterrows():
            geom = fila.geometry
            if geom is None or geom.is_empty:
                continue
            lineas = list(geom.geoms) if isinstance(geom, MultiLineString) else (
                [geom] if isinstance(geom, LineString) else []
            )
            nombre = str(fila.get("name", "")) if "name" in gdf.columns else ""
            oneway_val = fila.get("oneway", False) if "oneway" in gdf.columns else False
            oneway = str(oneway_val).lower() in ("true", "yes", "1")
            for linea in lineas:
                coords = list(linea.coords)
                if len(coords) < 2:
                    continue
                u = _nodo((coords[0][0], coords[0][1]))
                v = _nodo((coords[-1][0], coords[-1][1]))
                if u == v:
                    continue
                lon = float(linea.length)
                G.add_edge(u, v, length=lon, length_km=lon / 1000.0, geometry=linea, name=nombre)
                if not oneway:
                    rev = LineString(list(reversed(coords)))
                    G.add_edge(v, u, length=lon, length_km=lon / 1000.0, geometry=rev, name=nombre)

        return preparar_grafo(G, conservar_cfc=True), crs

    raise ValueError(f"Formato de archivo vial no soportado: '{sufijo}'. Usa .graphml o .geojson.")


def actualizar_riesgo_escenario(
    escenario: EscenarioCiudad,
    nueva_R: np.ndarray,
    nueva_capa_criaderos: np.ndarray | None = None,
) -> EscenarioCiudad:
    """Actualiza la matriz de riesgo R_c (y opcionalmente criaderos) validando Σ R_c > 0."""
    arr = np.clip(np.asarray(nueva_R, dtype=float), 0.0, 1.0)
    if arr.shape != escenario.rejilla.shape:
        raise ValueError(
            f"La matriz de riesgo tiene forma {arr.shape}, se esperaba {escenario.rejilla.shape}."
        )
    if float(np.sum(arr)) <= 0.0:
        raise ValueError("El mapa de riesgo resultante es idénticamente cero (Σ_c R_c = 0).")

    mr = escenario.mapa_riesgo
    cria = (
        np.clip(np.asarray(nueva_capa_criaderos, dtype=float), 0.0, 1.0)
        if nueva_capa_criaderos is not None
        else mr.capa_criaderos
    )
    mr_nuevo = replace(
        mr,
        R=arr,
        capa_criaderos=cria,
        tiene_criaderos=bool(np.any(cria > 0.0)),
    )
    return replace(escenario, mapa_riesgo=mr_nuevo)


def cargar_rios_geojson(
    ruta: Path,
    crs_destino: str | None = None,
) -> list[BaseGeometry]:
    """Carga geometrías de cauces/ríos desde un archivo GeoJSON y reproyecta al CRS del grafo."""
    path = Path(ruta)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo de ríos: {path}")
    gdf = gpd.read_file(path)
    if len(gdf) == 0:
        return []
    xmin, ymin, xmax, ymax = gdf.total_bounds
    parece_geografico = (
        abs(xmin) <= 180.0 and abs(xmax) <= 180.0 and abs(ymin) <= 90.0 and abs(ymax) <= 90.0
    )
    if crs_destino is not None:
        if gdf.crs is None:
            if parece_geografico:
                gdf = gdf.set_crs("EPSG:4326").to_crs(crs_destino)
            else:
                gdf = gdf.set_crs(crs_destino)
        elif _es_crs_geografico(gdf.crs) and not parece_geografico:
            # GeoJSON con coordenadas ya proyectadas sin etiqueta CRS (RFC 7946 asume EPSG:4326)
            gdf = gdf.set_crs(crs_destino, allow_override=True)
        elif str(gdf.crs) != str(crs_destino):
            gdf = gdf.to_crs(crs_destino)
    return [g for g in gdf.geometry if g is not None and not g.is_empty]


def aplicar_csv_a_escenario(
    escenario: EscenarioCiudad,
    ruta_csv: Path,
    ell_focos: float = 150.0,
    params_riesgo: ParametrosRiesgo | None = None,
) -> EscenarioCiudad:
    """Aplica un CSV de celdas o de focos/criaderos sobre el escenario actual.

    Formatos soportados automáticamente:
    1. **Celdas:** columnas ``fila, col, riesgo`` (y columna opcional ``criadero``).
    2. **Focos / criaderos:** columnas ``x, y`` (en metros) o ``lon, lat`` (EPSG:4326),
       con columna opcional ``peso`` (por defecto 1.0).
    3. **Matriz numérica pura:** filas de valores float en [0, 1] sin encabezado de texto.
    """
    path = Path(ruta_csv)
    if not path.exists():
        raise FileNotFoundError(f"No se encontró el archivo CSV: {path}")

    with path.open("r", encoding="utf-8", newline="") as fh:
        muestra = [row for row in csv.reader(fh) if row and any(c.strip() for c in row)]

    if not muestra:
        raise ValueError("El archivo CSV está vacío.")

    primera = [c.strip().lower() for c in muestra[0]]
    rej = escenario.rejilla
    mr = escenario.mapa_riesgo

    # Caso 1: CSV por celda (fila, col, riesgo[, criadero])
    if {"fila", "col", "riesgo"}.issubset(set(primera)):
        idx_f = primera.index("fila")
        idx_c = primera.index("col")
        idx_r = primera.index("riesgo")
        idx_cr = primera.index("criadero") if "criadero" in primera else None
        nueva_R = mr.R.copy()
        nueva_cria = mr.capa_criaderos.copy()
        for fila in muestra[1:]:
            r = int(fila[idx_f])
            c = int(fila[idx_c])
            if 0 <= r < rej.ny and 0 <= c < rej.nx:
                nueva_R[r, c] = float(fila[idx_r])
                if idx_cr is not None and fila[idx_cr].strip() != "":
                    nueva_cria[r, c] = float(fila[idx_cr])
        return actualizar_riesgo_escenario(escenario, nueva_R, nueva_cria)

    # Caso 2: CSV de focos/criaderos (x,y[,peso] o lon,lat[,peso])
    if {"x", "y"}.issubset(set(primera)) or {"lon", "lat"}.issubset(set(primera)):
        es_geo = {"lon", "lat"}.issubset(set(primera))
        ix = primera.index("lon" if es_geo else "x")
        iy = primera.index("lat" if es_geo else "y")
        ip = primera.index("peso") if "peso" in primera else None

        pts: list[Point] = []
        pesos_pts: list[float] = []
        for fila in muestra[1:]:
            pts.append(Point(float(fila[ix]), float(fila[iy])))
            pesos_pts.append(float(fila[ip]) if ip is not None and fila[ip].strip() else 1.0)

        if es_geo and escenario.crs:
            gdf_pts = gpd.GeoDataFrame(geometry=pts, crs="EPSG:4326").to_crs(escenario.crs)
            pts = list(gdf_pts.geometry)

        # Los focos deben caer dentro de la zona (con un margen de ℓ): si no, el CSV es de otra
        # ciudad o está en otras coordenadas y antes solo «apagaba» el mapa sin avisar.
        dentro = [
            rej.xmin - ell_focos <= pt.x <= rej.xmax + ell_focos
            and rej.ymin - ell_focos <= pt.y <= rej.ymax + ell_focos
            for pt in pts
        ]
        if pts and not any(dentro):
            raise ValueError(
                "Ningún foco del CSV cae dentro de la zona cargada: el archivo parece ser de otra "
                "colonia o usar otras coordenadas."
            )
        pts = [pt for pt, ok in zip(pts, dentro) if ok]
        pesos_pts = [w for w, ok in zip(pesos_pts, dentro) if ok]

        # Capa de focos ponderada con decaimiento exponencial
        X, Y = rej.centroides_xy()
        capa_focos = np.zeros(rej.shape, dtype=float)
        for pt, w_pt in zip(pts, pesos_pts):
            dist = np.hypot(X - pt.x, Y - pt.y)
            capa_focos = np.maximum(capa_focos, np.clip(w_pt, 0.0, 1.0) * np.exp(-dist / ell_focos))

        # Almacenar la capa ponderada en capa_criaderos para que R sea reconstruible exactamente desde capas
        nueva_cria = capa_focos.copy()
        tiene_focos = bool(np.any(nueva_cria > 0.0))
        solo_rio_real = (
            bool(np.any(mr.capa_rio > 0.0))
            and not bool(np.any(mr.capa_agua > 0.0))
            and not bool(np.any(mr.capa_poblacion > 0.0))
        )
        if solo_rio_real:
            p_r = params_riesgo or ParametrosRiesgo()
            if any(float(x) < 0.0 for x in p_r.pesos):
                raise ValueError("Todos los pesos deben ser no negativos.")
            if not tiene_focos:
                w_r_ef, w_c_ef = 1.0, 0.0
            else:
                w_r, w_c = float(p_r.pesos[0]), float(p_r.pesos[3])
                suma_w = w_r + w_c
                if suma_w <= 0.0:
                    w_r, w_c, suma_w = 0.8, 0.2, 1.0
                w_r_ef, w_c_ef = w_r / suma_w, w_c / suma_w
            nueva_R = np.clip(w_r_ef * mr.capa_rio + w_c_ef * nueva_cria, 0.0, 1.0)
            if float(np.sum(nueva_R)) <= 0.0:
                raise ValueError("El mapa de riesgo resultante es idénticamente cero (Σ_c R_c = 0).")
            mr_nuevo = replace(
                mr,
                R=nueva_R,
                capa_criaderos=nueva_cria,
                pesos_efectivos=(w_r_ef, 0.0, 0.0, w_c_ef),
                tiene_criaderos=tiene_focos,
            )
            return replace(escenario, mapa_riesgo=mr_nuevo)

        nueva_R = np.clip(np.maximum(mr.R * 0.4, nueva_cria), 0.0, 1.0)
        return actualizar_riesgo_escenario(escenario, nueva_R, nueva_cria)

    # Caso 3: matriz numérica pura
    matriz = np.array([[float(v) for v in fila] for fila in muestra], dtype=float)
    nueva_R = np.zeros(rej.shape, dtype=float)
    ny_min = min(rej.ny, matriz.shape[0])
    nx_min = min(rej.nx, matriz.shape[1])
    nueva_R[:ny_min, :nx_min] = matriz[:ny_min, :nx_min]
    return actualizar_riesgo_escenario(escenario, nueva_R)


def exportar_riesgo_csv(escenario: EscenarioCiudad, ruta_csv: Path) -> Path:
    """Exporta la rejilla actual de riesgo y criaderos a CSV (``fila,col,riesgo,criadero``)."""
    destino = Path(ruta_csv)
    destino.parent.mkdir(parents=True, exist_ok=True)
    mr = escenario.mapa_riesgo
    with destino.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["fila", "col", "riesgo", "criadero"])
        for r in range(escenario.rejilla.ny):
            for c in range(escenario.rejilla.nx):
                writer.writerow([r, c, f"{mr.R[r, c]:.4f}", f"{mr.capa_criaderos[r, c]:.4f}"])
    return destino


def cargar_escenario_desde_archivo(
    ruta_calles: Path,
    ruta_csv_riesgo: Path | None = None,
    dx: float = 25.0,
    params_riesgo: ParametrosRiesgo | None = None,
    nombre: str | None = None,
    ruta_rios: Path | None = None,
) -> EscenarioCiudad:
    """Construye un escenario real desde un archivo GraphML/GeoJSON, un GeoJSON de ríos opcional y un CSV opcional.

    Si se proporciona ``ruta_rios`` con geometrías válidas, la capa ``capa_rio`` y ``mascara_rio``
    se calculan a partir del cauce real (p. ej. Río Sabinal desde OSM). Si no se dispone de una
    capa de ríos, se usa un degradado radial sintético únicamente como riesgo inicial de respaldo
    (SUPUESTO declarado) y ``capa_rio``/``mascara_rio`` permanecen en cero para no atribuir un
    gradiente sintético a un río inexistente.
    """
    G, crs = cargar_grafo_archivo(ruta_calles)
    xs = [float(d["x"]) for _, d in G.nodes(data=True)]
    ys = [float(d["y"]) for _, d in G.nodes(data=True)]
    margen = dx
    rej = RejillaEspacial.desde_limites(
        xmin=min(xs) - margen,
        ymin=min(ys) - margen,
        xmax=max(xs) + margen,
        ymax=max(ys) + margen,
        dx=dx,
        crs=crs,
    )
    aristas_celdas = rasterizar_aristas(G, rej)

    ell = params_riesgo.ell if params_riesgo else 150.0
    ceros = np.zeros(rej.shape, dtype=float)
    rios_geoms = cargar_rios_geojson(ruta_rios, crs_destino=crs) if ruta_rios is not None else []

    if rios_geoms:
        capa_rio = calcular_capa_rio(rej, rios_geoms, ell=ell)
        if float(np.sum(capa_rio)) <= 0.0:
            raise ValueError(
                "La capa de ríos cargada no produce influencia positiva en la rejilla (posible desajuste de CRS o zona)."
            )
        mascara_rio = rej.calcular_mascara_rio(rios_geoms)
        mapa_base = MapaRiesgo(
            R=capa_rio.copy(),
            capa_rio=capa_rio,
            capa_agua=ceros.copy(),
            capa_poblacion=ceros.copy(),
            capa_criaderos=ceros.copy(),
            mascara_rio=mascara_rio,
            pesos_efectivos=(1.0, 0.0, 0.0, 0.0),
            tiene_criaderos=False,
        )
    else:
        # SUPUESTO sintético inicial (degradado hacia el centro del polígono cuando no hay
        # capa hidrográfica cargada): NO se almacena en capa_rio ni en mascara_rio.
        X, Y = rej.centroides_xy()
        cx, cy = 0.5 * (rej.xmin + rej.xmax), 0.5 * (rej.ymin + rej.ymax)
        R_base = np.clip(np.exp(-np.hypot(X - cx, Y - cy) / (2.0 * ell)), 0.05, 1.0)
        mapa_base = MapaRiesgo(
            R=R_base,
            capa_rio=ceros.copy(),
            capa_agua=ceros.copy(),
            capa_poblacion=ceros.copy(),
            capa_criaderos=ceros.copy(),
            mascara_rio=np.zeros(rej.shape, dtype=bool),
            pesos_efectivos=(0.0, 0.0, 0.0, 0.0),
            tiene_criaderos=False,
        )

    esc = EscenarioCiudad(
        nombre=nombre or f"Calles reales ({Path(ruta_calles).name})",
        grafo=G,
        rejilla=rej,
        aristas_celdas=aristas_celdas,
        mapa_riesgo=mapa_base,
        crs=crs,
    )
    if ruta_csv_riesgo is not None:
        esc = aplicar_csv_a_escenario(
            esc, ruta_csv_riesgo, ell_focos=ell, params_riesgo=params_riesgo
        )
    return esc
