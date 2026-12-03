"""Pruebas unitarias de la Actividad 1: datos geoespaciales, grafo, rejilla y mapa de riesgo."""

from __future__ import annotations

import math

import geopandas as gpd
import networkx as nx
import numpy as np
from pathlib import Path

import pytest
from shapely.geometry import LineString, Point, box

from aedesgen.datos import (
    ParametrosRiesgo,
    RejillaEspacial,
    calcular_capa_agua,
    calcular_capa_criaderos,
    calcular_capa_poblacion,
    calcular_capa_rio,
    calcular_mapa_riesgo,
    construir_colonia_prueba_sintetica,
    construir_colonia_urbana_1km,
    normalizar_pesos,
    preparar_grafo,
    rasterizar_arista,
    rasterizar_aristas,
)


@pytest.mark.kg("rejilla")
def test_rejilla_dimensiones_centroides_y_conversion():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 100.0, 50.0, dx=25.0)
    assert rej.shape == (2, 4)
    assert rej.area_celda == pytest.approx(625.0)

    X, Y = rej.centroides_xy()
    assert X.shape == (2, 4)
    assert Y.shape == (2, 4)
    assert X[0, 0] == pytest.approx(12.5)
    assert Y[0, 0] == pytest.approx(37.5)
    assert Y[1, 0] == pytest.approx(12.5)

    assert rej.coord_a_celda(12.5, 37.5) == (0, 0)
    assert rej.coord_a_celda(99.9, 0.1) == (1, 3)
    assert rej.coord_a_celda(-1.0, 10.0) is None


@pytest.mark.kg("grafo_calles")
def test_preparar_grafo_longitudes_y_componente_fuertemente_conexa():
    G = nx.MultiDiGraph()
    # Ciclo fuertemente conexo de 3 nodos + 1 nodo colgante (callejón sin salida)
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=100.0, y=0.0)
    G.add_node(2, x=100.0, y=100.0)
    G.add_node(3, x=200.0, y=100.0)  # solo entrada, sin salida
    G.add_edge(0, 1)
    G.add_edge(1, 2)
    G.add_edge(2, 0)
    G.add_edge(2, 3)

    H = preparar_grafo(G, conservar_cfc=True)
    assert set(H.nodes) == {0, 1, 2}
    for _, _, _, data in H.edges(keys=True, data=True):
        assert data["length"] > 0.0
        assert data["length_km"] == pytest.approx(data["length"] / 1000.0)


@pytest.mark.kg("rasterizacion_aristas")
def test_rasterizacion_conserva_longitud_total():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 100.0, 100.0, dx=25.0)
    linea = LineString([(10.0, 12.5), (90.0, 12.5)])
    celdas = rasterizar_arista(linea, rej)
    assert len(celdas) == 4
    assert sum(lon for _, _, lon in celdas) == pytest.approx(80.0, rel=1e-6)

    # Arista exactamente sobre la frontera entre dos celdas no debe duplicar longitud
    borde = LineString([(0.0, 25.0), (100.0, 25.0)])
    celdas_borde = rasterizar_arista(borde, rej)
    assert sum(lon for _, _, lon in celdas_borde) == pytest.approx(100.0, rel=1e-6)

    G = nx.MultiDiGraph()
    G.add_node(0, x=10.0, y=12.5)
    G.add_node(1, x=90.0, y=12.5)
    G.add_edge(0, 1, length=80.0, geometry=linea)
    tabla = rasterizar_aristas(G, rej)
    assert (0, 1, 0) in tabla
    assert sum(lon for _, _, lon in tabla[(0, 1, 0)]) == pytest.approx(80.0)


@pytest.mark.kg("capa_rio", "distancia_influencia_l")
def test_capa_rio_decaimiento_exponencial_con_ell():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 200.0, 25.0, dx=25.0)
    rio = [LineString([(0.0, 0.0), (0.0, 25.0)])]
    ell = 150.0
    capa = calcular_capa_rio(rej, rio, ell=ell)
    assert np.all((capa > 0.0) & (capa <= 1.0))
    # Centroide de col 0 está en x=12.5 m; col 7 en x=187.5 m
    assert capa[0, 0] == pytest.approx(math.exp(-12.5 / ell), rel=1e-6)
    assert capa[0, 7] == pytest.approx(math.exp(-187.5 / ell), rel=1e-6)
    assert capa[0, 0] > capa[0, 7]


@pytest.mark.kg("capa_agua")
def test_capa_agua_vale_uno_si_intersecta():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 100.0, 25.0, dx=25.0)
    lago = [box(2.0, 2.0, 20.0, 20.0)]  # dentro de celda (0, 0)
    capa = calcular_capa_agua(rej, lago, ell_agua=150.0)
    assert capa[0, 0] == pytest.approx(1.0)
    assert 0.0 < capa[0, 3] < capa[0, 0]


@pytest.mark.kg("capa_poblacion")
def test_capa_poblacion_normalizada_en_cero_uno():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 100.0, 50.0, dx=25.0)
    manzanas = gpd.GeoDataFrame(
        {
            "poblacion": [100, 500],
            "geometry": [box(0.0, 0.0, 25.0, 25.0), box(25.0, 0.0, 50.0, 25.0)],
        }
    )
    capa = calcular_capa_poblacion(rej, manzanas, usar_p99=False)
    assert capa.min() == pytest.approx(0.0)
    assert capa.max() == pytest.approx(1.0)
    assert capa[1, 1] == pytest.approx(1.0)
    assert capa[1, 0] == pytest.approx(0.2)


@pytest.mark.kg("capa_criaderos")
def test_capa_criaderos_opcional():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 100.0, 25.0, dx=25.0)
    vacia = calcular_capa_criaderos(rej, None)
    assert np.all(vacia == 0.0)

    con_punto = calcular_capa_criaderos(rej, [Point(12.5, 12.5)], ell_criaderos=100.0)
    assert con_punto[0, 0] == pytest.approx(1.0)
    assert con_punto[0, 3] < con_punto[0, 0]


@pytest.mark.kg("pesos_riesgo_w")
def test_pesos_renormalizacion_sin_criaderos():
    w_full = normalizar_pesos((0.4, 0.2, 0.3, 0.1), tiene_criaderos=True)
    assert sum(w_full) == pytest.approx(1.0)
    assert w_full == pytest.approx((0.4, 0.2, 0.3, 0.1))

    w_sin = normalizar_pesos((0.4, 0.2, 0.3, 0.1), tiene_criaderos=False)
    assert w_sin[3] == 0.0
    assert sum(w_sin) == pytest.approx(1.0)
    assert w_sin[0] == pytest.approx(0.4 / 0.9)
    assert w_sin[1] == pytest.approx(0.2 / 0.9)
    assert w_sin[2] == pytest.approx(0.3 / 0.9)


@pytest.mark.kg("indice_riesgo_rc")
def test_indice_riesgo_rango_y_validacion_suma_positiva():
    rej = RejillaEspacial.desde_limites(0.0, 0.0, 100.0, 100.0, dx=25.0)
    # Mapa completamente vacío debe lanzar ValueError (Σ R_c == 0)
    with pytest.raises(ValueError, match="idénticamente cero"):
        calcular_mapa_riesgo(rej, rios=None, cuerpos_agua=None, manzanas=None, criaderos=None)

    mapa = calcular_mapa_riesgo(
        rej,
        rios=[LineString([(0.0, 50.0), (100.0, 50.0)])],
        cuerpos_agua=None,
        manzanas=None,
        criaderos=None,
        params=ParametrosRiesgo(),
    )
    assert mapa.tiene_criaderos is False
    assert sum(mapa.pesos_efectivos) == pytest.approx(1.0)
    assert float(mapa.R.min()) >= 0.0
    assert float(mapa.R.max()) <= 1.0
    assert float(mapa.R.sum()) > 0.0


@pytest.mark.kg("colonia_prueba", "celdas_rio_difusion")
def test_colonia_prueba_sintetica_completa_y_regla_celdas_rio():
    esc = construir_colonia_prueba_sintetica(dx=25.0, incluir_criaderos=True)
    assert esc.grafo.number_of_nodes() == 25
    assert esc.grafo.number_of_edges() > 0
    assert len(esc.aristas_celdas) == esc.grafo.number_of_edges()
    assert esc.mapa_riesgo.tiene_criaderos is True
    assert esc.mapa_riesgo.mascara_rio.any()
    # Las celdas de río permanecen en la rejilla con riesgo alto para recibir difusión
    assert float(esc.mapa_riesgo.R[esc.mapa_riesgo.mascara_rio].mean()) > float(
        esc.mapa_riesgo.R[~esc.mapa_riesgo.mascara_rio].mean()
    )

    # También debe funcionar sin criaderos (renormalizando pesos automáticamente)
    esc_sin = construir_colonia_prueba_sintetica(dx=25.0, incluir_criaderos=False)
    assert esc_sin.mapa_riesgo.tiene_criaderos is False
    assert sum(esc_sin.mapa_riesgo.pesos_efectivos) == pytest.approx(1.0)

    # Escenario urbano >= 1x1 km (1.2x1.2 km, 169 nodos, 3 focos separados)
    esc_1km = construir_colonia_urbana_1km(dx=50.0)
    assert esc_1km.grafo.number_of_nodes() == 169
    assert (esc_1km.rejilla.xmax - esc_1km.rejilla.xmin) >= 1200.0
    assert (esc_1km.rejilla.ymax - esc_1km.rejilla.ymin) >= 1200.0
    assert esc_1km.mapa_riesgo.mascara_rio.any()


def test_tuxtla_real_carga_rio_sabinal_y_archivo_sin_rio_no_finge_capa_rio(tmp_path):
    from pathlib import Path
    from aedesgen.datos import cargar_escenario_desde_archivo

    ruta_grafo = Path("Datos/tuxtla_sabinal.graphml")
    ruta_rio = Path("Datos/tuxtla_sabinal_rio.geojson")
    ruta_csv = Path("Datos/tuxtla_sabinal_focos.csv")
    assert ruta_grafo.exists() and ruta_rio.exists() and ruta_csv.exists()

    esc_tuxtla = cargar_escenario_desde_archivo(
        ruta_grafo,
        ruta_csv_riesgo=ruta_csv,
        dx=50.0,
        ruta_rios=ruta_rio,
    )
    mr = esc_tuxtla.mapa_riesgo
    assert mr.mascara_rio.any()
    assert float(mr.capa_rio[mr.mascara_rio].mean()) > 0.8
    assert float(mr.R[mr.mascara_rio].mean()) > float(mr.R[~mr.mascara_rio].mean())
    assert mr.tiene_criaderos is True
    assert sum(mr.pesos_efectivos) == pytest.approx(1.0)
    assert mr.pesos_efectivos[0] > 0.0 and mr.pesos_efectivos[3] > 0.0
    # R debe reconstruirse exactamente desde capa_rio y capa_criaderos con pesos_efectivos
    R_reconstruida = np.clip(
        mr.pesos_efectivos[0] * mr.capa_rio + mr.pesos_efectivos[3] * mr.capa_criaderos,
        0.0,
        1.0,
    )
    assert np.allclose(mr.R, R_reconstruida, atol=1e-12)

    # Sin archivo de ríos, el degradado sintético inicial NO debe guardarse en capa_rio
    esc_sin_rio = cargar_escenario_desde_archivo(ruta_grafo, dx=50.0, ruta_rios=None)
    assert not esc_sin_rio.mapa_riesgo.mascara_rio.any()
    assert float(esc_sin_rio.mapa_riesgo.capa_rio.max()) == 0.0
    assert esc_sin_rio.mapa_riesgo.pesos_efectivos == (0.0, 0.0, 0.0, 0.0)
    assert float(esc_sin_rio.mapa_riesgo.R.sum()) > 0.0

    # CSV de focos solo con encabezado sobre río real conserva el río sin inventar criaderos
    csv_vacio = tmp_path / "focos_vacios.csv"
    csv_vacio.write_text("lon,lat,peso\n", encoding="utf-8")
    esc_solo_rio = cargar_escenario_desde_archivo(
        ruta_grafo, ruta_csv_riesgo=csv_vacio, dx=50.0, ruta_rios=ruta_rio
    )
    assert esc_solo_rio.mapa_riesgo.tiene_criaderos is False
    assert esc_solo_rio.mapa_riesgo.pesos_efectivos == (1.0, 0.0, 0.0, 0.0)


def test_csv_de_focos_fuera_de_la_zona_avisa_en_vez_de_apagar_el_mapa():
    from aedesgen.datos import aplicar_csv_a_escenario, construir_colonia_urbana_1km

    esc = construir_colonia_urbana_1km(dx=25.0)
    # Focos de Tuxtla (lon/lat) sobre la colonia sintética: caen a kilómetros de la zona
    with pytest.raises(ValueError, match="Ningún foco del CSV cae dentro de la zona"):
        aplicar_csv_a_escenario(esc, Path("Datos/tuxtla_sabinal_focos.csv"))
