"""Pruebas unitarias de la Actividad 3: cromosoma real y decodificador de rutas (§6, §11, §14)."""

from __future__ import annotations

import networkx as nx
import numpy as np
import pytest

from aedesgen.datos import construir_colonia_prueba_sintetica
from aedesgen.decodificador import (
    LimitesCromosoma,
    decodificar_cromosoma,
    rutas_a_aportes_por_paso,
    salidas_permitidas,
    seleccionar_salida,
)


def _limites_sinteticos() -> LimitesCromosoma:
    return LimitesCromosoma(
        xmin=0.0,
        xmax=400.0,
        ymin=0.0,
        ymax=400.0,
        U=4,
        n=30,
        h_ini=17 * 3600.0,
        h_fin=19 * 3600.0,
        q_min=0.5,
        q_max=3.0,
        v_ms=15.0 / 3.6,
    )


@pytest.mark.kg("cromosoma", "parametros_u_n", "gen_direccion_g")
def test_dimension_cromosoma_140_genes_y_recorte_g_exclusivo():
    lim = _limites_sinteticos()
    assert lim.n_genes == 140
    low, high = lim.limites_vectores()
    assert low.shape == (140,)
    assert high.shape == (140,)

    # Un cromosoma fuera de rango (incluyendo g >= 1.0) se recorta estrictamente a g < 1.0
    x = np.full(140, 1e6, dtype=float)
    recortado = lim.recortar_cromosoma(x)
    for k in range(lim.U):
        i = k * lim.genes_por_unidad
        assert recortado[i] == 1.0
        assert np.all(recortado[i + 5 : i + lim.genes_por_unidad] < 1.0)


@pytest.mark.kg("gen_activacion_a", "minimo_una_unidad", "pruebas_decodificador")
def test_minimo_una_unidad_activa_cuando_todas_estan_bajo_umbral():
    esc = construir_colonia_prueba_sintetica()
    lim = _limites_sinteticos()
    x = np.zeros(lim.n_genes, dtype=float)
    # Todas a_k < 0.5, pero la unidad 2 tiene el mayor a_k = 0.42
    x[0 * lim.genes_por_unidad] = 0.10
    x[1 * lim.genes_por_unidad] = 0.25
    x[2 * lim.genes_por_unidad] = 0.42
    x[3 * lim.genes_por_unidad] = 0.05

    est = decodificar_cromosoma(x, esc.grafo, lim)
    assert est.n_unidades_activas == 1
    assert est.rutas[2].activa is True
    assert all(not est.rutas[k].activa for k in (0, 1, 3))


@pytest.mark.kg("salidas_permitidas", "seleccion_calle_gm", "pruebas_decodificador")
def test_salidas_permitidas_sin_vuelta_en_u_salvo_calle_cerrada_y_m_cero():
    G = nx.MultiDiGraph()
    G.add_node(0, x=0.0, y=0.0)
    G.add_node(1, x=100.0, y=0.0)
    G.add_node(2, x=200.0, y=0.0)
    G.add_node(3, x=200.0, y=100.0)  # nodo sumidero: m = 0
    G.add_edge(0, 1, length=100.0, length_km=0.1)
    G.add_edge(1, 0, length=100.0, length_km=0.1)
    G.add_edge(1, 2, length=100.0, length_km=0.1)
    G.add_edge(2, 3, length=100.0, length_km=0.1)

    # Desde 1 viniendo de 0: excluye volver a 0 porque existe la salida hacia 2
    sal = salidas_permitidas(G, nodo_actual=1, nodo_anterior=0)
    assert [e[1] for e in sal] == [2]

    # Calle cerrada: si desde 1 solo hubiera retorno a 0, sí se permite volver
    G_cerrada = nx.MultiDiGraph()
    G_cerrada.add_node(0, x=0.0, y=0.0)
    G_cerrada.add_node(1, x=100.0, y=0.0)
    G_cerrada.add_edge(0, 1, length=100.0, length_km=0.1)
    G_cerrada.add_edge(1, 0, length=100.0, length_km=0.1)
    sal_cerrada = salidas_permitidas(G_cerrada, nodo_actual=1, nodo_anterior=0)
    assert [e[1] for e in sal_cerrada] == [0]

    # m = 0 en nodo 3: devuelve None sin error
    assert salidas_permitidas(G, nodo_actual=3, nodo_anterior=2) == []
    assert seleccionar_salida([], 0.5) is None

    # g = 1.0 no debe lanzar IndexError
    elegida = seleccionar_salida(sal, 1.0)
    assert elegida == sal[-1]


@pytest.mark.kg(
    "gen_inicio_xy",
    "gen_hora_h",
    "gen_dosis_q",
    "velocidad_tiempo_lv",
    "corte_horario_hfin",
    "pruebas_decodificador",
)
def test_rutas_validas_respetan_sentidos_y_corte_estricto_hfin():
    esc = construir_colonia_prueba_sintetica()
    lim = _limites_sinteticos()
    rng = np.random.default_rng(42)
    low, high = lim.limites_vectores()
    x = rng.uniform(low, high)
    # Forzar unidad 0 a iniciar 20 segundos antes de h_fin (un tramo de 100 m a 4.17 m/s tarda 24 s)
    x[0] = 0.9
    x[3] = lim.h_fin - 20.0

    est = decodificar_cromosoma(x, esc.grafo, lim)
    assert 1 <= est.n_unidades_activas <= lim.U
    # Unidad 0 no cabe ningún tramo completo antes de h_fin -> 0 tramos limpiamente
    assert est.rutas[0].activa is True
    assert len(est.rutas[0].tramos) == 0
    assert est.rutas[0].t_fin <= lim.h_fin

    # Todas las rutas activas usan aristas existentes, conectadas y terminan <= h_fin
    for ruta in est.rutas_activas:
        assert ruta.t_fin <= lim.h_fin + 1e-9
        assert len(ruta.tramos) <= lim.n
        prev_v = ruta.nodo_inicio
        for tramo in ruta.tramos:
            assert tramo.u == prev_v
            assert esc.grafo.has_edge(tramo.u, tramo.v, tramo.key)
            assert tramo.t_fin - tramo.t_inicio == pytest.approx(tramo.longitud_m / lim.v_ms)
            prev_v = tramo.v


@pytest.mark.kg("deposito_ql", "pruebas_decodificador")
def test_deposito_ql_y_balance_exacto_de_masa_hacia_simulador():
    esc = construir_colonia_prueba_sintetica(dx=25.0)
    lim = _limites_sinteticos()
    rng = np.random.default_rng(7)
    low, high = lim.limites_vectores()
    x = rng.uniform(low, high)
    x[0] = 0.95
    x[3] = lim.h_ini  # tiempo de sobra

    est = decodificar_cromosoma(x, esc.grafo, lim)
    assert est.insecticida_total_l > 0.0

    aportes, _ = rutas_a_aportes_por_paso(
        estrategia=est,
        aristas_celdas=esc.aristas_celdas,
        shape=esc.rejilla.shape,
        dx=esc.rejilla.dx,
        dt=10.0,
    )
    masa_en_rejilla_l = sum(float(mat.sum()) * esc.rejilla.area_celda for mat in aportes.values())
    assert masa_en_rejilla_l == pytest.approx(est.insecticida_total_l, rel=1e-9)


@pytest.mark.kg("esquina_cercana")
def test_esquina_mas_cercana_indice_vectorizado_igual_a_fuerza_bruta():
    from aedesgen.decodificador import esquina_mas_cercana

    esc = construir_colonia_prueba_sintetica(dx=25.0)
    G = esc.grafo
    rng = np.random.default_rng(3)

    def fuerza_bruta(x: float, y: float):
        mejor, mejor_d2 = None, float("inf")
        for nid, d in sorted(G.nodes(data=True), key=lambda it: str(it[0])):
            d2 = (float(d["x"]) - x) ** 2 + (float(d["y"]) - y) ** 2
            if d2 < mejor_d2:
                mejor, mejor_d2 = nid, d2
        return mejor

    for x, y in rng.uniform(-50.0, 450.0, size=(200, 2)):
        assert esquina_mas_cercana(G, float(x), float(y)) == fuerza_bruta(float(x), float(y))
    # Empate exacto (punto medio entre dos esquinas): desempate determinista por str(id)
    assert esquina_mas_cercana(G, 50.0, 0.0) == fuerza_bruta(50.0, 0.0)

    # El índice se reconstruye si cambia el grafo
    H = G.copy()
    H.add_node("nuevo", x=1000.0, y=1000.0)
    assert esquina_mas_cercana(H, 990.0, 990.0) == "nuevo"
