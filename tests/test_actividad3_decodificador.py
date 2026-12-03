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
def test_dimension_cromosoma_9_genes_por_unidad_y_recorte():
    lim = _limites_sinteticos()
    assert lim.genes_por_unidad == 9
    assert lim.n_genes == 36
    low, high = lim.limites_vectores()
    assert low.shape == (36,) and high.shape == (36,)
    # Por unidad: a, x, y, h, q, w_riesgo, w_evitar, θ, umbral
    assert list(low[:9]) == [0.0, 0.0, 0.0, lim.h_ini, lim.q_min, 0.0, 0.0, 0.0, 0.0]
    assert list(high[:9]) == pytest.approx(
        [1.0, 400.0, 400.0, lim.h_fin, lim.q_max, 1.0, 1.0, 2.0 * np.pi, 1.0]
    )
    recortado = lim.recortar_cromosoma(np.full(36, 1e6))
    assert np.allclose(recortado, high)


@pytest.mark.kg("gen_activacion_a", "minimo_una_unidad", "pruebas_decodificador")
def test_minimo_una_unidad_activa_cuando_todas_estan_bajo_umbral():
    esc = construir_colonia_prueba_sintetica()
    lim = _limites_sinteticos()
    x = np.zeros(lim.n_genes, dtype=float)
    for k in range(lim.U):
        x[k * lim.genes_por_unidad + 3] = lim.h_ini
        x[k * lim.genes_por_unidad + 4] = lim.q_min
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
        assert all((t.litros_depositados > 0.0) == t.rocia for t in ruta.tramos)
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
    x[8] = 0.0  # umbral 0: rocía todas las calles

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


@pytest.mark.kg("gen_inicio_xy")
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


def _escenario_y_riesgos():
    from aedesgen.decodificador import riesgo_por_arista

    esc = construir_colonia_prueba_sintetica(dx=25.0)
    return esc, riesgo_por_arista(esc.aristas_celdas, esc.mapa_riesgo.R)


@pytest.mark.kg("ruta_por_preferencias", "corte_horario_hfin")
def test_ruta_por_preferencias_usa_toda_la_ventana_y_evita_repetir():
    esc, riesgos = _escenario_y_riesgos()
    lim = _limites_sinteticos()  # ventana de 2 h, tope n = 30 tramos
    lim_largo = LimitesCromosoma(xmin=0.0, xmax=400.0, ymin=0.0, ymax=400.0, U=1,
                                 h_ini=lim.h_ini, h_fin=lim.h_ini + 1800.0)
    x = np.array([1.0, 200.0, 200.0, lim_largo.h_ini, 1.0, 0.5, 1.0, 0.0, 0.0])
    ruta = decodificar_cromosoma(x, esc.grafo, lim_largo, riesgos).rutas[0]
    # Sin tope de n, la ruta termina por horario: el siguiente tramo (24 s) ya no cabe
    assert lim_largo.h_fin - ruta.t_fin < 100.0 / lim_largo.v_ms + 1e-6
    assert len(ruta.tramos) > 30

    # Con mucho rechazo a repetir, recorre más calles distintas que sin rechazo
    sin_rechazo = x.copy()
    sin_rechazo[6] = 0.0
    distintas = lambda r: len({frozenset((t.u, t.v)) for t in r.tramos})
    r_sin = decodificar_cromosoma(sin_rechazo, esc.grafo, lim_largo, riesgos).rutas[0]
    assert distintas(ruta) > distintas(r_sin)


@pytest.mark.kg("umbral_rociado", "deposito_ql")
def test_umbral_de_rociado_separa_traslado_de_fumigacion():
    esc, riesgos = _escenario_y_riesgos()
    lim = LimitesCromosoma(xmin=0.0, xmax=400.0, ymin=0.0, ymax=400.0, U=1,
                           h_ini=0.0, h_fin=900.0)
    base = np.array([1.0, 0.0, 0.0, 0.0, 2.0, 0.6, 0.8, 0.0, 0.0])
    todo = decodificar_cromosoma(base, esc.grafo, lim, riesgos)
    # Con umbral 0 se rocía toda calle en su primera pasada; las repetidas son traslado
    vistas = set()
    for t in todo.rutas[0].tramos:
        calle = frozenset((t.u, t.v))
        assert t.rocia == (calle not in vistas)
        vistas.add(calle)

    umbral = float(np.median(list(riesgos.values())))
    selectivo = base.copy()
    selectivo[8] = umbral
    est = decodificar_cromosoma(selectivo, esc.grafo, lim, riesgos)
    tramos = est.rutas[0].tramos
    assert any(t.rocia for t in tramos) and any(not t.rocia for t in tramos)
    ya_rociadas = set()
    for t in tramos:
        calle = frozenset((t.u, t.v))
        # Se rocía si supera el umbral y nadie la ha fumigado antes en la jornada
        assert t.rocia == (t.riesgo_medio >= umbral and calle not in ya_rociadas)
        if t.rocia:
            ya_rociadas.add(calle)
        assert t.litros_depositados == pytest.approx(2.0 * t.longitud_km if t.rocia else 0.0)
    # El traslado cuenta kilómetros pero no insecticida
    assert est.longitud_total_km > est.rutas[0].longitud_rociada_km
    assert est.insecticida_total_l == pytest.approx(2.0 * est.rutas[0].longitud_rociada_km)


@pytest.mark.kg("ruta_por_preferencias", "pruebas_decodificador")
def test_coordinacion_entre_unidades_comparte_visitas():
    """Dos unidades que arrancan en el mismo nodo con w_evitar alto eligen calles distintas."""
    esc = construir_colonia_prueba_sintetica()
    lim = LimitesCromosoma(
        xmin=0.0, xmax=400.0, ymin=0.0, ymax=400.0, U=2, n=5, h_ini=0.0, h_fin=300.0
    )
    riesgos = {e: 0.5 for e in esc.grafo.edges(keys=True)}
    x = np.array(
        [
            1.0, 200.0, 200.0, 0.0, lim.q_min, 0.2, 1.0, 0.0, 0.0,
            1.0, 200.0, 200.0, 0.0, lim.q_min, 0.2, 1.0, 0.0, 0.0,
        ],
        dtype=float,
    )
    est = decodificar_cromosoma(x, esc.grafo, lim, riesgo_aristas=riesgos)
    r0, r1 = est.rutas[0], est.rutas[1]
    assert len(r0.tramos) > 0 and len(r1.tramos) > 0
    assert frozenset((r0.tramos[0].u, r0.tramos[0].v)) != frozenset((r1.tramos[0].u, r1.tramos[0].v))


@pytest.mark.kg("umbral_rociado", "pruebas_decodificador")
def test_vaciado_fisico_del_tanque_detiene_rociado():
    """Al agotarse v_tanque, la unidad deja de rociar y no excede jamás su capacidad."""
    esc = construir_colonia_prueba_sintetica()
    lim = LimitesCromosoma(
        xmin=0.0, xmax=400.0, ymin=0.0, ymax=400.0, U=1, n=50, h_ini=0.0, h_fin=3600.0
    )
    riesgos = {e: 1.0 for e in esc.grafo.edges(keys=True)}
    x = np.array([1.0, 100.0, 100.0, 0.0, 4.0, 0.5, 1.0, 0.0, 0.0], dtype=float)
    v_tanque = 2.0  # solo alcanza para 0.5 km a 4.0 L/km (5 tramos de 100 m)

    est = decodificar_cromosoma(x, esc.grafo, lim, riesgo_aristas=riesgos, v_tanque=v_tanque)
    ruta = est.rutas[0]
    assert ruta.litros_totales == pytest.approx(v_tanque, rel=1e-6)
    assert ruta.litros_totales <= v_tanque + 1e-9
    assert len(ruta.tramos) == 5
