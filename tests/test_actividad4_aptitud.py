"""Pruebas unitarias de la Actividad 4: objetivos, penalización normalizada y aptitud (§9–§11, §14)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aedesgen.aptitud import (
    ParametrosAptitud,
    calcular_costo,
    calcular_desperdicio,
    calcular_penalizacion,
    calcular_riesgo_eliminado,
    evaluar_cromosoma,
    evaluar_objetivos,
)
from aedesgen.datos import construir_colonia_prueba_sintetica
from aedesgen.decodificador import (
    EstrategiaDecodificada,
    LimitesCromosoma,
    RutaUnidad,
    TramoRuta,
)
from aedesgen.simulador import ParametrosSimulador, ResultadoSimulacion


def _estrategia_dummy(
    litros_por_unidad: list[float],
    long_km_por_unidad: list[float],
) -> EstrategiaDecodificada:
    rutas = []
    for k, (vol, lkm) in enumerate(zip(litros_por_unidad, long_km_por_unidad)):
        tramos = []
        if lkm > 0.0:
            tramos.append(
                TramoRuta(
                    u=0,
                    v=1,
                    key=0,
                    longitud_m=lkm * 1000.0,
                    longitud_km=lkm,
                    t_inicio=0.0,
                    t_fin=lkm * 1000.0 / 4.17,
                    litros_depositados=vol,
                )
            )
        rutas.append(
            RutaUnidad(
                unidad_idx=k,
                activa=True,
                nodo_inicio=0,
                h_inicio=0.0,
                t_fin=100.0,
                q_l_km=(vol / lkm) if lkm > 0.0 else 1.0,
                tramos=tramos,
            )
        )
    return EstrategiaDecodificada(rutas=rutas)


@pytest.mark.kg("riesgo_eliminado_e", "insecticida_total_q", "costo_k", "parametros_costo")
def test_objetivos_riesgo_eliminado_y_costo():
    R = np.array([[0.8, 0.2], [0.0, 1.0]])
    s = np.array([[0.5, 1.0], [1.0, 0.0]])  # mortalidad: 0.5 en R=0.8 y 1.0 en R=1.0
    e_hat = calcular_riesgo_eliminado(R, s)
    esperado = (0.8 * 0.5 + 1.0 * 1.0) / (0.8 + 0.2 + 1.0)
    assert e_hat == pytest.approx(esperado)

    params = ParametrosAptitud(c_unidad=1000.0, c_km=20.0)
    K = calcular_costo(n_unidades=2, longitud_total_km=5.0, params=params)
    # El insecticida no entra en K (ya es el objetivo Q)
    assert K == pytest.approx(2 * 1000.0 + 20.0 * 5.0)


@pytest.mark.kg("desperdicio_d", "pruebas_aptitud")
def test_desperdicio_equivalencia_efuga_con_celda_riesgo_cero():
    """§14: la fuga por frontera abierta incrementa D igual que exposición en celda con R = 0."""
    R = np.array([[1.0, 0.5], [0.2, 0.0]])
    E_sin_fuga = np.array([[10.0, 4.0], [2.0, 5.0]])
    D_celda_cero = calcular_desperdicio(E_sin_fuga, R, E_fuga=0.0)

    # Mover la exposición 5.0 desde la celda (1, 1) con R=0 hacia E_fuga
    E_con_fuga = np.array([[10.0, 4.0], [2.0, 0.0]])
    D_con_fuga = calcular_desperdicio(E_con_fuga, R, E_fuga=5.0)

    assert 0.0 <= D_con_fuga <= 1.0
    assert D_con_fuga == pytest.approx(D_celda_cero, rel=1e-12)
    assert D_con_fuga > calcular_desperdicio(E_con_fuga, R, E_fuga=0.0)


@pytest.mark.kg("sin_division_cero", "desperdicio_d", "aptitud_f", "pruebas_aptitud")
def test_caso_borde_sin_exposicion_sin_division_entre_cero():
    """§10 y §14: si Σ E_c + E_fuga == 0 devuelve D=0, Ê=0, f=0 sin NaN ni excepción."""
    R = np.array([[0.8, 0.4], [0.2, 0.6]])
    E_cero = np.zeros_like(R)
    s_uno = np.ones_like(R)
    sim = ResultadoSimulacion(
        C_final=E_cero, E=E_cero, E_fuga=0.0, s=s_uno, n_pasos=10, t_ini=0.0, t_max=100.0
    )
    est = _estrategia_dummy([0.0], [0.0])
    params = ParametrosAptitud()

    ev = evaluar_objetivos(est, sim, R, params)
    assert ev.D == 0.0
    assert ev.E_hat == 0.0
    assert ev.f == 0.0
    assert not math.isnan(ev.f)
    assert not math.isnan(ev.D)


@pytest.mark.kg(
    "penalizacion_p",
    "normalizacion_qmax_b",
    "capacidad_tanque",
    "conjunto_factible_f",
    "pruebas_aptitud",
)
def test_penalizacion_factibilidad_monotonicidad_e_invarianza_monetaria():
    """§14: P=1 en F; violar V_tanque, Q_max o B da P<1; P y f son invariantes a escala monetaria."""
    params = ParametrosAptitud(
        c_unidad=1000.0, c_km=10.0, Q_max=20.0, B=10000.0, V_tanque=10.0
    )

    # Solución factible -> P == 1
    P_ok, vt, vq, vk = calcular_penalizacion([8.0, 7.0], Q=15.0, K=8000.0, params=params)
    assert P_ok == pytest.approx(1.0)
    assert (vt, vq, vk) == (0.0, 0.0, 0.0)

    # Exceso del 10 % en tanque, en Q_max o en B produce exactamente v = 0.1 y P = 1/(1+1) = 0.5
    P_tanque, vt, _, _ = calcular_penalizacion([11.0], Q=11.0, K=5000.0, params=params)
    P_q, _, vq, _ = calcular_penalizacion([10.0, 10.0, 2.0], Q=22.0, K=5000.0, params=params)
    P_b, _, _, vk = calcular_penalizacion([5.0], Q=5.0, K=11000.0, params=params)
    assert vt == pytest.approx(0.1)
    assert vq == pytest.approx(0.1)
    assert vk == pytest.approx(0.1)
    assert P_tanque == pytest.approx(0.5)
    assert P_q == pytest.approx(0.5)
    assert P_b == pytest.approx(0.5)

    # Invarianza a cambio de escala monetaria (ej. multiplicar costos y B por 20)
    escala = 20.0
    params_usd = ParametrosAptitud(
        c_unidad=params.c_unidad * escala,
        c_km=params.c_km * escala,
        Q_max=params.Q_max,
        B=params.B * escala,
        V_tanque=params.V_tanque,
    )
    P_scaled, _, _, vk_scaled = calcular_penalizacion(
        [5.0], Q=5.0, K=11000.0 * escala, params=params_usd
    )
    assert vk_scaled == pytest.approx(vk)
    assert P_scaled == pytest.approx(P_b)


@pytest.mark.kg("aptitud_f", "espacio_busqueda_x", "conjunto_factible_f", "pruebas_aptitud")
def test_evaluacion_end_to_end_cromosoma_rango_cero_uno():
    """Pipeline completo A1→A3→A2→A4 produce f ∈ [0, 1] y respeta factibilidad."""
    esc = construir_colonia_prueba_sintetica(dx=25.0)
    lim = LimitesCromosoma(
        xmin=0.0, xmax=400.0, ymin=0.0, ymax=400.0, U=4, n=15, h_ini=17 * 3600.0, h_fin=19 * 3600.0
    )
    params_sim = ParametrosSimulador(dx=25.0, D=5.0, dt=10.0, lam=1.0 / 600.0, t_cola=600.0, kappa=500.0)
    params_apt = ParametrosAptitud(Q_max=40.0, B=15000.0, V_tanque=15.0)

    rng = np.random.default_rng(123)
    low, high = lim.limites_vectores()
    x = rng.uniform(low, high)
    x[0] = 0.9
    x[3] = lim.h_ini

    ev, est, sim = evaluar_cromosoma(x, esc, lim, params_sim, params_apt)
    assert 0.0 <= ev.E_hat <= 1.0
    assert 0.0 <= ev.D <= 1.0
    assert 0.0 < ev.P <= 1.0
    assert 0.0 <= ev.f <= 1.0
    assert ev.Q == pytest.approx(est.insecticida_total_l)
    assert ev.f > 0.0
    assert ev.factible is (ev.P == 1.0)
    assert sim.n_pasos > 0


@pytest.mark.kg("normalizacion_qmax_b", "aptitud_f", "pruebas_aptitud")
def test_aptitud_desacopla_referencias_de_cotas_y_mantiene_invarianza_monetaria():
    """Cambiar B o Q_max no altera f para soluciones factibles; escalar moneda mantiene f y P."""
    R = np.array([[0.9, 0.2], [0.1, 0.8]])
    E = np.array([[0.05, 0.01], [0.0, 0.04]])
    s = np.exp(-50.0 * E)
    sim = ResultadoSimulacion(
        C_final=np.zeros_like(R), E=E, E_fuga=0.0, s=s, n_pasos=10, t_ini=0.0, t_max=100.0
    )
    est = _estrategia_dummy([10.0, 10.0], [3.0, 3.0])

    # Mismo plan factible bajo cotas ajustadas vs holgadas debe dar exactamente la misma f
    p_apretado = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=25.0, B=4500.0, V_tanque=15.0)
    p_holgado = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=60.0, B=9000.0, V_tanque=15.0)
    ev1 = evaluar_objetivos(est, sim, R, p_apretado)
    ev2 = evaluar_objetivos(est, sim, R, p_holgado)
    assert ev1.factible and ev2.factible
    assert ev1.f == pytest.approx(ev2.f, rel=1e-12)

    # Si excede la cota estricta, solo P penaliza
    p_muy_estricto = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=15.0, B=4500.0, V_tanque=15.0)
    ev3 = evaluar_objetivos(est, sim, R, p_muy_estricto)
    assert not ev3.factible and ev3.P < 1.0
    assert ev3.f == pytest.approx(ev1.f * ev3.P, rel=1e-12)

    # Invarianza a escala monetaria (c_unidad, c_km y B multiplicados por 20) en P y f
    escala = 20.0
    p_moneda = ParametrosAptitud(
        c_unidad=1500.0 * escala, c_km=15.0 * escala, Q_max=25.0, B=4500.0 * escala, V_tanque=15.0
    )
    ev_mon = evaluar_objetivos(est, sim, R, p_moneda)
    assert ev_mon.P == pytest.approx(ev1.P, rel=1e-12)
    assert ev_mon.f == pytest.approx(ev1.f, rel=1e-12)

    # Ruido numérico de punto flotante (15.0 + 1e-15) no debe marcar infactible el tanque
    P_tol, vt_tol, _, _ = calcular_penalizacion([15.0 + 1e-15], Q=15.0, K=2000.0, params=p_apretado)
    assert vt_tol == 0.0 and P_tol == 1.0

    # c_unidad = 0 con K_ref = None sigue desacoplado de B y rechaza NaN/inf
    p_km1 = ParametrosAptitud(c_unidad=0.0, c_km=15.0, Q_max=25.0, B=4500.0)
    p_km2 = ParametrosAptitud(c_unidad=0.0, c_km=15.0, Q_max=25.0, B=9000.0)
    assert p_km1.k_ref_efectivo == pytest.approx(p_km2.k_ref_efectivo)
    assert evaluar_objetivos(est, sim, R, p_km1).f == pytest.approx(
        evaluar_objetivos(est, sim, R, p_km2).f, rel=1e-12
    )
    with pytest.raises(ValueError):
        ParametrosAptitud(Q_ref=float("nan"))
    with pytest.raises(ValueError):
        ParametrosAptitud(K_ref=float("inf"))
    with pytest.raises(ValueError):
        ParametrosAptitud(E_min=-0.1)
    with pytest.raises(ValueError):
        ParametrosAptitud(E_min=1.2)


def test_diagnostico_plan_tres_estados_y_cumple_meta():
    from aedesgen.aptitud import diagnosticar_plan

    R = np.array([[0.9, 0.2], [0.1, 0.8]])
    E_alto = np.array([[0.05, 0.01], [0.0, 0.04]])
    E_bajo = np.array([[0.004, 0.001], [0.0, 0.003]])
    sim_alto = ResultadoSimulacion(
        C_final=np.zeros_like(R), E=E_alto, E_fuga=0.0, s=np.exp(-50.0 * E_alto),
        n_pasos=10, t_ini=0.0, t_max=100.0,
    )
    sim_bajo = ResultadoSimulacion(
        C_final=np.zeros_like(R), E=E_bajo, E_fuga=0.0, s=np.exp(-50.0 * E_bajo),
        n_pasos=10, t_ini=0.0, t_max=100.0,
    )
    est = _estrategia_dummy([10.0, 10.0], [3.0, 3.0])

    # 1. Factible y cumple meta (Ê >= 0.50)
    p_ok = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=25.0, B=4500.0, V_tanque=15.0, E_min=0.50)
    ev_cumple = evaluar_objetivos(est, sim_alto, R, p_ok)
    assert ev_cumple.factible and ev_cumple.cumple_meta
    d_cumple = diagnosticar_plan(ev_cumple, p_ok)
    assert d_cumple.estado == "cumple"
    assert "Plan factible:" in d_cumple.mensaje

    # 2. Factible pero insuficiente (Ê < 0.50)
    ev_insuf = evaluar_objetivos(est, sim_bajo, R, p_ok)
    assert ev_insuf.factible and not ev_insuf.cumple_meta
    d_insuf = diagnosticar_plan(ev_insuf, p_ok)
    assert d_insuf.estado == "insuficiente"
    assert "Meta 50 % no alcanzada" in d_insuf.mensaje
    assert d_insuf.limites_alcanzados == ("presupuesto B ($4 500): no alcanza otra unidad",)

    # 3. Infactible (presupuesto por debajo del mínimo para 1 unidad)
    p_bajo = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=25.0, B=1000.0, V_tanque=15.0, E_min=0.50)
    ev_inf = evaluar_objetivos(est, sim_alto, R, p_bajo)
    assert not ev_inf.factible and not ev_inf.cumple_meta
    d_inf = diagnosticar_plan(ev_inf, p_bajo)
    assert d_inf.estado == "infactible"
    assert "No es posible operar con estos límites" in d_inf.mensaje
    assert "Mínimo requerido: 1 unidad" in d_inf.mensaje


def test_diagnostico_nombra_el_limite_de_insecticida_y_no_culpa_al_presupuesto():
    from aedesgen.aptitud import diagnosticar_plan

    R = np.array([[0.9, 0.2], [0.1, 0.8]])
    E = np.array([[0.004, 0.001], [0.0, 0.003]])
    sim = ResultadoSimulacion(C_final=np.zeros_like(R), E=E, E_fuga=0.0, s=np.exp(-50.0 * E),
                              n_pasos=10, t_ini=0.0, t_max=100.0)
    est = _estrategia_dummy([12.0, 12.5], [3.0, 3.0])  # Q = 24.5 L ≈ Qmax 25
    p = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=25.0, B=9000.0, V_tanque=15.0, E_min=0.5)
    ev = evaluar_objetivos(est, sim, R, p)
    d = diagnosticar_plan(ev, p, estrategia=est)
    assert d.estado == "insuficiente"
    assert any("Qmax" in n for n in d.limites_alcanzados)
    assert not any("presupuesto" in n for n in d.limites_alcanzados)
    assert "mejor ruta posible" not in d.mensaje


def test_diagnostico_usa_alternativas_de_la_corrida():
    from aedesgen.aptitud import diagnosticar_plan

    R = np.array([[0.9, 0.2], [0.1, 0.8]])
    E_alto = np.array([[0.05, 0.01], [0.0, 0.04]])
    E_bajo = np.array([[0.004, 0.001], [0.0, 0.003]])
    mk = lambda E: ResultadoSimulacion(C_final=np.zeros_like(R), E=E, E_fuga=0.0,
                                       s=np.exp(-50.0 * E), n_pasos=10, t_ini=0.0, t_max=100.0)
    est = _estrategia_dummy([10.0, 10.0], [3.0, 3.0])
    p = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=25.0, B=4500.0, V_tanque=15.0, E_min=0.5)
    ev_bajo = evaluar_objetivos(est, mk(E_bajo), R, p)
    ev_alto = evaluar_objetivos(est, mk(E_alto), R, p)

    # El de mejor aptitud no cumple, pero otro plan de la corrida sí: el aviso es "cumple"
    d = diagnosticar_plan(ev_bajo, p, alternativa_cumple=(ev_alto, est))
    assert d.estado == "cumple" and d.usa_alternativa and d.evaluacion is ev_alto

    # El de mejor aptitud viola límites, pero hubo un plan factible: no es "infactible"
    p_caro = ParametrosAptitud(c_unidad=1500.0, c_km=15.0, Q_max=25.0, B=2000.0, V_tanque=15.0, E_min=0.5)
    ev_inf = evaluar_objetivos(est, mk(E_bajo), R, p_caro)
    assert not ev_inf.factible
    est1 = _estrategia_dummy([10.0], [3.0])
    ev_1u = evaluar_objetivos(est1, mk(E_bajo), R, p_caro)
    assert ev_1u.factible
    d2 = diagnosticar_plan(ev_inf, p_caro, alternativa_factible=(ev_1u, est1))
    assert d2.estado == "insuficiente" and d2.usa_alternativa
