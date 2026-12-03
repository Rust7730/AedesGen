"""Pruebas unitarias y físicas de la Actividad 2: simulador de concentración (§7, §8, §14)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from aedesgen.simulador import (
    ParametrosSimulador,
    calcular_supervivencia,
    calibrar_kappa,
    deposito_a_aporte,
    paso_difusion,
    simular_concentracion,
)


@pytest.mark.kg("concentracion_c", "aporte_a")
def test_aporte_superficial_y_conservacion_de_masa_en_celda():
    dx = 25.0
    litros = 1.25
    A = deposito_a_aporte(litros, dx=dx)
    assert A == pytest.approx(litros / (dx * dx))
    assert A * (dx * dx) == pytest.approx(litros)


@pytest.mark.kg("coeficiente_difusion_d", "paso_tiempo_dt", "estabilidad_r", "pruebas_simulador")
def test_estabilidad_r_y_no_negatividad():
    params = ParametrosSimulador(dx=25.0, D=5.0, dt=10.0)
    assert params.r == pytest.approx(0.08)
    assert params.r <= 0.25

    # Exceder r > 0.25 debe fallar explícitamente
    with pytest.raises(ValueError, match="estabilidad"):
        ParametrosSimulador(dx=25.0, D=20.0, dt=10.0)  # r = 0.32 > 0.25

    # Incluso en el límite r = 0.25 con λ > 0, el esquema multiplicativo mantiene C >= 0
    C0 = np.zeros((7, 7), dtype=float)
    C0[3, 3] = 1.0
    C1, _ = paso_difusion(C0, r=0.25, lam=1.0 / 600.0, dt=10.0, frontera="abierta")
    assert float(C1.min()) >= 0.0


@pytest.mark.kg("difusion", "pruebas_simulador")
def test_conservacion_masa_sin_degradacion_frontera_cerrada():
    """§14: sin degradación (λ=0) y con frontera cerrada la masa total de químico se conserva."""
    params = ParametrosSimulador(dx=25.0, D=5.0, dt=10.0, lam=0.0, t_cola=0.0, frontera="cerrada")
    C0 = np.zeros((11, 11), dtype=float)
    C0[5, 5] = 2.5
    C0[0, 0] = 1.0  # también en la esquina del borde
    masa_inicial = float(C0.sum() * params.dx * params.dx)

    res = simular_concentracion(
        shape=C0.shape,
        aportes_por_paso=None,
        params=params,
        t_ini=0.0,
        t_fin=600.0,
        C_inicial=C0,
    )
    masa_final = float(res.C_final.sum() * params.dx * params.dx)
    assert res.E_fuga == pytest.approx(0.0)
    assert masa_final == pytest.approx(masa_inicial, rel=1e-12)


@pytest.mark.kg("difusion", "pruebas_simulador")
def test_simetria_isotropica_de_la_difusion():
    """§14: la difusión sin viento es simétrica hacia los cuatro lados."""
    params = ParametrosSimulador(dx=25.0, D=5.0, dt=10.0, lam=1.0 / 600.0, t_cola=0.0)
    C0 = np.zeros((15, 15), dtype=float)
    C0[7, 7] = 1.0

    res = simular_concentracion(
        shape=C0.shape,
        aportes_por_paso=None,
        params=params,
        t_ini=0.0,
        t_fin=300.0,
        C_inicial=C0,
    )
    C = res.C_final
    assert np.allclose(C, np.flipud(C), atol=1e-14)
    assert np.allclose(C, np.fliplr(C), atol=1e-14)
    assert np.allclose(C, C.T, atol=1e-14)


@pytest.mark.kg("degradacion_lambda", "difusion", "pruebas_simulador")
def test_decaimiento_exponencial_exacto_sin_aporte():
    """§14: sin aporte y con frontera cerrada, la masa total decae exactamente como exp(-λt)."""
    lam = 1.0 / 600.0
    params = ParametrosSimulador(dx=25.0, D=5.0, dt=10.0, lam=lam, t_cola=0.0, frontera="cerrada")
    assert params.vida_media_s / 60.0 == pytest.approx(math.log(2.0) * 10.0, rel=1e-6)

    C0 = np.zeros((9, 9), dtype=float)
    C0[4, 4] = 3.0
    t_total = 600.0  # 60 pasos de 10 s

    res = simular_concentracion(
        shape=C0.shape,
        aportes_por_paso=None,
        params=params,
        t_ini=0.0,
        t_fin=t_total,
        C_inicial=C0,
    )
    esperado = float(C0.sum()) * math.exp(-lam * t_total)
    assert float(res.C_final.sum()) == pytest.approx(esperado, rel=1e-12)


@pytest.mark.kg("frontera_abierta", "pruebas_simulador")
def test_frontera_abierta_contabiliza_fuga_exacta():
    """Con λ=0 y frontera abierta, masa_actual + masa_fugada_acumulada == masa_inicial."""
    dt = 10.0
    r = 0.2
    C = np.zeros((5, 5), dtype=float)
    C[0, 0] = 1.0  # esquina: m_ext = 2
    C[2, 4] = 0.5  # borde lateral: m_ext = 1
    suma_inicial = float(C.sum())

    fuga_total = 0.0
    for _ in range(30):
        C, f_borde = paso_difusion(C, r=r, lam=0.0, dt=dt, frontera="abierta")
        fuga_total += f_borde

    assert fuga_total > 0.0
    assert float(C.sum()) + fuga_total == pytest.approx(suma_inicial, rel=1e-12)


@pytest.mark.kg("horizonte_simulacion", "exposicion_e")
def test_horizonte_con_cola_elimina_sesgo_horario_tardio():
    """Un depósito cerca de h_fin acumula casi la misma exposición que uno temprano gracias a t_cola."""
    params = ParametrosSimulador(dx=25.0, D=5.0, dt=10.0, lam=1.0 / 600.0, t_cola=1800.0)
    A = np.zeros((11, 11), dtype=float)
    A[5, 5] = 0.1

    # Depósito temprano (t = 600 s) vs tardío (t = 7100 s, justo antes de h_fin = 7200 s)
    res_temprano = simular_concentracion(
        shape=A.shape, aportes_por_paso={60: A}, params=params, t_ini=0.0, t_fin=7200.0
    )
    res_tardio = simular_concentracion(
        shape=A.shape, aportes_por_paso={710: A}, params=params, t_ini=0.0, t_fin=7200.0
    )
    assert res_tardio.t_max == pytest.approx(9000.0)
    # Más del 95 % de la exposición se captura durante la cola de 30 min (~4.3 vidas medias)
    razon = float(res_tardio.E.sum()) / float(res_temprano.E.sum())
    assert razon > 0.95


@pytest.mark.kg("supervivencia_s", "constante_kappa", "exposicion_e", "pruebas_simulador")
def test_supervivencia_y_calibracion_kappa():
    """§14: con E = 0 la supervivencia es 1; con dosis de etiqueta reproduce mortalidad objetivo."""
    E_cero = np.zeros((4, 4), dtype=float)
    s_cero = calcular_supervivencia(E_cero, kappa=10.0)
    assert np.allclose(s_cero, 1.0)

    dosis_etiqueta = 1e-4  # L/m²
    mortalidad_obj = 0.90
    lam = 1.0 / 600.0
    dt = 10.0
    kappa = calibrar_kappa(dosis_etiqueta, mortalidad_objetivo=mortalidad_obj, lam=lam, dt=dt)
    assert kappa > 0.0

    # Simular celda homogénea (frontera cerrada, sin gradiente espacial) con pulso de etiqueta
    params = ParametrosSimulador(
        dx=25.0, D=0.0, dt=dt, lam=lam, t_cola=6000.0, kappa=kappa, frontera="cerrada"
    )
    A = np.full((3, 3), dosis_etiqueta, dtype=float)
    res = simular_concentracion(
        shape=(3, 3), aportes_por_paso={0: A}, params=params, t_ini=0.0, t_fin=0.0
    )
    mortalidad_sim = 1.0 - float(res.s[1, 1])
    assert mortalidad_sim == pytest.approx(mortalidad_obj, abs=1e-3)


@pytest.mark.kg("constante_kappa", "gen_dosis_q")
def test_etiqueta_es_fuente_unica_de_dosis_q_y_kappa():
    from aedesgen.decodificador import LimitesCromosoma
    from aedesgen.interfaz.parametros import ConfiguracionInterfaz
    from aedesgen.simulador import (
        ETIQUETA_OFICIAL,
        KAPPA_ETIQUETA_OFICIAL,
        EtiquetaInsecticida,
    )

    # Etiqueta oficial por defecto: Aqua K-Othrine EW 20 (0.7 L/ha, 50 m -> 3.5 L/km, κ ≈ 54.37)
    assert ETIQUETA_OFICIAL.tasa_l_ha == pytest.approx(0.7)
    assert ETIQUETA_OFICIAL.q_etiqueta_l_km == pytest.approx(3.5)
    assert 50.0 < KAPPA_ETIQUETA_OFICIAL < 60.0

    et = EtiquetaInsecticida(tasa_l_ha=0.3, ancho_franja_m=40.0, mortalidad_etiqueta=0.9)
    # 1 km de calle con franja de 40 m cubre 4 ha -> 0.3 L/ha · 4 ha = 1.2 L/km
    assert et.q_etiqueta_l_km == pytest.approx(1.2)
    assert et.dosis_l_m2 == pytest.approx(0.3 / 10_000.0)
    assert et.q_min == pytest.approx(0.5 * 1.2) and et.q_max == pytest.approx(1.5 * 1.2)

    # κ de la etiqueta: una dosis de etiqueta en una celda aislada produce su mortalidad
    lam, dt = 1.0 / 600.0, 10.0
    p = ParametrosSimulador(dx=25.0, D=0.0, dt=dt, lam=lam, t_cola=6000.0,
                            kappa=et.kappa(lam, dt), frontera="cerrada")
    C0 = np.zeros((3, 3))
    C0[1, 1] = et.dosis_l_m2 / math.exp(-lam * dt)
    res = simular_concentracion((3, 3), None, p, t_ini=0.0, t_fin=0.0, C_inicial=C0)
    assert 1.0 - res.s[1, 1] == pytest.approx(0.9, abs=0.01)

    # Valores por defecto coherentes entre simulador, decodificador e interfaz
    assert ParametrosSimulador().kappa == pytest.approx(KAPPA_ETIQUETA_OFICIAL)
    lim = LimitesCromosoma(xmin=0.0, xmax=1.0, ymin=0.0, ymax=1.0)
    assert (lim.q_min, lim.q_max) == pytest.approx((ETIQUETA_OFICIAL.q_min, ETIQUETA_OFICIAL.q_max))
    cfg = ConfiguracionInterfaz(dt=20.0, dx=50.0)
    assert cfg.a_parametros_simulador().kappa == pytest.approx(cfg.etiqueta().kappa(cfg.lam, 20.0))
    assert cfg.a_limites_cromosoma(
        __import__("aedesgen.datos", fromlist=["RejillaEspacial"]).RejillaEspacial.desde_limites(0, 0, 100, 100, 50)
    ).q_max == pytest.approx(cfg.q_max)


def test_difusion_derivada_de_la_franja_es_estable_y_cubre_media_franja():
    from aedesgen.simulador import D_ETIQUETA_OFICIAL, difusion_desde_franja

    lam = 1.0 / 600.0
    D = difusion_desde_franja(50.0, lam)
    assert D == pytest.approx(D_ETIQUETA_OFICIAL)
    assert D == pytest.approx(50.0**2 * lam / (16.0 * math.log(2.0)))
    # En una vida media la semianchura √(4·D·t½) es media franja (25 m)
    t_mitad = math.log(2.0) / lam
    assert math.sqrt(4.0 * D * t_mitad) == pytest.approx(25.0)
    # El paso explícito sigue siendo estable con dx = 25 m y dt = 10 s
    assert ParametrosSimulador().r <= 0.25
    assert ParametrosSimulador().D == pytest.approx(D)
    with pytest.raises(ValueError):
        difusion_desde_franja(0.0, lam)


@pytest.mark.kg("horizonte_simulacion", "exposicion_e")
def test_perfil_actividad_crepuscular_hace_relevante_la_hora():
    """Con perfil crepuscular (NOM-032), fumigar cerca de las 18:15 produce más exposición que a las 17:00."""
    from aedesgen.simulador import factor_actividad_crepuscular

    assert factor_actividad_crepuscular(18.25 * 3600.0) == pytest.approx(1.0)
    assert factor_actividad_crepuscular(17.0 * 3600.0) < 0.5

    params = ParametrosSimulador(
        dx=25.0, dt=10.0, t_cola=600.0, usar_actividad_crepuscular=True
    )
    A = np.zeros((5, 5), dtype=float)
    A[2, 2] = 1e-4

    res_temprano = simular_concentracion(
        (5, 5), {0: A}, params, t_ini=17.0 * 3600.0, t_fin=17.0 * 3600.0 + 300.0
    )
    res_pico = simular_concentracion(
        (5, 5), {0: A}, params, t_ini=18.15 * 3600.0, t_fin=18.15 * 3600.0 + 300.0
    )
    assert float(res_pico.E.sum()) > 1.5 * float(res_temprano.E.sum())
