"""Pruebas unitarias de la Actividad 5: AG, 3 líneas base, robustez y sensibilidad (§12, §14)."""

from __future__ import annotations

import numpy as np
import pytest

from aedesgen.ag import (
    ParametrosAG,
    cruza_blx_alpha,
    ejecutar_ag,
    ejecutar_analisis_sensibilidad,
    ejecutar_validacion_robustez,
    evaluar_linea_base_aleatoria,
    evaluar_linea_base_barrido,
    evaluar_linea_base_orilla_rio,
    inicializar_poblacion,
    mutacion_gaussiana,
    recortar_a_rango,
    seleccion_torneo,
)
from aedesgen.aptitud import ParametrosAptitud
from aedesgen.datos import construir_colonia_prueba_sintetica
from aedesgen.decodificador import LimitesCromosoma
from aedesgen.simulador import ParametrosSimulador


def _setup_rapido():
    esc = construir_colonia_prueba_sintetica(dx=50.0)
    lim = LimitesCromosoma(
        xmin=0.0,
        xmax=400.0,
        ymin=0.0,
        ymax=400.0,
        U=3,
        n=10,
        h_ini=0.0,
        h_fin=600.0,
        q_min=0.5,
        q_max=3.0,
    )
    params_sim = ParametrosSimulador(
        dx=50.0, D=5.0, dt=20.0, lam=1.0 / 600.0, t_cola=120.0, kappa=800.0
    )
    params_apt = ParametrosAptitud(Q_max=40.0, B=15000.0, V_tanque=15.0)
    return esc, lim, params_sim, params_apt


@pytest.mark.kg("poblacion_ag", "seleccion_torneo", "cruza_blx", "mutacion_gaussiana", "recorte_rango")
def test_operadores_ag_basicos_y_recorte_estricto():
    _, lim, _, _ = _setup_rapido()
    rng = np.random.default_rng(7)
    low, high = lim.limites_vectores()

    pob = inicializar_poblacion(lim, n_ind=12, rng=rng)
    assert pob.shape == (12, lim.n_genes)
    assert np.all(pob >= low) and np.all(pob <= high)

    apt = np.linspace(0.1, 0.9, 12)
    # Con k_torneo = 12 siempre gana el máximo (índice 11)
    assert seleccion_torneo(apt, k_torneo=12, rng=rng) == 11
    # Con k_torneo = 3 devuelve un índice válido
    ganador = seleccion_torneo(apt, k_torneo=3, rng=rng)
    assert 0 <= ganador < 12

    h1, h2 = cruza_blx_alpha(pob[0], pob[1], alpha=0.5, rng=rng)
    assert h1.shape == pob[0].shape and h2.shape == pob[1].shape

    mut = mutacion_gaussiana(h1, low, high, prob_mut=1.0, sigma_rel=0.10, rng=rng)
    assert not np.allclose(mut, h1)

    rec = recortar_a_rango(mut, lim)
    assert np.all(rec >= low) and np.all(rec <= high)


@pytest.mark.kg("elitismo", "criterio_paro", "semilla_aleatoria", "poblacion_ag")
def test_ag_reproducibilidad_elitismo_y_paro():
    esc, lim, params_sim, params_apt = _setup_rapido()
    cfg = ParametrosAG(
        poblacion=8,
        k_torneo=3,
        elitismo=2,
        max_generaciones=4,
        paciencia_paro=3,
        semilla=99,
    )
    res1 = ejecutar_ag(esc, lim, params_sim, params_apt, cfg)
    res2 = ejecutar_ag(esc, lim, params_sim, params_apt, cfg)

    # Reproducibilidad exacta con misma semilla
    assert res1.mejor_eval.f == pytest.approx(res2.mejor_eval.f)
    assert np.allclose(res1.mejor_cromosoma, res2.mejor_cromosoma)
    assert len(res1.top3) == 3

    # Elitismo garantiza mejor_f monótonamente no decreciente
    curva = [r.mejor_f for r in res1.historial]
    assert all(curva[i + 1] >= curva[i] - 1e-12 for i in range(len(curva) - 1))

    # Criterio de paro por estancamiento con paciencia=1 detiene antes de max_generaciones=20
    cfg_paro = ParametrosAG(
        poblacion=6, k_torneo=3, elitismo=2, max_generaciones=20, paciencia_paro=1,
        umbral_mejora_rel=10.0, semilla=5,
    )
    res_paro = ejecutar_ag(esc, lim, params_sim, params_apt, cfg_paro)
    assert res_paro.motivo_paro == "estancamiento"
    assert res_paro.generaciones_ejecutadas < 20


@pytest.mark.kg("linea_base_barrido", "linea_base_aleatoria", "linea_base_orilla_rio")
def test_tres_lineas_base_evaluadas_con_misma_aptitud():
    esc, lim, params_sim, params_apt = _setup_rapido()
    lb1 = evaluar_linea_base_barrido(esc, lim, params_sim, params_apt)
    lb2 = evaluar_linea_base_aleatoria(esc, lim, params_sim, params_apt, n_muestras=5, semilla=11)
    lb3 = evaluar_linea_base_orilla_rio(esc, lim, params_sim, params_apt)

    for lb in (lb1, lb2, lb3):
        assert 0.0 <= lb.evaluacion.f <= 1.0
        assert 0.0 <= lb.evaluacion.E_hat <= 1.0
        assert 0.0 <= lb.evaluacion.D <= 1.0
        assert lb.estrategia.n_unidades_activas >= 1


@pytest.mark.kg("validacion_robustez", "semilla_aleatoria")
def test_validacion_robustez_reporta_media_y_desviacion():
    esc, lim, params_sim, params_apt = _setup_rapido()
    cfg = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=2, paciencia_paro=2)
    rob = ejecutar_validacion_robustez(
        esc, lim, params_sim, params_apt, params_ag=cfg, semillas=(1, 2, 3)
    )
    assert rob.semillas == [1, 2, 3]
    assert len(rob.mejores_f) == 3
    assert rob.media_f == pytest.approx(float(np.mean(rob.mejores_f)))
    assert rob.desviacion_f >= 0.0


@pytest.mark.kg("analisis_sensibilidad")
def test_analisis_sensibilidad_kappa_lambda_y_pesos():
    esc, lim, params_sim, params_apt = _setup_rapido()
    cfg = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=2, paciencia_paro=2)
    sens = ejecutar_analisis_sensibilidad(
        esc,
        lim,
        params_sim,
        params_apt,
        params_ag=cfg,
        factores_kappa=(0.5, 1.5),
        factores_lambda=(0.5, 1.5),
        variantes_pesos=((0.6, 0.1, 0.2, 0.1), (0.2, 0.2, 0.5, 0.1)),
    )
    assert [s.parametro for s in sens] == ["kappa", "lambda", "pesos_w"]
    for s in sens:
        assert len(s.mejores_f) == 2
        assert all(0.0 <= f <= 1.0 for f in s.mejores_f)


@pytest.mark.kg("elitismo", "linea_base_aleatoria")
def test_top3_con_rutas_distintas_y_busqueda_aleatoria_con_mismo_presupuesto():
    from aedesgen.ag import firma_rutas

    esc, lim, params_sim, params_apt = _setup_rapido()
    cfg = ParametrosAG(poblacion=10, max_generaciones=5, paciencia_paro=10, semilla=5)
    res = ejecutar_ag(esc, lim, params_sim, params_apt, cfg)

    # Presupuesto de evaluaciones = población × generaciones ejecutadas
    assert res.evaluaciones == cfg.poblacion * res.generaciones_ejecutadas

    # El top 3 son estrategias con rutas distintas, ordenadas por aptitud
    firmas = [firma_rutas(est) for _, _, est, _ in res.top3]
    assert len(res.top3) == 3
    assert len(set(firmas)) == len(firmas)
    fs = [ev.f for _, ev, _, _ in res.top3]
    assert fs == sorted(fs, reverse=True)
    assert res.mejor_eval.f == pytest.approx(max(r.mejor_f for r in res.historial))

    # La búsqueda aleatoria recibe exactamente el mismo número de evaluaciones que el AG
    lb = evaluar_linea_base_aleatoria(esc, lim, params_sim, params_apt, resultado_ag=res)
    assert f"({res.evaluaciones} evaluaciones)" in lb.nombre


@pytest.mark.kg("analisis_sensibilidad")
def test_sensibilidad_pesos_en_tuxtla_real_y_en_escenario_sin_rio():
    from pathlib import Path
    from aedesgen.datos import cargar_escenario_desde_archivo
    from aedesgen.interfaz import ConfiguracionInterfaz

    ruta_grafo = Path("Datos/tuxtla_sabinal.graphml")
    ruta_rio = Path("Datos/tuxtla_sabinal_rio.geojson")
    ruta_csv = Path("Datos/tuxtla_sabinal_focos.csv")

    cfg = ConfiguracionInterfaz(dx=50.0, dt=20.0, t_cola=120.0, U=2, n=15, h_ini_h=17.0, h_fin_h=17.2)
    p_sim = cfg.a_parametros_simulador()
    p_apt = cfg.a_parametros_aptitud()
    p_ag = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=2, paciencia_paro=2, semilla=3)

    # 1) Escenario sin río (todas las capas en cero, respaldo sintético en R): no debe lanzar ValueError
    esc_sin_rio = cargar_escenario_desde_archivo(ruta_grafo, dx=50.0, ruta_rios=None)
    sens_sin = ejecutar_analisis_sensibilidad(
        esc_sin_rio, cfg.a_limites_cromosoma(esc_sin_rio.rejilla), p_sim, p_apt, p_ag,
        factores_kappa=(1.0,), factores_lambda=(1.0,),
        variantes_pesos=((0.4, 0.2, 0.3, 0.1),),
    )
    assert len(sens_sin) == 3 and sens_sin[2].mejores_f[0] >= 0.0

    # 2) Tuxtla real (solo capa_rio + capa_criaderos): renormaliza sobre capas activas sin aplastar R
    esc_tux = cargar_escenario_desde_archivo(
        ruta_grafo, ruta_csv_riesgo=ruta_csv, dx=50.0, ruta_rios=ruta_rio
    )
    sens_tux = ejecutar_analisis_sensibilidad(
        esc_tux, cfg.a_limites_cromosoma(esc_tux.rejilla), p_sim, p_apt, p_ag,
        factores_kappa=(1.0,), factores_lambda=(1.0,),
        variantes_pesos=((0.4, 0.2, 0.3, 0.1), (0.2, 0.2, 0.5, 0.1)),
    )
    # Con (0.4, 0.2, 0.3, 0.1) sobre capas presentes (rio, criaderos) -> w_ef = (0.80, 0.00, 0.00, 0.20)
    assert sens_tux[2].etiquetas[0] == "w=(0.80,0.00,0.00,0.20)"
    assert all(0.0 <= f <= 1.0 for f in sens_tux[2].mejores_f)


def test_resultado_ag_guarda_alternativas_factible_y_que_cumple_meta():
    from dataclasses import replace

    esc, lim, ps, pa = _setup_rapido()
    pag = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=2, paciencia_paro=2)
    res = ejecutar_ag(esc, lim, ps, replace(pa, E_min=0.0), pag)
    assert res.alternativa_factible is not None and res.alternativa_factible[1].factible
    assert res.alternativa_cumple is not None and res.alternativa_cumple[1].cumple_meta
    res_imposible = ejecutar_ag(esc, lim, ps, replace(pa, E_min=1.0), pag)
    assert res_imposible.alternativa_cumple is None


def test_top3_diverso_descarta_planes_casi_iguales():
    from aedesgen.ag import seleccionar_top_diverso

    a = frozenset({1, 2, 3, 4})
    casi_a = frozenset({1, 2, 3, 5})  # Jaccard 0.6 con a
    b = frozenset({7, 8, 9})
    cands = [(0.20, a, 2), (0.19, casi_a, 2), (0.18, b, 2), (0.17, casi_a, 3)]
    idx, diverso = seleccionar_top_diverso(cands, k=3)
    assert idx == [0, 2, 3] and diverso  # el casi igual queda fuera; otro Nu sí entra

    idx2, diverso2 = seleccionar_top_diverso(cands[:2], k=3)
    assert idx2 == [0, 1] and not diverso2  # sin alternativas, se completa y se avisa


def test_ag_reporta_avance_y_se_puede_detener():
    esc, lim, ps, pa = _setup_rapido()
    pag = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=5, paciencia_paro=5)
    vistos = []

    def avance(registro, n_eval):
        vistos.append((registro.generacion, n_eval))
        return registro.generacion < 1  # detener al cerrar la generación 1

    res = ejecutar_ag(esc, lim, ps, pa, pag, al_terminar_generacion=avance)
    assert res.motivo_paro == "detenido"
    assert vistos == [(0, 6), (1, 12)]
    assert res.generaciones_ejecutadas == 2 and len(res.top3) >= 1


def test_reajustar_evaluacion_coincide_con_evaluar_de_nuevo():
    from dataclasses import replace
    from aedesgen.aptitud import evaluar_cromosoma, reajustar_evaluacion

    esc, lim, ps, pa = _setup_rapido()
    pag = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=2, paciencia_paro=2)
    res = ejecutar_ag(esc, lim, ps, pa, pag)
    nuevos = replace(pa, B=2000.0, Q_max=5.0, E_min=0.3)
    for plan in res.planes[:5]:
        directo, _, _ = evaluar_cromosoma(plan.cromosoma, esc, lim, ps, nuevos)
        rapido = reajustar_evaluacion(plan.evaluacion, nuevos)
        assert rapido.f == pytest.approx(directo.f)
        assert rapido.P == pytest.approx(directo.P)
        assert (rapido.factible, rapido.cumple_meta) == (directo.factible, directo.cumple_meta)


def test_analisis_de_escenario_presupuesto_minimo_y_flota_monotona():
    from dataclasses import replace
    from aedesgen.ag import analizar_escenario

    esc, lim, ps, pa = _setup_rapido()
    pag = ParametrosAG(poblacion=8, k_torneo=3, elitismo=2, max_generaciones=3, paciencia_paro=3)
    res = ejecutar_ag(esc, lim, ps, pa, pag)
    a = analizar_escenario(res.planes, replace(pa, E_min=0.0), lim.U, esc)
    # Con meta 0 el más barato que la cumple es el de menor costo sin pasar Q_max
    baratos = [p.evaluacion.K for p in res.planes if p.evaluacion.Q <= pa.Q_max]
    assert a.presupuesto_minimo_meta == pytest.approx(min(baratos))
    # Con más unidades disponibles nunca se cubre menos
    coberturas = [op.evaluacion.E_hat for op in a.por_unidades if op.evaluacion is not None]
    assert coberturas == sorted(coberturas)
    # Meta imposible: no hay presupuesto que alcance
    assert analizar_escenario(res.planes, replace(pa, E_min=1.0), lim.U).presupuesto_minimo_meta is None


@pytest.mark.kg("seleccion_torneo", "cruza_blx", "mutacion_gaussiana", "elitismo")
def test_estrategias_alternativas_ag_seleccion_cruza_mutacion_y_reemplazo():
    """Verifica todas las estrategias configurables por etapa: ruleta/ranking, aritmética/uniforme, uniforme y (μ+λ)."""
    from aedesgen.ag import (
        cruza_aritmetica,
        cruza_uniforme,
        mutacion_uniforme,
        seleccion_ranking,
        seleccion_ruleta,
    )

    esc, lim, params_sim, params_apt = _setup_rapido()
    rng = np.random.default_rng(123)
    low, high = lim.limites_vectores()
    pob = inicializar_poblacion(lim, 8, rng)
    apt = np.array([0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.9])

    # Selección ruleta (también caso borde todo ceros) y ranking
    assert 0 <= seleccion_ruleta(apt, rng) < 8
    assert 0 <= seleccion_ruleta(np.zeros(8), rng) < 8
    assert 0 <= seleccion_ranking(apt, rng) < 8

    # Cruzas aritmética y uniforme
    ha1, ha2 = cruza_aritmetica(pob[0], pob[1], rng)
    assert ha1.shape == pob[0].shape and ha2.shape == pob[1].shape
    hu1, hu2 = cruza_uniforme(pob[0], pob[1], rng)
    assert hu1.shape == pob[0].shape and hu2.shape == pob[1].shape

    # Mutación uniforme
    mu = mutacion_uniforme(pob[0], low, high, prob_mut=1.0, rng=rng)
    assert np.all(mu >= low) and np.all(mu <= high)
    assert not np.allclose(mu, pob[0])

    # Corridas completas con combinaciones alternativas
    combinaciones = [
        ParametrosAG(
            poblacion=6, max_generaciones=3, paciencia_paro=3, semilla=7,
            metodo_seleccion="ruleta", metodo_cruza="aritmetica",
            metodo_mutacion="uniforme", metodo_reemplazo="elitismo", elitismo=1,
        ),
        ParametrosAG(
            poblacion=6, max_generaciones=3, paciencia_paro=3, semilla=7,
            metodo_seleccion="ranking", metodo_cruza="uniforme",
            metodo_mutacion="gaussiana", metodo_reemplazo="mu_mas_lambda",
        ),
    ]
    for cfg in combinaciones:
        res = ejecutar_ag(esc, lim, params_sim, params_apt, cfg)
        assert 0.0 <= res.mejor_eval.f <= 1.0
        assert res.evaluaciones >= cfg.poblacion
