"""Análisis «¿qué pasaría si…?» sobre los planes ya evaluados por el AG.

Un plan simulado tiene fijos su cobertura Ê, insecticida Q, desperdicio W, costo K y km.
Lo que cambia con el presupuesto ``B``, el tope de insecticida ``Q_max``, la meta ``E_min`` o
las unidades disponibles es solo si el plan es factible, si cumple la meta y su aptitud ``f``
(vía la penalización P). Por eso estos escenarios se recalculan al instante, sin re-simular:

- mejor plan dentro de los nuevos límites (y diagnóstico cumple / insuficiente / infactible);
- mejor cobertura alcanzable con 1, 2, …, U unidades y su costo;
- presupuesto mínimo para alcanzar la meta (plan más barato que la cumple sin pasar Q_max).

``explorar_flota`` corre el AG con 1, 2, …, U unidades sin tope de presupuesto ni de insecticida
para que haya planes de todos los tamaños de flota en el análisis (la corrida normal se
concentra en los que caben en el presupuesto actual).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Callable, Iterable

from aedesgen.ag.algoritmo import ParametrosAG, PlanEvaluado, ejecutar_ag
from aedesgen.aptitud.evaluacion import (
    DiagnosticoPlan,
    EvaluacionObjetivos,
    ParametrosAptitud,
    diagnosticar_plan,
    reajustar_evaluacion,
)
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import (
    EstrategiaDecodificada,
    LimitesCromosoma,
    decodificar_cromosoma,
    riesgo_por_arista,
)
from aedesgen.simulador.concentracion import ParametrosSimulador


@dataclass(frozen=True)
class OpcionFlota:
    """Mejor plan si hubiera ``n_unidades`` disponibles (máxima cobertura sin pasar Q_max).

    Puede usar menos unidades de las disponibles (``evaluacion.n_unidades_activas``): con más
    camionetas nunca se cubre menos, pero a partir de cierto punto ya no se cubre más.
    """

    n_unidades: int
    plan: PlanEvaluado | None
    evaluacion: EvaluacionObjetivos | None  # ya reajustada a los límites del escenario

    @property
    def cabe_en_presupuesto(self) -> bool:
        return self.evaluacion is not None and self.evaluacion.violacion_K == 0.0


@dataclass(frozen=True)
class AnalisisEscenario:
    params: ParametrosAptitud
    U_max: int
    diagnostico: DiagnosticoPlan | None
    plan_elegido: PlanEvaluado | None
    evaluacion_elegida: EvaluacionObjetivos | None
    por_unidades: list[OpcionFlota]
    plan_meta_minimo: PlanEvaluado | None          # plan más barato que cumple la meta (ignora B)
    evaluacion_meta_minimo: EvaluacionObjetivos | None
    n_planes: int

    @property
    def presupuesto_minimo_meta(self) -> float | None:
        return None if self.evaluacion_meta_minimo is None else self.evaluacion_meta_minimo.K


def decodificar_plan(plan: PlanEvaluado, escenario: EscenarioCiudad, v_tanque: float) -> EstrategiaDecodificada:
    """Rutas del plan (decodificar sin simular es barato)."""
    riesgos = riesgo_por_arista(escenario.aristas_celdas, escenario.mapa_riesgo.R)
    return decodificar_cromosoma(
        plan.cromosoma, escenario.grafo, plan.limites, riesgo_aristas=riesgos, v_tanque=v_tanque
    )


def analizar_escenario(
    planes: Iterable[PlanEvaluado],
    params: ParametrosAptitud,
    U_max: int,
    escenario: EscenarioCiudad | None = None,
) -> AnalisisEscenario:
    """Vuelve a juzgar todos los planes con los límites de ``params`` y hasta ``U_max`` unidades."""
    candidatos = [
        (p, reajustar_evaluacion(p.evaluacion, params))
        for p in planes
        if 1 <= p.evaluacion.n_unidades_activas <= U_max
    ]
    if not candidatos:
        return AnalisisEscenario(params, U_max, None, None, None,
                                 [OpcionFlota(n, None, None) for n in range(1, U_max + 1)], None, None, 0)

    mejor = max(candidatos, key=lambda c: c[1].f)
    factibles = [c for c in candidatos if c[1].factible]
    cumplen = [c for c in factibles if c[1].cumple_meta]
    alt_fact = max(factibles, key=lambda c: c[1].f) if factibles else None
    alt_cumple = max(cumplen, key=lambda c: c[1].f) if cumplen else None

    def _diagnostico(est_plan=None, usa_alt=False):
        return diagnosticar_plan(
            mejor[1],
            params,
            estrategia=None if usa_alt else est_plan,
            limites=mejor[0].limites,
            alternativa_cumple=(alt_cumple[1], None) if alt_cumple else None,
            alternativa_factible=(alt_fact[1], est_plan if usa_alt else None) if alt_fact else None,
        )

    diag = _diagnostico()
    if diag.usa_alternativa:
        elegido = alt_cumple if diag.cumple_meta else alt_fact
    else:
        elegido = mejor
    if escenario is not None and diag.estado == "insuficiente":
        # Con las rutas del plan se pueden nombrar también los límites de tanque y tiempo
        est = decodificar_plan(elegido[0], escenario, params.V_tanque)
        diag = _diagnostico(est, usa_alt=diag.usa_alternativa)

    # Por tamaño de flota disponible: máxima cobertura sin pasar Q_max con hasta n unidades
    # (el presupuesto se informa aparte, para responder «¿cuánto costaría?»)
    por_unidades = []
    for n in range(1, U_max + 1):
        con_n = [c for c in candidatos if c[1].n_unidades_activas <= n and c[1].violacion_Q == 0.0]
        if con_n:
            p_n, ev_n = max(con_n, key=lambda c: (round(c[1].E_hat, 6), -c[1].K))
            por_unidades.append(OpcionFlota(n, p_n, ev_n))
        else:
            por_unidades.append(OpcionFlota(n, None, None))

    # Presupuesto mínimo para la meta: plan más barato con Ê ≥ meta y Q ≤ Q_max
    llegan = [
        c for c in candidatos
        if c[1].E_hat + 1e-12 >= params.E_min and c[1].violacion_Q == 0.0 and c[1].violacion_tanque == 0.0
    ]
    meta_min = min(llegan, key=lambda c: (c[1].K, -c[1].E_hat)) if llegan else None

    return AnalisisEscenario(
        params=params,
        U_max=U_max,
        diagnostico=diag,
        plan_elegido=elegido[0],
        evaluacion_elegida=elegido[1],
        por_unidades=por_unidades,
        plan_meta_minimo=meta_min[0] if meta_min else None,
        evaluacion_meta_minimo=meta_min[1] if meta_min else None,
        n_planes=len(candidatos),
    )


def explorar_flota(
    escenario: EscenarioCiudad,
    limites_base: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    U_max: int,
    params_ag: ParametrosAG | None = None,
    al_avanzar: Callable[[int, int], bool | None] | None = None,
) -> list[PlanEvaluado]:
    """Corre el AG con 1, 2, …, ``U_max`` unidades sin tope de presupuesto ni de insecticida.

    Devuelve todos los planes distintos evaluados. ``al_avanzar(n, U_max)`` se llama al terminar
    cada tamaño de flota; si devuelve ``False`` se detiene la exploración.
    """
    cfg = params_ag or ParametrosAG(poblacion=30, max_generaciones=25, paciencia_paro=8)
    sin_topes = replace(params_apt, B=1e12, Q_max=1e12)
    planes: list[PlanEvaluado] = []
    for n in range(1, U_max + 1):
        lim_n = replace(limites_base, U=n)
        res = ejecutar_ag(escenario, lim_n, params_sim, sin_topes, replace(cfg, semilla=cfg.semilla + n))
        planes.extend(res.planes)
        if al_avanzar is not None and al_avanzar(n, U_max) is False:
            break
    return planes


def costo_por_unidad_adicional(analisis: AnalisisEscenario) -> list[tuple[int, float, float]]:
    """(n, ΔÊ, ΔK) al pasar de n−1 a n unidades, para explicar el rendimiento marginal."""
    salida = []
    previo = None
    for op in analisis.por_unidades:
        if op.evaluacion is None:
            previo = None
            continue
        if previo is not None:
            salida.append((op.n_unidades, op.evaluacion.E_hat - previo.E_hat, op.evaluacion.K - previo.K))
        previo = op.evaluacion
    return salida


__all__ = [
    "AnalisisEscenario",
    "OpcionFlota",
    "analizar_escenario",
    "costo_por_unidad_adicional",
    "decodificar_plan",
    "explorar_flota",
]
