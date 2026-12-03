"""Protocolos de validación de robustez (10 semillas) y análisis de sensibilidad (§14)."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Sequence

import numpy as np

from aedesgen.ag.algoritmo import ParametrosAG, ResultadoAG, ejecutar_ag
from aedesgen.aptitud.evaluacion import EvaluacionObjetivos, ParametrosAptitud
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import LimitesCromosoma
from aedesgen.simulador.concentracion import ParametrosSimulador


@dataclass
class ResultadoRobustez:
    """Resumen estadístico de múltiples corridas independientes del AG (§14)."""

    semillas: list[int]
    mejores_f: list[float]
    media_f: float
    desviacion_f: float
    corridas: list[ResultadoAG]


@dataclass
class ResultadoSensibilidad:
    """Respuesta del AG ante variaciones de un parámetro supuesto (w, κ o λ) (§14)."""

    parametro: str
    etiquetas: list[str]
    mejores_f: list[float]
    evaluaciones: list[EvaluacionObjetivos]


def ejecutar_validacion_robustez(
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    params_ag: ParametrosAG | None = None,
    semillas: Sequence[int] = tuple(range(10)),
) -> ResultadoRobustez:
    """Ejecuta el AG con múltiples semillas independientes y reporta media y desviación de f*."""
    if not semillas:
        raise ValueError("Se requiere al menos una semilla.")
    base = params_ag or ParametrosAG()
    corridas: list[ResultadoAG] = []
    mejores_f: list[float] = []

    for s in semillas:
        cfg = replace(base, semilla=int(s))
        res = ejecutar_ag(escenario, limites, params_sim, params_apt, cfg)
        corridas.append(res)
        mejores_f.append(res.mejor_eval.f)

    arr = np.asarray(mejores_f, dtype=float)
    return ResultadoRobustez(
        semillas=[int(s) for s in semillas],
        mejores_f=mejores_f,
        media_f=float(np.mean(arr)),
        desviacion_f=float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
        corridas=corridas,
    )


def ejecutar_analisis_sensibilidad(
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    params_ag: ParametrosAG | None = None,
    factores_kappa: Sequence[float] = (0.5, 1.0, 1.5),
    factores_lambda: Sequence[float] = (0.5, 1.0, 1.5),
    variantes_pesos: Sequence[tuple[float, float, float, float]] | None = None,
) -> list[ResultadoSensibilidad]:
    """Evalúa cómo cambian las rutas y la aptitud al variar κ, λ y los pesos w (§14)."""
    base_ag = params_ag or ParametrosAG()
    resultados: list[ResultadoSensibilidad] = []

    # 1. Sensibilidad respecto a κ
    et_k, f_k, ev_k = [], [], []
    for fac in factores_kappa:
        p_sim = replace(params_sim, kappa=params_sim.kappa * float(fac))
        res = ejecutar_ag(escenario, limites, p_sim, params_apt, base_ag)
        et_k.append(f"{fac:.2f}×κ")
        f_k.append(res.mejor_eval.f)
        ev_k.append(res.mejor_eval)
    resultados.append(ResultadoSensibilidad("kappa", et_k, f_k, ev_k))

    # 2. Sensibilidad respecto a λ
    et_l, f_l, ev_l = [], [], []
    for fac in factores_lambda:
        p_sim = replace(params_sim, lam=params_sim.lam * float(fac))
        res = ejecutar_ag(escenario, limites, p_sim, params_apt, base_ag)
        et_l.append(f"{fac:.2f}×λ")
        f_l.append(res.mejor_eval.f)
        ev_l.append(res.mejor_eval)
    resultados.append(ResultadoSensibilidad("lambda", et_l, f_l, ev_l))

    # 3. Sensibilidad respecto a pesos w del mapa de riesgo
    pesos_lista = list(variantes_pesos) if variantes_pesos is not None else [
        (0.4, 0.2, 0.3, 0.1),  # base
        (0.6, 0.1, 0.2, 0.1),  # énfasis en río
        (0.2, 0.2, 0.5, 0.1),  # énfasis en población
    ]
    mr = escenario.mapa_riesgo
    capas = (mr.capa_rio, mr.capa_agua, mr.capa_poblacion, mr.capa_criaderos)
    presentes = (
        bool(np.any(mr.capa_rio > 0.0)),
        bool(np.any(mr.capa_agua > 0.0)),
        bool(np.any(mr.capa_poblacion > 0.0)),
        bool(mr.tiene_criaderos and np.any(mr.capa_criaderos > 0.0)),
    )
    et_w, f_w, ev_w = [], [], []
    for w in pesos_lista:
        if any(float(x) < 0.0 for x in w):
            raise ValueError("Todos los pesos deben ser no negativos.")
        if not any(presentes):
            # Escenario sin capas desagregadas (p. ej. respaldo sintético): conservar R actual
            w_ef = mr.pesos_efectivos
            R_nuevo = mr.R.copy()
        else:
            w_activos = [float(wi) if pres else 0.0 for wi, pres in zip(w, presentes)]
            suma_activos = sum(w_activos)
            if suma_activos <= 0.0:
                n_pres = sum(presentes)
                w_ef = tuple((1.0 / n_pres) if pres else 0.0 for pres in presentes)
            else:
                w_ef = tuple(x / suma_activos for x in w_activos)
            R_nuevo = np.clip(
                sum(wi * capa for wi, capa in zip(w_ef, capas)),
                0.0,
                1.0,
            )
            if float(np.sum(R_nuevo)) <= 0.0:
                R_nuevo = mr.R.copy()
        mr_nuevo = replace(mr, R=R_nuevo, pesos_efectivos=w_ef)
        esc_nuevo = replace(escenario, mapa_riesgo=mr_nuevo)
        res = ejecutar_ag(esc_nuevo, limites, params_sim, params_apt, base_ag)
        et_w.append(f"w=({w_ef[0]:.2f},{w_ef[1]:.2f},{w_ef[2]:.2f},{w_ef[3]:.2f})")
        f_w.append(res.mejor_eval.f)
        ev_w.append(res.mejor_eval)
    resultados.append(ResultadoSensibilidad("pesos_w", et_w, f_w, ev_w))

    return resultados
