"""Algoritmo genético real con torneo, BLX-α, mutación gaussiana, recorte y elitismo (§12)."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from aedesgen.aptitud.evaluacion import (
    EvaluacionObjetivos,
    ParametrosAptitud,
    evaluar_cromosoma,
)
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import EstrategiaDecodificada, LimitesCromosoma
from aedesgen.simulador.concentracion import ParametrosSimulador, ResultadoSimulacion


@dataclass(frozen=True)
class ParametrosAG:
    """Hiperparámetros del algoritmo genético (§12)."""

    poblacion: int = 80
    k_torneo: int = 3
    alpha_blx: float = 0.5
    prob_cruza: float = 0.9
    prob_mutacion: float = 0.05
    sigma_rel: float = 0.10
    elitismo: int = 2
    max_generaciones: int = 150
    paciencia_paro: int = 30
    umbral_mejora_rel: float = 0.001  # 0.1 %
    semilla: int = 42

    def __post_init__(self) -> None:
        if self.poblacion < 2:
            raise ValueError("poblacion debe ser >= 2.")
        if self.k_torneo < 1 or self.k_torneo > self.poblacion:
            raise ValueError("k_torneo debe estar en [1, poblacion].")
        if self.alpha_blx < 0.0:
            raise ValueError("alpha_blx no puede ser negativo.")
        if not (0.0 <= self.prob_cruza <= 1.0):
            raise ValueError("prob_cruza debe estar en [0, 1].")
        if not (0.0 <= self.prob_mutacion <= 1.0):
            raise ValueError("prob_mutacion debe estar en [0, 1].")
        if self.sigma_rel < 0.0:
            raise ValueError("sigma_rel no puede ser negativo.")
        if not (0 <= self.elitismo < self.poblacion):
            raise ValueError("elitismo debe estar en [0, poblacion - 1].")
        if self.max_generaciones < 1 or self.paciencia_paro < 1:
            raise ValueError("max_generaciones y paciencia_paro deben ser >= 1.")


@dataclass
class RegistroGeneracion:
    """Resumen por generación para curva de aptitud y tabla CSV (§13)."""

    generacion: int
    mejor_f: float
    media_f: float
    peor_f: float
    mejor_cromosoma: np.ndarray
    mejor_eval: EvaluacionObjetivos


@dataclass
class ResultadoAG:
    """Resultado completo de una corrida reproducible del algoritmo genético."""

    mejor_cromosoma: np.ndarray
    mejor_eval: EvaluacionObjetivos
    mejor_estrategia: EstrategiaDecodificada
    mejor_sim: ResultadoSimulacion
    top3: list[tuple[np.ndarray, EvaluacionObjetivos, EstrategiaDecodificada, ResultadoSimulacion]]
    historial: list[RegistroGeneracion] = field(default_factory=list)
    generaciones_ejecutadas: int = 0
    motivo_paro: str = ""
    semilla: int = 42
    evaluaciones: int = 0
    # Alternativas de toda la corrida para el diagnóstico frente a la meta Ê_min:
    # plan factible de mayor f que cumple la meta, y plan factible de mayor f (aunque no la cumpla).
    alternativa_cumple: tuple[np.ndarray, EvaluacionObjetivos, EstrategiaDecodificada] | None = None
    alternativa_factible: tuple[np.ndarray, EvaluacionObjetivos, EstrategiaDecodificada] | None = None


def firma_rutas(estrategia: EstrategiaDecodificada) -> tuple:
    """Identifica una estrategia por las calles que recorre cada unidad activa.

    Dos cromosomas con genes distintos pero que se decodifican en las mismas rutas tienen la
    misma firma; así el top 3 compara estrategias reales y no genes (§13).
    """
    return tuple(
        sorted(
            tuple((str(t.u), str(t.v), int(t.key)) for t in ruta.tramos)
            for ruta in estrategia.rutas_activas
        )
    )


def inicializar_poblacion(
    limites: LimitesCromosoma,
    n_ind: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inicializa ``n_ind`` cromosomas de forma uniforme dentro de X."""
    low, high = limites.limites_vectores()
    return rng.uniform(low, high, size=(n_ind, limites.n_genes))


def seleccion_torneo(
    aptitudes: np.ndarray,
    k_torneo: int,
    rng: np.random.Generator,
) -> int:
    """Selecciona el índice del individuo con mayor aptitud f entre ``k_torneo`` candidatos."""
    n = aptitudes.shape[0]
    candidatos = rng.choice(n, size=min(k_torneo, n), replace=False)
    ganador_local = int(np.argmax(aptitudes[candidatos]))
    return int(candidatos[ganador_local])


def cruza_blx_alpha(
    p1: np.ndarray,
    p2: np.ndarray,
    alpha: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Operador de cruza BLX-α para cromosomas reales (§12)."""
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    d = hi - lo
    a = lo - alpha * d
    b = hi + alpha * d
    h1 = rng.uniform(a, b)
    h2 = rng.uniform(a, b)
    return h1, h2


def mutacion_gaussiana(
    x: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    prob_mut: float,
    sigma_rel: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Aplica mutación gaussiana por gen con probabilidad ``prob_mut`` y σ = sigma_rel·rango."""
    hijo = x.copy()
    mascara = rng.random(x.shape) < prob_mut
    if np.any(mascara):
        sigmas = sigma_rel * (high - low)
        ruido = rng.normal(0.0, sigmas[mascara])
        hijo[mascara] += ruido
    return hijo


def recortar_a_rango(x: np.ndarray, limites: LimitesCromosoma) -> np.ndarray:
    """Proyecta un cromosoma al espacio de búsqueda X (incluyendo g ∈ [0, 1 - ε])."""
    return limites.recortar_cromosoma(x)


def ejecutar_ag(
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    params_ag: ParametrosAG | None = None,
    guardar_historial_mejor: bool = False,
) -> ResultadoAG:
    """Ejecuta el algoritmo genético completo con elitismo y criterio de paro (§12)."""
    cfg = params_ag or ParametrosAG()
    rng = np.random.default_rng(cfg.semilla)
    low, high = limites.limites_vectores()

    poblacion = inicializar_poblacion(limites, cfg.poblacion, rng)
    historial: list[RegistroGeneracion] = []

    mejor_ref = -1.0
    sin_mejora = 0
    motivo_paro = "max_generaciones"
    evaluaciones: list[EvaluacionObjetivos] = []
    aptitudes = np.zeros(cfg.poblacion, dtype=float)
    n_evaluaciones = 0
    # Archivo de toda la corrida: mejor cromosoma por firma de rutas (para un top 3 distinto)
    archivo: dict[tuple, tuple[float, np.ndarray]] = {}
    # Mejores alternativas para el diagnóstico (no alteran la búsqueda)
    alt_cumple: tuple[float, np.ndarray] | None = None
    alt_factible: tuple[float, np.ndarray] | None = None

    for gen in range(cfg.max_generaciones):
        evaluaciones = []
        aptitudes = np.empty(cfg.poblacion, dtype=float)
        for i in range(cfg.poblacion):
            ev, est, _ = evaluar_cromosoma(
                poblacion[i], escenario, limites, params_sim, params_apt, guardar_historial=False
            )
            n_evaluaciones += 1
            evaluaciones.append(ev)
            aptitudes[i] = ev.f
            firma = firma_rutas(est)
            previo = archivo.get(firma)
            if previo is None or ev.f > previo[0]:
                archivo[firma] = (ev.f, poblacion[i].copy())
            if ev.factible and (alt_factible is None or ev.f > alt_factible[0]):
                alt_factible = (ev.f, poblacion[i].copy())
            if ev.cumple_meta and (alt_cumple is None or ev.f > alt_cumple[0]):
                alt_cumple = (ev.f, poblacion[i].copy())

        orden = np.argsort(-aptitudes)
        idx_mejor = int(orden[0])
        mejor_f = float(aptitudes[idx_mejor])
        media_f = float(np.mean(aptitudes))
        peor_f = float(np.min(aptitudes))

        historial.append(
            RegistroGeneracion(
                generacion=gen,
                mejor_f=mejor_f,
                media_f=media_f,
                peor_f=peor_f,
                mejor_cromosoma=poblacion[idx_mejor].copy(),
                mejor_eval=evaluaciones[idx_mejor],
            )
        )

        # Criterio de paro por estancamiento (mejora relativa <= umbral durante paciencia_paro)
        if mejor_ref <= 0.0:
            if mejor_f > 0.0:
                mejor_ref = mejor_f
                sin_mejora = 0
            else:
                sin_mejora += 1
        else:
            mejora_rel = (mejor_f - mejor_ref) / mejor_ref
            if mejora_rel > cfg.umbral_mejora_rel:
                mejor_ref = mejor_f
                sin_mejora = 0
            else:
                sin_mejora += 1

        if sin_mejora >= cfg.paciencia_paro:
            motivo_paro = "estancamiento"
            break

        if gen == cfg.max_generaciones - 1:
            break

        # Nueva generación: elitismo + selección torneo + BLX-α + mutación + recorte
        nueva_pob = np.empty_like(poblacion)
        for e in range(cfg.elitismo):
            nueva_pob[e] = poblacion[int(orden[e])].copy()

        cursor = cfg.elitismo
        while cursor < cfg.poblacion:
            i1 = seleccion_torneo(aptitudes, cfg.k_torneo, rng)
            i2 = seleccion_torneo(aptitudes, cfg.k_torneo, rng)
            p1, p2 = poblacion[i1], poblacion[i2]

            if rng.random() < cfg.prob_cruza:
                h1, h2 = cruza_blx_alpha(p1, p2, cfg.alpha_blx, rng)
            else:
                h1, h2 = p1.copy(), p2.copy()

            h1 = recortar_a_rango(
                mutacion_gaussiana(h1, low, high, cfg.prob_mutacion, cfg.sigma_rel, rng),
                limites,
            )
            nueva_pob[cursor] = h1
            cursor += 1

            if cursor < cfg.poblacion:
                h2 = recortar_a_rango(
                    mutacion_gaussiana(h2, low, high, cfg.prob_mutacion, cfg.sigma_rel, rng),
                    limites,
                )
                nueva_pob[cursor] = h2
                cursor += 1

        poblacion = nueva_pob

    # Top 3 de estrategias DISTINTAS (rutas diferentes) entre todo lo evaluado en la corrida
    candidatos = sorted(archivo.values(), key=lambda par: -par[0])[:3]
    top3: list[
        tuple[np.ndarray, EvaluacionObjetivos, EstrategiaDecodificada, ResultadoSimulacion]
    ] = []
    for posicion, (_, cand) in enumerate(candidatos):
        ev, est, sim = evaluar_cromosoma(
            cand,
            escenario,
            limites,
            params_sim,
            params_apt,
            guardar_historial=(guardar_historial_mejor and posicion == 0),
        )
        top3.append((cand, ev, est, sim))

    mejor_crom, mejor_eval, mejor_est, mejor_sim = top3[0]

    def _reevaluar(par: tuple[float, np.ndarray] | None):
        if par is None:
            return None
        ev_a, est_a, _ = evaluar_cromosoma(
            par[1], escenario, limites, params_sim, params_apt, guardar_historial=False
        )
        return (par[1], ev_a, est_a)

    alternativa_cumple = _reevaluar(alt_cumple)
    alternativa_factible = _reevaluar(alt_factible)
    return ResultadoAG(
        mejor_cromosoma=mejor_crom,
        mejor_eval=mejor_eval,
        mejor_estrategia=mejor_est,
        mejor_sim=mejor_sim,
        top3=top3,
        historial=historial,
        generaciones_ejecutadas=len(historial),
        motivo_paro=motivo_paro,
        semilla=cfg.semilla,
        evaluaciones=n_evaluaciones,
        alternativa_cumple=alternativa_cumple,
        alternativa_factible=alternativa_factible,
    )
