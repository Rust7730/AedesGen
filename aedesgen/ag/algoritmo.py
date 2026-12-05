"""Algoritmo genético real con torneo, BLX-α, mutación gaussiana, recorte y elitismo (§12)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from aedesgen.aptitud.evaluacion import (
    EvaluacionObjetivos,
    ParametrosAptitud,
    evaluar_cromosoma,
)
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import EstrategiaDecodificada, LimitesCromosoma
from aedesgen.simulador.concentracion import ParametrosSimulador, ResultadoSimulacion


ESTRATEGIAS_SELECCION = ("torneo", "ruleta", "ranking")
ESTRATEGIAS_CRUZA = ("blx", "aritmetica", "uniforme")
ESTRATEGIAS_MUTACION = ("gaussiana", "uniforme")
ESTRATEGIAS_REEMPLAZO = ("elitismo", "mu_mas_lambda")


@dataclass(frozen=True)
class ParametrosAG:
    """Hiperparámetros y estrategias configurables del algoritmo genético (§12)."""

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
    metodo_seleccion: str = "torneo"
    metodo_cruza: str = "blx"
    metodo_mutacion: str = "gaussiana"
    metodo_reemplazo: str = "elitismo"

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
        if self.metodo_seleccion not in ESTRATEGIAS_SELECCION:
            raise ValueError(f"metodo_seleccion inválido: {self.metodo_seleccion}")
        if self.metodo_cruza not in ESTRATEGIAS_CRUZA:
            raise ValueError(f"metodo_cruza inválido: {self.metodo_cruza}")
        if self.metodo_mutacion not in ESTRATEGIAS_MUTACION:
            raise ValueError(f"metodo_mutacion inválido: {self.metodo_mutacion}")
        if self.metodo_reemplazo not in ESTRATEGIAS_REEMPLAZO:
            raise ValueError(f"metodo_reemplazo inválido: {self.metodo_reemplazo}")


@dataclass
class RegistroGeneracion:
    """Resumen por generación para curva de aptitud y tabla CSV (§13)."""

    generacion: int
    mejor_f: float
    media_f: float
    peor_f: float
    mejor_cromosoma: np.ndarray
    mejor_eval: EvaluacionObjetivos


@dataclass(frozen=True)
class PlanEvaluado:
    """Un plan distinto evaluado en la corrida (el mejor cromosoma de cada conjunto de rutas)."""

    cromosoma: np.ndarray
    evaluacion: EvaluacionObjetivos
    limites: LimitesCromosoma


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
    # True si las 3 estrategias del top cumplen el criterio de diversidad (ver seleccionar_top_diverso)
    top3_diverso: bool = True
    # Todos los planes distintos evaluados (para el análisis «¿qué pasaría si…?» sin re-simular)
    planes: list[PlanEvaluado] = field(default_factory=list)


# Dos planes se consideran el mismo si comparten más de este porcentaje de calles fumigadas
SIMILITUD_MAX_TOP3 = 0.5


def calles_fumigadas(estrategia: EstrategiaDecodificada) -> frozenset:
    """Conjunto de calles (sin sentido) que la estrategia fumiga."""
    return frozenset(
        frozenset((t.u, t.v)) for ruta in estrategia.rutas_activas for t in ruta.tramos if t.rocia
    )


def similitud_jaccard(a: frozenset, b: frozenset) -> float:
    """|A ∩ B| / |A ∪ B| ∈ [0, 1]; dos conjuntos vacíos son idénticos (1.0)."""
    union = len(a | b)
    return 1.0 if union == 0 else len(a & b) / union


def seleccionar_top_diverso(
    candidatos: list[tuple[float, frozenset, int]],
    k: int = 3,
    similitud_max: float = SIMILITUD_MAX_TOP3,
) -> tuple[list[int], bool]:
    """Elige ``k`` índices de ``candidatos`` (ya ordenados por f descendente) que sean distintos.

    Cada candidato es ``(f, calles_fumigadas, n_unidades)``. Uno nuevo entra al top si, contra
    cada elegido, usa otro número de unidades o comparte a lo más ``similitud_max`` de las calles
    fumigadas (Jaccard). Si no hay suficientes planes distintos, se completa con los siguientes
    mejores y se devuelve ``diverso=False``.
    """
    elegidos: list[int] = []
    for i, (_, calles, n_u) in enumerate(candidatos):
        if len(elegidos) == k:
            break
        distinto = all(
            n_u != candidatos[j][2] or similitud_jaccard(calles, candidatos[j][1]) <= similitud_max
            for j in elegidos
        )
        if distinto:
            elegidos.append(i)
    diverso = len(elegidos) == min(k, len(candidatos))
    for i in range(len(candidatos)):
        if len(elegidos) >= k:
            break
        if i not in elegidos:
            elegidos.append(i)
    return elegidos, diverso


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


def seleccion_ruleta(
    aptitudes: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Selección proporcional por ruleta; si todas las aptitudes son 0 usa distribución uniforme."""
    pesos = np.maximum(aptitudes, 0.0)
    total = float(np.sum(pesos))
    if total <= 0.0:
        return int(rng.integers(0, aptitudes.shape[0]))
    probs = pesos / total
    return int(rng.choice(aptitudes.shape[0], p=probs))


def seleccion_ranking(
    aptitudes: np.ndarray,
    rng: np.random.Generator,
) -> int:
    """Selección por rango lineal (inmune a escala de f y sin presión extrema)."""
    n = aptitudes.shape[0]
    orden_asc = np.argsort(aptitudes)
    pesos = np.empty(n, dtype=float)
    pesos[orden_asc] = np.arange(1, n + 1, dtype=float)
    probs = pesos / float(np.sum(pesos))
    return int(rng.choice(n, p=probs))


def seleccionar_padre(
    aptitudes: np.ndarray,
    cfg: ParametrosAG,
    rng: np.random.Generator,
) -> int:
    if cfg.metodo_seleccion == "torneo":
        return seleccion_torneo(aptitudes, cfg.k_torneo, rng)
    if cfg.metodo_seleccion == "ruleta":
        return seleccion_ruleta(aptitudes, rng)
    return seleccion_ranking(aptitudes, rng)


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


def cruza_aritmetica(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Cruza aritmética convexa: combinación lineal aleatoria γ·p1 + (1 − γ)·p2."""
    gamma = float(rng.uniform(0.0, 1.0))
    h1 = gamma * p1 + (1.0 - gamma) * p2
    h2 = (1.0 - gamma) * p1 + gamma * p2
    return h1, h2


def cruza_uniforme(
    p1: np.ndarray,
    p2: np.ndarray,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Cruza uniforme por gen: intercambia cada gen con probabilidad 0.5."""
    mascara = rng.random(p1.shape) < 0.5
    h1 = np.where(mascara, p1, p2)
    h2 = np.where(mascara, p2, p1)
    return h1, h2


def cruzar_padres(
    p1: np.ndarray,
    p2: np.ndarray,
    cfg: ParametrosAG,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    if cfg.metodo_cruza == "blx":
        return cruza_blx_alpha(p1, p2, cfg.alpha_blx, rng)
    if cfg.metodo_cruza == "aritmetica":
        return cruza_aritmetica(p1, p2, rng)
    return cruza_uniforme(p1, p2, rng)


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


def mutacion_uniforme(
    x: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    prob_mut: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Aplica mutación uniforme por gen: reemplaza genes mutados por U[low, high]."""
    hijo = x.copy()
    mascara = rng.random(x.shape) < prob_mut
    if np.any(mascara):
        hijo[mascara] = rng.uniform(low[mascara], high[mascara])
    return hijo


def mutar_individuo(
    x: np.ndarray,
    low: np.ndarray,
    high: np.ndarray,
    cfg: ParametrosAG,
    rng: np.random.Generator,
) -> np.ndarray:
    if cfg.metodo_mutacion == "gaussiana":
        return mutacion_gaussiana(x, low, high, cfg.prob_mutacion, cfg.sigma_rel, rng)
    return mutacion_uniforme(x, low, high, cfg.prob_mutacion, rng)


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
    al_terminar_generacion: Callable[[RegistroGeneracion, int], bool | None] | None = None,
) -> ResultadoAG:
    """Ejecuta el algoritmo genético completo con elitismo y criterio de paro (§12).

    ``al_terminar_generacion(registro, n_evaluaciones)`` se llama al cerrar cada generación
    (p. ej. para una barra de avance); si devuelve ``False`` la corrida se detiene y se
    entrega lo mejor encontrado hasta ese momento (``motivo_paro = "detenido"``).
    """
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
    # Valor: (f, cromosoma, calles fumigadas, n.º de unidades activas) para el top 3 diverso
    archivo: dict[tuple, tuple[float, np.ndarray, frozenset, int, EvaluacionObjetivos]] = {}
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
                archivo[firma] = (
                    ev.f, poblacion[i].copy(), calles_fumigadas(est), len(est.rutas_activas), ev
                )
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

        if al_terminar_generacion is not None:
            if al_terminar_generacion(historial[-1], n_evaluaciones) is False:
                motivo_paro = "detenido"
                break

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

        # Nueva generación con estrategias configurables de selección, cruza, mutación y reemplazo
        def _generar_hijos(cantidad: int) -> np.ndarray:
            hijos = np.empty((cantidad, limites.n_genes), dtype=float)
            pos = 0
            while pos < cantidad:
                i1 = seleccionar_padre(aptitudes, cfg, rng)
                i2 = seleccionar_padre(aptitudes, cfg, rng)
                p1, p2 = poblacion[i1], poblacion[i2]

                if rng.random() < cfg.prob_cruza:
                    h1, h2 = cruzar_padres(p1, p2, cfg, rng)
                else:
                    h1, h2 = p1.copy(), p2.copy()

                hijos[pos] = recortar_a_rango(mutar_individuo(h1, low, high, cfg, rng), limites)
                pos += 1
                if pos < cantidad:
                    hijos[pos] = recortar_a_rango(mutar_individuo(h2, low, high, cfg, rng), limites)
                    pos += 1
            return hijos

        if cfg.metodo_reemplazo == "mu_mas_lambda":
            hijos = _generar_hijos(cfg.poblacion)
            apt_hijos = np.empty(cfg.poblacion, dtype=float)
            for j in range(cfg.poblacion):
                ev_h, est_h, _ = evaluar_cromosoma(
                    hijos[j], escenario, limites, params_sim, params_apt, guardar_historial=False
                )
                n_evaluaciones += 1
                apt_hijos[j] = ev_h.f
                firma_h = firma_rutas(est_h)
                previo_h = archivo.get(firma_h)
                if previo_h is None or ev_h.f > previo_h[0]:
                    archivo[firma_h] = (
                        ev_h.f, hijos[j].copy(), calles_fumigadas(est_h), len(est_h.rutas_activas), ev_h
                    )
                if ev_h.factible and (alt_factible is None or ev_h.f > alt_factible[0]):
                    alt_factible = (ev_h.f, hijos[j].copy())
                if ev_h.cumple_meta and (alt_cumple is None or ev_h.f > alt_cumple[0]):
                    alt_cumple = (ev_h.f, hijos[j].copy())
            comb_pob = np.vstack([poblacion, hijos])
            comb_apt = np.concatenate([aptitudes, apt_hijos])
            mejores_idx = np.argsort(-comb_apt)[: cfg.poblacion]
            poblacion = comb_pob[mejores_idx].copy()
        else:
            nueva_pob = np.empty_like(poblacion)
            for e in range(cfg.elitismo):
                nueva_pob[e] = poblacion[int(orden[e])].copy()
            faltantes = cfg.poblacion - cfg.elitismo
            if faltantes > 0:
                nueva_pob[cfg.elitismo :] = _generar_hijos(faltantes)
            poblacion = nueva_pob

    # Top 3 de estrategias DISTINTAS: firma de rutas diferente y, además, otro número de unidades
    # o a lo más 50 % de calles fumigadas en común (seleccionar_top_diverso) entre todo lo evaluado.
    ordenados = sorted(archivo.values(), key=lambda par: -par[0])
    candidatos = [(f_c, calles, n_u) for f_c, _, calles, n_u, _ in ordenados]
    indices, top3_diverso = seleccionar_top_diverso(candidatos, k=3)
    top3: list[
        tuple[np.ndarray, EvaluacionObjetivos, EstrategiaDecodificada, ResultadoSimulacion]
    ] = []
    for posicion, idx_c in enumerate(indices):
        cand = ordenados[idx_c][1]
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
        top3_diverso=top3_diverso,
        planes=[PlanEvaluado(crom, ev_p, limites) for _, crom, _, _, ev_p in ordenados],
    )
