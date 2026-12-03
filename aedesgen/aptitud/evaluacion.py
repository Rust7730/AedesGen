"""Objetivos en competencia, penalización normalizada y función de aptitud (§9, §10, §11)."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math
from typing import Iterable

import numpy as np

from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import (
    EstrategiaDecodificada,
    LimitesCromosoma,
    decodificar_cromosoma,
    riesgo_por_arista,
    rutas_a_aportes_por_paso,
)
from aedesgen.simulador.concentracion import (
    ParametrosSimulador,
    ResultadoSimulacion,
    simular_concentracion,
)


@dataclass(frozen=True)
class ParametrosAptitud:
    """Parámetros de costo, cotas operativas, escalas de referencia y penalización (§9–§11, §15).

    Separación de papeles:
    - ``Q_max``, ``B`` y ``V_tanque`` actúan únicamente como **límites de factibilidad** en ``P``.
    - ``Q_ref`` y ``K_ref`` actúan como **escalas de referencia fijas** para normalizar ``Q`` y
      ``K`` dentro de la función de aptitud ``f``. Así se pueden ajustar los límites operativos
      sin distorsionar la ponderación entre ``Ê``, ``Q``, ``W`` y ``K``.
    """

    c_unidad: float = 1500.0    # MXN por unidad desplegada
    c_km: float = 15.0          # MXN por kilómetro recorrido
    Q_max: float = 25.0         # L máximos de mezcla ULV asignados a la colonia (> 0)
    B: float = 4500.0           # MXN de presupuesto operativo asignado a la colonia (> 0)
    V_tanque: float = 15.0      # L de capacidad del tanque sin recarga por unidad ULV (> 0)
    Q_ref: float = 100.0        # L de referencia fija para normalizar Q en f (> 0)
    K_ref: float | None = None  # MXN de referencia fija para normalizar K en f (None ⇒ 10·c_unidad)
    E_min: float = 0.50         # Meta mínima de riesgo eliminado Ê_min ∈ [0, 1] (50 % por defecto)
    factor_penalizacion: float = 10.0

    def __post_init__(self) -> None:
        if not math.isfinite(self.Q_max) or self.Q_max <= 0.0:
            raise ValueError("Q_max debe ser finito y estrictamente positivo.")
        if not math.isfinite(self.B) or self.B <= 0.0:
            raise ValueError("B (presupuesto) debe ser finito y estrictamente positivo.")
        if not math.isfinite(self.V_tanque) or self.V_tanque <= 0.0:
            raise ValueError("V_tanque debe ser finito y estrictamente positivo.")
        if not math.isfinite(self.Q_ref) or self.Q_ref <= 0.0:
            raise ValueError("Q_ref debe ser finito y estrictamente positivo.")
        if self.K_ref is not None and (not math.isfinite(self.K_ref) or self.K_ref <= 0.0):
            raise ValueError("K_ref debe ser finito y estrictamente positivo.")
        if not math.isfinite(self.E_min) or not (0.0 <= self.E_min <= 1.0):
            raise ValueError("E_min (meta mínima de cobertura) debe ser finito y estar en [0, 1].")
        if (
            not math.isfinite(self.c_unidad)
            or not math.isfinite(self.c_km)
            or self.c_unidad < 0.0
            or self.c_km < 0.0
        ):
            raise ValueError("Los costos c_unidad y c_km deben ser finitos y no negativos.")
        if not math.isfinite(self.factor_penalizacion) or self.factor_penalizacion < 0.0:
            raise ValueError("factor_penalizacion debe ser finito y no negativo.")

    @property
    def k_ref_efectivo(self) -> float:
        """Escala fija de normalización de K en f, siempre desacoplada del límite B.

        Cuando ``K_ref`` es ``None`` usa ``10 · c_unidad`` (15 000 MXN para ``c_unidad = 1 500``),
        o ``1000 · c_km`` si ``c_unidad == 0`` y ``c_km > 0``, o ``1.0`` si ambos costos son cero.
        Así mantiene el desacoplamiento respecto a ``B`` y la invarianza ante cambio de moneda (§14).
        """
        if self.K_ref is not None:
            return float(self.K_ref)
        if self.c_unidad > 0.0:
            return 10.0 * float(self.c_unidad)
        if self.c_km > 0.0:
            return 1000.0 * float(self.c_km)
        return 1.0


@dataclass(frozen=True)
class EvaluacionObjetivos:
    """Métricas de objetivos, violaciones, penalización y aptitud f ∈ [0, 1].

    El desperdicio se denota ``W`` (*waste*) para evitar colisión notacional con el
    coeficiente de difusión ``D`` [m²/s]; la propiedad ``D`` se mantiene como alias de
    compatibilidad hacia atrás.
    """

    E_hat: float
    Q: float
    W: float
    K: float
    P: float
    f: float
    factible: bool
    violacion_tanque: float
    violacion_Q: float
    violacion_K: float
    n_unidades_activas: int
    longitud_total_km: float
    cumple_meta: bool = False

    @property
    def D(self) -> float:
        """Alias de compatibilidad hacia atrás para el desperdicio W."""
        return self.W


@dataclass(frozen=True)
class DiagnosticoPlan:
    """Resumen operativo del plan frente a las restricciones y la meta Ê_min.

    ``evaluacion`` es el plan al que se refiere el mensaje: el de mejor aptitud o, si este no
    cumple, el plan alternativo de la misma corrida que sí cumple (``usa_alternativa``).
    ``limites_alcanzados`` nombra los límites que frenaron la cobertura (Qmax, B, tanque, tiempo).
    """

    estado: str  # "cumple" | "insuficiente" | "infactible"
    factible: bool
    cumple_meta: bool
    mensaje: str
    costo_minimo_operacion: float
    limites_alcanzados: tuple[str, ...] = ()
    usa_alternativa: bool = False
    evaluacion: EvaluacionObjetivos | None = None


# Fracción de un límite a partir de la cual se considera alcanzado
_FRACCION_LIMITE = 0.97


def _formatear_mxn(monto: float) -> str:
    return "$" + f"{round(float(monto)):,}".replace(",", " ")


def limites_alcanzados(
    evaluacion: EvaluacionObjetivos,
    params: ParametrosAptitud,
    estrategia: EstrategiaDecodificada | None = None,
    limites: LimitesCromosoma | None = None,
) -> tuple[str, ...]:
    """Nombra los límites operativos que el plan alcanzó y que impiden cubrir más riesgo.

    - Insecticida: ``Q ≥ 97 % de Qmax``.
    - Presupuesto: lo que queda de ``B`` no alcanza para otra unidad (``B − K < c_unidad``).
    - Tanque: alguna unidad gastó ≥ 97 % de ``V_tanque`` (requiere ``estrategia``).
    - Tiempo: alguna unidad terminó su ruta por duración máxima u horario (requiere ambos).
    """
    nombres: list[str] = []
    if evaluacion.Q >= _FRACCION_LIMITE * params.Q_max:
        nombres.append(f"insecticida Qmax ({params.Q_max:.0f} L)")
    if params.B - evaluacion.K < params.c_unidad:
        nombres.append(f"presupuesto B ({_formatear_mxn(params.B)}): no alcanza otra unidad")
    if estrategia is not None:
        rutas = estrategia.rutas_activas
        llenas = [r for r in rutas if r.litros_totales >= _FRACCION_LIMITE * params.V_tanque]
        if llenas:
            nombres.append(
                f"tanque de {params.V_tanque:.0f} L vacío en {len(llenas)} de {len(rutas)} unidades"
            )
        if limites is not None:
            holgura_s = 120.0  # un tramo típico (~500 m a 15 km/h) ya no cabe
            por_tiempo = []
            for r in rutas:
                t_lim = limites.h_fin
                if limites.duracion_max_ruta_s is not None:
                    t_lim = min(t_lim, r.h_inicio + limites.duracion_max_ruta_s)
                if r.t_fin >= t_lim - holgura_s and r.litros_totales < _FRACCION_LIMITE * params.V_tanque:
                    por_tiempo.append(r)
            if por_tiempo:
                nombres.append(f"tiempo de ruta agotado en {len(por_tiempo)} de {len(rutas)} unidades")
    return tuple(nombres)


def _texto_limites(nombres: tuple[str, ...]) -> str:
    if not nombres:
        return (
            " Ningún límite operativo se alcanzó: el AG equilibró cobertura contra costo e "
            "insecticida; prueba con más población o generaciones."
        )
    return " Límite alcanzado: " + "; ".join(nombres) + "."


def diagnosticar_plan(
    evaluacion: EvaluacionObjetivos,
    params: ParametrosAptitud,
    longitud_ref_unidad_km: float = 5.0,
    estrategia: EstrategiaDecodificada | None = None,
    limites: LimitesCromosoma | None = None,
    alternativa_cumple: tuple[EvaluacionObjetivos, EstrategiaDecodificada | None] | None = None,
    alternativa_factible: tuple[EvaluacionObjetivos, EstrategiaDecodificada | None] | None = None,
) -> DiagnosticoPlan:
    """Clasifica el plan en 'cumple', 'insuficiente' o 'infactible' y genera el aviso al usuario.

    El AG maximiza ``f`` (equilibrio entre cobertura, insecticida, desperdicio y costo), no la
    meta ``Ê_min``. Por eso se revisan también las alternativas de toda la corrida:

    - ``alternativa_cumple``: plan factible de mayor ``f`` que cumple la meta, si existió.
    - ``alternativa_factible``: plan factible de mayor ``f``, si existió.

    Solo se declara *infactible* si ningún plan evaluado respetó los límites, y solo
    *insuficiente* si ningún plan factible evaluado alcanzó la meta.
    """
    long_1u = (
        evaluacion.longitud_total_km / evaluacion.n_unidades_activas
        if evaluacion.n_unidades_activas > 0 and evaluacion.longitud_total_km > 0.0
        else float(longitud_ref_unidad_km)
    )
    costo_min = calcular_costo(1, long_1u, params)
    pct_meta = round(100.0 * params.E_min)

    def _resumen(ev: EvaluacionObjetivos) -> str:
        n_u = ev.n_unidades_activas
        unidad_txt = "unidad cubre" if n_u == 1 else "unidades cubren"
        return (
            f"{n_u} {unidad_txt} {round(100.0 * ev.E_hat)} % del riesgo "
            f"con {_formatear_mxn(ev.K)} y {ev.Q:.1f} L"
        )

    # 1) Cumple con el plan de mejor aptitud
    if evaluacion.factible and evaluacion.E_hat + 1e-12 >= params.E_min:
        return DiagnosticoPlan(
            estado="cumple", factible=True, cumple_meta=True,
            mensaje=f"Plan factible: {_resumen(evaluacion)}.",
            costo_minimo_operacion=costo_min, evaluacion=evaluacion,
        )

    # 2) El de mejor aptitud no cumple, pero otro plan de la corrida sí
    if alternativa_cumple is not None:
        ev_alt, _ = alternativa_cumple
        if ev_alt.factible and ev_alt.E_hat + 1e-12 >= params.E_min:
            msg = (
                f"Plan que cumple la meta ({pct_meta} %): {_resumen(ev_alt)}. "
                f"El plan de mejor aptitud cubre {round(100.0 * evaluacion.E_hat)} % "
                f"pero gasta menos."
            )
            return DiagnosticoPlan(
                estado="cumple", factible=True, cumple_meta=True, mensaje=msg,
                costo_minimo_operacion=costo_min, usa_alternativa=True, evaluacion=ev_alt,
            )

    # 3) Ningún plan cumple: se describe el mejor plan factible y qué límite lo frenó
    ev_plan, est_plan = evaluacion, estrategia
    usa_alt = False
    if not evaluacion.factible and alternativa_factible is not None and alternativa_factible[0].factible:
        ev_plan, est_plan = alternativa_factible
        usa_alt = True

    if ev_plan.factible:
        nombres = limites_alcanzados(ev_plan, params, est_plan, limites)
        msg = (
            f"Meta {pct_meta} % no alcanzada. Mejor ruta encontrada: {_resumen(ev_plan)}."
            + _texto_limites(nombres)
        )
        return DiagnosticoPlan(
            estado="insuficiente", factible=True, cumple_meta=False, mensaje=msg,
            costo_minimo_operacion=costo_min, limites_alcanzados=nombres,
            usa_alternativa=usa_alt, evaluacion=ev_plan,
        )

    # 4) Ningún plan evaluado respetó los límites
    violados = []
    if evaluacion.violacion_K > 0.0:
        violados.append(f"presupuesto B ({_formatear_mxn(params.B)})")
    if evaluacion.violacion_Q > 0.0:
        violados.append(f"insecticida Qmax ({params.Q_max:.0f} L; requiere {evaluacion.Q:.1f} L)")
    if evaluacion.violacion_tanque > 0.0:
        violados.append(f"tanque ({params.V_tanque:.0f} L)")
    msg = (
        "No es posible operar con estos límites. "
        f"Mínimo requerido: 1 unidad, {_formatear_mxn(costo_min)}."
        + (" Se excede: " + "; ".join(violados) + "." if violados else "")
    )
    return DiagnosticoPlan(
        estado="infactible", factible=False, cumple_meta=False, mensaje=msg,
        costo_minimo_operacion=costo_min, limites_alcanzados=tuple(violados),
        evaluacion=evaluacion,
    )


def calcular_riesgo_eliminado(R: np.ndarray, s: np.ndarray) -> float:
    """Calcula Ê = Σ_c R_c·(1 - s_c) / Σ_c R_c ∈ [0, 1] (§9)."""
    suma_R = float(np.sum(R))
    if suma_R <= 0.0:
        raise ValueError("Σ_c R_c debe ser estrictamente positivo.")
    mortalidad = 1.0 - s
    e_hat = float(np.sum(R * mortalidad)) / suma_R
    return float(np.clip(e_hat, 0.0, 1.0))


def calcular_desperdicio(E: np.ndarray, R: np.ndarray, E_fuga: float = 0.0) -> float:
    """Calcula D = [Σ_c E_c·(1 - R_c) + E_fuga] / [Σ_c E_c + E_fuga] ∈ [0, 1] (§7 y §9).

    Si Σ_c E_c + E_fuga == 0 devuelve 0.0 sin división entre cero (§10).
    """
    fuga = max(0.0, float(E_fuga))
    denom = float(np.sum(E)) + fuga
    if denom <= 0.0:
        return 0.0
    numer = float(np.sum(E * (1.0 - R))) + fuga
    return float(np.clip(numer / denom, 0.0, 1.0))


def calcular_costo(
    n_unidades: int,
    longitud_total_km: float,
    params: ParametrosAptitud,
) -> float:
    """Calcula el costo de operación K = N_u·c_unidad + c_km·Σ L_{k,km} [MXN] (§9).

    El insecticida NO entra en K: ya es el objetivo Q. Incluirlo en ambos duplicaba el mismo
    criterio (correlación 0.96 entre Q y K en cromosomas aleatorios).
    """
    return int(n_unidades) * params.c_unidad + params.c_km * float(longitud_total_km)


def calcular_penalizacion(
    litros_por_unidad: Iterable[float],
    Q: float,
    K: float,
    params: ParametrosAptitud,
) -> tuple[float, float, float, float]:
    """Calcula la penalización normalizada adimensional P ∈ (0, 1] (§10 y §11).

    Violaciones relativas (con tolerancia numérica ``1e-12`` para evitar falsas violaciones por
    error de redondeo IEEE-754 al sumar litros de tramos cuando se vacía exactamente el tanque):
    - v_tanque,k = max(0, (q_k·L_{k,km} - V_tanque) / V_tanque)
    - v_Q = max(0, (Q - Q_max) / Q_max)
    - v_K = max(0, (K - B) / B)
    - P = 1 / [1 + 10·(Σ v_tanque,k + v_Q + v_K)]
    """
    _TOL = 1e-12
    v_tanque = sum(
        exceso
        for vol in litros_por_unidad
        if (exceso := (float(vol) - params.V_tanque) / params.V_tanque) > _TOL
    )
    exceso_Q = (float(Q) - params.Q_max) / params.Q_max
    v_Q = exceso_Q if exceso_Q > _TOL else 0.0
    exceso_K = (float(K) - params.B) / params.B
    v_K = exceso_K if exceso_K > _TOL else 0.0
    suma_v = v_tanque + v_Q + v_K
    P = 1.0 / (1.0 + params.factor_penalizacion * suma_v)
    return P, v_tanque, v_Q, v_K


def aptitud_multiplicativa(
    E_hat: float, Q: float, W: float, K: float, P: float, params: ParametrosAptitud
) -> float:
    """f = Ê · 1/(1+Q/Q_ref) · 1/(1+W) · 1/(1+K/K_ref) · P, recortada a [0, 1] (§9 y §10)."""
    f = (
        E_hat
        * (1.0 / (1.0 + Q / params.Q_ref))
        * (1.0 / (1.0 + W))
        * (1.0 / (1.0 + K / params.k_ref_efectivo))
        * P
    )
    return float(np.clip(f, 0.0, 1.0))


def reajustar_evaluacion(
    evaluacion: EvaluacionObjetivos, params: ParametrosAptitud
) -> EvaluacionObjetivos:
    """Recalcula P, f, factibilidad y meta de un plan ya simulado con otros límites.

    Ê, Q, W, K y los km no dependen de ``B``, ``Q_max`` ni ``E_min``, así que un plan evaluado
    se puede volver a juzgar con un presupuesto, un tope de insecticida o una meta distintos
    sin volver a simularlo (análisis «¿qué pasaría si…?»). La violación de tanque se conserva:
    cambiar el tanque sí cambia las rutas y exige volver a correr el AG.
    """
    tol = 1e-12
    exceso_Q = (evaluacion.Q - params.Q_max) / params.Q_max
    v_Q = exceso_Q if exceso_Q > tol else 0.0
    exceso_K = (evaluacion.K - params.B) / params.B
    v_K = exceso_K if exceso_K > tol else 0.0
    v_t = evaluacion.violacion_tanque
    P = 1.0 / (1.0 + params.factor_penalizacion * (v_t + v_Q + v_K))
    factible = v_t == 0.0 and v_Q == 0.0 and v_K == 0.0
    sin_exposicion = evaluacion.f == 0.0 and evaluacion.E_hat == 0.0
    f = 0.0 if sin_exposicion else aptitud_multiplicativa(
        evaluacion.E_hat, evaluacion.Q, evaluacion.W, evaluacion.K, P, params
    )
    return replace(
        evaluacion,
        P=P,
        f=f,
        factible=factible,
        violacion_Q=v_Q,
        violacion_K=v_K,
        cumple_meta=bool(factible and evaluacion.E_hat + 1e-12 >= params.E_min),
    )


def evaluar_objetivos(
    estrategia: EstrategiaDecodificada,
    sim: ResultadoSimulacion,
    R: np.ndarray,
    params: ParametrosAptitud,
) -> EvaluacionObjetivos:
    """Evalúa Ê, Q, D, K, P y la aptitud multiplicativa f ∈ [0, 1] (§9 y §10)."""
    rutas_activas = estrategia.rutas_activas
    n_u = len(rutas_activas)
    long_km = estrategia.longitud_total_km
    Q = estrategia.insecticida_total_l
    K = calcular_costo(n_u, long_km, params)

    litros_por_unidad = [r.litros_totales for r in rutas_activas]
    P, v_tanque, v_Q, v_K = calcular_penalizacion(litros_por_unidad, Q, K, params)
    factible = (v_tanque == 0.0) and (v_Q == 0.0) and (v_K == 0.0)

    exposicion_total = float(np.sum(sim.E)) + max(0.0, float(sim.E_fuga))
    if exposicion_total <= 0.0:
        # Caso borde sin exposición (§10): sin división entre cero
        W = 0.0
        E_hat = 0.0
        f = 0.0
    else:
        E_hat = calcular_riesgo_eliminado(R, sim.s)
        W = calcular_desperdicio(sim.E, R, sim.E_fuga)
        f = aptitud_multiplicativa(E_hat, Q, W, K, P, params)

    cumple_meta = bool(factible and (E_hat + 1e-12 >= params.E_min))
    return EvaluacionObjetivos(
        E_hat=E_hat,
        Q=Q,
        W=W,
        K=K,
        P=P,
        f=f,
        factible=factible,
        violacion_tanque=v_tanque,
        violacion_Q=v_Q,
        violacion_K=v_K,
        n_unidades_activas=n_u,
        longitud_total_km=long_km,
        cumple_meta=cumple_meta,
    )


def evaluar_cromosoma(
    cromosoma: np.ndarray,
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    guardar_historial: bool = False,
) -> tuple[EvaluacionObjetivos, EstrategiaDecodificada, ResultadoSimulacion]:
    """Pipeline completo: cromosoma → decodificación → simulación → objetivos y aptitud."""
    riesgos = riesgo_por_arista(escenario.aristas_celdas, escenario.mapa_riesgo.R)
    estrategia = decodificar_cromosoma(
        cromosoma,
        escenario.grafo,
        limites,
        riesgo_aristas=riesgos,
        v_tanque=params_apt.V_tanque,
    )
    aportes, t_ini = rutas_a_aportes_por_paso(
        estrategia=estrategia,
        aristas_celdas=escenario.aristas_celdas,
        shape=escenario.rejilla.shape,
        dx=escenario.rejilla.dx,
        dt=params_sim.dt,
    )
    sim = simular_concentracion(
        shape=escenario.rejilla.shape,
        aportes_por_paso=aportes,
        params=params_sim,
        t_ini=t_ini,
        t_fin=limites.h_fin,
        guardar_historial=guardar_historial,
    )
    eval_obj = evaluar_objetivos(estrategia, sim, escenario.mapa_riesgo.R, params_apt)
    return eval_obj, estrategia, sim
