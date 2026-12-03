"""Simulador 2D de difusión, decaimiento exponencial, exposición y mortalidad (§7 y §8)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Mapping

import numpy as np


def calibrar_kappa(
    dosis_etiqueta_l_m2: float,
    mortalidad_objetivo: float = 0.90,
    lam: float = 1.0 / 600.0,
    dt: float = 10.0,
) -> float:
    """Calibra κ [m²/(L·s)] para que una dosis de etiqueta produzca la mortalidad reportada (§8).

    Considera una celda homogénea que recibe un pulso superficial ``dosis_etiqueta_l_m2`` (L/m²)
    bajo actividad completa del vector (``α(t) = 1.0``, pico crepuscular) y decae como
    ``exp(-λ·t)`` en pasos ``dt``. La exposición acumulada discreta resultante es:
    ``E_ref = dosis_etiqueta_l_m2 · dt / (1 - exp(-λ·dt))``, de donde
    ``κ = -ln(1 - mortalidad_objetivo) / E_ref``.

    SUPUESTO declarado: cuando ``usar_actividad_crepuscular=True``, la mortalidad nominal de
    etiqueta (90 %) corresponde a condiciones óptimas de vuelo en el pico crepuscular (``α = 1``);
    fuera del pico ``α(t) < 1`` reduce la exposición efectiva y por tanto la mortalidad lograda.
    """
    if dosis_etiqueta_l_m2 <= 0.0:
        raise ValueError("dosis_etiqueta_l_m2 debe ser positiva.")
    if not (0.0 < mortalidad_objetivo < 1.0):
        raise ValueError("mortalidad_objetivo debe estar en el intervalo abierto (0, 1).")
    if lam <= 0.0 or dt <= 0.0:
        raise ValueError("lam y dt deben ser positivos.")

    e_ref = dosis_etiqueta_l_m2 * dt / (1.0 - math.exp(-lam * dt))
    return -math.log(1.0 - mortalidad_objetivo) / e_ref


@dataclass(frozen=True)
class EtiquetaInsecticida:
    """Datos de la etiqueta del insecticida: fuente única de la dosis q y de κ (§6 y §8).

    La dosis por kilómetro y la constante de mortalidad κ deben salir de la misma etiqueta;
    si se fijan por separado, el modelo puede volverse trivial (toda ruta mata todo) o inútil.

    Conversiones:
    - Dosis superficial de etiqueta: ``tasa_l_ha / 10 000`` [L/m²].
    - Dosis por kilómetro de calle: una franja de ``ancho_franja_m`` metros a lo largo de
      1 km cubre ``ancho_franja_m / 10`` ha, así que ``q = tasa_l_ha · ancho_franja_m / 10`` [L/km].

    Producto por defecto: **Aqua K-Othrine® EW 20** (deltametrina 2.0 % EW, Envu/Bayer) para
    nebulización espacial ULV contra *Aedes aegypti*. Ficha técnica del fabricante (uso exterior
    en control de vectores): 1 g de deltametrina por hectárea; en ULV montado en vehículo se
    diluye 1:9 y se aplican ``0.5 L/ha`` de mezcla.
    - Tasa de mezcla: ``0.5 L/ha`` (ULV vehicular; 0.5–2 L/ha en otros equipos).
    - Ancho efectivo de franja vehicular ULV: ``50 m`` (``5 ha/km`` ⇒ ``q = 2.5 L/km``).
    - Mortalidad objetivo (supuesto, criterio de eficacia de la NOM-032-SSA2-2014): ``90 %``.
    - El número de registro sanitario en México debe confirmarse con la etiqueta física.
    """

    tasa_l_ha: float = 0.5
    ancho_franja_m: float = 50.0
    mortalidad_etiqueta: float = 0.90
    factor_q_min: float = 0.5
    factor_q_max: float = 1.5
    producto: str = "Aqua K-Othrine EW 20 (Deltametrina 2.0 % EW)"
    registro_cofepris: str = "RSCO-URB-INAC-119-340-337-02"

    def __post_init__(self) -> None:
        if self.tasa_l_ha <= 0.0:
            raise ValueError("tasa_l_ha debe ser positiva.")
        if self.ancho_franja_m <= 0.0:
            raise ValueError("ancho_franja_m debe ser positivo.")
        if not (0.0 < self.mortalidad_etiqueta < 1.0):
            raise ValueError("mortalidad_etiqueta debe estar en el intervalo abierto (0, 1).")
        if not (0.0 <= self.factor_q_min <= self.factor_q_max):
            raise ValueError("Se requiere 0 <= factor_q_min <= factor_q_max.")

    @property
    def dosis_l_m2(self) -> float:
        """Dosis superficial de etiqueta en L/m²."""
        return self.tasa_l_ha / 10_000.0

    @property
    def q_etiqueta_l_km(self) -> float:
        """Dosis de etiqueta expresada por kilómetro de calle recorrida (L/km)."""
        return self.tasa_l_ha * self.ancho_franja_m / 10.0

    @property
    def q_min(self) -> float:
        return self.factor_q_min * self.q_etiqueta_l_km

    @property
    def q_max(self) -> float:
        return self.factor_q_max * self.q_etiqueta_l_km

    def kappa(self, lam: float, dt: float) -> float:
        """κ calibrada con la dosis de esta misma etiqueta (§8)."""
        return calibrar_kappa(self.dosis_l_m2, self.mortalidad_etiqueta, lam=lam, dt=dt)

    def difusion(self, lam: float) -> float:
        """D [m²/s] coherente con el ancho de franja de esta etiqueta (§7)."""
        return difusion_desde_franja(self.ancho_franja_m, lam)


def difusion_desde_franja(ancho_franja_m: float, lam: float) -> float:
    """Coeficiente de difusión D tal que la nube cubre el ancho de franja de la etiqueta.

    En difusión 2D la nube se abre con desviación ``σ = √(2·D·t)``. Se pide que durante una
    vida media ``t½ = ln 2 / λ`` la semianchura ``√(4·D·t½)`` sea igual a media franja:
    ``D = (franja / 2)² / (4·t½) = franja² · λ / (16 · ln 2)``.
    Con franja = 50 m y λ = 1/600 s⁻¹ resulta D ≈ 0.38 m²/s (antes se usaba 5 m²/s, que abría
    la nube ≈ 180 m aunque la dosis se calculaba para 50 m).
    """
    if ancho_franja_m <= 0.0:
        raise ValueError("ancho_franja_m debe ser positivo.")
    if lam <= 0.0:
        raise ValueError("lam debe ser positiva.")
    return ancho_franja_m * ancho_franja_m * lam / (16.0 * math.log(2.0))


ETIQUETA_OFICIAL = EtiquetaInsecticida()
KAPPA_ETIQUETA_OFICIAL = ETIQUETA_OFICIAL.kappa(lam=1.0 / 600.0, dt=10.0)
D_ETIQUETA_OFICIAL = ETIQUETA_OFICIAL.difusion(lam=1.0 / 600.0)
# Alias de compatibilidad hacia atrás
ETIQUETA_SUPUESTA = ETIQUETA_OFICIAL
KAPPA_ETIQUETA_SUPUESTA = KAPPA_ETIQUETA_OFICIAL


def factor_actividad_crepuscular(
    t_s: float,
    t_pico_s: float = 18.25 * 3600.0,
    sigma_s: float = 1800.0,
    alpha_min: float = 0.25,
) -> float:
    """Factor de actividad crepuscular de Aedes aegypti α(t) ∈ [alpha_min, 1.0] (NOM-032-SSA2-2014).

    Modela el pico de actividad de vuelo al atardecer (~18:15 h, donde ``α = 1.0``) recomendado para
    nebulización espacial ULV, de modo que la hora de salida ``h_k`` sea una decisión operativa real
    y no solo duración del recorrido.

    SUPUESTO declarado: ``κ`` se calibra para 90 % de mortalidad en bioensayo / actividad plena
    (``α = 1.0``); al ponderar ``E_ef = Σ α(t)·C^t·Δt``, aplicar fuera del pico produce una
    mortalidad efectiva menor a la nominal de etiqueta.
    """
    z = (float(t_s) - float(t_pico_s)) / float(sigma_s)
    return float(alpha_min + (1.0 - alpha_min) * math.exp(-0.5 * z * z))


@dataclass(frozen=True)
class ParametrosSimulador:
    """Parámetros físicos y numéricos del simulador (§7 y §8).

    Supuesto declarado: ``C_c^t`` representa una **concentración equivalente depositada**
    (modelo de difusión superficial 2D en L/m², no un modelo CFD de gotas suspendidas en el aire).
    """

    dx: float = 25.0
    # D por defecto coherente con la franja de la etiqueta (≈ 0.38 m²/s)
    D: float = D_ETIQUETA_OFICIAL
    dt: float = 10.0
    lam: float = 1.0 / 600.0
    t_cola: float = 1800.0
    # κ por defecto calibrada con la etiqueta oficial Aqua K-Othrine EW 20 (≈ 54.37 m²/(L·s)).
    kappa: float = KAPPA_ETIQUETA_OFICIAL
    frontera: str = "abierta"
    usar_actividad_crepuscular: bool = False
    t_pico_actividad_s: float = 18.25 * 3600.0  # 18:15 h (atardecer, NOM-032-SSA2-2014)
    sigma_actividad_s: float = 1800.0           # ±30 min
    alpha_actividad_min: float = 0.25

    def __post_init__(self) -> None:
        if self.dx <= 0.0:
            raise ValueError("dx debe ser positivo.")
        if self.D < 0.0:
            raise ValueError("D no puede ser negativo.")
        if self.dt <= 0.0:
            raise ValueError("dt debe ser positivo.")
        if self.lam < 0.0:
            raise ValueError("lam no puede ser negativo.")
        if self.t_cola < 0.0:
            raise ValueError("t_cola no puede ser negativo.")
        if self.kappa < 0.0:
            raise ValueError("kappa no puede ser negativo.")
        if self.frontera not in ("abierta", "cerrada"):
            raise ValueError("frontera debe ser 'abierta' o 'cerrada'.")
        if self.r > 0.25 + 1e-12:
            raise ValueError(
                f"Condición de estabilidad violada: r = D·dt/dx² = {self.r:.4f} > 0.25. "
                "Reduce dt o D, o aumenta dx."
            )

    @property
    def r(self) -> float:
        """Número de difusión adimensional r = D·Δt / Δx²."""
        return self.D * self.dt / (self.dx * self.dx)

    @property
    def vida_media_s(self) -> float:
        """Vida media del insecticida en segundos: ln(2) / λ."""
        if self.lam == 0.0:
            return math.inf
        return math.log(2.0) / self.lam


@dataclass
class ResultadoSimulacion:
    """Salida de una corrida del simulador de concentración."""

    C_final: np.ndarray
    E: np.ndarray
    E_fuga: float
    s: np.ndarray
    n_pasos: int
    t_ini: float
    t_max: float
    tiempos_muestreo: list[float] = field(default_factory=list)
    historial_C: list[np.ndarray] = field(default_factory=list)


def deposito_a_aporte(litros: float, dx: float) -> float:
    """Convierte volumen depositado ΔV (L) en aporte superficial A = ΔV / Δx² (L/m²)."""
    if dx <= 0.0:
        raise ValueError("dx debe ser positivo.")
    if litros < 0.0:
        raise ValueError("litros no puede ser negativo.")
    return float(litros) / (dx * dx)


def paso_difusion(
    C: np.ndarray,
    r: float,
    lam: float,
    dt: float,
    A: np.ndarray | None = None,
    frontera: str = "abierta",
) -> tuple[np.ndarray, float]:
    """Ejecuta un paso temporal Δt de difusión 2D + decaimiento multiplicativo + aporte (§7).

    Ecuación:
        C^{t+1} = [ C^t + r · (Σ_vecinas C^t - 4 · C^t) ] · exp(-λ · Δt) + A^t

    Devuelve ``(C_siguiente, F_borde)``, donde ``F_borde`` es la concentración fugada por
    el perímetro en este paso (0.0 si ``frontera == 'cerrada'``).
    """
    if r < 0.0 or r > 0.25 + 1e-12:
        raise ValueError(f"r debe estar en [0, 0.25]; se recibió {r}.")
    if frontera not in ("abierta", "cerrada"):
        raise ValueError("frontera debe ser 'abierta' o 'cerrada'.")

    decay = math.exp(-lam * dt)

    if frontera == "abierta":
        up = np.zeros_like(C)
        dn = np.zeros_like(C)
        lt = np.zeros_like(C)
        rt = np.zeros_like(C)
        up[1:, :] = C[:-1, :]
        dn[:-1, :] = C[1:, :]
        lt[:, 1:] = C[:, :-1]
        rt[:, :-1] = C[:, 1:]
        laplaciano = up + dn + lt + rt - 4.0 * C
        # Las celdas de esquina tienen m_ext = 2 (se suman en fila borde y columna borde)
        fuga_borde = float(
            r * decay * (C[0, :].sum() + C[-1, :].sum() + C[:, 0].sum() + C[:, -1].sum())
        )
    else:
        padded = np.pad(C, pad_width=1, mode="edge")
        laplaciano = (
            padded[:-2, 1:-1]
            + padded[2:, 1:-1]
            + padded[1:-1, :-2]
            + padded[1:-1, 2:]
            - 4.0 * C
        )
        fuga_borde = 0.0

    C_next = (C + r * laplaciano) * decay
    if A is not None:
        C_next = C_next + A
    return C_next, fuga_borde


def calcular_supervivencia(E: np.ndarray, kappa: float) -> np.ndarray:
    """Calcula la fracción de mosquitos que sobrevive en cada celda: s_c = exp(-κ · E_c) (§8)."""
    if kappa < 0.0:
        raise ValueError("kappa no puede ser negativo.")
    return np.exp(-kappa * E)


def simular_concentracion(
    shape: tuple[int, int],
    aportes_por_paso: Mapping[int, np.ndarray] | None,
    params: ParametrosSimulador,
    t_ini: float = 0.0,
    t_fin: float = 7200.0,
    C_inicial: np.ndarray | None = None,
    guardar_historial: bool = False,
    paso_muestreo_s: float = 60.0,
) -> ResultadoSimulacion:
    """Simula difusión, decaimiento, exposición acumulada E_c y supervivencia s_c (§7 y §8).

    El horizonte temporal corre desde ``t_ini`` hasta ``t_max = t_fin + params.t_cola``.
    """
    if t_fin < t_ini:
        raise ValueError("t_fin debe ser mayor o igual a t_ini.")

    t_max = t_fin + params.t_cola
    n_pasos = max(1, int(math.ceil((t_max - t_ini) / params.dt)))

    C = (
        np.array(C_inicial, dtype=float, copy=True)
        if C_inicial is not None
        else np.zeros(shape, dtype=float)
    )
    if C.shape != shape:
        raise ValueError(f"C_inicial tiene forma {C.shape}, se esperaba {shape}.")

    E = np.zeros(shape, dtype=float)
    E_fuga = 0.0
    r = params.r
    cada_n = max(1, int(round(paso_muestreo_s / params.dt)))

    tiempos_muestreo: list[float] = []
    historial_C: list[np.ndarray] = []

    aportes = aportes_por_paso or {}
    for paso in range(n_pasos):
        A = aportes.get(paso)
        C, fuga_borde = paso_difusion(
            C=C,
            r=r,
            lam=params.lam,
            dt=params.dt,
            A=A,
            frontera=params.frontera,
        )
        t_actual = t_ini + (paso + 0.5) * params.dt
        alpha_t = (
            factor_actividad_crepuscular(
                t_actual,
                t_pico_s=params.t_pico_actividad_s,
                sigma_s=params.sigma_actividad_s,
                alpha_min=params.alpha_actividad_min,
            )
            if params.usar_actividad_crepuscular
            else 1.0
        )
        E += (alpha_t * C) * params.dt
        E_fuga += (alpha_t * fuga_borde) * params.dt
        if guardar_historial and (paso % cada_n == 0 or paso == n_pasos - 1):
            tiempos_muestreo.append(t_ini + (paso + 1) * params.dt)
            historial_C.append(C.copy())

    s = calcular_supervivencia(E, params.kappa)
    return ResultadoSimulacion(
        C_final=C,
        E=E,
        E_fuga=E_fuga,
        s=s,
        n_pasos=n_pasos,
        t_ini=t_ini,
        t_max=t_max,
        tiempos_muestreo=tiempos_muestreo,
        historial_C=historial_C,
    )
