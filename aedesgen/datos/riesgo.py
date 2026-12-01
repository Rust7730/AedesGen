"""Construcción de capas y mapa de riesgo R_c ∈ [0, 1] (§4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import geopandas as gpd
import numpy as np
from shapely import points as shapely_points
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union

from aedesgen.datos.rejilla import RejillaEspacial


@dataclass(frozen=True)
class ParametrosRiesgo:
    """Parámetros configurables del mapa de riesgo (§4 y §15)."""

    ell: float = 150.0
    ell_agua: float | None = None
    ell_criaderos: float | None = None
    pesos: tuple[float, float, float, float] = (0.4, 0.2, 0.3, 0.1)
    usar_p99_poblacion: bool = True

    def __post_init__(self) -> None:
        if self.ell <= 0:
            raise ValueError("La distancia de influencia ℓ debe ser positiva.")
        if self.ell_agua is not None and self.ell_agua <= 0:
            raise ValueError("ℓ_agua debe ser positiva.")
        if self.ell_criaderos is not None and self.ell_criaderos <= 0:
            raise ValueError("ℓ_criaderos debe ser positiva.")
        if len(self.pesos) != 4:
            raise ValueError("pesos debe tener exactamente 4 componentes (río, agua, población, criaderos).")


@dataclass
class MapaRiesgo:
    """Resultado completo del cálculo del mapa de riesgo sobre la rejilla."""

    R: np.ndarray
    capa_rio: np.ndarray
    capa_agua: np.ndarray
    capa_poblacion: np.ndarray
    capa_criaderos: np.ndarray
    mascara_rio: np.ndarray
    pesos_efectivos: tuple[float, float, float, float]
    tiene_criaderos: bool


def normalizar_pesos(
    pesos: tuple[float, float, float, float],
    tiene_criaderos: bool = True,
) -> tuple[float, float, float, float]:
    """Valida y normaliza los pesos w para garantizar Σw = 1.

    Si ``tiene_criaderos`` es False, fija w4 = 0 y renormaliza w1, w2 y w3:
    ``w_i' = w_i / (w1 + w2 + w3)``.
    """
    if len(pesos) != 4:
        raise ValueError("Se requieren exactamente 4 pesos.")
    w = [float(x) for x in pesos]
    if any(x < 0.0 for x in w):
        raise ValueError("Todos los pesos deben ser no negativos.")
    if not tiene_criaderos:
        w[3] = 0.0
    total = sum(w)
    if total <= 0.0:
        raise ValueError("La suma de pesos activos debe ser estrictamente positiva.")
    return (w[0] / total, w[1] / total, w[2] / total, w[3] / total)


def _distancias_centroides(
    rejilla: RejillaEspacial,
    geoms: Iterable[BaseGeometry] | None,
) -> np.ndarray | None:
    if geoms is None:
        return None
    validas = [g for g in geoms if g is not None and not g.is_empty]
    if not validas:
        return None
    union = unary_union(validas)
    X, Y = rejilla.centroides_xy()
    pts = shapely_points(X.ravel(), Y.ravel())
    dists = union.distance(pts)
    return np.asarray(dists, dtype=float).reshape(rejilla.shape)


def calcular_capa_rio(
    rejilla: RejillaEspacial,
    rios: Iterable[BaseGeometry] | None,
    ell: float = 150.0,
) -> np.ndarray:
    """Calcula río_c = exp(-d_c / ℓ) ∈ [0, 1]."""
    if ell <= 0:
        raise ValueError("ℓ debe ser positivo.")
    dists = _distancias_centroides(rejilla, rios)
    if dists is None:
        return np.zeros(rejilla.shape, dtype=float)
    return np.exp(-dists / float(ell))


def calcular_capa_agua(
    rejilla: RejillaEspacial,
    cuerpos_agua: Iterable[BaseGeometry] | None,
    ell_agua: float = 150.0,
) -> np.ndarray:
    """Calcula agua_c = exp(-d_agua,c / ℓ_agua) ∈ [0, 1], con d = 0 si la celda intersecta."""
    if ell_agua <= 0:
        raise ValueError("ℓ_agua debe ser positivo.")
    if cuerpos_agua is None:
        return np.zeros(rejilla.shape, dtype=float)
    validas = [g for g in cuerpos_agua if g is not None and not g.is_empty]
    if not validas:
        return np.zeros(rejilla.shape, dtype=float)
    union = unary_union(validas)
    dists = _distancias_centroides(rejilla, [union])
    assert dists is not None
    # Garantizar d = 0 en cualquier celda cuyo polígono intersecte un cuerpo de agua
    mascara_inter = rejilla.calcular_mascara_rio([union])
    dists = np.where(mascara_inter, 0.0, dists)
    return np.exp(-dists / float(ell_agua))


def calcular_capa_poblacion(
    rejilla: RejillaEspacial,
    manzanas: gpd.GeoDataFrame | None,
    col_poblacion: str = "poblacion",
    usar_p99: bool = True,
) -> np.ndarray:
    """Proyecta población por manzana a la rejilla y normaliza a [0, 1]."""
    valores = np.zeros(rejilla.shape, dtype=float)
    if manzanas is None or len(manzanas) == 0:
        return valores
    if col_poblacion not in manzanas.columns:
        raise ValueError(f"La columna '{col_poblacion}' no existe en el GeoDataFrame de manzanas.")

    for _, fila in manzanas.iterrows():
        geom = fila.geometry
        pob = float(fila[col_poblacion])
        if geom is None or geom.is_empty or pob <= 0.0:
            continue
        area = float(geom.area)
        densidad = pob / area if area > 0.0 else pob
        g_xmin, g_ymin, g_xmax, g_ymax = geom.bounds
        c0 = max(0, int(np.floor((g_xmin - rejilla.xmin) / rejilla.dx)))
        c1 = min(rejilla.nx - 1, int(np.floor((g_xmax - rejilla.xmin) / rejilla.dx)))
        r0 = max(0, int(np.floor((rejilla.ymax - g_ymax) / rejilla.dx)))
        r1 = min(rejilla.ny - 1, int(np.floor((rejilla.ymax - g_ymin) / rejilla.dx)))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                inter = geom.intersection(rejilla.poligono_celda(r, c))
                if not inter.is_empty and inter.area > 0.0:
                    valores[r, c] += densidad * float(inter.area)

    positivos = valores[valores > 0.0]
    if positivos.size == 0:
        return valores
    escala = float(np.percentile(positivos, 99)) if usar_p99 else float(np.max(positivos))
    if escala <= 0.0:
        escala = float(np.max(positivos))
    return np.clip(valores / escala, 0.0, 1.0)


def calcular_capa_criaderos(
    rejilla: RejillaEspacial,
    criaderos: Iterable[BaseGeometry] | None,
    ell_criaderos: float = 150.0,
) -> np.ndarray:
    """Calcula la capa opcional de criaderos ∈ [0, 1] por decaimiento exponencial."""
    if ell_criaderos <= 0:
        raise ValueError("ℓ_criaderos debe ser positivo.")
    dists = _distancias_centroides(rejilla, criaderos)
    if dists is None:
        return np.zeros(rejilla.shape, dtype=float)
    return np.exp(-dists / float(ell_criaderos))


def calcular_mapa_riesgo(
    rejilla: RejillaEspacial,
    rios: Iterable[BaseGeometry] | None,
    cuerpos_agua: Iterable[BaseGeometry] | None,
    manzanas: gpd.GeoDataFrame | None,
    criaderos: Iterable[BaseGeometry] | None = None,
    params: ParametrosRiesgo | None = None,
    col_poblacion: str = "poblacion",
) -> MapaRiesgo:
    """Calcula R_c = w1·río_c + w2·agua_c + w3·población_c + w4·criaderos_c ∈ [0, 1].

    Valida estrictamente Σ_c R_c > 0 al construir el mapa (§4).
    """
    p = params or ParametrosRiesgo()
    ell_agua = p.ell_agua if p.ell_agua is not None else p.ell
    ell_criaderos = p.ell_criaderos if p.ell_criaderos is not None else p.ell

    rios_list = [g for g in (rios or []) if g is not None and not g.is_empty]
    agua_list = [g for g in (cuerpos_agua or []) if g is not None and not g.is_empty]
    criaderos_list = [g for g in (criaderos or []) if g is not None and not g.is_empty]
    tiene_criaderos = len(criaderos_list) > 0

    w1, w2, w3, w4 = normalizar_pesos(p.pesos, tiene_criaderos=tiene_criaderos)

    capa_rio = calcular_capa_rio(rejilla, rios_list, ell=p.ell)
    capa_agua = calcular_capa_agua(rejilla, agua_list, ell_agua=ell_agua)
    capa_poblacion = calcular_capa_poblacion(
        rejilla, manzanas, col_poblacion=col_poblacion, usar_p99=p.usar_p99_poblacion
    )
    capa_criaderos = (
        calcular_capa_criaderos(rejilla, criaderos_list, ell_criaderos=ell_criaderos)
        if tiene_criaderos
        else np.zeros(rejilla.shape, dtype=float)
    )

    R = np.clip(
        w1 * capa_rio + w2 * capa_agua + w3 * capa_poblacion + w4 * capa_criaderos,
        0.0,
        1.0,
    )
    if float(np.sum(R)) <= 0.0:
        raise ValueError("El mapa de riesgo resultante es idénticamente cero (Σ_c R_c = 0).")

    mascara_rio = rejilla.calcular_mascara_rio(rios_list)
    return MapaRiesgo(
        R=R,
        capa_rio=capa_rio,
        capa_agua=capa_agua,
        capa_poblacion=capa_poblacion,
        capa_criaderos=capa_criaderos,
        mascara_rio=mascara_rio,
        pesos_efectivos=(w1, w2, w3, w4),
        tiene_criaderos=tiene_criaderos,
    )
