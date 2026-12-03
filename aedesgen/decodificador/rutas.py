"""Cromosoma real de 140 genes y decodificador determinista de rutas (§6 y §11)."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping
import weakref

import networkx as nx
import numpy as np

from aedesgen.simulador.concentracion import ETIQUETA_SUPUESTA, deposito_a_aporte

G_MAX_EXCLUSIVO = float(np.nextafter(1.0, 0.0))


@dataclass(frozen=True)
class LimitesCromosoma:
    """Parámetros estructurales y rangos del espacio de búsqueda X (§6 y §11)."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    U: int = 4
    n: int = 30
    h_ini: float = 17 * 3600.0
    h_fin: float = 19 * 3600.0
    # Rango de dosis derivado de la etiqueta (EtiquetaInsecticida.q_min / q_max)
    q_min: float = ETIQUETA_SUPUESTA.q_min
    q_max: float = ETIQUETA_SUPUESTA.q_max
    v_ms: float = 15.0 / 3.6  # 15 km/h ≈ 4.1667 m/s

    def __post_init__(self) -> None:
        if self.U < 1 or self.n < 1:
            raise ValueError("U y n deben ser enteros >= 1.")
        if self.xmax < self.xmin or self.ymax < self.ymin:
            raise ValueError("Límites espaciales inválidos.")
        if self.h_fin < self.h_ini:
            raise ValueError("h_fin debe ser >= h_ini.")
        if self.q_min < 0.0 or self.q_max < self.q_min:
            raise ValueError("Rango de dosis q inválido.")
        if self.v_ms <= 0.0:
            raise ValueError("La velocidad v_ms debe ser positiva.")

    @property
    def genes_por_unidad(self) -> int:
        return 5 + self.n

    @property
    def n_genes(self) -> int:
        return self.U * self.genes_por_unidad

    def limites_vectores(self) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve vectores (low, high) de longitud n_genes para todo el cromosoma."""
        low = np.empty(self.n_genes, dtype=float)
        high = np.empty(self.n_genes, dtype=float)
        bloque = self.genes_por_unidad
        for k in range(self.U):
            i = k * bloque
            low[i : i + 5] = [0.0, self.xmin, self.ymin, self.h_ini, self.q_min]
            high[i : i + 5] = [1.0, self.xmax, self.ymax, self.h_fin, self.q_max]
            low[i + 5 : i + bloque] = 0.0
            high[i + 5 : i + bloque] = G_MAX_EXCLUSIVO
        return low, high

    def recortar_cromosoma(self, cromosoma: np.ndarray) -> np.ndarray:
        """Recorta cada gen a su rango válido en X (con g ∈ [0, 1 - ε])."""
        x = np.asarray(cromosoma, dtype=float)
        if x.shape != (self.n_genes,):
            raise ValueError(f"Se esperaban {self.n_genes} genes, se recibió forma {x.shape}.")
        low, high = self.limites_vectores()
        return np.clip(x, low, high)


@dataclass(frozen=True)
class TramoRuta:
    """Un tramo de calle recorrido por una unidad."""

    u: Any
    v: Any
    key: int
    longitud_m: float
    longitud_km: float
    t_inicio: float
    t_fin: float
    litros_depositados: float
    nombre_calle: str = ""


@dataclass
class RutaUnidad:
    """Ruta decodificada de una unidad de fumigación."""

    unidad_idx: int
    activa: bool
    nodo_inicio: Any
    h_inicio: float
    t_fin: float
    q_l_km: float
    tramos: list[TramoRuta] = field(default_factory=list)

    @property
    def longitud_total_m(self) -> float:
        return sum(t.longitud_m for t in self.tramos)

    @property
    def longitud_total_km(self) -> float:
        return sum(t.longitud_km for t in self.tramos)

    @property
    def litros_totales(self) -> float:
        return sum(t.litros_depositados for t in self.tramos)


@dataclass
class EstrategiaDecodificada:
    """Conjunto completo de rutas de las unidades activas."""

    rutas: list[RutaUnidad]

    @property
    def rutas_activas(self) -> list[RutaUnidad]:
        return [r for r in self.rutas if r.activa]

    @property
    def n_unidades_activas(self) -> int:
        return len(self.rutas_activas)

    @property
    def longitud_total_km(self) -> float:
        return sum(r.longitud_total_km for r in self.rutas_activas)

    @property
    def insecticida_total_l(self) -> float:
        return sum(r.litros_totales for r in self.rutas_activas)


_INDICE_NODOS: "weakref.WeakKeyDictionary[nx.MultiDiGraph, tuple[int, list[Any], np.ndarray]]" = (
    weakref.WeakKeyDictionary()
)


def _indice_nodos(G: nx.MultiDiGraph) -> tuple[list[Any], np.ndarray]:
    """Precalcula (una vez por grafo) los nodos en orden determinista y sus coordenadas.

    Se reconstruye automáticamente si cambia el número de nodos del grafo.
    """
    cache = _INDICE_NODOS.get(G)
    if cache is not None and cache[0] == G.number_of_nodes():
        return cache[1], cache[2]
    items = sorted(G.nodes(data=True), key=lambda item: str(item[0]))
    if not items:
        raise ValueError("El grafo no tiene nodos.")
    ids = [nid for nid, _ in items]
    xy = np.array([[float(d["x"]), float(d["y"])] for _, d in items], dtype=float)
    _INDICE_NODOS[G] = (G.number_of_nodes(), ids, xy)
    return ids, xy


def esquina_mas_cercana(G: nx.MultiDiGraph, x: float, y: float) -> Any:
    """Devuelve el nodo del grafo más cercano a (x, y) con desempate determinista.

    Usa un índice vectorizado precalculado por grafo (O(N) en NumPy por consulta, sin volver
    a ordenar los nodos). En empate gana el primer nodo en orden ``str(id)``.
    """
    ids, xy = _indice_nodos(G)
    d2 = (xy[:, 0] - x) ** 2 + (xy[:, 1] - y) ** 2
    return ids[int(np.argmin(d2))]


def salidas_permitidas(
    G: nx.MultiDiGraph,
    nodo_actual: Any,
    nodo_anterior: Any | None = None,
) -> list[tuple[Any, Any, int]]:
    """Lista deterministamente las salidas permitidas desde ``nodo_actual`` (§6).

    Respeta sentidos de circulación y excluye regresar inmediatamente a ``nodo_anterior``,
    salvo cuando es la única salida disponible (calle cerrada).
    """
    todas = list(G.out_edges(nodo_actual, keys=True))
    if not todas:
        return []

    def _clave_orden(edge: tuple[Any, Any, int]) -> tuple[float, str, int]:
        u, v, k = edge
        nu, nv = G.nodes[u], G.nodes[v]
        ang = math.atan2(float(nv["y"]) - float(nu["y"]), float(nv["x"]) - float(nu["x"]))
        return (ang, str(v), int(k))

    todas.sort(key=_clave_orden)
    if nodo_anterior is None:
        return todas

    sin_u = [e for e in todas if e[1] != nodo_anterior]
    return sin_u if sin_u else todas


def seleccionar_salida(
    salidas: list[tuple[Any, Any, int]],
    g: float,
) -> tuple[Any, Any, int] | None:
    """Selecciona la salida min(⌊g·m⌋, m - 1); devuelve None si m = 0."""
    m = len(salidas)
    if m == 0:
        return None
    g_safe = min(max(float(g), 0.0), G_MAX_EXCLUSIVO)
    idx = min(int(math.floor(g_safe * m)), m - 1)
    return salidas[idx]


def decodificar_cromosoma(
    cromosoma: np.ndarray,
    G: nx.MultiDiGraph,
    limites: LimitesCromosoma,
) -> EstrategiaDecodificada:
    """Decodifica un cromosoma real de U·(5 + n) genes en rutas válidas sobre G (§6)."""
    x = limites.recortar_cromosoma(cromosoma)
    bloque = limites.genes_por_unidad

    activaciones = [float(x[k * bloque]) for k in range(limites.U)]
    activas = [a >= 0.5 for a in activaciones]
    if not any(activas):
        mejor_k = int(np.argmax(activaciones))
        activas[mejor_k] = True

    rutas: list[RutaUnidad] = []
    for k in range(limites.U):
        i = k * bloque
        xk = float(x[i + 1])
        yk = float(x[i + 2])
        hk = float(x[i + 3])
        qk = float(x[i + 4])
        gs = x[i + 5 : i + bloque]

        nodo_inicio = esquina_mas_cercana(G, xk, yk)
        if not activas[k]:
            rutas.append(
                RutaUnidad(
                    unidad_idx=k,
                    activa=False,
                    nodo_inicio=nodo_inicio,
                    h_inicio=hk,
                    t_fin=hk,
                    q_l_km=qk,
                    tramos=[],
                )
            )
            continue

        tramos: list[TramoRuta] = []
        nodo_actual = nodo_inicio
        nodo_anterior = None
        t_actual = hk

        for j in range(limites.n):
            salidas = salidas_permitidas(G, nodo_actual, nodo_anterior)
            arista = seleccionar_salida(salidas, float(gs[j]))
            if arista is None:
                break  # m = 0: terminación limpia

            u, v, key = arista
            data = G.edges[u, v, key]
            longitud_m = float(data["length"])
            longitud_km = float(data.get("length_km", longitud_m / 1000.0))
            dt_tramo = longitud_m / limites.v_ms

            # Corte estricto de horario (§6): si supera h_fin no se inicia el tramo
            if t_actual + dt_tramo > limites.h_fin + 1e-9:
                break

            t_siguiente = t_actual + dt_tramo
            litros = qk * longitud_km
            nombre = data.get("name", "")
            if isinstance(nombre, list):
                nombre = " / ".join(str(s) for s in nombre)
            tramos.append(
                TramoRuta(
                    u=u,
                    v=v,
                    key=int(key),
                    longitud_m=longitud_m,
                    longitud_km=longitud_km,
                    t_inicio=t_actual,
                    t_fin=t_siguiente,
                    litros_depositados=litros,
                    nombre_calle=str(nombre),
                )
            )
            nodo_anterior = u
            nodo_actual = v
            t_actual = t_siguiente

        rutas.append(
            RutaUnidad(
                unidad_idx=k,
                activa=True,
                nodo_inicio=nodo_inicio,
                h_inicio=hk,
                t_fin=t_actual,
                q_l_km=qk,
                tramos=tramos,
            )
        )

    return EstrategiaDecodificada(rutas=rutas)


def rutas_a_aportes_por_paso(
    estrategia: EstrategiaDecodificada,
    aristas_celdas: Mapping[tuple[Any, Any, int], list[tuple[int, int, float]]],
    shape: tuple[int, int],
    dx: float,
    dt: float,
    t_ini: float | None = None,
) -> tuple[dict[int, np.ndarray], float]:
    """Convierte las rutas decodificadas en aportes superficiales A_c^t (L/m²) por paso Δt.

    Conserva exactamente el balance de masa: Σ_t Σ_c A_c^t · Δx² == Q (insecticida total).
    Devuelve ``(aportes_por_paso, t_ini_efectivo)``.
    """
    activas = estrategia.rutas_activas
    if t_ini is None:
        t_ini_ef = min((r.h_inicio for r in activas), default=0.0)
    else:
        t_ini_ef = float(t_ini)

    aportes: dict[int, np.ndarray] = {}
    for ruta in activas:
        for tramo in ruta.tramos:
            if tramo.litros_depositados <= 0.0:
                continue
            celdas = aristas_celdas.get((tramo.u, tramo.v, tramo.key), [])
            if not celdas:
                continue
            suma_len = sum(lon for _, _, lon in celdas)
            if suma_len <= 0.0:
                continue

            # Ubicar el depósito en el paso correspondiente al punto medio del tramo
            # (o repartirlo proporcionalmente si cruza múltiples pasos Δt).
            paso_ini = max(0, int(math.floor((tramo.t_inicio - t_ini_ef) / dt)))
            paso_fin = max(paso_ini, int(math.floor((max(tramo.t_fin - 1e-9, tramo.t_inicio) - t_ini_ef) / dt)))
            n_pasos_tramo = paso_fin - paso_ini + 1

            for p in range(paso_ini, paso_fin + 1):
                matriz = aportes.get(p)
                if matriz is None:
                    matriz = np.zeros(shape, dtype=float)
                    aportes[p] = matriz
                litros_paso = tramo.litros_depositados / n_pasos_tramo
                for row, col, lon in celdas:
                    litros_celda = litros_paso * (lon / suma_len)
                    matriz[row, col] += deposito_a_aporte(litros_celda, dx=dx)

    return aportes, t_ini_ef
