"""Cromosoma real por preferencias de ruta y decodificador determinista (§6 y §11).

Cada unidad k tiene 9 genes reales:

==========  ==========================  ==============================================
Gen         Rango                       Significado
==========  ==========================  ==============================================
a_k         [0, 1]                      Unidad activa si a_k >= 0.5
x_k, y_k    límites de la zona           Punto de salida (se ajusta a la esquina cercana)
h_k         [h_ini, h_fin]              Hora de salida
q_k         [q_min, q_max] L/km         Dosis por kilómetro rociado (de la etiqueta)
w_r,k       [0, 1]                      Atracción hacia calles con más riesgo
w_e,k       [0, 1]                      Rechazo a repetir calles ya recorridas
θ_k         [0, 2π]                     Dirección preferida de avance
u_k         [0, 1]                      Umbral de riesgo para rociar una calle
==========  ==========================  ==============================================

En cada esquina la unidad toma la salida permitida con mayor puntaje
``ESCALA_RIESGO·w_r·R̄(e) − w_e·visitas(e) + PESO_DIRECCION·cos(ángulo(e) − θ)`` y sigue
avanzando hasta que el siguiente tramo ya no cabe antes de ``h_fin`` (o hasta ``n`` tramos,
que es solo un tope de seguridad). Una calle se rocía solo si su riesgo medio R̄(e) >= u_k;
si no, se recorre como traslado (cuenta tiempo y kilómetros, pero no insecticida).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Mapping
import weakref

import networkx as nx
import numpy as np

from aedesgen.simulador.concentracion import ETIQUETA_SUPUESTA, deposito_a_aporte

G_MAX_EXCLUSIVO = float(np.nextafter(1.0, 0.0))
GENES_POR_UNIDAD = 9
NOMBRES_GENES = ("a", "x", "y", "h", "q", "w_riesgo", "w_evitar", "theta", "umbral")
ESCALA_RIESGO = 3.0   # peso relativo del riesgo frente a repetir calles y a la dirección
PESO_DIRECCION = 0.3  # la dirección preferida solo desempata entre calles parecidas
# Bonificación a la calle pendiente que deja otra calle pendiente para seguir (anticipación de
# un paso): así la unidad barre tramos continuos y no se mete primero a calles «punta» de las que
# solo puede salir regresando por donde vino.
PESO_CONTINUIDAD = 1.0


@dataclass(frozen=True)
class LimitesCromosoma:
    """Parámetros estructurales y rangos del espacio de búsqueda X (§6 y §11)."""

    xmin: float
    xmax: float
    ymin: float
    ymax: float
    U: int = 4
    n: int = 2000  # tope de seguridad de tramos por ruta (la ruta termina por horario)
    h_ini: float = 17 * 3600.0
    h_fin: float = 19 * 3600.0
    duracion_max_ruta_s: float | None = None  # p. ej. 1200 s (20 min) para desacoplar h_k de la duración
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
        return GENES_POR_UNIDAD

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
            low[i : i + bloque] = [0.0, self.xmin, self.ymin, self.h_ini, self.q_min, 0.0, 0.0, 0.0, 0.0]
            high[i : i + bloque] = [1.0, self.xmax, self.ymax, self.h_fin, self.q_max, 1.0, 1.0, 2.0 * math.pi, 1.0]
        return low, high

    def recortar_cromosoma(self, cromosoma: np.ndarray) -> np.ndarray:
        """Recorta cada gen a su rango válido en X."""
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
    rocia: bool = True
    riesgo_medio: float = 0.0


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
    # Por qué terminó: "horario", "tanque", "sin_pendientes" (no queda calle por fumigar
    # alcanzable a tiempo), "sin_salida" o "" (inactiva)
    motivo_fin: str = ""

    @property
    def longitud_total_m(self) -> float:
        return sum(t.longitud_m for t in self.tramos)

    @property
    def longitud_total_km(self) -> float:
        return sum(t.longitud_km for t in self.tramos)

    @property
    def litros_totales(self) -> float:
        return sum(t.litros_depositados for t in self.tramos)

    @property
    def longitud_rociada_km(self) -> float:
        return sum(t.longitud_km for t in self.tramos if t.rocia)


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


def riesgo_por_arista(
    aristas_celdas: Mapping[tuple[Any, Any, int], list[tuple[int, int, float]]],
    R: np.ndarray,
) -> dict[tuple[Any, Any, int], float]:
    """Riesgo medio R̄(e) de cada arista, ponderado por la longitud que cruza cada celda."""
    riesgos: dict[tuple[Any, Any, int], float] = {}
    for arista, celdas in aristas_celdas.items():
        total = sum(lon for _, _, lon in celdas)
        riesgos[arista] = (
            float(sum(R[r, c] * lon for r, c, lon in celdas) / total) if total > 0.0 else 0.0
        )
    return riesgos


def _angulo_arista(G: nx.MultiDiGraph, u: Any, v: Any) -> float:
    nu, nv = G.nodes[u], G.nodes[v]
    return math.atan2(float(nv["y"]) - float(nu["y"]), float(nv["x"]) - float(nu["x"]))


def puntaje_salida(
    G: nx.MultiDiGraph,
    arista: tuple[Any, Any, int],
    riesgo: float,
    visitas: int,
    w_riesgo: float,
    w_evitar: float,
    theta: float,
) -> float:
    """Puntaje de una salida: atracción al riesgo, rechazo a repetir y dirección preferida."""
    u, v, _ = arista
    return (
        ESCALA_RIESGO * w_riesgo * riesgo
        - w_evitar * visitas
        + PESO_DIRECCION * math.cos(_angulo_arista(G, u, v) - theta)
    )


MOTIVOS_FIN = {
    "horario": "se acabó su tiempo de ruta",
    "tanque": "vació el tanque",
    "sin_pendientes": "no quedan calles por fumigar a su alcance",
    "sin_salida": "llegó a una calle sin salida",
}


# Por grafo: lista de calles (inicio, arista, largo) y caminos más cortos por esquina de origen.
# Los grafos no se modifican después de construir el escenario.
_CAMINOS: "weakref.WeakKeyDictionary[nx.MultiDiGraph, tuple[list, dict]]" = weakref.WeakKeyDictionary()


def _datos_caminos(G: nx.MultiDiGraph) -> tuple[list, dict]:
    entrada = _CAMINOS.get(G)
    if entrada is None:
        aristas = [
            (u, (u, v, int(k)), float(d["length"])) for u, v, k, d in G.edges(keys=True, data=True)
        ]
        entrada = (aristas, {})
        _CAMINOS[G] = entrada
    return entrada


def _camino_a_calle_pendiente(
    G: nx.MultiDiGraph,
    origen: Any,
    es_pendiente,
    riesgos: Mapping[tuple[Any, Any, int], float],
    alcance_m: float,
) -> list[tuple[Any, Any, int]] | None:
    """Camino más corto (por calles, respetando sentidos) hasta la calle pendiente más cercana.

    Devuelve las aristas de traslado hasta el inicio de esa calle seguidas de la propia calle
    pendiente, o ``None`` si no hay ninguna alcanzable dentro de ``alcance_m`` metros.
    En empate de distancia elige la calle de mayor riesgo.
    """
    aristas, por_origen = _datos_caminos(G)
    if origen not in por_origen:
        por_origen[origen] = nx.single_source_dijkstra(G, origen, weight="length")
    distancias, caminos = por_origen[origen]
    mejor = None
    for u, e, largo in aristas:
        d = distancias.get(u)
        if d is None or d + largo > alcance_m + 1e-9 or not es_pendiente(e):
            continue
        clave = (round(d, 6), -float(riesgos.get(e, 0.0)), str(e[1]), e[2])
        if mejor is None or clave < mejor[0]:
            mejor = (clave, u, e)
    if mejor is None:
        return None
    _, nodo, e_obj = mejor
    nodos = caminos[nodo]
    camino = []
    for a, b in zip(nodos[:-1], nodos[1:]):
        k = min(G[a][b], key=lambda kk: float(G[a][b][kk]["length"]))
        camino.append((a, b, int(k)))
    camino.append(e_obj)
    return camino


def decodificar_cromosoma(
    cromosoma: np.ndarray,
    G: nx.MultiDiGraph,
    limites: LimitesCromosoma,
    riesgo_aristas: Mapping[tuple[Any, Any, int], float] | None = None,
    v_tanque: float | None = None,
) -> EstrategiaDecodificada:
    """Decodifica un cromosoma de U·9 genes en rutas válidas sobre G (§6).

    - ``riesgo_aristas`` es R̄(e) por arista (ver :func:`riesgo_por_arista`); si no se da,
      todas las calles tienen riesgo 0 y solo se rocían con umbral 0.
    - Una calle ya fumigada (por cualquier unidad) no se vuelve a rociar: si la ruta pasa
      otra vez por ella, ese tramo es traslado. Así no hay doble dosis en la misma jornada.
    - En cada esquina se elige entre las calles **pendientes** (riesgo ≥ umbral y sin fumigar).
      Si no sale ninguna, la unidad toma el camino más corto a la calle pendiente más cercana
      (reparación heurística: no da vueltas por calles ya fumigadas) y, si ninguna es
      alcanzable en el tiempo que le queda, termina su ruta (``motivo_fin``).
    - El conteo de calles visitadas (``visitas_compartidas``) se comparte entre todas las
      unidades activas para coordinar la flota y evitar duplicar fumigación sobre la misma calle.
    - Si se pasa ``v_tanque`` (> 0), cada unidad lleva su inventario de tanque físico y deja
      de rociar (termina la ruta) en cuanto se agota el insecticida disponible.
    """
    x = limites.recortar_cromosoma(cromosoma)
    bloque = limites.genes_por_unidad
    riesgos = riesgo_aristas or {}

    activaciones = [float(x[k * bloque]) for k in range(limites.U)]
    activas = [a >= 0.5 for a in activaciones]
    if not any(activas):
        activas[int(np.argmax(activaciones))] = True

    # Conteo compartido entre unidades activas para coordinar cobertura y evitar duplicación
    visitas_compartidas: dict[frozenset, int] = {}
    # Calles ya fumigadas por cualquier unidad: una segunda pasada solo es traslado (sin doble dosis)
    calles_rociadas: set[frozenset] = set()

    rutas: list[RutaUnidad] = []
    for k in range(limites.U):
        i = k * bloque
        _, xk, yk, hk, qk, w_r, w_e, theta, umbral = (float(v) for v in x[i : i + bloque])

        nodo_inicio = esquina_mas_cercana(G, xk, yk)
        if not activas[k]:
            rutas.append(
                RutaUnidad(unidad_idx=k, activa=False, nodo_inicio=nodo_inicio,
                           h_inicio=hk, t_fin=hk, q_l_km=qk, tramos=[])
            )
            continue

        tramos: list[TramoRuta] = []
        nodo_actual = nodo_inicio
        nodo_anterior = None
        t_actual = hk
        tanque_restante = float(v_tanque) if v_tanque is not None else math.inf

        t_limite = (
            min(limites.h_fin, hk + limites.duracion_max_ruta_s)
            if limites.duracion_max_ruta_s is not None
            else limites.h_fin
        )
        motivo_fin = "horario"
        camino: list[tuple[Any, Any, int]] = []  # traslado planeado hacia la siguiente calle pendiente

        def es_pendiente(e, _umbral=umbral):
            return float(riesgos.get(e, 0.0)) >= _umbral and frozenset(e[:2]) not in calles_rociadas

        for _ in range(limites.n):
            if v_tanque is not None and tanque_restante <= 1e-9:
                motivo_fin = "tanque"
                break  # tanque vacío: la unidad concluye su jornada

            salidas = salidas_permitidas(G, nodo_actual, nodo_anterior)
            if not salidas:
                motivo_fin = "sin_salida"
                break  # m = 0: terminación limpia
            pendientes = [e for e in salidas if es_pendiente(e)]
            if pendientes:
                camino = []
                # Entre las calles pendientes que salen de esta esquina decide el cromosoma
                # (riesgo, evitar repetir, dirección); max() conserva la primera en empate
                def sigue_pendiente(e):
                    calle = frozenset(e[:2])
                    return any(
                        es_pendiente(e2) and frozenset(e2[:2]) != calle
                        for e2 in G.out_edges(e[1], keys=True)
                    )

                arista = max(
                    pendientes,
                    key=lambda e: puntaje_salida(
                        G,
                        e,
                        riesgos.get(e, 0.0),
                        visitas_compartidas.get(frozenset(e[:2]), 0),
                        w_r,
                        w_e,
                        theta,
                    )
                    + (PESO_CONTINUIDAD if len(pendientes) > 1 and sigue_pendiente(e) else 0.0),
                )
            else:
                # Reparación: sin calles pendientes aquí, va directo (camino más corto) a la
                # siguiente calle pendiente en lugar de dar vueltas; si no hay ninguna alcanzable
                # en el tiempo que le queda, termina su ruta.
                if not camino or camino[0][0] != nodo_actual:
                    alcance = max(0.0, (t_limite - t_actual) * limites.v_ms)
                    camino = _camino_a_calle_pendiente(G, nodo_actual, es_pendiente, riesgos, alcance) or []
                if not camino:
                    motivo_fin = "sin_pendientes"
                    break
                arista = camino.pop(0)
            u, v, key = arista
            data = G.edges[u, v, key]
            longitud_m = float(data["length"])
            longitud_km = float(data.get("length_km", longitud_m / 1000.0))
            dt_tramo = longitud_m / limites.v_ms

            # Corte estricto de horario (§6) y duración máxima de recorrido por unidad
            if t_actual + dt_tramo > t_limite + 1e-9:
                motivo_fin = "horario"
                break

            riesgo_e = float(riesgos.get(arista, 0.0))
            clave_calle = frozenset((u, v))
            quiere_rociar = riesgo_e >= umbral and clave_calle not in calles_rociadas
            if quiere_rociar and tanque_restante > 1e-9:
                litros_req = qk * longitud_km
                litros_dep = min(litros_req, tanque_restante)
                tanque_restante -= litros_dep
                rocia = litros_dep > 0.0
            else:
                litros_dep = 0.0
                rocia = False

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
                    t_fin=t_actual + dt_tramo,
                    litros_depositados=litros_dep,
                    nombre_calle=str(nombre),
                    rocia=rocia,
                    riesgo_medio=riesgo_e,
                )
            )
            if rocia:
                calles_rociadas.add(clave_calle)
            visitas_compartidas[clave_calle] = visitas_compartidas.get(clave_calle, 0) + 1
            nodo_anterior, nodo_actual = u, v
            t_actual += dt_tramo

        rutas.append(
            RutaUnidad(
                unidad_idx=k,
                activa=True,
                nodo_inicio=nodo_inicio,
                h_inicio=hk,
                t_fin=t_actual,
                q_l_km=qk,
                tramos=tramos,
                motivo_fin=motivo_fin,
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
