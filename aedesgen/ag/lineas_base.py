"""Tres líneas base de referencia evaluadas con el mismo simulador y aptitud f (§14)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from aedesgen.aptitud.evaluacion import (
    EvaluacionObjetivos,
    ParametrosAptitud,
    evaluar_cromosoma,
    evaluar_objetivos,
)
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import (
    EstrategiaDecodificada,
    LimitesCromosoma,
    RutaUnidad,
    TramoRuta,
    rutas_a_aportes_por_paso,
    salidas_permitidas,
)
from aedesgen.simulador.concentracion import (
    ParametrosSimulador,
    ResultadoSimulacion,
    simular_concentracion,
)

if TYPE_CHECKING:
    from aedesgen.ag.algoritmo import ResultadoAG


@dataclass
class ResultadoLineaBase:
    """Resultado de una estrategia de referencia evaluada bajo las mismas reglas que el AG."""

    nombre: str
    evaluacion: EvaluacionObjetivos
    estrategia: EstrategiaDecodificada
    sim: ResultadoSimulacion


def _evaluar_estrategia_directa(
    nombre: str,
    estrategia: EstrategiaDecodificada,
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
) -> ResultadoLineaBase:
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
    )
    ev = evaluar_objetivos(estrategia, sim, escenario.mapa_riesgo.R, params_apt)
    return ResultadoLineaBase(nombre=nombre, evaluacion=ev, estrategia=estrategia, sim=sim)


def evaluar_linea_base_barrido(
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    dosis_l_km: float | None = None,
) -> ResultadoLineaBase:
    """Línea base 1: barrido sistemático de todas las calles posibles repartido en U unidades."""
    G = escenario.grafo
    q = float(dosis_l_km) if dosis_l_km is not None else 0.5 * (limites.q_min + limites.q_max)
    nodos = sorted(G.nodes, key=str)
    visitadas: set[tuple[Any, Any, int]] = set()
    rutas: list[RutaUnidad] = []

    for k in range(limites.U):
        nodo_ini = nodos[(k * len(nodos)) // limites.U]
        nodo_act = nodo_ini
        nodo_ant = None
        t_act = limites.h_ini
        tramos: list[TramoRuta] = []

        for _ in range(limites.n):
            salidas = salidas_permitidas(G, nodo_act, nodo_ant)
            if not salidas:
                break
            no_visitadas = [e for e in salidas if e not in visitadas]
            elegida = no_visitadas[0] if no_visitadas else salidas[0]
            u, v, key = elegida
            data = G.edges[u, v, key]
            lon_m = float(data["length"])
            lon_km = float(data.get("length_km", lon_m / 1000.0))
            dt_tramo = lon_m / limites.v_ms
            if t_act + dt_tramo > limites.h_fin + 1e-9:
                break
            visitadas.add(elegida)
            tramos.append(
                TramoRuta(
                    u=u,
                    v=v,
                    key=int(key),
                    longitud_m=lon_m,
                    longitud_km=lon_km,
                    t_inicio=t_act,
                    t_fin=t_act + dt_tramo,
                    litros_depositados=q * lon_km,
                    nombre_calle=str(data.get("name", "")),
                )
            )
            nodo_ant = u
            nodo_act = v
            t_act += dt_tramo

        rutas.append(
            RutaUnidad(
                unidad_idx=k,
                activa=True,
                nodo_inicio=nodo_ini,
                h_inicio=limites.h_ini,
                t_fin=t_act,
                q_l_km=q,
                tramos=tramos,
            )
        )

    estrategia = EstrategiaDecodificada(rutas=rutas)
    return _evaluar_estrategia_directa(
        "Barrido sistemático", estrategia, escenario, limites, params_sim, params_apt
    )


def evaluar_linea_base_aleatoria(
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    n_muestras: int = 20,
    semilla: int = 0,
    resultado_ag: "ResultadoAG | None" = None,
) -> ResultadoLineaBase:
    """Línea base 2: búsqueda aleatoria pura (cromosomas uniformes en X, sin evolución).

    Para que la comparación con el AG sea justa, la búsqueda aleatoria debe usar el mismo
    presupuesto de evaluaciones. Si se pasa ``resultado_ag``, ``n_muestras`` se reemplaza por
    ``resultado_ag.evaluaciones`` (población × generaciones ejecutadas).
    """
    if resultado_ag is not None:
        n_muestras = int(resultado_ag.evaluaciones)
    if n_muestras < 1:
        raise ValueError("n_muestras debe ser >= 1.")
    rng = np.random.default_rng(semilla)
    low, high = limites.limites_vectores()
    mejor: ResultadoLineaBase | None = None

    for _ in range(n_muestras):
        x = rng.uniform(low, high)
        ev, est, sim = evaluar_cromosoma(x, escenario, limites, params_sim, params_apt)
        if mejor is None or ev.f > mejor.evaluacion.f:
            mejor = ResultadoLineaBase(
                nombre=f"Búsqueda aleatoria ({n_muestras} evaluaciones)", evaluacion=ev, estrategia=est, sim=sim
            )

    assert mejor is not None
    return mejor


def evaluar_linea_base_orilla_rio(
    escenario: EscenarioCiudad,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    params_apt: ParametrosAptitud,
    dosis_l_km: float | None = None,
) -> ResultadoLineaBase:
    """Línea base 3: ruta manual heurística siguiendo las calles con mayor proximidad al río."""
    G = escenario.grafo
    capa_rio = escenario.mapa_riesgo.capa_rio
    q = float(dosis_l_km) if dosis_l_km is not None else 0.5 * (limites.q_min + limites.q_max)

    def _puntaje_rio_arista(edge: tuple[Any, Any, int]) -> float:
        celdas = escenario.aristas_celdas.get(edge, [])
        if not celdas:
            return 0.0
        return float(np.mean([capa_rio[r, c] for r, c, _ in celdas]))

    # Elegir esquina inicial adyacente a la arista más cercana al río
    aristas_ordenadas = sorted(
        G.edges(keys=True), key=lambda e: (-_puntaje_rio_arista(e), str(e[0]), str(e[1]))
    )
    nodo_ini = aristas_ordenadas[0][0]
    nodo_act = nodo_ini
    nodo_ant = None
    t_act = limites.h_ini
    tramos: list[TramoRuta] = []
    visitadas: set[tuple[Any, Any, int]] = set()

    for _ in range(limites.n):
        salidas = salidas_permitidas(G, nodo_act, nodo_ant)
        if not salidas:
            break
        # Preferir aristas cercanas al río, evitando repetir mientras haya opciones nuevas
        salidas_ord = sorted(
            salidas,
            key=lambda e: (e in visitadas, -_puntaje_rio_arista(e), str(e[1])),
        )
        u, v, key = salidas_ord[0]
        data = G.edges[u, v, key]
        lon_m = float(data["length"])
        lon_km = float(data.get("length_km", lon_m / 1000.0))
        dt_tramo = lon_m / limites.v_ms
        if t_act + dt_tramo > limites.h_fin + 1e-9:
            break
        visitadas.add((u, v, key))
        tramos.append(
            TramoRuta(
                u=u,
                v=v,
                key=int(key),
                longitud_m=lon_m,
                longitud_km=lon_km,
                t_inicio=t_act,
                t_fin=t_act + dt_tramo,
                litros_depositados=q * lon_km,
                nombre_calle=str(data.get("name", "")),
            )
        )
        nodo_ant = u
        nodo_act = v
        t_act += dt_tramo

    rutas = [
        RutaUnidad(
            unidad_idx=0,
            activa=True,
            nodo_inicio=nodo_ini,
            h_inicio=limites.h_ini,
            t_fin=t_act,
            q_l_km=q,
            tramos=tramos,
        )
    ]
    estrategia = EstrategiaDecodificada(rutas=rutas)
    return _evaluar_estrategia_directa(
        "Ruta manual por orilla del río", estrategia, escenario, limites, params_sim, params_apt
    )
