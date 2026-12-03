"""Gráficas de evolución, mapas de riesgo/rutas, mapas de exposición y curvas temporales (§13)."""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aedesgen.ag.algoritmo import RegistroGeneracion, ResultadoAG
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import EstrategiaDecodificada
from aedesgen.salidas.tablas import formatear_hora_hhmm
from aedesgen.simulador.concentracion import ResultadoSimulacion

_COLORES_UNIDADES = ["#0f172a", "#1d4ed8", "#15803d", "#9333ea", "#be123c", "#b45309"]


def graficar_curva_aptitud(
    historial: Sequence[RegistroGeneracion],
    ruta_png: Path,
) -> Path:
    """Grafica mejor, media y peor aptitud f de cada generación (§13)."""
    if not historial:
        raise ValueError("El historial de generaciones está vacío.")

    gens = [r.generacion for r in historial]
    mejor = [r.mejor_f for r in historial]
    media = [r.media_f for r in historial]
    peor = [r.peor_f for r in historial]

    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    ax.plot(gens, mejor, label="Mejor f", color="#16a34a", lw=2.0)
    ax.plot(gens, media, label="Media f", color="#2563eb", lw=1.6, ls="--")
    ax.plot(gens, peor, label="Peor f", color="#dc2626", lw=1.2, ls=":")
    ax.set_xlabel("Generación")
    ax.set_ylabel("Aptitud f")
    ax.set_title("Evolución de la aptitud del algoritmo genético")
    ax.set_ylim(0.0, max(0.05, max(mejor) * 1.12))
    ax.grid(alpha=0.25)
    ax.legend()

    destino = Path(ruta_png)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destino


def graficar_mapa_rutas(
    escenario: EscenarioCiudad,
    estrategia: EstrategiaDecodificada,
    ruta_png: Path,
    titulo: str = "Mapa de riesgo y rutas de fumigación",
) -> Path:
    """Superpone las rutas activas (con horario) sobre el mapa de riesgo R_c (§13)."""
    rej = escenario.rejilla
    extent = [rej.xmin, rej.xmax, rej.ymin, rej.ymax]

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(escenario.mapa_riesgo.R, cmap="YlOrRd", vmin=0.0, vmax=1.0, extent=extent, origin="upper")

    # Calles base tenues
    for _, _, data in escenario.grafo.edges(data=True):
        geom = data.get("geometry")
        if geom is not None:
            xs, ys = geom.xy
            ax.plot(xs, ys, color="#64748b", lw=0.6, alpha=0.45)

    # Rutas por unidad activa
    for idx, ruta in enumerate(estrategia.rutas_activas):
        color = _COLORES_UNIDADES[idx % len(_COLORES_UNIDADES)]
        etiqueta = f"U{ruta.unidad_idx + 1} ({formatear_hora_hhmm(ruta.h_inicio)}, {ruta.q_l_km:.1f} L/km)"
        primero = True
        for tramo in ruta.tramos:
            data = escenario.grafo.edges[tramo.u, tramo.v, tramo.key]
            geom = data.get("geometry")
            if geom is not None:
                xs, ys = geom.xy
                ax.plot(xs, ys, color=color, lw=2.2, label=etiqueta if primero else None)
                primero = False
        if primero:
            n0 = escenario.grafo.nodes[ruta.nodo_inicio]
            ax.scatter([n0["x"]], [n0["y"]], color=color, s=30, label=etiqueta)

    ax.set_title(titulo)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    if estrategia.rutas_activas:
        ax.legend(loc="best", fontsize=8)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("Índice de riesgo R_c (0–1)")

    destino = Path(ruta_png)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destino


def graficar_mapa_exposicion(
    sim: ResultadoSimulacion,
    ruta_png: Path,
    titulo: str = "Mapa de exposición acumulada E_c",
    celdas_marcadas: Sequence[tuple[int, int]] | None = None,
) -> Path:
    """Genera el mapa de calor de exposición acumulada en escala log10 relativa (§13)."""
    max_e = float(np.max(sim.E))
    if max_e > 0.0:
        log_e = np.log10(np.maximum(sim.E / max_e, 1e-3))
    else:
        log_e = np.full_like(sim.E, -3.0)

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(log_e, cmap="viridis", vmin=-3.0, vmax=0.0, origin="upper")
    for r, c in celdas_marcadas or []:
        ax.add_patch(plt.Rectangle((c - 0.5, r - 0.5), 1, 1, fill=False, ec="white", lw=1.2))
    ax.set_title(titulo)
    ax.set_xticks([])
    ax.set_yticks([])
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label("log10 exposición relativa")

    destino = Path(ruta_png)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destino


def graficar_curvas_concentracion(
    sim: ResultadoSimulacion,
    celdas: Sequence[tuple[int, int]],
    ruta_png: Path,
    etiquetas: Sequence[str] | None = None,
) -> Path:
    """Grafica curvas temporales C_c^t para las celdas seleccionadas (§13, Figura 2)."""
    if not sim.historial_C or not sim.tiempos_muestreo:
        raise ValueError("La simulación no contiene historial_C (ejecuta con guardar_historial=True).")

    tiempos_min = [(t - sim.t_ini) / 60.0 for t in sim.tiempos_muestreo]
    estilos = ["-", "--", ":", "-."]

    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (r, c) in enumerate(celdas):
        serie = [float(snap[r, c]) for snap in sim.historial_C]
        lbl = etiquetas[i] if etiquetas and i < len(etiquetas) else f"Celda ({r}, {c})"
        ax.plot(tiempos_min, serie, ls=estilos[i % len(estilos)], lw=1.7, label=lbl)

    ax.set_xlabel("Tiempo desde inicio (min)")
    ax.set_ylabel("Concentración superficial C (L/m²)")
    ax.set_title("Curvas de concentración en celdas seleccionadas")
    ax.grid(alpha=0.25)
    ax.legend()

    destino = Path(ruta_png)
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return destino


def _seleccionar_celdas_muestra(E: np.ndarray) -> tuple[list[tuple[int, int]], list[str]]:
    ny, nx = E.shape
    r0, c0 = np.unravel_index(int(np.argmax(E)), E.shape)
    celdas = [(int(r0), int(c0))]
    etiquetas = ["Celda pico en ruta"]
    for delta, nombre in ((2, "Vecina a 2 celdas"), (4, "Vecina a 4 celdas")):
        r_vec = min(ny - 1, int(r0) + delta) if int(r0) + delta < ny else max(0, int(r0) - delta)
        celdas.append((r_vec, int(c0)))
        etiquetas.append(nombre)
    return celdas, etiquetas


def generar_salidas_top3(
    resultado: ResultadoAG,
    escenario: EscenarioCiudad,
    directorio_salida: Path,
) -> dict[str, list[Path]]:
    """Genera mapas de rutas, mapas de exposición y curvas (si hay historial) del top 3 (§13)."""
    out = Path(directorio_salida)
    out.mkdir(parents=True, exist_ok=True)
    generados: dict[str, list[Path]] = {"rutas": [], "exposicion": [], "curvas": []}

    for idx, (_, ev, est, sim) in enumerate(resultado.top3, start=1):
        celdas, etiquetas = _seleccionar_celdas_muestra(sim.E)
        generados["rutas"].append(
            graficar_mapa_rutas(
                escenario,
                est,
                out / f"top{idx}_mapa_rutas.png",
                titulo=f"Top #{idx} · f={ev.f:.4f}, Ê={ev.E_hat:.3f}, K=${ev.K:.0f}",
            )
        )
        generados["exposicion"].append(
            graficar_mapa_exposicion(
                sim,
                out / f"top{idx}_mapa_exposicion.png",
                titulo=f"Top #{idx} · Exposición acumulada",
                celdas_marcadas=celdas,
            )
        )
        if sim.historial_C and sim.tiempos_muestreo:
            generados["curvas"].append(
                graficar_curvas_concentracion(
                    sim,
                    celdas,
                    out / f"top{idx}_curvas_concentracion.png",
                    etiquetas=etiquetas,
                )
            )
    return generados
