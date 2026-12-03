"""Generación de video MP4 de la nube de insecticida y evolución del AG (§13, §16)."""

from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from aedesgen.ag.algoritmo import ResultadoAG
from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.salidas.tablas import formatear_hora_hhmm


def _figura_a_rgb(fig: plt.Figure) -> np.ndarray:
    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    return buf[:, :, :3].copy()


_COLORES = ["#2563eb", "#7c3aed", "#0d9488", "#db2777", "#ea580c", "#4b5563"]


def _geometria(G, tramo):
    geom = G.edges[tramo.u, tramo.v, tramo.key].get("geometry")
    if geom is not None:
        xs, ys = (np.asarray(c, dtype=float) for c in geom.xy)
    else:
        a, b = G.nodes[tramo.u], G.nodes[tramo.v]
        xs, ys = np.array([a["x"], b["x"]], float), np.array([a["y"], b["y"]], float)
    nu = G.nodes[tramo.u]
    if np.hypot(xs[0] - nu["x"], ys[0] - nu["y"]) > np.hypot(xs[-1] - nu["x"], ys[-1] - nu["y"]):
        xs, ys = xs[::-1], ys[::-1]
    return xs, ys


def _recorte(xs, ys, frac):
    """Polilínea hasta la fracción ``frac`` de su longitud y punto final."""
    d = np.hypot(np.diff(xs), np.diff(ys))
    objetivo, acum = frac * float(d.sum()), 0.0
    for i, di in enumerate(d):
        if acum + di >= objetivo:
            f = 0.0 if di <= 0 else (objetivo - acum) / di
            x = xs[i] + f * (xs[i + 1] - xs[i])
            y = ys[i] + f * (ys[i + 1] - ys[i])
            return np.append(xs[: i + 1], x), np.append(ys[: i + 1], y)
        acum += di
    return xs, ys


def generar_video_simulacion_ag(
    escenario: EscenarioCiudad,
    resultado: ResultadoAG,
    ruta_mp4: Path,
    fps: int = 4,
) -> Path:
    """Genera un video MP4 de la jornada del mejor plan y de la evolución del AG (§13).

    Izquierda: mapa de riesgo con las calles, la nube de insecticida (gris, escala logarítmica),
    el recorrido de cada unidad hasta ese momento (grueso = fumigando, punteado = traslado) y su
    posición actual con el reloj. Derecha: curva de aptitud del AG avanzando en sincronía.
    Requiere ``resultado.mejor_sim.historial_C`` (AG ejecutado con ``guardar_historial_mejor=True``).
    """
    sim = resultado.mejor_sim
    if not sim.historial_C or not sim.tiempos_muestreo:
        raise ValueError("Se requiere historial_C en resultado.mejor_sim para generar el video.")

    destino = Path(ruta_mp4)
    destino.parent.mkdir(parents=True, exist_ok=True)
    G = escenario.grafo
    rej = escenario.rejilla
    extent = (rej.xmin, rej.xmax, rej.ymin, rej.ymax)
    vmax = max(float(np.max(snap)) for snap in sim.historial_C)
    vmax = vmax if vmax > 0.0 else 1.0
    gens = [r.generacion + 1 for r in resultado.historial]
    mejores = [r.mejor_f for r in resultado.historial]
    medias = [r.media_f for r in resultado.historial]
    n_frames = len(sim.historial_C)
    rutas = [
        (k, ruta, [(t, *_geometria(G, t)) for t in ruta.tramos])
        for k, ruta in enumerate(resultado.mejor_estrategia.rutas_activas)
    ]
    calles = [_geometria(G, type("T", (), {"u": u, "v": v, "key": k})) for u, v, k in G.edges(keys=True)]

    frames: list[np.ndarray] = []
    for i, (t_s, snap) in enumerate(zip(sim.tiempos_muestreo, sim.historial_C)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4), dpi=100,
                                       gridspec_kw={"width_ratios": [1.15, 1.0]})
        ax1.imshow(escenario.mapa_riesgo.R, cmap="YlOrRd", vmin=0.0, vmax=1.0, alpha=0.55,
                   origin="upper", extent=extent)
        for xs, ys in calles:
            ax1.plot(xs, ys, color="#64748b", lw=0.4, alpha=0.6)
        rel = np.clip(snap / vmax, 1e-12, None)
        nivel = np.clip((np.log10(rel) + 3.0) / 3.0, 0.0, 1.0)
        nivel[snap <= 0.0] = 0.0
        humo = np.zeros(snap.shape + (4,))
        humo[..., :3] = 0.35
        humo[..., 3] = 0.8 * nivel
        ax1.imshow(humo, origin="upper", extent=extent, interpolation="bilinear")
        for k, ruta, tramos in rutas:
            color = _COLORES[k % len(_COLORES)]
            pos = None
            for tramo, xs, ys in tramos:
                if tramo.t_inicio >= t_s:
                    break
                frac = 1.0 if t_s >= tramo.t_fin else (t_s - tramo.t_inicio) / max(tramo.t_fin - tramo.t_inicio, 1e-9)
                px, py = _recorte(xs, ys, frac)
                ax1.plot(px, py, color=color, lw=2.4 if tramo.rocia else 1.0, ls="-" if tramo.rocia else ":")
                pos = (px[-1], py[-1])
            if pos is None:
                n0 = G.nodes[ruta.nodo_inicio]
                pos = (n0["x"], n0["y"])
            ax1.scatter([pos[0]], [pos[1]], s=70, marker="s", color=color, edgecolors="black", zorder=5)
            ax1.annotate(str(ruta.unidad_idx + 1), pos, color="white", fontsize=7, ha="center",
                         va="center", fontweight="bold", zorder=6)
        ax1.set_xlim(rej.xmin, rej.xmax)
        ax1.set_ylim(rej.ymin, rej.ymax)
        ax1.set_title(f"Jornada del mejor plan · {formatear_hora_hhmm(t_s)}")
        ax1.set_xticks([])
        ax1.set_yticks([])

        # Progreso sincronizado de la curva del AG
        hasta = max(1, int(round((i + 1) / n_frames * len(gens))))
        ax2.plot(gens[:hasta], mejores[:hasta], color="#16a34a", lw=2.0, label="Mejor f")
        ax2.plot(gens[:hasta], medias[:hasta], color="#2563eb", lw=1.4, ls="--", label="Media f")
        ax2.set_xlim(0, max(1, gens[-1]))
        ax2.set_ylim(0.0, max(0.05, max(mejores) * 1.15))
        ax2.set_xlabel("Generación")
        ax2.set_ylabel("Aptitud f")
        ax2.set_title("Evolución del AG")
        ax2.grid(alpha=0.25)
        ax2.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        frames.append(_figura_a_rgb(fig))
        plt.close(fig)

    with imageio.get_writer(str(destino), fps=fps, codec="libx264", macro_block_size=1) as writer:
        for frame in frames:
            writer.append_data(frame)
    return destino
