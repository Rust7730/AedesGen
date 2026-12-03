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


def generar_video_simulacion_ag(
    escenario: EscenarioCiudad,
    resultado: ResultadoAG,
    ruta_mp4: Path,
    fps: int = 4,
) -> Path:
    """Genera un video MP4 mostrando la nube de insecticida y la evolución del AG (§13).

    Requiere que ``resultado.mejor_sim.historial_C`` tenga cuadros (ejecutando el AG con
    ``guardar_historial_mejor=True``).
    """
    sim = resultado.mejor_sim
    if not sim.historial_C or not sim.tiempos_muestreo:
        raise ValueError("Se requiere historial_C en resultado.mejor_sim para generar el video.")

    destino = Path(ruta_mp4)
    destino.parent.mkdir(parents=True, exist_ok=True)

    vmax = max(float(np.max(snap)) for snap in sim.historial_C)
    vmax = vmax if vmax > 0.0 else 1.0
    gens = [r.generacion for r in resultado.historial]
    mejores = [r.mejor_f for r in resultado.historial]
    medias = [r.media_f for r in resultado.historial]
    n_frames = len(sim.historial_C)

    frames: list[np.ndarray] = []
    for i, (t_s, snap) in enumerate(zip(sim.tiempos_muestreo, sim.historial_C)):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.0, 3.6), dpi=100)

        ax1.imshow(escenario.mapa_riesgo.R, cmap="YlOrRd", vmin=0.0, vmax=1.0, alpha=0.55, origin="upper")
        ax1.imshow(snap / vmax, cmap="viridis", vmin=0.0, vmax=1.0, alpha=0.72, origin="upper")
        ax1.set_title(f"Nube de insecticida · {formatear_hora_hhmm(t_s)}")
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
