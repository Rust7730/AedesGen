"""Exportación tabular (CSV) e itinerario imprimible por brigada (§13)."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Sequence

from aedesgen.ag.algoritmo import RegistroGeneracion, ResultadoAG
from aedesgen.ag.lineas_base import ResultadoLineaBase
from aedesgen.decodificador.rutas import MOTIVOS_FIN, EstrategiaDecodificada


def formatear_hora_hhmm(segundos: float) -> str:
    """Convierte segundos desde medianoche a formato legible HH:MM."""
    total_min = int(round(float(segundos) / 60.0)) % (24 * 60)
    hh, mm = divmod(total_min, 60)
    return f"{hh:02d}:{mm:02d}"


def exportar_csv_generaciones(
    historial: Sequence[RegistroGeneracion],
    ruta_csv: Path,
) -> Path:
    """Exporta tabla CSV del mejor individuo de cada generación (genes, Nu, Ê, Q, D, K, P, f)."""
    if not historial:
        raise ValueError("El historial de generaciones está vacío.")

    ruta = Path(ruta_csv)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    n_genes = len(historial[0].mejor_cromosoma)
    encabezado = [
        "generacion",
        "mejor_f",
        "media_f",
        "peor_f",
        "Nu",
        "E_hat",
        "Q_L",
        "W",
        "K_MXN",
        "P",
        "factible",
        *[f"g_{i}" for i in range(n_genes)],
    ]

    with ruta.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(encabezado)
        for reg in historial:
            ev = reg.mejor_eval
            writer.writerow(
                [
                    reg.generacion,
                    f"{reg.mejor_f:.6f}",
                    f"{reg.media_f:.6f}",
                    f"{reg.peor_f:.6f}",
                    ev.n_unidades_activas,
                    f"{ev.E_hat:.6f}",
                    f"{ev.Q:.4f}",
                    f"{ev.W:.6f}",
                    f"{ev.K:.2f}",
                    f"{ev.P:.6f}",
                    int(ev.factible),
                    *[f"{float(v):.6f}" for v in reg.mejor_cromosoma],
                ]
            )
    return ruta


def exportar_tabla_top3(
    resultado: ResultadoAG,
    ruta_csv: Path,
    lineas_base: Sequence[ResultadoLineaBase] | None = None,
    e_min: float | None = None,
) -> Path:
    """Exporta tabla comparativa de objetivos y costos para el top-3 (y líneas base opcionales)."""
    ruta = Path(ruta_csv)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    encabezado = [
        "estrategia",
        "Nu",
        "longitud_km",
        "E_hat",
        "Q_L",
        "W",
        "K_MXN",
        "P",
        "f",
        "factible",
        "cumple_meta",
    ]

    def _cumple(ev) -> int:
        if e_min is not None:
            return int(ev.factible and (ev.E_hat + 1e-12 >= float(e_min)))
        return int(ev.cumple_meta)

    with ruta.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(encabezado)
        for idx, (_, ev, _, _) in enumerate(resultado.top3, start=1):
            writer.writerow(
                [
                    f"AG Top #{idx}",
                    ev.n_unidades_activas,
                    f"{ev.longitud_total_km:.4f}",
                    f"{ev.E_hat:.6f}",
                    f"{ev.Q:.4f}",
                    f"{ev.W:.6f}",
                    f"{ev.K:.2f}",
                    f"{ev.P:.6f}",
                    f"{ev.f:.6f}",
                    int(ev.factible),
                    _cumple(ev),
                ]
            )
        for lb in lineas_base or []:
            ev = lb.evaluacion
            writer.writerow(
                [
                    lb.nombre,
                    ev.n_unidades_activas,
                    f"{ev.longitud_total_km:.4f}",
                    f"{ev.E_hat:.6f}",
                    f"{ev.Q:.4f}",
                    f"{ev.W:.6f}",
                    f"{ev.K:.2f}",
                    f"{ev.P:.6f}",
                    f"{ev.f:.6f}",
                    int(ev.factible),
                    _cumple(ev),
                ]
            )
    return ruta


def generar_ruta_imprimible(
    estrategia: EstrategiaDecodificada,
    ruta_txt: Path | None = None,
) -> str:
    """Genera itinerario imprimible por brigada con secuencia de calles y hora HH:MM (§13)."""
    lineas = [
        "=== ITINERARIO DE FUMIGACIÓN · AEDESGEN ===",
        f"Unidades activas: {estrategia.n_unidades_activas} | "
        f"Distancia total: {estrategia.longitud_total_km:.2f} km | "
        f"Insecticida total: {estrategia.insecticida_total_l:.2f} L",
        "",
    ]
    for ruta in estrategia.rutas_activas:
        lineas.append(
            f"--- Brigada #{ruta.unidad_idx + 1} | "
            f"Salida: {formatear_hora_hhmm(ruta.h_inicio)} | "
            f"Fin: {formatear_hora_hhmm(ruta.t_fin)} | "
            f"Dosis: {ruta.q_l_km:.2f} L/km | "
            f"Recorrido: {ruta.longitud_total_km:.2f} km ({ruta.litros_totales:.2f} L) ---"
        )
        if not ruta.tramos:
            lineas.append("  (Sin tramos recorridos dentro de la ventana horaria)")
        for num, tramo in enumerate(ruta.tramos, start=1):
            calle = tramo.nombre_calle or "Calle sin nombre"
            lineas.append(
                f"  {num:02d}. [{formatear_hora_hhmm(tramo.t_inicio)} - "
                f"{formatear_hora_hhmm(tramo.t_fin)}] {calle} "
                f"({tramo.longitud_m:.0f} m, {tramo.litros_depositados:.3f} L)"
                + ("" if tramo.rocia else "  · traslado, sin rociar")
            )
        motivo = MOTIVOS_FIN.get(getattr(ruta, "motivo_fin", ""), "")
        if ruta.tramos and motivo:
            lineas.append(f"  Fin de la ruta: {motivo}.")
        lineas.append("")

    texto = "\n".join(lineas)
    if ruta_txt is not None:
        destino = Path(ruta_txt)
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_text(texto, encoding="utf-8")
    return texto
