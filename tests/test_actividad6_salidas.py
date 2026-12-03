"""Pruebas unitarias de la Actividad 6: salidas gráficas, CSV, ruta imprimible y video MP4 (§13)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from aedesgen.ag import ParametrosAG, ejecutar_ag, evaluar_linea_base_orilla_rio
from aedesgen.aptitud import ParametrosAptitud
from aedesgen.datos import construir_colonia_prueba_sintetica
from aedesgen.decodificador import LimitesCromosoma
from aedesgen.salidas import (
    exportar_csv_generaciones,
    exportar_tabla_top3,
    generar_ruta_imprimible,
    generar_salidas_top3,
    generar_video_simulacion_ag,
    graficar_curva_aptitud,
)
from aedesgen.simulador import ParametrosSimulador


def _corrida_rapida():
    esc = construir_colonia_prueba_sintetica(dx=50.0)
    lim = LimitesCromosoma(
        xmin=0.0,
        xmax=400.0,
        ymin=0.0,
        ymax=400.0,
        U=3,
        n=8,
        h_ini=17 * 3600.0,
        h_fin=17 * 3600.0 + 300.0,
    )
    p_sim = ParametrosSimulador(dx=50.0, D=5.0, dt=20.0, lam=1.0 / 600.0, t_cola=120.0, kappa=800.0)
    p_apt = ParametrosAptitud(Q_max=40.0, B=15000.0, V_tanque=15.0)
    p_ag = ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=3, paciencia_paro=3, semilla=7)
    res = ejecutar_ag(esc, lim, p_sim, p_apt, p_ag, guardar_historial_mejor=True)
    lb = evaluar_linea_base_orilla_rio(esc, lim, p_sim, p_apt)
    return esc, res, lb


@pytest.mark.kg("tabla_csv_generaciones", "tabla_objetivos_costos_top3", "ruta_imprimible")
def test_exportaciones_csv_y_ruta_imprimible(tmp_path: Path):
    _, res, lb = _corrida_rapida()

    csv_gen = exportar_csv_generaciones(res.historial, tmp_path / "generaciones.csv")
    assert csv_gen.exists()
    with csv_gen.open(encoding="utf-8") as fh:
        filas = list(csv.reader(fh))
    assert len(filas) == 1 + len(res.historial)
    assert "Nu" in filas[0] and "E_hat" in filas[0] and "g_0" in filas[0]

    csv_top3 = exportar_tabla_top3(res, tmp_path / "top3.csv", lineas_base=[lb])
    assert csv_top3.exists()
    with csv_top3.open(encoding="utf-8") as fh:
        filas_top = list(csv.reader(fh))
    assert len(filas_top) == 1 + len(res.top3) + 1
    assert "cumple_meta" in filas_top[0]
    idx_fact = filas_top[0].index("factible")
    idx_meta = filas_top[0].index("cumple_meta")
    for fila in filas_top[1:]:
        assert fila[idx_meta] in ("0", "1")
        if fila[idx_fact] == "0":
            assert fila[idx_meta] == "0"

    ruta_txt = tmp_path / "itinerario.txt"
    texto = generar_ruta_imprimible(res.mejor_estrategia, ruta_txt)
    assert ruta_txt.exists()
    assert "ITINERARIO DE FUMIGACIÓN" in texto
    assert "Brigada #" in texto


@pytest.mark.kg("curva_aptitud", "mapas_rutas_top3", "mapa_exposicion_top3", "curvas_concentracion_top3")
def test_graficas_evolucion_y_salidas_top3(tmp_path: Path):
    esc, res, _ = _corrida_rapida()

    png_curva = graficar_curva_aptitud(res.historial, tmp_path / "curva_aptitud.png")
    assert png_curva.exists() and png_curva.stat().st_size > 1000

    salidas = generar_salidas_top3(res, esc, tmp_path / "top3")
    assert len(salidas["rutas"]) == len(res.top3)
    assert len(salidas["exposicion"]) == len(res.top3)
    assert len(salidas["curvas"]) >= 1
    for lista in salidas.values():
        for ruta in lista:
            assert ruta.exists() and ruta.stat().st_size > 1000


@pytest.mark.kg("video_simulacion_ag")
def test_generar_video_mp4_simulacion_y_ag(tmp_path: Path):
    esc, res, _ = _corrida_rapida()
    mp4 = generar_video_simulacion_ag(esc, res, tmp_path / "simulacion.mp4", fps=2)
    assert mp4.exists()
    assert mp4.stat().st_size > 2000
