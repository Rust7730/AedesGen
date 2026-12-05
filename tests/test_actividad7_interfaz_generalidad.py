"""Pruebas unitarias de la Actividad 7: interfaz PySide6, parámetros, segunda ciudad y datos reales."""

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import box

from aedesgen.ag import ParametrosAG, ejecutar_ag
from aedesgen.aptitud import ParametrosAptitud
from aedesgen.interfaz import ConfiguracionInterfaz
from aedesgen.simulador import ParametrosSimulador
from aedesgen.validacion_externa import (
    comparar_riesgo_con_datos_reales,
    construir_segunda_ciudad_sintetica,
)


@pytest.mark.kg("parametros_interfaz")
def test_parametros_interfaz_conversion_y_renormalizacion():
    cfg = ConfiguracionInterfaz(
        w_rio=0.4, w_agua=0.2, w_poblacion=0.3, w_criaderos=0.1, dx=25.0, D=5.0, dt=10.0
    )
    w_sin = cfg.pesos_normalizados(tiene_criaderos=False)
    assert w_sin[3] == 0.0
    assert sum(w_sin) == pytest.approx(1.0)

    p_sim = cfg.a_parametros_simulador()
    assert p_sim.r <= 0.25
    p_apt = cfg.a_parametros_aptitud()
    assert p_apt.V_tanque == pytest.approx(15.0)
    assert p_apt.Q_max == pytest.approx(25.0)
    assert p_apt.B == pytest.approx(4500.0)
    assert p_apt.E_min == pytest.approx(0.50)
    p_ag = cfg.a_parametros_ag()
    assert p_ag.semilla == 42


@pytest.mark.kg("segunda_ciudad")
def test_generalidad_en_segunda_ciudad_sin_criaderos():
    esc2 = construir_segunda_ciudad_sintetica(dx=50.0)
    assert esc2.mapa_riesgo.tiene_criaderos is False
    assert esc2.mapa_riesgo.pesos_efectivos[3] == 0.0
    assert sum(esc2.mapa_riesgo.pesos_efectivos) == pytest.approx(1.0)
    assert float(esc2.mapa_riesgo.R.sum()) > 0.0

    cfg = ConfiguracionInterfaz(dx=50.0, dt=20.0, t_cola=120.0, U=3, n=8, h_ini_h=17.0, h_fin_h=17.1)
    lim = cfg.a_limites_cromosoma(esc2.rejilla)
    res = ejecutar_ag(
        esc2,
        lim,
        ParametrosSimulador(dx=50.0, D=5.0, dt=20.0, lam=1.0 / 600.0, t_cola=120.0, kappa=800.0),
        ParametrosAptitud(),
        ParametrosAG(poblacion=6, k_torneo=3, elitismo=2, max_generaciones=2, paciencia_paro=2, semilla=3),
    )
    assert 0.0 <= res.mejor_eval.f <= 1.0
    assert res.mejor_estrategia.n_unidades_activas >= 1


@pytest.mark.kg("validacion_datos_reales")
def test_comparacion_riesgo_con_casos_u_ovitrampas():
    esc = construir_segunda_ciudad_sintetica(dx=50.0)
    # 3 colonias con gradiente creciente de riesgo coincidente con casos reportados
    colonias = gpd.GeoDataFrame(
        {
            "colonia": ["Norte", "Centro", "Ribera"],
            "casos": [5, 18, 42],
            "geometry": [
                box(0.0, 180.0, 180.0, 240.0),
                box(200.0, 100.0, 380.0, 220.0),
                box(220.0, 60.0, 520.0, 180.0),
            ],
        }
    )
    val = comparar_riesgo_con_datos_reales(esc.rejilla, esc.mapa_riesgo.R, colonias, col_valor="casos")
    assert val.n_zonas == 3
    assert -1.0 <= val.spearman_rho <= 1.0
    assert -1.0 <= val.pearson_r <= 1.0


@pytest.mark.kg("interfaz_grafica", "parametros_interfaz")
def test_interfaz_pyside6_headless_ejecuta_optimizacion(tmp_path: Path):
    from PySide6.QtWidgets import QApplication
    from aedesgen.interfaz.app import VentanaAedesGen

    app = QApplication.instance() or QApplication([])
    ventana = VentanaAedesGen()
    cfg_def = ConfiguracionInterfaz()
    assert ventana.spin_pob.value() == cfg_def.poblacion == 80
    assert ventana.spin_gen.value() == cfg_def.max_generaciones == 150
    ventana.combo_ciudad.setCurrentIndex(1)  # Segunda ciudad sin criaderos
    ventana.spin_pob.setValue(6)
    ventana.spin_gen.setValue(2)
    ventana.spin_semilla.setValue(11)

    # Verificar señal clicked(bool) del botón sin TypeError y vista previa embebida
    ventana.combo_ciudad.setCurrentIndex(2)  # Segunda ciudad sin criaderos (rápida)
    ventana.btn_ejecutar.click()  # corre en segundo plano con barra de avance
    ventana.esperar_optimizacion()
    assert ventana.ultimo_resultado is not None
    assert ventana.vista_sim.lienzo.datos is not None  # la simulación animada queda cargada
    assert ventana.lbl_img_rutas.pixmap() is not None and not ventana.lbl_img_rutas.pixmap().isNull()

    # Probar edición interactiva en la tabla de rejilla (QTableWidget) sin redondear celdas intactas
    r_original = ventana.escenario_actual.mapa_riesgo.R.copy()
    cria_original = ventana.escenario_actual.mapa_riesgo.capa_criaderos.copy()
    ventana.tabla_rejilla.item(0, 0).setText("0.95")
    esc_edit = ventana.aplicar_ediciones_rejilla()
    assert esc_edit.mapa_riesgo.R[0, 0] == pytest.approx(0.95)
    # Todas las celdas no editadas deben conservar exactamente su precisión float64 original
    mascara_otras = ~((__import__("numpy").indices(r_original.shape)[0] == 0) & (__import__("numpy").indices(r_original.shape)[1] == 0))
    assert __import__("numpy").allclose(
        esc_edit.mapa_riesgo.R[mascara_otras], r_original[mascara_otras], atol=0.0, rtol=0.0
    )
    assert __import__("numpy").allclose(
        esc_edit.mapa_riesgo.capa_criaderos[mascara_otras], cria_original[mascara_otras], atol=0.0, rtol=0.0
    )

    # Probar carga de CSV de riesgo sobre el escenario
    csv_in = tmp_path / "focos.csv"
    csv_in.write_text("fila,col,riesgo,criadero\n0,1,0.88,1.0\n", encoding="utf-8")
    esc_csv = ventana.cargar_archivo_csv(csv_in)
    assert esc_csv.mapa_riesgo.R[0, 1] == pytest.approx(0.88)

    # Probar carga de calles reales desde GeoJSON
    import geopandas as gpd
    from shapely.geometry import LineString

    geojson_path = tmp_path / "calles_reales.geojson"
    gpd.GeoDataFrame(
        {
            "name": ["Calle A", "Calle B", "Calle C"],
            "geometry": [
                LineString([(0.0, 0.0), (100.0, 0.0)]),
                LineString([(100.0, 0.0), (100.0, 100.0)]),
                LineString([(100.0, 100.0), (0.0, 0.0)]),
            ],
        },
        crs="EPSG:32615",
    ).to_file(geojson_path, driver="GeoJSON")
    esc_real = ventana.cargar_archivo_calles(geojson_path)
    assert esc_real.grafo.number_of_nodes() == 3

    # Probar exportación completa incluyendo video MP4 desde la interfaz
    res = ventana.ejecutar_optimizacion(directorio_salidas=tmp_path, generar_video=True)
    assert res.generaciones_ejecutadas >= 1
    assert "Top #1" in ventana.txt_resumen.toPlainText()
    assert "W=" in ventana.txt_resumen.toPlainText()
    assert "ITINERARIO DE FUMIGACIÓN" in ventana.txt_itinerario.toPlainText()
    assert (tmp_path / "generaciones.csv").exists()
    assert (tmp_path / "curva_aptitud.png").exists()
    assert (tmp_path / "rejilla_riesgo.csv").exists()
    assert (tmp_path / "simulacion_ag.mp4").exists()
    assert (tmp_path / "simulacion_ag.mp4").stat().st_size > 1000
    ventana.close()
    app.processEvents()


def test_configuracion_deriva_difusion_y_no_cobra_insecticida_en_k():
    from aedesgen.simulador import difusion_desde_franja

    cfg = ConfiguracionInterfaz()
    assert cfg.D is None
    assert cfg.a_parametros_simulador().D == pytest.approx(
        difusion_desde_franja(cfg.ancho_franja_m, cfg.lam)
    )
    assert not hasattr(cfg.a_parametros_aptitud(), "c_L")
    # Capturar D explícito sigue siendo posible para análisis de sensibilidad
    assert ConfiguracionInterfaz(D=1.0).a_parametros_simulador().D == pytest.approx(1.0)


def test_interfaz_carga_tuxtla_con_rio_desde_otro_directorio_y_muestra_diagnostico(
    tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QApplication
    from aedesgen.interfaz.app import VentanaAedesGen

    # Cambiar directorio de trabajo a tmp_path: las rutas a Datos/ deben seguir resolviéndose
    monkeypatch.chdir(tmp_path)
    app = QApplication.instance() or QApplication([])
    ventana = VentanaAedesGen()
    ventana.combo_ciudad.setCurrentIndex(1)  # Tuxtla Gutiérrez real (Río Sabinal)
    esc = ventana.cargar_escenario_actual()
    assert esc.mapa_riesgo.mascara_rio.any()
    assert float(esc.mapa_riesgo.capa_rio[esc.mapa_riesgo.mascara_rio].mean()) > 0.8

    # Ejecutar con presupuesto insuficiente para 1 unidad -> aviso de infactible
    ventana.spin_B.setValue(1000.0)
    ventana.spin_pob.setValue(4)
    ventana.spin_gen.setValue(1)
    ventana.ejecutar_optimizacion(directorio_salidas=tmp_path / "out_inf")
    assert ventana.ultimo_diagnostico is not None
    assert ventana.ultimo_diagnostico.estado == "infactible"
    assert "No es posible operar con estos límites" in ventana.lbl_diagnostico.text()

    # Con presupuesto holgado y meta alcanzable (0 %) -> aviso de plan factible que cumple meta
    ventana.spin_B.setValue(4500.0)
    ventana.spin_E_min.setValue(0.0)
    ventana.ejecutar_optimizacion(directorio_salidas=tmp_path / "out_ok")
    assert ventana.ultimo_diagnostico.estado == "cumple"
    assert "Plan factible:" in ventana.lbl_diagnostico.text()
    top3_csv = (tmp_path / "out_ok" / "top3.csv").read_text(encoding="utf-8")
    assert "cumple_meta" in top3_csv.splitlines()[0]

    # Con meta imposible (99 %) y presupuesto factible -> aviso de insuficiente
    ventana.spin_E_min.setValue(99.0)
    ventana.ejecutar_optimizacion()
    assert ventana.ultimo_diagnostico.estado == "insuficiente"
    assert "no alcanzada" in ventana.lbl_diagnostico.text()
    assert "Límite alcanzado" in ventana.lbl_diagnostico.text()
    ventana.close()
    app.processEvents()


def test_interfaz_desactiva_pesos_sin_capa_y_permite_detener(tmp_path: Path):
    from PySide6.QtWidgets import QApplication
    from aedesgen.interfaz.app import VentanaAedesGen

    app = QApplication.instance() or QApplication([])
    ventana = VentanaAedesGen()
    # La resolución de la interfaz coincide con la configuración del modelo
    cfg_def = ConfiguracionInterfaz()
    assert ventana.spin_dx.value() == cfg_def.dx and ventana.spin_dt.value() == cfg_def.dt

    ventana.combo_ciudad.setCurrentIndex(1)  # Tuxtla: solo río y focos
    ventana.cargar_escenario_actual()
    assert ventana.spin_w_rio.isEnabled() and ventana.spin_w_cria.isEnabled()
    assert not ventana.spin_w_agua.isEnabled() and not ventana.spin_w_pob.isEnabled()
    assert "Sin datos de agua estancada, población" in ventana.lbl_pesos_efectivos.text()

    # Detener en la primera generación entrega lo mejor encontrado y la simulación
    ventana.combo_ciudad.setCurrentIndex(3)
    ventana.spin_pob.setValue(6)
    ventana.spin_gen.setValue(50)
    ventana.iniciar_optimizacion()
    ventana.detener_optimizacion()
    ventana.esperar_optimizacion()
    res = ventana.ultimo_resultado
    assert res is not None and res.generaciones_ejecutadas < 50
    assert ventana.vista_sim.combo_plan.count() >= 1
    ventana.close()
    app.processEvents()


def test_grafica_por_celda_cierra_el_balance_y_responde_al_clic():
    from PySide6.QtCore import QPointF
    from PySide6.QtWidgets import QApplication
    from aedesgen.ag import ParametrosAG, ejecutar_ag
    from aedesgen.datos import construir_colonia_prueba_sintetica
    from aedesgen.interfaz.vista_simulacion import (
        VistaSimulacion,
        balance_celda,
        construir_datos_animacion,
    )

    app = QApplication.instance() or QApplication([])
    cfg = ConfiguracionInterfaz()
    esc = construir_colonia_prueba_sintetica(dx=cfg.dx)
    lim = cfg.a_limites_cromosoma(esc.rejilla)
    ps, pa = cfg.a_parametros_simulador(), cfg.a_parametros_aptitud()
    res = ejecutar_ag(esc, lim, ps, pa, ParametrosAG(poblacion=6, max_generaciones=2, paciencia_paro=2))
    datos = construir_datos_animacion(esc, res.mejor_estrategia, lim, ps, pa.V_tanque)

    # Celda fumigada: C(t+1) − C(t) = aporte + difusión + degradación en cada paso
    celda = max(datos.pasadas, key=lambda c: len(datos.pasadas[c]))
    b = balance_celda(datos, *celda)
    previo = np.concatenate([[0.0], b.C[:-1]])
    assert np.allclose(previo + b.aporte + b.difusion + b.degradacion, b.C, atol=1e-15)
    assert b.aporte.sum() > 0.0 and b.pasadas
    # La exposición y la mortalidad son las del simulador
    assert b.exposicion == pytest.approx(float(res.mejor_sim.E[celda]))
    assert b.mortalidad == pytest.approx(1.0 - float(res.mejor_sim.s[celda]))

    vista = VistaSimulacion()
    vista.resize(1100, 700)
    vista.show()
    vista.cargar(datos, reproducir=False)
    app.processEvents()
    tr, _ = vista.lienzo._transformacion()
    rej = esc.rejilla
    x = rej.xmin + (celda[1] + 0.5) * rej.dx
    y = rej.ymax - (celda[0] + 0.5) * rej.dx
    pt = tr.map(QPointF(x, y))
    assert vista.lienzo.celda_en(pt.x(), pt.y()) == celda

    vista.seleccionar_celda(*celda)
    vista.seleccionar_celda(0, 0, anadir=True)
    vista.seleccionar_celda(1, 1, anadir=True)
    vista.seleccionar_celda(2, 2, anadir=True)  # máximo 3: sale la más antigua
    assert vista.celdas == [(0, 0), (1, 1), (2, 2)]
    assert len(vista.panel_celda.balances) == 3
    vista.seleccionar_celda(*celda)  # clic normal: reemplaza la selección
    assert vista.celdas == [celda]
    assert "Mortalidad estimada" in vista.panel_celda.lbl_info.text()
    vista.limpiar_celdas()
    assert vista.panel_celda.balances == []
    vista.close()


def test_interfaz_recalcula_escenario_al_cambiar_limites_y_explora_flota():
    from PySide6.QtWidgets import QApplication
    from aedesgen.interfaz.app import VentanaAedesGen

    app = QApplication.instance() or QApplication([])
    ventana = VentanaAedesGen()
    ventana.combo_ciudad.setCurrentIndex(3)  # colonia compacta (rápida)
    ventana.spin_pob.setValue(8)
    ventana.spin_gen.setValue(3)
    ventana.ejecutar_optimizacion()
    res = ventana.ultimo_resultado
    assert res.planes and ventana.ultimo_analisis is not None

    # Meta imposible: el aviso cambia sin volver a correr el AG
    ventana.spin_E_min.setValue(99.0)
    ventana.reevaluar_escenario()
    assert ventana.ultimo_diagnostico.estado == "insuficiente"
    assert "meta 99 %" in ventana.kpi_riesgo.lbl_detalle.text()
    assert ventana.ultimo_resultado is res  # no se volvió a optimizar

    # Presupuesto menor a una unidad: infactible al instante
    ventana.spin_B.setValue(500.0)
    ventana.reevaluar_escenario()
    assert ventana.ultimo_diagnostico.estado == "infactible"
    ventana.spin_B.setValue(4500.0)
    ventana.spin_E_min.setValue(0.0)
    ventana.reevaluar_escenario()
    assert ventana.ultimo_diagnostico.estado == "cumple"
    assert ventana.vista_sim.combo_plan.itemText(0).startswith("Plan del escenario")

    # Un parámetro del modelo invalida los resultados en lugar de recalcularlos mal
    ventana.spin_franja.setValue(40.0)
    assert ventana.reevaluar_escenario() is None
    assert "Cambiaste franja" in ventana.lbl_diagnostico.text()
    ventana.spin_franja.setValue(ConfiguracionInterfaz().ancho_franja_m)

    # Explorar flota con hasta 2 unidades llena la tabla y permite ver un plan hipotético
    ventana.spin_U.setValue(2)
    ventana.iniciar_exploracion_flota()
    assert not ventana._panel_config.isEnabled()  # parámetros bloqueados mientras corre
    ventana.esperar_exploracion()
    assert ventana._panel_config.isEnabled()
    assert ventana.tabla_flota.rowCount() == 2
    ventana.ver_opcion_flota(1)
    assert ventana.vista_sim.combo_plan.currentText().startswith("Hipotético")
    ventana.close()
    app.processEvents()


@pytest.mark.kg("interfaz_grafica", "parametros_interfaz")
def test_interfaz_expone_estrategias_y_parametros_del_ag():
    """Verifica el grupo '6 · Estrategias del AG' y habilitación dinámica de controles."""
    from PySide6.QtWidgets import QApplication
    from aedesgen.interfaz.app import VentanaAedesGen

    app = QApplication.instance() or QApplication([])
    v = VentanaAedesGen()

    # Por defecto: Torneo + BLX + Gaussiana + Élite -> todos los parámetros propios habilitados
    assert v.spin_k_torneo.isEnabled() is True
    assert v.spin_alpha_blx.isEnabled() is True
    assert v.spin_sigma_rel.isEnabled() is True
    assert v.spin_elitismo.isEnabled() is True

    # Cambiar a Ruleta + Aritmética + Uniforme + (μ+λ) -> deshabilita parámetros no aplicables
    v.combo_seleccion.setCurrentIndex(1)  # ruleta
    v.combo_cruza.setCurrentIndex(1)      # aritmetica
    v.combo_mutacion.setCurrentIndex(1)   # uniforme
    v.combo_reemplazo.setCurrentIndex(1)  # mu_mas_lambda
    v.spin_prob_cruza.setValue(0.80)
    v.spin_prob_mutacion.setValue(0.08)

    assert v.spin_k_torneo.isEnabled() is False
    assert v.spin_alpha_blx.isEnabled() is False
    assert v.spin_sigma_rel.isEnabled() is False
    assert v.spin_elitismo.isEnabled() is False

    cfg = v.leer_configuracion()
    p_ag = cfg.a_parametros_ag()
    assert p_ag.metodo_seleccion == "ruleta"
    assert p_ag.metodo_cruza == "aritmetica"
    assert p_ag.metodo_mutacion == "uniforme"
    assert p_ag.metodo_reemplazo == "mu_mas_lambda"
    assert p_ag.prob_cruza == pytest.approx(0.80)
    assert p_ag.prob_mutacion == pytest.approx(0.08)

    v.close()
    app.processEvents()
