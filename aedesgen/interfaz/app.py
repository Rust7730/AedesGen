"""Aplicación de escritorio PySide6 para cargar ciudades reales/CSV, editar la rejilla, correr el AG y exportar video (§16–§17)."""

from __future__ import annotations

from pathlib import Path
import sys
import tempfile

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from aedesgen.ag import ResultadoAG, ejecutar_ag
from aedesgen.aptitud import DiagnosticoPlan, diagnosticar_plan
from aedesgen.datos import (
    EscenarioCiudad,
    actualizar_riesgo_escenario,
    aplicar_csv_a_escenario,
    cargar_escenario_desde_archivo,
    construir_colonia_prueba_sintetica,
    construir_colonia_urbana_1km,
    exportar_riesgo_csv,
)
from aedesgen.interfaz.parametros import ConfiguracionInterfaz
from aedesgen.salidas import (
    exportar_csv_generaciones,
    exportar_tabla_top3,
    generar_ruta_imprimible,
    generar_salidas_top3,
    generar_video_simulacion_ag,
    graficar_curva_aptitud,
)
from aedesgen.validacion_externa import construir_segunda_ciudad_sintetica

_RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
_DIR_DATOS = _RAIZ_PROYECTO / "Datos"
RUTA_TUXTLA_GRAPHML = _DIR_DATOS / "tuxtla_sabinal.graphml"
RUTA_TUXTLA_RIO = _DIR_DATOS / "tuxtla_sabinal_rio.geojson"
RUTA_TUXTLA_CSV = _DIR_DATOS / "tuxtla_sabinal_focos.csv"


class VentanaAedesGen(QMainWindow):
    """Ventana principal de AedesGen (100 % local, sin servidor)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AedesGen · Optimización de rutas de fumigación")
        self.resize(1120, 720)

        self.escenario_actual: EscenarioCiudad | None = None
        self.escenario_personalizado: bool = False
        self.ultimo_resultado: ResultadoAG | None = None
        self.ultimo_diagnostico: DiagnosticoPlan | None = None

        contenedor = QWidget()
        layout_raiz = QHBoxLayout(contenedor)

        # Panel izquierdo: selección de ciudad, carga de archivos y parámetros configurables
        panel_izq = QWidget()
        layout_izq = QVBoxLayout(panel_izq)

        self.combo_ciudad = QComboBox()
        self.combo_ciudad.addItems(
            [
                "Colonia urbana 1.2×1.2 km (3 focos separados)",
                "Tuxtla Gutiérrez real (Río Sabinal · OSM GraphML)",
                "Segunda ciudad sintética (sin criaderos)",
                "Colonia compacta 400×400 m (prueba rápida)",
            ]
        )
        self.combo_ciudad.currentIndexChanged.connect(self._on_cambio_ciudad)
        layout_izq.addWidget(QLabel("Escenario / Ciudad:"))
        layout_izq.addWidget(self.combo_ciudad)

        fila_archivos = QHBoxLayout()
        self.btn_cargar_calles = QPushButton("Cargar GraphML / GeoJSON...")
        self.btn_cargar_calles.clicked.connect(lambda _c=False: self._dialogo_cargar_calles())
        self.btn_cargar_csv = QPushButton("Cargar CSV riesgo/focos...")
        self.btn_cargar_csv.clicked.connect(lambda _c=False: self._dialogo_cargar_csv())
        fila_archivos.addWidget(self.btn_cargar_calles)
        fila_archivos.addWidget(self.btn_cargar_csv)
        layout_izq.addLayout(fila_archivos)

        form = QFormLayout()
        self.spin_w_rio = self._dbl(0.0, 1.0, 0.4, 0.05)
        self.spin_w_agua = self._dbl(0.0, 1.0, 0.2, 0.05)
        self.spin_w_pob = self._dbl(0.0, 1.0, 0.3, 0.05)
        self.spin_w_cria = self._dbl(0.0, 1.0, 0.1, 0.05)
        self.spin_dx = self._dbl(10.0, 100.0, 50.0, 5.0)
        self.spin_ell = self._dbl(20.0, 500.0, 150.0, 10.0)
        self.spin_dt = self._dbl(1.0, 60.0, 20.0, 1.0)
        self.spin_v = self._dbl(5.0, 40.0, 15.0, 1.0)
        self.spin_tanque = self._dbl(1.0, 200.0, 15.0, 1.0)
        self.spin_tasa = self._dbl(0.01, 10.0, 0.70, 0.05)
        self.spin_franja = self._dbl(5.0, 300.0, 50.0, 5.0)
        cfg_def = ConfiguracionInterfaz()
        self.spin_B = self._dbl(500.0, 500000.0, cfg_def.B, 250.0)
        self.spin_Qmax = self._dbl(1.0, 500.0, cfg_def.Q_max, 2.0)
        self.spin_E_min = self._dbl(0.0, 100.0, cfg_def.E_min * 100.0, 5.0)
        self.spin_E_min.setSuffix(" %")
        self.spin_pob = self._int(4, 200, cfg_def.poblacion)
        self.spin_gen = self._int(1, 300, cfg_def.max_generaciones)
        self.spin_semilla = self._int(0, 999999, cfg_def.semilla)

        form.addRow("Peso río (w₁):", self.spin_w_rio)
        form.addRow("Peso agua (w₂):", self.spin_w_agua)
        form.addRow("Peso población (w₃):", self.spin_w_pob)
        form.addRow("Peso criaderos (w₄):", self.spin_w_cria)
        form.addRow("Celda Δx (m):", self.spin_dx)
        form.addRow("Influencia ℓ (m):", self.spin_ell)
        form.addRow("Paso Δt (s):", self.spin_dt)
        form.addRow("Velocidad v (km/h):", self.spin_v)
        form.addRow("Tanque V (L):", self.spin_tanque)
        form.addRow("Etiqueta: tasa (L/ha):", self.spin_tasa)
        form.addRow("Etiqueta: ancho franja (m):", self.spin_franja)
        form.addRow("Presupuesto B (MXN):", self.spin_B)
        form.addRow("Insecticida Qmax (L):", self.spin_Qmax)
        form.addRow("Meta cobertura Ê_min:", self.spin_E_min)
        form.addRow("Población AG:", self.spin_pob)
        form.addRow("Generaciones máx.:", self.spin_gen)
        form.addRow("Semilla:", self.spin_semilla)
        layout_izq.addLayout(form)

        self.btn_ejecutar = QPushButton("Ejecutar optimización AG")
        self.btn_ejecutar.clicked.connect(lambda _c=False: self.ejecutar_optimizacion())
        layout_izq.addWidget(self.btn_ejecutar)

        self.btn_exportar = QPushButton("Exportar todo (PNG / CSV / MP4)")
        self.btn_exportar.clicked.connect(
            lambda _c=False: self.ejecutar_optimizacion(Path("build/salidas_gui"), generar_video=True)
        )
        layout_izq.addWidget(self.btn_exportar)

        self.btn_video = QPushButton("Generar video MP4 (última corrida)")
        self.btn_video.clicked.connect(
            lambda _c=False: self.generar_video_actual(Path("build/salidas_gui/simulacion_ag.mp4"))
        )
        layout_izq.addWidget(self.btn_video)

        self.lbl_estado = QLabel("Listo para cargar escenario.")
        self.lbl_estado.setWordWrap(True)
        layout_izq.addWidget(self.lbl_estado)
        layout_izq.addStretch(1)

        # Panel derecho: pestañas de gráficas, editor de rejilla, resumen e itinerario
        self.tabs = QTabWidget()
        self.txt_resumen = QTextEdit()
        self.txt_resumen.setReadOnly(True)
        self.txt_itinerario = QTextEdit()
        self.txt_itinerario.setReadOnly(True)

        # Pestaña 1: gráficas y mapas (Top #1 + curva de aptitud)
        panel_graf = QWidget()
        grid_graf = QGridLayout(panel_graf)
        self.lbl_img_rutas = QLabel("Ejecuta el AG para ver el mapa de riesgo y rutas.")
        self.lbl_img_expo = QLabel("Ejecuta el AG para ver el mapa de exposición.")
        self.lbl_img_curva = QLabel("Ejecuta el AG para ver la curva de aptitud.")
        self.lbl_img_conc = QLabel("Ejecuta el AG para ver las curvas de concentración.")
        for lbl in (self.lbl_img_rutas, self.lbl_img_expo, self.lbl_img_curva, self.lbl_img_conc):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(280, 200)
        grid_graf.addWidget(self.lbl_img_rutas, 0, 0)
        grid_graf.addWidget(self.lbl_img_expo, 0, 1)
        grid_graf.addWidget(self.lbl_img_curva, 1, 0)
        grid_graf.addWidget(self.lbl_img_conc, 1, 1)
        scroll_graf = QScrollArea()
        scroll_graf.setWidgetResizable(True)
        scroll_graf.setWidget(panel_graf)

        # Pestaña 2: Editor interactivo de rejilla (R_c y criaderos)
        panel_grid = QWidget()
        layout_grid = QVBoxLayout(panel_grid)
        barra_grid = QHBoxLayout()
        self.btn_cargar_rejilla = QPushButton("Cargar / refrescar rejilla")
        self.btn_cargar_rejilla.clicked.connect(lambda _c=False: self.cargar_escenario_actual())
        self.btn_marcar_criadero = QPushButton("Marcar celda como criadero (1.0)")
        self.btn_marcar_criadero.clicked.connect(lambda _c=False: self.marcar_celda_criadero())
        self.btn_aplicar_rejilla = QPushButton("Aplicar ediciones al mapa")
        self.btn_aplicar_rejilla.clicked.connect(lambda _c=False: self.aplicar_ediciones_rejilla())
        self.btn_exportar_csv_grid = QPushButton("Exportar rejilla a CSV")
        self.btn_exportar_csv_grid.clicked.connect(
            lambda _c=False: self._exportar_rejilla_a_csv(Path("build/salidas_gui/rejilla_riesgo.csv"))
        )
        for btn in (
            self.btn_cargar_rejilla,
            self.btn_marcar_criadero,
            self.btn_aplicar_rejilla,
            self.btn_exportar_csv_grid,
        ):
            barra_grid.addWidget(btn)
        layout_grid.addLayout(barra_grid)

        self.tabla_rejilla = QTableWidget()
        layout_grid.addWidget(self.tabla_rejilla)

        self.tabs.addTab(scroll_graf, "Mapas y gráficas")
        self.tabs.addTab(panel_grid, "Editor de rejilla (R_c y criaderos)")
        self.tabs.addTab(self.txt_resumen, "Resumen y Top 3")
        self.tabs.addTab(self.txt_itinerario, "Ruta imprimible")

        panel_der = QWidget()
        layout_der = QVBoxLayout(panel_der)
        self.lbl_diagnostico = QLabel("Ejecuta el AG para evaluar factibilidad y meta de cobertura.")
        self.lbl_diagnostico.setWordWrap(True)
        self.lbl_diagnostico.setStyleSheet(
            "padding: 8px; border-radius: 4px; background-color: #f1f5f9; color: #0f172a; font-weight: 600;"
        )
        layout_der.addWidget(self.lbl_diagnostico)
        layout_der.addWidget(self.tabs)

        layout_raiz.addWidget(panel_izq, stretch=1)
        layout_raiz.addWidget(panel_der, stretch=2)
        self.setCentralWidget(contenedor)

    @staticmethod
    def _dbl(lo: float, hi: float, val: float, step: float) -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(lo, hi)
        sb.setValue(val)
        sb.setSingleStep(step)
        sb.setDecimals(2)
        return sb

    @staticmethod
    def _int(lo: int, hi: int, val: int) -> QSpinBox:
        sb = QSpinBox()
        sb.setRange(lo, hi)
        sb.setValue(val)
        return sb

    def _on_cambio_ciudad(self, _idx: int) -> None:
        self.escenario_personalizado = False
        self.escenario_actual = None

    def leer_configuracion(self) -> ConfiguracionInterfaz:
        """Construye la configuración validada a partir de los controles actuales."""
        return ConfiguracionInterfaz(
            w_rio=self.spin_w_rio.value(),
            w_agua=self.spin_w_agua.value(),
            w_poblacion=self.spin_w_pob.value(),
            w_criaderos=self.spin_w_cria.value(),
            dx=self.spin_dx.value(),
            ell=self.spin_ell.value(),
            dt=self.spin_dt.value(),
            v_kmh=self.spin_v.value(),
            V_tanque=self.spin_tanque.value(),
            tasa_l_ha=self.spin_tasa.value(),
            ancho_franja_m=self.spin_franja.value(),
            B=self.spin_B.value(),
            Q_max=self.spin_Qmax.value(),
            E_min=self.spin_E_min.value() / 100.0,
            poblacion=self.spin_pob.value(),
            max_generaciones=self.spin_gen.value(),
            semilla=self.spin_semilla.value(),
        )

    def cargar_escenario_actual(self) -> EscenarioCiudad:
        """Construye o reutiliza el escenario activo y puebla la tabla editable de la rejilla."""
        cfg = self.leer_configuracion()
        if self.escenario_personalizado and self.escenario_actual is not None:
            esc = self.escenario_actual
        else:
            p_riesgo = cfg.a_parametros_riesgo()
            idx = self.combo_ciudad.currentIndex()
            if idx == 0:
                esc = construir_colonia_urbana_1km(dx=cfg.dx, params_riesgo=p_riesgo)
            elif idx == 1:
                if RUTA_TUXTLA_GRAPHML.exists():
                    rio_opt = RUTA_TUXTLA_RIO if RUTA_TUXTLA_RIO.exists() else None
                    csv_opt = RUTA_TUXTLA_CSV if RUTA_TUXTLA_CSV.exists() else None
                    if rio_opt is None:
                        self.lbl_estado.setText(
                            f"Advertencia: no se encontró {RUTA_TUXTLA_RIO}; se cargó Tuxtla sin capa de río."
                        )
                    esc = cargar_escenario_desde_archivo(
                        RUTA_TUXTLA_GRAPHML,
                        ruta_csv_riesgo=csv_opt,
                        dx=cfg.dx,
                        params_riesgo=p_riesgo,
                        nombre="Tuxtla Gutiérrez · Río Sabinal (calles reales OSM)",
                        ruta_rios=rio_opt,
                    )
                else:
                    self.lbl_estado.setText(
                        f"Advertencia: no se encontró {RUTA_TUXTLA_GRAPHML}; se cargó escenario urbano sintético."
                    )
                    esc = construir_colonia_urbana_1km(dx=cfg.dx, params_riesgo=p_riesgo)
            elif idx == 2:
                esc = construir_segunda_ciudad_sintetica(dx=cfg.dx, params_riesgo=p_riesgo)
            else:
                esc = construir_colonia_prueba_sintetica(dx=cfg.dx, params_riesgo=p_riesgo)
            self.escenario_actual = esc

        self._poblar_tabla_rejilla(esc)
        return esc

    def _poblar_tabla_rejilla(self, esc: EscenarioCiudad) -> None:
        R = esc.mapa_riesgo.R
        ny, nx = R.shape
        self.tabla_rejilla.setRowCount(ny)
        self.tabla_rejilla.setColumnCount(nx)
        self.tabla_rejilla.setHorizontalHeaderLabels([str(c) for c in range(nx)])
        self.tabla_rejilla.setVerticalHeaderLabels([str(r) for r in range(ny)])
        for r in range(ny):
            for c in range(nx):
                val = float(R[r, c])
                texto = f"{val:.2f}"
                item = QTableWidgetItem(texto)
                item.setData(Qt.ItemDataRole.UserRole, texto)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                # Sombreado suave de amarillo a rojo según riesgo
                rojo = 255
                verde = int(255 - 155 * val)
                azul = int(235 - 195 * val)
                item.setBackground(QColor(rojo, max(60, verde), max(40, azul)))
                self.tabla_rejilla.setItem(r, c, item)
        self.tabla_rejilla.resizeColumnsToContents()

    def marcar_celda_criadero(self) -> None:
        """Marca las celdas seleccionadas en el grid como criadero de riesgo máximo (1.00)."""
        items = self.tabla_rejilla.selectedItems()
        for item in items:
            item.setData(Qt.ItemDataRole.UserRole, None)
            item.setText("1.00")
            item.setBackground(QColor(255, 100, 40))
        if items:
            self.aplicar_ediciones_rejilla()

    def aplicar_ediciones_rejilla(self) -> EscenarioCiudad:
        """Lee solo las celdas modificadas en QTableWidget y preserva la precisión del resto."""
        esc = self.escenario_actual or self.cargar_escenario_actual()
        ny, nx = esc.rejilla.shape
        nueva_R = esc.mapa_riesgo.R.copy()
        nueva_cria = esc.mapa_riesgo.capa_criaderos.copy()
        for r in range(min(ny, self.tabla_rejilla.rowCount())):
            for c in range(min(nx, self.tabla_rejilla.columnCount())):
                item = self.tabla_rejilla.item(r, c)
                if item is None:
                    continue
                texto_actual = item.text().strip()
                texto_orig = item.data(Qt.ItemDataRole.UserRole)
                if isinstance(texto_orig, str) and texto_actual == texto_orig:
                    continue
                try:
                    v = float(texto_actual.replace(",", "."))
                except ValueError:
                    continue
                v_clip = min(max(v, 0.0), 1.0)
                nueva_R[r, c] = v_clip
                if v_clip >= 0.99:
                    nueva_cria[r, c] = 1.0
                elif nueva_cria[r, c] >= 0.99:
                    nueva_cria[r, c] = 0.0
        self.escenario_actual = actualizar_riesgo_escenario(esc, nueva_R, nueva_cria)
        self.escenario_personalizado = True
        self._poblar_tabla_rejilla(self.escenario_actual)
        self.lbl_estado.setText("Ediciones de la rejilla aplicadas al mapa de riesgo.")
        return self.escenario_actual

    def cargar_archivo_calles(self, ruta: Path) -> EscenarioCiudad:
        """Carga un grafo vial real desde GraphML o GeoJSON y lo fija como escenario activo."""
        cfg = self.leer_configuracion()
        esc = cargar_escenario_desde_archivo(
            Path(ruta), dx=cfg.dx, params_riesgo=cfg.a_parametros_riesgo()
        )
        self.escenario_actual = esc
        self.escenario_personalizado = True
        self._poblar_tabla_rejilla(esc)
        self.lbl_estado.setText(
            f"Calles cargadas: {Path(ruta).name} ({esc.grafo.number_of_nodes()} nodos, "
            f"{esc.grafo.number_of_edges()} aristas)."
        )
        return esc

    def cargar_archivo_csv(self, ruta_csv: Path) -> EscenarioCiudad:
        """Aplica un CSV de riesgo o focos/criaderos sobre el escenario activo."""
        esc = self.escenario_actual or self.cargar_escenario_actual()
        cfg = self.leer_configuracion()
        self.escenario_actual = aplicar_csv_a_escenario(
            esc, Path(ruta_csv), ell_focos=cfg.ell, params_riesgo=cfg.a_parametros_riesgo()
        )
        self.escenario_personalizado = True
        self._poblar_tabla_rejilla(self.escenario_actual)
        self.lbl_estado.setText(f"CSV aplicado al mapa de riesgo: {Path(ruta_csv).name}.")
        return self.escenario_actual

    def _dialogo_cargar_calles(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo de calles reales", "", "Mapas (*.graphml *.geojson *.json)"
        )
        if ruta:
            self.cargar_archivo_calles(Path(ruta))

    def _dialogo_cargar_csv(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar CSV de riesgo o focos", "", "CSV (*.csv)"
        )
        if ruta:
            self.cargar_archivo_csv(Path(ruta))

    def _exportar_rejilla_a_csv(self, ruta_csv: Path) -> Path:
        esc = self.escenario_actual or self.cargar_escenario_actual()
        out = exportar_riesgo_csv(esc, ruta_csv)
        self.lbl_estado.setText(f"Rejilla exportada a {out}")
        return out

    def generar_video_actual(self, ruta_mp4: Path) -> Path | None:
        """Genera el video MP4 de la última corrida ejecutada."""
        if self.escenario_actual is None or self.ultimo_resultado is None:
            self.lbl_estado.setText("Primero ejecuta el AG antes de generar el video.")
            return None
        out = generar_video_simulacion_ag(
            self.escenario_actual, self.ultimo_resultado, Path(ruta_mp4), fps=4
        )
        self.lbl_estado.setText(f"Video MP4 generado en {out}")
        return out

    def ejecutar_optimizacion(
        self,
        directorio_salidas: Path | None = None,
        generar_video: bool = False,
    ) -> ResultadoAG:
        """Carga/usa el escenario activo, corre el AG, muestra gráficas y exporta salidas."""
        cfg = self.leer_configuracion()
        esc = self.cargar_escenario_actual()
        lim = cfg.a_limites_cromosoma(esc.rejilla)
        p_sim = cfg.a_parametros_simulador()
        p_apt = cfg.a_parametros_aptitud()
        p_ag = cfg.a_parametros_ag()

        res = ejecutar_ag(esc, lim, p_sim, p_apt, p_ag, guardar_historial_mejor=True)
        long_ref_km = (cfg.v_kmh * cfg.duracion_max_ruta_min) / 60.0
        diag = diagnosticar_plan(
            res.mejor_eval,
            p_apt,
            longitud_ref_unidad_km=long_ref_km,
            estrategia=res.mejor_estrategia,
            limites=lim,
            alternativa_cumple=res.alternativa_cumple[1:] if res.alternativa_cumple else None,
            alternativa_factible=res.alternativa_factible[1:] if res.alternativa_factible else None,
        )
        self.escenario_actual = esc
        self.ultimo_resultado = res
        self.ultimo_diagnostico = diag
        self._mostrar_diagnostico(diag)

        lineas = [
            f"Estado: {diag.mensaje}",
            "",
            f"Escenario: {esc.nombre}",
            f"Pesos efectivos: {esc.mapa_riesgo.pesos_efectivos}",
            f"Etiqueta: q ∈ [{cfg.q_min:.2f}, {cfg.q_max:.2f}] L/km | κ = {cfg.kappa:.1f} m²/(L·s)",
            f"Meta de cobertura Ê_min: {cfg.E_min * 100:.0f} % | Presupuesto B: ${cfg.B:,.0f} | Qmax: {cfg.Q_max:.1f} L",
            f"Evaluaciones del AG: {res.evaluaciones}",
            f"Generaciones: {res.generaciones_ejecutadas} ({res.motivo_paro}) | Semilla: {res.semilla}",
            "",
        ]
        for idx, (_, ev, _, _) in enumerate(res.top3, start=1):
            if not ev.factible:
                etiqueta_estado = "Infactible (penalizada)"
            elif ev.cumple_meta:
                etiqueta_estado = "Cumple meta"
            else:
                etiqueta_estado = "Insuficiente (< meta)"
            lineas.append(
                f"Top #{idx} [{etiqueta_estado}]: f={ev.f:.4f} | Ê={ev.E_hat:.4f} | Q={ev.Q:.2f} L | "
                f"W={ev.W:.4f} | K=${ev.K:.2f} | P={ev.P:.4f} | Nu={ev.n_unidades_activas}"
            )
        self.txt_resumen.setPlainText("\n".join(lineas))
        # El itinerario corresponde al plan del diagnóstico (puede ser la alternativa que cumple)
        est_diag = res.mejor_estrategia
        if diag.usa_alternativa:
            alt = res.alternativa_cumple if diag.cumple_meta else res.alternativa_factible
            if alt is not None:
                est_diag = alt[2]
                lineas.append("")
                lineas.append(
                    "Plan del diagnóstico (alternativa de la corrida): "
                    f"Ê={alt[1].E_hat:.4f} | Q={alt[1].Q:.2f} L | K=${alt[1].K:.2f} | "
                    f"Nu={alt[1].n_unidades_activas} | f={alt[1].f:.4f}"
                )
                self.txt_resumen.setPlainText("\n".join(lineas))
        self.txt_itinerario.setPlainText(generar_ruta_imprimible(est_diag))
        self.lbl_estado.setText(f"{diag.mensaje} (f = {res.mejor_eval.f:.4f})")

        destino_valido = (
            Path(directorio_salidas)
            if isinstance(directorio_salidas, (str, Path))
            else Path(tempfile.mkdtemp(prefix="aedesgen_gui_"))
        )
        curva_png = graficar_curva_aptitud(res.historial, destino_valido / "curva_aptitud.png")
        salidas_top3 = generar_salidas_top3(res, esc, destino_valido / "top3")

        self._mostrar_imagen(self.lbl_img_curva, curva_png)
        if salidas_top3["rutas"]:
            self._mostrar_imagen(self.lbl_img_rutas, salidas_top3["rutas"][0])
        if salidas_top3["exposicion"]:
            self._mostrar_imagen(self.lbl_img_expo, salidas_top3["exposicion"][0])
        if salidas_top3["curvas"]:
            self._mostrar_imagen(self.lbl_img_conc, salidas_top3["curvas"][0])

        if isinstance(directorio_salidas, (str, Path)):
            exportar_csv_generaciones(res.historial, destino_valido / "generaciones.csv")
            exportar_tabla_top3(res, destino_valido / "top3.csv", e_min=cfg.E_min)
            generar_ruta_imprimible(res.mejor_estrategia, destino_valido / "itinerario.txt")
            exportar_riesgo_csv(esc, destino_valido / "rejilla_riesgo.csv")
            if generar_video:
                generar_video_simulacion_ag(esc, res, destino_valido / "simulacion_ag.mp4", fps=4)
            self.lbl_estado.setText(
                f"Exportado en {destino_valido} · {diag.mensaje}"
            )

        return res

    def _mostrar_diagnostico(self, diag: DiagnosticoPlan) -> None:
        estilos = {
            "cumple": "padding: 8px; border-radius: 4px; background-color: #dcfce7; color: #14532d; font-weight: 600;",
            "insuficiente": "padding: 8px; border-radius: 4px; background-color: #fef3c7; color: #78350f; font-weight: 600;",
            "infactible": "padding: 8px; border-radius: 4px; background-color: #fee2e2; color: #7f1d1d; font-weight: 600;",
        }
        self.lbl_diagnostico.setText(diag.mensaje)
        self.lbl_diagnostico.setStyleSheet(estilos.get(diag.estado, estilos["insuficiente"]))

    @staticmethod
    def _mostrar_imagen(label: QLabel, ruta_png: Path) -> None:
        pix = QPixmap(str(ruta_png))
        if not pix.isNull():
            label.setPixmap(
                pix.scaled(
                    420,
                    290,
                    Qt.AspectRatioMode.KeepAspectRatio,
                    Qt.TransformationMode.SmoothTransformation,
                )
            )


def lanzar_interfaz() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    ventana = VentanaAedesGen()
    ventana.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(lanzar_interfaz())
