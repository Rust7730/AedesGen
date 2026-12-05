"""Aplicación de escritorio PySide6 de AedesGen (§16–§17).

Distribución de la ventana:

- **Barra lateral** con los pasos de configuración agrupados (zona, mapa de riesgo,
  insecticida, operación y límites, algoritmo genético y opciones avanzadas).
- **Aviso de diagnóstico** (cumple / insuficiente / infactible) y **tarjetas** con los
  indicadores del plan: riesgo cubierto, unidades, insecticida, costo y aptitud.
- **Pestañas**: *Simulación* (vista principal: unidades recorriendo las calles con la nube de
  insecticida), *Evolución del AG* (gráficas), *Top 3*, *Itinerario* y *Editor de rejilla*.

El AG corre en un hilo aparte con barra de avance y botón para detenerlo, así la ventana no
se congela durante la corrida.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QThread, QTimer, Qt, Signal
from PySide6.QtGui import QColor, QPalette, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMainWindow,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from aedesgen.ag import (
    AnalisisEscenario,
    PlanEvaluado,
    ResultadoAG,
    analizar_escenario,
    decodificar_plan,
    ejecutar_ag,
    explorar_flota,
)
from aedesgen.aptitud import DiagnosticoPlan, EvaluacionObjetivos, diagnosticar_plan
from aedesgen.datos import (
    EscenarioCiudad,
    actualizar_riesgo_escenario,
    aplicar_csv_a_escenario,
    cargar_escenario_desde_archivo,
    construir_colonia_prueba_sintetica,
    construir_colonia_urbana_1km,
    exportar_riesgo_csv,
)
from aedesgen.decodificador.rutas import EstrategiaDecodificada, LimitesCromosoma
from aedesgen.interfaz.parametros import ConfiguracionInterfaz
from aedesgen.interfaz.vista_simulacion import VistaSimulacion, construir_datos_animacion
from aedesgen.salidas import (
    exportar_csv_generaciones,
    exportar_tabla_top3,
    generar_ruta_imprimible,
    generar_salidas_top3,
    generar_video_simulacion_ag,
    graficar_curva_aptitud,
)
from aedesgen.simulador.concentracion import ParametrosSimulador
from aedesgen.aptitud.evaluacion import ParametrosAptitud
from aedesgen.validacion_externa import construir_segunda_ciudad_sintetica

_RAIZ_PROYECTO = Path(__file__).resolve().parents[2]
_DIR_DATOS = _RAIZ_PROYECTO / "Datos"
RUTA_TUXTLA_GRAPHML = _DIR_DATOS / "tuxtla_sabinal.graphml"
RUTA_TUXTLA_RIO = _DIR_DATOS / "tuxtla_sabinal_rio.geojson"
RUTA_TUXTLA_CSV = _DIR_DATOS / "tuxtla_sabinal_focos.csv"

# Milisegundos por evaluación para estimar la duración antes de la primera corrida
_MS_POR_EVAL_INICIAL = 35.0

ESTILO = """
QMainWindow, QWidget#raiz, QWidget#lateral { background: #f8fafc; }
QWidget { font-size: 10pt; color: #0f172a; }
QGroupBox {
    background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px;
    margin-top: 14px; padding: 10px 8px 6px 8px; font-weight: 600;
}
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #0f766e; }
QGroupBox::indicator { width: 14px; height: 14px; }
QLabel#titulo { font-size: 17pt; font-weight: 700; color: #0f172a; }
QLabel#subtitulo { color: #64748b; }
QLabel#nota { color: #64748b; font-size: 9pt; }
QPushButton {
    background: #ffffff; border: 1px solid #cbd5e1; border-radius: 6px; padding: 6px 10px;
}
QPushButton:hover { background: #f1f5f9; }
QPushButton:disabled { color: #94a3b8; background: #f8fafc; }
QPushButton#primario {
    background: #0f766e; color: #ffffff; border: none; font-weight: 700; padding: 10px;
    font-size: 11pt;
}
QPushButton#primario:hover { background: #115e59; }
QPushButton#primario:disabled { background: #94a3b8; }
QPushButton#peligro { color: #b91c1c; border-color: #fecaca; }
QPushButton#peligro:disabled { color: #94a3b8; border-color: #e2e8f0; }
QDoubleSpinBox, QSpinBox { min-height: 24px; }
QDoubleSpinBox:disabled, QSpinBox:disabled { color: #94a3b8; }

QTabWidget::pane { border: 1px solid #e2e8f0; border-radius: 8px; background: #ffffff; top: -1px; }
QTabBar::tab {
    background: transparent; padding: 8px 14px; color: #475569; border: none;
    border-bottom: 2px solid transparent;
}
QTabBar::tab:selected { color: #0f766e; border-bottom: 2px solid #0f766e; font-weight: 600; }
QFrame#tarjeta { background: #ffffff; border: 1px solid #e2e8f0; border-radius: 8px; }
QLabel#tarjeta_titulo { color: #64748b; font-size: 9pt; }
QLabel#tarjeta_valor { font-size: 15pt; font-weight: 700; }
QLabel#tarjeta_detalle { color: #64748b; font-size: 8.5pt; }
QProgressBar {
    border: 1px solid #cbd5e1; border-radius: 5px; background: #ffffff; text-align: center;
    height: 16px;
}
QProgressBar::chunk { background: #14b8a6; border-radius: 4px; }
QTableWidget { gridline-color: #e2e8f0; background: #ffffff; }
QHeaderView::section { background: #f1f5f9; border: none; padding: 5px; font-weight: 600; }
QScrollArea { border: none; background: transparent; }
"""

_ESTILOS_DIAGNOSTICO = {
    "cumple": ("#dcfce7", "#14532d", "#86efac", "✔"),
    "insuficiente": ("#fef3c7", "#78350f", "#fcd34d", "!"),
    "infactible": ("#fee2e2", "#7f1d1d", "#fca5a5", "✖"),
    "neutro": ("#f1f5f9", "#334155", "#e2e8f0", "i"),
}


def aplicar_tema_claro(app: QApplication) -> None:
    """Fuerza el estilo Fusion con paleta clara.

    Con Windows en modo oscuro, Qt toma una paleta oscura y los campos quedaban con fondo negro
    y texto oscuro (ilegibles). La interfaz se diseñó en claro, así que se fija aquí.
    """
    app.setStyle("Fusion")
    hints = app.styleHints()
    if hasattr(hints, "setColorScheme") and hasattr(Qt, "ColorScheme"):
        hints.setColorScheme(Qt.ColorScheme.Light)
    pal = QPalette()
    colores = {
        QPalette.ColorRole.Window: "#f8fafc",
        QPalette.ColorRole.WindowText: "#0f172a",
        QPalette.ColorRole.Base: "#ffffff",
        QPalette.ColorRole.AlternateBase: "#f1f5f9",
        QPalette.ColorRole.Text: "#0f172a",
        QPalette.ColorRole.PlaceholderText: "#94a3b8",
        QPalette.ColorRole.Button: "#ffffff",
        QPalette.ColorRole.ButtonText: "#0f172a",
        QPalette.ColorRole.BrightText: "#ffffff",
        QPalette.ColorRole.Highlight: "#0f766e",
        QPalette.ColorRole.HighlightedText: "#ffffff",
        QPalette.ColorRole.ToolTipBase: "#ffffff",
        QPalette.ColorRole.ToolTipText: "#0f172a",
        QPalette.ColorRole.Link: "#0f766e",
    }
    for rol, color in colores.items():
        pal.setColor(QPalette.ColorGroup.All, rol, QColor(color))
    for rol in (QPalette.ColorRole.Text, QPalette.ColorRole.WindowText, QPalette.ColorRole.ButtonText):
        pal.setColor(QPalette.ColorGroup.Disabled, rol, QColor("#94a3b8"))
    pal.setColor(QPalette.ColorGroup.Disabled, QPalette.ColorRole.Base, QColor("#f1f5f9"))
    app.setPalette(pal)


@dataclass
class PaqueteResultado:
    """Todo lo calculado en una corrida (en el hilo de trabajo) para mostrarlo en la ventana."""

    res: ResultadoAG
    escenario: EscenarioCiudad
    cfg: ConfiguracionInterfaz
    limites: LimitesCromosoma
    params_sim: ParametrosSimulador
    params_apt: ParametrosAptitud
    diagnostico: DiagnosticoPlan
    curva_png: Path
    salidas_top3: dict
    segundos: float


def calcular_corrida(
    esc: EscenarioCiudad,
    cfg: ConfiguracionInterfaz,
    al_terminar_generacion=None,
) -> PaqueteResultado:
    """Corre el AG, diagnostica el plan y genera las gráficas (sin tocar widgets)."""
    t0 = time.perf_counter()
    if abs(cfg.dx - esc.rejilla.dx) > 1e-9:
        # Un mapa editado o cargado conserva su rejilla: la física debe usar ese mismo Δx
        cfg = replace(cfg, dx=esc.rejilla.dx)
    lim = cfg.a_limites_cromosoma(esc.rejilla)
    p_sim = cfg.a_parametros_simulador()
    p_apt = cfg.a_parametros_aptitud()
    res = ejecutar_ag(
        esc, lim, p_sim, p_apt, cfg.a_parametros_ag(),
        guardar_historial_mejor=True,
        al_terminar_generacion=al_terminar_generacion,
    )
    diag = diagnosticar_plan(
        res.mejor_eval,
        p_apt,
        longitud_ref_unidad_km=(cfg.v_kmh * cfg.duracion_max_ruta_min) / 60.0,
        estrategia=res.mejor_estrategia,
        limites=lim,
        alternativa_cumple=res.alternativa_cumple[1:] if res.alternativa_cumple else None,
        alternativa_factible=res.alternativa_factible[1:] if res.alternativa_factible else None,
    )
    destino = Path(tempfile.mkdtemp(prefix="aedesgen_gui_"))
    curva_png = graficar_curva_aptitud(res.historial, destino / "curva_aptitud.png")
    salidas_top3 = generar_salidas_top3(res, esc, destino / "top3")
    return PaqueteResultado(
        res=res, escenario=esc, cfg=cfg, limites=lim, params_sim=p_sim, params_apt=p_apt,
        diagnostico=diag, curva_png=curva_png, salidas_top3=salidas_top3,
        segundos=time.perf_counter() - t0,
    )


class HiloOptimizacion(QThread):
    """Ejecuta ``calcular_corrida`` fuera del hilo de la interfaz."""

    avance = Signal(int, int, float, int)  # generación, máx. generaciones, mejor f, evaluaciones
    terminado = Signal(object)
    fallo = Signal(str)

    def __init__(self, esc: EscenarioCiudad, cfg: ConfiguracionInterfaz) -> None:
        super().__init__()
        self.esc = esc
        self.cfg = cfg
        self._detener = False

    def detener(self) -> None:
        self._detener = True

    def run(self) -> None:  # noqa: D401 (API de Qt)
        def al_terminar(registro, n_eval):
            self.avance.emit(registro.generacion + 1, self.cfg.max_generaciones, registro.mejor_f, n_eval)
            return not self._detener

        try:
            self.terminado.emit(calcular_corrida(self.esc, self.cfg, al_terminar))
        except Exception as exc:  # se muestra en la ventana en vez de cerrar la app
            self.fallo.emit(f"{type(exc).__name__}: {exc}")


class HiloExploracion(QThread):
    """Corre el AG con 1, 2, …, U unidades (sin topes) para el análisis de presupuesto y flota."""

    avance = Signal(int, int)
    terminado = Signal(object)
    fallo = Signal(str)

    def __init__(self, paquete: "PaqueteResultado", U_max: int) -> None:
        super().__init__()
        self.paquete = paquete
        self.U_max = U_max
        self._detener = False

    def detener(self) -> None:
        self._detener = True

    def run(self) -> None:  # noqa: D401 (API de Qt)
        p = self.paquete

        def al_avanzar(n, total):
            self.avance.emit(n, total)
            return not self._detener

        try:
            planes = explorar_flota(
                p.escenario, p.limites, p.params_sim, p.params_apt, self.U_max, al_avanzar=al_avanzar
            )
            self.terminado.emit(planes)
        except Exception as exc:
            self.fallo.emit(f"{type(exc).__name__}: {exc}")


class Tarjeta(QFrame):
    """Indicador compacto: título, valor grande y una línea de detalle."""

    def __init__(self, titulo: str) -> None:
        super().__init__()
        self.setObjectName("tarjeta")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(12, 8, 12, 8)
        lay.setSpacing(1)
        self.lbl_titulo = QLabel(titulo)
        self.lbl_titulo.setObjectName("tarjeta_titulo")
        self.lbl_valor = QLabel("—")
        self.lbl_valor.setObjectName("tarjeta_valor")
        self.lbl_detalle = QLabel(" ")
        self.lbl_detalle.setObjectName("tarjeta_detalle")
        for w in (self.lbl_titulo, self.lbl_valor, self.lbl_detalle):
            lay.addWidget(w)

    def fijar(self, valor: str, detalle: str = " ", color: str = "#0f172a") -> None:
        self.lbl_valor.setText(valor)
        self.lbl_valor.setStyleSheet(f"color: {color};")
        self.lbl_detalle.setText(detalle)


def _mxn(monto: float) -> str:
    return "$" + f"{round(float(monto)):,}".replace(",", " ")


class VentanaAedesGen(QMainWindow):
    """Ventana principal de AedesGen (100 % local, sin servidor)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AedesGen · Optimización de rutas de fumigación")
        app = QApplication.instance()
        if app is not None:
            aplicar_tema_claro(app)
        # Tamaño acorde a la pantalla (con escala de Windows al 125–150 % 1440×900 no cabe)
        pantalla = self.screen().availableGeometry() if self.screen() is not None else None
        if pantalla is not None:
            self.resize(min(1440, int(0.95 * pantalla.width())), min(900, int(0.9 * pantalla.height())))
        else:
            self.resize(1440, 900)
        self.setStyleSheet(ESTILO)

        self.escenario_actual: EscenarioCiudad | None = None
        self.escenario_personalizado: bool = False
        self.ultimo_resultado: ResultadoAG | None = None
        self.ultimo_diagnostico: DiagnosticoPlan | None = None
        self.ultimo_paquete: PaqueteResultado | None = None
        self._planes: list[tuple[str, EstrategiaDecodificada]] = []
        self._hilo: HiloOptimizacion | None = None
        self._hilo_flota: HiloExploracion | None = None
        self._ms_por_eval = _MS_POR_EVAL_INICIAL
        self._planes_exploracion: list[PlanEvaluado] = []
        self.ultimo_analisis: AnalisisEscenario | None = None

        cfg_def = ConfiguracionInterfaz()

        raiz = QWidget()
        raiz.setObjectName("raiz")
        lay_raiz = QHBoxLayout(raiz)
        lay_raiz.setContentsMargins(12, 12, 12, 12)
        lay_raiz.setSpacing(12)

        # ------------------------------------------------------------------ barra lateral
        lateral = QWidget()
        lateral.setObjectName("lateral")
        lay_lat = QVBoxLayout(lateral)
        lay_lat.setContentsMargins(0, 0, 6, 0)
        lay_lat.setSpacing(6)

        titulo = QLabel("AedesGen")
        titulo.setObjectName("titulo")
        sub = QLabel("Rutas de fumigación optimizadas con algoritmo genético")
        sub.setObjectName("subtitulo")
        sub.setWordWrap(True)
        lay_lat.addWidget(titulo)
        lay_lat.addWidget(sub)

        # 1. Zona
        g_zona = QGroupBox("1 · Zona a fumigar")
        lz = QVBoxLayout(g_zona)
        self.combo_ciudad = QComboBox()
        self.combo_ciudad.addItems(
            [
                "Colonia urbana 1.2 × 1.2 km (3 focos)",
                "Tuxtla Gutiérrez · Río Sabinal (calles reales)",
                "Segunda ciudad sintética (sin criaderos)",
                "Colonia compacta 400 × 400 m (prueba rápida)",
            ]
        )
        self.combo_ciudad.currentIndexChanged.connect(self._on_cambio_ciudad)
        lz.addWidget(self.combo_ciudad)
        fila = QHBoxLayout()
        self.btn_cargar_calles = QPushButton("Calles (GraphML/GeoJSON)…")
        self.btn_cargar_calles.setToolTip("Cargar las calles de otra colonia descargadas de OpenStreetMap")
        self.btn_cargar_calles.clicked.connect(lambda _c=False: self._dialogo_cargar_calles())
        self.btn_cargar_csv = QPushButton("Focos / riesgo (CSV)…")
        self.btn_cargar_csv.setToolTip(
            "CSV con columnas lon,lat[,peso] o x,y[,peso] (focos) o fila,col,riesgo (celdas)"
        )
        self.btn_cargar_csv.clicked.connect(lambda _c=False: self._dialogo_cargar_csv())
        fila.addWidget(self.btn_cargar_calles)
        fila.addWidget(self.btn_cargar_csv)
        lz.addLayout(fila)
        self.lbl_zona = QLabel(" ")
        self.lbl_zona.setObjectName("nota")
        self.lbl_zona.setWordWrap(True)
        lz.addWidget(self.lbl_zona)
        lay_lat.addWidget(g_zona)

        # 2. Mapa de riesgo
        g_riesgo = QGroupBox("2 · ¿Dónde hay más riesgo?")
        fr = QFormLayout(g_riesgo)
        self.spin_w_rio = self._dbl(0.0, 1.0, cfg_def.w_rio, 0.05)
        self.spin_w_agua = self._dbl(0.0, 1.0, cfg_def.w_agua, 0.05)
        self.spin_w_pob = self._dbl(0.0, 1.0, cfg_def.w_poblacion, 0.05)
        self.spin_w_cria = self._dbl(0.0, 1.0, cfg_def.w_criaderos, 0.05)
        fr.addRow("Cercanía a río", self.spin_w_rio)
        fr.addRow("Agua estancada", self.spin_w_agua)
        fr.addRow("Densidad de población", self.spin_w_pob)
        fr.addRow("Criaderos / focos", self.spin_w_cria)
        self.lbl_pesos_efectivos = QLabel(" ")
        self.lbl_pesos_efectivos.setObjectName("nota")
        self.lbl_pesos_efectivos.setWordWrap(True)
        fr.addRow(self.lbl_pesos_efectivos)
        lay_lat.addWidget(g_riesgo)

        # 3. Insecticida
        g_ins = QGroupBox("3 · Insecticida (etiqueta)")
        fi = QFormLayout(g_ins)
        self.spin_tasa = self._dbl(0.01, 10.0, cfg_def.tasa_l_ha, 0.05, " L/ha")
        self.spin_franja = self._dbl(5.0, 300.0, cfg_def.ancho_franja_m, 5.0, " m")
        fi.addRow("Dosis de etiqueta", self.spin_tasa)
        fi.addRow("Ancho de franja", self.spin_franja)
        self.lbl_franja = QLabel(" ")
        self.lbl_franja.setObjectName("nota")
        self.lbl_franja.setWordWrap(True)
        fi.addRow(self.lbl_franja)
        self.spin_franja.setToolTip("Ancho que cubre la nube de un equipo ULV; las etiquetas usan 30–100 m.")
        self.spin_franja.valueChanged.connect(lambda _v: self._revisar_franja())
        lay_lat.addWidget(g_ins)

        # 4. Operación y límites
        g_op = QGroupBox("4 · Flota y límites de la jornada")
        fo = QFormLayout(g_op)
        self.spin_U = self._int(1, 8, cfg_def.U)
        self.spin_U.setToolTip("Unidades disponibles; el AG decide cuántas salen")
        self.spin_v = self._dbl(5.0, 40.0, cfg_def.v_kmh, 1.0, " km/h")
        self.spin_tanque = self._dbl(1.0, 200.0, cfg_def.V_tanque, 1.0, " L")
        self.spin_B = self._dbl(500.0, 500000.0, cfg_def.B, 250.0, " MXN")
        self.spin_Qmax = self._dbl(1.0, 500.0, cfg_def.Q_max, 2.0, " L")
        self.spin_E_min = self._dbl(0.0, 100.0, cfg_def.E_min * 100.0, 5.0, " %")
        fo.addRow("Unidades disponibles", self.spin_U)
        fo.addRow("Velocidad", self.spin_v)
        fo.addRow("Tanque por unidad", self.spin_tanque)
        fo.addRow("Presupuesto", self.spin_B)
        fo.addRow("Insecticida máximo", self.spin_Qmax)
        fo.addRow("Meta de riesgo cubierto", self.spin_E_min)
        lay_lat.addWidget(g_op)

        # 5. Algoritmo genético
        g_ag = QGroupBox("5 · Algoritmo genético")
        fa = QFormLayout(g_ag)
        self.spin_pob = self._int(4, 200, cfg_def.poblacion)
        self.spin_gen = self._int(1, 300, cfg_def.max_generaciones)
        self.spin_paciencia = self._int(1, 300, cfg_def.paciencia_paro)
        self.spin_semilla = self._int(0, 999999, cfg_def.semilla)
        fa.addRow("Población", self.spin_pob)
        fa.addRow("Generaciones máx.", self.spin_gen)
        fa.addRow("Paciencia de paro", self.spin_paciencia)
        fa.addRow("Semilla", self.spin_semilla)
        self.lbl_estimacion = QLabel(" ")
        self.lbl_estimacion.setObjectName("nota")
        self.lbl_estimacion.setWordWrap(True)
        fa.addRow(self.lbl_estimacion)
        lay_lat.addWidget(g_ag)

        # 6. Estrategias del AG (selección, cruza, mutación y reemplazo)
        g_est = QGroupBox("6 · Estrategias del AG")
        fe = QFormLayout(g_est)
        self.combo_seleccion = QComboBox()
        self.combo_seleccion.addItem("Torneo", "torneo")
        self.combo_seleccion.addItem("Ruleta proporcional", "ruleta")
        self.combo_seleccion.addItem("Ranking lineal", "ranking")
        self.spin_k_torneo = self._int(2, 20, cfg_def.k_torneo)

        self.combo_cruza = QComboBox()
        self.combo_cruza.addItem("BLX-α", "blx")
        self.combo_cruza.addItem("Aritmética", "aritmetica")
        self.combo_cruza.addItem("Uniforme", "uniforme")
        self.spin_prob_cruza = self._dbl(0.0, 1.0, cfg_def.prob_cruza, 0.05)
        self.spin_alpha_blx = self._dbl(0.0, 2.0, cfg_def.alpha_blx, 0.05)

        self.combo_mutacion = QComboBox()
        self.combo_mutacion.addItem("Gaussiana", "gaussiana")
        self.combo_mutacion.addItem("Uniforme", "uniforme")
        self.spin_prob_mutacion = self._dbl(0.0, 1.0, cfg_def.prob_mutacion, 0.01)
        self.spin_sigma_rel = self._dbl(0.01, 1.0, cfg_def.sigma_rel, 0.02)

        self.combo_reemplazo = QComboBox()
        self.combo_reemplazo.addItem("Generacional con élite", "elitismo")
        self.combo_reemplazo.addItem("(μ + λ) elitista", "mu_mas_lambda")
        self.spin_elitismo = self._int(0, 50, cfg_def.elitismo)

        fe.addRow("Selección", self.combo_seleccion)
        fe.addRow("Tamaño de torneo (k)", self.spin_k_torneo)
        fe.addRow("Cruza", self.combo_cruza)
        fe.addRow("Probabilidad de cruza (p_c)", self.spin_prob_cruza)
        fe.addRow("α de BLX", self.spin_alpha_blx)
        fe.addRow("Mutación", self.combo_mutacion)
        fe.addRow("Probabilidad de mutación (p_m)", self.spin_prob_mutacion)
        fe.addRow("Desviación σ relativa", self.spin_sigma_rel)
        fe.addRow("Reemplazo", self.combo_reemplazo)
        fe.addRow("Élite (individuos)", self.spin_elitismo)

        self.combo_seleccion.currentIndexChanged.connect(self._actualizar_controles_estrategias)
        self.combo_cruza.currentIndexChanged.connect(self._actualizar_controles_estrategias)
        self.combo_mutacion.currentIndexChanged.connect(self._actualizar_controles_estrategias)
        self.combo_reemplazo.currentIndexChanged.connect(self._actualizar_controles_estrategias)
        self._actualizar_controles_estrategias()
        lay_lat.addWidget(g_est)

        # Avanzado (plegable)
        self.g_avanzado = QGroupBox("Opciones avanzadas del modelo")
        self.g_avanzado.setCheckable(True)
        self.g_avanzado.setChecked(False)
        fav = QFormLayout(self.g_avanzado)
        self.spin_dx = self._dbl(10.0, 100.0, cfg_def.dx, 5.0, " m")
        self.spin_dt = self._dbl(1.0, 60.0, cfg_def.dt, 1.0, " s")
        self.spin_ell = self._dbl(20.0, 500.0, cfg_def.ell, 10.0, " m")
        fav.addRow("Tamaño de celda Δx", self.spin_dx)
        fav.addRow("Paso de simulación Δt", self.spin_dt)
        fav.addRow("Alcance de influencia ℓ", self.spin_ell)
        self._contenido_avanzado = [self.spin_dx, self.spin_dt, self.spin_ell]
        self.g_avanzado.toggled.connect(self._on_avanzado)
        self._on_avanzado(False)
        lay_lat.addWidget(self.g_avanzado)
        lay_lat.addStretch(1)

        scroll_lat = QScrollArea()
        scroll_lat.setWidgetResizable(True)
        scroll_lat.setWidget(lateral)
        scroll_lat.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll_lat.setMinimumWidth(410)
        self._panel_config = scroll_lat

        # Acciones fijas al pie de la barra lateral
        pie = QWidget()
        lay_pie = QVBoxLayout(pie)
        lay_pie.setContentsMargins(0, 6, 6, 0)
        self.btn_ejecutar = QPushButton("▶  Optimizar rutas")
        self.btn_ejecutar.setObjectName("primario")
        self.btn_ejecutar.clicked.connect(lambda _c=False: self.iniciar_optimizacion())
        self.btn_detener = QPushButton("Detener y usar lo mejor encontrado")
        self.btn_detener.setObjectName("peligro")
        self.btn_detener.setEnabled(False)
        self.btn_detener.clicked.connect(lambda _c=False: self.detener_optimizacion())
        self.barra_avance = QProgressBar()
        self.barra_avance.setRange(0, 100)
        self.barra_avance.setValue(0)
        self.barra_avance.setFormat("Listo")
        fila_exp = QHBoxLayout()
        self.btn_exportar = QPushButton("Exportar resultados…")
        self.btn_exportar.setToolTip("PNG, CSV (generaciones y top 3), itinerario y rejilla")
        self.btn_exportar.clicked.connect(lambda _c=False: self._dialogo_exportar())
        self.btn_video = QPushButton("Video MP4…")
        self.btn_video.clicked.connect(lambda _c=False: self._dialogo_video())
        fila_exp.addWidget(self.btn_exportar)
        fila_exp.addWidget(self.btn_video)
        self.lbl_estado = QLabel("Elige una zona y pulsa «Optimizar rutas».")
        self.lbl_estado.setObjectName("nota")
        self.lbl_estado.setWordWrap(True)
        for w in (self.btn_ejecutar, self.btn_detener, self.barra_avance):
            lay_pie.addWidget(w)
        lay_pie.addLayout(fila_exp)
        lay_pie.addWidget(self.lbl_estado)

        col_izq = QWidget()
        lay_izq = QVBoxLayout(col_izq)
        lay_izq.setContentsMargins(0, 0, 0, 0)
        lay_izq.addWidget(scroll_lat, stretch=1)
        lay_izq.addWidget(pie)

        # ------------------------------------------------------------------ panel principal
        principal = QWidget()
        lay_pri = QVBoxLayout(principal)
        lay_pri.setContentsMargins(0, 0, 0, 0)
        lay_pri.setSpacing(10)

        self.lbl_diagnostico = QLabel("Ejecuta la optimización para evaluar el plan frente a los límites y la meta.")
        self.lbl_diagnostico.setWordWrap(True)
        self._estilo_diagnostico("neutro")
        lay_pri.addWidget(self.lbl_diagnostico)

        fila_kpi = QHBoxLayout()
        self.kpi_riesgo = Tarjeta("Riesgo cubierto")
        self.kpi_unidades = Tarjeta("Unidades en ruta")
        self.kpi_insecticida = Tarjeta("Insecticida")
        self.kpi_costo = Tarjeta("Costo de operación")
        self.kpi_aptitud = Tarjeta("Aptitud del plan (f)")
        for t in (self.kpi_riesgo, self.kpi_unidades, self.kpi_insecticida, self.kpi_costo, self.kpi_aptitud):
            fila_kpi.addWidget(t)
        lay_pri.addLayout(fila_kpi)

        self.tabs = QTabWidget()

        # Pestaña Simulación (principal)
        self.vista_sim = VistaSimulacion()
        self.vista_sim.plan_cambiado.connect(self._on_plan_cambiado)
        self.tabs.addTab(self.vista_sim, "Simulación de la jornada")

        # Pestaña Presupuesto y flota («¿qué pasaría si…?»)
        panel_flota = QWidget()
        lay_flota = QVBoxLayout(panel_flota)
        self.lbl_flota_resumen = QLabel("Optimiza las rutas para ver cuánto presupuesto y cuántas unidades hacen falta.")
        self.lbl_flota_resumen.setWordWrap(True)
        self.lbl_flota_resumen.setTextFormat(Qt.TextFormat.RichText)
        self.lbl_flota_resumen.setStyleSheet(
            "background: #f0fdfa; border: 1px solid #99f6e4; border-radius: 8px; padding: 10px; font-size: 10.5pt;"
        )
        nota_flota = QLabel(
            "Cambia el presupuesto, el insecticida máximo, la meta o las unidades disponibles en la barra "
            "lateral: el plan, el aviso y los indicadores se recalculan al instante con los planes que el AG "
            "ya evaluó. Doble clic en una fila para ver ese plan en la simulación."
        )
        nota_flota.setObjectName("nota")
        nota_flota.setWordWrap(True)
        self.tabla_flota = QTableWidget(0, 7)
        self.tabla_flota.setHorizontalHeaderLabels(
            ["Unidades disponibles", "Usa", "Riesgo cubierto", "Insecticida", "Costo", "¿Alcanza el dinero?", "¿Cumple la meta?"]
        )
        self.tabla_flota.verticalHeader().setVisible(False)
        self.tabla_flota.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabla_flota.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tabla_flota.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tabla_flota.cellDoubleClicked.connect(lambda fila, _c: self.ver_opcion_flota(fila))
        self.fig_flota = Figure(figsize=(6, 2.6), dpi=96)
        self.canvas_flota = FigureCanvasQTAgg(self.fig_flota)
        self.canvas_flota.setMinimumHeight(220)
        fila_btn = QHBoxLayout()
        self.btn_explorar = QPushButton("Explorar flota de 1 a N unidades")
        self.btn_explorar.setToolTip(
            "Corre el AG con 1, 2, … unidades sin tope de presupuesto ni de insecticida para conocer "
            "la mejor cobertura de cada tamaño de flota y su costo."
        )
        self.btn_explorar.clicked.connect(lambda _c=False: self.iniciar_exploracion_flota())
        self.btn_optimizar_escenario = QPushButton("Optimizar de nuevo con estos valores")
        self.btn_optimizar_escenario.clicked.connect(lambda _c=False: self.iniciar_optimizacion())
        fila_btn.addWidget(self.btn_explorar)
        fila_btn.addWidget(self.btn_optimizar_escenario)
        fila_btn.addStretch(1)
        lay_flota.addWidget(self.lbl_flota_resumen)
        lay_flota.addWidget(nota_flota)
        lay_flota.addLayout(fila_btn)
        lay_flota.addWidget(self.canvas_flota, stretch=2)
        lay_flota.addWidget(self.tabla_flota, stretch=2)
        self.tab_flota = panel_flota
        self.tabs.addTab(panel_flota, "Presupuesto y flota")

        # Pestaña Evolución del AG (gráficas)
        panel_graf = QWidget()
        grid_graf = QGridLayout(panel_graf)
        self.lbl_img_rutas = QLabel("Mapa de riesgo y rutas del mejor plan")
        self.lbl_img_expo = QLabel("Exposición acumulada al insecticida")
        self.lbl_img_curva = QLabel("Evolución de la aptitud (mejor, media y peor)")
        self.lbl_img_conc = QLabel("Concentración en celdas de la ruta")
        for lbl in (self.lbl_img_rutas, self.lbl_img_expo, self.lbl_img_curva, self.lbl_img_conc):
            lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
            lbl.setMinimumSize(300, 220)
            lbl.setObjectName("nota")
        grid_graf.addWidget(self.lbl_img_curva, 0, 0)
        grid_graf.addWidget(self.lbl_img_rutas, 0, 1)
        grid_graf.addWidget(self.lbl_img_expo, 1, 0)
        grid_graf.addWidget(self.lbl_img_conc, 1, 1)
        scroll_graf = QScrollArea()
        scroll_graf.setWidgetResizable(True)
        scroll_graf.setWidget(panel_graf)
        self.tabs.addTab(scroll_graf, "Evolución del AG y gráficas")

        # Pestaña Top 3
        panel_top = QWidget()
        lay_top = QVBoxLayout(panel_top)
        self.tabla_top3 = QTableWidget(0, 8)
        self.tabla_top3.setHorizontalHeaderLabels(
            ["Plan", "Estado", "Unidades", "Riesgo cubierto", "Insecticida", "Desperdicio", "Costo", "Aptitud f"]
        )
        self.tabla_top3.verticalHeader().setVisible(False)
        self.tabla_top3.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.tabla_top3.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.tabla_top3.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.tabla_top3.cellDoubleClicked.connect(lambda fila, _c: self._ver_plan_en_simulacion(fila))
        nota_top = QLabel(
            "Los 3 planes son distintos entre sí: usan otro número de unidades o comparten a lo más "
            "la mitad de las calles fumigadas. Doble clic en un plan para verlo en la simulación."
        )
        nota_top.setObjectName("nota")
        nota_top.setWordWrap(True)
        self.txt_resumen = QTextEdit()
        self.txt_resumen.setReadOnly(True)
        lay_top.addWidget(self.tabla_top3, stretch=2)
        lay_top.addWidget(nota_top)
        lay_top.addWidget(self.txt_resumen, stretch=1)
        self.tabs.addTab(panel_top, "Top 3 de planes")

        # Pestaña Itinerario
        self.txt_itinerario = QTextEdit()
        self.txt_itinerario.setReadOnly(True)
        self.txt_itinerario.setStyleSheet("font-family: Consolas, 'DejaVu Sans Mono', monospace;")
        self.tabs.addTab(self.txt_itinerario, "Itinerario para las brigadas")

        # Pestaña Editor de rejilla
        panel_grid = QWidget()
        layout_grid = QVBoxLayout(panel_grid)
        barra_grid = QHBoxLayout()
        self.btn_cargar_rejilla = QPushButton("Mostrar rejilla de la zona")
        self.btn_cargar_rejilla.clicked.connect(lambda _c=False: self.cargar_escenario_actual())
        self.btn_marcar_criadero = QPushButton("Marcar selección como criadero")
        self.btn_marcar_criadero.clicked.connect(lambda _c=False: self.marcar_celda_criadero())
        self.btn_aplicar_rejilla = QPushButton("Aplicar cambios")
        self.btn_aplicar_rejilla.clicked.connect(lambda _c=False: self.aplicar_ediciones_rejilla())
        self.btn_exportar_csv_grid = QPushButton("Exportar rejilla a CSV…")
        self.btn_exportar_csv_grid.clicked.connect(lambda _c=False: self._dialogo_exportar_rejilla())
        for btn in (self.btn_cargar_rejilla, self.btn_marcar_criadero, self.btn_aplicar_rejilla, self.btn_exportar_csv_grid):
            barra_grid.addWidget(btn)
        layout_grid.addLayout(barra_grid)
        nota_grid = QLabel(
            "Cada celda es el índice de riesgo R (0 a 1). Edita un valor y pulsa «Aplicar cambios»; "
            "1.00 marca un criadero. La fila 0 es el borde norte."
        )
        nota_grid.setObjectName("nota")
        nota_grid.setWordWrap(True)
        layout_grid.addWidget(nota_grid)
        self.tabla_rejilla = QTableWidget()
        layout_grid.addWidget(self.tabla_rejilla)
        self.tabs.addTab(panel_grid, "Editor de rejilla")

        lay_pri.addWidget(self.tabs, stretch=1)

        divisor = QSplitter(Qt.Orientation.Horizontal)
        divisor.addWidget(col_izq)
        divisor.addWidget(principal)
        divisor.setStretchFactor(0, 0)
        divisor.setStretchFactor(1, 1)
        divisor.setSizes([420, 1020])
        lay_raiz.addWidget(divisor)
        self.setCentralWidget(raiz)

        for sb in (self.spin_pob, self.spin_gen):
            sb.valueChanged.connect(lambda _v: self._actualizar_estimacion())
        # Límites de la jornada: se recalculan al instante con los planes ya evaluados
        self._timer_escenario = QTimer(self)
        self._timer_escenario.setSingleShot(True)
        self._timer_escenario.setInterval(250)
        self._timer_escenario.timeout.connect(self.reevaluar_escenario)
        for sb in (self.spin_B, self.spin_Qmax, self.spin_E_min, self.spin_U):
            sb.valueChanged.connect(lambda _v: self._timer_escenario.start())
        self.spin_U.valueChanged.connect(lambda _v: self._actualizar_texto_explorar())
        # Parámetros del modelo: cambiarlos invalida los resultados mostrados
        for sb in (self.spin_w_rio, self.spin_w_agua, self.spin_w_pob, self.spin_w_cria, self.spin_tasa,
                   self.spin_franja, self.spin_v, self.spin_tanque, self.spin_dx, self.spin_dt, self.spin_ell):
            sb.valueChanged.connect(lambda _v: self._timer_escenario.start())
        self._actualizar_estimacion()
        self._actualizar_texto_explorar()
        self._revisar_franja()
        self._limpiar_kpis()

    # ------------------------------------------------------------------ utilidades de widgets
    @staticmethod
    def _dbl(lo: float, hi: float, val: float, step: float, sufijo: str = "") -> QDoubleSpinBox:
        sb = QDoubleSpinBox()
        sb.setRange(lo, hi)
        sb.setValue(val)
        sb.setSingleStep(step)
        sb.setDecimals(2)
        if sufijo:
            sb.setSuffix(sufijo)
        return sb

    @staticmethod
    def _int(lo: int, hi: int, val: int) -> QSpinBox:
        sb = QSpinBox()
        sb.setRange(lo, hi)
        sb.setValue(val)
        return sb

    def _on_avanzado(self, visible: bool) -> None:
        for w in self._contenido_avanzado:
            w.setVisible(visible)
            etiqueta = self.g_avanzado.layout().labelForField(w)
            if etiqueta is not None:
                etiqueta.setVisible(visible)

    def _on_cambio_ciudad(self, _idx: int) -> None:
        self.escenario_personalizado = False
        self.escenario_actual = None
        self.lbl_zona.setText(" ")
        if self.ultimo_paquete is not None:
            self._timer_escenario.start()

    def _actualizar_estimacion(self) -> None:
        n = self.spin_pob.value() * self.spin_gen.value()
        minutos = n * self._ms_por_eval / 60000.0
        tiempo = f"~{minutos:.0f} min" if minutos >= 1.5 else f"~{minutos * 60:.0f} s"
        self.lbl_estimacion.setText(
            f"Hasta {n:,} evaluaciones ({tiempo}). Se detiene antes si deja de mejorar.".replace(",", " ")
        )

    def _estilo_diagnostico(self, estado: str) -> None:
        fondo, texto, borde, _ = _ESTILOS_DIAGNOSTICO.get(estado, _ESTILOS_DIAGNOSTICO["neutro"])
        self.lbl_diagnostico.setStyleSheet(
            f"padding: 10px 14px; border-radius: 8px; background: {fondo}; color: {texto}; "
            f"border: 1px solid {borde}; font-weight: 600; font-size: 10.5pt;"
        )

    def _mostrar_diagnostico(self, diag: DiagnosticoPlan) -> None:
        icono = _ESTILOS_DIAGNOSTICO.get(diag.estado, _ESTILOS_DIAGNOSTICO["neutro"])[3]
        self.lbl_diagnostico.setText(f"{icono}  {diag.mensaje}")
        self._estilo_diagnostico(diag.estado)

    def _limpiar_kpis(self) -> None:
        for t in (self.kpi_riesgo, self.kpi_unidades, self.kpi_insecticida, self.kpi_costo, self.kpi_aptitud):
            t.fijar("—", " ", "#94a3b8")

    def _actualizar_kpis(self, ev: EvaluacionObjetivos, cfg: ConfiguracionInterfaz) -> None:
        color_meta = "#15803d" if ev.factible and ev.E_hat + 1e-12 >= cfg.E_min else "#b45309"
        self.kpi_riesgo.fijar(f"{100 * ev.E_hat:.0f} %", f"meta {100 * cfg.E_min:.0f} %", color_meta)
        self.kpi_unidades.fijar(f"{ev.n_unidades_activas} de {cfg.U}", f"{ev.longitud_total_km:.1f} km recorridos")
        self.kpi_insecticida.fijar(f"{ev.Q:.1f} L", f"máximo {cfg.Q_max:.0f} L")
        self.kpi_costo.fijar(_mxn(ev.K), f"presupuesto {_mxn(cfg.B)}")
        self.kpi_aptitud.fijar(f"{ev.f:.3f}", f"desperdicio {100 * ev.W:.0f} %")

    def _actualizar_pesos_disponibles(self, esc: EscenarioCiudad) -> None:
        """Desactiva los pesos de capas que la zona no tiene y muestra los pesos efectivos."""
        mr = esc.mapa_riesgo
        capas = (
            (self.spin_w_rio, mr.capa_rio, "río"),
            (self.spin_w_agua, mr.capa_agua, "agua estancada"),
            (self.spin_w_pob, mr.capa_poblacion, "población"),
            (self.spin_w_cria, mr.capa_criaderos, "criaderos"),
        )
        faltan = []
        for spin, capa, nombre in capas:
            presente = bool(np.any(np.asarray(capa) > 0.0))
            spin.setEnabled(presente)
            spin.setToolTip("" if presente else f"Esta zona no tiene capa de {nombre}; el peso no se usa.")
            if not presente:
                faltan.append(nombre)
        nombres = ("río", "agua", "población", "criaderos")
        efectivos = " · ".join(
            f"{n} {w:.2f}" for n, w in zip(nombres, mr.pesos_efectivos) if w > 0.0
        )
        texto = f"Pesos usados: {efectivos or 'mapa cargado directamente'}."
        if self.escenario_personalizado:
            texto += " Este mapa fue editado o cargado: los pesos no se vuelven a aplicar hasta que elijas otra vez la zona."
        if faltan:
            texto += f" Sin datos de {', '.join(faltan)} en esta zona."
        self.lbl_pesos_efectivos.setText(texto)

    def _actualizar_controles_estrategias(self) -> None:
        """Habilita solo los parámetros que aplican a las estrategias seleccionadas."""
        self.spin_k_torneo.setEnabled(self.combo_seleccion.currentData() == "torneo")
        self.spin_alpha_blx.setEnabled(self.combo_cruza.currentData() == "blx")
        self.spin_sigma_rel.setEnabled(self.combo_mutacion.currentData() == "gaussiana")
        self.spin_elitismo.setEnabled(self.combo_reemplazo.currentData() == "elitismo")

    # ------------------------------------------------------------------ configuración y zona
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
            U=self.spin_U.value(),
            v_kmh=self.spin_v.value(),
            V_tanque=self.spin_tanque.value(),
            tasa_l_ha=self.spin_tasa.value(),
            ancho_franja_m=self.spin_franja.value(),
            B=self.spin_B.value(),
            Q_max=self.spin_Qmax.value(),
            E_min=self.spin_E_min.value() / 100.0,
            poblacion=self.spin_pob.value(),
            max_generaciones=self.spin_gen.value(),
            paciencia_paro=self.spin_paciencia.value(),
            semilla=self.spin_semilla.value(),
            metodo_seleccion=str(self.combo_seleccion.currentData()),
            k_torneo=self.spin_k_torneo.value(),
            metodo_cruza=str(self.combo_cruza.currentData()),
            prob_cruza=self.spin_prob_cruza.value(),
            alpha_blx=self.spin_alpha_blx.value(),
            metodo_mutacion=str(self.combo_mutacion.currentData()),
            prob_mutacion=self.spin_prob_mutacion.value(),
            sigma_rel=self.spin_sigma_rel.value(),
            metodo_reemplazo=str(self.combo_reemplazo.currentData()),
            elitismo=self.spin_elitismo.value(),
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
        self._actualizar_pesos_disponibles(esc)
        self.lbl_zona.setText(
            f"{esc.grafo.number_of_nodes()} esquinas · {esc.grafo.number_of_edges() // 2} calles · "
            f"rejilla {esc.rejilla.ny} × {esc.rejilla.nx} celdas de {esc.rejilla.dx:.0f} m"
        )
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
                verde = int(255 - 155 * val)
                azul = int(235 - 195 * val)
                item.setBackground(QColor(255, max(60, verde), max(40, azul)))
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
        self.lbl_estado.setText("Cambios de la rejilla aplicados al mapa de riesgo.")
        return self.escenario_actual

    def cargar_archivo_calles(self, ruta: Path) -> EscenarioCiudad:
        """Carga un grafo vial real desde GraphML o GeoJSON y lo fija como escenario activo."""
        cfg = self.leer_configuracion()
        esc = cargar_escenario_desde_archivo(Path(ruta), dx=cfg.dx, params_riesgo=cfg.a_parametros_riesgo())
        self.escenario_actual = esc
        self.escenario_personalizado = True
        self._poblar_tabla_rejilla(esc)
        self._actualizar_pesos_disponibles(esc)
        self.lbl_zona.setText(f"Calles cargadas: {Path(ruta).name}")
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
        self._actualizar_pesos_disponibles(self.escenario_actual)
        self.lbl_estado.setText(f"CSV aplicado al mapa de riesgo: {Path(ruta_csv).name}.")
        return self.escenario_actual

    def _dialogo_cargar_calles(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(
            self, "Seleccionar archivo de calles reales", "", "Mapas (*.graphml *.geojson *.json)"
        )
        if ruta:
            try:
                self.cargar_archivo_calles(Path(ruta))
            except Exception as exc:
                self._mostrar_error(f"No se pudo cargar el archivo de calles: {exc}")

    def _dialogo_cargar_csv(self) -> None:
        ruta, _ = QFileDialog.getOpenFileName(self, "Seleccionar CSV de riesgo o focos", "", "CSV (*.csv)")
        if ruta:
            try:
                self.cargar_archivo_csv(Path(ruta))
            except Exception as exc:
                self._mostrar_error(f"No se pudo aplicar el CSV: {exc}")

    def _dialogo_exportar_rejilla(self) -> None:
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar rejilla", "rejilla_riesgo.csv", "CSV (*.csv)")
        if ruta:
            self._exportar_rejilla_a_csv(Path(ruta))

    def _exportar_rejilla_a_csv(self, ruta_csv: Path) -> Path:
        esc = self.escenario_actual or self.cargar_escenario_actual()
        out = exportar_riesgo_csv(esc, ruta_csv)
        self.lbl_estado.setText(f"Rejilla exportada a {out}")
        return out

    # ------------------------------------------------------------------ optimización
    def iniciar_optimizacion(self) -> None:
        """Lanza el AG en segundo plano (botón «Optimizar rutas»)."""
        if self._hilo is not None and self._hilo.isRunning():
            return
        try:
            cfg = self.leer_configuracion()
            esc = self.cargar_escenario_actual()
        except Exception as exc:
            self._mostrar_error(f"Revisa los parámetros: {exc}")
            return
        self.vista_sim.pausar()
        self._bloquear_controles(True)
        self.barra_avance.setRange(0, cfg.max_generaciones)
        self.barra_avance.setValue(0)
        self.barra_avance.setFormat("Generación 0 de %m")
        self._estilo_diagnostico("neutro")
        self.lbl_diagnostico.setText("Optimizando rutas… puedes detener la búsqueda en cualquier momento.")
        self._hilo = HiloOptimizacion(esc, cfg)
        self._hilo.avance.connect(self._on_avance)
        self._hilo.terminado.connect(self._on_terminado)
        self._hilo.fallo.connect(self._on_fallo)
        self._hilo.start()

    def detener_optimizacion(self) -> None:
        for hilo in (self._hilo, self._hilo_flota):
            if hilo is not None:
                hilo.detener()
        self.btn_detener.setEnabled(False)
        self.barra_avance.setFormat("Deteniendo…")

    def esperar_optimizacion(self, timeout_s: float = 600.0) -> None:
        """Espera a que termine la corrida en segundo plano (uso en pruebas y scripts)."""
        app = QApplication.instance()
        inicio = time.perf_counter()
        while self._hilo is not None and time.perf_counter() - inicio < timeout_s:
            app.processEvents()
            self._hilo.wait(20) if self._hilo is not None else None
        app.processEvents()

    def _on_avance(self, gen: int, total: int, mejor_f: float, n_eval: int) -> None:
        self.barra_avance.setValue(gen)
        self.barra_avance.setFormat(f"Generación {gen} de {total} · mejor f = {mejor_f:.3f}")
        self.lbl_estado.setText(f"{n_eval:,} planes evaluados".replace(",", " "))

    def _on_terminado(self, paquete: PaqueteResultado) -> None:
        self._mostrar_paquete(paquete)
        self._fin_hilo()

    def _on_fallo(self, mensaje: str) -> None:
        self._mostrar_error(f"La optimización falló: {mensaje}")
        self._fin_hilo()

    def _fin_hilo(self) -> None:
        if self._hilo is not None:
            self._hilo.wait()
        self._hilo = None
        self._bloquear_controles(False)

    def _mostrar_error(self, mensaje: str) -> None:
        self._estilo_diagnostico("infactible")
        self.lbl_diagnostico.setText(f"✖  {mensaje}")
        self.lbl_estado.setText(mensaje)
        self.barra_avance.setFormat("Error")

    def ejecutar_optimizacion(
        self,
        directorio_salidas: Path | None = None,
        generar_video: bool = False,
    ) -> ResultadoAG:
        """Versión síncrona (pruebas y scripts): corre el AG, muestra resultados y exporta."""
        cfg = self.leer_configuracion()
        esc = self.cargar_escenario_actual()
        paquete = calcular_corrida(esc, cfg)
        self._mostrar_paquete(paquete)
        if isinstance(directorio_salidas, (str, Path)):
            self.exportar_resultados(Path(directorio_salidas), generar_video=generar_video)
        return paquete.res

    def _mostrar_paquete(self, paquete: PaqueteResultado) -> None:
        res, esc, cfg, diag = paquete.res, paquete.escenario, paquete.cfg, paquete.diagnostico
        self.escenario_actual = esc
        self.ultimo_resultado = res
        self.ultimo_diagnostico = diag
        self.ultimo_paquete = paquete
        if res.evaluaciones > 0:
            self._ms_por_eval = 1000.0 * paquete.segundos / res.evaluaciones
            self._actualizar_estimacion()

        self._mostrar_diagnostico(diag)
        ev_plan = diag.evaluacion or res.mejor_eval
        self._actualizar_kpis(ev_plan, cfg)

        motivo = {"estancamiento": "dejó de mejorar", "max_generaciones": "llegó al máximo",
                  "detenido": "detenido por el usuario"}.get(res.motivo_paro, res.motivo_paro)
        self.barra_avance.setRange(0, max(1, cfg.max_generaciones))
        self.barra_avance.setValue(res.generaciones_ejecutadas)
        self.barra_avance.setFormat(
            f"Listo · {res.generaciones_ejecutadas} generaciones ({motivo}) · {paquete.segundos:.0f} s"
        )

        # Planes reproducibles: top 3 y, si aplica, el plan alternativo del diagnóstico
        self._planes = []
        for i, (_, ev, est, _) in enumerate(res.top3, start=1):
            self._planes.append(
                (f"Top {i} · {ev.n_unidades_activas} u · {100 * ev.E_hat:.0f} %", est)
            )
        est_diag = res.mejor_estrategia
        if diag.usa_alternativa:
            alt = res.alternativa_cumple if diag.cumple_meta else res.alternativa_factible
            if alt is not None:
                est_diag = alt[2]
                etiqueta = "Plan que cumple la meta" if diag.cumple_meta else "Mejor plan factible"
                self._planes.insert(0, (f"{etiqueta} · {100 * alt[1].E_hat:.0f} %", est_diag))
        self.vista_sim.fijar_planes([n for n, _ in self._planes])
        self._cargar_plan_en_simulacion(0, reproducir=True)

        self._llenar_top3(res, cfg, diag)
        self.txt_itinerario.setPlainText(generar_ruta_imprimible(est_diag))

        self._mostrar_imagen(self.lbl_img_curva, paquete.curva_png)
        if paquete.salidas_top3.get("rutas"):
            self._mostrar_imagen(self.lbl_img_rutas, paquete.salidas_top3["rutas"][0])
        if paquete.salidas_top3.get("exposicion"):
            self._mostrar_imagen(self.lbl_img_expo, paquete.salidas_top3["exposicion"][0])
        if paquete.salidas_top3.get("curvas"):
            self._mostrar_imagen(self.lbl_img_conc, paquete.salidas_top3["curvas"][0])

        self._planes_exploracion = []
        self.spin_U.blockSignals(True)
        self.spin_U.setValue(cfg.U)
        self.spin_U.blockSignals(False)
        analisis = analizar_escenario(res.planes, paquete.params_apt, cfg.U, esc)
        self.ultimo_analisis = analisis
        self._llenar_flota(analisis)
        self._actualizar_texto_explorar()

        self.tabs.setCurrentWidget(self.vista_sim)
        self.lbl_estado.setText(f"{res.evaluaciones:,} planes evaluados.".replace(",", " "))

    def _llenar_top3(self, res: ResultadoAG, cfg: ConfiguracionInterfaz, diag: DiagnosticoPlan) -> None:
        self.tabla_top3.setRowCount(len(res.top3))
        lineas = [
            f"Estado: {diag.mensaje}",
            "",
            f"Escenario: {self.escenario_actual.nombre}",
            f"Pesos efectivos: {self.escenario_actual.mapa_riesgo.pesos_efectivos}",
            f"Etiqueta: q ∈ [{cfg.q_min:.2f}, {cfg.q_max:.2f}] L/km | κ = {cfg.kappa:.1f} m²/(L·s)",
            f"Meta Ê_min: {cfg.E_min * 100:.0f} % | Presupuesto B: {_mxn(cfg.B)} | Qmax: {cfg.Q_max:.1f} L",
            f"Evaluaciones del AG: {res.evaluaciones} | Generaciones: {res.generaciones_ejecutadas} "
            f"({res.motivo_paro}) | Semilla: {res.semilla}",
            "" if res.top3_diverso else "Aviso: no hubo 3 planes suficientemente distintos; se completó con los siguientes mejores.",
        ]
        for fila, (_, ev, _, _) in enumerate(res.top3):
            if not ev.factible:
                estado, color = "Viola límites", "#b91c1c"
            elif ev.cumple_meta:
                estado, color = "Cumple meta", "#15803d"
            else:
                estado, color = "Bajo la meta", "#b45309"
            valores = [
                f"Top {fila + 1}", estado, str(ev.n_unidades_activas), f"{100 * ev.E_hat:.1f} %",
                f"{ev.Q:.1f} L", f"{100 * ev.W:.0f} %", _mxn(ev.K), f"{ev.f:.4f}",
            ]
            for col, v in enumerate(valores):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if col == 1:
                    item.setForeground(QColor(color))
                self.tabla_top3.setItem(fila, col, item)
            lineas.append(
                f"Top #{fila + 1} [{estado}]: f={ev.f:.4f} | Ê={ev.E_hat:.4f} | Q={ev.Q:.2f} L | "
                f"W={ev.W:.4f} | K=${ev.K:.2f} | P={ev.P:.4f} | Nu={ev.n_unidades_activas}"
            )
        self.txt_resumen.setPlainText("\n".join(lineas))

    def _cargar_plan_en_simulacion(self, indice: int, reproducir: bool = True) -> None:
        paquete = self.ultimo_paquete
        if paquete is None or not (0 <= indice < len(self._planes)):
            return
        nombre, est = self._planes[indice]
        datos = construir_datos_animacion(
            paquete.escenario, est, paquete.limites, paquete.params_sim,
            v_tanque=paquete.params_apt.V_tanque, titulo=nombre.split(" · ")[0],
        )
        self.vista_sim.cargar(datos, reproducir=reproducir)

    def _on_plan_cambiado(self, indice: int) -> None:
        self._cargar_plan_en_simulacion(indice, reproducir=True)

    def _ver_plan_en_simulacion(self, fila_top3: int) -> None:
        desplazamiento = len(self._planes) - len(self.ultimo_resultado.top3) if self.ultimo_resultado else 0
        indice = fila_top3 + desplazamiento
        self.vista_sim.combo_plan.setCurrentIndex(indice)
        self.tabs.setCurrentWidget(self.vista_sim)


    # ------------------------------------------------------------------ escenarios «¿qué pasaría si…?»
    _CAMPOS_MODELO = (
        ("w_rio", "peso río"), ("w_agua", "peso agua"), ("w_poblacion", "peso población"),
        ("w_criaderos", "peso criaderos"), ("tasa_l_ha", "dosis"), ("ancho_franja_m", "franja"),
        ("v_kmh", "velocidad"), ("V_tanque", "tanque"), ("dx", "celda Δx"), ("dt", "paso Δt"), ("ell", "alcance ℓ"),
    )

    def _cambios_de_modelo(self) -> list[str]:
        """Parámetros que cambian las rutas o la física y obligan a volver a correr el AG."""
        p = self.ultimo_paquete
        if p is None:
            return []
        cfg = self.leer_configuracion()
        cambios = [
            nombre for campo, nombre in self._CAMPOS_MODELO
            if abs(float(getattr(cfg, campo)) - float(getattr(p.cfg, campo))) > 1e-9
            and not (campo == "dx" and abs(cfg.dx - p.escenario.rejilla.dx) < 1e-9)
        ]
        if self.escenario_actual is not None and self.escenario_actual is not p.escenario:
            cambios.insert(0, "zona o mapa de riesgo")
        elif self.escenario_actual is None:
            cambios.insert(0, "zona")
        return cambios

    def _params_escenario(self) -> ParametrosAptitud:
        return replace(
            self.ultimo_paquete.params_apt,
            B=self.spin_B.value(),
            Q_max=self.spin_Qmax.value(),
            E_min=self.spin_E_min.value() / 100.0,
        )

    def reevaluar_escenario(self, cargar_en_simulacion: bool = True) -> AnalisisEscenario | None:
        """Recalcula plan, aviso, indicadores y tabla de flota con los límites actuales."""
        p = self.ultimo_paquete
        if p is None or (self._hilo is not None and self._hilo.isRunning()):
            return None
        cambios = self._cambios_de_modelo()
        if cambios:
            self._estilo_diagnostico("neutro")
            self.lbl_diagnostico.setText(
                f"i  Cambiaste {', '.join(cambios)}. Esos parámetros cambian las rutas o la simulación: "
                "pulsa «Optimizar rutas» para recalcular. Los indicadores muestran la corrida anterior."
            )
            for t in (self.kpi_riesgo, self.kpi_unidades, self.kpi_insecticida, self.kpi_costo, self.kpi_aptitud):
                t.lbl_valor.setStyleSheet("color: #94a3b8;")
            return None
        params = self._params_escenario()
        U = self.spin_U.value()
        analisis = analizar_escenario(p.res.planes + self._planes_exploracion, params, U, p.escenario)
        self.ultimo_analisis = analisis
        if analisis.diagnostico is None:
            self._estilo_diagnostico("neutro")
            self.lbl_diagnostico.setText(
                f"i  No hay planes evaluados con hasta {U} unidades. Usa «Explorar flota» o vuelve a optimizar."
            )
            self._llenar_flota(analisis)
            return analisis
        self.ultimo_diagnostico = analisis.diagnostico
        self._mostrar_diagnostico(analisis.diagnostico)
        cfg_vista = replace(p.cfg, B=params.B, Q_max=params.Q_max, E_min=params.E_min, U=U)
        self._actualizar_kpis(analisis.evaluacion_elegida, cfg_vista)
        self._llenar_flota(analisis)
        if cargar_en_simulacion and analisis.plan_elegido is not None:
            est = decodificar_plan(analisis.plan_elegido, p.escenario, p.params_apt.V_tanque)
            ev = analisis.evaluacion_elegida
            nombre = f"Plan del escenario · {ev.n_unidades_activas} u · {100 * ev.E_hat:.0f} %"
            if self._planes and self._planes[0][0].startswith("Plan del escenario"):
                self._planes[0] = (nombre, est)
            else:
                self._planes.insert(0, (nombre, est))
            self.vista_sim.fijar_planes([n for n, _ in self._planes])
            self._cargar_plan_en_simulacion(0, reproducir=False)
            self.txt_itinerario.setPlainText(generar_ruta_imprimible(est))
        return analisis

    def _llenar_flota(self, a: AnalisisEscenario) -> None:
        params = a.params
        meta = 100 * params.E_min
        # Resumen en lenguaje operativo
        if a.evaluacion_meta_minimo is not None:
            ev = a.evaluacion_meta_minimo
            falta = ev.K - params.B
            estado_b = (
                f"Tu presupuesto ({_mxn(params.B)}) <b>alcanza</b>."
                if falta <= 0 else f"Con tu presupuesto ({_mxn(params.B)}) <b>faltan {_mxn(falta)}</b>."
            )
            texto = (
                f"Para cubrir la meta de <b>{meta:.0f} %</b> hacen falta al menos <b>{_mxn(ev.K)}</b>: "
                f"{ev.n_unidades_activas} unidad{'es' if ev.n_unidades_activas != 1 else ''}, "
                f"{ev.Q:.1f} L de insecticida y {ev.longitud_total_km:.1f} km ({100 * ev.E_hat:.0f} % del riesgo). "
                + estado_b
            )
        else:
            mejores = [op for op in a.por_unidades if op.evaluacion is not None]
            if mejores:
                top = max(mejores, key=lambda op: op.evaluacion.E_hat)
                texto = (
                    f"Con los planes evaluados ninguna flota de hasta {a.U_max} unidades llega a la meta de "
                    f"<b>{meta:.0f} %</b> sin pasar {params.Q_max:.0f} L de insecticida. Lo más que se cubre es "
                    f"<b>{100 * top.evaluacion.E_hat:.0f} %</b> con {top.evaluacion.n_unidades_activas} unidades "
                    f"({_mxn(top.evaluacion.K)})."
                )
            else:
                texto = "No hay planes evaluados para este tamaño de flota."
            texto += " Prueba «Explorar flota», sube el insecticida máximo o baja la meta."
        self.lbl_flota_resumen.setText(texto)

        # Tabla
        self.tabla_flota.setRowCount(len(a.por_unidades))
        for fila, op in enumerate(a.por_unidades):
            ev = op.evaluacion
            if ev is None:
                valores = [str(op.n_unidades), "—", "sin planes evaluados", "—", "—", "—", "—"]
                colores = [None] * 7
            else:
                cabe = op.cabe_en_presupuesto
                cumple = ev.E_hat + 1e-12 >= params.E_min
                valores = [
                    str(op.n_unidades), str(ev.n_unidades_activas), f"{100 * ev.E_hat:.1f} %", f"{ev.Q:.1f} L",
                    _mxn(ev.K), "Sí" if cabe else f"No (faltan {_mxn(ev.K - params.B)})", "Sí" if cumple else "No",
                ]
                colores = [None, None, None, None, None,
                           "#15803d" if cabe else "#b91c1c", "#15803d" if cumple else "#b45309"]
            for col, v in enumerate(valores):
                item = QTableWidgetItem(v)
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                if colores[col]:
                    item.setForeground(QColor(colores[col]))
                self.tabla_flota.setItem(fila, col, item)

        # Gráfica: cobertura por tamaño de flota y su costo
        fig = self.fig_flota
        fig.clear()
        ax = fig.add_subplot(111)
        ns, cob, colores_b, costos, usa = [], [], [], [], []
        for op in a.por_unidades:
            if op.evaluacion is None:
                continue
            ev = op.evaluacion
            ns.append(op.n_unidades)
            cob.append(100 * ev.E_hat)
            costos.append(ev.K)
            usa.append(ev.n_unidades_activas)
            cumple = ev.E_hat + 1e-12 >= params.E_min
            colores_b.append("#16a34a" if cumple and op.cabe_en_presupuesto else "#f59e0b" if cumple else "#94a3b8")
        if ns:
            barras = ax.bar(ns, cob, color=colores_b, width=0.6)
            for b, k, n_d, n_u in zip(barras, costos, ns, usa):
                etiqueta = _mxn(k) if n_u == n_d else f"{_mxn(k)}\n(usa {n_u})"
                ax.annotate(etiqueta, (b.get_x() + b.get_width() / 2, b.get_height()), ha="center",
                            va="bottom", fontsize=8, xytext=(0, 2), textcoords="offset points")
        ax.axhline(meta, color="#0f766e", ls="--", lw=1.2)
        ax.annotate(f"meta {meta:.0f} %", (0.01, meta), xycoords=("axes fraction", "data"), fontsize=8,
                    color="#0f766e", va="bottom")
        ax.set_xlabel("Unidades disponibles", fontsize=8.5)
        ax.set_ylabel("Riesgo cubierto (%)", fontsize=8.5)
        ax.set_xticks(range(1, a.U_max + 1))
        ax.set_ylim(0, max([meta] + cob) * 1.2 + 1)
        ax.set_title("Verde: cumple y cabe en el presupuesto · ámbar: cumple pero no cabe · gris: no cumple",
                     fontsize=8.5)
        ax.tick_params(labelsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.subplots_adjust(left=0.08, right=0.98, top=0.86, bottom=0.2)
        self.canvas_flota.draw_idle()

    def ver_opcion_flota(self, fila: int) -> None:
        """Muestra en la simulación y en los indicadores el plan de esa fila de la tabla de flota."""
        a, p = self.ultimo_analisis, self.ultimo_paquete
        if a is None or p is None or not (0 <= fila < len(a.por_unidades)):
            return
        op = a.por_unidades[fila]
        if op.plan is None:
            return
        est = decodificar_plan(op.plan, p.escenario, p.params_apt.V_tanque)
        ev = op.evaluacion
        nombre = f"Hipotético · {op.n_unidades} disponibles · {100 * ev.E_hat:.0f} %"
        self._planes = [x for x in self._planes if not x[0].startswith("Hipotético")]
        self._planes.insert(0, (nombre, est))
        self.vista_sim.fijar_planes([n for n, _ in self._planes])
        self._cargar_plan_en_simulacion(0, reproducir=True)
        cfg_vista = replace(p.cfg, B=a.params.B, Q_max=a.params.Q_max, E_min=a.params.E_min, U=op.n_unidades)
        self._actualizar_kpis(ev, cfg_vista)
        self.txt_itinerario.setPlainText(generar_ruta_imprimible(est))
        self.tabs.setCurrentWidget(self.vista_sim)

    def _actualizar_texto_explorar(self) -> None:
        n = self.spin_U.value()
        segundos = n * 30 * 25 * self._ms_por_eval / 1000.0
        self.btn_explorar.setText(f"Explorar flota de 1 a {n} unidades (~{max(1, round(segundos / 60))} min)")

    def iniciar_exploracion_flota(self) -> None:
        if self.ultimo_paquete is None:
            self.lbl_estado.setText("Primero optimiza las rutas; la exploración usa la misma zona y parámetros.")
            return
        if self._cambios_de_modelo():
            self.lbl_estado.setText("Cambiaste parámetros del modelo: vuelve a optimizar antes de explorar la flota.")
            return
        if (self._hilo is not None and self._hilo.isRunning()) or (
            self._hilo_flota is not None and self._hilo_flota.isRunning()
        ):
            return
        U = self.spin_U.value()
        self._bloquear_controles(True)
        self.barra_avance.setRange(0, U)
        self.barra_avance.setValue(0)
        self.barra_avance.setFormat(f"Explorando flota: 0 de {U} tamaños")
        self._hilo_flota = HiloExploracion(self.ultimo_paquete, U)
        self._hilo_flota.avance.connect(
            lambda n, tot: (self.barra_avance.setValue(n),
                            self.barra_avance.setFormat(f"Explorando flota: {n} de {tot} tamaños"))
        )
        self._hilo_flota.terminado.connect(self._on_flota_terminada)
        self._hilo_flota.fallo.connect(self._on_flota_fallo)
        self._hilo_flota.start()

    def esperar_exploracion(self, timeout_s: float = 900.0) -> None:
        app = QApplication.instance()
        inicio = time.perf_counter()
        while self._hilo_flota is not None and time.perf_counter() - inicio < timeout_s:
            app.processEvents()
            if self._hilo_flota is not None:
                self._hilo_flota.wait(20)
        app.processEvents()

    def _on_flota_terminada(self, planes: list) -> None:
        self._planes_exploracion.extend(planes)
        self._fin_hilo_flota()
        self.barra_avance.setFormat(f"Exploración lista · {len(planes):,} planes nuevos".replace(",", " "))
        self.reevaluar_escenario()
        self.tabs.setCurrentWidget(self.tab_flota)

    def _on_flota_fallo(self, mensaje: str) -> None:
        self._fin_hilo_flota()
        self._mostrar_error(f"La exploración de flota falló: {mensaje}")

    def _fin_hilo_flota(self) -> None:
        if self._hilo_flota is not None:
            self._hilo_flota.wait()
        self._hilo_flota = None
        self._bloquear_controles(False)

    def _bloquear_controles(self, ocupado: bool) -> None:
        """Mientras corre el AG no se puede cambiar la zona ni los parámetros (evita mezclar corridas)."""
        self._panel_config.setEnabled(not ocupado)
        self.btn_ejecutar.setEnabled(not ocupado)
        self.btn_detener.setEnabled(ocupado)
        self.btn_explorar.setEnabled(not ocupado)
        self.btn_optimizar_escenario.setEnabled(not ocupado)
        self.btn_exportar.setEnabled(not ocupado)
        self.btn_video.setEnabled(not ocupado)

    def _revisar_franja(self) -> None:
        franja = self.spin_franja.value()
        if franja < self.spin_dx.value():
            self.lbl_franja.setText(
                f"⚠ Una franja de {franja:.0f} m es menor que una celda ({self.spin_dx.value():.0f} m): la nube "
                "casi no se extiende. Revisa la etiqueta (los equipos ULV suelen cubrir 30–100 m)."
            )
            self.lbl_franja.setStyleSheet("color: #b45309; font-size: 9pt;")
        else:
            self.lbl_franja.setText(" ")

    # ------------------------------------------------------------------ exportación
    def exportar_resultados(self, directorio: Path, generar_video: bool = False) -> Path | None:
        """Exporta gráficas, CSV, itinerario y rejilla de la última corrida (sin volver a correr)."""
        paquete = self.ultimo_paquete
        if paquete is None:
            self.lbl_estado.setText("Primero optimiza las rutas para tener resultados que exportar.")
            return None
        destino = Path(directorio)
        destino.mkdir(parents=True, exist_ok=True)
        res, esc = paquete.res, paquete.escenario
        graficar_curva_aptitud(res.historial, destino / "curva_aptitud.png")
        generar_salidas_top3(res, esc, destino / "top3")
        exportar_csv_generaciones(res.historial, destino / "generaciones.csv")
        exportar_tabla_top3(res, destino / "top3.csv", e_min=paquete.cfg.E_min)
        generar_ruta_imprimible(res.mejor_estrategia, destino / "itinerario.txt")
        exportar_riesgo_csv(esc, destino / "rejilla_riesgo.csv")
        if generar_video:
            generar_video_simulacion_ag(esc, res, destino / "simulacion_ag.mp4", fps=4)
        self.lbl_estado.setText(f"Resultados exportados en {destino}")
        return destino

    def _dialogo_exportar(self) -> None:
        if self.ultimo_paquete is None:
            self.lbl_estado.setText("Primero optimiza las rutas para tener resultados que exportar.")
            return
        carpeta = QFileDialog.getExistingDirectory(self, "Carpeta para los resultados")
        if carpeta:
            self.exportar_resultados(Path(carpeta))

    def _dialogo_video(self) -> None:
        if self.ultimo_resultado is None:
            self.lbl_estado.setText("Primero optimiza las rutas antes de generar el video.")
            return
        ruta, _ = QFileDialog.getSaveFileName(self, "Guardar video", "simulacion_ag.mp4", "Video (*.mp4)")
        if ruta:
            self.generar_video_actual(Path(ruta))

    def generar_video_actual(self, ruta_mp4: Path) -> Path | None:
        """Genera el video MP4 de la última corrida ejecutada."""
        if self.escenario_actual is None or self.ultimo_resultado is None:
            self.lbl_estado.setText("Primero optimiza las rutas antes de generar el video.")
            return None
        out = generar_video_simulacion_ag(self.escenario_actual, self.ultimo_resultado, Path(ruta_mp4), fps=4)
        self.lbl_estado.setText(f"Video MP4 generado en {out}")
        return out

    @staticmethod
    def _mostrar_imagen(label: QLabel, ruta_png: Path) -> None:
        pix = QPixmap(str(ruta_png))
        if not pix.isNull():
            label.setPixmap(
                pix.scaled(520, 360, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
            )

    def closeEvent(self, evento) -> None:  # noqa: N802 (API de Qt)
        for hilo in (self._hilo, self._hilo_flota):
            if hilo is not None and hilo.isRunning():
                hilo.detener()
                hilo.wait(5000)
        self.vista_sim.pausar()
        super().closeEvent(evento)


def lanzar_interfaz() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    ventana = VentanaAedesGen()
    ventana.showMaximized()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(lanzar_interfaz())
