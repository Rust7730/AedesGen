"""Aplicación de escritorio PySide6 para cargar ciudades, configurar parámetros y ejecutar el AG (§16–§17)."""

from __future__ import annotations

from pathlib import Path
import sys

from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSpinBox,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from aedesgen.ag import ResultadoAG, ejecutar_ag
from aedesgen.datos import EscenarioCiudad, construir_colonia_prueba_sintetica
from aedesgen.interfaz.parametros import ConfiguracionInterfaz
from aedesgen.salidas import (
    exportar_csv_generaciones,
    exportar_tabla_top3,
    generar_ruta_imprimible,
    generar_salidas_top3,
    graficar_curva_aptitud,
)
from aedesgen.validacion_externa import construir_segunda_ciudad_sintetica


class VentanaAedesGen(QMainWindow):
    """Ventana principal de AedesGen (100 % local, sin servidor)."""

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("AedesGen · Optimización de rutas de fumigación")
        self.resize(980, 660)

        self.escenario_actual: EscenarioCiudad | None = None
        self.ultimo_resultado: ResultadoAG | None = None

        contenedor = QWidget()
        layout_raiz = QHBoxLayout(contenedor)

        # Panel izquierdo: selección de ciudad y parámetros configurables
        panel_izq = QWidget()
        layout_izq = QVBoxLayout(panel_izq)

        self.combo_ciudad = QComboBox()
        self.combo_ciudad.addItems(
            [
                "Colonia piloto sintética (con criaderos)",
                "Segunda ciudad sintética (sin criaderos)",
            ]
        )
        layout_izq.addWidget(QLabel("Escenario / Ciudad:"))
        layout_izq.addWidget(self.combo_ciudad)

        form = QFormLayout()
        self.spin_w_rio = self._dbl(0.0, 1.0, 0.4, 0.05)
        self.spin_w_agua = self._dbl(0.0, 1.0, 0.2, 0.05)
        self.spin_w_pob = self._dbl(0.0, 1.0, 0.3, 0.05)
        self.spin_w_cria = self._dbl(0.0, 1.0, 0.1, 0.05)
        self.spin_dx = self._dbl(10.0, 100.0, 50.0, 5.0)
        self.spin_ell = self._dbl(20.0, 500.0, 150.0, 10.0)
        self.spin_D = self._dbl(0.0, 50.0, 5.0, 0.5)
        self.spin_dt = self._dbl(1.0, 60.0, 20.0, 1.0)
        self.spin_v = self._dbl(5.0, 40.0, 15.0, 1.0)
        self.spin_tanque = self._dbl(1.0, 200.0, 15.0, 1.0)
        self.spin_B = self._dbl(500.0, 500000.0, 15000.0, 500.0)
        self.spin_Qmax = self._dbl(1.0, 500.0, 40.0, 2.0)
        self.spin_pob = self._int(4, 200, 12)
        self.spin_gen = self._int(1, 300, 10)
        self.spin_semilla = self._int(0, 999999, 42)

        form.addRow("Peso río (w₁):", self.spin_w_rio)
        form.addRow("Peso agua (w₂):", self.spin_w_agua)
        form.addRow("Peso población (w₃):", self.spin_w_pob)
        form.addRow("Peso criaderos (w₄):", self.spin_w_cria)
        form.addRow("Celda Δx (m):", self.spin_dx)
        form.addRow("Influencia ℓ (m):", self.spin_ell)
        form.addRow("Difusión D (m²/s):", self.spin_D)
        form.addRow("Paso Δt (s):", self.spin_dt)
        form.addRow("Velocidad v (km/h):", self.spin_v)
        form.addRow("Tanque V (L):", self.spin_tanque)
        form.addRow("Presupuesto B (MXN):", self.spin_B)
        form.addRow("Insecticida Qmax (L):", self.spin_Qmax)
        form.addRow("Población AG:", self.spin_pob)
        form.addRow("Generaciones máx.:", self.spin_gen)
        form.addRow("Semilla:", self.spin_semilla)
        layout_izq.addLayout(form)

        self.btn_ejecutar = QPushButton("Ejecutar optimización AG")
        self.btn_ejecutar.clicked.connect(self.ejecutar_optimizacion)
        layout_izq.addWidget(self.btn_ejecutar)

        self.lbl_estado = QLabel("Listo para cargar escenario.")
        layout_izq.addWidget(self.lbl_estado)
        layout_izq.addStretch(1)

        # Panel derecho: pestañas de resultados e itinerario
        self.tabs = QTabWidget()
        self.txt_resumen = QTextEdit()
        self.txt_resumen.setReadOnly(True)
        self.txt_itinerario = QTextEdit()
        self.txt_itinerario.setReadOnly(True)
        self.tabs.addTab(self.txt_resumen, "Resumen y Top 3")
        self.tabs.addTab(self.txt_itinerario, "Ruta imprimible")

        layout_raiz.addWidget(panel_izq, stretch=1)
        layout_raiz.addWidget(self.tabs, stretch=2)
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

    def leer_configuracion(self) -> ConfiguracionInterfaz:
        """Construye la configuración validada a partir de los controles actuales."""
        return ConfiguracionInterfaz(
            w_rio=self.spin_w_rio.value(),
            w_agua=self.spin_w_agua.value(),
            w_poblacion=self.spin_w_pob.value(),
            w_criaderos=self.spin_w_cria.value(),
            dx=self.spin_dx.value(),
            ell=self.spin_ell.value(),
            D=self.spin_D.value(),
            dt=self.spin_dt.value(),
            v_kmh=self.spin_v.value(),
            V_tanque=self.spin_tanque.value(),
            B=self.spin_B.value(),
            Q_max=self.spin_Qmax.value(),
            poblacion=self.spin_pob.value(),
            max_generaciones=self.spin_gen.value(),
            semilla=self.spin_semilla.value(),
        )

    def ejecutar_optimizacion(self, directorio_salidas: Path | None = None) -> ResultadoAG:
        """Carga el escenario elegido, corre el AG y actualiza los paneles de resultados."""
        cfg = self.leer_configuracion()
        p_riesgo = cfg.a_parametros_riesgo()
        if self.combo_ciudad.currentIndex() == 0:
            esc = construir_colonia_prueba_sintetica(dx=cfg.dx, params_riesgo=p_riesgo)
        else:
            esc = construir_segunda_ciudad_sintetica(dx=cfg.dx, params_riesgo=p_riesgo)

        lim = cfg.a_limites_cromosoma(esc.rejilla)
        p_sim = cfg.a_parametros_simulador()
        p_apt = cfg.a_parametros_aptitud()
        p_ag = cfg.a_parametros_ag()

        res = ejecutar_ag(esc, lim, p_sim, p_apt, p_ag, guardar_historial_mejor=True)
        self.escenario_actual = esc
        self.ultimo_resultado = res

        lineas = [
            f"Escenario: {esc.nombre}",
            f"Pesos efectivos: {esc.mapa_riesgo.pesos_efectivos}",
            f"Generaciones: {res.generaciones_ejecutadas} ({res.motivo_paro}) | Semilla: {res.semilla}",
            "",
        ]
        for idx, (_, ev, _, _) in enumerate(res.top3, start=1):
            lineas.append(
                f"Top #{idx}: f={ev.f:.4f} | Ê={ev.E_hat:.4f} | Q={ev.Q:.2f} L | "
                f"D={ev.D:.4f} | K=${ev.K:.2f} | P={ev.P:.4f} | Nu={ev.n_unidades_activas}"
            )
        self.txt_resumen.setPlainText("\n".join(lineas))
        self.txt_itinerario.setPlainText(generar_ruta_imprimible(res.mejor_estrategia))
        self.lbl_estado.setText(f"Completado · Mejor f = {res.mejor_eval.f:.4f}")

        if directorio_salidas is not None:
            out = Path(directorio_salidas)
            exportar_csv_generaciones(res.historial, out / "generaciones.csv")
            exportar_tabla_top3(res, out / "top3.csv")
            graficar_curva_aptitud(res.historial, out / "curva_aptitud.png")
            generar_salidas_top3(res, esc, out / "top3")

        return res


def lanzar_interfaz() -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    ventana = VentanaAedesGen()
    ventana.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(lanzar_interfaz())
