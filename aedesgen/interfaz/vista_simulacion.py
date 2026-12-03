"""Vista animada de la jornada: unidades recorriendo calles, humo de insecticida y riesgo.

Es la vista principal de la interfaz. Toma un plan decodificado (rutas por unidad), vuelve a
simular la concentración guardando cuadros y lo dibuja con ``QPainter``:

- fondo: mapa de riesgo R_c (amarillo → rojo) y cauce del río si existe;
- calles reales del grafo en gris;
- nube de insecticida C_c^t como humo gris translúcido (escala logarítmica);
- cada unidad como un vehículo numerado que avanza por su ruta a la hora simulada, deja
  estela gruesa donde fumiga y punteada donde solo se traslada, y emite humo al fumigar;
- reloj y estado de cada unidad (en espera, fumigando, traslado, tanque vacío, terminó).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPolygonF,
    QTransform,
)
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter
from PySide6.QtWidgets import (
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from aedesgen.datos.colonia import EscenarioCiudad
from aedesgen.decodificador.rutas import (
    EstrategiaDecodificada,
    LimitesCromosoma,
    rutas_a_aportes_por_paso,
)
from aedesgen.simulador.concentracion import ParametrosSimulador, simular_concentracion

COLORES_CELDAS = ["#111827", "#dc2626", "#0891b2"]
MAX_CELDAS = 3
COLORES_UNIDADES = ["#2563eb", "#7c3aed", "#0d9488", "#db2777", "#ea580c", "#4b5563", "#65a30d", "#0891b2"]


def formatear_hora(t_s: float) -> str:
    t = int(round(t_s))
    return f"{(t // 3600) % 24:02d}:{(t % 3600) // 60:02d}"


@dataclass
class TramoAnimado:
    t0: float
    t1: float
    xs: np.ndarray
    ys: np.ndarray
    rocia: bool
    litros: float

    def punto(self, frac: float) -> tuple[float, float, float]:
        """Posición (x, y) y rumbo (rad) a una fracción del tramo."""
        d = np.hypot(np.diff(self.xs), np.diff(self.ys))
        total = float(d.sum())
        if total <= 0.0 or len(self.xs) < 2:
            return float(self.xs[0]), float(self.ys[0]), 0.0
        objetivo = min(max(frac, 0.0), 1.0) * total
        acum = 0.0
        for i, di in enumerate(d):
            if acum + di >= objetivo or i == len(d) - 1:
                f = 0.0 if di <= 0 else (objetivo - acum) / di
                x = self.xs[i] + f * (self.xs[i + 1] - self.xs[i])
                y = self.ys[i] + f * (self.ys[i + 1] - self.ys[i])
                ang = math.atan2(self.ys[i + 1] - self.ys[i], self.xs[i + 1] - self.xs[i])
                return float(x), float(y), ang
            acum += di
        return float(self.xs[-1]), float(self.ys[-1]), 0.0


@dataclass
class UnidadAnimada:
    numero: int
    color: str
    h_inicio: float
    t_fin: float
    q_l_km: float
    x0: float
    y0: float
    tramos: list[TramoAnimado] = field(default_factory=list)
    motivo_fin: str = ""

    def estado(self, t: float, v_tanque: float) -> tuple[float, float, float, str, float, bool]:
        """(x, y, rumbo, texto de estado, litros restantes, fumigando ahora)."""
        gastado = 0.0
        if t < self.h_inicio or not self.tramos:
            return self.x0, self.y0, 0.0, f"en espera · sale {formatear_hora(self.h_inicio)}", v_tanque, False
        for tr in self.tramos:
            if t < tr.t0:
                break
            if t < tr.t1:
                frac = (t - tr.t0) / max(tr.t1 - tr.t0, 1e-9)
                x, y, ang = tr.punto(frac)
                restante = v_tanque - gastado - (tr.litros * frac if tr.rocia else 0.0)
                txt = "fumigando" if tr.rocia else "traslado"
                return x, y, ang, txt, max(0.0, restante), tr.rocia
            gastado += tr.litros
        ult = self.tramos[-1]
        x, y, ang = ult.punto(1.0)
        restante = max(0.0, v_tanque - gastado)
        txt = {
            "tanque": "terminó: tanque vacío",
            "sin_pendientes": "terminó: sin calles pendientes",
            "horario": "terminó: se acabó su tiempo",
            "sin_salida": "terminó: calle sin salida",
        }.get(self.motivo_fin, "tanque vacío" if restante <= 0.05 * v_tanque else "terminó")
        return x, y, ang, txt, restante, False


@dataclass
class DatosAnimacion:
    """Todo lo que la vista necesita para dibujar un plan, ya simulado."""

    escenario: EscenarioCiudad
    unidades: list[UnidadAnimada]
    tiempos: list[float]
    cuadros: list[np.ndarray]
    vmax: float
    t_ini: float
    t_fin: float
    v_tanque: float
    titulo: str = ""
    # Para la gráfica por celda (balance exacto del esquema explícito, paso a paso)
    t_sim_ini: float = 0.0
    dt: float = 10.0
    r: float = 0.0
    decaimiento: float = 1.0
    frontera: str = "abierta"
    aportes: dict = field(default_factory=dict)
    E: np.ndarray | None = None
    s: np.ndarray | None = None
    # Pasadas fumigando por celda: {(fila, col): [(t_inicio, n.º de unidad, color), ...]}
    pasadas: dict = field(default_factory=dict)
    _pila: np.ndarray | None = None

    @property
    def pila(self) -> np.ndarray:
        """Concentración en todos los pasos, forma (n_pasos, ny, nx)."""
        if self._pila is None:
            self._pila = np.stack(self.cuadros) if self.cuadros else np.zeros((0, 1, 1))
        return self._pila


@dataclass
class BalanceCelda:
    """Serie temporal de una celda y su balance: C(t+1) = C(t) + aporte + difusión + degradación."""

    fila: int
    col: int
    tiempos: np.ndarray
    C: np.ndarray
    aporte: np.ndarray          # A_c^t depositado por el fumigador en cada paso
    difusion: np.ndarray        # r·(ΣN4 − 4C)·e^{−λΔt}: entra (+) o sale (−) hacia las vecinas
    degradacion: np.ndarray     # −(C + r·lap)·(1 − e^{−λΔt}) sin la parte difusiva: −C·(1 − e^{−λΔt})
    riesgo: float
    exposicion: float
    mortalidad: float
    pasadas: list


def balance_celda(datos: DatosAnimacion, fila: int, col: int) -> BalanceCelda:
    """Descompone la concentración de una celda en aporte, difusión y degradación.

    Reproduce el paso explícito del simulador
    ``C⁺ = (C + r·lap)·e^{−λΔt} + A = C + A + r·lap·e^{−λΔt} − C·(1 − e^{−λΔt})``,
    así que en cada paso ``C⁺ − C = aporte + difusión + degradación`` de forma exacta.
    """
    H = datos.pila
    n = H.shape[0]
    previo = np.concatenate([np.zeros((1,) + H.shape[1:]), H[:-1]], axis=0)
    ny, nx = H.shape[1:]
    c0 = previo[:, fila, col]

    def vecina(df: int, dc: int) -> np.ndarray:
        f2, c2 = fila + df, col + dc
        if 0 <= f2 < ny and 0 <= c2 < nx:
            return previo[:, f2, c2]
        return np.zeros(n) if datos.frontera == "abierta" else c0

    lap = vecina(-1, 0) + vecina(1, 0) + vecina(0, -1) + vecina(0, 1) - 4.0 * c0
    difusion = datos.r * lap * datos.decaimiento
    degradacion = -c0 * (1.0 - datos.decaimiento)
    aporte = np.array([
        float(datos.aportes[k][fila, col]) if k in datos.aportes else 0.0 for k in range(n)
    ])
    E = float(datos.E[fila, col]) if datos.E is not None else 0.0
    s = float(datos.s[fila, col]) if datos.s is not None else 1.0
    return BalanceCelda(
        fila=fila, col=col, tiempos=np.asarray(datos.tiempos, dtype=float), C=H[:, fila, col].copy(),
        aporte=aporte, difusion=difusion, degradacion=degradacion,
        riesgo=float(datos.escenario.mapa_riesgo.R[fila, col]),
        exposicion=E, mortalidad=1.0 - s, pasadas=list(datos.pasadas.get((fila, col), [])),
    )


def construir_datos_animacion(
    escenario: EscenarioCiudad,
    estrategia: EstrategiaDecodificada,
    limites: LimitesCromosoma,
    params_sim: ParametrosSimulador,
    v_tanque: float,
    paso_cuadro_s: float | None = None,
    titulo: str = "",
) -> DatosAnimacion:
    """Simula el plan guardando cuadros cada ``paso_cuadro_s`` y arma las rutas animables."""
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
        guardar_historial=True,
        paso_muestreo_s=paso_cuadro_s if paso_cuadro_s is not None else params_sim.dt,
    )
    G = escenario.grafo
    unidades: list[UnidadAnimada] = []
    pasadas: dict = {}
    for idx, ruta in enumerate(estrategia.rutas_activas):
        n0 = G.nodes[ruta.nodo_inicio]
        u = UnidadAnimada(
            numero=ruta.unidad_idx + 1,
            color=COLORES_UNIDADES[idx % len(COLORES_UNIDADES)],
            h_inicio=ruta.h_inicio,
            t_fin=ruta.t_fin,
            q_l_km=ruta.q_l_km,
            x0=float(n0["x"]),
            y0=float(n0["y"]),
            motivo_fin=getattr(ruta, "motivo_fin", ""),
        )
        for t in ruta.tramos:
            geom = G.edges[t.u, t.v, t.key].get("geometry")
            if geom is not None:
                xs, ys = (np.asarray(a, dtype=float) for a in geom.xy)
            else:
                a, b = G.nodes[t.u], G.nodes[t.v]
                xs = np.array([a["x"], b["x"]], dtype=float)
                ys = np.array([a["y"], b["y"]], dtype=float)
            # La geometría puede venir en sentido v→u: se orienta desde el nodo de salida
            nu = G.nodes[t.u]
            if math.hypot(xs[0] - nu["x"], ys[0] - nu["y"]) > math.hypot(xs[-1] - nu["x"], ys[-1] - nu["y"]):
                xs, ys = xs[::-1], ys[::-1]
            u.tramos.append(TramoAnimado(t.t_inicio, t.t_fin, xs, ys, t.rocia, t.litros_depositados))
            if t.rocia:
                for f_c, c_c, _ in escenario.aristas_celdas.get((t.u, t.v, t.key), []):
                    pasadas.setdefault((int(f_c), int(c_c)), []).append((t.t_inicio, u.numero, u.color))
        unidades.append(u)

    # Una celda la cruzan varios tramos seguidos de la misma pasada: se cuentan como una sola
    for clave, lista in pasadas.items():
        lista.sort()
        unidas = []
        for t_p, num, col_u in lista:
            if unidas and unidas[-1][1] == num and t_p - unidas[-1][0] < 120.0:
                continue
            unidas.append((t_p, num, col_u))
        pasadas[clave] = unidas

    vmax = max((float(np.max(c)) for c in sim.historial_C), default=0.0)
    t_primero = min((u.h_inicio for u in unidades), default=limites.h_ini)
    return DatosAnimacion(
        escenario=escenario,
        unidades=unidades,
        tiempos=list(sim.tiempos_muestreo),
        cuadros=list(sim.historial_C),
        vmax=vmax if vmax > 0.0 else 1.0,
        t_ini=min(t_primero, sim.tiempos_muestreo[0]) - 120.0 if sim.tiempos_muestreo else t_primero,
        t_fin=sim.tiempos_muestreo[-1] if sim.tiempos_muestreo else limites.h_fin,
        v_tanque=v_tanque,
        titulo=titulo,
        t_sim_ini=t_ini,
        dt=params_sim.dt,
        r=params_sim.r,
        decaimiento=math.exp(-params_sim.lam * params_sim.dt),
        frontera=params_sim.frontera,
        aportes=aportes,
        E=sim.E,
        s=sim.s,
        pasadas=pasadas,
    )


def _imagen_riesgo(R: np.ndarray, mascara_rio: np.ndarray | None) -> QImage:
    """R en amarillo→rojo semitransparente; celdas de río en azul."""
    t = np.clip(R, 0.0, 1.0)
    r = np.full_like(t, 255.0)
    g = 245.0 - 175.0 * t
    b = 200.0 - 180.0 * t
    a = 40.0 + 150.0 * t
    rgba = np.stack([r, g, b, a], axis=-1)
    if mascara_rio is not None and mascara_rio.shape == R.shape and mascara_rio.any():
        rgba[mascara_rio] = [56.0, 140.0, 220.0, 170.0]
    datos = np.ascontiguousarray(rgba.astype(np.uint8))
    img = QImage(datos.data, datos.shape[1], datos.shape[0], 4 * datos.shape[1], QImage.Format.Format_RGBA8888)
    return img.copy()


def _imagen_humo(C: np.ndarray, vmax: float) -> QImage:
    """Concentración como humo gris; la opacidad sigue log10(C/vmax) en 3 décadas."""
    rel = np.clip(C / vmax, 1e-12, None)
    nivel = np.clip((np.log10(rel) + 3.0) / 3.0, 0.0, 1.0)
    nivel[C <= 0.0] = 0.0
    gris = 235.0 - 120.0 * nivel
    a = 215.0 * nivel**0.8
    rgba = np.stack([gris, gris, gris + 8.0 * nivel, a], axis=-1)
    datos = np.ascontiguousarray(np.clip(rgba, 0, 255).astype(np.uint8))
    img = QImage(datos.data, datos.shape[1], datos.shape[0], 4 * datos.shape[1], QImage.Format.Format_RGBA8888)
    return img.copy()


class LienzoSimulacion(QWidget):
    """Dibuja un cuadro de la jornada a la hora ``t``."""

    celda_clic = Signal(int, int, bool)  # fila, columna, añadir a la comparación (Ctrl)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.CrossCursor)
        self.celdas_marcadas: list[tuple[int, int]] = []
        self.setMinimumSize(520, 420)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.datos: DatosAnimacion | None = None
        self.t: float = 0.0
        self._img_riesgo: QImage | None = None
        self._calles = QPainterPath()
        self._humo_cache: tuple[int, QImage] | None = None

    def cargar(self, datos: DatosAnimacion) -> None:
        self.datos = datos
        esc = datos.escenario
        self._img_riesgo = _imagen_riesgo(esc.mapa_riesgo.R, getattr(esc.mapa_riesgo, "mascara_rio", None))
        camino = QPainterPath()
        vistos = set()
        for u, v, k, d in esc.grafo.edges(keys=True, data=True):
            clave = frozenset((u, v))
            if clave in vistos:
                continue
            vistos.add(clave)
            geom = d.get("geometry")
            if geom is not None:
                xs, ys = geom.xy
            else:
                a, b = esc.grafo.nodes[u], esc.grafo.nodes[v]
                xs, ys = [a["x"], b["x"]], [a["y"], b["y"]]
            camino.moveTo(float(xs[0]), float(ys[0]))
            for x, y in zip(list(xs)[1:], list(ys)[1:]):
                camino.lineTo(float(x), float(y))
        self._calles = camino
        self._humo_cache = None
        self.t = datos.t_ini
        self.update()

    def fijar_tiempo(self, t: float) -> None:
        self.t = t
        self.update()

    def marcar_celdas(self, celdas: list[tuple[int, int]]) -> None:
        self.celdas_marcadas = list(celdas)
        self.update()

    def celda_en(self, px: float, py: float) -> tuple[int, int] | None:
        """Celda (fila, col) bajo un punto de la pantalla, o None si cae fuera del mapa."""
        if self.datos is None:
            return None
        tr, _ = self._transformacion()
        inv, ok = tr.inverted()
        if not ok:
            return None
        p = inv.map(QPointF(px, py))
        return self.datos.escenario.rejilla.coord_a_celda(p.x(), p.y())

    def mousePressEvent(self, evento) -> None:  # noqa: N802 (API de Qt)
        if evento.button() != Qt.MouseButton.LeftButton:
            return
        celda = self.celda_en(evento.position().x(), evento.position().y())
        if celda is not None:
            anadir = bool(evento.modifiers() & Qt.KeyboardModifier.ControlModifier)
            self.celda_clic.emit(celda[0], celda[1], anadir)

    # -- transformaciones -----------------------------------------------------------------
    def _transformacion(self) -> tuple[QTransform, float]:
        rej = self.datos.escenario.rejilla
        ancho_m, alto_m = rej.xmax - rej.xmin, rej.ymax - rej.ymin
        margen = 14.0
        esc = min((self.width() - 2 * margen) / ancho_m, (self.height() - 2 * margen) / alto_m)
        ox = (self.width() - esc * ancho_m) / 2.0
        oy = (self.height() - esc * alto_m) / 2.0
        tr = QTransform()
        tr.translate(ox, oy + esc * alto_m)
        tr.scale(esc, -esc)
        tr.translate(-rej.xmin, -rej.ymin)
        return tr, esc

    def _cuadro_actual(self) -> int:
        tiempos = self.datos.tiempos
        if not tiempos:
            return -1
        i = int(np.searchsorted(tiempos, self.t, side="right")) - 1
        return max(0, min(i, len(tiempos) - 1)) if self.t >= tiempos[0] - 1e-9 else -1

    # -- dibujo ---------------------------------------------------------------------------
    def paintEvent(self, _evento) -> None:  # noqa: N802 (API de Qt)
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        p.fillRect(self.rect(), QColor("#f1f5f9"))
        if self.datos is None:
            p.setPen(QColor("#64748b"))
            p.setFont(QFont(self.font().family(), 12))
            p.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Elige una zona y pulsa «Optimizar rutas».\n"
                "Aquí verás a las unidades recorrer las calles y la nube de insecticida.",
            )
            return

        tr, esc = self._transformacion()
        rej = self.datos.escenario.rejilla
        mundo = QRectF(rej.xmin, rej.ymin, rej.xmax - rej.xmin, rej.ymax - rej.ymin)
        destino = tr.mapRect(mundo)
        p.fillRect(destino, QColor("#ffffff"))
        if self._img_riesgo is not None:
            p.drawImage(destino, self._img_riesgo)

        # Calles
        p.save()
        p.setTransform(tr)
        pen_calle = QPen(QColor(100, 116, 139, 150), 1.0)
        pen_calle.setCosmetic(True)
        p.setPen(pen_calle)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.drawPath(self._calles)
        p.restore()

        # Humo
        i = self._cuadro_actual()
        if i >= 0:
            if self._humo_cache is None or self._humo_cache[0] != i:
                self._humo_cache = (i, _imagen_humo(self.datos.cuadros[i], self.datos.vmax))
            p.drawImage(destino, self._humo_cache[1])

        # Estelas y vehículos
        estados = []
        for u in self.datos.unidades:
            self._dibujar_estela(p, tr, u)
        for u in self.datos.unidades:
            x, y, ang, txt, restante, fumigando = u.estado(self.t, self.datos.v_tanque)
            estados.append((u, txt, restante))
            pos = tr.map(QPointF(x, y))
            self._dibujar_vehiculo(p, pos, -ang, u, fumigando, esc)

        self._dibujar_celdas_marcadas(p, tr)
        self._dibujar_panel(p, estados)
        p.end()

    def _dibujar_celdas_marcadas(self, p: QPainter, tr: QTransform) -> None:
        rej = self.datos.escenario.rejilla
        for k, (f, c) in enumerate(self.celdas_marcadas):
            x0 = rej.xmin + c * rej.dx
            y1 = rej.ymax - f * rej.dx
            caja = tr.mapRect(QRectF(x0, y1 - rej.dx, rej.dx, rej.dx))
            color = QColor(COLORES_CELDAS[k % len(COLORES_CELDAS)])
            p.setPen(QPen(QColor("#ffffff"), 4.0))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawRect(caja)
            p.setPen(QPen(color, 2.2))
            p.drawRect(caja)
            p.setPen(color)
            f_txt = p.font()
            f_txt.setBold(True)
            f_txt.setPointSize(9)
            p.setFont(f_txt)
            p.drawText(QPointF(caja.right() + 4, caja.top() - 2), f"C{k + 1}")

    def _dibujar_estela(self, p: QPainter, tr: QTransform, u: UnidadAnimada) -> None:
        color = QColor(u.color)
        for tramo in u.tramos:
            if tramo.t0 >= self.t:
                break
            frac = 1.0 if self.t >= tramo.t1 else (self.t - tramo.t0) / max(tramo.t1 - tramo.t0, 1e-9)
            n = len(tramo.xs)
            pts = [tr.map(QPointF(tramo.xs[j], tramo.ys[j])) for j in range(n)]
            if frac < 1.0:
                x, y, _ = tramo.punto(frac)
                # recorta la polilínea hasta el punto actual
                d = np.hypot(np.diff(tramo.xs), np.diff(tramo.ys))
                objetivo, acum, corte = frac * float(d.sum()), 0.0, n - 1
                for j, dj in enumerate(d):
                    if acum + dj >= objetivo:
                        corte = j
                        break
                    acum += dj
                pts = pts[: corte + 1] + [tr.map(QPointF(x, y))]
            if tramo.rocia:
                pen = QPen(color, 4.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            else:
                c2 = QColor(color)
                c2.setAlpha(170)
                pen = QPen(c2, 1.6, Qt.PenStyle.DashLine, Qt.PenCapStyle.RoundCap)
            p.setPen(pen)
            p.drawPolyline(QPolygonF(pts))

    @staticmethod
    def _dibujar_vehiculo(
        p: QPainter, pos: QPointF, ang: float, u: UnidadAnimada, fumigando: bool, esc: float
    ) -> None:
        tam = max(13.0, min(20.0, 14.0 * esc))
        p.save()
        p.translate(pos)
        p.rotate(math.degrees(ang))
        if fumigando:
            # bocanadas de humo detrás del vehículo
            p.setPen(Qt.PenStyle.NoPen)
            for k, (dx, r, a) in enumerate(((-1.3, 0.55, 150), (-2.0, 0.8, 110), (-2.9, 1.05, 70))):
                p.setBrush(QColor(148, 163, 184, a))
                desfase = 0.25 * tam * math.sin(k * 1.7)
                p.drawEllipse(QPointF(dx * tam, desfase), r * tam, r * tam)
        p.setPen(QPen(QColor("#0f172a"), 1.0))
        p.setBrush(QColor(u.color))
        p.drawRoundedRect(QRectF(-0.9 * tam, -0.5 * tam, 1.25 * tam, tam), 2.5, 2.5)  # caja
        p.setBrush(QColor("#e2e8f0"))
        p.drawRoundedRect(QRectF(0.4 * tam, -0.42 * tam, 0.55 * tam, 0.84 * tam), 2.0, 2.0)  # cabina
        p.restore()
        # número sin rotar
        p.save()
        p.setPen(QPen(QColor("#0f172a"), 1.0))
        p.setBrush(QColor("#ffffff"))
        etiqueta = QRectF(pos.x() + 0.7 * tam, pos.y() - 1.6 * tam, 1.25 * tam, 1.1 * tam)
        p.drawRoundedRect(etiqueta, 3, 3)
        f = p.font()
        f.setBold(True)
        f.setPointSizeF(max(7.0, 0.62 * tam))
        p.setFont(f)
        p.drawText(etiqueta, Qt.AlignmentFlag.AlignCenter, str(u.numero))
        p.restore()

    def _dibujar_panel(self, p: QPainter, estados: list) -> None:
        f = p.font()
        f.setPointSize(9)
        f.setBold(False)
        p.setFont(f)
        lineas = [
            f"Unidad {u.numero}: {txt} · {restante:.1f}/{self.datos.v_tanque:.0f} L" for u, txt, restante in estados
        ]
        metricas = p.fontMetrics()
        ancho_txt = max([metricas.horizontalAdvance(t) for t in lineas] + [200])
        ancho = min(ancho_txt + 44, max(262.0, self.width() * 0.6))
        alto = 46 + 20 * len(estados)
        caja = QRectF(10, 10, ancho, alto)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 228))
        p.drawRoundedRect(caja, 8, 8)
        f.setBold(True)
        f.setPointSize(16)
        p.setFont(f)
        p.setPen(QColor("#0f172a"))
        p.drawText(QRectF(22, 14, 120, 28), Qt.AlignmentFlag.AlignVCenter, formatear_hora(self.t))
        f.setPointSize(9)
        f.setBold(False)
        p.setFont(f)
        p.setPen(QColor("#475569"))
        p.drawText(QRectF(caja.right() - 175, 14, 165, 28),
                   Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, self.datos.titulo)
        for k, ((u, _txt, _r), linea) in enumerate(zip(estados, lineas)):
            y = 46 + 20 * k
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(u.color))
            p.drawEllipse(QPointF(26, y + 8), 5, 5)
            p.setPen(QColor("#0f172a"))
            p.drawText(QRectF(38, y, ancho - 34, 16), Qt.AlignmentFlag.AlignVCenter,
                       metricas.elidedText(linea, Qt.TextElideMode.ElideRight, int(ancho - 34)))

        # leyenda inferior
        ley = QRectF(10, self.height() - 34, 470, 24)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(255, 255, 255, 228))
        p.drawRoundedRect(ley, 6, 6)
        x = 20.0
        yc = self.height() - 22
        p.setBrush(QColor(255, 120, 40, 190))
        p.drawRect(QRectF(x, yc - 6, 16, 12))
        p.setPen(QColor("#0f172a"))
        p.drawText(QPointF(x + 22, yc + 4), "riesgo")
        x += 78
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor(148, 163, 184, 200))
        p.drawEllipse(QPointF(x + 8, yc), 7, 7)
        p.setPen(QColor("#0f172a"))
        p.drawText(QPointF(x + 22, yc + 4), "insecticida")
        x += 100
        p.setPen(QPen(QColor("#0f172a"), 4))
        p.drawLine(QPointF(x, yc), QPointF(x + 22, yc))
        p.drawText(QPointF(x + 28, yc + 4), "fumigando")
        x += 100
        p.setPen(QPen(QColor("#0f172a"), 1.5, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(x, yc), QPointF(x + 22, yc))
        p.drawText(QPointF(x + 28, yc + 4), "traslado")


class PanelCelda(QWidget):
    """Gráfica de la celda elegida: concentración en el tiempo y balance aporte/difusión/degradación."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumWidth(360)
        self.balances: list[BalanceCelda] = []
        self.lbl_titulo = QLabel("Gráfica por celda")
        self.lbl_titulo.setStyleSheet("font-weight: 700; font-size: 11pt;")
        self.lbl_ayuda = QLabel(
            "Haz clic en una celda del mapa para ver cuánto insecticida le llegó, de dónde "
            "(fumigador o difusión) y cuánto se perdió. Ctrl + clic agrega hasta 3 celdas para compararlas."
        )
        self.lbl_ayuda.setWordWrap(True)
        self.lbl_ayuda.setStyleSheet("color: #64748b; font-size: 9pt;")
        self.figura = Figure(figsize=(4.2, 5.2), dpi=96)
        self.figura.patch.set_facecolor("#ffffff")
        self.lienzo_mpl = FigureCanvasQTAgg(self.figura)
        self.ax_c, self.ax_b = self.figura.subplots(2, 1, sharex=True)
        self.figura.subplots_adjust(left=0.17, right=0.97, top=0.93, bottom=0.09, hspace=0.32)
        self.lbl_info = QLabel(" ")
        self.lbl_info.setWordWrap(True)
        self.lbl_info.setTextFormat(Qt.TextFormat.RichText)
        self.btn_limpiar = QPushButton("Quitar selección")
        self.btn_limpiar.setEnabled(False)
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 4, 4, 4)
        lay.addWidget(self.lbl_titulo)
        lay.addWidget(self.lbl_ayuda)
        lay.addWidget(self.lienzo_mpl, stretch=1)
        lay.addWidget(self.lbl_info)
        lay.addWidget(self.btn_limpiar)
        self._linea_t: list = []
        self._t_pendiente: float | None = None
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(200)
        self._timer.timeout.connect(self._aplicar_tiempo)
        self._dibujar_vacio()

    @staticmethod
    def _formato_hora(ax) -> None:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: formatear_hora(v)))

    def _dibujar_vacio(self) -> None:
        for ax in (self.ax_c, self.ax_b):
            ax.clear()
            ax.set_facecolor("#f8fafc")
            ax.tick_params(labelsize=8)
        self.ax_c.set_title("Concentración en la celda", fontsize=9)
        self.ax_b.set_title("Balance acumulado", fontsize=9)
        self._linea_t = []
        self.lienzo_mpl.draw_idle()

    def mostrar(self, balances: list[BalanceCelda], t: float) -> None:
        self.balances = balances
        self.btn_limpiar.setEnabled(bool(balances))
        if not balances:
            self.lbl_titulo.setText("Gráfica por celda")
            self.lbl_info.setText(" ")
            self._dibujar_vacio()
            return
        b0 = balances[0]
        self.lbl_titulo.setText(
            f"Celda fila {b0.fila}, columna {b0.col}" + (f"  (+{len(balances) - 1} en comparación)" if len(balances) > 1 else "")
        )
        escala = 1000.0  # L/m² → mL/m²
        ax = self.ax_c
        ax.clear()
        ax.set_facecolor("#f8fafc")
        for k, b in enumerate(balances):
            color = COLORES_CELDAS[k % len(COLORES_CELDAS)]
            ax.plot(b.tiempos, b.C * escala, color=color, lw=1.6, label=f"C{k + 1} ({b.fila},{b.col})")
            for t_p, num, col_u in b.pasadas:
                ax.axvline(t_p, color=col_u, lw=0.8, ls=":", alpha=0.8)
                ax.annotate(f"U{num}", (t_p, 1.0), xycoords=("data", "axes fraction"), fontsize=7,
                            color=col_u, ha="center", va="bottom")
        ax.set_ylabel("mL/m²", fontsize=8)
        ax.set_title("Concentración · punteado = pasa una unidad fumigando", fontsize=8.5, pad=12)
        ax.grid(alpha=0.25)
        ax.tick_params(labelsize=8)
        if len(balances) > 1:
            ax.legend(fontsize=7, loc="upper right")

        axb = self.ax_b
        axb.clear()
        axb.set_facecolor("#f8fafc")
        aporte = np.cumsum(b0.aporte) * escala
        difusion = np.cumsum(b0.difusion) * escala
        degradacion = np.cumsum(b0.degradacion) * escala
        axb.fill_between(b0.tiempos, 0, aporte, color="#16a34a", alpha=0.25, step="pre")
        axb.plot(b0.tiempos, aporte, color="#16a34a", lw=1.5, label="aporte del fumigador")
        axb.plot(b0.tiempos, difusion, color="#2563eb", lw=1.5, label="difusión neta (+ entra / − sale)")
        axb.plot(b0.tiempos, degradacion, color="#dc2626", lw=1.5, label="degradación")
        axb.plot(b0.tiempos, b0.C * escala, color="#111827", lw=1.2, ls="--", label="= queda en la celda")
        axb.axhline(0, color="#94a3b8", lw=0.8)
        axb.set_ylabel("mL/m² acumulado", fontsize=8)
        axb.set_title("Balance acumulado de C1", fontsize=8.5)
        axb.legend(fontsize=7, loc="upper right", framealpha=0.9)
        axb.grid(alpha=0.25)
        axb.tick_params(labelsize=8)
        self._formato_hora(axb)
        self._formato_hora(ax)
        self._linea_t = [a.axvline(t, color="#0f766e", lw=1.2) for a in (ax, axb)]
        self.lienzo_mpl.draw_idle()

        total_aporte = float(b0.aporte.sum())
        llego_dif = float(np.clip(b0.difusion, 0, None).sum())
        if total_aporte > 0.0:
            origen = "recibió producto directo del fumigador"
        elif llego_dif > 0.0:
            origen = "no la fumigaron: el insecticida le llegó solo por difusión desde calles vecinas"
        else:
            origen = "no le llegó insecticida"
        pasadas = ", ".join(f"U{n} {formatear_hora(t_p)}" for t_p, n, _ in b0.pasadas) or "ninguna"
        self.lbl_info.setText(
            f"<b>Riesgo R</b> {b0.riesgo:.2f} &nbsp;·&nbsp; <b>Mortalidad estimada</b> "
            f"{100 * b0.mortalidad:.0f} % &nbsp;·&nbsp; <b>Exposición</b> {b0.exposicion * 1000:.2f} mL·s/m²<br>"
            f"<b>Pasadas fumigando:</b> {pasadas}<br>"
            f"<span style='color:#475569'>Esta celda {origen}.</span>"
        )

    def fijar_tiempo(self, t: float) -> None:
        if not self._linea_t:
            return
        self._t_pendiente = t
        if not self._timer.isActive():
            self._timer.start()

    def _aplicar_tiempo(self) -> None:
        if self._t_pendiente is None or not self._linea_t:
            return
        for linea in self._linea_t:
            linea.set_xdata([self._t_pendiente, self._t_pendiente])
        self.lienzo_mpl.draw_idle()


class VistaSimulacion(QWidget):
    """Lienzo + controles de reproducción (play, barra de tiempo, velocidad y plan)."""

    plan_cambiado = Signal(int)

    VELOCIDADES = (("× 30", 30.0), ("× 60", 60.0), ("× 120", 120.0), ("× 240", 240.0))

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.lienzo = LienzoSimulacion()
        self.btn_play = QPushButton("▶  Reproducir")
        self.btn_play.setObjectName("secundario")
        self.btn_play.setEnabled(False)
        self.btn_play.clicked.connect(self.alternar)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setRange(0, 1000)
        self.slider.setEnabled(False)
        self.slider.valueChanged.connect(self._on_slider)
        self.combo_vel = QComboBox()
        for txt, _ in self.VELOCIDADES:
            self.combo_vel.addItem(txt)
        self.combo_vel.setCurrentIndex(2)
        self.combo_vel.setToolTip("Velocidad de reproducción respecto al tiempo real")
        self.combo_plan = QComboBox()
        self.combo_plan.setToolTip("Plan que se reproduce")
        self.combo_plan.setMinimumWidth(230)
        self.combo_plan.currentIndexChanged.connect(lambda i: self.plan_cambiado.emit(i) if i >= 0 else None)
        self.lbl_hora = QLabel("--:--")
        self.lbl_hora.setMinimumWidth(48)

        barra = QHBoxLayout()
        barra.addWidget(self.btn_play)
        barra.addWidget(self.lbl_hora)
        barra.addWidget(self.slider, stretch=1)
        barra.addWidget(QLabel("Velocidad"))
        barra.addWidget(self.combo_vel)
        barra.addWidget(QLabel("Plan"))
        barra.addWidget(self.combo_plan)

        self.panel_celda = PanelCelda()
        self.panel_celda.btn_limpiar.clicked.connect(lambda _c=False: self.limpiar_celdas())
        self.lienzo.celda_clic.connect(self.seleccionar_celda)
        self.celdas: list[tuple[int, int]] = []

        divisor = QSplitter(Qt.Orientation.Horizontal)
        divisor.addWidget(self.lienzo)
        divisor.addWidget(self.panel_celda)
        divisor.setStretchFactor(0, 3)
        divisor.setStretchFactor(1, 2)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(divisor, stretch=1)
        lay.addLayout(barra)

        self._timer = QTimer(self)
        self._timer.setInterval(40)
        self._timer.timeout.connect(self._avanzar)
        self._moviendo_slider = False

    # API ---------------------------------------------------------------------------------
    def fijar_planes(self, nombres: list[str]) -> None:
        self.combo_plan.blockSignals(True)
        self.combo_plan.clear()
        self.combo_plan.addItems(nombres)
        self.combo_plan.blockSignals(False)

    def seleccionar_celda(self, fila: int, col: int, anadir: bool = False) -> None:
        """Clic: muestra la celda. Ctrl + clic: la agrega a la comparación (máx. 3)."""
        celda = (fila, col)
        if anadir and self.celdas:
            if celda in self.celdas:
                self.celdas.remove(celda)
            else:
                self.celdas = (self.celdas + [celda])[-MAX_CELDAS:]
        else:
            self.celdas = [celda]
        self._refrescar_celdas()

    def limpiar_celdas(self) -> None:
        self.celdas = []
        self._refrescar_celdas()

    def _refrescar_celdas(self) -> None:
        self.lienzo.marcar_celdas(self.celdas)
        d = self.lienzo.datos
        if d is None:
            return
        balances = [balance_celda(d, f, c) for f, c in self.celdas]
        self.panel_celda.mostrar(balances, self.lienzo.t)

    def cargar(self, datos: DatosAnimacion, reproducir: bool = True) -> None:
        self.lienzo.cargar(datos)
        ny, nx = datos.escenario.rejilla.shape
        self.celdas = [(f, c) for f, c in self.celdas if f < ny and c < nx]
        self._refrescar_celdas()
        self.btn_play.setEnabled(True)
        self.slider.setEnabled(True)
        self._sincronizar_slider()
        if reproducir:
            self.reproducir()

    def reproducir(self) -> None:
        if self.lienzo.datos is None:
            return
        if self.lienzo.t >= self.lienzo.datos.t_fin - 1e-6:
            self.lienzo.fijar_tiempo(self.lienzo.datos.t_ini)
        self._timer.start()
        self.btn_play.setText("❚❚  Pausa")

    def pausar(self) -> None:
        self._timer.stop()
        self.btn_play.setText("▶  Reproducir")

    def alternar(self) -> None:
        self.pausar() if self._timer.isActive() else self.reproducir()

    # internos ----------------------------------------------------------------------------
    def _avanzar(self) -> None:
        d = self.lienzo.datos
        vel = self.VELOCIDADES[self.combo_vel.currentIndex()][1]
        t = self.lienzo.t + vel * self._timer.interval() / 1000.0
        if t >= d.t_fin:
            t = d.t_fin
            self.pausar()
        self.lienzo.fijar_tiempo(t)
        self.panel_celda.fijar_tiempo(t)
        self._sincronizar_slider()

    def _sincronizar_slider(self) -> None:
        d = self.lienzo.datos
        if d is None:
            return
        frac = (self.lienzo.t - d.t_ini) / max(d.t_fin - d.t_ini, 1e-9)
        self._moviendo_slider = True
        self.slider.setValue(int(round(1000 * frac)))
        self._moviendo_slider = False
        self.lbl_hora.setText(formatear_hora(self.lienzo.t))

    def _on_slider(self, valor: int) -> None:
        if self._moviendo_slider or self.lienzo.datos is None:
            return
        d = self.lienzo.datos
        self.lienzo.fijar_tiempo(d.t_ini + valor / 1000.0 * (d.t_fin - d.t_ini))
        self.panel_celda.fijar_tiempo(self.lienzo.t)
        self.lbl_hora.setText(formatear_hora(self.lienzo.t))
