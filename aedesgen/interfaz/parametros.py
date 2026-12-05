"""Modelo de parámetros configurables expuestos en la interfaz (§4, §7, §15, §16)."""

from __future__ import annotations

from dataclasses import dataclass

from aedesgen.ag.algoritmo import ParametrosAG
from aedesgen.aptitud.evaluacion import ParametrosAptitud
from aedesgen.datos.rejilla import RejillaEspacial
from aedesgen.datos.riesgo import ParametrosRiesgo, normalizar_pesos
from aedesgen.decodificador.rutas import LimitesCromosoma
from aedesgen.simulador.concentracion import EtiquetaInsecticida, ParametrosSimulador


@dataclass
class ConfiguracionInterfaz:
    """Agrupa y valida todos los parámetros editables desde la interfaz PySide6."""

    # Mapa de riesgo (§4)
    w_rio: float = 0.4
    w_agua: float = 0.2
    w_poblacion: float = 0.3
    w_criaderos: float = 0.1
    dx: float = 25.0
    ell: float = 150.0

    # Simulador (§7, §8)
    # None ⇒ D se deriva del ancho de franja de la etiqueta (difusion_desde_franja)
    D: float | None = None
    dt: float = 10.0
    lam: float = 1.0 / 600.0
    t_cola: float = 1800.0

    # Etiqueta oficial Aqua K-Othrine EW 20 (COFEPRIS RSCO-URB-INAC-119-340-337-02 / CENAPRECE):
    # fuente única de κ y del rango de dosis q.
    tasa_l_ha: float = 0.7
    ancho_franja_m: float = 50.0
    mortalidad_etiqueta: float = 0.90

    # Decodificador y operación (§6)
    U: int = 4
    n: int = 2000  # tope de seguridad de tramos; la ruta termina por duración máx. / horario / tanque
    v_kmh: float = 15.0
    h_ini_h: float = 17.0
    h_fin_h: float = 19.0
    duracion_max_ruta_min: float = 20.0  # 20 min (~5 km) para desacoplar h_k de la duración
    usar_actividad_crepuscular: bool = True

    # Costos y cotas operativas reales por colonia (§9–§11: 1 tanque por unidad sin recarga)
    V_tanque: float = 15.0
    c_unidad: float = 1500.0
    c_km: float = 15.0
    Q_max: float = 25.0
    B: float = 4500.0
    # Escalas fijas de referencia en f, desacopladas de las cotas Q_max y B
    Q_ref: float = 100.0
    K_ref: float | None = None
    E_min: float = 0.50  # Meta mínima de riesgo eliminado Ê_min ∈ [0, 1] (50 % por defecto)

    # Algoritmo genético (§12) y estrategias por etapa
    poblacion: int = 80
    max_generaciones: int = 150
    paciencia_paro: int = 30
    semilla: int = 42
    metodo_seleccion: str = "torneo"
    k_torneo: int = 3
    metodo_cruza: str = "blx"
    prob_cruza: float = 0.9
    alpha_blx: float = 0.5
    metodo_mutacion: str = "gaussiana"
    prob_mutacion: float = 0.05
    sigma_rel: float = 0.10
    metodo_reemplazo: str = "elitismo"
    elitismo: int = 2

    def pesos_normalizados(self, tiene_criaderos: bool = True) -> tuple[float, float, float, float]:
        return normalizar_pesos(
            (self.w_rio, self.w_agua, self.w_poblacion, self.w_criaderos),
            tiene_criaderos=tiene_criaderos,
        )

    def etiqueta(self) -> EtiquetaInsecticida:
        return EtiquetaInsecticida(
            tasa_l_ha=self.tasa_l_ha,
            ancho_franja_m=self.ancho_franja_m,
            mortalidad_etiqueta=self.mortalidad_etiqueta,
        )

    @property
    def kappa(self) -> float:
        """κ calibrada con la misma etiqueta que define el rango de dosis."""
        return self.etiqueta().kappa(lam=self.lam, dt=self.dt)

    @property
    def difusion(self) -> float:
        """D efectivo: el capturado o, si es None, el derivado de la franja de la etiqueta."""
        return self.D if self.D is not None else self.etiqueta().difusion(self.lam)

    @property
    def q_min(self) -> float:
        return self.etiqueta().q_min

    @property
    def q_max(self) -> float:
        return self.etiqueta().q_max

    def a_parametros_riesgo(self) -> ParametrosRiesgo:
        return ParametrosRiesgo(
            ell=self.ell,
            pesos=(self.w_rio, self.w_agua, self.w_poblacion, self.w_criaderos),
        )

    def a_parametros_simulador(self) -> ParametrosSimulador:
        return ParametrosSimulador(
            dx=self.dx,
            D=self.difusion,
            dt=self.dt,
            lam=self.lam,
            t_cola=self.t_cola,
            kappa=self.kappa,
            usar_actividad_crepuscular=self.usar_actividad_crepuscular,
        )

    def a_parametros_aptitud(self) -> ParametrosAptitud:
        return ParametrosAptitud(
            c_unidad=self.c_unidad,
            c_km=self.c_km,
            Q_max=self.Q_max,
            B=self.B,
            V_tanque=self.V_tanque,
            Q_ref=self.Q_ref,
            K_ref=self.K_ref,
            E_min=self.E_min,
        )

    def a_parametros_ag(self) -> ParametrosAG:
        return ParametrosAG(
            poblacion=self.poblacion,
            k_torneo=min(self.k_torneo, self.poblacion),
            alpha_blx=self.alpha_blx,
            prob_cruza=self.prob_cruza,
            prob_mutacion=self.prob_mutacion,
            sigma_rel=self.sigma_rel,
            elitismo=min(self.elitismo, self.poblacion - 1),
            max_generaciones=self.max_generaciones,
            paciencia_paro=self.paciencia_paro,
            semilla=self.semilla,
            metodo_seleccion=self.metodo_seleccion,
            metodo_cruza=self.metodo_cruza,
            metodo_mutacion=self.metodo_mutacion,
            metodo_reemplazo=self.metodo_reemplazo,
        )

    def a_limites_cromosoma(self, rejilla: RejillaEspacial) -> LimitesCromosoma:
        return LimitesCromosoma(
            xmin=rejilla.xmin,
            xmax=rejilla.xmax,
            ymin=rejilla.ymin,
            ymax=rejilla.ymax,
            U=self.U,
            n=self.n,
            h_ini=self.h_ini_h * 3600.0,
            h_fin=self.h_fin_h * 3600.0,
            duracion_max_ruta_s=self.duracion_max_ruta_min * 60.0,
            q_min=self.q_min,
            q_max=self.q_max,
            v_ms=self.v_kmh / 3.6,
        )
