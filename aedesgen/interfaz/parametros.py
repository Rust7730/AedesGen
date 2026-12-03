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
    D: float = 5.0
    dt: float = 10.0
    lam: float = 1.0 / 600.0
    t_cola: float = 1800.0

    # Etiqueta del insecticida (§6, §8): fuente única de κ y del rango de dosis q.
    # SUPUESTO: reemplazar con la tasa y el ancho de franja de la etiqueta real.
    tasa_l_ha: float = 0.2
    ancho_franja_m: float = 50.0
    mortalidad_etiqueta: float = 0.90

    # Decodificador y operación (§6)
    U: int = 4
    n: int = 30
    v_kmh: float = 15.0
    h_ini_h: float = 17.0
    h_fin_h: float = 19.0

    # Costos y cotas (§9–§11)
    V_tanque: float = 15.0
    c_unidad: float = 1500.0
    c_km: float = 15.0
    c_L: float = 350.0
    Q_max: float = 40.0
    B: float = 15000.0

    # Algoritmo genético (§12)
    poblacion: int = 80
    max_generaciones: int = 150
    paciencia_paro: int = 30
    semilla: int = 42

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
            D=self.D,
            dt=self.dt,
            lam=self.lam,
            t_cola=self.t_cola,
            kappa=self.kappa,
        )

    def a_parametros_aptitud(self) -> ParametrosAptitud:
        return ParametrosAptitud(
            c_unidad=self.c_unidad,
            c_km=self.c_km,
            c_L=self.c_L,
            Q_max=self.Q_max,
            B=self.B,
            V_tanque=self.V_tanque,
        )

    def a_parametros_ag(self) -> ParametrosAG:
        return ParametrosAG(
            poblacion=self.poblacion,
            max_generaciones=self.max_generaciones,
            paciencia_paro=self.paciencia_paro,
            semilla=self.semilla,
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
            q_min=self.q_min,
            q_max=self.q_max,
            v_ms=self.v_kmh / 3.6,
        )
