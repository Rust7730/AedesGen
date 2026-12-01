"""Rejilla espacial 2D en coordenadas métricas proyectadas (§5)."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Iterable

import numpy as np
from shapely.geometry import Polygon, box
from shapely.geometry.base import BaseGeometry
from shapely.ops import unary_union


@dataclass(frozen=True)
class RejillaEspacial:
    """Malla regular 2D de celdas cuadradas de lado dx (metros).

    Convención de índices:
    - fila 0 corresponde al borde norte (ymax - dx/2) y crece hacia el sur.
    - columna 0 corresponde al borde oeste (xmin + dx/2) y crece hacia el este.
    """

    xmin: float
    ymin: float
    xmax: float
    ymax: float
    dx: float
    ny: int
    nx: int
    crs: str | None = None

    @classmethod
    def desde_limites(
        cls,
        xmin: float,
        ymin: float,
        xmax: float,
        ymax: float,
        dx: float = 25.0,
        crs: str | None = None,
    ) -> RejillaEspacial:
        if dx <= 0:
            raise ValueError("dx debe ser positivo.")
        if xmax <= xmin or ymax <= ymin:
            raise ValueError("Los límites de la rejilla deben cumplir xmax > xmin y ymax > ymin.")
        nx = max(1, math.ceil((xmax - xmin) / dx))
        ny = max(1, math.ceil((ymax - ymin) / dx))
        return cls(
            xmin=float(xmin),
            ymin=float(ymin),
            xmax=float(xmin + nx * dx),
            ymax=float(ymin + ny * dx),
            dx=float(dx),
            ny=ny,
            nx=nx,
            crs=crs,
        )

    @property
    def area_celda(self) -> float:
        """Área de cada celda en m² (Δx²)."""
        return self.dx * self.dx

    @property
    def shape(self) -> tuple[int, int]:
        return (self.ny, self.nx)

    def centroides_xy(self) -> tuple[np.ndarray, np.ndarray]:
        """Devuelve matrices (X, Y) de forma (ny, nx) con los centroides de cada celda."""
        xs = self.xmin + (np.arange(self.nx, dtype=float) + 0.5) * self.dx
        ys = self.ymax - (np.arange(self.ny, dtype=float) + 0.5) * self.dx
        return np.meshgrid(xs, ys)

    def coord_a_celda(self, x: float, y: float) -> tuple[int, int] | None:
        """Convierte una coordenada (x, y) en metros a índice (fila, columna) o None si está fuera."""
        if x < self.xmin or x > self.xmax or y < self.ymin or y > self.ymax:
            return None
        col = int(math.floor((x - self.xmin) / self.dx))
        row = int(math.floor((self.ymax - y) / self.dx))
        col = min(max(col, 0), self.nx - 1)
        row = min(max(row, 0), self.ny - 1)
        return (row, col)

    def poligono_celda(self, row: int, col: int) -> Polygon:
        """Devuelve el polígono Shapely correspondiente a la celda (row, col)."""
        x0 = self.xmin + col * self.dx
        x1 = x0 + self.dx
        y1 = self.ymax - row * self.dx
        y0 = y1 - self.dx
        return box(x0, y0, x1, y1)

    def calcular_mascara_rio(self, rios: Iterable[BaseGeometry] | None) -> np.ndarray:
        """Devuelve máscara booleana (ny, nx) de celdas que intersectan el cauce del río.

        Según §5, las celdas de río no se pisan (sin puente vial), pero permanecen activas
        en la rejilla para recibir químico por difusión desde las calles de la orilla.
        """
        mascara = np.zeros((self.ny, self.nx), dtype=bool)
        if rios is None:
            return mascara
        geoms = [g for g in rios if g is not None and not g.is_empty]
        if not geoms:
            return mascara
        union_rios = unary_union(geoms)
        r_xmin, r_ymin, r_xmax, r_ymax = union_rios.bounds
        c0 = max(0, int(math.floor((r_xmin - self.xmin) / self.dx)))
        c1 = min(self.nx - 1, int(math.floor((r_xmax - self.xmin) / self.dx)))
        r0 = max(0, int(math.floor((self.ymax - r_ymax) / self.dx)))
        r1 = min(self.ny - 1, int(math.floor((self.ymax - r_ymin) / self.dx)))
        for r in range(r0, r1 + 1):
            for c in range(c0, c1 + 1):
                if union_rios.intersects(self.poligono_celda(r, c)):
                    mascara[r, c] = True
        return mascara
