"""Grilla horaria compacta para los motores del navegador.

Conserva las etiquetas de tiempo del parquet (horario broker) y la agregación
por suma que usa el HRP de la tesis. No convierte zonas ni inventa barras
fuera del intervalo observado.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

ORIGEN = pd.Timestamp("2018-01-01T00:00:00")


def serie_catalogo(retornos: pd.Series, fin_original: pd.Timestamp | None = None) -> dict:
    """`fin_original`: la última barra del tramo fuera de muestra con el que se aprobó la estrategia.

    Si viene, la serie declara `outsample.corte`: el índice horario (misma escala que `desde`) de la primera hora
    posterior a ese tramo. Lo que sigue al corte es lo que el seguimiento sumó después: la web lo dibuja aparte, en
    gris, y nunca lo cuenta como parte de lo que la fábrica validó. Sin `fin_original` no hay corte."""
    if retornos.empty:
        raise ValueError("La serie fuera de muestra está vacía")
    if not isinstance(retornos.index, pd.DatetimeIndex):
        raise ValueError("Los retornos necesitan un índice de fechas")
    if retornos.index.tz is not None:
        raise ValueError("Se espera horario broker sin conversión de zona")
    if retornos.index.hasnans or retornos.index.has_duplicates:
        raise ValueError("Las fechas no pueden faltar ni repetirse")
    if not np.isfinite(retornos.to_numpy(dtype=float)).all():
        raise ValueError("Hay retornos ausentes o no finitos")
    horaria = retornos.sort_index().resample("1h").sum()
    if not np.isfinite(horaria.to_numpy()).all():
        raise ValueError("La agregación horaria excede el rango numérico")
    desde = int((horaria.index[0] - ORIGEN) / pd.Timedelta(hours=1))
    if desde < 0:
        raise ValueError("La serie empieza antes del origen 2018-01-01")
    tramo = {"desde": desde, "r": horaria.round(6).tolist()}
    if fin_original is not None:
        corte = int((pd.Timestamp(fin_original).floor("1h") - ORIGEN) / pd.Timedelta(hours=1)) + 1
        if not desde < corte <= desde + len(horaria):
            raise ValueError("El fin del tramo original no cae dentro de la serie")
        tramo["corte"] = corte
    return {"paso": "1h", "origen": ORIGEN.isoformat(), "zona": "broker", "outsample": tramo}
