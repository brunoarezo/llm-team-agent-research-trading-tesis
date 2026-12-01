"""Hasta qué instante se puede publicar una serie sin que la última barra
cambie la vez que viene.

POR QUÉ SE CORTA A MEDIANOCHE
    El seguimiento compara el prefijo de cada serie con la versión anterior:
    si cambia, la cartera queda `no_comparable`. Una barra de 4h partida por
    la mitad —los datos llegan hasta las 14:00— cambia de valor cuando se
    completa, y con ella el último retorno publicado. Cortando a medianoche
    (hora bróker) todas las barras de 15min a 4h están cerradas: el prefijo
    que se publica hoy es exactamente el que se volverá a publicar después.

QUÉ DÍA ESTÁ COMPLETO: UNO QUE YA TIENE DATOS DESPUÉS
    El día de la última barra no se publica nunca; el anterior, siempre. El
    anexado descarta la última barra descargada (`actualizar.cerradas`), así
    que el parquet nunca tiene el cierre del día en curso: corriendo con el
    mercado cerrado termina el viernes 23:50, sin la barra de las 23:55.
    Antes se cortaba por semana ISO y se aceptaba la última si llegaba al
    cierre típico con una hora de tolerancia, y esa tolerancia publicó una
    hora incompleta que cambió a la semana siguiente (decisions/0140).
"""
from __future__ import annotations

import pandas as pd


def inicio_de_semana_iso(ts: pd.Timestamp) -> pd.Timestamp:
    """Lunes 00:00 de la semana ISO de `ts`."""
    return ts.normalize() - pd.Timedelta(days=ts.weekday())


def fin_de_semana_iso(ts: pd.Timestamp) -> pd.Timestamp:
    """Lunes 00:00 de la semana siguiente: límite EXCLUSIVO de la semana de `ts`."""
    return inicio_de_semana_iso(ts) + pd.Timedelta(weeks=1)


def corte_publicable(indice: pd.DatetimeIndex) -> pd.Timestamp:
    """Primer instante que NO se publica: la medianoche del día de la última barra."""
    if len(indice) == 0:
        raise ValueError("Sin barras no hay corte")
    return indice[-1].normalize()
