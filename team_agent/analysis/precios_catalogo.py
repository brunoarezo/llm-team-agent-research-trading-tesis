"""Precios OHLCV compactos para el backtester del navegador (Strategy Builder).

Conserva las etiquetas de tiempo del parquet (horario del bróker, sin convertir
zona). Las barras NO forman una grilla regular —fines de semana, feriados,
huecos—, así que se guardan las marcas de tiempo en minutos desde el origen y no
un índice de barra: `t0` y las diferencias `dt`, que casi siempre valen el paso.

EL CORTE VIAJA EN EL ARCHIVO
    El navegador debe partir cada serie igual que la tesis
    (`split_is_oos(df, IS_FRACTION, int(n * EMBARGO_FRACTION))`). Calcularlo
    allí duplicaría la regla; se calcula una vez, aquí, y se entrega como dato.

EL CORTE ES EL CONGELADO (decisions/0166)
    El mismo que `SplitProvider` usa para toda idea minada desde la 0137: se
    recortan los datos a la barra `hasta` de `splits_congelados.json` y se
    parte ese prefijo. Los precios llegan hasta hoy; el corte no se mueve
    cuando crecen. `corte.hasta` declara esa barra.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from team_agent.config import splits_congelados as congelados
from team_agent.config.settings import DATA_SOURCE, EMBARGO_FRACTION
from team_agent.config.universe import IS_FRACTION

ORIGEN = pd.Timestamp("2018-01-01T00:00:00")
# 15min pesa ~8 MB por instrumento sin comprimir, sobre el tope de 6 MB que se fijó antes de
# medir; solo 1 de las 229 estrategias minadas lo usa. Queda para cuando haya una razón.
MINUTOS = {"30min": 30, "1h": 60, "2h": 120, "4h": 240}
PASOS = tuple(MINUTOS)


def corte(n: int) -> tuple[int, int]:
    """(fin del ajuste, inicio de la evaluación), como `split_is_oos`."""
    fin = int(n * IS_FRACTION)
    inicio = fin + int(n * EMBARGO_FRACTION)
    if fin < 1 or inicio >= n:
        raise ValueError(f"Serie demasiado corta para partirla: {n} barras.")
    return fin, inicio


def barras_hasta(df: pd.DataFrame, simbolo: str, paso: str, hasta: pd.Timestamp | None) -> int:
    """Cuántas barras cuentan para partir la serie: todas, o las que llegan hasta la barra congelada inclusive,
    como `SplitProvider._partir_congelado`. Si esa barra ya no está, el proveedor revisó el histórico."""
    if hasta is None:
        return len(df)
    recorte = df.loc[:hasta]
    if recorte.empty or recorte.index[-1] != hasta:
        raise ValueError(f"{simbolo} {paso}: la barra congelada {hasta} ya no está donde estaba. "
                         "El proveedor revisó el histórico; esto no se puede resolver anexando datos.")
    return len(recorte)


def precios_catalogo(df: pd.DataFrame, simbolo: str, paso: str, hasta: pd.Timestamp | None = None) -> dict:
    if paso not in MINUTOS:
        raise ValueError(f"Timeframe no soportado: {paso!r}. Usar {PASOS}.")
    if df.empty:
        raise ValueError(f"{simbolo} {paso}: no hay barras.")
    if not isinstance(df.index, pd.DatetimeIndex) or df.index.tz is not None:
        raise ValueError("Se espera un índice de fechas en horario del bróker, sin zona.")
    if df.index.hasnans or df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError(f"{simbolo} {paso}: las fechas deben ser únicas y crecientes.")
    columnas = ["open", "high", "low", "close", "volume"]
    valores = df[columnas].to_numpy(dtype=float)
    if not np.isfinite(valores).all():
        raise ValueError(f"{simbolo} {paso}: hay precios ausentes o no finitos.")
    if (valores[:, :4] <= 0).any():
        raise ValueError(f"{simbolo} {paso}: hay precios no positivos.")
    minutos = ((df.index - ORIGEN) / pd.Timedelta(minutes=1)).to_numpy()
    if (minutos < 0).any():
        raise ValueError(f"{simbolo} {paso}: hay barras anteriores al origen 2018-01-01.")
    minutos = minutos.astype("int64")
    fin, inicio = corte(barras_hasta(df, simbolo, paso, hasta))
    partida = {"is_fin": fin, "oos_inicio": inicio} | ({"hasta": hasta.isoformat()} if hasta is not None else {})
    return {
        "paso": paso, "origen": ORIGEN.isoformat(), "zona": "broker", "simbolo": simbolo,
        "t0": int(minutos[0]),
        "dt": np.diff(minutos, prepend=minutos[0]).tolist(),
        "o": np.round(valores[:, 0], 6).tolist(),
        "h": np.round(valores[:, 1], 6).tolist(),
        "l": np.round(valores[:, 2], 6).tolist(),
        "c": np.round(valores[:, 3], 6).tolist(),
        "v": np.round(valores[:, 4]).astype("int64").tolist(),
        "corte": partida,
    }


def exportar_precios(destino, escribir, pasos=PASOS, omitidas: list | None = None,
                     ruta_congelados: Path = congelados.RUTA_POR_DEFECTO) -> int:
    """Escribe `precios/<simbolo>_<paso>.json` para todo el universo. Devuelve cuántos.

    Cada serie se parte en su corte congelado (`splits_congelados.json`, ver el docstring del módulo). Una serie
    sin corte congelado es un error: partirla con todo movería su corte cada semana.

    Los instrumentos del núcleo tienen que estar sanos: un dato malo es un error. Los de la ampliación son
    best-effort: si una serie no pasa la validación (un tick con precio cero, por ejemplo) se omite y se anota en
    `omitidas` como `(clave, motivo)`, para que un instrumento nuevo no frene el ciclo semanal de los demás."""
    from team_agent.config.universe import UNIVERSE
    from team_agent.data.market_data import load

    escritas = 0
    for instrumento in UNIVERSE:
        for paso in pasos:
            clave = f"{instrumento.symbol}_{paso}"
            hasta = congelados.hasta_congelado(instrumento.symbol, paso, DATA_SOURCE, ruta_congelados)
            if hasta is None:
                raise ValueError(f"{clave} no tiene corte congelado en {ruta_congelados.name}: congelarlo antes "
                                 "de publicar sus precios (decisions/0166).")
            df = load(instrumento.symbol, paso)
            try:
                dato = precios_catalogo(df, instrumento.symbol, paso, hasta)
            except ValueError as e:
                if instrumento.cohort != "ampliacion" or omitidas is None:
                    raise
                omitidas.append((clave, str(e)))
                continue
            escribir(destino, f"precios/{clave}.json", dato)
            escritas += 1
    return escritas
