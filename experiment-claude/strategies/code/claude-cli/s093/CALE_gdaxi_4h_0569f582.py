import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_umbral": (-0.05, 0.03, "float"),
    "ma_n": (10, 100, "int"),
    "stop_atr": (0.5, 5.0, "float"),
    "hora_cierre": (10, 23, "int"),
}


def _week_start(index):
    # Lunes de la semana ISO a la que pertenece cada barra (solo depende
    # de la fecha de la propia barra, no de barras futuras).
    return (index - pd.to_timedelta(index.weekday, unit="D")).normalize()


def _atr14(df):
    high, low, close = df["high"], df["low"], df["close"]
    prev_close = close.shift(1)  # dato pasado, no futuro
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)  # max entre columnas de la MISMA fila, no futuro
    return tr.rolling(14, min_periods=14).mean()  # rolling trailing, causal


def indicators(df, ret_umbral, ma_n, stop_atr, hora_cierre):
    close = df["close"]
    idx = df.index

    week_start = pd.Series(_week_start(idx), index=idx)

    # Cierre del primer bar de la semana en curso: transform('first') solo
    # depende del PRIMER elemento del grupo, que es cronologicamente igual
    # o anterior a cualquier fila del grupo -> nunca usa datos futuros.
    week_open_close = close.groupby(week_start).transform("first")
    week_return = close / week_open_close - 1.0

    ma = close.rolling(int(ma_n), min_periods=int(ma_n)).mean()

    atr = _atr14(df)

    # Barra de cierre de sesion: comparacion contra un parametro fijo
    # (hora del dia), atributo propio de la barra -> no usa datos futuros.
    is_thursday_close = (idx.weekday == 3) & (idx.hour == int(hora_cierre))
    is_friday_close = (idx.weekday == 4) & (idx.hour == int(hora_cierre))

    entry_cond = (
        pd.Series(is_thursday_close, index=idx)
        & (week_return <= ret_umbral)
        & (close > ma)
    )

    # Precio y ATR de entrada, propagados hacia adelante (ffill = solo
    # pasado -> presente, permitido; nunca bfill/interpolate).
    entry_price = close.where(entry_cond).ffill()
    atr_entry = atr.where(entry_cond).ffill()
    entry_week = week_start.where(entry_cond).ffill()

    # Solo es valido el stop si la entrada propagada pertenece a la
    # semana en curso (evita arrastrar la entrada de una semana anterior
    # en la que no hubo señal).
    same_week_entry = entry_week == week_start

    stop_level = entry_price - float(stop_atr) * atr_entry

    out = pd.DataFrame(index=idx)
    out["week_return"] = week_return
    out["ma"] = ma
    out["atr14"] = atr
    out["entry_price"] = entry_price
    out["atr_entry"] = atr_entry
    out["stop_level"] = stop_level
    out["same_week_entry"] = same_week_entry.astype(float)
    out["is_thursday_close"] = pd.Series(is_thursday_close, index=idx).astype(float)
    out["is_friday_close"] = pd.Series(is_friday_close, index=idx).astype(float)
    return out


def generate_signals(df, ret_umbral, ma_n, stop_atr, hora_cierre):
    ind = indicators(df, ret_umbral, ma_n, stop_atr, hora_cierre)
    idx = df.index

    is_thursday_close = ind["is_thursday_close"].astype(bool)
    is_friday_close = ind["is_friday_close"].astype(bool)

    entries = (
        is_thursday_close
        & (ind["week_return"] <= ret_umbral)
        & (df["close"] > ind["ma"])
    )
    entries = entries.fillna(False).astype(bool)

    same_week_entry = ind["same_week_entry"].astype(bool)
    stop_hit = (
        pd.Series(idx.weekday == 4, index=idx)
        & same_week_entry
        & ind["stop_level"].notna()
        & (df["low"] <= ind["stop_level"])
    )
    stop_hit = stop_hit.fillna(False).astype(bool)

    exits = (is_friday_close | stop_hit).fillna(False).astype(bool)

    return entries, exits