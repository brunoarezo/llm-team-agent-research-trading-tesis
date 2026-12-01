import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "entry_hours": (1, 6, "int"),        # nro de barras finales del dia viernes consideradas "entrada"
    "min_down_atr": (0.1, 2.0, "float"), # caida minima del viernes en multiplos de ATR
    "atr_len": (5, 50, "int"),           # periodos (barras 1h) para el ATR
    "hold_bars": (12, 72, "int"),        # barras hasta la salida por tiempo
    "low_frac": (0.3, 0.7, "float"),     # umbral de posicion dentro del rango del viernes
}


def _prev_day_close(df):
    # Cierre del ultimo dia de trading anterior (causal: solo usa dias ya cerrados)
    dates = pd.Series(df.index.date, index=df.index)
    daily_close = df["close"].groupby(dates.values).last()
    daily_close = daily_close.sort_index()
    prev_close_by_day = daily_close.shift(1)
    prev_day_close = dates.map(prev_close_by_day)
    prev_day_close.index = df.index
    return prev_day_close.astype(float)


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, entry_hours, min_down_atr, atr_len, hold_bars, low_frac):
    idx = df.index
    dates = pd.Series(idx.date, index=idx)
    is_friday = pd.Series(idx.dayofweek == 4, index=idx)

    prev_day_close = _prev_day_close(df)
    atr = _atr(df, atr_len)

    # Rango acumulado del viernes hasta la barra actual (causal: solo min/max hasta ahora)
    grp_key = dates.astype(str) + np.where(is_friday.values, "_F", "")
    cum_high = df["high"].groupby(grp_key.values).cummax()
    cum_low = df["low"].groupby(grp_key.values).cummin()
    cum_high.index = idx
    cum_low.index = idx

    range_span = (cum_high - cum_low).replace(0.0, np.nan)
    pos_in_range = (df["close"] - cum_low) / range_span
    pos_in_range = pos_in_range.fillna(0.5)

    friday_ret = df["close"] / prev_day_close - 1.0

    # Posicion horaria dentro del dia: barras dentro de las ultimas `entry_hours` horas (0-23)
    hour_of_day = pd.Series(idx.hour, index=idx)
    in_entry_window = is_friday & (hour_of_day >= (24 - entry_hours))

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["prev_day_close"] = prev_day_close
    out["friday_ret"] = friday_ret
    out["cum_high"] = cum_high
    out["cum_low"] = cum_low
    out["pos_in_range"] = pos_in_range
    out["is_friday"] = is_friday.astype(float)
    out["in_entry_window"] = in_entry_window.astype(float)
    out["down_atr_mult"] = (-friday_ret * df["close"]) / atr.replace(0.0, np.nan)

    return out


def generate_signals(df, entry_hours, min_down_atr, atr_len, hold_bars, low_frac):
    ind = indicators(df, entry_hours, min_down_atr, atr_len, hold_bars, low_frac)

    valid = ind["atr"].notna() & ind["prev_day_close"].notna()

    down_move_ok = ind["down_atr_mult"] >= min_down_atr
    weak_close = ind["pos_in_range"] <= low_frac
    is_down = ind["friday_ret"] < 0.0

    entries = (
        (ind["in_entry_window"] > 0.5)
        & is_down
        & down_move_ok
        & weak_close
        & valid
    ).fillna(False)

    # Salida por tiempo: hold_bars barras despues de cada entrada (shift positivo = causal)
    time_exit = entries.shift(hold_bars, fill_value=False)

    # Salida anticipada: el cierre recupera el cierre del jueves previo
    price_exit = (df["close"] > ind["prev_day_close"]).fillna(False)

    exits = (time_exit | price_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits