import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (9, 13, "int"),
    "dip_thr": (-1.5, 0.0, "float"),
    "hold_bars": (1, 6, "int"),
}


def _london_open_return(df):
    """Retorno acumulado (en fracción de ATR24) desde la apertura de Londres
    (primera barra del día de negociación) hasta la barra actual, usando solo
    barras ya cerradas (incluida la actual, tal como se conoce en su cierre)."""
    day = df.index.normalize()
    open_of_day = df["open"].groupby(day).transform("first")
    cum_ret = (df["close"] - open_of_day) / open_of_day
    return cum_ret


def _atr(df, periodo=24):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=periodo, min_periods=periodo).mean()
    return atr


def indicators(df, hora_entrada, dip_thr, hold_bars):
    atr = _atr(df, 24)
    cum_ret = _london_open_return(df)
    cum_ret_atr = cum_ret / atr.replace(0, np.nan) * df["close"]

    hour = df.index.hour
    weekday = df.index.dayofweek  # 0=lunes ... 3=jueves, 4=viernes

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr
    out["cum_ret_from_london_open"] = cum_ret
    out["cum_ret_in_atr"] = cum_ret_atr
    out["hour"] = hour
    out["weekday"] = weekday
    out["is_entry_hour"] = (hour == hora_entrada).astype(int)
    out["is_mon_thu"] = weekday.isin([0, 1, 2, 3]).astype(int)
    out["dip_condition"] = (cum_ret_atr < dip_thr).astype(int)

    return out


def generate_signals(df, hora_entrada, dip_thr, hold_bars):
    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ind = indicators(df, hora_entrada, dip_thr, hold_bars)

    weekday = df.index.dayofweek
    hour = df.index.hour
    day_key = df.index.normalize()

    entry_mask = (
        weekday.isin([0, 1, 2, 3])
        & (hour == hora_entrada)
        & (ind["cum_ret_in_atr"] < dip_thr)
    )
    entry_mask = pd.Series(entry_mask, index=df.index).fillna(False)

    entries[entry_mask.values] = True

    # Precalcular, para cada posición i, el último índice de barra del mismo
    # día de negociación (para forzar salida si hold_bars excede la sesión).
    day_codes = day_key.values
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        target_pos = pos + hold_bars
        current_day = day_codes[pos]

        # Encontrar el último índice del día dentro de los límites del array
        last_pos_of_day = pos
        j = pos
        while j < n and day_codes[j] == current_day:
            last_pos_of_day = j
            j += 1

        exit_pos = min(target_pos, last_pos_of_day)
        if exit_pos >= n:
            exit_pos = n - 1

        exits.iloc[exit_pos] = True

    return entries, exits