import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "or_bars": (2, 8, "int"),
    "vol_mult": (0.8, 2.0, "float"),
    "tp_mult": (0.5, 2.0, "float"),
    "sl_mult": (0.5, 1.0, "float"),
    "max_bars": (8, 26, "int"),
}


def _session_id(index):
    return pd.Series(index.date, index=index)


def indicators(df, or_bars, vol_mult, tp_mult, sl_mult, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    session = _session_id(df.index)
    bar_num = session.groupby(session).cumcount()

    # Rango de apertura: max/min de las primeras or_bars barras (ya cerradas),
    # calculado con datos conocidos hasta el momento (expanding dentro de la ventana inicial)
    is_or_bar = bar_num < or_bars

    # máximo y mínimo acumulados dentro de las primeras or_bars barras de cada sesión
    high_or = high.where(is_or_bar)
    low_or = low.where(is_or_bar)
    vol_or = volume.where(is_or_bar)

    or_high = high_or.groupby(session).cummax()
    or_low = low_or.groupby(session).cummin()
    or_vol_cumsum = vol_or.groupby(session).cumsum()
    or_vol_cumcount = is_or_bar.astype(int).groupby(session).cumsum()
    or_vol_avg_building = or_vol_cumsum / or_vol_cumcount.replace(0, np.nan)

    # Congelar el rango de apertura y el volumen promedio una vez completadas
    # las or_bars barras iniciales: usamos el último valor disponible dentro
    # de la ventana (bar_num == or_bars - 1) y lo propagamos hacia adelante
    # solo dentro de la misma sesión (ffill), sin mirar al futuro.
    or_high_final = or_high.where(bar_num == (or_bars - 1))
    or_low_final = or_low.where(bar_num == (or_bars - 1))
    or_vol_avg_final = or_vol_avg_building.where(bar_num == (or_bars - 1))

    or_high_frozen = or_high_final.groupby(session).ffill()
    or_low_frozen = or_low_final.groupby(session).ffill()
    or_vol_avg_frozen = or_vol_avg_final.groupby(session).ffill()

    range_width = or_high_frozen - or_low_frozen

    breakout_vol_ratio = volume / or_vol_avg_frozen.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_num"] = bar_num
    out["or_high"] = or_high_frozen
    out["or_low"] = or_low_frozen
    out["range_width"] = range_width
    out["or_vol_avg"] = or_vol_avg_frozen
    out["breakout_vol_ratio"] = breakout_vol_ratio
    out["close"] = close
    return out


def generate_signals(df, or_bars, vol_mult, tp_mult, sl_mult, max_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, or_bars, vol_mult, tp_mult, sl_mult, max_bars)
    session = _session_id(df.index)
    bar_num = ind["bar_num"]

    after_or = bar_num >= or_bars
    has_range = ind["range_width"].notna() & (ind["range_width"] > 0)

    breakout_condition = (
        after_or
        & has_range
        & (close > ind["or_high"])
        & (ind["breakout_vol_ratio"] > vol_mult)
    )

    # Una sola entrada por sesión: tomar la primera barra que cumple la condición
    entries = breakout_condition & (
        breakout_condition.groupby(session).cumsum() == 1
    )

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    range_width_arr = ind["range_width"].to_numpy()
    session_arr = session.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    entry_idx = np.where(entries_arr)[0]
    for i in entry_idx:
        entry_price = close_arr[i]
        w = range_width_arr[i]
        if not np.isfinite(w) or w <= 0:
            continue
        target = entry_price + tp_mult * w
        stop = entry_price - sl_mult * w
        sess = session_arr[i]

        exit_bar = None
        count = 0
        for j in range(i + 1, n):
            if session_arr[j] != sess:
                break
            count += 1
            if high_arr[j] >= target:
                exit_bar = j
                break
            if low_arr[j] <= stop:
                exit_bar = j
                break
            if count >= max_bars:
                exit_bar = j
                break
        if exit_bar is not None:
            exits_arr[exit_bar] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits