import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_lookback": (1, 5, "int"),      # nº de barras cerradas previas usadas para medir la debilidad
    "entry_hour": (12, 23, "int"),      # hora (UTC del índice) a partir de la cual se considera "última barra del viernes"
    "gap_hours": (20.0, 70.0, "float"), # horas de hueco entre barras para detectar la reapertura de fin de semana
    "hold_bars": (6, 20, "int"),        # tope de barras en posición si la reapertura no llega antes
}


def indicators(df, ret_lookback, entry_hour, gap_hours, hold_bars):
    close = df["close"]

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    # Última barra del viernes (proxy calendario: viernes y hora >= entry_hour)
    is_friday_late = ((dow == 4) & (hour >= entry_hour)).astype(int)

    # Debilidad materializada en barras ya cerradas: retorno de las ret_lookback
    # barras previas a la última cerrada (close.shift(1) es la última barra ya cerrada).
    prior_close = close.shift(1)
    lookback_close = close.shift(1 + ret_lookback)
    weakness_ret = (prior_close - lookback_close) / lookback_close

    # Hueco temporal entre esta barra y la anterior (causal: solo usa timestamps
    # pasados/actuales, no precios futuros). Permite detectar la reapertura.
    idx_series = pd.Series(df.index, index=df.index)
    time_diff_hours = idx_series.diff().dt.total_seconds() / 3600.0
    is_reopen = (time_diff_hours > gap_hours).astype(int)

    out = pd.DataFrame(
        {
            "weakness_ret": weakness_ret,
            "is_friday_late": is_friday_late,
            "is_reopen": is_reopen,
            "time_diff_hours": time_diff_hours,
            "hold_bars_param": float(hold_bars),
        },
        index=df.index,
    )
    return out


def generate_signals(df, ret_lookback, entry_hour, gap_hours, hold_bars):
    ind = indicators(df, ret_lookback, entry_hour, gap_hours, hold_bars)

    weakness_ret = ind["weakness_ret"]
    is_friday_late = ind["is_friday_late"] == 1
    is_reopen = ind["is_reopen"] == 1

    raw_entry = is_friday_late & (weakness_ret < 0)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    raw_entry_vals = raw_entry.to_numpy()
    is_reopen_vals = is_reopen.to_numpy()

    in_position = False
    bars_since_entry = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
        else:
            bars_since_entry += 1
            # Salida en la primera barra de reapertura, o al tope de hold_bars,
            # lo que ocurra primero.
            if is_reopen_vals[i] or bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False
                bars_since_entry = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits