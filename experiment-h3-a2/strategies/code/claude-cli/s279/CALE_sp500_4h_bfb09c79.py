import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "m": (5, 40, "int"),
    "hold_bars": (2, 20, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "n": (5, 40, "int"),
}


def indicators(df, dia_semana, m, hold_bars, tp_atr, n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_m = close.rolling(window=m, min_periods=m).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_n = tr.rolling(window=n, min_periods=n).mean()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    is_target_day = (dow == dia_semana).astype(int)

    # marca la primera barra de 4h de cada día (cambio de fecha respecto a la barra previa)
    day_id = pd.Series(df.index.date, index=df.index)
    is_first_bar_of_day = (day_id != day_id.shift(1)).astype(int)
    is_first_bar_of_day.iloc[0] = 1

    out = pd.DataFrame(
        {
            "sma_m": sma_m,
            "atr_n": atr_n,
            "is_target_day": is_target_day,
            "is_first_bar_of_day": is_first_bar_of_day,
        },
        index=df.index,
    )
    return out


def generate_signals(df, dia_semana, m, hold_bars, tp_atr, n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, dia_semana, m, hold_bars, tp_atr, n)
    sma_m = ind["sma_m"]
    atr_n = ind["atr_n"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = df.index.dayofweek
    day_id = df.index.date
    is_first_bar_of_day = np.empty(n_bars, dtype=bool)
    is_first_bar_of_day[0] = True
    for i in range(1, n_bars):
        is_first_bar_of_day[i] = day_id[i] != day_id[i - 1]

    # cierre del ultimo dia previo ya cerrado, alineado a cada barra sin usar futuro:
    # tomamos el close de la barra anterior a la primera barra del dia (cierre del dia previo)
    close_vals = close.values
    sma_vals = sma_m.values
    atr_vals = atr_n.values
    high_vals = high.values
    low_vals = low.values

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n_bars):
        if in_position:
            bars_held = i - entry_idx
            profit = close_vals[i] - entry_price
            tp_hit = (not np.isnan(entry_atr)) and (profit >= tp_atr * entry_atr)
            time_hit = bars_held >= hold_bars
            if tp_hit or time_hit:
                exits.iat[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan
            continue

        if is_first_bar_of_day[i] and dow[i] == dia_semana and i >= 1:
            prev_close = close_vals[i - 1]
            sma_val = sma_vals[i - 1]
            if not np.isnan(sma_val) and not np.isnan(atr_vals[i - 1]):
                if prev_close < sma_val:
                    entries.iat[i] = True
                    in_position = True
                    entry_idx = i
                    entry_price = close_vals[i]
                    entry_atr = atr_vals[i - 1]

    return entries, exits