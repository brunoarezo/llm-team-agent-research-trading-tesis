import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "hora_entrada": (20, 22, "int"),
    "hora_salida": (6, 9, "int"),
    "hold_max": (6, 16, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    return pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)


def indicators(df, atr_n, hora_entrada, hora_salida, hold_max, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    atr_median_ref = atr.rolling(window=20 * atr_n, min_periods=20 * atr_n).median()
    contraccion = atr < atr_median_ref

    hour = df.index.hour
    es_hora_entrada = pd.Series(hour == hora_entrada, index=df.index)
    es_hora_salida = pd.Series(hour == hora_salida, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr"] = atr
    out["atr_median_ref"] = atr_median_ref
    out["contraccion"] = contraccion
    out["es_hora_entrada"] = es_hora_entrada
    out["es_hora_salida"] = es_hora_salida
    return out


def generate_signals(df, atr_n, hora_entrada, hora_salida, hold_max, stop_atr):
    ind = indicators(df, atr_n, hora_entrada, hora_salida, hold_max, stop_atr)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    atr_ready = ind["atr"].notna() & ind["atr_median_ref"].notna()
    entry_condition = (
        ind["es_hora_entrada"]
        & ind["contraccion"]
        & atr_ready
    )

    close = df["close"].values
    atr_vals = ind["atr"].values
    es_salida = ind["es_hora_salida"].values
    entry_cond_vals = entry_condition.values

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            stop_level = entry_price - stop_atr * entry_atr
            hit_stop = close[i] < stop_level
            hit_time_exit = bool(es_salida[i])
            hit_max_hold = bars_held >= hold_max

            if hit_stop or hit_time_exit or hit_max_hold:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries_arr[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr_vals[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits