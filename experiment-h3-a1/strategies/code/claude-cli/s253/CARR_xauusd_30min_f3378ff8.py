import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_corte": (18, 23, "int"),
    "n_barras": (2, 8, "int"),
    "mult_rango": (0.8, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
    "atr_periodo": (10, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, hora_corte, n_barras, mult_rango, hold_bars, atr_periodo):
    close = df["close"]
    high = df["high"]

    tr = _true_range(df)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    bar_range = high - df["low"]
    range_ratio = bar_range / atr

    ret_n = close.pct_change(periods=n_barras)

    rolling_max_prev_n = high.shift(1).rolling(window=n_barras, min_periods=n_barras).max()

    hour = df.index.hour
    ventana_ini = (hora_corte - 1) % 24
    en_ventana = pd.Series(
        (hour == ventana_ini) | (hour == hora_corte),
        index=df.index,
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["range_ratio"] = range_ratio
    out["ret_n"] = ret_n
    out["rolling_max_prev_n"] = rolling_max_prev_n
    out["en_ventana_rollover"] = en_ventana.astype(float)
    return out


def generate_signals(df, hora_corte, n_barras, mult_rango, hold_bars, atr_periodo):
    ind = indicators(df, hora_corte, n_barras, mult_rango, hold_bars, atr_periodo)

    ret_n = ind["ret_n"]
    range_ratio = ind["range_ratio"]
    en_ventana = ind["en_ventana_rollover"] > 0.5
    rolling_max_prev_n = ind["rolling_max_prev_n"]

    cond_retorno_neg = ret_n < 0
    cond_rango_ok = range_ratio <= mult_rango

    entries = en_ventana & cond_retorno_neg & cond_rango_ok
    entries = entries.fillna(False)

    n = len(df)
    close = df["close"].values
    high = df["high"].values
    entries_arr = entries.values
    max_prev_arr = rolling_max_prev_n.values

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    umbral_max = np.nan

    for i in range(n):
        if in_position:
            barras_transcurridas = i - entry_idx
            salida_por_tiempo = barras_transcurridas >= hold_bars
            salida_por_maximo = (not np.isnan(umbral_max)) and (high[i] > umbral_max)
            if salida_por_tiempo or salida_por_maximo:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                umbral_max = np.nan

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            umbral_max = max_prev_arr[i]

    if in_position and n > 0:
        exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits