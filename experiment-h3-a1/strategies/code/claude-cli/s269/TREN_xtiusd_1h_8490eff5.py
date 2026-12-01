import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_entrada": (60, 400, "int"),
    "n_salida": (10, 100, "int"),
    "k_stop": (1.0, 6.0, "float"),
    "n_atr": (5, 40, "int"),
}


def indicators(df, n_entrada, n_salida, k_stop, n_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal alto/bajo de entrada, construidos SOLO con barras previas (excluye la actual)
    canal_alto = high.shift(1).rolling(window=n_entrada, min_periods=n_entrada).max()
    canal_alto_prev = canal_alto.shift(n_entrada)

    # Canal opuesto (bajo) para salida, también con barras previas
    canal_bajo_salida = low.shift(1).rolling(window=n_salida, min_periods=n_salida).min()

    # True range y ATR (rolling causal, sin centrar)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    pendiente_canal = canal_alto - canal_alto_prev

    out = pd.DataFrame(
        {
            "canal_alto": canal_alto,
            "canal_alto_prev": canal_alto_prev,
            "pendiente_canal": pendiente_canal,
            "canal_bajo_salida": canal_bajo_salida,
            "tr": tr,
            "atr": atr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_entrada, n_salida, k_stop, n_atr):
    close = df["close"]
    ind = indicators(df, n_entrada, n_salida, k_stop, n_atr)

    canal_alto = ind["canal_alto"]
    pendiente_canal = ind["pendiente_canal"]
    canal_bajo_salida = ind["canal_bajo_salida"]
    atr = ind["atr"]

    valid_entry = canal_alto.notna() & pendiente_canal.notna()
    entries = valid_entry & (close > canal_alto) & (pendiente_canal > 0)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan

    close_vals = close.values
    canal_bajo_vals = canal_bajo_salida.values
    atr_vals = atr.values
    entries_vals = entries.values
    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entries_vals[i]:
                in_position = True
                entry_price = close_vals[i]
                atr_at_entry = atr_vals[i]
                if np.isnan(atr_at_entry):
                    atr_at_entry = 0.0
                stop_price = entry_price - k_stop * atr_at_entry
        else:
            canal_bajo_i = canal_bajo_vals[i]
            cond_canal = (not np.isnan(canal_bajo_i)) and (close_vals[i] < canal_bajo_i)
            cond_stop = close_vals[i] < stop_price
            if cond_canal or cond_stop:
                exits_vals[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits