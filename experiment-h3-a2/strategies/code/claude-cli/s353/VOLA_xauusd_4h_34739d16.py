import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_corta": (5, 20, "int"),
    "n_larga": (30, 90, "int"),
    "ratio_umbral": (1.1, 2.5, "float"),
    "pct_rango": (0.1, 0.5, "float"),
    "hold_max": (6, 60, "int"),
}


def indicators(df, n_corta, n_larga, ratio_umbral, pct_rango, hold_max):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    rv_corta = log_ret.rolling(n_corta).std()
    rv_larga = log_ret.rolling(n_larga).std()
    ratio = rv_corta / rv_larga

    low_min_corta = df["low"].rolling(n_corta).min()
    high_max_corta = df["high"].rolling(n_corta).max()
    rango_corta = high_max_corta - low_min_corta
    nivel_no_panico = low_min_corta + pct_rango * rango_corta

    out = pd.DataFrame(index=df.index)
    out["rv_corta"] = rv_corta
    out["rv_larga"] = rv_larga
    out["ratio"] = ratio
    out["low_min_corta"] = low_min_corta
    out["rango_corta"] = rango_corta
    out["nivel_no_panico"] = nivel_no_panico
    return out


def generate_signals(df, n_corta, n_larga, ratio_umbral, pct_rango, hold_max):
    ind = indicators(df, n_corta, n_larga, ratio_umbral, pct_rango, hold_max)

    expansion = ind["ratio"] > ratio_umbral
    no_panico = df["close"] > ind["nivel_no_panico"]

    raw_entry = (expansion & no_panico).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    ratio_vals = ind["ratio"].values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            r = ratio_vals[i]
            normalizado = (not np.isnan(r)) and (r < 1.0)
            tiempo_cumplido = bars_in_pos >= hold_max
            if normalizado or tiempo_cumplido:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0

    return entries, exits