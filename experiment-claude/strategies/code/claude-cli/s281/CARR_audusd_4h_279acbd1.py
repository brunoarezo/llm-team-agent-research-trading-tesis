import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tend": (30, 120, "int"),
    "n_caida": (3, 15, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "hold_max": (10, 60, "int"),
}


def indicators(df, n_tend, n_caida, k_sigma, hold_max):
    close = df["close"]

    ma_tend = close.rolling(n_tend, min_periods=n_tend).mean()

    ret = close.pct_change()
    ret_std_tend = ret.rolling(n_tend, min_periods=n_tend).std()

    ret_caida = close / close.shift(n_caida) - 1.0

    umbral_caida = -k_sigma * ret_std_tend * np.sqrt(n_caida)

    max_prev_caida = df["high"].rolling(n_caida, min_periods=n_caida).max().shift(n_caida)

    out = pd.DataFrame(index=df.index)
    out["ma_tend"] = ma_tend
    out["ret_std_tend"] = ret_std_tend
    out["ret_caida"] = ret_caida
    out["umbral_caida"] = umbral_caida
    out["max_prev_caida"] = max_prev_caida
    out["regimen_activo"] = close > ma_tend
    return out


def generate_signals(df, n_tend, n_caida, k_sigma, hold_max):
    close = df["close"]
    ind = indicators(df, n_tend, n_caida, k_sigma, hold_max)

    regimen_activo = ind["regimen_activo"]
    caida_brusca = ind["ret_caida"] < ind["umbral_caida"]

    entries_raw = (regimen_activo & caida_brusca).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    max_prev_caida = ind["max_prev_caida"]
    ma_tend = ind["ma_tend"]

    in_position = False
    bars_in_pos = 0
    nivel_recuperacion = np.nan

    close_vals = close.values
    ma_vals = ma_tend.values
    max_prev_vals = max_prev_caida.values
    entries_raw_vals = entries_raw.values

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                nivel_recuperacion = max_prev_vals[i]
        else:
            bars_in_pos += 1
            c = close_vals[i]
            ma = ma_vals[i]
            recupero = (not np.isnan(nivel_recuperacion)) and (c > nivel_recuperacion)
            regimen_roto = (not np.isnan(ma)) and (c < ma)
            tiempo_agotado = bars_in_pos >= hold_max

            if recupero or regimen_roto or tiempo_agotado:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                nivel_recuperacion = np.nan

    return entries, exits