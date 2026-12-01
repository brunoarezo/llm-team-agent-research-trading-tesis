import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (50, 200, "int"),
    "k_panico": (1.5, 4.0, "float"),
    "pos_tercio": (0.15, 0.5, "float"),
    "h_barras": (6, 30, "int"),
}


def indicators(df, n_vol, k_panico, pos_tercio, h_barras):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(window=n_vol, min_periods=n_vol).std()

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    es_bajista = close < open_
    caida_extrema = log_ret < (-k_panico * sigma)
    cierre_en_tercio_inf = pos_en_rango < pos_tercio

    barra_panico = (es_bajista & caida_extrema & cierre_en_tercio_inf).fillna(False)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["sigma"] = sigma
    out["pos_en_rango"] = pos_en_rango
    out["barra_panico"] = barra_panico
    out["high_panico"] = high.where(barra_panico)
    out["low_panico"] = low.where(barra_panico)
    out["close_panico"] = close.where(barra_panico)
    return out


def generate_signals(df, n_vol, k_panico, pos_tercio, h_barras):
    close = df["close"]

    ind = indicators(df, n_vol, k_panico, pos_tercio, h_barras)
    barra_panico_prev = ind["barra_panico"].shift(1).fillna(False)
    close_panico_prev = ind["close_panico"].shift(1)
    high_panico_prev = ind["high_panico"].shift(1)
    low_panico_prev = ind["low_panico"].shift(1)

    confirmacion = close > close_panico_prev

    entries = (barra_panico_prev & confirmacion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_arr = high_panico_prev.to_numpy()
    low_arr = low_panico_prev.to_numpy()
    close_arr = close.to_numpy()

    for i in entry_idx:
        h_ref = high_arr[i]
        l_ref = low_arr[i]
        if np.isnan(h_ref) or np.isnan(l_ref):
            continue
        limite = min(n - 1, i + h_barras)
        exit_pos = limite
        for j in range(i + 1, limite + 1):
            cj = close_arr[j]
            if cj > h_ref or cj < l_ref:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    return entries, exits