import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_caida": (4, 20, "int"),
    "k": (0.5, 3.0, "float"),
    "n_vol": (50, 300, "int"),
    "n_media": (5, 40, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_caida, k, n_vol, n_media, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret1 = close.pct_change()

    cum_ret = close / close.shift(n_caida) - 1.0

    vol_n = ret1.rolling(n_caida).std()
    vol_ref = vol_n.rolling(n_vol).std()

    umbral_caida = -k * vol_ref

    rng = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rng

    sma_close = close.rolling(n_media).mean()

    out = pd.DataFrame(index=df.index)
    out["cum_ret"] = cum_ret
    out["vol_ref"] = vol_ref
    out["umbral_caida"] = umbral_caida
    out["pos_en_rango"] = pos_en_rango
    out["sma_close"] = sma_close
    return out


def generate_signals(df, n_caida, k, n_vol, n_media, hold_max):
    ind = indicators(df, n_caida, k, n_vol, n_media, hold_max)

    caida_fuerte = ind["cum_ret"] < ind["umbral_caida"]
    cierre_fuerte = ind["pos_en_rango"] > 0.66

    entries = (caida_fuerte & cierre_fuerte).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    sma = ind["sma_close"]

    entry_idx = np.flatnonzero(entries.to_numpy())
    exited_until = -1

    for i in entry_idx:
        if i <= exited_until:
            continue
        limite = min(i + hold_max, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if pd.notna(sma.iloc[j]) and close.iloc[j] >= sma.iloc[j]:
                exits.iloc[j] = True
                exited_until = j
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite] = True
            exited_until = limite

    return entries, exits