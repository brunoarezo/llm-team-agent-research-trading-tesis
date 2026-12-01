import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "pos_cierre": (0.4, 0.75, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_atr, k_rango, pos_cierre, hold_bars):
    rango = df["high"] - df["low"]
    media_rango = rango.rolling(n_atr).mean()
    ratio_rango = rango / media_rango

    denom = (df["high"] - df["low"]).replace(0, np.nan)
    pos_cierre_val = (df["close"] - df["low"]) / denom
    pos_cierre_val = pos_cierre_val.fillna(0.0)

    bajista = (df["close"] < df["open"]).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["ratio_rango"] = ratio_rango
    out["pos_cierre_val"] = pos_cierre_val
    out["bajista"] = bajista
    return out


def generate_signals(df, n_atr, k_rango, pos_cierre, hold_bars):
    ind = indicators(df, n_atr, k_rango, pos_cierre, hold_bars)

    condicion_rango = ind["ratio_rango"] > k_rango
    condicion_bajista = df["close"] < df["open"]
    condicion_cierre = ind["pos_cierre_val"] > pos_cierre

    entries = (condicion_rango & condicion_bajista & condicion_cierre).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    high_arr = df["high"].values
    close_arr = df["close"].values
    entry_idx = np.flatnonzero(entries.values)

    for i in entry_idx:
        high_entrada = high_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_marcada = False
        for j in range(i + 1, limite + 1):
            if close_arr[j] > high_entrada:
                exits.iloc[j] = True
                salida_marcada = True
                break
        if not salida_marcada:
            exits.iloc[limite] = True

    return entries, exits