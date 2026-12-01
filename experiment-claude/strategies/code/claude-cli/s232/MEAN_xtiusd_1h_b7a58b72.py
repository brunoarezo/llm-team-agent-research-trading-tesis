import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (30, 200, "int"),
    "vol_pct": (0.80, 0.98, "float"),
    "pos_cierre": (0.15, 0.45, "float"),
    "ret_n": (3, 20, "int"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, lookback, vol_pct, pos_cierre, ret_n, hold_bars):
    eps = 1e-12

    vol_rank = df["volume"].rolling(lookback).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    rango = df["high"] - df["low"]
    pos_en_rango = (df["close"] - df["low"]) / (rango + eps)

    close_pasado = df["close"].shift(ret_n)
    caida_previa = df["close"] < close_pasado

    max_previo = df["high"].shift(1).rolling(ret_n).max()

    out = pd.DataFrame(index=df.index)
    out["vol_rank"] = vol_rank
    out["pos_en_rango"] = pos_en_rango
    out["close_pasado"] = close_pasado
    out["caida_previa"] = caida_previa.astype(float)
    out["max_previo"] = max_previo
    return out


def generate_signals(df, lookback, vol_pct, pos_cierre, ret_n, hold_bars):
    ind = indicators(df, lookback, vol_pct, pos_cierre, ret_n, hold_bars)

    pico_tics = ind["vol_rank"] > vol_pct
    cierre_bajo = ind["pos_en_rango"] < pos_cierre
    caida_previa = ind["caida_previa"] > 0.5

    entries = (pico_tics & cierre_bajo & caida_previa).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())

    max_previo = ind["max_previo"]
    close = df["close"]

    for i in entry_idx:
        umbral_salida = max_previo.iloc[i]
        limite = min(i + hold_bars, n - 1)
        salida_hecha = False
        if not np.isnan(umbral_salida):
            for j in range(i + 1, limite + 1):
                if close.iloc[j] > umbral_salida:
                    exits.iloc[j] = True
                    salida_hecha = True
                    break
        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits