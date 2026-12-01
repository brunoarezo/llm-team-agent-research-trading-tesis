import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre": (14, 17, "int"),
    "k_sigma": (0.5, 2.5, "float"),
    "vol_n": (10, 60, "int"),
    "hold_bars": (2, 6, "int"),
}


def indicators(df, hora_cierre, k_sigma, vol_n, hold_bars):
    eps = 1e-9

    ret = df["close"].pct_change()
    vol = ret.rolling(vol_n, min_periods=vol_n).std()

    rng = (df["high"] - df["low"])
    close_pos = (df["close"] - df["low"]) / (rng + eps)

    hora = df.index.hour
    es_barra_cierre = pd.Series(hora == hora_cierre, index=df.index)

    ret_threshold = -k_sigma * vol

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_n_std"] = vol
    out["ret_threshold"] = ret_threshold
    out["close_pos_in_range"] = close_pos
    out["es_barra_cierre"] = es_barra_cierre.astype(float)

    return out


def generate_signals(df, hora_cierre, k_sigma, vol_n, hold_bars):
    eps = 1e-9

    ret = df["close"].pct_change()
    vol = ret.rolling(vol_n, min_periods=vol_n).std()

    rng = (df["high"] - df["low"])
    close_pos = (df["close"] - df["low"]) / (rng + eps)

    hora = df.index.hour
    es_barra_cierre = (hora == hora_cierre)

    caida_significativa = ret < (-k_sigma * vol)
    cierre_tercio_inferior = close_pos < 0.35

    entries = es_barra_cierre & caida_significativa & cierre_tercio_inferior
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    high_vals = df["high"].to_numpy()
    close_vals = df["close"].to_numpy()

    for i in entry_idx:
        entry_high = high_vals[i]
        limite_tiempo = min(i + hold_bars, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite_tiempo + 1):
            if close_vals[j] > entry_high:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite_tiempo] = True

    return entries, exits