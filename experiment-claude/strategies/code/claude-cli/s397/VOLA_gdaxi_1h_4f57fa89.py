import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_corta": (4, 20, "int"),
    "ventana_larga": (40, 180, "int"),
    "umbral_q": (1.2, 2.5, "float"),
    "hold_bars": (3, 15, "int"),
}


def indicators(df, ventana_corta, ventana_larga, umbral_q, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    vr_c = log_ret.rolling(window=ventana_corta, min_periods=ventana_corta).std()
    vr_l = log_ret.rolling(window=ventana_larga, min_periods=ventana_larga).std()

    q = vr_c / vr_l.replace(0, np.nan)

    ret_2b = np.log(close / close.shift(2))

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vr_c"] = vr_c
    out["vr_l"] = vr_l
    out["q"] = q
    out["ret_2b"] = ret_2b
    out["pos_en_rango"] = pos_en_rango

    return out


def generate_signals(df, ventana_corta, ventana_larga, umbral_q, hold_bars):
    ind = indicators(df, ventana_corta, ventana_larga, umbral_q, hold_bars)

    q = ind["q"]
    ret_2b = ind["ret_2b"]
    pos_en_rango = ind["pos_en_rango"]

    condicion_expansion = q > umbral_q
    condicion_caida = ret_2b < 0
    condicion_absorcion = pos_en_rango > (2.0 / 3.0)

    entries = (condicion_expansion & condicion_caida & condicion_absorcion).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    q_below_norm = (q < 1.0).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        limite = min(i + hold_bars, n - 1)
        salida_tiempo = limite

        salida_vol = None
        for j in range(i + 1, limite + 1):
            if q_below_norm.iloc[j]:
                salida_vol = j
                break

        if salida_vol is not None:
            idx_salida = salida_vol
        else:
            idx_salida = salida_tiempo

        exits.iloc[idx_salida] = True

    return entries, exits