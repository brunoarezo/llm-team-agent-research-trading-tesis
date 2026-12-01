import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_n": (10, 60, "int"),
    "caida_k": (1.5, 4.0, "float"),
    "tick_k": (1.5, 5.0, "float"),
    "rec_pct": (0.3, 0.9, "float"),
}


def indicators(df, vol_n, caida_k, tick_k, rec_pct):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol_std = log_ret.shift(1).rolling(vol_n).std()
    ret_prev = log_ret.shift(1)

    tick_vol = df["volume"]
    tick_median = tick_vol.shift(1).rolling(vol_n).median()
    tick_vol_prev = tick_vol.shift(1)

    caida_fuerte = (ret_prev < 0) & (ret_prev.abs() > caida_k * vol_std)
    tick_explosion = tick_vol_prev > tick_k * tick_median

    cascada_barra_anterior = (caida_fuerte & tick_explosion).astype(float)

    venta_agotada = df["volume"] < tick_vol_prev

    low_cascada = df["low"].shift(1)
    high_cascada = df["high"].shift(1)
    rango_cascada = (high_cascada - low_cascada)
    nivel_recuperacion = low_cascada + rec_pct * rango_cascada

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_std"] = vol_std
    out["tick_median"] = tick_median
    out["cascada_barra_anterior"] = cascada_barra_anterior
    out["venta_agotada"] = venta_agotada.astype(float)
    out["low_cascada"] = low_cascada
    out["rango_cascada"] = rango_cascada
    out["nivel_recuperacion"] = nivel_recuperacion
    return out


def generate_signals(df, vol_n, caida_k, tick_k, rec_pct):
    ind = indicators(df, vol_n, caida_k, tick_k, rec_pct)

    close = df["close"]

    entries = (ind["cascada_barra_anterior"] == 1) & (ind["venta_agotada"] == 1)
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    low_c = np.nan
    nivel_rec = np.nan

    for i in range(n):
        if not in_pos:
            if entries.iloc[i]:
                in_pos = True
                low_c = ind["low_cascada"].iloc[i]
                nivel_rec = ind["nivel_recuperacion"].iloc[i]
        else:
            c = close.iloc[i]
            perforado = (not math.isnan(low_c)) and c < low_c
            recuperado = (not math.isnan(nivel_rec)) and c >= nivel_rec
            if perforado or recuperado:
                exits.iloc[i] = True
                in_pos = False
                low_c = np.nan
                nivel_rec = np.nan

    return entries, exits