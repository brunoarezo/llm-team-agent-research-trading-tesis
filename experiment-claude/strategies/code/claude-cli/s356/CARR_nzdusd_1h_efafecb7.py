import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_vol": (8, 40, "int"),
    "pct_vol": (0.60, 0.90, "float"),
    "vent_pct": (100, 500, "int"),
    "vent_tend": (20, 120, "int"),
    "hold_max": (50, 400, "int"),
}


def indicators(df, vent_vol, pct_vol, vent_pct, vent_tend, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    vol_real = log_ret.rolling(window=vent_vol, min_periods=vent_vol).std()

    pct_bajo = vol_real.rolling(window=vent_pct, min_periods=vent_pct).quantile(pct_vol)
    pct_alto = vol_real.rolling(window=vent_pct, min_periods=vent_pct).quantile(1.0 - pct_vol)

    media_tend = close.rolling(window=vent_tend, min_periods=vent_tend).mean()

    vent_corta = max(int(vent_tend / 4), 2)
    maximo_corto = close.rolling(window=vent_corta, min_periods=vent_corta).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_real"] = vol_real
    out["pct_bajo"] = pct_bajo
    out["pct_alto"] = pct_alto
    out["media_tend"] = media_tend
    out["maximo_corto"] = maximo_corto
    return out


def generate_signals(df, vent_vol, pct_vol, vent_pct, vent_tend, hold_max):
    close = df["close"]
    ind = indicators(df, vent_vol, pct_vol, vent_pct, vent_tend, hold_max)

    vol_real = ind["vol_real"]
    pct_bajo = ind["pct_bajo"]
    pct_alto = ind["pct_alto"]
    media_tend = ind["media_tend"]
    maximo_corto = ind["maximo_corto"]

    cond_vol_baja = vol_real < pct_bajo
    cond_tendencia = close > media_tend
    cond_retroceso = close < maximo_corto

    entries_raw = cond_vol_baja & cond_tendencia & cond_retroceso
    entries_raw = entries_raw.fillna(False)

    cond_vol_alta = (vol_real > pct_alto).fillna(False)
    cond_pierde_tend = (close < media_tend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_pos = 0

    entries_vals = entries_raw.values
    salida_vol_vals = cond_vol_alta.values
    salida_tend_vals = cond_pierde_tend.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = salida_vol_vals[i] or salida_tend_vals[i] or (barras_en_pos >= hold_max)
            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits