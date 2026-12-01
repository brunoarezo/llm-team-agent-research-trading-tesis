import pandas as pd
import numpy as np

PARAM_SPACE = {
    "act_n": (72, 336, "int"),
    "act_umbral": (0.4, 0.95, "float"),
    "caida_umbral": (0.002, 0.02, "float"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, act_n, act_umbral, caida_umbral, hold_bars):
    vol_media = df["volume"].rolling(act_n, min_periods=act_n).mean()
    vol_ratio = df["volume"] / vol_media
    ret_barra = df["close"] / df["open"] - 1.0
    dow = df.index.dayofweek  # 5 = sábado, 6 = domingo
    es_finde = pd.Series((dow == 5) | (dow == 6), index=df.index)

    out = pd.DataFrame(index=df.index)
    out["vol_media"] = vol_media
    out["vol_ratio"] = vol_ratio
    out["ret_barra"] = ret_barra
    out["es_finde"] = es_finde
    return out


def generate_signals(df, act_n, act_umbral, caida_umbral, hold_bars):
    ind = indicators(df, act_n, act_umbral, caida_umbral, hold_bars)

    actividad_deprimida = ind["vol_ratio"] < act_umbral
    caida_fuerte = ind["ret_barra"] < -caida_umbral

    entries = ind["es_finde"] & actividad_deprimida & caida_fuerte
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_open = open_arr[i]
        limite = min(i + hold_bars, n - 1)
        salida_j = limite
        for j in range(i + 1, limite + 1):
            if close_arr[j] > entry_open:
                salida_j = j
                break
        exits.iloc[salida_j] = True

    return entries, exits