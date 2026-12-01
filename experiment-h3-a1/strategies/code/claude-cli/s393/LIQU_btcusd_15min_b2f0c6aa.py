import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_vol": (20, 350, "int"),
    "k_sigma": (1.0, 5.0, "float"),
    "mult_tics": (1.0, 5.0, "float"),
    "hold_max": (2, 40, "int"),
}


def indicators(df, ventana_vol, k_sigma, mult_tics, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    ret_barra = close / open_ - 1.0

    vol_std = ret_barra.rolling(window=ventana_vol, min_periods=ventana_vol).std()
    vol_media = volume.rolling(window=ventana_vol, min_periods=ventana_vol).mean()

    umbral_caida = -k_sigma * vol_std
    umbral_tics = mult_tics * vol_media

    rango = (high - low).replace(0, np.nan)
    posicion_cierre = (close - low) / rango

    out = pd.DataFrame(index=df.index)
    out["ret_barra"] = ret_barra
    out["vol_std"] = vol_std
    out["umbral_caida"] = umbral_caida
    out["volumen_tics"] = volume
    out["vol_media"] = vol_media
    out["umbral_tics"] = umbral_tics
    out["posicion_cierre"] = posicion_cierre

    return out


def generate_signals(df, ventana_vol, k_sigma, mult_tics, hold_max):
    ind = indicators(df, ventana_vol, k_sigma, mult_tics, hold_max)

    cond_caida = ind["ret_barra"] < ind["umbral_caida"]
    cond_tics = ind["volumen_tics"] > ind["umbral_tics"]
    cond_cierre_bajo = ind["posicion_cierre"] < (1.0 / 3.0)

    condiciones_validas = ind["vol_std"].notna() & ind["vol_media"].notna() & ind["posicion_cierre"].notna()

    entries = cond_caida & cond_tics & cond_cierre_bajo & condiciones_validas
    entries = entries.fillna(False)

    open_ = df["open"]
    close = df["close"]
    n = len(df)

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.values)
    bloqueado_hasta = -1

    for i in entry_idx:
        if i <= bloqueado_hasta:
            continue
        open_entrada = open_.iloc[i]
        limite = min(i + hold_max, n - 1)
        salida_idx = None
        for j in range(i + 1, limite + 1):
            if close.iloc[j] > open_entrada:
                salida_idx = j
                break
        if salida_idx is None:
            salida_idx = limite
        exits.iloc[salida_idx] = True
        bloqueado_hasta = salida_idx

    # Invalidar entradas que caen dentro de una posición ya abierta
    entries_validas = pd.Series(False, index=df.index)
    en_posicion = False
    for idx in range(n):
        if en_posicion:
            if exits.iloc[idx]:
                en_posicion = False
            entries_validas.iloc[idx] = False
        else:
            if entries.iloc[idx]:
                entries_validas.iloc[idx] = True
                en_posicion = True

    return entries_validas, exits