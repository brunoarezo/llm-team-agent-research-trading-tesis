import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_fijacion": (13, 17, "int"),
    "k_barras": (2, 10, "int"),
    "umbral_mov": (0.3, 2.5, "float"),
    "hold_barras": (1, 8, "int"),
    "vol_mult": (0.8, 2.0, "float"),
}


def indicators(df, hora_fijacion, k_barras, umbral_mov, hold_barras, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    ret_k = close.pct_change(k_barras)

    vol_media20 = volume.rolling(20, min_periods=20).mean()

    is_pre_fix_bar = (df.index.hour == hora_fijacion) & (df.index.minute >= 0)
    # Identifica exactamente la primera barra de la hora declarada como
    # "barra previa a la ventana de fijación": su cierre ocurre
    # inmediatamente antes del inicio de la ventana (hora_fijacion:30->31).
    # Se usa la barra con minute==0 de esa hora como referencia de la
    # barra que cierra justo antes de la ventana de fijación.
    es_barra_pre_fijacion = (df.index.hour == hora_fijacion) & (df.index.minute == 0)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["ret_k"] = ret_k
    out["ret_k_norm_atr"] = ret_k * close.shift(1) / atr14
    out["vol_media20"] = vol_media20
    out["vol_ratio"] = volume / vol_media20
    out["es_barra_pre_fijacion"] = es_barra_pre_fijacion.astype(float)
    return out


def generate_signals(df, hora_fijacion, k_barras, umbral_mov, hold_barras, vol_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    ret_k = close.pct_change(k_barras)
    ret_k_norm_atr = (ret_k * close.shift(1)) / atr14

    vol_media20 = volume.rolling(20, min_periods=20).mean()
    vol_ratio = volume / vol_media20

    es_barra_pre_fijacion = (df.index.hour == hora_fijacion) & (df.index.minute == 0)

    condicion_desplazamiento = (ret_k > 0) & (ret_k_norm_atr > umbral_mov)
    condicion_volumen = vol_ratio > vol_mult

    entries = (
        pd.Series(es_barra_pre_fijacion, index=df.index)
        & condicion_desplazamiento
        & condicion_volumen
        & atr14.notna()
        & vol_media20.notna()
    ).fillna(False)

    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    fechas = df.index
    for i in entry_idx:
        salida_i = i + hold_barras
        if salida_i >= n:
            salida_i = n - 1
        # Acotar la salida dentro de la misma sesión de trading (mismo día
        # calendario) que la entrada: si el hold cruzaría de día, se cierra
        # en la última barra disponible de ese mismo día.
        dia_entrada = fechas[i].date()
        while salida_i > i and fechas[salida_i].date() != dia_entrada:
            salida_i -= 1
        exits.iloc[salida_i] = True

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits