import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_caida": (1.0, 6.0, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "lookback_vol": (48, 192, "int"),
    "hold_max": (4, 40, "int"),
}


def indicators(df, umbral_caida, mult_vol, lookback_vol, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change() * 100.0
    rango = high - low

    vol_media = volume.rolling(lookback_vol, min_periods=lookback_vol).mean()

    ret_prev = ret.shift(1)
    vol_prev = volume.shift(1)
    rango_prev = rango.shift(1)
    vol_media_prev = vol_media.shift(1)
    high_prev = high.shift(1)

    cascada = (ret_prev < -umbral_caida) & (vol_prev > mult_vol * vol_media_prev)

    agotamiento_vol = volume < vol_prev
    agotamiento_rango = rango < rango_prev

    out = pd.DataFrame(index=df.index)
    out["ret_pct"] = ret
    out["ret_prev"] = ret_prev
    out["volumen"] = volume
    out["vol_prev"] = vol_prev
    out["vol_media"] = vol_media
    out["vol_media_prev"] = vol_media_prev
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["cascada_tminus1"] = cascada.astype(float)
    out["agotamiento_vol"] = agotamiento_vol.astype(float)
    out["agotamiento_rango"] = agotamiento_rango.astype(float)
    out["high_prev"] = high_prev

    return out


def generate_signals(df, umbral_caida, mult_vol, lookback_vol, hold_max):
    ind = indicators(df, umbral_caida, mult_vol, lookback_vol, hold_max)

    cascada = ind["cascada_tminus1"].fillna(0).astype(bool)
    agot_vol = ind["agotamiento_vol"].fillna(0).astype(bool)
    agot_rango = ind["agotamiento_rango"].fillna(0).astype(bool)

    entradas = cascada & agot_vol & agot_rango
    entradas = entradas.fillna(False)

    close = df["close"]
    high_prev = ind["high_prev"]

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    barra_entrada = -1
    nivel_salida = np.nan

    entradas_arr = entradas.to_numpy()
    close_arr = close.to_numpy()
    high_prev_arr = high_prev.to_numpy()

    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_transcurridas = i - barra_entrada
            condicion_precio = (
                not np.isnan(nivel_salida) and close_arr[i] > nivel_salida
            )
            condicion_tiempo = barras_transcurridas >= hold_max
            if condicion_precio or condicion_tiempo:
                salidas_arr[i] = True
                en_posicion = False
                nivel_salida = np.nan
        else:
            if entradas_arr[i]:
                en_posicion = True
                barra_entrada = i
                nivel_salida = high_prev_arr[i]

    salidas = pd.Series(salidas_arr, index=df.index)

    return entradas, salidas