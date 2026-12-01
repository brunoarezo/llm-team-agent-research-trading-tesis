import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "media_n": (30, 120, "int"),
    "std_n": (10, 60, "int"),
    "k_entrada": (1.5, 4.0, "float"),
    "stop_atr": (1.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, media_n, std_n, k_entrada, stop_atr, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(media_n, min_periods=media_n).mean()

    ret = close.pct_change()
    std_ret = ret.rolling(std_n, min_periods=std_n).std()

    banda_inferior = media - k_entrada * std_ret * close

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

    dist_media = (close - media) / media

    out = pd.DataFrame(
        {
            "media": media,
            "std_ret": std_ret,
            "banda_inferior": banda_inferior,
            "atr14": atr14,
            "dist_media": dist_media,
        },
        index=df.index,
    )
    return out


def generate_signals(df, media_n, std_n, k_entrada, stop_atr, hold_max):
    close = df["close"]
    ind = indicators(df, media_n, std_n, k_entrada, stop_atr, hold_max)

    media = ind["media"]
    banda_inferior = ind["banda_inferior"]
    atr14 = ind["atr14"]

    valido = media.notna() & banda_inferior.notna() & atr14.notna()

    señal_dislocacion = valido & (close < banda_inferior)

    entradas = señal_dislocacion.shift(1).fillna(False).astype(bool)

    n = len(df)
    entries_arr = entradas.to_numpy()
    close_arr = close.to_numpy()
    media_arr = media.to_numpy()
    atr_arr = atr14.to_numpy()

    salidas = np.zeros(n, dtype=bool)

    en_posicion = False
    precio_entrada = np.nan
    stop_precio = np.nan
    barras_en_pos = 0

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida_objetivo = (not np.isnan(media_arr[i])) and (close_arr[i] > media_arr[i])
            salida_stop = close_arr[i] < stop_precio
            salida_tiempo = barras_en_pos >= hold_max

            if salida_objetivo or salida_stop or salida_tiempo:
                salidas[i] = True
                en_posicion = False
                precio_entrada = np.nan
                stop_precio = np.nan
                barras_en_pos = 0
                continue

        if (not en_posicion) and entries_arr[i]:
            en_posicion = True
            precio_entrada = close_arr[i]
            atr_val = atr_arr[i] if not np.isnan(atr_arr[i]) else 0.0
            stop_precio = precio_entrada - stop_atr * atr_val
            barras_en_pos = 0

    entradas_final = pd.Series(entries_arr, index=df.index)
    salidas_final = pd.Series(salidas, index=df.index)

    return entradas_final, salidas_final