import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lento": (100, 300, "int"),
    "ma_rapido": (5, 30, "int"),
    "pull_n": (3, 12, "int"),
    "k_pull": (1.0, 3.0, "float"),
    "vol_mult": (1.2, 3.0, "float"),
}


def indicators(df, ma_lento, ma_rapido, pull_n, k_pull, vol_mult):
    close = df["close"]
    volume = df["volume"]

    ma_lenta_serie = close.rolling(ma_lento, min_periods=ma_lento).mean()
    ma_rapida_serie = close.rolling(ma_rapido, min_periods=ma_rapido).mean()

    ret1 = close.pct_change()
    ret_acum = close.pct_change(pull_n)
    vol_ret = ret1.rolling(100, min_periods=100).std()
    umbral_pullback = -k_pull * vol_ret

    vol_media50 = volume.rolling(50, min_periods=50).mean()
    ratio_volumen = volume / vol_media50

    tendencia_alcista = close > ma_lenta_serie
    pullback_profundo = ret_acum < umbral_pullback
    pico_volumen = ratio_volumen > vol_mult

    out = pd.DataFrame(index=df.index)
    out["ma_lenta"] = ma_lenta_serie
    out["ma_rapida"] = ma_rapida_serie
    out["ret_acumulado"] = ret_acum
    out["vol_retornos_100"] = vol_ret
    out["umbral_pullback"] = umbral_pullback
    out["vol_media_50"] = vol_media50
    out["ratio_volumen"] = ratio_volumen
    out["tendencia_alcista"] = tendencia_alcista.astype(float)
    out["pullback_profundo"] = pullback_profundo.astype(float)
    out["pico_volumen"] = pico_volumen.astype(float)

    return out


def generate_signals(df, ma_lento, ma_rapido, pull_n, k_pull, vol_mult):
    ind = indicators(df, ma_lento, ma_rapido, pull_n, k_pull, vol_mult)
    close = df["close"]

    entries = (
        (close > ind["ma_lenta"])
        & (ind["ret_acumulado"] < ind["umbral_pullback"])
        & (ind["ratio_volumen"] > vol_mult)
    ).fillna(False)

    salida_media = close > ind["ma_rapida"]
    salida_media = salida_media.fillna(False)

    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0
    max_bars = 30

    entries_arr = entries.to_numpy()
    salida_arr = salida_media.to_numpy()
    exits_arr = np.zeros(len(df), dtype=bool)

    for i in range(len(df)):
        if en_posicion:
            barras_en_posicion += 1
            if salida_arr[i] or barras_en_posicion >= max_bars:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_posicion = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits