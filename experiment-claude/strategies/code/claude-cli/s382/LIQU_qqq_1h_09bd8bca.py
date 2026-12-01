import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "k_sigma": (1.0, 3.5, "float"),
    "mult_rango": (1.1, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_media, k_sigma, mult_rango, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    media = close.rolling(n_media).mean()

    ret = close.pct_change()
    sigma_ret = ret.rolling(n_media).std()
    banda_inferior = media - k_sigma * sigma_ret * close

    prev_close = close.shift(1)
    rango_verdadero = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    mediana_rango = rango_verdadero.rolling(n_media).median()

    rango_barra = high - low
    pos_cierre_en_rango = (close - low) / rango_barra.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media"] = media
    out["banda_inferior"] = banda_inferior
    out["rango_verdadero"] = rango_verdadero
    out["mediana_rango"] = mediana_rango
    out["ratio_rango"] = rango_verdadero / mediana_rango
    out["pos_cierre_en_rango"] = pos_cierre_en_rango

    return out


def generate_signals(df, n_media, k_sigma, mult_rango, hold_max):
    close = df["close"]
    ind = indicators(df, n_media, k_sigma, mult_rango, hold_max)

    cond_banda = close < ind["banda_inferior"]
    cond_expansion = ind["rango_verdadero"] > mult_rango * ind["mediana_rango"]
    cond_cierre_bajo = ind["pos_cierre_en_rango"] < (1.0 / 3.0)

    señal_cruda = (cond_banda & cond_expansion & cond_cierre_bajo).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    señal_arr = señal_cruda.to_numpy()
    close_arr = close.to_numpy()
    media_arr = ind["media"].to_numpy()

    n = len(df)
    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            media_actual = media_arr[i]
            salir_por_media = (
                not np.isnan(media_actual) and close_arr[i] > media_actual
            )
            salir_por_tiempo = barras_en_posicion >= hold_max
            if salir_por_media or salir_por_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if i > 0 and señal_arr[i - 1]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits