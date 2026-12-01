import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (5, 30, "int"),
    "k_rango": (1.2, 3.0, "float"),
    "n_media": (5, 30, "int"),
    "pct_extremo": (0.15, 0.45, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, n_rango, k_rango, n_media, pct_extremo, hold_bars):
    rango = df["high"] - df["low"]
    R = rango.rolling(window=n_rango, min_periods=n_rango).mean()
    media_close = df["close"].rolling(window=n_media, min_periods=n_media).mean()
    umbral_extremo = df["low"] + pct_extremo * rango

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["R"] = R
    out["media_close"] = media_close
    out["umbral_extremo"] = umbral_extremo
    out["rango_expandido"] = rango > (k_rango * R)
    out["cierre_extremo_inferior"] = df["close"] < umbral_extremo
    out["cierre_bajo_media"] = df["close"] < media_close
    return out


def generate_signals(df, n_rango, k_rango, n_media, pct_extremo, hold_bars):
    ind = indicators(df, n_rango, k_rango, n_media, pct_extremo, hold_bars)

    cond_entrada = (
        ind["rango_expandido"]
        & ind["cierre_extremo_inferior"]
        & ind["cierre_bajo_media"]
    ).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    close = df["close"].values
    media_close = ind["media_close"].values
    cond = cond_entrada.values

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if cond[i]:
                entradas.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            media_valida = not np.isnan(media_close[i])
            retorno_media = media_valida and close[i] >= media_close[i]
            tiempo_agotado = barras_en_posicion >= hold_bars
            if retorno_media or tiempo_agotado:
                salidas.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0

    return entradas, salidas