import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_rapido": (3, 8, "int"),
    "atr_lento": (30, 80, "int"),
    "ratio_entrada": (1.3, 2.2, "float"),
    "ratio_salida": (0.8, 1.2, "float"),
    "barras_max": (6, 24, "int"),
}


def _atr(df, periodo):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo).mean()


def indicators(df, atr_rapido, atr_lento, ratio_entrada, ratio_salida, barras_max):
    atr_fast = _atr(df, atr_rapido)
    atr_slow = _atr(df, atr_lento)
    ratio_vol = atr_fast / atr_slow
    retorno_barra = df["close"].pct_change()

    out = pd.DataFrame(index=df.index)
    out["atr_rapido"] = atr_fast
    out["atr_lento"] = atr_slow
    out["ratio_vol"] = ratio_vol
    out["retorno_barra"] = retorno_barra
    return out


def generate_signals(df, atr_rapido, atr_lento, ratio_entrada, ratio_salida, barras_max):
    ind = indicators(df, atr_rapido, atr_lento, ratio_entrada, ratio_salida, barras_max)
    ratio_vol = ind["ratio_vol"]
    retorno_barra = ind["retorno_barra"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    ratio_vol_vals = ratio_vol.values
    retorno_vals = retorno_barra.values

    for i in range(n):
        rv = ratio_vol_vals[i]
        ret = retorno_vals[i]

        if en_posicion:
            barras_en_posicion += 1
            condicion_normalizacion = (not np.isnan(rv)) and (rv < ratio_salida)
            condicion_tiempo = barras_en_posicion >= barras_max
            if condicion_normalizacion or condicion_tiempo:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_posicion = 0
        else:
            if (
                (not np.isnan(rv))
                and (not np.isnan(ret))
                and rv > ratio_entrada
                and ret < 0
            ):
                entries.iloc[i] = True
                en_posicion = True
                barras_en_posicion = 0

    return entries, exits