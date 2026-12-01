import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 40, "int"),
    "dev_mult": (1.0, 3.0, "float"),
    "trend_n": (30, 120, "int"),
    "hold_max": (3, 40, "int"),
    "rechazo_frac": (0.05, 0.4, "float"),
}


def indicators(df, ma_n, dev_mult, trend_n, hold_max, rechazo_frac):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    std = close.rolling(ma_n, min_periods=ma_n).std()
    banda_inferior = ma - dev_mult * std
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    rango = high - low
    rango_seguro = rango.replace(0, np.nan)
    pos_cierre_en_rango = (close - low) / rango_seguro

    return pd.DataFrame(
        {
            "ma": ma,
            "std": std,
            "banda_inferior": banda_inferior,
            "trend_ma": trend_ma,
            "rango": rango,
            "pos_cierre_en_rango": pos_cierre_en_rango,
        },
        index=df.index,
    )


def generate_signals(df, ma_n, dev_mult, trend_n, hold_max, rechazo_frac):
    ind = indicators(df, ma_n, dev_mult, trend_n, hold_max, rechazo_frac)

    tendencia_alcista = ind["ma"] > ind["trend_ma"]
    retroceso_bajo_banda = df["close"] < ind["banda_inferior"]
    rechazo_minimo = df["close"] > (df["low"] + rechazo_frac * ind["rango"])

    condicion_entrada = (tendencia_alcista & retroceso_bajo_banda & rechazo_minimo).fillna(False)
    condicion_salida_media = (df["close"] > ind["ma"]).fillna(False)

    n = len(df)
    cond_entrada_vals = condicion_entrada.to_numpy()
    cond_salida_vals = condicion_salida_media.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if cond_entrada_vals[i]:
                entries_arr[i] = True
                en_posicion = True
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if cond_salida_vals[i] or barras_en_posicion >= hold_max:
                exits_arr[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits