import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_donchian": (40, 200, "int"),
    "n_salida": (10, 60, "int"),
    "exp_atr": (0.8, 2.0, "float"),
    "stop_atr": (1.5, 6.0, "float"),
    "atr_periodo": (7, 28, "int"),
}


def indicators(df, n_donchian, n_salida, exp_atr, stop_atr, atr_periodo):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_periodo, min_periods=atr_periodo, adjust=False).mean()
    atr_mediana_100 = atr.rolling(window=100, min_periods=100).median()

    donchian_max = high.rolling(window=n_donchian, min_periods=n_donchian).max().shift(1)
    donchian_min_salida = low.rolling(window=n_salida, min_periods=n_salida).min().shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_mediana_100"] = atr_mediana_100
    out["atr_ratio"] = atr / atr_mediana_100
    out["donchian_max"] = donchian_max
    out["donchian_min_salida"] = donchian_min_salida

    return out


def generate_signals(df, n_donchian, n_salida, exp_atr, stop_atr, atr_periodo):
    ind = indicators(df, n_donchian, n_salida, exp_atr, stop_atr, atr_periodo)
    close = df["close"]

    ruptura = close > ind["donchian_max"]
    rango_expandido = ind["atr_ratio"] >= exp_atr

    entradas_raw = (ruptura & rango_expandido).fillna(False)

    salida_rango = (close < ind["donchian_min_salida"]).fillna(False)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = -np.inf
    atr_vals = ind["atr"].values
    close_vals = close.values
    entradas_raw_vals = entradas_raw.values
    salida_rango_vals = salida_rango.values

    for i in range(n):
        if not en_posicion:
            if entradas_raw_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                max_desde_entrada = close_vals[i]
        else:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            atr_i = atr_vals[i]
            trailing_stop_hit = (
                not math.isnan(atr_i)
                and close_vals[i] <= max_desde_entrada - stop_atr * atr_i
            )

            if salida_rango_vals[i] or trailing_stop_hit:
                salidas.iloc[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf

    return entradas, salidas