import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_n": (5, 20, "int"),        # ventana corta de volatilidad realizada
    "ratio_in": (1.0, 2.5, "float"),  # umbral de expansión vol_corta/vol_larga para entrar
    "sma_n": (30, 120, "int"),      # media móvil de tendencia mayor
    "hold_max": (3, 20, "int"),     # barras máximas en posición
}


def indicators(df, vol_n, ratio_in, sma_n, hold_max):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    vol_short = log_ret.rolling(vol_n).std()
    vol_long = log_ret.rolling(vol_n * 5).std()
    # evitar división por cero cuando la vol larga es nula al inicio de la serie
    vol_ratio = vol_short / vol_long.replace(0.0, np.nan)

    sma = close.rolling(sma_n).mean()

    # retorno acumulado (log) de las últimas 2 barras cerradas
    ret_2bar = np.log(close / close.shift(2))

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol_short": vol_short,
            "vol_long": vol_long,
            "vol_ratio": vol_ratio,
            "sma": sma,
            "ret_2bar": ret_2bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_n, ratio_in, sma_n, hold_max):
    ind = indicators(df, vol_n, ratio_in, sma_n, hold_max)
    close = df["close"]

    vol_ratio = ind["vol_ratio"]
    sma = ind["sma"]
    ret_2bar = ind["ret_2bar"]

    # condición cruda de entrada: expansión de volatilidad + tendencia mayor
    # intacta + pullback de 2 barras. No hay solapamiento con la condición de
    # salida (vol_ratio < 1.0) porque ratio_in >= 1.0 siempre, así que una
    # barra de entrada nunca puede ser simultáneamente barra de salida por vol.
    raw_entry = (vol_ratio > ratio_in) & (close > sma) & (ret_2bar < 0)
    raw_entry = raw_entry.fillna(False)

    vol_ratio_filled = vol_ratio.fillna(np.inf)  # NaN -> no dispara salida por vol

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_i = -1

    raw_entry_vals = raw_entry.values
    vol_ratio_vals = vol_ratio_filled.values

    for i in range(n):
        if not in_position:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
        else:
            bars_held = i - entry_i
            vol_normalized = vol_ratio_vals[i] < 1.0
            time_stop = bars_held >= hold_max
            if vol_normalized or time_stop:
                exits.iloc[i] = True
                in_position = False

    return entries, exits