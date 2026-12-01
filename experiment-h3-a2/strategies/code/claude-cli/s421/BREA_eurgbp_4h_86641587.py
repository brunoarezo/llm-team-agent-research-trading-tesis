import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_rango": (10, 30, "int"),
    "n_atr": (50, 150, "int"),
    "umbral_compresion": (1.5, 3.0, "float"),
    "n_salida": (5, 12, "int"),
    "hold_max": (12, 42, "int"),
}


def _atr(df, n):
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
    return tr.rolling(n).mean()


def indicators(df, n_rango, n_atr, umbral_compresion, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    rolling_max = high.rolling(n_rango).max()
    rolling_min = low.rolling(n_rango).min()
    rango_n = (rolling_max - rolling_min).shift(1)

    atr_largo = _atr(df, n_atr).shift(1)

    compresion = rango_n / atr_largo

    ruptura_nivel = rolling_max.shift(1)
    salida_nivel = low.rolling(n_salida).min().shift(1)

    out = pd.DataFrame(
        {
            "rango_n": rango_n,
            "atr_largo": atr_largo,
            "compresion": compresion,
            "ruptura_nivel": ruptura_nivel,
            "salida_nivel": salida_nivel,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_rango, n_atr, umbral_compresion, n_salida, hold_max):
    ind = indicators(df, n_rango, n_atr, umbral_compresion, n_salida, hold_max)

    close = df["close"]

    compresion_prev = ind["compresion"].shift(1)
    comprimido = compresion_prev < umbral_compresion

    ruptura = close.shift(1) > ind["ruptura_nivel"].shift(1)

    entries_raw = (comprimido & ruptura).fillna(False)

    salida_nivel_prev = ind["salida_nivel"].shift(1)
    exit_donchian = (close.shift(1) < salida_nivel_prev).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entries_raw_arr = entries_raw.to_numpy()
    exit_donchian_arr = exit_donchian.to_numpy()

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if exit_donchian_arr[i] or bars_in_trade >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
        else:
            if entries_raw_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0

    return entries, exits