import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_donchian": (10, 60, "int"),      # longitud del canal de Donchian de entrada (ruptura de máximos)
    "mult_atr": (0.5, 3.0, "float"),    # multiplicador de ATR exigido al rango verdadero de la barra de ruptura
    "atr_n": (5, 30, "int"),            # ventana del ATR usado como referencia de volatilidad "normal"
    "n_salida": (5, 30, "int"),         # longitud del canal de Donchian inverso de salida (más corto que el de entrada)
    "hold_max": (10, 120, "int"),       # número máximo de barras en posición antes de forzar la salida
}


def indicators(df, n_donchian, mult_atr, atr_n, n_salida, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)

    # Rango verdadero de cada barra (usa solo datos hasta la barra actual)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR de referencia calculado EXCLUYENDO la barra actual, para no contaminar
    # el umbral de expansión con el propio rango que se está evaluando.
    atr_ref = tr.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    # Canal de Donchian de entrada: máximo de los cierres previos, sin la barra actual.
    donchian_upper = close.shift(1).rolling(n_donchian, min_periods=n_donchian).max()

    # Canal de Donchian inverso de salida (más corto), también sobre cierres previos.
    donchian_lower_exit = close.shift(1).rolling(n_salida, min_periods=n_salida).min()

    # Mediana de volumen de las últimas n_donchian barras previas (filtro de participación).
    vol_median = volume.shift(1).rolling(n_donchian, min_periods=n_donchian).median()

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_ref": atr_ref,
            "donchian_upper": donchian_upper,
            "donchian_lower_exit": donchian_lower_exit,
            "vol_median": vol_median,
            "tr_atr_ratio": tr / atr_ref,
            "vol_ratio": volume / vol_median,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_donchian, mult_atr, atr_n, n_salida, hold_max):
    ind = indicators(df, n_donchian, mult_atr, atr_n, n_salida, hold_max)
    close = df["close"]
    volume = df["volume"]

    tr = ind["true_range"]
    atr_ref = ind["atr_ref"]
    donchian_upper = ind["donchian_upper"]
    donchian_lower_exit = ind["donchian_lower_exit"]
    vol_median = ind["vol_median"]

    breakout = close > donchian_upper
    range_expansion = tr > (mult_atr * atr_ref)
    participation = volume > vol_median

    raw_entries = (breakout & range_expansion & participation).fillna(False).to_numpy()
    raw_exit_channel = (close < donchian_lower_exit).fillna(False).to_numpy()

    n = len(df)
    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if raw_exit_channel[i] or bars_in_position >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if raw_entries[i]:
                entries_out[i] = True
                in_position = True
                bars_in_position = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits