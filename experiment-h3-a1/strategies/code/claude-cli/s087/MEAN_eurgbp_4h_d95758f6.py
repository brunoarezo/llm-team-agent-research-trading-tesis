import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (5, 30, "int"),
    "k_band": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_ma, k_band, hold_max):
    close = df["close"]

    # Media móvil de referencia (ancla estructural del cruce)
    ma = close.rolling(window=n_ma, min_periods=n_ma).mean()

    # Volatilidad de los retornos de n_ma barras, expresada en unidades de precio
    ret = close.pct_change()
    ret_std = ret.rolling(window=n_ma, min_periods=n_ma).std()
    vol_price = ret_std * ma

    # Banda inferior: media - k_band desviaciones típicas (en precio)
    lower_band = ma - k_band * vol_price

    out = pd.DataFrame(
        {
            "ma": ma,
            "ret_std": ret_std,
            "vol_price": vol_price,
            "lower_band": lower_band,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_ma, k_band, hold_max):
    ind = indicators(df, n_ma, k_band, hold_max)
    close = df["close"]
    ma = ind["ma"]
    lower_band = ind["lower_band"]

    # Dos cierres consecutivos a la baja, con el último por debajo de la banda inferior
    down1 = close < close.shift(1)
    down2 = close.shift(1) < close.shift(2)
    entry_cond = (down1 & down2 & (close < lower_band)).to_numpy(dtype=bool)

    # Salida por reversión a la media
    exit_cond = (close > ma).to_numpy(dtype=bool)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_cond[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)
    return entries, exits