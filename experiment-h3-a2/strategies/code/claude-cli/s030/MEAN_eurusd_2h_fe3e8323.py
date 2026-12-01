import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_media": (10, 60, "int"),
    "k_banda": (1.0, 4.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, n_media, k_banda, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=n_media, min_periods=n_media).mean()

    returns = close.pct_change()
    ret_std = returns.rolling(window=n_media, min_periods=n_media).std()
    banda_precio = ret_std * close

    lower_band = sma - k_banda * banda_precio

    rango = high - low
    rango_prev = rango.shift(1)
    agotamiento = rango < rango_prev

    dist_desde_media = close - sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["ret_std"] = ret_std
    out["banda_precio"] = banda_precio
    out["lower_band"] = lower_band
    out["rango"] = rango
    out["rango_prev"] = rango_prev
    out["agotamiento"] = agotamiento.astype(float)
    out["dist_desde_media"] = dist_desde_media

    return out


def generate_signals(df, n_media, k_banda, hold_max):
    ind = indicators(df, n_media, k_banda, hold_max)
    close = df["close"]

    sobreextendido = close < ind["lower_band"]
    agotamiento = ind["agotamiento"] > 0.5

    entries = (sobreextendido & agotamiento).fillna(False)

    vuelta_a_media = close > ind["sma"]

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    vuelta_arr = vuelta_a_media.fillna(False).to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if vuelta_arr[i] or bars_in_position >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        else:
            if entries_arr[i]:
                in_position = True
                bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits