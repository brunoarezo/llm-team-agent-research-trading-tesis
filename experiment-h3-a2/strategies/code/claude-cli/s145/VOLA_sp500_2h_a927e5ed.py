import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_pos_thresh": (0.05, 0.30, "float"),
    "vol_mult": (0.4, 1.3, "float"),
    "vol_window": (5, 30, "int"),
    "max_hold": (3, 20, "int"),
}


def indicators(df, close_pos_thresh, vol_mult, vol_window, max_hold):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low).replace(0.0, np.nan)

    # posicion relativa del cierre dentro del rango de su propia barra
    # 0 = cierre en el minimo, 1 = cierre en el maximo
    close_pos_in_range = (close - low) / rng

    # retorno de la barra respecto al cierre anterior (sin usar futuro)
    bar_return = close.pct_change()

    # actividad (tics/volumen) relativa a su propia media reciente
    avg_volume = volume.rolling(vol_window, min_periods=vol_window).mean()
    volume_ratio = volume / avg_volume

    out = pd.DataFrame(
        {
            "close_pos_in_range": close_pos_in_range,
            "bar_return": bar_return,
            "avg_volume": avg_volume,
            "volume_ratio": volume_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, close_pos_thresh, vol_mult, vol_window, max_hold):
    ind = indicators(df, close_pos_thresh, vol_mult, vol_window, max_hold)

    weak_close = ind["close_pos_in_range"] < close_pos_thresh
    negative_return = ind["bar_return"] < 0
    volume_contraction = ind["volume_ratio"] < vol_mult

    raw_entry = (weak_close & negative_return & volume_contraction).fillna(False)

    high = df["high"].to_numpy()
    close = df["close"].to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_high = np.nan
    bars_held = 0

    for i in range(n):
        if not in_position:
            if raw_entry_arr[i]:
                entries[i] = True
                in_position = True
                entry_high = high[i]
                bars_held = 0
        else:
            bars_held += 1
            if close[i] > entry_high or bars_held >= max_hold:
                exits[i] = True
                in_position = False
                entry_high = np.nan
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits