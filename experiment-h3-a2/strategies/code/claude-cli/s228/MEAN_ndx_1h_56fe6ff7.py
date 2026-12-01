import numpy as np
import pandas as pd

PARAM_SPACE = {
    "low_n": (4, 30, "int"),
    "atr_n": (5, 40, "int"),
    "k_range": (1.0, 3.0, "float"),
    "k_vol": (1.0, 3.0, "float"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, low_n, atr_n, k_range, k_vol, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low

    # Mínimo de las low_n barras ANTERIORES (excluye la barra actual con shift(1))
    prev_low_min = low.shift(1).rolling(low_n, min_periods=low_n).min()

    # Media del rango y del volumen de las atr_n barras ANTERIORES (excluye la actual)
    avg_range_prev = bar_range.shift(1).rolling(atr_n, min_periods=atr_n).mean()
    avg_vol_prev = volume.shift(1).rolling(atr_n, min_periods=atr_n).mean()

    # Posición del cierre dentro del rango de su propia barra (0 = mínimo, 1 = máximo)
    close_pos = pd.Series(
        np.where(bar_range > 0, (close - low) / bar_range, np.nan),
        index=df.index,
    )

    range_ratio = bar_range / avg_range_prev
    vol_ratio = volume / avg_vol_prev

    out = pd.DataFrame(
        {
            "bar_range": bar_range,
            "prev_low_min": prev_low_min,
            "avg_range_prev": avg_range_prev,
            "avg_vol_prev": avg_vol_prev,
            "close_pos": close_pos,
            "range_ratio": range_ratio,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, low_n, atr_n, k_range, k_vol, hold_max):
    ind = indicators(df, low_n, atr_n, k_range, k_vol, hold_max)

    # (a) cierre por debajo del mínimo de las low_n barras previas (barra de capitulación)
    cond_a = df["close"] < ind["prev_low_min"]
    # (b) rango de la barra muy superior al rango medio reciente
    cond_b = ind["bar_range"] > (k_range * ind["avg_range_prev"])
    # (c) volumen (proxy de tics) muy superior al volumen medio reciente
    cond_c = df["volume"] > (k_vol * ind["avg_vol_prev"])
    # (d) cierre en el tercio inferior del rango de la propia barra
    cond_d = ind["close_pos"] <= (1.0 / 3.0)

    entries_raw = (cond_a & cond_b & cond_c & cond_d).fillna(False)

    n = len(df)
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    entries_arr = entries_raw.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    hold_max_int = int(hold_max)
    in_position = False
    entry_high = -np.inf
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_arr[i] > entry_high or bars_held >= hold_max_int:
                exits_arr[i] = True
                in_position = False
        else:
            if entries_arr[i]:
                in_position = True
                entry_high = high_arr[i]
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits