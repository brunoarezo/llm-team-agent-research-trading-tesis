import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "vol_mult": (1.2, 3.0, "float"),
    "cierre_bajo": (0.1, 0.4, "float"),
    "ma_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_lookback, vol_mult, cierre_bajo, ma_n, hold_max):
    vol_ma = df["volume"].rolling(vol_lookback, min_periods=vol_lookback).mean()
    vol_ratio = df["volume"] / vol_ma

    rng = df["high"] - df["low"]
    close_pos = (df["close"] - df["low"]) / rng.replace(0, np.nan)

    ma_close = df["close"].rolling(ma_n, min_periods=ma_n).mean()

    out = pd.DataFrame(
        {
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "close_pos": close_pos,
            "ma_close": ma_close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, vol_mult, cierre_bajo, ma_n, hold_max):
    ind = indicators(df, vol_lookback, vol_mult, cierre_bajo, ma_n, hold_max)

    capitulacion = (
        (df["volume"] > ind["vol_ma"] * vol_mult)
        & (ind["close_pos"] < cierre_bajo)
        & (df["close"] < ind["ma_close"])
    ).fillna(False)

    close = df["close"].to_numpy()
    ma_close = ind["ma_close"].to_numpy()
    cap = capitulacion.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            recuperado = (not np.isnan(ma_close[i])) and (close[i] > ma_close[i])
            if recuperado or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

        if (not in_position) and cap[i]:
            entries[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits