import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vol_pctile": (5, 40, "int"),
    "drop_atr": (0.25, 1.5, "float"),
    "vol_window": (100, 600, "int"),
    "exit_bars": (2, 20, "int"),
}


def indicators(df, vol_pctile, drop_atr, vol_window, exit_bars):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=20, min_periods=20).mean()

    vol_rank_pctile = volume.rolling(window=vol_window, min_periods=vol_window).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) * 100.0, raw=False
    )
    vol_median = volume.rolling(window=vol_window, min_periods=vol_window).median()

    bar_drop = open_ - close
    drop_in_atr_units = bar_drop / atr.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_rank_pctile"] = vol_rank_pctile
    out["vol_median"] = vol_median
    out["drop_in_atr_units"] = drop_in_atr_units
    return out


def generate_signals(df, vol_pctile, drop_atr, vol_window, exit_bars):
    ind = indicators(df, vol_pctile, drop_atr, vol_window, exit_bars)

    low_volume = ind["vol_rank_pctile"] <= float(vol_pctile)
    big_drop = ind["drop_in_atr_units"] >= float(drop_atr)

    entries = (low_volume & big_drop).fillna(False)

    volume = df["volume"]
    liquidity_back = volume > ind["vol_median"]
    liquidity_back = liquidity_back.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entries_arr = entries.to_numpy()
    liquidity_back_arr = liquidity_back.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_position += 1
            if liquidity_back_arr[i] or bars_in_position >= exit_bars:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_position = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits