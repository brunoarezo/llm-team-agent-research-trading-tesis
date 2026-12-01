import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (2, 6, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr": (0.5, 3.0, "float"),
    "vol_pct": (60.0, 95.0, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, n_bars, atr_n, k_atr, vol_pct, hold_max):
    close = df["close"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    close_n_ago = close.shift(n_bars)
    cum_return = close - close_n_ago
    cum_return_atr = cum_return / atr.replace(0, np.nan)

    vol_rank = volume.rolling(100, min_periods=100).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) * 100.0, raw=True
    )

    bar_range = (high - low).replace(0, np.nan)
    close_position_in_range = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_return_atr"] = cum_return_atr
    out["vol_rank"] = vol_rank
    out["close_position_in_range"] = close_position_in_range
    out["close_n_ago"] = close_n_ago
    return out


def generate_signals(df, n_bars, atr_n, k_atr, vol_pct, hold_max):
    ind = indicators(df, n_bars, atr_n, k_atr, vol_pct, hold_max)
    close = df["close"]

    drop_condition = ind["cum_return_atr"] < -k_atr
    volume_expansion = ind["vol_rank"] > vol_pct
    absorption = ind["close_position_in_range"] > 0.5

    entries = drop_condition & volume_expansion & absorption
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    in_position = False
    entry_idx = -1
    recovery_level = np.nan

    close_n_ago = ind["close_n_ago"]
    entries_arr = entries.values
    close_arr = close.values
    close_n_ago_arr = close_n_ago.values

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                in_position = True
                entry_idx = i
                recovery_level = close_n_ago_arr[i]
        else:
            bars_held = i - entry_idx
            recovered = (
                not math.isnan(recovery_level) and close_arr[i] > recovery_level
            )
            timed_out = bars_held >= hold_max
            if recovered or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                recovery_level = np.nan

    return entries, exits