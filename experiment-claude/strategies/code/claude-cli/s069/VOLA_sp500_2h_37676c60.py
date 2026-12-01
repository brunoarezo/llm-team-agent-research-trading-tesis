import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_window": (10, 60, "int"),
    "p_low": (10.0, 40.0, "float"),
    "p_high": (60.0, 90.0, "float"),
    "hold_bars": (2, 20, "int"),
}


def indicators(df, n_window, p_low, p_high, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_rank_low = tr.rolling(n_window).apply(
        lambda x: (x[-1] <= np.percentile(x, p_low)) * 1.0, raw=True
    )
    tr_rank_high = tr.rolling(n_window).apply(
        lambda x: (x[-1] >= np.percentile(x, p_high)) * 1.0, raw=True
    )

    ma = close.rolling(n_window).mean()

    bar_range = (high - low).replace(0, np.nan)
    close_position = (close - low) / bar_range

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_contraction_flag"] = tr_rank_low
    out["tr_expansion_flag"] = tr_rank_high
    out["ma"] = ma
    out["close_position_in_range"] = close_position
    return out


def generate_signals(df, n_window, p_low, p_high, hold_bars):
    ind = indicators(df, n_window, p_low, p_high, hold_bars)

    close = df["close"]

    contraction = ind["tr_contraction_flag"] == 1.0
    upper_half_close = ind["close_position_in_range"] > 0.5
    above_ma = close > ind["ma"]

    entries = contraction & upper_half_close & above_ma
    entries = entries.fillna(False)

    expansion = (ind["tr_expansion_flag"] == 1.0).fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    expansion_arr = expansion.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if expansion_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits