import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_ma": (10, 60, "int"),
    "k_desv": (1.0, 4.0, "float"),
    "n_atr": (10, 60, "int"),
    "atr_mult": (0.8, 2.5, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_ma, k_desv, n_atr, atr_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    ma = close.rolling(n_ma).mean()

    returns = close.pct_change()
    std_ret = returns.rolling(n_ma).std()

    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = true_range.rolling(n_atr).mean()

    dist_desv = (close - ma) / (ma * std_ret).replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["std_ret"] = std_ret
    out["true_range"] = true_range
    out["atr"] = atr
    out["dist_desv"] = dist_desv
    return out


def generate_signals(df, n_ma, k_desv, n_atr, atr_mult, hold_max):
    close = df["close"]
    ind = indicators(df, n_ma, k_desv, n_atr, atr_mult, hold_max)

    ma = ind["ma"]
    std_ret = ind["std_ret"]
    true_range = ind["true_range"]
    atr = ind["atr"]

    below_threshold = close < (ma - k_desv * std_ret * ma)
    range_expansion = true_range > (atr_mult * atr)

    entry_condition = (below_threshold & range_expansion).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    close_vals = close.values
    ma_vals = ma.values
    entry_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            reverted = (
                not np.isnan(ma_vals[i]) and close_vals[i] >= ma_vals[i]
            )
            timed_out = bars_in_position >= hold_max
            if reverted or timed_out:
                exits.iloc[i] = True
                in_position = False
                bars_in_position = 0

    return entries, exits