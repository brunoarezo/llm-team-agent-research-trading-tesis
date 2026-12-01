import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_comp": (10, 40, "int"),
    "p_low": (10.0, 40.0, "float"),
    "k_exp": (1.3, 3.0, "float"),
    "close_frac": (0.55, 0.85, "float"),
    "n_exit": (5, 30, "int"),
}


def indicators(df, n_comp, p_low, k_exp, close_frac, n_exit):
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

    range_bar = high - low

    atr_comp = tr.rolling(n_comp, min_periods=n_comp).mean()

    atr_percentile = atr_comp.rolling(250, min_periods=50).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    exp_ratio = range_bar / atr_comp

    denom = (high - low).replace(0.0, np.nan)
    close_position = (close - low) / denom

    prior_high = high.shift(1).rolling(n_comp, min_periods=n_comp).max()

    ma_exit = close.rolling(n_exit, min_periods=n_exit).mean()

    out = pd.DataFrame(index=df.index)
    out["atr_comp"] = atr_comp
    out["atr_percentile"] = atr_percentile
    out["exp_ratio"] = exp_ratio
    out["close_position"] = close_position
    out["prior_high"] = prior_high
    out["ma_exit"] = ma_exit
    return out


def generate_signals(df, n_comp, p_low, k_exp, close_frac, n_exit):
    ind = indicators(df, n_comp, p_low, k_exp, close_frac, n_exit)
    close = df["close"]

    compressed = ind["atr_percentile"] <= p_low
    expanded = ind["exp_ratio"] >= k_exp
    closed_strong = ind["close_position"] >= close_frac
    breakout = close > ind["prior_high"]

    entries = compressed & expanded & closed_strong & breakout
    entries = entries.fillna(False)

    below_ma = close < ind["ma_exit"]
    weak_close = ind["close_position"] <= (1.0 - close_frac)

    exits = (below_ma | weak_close).fillna(False)

    return entries, exits