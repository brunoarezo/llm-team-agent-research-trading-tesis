import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_exp": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "sma_larga": (20, 200, "int"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, k_exp, atr_n, sma_larga, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    tr_avg_prev = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)
    expansion_ratio = tr / tr_avg_prev

    sma_long = close.rolling(window=sma_larga, min_periods=sma_larga).mean()

    prior_high = high.rolling(window=atr_n, min_periods=atr_n).max().shift(1)

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["tr_avg_prev"] = tr_avg_prev
    out["expansion_ratio"] = expansion_ratio
    out["sma_long"] = sma_long
    out["prior_high"] = prior_high
    out["down_bar"] = (close < open_).astype(float)
    return out


def generate_signals(df, k_exp, atr_n, sma_larga, hold_bars):
    ind = indicators(df, k_exp, atr_n, sma_larga, hold_bars)
    close = df["close"]
    open_ = df["open"]

    down_bar = close < open_
    expansion = ind["expansion_ratio"] >= k_exp
    structure_up = close > ind["sma_long"]

    entries = (expansion & down_bar & structure_up).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    entry_idx = np.flatnonzero(entries.to_numpy())
    prior_high_vals = ind["prior_high"].to_numpy()
    close_vals = close.to_numpy()

    for i in entry_idx:
        exit_i = min(i + hold_bars, n - 1)
        ph = prior_high_vals[i]
        if not np.isnan(ph):
            for j in range(i + 1, exit_i + 1):
                if close_vals[j] > ph:
                    exit_i = j
                    break
        exits.iloc[exit_i] = True

    return entries, exits