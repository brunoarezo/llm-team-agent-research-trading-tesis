import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 28, "int"),
    "lookback": (40, 200, "int"),
    "pctl_low": (10.0, 40.0, "float"),
    "donchian_n": (10, 50, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, atr_n, lookback, pctl_low, donchian_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.ewm(alpha=1.0 / atr_n, adjust=False, min_periods=atr_n).mean()

    atr_n_int = int(atr_n)
    lookback_int = int(lookback)

    def rolling_percentile_rank(window):
        arr = window.values
        current = arr[-1]
        if np.isnan(current):
            return np.nan
        valid = arr[~np.isnan(arr)]
        if valid.size == 0:
            return np.nan
        return 100.0 * np.mean(valid <= current)

    atr_pctl = atr.rolling(window=lookback_int, min_periods=max(atr_n_int, 10)).apply(
        rolling_percentile_rank, raw=False
    )

    compression = atr_pctl < pctl_low

    donchian_n_int = int(donchian_n)
    prior_high = high.shift(1).rolling(window=donchian_n_int, min_periods=donchian_n_int).max()
    prior_low = low.shift(1).rolling(window=donchian_n_int, min_periods=donchian_n_int).min()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pctl"] = atr_pctl
    out["compression"] = compression.astype(float)
    out["prior_donchian_high"] = prior_high
    out["prior_donchian_low"] = prior_low

    return out


def generate_signals(df, atr_n, lookback, pctl_low, donchian_n, hold_max):
    ind = indicators(df, atr_n, lookback, pctl_low, donchian_n, hold_max)

    close = df["close"]

    compression_prev = ind["compression"].shift(1).fillna(0).astype(bool)
    breakout_up = close > ind["prior_donchian_high"]

    entries = (compression_prev & breakout_up).fillna(False)

    breakdown = (close < ind["prior_donchian_low"]).fillna(False)

    n = len(df)
    entries_arr = entries.values
    breakdown_arr = breakdown.values
    exits_arr = np.zeros(n, dtype=bool)

    hold_max_int = int(hold_max)
    in_position = False
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if breakdown_arr[i] or bars_in_trade >= hold_max_int:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0
                continue

        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_trade = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits