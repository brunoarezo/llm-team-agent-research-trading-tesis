import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (10, 60, "int"),
    "n_ref": (10, 60, "int"),
    "n_atr": (5, 30, "int"),
    "k_dev": (0.5, 3.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _slope(series, n):
    idx = np.arange(n, dtype=float)
    idx_mean = idx.mean()
    idx_var = ((idx - idx_mean) ** 2).sum()

    def _fit(y):
        if np.any(np.isnan(y)):
            return np.nan
        y_mean = y.mean()
        cov = ((idx - idx_mean) * (y - y_mean)).sum()
        return cov / idx_var if idx_var != 0 else np.nan

    return series.rolling(n).apply(_fit, raw=True)


def indicators(df, n_trend, n_ref, n_atr, k_dev, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    log_close = np.log(close)
    trend_slope = _slope(log_close, n_trend)

    sma_ref = close.rolling(n_ref).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n_atr).mean()

    deviation = (close - sma_ref) / atr.replace(0, np.nan)

    n_conf = 3
    rolling_min_low = low.rolling(n_conf).min()
    low_not_min = low > rolling_min_low
    bullish_bar = close > open_

    out = pd.DataFrame(index=df.index)
    out["trend_slope"] = trend_slope
    out["sma_ref"] = sma_ref
    out["atr"] = atr
    out["deviation"] = deviation
    out["low_not_min"] = low_not_min
    out["bullish_bar"] = bullish_bar
    return out


def generate_signals(df, n_trend, n_ref, n_atr, k_dev, hold_max):
    ind = indicators(df, n_trend, n_ref, n_atr, k_dev, hold_max)

    trend_up = ind["trend_slope"] > 0
    trend_down = ind["trend_slope"] < 0
    dislocated = ind["deviation"] < -k_dev
    exhaustion = ind["bullish_bar"] & ind["low_not_min"]

    entry_signal = trend_up & dislocated & exhaustion
    entry_signal = entry_signal.fillna(False)

    deviation_recovered = ind["deviation"] >= 0
    deviation_recovered = deviation_recovered.fillna(False)
    trend_broken = trend_down.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_vals = entry_signal.values
    recov_vals = deviation_recovered.values
    broken_vals = trend_broken.values

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_now = recov_vals[i] or broken_vals[i] or (bars_held >= hold_max)
            if exit_now:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits