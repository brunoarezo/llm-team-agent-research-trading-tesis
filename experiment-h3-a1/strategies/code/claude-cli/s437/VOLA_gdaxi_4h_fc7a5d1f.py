import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_win": (10, 80, "int"),
    "vol_pct": (0.15, 0.6, "float"),
    "fall_lag": (3, 40, "int"),
    "trend_len": (100, 320, "int"),
    "hold_bars": (5, 50, "int"),
}


def indicators(df, vol_win, vol_pct, fall_lag, trend_len, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    vol = log_ret.rolling(vol_win).std()

    vol_percentile = vol.rolling(252 * 6, min_periods=vol_win * 2).apply(
        lambda x: (x < x.iloc[-1]).mean(), raw=False
    )

    vol_median_1y = vol.rolling(252 * 6, min_periods=vol_win * 2).median()

    vol_falling = vol < vol.shift(fall_lag)

    sma_trend = close.rolling(trend_len).mean()

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol"] = vol
    out["vol_percentile"] = vol_percentile
    out["vol_median_1y"] = vol_median_1y
    out["vol_falling"] = vol_falling
    out["sma_trend"] = sma_trend
    out["close"] = close

    return out


def generate_signals(df, vol_win, vol_pct, fall_lag, trend_len, hold_bars):
    ind = indicators(df, vol_win, vol_pct, fall_lag, trend_len, hold_bars)

    close = ind["close"]
    vol = ind["vol"]
    vol_percentile = ind["vol_percentile"]
    vol_median_1y = ind["vol_median_1y"]
    vol_falling = ind["vol_falling"].fillna(False)
    sma_trend = ind["sma_trend"]

    valid = vol.notna() & vol_percentile.notna() & sma_trend.notna()

    regime_contained = vol_percentile <= vol_pct
    uptrend = close > sma_trend

    entry_cond = (regime_contained & vol_falling & uptrend & valid).fillna(False)

    vol_regime_over = (vol > vol_median_1y).fillna(False)
    trend_broken = (close < sma_trend).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0

    entry_vals = entry_cond.to_numpy()
    vol_regime_over_vals = vol_regime_over.to_numpy()
    trend_broken_vals = trend_broken.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if (
                bars_in_pos >= hold_bars
                or vol_regime_over_vals[i]
                or trend_broken_vals[i]
            ):
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits