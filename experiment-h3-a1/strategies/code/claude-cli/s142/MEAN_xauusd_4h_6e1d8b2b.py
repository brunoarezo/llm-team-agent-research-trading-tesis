import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_trend": (20, 100, "int"),
    "n_band": (10, 40, "int"),
    "k": (1.0, 3.0, "float"),
    "hold_max": (5, 40, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def indicators(df, n_trend, n_band, k, hold_max, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(window=n_trend, min_periods=n_trend).mean()
    sma_band = close.rolling(window=n_band, min_periods=n_band).mean()
    std_band = close.rolling(window=n_band, min_periods=n_band).std()
    lower_band = sma_band - k * std_band

    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = true_range.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_band"] = sma_band
    out["std_band"] = std_band
    out["lower_band"] = lower_band
    out["atr14"] = atr14
    out["true_range"] = true_range
    out["prev_close"] = prev_close
    out["prev_low"] = low.shift(1)
    out["touched_lower_band_prev"] = (low < lower_band).shift(1)

    return out


def generate_signals(df, n_trend, n_band, k, hold_max, stop_atr):
    ind = indicators(df, n_trend, n_band, k, hold_max, stop_atr)

    close = df["close"]
    low = df["low"]

    trend_up = close > ind["sma_trend"]
    retrace_touch_prev = ind["touched_lower_band_prev"].fillna(False).astype(bool)
    confirm_stop = close > close.shift(1)

    entry_condition = (trend_up & retrace_touch_prev & confirm_stop).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    sma_band_vals = ind["sma_band"].values
    atr_vals = ind["atr14"].values
    close_vals = close.values
    low_vals = low.values

    in_position = False
    bars_since_entry = 0
    entry_low = np.nan

    entry_cond_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_since_entry = 0
                entry_low = low_vals[i]
        else:
            bars_since_entry += 1

            reversion_exit = (not np.isnan(sma_band_vals[i])) and (close_vals[i] >= sma_band_vals[i])
            time_exit = bars_since_entry >= hold_max

            stop_valid = not np.isnan(atr_vals[i]) and not np.isnan(entry_low)
            stop_exit = stop_valid and (close_vals[i] < (entry_low - stop_atr * atr_vals[i]))

            if reversion_exit or time_exit or stop_exit:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan

    return entries, exits