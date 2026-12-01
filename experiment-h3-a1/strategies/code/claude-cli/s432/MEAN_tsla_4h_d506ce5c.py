import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_bars": (5, 15, "int"),
    "drop_atr": (1.5, 3.0, "float"),
    "atr_window": (10, 60, "int"),
    "hold_bars": (5, 20, "int"),
    "trend_len": (50, 250, "int"),
}


def indicators(df, lookback_bars, drop_atr, atr_window, hold_bars, trend_len):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_window).mean()
    atr_pct = atr / close

    cum_return = close / close.shift(lookback_bars) - 1.0
    drop_threshold_pct = -drop_atr * atr_pct

    sma_trend = close.rolling(trend_len).mean()

    close_lookback_ago = close.shift(lookback_bars)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["cum_return"] = cum_return
    out["drop_threshold_pct"] = drop_threshold_pct
    out["sma_trend"] = sma_trend
    out["close_lookback_ago"] = close_lookback_ago
    return out


def generate_signals(df, lookback_bars, drop_atr, atr_window, hold_bars, trend_len):
    close = df["close"]
    ind = indicators(df, lookback_bars, drop_atr, atr_window, hold_bars, trend_len)

    drop_condition = ind["cum_return"] < ind["drop_threshold_pct"]
    trend_condition = close > ind["sma_trend"]

    entry_signal = drop_condition & trend_condition
    entry_signal = entry_signal.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    target_level = np.nan

    entry_signal_arr = entry_signal.values
    close_arr = close.values
    close_lookback_ago_arr = ind["close_lookback_ago"].values

    for i in range(n):
        if not in_position:
            if entry_signal_arr[i]:
                target_level_candidate = close_lookback_ago_arr[i]
                if not np.isnan(target_level_candidate):
                    entries.iloc[i] = True
                    in_position = True
                    bars_in_trade = 0
                    target_level = target_level_candidate
        else:
            bars_in_trade += 1
            reached_target = close_arr[i] >= target_level
            time_exit = bars_in_trade >= hold_bars
            if reached_target or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                target_level = np.nan

    return entries, exits