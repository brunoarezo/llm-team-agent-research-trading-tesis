import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_pct_window": (60, 600, "int"),
    "compression_pct": (0.1, 0.4, "float"),
    "breakout_lookback": (5, 40, "int"),
    "hold_bars": (3, 30, "int"),
}


def indicators(df, atr_pct_window, compression_pct, breakout_lookback, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr14 = tr.rolling(window=14, min_periods=14).mean()
    atr_ratio = atr14 / close

    min_periods = max(10, atr_pct_window // 4)
    atr_ratio_percentile = atr_ratio.rolling(
        window=atr_pct_window, min_periods=min_periods
    ).quantile(compression_pct)

    compressed = atr_ratio < atr_ratio_percentile

    recent_high = high.rolling(
        window=breakout_lookback, min_periods=breakout_lookback
    ).max()

    pre_entry_low3 = low.rolling(window=3, min_periods=3).min()

    out = pd.DataFrame(index=df.index)
    out["atr_ratio"] = atr_ratio
    out["atr_ratio_percentile"] = atr_ratio_percentile
    out["compressed"] = compressed
    out["recent_high"] = recent_high
    out["pre_entry_low3"] = pre_entry_low3
    return out


def generate_signals(df, atr_pct_window, compression_pct, breakout_lookback, hold_bars):
    ind = indicators(
        df,
        atr_pct_window=atr_pct_window,
        compression_pct=compression_pct,
        breakout_lookback=breakout_lookback,
        hold_bars=hold_bars,
    )

    close = df["close"]

    compression_prev = ind["compressed"].shift(1).fillna(False)
    recent_high_prev = ind["recent_high"].shift(1)

    entries_raw = compression_prev & (close > recent_high_prev)
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    pre_entry_low3 = ind["pre_entry_low3"]

    in_position = False
    entry_idx = -1
    failed_low = np.nan

    for i in range(n):
        if not in_position:
            if entries_raw.iloc[i] and not np.isnan(pre_entry_low3.iloc[i - 1] if i > 0 else np.nan):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                failed_low = pre_entry_low3.iloc[i - 1] if i > 0 else np.nan
        else:
            bars_held = i - entry_idx
            failed_breakout = (not np.isnan(failed_low)) and (close.iloc[i] < failed_low)
            time_exit = bars_held >= hold_bars
            if failed_breakout or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                failed_low = np.nan

    return entries, exits