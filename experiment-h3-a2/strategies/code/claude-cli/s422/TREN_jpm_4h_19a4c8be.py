import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_ma": (40, 220, "int"),
    "pull_ma": (5, 35, "int"),
    "pull_depth": (0.3, 2.5, "float"),
    "hold_bars": (4, 25, "int"),
}


def indicators(df, trend_ma, pull_ma, pull_depth, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    trend_ma_series = close.rolling(trend_ma).mean()
    trend_ma_slope = trend_ma_series - trend_ma_series.shift(20)

    pull_ma_series = close.rolling(pull_ma).mean()

    prev_close = close.shift(1)
    prev_pull_ma = pull_ma_series.shift(1)

    # ATR(14) causal
    prev_close_full = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close_full).abs(),
        (low - prev_close_full).abs(),
    ], axis=1).max(axis=1)
    atr14 = tr.rolling(14).mean()

    dist_to_pull_ma = (close - pull_ma_series) / atr14

    out = pd.DataFrame({
        "trend_ma": trend_ma_series,
        "trend_ma_slope": trend_ma_slope,
        "pull_ma": pull_ma_series,
        "prev_close": prev_close,
        "prev_pull_ma": prev_pull_ma,
        "atr14": atr14,
        "dist_to_pull_ma": dist_to_pull_ma,
    }, index=df.index)

    return out


def generate_signals(df, trend_ma, pull_ma, pull_depth, hold_bars):
    close = df["close"]
    ind = indicators(df, trend_ma, pull_ma, pull_depth, hold_bars)

    uptrend = (close > ind["trend_ma"]) & (ind["trend_ma_slope"] > 0)

    crossed_back_above = (
        (ind["prev_close"] < ind["prev_pull_ma"]) & (close > ind["pull_ma"])
    )

    shallow_dip = (
        (close < ind["pull_ma"])
        & (ind["dist_to_pull_ma"] > -pull_depth)
        & (close > ind["trend_ma"])
    )

    pullback_condition = crossed_back_above | shallow_dip

    entries = (uptrend & pullback_condition).fillna(False)

    lost_trend_ma = (close < ind["trend_ma"]).fillna(False)

    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    n = len(df)
    lost_arr = lost_trend_ma.to_numpy()

    for pos in entry_positions:
        time_exit_pos = pos + hold_bars
        search_end = min(time_exit_pos, n - 1)
        exit_pos = None
        for j in range(pos + 1, search_end + 1):
            if lost_arr[j]:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = time_exit_pos if time_exit_pos < n else None
        if exit_pos is not None:
            exits.iloc[exit_pos] = True

    return entries, exits