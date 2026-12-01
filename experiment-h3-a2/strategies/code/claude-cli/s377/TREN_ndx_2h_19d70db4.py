import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_len": (30, 120, "int"),
    "pull_bars": (2, 5, "int"),
    "contr": (0.6, 1.4, "float"),
    "exit_look": (3, 15, "int"),
    "hold_max": (10, 40, "int"),
}


def indicators(df, trend_len, pull_bars, contr, exit_look, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_trend = close.rolling(trend_len).mean()
    sma_trend_slope = sma_trend - sma_trend.shift(10)

    ema20 = close.ewm(span=20, adjust=False).mean()

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr20 = tr.rolling(20).mean()

    rng = high - low
    avg_rng_pull = rng.rolling(pull_bars).mean()

    down_streak = (close < prev_close).astype(int)
    consec_down = down_streak.copy()
    for _ in range(1):
        pass
    # Compute consecutive-down-bar count using cumulative reset logic
    streak = pd.Series(0, index=close.index, dtype=float)
    count = 0
    vals = down_streak.values
    out = np.zeros(len(vals))
    for i in range(len(vals)):
        if vals[i] == 1:
            count += 1
        else:
            count = 0
        out[i] = count
    streak = pd.Series(out, index=close.index)

    rolling_max_exit = high.rolling(exit_look).max()

    out_df = pd.DataFrame({
        "sma_trend": sma_trend,
        "sma_trend_slope": sma_trend_slope,
        "ema20": ema20,
        "atr20": atr20,
        "avg_rng_pull": avg_rng_pull,
        "down_streak_count": streak,
        "rolling_max_exit": rolling_max_exit,
    }, index=df.index)

    return out_df


def generate_signals(df, trend_len, pull_bars, contr, exit_look, hold_max):
    close = df["close"]

    ind = indicators(df, trend_len, pull_bars, contr, exit_look, hold_max)

    sma_trend = ind["sma_trend"]
    sma_trend_slope = ind["sma_trend_slope"]
    ema20 = ind["ema20"]
    atr20 = ind["atr20"]
    avg_rng_pull = ind["avg_rng_pull"]
    down_streak_count = ind["down_streak_count"]
    rolling_max_exit = ind["rolling_max_exit"]

    in_uptrend = (close > sma_trend) & (sma_trend_slope > 0)

    consec_pullback = down_streak_count >= pull_bars
    below_ema_pullback = (close < ema20) & (close > sma_trend)
    is_pullback = consec_pullback | below_ema_pullback

    range_contraction = avg_rng_pull < (contr * atr20)

    valid = (
        sma_trend.notna()
        & sma_trend_slope.notna()
        & atr20.notna()
        & avg_rng_pull.notna()
    )

    entries = in_uptrend & is_pullback & range_contraction & valid
    entries = entries.fillna(False)

    resumed = close > rolling_max_exit.shift(1)
    trend_invalid = close < sma_trend

    exits_signal = (resumed | trend_invalid).fillna(False)

    # Materialize hold_max as a time-based exit using a position-tracking loop
    entries_arr = entries.values
    exits_signal_arr = exits_signal.values
    n = len(close)
    exits_out = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    for i in range(n):
        if in_position:
            bars_held += 1
            if exits_signal_arr[i] or bars_held >= hold_max:
                exits_out[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            # entry happens this bar (exit flag already resolved above)
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_out, index=df.index)

    return entries, exits