import pandas as pd
import numpy as np

PARAM_SPACE = {
    "trend_n": (20, 80, "int"),
    "pull_mult": (0.8, 3.0, "float"),
    "atr_n": (7, 28, "int"),
    "vol_mult": (1.0, 2.5, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, trend_n, pull_mult, atr_n, vol_mult, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_trend_prev10 = sma_trend.shift(10)
    trend_up = (close > sma_trend) & (sma_trend > sma_trend_prev10)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    half_n = max(int(trend_n // 2), 2)
    swing_high = high.rolling(half_n, min_periods=half_n).max()
    prev_swing_high = swing_high.shift(1)

    pullback_depth = prev_swing_high - close
    pullback_ok = pullback_depth >= (pull_mult * atr)

    corr_vol_mean = volume.rolling(half_n, min_periods=half_n).mean().shift(1)

    turn_close_ok = (close > open_) & (close > prev_close)
    vol_ok = volume > (vol_mult * corr_vol_mean)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["sma_trend_prev10"] = sma_trend_prev10
    out["trend_up"] = trend_up.astype(float)
    out["atr"] = atr
    out["swing_high"] = swing_high
    out["prev_swing_high"] = prev_swing_high
    out["pullback_depth"] = pullback_depth
    out["pullback_ok"] = pullback_ok.astype(float)
    out["corr_vol_mean"] = corr_vol_mean
    out["turn_close_ok"] = turn_close_ok.astype(float)
    out["vol_ok"] = vol_ok.astype(float)
    return out


def generate_signals(df, trend_n, pull_mult, atr_n, vol_mult, hold_max):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    sma_trend = close.rolling(trend_n, min_periods=trend_n).mean()
    sma_trend_prev10 = sma_trend.shift(10)
    trend_up = (close > sma_trend) & (sma_trend > sma_trend_prev10)

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    half_n = max(int(trend_n // 2), 2)
    swing_high = high.rolling(half_n, min_periods=half_n).max()
    prev_swing_high = swing_high.shift(1)

    pullback_depth = prev_swing_high - close
    pullback_ok = pullback_depth >= (pull_mult * atr)

    corr_vol_mean = volume.rolling(half_n, min_periods=half_n).mean().shift(1)

    turn_close_ok = (close > open_) & (close > prev_close)
    vol_ok = volume > (vol_mult * corr_vol_mean)

    entries = (
        trend_up
        & pullback_ok
        & turn_close_ok
        & vol_ok
        & sma_trend.notna()
        & sma_trend_prev10.notna()
        & atr.notna()
        & prev_swing_high.notna()
        & corr_vol_mean.notna()
    )

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma_trend.to_numpy()
    target_arr = prev_swing_high.to_numpy()

    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    target_price = np.nan

    for i in range(n):
        if in_pos:
            bars_held = i - entry_idx
            sma_val = sma_arr[i]
            hit_target = (not np.isnan(target_price)) and (close_arr[i] >= target_price)
            invalidated = (not np.isnan(sma_val)) and (close_arr[i] < sma_val)
            timed_out = bars_held >= hold_max

            if hit_target or invalidated or timed_out:
                exits[i] = True
                in_pos = False
                entry_idx = -1
                target_price = np.nan
                continue

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_idx = i
            target_price = target_arr[i]

    exits_series = pd.Series(exits, index=df.index)

    return entries, exits_series