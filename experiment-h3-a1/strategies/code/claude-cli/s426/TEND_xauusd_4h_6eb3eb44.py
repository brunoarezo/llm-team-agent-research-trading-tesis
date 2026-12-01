import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "breakout_len": (10, 150, "int"),
    "trend_len": (20, 250, "int"),
    "trend_sigma": (0.3, 2.5, "float"),
    "atr_cap_pct": (1.2, 99.0, "float"),
    "atr_mult_trail": (1.5, 6.0, "float"),
}


def _atr(df, length):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def indicators(df, breakout_len, trend_len, trend_sigma, atr_cap_pct, atr_mult_trail):
    close = df["close"]

    atr14 = _atr(df, 14)

    prior_high = close.shift(1).rolling(breakout_len, min_periods=breakout_len).max()

    sma_trend = close.rolling(trend_len, min_periods=trend_len).mean()
    trend_z = (close - sma_trend) / atr14.replace(0, np.nan)

    atr_median250 = atr14.rolling(250, min_periods=max(14, trend_len)).median()
    atr_ratio = atr14 / atr_median250.replace(0, np.nan)

    breakout_flag = (close > prior_high).astype(float)
    trend_flag = (trend_z > trend_sigma).astype(float)
    vol_ok_flag = (atr_ratio < atr_cap_pct).astype(float)

    out = pd.DataFrame(
        {
            "atr14": atr14,
            "prior_high": prior_high,
            "sma_trend": sma_trend,
            "trend_z": trend_z,
            "atr_median250": atr_median250,
            "atr_ratio": atr_ratio,
            "breakout_flag": breakout_flag,
            "trend_flag": trend_flag,
            "vol_ok_flag": vol_ok_flag,
        },
        index=df.index,
    )
    return out


def generate_signals(df, breakout_len, trend_len, trend_sigma, atr_cap_pct, atr_mult_trail):
    ind = indicators(
        df,
        breakout_len=breakout_len,
        trend_len=trend_len,
        trend_sigma=trend_sigma,
        atr_cap_pct=atr_cap_pct,
        atr_mult_trail=atr_mult_trail,
    )

    close = df["close"]
    atr14 = ind["atr14"]

    entry_cond = (
        (close > ind["prior_high"])
        & (ind["trend_z"] > trend_sigma)
        & (ind["atr_ratio"] < atr_cap_pct)
    )
    entry_cond = entry_cond.fillna(False)

    max_bars = 240  # fixed internal forced-exit horizon window reference (not a free param)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.values
    atr_vals = atr14.values
    entry_vals = entry_cond.values

    in_position = False
    bars_in_trade = 0
    running_max_close = -np.inf

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_in_trade = 0
                running_max_close = close_vals[i]
        else:
            bars_in_trade += 1
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            cur_atr = atr_vals[i]
            trail_stop_hit = False
            if not math.isnan(cur_atr):
                trail_level = running_max_close - atr_mult_trail * cur_atr
                if close_vals[i] < trail_level:
                    trail_stop_hit = True

            time_stop_hit = bars_in_trade >= max_bars

            if trail_stop_hit or time_stop_hit:
                exits[i] = True
                in_position = False
                bars_in_trade = 0
                running_max_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits