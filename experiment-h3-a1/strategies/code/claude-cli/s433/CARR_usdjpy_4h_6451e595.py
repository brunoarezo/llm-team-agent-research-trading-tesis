import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 30, "int"),
    "vol_pct": (30, 50, "float"),
    "trend_ma": (50, 200, "int"),
    "hold_bars": (12, 36, "int"),
}


def indicators(df, vol_lookback, vol_pct, trend_ma, hold_bars):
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

    atr = tr.rolling(window=vol_lookback, min_periods=vol_lookback).mean()
    vol_ratio = atr / close

    vol_rank_pct = (
        vol_ratio.rolling(window=500, min_periods=50)
        .rank(pct=True)
        * 100.0
    )

    trend = close.rolling(window=trend_ma, min_periods=trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["vol_ratio"] = vol_ratio
    out["vol_rank_pct"] = vol_rank_pct
    out["trend_ma"] = trend
    out["above_trend"] = close > trend
    out["low_vol_regime"] = vol_rank_pct < vol_pct
    out["high_vol_regime"] = vol_rank_pct > 70.0
    return out


def generate_signals(df, vol_lookback, vol_pct, trend_ma, hold_bars):
    ind = indicators(df, vol_lookback, vol_pct, trend_ma, hold_bars)

    close = df["close"]
    low_vol = ind["low_vol_regime"].fillna(False)
    above_trend = ind["above_trend"].fillna(False)
    high_vol = ind["high_vol_regime"].fillna(False)
    below_trend = (close < ind["trend_ma"]).fillna(False)

    entry_cond = low_vol & above_trend

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0

    entry_vals = entry_cond.to_numpy()
    high_vol_vals = high_vol.to_numpy()
    below_trend_vals = below_trend.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            should_exit = (
                bars_in_trade >= hold_bars
                or high_vol_vals[i]
                or below_trend_vals[i]
            )
            if should_exit:
                exits_arr[i] = True
                in_position = False
                bars_in_trade = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits