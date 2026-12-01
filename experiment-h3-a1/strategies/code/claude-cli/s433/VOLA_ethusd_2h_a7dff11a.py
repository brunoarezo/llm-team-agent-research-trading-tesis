import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (8, 60, "int"),
    "vol_pct": (20, 60, "int"),
    "reset_lookback": (20, 150, "int"),
    "hold_bars": (8, 60, "int"),
    "trend_ma": (30, 150, "int"),
}


def indicators(df, vol_lookback, vol_pct, reset_lookback, hold_bars, trend_ma):
    close = df["close"]
    returns = close.pct_change()

    realized_vol = returns.rolling(vol_lookback).std()

    vol_pctile_rank = realized_vol.rolling(500, min_periods=50).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0, raw=False
    )

    vol_thresh_low = realized_vol.rolling(500, min_periods=50).quantile(vol_pct / 100.0)
    vol_thresh_high = realized_vol.rolling(500, min_periods=50).quantile(0.70)

    was_high_vol = realized_vol >= vol_thresh_high
    had_recent_shock = was_high_vol.rolling(reset_lookback, min_periods=1).max().astype(bool)

    trend_sma = close.rolling(trend_ma).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_thresh_low"] = vol_thresh_low
    out["vol_thresh_high"] = vol_thresh_high
    out["vol_pctile_rank"] = vol_pctile_rank
    out["had_recent_shock"] = had_recent_shock
    out["trend_sma"] = trend_sma
    out["close_above_trend"] = close > trend_sma

    return out


def generate_signals(df, vol_lookback, vol_pct, reset_lookback, hold_bars, trend_ma):
    close = df["close"]
    ind = indicators(df, vol_lookback, vol_pct, reset_lookback, hold_bars, trend_ma)

    vol_crushed = ind["realized_vol"] < ind["vol_thresh_low"]
    had_shock = ind["had_recent_shock"]
    above_trend = ind["close_above_trend"]

    valid = ind["realized_vol"].notna() & ind["vol_thresh_low"].notna() & ind["trend_sma"].notna()

    entries = vol_crushed & had_shock & above_trend & valid
    entries = entries.fillna(False)

    vol_regime_broken = (ind["realized_vol"] >= ind["vol_thresh_high"]).fillna(False)
    below_trend = (~above_trend).fillna(True)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0
    entries_arr = entries.to_numpy()
    vol_break_arr = vol_regime_broken.to_numpy()
    below_trend_arr = below_trend.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_bars or vol_break_arr[i] or below_trend_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_held = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits