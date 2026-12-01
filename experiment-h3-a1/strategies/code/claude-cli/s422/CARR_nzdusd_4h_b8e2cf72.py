import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_slow": (40, 180, "int"),
    "pullback_bars": (4, 20, "int"),
    "vol_pct": (30, 80, "float"),
    "hold_max": (5, 25, "int"),
    "stop_atr": (1.0, 3.5, "float"),
}


def _atr(df, period=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr


def indicators(df, sma_slow, pullback_bars, vol_pct, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    sma_slow_series = close.rolling(window=sma_slow, min_periods=sma_slow).mean()

    pullback_mean = close.rolling(window=pullback_bars, min_periods=pullback_bars).mean()
    rolling_low = low.rolling(window=pullback_bars, min_periods=pullback_bars).min()

    atr14 = _atr(df, 14)

    returns = close.pct_change()
    rolling_vol = returns.rolling(window=20, min_periods=20).std()
    vol_rank = rolling_vol.rolling(window=250, min_periods=250).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    uptrend_drift = close > sma_slow_series
    pullback_condition = close < pullback_mean
    not_new_low = close > (rolling_low + 0.25 * atr14)
    calm_filter = (vol_rank * 100.0) < vol_pct

    stop_level = sma_slow_series - stop_atr * atr14

    out = pd.DataFrame(index=df.index)
    out["sma_slow"] = sma_slow_series
    out["pullback_mean"] = pullback_mean
    out["rolling_low"] = rolling_low
    out["atr14"] = atr14
    out["rolling_vol"] = rolling_vol
    out["vol_rank_pct"] = vol_rank * 100.0
    out["stop_level"] = stop_level
    out["uptrend_drift"] = uptrend_drift.astype(float)
    out["pullback_condition"] = pullback_condition.astype(float)
    out["not_new_low"] = not_new_low.astype(float)
    out["calm_filter"] = calm_filter.astype(float)

    return out


def generate_signals(df, sma_slow, pullback_bars, vol_pct, hold_max, stop_atr):
    close = df["close"]
    low = df["low"]

    ind = indicators(df, sma_slow, pullback_bars, vol_pct, hold_max, stop_atr)

    sma_slow_series = ind["sma_slow"]
    pullback_mean = ind["pullback_mean"]
    rolling_low = ind["rolling_low"]
    atr14 = ind["atr14"]
    stop_level = ind["stop_level"]

    uptrend_drift = close > sma_slow_series
    pullback_condition = close < pullback_mean
    not_new_low = close > (rolling_low + 0.25 * atr14)
    calm_filter = ind["vol_rank_pct"] < vol_pct

    entry_condition = uptrend_drift & pullback_condition & not_new_low & calm_filter
    entry_condition = entry_condition.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    pullback_mean_vals = pullback_mean.values
    sma_slow_vals = sma_slow_series.values
    atr_vals = atr14.values
    stop_vals = stop_level.values
    entry_vals = entry_condition.values

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            c = close_vals[i]
            pm = pullback_mean_vals[i]
            sl = stop_vals[i]

            resumed_drift = (not np.isnan(pm)) and (c > pm)
            drift_break = (not np.isnan(sl)) and (c < sl)
            time_exit = bars_held >= hold_max

            if resumed_drift or drift_break or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0

    return entries, exits