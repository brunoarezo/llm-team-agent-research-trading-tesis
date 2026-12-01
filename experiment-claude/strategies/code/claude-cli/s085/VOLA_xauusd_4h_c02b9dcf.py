import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_vol": (5, 30, "int"),
    "m_window": (40, 150, "int"),
    "q_percentile": (10.0, 40.0, "float"),
    "n_trend": (20, 100, "int"),
    "hold_bars": (5, 40, "int"),
}


def indicators(df, n_vol, m_window, q_percentile, n_trend, hold_bars):
    close = df["close"]
    volume = df["volume"]

    returns = close.pct_change()
    realized_std = returns.rolling(window=n_vol, min_periods=n_vol).std()

    vol_percentile_rank = realized_std.rolling(window=m_window, min_periods=m_window).apply(
        lambda x: (x < x[-1]).sum() / len(x) * 100.0, raw=True
    )

    std_median_m = realized_std.rolling(window=m_window, min_periods=m_window).median()

    tick_volume_ma = volume.rolling(window=n_vol, min_periods=n_vol).mean()
    tick_volume_ref = tick_volume_ma.rolling(window=m_window, min_periods=m_window).mean()

    trend_ma = close.rolling(window=n_trend, min_periods=n_trend).mean()

    out = pd.DataFrame(index=df.index)
    out["realized_std"] = realized_std
    out["vol_percentile_rank"] = vol_percentile_rank
    out["std_median_m"] = std_median_m
    out["tick_volume_ma"] = tick_volume_ma
    out["tick_volume_ref"] = tick_volume_ref
    out["trend_ma"] = trend_ma
    out["above_trend"] = close > trend_ma
    return out


def generate_signals(df, n_vol, m_window, q_percentile, n_trend, hold_bars):
    ind = indicators(df, n_vol, m_window, q_percentile, n_trend, hold_bars)
    close = df["close"]

    calm_vol = ind["vol_percentile_rank"] <= q_percentile
    low_ticks = ind["tick_volume_ma"] < ind["tick_volume_ref"]
    trend_ok = ind["above_trend"]

    entry_condition = calm_vol & low_ticks & trend_ok
    entry_condition = entry_condition.fillna(False)

    regime_end = ind["realized_std"] > ind["std_median_m"]
    regime_end = regime_end.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_position = 0

    entry_vals = entry_condition.values
    regime_end_vals = regime_end.values
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_vals[i]:
                entries_arr[i] = True
                in_position = True
                bars_in_position = 0
        else:
            bars_in_position += 1
            if bars_in_position >= hold_bars or regime_end_vals[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_position = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits