import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_lento": (30, 150, "int"),
    "vol_n": (5, 30, "int"),
    "vol_pct": (55, 90, "float"),
    "hold_max": (20, 120, "int"),
}


def indicators(df, sma_lento, vol_n, vol_pct, hold_max):
    close = df["close"]

    sma = close.rolling(sma_lento, min_periods=sma_lento).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_n, min_periods=vol_n).std()

    vol_pct_low = realized_vol.rolling(500, min_periods=vol_n).quantile(vol_pct / 100.0)
    vol_pct_high = realized_vol.rolling(500, min_periods=vol_n).quantile((100.0 - vol_pct) / 100.0)

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["realized_vol"] = realized_vol
    out["vol_pct_low"] = vol_pct_low
    out["vol_pct_high"] = vol_pct_high
    out["trend_up"] = close > sma
    out["vol_contained"] = realized_vol < vol_pct_low
    out["vol_stressed"] = realized_vol > vol_pct_high

    return out


def generate_signals(df, sma_lento, vol_n, vol_pct, hold_max):
    close = df["close"]
    ind = indicators(df, sma_lento, vol_n, vol_pct, hold_max)

    trend_up = ind["trend_up"].shift(1).fillna(False)
    vol_contained = ind["vol_contained"].shift(1).fillna(False)
    vol_stressed = ind["vol_stressed"].shift(1).fillna(False)
    trend_down = (~ind["trend_up"]).shift(1).fillna(False)

    entries = trend_up & vol_contained

    exit_signal = trend_down | vol_stressed

    n = len(df)
    entries_arr = entries.to_numpy()
    exit_arr = exit_signal.to_numpy()

    final_entries = np.zeros(n, dtype=bool)
    final_exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                final_entries[i] = True
                in_position = True
                bars_in_pos = 0
        else:
            bars_in_pos += 1
            if exit_arr[i] or bars_in_pos >= hold_max:
                final_exits[i] = True
                in_position = False
                bars_in_pos = 0

    entries_out = pd.Series(final_entries, index=df.index)
    exits_out = pd.Series(final_exits, index=df.index)

    return entries_out, exits_out