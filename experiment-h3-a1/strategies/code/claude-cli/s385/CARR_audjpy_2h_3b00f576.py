import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_len": (50, 300, "int"),
    "fast_len": (5, 30, "int"),
    "vol_len": (10, 50, "int"),
    "vol_pctile": (10.0, 40.0, "float"),
    "max_hold": (10, 80, "int"),
}


def indicators(df, trend_len, fast_len, vol_len, vol_pctile, max_hold):
    close = df["close"]

    trend_ma = close.rolling(trend_len, min_periods=trend_len).mean()
    fast_ma = close.rolling(fast_len, min_periods=fast_len).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_len, min_periods=vol_len).std()

    vol_rank_pctile = realized_vol.rolling(500, min_periods=vol_len).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1] * 100.0, raw=False
    )

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["fast_ma"] = fast_ma
    out["realized_vol"] = realized_vol
    out["vol_rank_pctile"] = vol_rank_pctile
    return out


def generate_signals(df, trend_len, fast_len, vol_len, vol_pctile, max_hold):
    close = df["close"]
    ind = indicators(df, trend_len, fast_len, vol_len, vol_pctile, max_hold)

    trend_ma = ind["trend_ma"]
    fast_ma = ind["fast_ma"]
    vol_rank_pctile = ind["vol_rank_pctile"]

    uptrend = close > trend_ma
    pullback = close < fast_ma
    calm_vol = vol_rank_pctile < vol_pctile

    entries_raw = (uptrend & pullback & calm_vol).fillna(False)

    recovered = (close > fast_ma).fillna(False)
    crash_regime = (vol_rank_pctile > 90.0).fillna(False)

    valid = trend_ma.notna() & fast_ma.notna() & vol_rank_pctile.notna()
    entries_raw = entries_raw & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    entries_arr = entries_raw.to_numpy()
    recovered_arr = recovered.to_numpy()
    crash_arr = crash_regime.to_numpy()

    for i in range(n):
        if not in_position:
            if entries_arr[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_signal = recovered_arr[i] or crash_arr[i] or (bars_held >= max_hold)
            if exit_signal:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits