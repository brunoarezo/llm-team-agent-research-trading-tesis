import pandas as pd
import numpy as np

PARAM_SPACE = {
    "V": (15, 45, "int"),
    "P_low": (15, 45, "float"),
    "P_high": (55, 85, "float"),
    "M": (150, 350, "int"),
    "hold": (10, 35, "int"),
}


def indicators(df, V, P_low, P_high, M, hold):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(V).std()

    lookback = 750
    min_p = max(2 * V, 50)

    pct_low = realized_vol.rolling(lookback, min_periods=min_p).quantile(P_low / 100.0)
    pct_high = realized_vol.rolling(lookback, min_periods=min_p).quantile(P_high / 100.0)

    sma_m = close.rolling(M).mean()

    low_vol_regime = realized_vol < pct_low
    low_vol_sustained = low_vol_regime.rolling(2).sum() >= 2

    high_vol_regime = realized_vol > pct_high

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["realized_vol"] = realized_vol
    out["pct_low_threshold"] = pct_low
    out["pct_high_threshold"] = pct_high
    out["sma_m"] = sma_m
    out["low_vol_regime"] = low_vol_regime
    out["low_vol_sustained"] = low_vol_sustained
    out["high_vol_regime"] = high_vol_regime
    out["above_sma"] = close > sma_m

    return out


def generate_signals(df, V, P_low, P_high, M, hold):
    ind = indicators(df, V, P_low, P_high, M, hold)

    entries = ind["low_vol_sustained"] & ind["above_sma"]
    entries = entries.fillna(False)

    vol_spike_exit = ind["high_vol_regime"].fillna(False)

    n = len(df)
    entries_arr = entries.to_numpy()
    vol_exit_arr = vol_spike_exit.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            if bars_in_pos >= hold or vol_exit_arr[i]:
                exits_arr[i] = True
                in_position = False
                bars_in_pos = 0
        if not in_position and entries_arr[i]:
            in_position = True
            bars_in_pos = 0

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits