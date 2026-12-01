import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ma_n": (10, 80, "int"),
    "vol_n": (5, 30, "int"),
    "pct_vol": (0.2, 0.7, "float"),
    "hora_entrada": (6, 10, "int"),
    "hold_bars": (3, 12, "int"),
}


def indicators(df, ma_n, vol_n, pct_vol, hora_entrada, hold_bars):
    close = df["close"]

    ma = close.rolling(window=ma_n, min_periods=ma_n).mean()

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(window=vol_n, min_periods=vol_n).std()

    vol_percentile = realized_vol.rolling(window=500, min_periods=vol_n).apply(
        lambda x: (x < x[-1]).sum() / len(x), raw=True
    )

    above_ma = (close > ma).astype(float)
    hour_match = (df.index.hour == hora_entrada).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["realized_vol"] = realized_vol
    out["vol_percentile"] = vol_percentile
    out["above_ma"] = above_ma
    out["hour_match"] = hour_match
    return out


def generate_signals(df, ma_n, vol_n, pct_vol, hora_entrada, hold_bars):
    ind = indicators(df, ma_n, vol_n, pct_vol, hora_entrada, hold_bars)
    close = df["close"]

    above_ma = close > ind["ma"]
    low_vol = ind["vol_percentile"] < pct_vol
    right_hour = df.index.hour == hora_entrada

    valid = ind["ma"].notna() & ind["realized_vol"].notna() & ind["vol_percentile"].notna()

    entries = above_ma & low_vol & right_hour & valid
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    below_ma = (~above_ma).fillna(False).to_numpy()
    below_ma_valid = below_ma & ind["ma"].notna().to_numpy()

    for i in entry_idx:
        forced = None
        limit = min(i + hold_bars, n - 1)
        for j in range(i + 1, limit + 1):
            if below_ma_valid[j]:
                forced = j
                break
        if forced is not None:
            exits.iloc[forced] = True
        else:
            exits.iloc[limit] = True

    return entries, exits