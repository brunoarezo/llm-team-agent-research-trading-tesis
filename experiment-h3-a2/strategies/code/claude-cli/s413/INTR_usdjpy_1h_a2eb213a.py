import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_traspaso": (0, 23, "int"),
    "vol_lookback": (8, 60, "int"),
    "pct_vol": (0.5, 0.98, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, hora_traspaso, vol_lookback, pct_vol, hold_bars):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(vol_lookback).std()

    vol_rank = realized_vol.rolling(500, min_periods=50).apply(
        lambda x: (x < x[-1]).mean(), raw=True
    )

    hour = df.index.hour
    is_handoff_hour = pd.Series(hour == hora_traspaso, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["is_handoff_hour"] = is_handoff_hour.astype(float)
    out["pct_vol_threshold"] = pct_vol
    return out


def generate_signals(df, hora_traspaso, vol_lookback, pct_vol, hold_bars):
    ind = indicators(df, hora_traspaso, vol_lookback, pct_vol, hold_bars)

    low_vol_regime = ind["vol_rank"] <= pct_vol
    is_handoff_hour = ind["is_handoff_hour"] > 0.5

    entries = (is_handoff_hour & low_vol_regime).fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    valid = exit_positions < n
    exits.iloc[exit_positions[valid]] = True

    return entries, exits