import pandas as pd
import numpy as np

PARAM_SPACE = {
    "drift_bars": (150, 1000, "int"),
    "vol_bars": (40, 200, "int"),
    "vol_quantile": (0.2, 0.7, "float"),
    "exit_quantile": (0.6, 0.95, "float"),
    "hold_bars": (12, 150, "int"),
}


def indicators(df, drift_bars, vol_bars, vol_quantile, exit_quantile, hold_bars):
    close = df["close"]

    drift = close / close.shift(drift_bars) - 1

    ret = close.pct_change()
    rv = ret.rolling(vol_bars).std()

    rv_rank = rv.rolling(2000, min_periods=vol_bars).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if len(x.dropna()) > 0 else np.nan,
        raw=False,
    )

    out = pd.DataFrame(index=df.index)
    out["drift"] = drift
    out["rv"] = rv
    out["rv_rank"] = rv_rank
    return out


def generate_signals(df, drift_bars, vol_bars, vol_quantile, exit_quantile, hold_bars):
    ind = indicators(df, drift_bars, vol_bars, vol_quantile, exit_quantile, hold_bars)
    drift = ind["drift"]
    rv_rank = ind["rv_rank"]

    valid = drift.notna() & rv_rank.notna()

    entry_cond = valid & (drift > 0) & (rv_rank < vol_quantile)
    exit_vol_cond = valid & (rv_rank > exit_quantile)
    exit_drift_cond = valid & (drift < 0)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    entry_arr = entry_cond.to_numpy()
    exit_vol_arr = exit_vol_cond.to_numpy()
    exit_drift_arr = exit_drift_cond.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not in_position:
            if entry_arr[i]:
                entries_arr[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_vol_arr[i] or exit_drift_arr[i] or bars_held >= hold_bars:
                exits_arr[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits