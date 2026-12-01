import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (30, 300, "int"),
    "vol_n": (12, 96, "int"),
    "vol_pct_entry": (0.40, 0.80, "float"),
    "vol_pct_exit": (0.70, 0.98, "float"),
    "hold_max": (48, 720, "int"),
}


def _realized_vol(close, vol_n):
    log_ret = np.log(close / close.shift(1))
    rv = log_ret.rolling(vol_n).std() * np.sqrt(24 * 365)
    return rv


def indicators(df, sma_n, vol_n, vol_pct_entry, vol_pct_exit, hold_max):
    close = df["close"]

    sma = close.rolling(sma_n).mean()
    rv = _realized_vol(close, vol_n)

    win = 252 * 24
    min_p = max(vol_n * 3, 50)
    rv_pct_entry_thr = rv.rolling(win, min_periods=min_p).quantile(vol_pct_entry)
    rv_pct_exit_thr = rv.rolling(win, min_periods=min_p).quantile(vol_pct_exit)

    above_sma = (close > sma).astype(float)
    vol_below_entry_thr = (rv < rv_pct_entry_thr).astype(float)
    vol_above_exit_thr = (rv > rv_pct_exit_thr).astype(float)

    out = pd.DataFrame(
        {
            "sma": sma,
            "realized_vol": rv,
            "rv_pct_entry_thr": rv_pct_entry_thr,
            "rv_pct_exit_thr": rv_pct_exit_thr,
            "above_sma": above_sma,
            "vol_below_entry_thr": vol_below_entry_thr,
            "vol_above_exit_thr": vol_above_exit_thr,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, vol_n, vol_pct_entry, vol_pct_exit, hold_max):
    ind = indicators(df, sma_n, vol_n, vol_pct_entry, vol_pct_exit, hold_max)
    close = df["close"]

    trend_ok = close > ind["sma"]
    vol_ok_entry = ind["realized_vol"] < ind["rv_pct_entry_thr"]
    vol_ok_exit = ind["realized_vol"] > ind["rv_pct_exit_thr"]

    entry_cond = (trend_ok & vol_ok_entry).fillna(False)
    exit_cond_signal = ((~trend_ok) | vol_ok_exit).fillna(True)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_cond_arr = entry_cond.to_numpy()
    exit_cond_arr = exit_cond_signal.to_numpy()

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            # entry decided on prior bar's condition, executed this bar
            if i > 0 and entry_cond_arr[i - 1]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_cond_arr[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits