import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (40, 300, "int"),
    "vol_pct": (0.5, 0.9, "float"),
    "drop_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 20, "int"),
    "atr_window": (10, 40, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, vol_lookback, vol_pct, drop_atr, hold_bars, atr_window):
    close = df["close"]

    log_ret = np.log(close / close.shift(1))

    realized_vol = log_ret.rolling(vol_lookback).std()

    vol_rank = realized_vol.rolling(500).rank(pct=True)

    tr = _true_range(df)
    atr = tr.rolling(atr_window).mean()

    cum_ret_3 = close / close.shift(3) - 1.0

    drop_threshold = -drop_atr * (atr / close)

    out = pd.DataFrame(index=df.index)
    out["realized_vol"] = realized_vol
    out["vol_rank"] = vol_rank
    out["atr"] = atr
    out["cum_ret_3"] = cum_ret_3
    out["drop_threshold"] = drop_threshold
    out["vol_pct_level"] = vol_pct
    out["hold_bars_level"] = hold_bars

    return out


def generate_signals(df, vol_lookback, vol_pct, drop_atr, hold_bars, atr_window):
    ind = indicators(df, vol_lookback, vol_pct, drop_atr, hold_bars, atr_window)

    close = df["close"]

    vol_cond = ind["vol_rank"] >= vol_pct
    drop_cond = ind["cum_ret_3"] < ind["drop_threshold"]

    entries = (vol_cond & drop_cond).fillna(False)

    entries = entries & ind["realized_vol"].notna() & ind["atr"].notna()

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        entry_atr = atr_vals[i]
        if np.isnan(entry_atr):
            continue
        target = entry_price + entry_atr

        time_exit_idx = i + hold_bars
        exit_pos = None
        end = min(time_exit_idx, n - 1)
        for j in range(i + 1, end + 1):
            if close_vals[j] >= target:
                exit_pos = j
                break
        if exit_pos is None:
            exit_pos = end

        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits