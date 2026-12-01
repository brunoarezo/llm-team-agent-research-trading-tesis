import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (3, 12, "int"),
    "atr_n": (7, 30, "int"),
    "k_atr_in": (1.0, 4.0, "float"),
    "k_atr_out": (0.5, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, n_down, atr_n, k_atr_in, k_atr_out, hold_max):
    atr = _atr(df, atr_n)
    close = df["close"]
    low = df["low"]

    cum_drop = close.shift(n_down) - close
    drop_in_atr = cum_drop / atr

    sma20 = close.rolling(20, min_periods=20).mean()

    close_above_low = close > low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["cum_drop"] = cum_drop
    out["drop_in_atr"] = drop_in_atr
    out["sma20"] = sma20
    out["close_above_low"] = close_above_low
    out["k_atr_in"] = k_atr_in
    out["k_atr_out"] = k_atr_out
    return out


def generate_signals(df, n_down, atr_n, k_atr_in, k_atr_out, hold_max):
    ind = indicators(df, n_down, atr_n, k_atr_in, k_atr_out, hold_max)
    close = df["close"]

    valid = ind["atr"].notna() & ind["drop_in_atr"].notna() & ind["sma20"].notna()

    entry_cond = (
        (ind["drop_in_atr"] >= k_atr_in)
        & ind["close_above_low"]
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_price = np.nan
    entry_atr = np.nan
    bars_held = 0

    close_vals = close.values
    sma_vals = ind["sma20"].values
    atr_vals = ind["atr"].values
    entry_ok = entry_cond.values

    for i in range(n):
        if not in_pos:
            if entry_ok[i]:
                entries.iloc[i] = True
                in_pos = True
                entry_price = close_vals[i]
                entry_atr = atr_vals[i]
                bars_held = 0
        else:
            bars_held += 1
            ret = close_vals[i] - entry_price
            exit_cond = False

            if not np.isnan(sma_vals[i]) and close_vals[i] > sma_vals[i]:
                exit_cond = True

            if not np.isnan(entry_atr) and entry_atr > 0:
                if ret >= k_atr_out * entry_atr:
                    exit_cond = True

            if bars_held >= hold_max:
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_pos = False
                entry_price = np.nan
                entry_atr = np.nan
                bars_held = 0

    return entries, exits