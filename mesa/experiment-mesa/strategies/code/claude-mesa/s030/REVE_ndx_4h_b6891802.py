import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_hi": (20, 80, "int"),
    "k_lo": (0.3, 1.5, "float"),
    "k_hi": (2.0, 3.5, "float"),
    "h": (10, 60, "int"),
}


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n_hi, k_lo, k_hi, h):
    atr = _atr(df, 24)
    techo = df["high"].rolling(n_hi, min_periods=n_hi).max().shift(1)
    dd = (techo - df["close"]) / atr

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr
    out["techo"] = techo
    out["dd"] = dd
    return out


def generate_signals(df, n_hi, k_lo, k_hi, h):
    ind = indicators(df, n_hi, k_lo, k_hi, h)
    dd = ind["dd"]
    techo = ind["techo"]

    is_valid_hour = pd.Series(df.index.hour != 0, index=df.index)

    in_band = (dd >= k_lo) & (dd <= k_hi) & is_valid_hour

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = df["close"].to_numpy()
    techo_vals = techo.to_numpy()
    dd_vals = dd.to_numpy()
    in_band_vals = in_band.to_numpy()
    hour_vals = is_valid_hour.to_numpy()

    position_open = False
    entry_idx = -1

    for i in range(n):
        if not position_open:
            if in_band_vals[i] and not np.isnan(dd_vals[i]):
                entries[i] = True
                position_open = True
                entry_idx = i
        else:
            if not hour_vals[i]:
                continue

            bars_held = i - entry_idx

            cond_a = (not np.isnan(techo_vals[i])) and (close_vals[i] >= techo_vals[i])
            cond_b = (not np.isnan(dd_vals[i])) and (dd_vals[i] > 5.0)
            cond_c = bars_held >= h

            if cond_a or cond_b or cond_c:
                exits[i] = True
                position_open = False
                entry_idx = -1

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits