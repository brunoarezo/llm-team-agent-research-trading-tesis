import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (7, 21, "int"),
    "vol_ref": (15, 60, "int"),
    "exp_thr": (1.2, 2.5, "float"),
    "lookback_ret": (2, 6, "int"),
    "hold_bars": (3, 15, "int"),
}


def indicators(df, atr_n, vol_ref, exp_thr, lookback_ret, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_avg = atr.rolling(vol_ref).mean()
    expansion_ratio = atr / atr_avg

    rng = (high - low).replace(0, np.nan)
    close_pos = (close - low) / rng

    cum_ret = close.pct_change(lookback_ret)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["atr_avg"] = atr_avg
    out["expansion_ratio"] = expansion_ratio
    out["close_pos"] = close_pos
    out["cum_ret"] = cum_ret
    return out


def generate_signals(df, atr_n, vol_ref, exp_thr, lookback_ret, hold_bars):
    ind = indicators(df, atr_n, vol_ref, exp_thr, lookback_ret, hold_bars)

    expansion_ok = ind["expansion_ratio"] > exp_thr
    close_pos_ok = ind["close_pos"] < 0.33
    ret_ok = ind["cum_ret"] < 0

    entries = expansion_ok & close_pos_ok & ret_ok
    entries = entries.fillna(False)

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)
    n = len(df)
    exit_positions = entry_idx + hold_bars
    exit_positions = exit_positions[exit_positions < n]
    exits.iloc[exit_positions] = True

    return entries, exits