import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ret_n": (3, 15, "int"),
    "ret_thr": (1.0, 4.0, "float"),
    "atr_len": (10, 40, "int"),
    "vol_mult": (1.3, 4.0, "float"),
    "hold_bars": (3, 20, "int"),
}


def indicators(df, ret_n, ret_thr, atr_len, vol_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()

    ret_n_change = close - close.shift(ret_n)
    ret_n_in_atr = ret_n_change / atr

    vol_avg = volume.rolling(atr_len, min_periods=atr_len).mean()
    vol_ratio = volume / vol_avg

    absorption = close - low

    close_at_dip_start = close.shift(ret_n)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_n_in_atr"] = ret_n_in_atr
    out["vol_ratio"] = vol_ratio
    out["absorption"] = absorption
    out["close_at_dip_start"] = close_at_dip_start
    return out


def generate_signals(df, ret_n, ret_thr, atr_len, vol_mult, hold_bars):
    ind = indicators(df, ret_n, ret_thr, atr_len, vol_mult, hold_bars)

    fall_condition = ind["ret_n_in_atr"] < -ret_thr
    vol_condition = ind["vol_ratio"] > vol_mult
    absorption_condition = ind["absorption"] > 0

    entries = fall_condition & vol_condition & absorption_condition
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"]
    close_at_dip_start = ind["close_at_dip_start"]

    entry_idx = np.flatnonzero(entries.to_numpy())

    for i in entry_idx:
        entry_pos = i + 1
        if entry_pos >= n:
            continue

        target_close = close_at_dip_start.iloc[i]

        time_exit_pos = entry_pos + hold_bars
        exit_pos = None

        if not np.isnan(target_close):
            for j in range(entry_pos, min(time_exit_pos, n - 1) + 1):
                if close.iloc[j] >= target_close:
                    exit_pos = j
                    break

        if exit_pos is None:
            exit_pos = min(time_exit_pos, n - 1)

        exits.iloc[exit_pos] = True

    return entries, exits